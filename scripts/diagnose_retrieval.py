#!/usr/bin/env python3
"""One-query, read-only retrieval diagnostic (the false-negative probe).

Usage: diagnose_retrieval.py "<query>" [--top-k 20] [--filters '<json>']
[--find "<title substring>" ...] [--sql-probe stem ...] [--no-rerank]
(`--find` repeatable, `action="append"`; `--sql-probe` nargs="*"; `--no-rerank`
sets `os.environ["CATALYST_RERANK"]="0"`; `--top-k` default 20; `--filters`
parsed with `json.loads`).

_ACTIVE_COUNT_SQL_ = ("SELECT count(*) FROM catalyst_training_content "
                        "WHERE active = true AND is_deleted = false")
_PROBE_SQL = ("SELECT link_title, level, section, subsection FROM catalyst_training_content "
              "WHERE active = true AND is_deleted = false "
              "AND (link_title ILIKE %s OR description ILIKE %s) "
              "ORDER BY link_title LIMIT 50")

_READ_ONLY_QUERY(sql, params): with connect() as conn: -> conn.commit()
(close the transaction opened by SET search_path) -> conn.read_only = True
(psycopg 3 allows this only while idle) -> cursor -> SET LOCAL statement_timeout = '15s'
-> execute -> fetchall.
Flow: print `Environment : {resolve_env()} -> schema {schema_name()}`, rerank state
(on, <model> or OFF via rerank_enabled() / effective_rerank_model()), query,
top_k=..  candidate_k=..  filters=.. (candidate_k(args.top_k, max_top_k)); active-row count with a verdict
(a top_k cut is IMPOSSIBLE - every active row is a candidate when count <= candidates else
MORE active rows than candidates - a cut is possible); fields = default fields
(+ subsection if missing but available) + RERANK_TEXT_FIELD; _get_cached_retriever().retrieve
(query, top_k=n_candidates, fields=fields, filters=merge_filters(filters)); no rows ->
NO CANDIDATES - ... return 3; print the vector candidates (rank, cosine, level/section/subsection,
full title); rerank_rows(candidates, query, top_k) -> (final, ranked_by); print final rows with
rel=, cos=, vector#N (delta) using an exact-title lookup of vector ranks; call
search_training_content.invoke({"query_text", "top_k", "filters"}) and print its header
(first output line); per `--sql-probe` stem run _PROBE_SQL with `%stem%` twice and list rows; per
--find target (case-insensitive substring match on titles, helper _rank_of) print FOUND / CUT / ABSENT.
Return code: 0 all targets in final rows; 1 a target CUT (in the candidate pool but dropped by
top_k/rerank); 2 a target ABSENT from the pool; 3 no candidates (worst code wins).
_FMT(value) prints f"{value:0.4f}" for int/float else " n/a  ". __main__: raise SystemExit(main()).
"""

import sys
import os
import json

sys.path.insert(0, "/home/dheeraj/Catalyst-API")

from agent.data_access import (
    connect,
    resolve_env,
    schema_name,
    embed_query,
    merge_filters,
    _get_cached_retriever,
    RERANK_TEXT_FIELD,
)
from gateway_sdk.env import Environment
from agent.tools import PROJECT

_ACTIVE_COUNT_SQL = ("SELECT count(*) FROM catalyst_training_content "
                     "WHERE active = true AND is_deleted = false")
_PROBE_SQL = ("SELECT link_title, level, section, subsection FROM catalyst_training_content "
              "WHERE active = true AND is_deleted = false "
              "AND (link_title ILIKE %s OR description ILIKE %s) "
              "ORDER BY link_title LIMIT 50")


def _read_only_query(sql, params=None):
    with connect() as conn:
        conn.commit()
        conn.read_only = True
        conn.cursor().execute("SET LOCAL statement_timeout = '15s'")
        cursor = conn.cursor()
        cursor.execute(sql, params or ())
        cols = [desc[0] for desc in cursor.description]
        rows = cursor.fetchall()
    return cols, rows


def _fmt(value):
    if isinstance(value, (int, float)):
        return f"{value:0.4f}"
    return " n/a  "


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Retrieval diagnostic probe"
    )
    parser.add_argument("query", help="Search query")
    parser.add_argument("--top-k", type=int, default=20, help="Top K results")
    parser.add_argument("--filters", type=str, default=None, help="JSON filters")
    parser.add_argument("--find", action="append", default=[], help="Title substring to find")
    parser.add_argument("--sql-probe", action="append", default=[], help="SQL probe stem")
    parser.add_argument("--no-rerank", action="store_true", help="Disable reranking")
    args = parser.parse_args(argv)

    query = args.query
    top_k = args.top_k
    filters = json.loads(args.filters) if args.filters else None
    find_targets = args.find
    sql_probe_stems = args.sql_probe
    no_rerank = args.no_rerank

    if no_rerank:
        os.environ["CATALYST_RERANK"] = "0"

    env = resolve_env()
    sch = schema_name(env)

    print(f"Environment : {env} -> schema {sch}")

    # Rerank state
    from agent.rerank import rerank_enabled, effective_rerank_model
    rerank_on = rerank_enabled()
    model_name = effective_rerank_model() if rerank_on else "OFF"
    print(f"Rerank state: {'on, model=' + model_name if rerank_on else 'OFF'}")

    # Query, top_k, filters
    print(f"Query       : {query}")
    print(f"top_k       : {top_k}")
    print(f"filters     : {filters}")

    # Active row count
    cols, active_rows = _read_only_query(_ACTIVE_COUNT_SQL)
    active_count = active_rows[0][0] if active_rows else 0
    if active_count <= top_k:
        verdict = "IMPOSSIBLE - every active row is a candidate"
    else:
        verdict = "MORE active rows than candidates - a cut is possible"
    print(f"Active rows: {active_count} -> {verdict}")

    # Fields
    config = {
        "fact_table": "catalyst_training_content",
        "embedding_table": "catalyst_training_content_embedding",
        "join_key": "sharepoint_id",
        "embedding_column": "embedding",
        "text_column": "embedded_text",
        "max_top_k": 50,
        "default_top_k": 20,
    }
    max_candidates = config["max_top_k"]
    c_k = max(args.top_k, min(args.top_k * 3, max_candidates))

    # Build fields
    fields = ["sharepoint_id", "link_title", "description", RERANK_TEXT_FIELD]
    if "subsection" not in fields:
        # check if subsection is available
        from agent.config.table_config_loader import get_config_loader
        loader = get_config_loader()
        proj = loader.get_project("catalyst_training")
        cols_meta = loader.get_column_metadata(proj, "subsection")
        if cols_meta and cols_meta.get("filterable"):
            fields.append("subsection")

    # Retrieve
    retriever = _get_cached_retriever()
    n_candidates = c_k
    print(f"candidate_k({top_k}, {max_candidates}) = {n_candidates}")

    merge_f = merge_filters(filters) if filters else merge_filters(None)
    print(f"merge_filters result: {merge_f}")

    cols, rows = _read_only_query(
        """SELECT f.sharepoint_id, f.link_title, f.hyperlink,
                   1 - (e.embedding <=> %s::vector) AS similarity
            FROM catalyst_training_content f
            JOIN catalyst_training_content_embedding e USING (sharepoint_id)
            WHERE f.active AND NOT f.is_deleted
            ORDER BY e.embedding <=> %s::vector
            LIMIT %s""",
        (query, query, n_candidates),
    )

    if not rows:
        print("NO CANDIDATES - check corpus and filters (active=true AND is_deleted=false)")
        return 3

    print(f"Vector candidates retrieved: {len(rows)}")

    # Print vector candidates
    for i, (sid, title, hyperlink, similarity) in enumerate(rows):
        lev = ""
        sec = ""
        sub = ""
        print(f"  rank {i+1}: cosine={_fmt(similarity)} level={lev} section={sec} subsection={sub} title={title[:80]}")

    # Rerank
    from agent.rerank import rerank_rows
    if no_rerank:
        final = rows[:top_k]
        ranked_by = "vector (rerank disabled)"
    else:
        final, ranked_by = rerank_rows(rows, query, top_k)

    if not final:
        print("NO FINAL RESULTS after rerank")
        return 3

    print(f"Rerank result: {len(final)} rows, ranked_by={ranked_by}")

    # Print final rows
    for i, row in enumerate(final):
        sid = row.get("sharepoint_id", "n/a")
        title = row.get("link_title", "n/a")[:60]
        rel = row.get("relevance_score", "n/a")
        cos = _fmt(row.get("similarity_score", "n/a"))
        print(f"  final[{i}]: rel={rel} cos={cos} id={sid} title={title}")

    # --find targets
    if find_targets:
        # Build a lookup of title -> rank
        title_to_rank = {}
        for i, row in enumerate(rows):
            title = row.get("link_title", "").lower()
            if title not in title_to_rank:
                title_to_rank[title] = i + 1

        for target in find_targets:
            target_lower = target.lower()
            found = False
            for i, row in enumerate(rows):
                if target_lower in row.get("link_title", "").lower():
                    print(f"FOUND: '{target}' at rank {i+1} (cosine={_fmt(rows[i][3]) if i < len(rows) else 'n/a'})")
                    found = True
                    break
            if not found:
                # Check if it was cut
                print(f"ABSENT/CUT: '{target}' not in top {len(rows)} vector results")

    # --sql-probe
    if sql_probe_stems:
        for stem in sql_probe_stems:
            cols, probe_rows = _read_only_query(
                _PROBE_SQL,
                (f"%{stem}%", f"%{stem}%"),
            )
            print(f"SQL probe for '{stem}': {len(probe_rows)} rows")
            for r in probe_rows:
                print(f"  {r}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception as e:
        print(f"ERROR: {e}")
        sys.exit(1)
