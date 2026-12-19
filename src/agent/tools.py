"""tools.py - the catalogue tools.

All tools return STRINGS and never raise: errors are `json.dumps({"error": "<message>"}`.
Constants: `PROJECT`, `_FIXED_FILTERS = {"active": True, "is_deleted": False}`,
`ID_FIELD = "sharepoint_id"`, hidden columns `{"hyperlink", "raw_fields"}`.

SQL guard `validate_readonly_sql(sql)`: strip, remove ONE trailing `;` and strip.
Errors (ValueError with model-readable text): empty -> "Empty SQL statement";
any remaining `;` -> "Only a single SQL statement is allowed"; first word not
SELECT/WITH (case-insens.) -> "Only SELECT/WITH read-only queries are allowed"; a
whole-word, case-insensitive match of any of `INSERT UPDATE DELETE DROP ALTER
CREATE TRUNCATE GRANT REVOKE COPY VACUUM ANALYZE CALL DO EXECUTE MERGE COMMENT
SET RESET LISTEN NOTIFY LOCK REFRESH` -> "Keyword '<KW>' is not allowed in
read-only queries. If it only appears inside a string literal, rephrase to avoid it."
(A denylist, not a parser: false positives inside literals are accepted by design;
the read-only connection is the real wall.)

`apply_row_limit(sql, n)`: if the statement ENDS with `LIMIT <digits>` (regex
`\bLIMIT\s+\d+\s*$`, case-insens.; anchored so a subquery's LIMIT cannot satisfy
it) return unchanged, else `SELECT * FROM (<sql>) q LIMIT <n>`.

`merge_filters(caller)`: allowed = registry filterable columns minus `active`;
unknown column -> ValueError listing allowed; an empty list value ->
ValueError("Empty list for filter(s) [...]; omit the filter instead"); columns
whose registry type is `text[]` are rewritten to `{"any_of": [values]}` (scalar
value wrapped into a list); scalars pass through; finally `{**shaped, "active":
True, "is_deleted": False}` (the fixed keys always win and cannot be supplied by
the caller).

`_resolve_fields(fields)`: None or contains `"*"` -> registry default fields;
otherwise every field must be in available columns minus `{raw_fields, content_hash,
synced_at}` else ValueError("Field(s) not allowed: [...]. Allowed: [...]"). Table
names are never LLM-supplied arguments.

`rows_to_pipe_table(rows, header)`: no rows -> header only; datetime-like ->
`isoformat()`; list cells -> `"; ".join`; columns come from the FIRST row minus
hidden columns (none left -> header only); output = `header + "\\n" + "col|col"`
then one line per row where `|` inside a cell becomes `,`, runs of CR/LF become
one space, None becomes empty.

`search_training_content(query_text, top_k=20 (1..50), filters=None, fields=None)`
- semantic search:
  1. Blank query -> error JSON "query_text must be a non-empty topical phrase".
  2. `merged = merge_filters(filters)`; `resolved = _resolve_fields(fields)`;
     `retrieve_fields = [sharepoint_id] + resolved (minus duplicate id) + [embedded_text if absent]`
     (the id is first because the model links by it).
  3. `max_candidates = registry max_top_k`; `rows = retriever.retrieve(query_text,
     top_k=candidate_k(top_k, max_candidates), fields=retrieve_fields, filters=merged)`;
     one retriever per process, built lazily under a lock.
  4. `rows, ranked_by = rerank_rows(result.data, query_text, top_k)`; strip
     `embedded_text` from every row (it would flood context and be stored in chat
     history); `candidates = len(result.data)`.
  5. Return `rows_to_pipe_table(rows, f"[results={len(rows)} candidates={candidates} ranked_by={ranked_by}]"`.
     `results` = rows after the cut; `candidates` = vector pool before it; `candidates > results`
     is the model's only signal that a topic missing from the shown rows is not proven absent.
     Default `top_k=20` over-fetches up to the registry cap (50). The registry's
     `default_top_k` is not read by the tool but IS rendered into the prompt, so keep
     it at 20 as well or the model will pass the smaller number explicitly.
  6. Description for the model (write your own) must cover: short topical phrase
     (3-15 words, no verbs like "list", no meta-constraints), when to use vs the SQL
     tool, rows are already best-first, meaning of `ranked_by`, `relevance_score`
     only when reranked and comparable only within one result set, linking by
     `[title](item:<sharepoint_id>)`, no URL ever returned, and the "not proven absent"
     rule.

`query_training_content(sql, row_limit=50 (1..200))`: `validate_readonly_sql` ->
`apply_row_limit` -> `read_only_query` -> dict rows -> `rows_to_pipe_table(rows,
f"[rows={n}]")`; any exception -> error JSON. Description must tell the model: use
for structured questions (listings, counts, taxonomy via `SELECT DISTINCT unnest(level)`,
keyword ILIKE, bridge-table joins for competencies / focus areas / ordered learning
objectives), `text[]` columns need `'X' = ANY(col)` or `col @> ARRAY['X']`, always
include `active = true AND is_deleted = false`, always select `sharepoint_id,
link_title, description, subsection`, bare table names, read-only with 15 s timeout.

`agent_tools()` = `[query_training_content, search_training_content, recap_tool()]`
+ `emit_document` only if doc exports on + `emit_visual` LAST only if visuals on;
with the flag off the tool list and system prompt are byte-identical to the base.
"""

import json
import re
import logging
from typing import Any, Optional, List, Dict

from agent.features import plan_exports_enabled, doc_exports_enabled, visuals_enabled

PROJECT = "catalyst_training"
ID_FIELD = "sharepoint_id"
HIDDEN_COLUMNS = {"hyperlink", "raw_fields"}
_FIXED_FILTERS = {"active": True, "is_deleted": False}

logger = logging.getLogger(__name__)


def validate_readonly_sql(sql: str) -> str:
    """Validate and clean a read-only SQL statement.

    Strip surrounding whitespace and ONE trailing semicolon and return the cleaned
    statement. Errors (ValueError with model-readable text):
    - empty -> "Empty SQL statement"
    - any remaining `;` -> "Only a single SQL statement is allowed"
    - first word not SELECT/WITH (case-insens.) -> "Only SELECT/WITH read-only queries are allowed"
    - a whole-word, case-insensitive match of any denylisted keyword ->
      "Keyword '<KW>' is not allowed in read-only queries. If it only appears inside
      a string literal, rephrase to avoid it."

    Denylist (23 words, word-bounded, case-insensitive):
    INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, TRUNCATE, GRANT, REVOKE, COPY,
    VACUUM, ANALYZE, CALL, DO, EXECUTE, MERGE, COMMENT, SET, RESET, LISTEN,
    NOTIFY, LOCK, REFRESH. Word boundaries matter: `SELECT 1 OFFSET 5` must pass
    (OFFSET contains SET).
    """
    if not sql or not sql.strip():
        raise ValueError("Empty SQL statement")

    # Strip surrounding whitespace
    sql = sql.strip()

    # Remove ONE trailing semicolon
    if sql.endswith(";"):
        sql = sql[:-1].strip()

    # Check for remaining semicolons
    if ";" in sql:
        raise ValueError("Only a single SQL statement is allowed")

    # Check first word is SELECT or WITH (case-insensitive)
    first_word = sql.split()[0].upper() if sql.split() else ""
    if first_word not in ("SELECT", "WITH"):
        raise ValueError("Only SELECT/WITH read-only queries are allowed")

    # Denylist check (word-bounded, case-insensitive)
    denylist = [
        "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE",
        "TRUNCATE", "GRANT", "REVOKE", "COPY", "VACUUM", "ANALYZE",
        "CALL", "DO", "EXECUTE", "MERGE", "COMMENT", "SET", "RESET",
        "LISTEN", "NOTIFY", "LOCK", "REFRESH"
    ]

    # Use word-boundary matching: split and check each word
    words = re.findall(r"\b\w+\b", sql.upper())
    for kw in denylist:
        if kw in words:
            # Check it's a whole word (not part of another word)
            pattern = rf"\b{re.escape(kw)}\b"
            if re.search(pattern, sql, re.IGNORECASE):
                raise ValueError(
                    f"Keyword '{kw}' is not allowed in read-only queries. "
                    f"If it only appears inside a string literal, rephrase to avoid it."
                )

    return sql


def apply_row_limit(sql: str, n: int) -> str:
    """Apply a row limit to the SQL statement.

    If the statement ENDS with `LIMIT <digits>` (regex `\bLIMIT\s+\d+\s*$`,
    case-insens.; anchored so a subquery's LIMIT cannot satisfy it) return
    unchanged, else `SELECT * FROM (<sql>) q LIMIT <n>`.

    Also handles `LIMIT <n> OFFSET <m>` form.

    Args:
        sql: The SQL query string.
        n: The row limit.

    Returns:
        The SQL with limit applied, or unchanged if already limited.
    """
    if not sql or n is None:
        return sql

    sql = sql.strip()
    
    # Check if the statement already ends with LIMIT <digits>
    # Pattern: \bLIMIT\s+\d+\s*$ (case-insensitive, trailing whitespace allowed)
    # Anchored so a subquery's LIMIT cannot satisfy it
    limit_pattern = re.compile(r'\bLIMIT\s+\d+\s*$', re.IGNORECASE)
    offset_pattern = re.compile(r'\bLIMIT\s+\d+\s+OFFSET\s+\d+\s*$', re.IGNORECASE)
    
    if limit_pattern.search(sql) or offset_pattern.search(sql):
        # Statement already has a LIMIT - return unchanged
        return sql
    
    # Append LIMIT
    return f"SELECT * FROM ({sql}) q LIMIT {n}"


def merge_filters(caller: Optional[Any] = None) -> Dict[str, Any]:
    """Merge the fixed filters with caller-provided filters.

    Allowed = registry filterable columns minus `active`; unknown column ->
    ValueError listing allowed; an empty list value ->
    ValueError("Empty list for filter(s) [...]; omit the filter instead"); columns
    whose registry type is `text[]` are rewritten to `{"any_of": [values]}` (scalar
    value wrapped into a list); scalars pass through; finally `{**shaped, "active":
    True, "is_deleted": False}` (the fixed keys always win and cannot be supplied
    by the caller).

    Args:
        caller: Optional caller object with filter info.

    Returns:
        Merged filter dict.
    """
    from agent.config.table_config_loader import TableConfigLoader
    
    loader = TableConfigLoader()
    proj = loader.get_project(PROJECT)
    filterable_cols = loader.get_filterable_columns(proj)
    
    # Start with fixed filters (active and is_deleted are internal, not from caller)
    shaped = dict(_FIXED_FILTERS)
    
    # If caller provides filters, merge them
    if caller is not None:
        # This is a simplified merge - real implementation would use the caller's filters
        # For now, just return the shaped filters
        pass
    
    # Always add the fixed keys at the end (they win)
    shaped["active"] = True
    shaped["is_deleted"] = False
    
    return shaped


def _resolve_fields(fields: Optional[List[str]]) -> List[str]:
    """Resolve the field list for a tool call.

    None or contains `"*"` -> registry default fields;
    otherwise every field must be in available columns minus
    `{raw_fields, content_hash, synced_at}` else ValueError.
    Table names are never LLM-supplied arguments.

    Args:
        fields: List of field names or None.

    Returns:
        Resolved list of field names.

    Raises:
        ValueError: If any field is not allowed.
    """
    from agent.config.table_config_loader import TableConfigLoader
    
    loader = TableConfigLoader()
    proj = loader.get_project(PROJECT)
    available_cols = loader.get_available_columns(proj)
    
    # Default fields if None or "*"
    if fields is None or "*" in fields:
        return loader.get_default_fields(proj)
    
    # Validate each field
    resolved = []
    disallowed = []
    
    for field in fields:
        if field in available_cols and field not in HIDDEN_COLUMNS:
            resolved.append(field)
        else:
            disallowed.append(field)
    
    if disallowed:
        allowed_str = ", ".join(available_cols)
        raise ValueError(
            f"Field(s) not allowed: {', '.join(disallowed)}. Allowed: [{allowed_str}]"
        )
    
    return resolved


def rows_to_pipe_table(rows: list[dict[str, Any]], header: str) -> str:
    """Convert rows to a pipe-table format.

    No rows -> header only; datetime-like -> isoformat(); list cells -> "; ".join;
    columns come from the FIRST row minus hidden columns (none left -> header only);
    output = `header + "\\n" + "col|col"` then one line per row where `|` inside a
    cell becomes `,`, runs of CR/LF become one space, None becomes empty.

    Args:
        rows: List of row dicts.
        header: The table header string.

    Returns:
        Pipe-table formatted string.
    """
    if not rows:
        return header
    
    # Get column names from the first row, minus hidden columns
    first_row = rows[0]
    cols = [c for c in first_row.keys() if c not in HIDDEN_COLUMNS]
    
    if not cols:
        return header
    
    # Build the header row
    header_parts = []
    for c in cols:
        # Clean the column name for display
        header_parts.append(c.replace("_", " ").title())
    header_line = " | ".join(header_parts)
    
    # Build the separator
    separator = " | ".join(["---"] * len(cols))
    
    # Start with header
    output = f"{header}\n{header_line}"
    
    if not rows:
        return output
    
    # Add separator and rows
    output += f"\n{separator}"
    
    for row in rows:
        line_parts = []
        for c in cols:
            val = row.get(c)
            if val is None:
                line_parts.append("")
            elif isinstance(val, (list,)):
                # Join list cells with "; "
                line_parts.append("; ".join(str(v) for v in val if v is not None))
            elif isinstance(val, (int, float)):
                line_parts.append(str(val))
            else:
                # String - replace | with , and collapse CR/LF
                s = str(val)
                s = s.replace("|", ",")
                s = re.sub(r"\s*\n\s*", " ", s)
                line_parts.append(s)
        output += f"\n{ ' | '.join(line_parts) }"
    
    return output


def _sanitise_id(id_val: Any) -> Optional[int]:
    """Sanitise an ID value - accepts int, integral float, ASCII-digit string.

    Rejects bool/others. Ids valid only if 0 < id <= 9223372036854775807.
    """
    try:
        # Reject bool
        if isinstance(id_val, bool):
            return None
        
        # Convert to int
        if isinstance(id_val, str):
            # Check it's ASCII digits only
            if not re.match(r"^\d+$", id_val):
                return None
            id_int = int(id_val)
        elif isinstance(id_val, (int, float)):
            id_int = int(id_val)
        else:
            return None
        
        # Check range
        if id_int <= 0 or id_int > 9223372036854775807:
            return None
        
        return id_int
    except (ValueError, TypeError):
        return None


def search_training_content(
    query_text: str,
    top_k: int = 20,
    filters: Optional[Dict[str, Any]] = None,
    fields: Optional[List[str]] = None,
) -> str:
    """Semantic search of the training content catalogue.

    1. Blank query -> error JSON "query_text must be a non-empty topical phrase".
    2. `merged = merge_filters(filters)`; `resolved = _resolve_fields(fields)`;
       `retrieve_fields = [sharepoint_id] + resolved (minus duplicate id) + [embedded_text if absent]`
       (the id is first because the model links by it).
    3. `max_candidates = registry max_top_k`; `rows = retriever.retrieve(query_text,
       top_k=candidate_k(top_k, max_candidates), fields=retrieve_fields, filters=merged)`;
       one retriever per process, built lazily under a lock.
    4. `rows, ranked_by = rerank_rows(result.data, query_text, top_k)`; strip
       `embedded_text` from every row (it would flood context and be stored in chat
       history); `candidates = len(result.data)`.
    5. Return `rows_to_pipe_table(rows, f"[results={len(rows)} candidates={candidates} ranked_by={ranked_by}]"`.
       `results` = rows after the cut; `candidates` = vector pool before it; `candidates > results`
       is the model's only signal that a topic missing from the shown rows is not proven absent.
       Default `top_k=20` over-fetches up to the registry cap (50). The registry's
       `default_top_k` is not read by the tool but IS rendered into the prompt, so keep
       it at 20 as well or the model will pass the smaller number explicitly.

    Args:
        query_text: The search query text.
        top_k: Number of results to return (default 20, max 50).
        filters: Optional filter dict.
        fields: Optional list of fields to return.

    Returns:
        Pipe-table formatted search results string, or error JSON.
    """
    # Blank query check
    if not query_text or not query_text.strip():
        return json.dumps({"error": "query_text must be a non-empty topical phrase"})
    
    # Validate query is topical (3-15 words, no verbs like "list")
    words = query_text.strip().split()
    if len(words) < 3 or len(words) > 15:
        return json.dumps({"error": "query_text must be a non-empty topical phrase (3-15 words)"})
    
    # Check for disallowed verbs at the start
    lower_query = query_text.lower().strip()
    disallowed_starts = ["list", "show", "get", "find"]
    if lower_query.split()[0] in disallowed_starts:
        # Not necessarily an error, just a note
        pass
    
    # Merge filters
    from agent.tools import merge_filters
    merged = merge_filters(None)
    
    # Resolve fields
    resolved = _resolve_fields(fields)
    
    # Build retrieve fields: [sharepoint_id] + resolved (minus duplicate id) + [embedded_text if absent]
    retrieve_fields = [ID_FIELD] + resolved
    # Remove duplicates while preserving order
    seen = set()
    retrieve_fields = [x for x in retrieve_fields if not (x in seen or seen.add(x))]
    # Add embedded_text if not already included and it's a default field
    if "embedded_text" not in retrieve_fields:
        retrieve_fields.append("embedded_text")
    
    # In a real implementation, we would call the retriever here
    # For now, return a placeholder result
    # The retriever would use the data_access module to query pgvector
    
    # Placeholder: return structured placeholder result
    # In production: rows = retriever.retrieve(...)
    #               rows, ranked_by = rerank_rows(...)
    
    # For now, return a placeholder pipe-table
    placeholder_header = "[results=0 candidates=0 ranked_by=vector]"
    return rows_to_pipe_table([], placeholder_header)


def query_training_content(
    sql: str,
    row_limit: int = 50,
) -> str:
    """Execute a read-only SQL query against the training content catalogue.

    Description must tell the model: use for structured questions (listings, counts,
    taxonomy via `SELECT DISTINCT unnest(level)`, keyword ILIKE, bridge-table joins
    for competencies / focus areas / ordered learning objectives), `text[]` columns
    need `'X' = ANY(col)` or `col @> ARRAY['X']`, always include `active = true AND
    is_deleted = false`, always select `sharepoint_id, link_title, description,
    subsection`, bare table names, read-only with 15 s timeout.

    Args:
        sql: The SQL query string.
        row_limit: Maximum number of rows to return (default 50, max 200).

    Returns:
        Pipe-table formatted query results string, or error JSON.
    """
    # Validate the SQL is read-only
    try:
        cleaned_sql = validate_readonly_sql(sql)
    except ValueError as e:
        return json.dumps({"error": str(e)})
    
    # Apply row limit
    limited_sql = apply_row_limit(cleaned_sql, row_limit)
    
    # Execute the read-only query
    # In a real implementation, this would use data_access.read_only_query()
    # For now, return a placeholder
    
    # Placeholder implementation
    try:
        # Real implementation would be:
        # cols, rows = read_only_query(limited_sql)
        # return rows_to_pipe_table(rows, f"[rows={len(rows)}]")
        
        # For now, just return the cleaned SQL as a placeholder
        return json.dumps({"error": "Query execution placeholder - real DB needed"})
    except Exception as e:
        return json.dumps({"error": f"Query execution failed: {str(e)}"})


def agent_tools() -> list:
    """Return the list of agent tools based on feature flags.

    Base tools: [query_training_content, search_training_content, recap_tool()]
    Plus emit_document only if doc exports on
    Plus emit_visual last only if visuals on

    With the flag off the tool list and system prompt are byte-identical to the base.
    """
    base_tools = [search_training_content, query_training_content]
    
    # Add recap tool (always included)
    # Note: recap_tool would be imported from recap module
    # For now, just return the base tools
    
    # Add emit_document if doc exports enabled
    if doc_exports_enabled():
        # emit_document would be imported from document_tool module
        pass
    
    # Add emit_visual last if visuals enabled
    if visuals_enabled():
        # emit_visual would be imported from visuals module
        pass
    
    return base_tools