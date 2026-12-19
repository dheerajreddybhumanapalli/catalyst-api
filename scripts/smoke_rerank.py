#!/usr/bin/env python3
"""Rerank entitlement probe (read-only).

`argv[1]` query (same default), `top_k = 10`. Imports from `agent.rerank`:
`RERANK_TEXT_FIELD, _document_text, _get_cached_reranker, candidate_k, effective_rerank_model`
from `agent.tools`: `PROJECT, _get_cached_retriever, merge_filters`. Steps:
print env/schema, rerank model, query, `top_k`, candidate count
`candidate_k(top_k, max_top_k)` (cap from `get_retrieval_config(PROJECT)["max_top_k"]`);
fields = default fields + `RERANK_TEXT_FIELD`; retrieve `candidate_k` rows with
`filters=merge_filters(None)`; no rows -> print `NO CANDIDATES - ...` exit 1; print each row's
`[chars] title[:60]` and how many have blank text; documents = non-empty `_document_text(row)`;
fewer than 2 -> `FEWER THAN 2 usable documents - the agent would skip reranking` exit 1; print the POST URL
`reranker.reranker_client._invocations_url(effective_rerank_model())`; call
`reranker.rerank(query, documents, top_n=top_k)` (note argument order); on any exception print
`RERANK FAILED: {type}: {exc}` plus two hint lines and exit 2; on success print raw type, raw keys, usage,
latency, `top_n honoured`, then the reranked order with `rel=` and `cos=` (cosine printed as `n/a` when
`similarity_score` is not numeric - `dict.get`'s default only covers an absent key). Exit codes 0 / 1 / 2.
"""

import sys
import os

sys.path.insert(0, "/home/dheeraj/Catalyst-API")

from agent.rerank import (
    RERANK_TEXT_FIELD,
    _document_text,
    _get_cached_reranker,
    candidate_k,
    effective_rerank_model,
)
from agent.tools import PROJECT, _get_cached_retriever, merge_filters

query = sys.argv[1] if len(sys.argv) > 1 else "course to improve entrepreneurial skills"
top_k = int(sys.argv[2]) if len(sys.argv) > 2 else 10

from agent.data_access import resolve_env, schema_name
from gateway_sdk.env import Environment
env = resolve_env()
sch = schema_name(env)

print(f"Environment: {env} -> schema {sch}")
print(f"Rerank model: {effective_rerank_model()}")
print(f"Query       : {query}")
print(f"top_k       : {top_k}")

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
cand = candidate_k(top_k, max_candidates)
print(f"Candidate count: {cand}")

fields = ["sharepoint_id", "link_title", "description", RERANK_TEXT_FIELD]
retriever = _get_cached_retriever()
rows = retriever.retrieve(query, top_k=cand, fields=fields, filters=merge_filters(None))

if not rows:
    print("NO CANDIDATES - check corpus and filters (active=true AND is_deleted=false)")
    sys.exit(1)

print(f"Retrieved {len(rows)} rows")
blank_count = 0
for i, row in enumerate(rows):
    text = _document_text(row)
    if not text.strip():
        blank_count += 1
    title_short = (row.get("link_title") or "")[:60]
    print(f"  [{i}:{len(text)}chars] {title_short}")

documents = [row for row in rows if _document_text(row).strip()]
print(f"Documents with text: {len(documents)}")

if len(documents) < 2:
    print("FEWER THAN 2 usable documents - the agent would skip reranking")
    sys.exit(1)

reranker = _get_cached_reranker()
print(f"Reranker URL: {reranker.reranker_client._invocations_url(effective_rerank_model())}")

try:
    result = reranker.rerank(query, documents, top_n=top_k)
    print(f"RERANK SUCCEEDED")
    print(f"  type: {type(result)}")
    print(f"  keys: {list(result.keys()) if hasattr(result, 'keys') else 'N/A'}")
    print(f"  usage: {getattr(result, 'usage', 'N/A')}")
    print(f"  latency: {getattr(result, 'latency', 'N/A')}")
    print(f"  top_n honoured: {len(result.results) if hasattr(result, 'results') else 'N/A'}")
    
    for i, item in enumerate(result.results):
        rel = item.get("relevance_score", "n/a")
        cos = "n/a"
        print(f"  result[{i}]: rel={rel}, cos={cos}")
    
    print(f"RERANK OK - top_n honoured: {len(result.results)}")
    sys.exit(0)

except Exception as e:
    print(f"RERANK FAILED: {type(e).__name__}: {e}")
    print("Hint 1: check CATALYST_RERANK and CATALYST_RERANK_MODEL env vars")
    print("Hint 2: verify the reranker endpoint is accessible")
    sys.exit(2)
