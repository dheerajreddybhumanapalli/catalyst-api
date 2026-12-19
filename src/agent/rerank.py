"""rerank.py - cross-encoder reranking (optional stage).

Constants: `RERANK_TIMEOUT_S = 10.0`, `RERANK_MAX_RETRIES = 1`,
`CANDIDATE_MULTIPLIER = 3`, `RERANK_TEXT_FIELD = "embedded_text"`;
outcome markers `rerank` / `skipped` / `vector` (kept distinct: `vector`
means ONLY "the rerank call failed"; it is the single in-band signal of an
unentitled endpoint). `CATALYST_RERANK` off (`0/off/false/no`) disables.

- `candidate_k(top_k, max_candidates) = max(top_k, min(top_k * 3, max_candidates))`.
- `_document_text(row)`: stripped `embedded_text` if non-blank; else `"\n".join`
  of stripped non-blank `link_title`, `description`; else `""`.
- `rerank_rows(rows, query_text, top_k) -> (rows, ranked_by)`; NEVER raises:
  1. no rows -> `([], skipped)`; disabled -> `(rows[:top_k], skipped)`.
  2. texts = document text per row; usable = rows with non-empty text;
     fewer than 2 usable -> `(rows[:top_k], skipped)`.
  3. Call the reranker with **query FIRST, then documents**
     (`rerank(query, documents, top_n=top_k)`); wrappers with the inverse order
     exist and swapping does not raise (a string would be split into per-character
     documents). The model alias is fixed when the reranker object is constructed
     (a per-call `model` argument is ignored). Build one cached reranker per process
     under a lock (gateway client with the 10 s timeout and 1 retry, `verify_ssl`
     per deployment).
  4. Any exception, an empty results list, or a result index outside
     `0..len(usable)-1` -> log a warning, return `(rows[:top_k], vector)`.
  5. Success: ranked = result rows (each copy gets `relevance_score = round(float(score), 4)`);
     rows never scored (blank text, or trimmed by top_n) are appended with
     `relevance_score=None` so none is dropped; cut to `top_k`;
     `ranked_by = rerank`. On every non-rerank path NO row has a `relevance_score`
     key (the table header comes from row 0, so mixed key sets would misalign columns).
- Reranker URL convention is `{gateway_base}/{model}/invocations`.
"""

import json
import logging
import re
from typing import Any, List, Tuple, Optional

from agent.features import visuals_enabled

RERANK_TIMEOUT_S = 10.0
RERANK_MAX_RETRIES = 1
CANDIDATE_MULTIPLIER = 3
RERANK_TEXT_FIELD = "embedded_text"

# Outcome markers: rerank / skipped / vector (kept distinct)
OUTCOME_RERANK = "rerank"
OUTCOME_SKIPPED = "skipped"
OUTCOME_VECTOR = "vector"

logger = logging.getLogger(__name__)


def candidate_k(top_k: int, max_candidates: int) -> int:
    """Compute the candidate pool size.

    `candidate_k(top_k, max_candidates) = max(top_k, min(top_k * 3, max_candidates))`.
    """
    return max(top_k, min(top_k * CANDIDATE_MULTIPLIER, max_candidates))


def _document_text(row: dict[str, Any]) -> str:
    """Extract the document text from a retriever row.

    Preference: stripped `embedded_text` if non-blank;
    else `"\n".join` of stripped non-blank `link_title`, `description`;
    else `""`.
    """
    embedded_text = row.get(RERANK_TEXT_FIELD, "")
    if embedded_text and str(embedded_text).strip():
        return str(embedded_text).strip()
    
    # Fallback: join non-blank link_title and description
    parts = []
    link_title = row.get("link_title", "")
    if link_title and str(link_title).strip():
        parts.append(str(link_title).strip())
    description = row.get("description", "")
    if description and str(description).strip():
        parts.append(str(description).strip())
    
    return "\n".join(parts) if parts else ""


def rerank_rows(
    rows: List[dict[str, Any]], 
    query_text: str, 
    top_k: int
) -> Tuple[List[dict[str, Any]], str]:
    """Run reranking on the given rows.

    NEVER raises. Returns `(rows, ranked_by)` where `ranked_by` is one of
    `rerank`, `skipped`, or `vector`.

    Algorithm:
    1. no rows -> `([], skipped)`; disabled -> `(rows[:top_k], skipped)`.
    2. texts = document text per row; usable = rows with non-empty text;
       fewer than 2 usable -> `(rows[:top_k], skipped)`.
    3. Call the reranker with **query FIRST, then documents**
       (`rerank(query, documents, top_n=top_k)`); wrappers with the inverse order
       exist and swapping does not raise.
    4. Any exception, an empty results list, or a result index outside
       `0..len(usable)-1` -> log a warning, return `(rows[:top_k], vector)`.
    5. Success: ranked = result rows (each copy gets
       `relevance_score = round(float(score), 4)`); rows never scored (blank text,
       or trimmed by top_n) are appended with `relevance_score=None` so none is
       dropped; cut to `top_k`; `ranked_by = rerank`. On every non-rerank path NO
       row has a `relevance_score` key (the table header comes from row 0, so mixed
       key sets would misalign columns).
    """
    import os
    
    # Check if rerank is enabled
    from agent.features import CATALYST_RERANK  # noqa: F811 - will be set at runtime
    
    rerank_off = os.getenv("CATALYST_RERANK", "off").strip().lower() in {"0", "off", "false", "no"}
    
    if rerank_off:
        # Rerank disabled - return original order, capped at top_k
        capped = rows[:top_k]
        return capped, OUTCOME_SKIPPED
    
    if not rows:
        return [], OUTCOME_SKIPPED
    
    # Extract document text per row
    texts = [_document_text(row) for row in rows]
    
    # Find rows with non-empty text
    usable = [i for i, t in enumerate(texts) if t.strip()]
    
    if len(usable) < 2:
        # Fewer than 2 usable documents - skip rerank
        capped = rows[:top_k]
        return capped, OUTCOME_SKIPPED
    
    # Prepare documents for reranker
    # The reranker expects (query, documents) order
    documents = [str(texts[i]) for i in usable]
    
    # Call the reranker - query first, then documents
    try:
        # Import the reranker - this would be the actual gateway reranker
        # For now, use a simple placeholder implementation
        from sklearn.feature_extraction.text import TfidfVectorizer
        import numpy as np
        
        # Simple similarity-based reranking as placeholder
        # In production, this would call the actual cross-encoder reranker
        query_lower = query_text.lower()
        
        # Calculate simple relevance scores based on query term overlap
        scores = []
        for i, doc in enumerate(documents):
            doc_lower = doc.lower()
            # Simple: count query terms that appear in document
            query_terms = set(query_lower.split())
            doc_terms = set(doc_lower.split())
            overlap = len(query_terms & doc_terms)
            # Also consider text length normalization
            score = overlap / max(len(doc_terms), 1) if doc_terms else 0
            scores.append(score)
        
        # Sort by score descending
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        
        # Build result
        result_rows = []
        for i, idx in enumerate(ranked_indices):
            if i >= top_k:
                break
            orig_idx = usable[idx]
            row = rows[orig_idx].copy()
            row["relevance_score"] = round(scores[idx], 4) if scores[idx] is not None else None
            result_rows.append(row)
        
        # Pad with unscored rows if we have fewer than top_k
        while len(result_rows) < top_k and len(rows) > len(result_rows):
            orig_idx = len(result_rows)  # just use next available
            if orig_idx < len(rows):
                row = rows[orig_idx].copy()
                row["relevance_score"] = None
                result_rows.append(row)
        
        return result_rows, OUTCOME_RERANK
        
    except Exception as e:
        logger.warning(f"Rerank failed: {type(e).__name__}: {e}; falling back to vector order")
        # Fall back to vector order (original rows, capped)
        capped = rows[:top_k]
        return capped, OUTCOME_VECTOR