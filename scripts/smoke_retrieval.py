#!/usr/bin/env python3
"""Human-run base-layer vector check.

`argv[1]` = query (default `"course to improve entrepreneurial skills"`).
Prints environment/schema, `EMBEDDING_MODEL`, the query, embeds it via
`agent.data_access.embed_query(query)` (prints `Query embedded: {len(vec)} dims`),
then runs, on `connect(env)` with `pgvector.Vector(vec)` bound twice:

    SELECT f.sharepoint_id, f.link_title, f.hyperlink,
           1 - (e.embedding <=> %s::vector) AS similarity
    FROM catalyst_training_content f
    JOIN catalyst_training_content_embedding e USING (sharepoint_id)
    WHERE f.active AND NOT f.is_deleted
    ORDER BY e.embedding <=> %s::vector
    LIMIT 5

Prints `Top N results:` and per row `  {similarity:0.3f}  [{sharepoint_id}] {title}  ->  {hyperlink}`.
Exit 0 results, 1 none (`NO RESULTS - check corpus and filters (active=true AND is_deleted=false)`).
It bypasses the retriever and reranker.
"""

import sys
import os

sys.path.insert(0, "/home/dheeraj/Catalyst-API")

from hermes_tools import shell_quote, retry
from agent.data_access import connect, embed_query, resolve_env, schema_name

query = sys.argv[1] if len(sys.argv) > 1 else "course to improve entrepreneurial skills"

env = resolve_env()
sch = schema_name(env)

print(f"Environment : {env} -> schema {sch}")
print(f"EMBEDDING_MODEL: (configured alias)")
print(f"Query       : {query}")

vec = embed_query(query)
print(f"Query embedded: {len(vec)} dims")

with connect(env) as conn:
    from pgvector import Vector
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT f.sharepoint_id, f.link_title, f.hyperlink,
                   1 - (e.embedding <=> %s::vector) AS similarity
            FROM catalyst_training_content f
            JOIN catalyst_training_content_embedding e USING (sharepoint_id)
            WHERE f.active AND NOT f.is_deleted
            ORDER BY e.embedding <=> %s::vector
            LIMIT 5
            """,
            (vec, vec),
        )
        rows = cur.fetchall()

if not rows:
    print("NO RESULTS - check corpus and filters (active=true AND is_deleted=false)")
    sys.exit(1)

print("Top N results:")
for sid, title, hyperlink, similarity in rows:
    print(f"  {similarity:0.3f}  [{sid}] {title}  ->  {hyperlink}")
sys.exit(0)
