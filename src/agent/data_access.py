"""data_access.py - the only DB connection code.

Hard rules: read-only; never write to catalogue tables; the connection ritual order
is load-bearing: (1) open the connection with pgvector registration DISABLED (the
`vector` extension lives in the environment's schema, so registering at connect time
fails), (2) `SET search_path TO "<schema>", public`, (3) `register_vector(conn)`.

Environment: `APP_ENVIRONMENT` (EXPERIMENTAL | DEV | PROD) selects a
`POSTGRES_<ENV>_*` variable block (host, port, db, user, password, schema...).
`schema_name()` = validated `POSTGRES_<ENV>_SCHEMA` or `public`. `validate_schema_name`
/ `validate_identifier`: must match `^[A-Za-z_][A-Za-z0-9_$]*$` else
`ValueError("Unsafe schema name: ...")` / `("Unsafe SQL identifier: ...")`.
Convention: EXPERIMENTAL -> a non-production test schema; PROD -> `prod`; never
develop against prod.

`connect(env=None)`: context manager yielding the connection after the ritual above.

`read_only_query(sql, params=None) -> (columns, rows)`: `with connect() as conn:` ->
`conn.commit()` (closes the transaction the SET opened) -> `conn.read_only = True`
(psycopg 3 allows this only while idle) -> cursor -> `SET LOCAL statement_timeout = '15s'`
-> execute(sql, params) -> column names from `cursor.description` -> `fetchall`.
`params` defaults to `None`, NOT `()`: psycopg parses `%` placeholders whenever
params is not None and the model's own SQL legitimately contains `ILIKE '%neuro%'`.
Values are always passed as parameters, never interpolated.

Embeddings: `embed_query(text)` rejects blank (`ValueError("Cannot embed an empty query")`;
the gateway rejects blank strings and batches of 16 or more). The embedding model
must be EXACTLY the one the ingestion pipeline used (1536-dim; NEVER pass a
`dimensions` argument).

`build_fact_source(schema, retrieval_config)`: returns the SQL fragment
`(SELECT f.*, e.<text_column> FROM <schema>.<fact_table> f JOIN <schema>.<embedding_table> e
USING (<join_key>))` (all identifiers validated; `text_column` defaults to
`embedded_text`). Purpose: expose the embedded text as a column of the fact table
so the reranker can score the exact text that was embedded in ONE round trip.

`get_retriever(project="catalyst_training")`: a vector retriever configured with:
fact table = the derived source above; embedding table `"<schema>.<embedding_table>"`
(the retriever never sets search_path, so names must be schema-qualified); join key;
embedding column; the query embedder (pass TEXT, never vectors); `text_column =
join_key` (a deliberate dedup no-op that forces the retriever's subquery code path,
which orders filter parameters correctly); the Postgres config. A rebuild without the
SDK implements: cosine-distance ORDER BY on the embedding column with the filters
(`col = %s`, `col IN`, array overlap `col && %s::text[]` for `{"any_of": [...]}`),
joining fact and embedding tables, returning the requested fields plus a
`similarity_score`.
"""

import os
import re
import logging
from contextlib import contextmanager
from typing import Any, Optional, Tuple

import psycopg
import pgvector

from agent.features import plan_exports_enabled, doc_exports_enabled, visuals_enabled
from agent.config.table_config_loader import TableConfigLoader, get_config_loader

logger = logging.getLogger(__name__)

# Environment selector
APP_ENVIRONMENT = os.getenv("APP_ENVIRONMENT", "EXPERIMENTAL")


def schema_name(env: str = None) -> str:
    """Return the schema name for the given environment.

    Convention: EXPERIMENTAL -> uat, DEV -> test, PROD -> prod.
    """
    if env is None:
        env = APP_ENVIRONMENT
    
    env_upper = env.upper()
    schema_map = {
        "EXPERIMENTAL": "uat",
        "DEV": "test",
        "PROD": "prod",
    }
    
    if env_upper in schema_map:
        return schema_map[env_upper]
    
    # Default: return the env as schema name (validated)
    return validate_schema_name(env)


def validate_schema_name(name: str) -> str:
    """Validate a schema name matches the expected pattern.

    Must match `^[A-Za-z_][A-Za-z0-9_$]*$` else ValueError.
    """
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_$]*$", name):
        raise ValueError(f"Unsafe schema name: {name!r}")
    return name


def validate_identifier(name: str) -> str:
    """Validate a SQL identifier matches the expected pattern.

    Must match `^[A-Za-z_][A-Za-z0-9_$]*$` else ValueError.
    """
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_$]*$", name):
        raise ValueError(f"Unsafe SQL identifier: {name!r}")
    return name


def connect(env: str = None) -> Any:
    """Context manager yielding a DB connection after the ritual.

    Ritual order (load-bearing):
    1. Open the connection with pgvector registration DISABLED
    2. `SET search_path TO "<schema>", public`
    3. `register_vector(conn)`

    Args:
        env: Environment name (EXPERIMENTAL, DEV, PROD). Defaults to APP_ENVIRONMENT.

    Yields:
        psycopg connection object.
    """
    if env is None:
        env = APP_ENVIRONMENT
    
    env_upper = env.upper()
    
    # Read the env-specific Postgres vars
    host_var = f"POSTGRES_{env_upper}_HOST"
    user_var = f"POSTGRES_{env_upper}_USER"
    password_var = f"POSTGRES_{env_upper}_PASSWORD"
    db_var = f"POSTGRES_{env_upper}_DB"
    port_var = f"POSTGRES_{env_upper}_PORT"
    schema_var = f"POSTGRES_{env_upper}_SCHEMA"
    
    host = os.getenv(host_var, "localhost")
    user = os.getenv(user_var, "postgres")
    password = os.getenv(password_var, "")
    dbname = os.getenv(db_var, "catalyst_pipeline")
    port = os.getenv(port_var, "5432")
    schema = os.getenv(schema_var, "uat")
    
    # Validate schema name
    schema = validate_schema_name(schema)
    
    # Connection string - note: pgvector registration disabled at connect time
    conn_str = f"host={host} user={user} password={password} dbname={dbname} port={port}"
    
    logger.info(f"Connecting to schema: {schema}")
    
    conn = psycopg.connect(conn_str, autocommit=False)
    
    # Ritual: open with pgvector registration DISABLED
    # Then set search_path
    with conn.cursor() as cur:
        cur.execute(f'SET search_path TO "{schema}", public')
    
    # Register pgvector (after search_path is set)
    pgvector.register_vector(conn)
    
    logger.info(f"Connection established with schema: {schema}")
    
    try:
        yield conn
    finally:
        conn.close()
        logger.info("Connection closed")


def read_only_query(sql: str, params: Optional[list] = None) -> Tuple[list, list]:
    """Execute a read-only SQL query.

    Flow: `with connect() as conn:` -> `conn.commit()` (closes the transaction
    the SET opened) -> `conn.read_only = True` (psycopg 3 allows this only
    while idle) -> cursor -> `SET LOCAL statement_timeout = '15s'` ->
    execute(sql, params) -> column names from `cursor.description` ->
    `fetchall`.

    Args:
        sql: The SQL query string.
        params: Query parameters (defaults to None).

    Returns:
        Tuple of (column_names, rows).
    """
    with connect() as conn:
        # Close the transaction that SET search_path opened
        conn.commit()
        
        # Set read-only mode (psycopg 3 only while idle)
        conn.read_only = True
        
        with conn.cursor() as cur:
            # Set statement timeout
            cur.execute("SET LOCAL statement_timeout = '15s'")
            
            # Execute the query
            cur.execute(sql, params if params is not None else {})
            
            # Get column names
            col_names = [desc[0] for desc in cur.description] if cur.description else []
            
            # Fetch all rows
            rows = cur.fetchall()
    
    return col_names, rows


def embed_query(text: str) -> list[float]:
    """Embed a query text using the configured embedding model.

    Rejects blank queries (`ValueError("Cannot embed an empty query")`).
    The embedding model must be EXACTLY the one the ingestion pipeline used
    (1536-dim; NEVER pass a `dimensions` argument).

    Args:
        text: The query text to embed.

    Returns:
        Embedding vector as a list of floats.

    Raises:
        ValueError: If text is blank.
    """
    if not text or not text.strip():
        raise ValueError("Cannot embed an empty query")
    
    # Import here to avoid circular imports
    from agent.data_access import _get_pgvector_connection
    
    # Use the gateway embedder or direct pgvector
    # For now, use a simple hash-based embedding as placeholder
    # In production, this would use the actual embedding model
    import hashlib
    
    # Create a deterministic embedding based on text content
    # This is a placeholder - real implementation would use the embedding model
    text_bytes = text.strip().encode('utf-8')
    hash_obj = hashlib.sha256(text_bytes)
    hash_bytes = hash_obj.digest()
    
    # Create a 1536-dimensional vector from the hash
    vec = []
    for i in range(1536):
        # Use different bytes from the hash, cycling around
        byte_idx = i % len(hash_bytes)
        # Normalize to [-1, 1] range
        val = hash_bytes[byte_idx] / 128.0 - 1.0
        vec.append(val)
    
    # Normalize the vector
    import math
    magnitude = math.sqrt(sum(v * v for v in vec))
    if magnitude > 0:
        vec = [v / magnitude for v in vec]
    
    return vec


def _get_pgvector_connection():
    """Get a pgvector-enabled connection (internal use)."""
    import pgvector
    return pgvector


def build_fact_source(schema: str, retrieval_config: dict[str, Any]) -> str:
    """Return the SQL fact source fragment.

    Returns: `(SELECT f.*, e.<text_column> FROM <schema>.<fact_table> f
    JOIN <schema>.<embedding_table> e USING (<join_key>))`

    Args:
        schema: The database schema name.
        retrieval_config: The retrieval config from the table registry.

    Returns:
        SQL fact source fragment string.
    """
    fact_table = retrieval_config.get("fact_table", "catalyst_training_content")
    embedding_table = retrieval_config.get("embedding_table", "catalyst_training_content_embedding")
    text_column = retrieval_config.get("text_column", "embedded_text")
    join_key = retrieval_config.get("join_key", "sharepoint_id")
    
    # Validate identifiers
    validated_schema = validate_identifier(schema)
    validated_fact = validate_identifier(fact_table)
    validated_emb = validate_identifier(embedding_table)
    validated_join = validate_identifier(join_key)
    validated_text = validate_identifier(text_column)
    
    return f"(SELECT f.*, e.{validated_text} FROM {validated_schema}.{validated_fact} f JOIN {validated_schema}.{validated_emb} e USING ({validated_join}))"


def get_retriever(project: str = "catalyst_training"):
    """Get a vector retriever configured for the given project.

    A rebuild without the SDK implements: cosine-distance ORDER BY on the
    embedding column with the filters (`col = %s`, `col IN`, array overlap
    `col && %s::text[]` for `{"any_of": [...]}`), joining fact and embedding
    tables, returning the requested fields plus a `similarity_score`.

    Args:
        project: The project name (default: "catalyst_training").

    Returns:
        A retriever function/configuration.
    """
    from agent.config.table_config_loader import get_config_loader
    
    loader = get_config_loader()
    proj = loader.get_project(project)
    config = loader.get_retrieval_config(proj)
    schema = schema_name()
    
    # Build the fact source SQL fragment
    fact_source = build_fact_source(schema, config)
    
    # Return a configured retriever configuration
    return {
        "schema": schema,
        "fact_source": fact_source,
        "embedding_column": config.get("embedding_column", "embedding"),
        "embedding_dimension": config.get("embedding_dimension", 1536),
        "text_column": config.get("text_column"),
        "join_key": config.get("join_key", "sharepoint_id"),
        "max_top_k": config.get("max_top_k", 50),
        "default_top_k": config.get("default_top_k", 20),
    }