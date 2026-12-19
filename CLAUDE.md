Consumer-side counterpart to the `catalyst_pipeline` repo. This repo builds the CATALYST agent (Phase 1), Streamlit UI (Phase 2) and API (Phase 3) over the pipeline's Postgres tables.

**Read-only database.** Never write to `catalyst_*` tables, never run DDL, never add indexes; schema changes belong to the pipeline repo. Sole exception: this repo owns `chat_conversations`, `chat_messages` (chat history) and `chat_preferences` (per-user UI language), created once per target schema by `scripts/setup_chat_history.py` from `sql/*.sql` (one file per table, applied in filename order) - the only DDL in the repo. The exception covers `chat_*` only.

**Every content query filters `active = true AND is_deleted = false`.** Inactive items are embedded too, so an unfiltered vector search surfaces retired content.

**Query embeddings use exactly the configured embedding alias** `<EMBEDDING_MODEL_ALIAS>` (an OpenAI text-embedding-3-small class model, 1536 dimensions; never pass `dimensions=`). The gateway rejects blank strings and batches of 16 or more. The chat model is a different family (`<DEFAULT_CHAT_MODEL_ALIAS>`) used over the Responses API through the SDK's Responses chat model; it may only be overridden by another Responses-API alias.

**Connection ritual order** (only `src/agent/data_access.py` implements it): open the connection with pgvector registration disabled -> `SET search_path TO "<schema>", public` -> `register_vector(conn)`.

**EXPERIMENTAL is the only environment for development.** `APP_ENVIRONMENT=EXPERIMENTAL`, whose schema is whatever `POSTGRES_EXPERIMENTAL_SCHEMA` names (currently `uat`). All five schemas live in one database with one writable credential, so never point dev work at `prod`. `PROD` maps to schema `prod`, not `public`; `public` holds no `catalyst_*` tables, only the `vector` extension.

**The Gateway SDK is never in `pyproject.toml`.** `uv sync` removes it; reinstall it last with the four extras (`generator,storage,embedder,reranker`; since SDK 0.3.0 the bare package only carries `python-dotenv` + `pydantic`). The API needs SDK >= 0.4.0 (its `agents` subpackage).

**Always `uv run --no-sync`.** A bare `uv run` re-syncs and uninstalls the SDK. Every `load_dotenv()` call in `src/` passes `override=True`, otherwise a token exported in the launching shell beats a refreshed `.env` and the only symptom is a gateway 403. This is deploy-safe because `deploy.ps1` excludes `.env` from the bundle. (`tests/unit/test_env_loading.py` pins it, see 1.18.)

**Tools return strings; errors are `json.dumps({"error": ...})`, never raised.** The SQL tool is SELECT/WITH-only on a read-only connection; the retrieval tool merges `active`/`is_deleted` after caller filters; table names are never LLM-supplied arguments.

Also in CLAUDE.md, a "Commands" list (exact commands in 1.12, 1.13 and the README) and a "Conventions" list (1.6). The final line of CLAUDE.md names reference repos for patterns: an earlier agent/Streamlit project and the sibling content-API project.
