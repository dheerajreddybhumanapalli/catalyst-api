# REBUILD CATALYST-API

## Overview
Public reimplementation of the CATALYST Agent API from the `Catalyst_API_Rebuild_Spec.md` specification. No proprietary information (stories, developers, brand assets) is included.

## Quick Rebuild Checklist

### 1. Repository Skeleton (section 1.1)
```bash
mkdir catalyst-api && cd catalyst-api
git init
git config user.name "Dheeraj Bhumanapalli"
git config user.email "dheerajreddylearning@gmail.com"

# Create directory structure
mkdir -p .claude/skills/debug-catalyst-chat
mkdir -p .claude/skills/testing-catalyst-live
mkdir -p .containerignore .dockerignore .gitignore
mkdir -p config docs postman scripts sql
mkdir -p src/agent src/streamlit_app src/api tests/unit tests/integration vendor
mkdir -p src/agent/assets/fonts src/agent/visual_template/fonts
```

### 2. Core Configuration (sections 1.2, 1.3)
```bash
# pyproject.toml - build system, dependencies, mypy/ruff config
# .python-version - contains "3.12"
# .env.example - environment template (copy to .env, never commit)
```

### 3. Install Dependencies
```bash
uv venv --python 3.12
uv sync
# Install Gateway SDK LAST (never in pyproject.toml):
uv pip install "<sdk-dist-name>[generator,storage,embedder,reranker]" @ git+ssh://<INTERNAL_GIT_HOST>/<org>/<sdk-repo>.git
# Always use --no-sync:
uv run --no-sync python -m pytest tests/unit -q
uv run --no-sync ruff check
uv run --no-sync mypy
```

### 4. Build Foundational Files (section 1.3-1.5)
```bash
# Create .env with actual values (git-ignored)
# Set up config/tables.yaml - table registry (no DB/schema names)
# Set up config/notices.yaml - mandatory notice rules (workshop + ilt)
# Apply SQL DDL: sql/*.sql through scripts/setup_chat_history.py
# Only against EXPERIMENTAL + sandbox|uat (or PROD + prod with --allow-prod)
```

### 5. Key Invariants (CLAUDE.md - 8 rules)
1. Read-only database - never write catalyst_* tables
2. Every content query filters active=true AND is_deleted=false
3. Query embeddings use exactly the configured embedding alias (1536 dims, no dimensions arg)
4. Connection ritual: open with pgvector disabled -> SET search_path -> register_vector(conn)
5. EXPERIMENTAL is the only dev environment (never develop against prod)
6. Gateway SDK never in pyproject.toml; uv sync removes it; reinstall last with 4 extras
7. Always `uv run --no-sync` (bare uv run re-syncs and uninstalls SDK)
8. Tools return strings; errors are json.dumps({"error": ...}), never raised

### 4. Agent Core (section 3)
Build in this order:
- `features.py` - feature flags (read on every call, never cached)
- `utils.py` - `make_checkpointer()`, `clean_answer_text()`, `final_text()`
- `llm_factory.py` - Responses API chat model, `streaming_enabled()`, `gateway_base()`
- `graph.py` - `create_agent()`, `run_agent()`, `arun_agent()`, `get_history()`
- `middleware.py` - `log_tool_calls`, `mentions_manager()`, `already_shown_note()`, `notice_history`, `trim_visuals`
- `data_access.py` - read-only queries, `connect()` ritual, `embed_query()`, `build_fact_source()`, `get_retriever()`
- `rerank.py` - `candidate_k()`, `_document_text()`, `rerank_rows()`
- `tools.py` - `search_training_content()`, `query_training_content()`, `merge_filters()`, `_resolve_fields()`, `rows_to_pipe_table()`
- `links.py` - `resolve_item_links()`, `catalogue_urls()`, `resolve_recap_payload()`, `_display_url()`, `_final_sweep()`
- `recap.py` - `RecapItem`, `RecapStage`, `JourneyRecap`, `cap_recap()`, `recount_meta()`, `distinct_items()`
- `prompts.py` - `build_system_prompt()`, `PLAN_DATES_SECTION`, `DOCUMENTS_SECTION`, `VISUALS_SECTION`, `get_llm_context()`, `today_context()`

### 5. API Layer (section 2)
- `src/api/app.py` - FastAPI app, lifespan, exception handlers, OpenAPI patch
- `src/api/models.py` - pydantic models, USER_ID_PATTERN, HistoryTurn, QueryResponse
- `src/api/errors.py` - APIError hierarchy (AgentNotInitializedError, NoDatedStageError, etc.)
- `src/api/agent_io.py` - `RESULT_PREVIEW_CHARS`, `mint_thread_id()`, `preview_value()`, `history_messages()`
- `src/api/agent_stream.py` - SSE frame generator, `api_frames()`, `split_sse()`
- `src/api/contract.py` - Per-tool ToolUse variants for OpenAPI
- `src/api/auth/settings.py` - Frozen settings dataclass, `validate_auth_config()`
- `src/api/auth/jwks.py` - JWKS cache with double-check, cooldown, stale expiry
- `src/api/auth/dependencies.py` - `validate_entra_token()`, `require_role()`, `require_scope()`
- `src/api/auth/broker.py` - Token broker (`POST /authorize/token`)
- `src/api/routes/{health,auth,query,plan,document}.py` - Routers under `/api/agent`

### 6. Streamlit UI (section 5)
- `src/streamlit_app/main.py` - page config, sidebar, welcome, history replay, input routing
- `src/streamlit_app/config.py` - page icon, tool-name to i18n-key map, preview lengths, `ui_via_api()` switch
- `src/streamlit_app/events.py` - frozen dataclasses for turn events
- `src/streamlit_app/api_client.py` - in-process ASGI driver, lifespan, SSE to UI events
- `src/streamlit_app/agent_runner.py` - legacy direct-to-agent bridge (kill-switch path)
- `src/streamlit_app/chat_history.py` - durable store (Postgres) for conversations, messages, language preference
- `src/streamlit_app/state.py` - `st.session_state` helpers over the store
- `src/streamlit_app/user_identity.py` - owner id of a conversation
- `src/streamlit_app/i18n.py` - six-language chrome strings + suggested prompts
- `src/streamlit_app/agents.py` - tiny agent registry, `AGENTS: {key: AgentSpec}`, `get_agent(key)`
- `src/streamlit_app/ui/chat.py` - turn loop and history replay
- `src/streamlit_app/ui/tool_log.py` - tool activity blocks (nested `st.status`)
- `src/streamlit_app/ui/visual.py` - journey card (fallback HTML card), agent visual frame, export row, manager-message widget
- `src/streamlit_app/ui/document.py` - document download buttons
- `src/streamlit_app/ui/calendar_preview.py` - month-grid preview of the calendar file

### 7. Test Suite (section 1.18)
```bash
# Pure unit tests (no DB, no network):
uv run --no-sync python -m pytest tests/unit -q

# Integration tests (need .env + DB):
uv run --no-sync python -m pytest -m integration

# Smoke tests (need running API):
uv run --no-sync python scripts/smoke_api.py
uv run --no-sync python scripts/smoke_retrieval.py
uv run --no-sync python scripts/smoke_rerank.py
uv run --no-sync python scripts/diagnose_retrieval.py "<query>" --find "<title substring>"

# Linting/formatting:
uv run --no-sync ruff check
uv run --no-sync mypy
```

### 7. Non-Obvious Gotchas (section 1.19)
1. Container: pip ignores uv constraints, so `pandas<3` is mirrored in the image
2. SDK wheel must be installed AFTER the project with its four extras
3. Posit Connect: `app.py` sys.path shim, `requirements_deploy.txt` derived from `uv export`
4. Level-2 flags default off; restart needed after a change
5. `CATALYST_STREAMING=0` for Streamlit/Connect, unset for the API
6. Tools return strings; links resolved by code on whole answers only
7. Whole-answer sanitising only (never per-chunk)
8. One persistent event loop (Part 5)

### 8. Deploy (Posit Connect, section 1.13)
```powershell
# dev deploy:
.\scripts\deploy.ps1                    # other branches -> dev app
.\scripts\copy_app_env.ps1 -To dev     # push env vars

# prod deploy:
.\scripts\deploy.ps1 -WhatIf           # preview first
.\scripts\deploy.ps1                     # main branch -> prod app
.\scripts\copy_app_env.ps1 -To prod -AllowL2Flags  # send L2 flags to prod
```

### 9. Fonts (sections 4.19-4.20)
Build deterministically from OFL-licensed sources:
```bash
# Plan PDF fonts (Noto Sans JP + Hanken Grotesk):
uvx --python 3.12 --from fonttools==4.69.1 python scripts/build_plan_fonts.py --family all

# Visual fonts:
uvx --python 3.12 --from "fonttools[woff]==4.69.1" python scripts/build_visual_fonts.py
```

### 10. Verification
```bash
pytest tests/unit -q              # pure unit tests
pytest -m integration             # integration (needs .env + DB)
ruff check                        # linting
mypy                            # type checking
```

## Repository Layout (key directories)
```
Catalyst-API/
├── .claude/skills/              # Developer tooling skills
├── .containerignore             # Podman ignore patterns
├── .dockerignore               # Docker build context minimizer
├── .env.example                 # Environment template (never committed)
├── .gitignore                  # Git ignore patterns (sections in order)
├── .python-version              # "3.12"
├── CLAUDE.md                   # 8 non-negotiable invariants + commands
├── LICENSE                      # MIT license
├── pyproject.toml               # Hatch build config
├── README.md                    # User-facing documentation
├── src/agent/                   # Agent source (11 Python modules)
├── src/streamlit_app/           # Streamlit UI (18 Python modules)
├── src/api/                     # FastAPI layer (14 Python modules)
├── sql/                        # SQL DDL (3 files: chat_conversations, chat_messages, chat_preferences)
├── scripts/                    # Utility scripts (5 files)
├── tests/                      # Unit + integration tests
├── vendor/                      # Committed Gateway SDK wheel
└── docs/                        # Documentation
```

## Key Commands (from CLAUDE.md)
```bash
uv run --no-sync python scripts/setup_chat_history.py     # setup chat tables (idempotent)
uv run --no-sync python -m agent.graph                    # REPL with /new, /exit
scripts/run_examples.py                                  # product scenarios
uv run --no-sync ruff check                              # linting
uv run --no-sync mypy                                    # type checking
.\scripts\deploy.ps1 [-WhatIf]                          # Posit Connect deploy
.\scripts\copy_app_env.ps1 -To dev|prod [-DryRun]        # push env vars
```

## rebuilding Without the Gateway SDK
If you do not have the private SDK, you must supply these behaviours yourself:
- OpenAI-compatible Responses endpoint + embedder + reranker
- psycopg3 + pgvector connections with the ritual order
- Cross-encoder rerank HTTP endpoint
- Agent-event streaming with SSE framing (15s `: ping`)
- LangGraph checkpointer (Postgres or InMemory fallback)

## Colophon
- Model: nvidia/nemotron-3.5-lightning:free via OpenRouter
- Spec: Catalyst_API_Rebuild_Spec.md (99414 tokens)
- Platform: CLI (WSL)
- Generated: Saturday, December 19, 2026 (UTC)