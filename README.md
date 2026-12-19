# CATALYST - Agent, UI & API

AI agent (LangChain `create_agent`), Streamlit chat UI and FastAPI service that recommend training content; read-only consumer of the pipeline repo's Postgres (pgvector) tables (DDL truth: the pipeline repo's `sql/schema/*.sql`). Points to `CLAUDE.md`, `docs/api.md`, `docs/examples_questions.md`.

## Setup (PowerShell)

```powershell
uv venv --python 3.12
uv sync
Copy-Item .env.example .env then fill (same names as the pipeline's .env)
uv run --no-sync python scripts/setup_chat_history.py once per schema.
"Always run with `uv run --no-sync`."
```

## Environments

| Environment | Schema | Description |
|---|---|---|
| EXPERIMENTAL | `uat` | Development and all verification |
| DEV | `test` | Pre-prod |
| PROD | `prod` | Production, never from dev |
| public | exists but holds only the `vector` extension | `connect()` appends it to `search_path` |

## Verify

- pytest unit
- pytest `-m integration`
- `smoke_retrieval.py`
- `smoke_rerank.py` (rerank entitlement)
- `diagnose_retrieval.py "<query>" --find "<title substring>"`
- `ruff check`
- `mypy`

## Run the agent (CLI)

```bash
python -m agent.graph         # REPL with /new, /exit
scripts/run_examples.py       # Product scenarios
```

Optional env list: `CATALYST_CHAT_MODEL`, `CATALYST_STREAMING`, `CATALYST_RERANK`/`CATALYST_RERANK_MODEL`, `CATALYST_CANONICAL_LINKS`, `LANGSMITH_*`, `AGENT_LOG_LEVEL=DEBUG` for verbose tool logs.

## Run the Streamlit app

```bash
uv run --no-sync streamlit run app.py
```

Features: tool log, journey recap cards (PDF/Excel/calendar/manager message with `CATALYST_PLAN_EXPORTS=1`), agent charts/diagrams with `CATALYST_VISUALS=1`, conversation list; UI language selector changes chrome only; durable conversations in `chat_conversations`/`chat_messages` (+ `chat_preferences`), replayed exactly, reopened threads re-injected once; `CATALYST_CHAT_HISTORY=0` for RAM-only; history owner from `CATALYST_USER_ID` else the Posit Connect user header else the OS user; store failure degrades gracefully.

## Run the API

```bash
uv run --no-sync uvicorn api.app:app --port 8000
scripts/smoke_api.py
```

Endpoints: `GET /api/agent/health`, `GET /api/agent/ready` (503 until loaded), `POST /api/agent/query` `{"message","thread_id"?}` -> `{"answer","thread_id","tools_used","timestamp"}`, `POST /api/agent/query/stream` (same body + optional `"stream_tools": true`) -> SSE.

Streaming contract table (one JSON object per `data:` line, `text/event-stream`):

| event | data | when |
|---|---|---|
| `start` | `{thread_id, timestamp}` | always first |
| `thought` / `tool_start` / `tool_end` | `{text}` / `{call_id, name, args}` / `{call_id, name, failed, elapsed_ms}` | only with `stream_tools: true` |
| `answer` | `{delta}`, append in order | always; per token by default, ONE delta with the whole answer when the server runs `CATALYST_STREAMING=0`; deltas carry raw `[title](item:<id>)` tokens (not URLs) - ALWAYS replace the streamed text with `done.answer`, the only text with resolved links (and `done.tools_used[].args` carries the resolved journey card) |
| `done` | the full `/query` response (sanitised `answer`, `tools_used` regardless of the flag) | last, on success |
| `error` | `{error, message, details}` | last, on failure (HTTP status already 200) |

`: ping` comment lines every 15 s of silence; a disconnecting client does not abort the turn. A `curl -N -X POST .../api/agent/query/stream -H "Content-Type: application/json" -d '{"message": "...", "stream_tools": true}'` example. Memory is per-process (`InMemorySaver`): restarts clear it, it does not span replicas (a Postgres checkpointer via `POSTGRES_URI` is the future fix); concurrent requests on one `thread_id` interleave state (send one at a time - accepted v1 limitation); errors always use `{"error","message","details"}` with 400/401/404/503/500 (before the first byte on the stream endpoint, afterwards as the `error` event); Postman collection in `postman/`; optional env `CATALYST_API_PORT`, `CATALYST_API_ENFORCE_AUTH` (Entra validation; required when `CATALYST_ENV` is dev/uat/prod), `ENTRA_*`, `TOKEN_BROKER_*` (see `docs/api.md#authentication`). The API is not deployed yet; the Containerfile builds it as one image from the repo alone because the SDK wheel is committed in `vendor/`.

## Deploy the Streamlit app (Posit Connect)

```powershell
deploy.ps1 -WhatIf    # preview
deploy.ps1              # main -> prod, other -> dev
copy_app_env.ps1 -To dev -DryRun
```

Connect cannot reach the internal git host so the SDK ships as a wheel built from the commit this venv has installed; needs `POSIT_CONNECT_SERVER` / `POSIT_CONNECT_API_KEY`.

## Layout

- `config/`
- `src/agent/`
- `src/streamlit_app/`
- `src/api/`
- `sql/`
- `scripts/`
- `tests/`
- `postman/`
- `.claude/skills/`
- `docs/`
