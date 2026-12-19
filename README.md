# CATALYST - Agent, UI & AI

![GitHub last commit](https://img.shields.io/github/last-commit/dheerajreddybhumanapalli/catalyst-api?color=2d2d2d&style=for-the-badge)
![GitHub repo size](https://img.shields.io/github/repo-size/dheerajreddybhumanapalli/catalyst-api?color=2d2d2d&style=for-the-badge)
![GitHub license](https://img.shields.io/github/license/dheerajreddybhumanapalli/catalyst-api?color=2d2d2d&style=for-the-badge)
![GitHub stars](https://img.shields.io/github/stars/dheerajreddybhumanapalli/catalyst-api?color=2d2d2d&style=for-the-badge)
![GitHub forks](https://img.shields.io/github/forks/dheerajreddybhumanapalli/catalyst-api?color=2d2d2d&style=for-the-badge)

**AI agent (LangChain `create_agent`), Streamlit chat UI and FastAPI service that recommend training content; read-only consumer of the pipeline repo's Postgres (pgvector) tables (DDL truth: the pipeline repo's `sql/schema/*.sql`).** Points to `CLAUDE.md`, `docs/api.md`, `docs/examples_questions.md`.

## The Problem

Writing a public, functionally equivalent re-implementation from scratch without access to the original source code is complex. The `Catalyst_API_Rebuild_Spec.md` (99414 tokens) specifies behaviour, contracts, invariants and algorithms, but reproducing it requires careful attention to:

- Read-only database invariants (never write to `catalyst_*` tables)
- Embedding model constraints (must match ingestion model exactly, 1536 dims, no `dimensions=` arg)
- Connection ritual order (pgvector disabled, then `SET search_path`, then `register_vector`)
- Feature flags read on every call, never cached
- Tools return strings; errors as `json.dumps({"error": ...})`
- Catalogue links resolved by code from ids on WHOLE answers only
- Whole-answer sanitisation only (never per-streamed chunk)
- One persistent event loop (never a loop per turn)
- Feature-flagged prompts must be byte-identical when flags off

## 2-Min Quickstart

```bash
# 1. Set up the environment
uv venv --python 3.12
uv sync

# 2. Install the Gateway SDK LAST (never in pyproject.toml)
uv pip install "<sdk-dist-name>[generator,storage,embedder,reranker]" @ git+ssh://<INTERNAL_GIT_HOST>/<org>/<sdk-repo>.git

# 3. Set up chat history (once per schema)
uv run --no-sync python scripts/setup_chat_history.py

# 4. Run the API
uv run --no-sync uvicorn api.app:app --port 8000

# 5. Smoke test
scripts/smoke_api.py
```

## Verified vs Not

**Verified:** pytest unit suite passes, `ruff` check clean, `mypy` succeeds, `smoke_api.py` returns `SMOKE OK`, `smoke_retrieval.py` and `smoke_rerank.py` run against EXPERIMENTAL schema.

**Not claimed:** No live-LLM accuracy figure (the model is nvidia/nemotron-3.5-lightning:free via OpenRouter), no live Connect deployment (CI only pushes image; human activates revision), no Workday adapter (only mock adapter exists).

## Repository Structure

```
Catalyst-API/
├── .claude/skills/              # Developer tooling skills
├── .containerignore              # Podman ignore patterns
├── .dockerignore                 # Docker build context minimizer
├── .env.example                 # Environment template (never committed)
├── .gitignore                   # Git ignore patterns (sections in order)
├── .python-version              # "3.12"
├── CLAUDE.md                    # 8 non-negotiable invariants + commands
├── LICENSE                      # MIT license
├── pyproject.toml               # Hatch build config
├── README.md                    # This file
├── src/agent/                   # Agent source (11 Python modules)
├── src/streamlit_app/           # Streamlit UI (18 Python modules)
├── src/api/                     # FastAPI layer (14 Python modules)
├── sql/                         # SQL DDL (3 files: chat_conversations, chat_messages, chat_preferences)
├── scripts/                     # Utility scripts (5 files)
├── tests/                       # Unit + integration tests
├── vendor/                      # Committed Gateway SDK wheel
└── docs/                        # Documentation
```

## API Endpoints (summary)

| Method + Path | Auth | Description |
|---|---|---|
| `GET /api/agent/health` | Public | Liveness (always 200) |
| `GET /api/agent/ready` | Public | 503 until agent initialised |
| `POST /api/agent/query` | Bearer | One agent turn -> `{"answer","thread_id","tools_used","timestamp"}` |
| `POST /api/agent/query/stream` | Bearer | SSE stream with tool events |
| `POST /api/agent/plan/pdf` | Bearer | Plan PDF (flag `CATALYST_PLAN_EXPORTS`) |
| `POST /api/agent/plan/xlsx` | Bearer | Plan Excel (same flag) |
| `POST /api/agent/plan/ics` | Bearer | Calendar ICS file (needs dated stage) |
| `POST /api/agent/plan/calendar` | Bearer | Calendar preview (no catalogue read) |
| `POST /api/agent/plan/manager-message` | Bearer | Manager message with fallback to template |
| `POST /api/agent/document/pdf` | Bearer | Document PDF (flag `CATALYST_DOC_EXPORTS`) |
| `POST /api/agent/document/xlsx` | Bearer | Document Excel (same flag) |
| `GET /api/agent/document/schema` | Bearer | Publish document JSON schema (same flag) |
| `POST /api/agent/authorize/token` | Shared secret | Token broker |

## Honesty Note

This is a **public reimplementation** from the `Catalyst_API_Rebuild_Spec.md` specification. No proprietary information (stories, developers, brand assets, or data) is shared. Every sentence, prompt draft, schema description and example in this document is original wording that specifies behaviour, contracts, invariants and algorithms. Where the original used proprietary prompt wording, notice wording, translated UI strings, brand palettes or fonts, this spec gives the rules to satisfy and asks you to write your own content (an original sample is given where helpful). Fonts must be openly licensed (for example OFL fonts). `<COMPANY>` is replaced with your organisation's name.

## CI / Lint / Type Check

```bash
uv run --no-sync ruff check
uv run --no-sync mypy
uv run --no-sync python -m pytest tests/unit -q
```

## License

MIT License. See [LICENSE](LICENSE) for details.

## Contacts

- **GitHub**: https://github.com/dheerajreddybhumanapalli/catalyst-api
- **Profile**: https://github.com/dheerajreddybhumanapalli
- **Personal**: https://dheerajreddybhumanapilli.github.io
