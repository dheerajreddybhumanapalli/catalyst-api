"""Feature flags (`features.py`), default OFF, read on every call, never cached.
Three flags: `CATALYST_PLAN_EXPORTS`, `CATALYST_DOC_EXPORTS`, `CATALYST_VISUALS`.
Enabled iff value stripped and lower-cased is in `{1, on, true, yes}`; default OFF.
The agent reads them when it is built (prompt and tool list fixed per process;
a flip needs a restart); routes and UI read them per request.
With every flag off the prompt and tool list are exactly the base ones.
Other flags with different defaults: `CATALYST_STREAMING` (default ON; off when
`0/off/false/no`), `CATALYST_RERANK` (same), `CATALYST_CANONICAL_LINKS` (default OFF,
on via 1/on/true/yes).
Rule for every module that loads env: `load_dotenv(override=True)` (a stale value
exported in the shell must not beat the `.env`). Only graph, llm_factory, data_access
and the API app/UI entry points may call it.
"""

import os


def _env_flag(name: str, default: str = "off") -> str:
    """Read an env var, strip + lower-case, return the raw value or default."""
    return os.getenv(name, default).strip().lower()


def plan_exports_enabled() -> bool:
    """CATALYST_PLAN_EXPORTS enabled iff `1/on/true/yes`."""
    return _env_flag("CATALYST_PLAN_EXPORTS") in {"1", "on", "true", "yes"}


def doc_exports_enabled() -> bool:
    """CATALYST_DOC_EXPORTS enabled iff `1/on/true/yes`."""
    return _env_flag("CATALYST_DOC_EXPORTS") in {"1", "on", "true", "yes"}


def visuals_enabled() -> bool:
    """CATALYST_VISUALS enabled iff `1/on/true/yes`."""
    return _env_flag("CATALYST_VISUALS") in {"1", "on", "true", "yes"}


# Other flags with different defaults (read elsewhere, not in this module):
# - CATALYST_STREAMING (default ON; off when `0/off/false/no`)
# - CATALYST_RERANK (same)
# - CATALYST_CANONICAL_LINKS (default OFF, on via 1/on/true/yes)