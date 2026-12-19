"""middleware.py - agent middleware.

1. `log_tool_calls` (an `AgentMiddleware` with sync and async `wrap_tool_call`):
   logs `TOOL call <name> args=<json cut at 240 chars + "... [+N chars]"> id=<id>`,
   then `TOOL done <name> elapsed=<ms>ms status=<status> result=<cut at 300>`, or
   `TOOL fail` with traceback on exception and re-raises. A LangGraph `GraphInterrupt`
   MUST be re-raised untouched and not logged as a failure. In the web-UI process this
   logger is set to WARNING because args echo user words.

2. `mentions_manager(text)`: remove job-title phrases first (regex of `brand|product|account|marketing|network|project|medical`
   followed by optional space/hyphen and `manag\w*`, plus the Japanese brand-manager form), then test a manager regex
   covering the six UI languages: manager/managers/manageur(s)/managerin, "mánager", fr "responsable hiérarchique"
   / "supérieur hiérarchique" / "N+1", de "Vorgesetzte..." / "Führungskraft", es+pt "gerente", "jefe/jefa(s)", pt "gestor(a/es/as)",
   "chefe(s)", ja "上司" and "マネージャー/マネジャー". Case-insensitive.

3. `already_shown_note(messages)`: take AI messages BEFORE the latest human message (the answer under construction never counts),
   get their text with `content_text`; ask the notices loader which rule ids those answers already showed
   (`shown_in`); build lines: (a) if any rule shown -> "your earlier answers already carried the <rule_id> notice(s); do not write
   again unless the user asks"; (b) if any earlier answer mentions the manager -> "write no manager mention in this answer unless the user asks about their manager". Return
   `"## Already shown in this conversation\n\n" + lines joined by blank line`, or `""` when nothing.

4. `notice_history`: a `@dynamic_prompt` middleware: returns the request's system message with
   `"\n\n" + note` appended when the note is non-empty (static prompt stays the prefix, so prompt caching is unaffected);
   empty note returns the base unchanged.

5. `trim_visuals` (sync + async `wrap_model_call`): `trim_shown_visuals(messages)` copies messages and, for every AI message
   BEFORE the latest human message that calls the visual tool, replaces the call's args by `{title, alt, lang kept}`
   + `{"html": "<stub text>"}` in BOTH places the OpenAI integration reads them:
   `message.tool_calls[].args` AND the Responses `function_call` content block (whose `arguments` is a JSON string; parse, stub,
   re-dump with `ensure_ascii=False`). Checkpointed state keeps the real args. Logs the count under the
   `agent.visuals` logger. No-op for threads without visuals, so always wired.
"""

import re
import json
import logging
from typing import Any

from langchain_core.tools import BaseTool as LangChainBaseTool
from langchain_core.callbacks import AgentMiddleware

logger = logging.getLogger(__name__)


def mentions_manager(text: str) -> bool:
    """Check if text mentions a manager (in any of the six UI languages),
    excluding job-title phrases.

    Returns True if a manager mention is detected.
    """
    # Remove job-title phrases first
    title_pattern = r"\b(brand|product|account|marketing|network|project|medical)\s*[-]?\s*manag\w*\b"
    text_no_titles = re.sub(title_pattern, " ", text, flags=re.IGNORECASE)

    # Manager regexes for six UI languages (case-insensitive)
    manager_patterns = [
        r"\bmanager(s)?\b",  # English: manager, managers
        r"\bmanageur(s)?\b",  # French
        r"\bmánager\b",  # Spanish accent
        r"\b(Vorgesetzte|Führungskraft)\b",  # German
        r"\b(gerente|jefe(s)?)\b",  # Spanish/Portuguese
        r"\b(gestor(a/es/as)|chefe(s)?)\b",  # Portuguese
        r"\b(上司|マネージャー|マネジャー)\b",  # Japanese
    ]

    for pattern in manager_patterns:
        if re.search(pattern, text_no_titles, flags=re.IGNORECASE):
            return True

    return False


def already_shown_note(messages: list[Any]) -> str:
    """Build the 'Already shown in this conversation' note.

    Take AI messages BEFORE the latest human message (the answer under construction
    never counts), get their text with `content_text`; ask the notices loader which
    rule ids those answers already showed (`shown_in`); build lines:
    (a) if any rule shown -> "your earlier answers already carried the <rule_id> notice(s);
    do not write again unless the user asks";
    (b) if any earlier answer mentions the manager -> "write no manager mention in this
    answer unless the user asks about their manager".

    Return `"## Already shown in this conversation\n\n" + lines joined by blank line`,
    or `""` when nothing.
    """
    from agent.notices import get_notices_loader

    # Get AI messages before the latest human message
    ai_messages_before = []
    human_idx = None
    for i, msg in enumerate(messages):
        if hasattr(msg, "type") and msg.type == "human":
            human_idx = i
        if hasattr(msg, "type") and msg.type == "ai" and i < (human_idx or len(messages)):
            ai_messages_before.append(msg)

    if not ai_messages_before or human_idx is None:
        return ""

    # Get the text from each AI message
    from agent.utils import content_text

    answer_texts = []
    for msg in ai_messages_before:
        text = msg.content if hasattr(msg, "content") else ""
        if isinstance(text, str):
            answer_texts.append(text)
        elif isinstance(text, list):
            answer_texts.append(content_text(text))

    if not answer_texts:
        return ""

    # Ask the notices loader which rules were already shown
    try:
        loader = get_notices_loader()
        shown_ids = loader.shown_in(answer_texts)
    except Exception:
        shown_ids = []

    # Build the note lines
    lines = []

    # (a) If any rule was shown
    if shown_ids:
        rule_ids_str = ", ".join(f'"{rid}"' for rid in shown_ids)
        lines.append(f"your earlier answers already carried the {rule_ids_str} notice(s); do not write again unless the user asks")

    # (b) If any earlier answer mentions the manager
    has_manager_mention = any(mentions_manager(t) for t in answer_texts)
    if has_manager_mention:
        lines.append("write no manager mention in this answer unless the user asks about their manager")

    if not lines:
        return ""

    return "## Already shown in this conversation\n\n" + "  \n".join(lines)


class ToolCallLimitMiddleware(AgentMiddleware):
    """Middleware that limits the number of tool calls per user message."""

    def __init__(self, run_limit: int = 10):
        self.run_limit = run_limit
        self.call_count = 0

    def wrap_tool_call(self, original_call):
        """Wrap tool calls to count them."""

        async def async_wrap(self, observation, **kwargs):
            if self.call_count >= self.run_limit:
                raise RuntimeError(f"Tool call budget exhausted ({self.run_limit} calls)")
            self.call_count += 1
            try:
                result = await original_call(observation, **kwargs)
                return result
            finally:
                self.call_count -= 1

        def sync_wrap(self, observation, **kwargs):
            if self.call_count >= self.run_limit:
                raise RuntimeError(f"Tool call budget exhausted ({self.run_limit} calls)")
            self.call_count += 1
            try:
                result = original_call(observation, **kwargs)
                return result
            finally:
                self.call_count -= 1

        return async_wrap if hasattr(original_call, '__code__') and original_call.__code__.co_flags & 0x0001 else sync_wrap


def log_tool_calls(middleware_self, agent, observation, **kwargs):
    """LangChain AgentMiddleware that logs tool calls.

    Sync wrapper: logs TOOL call and TOOL done.
    """
    import traceback

    # Extract tool call info from kwargs
    tool_call = kwargs.get("tool_call", {})
    tool_name = tool_call.get("name", "unknown")
    tool_args = tool_call.get("args", {})

    # Truncate args to 240 chars
    args_str = json.dumps(tool_args)
    if len(args_str) > 240:
        args_str = args_str[:240] + "... [+N chars]"

    elapsed_ms = kwargs.get("elapsed_ms", 0)

    # Log the tool call
    logger.info(f"TOOL call {tool_name} args={args_str} id={id(kwargs)}")

    try:
        # Call the next middleware/tool
        result = None
        try:
            result = middleware_self.next(middleware_self, agent, observation, **kwargs)
        except Exception as e:
            # Log the failure with traceback
            logger.error(f"TOOL fail {tool_name}: {traceback.format_exc()}")
            raise

        # Log the tool done
        if result is not None:
            result_str = str(result)
            if len(result_str) > 300:
                result_str = result_str[:300] + "... [+N chars]"

            logger.info(f"TOOL done {tool_name} elapsed={elapsed_ms}ms status=complete result={result_str}")

        return result

    except Exception as e:
        # Log and re-raise
        logger.error(f"TOOL fail {tool_name}: {traceback.format_exc()}")
        raise