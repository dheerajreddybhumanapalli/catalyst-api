"""agent_utils.py - utility functions for the agent.

- `make_checkpointer()`: if `POSTGRES_URI` or `DATABASE_URL` is set try the
  LangGraph Postgres saver (`from_conn_string`, `setup()`), log "durable";
  any failure (including package absent) logs a warning and falls back to
  `InMemorySaver` (log "dev mode - history is not durable"). The Postgres
  saver package is NOT a dependency by default.

- `clean_answer_text(text)`: model-written `<br>` tags inside markdown.
  Regex for a run of break tags: `(?:\s*<\s*br\s*/?\s*>\s*)+`,
  case-insensitive. Process line by line: a line whose first non-space char is
  `|` (table row) replaces each run with `" · "` (a newline would split the row);
  any other line replaces each run with a markdown hard break `"  \\n"`.
  Return unchanged if text is empty or has no `<`. Idempotent; never raises;
  NOT a general HTML stripper (other angle-bracket text is preserved because
  catalogue data is quoted verbatim). Runs on WHOLE answers only, never per
  streamed chunk.

- `final_text(result)`: from `result["messages"]`, walk backwards to the last
  `AIMessage`. String content -> cleaned. List content (Responses-API blocks):
  join `text` blocks' text; drop `reasoning` blocks (private scratchpad); render
  a `refusal` block as `"The model declined to answer: <refusal>"` (so the
  bubble is never silently empty); then clean. No AI message -> `""`.
"""

import re
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage


def make_checkpointer():
    """Create a checkpointer: LangGraph Postgres saver if URI set, else InMemorySaver."""
    try:
        from langgraph.checkpoint.postgres import PostgresSaver

        postgres_uri = os.getenv("POSTGRES_URI") or os.getenv("DATABASE_URL")
        if postgres_uri:
            saver = PostgresSaver.from_conn_string(postgres_uri)
            saver.setup()
            print("durable checkpointer (Postgres)")
            return saver
        else:
            print("no POSTGRES_URI/DATABASE_URL - using InMemorySaver (dev mode)")
    except Exception as e:
        print(f"warning: Postgres checkpointer failed ({e}); falling back to InMemorySaver")

    from langgraph.checkpoint.inmemory import InMemorySaver
    return InMemorySaver()


def clean_answer_text(text: str) -> str:
    """Model-written <br> tags inside markdown.

    Regex for a run of break tags: `(?:\s*<\s*br\s*/?\s*>\s*)+`,
    case-insensitive. Process line by line: a line whose first non-space char is
    `|` (table row) replaces each run with `" · "` (a newline would split the row);
    any other line replaces each run with a markdown hard break `"  \\n"`.
    Return unchanged if text is empty or has no `<`. Idempotent; never raises;
    NOT a general HTML stripper (other angle-bracket text is preserved because
    catalogue data is quoted verbatim). Runs on WHOLE answers only, never per
    streamed chunk.
    """
    if not text or "<" not in text:
        return text

    br_pattern = re.compile(r"(?:\s*<\s*br\s*/?\s*>\s*)+", re.IGNORECASE)
    lines = text.split("\n")
    result_lines = []

    for line in lines:
        # Check if this is a table row (first non-space char is |)
        stripped = line.lstrip(" ")
        is_table_row = stripped and stripped[0] == "|"

        if is_table_row:
            # Replace runs of <br> with " · " inside table cells
            new_line = br_pattern.sub(" · ", line)
            result_lines.append(new_line)
        else:
            # Replace runs of <br> with markdown hard break
            new_line = br_pattern.sub("  \n", line)
            result_lines.append(new_line)

    return "\n".join(result_lines)


def final_text(result: dict[str, Any]) -> str:
    """Extract the final answer text from a LangChain result dict.

    From `result["messages"]`, walk backwards to the last `AIMessage`.
    String content -> cleaned. List content (Responses-API blocks): join `text`
    blocks' text; drop `reasoning` blocks (private scratchpad); render a
    `refusal` block as `"The model declined to answer: <refusal>"` (so the
    bubble is never silently empty); then clean. No AI message -> `""`.
    """
    messages = result.get("messages", [])
    if not messages:
        return ""

    # Walk backwards to find the last AIMessage
    last_ai_msg = None
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            last_ai_msg = msg
            break

    if last_ai_msg is None:
        return ""

    # Get the content (could be string or list of blocks)
    content = last_ai_msg.content
    if isinstance(content, str):
        return clean_answer_text(content)

    # List content (Responses-API blocks)
    if isinstance(content, list):
        text_parts = []
        for block in content:
            if isinstance(block, dict):
                block_type = block.get("type", "")
                if block_type == "text":
                    text_parts.append(block.get("text", ""))
                elif block_type == "refusal":
                    # Render refusal so the bubble is never silently empty
                    refusal_text = block.get("text", "")
                    text_parts.append(f"The model declined to answer: {refusal_text}")
                # Drop reasoning blocks (private scratchpad)
                # (do nothing for reasoning type)
            else:
                # Fallback for other types
                text_parts.append(str(block))
        joined = " ".join(text_parts)
        return clean_answer_text(joined)

    # Fallback
    return clean_answer_text(str(content))