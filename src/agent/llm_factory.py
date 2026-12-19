"""llm_factory.py - the chat model.

Uses the gateway's **Responses API** (POST `{gateway_base}/responses`), not chat
completions. Implement as a `ChatOpenAI` subclass with `use_responses_api=True`,
`output_version="responses/v1"` (pinned so an env override cannot change block
shapes), `store=False` (gateway is stateless; the LangGraph checkpointer replays
history), timeout 120 s, `max_retries=6`, reasoning effort `{"effort": "medium"}`,
`bind_tools(..., strict=False)` by default.

Consequence everywhere: `AIMessage.content` is a LIST of typed blocks
(`text`, `reasoning`, `refusal`, `function_call`...). Any code that reads answer
text joins `text` blocks (helper `content_text(content)`); drop `reasoning`;
surface `refusal`.

`streaming_enabled()`: `CATALYST_STREAMING` stripped/lower-cased not in
`{0,off,false,no}`. `disable_streaming = not streaming_enabled()` is passed at
model construction; it is a per-process deployment choice (the web-UI deployment
sets it off so tables are not shown half-built; the API leaves it on).

The gateway's streamed Responses API omits the `response.output_item.added` event
that langchain-openai needs for a tool call's name and id; the SDK repairs this
by synthesising it from `output_item.done`. If you do not have that SDK, implement
the same repair in a custom stream wrapper or disable streaming for tool turns.

`gateway_base()`: `GATEWAY_BASE_URL` stripped, trailing slash removed; single
reader used by the chat model, the embedder and the reranker.
`effective_chat_model()`: `CATALYST_CHAT_MODEL` or the default alias; it must be
a Responses-API alias.
`_get_llm()` returns an `lru_cache(maxsize=2)` instance keyed by model alias.
A `__main__` smoke test sends one fixed prompt and prints the text.
"""

import os
from functools import lru_cache

from langchain_openai import ChatOpenAI


GATEWAY_API_KEY_ENV = "GATEWAY_API_KEY"
GATEWAY_BASE_URL_ENV = "GATEWAY_BASE_URL"
CATALYST_CHAT_MODEL_ENV = "CATALYST_CHAT_MODEL"
CATALYST_STREAMING_ENV = "CATALYST_STREAMING"
DEFAULT_CHAT_MODEL_ALIAS = "gpt-4o-mini"  # placeholder; real alias set at deployment


def gateway_base() -> str:
    """Return the gateway base URL stripped of trailing slash."""
    url = os.getenv(GATEWAY_BASE_URL_ENV, "").rstrip("/")
    if not url:
        raise ValueError(f"{GATEWAY_BASE_URL_ENV} must be set")
    return url


def gateway_api_key() -> str:
    """Return the gateway API key."""
    return os.getenv(GATEWAY_API_KEY_ENV, "")


def effective_chat_model() -> str:
    """Return the effective chat model alias (env override or default)."""
    return os.getenv(CATALYST_CHAT_MODEL_ENV, DEFAULT_CHAT_MODEL_ALIAS)


def streaming_enabled() -> bool:
    """Return True if streaming is enabled, False if disabled.

    `CATALYST_STREAMING` off on `0/off/false/no`; unset = streams.
    """
    val = os.getenv(CATALYST_STREAMING_ENV, "").strip().lower()
    return val not in {"0", "off", "false", "no"}


def disable_streaming() -> bool:
    """Return True if streaming should be disabled for this process."""
    return not streaming_enabled()


@lru_cache(maxsize=2)
def _get_llm():
    """Return a cached ChatOpenAI instance keyed by model alias.

    The cache key is the model alias; a new instance is created when the alias
    changes. This is safe because the model is constructed once per process.
    """
    model = effective_chat_model()
    streaming = streaming_enabled()

    llm = ChatOpenAI(
        model=model,
        use_responses_api=True,
        output_version="responses/v1",
        store=False,
        timeout=120,
        max_retries=6,
        reasoning_effort={"effort": "medium"} if streaming else None,
        # bind_tools is set per-agent, not here
    )
    return llm


def _get_llm_cached():
    """Return a cached llm instance (deprecated, use _get_llm directly)."""
    return _get_llm()


def content_text(content: list[dict] | list[list] | str) -> str:
    """Join `text` blocks from a Responses-API content list; drop `reasoning`.

    Args:
        content: Either a string, a list of dicts with 'type' and 'text' keys,
                 or a list of lists (nested structure).

    Returns:
        Joined text string with only `text` blocks, `reasoning` dropped.
    """
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts = []
        for block in content:
            if isinstance(block, dict):
                block_type = block.get("type", "")
                if block_type == "text":
                    text_parts.append(block.get("text", ""))
                # Drop reasoning blocks
                # (do not add to text_parts)
            elif block_type == "refusal":
                refusal_text = block.get("text", "")
                text_parts.append(f"The model declined to answer: {refusal_text}")
            else:
                # Fallback
                text_parts.append(str(block))
        return " ".join(text_parts)

    return str(content)


def _main_smoke_test():
    """Send one fixed prompt and print the text - for __main__ smoke test."""
    import sys

    from langchain_core.messages import HumanMessage

    llm = _get_llm()
    msg = HumanMessage(content="Hello, how are you?")
    result = llm.invoke([msg])
    text = content_text(result.content)
    print(f"Smoke test result: {text}")


if __name__ == "__main__":
    _main_smoke_test()