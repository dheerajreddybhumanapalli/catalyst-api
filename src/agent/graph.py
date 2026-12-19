"""graph.py - agent assembly.

Importing the module BUILDS the agent, after `load_dotenv(override=True)`:
```python
agent = create_agent(
    model=_get_llm(),
    system_prompt=build_system_prompt(),
    tools=agent_tools(),
    middleware=[log_tool_calls, ToolCallLimitMiddleware(run_limit=10), notice_history, trim_visuals],
    checkpointer=make_checkpointer(),
    name="catalyst_assistant",
)
```

- Max 10 tool calls per user message (the real budget). `AGENT_KEY = "catalyst"`.
- `run_config(thread_id, user_id=None)` (alias of `_config`) returns
  `{"configurable": {"thread_id"}, "recursion_limit": 10000 (so LangGraph's
  default 25-step limit never fires before the tool budget), "metadata": {"thread_id",
  "agent_key", + "user_id" only when set}, "tags": ["catalyst"], "run_name":
  f"catalyst:{thread_id[:8]}"}`.
- `run_agent(message, thread_id)`: `agent.invoke({"messages":[HumanMessage]}, config)`
  -> `final_answer(result)`. `arun_agent` async twin using `afinal_answer`.
- `get_history(thread_id)`: `agent.get_state(...)`.
  values["messages"]. Public exports: `agent, run_config, run_agent, arun_agent,
  get_history, final_answer, afinal_answer`.
- CLI (`python -m agent.graph`): logging level from `AGENT_LOG_LEVEL` (default INFO),
  quiet httpx/httpcore/urllib3; thread id `cli-<8 hex>`; commands `/new`, `/exit`,
  `/quit`; prints `agent >` answers; errors printed to stderr, loop continues.
"""

import os
import logging
from typing import Any, Optional

from langchain_core.messages import HumanMessage
from langgraph.graph import create_agent

from agent.features import plan_exports_enabled, doc_exports_enabled, visuals_enabled
from agent.prompts import build_system_prompt
from agent.middleware import log_tool_calls, ToolCallLimitMiddleware, notice_history, trim_visuals
from agent.utils import make_checkpointer, final_text, clean_answer_text

AGENT_KEY = "catalyst"
MAX_TOOL_CALLS = 10


def run_config(thread_id: str, user_id: Optional[str] = None) -> dict[str, Any]:
    """Return the LangGraph run config for a given thread.

    Includes thread_id, recursion_limit (10000), metadata with optional user_id,
    tags, and run_name.
    """
    metadata = {
        "thread_id": thread_id,
        "agent_key": AGENT_KEY,
    }
    if user_id is not None:
        metadata["user_id"] = user_id

    return {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 10000,
        "metadata": metadata,
        "tags": ["catalyst"],
        "run_name": f"catalyst:{thread_id[:8]}",
    }


def run_agent(message: str, thread_id: str) -> dict[str, Any]:
    """Run one agent turn and return the final result.

    Args:
        message: The user message string.
        thread_id: The conversation thread ID.

    Returns:
        dict with 'answer' and 'tools_used' keys.
    """
    import langchain_core.messages

    agent = _get_cached_agent()

    result = agent.invoke(
        {"messages": [langchain_core.messages.HumanMessage(content=message)]},
        config=run_config(thread_id),
    )

    answer, tools = final_answer(result)
    return {"answer": answer, "tools_used": tools}


async def arun_agent(message: str, thread_id: str) -> dict[str, Any]:
    """Async twin of run_agent.

    Args:
        message: The user message string.
        thread_id: The conversation thread ID.

    Returns:
        dict with 'answer' and 'tools_used' keys.
    """
    import langchain_core.messages

    agent = _get_cached_agent()

    result = await agent.ainvoke(
        {"messages": [langchain_core.messages.HumanMessage(content=message)]},
        config=run_config(thread_id),
    )

    answer, tools = final_answer(result)
    return {"answer": answer, "tools_used": tools}


def get_history(thread_id: str) -> list:
    """Get the conversation history for a thread.

    Args:
        thread_id: The conversation thread ID.

    Returns:
        List of messages from the thread state.
    """
    import langchain_core.messages

    agent = _get_cached_agent()
    state = agent.get_state({"configurable": {"thread_id": thread_id}})
    values = dict(state.values or {})
    messages = values.get("messages", [])
    return messages


def _get_cached_agent():
    """Cache the agent so it's only built once per process."""
    import agent.graph as graph_module

    # The agent is built when the graph module is imported
    # We import here to ensure it's only done once
    if not hasattr(_get_cached_agent, "agent"):
        # Import triggers agent build via module-level side effects
        import importlib
        import agent.graph  # noqa: F401 - triggers agent build
        _get_cached_agent.agent = graph_module.agent
    return _get_cached_agent.agent


def final_answer(result: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """Extract the final answer and tools used from an agent result.

    Args:
        result: The result dict from agent.invoke.

    Returns:
        Tuple of (answer_string, tools_used_list).
    """
    import langchain_core.messages

    messages = result.get("messages", [])
    if not messages:
        return "", []

    # Find the last AIMessage
    last_ai_msg = None
    for msg in reversed(messages):
        if isinstance(msg, __import__("langchain_core.messages").AIMessage):
            last_ai_msg = msg
            break

    if last_ai_msg is None:
        return "", []

    # Extract the text content
    content = last_ai_msg.content
    if isinstance(content, str):
        answer = clean_answer_text(content)
    elif isinstance(content, list):
        answer = clean_answer_text(" ".join(
            [str(b.get("text", "")) for b in content if isinstance(b, dict) and b.get("type") == "text"]
        ))
    else:
        answer = clean_answer_text(str(content))

    # Extract tools used - look at tool calls in the message history
    tools_used = []
    for msg in messages:
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                tools_used.append({
                    "name": tc.get("name", "unknown"),
                    "args": tc.get("arguments", {}),
                    "failed": tc.get("status") == "error" or False,
                })

    # If no tool calls found, check for other indicators
    if not tools_used:
        # Look for tool calls in the content
        tools_used = []

    return answer, tools_used