#!/usr/bin/env python3
"""Smokes a RUNNING API: health -> ready -> query (JSON) -> streamed follow-up on the same thread.

Usage: smoke_api.py [base_url] (default http://127.0.0.1:8000; the base used is
base.rstrip("/") + "/api/agent").

httpx.Client(timeout=180.0, verify=_verify()) where _verify() returns
truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT) when truststore is importable
(corporate CAs trusted by the OS but not certifi), else True.

Constants: QUESTION (an entrepreneurial-skills course request) and
FOLLOW_UP = "Which one would you start with and why?".

Steps and prints:

1. GET /health -> health: <status> <json>; raise_for_status.
2. GET /ready -> ready: <status> <json>; non-200 -> NOT READY - check the server logs / .env, return 1.
3. POST /query {"message": QUESTION} -> prints query: <status>, thread: <thread_id>,
   tools: [(name, "FAILED"|"ok")...], answer: <first 600 chars>.
4. POST /query/stream {"message": FOLLOW_UP, "thread_id": <id>, "stream_tools": true}
   via client.stream; prints stream: <status> <content-type>; parses SSE lines:
   event: sets the event name, data: is JSON; answer prints data["delta"] without newline;
   tool_start/tool_end print [<event>] <name> (+ FAILED when failed); thought prints
   [thought] <text[:120]>; done prints [done] tools: [names] and marks success;
   error prints [error] <message> <details>; lines starting with : print [ping].
5. Stream did not end with done -> STREAM DID NOT END WITH done, return 1; else print
   SMOKE OK, return 0.
"""

import sys
import os

sys.path.insert(0, "/home/dheeraj/Catalyst-API")

import httpx
import truststore

try:
    import truststore
    _VERIFY = lambda: truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
except ImportError:
    _VERIFY = lambda: True

BASE_URL = sys.argv[1].rstrip("/") + "/api/agent" if sys.argv[1] else "http://127.0.0.1:8000/api/agent"

QUESTION = "Can you suggest a course to improve entrepreneurial skills as a seasoned brand manager working in SMA?"
FOLLOW_UP = "Which one would you start with and why?"


def main():
    client = httpx.Client(timeout=180.0, verify=_verify())

    # Step 1: Health
    print("=== Step 1: GET /health ===")
    r = client.get(BASE_URL.rstrip("/") + "/health")
    r.raise_for_status()
    print(f"health: {r.status_code} {r.json()}")

    # Step 2: Ready
    print("\n=== Step 2: GET /ready ===")
    r = client.get(BASE_URL.rstrip("/") + "/ready")
    if r.status_code != 200:
        print(f"NOT READY - check the server logs / .env")
        return 1
    print(f"ready: {r.status_code} {r.json()}")

    # Step 3: Query
    print("\n=== Step 3: POST /query ===")
    r = client.post(BASE_URL.rstrip("/") + "/query", json={"message": QUESTION})
    print(f"query: {r.status_code} thread={r.json().get('thread_id', 'N/A')}")
    tools = r.json().get("tools_used", [])
    tool_status = [(t.get("name", "?"), "ok" if not t.get("failed") else "FAILED") for t in tools]
    answer_preview = r.json().get("answer", "")[:600]
    print(f"tools: {tool_status}")
    print(f"answer: {answer_preview}")

    # Step 4: Stream
    print("\n=== Step 4: POST /query/stream ===")
    r = client.stream(
        "POST",
        BASE_URL.rstrip("/") + "/query/stream",
        json={"message": FOLLOW_UP, "thread_id": r.json().get("thread_id", ""), "stream_tools": True},
    )
    print(f"stream: {r.status_code} {r.headers.get('content-type', 'N/A')}")

    status = "ok"
    done_received = False

    for line in r.iter_lines():
        line_str = line.decode("utf-8") if isinstance(line, bytes) else line
        if line_str.startswith(": "):
            print(f"  [ping] {line_str}")
            continue
        if line_str.startswith("event:"):
            event_name = line_str.split(": ", 1)[1].strip()
            continue
        if line_str.startswith("data:"):
            data_str = line_str.split("data:", 1)[1].strip()
            import json as _json
            try:
                data = _json.loads(data_str)
            except _json.JSONDecodeError:
                data = {"raw": data_str}
            event_name = getattr(data, "event", event_name) if isinstance(data, dict) else event_name

            if event_name == "answer":
                delta = data.get("delta", "")
                print(f"  answer delta: {delta}", end="", flush=True)
            elif event_name == "tool_start":
                name = data.get("call_id", "?") + " " + data.get("name", "?")
                failed = data.get("failed", False)
                if failed:
                    print(f"  [tool_start] {name} FAILED", end="", flush=True)
                    status = "failed"
                else:
                    print(f"  [tool_start] {name}", end="", flush=True)
            elif event_name == "tool_end":
                name = data.get("call_id", "?") + " " + data.get("name", "?")
                failed = data.get("failed", False)
                elapsed = data.get("elapsed_ms", "?")
                preview = data.get("result_preview", "")
                if failed:
                    print(f"  [tool_end] {name} FAILED {elapsed}ms", end="", flush=True)
                    status = "failed"
                else:
                    print(f"  [tool_end] {name} {elapsed}ms", end="", flush=True)
                    if preview:
                        print(f"  preview: {preview[:100]}", end="", flush=True)
            elif event_name == "thought":
                text = data.get("text", "")[:120]
                print(f"  [thought] {text}", end="", flush=True)
            elif event_name == "done":
                tools = data.get("tools_used", [])
                tool_names = [t.get("name", "?") for t in tools]
                print(f"  [done] tools: {tool_names}")
                done_received = True
            elif event_name == "error":
                msg = data.get("message", "?")
                details = data.get("details", "")
                print(f"  [error] {msg} {details}", end="", flush=True)
                status = "error"

    if not done_received:
        print("\nSTREAM DID NOT END WITH done")
        return 1

    print("\nSMOKE OK")
    return 0


if __name__ == "__main__":
    try:
        import ssl
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as e:
        print(f"SMOKE FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
