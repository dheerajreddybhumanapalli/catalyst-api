#!/usr/bin/env python3
"""Creates the chat tables; the one place that runs DDL, fenced twice.

Constants: DDL_DIR = <repo>/sql, ALLOWED_SCHEMAS = frozenset({"sandbox", "uat"}),
PROD_SCHEMA = "prod". Imports Environment (SDK), connect, resolve_env, schema_name
from agent.data_access, and CONVERSATIONS_TABLE, MESSAGES_TABLE, PREFERENCES_TABLE
from streamlit_app.chat_history (the three table-name constants: chat_conversations,
chat_messages, chat_preferences).
"""

import sys
import argparse
from pathlib import Path

from agent.data_access import connect, resolve_env, schema_name
from streamlit_app.chat_history import (
    CONVERSATIONS_TABLE,
    MESSAGES_TABLE,
    PREFERENCES_TABLE,
)
from gateway_sdk.env import Environment

DDL_DIR = Path(__file__).resolve().parent.parent / "sql"
ALLOWED_SCHEMAS = frozenset({"sandbox", "uat"})
PROD_SCHEMA = "prod"


def _permitted(env, schema, allow_prod) -> bool:
    if env is Environment.EXPERIMENTAL and schema in ALLOWED_SCHEMAS:
        return True
    return allow_prod and env is Environment.PROD and schema == PROD_SCHEMA


def _refusal(env, schema, allow_prod) -> str:
    allowed = f"EXPERIMENTAL with schema {' | '.join(sorted(ALLOWED_SCHEMAS))}"
    if allow_prod:
        allowed += f", or PROD with schema {PROD_SCHEMA!r}"
    return (
        f"Refusing to run DDL: env={env.value} schema={schema!r}. "
        f"This script only targets {allowed}."
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0] if __doc__ else "setup_chat_history"
    )
    parser.add_argument(
        "--allow-prod",
        action="store_true",
        help="also permit APP_ENVIRONMENT=PROD with schema 'prod' (the Connect prod app)",
    )
    args = parser.parse_args(argv)

    env = resolve_env()
    schema = schema_name(env)

    if not _permitted(env, schema, args.allow_prod):
        print(_refusal(env, schema, args.allow_prod))
        return 1

    files = sorted(DDL_DIR.glob("*.sql"))
    if not files:
        print(f"No .sql files found in {DDL_DIR}")
        return 1

    print(f"Environment: {env.value} -> schema {schema}")

    with connect(env) as conn:
        with conn.cursor() as cur:
            for path in files:
                cur.execute(path.read_text(encoding="utf-8"))
                print(f"  applied {path.name}")
        conn.commit()
        with conn.cursor() as cur:
            for table in (CONVERSATIONS_TABLE, MESSAGES_TABLE, PREFERENCES_TABLE):
                cur.execute(
                    "SELECT count(*) FROM information_schema.columns "
                    "WHERE table_schema = %s AND table_name = %s",
                    (schema, table),
                )
                (columns,) = cur.fetchone()
                print(f"  {table}: {columns} columns")
    print("Chat tables ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
