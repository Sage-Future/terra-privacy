"""Read-only connection to the live AI Village database.

The URI comes from $VILLAGE_DB_URI, or else from the postgres MCP entry in agent-village/.mcp.json,
so the credential lives in one place and is never printed.
"""

import json
import os

import psycopg
from psycopg.rows import dict_row

from doom_loops.core.paths import PROJECT_ROOT

MCP_CONFIG_PATH = PROJECT_ROOT.parent / "agent-village" / ".mcp.json"
STATEMENT_TIMEOUT_MS = 10 * 60 * 1000

MAIN_VILLAGE_ID = "00ebc425-074c-466f-ab2d-5aa2efa445aa"
OPEN_CHAT_VILLAGE_ID = "25a9bc78-7ff4-4136-a948-aa6fbeea9e92"
VILLAGE_IDS = {"main": MAIN_VILLAGE_ID, "open-chat": OPEN_CHAT_VILLAGE_ID}


def database_uri() -> str:
    if "VILLAGE_DB_URI" in os.environ:
        return os.environ["VILLAGE_DB_URI"]
    return json.loads(MCP_CONFIG_PATH.read_text())["mcpServers"]["postgres"]["env"]["DATABASE_URI"]


def connect() -> psycopg.Connection:
    connection = psycopg.connect(database_uri(), row_factory=dict_row, autocommit=True)
    connection.execute("SET default_transaction_read_only = on")
    connection.execute(f"SET statement_timeout = {STATEMENT_TIMEOUT_MS}")
    return connection
