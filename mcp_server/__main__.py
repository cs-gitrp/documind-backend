"""
Run DocuMind as a local (stdio) MCP server:

    DOCUMIND_CLIENT_ID=<your client id> python -m mcp_server

Run it from the backend folder so it reads the same .env, database and indexes
as the API. The HTTP transport is served by the API itself at /mcp.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)                      # relative data paths in .env resolve against the backend
sys.path.insert(0, str(ROOT))

import config  # noqa: E402,F401  (loads .env)
from mcp_server.server import server  # noqa: E402

if __name__ == "__main__":
    server.run("stdio")
