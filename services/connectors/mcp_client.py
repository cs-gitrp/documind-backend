"""
Calling a connected app's MCP tools for one owner.

  * The owner's tokens are decrypted only here, refreshed shortly before they expire (or once after a 401),
    and never leave the server.
  * Every call is one short Streamable HTTP session (the MCP SDK's Client); nothing stays open between calls,
    which suits the free host that sleeps.
  * Calls from sync code (the chat stream runs in a worker thread) go through run(), which gives the coroutine
    its own event loop.
  * Tool input schemas are cached per app, so adapters can find an argument by meaning (e.g. the search text).
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager

from services.connectors import oauth, store

logger = logging.getLogger(__name__)
CALL_TIMEOUT = 45.0


class ConnectorError(Exception):
    """A tool call that failed; the message is shown to the user."""


class NotConnected(ConnectorError):
    pass


@asynccontextmanager
async def _session(url: str, token: str):
    """An MCP client session with the bearer token (tests replace this with an in-process server)."""
    import httpx2
    from mcp import Client
    from mcp.client.streamable_http import streamable_http_client

    http = httpx2.AsyncClient(headers={"Authorization": f"Bearer {token}"}, timeout=httpx2.Timeout(CALL_TIMEOUT, connect=10.0))
    async with http:
        async with Client(streamable_http_client(url, http_client=http)) as client:
            yield client


def run(coro):
    """Run a coroutine from sync code (a worker thread with no event loop)."""
    return asyncio.run(coro)


def _is_unauthorized(e: BaseException) -> bool:
    text = f"{type(e).__name__} {e}".lower()
    return "401" in text or "unauthorized" in text or "invalid_token" in text


def _tokens(owner: str, connector: str, mcp_url: str) -> tuple[str, dict]:
    link = store.get_link(owner, connector)
    if link is None:
        raise NotConnected("Connect the app first.")
    if link.status == "expired":
        raise NotConnected("The connection expired. Connect again.")
    tokens = store.unseal(link.secret)
    if not tokens.get("access_token"):
        store.update_tokens(link.id, None, status="expired")
        raise NotConnected("The connection expired. Connect again.")
    if tokens.get("expires_at") and tokens["expires_at"] < time.time() + 60:
        tokens = _refresh(link.id, connector, tokens, mcp_url)
    return link.id, tokens


def _refresh(link_id: str, connector: str, tokens: dict, mcp_url: str) -> dict:
    try:
        new = oauth.refresh(connector, tokens, mcp_url)
    except oauth.OAuthError as e:
        store.update_tokens(link_id, None, status="expired")
        raise NotConnected("The connection expired. Connect again.") from e
    store.update_tokens(link_id, new)
    return new


_schemas: dict[str, tuple[float, dict]] = {}       # connector -> (when, {tool: input schema})
_infos: dict[str, dict] = {}                        # connector -> {tool: {title, description, read_only, destructive}}


def _info(t) -> dict:
    ann = getattr(t, "annotations", None)
    get = lambda o, *names: next((getattr(o, n) for n in names if o is not None and getattr(o, n, None) is not None), None)  # noqa: E731
    return {"title": get(ann, "title") or get(t, "title") or t.name, "description": (getattr(t, "description", "") or "")[:400],
            "read_only": bool(get(ann, "read_only_hint", "readOnlyHint")), "destructive": bool(get(ann, "destructive_hint", "destructiveHint"))}


async def _call(owner: str, connector: str, mcp_url: str, tool: str, args) -> dict:
    link_id, tokens = _tokens(owner, connector, mcp_url)
    for attempt in (1, 2):
        try:
            async with _session(mcp_url, tokens["access_token"]) as client:
                if connector not in _schemas or time.time() - _schemas[connector][0] > 3600:
                    listed = await client.list_tools()
                    _schemas[connector] = (time.time(), {t.name: (getattr(t, "input_schema", None) or getattr(t, "inputSchema", None) or {})
                                                          for t in listed.tools})
                    _infos[connector] = {t.name: _info(t) for t in listed.tools}
                if tool is None:                              # just the list of tools
                    store.update_tokens(link_id, None, used=True)
                    return {"tools": {n: {**_infos.get(connector, {}).get(n, {}), "schema": sch}
                                      for n, sch in _schemas[connector][1].items()}}
                if tool not in _schemas[connector][1]:
                    raise ConnectorError("The app doesn't offer that action right now.")
                arguments = args(_schemas[connector][1][tool]) if callable(args) else args
                result = await asyncio.wait_for(client.call_tool(tool, arguments), CALL_TIMEOUT)
            store.update_tokens(link_id, None, used=True)
            return _flatten(result)
        except ConnectorError:
            raise
        except BaseException as e:  # noqa: BLE001 — transport errors arrive wrapped in exception groups
            if attempt == 1 and _is_unauthorized(e):
                tokens = _refresh(link_id, connector, tokens, mcp_url)
                continue
            logger.warning("connector %s tool %s failed: %s", connector, tool, _describe(e))
            raise ConnectorError("The app didn't answer. Try again in a minute.") from e
    raise ConnectorError("The app didn't answer. Try again in a minute.")


def _describe(e: BaseException) -> str:
    """The innermost errors of an exception group, for the log (never shown to the user)."""
    inner = getattr(e, "exceptions", None)
    if inner:
        return "; ".join(_describe(x) for x in inner)
    return f"{type(e).__name__}: {str(e)[:200]}"


def _flatten(result) -> dict:
    """A tool result as {"text": all text parts joined, "data": structured content or parsed JSON, "error": bool}."""
    texts = [getattr(c, "text", "") for c in (getattr(result, "content", None) or []) if getattr(c, "type", "") == "text"]
    text = "\n".join(t for t in texts if t)
    data = getattr(result, "structured_content", None) or getattr(result, "structuredContent", None)
    if isinstance(data, dict) and list(data) == ["result"] and isinstance(data["result"], str):
        data = None                       # a plain string result wrapped by the SDK: read the text instead
    if data is None and text:
        try:
            data = json.loads(text)
        except ValueError:
            data = None
    return {"text": text, "data": data, "error": bool(getattr(result, "isError", False) or getattr(result, "is_error", False))}


def tools(owner: str, connector: str, mcp_url: str, fresh: bool = False) -> dict:
    """The app's tools for this owner's connection: {name: {title, description, read_only, destructive, schema}}."""
    if fresh:
        _schemas.pop(connector, None)
    return run(_call(owner, connector, mcp_url, None, None))["tools"]


def call(owner: str, connector: str, mcp_url: str, tool: str, args) -> dict:
    """args is a dict, or a function from the tool's input schema to a dict (to name arguments by meaning)."""
    return run(_call(owner, connector, mcp_url, tool, args))

