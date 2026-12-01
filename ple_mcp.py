"""MCP client over the protocol's `http` action (stdlib only).

Task MCP servers speak Streamable HTTP (JSON-RPC 2.0): POST `initialize`,
then `notifications/initialized`, then `tools/list` / `tools/call`. Replies
may be plain JSON or SSE (`text/event-stream`); both are handled. The
`Mcp-Session-Id` header returned by `initialize` is reused, and the
`MCP-Protocol-Version` from the result is sent on later requests.

Only `tools/list` and `tools/call` are exposed to the model. The tool
catalogue can be ~500 KB, so `list_tools` returns a compact one-line-per-tool
summary instead of the raw schemas.
"""

from __future__ import annotations

import json

from ple_ws import Session, TaskError

CLIENT_INFO = {"name": "muspinku-ple-harness", "version": "1.0.0"}
PROTOCOL_VERSION = "2024-11-05"


def _parse_rpc_body(raw: bytes) -> dict:
    """Parses a JSON-RPC reply body, JSON or SSE, into a dict."""
    text = raw.decode("utf-8", "replace").strip()
    if not text:
        raise TaskError("empty MCP reply")
    if text.startswith("{"):
        return json.loads(text)
    # SSE: take the last `data:` JSON object (usually the response).
    last = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("data:"):
            data = line[5:].strip()
            if data and data != "[DONE]":
                try:
                    last = json.loads(data)
                except ValueError:
                    continue
    if last is None:
        raise TaskError("MCP reply had no JSON data frame")
    return last


class MCPClient:
    """One MCP server, reached through the task container's `http` action."""

    def __init__(self, session: Session, name: str, url: str):
        self.session = session
        self.name = name
        self.url = url.rstrip("/")
        self.session_id: str | None = None
        self.protocol_version: str | None = None
        self._ready = False

    def _post(self, payload: dict, notification: bool = False) -> dict:
        headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        if self.protocol_version:
            headers["MCP-Protocol-Version"] = self.protocol_version
        resp = self.session.http(
            "POST", self.url, headers=headers,
            body=json.dumps(payload).encode("utf-8"), timeout_sec=120,
        )
        if resp["status"] not in (200, 202):
            raise TaskError(
                f"MCP {self.name}: HTTP {resp['status']} on "
                f"{payload.get('method')}"
            )
        if notification:
            return {}
        # Remember the session id for subsequent requests.
        for k, v in (resp.get("headers") or {}).items():
            if k.lower() == "mcp-session-id" and v:
                self.session_id = v[0] if isinstance(v, list) else v
        return _parse_rpc_body(resp["body"])

    def _check(self, reply: dict, method: str) -> dict:
        if "error" in reply:
            err = reply["error"]
            raise TaskError(
                f"MCP {self.name} {method}: "
                f"{err.get('message') if isinstance(err, dict) else err}"
            )
        return reply.get("result") or {}

    def initialize(self) -> None:
        """Runs initialize + initialized; idempotent."""
        if self._ready:
            return
        reply = self._post({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": CLIENT_INFO,
            },
        })
        result = self._check(reply, "initialize")
        if result.get("protocolVersion"):
            self.protocol_version = str(result["protocolVersion"])
        self._post({
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
        }, notification=True)
        self._ready = True

    def list_tools(self) -> str:
        """Returns a compact 'name — one-line description' list."""
        self.initialize()
        reply = self._post({
            "jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {},
        })
        result = self._check(reply, "tools/list")
        lines = []
        for tool in result.get("tools") or []:
            name = tool.get("name", "?")
            desc = (tool.get("description") or "").strip().split("\n")[0]
            lines.append(f"- {name}: {desc}"[:300])
        if not lines:
            return f"MCP server {self.name}: no tools listed."
        return (
            f"MCP server {self.name} tools ({len(lines)}):\n" + "\n".join(lines)
        )

    def call_tool(self, tool_name: str, arguments: dict) -> str:
        """Calls one tool; returns its text content (or an error string)."""
        self.initialize()
        reply = self._post({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments or {}},
        })
        result = self._check(reply, "tools/call")
        parts = []
        for block in result.get("content") or []:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, dict):
                parts.append(json.dumps(block)[:2000])
        text = "\n".join(parts)
        if result.get("isError"):
            return f"MCP tool {tool_name} reported an error:\n{text}"
        return text or f"MCP tool {tool_name} returned no text content."
