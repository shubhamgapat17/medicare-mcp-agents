"""Thin async wrapper around an MCP client session.

Every agent talks to Medicare data *only* through MCP: it lists the server's
tools, converts their JSON schemas to Claude tool definitions, and forwards
tool calls back to the server.
"""

from __future__ import annotations

import json
import sys
from contextlib import AsyncExitStack
from typing import Any

from mcp import Client, StdioServerParameters


class MCPToolbox:
    def __init__(self, transport: str = "stdio") -> None:
        self.transport = transport
        self._stack = AsyncExitStack()
        self._client: Client | None = None
        self._tools: dict[str, Any] = {}

    async def __aenter__(self) -> MCPToolbox:
        if self.transport == "inprocess":
            from medicare_mcp.server import mcp as server

            target: Any = server
        elif self.transport.startswith(("http://", "https://")):
            target = self.transport
        else:
            target = StdioServerParameters(command=sys.executable, args=["-m", "medicare_mcp.server"])
        self._client = await self._stack.enter_async_context(Client(target))
        listed = await self._client.list_tools()
        self._tools = {t.name: t for t in listed.tools}
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self._stack.aclose()

    @property
    def tool_names(self) -> list[str]:
        return list(self._tools)

    def claude_tools(self, allow: list[str] | None = None) -> list[dict[str, Any]]:
        """MCP tool definitions converted to Claude tool definitions (optionally filtered)."""
        out = []
        for name, t in self._tools.items():
            if allow is not None and name not in allow:
                continue
            out.append({"name": name, "description": t.description or name, "input_schema": t.input_schema})
        return out

    async def call(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        """Call a tool; returns (text result, is_error)."""
        assert self._client is not None, "MCPToolbox used outside 'async with'"
        if name not in self._tools:
            return f"Unknown tool: {name}", True
        try:
            res = await self._client.call_tool(name, arguments)
        except Exception as e:  # noqa: BLE001 - transport / protocol failure
            return f"MCP call failed: {e}", True
        texts = [c.text for c in res.content if getattr(c, "type", "") == "text"]
        if not texts and res.structured_content is not None:
            texts = [json.dumps(res.structured_content)]
        return "\n".join(texts) or "(empty result)", bool(res.is_error)

    async def call_json(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        text, is_error = await self.call(name, arguments)
        if is_error:
            return {"error": text}
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"text": text}
