"""MCP client: connect to any stdio MCP server and expose its tools to the registry.

The MCP SDK is async; the harness loop is synchronous. A dedicated background thread
owns one event loop and the session for the server's whole lifetime, and synchronous
callers submit coroutines to it. This keeps the agent loop simple and deterministic.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
from typing import Any

from .base import Tool, ToolOutput


def _field(obj: Any, *names: str) -> Any:
    """Read a field across MCP SDK versions (2.x snake_case, 1.x camelCase)."""
    for name in names:
        value = getattr(obj, name, None)
        if value is not None:
            return value
    return None


class MCPToolSource:
    def __init__(self, command: str, args: list[str] | None = None, env: dict[str, str] | None = None,
                 name: str = "mcp", call_timeout: float = 120.0, start_timeout: float = 600.0):
        self.command, self.args = command, list(args or [])
        self.env = {**os.environ, **(env or {})}
        self.name = name
        self.call_timeout, self.start_timeout = call_timeout, start_timeout
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._session = None
        self._ready = threading.Event()
        self._stop: asyncio.Event | None = None
        self._error: BaseException | None = None
        self.tool_infos: list[Any] = []

    # -- lifecycle -----------------------------------------------------------------
    def start(self) -> "MCPToolSource":
        self._thread = threading.Thread(target=self._run, name=f"mcp-{self.name}", daemon=True)
        self._thread.start()
        if not self._ready.wait(self.start_timeout):
            raise TimeoutError(f"MCP server '{self.name}' did not start within {self.start_timeout}s")
        if self._error:
            raise RuntimeError(f"MCP server '{self.name}' failed to start: {self._error}") from self._error
        return self

    def _run(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._main())
        except BaseException as exc:  # surface startup failures to the caller
            self._error = exc
            self._ready.set()
        finally:
            self._loop.close()

    async def _main(self) -> None:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        params = StdioServerParameters(command=self.command, args=self.args, env=self.env)
        self._stop = asyncio.Event()
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                listed = await session.list_tools()
                self.tool_infos = list(listed.tools)
                self._session = session
                self._ready.set()
                await self._stop.wait()

    def close(self) -> None:
        if self._loop and self._stop and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._stop.set)
        if self._thread:
            self._thread.join(timeout=10)

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()

    # -- calls ---------------------------------------------------------------------
    def call(self, tool_name: str, arguments: dict) -> ToolOutput:
        if self._session is None or self._loop is None:
            raise RuntimeError("MCP source not started")
        future = asyncio.run_coroutine_threadsafe(self._session.call_tool(tool_name, arguments), self._loop)
        result = future.result(timeout=self.call_timeout)
        texts = [part.text for part in result.content if getattr(part, "type", None) == "text"]
        text = "\n".join(texts)
        data = _field(result, "structured_content", "structuredContent")
        if data is None and text:
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                data = None
        # FastMCP wraps non-dict returns as {"result": ...}
        if isinstance(data, dict) and set(data) == {"result"}:
            data = data["result"]
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except json.JSONDecodeError:
                pass
        return ToolOutput(text=text, data=data, is_error=bool(_field(result, "is_error", "isError")))

    def tools(self) -> list[Tool]:
        tools = []
        for info in self.tool_infos:
            annotations = getattr(info, "annotations", None)
            read_only = bool(annotations and _field(annotations, "read_only_hint", "readOnlyHint"))
            schema = dict(_field(info, "input_schema", "inputSchema") or {"type": "object", "properties": {}})
            schema.setdefault("type", "object")
            schema.pop("title", None)
            tools.append(Tool(
                name=info.name,
                description=info.description or "",
                parameters=schema,
                handler=(lambda args, _n=info.name: self.call(_n, args)),
                # Unknown side effects are treated conservatively.
                risk="read" if read_only else "write",
                source=f"mcp:{self.name}",
            ))
        return tools
