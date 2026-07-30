"""Bridge MCP-like external tools into the internal ToolRegistry."""

from __future__ import annotations

import asyncio
import re
from typing import Any, Dict, Iterable

from src.tools.registry import ToolPermission, ToolRegistry, ToolSpec


class MCPToolBridge:
    """Registers external MCP-style tools in the local registry.

    The client is intentionally protocol-light: it only needs `list_tools()` and
    `call_tool(name, tool_input, context)`. If `acall_tool` exists, async
    orchestration will use it.
    """

    def __init__(self, server_name: str, client: Any):
        self.server_name = self._safe_name(server_name)
        self.client = client

    def register_tools(self, registry: ToolRegistry) -> list[ToolSpec]:
        specs: list[ToolSpec] = []
        for raw_tool in self._list_tools():
            tool_name = self._safe_name(str(raw_tool.get("name", "")))
            if not tool_name:
                continue
            spec = ToolSpec(
                name=f"mcp__{self.server_name}__{tool_name}",
                description=str(raw_tool.get("description", "")),
                permission=self._permission_for(raw_tool),
                tags=("mcp", self.server_name),
                metadata={
                    "source": "mcp",
                    "server": self.server_name,
                    "raw_name": raw_tool.get("name", tool_name),
                    "input_schema": raw_tool.get("input_schema") or raw_tool.get("schema"),
                },
            )
            registry.register(
                spec,
                self._sync_handler(tool_name),
                async_handler=self._async_handler(tool_name),
            )
            specs.append(spec)
        return specs

    def _list_tools(self) -> Iterable[Dict[str, Any]]:
        tools = self.client.list_tools()
        if isinstance(tools, dict):
            tools = tools.get("tools", [])
        return [dict(tool) for tool in tools]

    def _permission_for(self, raw_tool: Dict[str, Any]) -> ToolPermission:
        if raw_tool.get("destructive") or raw_tool.get("sensitive"):
            return ToolPermission.SENSITIVE
        if raw_tool.get("write") or raw_tool.get("read_only") is False:
            return ToolPermission.WRITE
        return ToolPermission.READ_ONLY

    def _sync_handler(self, tool_name: str):
        def handler(tool_input: str, context: Dict[str, Any]) -> Any:
            return self.client.call_tool(tool_name, tool_input, context)

        return handler

    def _async_handler(self, tool_name: str):
        async def handler(tool_input: str, context: Dict[str, Any]) -> Any:
            if hasattr(self.client, "acall_tool"):
                return await self.client.acall_tool(tool_name, tool_input, context)
            return await asyncio.to_thread(self.client.call_tool, tool_name, tool_input, context)

        return handler

    def _safe_name(self, value: str) -> str:
        cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", value.strip())
        return cleaned.strip("_")
