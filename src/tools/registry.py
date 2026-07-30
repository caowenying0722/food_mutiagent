"""Unified tool registry for internal nutrition capabilities."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable, Dict, Iterable, Optional


ToolHandler = Callable[[str, Dict[str, Any]], Any]
AsyncToolHandler = Callable[[str, Dict[str, Any]], Awaitable[Any]]


class ToolPermission(str, Enum):
    """Permission level needed before a tool can run."""

    READ_ONLY = "read_only"
    WRITE = "write"
    SENSITIVE = "sensitive"


@dataclass(frozen=True)
class ToolSpec:
    """Public metadata exposed to planners and permission checks."""

    name: str
    description: str
    permission: ToolPermission = ToolPermission.READ_ONLY
    tags: tuple[str, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RegisteredTool:
    """Executable tool plus its public spec."""

    spec: ToolSpec
    handler: ToolHandler
    async_handler: Optional[AsyncToolHandler] = None

    def invoke(self, tool_input: str, context: Optional[Dict[str, Any]] = None) -> Any:
        return self.handler(tool_input, context or {})

    async def ainvoke(self, tool_input: str, context: Optional[Dict[str, Any]] = None) -> Any:
        if self.async_handler is not None:
            return await self.async_handler(tool_input, context or {})
        return await asyncio.to_thread(self.invoke, tool_input, context or {})


class ToolRegistry:
    """Small registry that decouples orchestration from concrete agents."""

    def __init__(self):
        self._tools: Dict[str, RegisteredTool] = {}
        self._aliases: Dict[str, str] = {}

    def register(
        self,
        spec: ToolSpec,
        handler: ToolHandler,
        *,
        async_handler: Optional[AsyncToolHandler] = None,
        aliases: Iterable[str] = (),
    ) -> RegisteredTool:
        if spec.name in self._tools:
            raise ValueError(f"Tool already registered: {spec.name}")
        tool = RegisteredTool(spec=spec, handler=handler, async_handler=async_handler)
        self._tools[spec.name] = tool
        for alias in aliases:
            self.register_alias(alias, spec.name)
        return tool

    def register_alias(self, alias: str, tool_name: str) -> None:
        if tool_name not in self._tools:
            raise KeyError(f"Unknown tool for alias {alias}: {tool_name}")
        self._aliases[alias] = tool_name

    def resolve_name(self, name_or_alias: str) -> str:
        return self._aliases.get(name_or_alias, name_or_alias)

    def get(self, name_or_alias: str) -> RegisteredTool:
        tool_name = self.resolve_name(name_or_alias)
        try:
            return self._tools[tool_name]
        except KeyError as exc:
            raise KeyError(f"Unknown tool: {name_or_alias}") from exc

    def invoke(self, name_or_alias: str, tool_input: str, context: Optional[Dict[str, Any]] = None) -> Any:
        return self.get(name_or_alias).invoke(tool_input, context or {})

    async def ainvoke(self, name_or_alias: str, tool_input: str, context: Optional[Dict[str, Any]] = None) -> Any:
        return await self.get(name_or_alias).ainvoke(tool_input, context or {})

    def list_specs(self) -> list[ToolSpec]:
        return [tool.spec for tool in self._tools.values()]

    def contains(self, name_or_alias: str) -> bool:
        return self.resolve_name(name_or_alias) in self._tools
