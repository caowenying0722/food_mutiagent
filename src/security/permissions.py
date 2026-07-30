"""Permission checks for tool execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.security.content_filter import get_content_filter
from src.tools.registry import ToolPermission, ToolSpec


@dataclass(frozen=True)
class PermissionDecision:
    """Result of a tool permission check."""

    allowed: bool
    reason: str = ""
    needs_human_input: bool = False
    questions_for_human: List[str] = field(default_factory=list)


class PermissionManager:
    """Central gate before orchestrators execute tools."""

    def __init__(self):
        self.content_filter = get_content_filter()

    def evaluate(
        self,
        spec: ToolSpec,
        tool_input: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> PermissionDecision:
        context = context or {}
        input_result = self.content_filter.check_input(tool_input)
        if input_result.blocked:
            return PermissionDecision(
                allowed=False,
                reason=input_result.rule or "content_filter_blocked",
            )

        if spec.permission == ToolPermission.READ_ONLY:
            return PermissionDecision(allowed=True)

        confirmed_tools = set(context.get("confirmed_tools", []) or [])
        if spec.name in confirmed_tools:
            return PermissionDecision(allowed=True)

        if spec.permission == ToolPermission.WRITE and context.get("allow_tool_writes"):
            return PermissionDecision(allowed=True)

        if spec.permission == ToolPermission.SENSITIVE and context.get("allow_sensitive_tools"):
            return PermissionDecision(allowed=True)

        return PermissionDecision(
            allowed=False,
            reason=f"{spec.permission.value}_tool_requires_confirmation",
            needs_human_input=True,
            questions_for_human=[
                f"工具 {spec.name} 会执行{self._permission_label(spec.permission)}操作，是否允许继续？"
            ],
        )

    def _permission_label(self, permission: ToolPermission) -> str:
        if permission == ToolPermission.WRITE:
            return "写入"
        if permission == ToolPermission.SENSITIVE:
            return "敏感"
        return "只读"
