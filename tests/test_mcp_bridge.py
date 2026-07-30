import asyncio

from src.tools.mcp import MCPToolBridge
from src.tools.registry import ToolPermission, ToolRegistry


class FakeMCPClient:
    def list_tools(self):
        return [
            {
                "name": "search-food",
                "description": "Search external food database.",
                "read_only": True,
            },
            {
                "name": "save-note",
                "description": "Save a note externally.",
                "write": True,
            },
        ]

    def call_tool(self, name, tool_input, context):
        return {"tool": name, "input": tool_input, "user_id": context.get("user_id")}

    async def acall_tool(self, name, tool_input, context):
        return {"async_tool": name, "input": tool_input, "user_id": context.get("user_id")}


def test_mcp_bridge_registers_tools_with_namespaced_names():
    registry = ToolRegistry()
    bridge = MCPToolBridge("external foods", FakeMCPClient())

    specs = bridge.register_tools(registry)

    assert [spec.name for spec in specs] == [
        "mcp__external_foods__search_food",
        "mcp__external_foods__save_note",
    ]
    assert specs[0].permission == ToolPermission.READ_ONLY
    assert specs[1].permission == ToolPermission.WRITE
    assert registry.invoke(
        "mcp__external_foods__search_food",
        "苹果",
        {"user_id": "u1"},
    ) == {"tool": "search_food", "input": "苹果", "user_id": "u1"}


def test_mcp_bridge_registers_async_handler():
    registry = ToolRegistry()
    MCPToolBridge("external foods", FakeMCPClient()).register_tools(registry)

    result = asyncio.run(
        registry.ainvoke(
            "mcp__external_foods__search_food",
            "鸡胸肉",
            {"user_id": "u2"},
        )
    )

    assert result == {"async_tool": "search_food", "input": "鸡胸肉", "user_id": "u2"}
