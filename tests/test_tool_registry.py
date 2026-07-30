import asyncio

import pytest

from src.tools.registry import ToolPermission, ToolRegistry, ToolSpec


def test_tool_registry_invokes_registered_tool_by_name_and_alias():
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="nutrition.test.echo",
            description="Echo a value.",
            permission=ToolPermission.READ_ONLY,
        ),
        lambda tool_input, context: {
            "input": tool_input,
            "user_id": context.get("user_id"),
        },
        aliases=("echo",),
    )

    assert registry.invoke("nutrition.test.echo", "苹果", {"user_id": "u1"}) == {
        "input": "苹果",
        "user_id": "u1",
    }
    assert registry.invoke("echo", "香蕉", {"user_id": "u2"}) == {
        "input": "香蕉",
        "user_id": "u2",
    }


def test_tool_registry_async_falls_back_to_sync_handler():
    registry = ToolRegistry()
    registry.register(
        ToolSpec(name="nutrition.test.upper", description="Uppercase input."),
        lambda tool_input, context: tool_input.upper(),
    )

    assert asyncio.run(registry.ainvoke("nutrition.test.upper", "abc")) == "ABC"


def test_tool_registry_rejects_unknown_tool():
    registry = ToolRegistry()

    with pytest.raises(KeyError):
        registry.get("missing")
