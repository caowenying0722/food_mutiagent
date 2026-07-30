from src.security.permissions import PermissionManager
from src.tools.registry import ToolPermission, ToolSpec


def test_permission_manager_allows_read_only_tool():
    manager = PermissionManager()
    decision = manager.evaluate(
        ToolSpec(
            name="nutrition.rag.search",
            description="Search docs.",
            permission=ToolPermission.READ_ONLY,
        ),
        "查询苹果营养",
    )

    assert decision.allowed is True
    assert decision.needs_human_input is False


def test_permission_manager_requires_confirmation_for_write_tool():
    manager = PermissionManager()
    decision = manager.evaluate(
        ToolSpec(
            name="nutrition.memory.write",
            description="Write memory.",
            permission=ToolPermission.WRITE,
        ),
        "保存用户不吃花生",
    )

    assert decision.allowed is False
    assert decision.needs_human_input is True
    assert "requires_confirmation" in decision.reason


def test_permission_manager_allows_confirmed_tool():
    manager = PermissionManager()
    decision = manager.evaluate(
        ToolSpec(
            name="nutrition.memory.write",
            description="Write memory.",
            permission=ToolPermission.WRITE,
        ),
        "保存用户不吃花生",
        {"confirmed_tools": ["nutrition.memory.write"]},
    )

    assert decision.allowed is True
