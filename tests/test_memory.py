"""Tests for memory components."""

import pytest
from uuid import uuid4

from src.tools.memory.long_term import LongTermMemory, MemorySummary
from src.tools.memory.short_term import ShortTermMemory, Message


class TestShortTermMemory:
    """Test cases for short-term memory."""

    def test_add_message(self):
        """Test adding messages to memory."""
        memory = ShortTermMemory(window_size=5)
        memory.add("user", "Hello")
        assert memory.count() == 1

    def test_window_enforcement(self):
        """Test that window size is enforced."""
        memory = ShortTermMemory(window_size=3)
        for i in range(5):
            memory.add("user", f"Message {i}")

        assert memory.count() == 3
        messages = memory.get_recent()
        assert messages[-1].content == "Message 4"

    def test_get_conversation_context(self):
        """Test conversation context formatting."""
        memory = ShortTermMemory(window_size=5)
        memory.add("user", "Hello")
        memory.add("assistant", "Hi there")

        context = memory.get_conversation_context(include_roles=True)
        assert "用户" in context
        assert "助手" in context

    def test_clear_memory(self):
        """Test clearing memory."""
        memory = ShortTermMemory(window_size=5)
        memory.add("user", "Hello")
        memory.clear()
        assert memory.count() == 0


def test_long_term_memory_recall_ranks_relevant_items():
    user_id = f"memory-{uuid4()}"
    memory = LongTermMemory(user_id=user_id)
    memory.store_summary(
        MemorySummary(
            user_id=user_id,
            preference_type="goal",
            content="用户当前目标是增肌",
            confidence=0.9,
            extracted_at="2026-07-14T00:00:00Z",
        )
    )
    memory.store_summary(
        MemorySummary(
            user_id=user_id,
            preference_type="restriction",
            content="用户不吃花生",
            confidence=0.95,
            extracted_at="2026-07-14T00:00:00Z",
        )
    )

    results = memory.recall("花生过敏可以吃什么", top_k=2)

    assert results[0]["memory_type"] == "restriction"
    assert "花生" in results[0]["content"]
    assert results[0]["relevance_score"] >= results[1]["relevance_score"]


def test_long_term_memory_consolidates_duplicate_content():
    user_id = f"memory-{uuid4()}"
    memory = LongTermMemory(user_id=user_id)
    duplicate = MemorySummary(
        user_id=user_id,
        preference_type="goal",
        content="用户当前目标是减脂",
        confidence=0.9,
        extracted_at="2026-07-14T00:00:00Z",
    )
    distinct = MemorySummary(
        user_id=user_id,
        preference_type="goal",
        content="用户希望提高蛋白质摄入",
        confidence=0.8,
        extracted_at="2026-07-14T00:00:00Z",
    )

    memory.store_summary(duplicate)
    memory.store_summary(duplicate)
    memory.store_summary(distinct)

    result = memory.consolidate()
    memories = memory.recall("", top_k=10)

    assert result["success"] is True
    assert result["deleted_count"] == 1
    assert len(memories) == 2
    assert sorted(item["content"] for item in memories) == [
        "用户希望提高蛋白质摄入",
        "用户当前目标是减脂",
    ]
