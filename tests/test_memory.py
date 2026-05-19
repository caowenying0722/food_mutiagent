"""Tests for memory components."""

import pytest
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
