"""Short-term memory with sliding window algorithm."""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Optional

from src.config import CONFIG


class Message:
    """A single message in the conversation."""

    def __init__(self, role: str, content: str, metadata: Optional[Dict[str, Any]] = None):
        self.role = role
        self.content = content
        self.metadata = metadata or {}


class ShortTermMemory:
    """Short-term memory using a bounded deque."""

    def __init__(self, window_size: Optional[int] = None):
        self.window_size = window_size or CONFIG.memory.short_term_window
        self._messages: deque[Message] = deque(maxlen=self.window_size)

    def add(self, role: str, content: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        self._messages.append(Message(role=role, content=content, metadata=metadata))

    def get_recent(self, n: Optional[int] = None) -> List[Message]:
        messages = list(self._messages)
        if n is None:
            return messages
        return messages[-n:]

    def get_conversation_context(self, include_roles: bool = True) -> str:
        messages = self.get_recent()
        if not include_roles:
            return "\n".join(f"{message.role}: {message.content}" for message in messages)

        parts = []
        for message in messages:
            role_label = "用户" if message.role == "user" else "助手"
            parts.append(f"{role_label}: {message.content}")
        return "\n".join(parts)

    def clear(self) -> None:
        self._messages.clear()

    def count(self) -> int:
        return len(self._messages)

    def to_records(self) -> List[Dict[str, Any]]:
        return [
            {"role": message.role, "content": message.content, "metadata": message.metadata}
            for message in self._messages
        ]

    @classmethod
    def from_records(
        cls,
        records: List[Dict[str, Any]],
        window_size: Optional[int] = None,
    ) -> "ShortTermMemory":
        memory = cls(window_size=window_size)
        for record in records:
            memory.add(
                role=record.get("role", "user"),
                content=record.get("content", ""),
                metadata=record.get("metadata", {}),
            )
        return memory

    def to_dict(self) -> Dict[str, Any]:
        return {
            "window_size": self.window_size,
            "message_count": self.count(),
            "messages": self.to_records(),
        }
