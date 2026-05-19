"""Short-term memory with sliding window algorithm."""

from typing import List, Dict, Any, Optional
from collections import deque
from src.config import CONFIG


class Message:
    """A single message in the conversation."""

    def __init__(self, role: str, content: str, metadata: Optional[Dict[str, Any]] = None):
        self.role = role  # "user" or "assistant"
        self.content = content
        self.metadata = metadata or {}


class ShortTermMemory:
    """Short-term memory using sliding window algorithm."""

    def __init__(self, window_size: Optional[int] = None):
        self.window_size = window_size or CONFIG.memory.short_term_window
        self._messages: deque = deque(maxlen=self.window_size)

    def add(self, role: str, content: str, metadata: Optional[Dict[str, Any]] = None):
        """Add a message to short-term memory."""
        message = Message(role=role, content=content, metadata=metadata)
        self._messages.append(message)

    def get_recent(self, n: Optional[int] = None) -> List[Message]:
        """Get the n most recent messages."""
        if n is None:
            return list(self._messages)
        return list(self._messages)[-n:]

    def get_conversation_context(self, include_roles: bool = True) -> str:
        """Get conversation context as a string."""
        messages = self.get_recent()
        if not include_roles:
            return "\n".join([f"{msg.role}: {msg.content}" for msg in messages])

        context_parts = []
        for msg in messages:
            role_label = "用户" if msg.role == "user" else "助手"
            context_parts.append(f"{role_label}: {msg.content}")
        return "\n".join(context_parts)

    def clear(self):
        """Clear all messages."""
        self._messages.clear()

    def count(self) -> int:
        """Get the number of messages in memory."""
        return len(self._messages)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "window_size": self.window_size,
            "message_count": self.count(),
            "messages": [
                {"role": m.role, "content": m.content, "metadata": m.metadata}
                for m in self._messages
            ]
        }