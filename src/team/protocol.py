"""Lightweight request/reply protocol for agent teams."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from uuid import uuid4


@dataclass(frozen=True)
class TeamMessage:
    """A message exchanged between agent roles."""

    request_id: str
    sender: str
    recipient: str
    message_type: str
    content: Dict[str, Any]
    in_reply_to: Optional[str] = None
    created_at: float = field(default_factory=time.time)


class TeamMailbox:
    """In-memory mailbox for coordinating specialized agent roles."""

    def __init__(self):
        self._messages: List[TeamMessage] = []

    def send(
        self,
        *,
        sender: str,
        recipient: str,
        message_type: str,
        content: Dict[str, Any],
        request_id: Optional[str] = None,
        in_reply_to: Optional[str] = None,
    ) -> TeamMessage:
        message = TeamMessage(
            request_id=request_id or str(uuid4()),
            sender=sender,
            recipient=recipient,
            message_type=message_type,
            content=content,
            in_reply_to=in_reply_to,
        )
        self._messages.append(message)
        return message

    def reply(
        self,
        request: TeamMessage,
        *,
        sender: str,
        content: Dict[str, Any],
        message_type: str = "reply",
    ) -> TeamMessage:
        return self.send(
            sender=sender,
            recipient=request.sender,
            message_type=message_type,
            content=content,
            request_id=request.request_id,
            in_reply_to=request.request_id,
        )

    def inbox(self, recipient: str, *, message_type: Optional[str] = None) -> List[TeamMessage]:
        return [
            message for message in self._messages
            if message.recipient == recipient
            and (message_type is None or message.message_type == message_type)
        ]

    def thread(self, request_id: str) -> List[TeamMessage]:
        return [message for message in self._messages if message.request_id == request_id]

    def all_messages(self) -> List[TeamMessage]:
        return list(self._messages)
