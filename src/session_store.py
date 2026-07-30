"""Session persistence with Redis and in-memory fallback."""

from __future__ import annotations

import json
import time
from threading import Lock
from typing import Any, Dict, Optional
from uuid import uuid4

from src.config import CONFIG
from src.logging_config import get_logger
from src.redis_support import get_redis_client

logger = get_logger("nutrition.session")


class SessionStore:
    """Stores session state in Redis or in-memory fallback."""

    def __init__(self):
        self.ttl_seconds = CONFIG.session.ttl_days * 24 * 60 * 60
        self.max_messages = CONFIG.session.max_messages
        self._memory_store: Dict[str, Dict[str, Any]] = {}
        self._memory_lock = Lock()
        self._redis = None
        self._backend = "memory"
        self._initialize_backend()

    def _initialize_backend(self) -> None:
        if CONFIG.session.backend not in {"auto", "redis"}:
            return
        redis_client = get_redis_client()
        if redis_client is not None:
            self._redis = redis_client
            self._backend = "redis"

    @property
    def backend_name(self) -> str:
        return self._backend

    def create_session_id(self) -> str:
        return str(uuid4())

    def get_or_create_session(self, session_id: Optional[str]) -> tuple[str, Dict[str, Any]]:
        resolved_session_id = session_id or self.create_session_id()
        session = self.load_session(resolved_session_id)
        if session is None:
            session = self._default_session()
            self.save_session(
                resolved_session_id,
                session["messages"],
                session.get("user_profile", ""),
                session.get("state", {}),
            )
        return resolved_session_id, session

    def load_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        if self._backend == "redis" and self._redis is not None:
            try:
                payload = self._redis.get(self._session_key(session_id))
                if payload:
                    return json.loads(payload)
            except Exception as exc:
                logger.warning("Failed to load session from Redis", extra={"payload": {"error": str(exc)}})

        with self._memory_lock:
            payload = self._memory_store.get(session_id)
            if not payload:
                return None
            if payload["expires_at"] < time.time():
                self._memory_store.pop(session_id, None)
                return None
            return payload["data"]

    def save_session(
        self,
        session_id: str,
        messages: list[dict[str, Any]],
        user_profile: str,
        state: Optional[Dict[str, Any]] = None,
    ) -> None:
        trimmed_messages = messages[-self.max_messages :]
        payload = {
            "messages": trimmed_messages,
            "user_profile": user_profile,
            "state": state or {},
            "last_active_time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

        if self._backend == "redis" and self._redis is not None:
            try:
                pipeline = self._redis.pipeline()
                pipeline.setex(self._session_key(session_id), self.ttl_seconds, json.dumps(payload, ensure_ascii=False))
                pipeline.execute()
            except Exception as exc:
                logger.warning("Failed to save session to Redis", extra={"payload": {"error": str(exc)}})

        with self._memory_lock:
            self._memory_store[session_id] = {
                "expires_at": time.time() + self.ttl_seconds,
                "data": payload,
            }

    def clear_session(self, session_id: str) -> None:
        if self._backend == "redis" and self._redis is not None:
            try:
                self._redis.delete(self._session_key(session_id))
            except Exception as exc:
                logger.warning("Failed to clear Redis session", extra={"payload": {"error": str(exc)}})

        with self._memory_lock:
            self._memory_store.pop(session_id, None)

    def _default_session(self) -> Dict[str, Any]:
        return {"messages": [], "user_profile": "", "state": {}, "last_active_time": ""}

    def _session_key(self, session_id: str) -> str:
        return f"session:{session_id}"
