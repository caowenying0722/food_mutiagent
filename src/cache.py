"""Caching helpers with Redis and in-memory fallback."""

from __future__ import annotations

import json
import time
from collections import OrderedDict
from threading import Lock
from typing import Any, Optional

from src.config import CONFIG
from src.logging_config import get_logger
from src.metrics import record_cache_result
from src.redis_support import get_redis_client
from src.utils import sha256_short

logger = get_logger("nutrition.cache")


class InMemoryTTLCache:
    """Simple LRU cache with TTL support."""

    def __init__(self, max_entries: int = 512):
        self.max_entries = max_entries
        self._entries: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = Lock()

    def get(self, key: str) -> Any:
        now = time.time()
        with self._lock:
            payload = self._entries.get(key)
            if payload is None:
                return None
            expires_at, value = payload
            if expires_at < now:
                self._entries.pop(key, None)
                return None
            self._entries.move_to_end(key)
            return value

    def set(self, key: str, value: Any, ttl_seconds: int) -> None:
        expires_at = time.time() + ttl_seconds
        with self._lock:
            self._entries[key] = (expires_at, value)
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)


class CacheBackend:
    """Shared cache facade."""

    def __init__(self):
        self._redis = None
        self._memory = InMemoryTTLCache(CONFIG.cache.max_entries)
        self._backend = "memory"
        if CONFIG.cache.enabled:
            self._initialize_backend()

    def _initialize_backend(self) -> None:
        if CONFIG.cache.backend not in {"auto", "redis"}:
            return
        redis_client = get_redis_client()
        if redis_client is not None:
            self._redis = redis_client
            self._backend = "redis"

    @property
    def backend_name(self) -> str:
        return self._backend

    def build_key(self, agent_name: str, query: str) -> str:
        return f"{agent_name}:{sha256_short(query + agent_name)}"

    def get(self, key: str) -> Optional[Any]:
        if not CONFIG.cache.enabled:
            return None

        value = None
        if self._backend == "redis" and self._redis is not None:
            try:
                raw = self._redis.get(key)
                value = json.loads(raw) if raw else None
            except Exception as exc:
                logger.warning(
                    "Redis cache read failed, falling back to memory",
                    extra={"payload": {"key": key, "error": str(exc)}},
                )
                self._backend = "memory"
        if value is None:
            value = self._memory.get(key)

        record_cache_result(value is not None)
        return value

    def set(self, key: str, value: Any, ttl_seconds: int) -> None:
        if not CONFIG.cache.enabled:
            return

        self._memory.set(key, value, ttl_seconds)
        if self._backend == "redis" and self._redis is not None:
            try:
                self._redis.setex(key, ttl_seconds, json.dumps(value, ensure_ascii=False))
            except Exception as exc:
                logger.warning(
                    "Redis cache write failed",
                    extra={"payload": {"key": key, "error": str(exc)}},
                )


_CACHE = CacheBackend()


def get_cache() -> CacheBackend:
    return _CACHE
