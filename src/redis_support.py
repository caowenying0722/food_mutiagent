"""Redis connection helpers with graceful degradation."""

from __future__ import annotations

from typing import Optional

from src.config import CONFIG
from src.logging_config import get_logger

logger = get_logger("nutrition.redis")

try:
    import redis
except ImportError:  # pragma: no cover - dependency optional
    redis = None

_REDIS_CLIENT = None
_REDIS_READY = False


def get_redis_client() -> Optional["redis.Redis"]:
    global _REDIS_CLIENT, _REDIS_READY
    if _REDIS_READY:
        return _REDIS_CLIENT

    _REDIS_READY = True
    if redis is None:
        return None

    try:
        client = redis.Redis(
            host=CONFIG.redis.host,
            port=CONFIG.redis.port,
            db=CONFIG.redis.db,
            password=CONFIG.redis.password,
            socket_timeout=CONFIG.redis.socket_timeout,
            decode_responses=True,
        )
        client.ping()
        _REDIS_CLIENT = client
        return _REDIS_CLIENT
    except Exception as exc:
        logger.warning(
            "Redis unavailable, falling back to in-memory stores",
            extra={"payload": {"error": str(exc)}},
        )
        _REDIS_CLIENT = None
        return None
