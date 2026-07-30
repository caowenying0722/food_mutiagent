"""Retry helpers for LLM calls."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from src.logging_config import get_logger

logger = get_logger("nutrition.llm.retry")

_RETRIABLE_NAMES = {
    "TimeoutError",
    "APITimeoutError",
    "APIConnectionError",
    "ConnectionError",
    "RateLimitError",
}


def _is_retriable_exception(exc: Exception) -> bool:
    if exc.__class__.__name__ in _RETRIABLE_NAMES:
        return True
    message = str(exc).lower()
    return any(
        marker in message
        for marker in ("timeout", "timed out", "connection reset", "connection aborted", "rate limit", "429", "502", "503", "504")
    )


def llm_invoke_with_retry(
    llm: Any,
    prompt: str,
    max_retries: int = 3,
    *,
    method: str = "invoke",
    agent_name: str = "unknown",
    method_name: str = "invoke",
) -> Any:
    attempt = 0
    delay_seconds = 1
    while True:
        try:
            return getattr(llm, method)(prompt)
        except Exception as exc:
            if attempt >= max_retries - 1 or not _is_retriable_exception(exc):
                raise

            logger.warning(
                "Retrying LLM call",
                extra={
                    "payload": {
                        "agent": agent_name,
                        "method_name": method_name,
                        "attempt": attempt + 1,
                        "wait_seconds": delay_seconds,
                        "error": str(exc),
                    }
                },
            )
            time.sleep(delay_seconds)
            attempt += 1
            delay_seconds = min(delay_seconds * 2, 30)


async def llm_ainvoke_with_retry(
    llm: Any,
    prompt: str,
    max_retries: int = 3,
    *,
    method: str = "ainvoke",
    agent_name: str = "unknown",
    method_name: str = "invoke",
) -> Any:
    attempt = 0
    delay_seconds = 1
    while True:
        try:
            return await getattr(llm, method)(prompt)
        except Exception as exc:
            if attempt >= max_retries - 1 or not _is_retriable_exception(exc):
                raise

            logger.warning(
                "Retrying async LLM call",
                extra={
                    "payload": {
                        "agent": agent_name,
                        "method_name": method_name,
                        "attempt": attempt + 1,
                        "wait_seconds": delay_seconds,
                        "error": str(exc),
                    }
                },
            )
            await asyncio.sleep(delay_seconds)
            attempt += 1
            delay_seconds = min(delay_seconds * 2, 30)
