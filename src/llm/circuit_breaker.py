"""Shared circuit breaker for LLM calls."""

from __future__ import annotations

import time
from dataclasses import dataclass
from threading import Lock

from src.config import CONFIG
from src.logging_config import get_logger
from src.metrics import update_circuit_breaker_metric

logger = get_logger("nutrition.llm.circuit_breaker")


class CircuitBreakerOpenError(RuntimeError):
    """Raised when the circuit breaker is open."""


@dataclass
class CircuitState:
    state: str = "closed"
    consecutive_failures: int = 0
    opened_at: float | None = None
    half_open_attempts: int = 0


class CircuitBreaker:
    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout_seconds: int = 60,
        half_open_max_calls: int = 1,
    ):
        self.failure_threshold = failure_threshold
        self.recovery_timeout_seconds = recovery_timeout_seconds
        self.half_open_max_calls = half_open_max_calls
        self._state = CircuitState()
        self._lock = Lock()
        update_circuit_breaker_metric(self._state.state)

    def before_call(self) -> None:
        with self._lock:
            now = time.monotonic()
            if self._state.state == "open":
                if (
                    self._state.opened_at is not None
                    and now - self._state.opened_at >= self.recovery_timeout_seconds
                ):
                    self._transition("half_open")
                else:
                    raise CircuitBreakerOpenError("LLM circuit breaker is open")

            if self._state.state == "half_open":
                if self._state.half_open_attempts >= self.half_open_max_calls:
                    raise CircuitBreakerOpenError("LLM circuit breaker is probing")
                self._state.half_open_attempts += 1

    def record_success(self) -> None:
        with self._lock:
            self._state.consecutive_failures = 0
            self._state.half_open_attempts = 0
            if self._state.state != "closed":
                self._transition("closed")

    def record_failure(self, exc: Exception) -> None:
        with self._lock:
            self._state.consecutive_failures += 1
            if self._state.state == "half_open" or self._state.consecutive_failures >= self.failure_threshold:
                self._state.opened_at = time.monotonic()
                self._transition("open", error=str(exc))

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            return {
                "state": self._state.state,
                "consecutive_failures": self._state.consecutive_failures,
                "recovery_timeout_seconds": self.recovery_timeout_seconds,
                "half_open_max_calls": self.half_open_max_calls,
                "opened_at": self._state.opened_at,
            }

    def _transition(self, new_state: str, error: str | None = None) -> None:
        old_state = self._state.state
        self._state.state = new_state
        if new_state == "closed":
            self._state.opened_at = None
        if new_state != "half_open":
            self._state.half_open_attempts = 0
        update_circuit_breaker_metric(new_state)
        logger.error(
            "Circuit breaker state changed",
            extra={
                "payload": {
                    "from": old_state,
                    "to": new_state,
                    "error": error,
                }
            },
        )


_CIRCUIT_BREAKER = CircuitBreaker(
    failure_threshold=CONFIG.circuit_breaker.failure_threshold,
    recovery_timeout_seconds=CONFIG.circuit_breaker.recovery_timeout_seconds,
    half_open_max_calls=CONFIG.circuit_breaker.half_open_max_calls,
)


def get_llm_circuit_breaker() -> CircuitBreaker:
    return _CIRCUIT_BREAKER
