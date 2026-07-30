"""Prometheus metrics for the application."""

from __future__ import annotations

from threading import Lock

from prometheus_client import Counter, Gauge, Histogram

HTTP_REQUESTS_TOTAL = Counter(
    "http_requests_total",
    "Total HTTP requests handled by the chat interface",
    labelnames=("intent", "status"),
)
HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "http_request_duration_seconds",
    "End-to-end request duration",
    buckets=(0.1, 0.3, 0.5, 1, 2, 5, 10, 30, 60),
)
LLM_CALLS_TOTAL = Counter(
    "llm_calls_total",
    "Total LLM invocations",
    labelnames=("agent", "status"),
)
LLM_TOKEN_USAGE_TOTAL = Counter(
    "llm_token_usage_total",
    "Total LLM token usage",
    labelnames=("agent", "type"),
)
TOOL_CALLS_TOTAL = Counter(
    "tool_calls_total",
    "Total tool invocations",
    labelnames=("tool", "status"),
)
TOOL_CALL_DURATION_SECONDS = Histogram(
    "tool_call_duration_seconds",
    "Tool invocation duration",
    labelnames=("tool",),
    buckets=(0.01, 0.05, 0.1, 0.3, 0.5, 1, 2, 5, 10, 30),
)
CIRCUIT_BREAKER_STATE = Gauge(
    "circuit_breaker_state",
    "Circuit breaker state: 0=closed, 1=half_open, 2=open",
)
CACHE_HIT_RATIO = Gauge(
    "cache_hit_ratio",
    "Cache hit ratio across supported caches",
)

_cache_lock = Lock()
_cache_hits = 0
_cache_misses = 0


def record_http_request(intent: str, status: str, duration_seconds: float) -> None:
    HTTP_REQUESTS_TOTAL.labels(intent=intent, status=status).inc()
    HTTP_REQUEST_DURATION_SECONDS.observe(duration_seconds)


def record_llm_call(agent: str, status: str, usage: dict[str, int] | None = None) -> None:
    LLM_CALLS_TOTAL.labels(agent=agent, status=status).inc()
    if usage:
        for usage_type, count in usage.items():
            if count:
                LLM_TOKEN_USAGE_TOTAL.labels(agent=agent, type=usage_type).inc(count)


def record_tool_call(tool: str, status: str, duration_seconds: float | None = None) -> None:
    TOOL_CALLS_TOTAL.labels(tool=tool, status=status).inc()
    if duration_seconds is not None:
        TOOL_CALL_DURATION_SECONDS.labels(tool=tool).observe(duration_seconds)


def update_circuit_breaker_metric(state: str) -> None:
    mapping = {"closed": 0, "half_open": 1, "open": 2}
    CIRCUIT_BREAKER_STATE.set(mapping.get(state, -1))


def record_cache_result(hit: bool) -> None:
    global _cache_hits, _cache_misses
    with _cache_lock:
        if hit:
            _cache_hits += 1
        else:
            _cache_misses += 1
        total = _cache_hits + _cache_misses
        CACHE_HIT_RATIO.set(_cache_hits / total if total else 0.0)
