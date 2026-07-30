"""Langfuse tracing plus a local request trace cache for UI debugging."""

from __future__ import annotations

import html
import json
import os
import sys
import time
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar, Token
from datetime import datetime
from threading import Lock
from typing import Any, Iterator, Optional
from uuid import uuid4

from src.config import CONFIG
from src.logging_config import get_logger
from src.request_context import get_session_id, get_trace_id

logger = get_logger("nutrition.tracing")

try:
    from langfuse import Langfuse
except ImportError:  # pragma: no cover - exercised when dependency is absent
    Langfuse = None


MAX_LOCAL_TRACES = 50
MAX_VALUE_CHARS = 900
SENSITIVE_KEYS = {
    "api_key",
    "authorization",
    "cookie",
    "password",
    "public_key",
    "secret",
    "secret_key",
    "token",
}

_LANGFUSE_CLIENT: Optional["Langfuse"] = None
_LOCAL_TRACES: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
_LOCAL_TRACE_LOCK = Lock()
_CURRENT_SPAN_ID: ContextVar[str | None] = ContextVar("current_trace_span_id", default=None)
_LOCAL_TRACE_ID: ContextVar[str | None] = ContextVar("local_trace_id", default=None)


class LocalObservation:
    """A lightweight observation object with the same update surface as Langfuse."""

    def __init__(
        self,
        *,
        trace_id: str,
        span_id: str,
        parent_id: str | None,
        token: Token[str | None],
    ):
        self.trace_id = trace_id
        self.span_id = span_id
        self.parent_id = parent_id
        self._token = token
        self._closed = False

    def update(self, **kwargs: Any) -> None:
        update_local_span(self.trace_id, self.span_id, **kwargs)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        finish_local_span(self.trace_id, self.span_id)
        _CURRENT_SPAN_ID.reset(self._token)


class CombinedObservation:
    """Updates both local trace cache and Langfuse observation."""

    def __init__(self, local: LocalObservation, remote: Any | None):
        self.local = local
        self.remote = remote

    def update(self, **kwargs: Any) -> None:
        self.local.update(**kwargs)
        if self.remote is not None:
            self.remote.update(**kwargs)


def tracing_enabled() -> bool:
    tracing_switch = os.getenv("LANGCHAIN_TRACING", "true").strip().lower()
    return (
        tracing_switch != "false"
        and CONFIG.langfuse.enabled
        and Langfuse is not None
        and bool(CONFIG.langfuse.public_key)
        and bool(CONFIG.langfuse.secret_key)
    )


def langfuse_status() -> dict[str, Any]:
    return {
        "enabled": CONFIG.langfuse.enabled,
        "sdk_installed": Langfuse is not None,
        "configured": bool(CONFIG.langfuse.public_key and CONFIG.langfuse.secret_key),
        "active": tracing_enabled(),
        "host": CONFIG.langfuse.host,
    }


def get_langfuse_client() -> Optional["Langfuse"]:
    global _LANGFUSE_CLIENT
    if not tracing_enabled():
        return None

    if _LANGFUSE_CLIENT is None:
        try:
            _LANGFUSE_CLIENT = Langfuse(
                public_key=CONFIG.langfuse.public_key,
                secret_key=CONFIG.langfuse.secret_key,
                host=CONFIG.langfuse.host,
            )
        except Exception as exc:  # pragma: no cover - external SDK failure
            logger.warning(
                "Langfuse client initialization failed",
                extra={"payload": {"error": str(exc)}},
            )
            _LANGFUSE_CLIENT = None
    return _LANGFUSE_CLIENT


def flush_langfuse() -> None:
    client = get_langfuse_client()
    if client is None:
        return
    try:
        flush = getattr(client, "flush", None)
        if callable(flush):
            flush()
    except Exception as exc:  # pragma: no cover - external SDK failure
        logger.debug("Langfuse flush failed", extra={"payload": {"error": str(exc)}})


def safe_update_observation(observation: Any, **kwargs: Any) -> None:
    try:
        observation.update(**kwargs)
    except Exception as exc:  # pragma: no cover - external SDK failure
        logger.debug(
            "Failed to update tracing observation",
            extra={"payload": {"error": str(exc)}},
        )


@contextmanager
def trace_span(
    *,
    name: str,
    as_type: str = "span",
    input_data: Any = None,
    metadata: Optional[dict[str, Any]] = None,
    output_data: Any = None,
    model: Optional[str] = None,
    model_parameters: Optional[dict[str, Any]] = None,
    usage_details: Optional[dict[str, int]] = None,
) -> Iterator[Any]:
    trace_id = _active_trace_id()
    local = start_local_span(
        trace_id=trace_id,
        name=name,
        as_type=as_type,
        input_data=input_data,
        metadata=metadata,
        output_data=output_data,
        model=model,
        model_parameters=model_parameters,
        usage_details=usage_details,
    )
    client = get_langfuse_client()

    if client is None:
        try:
            yield local
        except Exception as exc:
            safe_update_observation(
                local,
                level="ERROR",
                status_message=str(exc),
                metadata={"exception_type": type(exc).__name__},
            )
            raise
        finally:
            local.close()
        return

    remote_context = client.start_as_current_observation(
        name=name,
        as_type=as_type,
        input=input_data,
        output=output_data,
        metadata=metadata,
        model=model,
        model_parameters=model_parameters,
        usage_details=usage_details,
    )
    try:
        remote_observation = remote_context.__enter__()
    except Exception as exc:  # pragma: no cover - external SDK failure
        logger.warning(
            "Tracing span creation failed, continuing with local tracing",
            extra={"payload": {"name": name, "error": str(exc)}},
        )
        try:
            yield local
        finally:
            local.close()
        return

    combined = CombinedObservation(local, remote_observation)
    exc_info = (None, None, None)
    try:
        try:
            yield combined
        except Exception as exc:
            exc_info = sys.exc_info()
            safe_update_observation(
                combined,
                level="ERROR",
                status_message=str(exc),
                metadata={"exception_type": type(exc).__name__},
            )
            raise
    finally:
        local.close()
        try:
            remote_context.__exit__(*exc_info)
        except Exception as exc:  # pragma: no cover - external SDK failure
            logger.warning(
                "Tracing span close failed, continuing",
                extra={"payload": {"name": name, "error": str(exc)}},
            )


def start_local_span(
    *,
    trace_id: str,
    name: str,
    as_type: str,
    input_data: Any,
    metadata: Optional[dict[str, Any]],
    output_data: Any,
    model: Optional[str],
    model_parameters: Optional[dict[str, Any]],
    usage_details: Optional[dict[str, int]],
) -> LocalObservation:
    span_id = uuid4().hex
    parent_id = _CURRENT_SPAN_ID.get()
    token = _CURRENT_SPAN_ID.set(span_id)
    now = time.perf_counter()
    span = {
        "id": span_id,
        "parent_id": parent_id,
        "name": name,
        "type": as_type,
        "level": "DEFAULT",
        "status": "running",
        "status_message": "",
        "started_at": datetime.now().isoformat(timespec="milliseconds"),
        "start_perf": now,
        "ended_at": None,
        "duration_ms": None,
        "input": _sanitize(input_data),
        "output": _sanitize(output_data),
        "metadata": _sanitize(metadata or {}),
        "model": model,
        "model_parameters": _sanitize(model_parameters or {}),
        "usage_details": _sanitize(usage_details or {}),
        "children": [],
    }

    with _LOCAL_TRACE_LOCK:
        trace = _ensure_local_trace(trace_id)
        trace["span_count"] += 1
        trace["spans"][span_id] = span
        trace["updated_at"] = datetime.now().isoformat(timespec="milliseconds")
        if parent_id and parent_id in trace["spans"]:
            trace["spans"][parent_id]["children"].append(span_id)
        else:
            trace["roots"].append(span_id)
        _trim_local_traces()
    return LocalObservation(trace_id=trace_id, span_id=span_id, parent_id=parent_id, token=token)


def update_local_span(trace_id: str, span_id: str, **kwargs: Any) -> None:
    with _LOCAL_TRACE_LOCK:
        trace = _LOCAL_TRACES.get(trace_id)
        if not trace:
            return
        span = trace["spans"].get(span_id)
        if not span:
            return

        if "output" in kwargs:
            span["output"] = _sanitize(kwargs["output"])
        if "usage_details" in kwargs:
            span["usage_details"] = _sanitize(kwargs["usage_details"] or {})
        if "metadata" in kwargs:
            span["metadata"] = _merge_dicts(span.get("metadata", {}), _sanitize(kwargs["metadata"] or {}))
        if "level" in kwargs:
            span["level"] = kwargs["level"]
            if kwargs["level"] == "ERROR":
                span["status"] = "error"
                trace["status"] = "error"
        if "status_message" in kwargs:
            span["status_message"] = str(kwargs["status_message"])
        trace["updated_at"] = datetime.now().isoformat(timespec="milliseconds")


def finish_local_span(trace_id: str, span_id: str) -> None:
    with _LOCAL_TRACE_LOCK:
        trace = _LOCAL_TRACES.get(trace_id)
        if not trace:
            return
        span = trace["spans"].get(span_id)
        if not span:
            return
        span["ended_at"] = datetime.now().isoformat(timespec="milliseconds")
        span["duration_ms"] = round((time.perf_counter() - span["start_perf"]) * 1000, 2)
        if span["status"] == "running":
            span["status"] = "success"
        trace["updated_at"] = span["ended_at"]
        trace["ended_at"] = span["ended_at"]
        if trace["status"] == "running" and not any(
            item.get("status") == "running" for item in trace["spans"].values()
        ):
            trace["status"] = "success"
        _LOCAL_TRACES.move_to_end(trace_id)


def get_local_trace(trace_id: str | None) -> dict[str, Any] | None:
    if not trace_id:
        return None
    with _LOCAL_TRACE_LOCK:
        trace = _LOCAL_TRACES.get(trace_id)
        if not trace:
            return None
        return json.loads(json.dumps(_strip_internal(trace), ensure_ascii=False))


def get_latest_trace_id_for_session(session_id: str | None) -> str | None:
    if not session_id:
        return None
    with _LOCAL_TRACE_LOCK:
        for trace_id, trace in reversed(_LOCAL_TRACES.items()):
            if trace.get("session_id") == session_id:
                return trace_id
    return None


def render_trace_debug_html(trace_id: str | None) -> str:
    trace = get_local_trace(trace_id)
    if not trace:
        return _empty_trace_html("暂无可追踪的请求。发送一条消息后，这里会展示最近一次问答链路。")

    status = langfuse_status()
    spans = trace.get("spans", {})
    rows = []
    for root_id in trace.get("roots", []):
        rows.extend(_render_span_rows(spans, root_id, depth=0))
    error_cards = _render_error_cards(spans)
    total_duration = _format_duration(_trace_duration_ms(trace))
    langfuse_badge = "已上报" if status["active"] else "本地追踪"
    langfuse_hint = (
        f"Langfuse {langfuse_badge} · {html.escape(str(status['host']))}"
        if status["sdk_installed"]
        else "Langfuse SDK 未安装，本地追踪可用"
    )

    return f"""
    <div class="trace-panel">
      <div class="trace-summary">
        <div><b>Trace</b><br><code>{html.escape(trace['trace_id'])}</code></div>
        <div><b>Session</b><br><code>{html.escape(trace.get('session_id', '-'))}</code></div>
        <div><b>状态</b><br><span class="trace-badge trace-{html.escape(trace.get('status', 'unknown'))}">{html.escape(trace.get('status', 'unknown'))}</span></div>
        <div><b>总耗时</b><br>{total_duration}</div>
        <div><b>节点数</b><br>{len(spans)}</div>
      </div>
      <div class="trace-langfuse">{html.escape(langfuse_hint)}</div>
      {error_cards}
      <table class="trace-table">
        <thead>
          <tr>
            <th>节点</th>
            <th>类型</th>
            <th>状态</th>
            <th>耗时</th>
            <th>关键信息</th>
          </tr>
        </thead>
        <tbody>
          {''.join(rows)}
        </tbody>
      </table>
    </div>
    """


def trace_status_label(trace_id: str | None) -> str:
    trace = get_local_trace(trace_id)
    if not trace:
        return "暂无 Trace"
    duration = _format_duration(_trace_duration_ms(trace))
    return (
        f"{trace.get('status', 'unknown')} | "
        f"{len(trace.get('spans', {}))} 个节点 | "
        f"{duration} | {trace.get('trace_id', '-')}"
    )


def _active_trace_id() -> str:
    request_trace_id = get_trace_id()
    if request_trace_id and request_trace_id != "-":
        _LOCAL_TRACE_ID.set(request_trace_id)
        return request_trace_id

    local_trace_id = _LOCAL_TRACE_ID.get()
    if local_trace_id:
        return local_trace_id

    generated = uuid4().hex
    _LOCAL_TRACE_ID.set(generated)
    return generated


def _ensure_local_trace(trace_id: str) -> dict[str, Any]:
    trace = _LOCAL_TRACES.get(trace_id)
    if trace is not None:
        return trace
    trace = {
        "trace_id": trace_id,
        "session_id": get_session_id(),
        "status": "running",
        "started_at": datetime.now().isoformat(timespec="milliseconds"),
        "ended_at": None,
        "updated_at": datetime.now().isoformat(timespec="milliseconds"),
        "span_count": 0,
        "spans": {},
        "roots": [],
    }
    _LOCAL_TRACES[trace_id] = trace
    return trace


def _trim_local_traces() -> None:
    while len(_LOCAL_TRACES) > MAX_LOCAL_TRACES:
        _LOCAL_TRACES.popitem(last=False)


def _sanitize(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if _is_sensitive_key(key_str):
                sanitized[key_str] = "***"
            else:
                sanitized[key_str] = _sanitize(item)
        return sanitized
    if isinstance(value, (list, tuple, set)):
        return [_sanitize(item) for item in list(value)[:20]]
    if isinstance(value, (str, int, float, bool)):
        return _truncate(value)
    return _truncate(str(value))


def _truncate(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    if len(value) <= MAX_VALUE_CHARS:
        return value
    return value[:MAX_VALUE_CHARS] + "...[truncated]"


def _is_sensitive_key(key: str) -> bool:
    lowered = key.lower()
    return any(marker in lowered for marker in SENSITIVE_KEYS)


def _merge_dicts(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base or {})
    merged.update(extra or {})
    return merged


def _strip_internal(trace: dict[str, Any]) -> dict[str, Any]:
    clean = dict(trace)
    clean["spans"] = {}
    for span_id, span in trace.get("spans", {}).items():
        clean_span = dict(span)
        clean_span.pop("start_perf", None)
        clean["spans"][span_id] = clean_span
    return clean


def _trace_duration_ms(trace: dict[str, Any]) -> float | None:
    spans = trace.get("spans", {})
    root_durations = [
        span.get("duration_ms")
        for span_id, span in spans.items()
        if not span.get("parent_id") and span.get("duration_ms") is not None
    ]
    if root_durations:
        return max(float(item) for item in root_durations)
    durations = [span.get("duration_ms") for span in spans.values() if span.get("duration_ms") is not None]
    if durations:
        return sum(float(item) for item in durations)
    return None


def _render_span_rows(spans: dict[str, Any], span_id: str, depth: int) -> list[str]:
    span = spans.get(span_id)
    if not span:
        return []
    indent = "&nbsp;" * (depth * 4)
    status = html.escape(str(span.get("status", "unknown")))
    status_class = f"trace-{status}"
    details = _span_details(span)
    row = f"""
      <tr>
        <td>{indent}<span class="trace-node-name">{html.escape(span.get('name', 'unknown'))}</span></td>
        <td>{html.escape(str(span.get('type', 'span')))}</td>
        <td><span class="trace-badge {status_class}">{status}</span></td>
        <td>{_format_duration(span.get('duration_ms'))}</td>
        <td>{details}</td>
      </tr>
    """
    rows = [row]
    for child_id in span.get("children", []):
        rows.extend(_render_span_rows(spans, child_id, depth + 1))
    return rows


def _span_details(span: dict[str, Any]) -> str:
    chips: list[str] = []
    metadata = span.get("metadata") or {}
    output = span.get("output") or {}
    usage = span.get("usage_details") or {}

    for key in ("query", "intent_type", "agent_name", "task_id", "tier", "latency_ms", "exception_type"):
        if key in metadata and metadata[key] not in (None, ""):
            chips.append(f"{key}: {metadata[key]}")
    if span.get("model"):
        chips.append(f"model: {span['model']}")
    if usage:
        total = usage.get("total_tokens")
        if total:
            chips.append(f"tokens: {total}")
    if isinstance(output, dict):
        for key in ("intent_type", "task_count", "tier", "row_count", "has_error"):
            if key in output:
                chips.append(f"{key}: {output[key]}")
    if span.get("status_message"):
        chips.append(f"error: {span['status_message']}")
    if not chips:
        return '<span class="trace-muted">-</span>'
    return " ".join(f"<span class=\"trace-chip\">{html.escape(str(item))}</span>" for item in chips[:8])


def _render_error_cards(spans: dict[str, Any]) -> str:
    errors = [span for span in spans.values() if span.get("status") == "error" or span.get("level") == "ERROR"]
    if not errors:
        return ""
    cards = []
    for span in errors[:5]:
        cards.append(
            f"""
            <div class="trace-error-card">
              <b>{html.escape(span.get('name', 'unknown'))}</b>
              <div>{html.escape(span.get('status_message') or '未提供错误信息')}</div>
            </div>
            """
        )
    return '<div class="trace-errors">' + "".join(cards) + "</div>"


def _format_duration(duration_ms: Any) -> str:
    if duration_ms is None:
        return '<span class="trace-muted">running</span>'
    try:
        value = float(duration_ms)
    except (TypeError, ValueError):
        return html.escape(str(duration_ms))
    if value >= 1000:
        return f"{value / 1000:.2f}s"
    return f"{value:.2f}ms"


def _empty_trace_html(message: str) -> str:
    return f"""
    <div class="trace-panel trace-empty">
      <div>{html.escape(message)}</div>
    </div>
    """
