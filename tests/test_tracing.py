"""Tests for local tracing used by the debug UI."""

from __future__ import annotations

import pytest

from src.request_context import reset_context, set_session_id, set_trace_id
from src.tracing import get_local_trace, render_trace_debug_html, safe_update_observation, trace_span


def test_local_trace_records_nested_spans():
    trace_token = set_trace_id("trace-test-nested")
    session_token = set_session_id("session-test")
    try:
        with trace_span(name="root", input_data={"query": "鸡胸肉"}) as root:
            with trace_span(name="child", metadata={"agent_name": "router"}) as child:
                safe_update_observation(child, output={"intent_type": "simple"})
            safe_update_observation(root, output={"status": "success"})

        trace = get_local_trace("trace-test-nested")
        assert trace is not None
        assert trace["session_id"] == "session-test"
        assert trace["status"] == "success"
        assert len(trace["spans"]) == 2

        root_span = next(span for span in trace["spans"].values() if span["name"] == "root")
        child_span = next(span for span in trace["spans"].values() if span["name"] == "child")
        assert child_span["parent_id"] == root_span["id"]
        assert child_span["output"]["intent_type"] == "simple"
    finally:
        reset_context(trace_token, kind="trace_id")
        reset_context(session_token, kind="session_id")


def test_trace_debug_html_highlights_errors():
    trace_token = set_trace_id("trace-test-error")
    session_token = set_session_id("session-test")
    try:
        with pytest.raises(RuntimeError):
            with trace_span(name="root"):
                raise RuntimeError("boom")

        html = render_trace_debug_html("trace-test-error")
        assert "trace-error-card" in html
        assert "root" in html
        assert "boom" in html
    finally:
        reset_context(trace_token, kind="trace_id")
        reset_context(session_token, kind="session_id")
