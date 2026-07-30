"""Request-scoped context shared across logs, traces and metrics."""

from __future__ import annotations

from contextvars import ContextVar, Token

TRACE_ID_VAR: ContextVar[str] = ContextVar("trace_id", default="-")
SESSION_ID_VAR: ContextVar[str] = ContextVar("session_id", default="-")
INTENT_TYPE_VAR: ContextVar[str] = ContextVar("intent_type", default="unknown")


def set_trace_id(trace_id: str) -> Token[str]:
    return TRACE_ID_VAR.set(trace_id)


def get_trace_id() -> str:
    return TRACE_ID_VAR.get()


def set_session_id(session_id: str) -> Token[str]:
    return SESSION_ID_VAR.set(session_id)


def get_session_id() -> str:
    return SESSION_ID_VAR.get()


def set_intent_type(intent_type: str) -> Token[str]:
    return INTENT_TYPE_VAR.set(intent_type)


def get_intent_type() -> str:
    return INTENT_TYPE_VAR.get()


def reset_context(token: Token[str], *, kind: str) -> None:
    if kind == "trace_id":
        TRACE_ID_VAR.reset(token)
    elif kind == "session_id":
        SESSION_ID_VAR.reset(token)
    elif kind == "intent_type":
        INTENT_TYPE_VAR.reset(token)
