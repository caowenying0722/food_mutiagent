"""Tests for session persistence."""

from src.session_store import SessionStore


def test_session_store_creates_and_loads_session():
    store = SessionStore()
    session_id, session = store.get_or_create_session(None)
    assert session_id
    assert session["messages"] == []

    store.save_session(
        session_id,
        [
            {"role": "user", "content": "你好", "metadata": {}},
            {"role": "assistant", "content": "你好呀", "metadata": {}},
        ],
        "用户喜欢高蛋白",
    )
    loaded = store.load_session(session_id)
    assert loaded is not None
    assert loaded["messages"][-1]["content"] == "你好呀"
    assert loaded["user_profile"] == "用户喜欢高蛋白"


def test_session_store_clear_session():
    store = SessionStore()
    session_id, _ = store.get_or_create_session(None)
    store.save_session(session_id, [{"role": "user", "content": "test", "metadata": {}}], "")
    store.clear_session(session_id)
    assert store.load_session(session_id) is None
