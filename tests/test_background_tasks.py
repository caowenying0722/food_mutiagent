import pytest

from src.background import BackgroundTaskManager


def test_background_task_manager_completes_task():
    manager = BackgroundTaskManager(max_workers=1)
    try:
        task = manager.submit("double", lambda value: value * 2, 21)
        assert manager.wait(task.task_id, timeout=5) == 42

        loaded = manager.get(task.task_id)
        assert loaded is not None
        assert loaded.status == "completed"
        assert loaded.result == 42
        assert loaded.started_at is not None
        assert loaded.finished_at is not None
    finally:
        manager.shutdown()


def test_background_task_manager_records_failure():
    manager = BackgroundTaskManager(max_workers=1)

    def fail():
        raise ValueError("boom")

    try:
        task = manager.submit("fail", fail)
        with pytest.raises(ValueError):
            manager.wait(task.task_id, timeout=5)

        loaded = manager.get(task.task_id)
        assert loaded is not None
        assert loaded.status == "failed"
        assert loaded.error == "boom"
    finally:
        manager.shutdown()


def test_background_task_manager_lists_tasks():
    manager = BackgroundTaskManager(max_workers=1)
    try:
        task = manager.submit("noop", lambda: "ok")
        manager.wait(task.task_id, timeout=5)

        tasks = manager.list_tasks()
        assert any(item.task_id == task.task_id for item in tasks)
    finally:
        manager.shutdown()
