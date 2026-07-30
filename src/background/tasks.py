"""Small background task manager for slow non-chat work."""

from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Callable, Dict, Optional
from uuid import uuid4


@dataclass
class BackgroundTask:
    """Runtime state for a submitted background task."""

    task_id: str
    name: str
    status: str = "pending"
    result: Any = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None


class BackgroundTaskManager:
    """Executes slow jobs outside the request path."""

    def __init__(self, max_workers: int = 2):
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="nutrition-bg")
        self._tasks: Dict[str, BackgroundTask] = {}
        self._futures: Dict[str, Future] = {}
        self._lock = Lock()

    def submit(
        self,
        name: str,
        fn: Callable[..., Any],
        *args: Any,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> BackgroundTask:
        task = BackgroundTask(task_id=str(uuid4()), name=name, metadata=metadata or {})
        with self._lock:
            self._tasks[task.task_id] = task
        future = self._executor.submit(self._run, task.task_id, fn, args, kwargs)
        with self._lock:
            self._futures[task.task_id] = future
        return task

    def get(self, task_id: str) -> Optional[BackgroundTask]:
        with self._lock:
            return self._tasks.get(task_id)

    def list_tasks(self) -> list[BackgroundTask]:
        with self._lock:
            return sorted(self._tasks.values(), key=lambda item: item.created_at, reverse=True)

    def wait(self, task_id: str, timeout: Optional[float] = None) -> Any:
        with self._lock:
            future = self._futures[task_id]
        return future.result(timeout=timeout)

    def shutdown(self, *, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait)

    def _run(
        self,
        task_id: str,
        fn: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: Dict[str, Any],
    ) -> Any:
        self._set_task(task_id, status="running", started_at=time.time())
        try:
            result = fn(*args, **kwargs)
            self._set_task(task_id, status="completed", result=result, finished_at=time.time())
            return result
        except Exception as exc:
            self._set_task(task_id, status="failed", error=str(exc), finished_at=time.time())
            raise

    def _set_task(self, task_id: str, **updates: Any) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return
            for key, value in updates.items():
                setattr(task, key, value)
