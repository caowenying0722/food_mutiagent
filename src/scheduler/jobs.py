"""Lightweight interval scheduler for maintenance jobs."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from src.background import BackgroundTaskManager


@dataclass
class ScheduledJob:
    """A periodic maintenance job."""

    name: str
    interval_seconds: float
    handler: Callable[[], Any]
    run_in_background: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)
    last_run_at: Optional[float] = None
    next_run_at: float = 0.0
    run_count: int = 0
    status: str = "scheduled"
    last_error: Optional[str] = None

    def is_due(self, now: Optional[float] = None) -> bool:
        current_time = time.time() if now is None else now
        return current_time >= self.next_run_at


class Scheduler:
    """Runs due interval jobs synchronously or via the background manager."""

    def __init__(self, background_manager: Optional[BackgroundTaskManager] = None):
        self.background_manager = background_manager
        self._jobs: Dict[str, ScheduledJob] = {}

    def add_interval_job(
        self,
        name: str,
        interval_seconds: float,
        handler: Callable[[], Any],
        *,
        run_immediately: bool = False,
        run_in_background: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
        now: Optional[float] = None,
    ) -> ScheduledJob:
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive")
        current_time = time.time() if now is None else now
        job = ScheduledJob(
            name=name,
            interval_seconds=interval_seconds,
            handler=handler,
            run_in_background=run_in_background,
            metadata=metadata or {},
            next_run_at=current_time if run_immediately else current_time + interval_seconds,
        )
        self._jobs[name] = job
        return job

    def get_job(self, name: str) -> Optional[ScheduledJob]:
        return self._jobs.get(name)

    def list_jobs(self) -> List[ScheduledJob]:
        return list(self._jobs.values())

    def due_jobs(self, now: Optional[float] = None) -> List[ScheduledJob]:
        return [job for job in self._jobs.values() if job.is_due(now)]

    def run_pending(self, now: Optional[float] = None) -> List[Dict[str, Any]]:
        current_time = time.time() if now is None else now
        results: List[Dict[str, Any]] = []
        for job in self.due_jobs(current_time):
            results.append(self._run_job(job, current_time))
        return results

    def _run_job(self, job: ScheduledJob, now: float) -> Dict[str, Any]:
        job.last_run_at = now
        job.next_run_at = now + job.interval_seconds
        job.run_count += 1
        job.last_error = None

        if job.run_in_background:
            if self.background_manager is None:
                job.status = "failed"
                job.last_error = "background_manager_required"
                return {"job": job.name, "status": "failed", "error": job.last_error}
            task = self.background_manager.submit(job.name, job.handler, metadata=job.metadata)
            job.status = "submitted"
            return {"job": job.name, "status": "submitted", "background_task_id": task.task_id}

        try:
            result = job.handler()
            job.status = "completed"
            return {"job": job.name, "status": "completed", "result": result}
        except Exception as exc:
            job.status = "failed"
            job.last_error = str(exc)
            return {"job": job.name, "status": "failed", "error": str(exc)}
