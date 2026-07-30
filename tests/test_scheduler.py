from src.background import BackgroundTaskManager
from src.scheduler import Scheduler


def test_scheduler_runs_due_interval_job_and_updates_next_run():
    calls = []
    scheduler = Scheduler()
    scheduler.add_interval_job(
        "memory_consolidation",
        60,
        lambda: calls.append("ran") or "ok",
        run_immediately=True,
        now=100.0,
    )

    results = scheduler.run_pending(now=100.0)
    job = scheduler.get_job("memory_consolidation")

    assert results == [{"job": "memory_consolidation", "status": "completed", "result": "ok"}]
    assert calls == ["ran"]
    assert job is not None
    assert job.run_count == 1
    assert job.next_run_at == 160.0
    assert scheduler.run_pending(now=120.0) == []


def test_scheduler_submits_background_job():
    manager = BackgroundTaskManager(max_workers=1)
    scheduler = Scheduler(background_manager=manager)
    try:
        scheduler.add_interval_job(
            "rag_health_check",
            30,
            lambda: "healthy",
            run_immediately=True,
            run_in_background=True,
            now=200.0,
        )

        results = scheduler.run_pending(now=200.0)

        assert results[0]["job"] == "rag_health_check"
        assert results[0]["status"] == "submitted"
        assert manager.wait(results[0]["background_task_id"], timeout=5) == "healthy"
    finally:
        manager.shutdown()
