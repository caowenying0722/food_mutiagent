"""Tests for async orchestration and streaming."""

import asyncio
from uuid import uuid4

from src.config import CONFIG
from src.graph.orchestration import AsyncOrchestrator


def test_async_orchestrator_uses_configured_synthesis_token_budget():
    orchestrator = AsyncOrchestrator()

    assert orchestrator.synthesizer_llm.max_tokens == CONFIG.orchestrator.synthesis_max_tokens
    assert orchestrator.synthesizer_llm.max_tokens >= 2000


def test_async_orchestrator_run_for_chitchat():
    orchestrator = AsyncOrchestrator()
    result = asyncio.run(orchestrator.run("我叫小红", {"conversation_history": "", "user_profile": ""}))
    assert result["intent_type"] == "chitchat"
    assert "llm_analysis" in result["final_result"]


def test_async_orchestrator_streams_complex_query():
    orchestrator = AsyncOrchestrator()

    async def _collect():
        events = []
        async for event in orchestrator.astream("制定一周减脂计划", {"conversation_history": "", "user_profile": ""}):
            events.append(event)
        return events

    events = asyncio.run(_collect())
    event_types = [event["type"] for event in events]
    assert "intent" in event_types
    assert "final_result" in event_types
    final_event = next(event for event in reversed(events) if event["type"] == "final_result")
    assert final_event["result"]["intent_type"] == "complex"


def test_async_orchestrator_expands_complex_followup():
    orchestrator = AsyncOrchestrator()
    context = {
        "conversation_history": "\n".join(
            [
                "用户: 制定一周减脂计划",
                "助手: 我已经整理到候选食材和一份核心食谱，可以继续细化。",
                "用户: 细化",
            ]
        ),
        "user_profile": "",
    }

    result = asyncio.run(orchestrator.run("细化", context))

    assert result["intent_type"] == "complex"
    assert "未识别到明确食物" not in str(result["final_result"])


def test_async_orchestrator_handles_rice_replacement_followup():
    orchestrator = AsyncOrchestrator()
    context = {
        "conversation_history": "\n".join(
            [
                "用户: 我23岁，女生，体重110斤，身高168cm，想两个月减到100斤，平时只走路，没有忌口，两个月减10斤，帮我规划减脂计划",
                "助手: 我已经整理到候选食材和一份核心食谱，可以继续细化。",
                "用户: 我不想吃米饭怎么办",
            ]
        ),
        "user_profile": "",
    }

    result = asyncio.run(orchestrator.run("我不想吃米饭怎么办", context))

    assert result["intent_type"] == "complex"
    assert "task_results" in result["final_result"]
    assert "rows" not in result["final_result"]
    response_text = str(result["final_result"])
    assert "红薯" in response_text or "替换" in response_text
    assert "📊 查询结果" not in response_text


def test_async_orchestrator_resumes_active_task_graph():
    orchestrator = AsyncOrchestrator()
    session_id = f"resume-{uuid4()}"
    graph = orchestrator.task_graph_store.create_graph(
        user_id=session_id,
        session_id=session_id,
        root_query="制定一周减脂计划",
        tasks=[
            {
                "id": "1",
                "name": "查询候选食材",
                "description": "查询适合减脂的高蛋白食材",
                "dependencies": [],
                "tool_name": "nutrition.text2sql.query",
            },
            {
                "id": "2",
                "name": "生成核心食谱",
                "description": "生成适合减脂的一周可轮换主餐和加餐建议",
                "dependencies": ["1"],
                "tool_name": "nutrition.recipe.generate",
            },
        ],
        metadata={"reasoning": "测试恢复执行"},
    )
    orchestrator.task_graph_store.update_graph_status(graph.graph_id, "running")
    orchestrator.task_graph_store.update_task(
        graph.graph_id,
        "1",
        status="completed",
        result={"success": True, "rows": [{"name": "鸡胸肉", "calories": 165}]},
    )

    result = asyncio.run(
        orchestrator.run(
            "继续",
            {
                "conversation_history": "",
                "user_profile": "",
                "session_id": session_id,
                "user_id": session_id,
            },
        )
    )

    assert result["intent_type"] == "complex"
    assert result["final_result"]["resumed_task_graph_id"] == graph.graph_id
    assert set(result["final_result"]["task_results"]) == {"1", "2"}

    loaded = orchestrator.task_graph_store.get_graph(graph.graph_id)
    assert loaded is not None
    assert loaded.status == "completed"
    assert {task.task_id: task.status for task in loaded.tasks} == {
        "1": "completed",
        "2": "completed",
    }
