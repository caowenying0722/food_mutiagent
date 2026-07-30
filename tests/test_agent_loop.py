import asyncio

from src.graph.orchestration import AsyncOrchestrator


def test_guidance_is_registered_as_tool():
    orchestrator = AsyncOrchestrator()
    tool_names = {spec.name for spec in orchestrator.tool_registry.list_specs()}

    assert "nutrition.guidance.answer" in tool_names


def test_result_evaluator_rejects_irrelevant_rag_result():
    orchestrator = AsyncOrchestrator()
    rag_result = {
        "success": True,
        "results": [
            {
                "score": 0.9,
                "text": "白菜是一种常见蔬菜，含有维生素和膳食纤维。",
                "metadata": {"name": "白菜"},
            }
        ],
    }

    evaluation = orchestrator._evaluate_tool_result("我刚刚问了什么？", "nutrition.rag.search", rag_result)

    assert evaluation["can_answer"] is False
    assert evaluation["relevant"] is False


def test_guidance_query_uses_agent_loop_guidance_tool_only():
    orchestrator = AsyncOrchestrator()

    async def _collect():
        events = []
        async for event in orchestrator.astream("给我几条通用的减脂基本原则", {"conversation_history": "", "user_profile": ""}):
            events.append(event)
        return events

    events = asyncio.run(_collect())
    final = next(event for event in reversed(events) if event["type"] == "final_result")["result"]
    statuses = [event.get("message", "") for event in events if event["type"] == "status"]

    assert all("数据库" not in status for status in statuses)
    assert final["intent_type"] == "guidance"
    assert final["agent_loop"][0]["tool_name"] == "nutrition.guidance.answer"
    assert final["agent_loop"][0]["accepted"] is True


def test_rag_success_path_keeps_raw_rag_result_and_agent_loop_trace():
    orchestrator = AsyncOrchestrator()

    result = asyncio.run(orchestrator.run("藜麦的营养成分是什么？", {"conversation_history": "", "user_profile": ""}))

    assert result["intent_type"] == "simple"
    assert "results" in result["final_result"]
    assert result["agent_loop"][0]["tool_name"] == "nutrition.rag.search"
    assert result["agent_loop"][0]["accepted"] is True
