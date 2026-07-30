import asyncio
from uuid import uuid4

from src.web.app import NutritionAssistantApp


async def _send(app: NutritionAssistantApp, message: str, history=None, session_id=None):
    last_state = None
    seen_assistant_texts = []
    async for state in app.process_message(message, history or [], session_id):
        last_state = state
        current_history = state[1]
        if current_history:
            seen_assistant_texts.append(current_history[-1]["content"])
    assert last_state is not None
    return {
        "history": last_state[1],
        "memory_status": last_state[2],
        "session_id": last_state[3],
        "assistant": last_state[1][-1]["content"],
        "seen_assistant_texts": seen_assistant_texts,
    }


def test_frontend_general_fat_loss_guidance_skips_database_dead_end():
    app = NutritionAssistantApp()
    session_id = f"dialogue-guidance-{uuid4()}"

    result = asyncio.run(_send(app, "给我几条通用的减脂基本原则", session_id=session_id))

    answer = result["assistant"]
    assert "没有找到与您问题匹配" not in answer
    assert "查询结果" not in answer
    assert "减脂" in answer
    assert "热量" in answer or "蛋白质" in answer
    assert all("正在查询数据库" not in text for text in result["seen_assistant_texts"])


def test_frontend_context_question_uses_conversation_history():
    app = NutritionAssistantApp()
    session_id = f"dialogue-context-{uuid4()}"

    first = asyncio.run(_send(app, "你好，我叫小红", session_id=session_id))
    second = asyncio.run(_send(app, "我刚刚问了什么？", history=first["history"], session_id=first["session_id"]))

    answer = second["assistant"]
    assert "白菜" not in answer
    assert "你好，我叫小红" in answer


def test_frontend_natural_language_memory_save_and_recall():
    app = NutritionAssistantApp()
    session_id = f"dialogue-memory-{uuid4()}"

    first = asyncio.run(_send(app, "我叫阿青，我的目标是减脂", session_id=session_id))
    saved = asyncio.run(_send(app, "请保存记忆", history=first["history"], session_id=first["session_id"]))
    recalled = asyncio.run(_send(app, "我叫什么？我的目标是什么？", history=saved["history"], session_id=saved["session_id"]))

    assert "记忆" in saved["assistant"]
    answer = recalled["assistant"]
    assert "阿青" in answer
    assert "减脂" in answer


def test_frontend_name_recall_does_not_parse_current_question_as_name():
    app = NutritionAssistantApp()
    session_id = f"dialogue-name-{uuid4()}"

    first = asyncio.run(_send(app, "我名字叫cwy", session_id=session_id))
    recalled = asyncio.run(_send(app, "我叫什么名字？", history=first["history"], session_id=first["session_id"]))

    answer = recalled["assistant"]
    assert "cwy" in answer
    assert "什么名字" not in answer


def test_frontend_followup_does_not_leak_internal_rewrite_prompt():
    app = NutritionAssistantApp()
    session_id = f"dialogue-followup-{uuid4()}"

    first = asyncio.run(_send(app, "制定一周减脂计划", session_id=session_id))
    second = asyncio.run(_send(app, "细化", history=first["history"], session_id=first["session_id"]))

    answer = second["assistant"]
    assert "用户追问" not in answer
    assert "不要当作" not in answer


def test_frontend_complex_clarification_collects_slots_and_executes_plan():
    app = NutritionAssistantApp()
    session_id = f"dialogue-clarification-{uuid4()}"

    first = asyncio.run(_send(app, "我身高168体重110，23岁，性别女，想减重", session_id=session_id))
    second = asyncio.run(_send(app, "一个月内减下来，没有忌口，不爱运动", history=first["history"], session_id=first["session_id"]))
    third = asyncio.run(_send(app, "没有常吃食物", history=second["history"], session_id=second["session_id"]))

    assert "置信度" not in first["assistant"]
    assert "置信度" not in second["assistant"]
    assert "置信度" not in third["assistant"]
    assert "需要更多信息" in first["assistant"] or "补充" in first["assistant"]
    assert "饮食" in second["assistant"] or "常吃" in second["assistant"]
    assert "减脂" in third["assistant"] or "减重" in third["assistant"]
    assert "需要更多信息" not in third["assistant"]
