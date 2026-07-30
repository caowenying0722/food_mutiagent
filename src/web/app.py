"""Gradio web interface for Nutrition Assistant."""

from __future__ import annotations

import asyncio
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
from uuid import uuid4

import gradio as gr
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=False)
env_name = os.getenv("NUTRITION_ENV", "dev").strip().lower() or "dev"
load_dotenv(PROJECT_ROOT / f".env.{env_name}", override=False)

from src.database.connection import init_database
from src.graph.orchestration import create_graph
from src.logging_config import configure_logging, get_logger
from src.metrics import record_http_request
from src.request_context import get_intent_type, reset_context, set_intent_type, set_session_id, set_trace_id
from src.security.content_filter import get_content_filter
from src.session_store import SessionStore
from src.tools.memory.long_term import LongTermMemory
from src.tools.memory.short_term import ShortTermMemory
from src.tools.rag.loader import get_rag_retriever
from src.tracing import (
    flush_langfuse,
    get_latest_trace_id_for_session,
    render_trace_debug_html,
    safe_update_observation,
    trace_span,
    trace_status_label,
)
from src.web.ui import build_gradio_demo, get_ui_launch_kwargs

logger = get_logger("nutrition.web")


class NutritionAssistantApp:
    """Gradio-based web interface for the nutrition assistant."""

    def __init__(self):
        configure_logging()
        init_database()
        _rag = get_rag_retriever()  # Pre-initialize RAG with nutrition documents
        logger.info("RAG initialized", extra={"payload": {"rag_ready": _rag._bm25_index is not None}})
        self.graph = create_graph()
        self.session_store = SessionStore()
        self.content_filter = get_content_filter()

    async def process_message(
        self,
        message: str,
        history: List[dict] | None,
        session_id: str | None,
    ):
        history = history or []
        if not message or not message.strip():
            yield "", history, "", session_id or "", session_id or "", trace_status_label(None), render_trace_debug_html(None)
            return

        session_id, session_data = self.session_store.get_or_create_session(session_id)
        trace_id = str(uuid4())
        trace_token = set_trace_id(trace_id)
        session_token = set_session_id(session_id)
        intent_token = set_intent_type("unknown")
        started_at = time.perf_counter()

        short_term_memory = ShortTermMemory.from_records(session_data.get("messages", []))
        long_term_memory = LongTermMemory(user_id=session_id)

        history = list(history)
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": "正在识别意图..."})
        assistant_index = len(history) - 1

        try:
            with trace_span(
                name="web.process_message",
                input_data={"message": message},
                metadata={"session_id": session_id},
            ) as request_span:
                logger.info(
                    "Request entered",
                    extra={"payload": {"session_id": session_id, "message_length": len(message)}},
                )
                input_check = self.content_filter.check_input(message)
                if input_check.blocked:
                    history[assistant_index]["content"] = input_check.response or "请求被安全策略拦截。"
                    short_term_memory.add("user", message)
                    short_term_memory.add("assistant", history[assistant_index]["content"])
                    self.session_store.save_session(
                        session_id,
                        short_term_memory.to_records(),
                        session_data.get("user_profile", ""),
                        session_data.get("state", {}),
                    )
                    duration = time.perf_counter() - started_at
                    record_http_request("blocked", "blocked", duration)
                    safe_update_observation(
                        request_span,
                        output={"status": "blocked", "duration_ms": int(duration * 1000)},
                        metadata={"intent_type": "blocked"},
                    )
                    yield "", history, "", session_id, session_id, trace_status_label(trace_id), render_trace_debug_html(trace_id)
                    return

                short_term_memory.add("user", message)
                yield "", history, "", session_id, session_id, trace_status_label(trace_id), render_trace_debug_html(trace_id)

                clarification = self._handle_clarification_turn(message, session_data)
                if clarification is not None:
                    if clarification["ready"]:
                        message_for_graph = clarification["query"]
                        history[assistant_index]["content"] = "信息已补充完整，正在为您规划..."
                        yield "", history, "", session_id, session_id, trace_status_label(trace_id), render_trace_debug_html(trace_id)
                    else:
                        response_text = self._clarification_prompt(clarification["missing_slots"])
                        history[assistant_index]["content"] = response_text
                        short_term_memory.add("assistant", response_text)
                        session_data["state"] = {"clarification": clarification["state"]}
                        self.session_store.save_session(
                            session_id,
                            short_term_memory.to_records(),
                            session_data.get("user_profile", ""),
                            session_data.get("state", {}),
                        )
                        duration = time.perf_counter() - started_at
                        record_http_request("complex", "clarification", duration)
                        safe_update_observation(
                            request_span,
                            output={"status": "clarification", "missing_slots": clarification["missing_slots"]},
                            metadata={"intent_type": "complex"},
                        )
                        yield "", history, "", session_id, session_id, trace_status_label(trace_id), render_trace_debug_html(trace_id)
                        return
                elif self._should_start_clarification(message):
                    slots = self._extract_clarification_slots(message)
                    missing = self._missing_clarification_slots(slots)
                    if missing:
                        response_text = self._clarification_prompt(missing)
                        history[assistant_index]["content"] = response_text
                        short_term_memory.add("assistant", response_text)
                        state = {
                            "clarification": {
                                "root_query": message,
                                "slots": slots,
                                "pending_slots": missing,
                                "questions_for_human": [],
                            }
                        }
                        session_data["state"] = state
                        self.session_store.save_session(
                            session_id,
                            short_term_memory.to_records(),
                            session_data.get("user_profile", ""),
                            state,
                        )
                        duration = time.perf_counter() - started_at
                        record_http_request("complex", "clarification", duration)
                        safe_update_observation(
                            request_span,
                            output={"status": "clarification_started", "missing_slots": missing},
                            metadata={"intent_type": "complex"},
                        )
                        yield "", history, "", session_id, session_id, trace_status_label(trace_id), render_trace_debug_html(trace_id)
                        return
                    message_for_graph = self._compose_clarified_query(message, slots)
                else:
                    message_for_graph = message

                if self._is_memory_save_request(message):
                    memory_text = await self._save_memory_from_conversation(
                        short_term_memory=short_term_memory,
                        long_term_memory=long_term_memory,
                        session_id=session_id,
                        user_profile=session_data.get("user_profile", ""),
                        state=session_data.get("state", {}),
                    )
                    history[assistant_index]["content"] = memory_text
                    short_term_memory.add("assistant", memory_text)
                    self.session_store.save_session(
                        session_id,
                        short_term_memory.to_records(),
                        session_data.get("user_profile", ""),
                        session_data.get("state", {}),
                    )
                    duration = time.perf_counter() - started_at
                    record_http_request("memory", "success", duration)
                    safe_update_observation(
                        request_span,
                        output={"status": "success", "intent_type": "memory", "duration_ms": int(duration * 1000)},
                        metadata={"intent_type": "memory"},
                    )
                    yield "", history, "记忆已保存", session_id, session_id, trace_status_label(trace_id), render_trace_debug_html(trace_id)
                    return

                context = await self._build_context_async(short_term_memory, long_term_memory, session_data, session_id)
                streamed_text = ""
                final_result: Dict[str, Any] | None = None

                async for event in self.graph.astream(message_for_graph, context):
                    event_type = event.get("type")
                    if event_type == "intent":
                        history[assistant_index]["content"] = event.get("message", history[assistant_index]["content"])
                    elif event_type == "status":
                        history[assistant_index]["content"] = event.get("message", history[assistant_index]["content"])
                    elif event_type == "token":
                        streamed_text += event.get("content", "")
                        history[assistant_index]["content"] = streamed_text
                    elif event_type == "final_result":
                        final_result = event.get("result", {})
                        final_text = event.get("content") or streamed_text or self._format_response(final_result)
                        filtered_text, _ = self.content_filter.filter_output(final_text)
                        history[assistant_index]["content"] = filtered_text
                    yield "", history, "", session_id, session_id, trace_status_label(trace_id), render_trace_debug_html(trace_id)

                assistant_response = history[assistant_index]["content"]
                short_term_memory.add("assistant", assistant_response)
                session_state = dict(session_data.get("state", {}) or {})
                if final_result and final_result.get("needs_human_input"):
                    session_state["clarification"] = self._build_clarification_state(
                        root_query=message_for_graph,
                        message=message,
                        result=final_result,
                    )
                else:
                    session_state.pop("clarification", None)
                session_data["state"] = session_state
                memory_status = await self._after_response(
                    short_term_memory=short_term_memory,
                    long_term_memory=long_term_memory,
                    session_id=session_id,
                    user_profile=context.get("user_profile", session_data.get("user_profile", "")),
                    state=session_state,
                )
                duration = time.perf_counter() - started_at
                intent = (final_result or {}).get("intent_type", get_intent_type())
                record_http_request(intent, "success", duration)
                safe_update_observation(
                    request_span,
                    output={
                        "status": "success",
                        "intent_type": intent,
                        "duration_ms": int(duration * 1000),
                        "has_error": bool((final_result or {}).get("error")),
                    },
                    metadata={"intent_type": intent},
                )
                yield "", history, memory_status, session_id, session_id, trace_status_label(trace_id), render_trace_debug_html(trace_id)
        except Exception as exc:
            logger.exception("Request processing failed")
            history[assistant_index]["content"] = f"抱歉，处理您的请求时出现错误: {str(exc)}"
            short_term_memory.add("assistant", history[assistant_index]["content"])
            self.session_store.save_session(session_id, short_term_memory.to_records(), session_data.get("user_profile", ""), session_data.get("state", {}))
            duration = time.perf_counter() - started_at
            record_http_request(get_intent_type(), "error", duration)
            yield "", history, "", session_id, session_id, trace_status_label(trace_id), render_trace_debug_html(trace_id)
        finally:
            flush_langfuse()
            reset_context(trace_token, kind="trace_id")
            reset_context(session_token, kind="session_id")
            reset_context(intent_token, kind="intent_type")

    async def _build_context_async(
        self,
        short_term_memory: ShortTermMemory,
        long_term_memory: LongTermMemory,
        session_data: Dict[str, Any],
        session_id: str,
    ) -> Dict[str, Any]:
        context: Dict[str, Any] = {
            "conversation_history": short_term_memory.get_conversation_context(),
            "user_profile": session_data.get("user_profile", ""),
            "session_id": session_id,
            "user_id": session_id,
        }
        try:
            memories = await asyncio.to_thread(long_term_memory.recall, "", None, 10)
            if memories:
                profile_parts = [
                    f"- [{memory.get('memory_type', '')}] {memory.get('content', '')}"
                    for memory in memories
                ]
                context["user_profile"] = "\n".join(profile_parts)
        except Exception:
            pass
        return context

    def _build_clarification_state(self, root_query: str, message: str, result: Dict[str, Any]) -> Dict[str, Any]:
        slots = self._extract_clarification_slots(root_query)
        slots.update(self._extract_clarification_slots(message))
        missing = self._missing_clarification_slots(slots)
        return {
            "root_query": root_query,
            "slots": slots,
            "pending_slots": missing,
            "questions_for_human": result.get("questions_for_human", []),
        }

    def _handle_clarification_turn(self, message: str, session_data: Dict[str, Any]) -> Dict[str, Any] | None:
        state = dict((session_data.get("state") or {}).get("clarification") or {})
        if not state:
            return None

        root_query = str(state.get("root_query") or "")
        slots = dict(state.get("slots") or {})
        slots.update(self._extract_clarification_slots(message, pending_slots=state.get("pending_slots") or []))
        missing = self._missing_clarification_slots(slots)
        updated_state = {
            "root_query": root_query,
            "slots": slots,
            "pending_slots": missing,
            "questions_for_human": state.get("questions_for_human", []),
        }
        if missing:
            return {"ready": False, "missing_slots": missing, "state": updated_state}
        return {
            "ready": True,
            "missing_slots": [],
            "state": updated_state,
            "query": self._compose_clarified_query(root_query, slots),
        }

    def _should_start_clarification(self, message: str) -> bool:
        slots = self._extract_clarification_slots(message)
        has_weight_profile = "height" in slots or "weight" in slots or "age" in slots or "gender" in slots
        has_goal = "goal" in slots
        asks_plan = any(keyword in message for keyword in ("计划", "规划", "安排", "方案", "菜单", "食谱", "怎么减", "想减"))
        return has_goal and (has_weight_profile or asks_plan)

    def _extract_clarification_slots(
        self,
        text: str,
        pending_slots: List[str] | None = None,
    ) -> Dict[str, str]:
        slots: Dict[str, str] = {}
        pending = set(pending_slots or [])
        normalized = text.strip()

        height = re.search(r"身高\s*(\d{2,3})", normalized)
        if height:
            slots["height"] = f"{height.group(1)}cm"
        weight = re.search(r"体重\s*(\d{2,3})", normalized)
        if weight:
            slots["weight"] = f"{weight.group(1)}斤"
        age = re.search(r"(\d{1,2})\s*岁", normalized)
        if age:
            slots["age"] = f"{age.group(1)}岁"
        if "女" in normalized:
            slots["gender"] = "女"
        elif "男" in normalized:
            slots["gender"] = "男"

        if any(keyword in normalized for keyword in ("减脂", "减重", "减肥", "瘦")):
            slots["goal"] = "减脂"
        elif "增肌" in normalized:
            slots["goal"] = "增肌"
        elif "控糖" in normalized:
            slots["goal"] = "控糖"

        time_match = re.search(r"([一二三四五六七八九十\d]+)\s*(天|周|个月|月|年)(?:内|以内|之内)?", normalized)
        if time_match and any(keyword in normalized for keyword in ("减", "瘦", "下来", "目标", "内")):
            slots["timeframe"] = time_match.group(0)
        if "一个月" in normalized and "timeframe" not in slots:
            slots["timeframe"] = "一个月内"

        if any(keyword in normalized for keyword in ("没有忌口", "无忌口", "不忌口", "没有过敏", "不过敏")):
            slots["diet_restrictions"] = "没有忌口"
        elif any(keyword in normalized for keyword in ("忌口", "过敏", "不吃")):
            slots["diet_restrictions"] = normalized

        if any(keyword in normalized for keyword in ("不爱运动", "不运动", "很少运动", "没有运动", "只走路")):
            slots["exercise_habit"] = "不爱运动"
        elif any(keyword in normalized for keyword in ("运动", "健身", "跑步", "走路")):
            slots["exercise_habit"] = normalized

        if any(keyword in normalized for keyword in ("没有常吃食物", "无常吃食物", "没有固定", "随便吃")):
            slots["food_preference"] = "没有固定常吃食物"
        elif any(keyword in normalized for keyword in ("三餐", "早餐", "午餐", "晚餐", "常吃", "饮食")):
            slots["food_preference"] = normalized

        return slots

    def _missing_clarification_slots(self, slots: Dict[str, str]) -> List[str]:
        missing: List[str] = []
        if "goal" not in slots:
            missing.append("goal")
        if "timeframe" not in slots:
            missing.append("timeframe")
        if "diet_restrictions" not in slots:
            missing.append("diet_restrictions")
        if "exercise_habit" not in slots:
            missing.append("exercise_habit")
        if "food_preference" not in slots:
            missing.append("food_preference")
        return missing

    def _clarification_prompt(self, missing_slots: List[str]) -> str:
        labels = {
            "goal": "目标（如减脂、增肌或控糖）",
            "timeframe": "目标周期（例如一个月、两个月）",
            "diet_restrictions": "忌口或过敏情况（没有也可以说没有）",
            "exercise_habit": "运动习惯（例如不爱运动、只走路、每周运动几次）",
            "food_preference": "饮食习惯或常吃食物（没有固定也可以说没有固定）",
        }
        questions = "\n".join(f"- {labels[slot]}" for slot in missing_slots if slot in labels)
        return f"我还需要补充这些信息后就可以开始规划：\n{questions}"

    def _compose_clarified_query(self, root_query: str, slots: Dict[str, str]) -> str:
        slot_text = "，".join(
            f"{label}{slots[key]}"
            for key, label in (
                ("height", "身高"),
                ("weight", "体重"),
                ("age", "年龄"),
                ("gender", "性别"),
                ("goal", "目标"),
                ("timeframe", "周期"),
                ("diet_restrictions", "忌口"),
                ("exercise_habit", "运动习惯"),
                ("food_preference", "饮食习惯"),
            )
            if key in slots
        )
        return f"{root_query}。补充信息：{slot_text}。请基于这些信息制定一份可执行的减脂饮食计划。"

    def _is_memory_save_request(self, message: str) -> bool:
        normalized = message.strip()
        explicit_save = any(keyword in normalized for keyword in ("保存记忆", "请保存记忆", "把记忆保存", "存一下记忆"))
        remember_request = normalized in {"记住", "请记住", "帮我记住"} or normalized.startswith(("记住我", "请记住", "帮我记住"))
        return explicit_save or remember_request

    async def _save_memory_from_conversation(
        self,
        short_term_memory: ShortTermMemory,
        long_term_memory: LongTermMemory,
        session_id: str,
        user_profile: str,
        state: Dict[str, Any] | None = None,
    ) -> str:
        try:
            summaries = await asyncio.to_thread(long_term_memory.generate_summary, short_term_memory)
            if summaries:
                await asyncio.to_thread(long_term_memory.store_summaries, summaries)
                self.session_store.save_session(session_id, short_term_memory.to_records(), user_profile, state or {})
                return "记忆已保存。我会在后续对话中参考你告诉我的名字、目标和偏好。"
            self.session_store.save_session(session_id, short_term_memory.to_records(), user_profile, state or {})
            return "我已检查当前对话，暂时没有新的个人信息、目标或饮食偏好需要保存。"
        except Exception as exc:
            logger.exception("Natural language memory save failed")
            return f"保存记忆时出错: {str(exc)}"

    async def _after_response(
        self,
        short_term_memory: ShortTermMemory,
        long_term_memory: LongTermMemory,
        session_id: str,
        user_profile: str,
        state: Dict[str, Any] | None = None,
    ) -> str:
        self.session_store.save_session(session_id, short_term_memory.to_records(), user_profile, state or {})
        if short_term_memory.count() % 6 == 0:
            try:
                summaries = await asyncio.to_thread(long_term_memory.generate_summary, short_term_memory)
                if summaries:
                    await asyncio.to_thread(long_term_memory.store_summaries, summaries)
                    return "记忆已自动保存"
            except Exception:
                return ""
        return ""

    def _format_response(self, result: Dict[str, Any]) -> str:
        needs_human_input = result.get("needs_human_input", False)
        questions_for_human = result.get("questions_for_human", [])
        final_result = result.get("final_result")
        error = result.get("error")

        if needs_human_input and questions_for_human:
            questions = "\n".join([f"- {question}" for question in questions_for_human])
            return f"我需要更多信息来帮助您:\n{questions}"

        if final_result:
            if isinstance(final_result, dict):
                if "llm_analysis" in final_result:
                    return self._format_llm_analysis(final_result["llm_analysis"])
                if "rows" in final_result:
                    return self._format_database_results(final_result)
                if "task_results" in final_result:
                    synthesized = final_result.get("synthesized_response", "")
                    if synthesized:
                        return synthesized
                    return self._format_task_results(final_result)
                if "results" in final_result:
                    return self._format_rag_results(final_result)
            return str(final_result)

        if error:
            return f"错误: {error}"

        return "抱歉，我无法处理您的请求。"

    def _format_database_results(self, result: Dict[str, Any]) -> str:
        rows = result.get("rows", [])
        if not rows:
            return "没有找到相关结果。"
        formatted = ["📊 查询结果:\n"]
        for index, row in enumerate(rows[:5], 1):
            formatted.append(f"{index}. {row.get('name', 'N/A')}")
            formatted.append(f"   热量: {row.get('calories', 'N/A')} | 蛋白质: {row.get('protein', 'N/A')}g")
            formatted.append(f"   碳水: {row.get('carbs', 'N/A')}g | 脂肪: {row.get('fat', 'N/A')}g")
        return "\n".join(formatted)

    def _format_task_results(self, result: Dict[str, Any]) -> str:
        task_results = result.get("task_results", {})
        formatted: list[str] = []
        for task_id, task_result in task_results.items():
            if isinstance(task_result, dict):
                if task_result.get("success"):
                    rows = task_result.get("rows", [])
                    results = task_result.get("results", [])
                    if rows:
                        names = ", ".join([row.get("name", "?") for row in rows[:5]])
                        formatted.append(f"✅ 任务{task_id}: 查到 {names}")
                    elif results:
                        formatted.append(f"✅ 任务{task_id}: 检索到相关内容")
                    else:
                        formatted.append(f"✅ 任务{task_id}: 完成")
                else:
                    formatted.append(f"❌ 任务{task_id}: {task_result.get('error', '失败')}")
            else:
                payload = getattr(task_result, "data", None)
                if payload:
                    formatted.append(f"✅ 任务{task_id}: {str(payload)[:120]}")
        return "\n".join(formatted) if formatted else "没有任务结果。"

    def _format_rag_results(self, result: Dict[str, Any]) -> str:
        """Fallback formatting for raw RAG results (should rarely be called directly
        since RAG results are now synthesized through the LLM in the orchestrator).
        """
        results = result.get("results", [])
        if not results:
            return "没有找到相关文档。"

        # Only show the single most relevant result, with a minimum score threshold
        MIN_SCORE = 0.01
        top = results[0]
        if top.get("score", 0) < MIN_SCORE:
            return "没有找到与您问题匹配的相关信息。"

        text = top.get("text", "")
        name = top.get("metadata", {}).get("name", "")
        header = f"📄 **{name}**" if name else "📄 相关结果"
        return f"{header}\n{text[:500]}"

    def _format_llm_analysis(self, data: Dict[str, Any]) -> str:
        analysis = data.get("analysis", "")
        if data.get("food_name") == "对话" or (
            data.get("calories", 0) == 0
            and data.get("protein", 0) == 0
            and data.get("carbs", 0) == 0
        ):
            return analysis if analysis else "抱歉，我无法处理您的请求。"

        food_name = data.get("food_name", "未知食物")
        lines = [
            f"**{food_name}** 营养成分 (每100g)",
            "",
            f"- 热量: {data.get('calories', 0):.1f} kcal",
            f"- 蛋白质: {data.get('protein', 0):.1f} g",
            f"- 碳水: {data.get('carbs', 0):.1f} g",
            f"- 脂肪: {data.get('fat', 0):.1f} g",
            f"- 膳食纤维: {data.get('fiber', 0):.1f} g",
        ]
        if analysis:
            lines.extend(["", analysis])
        return "\n".join(lines)

    def clear_conversation(self, session_id: str | None) -> Tuple[List[dict], str, str, str, str, str, str]:
        session_id = session_id or self.session_store.create_session_id()
        self.session_store.clear_session(session_id)
        return [], "", "", session_id, session_id, trace_status_label(None), render_trace_debug_html(None)

    def save_memory(self, session_id: str | None) -> str:
        if not session_id:
            return "当前没有可保存的会话"
        session = self.session_store.load_session(session_id)
        if not session:
            return "当前没有可保存的会话"
        try:
            short_term_memory = ShortTermMemory.from_records(session.get("messages", []))
            long_term_memory = LongTermMemory(user_id=session_id)
            summaries = long_term_memory.generate_summary(short_term_memory)
            if summaries:
                long_term_memory.store_summaries(summaries)
            return "记忆已保存"
        except Exception as exc:
            return f"保存记忆时出错: {str(exc)}"

    def load_trace_panel(self, session_id: str | None) -> Tuple[str, str]:
        trace_id = get_latest_trace_id_for_session(session_id)
        return trace_status_label(trace_id), render_trace_debug_html(trace_id)


def create_gradio_app() -> gr.Blocks:
    app = NutritionAssistantApp()
    return build_gradio_demo(
        process_message=app.process_message,
        clear_conversation=app.clear_conversation,
        save_memory=app.save_memory,
        load_trace_panel=app.load_trace_panel,
    )


if __name__ == "__main__":
    demo = create_gradio_app()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        prevent_thread_lock=True,
        **get_ui_launch_kwargs(),
    )
