"""Synchronous and asynchronous orchestration backends."""

from __future__ import annotations

import asyncio
import re
import time
from typing import Any, AsyncIterator, Dict, Iterable, List, Optional

from src.agents.base import AgentResponse
from src.agents.nutrition_analyzer import NutritionAnalyzerAgent
from src.agents.planner import Planner
from src.agents.recipe_generator import RecipeGeneratorAgent
from src.agents.router import Router
from src.config import CONFIG
from src.llm import CircuitBreakerOpenError
from src.llm import LLMClient
from src.logging_config import get_logger
from src.metrics import record_tool_call
from src.prompts import PromptAssembler
from src.security.permissions import PermissionManager
from src.tasks import TaskGraph, TaskGraphStore, TaskRecord
from src.tools.memory.long_term import LongTermMemory
from src.tools.rag.loader import get_rag_retriever
from src.tools.registry import ToolPermission, ToolRegistry, ToolSpec
from src.tools.text2sql.analyzer import Text2SQLAnalyzer
from src.tools.text2sql.executor import Text2SQLExecutor
from src.tools.text2sql.generator import Text2SQLGenerator
from src.tracing import safe_update_observation, trace_span

logger = get_logger("nutrition.orchestrator")


class BaseOrchestrator:
    """Shared orchestration utilities."""

    FOLLOWUP_KEYWORDS = (
        "细化",
        "详细",
        "具体",
        "展开",
        "继续",
        "可以",
        "好的",
        "好",
        "行",
        "嗯",
        "进一步",
        "再具体",
        "安排一下",
    )
    SUBSTITUTION_FOLLOWUP_PATTERNS = (
        r"(不想吃|不吃|不喜欢|不想要|不要|避免).{0,20}(怎么办|怎么替|怎么换|替换|代替|换成|可以吗|行吗)?",
        r"(替换|代替|换成|替代).{0,20}(米饭|主食|碳水|食物|食材|早餐|午餐|晚餐|菜|肉|蛋|奶|饭|面)",
        r"(可以|能不能).{0,4}(不吃|不想吃).{0,20}",
    )
    COMPLEX_HISTORY_KEYWORDS = (
        "减脂计划",
        "增肌计划",
        "一周",
        "七天",
        "7天",
        "食谱",
        "菜谱",
        "菜单",
        "膳食安排",
        "饮食计划",
        "购物清单",
    )
    RESUME_KEYWORDS = ("继续", "恢复", "接着", "上次", "未完成", "任务进度", "继续执行")

    def __init__(self):
        self.router = Router()
        self.planner = Planner()
        self.nutrition_analyzer = NutritionAnalyzerAgent()
        self.recipe_generator = RecipeGeneratorAgent()
        self.text2sql_analyzer = Text2SQLAnalyzer()
        self.text2sql_generator = Text2SQLGenerator()
        self.text2sql_executor = Text2SQLExecutor()
        self.rag_retriever = get_rag_retriever()
        self.permission_manager = PermissionManager()
        self.tool_registry = self._build_tool_registry()
        self.task_graph_store = TaskGraphStore()
        self.synthesizer_llm = LLMClient(
            "synthesizer",
            model_name=CONFIG.llm.strong_model_name,
            temperature=0.4,
            max_tokens=CONFIG.orchestrator.synthesis_max_tokens,
        )

    def _build_tool_registry(self) -> ToolRegistry:
        registry = ToolRegistry()
        registry.register(
            ToolSpec(
                name="nutrition.meal.analyze",
                description="Analyze a food or meal and return nutrition estimates.",
                permission=ToolPermission.READ_ONLY,
                tags=("nutrition", "analysis"),
            ),
            lambda tool_input, context: self.nutrition_analyzer.invoke(tool_input, context),
            async_handler=lambda tool_input, context: self.nutrition_analyzer.ainvoke(tool_input, context),
            aliases=("nutrition_analyzer", "meal_analyzer"),
        )
        registry.register(
            ToolSpec(
                name="nutrition.recipe.generate",
                description="Generate recipes or meal suggestions from nutrition constraints.",
                permission=ToolPermission.READ_ONLY,
                tags=("nutrition", "recipe"),
            ),
            lambda tool_input, context: self.recipe_generator.invoke(tool_input, context),
            async_handler=lambda tool_input, context: self.recipe_generator.ainvoke(tool_input, context),
            aliases=("recipe_generator", "recipe"),
        )
        registry.register(
            ToolSpec(
                name="nutrition.text2sql.query",
                description="Query the structured nutrition database with validated SQL.",
                permission=ToolPermission.READ_ONLY,
                tags=("nutrition", "database"),
            ),
            self._execute_text2sql,
            async_handler=self._aexecute_text2sql,
            aliases=("text2sql", "database_query"),
        )
        registry.register(
            ToolSpec(
                name="nutrition.rag.search",
                description="Search nutrition documents and knowledge snippets.",
                permission=ToolPermission.READ_ONLY,
                tags=("nutrition", "rag"),
            ),
            lambda tool_input, context: self.rag_retriever.retrieve(tool_input),
            async_handler=lambda tool_input, context: self.rag_retriever.aretrieve(tool_input),
            aliases=("rag_engine", "rag"),
        )
        registry.register(
            ToolSpec(
                name="nutrition.guidance.answer",
                description="Answer general nutrition principles or practical guidance without database lookup.",
                permission=ToolPermission.READ_ONLY,
                tags=("nutrition", "guidance"),
            ),
            self._execute_guidance,
            async_handler=self._aexecute_guidance,
            aliases=("guidance", "nutrition_guidance"),
        )
        registry.register(
            ToolSpec(
                name="nutrition.memory.recall",
                description="Recall saved long-term user memory relevant to a query.",
                permission=ToolPermission.READ_ONLY,
                tags=("memory",),
            ),
            self._recall_memory,
            async_handler=self._arecall_memory,
            aliases=("memory_recall",),
        )
        return registry

    def _tool_name_for_task(self, task: Dict[str, Any]) -> str:
        return str(
            task.get("tool_name")
            or task.get("capability")
            or task.get("agent_name")
            or "nutrition_analyzer"
        )

    def _tool_result_status(self, result: Any) -> str:
        if isinstance(result, AgentResponse):
            return "success" if result.success else "error"
        if isinstance(result, dict) and result.get("error"):
            return "error"
        return "success"

    def _persist_task_graph(
        self,
        query: str,
        context: Dict[str, Any],
        tasks: List[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        session_id = context.get("session_id")
        if not session_id or not tasks:
            return None
        user_id = str(context.get("user_id") or session_id)
        graph = self.task_graph_store.create_graph(
            user_id=user_id,
            session_id=str(session_id),
            root_query=query,
            tasks=tasks,
            metadata=metadata or {},
        )
        self.task_graph_store.update_graph_status(graph.graph_id, "running")
        context["task_graph_id"] = graph.graph_id
        return graph.graph_id

    def _record_task_result(self, task_id: str, context: Dict[str, Any], result: Any) -> None:
        graph_id = context.get("task_graph_id")
        if not graph_id:
            return
        status = "completed" if self._tool_result_status(result) == "success" else "failed"
        payload: Optional[Dict[str, Any]] = None
        error: Optional[str] = None
        if isinstance(result, AgentResponse):
            payload = result.data
            error = result.error
        elif isinstance(result, dict):
            payload = result
            error = result.get("error")
        else:
            payload = {"value": str(result)}
        self.task_graph_store.update_task(str(graph_id), task_id, status=status, result=payload, error=error)

    def _is_resume_request(self, query: str) -> bool:
        normalized = query.strip()
        return bool(normalized) and any(keyword in normalized for keyword in self.RESUME_KEYWORDS)

    def _load_active_task_graph(self, context: Dict[str, Any]) -> Optional[TaskGraph]:
        session_id = context.get("session_id")
        if not session_id:
            return None
        user_id = str(context.get("user_id") or session_id)
        return self.task_graph_store.load_active_graph(session_id=str(session_id), user_id=user_id)

    def _task_payload_from_record(self, task: TaskRecord) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "id": task.task_id,
            "name": task.name,
            "description": task.description,
            "dependencies": task.dependencies,
        }
        if task.tool_name:
            payload["tool_name"] = task.tool_name
        if task.agent_name:
            payload["agent_name"] = task.agent_name
        return payload

    def _completed_results_from_graph(self, graph: TaskGraph) -> Dict[str, Any]:
        return {
            task.task_id: task.result or {}
            for task in graph.tasks
            if task.status == "completed"
        }

    def _pending_tasks_from_graph(self, graph: TaskGraph) -> List[Dict[str, Any]]:
        return [
            self._task_payload_from_record(task)
            for task in graph.tasks
            if task.status != "completed"
        ]

    def _graph_status_for_results(self, results: Dict[str, Any]) -> str:
        if any(self._tool_result_status(result) == "error" for result in results.values()):
            return "blocked"
        return "completed"

    def _execute_task_sequence(
        self,
        tasks: List[Dict[str, Any]],
        context: Dict[str, Any],
        initial_results: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        pending = {task["id"]: task for task in tasks}
        completed: Dict[str, Any] = dict(initial_results or {})

        while pending:
            ready = [
                task for task in pending.values()
                if all(dependency in completed for dependency in task.get("dependencies", []))
            ]
            if not ready:
                for task_id in list(pending.keys()):
                    completed[task_id] = {"error": "Task dependency deadlock detected"}
                    self._record_task_result(task_id, context, completed[task_id])
                    pending.pop(task_id, None)
                break

            for task in ready:
                task_id = task["id"]
                try:
                    completed[task_id] = self._execute_tool_task(task, context)
                except Exception as exc:
                    completed[task_id] = {"error": str(exc)}
                self._record_task_result(task_id, context, completed[task_id])
                pending.pop(task_id, None)

        return completed

    def _resume_task_graph(self, query: str, context: Dict[str, Any], graph: TaskGraph) -> Dict[str, Any]:
        context["task_graph_id"] = graph.graph_id
        context["session_id"] = graph.session_id
        context["user_id"] = graph.user_id
        self.task_graph_store.update_graph_status(graph.graph_id, "running")

        initial_results = self._completed_results_from_graph(graph)
        pending_tasks = self._pending_tasks_from_graph(graph)
        results = self._execute_task_sequence(pending_tasks, context, initial_results)
        self.task_graph_store.update_graph_status(graph.graph_id, self._graph_status_for_results(results))

        synthesized = self._synthesize_response(graph.root_query or query, results)
        return {
            "final_result": {
                "task_results": results,
                "synthesized_response": synthesized,
                "resumed_task_graph_id": graph.graph_id,
            },
            "context": context,
            "intent_type": "complex",
        }

    async def _aresume_task_graph(
        self,
        query: str,
        context: Dict[str, Any],
        graph: TaskGraph,
    ) -> AsyncIterator[Dict[str, Any]]:
        context["task_graph_id"] = graph.graph_id
        context["session_id"] = graph.session_id
        context["user_id"] = graph.user_id
        self.task_graph_store.update_graph_status(graph.graph_id, "running")

        yield {"type": "status", "message": "发现未完成任务，正在继续执行..."}
        initial_results = self._completed_results_from_graph(graph)
        pending_tasks = self._pending_tasks_from_graph(graph)
        results = await self._execute_task_batches(pending_tasks, context, initial_results)
        self.task_graph_store.update_graph_status(graph.graph_id, self._graph_status_for_results(results))

        yield {"type": "status", "message": "正在整合结果..."}
        chunks: List[str] = []
        async for chunk in self._astream_synthesis(graph.root_query or query, results):
            chunks.append(chunk)
            yield {"type": "token", "content": chunk}
        synthesized = "".join(chunks)
        final = {
            "final_result": {
                "task_results": results,
                "synthesized_response": synthesized,
                "resumed_task_graph_id": graph.graph_id,
            },
            "context": context,
            "intent_type": "complex",
        }
        yield {"type": "final_result", "result": final, "content": synthesized}

    def _execute_tool_task(self, task: Dict[str, Any], context: Dict[str, Any]) -> Any:
        requested_tool = self._tool_name_for_task(task)
        task_id = task.get("id", "")
        try:
            tool = self.tool_registry.get(requested_tool)
        except KeyError:
            record_tool_call(requested_tool, "unknown")
            return {"error": f"Unknown tool: {requested_tool}"}

        description = task.get("description", "")
        decision = self.permission_manager.evaluate(tool.spec, description, context)
        if not decision.allowed:
            record_tool_call(tool.spec.name, "blocked")
            result = {"error": decision.reason}
            if decision.needs_human_input:
                result["needs_human_input"] = True
                result["questions_for_human"] = decision.questions_for_human
            return result

        with trace_span(
            name=f"orchestration.tool.{tool.spec.name}",
            input_data=task,
            metadata={
                "tool_name": tool.spec.name,
                "requested_tool": requested_tool,
                "task_id": task_id,
                "permission": tool.spec.permission.value,
            },
        ) as tool_span:
            started_at = time.perf_counter()
            try:
                result = tool.invoke(description, context)
                status = self._tool_result_status(result)
                record_tool_call(tool.spec.name, status, time.perf_counter() - started_at)
                safe_update_observation(tool_span, output={"tool_name": tool.spec.name, "status": status})
                return result
            except Exception:
                record_tool_call(tool.spec.name, "error", time.perf_counter() - started_at)
                raise

    async def _aexecute_tool_task(self, task: Dict[str, Any], context: Dict[str, Any]) -> Any:
        requested_tool = self._tool_name_for_task(task)
        task_id = task.get("id", "")
        try:
            tool = self.tool_registry.get(requested_tool)
        except KeyError:
            record_tool_call(requested_tool, "unknown")
            return {"error": f"Unknown tool: {requested_tool}"}

        description = task.get("description", "")
        decision = self.permission_manager.evaluate(tool.spec, description, context)
        if not decision.allowed:
            record_tool_call(tool.spec.name, "blocked")
            result = {"error": decision.reason}
            if decision.needs_human_input:
                result["needs_human_input"] = True
                result["questions_for_human"] = decision.questions_for_human
            return result

        with trace_span(
            name=f"orchestration.tool.{tool.spec.name}",
            input_data=task,
            metadata={
                "tool_name": tool.spec.name,
                "requested_tool": requested_tool,
                "task_id": task_id,
                "permission": tool.spec.permission.value,
            },
        ) as tool_span:
            started_at = time.perf_counter()
            try:
                result = await tool.ainvoke(description, context)
                status = self._tool_result_status(result)
                record_tool_call(tool.spec.name, status, time.perf_counter() - started_at)
                safe_update_observation(tool_span, output={"tool_name": tool.spec.name, "status": status})
                return result
            except Exception:
                record_tool_call(tool.spec.name, "error", time.perf_counter() - started_at)
                raise

    def _execute_text2sql(self, description: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        analysis = self.text2sql_analyzer.analyze(description)
        sql = self.text2sql_generator.generate(analysis, context)
        return self.text2sql_executor.execute(sql, self_reflect=True, max_retries=3)

    async def _aexecute_text2sql(self, description: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        analysis = await self.text2sql_analyzer.aanalyze(description)
        sql = await self.text2sql_generator.agenerate(analysis, context)
        return await self.text2sql_executor.aexecute(sql, self_reflect=True, max_retries=3)

    def _execute_guidance(self, description: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        response = self.synthesizer_llm.invoke(
            self._build_guidance_prompt(description, context or {}),
            method_name="_guidance_response",
            metadata={"query": description},
        )
        content = response.content.strip()
        return {
            "success": True,
            "answer": content,
            "llm_analysis": self._dialogue_analysis_payload(content),
        }

    async def _aexecute_guidance(self, description: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        response = await self.synthesizer_llm.ainvoke(
            self._build_guidance_prompt(description, context or {}),
            method_name="_guidance_response",
            metadata={"query": description},
        )
        content = response.content.strip()
        return {
            "success": True,
            "answer": content,
            "llm_analysis": self._dialogue_analysis_payload(content),
        }

    def _recall_memory(self, query: str, context: Dict[str, Any]) -> Dict[str, Any]:
        user_id = str(context.get("user_id") or "default")
        memories = LongTermMemory(user_id=user_id).recall(query)
        return {"success": True, "query": query, "results": memories}

    async def _arecall_memory(self, query: str, context: Dict[str, Any]) -> Dict[str, Any]:
        return await asyncio.to_thread(self._recall_memory, query, context)

    def _answer_context_question(self, query: str, context: Dict[str, Any]) -> Optional[str]:
        history = str(context.get("conversation_history", ""))
        profile = str(context.get("user_profile", ""))
        normalized = query.strip()
        history_without_current = self._history_without_current_query(history, normalized)
        source_text = f"{profile}\n{history_without_current}"
        answers: List[str] = []

        introduced_name = self._extract_user_name(normalized)
        if introduced_name and not any(keyword in normalized for keyword in ("什么", "啥", "谁")):
            return f"{introduced_name}你好，很高兴认识你。"

        if any(keyword in normalized for keyword in ("刚刚问了什么", "刚才问了什么", "刚刚说了什么", "刚才说了什么")):
            previous = self._previous_user_query(history, normalized)
            if previous:
                answers.append(f"你刚才说的是：{previous}")
            else:
                answers.append("我们刚开始聊，我这里还没有更早的一句用户消息。")

        if any(keyword in normalized for keyword in ("我叫什么", "我的名字", "我叫啥")):
            name = self._extract_user_name(source_text)
            if name:
                answers.append(f"你之前告诉我你叫{name}")
            else:
                answers.append("你还没有告诉我名字。")

        if any(keyword in normalized for keyword in ("我的目标是什么", "我目标是什么", "目标是什么")):
            goal = self._extract_user_goal(source_text)
            if goal:
                answers.append(f"你的当前目标是{goal}")
            else:
                answers.append("我还没有在当前会话里记录到你的明确目标。")

        if not answers:
            return None
        return "；".join(answers) + "。"

    def _extract_user_name(self, text: str) -> Optional[str]:
        for pattern in (
            r"用户名字是\s*([A-Za-z0-9_\-\u4e00-\u9fa5]{1,20})",
            r"(?:我的名字叫|我名字叫|名字叫|我叫)\s*([A-Za-z0-9_\-\u4e00-\u9fa5]{1,20})",
        ):
            for match in re.finditer(pattern, text):
                candidate = match.group(1).strip()
                if self._is_valid_user_name(candidate):
                    return candidate
        return None

    def _is_valid_user_name(self, candidate: str) -> bool:
        if not candidate:
            return False
        if candidate in {"什么", "什么名字", "啥", "谁", "哪位"}:
            return False
        return not any(marker in candidate for marker in ("?", "？", "吗", "呢"))

    def _history_without_current_query(self, history: str, current_query: str) -> str:
        lines: List[str] = []
        removed_current = False
        for line in reversed(history.splitlines()):
            if not removed_current and line.startswith("用户:") and line.split("用户:", 1)[1].strip() == current_query:
                removed_current = True
                continue
            lines.append(line)
        return "\n".join(reversed(lines))

    def _extract_user_goal(self, text: str) -> Optional[str]:
        known_goal = re.search(r"(减脂|减肥|减重|增肌|控糖|低碳|维持体重|高蛋白)", text)
        if known_goal:
            return known_goal.group(1)
        match = re.search(r"(?:我的目标是|目标是|当前目标是)\s*([^，。！？!\?\n]{1,30})", text)
        if match:
            return match.group(1).strip()
        return None

    def _build_guidance_prompt(self, query: str, context: Dict[str, Any]) -> str:
        history = str(context.get("conversation_history", ""))
        profile = str(context.get("user_profile", ""))
        return f"""你是专业、稳妥、友好的营养助手。请回答用户的通用营养建议问题，不要假装查询数据库，也不要说没有找到匹配信息。

用户问题: {query}

用户画像:
{profile or "无"}

最近对话:
{history or "无"}

回答要求:
- 用中文直接回答，给出3到6条可执行原则
- 如果是减脂/减重，优先覆盖热量缺口、蛋白质、蔬菜和膳食纤维、主食质量、饮品零食、睡眠运动
- 不要编造具体数据库结果
- 不要给医疗诊断；如涉及疾病、孕期、进食障碍等高风险情况，建议咨询专业人士
"""

    def _guidance_result(self, content: str, context: Dict[str, Any], intent_type: str = "guidance") -> Dict[str, Any]:
        return {
            "final_result": {
                "llm_analysis": self._dialogue_analysis_payload(content)
            },
            "context": context,
            "intent_type": intent_type,
        }

    def _dialogue_analysis_payload(self, content: str) -> Dict[str, Any]:
        return {
            "food_name": "对话",
            "calories": 0,
            "protein": 0,
            "carbs": 0,
            "fat": 0,
            "fiber": 0,
            "analysis": content,
        }

    def _select_agent_loop_tools(self, query: str, intent_type: str, context: Dict[str, Any]) -> List[str]:
        if intent_type == "guidance" or self.router._is_general_guidance_request(query):
            return ["nutrition.guidance.answer"]

        tools: List[str] = []
        try:
            analysis = self.text2sql_analyzer.analyze(query)
            if self._should_try_text2sql(analysis):
                tools.append("nutrition.text2sql.query")
        except Exception:
            pass

        tools.extend(["nutrition.rag.search", "nutrition.meal.analyze", "nutrition.guidance.answer"])
        return list(dict.fromkeys(tools))

    async def _aselect_agent_loop_tools(self, query: str, intent_type: str, context: Dict[str, Any]) -> List[str]:
        if intent_type == "guidance" or self.router._is_general_guidance_request(query):
            return ["nutrition.guidance.answer"]

        tools: List[str] = []
        try:
            analysis = await self.text2sql_analyzer.aanalyze(query)
            if self._should_try_text2sql(analysis):
                tools.append("nutrition.text2sql.query")
        except Exception:
            pass

        tools.extend(["nutrition.rag.search", "nutrition.meal.analyze", "nutrition.guidance.answer"])
        return list(dict.fromkeys(tools))

    def _evaluate_tool_result(self, query: str, tool_name: str, result: Any) -> Dict[str, Any]:
        if isinstance(result, AgentResponse):
            data = result.data or {}
            analysis = str(data.get("analysis", ""))
            recognized_food = data.get("food_name") and data.get("food_name") != "对话"
            can_answer = bool(result.success and (recognized_food or self._text_matches_query(query, analysis)))
            return {
                "tool_name": tool_name,
                "relevant": can_answer,
                "can_answer": can_answer,
                "confidence": 0.82 if can_answer else 0.2,
                "reasoning": "LLM nutrition analysis recognized the query" if can_answer else "LLM analysis did not produce a relevant answer",
            }

        if not isinstance(result, dict):
            return {
                "tool_name": tool_name,
                "relevant": False,
                "can_answer": False,
                "confidence": 0.0,
                "reasoning": "Unsupported tool result type",
            }

        if result.get("error") or result.get("success") is False:
            return {
                "tool_name": tool_name,
                "relevant": False,
                "can_answer": False,
                "confidence": 0.0,
                "reasoning": str(result.get("error") or "Tool call failed"),
            }

        if tool_name == "nutrition.text2sql.query":
            rows = result.get("rows") or []
            can_answer = bool(rows)
            return {
                "tool_name": tool_name,
                "relevant": can_answer,
                "can_answer": can_answer,
                "confidence": 0.9 if can_answer else 0.15,
                "reasoning": "SQL returned rows" if can_answer else "SQL returned no rows",
            }

        if tool_name == "nutrition.rag.search":
            results = result.get("results") or []
            if not results:
                return {
                    "tool_name": tool_name,
                    "relevant": False,
                    "can_answer": False,
                    "confidence": 0.1,
                    "reasoning": "RAG returned no documents",
                }
            top = results[0] if isinstance(results[0], dict) else {}
            text = f"{top.get('metadata', {}).get('name', '')}\n{top.get('text', '')}"
            score = float(top.get("score", 0) or 0)
            matches_query = self._text_matches_query(query, text)
            can_answer = score >= 0.01 and matches_query
            return {
                "tool_name": tool_name,
                "relevant": can_answer,
                "can_answer": can_answer,
                "confidence": min(0.95, max(0.2, score)) if can_answer else min(0.4, score),
                "reasoning": "RAG top result overlaps with query" if can_answer else "RAG top result is not relevant enough",
                "top_score": score,
            }

        if tool_name == "nutrition.guidance.answer":
            answer = str(result.get("answer") or result.get("llm_analysis", {}).get("analysis") or "")
            can_answer = bool(answer.strip())
            return {
                "tool_name": tool_name,
                "relevant": can_answer,
                "can_answer": can_answer,
                "confidence": 0.78 if can_answer else 0.1,
                "reasoning": "Guidance tool produced an answer" if can_answer else "Guidance tool produced no answer",
            }

        return {
            "tool_name": tool_name,
            "relevant": True,
            "can_answer": True,
            "confidence": 0.5,
            "reasoning": "No specialized evaluator; accepting successful result",
        }

    def _text_matches_query(self, query: str, text: str) -> bool:
        normalized_query = query.lower()
        normalized_text = text.lower()
        if not normalized_text.strip():
            return False
        for keyword in self._query_relevance_terms(normalized_query):
            if keyword and keyword in normalized_text:
                return True
        return False

    def _query_relevance_terms(self, query: str) -> List[str]:
        nutrition_terms = [
            "鸡胸肉", "米饭", "藜麦", "白菜", "牛奶", "鸡蛋", "西兰花", "燕麦", "红薯",
            "减脂", "减肥", "减重", "增肌", "控糖", "热量", "卡路里", "蛋白质", "碳水",
            "脂肪", "膳食纤维", "营养", "饮食", "主食",
        ]
        terms = [term for term in nutrition_terms if term.lower() in query]
        chinese_chunks = re.findall(r"[\u4e00-\u9fa5]{2,}", query)
        stopwords = {"什么", "多少", "怎么", "如何", "应该", "可以", "给我", "几条", "通用", "基本原则", "是什么"}
        terms.extend(chunk for chunk in chinese_chunks if chunk not in stopwords and len(chunk) <= 8)
        return list(dict.fromkeys(terms))

    def _agent_loop_task(self, tool_name: str, query: str) -> Dict[str, Any]:
        return {
            "id": f"agent_loop_{tool_name.rsplit('.', 1)[-1].replace('-', '_')}",
            "name": self._agent_loop_tool_label(tool_name),
            "description": query,
            "tool_name": tool_name,
        }

    def _agent_loop_tool_label(self, tool_name: str) -> str:
        labels = {
            "nutrition.text2sql.query": "查询营养数据库",
            "nutrition.rag.search": "检索营养知识",
            "nutrition.meal.analyze": "分析营养问题",
            "nutrition.guidance.answer": "整理通用营养建议",
        }
        return labels.get(tool_name, tool_name)

    def _agent_loop_status_message(self, tool_name: str) -> str:
        messages = {
            "nutrition.text2sql.query": "正在查询数据库...",
            "nutrition.rag.search": "正在检索文档...",
            "nutrition.meal.analyze": "正在分析营养问题...",
            "nutrition.guidance.answer": "正在整理营养建议...",
        }
        return messages.get(tool_name, "正在调用工具...")

    def _finalize_agent_loop_result(
        self,
        query: str,
        context: Dict[str, Any],
        intent_type: str,
        tool_name: str,
        result: Any,
        steps: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if tool_name == "nutrition.guidance.answer" and isinstance(result, dict):
            final = self._guidance_result(str(result.get("answer", "")), context, intent_type=intent_type)
        elif isinstance(result, AgentResponse):
            final = {"final_result": {"llm_analysis": result.data}, "context": context, "intent_type": intent_type}
        else:
            final = {"final_result": result, "context": context, "intent_type": intent_type}
        self._attach_agent_loop_trace(final, steps)
        return final

    def _attach_agent_loop_trace(self, final: Dict[str, Any], steps: List[Dict[str, Any]]) -> None:
        final["agent_loop"] = steps
        final_result = final.get("final_result")
        if isinstance(final_result, dict):
            final_result["agent_loop"] = steps

    def _summarize_tool_result_for_trace(self, result: Any) -> Dict[str, Any]:
        if isinstance(result, AgentResponse):
            return {
                "success": result.success,
                "has_data": bool(result.data),
                "error": result.error,
            }
        if isinstance(result, dict):
            summary: Dict[str, Any] = {"success": bool(result.get("success", True))}
            if "rows" in result:
                rows = result.get("rows") or []
                summary["row_count"] = len(rows) if isinstance(rows, list) else 0
            if "results" in result:
                results = result.get("results") or []
                summary["result_count"] = len(results) if isinstance(results, list) else 0
                if results and isinstance(results[0], dict):
                    summary["top_score"] = results[0].get("score", 0)
            if "answer" in result:
                summary["answer_length"] = len(str(result.get("answer") or ""))
            if result.get("error"):
                summary["error"] = result.get("error")
            return summary
        return {"success": True, "type": type(result).__name__}

    def _agent_loop_step(self, tool_name: str, result: Any, evaluation: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "tool_name": tool_name,
            "result": self._summarize_tool_result_for_trace(result),
            "evaluation": evaluation,
            "accepted": bool(evaluation.get("can_answer")),
        }

    def _run_agent_loop_query(self, query: str, context: Dict[str, Any], intent_type: str) -> Dict[str, Any]:
        steps: List[Dict[str, Any]] = []
        for tool_name in self._select_agent_loop_tools(query, intent_type, context):
            result = self._execute_tool_task(self._agent_loop_task(tool_name, query), context)
            evaluation = self._evaluate_tool_result(query, tool_name, result)
            steps.append(self._agent_loop_step(tool_name, result, evaluation))
            if evaluation.get("can_answer"):
                return self._finalize_agent_loop_result(query, context, intent_type, tool_name, result, steps)

        final = self._guidance_result("抱歉，我暂时没有拿到足够可靠的信息来回答这个问题。你可以补充一个具体食物、目标或限制，我再继续帮你。", context, intent_type)
        self._attach_agent_loop_trace(final, steps)
        return final

    async def _arun_agent_loop_query(
        self,
        query: str,
        context: Dict[str, Any],
        intent_type: str,
    ) -> AsyncIterator[Dict[str, Any]]:
        steps: List[Dict[str, Any]] = []
        for tool_name in await self._aselect_agent_loop_tools(query, intent_type, context):
            yield {"type": "status", "message": self._agent_loop_status_message(tool_name)}
            result = await self._aexecute_tool_task(self._agent_loop_task(tool_name, query), context)
            evaluation = self._evaluate_tool_result(query, tool_name, result)
            steps.append(self._agent_loop_step(tool_name, result, evaluation))
            if evaluation.get("can_answer"):
                final = self._finalize_agent_loop_result(query, context, intent_type, tool_name, result, steps)
                content = ""
                if tool_name == "nutrition.guidance.answer" and isinstance(result, dict):
                    content = str(result.get("answer") or "")
                    if content:
                        yield {"type": "token", "content": content}
                yield {"type": "final_result", "result": final, "content": content}
                return

        fallback = "抱歉，我暂时没有拿到足够可靠的信息来回答这个问题。你可以补充一个具体食物、目标或限制，我再继续帮你。"
        final = self._guidance_result(fallback, context, intent_type)
        self._attach_agent_loop_trace(final, steps)
        yield {"type": "token", "content": fallback}
        yield {"type": "final_result", "result": final, "content": fallback}

    def _resolve_followup_query(self, query: str, context: Dict[str, Any]) -> str:
        """Expand terse follow-ups with the most recent relevant user request."""
        normalized = query.strip()
        is_substitution_followup = self._is_food_substitution_followup(normalized)
        if not self._is_followup_request(normalized):
            return query

        history = str(context.get("conversation_history", ""))
        previous_user_query = self._previous_user_query(history, normalized)
        if not previous_user_query:
            return query

        recent_context = f"{previous_user_query}\n{history}"
        if not any(keyword in recent_context for keyword in self.COMPLEX_HISTORY_KEYWORDS):
            return query

        if is_substitution_followup:
            return (
                f"{previous_user_query}。用户追问：“{normalized}”。"
                "请基于上一轮饮食计划给出食材替换建议，保持原目标和限制；"
                "不要当作新的单一食物营养查询。"
            )
        return f"{previous_user_query}。用户追问：“{normalized}”。请基于上一轮结果继续细化，不要当作新的单一食物查询。"

    def _is_followup_request(self, query: str) -> bool:
        if not query:
            return False
        if self._is_food_substitution_followup(query):
            return True
        if len(query) <= 12 and any(keyword in query for keyword in self.FOLLOWUP_KEYWORDS):
            return True
        return bool(re.search(r"(再|继续).{0,6}(细化|详细|具体|展开|安排)", query))

    def _is_food_substitution_followup(self, query: str) -> bool:
        if not query:
            return False
        return any(re.search(pattern, query, re.IGNORECASE) for pattern in self.SUBSTITUTION_FOLLOWUP_PATTERNS)

    def _previous_user_query(self, history: str, current_query: str) -> str:
        user_messages = [
            line.split("用户:", 1)[1].strip()
            for line in history.splitlines()
            if line.startswith("用户:")
        ]
        for message in reversed(user_messages):
            if message and message != current_query:
                return message
        return ""

    def _degraded_payload(self) -> Dict[str, Any]:
        return {
            "llm_analysis": {
                "food_name": "对话",
                "calories": 0,
                "protein": 0,
                "carbs": 0,
                "fat": 0,
                "fiber": 0,
                "analysis": CONFIG.orchestrator.degrade_message,
            }
        }

    def _degraded_result(self, context: Dict[str, Any], intent_type: str) -> Dict[str, Any]:
        return {
            "final_result": self._degraded_payload(),
            "context": context,
            "intent_type": intent_type,
        }

    def _should_try_text2sql(self, analysis: Any) -> bool:
        return bool(
            getattr(analysis, "entities", None)
            or getattr(analysis, "filters", None)
            or getattr(analysis, "aggregations", None)
            or getattr(analysis, "order_by", None)
        )

    def _result_summary_lines(self, task_results: Dict[str, Any]) -> List[str]:
        summaries: List[str] = []
        for task_id, result in task_results.items():
            if isinstance(result, AgentResponse):
                if not result.success:
                    summaries.append(f"任务{task_id}失败: {result.error}")
                elif result.data:
                    data = result.data
                    if "food_name" in data:
                        summaries.append(
                            f"{data['food_name']}: {data.get('calories', 0)}kcal, "
                            f"蛋白质{data.get('protein', 0)}g, 碳水{data.get('carbs', 0)}g, 脂肪{data.get('fat', 0)}g"
                        )
                    elif "name" in data and "ingredients" in data:
                        ingredients = [item.get("name", "?") for item in data.get("ingredients", [])[:8]]
                        summaries.append(
                            f"食谱: {data['name']} ({data.get('meal_type', '')}), 食材: {', '.join(ingredients)}"
                        )
                    elif "analysis" in data:
                        summaries.append(str(data["analysis"])[:300])
                    else:
                        summaries.append(str(data)[:200])
            elif isinstance(result, dict):
                if result.get("error"):
                    summaries.append(f"任务{task_id}失败: {result['error']}")
                elif result.get("rows"):
                    names = [row.get("name", "?") for row in result.get("rows", [])[:5]]
                    cals = [str(row.get("calories", "?")) for row in result.get("rows", [])[:5]]
                    summaries.append(f"数据库查到: {', '.join(names)}, 热量分别为: {', '.join(cals)}kcal")
                elif result.get("results"):
                    texts = [item.get("text", "")[:150] for item in result.get("results", [])[:3]]
                    summaries.append(f"检索到: {' | '.join(texts)}")
        return summaries

    def _build_synthesis_prompt(self, query: str, task_results: Dict[str, Any]) -> str:
        combined = "\n".join(self._result_summary_lines(task_results)) or "无具体结果"
        substitution_guidance = ""
        if self._is_food_substitution_followup(query):
            substitution_guidance = (
                "\n- 用户是在补充食物偏好或限制，优先回答如何替换、怎么搭配和注意什么"
                "\n- 不要把这类问题回答成某个单一食物的营养成分查询"
                "\n- 如果需要提到被排除的食物，只说明它可以被替换；不要建议用户继续吃它"
            )
        return PromptAssembler.for_synthesis(
            query=query,
            collected_info=combined,
            substitution_guidance=substitution_guidance,
        ).build()

    def _synthesize_response(self, query: str, task_results: Dict[str, Any]) -> str:
        try:
            response = self.synthesizer_llm.invoke(
                self._build_synthesis_prompt(query, task_results),
                method_name="_synthesize_response",
                metadata={"query": query, "task_count": len(task_results)},
            )
            return response.content.strip()
        except CircuitBreakerOpenError:
            raise
        except Exception:
            return "抱歉，我无法综合这些信息。请尝试重新提问。"

    async def _asynthesize_response(self, query: str, task_results: Dict[str, Any]) -> str:
        try:
            response = await self.synthesizer_llm.ainvoke(
                self._build_synthesis_prompt(query, task_results),
                method_name="_synthesize_response",
                metadata={"query": query, "task_count": len(task_results)},
            )
            return response.content.strip()
        except CircuitBreakerOpenError:
            raise
        except Exception:
            return "抱歉，我无法综合这些信息。请尝试重新提问。"

    async def _astream_synthesis(self, query: str, task_results: Dict[str, Any]) -> AsyncIterator[str]:
        async for chunk in self.synthesizer_llm.astream(
            self._build_synthesis_prompt(query, task_results),
            method_name="_synthesize_response",
            metadata={"query": query, "task_count": len(task_results)},
        ):
            yield chunk


class SimpleOrchestrator(BaseOrchestrator):
    """Simple sync-based orchestrator."""

    def run(self, query: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        context = context or {}
        effective_query = self._resolve_followup_query(query, context)
        with trace_span(
            name="orchestrator.run",
            as_type="agent",
            input_data={"query": query, "effective_query": effective_query},
            metadata={"query": query},
        ) as top_span:
            try:
                active_graph = self._load_active_task_graph(context) if self._is_resume_request(query) else None
                if active_graph is not None:
                    result = self._resume_task_graph(query, context, active_graph)
                    safe_update_observation(
                        top_span,
                        output={"intent_type": "complex", "resumed_task_graph_id": active_graph.graph_id},
                    )
                    return result

                with trace_span(
                    name="orchestration.routing",
                    input_data={"query": effective_query},
                    metadata={"query": query, "effective_query": effective_query},
                ) as routing_span:
                    response = self.router.invoke(effective_query, context)
                    intent_type = response.data.get("intent_type", "complex") if response.success else "complex"
                    safe_update_observation(routing_span, output={"intent_type": intent_type})

                if response.needs_human_input:
                    result = {
                        "needs_human_input": True,
                        "questions_for_human": response.questions_for_human,
                        "context": context,
                        "intent_type": intent_type,
                    }
                    safe_update_observation(top_span, output=result)
                    return result

                if intent_type == "chitchat":
                    result = self._handle_chitchat(query, context)
                elif intent_type == "guidance":
                    result = self._handle_guidance_query(query, context)
                elif intent_type == "simple":
                    result = self._handle_simple_query(effective_query, context)
                else:
                    result = self._handle_complex_query(effective_query, context, display_query=query)

                result["intent_type"] = intent_type
                safe_update_observation(top_span, output={"intent_type": intent_type, "has_error": bool(result.get("error"))})
                return result
            except CircuitBreakerOpenError:
                degraded = self._degraded_result(context, "unknown")
                safe_update_observation(top_span, output=degraded)
                return degraded
            except Exception as exc:
                safe_update_observation(top_span, level="ERROR", status_message=str(exc))
                return {"error": str(exc), "context": context, "intent_type": "unknown"}

    async def astream(self, query: str, context: Optional[Dict[str, Any]] = None) -> AsyncIterator[Dict[str, Any]]:
        result = await asyncio.to_thread(self.run, query, context)
        yield {"type": "final_result", "result": result}

    def _handle_chitchat(self, query: str, context: Dict[str, Any]) -> Dict[str, Any]:
        with trace_span(
            name="orchestration.handle_chitchat",
            input_data={"query": query},
            metadata={"intent_type": "chitchat"},
        ) as span:
            try:
                context_answer = self._answer_context_question(query, context)
                if context_answer:
                    result = self._guidance_result(context_answer, context, intent_type="chitchat")
                    safe_update_observation(span, output={"contextual_answer": True})
                    return result
                llm_response = self.nutrition_analyzer.invoke(query, context, force_conversational=True)
                if llm_response.success:
                    result = {"final_result": {"llm_analysis": llm_response.data}, "context": context}
                    safe_update_observation(span, output=result)
                    return result
                return {"error": llm_response.error or "LLM response failed", "context": context}
            except CircuitBreakerOpenError:
                degraded = self._degraded_result(context, "chitchat")
                safe_update_observation(span, output=degraded)
                return degraded

    def _handle_simple_query(self, query: str, context: Dict[str, Any]) -> Dict[str, Any]:
        with trace_span(
            name="orchestration.agent_loop.simple",
            input_data={"query": query},
            metadata={"intent_type": "simple"},
        ) as span:
            try:
                result = self._run_agent_loop_query(query, context, "simple")
                safe_update_observation(span, output={"agent_loop_steps": len(result.get("agent_loop", []))})
                return result
            except CircuitBreakerOpenError:
                degraded = self._degraded_result(context, "simple")
                safe_update_observation(span, output=degraded)
                return degraded
            except Exception as exc:
                safe_update_observation(span, level="ERROR", status_message=str(exc))
                return {"error": str(exc), "context": context}

    def _handle_guidance_query(self, query: str, context: Dict[str, Any]) -> Dict[str, Any]:
        with trace_span(
            name="orchestration.agent_loop.guidance",
            input_data={"query": query},
            metadata={"intent_type": "guidance"},
        ) as span:
            try:
                result = self._run_agent_loop_query(query, context, "guidance")
                safe_update_observation(span, output={"agent_loop_steps": len(result.get("agent_loop", []))})
                return result
            except CircuitBreakerOpenError:
                degraded = self._degraded_result(context, "guidance")
                safe_update_observation(span, output=degraded)
                return degraded

    def _handle_complex_query(
        self,
        query: str,
        context: Dict[str, Any],
        display_query: Optional[str] = None,
    ) -> Dict[str, Any]:
        with trace_span(
            name="orchestration.handle_complex_query",
            input_data={"query": query},
            metadata={"intent_type": "complex"},
        ) as span:
            try:
                with trace_span(
                    name="orchestration.planning",
                    input_data={"query": query},
                    metadata={"query": query},
                ) as planning_span:
                    plan_response = self.planner.invoke(query, context)
                    safe_update_observation(planning_span, output=plan_response.data or {})

                if plan_response.needs_human_input:
                    return {
                        "needs_human_input": True,
                        "questions_for_human": plan_response.questions_for_human,
                        "context": context,
                    }

                tasks = plan_response.data.get("tasks", [])
                graph_id = self._persist_task_graph(query, context, tasks, plan_response.data)
                results = self._execute_task_sequence(tasks, context)
                if graph_id:
                    self.task_graph_store.update_graph_status(graph_id, self._graph_status_for_results(results))

                synthesized = self._synthesize_response(display_query or query, results)
                result = {
                    "final_result": {"task_results": results, "synthesized_response": synthesized},
                    "context": context,
                }
                safe_update_observation(span, output={"task_count": len(tasks), "synthesized": True})
                return result
            except CircuitBreakerOpenError:
                degraded = self._degraded_result(context, "complex")
                safe_update_observation(span, output=degraded)
                return degraded
            except Exception as exc:
                safe_update_observation(span, level="ERROR", status_message=str(exc))
                return {"error": str(exc), "context": context}

class AsyncOrchestrator(BaseOrchestrator):
    """Async orchestrator with dependency-aware concurrent execution."""

    def __init__(self):
        super().__init__()
        self.semaphore = asyncio.Semaphore(CONFIG.orchestrator.max_concurrency)

    async def run(self, query: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        final_result: Dict[str, Any] | None = None
        async for event in self.astream(query, context):
            if event["type"] == "final_result":
                final_result = event["result"]
        return final_result or {"error": "No final result produced", "context": context or {}, "intent_type": "unknown"}

    async def astream(self, query: str, context: Optional[Dict[str, Any]] = None) -> AsyncIterator[Dict[str, Any]]:
        context = context or {}
        effective_query = self._resolve_followup_query(query, context)
        with trace_span(
            name="orchestrator.astream",
            as_type="agent",
            input_data={"query": query, "effective_query": effective_query},
            metadata={"query": query},
        ) as top_span:
            try:
                active_graph = self._load_active_task_graph(context) if self._is_resume_request(query) else None
                if active_graph is not None:
                    yield {
                        "type": "intent",
                        "intent_type": "complex",
                        "message": "检测到上次未完成的复杂任务，正在恢复执行...",
                    }
                    async for event in self._aresume_task_graph(query, context, active_graph):
                        yield event
                    safe_update_observation(
                        top_span,
                        output={"intent_type": "complex", "resumed_task_graph_id": active_graph.graph_id},
                    )
                    return

                with trace_span(
                    name="orchestration.routing",
                    input_data={"query": effective_query},
                    metadata={"query": query, "effective_query": effective_query},
                ) as routing_span:
                    response = await self.router.ainvoke(effective_query, context)
                    intent_type = response.data.get("intent_type", "complex") if response.success else "complex"
                    safe_update_observation(routing_span, output={"intent_type": intent_type})

                if response.needs_human_input:
                    result = {
                        "needs_human_input": True,
                        "questions_for_human": response.questions_for_human,
                        "context": context,
                        "intent_type": intent_type,
                    }
                    safe_update_observation(top_span, output=result)
                    yield {"type": "final_result", "result": result}
                    return

                yield {"type": "intent", "intent_type": intent_type, "message": self._intent_message(intent_type)}

                if intent_type == "chitchat":
                    async for event in self._astream_chitchat(query, context):
                        yield event
                elif intent_type == "guidance":
                    async for event in self._astream_guidance_query(query, context):
                        yield event
                elif intent_type == "simple":
                    async for event in self._astream_simple_query(effective_query, context):
                        yield event
                else:
                    async for event in self._astream_complex_query(effective_query, context, display_query=query):
                        yield event

                safe_update_observation(top_span, output={"intent_type": intent_type})
            except CircuitBreakerOpenError:
                degraded = self._degraded_result(context, "unknown")
                safe_update_observation(top_span, output=degraded)
                yield {"type": "final_result", "result": degraded}
            except Exception as exc:
                safe_update_observation(top_span, level="ERROR", status_message=str(exc))
                yield {"type": "final_result", "result": {"error": str(exc), "context": context, "intent_type": "unknown"}}

    def _intent_message(self, intent_type: str) -> str:
        if intent_type == "chitchat":
            return "已识别为闲聊对话，正在自然回复..."
        if intent_type == "guidance":
            return "已识别为通用营养建议，正在整理回复..."
        if intent_type == "simple":
            return "已识别为简单营养查询，正在为您检索..."
        return "已识别为复杂任务，正在为您规划执行步骤..."

    async def _astream_chitchat(self, query: str, context: Dict[str, Any]) -> AsyncIterator[Dict[str, Any]]:
        with trace_span(
            name="orchestration.handle_chitchat",
            input_data={"query": query},
            metadata={"intent_type": "chitchat"},
        ) as span:
            try:
                context_answer = self._answer_context_question(query, context)
                if context_answer:
                    yield {"type": "token", "content": context_answer}
                    result = self._guidance_result(context_answer, context, intent_type="chitchat")
                    safe_update_observation(span, output={"contextual_answer": True})
                    yield {"type": "final_result", "result": result, "content": context_answer}
                    return

                chunks: List[str] = []
                async for chunk in self.nutrition_analyzer.astream_conversational_response(query, context):
                    chunks.append(chunk)
                    yield {"type": "token", "content": chunk}
                content = "".join(chunks)
                result = {
                    "final_result": {
                        "llm_analysis": {
                            "food_name": "对话",
                            "calories": 0,
                            "protein": 0,
                            "carbs": 0,
                            "fat": 0,
                            "fiber": 0,
                            "analysis": content,
                        }
                    },
                    "context": context,
                    "intent_type": "chitchat",
                }
                safe_update_observation(span, output={"streamed": True})
                yield {"type": "final_result", "result": result, "content": content}
            except CircuitBreakerOpenError:
                degraded = self._degraded_result(context, "chitchat")
                safe_update_observation(span, output=degraded)
                yield {"type": "final_result", "result": degraded}

    async def _astream_guidance_query(self, query: str, context: Dict[str, Any]) -> AsyncIterator[Dict[str, Any]]:
        with trace_span(
            name="orchestration.agent_loop.guidance",
            input_data={"query": query},
            metadata={"intent_type": "guidance"},
        ) as span:
            try:
                async for event in self._arun_agent_loop_query(query, context, "guidance"):
                    yield event
                safe_update_observation(span, output={"agent_loop": True})
            except CircuitBreakerOpenError:
                degraded = self._degraded_result(context, "guidance")
                safe_update_observation(span, output=degraded)
                yield {"type": "final_result", "result": degraded}

    async def _astream_simple_query(self, query: str, context: Dict[str, Any]) -> AsyncIterator[Dict[str, Any]]:
        with trace_span(
            name="orchestration.agent_loop.simple",
            input_data={"query": query},
            metadata={"intent_type": "simple"},
        ) as span:
            try:
                async for event in self._arun_agent_loop_query(query, context, "simple"):
                    yield event
                safe_update_observation(span, output={"agent_loop": True})
            except CircuitBreakerOpenError:
                degraded = self._degraded_result(context, "simple")
                safe_update_observation(span, output=degraded)
                yield {"type": "final_result", "result": degraded}

    async def _astream_complex_query(
        self,
        query: str,
        context: Dict[str, Any],
        display_query: Optional[str] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        with trace_span(
            name="orchestration.handle_complex_query",
            input_data={"query": query},
            metadata={"intent_type": "complex"},
        ) as span:
            try:
                yield {"type": "status", "message": "正在规划任务..."}
                with trace_span(
                    name="orchestration.planning",
                    input_data={"query": query},
                    metadata={"query": query},
                ) as planning_span:
                    plan_response = await self.planner.ainvoke(query, context)
                    safe_update_observation(planning_span, output=plan_response.data or {})

                if plan_response.needs_human_input:
                    yield {
                        "type": "final_result",
                        "result": {
                            "needs_human_input": True,
                            "questions_for_human": plan_response.questions_for_human,
                            "context": context,
                            "intent_type": "complex",
                        },
                    }
                    return

                tasks = plan_response.data.get("tasks", [])
                graph_id = self._persist_task_graph(query, context, tasks, plan_response.data)
                results = await self._execute_task_batches(tasks, context)
                if graph_id:
                    graph_status = "failed" if any(
                        isinstance(result, dict) and result.get("error") for result in results.values()
                    ) else "completed"
                    self.task_graph_store.update_graph_status(graph_id, graph_status)
                yield {"type": "status", "message": "正在整合结果..."}

                chunks: List[str] = []
                async for chunk in self._astream_synthesis(display_query or query, results):
                    chunks.append(chunk)
                    yield {"type": "token", "content": chunk}
                synthesized = "".join(chunks)
                final = {
                    "final_result": {"task_results": results, "synthesized_response": synthesized},
                    "context": context,
                    "intent_type": "complex",
                }
                safe_update_observation(span, output={"task_count": len(tasks), "synthesized": True})
                yield {"type": "final_result", "result": final, "content": synthesized}
            except CircuitBreakerOpenError:
                degraded = self._degraded_result(context, "complex")
                safe_update_observation(span, output=degraded)
                yield {"type": "final_result", "result": degraded}

    async def _execute_task_batches(
        self,
        tasks: List[Dict[str, Any]],
        context: Dict[str, Any],
        initial_results: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        pending = {task["id"]: task for task in tasks}
        completed: Dict[str, Any] = dict(initial_results or {})

        while pending:
            ready = [
                task for task in pending.values()
                if all(dependency in completed for dependency in task.get("dependencies", []))
            ]
            if not ready:
                for task_id in list(pending.keys()):
                    completed[task_id] = {"error": "Task dependency deadlock detected"}
                    self._record_task_result(task_id, context, completed[task_id])
                    pending.pop(task_id, None)
                break

            signature_to_task: Dict[tuple[str, str], Dict[str, Any]] = {}
            aliases: Dict[str, tuple[str, str]] = {}
            for task in ready:
                signature = self._task_signature(task)
                if signature in signature_to_task:
                    aliases[task["id"]] = signature
                else:
                    signature_to_task[signature] = task

            unique_tasks = list(signature_to_task.values())
            batch_results = await asyncio.gather(*(self._run_task(task, context) for task in unique_tasks))
            result_by_signature = {
                self._task_signature(task): result for task, result in zip(unique_tasks, batch_results)
            }

            for task in ready:
                signature = self._task_signature(task)
                completed[task["id"]] = result_by_signature[signature]
                self._record_task_result(task["id"], context, completed[task["id"]])
                pending.pop(task["id"], None)

        return completed

    async def _run_task(self, task: Dict[str, Any], context: Dict[str, Any]) -> Any:
        async with self.semaphore:
            task_id = str(task.get("id", ""))
            try:
                result = await self._aexecute_tool_task(task, context)
                return result
            except Exception as exc:
                result = {"error": str(exc)}
                return result

    def _task_signature(self, task: Dict[str, Any]) -> tuple[str, str]:
        return (
            self._tool_name_for_task(task),
            task.get("description", "").strip(),
        )


_orchestrator = None


def create_graph():
    """Create and return an orchestrator instance based on configuration."""
    global _orchestrator
    if _orchestrator is None:
        if CONFIG.orchestrator.backend == "async":
            _orchestrator = AsyncOrchestrator()
        else:
            _orchestrator = SimpleOrchestrator()
    return _orchestrator
