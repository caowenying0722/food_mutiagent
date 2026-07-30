"""Planner agent for task decomposition."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from src.agents.base import AgentResponse, BaseAgent
from src.config import CONFIG
from src.llm import LLMClient
from src.utils import extract_json


class Task(BaseModel):
    id: str
    name: str
    description: str
    dependencies: List[str] = Field(default_factory=list)
    agent_name: Optional[str] = None
    tool_name: Optional[str] = None

    @classmethod
    def from_llm(cls, data: dict) -> "Task":
        payload = dict(data)
        payload["id"] = str(payload.get("id", ""))
        payload["dependencies"] = [str(item) for item in payload.get("dependencies", [])]
        if payload.get("agent_name") is not None:
            payload["agent_name"] = str(payload["agent_name"])
        if payload.get("tool_name") is not None:
            payload["tool_name"] = str(payload["tool_name"])
        return cls(**payload)


class PlanDecision(BaseModel):
    tasks: List[Task]
    reasoning: str
    is_complete: bool = False


class Planner(BaseAgent):
    """Decomposes complex tasks into subtasks with dependencies."""

    def __init__(self):
        super().__init__(name="planner", description="Decomposes complex nutrition tasks")
        self.llm = LLMClient(
            self.name,
            model_name=CONFIG.llm.fast_model_name,
            temperature=0.1,
            max_tokens=500,
        )
        self.fallback_llm = LLMClient(
            f"{self.name}_fallback",
            model_name=CONFIG.llm.strong_model_name,
            temperature=0.1,
            max_tokens=700,
        )

    def invoke(self, task: str, context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        self.logger.info("Planner started", extra={"payload": {"task": task}})
        plan = self._create_plan(task, context or {})
        if not plan.is_complete and not plan.tasks:
            return AgentResponse(
                success=False,
                error="Failed to create a valid plan",
                needs_human_input=True,
                questions_for_human=["我无法理解您的需求，能否请重新描述？"],
            )
        self.logger.info(
            "Planner completed",
            extra={"payload": {"task_count": len(plan.tasks), "reasoning": plan.reasoning}},
        )
        return AgentResponse(
            success=True,
            data={
                "tasks": [item.model_dump() for item in plan.tasks],
                "reasoning": plan.reasoning,
                "is_complete": plan.is_complete,
            },
        )

    async def ainvoke(self, task: str, context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        self.logger.info("Planner started asynchronously", extra={"payload": {"task": task}})
        plan = await self._acreate_plan(task, context or {})
        if not plan.is_complete and not plan.tasks:
            return AgentResponse(
                success=False,
                error="Failed to create a valid plan",
                needs_human_input=True,
                questions_for_human=["我无法理解您的需求，能否请重新描述？"],
            )
        self.logger.info(
            "Planner completed",
            extra={"payload": {"task_count": len(plan.tasks), "reasoning": plan.reasoning}},
        )
        return AgentResponse(
            success=True,
            data={
                "tasks": [item.model_dump() for item in plan.tasks],
                "reasoning": plan.reasoning,
                "is_complete": plan.is_complete,
            },
        )

    def _build_prompt(self, task: str, context: Dict[str, Any]) -> str:
        return f"""将以下营养任务分解为子任务。

任务: {task}

可用工具:
- nutrition.meal.analyze: 分析食物营养成分
- nutrition.recipe.generate: 根据约束条件生成食谱
- nutrition.text2sql.query: 查询营养数据库
- nutrition.rag.search: 检索营养相关文档
- nutrition.memory.recall: 读取相关长期记忆

上下文: {context}

以JSON格式回复:
- tasks: 子任务列表 [{{id, name(用中文), description(用中文), dependencies(依赖任务id列表), tool_name}}]
- reasoning: 分解说明（用中文）
- is_complete: 是否完整
"""

    def _create_plan(self, task: str, context: Dict[str, Any]) -> PlanDecision:
        template = self._template_plan(task)
        if template is not None:
            return template
        prompt = self._build_prompt(task, context)
        plan = self._plan_with_client(self.llm, prompt, task)
        if plan.tasks:
            return plan
        if CONFIG.llm.strong_model_name != CONFIG.llm.fast_model_name:
            fallback_plan = self._plan_with_client(self.fallback_llm, prompt, task)
            if fallback_plan.tasks:
                return fallback_plan
        return PlanDecision(tasks=[], reasoning="Fallback", is_complete=False)

    async def _acreate_plan(self, task: str, context: Dict[str, Any]) -> PlanDecision:
        template = self._template_plan(task)
        if template is not None:
            return template
        prompt = self._build_prompt(task, context)
        plan = await self._aplan_with_client(self.llm, prompt, task)
        if plan.tasks:
            return plan
        if CONFIG.llm.strong_model_name != CONFIG.llm.fast_model_name:
            fallback_plan = await self._aplan_with_client(self.fallback_llm, prompt, task)
            if fallback_plan.tasks:
                return fallback_plan
        return PlanDecision(tasks=[], reasoning="Fallback", is_complete=False)

    def replan(self, failed_task_id: str, reason: str, current_plan: List[Task]) -> PlanDecision:
        prompt = f"""一个任务失败了，需要重新规划。

失败任务: {failed_task_id}
失败原因: {reason}

当前计划:
{current_plan}

替代方案:
1. 如果SQL查询失败，使用RAG检索非结构化营养数据
2. 如果意图不明确，拆分为更简单的子任务

以JSON格式回复:
- tasks: 更新后的任务列表
- reasoning: 说明（用中文）
- is_complete: 是否完整
"""
        response = self.llm.invoke(
            prompt,
            method_name="replan",
            metadata={"failed_task_id": failed_task_id},
        )
        data = extract_json(response.content)
        if data:
            tasks: List[Task] = []
            for item in data.get("tasks", []):
                try:
                    tasks.append(Task.from_llm(item))
                except Exception:
                    continue
            if tasks:
                return PlanDecision(tasks=tasks, reasoning=data.get("reasoning", ""), is_complete=True)
        return PlanDecision(tasks=current_plan, reasoning=reason, is_complete=False)

    def _plan_with_client(self, client: LLMClient, prompt: str, task: str) -> PlanDecision:
        response = client.invoke(
            prompt,
            method_name="_create_plan",
            metadata={"query": task},
        )
        return self._parse_plan_response(response.content)

    async def _aplan_with_client(self, client: LLMClient, prompt: str, task: str) -> PlanDecision:
        response = await client.ainvoke(
            prompt,
            method_name="_create_plan",
            metadata={"query": task},
        )
        return self._parse_plan_response(response.content)

    def _parse_plan_response(self, content: str) -> PlanDecision:
        data = extract_json(content)
        if data:
            tasks: List[Task] = []
            for item in data.get("tasks", []):
                try:
                    tasks.append(Task.from_llm(item))
                except Exception:
                    continue
            if tasks:
                return PlanDecision(
                    tasks=tasks,
                    reasoning=data.get("reasoning", ""),
                    is_complete=data.get("is_complete", len(tasks) > 0),
                )
        return PlanDecision(tasks=[], reasoning="Fallback", is_complete=False)

    def _template_plan(self, task: str) -> PlanDecision | None:
        normalized = task.strip()
        goal = self._extract_goal(normalized)

        if self._is_food_substitution_request(normalized):
            return PlanDecision(
                tasks=[
                    Task(
                        id="1",
                        name="生成食材替换建议",
                        description=(
                            f"根据用户需求“{normalized}”生成食材替换建议，"
                            "需要避开用户不想吃的食物，保留原饮食目标，并给出可执行搭配"
                        ),
                        dependencies=[],
                        agent_name="recipe_generator",
                        tool_name="nutrition.recipe.generate",
                    )
                ],
                reasoning="命中食物替换追问模板，直接生成替换建议。",
                is_complete=True,
            )

        if self._is_weight_management_plan(normalized):
            goal_text = goal or "减脂"
            return PlanDecision(
                tasks=[
                    Task(
                        id="1",
                        name="查询减脂食材",
                        description=f"查询适合{goal_text}的高蛋白、低热量、富含膳食纤维食材",
                        dependencies=[],
                        agent_name="text2sql",
                        tool_name="nutrition.text2sql.query",
                    ),
                    Task(
                        id="2",
                        name="生成减脂饮食方案",
                        description=(
                            f"根据用户需求“{normalized}”生成阶段性{goal_text}饮食计划，"
                            "需要包含热量控制、蛋白质安排、三餐建议和执行注意事项"
                        ),
                        dependencies=["1"],
                        agent_name="recipe_generator",
                        tool_name="nutrition.recipe.generate",
                    ),
                ],
                reasoning="命中体重管理计划模板，直接查询候选食材并生成阶段性减脂方案。",
                is_complete=True,
            )

        if any(keyword in normalized for keyword in ("一周", "七天", "7天")) and any(
            keyword in normalized for keyword in ("计划", "安排", "膳食")
        ):
            goal_text = goal or "健康饮食"
            return PlanDecision(
                tasks=[
                    Task(
                        id="1",
                        name="查询候选食材",
                        description=f"查询适合{goal_text}的高蛋白、低负担食材",
                        dependencies=[],
                        agent_name="text2sql",
                        tool_name="nutrition.text2sql.query",
                    ),
                    Task(
                        id="2",
                        name="生成核心食谱",
                        description=f"生成适合{goal_text}的一周可轮换主餐和加餐建议",
                        dependencies=[],
                        agent_name="recipe_generator",
                        tool_name="nutrition.recipe.generate",
                    ),
                ],
                reasoning="命中周计划模板，直接查询候选食材并生成核心食谱。",
                is_complete=True,
            )

        if any(keyword in normalized for keyword in ("食谱", "菜谱", "菜单")):
            return PlanDecision(
                tasks=[
                    Task(
                        id="1",
                        name="生成食谱",
                        description=f"根据“{normalized}”生成一份可执行食谱",
                        dependencies=[],
                        agent_name="recipe_generator",
                        tool_name="nutrition.recipe.generate",
                    )
                ],
                reasoning="命中食谱模板，直接生成食谱。",
                is_complete=True,
            )

        if "购物清单" in normalized:
            return PlanDecision(
                tasks=[
                    Task(
                        id="1",
                        name="查询食材",
                        description=f"查询完成“{normalized}”所需的常见营养食材",
                        dependencies=[],
                        agent_name="text2sql",
                        tool_name="nutrition.text2sql.query",
                    )
                ],
                reasoning="命中购物清单模板，直接查询候选食材。",
                is_complete=True,
            )

        return None

    def _extract_goal(self, task: str) -> str | None:
        match = re.search(r"(减脂|增肌|控糖|低脂|高蛋白|低碳)", task)
        return match.group(1) if match else None

    def _is_weight_management_plan(self, task: str) -> bool:
        has_weight_goal = any(
            keyword in task
            for keyword in (
                "减脂",
                "减肥",
                "减重",
                "瘦",
                "减到",
                "目标体重",
                "体重",
            )
        )
        asks_for_plan = any(
            keyword in task
            for keyword in (
                "计划",
                "规划",
                "方案",
                "安排",
                "帮我",
                "建议",
                "怎么做",
            )
        )
        has_profile = bool(re.search(r"\d+\s*(岁|cm|厘米|斤|kg|公斤|千克)", task))
        has_timeline = bool(re.search(r"\d+\s*(天|周|个月|月)", task)) or any(
            keyword in task for keyword in ("两个月", "一个月", "半年")
        )
        return has_weight_goal and asks_for_plan and (has_profile or has_timeline)

    def _is_food_substitution_request(self, task: str) -> bool:
        has_food_object = any(
            keyword in task
            for keyword in ("米饭", "主食", "碳水", "食物", "食材", "早餐", "午餐", "晚餐", "菜", "肉", "饭", "面")
        )
        has_avoidance = any(keyword in task for keyword in ("不想吃", "不吃", "不喜欢", "不想要", "不要", "避免", "吃腻"))
        has_substitution = any(keyword in task for keyword in ("替换", "代替", "换成", "替代", "怎么换", "怎么替"))
        has_help = any(keyword in task for keyword in ("怎么办", "怎么", "可以吗", "行吗", "建议"))
        return has_food_object and ((has_avoidance and has_help) or has_substitution)
