"""Planner agent for task decomposition."""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from src.config import CONFIG
from src.agents.base import BaseAgent, AgentResponse
from src.utils import extract_json


class Task(BaseModel):
    id: str
    name: str
    description: str
    dependencies: List[str] = []
    agent_name: Optional[str] = None

    @classmethod
    def from_llm(cls, data: dict) -> "Task":
        """Create a Task from LLM output, coercing types as needed."""
        data = dict(data)
        data["id"] = str(data.get("id", ""))
        data["dependencies"] = [str(d) for d in data.get("dependencies", [])]
        if data.get("agent_name") is not None:
            data["agent_name"] = str(data["agent_name"])
        return cls(**data)


class PlanDecision(BaseModel):
    tasks: List[Task]
    reasoning: str
    is_complete: bool = False


class Planner(BaseAgent):
    """Decomposes complex tasks into subtasks with dependencies."""

    def __init__(self):
        super().__init__(
            name="planner",
            description="Decomposes complex nutrition tasks into subtasks"
        )
        self.llm = ChatOpenAI(
            model=CONFIG.llm.model_name,
            api_key=CONFIG.llm.api_key,
            base_url=CONFIG.llm.base_url,
            temperature=CONFIG.llm.temperature,
        )

    def invoke(self, task: str, context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        """Create a task decomposition plan."""
        plan = self._create_plan(task, context or {})

        if not plan.is_complete and not plan.tasks:
            return AgentResponse(
                success=False,
                error="Failed to create a valid plan",
                needs_human_input=True,
                questions_for_human=["我无法理解您的需求，能否请重新描述？"]
            )

        return AgentResponse(
            success=True,
            data={
                "tasks": [t.model_dump() for t in plan.tasks],
                "reasoning": plan.reasoning,
                "is_complete": plan.is_complete,
            }
        )

    def _create_plan(self, task: str, context: Dict[str, Any]) -> PlanDecision:
        """Generate task decomposition using LLM."""
        prompt = f"""将以下营养任务分解为子任务。

任务: {task}

可用代理:
- nutrition_analyzer: 分析食物营养成分
- recipe_generator: 根据约束条件生成食谱
- text2sql: 查询营养数据库
- rag_engine: 检索营养相关文档

上下文: {context}

以JSON格式回复:
- tasks: 子任务列表 [{{id, name(用中文), description(用中文), dependencies(依赖任务id列表), agent_name}}]
- reasoning: 分解说明（用中文）
- is_complete: 是否完整
"""
        response = self.llm.invoke(prompt)
        content = response.content

        data = extract_json(content) if isinstance(content, str) else None
        if data:
            tasks = []
            for t in data.get("tasks", []):
                try:
                    tasks.append(Task.from_llm(t))
                except Exception:
                    continue
            if tasks:
                return PlanDecision(
                    tasks=tasks,
                    reasoning=data.get("reasoning", ""),
                    is_complete=data.get("is_complete", len(tasks) > 0)
                )

        return PlanDecision(tasks=[], reasoning="Fallback", is_complete=False)

    def replan(self, failed_task_id: str, reason: str, current_plan: List[Task]) -> PlanDecision:
        """Replan when a task fails, potentially using RAG."""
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
        response = self.llm.invoke(prompt)
        content = response.content

        data = extract_json(content) if isinstance(content, str) else None
        if data:
            tasks = []
            for t in data.get("tasks", []):
                try:
                    tasks.append(Task.from_llm(t))
                except Exception:
                    continue
            if tasks:
                return PlanDecision(
                    tasks=tasks,
                    reasoning=data.get("reasoning", ""),
                    is_complete=True
                )

        return PlanDecision(tasks=current_plan, reasoning=reason, is_complete=False)