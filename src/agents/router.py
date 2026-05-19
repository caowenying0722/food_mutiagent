"""Router agent for intent classification."""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from src.config import CONFIG
from src.agents.base import BaseAgent, AgentResponse
from src.utils import extract_json


class IntentClassification(BaseModel):
    intent_type: str
    confidence: float
    missing_params: List[str]
    reasoning: str


class Router(BaseAgent):
    """Routes user queries to simple or complex processing paths."""

    def __init__(self):
        super().__init__(
            name="router",
            description="Classifies user intent as simple or complex"
        )
        self.llm = ChatOpenAI(
            model=CONFIG.llm.model_name,
            api_key=CONFIG.llm.api_key,
            base_url=CONFIG.llm.base_url,
            temperature=CONFIG.llm.temperature,
        )
        self._threshold = 0.7

    def invoke(self, task: str, context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        """Classify the user intent, using conversation history for context."""
        classification = self._classify_intent(task, context or {})

        if classification.confidence < self._threshold:
            return AgentResponse(
                success=True,
                data={
                    "intent_type": "complex",
                    "confidence": classification.confidence,
                    "missing_params": ["confidence_too_low"],
                    "reasoning": classification.reasoning,
                },
                needs_human_input=True,
                questions_for_human=[
                    f"我需要更多信息来帮助您。当前问题的置信度较低({classification.confidence:.0%})。",
                    "您能更详细地描述您的需求吗？"
                ]
            )

        if classification.missing_params:
            return AgentResponse(
                success=True,
                data={
                    "intent_type": classification.intent_type,
                    "confidence": classification.confidence,
                    "missing_params": classification.missing_params,
                    "reasoning": classification.reasoning,
                },
                needs_human_input=True,
                questions_for_human=[f"为了更好地帮助您，请提供: {', '.join(classification.missing_params)}"]
            )

        return AgentResponse(
            success=True,
            data={
                "intent_type": classification.intent_type,
                "confidence": classification.confidence,
                "missing_params": [],
                "reasoning": classification.reasoning,
            }
        )

    def _classify_intent(self, query: str, context: Dict[str, Any]) -> IntentClassification:
        """Use LLM to classify intent, considering conversation history."""
        conversation_history = context.get("conversation_history", "")
        history_section = ""
        if conversation_history:
            history_section = f"""对话历史:
{conversation_history}

"""

        prompt = f"""将以下用户查询分类为"simple"、"complex"或"chitchat"。请结合对话历史理解用户已提供的信息，避免重复询问。

{history_section}用户当前查询: {query}

分类标准:
- simple（简单查询）: 单一食物查询（热量、蛋白质等）、基础营养问题。
- complex（复杂查询）: 膳食计划、食谱生成、多日规划、购物清单等。
- chitchat（闲聊）: 问候、自我介绍、感谢、告别、与营养/食物完全无关的对话。用户分享个人信息（如名字、心情）但没有提出营养相关问题的，也归为此类。

missing_params规则:
- 仅在确实缺少关键信息时才列出，用户已在本次查询或对话历史中提供的不要再列
- 当前查询中新增的信息要优先采用，与历史信息合并判断
- 用中文简要描述每项缺失信息

请严格用中文回复，以JSON格式:
- intent_type: "simple"、"complex"或"chitchat"（字符串）
- confidence: 0.0 到 1.0（浮点数）
- missing_params: 缺失的参数列表（中文字符串列表，如无缺失则为空列表）
- reasoning: 简要说明（中文字符串）
"""
        response = self.llm.invoke(prompt)
        content = response.content

        data = extract_json(content) if isinstance(content, str) else None
        if data:
            return IntentClassification(**data)

        return IntentClassification(
            intent_type="complex",
            confidence=0.5,
            missing_params=[],
            reasoning="Fallback classification"
        )