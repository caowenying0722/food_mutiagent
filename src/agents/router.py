"""Router agent for intent classification."""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from pydantic import BaseModel

from src.agents.base import AgentResponse, BaseAgent
from src.config import CONFIG
from src.llm import LLMClient
from src.request_context import set_intent_type
from src.utils import extract_json


class IntentClassification(BaseModel):
    intent_type: str
    confidence: float
    missing_params: List[str]
    reasoning: str


class Router(BaseAgent):
    """Routes user queries to simple, guidance, complex, or chitchat paths."""

    CHITCHAT_PATTERNS = (
        r"^(你好|您好|嗨|hello|hi|早上好|晚上好|谢谢|感谢|再见|拜拜|我叫|我是谁|我的名字|在吗|天气)",
        r"(我叫什?么|我的名字|刚刚问了什么|刚才问了什么|刚刚说了什么|刚才说了什么|我的目标是什么|我目标是什么)",
    )
    COMPLEX_KEYWORDS = (
        "计划",
        "食谱",
        "菜谱",
        "菜单",
        "一周",
        "七天",
        "7天",
        "购物清单",
        "膳食安排",
        "搭配方案",
        "早餐午餐晚餐",
        "减脂计划",
        "增肌计划",
    )
    SIMPLE_KEYWORDS = (
        "热量",
        "卡路里",
        "蛋白质",
        "碳水",
        "脂肪",
        "膳食纤维",
        "营养",
        "成分",
        "含量",
        "多少卡",
        "适合减脂",
        "适合增肌",
    )
    GUIDANCE_KEYWORDS = (
        "通用",
        "基本原则",
        "原则",
        "注意事项",
        "建议",
        "科普",
        "指南",
        "怎么坚持",
        "如何坚持",
    )
    GUIDANCE_TOPIC_KEYWORDS = (
        "减脂",
        "减肥",
        "减重",
        "增肌",
        "控糖",
        "饮食",
        "营养",
        "蛋白质",
        "碳水",
        "脂肪",
        "健康",
    )
    WEIGHT_MANAGEMENT_KEYWORDS = (
        "体重",
        "减肥",
        "减重",
        "瘦",
        "胖",
        "肥胖",
        "超重",
        "bmi",
        "BMI",
    )
    HELP_SEEKING_KEYWORDS = (
        "焦虑",
        "方法",
        "怎么办",
        "怎么做",
        "帮我",
        "建议",
        "改善",
        "控制",
    )
    FOOD_PREFERENCE_OBJECT_KEYWORDS = (
        "米饭",
        "主食",
        "碳水",
        "食物",
        "食材",
        "早餐",
        "午餐",
        "晚餐",
        "菜",
        "肉",
        "蛋",
        "奶",
        "饭",
        "面",
        "粥",
    )

    def __init__(self):
        super().__init__(name="router", description="Classifies user intent")
        self.llm = LLMClient(
            self.name,
            model_name=CONFIG.llm.fast_model_name,
            temperature=0.0,
            max_tokens=500,
        )
        self._threshold = 0.7

    def invoke(self, task: str, context: Optional[Dict[str, object]] = None) -> AgentResponse:
        self.logger.info("Routing request", extra={"payload": {"query": task}})
        classification = self._classify_intent(task, context or {})
        set_intent_type(classification.intent_type)
        self.logger.info(
            "Router classification complete",
            extra={
                "payload": {
                    "intent_type": classification.intent_type,
                    "confidence": classification.confidence,
                    "missing_params": classification.missing_params,
                }
            },
        )
        return self._to_response(classification)

    async def ainvoke(self, task: str, context: Optional[Dict[str, object]] = None) -> AgentResponse:
        self.logger.info("Routing request asynchronously", extra={"payload": {"query": task}})
        classification = await self._aclassify_intent(task, context or {})
        set_intent_type(classification.intent_type)
        self.logger.info(
            "Router classification complete",
            extra={
                "payload": {
                    "intent_type": classification.intent_type,
                    "confidence": classification.confidence,
                    "missing_params": classification.missing_params,
                }
            },
        )
        return self._to_response(classification)

    def _to_response(self, classification: IntentClassification) -> AgentResponse:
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
                    "您能更详细地描述您的需求吗？",
                ],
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
                questions_for_human=[f"为了更好地帮助您，请提供: {', '.join(classification.missing_params)}"],
            )

        return AgentResponse(
            success=True,
            data={
                "intent_type": classification.intent_type,
                "confidence": classification.confidence,
                "missing_params": [],
                "reasoning": classification.reasoning,
            },
        )

    def _build_prompt(self, query: str, context: Dict[str, object]) -> str:
        conversation_history = context.get("conversation_history", "")
        history_section = ""
        if conversation_history:
            history_section = f"""对话历史:
{conversation_history}

"""

        return f"""将以下用户查询分类为"simple"、"guidance"、"complex"或"chitchat"。请结合对话历史理解用户已提供的信息，避免重复询问。

{history_section}用户当前查询: {query}

分类标准:
- simple（简单查询）: 单一食物查询（热量、蛋白质等）、基础营养问题。
- guidance（通用建议）: 用户要通用原则、建议、注意事项、科普解释，不需要查询某个食物或生成完整计划。
- complex（复杂查询）: 膳食计划、食谱生成、多日规划、购物清单、体重管理/减重方法求助等。
- chitchat（闲聊）: 问候、自我介绍、感谢、告别、与营养/食物完全无关的对话。用户分享个人信息（如名字、心情）但没有提出营养相关问题的，也归为此类。

missing_params规则:
- 仅在确实缺少关键信息时才列出，用户已在本次查询或对话历史中提供的不要再列
- 当前查询中新增的信息要优先采用，与历史信息合并判断
- 用中文简要描述每项缺失信息

请严格用中文回复，以JSON格式:
- intent_type: "simple"、"guidance"、"complex"或"chitchat"（字符串）
- confidence: 0.0 到 1.0（浮点数）
- missing_params: 缺失的参数列表（中文字符串列表，如无缺失则为空列表）
- reasoning: 简要说明（中文字符串）
"""

    def _classify_intent(self, query: str, context: Dict[str, object]) -> IntentClassification:
        heuristic = self._rule_based_classification(query)
        if heuristic is not None:
            return heuristic
        prompt = self._build_prompt(query, context)
        response = self.llm.invoke(
            prompt,
            method_name="_classify_intent",
            metadata={"query": query},
        )
        data = extract_json(response.content)
        if data:
            return IntentClassification(**data)
        return IntentClassification(
            intent_type="complex",
            confidence=0.5,
            missing_params=[],
            reasoning="Fallback classification",
        )

    async def _aclassify_intent(self, query: str, context: Dict[str, object]) -> IntentClassification:
        heuristic = self._rule_based_classification(query)
        if heuristic is not None:
            return heuristic
        prompt = self._build_prompt(query, context)
        response = await self.llm.ainvoke(
            prompt,
            method_name="_classify_intent",
            metadata={"query": query},
        )
        data = extract_json(response.content)
        if data:
            return IntentClassification(**data)
        return IntentClassification(
            intent_type="complex",
            confidence=0.5,
            missing_params=[],
            reasoning="Fallback classification",
        )

    def _rule_based_classification(self, query: str) -> IntentClassification | None:
        normalized = query.strip()
        lowered = normalized.lower()

        if any(re.search(pattern, normalized, re.IGNORECASE) for pattern in self.CHITCHAT_PATTERNS):
            return IntentClassification(
                intent_type="chitchat",
                confidence=0.99,
                missing_params=[],
                reasoning="Rule-based chitchat classification",
            )

        if self._is_general_guidance_request(normalized):
            return IntentClassification(
                intent_type="guidance",
                confidence=0.96,
                missing_params=[],
                reasoning="Rule-based general nutrition guidance classification",
            )

        if self._is_food_preference_help(normalized):
            return IntentClassification(
                intent_type="complex",
                confidence=0.96,
                missing_params=[],
                reasoning="Rule-based food preference substitution classification",
            )

        if any(keyword in normalized for keyword in self.COMPLEX_KEYWORDS):
            missing_params: List[str] = []
            has_goal_marker = any(
                marker in normalized for marker in ("减脂", "增肌", "控糖", "低脂", "高蛋白", "低碳", "维持")
            )
            has_preference_marker = any(
                marker in normalized for marker in ("早餐", "午餐", "晚餐", "加餐", "三餐", "忌口", "过敏", "素食")
            )
            if any(keyword in normalized for keyword in ("一周", "七天", "7天", "计划", "安排", "膳食")) and not has_goal_marker:
                missing_params.append("目标（如减脂、增肌或控糖）")
            if (
                any(keyword in normalized for keyword in ("一周", "七天", "7天", "计划", "安排", "膳食", "菜单", "食谱", "菜谱"))
                and not has_goal_marker
                and not has_preference_marker
            ):
                missing_params.append("饮食偏好或限制")
            if any(keyword in normalized for keyword in ("菜单", "食谱", "菜谱")) and not any(
                marker in normalized for marker in ("减脂", "增肌", "控糖", "低脂", "高蛋白", "低碳")
            ):
                missing_params.append("目标热量或饮食偏好")
            # Remove duplicates while preserving order.
            missing_params = list(dict.fromkeys(missing_params))
            return IntentClassification(
                intent_type="complex",
                confidence=0.97,
                missing_params=missing_params,
                reasoning="Rule-based complex classification",
            )

        if any(keyword in normalized for keyword in self.WEIGHT_MANAGEMENT_KEYWORDS) and any(
            keyword in normalized for keyword in self.HELP_SEEKING_KEYWORDS
        ):
            return IntentClassification(
                intent_type="complex",
                confidence=0.95,
                missing_params=[],
                reasoning="Rule-based weight management support classification",
            )

        if any(keyword in normalized for keyword in self.SIMPLE_KEYWORDS):
            return IntentClassification(
                intent_type="simple",
                confidence=0.96,
                missing_params=[],
                reasoning="Rule-based simple nutrition classification",
            )

        if any(token in lowered for token in ("calorie", "protein", "carb", "fat")):
            return IntentClassification(
                intent_type="simple",
                confidence=0.95,
                missing_params=[],
                reasoning="Rule-based English nutrition classification",
            )

        return None

    def _is_food_preference_help(self, query: str) -> bool:
        has_food_object = any(keyword in query for keyword in self.FOOD_PREFERENCE_OBJECT_KEYWORDS)
        has_avoidance = any(keyword in query for keyword in ("不想吃", "不吃", "不喜欢", "不想要", "不要", "避免", "吃腻"))
        has_substitution = any(keyword in query for keyword in ("替换", "代替", "换成", "替代", "怎么换", "怎么替"))
        has_help = any(keyword in query for keyword in ("怎么办", "怎么", "可以吗", "行吗", "建议"))
        return has_food_object and ((has_avoidance and has_help) or has_substitution)

    def _is_general_guidance_request(self, query: str) -> bool:
        has_topic = any(keyword in query for keyword in self.GUIDANCE_TOPIC_KEYWORDS)
        has_guidance_signal = any(keyword in query for keyword in self.GUIDANCE_KEYWORDS)
        if not (has_topic and has_guidance_signal):
            return False
        return not any(keyword in query for keyword in self.COMPLEX_KEYWORDS)
