"""Nutrition Analyzer Agent."""

from typing import Dict, Any, Optional
from pydantic import BaseModel, ValidationError
from langchain_openai import ChatOpenAI
from src.config import CONFIG
from src.agents.base import BaseAgent, AgentResponse
from src.utils import extract_json


class FoodAnalysis(BaseModel):
    food_name: str
    calories: float
    protein: float
    carbs: float
    fat: float
    fiber: float
    analysis: str


class NutritionAnalyzerAgent(BaseAgent):
    """Analyzes food nutritional content."""

    def __init__(self):
        super().__init__(
            name="nutrition_analyzer",
            description="Analyzes food nutritional content based on queries"
        )
        self.llm = ChatOpenAI(
            model=CONFIG.llm.model_name,
            api_key=CONFIG.llm.api_key,
            base_url=CONFIG.llm.base_url,
            temperature=CONFIG.llm.temperature,
        )

    def invoke(self, task: str, context: Optional[Dict[str, Any]] = None,
               force_conversational: bool = False) -> AgentResponse:
        """Analyze food nutritional content, or respond conversationally."""
        if force_conversational:
            return self._conversational_response(task, context or {})

        try:
            analysis = self._analyze_food(task, context or {})
            # If all nutritional values are zero and the food name is nonsensical,
            # treat as conversational instead of showing a bogus food analysis.
            if (analysis.calories == 0 and analysis.protein == 0
                    and analysis.carbs == 0 and analysis.fat == 0
                    and analysis.food_name != "对话"):
                return self._conversational_response(task, context or {})
            return AgentResponse(
                success=True,
                data=analysis.model_dump()
            )
        except ValueError:
            return self._conversational_response(task, context or {})
        except Exception as e:
            return AgentResponse(
                success=False,
                error=str(e)
            )

    def _conversational_response(self, query: str, context: Dict[str, Any]) -> AgentResponse:
        """Handle non-food conversational queries with full context awareness."""
        history = context.get("conversation_history", "")
        user_profile = context.get("user_profile", "")

        profile_section = ""
        if user_profile:
            profile_section = f"用户的个人信息与偏好:\n{user_profile}\n\n"

        history_section = ""
        if history:
            history_section = f"之前的对话:\n{history}\n\n"

        prompt = f"""{history_section}{profile_section}用户刚才说: "{query}"

你是一个营养助手，但你也是一个友好的对话伙伴。请用中文自然回复。
- 如果用户分享了个人信息（名字、喜好等），请记住并友好地回应
- 如果用户问"我刚才说了什么"、"我叫什么"等问题，请根据上面对话历史回答
- 如果对话历史中有相关信息，请引用它，不要假装不知道
- 你可以聊日常话题，不必每次都强行转到营养话题
- 只有在新用户首次打招呼时，才简短介绍自己是营养助手
- 回复保持在200字以内，像普通人聊天一样自然"""
        response = self.llm.invoke(prompt)
        return AgentResponse(
            success=True,
            data={
                "food_name": "对话",
                "calories": 0,
                "protein": 0,
                "carbs": 0,
                "fat": 0,
                "fiber": 0,
                "analysis": response.content.strip()
            }
        )

    def _analyze_food(self, query: str, context: Dict[str, Any]) -> FoodAnalysis:
        """Perform food analysis with conversation context."""
        history = context.get("conversation_history", "")
        history_section = f"对话历史: {history}\n\n" if history else ""

        prompt = f"""{history_section}分析用户查询中提到的食物的营养成分。

查询: {query}
上下文: {context}

如果查询涉及具体食物，请提供营养数据。
如果查询模糊，请在analysis中向用户提问。

以JSON格式回复:
- food_name: 食物名称（用中文）
- calories: 每100g热量/千卡 (必填数字)
- protein: 蛋白质/克 (必填数字)
- carbs: 碳水化合物/克 (必填数字)
- fat: 脂肪/克 (必填数字)
- fiber: 膳食纤维/克 (必填数字)
- analysis: 营养分析简述（用中文）
"""
        response = self.llm.invoke(prompt)
        content = response.content

        data = extract_json(content) if isinstance(content, str) else None
        if data:
            try:
                return FoodAnalysis(**data)
            except ValidationError:
                pass

        raise ValueError(f"Failed to parse food analysis from LLM response")