"""Recipe Generator Agent."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from src.agents.base import AgentResponse, BaseAgent
from src.config import CONFIG
from src.llm import CircuitBreakerOpenError
from src.llm import LLMClient
from src.utils import extract_json


class RecipeIngredient(BaseModel):
    name: str
    quantity: str
    unit: str

    @classmethod
    def from_llm(cls, data: dict) -> "RecipeIngredient":
        payload = dict(data)
        payload["name"] = str(payload.get("name", ""))
        payload["quantity"] = str(payload.get("quantity", ""))
        payload["unit"] = str(payload.get("unit", ""))
        return cls(**payload)


class RecipeConstraints(BaseModel):
    request: str = ""
    calories_target: Optional[float] = None
    protein_target: Optional[float] = None
    carbs_target: Optional[float] = None
    fat_target: Optional[float] = None
    restrictions: List[str] = Field(default_factory=list)
    meal_type: Optional[str] = None


class Recipe(BaseModel):
    name: str
    description: str
    ingredients: List[RecipeIngredient]
    instructions: List[str]
    nutritional_info: Dict[str, float]
    meal_type: str

    @classmethod
    def from_llm(cls, data: dict) -> "Recipe":
        payload = dict(data)
        payload["name"] = str(payload.get("name", ""))
        payload["description"] = str(payload.get("description", ""))
        payload["meal_type"] = str(payload.get("meal_type", ""))
        raw_ingredients = payload.get("ingredients", [])
        if not isinstance(raw_ingredients, list):
            raw_ingredients = []
        payload["ingredients"] = [RecipeIngredient.from_llm(item) for item in raw_ingredients]
        raw_instructions = payload.get("instructions", [])
        if isinstance(raw_instructions, str):
            raw_instructions = [raw_instructions]
        if not isinstance(raw_instructions, list):
            raw_instructions = []
        payload["instructions"] = [str(step) for step in raw_instructions]
        raw_nutrition = payload.get("nutritional_info", {})
        if not isinstance(raw_nutrition, dict):
            raw_nutrition = {}
        payload["nutritional_info"] = {str(key): float(value) for key, value in raw_nutrition.items()}
        return cls(**payload)


class RecipeGeneratorAgent(BaseAgent):
    """Generates recipes based on nutritional constraints."""

    def __init__(self):
        super().__init__(
            name="recipe_generator",
            description="Generates recipes based on nutritional constraints",
        )
        self.llm = LLMClient(
            self.name,
            model_name=CONFIG.llm.fast_model_name,
            temperature=0.3,
            max_tokens=900,
        )
        self.fallback_llm = LLMClient(
            f"{self.name}_fallback",
            model_name=CONFIG.llm.strong_model_name,
            temperature=0.3,
            max_tokens=900,
        )

    def invoke(self, task: str, context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        try:
            self.logger.info("Recipe generation started", extra={"payload": {"task": task}})
            constraints = self._parse_constraints(task, context or {})
            recipe = self._generate_recipe(constraints)
            return AgentResponse(success=True, data=recipe.model_dump())
        except CircuitBreakerOpenError:
            raise
        except Exception as exc:
            return AgentResponse(success=False, error=str(exc))

    async def ainvoke(self, task: str, context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        try:
            self.logger.info("Recipe generation started asynchronously", extra={"payload": {"task": task}})
            constraints = self._parse_constraints(task, context or {})
            recipe = await self._agenerate_recipe(constraints)
            return AgentResponse(success=True, data=recipe.model_dump())
        except CircuitBreakerOpenError:
            raise
        except Exception as exc:
            return AgentResponse(success=False, error=str(exc))

    def _parse_constraints(self, task: str, context: Dict[str, Any]) -> RecipeConstraints:
        restrictions = list(context.get("restrictions", []))
        restrictions.extend(self._extract_task_restrictions(task))
        return RecipeConstraints(
            request=task,
            calories_target=context.get("calories_target"),
            protein_target=context.get("protein_target"),
            carbs_target=context.get("carbs_target"),
            fat_target=context.get("fat_target"),
            restrictions=list(dict.fromkeys(item for item in restrictions if item)),
            meal_type=context.get("meal_type") or self._extract_meal_type(task),
        )

    def _build_prompt(self, constraints: RecipeConstraints) -> str:
        restrictions_str = ", ".join(constraints.restrictions) if constraints.restrictions else "none"
        return f"""根据以下约束条件生成一份食谱:

用户需求: {constraints.request or "未提供"}
目标热量: {constraints.calories_target or "不限"}
目标蛋白质: {constraints.protein_target or "不限"}g
目标碳水: {constraints.carbs_target or "不限"}g
目标脂肪: {constraints.fat_target or "不限"}g
饮食限制: {restrictions_str}
餐食类型: {constraints.meal_type or "不限"}

请注意：
- 食谱名称使用通用的描述性名称，不要包含用户名或任何个人信息
- 不要声称食谱来自"系统"或"数据库"
- 只基于已知的营养知识生成合理的食谱

以JSON格式回复:
- name: 食谱名称（中文，通用的描述性名称）
- description: 简要描述（中文）
- ingredients: 食材列表 [{{"name":"中文名", "quantity":"数量", "unit":"单位"}}]
- instructions: 步骤列表（中文）
- nutritional_info: {{"calories":数字, "protein":数字, "carbs":数字, "fat":数字, "fiber":数字}}
- meal_type: 餐食类型
"""

    def _extract_task_restrictions(self, task: str) -> List[str]:
        restrictions: List[str] = []
        for match in re.findall(r"(?:不想吃|不吃|不喜欢|不想要|不要|避免)([^，。！？,.；;、\s\"“”'‘’]{1,16})", task):
            item = re.sub(r"(怎么办|怎么.*|可以吗|行吗|替换.*|代替.*|换.*)$", "", match).strip()
            if item:
                restrictions.append(f"不吃{item}")
        for match in re.findall(r"对([^，。！？,.；;、\s\"“”'‘’]{1,12})过敏", task):
            item = match.strip()
            if item:
                restrictions.append(f"{item}过敏")
        return restrictions

    def _extract_meal_type(self, task: str) -> Optional[str]:
        for meal_type in ("早餐", "午餐", "晚餐", "加餐"):
            if meal_type in task:
                return meal_type
        return None

    def _generate_recipe(self, constraints: RecipeConstraints) -> Recipe:
        prompt = self._build_prompt(constraints)
        last_content = ""
        clients = [self.llm]
        if CONFIG.llm.strong_model_name != CONFIG.llm.fast_model_name:
            clients.append(self.fallback_llm)
        for client in clients:
            response = client.invoke(
                prompt,
                method_name="_generate_recipe",
                metadata={"meal_type": constraints.meal_type},
            )
            last_content = response.content if isinstance(response.content, str) else str(response.content)
            data = extract_json(last_content)
            if data:
                try:
                    return Recipe.from_llm(data)
                except Exception:
                    continue
        raise ValueError(f"Failed to parse recipe after 3 attempts. Last response: {last_content[:300]}")

    async def _agenerate_recipe(self, constraints: RecipeConstraints) -> Recipe:
        prompt = self._build_prompt(constraints)
        last_content = ""
        clients = [self.llm]
        if CONFIG.llm.strong_model_name != CONFIG.llm.fast_model_name:
            clients.append(self.fallback_llm)
        for client in clients:
            response = await client.ainvoke(
                prompt,
                method_name="_generate_recipe",
                metadata={"meal_type": constraints.meal_type},
            )
            last_content = response.content if isinstance(response.content, str) else str(response.content)
            data = extract_json(last_content)
            if data:
                try:
                    return Recipe.from_llm(data)
                except Exception:
                    continue
        raise ValueError(f"Failed to parse recipe after 3 attempts. Last response: {last_content[:300]}")
