"""Recipe Generator Agent."""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from src.config import CONFIG
from src.agents.base import BaseAgent, AgentResponse
from src.utils import extract_json


class RecipeIngredient(BaseModel):
    name: str
    quantity: str
    unit: str

    @classmethod
    def from_llm(cls, data: dict) -> "RecipeIngredient":
        """Create from LLM output, coercing int/float quantities to string."""
        data = dict(data)
        data["name"] = str(data.get("name", ""))
        data["quantity"] = str(data.get("quantity", ""))
        data["unit"] = str(data.get("unit", ""))
        return cls(**data)


class RecipeConstraints(BaseModel):
    calories_target: Optional[float] = None
    protein_target: Optional[float] = None
    carbs_target: Optional[float] = None
    fat_target: Optional[float] = None
    restrictions: List[str] = []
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
        """Create a Recipe from LLM output, coercing types as needed."""
        data = dict(data)
        data["name"] = str(data.get("name", ""))
        data["description"] = str(data.get("description", ""))
        data["meal_type"] = str(data.get("meal_type", ""))
        # Coerce ingredients
        raw_ingredients = data.get("ingredients", [])
        if not isinstance(raw_ingredients, list):
            raw_ingredients = []
        data["ingredients"] = [RecipeIngredient.from_llm(i) for i in raw_ingredients]
        # Coerce instructions
        raw_instructions = data.get("instructions", [])
        if isinstance(raw_instructions, str):
            raw_instructions = [raw_instructions]
        if not isinstance(raw_instructions, list):
            raw_instructions = []
        data["instructions"] = [str(s) for s in raw_instructions]
        # Coerce nutritional_info
        raw_nutrition = data.get("nutritional_info", {})
        if not isinstance(raw_nutrition, dict):
            raw_nutrition = {}
        data["nutritional_info"] = {str(k): float(v) for k, v in raw_nutrition.items()}
        return cls(**data)


class RecipeGeneratorAgent(BaseAgent):
    """Generates recipes based on nutritional constraints."""

    def __init__(self):
        super().__init__(
            name="recipe_generator",
            description="Generates recipes based on nutritional constraints"
        )
        self.llm = ChatOpenAI(
            model=CONFIG.llm.model_name,
            api_key=CONFIG.llm.api_key,
            base_url=CONFIG.llm.base_url,
            temperature=CONFIG.llm.temperature,
        )

    def invoke(self, task: str, context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        """Generate a recipe based on constraints."""
        try:
            constraints = self._parse_constraints(task, context or {})
            recipe = self._generate_recipe(constraints, context or {})
            return AgentResponse(
                success=True,
                data=recipe.model_dump()
            )
        except Exception as e:
            return AgentResponse(
                success=False,
                error=str(e)
            )

    def _parse_constraints(self, task: str, context: Dict[str, Any]) -> RecipeConstraints:
        """Parse constraints from task and context."""
        return RecipeConstraints(
            calories_target=context.get("calories_target"),
            protein_target=context.get("protein_target"),
            carbs_target=context.get("carbs_target"),
            fat_target=context.get("fat_target"),
            restrictions=context.get("restrictions", []),
            meal_type=context.get("meal_type"),
        )

    def _generate_recipe(self, constraints: RecipeConstraints, context: Dict[str, Any]) -> Recipe:
        """Generate recipe using LLM."""
        import logging
        logger = logging.getLogger(__name__)

        restrictions_str = ", ".join(constraints.restrictions) if constraints.restrictions else "none"

        prompt = f"""根据以下约束条件生成一份食谱:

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

        # Try up to 3 times in case LLM returns malformed JSON
        last_content = ""
        for attempt in range(3):
            response = self.llm.invoke(prompt)
            content = response.content if isinstance(response.content, str) else str(response.content)
            last_content = content

            data = extract_json(content)
            if data:
                try:
                    return Recipe.from_llm(data)
                except Exception as e:
                    logger.warning("Recipe.from_llm attempt %d failed: %s", attempt + 1, e)

        raise ValueError(f"Failed to parse recipe after 3 attempts. Last response: {last_content[:300]}")