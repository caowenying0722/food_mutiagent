"""Text2SQL analyzer - analyzes user questions to extract entities and conditions."""

from typing import List, Dict, Any
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from src.config import CONFIG
from src.utils import extract_json


class SQLAnalysisResult(BaseModel):
    entities: List[str]
    filters: Dict[str, Any]
    aggregations: List[str] = []
    order_by: List[str] = []
    limit: int = 10
    reasoning: str


class Text2SQLAnalyzer:
    """Analyzes user natural language questions for SQL generation."""

    def __init__(self):
        self.llm = ChatOpenAI(
            model=CONFIG.llm.model_name,
            api_key=CONFIG.llm.api_key,
            base_url=CONFIG.llm.base_url,
            temperature=CONFIG.llm.temperature,
        )

    def analyze(self, query: str) -> SQLAnalysisResult:
        """Analyze a user query to extract SQL-relevant information."""
        prompt = f"""分析以下关于营养/食物的用户问题，提取SQL查询所需的组件。

问题: {query}

数据库结构:
- foods(id, name, calories, protein, carbs, fat, fiber, sugar, sodium, category)
- nutritional_targets(id, user_id, target_calories, target_protein, target_carbs, target_fat, target_fiber)
- user_restrictions(id, user_id, restriction_type, restriction_value, severity)

提取:
1. entities: 提到的食物名称或类别
2. filters: 条件 (如 category=value, calories_gt=N, protein_lt=N)
3. aggregations: 聚合函数 (sum, avg, count)
4. order_by: 排序字段
5. limit: 返回数量

以JSON格式回复:
- entities: 字符串列表
- filters: 字段:值的字典
- aggregations: 聚合函数列表
- order_by: 排序字段列表
- limit: 整数 (默认10)
- reasoning: 简要说明
"""
        response = self.llm.invoke(prompt)
        content = response.content

        data = extract_json(content) if isinstance(content, str) else None
        if data:
            return SQLAnalysisResult(**data)

        return SQLAnalysisResult(
            entities=[],
            filters={},
            reasoning="Fallback analysis"
        )