"""Text2SQL analyzer - extracts entities and filters from user questions."""

from __future__ import annotations

import re
from typing import Any, Dict, List

from pydantic import BaseModel, Field

from src.cache import get_cache
from src.config import CONFIG
from src.database.connection import SAMPLE_FOODS
from src.llm import LLMClient
from src.logging_config import get_logger
from src.utils import extract_json

logger = get_logger("nutrition.text2sql.analyzer")


class SQLAnalysisResult(BaseModel):
    entities: List[str] = Field(default_factory=list)
    filters: Dict[str, Any] = Field(default_factory=dict)
    aggregations: List[str] = Field(default_factory=list)
    order_by: List[str] = Field(default_factory=list)
    limit: int = 10
    reasoning: str


class Text2SQLAnalyzer:
    """Analyzes user natural language questions for SQL generation."""

    def __init__(self):
        self.llm = LLMClient(
            "text2sql",
            model_name=CONFIG.llm.fast_model_name,
            temperature=0.0,
            max_tokens=280,
        )
        self.cache = get_cache()
        self.known_foods = [food[0] for food in SAMPLE_FOODS]

    def _build_prompt(self, query: str) -> str:
        return f"""分析以下关于营养/食物的用户问题，提取SQL查询所需的组件。

问题: {query}

数据库结构:
- foods(id, name, calories, protein, carbs, fat, fiber, sugar, sodium, category)
- nutrition_data(food_id, calories, protein, carbs, fat, fiber)
- user_long_term_memory(id, user_id, memory_type, content, summary)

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

    def analyze(self, query: str) -> SQLAnalysisResult:
        cache_key = self.cache.build_key("text2sql_analyzer", query)
        cached = self.cache.get(cache_key)
        if cached:
            logger.debug(
                "Text2SQL analyzer cache hit",
                extra={"payload": {"cache_key": cache_key, "estimated_saved_ms": 300}},
            )
            return SQLAnalysisResult(**cached)

        heuristic = self._heuristic_analyze(query)
        if heuristic is not None:
            self.cache.set(cache_key, heuristic.model_dump(), ttl_seconds=30 * 60)
            return heuristic

        response = self.llm.invoke(
            self._build_prompt(query),
            method_name="analyze",
            metadata={"query": query},
        )
        data = extract_json(response.content)
        if data:
            result = SQLAnalysisResult(**data)
            self.cache.set(cache_key, result.model_dump(), ttl_seconds=30 * 60)
            return result
        return SQLAnalysisResult(entities=[], filters={}, reasoning="Fallback analysis")

    async def aanalyze(self, query: str) -> SQLAnalysisResult:
        cache_key = self.cache.build_key("text2sql_analyzer", query)
        cached = self.cache.get(cache_key)
        if cached:
            logger.debug(
                "Text2SQL analyzer cache hit",
                extra={"payload": {"cache_key": cache_key, "estimated_saved_ms": 300}},
            )
            return SQLAnalysisResult(**cached)

        heuristic = self._heuristic_analyze(query)
        if heuristic is not None:
            self.cache.set(cache_key, heuristic.model_dump(), ttl_seconds=30 * 60)
            return heuristic

        response = await self.llm.ainvoke(
            self._build_prompt(query),
            method_name="analyze",
            metadata={"query": query},
        )
        data = extract_json(response.content)
        if data:
            result = SQLAnalysisResult(**data)
            self.cache.set(cache_key, result.model_dump(), ttl_seconds=30 * 60)
            return result
        return SQLAnalysisResult(entities=[], filters={}, reasoning="Fallback analysis")

    def _heuristic_analyze(self, query: str) -> SQLAnalysisResult | None:
        entities = [food for food in self.known_foods if food in query]
        filters: Dict[str, Any] = {}
        order_by: List[str] = []

        nutrient_patterns = {
            "protein": "蛋白质",
            "calories": "热量",
            "carbs": "碳水",
            "fat": "脂肪",
            "fiber": "膳食纤维",
        }
        for field, label in nutrient_patterns.items():
            gt_match = re.search(rf"{label}.*?(高于|超过|大于)\s*(\d+(?:\.\d+)?)", query)
            lt_match = re.search(rf"{label}.*?(低于|少于|小于)\s*(\d+(?:\.\d+)?)", query)
            if gt_match:
                filters[f"{field}_gt"] = float(gt_match.group(2))
                order_by.append(f"{field} DESC")
            if lt_match:
                filters[f"{field}_lt"] = float(lt_match.group(2))
                order_by.append(f"{field} ASC")

        if entities:
            limit = 1 if any(marker in query for marker in ("多少", "几", "是多少")) else min(10, len(entities))
            return SQLAnalysisResult(
                entities=entities,
                filters=filters,
                aggregations=[],
                order_by=order_by,
                limit=limit,
                reasoning="Heuristic food entity extraction",
            )

        if filters:
            return SQLAnalysisResult(
                entities=[],
                filters=filters,
                aggregations=[],
                order_by=order_by,
                limit=10,
                reasoning="Heuristic nutrition filter extraction",
            )

        if any(keyword in query for keyword in ("热量", "蛋白质", "碳水", "脂肪", "营养", "膳食纤维")):
            return SQLAnalysisResult(
                entities=[],
                filters={},
                aggregations=[],
                order_by=[],
                limit=10,
                reasoning="Heuristic nutrition query without exact entity",
            )

        return None
