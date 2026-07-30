"""Text2SQL generator - generates SQL from analysis results."""

from __future__ import annotations

import re
from typing import Any, Dict

from src.config import CONFIG
from src.llm import LLMClient
from src.tools.text2sql.analyzer import SQLAnalysisResult


class Text2SQLGenerator:
    """Generates SQL queries from analysis results."""

    SCHEMA_CONTEXT = """
    Table: foods
    Columns:
      - id: INTEGER PRIMARY KEY AUTOINCREMENT
      - name: VARCHAR(255) NOT NULL
      - calories: REAL - calories per 100g
      - protein: REAL - protein in grams
      - carbs: REAL - carbohydrates in grams
      - fat: REAL - fat in grams
      - fiber: REAL - fiber in grams
      - sugar: REAL - sugar in grams
      - sodium: REAL - sodium in mg
      - category: VARCHAR(100) - food category

    View: nutrition_data
      - food_id
      - calories
      - protein
      - carbs
      - fat
      - fiber
    """

    def __init__(self):
        self.llm = LLMClient(
            "text2sql",
            model_name=CONFIG.llm.fast_model_name,
            temperature=0.0,
            max_tokens=240,
        )

    def _build_prompt(self, analysis: SQLAnalysisResult, context: Dict[str, Any] | None = None) -> str:
        return f"""基于分析结果生成SQLite查询。

表结构:{self.SCHEMA_CONTEXT}

分析结果:
- entities: {analysis.entities}
- filters: {analysis.filters}
- aggregations: {analysis.aggregations}
- order_by: {analysis.order_by}
- limit: {analysis.limit}
- reasoning: {analysis.reasoning}

上下文: {context or {}}

规则:
1. 文本匹配使用 LIKE（SQLite不支持ILIKE）
2. 必须包含 LIMIT 子句
3. 适当使用聚合函数 (SUM, AVG, COUNT)
4. 只返回SQL语句，不要用markdown代码块包裹，不要解释

示例输出:
SELECT name, calories, protein, carbs, fat, fiber
FROM foods
WHERE category LIKE '%蛋白质%'
ORDER BY calories DESC
LIMIT 10;
"""

    def _normalize_sql(self, content: str) -> str:
        sql = content.strip()
        match = re.search(r"```(?:sql)?\s*\n?(.*?)\n?```", sql, re.DOTALL)
        if match:
            sql = match.group(1).strip()
        if sql.endswith(";"):
            sql = sql[:-1]
        return sql

    def generate(self, analysis: SQLAnalysisResult, context: Dict[str, Any] | None = None) -> str:
        heuristic_sql = self._build_heuristic_sql(analysis)
        if heuristic_sql is not None:
            return heuristic_sql
        response = self.llm.invoke(
            self._build_prompt(analysis, context),
            method_name="generate_sql",
            metadata={"entities": analysis.entities},
        )
        if isinstance(response.content, str):
            return self._normalize_sql(response.content)
        return "SELECT name, calories, protein, carbs, fat, fiber FROM foods LIMIT 10"

    async def agenerate(self, analysis: SQLAnalysisResult, context: Dict[str, Any] | None = None) -> str:
        heuristic_sql = self._build_heuristic_sql(analysis)
        if heuristic_sql is not None:
            return heuristic_sql
        response = await self.llm.ainvoke(
            self._build_prompt(analysis, context),
            method_name="generate_sql",
            metadata={"entities": analysis.entities},
        )
        if isinstance(response.content, str):
            return self._normalize_sql(response.content)
        return "SELECT name, calories, protein, carbs, fat, fiber FROM foods LIMIT 10"

    def _build_heuristic_sql(self, analysis: SQLAnalysisResult) -> str | None:
        if not analysis.reasoning.startswith("Heuristic"):
            return None

        clauses: list[str] = []
        entity_clauses: list[str] = []
        for entity in analysis.entities:
            escaped = entity.replace("'", "''")
            entity_clauses.append(f"name LIKE '%{escaped}%'")

        if entity_clauses:
            if len(entity_clauses) == 1:
                clauses.append(entity_clauses[0])
            else:
                clauses.append("(" + " OR ".join(entity_clauses) + ")")

        for key, value in analysis.filters.items():
            if key.endswith("_gt"):
                field = key[:-3]
                clauses.append(f"{field} > {value}")
            elif key.endswith("_lt"):
                field = key[:-3]
                clauses.append(f"{field} < {value}")

        where_clause = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        order_clause = f" ORDER BY {', '.join(analysis.order_by)}" if analysis.order_by else ""
        limit = max(1, analysis.limit or 10)
        return (
            "SELECT name, calories, protein, carbs, fat, fiber "
            f"FROM foods {where_clause}{order_clause} LIMIT {limit}"
        ).strip()
