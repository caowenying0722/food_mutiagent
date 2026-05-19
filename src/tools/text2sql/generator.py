"""Text2SQL generator - generates SQL from analysis results."""

from typing import Dict, Any
from langchain_openai import ChatOpenAI
from src.config import CONFIG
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
    """

    def __init__(self):
        self.llm = ChatOpenAI(
            model=CONFIG.llm.model_name,
            api_key=CONFIG.llm.api_key,
            base_url=CONFIG.llm.base_url,
            temperature=CONFIG.llm.temperature,
        )

    def generate(self, analysis: SQLAnalysisResult, context: Dict[str, Any] = None) -> str:
        """Generate SQL from analysis result."""
        prompt = f"""基于分析结果生成SQLite查询。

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
        response = self.llm.invoke(prompt)
        content = response.content

        if isinstance(content, str):
            sql = content.strip()
            # Strip markdown code fences
            import re
            m = re.search(r'```(?:sql)?\s*\n?(.*?)\n?```', sql, re.DOTALL)
            if m:
                sql = m.group(1).strip()
            if sql.endswith(";"):
                sql = sql[:-1]
            return sql

        return "SELECT * FROM foods LIMIT 10;"