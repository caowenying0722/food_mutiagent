"""Self-reflection module for Text2SQL fault tolerance."""

from __future__ import annotations

import re

from src.config import CONFIG
from src.llm import LLMClient


class SelfReflection:
    """Handles self-reflection and SQL rewriting for fault tolerance."""

    def __init__(self):
        self.llm = LLMClient(
            "text2sql",
            model_name=CONFIG.llm.fast_model_name,
            temperature=0.0,
            max_tokens=240,
        )

    def rewrite_with_fuzzy_matching(self, sql: str, error: str) -> str:
        prompt = f"""The following SQLite query failed or returned empty results:

SQL: {sql}
Error: {error}

Rewrite the SQL with fuzzy matching (SQLite dialect):
1. Replace exact matches (=) with LIKE for text fields
2. Use partial matching patterns like '%keyword%'
3. Make WHERE clause conditions more lenient
4. If searching for food names, try both exact and partial matches
5. Remove strict filters that might be too narrow

Return ONLY the rewritten SQL query without markdown code blocks.
"""
        return self._rewrite_sql(prompt)

    def rewrite_for_broader_search(self, sql: str, original_query: str) -> str:
        prompt = f"""The following SQLite query returned results but they may not be optimal:

SQL: {sql}
Original query: {original_query}

Rewrite the SQL to:
1. Use more inclusive filters
2. Expand search terms
3. Remove overly restrictive conditions
4. Add related terms to search

Return ONLY the rewritten SQL query without markdown code blocks.
"""
        return self._rewrite_sql(prompt)

    def _rewrite_sql(self, prompt: str) -> str:
        response = self.llm.invoke(prompt, method_name="self_reflection", metadata={})
        content = response.content
        if isinstance(content, str):
            sql = content.strip()
            match = re.search(r"```(?:sql)?\s*\n?(.*?)\n?```", sql, re.DOTALL)
            if match:
                sql = match.group(1).strip()
            if sql.endswith(";"):
                sql = sql[:-1]
            return sql
        return "SELECT name, calories, protein, carbs, fat, fiber FROM foods LIMIT 10"
