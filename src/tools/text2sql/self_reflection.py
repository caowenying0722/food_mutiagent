"""Self-reflection module for Text2SQL fault tolerance."""

from langchain_openai import ChatOpenAI
from src.config import CONFIG


class SelfReflection:
    """Handles self-reflection and SQL rewriting for fault tolerance."""

    def __init__(self):
        self.llm = ChatOpenAI(
            model=CONFIG.llm.model_name,
            api_key=CONFIG.llm.api_key,
            base_url=CONFIG.llm.base_url,
            temperature=CONFIG.llm.temperature,
        )

    def rewrite_with_fuzzy_matching(self, sql: str, error: str) -> str:
        """Rewrite SQL with fuzzy matching (LIKE/ILIKE) when strict matching fails."""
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
        """Rewrite SQL for broader search when initial results are too narrow."""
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
        """Execute SQL rewrite via LLM."""
        import re
        response = self.llm.invoke(prompt)
        content = response.content

        if isinstance(content, str):
            sql = content.strip()
            # Strip markdown code fences
            m = re.search(r'```(?:sql)?\s*\n?(.*?)\n?```', sql, re.DOTALL)
            if m:
                sql = m.group(1).strip()
            if sql.endswith(";"):
                sql = sql[:-1]
            return sql

        return "SELECT * FROM foods LIMIT 10;"