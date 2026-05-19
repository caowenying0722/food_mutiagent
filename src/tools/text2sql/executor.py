"""Text2SQL executor with self-reflection fault tolerance."""

from typing import Dict, Any
from sqlalchemy import text
from src.database.connection import get_engine


class Text2SQLExecutor:
    """Executes SQL queries with self-reflection retry logic."""

    def __init__(self):
        self.engine = get_engine()

    def execute(self, sql: str, self_reflect: bool = True, max_retries: int = 3) -> Dict[str, Any]:
        """Execute SQL with optional self-reflection retry."""
        attempt = 0
        last_error = None
        last_sql = sql

        while attempt < max_retries:
            try:
                result = self._execute_query(last_sql)
                if result.get("rows"):
                    return result
                elif self_reflect and attempt < max_retries - 1:
                    last_sql = self._self_reflect(last_sql, "Empty result")
                    attempt += 1
                else:
                    return result
            except Exception as e:
                last_error = str(e)
                if self_reflect and attempt < max_retries - 1:
                    last_sql = self._self_reflect(last_sql, last_error)
                    attempt += 1
                else:
                    return {"success": False, "error": last_error, "sql": last_sql}

        return {
            "success": False,
            "error": last_error,
            "sql": last_sql,
            "retries": attempt
        }

    def _execute_query(self, sql: str) -> Dict[str, Any]:
        """Execute a single SQL query."""
        try:
            with self.engine.connect() as conn:
                result = conn.execute(text(sql))
                rows = [row._asdict() for row in result.fetchall()]
                return {
                    "success": True,
                    "sql": sql,
                    "rows": rows,
                    "row_count": len(rows)
                }
        except Exception as e:
            return {"success": False, "error": str(e), "sql": sql}

    def _self_reflect(self, sql: str, error: str) -> str:
        """Rewrite SQL with fuzzy matching when strict matching fails."""
        from src.tools.text2sql.self_reflection import SelfReflection

        reflector = SelfReflection()
        return reflector.rewrite_with_fuzzy_matching(sql, error)