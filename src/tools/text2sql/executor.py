"""Text2SQL executor with validation and self-reflection fault tolerance."""

from __future__ import annotations

import asyncio
from typing import Any, Dict

from sqlalchemy import text

from src.database.connection import get_engine
from src.logging_config import get_logger
from src.tools.text2sql.sql_validator import parameterize_sql, validate_sql

logger = get_logger("nutrition.text2sql.executor")


class Text2SQLExecutor:
    """Executes SQL queries with validation and optional self-reflection retry."""

    def __init__(self):
        self.engine = get_engine()

    def execute(self, sql: str, self_reflect: bool = True, max_retries: int = 3) -> Dict[str, Any]:
        validation = validate_sql(sql)
        if not validation.valid:
            logger.warning(
                "SQL validation rejected query",
                extra={"payload": {"sql": sql, "reason": validation.reason}},
            )
            return {
                "success": True,
                "sql": sql,
                "rows": [],
                "row_count": 0,
                "validation_error": validation.reason,
            }

        attempt = 0
        last_error = None
        last_sql = validation.normalized_sql

        while attempt < max_retries:
            result = self._execute_query(last_sql)
            if result.get("success") and result.get("rows"):
                return result
            if result.get("success") and not result.get("rows") and not self_reflect:
                return result

            last_error = result.get("error") or "Empty result"
            if self_reflect and attempt < max_retries - 1:
                last_sql = self._self_reflect(last_sql, last_error)
                follow_up_validation = validate_sql(last_sql)
                if not follow_up_validation.valid:
                    logger.warning(
                        "Reflected SQL failed validation",
                        extra={"payload": {"sql": last_sql, "reason": follow_up_validation.reason}},
                    )
                    return {
                        "success": True,
                        "sql": last_sql,
                        "rows": [],
                        "row_count": 0,
                        "validation_error": follow_up_validation.reason,
                    }
                last_sql = follow_up_validation.normalized_sql
                attempt += 1
                continue
            return result

        return {"success": False, "error": last_error, "sql": last_sql, "retries": attempt}

    async def aexecute(self, sql: str, self_reflect: bool = True, max_retries: int = 3) -> Dict[str, Any]:
        return await asyncio.to_thread(self.execute, sql, self_reflect, max_retries)

    def _execute_query(self, sql: str) -> Dict[str, Any]:
        try:
            parameterized = parameterize_sql(sql)
            with self.engine.connect() as conn:
                result = conn.execute(text(parameterized.sql), parameterized.params)
                rows = [row._asdict() for row in result.fetchall()]
                return {
                    "success": True,
                    "sql": sql,
                    "parameterized_sql": parameterized.sql,
                    "rows": rows,
                    "row_count": len(rows),
                }
        except Exception as exc:
            return {"success": False, "error": str(exc), "sql": sql}

    def _self_reflect(self, sql: str, error: str) -> str:
        from src.tools.text2sql.self_reflection import SelfReflection

        reflector = SelfReflection()
        return reflector.rewrite_with_fuzzy_matching(sql, error)
