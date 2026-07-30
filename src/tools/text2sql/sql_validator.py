"""Validation and parameterization for LLM-generated SQL."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import sqlparse

ALLOWED_TABLES = {"foods", "nutrition_data", "user_long_term_memory"}
DISALLOWED_KEYWORDS = {"insert", "update", "delete", "drop", "alter", "create", "truncate", "replace"}


@dataclass
class SQLValidationResult:
    valid: bool
    reason: str | None = None
    normalized_sql: str = ""
    tables: set[str] = field(default_factory=set)


@dataclass
class ParameterizedSQL:
    sql: str
    params: dict[str, object]


def validate_sql(sql: str) -> SQLValidationResult:
    raw_sql = (sql or "").strip()
    normalized_sql = raw_sql.rstrip(";").strip()
    if not normalized_sql:
        return SQLValidationResult(valid=False, reason="SQL is empty")
    if "--" in normalized_sql or "/*" in normalized_sql or "*/" in normalized_sql:
        return SQLValidationResult(valid=False, reason="SQL comments are not allowed")
    if ";" in normalized_sql:
        return SQLValidationResult(valid=False, reason="Multiple statements are not allowed")

    statements = sqlparse.parse(normalized_sql)
    if len(statements) != 1:
        return SQLValidationResult(valid=False, reason="Only one SQL statement is allowed")
    statement = statements[0]
    if statement.get_type().upper() != "SELECT":
        return SQLValidationResult(valid=False, reason="Only SELECT statements are allowed")

    lowered = normalized_sql.lower()
    for keyword in DISALLOWED_KEYWORDS:
        if re.search(rf"\b{keyword}\b", lowered):
            return SQLValidationResult(valid=False, reason=f"Disallowed keyword detected: {keyword}")

    tables = set(re.findall(r"\b(?:from|join)\s+([a-zA-Z_][\w]*)", lowered))
    if not tables:
        return SQLValidationResult(valid=False, reason="No table found in SQL")
    if not tables.issubset(ALLOWED_TABLES):
        return SQLValidationResult(
            valid=False,
            reason=f"Table not in allowlist: {', '.join(sorted(tables - ALLOWED_TABLES))}",
        )

    return SQLValidationResult(valid=True, normalized_sql=normalized_sql, tables=tables)


def parameterize_sql(sql: str) -> ParameterizedSQL:
    params: dict[str, object] = {}
    counter = 0

    def replace_strings(match: re.Match[str]) -> str:
        nonlocal counter
        key = f"param_{counter}"
        params[key] = match.group(1)
        counter += 1
        return f":{key}"

    parameterized_sql = re.sub(r"'([^']*)'", replace_strings, sql)

    def replace_numeric(match: re.Match[str]) -> str:
        nonlocal counter
        key = f"param_{counter}"
        raw_value = match.group("value")
        params[key] = float(raw_value) if "." in raw_value else int(raw_value)
        counter += 1
        return f"{match.group('prefix')} :{key}"

    parameterized_sql = re.sub(
        r"(?P<prefix>>=|<=|=|>|<)\s*(?P<value>\d+(?:\.\d+)?)",
        replace_numeric,
        parameterized_sql,
    )
    return ParameterizedSQL(sql=parameterized_sql, params=params)
