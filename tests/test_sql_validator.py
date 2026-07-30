"""Tests for SQL validation and execution safeguards."""

from src.tools.text2sql.executor import Text2SQLExecutor
from src.tools.text2sql.sql_validator import parameterize_sql, validate_sql


def test_validate_sql_allows_select_from_whitelist():
    result = validate_sql("SELECT name, calories FROM foods WHERE name LIKE '%鸡胸肉%' LIMIT 10")
    assert result.valid is True
    assert "foods" in result.tables


def test_validate_sql_rejects_non_select():
    result = validate_sql("DROP TABLE foods")
    assert result.valid is False
    assert "Only SELECT" in result.reason


def test_validate_sql_rejects_comments_and_multi_statements():
    comment_result = validate_sql("SELECT * FROM foods -- nope")
    multi_result = validate_sql("SELECT * FROM foods; SELECT * FROM user_long_term_memory")
    assert comment_result.valid is False
    assert multi_result.valid is False


def test_parameterize_sql_extracts_literals():
    parameterized = parameterize_sql("SELECT * FROM foods WHERE name LIKE '%鸡胸肉%' AND protein > 30 LIMIT 10")
    assert ":param_0" in parameterized.sql
    assert any(value == "%鸡胸肉%" for value in parameterized.params.values())


def test_executor_returns_empty_result_on_invalid_sql():
    executor = Text2SQLExecutor()
    result = executor.execute("DELETE FROM foods WHERE id = 1")
    assert result["success"] is True
    assert result["rows"] == []
    assert "validation_error" in result
