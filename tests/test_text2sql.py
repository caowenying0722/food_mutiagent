"""Tests for Text2SQL components."""

import pytest
from src.tools.text2sql.analyzer import Text2SQLAnalyzer, SQLAnalysisResult
from src.tools.text2sql.generator import Text2SQLGenerator


class TestText2SQLAnalyzer:
    """Test cases for Text2SQL analyzer."""

    @pytest.fixture
    def analyzer(self):
        return Text2SQLAnalyzer()

    def test_analyze_food_query(self, analyzer):
        """Test analysis of food query."""
        result = analyzer.analyze("鸡胸肉的营养成分")
        assert isinstance(result.entities, list)
        assert "chicken" in result.entities or "鸡胸肉" in result.entities

    def test_analyze_with_filters(self, analyzer):
        """Test analysis with nutritional filters."""
        result = analyzer.analyze("蛋白质含量高于30g的食物")
        assert any("protein" in k for k in result.filters) or "protein" in result.filters

    def test_analyze_food_query_uses_heuristic(self, analyzer):
        """Test that exact food name queries can be handled by heuristic extraction."""
        result = analyzer.analyze("鸡胸肉的热量是多少？")
        assert "鸡胸肉" in result.entities
        assert result.reasoning.startswith("Heuristic")


class TestText2SQLGenerator:
    """Test cases for Text2SQL generator."""

    @pytest.fixture
    def generator(self):
        return Text2SQLGenerator()

    def test_generate_simple_query(self, generator):
        """Test SQL generation."""
        analysis = SQLAnalysisResult(
            entities=["chicken"],
            filters={},
            reasoning="Test"
        )
        sql = generator.generate(analysis)
        assert "SELECT" in sql.upper()
        assert "foods" in sql.lower()

    def test_generate_heuristic_query(self, generator):
        analysis = SQLAnalysisResult(
            entities=["鸡胸肉"],
            filters={},
            reasoning="Heuristic food entity extraction",
            limit=1,
        )
        sql = generator.generate(analysis)
        assert "LIKE" in sql
        assert "LIMIT 1" in sql.upper()
