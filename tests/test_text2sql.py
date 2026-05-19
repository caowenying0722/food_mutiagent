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
