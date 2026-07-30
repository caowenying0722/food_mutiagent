"""Tests for nutrition analyzer fallback behavior."""

from src.agents.nutrition_analyzer import NutritionAnalyzerAgent


def test_unclear_food_query_uses_conversation_fallback():
    analyzer = NutritionAnalyzerAgent()

    result = analyzer.invoke("细化", {"conversation_history": "", "user_profile": ""})

    assert result.success is True
    assert result.data["food_name"] == "对话"
    assert "未识别到明确食物" not in result.data["analysis"]
