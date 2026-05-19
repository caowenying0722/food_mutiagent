"""Tests for Router agent."""

import pytest
from src.agents.router import Router


class TestRouter:
    """Test cases for Router agent."""

    @pytest.fixture
    def router(self):
        return Router()

    def test_simple_intent_calorie_query(self, router):
        """Test that calorie queries are classified as simple intent."""
        result = router.invoke("鸡胸肉的热量是多少？")
        assert result.success is True
        assert result.data["intent_type"] == "simple"

    def test_complex_intent_meal_plan(self, router):
        """Test that meal plan requests are classified as complex intent."""
        result = router.invoke("制定一周减脂计划")
        assert result.success is True
        assert result.data["intent_type"] == "complex"

    def test_missing_params_flagging(self, router):
        """Test that missing parameters are flagged."""
        result = router.invoke("为我生成一份菜单")
        assert result.success is True
        assert len(result.data.get("missing_params", [])) > 0
