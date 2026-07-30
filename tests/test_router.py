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

    def test_chitchat_heuristic_path(self, router):
        """Test that obvious chitchat bypasses slow LLM classification."""
        result = router.invoke("你好")
        assert result.success is True
        assert result.data["intent_type"] == "chitchat"

    def test_weight_anxiety_help_request_is_handled(self, router):
        """Weight-management help should not fall into low-confidence fallback."""
        result = router.invoke("我的体重200斤了，特别焦虑，你有好方法能帮我吗")
        assert result.success is True
        assert result.needs_human_input is False
        assert result.data["intent_type"] == "complex"
        assert result.data["confidence"] >= 0.7

    def test_food_substitution_help_request_is_complex(self, router):
        result = router.invoke("我不想吃米饭怎么办")
        assert result.success is True
        assert result.needs_human_input is False
        assert result.data["intent_type"] == "complex"

    def test_general_fat_loss_principles_are_guidance(self, router):
        result = router.invoke("给我几条通用的减脂基本原则")
        assert result.success is True
        assert result.needs_human_input is False
        assert result.data["intent_type"] == "guidance"

    def test_recent_question_recall_is_chitchat(self, router):
        result = router.invoke("我刚刚问了什么？")
        assert result.success is True
        assert result.needs_human_input is False
        assert result.data["intent_type"] == "chitchat"

    def test_generic_weekly_plan_requires_goal_and_preferences(self, router):
        result = router.invoke("制定一周计划")
        assert result.success is True
        assert result.needs_human_input is True
        assert "目标（如减脂、增肌或控糖）" in result.data["missing_params"]
        assert "饮食偏好或限制" in result.data["missing_params"]
