"""Tests for recipe constraint extraction."""

from src.agents.recipe_generator import RecipeGeneratorAgent


def test_recipe_constraints_extract_rice_avoidance():
    generator = RecipeGeneratorAgent()

    constraints = generator._parse_constraints("我不想吃米饭怎么办，帮我换个减脂午餐", {})

    assert "不吃米饭" in constraints.restrictions
    assert constraints.meal_type == "午餐"
