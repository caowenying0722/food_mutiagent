"""Tests for planner templates and fast paths."""

from src.agents.planner import Planner


def test_weekly_plan_uses_template():
    planner = Planner()
    result = planner.invoke("制定一周减脂计划")
    assert result.success is True
    tasks = result.data["tasks"]
    assert len(tasks) == 2
    assert {task["agent_name"] for task in tasks} == {"text2sql", "recipe_generator"}


def test_recipe_request_uses_single_recipe_task():
    planner = Planner()
    result = planner.invoke("给我一个减脂食谱")
    assert result.success is True
    tasks = result.data["tasks"]
    assert len(tasks) == 1
    assert tasks[0]["agent_name"] == "recipe_generator"


def test_weight_management_plan_uses_template():
    planner = Planner()
    query = "我23岁，女生，体重110斤，身高168cm，想两个月减到100斤，平时只走路，没有忌口，两个月减10斤，帮我规划减脂计划"

    result = planner.invoke(query)

    assert result.success is True
    assert result.needs_human_input is False
    tasks = result.data["tasks"]
    assert len(tasks) == 2
    assert [task["agent_name"] for task in tasks] == ["text2sql", "recipe_generator"]
    assert "无法理解" not in str(result.model_dump())


def test_food_substitution_followup_uses_template():
    planner = Planner()
    result = planner.invoke("用户追问：我不想吃米饭怎么办。请给出食材替换建议")
    assert result.success is True
    tasks = result.data["tasks"]
    assert len(tasks) == 1
    assert tasks[0]["agent_name"] == "recipe_generator"
    assert "替换" in tasks[0]["name"]
