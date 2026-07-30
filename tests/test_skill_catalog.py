from src.skills import SkillCatalog


def test_skill_catalog_discovers_markdown_skills(tmp_path):
    skill_file = tmp_path / "meal_planning.md"
    skill_file.write_text(
        """---
name: meal_planning
description: Generate weekly meal plans.
tags: nutrition, planning
---

# Meal Planning

Use this skill to create balanced plans.
""",
        encoding="utf-8",
    )

    catalog = SkillCatalog([tmp_path])
    specs = catalog.discover()

    assert len(specs) == 1
    assert specs[0].name == "meal_planning"
    assert specs[0].description == "Generate weekly meal plans."
    assert specs[0].tags == ("nutrition", "planning")
    assert "meal_planning" in catalog.render_catalog()
    assert "Use this skill" in catalog.load("meal_planning")


def test_skill_catalog_selects_relevant_skill(tmp_path):
    (tmp_path / "recipe.md").write_text(
        "# recipe_generation\n\nGenerate recipes from dietary restrictions.",
        encoding="utf-8",
    )
    (tmp_path / "memory.md").write_text(
        "# memory_consolidation\n\nMerge duplicate long-term memory.",
        encoding="utf-8",
    )

    catalog = SkillCatalog([tmp_path])
    selected = catalog.select("用户有饮食限制，需要生成 recipe")

    assert selected
    assert selected[0].name == "recipe_generation"
