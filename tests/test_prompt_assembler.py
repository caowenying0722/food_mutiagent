from src.prompts import PromptAssembler


def test_prompt_assembler_skips_empty_optional_sections():
    prompt = (
        PromptAssembler()
        .add("身份", "你是营养助手")
        .add("空段", "", required=False)
        .add("任务", "回答用户问题")
        .build()
    )

    assert "身份" in prompt
    assert "任务" in prompt
    assert "空段" not in prompt


def test_synthesis_prompt_preserves_runtime_markers():
    prompt = PromptAssembler.for_synthesis(
        query="制定一周减脂计划",
        collected_info="数据库查到: 鸡胸肉",
    ).build()

    assert "用户的问题是：" in prompt
    assert "以下是系统收集到的相关信息：" in prompt
    assert "请根据以上信息，用中文给用户一个自然、连贯、友好的回复。" in prompt
    assert "数据库查到: 鸡胸肉" in prompt
