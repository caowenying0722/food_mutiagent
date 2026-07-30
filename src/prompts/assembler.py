"""Composable prompt assembly for the nutrition agent harness."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List


@dataclass(frozen=True)
class PromptSection:
    """One named section in a runtime prompt."""

    title: str
    content: str
    required: bool = True

    def render(self) -> str:
        content = self.content.strip()
        if not content and not self.required:
            return ""
        return f"{self.title}\n{content}".strip()


class PromptAssembler:
    """Build prompts from ordered runtime sections."""

    def __init__(self, sections: Iterable[PromptSection] = ()):
        self._sections: List[PromptSection] = list(sections)

    def add(self, title: str, content: str, *, required: bool = True) -> "PromptAssembler":
        self._sections.append(PromptSection(title=title, content=content, required=required))
        return self

    def build(self) -> str:
        rendered = [section.render() for section in self._sections]
        return "\n\n".join(section for section in rendered if section)

    @classmethod
    def for_synthesis(
        cls,
        *,
        query: str,
        collected_info: str,
        substitution_guidance: str = "",
    ) -> "PromptAssembler":
        guardrails = (
            '严格遵守:\n'
            '- 不要用列表或编号列出"任务1、任务2"\n'
            "- 像普通人对话一样组织内容\n"
            '- 只引用上面"系统收集到的相关信息"中真实存在的数据，不要编造任何食谱名称、食物数据、卡路里数值或用户个人信息\n'
            '- 不要把系统生成的菜谱、食材建议或数据库结果说成是“用户提供的”“你刚才说的”，除非用户问题里明确提到了它\n'
            '- 如果某个信息在上面的数据中不存在，不要声称"系统里有"或"数据库显示"\n'
            "- 如果信息不全，诚实告诉用户你需要更多信息，而不是编造填补\n"
            f"- 保持回复在500字以内{substitution_guidance}"
        )
        return (
            cls()
            .add("身份", "你是一个营养助手。")
            .add("用户的问题是：", f'"{query}"')
            .add("以下是系统收集到的相关信息：", collected_info or "无具体结果")
            .add("请根据以上信息，用中文给用户一个自然、连贯、友好的回复。", guardrails)
        )
