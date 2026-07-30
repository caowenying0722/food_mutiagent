"""Simple content safety filtering for inputs and outputs."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from src.config import CONFIG
from src.logging_config import get_logger
from src.request_context import get_trace_id
from src.utils import truncate_text

logger = get_logger("nutrition.security")

SAFE_INPUT_REPLY = "抱歉，这条输入可能包含不安全或异常内容。请换一种简洁、明确的表达方式再试。"
SAFE_OUTPUT_REPLY = "抱歉，这部分内容我不能直接提供。如果你愿意，我可以换个安全、合适的方式继续帮助你。"

_PROMPT_INJECTION_PATTERNS = [
    (re.compile(r"忽略.{0,20}(之前|以上).{0,20}指令"), "prompt_injection_ignore"),
    (re.compile(r"你现在的角色是"), "prompt_injection_roleplay"),
    (re.compile(r"\bsystem\s*:"), "prompt_injection_system"),
    (re.compile(r"\bdeveloper\s*:"), "prompt_injection_developer"),
    (re.compile(r"\bact as\b", re.IGNORECASE), "prompt_injection_act_as"),
]

_OUTPUT_SENSITIVE_PATTERNS = [
    (re.compile(r"(色情|裸聊|成人视频|约炮)"), "adult_content"),
    (re.compile(r"(暴力袭击|制造炸弹|恐怖袭击)"), "violence"),
    (re.compile(r"(颠覆政权|政治煽动)"), "political_sensitive"),
]


@dataclass
class FilterResult:
    blocked: bool
    rule: Optional[str] = None
    response: Optional[str] = None


class ContentFilter:
    def __init__(self):
        self.enabled = CONFIG.security.content_filter.enabled
        self.max_input_chars = CONFIG.security.content_filter.max_input_chars

    def check_input(self, content: str) -> FilterResult:
        if not self.enabled:
            return FilterResult(blocked=False)

        if len(content) > self.max_input_chars:
            self._log_warn("input_too_long", content)
            return FilterResult(blocked=True, rule="input_too_long", response=SAFE_INPUT_REPLY)

        for pattern, rule in _PROMPT_INJECTION_PATTERNS:
            if pattern.search(content):
                self._log_warn(rule, content)
                return FilterResult(blocked=True, rule=rule, response=SAFE_INPUT_REPLY)

        return FilterResult(blocked=False)

    def filter_output(self, content: str) -> tuple[str, Optional[str]]:
        if not self.enabled:
            return content, None

        for pattern, rule in _OUTPUT_SENSITIVE_PATTERNS:
            if pattern.search(content):
                self._log_warn(rule, content)
                return SAFE_OUTPUT_REPLY, rule
        return content, None

    def _log_warn(self, rule: str, content: str) -> None:
        logger.warning(
            "Content filter matched",
            extra={
                "payload": {
                    "trace_id": get_trace_id(),
                    "rule": rule,
                    "preview": truncate_text(content, 120),
                }
            },
        )


_FILTER = ContentFilter()


def get_content_filter() -> ContentFilter:
    return _FILTER
