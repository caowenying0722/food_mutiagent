"""Tests for provider selection helpers."""

from src.config import _detect_llm_provider
from src.llm.client import LLMClient


def test_detect_llm_provider_prefers_anthropic_when_env_present(monkeypatch):
    monkeypatch.delenv("LLM__PROVIDER", raising=False)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://api.deepseek.com/anthropic")
    assert _detect_llm_provider() == "anthropic"


def test_extract_text_content_handles_anthropic_blocks():
    client = LLMClient("test-provider")
    content = client._extract_text_content(
        [
            {"type": "text", "text": "你好"},
            {"type": "text", "text": "，世界"},
        ]
    )
    assert content == "你好，世界"
