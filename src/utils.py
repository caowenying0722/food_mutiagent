"""Shared utilities."""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Optional


def extract_json(content: str) -> Optional[Any]:
    """Extract JSON payload from LLM response, supporting dicts and arrays."""
    if not isinstance(content, str):
        return None

    code_block = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", content, re.DOTALL)
    if code_block:
        content = code_block.group(1)

    candidates = [
        re.search(r"\{.*\}", content, re.DOTALL),
        re.search(r"\[.*\]", content, re.DOTALL),
    ]
    for match in candidates:
        if not match:
            continue
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            continue

    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return None


def truncate_text(text: str, limit: int = 200) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def estimate_token_count(text: str) -> int:
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def sha256_short(value: str, length: int = 16) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]
