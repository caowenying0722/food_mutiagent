"""Shared utilities."""

import json
import re
from typing import Any, Dict, Optional


def extract_json(content: str) -> Optional[Dict[str, Any]]:
    """Extract JSON dict from LLM response, handling markdown code blocks and extra text."""
    if not isinstance(content, str):
        return None

    # Strip markdown code blocks: ```json ... ``` or ``` ... ```
    m = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', content, re.DOTALL)
    if m:
        content = m.group(1)

    # Try to find JSON object boundaries
    m = re.search(r'\{.*\}', content, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass

    # Last resort: try the whole content
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return None
