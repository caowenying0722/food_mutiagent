"""Long-term memory for user preferences and history."""

from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, List, Optional

from pydantic import BaseModel
from sqlalchemy import text

from src.config import CONFIG
from src.database.connection import get_engine
from src.llm import LLMClient
from src.logging_config import get_logger
from src.tools.memory.short_term import ShortTermMemory
from src.utils import extract_json

logger = get_logger("nutrition.memory.long_term")


class MemorySummary(BaseModel):
    """Structured memory summary."""

    user_id: str
    preference_type: str
    content: str
    confidence: float
    extracted_at: str


class LongTermMemory:
    """Long-term memory management."""

    def __init__(self, user_id: str = "default"):
        self.user_id = user_id
        self.llm = LLMClient(
            "memory",
            model_name=CONFIG.llm.fast_model_name,
            temperature=0.2,
            max_tokens=500,
        )
        self.engine = get_engine()

    def generate_summary(self, short_term_memory: ShortTermMemory) -> List[MemorySummary]:
        messages = short_term_memory.get_recent()
        if not messages:
            return []

        conversation_text = "\n".join(f"{message.role}: {message.content}" for message in messages)
        prompt = f"""分析以下对话，提取用户的一切有价值信息，包括个人信息、饮食偏好、限制和目标。

对话内容:
{conversation_text}

用户ID: {self.user_id}

提取以下信息:
- preference_type 可选值:
  * "personal": 个人信息（名字、年龄、性别、职业等）
  * "taste": 口味偏好（喜欢/不喜欢什么食物）
  * "dietary": 饮食模式（如素食、低碳水、高蛋白等）
  * "goal": 健康目标（减脂、增肌、保持体重等）
  * "restriction": 饮食限制（过敏、忌口等）
- content: 具体描述（中文）
- confidence: 0.0-1.0
- extracted_at: 当前时间 ISO 格式字符串

以JSON数组格式回复，每项包含字段: user_id, preference_type, content, confidence, extracted_at
"""
        response = self.llm.invoke(
            prompt,
            method_name="generate_summary",
            metadata={"user_id": self.user_id},
        )
        data = extract_json(response.content)
        if isinstance(data, list):
            try:
                normalized = []
                for item in data:
                    payload = dict(item)
                    payload["user_id"] = self.user_id
                    normalized.append(MemorySummary(**payload))
                return normalized
            except Exception:
                return []
        return []

    def store_summary(self, summary: MemorySummary) -> Dict[str, Any]:
        try:
            with self.engine.connect() as conn:
                summary_json = json.dumps(
                    {"confidence": summary.confidence, "extracted_at": summary.extracted_at},
                    ensure_ascii=False,
                )
                result = conn.execute(
                    text(
                        """
                        INSERT INTO user_long_term_memory
                        (user_id, memory_type, content, summary)
                        VALUES (:user_id, :memory_type, :content, :summary)
                        """
                    ),
                    {
                        "user_id": summary.user_id,
                        "memory_type": summary.preference_type,
                        "content": summary.content,
                        "summary": summary_json,
                    },
                )
                conn.commit()
                return {"success": True, "stored": result.rowcount}
        except Exception as exc:
            logger.warning(
                "Failed to store memory summary",
                extra={"payload": {"error": str(exc), "user_id": self.user_id}},
            )
            return {"success": False, "error": str(exc)}

    def store_summaries(self, summaries: List[MemorySummary]) -> Dict[str, Any]:
        stored_count = 0
        for summary in summaries:
            result = self.store_summary(summary)
            if result.get("success"):
                stored_count += 1
        return {"success": True, "stored_count": stored_count}

    def recall(
        self,
        query: str,
        memory_types: Optional[List[str]] = None,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        try:
            candidate_limit = max(top_k * 5, top_k)
            with self.engine.connect() as conn:
                if memory_types:
                    placeholders = ", ".join(f":type_{index}" for index in range(len(memory_types)))
                    stmt = text(
                        f"""
                        SELECT id, user_id, memory_type, content, summary, created_at
                        FROM user_long_term_memory
                        WHERE user_id = :user_id AND memory_type IN ({placeholders})
                        ORDER BY created_at DESC
                        LIMIT :candidate_limit
                        """
                    )
                    params: Dict[str, Any] = {"user_id": self.user_id, "candidate_limit": candidate_limit}
                    params.update({f"type_{index}": value for index, value in enumerate(memory_types)})
                else:
                    stmt = text(
                        """
                        SELECT id, user_id, memory_type, content, summary, created_at
                        FROM user_long_term_memory
                        WHERE user_id = :user_id
                        ORDER BY created_at DESC
                        LIMIT :candidate_limit
                        """
                    )
                    params = {"user_id": self.user_id, "candidate_limit": candidate_limit}
                result = conn.execute(stmt, params)
                memories = [row._asdict() for row in result.fetchall()]
            for memory in memories:
                memory["relevance_score"] = self._score_memory(query, memory)
            memories.sort(key=lambda item: item.get("relevance_score", 0.0), reverse=True)
            return memories[:top_k]
        except Exception:
            return []

    def clear_user_memory(self) -> Dict[str, Any]:
        try:
            with self.engine.connect() as conn:
                result = conn.execute(
                    text("DELETE FROM user_long_term_memory WHERE user_id = :user_id"),
                    {"user_id": self.user_id},
                )
                conn.commit()
                return {"success": True, "deleted_count": result.rowcount}
        except Exception as exc:
            return {"success": False, "error": str(exc)}

    def consolidate(self, memory_types: Optional[List[str]] = None) -> Dict[str, Any]:
        """Deduplicate exact normalized memories for a user.

        This intentionally avoids fuzzy merging because health preferences can
        look similar while meaning different things.
        """
        try:
            memories = self.recall("", memory_types=memory_types, top_k=500)
            seen: set[tuple[str, str]] = set()
            duplicate_ids: List[Any] = []
            for memory in memories:
                key = (
                    str(memory.get("memory_type", "")),
                    self._normalize_memory_content(str(memory.get("content", ""))),
                )
                if not key[1]:
                    continue
                if key in seen:
                    duplicate_ids.append(memory.get("id"))
                else:
                    seen.add(key)

            deleted_count = 0
            with self.engine.connect() as conn:
                for memory_id in duplicate_ids:
                    if memory_id is None:
                        continue
                    result = conn.execute(
                        text(
                            """
                            DELETE FROM user_long_term_memory
                            WHERE user_id = :user_id AND id = :id
                            """
                        ),
                        {"user_id": self.user_id, "id": memory_id},
                    )
                    deleted_count += result.rowcount or 0
                conn.commit()
            return {"success": True, "deleted_count": deleted_count, "kept_count": len(seen)}
        except Exception as exc:
            return {"success": False, "error": str(exc)}

    def _score_memory(self, query: str, memory: Dict[str, Any]) -> float:
        query = query.strip()
        if not query:
            return 0.0

        content = f"{memory.get('memory_type', '')} {memory.get('content', '')} {memory.get('summary', '')}"
        query_tokens = self._memory_tokens(query)
        content_tokens = self._memory_tokens(content)
        if not query_tokens or not content_tokens:
            return 0.0

        overlap = query_tokens & content_tokens
        if not overlap:
            return 0.0
        return len(overlap) / math.sqrt(len(query_tokens) * len(content_tokens))

    def _memory_tokens(self, text_value: str) -> set[str]:
        normalized = text_value.lower()
        words = set(re.findall(r"[a-z0-9_]+", normalized))
        chinese_chars = {
            char for char in normalized
            if "\u4e00" <= char <= "\u9fff"
        }
        return words | chinese_chars

    def _normalize_memory_content(self, content: str) -> str:
        return re.sub(r"\s+", "", content.strip().lower())
