"""Long-term memory for user preferences and history."""

from typing import List, Dict, Any, Optional
from datetime import datetime
from pydantic import BaseModel
from sqlalchemy import text
from langchain_openai import ChatOpenAI
from src.config import CONFIG
from src.tools.memory.short_term import ShortTermMemory
from src.utils import extract_json
from src.database.connection import get_engine


class MemorySummary(BaseModel):
    """Structured memory summary."""
    user_id: str
    preference_type: str  # "personal", "taste", "dietary", "goal", "restriction"
    content: str
    confidence: float
    extracted_at: str


class LongTermMemory:
    """Long-term memory management."""

    def __init__(self, user_id: str = "default"):
        self.user_id = user_id
        self.llm = ChatOpenAI(
            model=CONFIG.llm.model_name,
            api_key=CONFIG.llm.api_key,
            base_url=CONFIG.llm.base_url,
            temperature=CONFIG.llm.temperature,
        )
        self.engine = get_engine()

    def generate_summary(
        self,
        short_term_memory: ShortTermMemory
    ) -> List[MemorySummary]:
        """Generate structured summary from conversation history."""
        messages = short_term_memory.get_recent()
        if not messages:
            return []

        conversation_text = "\n".join([
            f"{msg.role}: {msg.content}" for msg in messages
        ])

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
        response = self.llm.invoke(prompt)
        content = response.content

        data = extract_json(content) if isinstance(content, str) else None
        if isinstance(data, list):
            try:
                return [MemorySummary(**item) for item in data]
            except Exception:
                pass

        return []

    def store_summary(self, summary: MemorySummary) -> Dict[str, Any]:
        """Store a memory summary."""
        import json
        try:
            with self.engine.connect() as conn:
                summary_json = json.dumps({
                    "confidence": summary.confidence,
                    "extracted_at": summary.extracted_at
                }, ensure_ascii=False)
                result = conn.execute(
                    text("""
                        INSERT INTO user_long_term_memory
                        (user_id, memory_type, content, summary)
                        VALUES (:user_id, :memory_type, :content, :summary)
                    """),
                    {
                        "user_id": summary.user_id,
                        "memory_type": summary.preference_type,
                        "content": summary.content,
                        "summary": summary_json
                    }
                )
                conn.commit()
                return {"success": True, "stored": result.rowcount}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def store_summaries(self, summaries: List[MemorySummary]) -> Dict[str, Any]:
        """Store multiple memory summaries."""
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
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """Recall relevant memories based on query."""
        try:
            types_filter = ""
            if memory_types:
                type_list = "', '".join(memory_types)
                types_filter = f"AND memory_type IN ('{type_list}')"

            with self.engine.connect() as conn:
                result = conn.execute(
                    text(f"""
                        SELECT id, user_id, memory_type, content, summary, created_at
                        FROM user_long_term_memory
                        WHERE user_id = :user_id {types_filter}
                        ORDER BY created_at DESC
                        LIMIT :top_k
                    """),
                    {"user_id": self.user_id, "top_k": top_k}
                )
                rows = [row._asdict() for row in result.fetchall()]
                return rows
        except Exception:
            return []

    def clear_user_memory(self) -> Dict[str, Any]:
        """Clear all memories for the current user."""
        try:
            with self.engine.connect() as conn:
                result = conn.execute(
                    text("DELETE FROM user_long_term_memory WHERE user_id = :user_id"),
                    {"user_id": self.user_id}
                )
                return {"success": True, "deleted_count": result.rowcount}
        except Exception as e:
            return {"success": False, "error": str(e)}
