"""Configuration management for Nutrition Assistant."""

import os
from pathlib import Path
from pydantic import BaseModel
from typing import Optional

# Load .env file if it exists
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")


class DatabaseConfig(BaseModel):
    db_type: str = "sqlite"  # "sqlite" or "postgresql"
    sqlite_path: str = "nutrition.db"
    host: str = "localhost"
    port: int = 5432
    database: str = "nutrition_db"
    user: str = "postgres"
    password: str = "postgres"


class MilvusConfig(BaseModel):
    host: str = "localhost"
    port: int = 19530


class LLMConfig(BaseModel):
    model_name: str = "deepseek-chat"
    api_key: Optional[str] = None
    base_url: str = "https://api.deepseek.com"
    temperature: float = 0.7


class MemoryConfig(BaseModel):
    short_term_window: int = 10
    long_term_summary_enabled: bool = True


class Config(BaseModel):
    database: DatabaseConfig = DatabaseConfig()
    milvus: MilvusConfig = MilvusConfig()
    llm: LLMConfig = LLMConfig()
    memory: MemoryConfig = MemoryConfig()

    @classmethod
    def from_env(cls) -> "Config":
        return cls(
            database=DatabaseConfig(
                db_type=os.getenv("DB_TYPE", "sqlite"),
                sqlite_path=os.getenv("SQLITE_PATH", "nutrition.db"),
                host=os.getenv("POSTGRES_HOST", "localhost"),
                port=int(os.getenv("POSTGRES_PORT", "5432")),
                database=os.getenv("POSTGRES_DB", "nutrition_db"),
                user=os.getenv("POSTGRES_USER", "postgres"),
                password=os.getenv("POSTGRES_PASSWORD", "postgres"),
            ),
            milvus=MilvusConfig(
                host=os.getenv("MILVUS_HOST", "localhost"),
                port=int(os.getenv("MILVUS_PORT", "19530")),
            ),
            llm=LLMConfig(
                model_name=os.getenv("LLM_MODEL", "deepseek-chat"),
                api_key=os.getenv("OPENAI_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or os.getenv("ANTHROPIC_API_KEY"),
                base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
                temperature=0.7,
            ),
            memory=MemoryConfig(
                short_term_window=int(os.getenv("MEMORY_WINDOW", "10")),
            ),
        )


CONFIG = Config.from_env()
PROJECT_ROOT = Path(__file__).parent.parent