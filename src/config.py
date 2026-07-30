"""Layered configuration for the Nutrition Assistant."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Optional

from pydantic import AliasChoices, BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic_settings.sources import DotEnvSettingsSource, YamlConfigSettingsSource

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _current_env() -> str:
    return os.getenv("NUTRITION_ENV", "dev").strip().lower() or "dev"


def _detect_llm_provider() -> str:
    explicit_provider = os.getenv("LLM__PROVIDER")
    if explicit_provider:
        return explicit_provider.strip().lower()
    if any(os.getenv(name) for name in ("ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "ANTHROPIC_MODEL")):
        return "anthropic"
    return "openai"


class FilteredDotEnvSettingsSource(DotEnvSettingsSource):
    """Loads non-sensitive values from dotenv files."""

    _SENSITIVE_KEYS = {
        "LLM__API_KEY",
        "OPENAI_API_KEY",
        "DEEPSEEK_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "DATABASE__PASSWORD",
        "POSTGRES_PASSWORD",
        "REDIS__PASSWORD",
        "LANGFUSE__PUBLIC_KEY",
        "LANGFUSE__SECRET_KEY",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
    }

    def __call__(self) -> dict[str, object]:
        values = super().__call__()
        return {
            key: value
            for key, value in values.items()
            if str(key).upper() not in self._SENSITIVE_KEYS
        }


class DatabaseSettings(BaseModel):
    db_type: Literal["sqlite", "postgresql"] = "sqlite"
    sqlite_path: str = "nutrition.db"
    host: str = "localhost"
    port: int = 5432
    database: str = "nutrition_db"
    user: str = "postgres"
    password: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("DATABASE__PASSWORD", "POSTGRES_PASSWORD"),
    )
    pool_size: int = 5
    max_overflow: int = 10


class MilvusSettings(BaseModel):
    enabled: bool = True
    use_lite: bool = True  # Embedded milvus-lite, no external server needed
    lite_db_path: str = "data/milvus_lite.db"
    host: str = "localhost"  # Only used when use_lite=False
    port: int = 19530


class RedisSettings(BaseModel):
    host: str = "localhost"
    port: int = 6379
    db: int = 0
    password: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("REDIS__PASSWORD", "REDIS_PASSWORD"),
    )
    socket_timeout: int = 2


class LLMSettings(BaseModel):
    provider: Literal["openai", "anthropic"] = Field(
        default_factory=_detect_llm_provider,
        validation_alias=AliasChoices("LLM__PROVIDER"),
    )
    model_name: str = Field(
        default="deepseek-chat",
        validation_alias=AliasChoices("LLM__MODEL_NAME", "LLM_MODEL", "ANTHROPIC_MODEL"),
    )
    fast_model_name: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("LLM__FAST_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL"),
    )
    balanced_model_name: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("LLM__BALANCED_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL"),
    )
    strong_model_name: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("LLM__STRONG_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL"),
    )
    api_key: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices(
            "LLM__API_KEY",
            "DEEPSEEK_API_KEY",
            "OPENAI_API_KEY",
            "ANTHROPIC_AUTH_TOKEN",
        ),
    )
    base_url: str = Field(
        default="https://api.deepseek.com",
        validation_alias=AliasChoices("LLM__BASE_URL", "LLM_BASE_URL", "ANTHROPIC_BASE_URL"),
    )
    temperature: float = 0.7
    request_timeout: int = 60
    max_retries: int = 3
    mock_mode: bool = False


class LangfuseSettings(BaseModel):
    enabled: bool = Field(default=True, validation_alias=AliasChoices("LANGFUSE__ENABLED", "LANGFUSE_ENABLED"))
    public_key: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("LANGFUSE__PUBLIC_KEY", "LANGFUSE_PUBLIC_KEY"),
    )
    secret_key: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("LANGFUSE__SECRET_KEY", "LANGFUSE_SECRET_KEY"),
    )
    host: str = Field(
        default="https://cloud.langfuse.com",
        validation_alias=AliasChoices("LANGFUSE__HOST", "LANGFUSE_HOST", "LANGFUSE_BASE_URL"),
    )


class MemorySettings(BaseModel):
    short_term_window: int = 10
    long_term_summary_enabled: bool = True


class SecurityContentFilterSettings(BaseModel):
    enabled: bool = True
    max_input_chars: int = 2000


class SecuritySettings(BaseModel):
    content_filter: SecurityContentFilterSettings = SecurityContentFilterSettings()


class LoggingSettings(BaseModel):
    level: str = "INFO"
    file_level: str = "INFO"
    log_dir: str = "logs"
    retention_days: int = 7
    json_filename: str = "nutrition.jsonl"


class CacheSettings(BaseModel):
    enabled: bool = True
    backend: Literal["auto", "redis", "memory"] = "auto"
    max_entries: int = 512


class CircuitBreakerSettings(BaseModel):
    failure_threshold: int = 5
    recovery_timeout_seconds: int = 60
    half_open_max_calls: int = 1


class OrchestratorSettings(BaseModel):
    backend: Literal["sync", "async"] = "async"
    max_concurrency: int = 5
    synthesis_max_tokens: int = 2400
    degrade_message: str = (
        "抱歉，服务暂时繁忙，请稍后再试。您可以先告诉我您的需求，我会尽快为您处理。"
    )


class ManagementSettings(BaseModel):
    enabled: bool = True
    host: str = "0.0.0.0"
    port: int = 9090


class SessionSettings(BaseModel):
    backend: Literal["auto", "redis", "memory"] = "auto"
    ttl_days: int = 7
    max_messages: int = 20


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_nested_delimiter="__",
        env_file=None,
        extra="ignore",
        case_sensitive=False,
    )

    environment: str = Field(
        default_factory=_current_env,
        validation_alias=AliasChoices("NUTRITION_ENV"),
    )
    database: DatabaseSettings = DatabaseSettings()
    milvus: MilvusSettings = MilvusSettings()
    redis: RedisSettings = RedisSettings()
    llm: LLMSettings = LLMSettings()
    langfuse: LangfuseSettings = LangfuseSettings()
    memory: MemorySettings = MemorySettings()
    security: SecuritySettings = SecuritySettings()
    logging: LoggingSettings = LoggingSettings()
    cache: CacheSettings = CacheSettings()
    circuit_breaker: CircuitBreakerSettings = CircuitBreakerSettings()
    orchestrator: OrchestratorSettings = OrchestratorSettings()
    management: ManagementSettings = ManagementSettings()
    session: SessionSettings = SessionSettings()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings,
        env_settings,
        dotenv_settings,
        file_secret_settings,
    ):
        env_name = _current_env()
        env_file = PROJECT_ROOT / f".env.{env_name}"
        legacy_env_file = PROJECT_ROOT / ".env"
        yaml_file = PROJECT_ROOT / "config" / "default.yaml"

        return (
            env_settings,
            FilteredDotEnvSettingsSource(
                settings_cls,
                env_file=env_file,
                env_file_encoding="utf-8",
                case_sensitive=False,
                env_nested_delimiter="__",
            ),
            FilteredDotEnvSettingsSource(
                settings_cls,
                env_file=legacy_env_file,
                env_file_encoding="utf-8",
                case_sensitive=False,
                env_nested_delimiter="__",
            ),
            YamlConfigSettingsSource(
                settings_cls,
                yaml_file=yaml_file,
                yaml_file_encoding="utf-8",
            ),
            init_settings,
            file_secret_settings,
        )


def get_settings() -> Settings:
    settings = Settings()
    llm_updates: dict[str, object] = {}
    langfuse_updates: dict[str, object] = {}

    provider = os.getenv("LLM__PROVIDER")
    if provider:
        llm_updates["provider"] = provider.strip().lower()

    anthropic_model = (
        os.getenv("ANTHROPIC_MODEL")
        or os.getenv("ANTHROPIC_DEFAULT_SONNET_MODEL")
        or os.getenv("ANTHROPIC_DEFAULT_OPUS_MODEL")
        or os.getenv("ANTHROPIC_DEFAULT_HAIKU_MODEL")
    )
    if settings.llm.provider == "anthropic":
        if anthropic_model:
            llm_updates["model_name"] = anthropic_model
        if os.getenv("ANTHROPIC_DEFAULT_HAIKU_MODEL"):
            llm_updates["fast_model_name"] = os.getenv("ANTHROPIC_DEFAULT_HAIKU_MODEL")
        if os.getenv("ANTHROPIC_DEFAULT_SONNET_MODEL"):
            llm_updates["balanced_model_name"] = os.getenv("ANTHROPIC_DEFAULT_SONNET_MODEL")
        if os.getenv("ANTHROPIC_DEFAULT_OPUS_MODEL"):
            llm_updates["strong_model_name"] = os.getenv("ANTHROPIC_DEFAULT_OPUS_MODEL")
        if os.getenv("ANTHROPIC_BASE_URL"):
            llm_updates["base_url"] = os.getenv("ANTHROPIC_BASE_URL")
        if os.getenv("ANTHROPIC_AUTH_TOKEN"):
            llm_updates["api_key"] = os.getenv("ANTHROPIC_AUTH_TOKEN")
    else:
        if os.getenv("LLM__MODEL_NAME") or os.getenv("LLM_MODEL"):
            llm_updates["model_name"] = os.getenv("LLM__MODEL_NAME") or os.getenv("LLM_MODEL")
        if os.getenv("LLM__BASE_URL") or os.getenv("LLM_BASE_URL"):
            llm_updates["base_url"] = os.getenv("LLM__BASE_URL") or os.getenv("LLM_BASE_URL")
        if os.getenv("LLM__API_KEY") or os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY"):
            llm_updates["api_key"] = (
                os.getenv("LLM__API_KEY")
                or os.getenv("DEEPSEEK_API_KEY")
                or os.getenv("OPENAI_API_KEY")
            )
        if os.getenv("LLM__FAST_MODEL"):
            llm_updates["fast_model_name"] = os.getenv("LLM__FAST_MODEL")
        if os.getenv("LLM__BALANCED_MODEL"):
            llm_updates["balanced_model_name"] = os.getenv("LLM__BALANCED_MODEL")
        if os.getenv("LLM__STRONG_MODEL"):
            llm_updates["strong_model_name"] = os.getenv("LLM__STRONG_MODEL")

    if llm_updates:
        settings.llm = settings.llm.model_copy(update=llm_updates)

    if os.getenv("LANGFUSE__ENABLED") or os.getenv("LANGFUSE_ENABLED"):
        raw_enabled = os.getenv("LANGFUSE__ENABLED") or os.getenv("LANGFUSE_ENABLED") or "true"
        langfuse_updates["enabled"] = raw_enabled.strip().lower() not in {"0", "false", "no", "off"}
    if os.getenv("LANGFUSE__PUBLIC_KEY") or os.getenv("LANGFUSE_PUBLIC_KEY"):
        langfuse_updates["public_key"] = os.getenv("LANGFUSE__PUBLIC_KEY") or os.getenv("LANGFUSE_PUBLIC_KEY")
    if os.getenv("LANGFUSE__SECRET_KEY") or os.getenv("LANGFUSE_SECRET_KEY"):
        langfuse_updates["secret_key"] = os.getenv("LANGFUSE__SECRET_KEY") or os.getenv("LANGFUSE_SECRET_KEY")
    if os.getenv("LANGFUSE__HOST") or os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL"):
        langfuse_updates["host"] = (
            os.getenv("LANGFUSE__HOST")
            or os.getenv("LANGFUSE_HOST")
            or os.getenv("LANGFUSE_BASE_URL")
        )

    if langfuse_updates:
        settings.langfuse = settings.langfuse.model_copy(update=langfuse_updates)

    if not settings.llm.fast_model_name:
        settings.llm = settings.llm.model_copy(update={"fast_model_name": settings.llm.model_name})
    if not settings.llm.balanced_model_name:
        settings.llm = settings.llm.model_copy(update={"balanced_model_name": settings.llm.model_name})
    if not settings.llm.strong_model_name:
        settings.llm = settings.llm.model_copy(update={"strong_model_name": settings.llm.model_name})

    return settings


CONFIG = get_settings()


def reload_config() -> Settings:
    global CONFIG
    CONFIG = get_settings()
    return CONFIG
