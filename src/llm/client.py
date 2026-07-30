"""Unified LLM client with retries, tracing, metrics and circuit breaker support."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Iterator, Optional

from src.config import CONFIG
from src.llm.circuit_breaker import CircuitBreakerOpenError, get_llm_circuit_breaker
from src.llm.mock import MockChatModel
from src.llm.retry import llm_ainvoke_with_retry, llm_invoke_with_retry
from src.logging_config import get_logger
from src.metrics import record_llm_call
from src.security.content_filter import get_content_filter
from src.tracing import safe_update_observation, trace_span
from src.utils import estimate_token_count

try:
    from langchain_openai import ChatOpenAI
except ImportError:  # pragma: no cover - dependency should exist in runtime
    ChatOpenAI = None

try:
    from langchain_anthropic import ChatAnthropic
except ImportError:  # pragma: no cover - dependency should exist in runtime
    ChatAnthropic = None


@dataclass
class LLMMessage:
    content: str
    usage: dict[str, int] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


class LLMClient:
    def __init__(
        self,
        agent_name: str,
        *,
        temperature: Optional[float] = None,
        model_name: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ):
        self.agent_name = agent_name
        self.temperature = CONFIG.llm.temperature if temperature is None else temperature
        self.model_name = model_name or CONFIG.llm.model_name
        self.max_tokens = max_tokens
        self.logger = get_logger(f"nutrition.{agent_name}")
        self._circuit_breaker = get_llm_circuit_breaker()
        self._sync_model = self._build_model(streaming=False)
        self._stream_model = self._build_model(streaming=True)
        self._content_filter = get_content_filter()

    def _use_mock(self) -> bool:
        provider_missing = (
            ChatOpenAI is None if CONFIG.llm.provider == "openai" else ChatAnthropic is None
        )
        return CONFIG.llm.mock_mode or not CONFIG.llm.api_key or provider_missing

    def _build_model(self, *, streaming: bool):
        if self._use_mock():
            return MockChatModel(streaming=streaming)
        if CONFIG.llm.provider == "anthropic":
            kwargs: dict[str, Any] = {}
            if self.max_tokens is not None:
                kwargs["max_tokens_to_sample"] = self.max_tokens
            return ChatAnthropic(
                model_name=self.model_name,
                api_key=CONFIG.llm.api_key,
                base_url=CONFIG.llm.base_url,
                temperature=self.temperature,
                timeout=CONFIG.llm.request_timeout,
                max_retries=0,
                streaming=streaming,
                **kwargs,
            )
        kwargs = {}
        if self.max_tokens is not None:
            kwargs["max_tokens"] = self.max_tokens
        return ChatOpenAI(
            model=self.model_name,
            api_key=CONFIG.llm.api_key,
            base_url=CONFIG.llm.base_url,
            temperature=self.temperature,
            request_timeout=CONFIG.llm.request_timeout,
            streaming=streaming,
            **kwargs,
        )

    def invoke(
        self,
        prompt: str,
        *,
        method_name: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> LLMMessage:
        start_time = time.perf_counter()
        with trace_span(
            name=f"{self.agent_name}.{method_name}",
            as_type="generation",
            input_data={"prompt": prompt},
            metadata=metadata,
            model=self.model_name if not self._use_mock() else "mock-nutrition-model",
            model_parameters={"temperature": self.temperature},
        ) as observation:
            self._circuit_breaker.before_call()
            try:
                raw = llm_invoke_with_retry(
                    self._sync_model,
                    prompt,
                    max_retries=CONFIG.llm.max_retries,
                    method="invoke",
                    agent_name=self.agent_name,
                    method_name=method_name,
                )
                message = self._normalize_message(raw)
                filtered_content, rule = self._content_filter.filter_output(message.content)
                if rule:
                    message.content = filtered_content
                self._circuit_breaker.record_success()
                safe_update_observation(
                    observation,
                    output={"content": message.content},
                    usage_details=message.usage,
                    metadata={
                        **(metadata or {}),
                        "latency_ms": int((time.perf_counter() - start_time) * 1000),
                    },
                )
                record_llm_call(self.agent_name, "success", message.usage)
                return message
            except Exception as exc:
                self._circuit_breaker.record_failure(exc)
                safe_update_observation(
                    observation,
                    level="ERROR",
                    status_message=str(exc),
                    metadata={"exception_type": type(exc).__name__},
                )
                record_llm_call(self.agent_name, "error")
                raise

    async def ainvoke(
        self,
        prompt: str,
        *,
        method_name: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> LLMMessage:
        start_time = time.perf_counter()
        with trace_span(
            name=f"{self.agent_name}.{method_name}",
            as_type="generation",
            input_data={"prompt": prompt},
            metadata=metadata,
            model=self.model_name if not self._use_mock() else "mock-nutrition-model",
            model_parameters={"temperature": self.temperature},
        ) as observation:
            self._circuit_breaker.before_call()
            try:
                raw = await llm_ainvoke_with_retry(
                    self._sync_model,
                    prompt,
                    max_retries=CONFIG.llm.max_retries,
                    method="ainvoke",
                    agent_name=self.agent_name,
                    method_name=method_name,
                )
                message = self._normalize_message(raw)
                filtered_content, rule = self._content_filter.filter_output(message.content)
                if rule:
                    message.content = filtered_content
                self._circuit_breaker.record_success()
                safe_update_observation(
                    observation,
                    output={"content": message.content},
                    usage_details=message.usage,
                    metadata={
                        **(metadata or {}),
                        "latency_ms": int((time.perf_counter() - start_time) * 1000),
                    },
                )
                record_llm_call(self.agent_name, "success", message.usage)
                return message
            except Exception as exc:
                self._circuit_breaker.record_failure(exc)
                safe_update_observation(
                    observation,
                    level="ERROR",
                    status_message=str(exc),
                    metadata={"exception_type": type(exc).__name__},
                )
                record_llm_call(self.agent_name, "error")
                raise

    def stream(
        self,
        prompt: str,
        *,
        method_name: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Iterator[str]:
        with trace_span(
            name=f"{self.agent_name}.{method_name}",
            as_type="generation",
            input_data={"prompt": prompt},
            metadata=metadata,
            model=self.model_name if not self._use_mock() else "mock-nutrition-model",
            model_parameters={"temperature": self.temperature},
        ) as observation:
            self._circuit_breaker.before_call()
            chunks: list[str] = []
            try:
                for chunk in self._stream_model.stream(prompt):
                    text = self._extract_text_content(getattr(chunk, "content", chunk))
                    if text:
                        chunks.append(text)
                        yield text
                full_text = "".join(chunks)
                filtered_text, rule = self._content_filter.filter_output(full_text)
                if rule:
                    full_text = filtered_text
                usage = self._estimate_usage(prompt, full_text)
                self._circuit_breaker.record_success()
                safe_update_observation(observation, output={"content": full_text}, usage_details=usage)
                record_llm_call(self.agent_name, "success", usage)
            except Exception as exc:
                self._circuit_breaker.record_failure(exc)
                safe_update_observation(
                    observation,
                    level="ERROR",
                    status_message=str(exc),
                    metadata={"exception_type": type(exc).__name__},
                )
                record_llm_call(self.agent_name, "error")
                raise

    async def astream(
        self,
        prompt: str,
        *,
        method_name: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> AsyncIterator[str]:
        with trace_span(
            name=f"{self.agent_name}.{method_name}",
            as_type="generation",
            input_data={"prompt": prompt},
            metadata=metadata,
            model=self.model_name if not self._use_mock() else "mock-nutrition-model",
            model_parameters={"temperature": self.temperature},
        ) as observation:
            self._circuit_breaker.before_call()
            chunks: list[str] = []
            try:
                async for chunk in self._stream_model.astream(prompt):
                    text = self._extract_text_content(getattr(chunk, "content", chunk))
                    if text:
                        chunks.append(text)
                        yield text
                full_text = "".join(chunks)
                filtered_text, rule = self._content_filter.filter_output(full_text)
                if rule:
                    full_text = filtered_text
                usage = self._estimate_usage(prompt, full_text)
                self._circuit_breaker.record_success()
                safe_update_observation(observation, output={"content": full_text}, usage_details=usage)
                record_llm_call(self.agent_name, "success", usage)
            except Exception as exc:
                self._circuit_breaker.record_failure(exc)
                safe_update_observation(
                    observation,
                    level="ERROR",
                    status_message=str(exc),
                    metadata={"exception_type": type(exc).__name__},
                )
                record_llm_call(self.agent_name, "error")
                raise

    def _normalize_message(self, raw: Any) -> LLMMessage:
        content = self._extract_text_content(getattr(raw, "content", raw))
        usage_metadata = getattr(raw, "usage_metadata", None) or {}
        usage = {
            "input_tokens": int(usage_metadata.get("input_tokens", estimate_token_count(str(raw)))),
            "output_tokens": int(usage_metadata.get("output_tokens", estimate_token_count(content))),
            "total_tokens": int(
                usage_metadata.get(
                    "total_tokens",
                    usage_metadata.get("input_tokens", estimate_token_count(str(raw)))
                    + usage_metadata.get("output_tokens", estimate_token_count(content)),
                )
            ),
        }
        return LLMMessage(content=content.strip(), usage=usage, metadata={})

    def _estimate_usage(self, prompt: str, response: str) -> dict[str, int]:
        input_tokens = estimate_token_count(prompt)
        output_tokens = estimate_token_count(response)
        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        }

    def _extract_text_content(self, raw_content: Any) -> str:
        if isinstance(raw_content, str):
            return raw_content
        if isinstance(raw_content, list):
            parts: list[str] = []
            for item in raw_content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    text = item.get("text")
                    if text:
                        parts.append(str(text))
                else:
                    text = getattr(item, "text", None)
                    if text:
                        parts.append(str(text))
            return "".join(parts)
        return str(raw_content)
