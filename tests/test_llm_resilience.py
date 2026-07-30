"""Tests for retry logic and circuit breaker."""

import asyncio

from src.llm.circuit_breaker import CircuitBreaker
from src.llm.retry import llm_ainvoke_with_retry, llm_invoke_with_retry


class FlakySyncLLM:
    def __init__(self):
        self.calls = 0

    def invoke(self, prompt: str):
        self.calls += 1
        if self.calls < 3:
            raise TimeoutError("temporary timeout")
        return prompt.upper()


class FlakyAsyncLLM:
    def __init__(self):
        self.calls = 0

    async def ainvoke(self, prompt: str):
        self.calls += 1
        if self.calls < 2:
            raise TimeoutError("temporary timeout")
        return prompt.upper()


def test_llm_retry_eventually_succeeds():
    llm = FlakySyncLLM()
    result = llm_invoke_with_retry(llm, "hello", max_retries=3, agent_name="test", method_name="invoke")
    assert result == "HELLO"
    assert llm.calls == 3


def test_async_llm_retry_eventually_succeeds():
    llm = FlakyAsyncLLM()
    result = asyncio.run(
        llm_ainvoke_with_retry(llm, "hello", max_retries=2, agent_name="test", method_name="invoke")
    )
    assert result == "HELLO"
    assert llm.calls == 2


def test_circuit_breaker_opens_after_threshold():
    breaker = CircuitBreaker(failure_threshold=2, recovery_timeout_seconds=60, half_open_max_calls=1)
    breaker.record_failure(RuntimeError("first"))
    breaker.record_failure(RuntimeError("second"))
    snapshot = breaker.snapshot()
    assert snapshot["state"] == "open"
