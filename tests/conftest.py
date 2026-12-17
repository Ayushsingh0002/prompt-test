"""Shared pytest fixtures and test helpers for the prompt-test suite."""

from __future__ import annotations

from pathlib import Path

import pytest

from prompt_test.types import (
    BaseProvider,
    BudgetConfig,
    CacheConfig,
    PromptRequest,
    PromptResponse,
    PromptTestConfig,
    TokenUsage,
)

pytest_plugins = ["pytester"]


class StubProvider(BaseProvider):
    """Minimal concrete BaseProvider for testing ABC behavior."""

    name = "stub"

    def __init__(self, reply: str = "stub response") -> None:
        self.reply = reply
        self.closed = False
        self.requests: list[PromptRequest] = []

    def generate(self, request: PromptRequest) -> PromptResponse:
        self.requests.append(request)
        return PromptResponse(
            content=self.reply,
            model=request.model,
            provider=self.name,
            usage=TokenUsage(prompt_tokens=5, completion_tokens=3),
            latency_ms=1.5,
            cost_usd=0.0,
        )

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def stub_provider() -> StubProvider:
    """Return a minimal concrete BaseProvider."""
    return StubProvider()


@pytest.fixture
def sample_usage() -> TokenUsage:
    """Return a sample TokenUsage instance."""
    return TokenUsage(prompt_tokens=10, completion_tokens=20)


@pytest.fixture
def sample_request() -> PromptRequest:
    """Return a sample deterministic PromptRequest."""
    return PromptRequest(
        prompt="Classify this ticket as billing or technical.",
        system="Respond with valid JSON.",
        model="mock:echo",
        provider="mock",
        temperature=0.0,
    )


@pytest.fixture
def sample_response(sample_usage: TokenUsage) -> PromptResponse:
    """Return a sample PromptResponse."""
    return PromptResponse(
        content='{"category": "billing", "confidence": 0.95}',
        model="mock:echo",
        provider="mock",
        usage=sample_usage,
        latency_ms=12.5,
        cost_usd=0.0001,
        finish_reason="stop",
    )


@pytest.fixture
def sample_config(tmp_path: Path) -> PromptTestConfig:
    """Return a PromptTestConfig isolated to tmp_path."""
    return PromptTestConfig(
        default_model="mock:echo",
        snapshot_dir=tmp_path / "snapshots",
        cache=CacheConfig(enabled=True, directory=tmp_path / "cache"),
        budget=BudgetConfig(max_session_usd=1.0, max_test_usd=0.1),
    )
