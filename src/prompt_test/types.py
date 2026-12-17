"""Shared Pydantic v2 models, provider contracts, protocols, and exceptions.

This module defines the stable interface shared across ``core``, ``providers``,
``assertions``, ``snapshots``, ``plugin``, ``reporting``, and ``cli``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from abc import ABC, abstractmethod
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from prompt_test.security import redact_data, redact_text

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PromptTestError(Exception):
    """Base exception for all prompt-test errors."""


class ProviderError(PromptTestError):
    """Raised when an LLM or embedding provider fails."""

    def __init__(
        self,
        message: str,
        *,
        provider: str | None = None,
        status_code: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.retryable = retryable


class ProviderNotFoundError(ProviderError):
    """Raised when a requested provider name is not registered."""


class ProviderConfigError(ProviderError):
    """Raised when a provider is missing required credentials or configuration."""


class ProviderAuthError(ProviderError):
    """Raised when a provider rejects authentication credentials."""


class ProviderTimeoutError(ProviderError):
    """Raised when a provider request exceeds its configured timeout."""


class BudgetExceededError(PromptTestError):
    """Raised when executing a request would exceed the configured USD budget."""

    def __init__(self, message: str, *, spent_usd: float, limit_usd: float) -> None:
        super().__init__(message)
        self.spent_usd = spent_usd
        self.limit_usd = limit_usd


class PromptAssertionError(PromptTestError, AssertionError):
    """Raised when a prompt assertion fails (subclasses AssertionError for pytest)."""

    def __init__(self, message: str, *, result: AssertionResult | None = None) -> None:
        super().__init__(message)
        self.result = result


class SnapshotMismatchError(PromptAssertionError):
    """Raised when a response diverges from its golden snapshot."""

    def __init__(self, message: str, *, diff: SnapshotDiff | None = None) -> None:
        super().__init__(message)
        self.diff = diff


class JudgeParseError(PromptTestError):
    """Raised when an LLM judge returns invalid or schema-noncompliant output."""


class CacheError(PromptTestError):
    """Raised on unrecoverable cache storage errors."""


# ---------------------------------------------------------------------------
# Core LLM Request / Response Models
# ---------------------------------------------------------------------------

MessageRole = Literal["system", "user", "assistant", "tool"]


class Message(BaseModel):
    """A single chat message in a prompt conversation."""

    model_config = ConfigDict(extra="forbid")

    role: MessageRole
    content: str


class TokenUsage(BaseModel):
    """Token consumption reported by a provider."""

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _ensure_total(self) -> TokenUsage:
        if self.total_tokens == 0 and (self.prompt_tokens > 0 or self.completion_tokens > 0):
            self.total_tokens = self.prompt_tokens + self.completion_tokens
        return self

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
        )


class PromptRequest(BaseModel):
    """Canonical provider-agnostic LLM prompt request."""

    model_config = ConfigDict(extra="forbid")

    prompt: str | None = None
    system: str | None = None
    messages: list[Message] = Field(default_factory=list)
    model: str = "default"
    provider: str | None = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    seed: int | None = None
    stop: list[str] = Field(default_factory=list)
    response_format: dict[str, Any] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    trial_index: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _validate_input_present(self) -> PromptRequest:
        if self.prompt is None and not self.messages:
            msg = "Either 'prompt' or non-empty 'messages' must be provided."
            raise ValueError(msg)
        return self

    def to_messages(self) -> list[Message]:
        """Return a normalized message list combining ``system``, ``messages``, and ``prompt``."""
        resolved: list[Message] = []
        if self.system is not None:
            resolved.append(Message(role="system", content=self.system))
        resolved.extend(self.messages)
        if self.prompt is not None:
            resolved.append(Message(role="user", content=self.prompt))
        return resolved

    def cache_key(self, *, provider_name: str | None = None) -> str:
        """Compute a deterministic SHA-256 cache key over generation-affecting fields."""
        effective_provider = provider_name or self.provider or ""
        effective_model = self.model
        if not effective_provider and ":" in effective_model:
            effective_provider, effective_model = effective_model.split(":", 1)

        norm_temp = 0.0 if self.temperature == 0.0 else self.temperature
        norm_top_p = 0.0 if self.top_p == 0.0 else self.top_p

        payload: dict[str, Any] = {
            "provider": effective_provider,
            "model": effective_model,
            "messages": [m.model_dump(mode="json") for m in self.to_messages()],
            "temperature": norm_temp,
            "max_tokens": self.max_tokens,
            "top_p": norm_top_p,
            "seed": self.seed,
            "stop": self.stop,
            "response_format": self.response_format,
            # Salt stochastic trials so trial 0..N-1 don't collapse to one cached sample
            "trial_index": self.trial_index if norm_temp > 0.0 else 0,
        }
        canonical = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            default=str,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class PromptResponse(BaseModel):
    """Canonical provider-agnostic LLM prompt response."""

    model_config = ConfigDict(extra="forbid")

    content: str
    model: str
    provider: str
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float = Field(default=0.0, ge=0.0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    cached: bool = False
    finish_reason: str | None = None
    raw_metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    def redacted(self) -> PromptResponse:
        """Return a copy of this response with secrets redacted from text and metadata."""
        return self.model_copy(
            update={
                "content": redact_text(self.content),
                "raw_metadata": redact_data(self.raw_metadata),
            }
        )


# ---------------------------------------------------------------------------
# Assertions, Judge, Snapshots, Trials & Run Summary
# ---------------------------------------------------------------------------


class AssertionResult(BaseModel):
    """Structured outcome of a single prompt assertion."""

    model_config = ConfigDict(extra="forbid")

    name: str
    passed: bool
    score: float | None = None
    threshold: float | None = None
    message: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class JudgeRubric(BaseModel):
    """Configuration for an ``llm_judge`` evaluation."""

    model_config = ConfigDict(extra="forbid")

    criteria: str = Field(min_length=1)
    min_score: float = Field(default=0.7, ge=0.0, le=1.0)
    judge_model: str | None = None
    examples: list[dict[str, Any]] = Field(default_factory=list)


class JudgeVerdict(BaseModel):
    """Strict schema validated against raw JSON returned by an LLM judge."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    reasoning: str = Field(min_length=1)


class SnapshotRecord(BaseModel):
    """Persisted golden snapshot for a prompt test."""

    model_config = ConfigDict(extra="forbid")

    test_id: str
    content: str
    model: str
    provider: str
    content_hash: str
    embedding: list[float] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class SnapshotDiff(BaseModel):
    """Comparison result between an actual response and a golden snapshot."""

    model_config = ConfigDict(extra="forbid")

    test_id: str
    matched: bool
    expected: str | None = None
    actual: str
    unified_diff: str = ""
    semantic_score: float | None = None
    is_new: bool = False


class TrialOutcome(BaseModel):
    """Outcome of one trial execution inside a multi-trial prompt test."""

    model_config = ConfigDict(extra="forbid")

    trial_index: int = Field(ge=0)
    passed: bool
    assertions: list[AssertionResult] = Field(default_factory=list)
    error: str | None = None
    cost_usd: float = Field(default=0.0, ge=0.0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    cached: bool = False
    response_preview: str = ""


class TrialResult(BaseModel):
    """Aggregated result across N trials for a single pytest test item."""

    model_config = ConfigDict(extra="forbid")

    test_id: str
    total_trials: int = Field(ge=1)
    passed_trials: int = Field(ge=0)
    min_pass: int = Field(ge=1)
    passed: bool
    pass_rate: float = Field(ge=0.0, le=1.0)
    outcomes: list[TrialOutcome] = Field(default_factory=list)
    total_cost_usd: float = Field(default=0.0, ge=0.0)
    avg_latency_ms: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def _validate_trial_invariants(self) -> TrialResult:
        if self.passed_trials > self.total_trials:
            msg = (
                f"passed_trials ({self.passed_trials}) cannot exceed "
                f"total_trials ({self.total_trials})"
            )
            raise ValueError(msg)
        if self.min_pass > self.total_trials:
            msg = f"min_pass ({self.min_pass}) cannot exceed total_trials ({self.total_trials})"
            raise ValueError(msg)
        expected_passed = self.passed_trials >= self.min_pass
        if self.passed != expected_passed:
            msg = (
                f"passed ({self.passed}) is inconsistent with "
                f"passed_trials ({self.passed_trials}) >= min_pass ({self.min_pass})"
            )
            raise ValueError(msg)
        return self

    @property
    def flakiness_score(self) -> float:
        """Return instability in ``[0.0, 1.0]`` (0.0 = deterministic, 1.0 = 50/50 split)."""
        return round(1.0 - abs(2.0 * self.pass_rate - 1.0), 6)


class ProviderStats(BaseModel):
    """Per-provider aggregate metrics for a test run."""

    model_config = ConfigDict(extra="forbid")

    calls: int = Field(default=0, ge=0)
    cache_hits: int = Field(default=0, ge=0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_cost_usd: float = Field(default=0.0, ge=0.0)
    avg_latency_ms: float = Field(default=0.0, ge=0.0)


class RunSummary(BaseModel):
    """Top-level report model emitted by the pytest plugin and CLI reporters."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    run_id: str
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    finished_at: datetime | None = None
    total_tests: int = Field(default=0, ge=0)
    passed: int = Field(default=0, ge=0)
    failed: int = Field(default=0, ge=0)
    skipped: int = Field(default=0, ge=0)
    total_cost_usd: float = Field(default=0.0, ge=0.0)
    total_tokens: int = Field(default=0, ge=0)
    cache_hits: int = Field(default=0, ge=0)
    cache_misses: int = Field(default=0, ge=0)
    trials: list[TrialResult] = Field(default_factory=list)
    provider_breakdown: dict[str, ProviderStats] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Configuration Models
# ---------------------------------------------------------------------------


class CacheConfig(BaseModel):
    """SQLite cache configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    directory: Path = Path(".prompt_test_cache")
    ttl_seconds: int | None = Field(default=None, ge=1)
    max_entries: int | None = Field(default=10_000, ge=1)


class BudgetConfig(BaseModel):
    """Cost guardrails for tests and sessions."""

    model_config = ConfigDict(extra="forbid")

    max_session_usd: float | None = Field(default=None, ge=0.0)
    max_test_usd: float | None = Field(default=None, ge=0.0)
    warn_at_ratio: float = Field(default=0.8, ge=0.0, le=1.0)


class PromptTestConfig(BaseModel):
    """Top-level resolved configuration for ``prompt-test``."""

    model_config = ConfigDict(extra="forbid")

    default_model: str = "mock:echo"
    judge_model: str | None = None
    embedding_model: str | None = None
    default_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    default_trials: int = Field(default=1, ge=1)
    request_timeout_seconds: float = Field(default=60.0, gt=0.0)
    max_retries: int = Field(default=2, ge=0)
    snapshot_dir: Path = Path(".prompt_test_snapshots")
    update_snapshots: bool = False
    redact_secrets: bool = True
    cache: CacheConfig = Field(default_factory=CacheConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)


# ---------------------------------------------------------------------------
# Provider ABC & Protocols
# ---------------------------------------------------------------------------


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Protocol for any backend capable of producing text embedding vectors."""

    def embed(self, texts: Sequence[str], model: str | None = None) -> list[list[float]]: ...

    async def aembed(self, texts: Sequence[str], model: str | None = None) -> list[list[float]]: ...


@runtime_checkable
class AssertionFn(Protocol):
    """Protocol for custom prompt assertion callables."""

    def __call__(
        self,
        response: PromptResponse,
        *args: Any,
        **kwargs: Any,
    ) -> AssertionResult: ...


class BaseProvider(ABC):
    """Abstract base class implemented by all LLM providers."""

    name: str

    @abstractmethod
    def generate(self, request: PromptRequest) -> PromptResponse:
        """Synchronously execute *request* and return a ``PromptResponse``."""

    async def agenerate(self, request: PromptRequest) -> PromptResponse:
        """Asynchronously execute *request*.

        Providers with native async clients should override this method; the
        default implementation offloads ``generate`` to a worker thread.
        """
        return await asyncio.to_thread(self.generate, request)

    def embed(self, texts: Sequence[str], model: str | None = None) -> list[list[float]]:
        """Generate embedding vectors for *texts* (optional capability)."""
        msg = f"Provider {self.name!r} does not support embeddings."
        raise NotImplementedError(msg)

    async def aembed(self, texts: Sequence[str], model: str | None = None) -> list[list[float]]:
        """Asynchronously generate embedding vectors for *texts*."""
        return await asyncio.to_thread(self.embed, texts, model)

    def estimate_cost(self, model: str, usage: TokenUsage) -> float:
        """Estimate USD cost for *usage* on *model*."""
        return 0.0

    def close(self) -> None:
        """Release any underlying network pools or resources."""
        return None

    def __enter__(self) -> BaseProvider:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()
