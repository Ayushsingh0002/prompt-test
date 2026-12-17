"""Unit tests for prompt_test.types models, protocols, and exceptions."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
from pydantic import ValidationError

from prompt_test import __version__
from prompt_test.types import (
    AssertionFn,
    AssertionResult,
    BaseProvider,
    BudgetConfig,
    BudgetExceededError,
    CacheConfig,
    CacheError,
    EmbeddingProvider,
    JudgeParseError,
    JudgeRubric,
    JudgeVerdict,
    Message,
    PromptAssertionError,
    PromptRequest,
    PromptResponse,
    PromptTestConfig,
    PromptTestError,
    ProviderConfigError,
    ProviderError,
    ProviderNotFoundError,
    ProviderStats,
    RunSummary,
    SnapshotDiff,
    SnapshotMismatchError,
    SnapshotRecord,
    TokenUsage,
    TrialOutcome,
    TrialResult,
)


class _LocalStubProvider(BaseProvider):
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


class TestExceptions:
    """Verify exception hierarchy and structured attributes."""

    def test_provider_error_attributes(self) -> None:
        err = ProviderError("rate limited", provider="openai", status_code=429, retryable=True)
        assert isinstance(err, PromptTestError)
        assert str(err) == "rate limited"
        assert err.provider == "openai"
        assert err.status_code == 429
        assert err.retryable is True

    def test_provider_error_subclasses(self) -> None:
        assert issubclass(ProviderNotFoundError, ProviderError)
        assert issubclass(ProviderConfigError, ProviderError)
        assert issubclass(JudgeParseError, PromptTestError)
        assert issubclass(CacheError, PromptTestError)

    def test_budget_exceeded_error_attributes(self) -> None:
        err = BudgetExceededError("over budget", spent_usd=1.25, limit_usd=1.0)
        assert isinstance(err, PromptTestError)
        assert err.spent_usd == 1.25
        assert err.limit_usd == 1.0

    def test_prompt_assertion_error_is_assertion_error(self) -> None:
        res = AssertionResult(name="contains", passed=False, message="missing substring")
        err = PromptAssertionError("failed", result=res)
        assert isinstance(err, AssertionError)
        assert isinstance(err, PromptTestError)
        assert err.result == res

    def test_snapshot_mismatch_error(self) -> None:
        diff = SnapshotDiff(test_id="test_a", matched=False, expected="a", actual="b")
        err = SnapshotMismatchError("mismatch", diff=diff)
        assert isinstance(err, PromptAssertionError)
        assert err.diff == diff


class TestTokenUsage:
    """Verify TokenUsage auto-totaling, addition, and validation."""

    def test_auto_computes_total_when_omitted(self) -> None:
        usage = TokenUsage(prompt_tokens=15, completion_tokens=25)
        assert usage.total_tokens == 40

    def test_preserves_explicit_total(self) -> None:
        usage = TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=20)
        assert usage.total_tokens == 20

    def test_zero_usage_stays_zero(self) -> None:
        usage = TokenUsage()
        assert usage.prompt_tokens == 0
        assert usage.completion_tokens == 0
        assert usage.total_tokens == 0

    def test_addition(self) -> None:
        a = TokenUsage(prompt_tokens=10, completion_tokens=5)
        b = TokenUsage(prompt_tokens=20, completion_tokens=15)
        total = a + b
        assert total == TokenUsage(prompt_tokens=30, completion_tokens=20, total_tokens=50)

    def test_rejects_negative_and_extra_fields(self) -> None:
        with pytest.raises(ValidationError):
            TokenUsage(prompt_tokens=-1)
        with pytest.raises(ValidationError):
            TokenUsage.model_validate({"prompt_tokens": 1, "unknown": 2})


class TestPromptRequest:
    """Verify PromptRequest validation, message normalization, and cache key determinism."""

    def test_requires_prompt_or_messages(self) -> None:
        with pytest.raises(ValidationError, match="Either 'prompt' or non-empty 'messages'"):
            PromptRequest()

    def test_accepts_messages_without_prompt(self) -> None:
        req = PromptRequest(messages=[Message(role="user", content="hello")])
        assert req.to_messages() == [Message(role="user", content="hello")]

    def test_to_messages_orders_system_messages_prompt(self) -> None:
        req = PromptRequest(
            system="You are helpful.",
            messages=[
                Message(role="user", content="hi"),
                Message(role="assistant", content="hello"),
            ],
            prompt="how are you?",
        )
        msgs = req.to_messages()
        assert [m.role for m in msgs] == ["system", "user", "assistant", "user"]
        assert msgs[0].content == "You are helpful."
        assert msgs[-1].content == "how are you?"

    def test_cache_key_is_deterministic_sha256(self) -> None:
        req1 = PromptRequest(prompt="hello", model="gpt-4o-mini", provider="openai")
        req2 = PromptRequest(prompt="hello", model="gpt-4o-mini", provider="openai")
        key1 = req1.cache_key()
        key2 = req2.cache_key()
        assert key1 == key2
        assert len(key1) == 64

    def test_cache_key_ignores_metadata(self) -> None:
        req1 = PromptRequest(prompt="hello", metadata={"test_id": "a"})
        req2 = PromptRequest(prompt="hello", metadata={"test_id": "b"})
        assert req1.cache_key() == req2.cache_key()

    def test_cache_key_respects_provider_override(self) -> None:
        req = PromptRequest(prompt="hello", provider="mock")
        assert req.cache_key(provider_name="openai") != req.cache_key()

    def test_cache_key_salts_trial_index_only_when_stochastic(self) -> None:
        det_0 = PromptRequest(prompt="hello", temperature=0.0, trial_index=0)
        det_1 = PromptRequest(prompt="hello", temperature=0.0, trial_index=1)
        assert det_0.cache_key() == det_1.cache_key()

        stoch_0 = PromptRequest(prompt="hello", temperature=0.5, trial_index=0)
        stoch_1 = PromptRequest(prompt="hello", temperature=0.5, trial_index=1)
        assert stoch_0.cache_key() != stoch_1.cache_key()

    def test_cache_key_changes_when_generation_params_change(self) -> None:
        base = PromptRequest(prompt="hello", model="m1", temperature=0.0)
        assert base.cache_key() != PromptRequest(prompt="hello", model="m2").cache_key()
        assert (
            base.cache_key() != PromptRequest(prompt="hello", model="m1", max_tokens=50).cache_key()
        )
        assert base.cache_key() != PromptRequest(prompt="hello", model="m1", seed=42).cache_key()
        assert (
            base.cache_key() != PromptRequest(prompt="hello", model="m1", stop=["END"]).cache_key()
        )


class TestPromptResponse:
    """Verify PromptResponse serialization and secret redaction."""

    def test_redacted_scrubs_content_and_raw_metadata(self) -> None:
        fake_key = "sk-proj-" + "a" * 32
        resp = PromptResponse(
            content=f"My key is {fake_key}",
            model="gpt-4o-mini",
            provider="openai",
            raw_metadata={"headers": {"Authorization": "Bearer supersecrettoken12345"}},
        )
        clean = resp.redacted()
        assert fake_key not in clean.content
        assert "[REDACTED:openai_key]" in clean.content
        assert "supersecrettoken12345" not in str(clean.raw_metadata)
        assert "[REDACTED:" in str(clean.raw_metadata)
        # Original is not mutated
        assert fake_key in resp.content

    def test_json_round_trip(self, sample_response: PromptResponse) -> None:
        dumped = sample_response.model_dump_json()
        loaded = PromptResponse.model_validate_json(dumped)
        assert loaded == sample_response


class TestOtherModels:
    """Verify judge, snapshot, trial, run summary, and config models."""

    def test_judge_models_strict_validation(self) -> None:
        rubric = JudgeRubric(criteria="Must be polite.", min_score=0.8)
        assert rubric.min_score == 0.8

        verdict = JudgeVerdict(passed=True, score=0.95, reasoning="Clear and polite.")
        assert verdict.passed is True

        with pytest.raises(ValidationError):
            JudgeVerdict(passed=True, score=1.5, reasoning="out of range")
        with pytest.raises(ValidationError):
            JudgeVerdict.model_validate(
                {"passed": True, "score": 0.9, "reasoning": "ok", "extra": 1}
            )

    def test_snapshot_trial_and_run_summary_round_trip(self) -> None:
        snap = SnapshotRecord(
            test_id="tests/test_a.py::test_x",
            content="hello",
            model="mock:echo",
            provider="mock",
            content_hash="abc123",
        )
        assert SnapshotRecord.model_validate_json(snap.model_dump_json()) == snap

        outcome = TrialOutcome(
            trial_index=0,
            passed=True,
            assertions=[AssertionResult(name="contains", passed=True)],
            cost_usd=0.001,
            latency_ms=10.0,
        )
        trial = TrialResult(
            test_id="tests/test_a.py::test_x",
            total_trials=1,
            passed_trials=1,
            min_pass=1,
            passed=True,
            pass_rate=1.0,
            outcomes=[outcome],
            total_cost_usd=0.001,
            avg_latency_ms=10.0,
        )
        summary = RunSummary(
            run_id="run-001",
            total_tests=1,
            passed=1,
            total_cost_usd=0.001,
            total_tokens=30,
            cache_misses=1,
            trials=[trial],
            provider_breakdown={"mock": ProviderStats(calls=1, prompt_tokens=10)},
        )
        restored = RunSummary.model_validate_json(summary.model_dump_json())
        assert restored == summary

    def test_config_defaults_and_bounds(self) -> None:
        cfg = PromptTestConfig()
        assert cfg.default_model == "mock:echo"
        assert cfg.redact_secrets is True
        assert isinstance(cfg.cache, CacheConfig)
        assert isinstance(cfg.budget, BudgetConfig)
        assert __version__ == "0.1.0"


class TestBaseProviderAndProtocols:
    """Verify BaseProvider default methods and runtime-checkable protocols."""

    def test_sync_generate_and_context_manager(self, sample_request: PromptRequest) -> None:
        provider = _LocalStubProvider("hi")
        with provider as entered:
            resp = entered.generate(sample_request)
            assert resp.content == "hi"
            assert entered.estimate_cost("mock", resp.usage) == 0.0
            assert provider.closed is False
        assert provider.closed is True

    def test_base_provider_default_close(self) -> None:
        class MinimalProvider(BaseProvider):
            name = "minimal"

            def generate(self, request: PromptRequest) -> PromptResponse:
                return PromptResponse(content="ok", model=request.model, provider=self.name)

        p = MinimalProvider()
        p.close()

    async def test_agenerate_delegates_to_generate(self, sample_request: PromptRequest) -> None:
        provider = _LocalStubProvider()
        resp = await provider.agenerate(sample_request)
        assert resp.content == "stub response"
        assert len(provider.requests) == 1

    async def test_embed_and_aembed_not_implemented_by_default(self) -> None:
        provider = _LocalStubProvider()
        with pytest.raises(NotImplementedError, match="does not support embeddings"):
            provider.embed(["hello"])
        with pytest.raises(NotImplementedError, match="does not support embeddings"):
            await provider.aembed(["hello"])

    def test_runtime_protocols(self) -> None:
        class Embedder:
            def embed(self, texts: Sequence[str], model: str | None = None) -> list[list[float]]:
                return [[0.1, 0.2] for _ in texts]

            async def aembed(
                self, texts: Sequence[str], model: str | None = None
            ) -> list[list[float]]:
                return self.embed(texts, model)

        def custom_assertion(response: PromptResponse) -> AssertionResult:
            return AssertionResult(name="custom", passed=bool(response.content))

        assert isinstance(Embedder(), EmbeddingProvider)
        assert isinstance(custom_assertion, AssertionFn)
