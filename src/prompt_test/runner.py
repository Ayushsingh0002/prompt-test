"""Sync and async ``PromptRunner`` with caching, budgets, assertions, and snapshots."""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from prompt_test.assertions import (
    Assertion,
    AssertionCallable,
    EmbedderInput,
    TokenKind,
    char_count,
    contains,
    custom,
    json_schema,
    llm_judge,
    max_cost,
    max_latency_ms,
    max_tokens,
    not_contains,
    not_toxic,
    regex,
    semantic_similar,
    tool_call_order,
    tool_called,
    word_count,
)
from prompt_test.assertions import assert_all as _assert_all
from prompt_test.config import parse_model_spec
from prompt_test.security import redact_text
from prompt_test.snapshots import SnapshotManager
from prompt_test.types import (
    AssertionResult,
    BaseProvider,
    BudgetExceededError,
    JudgeRubric,
    Message,
    PromptAssertionError,
    PromptRequest,
    PromptResponse,
    PromptTestConfig,
    SnapshotDiff,
    TokenUsage,
)


@runtime_checkable
class CacheStore(Protocol):
    """Minimal cache protocol compatible with :class:`prompt_test.cache.ResponseCache`."""

    def get(self, key: str) -> PromptResponse | None: ...

    def set(
        self,
        key: str,
        request: PromptRequest | Mapping[str, Any] | None,
        response: PromptResponse,
    ) -> None: ...


class BudgetTracker:
    """Tracks cumulative USD spend and token usage across a test session."""

    def __init__(
        self,
        *,
        max_session_usd: float | None = None,
        max_test_usd: float | None = None,
        warn_at_ratio: float = 0.8,
    ) -> None:
        self.max_session_usd = max_session_usd
        self.max_test_usd = max_test_usd
        self.warn_at_ratio = warn_at_ratio
        self.spent_usd: float = 0.0
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.total_tokens: int = 0

    @property
    def remaining_usd(self) -> float | None:
        """Return remaining session budget in USD, or ``None`` if uncapped."""
        if self.max_session_usd is None:
            return None
        return max(0.0, self.max_session_usd - self.spent_usd)

    def check_budget(
        self,
        *,
        test_spent_usd: float = 0.0,
        test_limit_usd: float | None = None,
    ) -> None:
        """Raise ``BudgetExceededError`` if session or test budget is exhausted."""
        if self.max_session_usd is not None and self.spent_usd >= self.max_session_usd:
            msg = (
                f"Session budget exhausted: spent ${self.spent_usd:.6f} "
                f"(limit ${self.max_session_usd:.6f})."
            )
            raise BudgetExceededError(
                msg,
                spent_usd=self.spent_usd,
                limit_usd=self.max_session_usd,
            )

        eff_test_limit = test_limit_usd if test_limit_usd is not None else self.max_test_usd
        if eff_test_limit is not None and test_spent_usd >= eff_test_limit:
            msg = (
                f"Test budget exhausted: spent ${test_spent_usd:.6f} (limit ${eff_test_limit:.6f})."
            )
            raise BudgetExceededError(
                msg,
                spent_usd=test_spent_usd,
                limit_usd=eff_test_limit,
            )

    def record(self, response: PromptResponse) -> None:
        """Record cost and token usage from *response*."""
        if not response.cached:
            self.spent_usd += response.cost_usd
        self.prompt_tokens += response.usage.prompt_tokens
        self.completion_tokens += response.usage.completion_tokens
        self.total_tokens += response.usage.total_tokens


class PromptTestResult:
    """Ergonomic wrapper around ``PromptResponse`` with fluent assertion chaining."""

    def __init__(
        self,
        *,
        request: PromptRequest,
        response: PromptResponse,
        assertions: list[AssertionResult] | None = None,
        snapshots: SnapshotManager | None = None,
        judge_provider: BaseProvider | None = None,
        embedder: EmbedderInput = None,
        test_id: str | None = None,
        on_assertion: Callable[[AssertionResult], None] | None = None,
    ) -> None:
        self.request = request
        self.response = response
        self.assertions: list[AssertionResult] = list(assertions or [])
        self._snapshots = snapshots
        self._judge_provider = judge_provider
        self._embedder = embedder
        self._test_id = test_id
        self._on_assertion = on_assertion

    @property
    def content(self) -> str:
        """Return the text content of the underlying ``PromptResponse``."""
        return self.response.content

    @property
    def model(self) -> str:
        """Return the model name reported by the provider."""
        return self.response.model

    @property
    def provider(self) -> str:
        """Return the provider name."""
        return self.response.provider

    @property
    def usage(self) -> TokenUsage:
        """Return token usage reported by the provider."""
        return self.response.usage

    @property
    def latency_ms(self) -> float:
        """Return response latency in milliseconds."""
        return self.response.latency_ms

    @property
    def cost_usd(self) -> float:
        """Return response cost in USD."""
        return self.response.cost_usd

    @property
    def cached(self) -> bool:
        """Return ``True`` if the response was served from cache."""
        return self.response.cached

    def _run_assertion(self, assertion: Assertion) -> PromptTestResult:
        result = assertion.evaluate(self.response)
        self.assertions.append(result)
        if self._on_assertion is not None:
            self._on_assertion(result)
        if not result.passed:
            msg = result.message or f"Assertion {assertion.name!r} failed."
            raise PromptAssertionError(redact_text(msg), result=result)
        return self

    def assert_contains(
        self,
        substring: str,
        *,
        case_sensitive: bool = True,
    ) -> PromptTestResult:
        """Assert that response content contains *substring*."""
        return self._run_assertion(contains(substring, case_sensitive=case_sensitive))

    def assert_not_contains(
        self,
        substring: str,
        *,
        case_sensitive: bool = True,
    ) -> PromptTestResult:
        """Assert that response content does NOT contain *substring*."""
        return self._run_assertion(not_contains(substring, case_sensitive=case_sensitive))

    def assert_regex(
        self,
        pattern: str | re.Pattern[str],
        *,
        flags: int = 0,
    ) -> PromptTestResult:
        """Assert that response content matches *pattern*."""
        return self._run_assertion(regex(pattern, flags=flags))

    def assert_tool_called(
        self, name: str, args_schema: Mapping[str, Any] | None = None
    ) -> PromptTestResult:
        """Require at least one matching tool call."""
        return self._run_assertion(tool_called(name, args_schema))

    def assert_tool_call_order(self, names: list[str]) -> PromptTestResult:
        """Require the exact sequence of tool names."""
        return self._run_assertion(tool_call_order(names))

    def assert_json_schema(
        self,
        schema: Mapping[str, Any],
        *,
        extract_fenced: bool = True,
    ) -> PromptTestResult:
        """Assert that response content is valid JSON conforming to *schema*."""
        return self._run_assertion(json_schema(schema, extract_fenced=extract_fenced))

    def assert_semantic_similar(
        self,
        expected: str,
        *,
        threshold: float = 0.8,
        embedder: EmbedderInput = None,
        model: str | None = None,
    ) -> PromptTestResult:
        """Assert that response content is semantically similar to *expected*."""
        eff_embedder = embedder if embedder is not None else self._embedder
        return self._run_assertion(
            semantic_similar(
                expected,
                threshold=threshold,
                embedder=eff_embedder,
                model=model,
            )
        )

    assert_semantic_similarity = assert_semantic_similar

    def assert_llm_judge(
        self,
        rubric: str | JudgeRubric,
        *,
        threshold: float | None = None,
        min_score: float | None = None,
        provider: BaseProvider | None = None,
        model: str | None = None,
    ) -> PromptTestResult:
        """Assert that an LLM judge approves the response against *rubric*."""
        eff_provider = provider if provider is not None else self._judge_provider
        return self._run_assertion(
            llm_judge(
                rubric,
                threshold=threshold,
                min_score=min_score,
                provider=eff_provider,
                model=model,
            )
        )

    def assert_not_toxic(
        self,
        *,
        threshold: float = 0.5,
        custom_patterns: Sequence[str | re.Pattern[str]] | None = None,
        categories: Sequence[str] | None = None,
    ) -> PromptTestResult:
        """Assert that response content stays below toxicity *threshold*."""
        return self._run_assertion(
            not_toxic(
                threshold=threshold,
                custom_patterns=custom_patterns,
                categories=categories,
            )
        )

    def assert_max_tokens(
        self,
        limit: int,
        *,
        kind: TokenKind = "total",
    ) -> PromptTestResult:
        """Assert that token usage does not exceed *limit*."""
        return self._run_assertion(max_tokens(limit, kind=kind))

    def assert_max_latency_ms(self, limit_ms: float) -> PromptTestResult:
        """Assert that response latency does not exceed *limit_ms*."""
        return self._run_assertion(max_latency_ms(limit_ms))

    def assert_max_cost(self, limit_usd: float) -> PromptTestResult:
        """Assert that response cost does not exceed *limit_usd*."""
        return self._run_assertion(max_cost(limit_usd))

    def assert_word_count(
        self,
        min_words: int | None = None,
        max_words: int | None = None,
    ) -> PromptTestResult:
        """Assert that response word count falls within ``[min_words, max_words]``."""
        return self._run_assertion(word_count(min_words=min_words, max_words=max_words))

    def assert_char_count(
        self,
        min_chars: int | None = None,
        max_chars: int | None = None,
    ) -> PromptTestResult:
        """Assert that response character count falls within ``[min_chars, max_chars]``."""
        return self._run_assertion(char_count(min_chars=min_chars, max_chars=max_chars))

    def assert_custom(
        self,
        fn: Callable[[PromptResponse], AssertionResult | bool],
        *,
        name: str | None = None,
    ) -> PromptTestResult:
        """Assert using a custom callable returning ``AssertionResult`` or ``bool``."""
        return self._run_assertion(custom(fn, name=name))

    def assert_snapshot(
        self,
        *,
        test_id: str | None = None,
        threshold: float | None = None,
        update: bool | None = None,
    ) -> SnapshotDiff:
        """Assert that response content semantically matches its golden snapshot."""
        manager = self._snapshots or SnapshotManager(default_test_id=self._test_id)
        diff = manager.assert_match(
            self.response,
            test_id=test_id or self._test_id,
            threshold=threshold,
            update=update,
        )
        snap_result = AssertionResult(
            name="snapshot",
            passed=diff.matched,
            score=diff.semantic_score,
            threshold=threshold if threshold is not None else manager.threshold,
            message="Snapshot matched." if diff.matched else "Snapshot mismatch.",
            details={"test_id": diff.test_id, "is_new": diff.is_new},
        )
        self.assertions.append(snap_result)
        if self._on_assertion is not None:
            self._on_assertion(snap_result)
        return diff

    def assert_all(
        self,
        assertions: Sequence[Assertion | AssertionCallable],
    ) -> PromptTestResult:
        """Evaluate all *assertions*, record them, and raise if any fail."""
        results = _assert_all(self.response, assertions)
        for res in results:
            self.assertions.append(res)
            if self._on_assertion is not None:
                self._on_assertion(res)
        return self


class PromptRunner:
    """Orchestrates prompt execution, caching, budget guardrails, and assertions."""

    def __init__(
        self,
        provider: BaseProvider,
        *,
        cache: CacheStore | None = None,
        config: PromptTestConfig | None = None,
        snapshots: SnapshotManager | None = None,
        budget: BudgetTracker | None = None,
        judge_provider: BaseProvider | None = None,
        embedder: EmbedderInput = None,
        use_cache: bool = True,
        test_id: str | None = None,
        test_budget_usd: float | None = None,
        trial_index: int = 0,
    ) -> None:
        self.provider = provider
        self.cache = cache
        self.config = config or PromptTestConfig()
        self.snapshots = snapshots or SnapshotManager(
            snapshot_dir=self.config.snapshot_dir,
            update=self.config.update_snapshots,
            default_test_id=test_id,
        )
        self.budget = budget or BudgetTracker(
            max_session_usd=self.config.budget.max_session_usd,
            max_test_usd=self.config.budget.max_test_usd,
            warn_at_ratio=self.config.budget.warn_at_ratio,
        )
        self.judge_provider = judge_provider or provider
        self.embedder = embedder
        self.use_cache = use_cache and self.config.cache.enabled
        self.test_id = test_id
        self.test_budget_usd = test_budget_usd
        self.trial_index = trial_index

        # Per-runner telemetry
        self.calls: int = 0
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.total_cost_usd: float = 0.0
        self.total_tokens: int = 0
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.total_latency_ms: float = 0.0
        self.assertions: list[AssertionResult] = []
        self.history: list[PromptTestResult] = []
        self.last_response: PromptResponse | None = None

    def _default_model_name(self) -> str:
        try:
            _prov, model_name = parse_model_spec(self.config.default_model)
            return model_name
        except Exception:
            return self.config.default_model

    def _build_request(
        self,
        prompt_or_request: str | PromptRequest | None = None,
        *,
        prompt: str | None = None,
        system: str | None = None,
        messages: list[Message] | None = None,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        seed: int | None = None,
        stop: list[str] | None = None,
        response_format: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        trial_index: int | None = None,
    ) -> PromptRequest:
        eff_trial = self.trial_index if trial_index is None else trial_index
        if isinstance(prompt_or_request, PromptRequest):
            updates: dict[str, Any] = {}
            if trial_index is not None or (prompt_or_request.trial_index == 0 and eff_trial > 0):
                updates["trial_index"] = eff_trial
            if prompt_or_request.provider is None:
                updates["provider"] = self.provider.name
            if model is not None:
                updates["model"] = model
            return prompt_or_request.model_copy(update=updates) if updates else prompt_or_request

        resolved_prompt = prompt if prompt is not None else prompt_or_request
        resolved_model = model or self._default_model_name()
        resolved_temp = self.config.default_temperature if temperature is None else temperature
        return PromptRequest(
            prompt=resolved_prompt,
            system=system,
            messages=list(messages or []),
            model=resolved_model,
            provider=self.provider.name,
            temperature=resolved_temp,
            max_tokens=max_tokens,
            top_p=top_p,
            seed=seed,
            stop=list(stop or []),
            response_format=response_format,
            metadata=dict(metadata or {}),
            trial_index=eff_trial,
        )

    def _finalize_live_response(
        self,
        request: PromptRequest,
        response: PromptResponse,
        elapsed_ms: float,
        cache_key: str,
        should_write_cache: bool,
    ) -> PromptResponse:
        updates: dict[str, Any] = {}
        if response.latency_ms <= 0.0 and elapsed_ms > 0.0:
            updates["latency_ms"] = elapsed_ms
        if response.cost_usd <= 0.0:
            est = self.provider.estimate_cost(response.model, response.usage)
            if est > 0.0:
                updates["cost_usd"] = est
        final_resp = response.model_copy(update=updates) if updates else response

        if should_write_cache and self.cache is not None:
            to_store = final_resp.redacted() if self.config.redact_secrets else final_resp
            self.cache.set(cache_key, request, to_store)

        return final_resp

    def _record_metrics(self, response: PromptResponse) -> None:
        self.calls += 1
        if response.cached:
            self.cache_hits += 1
        else:
            self.cache_misses += 1
            self.total_cost_usd += response.cost_usd
        self.prompt_tokens += response.usage.prompt_tokens
        self.completion_tokens += response.usage.completion_tokens
        self.total_tokens += response.usage.total_tokens
        self.total_latency_ms += response.latency_ms
        self.last_response = response
        self.budget.record(response)

    def _wrap_result(
        self,
        request: PromptRequest,
        response: PromptResponse,
        assertions: Sequence[Assertion | AssertionCallable] | None,
    ) -> PromptTestResult:
        result = PromptTestResult(
            request=request,
            response=response,
            snapshots=self.snapshots,
            judge_provider=self.judge_provider,
            embedder=self.embedder,
            test_id=self.test_id,
            on_assertion=self.assertions.append,
        )
        self.history.append(result)
        if assertions:
            result.assert_all(assertions)
        return result

    def _should_read_cache(self, request: PromptRequest, use_cache: bool | None) -> bool:
        if self.cache is None:
            return False
        enabled = self.use_cache if use_cache is None else use_cache
        if not enabled:
            return False
        # When running multi-trial checks (trial_index > 0) at temperature == 0.0,
        # bypass cache reads so each trial exercises the provider independently.
        return not (request.trial_index > 0 and request.temperature == 0.0)

    def run(
        self,
        prompt_or_request: str | PromptRequest | None = None,
        *,
        prompt: str | None = None,
        system: str | None = None,
        messages: list[Message] | None = None,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        seed: int | None = None,
        stop: list[str] | None = None,
        response_format: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        trial_index: int | None = None,
        use_cache: bool | None = None,
        assertions: Sequence[Assertion | AssertionCallable] | None = None,
    ) -> PromptTestResult:
        """Synchronously execute a prompt request and return a ``PromptTestResult``."""
        request = self._build_request(
            prompt_or_request,
            prompt=prompt,
            system=system,
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            seed=seed,
            stop=stop,
            response_format=response_format,
            metadata=metadata,
            trial_index=trial_index,
        )
        key = request.cache_key(provider_name=self.provider.name)

        if self._should_read_cache(request, use_cache) and self.cache is not None:
            cached = self.cache.get(key)
            if cached is not None:
                self._record_metrics(cached)
                return self._wrap_result(request, cached, assertions)

        self.budget.check_budget(
            test_spent_usd=self.total_cost_usd,
            test_limit_usd=self.test_budget_usd,
        )

        start = time.perf_counter()
        raw_response = self.provider.generate(request)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        should_write = self.cache is not None and (
            self.use_cache if use_cache is None else use_cache
        )
        response = self._finalize_live_response(
            request,
            raw_response,
            elapsed_ms,
            key,
            should_write_cache=should_write,
        )
        self._record_metrics(response)
        return self._wrap_result(request, response, assertions)

    async def arun(
        self,
        prompt_or_request: str | PromptRequest | None = None,
        *,
        prompt: str | None = None,
        system: str | None = None,
        messages: list[Message] | None = None,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        seed: int | None = None,
        stop: list[str] | None = None,
        response_format: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        trial_index: int | None = None,
        use_cache: bool | None = None,
        assertions: Sequence[Assertion | AssertionCallable] | None = None,
    ) -> PromptTestResult:
        """Asynchronously execute a prompt request and return a ``PromptTestResult``."""
        request = self._build_request(
            prompt_or_request,
            prompt=prompt,
            system=system,
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            seed=seed,
            stop=stop,
            response_format=response_format,
            metadata=metadata,
            trial_index=trial_index,
        )
        key = request.cache_key(provider_name=self.provider.name)

        if self._should_read_cache(request, use_cache) and self.cache is not None:
            cached = self.cache.get(key)
            if cached is not None:
                self._record_metrics(cached)
                return self._wrap_result(request, cached, assertions)

        self.budget.check_budget(
            test_spent_usd=self.total_cost_usd,
            test_limit_usd=self.test_budget_usd,
        )

        start = time.perf_counter()
        raw_response = await self.provider.agenerate(request)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        should_write = self.cache is not None and (
            self.use_cache if use_cache is None else use_cache
        )
        response = self._finalize_live_response(
            request,
            raw_response,
            elapsed_ms,
            key,
            should_write_cache=should_write,
        )
        self._record_metrics(response)
        return self._wrap_result(request, response, assertions)

    def assert_all(
        self,
        response: PromptResponse | PromptTestResult | str,
        assertions: Sequence[Assertion | AssertionCallable],
    ) -> list[AssertionResult]:
        """Evaluate *assertions* against *response*, record them, and raise on failure."""
        target = response.response if isinstance(response, PromptTestResult) else response
        results = _assert_all(target, assertions)
        self.assertions.extend(results)
        return results
