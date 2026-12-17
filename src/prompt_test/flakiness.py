"""Multi-trial execution and flakiness scoring for stochastic prompt tests."""

from __future__ import annotations

import inspect
import time
from collections.abc import Awaitable, Callable
from typing import Any

from prompt_test.security import redact_text
from prompt_test.types import (
    AssertionResult,
    BudgetExceededError,
    PromptAssertionError,
    PromptResponse,
    TrialOutcome,
    TrialResult,
)


def compute_flakiness_score(pass_rate: float) -> float:
    """Compute a normalized flakiness score in ``[0.0, 1.0]`` from *pass_rate*.

    ``0.0`` represents complete stability (either 0% or 100% pass rate), while
    ``1.0`` represents maximum instability (a 50/50 pass/fail split):
    ``flakiness = 1.0 - abs(2.0 * pass_rate - 1.0)``.
    """
    if not (0.0 <= pass_rate <= 1.0):
        msg = f"pass_rate must be in [0.0, 1.0], got {pass_rate}."
        raise ValueError(msg)
    score = 1.0 - abs(2.0 * pass_rate - 1.0)
    return max(0.0, min(1.0, score))


def flakiness_score(result: TrialResult | float) -> float:
    """Return the flakiness score for a ``TrialResult`` or raw ``pass_rate``."""
    rate = result.pass_rate if isinstance(result, TrialResult) else result
    return compute_flakiness_score(rate)


def _accepts_trial_index(fn: Callable[..., Any]) -> bool:
    """Return ``True`` if *fn* accepts at least one positional argument."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False

    for param in sig.parameters.values():
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        ):
            return True
    return False


def _outcome_from_value(
    trial_index: int,
    value: Any,
    elapsed_ms: float,
) -> TrialOutcome:
    """Normalize a trial callable's return value into a ``TrialOutcome``."""
    if isinstance(value, TrialOutcome):
        return value
    if isinstance(value, PromptResponse):
        return TrialOutcome(
            trial_index=trial_index,
            passed=True,
            cost_usd=value.cost_usd,
            latency_ms=value.latency_ms if value.latency_ms > 0.0 else elapsed_ms,
            cached=value.cached,
            response_preview=redact_text(value.content)[:200],
        )
    if isinstance(value, AssertionResult):
        return TrialOutcome(
            trial_index=trial_index,
            passed=value.passed,
            assertions=[value],
            error=None if value.passed else redact_text(value.message),
            latency_ms=elapsed_ms,
        )
    if isinstance(value, list) and all(isinstance(item, AssertionResult) for item in value):
        assertions: list[AssertionResult] = value
        passed = all(item.passed for item in assertions)
        first_fail = next((item.message for item in assertions if not item.passed), None)
        return TrialOutcome(
            trial_index=trial_index,
            passed=passed,
            assertions=assertions,
            error=redact_text(first_fail) if first_fail else None,
            latency_ms=elapsed_ms,
        )
    if isinstance(value, bool):
        return TrialOutcome(
            trial_index=trial_index,
            passed=value,
            error=None if value else "Trial returned False.",
            latency_ms=elapsed_ms,
        )
    # Plain test function returning None (or any non-false sentinel) succeeded.
    return TrialOutcome(
        trial_index=trial_index,
        passed=True,
        latency_ms=elapsed_ms,
    )


def _outcome_from_exception(
    trial_index: int,
    exc: Exception,
    elapsed_ms: float,
) -> TrialOutcome:
    """Convert an exception raised during a trial into a failed ``TrialOutcome``."""
    assertions: list[AssertionResult] = []
    if isinstance(exc, PromptAssertionError) and exc.result is not None:
        assertions.append(exc.result)
    error_text = redact_text(str(exc)) or type(exc).__name__
    return TrialOutcome(
        trial_index=trial_index,
        passed=False,
        assertions=assertions,
        error=error_text,
        latency_ms=elapsed_ms,
    )


def _aggregate_result(
    test_id: str,
    n: int,
    min_pass: int,
    outcomes: list[TrialOutcome],
) -> TrialResult:
    """Aggregate per-trial outcomes into a ``TrialResult``."""
    passed_trials = sum(1 for outcome in outcomes if outcome.passed)
    pass_rate = passed_trials / n
    total_cost = sum(outcome.cost_usd for outcome in outcomes)
    avg_latency = sum(outcome.latency_ms for outcome in outcomes) / n
    return TrialResult(
        test_id=test_id,
        total_trials=n,
        passed_trials=passed_trials,
        min_pass=min_pass,
        passed=passed_trials >= min_pass,
        pass_rate=pass_rate,
        outcomes=outcomes,
        total_cost_usd=total_cost,
        avg_latency_ms=avg_latency,
    )


class TrialRunner:
    """Executes a prompt test callable *n* times and computes stability metrics.

    When the callable accepts a positional argument, ``trial_index`` (``0..n-1``)
    is passed so stochastic requests can salt their cache key or bypass cache
    for trials ``> 0``.
    """

    def __init__(
        self,
        *,
        n: int = 1,
        min_pass: int = 1,
        test_id: str = "anonymous",
    ) -> None:
        if n < 1:
            msg = f"n must be >= 1, got {n}."
            raise ValueError(msg)
        if min_pass < 1 or min_pass > n:
            msg = f"min_pass must be in [1, {n}], got {min_pass}."
            raise ValueError(msg)
        self.n = n
        self.min_pass = min_pass
        self.test_id = test_id

    def run(self, fn: Callable[..., Any]) -> TrialResult:
        """Synchronously execute *fn* for ``self.n`` trials."""
        takes_index = _accepts_trial_index(fn)
        outcomes: list[TrialOutcome] = []

        for trial_index in range(self.n):
            start = time.perf_counter()
            try:
                value = fn(trial_index) if takes_index else fn()
            except BudgetExceededError:
                raise
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                outcomes.append(_outcome_from_exception(trial_index, exc, elapsed_ms))
            else:
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                outcomes.append(_outcome_from_value(trial_index, value, elapsed_ms))

        return _aggregate_result(self.test_id, self.n, self.min_pass, outcomes)

    async def arun(self, fn: Callable[..., Awaitable[Any]]) -> TrialResult:
        """Asynchronously execute *fn* for ``self.n`` trials."""
        takes_index = _accepts_trial_index(fn)
        outcomes: list[TrialOutcome] = []

        for trial_index in range(self.n):
            start = time.perf_counter()
            try:
                value = await (fn(trial_index) if takes_index else fn())
            except BudgetExceededError:
                raise
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                outcomes.append(_outcome_from_exception(trial_index, exc, elapsed_ms))
            else:
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                outcomes.append(_outcome_from_value(trial_index, value, elapsed_ms))

        return _aggregate_result(self.test_id, self.n, self.min_pass, outcomes)


def run_trials(
    fn: Callable[..., Any],
    *,
    n: int = 1,
    min_pass: int = 1,
    test_id: str = "anonymous",
) -> TrialResult:
    """Run *fn* for *n* trials and return a ``TrialResult``."""
    return TrialRunner(n=n, min_pass=min_pass, test_id=test_id).run(fn)


async def arun_trials(
    fn: Callable[..., Awaitable[Any]],
    *,
    n: int = 1,
    min_pass: int = 1,
    test_id: str = "anonymous",
) -> TrialResult:
    """Asynchronously run *fn* for *n* trials and return a ``TrialResult``."""
    return await TrialRunner(n=n, min_pass=min_pass, test_id=test_id).arun(fn)
