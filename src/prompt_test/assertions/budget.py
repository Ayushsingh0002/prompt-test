"""Budget and performance assertions: ``max_tokens``, ``max_latency_ms``, ``max_cost``."""

from __future__ import annotations

from typing import Literal

from prompt_test.assertions.base import Assertion
from prompt_test.types import AssertionResult, PromptResponse

TokenKind = Literal["total", "prompt", "completion"]


def max_tokens(limit: int, *, kind: TokenKind = "total") -> Assertion:
    """Assert that token usage of *kind* does not exceed *limit*."""
    if limit < 0:
        msg = f"Token limit must be >= 0, got {limit}."
        raise ValueError(msg)
    kind_str: str = kind
    if kind_str not in ("total", "prompt", "completion"):
        msg = f"Invalid token kind {kind!r}; expected 'total', 'prompt', or 'completion'."
        raise ValueError(msg)

    def _evaluate(response: PromptResponse) -> AssertionResult:
        if kind == "prompt":
            actual = response.usage.prompt_tokens
        elif kind == "completion":
            actual = response.usage.completion_tokens
        else:
            actual = response.usage.total_tokens

        passed = actual <= limit
        return AssertionResult(
            name="max_tokens",
            passed=passed,
            score=float(actual),
            threshold=float(limit),
            message=(
                f"{kind.capitalize()} tokens ({actual}) within limit ({limit})."
                if passed
                else f"{kind.capitalize()} tokens ({actual}) exceeded limit ({limit})."
            ),
            details={"kind": kind, "actual": actual, "limit": limit},
        )

    return Assertion(name="max_tokens", evaluator=_evaluate)


def max_latency_ms(limit_ms: float) -> Assertion:
    """Assert that response latency in milliseconds does not exceed *limit_ms*."""
    if limit_ms < 0.0:
        msg = f"Latency limit must be >= 0.0, got {limit_ms}."
        raise ValueError(msg)

    def _evaluate(response: PromptResponse) -> AssertionResult:
        actual = response.latency_ms
        passed = actual <= limit_ms
        return AssertionResult(
            name="max_latency_ms",
            passed=passed,
            score=actual,
            threshold=limit_ms,
            message=(
                f"Latency ({actual:.2f}ms) within limit ({limit_ms:.2f}ms)."
                if passed
                else f"Latency ({actual:.2f}ms) exceeded limit ({limit_ms:.2f}ms)."
            ),
            details={"actual_ms": actual, "limit_ms": limit_ms},
        )

    return Assertion(name="max_latency_ms", evaluator=_evaluate)


def max_cost(limit_usd: float) -> Assertion:
    """Assert that response USD cost does not exceed *limit_usd*."""
    if limit_usd < 0.0:
        msg = f"Cost limit must be >= 0.0, got {limit_usd}."
        raise ValueError(msg)

    def _evaluate(response: PromptResponse) -> AssertionResult:
        actual = response.cost_usd
        passed = actual <= limit_usd
        return AssertionResult(
            name="max_cost",
            passed=passed,
            score=actual,
            threshold=limit_usd,
            message=(
                f"Cost (${actual:.6f}) within limit (${limit_usd:.6f})."
                if passed
                else f"Cost (${actual:.6f}) exceeded limit (${limit_usd:.6f})."
            ),
            details={"actual_usd": actual, "limit_usd": limit_usd},
        )

    return Assertion(name="max_cost", evaluator=_evaluate)


def assert_max_tokens(
    response: PromptResponse | str,
    limit: int,
    *,
    kind: TokenKind = "total",
) -> AssertionResult:
    """Evaluate :func:`max_tokens` and raise ``PromptAssertionError`` on failure."""
    return max_tokens(limit, kind=kind).assert_pass(response)


def assert_max_latency_ms(
    response: PromptResponse | str,
    limit_ms: float,
) -> AssertionResult:
    """Evaluate :func:`max_latency_ms` and raise ``PromptAssertionError`` on failure."""
    return max_latency_ms(limit_ms).assert_pass(response)


def assert_max_cost(
    response: PromptResponse | str,
    limit_usd: float,
) -> AssertionResult:
    """Evaluate :func:`max_cost` and raise ``PromptAssertionError`` on failure."""
    return max_cost(limit_usd).assert_pass(response)
