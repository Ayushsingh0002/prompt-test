"""Base assertion primitives, coercion helpers, and composition utilities."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from prompt_test.security import redact_text
from prompt_test.types import AssertionResult, PromptAssertionError, PromptResponse

AssertionCallable = Callable[[PromptResponse], AssertionResult]


def coerce_response(value: PromptResponse | str) -> PromptResponse:
    """Convert a plain string or ``PromptResponse`` into a ``PromptResponse``."""
    if isinstance(value, PromptResponse):
        return value
    return PromptResponse(content=value, model="unknown", provider="unknown")


class Assertion:
    """Composable prompt assertion conforming to ``AssertionFn``.

    An ``Assertion`` can be invoked directly (returning an ``AssertionResult``)
    or enforced via :meth:`assert_pass` (raising ``PromptAssertionError`` on
    failure).
    """

    def __init__(
        self,
        name: str,
        evaluator: Callable[[PromptResponse], AssertionResult],
    ) -> None:
        self.name = name
        self._evaluator = evaluator

    def evaluate(self, response: PromptResponse | str) -> AssertionResult:
        """Evaluate this assertion against *response* and return an ``AssertionResult``."""
        return self._evaluator(coerce_response(response))

    def __call__(
        self,
        response: PromptResponse | str,
        *args: Any,
        **kwargs: Any,
    ) -> AssertionResult:
        """Evaluate this assertion against *response*."""
        return self.evaluate(response)

    def assert_pass(self, response: PromptResponse | str) -> AssertionResult:
        """Evaluate and raise ``PromptAssertionError`` if the assertion fails."""
        result = self.evaluate(response)
        if not result.passed:
            msg = result.message or f"Assertion {self.name!r} failed."
            raise PromptAssertionError(redact_text(msg), result=result)
        return result

    def __repr__(self) -> str:
        return f"Assertion(name={self.name!r})"


def custom(
    fn: Callable[[PromptResponse], AssertionResult | bool],
    *,
    name: str | None = None,
) -> Assertion:
    """Wrap a user callable returning ``AssertionResult`` or ``bool`` as an ``Assertion``."""
    assertion_name = name or getattr(fn, "__name__", "custom")

    def _evaluate(response: PromptResponse) -> AssertionResult:
        outcome = fn(response)
        if isinstance(outcome, AssertionResult):
            return outcome
        passed = bool(outcome)
        return AssertionResult(
            name=assertion_name,
            passed=passed,
            score=1.0 if passed else 0.0,
            threshold=1.0,
            message=(
                f"Custom assertion {assertion_name!r} passed."
                if passed
                else f"Custom assertion {assertion_name!r} failed."
            ),
        )

    return Assertion(name=assertion_name, evaluator=_evaluate)


def evaluate_assertions(
    response: PromptResponse | str,
    assertions: Sequence[Assertion | AssertionCallable],
) -> list[AssertionResult]:
    """Evaluate a sequence of assertions against *response* without raising."""
    coerced = coerce_response(response)
    results: list[AssertionResult] = []
    for assertion in assertions:
        if isinstance(assertion, Assertion):
            results.append(assertion.evaluate(coerced))
        else:
            results.append(assertion(coerced))
    return results


def assert_all(
    response: PromptResponse | str,
    assertions: Sequence[Assertion | AssertionCallable],
) -> list[AssertionResult]:
    """Evaluate all *assertions* and raise ``PromptAssertionError`` if any fail."""
    results = evaluate_assertions(response, assertions)
    failures = [r for r in results if not r.passed]
    if failures:
        lines = [f"{len(failures)} of {len(results)} prompt assertion(s) failed:"]
        for failure in failures:
            detail = failure.message or "failed"
            lines.append(f"  - [{failure.name}] {redact_text(detail)}")
        raise PromptAssertionError("\n".join(lines), result=failures[0])
    return results
