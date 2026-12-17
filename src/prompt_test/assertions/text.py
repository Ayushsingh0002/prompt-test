"""Deterministic text assertions: ``contains``, ``not_contains``, and ``regex``."""

from __future__ import annotations

import re

from prompt_test.assertions.base import Assertion
from prompt_test.security import redact_text
from prompt_test.types import AssertionResult, PromptResponse


def contains(substring: str, *, case_sensitive: bool = True) -> Assertion:
    """Assert that the response content contains *substring*."""

    def _evaluate(response: PromptResponse) -> AssertionResult:
        haystack = response.content if case_sensitive else response.content.lower()
        needle = substring if case_sensitive else substring.lower()
        passed = needle in haystack
        safe_sub = redact_text(substring)
        message = (
            f"Response contains {safe_sub!r}."
            if passed
            else f"Expected response to contain {safe_sub!r} (case_sensitive={case_sensitive})."
        )
        return AssertionResult(
            name="contains",
            passed=passed,
            score=1.0 if passed else 0.0,
            threshold=1.0,
            message=message,
            details={"substring": safe_sub, "case_sensitive": case_sensitive},
        )

    return Assertion(name="contains", evaluator=_evaluate)


def not_contains(substring: str, *, case_sensitive: bool = True) -> Assertion:
    """Assert that the response content does NOT contain *substring*."""

    def _evaluate(response: PromptResponse) -> AssertionResult:
        haystack = response.content if case_sensitive else response.content.lower()
        needle = substring if case_sensitive else substring.lower()
        passed = needle not in haystack
        safe_sub = redact_text(substring)
        message = (
            f"Response does not contain {safe_sub!r}."
            if passed
            else f"Expected response NOT to contain {safe_sub!r} (case_sensitive={case_sensitive})."
        )
        return AssertionResult(
            name="not_contains",
            passed=passed,
            score=1.0 if passed else 0.0,
            threshold=1.0,
            message=message,
            details={"substring": safe_sub, "case_sensitive": case_sensitive},
        )

    return Assertion(name="not_contains", evaluator=_evaluate)


def regex(pattern: str | re.Pattern[str], *, flags: int = 0) -> Assertion:
    """Assert that the response content matches regular expression *pattern*."""
    compiled = pattern if isinstance(pattern, re.Pattern) else re.compile(pattern, flags)
    pattern_str = compiled.pattern

    def _evaluate(response: PromptResponse) -> AssertionResult:
        match = compiled.search(response.content)
        passed = match is not None
        details: dict[str, object] = {"pattern": pattern_str, "flags": compiled.flags}
        if match is not None:
            details["match"] = redact_text(match.group(0))
            details["span"] = list(match.span())
        message = (
            f"Response matched regex {pattern_str!r}."
            if passed
            else f"Response did not match regex {pattern_str!r}."
        )
        return AssertionResult(
            name="regex",
            passed=passed,
            score=1.0 if passed else 0.0,
            threshold=1.0,
            message=message,
            details=details,
        )

    return Assertion(name="regex", evaluator=_evaluate)


regex_match = regex


def assert_contains(
    response: PromptResponse | str,
    substring: str,
    *,
    case_sensitive: bool = True,
) -> AssertionResult:
    """Evaluate :func:`contains` and raise ``PromptAssertionError`` on failure."""
    return contains(substring, case_sensitive=case_sensitive).assert_pass(response)


def assert_not_contains(
    response: PromptResponse | str,
    substring: str,
    *,
    case_sensitive: bool = True,
) -> AssertionResult:
    """Evaluate :func:`not_contains` and raise ``PromptAssertionError`` on failure."""
    return not_contains(substring, case_sensitive=case_sensitive).assert_pass(response)


def assert_regex(
    response: PromptResponse | str,
    pattern: str | re.Pattern[str],
    *,
    flags: int = 0,
) -> AssertionResult:
    """Evaluate :func:`regex` and raise ``PromptAssertionError`` on failure."""
    return regex(pattern, flags=flags).assert_pass(response)
