"""Structured output assertions (JSON Schema validation)."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

import jsonschema

from prompt_test.assertions.base import Assertion
from prompt_test.security import redact_text
from prompt_test.types import AssertionResult, PromptResponse

_FENCED_JSON_RE = re.compile(
    r"```(?:json|JSON)?\s*\n(.*?)\n```",
    re.DOTALL,
)


def extract_json_text(text: str, *, extract_fenced: bool = True) -> str:
    """Extract candidate JSON text from *text*, optionally unwrapping markdown fences."""
    stripped = text.strip()
    if not stripped or not extract_fenced:
        return stripped
    # If the raw string already parses as JSON, do not mangle embedded fences.
    try:
        json.loads(stripped)
        return stripped
    except json.JSONDecodeError:
        pass
    match = _FENCED_JSON_RE.search(stripped)
    if match is not None:
        return match.group(1).strip()
    return stripped


def json_schema(
    schema: Mapping[str, Any],
    *,
    extract_fenced: bool = True,
) -> Assertion:
    """Assert that the response parses as JSON and conforms to *schema*.

    Malformed JSON or invalid schemas never raise unhandled exceptions; they
    return a failing ``AssertionResult`` with a clear diagnostic message.
    """
    schema_dict = dict(schema)

    def _evaluate(response: PromptResponse) -> AssertionResult:
        candidate = extract_json_text(response.content, extract_fenced=extract_fenced)
        if not candidate:
            return AssertionResult(
                name="json_schema",
                passed=False,
                score=0.0,
                threshold=1.0,
                message="Invalid JSON: response content is empty.",
                details={"error_type": "empty_response"},
            )

        try:
            parsed: Any = json.loads(candidate)
        except json.JSONDecodeError as exc:
            return AssertionResult(
                name="json_schema",
                passed=False,
                score=0.0,
                threshold=1.0,
                message=f"Invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}",
                details={
                    "error_type": "json_decode_error",
                    "line": exc.lineno,
                    "column": exc.colno,
                },
            )

        try:
            jsonschema.validate(instance=parsed, schema=schema_dict)
        except jsonschema.SchemaError as exc:
            return AssertionResult(
                name="json_schema",
                passed=False,
                score=0.0,
                threshold=1.0,
                message=f"Invalid JSON Schema definition: {exc.message}",
                details={"error_type": "schema_error"},
            )
        except jsonschema.ValidationError as exc:
            path = ".".join(str(p) for p in exc.absolute_path) or "<root>"
            return AssertionResult(
                name="json_schema",
                passed=False,
                score=0.0,
                threshold=1.0,
                message=f"JSON schema validation failed at {path}: {exc.message}",
                details={
                    "error_type": "validation_error",
                    "path": path,
                    "validator": str(exc.validator),
                },
            )

        return AssertionResult(
            name="json_schema",
            passed=True,
            score=1.0,
            threshold=1.0,
            message="Response is valid JSON matching the schema.",
            details={"extracted_fenced": candidate != response.content.strip()},
        )

    return Assertion(name="json_schema", evaluator=_evaluate)


def assert_json_schema(
    response: PromptResponse | str,
    schema: Mapping[str, Any],
    *,
    extract_fenced: bool = True,
) -> AssertionResult:
    """Evaluate :func:`json_schema` and raise ``PromptAssertionError`` on failure."""
    return json_schema(schema, extract_fenced=extract_fenced).assert_pass(response)


def _calls(response: PromptResponse) -> list[dict[str, Any]]:
    calls = response.raw_metadata.get("tool_calls")
    if not isinstance(calls, list):
        return []
    return [call for call in calls if isinstance(call, dict)]


def _tool_result(kind: str, passed: bool, message: str) -> AssertionResult:
    return AssertionResult(
        name=kind, passed=passed, score=float(passed), threshold=1.0, message=redact_text(message)
    )


def tool_called(name: str, args_schema: Mapping[str, Any] | None = None) -> Assertion:
    """Match any call with the given name and optional JSON Schema."""

    def evaluate(response: PromptResponse) -> AssertionResult:
        found = False
        for call in _calls(response):
            if call.get("name") != name:
                continue
            found = True
            if args_schema is not None:
                args = call.get("arguments")
                if not isinstance(args, dict):
                    continue
                try:
                    jsonschema.validate(args, dict(args_schema))
                except jsonschema.SchemaError:
                    return _tool_result("tool_called", False, "Invalid tool argument schema.")
                except jsonschema.ValidationError:
                    continue
            return _tool_result("tool_called", True, "Matching tool call found.")
        reason = "No matching arguments for" if found else "Missing tool call"
        return _tool_result("tool_called", False, f"{reason}: {name}")

    return Assertion(name="tool_called", evaluator=evaluate)


def tool_call_order(names: list[str]) -> Assertion:
    """Require an exact match, including repeated calls."""
    expected = list(names)

    def evaluate(response: PromptResponse) -> AssertionResult:
        actual = [call.get("name") for call in _calls(response)]
        if actual == expected:
            return _tool_result("tool_call_order", True, "Tool order matched.")
        return _tool_result("tool_call_order", False, f"Expected {expected}, got {actual}.")

    return Assertion(name="tool_call_order", evaluator=evaluate)
