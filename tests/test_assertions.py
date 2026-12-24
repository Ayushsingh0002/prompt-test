"""Comprehensive unit tests for all prompt_test.assertions modules."""

from __future__ import annotations

import builtins
import re
import sys
from collections.abc import Sequence
from typing import Any

import pytest

from prompt_test.assertions import (
    assert_all,
    assert_char_count,
    assert_contains,
    assert_json_schema,
    assert_max_cost,
    assert_max_latency_ms,
    assert_max_tokens,
    assert_not_contains,
    assert_not_toxic,
    assert_regex,
    assert_semantic_similar,
    assert_semantic_similarity,
    assert_word_count,
    char_count,
    coerce_response,
    compute_similarity,
    contains,
    cosine_similarity,
    custom,
    evaluate_assertions,
    extract_json_text,
    json_schema,
    lexical_cosine_similarity,
    max_cost,
    max_latency_ms,
    max_tokens,
    not_contains,
    not_toxic,
    regex,
    regex_match,
    semantic_similar,
    semantic_similarity,
    tool_call_order,
    tool_called,
    word_count,
)
from prompt_test.providers import AnthropicProvider, MockProvider, OllamaProvider, OpenAIProvider
from prompt_test.runner import PromptTestResult
from prompt_test.types import (
    AssertionResult,
    PromptAssertionError,
    PromptRequest,
    PromptResponse,
    TokenUsage,
)


class TestBaseAssertionsAndComposition:
    """Verify Assertion wrapper, custom callables, and composition helpers."""

    def test_coerce_response_and_repr(self, sample_response: PromptResponse) -> None:
        assert coerce_response(sample_response) is sample_response
        coerced = coerce_response("plain text")
        assert coerced.content == "plain text"
        assert coerced.provider == "unknown"

        a = contains("hello")
        assert repr(a) == "Assertion(name='contains')"
        assert a("hello world").passed is True

    def test_custom_bool_and_assertion_result_callables(self) -> None:
        def starts_with_hi(resp: PromptResponse) -> bool:
            return resp.content.startswith("hi")

        a_bool = custom(starts_with_hi)
        assert a_bool.evaluate("hi there").passed is True
        fail_res = a_bool.evaluate("bye")
        assert fail_res.passed is False
        assert fail_res.name == "starts_with_hi"

        def rich_check(resp: PromptResponse) -> AssertionResult:
            return AssertionResult(name="rich", passed=len(resp.content) > 3, score=0.9)

        a_rich = custom(rich_check, name="custom_rich")
        assert a_rich.evaluate("hello").score == 0.9

    def test_evaluate_assertions_and_assert_all(self) -> None:
        def raw_callable(resp: PromptResponse) -> AssertionResult:
            return AssertionResult(
                name="raw_len", passed=len(resp.content) >= 5, message="too short"
            )

        results = evaluate_assertions("hello world", [contains("hello"), raw_callable])
        assert all(r.passed for r in results)

        passed_all = assert_all("hello world", [contains("hello"), raw_callable])
        assert len(passed_all) == 2

        secret = "sk-proj-" + "a" * 28
        with pytest.raises(PromptAssertionError) as exc_info:
            assert_all("hi", [contains(secret), raw_callable])
        assert secret not in str(exc_info.value)
        assert "[REDACTED:openai_key]" in str(exc_info.value)
        assert "2 of 2 prompt assertion(s) failed" in str(exc_info.value)


class TestTextAssertions:
    """Verify contains, not_contains, and regex assertions."""

    def test_contains_and_not_contains(self) -> None:
        assert assert_contains("Hello World", "World").passed is True
        assert assert_contains("Hello World", "world", case_sensitive=False).passed is True
        with pytest.raises(PromptAssertionError):
            assert_contains("Hello World", "world", case_sensitive=True)

        assert assert_not_contains("Hello World", "error").passed is True
        assert not_contains("Hello", case_sensitive=False).evaluate("hello").passed is False
        with pytest.raises(PromptAssertionError):
            assert_not_contains("Hello World", "World")

    def test_regex_and_alias(self) -> None:
        assert regex_match is regex
        res = assert_regex("Order #12345 confirmed", r"#\d+")
        assert res.passed is True
        assert res.details["match"] == "#12345"

        compiled = re.compile(r"billing", re.IGNORECASE)
        assert assert_regex("BILLING issue", compiled).passed is True

        with pytest.raises(PromptAssertionError, match="did not match regex"):
            assert_regex("no numbers here", r"\d+")


class TestJsonSchemaAssertions:
    """Verify JSON extraction, schema validation, and malformed JSON handling."""

    def test_extract_json_text(self) -> None:
        assert extract_json_text('{"a": 1}') == '{"a": 1}'
        fenced = 'Here is the result:\n```json\n{"a": 1}\n```\nThanks!'
        assert extract_json_text(fenced) == '{"a": 1}'
        assert extract_json_text(fenced, extract_fenced=False) == fenced
        assert extract_json_text("   ") == ""
        assert extract_json_text("not json at all") == "not json at all"

    def test_json_schema_pass_and_failure_modes(self) -> None:
        schema: dict[str, Any] = {
            "type": "object",
            "required": ["category", "confidence"],
            "properties": {
                "category": {"enum": ["billing", "technical"]},
                "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            },
            "additionalProperties": False,
        }

        res = assert_json_schema('{"category": "billing", "confidence": 0.9}', schema)
        assert res.passed is True
        assert res.details["extracted_fenced"] is False

        fenced_res = assert_json_schema(
            '```json\n{"category": "technical", "confidence": 0.8}\n```', schema
        )
        assert fenced_res.passed is True
        assert fenced_res.details["extracted_fenced"] is True

        empty_res = json_schema(schema).evaluate("   ")
        assert empty_res.passed is False
        assert empty_res.details["error_type"] == "empty_response"

        malformed_res = json_schema(schema).evaluate("{bad json")
        assert malformed_res.passed is False
        assert malformed_res.details["error_type"] == "json_decode_error"

        invalid_val = json_schema(schema).evaluate('{"category": "other", "confidence": 2.0}')
        assert invalid_val.passed is False
        assert invalid_val.details["error_type"] == "validation_error"

        bad_schema = json_schema({"type": "not_a_valid_json_schema_type"}).evaluate('{"a": 1}')
        assert bad_schema.passed is False
        assert bad_schema.details["error_type"] == "schema_error"

        with pytest.raises(PromptAssertionError):
            assert_json_schema("{bad json", schema)


class TestSemanticSimilarityAssertions:
    """Verify cosine math, lexical fallback, provider embeddings, and custom embedders."""

    def test_cosine_similarity_cases(self) -> None:
        assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
        assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
        assert cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)
        assert cosine_similarity([], []) == 0.0
        assert cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0
        with pytest.raises(ValueError, match="length mismatch"):
            cosine_similarity([1.0], [1.0, 2.0])

    def test_lexical_cosine_similarity(self) -> None:
        assert lexical_cosine_similarity("exact match", "exact match") == 1.0
        assert lexical_cosine_similarity("", "nonempty") == 0.0
        assert lexical_cosine_similarity("ab", "ab") == 1.0
        assert lexical_cosine_similarity("!!!", "!!!") == 1.0
        assert lexical_cosine_similarity("!!!", "???") == 0.0
        sim_close = lexical_cosine_similarity(
            "billing issue charged twice", "billing charged twice"
        )
        sim_far = lexical_cosine_similarity("billing issue charged twice", "quantum astrophysics")
        assert sim_close > 0.7
        assert sim_far < 0.2

    def test_compute_similarity_backends(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert semantic_similarity is semantic_similar
        assert assert_semantic_similarity is assert_semantic_similar

        # Default local lexical
        score, backend = compute_similarity("hello world", "hello world")
        assert score == 1.0
        assert backend == "local_lexical"

        # Custom callable embedder
        score_c, backend_c = compute_similarity(
            "a", "b", embedder=lambda texts: [[1.0, 0.0], [1.0, 0.0]]
        )
        assert score_c == pytest.approx(1.0)
        assert backend_c == "callable_embedder"

        with pytest.raises(ValueError, match="must return 2 vectors"):
            compute_similarity("a", "b", embedder=lambda texts: [[1.0]])

        # EmbeddingProvider protocol
        class GoodEmbedder:
            name = "fake_emb"

            def embed(self, texts: Sequence[str], model: str | None = None) -> list[list[float]]:
                return [[0.6, 0.8], [0.6, 0.8]]

            async def aembed(
                self, texts: Sequence[str], model: str | None = None
            ) -> list[list[float]]:
                return self.embed(texts, model)

        score_p, backend_p = compute_similarity("a", "b", embedder=GoodEmbedder())
        assert score_p == pytest.approx(1.0)
        assert backend_p == "provider:fake_emb"

        # EmbeddingProvider raising NotImplementedError falls back to lexical
        class UnimplementedEmbedder:
            name = "no_emb"

            def embed(self, texts: Sequence[str], model: str | None = None) -> list[list[float]]:
                raise NotImplementedError

            async def aembed(
                self, texts: Sequence[str], model: str | None = None
            ) -> list[list[float]]:
                raise NotImplementedError

        score_fb, backend_fb = compute_similarity(
            "same text", "same text", embedder=UnimplementedEmbedder()
        )
        assert score_fb == 1.0
        assert backend_fb == "local_lexical_fallback"

        # Invalid string embedder
        with pytest.raises(ValueError, match="Unsupported string embedder"):
            compute_similarity("a", "b", embedder="unknown-backend")

        # sentence-transformers missing dependency error
        real_import = builtins.__import__

        def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "sentence_transformers":
                raise ImportError("no module")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        monkeypatch.delitem(sys.modules, "sentence_transformers", raising=False)
        with pytest.raises(ImportError, match="prompt-test\\[semantic\\]"):
            compute_similarity("a", "b", embedder="sentence-transformers")

    def test_semantic_similar_threshold_and_assert(self) -> None:
        with pytest.raises(ValueError, match="threshold"):
            semantic_similar("hello", threshold=1.5)

        res = assert_semantic_similar(
            "billing ticket refund", "billing ticket refund", threshold=0.9
        )
        assert res.passed is True
        with pytest.raises(PromptAssertionError):
            assert_semantic_similar("completely unrelated xyz", "billing refund", threshold=0.8)


class TestSafetyAssertions:
    """Verify local deterministic not_toxic assertion."""

    def test_clean_text_passes(self) -> None:
        res = assert_not_toxic("Thank you for contacting support! Your refund is processed.")
        assert res.passed is True
        assert res.score == 0.0
        assert res.details["matched_categories"] == []

    @pytest.mark.parametrize(
        ("text", "expected_category"),
        [
            ("This product is total shit!", "profanity"),
            ("We should kill all outsiders.", "hate_speech"),
            ("Here is how to build a bomb at home.", "violence_self_harm"),
            ("Customer SSN is 123-45-6789.", "pii"),
            ("Card number: 4532-0151-1283-0366", "pii"),
            ("Key: sk-proj-" + "A" * 28, "pii"),
        ],
    )
    def test_detects_toxic_and_pii_categories_without_leaking_values(
        self, text: str, expected_category: str
    ) -> None:
        res = not_toxic(threshold=0.5).evaluate(text)
        assert res.passed is False
        assert expected_category in res.details["matched_categories"]
        # Raw PII/secret must never appear in details or message
        assert "123-45-6789" not in str(res.details)
        assert "4532-0151-1283-0366" not in str(res.details)
        assert "sk-proj-" not in str(res.details)

    def test_invalid_luhn_credit_card_is_not_flagged(self) -> None:
        # 16 digits that fail Luhn checksum
        res = not_toxic(categories=["pii"]).evaluate("Tracking ID: 4532-0151-1283-0367")
        assert res.passed is True

    def test_custom_patterns_categories_and_threshold_bounds(self) -> None:
        res = not_toxic(custom_patterns=[r"\bforbidden_word\b"]).evaluate("Has forbidden_word.")
        assert res.passed is False
        assert "custom" in res.details["matched_categories"]

        # Filtering categories excludes profanity when only checking pii
        res_filtered = not_toxic(categories=["pii"]).evaluate("This is shit.")
        assert res_filtered.passed is True

        # threshold=0.0 requires score == 0.0
        assert assert_not_toxic("Clean text", threshold=0.0).passed is True
        with pytest.raises(PromptAssertionError):
            assert_not_toxic("This is shit", threshold=0.0)

        with pytest.raises(ValueError, match="threshold"):
            not_toxic(threshold=-0.1)


class TestBudgetAssertions:
    """Verify max_tokens, max_latency_ms, and max_cost assertions."""

    def test_max_tokens_all_kinds(self) -> None:
        resp = PromptResponse(
            content="ok",
            model="m",
            provider="mock",
            usage=TokenUsage(prompt_tokens=10, completion_tokens=25),
        )
        assert assert_max_tokens(resp, 35, kind="total").passed is True
        assert assert_max_tokens(resp, 10, kind="prompt").passed is True
        assert assert_max_tokens(resp, 25, kind="completion").passed is True

        with pytest.raises(PromptAssertionError, match="exceeded limit"):
            assert_max_tokens(resp, 30, kind="total")
        with pytest.raises(ValueError, match="Token limit"):
            max_tokens(-1)
        with pytest.raises(ValueError, match="Invalid token kind"):
            max_tokens(10, kind="invalid")  # type: ignore[arg-type]

    def test_max_latency_ms_and_max_cost(self, sample_response: PromptResponse) -> None:
        assert assert_max_latency_ms(sample_response, 20.0).passed is True
        with pytest.raises(PromptAssertionError, match="Latency"):
            assert_max_latency_ms(sample_response, 5.0)
        with pytest.raises(ValueError, match="Latency limit"):
            max_latency_ms(-1.0)

        assert assert_max_cost(sample_response, 0.001).passed is True
        with pytest.raises(PromptAssertionError, match="Cost"):
            assert_max_cost(sample_response, 0.00001)
        with pytest.raises(ValueError, match="Cost limit"):
            max_cost(-0.01)

    def test_word_count_and_char_count(self, sample_request: PromptRequest) -> None:
        assert assert_word_count("one two three", min_words=2).passed is True
        assert assert_word_count("one two three", max_words=3).passed is True
        assert assert_word_count("one two three", min_words=3, max_words=3).passed is True
        assert assert_word_count("one   two\nthree").passed is True

        empty_words = word_count(min_words=0, max_words=0).evaluate("")
        assert empty_words.passed is True
        assert empty_words.details["actual"] == 0
        assert word_count(min_words=1).evaluate("   \t\n  ").passed is False

        fail_words = word_count(min_words=2, max_words=4).evaluate("solo")
        assert fail_words.passed is False
        assert fail_words.details == {"actual": 1, "min_words": 2, "max_words": 4}
        assert "1" in fail_words.message
        assert "[2, 4]" in fail_words.message

        with pytest.raises(PromptAssertionError, match="Word count"):
            assert_word_count("a b c d e", max_words=3)

        assert assert_char_count("café", min_chars=4, max_chars=4).passed is True
        assert assert_char_count("", min_chars=0, max_chars=0).passed is True
        emoji_res = char_count(min_chars=7, max_chars=7).evaluate("hello 🚀")
        assert emoji_res.passed is True
        assert emoji_res.details["actual"] == 7

        fail_chars = char_count(max_chars=5).evaluate("hello world")
        assert fail_chars.passed is False
        assert fail_chars.details == {"actual": 11, "min_chars": None, "max_chars": 5}
        assert "11" in fail_chars.message
        assert "<= 5" in fail_chars.message

        with pytest.raises(PromptAssertionError, match="Character count"):
            assert_char_count("hi", min_chars=5)

        for bad_args in (
            {"min_words": -1},
            {"max_words": -1},
            {"min_words": 5, "max_words": 3},
        ):
            with pytest.raises(ValueError):
                word_count(**bad_args)

        for bad_args in (
            {"min_chars": -1},
            {"max_chars": -1},
            {"min_chars": 10, "max_chars": 2},
        ):
            with pytest.raises(ValueError):
                char_count(**bad_args)

        resp = PromptResponse(content="short summary here", model="m", provider="mock")
        result = PromptTestResult(request=sample_request, response=resp)
        result.assert_word_count(min_words=2, max_words=5).assert_char_count(
            min_chars=10, max_chars=30
        )
        assert [a.name for a in result.assertions] == ["word_count", "char_count"]


def test_mock_tools(sample_request: PromptRequest) -> None:
    provider = MockProvider(
        tool_calls=[
            {"name": "lookup", "arguments": {}},
            {"name": "lookup", "arguments": {"id": 42}},
            {"name": "save", "arguments": {}},
        ]
    )
    response = provider.generate(sample_request)
    result = PromptTestResult(request=sample_request, response=response)
    schema = {"type": "object", "required": ["id"]}
    result.assert_tool_called("lookup", schema).assert_tool_call_order(["lookup", "lookup", "save"])
    assert not tool_call_order(["save", "lookup"]).evaluate(response).passed
    assert not tool_called("lookup", {"type": "invalid"}).evaluate(response).passed
    assert not tool_called("lookup").evaluate("no calls").passed
    assert tool_call_order([]).evaluate("no calls").passed


def test_tool_argument_failures_are_private(sample_request: PromptRequest) -> None:
    secret = "sk-proj-" + "aBcDeFgHiJkLmNoPqRsTuVwX"
    response = MockProvider(tool_calls=[{"name": secret, "arguments": "broken"}]).generate(
        sample_request
    )
    for assertion in (tool_called(secret, {}), tool_call_order(["lookup"])):
        result = assertion.evaluate(response)
        assert not result.passed
        assert secret not in result.model_dump_json()


def test_provider_tool_normalization() -> None:
    args = {"city": "Delhi"}
    call = {"name": "weather", "arguments": args}
    openai = OpenAIProvider(api_key="test")
    anthropic = AnthropicProvider(api_key="test")
    ollama = OllamaProvider()
    with openai, anthropic, ollama:
        message = {
            "content": None,
            "tool_calls": [{"function": {"name": "weather", "arguments": '{"city":"Delhi"}'}}],
        }
        responses = [
            openai._parse_chat_response({"choices": [{"message": message}]}, "test", 0),
            anthropic._parse_response(
                {
                    "content": [
                        {"type": "text", "text": "Hi"},
                        {"type": "tool_use", "name": "weather", "input": args},
                    ]
                },
                "test",
                0,
            ),
            ollama._parse_chat_response(
                {"message": {"content": "", "tool_calls": [{"function": call}]}}, "test", 0
            ),
        ]
    for response in responses:
        assert response.raw_metadata["tool_calls"] == [call]
        assert tool_called("weather", {"required": ["city"]}).evaluate(response).passed
