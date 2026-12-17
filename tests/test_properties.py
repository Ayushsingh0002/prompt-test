"""Hypothesis property-based tests for core prompt-test invariants."""

from __future__ import annotations

import math

from hypothesis import given, settings
from hypothesis import strategies as st

from prompt_test.assertions import (
    cosine_similarity,
    lexical_cosine_similarity,
    max_cost,
    max_latency_ms,
    max_tokens,
)
from prompt_test.costs import estimate_cost
from prompt_test.flakiness import compute_flakiness_score
from prompt_test.security import redact_text
from prompt_test.types import PromptRequest, PromptResponse, TokenUsage


@given(
    prompt=st.text(min_size=1, max_size=200),
    model=st.text(min_size=1, max_size=40),
    trial_a=st.integers(min_value=0, max_value=100),
    trial_b=st.integers(min_value=0, max_value=100),
    meta_a=st.dictionaries(st.text(min_size=1, max_size=10), st.text(max_size=20), max_size=3),
    meta_b=st.dictionaries(st.text(min_size=1, max_size=10), st.text(max_size=20), max_size=3),
)
@settings(max_examples=50)
def test_cache_key_determinism_and_invariants(
    prompt: str,
    model: str,
    trial_a: int,
    trial_b: int,
    meta_a: dict[str, str],
    meta_b: dict[str, str],
) -> None:
    """Cache keys are deterministic SHA-256 hex, ignore metadata, and salt stochastic trials."""
    req_det_a = PromptRequest(
        prompt=prompt, model=model, temperature=0.0, trial_index=trial_a, metadata=meta_a
    )
    req_det_b = PromptRequest(
        prompt=prompt, model=model, temperature=0.0, trial_index=trial_b, metadata=meta_b
    )

    key_a = req_det_a.cache_key()
    key_b = req_det_b.cache_key()
    assert len(key_a) == 64
    assert all(ch in "0123456789abcdef" for ch in key_a)
    assert key_a == key_b

    if trial_a != trial_b:
        req_stoch_a = PromptRequest(
            prompt=prompt, model=model, temperature=0.7, trial_index=trial_a
        )
        req_stoch_b = PromptRequest(
            prompt=prompt, model=model, temperature=0.7, trial_index=trial_b
        )
        assert req_stoch_a.cache_key() != req_stoch_b.cache_key()


@given(pass_rate=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False))
@settings(max_examples=100)
def test_flakiness_score_bounds_and_symmetry(pass_rate: float) -> None:
    """Flakiness score is always in [0, 1] and symmetric around 0.5."""
    score = compute_flakiness_score(pass_rate)
    mirror = compute_flakiness_score(1.0 - pass_rate)
    assert 0.0 <= score <= 1.0
    assert math.isclose(score, mirror, abs_tol=1e-9)


@given(
    prefix=st.text(max_size=50),
    suffix=st.text(max_size=50),
    token_body=st.text(
        alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        min_size=24,
        max_size=40,
    ),
)
@settings(max_examples=50)
def test_redaction_idempotency_and_secret_removal(
    prefix: str, suffix: str, token_body: str
) -> None:
    """Redaction is idempotent and always removes embedded OpenAI keys."""
    secret = f"sk-proj-{token_body}"
    text = f"{prefix} {secret} {suffix}"
    once = redact_text(text)
    twice = redact_text(once)
    assert secret not in once
    assert once == twice


@given(
    vec_a=st.lists(
        st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=16,
    ),
    vec_b=st.lists(
        st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=16,
    ),
)
@settings(max_examples=60)
def test_cosine_similarity_bounds_and_symmetry(vec_a: list[float], vec_b: list[float]) -> None:
    """Cosine similarity is bounded in [-1, 1], symmetric, and 1.0 for non-zero self."""
    n = min(len(vec_a), len(vec_b))
    a = vec_a[:n]
    b = vec_b[:n]
    sim_ab = cosine_similarity(a, b)
    sim_ba = cosine_similarity(b, a)
    assert -1.0 <= sim_ab <= 1.0
    assert math.isclose(sim_ab, sim_ba, abs_tol=1e-9)

    if any(x != 0.0 for x in a):
        assert math.isclose(cosine_similarity(a, a), 1.0, abs_tol=1e-9)


@given(text_a=st.text(max_size=80), text_b=st.text(max_size=80))
@settings(max_examples=50)
def test_lexical_similarity_bounds_and_symmetry(text_a: str, text_b: str) -> None:
    """Lexical cosine similarity is always in [0, 1] and symmetric."""
    sim_ab = lexical_cosine_similarity(text_a, text_b)
    sim_ba = lexical_cosine_similarity(text_b, text_a)
    assert 0.0 <= sim_ab <= 1.0
    assert math.isclose(sim_ab, sim_ba, abs_tol=1e-9)
    assert lexical_cosine_similarity(text_a, text_a) == 1.0


@given(
    prompt_tokens=st.integers(min_value=0, max_value=100_000),
    completion_tokens=st.integers(min_value=0, max_value=100_000),
    token_limit=st.integers(min_value=0, max_value=200_000),
    latency=st.floats(min_value=0.0, max_value=10_000.0, allow_nan=False, allow_infinity=False),
    latency_limit=st.floats(
        min_value=0.0, max_value=10_000.0, allow_nan=False, allow_infinity=False
    ),
    cost_limit=st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=60)
def test_budget_assertions_and_cost_monotonicity(
    prompt_tokens: int,
    completion_tokens: int,
    token_limit: int,
    latency: float,
    latency_limit: float,
    cost_limit: float,
) -> None:
    """Budget assertions pass iff actual <= limit and cost estimation is non-negative."""
    usage = TokenUsage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
    cost = estimate_cost("gpt-4o-mini", usage)
    assert cost >= 0.0
    assert estimate_cost("ollama:llama3.2", usage) == 0.0

    resp = PromptResponse(
        content="ok",
        model="gpt-4o-mini",
        provider="openai",
        usage=usage,
        latency_ms=latency,
        cost_usd=cost,
    )
    assert max_tokens(token_limit).evaluate(resp).passed == (usage.total_tokens <= token_limit)
    assert max_latency_ms(latency_limit).evaluate(resp).passed == (latency <= latency_limit)
    assert max_cost(cost_limit).evaluate(resp).passed == (cost <= cost_limit)
