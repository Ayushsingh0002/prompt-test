"""Deterministic offline MockProvider for fast, zero-cost prompt tests."""

from __future__ import annotations

import asyncio
import hashlib
import math
import re
import time
from collections.abc import Callable, Mapping, Sequence

from prompt_test.costs import estimate_cost
from prompt_test.providers._tool_calls import tool_metadata
from prompt_test.types import BaseProvider, PromptRequest, PromptResponse, TokenUsage

RuleResponder = str | Callable[[PromptRequest], str]
MockRule = tuple[str | re.Pattern[str], RuleResponder]

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _extract_primary_prompt(request: PromptRequest) -> str:
    if request.prompt is not None:
        return request.prompt
    for msg in reversed(request.messages):
        if msg.role == "user":
            return msg.content
    return request.messages[-1].content if request.messages else ""


def _estimate_tokens(text: str) -> int:
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, len(stripped.split()))


def _deterministic_embedding(text: str, dim: int) -> list[float]:
    """Compute a deterministic L2-normalized bag-of-tokens/ngrams embedding."""
    vector = [0.0] * dim
    lowered = text.lower().strip()
    tokens = _TOKEN_RE.findall(lowered)

    features: list[str] = []
    for tok in tokens:
        features.append(f"w:{tok}")
        if len(tok) >= 3:
            for idx in range(len(tok) - 2):
                features.append(f"c:{tok[idx : idx + 3]}")

    if not features:
        vector[0] = 1.0
        return vector

    for feature in features:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        raw_int = int.from_bytes(digest, "big")
        bucket = raw_int % dim
        sign = 1.0 if ((raw_int >> 1) & 1) == 0 else -1.0
        vector[bucket] += sign

    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        vector[0] = 1.0
        return vector
    return [v / norm for v in vector]


class MockProvider(BaseProvider):
    """Deterministic in-memory LLM and embedding provider for offline testing.

    Supports exact prompt-to-response mappings, regex/callable rules, a custom
    fallback handler, simulated latency, call recording, and deterministic
    embeddings for ``semantic_similar`` assertions.
    """

    name: str = "mock"

    def __init__(
        self,
        *,
        default_model: str = "echo",
        default_response: str | None = None,
        responses: Mapping[str, str] | None = None,
        rules: Sequence[MockRule] | None = None,
        handler: Callable[[PromptRequest], str] | None = None,
        latency_ms: float = 0.0,
        tool_calls: Sequence[dict[str, object]] = (),
        simulate_delay: bool = False,
        embedding_dim: int = 64,
        embeddings: Mapping[str, Sequence[float]] | None = None,
    ) -> None:
        """Initialize a :class:`MockProvider`.

        Args:
            default_model: Model label reported when a request uses ``"default"``.
                When ``"echo"`` and no explicit *default_response* is provided,
                unmatched prompts are echoed back verbatim.
            default_response: Static fallback response when no exact match, rule,
                or handler matches.
            responses: Exact prompt-text to response-text mapping.
            rules: Ordered sequence of ``(pattern, response_or_callable)`` pairs
                evaluated via ``re.search`` against the prompt text.
            handler: Optional catch-all callable ``(PromptRequest) -> str``.
            latency_ms: Reported latency in milliseconds.
            tool_calls: Ordered name and arguments dictionaries returned on each call.
            simulate_delay: When ``True`` and ``latency_ms > 0``, sleeps for
                ``latency_ms`` milliseconds on each call.
            embedding_dim: Dimension of generated deterministic embeddings.
            embeddings: Optional exact text-to-vector overrides for ``embed``.
        """
        if latency_ms < 0.0:
            msg = f"latency_ms must be >= 0.0, got {latency_ms}"
            raise ValueError(msg)
        if embedding_dim < 1:
            msg = f"embedding_dim must be >= 1, got {embedding_dim}"
            raise ValueError(msg)

        self._default_model = default_model
        self._default_response = default_response
        self._responses: dict[str, str] = dict(responses) if responses else {}
        self._rules: list[tuple[re.Pattern[str], RuleResponder]] = [
            (re.compile(pat) if isinstance(pat, str) else pat, responder)
            for pat, responder in (rules or ())
        ]
        self._handler = handler
        self._latency_ms = latency_ms
        self._tool_calls = tool_calls
        self._simulate_delay = simulate_delay
        self._embedding_dim = embedding_dim
        self._embeddings: dict[str, list[float]] = (
            {k: [float(x) for x in v] for k, v in embeddings.items()} if embeddings else {}
        )
        self.calls: list[PromptRequest] = []
        self.embed_calls: list[list[str]] = []

    def reset(self) -> None:
        """Clear recorded generation and embedding calls."""
        self.calls.clear()
        self.embed_calls.clear()

    def _resolve_content(self, request: PromptRequest, prompt_text: str, model: str) -> str:
        if prompt_text in self._responses:
            return self._responses[prompt_text]

        for pattern, responder in self._rules:
            if pattern.search(prompt_text) is not None:
                return responder(request) if callable(responder) else responder

        if self._handler is not None:
            return self._handler(request)

        if self._default_response is not None:
            return self._default_response

        if model.lower() == "echo":
            return prompt_text

        return "Mock response"

    def _build_response(self, request: PromptRequest) -> PromptResponse:
        model = self._default_model if request.model == "default" else request.model
        prompt_text = _extract_primary_prompt(request)
        content = self._resolve_content(request, prompt_text, model)

        all_input = " ".join(m.content for m in request.to_messages())
        prompt_tokens = _estimate_tokens(all_input)
        completion_tokens = _estimate_tokens(content)
        usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )

        return PromptResponse(
            content=content,
            model=model,
            provider=self.name,
            usage=usage,
            latency_ms=self._latency_ms,
            cost_usd=self.estimate_cost(model, usage),
            cached=False,
            finish_reason="stop",
            raw_metadata={**({"mock": True}), **tool_metadata(self._tool_calls)},
        )

    def generate(self, request: PromptRequest) -> PromptResponse:
        """Synchronously return a deterministic mock :class:`PromptResponse`."""
        self.calls.append(request)
        if self._simulate_delay and self._latency_ms > 0.0:
            time.sleep(self._latency_ms / 1000.0)
        return self._build_response(request)

    async def agenerate(self, request: PromptRequest) -> PromptResponse:
        """Asynchronously return a deterministic mock :class:`PromptResponse`."""
        self.calls.append(request)
        if self._simulate_delay and self._latency_ms > 0.0:
            await asyncio.sleep(self._latency_ms / 1000.0)
        return self._build_response(request)

    def embed(self, texts: Sequence[str], model: str | None = None) -> list[list[float]]:
        """Return deterministic normalized mock embeddings for *texts*."""
        del model
        batch = list(texts)
        self.embed_calls.append(batch)
        return [
            list(self._embeddings[text])
            if text in self._embeddings
            else _deterministic_embedding(text, self._embedding_dim)
            for text in batch
        ]

    async def aembed(self, texts: Sequence[str], model: str | None = None) -> list[list[float]]:
        """Asynchronously return deterministic normalized mock embeddings for *texts*."""
        return self.embed(texts, model=model)

    def estimate_cost(self, model: str, usage: TokenUsage) -> float:
        """Return ``0.0`` (mock provider has zero API cost)."""
        return estimate_cost(f"{self.name}:{model}", usage)

    def __repr__(self) -> str:
        return (
            f"MockProvider(default_model={self._default_model!r}, "
            f"responses={len(self._responses)}, rules={len(self._rules)})"
        )
