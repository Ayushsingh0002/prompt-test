"""Semantic similarity assertions with provider, optional neural, and local fallbacks."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

from prompt_test.assertions.base import Assertion
from prompt_test.types import AssertionResult, EmbeddingProvider, PromptResponse

EmbedCallable = Callable[[Sequence[str]], Sequence[Sequence[float]]]
EmbedderInput = EmbeddingProvider | EmbedCallable | str | None

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_SENTENCE_TRANSFORMER_CACHE: dict[str, Any] = {}
_DEFAULT_ST_MODEL = "all-MiniLM-L6-v2"


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two numeric vectors.

    Returns ``0.0`` if either vector is empty or has zero norm.
    Raises ``ValueError`` if vector lengths differ.
    """
    if len(vec_a) != len(vec_b):
        msg = f"Embedding vector length mismatch: {len(vec_a)} != {len(vec_b)}."
        raise ValueError(msg)
    if not vec_a:
        return 0.0

    floats_a = [float(a) for a in vec_a]
    floats_b = [float(b) for b in vec_b]
    scale_a = max(abs(x) for x in floats_a)
    scale_b = max(abs(x) for x in floats_b)
    if scale_a <= 0.0 or scale_b <= 0.0 or not (math.isfinite(scale_a) and math.isfinite(scale_b)):
        return 0.0

    dot = 0.0
    norm_a_sq = 0.0
    norm_b_sq = 0.0
    for fa, fb in zip(floats_a, floats_b, strict=True):
        na = fa / scale_a
        nb = fb / scale_b
        dot += na * nb
        norm_a_sq += na * na
        norm_b_sq += nb * nb

    if norm_a_sq <= 0.0 or norm_b_sq <= 0.0:
        return 0.0

    raw = dot / (math.sqrt(norm_a_sq) * math.sqrt(norm_b_sq))
    return max(-1.0, min(1.0, raw))


def _counter_cosine(counts_a: Counter[str], counts_b: Counter[str]) -> float:
    """Compute cosine similarity between two sparse string frequency counters."""
    if not counts_a or not counts_b:
        return 0.0

    # Sublinear TF weighting (1 + log(tf)) prevents a single repeated word from dominating.
    weights_a = {k: 1.0 + math.log(v) for k, v in counts_a.items()}
    weights_b = {k: 1.0 + math.log(v) for k, v in counts_b.items()}

    norm_a = math.sqrt(sum(w * w for w in weights_a.values()))
    norm_b = math.sqrt(sum(w * w for w in weights_b.values()))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0

    smaller, larger = (
        (weights_a, weights_b) if len(weights_a) <= len(weights_b) else (weights_b, weights_a)
    )
    dot = sum(w * larger[k] for k, w in smaller.items() if k in larger)
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def _char_ngrams(text: str, n: int = 3) -> Counter[str]:
    """Extract normalized character n-grams from *text*."""
    normalized = " ".join(text.lower().split())
    if not normalized:
        return Counter()
    if len(normalized) < n:
        return Counter({normalized: 1})
    return Counter(normalized[i : i + n] for i in range(len(normalized) - n + 1))


def lexical_cosine_similarity(text_a: str, text_b: str) -> float:
    """Compute fast zero-dependency lexical + character n-gram cosine similarity."""
    if text_a == text_b:
        return 1.0
    if not text_a.strip() or not text_b.strip():
        return 0.0

    words_a = Counter(_TOKEN_RE.findall(text_a.lower()))
    words_b = Counter(_TOKEN_RE.findall(text_b.lower()))
    ngrams_a = _char_ngrams(text_a, n=3)
    ngrams_b = _char_ngrams(text_b, n=3)

    ngram_sim = _counter_cosine(ngrams_a, ngrams_b)
    if not words_a or not words_b:
        return ngram_sim

    word_sim = _counter_cosine(words_a, words_b)
    return max(0.0, min(1.0, 0.6 * word_sim + 0.4 * ngram_sim))


def _embed_with_sentence_transformers(
    texts: Sequence[str],
    model_name: str,
) -> list[list[float]]:
    """Lazily load a ``SentenceTransformer`` model and encode *texts*."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        msg = (
            "sentence-transformers is not installed. "
            "Install with: pip install 'pytest-prompt-test[semantic]'"
        )
        raise ImportError(msg) from exc

    encoder = _SENTENCE_TRANSFORMER_CACHE.get(model_name)
    if encoder is None:
        encoder = SentenceTransformer(model_name)
        _SENTENCE_TRANSFORMER_CACHE[model_name] = encoder

    raw_vectors = encoder.encode(list(texts))
    return [[float(x) for x in vec] for vec in raw_vectors]


def compute_similarity(
    text_a: str,
    text_b: str,
    *,
    embedder: EmbedderInput = None,
    model: str | None = None,
) -> tuple[float, str]:
    """Compute semantic similarity between *text_a* and *text_b*.

    Returns ``(score, backend_name)``.
    """
    if isinstance(embedder, str):
        if embedder == "sentence-transformers" or embedder.startswith("sentence-transformers:"):
            st_model = (
                embedder.split(":", 1)[1] if ":" in embedder else (model or _DEFAULT_ST_MODEL)
            )
            vecs = _embed_with_sentence_transformers([text_a, text_b], st_model)
            return cosine_similarity(vecs[0], vecs[1]), f"sentence-transformers:{st_model}"
        msg = (
            f"Unsupported string embedder spec {embedder!r}; "
            "expected 'sentence-transformers' or 'sentence-transformers:<model>'."
        )
        raise ValueError(msg)

    if isinstance(embedder, EmbeddingProvider):
        try:
            vecs = embedder.embed([text_a, text_b], model=model)
            provider_name = getattr(embedder, "name", "custom")
            return cosine_similarity(vecs[0], vecs[1]), f"provider:{provider_name}"
        except NotImplementedError:
            return lexical_cosine_similarity(text_a, text_b), "local_lexical_fallback"

    if callable(embedder):
        vecs_seq = embedder([text_a, text_b])
        if len(vecs_seq) != 2:
            msg = f"Custom embedder must return 2 vectors, got {len(vecs_seq)}."
            raise ValueError(msg)
        return cosine_similarity(vecs_seq[0], vecs_seq[1]), "callable_embedder"

    return lexical_cosine_similarity(text_a, text_b), "local_lexical"


def semantic_similar(
    expected: str,
    *,
    threshold: float = 0.8,
    embedder: EmbedderInput = None,
    model: str | None = None,
) -> Assertion:
    """Assert that response content is semantically similar to *expected*."""
    if not (0.0 <= threshold <= 1.0):
        msg = f"Similarity threshold must be in [0.0, 1.0], got {threshold}."
        raise ValueError(msg)

    def _evaluate(response: PromptResponse) -> AssertionResult:
        score, backend = compute_similarity(
            expected,
            response.content,
            embedder=embedder,
            model=model,
        )
        passed = score >= threshold
        message = (
            f"Semantic similarity {score:.4f} >= {threshold:.4f} (backend={backend})."
            if passed
            else f"Semantic similarity {score:.4f} < {threshold:.4f} (backend={backend})."
        )
        return AssertionResult(
            name="semantic_similar",
            passed=passed,
            score=score,
            threshold=threshold,
            message=message,
            details={"backend": backend},
        )

    return Assertion(name="semantic_similar", evaluator=_evaluate)


semantic_similarity = semantic_similar


def assert_semantic_similar(
    response: PromptResponse | str,
    expected: str,
    *,
    threshold: float = 0.8,
    embedder: EmbedderInput = None,
    model: str | None = None,
) -> AssertionResult:
    """Evaluate :func:`semantic_similar` and raise ``PromptAssertionError`` on failure."""
    return semantic_similar(
        expected,
        threshold=threshold,
        embedder=embedder,
        model=model,
    ).assert_pass(response)


assert_semantic_similarity = assert_semantic_similar
