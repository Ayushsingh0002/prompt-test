"""Deterministic model pricing table and USD cost estimation.

All pricing calculations are purely local, deterministic, and perform zero
network calls. Prices are denominated in USD per 1,000,000 tokens.
"""

from __future__ import annotations

from dataclasses import dataclass

from prompt_test.types import TokenUsage


@dataclass(frozen=True, slots=True)
class ModelPricing:
    """Token pricing for a single LLM model in USD per 1M tokens."""

    input_per_million: float
    output_per_million: float

    def __post_init__(self) -> None:
        if self.input_per_million < 0.0:
            msg = f"input_per_million must be >= 0.0, got {self.input_per_million}"
            raise ValueError(msg)
        if self.output_per_million < 0.0:
            msg = f"output_per_million must be >= 0.0, got {self.output_per_million}"
            raise ValueError(msg)


_FREE_PRICING = ModelPricing(input_per_million=0.0, output_per_million=0.0)

_FREE_PROVIDER_PREFIXES: frozenset[str] = frozenset({"mock", "ollama", "local"})

# Pricing table in USD per 1,000,000 input / output tokens.
MODEL_PRICING: dict[str, ModelPricing] = {
    # OpenAI
    "gpt-4o": ModelPricing(input_per_million=2.50, output_per_million=10.00),
    "gpt-4o-mini": ModelPricing(input_per_million=0.15, output_per_million=0.60),
    "gpt-4.1": ModelPricing(input_per_million=2.00, output_per_million=8.00),
    "gpt-4.1-mini": ModelPricing(input_per_million=0.40, output_per_million=1.60),
    "gpt-4.1-nano": ModelPricing(input_per_million=0.10, output_per_million=0.40),
    "gpt-4-turbo": ModelPricing(input_per_million=10.00, output_per_million=30.00),
    "gpt-3.5-turbo": ModelPricing(input_per_million=0.50, output_per_million=1.50),
    "o1": ModelPricing(input_per_million=15.00, output_per_million=60.00),
    "o1-mini": ModelPricing(input_per_million=1.10, output_per_million=4.40),
    "o3-mini": ModelPricing(input_per_million=1.10, output_per_million=4.40),
    "text-embedding-3-small": ModelPricing(input_per_million=0.02, output_per_million=0.0),
    "text-embedding-3-large": ModelPricing(input_per_million=0.13, output_per_million=0.0),
    # Anthropic
    "claude-3-5-sonnet-latest": ModelPricing(input_per_million=3.00, output_per_million=15.00),
    "claude-3-5-sonnet": ModelPricing(input_per_million=3.00, output_per_million=15.00),
    "claude-3-5-haiku-latest": ModelPricing(input_per_million=0.80, output_per_million=4.00),
    "claude-3-5-haiku": ModelPricing(input_per_million=0.80, output_per_million=4.00),
    "claude-3-7-sonnet-latest": ModelPricing(input_per_million=3.00, output_per_million=15.00),
    "claude-3-7-sonnet": ModelPricing(input_per_million=3.00, output_per_million=15.00),
    "claude-sonnet-4": ModelPricing(input_per_million=3.00, output_per_million=15.00),
    "claude-opus-4": ModelPricing(input_per_million=15.00, output_per_million=75.00),
    "claude-3-opus": ModelPricing(input_per_million=15.00, output_per_million=75.00),
    "claude-3-haiku": ModelPricing(input_per_million=0.25, output_per_million=1.25),
    # Google Gemini
    "gemini-2.5-pro": ModelPricing(input_per_million=1.25, output_per_million=10.00),
    "gemini-2.5-flash": ModelPricing(input_per_million=0.15, output_per_million=0.60),
    "gemini-2.0-flash": ModelPricing(input_per_million=0.10, output_per_million=0.40),
    "gemini-2.0-flash-lite": ModelPricing(input_per_million=0.075, output_per_million=0.30),
    "gemini-1.5-pro": ModelPricing(input_per_million=1.25, output_per_million=5.00),
    "gemini-1.5-flash": ModelPricing(input_per_million=0.075, output_per_million=0.30),
    "text-embedding-004": ModelPricing(input_per_million=0.0, output_per_million=0.0),
    # Local / Ollama / Mock defaults
    "mock": _FREE_PRICING,
    "echo": _FREE_PRICING,
    "default": _FREE_PRICING,
    "llama3.2": _FREE_PRICING,
    "llama3.1": _FREE_PRICING,
    "llama3": _FREE_PRICING,
    "mistral": _FREE_PRICING,
    "qwen2.5": _FREE_PRICING,
    "phi3": _FREE_PRICING,
    "nomic-embed-text": _FREE_PRICING,
}


def register_model_pricing(
    model: str,
    input_per_million: float,
    output_per_million: float,
) -> ModelPricing:
    """Register or override token pricing for *model* (USD per 1M tokens).

    Args:
        model: Model identifier (e.g. ``"gpt-4o-mini"`` or ``"openai:gpt-4o-mini"``).
        input_per_million: Input token cost in USD per 1,000,000 tokens.
        output_per_million: Output token cost in USD per 1,000,000 tokens.

    Returns:
        The registered :class:`ModelPricing` instance.
    """
    normalized = model.strip().lower()
    if not normalized:
        msg = "Model name must not be empty."
        raise ValueError(msg)
    pricing = ModelPricing(
        input_per_million=input_per_million,
        output_per_million=output_per_million,
    )
    MODEL_PRICING[normalized] = pricing
    return pricing


def get_model_pricing(model: str) -> ModelPricing | None:
    """Look up pricing for *model*, supporting ``provider:model`` and dated variants.

    Returns ``ModelPricing(0.0, 0.0)`` for ``mock:*``, ``ollama:*``, and ``local:*``
    specs, or ``None`` if the model is unknown.
    """
    normalized = model.strip().lower()
    if not normalized:
        return None

    # Exact match (including explicit provider:model overrides)
    if normalized in MODEL_PRICING:
        return MODEL_PRICING[normalized]

    provider: str | None = None
    model_name = normalized
    if ":" in normalized:
        provider, model_name = normalized.split(":", 1)
        if provider in _FREE_PROVIDER_PREFIXES:
            return _FREE_PRICING
        if model_name in MODEL_PRICING:
            return MODEL_PRICING[model_name]

    # Longest-prefix match for versioned/dated model snapshots (e.g. gpt-4o-mini-2024-07-18)
    best_match: str | None = None
    for known_name in MODEL_PRICING:
        if (
            model_name.startswith(f"{known_name}-") or model_name.startswith(f"{known_name}:")
        ) and (best_match is None or len(known_name) > len(best_match)):
            best_match = known_name

    if best_match is not None:
        return MODEL_PRICING[best_match]

    return None


def estimate_cost(model: str, usage: TokenUsage) -> float:
    """Estimate the USD cost for *usage* on *model*.

    Returns ``0.0`` for local/mock/Ollama models or unknown models.
    """
    pricing = get_model_pricing(model)
    if pricing is None:
        return 0.0
    input_cost = (usage.prompt_tokens / 1_000_000.0) * pricing.input_per_million
    output_cost = (usage.completion_tokens / 1_000_000.0) * pricing.output_per_million
    return round(input_cost + output_cost, 10)
