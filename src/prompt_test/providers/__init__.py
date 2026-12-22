"""LLM and embedding provider implementations and factory registry."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from prompt_test.config import parse_model_spec
from prompt_test.providers.anthropic import AnthropicProvider
from prompt_test.providers.base import (
    HTTPProviderBase,
    ProviderAuthError,
    ProviderTimeoutError,
    RetryConfig,
    sanitize_error_message,
)
from prompt_test.providers.gemini import GeminiProvider
from prompt_test.providers.mock import MockProvider
from prompt_test.providers.ollama import OllamaProvider
from prompt_test.providers.openai import (
    GroqProvider,
    LMStudioProvider,
    OpenAIProvider,
    TogetherProvider,
    VLLMProvider,
)
from prompt_test.types import BaseProvider, PromptTestConfig, ProviderNotFoundError

ProviderBuilder = Callable[..., BaseProvider]


class ProviderRegistry:
    """Registry mapping provider names to builder callables."""

    def __init__(self) -> None:
        self._builders: dict[str, ProviderBuilder] = {
            "mock": MockProvider,
            "ollama": OllamaProvider,
            "openai": OpenAIProvider,
            "anthropic": AnthropicProvider,
            "gemini": GeminiProvider,
            "groq": GroqProvider,
            "together": TogetherProvider,
            "vllm": VLLMProvider,
            "lmstudio": LMStudioProvider,
        }

    def register(self, name: str, builder: ProviderBuilder) -> None:
        """Register a custom provider builder under *name*."""
        normalized = name.strip().lower()
        if not normalized:
            msg = "Provider name must not be empty."
            raise ValueError(msg)
        self._builders[normalized] = builder

    def names(self) -> tuple[str, ...]:
        """Return sorted registered provider names."""
        return tuple(sorted(self._builders))

    def get(self, name: str) -> ProviderBuilder:
        """Return the builder registered for *name* or raise :class:`ProviderNotFoundError`."""
        normalized = name.strip().lower()
        builder = self._builders.get(normalized)
        if builder is None:
            available = ", ".join(self.names())
            msg = f"Unknown provider {name!r}. Registered providers: {available}."
            raise ProviderNotFoundError(msg, provider=normalized)
        return builder

    def create(
        self,
        config: PromptTestConfig | str | None = None,
        *,
        model_spec: str | None = None,
        **kwargs: Any,
    ) -> BaseProvider:
        """Instantiate a :class:`BaseProvider` from *config* or a ``provider:model`` spec."""
        if isinstance(config, str):
            effective_config = PromptTestConfig(default_model=config)
        elif config is None:
            effective_config = PromptTestConfig()
        else:
            effective_config = config

        raw_spec = model_spec or effective_config.default_model
        provider_name, model_name = parse_model_spec(raw_spec)
        builder = self.get(provider_name)

        init_kwargs: dict[str, Any] = dict(kwargs)
        init_kwargs.setdefault("default_model", model_name)

        if provider_name != "mock":
            init_kwargs.setdefault("timeout_seconds", effective_config.request_timeout_seconds)
            init_kwargs.setdefault(
                "retry_config",
                RetryConfig(max_retries=effective_config.max_retries),
            )

        return builder(**init_kwargs)


DEFAULT_REGISTRY = ProviderRegistry()


def create_provider(
    config: PromptTestConfig | str | None = None,
    *,
    model_spec: str | None = None,
    **kwargs: Any,
) -> BaseProvider:
    """Create a :class:`BaseProvider` from a :class:`PromptTestConfig` or model spec.

    Args:
        config: Either a :class:`PromptTestConfig`, a ``"provider:model"`` string
            (e.g. ``"ollama:llama3.2"``, ``"openai:gpt-4o-mini"``, ``"mock:echo"``),
            or ``None`` (defaults to ``mock:echo``).
        model_spec: Optional override ``"provider:model"`` spec.
        **kwargs: Additional keyword arguments forwarded to the provider constructor.

    Returns:
        An initialized :class:`BaseProvider` instance.
    """
    return DEFAULT_REGISTRY.create(config, model_spec=model_spec, **kwargs)


__all__ = [
    "DEFAULT_REGISTRY",
    "AnthropicProvider",
    "GeminiProvider",
    "GroqProvider",
    "HTTPProviderBase",
    "LMStudioProvider",
    "MockProvider",
    "OllamaProvider",
    "OpenAIProvider",
    "ProviderAuthError",
    "ProviderBuilder",
    "ProviderRegistry",
    "ProviderTimeoutError",
    "RetryConfig",
    "TogetherProvider",
    "VLLMProvider",
    "create_provider",
    "sanitize_error_message",
]
