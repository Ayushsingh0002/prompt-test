"""Optional OpenAI provider using ``httpx`` with secret-safe error handling."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import httpx

from prompt_test.config import resolve_provider_api_key
from prompt_test.costs import estimate_cost
from prompt_test.providers._tool_calls import tool_metadata
from prompt_test.providers.base import HTTPProviderBase, RetryConfig
from prompt_test.types import (
    PromptRequest,
    PromptResponse,
    ProviderConfigError,
    ProviderError,
    TokenUsage,
)


class OpenAIProvider(HTTPProviderBase):
    """LLM and embedding provider for the OpenAI Chat Completions & Embeddings APIs.

    Reads ``OPENAI_API_KEY`` from the environment when *api_key* is omitted.
    API keys are never logged, serialized, or included in exception messages.
    """

    name: str = "openai"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        default_model: str = "gpt-4o-mini",
        default_embedding_model: str = "text-embedding-3-small",
        organization: str | None = None,
        timeout_seconds: float = 60.0,
        retry_config: RetryConfig | None = None,
        client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
    ) -> None:
        """Initialize an :class:`OpenAIProvider`.

        Raises:
            ProviderConfigError: If no API key is provided or found in
                ``OPENAI_API_KEY``.
        """
        resolved_key = api_key if api_key is not None else resolve_provider_api_key("openai")
        if not resolved_key or not resolved_key.strip():
            msg = (
                "Missing OpenAI API key. Set the OPENAI_API_KEY environment variable "
                "or pass api_key explicitly."
            )
            raise ProviderConfigError(msg, provider=self.name)

        self._api_key = resolved_key.strip()
        self._organization = organization
        self._default_embedding_model = default_embedding_model
        super().__init__(
            base_url=base_url,
            default_model=default_model,
            timeout_seconds=timeout_seconds,
            retry_config=retry_config,
            secrets=(self._api_key,),
            client=client,
            async_client=async_client,
        )

    def _build_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }
        if self._organization:
            headers["OpenAI-Organization"] = self._organization
        return headers

    def _resolve_model(self, request: PromptRequest) -> str:
        if request.model == "default":
            return self._default_model
        return request.model

    def _build_chat_payload(self, request: PromptRequest, model: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in request.to_messages()],
            "temperature": request.temperature,
        }
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        if request.seed is not None:
            payload["seed"] = request.seed
        if request.stop:
            payload["stop"] = list(request.stop)
        if request.response_format is not None:
            payload["response_format"] = request.response_format
        return payload

    def _parse_chat_response(
        self,
        data: dict[str, Any],
        requested_model: str,
        latency_ms: float,
    ) -> PromptResponse:
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            msg = "OpenAI response missing 'choices'."
            raise ProviderError(msg, provider=self.name)

        first = choices[0]
        if not isinstance(first, dict):
            msg = "OpenAI response contained malformed choice entry."
            raise ProviderError(msg, provider=self.name)
        message = first.get("message")
        if not isinstance(message, dict):
            msg = "OpenAI response choice missing 'message'."
            raise ProviderError(msg, provider=self.name)

        content = message.get("content")
        if content is None:
            content = ""
        elif not isinstance(content, str):
            msg = "OpenAI response 'message.content' must be a string."
            raise ProviderError(msg, provider=self.name)

        raw_usage = data.get("usage")
        if isinstance(raw_usage, dict):
            usage = TokenUsage(
                prompt_tokens=max(int(raw_usage.get("prompt_tokens") or 0), 0),
                completion_tokens=max(int(raw_usage.get("completion_tokens") or 0), 0),
                total_tokens=max(int(raw_usage.get("total_tokens") or 0), 0),
            )
        else:
            usage = TokenUsage()

        model_name = str(data.get("model") or requested_model)
        finish_reason = first.get("finish_reason")
        return PromptResponse(
            content=content,
            model=model_name,
            provider=self.name,
            usage=usage,
            latency_ms=latency_ms,
            cost_usd=self.estimate_cost(model_name, usage),
            cached=False,
            finish_reason=str(finish_reason) if finish_reason is not None else None,
            raw_metadata={
                **({"id": str(data["id"])} if "id" in data else {}),
                **tool_metadata(message.get("tool_calls") or [message.get("function_call")]),
            },
        )

    def _parse_embeddings_response(self, data: dict[str, Any]) -> list[list[float]]:
        items = data.get("data")
        if not isinstance(items, list):
            msg = "OpenAI embeddings response missing 'data' list."
            raise ProviderError(msg, provider=self.name)

        indexed: list[tuple[int, list[float]]] = []
        for idx, entry in enumerate(items):
            if not isinstance(entry, dict) or not isinstance(entry.get("embedding"), list):
                msg = "OpenAI embeddings response entry missing 'embedding' list."
                raise ProviderError(msg, provider=self.name)
            order = int(entry.get("index", idx))
            indexed.append((order, [float(x) for x in entry["embedding"]]))
        indexed.sort(key=lambda pair: pair[0])
        return [vec for _, vec in indexed]

    def generate(self, request: PromptRequest) -> PromptResponse:
        """Synchronously send *request* to OpenAI ``/chat/completions``."""
        model = self._resolve_model(request)
        payload = self._build_chat_payload(request, model)
        started = time.perf_counter()
        data = self._request_json_sync("POST", "/chat/completions", json_body=payload)
        latency_ms = (time.perf_counter() - started) * 1000.0
        return self._parse_chat_response(data, model, latency_ms)

    async def agenerate(self, request: PromptRequest) -> PromptResponse:
        """Asynchronously send *request* to OpenAI ``/chat/completions``."""
        model = self._resolve_model(request)
        payload = self._build_chat_payload(request, model)
        started = time.perf_counter()
        data = await self._request_json_async("POST", "/chat/completions", json_body=payload)
        latency_ms = (time.perf_counter() - started) * 1000.0
        return self._parse_chat_response(data, model, latency_ms)

    def embed(self, texts: Sequence[str], model: str | None = None) -> list[list[float]]:
        """Synchronously generate embeddings via OpenAI ``/embeddings``."""
        if not texts:
            return []
        embed_model = model or self._default_embedding_model
        data = self._request_json_sync(
            "POST",
            "/embeddings",
            json_body={"model": embed_model, "input": list(texts)},
        )
        return self._parse_embeddings_response(data)

    async def aembed(self, texts: Sequence[str], model: str | None = None) -> list[list[float]]:
        """Asynchronously generate embeddings via OpenAI ``/embeddings``."""
        if not texts:
            return []
        embed_model = model or self._default_embedding_model
        data = await self._request_json_async(
            "POST",
            "/embeddings",
            json_body={"model": embed_model, "input": list(texts)},
        )
        return self._parse_embeddings_response(data)

    def estimate_cost(self, model: str, usage: TokenUsage) -> float:
        """Estimate USD cost for *usage* on OpenAI *model*."""
        return estimate_cost(f"{self.name}:{model}", usage)


class GroqProvider(OpenAIProvider):
    """OpenAI-compatible provider preset for Groq Cloud.

    Reads ``GROQ_API_KEY`` from the environment when *api_key* is omitted.
    Default base URL: ``https://api.groq.com/openai/v1``
    Default model: ``llama-3.3-70b-versatile``
    """

    name: str = "groq"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = "https://api.groq.com/openai/v1",
        default_model: str = "llama-3.3-70b-versatile",
        default_embedding_model: str = "text-embedding-3-small",
        organization: str | None = None,
        timeout_seconds: float = 60.0,
        retry_config: RetryConfig | None = None,
        client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
    ) -> None:
        resolved_key = api_key if api_key is not None else resolve_provider_api_key("groq")
        if not resolved_key or not resolved_key.strip():
            msg = (
                "Missing Groq API key. Set the GROQ_API_KEY environment variable "
                "or pass api_key explicitly."
            )
            raise ProviderConfigError(msg, provider=self.name)
        super().__init__(
            api_key=resolved_key,
            base_url=base_url,
            default_model=default_model,
            default_embedding_model=default_embedding_model,
            organization=organization,
            timeout_seconds=timeout_seconds,
            retry_config=retry_config,
            client=client,
            async_client=async_client,
        )


class TogetherProvider(OpenAIProvider):
    """OpenAI-compatible provider preset for Together AI.

    Reads ``TOGETHER_API_KEY`` or ``TOGETHERAI_API_KEY`` from env when omitted.
    Default base URL: ``https://api.together.xyz/v1``
    Default model: ``meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo``
    """

    name: str = "together"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = "https://api.together.xyz/v1",
        default_model: str = "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
        default_embedding_model: str = "BAAI/bge-large-en-v1.5",
        organization: str | None = None,
        timeout_seconds: float = 60.0,
        retry_config: RetryConfig | None = None,
        client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
    ) -> None:
        resolved_key = (
            api_key
            if api_key is not None
            else (resolve_provider_api_key("together") or resolve_provider_api_key("togetherai"))
        )
        if not resolved_key or not resolved_key.strip():
            msg = (
                "Missing Together API key. Set the TOGETHER_API_KEY environment variable "
                "or pass api_key explicitly."
            )
            raise ProviderConfigError(msg, provider=self.name)
        super().__init__(
            api_key=resolved_key,
            base_url=base_url,
            default_model=default_model,
            default_embedding_model=default_embedding_model,
            organization=organization,
            timeout_seconds=timeout_seconds,
            retry_config=retry_config,
            client=client,
            async_client=async_client,
        )


class VLLMProvider(OpenAIProvider):
    """OpenAI-compatible provider preset for local or remote vLLM servers.

    Reads ``VLLM_API_KEY`` from env (defaults to ``"EMPTY"`` if omitted).
    Default base URL: ``http://localhost:8000/v1``
    Default model: ``default``
    """

    name: str = "vllm"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = "http://localhost:8000/v1",
        default_model: str = "default",
        default_embedding_model: str = "default",
        organization: str | None = None,
        timeout_seconds: float = 60.0,
        retry_config: RetryConfig | None = None,
        client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
    ) -> None:
        resolved_key = (
            api_key if api_key is not None else (resolve_provider_api_key("vllm") or "EMPTY")
        )
        super().__init__(
            api_key=resolved_key,
            base_url=base_url,
            default_model=default_model,
            default_embedding_model=default_embedding_model,
            organization=organization,
            timeout_seconds=timeout_seconds,
            retry_config=retry_config,
            client=client,
            async_client=async_client,
        )


class LMStudioProvider(OpenAIProvider):
    """OpenAI-compatible provider preset for local LM Studio servers.

    Reads ``LMSTUDIO_API_KEY`` from env (defaults to ``"lm-studio"`` if omitted).
    Default base URL: ``http://localhost:1234/v1``
    Default model: ``default``
    """

    name: str = "lmstudio"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = "http://localhost:1234/v1",
        default_model: str = "default",
        default_embedding_model: str = "default",
        organization: str | None = None,
        timeout_seconds: float = 60.0,
        retry_config: RetryConfig | None = None,
        client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
    ) -> None:
        resolved_key = (
            api_key
            if api_key is not None
            else (resolve_provider_api_key("lmstudio") or "lm-studio")
        )
        super().__init__(
            api_key=resolved_key,
            base_url=base_url,
            default_model=default_model,
            default_embedding_model=default_embedding_model,
            organization=organization,
            timeout_seconds=timeout_seconds,
            retry_config=retry_config,
            client=client,
            async_client=async_client,
        )
