"""Optional Anthropic Messages API provider using ``httpx``."""

from __future__ import annotations

import time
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


class AnthropicProvider(HTTPProviderBase):
    """LLM provider for the Anthropic Messages API (``/v1/messages``).

    Reads ``ANTHROPIC_API_KEY`` from the environment when *api_key* is omitted.
    API keys are never logged, serialized, or included in exception messages.
    """

    name: str = "anthropic"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = "https://api.anthropic.com/v1",
        default_model: str = "claude-3-5-haiku-latest",
        default_max_tokens: int = 1024,
        anthropic_version: str = "2023-06-01",
        timeout_seconds: float = 60.0,
        retry_config: RetryConfig | None = None,
        client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
    ) -> None:
        """Initialize an :class:`AnthropicProvider`.

        Raises:
            ProviderConfigError: If no API key is provided or found in
                ``ANTHROPIC_API_KEY``.
        """
        resolved_key = api_key if api_key is not None else resolve_provider_api_key("anthropic")
        if not resolved_key or not resolved_key.strip():
            msg = (
                "Missing Anthropic API key. Set the ANTHROPIC_API_KEY environment variable "
                "or pass api_key explicitly."
            )
            raise ProviderConfigError(msg, provider=self.name)

        self._api_key = resolved_key.strip()
        self._default_max_tokens = default_max_tokens
        self._anthropic_version = anthropic_version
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
        return {
            "Content-Type": "application/json",
            "x-api-key": self._api_key,
            "anthropic-version": self._anthropic_version,
        }

    def _resolve_model(self, request: PromptRequest) -> str:
        if request.model == "default":
            return self._default_model
        return request.model

    def _build_messages_payload(self, request: PromptRequest, model: str) -> dict[str, Any]:
        system_parts: list[str] = []
        chat_messages: list[dict[str, str]] = []

        for msg in request.to_messages():
            if msg.role == "system":
                system_parts.append(msg.content)
            else:
                role = "assistant" if msg.role == "assistant" else "user"
                chat_messages.append({"role": role, "content": msg.content})

        if not chat_messages:
            chat_messages.append({"role": "user", "content": ""})

        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": request.max_tokens or self._default_max_tokens,
            "messages": chat_messages,
            "temperature": request.temperature,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        if request.stop:
            payload["stop_sequences"] = list(request.stop)
        return payload

    def _parse_response(
        self,
        data: dict[str, Any],
        requested_model: str,
        latency_ms: float,
    ) -> PromptResponse:
        blocks = data.get("content")
        if not isinstance(blocks, list):
            msg = "Anthropic response missing 'content' list."
            raise ProviderError(msg, provider=self.name)

        text_parts: list[str] = []
        for block in blocks:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str):
                    text_parts.append(text)

        raw_usage = data.get("usage")
        if isinstance(raw_usage, dict):
            usage = TokenUsage(
                prompt_tokens=max(int(raw_usage.get("input_tokens") or 0), 0),
                completion_tokens=max(int(raw_usage.get("output_tokens") or 0), 0),
            )
        else:
            usage = TokenUsage()

        model_name = str(data.get("model") or requested_model)
        stop_reason = data.get("stop_reason")
        return PromptResponse(
            content="".join(text_parts),
            model=model_name,
            provider=self.name,
            usage=usage,
            latency_ms=latency_ms,
            cost_usd=self.estimate_cost(model_name, usage),
            cached=False,
            finish_reason=str(stop_reason) if stop_reason is not None else None,
            raw_metadata={
                **({"id": str(data["id"])} if "id" in data else {}),
                **tool_metadata(blocks, anthropic=True),
            },
        )

    def generate(self, request: PromptRequest) -> PromptResponse:
        """Synchronously send *request* to Anthropic ``/messages``."""
        model = self._resolve_model(request)
        payload = self._build_messages_payload(request, model)
        started = time.perf_counter()
        data = self._request_json_sync("POST", "/messages", json_body=payload)
        latency_ms = (time.perf_counter() - started) * 1000.0
        return self._parse_response(data, model, latency_ms)

    async def agenerate(self, request: PromptRequest) -> PromptResponse:
        """Asynchronously send *request* to Anthropic ``/messages``."""
        model = self._resolve_model(request)
        payload = self._build_messages_payload(request, model)
        started = time.perf_counter()
        data = await self._request_json_async("POST", "/messages", json_body=payload)
        latency_ms = (time.perf_counter() - started) * 1000.0
        return self._parse_response(data, model, latency_ms)

    def estimate_cost(self, model: str, usage: TokenUsage) -> float:
        """Estimate USD cost for *usage* on Anthropic *model*."""
        return estimate_cost(f"{self.name}:{model}", usage)
