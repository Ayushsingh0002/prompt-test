"""Optional Google Gemini API provider using ``httpx``."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import httpx

from prompt_test.config import resolve_provider_api_key
from prompt_test.costs import estimate_cost
from prompt_test.providers.base import HTTPProviderBase, RetryConfig
from prompt_test.types import (
    PromptRequest,
    PromptResponse,
    ProviderConfigError,
    ProviderError,
    TokenUsage,
)


class GeminiProvider(HTTPProviderBase):
    """LLM and embedding provider for the Google Gemini REST API.

    Reads ``GEMINI_API_KEY`` or ``GOOGLE_API_KEY`` from the environment when
    *api_key* is omitted. Passes credentials via the ``x-goog-api-key`` header
    (never in URL query parameters) so keys cannot leak into logs or error URLs.
    """

    name: str = "gemini"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        default_model: str = "gemini-2.5-flash",
        default_embedding_model: str = "text-embedding-004",
        timeout_seconds: float = 60.0,
        retry_config: RetryConfig | None = None,
        client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
    ) -> None:
        """Initialize a :class:`GeminiProvider`.

        Raises:
            ProviderConfigError: If no API key is provided or found in
                ``GEMINI_API_KEY`` / ``GOOGLE_API_KEY``.
        """
        resolved_key = api_key if api_key is not None else resolve_provider_api_key("gemini")
        if not resolved_key or not resolved_key.strip():
            msg = (
                "Missing Gemini API key. Set the GEMINI_API_KEY or GOOGLE_API_KEY "
                "environment variable or pass api_key explicitly."
            )
            raise ProviderConfigError(msg, provider=self.name)

        self._api_key = resolved_key.strip()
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
        return {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }

    def _resolve_model(self, request: PromptRequest) -> str:
        if request.model == "default":
            return self._default_model
        return request.model

    def _build_generate_payload(self, request: PromptRequest) -> dict[str, Any]:
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []

        for msg in request.to_messages():
            if msg.role == "system":
                system_parts.append(msg.content)
            else:
                role = "model" if msg.role == "assistant" else "user"
                contents.append({"role": role, "parts": [{"text": msg.content}]})

        if not contents:
            contents.append({"role": "user", "parts": [{"text": ""}]})

        generation_config: dict[str, Any] = {"temperature": request.temperature}
        if request.max_tokens is not None:
            generation_config["maxOutputTokens"] = request.max_tokens
        if request.top_p is not None:
            generation_config["topP"] = request.top_p
        if request.stop:
            generation_config["stopSequences"] = list(request.stop)
        if request.response_format is not None:
            fmt_type = request.response_format.get("type")
            if fmt_type in ("json_object", "json_schema"):
                generation_config["responseMimeType"] = "application/json"

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": generation_config,
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        return payload

    def _parse_generate_response(
        self,
        data: dict[str, Any],
        requested_model: str,
        latency_ms: float,
    ) -> PromptResponse:
        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            msg = "Gemini response missing 'candidates'."
            raise ProviderError(msg, provider=self.name)

        first = candidates[0]
        if not isinstance(first, dict):
            msg = "Gemini response contained malformed candidate."
            raise ProviderError(msg, provider=self.name)

        content_obj = first.get("content")
        text_parts: list[str] = []
        if isinstance(content_obj, dict) and isinstance(content_obj.get("parts"), list):
            for part in content_obj["parts"]:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    text_parts.append(part["text"])

        raw_usage = data.get("usageMetadata")
        if isinstance(raw_usage, dict):
            usage = TokenUsage(
                prompt_tokens=max(int(raw_usage.get("promptTokenCount") or 0), 0),
                completion_tokens=max(int(raw_usage.get("candidatesTokenCount") or 0), 0),
                total_tokens=max(int(raw_usage.get("totalTokenCount") or 0), 0),
            )
        else:
            usage = TokenUsage()

        model_name = str(data.get("modelVersion") or requested_model)
        finish_reason = first.get("finishReason")
        return PromptResponse(
            content="".join(text_parts),
            model=model_name,
            provider=self.name,
            usage=usage,
            latency_ms=latency_ms,
            cost_usd=self.estimate_cost(model_name, usage),
            cached=False,
            finish_reason=str(finish_reason) if finish_reason is not None else None,
            raw_metadata={},
        )

    def _parse_embedding(self, data: dict[str, Any]) -> list[float]:
        embedding_obj = data.get("embedding")
        if not isinstance(embedding_obj, dict) or not isinstance(embedding_obj.get("values"), list):
            msg = "Gemini embeddings response missing 'embedding.values' list."
            raise ProviderError(msg, provider=self.name)
        return [float(x) for x in embedding_obj["values"]]

    def generate(self, request: PromptRequest) -> PromptResponse:
        """Synchronously send *request* to Gemini ``:generateContent``."""
        model = self._resolve_model(request)
        payload = self._build_generate_payload(request)
        started = time.perf_counter()
        data = self._request_json_sync(
            "POST",
            f"/models/{model}:generateContent",
            json_body=payload,
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        return self._parse_generate_response(data, model, latency_ms)

    async def agenerate(self, request: PromptRequest) -> PromptResponse:
        """Asynchronously send *request* to Gemini ``:generateContent``."""
        model = self._resolve_model(request)
        payload = self._build_generate_payload(request)
        started = time.perf_counter()
        data = await self._request_json_async(
            "POST",
            f"/models/{model}:generateContent",
            json_body=payload,
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        return self._parse_generate_response(data, model, latency_ms)

    def embed(self, texts: Sequence[str], model: str | None = None) -> list[list[float]]:
        """Synchronously generate embeddings via Gemini ``:embedContent``."""
        embed_model = model or self._default_embedding_model
        vectors: list[list[float]] = []
        for text in texts:
            data = self._request_json_sync(
                "POST",
                f"/models/{embed_model}:embedContent",
                json_body={
                    "model": f"models/{embed_model}",
                    "content": {"parts": [{"text": text}]},
                },
            )
            vectors.append(self._parse_embedding(data))
        return vectors

    async def aembed(self, texts: Sequence[str], model: str | None = None) -> list[list[float]]:
        """Asynchronously generate embeddings via Gemini ``:embedContent``."""
        embed_model = model or self._default_embedding_model
        vectors: list[list[float]] = []
        for text in texts:
            data = await self._request_json_async(
                "POST",
                f"/models/{embed_model}:embedContent",
                json_body={
                    "model": f"models/{embed_model}",
                    "content": {"parts": [{"text": text}]},
                },
            )
            vectors.append(self._parse_embedding(data))
        return vectors

    def estimate_cost(self, model: str, usage: TokenUsage) -> float:
        """Estimate USD cost for *usage* on Gemini *model*."""
        return estimate_cost(f"{self.name}:{model}", usage)
