"""Local Ollama provider using ``httpx`` (zero cost, offline-first)."""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from typing import Any

import httpx

from prompt_test.providers._tool_calls import tool_metadata
from prompt_test.providers.base import HTTPProviderBase, RetryConfig
from prompt_test.types import PromptRequest, PromptResponse, ProviderError, TokenUsage


class OllamaProvider(HTTPProviderBase):
    """LLM and embedding provider backed by a local Ollama server.

    Communicates with ``/api/chat`` and ``/api/embeddings`` over HTTP using
    ``httpx`` with automatic retries on transient errors and helpful guidance
    when the local Ollama daemon is unreachable.
    """

    name: str = "ollama"

    def __init__(
        self,
        *,
        base_url: str | None = None,
        default_model: str = "llama3.2",
        default_embedding_model: str = "nomic-embed-text",
        timeout_seconds: float = 60.0,
        retry_config: RetryConfig | None = None,
        client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
    ) -> None:
        """Initialize an :class:`OllamaProvider`.

        Args:
            base_url: Ollama server URL (defaults to ``OLLAMA_HOST`` or
                ``http://localhost:11434``).
            default_model: Model used when ``request.model == "default"``.
            default_embedding_model: Default model for :meth:`embed`.
            timeout_seconds: Per-request timeout in seconds.
            retry_config: Optional retry/backoff configuration.
            client: Optional preconfigured synchronous ``httpx.Client``.
            async_client: Optional preconfigured asynchronous ``httpx.AsyncClient``.
        """
        resolved_url = base_url or os.environ.get("OLLAMA_HOST") or "http://localhost:11434"
        super().__init__(
            base_url=resolved_url,
            default_model=default_model,
            timeout_seconds=timeout_seconds,
            retry_config=retry_config,
            client=client,
            async_client=async_client,
        )
        self._default_embedding_model = default_embedding_model

    def _connection_error_hint(self) -> str:
        return (
            f"Could not connect to Ollama at {self._base_url}. "
            "Is Ollama running? Start it with 'ollama serve' or use the offline "
            "mock provider ('--prompt-model mock:echo')."
        )

    def _resolve_model(self, request: PromptRequest) -> str:
        if request.model == "default":
            return self._default_model
        return request.model

    def _build_chat_payload(self, request: PromptRequest, model: str) -> dict[str, Any]:
        options: dict[str, Any] = {"temperature": request.temperature}
        if request.max_tokens is not None:
            options["num_predict"] = request.max_tokens
        if request.top_p is not None:
            options["top_p"] = request.top_p
        if request.seed is not None:
            options["seed"] = request.seed
        if request.stop:
            options["stop"] = list(request.stop)

        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in request.to_messages()],
            "stream": False,
            "options": options,
        }
        if request.response_format is not None:
            fmt_type = request.response_format.get("type")
            if fmt_type == "json_object":
                payload["format"] = "json"
            elif fmt_type == "json_schema" and "schema" in request.response_format:
                payload["format"] = request.response_format["schema"]
            else:
                payload["format"] = request.response_format
        return payload

    def _parse_chat_response(
        self,
        data: dict[str, Any],
        requested_model: str,
        latency_ms: float,
    ) -> PromptResponse:
        message = data.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            msg = "Ollama response missing 'message.content' string."
            raise ProviderError(msg, provider=self.name)

        prompt_tokens = int(data.get("prompt_eval_count") or 0)
        completion_tokens = int(data.get("eval_count") or 0)
        usage = TokenUsage(
            prompt_tokens=max(prompt_tokens, 0),
            completion_tokens=max(completion_tokens, 0),
        )
        model_name = str(data.get("model") or requested_model)
        finish_reason = data.get("done_reason")
        return PromptResponse(
            content=message["content"],
            model=model_name,
            provider=self.name,
            usage=usage,
            latency_ms=latency_ms,
            cost_usd=0.0,
            cached=False,
            finish_reason=str(finish_reason) if finish_reason is not None else None,
            raw_metadata={
                **({"done": bool(data.get("done", True))}),
                **tool_metadata(message.get("tool_calls")),
            },
        )

    def _parse_embedding(self, data: dict[str, Any]) -> list[float]:
        raw_embedding = data.get("embedding")
        if not isinstance(raw_embedding, list):
            msg = "Ollama embeddings response missing 'embedding' list."
            raise ProviderError(msg, provider=self.name)
        return [float(x) for x in raw_embedding]

    def generate(self, request: PromptRequest) -> PromptResponse:
        """Synchronously send *request* to Ollama ``/api/chat``."""
        model = self._resolve_model(request)
        payload = self._build_chat_payload(request, model)
        started = time.perf_counter()
        data = self._request_json_sync("POST", "/api/chat", json_body=payload)
        latency_ms = (time.perf_counter() - started) * 1000.0
        return self._parse_chat_response(data, model, latency_ms)

    async def agenerate(self, request: PromptRequest) -> PromptResponse:
        """Asynchronously send *request* to Ollama ``/api/chat``."""
        model = self._resolve_model(request)
        payload = self._build_chat_payload(request, model)
        started = time.perf_counter()
        data = await self._request_json_async("POST", "/api/chat", json_body=payload)
        latency_ms = (time.perf_counter() - started) * 1000.0
        return self._parse_chat_response(data, model, latency_ms)

    def embed(self, texts: Sequence[str], model: str | None = None) -> list[list[float]]:
        """Synchronously generate embeddings via Ollama ``/api/embeddings``."""
        embed_model = model or self._default_embedding_model
        vectors: list[list[float]] = []
        for text in texts:
            data = self._request_json_sync(
                "POST",
                "/api/embeddings",
                json_body={"model": embed_model, "prompt": text},
            )
            vectors.append(self._parse_embedding(data))
        return vectors

    async def aembed(self, texts: Sequence[str], model: str | None = None) -> list[list[float]]:
        """Asynchronously generate embeddings via Ollama ``/api/embeddings``."""
        embed_model = model or self._default_embedding_model
        vectors: list[list[float]] = []
        for text in texts:
            data = await self._request_json_async(
                "POST",
                "/api/embeddings",
                json_body={"model": embed_model, "prompt": text},
            )
            vectors.append(self._parse_embedding(data))
        return vectors

    def estimate_cost(self, model: str, usage: TokenUsage) -> float:
        """Return ``0.0`` (local Ollama inference has zero API cost)."""
        del model, usage
        return 0.0
