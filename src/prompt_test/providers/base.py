"""Shared HTTP retry, timeout, and secret-safe error mapping for providers."""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from prompt_test.security import redact_text
from prompt_test.types import (
    BaseProvider,
    ProviderAuthError,
    ProviderError,
    ProviderTimeoutError,
)


@dataclass(frozen=True, slots=True)
class RetryConfig:
    """Exponential backoff configuration for transient HTTP provider errors."""

    max_retries: int = 2
    base_delay_seconds: float = 0.5
    max_delay_seconds: float = 10.0
    jitter: float = 0.1
    retry_status_codes: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})

    def compute_delay(self, attempt: int, *, retry_after: float | None = None) -> float:
        """Compute backoff delay in seconds for zero-indexed retry *attempt*."""
        if retry_after is not None and retry_after >= 0.0:
            return min(retry_after, self.max_delay_seconds)
        exponential: float = self.base_delay_seconds * (2**attempt)
        capped: float = min(exponential, self.max_delay_seconds)
        if self.jitter > 0.0 and capped > 0.0:
            capped += random.uniform(0.0, capped * self.jitter)
        return min(capped, self.max_delay_seconds)


def sanitize_error_message(message: str, secrets: Sequence[str] = ()) -> str:
    """Scrub explicit secrets and known secret patterns from *message*."""
    cleaned = message
    for secret in secrets:
        if secret:
            cleaned = cleaned.replace(secret, "[REDACTED:secret]")
    return redact_text(cleaned)


def _parse_retry_after(response: httpx.Response) -> float | None:
    raw = response.headers.get("retry-after")
    if raw is None:
        return None
    try:
        return float(raw.strip())
    except ValueError:
        return None


def _extract_error_snippet(response: httpx.Response) -> str:
    try:
        body = response.json()
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict):
                err_msg = err.get("message")
                if isinstance(err_msg, str):
                    return err_msg
            if isinstance(err, str):
                return err
            msg_val = body.get("message")
            if isinstance(msg_val, str):
                return msg_val
    except Exception:
        pass
    text = response.text.strip()
    if len(text) > 300:
        return f"{text[:300]}..."
    return text


class HTTPProviderBase(BaseProvider):
    """Base class for HTTP-backed providers using ``httpx`` with retries."""

    def __init__(
        self,
        *,
        base_url: str,
        default_model: str,
        timeout_seconds: float = 60.0,
        retry_config: RetryConfig | None = None,
        secrets: Sequence[str] = (),
        client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._default_model = default_model
        self._timeout_seconds = timeout_seconds
        self._retry_config = retry_config or RetryConfig()
        self._secrets: tuple[str, ...] = tuple(s for s in secrets if s)
        self._client = client
        self._owns_client = client is None
        self._async_client = async_client

    @property
    def base_url(self) -> str:
        """Return the provider base URL."""
        return self._base_url

    @property
    def default_model(self) -> str:
        """Return the default model configured for this provider."""
        return self._default_model

    def _sanitize(self, message: str) -> str:
        return sanitize_error_message(message, self._secrets)

    def _build_headers(self) -> dict[str, str]:
        return {"Content-Type": "application/json"}

    def _connection_error_hint(self) -> str:
        return f"Unable to connect to {self.name} at {self._base_url}."

    def _get_sync_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(
                base_url=self._base_url,
                timeout=self._timeout_seconds,
            )
            self._owns_client = True
        return self._client

    def _map_http_status_error(self, response: httpx.Response) -> ProviderError:
        status = response.status_code
        snippet = self._sanitize(_extract_error_snippet(response))
        detail = f": {snippet}" if snippet else ""

        if status in (401, 403):
            return ProviderAuthError(
                self._sanitize(f"{self.name} authentication failed (HTTP {status}){detail}"),
                provider=self.name,
                status_code=status,
                retryable=False,
            )

        retryable = status in self._retry_config.retry_status_codes
        return ProviderError(
            self._sanitize(f"{self.name} request failed with HTTP {status}{detail}"),
            provider=self.name,
            status_code=status,
            retryable=retryable,
        )

    def _decode_json_response(self, response: httpx.Response) -> dict[str, Any]:
        try:
            payload = response.json()
        except ValueError as exc:
            msg = self._sanitize(f"{self.name} returned non-JSON response: {exc}")
            raise ProviderError(msg, provider=self.name, status_code=response.status_code) from exc
        if not isinstance(payload, dict):
            msg = self._sanitize(
                f"{self.name} returned unexpected JSON payload type {type(payload).__name__}"
            )
            raise ProviderError(msg, provider=self.name, status_code=response.status_code)
        return payload

    def _request_json_sync(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Execute a synchronous JSON HTTP request with retry and backoff."""
        merged_headers = self._build_headers()
        if headers:
            merged_headers.update(headers)

        client = self._get_sync_client()
        max_retries = self._retry_config.max_retries

        for attempt in range(max_retries + 1):
            try:
                response = client.request(
                    method,
                    path,
                    json=json_body,
                    headers=merged_headers,
                    timeout=self._timeout_seconds,
                )
            except httpx.TimeoutException as exc:
                timeout_err = ProviderTimeoutError(
                    self._sanitize(
                        f"{self.name} request timed out after {self._timeout_seconds}s: {exc}"
                    ),
                    provider=self.name,
                    retryable=True,
                )
                if attempt < max_retries:
                    time.sleep(self._retry_config.compute_delay(attempt))
                    continue
                raise timeout_err from exc
            except httpx.ConnectError as exc:
                connect_err = ProviderError(
                    self._sanitize(f"{self._connection_error_hint()} ({exc})"),
                    provider=self.name,
                    retryable=True,
                )
                if attempt < max_retries:
                    time.sleep(self._retry_config.compute_delay(attempt))
                    continue
                raise connect_err from exc
            except httpx.HTTPError as exc:
                http_err = ProviderError(
                    self._sanitize(f"{self.name} HTTP transport error: {exc}"),
                    provider=self.name,
                    retryable=True,
                )
                if attempt < max_retries:
                    time.sleep(self._retry_config.compute_delay(attempt))
                    continue
                raise http_err from exc

            if 200 <= response.status_code < 300:
                return self._decode_json_response(response)

            mapped = self._map_http_status_error(response)
            if mapped.retryable and attempt < max_retries:
                delay = self._retry_config.compute_delay(
                    attempt,
                    retry_after=_parse_retry_after(response),
                )
                time.sleep(delay)
                continue
            raise mapped

        # Unreachable, kept for strict mypy exhaustiveness
        raise ProviderError(f"{self.name} request exhausted retries.", provider=self.name)

    async def _request_json_async(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Execute an asynchronous JSON HTTP request with retry and backoff."""
        merged_headers = self._build_headers()
        if headers:
            merged_headers.update(headers)

        max_retries = self._retry_config.max_retries

        if self._async_client is not None:
            return await self._send_async_with_retries(
                self._async_client,
                method,
                path,
                json_body=json_body,
                headers=merged_headers,
                max_retries=max_retries,
            )

        async with httpx.AsyncClient(
            base_url=self._base_url,
            timeout=self._timeout_seconds,
        ) as client:
            return await self._send_async_with_retries(
                client,
                method,
                path,
                json_body=json_body,
                headers=merged_headers,
                max_retries=max_retries,
            )

    async def _send_async_with_retries(
        self,
        client: httpx.AsyncClient,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None,
        headers: dict[str, str],
        max_retries: int,
    ) -> dict[str, Any]:
        for attempt in range(max_retries + 1):
            try:
                response = await client.request(
                    method,
                    path,
                    json=json_body,
                    headers=headers,
                    timeout=self._timeout_seconds,
                )
            except httpx.TimeoutException as exc:
                timeout_err = ProviderTimeoutError(
                    self._sanitize(
                        f"{self.name} request timed out after {self._timeout_seconds}s: {exc}"
                    ),
                    provider=self.name,
                    retryable=True,
                )
                if attempt < max_retries:
                    await asyncio.sleep(self._retry_config.compute_delay(attempt))
                    continue
                raise timeout_err from exc
            except httpx.ConnectError as exc:
                connect_err = ProviderError(
                    self._sanitize(f"{self._connection_error_hint()} ({exc})"),
                    provider=self.name,
                    retryable=True,
                )
                if attempt < max_retries:
                    await asyncio.sleep(self._retry_config.compute_delay(attempt))
                    continue
                raise connect_err from exc
            except httpx.HTTPError as exc:
                http_err = ProviderError(
                    self._sanitize(f"{self.name} HTTP transport error: {exc}"),
                    provider=self.name,
                    retryable=True,
                )
                if attempt < max_retries:
                    await asyncio.sleep(self._retry_config.compute_delay(attempt))
                    continue
                raise http_err from exc

            if 200 <= response.status_code < 300:
                return self._decode_json_response(response)

            mapped = self._map_http_status_error(response)
            if mapped.retryable and attempt < max_retries:
                delay = self._retry_config.compute_delay(
                    attempt,
                    retry_after=_parse_retry_after(response),
                )
                await asyncio.sleep(delay)
                continue
            raise mapped

        raise ProviderError(f"{self.name} request exhausted retries.", provider=self.name)

    def close(self) -> None:
        """Close the owned synchronous ``httpx.Client`` if initialized."""
        if self._client is not None and self._owns_client:
            self._client.close()
            self._client = None

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(name={self.name!r}, "
            f"base_url={self._base_url!r}, default_model={self._default_model!r})"
        )


__all__ = [
    "HTTPProviderBase",
    "ProviderAuthError",
    "ProviderTimeoutError",
    "RetryConfig",
    "sanitize_error_message",
]
