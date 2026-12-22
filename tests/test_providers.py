"""Unit and HTTP-mocked tests for all prompt_test.providers modules."""

from __future__ import annotations

import math

import httpx
import pytest
import respx

from prompt_test.providers import (
    AnthropicProvider,
    GeminiProvider,
    GroqProvider,
    LMStudioProvider,
    MockProvider,
    OllamaProvider,
    OpenAIProvider,
    ProviderAuthError,
    ProviderRegistry,
    ProviderTimeoutError,
    RetryConfig,
    TogetherProvider,
    VLLMProvider,
    create_provider,
    sanitize_error_message,
)
from prompt_test.types import (
    Message,
    PromptRequest,
    PromptTestConfig,
    ProviderConfigError,
    ProviderError,
    ProviderNotFoundError,
    TokenUsage,
)

FAST_RETRY = RetryConfig(max_retries=2, base_delay_seconds=0.0, max_delay_seconds=0.0, jitter=0.0)


class TestProviderRegistry:
    """Verify provider registration and factory resolution."""

    def test_registry_names_get_register_and_create(self) -> None:
        reg = ProviderRegistry()
        assert set(reg.names()) == {
            "anthropic",
            "gemini",
            "groq",
            "lmstudio",
            "mock",
            "ollama",
            "openai",
            "together",
            "vllm",
        }

        with pytest.raises(ProviderNotFoundError, match="Unknown provider"):
            reg.get("nonexistent")

        with pytest.raises(ValueError, match="must not be empty"):
            reg.register("   ", MockProvider)

        reg.register("custom", MockProvider)
        assert reg.get("custom") is MockProvider

        p_default = create_provider()
        assert isinstance(p_default, MockProvider)

        p_str = create_provider("mock:echo")
        assert isinstance(p_str, MockProvider)

        p_cfg = create_provider(PromptTestConfig(default_model="ollama:llama3.2"))
        assert isinstance(p_cfg, OllamaProvider)
        assert p_cfg.default_model == "llama3.2"
        p_cfg.close()

        p_override = create_provider(PromptTestConfig(), model_spec="mock:custom")
        assert isinstance(p_override, MockProvider)


class TestMockProvider:
    """Verify deterministic offline MockProvider generation and embeddings."""

    async def test_resolution_precedence_and_async(self) -> None:
        provider = MockProvider(
            responses={"exact": "exact reply"},
            rules=[
                (r"billing", "billing rule"),
                (r"dynamic:(\w+)", lambda req: f"dyn:{req.prompt}"),
            ],
            handler=lambda req: f"handled:{req.prompt}",
            latency_ms=1.0,
            simulate_delay=True,
        )
        assert "MockProvider" in repr(provider)

        r1 = provider.generate(PromptRequest(prompt="exact"))
        assert r1.content == "exact reply"
        assert r1.cost_usd == 0.0
        assert r1.usage.total_tokens > 0

        r2 = await provider.agenerate(PromptRequest(prompt="I have a billing question"))
        assert r2.content == "billing rule"

        r3 = provider.generate(PromptRequest(prompt="dynamic:abc"))
        assert r3.content == "dyn:dynamic:abc"

        r4 = provider.generate(PromptRequest(prompt="other"))
        assert r4.content == "handled:other"

        assert len(provider.calls) == 4
        provider.reset()
        assert provider.calls == []

    def test_fallbacks_messages_only_and_validation(self) -> None:
        echo = MockProvider(default_model="echo")
        resp = echo.generate(
            PromptRequest(messages=[Message(role="user", content="hello from msg")])
        )
        assert resp.content == "hello from msg"

        static = MockProvider(default_model="static", default_response="fixed")
        assert static.generate(PromptRequest(prompt="anything")).content == "fixed"

        generic = MockProvider(default_model="other")
        assert generic.generate(PromptRequest(prompt="anything")).content == "Mock response"

        with pytest.raises(ValueError, match="latency_ms"):
            MockProvider(latency_ms=-1.0)
        with pytest.raises(ValueError, match="embedding_dim"):
            MockProvider(embedding_dim=0)

    async def test_embeddings_deterministic_and_overrides(self) -> None:
        provider = MockProvider(embedding_dim=32, embeddings={"special": [1.0, 0.0]})
        vecs = provider.embed(["hello world", "hello world", "", "special"])
        assert vecs[0] == vecs[1]
        assert len(vecs[0]) == 32
        assert math.isclose(sum(v * v for v in vecs[0]), 1.0, rel_tol=1e-6)
        assert vecs[2][0] == 1.0
        assert vecs[3] == [1.0, 0.0]

        avecs = await provider.aembed(["hello world"])
        assert avecs[0] == vecs[0]


class TestOllamaProvider:
    """Verify OllamaProvider HTTP calls, retries, offline hints, and embeddings."""

    @respx.mock
    async def test_generate_agenerate_and_embeddings(self) -> None:
        base = "http://ollama.test:11434"
        chat_route = respx.post(f"{base}/api/chat").mock(
            return_value=httpx.Response(
                200,
                json={
                    "model": "llama3.2",
                    "message": {"role": "assistant", "content": '{"ok": true}'},
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 12,
                    "eval_count": 8,
                },
            )
        )
        embed_route = respx.post(f"{base}/api/embeddings").mock(
            return_value=httpx.Response(200, json={"embedding": [0.1, 0.2, 0.3]})
        )

        ollama = OllamaProvider(base_url=base, retry_config=FAST_RETRY)
        with ollama as provider:
            assert "OllamaProvider" in repr(provider)
            assert ollama.base_url == base
            req = PromptRequest(
                prompt="Return JSON",
                system="Be concise",
                temperature=0.1,
                max_tokens=64,
                top_p=0.9,
                seed=7,
                stop=["END"],
                response_format={"type": "json_object"},
            )
            resp = provider.generate(req)
            assert resp.content == '{"ok": true}'
            assert resp.provider == "ollama"
            assert resp.usage == TokenUsage(prompt_tokens=12, completion_tokens=8, total_tokens=20)
            assert resp.cost_usd == 0.0
            assert provider.estimate_cost("llama3.2", resp.usage) == 0.0

            aresp = await provider.agenerate(
                PromptRequest(
                    prompt="Schema",
                    response_format={"type": "json_schema", "schema": {"type": "object"}},
                )
            )
            assert aresp.content == '{"ok": true}'

            vecs = provider.embed(["a", "b"])
            assert vecs == [[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]]
            avecs = await provider.aembed(["a"])
            assert avecs == [[0.1, 0.2, 0.3]]

        assert chat_route.call_count == 2
        assert embed_route.call_count == 3

    @respx.mock
    def test_offline_error_hint_and_retry_backoff(self) -> None:
        base = "http://ollama.offline:11434"
        respx.post(f"{base}/api/chat").mock(side_effect=httpx.ConnectError("connection refused"))

        with (
            OllamaProvider(base_url=base, retry_config=FAST_RETRY) as provider,
            pytest.raises(ProviderError, match="ollama serve"),
        ):
            provider.generate(PromptRequest(prompt="hi"))

    @respx.mock
    async def test_retry_succeeds_after_503_and_timeout_exhausts(self) -> None:
        base = "http://ollama.retry:11434"
        route = respx.post(f"{base}/api/chat").mock(
            side_effect=[
                httpx.Response(429, headers={"Retry-After": "0"}, json={"error": "busy"}),
                httpx.Response(503, text="temporarily unavailable"),
                httpx.Response(
                    200,
                    json={"model": "llama3.2", "message": {"role": "assistant", "content": "ok"}},
                ),
            ]
        )
        with OllamaProvider(base_url=base, retry_config=FAST_RETRY) as provider:
            resp = provider.generate(PromptRequest(prompt="retry me"))
            assert resp.content == "ok"
            assert route.call_count == 3

        respx.post(f"{base}/api/chat").mock(side_effect=httpx.ReadTimeout("timed out"))
        with (
            OllamaProvider(base_url=base, retry_config=FAST_RETRY) as provider,
            pytest.raises(ProviderTimeoutError, match="timed out"),
        ):
            await provider.agenerate(PromptRequest(prompt="slow"))

    @respx.mock
    def test_malformed_responses_raise_provider_error(self) -> None:
        base = "http://ollama.bad:11434"
        respx.post(f"{base}/api/chat").mock(return_value=httpx.Response(200, text="not json"))
        with (
            OllamaProvider(base_url=base, retry_config=FAST_RETRY) as provider,
            pytest.raises(ProviderError, match="non-JSON"),
        ):
            provider.generate(PromptRequest(prompt="hi"))

        respx.post(f"{base}/api/chat").mock(return_value=httpx.Response(200, json={"done": True}))
        with (
            OllamaProvider(base_url=base, retry_config=FAST_RETRY) as provider,
            pytest.raises(ProviderError, match=r"missing 'message\.content'"),
        ):
            provider.generate(PromptRequest(prompt="hi"))

        respx.post(f"{base}/api/embeddings").mock(return_value=httpx.Response(200, json={}))
        with (
            OllamaProvider(base_url=base, retry_config=FAST_RETRY) as provider,
            pytest.raises(ProviderError, match="missing 'embedding'"),
        ):
            provider.embed(["hi"])


class TestCloudProviders:
    """Verify OpenAI, Anthropic, and Gemini providers via respx + secret non-leakage."""

    def test_missing_api_keys_raise_provider_config_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
            monkeypatch.delenv(var, raising=False)

        with pytest.raises(ProviderConfigError, match="OPENAI_API_KEY"):
            OpenAIProvider()
        with pytest.raises(ProviderConfigError, match="ANTHROPIC_API_KEY"):
            AnthropicProvider()
        with pytest.raises(ProviderConfigError, match="GEMINI_API_KEY"):
            GeminiProvider()

    @respx.mock
    async def test_openai_generate_embed_and_secret_non_leakage(self) -> None:
        secret = "sk-proj-" + "S" * 30
        base = "https://api.openai.test/v1"
        chat_route = respx.post(f"{base}/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "chatcmpl-1",
                    "model": "gpt-4o-mini",
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "hello"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
                },
            )
        )
        embed_route = respx.post(f"{base}/embeddings").mock(
            return_value=httpx.Response(
                200,
                json={
                    "data": [
                        {"index": 1, "embedding": [0.3, 0.4]},
                        {"index": 0, "embedding": [0.1, 0.2]},
                    ]
                },
            )
        )

        with OpenAIProvider(
            api_key=secret,
            base_url=base,
            organization="org-123",
            retry_config=FAST_RETRY,
        ) as provider:
            req = PromptRequest(
                prompt="Say hi",
                max_tokens=20,
                top_p=0.9,
                seed=42,
                stop=["."],
                response_format={"type": "json_object"},
            )
            resp = provider.generate(req)
            assert resp.content == "hello"
            assert resp.cost_usd > 0.0
            assert chat_route.calls[0].request.headers["authorization"] == f"Bearer {secret}"
            assert chat_route.calls[0].request.headers["openai-organization"] == "org-123"

            aresp = await provider.agenerate(PromptRequest(prompt="async hi"))
            assert aresp.content == "hello"

            assert provider.embed([]) == []
            assert await provider.aembed([]) == []
            # Verifies sorting by index
            assert provider.embed(["a", "b"]) == [[0.1, 0.2], [0.3, 0.4]]
            assert await provider.aembed(["a", "b"]) == [[0.1, 0.2], [0.3, 0.4]]
            assert embed_route.call_count == 2

        # 401 error echoing raw secret must NEVER leak secret
        respx.post(f"{base}/chat/completions").mock(
            return_value=httpx.Response(
                401,
                json={"error": {"message": f"Invalid API key provided: {secret}"}},
            )
        )
        with (
            OpenAIProvider(api_key=secret, base_url=base, retry_config=FAST_RETRY) as provider,
            pytest.raises(ProviderAuthError) as exc_info,
        ):
            provider.generate(PromptRequest(prompt="hi"))
        assert secret not in str(exc_info.value)
        assert "[REDACTED:" in str(exc_info.value)

    @respx.mock
    async def test_anthropic_generate_and_secret_non_leakage(self) -> None:
        secret = "sk-ant-" + "T" * 24
        base = "https://api.anthropic.test/v1"
        route = respx.post(f"{base}/messages").mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "msg_1",
                    "model": "claude-3-5-haiku-latest",
                    "content": [
                        {"type": "text", "text": "Part 1 "},
                        {"type": "text", "text": "Part 2"},
                    ],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 200, "output_tokens": 100},
                },
            )
        )

        with AnthropicProvider(api_key=secret, base_url=base, retry_config=FAST_RETRY) as provider:
            req = PromptRequest(
                prompt="Hi",
                system="Be polite",
                top_p=0.95,
                stop=["STOP"],
            )
            resp = provider.generate(req)
            assert resp.content == "Part 1 Part 2"
            assert resp.cost_usd > 0.0
            assert route.calls[0].request.headers["x-api-key"] == secret

            aresp = await provider.agenerate(PromptRequest(prompt="Async hi"))
            assert aresp.content == "Part 1 Part 2"

        # 403 error must not leak key
        respx.post(f"{base}/messages").mock(
            return_value=httpx.Response(403, json={"error": {"message": f"Denied for {secret}"}})
        )
        with (
            AnthropicProvider(api_key=secret, base_url=base, retry_config=FAST_RETRY) as provider,
            pytest.raises(ProviderAuthError) as exc_info,
        ):
            provider.generate(PromptRequest(prompt="hi"))
        assert secret not in str(exc_info.value)

    @respx.mock
    async def test_gemini_generate_embed_header_auth_and_secret_non_leakage(self) -> None:
        secret = "AIza" + "0123456789abcdefghijABCDEFGHIJ12345"
        base = "https://gemini.test/v1beta"
        gen_route = respx.post(f"{base}/models/gemini-2.5-flash:generateContent").mock(
            return_value=httpx.Response(
                200,
                json={
                    "modelVersion": "gemini-2.5-flash",
                    "candidates": [
                        {
                            "content": {"parts": [{"text": "Gemini reply"}]},
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 50,
                        "candidatesTokenCount": 25,
                        "totalTokenCount": 75,
                    },
                },
            )
        )
        emb_route = respx.post(f"{base}/models/text-embedding-004:embedContent").mock(
            return_value=httpx.Response(200, json={"embedding": {"values": [0.5, 0.5]}})
        )

        with GeminiProvider(api_key=secret, base_url=base, retry_config=FAST_RETRY) as provider:
            req = PromptRequest(
                prompt="Hi Gemini",
                system="Be brief",
                max_tokens=100,
                top_p=0.8,
                stop=["DONE"],
                response_format={"type": "json_object"},
            )
            resp = provider.generate(req)
            assert resp.content == "Gemini reply"
            assert resp.cost_usd > 0.0
            sent_req = gen_route.calls[0].request
            assert sent_req.headers["x-goog-api-key"] == secret
            # Secret must NOT be in URL query params
            assert secret not in str(sent_req.url)

            aresp = await provider.agenerate(PromptRequest(prompt="Async hi"))
            assert aresp.content == "Gemini reply"

            assert provider.embed(["x"]) == [[0.5, 0.5]]
            assert await provider.aembed(["x"]) == [[0.5, 0.5]]
            assert emb_route.call_count == 2

        respx.post(f"{base}/models/gemini-2.5-flash:generateContent").mock(
            return_value=httpx.Response(401, json={"error": {"message": f"Bad key {secret}"}})
        )
        with (
            GeminiProvider(api_key=secret, base_url=base, retry_config=FAST_RETRY) as provider,
            pytest.raises(ProviderAuthError) as exc_info,
        ):
            provider.generate(PromptRequest(prompt="hi"))
        assert secret not in str(exc_info.value)

    def test_sanitize_error_message_and_retry_delay_math(self) -> None:
        cleaned = sanitize_error_message(
            "failed with customsecret123", secrets=("customsecret123",)
        )
        assert "customsecret123" not in cleaned
        assert "[REDACTED:secret]" in cleaned

        cfg = RetryConfig(base_delay_seconds=1.0, max_delay_seconds=5.0, jitter=0.1)
        assert cfg.compute_delay(0, retry_after=2.0) == 2.0
        assert cfg.compute_delay(0, retry_after=99.0) == 5.0
        delay = cfg.compute_delay(1)
        assert 2.0 <= delay <= 2.2

    @respx.mock
    async def test_transport_errors_and_malformed_cloud_payloads(self) -> None:
        base_ollama = "http://ollama.err:11434"
        respx.post(f"{base_ollama}/api/chat").mock(side_effect=httpx.ReadTimeout("sync timeout"))
        with (
            OllamaProvider(base_url=base_ollama, retry_config=FAST_RETRY) as prov,
            pytest.raises(ProviderTimeoutError),
        ):
            prov.generate(PromptRequest(prompt="hi"))

        respx.post(f"{base_ollama}/api/chat").mock(
            side_effect=httpx.RemoteProtocolError("broken pipe")
        )
        with (
            OllamaProvider(base_url=base_ollama, retry_config=FAST_RETRY) as prov,
            pytest.raises(ProviderError, match="HTTP transport error"),
        ):
            prov.generate(PromptRequest(prompt="hi"))

        respx.post(f"{base_ollama}/api/chat").mock(return_value=httpx.Response(200, json=[1, 2, 3]))
        with (
            OllamaProvider(base_url=base_ollama, retry_config=FAST_RETRY) as prov,
            pytest.raises(ProviderError, match="unexpected JSON payload type"),
        ):
            prov.generate(PromptRequest(prompt="hi"))

        respx.post(f"{base_ollama}/api/chat").mock(
            side_effect=[
                httpx.Response(503, text="busy"),
                httpx.Response(
                    200,
                    json={"model": "llama3.2", "message": {"role": "assistant", "content": "ok"}},
                ),
            ]
        )
        with OllamaProvider(base_url=base_ollama, retry_config=FAST_RETRY) as prov:
            assert (await prov.agenerate(PromptRequest(prompt="hi"))).content == "ok"

        respx.post(f"{base_ollama}/api/chat").mock(side_effect=httpx.ConnectError("down"))
        with (
            OllamaProvider(base_url=base_ollama, retry_config=FAST_RETRY) as prov,
            pytest.raises(ProviderError, match="ollama serve"),
        ):
            await prov.agenerate(PromptRequest(prompt="hi"))

        # Malformed OpenAI / Anthropic / Gemini payloads
        oai_base = "https://api.openai.bad/v1"
        respx.post(f"{oai_base}/chat/completions").mock(return_value=httpx.Response(200, json={}))
        with (
            OpenAIProvider(
                api_key="sk-" + "a" * 24, base_url=oai_base, retry_config=FAST_RETRY
            ) as p,
            pytest.raises(ProviderError, match="missing 'choices'"),
        ):
            p.generate(PromptRequest(prompt="hi"))

        ant_base = "https://api.anthropic.bad/v1"
        respx.post(f"{ant_base}/messages").mock(return_value=httpx.Response(200, json={}))
        with (
            AnthropicProvider(
                api_key="sk-ant-" + "a" * 24, base_url=ant_base, retry_config=FAST_RETRY
            ) as p,
            pytest.raises(ProviderError, match="missing 'content'"),
        ):
            p.generate(PromptRequest(prompt="hi"))

        gem_base = "https://gemini.bad/v1beta"
        respx.post(f"{gem_base}/models/gemini-2.5-flash:generateContent").mock(
            return_value=httpx.Response(200, json={})
        )
        with (
            GeminiProvider(
                api_key="AIza" + "a" * 35, base_url=gem_base, retry_config=FAST_RETRY
            ) as p,
            pytest.raises(ProviderError, match="missing 'candidates'"),
        ):
            p.generate(PromptRequest(prompt="hi"))


class TestOpenAIPresets:
    """Verify OpenAI-compatible provider presets (Groq, Together, vLLM, LMStudio)."""

    def test_preset_registry_and_missing_key_validation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        monkeypatch.delenv("TOGETHER_API_KEY", raising=False)
        monkeypatch.delenv("TOGETHERAI_API_KEY", raising=False)
        monkeypatch.delenv("VLLM_API_KEY", raising=False)
        monkeypatch.delenv("LMSTUDIO_API_KEY", raising=False)

        reg = ProviderRegistry()
        assert {"groq", "together", "vllm", "lmstudio"} <= set(reg.names())

        with pytest.raises(ProviderConfigError, match="Missing Groq API key"):
            reg.create(model_spec="groq:llama-3.3-70b-versatile")

        with pytest.raises(ProviderConfigError, match="Missing Together API key"):
            reg.create(model_spec="together:meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo")

        # Local presets default to non-empty dummy keys if unconfigured
        vllm = reg.create(model_spec="vllm:default")
        assert vllm.name == "vllm"

        lmstudio = reg.create(model_spec="lmstudio:default")
        assert lmstudio.name == "lmstudio"

        # Direct class instantiation
        assert GroqProvider(api_key="gkey", base_url="http://groq.test").name == "groq"
        assert TogetherProvider(api_key="tkey", base_url="http://tog.test").name == "together"
        assert VLLMProvider(api_key="vkey", base_url="http://vllm.test").name == "vllm"
        assert LMStudioProvider(api_key="lkey", base_url="http://lm.test").name == "lmstudio"

    @respx.mock
    def test_groq_and_together_presets(self, monkeypatch: pytest.MonkeyPatch) -> None:
        groq_key = "gsk_" + "g" * 30
        together_key = "tog_" + "t" * 30

        groq_route = respx.post("https://api.groq.com/openai/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "groq-1",
                    "model": "llama-3.3-70b-versatile",
                    "choices": [{"message": {"role": "assistant", "content": "groq ok"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                },
            )
        )

        together_route = respx.post("https://api.together.xyz/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "tog-1",
                    "model": "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
                    "choices": [{"message": {"role": "assistant", "content": "together ok"}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
                },
            )
        )

        groq = create_provider(
            PromptTestConfig(), model_spec="groq:llama-3.3-70b-versatile", api_key=groq_key
        )
        assert groq.name == "groq"
        resp1 = groq.generate(PromptRequest(prompt="hi groq"))
        assert resp1.content == "groq ok"
        assert groq_route.calls[0].request.headers["authorization"] == f"Bearer {groq_key}"

        together = create_provider(
            PromptTestConfig(),
            model_spec="together:meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
            api_key=together_key,
        )
        assert together.name == "together"
        resp2 = together.generate(PromptRequest(prompt="hi together"))
        assert resp2.content == "together ok"
        assert (
            together_route.calls[0].request.headers["authorization"] == f"Bearer {together_key}"
        )
