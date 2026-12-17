# Providers

`prompt-test` abstracts all LLM backends behind `BaseProvider` so your tests can run offline in CI with `MockProvider`, free locally with `OllamaProvider`, or against hosted cloud models without rewriting assertions.

## Provider Matrix

| Provider | Model Spec Example | Auth Env Var | Local / Free | Embeddings |
| --- | --- | --- | --- | --- |
| `MockProvider` | `mock:echo` | None | Yes (in-memory) | Yes (deterministic) |
| `OllamaProvider` | `ollama:llama3.2` | None | Yes (`localhost:11434`) | Yes (`/api/embeddings`) |
| `OpenAIProvider` | `openai:gpt-4o-mini` | `OPENAI_API_KEY` | Cloud | Yes (`/embeddings`) |
| `AnthropicProvider` | `anthropic:claude-3-5-sonnet-latest` | `ANTHROPIC_API_KEY` | Cloud | No (falls back to lexical) |
| `GeminiProvider` | `gemini:gemini-2.0-flash` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | Cloud | Yes (`:embedContent`) |

## Selecting a Provider

Specify the provider in `prompt_test.toml`, via environment variables, per-test marker, or CLI flags:

```bash
# CLI override
pytest --prompt-model ollama:llama3.2

# Environment variable
PROMPT_TEST_DEFAULT_MODEL=openai:gpt-4o-mini pytest
```

Or per test using the `@pytest.mark.prompt_model` marker:

```python
import pytest


@pytest.mark.prompt_model("ollama:llama3.2")
def test_local_summary(prompt_runner):
    result = prompt_runner.run("Summarize this paragraph in one sentence.")
    result.assert_max_tokens(100)
```

## `MockProvider` (Offline CI Default)

`MockProvider` supports exact response maps, regex/callable rules, catch-all handlers, simulated latency, call recording, and deterministic embeddings:

```python
from prompt_test.providers.mock import MockProvider

provider = MockProvider(
    default_model="mock:assistant",
    responses={"ping": "pong"},
    rules=[(r"refund", "We have initiated your refund.")],
    latency_ms=25.0,
)
```

## `OllamaProvider` (Free Local LLMs)

`OllamaProvider` talks directly to your local Ollama daemon (`http://localhost:11434` by default, configurable via `OLLAMA_HOST` or `base_url`) with automatic retries on transient errors and helpful offline diagnostics if the daemon is not running.

## Cloud Providers & Secret Safety

`OpenAIProvider`, `AnthropicProvider`, and `GeminiProvider` read credentials strictly from environment variables at runtime:

- API keys are never written to `prompt_test.toml`, cache keys, SQLite rows, logs, or reports.
- `GeminiProvider` transmits keys via the `x-goog-api-key` HTTP header rather than URL query parameters.
- All HTTP errors are sanitized via `sanitize_error_message` before raising `ProviderError`, `ProviderAuthError`, or `ProviderTimeoutError`.

## Custom Providers

Register your own `BaseProvider` subclass on `DEFAULT_REGISTRY`:

```python
from prompt_test.providers import DEFAULT_REGISTRY

DEFAULT_REGISTRY.register("my-gateway", MyGatewayProvider)
```
