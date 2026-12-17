# Quickstart

Get `prompt-test` running in under a minute—no API keys or paid services required.

## Installation

Install the lightweight base package (Python 3.11+):

=== "uv"

    ```bash
    uv add --dev prompt-test
    ```

=== "pip"

    ```bash
    pip install prompt-test
    ```

Optional extras are available for cloud SDKs or local transformer embeddings:

```bash
pip install "prompt-test[openai,anthropic,gemini]"
pip install "prompt-test[semantic]"
```

## Scaffold a Project

Run `prompt-test init` to generate `prompt_test.toml` and a runnable starter test suite in `tests/test_prompts.py`:

```bash
prompt-test init
```

Run it immediately (offline via `MockProvider`):

```bash
prompt-test run
```

## Write Your First Prompt Test

Because `prompt-test` is a native `pytest` plugin, you write plain Python tests using the `prompt_runner` fixture or a configured `PromptRunner`:

```python
import json
import pytest
from prompt_test.providers.mock import MockProvider
from prompt_test.runner import PromptRunner

TICKET_SCHEMA = {
    "type": "object",
    "required": ["category", "priority"],
    "properties": {
        "category": {"type": "string", "enum": ["billing", "technical", "account"]},
        "priority": {"type": "string", "enum": ["low", "medium", "high"]},
    },
}


def test_ticket_classifier() -> None:
    provider = MockProvider(
        responses={
            "Classify: I was billed twice!": json.dumps(
                {"category": "billing", "priority": "high"}
            )
        }
    )
    runner = PromptRunner(provider=provider)
    result = runner.run(
        "Classify: I was billed twice!",
        system="Return JSON with keys category and priority.",
        temperature=0.0,
    )

    (
        result.assert_json_schema(TICKET_SCHEMA)
        .assert_contains("billing")
        .assert_not_toxic()
        .assert_max_tokens(256)
        .assert_max_cost(0.01)
    )
```

Run directly with `pytest` or through the CLI wrapper:

```bash
pytest -v
# or with Rich summary + JSON report saved to .prompt_test_cache/last_run.json
prompt-test run -v
```

## Switch to Local Ollama

When you are ready to test against a real local LLM for free:

1. Start Ollama and pull a model:
   ```bash
   ollama pull llama3.2
   ```
2. Point `prompt_test.toml` (or `--prompt-model`) at Ollama:
   ```toml
   default_model = "ollama:llama3.2"
   ```
   Or override from the command line:
   ```bash
   pytest --prompt-model ollama:llama3.2
   ```

## Configuration (`prompt_test.toml`)

`prompt-test` resolves configuration with clear precedence:

**CLI flags > `PROMPT_TEST_*` environment variables > `prompt_test.toml` > `[tool.prompt_test]` in `pyproject.toml` > defaults.**

Example `prompt_test.toml`:

```toml
default_model = "mock:echo"
default_temperature = 0.0
default_trials = 1
redact_secrets = true

[cache]
enabled = true
directory = ".prompt_test_cache"
max_entries = 10000

[budget]
max_session_usd = 1.00
max_test_usd = 0.05
warn_at_ratio = 0.8
```
