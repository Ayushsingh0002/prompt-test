# Assertions

`prompt-test` provides both fluent assertion methods on `PromptTestResult` (returned by `PromptRunner.run(...)`) and standalone reusable `Assertion` builders in `prompt_test.assertions`.

## Fluent Chaining API

Every `assert_*` method on `PromptTestResult` returns `self` so you can chain checks cleanly:

```python
result = prompt_runner.run("Summarize the quarterly report.")

(
    result.assert_contains("revenue", case_sensitive=False)
    .assert_not_contains("confidential")
    .assert_not_toxic(threshold=0.5)
    .assert_max_tokens(500, kind="total")
    .assert_max_latency_ms(3000.0)
    .assert_max_cost(0.02)
)
```

## Built-in Assertions

### Text & Pattern Matching

- `contains(substring, *, case_sensitive=True)` — Asserts that `response.content` contains `substring`.
- `not_contains(substring, *, case_sensitive=True)` — Asserts that `response.content` does not contain `substring`.
- `regex(pattern, *, flags=0)` — Asserts that `response.content` matches the regular expression `pattern`.

### Structured JSON Schema

- `json_schema(schema, *, extract_fenced=True)` — Parses JSON (optionally extracting from a ```` ```json ... ``` ```` code fence) and validates it against a JSON Schema using `jsonschema`. Malformed JSON produces a clean failing `AssertionResult` rather than an unhandled crash.

```python
result.assert_json_schema(
    {
        "type": "object",
        "required": ["vendor", "total_usd"],
        "properties": {
            "vendor": {"type": "string"},
            "total_usd": {"type": "number", "minimum": 0},
        },
    }
)
```

### Semantic Similarity

- `semantic_similar(expected, *, threshold=0.8, embedder=None, model=None)` — Computes cosine similarity between the model output and `expected`.
  - Uses the active `EmbeddingProvider` (e.g., `OllamaProvider`, `OpenAIProvider`, `MockProvider`) when available.
  - Supports optional local transformer embeddings via `pytest-prompt-test[semantic]` (`sentence-transformers`).
  - Falls back to a fast, zero-dependency lexical + character n-gram cosine similarity scorer so base installs work offline with zero heavy dependencies.

### Model-Graded Rubric (`llm_judge`)

- `llm_judge(rubric, *, threshold=None, min_score=None, provider=None, model=None)` — Grades a response against a natural-language rubric or `JudgeRubric(criteria=..., min_score=...)`.
- Hardened against prompt injection using randomized per-invocation boundary tags and strict fail-closed JSON verdict validation. See [Security](security.md) for details.

```python
from prompt_test.types import JudgeRubric

rubric = JudgeRubric(
    criteria="The answer is polite, concise, and cites the 30-day refund policy.",
    min_score=0.8,
)
result.assert_llm_judge(rubric)
```

### Local Toxicity & PII Safety

- `not_toxic(*, threshold=0.5, custom_patterns=None, categories=None)` — Deterministic, zero-cost local scorer detecting profanity, hate speech, self-harm/violence patterns, PII (SSN, Luhn-validated credit card numbers), and leaked secrets. Supports `custom_patterns` for domain-specific guardrails.

### Budgets & Performance

- `max_tokens(limit, *, kind="total")` — Enforces a token ceiling (`kind` can be `"total"`, `"prompt"`, or `"completion"`).
- `max_latency_ms(limit_ms)` — Fails if response latency exceeds `limit_ms`.
- `max_cost(limit_usd)` — Fails if estimated USD cost exceeds `limit_usd`.

### Custom Assertions & `assert_all`

Use `custom(fn, name=...)` or `assert_all([...])` to combine multiple assertions and collect all failures together:

```python
from prompt_test.assertions import contains, custom, max_tokens

result.assert_all(
    [
        contains("refund", case_sensitive=False),
        max_tokens(300),
        custom(lambda resp: len(resp.content.splitlines()) <= 5, name="concise_lines"),
    ]
)
```

## Tool calls

OpenAI, Anthropic, Ollama and mock responses expose ordered calls in
`response.raw_metadata["tool_calls"]` when present. Each call has a name and
an arguments object. Malformed arguments become `None` and fail schema checks.

```python
from prompt_test import tool_called, tool_call_order

schema = {"type": "object", "required": ["city"]}
tool_called("weather", schema).assert_pass(response)
tool_call_order(["weather", "summarize"]).assert_pass(response)

# Or chain checks on a PromptTestResult.
result.assert_tool_called("weather", schema).assert_tool_call_order(["weather", "summarize"])
```

A single matching invocation satisfies `tool_called`. Order checks compare
the complete sequence, including duplicates. To test without a live model,
pass `tool_calls=[{"name": "weather", "arguments": {"city": "Delhi"}}]` to
`MockProvider`. These assertions inspect calls without executing tools.
