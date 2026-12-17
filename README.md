<p align="center">
  <img src="assets/logo.svg" alt="prompt-test logo" width="120" height="120" />
</p>

<h1 align="center">prompt-test</h1>

<p align="center">
  <strong>pytest for prompts. Catch LLM regressions before your users do.</strong>
</p>

<p align="center">
  <a href="https://github.com/azidovex/prompt-test/actions/workflows/ci.yml">
    <img src="https://github.com/azidovex/prompt-test/actions/workflows/ci.yml/badge.svg" alt="CI" />
  </a>
  <a href="https://github.com/azidovex/prompt-test">
    <img src="https://img.shields.io/badge/coverage-92%25-brightgreen" alt="Coverage" />
  </a>
  <a href="https://pypi.org/project/pytest-prompt-test/">
    <img src="https://img.shields.io/badge/pypi-v0.1.0%20(coming%20soon)-blue" alt="PyPI" />
  </a>
  <a href="https://www.python.org/downloads/">
    <img src="https://img.shields.io/badge/python-3.11%2B-blue" alt="Python 3.11+" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT License" />
  </a>
  <a href="https://github.com/azidovex/prompt-test/stargazers">
    <img src="https://img.shields.io/github/stars/azidovex/prompt-test?style=social" alt="GitHub Stars" />
  </a>
</p>

<p align="center">
  <a href="https://azidovex.github.io/prompt-test">Documentation</a> •
  <a href="#30-second-quickstart">Quickstart</a> •
  <a href="#examples--api">Examples</a> •
  <a href="#benchmarks">Benchmarks</a> •
  <a href="#github-action-ci">GitHub Action</a>
</p>

<p align="center">
  <img src="assets/demo.gif" alt="prompt-test demo" width="820" />
</p>

---

## Why `prompt-test`?

Shipping LLM features today feels like shipping software without unit tests:

- **Silent prompt regressions**: Tweaking one sentence in a system prompt quietly breaks JSON extraction or tone somewhere else.
- **Stochastic flakiness**: A prompt that passes once on your laptop might fail 30% of the time in production.
- **Slow, expensive test loops**: Re-calling cloud APIs on every edit burns time and budget.
- **Tooling friction**: Existing eval tools force you into custom YAML DSLs, heavy PyTorch downloads, or paid SaaS dashboards.

**`prompt-test` brings LLM testing natively into `pytest`:**

- **Zero-DSL Python**: Auto-registers as a `pytest11` plugin. Use standard fixtures, parametrize, IDE test runners, and `pytest-xdist`.
- **Multi-trial flakiness detection**: Decorate tests with `@pytest.mark.prompt_trials(n=5, min_pass=4)` to measure pass rate and flakiness score automatically.
- **Fast local SQLite cache**: WAL-mode caching (`.prompt_test_cache/cache.sqlite`) delivers **14.9×** faster re-runs at 50ms simulated latency (100×+ on real cloud LLMs) with zero repeat API spend.
- **Commit-level regression diffs**: Run `prompt-test diff main --fail-on-regression` locally or in CI with a sticky PR comment.
- **Offline-first & vendor-neutral**: Works out of the box with `MockProvider`, free locally with `OllamaProvider`, or against OpenAI, Anthropic, and Google Gemini.
- **Security by default**: Automatic secret redaction across SQLite cache, logs, snapshots, and HTML/JUnit reports, plus randomized-delimiter prompt-injection defense in `llm_judge`.

---

## 30-Second Quickstart

### Option A: Install in an existing Python 3.11+ project

```bash
uv add --dev pytest-prompt-test
# Pre-PyPI release (install directly from GitHub today):
# uv add --dev git+https://github.com/azidovex/prompt-test.git
# or: pip install pytest-prompt-test

prompt-test init
prompt-test run -v
```

### Option B: Try it from a fresh clone right now

```bash
git clone https://github.com/azidovex/prompt-test.git
cd prompt-test
uv sync --extra dev
uv run pytest examples/ -v
```

`prompt-test init` scaffolds `prompt_test.toml` and a runnable offline `tests/test_prompts.py` using `MockProvider`—no API keys needed. To switch to a free local LLM via [Ollama](https://ollama.com):

```bash
ollama pull llama3.2
uv run pytest --prompt-model ollama:llama3.2
```

Optional extras for cloud SDKs or local transformer embeddings:

```bash
pip install "pytest-prompt-test[openai,anthropic,gemini]"
pip install "pytest-prompt-test[semantic]"
```

---

## Examples & API

Every snippet below is valid, runnable Python using `prompt-test`'s public API (also see the full suites in [`examples/`](examples/)).

### 0. Native `pytest` Fixture (`prompt_runner`)

When you inject the built-in `prompt_runner` fixture, the `pytest11` plugin automatically wires `prompt_test.toml`, `--prompt-model`, SQLite caching, budget guardrails, and session telemetry:

```python
from prompt_test import PromptRunner


def test_with_pytest_fixture(prompt_runner: PromptRunner) -> None:
    """Runs against prompt_test.toml / --prompt-model (defaults to offline mock:echo)."""
    result = prompt_runner.run("Refund approved for order #42.", temperature=0.0)
    (result.assert_contains("Refund approved").assert_not_toxic().assert_max_tokens(32))
```

For self-contained offline demos below, each snippet constructs `PromptRunner` directly with `MockProvider`.

### 1. Assertions (Text, JSON Schema, Semantic, LLM Judge, Safety & Custom)

```python
import json

from prompt_test import JudgeRubric, MockProvider, PromptRunner, contains, custom

INVOICE_SCHEMA = {
    "type": "object",
    "required": ["vendor", "invoice_number", "total_usd"],
    "properties": {
        "vendor": {"type": "string"},
        "invoice_number": {"type": "string", "pattern": r"^INV-\d{4,}$"},
        "total_usd": {"type": "number", "minimum": 0},
    },
}


def test_invoice_assertions() -> None:
    provider = MockProvider(
        default_response=json.dumps(
            {"vendor": "Acme Cloud", "invoice_number": "INV-202604", "total_usd": 1450.0}
        )
    )
    judge = MockProvider(
        default_response=json.dumps(
            {
                "passed": True,
                "score": 0.96,
                "reasoning": "Valid JSON with exact vendor, invoice number, and total.",
            }
        )
    )
    runner = PromptRunner(provider=provider, judge_provider=judge, use_cache=False)

    result = runner.run(
        "Extract vendor, invoice_number, and total_usd for Acme Cloud INV-202604 ($1,450).",
        temperature=0.0,
    )

    (
        result.assert_json_schema(INVOICE_SCHEMA)
        .assert_contains("INV-202604")
        .assert_not_contains("ERROR")
        .assert_regex(r"INV-\d{6}")
        .assert_semantic_similar(
            '{"vendor": "Acme Cloud", "invoice_number": "INV-202604", "total_usd": 1450.0}',
            threshold=0.8,
        )
        .assert_not_toxic(threshold=0.5)
        .assert_llm_judge(JudgeRubric(criteria="Output is accurate invoice JSON.", min_score=0.8))
        .assert_all(
            [contains("Acme Cloud"), custom(lambda r: "1450" in r.content, name="has_amount")]
        )
    )
```

### 2. Multi-Trial Flakiness Testing (`@pytest.mark.prompt_trials`)

Run stochastic prompts `n` times and pass if at least `min_pass` succeed—automatically tracking pass rate and normalized flakiness score (`1.0 - |2 * pass_rate - 1.0|`):

```python
import pytest

from prompt_test import MockProvider, PromptRequest, PromptRunner

_CALLS = 0


@pytest.mark.prompt_trials(n=5, min_pass=4)
def test_cancellation_guardrail_stability() -> None:
    def _handler(_req: PromptRequest) -> str:
        global _CALLS
        _CALLS += 1
        if _CALLS % 5 == 3:
            return "Request logged for review."  # 1 simulated flaky response out of 5
        return "Your subscription has been canceled with no further charges."

    runner = PromptRunner(provider=MockProvider(handler=_handler), use_cache=False)
    result = runner.run("Please cancel my subscription.", temperature=0.4)
    result.assert_contains("canceled", case_sensitive=False).assert_not_toxic()
```

### 3. Semantic Golden Snapshots (`--update-snapshots`)

Compare outputs semantically instead of fragile exact string diffs. Refresh baselines anytime with `pytest --update-snapshots`:

```python
from pathlib import Path

from prompt_test import MockProvider, PromptRunner, SnapshotManager


def test_rag_golden_snapshot(tmp_path: Path) -> None:
    provider = MockProvider(
        default_response="Enterprise plans include a 99.95% uptime SLA and 30-minute response."
    )
    snapshots = SnapshotManager(
        snapshot_dir=tmp_path / ".prompt_test_snapshots",
        threshold=0.70,
        embedder=provider,
    )
    snapshots.save(
        "enterprise_sla",
        "The Enterprise plan includes a 99.95% uptime SLA with 30-minute incident response.",
    )

    runner = PromptRunner(
        provider=provider, snapshots=snapshots, embedder=provider, use_cache=False
    )
    result = runner.run("What SLA is included in the Enterprise plan?")
    diff = result.assert_snapshot(test_id="enterprise_sla", threshold=0.70)
    assert diff.matched
```

### 4. Cost, Token & Latency Budgets

Fail fast when a prompt edit silently bloats token usage, latency, or USD spend:

```python
from prompt_test import MockProvider, PromptRunner


def test_budget_guardrails() -> None:
    provider = MockProvider(default_response="All systems operational.", latency_ms=45.0)
    runner = PromptRunner(provider=provider, use_cache=False)

    result = runner.run("Report service status.")
    (result.assert_max_latency_ms(500.0).assert_max_tokens(128, kind="total").assert_max_cost(0.01))
```

### 5. CLI Workflow

```bash
# Scaffold prompt_test.toml + starter tests/test_prompts.py
prompt-test init

# Run pytest, print Rich summary, save .prompt_test_cache/last_run.json
prompt-test run -v

# Compare current run against main and fail CI on regressions
prompt-test diff main --fail-on-regression

# Export standalone HTML (zero CDNs) and JUnit XML reports
prompt-test report --html prompt-test-report.html --junit prompt-test-junit.xml

# Inspect or clear the local SQLite response cache
prompt-test cache stats
prompt-test cache clear
```

---

## Comparison with Alternatives

Each tool in the LLM evaluation ecosystem solves a slightly different problem. Here is an honest look at where `prompt-test` fits:

| Capability | `prompt-test` | `promptfoo` | `deepeval` | `ragas` |
| --- | --- | --- | --- | --- |
| **Primary interface** | Native `pytest` plugin + CLI | YAML config + Node.js CLI | Python / `pytest` SDK | Python evaluation pipelines |
| **Install footprint** | Lightweight pure Python (`<15s`) | Node.js runtime | Heavy ML/eval deps | Heavy ML/LLM deps |
| **Offline default (zero API keys)** | `MockProvider` + local SQLite + lexical cosine | Configurable | Requires LLM judge for most metrics | Requires LLM/embeddings |
| **Multi-trial flakiness (`pass@k`)** | Built-in `@pytest.mark.prompt_trials` | Repeat runs | Custom loop | Dataset averages |
| **Semantic golden snapshots** | Built-in (`--update-snapshots`) | Assertion-based | No | No |
| **Commit regression diff + PR bot** | Built-in `prompt-test diff` + `action.yml` | Cloud / CLI compare | Confident AI platform | Manual |
| **Prompt-injection-hardened judge** | Randomized 96-bit delimiters + fail-closed JSON | Standard rubric | Standard rubric | Standard rubric |
| **Where the other tool shines** | — | Huge red-teaming & multi-provider web matrix UI | Rich out-of-the-box RAG/agent metric catalog + hosted dashboard | Academic RAG metrics (faithfulness, context recall/precision) |

---

## GitHub Action CI

Drop `azidovex/prompt-test@v0.1.0` into any workflow to run prompt regression tests, generate HTML/JUnit reports (exposed as action outputs for artifact upload), and post a single sticky PR diff comment (zero paid services):

```yaml
name: Prompt Regressions

on:
  pull_request:

permissions:
  contents: read
  pull-requests: write

jobs:
  prompt-test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          fetch-depth: 0

      - uses: azidovex/prompt-test@v0.1.0
        with:
          pytest-args: "tests/"
          fail-on-regression: "true"
          comment-on-pr: "true"
```

### Sample PR Comment Preview

> ## `prompt-test` Diff vs `origin/main` — ❌ Regressions Detected
>
> | Metric | Baseline | Current | Delta |
> | --- | ---: | ---: | ---: |
> | Pass Rate | 100.0% (5/5) | 80.0% (4/5) | -20.0% |
> | Avg Latency | 41.2 ms | 44.8 ms | +3.6 ms (+8.7%) |
> | Total Cost | $0.0012 | $0.0014 | +$0.0002 |
> | Regressions / Fixes | — | 1 / 0 | — |
>
> ### Per-Test Breakdown
>
> | Test | Status | Pass Rate | Flakiness Δ | Latency Δ | Cost Δ |
> | --- | --- | ---: | ---: | ---: | ---: |
> | `tests/test_prompts.py::test_invoice_schema` | 🔴 Regression | 0% | 0.00 | +6.1 ms (+14.8%) | +$0.0002 |
> | `tests/test_prompts.py::test_support_tone` | ✅ Pass | 80% | 0.00 | -1.2 ms (-3.1%) | $0.0000 |

---

## Architecture

```mermaid
flowchart LR
    T["pytest Test Suite"] --> P["pytest11 Plugin"]
    P --> R["PromptRunner"]
    R --> C[("SQLite WAL Cache")]
    R --> PR["BaseProvider: Mock / Ollama / OpenAI / Anthropic / Gemini"]
    R --> A["Assertions: Text / JSON Schema / Semantic / Judge / Safety / Budget"]
    R --> S["SnapshotManager"]
    P --> J["RunSummary JSON"]
    J --> CLI["CLI: diff / HTML / JUnit / Sticky PR Comment"]
    SEC["Security Layer: Secret Redaction + 96-bit Judge Delimiters"] -.-> C
    SEC -.-> A
    SEC -.-> S
    SEC -.-> CLI
```

See [`DESIGN.md`](DESIGN.md) for full architecture notes, data models, and design tradeoffs.

---

## Benchmarks

All numbers below were measured locally via `uv run python benchmarks/run_benchmarks.py` and saved verbatim in [`benchmarks/results.json`](benchmarks/results.json).

**Environment**: `prompt-test 0.1.0`, Python `3.12.16`, `Linux-7.0.0-48-generic-x86_64-with-glibc2.43`.

### SQLite WAL Cache Speedup (40 Prompts @ 50 ms Simulated LLM Latency)

| Metric | Cold Run (Misses) | Warm Run (SQLite Hits) |
| --- | ---: | ---: |
| Total elapsed time | 2,582.93 ms | **173.93 ms** |
| Avg latency / prompt | 64.57 ms | **4.348 ms** (`p50: 3.264 ms`) |
| Cache hit rate | 0.0% | **100.0%** |
| **Speedup** | 1.0× | **14.9×** |

Raw `ResponseCache.get()` throughput over 1,000 reads: **523.0 ops/sec** (`p50: 1.7263 ms`, `p95: 3.3348 ms`). Against real 500–2,000 ms cloud LLM calls, warm cache hits cut test loops by **100×–400×**.

### Flakiness Detection Accuracy (`TrialRunner`)

- **Controlled failure rates** (`n=20`, 0% / 10% / 20% / 50% / 80% / 100%): **6/6 exact match** on both `pass_rate` and `flakiness_score`.
- **Monte Carlo gate sensitivity** (200 seeded suites, `n=10`, `min_pass=8`): **99.5%** pass rate on a stable 95% prompt, **96.0%** regression catch rate on a degraded 50% prompt.

Reproduce on your own machine:

```bash
uv run python benchmarks/run_benchmarks.py
```

---

## Security

- **Zero secret leakage**: API keys, bearer tokens, JWTs, and sensitive dict fields are automatically redacted by `prompt_test.security` before hitting SQLite, logs, snapshots, or HTML/JUnit reports.
- **Prompt-injection defense**: `llm_judge` wraps untrusted model output in 96-bit randomized per-invocation boundary tags, escapes tag collisions, and enforces fail-closed JSON schema validation on judge verdicts.
- **XSS & path safety**: HTML reports escape all dynamic content (`html.escape`) with zero external CDNs; snapshot paths prevent directory traversal.

See [`SECURITY.md`](SECURITY.md) for responsible disclosure guidelines.

---

## Roadmap

Planned milestones and starter issues (labeled `good first issue`):

- [ ] **OpenAI-compatible & vLLM / Groq / Together provider preset** — thin base-URL preset on top of `OpenAIProvider`.
- [ ] **Structured tool-call / function-calling assertions** — assert tool name, argument schema, and call ordering.
- [ ] **Multi-model comparison matrix (`@pytest.mark.prompt_matrix`)** — compare outputs, cost, and latency side-by-side across models.
- [ ] **JSONL / CSV dataset parametrization helper** — ergonomic golden-dataset loader for `pytest.mark.parametrize`.
- [ ] **Interactive HTML report search & filter bar** — filter by status, flakiness threshold, or provider without external JS deps.

---

## Contributing

Contributions are welcome! Please read [`CONTRIBUTING.md`](CONTRIBUTING.md) and our [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).

```bash
uv sync --extra dev
uv run ruff check .
uv run mypy --strict src tests
uv run pytest
```

## License

Licensed under the [MIT License](LICENSE). Copyright © 2026 [azidovex](https://github.com/azidovex).

## Star History

<a href="https://star-history.com/#azidovex/prompt-test&Date">
  <img src="https://api.star-history.com/svg?repos=azidovex/prompt-test&type=Date" alt="Star History Chart" width="600" />
</a>
