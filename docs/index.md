# prompt-test

**`pytest` for prompts. Catch LLM regressions before your users do.**

`prompt-test` is a native `pytest` plugin, assertion library, and CLI for testing LLM prompts with the same rigor you apply to application code—without inventing a brittle YAML DSL or locking you into a paid SaaS dashboard.

## Why `prompt-test`?

- **Native `pytest` workflow**: Auto-registers via `pytest11` entry points. Use standard Python fixtures, parametrization, IDE test runners, and `pytest-xdist`.
- **Rich, composable assertions**: Deterministic text/regex, strict JSON Schema, local semantic similarity, prompt-injection-hardened `llm_judge`, deterministic toxicity/PII safety checks, and token/latency/cost budgets.
- **Built for non-determinism**: Mark flaky or stochastic prompts with `@pytest.mark.prompt_trials(n=5, min_pass=4)` to measure pass rate and flakiness score automatically.
- **Semantic golden snapshots**: Catch behavioral drift with embedding-backed snapshot comparisons and update baselines via `--update-snapshots`.
- **Fast local SQLite cache**: WAL-mode SQLite caching (`.prompt_test_cache/cache.sqlite`) speeds up iterative test runs and eliminates redundant API spend.
- **Multi-provider, zero lock-in**: Runs offline with `MockProvider`, free locally with `OllamaProvider`, or against OpenAI, Anthropic, and Google Gemini.
- **Commit-level regression diffs & CI**: Run `prompt-test diff main --fail-on-regression`, export standalone HTML & JUnit XML reports, and post sticky PR diff comments with the included GitHub Action.
- **Security by default**: Automatic secret redaction across cache, logs, snapshots, and reports, plus randomized-delimiter prompt-injection defenses for `llm_judge`.

## Architecture Overview

```mermaid
flowchart LR
    A[pytest test suite] --> B[prompt-test pytest11 plugin]
    B --> C[PromptRunner]
    C --> D[(SQLite WAL Cache)]
    C --> E[BaseProvider: Mock / Ollama / OpenAI / Anthropic / Gemini]
    C --> F[Assertions: Schema / Semantic / Judge / Safety / Budget]
    C --> G[SnapshotManager]
    B --> H[RunSummary JSON]
    H --> I[CLI: diff / HTML / JUnit / PR Comment]
```

## Next Steps

- Follow the [Quickstart](quickstart.md) to scaffold and run your first prompt test in under 60 seconds.
- Explore the full [Assertions](assertions.md) reference.
- Configure local or cloud [Providers](providers.md).
- Set up [Flakiness & Snapshots](flakiness-and-snapshots.md) and [CLI & CI](cli-and-ci.md).
