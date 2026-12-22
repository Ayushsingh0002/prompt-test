# CLI & CI Integration

`prompt-test` ships with a Rich-powered Typer CLI and a reusable composite GitHub Action (`action.yml`) for automated regression gating on every pull request.

## CLI Commands

### `prompt-test init`

Scaffolds `prompt_test.toml` and an offline starter suite at `tests/test_prompts.py`:

```bash
prompt-test init
prompt-test init --dir ./my-project --force
```

### `prompt-test run`

Wraps `pytest`, writes a structured `RunSummary` JSON report to `.prompt_test_cache/last_run.json`, renders a Rich summary table (pass rate, flakiness, cache hit rate, cost, latency), and propagates `pytest`'s exit code:

```bash
prompt-test run -v
prompt-test run --html report.html --junit junit.xml tests/
```

### `prompt-test diff`

Compares the current run against a baseline from a git ref (checking `.prompt_test_cache/baseline.json` or `.prompt_test_baseline.json` in that ref, or falling back to a temporary `git worktree` run) or an explicit `--baseline` JSON file:

```bash
# Terminal diff table against main
prompt-test diff main

# Fail CI if any test regresses (pass -> fail)
prompt-test diff main --fail-on-regression

# Markdown table for PR comments
prompt-test diff main --format markdown --output diff.md

# Diff against an explicit baseline file
prompt-test diff --baseline .prompt_test_baseline.json --format json
```

### `prompt-test report`

Renders standalone HTML (zero external CDNs, dark/light responsive CSS) and/or CI-ready JUnit XML reports from any saved `RunSummary` JSON:

```bash
prompt-test report --html prompt-test-report.html --junit prompt-test-junit.xml
```

### `prompt-test cache`

Inspect or clear the local SQLite response cache:

```bash
prompt-test cache stats
prompt-test cache stats --format json
prompt-test cache stats --format markdown
prompt-test cache clear
```

The default format is a Rich table. JSON includes the six cache statistics fields
with hit rate as a fraction and size in bytes. Hit and miss counts are session-local.
Markdown emits a summary table. Paths containing recognized secret patterns are redacted.

## Pytest Plugin Flags

When running `pytest` directly, these flags are available automatically:

| Flag | Description |
| --- | --- |
| `--update-snapshots` | Create or update semantic golden snapshots instead of failing |
| `--prompt-no-cache` | Bypass SQLite response cache reads for the session |
| `--prompt-cache-dir PATH` | Override SQLite cache directory |
| `--prompt-provider NAME` | Override provider (`mock`, `ollama`, `openai`, `anthropic`, `gemini`) |
| `--prompt-model SPEC` | Override `provider:model` spec (e.g. `ollama:llama3.2`) |
| `--prompt-trials N` | Override trial count globally |
| `--prompt-max-cost USD` | Enforce a session-wide USD cost cap |
| `--prompt-report-json PATH` | Emit structured `RunSummary` JSON |

## GitHub Action (`action.yml`)

Add automated prompt regression checks and a sticky PR diff comment with zero paid services:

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

      - uses: azidovex/prompt-test@v0.1.1
        with:
          pytest-args: "tests/"
          fail-on-regression: "true"
          comment-on-pr: "true"
```

The action installs `uv` and `prompt-test`, runs your test suite, generates HTML and JUnit XML reports, writes a Job Summary, and posts/updates a single sticky PR comment containing the regression diff table.
