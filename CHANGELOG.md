# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- JSON and Markdown output formats for `prompt-test cache stats`, with secret-bearing paths redacted.
- Added `word_count` and `char_count` length-budget assertions (plus `assert_word_count` / `assert_char_count` helpers and `PromptTestResult` chaining methods).

## [0.1.1] - 2026-12-17

### Changed

- Initial PyPI release published under the distribution name `pytest-prompt-test` via GitHub Actions Trusted Publishing (CLI `prompt-test`, `pytest11` plugin, and Python package `prompt_test` remain unchanged).
- Updated installation instructions, GitHub Action `package-spec` default, and PyPI badges for `pytest-prompt-test`.

## [0.1.0] - 2026-12-17

### Added

- **Native `pytest` Plugin (`pytest11`)**:
  - Zero-config auto-registration with fixtures (`prompt_config`, `prompt_cache`, `prompt_budget`, `prompt_provider`, `prompt_snapshots`, `prompt_snapshot`, `prompt_runner`).
  - Markers: `@pytest.mark.prompt_trials(n=..., min_pass=...)`, `@pytest.mark.prompt_model(...)`, `@pytest.mark.prompt_budget(max_usd=...)`, and `@pytest.mark.prompt_no_cache`.
  - Pytest CLI options: `--update-snapshots`, `--prompt-no-cache`, `--prompt-cache-dir`, `--prompt-provider`, `--prompt-model`, `--prompt-trials`, `--prompt-max-cost`, and `--prompt-report-json`.
  - Terminal summary section reporting pass/fail counts, flakiness scores, cache hit rate, token usage, cost, and average latency.
- **Composable Assertion Library (`prompt_test.assertions`)**:
  - Text & pattern assertions: `contains`, `not_contains`, `regex`.
  - Structured output validation: `json_schema` (with fenced JSON extraction and graceful malformed-JSON handling).
  - Semantic similarity: `semantic_similar` with provider embeddings, optional `sentence-transformers` extra, and fast zero-dependency lexical/n-gram cosine fallback.
  - Prompt-injection-hardened `llm_judge` with 96-bit randomized boundary delimiters and fail-closed `JudgeVerdict` JSON schema validation.
  - Deterministic local safety scorer: `not_toxic` (profanity, hate, violence/self-harm, PII, leaked secrets, and custom patterns).
  - Resource guardrails: `max_tokens`, `max_latency_ms`, `max_cost`, plus `custom` callables and `assert_all`.
- **Semantic Golden Snapshots (`SnapshotManager`)**:
  - Embedding-backed snapshot comparison in `.prompt_test_snapshots/` with `--update-snapshots`, atomic disk writes, path-traversal protection, and secret redaction.
- **Multi-Provider Support (`prompt_test.providers`)**:
  - Unified `BaseProvider` ABC and `ProviderRegistry` with `MockProvider`, `OllamaProvider`, `OpenAIProvider`, `AnthropicProvider`, and `GeminiProvider`, plus shared exponential-backoff retry and secret-safe error mapping.
- **Local SQLite WAL Cache (`ResponseCache`)**:
  - Content-addressed SQLite cache (`.prompt_test_cache/cache.sqlite`) with WAL mode, `busy_timeout=5000` for `pytest-xdist` concurrency, corruption recovery, and deep secret redaction.
- **CLI, Reporting & Commit Diff Engine (`prompt-test`)**:
  - Commands: `prompt-test init`, `prompt-test run`, `prompt-test diff <git-ref>` (`--format table|markdown|json`, `--fail-on-regression`), `prompt-test report` (standalone HTML + JUnit XML), `prompt-test cache stats|clear`, and `prompt-test --version`.
  - Reusable composite GitHub Action (`action.yml`) with HTML/JUnit reports, Job Summary, and single sticky PR diff comment.
- **Security by Default (`prompt_test.security`)**:
  - ReDoS-safe secret redaction across SQLite cache, logs, snapshots, diffs, and HTML/JUnit reports.
  - Strict HTML escaping (`html.escape`) and XML 1.0 control-character sanitization in reports.
- **Examples, Benchmarks & Documentation**:
  - Three runnable offline/Ollama example suites under `examples/` (JSON extraction, customer-support guardrails, RAG faithfulness).
  - Reproducible SQLite cache and flakiness detection benchmarks in `benchmarks/run_benchmarks.py`.
  - Full `mkdocs-material` documentation site under `docs/` and GitHub Actions workflows for CI, Docs, and PyPI Trusted Publishing.

[Unreleased]: https://github.com/azidovex/prompt-test/compare/v0.1.1...HEAD
[0.1.1]: https://github.com/azidovex/prompt-test/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/azidovex/prompt-test/releases/tag/v0.1.0
