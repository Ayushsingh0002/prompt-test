# Contributing to prompt-test

Thank you for your interest in contributing to **prompt-test**! We welcome bug reports, feature requests, documentation improvements, and pull requests.

Please review our [Code of Conduct](CODE_OF_CONDUCT.md) before participating.

## Development Setup

`prompt-test` requires **Python 3.11+** and uses [uv](https://docs.astral.sh/uv/) for fast, reproducible environment and dependency management.

1. **Fork and clone the repository:**

   ```bash
   git clone https://github.com/azidovex/prompt-test.git
   cd prompt-test
   ```

2. **Install dependencies (including dev tools):**

   ```bash
   uv sync --extra dev
   ```

   To also install optional provider or documentation extras:

   ```bash
   uv sync --extra dev --extra docs
   ```

3. **Install pre-commit hooks (recommended):**

   ```bash
   uv run pre-commit install
   ```

## Common Development Commands

Run all checks locally before opening a pull request:

```bash
# Lint with ruff
uv run ruff check .

# Format check (or drop --check to auto-format)
uv run ruff format --check .

# Strict static type checking with mypy
uv run mypy --strict src

# Run the test suite
uv run pytest

# Run tests with coverage
uv run pytest --cov=prompt_test --cov-report=term-missing
```

## Coding Standards

- **Typing:** All code in `src/` must pass `mypy --strict`. Use Pydantic v2 models and explicit type annotations throughout.
- **Formatting & Linting:** Code is formatted and linted with `ruff` (100-character line length, Python 3.11+ syntax).
- **Tests:** Every bug fix or new feature must include unit tests. Mock external LLM HTTP calls (e.g., via `respx` or mock providers) so the core test suite runs deterministically offline and without API keys.
- **Security:** Never log, cache, or persist raw API keys or credentials. All new outputs (logs, cache entries, reports, snapshots) must pass through `prompt_test.security` redaction utilities.

## Commit Messages

We follow [Conventional Commits](https://www.conventionalcommits.org/):

- `feat: add cosine similarity assertion threshold option`
- `fix: redact bearer tokens in cached provider headers`
- `docs: add Ollama quickstart guide`
- `test: add property-based tests for trial pass-rate math`
- `chore: update ruff and mypy versions`
- `refactor: simplify SQLite cache key hashing`

## Pull Request Process

1. Create a feature branch from `main`:
   ```bash
   git checkout -b feat/your-feature-name
   ```
2. Keep pull requests focused on a single concern.
3. Ensure `ruff check`, `ruff format --check`, `mypy --strict src`, and `pytest` all pass.
4. Update documentation and `CHANGELOG.md` (under `Unreleased`) when introducing user-facing changes.
5. Open a pull request against `main` and fill out the PR template.

## Reporting Issues

- **Bugs:** Use the [Bug Report](https://github.com/azidovex/prompt-test/issues/new?template=bug_report.yml) form.
- **Features:** Use the [Feature Request](https://github.com/azidovex/prompt-test/issues/new?template=feature_request.yml) form.
- **Security vulnerabilities:** Please follow [SECURITY.md](SECURITY.md) instead of opening a public issue.
