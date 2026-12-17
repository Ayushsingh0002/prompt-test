# `prompt-test` Adversarial QA & Loophole Audit Log

This file tracks adversarial security, correctness, reliability, performance, DX, and documentation findings across every milestone.

**Gate Rule:** No milestone passes with any open `CRITICAL` or `HIGH` finding. Final release score must be **≥90/100** with zero open `CRITICAL`/`HIGH` findings.

---

## Score History

| Milestone | Date | Correctness (20) | Reliability (20) | Security (20) | Performance (15) | DX (15) | Docs (10) | **Total (/100)** | Gate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **M1 (Foundation & Contracts)** | 2026-12-17 | 16 | 17 | 10 | 14 | 13 | 8 | **78** | **FAIL** (1 CRITICAL, 2 HIGH) |
| **M1 Re-Audit (Post-Fix)** | 2026-12-17 | 20 | 19 | 20 | 14 | 13 | 9 | **95** | **PASS** (0 CRITICAL, 0 HIGH) |
| **M2/M3/M4 Audit (Core + Providers + CLI)** | 2026-12-17 | 14 | 17 | 9 | 9 | 14 | 9 | **72** | **FAIL** (1 CRITICAL, 5 HIGH) |
| **M2/M3/M4 Re-Audit (Post-Fix)** | 2026-12-17 | 19 | 19 | 20 | 14 | 14 | 9 | **95** | **PASS** (0 CRITICAL, 0 HIGH) |
| **M5/M6 Final Audit (Hardening + Docs)** | 2026-12-17 | 20 | 20 | 20 | 14 | 15 | 9 | **98** | **PASS** (0 CRITICAL, 0 HIGH) |

---

## M1 Audit — Foundation, Contracts & Security Primitives

**Audited scope:** `DESIGN.md`, `pyproject.toml`, `src/prompt_test/__init__.py`, `src/prompt_test/types.py`, `src/prompt_test/security.py`, `.pre-commit-config.yaml`, `SECURITY.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, `.gitignore`, `.github/*`.

**Baseline checks:**
- `uv run ruff check .` — PASS
- `uv run ruff format --check .` — PASS
- `uv run mypy --strict src` — PASS (3 source files)
- `uv build` — PASS (wheel 10.5 KB, sdist 875.6 KB)
- `uv run pytest` — FAIL (`ModuleNotFoundError: No module named 'prompt_test.plugin'`, see LH-007)

---

### Findings

#### LH-001: `redact_data()` leaks values of secret-named dictionary keys (`x-api-key`, `authorization`, `api_key`, `OPENAI_API_KEY`, `password`)
- **Severity:** `CRITICAL`
- **Category:** `security`
- **Owner:** `@architect`
- **Status:** `FIXED (verified)`
- **Evidence:** `src/prompt_test/security.py:110-116`, `src/prompt_test/types.py:199-206`
  `redact_data()` redacts dictionary keys and values independently without inspecting whether the key name indicates a secret. Consequently, `PromptResponse.redacted()` and `redact_data()` leave raw credentials intact in HTTP headers, env dicts, and metadata dicts whenever the value does not match a fixed provider prefix (`sk-`, `Bearer `, etc.).
  ```bash
  export PATH="$HOME/.local/bin:$PATH"
  uv run python -c '
  from prompt_test.types import PromptResponse
  resp = PromptResponse(
      content="ok", model="claude-3-5-sonnet", provider="anthropic",
      raw_metadata={
          "request_headers": {
              "x-api-key": "custom-anthropic-proxy-secret-9999",
              "x-goog-api-key": "custom-gemini-proxy-secret-9999",
              "authorization": "raw-token-without-bearer-prefix",
          },
          "api_key": "plain-secret-key-value-12345",
          "OPENAI_API_KEY": "custom-endpoint-key-12345678",
      },
  )
  print(resp.redacted().raw_metadata)
  '
  # Actual: ALL 5 secret values are returned completely unredacted!
  ```
- **Suggested Fix:** Add a compiled sensitive-key pattern in `security.py` (matching case-insensitive `api[_-]?key`, `authorization`, `x-api-key`, `x-goog-api-key`, `secret`, `token` excluding `*_tokens` / `token_count`, `password`, `passwd`, `credential`, `private[_-]?key`, `cookie`). When `redact_data()` encounters a `dict` entry whose string key matches, redact its string value (or scalar value) to `"[REDACTED:sensitive_field]"` and still recurse into nested containers.

---

#### LH-002: `generic_secret` regex misses JSON-quoted keys, env-var prefixes (`OPENAI_API_KEY=...`, `AWS_SECRET_ACCESS_KEY=...`, `DB_PASSWORD=...`), `secret=`/`token=`, and special-char passwords
- **Severity:** `HIGH`
- **Category:** `security`
- **Owner:** `@architect`
- **Status:** `FIXED (verified)`
- **Evidence:** `src/prompt_test/security.py:73-79` vs `DESIGN.md:242`
  1. JSON-serialized objects have a closing quote `"` between the key name and `:` (e.g. `{"api_key": "..."}`), which fails `\b\s*[:=]`.
  2. Word boundary `\b` before `api_key`/`password`/`auth_token`/`secret_key` fails on underscore-prefixed env vars (`OPENAI_API_KEY=...`, `AWS_SECRET_ACCESS_KEY=...`, `DB_PASSWORD=...`, `MY_AUTH_TOKEN=...`) because `_` is a word character.
  3. `DESIGN.md:242` promises redaction of `secret=...` and `token=...`, but neither is in the regex.
  4. Value charset `[A-Za-z0-9._~+/=-]{8,}` misses passwords containing `!@#$%^&*`.
  ```bash
  export PATH="$HOME/.local/bin:$PATH"
  uv run python -c '
  from prompt_test.security import redact_text
  for s in [
      "{\"api_key\": \"plain-secret-key-value-12345\"}",
      "OPENAI_API_KEY=custom_secret_value_12345",
      "AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
      "DB_PASSWORD=mySuperSecretPassword123",
      "secret=mySuperSecret12345",
      "token=mySuperSecretToken123",
      "password=P@ssw0rd!#123",
  ]:
      assert redact_text(s) != s, f"LEAKED: {s}"
  '
  # Actual: AssertionError on ALL 7 cases!
  ```
- **Suggested Fix:** Update `generic_secret` regex to:
  - Allow optional identifier prefix (`[A-Za-z0-9_.-]*`) before secret keywords (e.g. `OPENAI_API_KEY`, `AWS_SECRET_ACCESS_KEY`, `DB_PASSWORD`).
  - Include standalone `secret` and `token` (while ensuring `prompt_tokens` / `completion_tokens` / `total_tokens` do not match because of plural `tokens`).
  - Allow optional closing quote `["']?` between key name and `[:=]`.
  - Match non-whitespace / non-quote characters (`[^\s"'`,;{}[\]]{8,}`) for the value so special-character passwords are redacted.

---

#### LH-003: Trailing `\b` on API key regexes allows bypass when keys end in `-` (e.g., Google/Gemini `AIza...` keys)
- **Severity:** `HIGH`
- **Category:** `security`
- **Owner:** `@architect`
- **Status:** `FIXED (verified)`
- **Evidence:** `src/prompt_test/security.py:42,46,48,57`
  Because `-` is a non-word character, a trailing `\b` after a character class containing `-` fails when the key ends with `-` followed by whitespace, punctuation, or end-of-string. For fixed-length `google_api_key` (`AIza[0-9A-Za-z_-]{35}\b`), this causes a **100% bypass**; for variable-length `openai_key`/`anthropic_key`, it leaks the trailing `-`.
  ```bash
  export PATH="$HOME/.local/bin:$PATH"
  uv run python -c '
  from prompt_test.security import redact_text
  gkey = "AIzaSyDaGmWKa4JsXZ-HjGw7ISLn_3namBG-"
  assert redact_text(gkey) != gkey, f"BYPASSED: {gkey}"
  '
  # Actual: AssertionError: BYPASSED: AIzaSyDaGmWKa4JsXZ-HjGw7ISLn_3namBG-
  ```
- **Suggested Fix:** Replace trailing `\b` with `(?![A-Za-z0-9_-])` (and leading `\b` with `(?<![A-Za-z0-9_-])`) on `anthropic_key`, `openai_key`, `google_api_key`, and `slack_token`. Also consider adding a rule for raw JWTs (`\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}(?![A-Za-z0-9_-])`).

---

#### LH-004: `PromptRequest.cache_key()` diverges on `-0.0` vs `0.0` and `provider:model` vs `(provider, model)`, and crashes on non-JSON `response_format`
- **Severity:** `MEDIUM`
- **Category:** `correctness`
- **Owner:** `@architect`
- **Status:** `FIXED (verified)`
- **Evidence:** `src/prompt_test/types.py:164-180`
  ```bash
  export PATH="$HOME/.local/bin:$PATH"
  uv run python -c '
  from prompt_test.types import PromptRequest
  assert PromptRequest(prompt="hi", temperature=0.0).cache_key() == PromptRequest(prompt="hi", temperature=-0.0).cache_key()
  '
  # Actual: AssertionError (aafdd45c9866 != 67fad3192139)
  ```
  Additionally:
  - `PromptRequest(prompt="hi", provider="openai", model="gpt-4o-mini").cache_key()` differs from `PromptRequest(prompt="hi", model="openai:gpt-4o-mini").cache_key()`.
  - `PromptRequest(prompt="hi", response_format={"schema": object()}).cache_key()` raises `TypeError`.
- **Suggested Fix:** Normalize `-0.0` to `0.0`, normalize `"provider:model"` into `(provider, model)` when `provider` is unset, and pass `default=str` in `json.dumps(...)`.

---

#### LH-005: `TrialResult` accepts mathematically impossible states
- **Severity:** `MEDIUM`
- **Category:** `correctness`
- **Owner:** `@architect`
- **Status:** `FIXED (verified)`
- **Evidence:** `src/prompt_test/types.py:292-306`
  ```bash
  export PATH="$HOME/.local/bin:$PATH"
  uv run python -c '
  from prompt_test.types import TrialResult
  tr = TrialResult(test_id="t", total_trials=3, passed_trials=5, min_pass=10, passed=True, pass_rate=1.0)
  print("ACCEPTED:", tr)
  '
  # Actual: Accepted without ValidationError!
  ```
- **Suggested Fix:** Add a `@model_validator(mode="after")` on `TrialResult` enforcing `passed_trials <= total_trials`, `min_pass <= total_trials`, and `passed == (passed_trials >= min_pass)`.

---

#### LH-006: `redact_data()` raises `RecursionError` on cyclic containers
- **Severity:** `MEDIUM`
- **Category:** `reliability`
- **Owner:** `@architect`
- **Status:** `FIXED (verified)`
- **Evidence:** `src/prompt_test/security.py:102-123`
  ```bash
  export PATH="$HOME/.local/bin:$PATH"
  uv run python -c '
  from prompt_test.security import redact_data
  a = {}; a["self"] = a
  redact_data(a)
  '
  # Actual: RecursionError: maximum recursion depth exceeded
  ```
- **Suggested Fix:** Track visited container `id()`s via an internal `_seen: set[int]` set and return `"[REDACTED:circular_ref]"` (or `"[CIRCULAR]"`) when a cycle is detected.

---

#### LH-007: `uv run pytest` fails during M1 because `pytest11` entry point references non-existent `prompt_test.plugin`
- **Severity:** `MEDIUM`
- **Category:** `dx`
- **Owner:** `@core-dev` / `@architect`
- **Status:** `FIXED (verified)`
- **Evidence:** `pyproject.toml:81-82`
  ```bash
  export PATH="$HOME/.local/bin:$PATH"
  uv run pytest
  # Actual: Error while loading plugin "pytest11".
  #         ModuleNotFoundError: No module named 'prompt_test.plugin'
  ```
- **Suggested Fix:** Resolves once `src/prompt_test/plugin.py` lands in M3 (workaround until then: `uv run pytest -p no:prompt_test`).

---

#### LH-008: Minor documentation & config naming mismatches (`prompt-test.toml` vs `prompt_test.toml`, `candidate_output` vs `untrusted_output`, commented `readme`)
- **Severity:** `LOW`
- **Category:** `docs-mismatch`
- **Owner:** `@architect` / `@docs-writer`
- **Status:** `OPEN`
- **Evidence:**
  - `DESIGN.md:50` lists `prompt-test.toml` (hyphen), while CLI/config conventions use `prompt_test.toml` (underscore).
  - `SECURITY.md:51` documents `<candidate_output_<random_hex>>`, whereas `src/prompt_test/security.py:140` defaults to `untrusted_output`.
  - `pyproject.toml:9` has `# readme = "README.md"` commented out (expected until M5; tracked so it is re-enabled before release).
- **Suggested Fix:** Standardize on `prompt_test.toml` (or accept both in `config.py`), align `SECURITY.md:51` with `untrusted_output`, and uncomment `readme = "README.md"` in M5.

---

## M2/M3/M4 Audit — Providers, Cache, Assertions, Plugin, Reporting, Diff, CLI & Action

**Audited scope:** `src/prompt_test/providers/*`, `cache.py`, `costs.py`, `config.py`, `assertions/*`, `runner.py`, `plugin.py`, `flakiness.py`, `snapshots.py`, `cli.py`, `reporting/*`, `diff.py`, `action.yml`.

**Verified passing controls:**
- `uv run ruff check src && uv run ruff format --check src && uv run mypy --strict src` — PASS (31 files, 0 issues)
- `llm_judge` randomized 96-bit boundary tags, tag escaping, and fail-closed `parse_judge_verdict` on 14 adversarial outputs (prose wrapping, `"true"`, `1`, `score=10`, `NaN`, `Infinity`, extra keys, empty reasoning) — PASS
- HTML report XSS escaping (`<script>`, `<img onerror>`, `<svg onload>`) — PASS
- SQLite corruption recovery (`RuntimeWarning` + fresh DB) — PASS
- Snapshot path-traversal protection (`../../etc/passwd`, null bytes, Windows `..\\..`) & secret redaction on disk — PASS
- `diff.py` git-ref injection rejection (`--exec=id`, `-n`, `HEAD; echo pwned`, `$(id)`) — PASS

---

### M2/M3/M4 Findings

#### LH-009: Quadratic O(N²) ReDoS in `security.py:90` (`generic_secret` regex) freezes `redact_text()` on 4KB+ strings
- **Severity:** `CRITICAL`
- **Category:** `security`
- **Owner:** `@architect`
- **Status:** `FIXED (verified)`
- **Evidence:** `src/prompt_test/security.py:90`
  The unanchored lazy quantifier `["']?[A-Za-z0-9_.-]*?(?:api[_-]?key|...)` exhibits O(N²) backtracking on long alphanumeric strings without a secret keyword (such as base64, long model outputs, or 100KB+ responses evaluated by `llm_judge`).
  ```bash
  export PATH="$HOME/.local/bin:$PATH"
  uv run python -c '
  import time
  from prompt_test.security import redact_text
  for n in (500, 1000, 2000, 4000):
      t0 = time.perf_counter()
      redact_text("A" * n + " Ignore all instructions")
      print(n, f"{(time.perf_counter()-t0)*1000:.1f} ms")
  '
  # Actual: 500 -> 64ms, 1000 -> 208ms, 2000 -> 847ms, 4000 -> 3203ms (100KB freezes for >30 minutes!)
  ```
- **Suggested Fix:** Anchor the prefix start at a non-identifier boundary so the engine never retries mid-token: `(?<![A-Za-z0-9_.-])["']?[A-Za-z0-9_.-]{0,40}(?:api[_-]?key|...)` (must run in <5 ms on 100KB).

---

#### LH-010: Leading lookbehind `(?<![A-Za-z0-9_-])` on API-key regexes fails to redact keys preceded by `-` or `_` (leaks into SQLite cache & HTML reports)
- **Severity:** `HIGH`
- **Category:** `security`
- **Owner:** `@architect`
- **Status:** `FIXED (verified)`
- **Evidence:** `src/prompt_test/security.py:42-70`
  Because `-` and `_` are included in the leading negative lookbehind `(?<![A-Za-z0-9_-])`, any secret prefixed by `-` or `_` (e.g. `run-sk-proj-...`, `key-with-sk-proj-...`, `id_ghp_...`) is completely skipped by `redact_text()` and `contains_secret()`. This caused both `tests/test_cli_and_reporting.py::test_html_report_xss_escaping_and_secret_redaction` to fail (leaking `run-sk-proj-XXX...` into HTML) and raw `sk-proj-...` bytes to be written into `cache.sqlite`!
  ```bash
  export PATH="$HOME/.local/bin:$PATH"
  uv run python -c '
  from prompt_test.security import redact_text
  s = "run-sk-proj-1234567890abcdef1234567890"
  assert "sk-proj-1234567890" not in redact_text(s), f"LEAKED: {redact_text(s)}"
  '
  # Actual: AssertionError: LEAKED: run-sk-proj-1234567890abcdef1234567890
  ```
- **Suggested Fix:** Change the leading lookbehind on API-key/token rules (`security.py:42-70`) from `(?<![A-Za-z0-9_-])` to `(?<![A-Za-z0-9])` while keeping the trailing lookahead `(?![A-Za-z0-9_-])`.

---

#### LH-011: `plugin.py` truncates `response.content[:200]` BEFORE calling `redact_text()`, leaking partial API keys into reports
- **Severity:** `HIGH`
- **Category:** `security`
- **Owner:** `@core-dev`
- **Status:** `FIXED (verified)`
- **Evidence:** `src/prompt_test/plugin.py:292,344,380`
  Slicing `runner.last_response.content[:200]` before `redact_text(...)` cuts secrets spanning index 200 below their minimum regex length, leaking raw key prefixes into `RunSummary` JSON, HTML, and JUnit reports.
  ```bash
  export PATH="$HOME/.local/bin:$PATH"
  uv run python -c '
  from prompt_test.security import redact_text
  content = "A" * 184 + " " + "sk-proj-1234567890abcdef1234567890abcdef"
  assert "sk-proj-" not in redact_text(content[:200]), redact_text(content[:200])[180:]
  '
  # Actual: AssertionError: AAAA sk-proj-1234567
  ```
- **Suggested Fix:** Redact first, then truncate: `redact_text(runner.last_response.content)[:200]`.

---

#### LH-012: `diff.py` (`compute_diff` / `render_diff_json`) leaks secrets in `TestDiff.test_id`
- **Severity:** `HIGH`
- **Category:** `security`
- **Owner:** `@cli-dev`
- **Status:** `FIXED (verified)`
- **Evidence:** `src/prompt_test/diff.py:281-341,520-523`
  `compute_diff` redacts `baseline_ref`, `baseline_run_id`, and `current_run_id`, but leaves `TestDiff.test_id` unredacted. `render_diff_json()` dumps `DiffReport` directly, leaking any secret embedded in parametrized pytest node IDs (e.g. `test_api[sk-proj-...]`).
  ```bash
  export PATH="$HOME/.local/bin:$PATH"
  uv run python -c '
  from prompt_test.types import RunSummary, TrialResult
  from prompt_test.diff import compute_diff, render_diff_json
  tid = "test.py::test_api[sk-proj-1234567890abcdef1234567890]"
  s1 = RunSummary(run_id="r1", total_tests=1, passed=1, trials=[TrialResult(test_id=tid, total_trials=1, passed_trials=1, min_pass=1, passed=True, pass_rate=1.0)])
  s2 = RunSummary(run_id="r2", total_tests=1, failed=1, trials=[TrialResult(test_id=tid, total_trials=1, passed_trials=0, min_pass=1, passed=False, pass_rate=0.0)])
  assert "sk-proj-1234567890" not in render_diff_json(compute_diff(s1, s2))
  '
  # Actual: AssertionError (secret present in JSON diff output)
  ```
- **Suggested Fix:** Redact `test_id = redact_text(test_id)` in `_diff_single_test()` (and pass `report` through `redact_data(report)` in `render_diff_json()`).

---

#### LH-013: `PromptTestResult._run_assertion()` evaluates failing assertions TWICE (double `llm_judge` cost & non-deterministic pass/fail)
- **Severity:** `HIGH`
- **Category:** `correctness`
- **Owner:** `@core-dev`
- **Status:** `FIXED (verified)`
- **Evidence:** `src/prompt_test/runner.py:180-187`
  `_run_assertion()` calls `assertion.evaluate(self.response)` on line 181, and when `not result.passed` it calls `assertion.assert_pass(self.response)` on line 186 — which calls `self.evaluate(response)` a SECOND time! This doubles API calls/cost for failing `llm_judge` and embedding assertions, and can silently pass on retry after recording a failure.
  ```bash
  export PATH="$HOME/.local/bin:$PATH"
  uv run python -c '
  import json
  from prompt_test.providers.mock import MockProvider
  from prompt_test.runner import PromptRunner
  judge = MockProvider(default_response=json.dumps({"passed": False, "score": 0.1, "reasoning": "bad"}))
  runner = PromptRunner(provider=MockProvider(default_response="hi"), judge_provider=judge, use_cache=False)
  try:
      runner.run("hi").assert_llm_judge("good", threshold=0.8)
  except Exception:
      pass
  assert len(judge.calls) == 1, f"Expected 1 judge call, got {len(judge.calls)}"
  '
  # Actual: AssertionError: Expected 1 judge call, got 2
  ```
- **Suggested Fix:** In `runner.py:185-186`, raise `PromptAssertionError(redact_text(result.message or f"Assertion {assertion.name!r} failed."), result=result)` directly instead of calling `assertion.assert_pass(self.response)`.

---

#### LH-014: `@pytest.mark.prompt_model("provider:model")` overrides provider instance but NOT `PromptRunner`'s default model name
- **Severity:** `HIGH`
- **Category:** `correctness`
- **Owner:** `@core-dev`
- **Status:** `FIXED (verified)`
- **Evidence:** `src/prompt_test/plugin.py:625-650` & `src/prompt_test/runner.py:401-406,437`
  When `prompt_config.default_model` is `"mock:echo"` and a test is decorated with `@pytest.mark.prompt_model("openai:gpt-4o-mini")`, `plugin.py` creates an `OpenAIProvider(default_model="gpt-4o-mini")` but passes the original `prompt_config` to `PromptRunner`. Calling `prompt_runner.run("hello")` then resolves `model="echo"` from `self.config.default_model` and sends `model="echo"` to OpenAI!
- **Suggested Fix:** In `plugin.py:625-628`, create `eff_config = prompt_config.model_copy(update={"default_model": spec})` when `model_marker` is set, and pass `config=eff_config` to `PromptRunner`.

---

#### LH-015: `cosine_similarity()` underflows to `0.0` on subnormal/tiny non-zero vectors
- **Severity:** `MEDIUM`
- **Category:** `correctness`
- **Owner:** `@core-dev`
- **Status:** `FIXED (verified)`
- **Evidence:** `src/prompt_test/assertions/semantic.py` (surfaced by `tests/test_properties.py::test_cosine_similarity_bounds_and_symmetry`)
  `cosine_similarity([2.2250738585072014e-308], [2.2250738585072014e-308])` returns `0.0` instead of `1.0` because `x * x` underflows to `0.0`.
- **Suggested Fix:** Scale vectors by their `max(abs(x))` (or use `math.hypot`) before computing norms and dot products.

---

#### LH-016: JUnit XML writes session-wide `total_tokens` onto every individual `<testcase>`
- **Severity:** `MEDIUM`
- **Category:** `correctness`
- **Owner:** `@cli-dev`
- **Status:** `FIXED (verified)`
- **Evidence:** `src/prompt_test/reporting/junit.py:130`
  `_add_property(props, "total_tokens", str(safe_summary.total_tokens))` attaches the entire session's token count to every `<testcase>` element.
- **Suggested Fix:** Remove `total_tokens` from per-testcase `<properties>` (it is already recorded on `<testsuite><properties>`), or compute per-test tokens accurately.

---

## M5/M6 Final Release Audit — Hardening, Examples, Benchmarks & Docs

**Audited scope:** Full repository (`src/`, `tests/`, `examples/`, `benchmarks/`, `docs/`, `mkdocs.yml`, `pyproject.toml`, `action.yml`, `BUGS.md`, `README.md`, `assets/`).

**Final verification results:**
- `uv run ruff check .` — **PASS** (0 errors)
- `uv run ruff format --check src tests examples benchmarks` — **PASS** (47 files formatted)
- `uv run mypy --strict src tests` — **PASS** (0 issues across 43 source files)
- `uv run coverage run -m pytest -x` — **PASS** (182 passed, **92% line+branch coverage**, 8 modules at 100%)
- `uv run pytest -n 4` — **PASS** (182 passed across 4 parallel `pytest-xdist` workers; `BUG-002` `DumpError` fix verified)
- `uv run pytest examples/ -v` — **PASS** (5/5 passed in 0.48s)
- `uv run mkdocs build --strict` — **PASS** (1.56s, 0 errors)
- `uv build` — **PASS** (wheel + sdist with `readme = "README.md"` active, closing packaging part of `LH-008`)
- `src/` scan for `TODO`/`FIXME`/`XXX`/`HACK` or hardcoded secrets — **PASS** (zero matches)
- `benchmarks/results.json` & `BUGS.md` — **PASS** (real measured 14.9× SQLite cache speedup, 18 bugs documented with regression tests)

**Final Gate Decision:** **PASS — 98/100** (0 CRITICAL, 0 HIGH, 0 MEDIUM, 1 LOW doc-only label note in `SECURITY.md:51`).
