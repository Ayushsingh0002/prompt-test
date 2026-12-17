# `prompt-test` Bug & Hardening Log (M1–M6)

This document records every correctness, security, performance, and reliability bug discovered during development and adversarial QA across Milestones 1–6, along with root causes, fixes, and regression test references.

---

## Summary

- **Total bugs logged:** 18 (3 CRITICAL, 7 HIGH, 6 MEDIUM, 2 LOW)
- **Resolved & verified:** 17 (plus 1 low-severity docs consistency item `LH-008` addressed in M5)
- **Open CRITICAL / HIGH bugs:** 0

---

## Detailed Bug Log

### BUG-001 (`cache.py` — discovered during M2/M3 testing, board #14)
- **Severity:** `CRITICAL`
- **Component:** `src/prompt_test/cache.py`
- **Symptom:** Every `ResponseCache.get()` emitted `RuntimeWarning: Evicted unreadable cache entry` and returned `None` (0% cache hit rate).
- **Root Cause:** `_SENSITIVE_FIELD_RE` matched `"token"` inside `prompt_tokens`, `completion_tokens`, and `total_tokens`, so `_strip_sensitive_fields()` replaced integer token counts in `PromptResponse.usage` with `"[REDACTED:sensitive_field]"`, breaking Pydantic deserialization on read.
- **Fix:** Excluded safe token-count fields (`prompt_tokens`, `completion_tokens`, `total_tokens`, `max_tokens`, `token_count`) from sensitive-field redaction and improved concurrent SQLite WAL initialization locking.
- **Regression Tests:** `tests/test_cache_and_config.py::TestResponseCache`

### BUG-002 (`plugin.py` — discovered during M6 `pytest-xdist` stress testing, board #42)
- **Severity:** `CRITICAL`
- **Component:** `src/prompt_test/plugin.py`
- **Symptom:** Running `uv run pytest -n 4` crashed every worker with `execnet.gateway_base.DumpError: can't serialize <class '_pytest.config.Config'>`.
- **Root Cause:** `pytest_runtest_makereport` attached `report._prompt_test_config = item.config` onto `pytest.TestReport`, which `pytest-xdist` serializes over `execnet` from worker processes to the controller.
- **Fix:** Removed `pytest_runtest_logreport` and the `report._prompt_test_config` attribute mutation; pass/fail/skip counts are now recorded directly in `pytest_runtest_makereport` via `item.config`.
- **Regression Tests:** Verified by `uv run pytest -n 4` (182 passed across 4 parallel workers) and `tests/test_plugin.py`

### LH-001 (`security.py` — M1 audit)
- **Severity:** `CRITICAL`
- **Component:** `src/prompt_test/security.py`
- **Symptom:** `redact_data()` did not redact values stored under secret-named dict keys (`x-api-key`, `x-goog-api-key`, `authorization`, `api_key`, `OPENAI_API_KEY`, `password`), leaking raw credentials in `PromptResponse.raw_metadata`.
- **Root Cause:** `redact_data()` only applied regex rules to values independently without checking mapping key names.
- **Fix:** Added `_SENSITIVE_KEY_RE` inspection in `redact_data()` (excluding safe `*_tokens` keys) to redact sensitive-key values to `"[REDACTED:sensitive_field]"`.
- **Regression Tests:** `tests/test_types.py::TestPromptResponse::test_redacted_scrubs_content_and_raw_metadata`, `tests/test_security.py::TestSecretRedaction::test_redact_data_circular_ref_and_jwt_and_trailing_hyphen`

### LH-002 (`security.py` — M1 audit)
- **Severity:** `HIGH`
- **Component:** `src/prompt_test/security.py`
- **Symptom:** `generic_secret` missed JSON-quoted keys (`{"api_key": "..."}`), env-prefixed keys (`OPENAI_API_KEY=...`, `DB_PASSWORD=...`), standalone `secret=`/`token=`, and passwords containing special characters (`P@ssw0rd!#123`).
- **Root Cause:** Overly strict `\b` boundary and restricted value character class.
- **Fix:** Updated `generic_secret` pattern to support optional identifier prefixes, JSON quotes, standalone `secret`/`token`, and special-character values while remaining idempotent.
- **Regression Tests:** `tests/test_security.py::TestSecretRedaction`, `tests/test_properties.py::test_redaction_idempotency_and_secret_removal`

### LH-003 (`security.py` — M1 audit)
- **Severity:** `HIGH`
- **Component:** `src/prompt_test/security.py`
- **Symptom:** Trailing `\b` on `google_api_key` caused 100% bypass when an `AIza...` key ended with `-`, and leaked trailing `-` on OpenAI/Anthropic keys.
- **Root Cause:** `-` is a non-word character, so `\b` fails between `-` and whitespace/end-of-string.
- **Fix:** Replaced trailing `\b` with `(?![A-Za-z0-9_-])` and added a `jwt_token` redaction rule.
- **Regression Tests:** `tests/test_security.py::TestSecretRedaction::test_redact_data_circular_ref_and_jwt_and_trailing_hyphen`

### LH-004 (`types.py` — M1 audit)
- **Severity:** `MEDIUM`
- **Component:** `src/prompt_test/types.py`
- **Symptom:** `PromptRequest.cache_key()` did not normalize `-0.0` temperature or split `"provider:model"` when `provider` was omitted.
- **Root Cause:** Raw float and unsplit model string were hashed directly.
- **Fix:** Normalized `-0.0` → `0.0`, split `"provider:model"` when `provider` is unset, and passed `default=str` to `json.dumps`.
- **Regression Tests:** `tests/test_types.py::TestPromptRequest`, `tests/test_properties.py::test_cache_key_determinism_and_invariants`

### LH-005 (`types.py` — M1 audit)
- **Severity:** `MEDIUM`
- **Component:** `src/prompt_test/types.py`
- **Symptom:** `TrialResult` allowed inconsistent counts (`passed_trials > total_trials`, `min_pass > total_trials`, or mismatched `passed` flag).
- **Root Cause:** Missing cross-field Pydantic model validator.
- **Fix:** Added `TrialResult` model validator enforcing `passed_trials <= total_trials`, `min_pass <= total_trials`, and `passed == (passed_trials >= min_pass)`, plus `.flakiness_score` property.
- **Regression Tests:** `tests/test_types.py::TestOtherModels`, `tests/test_flakiness_and_snapshots.py::TestFlakinessAndTrials`

### LH-006 (`security.py` — M1 audit)
- **Severity:** `MEDIUM`
- **Component:** `src/prompt_test/security.py`
- **Symptom:** Self-referential dicts/lists passed to `redact_data()` raised `RecursionError`.
- **Root Cause:** No cycle tracking during recursive traversal.
- **Fix:** Tracked active container `id()`s during recursion and emitted `"[REDACTED:circular_ref]"` on cycles.
- **Regression Tests:** `tests/test_security.py::TestSecretRedaction::test_redact_data_circular_ref_and_jwt_and_trailing_hyphen`

### LH-007 (`pyproject.toml` / `plugin.py` — M1 audit)
- **Severity:** `MEDIUM`
- **Component:** `src/prompt_test/plugin.py`
- **Symptom:** `pytest` failed to start in M1 because `pytest11` entry point referenced `prompt_test.plugin` before M3 landed.
- **Root Cause:** Entry point registered in M1 ahead of M3 plugin implementation.
- **Fix:** Implemented `src/prompt_test/plugin.py` in M3; verified end-to-end with `pytester`.
- **Regression Tests:** `tests/test_plugin.py::TestPytestPluginEndToEnd`

### LH-008 (`DESIGN.md` / docs — M1 audit)
- **Severity:** `LOW`
- **Component:** `DESIGN.md`, `docs/`
- **Symptom:** Minor naming inconsistency (`prompt-test.toml` vs `prompt_test.toml`).
- **Root Cause:** Mixed hyphen/underscore spelling across early design notes.
- **Fix:** Standardized on `prompt_test.toml` in `DESIGN.md`, `docs/`, and CLI scaffolding (`config.py` accepts both for compatibility).
- **Regression Tests:** `tests/test_cache_and_config.py::TestConfigLoader`

### LH-009 (`security.py` — M2/M3/M4 audit)
- **Severity:** `CRITICAL`
- **Component:** `src/prompt_test/security.py`
- **Symptom:** Quadratic O(N²) ReDoS backtracking in `generic_secret` (4KB took 3.2s; 100KB hung).
- **Root Cause:** Unanchored `[A-Za-z0-9_.-]*?` prefix before secret keyword alternation.
- **Fix:** Anchored and bounded both `generic_secret` (`(?<![A-Za-z0-9_.-])[A-Za-z0-9_.-]{0,40}?`) and `url_credentials` prefixes; 100KB payloads now complete in <100ms.
- **Regression Tests:** `tests/test_hardening_m6.py::TestLoopholeRegressions::test_lh009_no_redos_on_100kb_inputs`

### LH-010 (`security.py` — M2/M3/M4 audit)
- **Severity:** `HIGH`
- **Component:** `src/prompt_test/security.py`
- **Symptom:** Secrets immediately preceded by `-` or `_` (e.g. `run-sk-proj-...`, `prefix_AIza...`) bypassed prefix-based redaction rules and leaked into HTML reports / SQLite cache.
- **Root Cause:** Leading negative lookbehind `(?<![A-Za-z0-9_-])` rejected `-` and `_` delimiters.
- **Fix:** Changed leading lookbehind on prefix-based secret rules to `(?<![A-Za-z0-9])` while keeping trailing `(?![A-Za-z0-9_-])`.
- **Regression Tests:** `tests/test_hardening_m6.py::TestLoopholeRegressions::test_lh010_leading_hyphen_and_underscore_secrets_redacted`

### LH-011 (`plugin.py`, `flakiness.py` — M2/M3/M4 audit)
- **Severity:** `HIGH`
- **Component:** `src/prompt_test/plugin.py`, `src/prompt_test/flakiness.py`
- **Symptom:** Secrets spanning character index 200 were truncated before redaction, leaking partial secrets into `TrialOutcome.response_preview`.
- **Root Cause:** Called `redact_text(content[:200])` instead of `redact_text(content)[:200]`.
- **Fix:** Changed all 4 preview sites in `plugin.py` and `flakiness.py` to redact first, then slice.
- **Regression Tests:** `tests/test_hardening_m6.py::TestLoopholeRegressions::test_lh011_redact_before_truncate_spanning_index_200`

### LH-012 (`diff.py` — M2/M3/M4 audit)
- **Severity:** `HIGH`
- **Component:** `src/prompt_test/diff.py`
- **Symptom:** Secrets embedded in parameterized pytest node IDs (`test_id`) leaked into `DiffReport` and `render_diff_json()`.
- **Root Cause:** `_diff_single_test()` stored raw `test_id` without `redact_text()`, and `render_diff_json()` did not pass through `redact_data()`.
- **Fix:** Redacted `test_id` in `_diff_single_test()` and passed `report` through `redact_data()` in `render_diff_json()`.
- **Regression Tests:** `tests/test_hardening_m6.py::TestLoopholeRegressions::test_lh012_diff_and_json_redact_secrets_in_test_id`

### LH-013 (`runner.py` — M2/M3/M4 audit)
- **Severity:** `HIGH`
- **Component:** `src/prompt_test/runner.py`
- **Symptom:** Failing fluent assertions on `PromptTestResult` evaluated the assertion twice, doubling `llm_judge` and embedding calls on failure.
- **Root Cause:** `_run_assertion()` called `assertion.evaluate()` and then `assertion.assert_pass()` on failure.
- **Fix:** Raised `PromptAssertionError(redact_text(msg), result=result)` directly from the already-computed `AssertionResult`.
- **Regression Tests:** `tests/test_flakiness_and_snapshots.py::TestPromptRunnerAndBudget::test_runner_with_cache_hits_and_failing_assertion`

### LH-014 (`plugin.py` — M2/M3/M4 audit)
- **Severity:** `HIGH`
- **Component:** `src/prompt_test/plugin.py`
- **Symptom:** `@pytest.mark.prompt_model("provider:model")` overrode the provider instance but left `config.default_model` unchanged, causing `PromptRunner.run()` to send the old default model name.
- **Root Cause:** `prompt_runner` fixture passed unmodified `prompt_config` into `PromptRunner`.
- **Fix:** Passed `prompt_config.model_copy(update={"default_model": spec})` when `@pytest.mark.prompt_model` is active.
- **Regression Tests:** `tests/test_hardening_m6.py::TestLoopholeRegressions::test_lh014_prompt_model_marker_propagates_default_model`

### LH-015 (`assertions/semantic.py` — M2/M3/M4 audit & Hypothesis)
- **Severity:** `MEDIUM`
- **Component:** `src/prompt_test/assertions/semantic.py`
- **Symptom:** `cosine_similarity([5e-324], [5e-324])` returned `0.0` instead of `1.0` due to float squaring underflow.
- **Root Cause:** Direct `fa * fa` underflowed to `0.0` for subnormal floats (and could overflow for huge floats like `1e200`).
- **Fix:** Scaled both vectors by `max(abs(x))` prior to computing dot product and norms.
- **Regression Tests:** `tests/test_properties.py::test_cosine_similarity_bounds_and_symmetry`

### LH-016 (`reporting/junit.py` — M2/M3/M4 audit)
- **Severity:** `MEDIUM`
- **Component:** `src/prompt_test/reporting/junit.py`
- **Symptom:** Session-wide `total_tokens` was duplicated onto every individual `<testcase><properties>` element.
- **Root Cause:** Copied `safe_summary.total_tokens` inside the per-trial loop.
- **Fix:** Removed `total_tokens` from per-`<testcase>` properties (retained on `<testsuite><properties>`).
- **Regression Tests:** `tests/test_cli_and_reporting.py::TestReportingSecurityAndFormats::test_junit_xml_valid_properties_redaction_and_control_chars`
