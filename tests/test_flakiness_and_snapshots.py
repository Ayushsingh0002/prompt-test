"""Unit and integration tests for flakiness.py, snapshots.py, and runner.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from prompt_test.assertions import contains
from prompt_test.flakiness import (
    TrialRunner,
    arun_trials,
    compute_flakiness_score,
    flakiness_score,
    run_trials,
)
from prompt_test.providers.mock import MockProvider
from prompt_test.runner import BudgetTracker, PromptRunner
from prompt_test.snapshots import SnapshotManager
from prompt_test.types import (
    AssertionResult,
    BudgetExceededError,
    PromptAssertionError,
    PromptRequest,
    PromptResponse,
    SnapshotMismatchError,
    TokenUsage,
    TrialOutcome,
)


class TestFlakinessAndTrials:
    """Verify flakiness scoring math and sync/async TrialRunner execution."""

    def test_flakiness_score_math(self) -> None:
        assert compute_flakiness_score(0.0) == pytest.approx(0.0)
        assert compute_flakiness_score(1.0) == pytest.approx(0.0)
        assert compute_flakiness_score(0.5) == pytest.approx(1.0)
        assert compute_flakiness_score(0.8) == pytest.approx(0.4)
        assert compute_flakiness_score(0.2) == pytest.approx(0.4)
        assert flakiness_score(0.75) == pytest.approx(0.5)

        with pytest.raises(ValueError, match="pass_rate"):
            compute_flakiness_score(-0.1)
        with pytest.raises(ValueError, match="pass_rate"):
            compute_flakiness_score(1.1)

    def test_trial_runner_n5_min_pass4(self) -> None:
        # 4 of 5 pass -> overall PASS, flakiness = 0.4
        res_pass = run_trials(lambda idx: idx != 2, n=5, min_pass=4, test_id="t_pass")
        assert res_pass.passed is True
        assert res_pass.passed_trials == 4
        assert res_pass.total_trials == 5
        assert res_pass.pass_rate == pytest.approx(0.8)
        assert flakiness_score(res_pass) == pytest.approx(0.4)

        # 3 of 5 pass -> overall FAIL, flakiness = 0.8
        res_fail = run_trials(lambda idx: idx < 3, n=5, min_pass=4, test_id="t_fail")
        assert res_fail.passed is False
        assert res_fail.passed_trials == 3
        assert flakiness_score(res_fail) == pytest.approx(0.8)

    def test_trial_runner_return_types_and_exceptions(self) -> None:
        # TrialOutcome return
        r1 = run_trials(lambda: TrialOutcome(trial_index=0, passed=True, cost_usd=0.01), n=1)
        assert r1.total_cost_usd == pytest.approx(0.01)

        # PromptResponse return
        secret = "sk-proj-" + "z" * 28
        r2 = run_trials(
            lambda: PromptResponse(content=f"secret {secret}", model="m", provider="mock"), n=1
        )
        assert secret not in r2.outcomes[0].response_preview

        # AssertionResult and list[AssertionResult] returns
        r3 = run_trials(lambda: AssertionResult(name="a", passed=False, message="nope"), n=1)
        assert r3.passed is False
        r4 = run_trials(
            lambda: [
                AssertionResult(name="a", passed=True),
                AssertionResult(name="b", passed=False, message="bad"),
            ],
            n=1,
        )
        assert r4.passed is False
        assert r4.outcomes[0].error == "bad"

        # None return -> passed
        assert run_trials(lambda: None, n=1).passed is True

        # PromptAssertionError captured with redacted error
        def failing_with_secret() -> None:
            raise PromptAssertionError(
                f"leaked {secret}", result=AssertionResult(name="x", passed=False)
            )

        r5 = run_trials(failing_with_secret, n=1)
        assert r5.passed is False
        assert r5.outcomes[0].error is not None
        assert secret not in r5.outcomes[0].error
        assert len(r5.outcomes[0].assertions) == 1

        # BudgetExceededError must NOT be swallowed
        def blow_budget() -> None:
            raise BudgetExceededError("over", spent_usd=2.0, limit_usd=1.0)

        with pytest.raises(BudgetExceededError):
            run_trials(blow_budget, n=2, min_pass=1)

        # Validation errors
        with pytest.raises(ValueError, match="n must be >= 1"):
            TrialRunner(n=0)
        with pytest.raises(ValueError, match="min_pass"):
            TrialRunner(n=3, min_pass=4)

    async def test_arun_trials(self) -> None:
        async def async_trial(idx: int) -> bool:
            return idx != 1

        res = await arun_trials(async_trial, n=4, min_pass=3, test_id="async_t")
        assert res.passed is True
        assert res.passed_trials == 3

        async def async_budget_err() -> None:
            raise BudgetExceededError("over", spent_usd=1.0, limit_usd=0.5)

        with pytest.raises(BudgetExceededError):
            await arun_trials(async_budget_err, n=2)


class TestSnapshotManager:
    """Verify semantic snapshot create, match, mismatch, update, and secret redaction."""

    def test_create_match_mismatch_and_update(self, tmp_path: Path) -> None:
        mgr = SnapshotManager(tmp_path / "snaps", threshold=0.8)
        bound = mgr.for_test("tests/test_demo.py::test_greeting")

        # First run creates snapshot
        d1 = bound.assert_match("Hello, welcome to Acme support!")
        assert d1.is_new is True
        assert d1.matched is True

        # Exact match
        d2 = bound.assert_match("Hello, welcome to Acme support!")
        assert d2.is_new is False
        assert d2.matched is True
        assert d2.semantic_score == 1.0

        # Mismatch raises SnapshotMismatchError with unified diff
        with pytest.raises(SnapshotMismatchError) as exc_info:
            bound.assert_match("Completely unrelated quantum mechanics treatise.")
        assert exc_info.value.diff is not None
        assert exc_info.value.diff.matched is False
        assert "--- snapshot:" in exc_info.value.diff.unified_diff

        # Update overwrites snapshot
        d3 = bound.assert_match("Updated greeting message.", update=True)
        assert d3.matched is True
        loaded = mgr.load("tests/test_demo.py::test_greeting")
        assert loaded is not None
        assert loaded.content == "Updated greeting message."

    def test_strict_missing_and_validation(self, tmp_path: Path) -> None:
        strict_mgr = SnapshotManager(tmp_path / "snaps", strict_missing=True)
        with pytest.raises(SnapshotMismatchError, match="No golden snapshot exists"):
            strict_mgr.assert_match("hello", test_id="missing_test")

        with pytest.raises(ValueError, match="test_id must be provided"):
            strict_mgr.assert_match("hello")

        with pytest.raises(ValueError, match="threshold"):
            SnapshotManager(tmp_path, threshold=2.0)

        with pytest.raises(ValueError, match="threshold"):
            strict_mgr.compare("t", "hello", threshold=-0.5)

    def test_secret_redaction_and_path_traversal_safety(self, tmp_path: Path) -> None:
        secret = "sk-proj-" + "Q" * 30
        mgr = SnapshotManager(tmp_path / "snaps")
        traversal_id = "../../etc/passwd::" + secret

        path = mgr.path_for(traversal_id)
        assert path.parent == (tmp_path / "snaps").resolve()

        resp = PromptResponse(
            content=f"Output containing {secret}",
            model="mock",
            provider="mock",
            raw_metadata={"authorization": f"Bearer {secret}"},
        )
        record = mgr.save(traversal_id, resp, metadata={"api_key": "raw-secret-12345"})
        assert secret not in record.content
        assert secret not in record.test_id

        raw_file = path.read_text(encoding="utf-8")
        assert secret not in raw_file
        assert "raw-secret-12345" not in raw_file
        assert "[REDACTED:" in raw_file


class TestPromptRunnerAndBudget:
    """Verify PromptRunner sync/async execution, fluent assertions, and BudgetTracker."""

    async def test_fluent_assertions_and_async_run(self, tmp_path: Path) -> None:
        judge_reply = json.dumps({"passed": True, "score": 0.95, "reasoning": "Looks great."})
        provider = MockProvider(
            responses={
                "classify": '{"category": "billing", "confidence": 0.9}',
            },
            default_response="fallback",
        )
        judge = MockProvider(default_response=judge_reply)
        snaps = SnapshotManager(tmp_path / "snaps", default_test_id="runner_test")

        runner = PromptRunner(
            provider=provider,
            snapshots=snaps,
            judge_provider=judge,
            test_id="runner_test",
        )

        res = runner.run("classify")
        assert res.content == '{"category": "billing", "confidence": 0.9}'
        assert res.provider == "mock"
        assert res.model == "echo"
        assert res.cached is False
        assert res.usage.total_tokens > 0
        assert res.latency_ms >= 0.0
        assert res.cost_usd == 0.0

        schema = {
            "type": "object",
            "required": ["category", "confidence"],
            "properties": {
                "category": {"type": "string"},
                "confidence": {"type": "number"},
            },
        }
        (
            res.assert_contains("billing")
            .assert_not_contains("error")
            .assert_regex(r'"confidence":\s*0\.9')
            .assert_json_schema(schema)
            .assert_semantic_similar('{"category": "billing", "confidence": 0.9}', threshold=0.9)
            .assert_llm_judge("Valid billing classification.")
            .assert_not_toxic()
            .assert_max_tokens(100)
            .assert_max_latency_ms(5000.0)
            .assert_max_cost(1.0)
            .assert_custom(lambda r: "billing" in r.content)
            .assert_all([contains("billing")])
        )
        diff = res.assert_snapshot()
        assert diff.matched is True

        # Async execution + PromptRequest input + runner.assert_all
        ares = await runner.arun(PromptRequest(prompt="classify"))
        runner.assert_all(ares, [contains("billing")])
        assert runner.calls == 2

    async def test_runner_with_cache_hits_and_failing_assertion(self, tmp_path: Path) -> None:
        from prompt_test.cache import ResponseCache

        provider = MockProvider(default_model="echo")
        with ResponseCache(tmp_path / "runner_cache") as cache:
            runner = PromptRunner(provider=provider, cache=cache)
            r1 = runner.run("cached prompt")
            assert r1.cached is False
            r2 = runner.run("cached prompt")
            assert r2.cached is True
            r3 = await runner.arun("cached prompt")
            assert r3.cached is True
            assert len(provider.calls) == 1

            # use_cache=False bypasses cache
            r4 = runner.run("cached prompt", use_cache=False)
            assert r4.cached is False
            assert len(provider.calls) == 2

            # Failing fluent assertion raises PromptAssertionError and evaluates only once (LH-013)
            eval_count = 0

            def counting_fail(resp: PromptResponse) -> bool:
                nonlocal eval_count
                eval_count += 1
                return False

            with pytest.raises(PromptAssertionError):
                r4.assert_custom(counting_fail)
            assert eval_count == 1

    def test_budget_tracker_session_and_test_limits(self) -> None:
        tracker = BudgetTracker(max_session_usd=0.10, max_test_usd=0.05)
        assert tracker.remaining_usd == pytest.approx(0.10)

        expensive = PromptResponse(
            content="hi",
            model="gpt-4o",
            provider="openai",
            usage=TokenUsage(prompt_tokens=100, completion_tokens=50),
            cost_usd=0.06,
        )
        tracker.record(expensive)
        assert tracker.remaining_usd == pytest.approx(0.04)

        # Cached response does not add to spent_usd
        tracker.record(expensive.model_copy(update={"cached": True}))
        assert tracker.spent_usd == pytest.approx(0.06)

        with pytest.raises(BudgetExceededError, match="Test budget exhausted"):
            tracker.check_budget(test_spent_usd=0.06)

        tracker.record(expensive)
        with pytest.raises(BudgetExceededError, match="Session budget exhausted"):
            tracker.check_budget()
