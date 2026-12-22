"""End-to-end pytester tests for the prompt_test pytest11 plugin."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from prompt_test.types import RunSummary


class TestPytestPluginEndToEnd:
    """Exercise fixtures, markers, CLI flags, trials, snapshots, and JSON reporting via pytester."""

    def test_basic_runner_and_json_report(self, pytester: pytest.Pytester) -> None:
        report_file = pytester.path / "run_summary.json"
        cache_dir = pytester.path / "cache"

        pytester.makepyfile(
            """
            import pytest

            def test_echo_prompt(prompt_runner, prompt_config, prompt_budget):
                assert prompt_config.default_model == "mock:echo"
                res = prompt_runner.run("hello billing world")
                res.assert_contains("billing").assert_not_toxic()
                assert prompt_budget.total_tokens > 0

            @pytest.mark.prompt_model("mock:echo")
            @pytest.mark.prompt_no_cache
            def test_model_and_no_cache_markers(prompt_runner):
                res = prompt_runner.run("uncached prompt")
                assert res.content == "uncached prompt"
                assert res.cached is False
            """
        )

        result = pytester.runpytest(
            "--prompt-model",
            "mock:echo",
            "--prompt-cache-dir",
            str(cache_dir),
            "--prompt-report-json",
            str(report_file),
        )
        result.assert_outcomes(passed=2)
        result.stdout.fnmatch_lines(["*prompt-test summary*", "*Tests: 2 passed, 0 failed*"])

        assert report_file.is_file()
        summary = RunSummary.model_validate_json(report_file.read_text(encoding="utf-8"))
        assert summary.passed == 2
        assert summary.failed == 0
        assert summary.total_tests == 2
        assert len(summary.trials) == 2

    def test_prompt_trials_marker_pass_and_fail(self, pytester: pytest.Pytester) -> None:
        report_file = pytester.path / "trials.json"
        pytester.makepyfile(
            """
            import pytest

            _pass_counter = 0
            _fail_counter = 0

            @pytest.mark.prompt_trials(n=5, min_pass=4)
            def test_flaky_but_acceptable(prompt_runner):
                global _pass_counter
                _pass_counter += 1
                res = prompt_runner.run(f"trial {_pass_counter}")
                assert _pass_counter != 2, "transient failure on trial 2"
                res.assert_contains("trial")

            @pytest.mark.prompt_trials(n=5, min_pass=4)
            def test_too_flaky(prompt_runner):
                global _fail_counter
                _fail_counter += 1
                prompt_runner.run(f"bad {_fail_counter}")
                assert _fail_counter <= 2, "too many failures"
            """
        )

        result = pytester.runpytest(
            "--prompt-no-cache",
            "--prompt-report-json",
            str(report_file),
        )
        result.assert_outcomes(passed=1, failed=1)
        result.stdout.fnmatch_lines(["*Flakiness (multi-trial tests):*", "*4/5*", "*2/5*"])

        data = json.loads(report_file.read_text(encoding="utf-8"))
        summary = RunSummary.model_validate(data)
        assert len(summary.trials) == 2
        by_id = {t.test_id.split("::")[-1]: t for t in summary.trials}
        assert by_id["test_flaky_but_acceptable"].passed is True
        assert by_id["test_flaky_but_acceptable"].passed_trials == 4
        assert by_id["test_too_flaky"].passed is False
        assert by_id["test_too_flaky"].passed_trials == 2

    def test_snapshots_create_mismatch_and_update_flag(self, pytester: pytest.Pytester) -> None:
        snap_dir = pytester.path / ".prompt_test_snapshots"
        test_file: Path = pytester.makepyfile(
            """
            def test_snap(prompt_runner, prompt_snapshot):
                res = prompt_runner.run("Golden response text for support.")
                prompt_snapshot.assert_match(res.response)
            """
        )

        # 1. First run creates the golden snapshot
        res1 = pytester.runpytest("--prompt-no-cache")
        res1.assert_outcomes(passed=1)
        assert snap_dir.is_dir()

        # 2. Change output -> fails with SnapshotMismatchError
        test_file.write_text(
            """
def test_snap(prompt_runner, prompt_snapshot):
    res = prompt_runner.run("Completely different astrophysics paragraph.")
    prompt_snapshot.assert_match(res.response)
""",
            encoding="utf-8",
        )
        res2 = pytester.runpytest("--prompt-no-cache")
        res2.assert_outcomes(failed=1)

        # 3. Re-run with --update-snapshots -> passes and updates
        res3 = pytester.runpytest("--prompt-no-cache", "--update-snapshots")
        res3.assert_outcomes(passed=1)

        # 4. Subsequent run without --update-snapshots passes
        res4 = pytester.runpytest("--prompt-no-cache")
        res4.assert_outcomes(passed=1)

    def test_budget_marker_and_cli_options(self, pytester: pytest.Pytester) -> None:
        pytester.makepyfile(
            """
            import pytest

            @pytest.mark.prompt_budget(max_usd=0.0)
            def test_zero_budget_blocks(prompt_runner):
                prompt_runner.run("should fail budget check")
            """
        )
        res = pytester.runpytest(
            "--prompt-provider",
            "mock",
            "--prompt-model",
            "echo",
            "--prompt-no-cache",
            "--prompt-trials",
            "1",
            "--prompt-max-cost",
            "0.0",
        )
        res.assert_outcomes(failed=1)
        res.stdout.fnmatch_lines(["*BudgetExceededError*"])

    def test_prompt_matrix_marker_multi_model_comparison(self, pytester: pytest.Pytester) -> None:
        report_file = pytester.path / "matrix_summary.json"
        pytester.makepyfile(
            """
            import pytest

            @pytest.mark.prompt_matrix(["mock:model-a", "mock:model-b"])
            def test_matrix_compare(prompt_runner):
                res = prompt_runner.run("hello matrix")
                res.assert_contains("Mock response")
            """
        )
        res = pytester.runpytest(
            "--prompt-no-cache",
            "--prompt-report-json",
            str(report_file),
        )
        res.assert_outcomes(passed=2)
        res.stdout.fnmatch_lines(["*prompt-test summary*", "*Tests: 2 passed, 0 failed*"])

        assert report_file.is_file()
        summary = RunSummary.model_validate_json(report_file.read_text(encoding="utf-8"))
        assert summary.passed == 2
        assert summary.failed == 0
        assert summary.total_tests == 2
        assert len(summary.trials) == 2
