"""Unit and integration tests for CLI, diff engine, and HTML/JUnit/Console reporters."""

from __future__ import annotations

import json
import subprocess
import xml.etree.ElementTree as ET
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from rich.console import Console
from typer.testing import CliRunner

from prompt_test import __version__
from prompt_test.cache import ResponseCache
from prompt_test.cli import app
from prompt_test.diff import (
    STICKY_COMMENT_MARKER,
    compute_diff,
    load_baseline_from_git,
    load_run_summary,
    render_diff_json,
    render_diff_markdown,
)
from prompt_test.reporting import (
    render_diff_summary,
    render_html_report,
    render_junit_xml,
    render_run_summary,
    write_html_report,
    write_junit_xml,
)
from prompt_test.types import (
    AssertionResult,
    PromptResponse,
    ProviderStats,
    RunSummary,
    TrialOutcome,
    TrialResult,
)

cli_runner = CliRunner()


def _make_trial(
    test_id: str,
    *,
    passed_trials: int = 1,
    total_trials: int = 1,
    min_pass: int = 1,
    avg_latency_ms: float = 25.0,
    total_cost_usd: float = 0.001,
    error: str | None = None,
    preview: str = "ok response",
    assertions: list[AssertionResult] | None = None,
) -> TrialResult:
    passed = passed_trials >= min_pass
    outcomes = [
        TrialOutcome(
            trial_index=i,
            passed=i < passed_trials,
            assertions=assertions or [],
            error=None if i < passed_trials else (error or "assertion failed"),
            cost_usd=total_cost_usd / total_trials,
            latency_ms=avg_latency_ms,
            cached=False,
            response_preview=preview,
        )
        for i in range(total_trials)
    ]
    return TrialResult(
        test_id=test_id,
        total_trials=total_trials,
        passed_trials=passed_trials,
        min_pass=min_pass,
        passed=passed,
        pass_rate=passed_trials / total_trials,
        outcomes=outcomes,
        total_cost_usd=total_cost_usd,
        avg_latency_ms=avg_latency_ms,
    )


def _make_summary(
    run_id: str,
    trials: list[TrialResult],
    *,
    total_cost_usd: float = 0.005,
    total_tokens: int = 250,
    cache_hits: int = 2,
    cache_misses: int = 3,
) -> RunSummary:
    started = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    passed = sum(1 for t in trials if t.passed)
    failed = sum(1 for t in trials if not t.passed)
    return RunSummary(
        run_id=run_id,
        started_at=started,
        finished_at=started + timedelta(seconds=1.5),
        total_tests=len(trials),
        passed=passed,
        failed=failed,
        skipped=0,
        total_cost_usd=total_cost_usd,
        total_tokens=total_tokens,
        cache_hits=cache_hits,
        cache_misses=cache_misses,
        trials=trials,
        provider_breakdown={
            "mock": ProviderStats(
                calls=len(trials),
                cache_hits=cache_hits,
                prompt_tokens=150,
                completion_tokens=100,
                total_cost_usd=total_cost_usd,
                avg_latency_ms=25.0,
            )
        },
    )


class TestReportingSecurityAndFormats:
    """Verify HTML, JUnit XML, and Console reporters including XSS & secret redaction."""

    def test_html_report_xss_escaping_and_secret_redaction(self, tmp_path: Path) -> None:
        secret_key = "sk-proj-" + "X" * 30
        github_tok = "ghp_" + "Y" * 36
        xss_payload = '<script>alert("xss")</script><img src=x onerror=alert(1)>'

        trials = [
            _make_trial(
                f"tests/test_sec.py::test_pass_{xss_payload}",
                passed_trials=5,
                total_trials=5,
                min_pass=4,
                preview=f"Response with {secret_key} and {xss_payload}",
                assertions=[
                    AssertionResult(
                        name="contains",
                        passed=True,
                        score=1.0,
                        threshold=1.0,
                        message=f"Matched {xss_payload}",
                    )
                ],
            ),
            _make_trial(
                "tests/test_sec.py::test_flaky_pass",
                passed_trials=4,
                total_trials=5,
                min_pass=4,
                error=f"Err {github_tok}",
            ),
            _make_trial(
                "tests/test_sec.py::test_flaky_fail",
                passed_trials=2,
                total_trials=5,
                min_pass=4,
                error=f"Fail {xss_payload} {secret_key}",
            ),
            _make_trial(
                "tests/test_sec.py::test_hard_fail",
                passed_trials=0,
                total_trials=1,
                min_pass=1,
                error="hard failure",
                assertions=[AssertionResult(name="judge", passed=False, score=0.2)],
            ),
        ]
        summary = _make_summary(f"run:{secret_key}", trials)
        out_path = write_html_report(
            summary,
            tmp_path / "report.html",
            title=f"Report {xss_payload} {secret_key}",
        )
        html_doc = out_path.read_text(encoding="utf-8")

        # Standalone: zero external CDNs or unescaped XSS script tags
        assert "<!DOCTYPE html>" in html_doc
        assert "<script>alert" not in html_doc
        assert "<img " not in html_doc
        assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in html_doc
        assert "&lt;img src=x onerror=alert(1)&gt;" in html_doc
        assert "http://" not in html_doc
        assert "https://" not in html_doc

        # Zero raw secrets
        assert secret_key not in html_doc
        assert github_tok not in html_doc
        assert "[REDACTED:openai_key]" in html_doc
        assert "[REDACTED:github_token]" in html_doc

        # Status badges present
        assert "FLAKY PASS" in html_doc
        assert "FLAKY FAIL" in html_doc
        assert "Provider Breakdown" in html_doc

        # Interactive filter bar and data attributes present
        assert 'class="filter-bar"' in html_doc
        assert 'id="filter-search"' in html_doc
        assert 'id="filter-status"' in html_doc
        assert 'id="filter-flakiness"' in html_doc
        assert 'id="test-results-body"' in html_doc
        assert "data-test-name=" in html_doc
        assert "data-status=" in html_doc
        assert "data-flakiness=" in html_doc
        assert "applyFilters" in html_doc

        # Empty summary renders gracefully
        empty_html = render_html_report(_make_summary("empty", []))
        assert "No test trials recorded." in empty_html

    def test_junit_xml_valid_properties_redaction_and_control_chars(self, tmp_path: Path) -> None:
        secret = "sk-proj-" + "Z" * 30
        trials = [
            _make_trial("tests/test_a.py::test_ok", passed_trials=1, total_trials=1),
            _make_trial(
                "tests/test_a.py::TestCls::test_fail",
                passed_trials=0,
                total_trials=2,
                min_pass=1,
                error=f"Boom \x00\x07 with {secret}",
                assertions=[
                    AssertionResult(
                        name="json_schema", passed=False, message=f"Bad JSON \x1b {secret}"
                    )
                ],
            ),
            _make_trial("plain_test_name", passed_trials=1, total_trials=1),
        ]
        summary = _make_summary("run-junit", trials)
        out_path = write_junit_xml(summary, tmp_path / "junit.xml")
        xml_text = out_path.read_text(encoding="utf-8")

        assert secret not in xml_text
        assert "\x00" not in xml_text
        assert "[REDACTED:openai_key]" in xml_text

        root = ET.fromstring(xml_text)
        assert root.tag == "testsuites"
        suite = root.find("testsuite")
        assert suite is not None
        assert suite.attrib["tests"] == "3"
        assert suite.attrib["failures"] == "1"

        suite_prop_names = {p.attrib["name"] for p in suite.findall("./properties/property")}
        assert {"run_id", "total_cost_usd", "total_tokens", "cache_hit_rate"} <= suite_prop_names

        testcases = suite.findall("testcase")
        assert len(testcases) == 3
        failed_tc = next(tc for tc in testcases if tc.attrib["name"] == "test_fail")
        assert failed_tc.find("failure") is not None
        prop_names = {p.attrib["name"] for p in failed_tc.findall("./properties/property")}
        assert {"flakiness_score", "avg_latency_ms", "total_cost_usd"} <= prop_names

        # Also verify render_junit_xml directly
        assert render_junit_xml(summary).startswith("<?xml")

    def test_console_rendering_with_budgets_and_diffs(self) -> None:
        base = _make_summary(
            "base",
            [
                _make_trial("t_regress", passed_trials=1, total_trials=1, avg_latency_ms=10.0),
                _make_trial("t_fix", passed_trials=0, total_trials=1, avg_latency_ms=20.0),
                _make_trial("t_pass", passed_trials=1, total_trials=1, avg_latency_ms=15.0),
                _make_trial("t_fail", passed_trials=0, total_trials=1, avg_latency_ms=15.0),
                _make_trial("t_removed", passed_trials=1, total_trials=1, avg_latency_ms=15.0),
            ],
            total_cost_usd=0.05,
        )
        curr = _make_summary(
            "curr",
            [
                _make_trial("t_regress", passed_trials=0, total_trials=1, avg_latency_ms=50.0),
                _make_trial("t_fix", passed_trials=1, total_trials=1, avg_latency_ms=10.0),
                _make_trial("t_pass", passed_trials=4, total_trials=5, min_pass=4),
                _make_trial("t_fail", passed_trials=0, total_trials=1),
                _make_trial("t_added", passed_trials=1, total_trials=1),
            ],
            total_cost_usd=0.12,
        )

        console = Console(record=True, width=120)
        render_run_summary(curr, console=console, budget_limit_usd=0.10, latency_budget_ms=20.0)
        render_run_summary(curr, console=console, budget_limit_usd=0.13, latency_budget_ms=100.0)
        out = console.export_text()
        assert "EXCEEDED" in out
        assert "WARN" in out
        assert "Provider Breakdown" in out

        diff_report = compute_diff(base, curr, baseline_ref="main")
        assert diff_report.has_regressions is True
        assert len(diff_report.regressions) == 1
        assert len(diff_report.fixes) == 1

        render_diff_summary(diff_report, console=console)
        diff_out = console.export_text()
        assert "REGRESSION" in diff_out
        assert "FIXED" in diff_out
        assert "ADDED" in diff_out
        assert "REMOVED" in diff_out

        md = render_diff_markdown(diff_report)
        assert STICKY_COMMENT_MARKER in md
        assert "Regressions Detected" in md
        assert "t_regress" in md

        parsed_json = json.loads(render_diff_json(diff_report))
        assert parsed_json["baseline_ref"] == "main"


class TestDiffGitBaseline:
    """Verify load_baseline_from_git with a real temporary git repository."""

    def test_load_baseline_from_committed_git_file_and_errors(self, tmp_path: Path) -> None:
        repo = tmp_path / "repo"
        repo.mkdir()
        subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
        subprocess.run(
            ["git", "config", "user.email", "test@example.com"],
            cwd=repo,
            check=True,
            capture_output=True,
        )
        subprocess.run(
            ["git", "config", "user.name", "Test User"],
            cwd=repo,
            check=True,
            capture_output=True,
        )

        summary = _make_summary("git-base-1", [_make_trial("t1")])
        (repo / ".prompt_test_baseline.json").write_text(
            summary.model_dump_json(indent=2), encoding="utf-8"
        )
        subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", "add baseline"], cwd=repo, check=True, capture_output=True
        )

        loaded = load_baseline_from_git("HEAD", repo_dir=repo, allow_worktree_run=False)
        assert loaded.run_id == "git-base-1"

        with pytest.raises(Exception, match="Invalid git reference"):
            load_baseline_from_git("--bad-flag", repo_dir=repo)

        with pytest.raises(Exception, match="not found"):
            load_baseline_from_git("nonexistent-branch-xyz", repo_dir=repo)

        with pytest.raises(Exception, match="not found"):
            load_run_summary(tmp_path / "does_not_exist.json")


class TestCLICommands:
    """Exercise all prompt-test CLI commands end-to-end via CliRunner."""

    def test_version_and_init(self, tmp_path: Path) -> None:
        ver = cli_runner.invoke(app, ["--version"])
        assert ver.exit_code == 0
        assert __version__ in ver.stdout

        proj = tmp_path / "myproj"
        res1 = cli_runner.invoke(app, ["init", "--dir", str(proj)])
        assert res1.exit_code == 0
        assert (proj / "prompt_test.toml").is_file()
        assert (proj / "tests" / "test_prompts.py").is_file()

        # Refuses to overwrite without --force
        res2 = cli_runner.invoke(app, ["init", "--dir", str(proj)])
        assert res2.exit_code == 1

        # Overwrites with --force
        res3 = cli_runner.invoke(app, ["init", "--dir", str(proj), "--force"])
        assert res3.exit_code == 0

    def test_cache_stats_formats(self, tmp_path: Path) -> None:
        cache_dir = tmp_path / "cache"
        with ResponseCache(cache_dir) as cache:
            cache.put("key", PromptResponse(content="value", model="m", provider="mock"))

        args = ["cache", "stats", "--cache-dir", str(cache_dir)]
        default = cli_runner.invoke(app, args)
        explicit = cli_runner.invoke(app, [*args, "--format", "table"])
        assert default.exit_code == explicit.exit_code == 0
        assert default.stdout == explicit.stdout
        result = cli_runner.invoke(app, [*args, "--format", "json"])
        assert result.exit_code == 0, result.stdout
        payload = json.loads(result.stdout)
        assert set(payload) == {"entries", "hits", "misses", "hit_rate", "size_bytes", "path"}
        assert payload["entries"] == 1
        assert payload["hits"] == payload["misses"] == payload["hit_rate"] == 0
        assert payload["size_bytes"] > 0
        assert Path(payload["path"]) == cache_dir / "cache.sqlite"

        markdown = cli_runner.invoke(app, [*args, "--format", "markdown"])
        assert markdown.exit_code == 0
        assert markdown.stdout.startswith("| Metric | Value |")
        assert "| Entries | 1 |" in markdown.stdout
        assert "| Session Hit Rate | 0.0% |" in markdown.stdout
        assert str(cache_dir / "cache.sqlite") in markdown.stdout
        assert cli_runner.invoke(app, [*args, "--format", "xml"]).exit_code != 0

    def test_cache_stats_redacts_secret_path(self, tmp_path: Path) -> None:
        secret = "sk-" + "a" * 24
        cache_dir = tmp_path / secret
        for output_format in ("table", "json", "markdown"):
            result = cli_runner.invoke(
                app, ["cache", "stats", "--cache-dir", str(cache_dir), "--format", output_format]
            )
            assert result.exit_code == 0, result.stdout
            assert secret not in result.stdout
            assert str(tmp_path) not in result.stdout
            assert "[REDACTED:path]" in result.stdout

    def test_run_report_diff_and_cache_commands(self, tmp_path: Path) -> None:
        proj = tmp_path / "cli_proj"
        assert cli_runner.invoke(app, ["init", "--dir", str(proj)]).exit_code == 0

        run_json = proj / "last_run.json"
        html_out = proj / "report.html"
        junit_out = proj / "junit.xml"

        # Run scaffolded test via `prompt-test run`
        run_res = cli_runner.invoke(
            app,
            [
                "run",
                "--report-json",
                str(run_json),
                "--html",
                str(html_out),
                "--junit",
                str(junit_out),
                str(proj / "tests" / "test_prompts.py"),
                "--prompt-no-cache",
            ],
        )
        assert run_res.exit_code == 0
        assert run_json.is_file()
        assert html_out.is_file()
        assert junit_out.is_file()

        # `prompt-test report` from saved JSON
        rep_html = proj / "rep2.html"
        rep_junit = proj / "rep2.xml"
        rep_res = cli_runner.invoke(
            app,
            [
                "report",
                "--input",
                str(run_json),
                "--html",
                str(rep_html),
                "--junit",
                str(rep_junit),
            ],
        )
        assert rep_res.exit_code == 0
        assert rep_html.is_file()
        assert rep_junit.is_file()

        # `prompt-test report` console fallback + missing file error
        assert cli_runner.invoke(app, ["report", "--input", str(run_json)]).exit_code == 0
        assert (
            cli_runner.invoke(app, ["report", "--input", str(proj / "missing.json")]).exit_code == 1
        )

        # `prompt-test diff` with baseline & current
        base_file = proj / "base.json"
        curr_file = proj / "curr.json"
        base_file.write_text(
            _make_summary("b", [_make_trial("t1", passed_trials=1)]).model_dump_json(),
            encoding="utf-8",
        )
        curr_file.write_text(
            _make_summary("c", [_make_trial("t1", passed_trials=0)]).model_dump_json(),
            encoding="utf-8",
        )

        # Missing args -> exit 2
        assert cli_runner.invoke(app, ["diff"]).exit_code == 2

        # Regression gate -> exit 1
        md_out = proj / "diff.md"
        diff_fail = cli_runner.invoke(
            app,
            [
                "diff",
                "--baseline",
                str(base_file),
                "--current",
                str(curr_file),
                "--format",
                "markdown",
                "--output",
                str(md_out),
                "--fail-on-regression",
            ],
        )
        assert diff_fail.exit_code == 1
        assert md_out.is_file()
        assert STICKY_COMMENT_MARKER in md_out.read_text(encoding="utf-8")

        # JSON & table formats without regression gate -> exit 0
        assert (
            cli_runner.invoke(
                app,
                [
                    "diff",
                    "--baseline",
                    str(base_file),
                    "--current",
                    str(curr_file),
                    "--format",
                    "json",
                ],
            ).exit_code
            == 0
        )
        assert (
            cli_runner.invoke(
                app,
                [
                    "diff",
                    "--baseline",
                    str(base_file),
                    "--current",
                    str(curr_file),
                    "--format",
                    "table",
                ],
            ).exit_code
            == 0
        )

        # `prompt-test cache stats` and `cache clear`
        cache_dir = proj / "cache"
        with ResponseCache(cache_dir) as cache:
            cache.put("k1", PromptResponse(content="v1", model="m", provider="mock"))

        stats_res = cli_runner.invoke(app, ["cache", "stats", "--cache-dir", str(cache_dir)])
        assert stats_res.exit_code == 0
        assert "1" in stats_res.stdout

        clear_res = cli_runner.invoke(app, ["cache", "clear", "--cache-dir", str(cache_dir)])
        assert clear_res.exit_code == 0
        assert "Cleared 1" in clear_res.stdout
