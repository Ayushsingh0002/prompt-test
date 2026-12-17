"""Commit and baseline diff engine for ``prompt-test``.

Compares a current :class:`~prompt_test.types.RunSummary` against a baseline
loaded from a file or a git reference (either a committed baseline artifact or
a temporary ``git worktree`` execution), computing per-test regressions, fixes,
flakiness deltas, latency deltas, and cost deltas.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from prompt_test.security import redact_data, redact_text
from prompt_test.types import PromptTestError, RunSummary, TrialResult

TestDiffStatus = Literal[
    "regression",
    "fixed",
    "unchanged_pass",
    "unchanged_fail",
    "added",
    "removed",
]

DEFAULT_BASELINE_PATHS: tuple[str, ...] = (
    ".prompt_test_cache/baseline.json",
    ".prompt_test_baseline.json",
)
DEFAULT_LAST_RUN_PATH: Path = Path(".prompt_test_cache/last_run.json")
STICKY_COMMENT_MARKER: str = "<!-- prompt-test-diff -->"


def flakiness_score(pass_rate: float) -> float:
    """Compute a normalized flakiness score in ``[0.0, 1.0]`` from *pass_rate*.

    A deterministic test (0% or 100% pass rate) scores ``0.0``; a maximally
    unpredictable test (50% pass rate) scores ``1.0``.
    """
    clamped = max(0.0, min(1.0, pass_rate))
    return round(1.0 - abs(2.0 * clamped - 1.0), 6)


class TestDiff(BaseModel):
    """Per-test comparison metrics between baseline and current runs."""

    model_config = ConfigDict(extra="forbid")

    test_id: str
    status: TestDiffStatus
    baseline_passed: bool | None = None
    current_passed: bool | None = None
    baseline_pass_rate: float | None = None
    current_pass_rate: float | None = None
    baseline_flakiness: float | None = None
    current_flakiness: float | None = None
    flakiness_delta: float | None = None
    baseline_latency_ms: float | None = None
    current_latency_ms: float | None = None
    latency_delta_ms: float | None = None
    latency_delta_pct: float | None = None
    baseline_cost_usd: float | None = None
    current_cost_usd: float | None = None
    cost_delta_usd: float | None = None


class DiffReport(BaseModel):
    """Aggregate regression and metric diff between baseline and current runs."""

    model_config = ConfigDict(extra="forbid")

    baseline_ref: str
    baseline_run_id: str
    current_run_id: str
    baseline_total: int = Field(ge=0)
    current_total: int = Field(ge=0)
    baseline_passed: int = Field(ge=0)
    current_passed: int = Field(ge=0)
    baseline_pass_rate: float = Field(ge=0.0, le=1.0)
    current_pass_rate: float = Field(ge=0.0, le=1.0)
    pass_rate_delta: float
    baseline_cost_usd: float = Field(ge=0.0)
    current_cost_usd: float = Field(ge=0.0)
    cost_delta_usd: float
    baseline_avg_latency_ms: float = Field(ge=0.0)
    current_avg_latency_ms: float = Field(ge=0.0)
    latency_delta_ms: float
    latency_delta_pct: float | None = None
    regressions: list[TestDiff] = Field(default_factory=list)
    fixes: list[TestDiff] = Field(default_factory=list)
    tests: list[TestDiff] = Field(default_factory=list)

    @property
    def has_regressions(self) -> bool:
        """Return ``True`` when at least one test regressed from pass to fail."""
        return len(self.regressions) > 0


def load_run_summary(path: Path | str) -> RunSummary:
    """Load and validate a :class:`RunSummary` JSON file from *path*.

    Raises :class:`PromptTestError` if the file is missing, unreadable, or
    does not conform to the ``RunSummary`` schema.
    """
    file_path = Path(path)
    if not file_path.is_file():
        msg = f"Run summary file not found: {file_path}"
        raise PromptTestError(msg)
    try:
        raw = file_path.read_text(encoding="utf-8")
        return RunSummary.model_validate_json(raw)
    except (OSError, ValidationError, ValueError) as exc:
        msg = f"Failed to load RunSummary from {file_path}: {exc}"
        raise PromptTestError(msg) from exc


def _validate_git_ref(git_ref: str, repo_dir: Path) -> str:
    """Verify *git_ref* resolves to a valid commit in *repo_dir*."""
    cleaned = git_ref.strip()
    if not cleaned or cleaned.startswith("-"):
        msg = f"Invalid git reference: {git_ref!r}"
        raise PromptTestError(msg)

    proc = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"{cleaned}^{{commit}}"],
        cwd=repo_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or f"ref {cleaned!r} does not resolve to a commit"
        msg = f"Git ref {git_ref!r} not found in {repo_dir}: {detail}"
        raise PromptTestError(msg)
    return proc.stdout.strip()


def _try_load_git_blob(commit_sha: str, rel_path: str, repo_dir: Path) -> RunSummary | None:
    """Attempt to read a ``RunSummary`` JSON blob at *rel_path* from *commit_sha*."""
    proc = subprocess.run(
        ["git", "show", f"{commit_sha}:{rel_path}"],
        cwd=repo_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        return RunSummary.model_validate_json(proc.stdout)
    except (ValidationError, ValueError) as exc:
        msg = f"Invalid baseline JSON at {commit_sha[:8]}:{rel_path}: {exc}"
        raise PromptTestError(msg) from exc


def _run_pytest_in_worktree(
    commit_sha: str,
    repo_dir: Path,
    pytest_args: Sequence[str] = (),
) -> RunSummary:
    """Checkout *commit_sha* in a temporary git worktree and run pytest to capture a baseline."""
    with tempfile.TemporaryDirectory(prefix="prompt-test-worktree-") as tmp_str:
        worktree_dir = Path(tmp_str) / "wt"
        report_path = Path(tmp_str) / "baseline_run.json"

        add_proc = subprocess.run(
            ["git", "worktree", "add", "--detach", str(worktree_dir), commit_sha],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        if add_proc.returncode != 0:
            detail = add_proc.stderr.strip() or add_proc.stdout.strip()
            msg = f"Failed to create git worktree for {commit_sha[:8]}: {detail}"
            raise PromptTestError(msg)

        try:
            cmd = [
                sys.executable,
                "-m",
                "pytest",
                "--prompt-report-json",
                str(report_path),
                *pytest_args,
            ]
            subprocess.run(
                cmd,
                cwd=worktree_dir,
                capture_output=True,
                text=True,
                check=False,
            )
            if not report_path.is_file():
                msg = (
                    f"Baseline pytest run in worktree {commit_sha[:8]} did not produce "
                    f"a report at {report_path}. Commit a baseline file "
                    f"(.prompt_test_baseline.json) or ensure pytest plugin is active."
                )
                raise PromptTestError(msg)
            return load_run_summary(report_path)
        finally:
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(worktree_dir)],
                cwd=repo_dir,
                capture_output=True,
                text=True,
                check=False,
            )


def load_baseline_from_git(
    git_ref: str,
    *,
    repo_dir: Path | None = None,
    baseline_paths: Sequence[str] = DEFAULT_BASELINE_PATHS,
    allow_worktree_run: bool = True,
    pytest_args: Sequence[str] = (),
) -> RunSummary:
    """Load a baseline :class:`RunSummary` from *git_ref*.

    Resolution order:
    1. Read stored JSON from *baseline_paths* via ``git show <ref>:<path>``.
    2. If no stored baseline exists and *allow_worktree_run* is ``True``,
       execute ``pytest`` in an isolated temporary ``git worktree``.

    Raises :class:`PromptTestError` when *git_ref* is invalid or no baseline can
    be obtained.
    """
    resolved_repo = (repo_dir or Path.cwd()).resolve()
    commit_sha = _validate_git_ref(git_ref, resolved_repo)

    for rel_path in baseline_paths:
        summary = _try_load_git_blob(commit_sha, rel_path, resolved_repo)
        if summary is not None:
            return summary

    if not allow_worktree_run:
        searched = ", ".join(baseline_paths)
        msg = (
            f"No baseline file ({searched}) found at git ref {git_ref!r} "
            "and worktree fallback is disabled."
        )
        raise PromptTestError(msg)

    return _run_pytest_in_worktree(commit_sha, resolved_repo, pytest_args=pytest_args)


def _overall_pass_rate(summary: RunSummary) -> float:
    """Compute overall pass rate for *summary* in ``[0.0, 1.0]``."""
    total = summary.total_tests if summary.total_tests > 0 else len(summary.trials)
    if total == 0:
        return 1.0
    passed = (
        summary.passed if summary.total_tests > 0 else sum(1 for t in summary.trials if t.passed)
    )
    return max(0.0, min(1.0, passed / total))


def _avg_latency_ms(summary: RunSummary) -> float:
    """Compute mean latency across trials in *summary*."""
    if not summary.trials:
        return 0.0
    return sum(t.avg_latency_ms for t in summary.trials) / len(summary.trials)


def _pct_delta(baseline: float, current: float) -> float | None:
    """Compute percentage change from *baseline* to *current*, or ``None`` if baseline is 0."""
    if baseline == 0.0:
        return None
    return ((current - baseline) / baseline) * 100.0


def _diff_single_test(
    test_id: str,
    base: TrialResult | None,
    curr: TrialResult | None,
) -> TestDiff:
    """Compute a :class:`TestDiff` for a single test ID."""
    safe_test_id = redact_text(test_id)
    if base is None and curr is not None:
        return TestDiff(
            test_id=safe_test_id,
            status="added",
            current_passed=curr.passed,
            current_pass_rate=curr.pass_rate,
            current_flakiness=flakiness_score(curr.pass_rate),
            current_latency_ms=curr.avg_latency_ms,
            current_cost_usd=curr.total_cost_usd,
        )
    if base is not None and curr is None:
        return TestDiff(
            test_id=safe_test_id,
            status="removed",
            baseline_passed=base.passed,
            baseline_pass_rate=base.pass_rate,
            baseline_flakiness=flakiness_score(base.pass_rate),
            baseline_latency_ms=base.avg_latency_ms,
            baseline_cost_usd=base.total_cost_usd,
        )

    assert base is not None and curr is not None

    if base.passed and not curr.passed:
        status: TestDiffStatus = "regression"
    elif not base.passed and curr.passed:
        status = "fixed"
    elif curr.passed:
        status = "unchanged_pass"
    else:
        status = "unchanged_fail"

    base_flaky = flakiness_score(base.pass_rate)
    curr_flaky = flakiness_score(curr.pass_rate)
    latency_delta = curr.avg_latency_ms - base.avg_latency_ms
    cost_delta = curr.total_cost_usd - base.total_cost_usd

    return TestDiff(
        test_id=safe_test_id,
        status=status,
        baseline_passed=base.passed,
        current_passed=curr.passed,
        baseline_pass_rate=base.pass_rate,
        current_pass_rate=curr.pass_rate,
        baseline_flakiness=base_flaky,
        current_flakiness=curr_flaky,
        flakiness_delta=round(curr_flaky - base_flaky, 6),
        baseline_latency_ms=base.avg_latency_ms,
        current_latency_ms=curr.avg_latency_ms,
        latency_delta_ms=round(latency_delta, 3),
        latency_delta_pct=_pct_delta(base.avg_latency_ms, curr.avg_latency_ms),
        baseline_cost_usd=base.total_cost_usd,
        current_cost_usd=curr.total_cost_usd,
        cost_delta_usd=round(cost_delta, 8),
    )


def compute_diff(
    baseline: RunSummary,
    current: RunSummary,
    *,
    baseline_ref: str = "baseline",
) -> DiffReport:
    """Compute a structured :class:`DiffReport` comparing *baseline* and *current*."""
    base_map: dict[str, TrialResult] = {t.test_id: t for t in baseline.trials}
    curr_map: dict[str, TrialResult] = {t.test_id: t for t in current.trials}
    all_ids = sorted(set(base_map) | set(curr_map))

    diffs: list[TestDiff] = [
        _diff_single_test(tid, base_map.get(tid), curr_map.get(tid)) for tid in all_ids
    ]

    # Sort regressions first, then fixes, then remaining tests alphabetically.
    order = {
        "regression": 0,
        "fixed": 1,
        "unchanged_fail": 2,
        "added": 3,
        "removed": 4,
        "unchanged_pass": 5,
    }
    diffs.sort(key=lambda d: (order[d.status], d.test_id))

    regressions = [d for d in diffs if d.status == "regression"]
    fixes = [d for d in diffs if d.status == "fixed"]

    base_rate = _overall_pass_rate(baseline)
    curr_rate = _overall_pass_rate(current)
    base_lat = _avg_latency_ms(baseline)
    curr_lat = _avg_latency_ms(current)

    base_total = baseline.total_tests if baseline.total_tests > 0 else len(baseline.trials)
    curr_total = current.total_tests if current.total_tests > 0 else len(current.trials)
    base_passed = (
        baseline.passed if baseline.total_tests > 0 else sum(1 for t in baseline.trials if t.passed)
    )
    curr_passed = (
        current.passed if current.total_tests > 0 else sum(1 for t in current.trials if t.passed)
    )

    return DiffReport(
        baseline_ref=redact_text(baseline_ref),
        baseline_run_id=redact_text(baseline.run_id),
        current_run_id=redact_text(current.run_id),
        baseline_total=base_total,
        current_total=curr_total,
        baseline_passed=base_passed,
        current_passed=curr_passed,
        baseline_pass_rate=base_rate,
        current_pass_rate=curr_rate,
        pass_rate_delta=round(curr_rate - base_rate, 6),
        baseline_cost_usd=baseline.total_cost_usd,
        current_cost_usd=current.total_cost_usd,
        cost_delta_usd=round(current.total_cost_usd - baseline.total_cost_usd, 8),
        baseline_avg_latency_ms=round(base_lat, 3),
        current_avg_latency_ms=round(curr_lat, 3),
        latency_delta_ms=round(curr_lat - base_lat, 3),
        latency_delta_pct=_pct_delta(base_lat, curr_lat),
        regressions=regressions,
        fixes=fixes,
        tests=diffs,
    )


def _fmt_signed_pct(value: float) -> str:
    sign = "+" if value > 0 else ""
    return f"{sign}{value * 100:.1f}%"


def _fmt_latency_delta(delta_ms: float | None, delta_pct: float | None) -> str:
    if delta_ms is None:
        return "—"
    sign = "+" if delta_ms > 0 else ""
    base = f"{sign}{delta_ms:.1f} ms"
    if delta_pct is not None:
        pct_sign = "+" if delta_pct > 0 else ""
        return f"{base} ({pct_sign}{delta_pct:.1f}%)"
    return base


def _fmt_cost_delta(delta_usd: float | None) -> str:
    if delta_usd is None:
        return "—"
    sign = "+" if delta_usd > 0 else ""
    return f"{sign}${delta_usd:.4f}"


def _fmt_flakiness_delta(delta: float | None) -> str:
    if delta is None:
        return "—"
    sign = "+" if delta > 0 else ""
    return f"{sign}{delta:.2f}"


def _escape_md_cell(text: str) -> str:
    """Redact secrets and escape pipe/newline characters for Markdown tables."""
    safe = redact_text(text)
    return safe.replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def render_diff_markdown(
    report: DiffReport,
    *,
    marker: str = STICKY_COMMENT_MARKER,
) -> str:
    """Render *report* as a GitHub-flavored Markdown summary suitable for PR comments."""
    status_badge = "❌ Regressions Detected" if report.has_regressions else "✅ No Regressions"
    safe_ref = _escape_md_cell(report.baseline_ref)

    lines: list[str] = [
        marker,
        f"## `prompt-test` Diff vs `{safe_ref}` — {status_badge}",
        "",
        "| Metric | Baseline | Current | Delta |",
        "| --- | ---: | ---: | ---: |",
        (
            f"| Pass Rate | {report.baseline_pass_rate * 100:.1f}% "
            f"({report.baseline_passed}/{report.baseline_total}) "
            f"| {report.current_pass_rate * 100:.1f}% "
            f"({report.current_passed}/{report.current_total}) "
            f"| {_fmt_signed_pct(report.pass_rate_delta)} |"
        ),
        (
            f"| Avg Latency | {report.baseline_avg_latency_ms:.1f} ms "
            f"| {report.current_avg_latency_ms:.1f} ms "
            f"| {_fmt_latency_delta(report.latency_delta_ms, report.latency_delta_pct)} |"
        ),
        (
            f"| Total Cost | ${report.baseline_cost_usd:.4f} "
            f"| ${report.current_cost_usd:.4f} "
            f"| {_fmt_cost_delta(report.cost_delta_usd)} |"
        ),
        f"| Regressions / Fixes | — | {len(report.regressions)} / {len(report.fixes)} | — |",
        "",
    ]

    if report.tests:
        lines.extend(
            [
                "### Per-Test Breakdown",
                "",
                "| Test | Status | Pass Rate | Flakiness Δ | Latency Δ | Cost Δ |",
                "| --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        status_labels: dict[TestDiffStatus, str] = {
            "regression": "🔴 Regression",
            "fixed": "🟢 Fixed",
            "unchanged_pass": "✅ Pass",
            "unchanged_fail": "❌ Fail",
            "added": "🆕 Added",
            "removed": "🗑️ Removed",
        }
        for item in report.tests:
            rate_str = (
                f"{item.current_pass_rate * 100:.0f}%"
                if item.current_pass_rate is not None
                else "—"
            )
            lines.append(
                f"| `{_escape_md_cell(item.test_id)}` "
                f"| {status_labels[item.status]} "
                f"| {rate_str} "
                f"| {_fmt_flakiness_delta(item.flakiness_delta)} "
                f"| {_fmt_latency_delta(item.latency_delta_ms, item.latency_delta_pct)} "
                f"| {_fmt_cost_delta(item.cost_delta_usd)} |"
            )
    else:
        lines.append("_No test results to compare._")

    return "\n".join(lines) + "\n"


def render_diff_json(report: DiffReport) -> str:
    """Serialize *report* as redacted, pretty-printed JSON."""
    redacted_report = redact_data(report)
    data = json.loads(redacted_report.model_dump_json())
    return json.dumps(data, indent=2, sort_keys=True) + "\n"
