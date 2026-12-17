"""Rich terminal reporters for ``prompt-test`` runs and commit diffs."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from prompt_test.diff import DiffReport, TestDiffStatus, flakiness_score
from prompt_test.security import redact_text
from prompt_test.types import RunSummary, TrialResult


def _cache_hit_rate(summary: RunSummary) -> float:
    """Compute cache hit rate in ``[0.0, 1.0]``."""
    total_lookups = summary.cache_hits + summary.cache_misses
    if total_lookups == 0:
        return 0.0
    return summary.cache_hits / total_lookups


def _overall_pass_rate(summary: RunSummary) -> float:
    """Compute overall pass rate in ``[0.0, 1.0]``."""
    total = summary.total_tests if summary.total_tests > 0 else len(summary.trials)
    if total == 0:
        return 1.0
    passed = (
        summary.passed if summary.total_tests > 0 else sum(1 for t in summary.trials if t.passed)
    )
    return max(0.0, min(1.0, passed / total))


def _avg_latency_ms(summary: RunSummary) -> float:
    """Compute average latency across recorded trials."""
    if not summary.trials:
        return 0.0
    return sum(t.avg_latency_ms for t in summary.trials) / len(summary.trials)


def _max_latency_ms(summary: RunSummary) -> float:
    """Compute maximum average latency across recorded trials."""
    if not summary.trials:
        return 0.0
    return max(t.avg_latency_ms for t in summary.trials)


def _trial_status_text(trial: TrialResult) -> Text:
    """Return a colorized Rich ``Text`` status badge for *trial*."""
    flaky = 0.0 < trial.pass_rate < 1.0
    if trial.passed and flaky:
        return Text("FLAKY PASS", style="bold yellow")
    if trial.passed:
        return Text("PASS", style="bold green")
    if flaky:
        return Text("FLAKY FAIL", style="bold red")
    return Text("FAIL", style="bold red")


def build_summary_panel(
    summary: RunSummary,
    *,
    budget_limit_usd: float | None = None,
    latency_budget_ms: float | None = None,
) -> Panel:
    """Build a Rich :class:`Panel` summarizing pass rate, cache, cost, and latency."""
    pass_rate = _overall_pass_rate(summary)
    hit_rate = _cache_hit_rate(summary)
    avg_lat = _avg_latency_ms(summary)
    max_lat = _max_latency_ms(summary)
    flaky_count = sum(1 for t in summary.trials if 0.0 < t.pass_rate < 1.0)

    total_tests = summary.total_tests if summary.total_tests > 0 else len(summary.trials)
    passed = (
        summary.passed if summary.total_tests > 0 else sum(1 for t in summary.trials if t.passed)
    )
    failed = (
        summary.failed
        if summary.total_tests > 0
        else sum(1 for t in summary.trials if not t.passed)
    )

    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold cyan")
    grid.add_column()
    grid.add_column(style="bold cyan")
    grid.add_column()

    pass_style = "green" if failed == 0 else "red"
    pass_val = Text(
        f"{pass_rate * 100:.1f}% ({passed}/{total_tests} passed, {failed} failed, "
        f"{summary.skipped} skipped)",
        style=pass_style,
    )

    flaky_style = "yellow" if flaky_count > 0 else "green"
    flaky_val = Text(f"{flaky_count} flaky test(s)", style=flaky_style)

    cache_total = summary.cache_hits + summary.cache_misses
    cache_val = f"{hit_rate * 100:.1f}% ({summary.cache_hits}/{cache_total} hits)"

    cost_text = f"${summary.total_cost_usd:.4f}"
    cost_style = "green"
    if budget_limit_usd is not None:
        ratio = (summary.total_cost_usd / budget_limit_usd) if budget_limit_usd > 0 else 1.0
        cost_text = f"${summary.total_cost_usd:.4f} / ${budget_limit_usd:.4f}"
        if summary.total_cost_usd > budget_limit_usd:
            cost_style = "bold red"
            cost_text += " (EXCEEDED)"
        elif ratio >= 0.8:
            cost_style = "yellow"
            cost_text += " (WARN)"

    lat_text = f"avg {avg_lat:.1f} ms (max {max_lat:.1f} ms)"
    lat_style = "white"
    if latency_budget_ms is not None:
        lat_text = f"avg {avg_lat:.1f} ms / {latency_budget_ms:.1f} ms"
        if max_lat > latency_budget_ms:
            lat_style = "bold red"
            lat_text += f" (max {max_lat:.1f} ms EXCEEDED)"
        else:
            lat_style = "green"

    grid.add_row("Run ID:", redact_text(summary.run_id), "Cache Hit Rate:", cache_val)
    grid.add_row("Pass Rate:", pass_val, "Flakiness:", flaky_val)
    grid.add_row(
        "Total Cost:",
        Text(cost_text, style=cost_style),
        "Total Tokens:",
        f"{summary.total_tokens:,}",
    )
    grid.add_row("Latency:", Text(lat_text, style=lat_style), "", "")

    border_style = "green" if failed == 0 else "red"
    return Panel(grid, title="[bold]prompt-test Run Summary[/bold]", border_style=border_style)


def build_tests_table(summary: RunSummary) -> Table:
    """Build a Rich :class:`Table` of per-test outcomes, flakiness, latency, and cost."""
    table = Table(title="Test Results & Flakiness", show_lines=False, header_style="bold magenta")
    table.add_column("Test", style="cyan", overflow="fold")
    table.add_column("Status", justify="center")
    table.add_column("Trials", justify="right")
    table.add_column("Pass Rate", justify="right")
    table.add_column("Flakiness", justify="right")
    table.add_column("Avg Latency", justify="right")
    table.add_column("Cost", justify="right")

    for trial in summary.trials:
        score = flakiness_score(trial.pass_rate)
        flaky_style = "green" if score == 0.0 else ("yellow" if score < 0.5 else "bold red")
        table.add_row(
            redact_text(trial.test_id),
            _trial_status_text(trial),
            f"{trial.passed_trials}/{trial.total_trials} (min {trial.min_pass})",
            f"{trial.pass_rate * 100:.0f}%",
            Text(f"{score:.2f}", style=flaky_style),
            f"{trial.avg_latency_ms:.1f} ms",
            f"${trial.total_cost_usd:.4f}",
        )

    return table


def build_provider_table(summary: RunSummary) -> Table:
    """Build a Rich :class:`Table` showing per-provider call, token, cache, and cost stats."""
    table = Table(title="Provider Breakdown", header_style="bold blue")
    table.add_column("Provider", style="cyan")
    table.add_column("Calls", justify="right")
    table.add_column("Cache Hits", justify="right")
    table.add_column("Prompt Tokens", justify="right")
    table.add_column("Completion Tokens", justify="right")
    table.add_column("Avg Latency", justify="right")
    table.add_column("Cost", justify="right")

    for name, stats in sorted(summary.provider_breakdown.items()):
        table.add_row(
            redact_text(name),
            str(stats.calls),
            str(stats.cache_hits),
            f"{stats.prompt_tokens:,}",
            f"{stats.completion_tokens:,}",
            f"{stats.avg_latency_ms:.1f} ms",
            f"${stats.total_cost_usd:.4f}",
        )

    return table


def render_run_summary(
    summary: RunSummary,
    console: Console | None = None,
    *,
    budget_limit_usd: float | None = None,
    latency_budget_ms: float | None = None,
) -> None:
    """Print the Rich summary panel, per-test flakiness table, and provider breakdown."""
    target = console or Console()
    target.print(
        build_summary_panel(
            summary,
            budget_limit_usd=budget_limit_usd,
            latency_budget_ms=latency_budget_ms,
        )
    )
    if summary.trials:
        target.print(build_tests_table(summary))
    if summary.provider_breakdown:
        target.print(build_provider_table(summary))


def build_diff_panel(report: DiffReport) -> Panel:
    """Build a Rich :class:`Panel` summarizing a commit/baseline :class:`DiffReport`."""
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold cyan")
    grid.add_column()
    grid.add_column(style="bold cyan")
    grid.add_column()

    delta_pct = report.pass_rate_delta * 100.0
    delta_sign = "+" if delta_pct > 0 else ""
    rate_style = "green" if delta_pct >= 0 else "bold red"

    lat_sign = "+" if report.latency_delta_ms > 0 else ""
    lat_str = f"{lat_sign}{report.latency_delta_ms:.1f} ms"
    if report.latency_delta_pct is not None:
        pct_sign = "+" if report.latency_delta_pct > 0 else ""
        lat_str += f" ({pct_sign}{report.latency_delta_pct:.1f}%)"

    cost_sign = "+" if report.cost_delta_usd > 0 else ""
    cost_str = f"{cost_sign}${report.cost_delta_usd:.4f}"

    reg_style = "bold red" if report.has_regressions else "green"
    grid.add_row(
        "Baseline:",
        redact_text(report.baseline_ref),
        "Regressions / Fixes:",
        Text(f"{len(report.regressions)} / {len(report.fixes)}", style=reg_style),
    )
    grid.add_row(
        "Pass Rate:",
        Text(
            f"{report.baseline_pass_rate * 100:.1f}% → {report.current_pass_rate * 100:.1f}% "
            f"({delta_sign}{delta_pct:.1f}%)",
            style=rate_style,
        ),
        "Cost Delta:",
        cost_str,
    )
    grid.add_row("Latency Delta:", lat_str, "", "")

    border = "red" if report.has_regressions else "green"
    title = "[bold]prompt-test Commit Diff[/bold]"
    return Panel(grid, title=title, border_style=border)


def build_diff_table(report: DiffReport) -> Table:
    """Build a Rich :class:`Table` of per-test commit diff metrics."""
    table = Table(title="Per-Test Diff", header_style="bold magenta")
    table.add_column("Test", style="cyan", overflow="fold")
    table.add_column("Status", justify="center")
    table.add_column("Pass Rate", justify="right")
    table.add_column("Flakiness Δ", justify="right")
    table.add_column("Latency Δ", justify="right")
    table.add_column("Cost Δ", justify="right")

    status_styles: dict[TestDiffStatus, tuple[str, str]] = {
        "regression": ("REGRESSION", "bold red"),
        "fixed": ("FIXED", "bold green"),
        "unchanged_pass": ("PASS", "green"),
        "unchanged_fail": ("FAIL", "red"),
        "added": ("ADDED", "cyan"),
        "removed": ("REMOVED", "dim"),
    }

    for item in report.tests:
        label, style = status_styles[item.status]
        rate_str = (
            f"{item.current_pass_rate * 100:.0f}%" if item.current_pass_rate is not None else "—"
        )
        if item.flakiness_delta is None:
            flaky_str = "—"
        else:
            f_sign = "+" if item.flakiness_delta > 0 else ""
            flaky_str = f"{f_sign}{item.flakiness_delta:.2f}"

        if item.latency_delta_ms is None:
            lat_str = "—"
        else:
            l_sign = "+" if item.latency_delta_ms > 0 else ""
            lat_str = f"{l_sign}{item.latency_delta_ms:.1f} ms"
            if item.latency_delta_pct is not None:
                p_sign = "+" if item.latency_delta_pct > 0 else ""
                lat_str += f" ({p_sign}{item.latency_delta_pct:.1f}%)"

        if item.cost_delta_usd is None:
            cost_str = "—"
        else:
            c_sign = "+" if item.cost_delta_usd > 0 else ""
            cost_str = f"{c_sign}${item.cost_delta_usd:.4f}"

        table.add_row(
            redact_text(item.test_id),
            Text(label, style=style),
            rate_str,
            flaky_str,
            lat_str,
            cost_str,
        )

    return table


def render_diff_summary(report: DiffReport, console: Console | None = None) -> None:
    """Print the Rich commit diff panel and per-test diff table."""
    target = console or Console()
    target.print(build_diff_panel(report))
    if report.tests:
        target.print(build_diff_table(report))
