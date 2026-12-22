"""Typer CLI application for ``prompt-test``.

Provides:
- ``prompt-test init``: scaffold ``prompt_test.toml`` and a runnable sample test.
- ``prompt-test run [pytest_args...]``: run pytest with JSON reporting & Rich summary.
- ``prompt-test diff [git_ref]``: compare current run against a git ref or baseline file.
- ``prompt-test report``: render standalone HTML and/or JUnit XML reports.
- ``prompt-test cache clear|stats``: manage the SQLite response cache.
- ``prompt-test --version``: print the installed version.
"""

from __future__ import annotations

import html
import subprocess
import sys
from pathlib import Path
from typing import Annotated, Literal

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from prompt_test import __version__
from prompt_test.cache import ResponseCache
from prompt_test.diff import (
    DEFAULT_LAST_RUN_PATH,
    compute_diff,
    load_baseline_from_git,
    load_run_summary,
    render_diff_json,
    render_diff_markdown,
)
from prompt_test.reporting.console import render_diff_summary, render_run_summary
from prompt_test.reporting.html import write_html_report
from prompt_test.reporting.junit import write_junit_xml
from prompt_test.security import redact_text
from prompt_test.types import PromptTestError

DiffFormat = Literal["table", "markdown", "json"]
CacheStatsFormat = Literal["table", "json", "markdown"]

app = typer.Typer(
    name="prompt-test",
    help="pytest for prompts. Catch LLM regressions before your users do.",
    no_args_is_help=True,
    add_completion=False,
)
cache_app = typer.Typer(
    name="cache",
    help="Inspect or clear the local SQLite prompt response cache.",
    no_args_is_help=True,
)
app.add_typer(cache_app, name="cache")

_SAMPLE_CONFIG_TOML = """\
# prompt-test configuration
# Docs: https://azidovex.github.io/prompt-test

# Default provider/model (uses offline MockProvider out of the box).
# Switch to local Ollama when ready: default_model = "ollama:llama3.2"
default_model = "mock:echo"
default_temperature = 0.0
default_trials = 1
redact_secrets = true

[cache]
enabled = true
directory = ".prompt_test_cache"
max_entries = 10000

[budget]
# Optional USD spend guardrails:
# max_session_usd = 1.00
# max_test_usd = 0.05
warn_at_ratio = 0.8
"""

_SAMPLE_TEST_PY = '''\
"""Starter prompt regression tests scaffolded by ``prompt-test init``.

Runs offline out of the box using ``MockProvider`` in <10 seconds.
Uncomment the Ollama snippet below to run against a local Ollama model.
"""

from __future__ import annotations

import json

from prompt_test.providers.mock import MockProvider
from prompt_test.types import PromptRequest


def test_support_classifier_mock() -> None:
    """Verify the support ticket classifier returns valid structured JSON."""
    provider = MockProvider(
        responses={
            "Classify ticket: I was charged twice.": json.dumps(
                {"category": "billing", "confidence": 0.95}
            )
        }
    )
    response = provider.generate(
        PromptRequest(
            prompt="Classify ticket: I was charged twice.",
            system="Return JSON with keys 'category' and 'confidence'.",
            model="mock:classifier",
        )
    )
    payload = json.loads(response.content)
    assert payload["category"] == "billing"
    assert payload["confidence"] >= 0.8


# --- Optional: Local Ollama example (requires `ollama serve` + `ollama pull llama3.2`) ---
#
# import pytest
# from prompt_test.providers.ollama import OllamaProvider
#
# @pytest.mark.skip(reason="Enable when Ollama is running locally")
# def test_support_classifier_ollama() -> None:
#     provider = OllamaProvider(model="llama3.2")
#     response = provider.generate(
#         PromptRequest(
#             prompt="Classify ticket as billing or technical: 'I was charged twice.'",
#             model="llama3.2",
#         )
#     )
#     assert "billing" in response.content.lower()
'''


def _version_callback(value: bool) -> None:
    """Print version and exit when ``--version`` is passed."""
    if value:
        typer.echo(f"prompt-test {__version__}")
        raise typer.Exit(code=0)


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show the prompt-test version and exit.",
        ),
    ] = False,
) -> None:
    """Root CLI callback for ``prompt-test``."""
    _ = version


@app.command()
def init(
    directory: Annotated[
        Path,
        typer.Option(
            "--dir",
            "-d",
            help="Target project directory to scaffold into.",
        ),
    ] = Path("."),
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            "-f",
            help="Overwrite existing prompt_test.toml or tests/test_prompts.py.",
        ),
    ] = False,
) -> None:
    """Scaffold ``prompt_test.toml`` and a runnable ``tests/test_prompts.py``."""
    console = Console()
    err_console = Console(stderr=True)
    target_dir = directory.resolve()
    config_path = target_dir / "prompt_test.toml"
    test_path = target_dir / "tests" / "test_prompts.py"

    existing = [p for p in (config_path, test_path) if p.exists()]
    if existing and not force:
        joined = ", ".join(str(p) for p in existing)
        err_console.print(
            f"[red]Refusing to overwrite existing file(s):[/red] {joined}\n"
            "Pass [bold]--force[/bold] to overwrite."
        )
        raise typer.Exit(code=1)

    target_dir.mkdir(parents=True, exist_ok=True)
    test_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(_SAMPLE_CONFIG_TOML, encoding="utf-8")
    test_path.write_text(_SAMPLE_TEST_PY, encoding="utf-8")

    console.print(
        Panel(
            f"[green]Created[/green] {config_path}\n"
            f"[green]Created[/green] {test_path}\n\n"
            "Next step: run [bold cyan]prompt-test run[/bold cyan]!",
            title="[bold]prompt-test initialized[/bold]",
            border_style="green",
        )
    )


def _extract_report_json_arg(args: list[str]) -> Path | None:
    """Return the path passed to ``--prompt-report-json`` if present in *args*."""
    for idx, arg in enumerate(args):
        if arg == "--prompt-report-json" and idx + 1 < len(args):
            return Path(args[idx + 1])
        if arg.startswith("--prompt-report-json="):
            return Path(arg.split("=", 1)[1])
    return None


@app.command(
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def run(
    ctx: typer.Context,
    report_json: Annotated[
        Path,
        typer.Option(
            "--report-json",
            help="Path to write the JSON RunSummary.",
        ),
    ] = DEFAULT_LAST_RUN_PATH,
    html: Annotated[
        Path | None,
        typer.Option(
            "--html",
            help="Optional path to also write a standalone HTML report.",
        ),
    ] = None,
    junit: Annotated[
        Path | None,
        typer.Option(
            "--junit",
            help="Optional path to also write a JUnit XML report.",
        ),
    ] = None,
    no_summary: Annotated[
        bool,
        typer.Option(
            "--no-summary",
            help="Skip printing the Rich post-run summary.",
        ),
    ] = False,
) -> None:
    """Run ``pytest`` with JSON reporting and print a Rich summary."""
    console = Console()
    err_console = Console(stderr=True)
    extra_args = list(ctx.args)

    existing_json_path = _extract_report_json_arg(extra_args)
    effective_json_path = existing_json_path or report_json
    effective_json_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [sys.executable, "-m", "pytest"]
    if existing_json_path is None:
        cmd.extend(["--prompt-report-json", str(effective_json_path)])
    cmd.extend(extra_args)

    proc = subprocess.run(cmd, check=False)

    if effective_json_path.is_file():
        try:
            summary = load_run_summary(effective_json_path)
        except PromptTestError as exc:
            err_console.print(f"[yellow]Warning:[/yellow] {redact_text(str(exc))}")
        else:
            if not no_summary:
                render_run_summary(summary, console=console)
            if html is not None:
                written_html = write_html_report(summary, html)
                console.print(f"[green]HTML report written to[/green] {written_html}")
            if junit is not None:
                written_junit = write_junit_xml(summary, junit)
                console.print(f"[green]JUnit XML report written to[/green] {written_junit}")

    raise typer.Exit(code=proc.returncode)


@app.command()
def diff(
    git_ref: Annotated[
        str | None,
        typer.Argument(
            help="Git ref (branch, tag, or commit SHA) to compare against.",
        ),
    ] = None,
    baseline: Annotated[
        Path | None,
        typer.Option(
            "--baseline",
            "-b",
            help="Path to a baseline RunSummary JSON file (overrides git_ref).",
        ),
    ] = None,
    current: Annotated[
        Path,
        typer.Option(
            "--current",
            "-c",
            help="Path to the current RunSummary JSON file.",
        ),
    ] = DEFAULT_LAST_RUN_PATH,
    output_format: Annotated[
        DiffFormat,
        typer.Option(
            "--format",
            "-f",
            help="Output format: table, markdown, or json.",
        ),
    ] = "table",
    fail_on_regression: Annotated[
        bool,
        typer.Option(
            "--fail-on-regression",
            help="Exit with code 1 if any test regressed from pass to fail.",
        ),
    ] = False,
    no_worktree: Annotated[
        bool,
        typer.Option(
            "--no-worktree",
            help="Disable temporary git worktree fallback when no stored baseline exists.",
        ),
    ] = False,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Optional file path to write the rendered diff (markdown or json).",
        ),
    ] = None,
) -> None:
    """Compare the current test run against a git ref or baseline JSON file."""
    console = Console()
    err_console = Console(stderr=True)

    if baseline is None and git_ref is None:
        err_console.print(
            "[red]Error:[/red] Provide either a <git-ref> argument or --baseline <file>."
        )
        raise typer.Exit(code=2)

    try:
        current_summary = load_run_summary(current)
        if baseline is not None:
            baseline_summary = load_run_summary(baseline)
            ref_label = str(baseline)
        else:
            assert git_ref is not None
            baseline_summary = load_baseline_from_git(
                git_ref,
                allow_worktree_run=not no_worktree,
            )
            ref_label = git_ref
    except PromptTestError as exc:
        err_console.print(f"[red]Error:[/red] {redact_text(str(exc))}")
        raise typer.Exit(code=1) from exc

    diff_report = compute_diff(baseline_summary, current_summary, baseline_ref=ref_label)

    if output_format == "markdown":
        rendered = render_diff_markdown(diff_report)
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(rendered, encoding="utf-8")
        else:
            typer.echo(rendered, nl=False)
    elif output_format == "json":
        rendered = render_diff_json(diff_report)
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(rendered, encoding="utf-8")
        else:
            typer.echo(rendered, nl=False)
    else:
        render_diff_summary(diff_report, console=console)
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(render_diff_markdown(diff_report), encoding="utf-8")

    if fail_on_regression and diff_report.has_regressions:
        err_console.print(
            f"[red]Regression gate failed:[/red] {len(diff_report.regressions)} "
            "test(s) regressed from pass to fail."
        )
        raise typer.Exit(code=1)


@app.command()
def report(
    input_path: Annotated[
        Path,
        typer.Option(
            "--input",
            "-i",
            help="Path to the RunSummary JSON file.",
        ),
    ] = DEFAULT_LAST_RUN_PATH,
    html: Annotated[
        Path | None,
        typer.Option(
            "--html",
            help="Write a standalone HTML report to this path.",
        ),
    ] = None,
    junit: Annotated[
        Path | None,
        typer.Option(
            "--junit",
            help="Write a JUnit XML report to this path.",
        ),
    ] = None,
    title: Annotated[
        str,
        typer.Option(
            "--title",
            help="Title for the generated HTML report.",
        ),
    ] = "prompt-test Report",
) -> None:
    """Export standalone HTML and/or JUnit XML reports from a saved run summary."""
    console = Console()
    err_console = Console(stderr=True)

    try:
        summary = load_run_summary(input_path)
    except PromptTestError as exc:
        err_console.print(f"[red]Error:[/red] {redact_text(str(exc))}")
        raise typer.Exit(code=1) from exc

    if html is None and junit is None:
        render_run_summary(summary, console=console)
        return

    if html is not None:
        written_html = write_html_report(summary, html, title=title)
        console.print(f"[green]HTML report written to[/green] {written_html}")

    if junit is not None:
        written_junit = write_junit_xml(summary, junit)
        console.print(f"[green]JUnit XML report written to[/green] {written_junit}")


def _format_bytes(size_bytes: int) -> str:
    """Format *size_bytes* into a human-readable string."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


@cache_app.command("stats")
def cache_stats(
    cache_dir: Annotated[
        Path,
        typer.Option(
            "--cache-dir",
            "-d",
            help="Cache directory or SQLite database file path.",
        ),
    ] = Path(".prompt_test_cache"),
    output_format: Annotated[
        CacheStatsFormat,
        typer.Option("--format", help="Output format: table, json, or markdown."),
    ] = "table",
) -> None:
    """Display SQLite cache statistics (entries, hit rate, size, path)."""
    console = Console()
    err_console = Console(stderr=True)

    try:
        with ResponseCache(path=cache_dir) as cache:
            stats = cache.stats()
    except PromptTestError as exc:
        err_console.print(f"[red]Error:[/red] {redact_text(str(exc))}")
        raise typer.Exit(code=1) from exc

    path = redact_text(str(stats.path))
    if path != str(stats.path):
        path = "[REDACTED:path]"

    if output_format == "json":
        safe_stats = stats.model_copy(update={"path": Path(path)})
        typer.echo(safe_stats.model_dump_json(indent=2))
        return

    rows = [
        ("Database Path", path),
        ("Entries", f"{stats.entries:,}"),
        ("Session Hits / Misses", f"{stats.hits} / {stats.misses}"),
        ("Session Hit Rate", f"{stats.hit_rate * 100:.1f}%"),
        ("Disk Size", _format_bytes(stats.size_bytes)),
    ]
    if output_format == "markdown":
        typer.echo("| Metric | Value |\n| --- | --- |")
        for metric, value in rows:
            escaped = html.escape(value).replace("\\", "\\\\").replace("|", "\\|")
            escaped = escaped.replace("\r", " ").replace("\n", " ")
            typer.echo(f"| {metric} | {escaped} |")
        return

    table = Table(title="prompt-test Cache Stats", header_style="bold cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    for metric, value in rows:
        table.add_row(metric, Text(value))
    console.print(table)


@cache_app.command("clear")
def cache_clear(
    cache_dir: Annotated[
        Path,
        typer.Option(
            "--cache-dir",
            "-d",
            help="Cache directory or SQLite database file path.",
        ),
    ] = Path(".prompt_test_cache"),
) -> None:
    """Remove all cached prompt responses from the SQLite cache."""
    console = Console()
    err_console = Console(stderr=True)

    try:
        with ResponseCache(path=cache_dir) as cache:
            removed = cache.clear()
            db_path = cache.path
    except PromptTestError as exc:
        err_console.print(f"[red]Error:[/red] {redact_text(str(exc))}")
        raise typer.Exit(code=1) from exc

    console.print(f"[green]Cleared {removed:,} cached entry(ies)[/green] from {db_path}.")
