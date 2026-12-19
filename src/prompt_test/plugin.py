"""Native ``pytest11`` plugin for ``prompt-test``.

Registers CLI options, markers (``prompt_trials``, ``prompt_model``,
``prompt_budget``, ``prompt_no_cache``), fixtures (``prompt_config``,
``prompt_cache``, ``prompt_provider``, ``prompt_runner``, ``prompt_snapshots``,
``prompt_snapshot``, ``prompt_budget``), multi-trial execution, JSON report
emission, and a terminal summary section.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Generator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from prompt_test.cache import ResponseCache
from prompt_test.config import load_config
from prompt_test.flakiness import compute_flakiness_score
from prompt_test.providers import create_provider
from prompt_test.runner import BudgetTracker, PromptRunner
from prompt_test.security import redact_data, redact_text
from prompt_test.snapshots import SnapshotManager
from prompt_test.types import (
    BaseProvider,
    BudgetExceededError,
    PromptAssertionError,
    PromptTestConfig,
    ProviderStats,
    RunSummary,
    TrialOutcome,
    TrialResult,
)


class _SessionTracker:
    """Mutable per-pytest-session telemetry collector."""

    def __init__(self) -> None:
        self.run_id: str = uuid.uuid4().hex[:12]
        self.started_at: datetime = datetime.now(UTC)
        self.trials: list[TrialResult] = []
        self.runners: list[PromptRunner] = []
        self.passed: int = 0
        self.failed: int = 0
        self.skipped: int = 0

    def record_runner(self, runner: PromptRunner) -> None:
        self.runners.append(runner)

    def record_trial(self, trial: TrialResult) -> None:
        self.trials.append(trial)

    def build_summary(self) -> RunSummary:
        """Aggregate all recorded runners and trials into a ``RunSummary``."""
        provider_calls: dict[str, int] = {}
        provider_hits: dict[str, int] = {}
        provider_prompt_tokens: dict[str, int] = {}
        provider_completion_tokens: dict[str, int] = {}
        provider_cost: dict[str, float] = {}
        provider_latency: dict[str, float] = {}

        total_cost = 0.0
        total_tokens = 0
        cache_hits = 0
        cache_misses = 0

        for runner in self.runners:
            total_cost += runner.total_cost_usd
            total_tokens += runner.total_tokens
            cache_hits += runner.cache_hits
            cache_misses += runner.cache_misses

            pname = runner.provider.name
            if runner.calls > 0:
                provider_calls[pname] = provider_calls.get(pname, 0) + runner.calls
                provider_hits[pname] = provider_hits.get(pname, 0) + runner.cache_hits
                provider_prompt_tokens[pname] = (
                    provider_prompt_tokens.get(pname, 0) + runner.prompt_tokens
                )
                provider_completion_tokens[pname] = (
                    provider_completion_tokens.get(pname, 0) + runner.completion_tokens
                )
                provider_cost[pname] = provider_cost.get(pname, 0.0) + runner.total_cost_usd
                provider_latency[pname] = provider_latency.get(pname, 0.0) + runner.total_latency_ms

        breakdown: dict[str, ProviderStats] = {}
        for pname, calls in provider_calls.items():
            breakdown[pname] = ProviderStats(
                calls=calls,
                cache_hits=provider_hits.get(pname, 0),
                prompt_tokens=provider_prompt_tokens.get(pname, 0),
                completion_tokens=provider_completion_tokens.get(pname, 0),
                total_cost_usd=provider_cost.get(pname, 0.0),
                avg_latency_ms=provider_latency.get(pname, 0.0) / calls if calls else 0.0,
            )

        total_tests = self.passed + self.failed + self.skipped
        summary = RunSummary(
            run_id=self.run_id,
            started_at=self.started_at,
            finished_at=datetime.now(UTC),
            total_tests=total_tests,
            passed=self.passed,
            failed=self.failed,
            skipped=self.skipped,
            total_cost_usd=total_cost,
            total_tokens=total_tokens,
            cache_hits=cache_hits,
            cache_misses=cache_misses,
            trials=list(self.trials),
            provider_breakdown=breakdown,
        )
        redacted: RunSummary = redact_data(summary)
        return redacted


_SESSION_KEY: pytest.StashKey[_SessionTracker] = pytest.StashKey[_SessionTracker]()


def _resolve_provider(config: PromptTestConfig, *, model_spec: str | None = None) -> BaseProvider:
    """Instantiate a ``BaseProvider`` for *config* (or an explicit *model_spec*)."""
    return create_provider(config, model_spec=model_spec)


def _get_tracker(config: pytest.Config) -> _SessionTracker:
    tracker = config.stash.get(_SESSION_KEY, None)
    if tracker is None:
        tracker = _SessionTracker()
        config.stash[_SESSION_KEY] = tracker
    return tracker


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register ``prompt-test`` CLI options with pytest."""
    group = parser.getgroup("prompt-test", "pytest plugin for testing LLM prompts")
    group.addoption(
        "--update-snapshots",
        action="store_true",
        default=False,
        dest="prompt_update_snapshots",
        help="Create or update semantic golden snapshots instead of failing on mismatches.",
    )
    group.addoption(
        "--prompt-no-cache",
        action="store_true",
        default=False,
        dest="prompt_no_cache",
        help="Bypass SQLite response cache reads for this pytest session.",
    )
    group.addoption(
        "--prompt-cache-dir",
        action="store",
        default=None,
        dest="prompt_cache_dir",
        help="Directory for the SQLite response cache database.",
    )
    group.addoption(
        "--prompt-provider",
        action="store",
        default=None,
        dest="prompt_provider",
        help="Override the LLM provider name (e.g. mock, ollama, openai, anthropic, gemini).",
    )
    group.addoption(
        "--prompt-model",
        action="store",
        default=None,
        dest="prompt_model",
        help="Override the provider/model spec (e.g. ollama:llama3.2, openai:gpt-4o-mini).",
    )
    group.addoption(
        "--prompt-trials",
        action="store",
        type=int,
        default=None,
        dest="prompt_trials",
        help="Override the number of trials globally for prompt tests.",
    )
    group.addoption(
        "--prompt-max-cost",
        action="store",
        type=float,
        default=None,
        dest="prompt_max_cost",
        help="Maximum USD cost cap for the entire pytest session.",
    )
    group.addoption(
        "--prompt-report-json",
        action="store",
        default=None,
        dest="prompt_report_json",
        help="Write a structured RunSummary JSON report to the given path.",
    )


def pytest_configure(config: pytest.Config) -> None:
    """Register custom markers and initialize the session tracker."""
    config.addinivalue_line(
        "markers",
        "prompt_trials(n=1, min_pass=1): run a prompt test N times and pass if >= min_pass pass.",
    )
    config.addinivalue_line(
        "markers",
        "prompt_model(spec): override the provider/model spec for this test.",
    )
    config.addinivalue_line(
        "markers",
        "prompt_matrix(models): parametrize a prompt test across multiple provider/model specs.",
    )
    config.addinivalue_line(
        "markers",
        "prompt_budget(max_usd=...): enforce a per-test USD cost cap.",
    )
    config.addinivalue_line(
        "markers",
        "prompt_no_cache: bypass response cache reads for this test.",
    )
    config.stash[_SESSION_KEY] = _SessionTracker()


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Parametrize tests decorated with ``@pytest.mark.prompt_matrix``."""
    marker = metafunc.definition.get_closest_marker("prompt_matrix")
    if marker is not None:
        specs: list[str] = []
        if marker.args:
            if isinstance(marker.args[0], (list, tuple)):
                specs.extend(str(s) for s in marker.args[0])
            else:
                specs.extend(str(s) for s in marker.args)
        if "models" in marker.kwargs:
            models_kw = marker.kwargs["models"]
            if isinstance(models_kw, (list, tuple)):
                specs.extend(str(s) for s in models_kw)
            else:
                specs.append(str(models_kw))

        if specs and "prompt_runner" in metafunc.fixturenames:
            metafunc.parametrize(
                "prompt_runner",
                specs,
                ids=[s.replace(":", "-") for s in specs],
                indirect=True,
            )
        elif specs:
            metafunc.parametrize(
                "prompt_model_spec",
                specs,
                ids=[s.replace(":", "-") for s in specs],
            )


def _extract_trial_params(item: pytest.Item) -> tuple[int, int]:
    """Resolve ``(n, min_pass)`` from ``@pytest.mark.prompt_trials`` and ``--prompt-trials``."""
    marker = item.get_closest_marker("prompt_trials")
    cli_trials: int | None = item.config.getoption("prompt_trials", default=None)

    n = 1
    min_pass = 1

    if marker is not None:
        if len(marker.args) >= 1:
            n = int(marker.args[0])
        if len(marker.args) >= 2:
            min_pass = int(marker.args[1])
        if "n" in marker.kwargs:
            n = int(marker.kwargs["n"])
        if "min_pass" in marker.kwargs:
            min_pass = int(marker.kwargs["min_pass"])
        elif len(marker.args) < 2 and "min_pass" not in marker.kwargs:
            min_pass = n

    if cli_trials is not None:
        n = max(1, int(cli_trials))
        min_pass = min(min_pass, n) if marker is not None else n

    if n < 1:
        msg = f"prompt_trials requires n >= 1, got {n}."
        raise ValueError(msg)
    if min_pass < 1 or min_pass > n:
        msg = f"prompt_trials requires 1 <= min_pass <= n ({n}), got {min_pass}."
        raise ValueError(msg)

    return n, min_pass


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None, Any, None]:
    """Execute ``@pytest.mark.prompt_trials`` tests N times and record flakiness."""
    n, min_pass = _extract_trial_params(item)
    tracker = _get_tracker(item.config)
    funcargs: dict[str, Any] = getattr(item, "funcargs", {})
    runner: PromptRunner | None = (
        funcargs.get("prompt_runner")
        if isinstance(funcargs.get("prompt_runner"), PromptRunner)
        else None
    )

    if n == 1:
        start = time.perf_counter()
        outcome = yield
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        excinfo = outcome.excinfo
        if excinfo is None or not issubclass(excinfo[0], pytest.skip.Exception):
            passed = excinfo is None
            trial_outcome = TrialOutcome(
                trial_index=0,
                passed=passed,
                assertions=list(runner.assertions) if runner is not None else [],
                error=None if passed else redact_text(str(excinfo[1])),
                cost_usd=runner.total_cost_usd if runner is not None else 0.0,
                latency_ms=(
                    runner.total_latency_ms
                    if (runner is not None and runner.total_latency_ms > 0.0)
                    else elapsed_ms
                ),
                cached=(
                    runner.cache_hits > 0 and runner.cache_misses == 0
                    if runner is not None
                    else False
                ),
                response_preview=(
                    redact_text(runner.last_response.content)[:200]
                    if (runner is not None and runner.last_response is not None)
                    else ""
                ),
            )
            if runner is not None or item.get_closest_marker("prompt_trials") is not None:
                tracker.record_trial(
                    TrialResult(
                        test_id=item.nodeid,
                        total_trials=1,
                        passed_trials=1 if passed else 0,
                        min_pass=1,
                        passed=passed,
                        pass_rate=1.0 if passed else 0.0,
                        outcomes=[trial_outcome],
                        total_cost_usd=trial_outcome.cost_usd,
                        avg_latency_ms=trial_outcome.latency_ms,
                    )
                )
        return

    # Multi-trial execution (n > 1)
    outcomes: list[TrialOutcome] = []
    prev_cost = runner.total_cost_usd if runner is not None else 0.0
    prev_latency = runner.total_latency_ms if runner is not None else 0.0
    prev_assertions_len = len(runner.assertions) if runner is not None else 0

    if runner is not None:
        runner.trial_index = 0

    start0 = time.perf_counter()
    outcome = yield
    elapsed0 = (time.perf_counter() - start0) * 1000.0

    excinfo = outcome.excinfo
    if excinfo is not None and issubclass(
        excinfo[0], (BudgetExceededError, pytest.skip.Exception, KeyboardInterrupt)
    ):
        return

    cost0 = (runner.total_cost_usd - prev_cost) if runner is not None else 0.0
    lat0 = (runner.total_latency_ms - prev_latency) if runner is not None else 0.0
    asserts0 = list(runner.assertions[prev_assertions_len:]) if runner is not None else []
    outcomes.append(
        TrialOutcome(
            trial_index=0,
            passed=excinfo is None,
            assertions=asserts0,
            error=None if excinfo is None else redact_text(str(excinfo[1])),
            cost_usd=max(0.0, cost0),
            latency_ms=lat0 if lat0 > 0.0 else elapsed0,
            response_preview=(
                redact_text(runner.last_response.content)[:200]
                if (runner is not None and runner.last_response is not None)
                else ""
            ),
        )
    )

    for trial_idx in range(1, n):
        if runner is not None:
            runner.trial_index = trial_idx
            prev_cost = runner.total_cost_usd
            prev_latency = runner.total_latency_ms
            prev_assertions_len = len(runner.assertions)

        t_start = time.perf_counter()
        trial_exc: Exception | None = None
        try:
            item.runtest()
        except (BudgetExceededError, pytest.skip.Exception, KeyboardInterrupt):
            raise
        except Exception as exc:
            trial_exc = exc
        t_elapsed = (time.perf_counter() - t_start) * 1000.0

        t_cost = (runner.total_cost_usd - prev_cost) if runner is not None else 0.0
        t_lat = (runner.total_latency_ms - prev_latency) if runner is not None else 0.0
        t_asserts = list(runner.assertions[prev_assertions_len:]) if runner is not None else []
        outcomes.append(
            TrialOutcome(
                trial_index=trial_idx,
                passed=trial_exc is None,
                assertions=t_asserts,
                error=None if trial_exc is None else redact_text(str(trial_exc)),
                cost_usd=max(0.0, t_cost),
                latency_ms=t_lat if t_lat > 0.0 else t_elapsed,
                response_preview=(
                    redact_text(runner.last_response.content)[:200]
                    if (runner is not None and runner.last_response is not None)
                    else ""
                ),
            )
        )

    passed_trials = sum(1 for o in outcomes if o.passed)
    pass_rate = passed_trials / n
    trial_passed = passed_trials >= min_pass
    flakiness = compute_flakiness_score(pass_rate)
    trial_result = TrialResult(
        test_id=item.nodeid,
        total_trials=n,
        passed_trials=passed_trials,
        min_pass=min_pass,
        passed=trial_passed,
        pass_rate=pass_rate,
        outcomes=outcomes,
        total_cost_usd=sum(o.cost_usd for o in outcomes),
        avg_latency_ms=sum(o.latency_ms for o in outcomes) / n,
    )
    tracker.record_trial(trial_result)

    if trial_passed:
        outcome.force_result(None)
    else:
        errors = [
            f"  trial {o.trial_index}: {o.error}" for o in outcomes if not o.passed and o.error
        ]
        detail = "\n".join(errors[:5])
        msg = (
            f"Prompt trials failed for {item.nodeid}: "
            f"{passed_trials}/{n} passed (min_pass={min_pass}, "
            f"pass_rate={pass_rate:.1%}, flakiness={flakiness:.2f})."
        )
        if detail:
            msg = f"{msg}\n{detail}"
        err = PromptAssertionError(msg)
        outcome.force_exception((PromptAssertionError, err, None))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item,
    call: pytest.CallInfo[Any],
) -> Generator[None, Any, None]:
    """Count passed, failed, and skipped test outcomes without mutating ``TestReport``."""
    del call
    outcome = yield
    report: pytest.TestReport = outcome.get_result()
    tracker = _get_tracker(item.config)
    if report.when == "call":
        if report.passed:
            tracker.passed += 1
        elif report.failed:
            tracker.failed += 1
        elif report.skipped:
            tracker.skipped += 1
    elif report.when == "setup" and report.skipped:
        tracker.skipped += 1
    elif report.when == "setup" and report.failed:
        tracker.failed += 1


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Emit structured ``RunSummary`` JSON when ``--prompt-report-json`` is set."""
    del exitstatus
    report_path_opt: str | None = session.config.getoption("prompt_report_json", default=None)
    if not report_path_opt:
        return

    tracker = _get_tracker(session.config)
    summary = tracker.build_summary()
    out_path = Path(report_path_opt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")


def pytest_terminal_summary(
    terminalreporter: Any,
    exitstatus: int,
    config: pytest.Config,
) -> None:
    """Print a concise ``prompt-test`` telemetry summary at the end of pytest runs."""
    del exitstatus
    tracker = _get_tracker(config)
    if not tracker.runners and not tracker.trials:
        return

    summary = tracker.build_summary()
    total_lookups = summary.cache_hits + summary.cache_misses
    hit_rate = (summary.cache_hits / total_lookups * 100.0) if total_lookups > 0 else 0.0
    total_calls = sum(r.calls for r in tracker.runners)
    avg_latency = (
        sum(r.total_latency_ms for r in tracker.runners) / total_calls if total_calls > 0 else 0.0
    )

    terminalreporter.write_sep("=", "prompt-test summary")
    terminalreporter.write_line(
        f"Tests: {summary.passed} passed, {summary.failed} failed, {summary.skipped} skipped"
    )
    terminalreporter.write_line(
        f"Calls: {total_calls} | Cache: {summary.cache_hits}/{total_lookups} "
        f"({hit_rate:.1f}% hit rate)"
    )
    terminalreporter.write_line(
        f"Tokens: {summary.total_tokens} | Cost: ${summary.total_cost_usd:.6f} | "
        f"Avg latency: {avg_latency:.1f}ms"
    )

    multi_trials = [t for t in summary.trials if t.total_trials > 1]
    if multi_trials:
        terminalreporter.write_line("Flakiness (multi-trial tests):")
        for trial in multi_trials:
            flakiness = compute_flakiness_score(trial.pass_rate)
            status = "PASS" if trial.passed else "FAIL"
            terminalreporter.write_line(
                f"  [{status}] {trial.test_id}: {trial.passed_trials}/{trial.total_trials} "
                f"(min_pass={trial.min_pass}, pass_rate={trial.pass_rate:.1%}, "
                f"flakiness={flakiness:.2f})"
            )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def prompt_config(request: pytest.FixtureRequest) -> PromptTestConfig:
    """Resolve ``PromptTestConfig`` from config files, env vars, and CLI flags."""
    cfg = request.config
    overrides: dict[str, Any] = {}

    provider_opt: str | None = cfg.getoption("prompt_provider", default=None)
    model_opt: str | None = cfg.getoption("prompt_model", default=None)
    if provider_opt and model_opt:
        overrides["default_model"] = (
            model_opt if ":" in model_opt else f"{provider_opt}:{model_opt}"
        )
    elif model_opt:
        overrides["default_model"] = model_opt
    elif provider_opt:
        overrides["default_model"] = f"{provider_opt}:default"

    if cfg.getoption("prompt_update_snapshots", default=False):
        overrides["update_snapshots"] = True

    trials_opt: int | None = cfg.getoption("prompt_trials", default=None)
    if trials_opt is not None:
        overrides["default_trials"] = trials_opt

    cache_overrides: dict[str, Any] = {}
    if cfg.getoption("prompt_no_cache", default=False):
        cache_overrides["enabled"] = False
    cache_dir_opt: str | None = cfg.getoption("prompt_cache_dir", default=None)
    if cache_dir_opt is not None:
        cache_overrides["directory"] = Path(cache_dir_opt)
    if cache_overrides:
        overrides["cache"] = cache_overrides

    max_cost_opt: float | None = cfg.getoption("prompt_max_cost", default=None)
    if max_cost_opt is not None:
        overrides["budget"] = {"max_session_usd": max_cost_opt}

    root_path = Path(str(cfg.rootpath))
    return load_config(project_dir=root_path, overrides=overrides)


@pytest.fixture(scope="session")
def prompt_cache(
    prompt_config: PromptTestConfig,
) -> Generator[ResponseCache, None, None]:
    """Provide the session-scoped SQLite ``ResponseCache``."""
    cache = ResponseCache(config=prompt_config.cache)
    try:
        yield cache
    finally:
        cache.close()


@pytest.fixture(scope="session")
def prompt_budget(prompt_config: PromptTestConfig) -> BudgetTracker:
    """Provide the session-scoped ``BudgetTracker``."""
    return BudgetTracker(
        max_session_usd=prompt_config.budget.max_session_usd,
        max_test_usd=prompt_config.budget.max_test_usd,
        warn_at_ratio=prompt_config.budget.warn_at_ratio,
    )


@pytest.fixture(scope="session")
def prompt_provider(
    prompt_config: PromptTestConfig,
) -> Generator[BaseProvider, None, None]:
    """Provide the session-scoped active ``BaseProvider``."""
    provider = _resolve_provider(prompt_config)
    try:
        yield provider
    finally:
        provider.close()


@pytest.fixture(scope="function")
def prompt_snapshots(
    request: pytest.FixtureRequest,
    prompt_config: PromptTestConfig,
) -> SnapshotManager:
    """Provide a ``SnapshotManager`` bound to the current test node ID."""
    return SnapshotManager(
        snapshot_dir=prompt_config.snapshot_dir,
        update=prompt_config.update_snapshots,
        default_test_id=request.node.nodeid,
    )


@pytest.fixture(scope="function")
def prompt_snapshot(prompt_snapshots: SnapshotManager) -> SnapshotManager:
    """Alias for ``prompt_snapshots`` matching ``DESIGN.md`` ergonomics."""
    return prompt_snapshots


@pytest.fixture(scope="function")
def prompt_runner(
    request: pytest.FixtureRequest,
    prompt_config: PromptTestConfig,
    prompt_provider: BaseProvider,
    prompt_cache: ResponseCache,
    prompt_snapshots: SnapshotManager,
    prompt_budget: BudgetTracker,
) -> Generator[PromptRunner, None, None]:
    """Provide a per-test ``PromptRunner`` wired to cache, provider, snapshots, and budget."""
    model_marker = request.node.get_closest_marker("prompt_model")
    matrix_spec: str | None = (
        str(request.param) if hasattr(request, "param") and request.param else None
    )
    override_provider: BaseProvider | None = None
    active_provider = prompt_provider
    effective_config = prompt_config

    spec: str | None = None
    if matrix_spec:
        spec = matrix_spec
    elif model_marker is not None and model_marker.args:
        spec = str(model_marker.args[0])

    if spec is not None:
        effective_config = prompt_config.model_copy(update={"default_model": spec})
        override_provider = _resolve_provider(effective_config, model_spec=spec)
        active_provider = override_provider

    no_cache_marker = request.node.get_closest_marker("prompt_no_cache")
    use_cache = effective_config.cache.enabled and (no_cache_marker is None)

    budget_marker = request.node.get_closest_marker("prompt_budget")
    test_budget_usd: float | None = None
    if budget_marker is not None:
        if "max_usd" in budget_marker.kwargs:
            test_budget_usd = float(budget_marker.kwargs["max_usd"])
        elif budget_marker.args:
            test_budget_usd = float(budget_marker.args[0])

    runner = PromptRunner(
        provider=active_provider,
        cache=prompt_cache if use_cache else None,
        config=effective_config,
        snapshots=prompt_snapshots,
        budget=prompt_budget,
        use_cache=use_cache,
        test_id=request.node.nodeid,
        test_budget_usd=test_budget_usd,
    )
    _get_tracker(request.config).record_runner(runner)

    try:
        yield runner
    finally:
        if override_provider is not None:
            override_provider.close()
