"""Reproducible local benchmarks for ``prompt-test``.

Measures real, unfabricated performance and accuracy metrics:
1. SQLite response cache speedup (cold simulated LLM latency vs warm SQLite cache hits)
   and raw SQLite cache read throughput.
2. Flakiness detection accuracy using ``TrialRunner`` across controlled failure rates
   and Monte Carlo gate sensitivity (stable vs. degraded prompt).

Usage:
    uv run python benchmarks/run_benchmarks.py
"""

from __future__ import annotations

import json
import platform
import random
import statistics
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from prompt_test import __version__
from prompt_test.cache import ResponseCache
from prompt_test.flakiness import TrialRunner, compute_flakiness_score
from prompt_test.providers.mock import MockProvider
from prompt_test.runner import PromptRunner


def benchmark_sqlite_cache(
    *,
    num_prompts: int = 40,
    simulated_llm_latency_ms: float = 50.0,
    raw_reads: int = 1000,
) -> dict[str, Any]:
    """Measure cold vs. warm SQLite cache latency, hit rate, speedup, and throughput."""
    prompts = [f"Summarize quarterly metrics for region #{idx}" for idx in range(num_prompts)]
    provider = MockProvider(
        default_model="mock:bench",
        default_response="Quarterly metrics increased by 12% across all core segments.",
        latency_ms=simulated_llm_latency_ms,
        simulate_delay=True,
    )

    with tempfile.TemporaryDirectory(prefix="prompt_test_bench_") as tmp_dir:
        cache_path = Path(tmp_dir) / "cache.sqlite"
        with ResponseCache(path=cache_path) as cache:
            runner = PromptRunner(provider=provider, cache=cache, use_cache=True)

            # Cold pass: all misses against simulated LLM latency
            keys: list[str] = []
            cold_start = time.perf_counter()
            for prompt in prompts:
                cold_res = runner.run(prompt, temperature=0.0)
                keys.append(cold_res.request.cache_key())
            cold_total_ms = (time.perf_counter() - cold_start) * 1000.0
            cold_stats = cache.stats()

            # Warm pass: all hits served directly from SQLite WAL cache
            warm_latencies_ms: list[float] = []
            warm_start = time.perf_counter()
            for prompt in prompts:
                t0 = time.perf_counter()
                res = runner.run(prompt, temperature=0.0)
                warm_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                if not res.cached:
                    msg = "Expected warm pass to hit SQLite cache."
                    raise RuntimeError(msg)
            warm_total_ms = (time.perf_counter() - warm_start) * 1000.0
            warm_stats = cache.stats()

            # Raw SQLite cache.get() throughput over pre-populated keys
            raw_latencies_ms: list[float] = []
            raw_start = time.perf_counter()
            for idx in range(raw_reads):
                key = keys[idx % len(keys)]
                t0 = time.perf_counter()
                hit = cache.get(key)
                raw_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                if hit is None:
                    msg = f"Expected cache hit for key {key}"
                    raise RuntimeError(msg)
            raw_total_s = time.perf_counter() - raw_start
            sorted_raw = sorted(raw_latencies_ms)
            p50_ms = statistics.median(sorted_raw)
            p95_ms = sorted_raw[int(0.95 * len(sorted_raw))]

            return {
                "num_prompts": num_prompts,
                "simulated_llm_latency_ms": simulated_llm_latency_ms,
                "cold_total_ms": round(cold_total_ms, 2),
                "cold_avg_ms_per_prompt": round(cold_total_ms / num_prompts, 2),
                "cold_cache_misses": cold_stats.misses,
                "warm_total_ms": round(warm_total_ms, 2),
                "warm_avg_ms_per_prompt": round(warm_total_ms / num_prompts, 3),
                "warm_p50_ms": round(statistics.median(warm_latencies_ms), 3),
                "warm_cache_hits": warm_stats.hits,
                "warm_hit_rate": round(warm_stats.hits / num_prompts, 4),
                "speedup_factor": round(cold_total_ms / warm_total_ms, 1),
                "warm_runner_ops_per_sec": round(num_prompts / (warm_total_ms / 1000.0), 1),
                "raw_cache_reads": raw_reads,
                "raw_cache_get_ops_per_sec": round(raw_reads / raw_total_s, 1),
                "raw_cache_get_p50_ms": round(p50_ms, 4),
                "raw_cache_get_p95_ms": round(p95_ms, 4),
                "db_size_bytes": warm_stats.size_bytes,
            }


def benchmark_flakiness_detection() -> dict[str, Any]:
    """Measure TrialRunner flakiness scoring accuracy and gate sensitivity."""
    controlled_cases: list[dict[str, Any]] = []
    n_trials = 20
    # Exact controlled pass counts out of 20: 0%, 10%, 20%, 50%, 80%, 100%
    for expected_passes in (0, 2, 4, 10, 16, 20):
        expected_pass_rate = expected_passes / n_trials
        expected_flakiness = compute_flakiness_score(expected_pass_rate)

        def _make_trial(passes: int) -> Any:
            def _fn(trial_index: int) -> bool:
                return trial_index < passes

            return _fn

        runner = TrialRunner(
            n=n_trials,
            min_pass=16,
            test_id=f"controlled_{expected_passes}_of_{n_trials}",
        )
        result = runner.run(_make_trial(expected_passes))
        controlled_cases.append(
            {
                "expected_pass_rate": round(expected_pass_rate, 4),
                "measured_pass_rate": round(result.pass_rate, 4),
                "expected_flakiness": round(expected_flakiness, 4),
                "measured_flakiness": round(result.flakiness_score, 4),
                "exact_match": (
                    result.pass_rate == expected_pass_rate
                    and abs(result.flakiness_score - expected_flakiness) < 1e-9
                ),
                "gate_passed_at_min_16": result.passed,
            }
        )

    # Monte Carlo gate evaluation: n=10, min_pass=8 across 200 seeded suites
    rng = random.Random(20261217)
    monte_carlo_suites = 200
    stable_passes = 0
    degraded_caught = 0

    for suite_idx in range(monte_carlo_suites):
        stable_runner = TrialRunner(n=10, min_pass=8, test_id=f"stable_{suite_idx}")
        stable_res = stable_runner.run(lambda _i: rng.random() < 0.95)
        if stable_res.passed:
            stable_passes += 1

        degraded_runner = TrialRunner(n=10, min_pass=8, test_id=f"degraded_{suite_idx}")
        degraded_res = degraded_runner.run(lambda _i: rng.random() < 0.50)
        if not degraded_res.passed:
            degraded_caught += 1

    return {
        "controlled_trials_n": n_trials,
        "controlled_all_exact": all(c["exact_match"] for c in controlled_cases),
        "controlled_cases": controlled_cases,
        "monte_carlo": {
            "suites": monte_carlo_suites,
            "n_trials": 10,
            "min_pass": 8,
            "stable_prompt_true_pass_rate": 0.95,
            "stable_suite_pass_rate": round(stable_passes / monte_carlo_suites, 4),
            "degraded_prompt_true_pass_rate": 0.50,
            "degraded_regression_caught_rate": round(degraded_caught / monte_carlo_suites, 4),
        },
    }


def main() -> None:
    """Run all benchmarks and write JSON results to ``benchmarks/results.json``."""
    results = {
        "prompt_test_version": __version__,
        "measured_at_utc": datetime.now(UTC).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "sqlite_cache": benchmark_sqlite_cache(),
        "flakiness_detection": benchmark_flakiness_detection(),
    }

    output_path = Path(__file__).resolve().parent / "results.json"
    output_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"\nSaved benchmark results to {output_path}")


if __name__ == "__main__":
    main()
