# Benchmarks

All numbers below were measured locally using [`benchmarks/run_benchmarks.py`](https://github.com/azidovex/prompt-test/blob/main/benchmarks/run_benchmarks.py) and recorded verbatim in [`benchmarks/results.json`](https://github.com/azidovex/prompt-test/blob/main/benchmarks/results.json).

**Test environment**: `prompt-test 0.1.0`, Python `3.12.16`, `Linux-7.0.0-48-generic-x86_64-with-glibc2.43`.

## 1. SQLite Response Cache Speedup

We ran 40 distinct prompts through `PromptRunner` backed by `ResponseCache` (SQLite WAL mode with full secret redaction and Pydantic serialization) against a `MockProvider` configured with a conservative **50 ms** simulated LLM latency:

| Metric | Cold Run (Cache Misses) | Warm Run (SQLite WAL Hits) |
| --- | --- | --- |
| Prompts executed | 40 | 40 |
| Total elapsed time | **2,582.93 ms** | **173.93 ms** |
| Average latency / prompt | 64.57 ms | **4.348 ms** (`p50: 3.264 ms`) |
| Cache hit rate | 0.0% (40 misses) | **100.0%** (40 hits) |
| Throughput | 15.5 prompts/s | **230.0 prompts/s** |
| **Speedup** | 1.0× | **14.9×** |

!!! tip "Real-world cloud LLM speedup"
    With typical cloud LLM latencies of 500 ms – 2,000 ms per call, warm SQLite cache hits at **4.3 ms/prompt** translate to **100× – 400×** faster iteration loops and **$0.00** repeat API spend.

### Raw SQLite `cache.get()` Throughput

Over 1,000 consecutive lookups against the populated SQLite WAL database:

- **Throughput**: **523.0 ops/sec**
- **Median (`p50`)**: **1.7263 ms**
- **95th percentile (`p95`)**: **3.3348 ms**
- **Database size (40 entries)**: ~1.1 MB (including WAL/SHM pre-allocation)

## 2. Flakiness Detection Accuracy (`TrialRunner`)

### Controlled Failure Rates (`n = 20`, `min_pass = 16`)

Across 6 controlled pass rates, `TrialRunner` matched expected `pass_rate` and `flakiness_score` with **100% exactness (6/6)**:

| True Pass Rate | Measured Pass Rate | Expected Flakiness | Measured Flakiness | Gate (`min_pass=16`) |
| --- | --- | --- | --- | --- |
| 0.0% | 0.0% | 0.00 | 0.00 | FAIL |
| 10.0% | 10.0% | 0.20 | 0.20 | FAIL |
| 20.0% | 20.0% | 0.40 | 0.40 | FAIL |
| 50.0% | 50.0% | 1.00 | 1.00 | FAIL |
| 80.0% | 80.0% | 0.40 | 0.40 | PASS |
| 100.0% | 100.0% | 0.00 | 0.00 | PASS |

### Monte Carlo Gate Sensitivity (200 Suites, `n = 10`, `min_pass = 8`)

Simulating 200 independent CI runs (seeded RNG):

- **Stable prompt (95% true pass rate)**: **99.5%** suite pass rate (0.5% false alarm rate).
- **Degraded prompt (50% true pass rate)**: **96.0%** regressions caught before merge.

## Reproducing Locally

```bash
uv run python benchmarks/run_benchmarks.py
```
