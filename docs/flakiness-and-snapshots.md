# Flakiness & Snapshots

LLMs are stochastic. A single test run can hide a 30% regression or falsely fail on a 1-in-20 phrasing variation. `prompt-test` handles both with **multi-trial pass@k evaluation** and **semantic golden snapshots**.

## Multi-Trial Flakiness Testing

Decorate any pytest function with `@pytest.mark.prompt_trials(n=5, min_pass=4)`:

```python
import pytest


@pytest.mark.prompt_trials(n=5, min_pass=4)
def test_support_cancellation_tone(prompt_runner):
    result = prompt_runner.run(
        "Please cancel my subscription.",
        temperature=0.4,
    )
    result.assert_contains("cancel", case_sensitive=False).assert_not_toxic()
```

### How It Works

1. The `pytest11` plugin executes the test `n` times.
2. For trials with `trial_index > 0`, `PromptRunner` bypasses cache reads so every trial genuinely exercises model variability.
3. The test **passes** if `passed_trials >= min_pass`.
4. `prompt-test` computes a normalized **flakiness score** in `[0.0, 1.0]`:

$$\text{flakiness} = 1.0 - |2 \cdot \text{pass\_rate} - 1.0|$$

- `0.0` = completely stable (either 100% pass or 100% fail)
- `0.4` = 4/5 (80%) or 1/5 (20%) pass rate
- `1.0` = maximum instability (50/50 split)

You can also override trial counts globally from the CLI:

```bash
pytest --prompt-trials 10
```

Or invoke `TrialRunner` directly in Python scripts:

```python
from prompt_test.flakiness import TrialRunner

runner = TrialRunner(n=10, min_pass=8, test_id="cancellation_stability")
trial_result = runner.run(my_trial_fn)
print(trial_result.pass_rate, trial_result.flakiness_score)
```

## Semantic Golden Snapshots

Exact string snapshots break whenever an LLM rewords a sentence. `prompt-test` compares responses **semantically** against golden snapshots stored in `.prompt_test_snapshots/`:

```python
def test_enterprise_sla_answer(prompt_runner):
    result = prompt_runner.run(
        "What uptime SLA is included in the Annual Enterprise plan?",
        temperature=0.0,
    )
    result.assert_snapshot(threshold=0.80)
```

### Updating Baselines

When you intentionally change a prompt or upgrade to a new model, refresh golden snapshots with:

```bash
pytest --update-snapshots
```

### Snapshot Safety Guarantees

- **Secret redaction**: All snapshot content and metadata pass through `prompt_test.security.redact_text` and `redact_data` before being written to disk.
- **Path-traversal protection**: Test IDs are sanitized and hashed (`<slug>__<sha256[:12]>.json`) and verified to remain inside `snapshot_dir`.
- **Atomic writes**: Snapshots are written via temporary files + atomic `os.replace` so concurrent workers never leave half-written JSON.
