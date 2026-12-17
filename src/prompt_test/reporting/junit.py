"""CI-ready JUnit XML report generator for ``prompt-test``.

Produces standard ``<testsuites>/<testsuite>/<testcase>`` XML with
``<properties>`` for flakiness, latency, cost, and token metrics, and
``<failure>`` elements for failed prompt tests. All strings are redacted via
:mod:`prompt_test.security` and sanitized for XML 1.0 compliance.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import cast

from prompt_test.diff import flakiness_score
from prompt_test.security import redact_data, redact_text
from prompt_test.types import RunSummary, TrialResult

# XML 1.0 forbids C0 control characters except TAB (0x09), LF (0x0A), and CR (0x0D).
_XML_ILLEGAL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _clean_xml(text: str) -> str:
    """Redact secrets and remove illegal XML 1.0 control characters."""
    return _XML_ILLEGAL_RE.sub("", redact_text(text))


def _split_test_id(test_id: str) -> tuple[str, str]:
    """Split a pytest node ID like ``tests/test_a.py::TestCls::test_fn`` into (classname, name)."""
    safe_id = _clean_xml(test_id)
    if "::" in safe_id:
        parts = safe_id.split("::")
        classname = ".".join(parts[:-1]).replace("/", ".").removesuffix(".py")
        return classname or "prompt_test", parts[-1]
    return "prompt_test", safe_id


def _build_failure_details(trial: TrialResult) -> tuple[str, str]:
    """Build ``(short_message, detail_body)`` for a failed :class:`TrialResult`."""
    short = (
        f"Passed {trial.passed_trials}/{trial.total_trials} trials "
        f"(min_pass={trial.min_pass}, pass_rate={trial.pass_rate * 100:.1f}%)"
    )
    lines: list[str] = [short]
    for outcome in trial.outcomes:
        if outcome.passed:
            continue
        lines.append(f"Trial #{outcome.trial_index + 1}: FAILED ({outcome.latency_ms:.1f} ms)")
        if outcome.error:
            lines.append(f"  Error: {_clean_xml(outcome.error)}")
        for assertion in outcome.assertions:
            if not assertion.passed:
                msg = f": {_clean_xml(assertion.message)}" if assertion.message else ""
                lines.append(f"  Assertion {_clean_xml(assertion.name)} failed{msg}")
    return _clean_xml(short), _clean_xml("\n".join(lines))


def _add_property(parent: ET.Element, name: str, value: str) -> None:
    ET.SubElement(parent, "property", attrib={"name": _clean_xml(name), "value": _clean_xml(value)})


def render_junit_xml(
    summary: RunSummary,
    *,
    suite_name: str = "prompt-test",
) -> str:
    """Render *summary* as a redacted, CI-ready JUnit XML string."""
    safe_summary = cast(RunSummary, redact_data(summary))

    total_tests = (
        safe_summary.total_tests if safe_summary.total_tests > 0 else len(safe_summary.trials)
    )
    failures = (
        safe_summary.failed
        if safe_summary.total_tests > 0
        else sum(1 for t in safe_summary.trials if not t.passed)
    )
    total_time_s = sum(t.avg_latency_ms * t.total_trials for t in safe_summary.trials) / 1000.0
    if safe_summary.finished_at is not None:
        elapsed = (safe_summary.finished_at - safe_summary.started_at).total_seconds()
        if elapsed > 0:
            total_time_s = elapsed

    root = ET.Element("testsuites")
    suite = ET.SubElement(
        root,
        "testsuite",
        attrib={
            "name": _clean_xml(suite_name),
            "tests": str(total_tests),
            "failures": str(failures),
            "errors": "0",
            "skipped": str(safe_summary.skipped),
            "time": f"{total_time_s:.6f}",
            "timestamp": _clean_xml(safe_summary.started_at.isoformat()),
        },
    )

    cache_total = safe_summary.cache_hits + safe_summary.cache_misses
    cache_rate = (safe_summary.cache_hits / cache_total) if cache_total > 0 else 0.0
    suite_props = ET.SubElement(suite, "properties")
    _add_property(suite_props, "run_id", safe_summary.run_id)
    _add_property(suite_props, "total_cost_usd", f"{safe_summary.total_cost_usd:.6f}")
    _add_property(suite_props, "total_tokens", str(safe_summary.total_tokens))
    _add_property(suite_props, "cache_hits", str(safe_summary.cache_hits))
    _add_property(suite_props, "cache_misses", str(safe_summary.cache_misses))
    _add_property(suite_props, "cache_hit_rate", f"{cache_rate:.4f}")

    for trial in safe_summary.trials:
        classname, name = _split_test_id(trial.test_id)
        case_time_s = (trial.avg_latency_ms * trial.total_trials) / 1000.0
        testcase = ET.SubElement(
            suite,
            "testcase",
            attrib={
                "classname": classname,
                "name": name,
                "time": f"{case_time_s:.6f}",
            },
        )
        props = ET.SubElement(testcase, "properties")
        _add_property(props, "flakiness_score", f"{flakiness_score(trial.pass_rate):.4f}")
        _add_property(props, "pass_rate", f"{trial.pass_rate:.4f}")
        _add_property(props, "passed_trials", str(trial.passed_trials))
        _add_property(props, "total_trials", str(trial.total_trials))
        _add_property(props, "min_pass", str(trial.min_pass))
        _add_property(props, "avg_latency_ms", f"{trial.avg_latency_ms:.3f}")
        _add_property(props, "total_cost_usd", f"{trial.total_cost_usd:.6f}")

        if not trial.passed:
            short_msg, body = _build_failure_details(trial)
            failure = ET.SubElement(
                testcase,
                "failure",
                attrib={"message": short_msg, "type": "PromptAssertionError"},
            )
            failure.text = body

    ET.indent(root, space="  ")
    xml_body = ET.tostring(root, encoding="unicode", xml_declaration=True)
    return xml_body + "\n"


def write_junit_xml(
    summary: RunSummary,
    output_path: Path | str,
    *,
    suite_name: str = "prompt-test",
) -> Path:
    """Write a JUnit XML report for *summary* to *output_path*."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(render_junit_xml(summary, suite_name=suite_name), encoding="utf-8")
    return dest
