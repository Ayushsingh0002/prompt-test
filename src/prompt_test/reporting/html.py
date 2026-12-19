"""Standalone self-contained HTML report generator for ``prompt-test``.

Security guarantees:
- Zero external CDN dependencies (all CSS is embedded inline).
- Every model payload is recursively redacted via :func:`redact_data` and every
  rendered string passes through :func:`redact_text` and :func:`html.escape`
  (with ``quote=True``) so neither secrets nor XSS payloads can leak.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import cast

from prompt_test.diff import flakiness_score
from prompt_test.security import redact_data, redact_text
from prompt_test.types import AssertionResult, RunSummary, TrialOutcome, TrialResult

_CSS = """
:root {
  --bg: #f8fafc;
  --surface: #ffffff;
  --surface-alt: #f1f5f9;
  --text: #0f172a;
  --muted: #475569;
  --border: #e2e8f0;
  --pass-bg: #dcfce7;
  --pass-fg: #166534;
  --fail-bg: #fee2e2;
  --fail-fg: #991b1b;
  --flaky-bg: #fef9c3;
  --flaky-fg: #854d0e;
  --accent: #2563eb;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0b1120;
    --surface: #111827;
    --surface-alt: #1e293b;
    --text: #f8fafc;
    --muted: #94a3b8;
    --border: #334155;
    --pass-bg: #14532d;
    --pass-fg: #bbf7d0;
    --fail-bg: #7f1d1d;
    --fail-fg: #fecaca;
    --flaky-bg: #713f12;
    --flaky-fg: #fef08a;
    --accent: #60a5fa;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0;
  padding: 2rem 1.5rem;
  font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.5;
}
.container { max-width: 1200px; margin: 0 auto; }
header {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: baseline;
  gap: 0.75rem;
  margin-bottom: 1.5rem;
  border-bottom: 1px solid var(--border);
  padding-bottom: 1rem;
}
header h1 { margin: 0; font-size: 1.5rem; }
.meta { color: var(--muted); font-size: 0.875rem; }
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
  gap: 1rem;
  margin-bottom: 2rem;
}
.kpi-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 0.75rem;
  padding: 1rem 1.25rem;
}
.kpi-label {
  font-size: 0.75rem;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--muted);
}
.kpi-value { font-size: 1.5rem; font-weight: 700; margin-top: 0.25rem; }
.kpi-sub { font-size: 0.8rem; color: var(--muted); margin-top: 0.2rem; }
section { margin-bottom: 2rem; }
section h2 { font-size: 1.15rem; margin: 0 0 0.75rem 0; }
.table-wrap {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 0.75rem;
  overflow-x: auto;
}
table { width: 100%; border-collapse: collapse; font-size: 0.9rem; }
th, td {
  padding: 0.75rem 1rem;
  text-align: left;
  border-bottom: 1px solid var(--border);
  vertical-align: top;
}
th {
  background: var(--surface-alt);
  font-weight: 600;
  font-size: 0.8rem;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--muted);
}
tr:last-child td { border-bottom: none; }
.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.badge {
  display: inline-block;
  padding: 0.15rem 0.55rem;
  border-radius: 9999px;
  font-size: 0.75rem;
  font-weight: 700;
  white-space: nowrap;
}
.badge-pass { background: var(--pass-bg); color: var(--pass-fg); }
.badge-fail { background: var(--fail-bg); color: var(--fail-fg); }
.badge-flaky { background: var(--flaky-bg); color: var(--flaky-fg); }
.mono {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 0.85em;
}
details { margin-top: 0.4rem; }
summary { cursor: pointer; color: var(--accent); font-size: 0.82rem; }
.trial-list { margin: 0.5rem 0 0 0; padding: 0; list-style: none; }
.trial-item {
  background: var(--surface-alt);
  border: 1px solid var(--border);
  border-radius: 0.5rem;
  padding: 0.6rem 0.75rem;
  margin-bottom: 0.5rem;
  font-size: 0.82rem;
}
.assertion-list { margin: 0.35rem 0 0 1rem; padding: 0; }
.assertion-list li { margin-bottom: 0.2rem; }
.preview {
  margin-top: 0.35rem;
  padding: 0.4rem 0.6rem;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 0.35rem;
  white-space: pre-wrap;
  word-break: break-word;
  max-height: 8rem;
  overflow-y: auto;
}
.filter-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 0.75rem;
  align-items: center;
  margin-bottom: 1rem;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 0.75rem;
  padding: 0.75rem 1rem;
}
.filter-group {
  display: flex;
  align-items: center;
  gap: 0.4rem;
  font-size: 0.85rem;
}
.filter-group label {
  color: var(--muted);
  font-weight: 600;
}
.filter-input, .filter-select {
  background: var(--surface-alt);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 0.375rem;
  padding: 0.35rem 0.6rem;
  font-size: 0.85rem;
  outline: none;
}
.filter-input:focus, .filter-select:focus {
  border-color: var(--accent);
}
footer { text-align: center; color: var(--muted); font-size: 0.8rem; margin-top: 2rem; }
"""

_JS = """
(function() {
  function applyFilters() {
    var searchInput = document.getElementById('filter-search');
    var statusSelect = document.getElementById('filter-status');
    var flakinessInput = document.getElementById('filter-flakiness');

    var searchVal = (searchInput ? searchInput.value : '').toLowerCase();
    var statusVal = statusSelect ? statusSelect.value : 'all';
    var minFlakiness = flakinessInput ? parseFloat(flakinessInput.value) || 0.0 : 0.0;

    var tbody = document.getElementById('test-results-body');
    if (!tbody) return;
    var rows = tbody.querySelectorAll('tr');
    rows.forEach(function(row) {
      var name = (row.getAttribute('data-test-name') || '').toLowerCase();
      var status = row.getAttribute('data-status') || '';
      var flakiness = parseFloat(row.getAttribute('data-flakiness')) || 0.0;

      var isPass = status === 'pass' || status === 'flaky-pass';
      var isFail = status === 'fail' || status === 'flaky-fail';
      var matchesSearch = !searchVal || name.indexOf(searchVal) !== -1;
      var matchesStatus = statusVal === 'all' ||
                          (statusVal === 'pass' && isPass) ||
                          (statusVal === 'fail' && isFail) ||
                          (statusVal === 'flaky' && status.indexOf('flaky') !== -1);
      var matchesFlakiness = flakiness >= minFlakiness;

      if (matchesSearch && matchesStatus && matchesFlakiness) {
        row.style.display = '';
      } else {
        row.style.display = 'none';
      }
    });
  }

  document.addEventListener('DOMContentLoaded', function() {
    var searchInput = document.getElementById('filter-search');
    var statusSelect = document.getElementById('filter-status');
    var flakinessInput = document.getElementById('filter-flakiness');
    if (searchInput) searchInput.addEventListener('input', applyFilters);
    if (statusSelect) statusSelect.addEventListener('change', applyFilters);
    if (flakinessInput) flakinessInput.addEventListener('input', applyFilters);
  });
})();
"""


def _esc(text: str) -> str:
    """Redact secrets and escape all HTML special characters (including quotes)."""
    return html.escape(redact_text(text), quote=True)


def _render_assertion(assertion: AssertionResult) -> str:
    badge_cls = "badge-pass" if assertion.passed else "badge-fail"
    badge_lbl = "PASS" if assertion.passed else "FAIL"
    score_part = ""
    if assertion.score is not None:
        if assertion.threshold is not None:
            score_part = f" (score={assertion.score:.3f}, threshold={assertion.threshold:.3f})"
        else:
            score_part = f" (score={assertion.score:.3f})"
    msg_part = f": {_esc(assertion.message)}" if assertion.message else ""
    return (
        f'<li><span class="badge {badge_cls}">{badge_lbl}</span> '
        f'<span class="mono">{_esc(assertion.name)}</span>{_esc(score_part)}{msg_part}</li>'
    )


def _render_outcome(outcome: TrialOutcome) -> str:
    badge_cls = "badge-pass" if outcome.passed else "badge-fail"
    badge_lbl = "PASS" if outcome.passed else "FAIL"
    cache_lbl = "cached" if outcome.cached else "live"
    parts: list[str] = [
        '<li class="trial-item">',
        (
            f'<span class="badge {badge_cls}">Trial #{outcome.trial_index + 1}: {badge_lbl}</span> '
            f'<span class="meta">{outcome.latency_ms:.1f} ms · ${outcome.cost_usd:.4f} · '
            f"{cache_lbl}</span>"
        ),
    ]
    if outcome.error:
        parts.append(f'<div class="mono">Error: {_esc(outcome.error)}</div>')
    if outcome.assertions:
        items = "".join(_render_assertion(a) for a in outcome.assertions)
        parts.append(f'<ul class="assertion-list">{items}</ul>')
    if outcome.response_preview:
        parts.append(f'<div class="preview mono">{_esc(outcome.response_preview)}</div>')
    parts.append("</li>")
    return "".join(parts)


def _render_trial_row(trial: TrialResult) -> str:
    score = flakiness_score(trial.pass_rate)
    is_flaky = 0.0 < trial.pass_rate < 1.0
    if trial.passed and is_flaky:
        badge_cls, badge_lbl, status_attr = "badge-flaky", "FLAKY PASS", "flaky-pass"
    elif trial.passed:
        badge_cls, badge_lbl, status_attr = "badge-pass", "PASS", "pass"
    elif is_flaky:
        badge_cls, badge_lbl, status_attr = "badge-fail", "FLAKY FAIL", "flaky-fail"
    else:
        badge_cls, badge_lbl, status_attr = "badge-fail", "FAIL", "fail"

    details_html = ""
    if trial.outcomes:
        outcomes_html = "".join(_render_outcome(o) for o in trial.outcomes)
        details_html = (
            f"<details><summary>Details ({len(trial.outcomes)} trial(s))</summary>"
            f'<ul class="trial-list">{outcomes_html}</ul></details>'
        )

    return (
        f'<tr data-test-name="{_esc(trial.test_id)}" '
        f'data-status="{status_attr}" '
        f'data-flakiness="{score:.2f}">'
        f'<td><div class="mono">{_esc(trial.test_id)}</div>{details_html}</td>'
        f'<td><span class="badge {badge_cls}">{badge_lbl}</span></td>'
        f'<td class="num">{trial.passed_trials}/{trial.total_trials} '
        f"({trial.pass_rate * 100:.0f}%)</td>"
        f'<td class="num">{score:.2f}</td>'
        f'<td class="num">{trial.avg_latency_ms:.1f} ms</td>'
        f'<td class="num">${trial.total_cost_usd:.4f}</td>'
        "</tr>"
    )


def render_html_report(
    summary: RunSummary,
    *,
    title: str = "prompt-test Report",
) -> str:
    """Render *summary* as a standalone, redacted, XSS-safe HTML5 report."""
    safe_summary = cast(RunSummary, redact_data(summary))

    total_tests = (
        safe_summary.total_tests if safe_summary.total_tests > 0 else len(safe_summary.trials)
    )
    passed = (
        safe_summary.passed
        if safe_summary.total_tests > 0
        else sum(1 for t in safe_summary.trials if t.passed)
    )
    failed = (
        safe_summary.failed
        if safe_summary.total_tests > 0
        else sum(1 for t in safe_summary.trials if not t.passed)
    )
    pass_rate = (passed / total_tests * 100.0) if total_tests > 0 else 100.0
    flaky_count = sum(1 for t in safe_summary.trials if 0.0 < t.pass_rate < 1.0)
    avg_latency = (
        sum(t.avg_latency_ms for t in safe_summary.trials) / len(safe_summary.trials)
        if safe_summary.trials
        else 0.0
    )
    cache_total = safe_summary.cache_hits + safe_summary.cache_misses
    cache_rate = (safe_summary.cache_hits / cache_total * 100.0) if cache_total > 0 else 0.0

    started_str = safe_summary.started_at.isoformat()
    duration_str = ""
    if safe_summary.finished_at is not None:
        elapsed = max(0.0, (safe_summary.finished_at - safe_summary.started_at).total_seconds())
        duration_str = f" · Duration: {elapsed:.2f}s"

    trial_rows = (
        "".join(_render_trial_row(t) for t in safe_summary.trials)
        if safe_summary.trials
        else '<tr><td colspan="6" class="meta">No test trials recorded.</td></tr>'
    )

    provider_section = ""
    if safe_summary.provider_breakdown:
        prov_rows = "".join(
            "<tr>"
            f'<td class="mono">{_esc(name)}</td>'
            f'<td class="num">{stats.calls}</td>'
            f'<td class="num">{stats.cache_hits}</td>'
            f'<td class="num">{stats.prompt_tokens:,}</td>'
            f'<td class="num">{stats.completion_tokens:,}</td>'
            f'<td class="num">{stats.avg_latency_ms:.1f} ms</td>'
            f'<td class="num">${stats.total_cost_usd:.4f}</td>'
            "</tr>"
            for name, stats in sorted(safe_summary.provider_breakdown.items())
        )
        provider_section = (
            "<section>"
            "<h2>Provider Breakdown</h2>"
            '<div class="table-wrap"><table>'
            "<thead><tr>"
            "<th>Provider</th><th class='num'>Calls</th><th class='num'>Cache Hits</th>"
            "<th class='num'>Prompt Tokens</th><th class='num'>Completion Tokens</th>"
            "<th class='num'>Avg Latency</th><th class='num'>Cost</th>"
            "</tr></thead>"
            f"<tbody>{prov_rows}</tbody>"
            "</table></div>"
            "</section>"
        )

    safe_title = _esc(title)
    safe_run_id = _esc(safe_summary.run_id)
    safe_started = _esc(started_str)
    safe_duration = _esc(duration_str)

    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"  <title>{safe_title}</title>\n"
        f"  <style>{_CSS}</style>\n"
        "</head>\n"
        "<body>\n"
        '  <div class="container">\n'
        "    <header>\n"
        f"      <h1>{safe_title}</h1>\n"
        f'      <div class="meta">Run ID: <span class="mono">{safe_run_id}</span> · '
        f"Started: {safe_started}{safe_duration}</div>\n"
        "    </header>\n"
        '    <div class="kpi-grid">\n'
        '      <div class="kpi-card">\n'
        '        <div class="kpi-label">Pass Rate</div>\n'
        f'        <div class="kpi-value">{pass_rate:.1f}%</div>\n'
        f'        <div class="kpi-sub">{passed} passed · {failed} failed · '
        f"{safe_summary.skipped} skipped</div>\n"
        "      </div>\n"
        '      <div class="kpi-card">\n'
        '        <div class="kpi-label">Flakiness</div>\n'
        f'        <div class="kpi-value">{flaky_count}</div>\n'
        '        <div class="kpi-sub">flaky test(s)</div>\n'
        "      </div>\n"
        '      <div class="kpi-card">\n'
        '        <div class="kpi-label">Cache Hit Rate</div>\n'
        f'        <div class="kpi-value">{cache_rate:.1f}%</div>\n'
        f'        <div class="kpi-sub">{safe_summary.cache_hits}/{cache_total} hits</div>\n'
        "      </div>\n"
        '      <div class="kpi-card">\n'
        '        <div class="kpi-label">Avg Latency</div>\n'
        f'        <div class="kpi-value">{avg_latency:.1f} ms</div>\n'
        f'        <div class="kpi-sub">{len(safe_summary.trials)} test(s)</div>\n'
        "      </div>\n"
        '      <div class="kpi-card">\n'
        '        <div class="kpi-label">Total Tokens</div>\n'
        f'        <div class="kpi-value">{safe_summary.total_tokens:,}</div>\n'
        '        <div class="kpi-sub">prompt + completion</div>\n'
        "      </div>\n"
        '      <div class="kpi-card">\n'
        '        <div class="kpi-label">Total Cost</div>\n'
        f'        <div class="kpi-value">${safe_summary.total_cost_usd:.4f}</div>\n'
        '        <div class="kpi-sub">estimated USD</div>\n'
        "      </div>\n"
        "    </div>\n"
        "    <section>\n"
        "      <h2>Test Results</h2>\n"
        '      <div class="filter-bar">\n'
        '        <div class="filter-group">\n'
        '          <label for="filter-search">Search:</label>\n'
        '          <input type="text" id="filter-search" class="filter-input" '
        'placeholder="Filter by test name..." aria-label="Search by test name">\n'
        '        </div>\n'
        '        <div class="filter-group">\n'
        '          <label for="filter-status">Status:</label>\n'
        '          <select id="filter-status" class="filter-select" '
        'aria-label="Filter by test status">\n'
        '            <option value="all">All</option>\n'
        '            <option value="pass">Pass</option>\n'
        '            <option value="fail">Fail</option>\n'
        '            <option value="flaky">Flaky</option>\n'
        '          </select>\n'
        '        </div>\n'
        '        <div class="filter-group">\n'
        '          <label for="filter-flakiness">Min Flakiness:</label>\n'
        '          <input type="number" id="filter-flakiness" class="filter-input" '
        'min="0" max="1" step="0.05" value="0.00" aria-label="Minimum flakiness score">\n'
        '        </div>\n'
        '      </div>\n'
        '      <div class="table-wrap">\n'
        "        <table>\n"
        "          <thead>\n"
        "            <tr>\n"
        "              <th>Test</th>\n"
        "              <th>Status</th>\n"
        '              <th class="num">Trials</th>\n'
        '              <th class="num">Flakiness</th>\n'
        '              <th class="num">Avg Latency</th>\n'
        '              <th class="num">Cost</th>\n'
        "            </tr>\n"
        "          </thead>\n"
        f'          <tbody id="test-results-body">{trial_rows}</tbody>\n'
        "        </table>\n"
        "      </div>\n"
        "    </section>\n"
        f"    {provider_section}\n"
        "    <footer>Generated by prompt-test · self-contained report</footer>\n"
        "  </div>\n"
        f"  <script>{_JS}</script>\n"
        "</body>\n"
        "</html>\n"
    )


def write_html_report(
    summary: RunSummary,
    output_path: Path | str,
    *,
    title: str = "prompt-test Report",
) -> Path:
    """Write a standalone HTML report for *summary* to *output_path*."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(render_html_report(summary, title=title), encoding="utf-8")
    return dest
