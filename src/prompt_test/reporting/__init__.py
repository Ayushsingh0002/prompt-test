"""Reporting backends for ``prompt-test`` (Rich terminal, standalone HTML, JUnit XML)."""

from __future__ import annotations

from prompt_test.reporting.console import (
    build_diff_panel,
    build_diff_table,
    build_provider_table,
    build_summary_panel,
    build_tests_table,
    render_diff_summary,
    render_run_summary,
)
from prompt_test.reporting.html import render_html_report, write_html_report
from prompt_test.reporting.junit import render_junit_xml, write_junit_xml

__all__ = [
    "build_diff_panel",
    "build_diff_table",
    "build_provider_table",
    "build_summary_panel",
    "build_tests_table",
    "render_diff_summary",
    "render_html_report",
    "render_junit_xml",
    "render_run_summary",
    "write_html_report",
    "write_junit_xml",
]
