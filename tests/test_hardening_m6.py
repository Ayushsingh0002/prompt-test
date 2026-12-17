"""Milestone 6 hardening, loophole regression tests (LH-009..LH-015), and edge cases."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from prompt_test.cli import app
from prompt_test.diff import compute_diff, render_diff_json
from prompt_test.flakiness import run_trials
from prompt_test.security import redact_text
from prompt_test.types import PromptResponse, RunSummary, TrialResult


class TestLoopholeRegressions:
    """Explicit regression tests for M2/M3/M4 loophole fixes (LH-009..LH-015)."""

    def test_lh009_no_redos_on_100kb_inputs(self) -> None:
        payload_a = "a" * 100_000
        payload_b = "a_b-c." * 18_000

        t0 = time.perf_counter()
        assert redact_text(payload_a) == payload_a
        assert redact_text(payload_b) == payload_b
        elapsed = time.perf_counter() - t0
        assert elapsed < 2.0, f"redact_text took {elapsed:.2f}s on 100KB+ payloads (ReDoS risk)"

    def test_lh010_leading_hyphen_and_underscore_secrets_redacted(self) -> None:
        openai_k = "sk-proj-" + "A" * 28
        anth_k = "sk-ant-" + "B" * 24
        google_k = "AIza" + "0123456789abcdefghijABCDEFGHIJ12345"
        gh_k = "ghp_" + "C" * 36

        for sample in (
            f"run-{openai_k}",
            f"key_with_{anth_k}",
            f"prefix_{google_k}",
            f"my-{gh_k}",
        ):
            cleaned = redact_text(sample)
            for raw in (openai_k, anth_k, google_k, gh_k):
                assert raw not in cleaned
            assert "[REDACTED:" in cleaned

    def test_lh011_redact_before_truncate_spanning_index_200(
        self, pytester: pytest.Pytester
    ) -> None:
        secret = "sk-proj-" + "Z" * 32
        payload = ("x" * 190) + " " + secret + " tail"

        # 1. TrialRunner response_preview
        res = run_trials(
            lambda: PromptResponse(content=payload, model="m", provider="mock"),
            n=1,
            test_id="lh011_trial",
        )
        preview = res.outcomes[0].response_preview
        assert secret[:12] not in preview
        assert "ZZZZZZZZ" not in preview

        # 2. pytest11 plugin JSON report response_preview
        report_file = pytester.path / "lh011.json"
        pytester.makepyfile(
            f"""
            def test_spanning_secret(prompt_runner):
                prompt_runner.run({payload!r})
            """
        )
        result = pytester.runpytest("--prompt-no-cache", "--prompt-report-json", str(report_file))
        result.assert_outcomes(passed=1)
        raw_report = report_file.read_text(encoding="utf-8")
        assert "ZZZZZZZZ" not in raw_report
        assert secret[:12] not in raw_report

    def test_lh012_diff_and_json_redact_secrets_in_test_id(self) -> None:
        secret = "sk-proj-" + "M" * 28
        base = RunSummary(
            run_id="b1",
            trials=[
                TrialResult(
                    test_id=f"tests/test_a.py::test[{secret}]",
                    total_trials=1,
                    passed_trials=1,
                    min_pass=1,
                    passed=True,
                    pass_rate=1.0,
                )
            ],
        )
        curr = RunSummary(
            run_id="c1",
            trials=[
                TrialResult(
                    test_id=f"tests/test_a.py::test[{secret}]",
                    total_trials=1,
                    passed_trials=0,
                    min_pass=1,
                    passed=False,
                    pass_rate=0.0,
                )
            ],
        )
        report = compute_diff(base, curr, baseline_ref=f"ref-{secret}")
        assert secret not in report.tests[0].test_id
        rendered = render_diff_json(report)
        assert secret not in rendered
        assert "[REDACTED:openai_key]" in rendered

    def test_lh014_prompt_model_marker_propagates_default_model(
        self, pytester: pytest.Pytester
    ) -> None:
        pytester.makepyfile(
            """
            import pytest

            @pytest.mark.prompt_model("mock:custom-override")
            def test_model_override(prompt_runner):
                res = prompt_runner.run("hello")
                assert res.model == "custom-override"
            """
        )
        result = pytester.runpytest("--prompt-no-cache")
        result.assert_outcomes(passed=1)


class TestM6EdgeCasesAndOllamaExamples:
    """Verify M6 edge cases: empty dir, invalid config, and examples vs HTTP mock Ollama."""

    def test_empty_test_dir_cli_run_exits_cleanly(self, tmp_path: Path) -> None:
        empty_dir = tmp_path / "empty_tests"
        empty_dir.mkdir()
        runner = CliRunner()
        res = runner.invoke(
            app,
            [
                "run",
                "--report-json",
                str(tmp_path / "empty.json"),
                str(empty_dir),
            ],
        )
        # pytest exit code 5 = no tests collected (clean, no crash)
        assert res.exit_code == 5

    def test_invalid_prompt_test_toml_reports_config_error(self, pytester: pytest.Pytester) -> None:
        (pytester.path / "prompt_test.toml").write_text("broken = [toml", encoding="utf-8")
        pytester.makepyfile(
            """
            def test_uses_config(prompt_config):
                assert prompt_config is not None
            """
        )
        res = pytester.runpytest()
        res.assert_outcomes(errors=1)
        res.stdout.fnmatch_lines(["*ConfigError*"])

    def test_examples_pass_against_local_http_mock_ollama_server(self) -> None:
        """Run all 3 examples/ suites against a real local HTTP mock Ollama server."""
        repo_root = Path(__file__).resolve().parent.parent

        class _MockOllamaHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))

                if self.path == "/api/embeddings":
                    payload: dict[str, Any] = {"embedding": [0.6, 0.8, 0.0, 0.0]}
                elif self.path == "/api/chat":
                    messages = body.get("messages", [])
                    joined = " ".join(str(m.get("content", "")) for m in messages)
                    if "impartial evaluation judge" in joined.lower():
                        content = json.dumps(
                            {
                                "passed": True,
                                "score": 0.95,
                                "reasoning": "Matches all rubric criteria accurately.",
                            }
                        )
                    elif "INV-202604" in joined:
                        content = json.dumps(
                            {
                                "vendor": "Acme Cloud Corp",
                                "invoice_number": "INV-202604",
                                "total_usd": 1450.0,
                                "currency": "USD",
                                "line_items": [
                                    {"description": "GPU Compute Cluster", "amount": 1200.0},
                                    {"description": "Managed Postgres", "amount": 250.0},
                                ],
                            }
                        )
                    elif "charged twice" in joined.lower():
                        content = (
                            "I am sorry you were charged twice. We have initiated a full refund "
                            "which will arrive in 3-5 business days."
                        )
                    elif "cancel" in joined.lower():
                        content = (
                            "I can help you cancel your subscription right away with no future "
                            "charges after this cycle."
                        )
                    else:
                        content = (
                            "The Annual Enterprise plan includes a 99.95% uptime SLA and 24/7 "
                            "priority incident response within 30 minutes."
                        )
                    payload = {
                        "model": body.get("model", "llama3.2"),
                        "message": {"role": "assistant", "content": content},
                        "done": True,
                        "done_reason": "stop",
                        "prompt_eval_count": 20,
                        "eval_count": 15,
                    }
                else:
                    self.send_response(404)
                    self.end_headers()
                    return

                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _MockOllamaHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            env = {
                **os.environ,
                "PROMPT_TEST_PROVIDER": "ollama",
                "OLLAMA_HOST": f"http://127.0.0.1:{port}",
            }
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "examples/", "-q"],
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, (
                f"Examples failed against mock Ollama:\n{proc.stdout}\n{proc.stderr}"
            )
            assert "5 passed" in proc.stdout
        finally:
            server.shutdown()
            server.server_close()
