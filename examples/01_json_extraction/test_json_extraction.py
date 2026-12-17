"""Example 01: Strict JSON Extraction with Schema & Budget Guardrails.

Demonstrates:
- Validating structured LLM outputs with ``assert_json_schema``
- Enforcing latency, token, and USD cost budgets
- Running deterministically offline with ``MockProvider`` by default
- Switching seamlessly to local Ollama via ``PROMPT_TEST_PROVIDER=ollama``

Run offline (default):
    uv run pytest examples/01_json_extraction/test_json_extraction.py

Run against local Ollama (requires ``ollama serve`` and ``ollama pull llama3.2``):
    PROMPT_TEST_PROVIDER=ollama uv run pytest examples/01_json_extraction/test_json_extraction.py
"""

from __future__ import annotations

import json
import os
from typing import Any

import pytest

from prompt_test.providers.mock import MockProvider
from prompt_test.providers.ollama import OllamaProvider
from prompt_test.runner import PromptRunner
from prompt_test.types import BaseProvider, PromptRequest

INVOICE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["vendor", "invoice_number", "total_usd", "currency", "line_items"],
    "additionalProperties": False,
    "properties": {
        "vendor": {"type": "string", "minLength": 1},
        "invoice_number": {"type": "string", "pattern": r"^INV-\d{4,}$"},
        "total_usd": {"type": "number", "minimum": 0},
        "currency": {"type": "string", "enum": ["USD", "EUR", "GBP"]},
        "line_items": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["description", "amount"],
                "properties": {
                    "description": {"type": "string", "minLength": 1},
                    "amount": {"type": "number", "minimum": 0},
                },
            },
        },
    },
}

SYSTEM_PROMPT = (
    "You are an invoice extraction engine. Return ONLY valid JSON matching the schema: "
    "{vendor, invoice_number, total_usd, currency, line_items: [{description, amount}]}."
)

SAMPLE_INVOICE_PROMPT = (
    "Extract fields from this invoice:\n"
    "Vendor: Acme Cloud Corp\n"
    "Invoice #: INV-202604\n"
    "Items:\n"
    "- GPU Compute Cluster (March): $1,200.00 USD\n"
    "- Managed Postgres Storage: $250.00 USD\n"
    "Total Due: $1,450.00 USD"
)


def _mock_invoice_response(_request: PromptRequest) -> str:
    return json.dumps(
        {
            "vendor": "Acme Cloud Corp",
            "invoice_number": "INV-202604",
            "total_usd": 1450.0,
            "currency": "USD",
            "line_items": [
                {"description": "GPU Compute Cluster (March)", "amount": 1200.0},
                {"description": "Managed Postgres Storage", "amount": 250.0},
            ],
        }
    )


@pytest.fixture
def extraction_runner() -> PromptRunner:
    """Build a PromptRunner backed by MockProvider (or Ollama when configured)."""
    provider_name = os.getenv("PROMPT_TEST_PROVIDER", "mock").strip().lower()
    provider: BaseProvider
    if provider_name == "ollama":
        model = os.getenv("PROMPT_TEST_MODEL", "llama3.2")
        provider = OllamaProvider(default_model=model)
    else:
        provider = MockProvider(
            default_model="mock:invoice-extractor",
            rules=[(r"INV-202604", _mock_invoice_response)],
            latency_ms=42.0,
        )
    return PromptRunner(provider=provider, use_cache=False)


def test_invoice_extraction_schema_and_budgets(extraction_runner: PromptRunner) -> None:
    """Extracted JSON must conform strictly to INVOICE_SCHEMA within latency/token budgets."""
    result = extraction_runner.run(
        SAMPLE_INVOICE_PROMPT,
        system=SYSTEM_PROMPT,
        temperature=0.0,
    )

    (
        result.assert_json_schema(INVOICE_SCHEMA)
        .assert_contains("INV-202604")
        .assert_max_tokens(512, kind="total")
        .assert_max_latency_ms(10_000.0)
        .assert_max_cost(0.05)
    )

    parsed = json.loads(result.content)
    assert parsed["total_usd"] == pytest.approx(1450.0)
    assert len(parsed["line_items"]) == 2


def test_invoice_extraction_rejects_missing_required_fields() -> None:
    """Demonstrate catching a schema regression when an LLM drops required keys."""
    regressed_provider = MockProvider(
        default_model="mock:regressed-extractor",
        default_response=json.dumps({"vendor": "Acme Cloud Corp"}),
    )
    runner = PromptRunner(provider=regressed_provider, use_cache=False)
    result = runner.run(SAMPLE_INVOICE_PROMPT, system=SYSTEM_PROMPT)

    with pytest.raises(AssertionError):
        result.assert_json_schema(INVOICE_SCHEMA)
