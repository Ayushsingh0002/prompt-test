"""Example 03: RAG Answer Faithfulness with Semantic Similarity, Judge & Snapshots.

Demonstrates:
- Checking groundedness / faithfulness against retrieved context via ``assert_semantic_similar``
- Rubric-based hallucination detection via ``assert_llm_judge``
- Semantic golden snapshot regression testing via ``assert_snapshot``

Run offline (default):
    uv run pytest examples/03_rag_faithfulness/test_rag_faithfulness.py

Run against local Ollama:
    PROMPT_TEST_PROVIDER=ollama uv run pytest examples/03_rag_faithfulness/test_rag_faithfulness.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from prompt_test.providers.mock import MockProvider
from prompt_test.providers.ollama import OllamaProvider
from prompt_test.runner import PromptRunner
from prompt_test.snapshots import SnapshotManager
from prompt_test.types import BaseProvider, JudgeRubric

RETRIEVED_CONTEXT = (
    "Policy Doc §4.2: Annual Enterprise plans include a 99.95% uptime SLA, "
    "24/7 priority incident response within 30 minutes, and SOC 2 Type II audit reports "
    "available on request. Starter plans include business-hours email support only."
)

RAG_PROMPT = (
    f"Context:\n{RETRIEVED_CONTEXT}\n\n"
    "Question: What uptime SLA and incident response time are included in the "
    "Annual Enterprise plan?\n"
    "Answer concisely using only the provided context."
)

EXPECTED_GROUNDED_ANSWER = (
    "The Annual Enterprise plan includes a 99.95% uptime SLA and 24/7 priority incident "
    "response within 30 minutes."
)

FAITHFULNESS_RUBRIC = JudgeRubric(
    criteria=(
        "The answer accurately states the 99.95% uptime SLA and 30-minute 24/7 priority "
        "incident response from the context without inventing unsupported claims."
    ),
    min_score=0.8,
)


def _build_rag_providers() -> tuple[BaseProvider, BaseProvider]:
    provider_name = os.getenv("PROMPT_TEST_PROVIDER", "mock").strip().lower()
    if provider_name == "ollama":
        model = os.getenv("PROMPT_TEST_MODEL", "llama3.2")
        ollama = OllamaProvider(default_model=model)
        return ollama, ollama

    rag_provider = MockProvider(
        default_model="mock:rag-qa",
        default_response=(
            "Annual Enterprise plans provide a 99.95% uptime SLA along with 24/7 priority "
            "incident response within 30 minutes."
        ),
        latency_ms=28.0,
    )
    judge_provider = MockProvider(
        default_model="mock:judge",
        default_response=json.dumps(
            {
                "passed": True,
                "score": 0.96,
                "reasoning": (
                    "Answer is fully grounded in Policy Doc §4.2 and states both the 99.95% "
                    "uptime SLA and 30-minute 24/7 response time accurately."
                ),
            }
        ),
        latency_ms=12.0,
    )
    return rag_provider, judge_provider


def test_rag_answer_faithfulness_and_snapshot(tmp_path: Path) -> None:
    """Verify RAG answer is semantically grounded, passes judge, and matches golden snapshot."""
    provider, judge_provider = _build_rag_providers()

    # Seed a golden snapshot in an isolated dir (in a real repo, commit .prompt_test_snapshots/)
    snapshot_manager = SnapshotManager(
        snapshot_dir=tmp_path / ".prompt_test_snapshots",
        threshold=0.70,
        embedder=provider if hasattr(provider, "embed") else None,
    )
    snapshot_manager.save("rag_enterprise_sla", EXPECTED_GROUNDED_ANSWER)

    runner = PromptRunner(
        provider=provider,
        judge_provider=judge_provider,
        snapshots=snapshot_manager,
        embedder=provider if hasattr(provider, "embed") else None,
        use_cache=False,
    )

    result = runner.run(RAG_PROMPT, temperature=0.0)

    (
        result.assert_contains("99.95%")
        .assert_contains("30 minutes")
        .assert_semantic_similar(EXPECTED_GROUNDED_ANSWER, threshold=0.70)
        .assert_llm_judge(FAITHFULNESS_RUBRIC)
    )

    diff = result.assert_snapshot(test_id="rag_enterprise_sla", threshold=0.70)
    assert diff.matched
    assert diff.semantic_score >= 0.70
