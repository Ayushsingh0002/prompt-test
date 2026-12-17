"""Semantic golden snapshot storage, redaction, and diffing."""

from __future__ import annotations

import difflib
import hashlib
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from prompt_test.assertions.base import coerce_response
from prompt_test.assertions.semantic import EmbedderInput, compute_similarity
from prompt_test.security import redact_data, redact_text
from prompt_test.types import (
    PromptResponse,
    SnapshotDiff,
    SnapshotMismatchError,
    SnapshotRecord,
)

_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def _snapshot_filename(test_id: str) -> str:
    """Derive a collision-free, path-traversal-safe JSON filename for *test_id*."""
    slug = _SAFE_NAME_RE.sub("_", test_id).strip("._-")[:80] or "snapshot"
    digest = hashlib.sha256(test_id.encode("utf-8")).hexdigest()[:12]
    return f"{slug}__{digest}.json"


def _unified_diff(expected: str, actual: str, *, test_id: str) -> str:
    """Produce a readable unified diff between *expected* and *actual*."""
    lines = difflib.unified_diff(
        expected.splitlines(keepends=True),
        actual.splitlines(keepends=True),
        fromfile=f"snapshot:{test_id}",
        tofile=f"actual:{test_id}",
    )
    return "".join(lines)


class SnapshotManager:
    """Persists and semantically compares golden prompt outputs.

    All content and metadata are passed through ``security.redact_text`` /
    ``security.redact_data`` before hitting disk so secrets never leak into
    snapshot files.
    """

    def __init__(
        self,
        snapshot_dir: Path | str = Path(".prompt_test_snapshots"),
        *,
        update: bool = False,
        threshold: float = 0.85,
        embedder: EmbedderInput = None,
        model: str | None = None,
        default_test_id: str | None = None,
        strict_missing: bool = False,
    ) -> None:
        if not (0.0 <= threshold <= 1.0):
            msg = f"Snapshot similarity threshold must be in [0.0, 1.0], got {threshold}."
            raise ValueError(msg)
        self.snapshot_dir = Path(snapshot_dir)
        self.update = update
        self.threshold = threshold
        self.embedder = embedder
        self.model = model
        self.default_test_id = default_test_id
        self.strict_missing = strict_missing

    def for_test(self, test_id: str) -> SnapshotManager:
        """Return a ``SnapshotManager`` bound to *test_id* sharing this configuration."""
        return SnapshotManager(
            snapshot_dir=self.snapshot_dir,
            update=self.update,
            threshold=self.threshold,
            embedder=self.embedder,
            model=self.model,
            default_test_id=test_id,
            strict_missing=self.strict_missing,
        )

    def path_for(self, test_id: str) -> Path:
        """Return the resolved snapshot file path for *test_id* inside ``snapshot_dir``."""
        base_dir = self.snapshot_dir.resolve()
        candidate = (base_dir / _snapshot_filename(test_id)).resolve()
        if candidate.parent != base_dir:
            msg = f"Resolved snapshot path escapes snapshot_dir: {candidate}"
            raise ValueError(msg)
        return candidate

    def load(self, test_id: str) -> SnapshotRecord | None:
        """Load the persisted ``SnapshotRecord`` for *test_id*, or ``None`` if absent."""
        path = self.path_for(test_id)
        if not path.is_file():
            return None
        raw = path.read_text(encoding="utf-8")
        return SnapshotRecord.model_validate_json(raw)

    def save(
        self,
        test_id: str,
        response: PromptResponse | str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> SnapshotRecord:
        """Redact and atomically persist *response* as the golden snapshot for *test_id*."""
        coerced = coerce_response(response)
        redacted_content = redact_text(coerced.content)
        redacted_meta: dict[str, Any] = redact_data({**coerced.raw_metadata, **(metadata or {})})
        content_hash = hashlib.sha256(redacted_content.encode("utf-8")).hexdigest()

        record = SnapshotRecord(
            test_id=redact_text(test_id),
            content=redacted_content,
            model=coerced.model,
            provider=coerced.provider,
            content_hash=content_hash,
            metadata=redacted_meta,
        )

        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        target = self.path_for(test_id)
        payload = record.model_dump_json(indent=2) + "\n"

        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.snapshot_dir),
            prefix=".snap_",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            Path(tmp_name).replace(target)
        except Exception:
            Path(tmp_name).unlink(missing_ok=True)
            raise

        return record

    def compare(
        self,
        test_id: str,
        response: PromptResponse | str,
        *,
        threshold: float | None = None,
        update: bool | None = None,
    ) -> SnapshotDiff:
        """Compare *response* against the golden snapshot for *test_id* semantically."""
        eff_threshold = self.threshold if threshold is None else threshold
        if not (0.0 <= eff_threshold <= 1.0):
            msg = f"Snapshot similarity threshold must be in [0.0, 1.0], got {eff_threshold}."
            raise ValueError(msg)
        eff_update = self.update if update is None else update

        coerced = coerce_response(response)
        actual_redacted = redact_text(coerced.content)
        existing = self.load(test_id)

        if existing is None:
            if eff_update or not self.strict_missing:
                self.save(test_id, coerced)
                return SnapshotDiff(
                    test_id=test_id,
                    matched=True,
                    expected=None,
                    actual=actual_redacted,
                    unified_diff="",
                    semantic_score=1.0,
                    is_new=True,
                )
            return SnapshotDiff(
                test_id=test_id,
                matched=False,
                expected=None,
                actual=actual_redacted,
                unified_diff="",
                semantic_score=0.0,
                is_new=True,
            )

        if actual_redacted == existing.content:
            return SnapshotDiff(
                test_id=test_id,
                matched=True,
                expected=existing.content,
                actual=actual_redacted,
                unified_diff="",
                semantic_score=1.0,
                is_new=False,
            )

        score, _backend = compute_similarity(
            existing.content,
            actual_redacted,
            embedder=self.embedder,
            model=self.model,
        )
        diff_text = _unified_diff(existing.content, actual_redacted, test_id=test_id)

        if eff_update:
            self.save(test_id, coerced)
            return SnapshotDiff(
                test_id=test_id,
                matched=True,
                expected=existing.content,
                actual=actual_redacted,
                unified_diff=diff_text,
                semantic_score=score,
                is_new=False,
            )

        matched = score >= eff_threshold
        return SnapshotDiff(
            test_id=test_id,
            matched=matched,
            expected=existing.content,
            actual=actual_redacted,
            unified_diff=diff_text,
            semantic_score=score,
            is_new=False,
        )

    def assert_match(
        self,
        response: PromptResponse | str,
        *,
        test_id: str | None = None,
        threshold: float | None = None,
        update: bool | None = None,
    ) -> SnapshotDiff:
        """Compare *response* against its golden snapshot and raise on mismatch."""
        resolved_id = test_id or self.default_test_id
        if not resolved_id:
            msg = "Snapshot test_id must be provided or bound via SnapshotManager.for_test()."
            raise ValueError(msg)

        diff = self.compare(
            resolved_id,
            response,
            threshold=threshold,
            update=update,
        )
        if not diff.matched:
            eff_threshold = self.threshold if threshold is None else threshold
            score_str = f"{diff.semantic_score:.4f}" if diff.semantic_score is not None else "n/a"
            reason = (
                f"No golden snapshot exists for {resolved_id!r}. "
                "Re-run with --update-snapshots to create it."
                if diff.is_new
                else (
                    f"Snapshot mismatch for {resolved_id!r} "
                    f"(semantic_score={score_str} < {eff_threshold:.4f}).\n"
                    f"{diff.unified_diff}"
                )
            )
            raise SnapshotMismatchError(reason, diff=diff)
        return diff
