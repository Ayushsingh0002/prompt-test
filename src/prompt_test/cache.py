"""Deterministic, concurrency-safe SQLite response cache with secret redaction.

Uses SQLite Write-Ahead Logging (WAL) mode with a 5-second busy timeout so
parallel ``pytest-xdist`` workers can share a single cache database safely.
Every stored key, request, and response passes through
:mod:`prompt_test.security` redaction before touching disk.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import sqlite3
import threading
import time
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from prompt_test.security import contains_secret, redact_data, redact_text
from prompt_test.types import CacheConfig, CacheError, PromptRequest, PromptResponse

_DB_FILENAME = "cache.sqlite"
_DB_SUFFIXES = frozenset({".sqlite", ".sqlite3", ".db"})
_CORRUPTION_MARKERS: tuple[str, ...] = (
    "not a database",
    "malformed",
    "corrupt",
    "integrity check failed",
    "file is encrypted",
)


def _is_corruption_error(exc: sqlite3.DatabaseError) -> bool:
    """Return ``True`` if *exc* indicates database file corruption rather than lock contention."""
    msg = str(exc).lower()
    return any(marker in msg for marker in _CORRUPTION_MARKERS)


def _is_locked_error(exc: sqlite3.DatabaseError) -> bool:
    """Return ``True`` if *exc* indicates transient SQLite lock contention."""
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


_SENSITIVE_FIELD_RE = re.compile(
    r"(?i)(?:api[_-]?key|secret|token|password|passwd|authorization|"
    r"auth[_-]?header|x-api-key|x-goog-api-key|cookie|credential)"
)
_SAFE_FIELD_NAMES: frozenset[str] = frozenset(
    {
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "max_tokens",
        "input_tokens",
        "output_tokens",
    }
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS cache_entries (
    cache_key TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    request_json TEXT NOT NULL,
    response_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    last_accessed_at REAL NOT NULL,
    expires_at REAL
);
CREATE INDEX IF NOT EXISTS idx_cache_expires_at ON cache_entries (expires_at);
CREATE INDEX IF NOT EXISTS idx_cache_last_accessed ON cache_entries (last_accessed_at);
"""


class CacheStats(BaseModel):
    """Summary statistics for a :class:`ResponseCache` instance."""

    model_config = ConfigDict(extra="forbid")

    entries: int = Field(ge=0)
    hits: int = Field(ge=0)
    misses: int = Field(ge=0)
    hit_rate: float = Field(ge=0.0, le=1.0)
    size_bytes: int = Field(ge=0)
    path: Path


def _resolve_db_path(path: Path | str | None, config: CacheConfig | None) -> Path:
    if path is not None:
        candidate = Path(path)
        if candidate.suffix.lower() in _DB_SUFFIXES or (candidate.exists() and candidate.is_file()):
            return candidate
        return candidate / _DB_FILENAME
    if config is not None:
        return config.directory / _DB_FILENAME
    return Path(".prompt_test_cache") / _DB_FILENAME


def _sanitize_key(key: str) -> str:
    """Ensure raw secrets are never persisted in the ``cache_key`` column."""
    if contains_secret(key) or _SENSITIVE_FIELD_RE.search(key):
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return f"sha256:{digest}"
    return key


def _strip_sensitive_fields(value: Any) -> Any:
    """Recursively redact both secret patterns and sensitive-named keys."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, BaseModel):
        return _strip_sensitive_fields(value.model_dump(mode="json"))
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            key_str = redact_text(str(k))
            if key_str.lower() not in _SAFE_FIELD_NAMES and _SENSITIVE_FIELD_RE.search(key_str):
                cleaned[key_str] = "[REDACTED:sensitive_field]"
            else:
                cleaned[key_str] = _strip_sensitive_fields(v)
        return cleaned
    if isinstance(value, list):
        return [_strip_sensitive_fields(item) for item in value]
    if isinstance(value, tuple):
        return [_strip_sensitive_fields(item) for item in value]
    return redact_data(value)


def _serialize_redacted(payload: Any) -> str:
    """Serialize *payload* to JSON after deep redaction and a final text pass."""
    sanitized = _strip_sensitive_fields(payload)
    raw_json = json.dumps(sanitized, sort_keys=True, ensure_ascii=True, default=str)
    return redact_text(raw_json)


class ResponseCache:
    """SQLite-backed response cache with WAL mode, TTL, and secret redaction."""

    def __init__(
        self,
        path: Path | str | None = None,
        *,
        config: CacheConfig | None = None,
        ttl_seconds: int | None = None,
        max_entries: int | None = None,
        recover_on_corruption: bool = True,
    ) -> None:
        """Initialize the SQLite response cache.

        Args:
            path: Directory or ``.sqlite`` file path. Defaults to
                ``.prompt_test_cache/cache.sqlite``.
            config: Optional :class:`CacheConfig` supplying defaults.
            ttl_seconds: Optional entry time-to-live in seconds.
            max_entries: Optional maximum number of cached entries (oldest
                accessed entries are evicted when exceeded).
            recover_on_corruption: When ``True`` (default), a corrupted SQLite
                file is recreated with a ``RuntimeWarning``. When ``False``,
                raises :class:`CacheError`.
        """
        self._db_path = _resolve_db_path(path, config)
        self._ttl_seconds = (
            ttl_seconds if ttl_seconds is not None else (config.ttl_seconds if config else None)
        )
        self._max_entries = (
            max_entries if max_entries is not None else (config.max_entries if config else 10_000)
        )
        self._recover_on_corruption = recover_on_corruption
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._hits = 0
        self._misses = 0

        self._initialize()

    @property
    def path(self) -> Path:
        """Return the resolved path to the SQLite database file."""
        return self._db_path

    def _open_connection(self) -> sqlite3.Connection:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        last_exc: sqlite3.DatabaseError | None = None
        for attempt in range(5):
            conn = sqlite3.connect(
                self._db_path,
                timeout=5.0,
                isolation_level=None,
                check_same_thread=False,
            )
            try:
                conn.execute("PRAGMA busy_timeout=5000;")
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                check_row = conn.execute("PRAGMA quick_check;").fetchone()
                if check_row is None or str(check_row[0]).lower() != "ok":
                    raise sqlite3.DatabaseError(f"SQLite integrity check failed: {check_row!r}")
                conn.executescript(_SCHEMA_SQL)
                return conn
            except sqlite3.DatabaseError as exc:
                conn.close()
                if _is_locked_error(exc) and attempt < 4:
                    last_exc = exc
                    time.sleep(0.05 * (attempt + 1))
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def _remove_corrupted_files(self) -> None:
        for suffix in ("", "-wal", "-shm"):
            target = Path(f"{self._db_path}{suffix}")
            try:
                if target.exists():
                    target.unlink()
            except OSError as exc:
                msg = f"Failed to remove corrupted cache file {target}: {exc}"
                raise CacheError(msg) from exc

    def _initialize(self) -> None:
        with self._lock:
            try:
                self._conn = self._open_connection()
            except sqlite3.DatabaseError as exc:
                if not _is_corruption_error(exc) or not self._recover_on_corruption:
                    msg = f"Corrupted SQLite cache at {self._db_path}: {exc}"
                    raise CacheError(msg) from exc
                warnings.warn(
                    f"Corrupted SQLite cache at {self._db_path} ({exc}); recreating fresh cache.",
                    RuntimeWarning,
                    stacklevel=3,
                )
                self._close_locked()
                self._remove_corrupted_files()
                try:
                    self._conn = self._open_connection()
                except sqlite3.DatabaseError as retry_exc:
                    msg = f"Unable to initialize SQLite cache at {self._db_path}: {retry_exc}"
                    raise CacheError(msg) from retry_exc

    def _ensure_connection(self) -> sqlite3.Connection:
        if self._conn is None:
            self._initialize()
        assert self._conn is not None
        return self._conn

    def _handle_db_error(self, exc: sqlite3.DatabaseError) -> None:
        if not _is_corruption_error(exc) or not self._recover_on_corruption:
            msg = f"SQLite cache error at {self._db_path}: {exc}"
            raise CacheError(msg) from exc
        warnings.warn(
            f"Recovering from SQLite cache error at {self._db_path}: {exc}",
            RuntimeWarning,
            stacklevel=3,
        )
        self._close_locked()
        self._remove_corrupted_files()
        self._initialize()

    def get(self, key: str) -> PromptResponse | None:
        """Retrieve a cached :class:`PromptResponse` for *key*, or ``None`` on miss.

        Returned responses always have ``cached=True``. Expired entries are
        evicted lazily and counted as misses.
        """
        safe_key = _sanitize_key(key)
        now = time.time()

        with self._lock:
            try:
                conn = self._ensure_connection()
                row = conn.execute(
                    "SELECT response_json, expires_at FROM cache_entries WHERE cache_key = ?",
                    (safe_key,),
                ).fetchone()
            except sqlite3.DatabaseError as exc:
                self._handle_db_error(exc)
                self._misses += 1
                return None

            if row is None:
                self._misses += 1
                return None

            response_json, expires_at = row
            if expires_at is not None and now >= float(expires_at):
                with contextlib.suppress(sqlite3.DatabaseError):
                    conn.execute("DELETE FROM cache_entries WHERE cache_key = ?", (safe_key,))
                self._misses += 1
                return None

            with contextlib.suppress(sqlite3.DatabaseError):
                conn.execute(
                    "UPDATE cache_entries SET last_accessed_at = ? WHERE cache_key = ?",
                    (now, safe_key),
                )

            try:
                response = PromptResponse.model_validate_json(response_json)
            except Exception as exc:
                # Remove malformed/incompatible cached entry cleanly
                with contextlib.suppress(sqlite3.DatabaseError):
                    conn.execute("DELETE FROM cache_entries WHERE cache_key = ?", (safe_key,))
                warnings.warn(
                    f"Evicted unreadable cache entry {safe_key[:12]}...: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._misses += 1
                return None

            self._hits += 1
            return response.model_copy(update={"cached": True})

    def set(
        self,
        key: str,
        request: PromptRequest | Mapping[str, Any] | None,
        response: PromptResponse,
    ) -> None:
        """Store a redacted *request* and *response* under *key*."""
        safe_key = _sanitize_key(key)
        now = time.time()
        expires_at = now + self._ttl_seconds if self._ttl_seconds is not None else None

        redacted_response = response.redacted()
        response_json = _serialize_redacted(redacted_response.model_dump(mode="json"))
        request_json = _serialize_redacted(request if request is not None else {})
        provider = redact_text(redacted_response.provider)
        model = redact_text(redacted_response.model)

        with self._lock:
            for attempt in range(2):
                try:
                    conn = self._ensure_connection()
                    conn.execute(
                        """
                        INSERT INTO cache_entries (
                            cache_key, provider, model, request_json, response_json,
                            created_at, last_accessed_at, expires_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(cache_key) DO UPDATE SET
                            provider = excluded.provider,
                            model = excluded.model,
                            request_json = excluded.request_json,
                            response_json = excluded.response_json,
                            created_at = excluded.created_at,
                            last_accessed_at = excluded.last_accessed_at,
                            expires_at = excluded.expires_at
                        """,
                        (
                            safe_key,
                            provider,
                            model,
                            request_json,
                            response_json,
                            now,
                            now,
                            expires_at,
                        ),
                    )
                    self._enforce_max_entries_locked(conn)
                    return
                except sqlite3.DatabaseError as exc:
                    if attempt == 0:
                        self._handle_db_error(exc)
                    else:
                        msg = f"Failed to write cache entry at {self._db_path}: {exc}"
                        raise CacheError(msg) from exc

    def put(
        self,
        key: str,
        response: PromptResponse,
        *,
        request: PromptRequest | Mapping[str, Any] | None = None,
    ) -> None:
        """Convenience alias for :meth:`set` with optional *request* metadata."""
        self.set(key, request, response)

    def _enforce_max_entries_locked(self, conn: sqlite3.Connection) -> None:
        if self._max_entries is None:
            return
        row = conn.execute("SELECT COUNT(*) FROM cache_entries").fetchone()
        count = int(row[0]) if row is not None else 0
        overflow = count - self._max_entries
        if overflow > 0:
            conn.execute(
                """
                DELETE FROM cache_entries
                WHERE cache_key IN (
                    SELECT cache_key FROM cache_entries
                    ORDER BY last_accessed_at ASC
                    LIMIT ?
                )
                """,
                (overflow,),
            )

    def delete(self, key: str) -> bool:
        """Delete a single entry by *key*. Returns ``True`` if an entry was removed."""
        safe_key = _sanitize_key(key)
        with self._lock:
            try:
                conn = self._ensure_connection()
                cursor = conn.execute(
                    "DELETE FROM cache_entries WHERE cache_key = ?",
                    (safe_key,),
                )
                return cursor.rowcount > 0
            except sqlite3.DatabaseError as exc:
                self._handle_db_error(exc)
                return False

    def clear(self) -> int:
        """Delete all entries from the cache and return the count removed."""
        with self._lock:
            try:
                conn = self._ensure_connection()
                cursor = conn.execute("DELETE FROM cache_entries")
                removed = max(cursor.rowcount, 0)
                conn.execute("VACUUM")
                self._hits = 0
                self._misses = 0
                return removed
            except sqlite3.DatabaseError as exc:
                self._handle_db_error(exc)
                return 0

    def stats(self) -> CacheStats:
        """Return cache statistics including entry count, hit rate, and disk size."""
        with self._lock:
            try:
                conn = self._ensure_connection()
                row = conn.execute("SELECT COUNT(*) FROM cache_entries").fetchone()
                entries = int(row[0]) if row is not None else 0
            except sqlite3.DatabaseError as exc:
                self._handle_db_error(exc)
                entries = 0

            total_lookups = self._hits + self._misses
            hit_rate = (self._hits / total_lookups) if total_lookups > 0 else 0.0
            size_bytes = 0
            for suffix in ("", "-wal", "-shm"):
                candidate = Path(f"{self._db_path}{suffix}")
                if candidate.is_file():
                    size_bytes += candidate.stat().st_size

            return CacheStats(
                entries=entries,
                hits=self._hits,
                misses=self._misses,
                hit_rate=hit_rate,
                size_bytes=size_bytes,
                path=self._db_path,
            )

    def _close_locked(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._close_locked()

    def __enter__(self) -> ResponseCache:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()


SQLiteCache = ResponseCache
