"""Unit and integration tests for cache.py, config.py, and costs.py."""

from __future__ import annotations

import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from prompt_test.cache import CacheStats, ResponseCache, SQLiteCache
from prompt_test.config import (
    ConfigError,
    load_config,
    parse_model_spec,
    resolve_provider_api_key,
)
from prompt_test.costs import (
    MODEL_PRICING,
    ModelPricing,
    estimate_cost,
    get_model_pricing,
    register_model_pricing,
)
from prompt_test.types import (
    CacheConfig,
    CacheError,
    PromptRequest,
    PromptResponse,
    TokenUsage,
)


class TestResponseCache:
    """Verify SQLite WAL cache behavior, redaction, corruption recovery, and concurrency."""

    def test_hit_miss_put_delete_clear_and_stats(
        self, tmp_path: Path, sample_request: PromptRequest, sample_response: PromptResponse
    ) -> None:
        assert SQLiteCache is ResponseCache
        with ResponseCache(tmp_path / "cache") as cache:
            assert cache.path == tmp_path / "cache" / "cache.sqlite"
            key = sample_request.cache_key()

            assert cache.get(key) is None
            cache.set(key, sample_request, sample_response)

            hit = cache.get(key)
            assert hit is not None
            assert hit.cached is True
            assert hit.content == sample_response.content
            assert hit.model == sample_response.model

            stats = cache.stats()
            assert isinstance(stats, CacheStats)
            assert stats.entries == 1
            assert stats.hits == 1
            assert stats.misses == 1
            assert stats.hit_rate == pytest.approx(0.5)
            assert stats.size_bytes > 0
            assert stats.path == cache.path

            # put() alias and overwrite
            updated = sample_response.model_copy(update={"content": "updated content"})
            cache.put(key, updated, request=sample_request)
            hit2 = cache.get(key)
            assert hit2 is not None
            assert hit2.content == "updated content"

            assert cache.delete(key) is True
            assert cache.delete(key) is False
            assert cache.stats().entries == 0

            cache.put("k1", sample_response)
            cache.put("k2", sample_response)
            removed = cache.clear()
            assert removed == 2
            after_clear = cache.stats()
            assert after_clear.entries == 0
            assert after_clear.hits == 0
            assert after_clear.misses == 0
            assert after_clear.hit_rate == 0.0

    def test_explicit_sqlite_file_and_config_paths(
        self, tmp_path: Path, sample_response: PromptResponse
    ) -> None:
        explicit_file = tmp_path / "custom.sqlite"
        with ResponseCache(explicit_file) as c1:
            assert c1.path == explicit_file
            c1.put("k", sample_response)
            assert c1.get("k") is not None

        cfg = CacheConfig(directory=tmp_path / "cfg_cache", ttl_seconds=60, max_entries=5)
        with ResponseCache(config=cfg) as c2:
            assert c2.path == tmp_path / "cfg_cache" / "cache.sqlite"

    def test_ttl_expiration(
        self,
        tmp_path: Path,
        sample_response: PromptResponse,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        now = 1_700_000_000.0
        monkeypatch.setattr(time, "time", lambda: now)

        with ResponseCache(tmp_path / "ttl_cache", ttl_seconds=10) as cache:
            cache.put("k1", sample_response)
            assert cache.get("k1") is not None

            # Advance clock past TTL
            now += 11.0
            assert cache.get("k1") is None
            assert cache.stats().entries == 0

    def test_max_entries_evicts_oldest_accessed(
        self,
        tmp_path: Path,
        sample_response: PromptResponse,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        clock = [1000.0]
        monkeypatch.setattr(time, "time", lambda: clock[0])

        with ResponseCache(tmp_path / "lru_cache", max_entries=2) as cache:
            cache.put("k1", sample_response.model_copy(update={"content": "one"}))
            clock[0] += 1.0
            cache.put("k2", sample_response.model_copy(update={"content": "two"}))
            clock[0] += 1.0
            # Touch k1 so k2 becomes least recently accessed
            assert cache.get("k1") is not None
            clock[0] += 1.0
            cache.put("k3", sample_response.model_copy(update={"content": "three"}))

            assert cache.stats().entries == 2
            assert cache.get("k2") is None
            assert cache.get("k1") is not None
            assert cache.get("k3") is not None

    def test_secret_redaction_in_sqlite_database(self, tmp_path: Path) -> None:
        openai_secret = "sk-proj-" + "A" * 30
        github_secret = "ghp_" + "B" * 36
        bearer_secret = "eyJhbGciOiJIUzI1NiJ9.secretpayload"

        req = PromptRequest(
            prompt=f"Use key {openai_secret}",
            metadata={
                "api_key": "raw-sensitive-field-value",
                "authorization": f"Bearer {bearer_secret}",
                "nested": ("tuple_item", github_secret),
            },
        )
        resp = PromptResponse(
            content=f"Echoed {openai_secret} and {github_secret}",
            model="gpt-4o-mini",
            provider="openai",
            raw_metadata={"x-api-key": "raw-header-secret", "token": "tok12345678"},
        )

        with ResponseCache(tmp_path / "sec_cache") as cache:
            # Also pass a key containing a secret to verify key sanitization
            secret_key = f"key:{openai_secret}"
            cache.set(secret_key, req, resp)
            cached = cache.get(secret_key)
            assert cached is not None
            assert openai_secret not in cached.content
            assert github_secret not in cached.content
            assert "[REDACTED:openai_key]" in cached.content
            assert "[REDACTED:github_token]" in cached.content

            db_path = cache.path

        # Inspect raw SQLite rows and file bytes directly
        conn = sqlite3.connect(db_path)
        try:
            rows = conn.execute(
                "SELECT cache_key, provider, model, request_json, response_json FROM cache_entries"
            ).fetchall()
        finally:
            conn.close()

        assert len(rows) == 1
        row_dump = str(rows[0])
        for forbidden in (
            openai_secret,
            github_secret,
            bearer_secret,
            "raw-sensitive-field-value",
            "raw-header-secret",
            "tok12345678",
        ):
            assert forbidden not in row_dump

        raw_bytes = db_path.read_bytes()
        assert openai_secret.encode() not in raw_bytes
        assert github_secret.encode() not in raw_bytes

    def test_corrupted_sqlite_recovery_and_strict_mode(
        self, tmp_path: Path, sample_response: PromptResponse
    ) -> None:
        db_file = tmp_path / "corrupt.sqlite"
        db_file.write_bytes(b"NOT A VALID SQLITE DATABASE FILE" * 20)

        with pytest.raises(CacheError, match="Corrupted SQLite cache"):
            ResponseCache(db_file, recover_on_corruption=False)

        with (
            pytest.warns(RuntimeWarning, match="Corrupted SQLite cache"),
            ResponseCache(db_file, recover_on_corruption=True) as cache,
        ):
            cache.put("recovered", sample_response)
            hit = cache.get("recovered")
            assert hit is not None
            assert hit.content == sample_response.content

    def test_malformed_cached_json_is_evicted(self, tmp_path: Path) -> None:
        with ResponseCache(tmp_path / "bad_json") as cache:
            conn = sqlite3.connect(cache.path)
            try:
                conn.execute(
                    """
                    INSERT INTO cache_entries (
                        cache_key, provider, model, request_json, response_json,
                        created_at, last_accessed_at, expires_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    ("bad_key", "mock", "mock", "{}", "{not valid json", 1.0, 1.0, None),
                )
                conn.commit()
            finally:
                conn.close()

            with pytest.warns(RuntimeWarning, match="Evicted unreadable cache entry"):
                assert cache.get("bad_key") is None
            assert cache.stats().entries == 0

    def test_concurrent_access_thread_and_multi_connection_safety(
        self, tmp_path: Path, sample_response: PromptResponse
    ) -> None:
        cache_dir = tmp_path / "concurrent_cache"
        errors: list[Exception] = []
        barrier = threading.Barrier(4)

        def worker(worker_id: int) -> None:
            try:
                with ResponseCache(cache_dir) as cache:
                    barrier.wait()
                    for i in range(15):
                        key = f"w{worker_id}_k{i}"
                        resp = sample_response.model_copy(update={"content": f"val-{key}"})
                        cache.put(key, resp)
                        got = cache.get(key)
                        assert got is not None
                        assert got.content == f"val-{key}"
            except Exception as exc:  # pragma: no cover - defensive capture
                errors.append(exc)

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(worker, wid) for wid in range(4)]
            for fut in futures:
                fut.result()

        assert errors == []
        with ResponseCache(cache_dir) as verifier:
            assert verifier.stats().entries == 60


class TestConfigLoader:
    """Verify layered config precedence, parsing, and API key resolution."""

    def test_defaults_when_no_files_or_env(self, tmp_path: Path) -> None:
        cfg = load_config(tmp_path, env={})
        assert cfg.default_model == "mock:echo"
        assert cfg.default_trials == 1
        assert cfg.cache.enabled is True
        assert cfg.budget.max_session_usd is None

    def test_layered_precedence(self, tmp_path: Path) -> None:
        (tmp_path / "pyproject.toml").write_text(
            """
[tool.prompt_test]
default_model = "ollama:llama3.2"
default_trials = 2
default_temperature = 0.2

[tool.prompt_test.cache]
ttl_seconds = 300

[tool.prompt_test.budget]
max_session_usd = 5.0
""",
            encoding="utf-8",
        )
        (tmp_path / "prompt_test.toml").write_text(
            """
default_model = "openai:gpt-4o-mini"
default_trials = 3

[cache]
max_entries = 500
""",
            encoding="utf-8",
        )

        # pyproject < prompt_test.toml
        cfg_files = load_config(tmp_path, env={})
        assert cfg_files.default_model == "openai:gpt-4o-mini"
        assert cfg_files.default_trials == 3
        assert cfg_files.default_temperature == 0.2
        assert cfg_files.cache.ttl_seconds == 300
        assert cfg_files.cache.max_entries == 500
        assert cfg_files.budget.max_session_usd == 5.0

        # env > prompt_test.toml
        env = {
            "PROMPT_TEST_MODEL": "anthropic:claude-3-5-haiku-latest",
            "PROMPT_TEST_TRIALS": "5",
            "PROMPT_TEST_NO_CACHE": "true",
            "PROMPT_TEST_MAX_COST": "1.25",
            "PROMPT_TEST_BUDGET_MAX_TEST_USD": "0.25",
            "PROMPT_TEST_BUDGET_WARN_AT_RATIO": "0.9",
            "PROMPT_TEST_JUDGE_MODEL": "openai:gpt-4o-mini",
            "PROMPT_TEST_EMBEDDING_MODEL": "openai:text-embedding-3-small",
            "PROMPT_TEST_TEMPERATURE": "0.5",
            "PROMPT_TEST_TIMEOUT": "30.0",
            "PROMPT_TEST_MAX_RETRIES": "4",
            "PROMPT_TEST_SNAPSHOT_DIR": str(tmp_path / "snaps"),
            "PROMPT_TEST_UPDATE_SNAPSHOTS": "yes",
            "PROMPT_TEST_REDACT_SECRETS": "1",
            "PROMPT_TEST_CACHE_DIR": str(tmp_path / "my_cache"),
            "PROMPT_TEST_CACHE_TTL_SECONDS": "120",
            "PROMPT_TEST_CACHE_MAX_ENTRIES": "250",
        }
        cfg_env = load_config(tmp_path, env=env)
        assert cfg_env.default_model == "anthropic:claude-3-5-haiku-latest"
        assert cfg_env.default_trials == 5
        assert cfg_env.cache.enabled is False
        assert cfg_env.cache.directory == tmp_path / "my_cache"
        assert cfg_env.cache.ttl_seconds == 120
        assert cfg_env.cache.max_entries == 250
        assert cfg_env.budget.max_session_usd == 1.25
        assert cfg_env.budget.max_test_usd == 0.25
        assert cfg_env.budget.warn_at_ratio == 0.9
        assert cfg_env.judge_model == "openai:gpt-4o-mini"
        assert cfg_env.embedding_model == "openai:text-embedding-3-small"
        assert cfg_env.default_temperature == 0.5
        assert cfg_env.request_timeout_seconds == 30.0
        assert cfg_env.max_retries == 4
        assert cfg_env.snapshot_dir == tmp_path / "snaps"
        assert cfg_env.update_snapshots is True
        assert cfg_env.redact_secrets is True

        # explicit overrides > env
        cfg_override = load_config(
            tmp_path,
            env=env,
            overrides={"default_model": "mock:echo", "default_trials": 1, "judge_model": None},
        )
        assert cfg_override.default_model == "mock:echo"
        assert cfg_override.default_trials == 1
        # None override is ignored
        assert cfg_override.judge_model == "openai:gpt-4o-mini"

    def test_nested_standalone_toml_and_explicit_path(self, tmp_path: Path) -> None:
        custom = tmp_path / "custom.toml"
        custom.write_text('[prompt_test]\ndefault_model = "mock:custom"\n', encoding="utf-8")
        cfg = load_config(tmp_path, config_path=custom, env={})
        assert cfg.default_model == "mock:custom"

        with pytest.raises(ConfigError, match="Config file not found"):
            load_config(tmp_path, config_path=tmp_path / "missing.toml", env={})

    def test_invalid_configs_raise_config_error(self, tmp_path: Path) -> None:
        bad_toml = tmp_path / "bad.toml"
        bad_toml.write_text("not = [valid toml", encoding="utf-8")
        with pytest.raises(ConfigError, match="Invalid TOML syntax"):
            load_config(tmp_path, config_path=bad_toml, env={})

        (tmp_path / "pyproject.toml").write_text('[tool]\nprompt_test = "bad"\n', encoding="utf-8")
        with pytest.raises(ConfigError, match="must be a TOML table"):
            load_config(tmp_path, env={})
        (tmp_path / "pyproject.toml").unlink()

        with pytest.raises(ConfigError, match="Invalid boolean"):
            load_config(tmp_path, env={"PROMPT_TEST_CACHE_ENABLED": "maybe"})

        with pytest.raises(ConfigError, match="Invalid integer"):
            load_config(tmp_path, env={"PROMPT_TEST_TRIALS": "abc"})

        with pytest.raises(ConfigError, match="Invalid float"):
            load_config(tmp_path, env={"PROMPT_TEST_TEMPERATURE": "hot"})

        with pytest.raises(ConfigError, match="Invalid prompt-test configuration"):
            load_config(tmp_path, env={}, overrides={"default_temperature": 99.0})

    def test_resolve_provider_api_key(self) -> None:
        env = {
            "OPENAI_API_KEY": "  sk-openai-val  ",
            "ANTHROPIC_API_KEY": "sk-ant-val",
            "GOOGLE_API_KEY": "google-fallback",
        }
        assert resolve_provider_api_key("openai", env=env) == "sk-openai-val"
        assert resolve_provider_api_key("anthropic", env=env) == "sk-ant-val"
        assert resolve_provider_api_key("gemini", env=env) == "google-fallback"
        assert (
            resolve_provider_api_key("gemini", env={**env, "GEMINI_API_KEY": "gemini-primary"})
            == "gemini-primary"
        )
        assert resolve_provider_api_key("ollama", env=env) is None
        assert resolve_provider_api_key("openai", env={"OPENAI_API_KEY": "   "}) is None

    @pytest.mark.parametrize(
        ("spec", "expected"),
        [
            ("openai:gpt-4o-mini", ("openai", "gpt-4o-mini")),
            ("anthropic:claude-3-5-haiku-latest", ("anthropic", "claude-3-5-haiku-latest")),
            ("gemini:gemini-2.5-flash", ("gemini", "gemini-2.5-flash")),
            ("ollama:llama3.2", ("ollama", "llama3.2")),
            ("mock:", ("mock", "default")),
            ("mock-echo", ("mock", "mock-echo")),
            ("gpt-4o", ("openai", "gpt-4o")),
            ("o3-mini", ("openai", "o3-mini")),
            ("claude-3-5-sonnet", ("anthropic", "claude-3-5-sonnet")),
            ("gemini-2.0-flash", ("gemini", "gemini-2.0-flash")),
            ("llama3.2:latest", ("ollama", "llama3.2:latest")),
        ],
    )
    def test_parse_model_spec(self, spec: str, expected: tuple[str, str]) -> None:
        assert parse_model_spec(spec) == expected

    def test_parse_model_spec_empty_raises(self) -> None:
        with pytest.raises(ConfigError, match="must not be empty"):
            parse_model_spec("   ")


class TestCosts:
    """Verify deterministic token pricing and cost estimation."""

    def test_model_pricing_validation(self) -> None:
        with pytest.raises(ValueError, match="input_per_million"):
            ModelPricing(input_per_million=-0.1, output_per_million=1.0)
        with pytest.raises(ValueError, match="output_per_million"):
            ModelPricing(input_per_million=0.1, output_per_million=-1.0)

    def test_get_model_pricing_exact_prefix_and_free(self) -> None:
        assert get_model_pricing("") is None
        assert get_model_pricing("unknown-model-xyz") is None

        gpt4o_mini = get_model_pricing("gpt-4o-mini")
        assert gpt4o_mini == ModelPricing(input_per_million=0.15, output_per_million=0.60)
        assert get_model_pricing("openai:gpt-4o-mini") == gpt4o_mini
        # Dated snapshot longest-prefix match (should match gpt-4o-mini, not gpt-4o)
        assert get_model_pricing("gpt-4o-mini-2024-07-18") == gpt4o_mini

        assert get_model_pricing("mock:anything") == ModelPricing(0.0, 0.0)
        assert get_model_pricing("ollama:llama3.2") == ModelPricing(0.0, 0.0)
        assert get_model_pricing("local:custom") == ModelPricing(0.0, 0.0)

    def test_estimate_cost_accuracy(self) -> None:
        usage = TokenUsage(prompt_tokens=1_000_000, completion_tokens=500_000)
        # gpt-4o-mini: $0.15/1M in + $0.60/1M out => 0.15 + 0.30 = 0.45
        assert estimate_cost("gpt-4o-mini", usage) == pytest.approx(0.45)
        assert estimate_cost("ollama:llama3.2", usage) == 0.0
        assert estimate_cost("unknown-model", usage) == 0.0

    def test_register_model_pricing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(MODEL_PRICING, "__sentinel__", ModelPricing(0.0, 0.0))
        try:
            registered = register_model_pricing("custom-llm", 2.0, 4.0)
            assert registered == ModelPricing(2.0, 4.0)
            assert get_model_pricing("custom-llm") == registered
            assert estimate_cost("custom-llm", TokenUsage(prompt_tokens=500_000)) == pytest.approx(
                1.0
            )
            with pytest.raises(ValueError, match="must not be empty"):
                register_model_pricing("   ", 1.0, 1.0)
        finally:
            MODEL_PRICING.pop("custom-llm", None)
