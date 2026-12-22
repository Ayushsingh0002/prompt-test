"""Layered configuration loader for ``prompt-test``.

Configuration is resolved with clear, deterministic precedence (highest wins):

1. Explicit overrides (e.g. CLI flags or pytest options)
2. ``PROMPT_TEST_*`` environment variables
3. ``prompt_test.toml`` (or ``prompt-test.toml``) in the project directory
4. ``[tool.prompt_test]`` in ``pyproject.toml``
5. Built-in defaults from :class:`prompt_test.types.PromptTestConfig`

Provider API keys are never stored in :class:`PromptTestConfig`, logged, or
serialized. Use :func:`resolve_provider_api_key` to read credentials from the
environment only when constructing an optional cloud provider.
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from prompt_test.types import PromptTestConfig, PromptTestError

_PROVIDER_API_KEY_ENV_VARS: dict[str, tuple[str, ...]] = {
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "groq": ("GROQ_API_KEY",),
    "together": ("TOGETHER_API_KEY", "TOGETHERAI_API_KEY"),
    "vllm": ("VLLM_API_KEY",),
    "lmstudio": ("LMSTUDIO_API_KEY",),
}

_KNOWN_PROVIDERS: frozenset[str] = frozenset(
    {
        "mock",
        "ollama",
        "openai",
        "anthropic",
        "gemini",
        "groq",
        "together",
        "vllm",
        "lmstudio",
    }
)


class ConfigError(PromptTestError):
    """Raised when a configuration file or environment variable is invalid."""


def _parse_bool(raw: str, *, var_name: str) -> bool:
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    msg = f"Invalid boolean value for {var_name}: {raw!r}"
    raise ConfigError(msg)


def _parse_int(raw: str, *, var_name: str) -> int:
    try:
        return int(raw.strip())
    except ValueError as exc:
        msg = f"Invalid integer value for {var_name}: {raw!r}"
        raise ConfigError(msg) from exc


def _parse_float(raw: str, *, var_name: str) -> float:
    try:
        return float(raw.strip())
    except ValueError as exc:
        msg = f"Invalid float value for {var_name}: {raw!r}"
        raise ConfigError(msg) from exc


def _deep_merge(base: dict[str, Any], updates: Mapping[str, Any]) -> dict[str, Any]:
    """Return a new dict merging *updates* recursively into *base*."""
    merged: dict[str, Any] = dict(base)
    for key, value in updates.items():
        if value is None:
            continue
        existing = merged.get(key)
        if isinstance(existing, dict) and isinstance(value, Mapping):
            merged[key] = _deep_merge(existing, value)
        elif isinstance(value, Mapping):
            merged[key] = dict(value)
        else:
            merged[key] = value
    return merged


def _read_toml_file(path: Path) -> dict[str, Any]:
    try:
        raw_bytes = path.read_bytes()
        data = tomllib.loads(raw_bytes.decode("utf-8"))
    except OSError as exc:
        msg = f"Unable to read config file {path}: {exc}"
        raise ConfigError(msg) from exc
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        msg = f"Invalid TOML syntax in {path}: {exc}"
        raise ConfigError(msg) from exc
    return data


def _extract_pyproject_section(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    data = _read_toml_file(path)
    tool_section = data.get("tool")
    if not isinstance(tool_section, dict):
        return {}
    section = tool_section.get("prompt_test")
    if section is None:
        return {}
    if not isinstance(section, dict):
        msg = f"[tool.prompt_test] in {path} must be a TOML table."
        raise ConfigError(msg)
    return dict(section)


def _extract_standalone_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    data = _read_toml_file(path)
    # Allow either top-level keys or a [prompt_test] table inside prompt_test.toml
    nested = data.get("prompt_test")
    if isinstance(nested, dict) and len(data) == 1:
        return dict(nested)
    return data


def _load_env_overrides(env: Mapping[str, str]) -> dict[str, Any]:
    """Parse ``PROMPT_TEST_*`` environment variables into nested config overrides."""
    result: dict[str, Any] = {}
    cache_cfg: dict[str, Any] = {}
    budget_cfg: dict[str, Any] = {}

    if (
        val := env.get("PROMPT_TEST_DEFAULT_MODEL") or env.get("PROMPT_TEST_MODEL")
    ) is not None and val.strip():
        result["default_model"] = val.strip()

    if (val := env.get("PROMPT_TEST_JUDGE_MODEL")) is not None and val.strip():
        result["judge_model"] = val.strip()

    if (val := env.get("PROMPT_TEST_EMBEDDING_MODEL")) is not None and val.strip():
        result["embedding_model"] = val.strip()

    temp_var = (
        "PROMPT_TEST_DEFAULT_TEMPERATURE"
        if "PROMPT_TEST_DEFAULT_TEMPERATURE" in env
        else "PROMPT_TEST_TEMPERATURE"
    )
    if (val := env.get(temp_var)) is not None and val.strip():
        result["default_temperature"] = _parse_float(val, var_name=temp_var)

    trials_var = (
        "PROMPT_TEST_DEFAULT_TRIALS"
        if "PROMPT_TEST_DEFAULT_TRIALS" in env
        else "PROMPT_TEST_TRIALS"
    )
    if (val := env.get(trials_var)) is not None and val.strip():
        result["default_trials"] = _parse_int(val, var_name=trials_var)

    timeout_var = (
        "PROMPT_TEST_REQUEST_TIMEOUT_SECONDS"
        if "PROMPT_TEST_REQUEST_TIMEOUT_SECONDS" in env
        else "PROMPT_TEST_TIMEOUT"
    )
    if (val := env.get(timeout_var)) is not None and val.strip():
        result["request_timeout_seconds"] = _parse_float(val, var_name=timeout_var)

    if (val := env.get("PROMPT_TEST_MAX_RETRIES")) is not None and val.strip():
        result["max_retries"] = _parse_int(val, var_name="PROMPT_TEST_MAX_RETRIES")

    if (val := env.get("PROMPT_TEST_SNAPSHOT_DIR")) is not None and val.strip():
        result["snapshot_dir"] = Path(val.strip())

    if (val := env.get("PROMPT_TEST_UPDATE_SNAPSHOTS")) is not None and val.strip():
        result["update_snapshots"] = _parse_bool(val, var_name="PROMPT_TEST_UPDATE_SNAPSHOTS")

    if (val := env.get("PROMPT_TEST_REDACT_SECRETS")) is not None and val.strip():
        result["redact_secrets"] = _parse_bool(val, var_name="PROMPT_TEST_REDACT_SECRETS")

    # Cache env vars
    if (val := env.get("PROMPT_TEST_CACHE_ENABLED")) is not None and val.strip():
        cache_cfg["enabled"] = _parse_bool(val, var_name="PROMPT_TEST_CACHE_ENABLED")
    elif (val := env.get("PROMPT_TEST_NO_CACHE")) is not None and val.strip():
        cache_cfg["enabled"] = not _parse_bool(val, var_name="PROMPT_TEST_NO_CACHE")

    cache_dir_var = (
        "PROMPT_TEST_CACHE_DIRECTORY"
        if "PROMPT_TEST_CACHE_DIRECTORY" in env
        else "PROMPT_TEST_CACHE_DIR"
    )
    if (val := env.get(cache_dir_var)) is not None and val.strip():
        cache_cfg["directory"] = Path(val.strip())

    if (val := env.get("PROMPT_TEST_CACHE_TTL_SECONDS")) is not None and val.strip():
        cache_cfg["ttl_seconds"] = _parse_int(val, var_name="PROMPT_TEST_CACHE_TTL_SECONDS")

    if (val := env.get("PROMPT_TEST_CACHE_MAX_ENTRIES")) is not None and val.strip():
        cache_cfg["max_entries"] = _parse_int(val, var_name="PROMPT_TEST_CACHE_MAX_ENTRIES")

    # Budget env vars
    max_session_var = (
        "PROMPT_TEST_BUDGET_MAX_SESSION_USD"
        if "PROMPT_TEST_BUDGET_MAX_SESSION_USD" in env
        else "PROMPT_TEST_MAX_COST"
    )
    if (val := env.get(max_session_var)) is not None and val.strip():
        budget_cfg["max_session_usd"] = _parse_float(val, var_name=max_session_var)

    if (val := env.get("PROMPT_TEST_BUDGET_MAX_TEST_USD")) is not None and val.strip():
        budget_cfg["max_test_usd"] = _parse_float(val, var_name="PROMPT_TEST_BUDGET_MAX_TEST_USD")

    if (val := env.get("PROMPT_TEST_BUDGET_WARN_AT_RATIO")) is not None and val.strip():
        budget_cfg["warn_at_ratio"] = _parse_float(val, var_name="PROMPT_TEST_BUDGET_WARN_AT_RATIO")

    if cache_cfg:
        result["cache"] = cache_cfg
    if budget_cfg:
        result["budget"] = budget_cfg

    return result


def load_config(
    project_dir: Path | str | None = None,
    *,
    config_path: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> PromptTestConfig:
    """Load and merge ``prompt-test`` configuration from all layers.

    Precedence (highest to lowest):
        ``overrides`` > ``env`` > ``prompt_test.toml`` (or ``prompt-test.toml``)
        > ``pyproject.toml`` ``[tool.prompt_test]`` > defaults.

    Args:
        project_dir: Directory to search for ``pyproject.toml`` and
            ``prompt_test.toml``. Defaults to current working directory.
        config_path: Optional explicit path to a standalone TOML config file.
        env: Environment variable mapping. Defaults to ``os.environ``.
        overrides: Highest-precedence override mapping (e.g. CLI flags).

    Returns:
        A validated :class:`PromptTestConfig` instance.
    """
    base_dir = Path(project_dir) if project_dir is not None else Path.cwd()
    effective_env = os.environ if env is None else env

    merged: dict[str, Any] = {}

    # 1. pyproject.toml [tool.prompt_test]
    pyproject_data = _extract_pyproject_section(base_dir / "pyproject.toml")
    merged = _deep_merge(merged, pyproject_data)

    # 2. Standalone prompt_test.toml (or prompt-test.toml / explicit config_path)
    if config_path is not None:
        explicit_path = Path(config_path)
        if not explicit_path.is_file():
            msg = f"Config file not found: {explicit_path}"
            raise ConfigError(msg)
        merged = _deep_merge(merged, _extract_standalone_toml(explicit_path))
    else:
        for filename in ("prompt-test.toml", "prompt_test.toml"):
            candidate = base_dir / filename
            if candidate.is_file():
                merged = _deep_merge(merged, _extract_standalone_toml(candidate))

    # 3. Environment variables
    env_data = _load_env_overrides(effective_env)
    merged = _deep_merge(merged, env_data)

    # 4. Explicit CLI / programmatic overrides
    if overrides:
        merged = _deep_merge(merged, overrides)

    try:
        return PromptTestConfig.model_validate(merged)
    except Exception as exc:
        msg = f"Invalid prompt-test configuration: {exc}"
        raise ConfigError(msg) from exc


def resolve_provider_api_key(
    provider: str,
    *,
    env: Mapping[str, str] | None = None,
) -> str | None:
    """Resolve an API key for *provider* from environment variables.

    Secrets are read on demand and never cached in :class:`PromptTestConfig`.

    Args:
        provider: Provider name (e.g. ``"openai"``, ``"anthropic"``, ``"gemini"``).
        env: Optional environment mapping (defaults to ``os.environ``).

    Returns:
        The resolved API key string, or ``None`` if not set.
    """
    effective_env = os.environ if env is None else env
    env_vars = _PROVIDER_API_KEY_ENV_VARS.get(provider.strip().lower(), ())
    for var_name in env_vars:
        value = effective_env.get(var_name)
        if value is not None and value.strip():
            return value.strip()
    return None


def parse_model_spec(spec: str, *, default_provider: str = "ollama") -> tuple[str, str]:
    """Parse a ``"provider:model"`` string into ``(provider_name, model_name)``.

    If *spec* does not include a known provider prefix, the provider is inferred
    from common model prefixes (``gpt-*`` / ``o1*`` / ``o3*`` -> ``openai``,
    ``claude-*`` -> ``anthropic``, ``gemini-*`` -> ``gemini``, ``mock*`` -> ``mock``)
    and otherwise falls back to *default_provider*.
    """
    cleaned = spec.strip()
    if not cleaned:
        msg = "Model specification must not be empty."
        raise ConfigError(msg)

    if ":" in cleaned:
        prefix, remainder = cleaned.split(":", 1)
        provider_candidate = prefix.strip().lower()
        if provider_candidate in _KNOWN_PROVIDERS:
            return provider_candidate, remainder.strip() or "default"

    lowered = cleaned.lower()
    if lowered.startswith(("mock", "echo")):
        return "mock", cleaned
    if lowered.startswith(("gpt-", "o1", "o3", "text-embedding-3")):
        return "openai", cleaned
    if lowered.startswith("claude-"):
        return "anthropic", cleaned
    if lowered.startswith(("gemini-", "text-embedding-004")):
        return "gemini", cleaned

    return default_provider.strip().lower(), cleaned
