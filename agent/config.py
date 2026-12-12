"""Settings loaded from the environment (and an optional .env file).

Everything tunable lives here so the rest of the code never reads os.environ.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MARKETS = ("IN", "US")


class ConfigError(ValueError):
    """Raised when a setting is missing or malformed."""


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str
    model_main: str
    model_cheap: str
    model_embed: str
    embed_dim: int
    max_steps: int
    tool_result_max_chars: int
    history_turns: int
    default_market: str
    planner_enabled: bool
    rag_enabled: bool
    skills_enabled: bool
    fred_api_key: str | None
    data_dir: Path
    llm_max_rpm: int | None = None
    system_prompt_max_chars: int = 7000
    daily_limits: dict[str, int] | None = None  # model -> requests/day, for /usage

    @property
    def db_path(self) -> Path:
        return self.data_dir / "agent.db"

    @property
    def traces_dir(self) -> Path:
        return self.data_dir / "traces"

    def require_llm(self) -> None:
        """Fail fast with a clear message before the first Gemini call."""
        missing = [
            name
            for name, value in (
                ("GEMINI_API_KEY", self.gemini_api_key),
                ("MODEL_MAIN", self.model_main),
                ("MODEL_CHEAP", self.model_cheap),
                ("MODEL_EMBED", self.model_embed),
            )
            if not value
        ]
        if missing:
            raise ConfigError(f"Missing in .env: {', '.join(missing)} (see .env.example)")


def _int(env: dict[str, str], key: str, default: int, minimum: int = 1) -> int:
    raw = env.get(key) or str(default)
    try:
        value = int(raw)
    except ValueError:
        raise ConfigError(f"{key} must be an integer, got {raw!r}") from None
    if value < minimum:
        raise ConfigError(f"{key} must be >= {minimum}, got {value}")
    return value


def _bool(env: dict[str, str], key: str, default: bool) -> bool:
    raw = (env.get(key) or "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ConfigError(f"{key} must be true/false, got {raw!r}")


def _limits(raw: str) -> dict[str, int]:
    """'model-a=250, model-b=1000' -> {"model-a": 250, "model-b": 1000}."""
    out: dict[str, int] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        model, sep, value = item.partition("=")
        if not sep or not model.strip() or not value.strip().isdigit():
            raise ConfigError(f"DAILY_LIMITS entries must look like model=123, got {item!r}")
        out[model.strip()] = int(value)
    return out


def load_settings(env_file: Path | str | None = None, use_os_env: bool = True) -> Settings:
    """Build Settings from a .env file, overridden by real environment variables.

    env_file defaults to <project root>/.env; a missing file is fine.
    Tests pass use_os_env=False to stay isolated from the shell.
    """
    path = Path(env_file) if env_file else PROJECT_ROOT / ".env"
    env: dict[str, str] = (
        {k: v for k, v in dotenv_values(path).items() if v is not None} if path.exists() else {}
    )
    if use_os_env:
        env.update(os.environ)

    market = (env.get("DEFAULT_MARKET") or "IN").strip().upper()
    if market not in MARKETS:
        raise ConfigError(f"DEFAULT_MARKET must be one of {MARKETS}, got {market!r}")

    data_dir = Path(env.get("DATA_DIR") or "data")
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir

    return Settings(
        gemini_api_key=env.get("GEMINI_API_KEY", "").strip(),
        model_main=env.get("MODEL_MAIN", "").strip(),
        model_cheap=env.get("MODEL_CHEAP", "").strip(),
        model_embed=env.get("MODEL_EMBED", "").strip(),
        embed_dim=_int(env, "EMBED_DIM", 768),
        max_steps=_int(env, "MAX_STEPS", 8),
        tool_result_max_chars=_int(env, "TOOL_RESULT_MAX_CHARS", 4000, minimum=200),
        history_turns=_int(env, "HISTORY_TURNS", 6, minimum=0),
        default_market=market,
        planner_enabled=_bool(env, "PLANNER_ENABLED", True),
        rag_enabled=_bool(env, "RAG_ENABLED", True),
        skills_enabled=_bool(env, "SKILLS_ENABLED", True),
        fred_api_key=(env.get("FRED_API_KEY") or "").strip() or None,
        data_dir=data_dir,
        llm_max_rpm=_int(env, "LLM_MAX_RPM", 0, minimum=0) or None,
        system_prompt_max_chars=_int(env, "SYSTEM_PROMPT_MAX_CHARS", 7000, minimum=2000),
        daily_limits=_limits(env.get("DAILY_LIMITS", "")),
    )
