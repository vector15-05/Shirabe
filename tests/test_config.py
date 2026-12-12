from pathlib import Path

import pytest

from agent.config import PROJECT_ROOT, ConfigError, load_settings


def write_env(tmp_path: Path, text: str) -> Path:
    path = tmp_path / ".env"
    path.write_text(text)
    return path


def test_example_env_loads_with_defaults():
    s = load_settings(PROJECT_ROOT / ".env.example", use_os_env=False)
    assert s.max_steps == 8
    assert s.tool_result_max_chars == 4000
    assert s.history_turns == 6
    assert s.embed_dim == 768
    assert s.default_market == "IN"
    assert s.planner_enabled and s.rag_enabled and s.skills_enabled
    assert s.fred_api_key is None
    # inline comments in .env.example must not leak into values
    assert s.model_main == ""
    assert s.db_path == PROJECT_ROOT / "data" / "agent.db"


def test_values_and_switches_parse(tmp_path):
    env = write_env(
        tmp_path,
        "GEMINI_API_KEY=k\nMODEL_MAIN=m\nMODEL_CHEAP=c\nMODEL_EMBED=e\n"
        "MAX_STEPS=3\nDEFAULT_MARKET=us\nPLANNER_ENABLED=false\n"
        f"DATA_DIR={tmp_path / 'd'}\n",
    )
    s = load_settings(env, use_os_env=False)
    assert s.max_steps == 3
    assert s.default_market == "US"
    assert s.planner_enabled is False
    assert s.traces_dir == tmp_path / "d" / "traces"
    s.require_llm()  # all present: no error


def test_missing_llm_settings_reported(tmp_path):
    s = load_settings(write_env(tmp_path, "MODEL_MAIN=m\n"), use_os_env=False)
    with pytest.raises(ConfigError, match="GEMINI_API_KEY.*MODEL_CHEAP.*MODEL_EMBED"):
        s.require_llm()


@pytest.mark.parametrize(
    "line",
    ["MAX_STEPS=abc", "MAX_STEPS=0", "DEFAULT_MARKET=JP", "RAG_ENABLED=maybe"],
)
def test_bad_values_rejected(tmp_path, line):
    with pytest.raises(ConfigError):
        load_settings(write_env(tmp_path, line + "\n"), use_os_env=False)


def test_os_env_overrides_file(tmp_path, monkeypatch):
    monkeypatch.setenv("MAX_STEPS", "5")
    s = load_settings(write_env(tmp_path, "MAX_STEPS=3\n"))
    assert s.max_steps == 5


def test_llm_max_rpm(tmp_path):
    assert load_settings(write_env(tmp_path, ""), use_os_env=False).llm_max_rpm is None
    assert (
        load_settings(write_env(tmp_path, "LLM_MAX_RPM=0\n"), use_os_env=False).llm_max_rpm is None
    )
    assert (
        load_settings(write_env(tmp_path, "LLM_MAX_RPM=10\n"), use_os_env=False).llm_max_rpm == 10
    )
