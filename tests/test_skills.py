import json
import re

import pytest

from agent.market import MarketData
from agent.memory import Memory
from agent.memory_tools import register_memory_tools
from agent.skills import (
    MAX_SKILL_CHARS,
    SkillError,
    SkillLibrary,
    parse_skill,
    register_skill_tool,
)
from agent.tools import build_registry
from tests.fakes import FakeFetcher


@pytest.fixture
def full_registry():
    md = MarketData(FakeFetcher())
    mem = Memory(":memory:")
    reg = build_registry(md)
    register_memory_tools(reg, md, mem)
    register_skill_tool(reg, SkillLibrary())
    yield reg
    mem.close()


def write(tmp_path, name, text):
    p = tmp_path / f"{name}.md"
    p.write_text(text, encoding="utf-8")
    return p


GOOD = "---\nname: demo\ndescription: A demo skill.\n---\nDo the thing.\n"


# --- the real skills ----------------------------------------------------------------------


def test_starter_skills_load():
    lib = SkillLibrary()
    assert lib.names() == ["compare-stocks", "explain-move", "thesis-check", "weekly-recap"]
    assert all(len(s.body) <= MAX_SKILL_CHARS for s in lib.skills.values())


def test_skills_only_mention_real_tools(full_registry):
    tools = set(full_registry.names())
    tool_like = re.compile(r"\b[a-z]+_[a-z_]+\b")
    known_non_tools = {"with_prices", "also_listed_as", "return_in_usd_pct", "return_in_inr_pct",
                       "vs_benchmarks", "as_of"}  # fmt: skip
    for skill in SkillLibrary().skills.values():
        mentioned = set(tool_like.findall(skill.body)) - known_non_tools
        assert mentioned <= tools, (skill.name, mentioned - tools)


def test_index_text_lists_every_skill():
    text = SkillLibrary().index_text()
    assert "call load_skill(name)" in text
    for name in ("compare-stocks", "explain-move", "thesis-check", "weekly-recap"):
        assert f"- {name}: " in text


def test_all_tool_specs_fit_budget(full_registry):
    specs = full_registry.specs()
    assert len(specs) == 13
    assert len(json.dumps(specs)) < 6500  # ~1.6k tokens, sent with every main-model call


# --- parsing ---------------------------------------------------------------------------------


def test_parse_good_skill(tmp_path):
    s = parse_skill(write(tmp_path, "demo", GOOD))
    assert (s.name, s.description, s.body) == ("demo", "A demo skill.", "Do the thing.")


@pytest.mark.parametrize(
    "name, text, msg",
    [
        ("demo", "no frontmatter", "missing '---' frontmatter"),
        ("demo", "---\nname: [oops\n---\nbody", "bad frontmatter"),
        ("Demo", "---\nname: Demo\ndescription: d\n---\nb", "lowercase-with-dashes"),
        ("demo", "---\nname: other\ndescription: d\n---\nb", "must match the file name"),
        ("demo", "---\nname: demo\n---\nb", "description must be"),
        ("demo", f"---\nname: demo\ndescription: d\n---\n{'x' * 2001}", "body must be"),
    ],
)
def test_parse_errors(tmp_path, name, text, msg):
    with pytest.raises(SkillError, match=msg):
        parse_skill(write(tmp_path, name, text))


def test_empty_library(tmp_path):
    lib = SkillLibrary(tmp_path)
    assert lib.names() == [] and lib.index_text() == ""


# --- load_skill tool -------------------------------------------------------------------------


def test_load_skill_tool(full_registry):
    out = full_registry.execute("load_skill", {"name": " Explain-Move "})
    assert out["name"] == "explain-move" and "get_news" in out["instructions"]
    bad = full_registry.execute("load_skill", {"name": "day-trade"})
    assert bad["error"] == "unknown skill 'day-trade'" and "thesis-check" in bad["available"]
