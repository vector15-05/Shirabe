"""Skill system: markdown playbooks the model loads on demand.

Each skills/<name>.md starts with YAML frontmatter (name, description). Only the
index (name + one-line description) goes in the system prompt; the model calls
load_skill(name) to pull the full instructions when a request matches. This
keeps the always-on prompt small while still giving the model detailed
procedures for common jobs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from agent.config import PROJECT_ROOT
from agent.tools import Registry, Tool

SKILLS_DIR = PROJECT_ROOT / "skills"
MAX_SKILL_CHARS = 2000  # body limit: skills must stay cheap to load
MAX_DESCRIPTION_CHARS = 160
NAME_RE = re.compile(r"^[a-z][a-z0-9-]{1,40}$")
_FRONTMATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n(.*)\Z", re.S)


class SkillError(ValueError):
    """A skill file is malformed."""


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    body: str
    path: Path


def parse_skill(path: Path) -> Skill:
    text = path.read_text(encoding="utf-8")
    m = _FRONTMATTER.match(text)
    if not m:
        raise SkillError(f"{path.name}: missing '---' frontmatter")
    try:
        meta = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError as e:
        raise SkillError(f"{path.name}: bad frontmatter: {e}") from None
    name = str(meta.get("name", "")).strip()
    description = " ".join(str(meta.get("description", "")).split())
    body = m.group(2).strip()
    if not NAME_RE.match(name):
        raise SkillError(f"{path.name}: name must be lowercase-with-dashes, got {name!r}")
    if name != path.stem:
        raise SkillError(f"{path.name}: name {name!r} must match the file name")
    if not description or len(description) > MAX_DESCRIPTION_CHARS:
        raise SkillError(f"{path.name}: description must be 1-{MAX_DESCRIPTION_CHARS} chars")
    if not body or len(body) > MAX_SKILL_CHARS:
        raise SkillError(f"{path.name}: body must be 1-{MAX_SKILL_CHARS} chars, is {len(body)}")
    return Skill(name, description, body, path)


class SkillLibrary:
    def __init__(self, skills_dir: Path = SKILLS_DIR) -> None:
        self.skills: dict[str, Skill] = {}
        for path in sorted(skills_dir.glob("*.md")):
            skill = parse_skill(path)
            self.skills[skill.name] = skill

    def names(self) -> list[str]:
        return list(self.skills)

    def descriptions(self) -> dict[str, str]:
        return {s.name: s.description for s in self.skills.values()}

    def index_text(self) -> str:
        """The system-prompt section: one line per skill."""
        if not self.skills:
            return ""
        lines = [
            "Skills (step-by-step playbooks). When a request matches one, call "
            "load_skill(name) first and follow it:"
        ]
        lines += [f"- {s.name}: {s.description}" for s in self.skills.values()]
        return "\n".join(lines)


class LoadSkillArgs(BaseModel):
    name: str = Field(min_length=1, max_length=50, description="Skill name from the index")


def register_skill_tool(reg: Registry, library: SkillLibrary) -> None:
    def load_skill(a: LoadSkillArgs) -> dict:
        skill = library.skills.get(a.name.strip().lower())
        if skill is None:
            return {"error": f"unknown skill {a.name!r}", "available": library.names()}
        return {"name": skill.name, "instructions": skill.body}

    reg.register(
        Tool(
            "load_skill",
            "Load a skill's full instructions (see the skill index).",
            LoadSkillArgs,
            load_skill,
        )
    )
