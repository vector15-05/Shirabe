"""Planning step: a cheap model drafts a JSON plan before the main model acts.

Runs on every turn (PLANNER_ENABLED) with MODEL_CHEAP and structured output.
The plan is advisory: it's injected into the main model's system prompt, and
the main model may deviate when tool results say otherwise. Any failure (API
error, invalid JSON, unknown skill) degrades to "no plan", never to a failed turn.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel, Field, ValidationError

from agent.llm import LLMClient, LLMError, Message, Usage
from agent.tools import clean_schema

MAX_STEPS = 6
MAX_STEP_CHARS = 160
MAX_TICKERS = 5
HISTORY_MESSAGES = 4  # recent user/assistant messages shown to the planner
HISTORY_CHARS = 300  # per message


class Plan(BaseModel):
    steps: list[str] = Field(default_factory=list, description="Ordered steps, each naming a tool")
    tickers: list[str] = Field(default_factory=list, description="Symbols or company names")
    skill: str | None = Field(default=None, description="Best matching skill name, or null")


PLAN_SCHEMA = clean_schema(Plan.model_json_schema())


@dataclass
class PlanResult:
    plan: Plan | None
    usage: Usage | None = None
    error: str | None = None


def format_plan(plan: Plan) -> str:
    """The system-prompt section that carries the plan to the main model."""
    lines = [
        "Plan for this request (from a planning step; follow it unless tool results "
        "show it's wrong or incomplete):"
    ]
    lines += [f"{i}. {s}" for i, s in enumerate(plan.steps, start=1)]
    if plan.skill:
        lines.append(f"Matching skill: {plan.skill} (call load_skill first).")
    return "\n".join(lines)


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


class Planner:
    def __init__(
        self,
        llm: LLMClient,
        model: str,
        instructions: str,
        tool_names: list[str],
        skill_index: dict[str, str] | None = None,
        watchlist_symbols: Callable[[], list[str]] = list,
    ) -> None:
        self.llm = llm
        self.model = model
        self.instructions = instructions
        self.tool_names = tool_names
        self.skill_index = skill_index or {}
        self.watchlist_symbols = watchlist_symbols

    def request_text(self, user_text: str, history: list[Message]) -> str:
        recent = [
            {"role": m.role, "text": _clip(m.text, HISTORY_CHARS)}
            for m in history[-HISTORY_MESSAGES:]
            if m.role in ("user", "assistant") and m.text
        ]
        payload = {
            "request": user_text,
            "recent_conversation": recent,
            "watchlist": self.watchlist_symbols(),
            "tools": self.tool_names,
            "skills": self.skill_index,
        }
        return json.dumps(payload, ensure_ascii=False, indent=1)

    def __call__(self, user_text: str, history: list[Message]) -> PlanResult:
        message = Message("user", text=self.request_text(user_text, history))
        try:
            resp = self.llm.generate(
                self.model, self.instructions, [message], json_schema=PLAN_SCHEMA
            )
        except LLMError as e:
            return PlanResult(None, error=f"planner unavailable: {e}")
        try:
            plan = Plan.model_validate_json(resp.text)
        except ValidationError:
            return PlanResult(None, resp.usage, error="planner returned invalid JSON")
        return PlanResult(self._sanitize(plan), resp.usage)

    def _sanitize(self, plan: Plan) -> Plan:
        skill = (plan.skill or "").strip().lower() or None
        return Plan(
            steps=[_clip(s, MAX_STEP_CHARS) for s in plan.steps if s.strip()][:MAX_STEPS],
            tickers=list(dict.fromkeys(t.strip() for t in plan.tickers if t.strip()))[:MAX_TICKERS],
            skill=skill if skill in self.skill_index else None,
        )
