"""Events the harness emits. The UI, the trace log and tests all consume these;
the harness itself never prints."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from agent.llm import Usage


@dataclass
class TurnStarted:
    user_text: str
    history_messages: int


@dataclass
class PromptBuilt:
    """The system prompt for this turn: total size and each part's size/trim level."""

    chars: int
    parts: list[dict] = field(default_factory=list)  # PartReport fields per part


@dataclass
class PlanCreated:
    plan: dict | None  # {"steps", "tickers", "skill"}, or None if planning failed
    error: str | None = None
    usage: Usage | None = None


@dataclass
class LLMCalled:
    step: int
    model: str
    tool_mode: str
    usage: Usage
    tool_calls: int


@dataclass
class ToolStarted:
    name: str
    args: dict


@dataclass
class ToolFinished:
    name: str
    args: dict
    ok: bool
    duration_ms: int
    size: int  # chars of the JSON result before truncation
    truncated: bool
    result: dict  # what the model actually saw (post-truncation)


@dataclass
class StepCapHit:
    steps: int


@dataclass
class AnswerReady:
    text: str
    steps: int
    usage: dict[str, Usage] = field(default_factory=dict)  # this turn, per model


@dataclass
class Error:
    message: str
    rate_limited: bool = False
    quota_exhausted: bool = False  # daily quota used up: retrying today won't help


Event = (
    TurnStarted
    | PlanCreated
    | PromptBuilt
    | LLMCalled
    | ToolStarted
    | ToolFinished
    | StepCapHit
    | AnswerReady
    | Error
)
Listener = Callable[[Event], None]
