"""Events the harness emits. The UI, the trace log and tests all consume these;
the harness itself never prints."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from agent.llm import Usage


@dataclass
class TurnStarted:
    user_text: str
    system_prompt_chars: int
    history_messages: int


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


Event = TurnStarted | LLMCalled | ToolStarted | ToolFinished | StepCapHit | AnswerReady | Error
Listener = Callable[[Event], None]
