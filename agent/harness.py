"""The agent loop: a hand-written tool-calling harness.

One step = one LLM call. Each turn:
  1. send system prompt + history + user message (+ tool specs)
  2. if the model calls tools, run them (results truncated, errors returned as
     data) and loop; otherwise the text is the answer
  3. at the step cap, make one last call with tools disabled to force an answer
  4. commit only the user message and final answer to history (tool chatter is
     dropped) and trim history to the last N turns
A failed or interrupted turn leaves history untouched.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import asdict

from agent.context import BuiltPrompt, ContextBuilder
from agent.events import (
    AnswerReady,
    Error,
    Event,
    Listener,
    LLMCalled,
    PlanCreated,
    PromptBuilt,
    StepCapHit,
    ToolFinished,
    ToolStarted,
    TurnStarted,
)
from agent.llm import LLMClient, LLMError, Message, RateLimitError, ToolResult, Usage
from agent.planner import Plan, PlanResult, format_plan
from agent.tools import Registry

log = logging.getLogger("shirabe.harness")

STEP_CAP_FALLBACK = (
    "I couldn't finish this within the step limit. Try a narrower question "
    "(e.g. one stock or one period at a time)."
)


def add_usage(totals: dict[str, Usage], u: Usage) -> None:
    t = totals.setdefault(u.model, Usage(u.model, calls=0))
    t.input_tokens += u.input_tokens
    t.output_tokens += u.output_tokens
    t.thinking_tokens += u.thinking_tokens
    t.calls += u.calls


def truncate_result(result: dict, limit: int) -> tuple[dict, int, bool]:
    """Cap a tool result's JSON size. Returns (result_for_model, original_size, truncated)."""
    text = json.dumps(result, ensure_ascii=False, default=str)
    if len(text) <= limit:
        return result, len(text), False
    cut = len(text) - limit
    return (
        {"truncated_result": text[:limit], "note": f"truncated {cut} chars; ask for less data"},
        len(text),
        True,
    )


class Agent:
    def __init__(
        self,
        llm: LLMClient,
        registry: Registry,
        model: str,
        system_prompt: Callable[[], str] | ContextBuilder,
        max_steps: int = 8,
        tool_result_max_chars: int = 4000,
        history_turns: int = 6,
        listeners: list[Listener] | None = None,
        planner: Callable[[str, list[Message]], PlanResult] | None = None,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.model = model
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.tool_result_max_chars = tool_result_max_chars
        self.history_turns = history_turns
        self.listeners: list[Listener] = list(listeners or [])
        self.history: list[Message] = []
        self.session_usage: dict[str, Usage] = {}
        self.planner = planner
        self.last_plan: Plan | None = None
        self.last_prompt: BuiltPrompt | None = None

    # --- events ----------------------------------------------------------------------

    def emit(self, event: Event) -> None:
        for listener in self.listeners:
            try:
                listener(event)
            except Exception:  # a broken listener must not break the turn
                log.exception("listener failed on %s", type(event).__name__)

    # --- the loop ----------------------------------------------------------------------

    def run_turn(self, user_text: str) -> str | None:
        """Run one user turn. Returns the answer, or None if the LLM call failed."""
        tools = self.registry.specs()
        messages = [*self.history, Message("user", text=user_text)]
        turn_usage: dict[str, Usage] = {}
        self.emit(TurnStarted(user_text, len(self.history)))
        plan = self._plan(user_text, turn_usage)
        built = self._build_prompt(plan)
        self.last_prompt = built
        self.emit(PromptBuilt(built.chars, [asdict(p) for p in built.parts]))
        system = built.text

        try:
            answer, steps = self._loop(system, tools, messages, turn_usage)
        except LLMError as e:
            limited = isinstance(e, RateLimitError)
            self.emit(Error(str(e), limited, limited and e.quota_exhausted))
            return None

        self.history += [Message("user", text=user_text), Message("assistant", text=answer)]
        keep = 2 * self.history_turns
        self.history = self.history[-keep:] if keep else []
        self.emit(AnswerReady(answer, steps, turn_usage))
        return answer

    def _plan(self, user_text: str, turn_usage: dict[str, Usage]) -> Plan | None:
        """Run the planner (if any). Returns a non-empty plan or None."""
        self.last_plan = None
        if self.planner is None:
            return None
        result = self.planner(user_text, self.history)
        if result.usage is not None:
            add_usage(turn_usage, result.usage)
            add_usage(self.session_usage, result.usage)
        plan = result.plan
        self.emit(PlanCreated(plan.model_dump() if plan else None, result.error, result.usage))
        if plan is None or not (plan.steps or plan.skill):
            return None
        self.last_plan = plan
        return plan

    def _build_prompt(self, plan: Plan | None) -> BuiltPrompt:
        """Budgeted build via ContextBuilder; a plain callable gets the plan appended."""
        if isinstance(self.system_prompt, ContextBuilder):
            return self.system_prompt.build(plan)
        text = self.system_prompt()
        if plan is not None:
            text = f"{text}\n\n{format_plan(plan)}"
        return BuiltPrompt(text)

    def _call(self, step, system, tools, messages, tool_mode, turn_usage):
        resp = self.llm.generate(self.model, system, messages, tools, tool_mode=tool_mode)
        add_usage(turn_usage, resp.usage)
        add_usage(self.session_usage, resp.usage)
        self.emit(LLMCalled(step, resp.usage.model, tool_mode, resp.usage, len(resp.tool_calls)))
        return resp

    def _loop(self, system, tools, messages, turn_usage) -> tuple[str, int]:
        for step in range(1, self.max_steps + 1):
            resp = self._call(step, system, tools, messages, "auto", turn_usage)
            if not resp.tool_calls:
                return resp.text or "(no answer)", step
            messages.append(resp.message)
            messages.append(Message("tool", tool_results=self._run_tools(resp.tool_calls)))

        self.emit(StepCapHit(self.max_steps))
        resp = self._call(self.max_steps + 1, system, tools, messages, "none", turn_usage)
        return resp.text or STEP_CAP_FALLBACK, self.max_steps + 1

    def _run_tools(self, calls) -> list[ToolResult]:
        results = []
        for call in calls:
            self.emit(ToolStarted(call.name, call.args))
            start = time.perf_counter()
            raw = self.registry.execute(call.name, call.args)
            duration_ms = int((time.perf_counter() - start) * 1000)
            shown, size, truncated = truncate_result(raw, self.tool_result_max_chars)
            self.emit(
                ToolFinished(
                    call.name,
                    call.args,
                    ok="error" not in raw,
                    duration_ms=duration_ms,
                    size=size,
                    truncated=truncated,
                    result=shown,
                )
            )
            results.append(ToolResult(call.id, call.name, shown))
        return results

    def clear_history(self) -> None:
        self.history = []
