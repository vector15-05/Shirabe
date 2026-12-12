from datetime import datetime

import pytest
from pydantic import BaseModel

from agent import events as ev
from agent.context import build_system_prompt, load_prompt
from agent.harness import STEP_CAP_FALLBACK, Agent, truncate_result
from agent.llm import FakeLLM, LLMError, Message, Usage
from agent.market import IST
from agent.tools import Registry, Tool


class EchoArgs(BaseModel):
    x: str = "hi"


def registry() -> Registry:
    r = Registry()
    r.register(Tool("echo", "echo x", EchoArgs, lambda a: {"echo": a.x}))
    r.register(Tool("boom", "fails", EchoArgs, lambda a: 1 / 0))
    r.register(Tool("big", "large output", EchoArgs, lambda a: {"data": "x" * 10_000}))
    return r


def make(script, **kw):
    fake = FakeLLM(script)
    events: list = []
    agent = Agent(
        fake,
        registry(),
        model="main",
        system_prompt=lambda: "SYSTEM",
        listeners=[events.append],
        **kw,
    )
    return agent, fake, events


def of(events, kind):
    return [e for e in events if isinstance(e, kind)]


def test_direct_answer():
    agent, fake, events = make([FakeLLM.reply("Hello")])
    assert agent.run_turn("hi") == "Hello"
    assert [m.role for m in agent.history] == ["user", "assistant"]
    assert fake.requests[0]["system"] == "SYSTEM" and fake.requests[0]["tool_mode"] == "auto"
    assert {t["name"] for t in fake.requests[0]["tools"]} == {"echo", "boom", "big"}
    done = of(events, ev.AnswerReady)[0]
    assert done.steps == 1 and done.text == "Hello"
    assert isinstance(events[0], ev.TurnStarted)
    assert of(events, ev.PromptBuilt)[0].chars == 6


def test_tool_call_then_answer_sends_result_back():
    agent, fake, events = make([FakeLLM.call(("echo", {"x": "a"})), FakeLLM.reply("ok")])
    assert agent.run_turn("q") == "ok"
    second = fake.requests[1]["messages"]
    assert [m.role for m in second] == ["user", "assistant", "tool"]
    assert second[2].tool_results[0].content == {"echo": "a"}
    assert second[2].tool_results[0].call_id == second[1].tool_calls[0].id
    fin = of(events, ev.ToolFinished)[0]
    assert fin.ok and fin.name == "echo" and not fin.truncated
    assert of(events, ev.AnswerReady)[0].steps == 2


def test_parallel_calls_are_one_step():
    agent, fake, events = make(
        [FakeLLM.call(("echo", {"x": "a"}), ("echo", {"x": "b"})), FakeLLM.reply("ok")]
    )
    agent.run_turn("q")
    tool_msg = fake.requests[1]["messages"][-1]
    assert [r.content["echo"] for r in tool_msg.tool_results] == ["a", "b"]
    assert len(of(events, ev.LLMCalled)) == 2


def test_tool_error_is_returned_to_model():
    agent, fake, events = make([FakeLLM.call(("boom", {})), FakeLLM.reply("sorry")])
    assert agent.run_turn("q") == "sorry"
    result = fake.requests[1]["messages"][-1].tool_results[0].content
    assert result == {"error": "internal error in boom: ZeroDivisionError"}
    assert of(events, ev.ToolFinished)[0].ok is False


def test_unknown_tool_and_bad_args_returned_to_model():
    agent, fake, _ = make([FakeLLM.call(("nope", {}), ("echo", {"x": 5})), FakeLLM.reply("ok")])
    agent.run_turn("q")
    a, b = (r.content for r in fake.requests[1]["messages"][-1].tool_results)
    assert a["error"].startswith("unknown tool") and b["error"].startswith("invalid arguments")


def test_large_result_truncated():
    agent, fake, events = make(
        [FakeLLM.call(("big", {})), FakeLLM.reply("ok")], tool_result_max_chars=500
    )
    agent.run_turn("q")
    seen = fake.requests[1]["messages"][-1].tool_results[0].content
    assert len(seen["truncated_result"]) == 500 and "truncated" in seen["note"]
    fin = of(events, ev.ToolFinished)[0]
    assert fin.truncated and fin.size > 10_000


def test_step_cap_forces_final_answer_without_tools():
    loop = [FakeLLM.call(("echo", {})) for _ in range(3)]
    agent, fake, events = make([*loop, FakeLLM.reply("best effort")], max_steps=3)
    assert agent.run_turn("q") == "best effort"
    assert [r["tool_mode"] for r in fake.requests] == ["auto", "auto", "auto", "none"]
    assert of(events, ev.StepCapHit)[0].steps == 3
    assert of(events, ev.AnswerReady)[0].steps == 4


def test_step_cap_with_empty_forced_answer_uses_fallback():
    loop = [FakeLLM.call(("echo", {})) for _ in range(2)]
    agent, _, _ = make([*loop, FakeLLM.reply("")], max_steps=2)
    assert agent.run_turn("q") == STEP_CAP_FALLBACK


def test_history_drops_tool_chatter_and_trims():
    script = []
    for i in range(3):
        script += [FakeLLM.call(("echo", {"x": str(i)})), FakeLLM.reply(f"a{i}")]
    agent, fake, _ = make(script, history_turns=2)
    for i in range(3):
        agent.run_turn(f"q{i}")
    assert [(m.role, m.text) for m in agent.history] == [
        ("user", "q1"),
        ("assistant", "a1"),
        ("user", "q2"),
        ("assistant", "a2"),
    ]
    assert all(not m.tool_calls and m.provider_raw is None for m in agent.history)
    # the third turn's first request carried only the trimmed, chatter-free history
    assert [m.role for m in fake.requests[4]["messages"]] == ["user", "assistant"] * 2 + ["user"]


def test_history_turns_zero_keeps_nothing():
    agent, _, _ = make([FakeLLM.reply("a")], history_turns=0)
    agent.run_turn("q")
    assert agent.history == []


def test_llm_error_leaves_history_unchanged():
    agent, _, events = make([FakeLLM.reply("first"), FakeLLM.call(("echo", {})), LLMError("quota")])
    agent.run_turn("q1")
    before = list(agent.history)
    assert agent.run_turn("q2") is None
    assert agent.history == before
    assert of(events, ev.Error)[0].message == "quota"


def test_interrupt_leaves_history_unchanged():
    agent, _, _ = make([KeyboardInterrupt()])
    with pytest.raises(KeyboardInterrupt):
        agent.run_turn("q")
    assert agent.history == []


def test_usage_tracked_per_turn_and_session():
    agent, _, events = make(
        [FakeLLM.call(("echo", {})), FakeLLM.reply("a"), FakeLLM.reply("b", model="other")]
    )
    agent.run_turn("q1")
    turn = of(events, ev.AnswerReady)[0].usage["fake"]
    assert (turn.calls, turn.input_tokens, turn.output_tokens) == (2, 20, 10)
    agent.run_turn("q2")
    assert agent.session_usage["fake"].calls == 2 and agent.session_usage["other"].calls == 1


def test_broken_listener_does_not_break_turn():
    agent, _, _ = make([FakeLLM.reply("ok")])

    def bad(_):
        raise RuntimeError("ui bug")

    agent.listeners.insert(0, bad)
    assert agent.run_turn("q") == "ok"


def test_truncate_result_small_passthrough():
    d = {"a": 1}
    assert truncate_result(d, 100) == (d, 8, False)


# --- system prompt (phase 1) ---------------------------------------------------------------


def test_system_prompt_includes_rules_time_market():
    rules = load_prompt("rules.md")
    assert "Not financial advice" in rules
    p = build_system_prompt(rules, datetime(2026, 12, 12, 10, 0, tzinfo=IST), "IN")
    assert p.startswith(rules)
    assert "Saturday 2026-12-12 10:00 IST" in p and "India (NSE)" in p


def test_usage_total_tokens():
    assert Usage("m", 1, 2, 3).total_tokens == 6
    assert Message("user").tool_calls == []


def test_rate_limit_error_flags_on_event():
    from agent.llm import RateLimitError

    agent, _, events = make([RateLimitError("daily", scope="day")])
    assert agent.run_turn("q") is None
    err = of(events, ev.Error)[0]
    assert err.rate_limited and err.quota_exhausted
    agent2, _, events2 = make([LLMError("boom")])
    agent2.run_turn("q")
    assert not of(events2, ev.Error)[0].rate_limited
