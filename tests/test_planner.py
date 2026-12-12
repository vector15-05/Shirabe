import json

from pydantic import BaseModel
from rich.console import Console

from agent import events as ev
from agent.harness import Agent
from agent.llm import FakeLLM, LLMError, Message
from agent.planner import PLAN_SCHEMA, Plan, Planner, format_plan
from agent.tools import Registry, Tool
from ui.cli import handle_command
from ui.render import Renderer

SKILLS = {"compare-stocks": "Compare stocks", "explain-move": "Explain a move"}


def planner_with(*replies, **kw):
    fake = FakeLLM(list(replies))
    p = Planner(
        fake,
        "cheap",
        "PLANNER INSTRUCTIONS",
        tool_names=["compare_returns", "get_quote"],
        skill_index=SKILLS,
        watchlist_symbols=lambda: ["TCS.NS"],
        **kw,
    )
    return p, fake


def plan_json(**kw):
    return FakeLLM.reply(json.dumps({"steps": [], "tickers": [], "skill": "", **kw}), model="cheap")


# --- the planner -------------------------------------------------------------------------


def test_request_contains_context_and_uses_json_schema():
    p, fake = planner_with(plan_json(steps=["compare_returns for INFY and TCS"]))
    history = [Message("user", text=f"q{i}") for i in range(6)] + [
        Message("assistant", text="x" * 1000)
    ]
    p("Compare INFY and TCS", history)
    req = fake.requests[0]
    assert req["model"] == "cheap" and req["system"] == "PLANNER INSTRUCTIONS"
    assert req["json_schema"] == PLAN_SCHEMA and req["tools"] is None
    payload = json.loads(req["messages"][0].text)
    assert payload["request"] == "Compare INFY and TCS"
    assert [m["text"] for m in payload["recent_conversation"]][:3] == ["q3", "q4", "q5"]
    assert len(payload["recent_conversation"][-1]["text"]) == 300  # clipped
    assert payload["watchlist"] == ["TCS.NS"] and payload["skills"] == SKILLS
    assert payload["tools"] == ["compare_returns", "get_quote"]


def test_plan_is_sanitized():
    p, _ = planner_with(
        plan_json(
            steps=[f"step {i}" for i in range(9)] + ["  "],
            tickers=["INFY", "INFY", " TCS "],
            skill="Compare-Stocks",
        )
    )
    result = p("q", [])
    assert result.error is None and result.usage.model == "cheap"
    assert result.plan.steps == [f"step {i}" for i in range(6)]
    assert result.plan.tickers == ["INFY", "TCS"] and result.plan.skill == "compare-stocks"


def test_unknown_or_empty_skill_dropped():
    p, _ = planner_with(plan_json(skill="day-trading"), plan_json(skill=""))
    assert p("q", []).plan.skill is None
    assert p("q", []).plan.skill is None


def test_failures_degrade_to_no_plan():
    p, _ = planner_with(FakeLLM.reply("not json", model="cheap"), LLMError("quota"))
    bad = p("q", [])
    assert bad.plan is None and bad.error == "planner returned invalid JSON" and bad.usage
    down = p("q", [])
    assert down.plan is None and down.error == "planner unavailable: quota"


def test_format_plan():
    text = format_plan(Plan(steps=["a", "b"], tickers=[], skill="explain-move"))
    assert text.splitlines()[1:] == [
        "1. a",
        "2. b",
        "Matching skill: explain-move (call load_skill first).",
    ]


# --- harness integration -------------------------------------------------------------------


class A(BaseModel):
    pass


def agent_with(planner, main_script):
    reg = Registry()
    reg.register(Tool("get_quote", "d", A, lambda a: {"price": 1}))
    main = FakeLLM(main_script)
    events = []
    agent = Agent(main, reg, "main", lambda: "SYSTEM", listeners=[events.append], planner=planner)
    return agent, main, events


def test_plan_injected_into_main_system_prompt():
    p, _ = planner_with(plan_json(steps=["get_quote for TCS"], skill="explain-move"))
    agent, main, events = agent_with(p, [FakeLLM.reply("done")])
    agent.run_turn("why did TCS move?")
    system = main.requests[0]["system"]
    assert system.startswith("SYSTEM\n\nPlan for this request")
    assert "1. get_quote for TCS" in system and "Matching skill: explain-move" in system
    created = [e for e in events if isinstance(e, ev.PlanCreated)][0]
    assert created.plan["steps"] == ["get_quote for TCS"] and created.error is None
    assert agent.last_plan.skill == "explain-move"
    # planner usage is tracked under the cheap model
    assert set(agent.session_usage) == {"cheap", "fake"}
    done = [e for e in events if isinstance(e, ev.AnswerReady)][0]
    assert done.usage["cheap"].calls == 1


def test_empty_plan_not_injected():
    p, _ = planner_with(plan_json())
    agent, main, _ = agent_with(p, [FakeLLM.reply("hi!")])
    agent.run_turn("thanks!")
    assert main.requests[0]["system"] == "SYSTEM" and agent.last_plan is None


def test_planner_failure_does_not_break_turn():
    p, _ = planner_with(LLMError("quota"))
    agent, main, events = agent_with(p, [FakeLLM.reply("answer")])
    assert agent.run_turn("q") == "answer"
    assert main.requests[0]["system"] == "SYSTEM"
    created = [e for e in events if isinstance(e, ev.PlanCreated)][0]
    assert created.plan is None and "quota" in created.error


def test_planner_sees_history_without_tool_chatter():
    p, fake = planner_with(plan_json(), plan_json())
    agent, _, _ = agent_with(
        p, [FakeLLM.call(("get_quote", {})), FakeLLM.reply("a1"), FakeLLM.reply("a2")]
    )
    agent.run_turn("first")
    agent.run_turn("and vs TCS?")
    payload = json.loads(fake.requests[1]["messages"][0].text)
    assert payload["recent_conversation"] == [
        {"role": "user", "text": "first"},
        {"role": "assistant", "text": "a1"},
    ]


# --- UI ------------------------------------------------------------------------------------------


def test_plan_rendered_and_plan_command():
    console = Console(record=True, width=120, force_terminal=False)
    p, _ = planner_with(
        plan_json(steps=["get_quote for TCS"], tickers=["TCS"], skill="explain-move")
    )
    agent, _, _ = agent_with(p, [FakeLLM.reply("ok")])
    agent.listeners.append(Renderer(console))
    agent.run_turn("why did TCS move?")
    handle_command("/plan", agent, console)
    out = console.export_text()
    assert "◆ plan: get_quote for TCS  [skill: explain-move]" in out
    assert "1. get_quote for TCS" in out and "skill: explain-move" in out and "tickers: TCS" in out


def test_plan_command_when_off_or_empty():
    console = Console(record=True, width=120, force_terminal=False)
    agent, _, _ = agent_with(None, [])
    handle_command("/plan", agent, console)
    assert "Planning is off" in console.export_text()
