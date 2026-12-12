import json
from datetime import datetime

from pydantic import BaseModel
from rich.console import Console

from agent.harness import Agent
from agent.llm import FakeLLM
from agent.market import IST
from agent.planner import Planner
from agent.tools import Registry, Tool
from agent.trace import TraceWriter
from ui.cli import handle_command


class A(BaseModel):
    ticker: str = "X"


def test_trace_command_shows_last_turn(tmp_path):
    reg = Registry()
    reg.register(Tool("get_quote", "d", A, lambda a: {"price": 1}))
    reg.register(Tool("bad", "d", A, lambda a: {"error": "unknown ticker [X]"}))
    writer = TraceWriter(tmp_path, datetime(2026, 12, 12, 10, 0, tzinfo=IST))
    plan_llm = FakeLLM(
        [
            FakeLLM.reply(json.dumps({"steps": ["old"], "tickers": [], "skill": ""}), "cheap"),
            FakeLLM.reply(
                json.dumps({"steps": ["get_quote TCS"], "tickers": [], "skill": ""}), "cheap"
            ),
        ]
    )
    planner = Planner(plan_llm, "cheap", "P", tool_names=["get_quote"])
    main = FakeLLM(
        [
            FakeLLM.reply("first answer"),
            FakeLLM.call(("get_quote", {"ticker": "TCS"}), ("bad", {"ticker": "X"})),
            FakeLLM.reply("second answer"),
        ]
    )
    agent = Agent(main, reg, "flash", lambda: "SYS", listeners=[writer], planner=planner)
    agent.run_turn("first question")
    agent.run_turn("how is TCS?")

    console = Console(record=True, width=140, force_terminal=False)
    handle_command("/trace", agent, console, trace_path=writer.path)
    out = console.export_text()
    assert "Last turn: how is TCS?" in out and "first question" not in out
    assert "get_quote TCS" in out  # plan
    assert "3 chars" in out  # prompt "SYS"
    assert "llm #1" in out and "2 tool call(s)" in out and "llm #2" in out and "→ answer" in out
    assert "✓ get_quote(TCS)" in out and "✗ bad(X)" in out and "unknown ticker [X]" in out
    assert "2 step(s)" in out and "10 in / 5 out" in out


def test_trace_command_before_any_turn(tmp_path):
    agent = Agent(FakeLLM([]), Registry(), "m", lambda: "S")
    console = Console(record=True, width=100, force_terminal=False)
    handle_command("/trace", agent, console, trace_path=tmp_path / "none.jsonl")
    handle_command("/trace", agent, console)
    assert console.export_text().count("No turns traced yet") == 2
