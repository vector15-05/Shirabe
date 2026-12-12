from pydantic import BaseModel
from rich.console import Console

from agent.harness import Agent
from agent.llm import FakeLLM, Usage
from agent.tools import Registry, Tool
from ui.cli import handle_command
from ui.render import Renderer, fmt_tokens, short_args, usage_table


class A(BaseModel):
    ticker: str = "X"


def setup(script):
    console = Console(record=True, width=100, force_terminal=False)
    renderer = Renderer(console)
    reg = Registry()
    reg.register(Tool("get_quote", "d", A, lambda a: {"price": 1}))
    reg.register(Tool("bad", "d", A, lambda a: {"error": "unknown ticker X"}))
    agent = Agent(FakeLLM(script), reg, "main", lambda: "S", listeners=[renderer])
    return agent, renderer, console


def test_turn_renders_tool_lines_answer_and_footer():
    agent, _, console = setup(
        [
            FakeLLM.call(("get_quote", {"ticker": "INFY"}), ("bad", {"ticker": "X"})),
            FakeLLM.reply("**INFY** is at ₹1. Not financial advice."),
        ]
    )
    agent.run_turn("q")
    out = console.export_text()
    assert "✓ get_quote(INFY)" in out
    assert "✗ bad(X) unknown ticker X" in out
    assert "INFY is at ₹1" in out
    assert "2 steps · 2 LLM calls · 30 tokens" in out


def test_error_and_cancel_rendering():
    from agent.llm import LLMError

    agent, renderer, console = setup([LLMError("quota exhausted")])
    agent.run_turn("q")
    renderer.cancelled()
    out = console.export_text()
    assert "Error: quota exhausted" in out and "Cancelled." in out


def test_commands():
    agent, _, console = setup([FakeLLM.reply("a")])
    assert handle_command("/usage", agent, console)
    assert "No LLM calls yet" in console.export_text()
    agent.run_turn("q")
    handle_command("/usage", agent, console)
    handle_command("/clear", agent, console)
    handle_command("/nope", agent, console)
    handle_command("/help", agent, console)
    out = console.export_text()
    assert "Session usage" in out and "History cleared" in out and "Unknown command" in out
    assert "Ctrl+C cancels a running answer." in out
    assert agent.history == []
    assert handle_command("/quit", agent, console) is False
    assert handle_command("/EXIT now", agent, console) is False


def test_helpers():
    assert short_args({"tickers": ["INFY", "TCS"], "period": "1y", "market": None}) == (
        "INFY, TCS · 1y"
    )
    assert short_args({"t": "x" * 100}, limit=10) == "x" * 9 + "…"
    assert fmt_tokens(999) == "999" and fmt_tokens(4120) == "4.1k"
    t = usage_table({"a": Usage("a", 1, 2, 3, 1), "b": Usage("b", 10, 0, 0, 2)})
    assert t.row_count == 3  # two models + total


def test_brackets_in_tool_output_are_not_eaten_as_markup():
    from agent import events as ev

    console = Console(record=True, width=100, force_terminal=False)
    r = Renderer(console)
    r(ev.ToolFinished("get_quote", {"ticker": "[X]"}, False, 5, 10, False, {"error": "bad [red]"}))
    r._stop()
    out = console.export_text()
    assert "get_quote([X])" in out and "bad [red]" in out
