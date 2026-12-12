from datetime import datetime

from pydantic import BaseModel

from agent.harness import Agent
from agent.llm import FakeLLM
from agent.market import IST
from agent.tools import Registry, Tool
from agent.trace import TraceWriter, last_turn, read_trace


class A(BaseModel):
    pass


def test_trace_records_turn_events_as_jsonl(tmp_path):
    reg = Registry()
    reg.register(Tool("echo", "d", A, lambda a: {"price": 101.5, "currency": "INR"}))
    writer = TraceWriter(tmp_path / "traces", datetime(2026, 12, 12, 9, 30, 5, tzinfo=IST))
    fake = FakeLLM([FakeLLM.call(("echo", {})), FakeLLM.reply("₹101.5")])
    agent = Agent(fake, reg, "main", lambda: "SECRET SYSTEM PROMPT", listeners=[writer])
    agent.run_turn("price?")

    assert writer.path.name == "20261212-093005.jsonl"
    records = read_trace(writer.path)
    assert [r["event"] for r in records] == [
        "TurnStarted",
        "PromptBuilt",
        "LLMCalled",
        "ToolStarted",
        "ToolFinished",
        "LLMCalled",
        "AnswerReady",
    ]
    finished = records[4]
    assert finished["result"] == {"price": 101.5, "currency": "INR"} and finished["ok"]
    assert records[2]["usage"]["input_tokens"] == 10
    assert records[1]["chars"] == len("SECRET SYSTEM PROMPT")
    assert records[-1]["text"] == "₹101.5"
    text = writer.path.read_text(encoding="utf-8")
    assert "SECRET SYSTEM PROMPT" not in text and "₹" in text


def test_last_turn():
    recs = [{"event": "TurnStarted", "n": 1}, {"event": "X"}, {"event": "TurnStarted", "n": 2}]
    assert last_turn(recs) == [{"event": "TurnStarted", "n": 2}]
    assert last_turn([]) == []
