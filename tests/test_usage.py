from datetime import datetime

import pytest
from rich.console import Console

from agent.config import ConfigError, _limits
from agent.context import ContextBuilder
from agent.harness import Agent
from agent.llm import FakeLLM, LLMError, Message
from agent.market import IST
from agent.memory import Memory
from agent.tools import Registry
from agent.usage import MeteredClient, quota_day
from ui.cli import handle_command


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


@pytest.mark.parametrize(
    "ist, day",
    [
        (datetime(2026, 12, 12, 13, 29, tzinfo=IST), "2026-12-11"),  # before 00:00 PT
        (datetime(2026, 12, 12, 13, 30, tzinfo=IST), "2026-12-12"),  # quota reset moment
        (datetime(2026, 7, 12, 12, 30, tzinfo=IST), "2026-07-12"),  # summer: PDT, resets 12:30 IST
    ],
)
def test_quota_day_follows_pacific_midnight(ist, day):
    assert quota_day(ist) == day


@pytest.fixture
def mem():
    m = Memory(":memory:")
    yield m
    m.close()


def test_generate_and_embed_are_recorded(mem):
    clock = Clock(datetime(2026, 12, 12, 15, 0, tzinfo=IST))
    fake = FakeLLM(
        [FakeLLM.reply("a", model="flash", tokens=(100, 20)), FakeLLM.reply("b", model="flash")]
    )
    m = MeteredClient(fake, mem, now=clock)
    m.generate("flash", "s", [Message("user", text="q")])
    m.generate("flash", "s", [Message("user", text="q")])
    m.embed("embed-model", ["t"] * 150, "document", 64)
    rows = {(r["model"], r["kind"]): r for r in m.today()}
    gen = rows[("flash", "generate")]
    assert (gen["requests"], gen["input_tokens"], gen["output_tokens"]) == (2, 110, 25)
    emb = rows[("embed-model", "embed")]
    assert (emb["requests"], emb["items"]) == (2, 150)  # 150 texts -> 2 batched requests


def test_failures_not_recorded_and_days_separate(mem):
    clock = Clock(datetime(2026, 12, 12, 13, 0, tzinfo=IST))
    fake = FakeLLM([LLMError("quota"), FakeLLM.reply("ok", model="flash")])
    m = MeteredClient(fake, mem, now=clock)
    with pytest.raises(LLMError):
        m.generate("flash", "s", [])
    assert m.today() == []
    m.generate("flash", "s", [])
    clock.t = datetime(2026, 12, 12, 14, 0, tzinfo=IST)  # next quota day
    assert m.today() == []
    assert len(mem.usage_for_day("2026-12-11")) == 1


def test_daily_limits_parsing():
    assert _limits("") == {}
    assert _limits(" gemini-a=250 , gemini-b=1000 ") == {"gemini-a": 250, "gemini-b": 1000}
    for bad in ("gemini-a", "=5", "a=x"):
        with pytest.raises(ConfigError, match="DAILY_LIMITS"):
            _limits(bad)


def test_usage_command_shows_session_today_and_prompt(mem):
    clock = Clock(datetime(2026, 12, 12, 15, 0, tzinfo=IST))
    fake = FakeLLM([FakeLLM.reply("hi", model="flash", tokens=(1000, 50))])
    metered = MeteredClient(fake, mem, now=clock)
    builder = ContextBuilder(
        "RULES",
        now=lambda: clock.t,
        default_market=lambda: "IN",
        watchlist=lambda: [
            {"symbol": f"S{i}", "name": "x", "thesis": "t" * 300} for i in range(200)
        ],
    )
    agent = Agent(metered, Registry(), "flash", builder)
    agent.run_turn("hello")
    for _ in range(240):
        mem.record_usage(quota_day(clock.t), "flash", "generate")
    console = Console(record=True, width=120, force_terminal=False)
    handle_command("/usage", agent, console, mem, usage_today=metered.today, limits={"flash": 250})
    out = console.export_text()
    assert "Session usage" in out
    assert "Today (quota day resets 13:30 IST)" in out
    row = next(line for line in out.splitlines() if "│ generate" in line)
    assert "241" in row and "250" in row and " 9 " in row  # 241 used, 9 left
    assert "Last system prompt:" in out and "watchlist" in out and "level" in out


def test_usage_command_without_metering(mem):
    agent = Agent(FakeLLM([]), Registry(), "m", lambda: "S")
    console = Console(record=True, width=100, force_terminal=False)
    handle_command("/usage", agent, console, mem)
    out = console.export_text()
    assert "No LLM calls yet" in out and "Today" not in out
