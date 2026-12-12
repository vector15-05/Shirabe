import pytest
from prompt_toolkit.document import Document
from rich.console import Console

from agent.harness import Agent
from agent.llm import FakeLLM
from agent.market import MarketData
from agent.memory import Memory
from agent.memory_tools import register_memory_tools
from agent.tools import build_registry
from tests.fakes import Clock, FakeFetcher, frame
from ui.cli import handle_command, make_completer

PRICES = {s: frame([100, 101, 102]) for s in ["TCS.NS", "AAPL", "INFY.NS"]}
PRICES["INR=X"] = frame([90.0, 90.0])
INFOS = {"TCS.NS": {"longName": "Tata Consultancy Services"}, "AAPL": {"longName": "Apple Inc."}}


@pytest.fixture
def env():
    clock = Clock()
    mem = Memory(":memory:", now=clock)
    md = MarketData(FakeFetcher(prices=dict(PRICES), infos=INFOS), now=clock, cache=mem)
    reg = build_registry(md)
    register_memory_tools(reg, md, mem)
    agent = Agent(FakeLLM([]), reg, "main", lambda: "S")
    console = Console(record=True, width=120, force_terminal=False)
    yield agent, console, mem, clock
    mem.close()


def text(console):
    return console.export_text(clear=False)


def test_watchlist_command(env):
    agent, console, _, _ = env
    handle_command("/watchlist", agent, console)
    assert "Your watchlist is empty" in text(console)
    agent.registry.execute("add_to_watchlist", {"ticker": "TCS", "thesis": "steady compounder"})
    agent.registry.execute("add_to_watchlist", {"ticker": "AAPL"})
    handle_command("/watchlist", agent, console)
    out = text(console)
    assert "Watchlist (2)" in out and "steady compounder" in out
    assert "₹102.00" in out and "$102.00" in out and "(≈ ₹9,180.00)" in out
    assert "+0.99%" in out
    assert agent.llm.requests == []  # no LLM call


def test_notes_command_ticker_then_words(env):
    agent, console, mem, clock = env
    agent.registry.execute("save_note", {"text": "TCS Q3 margins beat", "ticker": "TCS"})
    clock.advance(hours=1)
    agent.registry.execute("save_note", {"text": "Rate cuts help banks"})
    handle_command("/notes TCS", agent, console)
    assert "Notes · TCS" in text(console) and "TCS Q3 margins beat" in text(console)
    handle_command("/notes rate cuts", agent, console)
    assert "Rate cuts help banks" in text(console)
    handle_command("/notes margins", agent, console)  # one word, not a ticker: word search
    assert text(console).count("TCS Q3 margins beat") == 2
    handle_command("/notes nothing here", agent, console)
    assert "No notes for 'nothing here'" in text(console)


def test_notes_command_shows_old_theses(env):
    agent, console, _, _ = env
    agent.registry.execute("add_to_watchlist", {"ticker": "TCS", "thesis": "v1"})
    agent.registry.execute("add_to_watchlist", {"ticker": "TCS", "thesis": "v2"})
    handle_command("/notes", agent, console)
    assert "(old thesis) v1" in text(console)


def test_prefs_command(env):
    agent, console, mem, _ = env
    handle_command("/prefs", agent, console, mem)
    assert "No preferences saved" in text(console)
    mem.set_pref("horizon", "long")
    mem.set_pref("risk_tolerance", "low")
    handle_command("/prefs", agent, console, mem)
    table = text(console).split("Preferences", 1)[1]
    assert table.index("risk tolerance") < table.index("horizon")  # fixed display order


def completions(completer, typed):
    return [c.text for c in completer.get_completions(Document(typed), None)]


def test_completer():
    c = make_completer(lambda: ["TCS.NS", "TATAMOTORS.NS", "AAPL"])
    assert completions(c, "/wa") == ["/watchlist"]
    assert completions(c, "/") == list(make_completer.__globals__["COMMANDS"])
    assert completions(c, "/notes t") == ["TCS.NS", "TCS", "TATAMOTORS.NS", "TATAMOTORS"]
    assert completions(c, "compare tc") == ["TCS.NS", "TCS"]
    assert completions(c, "compare TCS") == ["TCS.NS"]  # exact match isn't re-offered
    assert completions(c, "compare ") == []


def test_notes_semantic_and_reindex(env):
    from agent.llm import FakeLLM
    from agent.memory_tools import register_memory_tools
    from agent.rag import NotesIndex
    from agent.tools import build_registry

    _, console, mem, clock = env
    fake = FakeLLM()
    md = MarketData(FakeFetcher(prices=dict(PRICES), infos=INFOS), now=clock, cache=mem)
    index = NotesIndex(mem, fake, "fake-embed", 128, min_score=0.1)
    reg = build_registry(md)
    register_memory_tools(reg, md, mem, index)
    agent = Agent(FakeLLM([]), reg, "main", lambda: "S")
    reg.execute("save_note", {"text": "TCS margin expanded on pricing", "ticker": "TCS"})
    reg.execute("save_note", {"text": "Bank deposits slowing"})
    handle_command("/notes margin pricing outlook", agent, console, mem, index)
    out = text(console)
    assert "TCS margin expanded on pricing" in out and "match" in out
    handle_command("/reindex", agent, console, mem, index)
    assert "Re-embedded 2 notes and theses with fake-embed@128" in text(console)
    handle_command("/reindex", agent, console, mem, None)
    assert "Semantic search is off" in text(console)
