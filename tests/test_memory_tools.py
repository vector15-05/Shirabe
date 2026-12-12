import json
from datetime import datetime

import pytest

from agent.context import build_system_prompt, profile_section, watchlist_section
from agent.market import IST, MarketData
from agent.memory import Memory
from agent.memory_tools import register_memory_tools
from agent.tools import build_registry
from tests.fakes import Clock, FakeFetcher, frame

PRICES = {s: frame([100, 101, 102]) for s in ["INFY", "INFY.NS", "TCS.NS", "AAPL"]}
PRICES["INR=X"] = frame([90.0, 90.0])
INFOS = {
    "INFY.NS": {"longName": "Infosys Limited"},
    "TCS.NS": {"longName": "Tata Consultancy Services"},
    "AAPL": {"longName": "Apple Inc."},
}


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def setup(clock):
    mem = Memory(":memory:", now=clock)
    md = MarketData(FakeFetcher(prices=dict(PRICES), infos=INFOS), now=clock, cache=mem)
    reg = build_registry(md)
    register_memory_tools(reg, md, mem)
    yield reg, md, mem
    mem.close()


def run(reg, name, **args):
    return reg.execute(name, args)


# --- watchlist ----------------------------------------------------------------------------


def test_add_resolves_and_reports_other_listing(setup):
    reg, _, mem = setup
    out = run(reg, "add_to_watchlist", ticker="infy", thesis="Cheaper than TCS")
    assert out == {
        "action": "added",
        "symbol": "INFY.NS",
        "thesis": "Cheaper than TCS",
        "also_listed_as": "INFY",
        "search_index": "keyword search only",  # no index in this fixture
    }
    entry = mem.get_watch("INFY.NS")
    assert entry["name"] == "Infosys Limited" and entry["currency"] == "INR"


def test_add_unknown_ticker_suggests_search(setup):
    reg, _, mem = setup
    out = run(reg, "add_to_watchlist", ticker="Anthropic")
    assert "search_ticker" in out["error"] and mem.watchlist() == []


def test_update_thesis_and_read_history(setup, clock):
    reg, _, _ = setup
    run(reg, "add_to_watchlist", ticker="TCS", thesis="v1: steady compounder")
    clock.advance(days=40)
    out = run(reg, "add_to_watchlist", ticker="TCS.NS", thesis="v2: AI deals")
    assert out["action"] == "updated" and out["previous_thesis_saved"]
    one = run(reg, "get_watchlist", ticker="tcs")
    assert one["thesis"] == "v2: AI deals"
    assert one["thesis_since"] == "2026-01-20" and one["added"] == "2025-12-11"
    assert one["previous_theses"] == [{"text": "v1: steady compounder", "until": "2025-12-11"}]


def test_list_with_and_without_prices(setup):
    reg, _, _ = setup
    run(reg, "add_to_watchlist", ticker="TCS", thesis="x" * 400)
    run(reg, "add_to_watchlist", ticker="AAPL")
    plain = run(reg, "get_watchlist")
    assert plain["count"] == 2 and "price" not in plain["entries"][0]
    assert len(plain["entries"][0]["thesis"]) == 300 and plain["entries"][0]["thesis"][-1] == "…"
    priced = run(reg, "get_watchlist", with_prices=True)
    assert [(e["symbol"], e["price"], e["currency"]) for e in priced["entries"]] == [
        ("TCS.NS", 102.0, "INR"),
        ("AAPL", 102.0, "USD"),
    ]
    assert priced["entries"][1]["price_inr"] == 9180.0 and "price_inr" not in priced["entries"][0]


def test_empty_watchlist(setup):
    reg, _, _ = setup
    assert run(reg, "get_watchlist") == {
        "count": 0,
        "entries": [],
        "note": "the watchlist is empty",
    }
    assert run(reg, "get_watchlist", ticker="TCS")["error"] == "TCS is not on the watchlist"


def test_remove_by_bare_symbol_and_delisted(setup):
    reg, _, mem = setup
    run(reg, "add_to_watchlist", ticker="INFY", thesis="t")
    assert run(reg, "remove_from_watchlist", ticker="INFY")["removed"] == "INFY.NS"
    # an entry whose ticker no longer resolves can still be removed
    mem.upsert_watch("GONE.NS", "IN", "NSE", "INR", "Gone Ltd")
    assert run(reg, "remove_from_watchlist", ticker="GONE")["removed"] == "GONE.NS"
    assert run(reg, "remove_from_watchlist", ticker="AAPL")["error"] == (
        "AAPL is not on the watchlist"
    )
    assert mem.notes(symbol="INFY.NS", kind="thesis")[0]["text"] == "t"


# --- preferences ------------------------------------------------------------------------------


def test_preferences_and_live_default_market(setup):
    reg, md, mem = setup
    assert run(reg, "remember_preference", key="risk_tolerance", value="Medium") == {
        "saved": "risk_tolerance",
        "value": "medium",
    }
    assert md.default_market == "IN"
    run(reg, "remember_preference", key="default_market", value="us")
    assert md.default_market == "US" and mem.prefs()["default_market"] == "US"
    assert md.resolve("INFY").symbol == "INFY"  # bare dual listing now goes to the US ADR


def test_bad_preference_values(setup):
    reg, _, _ = setup
    assert (
        "must be one of" in run(reg, "remember_preference", key="horizon", value="forever")["error"]
    )
    assert run(reg, "remember_preference", key="favourite", value="x")["error"].startswith(
        "invalid arguments"
    )


# --- notes ---------------------------------------------------------------------------------------


def test_save_and_list_notes_without_index(setup, clock):
    reg, _, _ = setup
    out = run(reg, "save_note", text="Q3 margins beat", ticker="TCS")
    assert out["saved"] and out["symbol"] == "TCS.NS"
    assert out["search_index"] == "keyword search only"
    clock.advance(hours=1)
    run(reg, "save_note", text="Rate cuts help banks")
    recent = run(reg, "search_notes")
    assert recent["mode"] == "recent"
    assert [n["text"] for n in recent["results"]] == ["Rate cuts help banks", "Q3 margins beat"]
    assert [n["symbol"] for n in run(reg, "search_notes", ticker="tcs")["results"]] == ["TCS.NS"]
    kw = run(reg, "search_notes", query="what did I say about banks?")
    assert kw["mode"] == "keyword" and kw["results"][0]["text"] == "Rate cuts help banks"
    assert run(reg, "search_notes", query="nothing here")["note"] == "no matching notes"
    assert "search_ticker" in run(reg, "save_note", text="x", ticker="Anthropic")["error"]


@pytest.fixture
def rag_setup(clock):
    from agent.llm import FakeLLM
    from agent.rag import NotesIndex

    mem = Memory(":memory:", now=clock)
    md = MarketData(FakeFetcher(prices=dict(PRICES), infos=INFOS), now=clock, cache=mem)
    fake = FakeLLM()
    index = NotesIndex(mem, fake, "fake-embed", 128, min_score=0.1)
    reg = build_registry(md)
    register_memory_tools(reg, md, mem, index)
    yield reg, mem, fake
    mem.close()


def test_semantic_search_over_notes_and_theses(rag_setup, clock):
    reg, _, fake = rag_setup
    out = run(reg, "save_note", text="TCS Q3 operating margin expanded on pricing", ticker="TCS")
    assert out["search_index"] == "indexed"
    run(reg, "save_note", text="Bank deposit growth is slowing")
    run(reg, "add_to_watchlist", ticker="INFY", thesis="Deal wins should lift Infosys margin")
    res = run(reg, "search_notes", query="what did I note about margin pricing")
    assert res["mode"] == "semantic"
    assert res["results"][0]["text"].startswith("TCS Q3 operating margin")
    assert all("score" in r for r in res["results"])
    thesis = run(reg, "search_notes", query="Infosys deal wins", ticker="INFY")
    assert thesis["results"][0]["kind"] == "current_thesis"
    # saves embedded immediately: 3 document calls, one per save
    assert len([r for r in fake.embed_requests if r["task"] == "document"]) == 3


def test_semantic_search_falls_back_to_keywords(rag_setup):
    from agent.llm import LLMError

    reg, mem, fake = rag_setup
    fake.embed_error = LLMError("quota used up")
    out = run(reg, "save_note", text="Rate cuts help banks")
    assert out["saved"] and out["search_index"].startswith("pending")
    res = run(reg, "search_notes", query="banks and rates")
    assert res["mode"] == "keyword" and "semantic search unavailable" in res["note"]
    assert res["results"][0]["text"] == "Rate cuts help banks"
    fake.embed_error = None
    assert run(reg, "search_notes", query="rate cuts banks")["mode"] == "semantic"
    assert mem.pending_embeddings("fake-embed@128") == []  # caught up on the next search


def test_tool_specs_are_small(setup):
    reg, _, _ = setup
    names = {s["name"] for s in reg.specs()}
    assert {"add_to_watchlist", "search_notes", "remember_preference"} <= names
    assert len(json.dumps(reg.specs())) < 6000  # all 12 tool specs, sent on every call


# --- prompt sections ---------------------------------------------------------------------------


def test_profile_section():
    assert profile_section({}) == "User profile: nothing saved yet."
    p = profile_section({"risk_tolerance": "medium", "horizon": "long", "sectors": "IT, banks"})
    assert p == (
        "User profile: risk tolerance medium · horizon long (3y+) · interested in IT, banks."
    )


def test_watchlist_section_truncates_and_caps():
    entries = [{"symbol": "TCS.NS", "name": "TCS", "thesis": "y" * 200}] + [
        {"symbol": f"S{i}", "name": None, "thesis": None} for i in range(30)
    ]
    text = watchlist_section(entries)
    lines = text.splitlines()
    assert lines[0] == "Watchlist (31):"
    assert lines[1] == f'- TCS.NS (TCS): "{"y" * 119}…"'
    assert lines[2] == "- S0 (S0): no thesis"
    assert lines[-1] == "- … and 6 more (call get_watchlist)"
    assert watchlist_section([]) == "Watchlist: empty."


def test_system_prompt_includes_memory_sections():
    p = build_system_prompt(
        "RULES",
        datetime(2026, 12, 12, 10, 0, tzinfo=IST),
        "US",
        prefs={"horizon": "short"},
        watchlist=[{"symbol": "AAPL", "name": "Apple Inc.", "thesis": "services growth"}],
    )
    assert p.split("\n\n") == [
        "RULES",
        "Current time: Saturday 2026-12-12 10:00 IST.\n"
        "Default market for bare tickers listed in both markets: US.",
        "User profile: horizon short (<1y).",
        'Watchlist (1):\n- AAPL (Apple Inc.): "services growth"',
    ]
