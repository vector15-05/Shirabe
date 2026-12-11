import json

import numpy as np
import pandas as pd
import pytest
from pydantic import BaseModel

from agent.market import MarketData
from agent.tools import Registry, Tool, build_registry, clean_schema
from tests.fakes import THU_9PM_IST, FakeFetcher, frame

DAYS = 6 * 261  # ~6 years of business days ending around the fake "now"
START = (pd.Timestamp("2025-12-11") - pd.offsets.BDay(DAYS - 1)).strftime("%Y-%m-%d")


def walk(seed: int, drift: float = 0.0003) -> list[float]:
    rng = np.random.default_rng(seed)
    return list(100 * np.exp(np.cumsum(rng.normal(drift, 0.015, DAYS))))


def long(seed, tz="Asia/Kolkata", drift=0.0003):
    return frame(walk(seed, drift), start=START, tz=tz)


PRICES = {
    "INFY.NS": long(1),
    "INFY": long(2, "America/New_York"),
    "TCS.NS": long(3),
    "AAPL": long(4, "America/New_York"),
    "^NSEI": long(5),
    "^CNXIT": long(6),
    "^GSPC": long(7, "America/New_York"),
    "XLK": long(8, "America/New_York"),
    "INR=X": frame(list(np.linspace(75, 90, DAYS)), start=START, tz="Europe/London"),
}
INFOS = {
    "INFY.NS": {"quoteType": "EQUITY", "longName": "Infosys Limited", "sector": "Technology"},
    "TCS.NS": {"quoteType": "EQUITY", "longName": "Tata Consultancy", "sector": "Technology"},
    "AAPL": {"quoteType": "EQUITY", "longName": "Apple Inc.", "sector": "Technology"},
}


@pytest.fixture
def fetcher():
    return FakeFetcher(prices=dict(PRICES), infos=INFOS)


@pytest.fixture
def reg(fetcher):
    return build_registry(MarketData(fetcher, default_market="IN", now=lambda: THU_9PM_IST))


def size(d: dict) -> int:
    return len(json.dumps(d, ensure_ascii=False))


# --- specs ------------------------------------------------------------------------------


def test_specs_are_clean_json_schema(reg):
    specs = {s["name"]: s for s in reg.specs()}
    assert set(specs) == {
        "search_ticker",
        "get_quote",
        "get_fundamentals",
        "price_stats",
        "compare_returns",
        "get_news",
    }
    text = json.dumps(specs)
    for bad in ('"title"', "$defs", "$ref", "anyOf"):
        assert bad not in text
    q = specs["get_quote"]["parameters"]
    assert q["required"] == ["ticker"]
    assert q["properties"]["market"]["enum"] == ["IN", "US"]
    assert "default" not in q["properties"]["market"]
    c = specs["compare_returns"]["parameters"]["properties"]
    assert c["tickers"]["minItems"] == 2 and c["period"]["default"] == "1y"


def test_clean_schema_inlines_refs():
    class Inner(BaseModel):
        x: int

    class Outer(BaseModel):
        inner: Inner | None = None

    s = clean_schema(Outer.model_json_schema())
    assert s["properties"]["inner"]["properties"]["x"]["type"] == "integer"


def test_duplicate_registration_rejected():
    r = Registry()

    class A(BaseModel):
        pass

    r.register(Tool("t", "d", A, lambda a: {}))
    with pytest.raises(ValueError):
        r.register(Tool("t", "d", A, lambda a: {}))


# --- execute error handling ------------------------------------------------------------


def test_unknown_tool(reg):
    out = reg.execute("buy_stock", {})
    assert out["error"] == "unknown tool 'buy_stock'" and "get_quote" in out["available"]


@pytest.mark.parametrize(
    "name, args, fragment",
    [
        ("get_quote", {}, "ticker: Field required"),
        ("get_quote", {"ticker": "INFY", "market": "JP"}, "market"),
        ("compare_returns", {"tickers": ["INFY"]}, "tickers"),
        ("get_news", {"ticker": "INFY", "limit": 50}, "limit"),
    ],
)
def test_invalid_arguments(reg, name, args, fragment):
    out = reg.execute(name, args)
    assert out["error"].startswith("invalid arguments") and fragment in out["error"]


def test_market_data_error_becomes_error_dict(reg):
    out = reg.execute("get_quote", {"ticker": "ANTHROPIC"})
    assert out["error"].startswith("unknown ticker ANTHROPIC on NSE or US exchanges")
    assert "call search_ticker" in out["error"]
    # other data errors get no search hint
    assert reg.execute("get_fundamentals", {"ticker": "^NSEI"}) == {
        "error": "^NSEI is an index; fundamentals are for stocks"
    }


def test_internal_exception_becomes_error_dict():
    class A(BaseModel):
        pass

    def boom(_):
        raise KeyError("oops")

    r = Registry()
    r.register(Tool("boom", "d", A, boom))
    assert r.execute("boom", None) == {"error": "internal error in boom: KeyError"}


# --- tool outputs ---------------------------------------------------------------------------


def test_price_stats(reg):
    out = reg.execute("price_stats", {"ticker": "INFY"})
    assert out["symbol"] == "INFY.NS" and out["also_listed_as"] == "INFY"
    assert set(out["returns_pct"]) == {"1d", "1w", "1m", "3m", "6m", "ytd", "1y", "3y", "5y"}
    assert all(v is not None for v in out["returns_pct"].values())
    assert out["drawdown_1y"]["period"] == "1y"
    assert out["drawdown_max_window"]["max_drawdown_pct"] <= out["drawdown_1y"]["max_drawdown_pct"]
    benches = {b["symbol"]: b for b in out["vs_benchmarks"]}
    assert set(benches) == {"^NSEI", "^CNXIT"}
    assert set(benches["^CNXIT"]["excess_return_pct"]) == {"1m", "3m", "ytd", "1y"}
    assert size(out) < 4000


def test_price_stats_survives_missing_benchmark(reg, fetcher):
    del fetcher.prices["^CNXIT"]
    out = reg.execute("price_stats", {"ticker": "TCS"})
    benches = {b["symbol"]: b for b in out["vs_benchmarks"]}
    assert "error" in benches["^CNXIT"] and "excess_return_pct" in benches["^NSEI"]


def test_price_stats_on_index_skips_itself(reg):
    out = reg.execute("price_stats", {"ticker": "^NSEI"})
    assert [b["symbol"] for b in out["vs_benchmarks"]] == []


def test_compare_same_market(reg):
    out = reg.execute("compare_returns", {"tickers": ["INFY", "TCS", "infy.ns"], "period": "1y"})
    syms = [r["symbol"] for r in out["rows"]]
    assert syms == ["INFY.NS", "TCS.NS"]  # deduped
    assert all(r["return_pct"] is not None for r in out["rows"])
    assert "return_in_usd_pct" not in out["rows"][0] and "note" not in out
    assert {b["symbol"] for b in out["benchmarks"]} == {"^NSEI", "^CNXIT"}


def test_compare_cross_market_with_fx(reg):
    out = reg.execute("compare_returns", {"tickers": ["INFY.NS", "AAPL", "XYZQ"]})
    rows = {r.get("symbol", r.get("input")): r for r in out["rows"]}
    assert "call search_ticker" in rows["XYZQ"]["error"]
    infy, aapl = rows["INFY.NS"], rows["AAPL"]
    # INR weakened over the fake year, so INFY's USD return is lower than its INR return
    assert infy["return_in_usd_pct"] < infy["return_pct"]
    assert aapl["return_in_inr_pct"] > aapl["return_pct"]
    assert {b["symbol"] for b in out["benchmarks"]} == {"^NSEI", "^CNXIT", "^GSPC", "XLK"}
    assert out["note"].startswith("mixed currencies")
    assert size(out) < 4000


def test_compare_cross_market_without_fx(reg, fetcher):
    del fetcher.prices["INR=X"]
    out = reg.execute("compare_returns", {"tickers": ["INFY.NS", "AAPL"]})
    assert "FX data unavailable" in out["note"]
    assert all("return_in_usd_pct" not in r for r in out["rows"])


def test_quote_fundamentals_news(reg, fetcher):
    assert reg.execute("get_quote", {"ticker": "AAPL"})["currency"] == "USD"
    f = reg.execute("get_fundamentals", {"ticker": "TCS"})
    assert f["name"] == "Tata Consultancy" and "trailing_pe" in f["missing"]
    n = reg.execute("get_news", {"ticker": "AAPL", "limit": 3})
    assert n["headlines"] == [] and "gl=US" in fetcher.urls[-1]


def test_search_ticker_tool(fetcher):
    fetcher.searches["anthropic"] = [
        {"symbol": "ANT", "longname": "Anthropic, PBC", "exchange": "NMS", "quoteType": "EQUITY"}
    ]
    reg = build_registry(MarketData(fetcher, now=lambda: THU_9PM_IST))
    out = reg.execute("search_ticker", {"query": "Anthropic"})
    assert out["matches"] == [
        {"symbol": "ANT", "name": "Anthropic, PBC", "exchange": "US", "type": "equity"}
    ]
    assert reg.execute("search_ticker", {"query": ""})["error"].startswith("invalid arguments")
