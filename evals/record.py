"""Record a market-data snapshot for evals. Needs no API key.

    uv run python -m evals.record

Runs every market tool the eval cases might need against live yfinance and RSS,
and saves the responses plus the recording time to evals/fixtures/market.json.
Re-record when you add cases about new tickers.
"""

from __future__ import annotations

import itertools
import sys
from datetime import datetime
from pathlib import Path

from agent.market import IST, MarketData, YFinanceFetcher
from agent.tools import build_registry
from evals.snapshot import RecordingFetcher

FIXTURE = Path(__file__).parent / "fixtures" / "market.json"

TICKERS = [
    "TCS", "INFY", "INFY.NS", "HDFCBANK", "ICICIBANK", "SBIN", "ACN", "AAPL", "ANT",
    "^NSEI", "^GSPC",
]  # fmt: skip
COMPARE_SETS = [
    ["INFY", "TCS"],
    ["INFY.NS", "ACN"],
    ["HDFCBANK", "ICICIBANK", "SBIN"],
    ["TCS", "INFY", "HDFCBANK", "AAPL", "ACN"],
]
SEARCHES = [
    "Anthropic", "HDFC Bank", "Infosys", "Infosys ADR", "Tata Consultancy Services",
    "Accenture", "Apple", "ICICI Bank", "State Bank of India", "SBI", "Nifty 50", "S&P 500",
]  # fmt: skip
UNKNOWN = ["XYZQ"]


def record(path: Path = FIXTURE) -> RecordingFetcher:
    now = datetime.now(IST)
    rec = RecordingFetcher(YFinanceFetcher())
    md = MarketData(rec, now=lambda: now)
    reg = build_registry(md)
    calls = [("search_ticker", {"query": q}) for q in SEARCHES]
    for t in TICKERS + UNKNOWN:
        calls += [
            ("get_quote", {"ticker": t}),
            ("get_fundamentals", {"ticker": t}),
            ("price_stats", {"ticker": t}),
            ("get_news", {"ticker": t}),
        ]
    for t, market in itertools.product(["INFY"], ["IN", "US"]):
        calls.append(("get_quote", {"ticker": t, "market": market}))
    calls += [("compare_returns", {"tickers": s}) for s in COMPARE_SETS]
    for name, args in calls:
        out = reg.execute(name, args)
        status = "error: " + out["error"] if "error" in out else "ok"
        print(f"  {name}({args}) {status}", file=sys.stderr)
    rec.save(path, now)
    return rec


if __name__ == "__main__":
    r = record()
    size = FIXTURE.stat().st_size / 1024
    print(f"saved {len(r.data)} responses to {FIXTURE} ({size:.0f} KB)")
