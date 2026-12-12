"""Tool registry: what the LLM can call.

Each tool = a pydantic args model + a handler returning a small dict.
Registry.execute() never raises: every failure becomes {"error": ...} so the
model can read it and recover. Specs are plain JSON Schema (provider-neutral);
llm.py converts them for the provider.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from agent import analytics
from agent.market import FX_USD_INR, Instrument, MarketData, MarketDataError
from agent.memory import MemoryInputError

log = logging.getLogger("shirabe.tools")

Market = Literal["IN", "US"]
Period = Literal["1w", "1m", "3m", "6m", "ytd", "1y", "3y", "5y"]

BENCHMARK_PERIODS = ("1m", "3m", "ytd", "1y")


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[Any], dict]


class Registry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool {tool.name}")
        self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return list(self._tools)

    def specs(self) -> list[dict]:
        """[{"name", "description", "parameters": JSON Schema}] for the LLM."""
        return [
            {
                "name": t.name,
                "description": t.description,
                "parameters": clean_schema(t.args_model.model_json_schema()),
            }
            for t in self._tools.values()
        ]

    def execute(self, name: str, args: dict | None) -> dict:
        tool = self._tools.get(name)
        if tool is None:
            return {"error": f"unknown tool {name!r}", "available": self.names()}
        try:
            parsed = tool.args_model.model_validate(args or {})
        except ValidationError as e:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in err['loc']) or 'args'}: {err['msg']}"
                for err in e.errors()
            )
            return {"error": f"invalid arguments: {problems}"}
        try:
            return tool.handler(parsed)
        except MarketDataError as e:
            return {"error": error_text(e)}
        except MemoryInputError as e:
            return {"error": str(e)}
        except Exception as e:  # a bug in our code: report it, don't crash the loop
            log.exception("tool %s failed", name)
            return {"error": f"internal error in {name}: {type(e).__name__}"}


SEARCH_HINT = " (if that is a company name, call search_ticker to find the symbol)"


def error_text(e: MarketDataError) -> str:
    """Error message for the model, nudging it to search when a name was used as a ticker."""
    msg = str(e)
    return msg + SEARCH_HINT if msg.startswith("unknown ticker") else msg


# --- JSON Schema cleanup ----------------------------------------------------------------


def clean_schema(schema: dict) -> dict:
    """Inline $refs, drop titles, collapse Optional[X] to X. Keeps specs small."""
    defs = schema.get("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, list):
            return [walk(n) for n in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            target = defs[node["$ref"].rsplit("/", 1)[-1]]
            return walk({**target, **{k: v for k, v in node.items() if k != "$ref"}})
        out = {k: walk(v) for k, v in node.items() if k not in ("title", "$defs")}
        any_of = out.get("anyOf")
        if isinstance(any_of, list):
            non_null = [s for s in any_of if s.get("type") != "null"]
            if len(non_null) == 1 and len(non_null) < len(any_of):
                del out["anyOf"]
                out = {**non_null[0], **out}
        if out.get("default", ...) is None:
            del out["default"]
        return out

    return walk(schema)


# --- argument models -------------------------------------------------------------------

TICKER_DESC = "Symbol, e.g. INFY, INFY.NS, TCS.BO, AAPL, ^NSEI"
MARKET_DESC = "Force IN (NSE) or US when a bare symbol is listed in both"


class TickerArgs(BaseModel):
    ticker: str = Field(min_length=1, max_length=25, description=TICKER_DESC)
    market: Market | None = Field(default=None, description=MARKET_DESC)


class CompareArgs(BaseModel):
    tickers: list[str] = Field(min_length=2, max_length=5, description="2-5 symbols")
    period: Period = Field(default="1y", description="Return period")
    market: Market | None = Field(default=None, description=MARKET_DESC)


class SearchArgs(BaseModel):
    query: str = Field(min_length=1, max_length=60, description="Company or index name")
    limit: int = Field(default=5, ge=1, le=8, description="Max matches")


class NewsArgs(TickerArgs):
    limit: int = Field(default=5, ge=1, le=8, description="Max headlines")


# --- handlers ---------------------------------------------------------------------------


def _close_label(md: MarketData, symbol: str) -> str:
    return f"close of {md.closes(symbol).index[-1].strftime('%Y-%m-%d')}"


def _drawdown_in(closes, period: str) -> dict | None:
    w = analytics.window(closes, period)
    if w is None:
        return None
    return {"period": period, **analytics.max_drawdown(w)}


def _benchmark_rows(md: MarketData, inst: Instrument, closes) -> list[dict]:
    rows = []
    for b in md.benchmarks(inst):
        if b["symbol"] == inst.symbol:
            continue
        row = {"symbol": b["symbol"], "name": b["name"], "kind": b["kind"]}
        try:
            bench = md.closes(b["symbol"])
        except MarketDataError as e:
            row["error"] = str(e)
        else:
            rel = {p: analytics.relative_return(closes, bench, p) for p in BENCHMARK_PERIODS}
            row["benchmark_return_pct"] = {p: r["benchmark_pct"] for p, r in rel.items()}
            row["excess_return_pct"] = {p: r["excess_pct"] for p, r in rel.items()}
        rows.append(row)
    return rows


def build_registry(md: MarketData) -> Registry:
    reg = Registry()

    def get_quote(a: TickerArgs) -> dict:
        return md.quote(md.resolve(a.ticker, a.market))

    def get_fundamentals(a: TickerArgs) -> dict:
        return md.fundamentals(md.resolve(a.ticker, a.market))

    def price_stats(a: TickerArgs) -> dict:
        inst = md.resolve(a.ticker, a.market)
        closes = md.closes(inst.symbol)
        return {
            **inst.to_dict(),
            "name": md.name(inst),
            "last_close": round(float(closes.iloc[-1]), 2),
            "as_of": _close_label(md, inst.symbol),
            "history_start": closes.index[0].strftime("%Y-%m-%d"),
            "returns_pct": analytics.period_returns(closes),
            "volatility_1y_pct": analytics.annualized_volatility(closes),
            "drawdown_1y": _drawdown_in(closes, "1y"),
            "drawdown_max_window": {
                "since": closes.index[0].strftime("%Y-%m-%d"),
                **analytics.max_drawdown(closes),
            },
            "moving_averages": analytics.moving_averages(closes),
            "vs_benchmarks": _benchmark_rows(md, inst, closes),
            "source": "yfinance",
        }

    def compare_returns(a: CompareArgs) -> dict:
        rows, insts, seen = [], [], set()
        for raw in a.tickers:
            try:
                inst = md.resolve(raw, a.market)
            except MarketDataError as e:
                rows.append({"input": raw, "error": error_text(e)})
                continue
            if inst.symbol in seen:
                continue
            seen.add(inst.symbol)
            insts.append(inst)

        currencies = {i.currency for i in insts}
        fx = None
        if len(currencies) > 1:
            try:
                fx = md.closes(FX_USD_INR)
            except MarketDataError:
                fx = None

        for inst in insts:
            row: dict = {**inst.to_dict(), "name": md.name(inst)}
            try:
                closes = md.closes(inst.symbol)
            except MarketDataError as e:
                rows.append({**row, "error": str(e)})
                continue
            w = analytics.window(closes, a.period)
            row["return_pct"] = analytics.period_return(closes, a.period)
            row["volatility_pct"] = analytics.annualized_volatility(w) if w is not None else None
            row["max_drawdown_pct"] = (
                analytics.max_drawdown(w)["max_drawdown_pct"] if w is not None else None
            )
            if fx is not None:
                # same-period return as seen from the other currency
                if inst.currency == "INR":
                    row["return_in_usd_pct"] = analytics.fx_adjusted_return(closes, fx, a.period)
                else:
                    row["return_in_inr_pct"] = analytics.fx_adjusted_return(
                        closes, 1 / fx, a.period
                    )
            row["as_of"] = _close_label(md, inst.symbol)
            rows.append(row)

        bench_syms: dict[str, dict] = {}
        for inst in insts:
            for b in md.benchmarks(inst):
                bench_syms.setdefault(b["symbol"], b)
        benchmarks = []
        for sym, b in bench_syms.items():
            if sym in seen:
                continue
            try:
                ret = analytics.period_return(md.closes(sym), a.period)
            except MarketDataError as e:
                benchmarks.append({"symbol": sym, "name": b["name"], "error": str(e)})
                continue
            benchmarks.append({"symbol": sym, "name": b["name"], "return_pct": ret})

        out = {"period": a.period, "rows": rows, "benchmarks": benchmarks, "source": "yfinance"}
        if len(currencies) > 1:
            out["note"] = "mixed currencies: return_pct is in each listing's own currency" + (
                "" if fx is not None else "; FX data unavailable, no conversion"
            )
        return out

    def search_ticker(a: SearchArgs) -> dict:
        return md.search(a.query, limit=a.limit)

    def get_news(a: NewsArgs) -> dict:
        return md.news(md.resolve(a.ticker, a.market), limit=a.limit)

    reg.register(
        Tool(
            "search_ticker",
            "Find stock/ETF/index symbols on NSE, BSE and US exchanges by company or index "
            "name. Use it whenever the user gives a name instead of a symbol.",
            SearchArgs,
            search_ticker,
        )
    )
    reg.register(
        Tool(
            "get_quote",
            "Latest price and day change for a stock or index.",
            TickerArgs,
            get_quote,
        )
    )
    reg.register(
        Tool(
            "get_fundamentals",
            "Valuation and quality metrics (P/E, P/B, margins, ROE, debt, dividend, "
            "52-week range, sector) for a stock.",
            TickerArgs,
            get_fundamentals,
        )
    )
    reg.register(
        Tool(
            "price_stats",
            "Returns (1d to 5y), volatility, drawdowns, 50/200-day moving averages, and "
            "performance vs market and sector benchmarks for one stock or index.",
            TickerArgs,
            price_stats,
        )
    )
    reg.register(
        Tool(
            "compare_returns",
            "Compare 2-5 stocks/indices over one period: return, volatility, max drawdown, "
            "benchmarks, and currency-converted returns when markets differ.",
            CompareArgs,
            compare_returns,
        )
    )
    reg.register(
        Tool(
            "get_news",
            "Recent news headlines (last 7 days) for a stock or index.",
            NewsArgs,
            get_news,
        )
    )
    return reg
