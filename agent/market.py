"""Market data layer: the only module that talks to yfinance or news feeds.

Returns small dicts ready for tool outputs (never raw price history) or raises
MarketDataError with a message the user can act on. All network access goes
through a Fetcher so tests can swap in fakes.

Supported: NSE (.NS), BSE (.BO), US listings, and a fixed set of indices.
"""

from __future__ import annotations

import logging
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time, timedelta
from email.utils import parsedate_to_datetime
from typing import Any, Protocol
from zoneinfo import ZoneInfo

import pandas as pd

from agent import analytics

IST = ZoneInfo("Asia/Kolkata")
ET_TZ = ZoneInfo("America/New_York")

# Longest lookback any tool needs, plus a buffer so the first close of the
# window exists even if the exact start date was a weekend or holiday.
HISTORY_YEARS = 5
HISTORY_BUFFER_DAYS = 15

FX_USD_INR = "INR=X"  # INR per 1 USD

# Cache lifetimes
PRICE_TTL_OPEN = timedelta(minutes=15)
PRICE_TTL_CLOSED_MAX = timedelta(hours=2)
EXISTS_TTL = timedelta(days=7)
MISSING_TTL = timedelta(days=1)  # so new listings show up within a day
INFO_TTL = timedelta(days=1)
NEWS_TTL = timedelta(hours=1)
SEARCH_TTL = timedelta(days=1)
SEARCH_FETCH = 16  # results requested per search (tool limit is at most 8 after filtering)
MEMO_SECONDS = timedelta(seconds=60)

HOLIDAY_NOTE = "exchange holidays not checked"


class MarketDataError(Exception):
    """A data problem worth showing to the model/user (bad ticker, no data, ...)."""


# --- markets -------------------------------------------------------------------


@dataclass(frozen=True)
class MarketInfo:
    code: str
    tz: ZoneInfo
    tz_label: str
    open: time
    close: time
    currency: str
    broad_benchmark: str


MARKETS: dict[str, MarketInfo] = {
    "IN": MarketInfo("IN", IST, "IST", time(9, 15), time(15, 30), "INR", "^NSEI"),
    "US": MarketInfo("US", ET_TZ, "ET", time(9, 30), time(16, 0), "USD", "^GSPC"),
}

INDICES: dict[str, tuple[str, str]] = {
    # symbol: (market, name)
    "^NSEI": ("IN", "Nifty 50"),
    "^BSESN": ("IN", "BSE Sensex"),
    "^NSEBANK": ("IN", "Nifty Bank"),
    "^CNXIT": ("IN", "Nifty IT"),
    "^CNXAUTO": ("IN", "Nifty Auto"),
    "^CNXPHARMA": ("IN", "Nifty Pharma"),
    "^CNXFMCG": ("IN", "Nifty FMCG"),
    "^CNXMETAL": ("IN", "Nifty Metal"),
    "^CNXENERGY": ("IN", "Nifty Energy"),
    "^CNXREALTY": ("IN", "Nifty Realty"),
    "^CNXINFRA": ("IN", "Nifty Infrastructure"),
    "^INDIAVIX": ("IN", "India VIX"),
    "^GSPC": ("US", "S&P 500"),
    "^IXIC": ("US", "Nasdaq Composite"),
    "^NDX": ("US", "Nasdaq 100"),
    "^DJI": ("US", "Dow Jones Industrial Average"),
    "^RUT": ("US", "Russell 2000"),
    "^VIX": ("US", "CBOE VIX"),
}

# yfinance sector name -> sector benchmark
SECTOR_BENCHMARKS: dict[str, dict[str, str]] = {
    "IN": {
        "Technology": "^CNXIT",
        "Healthcare": "^CNXPHARMA",
        "Consumer Defensive": "^CNXFMCG",
        "Basic Materials": "^CNXMETAL",
        "Energy": "^CNXENERGY",
        "Real Estate": "^CNXREALTY",
        "Industrials": "^CNXINFRA",
    },
    "US": {
        "Technology": "XLK",
        "Financial Services": "XLF",
        "Healthcare": "XLV",
        "Energy": "XLE",
        "Consumer Cyclical": "XLY",
        "Consumer Defensive": "XLP",
        "Industrials": "XLI",
        "Basic Materials": "XLB",
        "Utilities": "XLU",
        "Real Estate": "XLRE",
        "Communication Services": "XLC",
    },
}
# India: some sectors only have a fitting index for certain industries.
IN_INDUSTRY_BENCHMARKS: dict[str, str] = {
    "Banks - Regional": "^NSEBANK",
    "Banks - Diversified": "^NSEBANK",
    "Auto Manufacturers": "^CNXAUTO",
    "Auto Parts": "^CNXAUTO",
}
BENCHMARK_NAMES: dict[str, str] = {
    **{s: n for s, (_, n) in INDICES.items()},
    "XLK": "Technology Select Sector SPDR",
    "XLF": "Financial Select Sector SPDR",
    "XLV": "Health Care Select Sector SPDR",
    "XLE": "Energy Select Sector SPDR",
    "XLY": "Consumer Discretionary Select Sector SPDR",
    "XLP": "Consumer Staples Select Sector SPDR",
    "XLI": "Industrial Select Sector SPDR",
    "XLB": "Materials Select Sector SPDR",
    "XLU": "Utilities Select Sector SPDR",
    "XLRE": "Real Estate Select Sector SPDR",
    "XLC": "Communication Services Select Sector SPDR",
}


# --- fetching --------------------------------------------------------------------


class Fetcher(Protocol):
    def history(
        self,
        symbol: str,
        *,
        start: date | None = None,
        period: str | None = None,
        auto_adjust: bool = True,
    ) -> pd.DataFrame: ...

    def info(self, symbol: str) -> dict: ...

    def http_get(self, url: str, timeout: float) -> bytes: ...

    def search(self, query: str, max_results: int) -> list[dict]: ...


class YFinanceFetcher:
    """Live data from yfinance (no API key) and plain HTTP for RSS."""

    def __init__(self) -> None:
        import yfinance  # imported lazily so tests never need it

        self._yf = yfinance
        # yfinance logs "possibly delisted" noise for every miss; we report errors ourselves
        logging.getLogger("yfinance").setLevel(logging.CRITICAL)

    def history(self, symbol, *, start=None, period=None, auto_adjust=True):
        try:
            return self._yf.Ticker(symbol).history(
                start=start, period=period, auto_adjust=auto_adjust, raise_errors=False
            )
        except Exception as e:  # network, rate limit, parsing
            raise MarketDataError(_yf_error(symbol, e)) from e

    def info(self, symbol):
        try:
            return self._yf.Ticker(symbol).info or {}
        except Exception as e:
            if "404" in str(e) or "Not Found" in str(e):
                return {}
            raise MarketDataError(_yf_error(symbol, e)) from e

    def search(self, query, max_results):
        try:
            found = self._yf.Search(
                query, max_results=max_results, news_count=0, enable_fuzzy_query=True
            )
            return list(found.quotes or [])
        except Exception as e:
            raise MarketDataError(_yf_error(query, e)) from e

    def http_get(self, url, timeout):
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible)"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()


def _yf_error(symbol: str, e: Exception) -> str:
    if "rate" in type(e).__name__.lower() or "Too Many Requests" in str(e):
        return "Yahoo Finance rate limit hit; try again in a minute"
    return f"Yahoo Finance request for {symbol} failed: {type(e).__name__}"


# --- instruments -------------------------------------------------------------------


@dataclass(frozen=True)
class Instrument:
    symbol: str  # yfinance symbol, e.g. INFY.NS, AAPL, ^NSEI
    market: str  # IN | US
    exchange: str  # NSE | BSE | US | INDEX
    currency: str
    also_listed_as: str | None = field(default=None)

    @property
    def is_index(self) -> bool:
        return self.exchange == "INDEX"

    def to_dict(self) -> dict:
        d = asdict(self)
        if d["also_listed_as"] is None:
            del d["also_listed_as"]
        return d


_PREFIX = re.compile(r"^(NSE|BSE|NASDAQ|NYSE|AMEX|US)\s*:\s*(.+)$")


def _normalize(raw: str) -> tuple[str, str | None]:
    """Clean user input; returns (symbol, market forced by an exchange prefix)."""
    s = raw.strip().upper().replace(" ", "")
    if not s:
        raise MarketDataError("empty ticker")
    m = _PREFIX.match(s)
    if m:
        ex, sym = m.groups()
        if ex == "NSE":
            return sym.removesuffix(".NS") + ".NS", "IN"
        if ex == "BSE":
            return sym.removesuffix(".BO") + ".BO", "IN"
        return sym, "US"
    # US share classes: BRK.B -> BRK-B (yfinance form). Only A/B/C, so foreign
    # one-letter exchange suffixes like VOD.L or 7203.T are still rejected later.
    if re.fullmatch(r"[A-Z]+\.[ABC]", s):
        s = s.replace(".", "-")
    return s, None


class Cache(Protocol):
    """Persistent key/value cache with expiry (agent.memory.Memory implements it)."""

    def cache_get(self, key: str) -> Any | None: ...

    def cache_set(self, key: str, value: Any, expires_at: datetime) -> None: ...


class MarketData:
    """Market data access. Every fetch goes through a two-level cache: an in-process
    memo, then an optional persistent Cache (SQLite), both with expiry times.

    Raw data is cached (recent rows, closes, company info), not finished tool
    outputs, so labels like market status and as-of are always computed fresh.
    """

    def __init__(
        self,
        fetcher: Fetcher | None = None,
        default_market: str = "IN",
        now: Callable[[], datetime] | None = None,
        cache: Cache | None = None,
    ) -> None:
        self.fetcher = fetcher if fetcher is not None else YFinanceFetcher()
        self.default_market = default_market
        self.now = now or (lambda: datetime.now(IST))
        self.cache = cache
        self._memo: dict[str, tuple[datetime, Any]] = {}

    # --- caching ----------------------------------------------------------------------

    def _cached(
        self,
        key: str,
        expires: Callable[[Any], datetime],
        fetch: Callable[[], Any],
        encode: Callable[[Any], Any] = lambda v: v,
        decode: Callable[[Any], Any] = lambda v: v,
    ) -> Any:
        now = self.now()
        hit = self._memo.get(key)
        if hit and hit[0] > now:
            return hit[1]
        if self.cache is not None:
            stored = self.cache.cache_get(key)
            if stored is not None:
                value = decode(stored)
                # the persistent cache checked expiry; keep it in memory briefly
                self._memo[key] = (now + MEMO_SECONDS, value)
                return value
        value = fetch()
        until = expires(value)
        self._memo[key] = (until, value)
        if self.cache is not None:
            self.cache.cache_set(key, encode(value), until)
        return value

    def price_data_expiry(self, symbol: str) -> datetime:
        """When cached prices for `symbol` go stale: 15 min while its market trades,
        otherwise the next open or 2 hours, whichever is sooner (Yahoo sometimes
        fills in a session's close late)."""
        now = self.now()
        market = market_of(symbol)
        if market is None or self.market_status(market)["status"] == "open":
            return now + PRICE_TTL_OPEN
        return min(self.next_open(market), now + PRICE_TTL_CLOSED_MAX)

    def _in(self, delta: timedelta) -> Callable[[Any], datetime]:
        return lambda _: self.now() + delta

    def recent(self, symbol: str) -> pd.DataFrame:
        """Last ~5 sessions, unadjusted, raw rows (incl. a row with an empty close)."""
        return self._cached(
            f"recent:{symbol}",
            lambda _: self.price_data_expiry(symbol),
            lambda: _frame_or_empty(self.fetcher.history(symbol, period="5d", auto_adjust=False)),
            encode_frame,
            decode_frame,
        )

    # --- resolution --------------------------------------------------------------

    def _symbol_exists(self, symbol: str) -> bool:
        return self._cached(
            f"exists:{symbol}",
            lambda found: self.now() + (EXISTS_TTL if found else MISSING_TTL),
            lambda: not self.recent(symbol).empty,
        )

    def resolve(self, raw: str, market: str | None = None) -> Instrument:
        """Turn user input into a concrete listing. See PRD 6.1 for the rules."""
        symbol, forced = _normalize(raw)
        market = (market or forced or "").upper() or None
        if market not in (None, "IN", "US"):
            raise MarketDataError(f"market must be IN or US, got {market!r}")

        if symbol.startswith("^"):
            if symbol not in INDICES:
                known = ", ".join(INDICES)
                raise MarketDataError(f"unsupported index {symbol}; supported: {known}")
            mkt = INDICES[symbol][0]
            return Instrument(symbol, mkt, "INDEX", MARKETS[mkt].currency)

        if "." in symbol:
            suffix = symbol.rsplit(".", 1)[1]
            if suffix not in ("NS", "BO"):
                raise MarketDataError(
                    f"{symbol}: only NSE (.NS), BSE (.BO) and US listings are supported"
                )
            if symbol.split(".")[0].isdigit():
                raise MarketDataError(
                    f"{symbol}: BSE numeric codes aren't supported; use the symbol, e.g. INFY.BO"
                )
            if not self._symbol_exists(symbol):
                raise MarketDataError(f"unknown ticker {symbol}")
            ex = "NSE" if suffix == "NS" else "BSE"
            return Instrument(symbol, "IN", ex, "INR")

        in_sym = symbol + ".NS"
        if market == "IN":
            if self._symbol_exists(in_sym):
                return Instrument(in_sym, "IN", "NSE", "INR")
            raise MarketDataError(f"unknown ticker {symbol} on NSE (try {symbol}.BO for BSE)")
        if market == "US":
            if self._symbol_exists(symbol):
                return Instrument(symbol, "US", "US", "USD")
            raise MarketDataError(f"unknown ticker {symbol} on US exchanges")

        us, india = self._symbol_exists(symbol), self._symbol_exists(in_sym)
        if us and india:
            if self.default_market == "US":
                return Instrument(symbol, "US", "US", "USD", also_listed_as=in_sym)
            return Instrument(in_sym, "IN", "NSE", "INR", also_listed_as=symbol)
        if india:
            return Instrument(in_sym, "IN", "NSE", "INR")
        if us:
            return Instrument(symbol, "US", "US", "USD")
        raise MarketDataError(f"unknown ticker {symbol} on NSE or US exchanges")

    # --- raw-ish data (internal: never hand these to the LLM) ----------------------

    def info(self, inst: Instrument) -> dict:
        return self._cached(
            f"info:{inst.symbol}", self._in(INFO_TTL), lambda: self.fetcher.info(inst.symbol) or {}
        )

    def name(self, inst: Instrument) -> str:
        if inst.is_index:
            return INDICES[inst.symbol][1]
        info = self.info(inst)
        return info.get("longName") or info.get("shortName") or inst.symbol

    def closes(self, symbol: str) -> pd.Series:
        """Adjusted daily closes covering HISTORY_YEARS plus a buffer (cleaned)."""

        def fetch() -> pd.Series:
            start = self.now().date() - timedelta(days=365 * HISTORY_YEARS + HISTORY_BUFFER_DAYS)
            df = self.fetcher.history(symbol, start=start, auto_adjust=True)
            if df is None or df.empty or "Close" not in df:
                raise MarketDataError(f"no price history for {symbol}")
            return analytics.clean(df["Close"])

        return self._cached(
            f"closes:{symbol}",
            lambda _: self.price_data_expiry(symbol),
            fetch,
            encode_series,
            decode_series,
        )

    # --- market clock -------------------------------------------------------------------

    def market_status(self, market: str) -> dict:
        m = MARKETS[market]
        local = self.now().astimezone(m.tz)
        is_open = local.weekday() < 5 and m.open <= local.time() < m.close
        return {
            "market": market,
            "status": "open" if is_open else "closed",
            "local_time": local.strftime(f"%Y-%m-%d %H:%M {m.tz_label}"),
            "note": HOLIDAY_NOTE,
        }

    def next_open(self, market: str) -> datetime:
        """The next session open after now (weekends skipped; holidays not known)."""
        m = MARKETS[market]
        local = self.now().astimezone(m.tz)
        candidate = datetime.combine(local.date(), m.open, tzinfo=m.tz)
        if local >= candidate:
            candidate += timedelta(days=1)
        while candidate.weekday() >= 5:
            candidate += timedelta(days=1)
        return candidate

    def _ist(self, dt: datetime | None = None) -> str:
        return (dt or self.now()).astimezone(IST).strftime("%Y-%m-%d %H:%M IST")

    # --- currency conversion ----------------------------------------------------------

    def usd_inr(self) -> tuple[float, str]:
        """Latest USD/INR rate (INR per 1 USD) and its as-of label (cached ~15 min)."""
        df = self.recent(FX_USD_INR)
        close = analytics.clean(df["Close"]) if "Close" in df else pd.Series(dtype=float)
        if close.empty:
            raise MarketDataError("USD/INR rate unavailable")
        label = f"close of {close.index[-1].strftime('%Y-%m-%d')}"
        return float(close.iloc[-1]), label

    def inr_equivalent(self, usd_amounts: dict[str, float | None]) -> dict:
        """Convert USD amounts to INR at the latest rate.

        Returns {"<field>": inr_amount, ..., "usd_inr": rate, "rate_as_of": label},
        or {"unavailable": reason} if the rate can't be fetched. None amounts are skipped.
        """
        try:
            rate, as_of = self.usd_inr()
        except MarketDataError as e:
            return {"unavailable": str(e)}
        out: dict = {k: round(v * rate, 2) for k, v in usd_amounts.items() if v is not None}
        return {**out, "usd_inr": round(rate, 4), "rate_as_of": as_of}

    # --- outputs for tools ------------------------------------------------------------

    def quote(self, inst: Instrument) -> dict:
        df = self.recent(inst.symbol)
        if df.empty or len(df) < 2:
            raise MarketDataError(f"no recent prices for {inst.symbol}")
        close = analytics.clean(df["Close"])
        price, prev = float(close.iloc[-1]), float(close.iloc[-2])
        status = self.market_status(inst.market)
        last_day = close.index[-1].date()
        today_local = self.now().astimezone(MARKETS[inst.market].tz).date()
        if status["status"] == "open" and last_day == today_local:
            as_of = f"intraday, delayed ~15 min, {self._ist()}"
        else:
            as_of = f"close of {last_day.isoformat()}"
        out = {
            **inst.to_dict(),
            "name": self.name(inst),
            "price": round(price, 2),
            "prev_close": round(prev, 2),
            "change": round(price - prev, 2),
            "change_pct": round((price / prev - 1) * 100, 2),
            "as_of": as_of,
            "market_status": status["status"],
            "source": "yfinance",
        }
        # Yahoo sometimes lists the newest session with an empty close; say so
        raw_idx = pd.DatetimeIndex(df.index)
        raw_last = (raw_idx.tz_localize(None) if raw_idx.tz else raw_idx).max().date()
        if raw_last > last_day:
            out["note"] = f"no close yet for {raw_last.isoformat()} in Yahoo data"
        # index points aren't money, so only USD-priced stocks/ETFs get rupee equivalents
        if inst.currency == "USD" and not inst.is_index:
            out["inr_equivalent"] = self.inr_equivalent(
                {"price": out["price"], "prev_close": out["prev_close"], "change": out["change"]}
            )
        return out

    def fundamentals(self, inst: Instrument) -> dict:
        if inst.is_index:
            raise MarketDataError(f"{inst.symbol} is an index; fundamentals are for stocks")
        info = self.info(inst)
        if not info or not info.get("quoteType"):
            raise MarketDataError(f"no fundamentals available for {inst.symbol}")
        cur = info.get("currency") or inst.currency
        fin_cur = info.get("financialCurrency") or cur

        def num(key: str, scale: float = 1.0, digits: int = 2) -> float | None:
            v = info.get(key)
            if isinstance(v, int | float) and pd.notna(v):
                return round(float(v) * scale, digits)
            return None

        fields = {
            "name": info.get("longName") or info.get("shortName"),
            "sector": info.get("sector"),
            "industry": info.get("industry"),
            "market_cap": money(info.get("marketCap"), cur),
            "trailing_pe": num("trailingPE"),
            "forward_pe": num("forwardPE"),
            "price_to_book": num("priceToBook"),
            "trailing_eps": num("trailingEps"),
            # statements are reported in financialCurrency (USD for INFY even on NSE)
            "revenue_ttm": money(info.get("totalRevenue"), fin_cur),
            "profit_margin_pct": num("profitMargins", 100),
            "roe_pct": num("returnOnEquity", 100),
            "debt_to_equity_pct": num("debtToEquity"),  # yfinance reports this in %
            "dividend_yield_pct": num("dividendYield"),  # yfinance reports this in %
            "week52_high": num("fiftyTwoWeekHigh"),
            "week52_low": num("fiftyTwoWeekLow"),
            # Yahoo's beta for Indian listings is implausible (e.g. 0.02 for INFY.NS)
            "beta": num("beta") if inst.market == "US" else None,
        }
        missing = [k for k, v in fields.items() if v is None]
        out = {
            **inst.to_dict(),
            **fields,
            "currency": cur,
            "missing": missing,
            "as_of": self._ist(),
            "source": "yfinance",
        }
        inr = self._fundamentals_inr(info, cur, fin_cur, fields)
        if inr:
            out["inr_equivalent"] = inr
        return out

    def _fundamentals_inr(self, info: dict, cur: str, fin_cur: str, fields: dict) -> dict:
        """Rupee versions of the USD money fields (market cap, revenue, 52-week range)."""
        usd: dict[str, float | None] = {}
        if cur == "USD":
            usd["market_cap"] = _finite(info.get("marketCap"))
            usd["week52_high"] = fields["week52_high"]
            usd["week52_low"] = fields["week52_low"]
        if fin_cur == "USD":
            usd["revenue_ttm"] = _finite(info.get("totalRevenue"))
        if not any(v is not None for v in usd.values()):
            return {}
        inr = self.inr_equivalent(usd)
        for key in ("market_cap", "revenue_ttm"):  # big amounts: show in crore like elsewhere
            if key in inr:
                inr[key] = money(inr[key], "INR")
        return inr

    def benchmarks(self, inst: Instrument) -> list[dict]:
        """Broad index for the market plus a sector index/ETF when one fits."""
        out = [{"symbol": MARKETS[inst.market].broad_benchmark, "kind": "broad"}]
        if not inst.is_index:
            info = self.info(inst)
            sector, industry = info.get("sector"), info.get("industry")
            sym = None
            if inst.market == "IN":
                sym = IN_INDUSTRY_BENCHMARKS.get(industry or "")
            sym = sym or SECTOR_BENCHMARKS[inst.market].get(sector or "")
            if sym and sym != inst.symbol:
                out.append({"symbol": sym, "kind": "sector"})
        for b in out:
            b["name"] = BENCHMARK_NAMES.get(b["symbol"], b["symbol"])
        return out

    def search(self, query: str, limit: int = 5) -> dict:
        """Company/index name -> supported listings (NSE, BSE, US; stocks, ETFs, indices)."""
        q = query.strip()
        if not q:
            raise MarketDataError("empty search query")
        raw = self._cached(
            f"search:{q.lower()}",
            self._in(SEARCH_TTL),
            lambda: self.fetcher.search(q, max_results=SEARCH_FETCH),
        )
        matches, seen = [], set()
        for r in raw:
            m = _search_match(r)
            if m and m["symbol"] not in seen:
                seen.add(m["symbol"])
                matches.append(m)
        out = {"query": q, "matches": matches[:limit], "source": "yfinance-search"}
        if not matches:
            out["note"] = "no NSE, BSE or US listing found; ask the user for the symbol"
        return out

    def news(self, inst: Instrument, limit: int = 5) -> dict:
        query = _news_query(self.name(inst), inst)
        hl, gl = ("en-IN", "IN") if inst.market == "IN" else ("en-US", "US")
        url = "https://news.google.com/rss/search?" + urllib.parse.urlencode(
            {"q": query, "hl": hl, "gl": gl, "ceid": f"{gl}:en"}
        )

        def fetch() -> list[dict]:
            try:
                xml_bytes = self.fetcher.http_get(url, timeout=8)
            except Exception as e:
                raise MarketDataError(f"news feed unavailable: {type(e).__name__}") from e
            return parse_news_rss(xml_bytes)

        items = self._cached(f"news:{url}", self._in(NEWS_TTL), fetch)[:limit]
        return {
            "symbol": inst.symbol,
            "query": query,
            "headlines": items,
            "as_of": self._ist(),
            "source": "google-news-rss",
        }


# --- helpers ----------------------------------------------------------------------------


def market_of(symbol: str) -> str | None:
    """Which market's clock governs a symbol's prices (None = round-the-clock, e.g. FX)."""
    if symbol.endswith((".NS", ".BO")):
        return "IN"
    if symbol.startswith("^"):
        return INDICES[symbol][0] if symbol in INDICES else None
    if symbol.endswith("=X"):
        return None
    return "US"


def _frame_or_empty(df: pd.DataFrame | None) -> pd.DataFrame:
    return df if df is not None else pd.DataFrame()


def encode_frame(df: pd.DataFrame) -> dict:
    """Close/Volume rows -> JSON, keeping exchange-local wall times and the tz name."""
    if df.empty:
        return {"tz": None, "index": [], "close": [], "volume": []}
    idx = pd.DatetimeIndex(df.index)
    tz = str(idx.tz) if idx.tz is not None else None
    naive = idx.tz_localize(None) if idx.tz is not None else idx
    close = df["Close"] if "Close" in df else pd.Series([None] * len(df))
    volume = df["Volume"] if "Volume" in df else pd.Series([0] * len(df))
    return {
        "tz": tz,
        "index": [t.isoformat() for t in naive],
        "close": [None if pd.isna(v) else float(v) for v in close],
        "volume": [None if pd.isna(v) else float(v) for v in volume],
    }


def decode_frame(d: dict) -> pd.DataFrame:
    if not d["index"]:
        return pd.DataFrame()
    idx = pd.DatetimeIndex(pd.to_datetime(d["index"]))
    if d["tz"]:
        idx = idx.tz_localize(d["tz"])
    return pd.DataFrame(
        {"Close": pd.array(d["close"], dtype="float64"), "Volume": d["volume"]}, index=idx
    )


def encode_series(s: pd.Series) -> dict:
    return {"dates": [t.strftime("%Y-%m-%d") for t in s.index], "values": s.tolist()}


def decode_series(d: dict) -> pd.Series:
    return pd.Series(d["values"], index=pd.DatetimeIndex(d["dates"]), dtype="float64")


# Yahoo exchange codes for US venues (NASDAQ tiers, NYSE, NYSE American/Arca, Cboe BZX)
US_EXCHANGES = {"NMS", "NGM", "NCM", "NAS", "NYQ", "ASE", "PCX", "BTS"}
SEARCH_TYPES = {"EQUITY": "equity", "ETF": "etf", "INDEX": "index"}


def _search_match(r: dict) -> dict | None:
    """One Yahoo search hit -> a supported match, or None to drop it."""
    symbol = str(r.get("symbol") or "").upper()
    kind = SEARCH_TYPES.get(str(r.get("quoteType") or "").upper())
    if not symbol or kind is None:
        return None
    if kind == "index":
        if symbol not in INDICES:
            return None
        exchange = "INDEX"
    elif symbol.endswith(".NS"):
        exchange = "NSE"
    elif symbol.endswith(".BO"):
        exchange = "BSE"
    elif r.get("exchange") in US_EXCHANGES and "." not in symbol:
        exchange = "US"
    else:
        return None
    name = r.get("longname") or r.get("shortname") or symbol
    return {"symbol": symbol, "name": name, "exchange": exchange, "type": kind}


def _finite(v) -> float | None:
    return float(v) if isinstance(v, int | float) and pd.notna(v) else None


def money(amount: float | int | None, currency: str) -> str | None:
    """Compact money string: INR in crore (₹1,23,456 Cr style kept simple), USD in B/T."""
    if not isinstance(amount, int | float) or pd.isna(amount):
        return None
    if currency == "INR":
        return f"₹{amount / 1e7:,.0f} Cr"
    symbol = "$" if currency == "USD" else f"{currency} "
    for div, unit in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
        if abs(amount) >= div:
            return f"{symbol}{amount / div:,.2f}{unit}"
    return f"{symbol}{amount:,.0f}"


_NAME_SUFFIXES = re.compile(
    r"[,.]?\s+(limited|ltd\.?|inc\.?|incorporated|corporation|corp\.?|plc|co\.?)$", re.I
)


def _news_query(name: str, inst: Instrument) -> str:
    clean = _NAME_SUFFIXES.sub("", name.strip()).strip()
    if inst.is_index:
        return f'"{clean}" when:7d'
    return f'"{clean}" stock when:7d'


def parse_news_rss(xml_bytes: bytes) -> list[dict]:
    """Google News RSS -> newest-first, de-duplicated headlines."""
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as e:
        raise MarketDataError("news feed returned malformed data") from e
    items, seen = [], set()
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        source = (item.findtext("source") or "").strip()
        if source and title.endswith(f" - {source}"):
            title = title[: -len(f" - {source}")].strip()
        key = re.sub(r"\W+", " ", title.lower()).strip()
        if not title or key in seen:
            continue
        seen.add(key)
        published = None
        raw_date = item.findtext("pubDate")
        if raw_date:
            try:
                published = parsedate_to_datetime(raw_date).astimezone(IST)
            except (TypeError, ValueError):
                published = None
        items.append(
            {
                "title": title,
                "source": source or None,
                "published": published.strftime("%Y-%m-%d %H:%M IST") if published else None,
                "_ts": published.timestamp() if published else 0.0,
            }
        )
    items.sort(key=lambda d: d["_ts"], reverse=True)
    for d in items:
        del d["_ts"]
    return items


# --- dev entry point: `uv run python -m agent.market INFY [IN|US]` (no API key needed) ----

if __name__ == "__main__":
    import json
    import sys

    md = MarketData()
    raw = sys.argv[1] if len(sys.argv) > 1 else "INFY"
    mkt = sys.argv[2] if len(sys.argv) > 2 else None
    try:
        inst = md.resolve(raw, mkt)
        print(json.dumps(inst.to_dict(), indent=2))
        print(json.dumps(md.quote(inst), indent=2, ensure_ascii=False))
        if not inst.is_index:
            print(json.dumps(md.fundamentals(inst), indent=2, ensure_ascii=False))
        print(json.dumps(md.benchmarks(inst), indent=2))
        print(json.dumps(md.news(inst, limit=3), indent=2, ensure_ascii=False))
    except MarketDataError as e:
        print(f"MarketDataError: {e}")
