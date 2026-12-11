from datetime import date, datetime, timedelta

import numpy as np
import pytest

from agent.market import (
    IST,
    Instrument,
    MarketData,
    MarketDataError,
    _normalize,
    money,
    parse_news_rss,
)
from tests.fakes import THU_9PM_IST, FakeFetcher, frame

EXISTING = {s: frame([100, 101, 102]) for s in ["INFY", "INFY.NS", "TCS.NS", "TCS.BO", "AAPL"]}


def md(default_market="IN", now=THU_9PM_IST, **kw) -> MarketData:
    fetcher = kw.pop("fetcher", None) or FakeFetcher(prices=dict(EXISTING), **kw)
    return MarketData(fetcher, default_market=default_market, now=lambda: now)


# --- normalization & resolution ---------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        (" infy ", ("INFY", None)),
        ("NSE:INFY", ("INFY.NS", "IN")),
        ("nse: infy.ns", ("INFY.NS", "IN")),
        ("BSE:TCS", ("TCS.BO", "IN")),
        ("NASDAQ:AAPL", ("AAPL", "US")),
        ("brk.b", ("BRK-B", None)),
        ("TCS.NS", ("TCS.NS", None)),
    ],
)
def test_normalize(raw, expected):
    assert _normalize(raw) == expected


def test_suffix_used_as_given():
    m = md()
    assert m.resolve("TCS.BO") == Instrument("TCS.BO", "IN", "BSE", "INR")
    assert m.resolve("infy.ns") == Instrument("INFY.NS", "IN", "NSE", "INR")


def test_dual_listing_uses_default_market_and_names_other():
    assert md("IN").resolve("INFY") == Instrument(
        "INFY.NS", "IN", "NSE", "INR", also_listed_as="INFY"
    )
    assert md("US").resolve("INFY") == Instrument(
        "INFY", "US", "US", "USD", also_listed_as="INFY.NS"
    )


def test_single_listing_wins_regardless_of_default():
    assert md("US").resolve("TCS").symbol == "TCS.NS"
    assert md("IN").resolve("AAPL").symbol == "AAPL"


def test_explicit_market_argument():
    m = md()
    assert m.resolve("INFY", market="us").symbol == "INFY"
    assert m.resolve("INFY", market="IN").also_listed_as is None
    with pytest.raises(MarketDataError, match="try AAPL.BO"):
        m.resolve("AAPL", market="IN")
    with pytest.raises(MarketDataError, match="must be IN or US"):
        m.resolve("INFY", market="JP")


@pytest.mark.parametrize(
    "raw, msg",
    [
        ("XYZQ", "unknown ticker XYZQ on NSE or US"),
        ("XYZQ.NS", "unknown ticker XYZQ.NS"),
        ("500209.BO", "numeric codes"),
        ("VOD.L", "only NSE"),
        ("^FTSE", "unsupported index"),
        ("   ", "empty ticker"),
    ],
)
def test_resolution_errors(raw, msg):
    with pytest.raises(MarketDataError, match=msg):
        md().resolve(raw)


def test_indices_resolve_without_network():
    m = md()
    assert m.resolve("^nsei") == Instrument("^NSEI", "IN", "INDEX", "INR")
    assert m.resolve("^GSPC").currency == "USD"
    assert m.fetcher.history_calls == []


def test_existence_checks_are_memoized():
    m = md()
    m.resolve("INFY")
    m.resolve("INFY")
    assert [c[0] for c in m.fetcher.history_calls] == ["INFY", "INFY.NS"]


# --- market clock ---------------------------------------------------------------------------


def test_market_status_by_timezone():
    m = md()
    assert m.market_status("IN")["status"] == "closed"
    us = m.market_status("US")
    assert us["status"] == "open" and us["local_time"] == "2025-12-11 10:30 ET"
    morning = md(now=datetime(2025, 12, 11, 10, 0, tzinfo=IST))
    assert morning.market_status("IN")["status"] == "open"
    saturday = md(now=datetime(2025, 12, 13, 11, 0, tzinfo=IST))
    assert saturday.market_status("IN")["status"] == "closed"


# --- quote -----------------------------------------------------------------------------------


def test_quote_closed_market():
    m = md()
    q = m.quote(m.resolve("TCS.NS"))
    assert q["price"] == 102 and q["prev_close"] == 101
    assert q["change"] == 1 and q["change_pct"] == 0.99
    assert q["as_of"] == "close of 2025-12-09"
    assert q["market_status"] == "closed" and "note" not in q


def test_quote_intraday_when_open_and_today():
    prices = {"AAPL": frame([200, 210], start="2025-12-10", tz="America/New_York")}
    m = md(fetcher=FakeFetcher(prices=prices))
    q = m.quote(Instrument("AAPL", "US", "US", "USD"))
    assert q["as_of"].startswith("intraday, delayed ~15 min")


def test_quote_notes_missing_latest_close():
    prices = {"^NSEI": frame([100, 101, np.nan], volume=[1, 1, 0])}
    m = md(fetcher=FakeFetcher(prices=prices))
    q = m.quote(m.resolve("^NSEI"))
    assert q["as_of"] == "close of 2025-12-08"
    assert q["note"] == "no close yet for 2025-12-09 in Yahoo data"


def test_quote_without_enough_data():
    m = md(fetcher=FakeFetcher(prices={"^NSEI": frame([100])}))
    with pytest.raises(MarketDataError, match="no recent prices"):
        m.quote(m.resolve("^NSEI"))


# --- fundamentals ----------------------------------------------------------------------------

INFY_INFO = {
    "quoteType": "EQUITY",
    "longName": "Infosys Limited",
    "currency": "INR",
    "financialCurrency": "USD",
    "sector": "Technology",
    "industry": "Information Technology Services",
    "marketCap": 4_876_994_609_152,
    "trailingPE": 16.031958,
    "totalRevenue": 20_366_999_552,
    "profitMargins": 0.16217,
    "debtToEquity": 8.567,
    "dividendYield": 4.23,
    "beta": float("nan"),
}


def test_fundamentals_scaling_currency_and_missing():
    m = md(infos={"INFY.NS": INFY_INFO})
    f = m.fundamentals(m.resolve("INFY.NS"))
    assert f["market_cap"] == "₹487,699 Cr"
    assert f["revenue_ttm"] == "$20.37B"  # financialCurrency, not trading currency
    assert f["trailing_pe"] == 16.03
    assert f["profit_margin_pct"] == 16.22
    assert f["debt_to_equity_pct"] == 8.57
    assert f["dividend_yield_pct"] == 4.23
    assert f["beta"] is None  # NaN treated as missing
    assert {"beta", "forward_pe", "roe_pct"} <= set(f["missing"])
    assert "sector" not in f["missing"]


def test_beta_kept_for_us_only():
    info = {"quoteType": "EQUITY", "beta": 1.07}
    m = md(infos={"AAPL": info, "TCS.NS": info})
    assert m.fundamentals(m.resolve("AAPL"))["beta"] == 1.07
    assert m.fundamentals(m.resolve("TCS.NS"))["beta"] is None


def test_fundamentals_errors():
    m = md()
    with pytest.raises(MarketDataError, match="is an index"):
        m.fundamentals(m.resolve("^NSEI"))
    with pytest.raises(MarketDataError, match="no fundamentals"):
        m.fundamentals(m.resolve("TCS.NS"))  # empty info


# --- benchmarks -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "inst, info, expected",
    [
        (
            Instrument("INFY.NS", "IN", "NSE", "INR"),
            {"sector": "Technology"},
            ["^NSEI", "^CNXIT"],
        ),
        (
            Instrument("HDFCBANK.NS", "IN", "NSE", "INR"),
            {"sector": "Financial Services", "industry": "Banks - Regional"},
            ["^NSEI", "^NSEBANK"],
        ),
        (
            Instrument("BAJFINANCE.NS", "IN", "NSE", "INR"),
            {"sector": "Financial Services", "industry": "Credit Services"},
            ["^NSEI"],
        ),
        (Instrument("AAPL", "US", "US", "USD"), {"sector": "Technology"}, ["^GSPC", "XLK"]),
        (Instrument("XYZ", "US", "US", "USD"), {}, ["^GSPC"]),
        (Instrument("^CNXIT", "IN", "INDEX", "INR"), {}, ["^NSEI"]),
    ],
)
def test_benchmarks(inst, info, expected):
    m = md(infos={inst.symbol: info})
    out = m.benchmarks(inst)
    assert [b["symbol"] for b in out] == expected
    assert all(b["name"] for b in out)


# --- closes ---------------------------------------------------------------------------------


def test_closes_fetches_buffered_history_once_and_cleans():
    prices = {"INFY.NS": frame([100, np.nan, 102])}
    m = md(fetcher=FakeFetcher(prices=prices))
    s = m.closes("INFY.NS")
    m.closes("INFY.NS")
    assert list(s) == [100, 102] and s.index.tz is None
    calls = [c for c in m.fetcher.history_calls if c[0] == "INFY.NS"]
    assert len(calls) == 1
    start = calls[0][1]
    assert start == date(2025, 12, 11) - timedelta(days=365 * 5 + 15)


def test_closes_empty_raises():
    with pytest.raises(MarketDataError, match="no price history"):
        md().closes("NOPE")


# --- money ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "amount, cur, expected",
    [
        (4_876_994_609_152, "INR", "₹487,699 Cr"),
        (4.92e12, "USD", "$4.92T"),
        (478.83e9, "USD", "$478.83B"),
        (5.5e6, "USD", "$5.50M"),
        (1234, "USD", "$1,234"),
        (2e9, "EUR", "EUR 2.00B"),
        (None, "USD", None),
        (float("nan"), "INR", None),
    ],
)
def test_money(amount, cur, expected):
    assert money(amount, cur) == expected


# --- news -----------------------------------------------------------------------------------

RSS = b"""<?xml version="1.0"?>
<rss><channel>
<item><title>Infosys wins deal - Mint</title><source url="x">Mint</source>
  <pubDate>Thu, 11 Dec 2025 10:00:00 GMT</pubDate><link>https://n/1</link></item>
<item><title>Infosys shares fall 2% - Reuters</title><source url="x">Reuters</source>
  <pubDate>Thu, 11 Dec 2025 12:00:00 GMT</pubDate><link>https://n/2</link></item>
<item><title>Infosys wins deal!</title><source url="x">ET</source>
  <pubDate>Wed, 10 Dec 2025 09:00:00 GMT</pubDate></item>
<item><title>No date story</title></item>
</channel></rss>"""


def test_parse_news_rss_strips_sources_dedupes_sorts():
    items = parse_news_rss(RSS)
    assert [i["title"] for i in items] == [
        "Infosys shares fall 2%",
        "Infosys wins deal",
        "No date story",
    ]
    assert items[0] == {
        "title": "Infosys shares fall 2%",
        "source": "Reuters",
        "published": "2025-12-11 17:30 IST",
    }
    assert items[-1]["published"] is None


def test_parse_news_rss_malformed():
    with pytest.raises(MarketDataError, match="malformed"):
        parse_news_rss(b"<rss><item>")


def test_news_query_edition_and_limit():
    m = md(infos={"INFY.NS": INFY_INFO, "AAPL": {"longName": "Apple Inc."}}, rss=RSS)
    out = m.news(m.resolve("INFY.NS"), limit=2)
    assert out["query"] == '"Infosys" stock when:7d'
    assert len(out["headlines"]) == 2 and out["source"] == "google-news-rss"
    assert "gl=IN" in m.fetcher.urls[-1] and "hl=en-IN" in m.fetcher.urls[-1]
    m.news(m.resolve("AAPL"))
    assert "gl=US" in m.fetcher.urls[-1]
    assert m.news(m.resolve("^NSEI"))["query"] == '"Nifty 50" when:7d'


def test_news_network_failure():
    m = md(rss=TimeoutError())
    with pytest.raises(MarketDataError, match="news feed unavailable: TimeoutError"):
        m.news(m.resolve("TCS.NS"))


# --- search ---------------------------------------------------------------------------------

HDFC_HITS = [
    {"symbol": "HDB", "longname": "HDFC Bank Limited", "exchange": "NYQ", "quoteType": "EQUITY"},
    {
        "symbol": "HDFCBANK.NS",
        "longname": "HDFC Bank Limited",
        "exchange": "NSI",
        "quoteType": "EQUITY",
    },
    {
        "symbol": "HDFCBANK.BO",
        "shortname": "HDFC BANK LTD.",
        "exchange": "BSE",
        "quoteType": "EQUITY",
    },
    {"symbol": "0A7I.L", "longname": "HDFC Bank ADR", "exchange": "LSE", "quoteType": "EQUITY"},
    {"symbol": "H1DB34.SA", "longname": "HDFC Bank", "exchange": "SAO", "quoteType": "EQUITY"},
    {
        "symbol": "0P0001UMYJ.BO",
        "longname": "Some fund",
        "exchange": "BSE",
        "quoteType": "MUTUALFUND",
    },
    {"symbol": "HDFC-USD", "longname": "coin", "exchange": "CCC", "quoteType": "CRYPTOCURRENCY"},
    {"symbol": "^CNXIT", "longname": "NIFTY IT", "exchange": "NSI", "quoteType": "INDEX"},
    {"symbol": "^XYZ", "longname": "Unsupported index", "exchange": "NSI", "quoteType": "INDEX"},
    {"symbol": "HDB", "longname": "dup", "exchange": "NYQ", "quoteType": "EQUITY"},
]


def test_search_keeps_supported_listings_in_yahoo_order():
    m = md(searches={"hdfc bank": HDFC_HITS})
    out = m.search("  HDFC Bank ")
    assert out["query"] == "HDFC Bank" and "note" not in out
    assert [(x["symbol"], x["exchange"], x["type"]) for x in out["matches"]] == [
        ("HDB", "US", "equity"),
        ("HDFCBANK.NS", "NSE", "equity"),
        ("HDFCBANK.BO", "BSE", "equity"),
        ("^CNXIT", "INDEX", "index"),
    ]
    assert out["matches"][2]["name"] == "HDFC BANK LTD."  # falls back to shortname
    assert len(m.search("hdfc bank", limit=2)["matches"]) == 2


def test_search_no_supported_match_and_empty_query():
    m = md(searches={"xyzqq": [HDFC_HITS[3], HDFC_HITS[6]]})
    out = m.search("xyzqq")
    assert out["matches"] == [] and "ask the user for the symbol" in out["note"]
    with pytest.raises(MarketDataError, match="empty search"):
        m.search("  ")


# --- USD -> INR -----------------------------------------------------------------------------


def with_fx(rate_closes=(89.0, 90.0), **kw):
    prices = {**EXISTING, "INR=X": frame(list(rate_closes), tz="Europe/London")}
    return md(fetcher=FakeFetcher(prices=prices, **kw))


def test_quote_adds_inr_equivalent_for_us_stocks_only():
    m = with_fx()
    q = m.quote(m.resolve("AAPL"))  # closes 100, 101, 102
    assert q["inr_equivalent"] == {
        "price": 9180.0,
        "prev_close": 9090.0,
        "change": 90.0,
        "usd_inr": 90.0,
        "rate_as_of": "close of 2025-12-08",
    }
    assert "inr_equivalent" not in m.quote(m.resolve("TCS.NS"))


def test_indices_are_not_converted():
    prices = {"INR=X": frame([90.0, 90.0]), "^GSPC": frame([5000.0, 5050.0])}
    m = md(fetcher=FakeFetcher(prices=prices))
    assert "inr_equivalent" not in m.quote(m.resolve("^GSPC"))


def test_rate_fetched_once_per_session():
    m = with_fx()
    m.quote(m.resolve("AAPL"))
    m.quote(m.resolve("INFY", market="US"))
    assert [c[0] for c in m.fetcher.history_calls].count("INR=X") == 1


def test_inr_unavailable_is_reported_not_raised():
    m = md()  # no INR=X data
    q = m.quote(m.resolve("AAPL"))
    assert q["inr_equivalent"] == {"unavailable": "USD/INR rate unavailable"}
    assert q["price"] == 102


def test_fundamentals_inr_for_usd_fields():
    info = {
        "quoteType": "EQUITY",
        "currency": "USD",
        "marketCap": 1.63e12,
        "totalRevenue": 35.28e9,
        "fiftyTwoWeekHigh": 128.27,
        "fiftyTwoWeekLow": float("nan"),
    }
    m = with_fx(infos={"AAPL": info, "INFY.NS": INFY_INFO})
    inr = m.fundamentals(m.resolve("AAPL"))["inr_equivalent"]
    assert inr["market_cap"] == "₹14,670,000 Cr"  # 1.63e12 * 90 / 1e7
    assert inr["revenue_ttm"] == "₹317,520 Cr"
    assert inr["week52_high"] == 11544.3
    assert "week52_low" not in inr and inr["usd_inr"] == 90.0
    # INR-traded stock reporting in USD: only revenue is converted
    infy = m.fundamentals(m.resolve("INFY.NS"))["inr_equivalent"]
    assert set(infy) == {"revenue_ttm", "usd_inr", "rate_as_of"}
    tcs = with_fx(infos={"TCS.NS": {"quoteType": "EQUITY", "currency": "INR"}})
    assert "inr_equivalent" not in tcs.fundamentals(tcs.resolve("TCS.NS"))
