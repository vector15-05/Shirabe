from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from agent.market import (
    IST,
    MarketData,
    decode_frame,
    decode_series,
    encode_frame,
    encode_series,
    market_of,
)
from agent.memory import Memory
from tests.fakes import Clock, FakeFetcher, frame

PRICES = {
    "AAPL": frame([100, 101, 102], start="2025-12-09", tz="America/New_York"),
    "TCS.NS": frame([10, 11, 12], start="2025-12-09"),
    "INR=X": frame([89.0, 90.0], start="2025-12-10", tz="Europe/London"),
}


@pytest.fixture
def clock():
    return Clock()  # Thu 11 Dec 2025 21:00 IST: NSE closed, US open


@pytest.fixture
def mem(clock):
    m = Memory(":memory:", now=clock)
    yield m
    m.close()


def market(clock, mem=None, **kw):
    fetcher = FakeFetcher(prices=dict(PRICES), **kw)
    return MarketData(fetcher, now=clock, cache=mem)


def calls(m, symbol=None):
    return [c for c in m.fetcher.history_calls if symbol is None or c[0] == symbol]


# --- expiry rules ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "now, expected",
    [
        (datetime(2025, 12, 11, 8, 0, tzinfo=IST), datetime(2025, 12, 11, 9, 15, tzinfo=IST)),
        (datetime(2025, 12, 11, 10, 0, tzinfo=IST), datetime(2025, 12, 12, 9, 15, tzinfo=IST)),
        (datetime(2025, 12, 12, 16, 0, tzinfo=IST), datetime(2025, 12, 15, 9, 15, tzinfo=IST)),
        (datetime(2025, 12, 13, 11, 0, tzinfo=IST), datetime(2025, 12, 15, 9, 15, tzinfo=IST)),
    ],
)
def test_next_open_skips_weekends(now, expected):
    assert MarketData(FakeFetcher(), now=lambda: now).next_open("IN") == expected


def test_price_expiry_by_market_state(clock):
    m = market(clock)
    now = clock()
    assert m.price_data_expiry("AAPL") == now + pd.Timedelta(minutes=15)  # US open
    # NSE closed at 21:00: next open is Fri 09:15, but capped at 2 hours
    assert m.price_data_expiry("TCS.NS") == now + pd.Timedelta(hours=2)
    late = Clock(datetime(2025, 12, 12, 8, 30, tzinfo=IST))  # Fri, 45 min before open
    assert market(late).price_data_expiry("TCS.NS") == datetime(2025, 12, 12, 9, 15, tzinfo=IST)
    assert m.price_data_expiry("INR=X") == now + pd.Timedelta(minutes=15)  # FX: always 15 min


@pytest.mark.parametrize(
    "symbol, mkt",
    [
        ("TCS.NS", "IN"),
        ("TCS.BO", "IN"),
        ("^NSEI", "IN"),
        ("^GSPC", "US"),
        ("AAPL", "US"),
        ("INR=X", None),
        ("^UNKNOWN", None),
    ],
)
def test_market_of(symbol, mkt):
    assert market_of(symbol) == mkt


# --- memo + persistent cache -------------------------------------------------------------


def test_quote_refetched_after_expiry(clock):
    m = market(clock)
    m.quote(m.resolve("AAPL"))
    m.quote(m.resolve("AAPL"))
    assert len(calls(m, "AAPL")) == 1
    clock.advance(minutes=16)
    m.quote(m.resolve("AAPL"))
    assert len(calls(m, "AAPL")) == 2


def test_persistent_cache_survives_restart(clock, mem):
    first = market(clock, mem, infos={"AAPL": {"longName": "Apple Inc."}})
    q1 = first.quote(first.resolve("AAPL"))
    closes1 = first.closes("AAPL")
    # a fresh MarketData whose fetcher has no data at all: everything must come from SQLite
    second = MarketData(FakeFetcher(), now=clock, cache=mem)
    q2 = second.quote(second.resolve("AAPL"))
    assert q2 == q1 and q2["name"] == "Apple Inc."
    pd.testing.assert_series_equal(second.closes("AAPL"), closes1, check_freq=False)
    assert second.fetcher.history_calls == []


def test_unknown_ticker_cached_shorter_than_known(clock, mem):
    m = market(clock, mem)
    with pytest.raises(Exception, match="unknown ticker"):
        m.resolve("XYZQ")
    m.resolve("AAPL", market="US")
    clock.advance(days=2)
    before = len(calls(m))
    m.resolve("AAPL", market="US")  # "exists" still cached (7 days): no fetch
    assert len(calls(m)) == before
    with pytest.raises(Exception, match="unknown ticker"):
        m.resolve("XYZQ")  # "missing" expired after 1 day: checked again
    assert {c[0] for c in calls(m)[before:]} == {"XYZQ", "XYZQ.NS"}


def test_errors_are_not_cached(clock, mem):
    m = market(clock, mem)
    with pytest.raises(Exception, match="no price history"):
        m.closes("NOPE")
    with pytest.raises(Exception, match="no price history"):
        m.closes("NOPE")
    assert len(calls(m, "NOPE")) == 2


def test_info_news_search_lifetimes(clock, mem):
    rss = b"<rss><channel><item><title>Hi - X</title><source>X</source></item></channel></rss>"
    hits = [{"symbol": "AAPL", "longname": "Apple", "exchange": "NMS", "quoteType": "EQUITY"}]
    m = market(clock, mem, rss=rss, infos={"AAPL": {"longName": "Apple"}}, searches={"apple": hits})
    inst = m.resolve("AAPL")
    for _ in range(2):
        m.news(inst)
        m.search("Apple")
    assert len(m.fetcher.urls) == 1
    clock.advance(minutes=61)
    m.news(inst)
    m.search("apple")  # same key regardless of case
    assert len(m.fetcher.urls) == 2  # news refetched after 1h; search still cached


def test_usd_inr_cached_15_minutes(clock):
    m = market(clock)
    m.quote(m.resolve("AAPL"))
    m.quote(m.resolve("AAPL"))
    assert len(calls(m, "INR=X")) == 1
    clock.advance(minutes=16)
    m.usd_inr()
    assert len(calls(m, "INR=X")) == 2


# --- encoding ------------------------------------------------------------------------------


def test_frame_roundtrip_keeps_local_dates_and_nan():
    df = frame([100.0, np.nan], start="2025-12-10")  # IST midnight timestamps
    back = decode_frame(encode_frame(df))
    assert list(back.index) == list(df.index)
    assert str(back.index.tz) == "Asia/Kolkata"
    assert back["Close"].iloc[0] == 100.0 and np.isnan(back["Close"].iloc[1])
    assert decode_frame(encode_frame(pd.DataFrame())).empty


def test_series_roundtrip():
    s = pd.Series([1.5, 2.5], index=pd.DatetimeIndex(["2025-12-10", "2025-12-11"]))
    pd.testing.assert_series_equal(decode_series(encode_series(s)), s, check_freq=False)
