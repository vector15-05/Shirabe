"""Shared offline fakes for tests."""

from datetime import datetime

import pandas as pd

from agent.market import IST

# Thursday 11 Dec 2025, 21:00 IST = 10:30 ET: NSE closed, US open
THU_9PM_IST = datetime(2025, 12, 11, 21, 0, tzinfo=IST)


def frame(closes, start="2025-12-05", tz="Asia/Kolkata", volume=None) -> pd.DataFrame:
    idx = pd.date_range(start, periods=len(closes), freq="B", tz=tz)
    vol = volume if volume is not None else [1000] * len(closes)
    return pd.DataFrame({"Close": closes, "Volume": vol}, index=idx)


class FakeFetcher:
    def __init__(self, prices=None, infos=None, rss=b"<rss/>", searches=None):
        self.prices = prices or {}
        self.searches = searches or {}
        self.infos = infos or {}
        self.rss = rss
        self.history_calls: list[tuple] = []
        self.urls: list[str] = []

    def history(self, symbol, *, start=None, period=None, auto_adjust=True):
        self.history_calls.append((symbol, start, period))
        return self.prices.get(symbol, pd.DataFrame())

    def info(self, symbol):
        return self.infos.get(symbol, {})

    def http_get(self, url, timeout):
        self.urls.append(url)
        if isinstance(self.rss, Exception):
            raise self.rss
        return self.rss

    def search(self, query, max_results):
        return self.searches.get(query.lower(), [])[:max_results]


class Clock:
    """Mutable clock shared by MarketData and Memory in tests."""

    def __init__(self, start: datetime = THU_9PM_IST):
        self.t = start

    def __call__(self) -> datetime:
        return self.t

    def advance(self, **kw) -> None:
        from datetime import timedelta

        self.t += timedelta(**kw)
