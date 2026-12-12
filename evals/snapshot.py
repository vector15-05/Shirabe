"""Frozen market data for evals.

RecordingFetcher wraps the live fetcher and keeps every response; SnapshotFetcher
replays them. Together with a clock frozen at the recording time, an eval run
sees exactly the same prices, fundamentals and headlines every time.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from agent.market import decode_frame, encode_frame

# Only the info fields agent.market reads (yfinance info has ~150 keys)
INFO_KEYS = (
    "quoteType", "longName", "shortName", "currency", "financialCurrency", "sector",
    "industry", "marketCap", "trailingPE", "forwardPE", "priceToBook", "trailingEps",
    "totalRevenue", "profitMargins", "returnOnEquity", "debtToEquity", "dividendYield",
    "fiftyTwoWeekHigh", "fiftyTwoWeekLow", "beta",
)  # fmt: skip
SEARCH_KEYS = ("symbol", "shortname", "longname", "exchange", "quoteType")
RSS_ITEMS_KEPT = 15
_NOISE = re.compile(r"\b(stock|stocks|share|shares|inc|ltd|limited|pbc|corp|price)\b\.?", re.I)


def _key(*parts: Any) -> str:
    return json.dumps([str(p) if isinstance(p, datetime) else p for p in parts], default=str)


def _search_key(query: str) -> str:
    return " ".join(_NOISE.sub(" ", query.lower()).split())


def slim_rss(xml_bytes: bytes, keep: int = RSS_ITEMS_KEPT) -> str:
    """Keep only what parse_news_rss reads, for the first `keep` items."""
    root = ET.fromstring(xml_bytes)
    out = ET.Element("rss")
    channel = ET.SubElement(out, "channel")
    for item in list(root.iter("item"))[:keep]:
        new = ET.SubElement(channel, "item")
        for tag in ("title", "source", "pubDate"):
            el = item.find(tag)
            if el is not None:
                ET.SubElement(new, tag).text = el.text
    return ET.tostring(out, encoding="unicode")


def compact_frame(enc: dict, keep_volume: bool) -> dict:
    """Shrink an encoded daily frame: 4-decimal closes, date-only timestamps, and no
    volume for long histories (only the recent-rows check reads volume)."""
    return {
        "tz": enc["tz"],
        "index": [t.removesuffix("T00:00:00") for t in enc["index"]],
        "close": [None if v is None else round(v, 4) for v in enc["close"]],
        "volume": enc["volume"] if keep_volume else [],
    }


class RecordingFetcher:
    """Passes calls to a live fetcher and records the (trimmed) responses."""

    def __init__(self, live) -> None:
        self.live = live
        self.data: dict[str, Any] = {}

    def history(self, symbol, *, start=None, period=None, auto_adjust=True):
        df = self.live.history(symbol, start=start, period=period, auto_adjust=auto_adjust)
        df = df if df is not None else pd.DataFrame()
        self.data[_key("history", symbol, start, period, auto_adjust)] = compact_frame(
            encode_frame(df), keep_volume=start is None
        )
        return df

    def info(self, symbol):
        info = self.live.info(symbol) or {}
        self.data[_key("info", symbol)] = {k: info[k] for k in INFO_KEYS if k in info}
        return info

    def search(self, query, max_results):
        hits = self.live.search(query, max_results)
        self.data[_key("search", _search_key(query))] = [
            {k: h.get(k) for k in SEARCH_KEYS} for h in hits
        ]
        return hits

    def http_get(self, url, timeout):
        body = self.live.http_get(url, timeout)
        self.data[_key("http", url)] = slim_rss(body)
        return body

    def save(self, path: Path, now: datetime) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"recorded_at": now.isoformat(), "responses": self.data}
        path.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True), encoding="utf-8")


class SnapshotFetcher:
    """Replays a recording. Anything not recorded looks like 'no data', and is
    listed in .misses so eval results can flag gaps in the snapshot."""

    def __init__(self, path: Path) -> None:
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.recorded_at = datetime.fromisoformat(payload["recorded_at"])
        self.data: dict[str, Any] = payload["responses"]
        self.misses: list[str] = []

    def _get(self, key: str, default: Any) -> Any:
        if key in self.data:
            return self.data[key]
        self.misses.append(key)
        return default

    def history(self, symbol, *, start=None, period=None, auto_adjust=True):
        d = self._get(_key("history", symbol, start, period, auto_adjust), None)
        if not d:
            return pd.DataFrame()
        if not d["volume"]:
            d = {**d, "volume": [0.0] * len(d["close"])}
        return decode_frame(d)

    def info(self, symbol):
        return dict(self._get(_key("info", symbol), {}))

    def search(self, query, max_results):
        return list(self._get(_key("search", _search_key(query)), []))[:max_results]

    def http_get(self, url, timeout):
        body = self._get(_key("http", url), None)
        if body is None:
            raise ConnectionError("not in snapshot")
        return body.encode("utf-8")
