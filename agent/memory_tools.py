"""Tools that read and write long-term memory (watchlist, preferences, notes).

Writes happen only through these tools, and the rules tell the model to use the
write tools only when the user asks. Every call shows up as a line in the CLI.
"""

from __future__ import annotations

import contextlib
from typing import Literal

from pydantic import BaseModel, Field

from agent.market import MarketData, MarketDataError, _normalize
from agent.memory import PREFERENCES, Memory
from agent.tools import MARKET_DESC, TICKER_DESC, Market, Registry, Tool

WATCHLIST_THESIS_CHARS = 300  # per entry in get_watchlist's list view
NOTE_TEXT_CHARS = 600  # per note in get_notes
MAX_PRICED_ENTRIES = 15  # quotes fetched by get_watchlist(with_prices=True)


class AddWatchArgs(BaseModel):
    ticker: str = Field(min_length=1, max_length=25, description=TICKER_DESC)
    thesis: str | None = Field(
        default=None,
        max_length=1000,
        description="Why the user watches it, in their words; omit to keep the current one",
    )
    market: Market | None = Field(default=None, description=MARKET_DESC)


class RemoveWatchArgs(BaseModel):
    ticker: str = Field(min_length=1, max_length=25, description=TICKER_DESC)
    market: Market | None = Field(default=None, description=MARKET_DESC)


class GetWatchArgs(BaseModel):
    ticker: str | None = Field(
        default=None,
        max_length=25,
        description="One symbol: full thesis + history",
    )
    with_prices: bool = Field(default=False, description="Add latest price and day change")


class PrefArgs(BaseModel):
    key: Literal["risk_tolerance", "horizon", "sectors", "default_market"]
    value: str = Field(
        min_length=1,
        max_length=200,
        description="risk_tolerance/horizon: low|medium|high, short|medium|long; "
        "sectors: comma list; default_market: IN|US",
    )


class SaveNoteArgs(BaseModel):
    text: str = Field(min_length=1, max_length=2000, description="The note, in the user's words")
    ticker: str | None = Field(default=None, max_length=25, description="Stock it's about")
    market: Market | None = Field(default=None, description=MARKET_DESC)


class GetNotesArgs(BaseModel):
    ticker: str | None = Field(default=None, max_length=25, description="Only notes on this")
    query: str | None = Field(default=None, max_length=100, description="Words to match")
    limit: int = Field(default=5, ge=1, le=10)


def _date(ts: str | None) -> str | None:
    return ts[:10] if ts else None


def _clip(text: str | None, limit: int) -> str | None:
    if text is None or len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def register_memory_tools(reg: Registry, md: MarketData, memory: Memory) -> None:
    def watch_symbol(raw: str, market: str | None) -> str:
        """The watchlist symbol a user means: the resolved listing if that's on the list,
        else the raw (normalized) symbol, so delisted entries can still be removed."""
        candidates = []
        with contextlib.suppress(MarketDataError):
            candidates.append(md.resolve(raw, market).symbol)
        candidates.append(_normalize(raw)[0])
        if market != "US":
            candidates.append(_normalize(raw)[0] + ".NS")
        for c in candidates:
            if memory.get_watch(c):
                return c
        raise MarketDataError(f"{raw.strip().upper()} is not on the watchlist")

    def add_to_watchlist(a: AddWatchArgs) -> dict:
        inst = md.resolve(a.ticker, a.market)
        out = memory.upsert_watch(
            inst.symbol, inst.market, inst.exchange, inst.currency, md.name(inst), a.thesis
        )
        if inst.also_listed_as:
            out["also_listed_as"] = inst.also_listed_as
        return out

    def remove_from_watchlist(a: RemoveWatchArgs) -> dict:
        symbol = watch_symbol(a.ticker, a.market)
        memory.remove_watch(symbol)
        return {"removed": symbol, "note": "its notes and thesis history are kept"}

    def get_watchlist(a: GetWatchArgs) -> dict:
        if a.ticker:
            symbol = watch_symbol(a.ticker, None)
            entry = memory.get_watch(symbol)
            history = memory.notes(symbol=symbol, kind="thesis", limit=5)
            return {
                "symbol": symbol,
                "name": entry["name"],
                "thesis": entry["thesis"],
                "thesis_since": _date(entry["updated_at"]),
                "added": _date(entry["added_at"]),
                "previous_theses": [
                    {"text": _clip(h["text"], NOTE_TEXT_CHARS), "until": _date(h["created_at"])}
                    for h in history
                ],
            }
        rows = []
        for i, e in enumerate(memory.watchlist()):
            row = {
                "symbol": e["symbol"],
                "name": e["name"],
                "thesis": _clip(e["thesis"], WATCHLIST_THESIS_CHARS),
                "added": _date(e["added_at"]),
            }
            if a.with_prices and i < MAX_PRICED_ENTRIES:
                try:
                    q = md.quote(md.resolve(e["symbol"]))
                    row |= {
                        "price": q["price"],
                        "currency": q["currency"],
                        "change_pct": q["change_pct"],
                        "as_of": q["as_of"],
                    }
                    if "price" in q.get("inr_equivalent", {}):
                        row["price_inr"] = q["inr_equivalent"]["price"]
                except MarketDataError as err:
                    row["price_error"] = str(err)
            rows.append(row)
        out: dict = {"count": len(rows), "entries": rows}
        if a.with_prices and len(rows) > MAX_PRICED_ENTRIES:
            out["note"] = f"prices shown for the first {MAX_PRICED_ENTRIES} entries only"
        if not rows:
            out["note"] = "the watchlist is empty"
        return out

    def remember_preference(a: PrefArgs) -> dict:
        value = memory.set_pref(a.key, a.value)
        if a.key == "default_market":
            md.default_market = value  # takes effect immediately
        return {"saved": a.key, "value": value}

    def save_note(a: SaveNoteArgs) -> dict:
        symbol = md.resolve(a.ticker, a.market).symbol if a.ticker else None
        return {"saved": True, **memory.add_note(a.text, symbol=symbol)}

    def get_notes(a: GetNotesArgs) -> dict:
        symbol = None
        if a.ticker:
            try:
                symbol = md.resolve(a.ticker).symbol
            except MarketDataError:
                symbol = _normalize(a.ticker)[0]
        notes = memory.notes(symbol=symbol, query=a.query, limit=a.limit)
        out: dict = {
            "notes": [
                {
                    "id": n["id"],
                    "symbol": n["symbol"],
                    "kind": n["kind"],
                    "date": _date(n["created_at"]),
                    "text": _clip(n["text"], NOTE_TEXT_CHARS),
                }
                for n in notes
            ]
        }
        if not notes:
            out["note"] = "no matching notes"
        return out

    reg.register(
        Tool(
            "add_to_watchlist",
            "Add a stock to the user's watchlist, or set/replace its thesis. Only when the "
            "user asks.",
            AddWatchArgs,
            add_to_watchlist,
        )
    )
    reg.register(
        Tool(
            "remove_from_watchlist",
            "Remove a stock from the watchlist (notes are kept). Only when the user asks.",
            RemoveWatchArgs,
            remove_from_watchlist,
        )
    )
    reg.register(
        Tool(
            "get_watchlist",
            "The user's watchlist with theses (optionally with prices), or one entry's full "
            "thesis and thesis history.",
            GetWatchArgs,
            get_watchlist,
        )
    )
    reg.register(
        Tool(
            "remember_preference",
            "Save a user preference: " + ", ".join(PREFERENCES) + ". Only when the user asks.",
            PrefArgs,
            remember_preference,
        )
    )
    reg.register(
        Tool(
            "save_note",
            "Save a research note, optionally about one stock. Only when the user asks.",
            SaveNoteArgs,
            save_note,
        )
    )
    reg.register(
        Tool(
            "get_notes",
            "Read the user's saved notes and old theses, newest first, by stock and/or words.",
            GetNotesArgs,
            get_notes,
        )
    )
