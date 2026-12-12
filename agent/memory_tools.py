"""Tools that read and write long-term memory (watchlist, preferences, notes).

Writes happen only through these tools, and the rules tell the model to use the
write tools only when the user asks. Every call shows up as a line in the CLI.
"""

from __future__ import annotations

import contextlib
import re
from typing import Literal

from pydantic import BaseModel, Field

from agent.llm import LLMError
from agent.market import MarketData, MarketDataError, _normalize
from agent.memory import PREFERENCES, Memory
from agent.rag import NotesIndex
from agent.tools import MARKET_DESC, TICKER_DESC, Market, Registry, Tool

WATCHLIST_THESIS_CHARS = 300  # per entry in get_watchlist's list view
NOTE_TEXT_CHARS = 600  # per note in search_notes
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


class SearchNotesArgs(BaseModel):
    query: str | None = Field(
        default=None, max_length=200, description="What to look for; omit to list recent"
    )
    ticker: str | None = Field(default=None, max_length=25, description="Only this stock")
    limit: int = Field(default=3, ge=1, le=10)


def _note_row(n: dict) -> dict:
    return {
        "date": _date(n["created_at"]),
        "symbol": n["symbol"],
        "kind": KIND_LABELS.get(n["kind"], n["kind"]),
        "text": _clip(n["text"], NOTE_TEXT_CHARS),
    }


def _date(ts: str | None) -> str | None:
    return ts[:10] if ts else None


def _clip(text: str | None, limit: int) -> str | None:
    if text is None or len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


_STOPWORDS = {
    "a", "about", "am", "an", "and", "any", "are", "did", "do", "for", "have", "how", "i",
    "in", "is", "it", "me", "my", "notes", "of", "on", "said", "say", "the", "to", "was",
    "what", "when", "which", "why", "with", "wrote",
}  # fmt: skip

KIND_LABELS = {"note": "note", "thesis": "old_thesis", "current_thesis": "current_thesis"}


def keyword_matches(memory: Memory, query: str, symbol: str | None, limit: int) -> list[dict]:
    """Fallback search: notes sharing the most (non-trivial) words with the query."""
    words = {w for w in re.findall(r"[a-z0-9%]+", query.lower()) if w not in _STOPWORDS}
    scored = []
    for n in memory.notes(symbol=symbol, limit=500):
        text = n["text"].lower()
        hits = sum(1 for w in words if w in text)
        if hits:
            scored.append((hits, n))
    # notes() is newest first; a stable sort on match count keeps that order for ties
    scored.sort(key=lambda x: -x[0])
    return [n for _, n in scored[:limit]]


def register_memory_tools(
    reg: Registry, md: MarketData, memory: Memory, index: NotesIndex | None = None
) -> None:
    def index_new() -> str:
        """Embed what was just saved, so it's searchable right away."""
        if index is None:
            return "keyword search only"
        try:
            index.index_pending()
            return "indexed"
        except LLMError:
            return "pending (will be indexed on the next search)"

    def symbol_for(raw: str | None) -> str | None:
        if not raw:
            return None
        try:
            return md.resolve(raw).symbol
        except MarketDataError:
            return _normalize(raw)[0]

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
        if out["action"] != "unchanged" and out.get("thesis"):
            out["search_index"] = index_new()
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
        out = {"saved": True, **memory.add_note(a.text, symbol=symbol)}
        out["search_index"] = index_new()
        return out

    def search_notes(a: SearchNotesArgs) -> dict:
        symbol = symbol_for(a.ticker)
        query = (a.query or "").strip()
        out: dict = {}
        if not query:
            out["mode"] = "recent"
            rows = [_note_row(n) for n in memory.notes(symbol=symbol, limit=a.limit)]
        elif index is not None:
            try:
                hits = index.search(query, k=a.limit, symbol=symbol)
                out["mode"] = "semantic"
                rows = [
                    {
                        "date": h.date,
                        "symbol": h.symbol,
                        "kind": KIND_LABELS.get(h.kind, h.kind),
                        "text": _clip(h.text, NOTE_TEXT_CHARS),
                        "score": h.score,
                    }
                    for h in hits
                ]
            except LLMError as e:
                out["mode"] = "keyword"
                out["note"] = f"semantic search unavailable ({str(e)[:80]}); keyword matches"
                rows = [_note_row(n) for n in keyword_matches(memory, query, symbol, a.limit)]
        else:
            out["mode"] = "keyword"
            rows = [_note_row(n) for n in keyword_matches(memory, query, symbol, a.limit)]
        out["results"] = rows
        if not rows:
            out["note"] = (
                out.get("note", "") + ("; " if out.get("note") else "") + ("no matching notes")
            )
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
            "search_notes",
            "Search the user's own notes and theses (current and past) by meaning; or, "
            "without a query, list recent notes. Use for anything about their views.",
            SearchNotesArgs,
            search_notes,
        )
    )
