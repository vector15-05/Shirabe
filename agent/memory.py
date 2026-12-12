"""Long-term memory in SQLite: watchlist + theses, preferences, notes, data cache.

One file (data/agent.db), stdlib sqlite3, plain SQL. Schema changes are numbered
migrations tracked with PRAGMA user_version, so later phases can add columns
without losing data. Times are stored as UTC ISO strings.

Kinds of memory (see PRD 6.6):
- profile (preferences) and watchlist: small, always summarized into the prompt
- notes (incl. old theses): unbounded, fetched on demand by tools
- cache: market data with expiry, not shown to the model
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

MAX_THESIS_CHARS = 1000
MAX_NOTE_CHARS = 2000

MIGRATIONS: list[str] = [
    # 1: initial schema
    """
    CREATE TABLE watchlist (
        symbol      TEXT PRIMARY KEY,
        market      TEXT NOT NULL,
        exchange    TEXT NOT NULL,
        currency    TEXT NOT NULL,
        name        TEXT,
        thesis      TEXT,
        added_at    TEXT NOT NULL,
        updated_at  TEXT NOT NULL
    );
    CREATE TABLE preferences (
        key         TEXT PRIMARY KEY,
        value       TEXT NOT NULL,
        updated_at  TEXT NOT NULL
    );
    CREATE TABLE notes (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        symbol      TEXT,
        kind        TEXT NOT NULL CHECK (kind IN ('note', 'thesis')),
        text        TEXT NOT NULL,
        created_at  TEXT NOT NULL,
        embedding   BLOB
    );
    CREATE INDEX notes_symbol ON notes(symbol);
    CREATE TABLE cache (
        key         TEXT PRIMARY KEY,
        value       TEXT NOT NULL,
        fetched_at  TEXT NOT NULL,
        expires_at  TEXT NOT NULL
    );
    """,
    # 2: embeddings for RAG, tagged with the model that made them ("model@dim")
    """
    ALTER TABLE notes ADD COLUMN embed_tag TEXT;
    ALTER TABLE watchlist ADD COLUMN thesis_embedding BLOB;
    ALTER TABLE watchlist ADD COLUMN thesis_embed_tag TEXT;
    """,
    # 3: daily API usage per model (day = Pacific date, when Gemini quotas reset)
    """
    CREATE TABLE usage_daily (
        day             TEXT NOT NULL,
        model           TEXT NOT NULL,
        kind            TEXT NOT NULL CHECK (kind IN ('generate', 'embed')),
        requests        INTEGER NOT NULL DEFAULT 0,
        input_tokens    INTEGER NOT NULL DEFAULT 0,
        output_tokens   INTEGER NOT NULL DEFAULT 0,
        thinking_tokens INTEGER NOT NULL DEFAULT 0,
        items           INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (day, model, kind)
    );
    """,
]


class MemoryInputError(ValueError):
    """Bad input for a memory write (unknown preference, text too long, ...)."""


# --- preferences ---------------------------------------------------------------------

HORIZONS = {"short": "short (<1y)", "medium": "medium (1-3y)", "long": "long (3y+)"}


def _choice(options: set[str] | dict) -> Callable[[str], str]:
    def check(v: str) -> str:
        v = v.strip().lower()
        if v not in options:
            raise MemoryInputError(f"must be one of {sorted(options)}")
        return v

    return check


def _market(v: str) -> str:
    v = v.strip().upper()
    if v not in ("IN", "US"):
        raise MemoryInputError("must be IN or US")
    return v


def _sectors(v: str) -> str:
    items = [s.strip() for s in re.split(r"[,;/]", v) if s.strip()]
    if not items:
        raise MemoryInputError("give at least one sector")
    if len(items) > 6 or any(len(s) > 40 for s in items):
        raise MemoryInputError("at most 6 sectors, each under 40 characters")
    return ", ".join(dict.fromkeys(items))  # dedupe, keep order


PREFERENCES: dict[str, Callable[[str], str]] = {
    "risk_tolerance": _choice({"low", "medium", "high"}),
    "horizon": _choice(HORIZONS),
    "sectors": _sectors,
    "default_market": _market,
}


# --- store --------------------------------------------------------------------------------


class _Result:
    """A fully-read query result, so no cursor outlives the lock."""

    def __init__(self, cursor: sqlite3.Cursor) -> None:
        self.rows = cursor.fetchall() if cursor.description else []
        self.lastrowid = cursor.lastrowid
        self.rowcount = cursor.rowcount

    def fetchone(self):
        return self.rows[0] if self.rows else None

    def fetchall(self):
        return self.rows

    def __iter__(self):
        return iter(self.rows)


class LockedConnection:
    """One SQLite connection shared safely across threads (the TUI runs the agent and
    price refreshes in worker threads). Every statement and every `with conn:`
    transaction holds a re-entrant lock."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._lock = threading.RLock()

    def execute(self, sql: str, params=()) -> _Result:
        with self._lock:
            return _Result(self._conn.execute(sql, params))

    def executescript(self, sql: str) -> None:
        with self._lock:
            self._conn.executescript(sql)

    def __enter__(self) -> LockedConnection:
        self._lock.acquire()
        self._conn.__enter__()
        return self

    def __exit__(self, *exc) -> None:
        try:
            self._conn.__exit__(*exc)
        finally:
            self._lock.release()

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def _utc(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat(timespec="seconds")


class Memory:
    def __init__(self, db_path: Path | str, now: Callable[[], datetime] | None = None) -> None:
        if str(db_path) != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        raw = sqlite3.connect(db_path, check_same_thread=False)
        raw.row_factory = sqlite3.Row
        self.conn = LockedConnection(raw)
        self.now = now or (lambda: datetime.now(UTC))
        self._migrate()

    def _migrate(self) -> None:
        version = self.conn.execute("PRAGMA user_version").fetchone()[0]
        for i, sql in enumerate(MIGRATIONS[version:], start=version + 1):
            with self.conn:
                self.conn.executescript(sql)
                self.conn.execute(f"PRAGMA user_version = {i}")

    @property
    def schema_version(self) -> int:
        return self.conn.execute("PRAGMA user_version").fetchone()[0]

    def close(self) -> None:
        self.conn.close()

    def _ts(self) -> str:
        return _utc(self.now())

    # --- watchlist -----------------------------------------------------------------------

    def upsert_watch(
        self,
        symbol: str,
        market: str,
        exchange: str,
        currency: str,
        name: str | None,
        thesis: str | None = None,
    ) -> dict:
        """Add a ticker, or update its thesis. An old thesis that changes is kept as a
        'thesis' note. thesis=None leaves an existing thesis unchanged.

        Returns {"action": "added" | "updated" | "unchanged", "symbol", "thesis"}.
        """
        if thesis is not None:
            thesis = thesis.strip() or None
            if thesis and len(thesis) > MAX_THESIS_CHARS:
                raise MemoryInputError(f"thesis is over {MAX_THESIS_CHARS} characters")
        ts = self._ts()
        old = self.get_watch(symbol)
        with self.conn:
            if old is None:
                self.conn.execute(
                    "INSERT INTO watchlist (symbol, market, exchange, currency, name, thesis, "
                    "added_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (symbol, market, exchange, currency, name, thesis, ts, ts),
                )
                return {"action": "added", "symbol": symbol, "thesis": thesis}
            if thesis is None or thesis == old["thesis"]:
                return {"action": "unchanged", "symbol": symbol, "thesis": old["thesis"]}
            if old["thesis"]:
                self.conn.execute(
                    "INSERT INTO notes (symbol, kind, text, created_at) VALUES (?, 'thesis', ?, ?)",
                    (symbol, old["thesis"], old["updated_at"]),
                )
            self.conn.execute(
                "UPDATE watchlist SET thesis = ?, updated_at = ?, thesis_embedding = NULL, "
                "thesis_embed_tag = NULL WHERE symbol = ?",
                (thesis, ts, symbol),
            )
        return {
            "action": "updated",
            "symbol": symbol,
            "thesis": thesis,
            "previous_thesis_saved": bool(old["thesis"]),
        }

    def remove_watch(self, symbol: str) -> bool:
        """Remove from the watchlist. Its notes and thesis history are kept."""
        old = self.get_watch(symbol)
        if old is None:
            return False
        with self.conn:
            if old["thesis"]:
                self.conn.execute(
                    "INSERT INTO notes (symbol, kind, text, created_at) VALUES (?, 'thesis', ?, ?)",
                    (symbol, old["thesis"], old["updated_at"]),
                )
            self.conn.execute("DELETE FROM watchlist WHERE symbol = ?", (symbol,))
        return True

    def get_watch(self, symbol: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM watchlist WHERE symbol = ?", (symbol,)).fetchone()
        return dict(row) if row else None

    def watchlist(self) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM watchlist ORDER BY added_at, rowid")
        return [dict(r) for r in rows]

    # --- preferences -----------------------------------------------------------------------

    def set_pref(self, key: str, value: str) -> str:
        """Validate, normalize and store a preference. Returns the stored value."""
        check = PREFERENCES.get(key)
        if check is None:
            raise MemoryInputError(f"unknown preference {key!r}; use one of {list(PREFERENCES)}")
        try:
            normalized = check(str(value))
        except MemoryInputError as e:
            raise MemoryInputError(f"{key} {e}") from None
        with self.conn:
            self.conn.execute(
                "INSERT INTO preferences VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value, "
                "updated_at = excluded.updated_at",
                (key, normalized, self._ts()),
            )
        return normalized

    def prefs(self) -> dict[str, str]:
        rows = self.conn.execute("SELECT key, value FROM preferences")
        return {r["key"]: r["value"] for r in rows}

    # --- notes -------------------------------------------------------------------------------

    def add_note(self, text: str, symbol: str | None = None, kind: str = "note") -> dict:
        text = text.strip()
        if not text:
            raise MemoryInputError("note is empty")
        if len(text) > MAX_NOTE_CHARS:
            raise MemoryInputError(f"note is over {MAX_NOTE_CHARS} characters")
        ts = self._ts()
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO notes (symbol, kind, text, created_at) VALUES (?, ?, ?, ?)",
                (symbol, kind, text, ts),
            )
        return {"id": cur.lastrowid, "symbol": symbol, "kind": kind, "created_at": ts}

    def notes(
        self,
        symbol: str | None = None,
        query: str | None = None,
        kind: str | None = None,
        limit: int = 10,
    ) -> list[dict]:
        """Newest first. query matches notes containing every word (case-insensitive)."""
        sql = "SELECT id, symbol, kind, text, created_at FROM notes WHERE 1=1"
        args: list[Any] = []
        if symbol:
            sql += " AND symbol = ?"
            args.append(symbol)
        if kind:
            sql += " AND kind = ?"
            args.append(kind)
        for word in (query or "").split():
            sql += " AND text LIKE ? ESCAPE '\\'"
            escaped = word.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            args.append(f"%{escaped}%")
        sql += " ORDER BY created_at DESC, id DESC LIMIT ?"
        args.append(limit)
        return [dict(r) for r in self.conn.execute(sql, args)]

    # --- embeddings (RAG) -------------------------------------------------------------------
    # Searchable items: every note (incl. old theses) and each current watchlist thesis.
    # source "note" is keyed by note id, source "thesis" by symbol.

    def pending_embeddings(self, tag: str) -> list[dict]:
        """Items with no embedding, or one made by a different model/size."""
        notes = self.conn.execute(
            "SELECT 'note' AS source, CAST(id AS TEXT) AS key, text FROM notes "
            "WHERE embed_tag IS NULL OR embed_tag != ? ORDER BY id",
            (tag,),
        )
        theses = self.conn.execute(
            "SELECT 'thesis' AS source, symbol AS key, thesis AS text FROM watchlist "
            "WHERE thesis IS NOT NULL AND (thesis_embed_tag IS NULL OR thesis_embed_tag != ?) "
            "ORDER BY rowid",
            (tag,),
        )
        return [dict(r) for r in notes] + [dict(r) for r in theses]

    def store_embedding(self, source: str, key: str, vector: bytes, tag: str) -> None:
        with self.conn:
            if source == "note":
                self.conn.execute(
                    "UPDATE notes SET embedding = ?, embed_tag = ? WHERE id = ?",
                    (vector, tag, int(key)),
                )
            elif source == "thesis":
                self.conn.execute(
                    "UPDATE watchlist SET thesis_embedding = ?, thesis_embed_tag = ? "
                    "WHERE symbol = ?",
                    (vector, tag, key),
                )
            else:
                raise ValueError(f"unknown source {source!r}")

    def embedded_items(self, tag: str, symbol: str | None = None) -> list[dict]:
        """Everything searchable that has an embedding from `tag`, with its metadata."""
        note_sql = (
            "SELECT 'note' AS source, CAST(id AS TEXT) AS key, symbol, kind, text, "
            "created_at AS date, embedding FROM notes WHERE embed_tag = ?"
        )
        thesis_sql = (
            "SELECT 'thesis' AS source, symbol AS key, symbol, 'current_thesis' AS kind, "
            "thesis AS text, updated_at AS date, thesis_embedding AS embedding "
            "FROM watchlist WHERE thesis IS NOT NULL AND thesis_embed_tag = ?"
        )
        args: list[Any] = [tag]
        if symbol:
            note_sql += " AND symbol = ?"
            thesis_sql += " AND symbol = ?"
            args.append(symbol)
        rows = list(self.conn.execute(note_sql, args)) + list(self.conn.execute(thesis_sql, args))
        return [dict(r) for r in rows]

    def reset_embeddings(self) -> None:
        with self.conn:
            self.conn.execute("UPDATE notes SET embedding = NULL, embed_tag = NULL")
            self.conn.execute(
                "UPDATE watchlist SET thesis_embedding = NULL, thesis_embed_tag = NULL"
            )

    # --- API usage ----------------------------------------------------------------------------

    def record_usage(
        self,
        day: str,
        model: str,
        kind: str,
        requests: int = 1,
        input_tokens: int = 0,
        output_tokens: int = 0,
        thinking_tokens: int = 0,
        items: int = 0,
    ) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO usage_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(day, model, kind) DO UPDATE SET "
                "requests = requests + excluded.requests, "
                "input_tokens = input_tokens + excluded.input_tokens, "
                "output_tokens = output_tokens + excluded.output_tokens, "
                "thinking_tokens = thinking_tokens + excluded.thinking_tokens, "
                "items = items + excluded.items",
                (day, model, kind, requests, input_tokens, output_tokens, thinking_tokens, items),
            )

    def usage_for_day(self, day: str) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM usage_daily WHERE day = ? ORDER BY kind, model", (day,)
        )
        return [dict(r) for r in rows]

    # --- cache --------------------------------------------------------------------------------

    def cache_get(self, key: str) -> Any | None:
        row = self.conn.execute(
            "SELECT value, expires_at FROM cache WHERE key = ?", (key,)
        ).fetchone()
        if row is None or row["expires_at"] <= self._ts():
            return None
        return json.loads(row["value"])

    def cache_set(self, key: str, value: Any, expires_at: datetime) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO cache VALUES (?, ?, ?, ?) ON CONFLICT(key) DO UPDATE SET "
                "value = excluded.value, fetched_at = excluded.fetched_at, "
                "expires_at = excluded.expires_at",
                (key, json.dumps(value, default=str), self._ts(), _utc(expires_at)),
            )

    def cache_purge_expired(self) -> int:
        with self.conn:
            cur = self.conn.execute("DELETE FROM cache WHERE expires_at <= ?", (self._ts(),))
        return cur.rowcount
