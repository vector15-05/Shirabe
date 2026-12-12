from datetime import UTC, datetime, timedelta

import pytest

from agent.memory import MAX_NOTE_CHARS, MAX_THESIS_CHARS, MIGRATIONS, Memory, MemoryInputError


class Clock:
    def __init__(self, start=datetime(2026, 12, 12, 4, 0, tzinfo=UTC)):
        self.t = start

    def __call__(self):
        return self.t

    def advance(self, **kw):
        self.t += timedelta(**kw)


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def mem(tmp_path, clock):
    m = Memory(tmp_path / "data" / "agent.db", now=clock)
    yield m
    m.close()


def add(mem, symbol="INFY.NS", thesis=None):
    return mem.upsert_watch(symbol, "IN", "NSE", "INR", "Infosys Limited", thesis)


# --- schema -----------------------------------------------------------------------------


def test_creates_db_and_migrates_once(tmp_path, clock):
    path = tmp_path / "data" / "agent.db"
    m = Memory(path, now=clock)
    assert path.exists() and m.schema_version == len(MIGRATIONS)
    add(m, thesis="cheap")
    m.close()
    m2 = Memory(path, now=clock)  # reopening keeps data and doesn't re-run migrations
    assert m2.schema_version == len(MIGRATIONS)
    assert m2.get_watch("INFY.NS")["thesis"] == "cheap"
    m2.close()


def test_upgrades_v1_database_keeping_data(tmp_path, clock):
    import sqlite3

    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.executescript(MIGRATIONS[0])
    conn.execute("PRAGMA user_version = 1")
    conn.execute(
        "INSERT INTO watchlist VALUES ('TCS.NS','IN','NSE','INR','TCS','old thesis','t','t')"
    )
    conn.execute("INSERT INTO notes (symbol, kind, text, created_at) VALUES (NULL,'note','n','t')")
    conn.commit()
    conn.close()
    m = Memory(path, now=clock)
    assert m.schema_version == len(MIGRATIONS)
    assert m.get_watch("TCS.NS")["thesis"] == "old thesis" and len(m.notes()) == 1
    assert len(m.pending_embeddings("model@768")) == 2  # old data becomes searchable
    m.close()


# --- watchlist ---------------------------------------------------------------------------


def test_add_and_list(mem, clock):
    assert add(mem, thesis="  Cheap vs TCS  ") == {
        "action": "added",
        "symbol": "INFY.NS",
        "thesis": "Cheap vs TCS",
    }
    clock.advance(minutes=1)
    mem.upsert_watch("AAPL", "US", "US", "USD", "Apple Inc.")
    rows = mem.watchlist()
    assert [r["symbol"] for r in rows] == ["INFY.NS", "AAPL"]  # oldest first
    assert rows[1]["thesis"] is None and rows[0]["added_at"] == "2026-12-12T04:00:00+00:00"


def test_update_thesis_keeps_history(mem, clock):
    add(mem, thesis="v1")
    clock.advance(days=30)
    out = add(mem, thesis="v2")
    assert out["action"] == "updated" and out["previous_thesis_saved"] is True
    assert mem.get_watch("INFY.NS")["thesis"] == "v2"
    hist = mem.notes(symbol="INFY.NS", kind="thesis")
    assert [(h["text"], h["created_at"]) for h in hist] == [("v1", "2026-12-12T04:00:00+00:00")]


def test_unchanged_and_none_thesis_keep_existing(mem):
    add(mem, thesis="v1")
    assert add(mem, thesis=None)["action"] == "unchanged"
    assert add(mem, thesis="v1")["action"] == "unchanged"
    assert mem.get_watch("INFY.NS")["thesis"] == "v1"
    assert mem.notes(kind="thesis") == []


def test_first_thesis_on_existing_entry_saves_no_history(mem):
    add(mem)
    out = add(mem, thesis="new")
    assert out["action"] == "updated" and out["previous_thesis_saved"] is False
    assert mem.notes() == []


def test_thesis_too_long(mem):
    with pytest.raises(MemoryInputError, match="over 1000"):
        add(mem, thesis="x" * (MAX_THESIS_CHARS + 1))


def test_remove_keeps_thesis_as_history(mem):
    add(mem, thesis="v1")
    assert mem.remove_watch("INFY.NS") is True
    assert mem.get_watch("INFY.NS") is None and mem.watchlist() == []
    assert mem.notes(symbol="INFY.NS")[0]["text"] == "v1"
    assert mem.remove_watch("INFY.NS") is False


# --- preferences --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "key, value, stored",
    [
        ("risk_tolerance", " Medium ", "medium"),
        ("horizon", "LONG", "long"),
        ("default_market", "us", "US"),
        ("sectors", "IT, banks; IT / pharma", "IT, banks, pharma"),
    ],
)
def test_preferences_normalized(mem, key, value, stored):
    assert mem.set_pref(key, value) == stored
    assert mem.prefs()[key] == stored


def test_preference_overwrite(mem):
    mem.set_pref("risk_tolerance", "low")
    mem.set_pref("risk_tolerance", "high")
    assert mem.prefs() == {"risk_tolerance": "high"}


@pytest.mark.parametrize(
    "key, value, msg",
    [
        ("favorite_color", "blue", "unknown preference"),
        ("risk_tolerance", "yolo", "risk_tolerance must be one of"),
        ("default_market", "JP", "default_market must be IN or US"),
        ("sectors", " , ", "at least one sector"),
        ("sectors", ",".join(f"s{i}" for i in range(7)), "at most 6"),
    ],
)
def test_bad_preferences(mem, key, value, msg):
    with pytest.raises(MemoryInputError, match=msg):
        mem.set_pref(key, value)


# --- notes ---------------------------------------------------------------------------------


def test_notes_filters_and_order(mem, clock):
    mem.add_note("INFY deal wins look strong", symbol="INFY.NS")
    clock.advance(hours=1)
    mem.add_note("Banks: watch NIM compression", symbol="HDFCBANK.NS")
    clock.advance(hours=1)
    n = mem.add_note("General: rate cuts help banks and IT")
    assert n["id"] == 3 and n["symbol"] is None and n["kind"] == "note"

    assert [x["id"] for x in mem.notes()] == [3, 2, 1]  # newest first
    assert [x["id"] for x in mem.notes(symbol="INFY.NS")] == [1]
    assert [x["id"] for x in mem.notes(query="banks")] == [3, 2]
    assert [x["id"] for x in mem.notes(query="BANKS rate")] == [3]  # all words, any case
    assert mem.notes(limit=1)[0]["id"] == 3


def test_notes_query_escapes_wildcards(mem):
    mem.add_note("margin 20% target")
    mem.add_note("margin 20 target")
    assert len(mem.notes(query="20%")) == 1
    assert len(mem.notes(query="_")) == 0


def test_note_validation(mem):
    with pytest.raises(MemoryInputError, match="empty"):
        mem.add_note("   ")
    with pytest.raises(MemoryInputError, match="over 2000"):
        mem.add_note("x" * (MAX_NOTE_CHARS + 1))


# --- cache ----------------------------------------------------------------------------------


def test_cache_expiry_and_overwrite(mem, clock):
    mem.cache_set("quote:AAPL", {"price": 1.5}, clock() + timedelta(minutes=15))
    assert mem.cache_get("quote:AAPL") == {"price": 1.5}
    clock.advance(minutes=14)
    assert mem.cache_get("quote:AAPL") == {"price": 1.5}
    clock.advance(minutes=1)
    assert mem.cache_get("quote:AAPL") is None  # expires exactly at expires_at
    mem.cache_set("quote:AAPL", {"price": 2}, clock() + timedelta(minutes=15))
    assert mem.cache_get("quote:AAPL") == {"price": 2}
    assert mem.cache_get("missing") is None


def test_cache_purge(mem, clock):
    mem.cache_set("a", 1, clock() + timedelta(minutes=1))
    mem.cache_set("b", 2, clock() + timedelta(hours=1))
    clock.advance(minutes=5)
    assert mem.cache_purge_expired() == 1
    assert mem.cache_get("b") == 2


def test_in_memory_db():
    m = Memory(":memory:")
    m.add_note("hi")
    assert len(m.notes()) == 1
    m.close()


def test_shared_across_threads(tmp_path, clock):
    import threading

    m = Memory(tmp_path / "t.db", now=clock)
    errors = []

    def work(n):
        try:
            for i in range(25):
                m.add_note(f"thread {n} note {i}")
                m.upsert_watch(f"S{n}.NS", "IN", "NSE", "INR", "x", f"thesis {i}")
                m.watchlist()
                m.notes(limit=5)
        except Exception as e:  # pragma: no cover - the assertion reports it
            errors.append(e)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert len(m.notes(limit=1000, kind="note")) == 100 and len(m.watchlist()) == 4
    m.close()
