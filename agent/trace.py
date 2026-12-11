"""JSONL trace of harness events: one file per session, one line per event.

Used for debugging, for /trace, and by the eval checks (e.g. every number in an
answer must appear in some ToolFinished.result). Never contains the system
prompt text or secrets, only sizes and what the model saw from tools.
"""

from __future__ import annotations

import dataclasses
import json
from datetime import datetime
from pathlib import Path

from agent.events import Event
from agent.market import IST


class TraceWriter:
    def __init__(self, traces_dir: Path, session_start: datetime | None = None) -> None:
        start = session_start or datetime.now(IST)
        self.path = traces_dir / f"{start.strftime('%Y%m%d-%H%M%S')}.jsonl"

    def __call__(self, event: Event) -> None:
        record = {
            "ts": datetime.now(IST).isoformat(timespec="milliseconds"),
            "event": type(event).__name__,
            **dataclasses.asdict(event),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def read_trace(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def last_turn(records: list[dict]) -> list[dict]:
    """Events of the most recent turn (from its TurnStarted onward)."""
    starts = [i for i, r in enumerate(records) if r["event"] == "TurnStarted"]
    return records[starts[-1] :] if starts else []
