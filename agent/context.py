"""System prompt construction.

Phase 1: rules + current time + default market. Phase 5 turns this into a
budgeted set of parts (rules, profile, watchlist, skill index, plan).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from agent.config import PROJECT_ROOT

PROMPTS_DIR = PROJECT_ROOT / "prompts"


def load_prompt(name: str, prompts_dir: Path = PROMPTS_DIR) -> str:
    return (prompts_dir / name).read_text(encoding="utf-8").strip()


def build_system_prompt(rules: str, now: datetime, default_market: str) -> str:
    market = "India (NSE)" if default_market == "IN" else "US"
    return (
        f"{rules}\n\n"
        f"Current time: {now.strftime('%A %Y-%m-%d %H:%M %Z')}.\n"
        f"Default market for bare tickers listed in both markets: {market}."
    )
