"""System prompt construction.

Phase 2: rules + current time + default market + user profile + watchlist summary.
Phase 5 turns this into a budgeted set of parts (rules, profile, watchlist,
skill index, plan) with per-part limits.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from agent.config import PROJECT_ROOT
from agent.memory import HORIZONS

PROMPTS_DIR = PROJECT_ROOT / "prompts"

PROMPT_THESIS_CHARS = 120
PROMPT_WATCHLIST_MAX = 25


def load_prompt(name: str, prompts_dir: Path = PROMPTS_DIR) -> str:
    return (prompts_dir / name).read_text(encoding="utf-8").strip()


def profile_section(prefs: dict[str, str]) -> str:
    parts = []
    if "risk_tolerance" in prefs:
        parts.append(f"risk tolerance {prefs['risk_tolerance']}")
    if "horizon" in prefs:
        parts.append(f"horizon {HORIZONS.get(prefs['horizon'], prefs['horizon'])}")
    if "sectors" in prefs:
        parts.append(f"interested in {prefs['sectors']}")
    return "User profile: " + (" · ".join(parts) if parts else "nothing saved yet") + "."


def watchlist_section(entries: list[dict]) -> str:
    if not entries:
        return "Watchlist: empty."
    lines = [f"Watchlist ({len(entries)}):"]
    for e in entries[:PROMPT_WATCHLIST_MAX]:
        thesis = e.get("thesis")
        if thesis and len(thesis) > PROMPT_THESIS_CHARS:
            thesis = thesis[: PROMPT_THESIS_CHARS - 1].rstrip() + "…"
        shown = f'"{thesis}"' if thesis else "no thesis"
        lines.append(f"- {e['symbol']} ({e.get('name') or e['symbol']}): {shown}")
    hidden = len(entries) - PROMPT_WATCHLIST_MAX
    if hidden > 0:
        lines.append(f"- … and {hidden} more (call get_watchlist)")
    return "\n".join(lines)


def build_system_prompt(
    rules: str,
    now: datetime,
    default_market: str,
    prefs: dict[str, str] | None = None,
    watchlist: list[dict] | None = None,
    skills_index: str | None = None,
) -> str:
    market = "India (NSE)" if default_market == "IN" else "US"
    parts = [
        rules,
        f"Current time: {now.strftime('%A %Y-%m-%d %H:%M %Z')}.\n"
        f"Default market for bare tickers listed in both markets: {market}.",
    ]
    if prefs is not None:
        parts.append(profile_section(prefs))
    if watchlist is not None:
        parts.append(watchlist_section(watchlist))
    if skills_index:
        parts.append(skills_index)
    return "\n\n".join(parts)
