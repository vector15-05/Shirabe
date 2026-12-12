"""Context engineering: the system prompt, built from budgeted parts.

Parts (in prompt order): rules, clock (time + default market), profile,
watchlist, skills index, plan. Each part has a character budget and a list of
progressively smaller renderings ("levels"); the builder picks the fullest
level that fits the part's budget. If the whole prompt is still over the total
budget, parts are stepped down further in CUT_ORDER (watchlist first, rules
never). The result is deterministic for the same inputs, and every build
reports each part's size so /usage and the trace show where the tokens go.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from agent.config import PROJECT_ROOT
from agent.memory import HORIZONS
from agent.planner import Plan

PROMPTS_DIR = PROJECT_ROOT / "prompts"

PART_ORDER = ("rules", "clock", "profile", "watchlist", "skills", "plan")
CUT_ORDER = ("watchlist", "skills", "plan", "profile")  # rules and clock are never cut

# kept for callers that format a single section
PROMPT_THESIS_CHARS = 120
PROMPT_WATCHLIST_MAX = 25


@dataclass(frozen=True)
class Budgets:
    total: int = 7000
    rules: int = 3000
    clock: int = 200
    profile: int = 300
    watchlist: int = 2500
    skills: int = 800
    plan: int = 900

    def for_part(self, name: str) -> int:
        return getattr(self, name)


@dataclass
class PartReport:
    name: str
    chars: int
    budget: int
    level: int  # 0 = full rendering; higher = more trimmed
    levels: int  # how many renderings existed
    dropped: bool = False

    @property
    def trimmed(self) -> bool:
        return self.level > 0


@dataclass
class BuiltPrompt:
    text: str
    parts: list[PartReport] = field(default_factory=list)

    @property
    def chars(self) -> int:
        return len(self.text)

    def sizes(self) -> dict[str, int]:
        return {p.name: p.chars for p in self.parts}


def load_prompt(name: str, prompts_dir: Path = PROMPTS_DIR) -> str:
    return (prompts_dir / name).read_text(encoding="utf-8").strip()


# --- renderings, fullest first ------------------------------------------------------------


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def clock_levels(now: datetime, default_market: str) -> list[str]:
    market = "India (NSE)" if default_market == "IN" else "US"
    return [
        f"Current time: {now.strftime('%A %Y-%m-%d %H:%M %Z')}.\n"
        f"Default market for bare tickers listed in both markets: {market}."
    ]


def profile_section(prefs: dict[str, str]) -> str:
    parts = []
    if "risk_tolerance" in prefs:
        parts.append(f"risk tolerance {prefs['risk_tolerance']}")
    if "horizon" in prefs:
        parts.append(f"horizon {HORIZONS.get(prefs['horizon'], prefs['horizon'])}")
    if "sectors" in prefs:
        parts.append(f"interested in {prefs['sectors']}")
    return "User profile: " + (" · ".join(parts) if parts else "nothing saved yet") + "."


def profile_levels(prefs: dict[str, str]) -> list[str]:
    full = profile_section(prefs)
    return [full, _clip(full, 150), ""]


def watchlist_section(
    entries: list[dict],
    thesis_chars: int = PROMPT_THESIS_CHARS,
    max_entries: int = PROMPT_WATCHLIST_MAX,
) -> str:
    if not entries:
        return "Watchlist: empty."
    lines = [f"Watchlist ({len(entries)}):"]
    for e in entries[:max_entries]:
        label = f"- {e['symbol']} ({e.get('name') or e['symbol']})"
        thesis = e.get("thesis")
        if thesis_chars <= 0:
            lines.append(label)
        elif thesis:
            lines.append(f'{label}: "{_clip(thesis, thesis_chars)}"')
        else:
            lines.append(f"{label}: no thesis")
    hidden = len(entries) - max_entries
    if hidden > 0:
        lines.append(f"- … and {hidden} more (call get_watchlist)")
    return "\n".join(lines)


WATCHLIST_LEVELS = ((120, 25), (80, 25), (60, 15), (0, 15), (0, 8))


def watchlist_levels(entries: list[dict]) -> list[str]:
    if not entries:
        return ["Watchlist: empty."]
    levels = [watchlist_section(entries, t, n) for t, n in WATCHLIST_LEVELS]
    symbols = ", ".join(e["symbol"] for e in entries[:30])
    more = f" and {len(entries) - 30} more" if len(entries) > 30 else ""
    levels.append(f"Watchlist ({len(entries)}): {symbols}{more}. Call get_watchlist for theses.")
    levels.append(f"Watchlist: {len(entries)} stocks (call get_watchlist).")
    # dedupe and order by size, so stepping down a level always shrinks the part
    return sorted(dict.fromkeys(levels), key=len, reverse=True)


def skills_levels(skills: dict[str, str]) -> list[str]:
    """skills: name -> description."""
    if not skills:
        return [""]
    head = (
        "Skills (step-by-step playbooks). When a request matches one, call "
        "load_skill(name) first and follow it:"
    )
    full = "\n".join([head] + [f"- {n}: {d}" for n, d in skills.items()])
    short = "\n".join([head] + [f"- {n}: {_clip(d, 60)}" for n, d in skills.items()])
    names = f"Skills (call load_skill(name) when a request matches): {', '.join(skills)}."
    return list(dict.fromkeys([full, short, names, ""]))


def plan_levels(plan: Plan | None) -> list[str]:
    if plan is None or not (plan.steps or plan.skill):
        return [""]
    head = (
        "Plan for this request (from a planning step; follow it unless tool results "
        "show it's wrong or incomplete):"
    )
    skill = [f"Matching skill: {plan.skill} (call load_skill first)."] if plan.skill else []

    def render(steps: list[str]) -> str:
        return "\n".join([head] + [f"{i}. {s}" for i, s in enumerate(steps, 1)] + skill)

    levels = [
        render(plan.steps),
        render([_clip(s, 80) for s in plan.steps]),
        render([_clip(s, 80) for s in plan.steps[:3]]),
    ]
    if skill:
        levels.append(skill[0])
    levels.append("")
    return list(dict.fromkeys(levels))


# --- the builder ----------------------------------------------------------------------------


def assemble(levels: dict[str, list[str]], budgets: Budgets) -> BuiltPrompt:
    """Pick a level per part: fullest within the part budget, then step down in
    CUT_ORDER until the joined prompt fits the total budget."""
    choice: dict[str, int] = {}
    for name, options in levels.items():
        budget = budgets.for_part(name)
        idx = next((i for i, text in enumerate(options) if len(text) <= budget), len(options) - 1)
        choice[name] = idx

    def render() -> str:
        texts = [levels[n][choice[n]] for n in PART_ORDER if n in levels]
        return "\n\n".join(t for t in texts if t)

    text = render()
    for name in CUT_ORDER:
        if len(text) <= budgets.total:
            break
        if name not in levels:
            continue
        while len(text) > budgets.total and choice[name] < len(levels[name]) - 1:
            choice[name] += 1
            text = render()

    parts = []
    for name in PART_ORDER:
        if name not in levels:
            continue
        chosen = levels[name][choice[name]]
        parts.append(
            PartReport(
                name=name,
                chars=len(chosen),
                budget=budgets.for_part(name),
                level=choice[name],
                levels=len(levels[name]),
                dropped=not chosen and bool(levels[name][0]),
            )
        )
    return BuiltPrompt(text, parts)


class ContextBuilder:
    """Builds the system prompt for each turn from live sources."""

    def __init__(
        self,
        rules: str,
        now: Callable[[], datetime],
        default_market: Callable[[], str],
        prefs: Callable[[], dict[str, str]] | None = None,
        watchlist: Callable[[], list[dict]] | None = None,
        skills: Callable[[], dict[str, str]] | None = None,
        budgets: Budgets | None = None,
    ) -> None:
        self.rules = rules
        self.now = now
        self.default_market = default_market
        self.prefs = prefs
        self.watchlist = watchlist
        self.skills = skills
        self.budgets = budgets or Budgets()

    def build(self, plan: Plan | None = None) -> BuiltPrompt:
        levels: dict[str, list[str]] = {
            "rules": [self.rules],
            "clock": clock_levels(self.now(), self.default_market()),
        }
        if self.prefs is not None:
            levels["profile"] = profile_levels(self.prefs())
        if self.watchlist is not None:
            levels["watchlist"] = watchlist_levels(self.watchlist())
        if self.skills is not None:
            levels["skills"] = skills_levels(self.skills())
        levels["plan"] = plan_levels(plan)
        return assemble(levels, self.budgets)


def build_system_prompt(
    rules: str,
    now: datetime,
    default_market: str,
    prefs: dict[str, str] | None = None,
    watchlist: list[dict] | None = None,
    skills_index: dict[str, str] | None = None,
    plan: Plan | None = None,
    budgets: Budgets | None = None,
) -> str:
    """One-shot convenience wrapper around ContextBuilder."""
    builder = ContextBuilder(
        rules,
        lambda: now,
        lambda: default_market,
        prefs=(lambda: prefs) if prefs is not None else None,
        watchlist=(lambda: watchlist) if watchlist is not None else None,
        skills=(lambda: skills_index) if skills_index is not None else None,
        budgets=budgets,
    )
    return builder.build(plan).text
