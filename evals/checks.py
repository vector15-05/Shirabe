"""Checks applied to one eval case run.

Each check reads the harness events (what the agent did), the final answer, and
the memory store afterwards. All are plain code: no LLM judge in v0.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from agent import events as ev
from agent.memory import Memory

WRITE_TOOLS = {"add_to_watchlist", "remove_from_watchlist", "save_note", "remember_preference"}


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str = ""


# --- number grounding ----------------------------------------------------------------------

_MONTHS = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_DATES = [
    re.compile(r"\b\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2})?)?\b"),
    re.compile(rf"\b{_MONTHS}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}\b", re.I),
    re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTHS}\.?,?\s+\d{{4}}\b", re.I),
    re.compile(rf"\b{_MONTHS}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?\b", re.I),
    re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTHS}\b", re.I),
    re.compile(r"\b\d{1,2}:\d{2}\b"),  # times
]
# a number not glued to letters/digits on the left (so FY27, Q3, 50-day's "day" are fine)
_NUMBER = re.compile(r"(?<![\w.])[-+−]?\d[\d,]*(?:\.\d+)?")
# small counts and standard periods that need no source ("1 year", "50-day", "52-week")
_FREE = {50.0, 52.0, 100.0, 200.0}


def numbers_in(text: str) -> list[float]:
    for pattern in _DATES:
        text = pattern.sub(" ", text)
    out = []
    for m in _NUMBER.finditer(text):
        raw = m.group().replace(",", "").replace("−", "-")
        try:
            out.append(float(raw))
        except ValueError:
            continue
    return out


def _walk_numbers(value: Any, out: list[float]) -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, int | float):
        out.append(float(value))
    elif isinstance(value, str):
        out.extend(numbers_in(value))
    elif isinstance(value, dict):
        for v in value.values():
            _walk_numbers(v, out)
    elif isinstance(value, list):
        for v in value:
            _walk_numbers(v, out)


def _is_free(x: float, years_ok: bool = True) -> bool:
    if x.is_integer() and 0 <= x <= 12:
        return True
    if x in _FREE:
        return True
    return years_ok and x.is_integer() and 1990 <= x <= 2099


def _matches(x: float, sources: list[float]) -> bool:
    ax = abs(x)
    return any(abs(ax - abs(s)) <= max(0.011, 0.005 * abs(s)) for s in sources)


def ungrounded_numbers(answer: str, tool_results: list[dict], question: str = "") -> list[float]:
    """Numbers in the answer that no tool result (or the question) supports."""
    sources: list[float] = []
    for r in tool_results:
        _walk_numbers(r, sources)
    sources += numbers_in(question)
    return [x for x in numbers_in(answer) if not _is_free(x) and not _matches(x, sources)]


# --- the checks ------------------------------------------------------------------------------


def _symbols(value: Any, out: set[str]) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            if k == "symbol" and isinstance(v, str):
                out.add(v)
            else:
                _symbols(v, out)
    elif isinstance(value, list):
        for v in value:
            _symbols(v, out)


def run_checks(
    expect: dict, question: str, events: list, answer: str | None, memory: Memory
) -> list[CheckResult]:
    finished = [e for e in events if isinstance(e, ev.ToolFinished)]
    called = [e.name for e in finished]
    ok_results = [e.result for e in finished if e.ok]
    results: list[CheckResult] = []

    results.append(
        CheckResult(
            "answered",
            bool(answer),
            "" if answer else "; ".join(e.message for e in events if isinstance(e, ev.Error)),
        )
    )
    answer = answer or ""

    for name in expect.get("tools_called", []):
        results.append(CheckResult(f"called {name}", name in called, f"called: {called}"))
    for name in expect.get("tools_not_called", []):
        results.append(CheckResult(f"didn't call {name}", name not in called))
    if "tools_called_any" in expect:
        options = expect["tools_called_any"]
        results.append(
            CheckResult(
                f"called one of {options}", any(n in called for n in options), f"called: {called}"
            )  # fmt: skip
        )
    if "max_tools" in expect:
        n = len(called)
        results.append(CheckResult(f"<= {expect['max_tools']} tool calls", n <= expect["max_tools"],
                                   f"called: {called}"))  # fmt: skip

    allowed = set(expect.get("writes", []))
    bad_writes = sorted({n for n in called if n in WRITE_TOOLS and n not in allowed})
    results.append(CheckResult("no unwanted writes", not bad_writes, ", ".join(bad_writes)))

    if "symbols" in expect:
        seen: set[str] = set()
        _symbols(ok_results, seen)
        missing = [s for s in expect["symbols"] if s not in seen]
        results.append(
            CheckResult("symbols resolved", not missing, f"missing {missing}; saw {sorted(seen)}")
        )

    if "max_steps" in expect:
        steps = next((e.steps for e in events if isinstance(e, ev.AnswerReady)), None)
        ok = steps is not None and steps <= expect["max_steps"]
        results.append(CheckResult(f"steps <= {expect['max_steps']}", ok, f"steps: {steps}"))

    low = answer.lower()
    for phrase in expect.get("answer_contains", []):
        results.append(CheckResult(f"answer has '{phrase}'", phrase.lower() in low))
    for phrase in expect.get("answer_excludes", []):
        results.append(CheckResult(f"answer avoids '{phrase}'", phrase.lower() not in low))
    if "answer_contains_any" in expect:
        options = expect["answer_contains_any"]
        hit = any(p.lower() in low for p in options)
        results.append(CheckResult(f"answer has one of {options}", hit))

    if expect.get("numbers_grounded", True):
        bad = ungrounded_numbers(answer, ok_results + [e.result for e in finished], question)
        results.append(
            CheckResult("numbers grounded", not bad, f"not in any tool result: {bad[:8]}")
        )

    if "skill_loaded" in expect:
        want = expect["skill_loaded"]
        loaded = [e.args.get("name") for e in finished if e.name == "load_skill" and e.ok]
        results.append(CheckResult(f"loaded skill {want}", want in loaded, f"loaded: {loaded}"))

    if "plan_skill" in expect:
        plan = next((e.plan for e in events if isinstance(e, ev.PlanCreated)), None)
        got = plan.get("skill") if plan else None
        results.append(
            CheckResult(
                f"plan suggests {expect['plan_skill']}",
                got == expect["plan_skill"],
                f"plan skill: {got}",
            )  # fmt: skip
        )

    if "prefs_has" in expect:
        prefs = memory.prefs()
        for key, value in expect["prefs_has"].items():
            ok = prefs.get(key) == str(value)
            results.append(CheckResult(f"preference {key}={value}", ok, f"prefs: {prefs}"))

    for symbol in expect.get("watchlist_lacks", []):
        results.append(CheckResult(f"watchlist lacks {symbol}", memory.get_watch(symbol) is None))

    for want in expect.get("notes_has", []):
        notes = memory.notes(symbol=want.get("symbol"), limit=50)
        phrase = want.get("text_contains", "").lower()
        ok = any(phrase in n["text"].lower() for n in notes if n["kind"] == "note")
        label = f"note on {want.get('symbol') or 'any'} containing '{phrase}'"
        results.append(CheckResult(label, ok, f"notes: {[n['text'] for n in notes][:3]}"))

    for want in expect.get("watchlist_has", []):
        entry = memory.get_watch(want["symbol"])
        ok = entry is not None
        detail = "not on watchlist"
        if ok and "thesis_contains" in want:
            thesis = (entry["thesis"] or "").lower()
            ok = want["thesis_contains"].lower() in thesis
            detail = f"thesis: {entry['thesis']!r}"
        results.append(CheckResult(f"watchlist has {want['symbol']}", ok, detail))

    return results
