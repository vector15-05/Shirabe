from datetime import datetime

import pytest

from agent.context import (
    CUT_ORDER,
    Budgets,
    ContextBuilder,
    assemble,
    load_prompt,
    plan_levels,
    skills_levels,
    watchlist_levels,
)
from agent.market import IST
from agent.planner import Plan
from agent.skills import SkillLibrary

NOW = datetime(2026, 12, 12, 10, 0, tzinfo=IST)
PREFS = {"risk_tolerance": "medium", "horizon": "long", "sectors": "IT, banks"}
PLAN = Plan(
    steps=[
        "compare_returns for INFY.NS and TCS.NS over 1y",
        "get_fundamentals for INFY.NS and TCS.NS",
        "search_notes for INFY thesis",
        "summarize with a table",
    ],
    skill="compare-stocks",
)


def big_watchlist(n=60, thesis_len=400):
    return [
        {
            "symbol": f"STOCK{i}.NS",
            "name": f"Company Number {i} Limited",
            "thesis": "t" * thesis_len,
        }
        for i in range(n)
    ]


def builder(watchlist=None, prefs=PREFS, budgets=None, rules=None):
    return ContextBuilder(
        rules if rules is not None else load_prompt("rules.md"),
        now=lambda: NOW,
        default_market=lambda: "IN",
        prefs=lambda: prefs,
        watchlist=lambda: watchlist if watchlist is not None else [],
        skills=SkillLibrary().descriptions,
        budgets=budgets,
    )


# --- budgets ----------------------------------------------------------------------------------


def test_small_inputs_are_untrimmed():
    built = builder(big_watchlist(3, 50)).build(PLAN)
    assert all(not p.trimmed for p in built.parts)
    assert [p.name for p in built.parts] == [
        "rules",
        "clock",
        "profile",
        "watchlist",
        "skills",
        "plan",
    ]
    assert built.chars == len(built.text) < Budgets().total
    assert 'STOCK0.NS (Company Number 0 Limited): "' in built.text
    assert "1. compare_returns for INFY.NS and TCS.NS over 1y" in built.text


@pytest.mark.parametrize("n", [10, 60, 300])
def test_budgets_hold_for_any_watchlist_size(n):
    b = Budgets()
    built = builder(big_watchlist(n)).build(PLAN)
    assert built.chars <= b.total
    for p in built.parts:
        if p.name != "rules":
            assert p.chars <= p.budget, p
    wl = next(p for p in built.parts if p.name == "watchlist")
    assert f"Watchlist ({n})" in built.text or f"Watchlist: {n} stocks" in built.text
    assert wl.trimmed == (n > 10)  # 10 entries fit at full detail


def test_prompt_size_is_flat_as_watchlist_grows():
    sizes = [builder(big_watchlist(n)).build(PLAN).chars for n in (40, 100, 1000)]
    assert max(sizes) <= Budgets().total and max(sizes) - min(sizes) < 400


def test_cut_order_under_a_tight_total():
    rules = "R" * 1500
    tight = Budgets(total=2200)
    built = builder(big_watchlist(30), rules=rules, budgets=tight).build(PLAN)
    by_name = {p.name: p for p in built.parts}
    assert built.chars <= 2200
    assert by_name["rules"].chars == 1500 and not by_name["rules"].trimmed  # never cut
    assert by_name["clock"].chars > 0
    # watchlist is cut hardest before anything else loses content
    assert (
        by_name["watchlist"].level == by_name["watchlist"].levels - 1
        or by_name["skills"].level == 0
    )


def test_cut_order_drops_in_sequence():
    levels = {
        "rules": ["R" * 100],
        "clock": ["C" * 10],
        "profile": ["P" * 50, ""],
        "watchlist": ["W" * 300, "W" * 100, ""],
        "skills": ["S" * 100, ""],
        "plan": ["L" * 100, ""],
    }
    total_full = 100 + 10 + 50 + 300 + 100 + 100 + 5 * 2  # + separators
    assert assemble(levels, Budgets(total=total_full)).text.count("W") == 300
    built = assemble(levels, Budgets(total=480))  # 670 full; watchlist 300->100 gives 470
    lv = {p.name: p.level for p in built.parts}
    assert lv == {"rules": 0, "clock": 0, "profile": 0, "watchlist": 1, "skills": 0, "plan": 0}
    built = assemble(levels, Budgets(total=300))
    lv = {p.name: p.level for p in built.parts}
    assert lv["watchlist"] == 2 and lv["skills"] == 1 and lv["plan"] == 0  # skills cut before plan
    dropped = {p.name for p in built.parts if p.dropped}
    assert dropped == {"watchlist", "skills"}
    assert CUT_ORDER == ("watchlist", "skills", "plan", "profile")


def test_rules_over_budget_are_kept_whole():
    built = builder(rules="R" * 5000).build()
    rules = built.parts[0]
    assert rules.chars == 5000 > rules.budget and built.text.startswith("R" * 5000)


def test_deterministic():
    b = builder(big_watchlist(80))
    assert b.build(PLAN).text == b.build(PLAN).text


# --- part renderings --------------------------------------------------------------------------


def test_watchlist_levels_shrink():
    levels = watchlist_levels(big_watchlist(40))
    sizes = [len(x) for x in levels]
    assert sizes == sorted(sizes, reverse=True)
    assert levels[-1] == "Watchlist: 40 stocks (call get_watchlist)."
    assert any("Call get_watchlist for theses." in lv for lv in levels)
    assert watchlist_levels([]) == ["Watchlist: empty."]


def test_skills_and_plan_levels():
    skills = skills_levels(SkillLibrary().descriptions())
    assert skills[-1] == "" and "compare-stocks, explain-move" in skills[-2]
    assert skills_levels({}) == [""]
    plan = plan_levels(PLAN)
    assert plan[-1] == "" and plan[-2] == "Matching skill: compare-stocks (call load_skill first)."
    assert plan_levels(None) == [""] and plan_levels(Plan()) == [""]


def test_report_sizes():
    built = builder(big_watchlist(2, 20)).build(None)
    sizes = built.sizes()
    assert set(sizes) == {"rules", "clock", "profile", "watchlist", "skills", "plan"}
    assert sizes["plan"] == 0 and sizes["profile"] == len(
        "User profile: risk tolerance medium · horizon long (3y+) · interested in IT, banks."
    )
