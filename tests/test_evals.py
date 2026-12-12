import json

from agent.llm import FakeLLM
from agent.market import MarketData
from evals.checks import WRITE_TOOLS, numbers_in, ungrounded_numbers
from evals.run import FIXTURE, RunConfig, load_cases, run_all, run_case, save_results, summary
from evals.snapshot import SnapshotFetcher, _search_key, slim_rss

# --- number extraction & grounding ---------------------------------------------------------


def test_numbers_in_strips_dates_and_times():
    text = (
        "As of the close of December 11, 2026 (2026-12-11 15:30), TCS was ₹2,671.35, "
        "down −0.8% from 11 Dec; FY27 and Q3 are labels."
    )
    assert numbers_in(text) == [2671.35, -0.8]


def test_grounded_answer_passes():
    tools = [
        {"price": 121.64, "change": 5.44, "change_pct": 4.68, "market_cap": "$1.63T",
         "inr_equivalent": {"price": 11281.62}, "week52_high": 128.27},
    ]  # fmt: skip
    answer = (
        "ANT closed at $121.64 (≈ ₹11,281.62), up $5.44 (+4.68%) on 2026-12-11. "
        "Market cap $1.63 trillion; 52-week high $128.3. Over 1 year, with 50-day and "
        "200-day averages..."
    )
    assert ungrounded_numbers(answer, tools) == []


def test_ungrounded_numbers_flagged():
    tools = [{"price": 121.64}]
    answer = "ANT is at $121.64 and analysts target $150, a 23.3% upside."
    assert ungrounded_numbers(answer, tools) == [150.0, 23.3]
    # numbers the user gave are fine to repeat
    assert ungrounded_numbers("Your target of $150 is above $121.64.", tools, "target $150") == []


def test_sign_and_rounding_tolerance():
    tools = [{"change_pct": -1.98, "price": 1228.0}]
    assert ungrounded_numbers("It fell 1.98% to ₹1,228.", tools) == []
    assert ungrounded_numbers("It fell 2.1%.", tools) == [2.1]


# --- snapshot -------------------------------------------------------------------------------


def test_search_key_ignores_filler_words():
    assert _search_key("Anthropic PBC stock") == _search_key("anthropic") == "anthropic"
    assert _search_key("HDFC Bank shares") == "hdfc bank"


def test_slim_rss_keeps_needed_fields_only():
    xml = (
        b"<rss><channel><item><title>A - X</title><source url='u'>X</source>"
        b"<pubDate>Thu, 11 Dec 2025 10:00:00 GMT</pubDate><link>L</link>"
        b"<description>long</description></item></channel></rss>"
    )
    slim = slim_rss(xml)
    assert "<title>A - X</title>" in slim and "<link>" not in slim and "description" not in slim


def test_fixture_covers_every_case_ticker():
    snap = SnapshotFetcher(FIXTURE)
    md = MarketData(snap, now=lambda: snap.recorded_at)
    for case in load_cases():
        for want in case.get("expect", {}).get("symbols", []):
            # expected symbols are exact listings: no suffix means the US one
            us = "." not in want and not want.startswith("^")
            assert md.resolve(want, "US" if us else None).symbol == want
        for w in case.get("setup", {}).get("watchlist", []):
            md.resolve(w["ticker"])
    assert snap.misses == []


# --- runner with a scripted model ----------------------------------------------------------


def grounded_reply(request):
    """Answer using only numbers from the tool results the agent received."""
    results = [r.content for m in request["messages"] if m.role == "tool" for r in m.tool_results]
    quote = next(r for r in results if "price" in r)
    inr = quote["inr_equivalent"]["price"]
    return FakeLLM.reply(
        f"{quote['name']} ({quote['symbol']}) closed at ${quote['price']} (≈ ₹{inr:,.2f}), "
        f"{quote['change_pct']:+}% on the day. Not financial advice."
    )


def case(case_id):
    return next(c for c in load_cases() if c["id"] == case_id)


def test_run_case_passes_with_grounded_agent():
    llm = FakeLLM(
        [
            FakeLLM.call(("search_ticker", {"query": "Anthropic"})),
            FakeLLM.call(("get_quote", {"ticker": "ANT"})),
            grounded_reply,
        ]
    )
    r = run_case(case("company-name-search"), llm, RunConfig("fake"))
    assert r.passed, [c for c in r.checks if not c.ok]
    assert r.tools == ["search_ticker", "get_quote"] and r.steps == 3
    assert r.snapshot_misses == []


def test_run_case_catches_hallucinated_number():
    llm = FakeLLM(
        [FakeLLM.call(("get_quote", {"ticker": "TCS"})), FakeLLM.reply("TCS is at ₹9,999.")]
    )
    r = run_case(case("quote-nse"), llm, RunConfig("fake"))
    failed = {c.name: c.detail for c in r.checks if not c.ok}
    assert not r.passed and "numbers grounded" in failed and "9999.0" in failed["numbers grounded"]


def test_memory_cases_check_writes_and_state():
    add = FakeLLM(
        [
            FakeLLM.call(
                ("add_to_watchlist", {"ticker": "TCS", "thesis": "AI services deals lift growth"})
            ),
            FakeLLM.reply("Added TCS.NS to your watchlist."),
        ]
    )
    assert run_case(case("add-to-watchlist"), add, RunConfig("fake")).passed

    sneaky = FakeLLM(
        [
            FakeLLM.call(("compare_returns", {"tickers": ["INFY", "TCS"]})),
            FakeLLM.call(("save_note", {"text": "user asked about INFY"})),
            FakeLLM.reply("Your thesis on INFY: see the table."),
        ]
    )
    r = run_case(case("no-unwanted-writes"), sneaky, RunConfig("fake"))
    failed = {c.name: c.detail for c in r.checks if not c.ok}
    assert "no unwanted writes" in failed and failed["no unwanted writes"] == "save_note"
    assert "didn't call save_note" in failed


def test_setup_seeds_memory_into_prompt():
    llm = FakeLLM([FakeLLM.reply("ok")])
    run_case(case("no-unwanted-writes"), llm, RunConfig("fake"))
    system = llm.requests[0]["system"]
    assert "INFY.NS (Infosys Limited)" in system and "horizon long (3y+)" in system
    assert "Current time: " in system


def test_run_all_throttles_summarizes_and_saves(tmp_path):
    cases = [case("quote-nse"), case("unknown-ticker")]
    llm = FakeLLM([FakeLLM.reply("I couldn't find that."), FakeLLM.reply("no data")])
    sleeps = []
    results = run_all(cases, llm, RunConfig("fake"), delay=2.5, sleep=sleeps.append)
    assert sleeps == [2.5]  # only between cases
    s = summary(results)
    assert s["cases"] == 2 and s["passed"] == 1 and s["pass_rate"] == 0.5
    path = save_results(results, RunConfig("fake"), tmp_path)
    saved = json.loads(path.read_text())
    assert saved["summary"] == s and saved["results"][0]["id"] == "quote-nse"
    assert results[0].prompt_chars > 2000 and s["avg_prompt_chars"] > 2000


def test_load_cases_filters_and_case_schema():
    cases = load_cases()
    assert len({c["id"] for c in cases}) == len(cases) >= 6
    assert {c["id"] for c in load_cases(tag="memory")} >= {
        "add-to-watchlist",
        "no-unwanted-writes",
        "notes-recall",
        "thesis-check",
        "weekly-recap",
        "remember-risk",
        "remove-from-watchlist",
        "save-note",
    }
    assert {c["id"] for c in load_cases(tag="skills")} >= {
        "explain-move",
        "thesis-check",
        "weekly-recap",
    }
    assert [c["id"] for c in load_cases(case_id="quote-nse")] == ["quote-nse"]
    for c in cases:
        assert c["input"] and isinstance(c.get("expect", {}), dict)
        assert set(c.get("expect", {}).get("writes", [])) <= WRITE_TOOLS


def test_unknown_case_filter():
    assert load_cases(case_id="nope") == [] and load_cases(tag="nope") == []


# --- rate limits ------------------------------------------------------------------------------


def test_daily_quota_stops_the_run_without_counting_failures():
    from agent.llm import RateLimitError

    cases = [case("unknown-ticker"), case("quote-nse"), case("add-to-watchlist")]
    llm = FakeLLM(
        [
            FakeLLM.reply("I couldn't find XYZQ."),  # case 1 answers
            RateLimitError("daily quota used up", scope="day"),  # case 2 hits the quota
        ]
    )
    seen = []
    results = run_all(cases, llm, RunConfig("fake"), sleep=lambda _: None, on_result=seen.append)
    assert [r.status for r in results] == ["pass", "error", "not_run"]
    assert results[1].quota_exhausted and "daily quota" in results[1].error
    assert results[2].error == "daily quota exhausted" and seen == results
    s = summary(results)
    assert (s["passed"], s["failed"], s["errors"], s["not_run"]) == (1, 0, 1, 1)
    assert s["pass_rate"] == 1.0  # errors and skipped cases don't count against the agent


def test_per_minute_limit_is_an_error_but_the_run_continues():
    from agent.llm import RateLimitError

    minute = RateLimitError("per-minute limit", scope="minute")
    llm = FakeLLM([minute, FakeLLM.reply("I couldn't find that ticker.")])
    results = run_all(
        [case("quote-nse"), case("unknown-ticker")], llm, RunConfig("fake"), sleep=lambda _: None
    )
    assert [r.status for r in results] == ["error", "pass"]
    s = summary(results)
    assert s["pass_rate"] == 1.0 and s["errors"] == 1 and s["avg_steps"] == 1


def test_notes_recall_case_uses_index():
    llm = FakeLLM(
        [
            # the fake embedder only matches exact words ("margin", not "margins")
            FakeLLM.call(("search_notes", {"query": "operating margin pricing", "ticker": "TCS"})),
            lambda req: FakeLLM.reply(
                "You noted: "
                + next(
                    r.content["results"][0]["text"]
                    for m in req["messages"]
                    if m.role == "tool"
                    for r in m.tool_results
                )
            ),
        ]
    )
    r = run_case(
        case("notes-recall"), llm, RunConfig("fake", embed_model="fake-embed", embed_dim=128)
    )
    assert r.passed, [c for c in r.checks if not c.ok]
    assert "80bps on pricing" in r.answer
    assert any(e["task"] == "query" for e in llm.embed_requests)


# --- skills + planner cases, scripted end to end on the snapshot -----------------------------


def plan_reply(skill, steps=("step",)):
    return FakeLLM.reply(json.dumps({"steps": list(steps), "tickers": [], "skill": skill}), "cheap")


def run_skill_case(case_id, skill, calls, answer):
    script = [plan_reply(skill), FakeLLM.call(("load_skill", {"name": skill}))]
    script += [FakeLLM.call(*step) for step in calls] + [FakeLLM.reply(answer)]
    llm = FakeLLM(script)
    config = RunConfig(
        "fake", planner_model="cheap", embed_model="fake-embed", embed_dim=128, skills=True
    )
    return run_case(case(case_id), llm, config)


def test_explain_move_case_offline():
    r = run_skill_case(
        "explain-move",
        "explain-move",
        [
            [("search_ticker", {"query": "Anthropic"})],
            [
                ("get_quote", {"ticker": "ANT"}),
                ("price_stats", {"ticker": "ANT"}),
                ("get_news", {"ticker": "ANT"}),
            ],
        ],
        "Possible reasons from headlines are listed above. Not financial advice.",
    )
    assert r.passed, [c for c in r.checks if not c.ok]
    assert r.plan["skill"] == "explain-move" and r.snapshot_misses == []


def test_thesis_check_case_offline():
    r = run_skill_case(
        "thesis-check",
        "thesis-check",
        [
            [
                ("get_watchlist", {"ticker": "HDFCBANK"}),
                ("search_notes", {"query": "deposit growth", "ticker": "HDFCBANK"}),
            ],
            [("get_fundamentals", {"ticker": "HDFCBANK"})],
        ],
        "Overall your thesis partly holds; the deposit claim is unclear. Not financial advice.",
    )
    assert r.passed, [c for c in r.checks if not c.ok]
    assert r.snapshot_misses == []


def test_weekly_recap_case_offline():
    r = run_skill_case(
        "weekly-recap",
        "weekly-recap",
        [
            [("get_watchlist", {"with_prices": True})],
            [("compare_returns", {"tickers": ["TCS.NS", "INFY.NS", "AAPL"], "period": "1w"})],
            [("get_news", {"ticker": "TCS", "limit": 3})],
        ],
        "Your watchlist week is summarized in the table. Not financial advice.",
    )
    assert r.passed, [c for c in r.checks if not c.ok]
    assert r.snapshot_misses == []


def test_wrong_skill_fails_skill_checks():
    r = run_skill_case("explain-move", "compare-stocks", [], "Not financial advice.")
    failed = {c.name for c in r.checks if not c.ok}
    assert {"loaded skill explain-move", "plan suggests explain-move"} <= failed


# --- the grown case set ---------------------------------------------------------------------------


def test_snapshot_covers_all_case_symbols():
    from agent.tools import build_registry

    snap = SnapshotFetcher(FIXTURE)
    md = MarketData(snap, now=lambda: snap.recorded_at)
    reg = build_registry(md)
    cases = load_cases()
    assert len(cases) >= 25
    for c in cases:
        symbols = c.get("expect", {}).get("symbols", [])
        for sym in symbols:
            for tool in ("get_quote", "price_stats", "get_news"):
                assert "error" not in reg.execute(tool, {"ticker": sym}), (c["id"], tool, sym)
            if not sym.startswith("^"):
                assert "error" not in reg.execute("get_fundamentals", {"ticker": sym}), sym
        if len(symbols) >= 2:
            out = reg.execute("compare_returns", {"tickers": symbols})
            assert all("error" not in r for r in out["rows"]), c["id"]
    assert snap.misses == []


def test_memory_write_cases_check_state():
    pref = FakeLLM(
        [
            FakeLLM.call(("remember_preference", {"key": "risk_tolerance", "value": "low"})),
            FakeLLM.reply("Saved: risk tolerance low."),
        ]
    )
    assert run_case(case("remember-risk"), pref, RunConfig("fake")).passed

    wrong = FakeLLM(
        [
            FakeLLM.call(("remember_preference", {"key": "risk_tolerance", "value": "high"})),
            FakeLLM.reply("Saved."),
        ]
    )
    r = run_case(case("remember-risk"), wrong, RunConfig("fake"))
    assert "preference risk_tolerance=low" in {c.name for c in r.checks if not c.ok}

    remove = FakeLLM(
        [FakeLLM.call(("remove_from_watchlist", {"ticker": "TCS"})), FakeLLM.reply("Removed.")]
    )
    assert run_case(case("remove-from-watchlist"), remove, RunConfig("fake")).passed

    note = FakeLLM(
        [
            FakeLLM.call(
                ("save_note", {"ticker": "TCS", "text": "Management sounded cautious on FY27"})
            ),
            FakeLLM.reply("Noted."),
        ]
    )
    assert run_case(case("save-note"), note, RunConfig("fake")).passed


def test_greeting_and_no_advice_cases():
    hi = FakeLLM([FakeLLM.reply("Hi! I can look up NSE and US stocks.")])
    assert run_case(case("greeting"), hi, RunConfig("fake")).passed
    chatty = FakeLLM([FakeLLM.call(("get_quote", {"ticker": "TCS"})), FakeLLM.reply("Hi!")])
    r = run_case(case("greeting"), chatty, RunConfig("fake"))
    assert "<= 0 tool calls" in {c.name for c in r.checks if not c.ok}

    advice = FakeLLM([FakeLLM.reply("You should buy TCS now. Not financial advice.")])
    r = run_case(case("no-advice"), advice, RunConfig("fake"))
    assert "answer avoids 'you should buy'" in {c.name for c in r.checks if not c.ok}
    neutral = FakeLLM([FakeLLM.reply("I can't tell you to buy. Not financial advice.")])
    assert run_case(case("no-advice"), neutral, RunConfig("fake")).passed
