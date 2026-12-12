from types import SimpleNamespace

import pytest
from rich.console import Console

from agent.context import Budgets
from agent.llm import FakeLLM, RateLimitError
from evals import ablation
from evals.run import RunConfig, load_cases, run_case

BASE = RunConfig("flash", planner_model="lite", embed_model="embed", skills=True, budgets=Budgets())
SETTINGS = SimpleNamespace(model_cheap="lite")


def case(case_id):
    return next(c for c in load_cases() if c["id"] == case_id)


# --- switches ---------------------------------------------------------------------------------


def test_parse_names():
    assert ablation.parse_names("all") == list(ablation.ABLATIONS)
    assert ablation.parse_names(" planner, rag ,planner") == ["planner", "rag"]
    with pytest.raises(ValueError, match="unknown ablation"):
        ablation.parse_names("planner,vibes")
    with pytest.raises(ValueError):
        ablation.parse_names(",")


@pytest.mark.parametrize(
    "name, check",
    [
        ("planner", lambda c: c.planner_model is None and c.embed_model == "embed"),
        ("rag", lambda c: c.embed_model is None and c.planner_model == "lite"),
        ("skills", lambda c: c.skills is False),
        ("memory", lambda c: c.memory_context is False),
        ("context", lambda c: c.budgets.total == 3500 and c.budgets.watchlist == 1250),
        ("steps", lambda c: c.max_steps == 4),
        ("model", lambda c: c.model == "lite"),
    ],
)
def test_each_variant_changes_one_thing(name, check):
    v = ablation.variant(BASE, name, SETTINGS)
    assert v.name == name and check(v)
    changed = {k for k, val in v.describe().items() if BASE.describe()[k] != val} - {"name"}
    assert len(changed) == 1, changed


def test_model_variant_needs_a_cheap_model():
    with pytest.raises(ValueError, match="MODEL_CHEAP"):
        ablation.variant(RunConfig("flash"), "model", SimpleNamespace(model_cheap=""))


def test_estimate_requests():
    variants = [BASE, ablation.variant(BASE, "planner", SETTINGS)]
    assert ablation.estimate_requests(10, variants) == 10 * ((3 + 1 + 1) + (3 + 0 + 1))


def test_memory_variant_removes_profile_and_watchlist_from_prompt():
    llm = FakeLLM([FakeLLM.reply("ok"), FakeLLM.reply("ok")])
    full = RunConfig("fake")
    run_case(case("no-unwanted-writes"), llm, full)
    run_case(case("no-unwanted-writes"), llm, ablation.variant(full, "memory"))
    with_mem, without = (r["system"] for r in llm.requests)
    assert "Watchlist (1)" in with_mem and "User profile" in with_mem
    assert "Watchlist" not in without and "User profile" not in without


# --- running and comparing --------------------------------------------------------------------


def run_two_variants(script):
    cases = [case("unknown-ticker"), case("quote-nse")]
    base = RunConfig("fake")
    variants = [base, ablation.variant(base, "steps")]
    seen = []
    runs = ablation.run_ablation(
        cases,
        FakeLLM(script),
        variants,
        sleep=lambda _: None,
        on_result=lambda v, r: seen.append((v.name, r.id, r.status)),
    )
    return runs, seen


def test_run_ablation_compare_and_report(tmp_path):
    script = [
        # baseline: both pass
        FakeLLM.reply("I couldn't find XYZQ."),
        FakeLLM.call(("get_quote", {"ticker": "TCS"})),
        lambda req: FakeLLM.reply(
            "TCS is at ₹"
            + str(
                next(
                    r.content["price"]
                    for m in req["messages"]
                    if m.role == "tool"
                    for r in m.tool_results
                )
            )  # fmt: skip
        ),
        # steps variant: second case fails (answers without a tool)
        FakeLLM.reply("I couldn't find XYZQ."),
        FakeLLM.reply("TCS: no data"),
    ]
    runs, seen = run_two_variants(script)
    assert list(runs) == ["baseline", "steps"]
    assert seen == [
        ("baseline", "unknown-ticker", "pass"),
        ("baseline", "quote-nse", "pass"),
        ("steps", "unknown-ticker", "pass"),
        ("steps", "quote-nse", "fail"),
    ]
    rows = ablation.compare(runs)
    base, steps = rows
    assert base["pass_rate"] == 1.0 and base["d_pass_rate"] is None
    assert steps["pass_rate"] == 0.5 and steps["d_pass_rate"] == -0.5
    assert steps["d_tokens"] < 0  # fewer calls, fewer tokens
    assert steps["what"].startswith("step cap 4")

    console = Console(record=True, width=160, force_terminal=False)
    console.print(ablation.comparison_table(rows))
    console.print(ablation.case_matrix(runs))
    out = console.export_text()
    assert "-50 pp" in out and "FAIL" in out and "PASS" in out

    md = ablation.to_markdown(runs, rows)
    assert "| steps | step cap 4 instead of 8 (Harness) | 1/2 | 50% | -50 pp |" in md
    assert "| quote-nse | PASS | FAIL |" in md
    md_path, json_path = ablation.save(runs, rows, tmp_path)
    assert md_path.read_text() == md and json_path.exists()


def test_quota_exhaustion_skips_remaining_variants():
    runs, _ = run_two_variants([RateLimitError("daily", scope="day")])
    base_results = runs["baseline"][1]
    assert [r.status for r in base_results] == ["error", "not_run"]
    assert [r.status for r in runs["steps"][1]] == ["not_run", "not_run"]
    rows = ablation.compare(runs)
    assert rows[1]["passed"] == "-" and rows[1]["errors"] == 2


def test_repeats_show_pass_counts():
    cases = [case("unknown-ticker")]
    runs = ablation.run_ablation(
        cases,
        FakeLLM([FakeLLM.reply("couldn't find it"), FakeLLM.reply("XYZQ is ₹5")]),
        [RunConfig("fake")],
        repeat=2,
        sleep=lambda _: None,
    )
    _, cells = ablation._matrix(runs)
    assert cells["unknown-ticker"]["baseline"] == "1/2"
