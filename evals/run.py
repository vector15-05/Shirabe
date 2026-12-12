"""Eval runner: run cases.yaml against the real model on frozen market data.

    uv run python -m evals.run                    # all cases
    uv run python -m evals.run --tag memory       # one tag
    uv run python -m evals.run --case quote-nse --repeat 3
    uv run python -m evals.run --tag skills --ablate planner,skills
    uv run python -m evals.run --ablate all --yes # every concept switched off in turn

Uses GEMINI_API_KEY and the MODEL_* names from .env. Each case gets a fresh
in-memory database, the snapshot in evals/fixtures/market.json, and a clock
frozen at the snapshot time. Results go to evals/results/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import yaml

from agent.context import Budgets, ContextBuilder, load_prompt
from agent.harness import Agent
from agent.llm import LLMClient
from agent.market import IST, MarketData
from agent.memory import Memory
from agent.memory_tools import register_memory_tools
from agent.planner import Planner
from agent.rag import NotesIndex
from agent.skills import SkillLibrary, register_skill_tool
from agent.tools import build_registry
from evals.checks import CheckResult, run_checks
from evals.snapshot import SnapshotFetcher

EVALS_DIR = Path(__file__).parent
CASES_FILE = EVALS_DIR / "cases.yaml"
FIXTURE = EVALS_DIR / "fixtures" / "market.json"
RESULTS_DIR = EVALS_DIR / "results"


@dataclass
class CaseResult:
    """status: "pass", "fail" (the agent got it wrong), "error" (the LLM call failed,
    e.g. rate limit: says nothing about the agent) or "not_run" (run stopped early)."""

    id: str
    status: str
    checks: list[CheckResult]
    answer: str | None
    steps: int | None
    tokens: int
    llm_calls: int
    tools: list[str]
    seconds: float
    snapshot_misses: list[str] = field(default_factory=list)
    plan: dict | None = None
    prompt_chars: int | None = None
    error: str | None = None
    quota_exhausted: bool = False

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def not_run(case_id: str, reason: str) -> CaseResult:
    return CaseResult(case_id, "not_run", [], None, None, 0, 0, [], 0.0, error=reason)


@dataclass(frozen=True)
class RunConfig:
    """Everything that varies between eval runs (and between ablation variants)."""

    model: str
    planner_model: str | None = None  # None: no planning step
    embed_model: str | None = None  # None: notes search falls back to keywords
    embed_dim: int = 768
    skills: bool = False
    memory_context: bool = True  # profile + watchlist summary in the system prompt
    budgets: Budgets = field(default_factory=Budgets)
    max_steps: int = 8
    name: str = "baseline"

    def describe(self) -> dict:
        return {
            "name": self.name,
            "model": self.model,
            "planner": self.planner_model,
            "rag": self.embed_model,
            "skills": self.skills,
            "memory_context": self.memory_context,
            "prompt_budget": self.budgets.total,
            "max_steps": self.max_steps,
        }


def load_cases(path: Path = CASES_FILE, tag: str | None = None, case_id: str | None = None):
    cases = yaml.safe_load(path.read_text(encoding="utf-8"))
    if tag:
        cases = [c for c in cases if tag in c.get("tags", [])]
    if case_id:
        cases = [c for c in cases if c["id"] == case_id]
    return cases


def run_case(
    case: dict,
    llm: LLMClient,
    config: RunConfig,
    fixture: Path = FIXTURE,
    rules: str | None = None,
) -> CaseResult:
    snap = SnapshotFetcher(fixture)
    frozen = snap.recorded_at.astimezone(IST)

    def now() -> datetime:
        return frozen

    memory = Memory(":memory:", now=now)
    md = MarketData(snap, now=now, cache=memory)
    reg = build_registry(md)
    index = (
        NotesIndex(memory, llm, config.embed_model, config.embed_dim)
        if config.embed_model
        else None
    )
    register_memory_tools(reg, md, memory, index)
    skills = SkillLibrary() if config.skills else None
    if skills is not None:
        register_skill_tool(reg, skills)

    setup = case.get("setup", {})
    for key, value in setup.get("prefs", {}).items():
        memory.set_pref(key, value)
        if key == "default_market":
            md.default_market = value
    for w in setup.get("watchlist", []):
        inst = md.resolve(w["ticker"])
        memory.upsert_watch(
            inst.symbol, inst.market, inst.exchange, inst.currency, md.name(inst), w.get("thesis")
        )
    for n in setup.get("notes", []):
        symbol = md.resolve(n["ticker"]).symbol if n.get("ticker") else None
        memory.add_note(n["text"], symbol=symbol)

    rules = rules if rules is not None else load_prompt("rules.md")
    planner = None
    if config.planner_model:
        planner = Planner(
            llm,
            config.planner_model,
            load_prompt("planner.md"),
            tool_names=reg.names(),
            skill_index=skills.descriptions() if skills else {},
            watchlist_symbols=lambda: [e["symbol"] for e in memory.watchlist()],
        )
    events: list = []
    agent = Agent(
        llm,
        reg,
        model=config.model,
        system_prompt=ContextBuilder(
            rules,
            now=now,
            default_market=lambda: md.default_market,
            prefs=memory.prefs if config.memory_context else None,
            watchlist=memory.watchlist if config.memory_context else None,
            skills=skills.descriptions if skills else None,
            budgets=config.budgets,
        ),
        max_steps=config.max_steps,
        listeners=[events.append],
        planner=planner,
    )
    start = time.perf_counter()
    answer = agent.run_turn(case["input"])
    seconds = time.perf_counter() - start

    checks = run_checks(case.get("expect", {}), case["input"], events, answer, memory)
    usage = agent.session_usage.values()
    done = next((e for e in events if type(e).__name__ == "AnswerReady"), None)
    err = next((e for e in events if type(e).__name__ == "Error"), None)
    memory.close()
    checks_ok = all(c.ok for c in checks)
    status = "error" if err is not None else ("pass" if checks_ok else "fail")
    return CaseResult(
        id=case["id"],
        status=status,
        checks=checks,
        answer=answer,
        steps=done.steps if done else None,
        tokens=sum(u.total_tokens for u in usage),
        llm_calls=sum(u.calls for u in usage),
        tools=[e.name for e in events if type(e).__name__ == "ToolFinished"],
        seconds=round(seconds, 2),
        snapshot_misses=snap.misses,
        error=err.message if err else None,
        quota_exhausted=bool(err and err.quota_exhausted),
        plan=next((e.plan for e in events if type(e).__name__ == "PlanCreated"), None),
        prompt_chars=next((e.chars for e in events if type(e).__name__ == "PromptBuilt"), None),
    )


def run_all(
    cases: list[dict],
    llm: LLMClient,
    config: RunConfig,
    repeat: int = 1,
    delay: float = 4.0,
    fixture: Path = FIXTURE,
    on_result: Callable[[CaseResult], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> list[CaseResult]:
    results: list[CaseResult] = []
    queue = [c for _ in range(repeat) for c in cases]
    for i, case in enumerate(queue):
        if i:
            sleep(delay)  # spread requests out for the free tier's per-minute limit
        r = run_case(case, llm, config, fixture)
        results.append(r)
        if on_result:
            on_result(r)
        if r.quota_exhausted:
            # every later case would fail the same way; don't burn time or report them as fails
            for rest in queue[i + 1 :]:
                skipped = not_run(rest["id"], "daily quota exhausted")
                results.append(skipped)
                if on_result:
                    on_result(skipped)
            break
    return results


def summary(results: list[CaseResult]) -> dict:
    """pass_rate counts only cases the model actually answered or got wrong (pass+fail);
    errors and cases not run say nothing about the agent."""
    count = {k: sum(r.status == k for r in results) for k in ("pass", "fail", "error", "not_run")}
    judged = count["pass"] + count["fail"]
    answered = [r for r in results if r.steps is not None]
    prompted = [r for r in results if r.prompt_chars]
    return {
        "cases": len(results),
        "passed": count["pass"],
        "failed": count["fail"],
        "errors": count["error"],
        "not_run": count["not_run"],
        "pass_rate": round(count["pass"] / judged, 3) if judged else None,
        "tokens": sum(r.tokens for r in results),
        "llm_calls": sum(r.llm_calls for r in results),
        "avg_steps": (
            round(sum(r.steps for r in answered) / len(answered), 2) if answered else None
        ),
        "avg_prompt_chars": (
            round(sum(r.prompt_chars for r in prompted) / len(prompted)) if prompted else None
        ),
    }


def base_config(settings, model: str | None = None) -> RunConfig:
    """The full agent as configured in .env."""
    return RunConfig(
        model=model or settings.model_main,
        planner_model=settings.model_cheap if settings.planner_enabled else None,
        embed_model=settings.model_embed if settings.rag_enabled else None,
        embed_dim=settings.embed_dim,
        skills=settings.skills_enabled,
        budgets=Budgets(total=settings.system_prompt_max_chars),
        max_steps=settings.max_steps,
    )


def save_results(results: list[CaseResult], config: RunConfig, out_dir: Path = RESULTS_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(IST).strftime("%Y%m%d-%H%M%S")
    path = out_dir / f"{stamp}.json"
    payload = {
        "config": config.describe(),
        "run_at": datetime.now(IST).isoformat(timespec="seconds"),
        "summary": summary(results),
        "results": [asdict(r) for r in results],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


MARKS = {
    "pass": "[green]PASS [/]",
    "fail": "[red]FAIL [/]",
    "error": "[yellow]ERROR[/]",
    "not_run": "[dim]SKIP [/]",
}


def show_result(console, r: CaseResult, prefix: str = "") -> None:
    if r.status == "not_run":
        console.print(f"{prefix}{MARKS['not_run']} {r.id}  [dim]{r.error}[/]")
        return
    console.print(
        f"{prefix}{MARKS[r.status]} {r.id}  [dim]{r.steps} steps · {r.tokens} tokens · "
        f"{r.seconds}s[/]"
    )
    if r.status == "error":
        console.print(f"     [yellow]{r.error}[/]")
        return
    for c in r.checks:
        if not c.ok:
            console.print(f"     [red]✗[/] {c.name} [dim]{c.detail}[/]")
    if r.snapshot_misses:
        console.print(f"     [yellow]snapshot misses:[/] {r.snapshot_misses[:3]}")


def main(argv: list[str] | None = None) -> int:
    from rich.console import Console
    from rich.table import Table

    from agent.config import ConfigError, load_settings
    from agent.llm import GeminiClient
    from evals import ablation

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--tag")
    p.add_argument("--case")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--delay", type=float, default=4.0, help="seconds between cases")
    p.add_argument("--model", help="override MODEL_MAIN")
    p.add_argument(
        "--ablate",
        help="comma-separated switches, or 'all': " + ", ".join(ablation.ABLATIONS),
    )
    p.add_argument("--yes", action="store_true", help="skip the request-count confirmation")
    args = p.parse_args(argv)

    try:
        settings = load_settings()
        settings.require_llm()
    except ConfigError as e:
        print(f"Config error: {e}", file=sys.stderr)
        return 1
    cases = load_cases(tag=args.tag, case_id=args.case)
    if not cases:
        print("No matching cases.", file=sys.stderr)
        return 1
    try:
        names = ablation.parse_names(args.ablate) if args.ablate else []
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 1

    console = Console()
    base = base_config(settings, args.model)
    llm = GeminiClient(settings.gemini_api_key, max_rpm=settings.llm_max_rpm)

    if names:
        variants = [base] + [ablation.variant(base, n, settings) for n in names]
        estimate = ablation.estimate_requests(len(cases) * args.repeat, variants)
        console.print(
            f"Ablation: {len(cases)} case(s) × {args.repeat} × {len(variants)} variants "
            f"({', '.join(v.name for v in variants)}) ≈ {estimate} requests"
        )
        if estimate > ablation.CONFIRM_ABOVE and not args.yes:
            console.print("[yellow]That's a lot for the free tier. Rerun with --yes, or narrow "
                          "it with --tag / --case / fewer switches.[/]")  # fmt: skip
            return 1
        runs = ablation.run_ablation(
            cases,
            llm,
            variants,
            repeat=args.repeat,
            delay=args.delay,
            on_result=lambda v, r: show_result(console, r, prefix=f"[dim]{v.name:>9}[/] "),
        )
        rows = ablation.compare(runs)
        console.print()
        console.print(ablation.comparison_table(rows))
        console.print(ablation.case_matrix(runs))
        md_path, json_path = ablation.save(runs, rows)
        console.print(f"[dim]saved {md_path} and {json_path}[/]")
        return 0

    console.print(f"Running {len(cases)} case(s) × {args.repeat} on {base.model}\n")
    results = run_all(
        cases, llm, base, args.repeat, args.delay, on_result=lambda r: show_result(console, r)
    )
    s = summary(results)
    t = Table(title="Summary", title_justify="left")
    for k in s:
        t.add_column(k, justify="right")
    t.add_row(*(str(v) for v in s.values()))
    console.print()
    console.print(t)
    path = save_results(results, base)
    console.print(f"[dim]saved {path}[/]")
    if s["errors"] or s["not_run"]:
        console.print("[yellow]Some cases didn't run to completion; rerun them later.[/]")
        return 3
    return 0 if s["failed"] == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
