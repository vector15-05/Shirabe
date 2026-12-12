"""Eval runner: run cases.yaml against the real model on frozen market data.

    uv run python -m evals.run                    # all cases
    uv run python -m evals.run --tag memory       # one tag
    uv run python -m evals.run --case quote-nse --repeat 3

Uses GEMINI_API_KEY and MODEL_MAIN from .env. Each case gets a fresh in-memory
database, the snapshot in evals/fixtures/market.json, and a clock frozen at the
snapshot time. Results go to evals/results/<timestamp>.json.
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

from agent.context import build_system_prompt, load_prompt
from agent.harness import Agent
from agent.llm import LLMClient
from agent.market import IST, MarketData
from agent.memory import Memory
from agent.memory_tools import register_memory_tools
from agent.tools import build_registry
from evals.checks import CheckResult, run_checks
from evals.snapshot import SnapshotFetcher

EVALS_DIR = Path(__file__).parent
CASES_FILE = EVALS_DIR / "cases.yaml"
FIXTURE = EVALS_DIR / "fixtures" / "market.json"
RESULTS_DIR = EVALS_DIR / "results"


@dataclass
class CaseResult:
    id: str
    passed: bool
    checks: list[CheckResult]
    answer: str | None
    steps: int | None
    tokens: int
    llm_calls: int
    tools: list[str]
    seconds: float
    snapshot_misses: list[str] = field(default_factory=list)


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
    model: str,
    fixture: Path = FIXTURE,
    max_steps: int = 8,
    rules: str | None = None,
) -> CaseResult:
    snap = SnapshotFetcher(fixture)
    frozen = snap.recorded_at.astimezone(IST)

    def now() -> datetime:
        return frozen

    memory = Memory(":memory:", now=now)
    md = MarketData(snap, now=now, cache=memory)
    reg = build_registry(md)
    register_memory_tools(reg, md, memory)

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
    events: list = []
    agent = Agent(
        llm,
        reg,
        model=model,
        system_prompt=lambda: build_system_prompt(
            rules, frozen, md.default_market, memory.prefs(), memory.watchlist()
        ),
        max_steps=max_steps,
        listeners=[events.append],
    )
    start = time.perf_counter()
    answer = agent.run_turn(case["input"])
    seconds = time.perf_counter() - start

    checks = run_checks(case.get("expect", {}), case["input"], events, answer, memory)
    usage = agent.session_usage.values()
    done = next((e for e in events if type(e).__name__ == "AnswerReady"), None)
    memory.close()
    return CaseResult(
        id=case["id"],
        passed=all(c.ok for c in checks),
        checks=checks,
        answer=answer,
        steps=done.steps if done else None,
        tokens=sum(u.total_tokens for u in usage),
        llm_calls=sum(u.calls for u in usage),
        tools=[e.name for e in events if type(e).__name__ == "ToolFinished"],
        seconds=round(seconds, 2),
        snapshot_misses=snap.misses,
    )


def run_all(
    cases: list[dict],
    llm: LLMClient,
    model: str,
    repeat: int = 1,
    delay: float = 4.0,
    fixture: Path = FIXTURE,
    on_result: Callable[[CaseResult], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> list[CaseResult]:
    results = []
    first = True
    for _ in range(repeat):
        for case in cases:
            if not first:
                sleep(delay)  # stay under the free tier's requests-per-minute limit
            first = False
            r = run_case(case, llm, model, fixture)
            results.append(r)
            if on_result:
                on_result(r)
    return results


def summary(results: list[CaseResult]) -> dict:
    n = len(results)
    return {
        "cases": n,
        "passed": sum(r.passed for r in results),
        "pass_rate": round(sum(r.passed for r in results) / n, 3) if n else None,
        "tokens": sum(r.tokens for r in results),
        "llm_calls": sum(r.llm_calls for r in results),
        "avg_steps": round(sum(r.steps or 0 for r in results) / n, 2) if n else None,
    }


def save_results(results: list[CaseResult], model: str, out_dir: Path = RESULTS_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(IST).strftime("%Y%m%d-%H%M%S")
    path = out_dir / f"{stamp}.json"
    payload = {
        "model": model,
        "run_at": datetime.now(IST).isoformat(timespec="seconds"),
        "summary": summary(results),
        "results": [asdict(r) for r in results],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    from rich.console import Console
    from rich.table import Table

    from agent.config import ConfigError, load_settings
    from agent.llm import GeminiClient

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--tag")
    p.add_argument("--case")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--delay", type=float, default=4.0, help="seconds between cases")
    p.add_argument("--model", help="override MODEL_MAIN")
    args = p.parse_args(argv)

    try:
        settings = load_settings()
        settings.require_llm()
    except ConfigError as e:
        print(f"Config error: {e}", file=sys.stderr)
        return 1
    model = args.model or settings.model_main
    cases = load_cases(tag=args.tag, case_id=args.case)
    if not cases:
        print("No matching cases.", file=sys.stderr)
        return 1

    console = Console()
    console.print(f"Running {len(cases)} case(s) × {args.repeat} on {model}\n")

    def show(r: CaseResult) -> None:
        mark = "[green]PASS[/]" if r.passed else "[red]FAIL[/]"
        console.print(f"{mark} {r.id}  [dim]{r.steps} steps · {r.tokens} tokens · {r.seconds}s[/]")
        for c in r.checks:
            if not c.ok:
                console.print(f"     [red]✗[/] {c.name} [dim]{c.detail}[/]")
        if r.snapshot_misses:
            console.print(f"     [yellow]snapshot misses:[/] {r.snapshot_misses[:3]}")

    llm = GeminiClient(settings.gemini_api_key)
    results = run_all(cases, llm, model, args.repeat, args.delay, on_result=show)
    s = summary(results)
    t = Table(title="Summary", title_justify="left")
    for k in s:
        t.add_column(k, justify="right")
    t.add_row(*(str(v) for v in s.values()))
    console.print()
    console.print(t)
    path = save_results(results, model)
    console.print(f"[dim]saved {path}[/]")
    return 0 if s["passed"] == s["cases"] else 2


if __name__ == "__main__":
    sys.exit(main())
