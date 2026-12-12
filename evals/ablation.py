"""Ablations: what does each concept buy?

Runs the same eval cases on the full agent ("baseline") and on variants with
one concept switched off or reduced, then compares pass rate, tokens, LLM calls,
steps and prompt size. Used via `uv run python -m evals.run --ablate ...`.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, fields, replace
from datetime import datetime
from pathlib import Path

from agent.context import Budgets
from agent.llm import LLMClient
from agent.market import IST
from evals.run import (
    FIXTURE,
    RESULTS_DIR,
    CaseResult,
    RunConfig,
    not_run,
    run_all,
    summary,
)

ABLATIONS: dict[str, str] = {
    "planner": "no planning step (Planning & Reasoning)",
    "rag": "notes search by keywords, no embeddings (RAG)",
    "skills": "no skill index or load_skill (Skill System)",
    "memory": "no profile/watchlist in the system prompt (Memory)",
    "context": "system prompt budgets halved (Context Engineering)",
    "steps": "step cap 4 instead of 8 (Harness)",
    "model": "MODEL_CHEAP as the main model (cost vs quality)",
}
CONFIRM_ABOVE = 60  # requests; above this the CLI wants --yes


def parse_names(raw: str) -> list[str]:
    names = list(ABLATIONS) if raw.strip() == "all" else [n.strip() for n in raw.split(",")]
    names = [n for n in names if n]
    unknown = [n for n in names if n not in ABLATIONS]
    if unknown or not names:
        raise ValueError(f"unknown ablation(s) {unknown}; choose from {list(ABLATIONS)} or 'all'")
    return list(dict.fromkeys(names))


def scale_budgets(b: Budgets, factor: float) -> Budgets:
    return Budgets(**{f.name: max(1, int(getattr(b, f.name) * factor)) for f in fields(b)})


def variant(base: RunConfig, name: str, settings=None) -> RunConfig:
    """The base config with one concept switched off or reduced."""
    if name == "planner":
        return replace(base, name=name, planner_model=None)
    if name == "rag":
        return replace(base, name=name, embed_model=None)
    if name == "skills":
        return replace(base, name=name, skills=False)
    if name == "memory":
        return replace(base, name=name, memory_context=False)
    if name == "context":
        return replace(base, name=name, budgets=scale_budgets(base.budgets, 0.5))
    if name == "steps":
        return replace(base, name=name, max_steps=4)
    if name == "model":
        cheap = getattr(settings, "model_cheap", None) or base.planner_model
        if not cheap:
            raise ValueError("the 'model' ablation needs MODEL_CHEAP")
        return replace(base, name=name, model=cheap)
    raise ValueError(f"unknown ablation {name!r}")


def estimate_requests(case_runs: int, variants: list[RunConfig]) -> int:
    """Rough request count: ~3 main-model calls per case, +1 planner, +1 embedding
    batch when RAG is on (queries/new notes)."""
    per_case = [3 + (1 if v.planner_model else 0) + (1 if v.embed_model else 0) for v in variants]
    return case_runs * sum(per_case)


Runs = dict[str, tuple[RunConfig, list[CaseResult]]]


def run_ablation(
    cases: list[dict],
    llm: LLMClient,
    variants: list[RunConfig],
    repeat: int = 1,
    delay: float = 4.0,
    fixture: Path = FIXTURE,
    on_result: Callable[[RunConfig, CaseResult], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> Runs:
    runs: Runs = {}
    exhausted = False
    for i, v in enumerate(variants):
        if exhausted:
            skipped = [
                not_run(c["id"], "daily quota exhausted") for _ in range(repeat) for c in cases
            ]
            runs[v.name] = (v, skipped)
            continue
        if i:
            sleep(delay)

        def report(r: CaseResult, v: RunConfig = v) -> None:
            if on_result:
                on_result(v, r)

        results = run_all(cases, llm, v, repeat, delay, fixture, on_result=report, sleep=sleep)
        runs[v.name] = (v, results)
        exhausted = any(r.quota_exhausted for r in results)
    return runs


def compare(runs: Runs) -> list[dict]:
    """One row per variant: summary metrics plus deltas against the first (baseline)."""
    rows = []
    base: dict | None = None
    for name, (_config, results) in runs.items():
        s = summary(results)
        judged = s["passed"] + s["failed"]
        row = {
            "variant": name,
            "what": ABLATIONS.get(name, "full agent"),
            "passed": f"{s['passed']}/{judged}" if judged else "-",
            "pass_rate": s["pass_rate"],
            "errors": s["errors"] + s["not_run"],
            "tokens_per_case": round(s["tokens"] / judged) if judged else None,
            "llm_calls_per_case": round(s["llm_calls"] / judged, 2) if judged else None,
            "avg_steps": s["avg_steps"],
            "avg_prompt_chars": s["avg_prompt_chars"],
        }
        if base is None:
            base = row
            row["d_pass_rate"] = row["d_tokens"] = None
        else:
            row["d_pass_rate"] = _diff(row["pass_rate"], base["pass_rate"], 3)
            row["d_tokens"] = _pct(row["tokens_per_case"], base["tokens_per_case"])
        rows.append(row)
    return rows


def _diff(a, b, digits):
    return None if a is None or b is None else round(a - b, digits)


def _pct(a, b):
    return None if a is None or not b else round((a - b) / b * 100, 1)


# --- presentation ----------------------------------------------------------------------------


def _fmt_delta_pp(d: float | None) -> str:
    return "" if d is None else f"{d * 100:+.0f} pp"


def _fmt_delta_pct(d: float | None) -> str:
    return "" if d is None else f"{d:+.0f}%"


def comparison_table(rows: list[dict]):
    from rich.table import Table

    t = Table(title="Ablations vs baseline", title_justify="left")
    cols = ["variant", "passed", "pass rate", "Δ pass", "tokens/case", "Δ tokens",
            "calls/case", "steps", "prompt chars", "errors"]  # fmt: skip
    for c in cols:
        t.add_column(c, justify="left" if c == "variant" else "right")
    for r in rows:
        rate = "" if r["pass_rate"] is None else f"{r['pass_rate'] * 100:.0f}%"
        t.add_row(
            r["variant"],
            r["passed"],
            rate,
            _fmt_delta_pp(r["d_pass_rate"]),
            "" if r["tokens_per_case"] is None else f"{r['tokens_per_case']:,}",
            _fmt_delta_pct(r["d_tokens"]),
            "" if r["llm_calls_per_case"] is None else str(r["llm_calls_per_case"]),
            "" if r["avg_steps"] is None else str(r["avg_steps"]),
            "" if r["avg_prompt_chars"] is None else f"{r['avg_prompt_chars']:,}",
            str(r["errors"]) if r["errors"] else "",
        )
    return t


def _matrix(runs: Runs) -> tuple[list[str], dict[str, dict[str, str]]]:
    """case id -> variant -> 'PASS' / 'FAIL' / 'ERR' / '-' (or 'n/m' passes with repeats)."""
    case_ids: list[str] = []
    cells: dict[str, dict[str, str]] = {}
    for name, (_, results) in runs.items():
        by_case: dict[str, list[CaseResult]] = {}
        for r in results:
            by_case.setdefault(r.id, []).append(r)
            if r.id not in case_ids:
                case_ids.append(r.id)
        for cid, rs in by_case.items():
            judged = [r for r in rs if r.status in ("pass", "fail")]
            if len(rs) > 1 and judged:
                cell = f"{sum(r.passed for r in judged)}/{len(judged)}"
            elif not judged:
                cell = "ERR" if any(r.status == "error" for r in rs) else "-"
            else:
                cell = "PASS" if judged[0].passed else "FAIL"
            cells.setdefault(cid, {})[name] = cell
    return case_ids, cells


def case_matrix(runs: Runs):
    from rich.table import Table

    case_ids, cells = _matrix(runs)
    t = Table(title="Per case", title_justify="left")
    t.add_column("case")
    for name in runs:
        t.add_column(name, justify="center")
    color = {"PASS": "green", "FAIL": "red", "ERR": "yellow"}
    for cid in case_ids:
        row = [cid]
        for name in runs:
            cell = cells[cid].get(name, "-")
            row.append(f"[{color[cell]}]{cell}[/]" if cell in color else cell)
        t.add_row(*row)
    return t


def to_markdown(runs: Runs, rows: list[dict]) -> str:
    base_config = next(iter(runs.values()))[0]
    lines = [
        f"# Ablation results ({datetime.now(IST).strftime('%Y-%m-%d')})",
        "",
        f"Main model `{base_config.model}`, planner `{base_config.planner_model}`, "
        f"embeddings `{base_config.embed_model}`. Frozen market snapshot; pass rate counts "
        "only cases that ran to an answer.",
        "",
        "| Variant | What's off | Passed | Pass rate | Δ pass | Tokens/case | Δ tokens | "
        "Calls/case | Steps | Prompt chars |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        rate = "" if r["pass_rate"] is None else f"{r['pass_rate'] * 100:.0f}%"
        lines.append(
            f"| {r['variant']} | {r['what']} | {r['passed']} | {rate} | "
            f"{_fmt_delta_pp(r['d_pass_rate'])} | {r['tokens_per_case'] or ''} | "
            f"{_fmt_delta_pct(r['d_tokens'])} | {r['llm_calls_per_case'] or ''} | "
            f"{r['avg_steps'] or ''} | {r['avg_prompt_chars'] or ''} |"
        )
    case_ids, cells = _matrix(runs)
    lines += ["", "## Per case", "", "| Case | " + " | ".join(runs) + " |",
              "|---|" + "---|" * len(runs)]  # fmt: skip
    for cid in case_ids:
        lines.append(f"| {cid} | " + " | ".join(cells[cid].get(n, "-") for n in runs) + " |")
    return "\n".join(lines) + "\n"


def save(runs: Runs, rows: list[dict], out_dir: Path = RESULTS_DIR) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(IST).strftime("%Y%m%d-%H%M%S")
    md_path = out_dir / f"ablation-{stamp}.md"
    json_path = out_dir / f"ablation-{stamp}.json"
    md_path.write_text(to_markdown(runs, rows), encoding="utf-8")
    payload = {
        "run_at": datetime.now(IST).isoformat(timespec="seconds"),
        "comparison": rows,
        "variants": {
            name: {"config": cfg.describe(), "results": [asdict(r) for r in results]}
            for name, (cfg, results) in runs.items()
        },
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return md_path, json_path
