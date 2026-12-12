"""Rich rendering of harness events. The harness never prints; this does."""

from __future__ import annotations

from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.status import Status
from rich.table import Table

from agent import events as ev
from agent.llm import Usage


def short_args(args: dict, limit: int = 48) -> str:
    """Compact call signature for a tool line, e.g. compare_returns(INFY, TCS · 1y)."""
    parts = []
    for v in args.values():
        if isinstance(v, list):
            parts.append(", ".join(str(x) for x in v))
        elif v is not None:
            parts.append(str(v))
    text = " · ".join(parts)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def plan_summary(plan: dict, limit: int = 160) -> str:
    text = " → ".join(plan["steps"]) or "(no tool steps)"
    if plan.get("skill"):
        text += f"  [skill: {plan['skill']}]"
    return text if len(text) <= limit else text[: limit - 1] + "…"


def fmt_tokens(n: int) -> str:
    return f"{n / 1000:.1f}k" if n >= 1000 else str(n)


class Renderer:
    """Harness listener: spinner while working, a line per tool, then the answer."""

    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console()
        self._status: Status | None = None

    def __call__(self, event: ev.Event) -> None:
        match event:
            case ev.TurnStarted():
                self._spin("planning…")
            case ev.PlanCreated(plan=plan):
                self._stop()
                if plan and (plan["steps"] or plan["skill"]):
                    self.console.print(f"  [dim]◆ plan: {escape(plan_summary(plan))}[/]")
                self._spin("thinking…")
            case ev.ToolStarted(name=name, args=args):
                self._spin(f"{name}({short_args(args)})…")
            case ev.ToolFinished():
                self._tool_line(event)
                self._spin("thinking…")
            case ev.StepCapHit(steps=steps):
                self._stop()
                self.console.print(f"  [yellow]step limit ({steps}) reached, forcing an answer[/]")
                self._spin("writing answer…")
            case ev.AnswerReady():
                self._stop()
                self.console.print()
                self.console.print(Markdown(event.text))
                self.console.print(self._footer(event), style="dim")
                self.console.print()
            case ev.Error(message=message):
                self._stop()
                self.console.print(f"[red]Error:[/] {message}")

    # --- pieces -----------------------------------------------------------------------

    def _spin(self, text: str) -> None:
        if self._status is None:
            self._status = self.console.status(f"[dim]{text}[/]", spinner="dots")
            self._status.start()
        else:
            self._status.update(f"[dim]{text}[/]")

    def _stop(self) -> None:
        if self._status is not None:
            self._status.stop()
            self._status = None

    def cancelled(self) -> None:
        self._stop()
        self.console.print("[yellow]Cancelled.[/] (this turn was not saved to history)")

    def _tool_line(self, e: ev.ToolFinished) -> None:
        call = escape(f"{e.name}({short_args(e.args)})")
        secs = f"{e.duration_ms / 1000:.1f}s"
        if e.ok:
            extra = " [yellow](truncated)[/]" if e.truncated else ""
            self.console.print(f"  [green]✓[/] {call} [dim]{secs}[/]{extra}")
        else:
            err = escape(str(e.result.get("error", "failed")))
            self.console.print(f"  [red]✗[/] {call} [dim]{err}[/]")

    @staticmethod
    def _footer(e: ev.AnswerReady) -> str:
        tokens = sum(u.total_tokens for u in e.usage.values())
        calls = sum(u.calls for u in e.usage.values())
        step_word = "step" if e.steps == 1 else "steps"
        call_word = "LLM call" if calls == 1 else "LLM calls"
        return f"{e.steps} {step_word} · {calls} {call_word} · {fmt_tokens(tokens)} tokens"


def usage_table(usage: dict[str, Usage]) -> Table:
    t = Table(title="Session usage", title_justify="left")
    for col in ("model", "calls", "input", "output", "thinking", "total"):
        t.add_column(col, justify="left" if col == "model" else "right")
    totals = Usage("total", calls=0)
    for u in usage.values():
        t.add_row(
            u.model,
            str(u.calls),
            f"{u.input_tokens:,}",
            f"{u.output_tokens:,}",
            f"{u.thinking_tokens:,}",
            f"{u.total_tokens:,}",
        )
        totals.calls += u.calls
        totals.input_tokens += u.input_tokens
        totals.output_tokens += u.output_tokens
        totals.thinking_tokens += u.thinking_tokens
    if len(usage) > 1:
        t.add_row(
            "[bold]total[/]",
            str(totals.calls),
            f"{totals.input_tokens:,}",
            f"{totals.output_tokens:,}",
            f"{totals.thinking_tokens:,}",
            f"{totals.total_tokens:,}",
        )
    return t


def today_table(rows: list[dict], limits: dict[str, int] | None = None) -> Table | str:
    """Requests today (Pacific day) per model, against optional daily limits."""
    if not rows:
        return "[dim]No API requests recorded today (quota day resets 13:30 IST).[/]"
    limits = limits or {}
    t = Table(title="Today (quota day resets 13:30 IST)", title_justify="left")
    for col in ("model", "kind", "requests", "daily limit", "left", "tokens / texts"):
        t.add_column(col, justify="left" if col in ("model", "kind") else "right")
    for r in rows:
        limit = limits.get(r["model"])
        left = ""
        if limit:
            remaining = limit - r["requests"]
            color = (
                "red"
                if remaining <= limit * 0.1
                else "yellow"
                if remaining <= limit * 0.3
                else "green"
            )
            left = f"[{color}]{max(remaining, 0):,}[/]"
        if r["kind"] == "embed":
            amount = f"{r['items']:,} texts"
        else:
            amount = f"{r['input_tokens'] + r['output_tokens'] + r['thinking_tokens']:,}"
        t.add_row(
            r["model"], r["kind"], f"{r['requests']:,}", f"{limit:,}" if limit else "", left, amount
        )
    return t


def prompt_table(parts: list, total_chars: int) -> Table:
    """Size of each system-prompt part last turn (parts: PartReport objects)."""
    t = Table(
        title=f"Last system prompt: {total_chars:,} chars (~{total_chars // 4:,} tokens)",
        title_justify="left",
    )
    for col in ("part", "chars", "budget", "trimmed"):
        t.add_column(col, justify="left" if col == "part" else "right")
    for p in parts:
        if p.dropped:
            state = "[yellow]dropped[/]"
        elif p.trimmed:
            state = f"[yellow]level {p.level}/{p.levels - 1}[/]"
        else:
            state = ""
        t.add_row(p.name, f"{p.chars:,}", f"{p.budget:,}", state)
    return t


def _ms_since(start: str, ts: str) -> str:
    from datetime import datetime

    delta = datetime.fromisoformat(ts) - datetime.fromisoformat(start)
    return f"{delta.total_seconds():.1f}s"


def trace_table(records: list[dict]) -> Table | str:
    """Timeline of one turn from its trace records (see agent.trace)."""
    if not records:
        return "[dim]No turns traced yet this session.[/]"
    t0 = records[0]["ts"]
    t = Table(title=f"Last turn: {escape(_clip(records[0].get('user_text'), 70))}",
              title_justify="left")  # fmt: skip
    for col in ("at", "step", "detail", "size / tokens"):
        t.add_column(col, justify="right" if col in ("at", "size / tokens") else "left",
                     overflow="fold")  # fmt: skip
    for r in records:
        at = _ms_since(t0, r["ts"])
        kind = r["event"]
        if kind == "PlanCreated":
            plan = r.get("plan")
            detail = (
                plan_summary(plan)
                if plan and (plan["steps"] or plan["skill"])
                else (r.get("error") or "(no plan needed)")
            )
            usage = r.get("usage") or {}
            t.add_row(at, "plan", escape(detail), _tokens(usage))
        elif kind == "PromptBuilt":
            trimmed = [p["name"] for p in r["parts"] if p["level"] > 0]
            detail = "trimmed: " + ", ".join(trimmed) if trimmed else "no parts trimmed"
            t.add_row(at, "prompt", detail, f"{r['chars']:,} chars")
        elif kind == "LLMCalled":
            mode = " (tools off)" if r["tool_mode"] == "none" else ""
            calls = f" → {r['tool_calls']} tool call(s)" if r["tool_calls"] else " → answer"
            t.add_row(at, f"llm #{r['step']}", f"{r['model']}{mode}{calls}", _tokens(r["usage"]))
        elif kind == "ToolFinished":
            mark = "[green]✓[/]" if r["ok"] else "[red]✗[/]"
            call = escape(f"{r['name']}({short_args(r['args'])})")
            extra = " [yellow]truncated[/]" if r["truncated"] else ""
            if not r["ok"]:
                extra += f" [dim]{escape(str(r['result'].get('error', '')))[:80]}[/]"
            t.add_row(at, "tool", f"{mark} {call} [dim]{r['duration_ms']}ms[/]{extra}",
                      f"{r['size']:,} chars")  # fmt: skip
        elif kind == "StepCapHit":
            t.add_row(at, "[yellow]cap[/]", f"step limit {r['steps']} reached", "")
        elif kind == "Error":
            t.add_row(at, "[red]error[/]", escape(r["message"]), "")
        elif kind == "AnswerReady":
            total = sum(
                u["input_tokens"] + u["output_tokens"] + u["thinking_tokens"]
                for u in r["usage"].values()
            )
            t.add_row(at, "answer", f"{r['steps']} step(s), {len(r['text']):,} chars",
                      f"{total:,} tokens")  # fmt: skip
    return t


def _tokens(usage: dict) -> str:
    if not usage:
        return ""
    think = f" +{usage['thinking_tokens']:,} think" if usage.get("thinking_tokens") else ""
    return f"{usage['input_tokens']:,} in / {usage['output_tokens']:,} out{think}"


def _clip(text: str | None, limit: int) -> str:
    if not text:
        return ""
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def watchlist_table(result: dict) -> Table | str:
    if "error" in result:
        return f"[red]Error:[/] {result['error']}"
    entries = result.get("entries", [])
    if not entries:
        return "[dim]Your watchlist is empty. Try: add TCS to my watchlist[/]"
    t = Table(title=f"Watchlist ({len(entries)})", title_justify="left")
    for col, justify in (
        ("symbol", "left"),
        ("name", "left"),
        ("price", "right"),
        ("day", "right"),
        ("as of", "left"),
        ("thesis", "left"),
    ):
        t.add_column(col, justify=justify, overflow="fold")
    for e in entries:
        if "price" in e:
            sign = "₹" if e["currency"] == "INR" else "$"
            price = f"{sign}{e['price']:,.2f}"
            if "price_inr" in e:
                price += f"\n[dim](≈ ₹{e['price_inr']:,.2f})[/]"
            chg = e["change_pct"]
            day = f"[{'green' if chg >= 0 else 'red'}]{chg:+.2f}%[/]"
            as_of = e["as_of"].removeprefix("close of ")
        else:
            price, day, as_of = "[dim]n/a[/]", "", e.get("price_error", "")
        t.add_row(
            e["symbol"], _clip(e.get("name"), 28), price, day, as_of, _clip(e.get("thesis"), 60)
        )
    if result.get("note"):
        t.caption = result["note"]
    return t


def notes_table(result: dict, filter_text: str = "") -> Table | str:
    if "error" in result:
        return f"[red]Error:[/] {result['error']}"
    notes = result.get("results", [])
    if not notes:
        suffix = f" for '{filter_text}'" if filter_text else ""
        return f"[dim]No notes{suffix}.[/]"
    title = "Notes" + (f" · {filter_text}" if filter_text else "")
    t = Table(title=title, title_justify="left")
    t.add_column("date")
    t.add_column("stock")
    t.add_column("note", overflow="fold")
    scored = any("score" in n for n in notes)
    if scored:
        t.add_column("match", justify="right")
    labels = {"old_thesis": "[dim](old thesis)[/] ", "current_thesis": "[dim](thesis)[/] "}
    for n in notes:
        row = [n["date"], n.get("symbol") or "", labels.get(n["kind"], "") + n["text"]]
        if scored:
            row.append(f"{n['score']:.2f}" if "score" in n else "")
        t.add_row(*row)
    if result.get("mode") == "keyword" and filter_text:
        t.caption = result.get("note") or "keyword matches"
    return t


def prefs_table(prefs: dict[str, str]) -> Table | str:
    if not prefs:
        return "[dim]No preferences saved. Try: remember my horizon is long[/]"
    t = Table(title="Preferences", title_justify="left")
    t.add_column("preference")
    t.add_column("value")
    for k in ("risk_tolerance", "horizon", "sectors", "default_market"):
        if k in prefs:
            t.add_row(k.replace("_", " "), prefs[k])
    return t
