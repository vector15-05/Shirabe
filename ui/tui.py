"""Full-screen terminal UI (Textual): `uv run main.py --tui`.

Same agent, same events as the CLI. Agent turns and network work run in worker
threads; harness events are marshalled back to the UI thread.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager

from rich.markdown import Markdown
from rich.markup import escape
from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import DataTable, Footer, Input, RichLog, Static

from agent import events as ev
from agent.app import ShirabeApp
from ui.cli import TUI_HELP_FOOTER, handle_command
from ui.logo import logo_text
from ui.render import fmt_tokens, plan_summary, short_args

MIN_HEIGHT_FOR_LOGO = 30


class LogConsole:
    """Lets ui.cli.handle_command print into the TUI's log from any thread."""

    def __init__(self, tui: ShirabeTUI) -> None:
        self.tui = tui

    def print(self, *renderables) -> None:
        for r in renderables or ("",):
            self.tui.write(r)

    @contextmanager
    def status(self, text: str):
        self.tui.set_status(Text.from_markup(text).plain)
        try:
            yield
        finally:
            self.tui.set_status("")


class ShirabeTUI(App):
    TITLE = "Shirabe"
    CSS = """
    Screen { layout: vertical; background: $background; }
    #logo { width: 100%; height: auto; content-align: center top; padding: 1 0 0 0; }
    #body { height: 1fr; }
    #sidebar { width: 38; padding: 0 1; border: round $primary 40%; }
    #sidebar-title { text-style: bold; color: $accent; padding: 0 0 1 0; }
    #watchlist { height: 1fr; }
    #info { height: auto; color: $text-muted; padding: 1 0 0 0; }
    #main { width: 1fr; }
    #log { height: 1fr; padding: 0 1; border: round $primary 40%; }
    #status { height: 1; padding: 0 2; color: $text-muted; }
    #prompt { margin: 0 1; }
    """
    BINDINGS = [
        Binding("ctrl+q", "quit", "Quit"),
        Binding("ctrl+r", "refresh_watchlist", "Refresh prices"),
        Binding("ctrl+l", "clear_history", "Forget chat"),
        Binding("ctrl+b", "toggle_sidebar", "Sidebar"),
        Binding("f1", "help", "Help"),
    ]

    def __init__(self, shirabe: ShirabeApp, refresh_on_mount: bool = True) -> None:
        super().__init__()
        self.shirabe = shirabe
        self.refresh_on_mount = refresh_on_mount
        self.console_adapter = LogConsole(self)
        self.busy = False
        self._ui_thread: int | None = None

    # --- layout --------------------------------------------------------------------------

    def compose(self) -> ComposeResult:
        yield Static(logo_text(), id="logo")
        with Horizontal(id="body"):
            with Vertical(id="sidebar"):
                yield Static("Watchlist", id="sidebar-title")
                yield DataTable(id="watchlist", cursor_type="none", zebra_stripes=True)
                yield Static("", id="info")
            with Vertical(id="main"):
                yield RichLog(id="log", wrap=True, markup=True, highlight=False)
                yield Static("", id="status")
        yield Input(placeholder="Ask about a stock, or type /help", id="prompt")
        yield Footer()

    def on_mount(self) -> None:
        self._ui_thread = threading.get_ident()
        table = self.query_one("#watchlist", DataTable)
        table.add_columns("Symbol", "Price", "Day")
        self.shirabe.agent.listeners.append(self._on_agent_event)
        s = self.shirabe.settings
        self.write(
            Text.from_markup(
                f"[b]Ready.[/] Model [cyan]{escape(s.model_main)}[/], default market "
                f"[cyan]{self.shirabe.market.default_market}[/]. Type /help for commands.\n"
                "[dim]Analysis only, not financial advice.[/]"
            )
        )
        self._fit_logo()
        self._update_info()
        self.query_one("#prompt", Input).focus()
        if self.refresh_on_mount:
            self.refresh_watchlist()

    def on_resize(self, _event) -> None:
        self._fit_logo()

    def _fit_logo(self) -> None:
        self.query_one("#logo").display = self.size.height >= MIN_HEIGHT_FOR_LOGO

    # --- thread-safe output ---------------------------------------------------------------

    def _on_ui_thread(self) -> bool:
        return threading.get_ident() == self._ui_thread

    def write(self, renderable) -> None:
        if self._on_ui_thread():
            self.query_one("#log", RichLog).write(renderable)
        else:
            self.call_from_thread(self.query_one("#log", RichLog).write, renderable)

    def set_status(self, text: str) -> None:
        def apply() -> None:
            self.query_one("#status", Static).update(Text(text, style="dim"))

        if self._on_ui_thread():
            apply()
        else:
            self.call_from_thread(apply)

    # --- input ------------------------------------------------------------------------------

    def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        event.input.value = ""
        if not text:
            return
        if self.busy:
            self.notify("Still working on the last question.", severity="warning")
            return
        self.write(Text.from_markup(f"\n[b #7ee8fa]›[/] [b]{escape(text)}[/]"))
        if text.startswith("/"):
            self.run_command(text)
        else:
            self.run_turn(text)

    def _set_busy(self, busy: bool) -> None:
        def apply() -> None:
            self.busy = busy
            self.query_one("#prompt", Input).disabled = busy
            if not busy:
                self.query_one("#prompt", Input).focus()

        if self._on_ui_thread():
            apply()
        else:
            self.call_from_thread(apply)

    @work(thread=True, exclusive=True, group="agent")
    def run_turn(self, text: str) -> None:
        self._set_busy(True)
        try:
            self.shirabe.agent.run_turn(text)
        finally:
            self._set_busy(False)
            self.call_from_thread(self._update_info)
        self.refresh_watchlist()

    @work(thread=True, exclusive=True, group="agent")
    def run_command(self, text: str) -> None:
        self._set_busy(True)
        try:
            keep_going = handle_command(
                text,
                self.shirabe.agent,
                self.console_adapter,
                self.shirabe.memory,
                self.shirabe.index,
                usage_today=self.shirabe.usage_today,
                limits=self.shirabe.settings.daily_limits,
                trace_path=self.shirabe.trace.path,
                help_footer=TUI_HELP_FOOTER,
            )
        finally:
            self._set_busy(False)
        if not keep_going:
            self.call_from_thread(self.exit)

    # --- agent events (arrive on the worker thread) ------------------------------------------

    def _on_agent_event(self, event: ev.Event) -> None:
        if self._on_ui_thread():
            self.show_event(event)
        else:
            self.call_from_thread(self.show_event, event)

    def show_event(self, e: ev.Event) -> None:
        log = self.query_one("#log", RichLog)
        match e:
            case ev.TurnStarted():
                self.set_status("planning…")
            case ev.PlanCreated(plan=plan):
                if plan and (plan["steps"] or plan["skill"]):
                    log.write(Text(f"  plan: {plan_summary(plan)}", style="dim italic"))
                self.set_status("thinking…")
            case ev.ToolStarted(name=name, args=args):
                self.set_status(f"running {name}({short_args(args)})…")
            case ev.ToolFinished():
                call = escape(f"{e.name}({short_args(e.args)})")
                secs = f"{e.duration_ms / 1000:.1f}s"
                if e.ok:
                    extra = " [yellow](truncated)[/]" if e.truncated else ""
                    log.write(Text.from_markup(f"  [green]✓[/] {call} [dim]{secs}[/]{extra}"))
                else:
                    err = escape(str(e.result.get("error", "failed")))
                    log.write(Text.from_markup(f"  [red]✗[/] {call} [dim]{err}[/]"))
                self.set_status("thinking…")
            case ev.StepCapHit(steps=steps):
                log.write(Text(f"  step limit ({steps}) reached, forcing an answer", "yellow"))
            case ev.AnswerReady():
                log.write(Markdown(e.text))
                tokens = sum(u.total_tokens for u in e.usage.values())
                calls = sum(u.calls for u in e.usage.values())
                step_word = "step" if e.steps == 1 else "steps"
                log.write(
                    Text(
                        f"{e.steps} {step_word} · {calls} LLM calls · {fmt_tokens(tokens)} tokens",
                        style="dim",
                    )  # fmt: skip
                )
                self.set_status("")
            case ev.Error(message=message):
                log.write(Text.from_markup(f"[red]Error:[/] {escape(message)}"))
                self.set_status("")

    # --- sidebar ------------------------------------------------------------------------------

    @work(thread=True, exclusive=True, group="watchlist")
    def refresh_watchlist(self) -> None:
        result = self.shirabe.registry.execute("get_watchlist", {"with_prices": True})
        self.call_from_thread(self.show_watchlist, result)

    def show_watchlist(self, result: dict) -> None:
        table = self.query_one("#watchlist", DataTable)
        table.clear()
        entries = result.get("entries", [])
        title = self.query_one("#sidebar-title", Static)
        title.update(f"Watchlist ({len(entries)})" if entries else "Watchlist (empty)")
        for e in entries:
            if "price" in e:
                sign = "₹" if e["currency"] == "INR" else "$"
                price = f"{sign}{e['price']:,.2f}"
                chg = e["change_pct"]
                day = Text(f"{chg:+.2f}%", style="green" if chg >= 0 else "red")
            else:
                price, day = "n/a", Text("")
            table.add_row(e["symbol"], price, day)

    def _update_info(self) -> None:
        s = self.shirabe.settings
        rows = self.shirabe.usage_today()
        requests = sum(r["requests"] for r in rows if r["kind"] == "generate")
        lines = [
            f"model   {s.model_main}",
            f"market  {self.shirabe.market.default_market}",
            f"today   {requests} chat requests",
        ]
        limit = (s.daily_limits or {}).get(s.model_main)
        if limit:
            lines[-1] += f" / {limit}"
        self.query_one("#info", Static).update(Text("\n".join(lines), style="dim"))

    # --- actions ------------------------------------------------------------------------------

    def action_refresh_watchlist(self) -> None:
        self.refresh_watchlist()

    def action_clear_history(self) -> None:
        self.shirabe.agent.clear_history()
        self.write(Text("History cleared.", style="dim"))

    def action_toggle_sidebar(self) -> None:
        sidebar = self.query_one("#sidebar")
        sidebar.display = not sidebar.display

    def action_help(self) -> None:
        if not self.busy:
            self.run_command("/help")
