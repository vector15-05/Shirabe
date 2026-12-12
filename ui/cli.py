"""Interactive prompt loop and slash commands."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

from rich.console import Console

from agent.harness import Agent
from agent.llm import LLMError
from agent.memory import Memory
from agent.rag import NotesIndex
from agent.trace import last_turn, read_trace
from ui.render import (
    Renderer,
    notes_table,
    prefs_table,
    prompt_table,
    today_table,
    trace_table,
    usage_table,
    watchlist_table,
)

COMMANDS = {
    "/help": "show this help",
    "/watchlist": "your watchlist with latest prices",
    "/notes": "recent notes; /notes TICKER, or /notes <question> to search by meaning",
    "/reindex": "re-embed all notes and theses (after changing MODEL_EMBED)",
    "/prefs": "your saved preferences",
    "/plan": "the plan drafted for your last question",
    "/usage": "token usage for this session, per model",
    "/trace": "step-by-step timeline of the last answer",
    "/clear": "forget the conversation history",
    "/quit": "exit (also Ctrl+D)",
}

HELP_TEXT = (
    "Ask about any NSE, BSE or US stock, e.g.\n"
    "  [cyan]How has INFY done vs the Nifty IT this year?[/]\n"
    "  [cyan]Compare HDFCBANK, ICICIBANK and SBIN over 6 months[/]\n"
    "  [cyan]Add TCS to my watchlist: steady compounder, AI deals should lift growth[/]\n"
    "  [cyan]Remember my horizon is long and risk tolerance medium[/]\n\n"
    + "\n".join(f"  [bold]{c}[/]  {d}" for c, d in COMMANDS.items())
    + "\n"
)
CLI_HELP_FOOTER = "\nCtrl+C cancels a running answer."
TUI_HELP_FOOTER = (
    "\nCtrl+R refreshes prices, Ctrl+L clears the chat, Ctrl+B toggles the sidebar, "
    "Ctrl+Q quits. A running answer can't be cancelled; wait for it to finish."
)


def handle_command(
    text: str,
    agent: Agent,
    console: Console,
    memory: Memory | None = None,
    index: NotesIndex | None = None,
    usage_today: Callable[[], list[dict]] | None = None,
    limits: dict[str, int] | None = None,
    trace_path: Path | None = None,
    help_footer: str = CLI_HELP_FOOTER,
) -> bool:
    """Run a slash command. Returns False when the CLI should exit.

    /watchlist and /notes call the same tools the model uses, with no LLM call.
    """
    cmd, _, arg = text.strip().partition(" ")
    cmd, arg = cmd.lower(), arg.strip()
    if cmd in ("/quit", "/exit"):
        return False
    if cmd == "/help":
        console.print(HELP_TEXT + help_footer)
    elif cmd == "/usage":
        if agent.session_usage:
            console.print(usage_table(agent.session_usage))
        else:
            console.print("[dim]No LLM calls yet this session.[/]")
        if usage_today is not None:
            console.print(today_table(usage_today(), limits))
        if agent.last_prompt is not None and agent.last_prompt.parts:
            console.print(prompt_table(agent.last_prompt.parts, agent.last_prompt.chars))
    elif cmd == "/plan":
        plan = agent.last_plan
        if agent.planner is None:
            console.print("[dim]Planning is off (PLANNER_ENABLED=false).[/]")
        elif plan is None:
            console.print(
                "[dim]No plan for the last question (none needed, or planning failed).[/]"
            )
        else:
            lines = [f"  {i}. {s}" for i, s in enumerate(plan.steps, 1)] or ["  (no tool steps)"]
            if plan.skill:
                lines.append(f"  skill: {plan.skill}")
            if plan.tickers:
                lines.append(f"  tickers: {', '.join(plan.tickers)}")
            console.print("[bold]Last plan[/]\n" + "\n".join(lines))
    elif cmd == "/trace":
        records = read_trace(trace_path) if trace_path and trace_path.exists() else []
        console.print(trace_table(last_turn(records)))
    elif cmd == "/clear":
        agent.clear_history()
        console.print("[dim]History cleared.[/]")
    elif cmd == "/watchlist":
        with console.status("[dim]fetching prices…[/]"):
            result = agent.registry.execute("get_watchlist", {"with_prices": True})
        console.print(watchlist_table(result))
    elif cmd == "/notes":
        console.print(notes_table(_notes(agent, arg), arg))
    elif cmd == "/prefs":
        console.print(prefs_table(memory.prefs() if memory else {}))
    elif cmd == "/reindex":
        if index is None:
            console.print("[dim]Semantic search is off (RAG_ENABLED=false).[/]")
        else:
            try:
                with console.status("[dim]embedding notes…[/]"):
                    n = index.reindex()
                console.print(f"[dim]Re-embedded {n} notes and theses with {index.tag}.[/]")
            except LLMError as e:
                console.print(f"[red]Error:[/] {e}")
    else:
        console.print(f"[yellow]Unknown command {cmd}.[/] Try /help.")
    return True


def _notes(agent: Agent, arg: str) -> dict:
    """No argument: recent notes. One word: that ticker's notes if any, else a search.
    Several words: search by meaning."""
    if not arg:
        return agent.registry.execute("search_notes", {"limit": 10})
    if " " not in arg:
        by_ticker = agent.registry.execute("search_notes", {"ticker": arg, "limit": 10})
        if by_ticker.get("results"):
            return by_ticker
    return agent.registry.execute("search_notes", {"query": arg, "limit": 5})


def make_completer(tickers: Callable[[], Iterable[str]]):
    """Slash commands at the start of the line; watchlist tickers anywhere else."""
    from prompt_toolkit.completion import Completer, Completion

    class ShirabeCompleter(Completer):
        def get_completions(self, document, complete_event):
            text = document.text_before_cursor
            if text.startswith("/") and " " not in text:
                for c in COMMANDS:
                    if c.startswith(text.lower()):
                        yield Completion(c, start_position=-len(text))
                return
            word = document.get_word_before_cursor(WORD=True)
            if len(word) < 1:
                return
            for t in tickers():
                for option in dict.fromkeys([t, t.removesuffix(".NS").removesuffix(".BO")]):
                    if option.upper().startswith(word.upper()) and option.upper() != word.upper():
                        yield Completion(option, start_position=-len(word))

    return ShirabeCompleter()


def run_cli(
    agent: Agent,
    renderer: Renderer,
    history_file: Path,
    banner: str,
    memory: Memory | None = None,
    index: NotesIndex | None = None,
    usage_today: Callable[[], list[dict]] | None = None,
    limits: dict[str, int] | None = None,
    trace_path: Path | None = None,
) -> None:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.history import FileHistory

    console = renderer.console
    history_file.parent.mkdir(parents=True, exist_ok=True)
    session = PromptSession(
        history=FileHistory(str(history_file)),
        completer=make_completer(
            lambda: [e["symbol"] for e in memory.watchlist()] if memory else []
        ),
    )
    console.print(banner)
    while True:
        try:
            text = session.prompt("› ").strip()
        except KeyboardInterrupt:
            continue  # Ctrl+C at the prompt clears the line
        except EOFError:
            break
        if not text:
            continue
        if text.startswith("/"):
            if not handle_command(
                text, agent, console, memory, index, usage_today, limits, trace_path
            ):
                break
            continue
        try:
            agent.run_turn(text)
        except KeyboardInterrupt:
            renderer.cancelled()
    console.print("[dim]Bye.[/]")
