"""Interactive prompt loop and slash commands."""

from __future__ import annotations

from pathlib import Path

from rich.console import Console

from agent.harness import Agent
from ui.render import Renderer, usage_table

COMMANDS = {
    "/help": "show this help",
    "/usage": "token usage for this session, per model",
    "/clear": "forget the conversation history",
    "/quit": "exit (also Ctrl+D)",
}

HELP_TEXT = (
    "Ask about any NSE, BSE or US stock, e.g.\n"
    "  [cyan]How has INFY done vs the Nifty IT this year?[/]\n"
    "  [cyan]Compare HDFCBANK, ICICIBANK and SBIN over 6 months[/]\n"
    "  [cyan]Why did AAPL move today?[/]\n\n"
    + "\n".join(f"  [bold]{c}[/]  {d}" for c, d in COMMANDS.items())
    + "\n\nCtrl+C cancels a running answer."
)


def handle_command(text: str, agent: Agent, console: Console) -> bool:
    """Run a slash command. Returns False when the CLI should exit."""
    cmd = text.split()[0].lower()
    if cmd in ("/quit", "/exit"):
        return False
    if cmd == "/help":
        console.print(HELP_TEXT)
    elif cmd == "/usage":
        if agent.session_usage:
            console.print(usage_table(agent.session_usage))
        else:
            console.print("[dim]No LLM calls yet this session.[/]")
    elif cmd == "/clear":
        agent.clear_history()
        console.print("[dim]History cleared.[/]")
    else:
        console.print(f"[yellow]Unknown command {cmd}.[/] Try /help.")
    return True


def run_cli(agent: Agent, renderer: Renderer, history_file: Path, banner: str) -> None:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.completion import WordCompleter
    from prompt_toolkit.history import FileHistory

    console = renderer.console
    history_file.parent.mkdir(parents=True, exist_ok=True)
    session = PromptSession(
        history=FileHistory(str(history_file)),
        completer=WordCompleter(list(COMMANDS), sentence=True),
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
            if not handle_command(text, agent, console):
                break
            continue
        try:
            agent.run_turn(text)
        except KeyboardInterrupt:
            renderer.cancelled()
    console.print("[dim]Bye.[/]")
