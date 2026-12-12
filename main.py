"""Shirabe: stock watchlist research agent.

uv run main.py          # chat-style CLI
uv run main.py --tui    # full-screen terminal UI
"""

from __future__ import annotations

import argparse
import logging
import sys

from agent.app import build_app
from agent.config import ConfigError, load_settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Shirabe stock research agent")
    parser.add_argument("--tui", action="store_true", help="full-screen terminal UI")
    args = parser.parse_args(argv)

    try:
        settings = load_settings()
        settings.require_llm()
    except ConfigError as e:
        print(f"Config error: {e}", file=sys.stderr)
        return 1

    settings.data_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=settings.data_dir / "shirabe.log",
        level=logging.WARNING,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    app = build_app(settings)

    if args.tui:
        from ui.tui import ShirabeTUI

        ShirabeTUI(app).run()
        return 0

    from ui.cli import run_cli
    from ui.render import Renderer

    renderer = Renderer()
    app.agent.listeners.append(renderer)
    banner = (
        f"[bold]Shirabe[/] · default market {app.market.default_market} · "
        f"{settings.model_main} · /help for commands\n"
        "[dim]Analysis only, not financial advice.[/]"
    )
    run_cli(
        app.agent,
        renderer,
        settings.data_dir / "cli_history",
        banner,
        app.memory,
        app.index,
        usage_today=app.usage_today,
        limits=settings.daily_limits,
        trace_path=app.trace.path,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
