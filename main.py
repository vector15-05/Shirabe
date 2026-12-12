"""Shirabe: stock watchlist research agent (CLI). Run with `uv run main.py`."""

from __future__ import annotations

import logging
import sys
from datetime import datetime

from agent.config import ConfigError, load_settings
from agent.context import build_system_prompt, load_prompt
from agent.harness import Agent
from agent.llm import GeminiClient
from agent.market import IST, MarketData
from agent.memory import Memory
from agent.memory_tools import register_memory_tools
from agent.tools import build_registry
from agent.trace import TraceWriter
from ui.cli import run_cli
from ui.render import Renderer


def main() -> int:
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

    memory = Memory(settings.db_path)
    memory.cache_purge_expired()
    # a saved preference overrides DEFAULT_MARKET from .env
    default_market = memory.prefs().get("default_market", settings.default_market)
    market = MarketData(default_market=default_market, cache=memory)
    registry = build_registry(market)
    register_memory_tools(registry, market, memory)
    rules = load_prompt("rules.md")
    renderer = Renderer()
    trace = TraceWriter(settings.traces_dir)
    agent = Agent(
        llm=GeminiClient(settings.gemini_api_key, max_rpm=settings.llm_max_rpm),
        registry=registry,
        model=settings.model_main,
        system_prompt=lambda: build_system_prompt(
            rules,
            datetime.now(IST),
            market.default_market,
            prefs=memory.prefs(),
            watchlist=memory.watchlist(),
        ),
        max_steps=settings.max_steps,
        tool_result_max_chars=settings.tool_result_max_chars,
        history_turns=settings.history_turns,
        listeners=[trace, renderer],
    )
    banner = (
        f"[bold]Shirabe[/] · default market {market.default_market} · "
        f"{settings.model_main} · /help for commands\n"
        "[dim]Analysis only, not financial advice.[/]"
    )
    run_cli(agent, renderer, settings.data_dir / "cli_history", banner, memory)
    return 0


if __name__ == "__main__":
    sys.exit(main())
