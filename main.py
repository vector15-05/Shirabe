"""Shirabe: stock watchlist research agent (CLI). Run with `uv run main.py`."""

from __future__ import annotations

import logging
import sys
from datetime import datetime

from agent.config import ConfigError, load_settings
from agent.context import Budgets, ContextBuilder, load_prompt
from agent.harness import Agent
from agent.llm import GeminiClient
from agent.market import IST, MarketData
from agent.memory import Memory
from agent.memory_tools import register_memory_tools
from agent.planner import Planner
from agent.rag import NotesIndex
from agent.skills import SkillLibrary, register_skill_tool
from agent.tools import build_registry
from agent.trace import TraceWriter
from agent.usage import MeteredClient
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
    llm = MeteredClient(GeminiClient(settings.gemini_api_key, max_rpm=settings.llm_max_rpm), memory)
    index = (
        NotesIndex(memory, llm, settings.model_embed, settings.embed_dim)
        if settings.rag_enabled
        else None
    )
    registry = build_registry(market)
    register_memory_tools(registry, market, memory, index)
    skills = SkillLibrary() if settings.skills_enabled else None
    if skills:
        register_skill_tool(registry, skills)
    rules = load_prompt("rules.md")
    planner = (
        Planner(
            llm,
            settings.model_cheap,
            load_prompt("planner.md"),
            tool_names=registry.names(),
            skill_index=skills.descriptions() if skills else {},
            watchlist_symbols=lambda: [e["symbol"] for e in memory.watchlist()],
        )
        if settings.planner_enabled
        else None
    )
    renderer = Renderer()
    trace = TraceWriter(settings.traces_dir)
    agent = Agent(
        llm=llm,
        registry=registry,
        model=settings.model_main,
        system_prompt=ContextBuilder(
            rules,
            now=lambda: datetime.now(IST),
            default_market=lambda: market.default_market,
            prefs=memory.prefs,
            watchlist=memory.watchlist,
            skills=skills.descriptions if skills else None,
            budgets=Budgets(total=settings.system_prompt_max_chars),
        ),
        max_steps=settings.max_steps,
        tool_result_max_chars=settings.tool_result_max_chars,
        history_turns=settings.history_turns,
        listeners=[trace, renderer],
        planner=planner,
    )
    banner = (
        f"[bold]Shirabe[/] · default market {market.default_market} · "
        f"{settings.model_main} · /help for commands\n"
        "[dim]Analysis only, not financial advice.[/]"
    )
    run_cli(
        agent,
        renderer,
        settings.data_dir / "cli_history",
        banner,
        memory,
        index,
        usage_today=llm.today,
        limits=settings.daily_limits,
        trace_path=trace.path,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
