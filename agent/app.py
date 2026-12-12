"""Wiring: build every component from Settings. Shared by the CLI and the TUI."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from agent.config import Settings
from agent.context import Budgets, ContextBuilder, load_prompt
from agent.harness import Agent
from agent.llm import GeminiClient, LLMClient
from agent.market import IST, MarketData
from agent.memory import Memory
from agent.memory_tools import register_memory_tools
from agent.planner import Planner
from agent.rag import NotesIndex
from agent.skills import SkillLibrary, register_skill_tool
from agent.tools import Registry, build_registry
from agent.trace import TraceWriter
from agent.usage import MeteredClient


@dataclass
class ShirabeApp:
    settings: Settings
    memory: Memory
    market: MarketData
    registry: Registry
    llm: LLMClient
    index: NotesIndex | None
    skills: SkillLibrary | None
    agent: Agent
    trace: TraceWriter

    def usage_today(self) -> list[dict]:
        today = getattr(self.llm, "today", None)
        return today() if today else []


def build_app(
    settings: Settings,
    llm: LLMClient | None = None,
    market: MarketData | None = None,
    memory: Memory | None = None,
) -> ShirabeApp:
    """Assemble the agent. Tests pass a fake llm/market/memory; the app uses real ones."""
    memory = memory or Memory(settings.db_path)
    memory.cache_purge_expired()
    # a saved preference overrides DEFAULT_MARKET from .env
    default_market = memory.prefs().get("default_market", settings.default_market)
    if market is None:
        market = MarketData(default_market=default_market, cache=memory)
    else:
        market.default_market = default_market
    if llm is None:
        gemini = GeminiClient(settings.gemini_api_key, max_rpm=settings.llm_max_rpm)
        llm = MeteredClient(gemini, memory)

    index = (
        NotesIndex(memory, llm, settings.model_embed, settings.embed_dim)
        if settings.rag_enabled and settings.model_embed
        else None
    )
    registry = build_registry(market)
    register_memory_tools(registry, market, memory, index)
    skills = SkillLibrary() if settings.skills_enabled else None
    if skills:
        register_skill_tool(registry, skills)

    planner = (
        Planner(
            llm,
            settings.model_cheap,
            load_prompt("planner.md"),
            tool_names=registry.names(),
            skill_index=skills.descriptions() if skills else {},
            watchlist_symbols=lambda: [e["symbol"] for e in memory.watchlist()],
        )
        if settings.planner_enabled and settings.model_cheap
        else None
    )
    trace = TraceWriter(settings.traces_dir)
    agent = Agent(
        llm=llm,
        registry=registry,
        model=settings.model_main,
        system_prompt=ContextBuilder(
            load_prompt("rules.md"),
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
        listeners=[trace],
        planner=planner,
    )
    return ShirabeApp(settings, memory, market, registry, llm, index, skills, agent, trace)
