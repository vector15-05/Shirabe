"""API usage metering.

MeteredClient wraps any LLMClient and records every successful request (chat and
embeddings) per model, per day, in SQLite. The day is the Pacific date because
that's when Gemini's free-tier daily quotas reset (midnight PT = 13:30 IST).
Failed requests aren't recorded.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

from agent.llm import LLMClient, LLMResponse
from agent.memory import Memory

PACIFIC = ZoneInfo("America/Los_Angeles")


def quota_day(now: datetime) -> str:
    """The quota day a moment belongs to (Pacific date)."""
    return now.astimezone(PACIFIC).date().isoformat()


class MeteredClient:
    def __init__(
        self,
        inner: LLMClient,
        memory: Memory,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.inner = inner
        self.memory = memory
        self.now = now

    def generate(
        self, model, system, messages, tools=None, tool_mode="auto", json_schema=None
    ) -> LLMResponse:
        resp = self.inner.generate(
            model, system, messages, tools, tool_mode=tool_mode, json_schema=json_schema
        )
        u = resp.usage
        self.memory.record_usage(
            quota_day(self.now()),
            model,
            "generate",
            input_tokens=u.input_tokens,
            output_tokens=u.output_tokens,
            thinking_tokens=u.thinking_tokens,
        )
        return resp

    def embed(self, model, texts, task, dim=None) -> list[list[float]]:
        vectors = self.inner.embed(model, texts, task, dim)
        # the real client sends up to 100 texts per request
        requests = max(1, -(-len(texts) // 100))
        self.memory.record_usage(
            quota_day(self.now()), model, "embed", requests=requests, items=len(texts)
        )
        return vectors

    def today(self) -> list[dict]:
        return self.memory.usage_for_day(quota_day(self.now()))
