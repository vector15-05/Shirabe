"""LLM access behind provider-neutral types.

Nothing outside this module touches google-genai types. The harness speaks in
Message / ToolCall / ToolResult / LLMResponse; GeminiClient converts at the
boundary. FakeLLM replays scripted responses for offline tests.
"""

from __future__ import annotations

import copy
import re
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

Role = Literal["user", "assistant", "tool"]
ToolMode = Literal["auto", "none"]

LOCAL_ID_PREFIX = "local-"


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class ToolResult:
    call_id: str
    name: str
    content: dict


@dataclass
class Message:
    role: Role
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)
    # The provider's own form of an assistant turn. Sent back verbatim within a
    # turn so Gemini's thought signatures survive; dropped with tool chatter.
    provider_raw: Any = None


@dataclass
class Usage:
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    calls: int = 1

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens + self.thinking_tokens


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    usage: Usage
    message: Message  # the assistant message to append to the conversation


class LLMError(Exception):
    """The LLM call failed after retries, or the response was unusable."""


class LLMClient(Protocol):
    def generate(
        self,
        model: str,
        system: str,
        messages: list[Message],
        tools: list[dict] | None = None,
        tool_mode: ToolMode = "auto",
    ) -> LLMResponse: ...


# --- Gemini ------------------------------------------------------------------------------

RETRYABLE_CODES = {429, 500, 502, 503, 504}
MAX_RETRY_DELAY_S = 60.0


def to_gemini_contents(messages: list[Message]) -> list:
    from google.genai import types

    contents = []
    for m in messages:
        if m.role == "user":
            contents.append(types.Content(role="user", parts=[types.Part(text=m.text)]))
        elif m.role == "assistant":
            if m.provider_raw is not None:
                contents.append(m.provider_raw)
                continue
            parts = [types.Part(text=m.text)] if m.text else []
            for c in m.tool_calls:
                fc_id = None if c.id.startswith(LOCAL_ID_PREFIX) else c.id
                parts.append(
                    types.Part(function_call=types.FunctionCall(id=fc_id, name=c.name, args=c.args))
                )
            contents.append(types.Content(role="model", parts=parts))
        elif m.role == "tool":
            parts = []
            for r in m.tool_results:
                fr_id = None if r.call_id.startswith(LOCAL_ID_PREFIX) else r.call_id
                parts.append(
                    types.Part(
                        function_response=types.FunctionResponse(
                            id=fr_id, name=r.name, response=r.content
                        )
                    )
                )
            contents.append(types.Content(role="user", parts=parts))
        else:
            raise ValueError(f"unknown role {m.role!r}")
    return contents


def to_gemini_tools(tools: list[dict] | None) -> list | None:
    from google.genai import types

    if not tools:
        return None
    decls = [
        types.FunctionDeclaration(
            name=t["name"], description=t["description"], parameters_json_schema=t["parameters"]
        )
        for t in tools
    ]
    return [types.Tool(function_declarations=decls)]


def from_gemini_response(resp, model: str) -> LLMResponse:
    candidates = resp.candidates or []
    if not candidates or candidates[0].content is None:
        feedback = getattr(resp, "prompt_feedback", None)
        reason = getattr(feedback, "block_reason", None) if feedback else None
        if not candidates:
            raise LLMError(f"model returned no answer (blocked: {reason})")
        raise LLMError(f"model returned an empty answer ({candidates[0].finish_reason})")
    content = candidates[0].content
    texts, calls = [], []
    for part in content.parts or []:
        if part.function_call is not None:
            fc = part.function_call
            calls.append(
                ToolCall(
                    id=fc.id or f"{LOCAL_ID_PREFIX}{uuid.uuid4().hex[:8]}",
                    name=fc.name or "",
                    args=dict(fc.args or {}),
                )
            )
        elif part.text and not part.thought:
            texts.append(part.text)
    text = "".join(texts).strip()
    um = resp.usage_metadata
    usage = Usage(
        model=model,
        input_tokens=(um.prompt_token_count or 0) if um else 0,
        output_tokens=(um.candidates_token_count or 0) if um else 0,
        thinking_tokens=(um.thoughts_token_count or 0) if um else 0,
    )
    message = Message("assistant", text=text, tool_calls=calls, provider_raw=content)
    return LLMResponse(text=text, tool_calls=calls, usage=usage, message=message)


def retry_delay(details: Any) -> float | None:
    """Server-suggested delay from a Gemini RetryInfo error detail, in seconds."""
    try:
        for d in details["error"]["details"]:
            if "retryDelay" in d:
                m = re.match(r"([\d.]+)s", str(d["retryDelay"]))
                if m:
                    return float(m.group(1))
    except (KeyError, TypeError):
        pass
    return None


class GeminiClient:
    def __init__(
        self,
        api_key: str,
        max_retries: int = 3,
        temperature: float = 0.2,
        sleep: Callable[[float], None] = time.sleep,
        client: Any = None,
    ) -> None:
        if client is None:
            from google import genai

            client = genai.Client(api_key=api_key)
        self._client = client
        self.max_retries = max_retries
        self.temperature = temperature
        self._sleep = sleep

    def generate(self, model, system, messages, tools=None, tool_mode="auto") -> LLMResponse:
        from google.genai import types

        gemini_tools = to_gemini_tools(tools)
        config = types.GenerateContentConfig(
            system_instruction=system or None,
            temperature=self.temperature,
            tools=gemini_tools,
            tool_config=(
                types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(
                        mode="NONE" if tool_mode == "none" else "AUTO"
                    )
                )
                if gemini_tools
                else None
            ),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        contents = to_gemini_contents(messages)
        resp = self._call_with_retries(model, contents, config)
        return from_gemini_response(resp, model)

    def _call_with_retries(self, model, contents, config):
        from google.genai import errors

        attempt = 0
        while True:
            try:
                return self._client.models.generate_content(
                    model=model, contents=contents, config=config
                )
            except errors.APIError as e:
                code = e.code or 0
                if code not in RETRYABLE_CODES or attempt >= self.max_retries:
                    raise LLMError(_describe(e)) from e
                delay = retry_delay(e.details)
                if delay is not None and delay > MAX_RETRY_DELAY_S:
                    # a long server-suggested wait usually means the daily quota is used up
                    raise LLMError(_describe(e)) from e
                self._sleep(delay if delay is not None else 2.0 * 2**attempt)
                attempt += 1
            except Exception as e:  # network-level failure
                if attempt >= self.max_retries:
                    raise LLMError(f"could not reach Gemini: {type(e).__name__}") from e
                self._sleep(2.0 * 2**attempt)
                attempt += 1


def _describe(e) -> str:
    if e.code == 429:
        return "Gemini rate limit or quota exhausted (429); wait a bit or check /usage"
    if e.code in (401, 403):
        return f"Gemini rejected the API key ({e.code}); check GEMINI_API_KEY"
    if e.code == 404:
        return "Gemini model not found (404); check MODEL_* names in .env"
    return f"Gemini error {e.code}: {e.status or ''} {e.message or ''}".strip()


# --- fake for tests ----------------------------------------------------------------------


Step = LLMResponse | BaseException | Callable[[dict], "LLMResponse"]


class FakeLLM:
    """Replays a script of responses and records every request.

    Script items: an LLMResponse, an Exception to raise, or a callable taking the
    recorded request dict and returning an LLMResponse.
    """

    def __init__(self, script: list[Step] | None = None) -> None:
        self.script: list[Step] = list(script or [])
        self.requests: list[dict] = []

    def generate(self, model, system, messages, tools=None, tool_mode="auto") -> LLMResponse:
        request = {
            "model": model,
            "system": system,
            "messages": copy.deepcopy(messages),
            "tools": tools,
            "tool_mode": tool_mode,
        }
        self.requests.append(request)
        if not self.script:
            raise AssertionError("FakeLLM script exhausted")
        step = self.script.pop(0)
        if isinstance(step, BaseException):
            raise step
        if callable(step):
            return step(request)
        return step

    @staticmethod
    def reply(text: str, model: str = "fake", tokens: tuple[int, int] = (10, 5)) -> LLMResponse:
        usage = Usage(model, input_tokens=tokens[0], output_tokens=tokens[1])
        return LLMResponse(text, [], usage, Message("assistant", text=text))

    @staticmethod
    def call(*calls: tuple[str, dict], model: str = "fake", text: str = "") -> LLMResponse:
        tcs = [
            ToolCall(f"{LOCAL_ID_PREFIX}{i}", name, args) for i, (name, args) in enumerate(calls)
        ]
        usage = Usage(model, input_tokens=10, output_tokens=5)
        return LLMResponse(text, tcs, usage, Message("assistant", text=text, tool_calls=tcs))
