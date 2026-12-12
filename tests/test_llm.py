import pytest
from google.genai import errors, types

from agent.llm import (
    LOCAL_ID_PREFIX,
    FakeLLM,
    GeminiClient,
    LLMError,
    Message,
    QuotaInfo,
    RateLimitError,
    ToolCall,
    ToolResult,
    from_gemini_response,
    quota_info,
    retry_delay,
    to_gemini_contents,
    to_gemini_tools,
)


def gemini_resp(parts, usage=(100, 20, 7), candidates=True) -> types.GenerateContentResponse:
    um = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=usage[0], candidates_token_count=usage[1], thoughts_token_count=usage[2]
    )
    cands = (
        [types.Candidate(content=types.Content(role="model", parts=parts))] if candidates else []
    )
    return types.GenerateContentResponse(candidates=cands, usage_metadata=um)


# --- conversion: neutral -> Gemini ------------------------------------------------------


def test_contents_roundtrip_roles_and_ids():
    msgs = [
        Message("user", text="Compare INFY and TCS"),
        Message(
            "assistant",
            tool_calls=[
                ToolCall("abc", "get_quote", {"ticker": "INFY"}),
                ToolCall(f"{LOCAL_ID_PREFIX}1", "get_quote", {"ticker": "TCS"}),
            ],
        ),
        Message(
            "tool",
            tool_results=[
                ToolResult("abc", "get_quote", {"price": 1}),
                ToolResult(f"{LOCAL_ID_PREFIX}1", "get_quote", {"error": "x"}),
            ],
        ),
        Message("assistant", text="Done."),
    ]
    c = to_gemini_contents(msgs)
    assert [x.role for x in c] == ["user", "model", "user", "model"]
    calls = [p.function_call for p in c[1].parts]
    assert [(f.id, f.name, f.args) for f in calls] == [
        ("abc", "get_quote", {"ticker": "INFY"}),
        (None, "get_quote", {"ticker": "TCS"}),  # local ids never sent to Gemini
    ]
    responses = [p.function_response for p in c[2].parts]
    assert [(r.id, r.response) for r in responses] == [
        ("abc", {"price": 1}),
        (None, {"error": "x"}),
    ]
    assert c[3].parts[0].text == "Done."


def test_provider_raw_is_sent_verbatim():
    raw = types.Content(role="model", parts=[types.Part(text="t", thought_signature=b"sig")])
    c = to_gemini_contents([Message("assistant", text="ignored", provider_raw=raw)])
    assert c[0] is raw


def test_tools_use_json_schema():
    t = to_gemini_tools([{"name": "f", "description": "d", "parameters": {"type": "object"}}])
    decl = t[0].function_declarations[0]
    assert decl.name == "f" and decl.parameters_json_schema == {"type": "object"}
    assert to_gemini_tools([]) is None


# --- conversion: Gemini -> neutral ------------------------------------------------------


def test_response_with_parallel_calls_skips_thoughts():
    resp = gemini_resp(
        [
            types.Part(text="thinking...", thought=True),
            types.Part(function_call=types.FunctionCall(name="get_quote", args={"ticker": "A"})),
            types.Part(function_call=types.FunctionCall(id="x1", name="get_news", args=None)),
        ]
    )
    r = from_gemini_response(resp, "m")
    assert r.text == ""
    assert [c.name for c in r.tool_calls] == ["get_quote", "get_news"]
    assert r.tool_calls[0].id.startswith(LOCAL_ID_PREFIX) and r.tool_calls[1].id == "x1"
    assert r.tool_calls[1].args == {}
    assert r.usage.input_tokens == 100 and r.usage.thinking_tokens == 7
    assert r.usage.total_tokens == 127
    assert r.message.provider_raw is resp.candidates[0].content


def test_text_response():
    r = from_gemini_response(
        gemini_resp([types.Part(text="Hello "), types.Part(text="there")]), "m"
    )
    assert r.text == "Hello there" and r.tool_calls == []


def test_empty_response_raises():
    with pytest.raises(LLMError, match="no answer"):
        from_gemini_response(gemini_resp([], candidates=False), "m")


# --- retries -------------------------------------------------------------------------------


def api_error(code, delay=None, quota_id=None, limit="20", model="gemini-x-flash"):
    details = []
    if quota_id:
        details.append(
            {
                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [
                    {
                        "quotaMetric": "generativelanguage.googleapis.com/"
                        "generate_content_free_tier_requests",
                        "quotaId": quota_id,
                        "quotaDimensions": {"location": "global", "model": model},
                        "quotaValue": limit,
                    }
                ],
            }
        )
    if delay:
        details.append({"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay})
    cls = errors.ClientError if code < 500 else errors.ServerError
    return cls(code, {"error": {"code": code, "message": "m", "status": "S", "details": details}})


class FakeModels:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def generate_content(self, model, contents, config):
        self.calls.append(config)
        o = self.outcomes.pop(0)
        if isinstance(o, Exception):
            raise o
        return o


def client_with(outcomes):
    sleeps = []
    fake = type("C", (), {})()
    fake.models = FakeModels(outcomes)
    return GeminiClient("k", client=fake, sleep=sleeps.append), fake.models, sleeps


def test_retries_then_succeeds_using_server_delay():
    ok = gemini_resp([types.Part(text="hi")])
    client, models, sleeps = client_with([api_error(429, "17s"), api_error(503), ok])
    r = client.generate("m", "sys", [Message("user", text="q")], tools=None)
    assert r.text == "hi" and sleeps == [17.0, 4.0]


def test_gives_up_after_max_retries():
    client, _, sleeps = client_with([api_error(503)] * 4)
    with pytest.raises(LLMError, match="503"):
        client.generate("m", "s", [Message("user", text="q")])
    assert len(sleeps) == 3


def test_daily_quota_fails_fast_with_clear_message():
    err = api_error(429, "14s", quota_id="GenerateRequestsPerDayPerProjectPerModel-FreeTier")
    client, _, sleeps = client_with([err])
    with pytest.raises(RateLimitError) as info:
        client.generate("m", "s", [Message("user", text="q")])
    e = info.value
    assert e.quota_exhausted and e.scope == "day" and e.limit == "20"
    assert "daily request quota used up for gemini-x-flash (limit 20)" in str(e)
    assert "13:30 IST" in str(e)
    assert sleeps == []  # no point retrying today


def test_per_minute_limit_retried_then_reported():
    err = api_error(429, "7s", quota_id="GenerateRequestsPerMinutePerProjectPerModel-FreeTier")
    ok = gemini_resp([types.Part(text="ok")])
    client, _, sleeps = client_with([err, ok])
    assert client.generate("m", "s", [Message("user", text="q")]).text == "ok"
    assert sleeps == [7.0]
    client, _, _ = client_with([err] * 4)
    with pytest.raises(RateLimitError) as info:
        client.generate("m", "s", [Message("user", text="q")])
    assert info.value.scope == "minute" and not info.value.quota_exhausted
    assert "per-minute request limit hit" in str(info.value) and "LLM_MAX_RPM" in str(info.value)


def test_long_retry_delay_gives_up():
    client, _, sleeps = client_with([api_error(429, "3600s")])
    with pytest.raises(RateLimitError, match="retry in ~3600s"):
        client.generate("m", "s", [Message("user", text="q")])
    assert sleeps == []


def test_quota_info_parsing():
    details = api_error(429, "2s", quota_id="GenerateRequestsPerMinutePerProjectPerModel").details
    q = quota_info(details)
    assert (q.scope, q.limit, q.model, q.retry_after) == ("minute", "20", "gemini-x-flash", 2.0)
    assert quota_info(None) == QuotaInfo(None, None, None, None)


def test_client_side_pacing():
    t = [100.0]
    sleeps = []

    def sleep(x):
        sleeps.append(x)
        t[0] += x

    ok = gemini_resp([types.Part(text="ok")])
    fake = type("C", (), {})()
    fake.models = FakeModels([ok, ok, ok])
    client = GeminiClient("k", client=fake, sleep=sleep, max_rpm=10, clock=lambda: t[0])
    client.generate("m", "s", [Message("user", text="q")])  # first call: no wait
    t[0] += 2.0
    client.generate("m", "s", [Message("user", text="q")])  # 2s later: wait 4s more
    t[0] += 30.0
    client.generate("m", "s", [Message("user", text="q")])  # long gap: no wait
    assert sleeps == [4.0]


@pytest.mark.parametrize("code, msg", [(400, "400"), (403, "API key"), (404, "model not found")])
def test_non_retryable_errors(code, msg):
    client, _, sleeps = client_with([api_error(code)])
    with pytest.raises(LLMError, match=msg):
        client.generate("m", "s", [Message("user", text="q")])
    assert sleeps == []


def test_network_error_retried():
    ok = gemini_resp([types.Part(text="ok")])
    client, _, sleeps = client_with([ConnectionError(), ok])
    assert client.generate("m", "s", [Message("user", text="q")]).text == "ok"
    assert sleeps == [2.0]


def test_config_disables_afc_and_sets_tool_mode():
    tools = [{"name": "f", "description": "d", "parameters": {"type": "object"}}]
    ok = gemini_resp([types.Part(text="ok")])
    client, models, _ = client_with([ok, ok])
    client.generate("m", "sys", [Message("user", text="q")], tools=tools)
    client.generate("m", "sys", [Message("user", text="q")], tools=tools, tool_mode="none")
    auto, none = models.calls
    assert auto.automatic_function_calling.disable is True
    assert auto.tool_config.function_calling_config.mode == "AUTO"
    assert none.tool_config.function_calling_config.mode == "NONE"
    assert auto.system_instruction == "sys"


def test_retry_delay_parsing():
    assert retry_delay({"error": {"details": [{"retryDelay": "1.5s"}]}}) == 1.5
    assert retry_delay({"error": {}}) is None
    assert retry_delay(None) is None


# --- FakeLLM ---------------------------------------------------------------------------------


def test_fake_llm_records_and_replays():
    fake = FakeLLM([FakeLLM.call(("get_quote", {"ticker": "A"})), FakeLLM.reply("done")])
    msgs = [Message("user", text="q")]
    r1 = fake.generate("m", "s", msgs, tools=[{"name": "get_quote"}])
    msgs.append(r1.message)  # mutating after the call must not change the record
    r2 = fake.generate("m", "s", msgs, tool_mode="none")
    assert r1.tool_calls[0].name == "get_quote" and r2.text == "done"
    assert len(fake.requests[0]["messages"]) == 1
    assert fake.requests[1]["tool_mode"] == "none"
    with pytest.raises(AssertionError, match="exhausted"):
        fake.generate("m", "s", msgs)
