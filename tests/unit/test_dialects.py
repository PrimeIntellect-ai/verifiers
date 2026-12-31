"""Each dialect imposes the eval's sampling in its native request shape, replacing the
harness's own values, and parses the same shape back for the trace."""

import json
from types import SimpleNamespace

import httpx
import openai
import pytest

import verifiers.v1 as vf
from verifiers.v1.configs.runtime import NetworkPolicyConfig
from verifiers.v1.configs.sampling import SamplingConfig
from verifiers.v1.dialects import (
    AnthropicDialect,
    ChatDialect,
    GeminiGenerateContentDialect,
    GeminiInteractionsDialect,
    ResponsesDialect,
)
from verifiers.v1.errors import ProviderError
from verifiers.v1.types import (
    AssistantMessage,
    ImageUrlContentPart,
    ImageUrlSource,
    SystemMessage,
    TextContentPart,
    ToolCall,
    ToolMessage,
    UserMessage,
)

SAMPLING = SamplingConfig(temperature=0.3, top_p=0.9, reasoning_effort="low")


@pytest.mark.parametrize(
    "dialect,body,read",
    [
        (
            ChatDialect(),
            {"temperature": 1.0, "top_p": 1.0, "reasoning_effort": "high"},
            lambda body: (
                body["temperature"],
                body["top_p"],
                body["reasoning_effort"],
            ),
        ),
        (
            ResponsesDialect(),
            {
                "temperature": 1.0,
                "top_p": 1.0,
                "reasoning": {"effort": "high", "summary": "detailed"},
            },
            lambda body: (
                body["temperature"],
                body["top_p"],
                body["reasoning"]["effort"],
            ),
        ),
        (
            AnthropicDialect(),
            {"temperature": 1.0, "top_p": 1.0, "output_config": {"effort": "high"}},
            lambda body: (
                body["temperature"],
                body["top_p"],
                body["output_config"]["effort"],
            ),
        ),
        (
            GeminiInteractionsDialect(),
            {
                "generation_config": {
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "thinking_level": "high",
                    "thinking_summaries": "auto",
                }
            },
            lambda body: (
                body["generation_config"]["temperature"],
                body["generation_config"]["top_p"],
                body["generation_config"]["thinking_level"],
            ),
        ),
        (
            GeminiGenerateContentDialect(),
            {
                "generationConfig": {
                    "temperature": 1.0,
                    "topP": 1.0,
                    "thinkingConfig": {
                        "thinkingLevel": "HIGH",
                        "includeThoughts": True,
                    },
                }
            },
            lambda body: (
                body["generationConfig"]["temperature"],
                body["generationConfig"]["topP"],
                body["generationConfig"]["thinkingConfig"]["thinkingLevel"].lower(),
            ),
        ),
    ],
    ids=[
        "chat",
        "responses",
        "anthropic",
        "gemini_interactions",
        "gemini_generate_content",
    ],
)
def test_apply_overrides_sampling(dialect, body, read):
    sent = dialect.apply_overrides(body, "m", SAMPLING)
    assert read(sent) == (0.3, 0.9, "low")
    parsed = dialect.parse_sampling(sent)
    assert (parsed.temperature, parsed.top_p, parsed.reasoning_effort) == (
        0.3,
        0.9,
        "low",
    )


def test_apply_overrides_keeps_other_reasoning_fields():
    body = {"reasoning": {"effort": "high", "summary": "detailed"}}
    sent = ResponsesDialect().apply_overrides(body, "m", SAMPLING)
    assert sent["reasoning"] == {"effort": "low", "summary": "detailed"}


@pytest.mark.parametrize(
    ("body", "limit"),
    [
        ({"max_completion_tokens": 16384}, {"max_completion_tokens": 8192}),
        ({"max_tokens": 16384}, {"max_tokens": 8192}),
        ({"max_tokens": 16384, "max_completion_tokens": 16384}, {"max_tokens": 8192}),
        ({}, {"max_tokens": 8192}),
    ],
    ids=["max_completion_tokens", "max_tokens", "both", "neither"],
)
def test_chat_apply_overrides_keeps_the_harness_max_tokens_field(body, limit):
    sent = ChatDialect().apply_overrides(body, "m", SamplingConfig(max_tokens=8192))
    keys = ("max_tokens", "max_completion_tokens")
    assert {key: sent[key] for key in keys if key in sent} == limit
    assert ChatDialect().parse_sampling(sent).max_tokens == 8192


@pytest.mark.parametrize(
    ("model", "expects_reasoning"),
    [
        ("gpt-6-luna", True),
        ("openai/gpt-6-luna", True),
        ("gpt-6-chat", False),
        ("anthropic/gpt-6-proxy", False),
    ],
)
def test_responses_apply_overrides_gpt6_reasoning_models(
    model: str, expects_reasoning: bool
):
    sent = ResponsesDialect().apply_overrides({"input": []}, model, SamplingConfig())
    if expects_reasoning:
        assert "reasoning.encrypted_content" in sent.get("include", [])
        assert sent["reasoning"]["summary"] == "auto"
    else:
        assert "include" not in sent
        assert "reasoning" not in sent


@pytest.mark.parametrize(
    ("body", "sampling", "authoritative", "expected_gen_config"),
    [
        (
            {
                "generation_config": {
                    "max_output_tokens": 100,
                    "top_p": 0.2,
                    "top_k": 5,
                    "stop_sequences": ["END"],
                    "seed": 7,
                }
            },
            SamplingConfig(
                max_tokens=500, top_p=0.9, top_k=40, stop_sequences=["STOP"]
            ),
            False,
            {
                "maxOutputTokens": 500,
                "topP": 0.9,
                "topK": 40,
                "stopSequences": ["STOP"],
                "seed": 7,
            },
        ),
        (
            {"generationConfig": {"top_k": 5, "stop_sequences": ["END"]}},
            SamplingConfig(top_k=40, stop_sequences=["STOP"]),
            True,
            {"topK": 40, "stopSequences": ["STOP"]},
        ),
        (
            {"generationConfig": {"top_p": 0.2, "max_output_tokens": 100}},
            SamplingConfig(),
            False,
            {"top_p": 0.2, "max_output_tokens": 100},
        ),
        (
            {
                "generationConfig": {
                    "thinking_config": {
                        "thinking_level": "HIGH",
                        "include_thoughts": False,
                    }
                }
            },
            SamplingConfig(
                reasoning_effort="low", thinkingConfig={"includeThoughts": True}
            ),
            False,
            {
                "thinkingConfig": {
                    "thinkingLevel": "LOW",
                    "includeThoughts": True,
                }
            },
        ),
        (
            {"generationConfig": {"thinkingConfig": {"thinking_budget": 1024}}},
            SamplingConfig(thinkingConfig={"thinkingBudget": 2048}),
            False,
            {"thinkingConfig": {"thinkingBudget": 2048}},
        ),
        (
            {
                "generationConfig": {
                    "presence_penalty": 0.1,
                    "response_mime_type": "text/plain",
                }
            },
            SamplingConfig(
                presencePenalty=0.5,
                generationConfig={"responseMimeType": "application/json"},
            ),
            False,
            {
                "presencePenalty": 0.5,
                "responseMimeType": "application/json",
            },
        ),
        (
            {},
            SamplingConfig(max_tokens=500, generationConfig={"max_output_tokens": 200}),
            False,
            {"maxOutputTokens": 500},
        ),
        (
            {
                "generationConfig": {
                    "temperature": 0.7,
                    "top_p": 0.2,
                    "max_output_tokens": 100,
                    "top_k": 5,
                    "stop_sequences": ["END"],
                    "thinking_config": {
                        "thinking_level": "HIGH",
                        "include_thoughts": True,
                    },
                }
            },
            SamplingConfig(),
            True,
            {
                "top_k": 5,
                "stop_sequences": ["END"],
                "thinkingConfig": {"include_thoughts": True},
            },
        ),
        (
            {
                "generationConfig": {
                    "frequencyPenalty": 0.1,
                    "responseLogprobs": False,
                }
            },
            SamplingConfig(
                frequency_penalty=0.5,
                generationConfig={"response_logprobs": True},
            ),
            False,
            {
                "frequency_penalty": 0.5,
                "response_logprobs": True,
            },
        ),
    ],
    ids=[
        "scalar_non_authoritative",
        "scalar_authoritative",
        "empty_sampling_preserves_caller_keys",
        "thinking_level_and_include_thoughts",
        "thinking_budget_alias",
        "extra_gen_config_aliases",
        "max_tokens_overrides_nested_snake_case",
        "empty_sampling_authoritative_strips_owned_snake_case",
        "snake_case_overlay_drops_camel_case_body_keys",
    ],
)
def test_gemini_generate_content_apply_overrides_dedups_aliases(
    body: dict,
    sampling: SamplingConfig,
    authoritative: bool,
    expected_gen_config: dict,
) -> None:
    dialect = GeminiGenerateContentDialect()
    sent = dialect.apply_overrides(
        body, "gemini-3.8-flash", sampling, authoritative=authoritative
    )
    assert "generation_config" not in sent
    assert sent["generationConfig"] == expected_gen_config
    if "maxOutputTokens" in expected_gen_config:
        parsed = dialect.parse_sampling(sent)
        assert parsed.max_tokens == expected_gen_config["maxOutputTokens"]
        if "topP" in expected_gen_config:
            assert parsed.top_p == expected_gen_config["topP"]
        if "topK" in expected_gen_config:
            assert parsed.top_k == expected_gen_config["topK"]
        if "stopSequences" in expected_gen_config:
            assert parsed.stop_sequences == expected_gen_config["stopSequences"]
        if "seed" in expected_gen_config:
            assert parsed.seed == expected_gen_config["seed"]


def test_gemini_generate_content_apply_overrides_pops_both_config_aliases() -> None:
    dialect = GeminiGenerateContentDialect()
    sent = dialect.apply_overrides(
        {"contents": []},
        "gemini-3.8-flash",
        SamplingConfig(
            generationConfig={"topK": 10},
            generation_config={"seed": 7},
            thinkingConfig={"thinkingLevel": "LOW"},
            thinking_config={"thinking_budget": 512},
            toolConfig={"functionCallingConfig": {"mode": "ANY"}},
            tool_config={"function_calling_config": {"mode": "NONE"}},
        ),
        authoritative=False,
    )
    assert "generation_config" not in sent
    assert "tool_config" not in sent
    assert sent["generationConfig"] == {
        "topK": 10,
        "thinkingConfig": {"thinkingLevel": "LOW"},
    }
    assert sent["toolConfig"] == {"functionCallingConfig": {"mode": "ANY"}}


def conversation(turns: int) -> list[dict]:
    messages: list[dict] = [{"role": "system", "content": "s"}]
    for turn in range(turns):
        messages.append({"role": "user", "content": f"q{turn}"})
        messages.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_{turn}",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": '{"a": 1}'},
                    }
                ],
            }
        )
        # Tool results arrive unnamed: the parse names them from their call.
        messages.append(
            {"role": "tool", "tool_call_id": f"call_{turn}", "content": f"r{turn}"}
        )
    return messages


def test_chat_parse_request_reuses_the_last_requests_equal_prefix():
    """A harness re-sends its whole conversation every turn: the messages it begins with,
    equal as sent to the last request's, are that request's parse; the rest parse as before,
    tool results named from calls anywhere in the conversation."""
    dialect = ChatDialect()
    first = conversation(2)
    last = (first, dialect.parse_request({"messages": first}).messages)
    grown = conversation(3)
    request = dialect.parse_request({"messages": grown}, last)
    assert request == dialect.parse_request({"messages": grown})
    assert all(a is b for a, b in zip(request.messages, last[1]))
    assert request.messages[-1].name == "lookup"
    # An edited earlier message parses from there on, whatever follows it.
    edited = [*grown[:2], {"role": "user", "content": "q0, edited"}, *grown[3:]]
    request = dialect.parse_request({"messages": edited}, last)
    assert request == dialect.parse_request({"messages": edited})
    assert request.messages[0] is last[1][0]
    assert all(a is not b for a, b in zip(request.messages[2:], last[1][2:]))


def test_message_hash_is_kept_with_the_message():
    from verifiers.v1 import graph

    messages = ChatDialect().parse_request({"messages": conversation(2)}).messages
    for message in messages:
        assert graph.message_hash(message) == graph._message_hash(message)
        assert graph.message_hash(message) == graph._message_hash(message)
    assert all(id(message) in graph._HASHES for message in messages)
    keys = [id(message) for message in messages]
    del message, messages
    assert not any(key in graph._HASHES for key in keys)


@pytest.mark.parametrize(
    "status,kind",
    [(502, "server_error"), (429, "rate_limit_error"), (400, "invalid_request_error")],
)
@pytest.mark.parametrize(
    "dialect", [ChatDialect(), ResponsesDialect()], ids=["chat", "responses"]
)
async def test_committed_stream_error_keeps_its_status(dialect, status, kind):
    """A turn that fails after its stream is committed (HTTP 200 sent, keepalives flowing)
    reaches the harness's OpenAI SDK as an error carrying the status it would have had, so
    the harness retries a 5xx or 429 and not a 4xx."""
    error = dialect.error_body("upstream failed", status_code=status)
    events = dialect.stream_keepalive(True) + dialect.stream_error(
        error, status_code=status
    )

    def serve(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"Content-Type": "text/event-stream"}, content=events
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(serve))
    async with openai.AsyncOpenAI(
        api_key="k", base_url="http://interception/v1", http_client=http_client
    ) as client:
        with pytest.raises(openai.APIError) as raised:
            if isinstance(dialect, ChatDialect):
                stream = await client.chat.completions.create(
                    model="m", messages=[{"role": "user", "content": "q"}], stream=True
                )
            else:
                stream = await client.responses.create(
                    model="m", input="q", stream=True
                )
            async for _ in stream:
                pass
    assert (raised.value.code, raised.value.type) == (status, kind)


def sse(chunk: dict) -> bytes:
    return b"data: " + json.dumps(chunk).encode() + b"\n\n"


@pytest.mark.parametrize(
    "code,status", [("server_error", 502), (500, 500), ("400", 400), (429, 429)]
)
@pytest.mark.parametrize("nested", [False, True])
def test_chat_stream_failure_fails_the_turn(code, status, nested):
    """A mid-stream failure keeps the provider's message and retry status."""
    failure = {"error": {"message": "provider disconnected", "code": code}}
    if nested:
        failure = {"choices": [{"finish_reason": "error", **failure}]}
    parser = ChatDialect().stream_parser()
    parser.feed(
        sse({"choices": [{"index": 0, "delta": {"content": "partial"}}], "id": "c"})
    )
    with pytest.raises(ProviderError, match="provider disconnected") as raised:
        parser.feed(sse(failure))
    assert raised.value.status_code == status


@pytest.mark.parametrize("nested", [False, True])
def test_responses_stream_error_without_terminal_response(nested):
    error = {"message": "slow down", "code": "rate_limit_exceeded"}
    event = {"type": "error", **({"error": error} if nested else error)}
    with pytest.raises(ProviderError, match="slow down") as raised:
        ResponsesDialect().stream_parser().feed(sse(event))
    assert raised.value.status_code == 429


@pytest.mark.parametrize(
    "status,reason", [("completed", "stop"), ("incomplete", "length")]
)
def test_responses_ignores_error_after_terminal_event(status, reason):
    parser = ResponsesDialect().stream_parser()
    response = {"status": status, "output": []}
    parser.feed(sse({"type": f"response.{status}", "response": response}))
    parser.feed(sse({"type": "error", "message": "late relay failure"}))
    assert parser.finish().finish_reason == reason


def test_gemini_interactions_request_response_and_stream():
    """Gemini Interactions parses stateless multi-turn requests (system_instruction,
    thought/model_output/function_call/function_result steps, multimodal parts, tools),
    reassembles SSE streams, and reports disjoint prompt/cached/completion/reasoning usage."""
    dialect = GeminiInteractionsDialect()
    body = {
        "model": "gemini-3.8-flash",
        "store": False,
        "system_instruction": "Be concise.",
        "input": [
            {
                "type": "user_input",
                "content": [
                    {"type": "text", "text": "Inspect this image"},
                    {"type": "image", "mime_type": "image/png", "data": "AA=="},
                ],
            },
            {
                "type": "thought",
                "signature": "sig-1",
                "summary": [{"type": "text", "text": "Need weather."}],
            },
            {
                "type": "function_call",
                "id": "fc_1",
                "name": "get_weather",
                "arguments": {"city": "Paris"},
                "signature": "sig-2",
            },
            {
                "type": "function_result",
                "call_id": "fc_1",
                "name": "get_weather",
                "result": [{"type": "text", "text": '{"temp": 22}'}],
            },
        ],
        "tools": [
            {
                "type": "function",
                "name": "get_weather",
                "description": "Fetch weather",
                "parameters": {"type": "object"},
            },
            {
                "type": "mcp_server",
                "name": "docs",
                "url": "https://mcp.example/sse",
                "headers": {"Authorization": "Bearer secret"},
            },
        ],
    }

    parsed = dialect.parse_request(body)
    assert parsed.messages == [
        SystemMessage(content="Be concise."),
        UserMessage(
            content=[
                TextContentPart(text="Inspect this image"),
                ImageUrlContentPart(
                    image_url=ImageUrlSource(url="data:image/png;base64,AA==")
                ),
            ]
        ),
        AssistantMessage(
            content=None,
            reasoning_content="Need weather.",
            tool_calls=[
                ToolCall(id="fc_1", name="get_weather", arguments='{"city": "Paris"}')
            ],
            provider_state=[
                {
                    "type": "thought",
                    "signature": "sig-1",
                    "summary": [{"type": "text", "text": "Need weather."}],
                },
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "name": "get_weather",
                    "arguments": {"city": "Paris"},
                    "signature": "sig-2",
                },
            ],
        ),
        ToolMessage(tool_call_id="fc_1", name="get_weather", content='{"temp": 22}'),
    ]
    assert [tool.name for tool in parsed.tools or []] == ["get_weather", "docs"]
    assert "headers" not in parsed.tools[1].model_dump()

    # Streaming assembly matches non-streaming parse.
    events = [
        b'event: interaction.created\ndata: {"event_type":"interaction.created","interaction":{"id":"int_1","model":"gemini-3.8-flash","status":"in_progress","created":"2026-06-09T12:00:00Z"}}\n\n',
        b'event: step.start\ndata: {"event_type":"step.start","index":0,"step":{"type":"thought"}}\n\n',
        b'event: step.delta\ndata: {"event_type":"step.delta","index":0,"delta":{"type":"thought_summary","content":{"type":"text","text":"Thinking"}}}\n\n',
        b'event: step.delta\ndata: {"event_type":"step.delta","index":0,"delta":{"type":"thought_signature","signature":"sig-1"}}\n\n',
        b'event: step.stop\ndata: {"event_type":"step.stop","index":0}\n\n',
        b'event: step.start\ndata: {"event_type":"step.start","index":1,"step":{"type":"function_call","id":"fc_2","name":"get_weather","arguments":{}}}\n\n',
        b'event: step.delta\ndata: {"event_type":"step.delta","index":1,"delta":{"type":"arguments_delta","arguments":"{\\"city\\":\\""}}\n\n',
        b'event: step.delta\ndata: {"event_type":"step.delta","index":1,"delta":{"type":"arguments_delta","arguments":"Boston\\"}"}}\n\n',
        b'event: step.stop\ndata: {"event_type":"step.stop","index":1}\n\n',
        b'event: interaction.completed\ndata: {"event_type":"interaction.completed","interaction":{"id":"int_1","status":"requires_action","usage":{"total_input_tokens":100,"total_cached_tokens":40,"total_output_tokens":15,"total_thought_tokens":25,"total_tokens":140}}}\n\n',
    ]
    assert not dialect.is_terminal_event(events[0])
    assert dialect.is_terminal_event(events[-1])

    parser = dialect.stream_parser()
    for chunk in events:
        parser.feed(chunk)
    streamed = parser.finish()
    non_streamed = dialect.parse_response(dialect.validate_response(streamed.raw))
    assert streamed.model_dump() == non_streamed.model_dump()
    assert streamed.finish_reason == "tool_calls"
    assert streamed.message.reasoning_content == "Thinking"
    assert streamed.message.tool_calls == [
        ToolCall(id="fc_2", name="get_weather", arguments='{"city": "Boston"}')
    ]
    assert streamed.usage is not None
    assert (
        streamed.usage.prompt_tokens,
        streamed.usage.cached_input_tokens,
        streamed.usage.completion_tokens,
        streamed.usage.reasoning_tokens,
    ) == (60, 40, 40, 25)

    # Regression checks: preserve full dict function_result, handle unhashable `type`,
    # keep interleaved text/media order in SSE, and omit `thinking_level` for `none`.
    extra_body = {
        "model": "gemini-3.8-flash",
        "input": [
            {
                "type": "function_result",
                "call_id": "fc_extra",
                "name": "tool",
                "result": {"content": ["a"], "status": "ok", "retry": False},
            },
            {
                "type": "function_result",
                "call_id": "fc_unhashable",
                "name": "tool",
                "result": {"type": ["list", "value"], "ok": True},
            },
        ],
    }
    extra_parsed = dialect.parse_request(extra_body)
    assert extra_parsed.messages == [
        ToolMessage(
            tool_call_id="fc_extra",
            name="tool",
            content='{"content": ["a"], "status": "ok", "retry": false}',
        ),
        ToolMessage(
            tool_call_id="fc_unhashable",
            name="tool",
            content='{"type": ["list", "value"], "ok": true}',
        ),
    ]
    _, extra_paths = dialect.mediate_external_capabilities(
        extra_body, NetworkPolicyConfig(allow=[])
    )
    assert extra_paths == []

    interleaved = dialect.stream_parser()
    for chunk in [
        b'event: interaction.created\ndata: {"event_type":"interaction.created","interaction":{"id":"int_m","model":"gemini-3.8-flash","status":"in_progress"}}\n\n',
        b'event: step.start\ndata: {"event_type":"step.start","index":0,"step":{"type":"model_output"}}\n\n',
        b'event: step.delta\ndata: {"event_type":"step.delta","index":0,"delta":{"type":"text","text":"before "}}\n\n',
        b'event: step.delta\ndata: {"event_type":"step.delta","index":0,"delta":{"type":"text","text":"image"}}\n\n',
        b'event: step.delta\ndata: {"event_type":"step.delta","index":0,"delta":{"type":"image","mime_type":"image/png","data":"AA=="}}\n\n',
        b'event: step.delta\ndata: {"event_type":"step.delta","index":0,"delta":{"type":"text","text":"after"}}\n\n',
        b'event: step.stop\ndata: {"event_type":"step.stop","index":0}\n\n',
        b'event: interaction.completed\ndata: {"event_type":"interaction.completed","interaction":{"id":"int_m","status":"completed"}}\n\n',
    ]:
        interleaved.feed(chunk)
    interleaved_resp = interleaved.finish()
    assert interleaved_resp.raw is not None
    assert interleaved_resp.raw["steps"][0]["content"] == [
        {"type": "text", "text": "before image"},
        {"type": "image", "mime_type": "image/png", "data": "AA=="},
        {"type": "text", "text": "after"},
    ]

    no_thinking = dialect.apply_overrides(
        {"generation_config": {"thinking_level": "high"}},
        "gemini-3.8-flash",
        SamplingConfig(reasoning_effort="none"),
    )
    assert "thinking_level" not in (no_thinking.get("generation_config") or {})

    # Error events fail the stream with the mapped status.
    failing = dialect.stream_parser()
    with pytest.raises(ProviderError) as raised:
        failing.feed(
            dialect.stream_error(
                dialect.error_body("slow down", status_code=429), status_code=429
            )
        )
    assert raised.value.status_code == 429


def test_gemini_interactions_rewrites_and_mediation():
    dialect = GeminiInteractionsDialect()
    body = {
        "model": "gemini-3.8-flash",
        "previous_interaction_id": "int_prev",
        "input": [
            {
                "type": "user_input",
                "content": [
                    {"type": "text", "text": "hello"},
                    {"type": "image", "uri": "https://blocked.example/a.png"},
                ],
            },
            {
                "type": "function_result",
                "call_id": "fc_1",
                "name": "fetch",
                "result": [{"type": "text", "text": "old result"}],
            },
        ],
        "tools": [
            {"type": "function", "name": "fetch", "parameters": {}},
            {"type": "google_search"},
        ],
        "generation_config": {
            "tool_choice": {
                "allowed_tools": {"mode": "any", "tools": ["google_search"]}
            }
        },
    }
    mediated, paths = dialect.mediate_external_capabilities(
        body, NetworkPolicyConfig(allow=["allowed.example"])
    )
    assert "previous_interaction_id" not in mediated
    assert [tool["type"] for tool in mediated["tools"]] == ["function"]
    assert "tool_choice" not in mediated["generation_config"]
    assert "previous_interaction_id" in paths
    assert "tools[1].type" in paths
    assert "input[0].content[1].uri" in paths
    assert "generation_config.tool_choice" in paths

    # Rewriting user and tool messages patches the native Interactions steps.
    before = dialect.parse_request(mediated)
    after = before.model_copy(
        update={
            "messages": [
                UserMessage(content="patched user"),
                ToolMessage(
                    tool_call_id="fc_1", name="fetch", content="patched result"
                ),
            ]
        }
    )
    dialect.rewrite_request(mediated, before, after)
    assert dialect.parse_request(mediated).messages == after.messages

    # Response rewrite + stream_events round-trip through the stream parser.
    raw = {
        "id": "int_2",
        "model": "gemini-3.8-flash",
        "status": "requires_action",
        "steps": [
            {"type": "function_call", "id": "fc_1", "name": "fetch", "arguments": {}}
        ],
        "usage": {"total_input_tokens": 10, "total_output_tokens": 5},
    }
    dialect.rewrite_response(raw, "blocked")
    parser = dialect.stream_parser()
    for event in dialect.stream_events(raw):
        parser.feed(event)
    rebuilt = parser.finish()
    assert rebuilt.message == AssistantMessage(content="blocked")
    assert rebuilt.finish_reason == "stop"


def test_gemini_generate_content_request_response_and_stream():
    """Gemini generateContent parses systemInstruction, contents (text, inlineData,
    thought + thoughtSignature, functionCall, functionResponse), tools, and SSE chunks,
    and resolves model/streaming at the URL path while stripping `model` from the body."""
    dialect = GeminiGenerateContentDialect()
    assert dialect.streaming(
        {}, "/v1beta/models/gemini-3.8-flash:streamGenerateContent"
    )
    assert not dialect.streaming({}, "/v1beta/models/gemini-3.8-flash:generateContent")
    assert (
        dialect.resolve_upstream_path("models/gemini-3.8-flash", streaming=True)
        == "/v1beta/models/gemini-3.8-flash:streamGenerateContent?alt=sse"
    )
    assert (
        dialect.resolve_upstream_path("gemini-3.8-flash", streaming=False)
        == "/v1beta/models/gemini-3.8-flash:generateContent"
    )
    assert (
        dialect.resolve_upstream_path(
            "gemini-3.8-flash", route="/v1beta/models/{model:.+}:countTokens"
        )
        == "/v1beta/models/gemini-3.8-flash:countTokens"
    )
    assert (
        dialect.request_model(
            SimpleNamespace(
                path="/v1beta/models/gemini-api://127.0.0.1:1/models/disabled:generateContent"
            ),
            {},
        )
        == "gemini-api://127.0.0.1:1/models/disabled"
    )
    assert "model" not in dialect.prepare_upstream_body(
        {"model": "gemini-3.8-flash", "contents": []}
    )

    body = {
        "systemInstruction": {"parts": [{"text": "Be brief."}]},
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": "Check this"},
                    {"inlineData": {"mimeType": "image/png", "data": "AA=="}},
                ],
            },
            {
                "role": "model",
                "parts": [
                    {"text": "Need weather", "thought": True, "thoughtSignature": "s1"},
                    {
                        "functionCall": {
                            "id": "call_1",
                            "name": "get_weather",
                            "args": {"city": "Paris"},
                        },
                        "thoughtSignature": "s2",
                    },
                ],
            },
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "id": "call_1",
                            "name": "get_weather",
                            "response": {"output": '{"temp": 22}'},
                        }
                    }
                ],
            },
        ],
        "tools": [
            {
                "functionDeclarations": [
                    {
                        "name": "get_weather",
                        "description": "Fetch weather",
                        "parametersJsonSchema": {"type": "object"},
                    }
                ]
            },
            {"googleSearch": {}},
        ],
    }

    parsed = dialect.parse_request(body)
    assert parsed.messages == [
        SystemMessage(content="Be brief."),
        UserMessage(
            content=[
                TextContentPart(text="Check this"),
                ImageUrlContentPart(
                    image_url=ImageUrlSource(url="data:image/png;base64,AA==")
                ),
            ]
        ),
        AssistantMessage(
            content=None,
            reasoning_content="Need weather",
            tool_calls=[
                ToolCall(id="call_1", name="get_weather", arguments='{"city": "Paris"}')
            ],
            provider_state=[
                {"text": "Need weather", "thought": True, "thoughtSignature": "s1"},
                {
                    "functionCall": {
                        "id": "call_1",
                        "name": "get_weather",
                        "args": {"city": "Paris"},
                    },
                    "thoughtSignature": "s2",
                },
            ],
        ),
        ToolMessage(tool_call_id="call_1", name="get_weather", content='{"temp": 22}'),
    ]
    assert [tool.name for tool in parsed.tools or []] == [
        "get_weather",
        "googleSearch",
    ]

    # SSE chunks merge adjacent thought/text deltas and preserve functionCall parts.
    chunks = [
        sse(
            {
                "responseId": "resp_1",
                "modelVersion": "gemini-3.8-flash",
                "candidates": [
                    {
                        "index": 0,
                        "content": {
                            "role": "model",
                            "parts": [{"text": "Think ", "thought": True}],
                        },
                    }
                ],
            }
        ),
        sse(
            {
                "responseId": "resp_1",
                "modelVersion": "gemini-3.8-flash",
                "candidates": [
                    {
                        "index": 0,
                        "content": {
                            "role": "model",
                            "parts": [
                                {
                                    "text": "hard",
                                    "thought": True,
                                    "thoughtSignature": "sig-t",
                                },
                                {
                                    "functionCall": {
                                        "id": "call_2",
                                        "name": "get_weather",
                                        "args": {"city": "Boston"},
                                    }
                                },
                            ],
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 100,
                    "cachedContentTokenCount": 30,
                    "candidatesTokenCount": 15,
                    "thoughtsTokenCount": 25,
                    "totalTokenCount": 140,
                },
            }
        ),
    ]
    assert not dialect.is_terminal_event(chunks[0])
    assert dialect.is_terminal_event(chunks[1])

    parser = dialect.stream_parser()
    for chunk in chunks:
        parser.feed(chunk)
    streamed = parser.finish()
    non_streamed = dialect.parse_response(dialect.validate_response(streamed.raw))
    assert streamed.model_dump() == non_streamed.model_dump()
    assert streamed.finish_reason == "tool_calls"
    assert streamed.message.reasoning_content == "Think hard"
    assert streamed.message.tool_calls == [
        ToolCall(id="call_2", name="get_weather", arguments='{"city": "Boston"}')
    ]
    assert streamed.usage is not None
    assert (
        streamed.usage.prompt_tokens,
        streamed.usage.cached_input_tokens,
        streamed.usage.completion_tokens,
        streamed.usage.reasoning_tokens,
    ) == (70, 30, 40, 25)

    # Regression checks: explicit functionResponse id consumes its pending call id,
    # distinct thoughtSignatures stay separate during streaming, prompt-blocked streams
    # fail instead of committing empty replies, and reasoning_effort="none" omits thinkingLevel.
    mixed_ids = dialect.parse_request(
        {
            "contents": [
                {
                    "role": "model",
                    "parts": [
                        {"functionCall": {"id": "c1", "name": "f", "args": {}}},
                        {"functionCall": {"id": "c2", "name": "f", "args": {}}},
                    ],
                },
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "id": "c1",
                                "name": "f",
                                "response": {"output": "r1"},
                            }
                        },
                        {
                            "functionResponse": {
                                "name": "f",
                                "response": {"output": "r2"},
                            }
                        },
                    ],
                },
            ]
        }
    )
    assert [m.tool_call_id for m in mixed_ids.messages[1:]] == ["c1", "c2"]

    sig_parser = dialect.stream_parser()
    for chunk in [
        sse(
            {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [{"text": "A", "thoughtSignature": "sig-a"}],
                        }
                    }
                ]
            }
        ),
        sse(
            {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [{"text": "B", "thoughtSignature": "sig-b"}],
                        },
                        "finishReason": "STOP",
                    }
                ]
            }
        ),
    ]:
        sig_parser.feed(chunk)
    sig_resp = sig_parser.finish()
    assert sig_resp.raw is not None
    assert sig_resp.raw["candidates"][0]["content"]["parts"] == [
        {"text": "A", "thoughtSignature": "sig-a"},
        {"text": "B", "thoughtSignature": "sig-b"},
    ]
    assert sig_resp.message.provider_state == [
        {"thoughtSignature": "sig-a"},
        {"thoughtSignature": "sig-b"},
    ]

    blocked_parser = dialect.stream_parser()
    blocked_parser.feed(sse({"promptFeedback": {"blockReason": "SAFETY"}}))
    with pytest.raises(ProviderError, match="SAFETY") as blocked_err:
        blocked_parser.finish()
    assert blocked_err.value.status_code == 400

    no_thinking = dialect.apply_overrides(
        {
            "generationConfig": {
                "thinkingConfig": {
                    "thinkingLevel": "HIGH",
                    "thinkingBudget": 1024,
                    "includeThoughts": True,
                }
            }
        },
        "gemini-3.8-flash",
        SamplingConfig(reasoning_effort="none"),
    )
    assert no_thinking["generationConfig"]["thinkingConfig"] == {
        "includeThoughts": True
    }
    override_budget = dialect.apply_overrides(
        {"generationConfig": {"thinkingConfig": {"thinkingBudget": 1024}}},
        "gemini-3.8-flash",
        SamplingConfig(reasoning_effort="low"),
        authoritative=False,
    )
    assert override_budget["generationConfig"]["thinkingConfig"] == {
        "thinkingLevel": "LOW"
    }
    nested_sampling = dialect.apply_overrides(
        {"generationConfig": {"thinkingConfig": {"thinkingBudget": 1024}}},
        "gemini-3.8-flash",
        SamplingConfig(
            generationConfig={"thinkingConfig": {"thinkingLevel": "MEDIUM"}}
        ),
        authoritative=False,
    )
    assert nested_sampling["generationConfig"]["thinkingConfig"] == {
        "thinkingLevel": "MEDIUM"
    }

    # Error SSE chunk fails with mapped status.
    failing = dialect.stream_parser()
    with pytest.raises(ProviderError) as raised:
        failing.feed(
            dialect.stream_error(
                dialect.error_body("rate limited", status_code=429), status_code=429
            )
        )
    assert raised.value.status_code == 429


def test_gemini_generate_content_rewrites_and_mediation():
    dialect = GeminiGenerateContentDialect()
    body = {
        "cachedContent": "cachedContents/abc",
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": "hi"},
                    {
                        "fileData": {
                            "mimeType": "image/png",
                            "fileUri": "https://blocked.example/a.png",
                        }
                    },
                ],
            },
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "id": "c1",
                            "name": "fetch",
                            "response": {"output": "old"},
                        }
                    }
                ],
            },
        ],
        "tools": [
            {
                "functionDeclarations": [{"name": "fetch", "parameters": {}}],
                "googleSearch": {},
            },
            {"urlContext": {}},
        ],
        "toolConfig": {
            "functionCallingConfig": {
                "mode": "ANY",
                "allowedFunctionNames": ["missing"],
            }
        },
    }
    mediated, paths = dialect.mediate_external_capabilities(
        body, NetworkPolicyConfig(allow=["allowed.example"])
    )
    assert "cachedContent" not in mediated
    assert mediated["tools"] == [
        {"functionDeclarations": [{"name": "fetch", "parameters": {}}]}
    ]
    assert "functionCallingConfig" not in mediated["toolConfig"]
    assert "cachedContent" in paths
    assert "contents[0].parts[1].fileData.fileUri" in paths
    assert "tools[0].googleSearch" in paths
    assert "tools[1].urlContext" in paths
    assert "toolConfig.functionCallingConfig" in paths

    before = dialect.parse_request(mediated)
    after = before.model_copy(
        update={
            "messages": [
                UserMessage(content="patched user"),
                ToolMessage(tool_call_id="c1", name="fetch", content="patched tool"),
            ]
        }
    )
    dialect.rewrite_request(mediated, before, after)
    assert dialect.parse_request(mediated).messages == after.messages

    raw = {
        "responseId": "resp_2",
        "modelVersion": "gemini-3.8-flash",
        "candidates": [
            {
                "index": 0,
                "content": {
                    "role": "model",
                    "parts": [
                        {"functionCall": {"id": "c1", "name": "fetch", "args": {}}}
                    ],
                },
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5},
    }
    dialect.rewrite_response(raw, "blocked")
    parser = dialect.stream_parser()
    for event in dialect.stream_events(raw):
        parser.feed(event)
    rebuilt = parser.finish()
    assert rebuilt.message == AssistantMessage(content="blocked")
    assert rebuilt.finish_reason == "stop"


def claude_message(stop_reason: str) -> dict:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude",
        "content": [{"type": "text", "text": "partial answer"}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 199990, "output_tokens": 10},
    }


@pytest.mark.parametrize("streamed", [False, True], ids=["json", "stream"])
def test_claude_reply_that_filled_the_context_window_is_truncated(streamed):
    """A Claude reply that stopped at the model's context window is cut off, as one that hit
    max_tokens is, so the trace it ends counts as truncated."""
    dialect = AnthropicDialect()
    raw = claude_message("model_context_window_exceeded")
    if streamed:
        # Claude's own stream: the stop reason arrives in message_delta.
        events = [
            ("message_start", {"message": {**raw, "content": [], "stop_reason": None}}),
            (
                "content_block_start",
                {"index": 0, "content_block": {"type": "text", "text": ""}},
            ),
            (
                "content_block_delta",
                {"index": 0, "delta": {"type": "text_delta", "text": "partial answer"}},
            ),
            ("content_block_stop", {"index": 0}),
            (
                "message_delta",
                {
                    "delta": {"stop_reason": raw["stop_reason"], "stop_sequence": None},
                    "usage": {"output_tokens": 10},
                },
            ),
            ("message_stop", {}),
        ]
        parser = dialect.stream_parser()
        for kind, payload in events:
            data = json.dumps({"type": kind, **payload})
            parser.feed(f"event: {kind}\ndata: {data}\n\n".encode())
        response = parser.finish()
    else:
        response = dialect.parse_response(dialect.validate_response(raw))
    assert response.finish_reason == "length"
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt=None)),
    )
    trace.calls.append(vf.ModelCall(finish_reason=response.finish_reason))
    assert trace.is_truncated
