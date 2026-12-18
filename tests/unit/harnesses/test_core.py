"""The chat-completions helper retries an interrupted stream from scratch and folds the
streamed reasoning fields of the successful attempt into one assistant message."""

import json
import subprocess
import sys
import time
from types import SimpleNamespace

import httpx
import pytest
from openai import APIConnectionError, AsyncOpenAI
from openai._models import construct_type
from openai.types.chat import ChatCompletionChunk

from verifiers.v1.harnesses.utils.compaction import Compactor
from verifiers.v1.harnesses.utils.core import _read_chat_completion, chat, run_chat_loop
from verifiers.v1.harnesses.utils.launch import CHAT_PROGRAM
from verifiers.v1.runtimes.session_client import SessionClient


def chunk(text: str, finish_reason: str | None = None) -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "delta": {
                    "role": "assistant",
                    "reasoning": text,
                    "reasoning_content": text,
                    "reasoning_details": [
                        {
                            "type": "reasoning.text",
                            "index": 0,
                            "id": "r1",
                            "format": "unknown",
                            "signature": "sig",
                            "text": text,
                        }
                    ],
                },
                "finish_reason": finish_reason,
            }
        ],
    }


@pytest.mark.parametrize("interruption", [None, "disconnect", "timeout", "eof"])
async def test_chat_preserves_streamed_reasoning(interruption):
    events = [chunk("Plan: "), chunk("call ls", "tool_calls")]
    events[0]["choices"][0]["delta"]["tool_calls"] = [
        {
            "index": 0,
            "id": "call_1",
            "type": "function",
            "function": {"name": "bash", "arguments": '{"command":'},
        }
    ]
    events[1]["choices"][0]["delta"]["tool_calls"] = [
        {"index": 0, "function": {"arguments": '"ls"}'}}
    ]
    events[1]["usage"] = {
        "prompt_tokens": 8,
        "completion_tokens": 2,
        "total_tokens": 10,
    }
    content = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    content += "data: [DONE]\n\n"

    requests = []
    streams = []

    class CompletionStream(httpx.AsyncByteStream):
        closed = False

        def __init__(self, request, interrupted):
            self.request = request
            self.interrupted = interrupted

        async def __aiter__(self):
            if self.interrupted:
                yield f"data: {json.dumps(chunk('discard this attempt'))}\n\n".encode()
                if interruption == "disconnect":
                    raise httpx.ReadError("connection reset", request=self.request)
                if interruption == "timeout":
                    raise httpx.ReadTimeout("read timed out", request=self.request)
                return
            yield content.encode()

        async def aclose(self):
            self.closed = True

    async def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        stream = CompletionStream(request, interruption and len(requests) == 1)
        streams.append(stream)
        return httpx.Response(
            200,
            stream=stream,
            headers={"content-type": "text/event-stream"},
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
        client = AsyncOpenAI(
            api_key="test",
            base_url="https://example.test/v1",
            http_client=http_client,
        )
        completion = await chat(client, "test-model", [], [])

    assert len(requests) == (2 if interruption else 1)
    assert [r.headers["x-stainless-retry-count"] for r in requests] == (
        ["0", "1"] if interruption else ["0"]
    )
    assert all(r.content == requests[0].content for r in requests)
    assert all(stream.closed for stream in streams)
    message = completion.choices[0].message.model_dump(exclude_none=True)
    assert completion.usage.total_tokens == 10
    assert message["tool_calls"] == [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "bash", "arguments": '{"command":"ls"}'},
        }
    ]
    assert message["role"] == "assistant"
    assert message["reasoning"] == "Plan: call ls"
    assert message["reasoning_content"] == "Plan: call ls"
    assert message["reasoning_details"] == [
        {
            "type": "reasoning.text",
            "index": 0,
            "id": "r1",
            "format": "unknown",
            "signature": "sig",
            "text": "Plan: call ls",
        }
    ]


def _sse_body(events: list[dict]) -> bytes:
    return (
        "".join(f"data: {json.dumps(event)}\n\n" for event in events)
        + "data: [DONE]\n\n"
    ).encode()


async def _chat_from_events(events: list[dict]):
    payload = _sse_body(events)

    async def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=payload,
            headers={"content-type": "text/event-stream"},
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
        client = AsyncOpenAI(
            api_key="test",
            base_url="https://example.test/v1",
            http_client=http_client,
            max_retries=0,
        )
        return await chat(client, "test-model", [], [])


async def test_chat_accumulates_content_refusal_tool_calls_usage_and_logprobs():
    events = [
        # Non-chunk filter event should be ignored like AsyncChatCompletionStream.
        {
            "id": "",
            "object": "",
            "created": 0,
            "model": "",
            "choices": [],
        },
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 123,
            "model": "test-model",
            "system_fingerprint": "fp-1",
            "service_tier": "default",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "content": "Checking ",
                        "refusal": "warn: ",
                        "audio": {
                            "id": "aud_1",
                            "data": "abc",
                            "transcript": "Hello ",
                            "expires_at": 999,
                        },
                        "tool_calls": [
                            {
                                "index": 1,
                                "id": "call_b",
                                "type": "function",
                                "function": {"name": "edit", "arguments": '{"path":'},
                            },
                            {
                                "index": 0,
                                "id": "call_a",
                                "type": "function",
                                "function": {
                                    "name": "ba",
                                    "namespace": "shell",
                                    "arguments": '{"command":',
                                },
                            },
                        ],
                    },
                    "logprobs": {
                        "content": [
                            {
                                "token": "Checking ",
                                "logprob": -0.25,
                                "bytes": list(b"Checking "),
                                "top_logprobs": [],
                            }
                        ],
                        "refusal": [
                            {
                                "token": "warn: ",
                                "logprob": -0.5,
                                "bytes": list(b"warn: "),
                                "top_logprobs": [],
                            }
                        ],
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 123,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "content": "files.",
                        "refusal": "none",
                        "audio": {"data": "def", "transcript": "world"},
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_a",
                                "function": {
                                    "namespace": "shell",
                                    "name": "sh",
                                    "arguments": ' "ls"}',
                                },
                            },
                            {
                                "index": 1,
                                "function": {"arguments": ' "a.py"}'},
                            },
                        ],
                    },
                    "logprobs": {
                        "content": [
                            {
                                "token": "files.",
                                "logprob": -0.75,
                                "bytes": list(b"files."),
                                "top_logprobs": [],
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
        },
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 123,
            "model": "test-model",
            "choices": [],
            "usage": {
                "prompt_tokens": 12,
                "completion_tokens": 8,
                "total_tokens": 20,
            },
        },
    ]

    completion = await _chat_from_events(events)

    assert completion.id == "chatcmpl-1"
    assert completion.object == "chat.completion"
    assert completion.created == 123
    assert completion.model == "test-model"
    assert completion.system_fingerprint == "fp-1"
    assert completion.service_tier == "default"
    assert completion.usage is not None
    assert completion.usage.prompt_tokens == 12
    assert completion.usage.completion_tokens == 8
    assert completion.usage.total_tokens == 20

    choice = completion.choices[0]
    assert choice.finish_reason == "tool_calls"
    assert choice.message.role == "assistant"
    assert choice.message.content == "Checking files."
    assert choice.message.refusal == "warn: none"
    assert choice.message.tool_calls is not None
    assert [call.id for call in choice.message.tool_calls] == ["call_a", "call_b"]
    assert [call.function.name for call in choice.message.tool_calls] == [
        "bash",
        "edit",
    ]
    assert [call.function.arguments for call in choice.message.tool_calls] == [
        '{"command": "ls"}',
        '{"path": "a.py"}',
    ]
    dumped_calls = choice.message.model_dump(exclude_none=True)["tool_calls"]
    assert dumped_calls[0]["function"]["namespace"] == "shell"
    assert choice.message.audio is not None
    assert choice.message.audio.id == "aud_1"
    assert choice.message.audio.data == "abcdef"
    assert choice.message.audio.transcript == "Hello world"
    assert choice.message.audio.expires_at == 999
    assert choice.logprobs is not None
    assert [tok.token for tok in choice.logprobs.content or []] == [
        "Checking ",
        "files.",
    ]
    assert [tok.token for tok in choice.logprobs.refusal or []] == ["warn: "]


async def test_chat_keeps_parallel_choices_and_nested_provider_fields_separate():
    first = chunk("plan")
    second = chunk("!", "stop")
    for event, name, value, finish in (
        (first, "get_", "abc", None),
        (second, "weather", "def", "tool_calls"),
    ):
        event["choices"].insert(
            0,
            {
                "index": 1,
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "type": "custom",
                            "id": "call_" if event is first else "1",
                            "custom": {"name": name, "input": value},
                        }
                    ],
                    "provider": {"note": name, "segments": [value]},
                },
                "finish_reason": finish,
            },
        )

    a, b = (await _chat_from_events([first, second])).choices
    assert (a.index, a.finish_reason, a.message.reasoning) == (0, "stop", "plan!")
    assert a.message.tool_calls is None
    assert (b.index, b.finish_reason) == (1, "tool_calls")
    assert b.message.provider == {"note": "get_weather", "segments": ["abc", "def"]}
    (call,) = b.message.tool_calls
    assert (call.id, call.custom.name, call.custom.input) == (
        "call_1",
        "get_weather",
        "abcdef",
    )


async def test_read_chat_completion_rejects_incomplete_stream():
    class _Stream:
        def __init__(self, chunks):
            self._chunks = chunks
            self.response = httpx.Response(
                200, request=httpx.Request("POST", "https://example.test/v1")
            )
            self.closed = False

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            self.closed = True

        async def __aiter__(self):
            for item in self._chunks:
                yield item

    incomplete = _Stream(
        [
            construct_type(
                type_=ChatCompletionChunk,
                value={
                    "id": "chatcmpl-incomplete",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "test-model",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": "cut off"},
                            "finish_reason": None,
                        }
                    ],
                },
            )
        ]
    )
    with pytest.raises(APIConnectionError, match="ended before a completion finished"):
        await _read_chat_completion(incomplete)
    assert incomplete.closed


async def test_read_chat_completion_scales_linearly_with_logprobs():
    class _ChunkStream:
        def __init__(self, chunks):
            self._chunks = chunks
            self.response = httpx.Response(
                200, request=httpx.Request("POST", "https://example.test/v1")
            )

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

        async def __aiter__(self):
            for item in self._chunks:
                yield item

    def build_chunks(count: int) -> list:
        first = construct_type(
            type_=ChatCompletionChunk,
            value={
                "id": "chatcmpl-lp",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "test-model",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "a"},
                        "logprobs": {
                            "content": [
                                {
                                    "token": "a",
                                    "logprob": -0.1,
                                    "bytes": [97],
                                    "top_logprobs": [],
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            },
        )
        middle = construct_type(
            type_=ChatCompletionChunk,
            value={
                "id": "chatcmpl-lp",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "test-model",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "a"},
                        "logprobs": {
                            "content": [
                                {
                                    "token": "a",
                                    "logprob": -0.1,
                                    "bytes": [97],
                                    "top_logprobs": [],
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            },
        )
        last = construct_type(
            type_=ChatCompletionChunk,
            value={
                "id": "chatcmpl-lp",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "test-model",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "a"},
                        "logprobs": {
                            "content": [
                                {
                                    "token": "a",
                                    "logprob": -0.1,
                                    "bytes": [97],
                                    "top_logprobs": [],
                                }
                            ]
                        },
                        "finish_reason": "length",
                    }
                ],
            },
        )
        return [first, *([middle] * (count - 2)), last]

    small_n = 2_000
    large_n = 16_000
    small_chunks = build_chunks(small_n)
    large_chunks = build_chunks(large_n)

    t0 = time.perf_counter()
    small = await _read_chat_completion(_ChunkStream(small_chunks))
    t_small = time.perf_counter() - t0

    t0 = time.perf_counter()
    large = await _read_chat_completion(_ChunkStream(large_chunks))
    t_large = time.perf_counter() - t0

    assert small.choices[0].finish_reason == "length"
    assert small.choices[0].message.content == "a" * small_n
    assert small.choices[0].logprobs is not None
    assert len(small.choices[0].logprobs.content or []) == small_n

    assert large.choices[0].finish_reason == "length"
    assert large.choices[0].message.content == "a" * large_n
    assert large.choices[0].logprobs is not None
    assert len(large.choices[0].logprobs.content or []) == large_n

    # O(N^2) scales 64x for an 8x increase and took ~3.7s at N=2,000 alone;
    # linear accumulation handles 16,000 logprob chunks in a few milliseconds.
    assert t_large < 1.0
    assert t_large / max(t_small, 1e-4) < 25.0


def test_chat_requires_a_session(tmp_path):
    request = tmp_path / "chat.json"
    request.write_text(
        json.dumps(
            {
                "api_key": "k",
                "model": "test",
                "messages": [],
                "tools": [],
                "servers": {},
                "edit_root": None,
                "compaction": None,
            }
        )
    )
    program = tmp_path / "chat.pyz"
    program.write_bytes(CHAT_PROGRAM)
    result = subprocess.run(
        [sys.executable, "-I", str(program), str(request)],
        check=False,
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert result.returncode and "session_url" in result.stderr
    assert not request.exists()


async def test_run_chat_loop_refuses_local_edit(tmp_path):
    target = tmp_path / "note.txt"
    target.write_text("before")
    call = SimpleNamespace(
        id="call_1",
        function=SimpleNamespace(
            name="edit",
            arguments=json.dumps(
                {"path": str(target), "old_str": "before", "new_str": "after"}
            ),
        ),
    )
    msg = SimpleNamespace(
        tool_calls=[call],
        model_dump=lambda exclude_none=True: {"role": "assistant"},
    )
    completion = SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    class FakeCompactor(Compactor):
        def __init__(self):
            self.enabled = False
            self.threshold = None

        async def complete(self, messages):
            return completion, messages

    args = SimpleNamespace(edit_root=None)
    transport = httpx.MockTransport(
        lambda _: httpx.Response(200, json={"action": "allow"})
    )
    async with SessionClient("https://gate.test", "k", transport=transport) as client:
        with pytest.raises(RuntimeError, match="allowed local execution"):
            await run_chat_loop(args, FakeCompactor(), [], {}, {}, client)
    assert target.read_text() == "before"
