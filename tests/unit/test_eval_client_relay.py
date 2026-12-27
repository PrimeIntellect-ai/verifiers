"""EvalClient SSE event framing across arbitrary chunk boundaries."""

from collections.abc import Iterable
from unittest.mock import AsyncMock

import pytest

from verifiers.v1.clients.eval import EvalClient
from verifiers.v1.configs.client import EvalClientConfig
from verifiers.v1.dialects.chat import ChatDialect
from verifiers.v1.interception.server import _collect_stream

BASE_URL = "https://api.example.com/v1"
ALL_DELIMITERS = (
    b"\n\n",
    b"\r\n\r\n",
    b"\r\r",
    b"\n\r",
    b"\n\r\n",
    b"\r\n\n",
    b"\r\n\r",
    b"\r\r\n",
)


class _StreamResponse:
    status_code = 200

    def __init__(self, chunks: Iterable[bytes]) -> None:
        self.headers = {"content-type": "text/event-stream"}
        self._chunks = list(chunks)
        self.closed = False

    async def aiter_bytes(self):
        for chunk in self._chunks:
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


async def _relay_chunks(
    client: EvalClient, chunks: Iterable[bytes]
) -> tuple[list[bytes], _StreamResponse]:
    stream = _StreamResponse(chunks)
    client._request = AsyncMock(return_value=stream)  # type: ignore[method-assign]
    reply = await client.relay(ChatDialect(), {"model": "test", "messages": []})
    try:
        return [event async for event in reply.chunks], stream
    finally:
        await reply.close()


def _make_client(monkeypatch: pytest.MonkeyPatch) -> EvalClient:
    monkeypatch.setenv("TEST_EVAL_API_KEY", "test-key")
    return EvalClient(
        EvalClientConfig(
            base_url=BASE_URL,
            api_key_var="TEST_EVAL_API_KEY",
            cache_retention="none",
        )
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("delimiter", ALL_DELIMITERS)
async def test_relay_preserves_event_boundaries_across_chunks(
    monkeypatch: pytest.MonkeyPatch, delimiter: bytes
) -> None:
    first = b"data: first payload" + delimiter
    second = b"data: second payload" + delimiter
    raw = first + second

    # Exercise both the direct chunk scan and the buffered straddling-delimiter scan.
    partitions = [
        [raw],
        [first[:-1], first[-1:] + second],
        [first[:6], first[6:-1], first[-1:] + second],
        [raw[i : i + 1] for i in range(len(raw))],
    ]
    for split in range(len(first) - len(delimiter), len(first) + 1):
        partitions.append([raw[:split], raw[split:]])

    client = _make_client(monkeypatch)
    try:
        for chunks in partitions:
            events, stream = await _relay_chunks(client, chunks)
            assert events == [first, second]
            assert stream.closed
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_relay_preserves_multiline_utf8_and_eof_remainders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    multiline = b"event: message\r\ndata: caf\xc3\xa9\r\ndata: line two\r\n\r\n"
    comment = b": keepalive\r\n\r\n"
    trailing = b"data: unterminated tail"

    # Split mid-UTF-8 sequence, after 3 bytes of \r\n\r\n, and inside the tail.
    chunks = [
        multiline[:26],
        multiline[26:-1],
        multiline[-1:] + comment + trailing[:7],
        b"",
        trailing[7:],
    ]
    client = _make_client(monkeypatch)
    try:
        events, _ = await _relay_chunks(client, chunks)
        assert events == [multiline, comment, trailing]

        empty_events, _ = await _relay_chunks(client, [])
        assert empty_events == []
    finally:
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind",
    ["before_comment", "terminal_tail"],
)
async def test_relay_keeps_crlf_when_collecting_without_comments(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    client = _make_client(monkeypatch)
    delta_1 = b'data: {"id":"1","object":"chat.completion.chunk","created":0,"model":"m","choices":[{"index":0,"delta":{"content":"hel"},"finish_reason":null}]}\r\n\r\n'
    comment = b": keepalive\r\n\r\n"
    delta_2 = b'data: {"id":"1","object":"chat.completion.chunk","created":0,"model":"m","choices":[{"index":0,"delta":{"content":"lo"},"finish_reason":"stop"}]}\r\n\r\n'
    done = b"data: [DONE]\r\n\r\n"

    if kind == "before_comment":
        chunks = [delta_1[:-1], delta_1[-1:] + comment + delta_2 + done]
    else:
        chunks = [delta_1 + comment + delta_2 + done[:-1], done[-1:]]

    stream = _StreamResponse(chunks)
    client._request = AsyncMock(return_value=stream)  # type: ignore[method-assign]
    try:
        reply = await client.relay(ChatDialect(), {"model": "m", "messages": []})
        try:
            response, served = await _collect_stream(ChatDialect(), reply)
        finally:
            await reply.close()
    finally:
        await client.close()

    assert response.message.content == "hello"
    assert served == delta_1 + delta_2 + done
    assert stream.closed
