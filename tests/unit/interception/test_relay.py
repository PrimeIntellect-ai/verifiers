"""The in-box relay forwards requests to its upstream with swapped tokens, streams
responses as they arrive, and on SIGHUP moves requests still waiting for their first
event to the new upstream on the same client connection."""

import asyncio
import http.client
import json
import os
import queue
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from verifiers.v1.errors import RelayError
from verifiers.v1.interception.relay import (
    RELAY_SOURCE,
    read_route,
    route_config,
    write_route,
)
from verifiers.v1.interception.server import SERVER_HEADER

TIMEOUT = 5
TOOL_CALL = json.dumps(
    {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "tick"}}
).encode()


class FakeUpstream:
    """An HTTP server whose handler each test sets; it records every request."""

    def __init__(self, port: int = 0) -> None:
        self.requests: queue.Queue[dict] = queue.Queue()
        self.respond: Callable[[BaseHTTPRequestHandler], None] = lambda h: None
        self.stop = threading.Event()
        upstream = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args) -> None:
                pass

            def handle_request(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                upstream.requests.put(
                    {
                        "method": self.command,
                        "path": self.path,
                        "headers": {k.lower(): v for k, v in self.headers.items()},
                        "body": self.rfile.read(length),
                    }
                )
                try:
                    upstream.respond(self)
                except OSError:
                    self.close_connection = True

            do_GET = do_POST = handle_request

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.server.daemon_threads = True
        # The relay resets connections whose response it abandons.
        self.server.handle_error = lambda request, address: None
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(
            target=self.server.serve_forever, args=(0.05,), daemon=True
        ).start()

    def close(self) -> None:
        self.stop.set()
        self.server.shutdown()
        self.server.server_close()


def reply(handler, status: int, body: dict) -> None:
    data = json.dumps(body).encode()
    handler.send_response(status)
    handler.send_header(SERVER_HEADER, "1")
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


def start_sse(handler) -> None:
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.send_header("Transfer-Encoding", "chunked")
    handler.end_headers()


def chunk(handler, data: bytes) -> None:
    handler.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
    handler.wfile.flush()


def end_sse(handler) -> None:
    handler.wfile.write(b"0\r\n\r\n")
    handler.wfile.flush()


def keepalives(upstream: FakeUpstream, before: bytes = b""):
    """An SSE response that sends `before`, then only keepalives until it is cut."""

    def respond(handler) -> None:
        start_sse(handler)
        if before:
            chunk(handler, before)
        while not upstream.stop.is_set():
            chunk(handler, b": keepalive\n")
            upstream.stop.wait(0.05)

    return respond


def events(*data: bytes):
    def respond(handler) -> None:
        start_sse(handler)
        for event in data:
            chunk(handler, event)
        end_sse(handler)

    return respond


class Relay:
    def __init__(
        self,
        tmp_path: Path,
        upstream: str,
        tokens: dict[str, str],
        source: str,
        direct: bool = False,
    ) -> None:
        script = tmp_path / "relay_server.py"
        script.write_text(source)
        self.config = tmp_path / "config.json"
        self.write(upstream, tokens)
        ready = tmp_path / "port"
        self.failures = tmp_path / "failures"
        self.hold_file = tmp_path / "hold"
        self.drained = tmp_path / "drained"
        self.stderr = (tmp_path / "relay.log").open("w+")
        self.process = subprocess.Popen(
            [sys.executable, str(script), "--config", str(self.config)]
            + ["--port", "0", "--ready", str(ready)]
            + ["--failures", str(self.failures)]
            + (
                [
                    "--direct",
                    "--hold",
                    str(self.hold_file),
                    "--drained",
                    str(self.drained),
                ]
                if direct
                else []
            ),
            stderr=self.stderr,
        )
        self.port = int(wait_for(lambda: ready.exists() and ready.read_text()))

    def write(self, upstream: str, tokens: dict[str, str]) -> None:
        self.config.write_bytes(route_config(upstream, tokens))

    def reload(self, upstream: str, tokens: dict[str, str]) -> None:
        self.write(upstream, tokens)
        os.kill(self.process.pid, signal.SIGHUP)

    def connect(self) -> http.client.HTTPConnection:
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=TIMEOUT)

    def hold(self) -> None:
        self.hold_file.touch()
        os.kill(self.process.pid, signal.SIGUSR1)

    def release(self) -> None:
        self.hold_file.unlink(missing_ok=True)
        os.kill(self.process.pid, signal.SIGUSR1)

    def close(self) -> str:
        self.process.kill()
        self.process.wait()
        self.stderr.seek(0)
        return self.stderr.read()


def wait_for(condition: Callable, timeout: float = TIMEOUT):
    deadline = time.monotonic() + timeout
    while not (value := condition()):
        if time.monotonic() > deadline:
            raise TimeoutError("condition not met")
        time.sleep(0.01)
    return value


def read_until(response: http.client.HTTPResponse, marker: bytes) -> bytes:
    data = b""
    while marker not in data:
        piece = response.read1(65536)
        if not piece:
            raise EOFError(data)
        data += piece
    return data


@pytest.fixture
def upstreams() -> Iterator[tuple[FakeUpstream, FakeUpstream]]:
    a, b = FakeUpstream(), FakeUpstream()
    yield a, b
    a.close()
    b.close()


@pytest.fixture
def make_relay(tmp_path) -> Iterator[Callable[..., Relay]]:
    relays: list[Relay] = []

    def make(
        upstream: str,
        tokens: dict[str, str] | None = None,
        source: str = RELAY_SOURCE,
        direct: bool = False,
    ) -> Relay:
        relays.append(Relay(tmp_path, upstream, tokens or {}, source, direct))
        return relays[-1]

    yield make
    for relay in relays:
        sys.stderr.write(relay.close())


def sse_post(relay: Relay, token: str = "box") -> http.client.HTTPResponse:
    connection = relay.connect()
    connection.request(
        "POST",
        "/v1/chat/completions",
        b'{"stream": true}',
        {"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    return connection.getresponse()


def test_forwards_with_swapped_tokens(upstreams, make_relay):
    upstream, _ = upstreams
    upstream.respond = lambda h: reply(h, 401, {"error": "nope"})
    relay = make_relay(f"{upstream.url}/base/", {"box": "real", "key": "real-key"})
    connection = relay.connect()
    for headers, expected in (
        ({"Authorization": "Bearer box"}, ("Bearer real", None)),
        ({"x-api-key": "key"}, (None, "real-key")),
        (
            {"Authorization": "Bearer other", "x-api-key": "other"},
            ("Bearer other", "other"),
        ),
    ):
        connection.request("POST", "/v1/messages?beta=true", b'{"a": 1}', headers)
        response = connection.getresponse()
        assert response.status == 401
        assert response.getheader("Content-Type") == "application/json"
        assert json.loads(response.read()) == {"error": "nope"}
        seen = upstream.requests.get(timeout=TIMEOUT)
        assert seen["method"] == "POST"
        assert seen["path"] == "/base/v1/messages?beta=true"
        assert seen["body"] == b'{"a": 1}'
        assert seen["headers"]["host"] == upstream.url.removeprefix("http://")
        auth = (seen["headers"].get("authorization"), seen["headers"].get("x-api-key"))
        assert auth == expected


def test_streams_sse_as_it_arrives(upstreams, make_relay):
    upstream, _ = upstreams
    received = threading.Event()

    def respond(handler) -> None:
        start_sse(handler)
        chunk(handler, b"data: 1\n\n")
        received.wait(TIMEOUT)
        chunk(handler, b"data: 2\n\n")
        end_sse(handler)

    upstream.respond = respond
    response = sse_post(make_relay(upstream.url))
    assert response.status == 200
    assert response.getheader("Content-Type") == "text/event-stream"
    assert read_until(response, b"data: 1\n\n") == b"data: 1\n\n"
    received.set()
    assert response.read() == b"data: 2\n\n"


def test_sighup_retries_waiting_request_on_new_upstream(upstreams, make_relay):
    a, b = upstreams
    a.respond = keepalives(a)
    b.respond = events(b"data: from-b\n\n", b"data: [DONE]\n\n")
    relay = make_relay(a.url, {"box": "secret-a"})
    response = sse_post(relay)
    assert response.status == 200
    read_until(response, b": keepalive\n")
    assert (
        a.requests.get(timeout=TIMEOUT)["headers"]["authorization"] == "Bearer secret-a"
    )
    relay.reload(b.url, {"box": "secret-b"})
    body = response.read()
    assert body.endswith(b"data: from-b\n\ndata: [DONE]\n\n")
    assert b"data:" not in body.partition(b"data: from-b")[0]
    seen = b.requests.get(timeout=TIMEOUT)
    assert seen["headers"]["authorization"] == "Bearer secret-b"
    assert seen["headers"]["x-stainless-retry-count"] == "1"
    assert seen["body"] == b'{"stream": true}'


def test_sighup_keeps_client_alive_until_new_upstream_is_up(upstreams, make_relay):
    a, _ = upstreams
    a.respond = keepalives(a)
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    source = RELAY_SOURCE.replace(
        "KEEPALIVE_SECONDS = 10.0", "KEEPALIVE_SECONDS = 0.05"
    )
    relay = make_relay(a.url, source=source)
    response = sse_post(relay)
    read_until(response, b": keepalive\n")
    relay.reload(f"http://127.0.0.1:{port}", {})
    read_until(response, b": relay keepalive\n")
    b = FakeUpstream(port)
    try:
        b.respond = events(b"data: from-b\n\n")
        assert response.read().endswith(b"data: from-b\n\n")
    finally:
        b.close()


def test_silent_retry_is_given_up_while_the_client_is_kept_alive(upstreams, make_relay):
    """A retry whose upstream accepts the request and never answers (a half-open
    tunnel) is abandoned and retried: the relay's keepalives would otherwise keep the
    client waiting for good."""
    a, b = upstreams
    a.respond = keepalives(a)
    attempts = []

    def respond(handler) -> None:
        attempts.append(True)
        if len(attempts) == 1:
            b.stop.wait(4 * TIMEOUT)
            return
        events(b"data: from-b\n\n")(handler)

    b.respond = respond
    source = RELAY_SOURCE.replace(
        "KEEPALIVE_SECONDS = 10.0", "KEEPALIVE_SECONDS = 0.05"
    ).replace("SILENT_UPSTREAM_SECONDS = 90.0", "SILENT_UPSTREAM_SECONDS = 0.5")
    relay = make_relay(a.url, source=source)
    response = sse_post(relay)
    read_until(response, b": keepalive\n")
    relay.reload(b.url, {})
    assert response.read().endswith(b"data: from-b\n\n")
    assert len(attempts) == 2


def test_sighup_retry_with_other_status_sends_error_event(upstreams, make_relay):
    a, b = upstreams
    a.respond = keepalives(a)
    b.respond = lambda h: reply(h, 500, {"error": "boom"})
    relay = make_relay(a.url)
    response = sse_post(relay)
    read_until(response, b": keepalive\n")
    relay.reload(b.url, {})
    assert response.read().endswith(
        b'event: error\ndata: {"error": "relay: upstream changed status on retry"}\n\n'
    )


def test_sighup_after_data_closes_client_connection(upstreams, make_relay):
    a, b = upstreams
    a.respond = keepalives(a, before=b"data: partial\n\n")
    relay = make_relay(a.url)
    response = sse_post(relay)
    read_until(response, b"data: partial\n\n")
    relay.reload(b.url, {})
    with pytest.raises((http.client.HTTPException, OSError)):
        while response.read1(65536):
            pass
    assert b.requests.empty()


def test_concurrent_requests_do_not_block_each_other(upstreams, make_relay):
    upstream, _ = upstreams
    both = threading.Barrier(2, timeout=TIMEOUT)

    def respond(handler) -> None:
        both.wait()
        events(b"data: done\n\n")(handler)

    upstream.respond = respond
    relay = make_relay(upstream.url)
    bodies: list[bytes] = []

    def call() -> None:
        bodies.append(sse_post(relay).read())

    threads = [threading.Thread(target=call) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(TIMEOUT)
    assert bodies == [b"data: done\n\n"] * 2


def test_unreachable_upstream_answers_502_after_the_retry_window(make_relay):
    source = RELAY_SOURCE.replace("RETRY_SECONDS = 5 * 60", "RETRY_SECONDS = 1")
    relay = make_relay("http://127.0.0.1:1", source=source)
    started = time.monotonic()
    response = sse_post(relay)
    assert response.status == 502
    assert "unreachable for 1s" in json.loads(response.read())["error"]
    assert 1 <= time.monotonic() - started < 5
    # The host reads the reason back to name the relay, not the harness, in the trace.
    assert "unreachable for 1s" in relay.failures.read_text()


def test_a_request_through_after_a_failure_clears_it(upstreams, make_relay):
    a, _ = upstreams
    a.respond = lambda handler: reply(handler, 200, {"ok": True})
    source = RELAY_SOURCE.replace("RETRY_SECONDS = 5 * 60", "RETRY_SECONDS = 1")
    relay = make_relay("http://127.0.0.1:1", source=source)
    assert sse_post(relay).status == 502
    relay.reload(a.url, {})
    connection = relay.connect()
    connection.request("POST", "/v1/chat/completions", b"{}", {})
    assert connection.getresponse().status == 200
    # The last line is the relay's current state: it forwards again.
    assert wait_for(lambda: relay.failures.read_text().splitlines()[-1] == "ok")


def edge_page(status: int):
    """A tunnel edge's own error page."""

    def respond(handler) -> None:
        body = b"<html>Tunnel Not Found</html>"
        handler.send_response(status)
        handler.send_header("Content-Type", "text/html")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    return respond


def test_edge_error_pages_are_retried(upstreams, make_relay):
    a, _ = upstreams
    answers = [edge_page(404), edge_page(502)]

    def respond(handler) -> None:
        if answers:
            answers.pop(0)(handler)
        else:
            reply(handler, 200, {"ok": True})

    a.respond = respond
    relay = make_relay(a.url)
    connection = relay.connect()
    connection.request(
        "POST", "/v1/chat/completions", b"{}", {"Authorization": "Bearer box"}
    )
    response = connection.getresponse()
    assert response.status == 200
    assert json.loads(response.read()) == {"ok": True}
    attempts = [a.requests.get(timeout=TIMEOUT)["headers"] for _ in range(3)]
    # The resends are not marked as retries: a repeated body of a later turn is never
    # answered from the replay cache.
    assert [h.get("x-stainless-retry-count") for h in attempts] == [None] * 3
    # One key on every attempt: an edge page can hide an attempt that reached the
    # server, which then answers the resend instead of sampling again.
    keys = {h.get("idempotency-key") for h in attempts}
    assert len(keys) == 1 and None not in keys


def test_a_harness_idempotency_key_is_kept(upstreams, make_relay):
    a, _ = upstreams
    a.respond = lambda handler: reply(handler, 200, {"ok": True})
    connection = make_relay(a.url).connect()
    connection.request(
        "POST",
        "/v1/chat/completions",
        b"{}",
        {"Authorization": "Bearer box", "Idempotency-Key": "harness-key"},
    )
    assert connection.getresponse().status == 200
    seen = a.requests.get(timeout=TIMEOUT)["headers"]
    assert seen["idempotency-key"] == "harness-key"


def test_interception_errors_reach_the_harness(upstreams, make_relay):
    a, _ = upstreams
    a.respond = lambda handler: reply(handler, 503, {"error": "provider down"})
    relay = make_relay(a.url)
    connection = relay.connect()
    connection.request("POST", "/v1/chat/completions", b"{}", {})
    response = connection.getresponse()
    assert response.status == 503
    assert json.loads(response.read()) == {"error": "provider down"}
    assert a.requests.qsize() == 1


def test_the_servers_own_404_reaches_the_harness(upstreams, make_relay):
    """An unknown path is the server's answer, not a tunnel edge's page: the same
    status and body type, told apart by the server's header."""
    a, _ = upstreams

    def respond(handler) -> None:
        body = b"404: Not Found"
        handler.send_response(404)
        handler.send_header(SERVER_HEADER, "1")
        handler.send_header("Content-Type", "text/plain")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    a.respond = respond
    relay = make_relay(a.url)
    connection = relay.connect()
    connection.request("POST", "/v1/unknown", b"{}", {})
    response = connection.getresponse()
    assert response.status == 404
    assert response.read() == b"404: Not Found"
    assert a.requests.qsize() == 1


def test_lost_upstream_is_retried_until_rerouted(upstreams, make_relay):
    """The host replaces a lost tunnel: the request waits on the dead URL and goes
    through once the relay is rerouted to the new one."""
    _, b = upstreams
    b.respond = events(b"data: from-b\n\n")
    relay = make_relay("http://127.0.0.1:1")
    connection = relay.connect()
    connection.request(
        "POST",
        "/v1/chat/completions",
        b'{"stream": true}',
        {"Authorization": "Bearer box"},
    )
    time.sleep(1)  # the request is retrying against the dead upstream
    relay.reload(b.url, {})
    response = connection.getresponse()
    assert response.status == 200
    assert response.read().endswith(b"data: from-b\n\n")
    # The dead upstream never saw the request: the first one to arrive is no retry.
    assert "x-stainless-retry-count" not in b.requests.get(timeout=TIMEOUT)["headers"]


def test_body_cut_short_is_retried(upstreams, make_relay):
    """An upstream that ends before its `Content-Length` (a tunnel that drops mid-body)
    is retried while the harness has no body data yet."""
    a, _ = upstreams
    body = json.dumps({"answer": "x" * 64}).encode()
    attempts = []

    def respond(handler) -> None:
        attempts.append(True)
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        if len(attempts) == 1:
            handler.wfile.flush()
            handler.close_connection = True
            return
        handler.wfile.write(body)

    a.respond = respond
    relay = make_relay(a.url)
    connection = relay.connect()
    connection.request("POST", "/v1/chat/completions", b"{}", {})
    response = connection.getresponse()
    assert response.status == 200
    assert response.read() == body
    assert len(attempts) == 2


def test_body_cut_short_after_data_is_a_relay_failure(upstreams, make_relay):
    """An upstream that ends mid-body after the harness got data cannot be retried: the
    relay breaks the client's connection and records the failure, so the rollout
    blames the relay and not the harness."""
    a, _ = upstreams

    def respond(handler) -> None:
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", "100")
        handler.end_headers()
        handler.wfile.write(b'{"answer": "')
        handler.wfile.flush()
        handler.close_connection = True

    a.respond = respond
    relay = make_relay(a.url)
    connection = relay.connect()
    connection.request("POST", "/v1/chat/completions", b"{}", {})
    response = connection.getresponse()
    with pytest.raises((http.client.HTTPException, OSError)):
        response.read()
    assert wait_for(
        lambda: (
            relay.failures.exists()
            and "cut short" in relay.failures.read_text().splitlines()[-1]
        )
    )


def test_a_direct_upstreams_error_pages_are_its_answer(upstreams, make_relay):
    """A tool server's 404 (an MCP session it no longer knows) is its answer: the
    client starts a new session rather than wait on a retry."""
    a, _ = upstreams
    a.respond = edge_page(404)
    connection = make_relay(a.url, direct=True).connect()
    connection.request("POST", "/mcp", b"{}", {})
    response = connection.getresponse()
    assert response.status == 404
    assert response.read() == b"<html>Tunnel Not Found</html>"
    assert a.requests.qsize() == 1


def test_a_direct_request_that_broke_is_not_sent_again(upstreams, make_relay):
    """A tool call may have run when its connection broke: the relay answers 502
    rather than run it again."""
    a, _ = upstreams

    def respond(handler) -> None:
        handler.close_connection = True

    a.respond = respond
    relay = make_relay(a.url, direct=True)
    connection = relay.connect()
    connection.request("POST", "/mcp", b"{}", {})
    response = connection.getresponse()
    assert response.status == 502
    assert b"broke before its response" in response.read()
    assert a.requests.qsize() == 1


def test_a_direct_relay_waits_for_an_upstream_it_cannot_reach(upstreams, make_relay):
    """A tool server VM that is not reachable yet (its private network still joins)
    never got the request: the relay sends it once the VM answers."""
    _, b = upstreams
    b.respond = lambda handler: reply(handler, 200, {"ok": True})
    relay = make_relay("http://127.0.0.1:1", direct=True)
    connection = relay.connect()
    connection.request("POST", "/mcp", b"{}", {})
    time.sleep(1)
    relay.reload(b.url, {})
    response = connection.getresponse()
    assert response.status == 200
    assert json.loads(response.read()) == {"ok": True}


def test_a_held_relay_sends_nothing_new_and_drains(upstreams, make_relay):
    """While the host snapshots the box with a tool server VM, the relay sends no new
    call, and it marks when the open ones ended."""
    a, _ = upstreams
    go = threading.Event()

    def respond(handler) -> None:
        go.wait(TIMEOUT)
        reply(handler, 200, {"ok": True})

    a.respond = respond
    relay = make_relay(a.url, direct=True)
    first = relay.connect()
    first.request("POST", "/mcp", TOOL_CALL, {})
    wait_for(lambda: a.requests.qsize() == 1)
    relay.hold()
    wait_for(lambda: "held, 1 tool calls open" in Path(relay.stderr.name).read_text())
    assert not relay.drained.exists()

    second = relay.connect()
    results: queue.Queue[int] = queue.Queue()

    def call() -> None:
        second.request("POST", "/mcp", TOOL_CALL, {})
        results.put(second.getresponse().status)

    threading.Thread(target=call, daemon=True).start()
    go.set()
    assert first.getresponse().status == 200
    wait_for(relay.drained.exists)
    time.sleep(0.3)
    assert a.requests.qsize() == 1 and results.empty()

    relay.release()
    assert results.get(timeout=TIMEOUT) == 200
    assert a.requests.qsize() == 2 and not relay.drained.exists()


def test_a_relay_follows_the_hold_file_whatever_order_signals_arrive(
    upstreams, make_relay
):
    """A release and the next hold can both be pending: the relay ends in the state
    the file names, not in the one the last signal's kind would."""
    a, _ = upstreams
    a.respond = lambda handler: reply(handler, 200, {"ok": True})
    relay = make_relay(a.url, direct=True)
    relay.hold()
    wait_for(relay.drained.exists)
    relay.hold_file.unlink()
    relay.hold_file.touch()
    for _ in range(2):
        os.kill(relay.process.pid, signal.SIGUSR1)
    time.sleep(0.3)
    assert relay.drained.exists()
    relay.release()
    wait_for(lambda: not relay.drained.exists())
    connection = relay.connect()
    connection.request("POST", "/mcp", TOOL_CALL, {})
    assert connection.getresponse().status == 200


def test_an_open_notification_stream_does_not_keep_a_relay_from_draining(
    upstreams, make_relay
):
    """An MCP client keeps a stream of server notifications open for good (a GET, or a
    `subscriptions/listen` POST): it is no tool call, so a snapshot need not wait for
    it."""
    a, _ = upstreams
    a.respond = keepalives(a)
    relay = make_relay(a.url, direct=True)
    stream = relay.connect()
    stream.request("GET", "/mcp", headers={"Accept": "text/event-stream"})
    assert stream.getresponse().status == 200
    listen = relay.connect()
    body = {"jsonrpc": "2.0", "id": 0, "method": "subscriptions/listen"}
    listen.request("POST", "/mcp", json.dumps(body).encode(), {})
    assert listen.getresponse().status == 200
    relay.hold()
    wait_for(relay.drained.exists)


async def test_the_host_holds_a_relay_until_its_calls_end(
    tmp_path, upstreams, make_relay
):
    from verifiers.v1.interception.relay import Relay as HostRelay

    a, _ = upstreams
    go = threading.Event()

    def respond(handler) -> None:
        go.wait(TIMEOUT)
        reply(handler, 200, {"ok": True})

    a.respond = respond
    relay = make_relay(a.url, direct=True)
    (tmp_path / "pid").write_text(f"{relay.process.pid}\n")
    host = HostRelay(LocalRuntime(), "t", running={"dir": str(tmp_path), "url": ""})
    connection = relay.connect()
    connection.request("POST", "/mcp", TOOL_CALL, {})
    wait_for(lambda: a.requests.qsize() == 1)
    assert not await host.hold(1)
    go.set()
    assert connection.getresponse().status == 200
    assert await host.hold(5)
    await host.release()
    wait_for(lambda: not relay.drained.exists())


class FakeRuntime:
    """Answers the relay's failure check with a fixed stdout."""

    def __init__(self, stdout: str) -> None:
        self.stdout = stdout

    async def run(self, argv, env):
        return SimpleNamespace(stdout=self.stdout, exit_code=0)


@pytest.mark.parametrize(
    ("stdout", "expected"),
    [
        (
            "upstream unreachable for 300s: refused\n",
            "upstream unreachable for 300s: refused",
        ),
        ("the relay exited\n", "the relay exited"),
        ("ok\n", None),
        ("", None),
    ],
    ids=["gave-up", "exited", "recovered", "healthy"],
)
async def test_relay_failure_names_the_relay(monkeypatch, stdout, expected):
    from verifiers.v1.errors import RelayError
    from verifiers.v1.interception.relay import Relay

    monkeypatch.setattr(Relay, "_start", lambda self: asyncio.sleep(0))
    relay = Relay(FakeRuntime(stdout), "trace")
    relay.upstream = "https://tunnel.example"
    failure = await relay.failure()
    if expected is None:
        assert failure is None
    else:
        assert isinstance(failure, RelayError) and str(failure) == expected
    await relay.stop()


def test_server_keepalive_events_are_not_response_data():
    """A retry's body can follow the keepalive events the interception server sends
    while a turn is produced, as it follows comment lines."""
    from verifiers.v1.dialects.anthropic import AnthropicDialect
    from verifiers.v1.dialects.responses import ResponsesDialect
    from verifiers.v1.interception.relay.server import Scanner

    def scanned(*chunks: bytes) -> Scanner:
        scanner = Scanner()
        scanner.sse = True
        for chunk in chunks:
            scanner.feed(chunk)
        return scanner

    responses = ResponsesDialect()
    assert not scanned(AnthropicDialect().stream_keepalive(True)).data
    first, later = responses.stream_keepalive(True), responses.stream_keepalive(False)
    assert not scanned(first, later, later).data
    turn = b'event: response.created\ndata: {"type": "response.created", "response": {"id": "resp_1"}}\n\n'
    assert scanned(first, turn).data
    # A keepalive cut before its blank line is closed before the retry's body.
    cut = scanned(first[:-1])
    assert not cut.data and cut.line_break() == b"\n"
    # A line cut before its end could be anything, and so could an event whose data
    # did not come yet: real Responses events have the keepalives' names.
    assert scanned(first[:12]).data
    assert scanned(b"event: response.created\n").data


class LocalRuntime:
    """Writes and runs on this machine, as a box's runtime would in the box."""

    async def write(self, path, data):
        Path(path).write_bytes(data)

    async def run(self, argv, env):
        process = await asyncio.create_subprocess_exec(
            *argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        stdout, stderr = await process.communicate()
        return SimpleNamespace(
            exit_code=process.returncode, stdout=stdout.decode(), stderr=stderr.decode()
        )


async def test_a_moved_route_reads_back_whole_and_runs_its_reload(tmp_path):
    path = str(tmp_path / "route.json")
    reloaded = tmp_path / "reloaded"
    await write_route(LocalRuntime(), path, "https://old/base", {"state": "s1"})
    assert read_route(path) == ("https://old/base", {"state": "s1"})
    await write_route(
        LocalRuntime(),
        path,
        "https://new/base",
        {"state": "s2"},
        then=f"touch {reloaded}",
    )
    assert read_route(path) == ("https://new/base", {"state": "s2"})
    assert reloaded.exists() and not Path(f"{path}.next").exists()


async def test_a_route_whose_reload_fails_raises(tmp_path):
    with pytest.raises(RelayError, match="did not move"):
        await write_route(
            LocalRuntime(),
            str(tmp_path / "route.json"),
            "https://new/base",
            {},
            then="false",
        )
