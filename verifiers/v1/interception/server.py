"""The interception server: harness model and tool traffic, caught and proxied.

One server multiplexes many rollouts: each rollout registers separate model and state
capabilities, and the server routes each to the right session. So N rollouts need one
server (and, behind a remote runtime, one tunnel) per pool member rather than one each —
see `interception.pool`. The server also owns the model clients (one per distinct endpoint
config, assigned to each session at register and closed with the server), so its rollouts
share one bounded keepalive connection pool upstream instead of churning per-rollout TCP.
Local MCP servers also share this listener through separate capability URLs, while their
processes, tool registries, and state remain scoped to each rollout.

For model calls, the server is a model boundary: one request, one turn — refusal checks (limits,
`@stop`s), the model call, the graph commit, retry atomicity. A run's user exchange
lives a layer up, between harness segments (see `verifiers.v1.rollout`); nothing
conversational happens here. Tools are handled out-of-band (run by the harness).
"""

import asyncio
import contextlib
import hashlib
import io
import itertools
import json
import re
import secrets
import socket
import time
import zlib
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Collection,
    Generator,
    Mapping,
)
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import partial
from typing import Any, NoReturn

import httpx
import uvicorn
from pydantic import ValidationError
from pydantic_core import PydanticSerializationError, from_json, to_json
from uvicorn.protocols.utils import ClientDisconnected

from verifiers.v1 import graph
from verifiers.v1.clients import Client, resolve_client
from verifiers.v1.clients.base import join_url, shared_httpx
from verifiers.v1.clients.client import RelayReply
from verifiers.v1.configs.client import (
    BaseClientConfig,
    TrainClientConfig,
    resolve_api_key,
    resolve_headers,
)
from verifiers.v1.configs.interception import InterceptionServerConfig
from verifiers.v1.dialects import DIALECTS, Dialect
from verifiers.v1.dialects.base import (
    PROVIDER_CAPABILITY_POLICY_CODE,
    has_sse_data,
    is_sse_done_event,
)
from verifiers.v1.dialects.chat import ChatDialect
from verifiers.v1.errors import (
    ProviderError,
    RolloutError,
    TaskError,
    TunnelError,
)
from verifiers.v1.interception.base import Interception, Slot
from verifiers.v1.interception.tunnel import Tunnel, make_tunnel
from verifiers.v1.interception.tunnel.base import HEALTH_PATH
from verifiers.v1.semantic import ACPInfo, extract_acp_info, routing_session_id
from verifiers.v1.session import IdempotentRequest, ReplayResponse, RolloutSession
from verifiers.v1.trace import Error, ModelCall, PolicyEvent, TimeSpan
from verifiers.v1.types import FinishReason, Response, ToolMessage, Usage
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.format import format_time
from verifiers.v1.utils.logging import clip, get_logger, isolated

logger = get_logger(__name__)


# Each session proxies one rollout's own harness requests; large tool results (e.g. a `cat`
# of a big file) must not trip a small default cap. The upstream provider and the model's
# context window are the real limits; this is a host-OOM backstop.
MAX_REQUEST_BODY = 1024**3  # 1 GiB
KEEPALIVE_INTERVAL_SECONDS = 3
# A streamed turn commits its SSE stream only after this long: a result within it keeps
# its HTTP status (so the harness SDK can retry 5xx/429), and a longer one is kept alive
# well inside the tunnel's response-header timeout.
KEEPALIVE_GRACE_SECONDS = 60
# blake2b saturates ~1.7 GB/s, so a body up to this size hashes inline in well under a
# millisecond; a larger one (bodies may reach `MAX_REQUEST_BODY`) is hashed off the event
# loop instead — see `_request_digest`.
HASH_INLINE_MAX = 1024**2  # 1 MiB
# Attempt counter the stainless-generated SDKs (OpenAI, Anthropic) send on every request:
# 0 on the first attempt, incremented on each retry of the same request.
RETRY_COUNT_HEADER = "x-stainless-retry-count"
SERVER_HEADER = "x-vf-interception"
"""Marks every response as this server's own, so a box's relay can tell an answer of
the server (a 404 for an unknown path) from the error page of a tunnel edge that could
not reach it (`relay/server.py`)."""
IDEMPOTENCY_KEY_HEADER = "Idempotency-Key"
IDEMPOTENCY_CACHE_TTL_SECONDS = 600
IDEMPOTENCY_CACHE_MAX_COMPLETED = 16
_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "proxy-connection",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}


@dataclass
class _MCPRoute:
    session: RolloutSession
    url: str
    client: httpx.AsyncClient
    handlers: set[asyncio.Task] = field(default_factory=set)


def _codex_request_kind(headers: Mapping[str, str], body: dict) -> str | None:
    """Codex sends the same JSON turn metadata in a header and client_metadata."""
    key = "x-codex-turn-metadata"
    raw = headers.get(key)
    client_metadata = body.get("client_metadata")
    if raw is None and isinstance(client_metadata, dict):
        raw = client_metadata.get(key)
    if not isinstance(raw, str):
        return None
    try:
        metadata = from_json(raw)
    except ValueError:
        return None
    return metadata.get("request_kind") if isinstance(metadata, dict) else None


def is_retried_request(headers: Mapping[str, str]) -> bool:
    try:
        return int(headers.get(RETRY_COUNT_HEADER, 0)) > 0
    except ValueError:
        return False


def _body_digest(raw: bytes) -> bytes:
    return hashlib.blake2b(raw, digest_size=16).digest()


async def _request_digest(raw: bytes) -> bytes:
    """Digest a request body for the retry-replay guard. Hash a small body inline; offload a
    large one to a thread so it does not stall every multiplexed rollout on the event loop
    (blake2b releases the GIL, so the thread runs the hash off the loop)."""
    if len(raw) <= HASH_INLINE_MAX:
        return _body_digest(raw)
    return await asyncio.to_thread(_body_digest, raw)


_ASGIReceive = Callable[[], Awaitable[dict[str, Any]]]
_ASGISend = Callable[[dict[str, Any]], Awaitable[None]]
_SERVER_HEADER_BYTES = SERVER_HEADER.lower().encode()
_ROUTE_PARAM_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)(?::([^}]+))?\}")


class _PayloadTooLarge(Exception):
    pass


class _TruncatedStream(Exception):
    """Raised after response headers were sent so uvicorn aborts the connection."""


class _NoSignalServer(uvicorn.Server):
    """Run uvicorn inside a caller-owned event loop without touching signal handlers."""

    @contextlib.contextmanager
    def capture_signals(self) -> Generator[None, None, None]:
        yield


class _SentResponse:
    """Sentinel returned by handlers that wrote directly to ASGI `send`."""


_SENT = _SentResponse()


def _compile_route(pattern: str) -> re.Pattern[str]:
    parts: list[str] = ["^"]
    pos = 0
    for match in _ROUTE_PARAM_RE.finditer(pattern):
        parts.append(re.escape(pattern[pos : match.start()]))
        name, regex = match.group(1), match.group(2)
        parts.append(f"(?P<{name}>{regex or '[^/]+'})")
        pos = match.end()
    parts.append(re.escape(pattern[pos:]))
    parts.append("$")
    return re.compile("".join(parts))


class _ASGIRequest:
    """Minimal HTTP request adapter over ASGI `scope`, `receive`, and `send`."""

    def __init__(
        self,
        scope: dict[str, Any],
        receive: _ASGIReceive,
        send: _ASGISend,
        match_info: dict[str, str],
    ) -> None:
        self.method: str = scope["method"]
        self.path: str = scope["path"]
        self.query_bytes: bytes = scope.get("query_string", b"")
        self.headers = httpx.Headers(scope.get("headers") or ())
        self.match_info = match_info
        self._receive = receive
        self._send = send
        self.bytes_received = 0
        self.idempotent_attempt: _IdempotentAttempt | None = None
        self._body_done = asyncio.Event()
        self._disconnected = asyncio.Event()
        raw_len = self.headers.get("content-length")
        try:
            self.content_length: int | None = (
                int(raw_len) if raw_len is not None else None
            )
        except ValueError:
            self.content_length = None

    @property
    def disconnected(self) -> bool:
        return self._disconnected.is_set()

    @property
    def body_done(self) -> bool:
        return self._body_done.is_set()

    async def read(self) -> bytes:
        if self.content_length is not None and self.content_length > MAX_REQUEST_BODY:
            raise _PayloadTooLarge
        encoding = self.headers.get("content-encoding", "").strip().lower()
        decompressor = None
        if encoding == "gzip":
            decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
        elif encoding == "deflate":
            decompressor = zlib.decompressobj()
        buf = bytearray()
        while True:
            msg = await self._receive()
            if msg["type"] == "http.disconnect":
                self._disconnected.set()
                self._body_done.set()
                raise ConnectionResetError("client disconnected while reading body")
            chunk = msg.get("body", b"")
            if chunk:
                self.bytes_received += len(chunk)
                if self.bytes_received > MAX_REQUEST_BODY:
                    raise _PayloadTooLarge
                if decompressor is not None:
                    remaining = MAX_REQUEST_BODY - len(buf)
                    piece = decompressor.decompress(chunk, remaining + 1)
                    if (
                        len(buf) + len(piece) > MAX_REQUEST_BODY
                        or decompressor.unconsumed_tail
                    ):
                        raise _PayloadTooLarge
                    buf.extend(piece)
                else:
                    buf.extend(chunk)
            if not msg.get("more_body", False):
                self._body_done.set()
                break
        if decompressor is not None:
            remaining = MAX_REQUEST_BODY - len(buf)
            tail = decompressor.flush(remaining + 1)
            if len(buf) + len(tail) > MAX_REQUEST_BODY:
                raise _PayloadTooLarge
            buf.extend(tail)
        return bytes(buf)

    async def json(self) -> Any:
        raw = await self.read()
        try:
            return from_json(raw)
        except ValueError:
            return json.loads(raw)

    async def iter_body(self) -> AsyncIterator[bytes]:
        if self.content_length is not None and self.content_length > MAX_REQUEST_BODY:
            raise _PayloadTooLarge
        while True:
            msg = await self._receive()
            if msg["type"] == "http.disconnect":
                self._disconnected.set()
                self._body_done.set()
                raise ConnectionResetError("client disconnected while streaming body")
            chunk = msg.get("body", b"")
            if chunk:
                self.bytes_received += len(chunk)
                if self.bytes_received > MAX_REQUEST_BODY:
                    raise _PayloadTooLarge
                yield chunk
            if not msg.get("more_body", False):
                self._body_done.set()
                break

    def mark_body_done(self) -> None:
        self._body_done.set()

    async def wait_disconnect(self) -> None:
        await self._body_done.wait()
        while not self._disconnected.is_set():
            msg = await self._receive()
            if msg["type"] == "http.disconnect":
                self._disconnected.set()
                return


class _ASGIResponse:
    """In-memory HTTP response with an explicit byte body and Content-Type."""

    def __init__(
        self,
        body: bytes = b"",
        *,
        status: int = 200,
        content_type: str | None = None,
        headers: Mapping[str, str] | list[tuple[bytes, bytes]] | None = None,
    ) -> None:
        self.body = body
        self.status = status
        raw_headers: list[tuple[bytes, bytes]] = []
        has_ct = False
        has_cl = False
        if isinstance(headers, Mapping):
            for k, v in headers.items():
                kl = k.lower().encode("latin-1")
                if kl == b"content-type":
                    has_ct = True
                elif kl == b"content-length":
                    has_cl = True
                raw_headers.append((kl, v.encode("latin-1")))
        elif headers is not None:
            for kb, vb in headers:
                kl = kb.lower()
                if kl == b"content-type":
                    has_ct = True
                elif kl == b"content-length":
                    has_cl = True
                raw_headers.append((kl, vb))
        if content_type is not None and not has_ct:
            raw_headers.append((b"content-type", content_type.encode("latin-1")))
        if not has_cl:
            raw_headers.append((b"content-length", str(len(body)).encode("ascii")))
        self.headers = raw_headers

    @property
    def content_type(self) -> str:
        for k, v in self.headers:
            if k == b"content-type":
                return v.decode("latin-1")
        return "application/octet-stream"

    async def send(self, send: _ASGISend) -> None:
        await send(
            {
                "type": "http.response.start",
                "status": self.status,
                "headers": self.headers,
            }
        )
        await send(
            {"type": "http.response.body", "body": self.body, "more_body": False}
        )


def _json_response(data: Any, *, status: int = 200) -> _ASGIResponse:
    return _ASGIResponse(
        json.dumps(data).encode("utf-8"),
        status=status,
        content_type="application/json; charset=utf-8",
    )


def _error_response(dialect: Dialect, message: str, *, status: int) -> _ASGIResponse:
    """Keep the native error classification consistent with its HTTP status."""
    return _json_response(
        dialect.error_body(message, status_code=status), status=status
    )


def _completion_response(completion: dict | None) -> _ASGIResponse:
    """Serialize a model's JSON-native response without an intermediate string."""
    try:
        body = to_json(completion, inf_nan_mode="constants")
    except PydanticSerializationError:
        return _json_response(completion)
    return _ASGIResponse(body, content_type="application/json; charset=utf-8")


def _capture_response(response: _ASGIResponse) -> ReplayResponse:
    return ReplayResponse(
        status=response.status,
        body=response.body,
        content_type=response.content_type,
    )


def _replay_response(response: ReplayResponse) -> _ASGIResponse:
    return _ASGIResponse(
        response.body,
        status=response.status,
        content_type=response.content_type,
    )


@dataclass(frozen=True)
class _IdempotentAttempt:
    session: RolloutSession
    keys: tuple[str, ...]
    request: IdempotentRequest
    future: asyncio.Future[ReplayResponse | None]


def _finish_idempotent_attempt(
    request: _ASGIRequest, response: ReplayResponse | None
) -> None:
    attempt = request.idempotent_attempt
    if attempt is None:
        return
    record = attempt.request
    if record.inflight is attempt.future:
        record.inflight = None
    if record.response is None:
        for key in attempt.keys:
            if attempt.session.idempotent_requests.get(key) is record:
                attempt.session.idempotent_requests.pop(key)
    if not attempt.future.done():
        attempt.future.set_result(response)
    if record.response is not None:
        _prune_idempotent_requests(attempt.session, time.monotonic())


def _prune_idempotent_requests(session: RolloutSession, now: float) -> None:
    """Expire and cap completed replays; active attempts are never evicted.

    A reply that no later turn builds on is never evicted either: the agent may not have
    received it, and its SDK retries the request only after the client's timeout, which
    can be longer than the cache's lifetime. Without the replay, the retry would commit a
    second reply under the same parent, and the lost reply would end its own branch.
    """
    requests = session.idempotent_requests
    # When the cache fits and nothing has expired, we need no graph walk.
    if len(requests) <= IDEMPOTENCY_CACHE_MAX_COMPLETED and all(
        request.response is None
        or now - (request.completed_at or 0.0) < IDEMPOTENCY_CACHE_TTL_SECONDS
        for request in requests.values()
    ):
        return
    nodes = session.trace.nodes
    # A committed reply can only have children appended after it. Restrict
    # the walk to the suffix following the oldest cached reply.
    oldest = min(
        (r.node for r in requests.values() if r.node is not None),
        default=len(nodes),
    )
    recent = itertools.islice(reversed(nodes), max(0, len(nodes) - oldest - 1))
    parents = {node.parent for node in recent}
    expired = []
    completed = []
    for key, request in requests.items():
        if request.response is None or request.inflight is not None:
            continue
        if (
            request.node is not None
            and request.node < len(nodes)
            and request.node not in parents
        ):
            continue
        completed_at = request.completed_at or 0.0
        if now - completed_at >= IDEMPOTENCY_CACHE_TTL_SECONDS:
            expired.append(key)
        else:
            completed.append((key, completed_at))
    for key in expired:
        del requests[key]
    excess = len(completed) - IDEMPOTENCY_CACHE_MAX_COMPLETED
    if excess > 0:
        completed.sort(key=lambda item: item[1])
        for key, _ in completed[:excess]:
            del requests[key]


async def _collect_stream(
    dialect: Dialect, reply: RelayReply
) -> tuple[Response, bytes]:
    """Read a relayed provider stream whole: the assembled response and the events to serve
    for it. Comment-only events (the provider's own keepalives) are dropped; the served
    stream sends its own."""
    events = io.BytesIO()
    parser = dialect.stream_parser()
    saw_terminal = False
    try:
        async for chunk in reply.chunks:
            if not has_sse_data(chunk):
                continue
            events.write(chunk)
            saw_terminal |= dialect.is_terminal_event(chunk)
            if parser.on_done is not None and is_sse_done_event(chunk):
                parser.on_done()
            parser.feed(chunk)
        if not saw_terminal:
            raise ProviderError("upstream stream ended before its terminal event")
        return parser.finish(), events.getvalue()
    except RolloutError:
        raise
    except Exception as e:  # a malformed provider stream
        raise ProviderError(str(e)) from e
    finally:
        await reply.close()


async def _buffered_stream(
    request: _ASGIRequest,
    dialect: Dialect,
    pending: Awaitable[_ASGIResponse],
) -> _ASGIResponse | _SentResponse:
    """Serve a turn to an SSE client once it is committed, keeping the connection alive
    while it is produced. A result within the grace period is served as is; after it the
    stream is committed and sent the dialect's keepalives, so neither a proxy's timeout
    nor a client's own idle timeout cuts a long turn. Once committed, a failure is framed
    as the dialect's SSE error. A reader that goes away leaves the turn running for its
    retries to coalesce onto."""
    task = asyncio.ensure_future(pending)
    started = time.monotonic()
    disconnect_task: asyncio.Task[None] | None = None
    try:
        done, _ = await asyncio.wait({task}, timeout=KEEPALIVE_GRACE_SECONDS)
        if done:
            return task.result()
        disconnect_task = asyncio.create_task(request.wait_disconnect())
        stream_headers = [
            (b"content-type", b"text/event-stream"),
            (b"cache-control", b"no-cache"),
            (b"connection", b"keep-alive"),
            (b"x-accel-buffering", b"no"),
        ]
        connected = not request.disconnected
        try:
            if connected:
                await request._send(
                    {
                        "type": "http.response.start",
                        "status": 200,
                        "headers": stream_headers,
                    }
                )
            first = True
            while not task.done():
                if request.disconnected:
                    connected = False
                    logger.warning(
                        "Lost the stream reader after %s",
                        format_time(time.monotonic() - started),
                    )
                    break
                if connected:
                    await request._send(
                        {
                            "type": "http.response.body",
                            "body": dialect.stream_keepalive(first),
                            "more_body": True,
                        }
                    )
                    first = False
                await asyncio.wait(
                    {task, disconnect_task},
                    timeout=KEEPALIVE_INTERVAL_SECONDS,
                    return_when=asyncio.FIRST_COMPLETED,
                )
        except (ConnectionError, ClientDisconnected):
            # A reader that goes away mid-turn is the failure a tunnel or proxy drop looks
            # like from here; its retry (if any) coalesces onto this turn.
            connected = False
            logger.warning(
                "Lost the stream reader after %s",
                format_time(time.monotonic() - started),
            )
        response = await task
        replay = _capture_response(response)
        # Release coalesced retries now rather than after the write to this reader.
        _finish_idempotent_attempt(request, replay)
        if connected and not request.disconnected:
            try:
                body = (
                    replay.body
                    if response.status < 400
                    else dialect.stream_error(
                        from_json(replay.body), status_code=response.status
                    )
                )
                await request._send(
                    {
                        "type": "http.response.body",
                        "body": body,
                        "more_body": False,
                    }
                )
            except (ConnectionError, ClientDisconnected):
                logger.warning(
                    "Lost the stream reader before the turn was served after %s",
                    format_time(time.monotonic() - started),
                )
        return _SENT
    finally:
        if disconnect_task is not None and not disconnect_task.done():
            disconnect_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await disconnect_task
        if not task.done():
            logger.info(
                "Cancelled the streamed turn after %s",
                format_time(time.monotonic() - started),
            )
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


class InterceptionServer(Interception):
    """A server that proxies model calls for one or more rollouts — and is itself the
    single-server `Interception` (the pools compose several of these). When a consumer
    needs a public URL, it mints the configured tunnel and binds where that tunnel says;
    otherwise it stays on host loopback."""

    def __init__(
        self,
        config: InterceptionServerConfig | None = None,
        requires_tunnel: bool = False,
        state_service_secrets: Collection[str] = (),
    ) -> None:
        super().__init__(requires_tunnel=requires_tunnel)
        self.sessions: dict[str, RolloutSession] = {}
        self.clients: dict[str, Client] = {}
        self._client_stack = contextlib.AsyncExitStack()
        self._models: httpx.AsyncClient | None = None
        self.state_sessions: dict[str, RolloutSession] = {}
        self.state_routes: dict[str, RolloutSession] = {}
        self.mcp_routes: dict[str, _MCPRoute] = {}
        self.state_service_secrets = frozenset(state_service_secrets)
        self.config = config or InterceptionServerConfig()
        self.tunnel: Tunnel | None = (
            make_tunnel(self.config.tunnel) if requires_tunnel else None
        )
        self.healthy = True
        self._replacing: asyncio.Task | None = None
        self._lost_again = False
        """A tunnel was lost while a replacement was under way: replace it once more."""
        self._tunnel_stack: contextlib.AsyncExitStack | None = None
        """Holds the current tunnel open, apart from the server's stack so that a
        replacement closes the tunnel it replaces."""
        if self.tunnel is not None:
            self.tunnel.on_gone = self._handle_tunnel_gone
        self.host = "127.0.0.1"
        self.port = 0
        self.base_url = ""  # set by `start`
        self._server: uvicorn.Server | None = None
        self._serve_task: asyncio.Task[None] | None = None

    @property
    def load(self) -> int:
        """Rollouts currently registered — what the pools balance on."""
        return len(self.sessions)

    def _handle_tunnel_gone(self) -> None:
        """Take no more rollouts: the URL will never work again. Rollouts that can move
        (`RolloutSession.reroute`) follow this server to a new tunnel; the others fail."""
        self.healthy = False
        logger.error("Lost the interception tunnel url=%s", self.base_url)
        movable = False
        for session in list(self.sessions.values()):
            if session.reroute is None:
                session.error = TunnelError("interception tunnel lost")
                session.release()
            else:
                movable = True
        if not movable:
            return
        if self._replacing is None or self._replacing.done():
            self._replacing = asyncio.create_task(self._replace_tunnels())
        else:
            self._lost_again = True

    async def _replace_tunnels(self) -> None:
        """Replace the tunnel until no loss arrived while a replacement was under way."""
        while True:
            self._lost_again = False
            await self._replace_tunnel()
            if not self._lost_again:
                return

    async def _replace_tunnel(self) -> None:
        """Open a new tunnel to this server and reroute its movable rollouts to it. A
        rollout that does not move fails as on a lost tunnel."""
        assert self.tunnel is not None
        try:
            base_url = await self._expose()
        except TunnelError as error:
            logger.error("interception tunnel replacement failed: %s", error)
            base_url = None
        else:
            logger.warning(
                "interception tunnel replaced: url=%s -> %s", self.base_url, base_url
            )
            self.base_url = base_url

        async def move(session: RolloutSession) -> None:
            try:
                if base_url is None:
                    raise TunnelError("interception tunnel lost")
                assert session.reroute is not None
                await session.reroute(base_url)
            except Exception as error:  # noqa: BLE001 - one rollout's failure is its own
                logger.warning(
                    "rollout %s did not move to the new tunnel: %s",
                    session.trace.id,
                    error,
                )
                session.error = (
                    error
                    if isinstance(error, RolloutError)
                    else TunnelError(f"interception tunnel lost: {error}")
                )
                session.release()

        await asyncio.gather(
            *(
                move(session)
                for session in list(self.sessions.values())
                if session.reroute is not None and not session.released
            )
        )

    async def stop(self) -> None:
        if self._replacing is not None:
            self._replacing.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._replacing
        # Lazy clients can be created after the listener starts. Stop accepting
        # requests and drain the handlers before closing their upstream pools.
        try:
            async with self._client_stack:
                await super().stop()
        finally:
            self.clients.clear()
            self._models = None

    def _client(self, config: BaseClientConfig) -> Client:
        """The server-owned client for `config` — one per distinct endpoint config, shared
        by every session registered under it, so the rollouts this server multiplexes reuse
        one bounded keepalive pool instead of each opening (and tearing down) their own
        connections. Closed with the server."""
        key = config.model_dump_json()
        client = self.clients.get(key)
        if client is None:
            client = self.clients[key] = resolve_client(config)
            self._client_stack.push_async_callback(client.close)
        return client

    def register(self, session: RolloutSession) -> tuple[str, str]:
        """Register separate capabilities for model inference and private task state, and
        assign the session its server-owned model client."""
        if not self.healthy:
            raise TunnelError("interception tunnel lost")
        session.client = self._client(session.ctx.client)
        model_secret = secrets.token_urlsafe(16)
        state_secret = secrets.token_urlsafe(16)
        self.sessions[model_secret] = session
        if not session.judge_only:
            self.state_sessions[state_secret] = session
            self.state_routes[session.trace.id] = session
            session.proxy_mcp = partial(self.proxy_mcp, model_secret)
        return model_secret, state_secret

    def unregister(self, model_secret: str, state_secret: str) -> None:
        session = self.sessions.pop(model_secret, None)
        self.state_sessions.pop(state_secret, None)
        if session is not None:
            if not session.judge_only:
                session.proxy_mcp = None
                self.state_routes.pop(session.trace.id, None)
                for capability, route in list(self.mcp_routes.items()):
                    if route.session is session:
                        del self.mcp_routes[capability]
            # The rollout concluded; its trace is sealed. Cancel straggler handlers
            # (uvicorn keeps them alive past client death) so a slow upstream call
            # can't commit a late turn onto the concluded trace.
            session.release()

    @asynccontextmanager
    async def acquire(self, session: RolloutSession) -> AsyncIterator[Slot]:
        model_secret, state_secret = self.register(session)
        try:
            yield self.base_url, model_secret, state_secret
        finally:
            self.unregister(model_secret, state_secret)

    @asynccontextmanager
    async def proxy_mcp(self, model_secret: str, url: str) -> AsyncIterator[str]:
        """Expose one fixed host backend with its own capability, revoked before reuse.

        All harnesses accept URLs, including ACP consumers. A fresh URL capability
        grants only this MCP endpoint, never the private task/state or model channels.
        Only the launcher can register destinations; request paths cannot select one.
        """
        session = self.sessions[model_secret]
        capability = secrets.token_urlsafe(32)
        # Long-lived MCP streams use the consumer's timeout and rollout cancellation.
        # No redirects, environment proxies, cookies from other routes, or retries.
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(None, connect=5.0),
            limits=httpx.Limits(max_connections=None, max_keepalive_connections=8),
            trust_env=False,
        ) as client:
            route = _MCPRoute(session, url, client)
            self.mcp_routes[capability] = route
            try:
                yield f"{self.base_url.rstrip('/')}/mcp/{capability}"
            finally:
                self.mcp_routes.pop(capability, None)
                handlers = list(route.handlers)
                for handler in handlers:
                    handler.cancel()
                await run_shielded(asyncio.gather(*handlers, return_exceptions=True))

    async def handle_mcp(self, request: _ASGIRequest) -> _ASGIResponse | _SentResponse:
        route = self.mcp_routes.get(request.match_info["capability"])
        if route is None or route.session.released:
            return _json_response({"error": "unauthorized"}, status=401)
        handler = asyncio.current_task()
        assert handler is not None
        route.session.adopt(handler)
        route.handlers.add(handler)
        pending = asyncio.create_task(self._forward_mcp(request, route))
        disconnect = asyncio.create_task(request.wait_disconnect())
        try:
            # Model handlers intentionally survive disconnects for coalesced retries.
            # MCP handlers must instead close even an idle SSE stream on disconnect.
            done, _ = await asyncio.wait(
                {pending, disconnect}, return_when=asyncio.FIRST_COMPLETED
            )
            if pending not in done:
                raise asyncio.CancelledError
            return await pending
        finally:
            disconnect.cancel()
            pending.cancel()
            await run_shielded(
                asyncio.gather(disconnect, pending, return_exceptions=True)
            )
            route.handlers.discard(handler)

    async def _forward_mcp(
        self, request: _ASGIRequest, route: _MCPRoute
    ) -> _ASGIResponse | _SentResponse:
        headers = httpx.Headers(request.headers.multi_items())
        blocked = _HOP_HEADERS | set(
            map(str.strip, headers.get("connection", "").lower().split(","))
        )
        # ASGI passes raw request bytes; preserve content-encoding while letting
        # HTTPX supply backend Host and framing.
        for name in blocked | {"host", "content-length"}:
            headers.pop(name, None)
        has_body = (
            request.method not in {"GET", "HEAD", "DELETE", "OPTIONS"}
            or request.content_length is not None
            or "transfer-encoding" in request.headers
        )
        if not has_body:
            request.mark_body_done()
        upstream = httpx.Request(
            request.method,
            httpx.URL(route.url).copy_with(query=request.query_bytes),
            headers=headers,
            content=request.iter_body() if has_body else b"",
        )
        prepared = False
        response = None
        try:
            # send(Request) forwards only this request's headers, without stored cookies.
            response = await route.client.send(upstream, stream=True)
            resp_blocked = _HOP_HEADERS | set(
                map(
                    str.strip, response.headers.get("connection", "").lower().split(",")
                )
            )
            resp_headers = [
                (name.lower().encode("latin-1"), value.encode("latin-1"))
                for name, value in response.headers.multi_items()
                if name.lower() not in resp_blocked
            ]
            await request._send(
                {
                    "type": "http.response.start",
                    "status": response.status_code,
                    "headers": resp_headers,
                }
            )
            prepared = True
            async for chunk in response.aiter_raw():
                await request._send(
                    {
                        "type": "http.response.body",
                        "body": chunk,
                        "more_body": True,
                    }
                )
            await request._send(
                {"type": "http.response.body", "body": b"", "more_body": False}
            )
            return _SENT
        except httpx.TransportError as error:
            if prepared:
                # A truncated response is a failed call, never a successful partial result.
                raise _TruncatedStream from error
            return _json_response(
                {"error": "MCP backend unavailable"},
                status=504 if isinstance(error, httpx.TimeoutException) else 502,
            )
        finally:
            if response is not None:
                await run_shielded(response.aclose())

    def _handler_for(self, dialect: Dialect):
        """Bind a route's dialect to the request handler — the route the SDK posts to is what
        selects the wire format (see `dialects.DIALECTS`)."""

        async def handler(request: _ASGIRequest) -> _ASGIResponse | _SentResponse:
            session = self.sessions.get(dialect.secret(request.headers))
            try:
                with session.waits() if session else contextlib.nullcontext():
                    response = await self.handle_request(request, dialect)
            except BaseException:
                _finish_idempotent_attempt(request, None)
                raise
            replay = (
                _capture_response(response)
                if isinstance(response, _ASGIResponse)
                else None
            )
            _finish_idempotent_attempt(request, replay)
            return response

        return handler

    def _aux_handler_for(self, dialect: Dialect, route: str):
        async def handler(request: _ASGIRequest) -> _ASGIResponse:
            return await self.handle_aux(request, dialect, route)

        return handler

    async def handle_health(self, request: _ASGIRequest) -> _ASGIResponse:
        return _ASGIResponse(
            b"ok",
            content_type="text/plain; charset=utf-8",
            headers={"Connection": "close"},  # see HEALTH_PATH
        )

    def _build_asgi_app(self):
        routes: list[
            tuple[
                str,
                re.Pattern[str],
                Callable[[_ASGIRequest], Awaitable[_ASGIResponse | _SentResponse]],
            ]
        ] = [
            ("GET", _compile_route(HEALTH_PATH), self.handle_health),
        ]
        for dialect in DIALECTS:
            for route in dialect.routes:
                routes.append(
                    ("POST", _compile_route(route), self._handler_for(dialect))
                )
            for aux in dialect.aux_routes:
                routes.append(
                    ("POST", _compile_route(aux), self._aux_handler_for(dialect, aux))
                )
        routes.extend(
            [
                ("GET", _compile_route("/v1/models"), self.handle_models),
                # Tool servers use a state-only capability; the model bearer cannot reach these.
                ("GET", _compile_route("/state"), self.handle_state_get),
                ("PUT", _compile_route("/state"), self.handle_state_put),
                ("POST", _compile_route("/tool"), self.handle_tool),
                # A launched tool server fetches its rollout's task here to run `setup_task` — the task
                # is never passed via env, only over this channel, keyed by the state bearer.
                ("GET", _compile_route("/task"), self.handle_task_get),
                ("*", _compile_route("/mcp/{capability}"), self.handle_mcp),
            ]
        )

        async def app(
            scope: dict[str, Any], receive: _ASGIReceive, send: _ASGISend
        ) -> None:
            if scope["type"] != "http":
                return

            req_headers = httpx.Headers(scope.get("headers") or ())
            raw_len = req_headers.get("content-length")
            has_unread_body = "transfer-encoding" in req_headers or (
                raw_len is not None and raw_len.strip() != "0"
            )
            request: _ASGIRequest | None = None

            async def marked_send(message: dict[str, Any]) -> None:
                if message["type"] == "http.response.start":
                    headers: list[tuple[bytes, bytes]] = list(
                        message.get("headers") or ()
                    )
                    if not any(k.lower() == _SERVER_HEADER_BYTES for k, _ in headers):
                        headers.append((_SERVER_HEADER_BYTES, b"1"))
                    # Close keep-alive connections when answering before the request body
                    # is fully consumed so leftover body bytes cannot desync the socket.
                    if (
                        has_unread_body
                        and (request is None or not request.body_done)
                        and not any(k.lower() == b"connection" for k, _ in headers)
                    ):
                        headers.append((b"connection", b"close"))
                    message = {**message, "headers": headers}
                await send(message)

            method = scope["method"]
            path = scope["path"]
            matched_handler = None
            match_info: dict[str, str] = {}
            path_matched = False
            for route_method, pattern, handler in routes:
                if (m := pattern.match(path)) is None:
                    continue
                path_matched = True
                if route_method == "*" or route_method == method:
                    matched_handler = handler
                    match_info = m.groupdict()
                    break

            if matched_handler is None:
                response = _ASGIResponse(
                    b"Method Not Allowed" if path_matched else b"Not Found",
                    status=405 if path_matched else 404,
                    content_type="text/plain; charset=utf-8",
                )
                await response.send(marked_send)
                return

            request = _ASGIRequest(scope, receive, marked_send, match_info)
            with isolated():
                try:
                    result = await matched_handler(request)
                except _PayloadTooLarge:
                    await _ASGIResponse(
                        b"Payload Too Large",
                        status=413,
                        content_type="text/plain; charset=utf-8",
                    ).send(marked_send)
                    return
                if isinstance(result, _ASGIResponse):
                    await result.send(marked_send)

        return app

    async def _stop_server(self) -> None:
        server, self._server = self._server, None
        task, self._serve_task = self._serve_task, None
        if server is None or task is None:
            return
        server.should_exit = True
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=10.0)
        except TimeoutError:
            server.force_exit = True
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def start(self) -> None:
        app = self._build_asgi_app()
        # Without a tunnel, local URL translation reaches an ephemeral loopback port.
        # Otherwise the tunnel determines the bind address and publishes it.
        if self.tunnel is None:
            self.host, bind_port = "127.0.0.1", 0
        else:
            self.host, bind_port = self.tunnel.bind_host, self.tunnel.bind_port
        # Pass IPPROTO_TCP and set TCP_NODELAY explicitly: CPython's asyncio._set_nodelay
        # checks `sock.proto == IPPROTO_TCP`, which skips default proto=0 pre-bound sockets and
        # triggers a 40ms Nagle + delayed-ACK stall on uvicorn's split header/body writes.
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            sock.bind((self.host, bind_port))
        except Exception:
            sock.close()
            raise
        self.port = sock.getsockname()[1]  # actual bound port
        # MCP paths are bearer capabilities, so do not write them to access logs.
        config = uvicorn.Config(
            app,
            host=self.host,
            port=self.port,
            access_log=False,
            log_level="critical",
            lifespan="off",
            interface="asgi3",
            http="h11",
            timeout_graceful_shutdown=5,
        )
        server = _NoSignalServer(config)
        self._server = server
        self._serve_task = asyncio.create_task(server.serve(sockets=[sock]))
        # Register shutdown immediately so cancellation during startup never leaks
        # the listening socket or serve task.
        self.stack.push_async_callback(self._stop_server)
        while not server.started and not self._serve_task.done():
            await asyncio.sleep(0.005)
        if not server.started:
            task = self._serve_task
            self._server = None
            self._serve_task = None
            sock.close()
            if task is not None:
                await task
            raise RuntimeError(
                f"Failed to start interception server on {self.host}:{self.port}"
            )
        logger.info(
            "Started interception server url=http://%s:%d", self.host, self.port
        )
        self.stack.callback(
            logger.info,
            "Stopped interception server url=http://%s:%d",
            self.host,
            self.port,
        )
        if self.tunnel is None:
            self.base_url = f"http://127.0.0.1:{self.port}"
        else:
            self.stack.push_async_callback(self._close_tunnel)
            self.base_url = await self._expose()

    async def _expose(self) -> str:
        """Open a tunnel to this server. The tunnel it replaces is closed first: a lost
        tunnel's frpc would otherwise run until the server stops."""
        assert self.tunnel is not None
        await self._close_tunnel()
        stack = contextlib.AsyncExitStack()
        url = await stack.enter_async_context(self.tunnel.expose(self.port))
        self._tunnel_stack = stack
        return url

    async def _close_tunnel(self) -> None:
        stack, self._tunnel_stack = self._tunnel_stack, None
        if stack is not None:
            await stack.aclose()

    def _fail(
        self,
        session: RolloutSession,
        dialect: Dialect,
        error: RolloutError,
    ) -> _ASGIResponse:
        """Stash a model-turn-adjacent failure so the rollout re-raises it as the real
        cause, and report it to the harness as an HTTP error."""
        session.error = error
        logger.warning("Failed turn - %s: %s", type(error).__name__, clip(str(error)))
        return _error_response(
            dialect, str(error), status=getattr(error, "status_code", 502)
        )

    async def _abort(self, session: RolloutSession, error: RolloutError) -> NoReturn:
        """End the rollout's segment with a request hook's failure. The harness gets no
        reply: the rollout cancels its turn, and releasing the session cancels this
        handler."""
        logger.warning(
            "rollout %s failed: %s: %s", session.trace.id, type(error).__name__, error
        )
        session.abort(error)
        await asyncio.get_running_loop().create_future()
        raise AssertionError("unreachable")

    def mediate_capabilities(
        self, session: RolloutSession, dialect: Dialect, body: dict
    ) -> tuple[dict, list[str]]:
        policy = (
            session.network_policy_source()
            if session.network_policy_source is not None
            else session.network_policy
        )
        if not policy.network_restricted:
            return body, []
        mediated, capabilities = dialect.mediate_external_capabilities(body, policy)
        capabilities = list(dict.fromkeys(capabilities))
        if capabilities:
            logger.warning(
                "Removed provider content or capabilities that the network policy "
                "blocks or cannot enforce paths=%s",
                ",".join(capabilities),
            )
        return mediated, capabilities

    async def handle_tool(self, request: _ASGIRequest) -> _ASGIResponse:
        """`POST /tool`: the harness's gate asks whether to run a tool call — its
        `{tool_call_id, name, arguments}` in, the verdict of `RolloutSession.decide_tool`
        out. The model bearer keys it: it never alters what the model already received."""
        session = self.sessions.get(
            request.headers.get("Authorization", "").removeprefix("Bearer ")
        )
        if session is None or session.judge_only:
            return _json_response({"error": "unauthorized"}, status=401)
        session.adopt(asyncio.current_task())
        if session.released:
            return _json_response({"error": "rollout concluded"}, status=409)
        body = from_json(await request.read())
        with session.waits():
            await session.flowing.wait()
            try:
                # A verdict's request hooks can write to the trace while a snapshot
                # begins: it records the trace only once they are done, and the box
                # gets the verdict only once it runs again.
                with session.committing():
                    verdict = await session.decide_tool(
                        str(body.get("tool_call_id", "")),
                        body.get("name"),
                        body.get("arguments"),
                        codex_thread_id=body.get("codex_thread_id"),
                    )
            except RolloutError as error:
                session.error = error
                await session.flowing.wait()
                return _json_response({"error": str(error)}, status=400)
            await session.flowing.wait()
            return _json_response(verdict)

    def record_call(
        self,
        session: RolloutSession,
        dialect: Dialect,
        request: dict | None,
        started: float,
        *,
        node: int | None = None,
        streaming: bool = False,
        finish_reason: "FinishReason" = None,
        usage: "Usage | None" = None,
        error: BaseException | None = None,
        policy_paths: list[str] | None = None,
        acp: ACPInfo | None = None,
    ) -> None:
        """Append one provider exchange to the trace's per-call records (`Trace.calls`):
        the model + effective settings that went upstream, timing, and — when the call
        committed no turn — the error, coupled to the exchange that raised it. Called
        once per real exchange; replayed/coalesced SDK retries never reach it."""
        if (
            session.released
        ):  # the trace is sealed — a straggler exchange isn't recorded
            return
        sampling = None
        if request is not None:
            try:
                sampling = dialect.parse_sampling(request)
            except ValidationError:
                # A malformed harness knob must not kill recording (this runs in the
                # exchange's `finally`); the provider rejects the request on its own.
                logger.warning("Could not record call settings", exc_info=True)
        call = ModelCall(
            node=node,
            model=request.get("model") if request is not None else None,
            sampling=sampling,
            endpoint=dialect.resolve_upstream_path(
                str(request.get("model") or ""), streaming=streaming
            )
            if request is not None
            else dialect.upstream_path,
            finish_reason=finish_reason,
            usage=usage,
            time=TimeSpan(start=started, end=time.time()),
            error=None if error is None else Error.from_exception(error),
            policy=PolicyEvent(
                code=PROVIDER_CAPABILITY_POLICY_CODE,
                paths=policy_paths,
            )
            if policy_paths
            else None,
            acp=acp,
        )
        session.trace.calls.append(call)
        if not session.judge_only and session.limits.turn_capped(call):
            session.trace.stop("max_turn_tokens")
        session.trace.notify()

    async def handle_request(
        self, request: _ASGIRequest, dialect: Dialect
    ) -> _ASGIResponse | _SentResponse:
        session = self.sessions.get(dialect.secret(request.headers))
        if session is None:
            logger.warning("Rejected an unauthorized request")
            return _error_response(dialect, "unauthorized", status=401)
        session.adopt(asyncio.current_task())
        started = time.monotonic()
        try:
            raw = await request.read()
        except ConnectionError:
            # Client dropped mid-upload.
            logger.warning(
                "Lost the request body after %s received=%d/%s bytes",
                format_time(time.monotonic() - started),
                request.bytes_received,
                request.content_length or "?",
            )
            raise
        try:
            body = from_json(raw)
        except ValueError:
            body = json.loads(raw)
        codex_request_kind = (
            _codex_request_kind(request.headers, body)
            if session.codex_version and dialect.name == "responses"
            else None
        )
        # One context for the whole request: a route updated while it is in flight applies
        # from the next request, never to half of this one.
        ctx = session.ctx
        session.route.dialect = dialect
        session.client = client = self._client(ctx.client)
        model = ctx.model or dialect.request_model(request, body)
        if not isinstance(model, str) or not model:
            return _error_response(dialect, "model is required", status=400)
        body = dialect.apply_overrides(
            body, model, ctx.sampling, authoritative=not session.judge_only
        )
        # Before parsing: rewrites, replay and the trace all address messages by position.
        body = await client.order_request(dialect, body, ctx.sampling)
        streaming = dialect.streaming(body, request.path)
        # A streamed request is served whole once its turn commits: the eval client's
        # provider stream is read to the end, and the train client generates the response.
        relay = streaming and not isinstance(ctx.client, TrainClientConfig)
        req_hash = await _request_digest(raw)
        # Drop our local alias after hashing so the wire body does not survive model inference.
        del raw
        try:
            acp, upstream_headers = extract_acp_info(request.headers)
        except ValueError as error:
            return _error_response(dialect, str(error), status=400)
        upstream_session_id = routing_session_id(
            session.trace.id, acp.agent_session_id if acp is not None else None
        )
        logger.debug(
            "Received %s request stream=%s retry=%s",
            request.path,
            streaming,
            request.headers.get(RETRY_COUNT_HEADER, "0"),
        )
        # Graph atomicity under retries: one logical buffered call must commit at most
        # one turn. An explicit key identifies that call directly; only the SDK's retry
        # marker activates body-digest replay, since an unmarked repeated body can be a
        # legitimate later turn. A call is recorded under both: a box's relay keys each
        # request it forwards, and the SDK's own retry of it comes with a new key.
        retried = is_retried_request(request.headers)
        idempotent: IdempotentRequest | None = None
        idempotency_key = request.headers.get(IDEMPOTENCY_KEY_HEADER)
        binding = (request.path, req_hash)
        digest_key = f"retry:{request.path}:{req_hash.hex()}"
        keys: tuple[str, ...] = (digest_key,)
        if idempotency_key:
            keys = (f"explicit:{idempotency_key}", digest_key)
            # This key identifies the harness-to-interception hop. The server owns its
            # replay semantics, and the body has since been rewritten with rollout model
            # and sampling overrides, so never expose the local key to the provider.
            upstream_headers = {
                name: value
                for name, value in upstream_headers.items()
                if name.lower() != IDEMPOTENCY_KEY_HEADER.lower()
            }
        # The request's own key: the explicit one when the harness sent it.
        replay_key = keys[0]

        now = time.monotonic()
        _prune_idempotent_requests(session, now)
        if idempotency_key:
            idempotent = session.idempotent_requests.get(keys[0])
        if idempotent is None and retried:
            idempotent = session.idempotent_requests.get(digest_key)
        if idempotent is not None and idempotent.binding != binding:
            return _error_response(
                dialect,
                "Idempotency-Key was reused with a different request",
                status=400,
            )
        if idempotent is not None and idempotent.response is not None:
            logger.debug("Replayed an idempotent request")
            idempotent.completed_at = now
            await session.flowing.wait()
            idempotent.sent = True
            idempotent.completed_at = time.monotonic()
            return _replay_response(idempotent.response)

        if not session.judge_only:
            try:
                if isinstance(dialect, ChatDialect) and isinstance(
                    body.get("messages"), list
                ):
                    model_request = dialect.parse_request(body, session.last_request)
                    session.last_request = (
                        [
                            dict(raw) if isinstance(raw, dict) else raw
                            for raw in body["messages"]
                        ],
                        list(model_request.messages),
                    )
                else:
                    model_request = dialect.parse_request(body)
            except ValueError as error:
                # Like a reply, an error must not reach a box a snapshot is stopping.
                await session.flowing.wait()
                return _error_response(dialect, str(error), status=400)
        if session.released:
            return _error_response(dialect, "rollout concluded", status=409)
        if not session.judge_only and session.stopped:
            await session.flowing.wait()
            return _error_response(
                dialect, f"rollout stopped: {session.trace.stop_condition}", status=400
            )
        if idempotent is None:
            idempotent = IdempotentRequest(binding=binding)
        for key in keys:
            session.idempotent_requests[key] = idempotent

        async def coalesced(
            inflight: "asyncio.Future[ReplayResponse | None]",
        ) -> _ASGIResponse:
            logger.debug("Coalesced a retry onto the in-flight turn")
            response = await asyncio.shield(inflight)
            if response is None:
                return _error_response(dialect, "upstream attempt failed", status=503)
            await session.flowing.wait()
            idempotent.sent = True
            idempotent.completed_at = time.monotonic()
            return _replay_response(response)

        def respond(
            pending: Awaitable[_ASGIResponse],
        ) -> Awaitable[_ASGIResponse | _SentResponse]:
            if streaming:
                return _buffered_stream(request, dialect, pending)
            return pending

        if idempotent.inflight is not None:
            return await respond(coalesced(idempotent.inflight))
        future: asyncio.Future[ReplayResponse | None] = (
            asyncio.get_running_loop().create_future()
        )
        idempotent.inflight = future
        request.idempotent_attempt = _IdempotentAttempt(
            session=session,
            keys=keys,
            request=idempotent,
            future=future,
        )

        def serve(response: Response, events: bytes | None) -> _ASGIResponse:
            if streaming:
                # The committed turn as SSE: the provider's own events when relayed
                # unchanged, else framed from the response (training generates it whole,
                # and a hook may have rewritten a relayed one).
                served = _ASGIResponse(
                    events
                    if events is not None
                    else b"".join(dialect.stream_events(response.raw or {})),
                    content_type="text/event-stream",
                )
            else:
                served = _completion_response(response.raw)
            idempotent.response = _capture_response(served)
            idempotent.completed_at = time.monotonic()
            return served

        async def call_upstream(
            body: dict, turn: graph.PendingTurn | None = None
        ) -> tuple[Response, bytes | None]:
            if relay:
                reply = await client.relay(
                    dialect,
                    body,
                    headers=upstream_headers,
                    session_id=upstream_session_id,
                )
                return await _collect_stream(dialect, reply)
            return (
                await client.get_response(
                    dialect,
                    body,
                    ctx.sampling,
                    headers=upstream_headers,
                    session_id=upstream_session_id,
                    turn=turn,
                ),
                None,
            )

        if session.judge_only:
            body, policy_paths = self.mediate_capabilities(session, dialect, body)

            async def sample_judge() -> _ASGIResponse:
                call_response: Response | None = None
                error: BaseException | None = None
                started = time.time()
                try:
                    call_response, events = await call_upstream(body)
                    if session.released:
                        return _error_response(dialect, "scoring concluded", status=409)
                    return serve(call_response, events)
                except Exception as e:  # noqa: BLE001 - surface as an API error
                    error = e
                    logger.warning(
                        "Judge call failed - %s: %s", type(e).__name__, clip(str(e))
                    )
                    return _error_response(
                        dialect, str(e), status=getattr(e, "status_code", 502)
                    )
                except BaseException as e:
                    error = e
                    raise
                finally:
                    if not session.released:
                        if call_response is not None:
                            session.trace.record_judge_call(
                                name="scoring_judge",
                                request=body,
                                response=call_response,
                            )
                        session.trace.info.setdefault(
                            "scoring_diagnostics", {}
                        ).setdefault("judge", []).append(
                            {
                                "model": body["model"],
                                "endpoint": dialect.resolve_upstream_path(
                                    str(body.get("model") or ""), streaming=streaming
                                ),
                                "duration": time.time() - started,
                                "policy_paths": policy_paths,
                                "error": str(error) if error is not None else None,
                            }
                        )
                        session.trace.notify()

            return await respond(sample_judge())

        try:
            refused = await session.refused()
            if refused is not None:
                await session.flowing.wait()
                return _error_response(
                    dialect, f"rollout stopped: {refused}", status=400
                )
            original_request = model_request
            harness_history = original_request.messages
            model_request, request_rewrites, stopped = await session.rewrite_request(
                model_request, dialect=dialect.name
            )
            session.stage_rewrites(replay_key, request_rewrites)
            # A pinned tool result changes the request without a fresh record.
            if stopped is None and model_request != original_request:
                dialect.rewrite_request(body, original_request, model_request)
                # Match future receipts against the prompt the harness will replay.
                # It retains its own user messages. We reapply pinned tool results.
                harness_history = [
                    after if isinstance(after, ToolMessage) else before
                    for before, after in zip(
                        original_request.messages, model_request.messages, strict=True
                    )
                ]
        except RolloutError as error:
            return await self._abort(session, error)
        except Exception as error:  # noqa: BLE001 - surface task hook failures
            return await self._abort(
                session,
                TaskError(
                    f"model boundary hook failed: {type(error).__name__}: {error}"
                ),
            )
        except BaseException:
            raise
        if stopped is not None:
            # After any snapshot under way: it records the trace from before the stop,
            # and the box it stops has not seen the stop either.
            await session.flowing.wait()
            stop_name, stop_info = stopped
            turn = graph.prepare_turn(
                session.trace, model_request.messages, model_request.tools, dialect.name
            )
            session.commit_rewrites(
                turn, turn.commit_prompt(), request_rewrites, replay_key=replay_key
            )
            session.trace.stop(stop_name, info=stop_info)
            return _error_response(dialect, f"rollout stopped: {stop_name}", status=400)

        pre_mediation_request = model_request
        try:
            body, policy_paths = self.mediate_capabilities(session, dialect, body)
            # Restricted mediation can mutate the body without reporting policy paths.
            if request_rewrites or session.network_policy.network_restricted:
                model_request = dialect.parse_request(body)
            turn = graph.prepare_turn(
                session.trace, model_request.messages, model_request.tools, dialect.name
            )
        except ValueError as error:
            await session.flowing.wait()
            return _error_response(dialect, str(error), status=400)
        except RolloutError as error:
            await session.flowing.wait()
            return self._fail(session, dialect, error)
        # The tail is what the harness added since the last turn (tool results, user
        # turns): live watchers see it now rather than with the model's reply.
        session.trace.preview(turn, turn.tail)
        if session.on_turn_input is not None:
            on_input, session.on_turn_input = session.on_turn_input, None
            on_input()

        async def sample() -> _ASGIResponse:
            session.error = None
            call_response: Response | None = None
            events: bytes | None = None
            served: _ASGIResponse | None = None
            node: int | None = None
            error: Exception | None = None
            started = time.time()
            try:
                try:
                    call_response, events = await call_upstream(body, turn)
                    usage = call_response.usage
                    logger.debug(
                        "Served turn in %s tool_calls=%d%s",
                        format_time(time.time() - started),
                        len(call_response.message.tool_calls or []),
                        f" input_tokens={usage.input_tokens}"
                        f" output_tokens={usage.completion_tokens}"
                        if usage is not None
                        else "",
                    )
                    if session.released:  # concluded while sampling — seal holds
                        return _error_response(dialect, "rollout concluded", status=409)
                    response_rewrites = []
                    stopped = None
                    if session.response_interceptors or session.response_stops:
                        sampled = call_response
                        (
                            call_response,
                            response_rewrites,
                            stopped,
                        ) = await session.rewrite_response(call_response)
                        if response_rewrites:
                            events = None
                            assert call_response.raw is not None
                            dialect.rewrite_response(
                                call_response.raw, call_response.message.content or ""
                            )
                            raw_response = call_response.raw
                            call_response = dialect.parse_response(
                                dialect.validate_response(raw_response)
                            )
                            call_response.raw = raw_response
                            # Re-parsing the wire reply loses training streams. A
                            # finish-only edit still delivers the sampled message.
                            # Never attach the old tokens to replacement text.
                            if (
                                sampled.tokens is not None
                                and call_response.message == sampled.message
                            ):
                                call_response.tokens = sampled.tokens
                    if session.stopped:
                        return _error_response(
                            dialect,
                            f"rollout stopped: {session.trace.stop_condition}",
                            status=400,
                        )
                    # A snapshot records the trace only outside this block: a reply on
                    # the trace is then always one a box can be sent again.
                    with session.committing():
                        node = turn.commit(call_response)
                        idempotent.node = node
                        session.commit_rewrites(
                            turn,
                            session.trace.nodes[node].parent,
                            request_rewrites,
                            response_rewrites,
                            node,
                            pre_request=pre_mediation_request,
                            replay_key=replay_key,
                        )
                        if stopped is None:
                            stopped = await session.gate_tool_calls(
                                node,
                                dialect.name,
                                harness_history,
                                codex_request_kind=codex_request_kind,
                                codex_thread_id=(
                                    request.headers.get("thread-id")
                                    or request.headers.get("thread_id")
                                ),
                            )
                        if stopped is not None:
                            stop_name, stop_info = stopped
                            session.trace.stop(stop_name, info=stop_info)
                            return _error_response(
                                dialect, f"rollout stopped: {stop_name}", status=400
                            )
                        served = serve(call_response, events)
                except RolloutError as e:
                    # Stash the real cause; the rollout re-raises it after the harness returns.
                    # Relay the provider's status so the harness SDK retries 5xx/429 and not 4xx.
                    error = e
                    session.error = e
                    logger.warning(
                        "Model call failed - %s: %s", type(e).__name__, clip(str(e))
                    )
                    return _error_response(
                        dialect, str(e), status=getattr(e, "status_code", 502)
                    )
                except Exception as e:  # noqa: BLE001 - surface as an API error
                    error = e
                    logger.warning(
                        "Model call failed - %s: %s", type(e).__name__, clip(str(e))
                    )
                    return _error_response(dialect, str(e), status=502)
                except BaseException as e:
                    # A cancelled exchange (harness disconnect, shutdown) is still
                    # recorded, coupled to its cancellation.
                    error = e
                    raise
            finally:
                if node is None:
                    turn.abandon()
                # The turn's one per-exchange record: settings, timing, outcome,
                # and the error that ended it (if any).
                self.record_call(
                    session,
                    dialect,
                    body,
                    started,
                    node=node,
                    streaming=streaming,
                    finish_reason=call_response.finish_reason
                    if call_response
                    else None,
                    usage=call_response.usage if call_response else None,
                    error=error,
                    policy_paths=policy_paths,
                    acp=acp,
                )
            assert served is not None
            return served

        async def answer() -> _ASGIResponse:
            reply = await sample()
            # A memory snapshot under way must not see this reply reach the box, be it
            # the turn's reply or an error.
            await session.flowing.wait()
            idempotent.sent = True
            # The checkpoint's replay window counts from the send: a hold can keep a
            # finished reply back for minutes.
            idempotent.completed_at = time.monotonic()
            return reply

        return await respond(answer())

    async def handle_aux(
        self, request: _ASGIRequest, dialect: Dialect, route: str
    ) -> _ASGIResponse:
        """A non-model-turn side request (an `aux_route`, e.g. Anthropic's `count_tokens`):
        relayed as native JSON, never recorded on the trace."""
        session = self.sessions.get(dialect.secret(request.headers))
        if session is None:
            return _error_response(dialect, "unauthorized", status=401)
        session.adopt(asyncio.current_task())
        logger.debug("Received %s request", route)
        try:
            body = await request.json()
            ctx = session.ctx
            model = ctx.model or dialect.request_model(request, body) or ""
            if ctx.model:
                body["model"] = ctx.model
            body = self.mediate_capabilities(session, dialect, body)[0]
            result = await self._client(ctx.client).relay_aux(
                dialect,
                dialect.resolve_upstream_path(model, route=route),
                body,
                headers=request.headers,
            )
        except RolloutError as e:
            # An aux call isn't a model turn, so don't clobber a pending turn error.
            session.error = session.error or e
            logger.warning("Aux call failed - %s: %s", type(e).__name__, clip(str(e)))
            return _error_response(
                dialect, str(e), status=getattr(e, "status_code", 502)
            )
        except Exception as e:  # noqa: BLE001 - surface auxiliary relay failures
            logger.warning("Aux call failed - %s: %s", type(e).__name__, clip(str(e)))
            return _error_response(dialect, str(e), status=502)
        return _json_response(result)

    async def handle_models(self, request: _ASGIRequest) -> _ASGIResponse:
        """`GET /v1/models`: relay the upstream model listing so agent loops can read a
        provider context-window extension (e.g. vLLM's `max_model_len`). The path is shared
        by every dialect; only the auth carrier differs, so the bearer is tried per dialect.
        A pure relay from the session's endpoint config — never recorded on the trace, and a
        failure never fails the rollout."""
        for dialect in DIALECTS:
            session = self.sessions.get(dialect.secret(request.headers))
            if session is not None:
                break
        else:
            return _json_response({"error": "unauthorized"}, status=401)
        session.adopt(asyncio.current_task())
        logger.debug("Received /v1/models request")
        config = session.ctx.client
        headers = httpx.Headers(resolve_headers(config))
        headers.update(dialect.auth_headers(resolve_api_key(config)))
        try:
            if self._models is None:
                # Bound threshold discovery so a hung provider can't stall the rollout.
                self._models = shared_httpx(
                    self._client_stack, timeout=httpx.Timeout(30.0, connect=5.0)
                )
            upstream = await self._models.get(
                join_url(config.base_url, "/v1/models"), headers=headers
            )
        except httpx.HTTPError as e:
            logger.warning(
                "Models call failed - %s: %s", type(e).__name__, clip(str(e))
            )
            return _error_response(dialect, str(e), status=502)
        return _ASGIResponse(
            upstream.content,
            status=upstream.status_code,
            content_type="application/json",
        )

    def _session_for(
        self, request: _ASGIRequest, *, allow_service: bool = False
    ) -> RolloutSession | None:
        """Resolve a private state bearer, or a trusted shared server plus route id."""
        auth = request.headers.get("Authorization", "")
        secret = auth[len("Bearer ") :] if auth.startswith("Bearer ") else ""
        session = self.state_sessions.get(secret)
        if session is None and allow_service and secret in self.state_service_secrets:
            session = self.state_routes.get(
                request.headers.get("X-Verifiers-State-Route", "")
            )
        if session is not None:  # state writes must not land on a sealed trace either
            session.adopt(asyncio.current_task())
        return session

    async def handle_state_get(self, request: _ASGIRequest) -> _ASGIResponse:
        """Hand a rollout's tool server the current shared `trace.state` (it pulls before each
        `@vf.tool` call, so it sees writes from the other servers)."""
        session = self._session_for(request, allow_service=True)
        if session is None:
            return _json_response({"error": "unauthorized"}, status=401)
        logger.debug("Received GET /state request")
        state = session.trace.state
        return _ASGIResponse(
            # TypeAdapter emits UTF-8 bytes directly, avoiding an intermediate JSON str copy.
            session.state_adapter.dump_json(state),
            content_type="application/json; charset=utf-8",
        )

    async def handle_task_get(self, request: _ASGIRequest) -> _ASGIResponse:
        """Hand a launched tool server the rollout's task (class ref + JSON) so it can run
        `setup_task` for this rollout — keyed by its private state bearer."""
        session = self._session_for(request)
        if session is None:
            return _json_response({"error": "unauthorized"}, status=401)
        logger.debug("Received GET /task request")
        task = session.trace.task.data
        return _json_response(
            {
                "cls": f"{type(task).__module__}:{type(task).__qualname__}",
                "task": task.model_dump_json(),
            }
        )

    async def handle_state_put(self, request: _ASGIRequest) -> _ASGIResponse:
        """Replace a rollout's shared `trace.state` with a server's pushed copy (validated into the
        trace's `State` type). Last write wins per call. A task ends the trajectory from state via
        its own `@stop` (run in `RolloutSession.refused` before each model call)."""
        session = self._session_for(request, allow_service=True)
        if session is None:
            return _json_response({"error": "unauthorized"}, status=401)
        logger.debug("Received PUT /state request")
        state_cls = type(session.trace.state)
        raw = await request.read()
        try:
            new_state = session.state_adapter.validate_json(raw)
        except ValidationError as e:
            # Reject malformed, over-nested, or mismatched state before it enters the shared channel.
            logger.warning("Rejected PUT /state - %s", clip(str(e)))
            return _json_response(
                {"error": f"invalid state PUT for {state_cls.__name__}: {e}"},
                status=400,
            )
        await session.flowing.wait()
        if session.released:  # the trace is sealed — a straggler write must not land
            return _json_response({"error": "rollout concluded"}, status=409)
        session.trace.state = new_state
        return _json_response({"ok": True})
