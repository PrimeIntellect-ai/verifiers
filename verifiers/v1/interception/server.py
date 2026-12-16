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
import json
import secrets
import time
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Collection,
    Coroutine,
    Mapping,
)
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import partial
from typing import Any, NoReturn

import httpx
from aiohttp import web
from pydantic import ValidationError
from pydantic_core import PydanticSerializationError, from_json, to_json

from verifiers.v1 import graph
from verifiers.v1.clients import Client, ModelContext, resolve_client
from verifiers.v1.clients.base import join_url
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
from verifiers.v1.mcp.auth import authorized
from verifiers.v1.runtimes.session_client import (
    STREAM_ERROR,
    STREAM_HEADER,
    STREAM_READY,
)
from verifiers.v1.semantic import ACPInfo, extract_acp_info, routing_session_id
from verifiers.v1.session import (
    IdempotentRequest,
    ReplayResponse,
    RolloutSession,
    StopVerdict,
)
from verifiers.v1.trace import Error, InterceptRecord, ModelCall, PolicyEvent, TimeSpan
from verifiers.v1.types import (
    Messages,
    Request,
    Response,
    ToolMessage,
)
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.format import format_time
from verifiers.v1.utils.logging import clip, get_logger, isolated

logger = get_logger(__name__)


# Each session proxies one rollout's own harness requests, so aiohttp's default 1 MiB body
# cap is an artificial bottleneck — a large tool result (e.g. a `cat` of a big file) trips it
# and the harness gets a 413. Allow large bodies; the upstream provider and the model's
# context window are the real limits, this is just a host-OOM backstop.
MAX_REQUEST_BODY = 1024**3  # 1 GiB (aiohttp's default is 1 MiB)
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
"""Marks every response as this server's own, so a harness session daemon can tell an
answer of the server (a 404 for an unknown path) from the error page of a tunnel edge
that could not reach it (`GatewayClient`)."""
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
    secret: str
    client: httpx.AsyncClient
    handlers: set[asyncio.Task] = field(default_factory=set)


async def _while_connected(
    request: web.Request, forward: Coroutine[Any, Any, web.StreamResponse]
) -> web.StreamResponse:
    """Cancel an idle stream as soon as the caller disconnects."""
    pending = asyncio.create_task(forward)
    try:
        while not pending.done():
            await asyncio.wait({pending}, timeout=0.25)
            if request.transport is None or request.transport.is_closing():
                raise asyncio.CancelledError
        return await pending
    finally:
        pending.cancel()
        await run_shielded(asyncio.gather(pending, return_exceptions=True))


def _hop_headers(headers: httpx.Headers) -> set[str]:
    return _HOP_HEADERS | {
        v.strip() for v in headers.get("connection", "").lower().split(",")
    }


def _forward_headers(request: web.Request) -> httpx.Headers:
    # aiohttp decodes the body. HTTPX supplies the upstream host and framing.
    headers = httpx.Headers(request.raw_headers)
    for name in _hop_headers(headers) | {
        "host",
        "content-length",
        "content-encoding",
        "expect",
    }:
        headers.pop(name, None)
    return headers


async def _stream_mcp_response(
    request: web.Request, response: httpx.Response, *, drain: bool = False
) -> web.StreamResponse:
    stream = web.StreamResponse(status=response.status_code)
    chunks = response.aiter_raw()
    try:
        blocked = _hop_headers(response.headers)
        for name, value in response.headers.multi_items():
            if name.lower() not in blocked:
                stream.headers.add(name, value)
        await stream.prepare(request)
        async for chunk in chunks:
            await stream.write(chunk)
        await stream.write_eof()
    except ConnectionError:
        if not drain:
            raise
        async for _ in chunks:
            pass
    except httpx.TransportError:
        # Never deliver a truncated MCP stream as a successful response.
        if request.transport is not None:
            request.transport.close()
    finally:
        await run_shielded(response.aclose())
    return stream


def is_retried_request(headers: Mapping[str, str]) -> bool:
    try:
        return int(headers.get(RETRY_COUNT_HEADER, 0)) > 0
    except ValueError:
        return False


def _body_digest(raw: bytes) -> bytes:
    return hashlib.blake2b(raw, digest_size=16).digest()


async def _request_digest(request: web.Request) -> bytes:
    """Digest a request body for the retry-replay guard. Hash a small body inline; offload a
    large one to a thread so it does not stall every multiplexed rollout on the event loop
    (blake2b releases the GIL, so the thread runs the hash off the loop)."""
    # read() caches the wire body. Free that copy before a long model call.
    raw = await request.read()
    request._read_bytes = None
    if len(raw) <= HASH_INLINE_MAX:
        return _body_digest(raw)
    return await asyncio.to_thread(_body_digest, raw)


async def _mark_response(request: web.Request, response: web.StreamResponse) -> None:
    response.headers[SERVER_HEADER] = "1"


def _bearer_token(request: web.Request) -> str:
    """Return the single `Authorization: Bearer <token>` value, or `""`."""
    auth_headers = request.headers.getall("Authorization", [])
    raw_auth = auth_headers[0] if len(auth_headers) == 1 else ""
    return raw_auth.removeprefix("Bearer ") if raw_auth.startswith("Bearer ") else ""


def _mediate_session_capabilities(
    session: RolloutSession, dialect: Dialect, body: dict
) -> tuple[dict, list[str]]:
    policy = (
        session.network_policy_source()
        if session.network_policy_source is not None
        else session.network_policy
    )
    if not policy.network_restricted:
        return body, []
    mediated, capabilities = dialect.mediate_external_capabilities(body, policy)
    paths = list(dict.fromkeys(capabilities))
    if paths:
        logger.warning(
            "Removed provider content or capabilities that the network policy "
            "blocks or cannot enforce paths=%s",
            ",".join(paths),
        )
    return mediated, paths


def _parse_session_request(
    session: RolloutSession, dialect: Dialect, body: dict
) -> Request:
    if isinstance(dialect, ChatDialect) and isinstance(body.get("messages"), list):
        model_request = dialect.parse_request(body, session.last_request)
        session.last_request = (
            [dict(raw) if isinstance(raw, dict) else raw for raw in body["messages"]],
            list(model_request.messages),
        )
        return model_request
    return dialect.parse_request(body)


@dataclass(frozen=True)
class _IdempotentAttempt:
    session: RolloutSession
    keys: tuple[str, ...]
    request: IdempotentRequest
    future: asyncio.Future[ReplayResponse | None]

    def remember(self, reply: web.Response) -> web.Response:
        self.request.response = _capture_response(reply)
        self.request.completed_at = time.monotonic()
        return reply

    async def deliver(self, reply: web.Response) -> web.Response:
        # Holds can last minutes. The replay window starts when the box
        # can receive the reply, including errors, after any checkpoint.
        await self.session.flowing.wait()
        self.request.sent = True
        self.request.completed_at = time.monotonic()
        return reply


@dataclass
class _PreparedTurn:
    exchange: "ModelExchange"
    turn: graph.PendingTurn
    body: dict
    policy_paths: list[str]
    original: Request
    history: Messages

    async def commit(
        self,
        response: Response,
        events: bytes | None,
        *,
        call: ModelCall | None = None,
        on_commit: Callable[[Response, list[InterceptRecord], StopVerdict | None], None]
        | None = None,
    ) -> web.Response:
        """Run response hooks and commit the graph, tool gates and replay as one unit."""
        exchange = self.exchange
        attempt, dialect = exchange.attempt, exchange.dialect
        session = attempt.session
        rewrites, stopped = [], None
        if session.response_interceptors or session.response_stops:
            response, rewrites, stopped = await session.rewrite_response(response)
            if rewrites:
                # Discard the original provider stream after editing the message.
                raw = response.raw
                assert raw is not None
                dialect.rewrite_response(raw, response.message.content or "")
                response = dialect.parse_response(dialect.validate_response(raw))
                response.raw = raw
                events = None
        # A gateway call has already committed on the evaluator.
        if call is None and session.stopped:
            return _error_response(
                dialect, f"rollout stopped: {session.trace.stop_condition}", status=400
            )
        with session.committing():
            node = attempt.request.node = self.turn.commit(response)
            session.commit_rewrites(
                self.turn,
                session.trace.nodes[node].parent,
                rewrites,
                node,
                pre_request=self.original,
                replay_key=attempt.keys[0],
            )
            if call is not None:
                call.node = node
                session.record_call(call)
            if stopped is None:
                stopped = await session.gate_tool_calls(
                    node,
                    self.turn.dialect,
                    self.history,
                    codex_thread_id=exchange.request.headers.get("thread-id")
                    or exchange.request.headers.get("thread_id"),
                )
            if on_commit is not None:
                on_commit(response, rewrites, stopped)
            if stopped is not None:
                session.trace.stop(stopped[0], info=stopped[1])
                return _error_response(
                    dialect, f"rollout stopped: {stopped[0]}", status=400
                )
            return attempt.remember(
                _serve_completion(dialect, response, exchange.streaming, events)
            )


async def _prepare_request(
    exchange: "ModelExchange",
    body: dict,
    original: Request,
    *,
    report_stop: Callable[..., Awaitable[None]] | None = None,
) -> _PreparedTurn | web.Response:
    """Run the same limits and hooks on both providers before calling the model."""
    attempt, dialect = exchange.attempt, exchange.dialect
    session, replay_key = attempt.session, attempt.keys[0]
    try:
        if refused := await session.refused():
            await session.flowing.wait()
            if report_stop:
                await report_stop(condition=refused, info=session.trace.stop_info)
            return _error_response(dialect, f"rollout stopped: {refused}", status=400)
        request, records, stopped = await session.rewrite_request(
            original, dialect=dialect.name
        )
        session.stage_rewrites(replay_key, records)
        history = original.messages
        # Only pinned tool results are reapplied to the harness's own messages.
        if stopped is None and request != original:
            dialect.rewrite_request(body, original, request)
            history = [
                after if isinstance(after, ToolMessage) else before
                for before, after in zip(
                    original.messages, request.messages, strict=True
                )
            ]
    except RolloutError:
        raise
    except Exception as error:
        raise TaskError(
            f"model boundary hook failed: {type(error).__name__}: {error}"
        ) from error

    if stopped is None:
        try:
            body, paths = _mediate_session_capabilities(session, dialect, body)
            # Restricted mediation can mutate the body without reporting paths.
            prompt = (
                dialect.parse_request(body)
                if records or paths or session.network_policy.network_restricted
                else request
            )
            turn = graph.prepare_turn(
                session.trace, prompt.messages, prompt.tools, dialect.name
            )
        except ValueError as error:
            await session.flowing.wait()
            return _error_response(dialect, str(error), status=400)
        return _PreparedTurn(exchange, turn, body, paths, request, history)

    # Never commit a stop partway through a checkpoint.
    await session.flowing.wait()
    condition, info = stopped
    turn = graph.prepare_turn(
        session.trace, request.messages, request.tools, dialect.name
    )
    session.commit_rewrites(turn, turn.commit_prompt(), replay_key=replay_key)
    session.trace.stop(condition, info=info)
    if report_stop:
        await report_stop(
            condition=condition,
            info=info,
            prompt=[m.model_dump(mode="json") for m in request.messages],
            tools=[t.model_dump(mode="json") for t in request.tools or ()],
            dialect=dialect.name,
        )
    return _error_response(dialect, f"rollout stopped: {condition}", status=400)


SessionHandler = Callable[
    [web.Request, RolloutSession, dict], Awaitable[web.StreamResponse]
]


ModelHandler = Callable[
    [web.Request, RolloutSession, Dialect], Awaitable[web.StreamResponse]
]


def register_session_routes(
    app: web.Application,
    sessions: Mapping[str, RolloutSession],
    *,
    turn: ModelHandler,
    metadata: ModelHandler,
    on_result: Callable[[], None] | None = None,
    gateway: "InterceptionServer | None" = None,
) -> None:
    """Authenticate each call against a live session before reading its body."""
    app.on_response_prepare.append(_mark_response)

    async def model(
        request: web.Request, *, dialect: Dialect | None = None, aux: bool = False
    ) -> web.StreamResponse:
        # /v1/models is shared by every dialect. Try each SDK's auth header.
        for wire in (dialect,) if dialect else DIALECTS:
            session = sessions.get(wire.secret(request.headers))
            if session is not None:
                break
        else:
            return _error_response(dialect, "unauthorized", status=401)
        if session.released:
            return _error_response(dialect, "rollout concluded", status=409)
        session.adopt(asyncio.current_task())
        if aux:
            return await metadata(request, session, wire)
        if session.workspace_auth_provider is not None:
            return _error_response(dialect, "unauthorized", status=401)
        return await _serve_attempt(request, turn(request, session, wire))

    for dialect in DIALECTS:
        for route in dialect.routes:
            app.router.add_post(route, partial(model, dialect=dialect))
        for route in dialect.aux_routes:
            app.router.add_post(route, partial(model, dialect=dialect, aux=True))
    app.router.add_get("/v1/models", partial(model, aux=True))

    async def serve(
        request: web.Request, *, handler: SessionHandler | None = None
    ) -> web.StreamResponse:
        token = _bearer_token(request)
        session = sessions.get(token) if token else None
        # A Prime daemon is the sole consumer of its gateway token. Agent
        # tokens only authorize local tool and worker calls.
        if (
            session is None
            or session.judge_only
            or request.path.startswith("/gateway/")
            != (session.workspace_auth_provider is not None)
        ):
            return web.json_response({"error": "unauthorized"}, status=401)
        if session.released:
            return web.json_response({"error": "rollout concluded"}, status=409)
        session.adopt(asyncio.current_task())
        if handler is None:
            return await _stream_execution_response(
                request, session, on_result=on_result
            )
        try:
            body = from_json(await request.read())
        except (ConnectionError, ValueError):
            return web.json_response(
                {"error": "incomplete or invalid request"}, status=400
            )
        if not isinstance(body, dict):
            return web.json_response({"error": "expected an object"}, status=400)
        return await handler(request, session, body)

    posts: dict[str, SessionHandler] = {
        "/tool": partial(_handle_tool_request, on_result=on_result),
        "/execution": partial(_handle_execution_request, on_result=on_result),
    }
    if gateway:
        from verifiers.v1.interception.gateway import gateway_routes

        posts.update(gateway_routes(gateway))
    for path, handler in posts.items():
        app.router.add_post(path, partial(serve, handler=handler))
    app.router.add_get("/execution/stream", serve)


async def _handle_tool_request(
    _request: web.Request,
    session: RolloutSession,
    body: dict,
    *,
    on_result: Callable[[], None] | None = None,
) -> web.Response:
    """Shared `/tool` handler for both host `InterceptionServer` and VM `HarnessSessionServer`."""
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
        return web.json_response({"error": str(error)}, status=400)
    if verdict.get("action") == "allow" and session.workspace_root:
        from verifiers.v1.harnesses.utils.remote_shell import (
            validate_workspace_tool_paths,
        )

        deny_reason = await validate_workspace_tool_paths(
            body.get("arguments"),
            session.workspace_root,
            tool_name=str(body["name"]) if body.get("name") is not None else None,
            allowed_roots=session.allowed_tool_roots,
            check_volume=session.check_volume_paths,
        )
        if deny_reason is not None:
            verdict = {
                "action": "deny",
                "message": {
                    "role": "tool",
                    "tool_call_id": str(body.get("tool_call_id", "")),
                    "name": body.get("name"),
                    "content": f"error: {deny_reason}",
                },
            }
    if on_result is not None and verdict.get("action") == "result":
        on_result()
    await session.flowing.wait()
    return web.json_response(verdict)


async def _handle_execution_request(
    _request: web.Request,
    session: RolloutSession,
    body: dict,
    *,
    on_result: Callable[[], None] | None = None,
) -> web.Response:
    """Shared `/execution` RPC handler for host and harness-side session servers."""
    if session.execution_bridge is None:
        return web.json_response({"error": "execution unavailable"}, status=409)
    await session.flowing.wait()
    try:
        result = await session.execution_bridge.handle(body)
        if on_result is not None and body.get("operation") == "release":
            on_result()
        await session.flowing.wait()
        return web.json_response(result)
    except RolloutError as error:
        session.error = error
        return web.json_response({"error": str(error)}, status=400)


async def _stream_execution_response(
    request: web.Request,
    session: RolloutSession,
    *,
    on_result: Callable[[], None] | None = None,
) -> web.StreamResponse:
    """Stream worker stdout/stderr chunks continuously as length-prefixed binary frames.

    Frame format: `[8-byte big-endian seq][4-byte big-endian len][payload bytes]`,
    terminated by `(seq=0, len=0)` on clean EOF, `(seq=1<<63, len=0)` for ready/ack,
    or `(seq=(1<<64)-1, len=len(msg))` + UTF-8 error message on terminal error.
    """
    if session.released or session.execution_bridge is None:
        return web.json_response({"error": "execution unavailable"}, status=409)
    process_id = request.query.get("process_id", "")
    stream_name = request.query.get("stream", "")
    try:
        after_seq = int(request.query.get("after_seq", "0"))
    except ValueError:
        return web.json_response({"error": "invalid after_seq"}, status=400)
    if not process_id or stream_name not in ("stdout", "stderr"):
        return web.json_response({"error": "invalid stream parameters"}, status=400)

    response = web.StreamResponse(headers={"Content-Type": "application/octet-stream"})
    bridge = session.execution_bridge
    chunks = bridge.iter_stream(process_id, stream_name, after_seq=after_seq)
    worker = bridge.workers.get(process_id)
    owner = object()
    if worker and worker.name == "process" and stream_name == "stderr":
        worker.proxy_owner = owner

    async def release_disconnected() -> None:
        # SIGKILL bypasses the proxy's finally block. A reconnect takes over
        # ownership; a paused checkpoint must not consume the reconnect window.
        while True:
            await session.flowing.wait()
            await asyncio.sleep(2)
            if session.flowing.is_set():
                break
        if (
            worker
            and worker.proxy_owner is owner
            and bridge.workers.get(process_id) is worker
        ):
            try:
                await bridge.handle({"operation": "release", "process_id": process_id})
                if on_result:
                    on_result()
            except RolloutError as error:
                session.error = error

    async def forward() -> web.StreamResponse:
        await session.flowing.wait()
        await response.prepare(request)
        # Flush headers through intermediaries even before the first worker output.
        await response.write(STREAM_HEADER.pack(STREAM_READY, 0))
        async with contextlib.aclosing(chunks):
            async for seq, chunk in chunks:
                await session.flowing.wait()
                header = STREAM_HEADER.pack(seq, len(chunk))
                await response.write(header + chunk)
        await response.write(STREAM_HEADER.pack(0, 0))
        await response.write_eof()
        return response

    try:
        return await _while_connected(request, forward())
    except (ConnectionResetError, asyncio.CancelledError) as exc:
        if worker and worker.proxy_owner is owner and not session.released:
            session.adopt(asyncio.create_task(release_disconnected()))
        if isinstance(exc, asyncio.CancelledError):
            raise
    except RolloutError as error:
        logger.warning(
            "Execution stream failed process_id=%s stream=%s - %s: %s",
            process_id,
            stream_name,
            type(error).__name__,
            clip(str(error)),
        )
        msg = b"execution stream failed"
        with contextlib.suppress(ConnectionResetError, RuntimeError):
            await response.write(STREAM_HEADER.pack(STREAM_ERROR, len(msg)) + msg)
            await response.write_eof()
    return response


def _error_response(
    dialect: Dialect | None, message: str, *, status: int
) -> web.Response:
    """Keep the native error classification consistent with its HTTP status."""
    body = (
        dialect.error_body(message, status_code=status)
        if dialect
        else {"error": message}
    )
    return web.json_response(body, status=status)


def _completion_response(completion: dict | None) -> web.Response:
    """Serialize a model's JSON-native response without an intermediate string."""
    try:
        body = to_json(completion, inf_nan_mode="constants")
    except PydanticSerializationError:
        return web.json_response(completion)
    return web.Response(body=body, content_type="application/json", charset="utf-8")


def _capture_response(response: web.Response) -> ReplayResponse:
    body = response.body
    if body is None:
        data = b""
    elif isinstance(body, bytes):
        data = body
    elif isinstance(body, bytearray):
        data = bytes(body)
    else:
        raise TypeError("coalesced interception responses must have a byte body")
    return ReplayResponse(
        status=response.status,
        body=data,
        content_type=response.headers["Content-Type"],
    )


def _replay_response(response: ReplayResponse) -> web.Response:
    return web.Response(
        body=response.body,
        status=response.status,
        headers={"Content-Type": response.content_type},
    )


_IDEMPOTENT_ATTEMPT = web.RequestKey("idempotent_attempt", _IdempotentAttempt)


async def _claim_turn(
    request: web.Request,
    session: RolloutSession,
    dialect: Dialect | None = None,
    streaming: bool = False,
) -> _IdempotentAttempt | web.StreamResponse:
    """Reserve a logical turn before any await can start a second upstream call.

    A gateway retries with a stable key. A harness SDK may send a fresh key on
    retry, so remember its body too, but never merge independent identical prompts.
    """
    digest = await _request_digest(request)
    _prune_idempotent_requests(session, time.monotonic())
    binding = (request.path, digest)
    records = session.idempotent_requests
    key = request.headers.get(IDEMPOTENCY_KEY_HEADER)
    digest_key = f"retry:{request.path}:{digest.hex()}"
    explicit = f"explicit:{key}" if dialect else f"gw:{key}"
    keys = (explicit,) if key else ()
    if dialect or not key:
        keys += (digest_key,)
    record = records.get(explicit) if key else None
    if record is None and is_retried_request(request.headers):
        record = records.get(digest_key)

    def error(message: str, status: int) -> web.Response:
        return _error_response(dialect, message, status=status)

    if record is not None:
        if record.binding != binding:
            return error("Idempotency-Key was reused with a different request", 400)

        async def replay() -> web.Response:
            reply = record.response
            if reply is None and record.inflight is not None:
                reply = await asyncio.shield(record.inflight)
            if reply is None:
                return error("upstream attempt failed", 503)
            await session.flowing.wait()
            record.sent = True
            record.completed_at = time.monotonic()
            return _replay_response(reply)

        if record.response is None and (streaming or dialect is None):
            return await _buffered_stream(request, dialect, replay())
        return await replay()

    future = asyncio.get_running_loop().create_future()
    record = IdempotentRequest(binding=binding, inflight=future)
    for name in keys:
        records[name] = record
    attempt = _IdempotentAttempt(session, keys, record, future)
    request[_IDEMPOTENT_ATTEMPT] = attempt
    return attempt


async def _begin_harness_request(
    request: web.Request,
    session: RolloutSession,
    dialect: Dialect,
    *,
    evaluator: "InterceptionServer | None" = None,
    report_stop: Callable[..., Awaitable[None]] | None = None,
) -> _PreparedTurn | web.StreamResponse:
    """Parse the agent's wire format and run policy once, wherever the agent connects."""
    try:
        raw = await request.read()
        try:
            body = from_json(raw)
        except ValueError:
            # Some SDKs escape unpaired surrogates in tool output.
            body = json.loads(raw)
    except (ConnectionError, ValueError):
        return _error_response(dialect, "incomplete or invalid request", status=400)
    if not isinstance(body, dict):
        return _error_response(dialect, "expected an object", status=400)

    # Keep one context for the entire turn, even if the next call changes route.
    ctx = session.ctx
    model = ctx.model or dialect.request_model(request, body)
    if not isinstance(model, str) or not model:
        return _error_response(dialect, "model is required", status=400)
    body = dialect.apply_overrides(
        body, model, ctx.sampling, authoritative=not session.judge_only
    )
    client = None
    if evaluator is not None:
        session.route.dialect = dialect
        session.client = client = evaluator._client(ctx.client)
        # Order before parsing so rewrites and replay use the same message positions.
        body = await client.order_request(dialect, body, ctx.sampling)
    streaming = dialect.streaming(body, request.path)
    try:
        acp, headers = extract_acp_info(request.headers)
    except ValueError as error:
        return _error_response(dialect, str(error), status=400)
    # The interception key must never become a provider idempotency key.
    if IDEMPOTENCY_KEY_HEADER in request.headers:
        headers = {
            k: v
            for k, v in headers.items()
            if k.lower() != IDEMPOTENCY_KEY_HEADER.lower()
        }
    attempt = await _claim_turn(request, session, dialect, streaming)
    if isinstance(attempt, web.StreamResponse):
        return attempt
    if session.released:
        return _error_response(dialect, "rollout concluded", status=409)
    exchange = ModelExchange(
        request, attempt, client, ctx, dialect, streaming, headers, acp
    )
    if session.judge_only:
        return await exchange.score(body)
    if session.stopped:
        await session.flowing.wait()
        return _error_response(
            dialect, f"rollout stopped: {session.trace.stop_condition}", status=400
        )
    try:
        parsed = _parse_session_request(session, dialect, body)
    except ValueError as error:
        await session.flowing.wait()
        return _error_response(dialect, str(error), status=400)
    return await _prepare_request(exchange, body, parsed, report_stop=report_stop)


def _finish_idempotent_attempt(
    request: web.Request, response: ReplayResponse | None
) -> None:
    attempt = request.get(_IDEMPOTENT_ATTEMPT)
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
    parents = {node.parent for node in nodes}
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
    events = bytearray()
    parser = dialect.stream_parser()
    saw_terminal = False
    try:
        async for chunk in reply.chunks:
            if not any(line.startswith(b"data:") for line in chunk.splitlines()):
                continue
            events += chunk
            saw_terminal |= dialect.is_terminal_event(chunk)
            if parser.on_done is not None and is_sse_done_event(chunk):
                parser.on_done()
            parser.feed(chunk)
        if not saw_terminal:
            raise ProviderError("upstream stream ended before its terminal event")
        return parser.finish(), bytes(events)
    except RolloutError:
        raise
    except Exception as e:  # a malformed provider stream
        raise ProviderError(str(e)) from e
    finally:
        await reply.close()


@dataclass
class ModelExchange:
    """One model exchange. Only the evaluator holds a provider client."""

    request: web.Request
    attempt: _IdempotentAttempt
    client: Client | None
    ctx: ModelContext
    dialect: Dialect
    streaming: bool
    headers: dict[str, str]
    acp: ACPInfo | None

    async def fetch(
        self, body: dict, turn: graph.PendingTurn | None = None
    ) -> tuple[Response, bytes | None]:
        assert self.client is not None
        session_id = routing_session_id(
            self.attempt.session.trace.id,
            self.acp.agent_session_id if self.acp else None,
        )
        if self.streaming and not isinstance(self.ctx.client, TrainClientConfig):
            reply = await self.client.relay(
                self.dialect, body, headers=self.headers, session_id=session_id
            )
            return await _collect_stream(self.dialect, reply)
        response = await self.client.get_response(
            self.dialect,
            body,
            self.ctx.sampling,
            headers=self.headers,
            session_id=session_id,
            turn=turn,
        )
        return response, None

    async def score(self, body: dict) -> web.StreamResponse:
        session, dialect, streaming = self.attempt.session, self.dialect, self.streaming
        body, policy_paths = _mediate_session_capabilities(session, dialect, body)

        async def sample_judge() -> web.Response:
            call_response: Response | None = None
            error: BaseException | None = None
            started = time.time()
            try:
                call_response, events = await self.fetch(body)
                if session.released:
                    return _error_response(dialect, "scoring concluded", status=409)
                return self.attempt.remember(
                    _serve_completion(dialect, call_response, streaming, events)
                )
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
                    session.trace.info.setdefault("scoring_diagnostics", {}).setdefault(
                        "judge", []
                    ).append(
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

        return (
            await _buffered_stream(self.request, dialect, sample_judge())
            if streaming
            else await sample_judge()
        )

    def record(
        self,
        body: dict,
        paths: list[str],
        started: float,
        response: Response | None,
        error: BaseException | None,
    ) -> ModelCall:
        """Record each real exchange once, including cancellations and provider errors."""
        sampling = None
        try:
            sampling = self.dialect.parse_sampling(body)
        except ValidationError:
            # Malformed provider options must not mask the provider's own error.
            logger.warning("Could not record call settings", exc_info=True)
        call = ModelCall(
            node=self.attempt.request.node,
            model=body.get("model"),
            sampling=sampling,
            endpoint=self.dialect.resolve_upstream_path(
                str(body.get("model") or ""), streaming=self.streaming
            ),
            finish_reason=response.finish_reason if response else None,
            usage=response.usage if response else None,
            time=TimeSpan(start=started, end=time.time()),
            error=None if error is None else Error.from_exception(error),
            policy=PolicyEvent(code=PROVIDER_CAPABILITY_POLICY_CODE, paths=paths)
            if paths
            else None,
            acp=self.acp,
        )
        self.attempt.session.record_call(call)
        return call

    async def sample(
        self,
        body: dict,
        turn: graph.PendingTurn,
        paths: list[str],
        *,
        hooks: _PreparedTurn | None = None,
        needs_raw: bool = False,
    ) -> web.StreamResponse:
        # On Prime the daemon has already applied request hooks and will run
        # response hooks. The evaluator returns the original provider reply.
        dialect = self.dialect if hooks else None
        session = self.attempt.session
        session.trace.preview(turn, turn.tail)
        if session.on_turn_input is not None:
            on_input, session.on_turn_input = session.on_turn_input, None
            on_input()

        async def execute() -> web.Response:
            session.error = None
            response = None
            error = None
            started = time.time()
            try:
                response, events = await self.fetch(body, turn)
                if session.released:
                    return _error_response(dialect, "rollout concluded", status=409)
                if hooks is not None:
                    return await hooks.commit(response, events)
                with session.committing():
                    self.attempt.request.node = turn.commit(response)
            except Exception as exc:  # noqa: BLE001 - relay model failures to the SDK
                error = exc
                status = 502
                if isinstance(exc, RolloutError):
                    session.error = exc
                    status = getattr(exc, "status_code", 502)
                logger.warning(
                    "Model call failed - %s: %s", type(exc).__name__, clip(str(exc))
                )
                return _error_response(dialect, str(exc), status=status)
            except BaseException as exc:
                error = exc
                raise
            finally:
                if self.attempt.request.node is None:
                    turn.abandon()
                call = self.record(body, paths, started, response, error)

            from verifiers.v1.interception.gateway import gateway_reply

            return self.attempt.remember(
                gateway_reply(response, events, call, needs_raw)
            )

        async def answer() -> web.Response:
            return await self.attempt.deliver(await execute())

        if self.streaming or dialect is None:
            return await _buffered_stream(self.request, dialect, answer())
        return await answer()


def _serve_completion(
    dialect: Dialect,
    response: Response,
    streaming: bool,
    events: bytes | None,
) -> web.Response:
    """Preserve the provider stream, or frame a generated or rewritten reply once."""
    if not streaming:
        return _completion_response(response.raw)
    return web.Response(
        body=events
        if events is not None
        else b"".join(dialect.stream_events(response.raw or {})),
        content_type="text/event-stream",
    )


async def _serve_attempt(
    request: web.Request,
    pending: Awaitable[web.StreamResponse],
) -> web.StreamResponse:
    """Resolve all coalesced retries on completion, cancellation or failure."""
    replay = None
    try:
        response = await pending
        if isinstance(response, web.Response):
            replay = _capture_response(response)
        return response
    finally:
        _finish_idempotent_attempt(request, replay)


async def _buffered_stream(
    request: web.Request,
    dialect: Dialect | None,
    pending: Awaitable[web.Response],
) -> web.StreamResponse:
    """Serve SSE to a harness or NDJSON to a gateway client, keeping the connection alive
    while it is produced. A result within the grace period is served as is; after it the
    stream is committed and sent the dialect's keepalives, so neither a proxy's timeout
    nor a client's own idle timeout cuts a long turn. Once committed, a failure is framed
    as the dialect's SSE error. A reader that goes away leaves the turn running for its
    retries to coalesce onto."""
    task = asyncio.ensure_future(pending)
    started = time.monotonic()
    try:
        done, _ = await asyncio.wait({task}, timeout=KEEPALIVE_GRACE_SECONDS)
        if done:
            return task.result()
        stream = web.StreamResponse(
            headers={
                "Content-Type": "text/event-stream"
                if dialect
                else "application/x-ndjson",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            }
        )
        connected = True
        try:
            await stream.prepare(request)
            first = True
            while not task.done():
                await stream.write(
                    dialect.stream_keepalive(first)
                    if dialect
                    else b'{"type":"keepalive"}\n'
                )
                first = False
                await asyncio.wait({task}, timeout=KEEPALIVE_INTERVAL_SECONDS)
        except ConnectionResetError:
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
        if connected:
            try:
                body = replay.body
                if dialect is None:
                    # The gateway reply is already JSON. Wrap it without parsing it again.
                    body = b'{"type":"result","status":%d,"body":%s}\n' % (
                        replay.status,
                        body,
                    )
                elif replay.status >= 400:
                    body = dialect.stream_error(
                        from_json(body), status_code=replay.status
                    )
                await stream.write(body)
                await stream.write_eof()
            except ConnectionResetError:
                logger.warning(
                    "Lost the stream reader before the turn was served after %s",
                    format_time(time.monotonic() - started),
                )
        return stream
    finally:
        if not task.done():
            logger.info(
                "Cancelled the streamed turn after %s",
                format_time(time.monotonic() - started),
            )
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


@web.middleware
async def _isolate_log_scope(request: web.Request, handler) -> web.StreamResponse:
    """A keep-alive connection serves its requests in one task: each request starts
    unscoped, and its handler enters its rollout's scope when it adopts the session."""
    with isolated():
        return await handler(request)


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
        self.runner: web.AppRunner | None = None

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
        await super().stop()

    def _client(self, config: BaseClientConfig) -> Client:
        """The server-owned client for `config` — one per distinct endpoint config, shared
        by every session registered under it, so the rollouts this server multiplexes reuse
        one bounded keepalive pool instead of each opening (and tearing down) their own
        connections. Closed with the server."""
        key = config.model_dump_json()
        client = self.clients.get(key)
        if client is None:
            client = self.clients[key] = resolve_client(config)
            self.stack.push_async_callback(client.close)
        return client

    def register(self, session: RolloutSession) -> Slot:
        """Register separate capabilities for model inference and private task state, and
        assign the session its server-owned model client."""
        if not self.healthy:
            raise TunnelError("interception tunnel lost")
        session.client = self._client(session.ctx.client)
        slot = Slot(self, secrets.token_urlsafe(16), secrets.token_urlsafe(16))
        self.sessions[slot.model_secret] = session
        if not session.judge_only:
            self.state_sessions[slot.state_secret] = session
            self.state_routes[session.trace.id] = session
        return slot

    def unregister(self, slot: Slot) -> None:
        session = self.sessions.pop(slot.model_secret, None)
        self.state_sessions.pop(slot.state_secret, None)
        if session is not None:
            if not session.judge_only:
                self.state_routes.pop(session.trace.id, None)
                for capability, route in list(self.mcp_routes.items()):
                    if route.session is session:
                        del self.mcp_routes[capability]
            # The rollout concluded; its trace is sealed. Cancel straggler handlers
            # (aiohttp keeps them alive past client death) so a slow upstream call
            # can't commit a late turn onto the concluded trace.
            session.release()

    @asynccontextmanager
    async def acquire(self, session: RolloutSession) -> AsyncIterator[Slot]:
        slot = self.register(session)
        try:
            yield slot
        finally:
            self.unregister(slot)

    @asynccontextmanager
    async def proxy_mcp(
        self, model_secret: str, url: str, secret: str
    ) -> AsyncIterator[str]:
        """Expose one fixed host backend with a scoped path and bearer credential.

        All harnesses accept URLs, including ACP consumers. The path and credential
        grant only this MCP endpoint, never the private task/state or model channels.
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
            route = _MCPRoute(session, url, secret, client)
            self.mcp_routes[capability] = route
            try:
                yield f"{self.base_url.rstrip('/')}/mcp/{capability}"
            finally:
                self.mcp_routes.pop(capability, None)
                handlers = list(route.handlers)
                for handler in handlers:
                    handler.cancel()
                await run_shielded(asyncio.gather(*handlers, return_exceptions=True))

    async def handle_mcp(self, request: web.Request) -> web.StreamResponse:
        route = self.mcp_routes.get(request.match_info["capability"])
        if (
            route is None
            or route.session.released
            or not authorized(request.raw_headers, route.secret)
        ):
            return web.json_response({"error": "unauthorized"}, status=401)
        handler = asyncio.current_task()
        assert handler is not None
        route.session.adopt(handler)
        route.handlers.add(handler)
        try:
            return await _while_connected(request, self._forward_mcp(request, route))
        finally:
            route.handlers.discard(handler)

    async def _forward_mcp(
        self, request: web.Request, route: _MCPRoute
    ) -> web.StreamResponse:
        headers = _forward_headers(request)
        headers["Authorization"] = f"Bearer {route.secret}"
        upstream = httpx.Request(
            request.method,
            # A shared server's signed state route belongs to this registration.
            # Never let a client replace the query with another rollout's route.
            route.url,
            headers=headers,
            content=request.content.iter_any() if request.can_read_body else b"",
        )
        try:
            response = await route.client.send(upstream, stream=True)
        except httpx.TransportError as error:
            return web.json_response(
                {"error": "MCP backend unavailable"},
                status=504 if isinstance(error, httpx.TimeoutException) else 502,
            )
        return await _stream_mcp_response(request, response)

    async def handle_health(self, request: web.Request) -> web.Response:
        response = web.Response(text="ok")
        response.force_close()  # see HEALTH_PATH
        return response

    async def start(self) -> None:
        app = web.Application(
            client_max_size=MAX_REQUEST_BODY, middlewares=[_isolate_log_scope]
        )
        app.router.add_get(HEALTH_PATH, self.handle_health)
        register_session_routes(
            app,
            self.sessions,
            turn=self.handle_request,
            metadata=self.handle_aux,
            gateway=self,
        )
        # Tool servers use a state-only capability; the model bearer cannot reach these.
        app.router.add_get("/state", self.handle_state_get)
        app.router.add_put("/state", self.handle_state_put)
        # A launched tool server fetches its rollout's task here to run `setup_task` — the task
        # is never passed via env, only over this channel, keyed by the state bearer.
        app.router.add_get("/task", self.handle_task_get)
        app.router.add_route("*", "/mcp/{capability}", self.handle_mcp)
        # MCP paths are scoped capabilities, so do not write them to access logs.
        self.runner = web.AppRunner(app, access_log=None)
        await self.runner.setup()
        self.stack.push_async_callback(self.runner.cleanup)
        # Without a tunnel, local URL translation reaches an ephemeral loopback port.
        # Otherwise the tunnel determines the bind address and publishes it.
        if self.tunnel is None:
            self.host, bind_port = "127.0.0.1", 0
        else:
            self.host, bind_port = self.tunnel.bind_host, self.tunnel.bind_port
        site = web.TCPSite(self.runner, self.host, bind_port)
        await site.start()
        self.port = self.runner.addresses[0][1]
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
            self.base_url = f"http://{self.host}:{self.port}"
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

    async def handle_request(
        self, request: web.Request, session: RolloutSession, dialect: Dialect
    ) -> web.StreamResponse:
        try:
            prepared = await _begin_harness_request(
                request, session, dialect, evaluator=self
            )
        except RolloutError as error:
            return await self._abort(session, error)
        if isinstance(prepared, web.StreamResponse):
            return prepared
        return await prepared.exchange.sample(
            prepared.body, prepared.turn, prepared.policy_paths, hooks=prepared
        )

    async def handle_aux(
        self, request: web.Request, session: RolloutSession, dialect: Dialect
    ) -> web.Response:
        """Model metadata and token counts never produce a trace turn."""
        if request.method != "POST":
            return await self.handle_models(session, dialect)
        try:
            body = await request.json()
            ctx = session.ctx
            model = ctx.model or dialect.request_model(request, body) or ""
            if ctx.model:
                body["model"] = ctx.model
            body = _mediate_session_capabilities(session, dialect, body)[0]
            result = await self._client(ctx.client).relay_aux(
                dialect,
                dialect.resolve_upstream_path(model, route=request.path),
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
        return web.json_response(result)

    async def handle_models(
        self, session: RolloutSession, dialect: Dialect
    ) -> web.Response:
        config = session.ctx.client
        headers = httpx.Headers(resolve_headers(config))
        headers.update(dialect.auth_headers(resolve_api_key(config)))
        try:
            # Finite read timeout: a hung provider must not stall threshold discovery
            # for the rollout's whole outer timeout - the loop falls back to no compaction.
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(30.0, connect=5.0)
            ) as client:
                upstream = await client.get(
                    join_url(config.base_url, "/v1/models"), headers=headers
                )
        except httpx.HTTPError as e:
            logger.warning(
                "Models call failed - %s: %s", type(e).__name__, clip(str(e))
            )
            return _error_response(dialect, str(e), status=502)
        return web.Response(
            body=upstream.content,
            status=upstream.status_code,
            content_type="application/json",
        )

    def _session_for(
        self, request: web.Request, *, allow_service: bool = False
    ) -> RolloutSession | None:
        """Resolve a private state bearer, or a trusted shared server plus route id."""
        secret = _bearer_token(request)
        session = self.state_sessions.get(secret)
        if session is None and allow_service and secret in self.state_service_secrets:
            session = self.state_routes.get(
                request.headers.get("X-Verifiers-State-Route", "")
            )
        if session is not None:  # state writes must not land on a sealed trace either
            session.adopt(asyncio.current_task())
        return session

    async def handle_state_get(self, request: web.Request) -> web.Response:
        """Hand a rollout's tool server the current shared `trace.state` (it pulls before each
        `@vf.tool` call, so it sees writes from the other servers)."""
        session = self._session_for(request, allow_service=True)
        if session is None:
            return web.json_response({"error": "unauthorized"}, status=401)
        logger.debug("Received GET /state request")
        return web.Response(
            # TypeAdapter emits UTF-8 bytes directly, avoiding a JSON str copy in aiohttp.
            body=session.state_adapter.dump_json(session.trace.state),
            content_type="application/json",
            charset="utf-8",
        )

    async def handle_task_get(self, request: web.Request) -> web.Response:
        """Hand a launched tool server the rollout's task (class ref + JSON) so it can run
        `setup_task` for this rollout — keyed by its private state bearer."""
        session = self._session_for(request)
        if session is None:
            return web.json_response({"error": "unauthorized"}, status=401)
        logger.debug("Received GET /task request")
        task = session.trace.task.data
        return web.json_response(
            {
                "cls": f"{type(task).__module__}:{type(task).__qualname__}",
                "task": task.model_dump_json(),
            }
        )

    async def handle_state_put(self, request: web.Request) -> web.Response:
        """Replace a rollout's shared `trace.state` with a server's pushed copy (validated into the
        trace's `State` type). Last write wins per call. A task ends the trajectory from state via
        its own `@stop` (run in `RolloutSession.refused` before each model call)."""
        session = self._session_for(request, allow_service=True)
        if session is None:
            return web.json_response({"error": "unauthorized"}, status=401)
        logger.debug("Received PUT /state request")
        state_cls = type(session.trace.state)
        raw = await request.read()
        try:
            new_state = session.state_adapter.validate_json(raw)
        except ValidationError as e:
            logger.warning("Rejected PUT /state - %s", clip(str(e)))
            return web.json_response(
                {"error": f"invalid state PUT for {state_cls.__name__}: {e}"},
                status=400,
            )
        await session.flowing.wait()
        if session.released:  # the trace is sealed — a straggler write must not land
            return web.json_response({"error": "rollout concluded"}, status=409)
        session.trace.state = new_state
        return web.json_response({"ok": True})
