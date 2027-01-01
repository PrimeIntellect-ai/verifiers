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
from typing import Any

import httpx
from aiohttp import web
from pydantic import ValidationError
from pydantic_core import PydanticSerializationError, from_json, to_json

from verifiers.v1 import graph, harnesses
from verifiers.v1.clients import Client, ModelContext, resolve_client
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
from verifiers.v1.dialects.responses import CODEX_SEARCH_ROUTE, ResponsesDialect
from verifiers.v1.errors import (
    HarnessError,
    ProviderError,
    RolloutError,
    TaskError,
    TunnelError,
)
from verifiers.v1.harnesses.codex import CodexHarnessConfig
from verifiers.v1.interception.base import Interception, Slot
from verifiers.v1.interception.launcher import _symbol_ref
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
from verifiers.v1.types import Messages, Request, Response, ToolMessage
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


def _error(
    message: str | Exception, status: int = 400, dialect: Dialect | None = None
) -> web.Response:
    """Keep the native error classification consistent with its HTTP status."""
    body = (
        dialect.error_body(str(message), status_code=status)
        if dialect
        else {"error": str(message)}
    )
    return web.json_response(body, status=status)


def _failure(
    label: str, error: Exception, dialect: Dialect | None = None, status: int = 502
) -> web.Response:
    logger.warning("%s failed - %s: %s", label, type(error).__name__, clip(str(error)))
    return _error(error, status, dialect)


def _http_client(
    connect: float, keepalive: int, limit: int | None = None
) -> httpx.AsyncClient:
    """Long-lived streams take the consumer's timeout, never environment proxies."""
    return httpx.AsyncClient(
        timeout=httpx.Timeout(None, connect=connect),
        limits=httpx.Limits(max_connections=limit, max_keepalive_connections=keepalive),
        trust_env=False,
    )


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


def _forward_headers(request: web.Request, *exclude: str) -> httpx.Headers:
    # aiohttp decodes the body. HTTPX supplies the upstream host and framing.
    headers = httpx.Headers(request.raw_headers)
    framing = {"host", "content-length", "content-encoding", "expect"}
    for name in _hop_headers(headers) | framing | set(exclude):
        headers.pop(name, None)
    return headers


class _MCPConnectError(ConnectionError):
    """A tool VM connection failed before sending the request."""


async def _forward_mcp(
    request: web.Request,
    client: httpx.AsyncClient,
    url: str,
    *,
    secret: str | None = None,
    tool_vm: str | None = None,
    body: bytes | None = None,
    drain: bool = False,
) -> web.StreamResponse:
    # Forward only this request's headers, never cookies from another VM.
    headers = _forward_headers(request)
    if secret is not None:
        headers["Authorization"] = f"Bearer {secret}"
    content = body or b""
    if body is None and request.can_read_body:
        content = request.content.iter_any()
    upstream = httpx.Request(request.method, url, headers=headers, content=content)
    try:
        response = await client.send(upstream, stream=True)
    except httpx.TransportError as error:
        # Only a failed connection can safely be retried (no request sent).
        message = "MCP backend unavailable"
        if tool_vm is not None:
            if isinstance(error, (httpx.ConnectError, httpx.ConnectTimeout)):
                raise _MCPConnectError(str(error)) from error
            message = f"tool VM {tool_vm!r} error: {error}"
        status = 504 if isinstance(error, httpx.TimeoutException) else 502
        return _error(message, status)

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
        # The caller left, but the tool may still be changing workspace state.
        async for _ in chunks:
            pass
    except httpx.TransportError:
        # Never deliver a truncated MCP stream as a successful response.
        if request.transport is not None:
            request.transport.close()
    finally:
        await run_shielded(response.aclose())
    return stream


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


async def _request_digest(request: web.Request) -> bytes:
    """Digest a request body for the retry-replay guard. Hash a small body inline; offload a
    large one to a thread so it does not stall every multiplexed rollout on the event loop
    (blake2b releases the GIL, so the thread runs the hash off the loop)."""
    # read() caches the wire body. Free that copy before a long model call.
    raw = await request.read()
    request._read_bytes = None

    def digest() -> bytes:
        return hashlib.blake2b(raw, digest_size=16).digest()

    return digest() if len(raw) <= HASH_INLINE_MAX else await asyncio.to_thread(digest)


async def _mark_response(request: web.Request, response: web.StreamResponse) -> None:
    response.headers[SERVER_HEADER] = "1"


async def _setup_runner(
    app: web.Application, stack: contextlib.AsyncExitStack
) -> web.AppRunner:
    # URLs can carry capabilities; don't expose them in access logs.
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    stack.push_async_callback(runner.cleanup)
    return runner


def _bearer_token(request: web.Request) -> str:
    """Return the single `Authorization: Bearer <token>` value, or `""`."""
    auth_headers = request.headers.getall("Authorization", [])
    if len(auth_headers) != 1 or not auth_headers[0].startswith("Bearer "):
        return ""
    return auth_headers[0].removeprefix("Bearer ")


def _mediate_session_capabilities(
    session: RolloutSession, dialect: Dialect, body: dict
) -> tuple[dict, list[str]]:
    policy = session.current_network_policy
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


@dataclass(frozen=True)
class _IdempotentAttempt:
    session: RolloutSession
    keys: tuple[str, ...]
    request: IdempotentRequest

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
        sampled = response
        response, rewrites, stopped = await session.rewrite_response(response)
        if rewrites:
            # Discard the original provider stream after editing the message.
            raw = response.raw
            assert raw is not None
            dialect.rewrite_response(raw, response.message.content or "")
            response = dialect.parse_response(dialect.validate_response(raw))
            response.raw = raw
            # Re-parsing loses training streams. Restore them for finish-only
            # edits, never for text that the model didn't sample.
            if sampled.tokens is not None and response.message == sampled.message:
                response.tokens = sampled.tokens
            events = None
        # A gateway call has already committed on the evaluator.
        if call is None and session.stopped:
            return _error(
                f"rollout stopped: {session.trace.stop_condition}", 400, dialect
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
                headers = exchange.request.headers
                thread_id = headers.get("thread-id") or headers.get("thread_id")
                stopped = await session.gate_tool_calls(
                    node,
                    self.turn.dialect,
                    self.history,
                    codex_thread_id=thread_id,
                    codex_request_kind=exchange.codex_request_kind,
                )
            if on_commit is not None:
                on_commit(response, rewrites, stopped)
            if stopped is not None:
                session.trace.stop(stopped[0], info=stopped[1])
                return _error(f"rollout stopped: {stopped[0]}", dialect=dialect)
            return exchange.complete(response, events)


async def _prepare_request(
    exchange: "ModelExchange",
    body: dict,
    report_stop: Callable[..., Awaitable[None]] | None,
) -> _PreparedTurn | web.Response:
    """Run the same limits and hooks on both providers before calling the model."""
    attempt, dialect = exchange.attempt, exchange.dialect
    session, replay_key = attempt.session, attempt.keys[0]
    if session.stopped:
        await session.flowing.wait()
        return _error(f"rollout stopped: {session.trace.stop_condition}", 400, dialect)
    try:
        if (
            isinstance(dialect, ResponsesDialect)
            and exchange.ctx.sampling.reasoning_effort == "persistent"
        ):
            dialect.restore_timing(body, session.trace.assistant_messages)
        messages = body.get("messages")
        if isinstance(dialect, ChatDialect) and isinstance(messages, list):
            original = dialect.parse_request(body, session.last_request)
            session.last_request = (
                [dict(raw) if isinstance(raw, dict) else raw for raw in messages],
                list(original.messages),
            )
        else:
            original = dialect.parse_request(body)
    except ValueError as error:
        await session.flowing.wait()
        return _error(error, dialect=dialect)

    try:
        if refused := await session.refused():
            await session.flowing.wait()
            if report_stop:
                await report_stop(condition=refused, info=session.trace.stop_info)
            return _error(f"rollout stopped: {refused}", dialect=dialect)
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
                for before, after in zip(history, request.messages, strict=True)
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
            prompt = request
            if records or paths or session.network_policy.network_restricted:
                prompt = dialect.parse_request(body)
            turn = graph.prepare_turn(
                session.trace, prompt.messages, prompt.tools, dialect.name
            )
        except ValueError as error:
            await session.flowing.wait()
            return _error(error, dialect=dialect)
        return _PreparedTurn(exchange, turn, body, paths, request, history)

    # Never commit a stop partway through a checkpoint.
    await session.flowing.wait()
    condition, info = stopped
    turn = graph.prepare_turn(
        session.trace, request.messages, request.tools, dialect.name
    )
    node = turn.commit_prompt()
    session.commit_rewrites(turn, node, replay_key=replay_key)
    session.trace.stop(condition, info=info)
    if report_stop:
        await report_stop(
            condition=condition,
            info=info,
            path=graph.path_node_ids(session.trace, node) if node is not None else [],
            prompt=[m.model_dump(mode="json") for m in request.messages],
            tools=[t.model_dump(mode="json") for t in request.tools or ()],
            dialect=dialect.name,
        )
    return _error(f"rollout stopped: {condition}", dialect=dialect)


async def _read_object(
    request: web.Request, dialect: Dialect | None = None
) -> dict | web.Response:
    try:
        raw = await request.read()
        try:
            body = from_json(raw)
        except ValueError:
            # Some model SDKs escape unpaired surrogates in tool output.
            if dialect is None:
                raise
            body = json.loads(raw)
    except (ConnectionError, ValueError):
        return _error("incomplete or invalid request", dialect=dialect)
    if not isinstance(body, dict):
        return _error("expected an object", dialect=dialect)
    return body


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
    app.middlewares.append(_resolve_attempt)

    async def model(
        request: web.Request, *, dialect: Dialect | None = None, aux: bool = False
    ) -> web.StreamResponse:
        # /v1/models is shared by every dialect. Try each SDK's auth header.
        for wire in (dialect,) if dialect else DIALECTS:
            session = sessions.get(wire.secret(request.headers))
            if session is not None:
                break
        else:
            return _error("unauthorized", 401, dialect)
        if session.released:
            return _error("rollout concluded", 409, dialect)
        session.adopt(asyncio.current_task())
        if aux:
            return await metadata(request, session, wire)
        if session.workspace_auth_provider is not None:
            return _error("unauthorized", 401, dialect)
        return await turn(request, session, wire)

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
            return _error("unauthorized", 401)
        if session.released:
            return _error("rollout concluded", 409)
        session.adopt(asyncio.current_task())
        if handler is None:
            return await _stream_execution_response(request, session, on_result)
        body = await _read_object(request)
        if isinstance(body, web.Response):
            return body
        return await handler(request, session, body)

    async def worker(
        request: web.Request, session: RolloutSession, body: dict
    ) -> web.Response:
        """Tools and worker RPCs on either host or VM wait for the same checkpoint gate."""
        tool = request.path == "/tool"
        if not tool and session.execution_bridge is None:
            return _error("execution unavailable", 409)
        await session.flowing.wait()
        try:
            if tool:
                # A verdict's hooks can write to the trace. A snapshot waits until they finish.
                with session.committing():
                    result = await session.decide_tool(
                        str(body.get("tool_call_id", "")),
                        body.get("name"),
                        body.get("arguments"),
                        codex_thread_id=body.get("codex_thread_id"),
                    )
            else:
                assert session.execution_bridge is not None
                result = await session.execution_bridge.handle(body)
                if on_result is not None and body.get("operation") == "release":
                    on_result()
        except RolloutError as error:
            session.error = error
            if tool:
                await session.flowing.wait()
            return _error(error)
        if tool and result.get("action") == "allow" and session.workspace_root:
            result = await _check_tool_paths(session, body, result)
        await session.flowing.wait()
        return web.json_response(result)

    posts: dict[str, SessionHandler] = {"/tool": worker, "/execution": worker}
    if gateway:
        from verifiers.v1.interception.gateway import gateway_routes

        posts.update(gateway_routes(gateway))
    for path, handler in posts.items():
        app.router.add_post(path, partial(serve, handler=handler))
    app.router.add_get("/execution/stream", serve)


async def _check_tool_paths(session: RolloutSession, body: dict, verdict: dict) -> dict:
    from verifiers.v1.harnesses.utils.tool_paths import validate_workspace_tool_paths

    assert session.workspace_root
    name = body.get("name")
    reason = await validate_workspace_tool_paths(
        body.get("arguments"),
        session.workspace_root,
        tool_name=str(name) if name is not None else None,
        allowed_roots=session.allowed_tool_roots,
        check_volume=session.check_volume_paths,
    )
    if reason is None:
        return verdict
    return {
        "action": "deny",
        "message": {
            "role": "tool",
            "tool_call_id": str(body.get("tool_call_id", "")),
            "name": name,
            "content": f"error: {reason}",
        },
    }


async def _stream_execution_response(
    request: web.Request,
    session: RolloutSession,
    on_result: Callable[[], None] | None,
) -> web.StreamResponse:
    """Stream worker stdout/stderr chunks continuously as length-prefixed binary frames.

    Frame format: `[8-byte big-endian seq][4-byte big-endian len][payload bytes]`,
    terminated by `(seq=0, len=0)` on clean EOF, `(seq=1<<63, len=0)` for ready/ack,
    or `(seq=(1<<64)-1, len=len(msg))` + UTF-8 error message on terminal error.
    """
    bridge = session.execution_bridge
    if bridge is None:
        return _error("execution unavailable", 409)
    process_id = request.query.get("process_id", "")
    stream_name = request.query.get("stream", "")
    try:
        after_seq = int(request.query.get("after_seq", "0"))
    except ValueError:
        return _error("invalid after_seq")
    if not process_id or stream_name not in ("stdout", "stderr"):
        return _error("invalid stream parameters")

    response = web.StreamResponse(headers={"Content-Type": "application/octet-stream"})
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


def _completion_response(completion: dict | None) -> web.Response:
    """Serialize a model's JSON-native response without an intermediate string."""
    try:
        body = to_json(completion, inf_nan_mode="constants")
    except PydanticSerializationError:
        return web.json_response(completion)
    return web.Response(body=body, content_type="application/json", charset="utf-8")


def _capture_response(response: web.Response) -> ReplayResponse:
    body = response.body
    if body is not None and not isinstance(body, (bytes, bytearray)):
        raise TypeError("coalesced interception responses must have a byte body")
    return ReplayResponse(
        response.status, bytes(body or b""), response.headers["Content-Type"]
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

    if record is not None:
        if record.binding != binding:
            return _error(
                "Idempotency-Key was reused with a different request", 400, dialect
            )

        async def replay() -> web.Response:
            reply = record.response
            if reply is None and record.inflight is not None:
                reply = await asyncio.shield(record.inflight)
            if reply is None:
                return _error("upstream attempt failed", 503, dialect)
            response = web.Response(
                body=reply.body,
                status=reply.status,
                headers={"Content-Type": reply.content_type},
            )
            return await _IdempotentAttempt(session, keys, record).deliver(response)

        if record.response is None and (streaming or dialect is None):
            return await _buffered_stream(request, dialect, replay())
        return await replay()

    future = asyncio.get_running_loop().create_future()
    record = IdempotentRequest(binding=binding, inflight=future)
    for name in keys:
        records[name] = record
    attempt = _IdempotentAttempt(session, keys, record)
    request[_IDEMPOTENT_ATTEMPT] = attempt
    return attempt


def _codex_probe_reply(
    dialect: Dialect, body: dict, path: str, item: dict, events: list[tuple[str, dict]]
) -> web.Response:
    model = str(body.get("model") or "codex-probe")
    resp = {
        "id": f"resp_{secrets.token_hex(6)}",
        "object": "response",
        "status": "completed",
        "model": model,
        "output": [item],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    }
    if not dialect.streaming(body, path):
        return web.json_response(resp)
    head = {**resp, "status": "in_progress", "output": []}
    full = [("response.created", {"response": head}), *events]
    full.append(("response.completed", {"response": resp}))
    chunks = [
        f"data: {json.dumps({'type': kind, 'sequence_number': i, **data})}\n\n".encode()
        for i, (kind, data) in enumerate(full)
    ]
    chunks.append(b"data: [DONE]\n\n")
    return web.Response(body=b"".join(chunks), content_type="text/event-stream")


def _codex_probe_text(
    dialect: Dialect, body: dict, path: str, text: str
) -> web.Response:
    item_id = f"msg_{secrets.token_hex(6)}"
    part = {"type": "output_text", "text": text, "annotations": [], "logprobs": []}
    item = {
        "id": item_id,
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [part],
    }
    common = {"output_index": 0, "item_id": item_id, "content_index": 0}
    events = [
        (
            "response.output_item.added",
            {"output_index": 0, "item": {**item, "content": []}},
        ),
        ("response.content_part.added", {**common, "part": {**part, "text": ""}}),
        ("response.output_text.delta", {**common, "delta": text, "logprobs": []}),
        ("response.output_text.done", {**common, "text": text, "logprobs": []}),
        ("response.content_part.done", {**common, "part": part}),
        ("response.output_item.done", {"output_index": 0, "item": item}),
    ]
    return _codex_probe_reply(dialect, body, path, item, events)


def _handle_codex_gate_probe(
    request: web.Request, session: RolloutSession, dialect: Dialect, body: dict
) -> web.Response:
    probe = session.codex_gate_probe
    assert probe is not None
    raw_input = body.get("input")
    items = (
        [{"role": "user", "content": raw_input}]
        if isinstance(raw_input, str)
        else (raw_input if isinstance(raw_input, list) else [])
    )
    user_texts = [
        part.get("text", "") if isinstance(part, dict) else str(part)
        for item in items
        if isinstance(item, dict) and item.get("role") == "user"
        for part in (
            item["content"]
            if isinstance(item.get("content"), list)
            else [item.get("content", "")]
        )
    ]
    if dialect.name != "responses" or not any(probe.prompt in t for t in user_texts):
        reason = "Codex model turn arrived before PreToolUse tool gate verification"
        session.error = HarnessError(reason)
        return _error(reason, 400, dialect)

    outputs = [
        item
        for item in items
        if isinstance(item, dict)
        and item.get("type") in ("function_call_output", "custom_tool_call_output")
        and item.get("call_id") == probe.call_id
    ]
    if not outputs:
        tools = {
            str(t.get("name")): t.get("type", "function")
            for t in (body.get("tools") or ())
            if isinstance(t, dict) and t.get("name")
        }
        cmd = f"printf '%s%s' 'vf_probe_ran_' '{probe.run_nonce}'"
        if "exec_command" in tools:
            name, kind, payload = "exec_command", "function", json.dumps({"cmd": cmd})
        elif "shell_command" in tools:
            name, kind, payload = (
                "shell_command",
                "function",
                json.dumps({"command": cmd}),
            )
        elif "shell" in tools:
            name, kind, payload = (
                "shell",
                "function",
                json.dumps({"command": ["sh", "-c", cmd]}),
            )
        elif "apply_patch" in tools:
            patch = (
                "*** Begin Patch\n*** Update File: __vf_nonexistent_probe__\n"
                "@@\n-x\n+y\n*** End Patch\n"
            )
            kind = "custom" if tools["apply_patch"] == "custom" else "function"
            payload = patch if kind == "custom" else json.dumps({"patch": patch})
            name = "apply_patch"
        else:
            probe.verified = True
            return _codex_probe_text(dialect, body, request.path, "vf_gate_verified")

        probe.gated = False
        item_id = f"fc_{secrets.token_hex(6)}"
        if kind == "custom":
            item = {
                "id": item_id,
                "type": "custom_tool_call",
                "status": "completed",
                "call_id": probe.call_id,
                "name": name,
                "input": payload,
            }
            events = [
                (
                    "response.output_item.added",
                    {
                        "output_index": 0,
                        "item": {**item, "status": "in_progress", "input": ""},
                    },
                ),
                (
                    "response.custom_tool_call_input.delta",
                    {"output_index": 0, "item_id": item_id, "delta": payload},
                ),
                (
                    "response.custom_tool_call_input.done",
                    {"output_index": 0, "item_id": item_id, "input": payload},
                ),
                ("response.output_item.done", {"output_index": 0, "item": item}),
            ]
        else:
            item = {
                "id": item_id,
                "type": "function_call",
                "status": "completed",
                "call_id": probe.call_id,
                "name": name,
                "arguments": payload,
            }
            events = [
                (
                    "response.output_item.added",
                    {
                        "output_index": 0,
                        "item": {**item, "status": "in_progress", "arguments": ""},
                    },
                ),
                (
                    "response.function_call_arguments.delta",
                    {"output_index": 0, "item_id": item_id, "delta": payload},
                ),
                (
                    "response.function_call_arguments.done",
                    {"output_index": 0, "item_id": item_id, "arguments": payload},
                ),
                ("response.output_item.done", {"output_index": 0, "item": item}),
            ]
        return _codex_probe_reply(dialect, body, request.path, item, events)

    raw_out = outputs[-1].get("output")
    output = raw_out if isinstance(raw_out, str) else json.dumps(raw_out)
    problems = []
    if not probe.gated:
        problems.append("local tool gate was not consulted")
    if f"vf_probe_denied_{probe.deny_nonce}" not in output:
        problems.append("PreToolUse denial was not enforced")
    if f"vf_probe_ran_{probe.run_nonce}" in output:
        problems.append("denied probe command executed")
    if problems:
        reason = f"Codex PreToolUse tool gate probe failed: {'; '.join(problems)}"
        session.error = HarnessError(reason)
        return _codex_probe_text(
            dialect, body, request.path, f"vf_gate_failed:{reason}"
        )

    probe.verified = True
    return _codex_probe_text(dialect, body, request.path, "vf_gate_verified")


async def _begin_harness_request(
    request: web.Request,
    session: RolloutSession,
    dialect: Dialect,
    *,
    evaluator: "InterceptionServer | None" = None,
    report_stop: Callable[..., Awaitable[None]] | None = None,
) -> _PreparedTurn | web.StreamResponse:
    """Parse the agent's wire format and run policy once, wherever the agent connects."""
    body = await _read_object(request, dialect)
    if isinstance(body, web.Response):
        return body
    if session.codex_gate_probe is not None and not session.codex_gate_probe.verified:
        return _handle_codex_gate_probe(request, session, dialect, body)
    codex_request_kind = (
        _codex_request_kind(request.headers, body)
        if session.codex_version and dialect.name == "responses"
        else None
    )

    # Keep one context for the entire turn, even if the next call changes route.
    ctx = session.ctx
    model = ctx.model or dialect.request_model(request, body)
    if not isinstance(model, str) or not model:
        return _error("model is required", dialect=dialect)
    if (
        isinstance(dialect, ChatDialect)
        and not session.judge_only
        and not isinstance(ctx.client, TrainClientConfig)
        and session.trace.agent is not None
        and isinstance(
            harness := session.trace.agent.config.harness,
            harnesses.AntigravityHarnessConfig,
        )
    ):
        # Match the utility model before overrides and normal network filtering.
        harness.apply_search_tool(body)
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
        return _error(error, dialect=dialect)
    # The interception key must never become a provider idempotency key.
    for key in list(headers):
        if key.lower() == IDEMPOTENCY_KEY_HEADER.lower():
            del headers[key]
    attempt = await _claim_turn(request, session, dialect, streaming)
    if isinstance(attempt, web.StreamResponse):
        return attempt
    if session.released:
        return _error("rollout concluded", 409, dialect)
    exchange = ModelExchange(
        request,
        attempt,
        client,
        ctx,
        dialect,
        streaming,
        headers,
        acp,
        codex_request_kind,
    )
    if session.judge_only:
        return await exchange.score(body)
    return await _prepare_request(exchange, body, report_stop)


def _finish_idempotent_attempt(
    request: web.Request, response: ReplayResponse | None
) -> None:
    attempt = request.pop(_IDEMPOTENT_ATTEMPT, None)
    if attempt is None:
        return
    record = attempt.request
    future, record.inflight = record.inflight, None
    if future is not None and not future.done():
        future.set_result(response)
    if record.response is not None:
        _prune_idempotent_requests(attempt.session, time.monotonic())
    else:
        entries = attempt.session.idempotent_requests
        for key in attempt.keys:
            if entries.get(key) is record:
                del entries[key]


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
    completed = {
        key: entry.completed_at or 0.0
        for key, entry in requests.items()
        if entry.response is not None
        and entry.inflight is None
        and (entry.node is None or entry.node >= len(nodes) or entry.node in parents)
    }
    excess = len(completed) - IDEMPOTENCY_CACHE_MAX_COMPLETED
    for index, key in enumerate(sorted(completed, key=completed.__getitem__)):
        if index < excess or now - completed[key] >= IDEMPOTENCY_CACHE_TTL_SECONDS:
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
    codex_request_kind: str | None = None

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
        body, paths = _mediate_session_capabilities(
            self.attempt.session, self.dialect, body
        )
        return await self.sample(body, None, paths)

    def complete(self, response: Response, events: bytes | None) -> web.Response:
        """Preserve the provider stream, or frame a generated or rewritten reply once."""
        if not self.streaming:
            return self.attempt.remember(_completion_response(response.raw))
        if events is None:
            events = b"".join(self.dialect.stream_events(response.raw or {}))
        reply = web.Response(body=events, content_type="text/event-stream")
        return self.attempt.remember(reply)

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
            endpoint=self._endpoint(body),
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

    def _endpoint(self, body: dict) -> str:
        model = str(body.get("model") or "")
        return self.dialect.resolve_upstream_path(model, streaming=self.streaming)

    def _record_score(
        self,
        body: dict,
        paths: list[str],
        started: float,
        response: Response | None,
        error: BaseException | None,
    ) -> None:
        # Scoring shares the transport and replay, not the solver graph or limits.
        if self.attempt.session.released:
            return
        trace = self.attempt.session.trace
        if response is not None:
            trace.record_judge_call(
                name="scoring_judge", request=body, response=response
            )
        diagnostics = trace.info.setdefault("scoring_diagnostics", {})
        diagnostics.setdefault("judge", []).append(
            {
                "model": body["model"],
                "endpoint": self._endpoint(body),
                "duration": time.time() - started,
                "policy_paths": paths,
                "error": str(error) if error is not None else None,
            }
        )
        trace.notify()

    async def sample(
        self,
        body: dict,
        turn: graph.PendingTurn | None,
        paths: list[str],
        *,
        hooks: _PreparedTurn | None = None,
        needs_raw: bool = False,
    ) -> web.StreamResponse:
        # On Prime the daemon has already applied request hooks and will run
        # response hooks. The evaluator returns the original provider reply.
        dialect = self.dialect if hooks or turn is None else None
        session = self.attempt.session
        record = self._record_score if turn is None else self.record
        if turn is not None:
            session.trace.preview(turn, turn.tail)
            if session.on_turn_input is not None:
                on_input, session.on_turn_input = session.on_turn_input, None
                on_input()

        async def execute() -> web.Response:
            if turn is not None:
                session.error = None
            response = None
            error = None
            started = time.time()
            try:
                response, events = await self.fetch(body, turn)
                if session.released:
                    kind = "scoring" if turn is None else "rollout"
                    return _error(f"{kind} concluded", 409, dialect)
                if turn is None:
                    return self.complete(response, events)
                if hooks is not None:
                    return await hooks.commit(response, events)
                with session.committing():
                    self.attempt.request.node = turn.commit(response)
            except BaseException as exc:
                error = exc
                if not isinstance(exc, Exception):
                    raise
                label = "Judge call" if turn is None else "Model call"
                if turn is not None:
                    if not isinstance(exc, RolloutError):
                        return _failure(label, exc, dialect)
                    session.error = exc
                return _failure(label, exc, dialect, getattr(exc, "status_code", 502))
            finally:
                if turn is not None and self.attempt.request.node is None:
                    turn.abandon()
                call = record(body, paths, started, response, error)

            from verifiers.v1.interception.gateway import gateway_reply

            assert call is not None
            return self.attempt.remember(
                gateway_reply(response, events, call, needs_raw)
            )

        async def answer() -> web.Response:
            reply = await execute()
            return reply if turn is None else await self.attempt.deliver(reply)

        if self.streaming or dialect is None:
            return await _buffered_stream(self.request, dialect, answer())
        return await answer()


@web.middleware
async def _resolve_attempt(request: web.Request, handler) -> web.StreamResponse:
    """Resolve coalesced retries on completion, cancellation or failure. Keep-alive
    reuses one task; isolate each request's log scope until it adopts the session."""
    replay = None
    try:
        with isolated():
            response = await handler(request)
        if _IDEMPOTENT_ATTEMPT in request and isinstance(response, web.Response):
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
        media = "text/event-stream" if dialect else "application/x-ndjson"
        stream = web.StreamResponse(
            headers={
                "Content-Type": media,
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
                ping = (
                    dialect.stream_keepalive(first)
                    if dialect
                    else b'{"type":"keepalive"}\n'
                )
                await stream.write(ping)
                first = False
                await asyncio.wait({task}, timeout=KEEPALIVE_INTERVAL_SECONDS)
        except ConnectionResetError:
            # A reader that goes away mid-turn is the failure a tunnel or proxy drop looks
            # like from here; its retry (if any) coalesces onto this turn.
            connected = False
            elapsed = format_time(time.monotonic() - started)
            logger.warning("Lost the stream reader after %s", elapsed)
        replay = _capture_response(await task)
        # Release coalesced retries now rather than after the write to this reader.
        _finish_idempotent_attempt(request, replay)
        if not connected:
            return stream
        status, body = replay.status, replay.body
        if dialect is None:
            # The gateway reply is already JSON. Wrap it without parsing it again.
            body = b'{"type":"result","status":%d,"body":%s}\n' % (status, body)
        elif status >= 400:
            body = dialect.stream_error(from_json(body), status_code=status)
    finally:
        if not task.done():
            elapsed = format_time(time.monotonic() - started)
            logger.info("Cancelled the streamed turn after %s", elapsed)
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
    try:
        await stream.write(body)
        await stream.write_eof()
    except ConnectionResetError:
        elapsed = format_time(time.monotonic() - started)
        logger.warning(
            "Lost the stream reader before the turn was served after %s", elapsed
        )
    return stream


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
        self._tunnel_stack = contextlib.AsyncExitStack()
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
        self._lost_again = True
        if self._replacing is None or self._replacing.done():
            self._replacing = asyncio.create_task(self._replace_tunnels())

    async def _replace_tunnels(self) -> None:
        """Replace the tunnel until no loss arrived while a replacement was under way."""
        while self._lost_again:
            self._lost_again = False
            await self._replace_tunnel()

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

        movable = [
            move(session)
            for session in self.sessions.values()
            if session.reroute is not None and not session.released
        ]
        await asyncio.gather(*movable)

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
        if session is None:
            return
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
        async with _http_client(connect=5, keepalive=8) as client:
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
            return _error("unauthorized", 401)
        handler = asyncio.current_task()
        assert handler is not None
        route.session.adopt(handler)
        route.handlers.add(handler)
        try:
            # Never replace the registered URL's signed state query with the caller's.
            forward = _forward_mcp(
                request, route.client, route.url, secret=route.secret
            )
            return await _while_connected(request, forward)
        finally:
            route.handlers.discard(handler)

    async def handle_health(self, request: web.Request) -> web.Response:
        response = web.Response(text="ok")
        response.force_close()  # see HEALTH_PATH
        return response

    async def start(self) -> None:
        app = web.Application(client_max_size=MAX_REQUEST_BODY)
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
        self.runner = await _setup_runner(app, self.stack)
        # Without a tunnel, local URL translation reaches an ephemeral loopback port.
        # Otherwise the tunnel determines the bind address and publishes it.
        self.host = self.tunnel.bind_host if self.tunnel else "127.0.0.1"
        bind_port = self.tunnel.bind_port if self.tunnel else 0
        await web.TCPSite(self.runner, self.host, bind_port).start()
        self.port = self.runner.addresses[0][1]
        address = f"http://{self.host}:{self.port}"
        logger.info("Started interception server url=%s", address)
        self.stack.callback(logger.info, "Stopped interception server url=%s", address)
        if self.tunnel is None:
            self.base_url = address
        else:
            self.stack.push_async_callback(self._tunnel_stack.aclose)
            self.base_url = await self._expose()

    async def _expose(self) -> str:
        """Open a tunnel to this server. The tunnel it replaces is closed first: a lost
        tunnel's frpc would otherwise run until the server stops."""
        assert self.tunnel is not None
        await self._tunnel_stack.aclose()
        return await self._tunnel_stack.enter_async_context(
            self.tunnel.expose(self.port)
        )

    async def handle_request(
        self, request: web.Request, session: RolloutSession, dialect: Dialect
    ) -> web.StreamResponse:
        try:
            prepared = await _begin_harness_request(
                request, session, dialect, evaluator=self
            )
        except RolloutError as error:
            # End the segment on hook failure without replying to the harness.
            # Releasing the session cancels this handler.
            logger.warning(
                "rollout %s failed: %s: %s",
                session.trace.id,
                type(error).__name__,
                error,
            )
            session.abort(error)
            return await asyncio.get_running_loop().create_future()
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
            route = request.path
            if route == CODEX_SEARCH_ROUTE:
                # The sandbox can call this route directly. Enforce the same policy
                # as the Codex provider config, even if the caller edits its TOML.
                harness = (
                    session.trace.agent.config.harness
                    if session.trace.agent is not None
                    else None
                )
                if (
                    session.judge_only
                    or not isinstance(harness, CodexHarnessConfig)
                    or not harness.supports_standalone_search(
                        ctx, session.current_network_policy
                    )
                ):
                    return _error("standalone web search is disabled", 403, dialect)
                if harness.web_search == "cached":
                    body.setdefault("settings", {})["external_web_access"] = False
                # Like /responses, the search path is relative to the provider base URL.
                route = route.removeprefix("/v1")
            else:
                body = _mediate_session_capabilities(session, dialect, body)[0]
            client = self._client(ctx.client)
            path = dialect.resolve_upstream_path(model, route=route)
            result = await client.relay_aux(
                dialect, path, body, headers=request.headers
            )
        except RolloutError as e:
            # An aux call isn't a model turn, so don't clobber a pending turn error.
            session.error = session.error or e
            return _failure("Aux call", e, dialect, getattr(e, "status_code", 502))
        except Exception as e:  # noqa: BLE001 - surface auxiliary relay failures
            return _failure("Aux call", e, dialect)
        return web.json_response(result)

    async def handle_models(
        self, session: RolloutSession, dialect: Dialect
    ) -> web.Response:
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
            return _failure("Models call", e, dialect)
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
            return _error("unauthorized", 401)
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
            return _error("unauthorized", 401)
        logger.debug("Received GET /task request")
        task = session.trace.task.data
        return web.json_response(
            {"cls": _symbol_ref(task), "task": task.model_dump_json()}
        )

    async def handle_state_put(self, request: web.Request) -> web.Response:
        """Replace a rollout's shared `trace.state` with a server's pushed copy (validated into the
        trace's `State` type). Last write wins per call. A task ends the trajectory from state via
        its own `@stop` (run in `RolloutSession.refused` before each model call)."""
        session = self._session_for(request, allow_service=True)
        if session is None:
            return _error("unauthorized", 401)
        logger.debug("Received PUT /state request")
        try:
            new_state = session.state_adapter.validate_json(await request.read())
        except ValidationError as e:
            logger.warning("Rejected PUT /state - %s", clip(str(e)))
            return _error(
                f"invalid state PUT for {type(session.trace.state).__name__}: {e}"
            )
        await session.flowing.wait()
        if session.released:  # the trace is sealed — a straggler write must not land
            return _error("rollout concluded", 409)
        session.trace.state = new_state
        return web.json_response({"ok": True})
