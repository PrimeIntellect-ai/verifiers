"""Prime harness daemon. Serve the harness on loopback and the evaluator over a
private Unix socket. Workspace tools and FUSE talk to sandboxd over the private
LAN. Model requests and evaluator-owned state cross the tunnel.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import sys
import time
import uuid
from dataclasses import KW_ONLY, dataclass
from pathlib import Path
from pkgutil import resolve_name
from typing import TYPE_CHECKING, Any

import httpx
from aiohttp import web
from pydantic_core import from_json

from verifiers.v1 import graph
from verifiers.v1.dialects import Dialect
from verifiers.v1.errors import RolloutError, SandboxError, TaskError
from verifiers.v1.interception import server as proxy
from verifiers.v1.interception.launcher import SESSION_PORT
from verifiers.v1.interception.server import MAX_REQUEST_BODY, _error, _http_client
from verifiers.v1.judge import JudgeRequest, JudgeResult, _judge_gateway_proxy
from verifiers.v1.runtimes.oom import (
    DAEMON_OOM_SCORE_ADJ,
    set_oom_score_adj,
    setup_agent_cgroup,
)
from verifiers.v1.session import MESSAGES_ADAPTER, RolloutSession
from verifiers.v1.trace import ModelCall
from verifiers.v1.types import Response
from verifiers.v1.utils.aio import run_concurrently
from verifiers.v1.utils.logging import get_logger

if TYPE_CHECKING:
    from verifiers.v1.runtimes.backends.scoped_prime import ScopedPrimeBackend
    from verifiers.v1.runtimes.fuse_mount import WorkspaceFuseMount

logger = get_logger(__name__)

GATEWAY_RETRY_SECONDS = 5 * 60
GATEWAY_AUTH_RETRY_SECONDS = 15.0
_REAP_SECONDS = 15.0
GATEWAY_BACKOFF_INITIAL = 0.5
GATEWAY_BACKOFF_CAP = 10.0
TOOL_CONNECT_RETRY_SECONDS = 5 * 60
EDGE_STATUSES = frozenset({404, 502, 503, 504})


async def _wait_for_event(event: asyncio.Event, timeout: float) -> bool:
    with contextlib.suppress(TimeoutError):
        async with asyncio.timeout(timeout):
            await event.wait()
    return event.is_set()


def _is_mcp_tool_call(method: str, body: bytes) -> bool:
    """Whether an HTTP request carries an MCP `tools/call` JSON-RPC message or batch."""
    if method != "POST" or not body:
        return False
    try:
        parsed = from_json(body)
    except ValueError:
        return False
    messages = parsed if isinstance(parsed, list) else [parsed]
    return any(
        isinstance(message, dict) and message.get("method") == "tools/call"
        for message in messages
    )


class GatewayClient:
    """HTTP client from the harness sandbox to the cluster Host Gateway.

    Implements Prime Tunnel resilience:
    - Retries connection errors and tunnel-edge 404/502/503/504 responses (missing
      `x-vf-interception`) for up to five minutes.
    - Supports live reconfiguration when the host replaces a lost tunnel
      or restores from a memory snapshot, aborting in-flight requests so they retry with
      the same `Idempotency-Key` against the new gateway URL.
    """

    def __init__(self, gateway_url: str, gateway_token: str) -> None:
        self.gateway_url = gateway_url.rstrip("/")
        self.gateway_token = gateway_token
        self._client = _http_client(connect=10, keepalive=16, limit=32)
        self._reconfigured = asyncio.Event()
        self._inflight: set[asyncio.Task[Any]] = set()

    def reconnect(
        self,
        *,
        gateway_url: str | None = None,
        gateway_token: str | None = None,
    ) -> None:
        if gateway_url:
            self.gateway_url = gateway_url.rstrip("/")
        if gateway_token:
            self.gateway_token = gateway_token
        self._reconfigured.set()
        self._reconfigured = asyncio.Event()
        for task in self._inflight:
            task.cancel()

    async def close(self) -> None:
        for task in list(self._inflight):
            task.cancel()
        await self._client.aclose()

    async def post_json(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        idempotency_key: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """POST JSON to the Host Gateway with edge-error retry and NDJSON keepalives."""
        caller = asyncio.current_task()
        assert caller is not None
        while True:
            reconfig = self._reconfigured
            deadline = auth_deadline = None
            delay = GATEWAY_BACKOFF_INITIAL
            while not reconfig.is_set():
                cancels_before = caller.cancelling()
                task = asyncio.create_task(self._post(path, payload, idempotency_key))
                self._inflight.add(task)
                try:
                    status, data = await task
                except asyncio.CancelledError:
                    # Only a gateway rotation may interrupt a request for replay.
                    if caller.cancelling() > cancels_before or not reconfig.is_set():
                        raise
                    break
                except (httpx.TransportError, json.JSONDecodeError) as err:
                    data = None
                    reason = f"{type(err).__name__}: {err}"
                else:
                    if data is not None and status != 401:
                        return status, data
                    reason = f"tunnel edge answered {status}"
                finally:
                    self._inflight.discard(task)
                if reconfig.is_set():
                    break
                now = time.monotonic()
                if data is not None:
                    # A restored VM may briefly run with the previous gateway token.
                    auth_deadline = auth_deadline or now + GATEWAY_AUTH_RETRY_SECONDS
                    changed = await _wait_for_event(
                        reconfig, min(delay, auth_deadline - now)
                    )
                    if not changed and time.monotonic() >= auth_deadline:
                        return 401, data
                else:
                    deadline = deadline or now + GATEWAY_RETRY_SECONDS
                    if now >= deadline:
                        raise ConnectionError(
                            f"host gateway unreachable for {GATEWAY_RETRY_SECONDS:g}s: {reason}"
                        )
                    logger.warning(
                        "Host gateway %s unreachable (%s); retrying in %.1fs",
                        self.gateway_url,
                        reason,
                        delay,
                    )
                    await _wait_for_event(reconfig, min(delay, deadline - now))
                delay = min(delay * 2, GATEWAY_BACKOFF_CAP)

    async def _post(
        self,
        path: str,
        payload: dict[str, Any],
        idempotency_key: str | None,
    ) -> tuple[int, dict[str, Any] | None]:
        """Return None for the body only on a retryable tunnel-edge response."""
        headers = {"Authorization": f"Bearer {self.gateway_token}"}
        if idempotency_key:
            headers[proxy.IDEMPOTENCY_KEY_HEADER] = idempotency_key
        url = self.gateway_url + path
        async with self._client.stream(
            "POST", url, json=payload, headers=headers
        ) as resp:
            status = resp.status_code
            if status in EDGE_STATUSES and resp.headers.get(proxy.SERVER_HEADER) != "1":
                return status, None
            if "application/x-ndjson" in resp.headers.get("content-type", ""):
                async for line in resp.aiter_lines():
                    if line and (frame := json.loads(line)).get("type") == "result":
                        return int(frame["status"]), dict(frame["body"])
                raise httpx.RemoteProtocolError(
                    "gateway NDJSON stream ended without result"
                )
            raw = await resp.aread()
            return status, json.loads(raw) if raw else {}

    async def judge(self, call: JudgeRequest) -> JudgeResult:
        status, data = await self.post_json(
            "/gateway/judge",
            call.model_dump(mode="json"),
            idempotency_key=uuid.uuid4().hex,
        )
        if status >= 400:
            raise RuntimeError(
                data.get("error") or f"gateway judge failed (HTTP {status})"
            )
        return JudgeResult.model_validate(data)

    async def workspace_auth(self) -> dict[str, Any]:
        """Refresh only the workspace capability through the current gateway."""
        async with asyncio.timeout(30):
            status, auth = await self.post_json("/gateway/workspace-auth", {})
        if status >= 400:
            raise SandboxError(f"workspace auth refresh failed (HTTP {status})")
        if not isinstance(auth, dict) or not (
            auth.get("token") and auth.get("gateway_url")
        ):
            raise SandboxError("workspace auth refresh returned an invalid payload")
        return auth

    async def metadata(
        self, request: web.Request, _session: RolloutSession, _dialect: Dialect
    ) -> web.Response:
        """Forward the resolved model path and replace all local SDK credentials."""
        headers = proxy._forward_headers(request, "x-api-key", "x-goog-api-key")
        headers["Authorization"] = f"Bearer {self.gateway_token}"
        response = await self._client.request(
            request.method,
            self.gateway_url + request.rel_url.raw_path,
            content=await request.read(),
            headers=headers,
            timeout=30.0,
        )
        media = response.headers.get("content-type", "application/json")
        return web.Response(
            body=response.content,
            status=response.status_code,
            headers={"Content-Type": media},
        )


@dataclass(eq=False, repr=False)
class HarnessSessionServer:
    """Loopback session + policy + tool execution server running inside the harness VM.

    Serves the exact HTTP surface a harness expects (`POST /v1/*`, `/tool`, `/execution`,
    `/execution/stream`, `/v1/models`, aux routes) locally on `127.0.0.1`, while delegating
    model inference and token recording to the cluster Host Gateway (`POST /gateway/turn`).
    """

    session: RolloutSession
    _: KW_ONLY
    box_secret: str
    gateway: GatewayClient
    workspace: ScopedPrimeBackend | None = None
    control_socket_path: str
    upstreams: dict[str, str]
    fuse_mount: WorkspaceFuseMount | None = None

    def __post_init__(self) -> None:
        self._stack = contextlib.AsyncExitStack()
        self._stack.push_async_callback(self.gateway.close)
        self._pending_outcomes: dict[str, dict[str, Any]] = {}
        self._queued_metrics: dict[str, float] = {}
        self._queued_rewrites: set[int] = set()
        self._host_nodes: dict[int, int] = {}
        self._state_lock = asyncio.Lock()
        self.session.hook_state = self._hook_state
        self._synced_state = self.session.state_adapter.dump_python(
            self.session.trace.state, mode="json"
        )
        self._shutdown_event = asyncio.Event()
        # The host can retry resume while a quiesce with a lost reply is
        # still detaching streams. Keep other control routes independent.
        self._checkpoint_lock = asyncio.Lock()
        self._judge_token: Any = None
        self._tools_reconfigured = asyncio.Event()
        # Never reuse an idle socket across a VM restore. Active SSE streams
        # keep their own LAN connections until the caller closes them.
        self._tool_client = _http_client(connect=10, keepalive=0)
        self._stack.push_async_callback(self._tool_client.aclose)

    async def start(self, port: int = SESSION_PORT) -> None:
        app = web.Application(client_max_size=MAX_REQUEST_BODY)
        proxy.register_session_routes(
            app,
            {self.box_secret: self.session},
            turn=self.handle_model,
            metadata=self.gateway.metadata,
            on_result=self.fuse_mount.invalidate_cache if self.fuse_mount else None,
        )
        for route in ("/tool-vm/{name}", "/tool-vm/{name}/{tail:.*}"):
            app.router.add_route("*", route, self.handle_tool_vm)

        self._judge_token = _judge_gateway_proxy.set(self.gateway.judge)
        runner = await proxy._setup_runner(app, self._stack)
        await web.TCPSite(runner, "127.0.0.1", port).start()

        path = Path(self.control_socket_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)
        self._stack.callback(path.unlink, missing_ok=True)
        ctrl = web.Application(client_max_size=MAX_REQUEST_BODY)
        ctrl.router.add_post("/configure", self.control_configure)
        ctrl.router.add_post("/prepare_users", self.control_prepare_users)
        ctrl.router.add_post("/quiesce", self.control_quiesce)
        ctrl.router.add_post("/resume", self.control_resume)
        ctrl.router.add_post("/finalize", self.control_finalize)
        ctrl.router.add_post("/shutdown", self.control_shutdown)
        control = await proxy._setup_runner(ctrl, self._stack)
        await web.UnixSite(control, path).start()
        path.chmod(0o600)

    async def _release_workspace(self) -> None:
        """Reap workers before acknowledging shutdown of a borrowed workspace."""
        if self.session.released:
            return
        self.session.release()
        if self.fuse_mount is not None:
            with contextlib.suppress(Exception):
                await self.fuse_mount.unmount()
        # Give worker cleanup its own chance even if the workspace stops
        # answering shell calls. A shielded process start can outlive cancellation.
        if (bridge := self.session.execution_bridge) is not None:
            cleanup = asyncio.create_task(bridge.aclose())
            done, pending = await asyncio.wait({cleanup}, timeout=_REAP_SECONDS)
            for task in done:
                if not task.cancelled() and (error := task.exception()):
                    logger.warning("Workspace cleanup failed: %s", type(error).__name__)
            if pending:
                logger.warning("Timed out closing workspace workers")
                for task in pending:
                    task.cancel()

    async def stop(self) -> None:
        await self._release_workspace()
        if self._judge_token is not None:
            with contextlib.suppress(ValueError):
                _judge_gateway_proxy.reset(self._judge_token)
            self._judge_token = None
        await self._stack.aclose()

    async def handle_model(
        self, request: web.Request, session: RolloutSession, dialect: Dialect
    ) -> web.StreamResponse:
        try:
            turn = await proxy._begin_harness_request(
                request, session, dialect, report_stop=self._report_stop
            )
            if isinstance(turn, web.StreamResponse):
                return turn
            if turn.exchange.streaming:
                return await proxy._buffered_stream(
                    request, dialect, self._model_turn(turn)
                )
            return await self._model_turn(turn)
        except RolloutError as error:
            session.abort(error)
            await self._report_stop(error=str(error))
            return _error(error, dialect=dialect)

    async def _post_outcomes(
        self, path: str, payload: dict[str, Any], *, idempotency_key: str | None = None
    ) -> tuple[int, dict[str, Any]]:
        # Send a prefix in commit order. A concurrent request or checkpoint may
        # deliver it too, but only a successful reply acknowledges these IDs.
        pending = list(self._pending_outcomes.values())
        status, body = await self.gateway.post_json(
            path, {**payload, "prev_outcomes": pending}, idempotency_key=idempotency_key
        )
        if status < 400:
            for prev in pending:
                self._pending_outcomes.pop(prev["outcome_id"], None)
        return status, body

    async def _model_turn(self, prepared: proxy._PreparedTurn) -> web.Response:
        exchange = prepared.exchange
        session, dialect = exchange.attempt.session, exchange.dialect

        # Piggyback prior outcomes on the next turn to save a gateway round trip.
        gw_payload: dict[str, Any] = {
            "dialect": dialect.name,
            "streaming": exchange.streaming,
            "body": prepared.body,
            "policy_paths": prepared.policy_paths,
            "upstream_headers": exchange.headers,
            "needs_raw": bool(session.response_interceptors or session.response_stops),
        }
        if exchange.acp is not None:
            gw_payload["acp"] = exchange.acp.model_dump(mode="json")

        status = 502
        try:
            status, gw_resp = await self._post_outcomes(
                "/gateway/turn", gw_payload, idempotency_key=uuid.uuid4().hex
            )
        except Exception as error:  # noqa: BLE001
            gw_resp = {"error": str(error)}
        finally:
            if status >= 400:
                prepared.turn.abandon()
        if status >= 400:
            return _error(
                gw_resp.get("error") or f"gateway HTTP {status}", status, dialect
            )

        call = ModelCall.model_validate(gw_resp["call"])
        host_node = call.node
        assert host_node is not None
        call_response = Response.model_validate(gw_resp["response"])
        encoded = gw_resp.get("events")
        events = base64.b64decode(encoded) if encoded is not None else None
        outcome: dict[str, Any] = {}

        def record(response, response_rewrites, stopped):
            assert call.node is not None
            self._host_nodes[call.node] = host_node
            if response_rewrites:
                outcome["response_rewrites"] = [
                    r.model_dump(mode="json") for r in response_rewrites
                ]
                outcome["rewritten_message"] = response.message.model_dump(mode="json")
            if len(session.trace.request_rewrites) > len(self._queued_rewrites):
                path = graph.path_node_ids(session.trace, call.node)
                if rewrites := self._take_request_rewrites(path):
                    outcome.update(request_rewrites=rewrites, path=path)
            if stopped is not None:
                outcome["stop"] = {"condition": stopped[0], "info": stopped[1]}
            self._queue_outcome(outcome, node=host_node)

        try:
            reply = await prepared.commit(
                call_response, events, call=call, on_commit=record
            )
        except RolloutError as error:
            session.abort(error)
            await self._report_stop(error=str(error))
            return _error(error, dialect=dialect)
        # The checkpoint can collect this outcome while its gateway POST is pending.
        if "stop" in outcome:
            await self._post_outcomes("/gateway/stop", {})
        return await exchange.attempt.deliver(reply)

    def _take_request_rewrites(self, path: list[int] | None = None) -> list[dict]:
        # A sibling branch can commit while this branch awaits its tool gate.
        nodes = set(path) if path is not None else None
        records = []
        for i, record in enumerate(self.session.trace.request_rewrites):
            if i in self._queued_rewrites:
                continue
            if (
                nodes is not None
                and record.node is not None
                and record.node not in nodes
            ):
                continue
            data = record.model_dump(mode="json")
            if nodes is None and record.node is not None:
                # Native tools can report a rewrite between turns, against their issuer.
                data["node"] = self._host_nodes.get(record.node)
            records.append(data)
            self._queued_rewrites.add(i)
        return records

    def _queue_outcome(
        self, outcome: dict[str, Any], *, node: int | None = None
    ) -> None:
        metrics = {
            k: v
            for k, v in self.session.trace.metrics.items()
            if v is not None and self._queued_metrics.get(k) != v
        }
        if metrics:
            outcome["metrics"] = metrics
            self._queued_metrics.update(metrics)
        if outcome:
            key = uuid.uuid4().hex
            outcome.update(node=node, outcome_id=key)
            self._pending_outcomes[key] = outcome

    async def _report_stop(self, **payload: Any) -> None:
        outcome = payload if "error" in payload else {"stop": payload}
        if (path := payload.pop("path", None)) is not None:
            outcome.update(
                path=path, request_rewrites=self._take_request_rewrites(path)
            )
        self._queue_outcome(outcome)
        with contextlib.suppress(Exception):
            await self._post_outcomes("/gateway/stop", {})

    async def handle_tool_vm(self, request: web.Request) -> web.StreamResponse:
        """Proxy MCP traffic to a tool server VM on the private LAN, holding new
        requests and draining `tools/call` RPCs across memory snapshots."""
        name = request.match_info["name"]
        if name not in self.upstreams:
            return _error("unknown tool VM", 404)
        # Keep the encoded path and query intact across the loopback proxy.
        _, slash, tail = request.rel_url.raw_path.split("/", 2)[2].partition("/")
        path = slash + tail
        if query := request.rel_url.raw_query_string:
            path += f"?{query}"
        try:
            body = await request.read()
        except ConnectionError:
            return _error("incomplete request")
        is_call = _is_mcp_tool_call(request.method, body)
        client = self._tool_client
        guard = self.session.committing if is_call else contextlib.nullcontext

        async def forward() -> web.StreamResponse:
            delay = 0.25
            deadline = None
            while True:
                await self.session.flowing.wait()
                if request.transport is None or request.transport.is_closing():
                    raise asyncio.CancelledError
                reconfig = self._tools_reconfigured
                url = self.upstreams[name] + path
                try:
                    with guard():
                        return await proxy._forward_mcp(
                            request, client, url, tool_vm=name, body=body, drain=is_call
                        )
                except proxy._MCPConnectError as error:
                    now = time.monotonic()
                    deadline = deadline or now + TOOL_CONNECT_RETRY_SECONDS
                    if now >= deadline:
                        return _error(f"tool VM {name!r} unreachable: {error}", 502)
                await _wait_for_event(reconfig, delay)
                delay = min(delay * 2, GATEWAY_BACKOFF_CAP)

        # A disconnected subscriber can be cancelled. A tool already sent
        # to another VM can still be changing state after its caller leaves.
        if is_call:
            return await forward()
        return await proxy._while_connected(request, forward())

    # --- Host-to-Session control socket handlers -------------------------------

    async def control_configure(self, request: web.Request) -> web.Response:
        body = await request.json()
        if url := body.get("gateway_url"):
            self.gateway.reconnect(gateway_url=url)
        if (roots := body.get("allowed_tool_roots")) is not None:
            self.session.allowed_tool_roots = tuple(str(r) for r in roots)
        return web.json_response({"ok": True})

    async def control_shutdown(self, request: web.Request) -> web.Response:
        del request
        await self._release_workspace()
        self._shutdown_event.set()
        return web.json_response({"ok": True})

    async def control_prepare_users(self, request: web.Request) -> web.Response:
        body = await request.json()
        messages = MESSAGES_ADAPTER.validate_python(body["messages"])
        prepared = await self.session.prepare_users(messages)
        return web.json_response(
            {
                "messages": MESSAGES_ADAPTER.dump_python(prepared, mode="json"),
                "stopped": self.session.trace.stop_condition,
            }
        )

    def _state_updates(self) -> dict[str, Any]:
        current = self.session.state_adapter.dump_python(
            self.session.trace.state, mode="json"
        )
        updates = {k: v for k, v in current.items() if self._synced_state.get(k) != v}
        self._synced_state = current
        return updates

    @contextlib.asynccontextmanager
    async def _hook_state(self):
        session = self.session
        async with self._state_lock:
            with session.committing():
                status, state = await self._post_outcomes("/gateway/state", {})
                if status >= 400:
                    raise TaskError(f"failed to load hook state (HTTP {status})")
                session.trace.state = session.state_adapter.validate_python(state)
                self._synced_state = state
                yield
                if updates := self._state_updates():
                    self._queue_outcome({"state_updates": updates})
                    status, _ = await self._post_outcomes("/gateway/state", {})
                    if status >= 400:
                        raise TaskError(f"failed to save hook state (HTTP {status})")

    def _snapshot_state(self) -> dict[str, Any]:
        # A lost control reply is not an acknowledgement. The next turn can
        # resend these same IDs; the evaluator checkpoints its deduplication set.
        outcome = {}
        if updates := self._state_updates():
            outcome["state_updates"] = updates
        if rewrites := self._take_request_rewrites():
            outcome["request_rewrites"] = rewrites
        self._queue_outcome(outcome)
        return {"pending_outcomes": list(self._pending_outcomes.values())}

    async def control_quiesce(self, request: web.Request) -> web.Response:
        del request
        async with self._checkpoint_lock:
            session = self.session
            session.hold()
            if not await session.wait_settled():
                session.resume()
                return web.json_response({"settled": False})
            if self.fuse_mount is not None:
                await self.fuse_mount.fs.close_reader()
            if session.execution_bridge is not None:
                await session.execution_bridge.detach_streams()
            if self.fuse_mount is not None:
                self.fuse_mount.invalidate_cache()
            if self.workspace is not None:
                self.workspace.pause()
            return web.json_response({"settled": True, **self._snapshot_state()})

    async def control_resume(self, request: web.Request) -> web.Response:
        body = await request.json()
        session = self.session
        async with self._checkpoint_lock:
            # A pause breaks in-flight connections even when the VMs stay put.
            # Reissue them with the same idempotency keys on the current routes.
            self.gateway.reconnect(
                gateway_url=body.get("gateway_url"),
                gateway_token=body.get("gateway_token"),
            )
            if (upstreams := body.get("upstreams")) is not None:
                self.upstreams = upstreams
                self._tools_reconfigured.set()
                self._tools_reconfigured = asyncio.Event()
            if self.workspace is not None:
                if auth := body.get("workspace_auth"):
                    self.workspace.restore_auth(auth)
                self.workspace.resume()
            if session.execution_bridge is not None:
                try:
                    await session.execution_bridge.reattach()
                except Exception as error:  # noqa: BLE001 - reported to the host
                    # Keep replies held. The host retries both restored and in-place resumes.
                    return _error(f"worker reattach failed: {error}", 503)
            if self.fuse_mount is not None:
                self.fuse_mount.invalidate_cache()
            session.resume()
            return web.json_response({"ok": True})

    async def control_finalize(self, request: web.Request) -> web.Response:
        del request
        session = self.session
        session.flush_rewrites()
        info = dict(session.trace.info)
        if self.fuse_mount is not None:
            info["fuse_stats"] = self.fuse_mount.snapshot_stats()
        if self.workspace is not None:
            info["workspace_direct_lan"] = self.workspace.direct_lan_active()
        return web.json_response(
            {
                **self._snapshot_state(),
                "info": info,
                "stop_condition": session.trace.stop_condition,
                "stop_info": session.trace.stop_info,
            }
        )


async def _build_daemon_session(
    boot: dict[str, Any], gateway: GatewayClient
) -> tuple[RolloutSession, ScopedPrimeBackend, WorkspaceFuseMount | None]:
    """Reconstruct `RolloutSession` + `ScopedPrimeBackend` inside the harness VM."""
    from verifiers.v1.clients import ModelContext, ModelRoute
    from verifiers.v1.configs.agent import AgentConfig
    from verifiers.v1.configs.client import EvalClientConfig, TrainClientConfig
    from verifiers.v1.configs.runtime import NetworkPolicyConfig
    from verifiers.v1.configs.sampling import SamplingConfig
    from verifiers.v1.runtimes.backends.scoped_prime import ScopedPrimeBackend
    from verifiers.v1.runtimes.execution import ExecutionConnection
    from verifiers.v1.session import RolloutLimits
    from verifiers.v1.state import state_cls
    from verifiers.v1.task import Task, TaskData
    from verifiers.v1.trace import AgentInfo, Trace, TraceTask

    # Missing harness code must fail startup. A stub would silently skip tool gates.
    harness_cls = resolve_name(boot["harness_cls"])
    harness_cfg_cls = resolve_name(boot["harness_config_cls"])
    harness = harness_cls(harness_cfg_cls.model_validate(boot["harness_config"]))

    ws_info = boot["workspace"]
    ws_backend = ScopedPrimeBackend(
        initial_auth=boot["workspace_auth"],
        workdir=ws_info["workdir"],
        fetcher=gateway.workspace_auth,
        direct_lan=ws_info["direct_lan"],
    )
    await ws_backend.start()
    ws_runtime = ws_backend.bind(env=ws_info["env"]).with_user(
        ws_info["user"], ws_info["home"]
    )
    bridge = ExecutionConnection(ws_runtime, worker=ws_info.get("exec_worker"))

    # Only hook-bearing tasks send their data, configuration and state into the VM.
    if "task_cls" in boot:
        task = resolve_name(boot["task_cls"])(
            resolve_name(boot["task_data_cls"]).model_validate(boot["task_data"]),
            resolve_name(boot["task_config_cls"]).model_validate(boot["task_config"]),
        )
    else:
        task = Task(TaskData())
    client_cls = TrainClientConfig if boot.get("training") else EvalClientConfig
    model_route = ModelRoute(
        ModelContext(
            model=boot["model"],
            client=client_cls(base_url=gateway.gateway_url),
            sampling=SamplingConfig.model_validate(boot["sampling"]),
        )
    )
    trace = Trace(
        id=boot["trace_id"],
        task=TraceTask.from_task(task),
        state=state_cls(type(task)).model_validate(boot.get("state", {})),
        agent=AgentInfo(
            config=AgentConfig(model=boot["model"]).model_copy(
                update={"harness": harness.config}
            )
        ),
    )
    fs_worker = ws_info["fs_worker"]
    session = RolloutSession(
        route=model_route,
        trace=trace,
        network_policy=NetworkPolicyConfig.model_validate(boot["network_policy"]),
        limits=RolloutLimits(**boot["limits"]),
        execution_bridge=bridge,
        workspace_root=ws_info["workdir"] if fs_worker else None,
    )
    trace._replay_view = harness.replay_view_for(session.workspace_root)
    session.bind_hooks(task, harness)
    mount = None
    if session.workspace_root:
        from verifiers.v1.runtimes.fuse_mount import (
            WorkspaceFSClient,
            WorkspaceFuseMount,
        )

        fs = WorkspaceFSClient(bridge, session.workspace_root, worker=fs_worker)
        mount = WorkspaceFuseMount(session, fs, mountpoint=session.workspace_root)
    return session, ws_backend, mount


async def _run_daemon(root: Path) -> None:
    import gc
    import signal

    # Protect the session daemon (and its FUSE child) from the kernel OOM
    # killer and pre-create the memory-capped agent cgroup while privileged.
    set_oom_score_adj(DAEMON_OOM_SCORE_ADJ)
    setup_agent_cgroup()

    cfg_file = root / "boot.json"
    boot = json.loads(cfg_file.read_text())
    with contextlib.suppress(OSError):
        cfg_file.unlink()
    gateway = GatewayClient(boot["gateway_url"], boot["gateway_token"])
    session, ws_backend, mount = await _build_daemon_session(boot, gateway)

    server = HarnessSessionServer(
        session,
        box_secret=str(boot["box_secret"]),
        gateway=gateway,
        workspace=ws_backend,
        control_socket_path=str(root / "control.sock"),
        upstreams=boot["upstreams"],
        fuse_mount=mount,
    )
    async with contextlib.AsyncExitStack() as stack:
        stack.push_async_callback(ws_backend.teardown)
        stack.push_async_callback(server.stop)
        if mount is not None:
            # Pay for the first full collection before it can stall a FUSE request.
            gc.collect(2)
            await run_concurrently(mount.fs.start_worker(), mount.mount())
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            with contextlib.suppress(NotImplementedError):
                loop.add_signal_handler(sig, server._shutdown_event.set)

        (root / "pid").write_text(str(os.getpid()))
        # Expose the control socket only once the mount and listener are ready.
        await server.start()
        await server._shutdown_event.wait()


if __name__ == "__main__":
    asyncio.run(_run_daemon(Path(sys.argv[1])))


__all__ = [
    "GatewayClient",
    "HarnessSessionServer",
]
