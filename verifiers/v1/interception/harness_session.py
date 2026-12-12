"""Harness-side session server (the sandbox half of split `InterceptionServer`).

Runs on `127.0.0.1` inside the harness sandbox (or in-process in tests), owning:
- Dialect parsing/rewriting, local `RolloutLimits`, `@intercept`, `@stop`
- `/tool` policy gating and direct local tool execution (`SandboxTools` / `remote_tools`)
- `/execution` and `/execution/stream` (`ExecutionConnection`) talking directly to the
  workspace VM's `sandboxd` via `ScopedPrimeBackend` (no custom daemon in workspace)
- Tunnel failover, keepalives, and idempotency retries against the cluster Host Gateway
- A local Unix control socket (`/run/vf-session/control.sock` or configured path) for
  `configure`, `prepare_users`, `quiesce`, `resume`, and `finalize`.

Only one HTTP RPC per model turn (`POST /gateway/turn`) crosses Prime Tunnel to the
cluster host; `TrainClient`, `ElasticRendererPool`, numpy `TurnTokens`/`routed_experts`,
and ZMQ stay entirely on the cluster host.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
from aiohttp import web
from pydantic import TypeAdapter
from pydantic_core import from_json

from verifiers.v1 import graph
from verifiers.v1.dialects import DIALECTS, Dialect
from verifiers.v1.errors import RolloutError, SandboxError
from verifiers.v1.interception.server import (
    IDEMPOTENCY_KEY_HEADER,
    MAX_REQUEST_BODY,
    SERVER_HEADER,
    _bearer_token,
    _begin_harness_request,
    _capture_response,
    _error_response,
    _handle_execution_request,
    _handle_tool_request,
    _mark_response,
    _mcp_headers,
    _mediate_session_capabilities,
    _prepare_request,
    _read_json_object,
    _rewrite_response,
    _serve_attempt,
    _serve_completion,
    _stream_execution_response,
    _stream_mcp_response,
    _while_connected,
)
from verifiers.v1.session import RolloutSession
from verifiers.v1.trace import ModelCall
from verifiers.v1.types import Message, Response
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.logging import get_logger

if TYPE_CHECKING:
    from verifiers.v1.runtimes.backends.scoped_prime import ScopedPrimeBackend
    from verifiers.v1.runtimes.fuse_mount import WorkspaceFSClient, WorkspaceFuseMount

logger = get_logger(__name__)

GATEWAY_RETRY_SECONDS = 5 * 60
GATEWAY_AUTH_RETRY_SECONDS = 15.0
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


_MESSAGES_ADAPTER = TypeAdapter(list[Message])


class GatewayClient:
    """HTTP client from the harness sandbox to the cluster Host Gateway.

    Implements Prime Tunnel resilience:
    - Retries connection errors and tunnel-edge 404/502/503/504 responses (missing
      `x-vf-interception`) for up to `retry_seconds`.
    - Supports live reconfiguration (`configure`) when the host replaces a lost tunnel
      or restores from a memory snapshot, aborting in-flight requests so they retry with
      the same `Idempotency-Key` against the new gateway URL.
    """

    def __init__(
        self,
        gateway_url: str,
        gateway_token: str,
        *,
        retry_seconds: float = GATEWAY_RETRY_SECONDS,
        auth_retry_seconds: float = GATEWAY_AUTH_RETRY_SECONDS,
        backoff_initial: float = GATEWAY_BACKOFF_INITIAL,
        backoff_cap: float = GATEWAY_BACKOFF_CAP,
    ) -> None:
        self.gateway_url = gateway_url.rstrip("/")
        self.gateway_token = gateway_token
        self.retry_seconds = retry_seconds
        self.auth_retry_seconds = auth_retry_seconds
        self.backoff_initial = backoff_initial
        self.backoff_cap = backoff_cap
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(None, connect=10.0),
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
            trust_env=False,
        )
        self._reconfigured = asyncio.Event()
        self._inflight: set[asyncio.Task[Any]] = set()

    async def configure(
        self,
        *,
        gateway_url: str | None = None,
        gateway_token: str | None = None,
        abort_inflight: bool = False,
    ) -> None:
        if gateway_url:
            self.gateway_url = gateway_url.rstrip("/")
        if gateway_token:
            self.gateway_token = gateway_token
        self._reconfigured.set()
        self._reconfigured = asyncio.Event()
        if abort_inflight:
            for task in list(self._inflight):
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
        timeout: float | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """POST JSON to the Host Gateway with edge-error retry and NDJSON keepalives."""
        caller = asyncio.current_task()
        assert caller is not None
        deadline = auth_deadline = None
        delay = self.backoff_initial
        while True:
            reconfig = self._reconfigured
            cancels_before = caller.cancelling()
            task = asyncio.create_task(
                self._post(path, payload, idempotency_key, timeout)
            )
            self._inflight.add(task)
            try:
                status, data = await task
            except asyncio.CancelledError:
                # Only a gateway rotation may interrupt a request for replay.
                if caller.cancelling() > cancels_before or not reconfig.is_set():
                    raise
            except (httpx.TransportError, json.JSONDecodeError) as err:
                reason = f"{type(err).__name__}: {err}"
            else:
                if data is not None:
                    if status != 401 or self.auth_retry_seconds <= 0:
                        return status, data
                    # A restored VM may briefly run with the previous gateway token.
                    now = time.monotonic()
                    if auth_deadline is None:
                        auth_deadline = now + self.auth_retry_seconds
                    if not await _wait_for_event(
                        reconfig, min(delay, auth_deadline - now)
                    ):
                        if time.monotonic() >= auth_deadline:
                            return status, data
                        delay = min(delay * 2, self.backoff_cap)
                        continue
                reason = f"tunnel edge answered {status}"
            finally:
                self._inflight.discard(task)

            if not reconfig.is_set():
                now = time.monotonic()
                if deadline is None:
                    deadline = now + self.retry_seconds
                if now >= deadline:
                    raise ConnectionError(
                        f"host gateway unreachable for {self.retry_seconds:g}s: {reason}"
                    )
                logger.warning(
                    "Host gateway %s unreachable (%s); retrying in %.1fs",
                    self.gateway_url,
                    reason,
                    delay,
                )
                if not await _wait_for_event(reconfig, min(delay, deadline - now)):
                    delay = min(delay * 2, self.backoff_cap)
                    continue
            deadline = auth_deadline = None
            delay = self.backoff_initial

    async def _post(
        self,
        path: str,
        payload: dict[str, Any],
        idempotency_key: str | None,
        timeout: float | None,
    ) -> tuple[int, dict[str, Any] | None]:
        """Return None for the body only on a retryable tunnel-edge response."""
        headers = {"Authorization": f"Bearer {self.gateway_token}"}
        if idempotency_key:
            headers[IDEMPOTENCY_KEY_HEADER] = idempotency_key
        async with self._client.stream(
            "POST",
            self.gateway_url + path,
            json=payload,
            headers=headers,
            timeout=timeout,
        ) as resp:
            if (
                resp.headers.get(SERVER_HEADER) != "1"
                and resp.status_code in EDGE_STATUSES
            ):
                return resp.status_code, None
            if "application/x-ndjson" in resp.headers.get("content-type", ""):
                async for line in resp.aiter_lines():
                    if line and (frame := json.loads(line)).get("type") == "result":
                        return int(frame["status"]), dict(frame["body"])
                raise httpx.RemoteProtocolError(
                    "gateway NDJSON stream ended without result"
                )
            raw = await resp.aread()
            return resp.status_code, json.loads(raw) if raw else {}

    async def workspace_auth(self) -> dict[str, Any]:
        """Refresh only the workspace capability through the current gateway."""
        async with asyncio.timeout(30):
            status, auth = await self.post_json("/gateway/workspace-auth", {})
        if status >= 400:
            raise SandboxError(f"workspace auth refresh failed (HTTP {status})")
        if (
            not isinstance(auth, dict)
            or not auth.get("token")
            or not auth.get("gateway_url")
        ):
            raise SandboxError("workspace auth refresh returned an invalid payload")
        return auth

    async def get_bytes(
        self, path: str, *, timeout: float = 30.0
    ) -> tuple[int, bytes, str]:
        url = f"{self.gateway_url}{path}"
        headers = {"Authorization": f"Bearer {self.gateway_token}"}
        resp = await self._client.get(url, headers=headers, timeout=timeout)
        return (
            resp.status_code,
            resp.content,
            resp.headers.get("content-type", "application/json"),
        )


class HarnessSessionServer:
    """Loopback session + policy + tool execution server running inside the harness VM.

    Serves the exact HTTP surface a harness expects (`POST /v1/*`, `/tool`, `/execution`,
    `/execution/stream`, `/v1/models`, aux routes) locally on `127.0.0.1`, while delegating
    model inference and token recording to the cluster Host Gateway (`POST /gateway/turn`).
    """

    def __init__(
        self,
        session: RolloutSession,
        *,
        box_secret: str,
        gateway: GatewayClient,
        workspace: ScopedPrimeBackend | None = None,
        control_socket_path: str | None = None,
        workspace_fs: WorkspaceFSClient | None = None,
        fuse_mount: WorkspaceFuseMount | None = None,
    ) -> None:
        self.session = session
        self.box_secret = box_secret
        self.gateway = gateway
        self.workspace = workspace
        self.control_socket_path = control_socket_path
        self.workspace_fs = workspace_fs
        self.fuse_mount = fuse_mount
        self.host = "127.0.0.1"
        self.port = 0
        self.base_url = ""
        self._runner: web.AppRunner | None = None
        self._control_runner: web.AppRunner | None = None
        self._pending_outcomes: list[dict[str, Any]] = []
        self._initial_state_json = session.state_adapter.dump_python(
            session.trace.state, mode="json"
        )
        self._shutdown_event = asyncio.Event()
        self._judge_token: Any = None
        self._tool_upstreams: dict[str, str] = {}
        self._tools_flowing = asyncio.Event()
        self._tools_flowing.set()
        self._open_tool_calls = 0
        self._tools_drained = asyncio.Event()
        self._tools_drained.set()
        self._tools_reconfigured = asyncio.Event()
        self._tool_client: httpx.AsyncClient | None = None
        self._tool_client_uses: dict[httpx.AsyncClient, int] = {}

    async def start(self) -> str:
        app = web.Application(client_max_size=MAX_REQUEST_BODY)
        app.on_response_prepare.append(_mark_response)
        for dialect in DIALECTS:
            for route in dialect.routes:
                app.router.add_post(route, self._model_handler(dialect))
            for aux in dialect.aux_routes:
                app.router.add_post(aux, self._aux_handler(dialect, aux))
        app.router.add_get("/v1/models", self.handle_models)
        app.router.add_post("/tool", self.handle_tool)
        app.router.add_post("/workspace-fs", self.handle_workspace_fs)
        app.router.add_post("/execution", self.handle_execution)
        app.router.add_get("/execution/stream", self.handle_execution_stream)
        app.router.add_route("*", "/tool-vm/{name}", self.handle_tool_vm)
        app.router.add_route("*", "/tool-vm/{name}/{tail:.*}", self.handle_tool_vm)

        with contextlib.suppress(ImportError):
            from verifiers.v1.judge import _judge_gateway_proxy

            async def _proxy_judge(
                judge_cfg: Any, kwargs: dict[str, Any], name: str
            ) -> dict[str, Any]:
                payload: dict[str, Any] = {
                    "judge_config": judge_cfg.model_dump(mode="json"),
                    "name": name,
                }
                if kwargs.get("kind") == "decision":
                    payload["kind"] = "decision"
                    payload["body"] = kwargs["body"]
                else:
                    payload["kwargs"] = kwargs
                status, data = await self.gateway.post_json("/gateway/judge", payload)
                if status >= 400:
                    raise RuntimeError(
                        str(
                            data.get("error") or f"gateway judge failed (HTTP {status})"
                        )
                    )
                return data

            self._judge_token = _judge_gateway_proxy.set(_proxy_judge)

        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        site = web.TCPSite(self._runner, self.host, 0)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]
        self.base_url = f"http://{self.host}:{self.port}"

        if self.control_socket_path:
            await self._start_control_socket(self.control_socket_path)
        return self.base_url

    async def _start_control_socket(self, sock_path: str) -> None:
        path = Path(sock_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(FileNotFoundError):
            path.unlink()
        ctrl = web.Application(client_max_size=MAX_REQUEST_BODY)
        ctrl.router.add_post("/configure", self.control_configure)
        ctrl.router.add_post("/hold_tools", self.control_hold_tools)
        ctrl.router.add_post("/release_tools", self.control_release_tools)
        ctrl.router.add_post("/prepare_users", self.control_prepare_users)
        ctrl.router.add_post("/quiesce", self.control_quiesce)
        ctrl.router.add_post("/resume", self.control_resume)
        ctrl.router.add_post("/finalize", self.control_finalize)
        ctrl.router.add_post("/shutdown", self.control_shutdown)
        self._control_runner = web.AppRunner(ctrl, access_log=None)
        await self._control_runner.setup()
        site = web.UnixSite(self._control_runner, sock_path)
        await site.start()
        with contextlib.suppress(OSError):
            os.chmod(sock_path, 0o600)

    async def _release_workspace(self) -> None:
        """Reap workers before acknowledging shutdown of a borrowed workspace."""
        if self.session.released:
            return
        self.session.release()
        if self.fuse_mount is not None:
            with contextlib.suppress(Exception):
                await self.fuse_mount.unmount()
        if self.workspace_fs is not None:
            with contextlib.suppress(Exception):
                await self.workspace_fs.close_reader()
        for handler in (
            self.session.remote_tool_handler,
            self.session.execution_bridge,
        ):
            if handler is not None:
                with contextlib.suppress(Exception):
                    await handler.aclose()

    async def stop(self) -> None:
        await self._release_workspace()
        if self._judge_token is not None:
            from verifiers.v1.judge import _judge_gateway_proxy

            with contextlib.suppress(ValueError):
                _judge_gateway_proxy.reset(self._judge_token)
            self._judge_token = None
        if self._control_runner is not None:
            await self._control_runner.cleanup()
            self._control_runner = None
        if self.control_socket_path:
            with contextlib.suppress(FileNotFoundError):
                Path(self.control_socket_path).unlink()
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
        await asyncio.gather(
            *(c.aclose() for c in self._tool_client_uses), return_exceptions=True
        )
        self._tool_client_uses.clear()
        self._tool_client = None
        await self.gateway.close()

    def _authorized_bearer(self, request: web.Request) -> bool:
        token = _bearer_token(request)
        return bool(token) and token == self.box_secret

    async def _read_authorized_json(self, request: web.Request) -> dict | web.Response:
        if not self._authorized_bearer(request):
            return web.json_response({"error": "unauthorized"}, status=401)
        if self.session.released:
            return web.json_response({"error": "rollout concluded"}, status=409)
        return await _read_json_object(request)

    def _model_handler(self, dialect: Dialect):
        async def handler(request: web.Request) -> web.StreamResponse:
            try:
                return await _serve_attempt(
                    request, self.session, self.handle_model(request, dialect)
                )
            except RolloutError as error:
                self.session.abort(error)
                await self._report_stop(error=str(error))
                return _error_response(dialect, str(error), status=400)

        return handler

    def _aux_handler(self, dialect: Dialect, route: str):
        async def handler(request: web.Request) -> web.Response:
            if dialect.secret(request.headers) != self.box_secret:
                return _error_response(dialect, "unauthorized", status=401)
            raw = await request.read()
            status, body_bytes, ct = await self._forward_aux(
                route, raw, dict(request.headers)
            )
            return web.Response(
                body=body_bytes, status=status, headers={"Content-Type": ct}
            )

        return handler

    async def _forward_aux(
        self, route: str, raw: bytes, headers: dict[str, str]
    ) -> tuple[int, bytes, str]:
        url = f"{self.gateway.gateway_url}{route}"
        fwd = {
            k: v
            for k, v in headers.items()
            if k.lower() not in {"host", "content-length", "authorization", "x-api-key"}
        }
        fwd["Authorization"] = f"Bearer {self.gateway.gateway_token}"
        fwd["x-api-key"] = self.gateway.gateway_token
        resp = await self.gateway._client.post(url, content=raw, headers=fwd)
        return (
            resp.status_code,
            resp.content,
            resp.headers.get("content-type", "application/json"),
        )

    async def handle_models(self, request: web.Request) -> web.Response:
        if not any(d.secret(request.headers) == self.box_secret for d in DIALECTS):
            return web.json_response({"error": "unauthorized"}, status=401)
        status, body_bytes, ct = await self.gateway.get_bytes("/v1/models")
        return web.Response(
            body=body_bytes, status=status, headers={"Content-Type": ct}
        )

    async def handle_model(
        self, request: web.Request, dialect: Dialect
    ) -> web.StreamResponse:
        if dialect.secret(request.headers) != self.box_secret:
            return _error_response(dialect, "unauthorized", status=401)
        session = self.session
        session.adopt(asyncio.current_task())
        try:
            body = from_json(await request.read())
        except (ConnectionError, ValueError):
            return _error_response(dialect, "incomplete or invalid request", status=400)

        ctx = session.ctx
        model = ctx.model or dialect.request_model(request, body)
        if not isinstance(model, str) or not model:
            return _error_response(dialect, "model is required", status=400)
        body = dialect.apply_overrides(body, model, ctx.sampling, authoritative=True)
        streaming = dialect.streaming(body, request.path)
        started_turn = await _begin_harness_request(
            request, session, dialect, body, streaming
        )
        if isinstance(started_turn, web.StreamResponse):
            return started_turn
        attempt, model_request, acp, upstream_headers = started_turn
        assert model_request is not None

        prepared = await _prepare_request(
            session, dialect, body, model_request, report_stop=self._report_stop
        )
        if isinstance(prepared, web.Response):
            return prepared
        model_request, request_rewrites, harness_history = prepared
        pre_mediation_request = model_request
        body, policy_paths = _mediate_session_capabilities(session, dialect, body)
        if (
            request_rewrites
            or policy_paths
            or session.network_policy.network_restricted
        ):
            model_request = dialect.parse_request(body)

        local_turn = graph.prepare_turn(
            session.trace, model_request.messages, model_request.tools, dialect.name
        )

        # Piggyback prior outcomes on the next turn to save a gateway round trip.
        prev_outcomes, self._pending_outcomes = self._pending_outcomes, []
        gw_payload: dict[str, Any] = {
            "dialect": dialect.name,
            "streaming": streaming,
            "body": body,
            "policy_paths": policy_paths,
            "upstream_headers": upstream_headers,
            "request_rewrites": [
                rec.model_dump(mode="json") for _, rec in request_rewrites
            ],
            "prev_outcomes": prev_outcomes,
            "needs_raw": bool(session.response_interceptors or session.response_stops),
        }
        if acp is not None:
            gw_payload["acp"] = acp.model_dump(mode="json")

        try:
            status, gw_resp = await self.gateway.post_json(
                "/gateway/turn", gw_payload, idempotency_key=uuid.uuid4().hex
            )
        except Exception as error:  # noqa: BLE001
            local_turn.abandon()
            self._pending_outcomes = prev_outcomes + self._pending_outcomes
            return _error_response(dialect, str(error), status=502)

        if status >= 400:
            local_turn.abandon()
            self._pending_outcomes = prev_outcomes + self._pending_outcomes
            return _error_response(
                dialect,
                str(gw_resp.get("error") or f"gateway HTTP {status}"),
                status=status,
            )

        call_response = Response.model_validate(gw_resp["response"])
        events = (
            base64.b64decode(gw_resp["events"])
            if gw_resp.get("events") is not None
            else None
        )
        metrics_before = dict(session.trace.metrics)
        (
            call_response,
            events,
            response_rewrites,
            resp_stopped,
        ) = await _rewrite_response(session, dialect, call_response, events)

        with session.committing():
            node = local_turn.commit(call_response)
            session.commit_rewrites(
                local_turn,
                session.trace.nodes[node].parent,
                request_rewrites,
                response_rewrites,
                node,
                pre_request=pre_mediation_request,
            )
            if gw_resp.get("call"):
                call_obj = ModelCall.model_validate(gw_resp["call"])
                session.trace.calls.append(call_obj)
                if session.limits.turn_capped(call_obj):
                    session.trace.stop("max_turn_tokens")
            req_rewrites_before_gate = len(session.trace.request_rewrites)
            if resp_stopped is None:
                resp_stopped = await session.gate_tool_calls(
                    node,
                    dialect.name,
                    harness_history,
                    codex_thread_id=(
                        request.headers.get("thread-id")
                        or request.headers.get("thread_id")
                    ),
                )

            gate_rewrites = session.trace.request_rewrites[req_rewrites_before_gate:]
            new_metrics = {
                k: v
                for k, v in session.trace.metrics.items()
                if v is not None and metrics_before.get(k) != v
            }
            host_node = int(gw_resp["node"])
            outcome: dict[str, Any] = {
                "node": host_node,
                "outcome_id": uuid.uuid4().hex,
            }
            if response_rewrites:
                outcome["response_rewrites"] = [
                    r.model_dump(mode="json") for r in response_rewrites
                ]
                outcome["rewritten_message"] = call_response.message.model_dump(
                    mode="json"
                )
            if gate_rewrites:
                outcome["request_rewrites"] = [
                    r.model_dump(mode="json") for r in gate_rewrites
                ]
            if new_metrics:
                outcome["metrics"] = new_metrics
            if resp_stopped is not None:
                stop_name, stop_info = resp_stopped
                session.trace.stop(stop_name, info=stop_info)
                outcome["stop"] = {"condition": stop_name, "info": stop_info}
            if len(outcome) > 2:
                self._pending_outcomes.append(outcome)
            if resp_stopped is None:
                reply = _serve_completion(dialect, call_response, streaming, events)
                attempt.request.node = node
                attempt.request.response = _capture_response(reply)
                attempt.request.completed_at = time.monotonic()

        # Do not hold the commit open across a gateway wait. A snapshot holds the
        # gateway while waiting for local commits and collects the same outcome.
        if resp_stopped is not None:
            status, _ = await self.gateway.post_json(
                f"/gateway/turn/{host_node}/outcome", outcome
            )
            if status < 400 and outcome in self._pending_outcomes:
                self._pending_outcomes.remove(outcome)
            await session.flowing.wait()
            return _error_response(
                dialect, f"rollout stopped: {resp_stopped[0]}", status=400
            )

        await session.flowing.wait()
        attempt.request.sent = True
        attempt.request.completed_at = time.monotonic()
        return reply

    async def _report_stop(self, **payload: Any) -> None:
        with contextlib.suppress(Exception):
            await self.gateway.post_json("/gateway/stop", payload)

    async def handle_tool(self, request: web.Request) -> web.Response:
        """Local `/tool`: policy gate + direct workspace execution (0 tunnel hops)."""
        body = await self._read_authorized_json(request)
        if isinstance(body, web.Response):
            return body
        return await _handle_tool_request(
            self.session,
            body,
            workspace_root=(
                self.fuse_mount.mountpoint
                if self.fuse_mount is not None
                else self.session.workspace_root
            ),
            on_result=(
                self.fuse_mount.invalidate_cache
                if self.fuse_mount is not None
                else None
            ),
        )

    async def handle_workspace_fs(self, request: web.Request) -> web.Response:
        """Local `/workspace-fs`: serve POSIX workspace FS ops for the FUSE subprocess (0 host hops)."""
        body = await self._read_authorized_json(request)
        if isinstance(body, web.Response):
            return body
        fs = self.workspace_fs
        if fs is None:
            return web.json_response(
                {"ok": False, "error": "workspace_fs unavailable"}, status=409
            )
        op = str(body.get("op", ""))
        path = str(body.get("path", ""))
        kwargs = {k: v for k, v in body.items() if k not in ("op", "path")}
        # Enter the same barrier as tool calls. Quiesce must drain replies from
        # the workspace worker before it can detach the stdout reader.
        while not self.session.flowing.is_set():
            await self.session.flowing.wait()
        t0 = time.perf_counter()
        try:
            with self.session.committing():
                res = await fs.call(op, path, **kwargs)
            return web.json_response({"ok": True, **res})
        except OSError as exc:
            return web.json_response(
                {"ok": False, "errno": exc.errno or 5, "error": str(exc)}
            )
        except Exception as exc:  # noqa: BLE001
            return web.json_response({"ok": False, "errno": 5, "error": str(exc)})
        finally:
            if self.fuse_mount is not None and hasattr(self.fuse_mount, "record_op"):
                self.fuse_mount.record_op(op, time.perf_counter() - t0)

    async def handle_execution(self, request: web.Request) -> web.Response:
        """Local `/execution`: registered workspace worker control (0 tunnel hops)."""
        body = await self._read_authorized_json(request)
        if isinstance(body, web.Response):
            return body
        return await _handle_execution_request(request, self.session, body)

    async def handle_execution_stream(self, request: web.Request) -> web.StreamResponse:
        """Local `/execution/stream`: binary-framed workspace stdout/stderr (0 tunnel hops)."""
        if not self._authorized_bearer(request):
            return web.json_response({"error": "unauthorized"}, status=401)
        return await _stream_execution_response(request, self.session)

    async def handle_tool_vm(self, request: web.Request) -> web.StreamResponse:
        """Proxy MCP traffic to a tool server VM on the private LAN, holding new
        requests and draining `tools/call` RPCs across memory snapshots."""
        name = request.match_info["name"]
        tail = request.match_info.get("tail", "")
        path = f"/{tail}" if tail else ""
        query = (
            f"?{request.rel_url.raw_query_string}"
            if request.rel_url.raw_query_string
            else ""
        )
        try:
            body = await request.read()
        except ConnectionError:
            return web.json_response({"error": "incomplete request"}, status=400)
        return await _while_connected(
            request, self._forward_tool_vm(request, name, f"{path}{query}", body)
        )

    @contextlib.asynccontextmanager
    async def _tool_request(self, is_call: bool) -> AsyncIterator[httpx.AsyncClient]:
        """Keep the selected pool alive through the last byte of a stream."""
        if self._tool_client is None:
            self._tool_client = httpx.AsyncClient(
                timeout=httpx.Timeout(None, connect=10.0),
                limits=httpx.Limits(max_connections=None, max_keepalive_connections=16),
                trust_env=False,
            )
            self._tool_client_uses[self._tool_client] = 0
        client = self._tool_client
        self._tool_client_uses[client] += 1
        if is_call:
            self._open_tool_calls += 1
            self._tools_drained.clear()
        try:
            yield client
        finally:
            if is_call:
                self._open_tool_calls -= 1
                if not self._open_tool_calls:
                    self._tools_drained.set()
            self._tool_client_uses[client] -= 1
            if client is not self._tool_client and not self._tool_client_uses[client]:
                del self._tool_client_uses[client]
                await run_shielded(client.aclose())

    async def _rotate_tool_client(self) -> None:
        client, self._tool_client = self._tool_client, None
        if client is not None and not self._tool_client_uses[client]:
            del self._tool_client_uses[client]
            await client.aclose()

    async def _forward_tool_vm(
        self, request: web.Request, name: str, suffix: str, body: bytes
    ) -> web.StreamResponse:
        headers = _mcp_headers(request)
        is_call = _is_mcp_tool_call(request.method, body)
        delay = 0.25
        deadline: float | None = None
        stale_retried = False
        while True:
            while not self._tools_flowing.is_set():
                await self._tools_flowing.wait()
            reconfig = self._tools_reconfigured
            if name not in self._tool_upstreams:
                await reconfig.wait()
                continue
            # Use only this request's headers, never cookies stored for another VM.
            req = httpx.Request(
                request.method,
                self._tool_upstreams[name] + suffix,
                headers=headers,
                content=body,
            )
            async with self._tool_request(is_call) as client:
                try:
                    response = await client.send(req, stream=True)
                except (httpx.ConnectError, httpx.ConnectTimeout) as error:
                    now = time.monotonic()
                    if deadline is None:
                        deadline = now + TOOL_CONNECT_RETRY_SECONDS
                    if now >= deadline:
                        return web.json_response(
                            {"error": f"tool VM {name!r} unreachable: {error}"},
                            status=502,
                        )
                except httpx.TransportError as error:
                    # Once sent, a tools/call could have side effects. Never replay it.
                    if (
                        not is_call
                        and not stale_retried
                        and isinstance(
                            error,
                            (
                                httpx.RemoteProtocolError,
                                httpx.ReadError,
                                httpx.WriteError,
                            ),
                        )
                    ):
                        stale_retried = True
                        continue
                    return web.json_response(
                        {"error": f"tool VM {name!r} error: {error}"},
                        status=504
                        if isinstance(error, httpx.TimeoutException)
                        else 502,
                    )
                else:
                    return await _stream_mcp_response(request, response)
            await _wait_for_event(reconfig, delay)
            delay = min(delay * 2, GATEWAY_BACKOFF_CAP)

    # --- Host-to-Session control socket handlers -------------------------------

    async def control_configure(self, request: web.Request) -> web.Response:
        body = await request.json()
        if (
            body.get("gateway_url")
            or body.get("gateway_token")
            or body.get("abort_inflight")
        ):
            await self.gateway.configure(
                gateway_url=body.get("gateway_url"),
                gateway_token=body.get("gateway_token"),
                abort_inflight=bool(body.get("abort_inflight")),
            )
        if workers := body.get("workers"):
            bridge = self.session.execution_bridge
            if bridge is None:
                return web.json_response({"error": "execution unavailable"}, status=409)
            for name, (argv, env) in workers.items():
                bridge.register(name, argv, env)
        if upstreams := body.get("upstreams"):
            self._tool_upstreams.update(
                {name: url.rstrip("/") for name, url in upstreams.items()}
            )
            await self._rotate_tool_client()
            self._tools_reconfigured.set()
            self._tools_reconfigured = asyncio.Event()
        if (ws_auth := body.get("workspace_auth")) and self.workspace is not None:
            self.workspace.restore_auth(ws_auth)
        if (roots := body.get("allowed_tool_roots")) is not None:
            self.session.allowed_tool_roots = tuple(str(r) for r in roots)
        return web.json_response({"ok": True})

    async def control_hold_tools(self, request: web.Request) -> web.Response:
        body = await request.json()
        self._tools_flowing.clear()
        drained = await _wait_for_event(
            self._tools_drained, float(body.get("timeout", 0))
        )
        return web.json_response({"drained": drained})

    async def control_release_tools(self, request: web.Request) -> web.Response:
        del request
        self._tools_flowing.set()
        return web.json_response({"ok": True})

    async def control_shutdown(self, request: web.Request) -> web.Response:
        del request
        await self._release_workspace()
        self._shutdown_event.set()
        return web.json_response({"ok": True})

    async def control_prepare_users(self, request: web.Request) -> web.Response:
        from verifiers.v1.types import Request

        body = await request.json()
        msgs = _MESSAGES_ADAPTER.validate_python(body.get("messages") or [])
        prepared, records = await self.session.prepare_users(Request(messages=msgs))
        return web.json_response(
            {
                "messages": [m.model_dump(mode="json") for m in prepared.messages],
                "rewrites": [r.model_dump(mode="json") for r in records],
                "stopped": self.session.trace.stop_condition,
            }
        )

    def _snapshot_state(self) -> dict[str, Any]:
        state_json = self.session.state_adapter.dump_python(
            self.session.trace.state, mode="json"
        )
        dirty = state_json != self._initial_state_json
        self._initial_state_json = state_json
        outcomes, self._pending_outcomes = self._pending_outcomes, []
        return {"state": state_json, "state_dirty": dirty, "pending_outcomes": outcomes}

    async def control_quiesce(self, request: web.Request) -> web.Response:
        del request
        session = self.session
        session.hold()
        while not session.settled.is_set():
            await session.settled.wait()
        if self.workspace_fs is not None:
            await self.workspace_fs.close_reader()
        if session.execution_bridge is not None:
            await session.execution_bridge.detach_streams()
        if self.fuse_mount is not None:
            await self.fuse_mount.pause()
        if self.workspace is not None:
            self.workspace.pause()
        return web.json_response({"settled": True, **self._snapshot_state()})

    async def control_resume(self, request: web.Request) -> web.Response:
        del request
        session = self.session
        if self.workspace is not None:
            self.workspace.resume()
        await self._rotate_tool_client()
        if session.execution_bridge is not None:
            try:
                await session.execution_bridge.reattach()
            except Exception as error:  # noqa: BLE001 - reported to the host
                # Keep replies held. The host retries both restored and in-place resumes.
                return web.json_response(
                    {"error": f"worker reattach failed: {error}"}, status=503
                )
        if self.fuse_mount is not None:
            await self.fuse_mount.resume()
        session.resume()
        return web.json_response({"ok": True})

    async def control_finalize(self, request: web.Request) -> web.Response:
        del request
        session = self.session
        info = dict(session.trace.info)
        if self.fuse_mount is not None and hasattr(self.fuse_mount, "snapshot_stats"):
            info["fuse_stats"] = self.fuse_mount.snapshot_stats()
        if self.workspace is not None:
            info["workspace_direct_lan"] = self.workspace.direct_lan_active()
        return web.json_response(
            {
                **self._snapshot_state(),
                "info": info,
                "stop_condition": session.trace.stop_condition,
                "stop_info": session.trace.stop_info,
                "error": (
                    {
                        "type": type(session.error).__name__,
                        "message": str(session.error),
                    }
                    if session.error is not None
                    else None
                ),
            }
        )


def _import_symbol(ref: str) -> Any:
    import importlib

    mod_name, _, qualname = ref.partition(":")
    if not mod_name or not qualname:
        raise ValueError(f"invalid symbol reference {ref!r}")
    obj: Any = importlib.import_module(mod_name)
    for attr in qualname.split("."):
        obj = getattr(obj, attr)
    return obj


async def _build_daemon_session(
    boot: dict[str, Any], gateway: GatewayClient
) -> tuple[RolloutSession, ScopedPrimeBackend, WorkspaceFSClient | None]:
    """Reconstruct `RolloutSession` + `ScopedPrimeBackend` inside the harness VM."""
    from verifiers.v1.clients import ModelContext, ModelRoute
    from verifiers.v1.configs.agent import AgentConfig
    from verifiers.v1.configs.client import EvalClientConfig
    from verifiers.v1.configs.runtime import NetworkPolicyConfig
    from verifiers.v1.configs.sampling import SamplingConfig
    from verifiers.v1.runtimes.backends.scoped_prime import ScopedPrimeBackend
    from verifiers.v1.runtimes.execution import ExecutionConnection
    from verifiers.v1.session import RolloutLimits
    from verifiers.v1.state import state_cls
    from verifiers.v1.task import Task, TaskData
    from verifiers.v1.trace import AgentInfo, Trace, TraceTask

    ws_info = boot["workspace"]
    workspace_id = str(ws_info["sandbox_id"])
    ws_backend = ScopedPrimeBackend(
        workspace_id,
        workdir=str(ws_info.get("workdir") or "/app"),
        user=ws_info.get("user"),
        fetcher=gateway.workspace_auth,
        initial_auth=boot.get("workspace_auth"),
        direct_lan=bool(ws_info.get("direct_lan", True)),
    )
    await ws_backend.start()
    ws_runtime = ws_backend.bind(env=ws_info.get("env") or {})
    if ws_info.get("user") is not None:
        ws_runtime = ws_runtime.with_user(ws_info["user"], ws_info.get("home"))

    bridge = ExecutionConnection(ws_runtime)
    for name, (argv, env) in boot["workers"].items():
        bridge.register(name, argv, env)

    # Reconstruct Harness directly by class reference (avoids importing unrelated
    # scoring/loader deps like math_verify inside the harness VM). For custom
    # harnesses defined inside test files that aren't importable inside the sandbox,
    # fall back cleanly to a lightweight default harness stub (no remote_tools).
    harness_cfg_data = boot["harness_config"]
    harness: Any = None
    if harness_cls_ref := boot.get("harness_cls"):
        try:
            harness_cls = _import_symbol(harness_cls_ref)
            harness_cfg_cls = _import_symbol(boot["harness_config_cls"])
            harness = harness_cls(harness_cfg_cls.model_validate(harness_cfg_data))
        except Exception as exc:  # noqa: BLE001 - custom test harness not packaged
            logger.debug(
                "Custom harness %s unavailable in harness VM (%s); using stub",
                harness_cls_ref,
                exc,
            )

    # Reconstruct Task + hooks (only when the task defines @intercept or @stop hooks,
    # or custom State; otherwise a plain Task(TaskData) suffices).
    task_ref = boot.get("task_cls")
    if task_ref:
        task_cls = _import_symbol(task_ref)
        data_cls = _import_symbol(boot["task_data_cls"])
        cfg_cls = _import_symbol(boot["task_config_cls"])
        task_data = data_cls.model_validate(boot["task_data"])
        task_cfg = cfg_cls.model_validate(boot.get("task_config") or {})
        task = task_cls(task_data, task_cfg)
    else:
        task = Task(TaskData.model_validate(boot["task_data"]))

    route_info = boot["route"]
    sampling = SamplingConfig.model_validate(route_info.get("sampling") or {})
    model_route = ModelRoute(
        ModelContext(
            model=str(route_info.get("model") or ""),
            client=EvalClientConfig(base_url=gateway.gateway_url),
            sampling=sampling,
        )
    )
    limits = RolloutLimits(**(boot.get("limits") or {}))
    network_policy = NetworkPolicyConfig.model_validate(
        boot.get("network_policy") or {}
    )
    agent_cfg = AgentConfig(model=str(route_info.get("model") or "model"))
    trace = Trace(
        id=str(boot["trace_id"]),
        task=TraceTask.from_task(task),
        state=state_cls(type(task))(),
        agent=AgentInfo(config=agent_cfg),
    )
    if harness is not None:
        trace._replay_view = harness.replay_view
    if boot.get("state") is not None:
        trace.state = TypeAdapter(type(trace.state)).validate_python(boot["state"])

    remote_tool_handler = (
        await harness.remote_tools(ws_runtime, task.data)
        if harness is not None
        else None
    )

    mountpoint = str(ws_info.get("workdir") or "/app")
    want_fuse = bool(boot.get("fuse_workspace")) and mountpoint != "/"
    from verifiers.v1.runtimes.fuse_mount import WorkspaceFSClient

    workspace_fs = (
        WorkspaceFSClient(ws_runtime, mountpoint, bridge=bridge) if want_fuse else None
    )
    session = RolloutSession(
        route=model_route,
        trace=trace,
        network_policy=network_policy,
        limits=limits,
        gates_tools=bool(boot.get("harness_supports_tool_interception")),
        codex_version=boot.get("codex_version"),
        remote_tool_handler=remote_tool_handler,
        execution_bridge=bridge,
        workspace_root=mountpoint if want_fuse else None,
    )
    session.bind_hooks(task, harness)
    return session, ws_backend, workspace_fs


async def _run_daemon(config_path: str, ready_path: str, pid_path: str) -> None:
    import signal

    cfg_file = Path(config_path)
    boot = json.loads(cfg_file.read_text())
    with contextlib.suppress(OSError):
        cfg_file.unlink()
    gateway = GatewayClient(boot["gateway_url"], boot["gateway_token"])
    session, ws_backend, workspace_fs = await _build_daemon_session(boot, gateway)

    server = HarnessSessionServer(
        session,
        box_secret=str(boot["box_secret"]),
        gateway=gateway,
        workspace=ws_backend,
        control_socket_path=str(boot["control_socket"]),
        workspace_fs=workspace_fs,
    )
    async with contextlib.AsyncExitStack() as stack:
        stack.push_async_callback(ws_backend.teardown)
        stack.push_async_callback(server.stop)
        await server.start()
        if workspace_fs is not None and session.workspace_root:
            from verifiers.v1.runtimes.fuse_mount import WorkspaceFuseMount

            server.fuse_mount = WorkspaceFuseMount(
                remote_root=session.workspace_root,
                mountpoint=session.workspace_root,
                url=f"{server.base_url}/workspace-fs",
                secret=server.box_secret,
            )
            await server.fuse_mount.mount()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            with contextlib.suppress(NotImplementedError):
                loop.add_signal_handler(sig, server._shutdown_event.set)

        Path(pid_path).write_text(str(os.getpid()))
        ready_tmp = Path(f"{ready_path}.tmp")
        ready_tmp.write_text(
            json.dumps(
                {"port": server.port, "fuse_mounted": server.fuse_mount is not None}
            )
        )
        ready_tmp.replace(ready_path)
        await server._shutdown_event.wait()


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Run the harness-side split InterceptionServer daemon."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--ready", required=True)
    parser.add_argument("--pid", required=True)
    args = parser.parse_args()
    asyncio.run(_run_daemon(args.config, args.ready, args.pid))


if __name__ == "__main__":
    main()


__all__ = [
    "GatewayClient",
    "HarnessSessionServer",
]
