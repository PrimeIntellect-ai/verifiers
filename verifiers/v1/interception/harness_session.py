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
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx
from aiohttp import web
from pydantic import TypeAdapter
from pydantic_core import from_json

from verifiers.v1 import graph
from verifiers.v1.dialects import DIALECTS, Dialect
from verifiers.v1.dialects.base import PROVIDER_CAPABILITY_POLICY_CODE
from verifiers.v1.dialects.chat import ChatDialect
from verifiers.v1.errors import RolloutError, TaskError
from verifiers.v1.interception.server import (
    IDEMPOTENCY_KEY_HEADER,
    MAX_REQUEST_BODY,
    SERVER_HEADER,
    _error_response,
    _mark_response,
)
from verifiers.v1.semantic import extract_acp_info
from verifiers.v1.session import RolloutSession
from verifiers.v1.trace import ModelCall
from verifiers.v1.types import Message, Response, ToolMessage
from verifiers.v1.utils.logging import clip, get_logger

logger = get_logger(__name__)

GATEWAY_RETRY_SECONDS = 5 * 60
GATEWAY_BACKOFF_INITIAL = 0.5
GATEWAY_BACKOFF_CAP = 10.0
EDGE_STATUSES = frozenset({404, 502, 503, 504})

_MESSAGES_ADAPTER = TypeAdapter(list[Message])


class GatewayClient:
    """HTTP client from the harness sandbox to the cluster Host Gateway.

    Implements the same Prime Tunnel resilience as `relay/server.py`:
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
        backoff_initial: float = GATEWAY_BACKOFF_INITIAL,
        backoff_cap: float = GATEWAY_BACKOFF_CAP,
    ) -> None:
        self.gateway_url = gateway_url.rstrip("/")
        self.gateway_token = gateway_token
        self.retry_seconds = retry_seconds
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
        failing_since: float | None = None
        delay = self.backoff_initial
        while True:
            url = f"{self.gateway_url}{path}"
            headers = {
                "Authorization": f"Bearer {self.gateway_token}",
                "Content-Type": "application/json",
            }
            if idempotency_key:
                headers[IDEMPOTENCY_KEY_HEADER] = idempotency_key
            reconfig = self._reconfigured

            async def attempt(
                target_url: str = url, target_headers: dict[str, str] = headers
            ) -> tuple[int, dict[str, Any], bool]:
                async with self._client.stream(
                    "POST",
                    target_url,
                    json=payload,
                    headers=target_headers,
                    timeout=timeout,
                ) as resp:
                    from_server = resp.headers.get(SERVER_HEADER) == "1"
                    if not from_server and resp.status_code in EDGE_STATUSES:
                        return resp.status_code, {}, False
                    ct = resp.headers.get("content-type", "")
                    if "application/x-ndjson" in ct:
                        async for line in resp.aiter_lines():
                            if not line:
                                continue
                            frame = json.loads(line)
                            if frame.get("type") == "keepalive":
                                continue
                            if frame.get("type") == "result":
                                return int(frame["status"]), dict(frame["body"]), True
                        raise httpx.RemoteProtocolError(
                            "gateway NDJSON stream ended without result"
                        )
                    raw = await resp.aread()
                    data = json.loads(raw) if raw else {}
                    return resp.status_code, data, True

            task = asyncio.create_task(attempt())
            self._inflight.add(task)
            try:
                status, data, ok = await task
                if ok:
                    return status, data
                reason = f"tunnel edge answered {status}"
            except asyncio.CancelledError:
                if reconfig.is_set():
                    # Reconfigured mid-flight (tunnel failover or restore): retry immediately.
                    failing_since = None
                    delay = self.backoff_initial
                    continue
                raise
            except (httpx.TransportError, json.JSONDecodeError) as err:
                reason = f"{type(err).__name__}: {err}"
            finally:
                self._inflight.discard(task)

            now = time.monotonic()
            if failing_since is None:
                failing_since = now
            if now - failing_since >= self.retry_seconds:
                raise ConnectionError(
                    f"host gateway unreachable for {self.retry_seconds:g}s: {reason}"
                )
            logger.warning(
                "Host gateway %s unreachable (%s); retrying in %.1fs",
                self.gateway_url,
                reason,
                delay,
            )
            wait_reconfig = asyncio.create_task(reconfig.wait())
            try:
                await asyncio.wait({wait_reconfig}, timeout=delay)
            finally:
                wait_reconfig.cancel()
            delay = min(delay * 2, self.backoff_cap)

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
        on_workspace_auth_update: Callable[[dict[str, Any]], Awaitable[None]]
        | None = None,
        control_socket_path: str | None = None,
        fuse_mount: Any = None,
    ) -> None:
        self.session = session
        self.box_secret = box_secret
        self.gateway = gateway
        self._on_workspace_auth_update = on_workspace_auth_update
        self.control_socket_path = control_socket_path
        self.fuse_mount = fuse_mount
        self.host = "127.0.0.1"
        self.port = 0
        self.base_url = ""
        self._runner: web.AppRunner | None = None
        self._control_runner: web.AppRunner | None = None
        self._pending_outcomes: list[dict[str, Any]] = []
        self._state_dirty: bool = False
        self._shutdown_event = asyncio.Event()
        self._judge_token: Any = None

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
        app.router.add_post("/execution", self.handle_execution)
        app.router.add_get("/execution/stream", self.handle_execution_stream)
        app.router.add_get("/state", self.handle_state_get)
        app.router.add_put("/state", self.handle_state_put)
        app.router.add_route("*", "/mcp/{capability}", self.handle_mcp_proxy)

        with contextlib.suppress(ImportError):
            from verifiers.v1.judge import _judge_gateway_proxy

            async def _proxy_judge(
                judge_cfg: Any, kwargs: dict[str, Any], name: str
            ) -> dict[str, Any]:
                status, data = await self.gateway.post_json(
                    "/gateway/judge",
                    {
                        "judge_config": judge_cfg.model_dump(mode="json"),
                        "kwargs": kwargs,
                        "name": name,
                    },
                )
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
        ctrl.router.add_post("/register_worker", self.control_register_worker)
        ctrl.router.add_post("/prepare_users", self.control_prepare_users)
        ctrl.router.add_post("/quiesce", self.control_quiesce)
        ctrl.router.add_post("/resume", self.control_resume)
        ctrl.router.add_post("/finalize", self.control_finalize)
        ctrl.router.add_post("/abandon", self.control_abandon)
        ctrl.router.add_post("/shutdown", self.control_shutdown)
        self._control_runner = web.AppRunner(ctrl, access_log=None)
        await self._control_runner.setup()
        site = web.UnixSite(self._control_runner, sock_path)
        await site.start()
        with contextlib.suppress(OSError):
            os.chmod(sock_path, 0o600)

    async def stop(self) -> None:
        self.session.release()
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
        await self.gateway.close()

    def _authorized_bearer(self, request: web.Request) -> bool:
        auth_headers = request.headers.getall("Authorization", [])
        raw = auth_headers[0] if len(auth_headers) == 1 else ""
        token = raw.removeprefix("Bearer ") if raw.startswith("Bearer ") else ""
        return bool(token) and token == self.box_secret

    def _model_handler(self, dialect: Dialect):
        async def handler(request: web.Request) -> web.StreamResponse:
            with self.session.waits():
                return await self.handle_model(request, dialect)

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
            raw = await request.read()
            body = from_json(raw)
        except (ConnectionError, ValueError):
            return _error_response(dialect, "incomplete or invalid request", status=400)

        ctx = session.ctx
        model = ctx.model or dialect.request_model(request, body)
        if not isinstance(model, str) or not model:
            return _error_response(dialect, "model is required", status=400)
        body = dialect.apply_overrides(body, model, ctx.sampling, authoritative=True)
        streaming = dialect.streaming(body, request.path)
        try:
            acp, upstream_headers = extract_acp_info(request.headers)
        except ValueError as error:
            return _error_response(dialect, str(error), status=400)

        idempotency_key = (
            request.headers.get(IDEMPOTENCY_KEY_HEADER) or uuid.uuid4().hex
        )
        upstream_headers = {
            k: v
            for k, v in upstream_headers.items()
            if k.lower() != IDEMPOTENCY_KEY_HEADER.lower()
        }

        try:
            if isinstance(dialect, ChatDialect) and isinstance(
                body.get("messages"), list
            ):
                model_request = dialect.parse_request(body, session.last_request)
                session.last_request = (
                    [dict(m) if isinstance(m, dict) else m for m in body["messages"]],
                    list(model_request.messages),
                )
            else:
                model_request = dialect.parse_request(body)
        except ValueError as error:
            await session.flowing.wait()
            return _error_response(dialect, str(error), status=400)

        if session.released:
            return _error_response(dialect, "rollout concluded", status=409)
        if session.stopped:
            await session.flowing.wait()
            return _error_response(
                dialect, f"rollout stopped: {session.trace.stop_condition}", status=400
            )

        # 1. Local pre-turn limits, @vf.stop(Trace), @vf.intercept(Request), @vf.stop(Request)
        try:
            refused = await session.refused()
            if refused is not None:
                await session.flowing.wait()
                await self._report_stop(refused, {})
                return _error_response(
                    dialect, f"rollout stopped: {refused}", status=400
                )
            original_request = model_request
            harness_history = original_request.messages
            model_request, request_rewrites, stopped = await session.rewrite_request(
                model_request, dialect=dialect.name
            )
            if stopped is None and model_request != original_request:
                dialect.rewrite_request(body, original_request, model_request)
                harness_history = [
                    after if isinstance(after, ToolMessage) else before
                    for before, after in zip(
                        original_request.messages, model_request.messages, strict=True
                    )
                ]
        except RolloutError as error:
            session.abort(error)
            return _error_response(dialect, str(error), status=400)
        except Exception as error:  # noqa: BLE001
            session.abort(
                TaskError(
                    f"model boundary hook failed: {type(error).__name__}: {error}"
                )
            )
            return _error_response(dialect, str(error), status=400)

        if stopped is not None:
            await session.flowing.wait()
            stop_name, stop_info = stopped
            turn = graph.prepare_turn(
                session.trace, model_request.messages, model_request.tools, dialect.name
            )
            session.commit_rewrites(turn, turn.commit_prompt(), request_rewrites)
            session.trace.stop(stop_name, info=stop_info)
            await self._report_stop(
                stop_name,
                stop_info,
                prompt=model_request.messages,
                tools=model_request.tools or [],
                dialect=dialect.name,
                request_rewrites=[
                    r.model_dump(mode="json") for _, r in request_rewrites
                ],
            )
            return _error_response(dialect, f"rollout stopped: {stop_name}", status=400)

        # 2. Local network-policy capability mediation
        policy = (
            session.network_policy_source()
            if session.network_policy_source is not None
            else session.network_policy
        )
        policy_paths: list[str] = []
        if policy.network_restricted:
            body, caps = dialect.mediate_external_capabilities(body, policy)
            policy_paths = list(dict.fromkeys(caps))
            model_request = dialect.parse_request(body)

        pre_mediation_request = model_request
        local_turn = graph.prepare_turn(
            session.trace, model_request.messages, model_request.tools, dialect.name
        )

        # 3. Single RPC to cluster Host Gateway (`POST /gateway/turn`)
        prev_outcomes = list(self._pending_outcomes)
        self._pending_outcomes.clear()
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
        }
        if acp is not None:
            gw_payload["acp"] = acp.model_dump(mode="json")

        try:
            status, gw_resp = await self.gateway.post_json(
                "/gateway/turn", gw_payload, idempotency_key=idempotency_key
            )
        except Exception as error:  # noqa: BLE001
            local_turn.abandon()
            self._pending_outcomes = prev_outcomes + self._pending_outcomes
            return _error_response(dialect, str(error), status=502)

        if status >= 400:
            local_turn.abandon()
            return _error_response(
                dialect,
                str(gw_resp.get("error") or f"gateway HTTP {status}"),
                status=status,
            )

        # 4. Reconstruct response, run local @intercept/@stop(Response) + gate_tool_calls
        call_response = Response.model_validate(gw_resp["response"])
        wire = gw_resp["wire"]
        wire_body = base64.b64decode(wire["body_b64"])
        wire_ct = wire["content_type"]
        if not wire["is_sse"]:
            with contextlib.suppress(ValueError):
                call_response.raw = from_json(wire_body)
        elif gw_resp.get("raw") is not None:
            call_response.raw = gw_resp["raw"]

        response_rewrites = []
        resp_stopped = None
        metrics_before = dict(session.trace.metrics)
        if session.response_interceptors or session.response_stops:
            (
                call_response,
                response_rewrites,
                resp_stopped,
            ) = await session.rewrite_response(call_response)
            if response_rewrites and call_response.raw is not None:
                dialect.rewrite_response(
                    call_response.raw, call_response.message.content or ""
                )
                wire_body = json.dumps(call_response.raw).encode()
                wire_ct = "application/json"
                if streaming:
                    wire_body = b"".join(dialect.stream_events(call_response.raw))
                    wire_ct = "text/event-stream"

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
                    node, dialect.name, harness_history
                )

            gate_rewrites = session.trace.request_rewrites[req_rewrites_before_gate:]
            new_metrics = {
                k: v
                for k, v in session.trace.metrics.items()
                if v is not None and metrics_before.get(k) != v
            }
            host_node = int(gw_resp["node"])
            outcome: dict[str, Any] = {"node": host_node}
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
                await self.gateway.post_json(
                    f"/gateway/turn/{host_node}/outcome", outcome
                )
                await session.flowing.wait()
                return _error_response(
                    dialect, f"rollout stopped: {stop_name}", status=400
                )
            if len(outcome) > 1:
                self._pending_outcomes.append(outcome)

        await session.flowing.wait()
        return web.Response(
            body=wire_body, status=200, headers={"Content-Type": wire_ct}
        )

    async def _report_stop(
        self,
        condition: str,
        info: dict[str, Any],
        *,
        prompt: list[Message] | None = None,
        tools: list[Any] = (),
        dialect: str | None = None,
        request_rewrites: list[dict[str, Any]] = (),
    ) -> None:
        payload: dict[str, Any] = {
            "condition": condition,
            "info": info,
            "dialect": dialect,
            "request_rewrites": list(request_rewrites),
        }
        if prompt is not None:
            payload["prompt"] = [m.model_dump(mode="json") for m in prompt]
            payload["tools"] = [t.model_dump(mode="json") for t in tools]
        with contextlib.suppress(Exception):
            await self.gateway.post_json("/gateway/stop", payload)

    async def handle_tool(self, request: web.Request) -> web.Response:
        """Local `/tool`: policy gate + direct workspace execution (0 tunnel hops)."""
        if not self._authorized_bearer(request):
            return web.json_response({"error": "unauthorized"}, status=401)
        session = self.session
        if session.released:
            return web.json_response({"error": "rollout concluded"}, status=409)
        try:
            body = from_json(await request.read())
        except (ConnectionError, ValueError):
            return web.json_response(
                {"error": "incomplete or invalid request"}, status=400
            )
        if not isinstance(body, dict):
            return web.json_response({"error": "expected an object"}, status=400)
        with session.waits():
            await session.flowing.wait()
            try:
                with session.committing():
                    verdict = await session.decide_tool(
                        str(body.get("tool_call_id", "")),
                        body.get("name"),
                        body.get("arguments"),
                    )
            except RolloutError as error:
                session.error = error
                await session.flowing.wait()
                return web.json_response({"error": str(error)}, status=400)
            # Guard harness-local file tools against path escapes outside the
            # mounted workspace (prevents reading Harness VM secrets like /proc or /tmp).
            if self.fuse_mount is not None and verdict.get("action") == "allow":
                from verifiers.v1.harnesses.utils.remote_shell import (
                    validate_workspace_tool_paths,
                )

                deny_reason = validate_workspace_tool_paths(
                    body.get("arguments"), self.fuse_mount.mountpoint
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
            # Invalidate the FUSE metadata cache after any remote workspace tool
            # (e.g. Bash) finishes so subsequent native Read/Edit/Glob/Grep calls
            # immediately observe files created or modified by the command.
            if self.fuse_mount is not None and verdict.get("action") == "result":
                self.fuse_mount.invalidate_cache()
            await session.flowing.wait()
            return web.json_response(verdict)

    async def handle_execution(self, request: web.Request) -> web.Response:
        """Local `/execution`: registered workspace worker control (0 tunnel hops)."""
        if not self._authorized_bearer(request):
            return web.json_response({"error": "unauthorized"}, status=401)
        session = self.session
        if session.released or session.execution_bridge is None:
            return web.json_response({"error": "execution unavailable"}, status=409)
        try:
            body = from_json(await request.read())
        except (ConnectionError, ValueError):
            return web.json_response(
                {"error": "incomplete or invalid request"}, status=400
            )
        if not isinstance(body, dict):
            return web.json_response({"error": "expected an object"}, status=400)
        await session.flowing.wait()
        try:
            result = await session.execution_bridge.handle(body)
            await session.flowing.wait()
            response = web.json_response(result)
            try:
                await response.prepare(request)
                await response.write_eof()
            except ConnectionResetError:
                return response
            req_id = body.get("request_id")
            if isinstance(req_id, str):
                session.execution_bridge.mark_sent(req_id)
            return response
        except RolloutError as error:
            session.error = error
            return web.json_response({"error": str(error)}, status=400)

    async def handle_execution_stream(self, request: web.Request) -> web.StreamResponse:
        """Local `/execution/stream`: binary-framed workspace stdout/stderr (0 tunnel hops)."""
        if not self._authorized_bearer(request):
            return web.json_response({"error": "unauthorized"}, status=401)
        session = self.session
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
        await session.flowing.wait()
        response = web.StreamResponse(
            status=200, headers={"Content-Type": "application/octet-stream"}
        )
        await response.prepare(request)
        await response.write((1 << 63).to_bytes(8, "big") + (0).to_bytes(4, "big"))
        try:
            async for seq, chunk in session.execution_bridge.iter_stream(
                process_id, stream_name, after_seq=after_seq
            ):
                await session.flowing.wait()
                header = seq.to_bytes(8, "big") + len(chunk).to_bytes(4, "big")
                await response.write(header + chunk)
            await response.write((0).to_bytes(12, "big"))
            await response.write_eof()
        except RolloutError as error:
            logger.warning(
                "Local execution stream failed process_id=%s stream=%s - %s: %s",
                process_id,
                stream_name,
                type(error).__name__,
                clip(str(error)),
            )
            msg = b"execution stream failed"
            with contextlib.suppress(ConnectionResetError, RuntimeError):
                await response.write(
                    ((1 << 64) - 1).to_bytes(8, "big")
                    + len(msg).to_bytes(4, "big")
                    + msg
                )
                await response.write_eof()
        except ConnectionResetError:
            pass
        return response

    async def handle_state_get(self, request: web.Request) -> web.Response:
        if not self._authorized_bearer(request):
            return web.json_response({"error": "unauthorized"}, status=401)
        return web.Response(
            body=self.session.state_adapter.dump_json(self.session.trace.state),
            content_type="application/json",
            charset="utf-8",
        )

    async def handle_state_put(self, request: web.Request) -> web.Response:
        if not self._authorized_bearer(request):
            return web.json_response({"error": "unauthorized"}, status=401)
        raw = await request.read()
        try:
            new_state = self.session.state_adapter.validate_json(raw)
        except Exception as err:  # noqa: BLE001
            return web.json_response({"error": str(err)}, status=400)
        await self.session.flowing.wait()
        if self.session.released:
            return web.json_response({"error": "rollout concluded"}, status=409)
        self.session.trace.state = new_state
        self._state_dirty = True
        return web.json_response({"ok": True})

    async def handle_mcp_proxy(self, request: web.Request) -> web.StreamResponse:
        """Forward host-proxied `/mcp/{capability}` calls to the cluster Host Gateway."""
        capability = request.match_info["capability"]
        target = f"{self.gateway.gateway_url}/mcp/{capability}"
        if request.rel_url.raw_query_string:
            target = f"{target}?{request.rel_url.raw_query_string}"
        headers = {
            k: v
            for k, v in request.headers.items()
            if k.lower()
            not in {
                "host",
                "content-length",
                "content-encoding",
                "connection",
                "keep-alive",
                "transfer-encoding",
            }
        }
        body = await request.read() if request.can_read_body else b""
        stream = web.StreamResponse()
        async with self.gateway._client.stream(
            request.method, target, headers=headers, content=body
        ) as upstream:
            stream.set_status(upstream.status_code)
            for k, v in upstream.headers.multi_items():
                if k.lower() not in {"connection", "keep-alive", "transfer-encoding"}:
                    stream.headers.add(k, v)
            await stream.prepare(request)
            async for chunk in upstream.aiter_raw():
                await stream.write(chunk)
            await stream.write_eof()
        return stream

    # --- Host-to-Session control socket handlers -------------------------------

    async def control_configure(self, request: web.Request) -> web.Response:
        body = await request.json()
        await self.gateway.configure(
            gateway_url=body.get("gateway_url"),
            gateway_token=body.get("gateway_token"),
            abort_inflight=bool(body.get("abort_inflight", False)),
        )
        if (ws_auth := body.get("workspace_auth")) and self._on_workspace_auth_update:
            await self._on_workspace_auth_update(ws_auth)
        return web.json_response({"ok": True})

    async def control_register_worker(self, request: web.Request) -> web.Response:
        body = await request.json()
        bridge = self.session.execution_bridge
        if bridge is None:
            return web.json_response({"error": "execution unavailable"}, status=409)
        name = body.get("name")
        argv = body.get("argv")
        env = body.get("env") or {}
        if not isinstance(name, str) or not isinstance(argv, list):
            return web.json_response(
                {"error": "invalid worker registration"}, status=400
            )
        if name not in bridge.commands:
            bridge.register(
                name, [str(a) for a in argv], {str(k): str(v) for k, v in env.items()}
            )
        return web.json_response({"ok": True})

    async def control_abandon(self, request: web.Request) -> web.Response:
        del request
        if self.session.execution_bridge is not None:
            await self.session.execution_bridge.aclose(abandon=True)
        return web.json_response({"ok": True})

    async def control_shutdown(self, request: web.Request) -> web.Response:
        del request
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

    async def control_quiesce(self, request: web.Request) -> web.Response:
        del request
        session = self.session
        session.hold()
        while not session.settled.is_set():
            await session.settled.wait()
        exec_state = None
        tools_state = None
        if session.execution_bridge is not None:
            exec_state = await session.execution_bridge.checkpoint()
        if session.remote_tool_handler is not None:
            tools_state = await session.remote_tool_handler.checkpoint()
        if self.fuse_mount is not None:
            await self.fuse_mount.pause()
        outcomes = list(self._pending_outcomes)
        self._pending_outcomes.clear()
        return web.json_response(
            {
                "settled": True,
                "state": session.state_adapter.dump_python(
                    session.trace.state, mode="json"
                ),
                "state_dirty": self._state_dirty,
                "pending_outcomes": outcomes,
                "has_exec_cursors": exec_state is not None,
                "has_tools_cursors": tools_state is not None,
                "last_node": len(session.trace.nodes) - 1
                if session.trace.nodes
                else None,
            }
        )

    async def control_resume(self, request: web.Request) -> web.Response:
        del request
        session = self.session
        reattaches = []
        if session.execution_bridge is not None:
            reattaches.append(session.execution_bridge.reattach())
        if session.remote_tool_handler is not None:
            reattaches.append(session.remote_tool_handler.reattach())
        if reattaches:
            await asyncio.gather(*reattaches, return_exceptions=True)
        if self.fuse_mount is not None:
            await self.fuse_mount.resume()
        session.resume()
        return web.json_response({"ok": True})

    async def control_finalize(self, request: web.Request) -> web.Response:
        del request
        session = self.session
        outcomes = list(self._pending_outcomes)
        self._pending_outcomes.clear()
        for outcome in outcomes:
            with contextlib.suppress(Exception):
                await self.gateway.post_json(
                    f"/gateway/turn/{outcome['node']}/outcome", outcome
                )
        return web.json_response(
            {
                "state": session.state_adapter.dump_python(
                    session.trace.state, mode="json"
                ),
                "state_dirty": self._state_dirty,
                "info": session.trace.info,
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
) -> tuple[RolloutSession, Any]:
    """Reconstruct `RolloutSession` + `ScopedPrimeBackend` inside the harness VM."""
    from verifiers.v1.clients import ModelContext, ModelRoute
    from verifiers.v1.configs.agent import AgentConfig
    from verifiers.v1.configs.client import EvalClientConfig
    from verifiers.v1.configs.runtime import NetworkPolicyConfig
    from verifiers.v1.configs.sampling import SamplingConfig
    from verifiers.v1.runtimes.backends.scoped_prime import (
        ScopedPrimeBackend,
        fetch_workspace_auth_via_gateway,
    )
    from verifiers.v1.runtimes.execution import ExecutionConnection
    from verifiers.v1.session import RolloutLimits, hook_boundary
    from verifiers.v1.state import state_cls
    from verifiers.v1.task import Task, TaskData
    from verifiers.v1.trace import AgentInfo, Trace, TraceTask
    from verifiers.v1.types import Request, Response
    from verifiers.v1.utils.decorators import discover_decorated

    ws_info = boot["workspace"]
    workspace_id = str(ws_info["sandbox_id"])
    ws_backend = ScopedPrimeBackend(
        workspace_id,
        workdir=str(ws_info.get("workdir") or "/app"),
        user=ws_info.get("user"),
        fetcher=lambda: fetch_workspace_auth_via_gateway(
            gateway.gateway_url,
            gateway.gateway_token,
            http_client=gateway._client,
        ),
        initial_auth=boot.get("workspace_auth"),
    )
    await ws_backend.start()
    ws_runtime = ws_backend.bind(env=ws_info.get("env") or {})
    if ws_info.get("user") is not None:
        ws_runtime = ws_runtime.with_user(ws_info["user"], ws_info.get("home"))

    bridge = ExecutionConnection(ws_runtime)
    for name, spec in (boot.get("workers") or {}).items():
        bridge.register(name, list(spec["argv"]), dict(spec.get("env") or {}))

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
    else:
        from verifiers.v1.utils.loaders import harness_config_type, load_harness

        harness_cls_type = harness_config_type(harness_cfg_data["id"])
        harness = load_harness(harness_cls_type.model_validate(harness_cfg_data))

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
        task_data = TaskData.model_validate(boot["task_data"])
        task = Task(task_data)

    if task_ref:
        interceptors = [
            (hook_boundary(fn, allow_trace=False), fn)
            for fn in discover_decorated(task, "intercept")
        ]
        stops = [(hook_boundary(fn, allow_trace=True), fn) for fn in task.hooks("stop")]
    else:
        interceptors = []
        stops = []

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
    raw_policy = boot.get("network_policy") or {}
    network_policy = NetworkPolicyConfig(
        allow=list(raw_policy.get("allow", ["*"])),
        block=list(raw_policy.get("block", [])),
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

    fuse_mount = None
    if boot.get("fuse_workspace"):
        from verifiers.v1.runtimes.fuse_mount import WorkspaceFuseMount

        mountpoint = str(ws_info.get("workdir") or "/app")
        fuse_mount = WorkspaceFuseMount(
            ws_runtime, remote_root=mountpoint, mountpoint=mountpoint
        )
        await fuse_mount.mount()

    session = RolloutSession(
        route=model_route,
        trace=trace,
        network_policy=network_policy,
        trace_stops=[fn for boundary, fn in stops if boundary is Trace],
        limits=limits,
        request_interceptors=[
            fn for boundary, fn in interceptors if boundary is Request
        ],
        response_interceptors=[
            fn for boundary, fn in interceptors if boundary is Response
        ],
        request_stops=[fn for boundary, fn in stops if boundary is Request],
        response_stops=[fn for boundary, fn in stops if boundary is Response],
        gates_tools=(
            harness.SUPPORTS_TOOL_INTERCEPTION
            if harness is not None
            else bool(boot.get("harness_supports_tool_interception", False))
        ),
        tool_gate_can_deny=harness.can_gate_tool if harness is not None else None,
        check_tool_call=harness.check_tool_call if harness is not None else None,
        remote_tool_handler=remote_tool_handler,
        execution_bridge=bridge,
    )
    return session, ws_backend, fuse_mount


async def _run_daemon(config_path: str, ready_path: str, pid_path: str) -> None:
    import signal

    boot = json.loads(Path(config_path).read_text())
    gateway = GatewayClient(boot["gateway_url"], boot["gateway_token"])
    session, ws_backend, fuse_mount = await _build_daemon_session(boot, gateway)

    async def on_ws_auth(auth: dict[str, Any]) -> None:
        await ws_backend.update_auth(auth=auth)

    server = HarnessSessionServer(
        session,
        box_secret=str(boot["box_secret"]),
        gateway=gateway,
        on_workspace_auth_update=on_ws_auth,
        control_socket_path=str(boot["control_socket"]),
        fuse_mount=fuse_mount,
    )
    await server.start()
    Path(pid_path).write_text(str(os.getpid()))
    ready_tmp = f"{ready_path}.tmp"
    Path(ready_tmp).write_text(
        json.dumps({"port": server.port, "fuse_mounted": fuse_mount is not None})
    )
    os.replace(ready_tmp, ready_path)

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, server._shutdown_event.set)

    try:
        await server._shutdown_event.wait()
    finally:
        if fuse_mount is not None:
            with contextlib.suppress(Exception):
                await fuse_mount.unmount()
        if session.remote_tool_handler is not None:
            with contextlib.suppress(Exception):
                await session.remote_tool_handler.aclose()
        if session.execution_bridge is not None:
            with contextlib.suppress(Exception):
                await session.execution_bridge.aclose()
        await server.stop()
        await ws_backend.teardown()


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
    "PROVIDER_CAPABILITY_POLICY_CODE",
    "GatewayClient",
    "HarnessSessionServer",
]
