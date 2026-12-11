"""Host Gateway routes for split harness-side session servers.

Runs on the existing multiplexed `InterceptionServer` listener on the cluster/evaluator
host so training's ZMQ, `TrainClient`, `ElasticRendererPool`, cluster-local vLLM HTTP,
and numpy `TurnTokens`/`routed_experts` never leave the cluster worker process.

Endpoints mounted under `/gateway/*` (authenticated by the rollout's `model_secret`):
- `POST /gateway/turn`: Execute one policy-approved model turn, commit token-bearing
  `MessageNode`s on the host `Trace`, and return provider bytes + semantic metadata
  (never sending numpy arrays across the tunnel).
- `POST /gateway/turn/{node}/outcome`: Record post-response `@intercept`/`@stop`
  outcomes from the harness-side session server onto the host `Trace` while preserving
  sampled training tokens and MoE routing.
- `POST /gateway/stop`: Record a pre-turn stop or framework limit (`RolloutLimits`,
  `@vf.stop(Trace)`, `@vf.stop(Request)`).
- `POST /gateway/workspace-auth`: Mint/refresh a per-sandbox scoped gateway auth blob
  for the rollout's workspace VM (`POST /sandbox/{workspace_id}/auth`).
- `POST /gateway/judge`: Execute a `vf.Judge` completion on the host using host
  credentials for `@intercept`/`@stop` hooks running in the harness sandbox.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import time
from typing import TYPE_CHECKING, Any

from aiohttp import web
from pydantic import TypeAdapter, ValidationError
from pydantic_core import from_json

from verifiers.v1 import graph
from verifiers.v1.configs.client import TrainClientConfig
from verifiers.v1.configs.judge import JudgeConfig
from verifiers.v1.dialects import DIALECTS, Dialect
from verifiers.v1.errors import RolloutError
from verifiers.v1.semantic import ACPInfo, routing_session_id
from verifiers.v1.session import IdempotentRequest, ReplayResponse, RolloutSession
from verifiers.v1.trace import InterceptRecord
from verifiers.v1.types import AssistantMessage, Message, Response, Tool, Usage
from verifiers.v1.utils.logging import clip, get_logger

if TYPE_CHECKING:
    from verifiers.v1.interception.server import InterceptionServer

logger = get_logger(__name__)

_DIALECTS_BY_NAME: dict[str, Dialect] = {d.name: d for d in DIALECTS}
_MESSAGES_ADAPTER = TypeAdapter(list[Message])
_TOOLS_ADAPTER = TypeAdapter(list[Tool])
_REWRITES_ADAPTER = TypeAdapter(list[InterceptRecord])


def register_gateway_routes(server: InterceptionServer, app: web.Application) -> None:
    """Attach the split Host Gateway endpoints onto `InterceptionServer`'s aiohttp app."""
    app.router.add_post("/gateway/turn", lambda req: handle_gateway_turn(server, req))
    app.router.add_post(
        "/gateway/turn/{node}/outcome",
        lambda req: handle_gateway_outcome(server, req),
    )
    app.router.add_post("/gateway/stop", lambda req: handle_gateway_stop(server, req))
    app.router.add_post(
        "/gateway/workspace-auth",
        lambda req: handle_gateway_workspace_auth(server, req),
    )
    app.router.add_post("/gateway/judge", lambda req: handle_gateway_judge(server, req))


def _serialize_turn_response(
    *,
    node: int,
    response: Response,
    wire_content_type: str,
    wire_body: bytes,
    is_sse: bool,
    call: Any,
) -> dict[str, Any]:
    # Strip heavy numpy token arrays before crossing Prime Tunnel; host Trace owns them.
    light_response = response.model_copy(update={"tokens": None, "raw": None})
    return {
        "node": node,
        "response": light_response.model_dump(mode="json"),
        "raw": response.raw if is_sse and response.raw is not None else None,
        "wire": {
            "content_type": wire_content_type,
            "body_b64": base64.b64encode(wire_body).decode("ascii"),
            "is_sse": is_sse,
        },
        "call": call.model_dump(mode="json") if call is not None else None,
    }


def _apply_outcome_to_trace(
    session: RolloutSession,
    node: int,
    payload: dict[str, Any],
) -> None:
    """Apply post-response hook rewrites, metrics, and stops to the host Trace."""
    if node < 0 or node >= len(session.trace.nodes):
        raise ValueError(f"unknown trace node {node}")
    outcome_id = payload.get("outcome_id")
    applied: set[str] | None = None
    if isinstance(outcome_id, str) and outcome_id:
        applied = getattr(session, "_applied_outcome_ids", None) or set()
        if outcome_id in applied:
            return
    msg = (
        AssistantMessage.model_validate(payload["rewritten_message"])
        if payload.get("rewritten_message")
        else None
    )
    resp_rewrites = (
        _REWRITES_ADAPTER.validate_python(payload["response_rewrites"])
        if payload.get("response_rewrites")
        else None
    )
    req_rewrites = (
        _REWRITES_ADAPTER.validate_python(payload["request_rewrites"])
        if payload.get("request_rewrites")
        else None
    )
    parsed_metrics = (
        [(str(name), float(value)) for name, value in payload["metrics"].items()]
        if payload.get("metrics")
        else None
    )
    stop = payload.get("stop")
    stop_tuple = (
        (str(stop["condition"]), dict(stop.get("info") or {})) if stop else None
    )
    if msg is not None:
        # Preserve the sampled node's training tokens and routed_experts intact.
        session.trace.nodes[node].message = msg
    if resp_rewrites:
        session.trace.response_rewrites.extend(resp_rewrites)
    if req_rewrites:
        session.trace.request_rewrites.extend(req_rewrites)
    if parsed_metrics:
        for name, value in parsed_metrics:
            session.trace.record_metric(name, value)
    if stop_tuple is not None:
        session.trace.stop(stop_tuple[0], info=stop_tuple[1])
    if applied is not None and isinstance(outcome_id, str):
        applied.add(outcome_id)
        session._applied_outcome_ids = applied  # type: ignore[attr-defined]
    session.trace.notify()


async def handle_gateway_turn(
    server: InterceptionServer, request: web.Request
) -> web.StreamResponse:
    """`POST /gateway/turn`: run one policy-approved model call on the host."""
    session = server._authorized_tool_session(request)
    if session is None:
        return web.json_response({"error": "unauthorized"}, status=401)
    if session.released:
        return web.json_response({"error": "rollout concluded"}, status=409)

    try:
        raw = await request.read()
        payload = from_json(raw)
    except (ConnectionError, ValueError):
        return web.json_response({"error": "incomplete or invalid request"}, status=400)
    if not isinstance(payload, dict):
        return web.json_response({"error": "expected an object"}, status=400)

    dialect_name = payload.get("dialect")
    dialect = _DIALECTS_BY_NAME.get(str(dialect_name))
    if dialect is None:
        return web.json_response(
            {"error": f"unknown dialect {dialect_name!r}"}, status=400
        )

    body = payload.get("body")
    if not isinstance(body, dict):
        return web.json_response({"error": "body must be an object"}, status=400)

    with session.waits():
        return await _handle_gateway_turn_inner(
            server, request, session, dialect, raw, payload, body
        )


async def _handle_gateway_turn_inner(
    server: InterceptionServer,
    request: web.Request,
    session: RolloutSession,
    dialect: Dialect,
    raw: bytes,
    payload: dict[str, Any],
    body: dict[str, Any],
) -> web.StreamResponse:
    from verifiers.v1.interception.server import (
        IDEMPOTENCY_KEY_HEADER,
        KEEPALIVE_GRACE_SECONDS,
        KEEPALIVE_INTERVAL_SECONDS,
        _capture_response,
        _collect_stream,
        _completion_response,
        _prune_idempotent_requests,
        _replay_response,
        _request_digest,
    )

    # Apply any piggybacked post-response outcomes from previous turns before sampling.
    for prev in payload.get("prev_outcomes") or ():
        try:
            _apply_outcome_to_trace(session, int(prev["node"]), prev)
        except (KeyError, TypeError, ValueError, ValidationError) as err:
            return web.json_response(
                {"error": f"invalid prev_outcome: {err}"}, status=400
            )

    if session.stopped:
        await session.flowing.wait()
        return web.json_response(
            {"error": f"rollout stopped: {session.trace.stop_condition}"}, status=400
        )

    idempotency_key = request.headers.get(IDEMPOTENCY_KEY_HEADER) or payload.get(
        "idempotency_key"
    )
    req_hash = await _request_digest(raw)
    request._read_bytes = None
    del raw
    binding = ("/gateway/turn", req_hash)
    key = (
        f"gw:{idempotency_key}"
        if isinstance(idempotency_key, str) and idempotency_key
        else f"gw-digest:{req_hash.hex()}"
    )

    now = time.monotonic()
    _prune_idempotent_requests(session, now)
    existing = session.idempotent_requests.get(key)
    if existing is not None and existing.binding != binding:
        return web.json_response(
            {"error": "Idempotency-Key was reused with a different request"}, status=400
        )
    if existing is not None and existing.response is not None:
        await session.flowing.wait()
        existing.sent = True
        existing.completed_at = time.monotonic()
        return _replay_response(existing.response)

    ctx = session.ctx
    session.route.dialect = dialect
    session.client = client = server._client(ctx.client)
    model = ctx.model or body.get("model")
    if not isinstance(model, str) or not model:
        return web.json_response({"error": "model is required"}, status=400)

    body = dialect.apply_overrides(body, model, ctx.sampling, authoritative=True)
    body = await client.order_request(dialect, body, ctx.sampling)
    streaming = bool(payload.get("streaming", dialect.streaming(body)))
    relay = streaming and not isinstance(ctx.client, TrainClientConfig)

    try:
        parsed_req = dialect.parse_request(body)
        acp_raw = payload.get("acp")
        acp = ACPInfo.model_validate(acp_raw) if acp_raw is not None else None
        req_rewrites = _REWRITES_ADAPTER.validate_python(
            payload.get("request_rewrites") or []
        )
    except (ValueError, ValidationError) as err:
        return web.json_response({"error": str(err)}, status=400)
    prompt_messages = parsed_req.messages
    tools = parsed_req.tools or []

    upstream_headers = {
        str(k): str(v) for k, v in (payload.get("upstream_headers") or {}).items()
    }
    policy_paths = [str(p) for p in (payload.get("policy_paths") or ())]
    upstream_session_id = routing_session_id(
        session.trace.id, acp.agent_session_id if acp is not None else None
    )

    if existing is None:
        existing = IdempotentRequest(binding=binding)
        session.idempotent_requests[key] = existing

    if existing.inflight is not None:
        replay_resp = await asyncio.shield(existing.inflight)
        if replay_resp is None:
            return web.json_response({"error": "upstream attempt failed"}, status=503)
        await session.flowing.wait()
        existing.sent = True
        existing.completed_at = time.monotonic()
        return _replay_response(replay_resp)

    future: asyncio.Future[ReplayResponse | None] = (
        asyncio.get_running_loop().create_future()
    )
    existing.inflight = future

    turn = graph.prepare_turn(session.trace, prompt_messages, tools, dialect.name)
    session.trace.preview(turn, turn.tail)
    if session.on_turn_input is not None:
        on_input, session.on_turn_input = session.on_turn_input, None
        on_input()

    async def execute_turn() -> web.Response:
        session.error = None
        call_response: Response | None = None
        events: bytes | None = None
        node: int | None = None
        error: Exception | None = None
        started = time.time()
        try:
            try:
                if relay:
                    reply = await client.relay(
                        dialect,
                        body,
                        headers=upstream_headers,
                        session_id=upstream_session_id,
                    )
                    call_response, events = await _collect_stream(dialect, reply)
                else:
                    call_response = await client.get_response(
                        dialect,
                        body,
                        ctx.sampling,
                        headers=upstream_headers,
                        session_id=upstream_session_id,
                        turn=turn,
                    )
                    events = None
                if session.released:
                    return web.json_response({"error": "rollout concluded"}, status=409)
                with session.committing():
                    node = turn.commit(call_response)
                    if req_rewrites:
                        session.trace.request_rewrites.extend(req_rewrites)
                    if streaming:
                        wire_body = (
                            events
                            if events is not None
                            else b"".join(
                                dialect.stream_events(call_response.raw or {})
                            )
                        )
                        wire_ct = "text/event-stream"
                    else:
                        comp = _completion_response(call_response.raw)
                        wire_body = bytes(comp.body or b"")
                        wire_ct = comp.headers["Content-Type"]
            except Exception as e:  # noqa: BLE001
                error = e
                if isinstance(e, RolloutError):
                    session.error = e
                status_code = (
                    getattr(e, "status_code", 502)
                    if isinstance(e, RolloutError)
                    else 502
                )
                logger.warning(
                    "Gateway model call failed - %s: %s", type(e).__name__, clip(str(e))
                )
                return web.json_response(
                    {
                        "error": str(e),
                        "error_type": type(e).__name__,
                        "status_code": status_code,
                    },
                    status=status_code,
                )
            except BaseException as e:
                error = e
                raise
        finally:
            if node is None:
                turn.abandon()
            server.record_call(
                session,
                dialect,
                body,
                started,
                node=node,
                streaming=streaming,
                finish_reason=call_response.finish_reason if call_response else None,
                usage=call_response.usage if call_response else None,
                error=error,
                policy_paths=policy_paths,
                acp=acp,
            )

        assert node is not None and call_response is not None
        last_call = session.trace.calls[-1] if session.trace.calls else None
        result_payload = _serialize_turn_response(
            node=node,
            response=call_response,
            wire_content_type=wire_ct,
            wire_body=wire_body,
            is_sse=streaming,
            call=last_call,
        )
        resp = web.json_response(result_payload)
        existing.response = _capture_response(resp)
        existing.completed_at = time.monotonic()
        return resp

    async def _finish_turn() -> None:
        await session.flowing.wait()
        existing.sent = True
        existing.completed_at = time.monotonic()
        if existing.inflight is future:
            existing.inflight = None
        if not future.done():
            future.set_result(existing.response)

    task = asyncio.create_task(execute_turn())
    try:
        done, _ = await asyncio.wait({task}, timeout=KEEPALIVE_GRACE_SECONDS)
        if done:
            resp = task.result()
            await _finish_turn()
            return resp
        # Keep the tunnel alive with NDJSON heartbeats for long model turns.
        stream = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "application/x-ndjson",
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )
        await stream.prepare(request)
        connected = True
        try:
            while not task.done():
                await stream.write(b'{"type":"keepalive"}\n')
                await asyncio.wait({task}, timeout=KEEPALIVE_INTERVAL_SECONDS)
        except ConnectionResetError:
            connected = False
        resp = await task
        await _finish_turn()
        if connected:
            envelope = (
                json.dumps(
                    {
                        "type": "result",
                        "status": resp.status,
                        "body": json.loads(resp.body or b"{}"),
                    },
                    separators=(",", ":"),
                ).encode()
                + b"\n"
            )
            with contextlib.suppress(ConnectionResetError):
                await stream.write(envelope)
                await stream.write_eof()
        return stream
    except BaseException:
        if existing.inflight is future:
            existing.inflight = None
        if (
            existing.response is None
            and session.idempotent_requests.get(key) is existing
        ):
            session.idempotent_requests.pop(key, None)
        if not future.done():
            future.set_result(None)
        if not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        raise


async def handle_gateway_outcome(
    server: InterceptionServer, request: web.Request
) -> web.Response:
    """`POST /gateway/turn/{node}/outcome`: record post-response hook outcomes."""
    parsed = await server._read_authorized_json(request)
    if isinstance(parsed, web.Response):
        return parsed
    session, body = parsed
    try:
        node = int(request.match_info["node"])
    except ValueError:
        return web.json_response({"error": "invalid node"}, status=400)
    await session.flowing.wait()
    try:
        with session.committing():
            _apply_outcome_to_trace(session, node, body)
    except (KeyError, TypeError, ValueError, ValidationError) as err:
        return web.json_response({"error": str(err)}, status=400)
    return web.json_response({"ok": True})


async def handle_gateway_stop(
    server: InterceptionServer, request: web.Request
) -> web.Response:
    """`POST /gateway/stop`: record a pre-turn limit or `@stop` verdict."""
    parsed = await server._read_authorized_json(request)
    if isinstance(parsed, web.Response):
        return parsed
    session, body = parsed
    condition = body.get("condition")
    if not isinstance(condition, str) or not condition:
        return web.json_response({"error": "condition is required"}, status=400)
    await session.flowing.wait()
    try:
        with session.committing():
            if "prompt" in body and body["prompt"] is not None:
                prompt_messages = _MESSAGES_ADAPTER.validate_python(body["prompt"])
                tools = _TOOLS_ADAPTER.validate_python(body.get("tools") or [])
                dialect_name = body.get("dialect")
                turn = graph.prepare_turn(
                    session.trace, prompt_messages, tools, dialect_name
                )
                turn.commit_prompt()
            if req_rewrites := body.get("request_rewrites"):
                session.trace.request_rewrites.extend(
                    _REWRITES_ADAPTER.validate_python(req_rewrites)
                )
            session.trace.stop(condition, info=dict(body.get("info") or {}))
            session.trace.notify()
    except (ValueError, ValidationError) as err:
        return web.json_response({"error": str(err)}, status=400)
    return web.json_response({"ok": True})


async def handle_gateway_workspace_auth(
    server: InterceptionServer, request: web.Request
) -> web.Response:
    """`POST /gateway/workspace-auth`: mint/refresh scoped workspace gateway auth."""
    session = server._authorized_tool_session(request)
    if session is None:
        return web.json_response({"error": "unauthorized"}, status=401)
    if session.released:
        return web.json_response({"error": "rollout concluded"}, status=409)
    provider = session.workspace_auth_provider
    if provider is None:
        return web.json_response({"error": "workspace auth unavailable"}, status=409)
    try:
        auth = await provider()
    except Exception as error:  # noqa: BLE001
        logger.warning(
            "Failed to mint scoped workspace auth - %s: %s",
            type(error).__name__,
            clip(str(error)),
        )
        return web.json_response({"error": str(error)}, status=502)
    return web.json_response(auth)


async def handle_gateway_judge(
    server: InterceptionServer, request: web.Request
) -> web.Response:
    """`POST /gateway/judge`: run a `vf.Judge` or `vf.DecisionJudge` call on the host."""
    from verifiers.v1.clients.base import build_async_openai

    parsed = await server._read_authorized_json(request)
    if isinstance(parsed, web.Response):
        return parsed
    session, body = parsed
    try:
        raw_cfg = body.get("judge_config") or {}
        kind = str(body.get("kind") or "chat")
        name = str(body.get("name") or "judge")
        if kind == "decision":
            from verifiers.v1.judges.decision import DecisionJudgeConfig

            judge_cfg: JudgeConfig = DecisionJudgeConfig.model_validate(raw_cfg)
        else:
            judge_cfg = JudgeConfig.model_validate(
                {k: v for k, v in raw_cfg.items() if k in JudgeConfig.model_fields}
            )
    except ValidationError as err:
        return web.json_response({"error": str(err)}, status=400)
    if kind == "decision":
        eval_body = body.get("body")
        if not isinstance(eval_body, dict):
            return web.json_response({"error": "body must be an object"}, status=400)
        try:
            async with build_async_openai(judge_cfg) as client:
                raw = await client.post(
                    judge_cfg.base_url, cast_to=dict[str, Any], body=eval_body
                )
        except Exception as error:  # noqa: BLE001
            logger.warning(
                "Gateway decision judge call failed - %s: %s",
                type(error).__name__,
                clip(str(error)),
            )
            return web.json_response({"error": str(error)}, status=502)
        result_obj = raw.get("result", raw) if isinstance(raw, dict) else raw
        has_images = bool(eval_body.get("images"))
        has_state = "state" in eval_body
        answers = result_obj.get("answers") if isinstance(result_obj, dict) else None
        logged_req = dict(eval_body)
        if has_images:
            imgs = logged_req.pop("images", None)
            if isinstance(imgs, list):
                logged_req["image_count"] = len(imgs)
        judge_usage: Usage | None = None
        if isinstance(result_obj, dict) and isinstance(
            raw_usage := result_obj.get("usage"), dict
        ):
            judge_usage = Usage(
                prompt_tokens=int(
                    raw_usage.get("inputTokens", raw_usage.get("input_tokens", 0)) or 0
                ),
                completion_tokens=int(
                    raw_usage.get("outputTokens", raw_usage.get("output_tokens", 0))
                    or 0
                ),
                cost=raw_usage.get("cost"),
            )
        from verifiers.v1.judge import JudgeResponse

        session.trace.record_judge_call(
            name=name,
            request=logged_req,
            response=JudgeResponse(
                text=json.dumps(answers if (has_images or has_state) else raw),
                usage=judge_usage,
            ),
        )
        session.trace.notify()
        return web.json_response({"raw": raw})
    kwargs = body.get("kwargs")
    if not isinstance(kwargs, dict):
        return web.json_response({"error": "kwargs must be an object"}, status=400)
    call_kwargs = dict(kwargs)
    try:
        async with build_async_openai(judge_cfg) as client:
            completion = await client.chat.completions.create(**call_kwargs)
        choice = completion.choices[0]
        usage = Usage.from_openai(completion.usage)
        text = choice.message.content or ""
        refusal = getattr(choice.message, "refusal", None)
        finish_reason = choice.finish_reason
        session.trace.record_judge_call(
            name=name,
            request={
                "model": call_kwargs.get("model", judge_cfg.model),
                "messages": call_kwargs.get("messages", []),
            },
            response=Response(
                id=completion.id,
                created=completion.created,
                model=completion.model,
                message=AssistantMessage(content=text),
                finish_reason=finish_reason
                if finish_reason in ("stop", "length", "tool_calls", "content_filter")
                else "stop",
                usage=usage,
            ),
        )
    except Exception as error:  # noqa: BLE001
        logger.warning(
            "Gateway judge call failed - %s: %s",
            type(error).__name__,
            clip(str(error)),
        )
        return web.json_response({"error": str(error)}, status=502)
    return web.json_response(
        {
            "text": text,
            "refusal": refusal,
            "finish_reason": finish_reason,
            "usage": usage.model_dump(mode="json") if usage else None,
        }
    )
