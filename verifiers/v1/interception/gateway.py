"""The evaluator keeps provider credentials, training tokens and routing data.
The harness VM runs hooks and reports their outcomes against host trace nodes.
"""

from __future__ import annotations

import base64
from functools import partial
from typing import TYPE_CHECKING, Any

from aiohttp import web
from pydantic import TypeAdapter, ValidationError

from verifiers.v1 import graph
from verifiers.v1.configs.client import BaseClientConfig, same_endpoint
from verifiers.v1.configs.judge import JudgeConfig
from verifiers.v1.dialects import DIALECTS, Dialect
from verifiers.v1.errors import TaskError
from verifiers.v1.judge import JudgeRequest
from verifiers.v1.semantic import ACPInfo
from verifiers.v1.session import MESSAGES_ADAPTER, RolloutSession
from verifiers.v1.trace import InterceptRecord, ModelCall
from verifiers.v1.types import AssistantMessage, Response, Tool
from verifiers.v1.utils.logging import clip, get_logger

if TYPE_CHECKING:
    from verifiers.v1.interception.server import (
        InterceptionServer,
        SessionHandler,
        _IdempotentAttempt,
    )

logger = get_logger(__name__)

_DIALECTS_BY_NAME: dict[str, Dialect] = {d.name: d for d in DIALECTS}
_TOOLS_ADAPTER = TypeAdapter(list[Tool])
_REWRITES_ADAPTER = TypeAdapter(list[InterceptRecord])


def _billable(handler) -> SessionHandler:
    """Retry a lost reply without paying for the same model or judge call twice."""
    from verifiers.v1.interception.server import _claim_turn, _serve_attempt

    async def serve(request, session, payload):
        attempt = await _claim_turn(request, session)
        if isinstance(attempt, web.StreamResponse):
            return attempt
        return await _serve_attempt(request, handler(request, attempt, payload))

    return serve


def gateway_routes(server: InterceptionServer) -> dict[str, SessionHandler]:
    return {
        "/gateway/turn": _billable(partial(handle_gateway_turn, server)),
        "/gateway/turn/{node}/outcome": handle_gateway_outcome,
        "/gateway/stop": handle_gateway_stop,
        "/gateway/workspace-auth": handle_gateway_workspace_auth,
        "/gateway/judge": _billable(handle_gateway_judge),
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
    if isinstance(outcome_id, str) and outcome_id in session.applied_outcome_ids:
        return
    # Validate all fields before mutating the trace. A retry may carry the same outcome.
    msg = (
        AssistantMessage.model_validate(payload["rewritten_message"])
        if payload.get("rewritten_message")
        else None
    )
    resp_rewrites = _REWRITES_ADAPTER.validate_python(
        payload.get("response_rewrites") or []
    )
    req_rewrites = _REWRITES_ADAPTER.validate_python(
        payload.get("request_rewrites") or []
    )
    if req_rewrites:
        nodes = dict(
            zip(payload["path"], graph.path_node_ids(session.trace, node), strict=True)
        )
        for rewrite in req_rewrites:
            if rewrite.node in nodes:
                rewrite.node = nodes[rewrite.node]
    metrics = [(str(k), float(v)) for k, v in (payload.get("metrics") or {}).items()]
    stop = payload.get("stop")
    stop_tuple = (
        (str(stop["condition"]), dict(stop.get("info") or {})) if stop else None
    )
    if msg is not None:
        # Preserve the sampled node's training tokens and routed_experts intact.
        session.trace.nodes[node].message = msg
        # A replay of the rewritten prompt must resolve to this same sampled node.
        session.trace._head_index.clear()
    # Concurrent replies can commit in a different order on the two VMs.
    for rewrite in resp_rewrites:
        rewrite.node = node
    session.trace.response_rewrites.extend(resp_rewrites)
    session.trace.request_rewrites.extend(req_rewrites)
    for name, value in metrics:
        session.trace.record_metric(name, value)
    if stop_tuple is not None:
        session.trace.stop(stop_tuple[0], info=stop_tuple[1])
    if isinstance(outcome_id, str) and outcome_id:
        session.applied_outcome_ids.add(outcome_id)
    session.trace.notify()


async def handle_gateway_turn(
    server: InterceptionServer,
    request: web.Request,
    attempt: _IdempotentAttempt,
    payload: dict,
) -> web.StreamResponse:
    """`POST /gateway/turn`: run one policy-approved model call on the host."""
    dialect_name = payload.get("dialect")
    dialect = _DIALECTS_BY_NAME.get(str(dialect_name))
    if dialect is None:
        return web.json_response(
            {"error": f"unknown dialect {dialect_name!r}"}, status=400
        )

    body = payload.get("body")
    if not isinstance(body, dict):
        return web.json_response({"error": "body must be an object"}, status=400)

    from verifiers.v1.interception.server import ModelExchange

    session = attempt.session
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

    ctx = session.ctx
    session.route.dialect = dialect
    session.client = client = server._client(ctx.client)
    model = ctx.model or body.get("model")
    if not isinstance(model, str) or not model:
        return web.json_response({"error": "model is required"}, status=400)

    body = dialect.apply_overrides(body, model, ctx.sampling, authoritative=True)
    body = await client.order_request(dialect, body, ctx.sampling)
    streaming = bool(payload.get("streaming", dialect.streaming(body)))

    try:
        parsed_req = dialect.parse_request(body)
        acp_raw = payload.get("acp")
        acp = ACPInfo.model_validate(acp_raw) if acp_raw is not None else None
    except (ValueError, ValidationError) as err:
        return web.json_response({"error": str(err)}, status=400)
    prompt_messages = parsed_req.messages
    tools = parsed_req.tools or []

    upstream_headers = {
        str(k): str(v) for k, v in (payload.get("upstream_headers") or {}).items()
    }
    policy_paths = [str(p) for p in (payload.get("policy_paths") or ())]
    turn = graph.prepare_turn(session.trace, prompt_messages, tools, dialect.name)
    exchange = ModelExchange(
        request, attempt, client, ctx, dialect, streaming, upstream_headers, acp
    )
    return await exchange.sample(
        body, turn, policy_paths, needs_raw=bool(payload.get("needs_raw"))
    )


def gateway_reply(
    response: Response, events: bytes | None, call: ModelCall, needs_raw: bool
) -> web.Response:
    from verifiers.v1.interception.server import _completion_response

    # Keep training tokens on the evaluator. Forward a second, parsed copy
    # of relayed SSE only when the harness needs to run response hooks.
    data = response.model_dump(mode="json", exclude={"tokens"})
    if events is None or needs_raw:
        data["raw"] = response.raw
    return _completion_response(
        {
            "response": data,
            "events": base64.b64encode(events).decode("ascii")
            if events is not None
            else None,
            "call": call.model_dump(mode="json"),
        }
    )


async def handle_gateway_outcome(
    request: web.Request, session: RolloutSession, body: dict
) -> web.Response:
    """`POST /gateway/turn/{node}/outcome`: record post-response hook outcomes."""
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
    _request: web.Request, session: RolloutSession, body: dict
) -> web.Response:
    """`POST /gateway/stop`: record a limit, stop verdict or hook failure."""
    if isinstance(error := body.get("error"), str):
        # Hooks run inside the harness VM. Wake the host rollout with the
        # original failure before the harness can retry or mask it.
        session.abort(TaskError(error))
        return web.json_response({"ok": True})
    condition = body.get("condition")
    if not isinstance(condition, str) or not condition:
        return web.json_response({"error": "condition is required"}, status=400)
    await session.flowing.wait()
    try:
        with session.committing():
            if "prompt" in body and body["prompt"] is not None:
                prompt_messages = MESSAGES_ADAPTER.validate_python(body["prompt"])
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
    _request: web.Request, session: RolloutSession, _body: dict
) -> web.Response:
    """`POST /gateway/workspace-auth`: mint/refresh scoped workspace gateway auth."""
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


def _known_judge_endpoint(session: RolloutSession, config: BaseClientConfig) -> bool:
    from verifiers.v1.judges.decision import DecisionJudgeConfig

    # Judges built without a config use these code-defined defaults.
    known = (*session.judge_clients, JudgeConfig(), DecisionJudgeConfig())
    return any(same_endpoint(config, client) for client in known)


async def handle_gateway_judge(
    request: web.Request, attempt: _IdempotentAttempt, body: dict
) -> web.StreamResponse:
    """`POST /gateway/judge`: run a `vf.Judge` or `vf.DecisionJudge` call on the host."""
    try:
        call = JudgeRequest.model_validate(body)
    except ValidationError as error:
        return web.json_response({"error": str(error)}, status=400)
    if not _known_judge_endpoint(attempt.session, call.config):
        error = f"judge {call.name!r} endpoint is not in the task config"
        return web.json_response({"error": error}, status=403)
    from verifiers.v1.interception.server import _buffered_stream

    async def judge() -> web.Response:
        try:
            result = await call.fetch()
        except Exception as error:  # noqa: BLE001 - surface provider errors to the hook
            logger.warning(
                "Gateway judge call failed - %s: %s",
                type(error).__name__,
                clip(str(error)),
            )
            return web.json_response({"error": str(error)}, status=502)
        trace = attempt.session.trace
        call.record(trace, result.response)
        trace.notify()
        reply = attempt.remember(web.json_response(result.model_dump(mode="json")))
        return await attempt.deliver(reply)

    return await _buffered_stream(request, None, judge())
