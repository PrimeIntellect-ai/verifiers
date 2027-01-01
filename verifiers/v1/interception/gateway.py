"""The evaluator keeps provider credentials, training tokens and routing data.
The harness VM runs hooks and reports their outcomes against host trace nodes.
"""

from __future__ import annotations

import base64
from functools import partial
from typing import Any

from aiohttp import web
from pydantic import TypeAdapter, ValidationError

from verifiers.v1 import graph
from verifiers.v1.dialects import DIALECTS, Dialect
from verifiers.v1.dialects.responses import ResponsesDialect
from verifiers.v1.errors import TaskError
from verifiers.v1.interception import server as proxy
from verifiers.v1.interception.server import _error, _failure
from verifiers.v1.judge import JudgeRequest
from verifiers.v1.semantic import ACPInfo
from verifiers.v1.session import MESSAGES_ADAPTER, RolloutSession
from verifiers.v1.trace import InterceptRecord, ModelCall
from verifiers.v1.types import AssistantMessage, Response, Tool

_DIALECTS_BY_NAME: dict[str, Dialect] = {d.name: d for d in DIALECTS}
_TOOLS_ADAPTER = TypeAdapter(list[Tool])
_rewrites = TypeAdapter(list[InterceptRecord]).validate_python


def _billable(handler) -> proxy.SessionHandler:
    """Retry a lost reply without paying for the same model or judge call twice."""

    async def serve(request, session, payload):
        attempt = await proxy._claim_turn(request, session)
        if isinstance(attempt, web.StreamResponse):
            return attempt
        return await handler(request, attempt, payload)

    return serve


def gateway_routes(server: proxy.InterceptionServer) -> dict[str, proxy.SessionHandler]:
    return {
        "/gateway/turn": _billable(partial(handle_gateway_turn, server)),
        "/gateway/stop": handle_gateway_sync,
        "/gateway/state": partial(handle_gateway_sync, include_state=True),
        "/gateway/workspace-auth": handle_gateway_workspace_auth,
        "/gateway/judge": _billable(handle_gateway_judge),
    }


def _apply_outcome_to_trace(session: RolloutSession, payload: dict[str, Any]) -> None:
    """Apply a turn or a between-turn update once, even after restoring a checkpoint."""
    trace = session.trace
    node = payload.get("node")
    if node is not None and not 0 <= node < len(trace.nodes):
        raise ValueError(f"unknown trace node {node}")
    outcome_id = payload.get("outcome_id")
    if isinstance(outcome_id, str) and outcome_id in session.applied_outcome_ids:
        return
    raw = payload.get("rewritten_message")
    msg = AssistantMessage.model_validate(raw) if raw else None
    responses = _rewrites(payload.get("response_rewrites") or [])
    requests = _rewrites(payload.get("request_rewrites") or [])
    metrics = [(str(k), float(v)) for k, v in (payload.get("metrics") or {}).items()]
    stop = payload.get("stop")
    if stop and stop.get("prompt") is not None:
        # A request stop has no sampled response. Commit its prompt only after
        # the preceding outcomes have restored the rewritten conversation.
        prompt = MESSAGES_ADAPTER.validate_python(stop["prompt"])
        tools = _TOOLS_ADAPTER.validate_python(stop.get("tools") or [])
        node = graph.prepare_turn(
            trace, prompt, tools, stop.get("dialect")
        ).commit_prompt()
    # Concurrent replies can commit in a different order on the two VMs.
    for rewrite in responses:
        rewrite.node = node
    if requests and node is not None:
        path = graph.path_node_ids(trace, node)
        nodes = dict(zip(payload["path"], path, strict=True))
        for rewrite in requests:
            if rewrite.node is not None:
                rewrite.node = nodes[rewrite.node]
    if updates := payload.get("state_updates"):
        adapter = session.state_adapter
        current = adapter.dump_python(trace.state, mode="json")
        trace.state = adapter.validate_python(current | updates)
    if msg is not None:
        if node is None:
            raise ValueError("missing response node")
        sampled = trace.nodes[node]
        if msg != sampled.message:
            # A finish-only edit keeps the sample intact. Replacement text
            # cannot inherit any of its token, logprob or routing streams.
            trace.nodes[node] = graph.MessageNode(
                parent=sampled.parent,
                tools=sampled.tools,
                semantic_parents=sampled.semantic_parents,
                message=msg,
                sampled=sampled.sampled,
                timestamp=sampled.timestamp,
            )
            # A replay of the rewritten prompt must resolve to this same node.
            trace._head_index.clear()
    trace.response_rewrites.extend(responses)
    trace.request_rewrites.extend(requests)
    for name, value in metrics:
        trace.record_metric(name, value)
    if stop:
        trace.stop(stop["condition"], info=stop.get("info") or {})
    if isinstance(error := payload.get("error"), str):
        session.abort(TaskError(error))
    if isinstance(outcome_id, str) and outcome_id:
        session.applied_outcome_ids.add(outcome_id)
    trace.notify()


async def handle_gateway_turn(
    server: proxy.InterceptionServer,
    request: web.Request,
    attempt: proxy._IdempotentAttempt,
    payload: dict,
) -> web.StreamResponse:
    """`POST /gateway/turn`: run one policy-approved model call on the host."""
    dialect_name = payload.get("dialect")
    dialect = _DIALECTS_BY_NAME.get(str(dialect_name))
    if dialect is None:
        return _error(f"unknown dialect {dialect_name!r}")
    body = payload.get("body")
    if not isinstance(body, dict):
        return _error("body must be an object")

    session = attempt.session
    # Apply any piggybacked post-response outcomes from previous turns before sampling.
    for prev in payload.get("prev_outcomes") or ():
        try:
            _apply_outcome_to_trace(session, prev)
        except (KeyError, TypeError, ValueError) as err:
            return _error(f"invalid prev_outcome: {err}")
    if session.stopped:
        await session.flowing.wait()
        return _error(f"rollout stopped: {session.trace.stop_condition}")

    ctx = session.ctx
    session.route.dialect = dialect
    session.client = client = server._client(ctx.client)
    model = ctx.model or body.get("model")
    if not isinstance(model, str) or not model:
        return _error("model is required")
    body = dialect.apply_overrides(body, model, ctx.sampling, authoritative=True)
    body = await client.order_request(dialect, body, ctx.sampling)
    streaming = bool(payload.get("streaming", dialect.streaming(body)))

    try:
        if (
            isinstance(dialect, ResponsesDialect)
            and ctx.sampling.reasoning_effort == "persistent"
        ):
            dialect.restore_timing(body, session.trace.assistant_messages)
        prompt = dialect.parse_request(body)
        acp_raw = payload.get("acp")
        acp = ACPInfo.model_validate(acp_raw) if acp_raw is not None else None
    except ValueError as err:
        return _error(err)
    headers = payload.get("upstream_headers") or {}
    headers = {str(k): str(v) for k, v in headers.items()}
    paths = [str(p) for p in (payload.get("policy_paths") or ())]
    turn = graph.prepare_turn(
        session.trace, prompt.messages, prompt.tools, dialect.name
    )
    exchange = proxy.ModelExchange(
        request, attempt, client, ctx, dialect, streaming, headers, acp
    )
    return await exchange.sample(
        body, turn, paths, needs_raw=bool(payload.get("needs_raw"))
    )


def gateway_reply(
    response: Response, events: bytes | None, call: ModelCall, needs_raw: bool
) -> web.Response:
    # Keep training tokens on the evaluator. Forward a second, parsed copy
    # of relayed SSE only when the harness needs to run response hooks.
    data = response.model_dump(mode="json", exclude={"tokens"})
    if events is None or needs_raw:
        data["raw"] = response.raw
    stream = base64.b64encode(events).decode("ascii") if events is not None else None
    return proxy._completion_response(
        {"response": data, "events": stream, "call": call.model_dump(mode="json")}
    )


async def handle_gateway_sync(
    _request: web.Request,
    session: RolloutSession,
    body: dict,
    *,
    include_state: bool = False,
) -> web.Response:
    """Flush outcomes immediately for a stop or a hook needing live MCP state."""
    await session.flowing.wait()
    try:
        with session.committing():
            for prev in body["prev_outcomes"]:
                _apply_outcome_to_trace(session, prev)
    except (KeyError, TypeError, ValueError) as err:
        return _error(err)
    if include_state:
        return web.json_response(
            session.state_adapter.dump_python(session.trace.state, mode="json")
        )
    return web.json_response({"ok": True})


async def handle_gateway_workspace_auth(
    _request: web.Request, session: RolloutSession, _body: dict
) -> web.Response:
    """`POST /gateway/workspace-auth`: mint/refresh scoped workspace gateway auth."""
    provider = session.workspace_auth_provider
    if provider is None:
        return _error("workspace auth unavailable", 409)
    try:
        auth = await provider()
    except Exception as error:  # noqa: BLE001
        return _failure("Scoped workspace auth", error)
    return web.json_response(auth)


async def handle_gateway_judge(
    request: web.Request, attempt: proxy._IdempotentAttempt, body: dict
) -> web.StreamResponse:
    """`POST /gateway/judge`: run a `vf.Judge` or `vf.DecisionJudge` call on the host."""
    try:
        call = JudgeRequest.model_validate(body)
    except ValidationError as error:
        return _error(error)

    async def judge() -> web.Response:
        try:
            result = await call.fetch()
        except Exception as error:  # noqa: BLE001 - surface provider errors to the hook
            return _failure("Gateway judge call", error)
        trace = attempt.session.trace
        call.record(trace, result.response)
        trace.notify()
        reply = attempt.remember(web.json_response(result.model_dump(mode="json")))
        return await attempt.deliver(reply)

    return await proxy._buffered_stream(request, None, judge())
