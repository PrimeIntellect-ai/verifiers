"""Stateful resumable vLLM TrainClient for KV-cache weight-space programming (`KVTrainClient`).

Extends `TrainClient` so each rollout session executes turns over vLLM's resumable
`/kv_lab/session/turn` endpoint while keeping GPU KV blocks parked between turns for
live agent-authored probes & mutations through `KVSessionController`.
"""

from __future__ import annotations

import base64
import math
from collections.abc import Mapping
from typing import Any

import httpx
import numpy as np
from renderers import RenderedTokens
from renderers.base import ToolCallParseStatus, is_multimodal

from verifiers.v1.clients.train import (
    ElasticRendererPool,
    TrainClient,
    _is_valid_incremental_tail,
    _previous_tool_call_ids,
    response_from_generate,
    serialize_completion,
    tool_to_wire,
)
from verifiers.v1.configs.client import (
    TrainClientConfig,
    resolve_api_key,
    resolve_headers,
)
from verifiers.v1.configs.sampling import SamplingConfig
from verifiers.v1.dialects import ChatDialect, Dialect
from verifiers.v1.dialects.chat import message_to_wire
from verifiers.v1.errors import ProviderError
from verifiers.v1.graph import PendingTurn
from verifiers.v1.kv.controller import (
    KVRolloutRegistry,
    KVSessionController,
    _kv_headers,
    _kv_result,
    _vllm_root_url,
)
from verifiers.v1.types import Response
from verifiers.v1.utils.logging import get_logger

logger = get_logger(__name__)


def _extract_relative_message_spans(
    wire_messages: list[dict[str, Any]],
    attribution: RenderedTokens | None,
    *,
    offset_start: int = 0,
    total_len: int | None = None,
) -> list[tuple[str, int, int]]:
    """Convert renderer message spans into `(role, rel_start, rel_end)` relative to `offset_start`."""
    if attribution is None:
        return []
    try:
        raw_spans = attribution.message_token_spans()
    except Exception:
        return []
    if not raw_spans:
        return []
    # `bridge_to_next_turn` returns spans only for the newly appended `wire_tail` messages,
    # whereas `render` returns one span per message in `wire_messages`. Align from the right!
    aligned_msgs = (
        wire_messages[-len(raw_spans) :] if len(raw_spans) <= len(wire_messages) else wire_messages
    )
    out: list[tuple[str, int, int]] = []
    for msg, span in zip(aligned_msgs, raw_spans):
        if span is None:
            continue
        s, e = int(span[0]), int(span[1])
        if e <= offset_start:
            continue
        rs = max(0, s - offset_start)
        re_ = e - offset_start
        if total_len is not None:
            re_ = min(re_, total_len)
        if re_ > rs:
            out.append((str(msg.get("role", "unknown")), rs, re_))
    return out


def _checked_completion_logprobs(values: list[float | None] | None, count: int) -> list[float]:
    """A missing sampled-token probability cannot be used in a policy ratio."""
    if values is None:
        values = []
    if len(values) != count or any(lp is None or not math.isfinite(lp) for lp in values):
        raise ProviderError("Incomplete or nonfinite sampled-token log probabilities from vLLM", status_code=502)
    return [float(lp) for lp in values]


def _slice_routed_experts_tail(
    wire: dict[str, Any] | None,
    *,
    tail_rows: int,
    logical_start: int,
) -> dict[str, Any] | None:
    """Slice the last `tail_rows` from raw or base64-encoded routed_experts and stamp logical `start`."""
    if wire is None or tail_rows == 0:
        return None
    try:
        shape = list(wire["shape"])
        dtype = np.dtype(wire.get("dtype", "uint8"))
        data = wire["data"]
        if (
            len(shape) != 3
            or any(type(dim) is not int or dim <= 0 for dim in shape)
            or not 0 < tail_rows <= shape[0]
            or dtype.kind not in ("i", "u")
            or not dtype.isnative
        ):
            raise ValueError("incomplete or invalid routing layout")
        size = math.prod(shape) * dtype.itemsize
        if wire.get("encoding") == "raw":
            if not isinstance(data, bytes) or len(data) != size:
                raise ValueError("routing byte length does not match its layout")
            if shape[0] != tail_rows:
                data = data[-math.prod(shape[1:]) * dtype.itemsize * tail_rows :]
                shape[0] = tail_rows
            return {"data": data, "encoding": "raw", "shape": shape, "dtype": dtype.name, "start": int(logical_start)}
        if not isinstance(data, str) or "encoding" in wire:
            raise ValueError("unsupported routing encoding")
        padding = (-size) % 3
        if (
            len(data) != 4 * ((size + 2) // 3)
            or not data.endswith("=" * padding)
            or data[-padding - 1] == "="
        ):
            raise ValueError("routing byte length does not match its layout")
        if shape[0] > tail_rows:
            # Older engines send cumulative histories. Base64 groups three
            # bytes into four characters. Skip complete groups without decoding.
            n = math.prod(shape[1:]) * dtype.itemsize * tail_rows
            groups, offset = divmod(size - n, 3)
            suffix = data[4 * groups :]
            if offset:
                raw = base64.b64decode(suffix, validate=True)
                suffix = base64.b64encode(memoryview(raw)[offset:]).decode("ascii")
            data = suffix
            shape[0] = tail_rows
        # Native per-turn results require no binary re-encoding.
        return {"data": data, "shape": shape, "dtype": dtype.name, "start": int(logical_start)}
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ProviderError("Malformed or incomplete vLLM router replay", status_code=502) from exc


class KVTrainClient(TrainClient):
    """Resumable-session `TrainClient` wired to vLLM `/kv_lab/session/turn`."""

    def __init__(self, config: TrainClientConfig) -> None:
        super().__init__(config)
        self._kv_headers = _kv_headers(resolve_headers(config), resolve_api_key(config))
        root_url = _vllm_root_url(config.base_url)
        self._kv_http = self._make_kv_http(root_url)
        self._kv_http_by_root: dict[str, httpx.AsyncClient] = {root_url: self._kv_http}

    def _make_kv_http(self, root_url: str) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=root_url,
            headers=self._kv_headers,
            timeout=httpx.Timeout(1200.0, connect=30.0),
            limits=httpx.Limits(max_connections=2048, max_keepalive_connections=512),
            trust_env=False,
        )

    def _get_kv_http(self, root_url: str | None) -> httpx.AsyncClient:
        if not root_url:
            return self._kv_http
        normalized = _vllm_root_url(root_url)
        client = self._kv_http_by_root.get(normalized)
        if client is None:
            client = self._make_kv_http(normalized)
            self._kv_http_by_root[normalized] = client
        return client

    async def get_response(
        self,
        dialect: Dialect,
        body: dict,
        sampling: SamplingConfig,
        session_id: str | None = None,
        turn: PendingTurn | None = None,
        headers: Mapping[str, str] | None = None,
        kv_controller: KVSessionController | KVRolloutRegistry | None = None,
        agent_id: str | None = None,
        defer_program_commit: bool = False,
    ) -> Response:
        if kv_controller is None:
            return await super().get_response(
                dialect,
                body,
                sampling,
                session_id=session_id,
                turn=turn,
                headers=headers,
            )

        if isinstance(kv_controller, KVRolloutRegistry):
            ctrl = await kv_controller.get_or_create_agent(agent_id)
            if ctrl._needs_rotation:
                ctrl = await kv_controller.rotate_agent_controller(ctrl.agent_id)
            elif ctrl.session_started and turn is not None:
                if ctrl.leaf_node_id is not None:
                    continues_parked_leaf = (
                        bool(turn.prefix_node_ids)
                        and int(turn.prefix_node_ids[-1]) == int(ctrl.leaf_node_id)
                    )
                else:
                    continues_parked_leaf = turn.previous_renderer_token_ids() is not None
                if not continues_parked_leaf:
                    ctrl = await kv_controller.rotate_agent_controller(ctrl.agent_id)
        else:
            ctrl = kv_controller

        if ctrl._closed:
            raise ProviderError(
                f"KV session {ctrl.session_id!r} for agent {ctrl.agent_id!r} was already closed/released",
                status_code=410,
            )

        if not isinstance(dialect, ChatDialect):
            raise NotImplementedError(
                f"KVTrainClient only supports ChatDialect, got {type(dialect).__name__}."
            )

        if turn is not None:
            prompt = turn.prompt
            tools = turn.tools
        else:
            request = dialect.parse_request(body)
            prompt = request.messages
            tools = request.tools

        wire_tools = [tool_to_wire(t) for t in tools] if tools else None
        wire_messages = [message_to_wire(m) for m in prompt]
        wire_tail = [message_to_wire(m) for m in turn.tail] if turn is not None else []
        model = body["model"]

        sampling_params = {
            "top_k": -1,
            "min_p": 0.0,
            **sampling.model_dump(exclude_none=True),
        }
        chat_template_kwargs = sampling_params.pop("chat_template_kwargs", None)
        sampling_params.pop("cache_salt", None)

        pool = ElasticRendererPool(
            self.config.renderer_model_name or model,
            self.config.renderer,
            chat_template_kwargs=chat_template_kwargs,
            multiplex=self.config.multiplex,
        )

        # Auto-flush any un-committed staged KV edits before starting the next turn
        await ctrl.prepare_next_turn()
        prepared = ctrl._checkpoint()

        prompt_ids: list[int] | None = None
        prompt_attribution: RenderedTokens | None = None
        bridged_turn: PendingTurn | None = None
        vllm_input_ids: list[int]
        rel_msg_spans: list[tuple[str, int, int]] = []
        init_snapshot_id: str | None = None

        async with pool.acquire() as slot:
            renderer = slot.renderer
            mm_token_type_id_map = (
                renderer.mm_token_type_id_map if is_multimodal(renderer) else None
            )
            # Bind tokenizer decoder to controller once so kv.read_text() / kv.find() work
            tokenizer = getattr(renderer, "tokenizer", None) or getattr(renderer, "_tokenizer", None)
            if tokenizer is not None:
                ctrl.bind_decoder(
                    lambda toks, _tok=tokenizer: _tok.decode(toks, skip_special_tokens=False)
                )

            bridge_kwargs: dict[str, Any] = {}
            if getattr(renderer, "supports_previous_tool_call_ids", False):
                bridge_kwargs["previous_tool_call_ids"] = _previous_tool_call_ids(
                    wire_messages, len(wire_tail)
                )

            can_bridge = (
                ctrl.session_started
                and turn is not None
                and _is_valid_incremental_tail(wire_tail)
            )
            previous_ids = turn.previous_renderer_token_ids() if can_bridge else None
            if previous_ids is not None:
                prev_prompt_ids, prev_completion_ids = previous_ids

                def _bridge():
                    return renderer.bridge_to_next_turn(
                        prev_prompt_ids,
                        prev_completion_ids,
                        wire_tail,
                        tools=wire_tools,
                        **bridge_kwargs,
                    )

                bridged = await slot.run(_bridge)
                if bridged is not None:
                    prompt_ids = list(bridged.token_ids)
                    prompt_attribution = bridged
                    bridged_turn = turn

            if prompt_ids is None:
                rendered = await slot.run(
                    lambda: renderer.render(
                        wire_messages,
                        tools=wire_tools,
                        add_generation_prompt=True,
                    )
                )
                prompt_ids = list(rendered.token_ids)
                prompt_attribution = rendered

            # If the session was already started and `bridge_to_next_turn` declined (falling
            # back to full `renderer.render`), check whether `prompt_ids` still starts with
            # the exact parked token prefix. If re-rendering changed any token (e.g. BPE
            # re-tokenization of a prior assistant turn), `graph.py` will fork a new branch
            # at the divergence point; rotating onto a fresh KV session ensures vLLM prefills
            # from token 0 with `logical_re_start = 0` so every node on the new branch gets
            # complete `routed_experts` and an aligned `MutationProgram`.
            if ctrl.session_started and bridged_turn is None:
                if previous_ids is not None:
                    prev_prefix = list(previous_ids[0]) + list(previous_ids[1])
                else:
                    prev_prefix = [
                        t
                        for s in ctrl.program.segments
                        for t in (
                            list(s.input_token_ids)
                            + (
                                list(s.generated_token_ids[:-1])
                                if (s.dropped_trailing_token and s.generated_token_ids)
                                else list(s.generated_token_ids)
                            )
                        )
                    ]
                prefix_matches = (
                    len(prompt_ids) >= len(prev_prefix)
                    and prompt_ids[: len(prev_prefix)] == prev_prefix
                )
                if not prefix_matches:
                    # A renderer may have yielded while a sibling advanced
                    # or replaced this session. Do not rotate that newer state.
                    if prepared != ctrl._checkpoint() or ctrl.staged_ops:
                        raise ProviderError("KV session changed while rendering this turn", status_code=409)
                    if not isinstance(kv_controller, KVRolloutRegistry):
                        raise ProviderError("Rendered prompt diverged from the parked KV session", status_code=409)
                    ctrl = await kv_controller.rotate_agent_controller(ctrl.agent_id)
                    prepared = ctrl._checkpoint()
                    if tokenizer is not None:
                        ctrl.bind_decoder(
                            lambda toks, _tok=tokenizer: _tok.decode(toks, skip_special_tokens=False)
                        )

            stop_token_ids = list(renderer.get_stop_token_ids() or [])
            if stop_token_ids:
                sampling_params["stop_token_ids"] = stop_token_ids

            # Compute exact tokens to feed to vLLM for this turn:
            # - Turn 0 (not started, optionally forked from `init_snapshot_id`): full rendered `prompt_ids`
            # - Turn >= 1 (resuming parked session): `[pending_trailing_token] + delta_after_prev`
            if not ctrl.session_started:
                vllm_input_ids = list(prompt_ids)
                init_snapshot_id = ctrl.init_snapshot_id
                rel_msg_spans = _extract_relative_message_spans(
                    wire_messages,
                    prompt_attribution,
                    offset_start=0,
                    total_len=len(vllm_input_ids),
                )
                logical_re_start = 0
                snapshot_re_start = len(ctrl.live_tokens)
            else:
                if bridged_turn is not None and previous_ids is not None:
                    prev_total = len(previous_ids[0]) + len(previous_ids[1])
                else:
                    prev_total = sum(
                        len(s.input_token_ids) + max(0, len(s.generated_token_ids) - 1)
                        for s in ctrl.program.segments
                    ) + (1 if ctrl.pending_trailing_token is not None else 0)
                delta_after_prev = list(prompt_ids[prev_total:])
                if ctrl.pending_trailing_token is not None:
                    vllm_input_ids = [ctrl.pending_trailing_token, *delta_after_prev]
                    msg_offset = max(prev_total - 1, 0)
                else:
                    vllm_input_ids = delta_after_prev
                    msg_offset = prev_total
                rel_msg_spans = _extract_relative_message_spans(
                    wire_messages,
                    prompt_attribution,
                    offset_start=msg_offset,
                    total_len=len(vllm_input_ids),
                )
                logical_re_start = msg_offset
                snapshot_re_start = len(ctrl.live_tokens)

            # Enforce optional harness-level live KV cap (decoupled from vllm max_model_len)
            is_compaction_summary = False
            safe_limit: int | None = None
            if ctrl.kv_live_limit_tokens is not None:
                safe_limit = max(1, ctrl.kv_live_limit_tokens - 2)
                next_live = len(ctrl.live_tokens) + len(vllm_input_ids)
                _no_tools_or_none = (body.get("tool_choice") == "none") or (not body.get("tools"))
                _msgs = body.get("messages") or []
                _last_u = str((_msgs[-1].get("content") if _msgs and isinstance(_msgs[-1], dict) else "") or "").lower()
                _looks_like_compact_prompt = any(w in _last_u for w in ("summar", "compact", "checkpoint"))
                is_compaction_summary = (
                    ctrl.kv_fallback_compaction
                    and _no_tools_or_none
                    and (ctrl.awaiting_emergency_compaction or _looks_like_compact_prompt)
                )
                if is_compaction_summary:
                    ctrl.awaiting_emergency_compaction = True
                if not is_compaction_summary:
                    if next_live >= safe_limit:
                        if ctrl.kv_fallback_compaction:
                            ctrl.awaiting_emergency_compaction = True
                        else:
                            ctrl.live_limit_exceeded = True
                        raise ProviderError(
                            f"maximum context length ({ctrl.kv_live_limit_tokens}) exceeded: "
                            f"live KV has {len(ctrl.live_tokens)} tokens + {len(vllm_input_ids)} new = {next_live}",
                            status_code=400,
                        )
                    ctrl.awaiting_emergency_compaction = False
                    remaining = safe_limit - next_live
                    cur_max = sampling_params.get("max_tokens")
                    if cur_max is None or int(cur_max) > remaining:
                        sampling_params["max_tokens"] = max(1, remaining)
                else:
                    # Emergency compaction summary turn: bypass the soft live-KV cap
                    # (still bounded by vLLM's real max_model_len) so summarization
                    # succeeds cleanly before the session rotates to a fresh KV cache.
                    cur_max = sampling_params.get("max_tokens")
                    if cur_max is None or (isinstance(cur_max, (int, float)) and int(cur_max) > 2048):
                        sampling_params["max_tokens"] = 2048

            # Call vLLM resumable session turn endpoint while marking agent GENERATING.
            # When `defer_program_commit=True`, keep `ctrl.state = "GENERATING"` until
            # `InterceptionServer` atomically commits or discards the turn so concurrent
            # sibling agents cannot observe `live_tokens` ahead of `program.segments`.
            # Re-check `ctrl._closed` right before transitioning to `GENERATING` (no `await`
            # between check and state flip) so a concurrent `release()` cannot race in.
            if ctrl._closed:
                raise ProviderError(
                    f"KV session {ctrl.session_id!r} for agent {ctrl.agent_id!r} was closed/released before turn",
                    status_code=410,
                )
            async with ctrl._lock:
                ctrl._require_parked(unlocked=False)
                if prepared != ctrl._checkpoint() or ctrl.staged_ops:
                    raise ProviderError("KV session changed while rendering this turn", status_code=409)
                expected_turn_idx = len(ctrl.program.segments)
                ctrl.state = "GENERATING"
            returned_ok = False
            sent = False
            try:
                try:
                    turn_payload: dict[str, Any] = {
                        "session_id": ctrl.session_id,
                        "token_ids": vllm_input_ids,
                        "sampling_params": sampling_params,
                        "return_routed_experts": True,
                        "routed_experts_per_turn": True,
                        "snapshot_routed_experts_start": snapshot_re_start,
                        "expected_turn_idx": expected_turn_idx,
                    }
                    if init_snapshot_id is not None:
                        turn_payload["init_snapshot_id"] = init_snapshot_id
                    kv_http = self._get_kv_http(ctrl.vllm_root)
                    with ctrl._turn_request():
                        sent = True
                        http_resp = await kv_http.post("/kv_lab/session/turn", json=turn_payload)
                    if ctrl._closed:
                        raise ProviderError("KV session closed while waiting for a turn", status_code=410)
                    if http_resp.status_code >= 400:
                        if http_resp.status_code == 400 and "maximum context length" in http_resp.text.lower():
                            sent = False  # refused before the streaming request changed
                            if ctrl.kv_fallback_compaction:
                                ctrl.awaiting_emergency_compaction = True
                            else:
                                ctrl.live_limit_exceeded = True
                        raise ProviderError(
                            f"vLLM /kv_lab/session/turn failed ({http_resp.status_code}): {http_resp.text}",
                            status_code=http_resp.status_code,
                        )
                    turn_data = _kv_result(http_resp)
                except ProviderError:
                    raise
                except Exception as exc:
                    raise ProviderError(f"vLLM /kv_lab/session/turn error: {exc}", status_code=502) from exc

                completion_ids = [int(t) for t in turn_data["completion_ids"]]
                completion_logprobs = _checked_completion_logprobs(
                    turn_data.get("completion_logprobs"), len(completion_ids)
                )

                parsed = renderer.parse_response(
                    completion_ids,
                    prompt_ids=list(prompt_ids),
                    tools=wire_tools,
                )

                finish_reason = turn_data.get("finish_reason") or "stop"
                ok_tool_calls = [
                    tc for tc in parsed.tool_calls if tc.status == ToolCallParseStatus.OK
                ]
                if ok_tool_calls and finish_reason == "stop":
                    finish_reason = "tool_calls"

                # Slice routed_experts to exact computed token count for this turn segment
                n_comp_turn = len(vllm_input_ids) + max(0, len(completion_ids) - 1)
                # The physical cursor can be much shorter than the renderer
                # prefix after evictions, and longer after a fork or import.
                cursor = turn_data.get("num_computed_tokens")
                if turn_data.get("session_id", ctrl.session_id) != ctrl.session_id or (
                    cursor is not None and cursor != snapshot_re_start + n_comp_turn
                ):
                    raise ProviderError("vLLM returned an unexpected parked KV cursor or session", status_code=409)
                routed_experts = _slice_routed_experts_tail(
                    turn_data.get("routed_experts"),
                    tail_rows=n_comp_turn,
                    logical_start=logical_re_start,
                )

                # Guard against out-of-sync / duplicate turn_idx before mutating MutationProgram
                returned_turn_idx = int(turn_data.get("turn_idx", expected_turn_idx))
                if returned_turn_idx != expected_turn_idx:
                    raise ProviderError(
                        f"vLLM /kv_lab/session/turn returned out-of-sync turn_idx={returned_turn_idx} "
                        f"(expected {expected_turn_idx}) for session {ctrl.session_id!r}",
                        status_code=409,
                    )

                # True live KV prompt tokens attended to on this turn (post-eviction).
                # Reporting live KV length in `usage.prompt_tokens` ensures harness
                # compaction fallback (`summarize_at_tokens`) triggers only when LIVE KV
                # approaches the ceiling, rather than firing falsely on already-evicted history.
                live_cached_tokens = len(ctrl.live_tokens)
                live_prompt_tokens = live_cached_tokens + len(vllm_input_ids)

                # Record completed turn on KVSessionController (updates live spans + MutationProgram)
                ctrl.record_turn(
                    turn_idx=returned_turn_idx,
                    vllm_input_token_ids=vllm_input_ids,
                    completion_ids=completion_ids,
                    completion_logprobs=completion_logprobs,
                    message_spans=rel_msg_spans,
                    free_blocks=turn_data.get("free_blocks"),
                    defer_program_commit=defer_program_commit,
                )
                if (
                    ctrl.kv_fallback_compaction
                    and not is_compaction_summary
                    and safe_limit is not None
                    and finish_reason == "length"
                    and live_prompt_tokens + len(completion_ids) >= safe_limit
                ):
                    ctrl.awaiting_emergency_compaction = True

                result = {
                    "request_id": str(turn_data.get("internal_req_id") or ctrl.session_id),
                    "usage": {
                        "prompt_tokens": live_prompt_tokens,
                        "completion_tokens": len(completion_ids),
                        "total_tokens": live_prompt_tokens + len(completion_ids),
                        "prompt_tokens_details": {"cached_tokens": live_cached_tokens},
                    },
                    "prompt_ids": prompt_ids,
                    "renderer_prompt_ids": None,
                    "mm_placeholders": None,
                    "completion_ids": completion_ids,
                    "completion_logprobs": completion_logprobs,
                    "sampler_support": None,
                    "content": parsed.content,
                    "reasoning_content": parsed.reasoning_content,
                    "tool_calls": parsed.tool_calls,
                    "finish_reason": finish_reason,
                    "reasoning_complete": parsed.reasoning_complete,
                    "routed_experts": routed_experts,
                    "weight_versions": turn_data.get("weight_versions"),
                    "multi_modal_data": None,
                    "prompt_attribution": prompt_attribution,
                }
                response = response_from_generate(
                    result, model, bridged_turn, mm_token_type_id_map
                )
                response.raw = serialize_completion(response, model)
                returned_ok = True
            finally:
                if not returned_ok:
                    # A transport failure, malformed result, or renderer error
                    # may leave the remote session one turn ahead of the trace.
                    if sent:
                        ctrl._needs_rotation = True
                    if defer_program_commit:
                        ctrl.discard_pending_turn()
                    elif not ctrl._closed:
                        ctrl.state = "IDLE_PARKED"
                elif not defer_program_commit and not ctrl._closed:
                    ctrl.state = "IDLE_PARKED"

        return response

    async def close(self) -> None:
        for client in list(self._kv_http_by_root.values()):
            await client.aclose()
        self._kv_http_by_root.clear()
        await super().close()
