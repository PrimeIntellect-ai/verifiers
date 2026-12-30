"""Train client: renders prompts to token ids and calls a vLLM generate endpoint."""

import asyncio
import base64
import hashlib
import json
import os
import threading
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, ClassVar, TypeVar

import numpy as np
from openai import OpenAIError
from openai.types import CompletionUsage
from renderers import (
    RenderedTokens,
    Renderer,
    RendererConfig,
    render_order,
)
from renderers.base import MediaPlaceholder, ToolCallParseStatus, is_multimodal

from verifiers.v1.clients.base import build_async_openai
from verifiers.v1.clients.client import SESSION_ID_HEADER, Client
from verifiers.v1.clients.generate import OverlongPromptError, generate
from verifiers.v1.configs.client import TrainClientConfig
from verifiers.v1.configs.sampling import SamplingConfig
from verifiers.v1.dialects import FINISH_REASONS, ChatDialect, Dialect
from verifiers.v1.dialects.chat import message_to_wire
from verifiers.v1.errors import ProviderError, model_error
from verifiers.v1.graph import PendingTurn
from verifiers.v1.types import (
    AssistantMessage,
    FinishReason,
    Response,
    SamplerSupport,
    Tool,
    ToolCall,
    TurnTokens,
    Usage,
    WeightVersionSpan,
)
from verifiers.v1.utils.aio import loop_lock, loop_resource, run_shielded
from verifiers.v1.utils.logging import get_logger, isolated

logger = get_logger(__name__)

T = TypeVar("T")


def tool_to_wire(tool: Tool) -> dict:
    if tool.type != "function" or tool.namespace:
        raise NotImplementedError(
            "The renderer client only supports unnamespaced function tools."
        )
    function: dict = {
        "name": tool.name,
        "description": tool.description,
        "parameters": tool.parameters,
    }
    if tool.strict is not None:
        function["strict"] = tool.strict
    return {"type": "function", "function": function}


def serialize_completion(response: Response, model: str) -> dict:
    """A vf `Response` -> an OpenAI chat.completion dict the program's SDK expects. The renderer
    sets this on `Response.raw` (it generates, so has no provider response to relay)."""
    message: dict = {"role": "assistant", "content": response.message.content}
    if response.message.reasoning_content is not None:
        message["reasoning_content"] = response.message.reasoning_content
    if response.message.tool_calls:
        message["tool_calls"] = [
            {
                "id": c.id,
                "type": c.type,
                c.type: {
                    "name": c.name,
                    **({"namespace": c.namespace} if c.namespace else {}),
                    "input" if c.type == "custom" else "arguments": c.arguments,
                },
            }
            for c in response.message.tool_calls
        ]
    usage: dict | None = None
    if response.usage:
        # Usage is validated earlier in the pipeline; building its wire dict directly saves time.
        usage = {
            "completion_tokens": response.usage.completion_tokens,
            "prompt_tokens": response.usage.input_tokens,
            "total_tokens": response.usage.total_tokens,
        }
        if response.usage.reasoning_tokens is not None:
            usage["completion_tokens_details"] = {
                "reasoning_tokens": response.usage.reasoning_tokens
            }
        if response.usage.cached_input_tokens is not None:
            usage["prompt_tokens_details"] = {
                "cached_tokens": response.usage.cached_input_tokens
            }
    return {
        "id": response.id or "vf-intercept",
        "object": "chat.completion",
        "created": response.created,
        "model": response.model or model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": response.finish_reason or "stop",
            }
        ],
        "usage": usage,
    }


def response_from_generate(
    result: dict,
    model: str,
    attribution: RenderedTokens,
    bridged_turn: PendingTurn | None = None,
    mm_token_type_id_map: dict[int, int] | None = None,
) -> Response:
    """Parse a `generate` result dict into a typed `Response`,
    mirroring `dialects.chat.response_from_wire` (plus the token encoding).
    `attribution` is the rendered or bridged prompt that was sent."""
    finish: FinishReason = (
        result["finish_reason"]
        if result.get("finish_reason") in FINISH_REASONS
        else None
    )
    tool_calls = [
        ToolCall(
            id=tc.id or f"call_{i}",
            name=tc.name,
            arguments=tc.arguments
            if isinstance(tc.arguments, str)
            else json.dumps(tc.arguments or {}),
        )
        for i, tc in enumerate(result.get("tool_calls") or [])
        if getattr(tc, "name", None)
        # TODO: we need a better way for renderers to expose this
        and getattr(tc, "status", None) != ToolCallParseStatus.UNKNOWN_TOOL
    ] or None
    # The renderer tokenizes into lists; the turn's streams hold one array each from here on.
    prompt_ids = np.asarray(result.get("prompt_ids") or (), dtype=np.int32)
    completion_ids = np.asarray(result.get("completion_ids") or (), dtype=np.int32)
    renderer_prompt_ids = result.get("renderer_prompt_ids")
    completion_logprobs = result.get("completion_logprobs")
    # Per-message token spans (the renderer's attribution) let the trace graph store each
    # message's tokens once; carried transiently on TurnTokens and consumed by turn.commit().
    if bridged_turn is not None:
        message_spans = bridged_turn.prompt_message_spans(attribution)
    else:
        message_spans = attribution.message_token_spans()
    raw_mm_placeholders = result.get("mm_placeholders")
    mm_placeholders = (
        sorted(
            (placeholder["offset"], placeholder["length"])
            for ranges in raw_mm_placeholders.values()
            for placeholder in ranges
        )
        if raw_mm_placeholders is not None
        else None
    )
    return Response(
        id=result.get("request_id", ""),
        created=0,
        model=model,
        message=AssistantMessage(
            content=result.get("content") or None,
            reasoning_content=result.get("reasoning_content") or None,
            tool_calls=tool_calls,
        ),
        finish_reason=finish,
        # Require provider usage to preserve cache and reasoning accounting.
        usage=Usage.from_openai(CompletionUsage.model_validate(result["usage"])),
        # The streams are already typed arrays, so skip revalidation.
        tokens=TurnTokens.model_construct(
            prompt_ids=prompt_ids,
            renderer_prompt_ids=np.asarray(renderer_prompt_ids, dtype=np.int32)
            if renderer_prompt_ids is not None
            else None,
            bridged=bridged_turn is not None,
            completion_ids=completion_ids,
            completion_logprobs=np.asarray(
                () if completion_logprobs is None else completion_logprobs,
                dtype=np.float32,
            ),
            message_spans=message_spans,
            is_content=np.asarray(attribution.is_content, dtype=np.bool_),
            mm_placeholders=mm_placeholders,
            mm_token_type_id_map=mm_token_type_id_map,
            routed_experts=result.get("routed_experts"),
            sampler_support=SamplerSupport.from_response(support)
            if (support := result.get("sampler_support")) is not None
            else None,
            weight_versions=[WeightVersionSpan(**span) for span in spans]
            if (spans := result.get("weight_versions"))
            else None,
        ),
    )


def _is_valid_incremental_tail(messages: list[dict[str, Any]]) -> bool:
    """Let the renderer extend append-only tool results and user messages."""
    return bool(messages) and all(
        message.get("role") in ("tool", "user") for message in messages
    )


def _previous_tool_call_ids(
    messages: list[dict[str, Any]], tail_length: int
) -> list[str] | None:
    """IDs of the tool calls of the assistant message the tail extends, if it is one."""
    index = len(messages) - tail_length - 1
    if index < 0 or messages[index].get("role") != "assistant":
        return None
    return [
        str(call.get("id") or "") for call in messages[index].get("tool_calls") or []
    ]


def _has_multimodal_content(messages) -> bool:
    for message in messages:
        content = getattr(message, "content", None)
        if not isinstance(content, list):
            continue
        if any(getattr(part, "type", None) == "image_url" for part in content):
            return True
    return False


@dataclass
class RendererSlot:
    """One renderer and the rollouts currently holding it. Encoding mutates a fast
    tokenizer's state, so `run` serializes encode-side work (render, bridge) before
    entering the worker thread so waiters do not park executor threads; decode-side
    work is a pure read and needs neither the lock nor the hop."""

    renderer: Renderer
    load: int = 0
    _thread_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _locks: dict[asyncio.AbstractEventLoop, asyncio.Lock] = field(
        default_factory=dict, repr=False
    )

    async def run(self, fn: Callable[[], T]) -> T:
        def locked() -> T:
            with self._thread_lock:
                return fn()

        async with loop_resource(self._locks, asyncio.Lock):
            # Wait for the worker thread before releasing the lock. Cancelling `to_thread`
            # does not stop the running thread, which is still mutating the tokenizer.
            return await run_shielded(asyncio.to_thread(locked))


class ElasticRendererPool:
    """Process-shared renderers, multiplexed and auto-growing. A pool object is a cheap
    per-client view: the renderers themselves are the shared state, keyed by what builds
    them, so every client with the same build inputs works one list."""

    _renderers: ClassVar[dict[tuple, list[RendererSlot]]] = {}
    """The process's renderers, keyed by build inputs. Renderers must outlive loops
    and clients, so the shared state lives on the type — and needs no `start`/`stop`:
    a renderer is pure memory."""

    _locks: ClassVar[dict[asyncio.AbstractEventLoop, dict[tuple, asyncio.Lock]]] = {}
    """Per-loop, per-key single-flight lock for `grow`: an asyncio lock binds to one loop,
    while renderers outlive loops. Closed loops are evicted on miss."""

    def __init__(
        self,
        renderer_model: str,
        config: RendererConfig | None,
        *,
        chat_template_kwargs: Mapping[str, Any] | None = None,
        multiplex: int,
    ) -> None:
        self.renderer_model = renderer_model
        self.config = config
        self.chat_template_kwargs = chat_template_kwargs
        self.multiplex = multiplex
        self.key = (
            renderer_model,
            config.model_dump_json() if config is not None else None,
            json.dumps(dict(chat_template_kwargs), sort_keys=True)
            if chat_template_kwargs
            else None,
        )
        self.renderers = self._renderers.setdefault(self.key, [])

    def _pick(self) -> RendererSlot | None:
        slot = min(self.renderers, key=lambda slot: slot.load, default=None)
        return slot if slot is not None and slot.load < self.multiplex else None

    def _lock(self) -> asyncio.Lock:
        return loop_lock(self._locks, self.key)

    async def _grow_locked(self) -> RendererSlot:
        if (slot := self._pick()) is not None:
            return slot
        from renderers import create_renderer
        from renderers.base import load_tokenizer

        def build():
            return create_renderer(
                load_tokenizer(self.renderer_model),
                self.config,
                chat_template_kwargs=self.chat_template_kwargs,
            )

        slot = RendererSlot(await asyncio.to_thread(build))
        self.renderers.append(slot)
        with isolated():
            logger.info(
                "Grew renderer pool to %d renderer(s) multiplex=%d",
                len(self.renderers),
                self.multiplex,
            )
        return slot

    def warm(self) -> None:
        """Start building the first renderer if none exists, so the tokenizer loads while
        the rollout provisions rather than in front of its first turn. A no-op off the
        event loop — `acquire` builds on demand anyway."""
        if self.renderers:
            return
        try:
            task = asyncio.get_running_loop().create_task(self.grow())
        except RuntimeError:
            return
        # A failed warm is not an event: acquire retries the build and surfaces the error.
        task.add_done_callback(lambda t: t.cancelled() or t.exception())

    async def grow(self) -> RendererSlot:
        """A renderer with spare capacity — reuse the least-loaded one under `multiplex`,
        else load one more tokenizer on a thread. Single-flight per key: concurrent cold
        acquires wait for one build instead of stacking tokenizers."""
        if (slot := self._pick()) is not None:
            return slot
        async with self._lock():
            return await self._grow_locked()

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[RendererSlot]:
        """A renderer to render this turn with, growing the pool when every one already
        carries `multiplex` rollouts. The slot is held for the turn, so `load` counts
        rollouts in flight rather than renders in progress."""
        slot = self._pick()
        if slot is not None:
            slot.load += 1
        else:
            async with self._lock():
                slot = await self._grow_locked()
                slot.load += 1
        try:
            yield slot
        finally:
            slot.load -= 1


_PREFIX_ROUTING_ENV = "PRIME_ENFORCE_PREFIX_ROUTING"
_PREFIX_ROUTING_TAIL_ENV = "PRIME_PREFIX_ROUTING_TAIL_WINDOW"
_DEFAULT_PREFIX_ROUTING_TAIL = 1088
_MAX_TRACKED_ROUTING_SESSIONS = 16384


def _prefix_lineage_hash(
    nodes: tuple[int, ...], lens: tuple[int, ...], cutoff: int
) -> str:
    h = hashlib.blake2b(digest_size=8)
    pos = 0
    for nid, nlen in zip(nodes, lens):
        take = min(nlen, cutoff - pos)
        if take <= 0:
            break
        h.update(f"{nid}:{take};".encode())
        pos += take
        if pos >= cutoff:
            break
    return h.hexdigest()


def _common_prefix_len(
    prev: tuple[tuple[int, ...], tuple[int, ...], int] | None,
    cur_nodes: tuple[int, ...],
    cur_lens: tuple[int, ...],
    n_valid: int,
) -> int:
    if prev is None:
        return 0
    prev_nodes, prev_lens, prev_n_valid = prev
    common = 0
    for pn, pl, cn, cl in zip(prev_nodes, prev_lens, cur_nodes, cur_lens):
        if pn != cn or pl != cl:
            break
        common += cl
    return min(common, prev_n_valid, n_valid)


def _slice_prefix_routes(
    turn: PendingTurn, prompt_ids: list[int], start: int, n_valid: int
) -> tuple[str, int, str] | None:
    """Verify prefix token alignment on [start : n_valid) and slice E1[start : n_valid) in one pass."""
    chunks: list[np.ndarray] = []
    pos = 0
    for nid in turn.prefix_node_ids:
        node = turn.trace.nodes[nid]
        if node.routed_experts is None:
            return None
        toks = np.asarray(node.token_ids, dtype=np.int64)
        n_len = min(len(toks), node.routed_experts.shape[0])
        if pos == 0 and n_len > 0 and int(prompt_ids[0]) != int(toks[0]):
            return None
        if pos + n_len > start and pos < n_valid:
            lo, hi = max(0, start - pos), min(n_len, n_valid - pos)
            if not np.array_equal(
                np.asarray(prompt_ids[pos + lo : pos + hi], dtype=np.int64),
                toks[lo:hi],
            ):
                return None
            chunks.append(node.routed_experts[lo:hi])
        pos += n_len
        if pos >= n_valid:
            break
    if pos < n_valid or not chunks:
        return None
    arr = np.ascontiguousarray(
        chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)
    )
    return base64.b64encode(arr.tobytes()).decode("ascii"), arr.shape[0], arr.dtype.name


class TrainClient(Client):
    """Renders prompts to token ids and calls a vLLM `/inference/v1/generate` engine.

    Owned by the interception server and shared by the rollouts it multiplexes: they reuse
    its engine connection pool, and each turn takes a slot on the shared
    `ElasticRendererPool`."""

    def __init__(self, config: TrainClientConfig) -> None:
        self.config = config
        self.client = build_async_openai(config)
        self._forced_routes_sent: OrderedDict[
            str, tuple[tuple[int, ...], tuple[int, ...], int]
        ] = OrderedDict()
        # The per-request model is only known at call time; a config that pins the renderer
        # model can warm now, which is every training run (prime-rl always pins it).
        if config.renderer_model_name is not None:
            ElasticRendererPool(
                config.renderer_model_name,
                config.renderer,
                multiplex=config.multiplex,
            ).warm()

    def _renderer_pool(
        self, model: str, chat_template_kwargs: Mapping[str, Any] | None
    ) -> ElasticRendererPool:
        return ElasticRendererPool(
            self.config.renderer_model_name or model,
            self.config.renderer,
            chat_template_kwargs=chat_template_kwargs,
            multiplex=self.config.multiplex,
        )

    async def order_request(
        self, dialect: Dialect, body: dict, sampling: SamplingConfig
    ) -> dict:
        messages = body.get("messages")
        if not isinstance(dialect, ChatDialect) or not isinstance(messages, list):
            return body
        chat_template_kwargs = sampling.model_dump(exclude_none=True).get(
            "chat_template_kwargs"
        )
        async with self._renderer_pool(
            body["model"], chat_template_kwargs
        ).acquire() as slot:
            order = render_order(slot.renderer, messages)
        if order is None or order == sorted(order):
            return body
        return {**body, "messages": [messages[i] for i in order]}

    async def get_response(
        self,
        dialect: Dialect,
        body: dict,
        sampling: SamplingConfig,
        session_id: str | None = None,
        turn: PendingTurn | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> Response:
        # The renderer tokenizes the typed prompt for training (it needs per-token ids + logprobs
        # back), so it can't forward the raw request — it parses `body` via the dialect and renders
        # it with a chat template.
        if not isinstance(dialect, ChatDialect):
            # The renderer renders a chat template, so it's only validated for chat-completions
            # input; other dialects' semantics (Responses reasoning items, Anthropic thinking) may
            # not round-trip faithfully through chat-template tokenization. Refuse them explicitly.
            raise NotImplementedError(
                f"The renderer client only supports the chat-completions dialect, got "
                f"{type(dialect).__name__}. Use the proxy client for this dialect, or add "
                f"renderer support for it."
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
        prompt_attribution: RenderedTokens | None = None
        model = body["model"]
        # Neutral defaults stop vLLM from applying the model's generation_config
        # top_k/min_p, so the sampled distribution is the one the trainer replays.
        sampling_params = {
            "top_k": -1,
            "min_p": 0.0,
            **sampling.model_dump(exclude_none=True),
        }
        chat_template_kwargs = sampling_params.pop("chat_template_kwargs", None)
        cache_salt = sampling_params.pop("cache_salt", None)
        pool = self._renderer_pool(model, chat_template_kwargs)
        bridged_turn: PendingTurn | None = None

        async with pool.acquire() as slot:
            renderer = slot.renderer
            mm_token_type_id_map = (
                renderer.mm_token_type_id_map if is_multimodal(renderer) else None
            )
            has_images = _has_multimodal_content(prompt)
            if has_images and not is_multimodal(renderer):
                raise NotImplementedError(
                    f"{type(renderer).__name__} does not support images"
                )
            bridge_kwargs: dict[str, Any] = {}
            if getattr(renderer, "supports_previous_tool_call_ids", False):
                # Templates that order tool results by the assistant's calls need the call
                # IDs, which the sampled tokens do not carry.
                bridge_kwargs["previous_tool_call_ids"] = _previous_tool_call_ids(
                    wire_messages, len(wire_tail)
                )
            # Only build the O(context) previous token stream for a bridgeable tail.
            can_bridge = turn is not None and _is_valid_incremental_tail(wire_tail)
            previous_ids = turn.previous_renderer_token_ids() if can_bridge else None
            if previous_ids is not None:
                previous_prompt_ids, previous_completion_ids = previous_ids

                def bridge():
                    return renderer.bridge_to_next_turn(
                        previous_prompt_ids,
                        previous_completion_ids,
                        wire_tail,
                        tools=wire_tools,
                        **bridge_kwargs,
                    )

                prompt_attribution = await slot.run(bridge)
                if prompt_attribution is not None:
                    bridged_turn = turn
                    sampling_params["routed_experts_prompt_start"] = max(
                        turn.path_len - 1, 0
                    )

            def render() -> RenderedTokens:
                return renderer.render(
                    wire_messages, tools=wire_tools, add_generation_prompt=True
                )

            media: list[MediaPlaceholder] = []
            if prompt_attribution is None:
                prompt_attribution = await slot.run(render)
                media = prompt_attribution.media
            elif has_images:
                # A bridge lists only the images of the tail; the engine needs all of them.
                media = (await slot.run(render)).media

            pending_routing: (
                tuple[str, tuple[int, ...], tuple[int, ...], int] | None
            ) = None
            if (
                os.environ.get(_PREFIX_ROUTING_ENV) == "1"
                and turn is not None
                and turn.prefix_node_ids
            ):
                n_valid = max(turn.path_len - 1, 0)
                if n_valid > 0 and len(prompt_attribution.token_ids) >= n_valid:
                    sid = session_id or f"trace-{id(turn.trace)}"
                    cur_nodes = tuple(turn.prefix_node_ids)
                    cur_lens = tuple(
                        len(turn.trace.nodes[nid].token_ids) for nid in cur_nodes
                    )
                    tail_w = int(
                        os.environ.get(
                            _PREFIX_ROUTING_TAIL_ENV, str(_DEFAULT_PREFIX_ROUTING_TAIL)
                        )
                    )
                    common = _common_prefix_len(
                        self._forced_routes_sent.get(sid), cur_nodes, cur_lens, n_valid
                    )
                    tail_start = (n_valid // tail_w) * tail_w if tail_w > 0 else n_valid
                    delta_start = min(common, tail_start)
                    sliced = _slice_prefix_routes(
                        turn, prompt_attribution.token_ids, delta_start, n_valid
                    )
                    if sliced is not None:
                        b64, n_delta, dtype = sliced
                        cur_hash = _prefix_lineage_hash(cur_nodes, cur_lens, n_valid)
                        base_hash = (
                            _prefix_lineage_hash(cur_nodes, cur_lens, delta_start)
                            if delta_start > 0
                            else None
                        )
                        extra_args = {
                            **(sampling_params.get("extra_args") or {}),
                            "prl_forced_routes": b64,
                            "prl_forced_routes_n": n_delta,
                            "prl_forced_routes_start": delta_start,
                            "prl_forced_routes_sid": sid,
                            "prl_forced_routes_hash": cur_hash,
                            "prl_forced_routes_dtype": dtype,
                        }
                        if base_hash is not None:
                            extra_args["prl_forced_routes_base_hash"] = base_hash
                        sampling_params["extra_args"] = extra_args
                        pending_routing = (sid, cur_nodes, cur_lens, n_valid)

            try:
                result = await generate(
                    client=self.client,
                    renderer=renderer,
                    model=model,
                    prompt_ids=prompt_attribution.token_ids,
                    media=media,
                    tools=wire_tools,
                    sampling_params=sampling_params,
                    cache_salt=cache_salt,
                    extra_headers={SESSION_ID_HEADER: session_id}
                    if session_id
                    else None,
                )
            except OverlongPromptError as e:
                if pending_routing is not None:
                    self._forced_routes_sent.pop(pending_routing[0], None)
                # The renderer's pre-flight overflow never reached the provider: a
                # deterministic 400, so the harness SDK never retries it.
                raise ProviderError(str(e), status_code=400) from e
            except OpenAIError as e:
                if pending_routing is not None:
                    self._forced_routes_sent.pop(pending_routing[0], None)
                raise model_error(e) from e
            except Exception:
                if pending_routing is not None:
                    self._forced_routes_sent.pop(pending_routing[0], None)
                raise
            if pending_routing is not None:
                sid, cur_nodes, cur_lens, nv = pending_routing
                self._forced_routes_sent[sid] = (cur_nodes, cur_lens, nv)
                self._forced_routes_sent.move_to_end(sid)
                while len(self._forced_routes_sent) > _MAX_TRACKED_ROUTING_SESSIONS:
                    self._forced_routes_sent.popitem(last=False)
        response = response_from_generate(
            result, model, prompt_attribution, bridged_turn, mm_token_type_id_map
        )
        # No provider response to relay (we generated), so serialize one for the program; the
        # interception server hands `Response.raw` back regardless of client.
        response.raw = serialize_completion(response, model)
        return response

    async def close(self) -> None:
        await self.client.close()
