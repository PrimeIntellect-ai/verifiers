"""Per-rollout state shared by the interception server's request handlers.

Before returning a response, gate_tool_calls records a policy verdict per call.
decide_tool serves it at dispatch. rewrite_request pins each rewritten result to
its issuing turn so replaying the original history cannot fork the model graph.
"""

import asyncio
import contextlib
import copy
import hashlib
import inspect
import json
import re
import secrets
import time
from collections import Counter
from collections.abc import (
    Awaitable,
    Callable,
    Coroutine,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from functools import cached_property
from itertools import chain
from typing import TYPE_CHECKING, Any, Literal, TypeVar, get_origin, get_type_hints

from pydantic import BaseModel, TypeAdapter

from verifiers.v1 import graph
from verifiers.v1.clients import Client, ModelContext, ModelRoute
from verifiers.v1.configs.harness import DialectName
from verifiers.v1.configs.runtime import NetworkPolicyConfig
from verifiers.v1.dialects.base import CAPABILITY_NOTICE
from verifiers.v1.errors import HarnessError, RolloutError, TaskError
from verifiers.v1.harnesses.utils.compaction import (
    CODEX_COMPACTION_PROMPT,
    POST_COMPACTION_FRAMING,
    bound_tool_message,
)
from verifiers.v1.runtimes.execution import ExecutionConnection
from verifiers.v1.trace import InterceptRecord, ModelCall, Trace
from verifiers.v1.types import (
    AssistantMessage,
    Message,
    Messages,
    Request,
    Response,
    TextContentPart,
    ToolCall,
    ToolMessage,
    UserMessage,
    content_text,
)
from verifiers.v1.utils.decorators import discover_decorated, invoke
from verifiers.v1.utils.logging import LogScope, current_scope, enter_scope, get_logger

if TYPE_CHECKING:
    from verifiers.v1.harness import Harness
    from verifiers.v1.task import Task

logger = get_logger(__name__)

MESSAGES_ADAPTER = TypeAdapter(Messages)
ToolResultKey = tuple[int | str, str]
# These Codex releases give brokered calls an exec-prefixed v4 UUID.
_CODEX_NESTED_ID = re.compile(
    r"exec-[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}"
)
_LEGACY_TERMINAL_STATUSES = frozenset(
    {"Script completed", "Script failed", "Script terminated"}
)
_LEGACY_RUNNING_PREFIX = "Script running with cell ID "
StopVerdict = tuple[str, dict[str, Any]]
PendingRewrite = tuple[int | None, InterceptRecord]
HookT = TypeVar("HookT", Request, Response, bool)


def _hook_name(fn: Callable) -> str:
    return getattr(fn, "__name__", type(fn).__name__)


def hook_boundary(handler: Callable, *, allow_trace: bool) -> type:
    """Select a hook boundary solely from its annotated parameters."""
    hints = get_type_hints(handler)
    annotations = [
        get_origin(hints[name]) or hints[name]
        for name in inspect.signature(handler).parameters
        if name in hints
    ]
    boundaries = [kind for kind in annotations if kind in (Request, Response)]
    if len(boundaries) == 1 and annotations.count(Trace) <= 1:
        return boundaries[0]
    if not boundaries and allow_trace and annotations.count(Trace) == 1:
        return Trace
    expected = "Request, Response, or Trace" if allow_trace else "Request or Response"
    raise TypeError(f"{_hook_name(handler)} must have exactly one {expected} parameter")


def unpack_hook(result: object, expected: type[HookT]) -> tuple[HookT, dict[str, Any]]:
    """Unpack `value` or `(value, metadata)` returned by an `@intercept` or `@stop` hook."""
    match result:
        case (value, Mapping() as info) if all(isinstance(k, str) for k in info):
            pass
        case tuple():
            raise TypeError(f"expected ({expected.__name__}, dict[str, Any])")
        case value:
            info = {}
    if not isinstance(value, expected):
        raise TypeError(f"expected {expected.__name__}, got {type(value).__name__}")
    return value, copy.deepcopy(dict(info))


def _hook_copy(response: Response) -> Response:
    """The response a response hook receives: its own deep copy, except the token carrier
    (`tokens`: O(context) id arrays and MoE routing), which it shares. A hook can only
    replace the message, so copying the carrier for every hook on every turn is wasted work."""
    shared = response.model_copy(update={"tokens": None}).model_copy(deep=True)
    return shared.model_copy(update={"tokens": response.tokens})


def _outside_message(response: Response) -> Response:
    """The part of a response an interceptor must hand back unchanged. The token carrier is
    left out: its numpy arrays don't compare with `==`, and only the message is taken."""
    return response.model_copy(
        update={"message": None, "finish_reason": None, "tokens": None}
    )


def _tool_call(calls: dict[str, ToolCall], message: Message) -> ToolCall | None:
    if not isinstance(message, ToolMessage):
        return None
    return calls.get(message.tool_call_id) or ToolCall(
        id=message.tool_call_id, name=message.name or "", arguments=""
    )


def _role_key(message: Message) -> tuple[type, str]:
    return type(message), message.tool_call_id if isinstance(
        message, ToolMessage
    ) else ""


def _strip_notice(message: Message) -> Message:
    if not isinstance(message, UserMessage):
        return message
    if isinstance(message.content, str):
        if message.content.startswith(CAPABILITY_NOTICE):
            return message.model_copy(update={"content": ""})
        head, sep, _ = message.content.partition(f"\n\n{CAPABILITY_NOTICE}")
        return message.model_copy(update={"content": head}) if sep else message
    if (
        message.content
        and isinstance(last := message.content[-1], TextContentPart)
        and last.text.startswith(CAPABILITY_NOTICE)
    ):
        return message.model_copy(update={"content": message.content[:-1]})
    return message


def _align_nodes(
    before: Messages, after: Messages, prompt_nodes: list[int]
) -> dict[int, int]:
    """Map pre-mediation message indices in `before` to committed `prompt_nodes`."""
    trimmed = (
        after[:-1]
        if after
        and isinstance(after[-1], UserMessage)
        and not any(isinstance(m, UserMessage) for m in before)
        else after
    )
    roles = [_role_key(m) for m in before]
    new_roles = [_role_key(m) for m in trimmed]
    if roles == new_roles:
        return dict(enumerate(prompt_nodes[: len(trimmed)]))
    b_hashes = [graph.message_hash(m) for m in before]
    a_hashes = [graph.message_hash(_strip_notice(m)) for m in trimmed]
    mapping: dict[int, int] = {}
    for tag, i1, i2, j1, j2 in SequenceMatcher(
        None, b_hashes, a_hashes, autojunk=False
    ).get_opcodes():
        if tag == "equal":
            mapping.update(zip(range(i1, i2), prompt_nodes[j1:j2]))
        elif tag == "replace":
            matcher = SequenceMatcher(
                None, roles[i1:i2], new_roles[j1:j2], autojunk=False
            )
            for i, j, size in matcher.get_matching_blocks():
                for offset in range(size):
                    mapping[i1 + i + offset] = prompt_nodes[j1 + j + offset]
    return mapping


def _diff_request_rewrite(
    current: Request, result: Request, active: set[int]
) -> list[int]:
    """Validate a request rewrite in place and return the positions that changed."""
    if len(result.messages) != len(current.messages):
        raise ValueError("request interceptors cannot add or remove messages")
    if result.tools != current.tools:
        raise ValueError("request interceptors cannot rewrite tools")
    changed: list[int] = []
    for pos, (before, after) in enumerate(
        zip(current.messages, result.messages, strict=True)
    ):
        if before == after:
            continue
        if pos not in active:
            raise ValueError(
                "request interceptors can only rewrite new user or tool messages"
            )
        if type(after) is not type(before):
            raise TypeError(
                f"expected {type(before).__name__}, got {type(after).__name__}"
            )
        if isinstance(after, ToolMessage):
            assert isinstance(before, ToolMessage)
            after = ToolMessage.model_validate(bound_tool_message(after.model_dump()))
            result.messages[pos] = after
            if after.tool_call_id != before.tool_call_id or after.name != before.name:
                raise ValueError(
                    "request interceptors cannot change a tool-call ID or name"
                )
            if after == before:
                continue
        changed.append(pos)
    return changed


def same_arguments(call: ToolCall, arguments: object) -> bool:
    """Whether a gate's view of a call's arguments is the model's call, ignoring JSON form."""
    try:
        return json.dumps(json.loads(call.arguments), sort_keys=True) == json.dumps(
            arguments, sort_keys=True
        )
    except (json.JSONDecodeError, TypeError):
        return call.arguments == arguments


def _is_code_mode_wrapper(call: ToolCall, name: str | None = None) -> bool:
    """Codex treats omitted, empty and explicit functions namespaces as its default."""
    if call.namespace not in (None, "", "functions") or (
        name is not None and call.name != name
    ):
        return False
    return (call.type == "custom" and call.name == "exec") or (
        call.type == "function" and call.name == "wait"
    )


@dataclass(frozen=True)
class RolloutLimits:
    """The first limit reached stops the trace. Totals are checked between turns;
    max_turn_tokens also caps sampling and stops the trace on that response."""

    max_turns: int | None = None
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    max_total_tokens: int | None = None
    max_turn_tokens: int | None = None

    def reached(self, trace: Trace) -> str | None:
        """The name of the first limit `trace` has reached, or None if within all caps."""
        for metric in ("turns", "input_tokens", "output_tokens", "total_tokens"):
            name = f"max_{metric}"
            limit = getattr(self, name)
            if limit is not None and getattr(trace, f"num_{metric}") >= limit:
                return name
        if self.max_turn_tokens is not None:
            last = next((c for c in reversed(trace.calls) if c.error is None), None)
            if last is not None and self.turn_capped(last):
                return "max_turn_tokens"
        return None

    def turn_capped(self, call: ModelCall) -> bool:
        """Whether `call`'s response hit `max_turn_tokens`. A length finish below the cap
        ran out of context, not turn tokens."""
        return (
            self.max_turn_tokens is not None
            and call.error is None
            and call.finish_reason == "length"
            and (
                call.usage is None
                or call.usage.completion_tokens >= self.max_turn_tokens
            )
        )


@dataclass
class IdempotentRequest:
    """One buffered model request shared by its original call and retries."""

    binding: tuple[str, bytes]
    response: "ReplayResponse | None" = None
    completed_at: float | None = None
    """When the reply was ready, then when it last went out to the box: the
    checkpoint's replay window and the cache's lifetime count from it."""
    sent: bool = False
    """Whether the reply went out to the box. One that waits (`RolloutSession.hold`)
    is on the trace and not yet in the box."""
    inflight: "asyncio.Future[ReplayResponse | None] | None" = None
    node: int | None = None
    """The trace node of the committed reply. Until a later turn builds on it, the agent
    may not have received it, so the cache keeps it past its lifetime."""


@dataclass(frozen=True)
class ReplayResponse:
    """The exact HTTP result handed to coalesced in-flight request attempts."""

    status: int
    body: bytes
    content_type: str


_SETTLE_SECONDS = 5.0

REPLAY_SECONDS = 30
"""A memory checkpoint keeps the replies the server sent this recently: one of them may
not have reached the box when the snapshot stopped it."""


class _FlowGate(asyncio.Event):
    async def wait(self) -> Literal[True]:
        # Another checkpoint can start between a wake-up and dispatch.
        while not self.is_set():
            await super().wait()
        return True


@dataclass
class CodexGateProbe:
    """Startup PreToolUse self-test required before Codex's first model turn."""

    prompt: str
    call_id: str = field(
        default_factory=lambda: f"call_vf_probe_{secrets.token_hex(8)}"
    )
    run_nonce: str = field(default_factory=lambda: secrets.token_hex(8))
    deny_nonce: str = field(default_factory=lambda: secrets.token_hex(8))
    gated: bool = False
    verified: bool = False


@dataclass
class RolloutSession:
    route: ModelRoute
    trace: Trace
    network_policy: NetworkPolicyConfig = field(default_factory=NetworkPolicyConfig)
    trace_stops: list[Callable] = field(default_factory=list)
    limits: RolloutLimits = field(default_factory=RolloutLimits)
    request_interceptors: list[Callable] = field(default_factory=list)
    response_interceptors: list[Callable] = field(default_factory=list)
    request_stops: list[Callable] = field(default_factory=list)
    response_stops: list[Callable] = field(default_factory=list)
    hook_state: Callable[[], contextlib.AbstractAsyncContextManager] | None = None
    on_turn_input: Callable[[], None] | None = None
    """One-shot acknowledgement when a resumed harness reaches model inference."""
    log_scope: LogScope = field(default_factory=current_scope)
    gates_tools: bool = False
    requires_sampled_tools: bool = False
    """Without a `/tool` gate a pre-execution rewrite must end the rollout."""
    client: Client | None = None
    """The server shares one connection pool per endpoint across rollouts."""
    reroute: Callable[[str], Awaitable[None]] | None = field(default=None, repr=False)
    """Move to a replacement tunnel, or fail on tunnel loss if unset."""
    error: "RolloutError | None" = None
    """Original model-call failure if the harness dies on an HTTP error. Cleared on retry."""
    aborted: "RolloutError | None" = None
    """A failed task hook ends the segment without exposing the error to the harness."""
    abort_event: asyncio.Event = field(default_factory=asyncio.Event)
    idempotent_requests: dict[str, IdempotentRequest] = field(default_factory=dict)
    """Explicit keys or marked SDK retries mapped to their replay state."""
    applied_outcome_ids: set[str] = field(default_factory=set, repr=False)
    """Hook outcomes already applied to the host trace, including retried deliveries."""
    released: bool = False
    """Unregistering seals the trace against late commits from in-flight handlers."""
    tasks: set["asyncio.Task"] = field(default_factory=set)
    """Cancel on unregister: aiohttp leaves handlers running after client disconnects."""
    tool_decisions: dict[ToolResultKey, ToolMessage | None] = field(
        default_factory=dict
    )
    """Pre-execution policy only. None permits the call. The receipt caches its result."""
    execution_bridge: ExecutionConnection | None = None
    workspace_auth_provider: Callable[[], Awaitable[dict[str, Any]]] | None = field(
        default=None, repr=False
    )
    """Refresh this workspace VM's scoped credentials via `/gateway/workspace-auth`."""
    workspace_root: str | None = None
    """Mounted workspace directory inside the Harness VM (Prime FUSE or Docker volume).
    When set, `/tool` blocks harness-local file tools whose path arguments escape it."""
    check_volume_paths: Callable[[dict[str, str]], Awaitable[bool]] | None = field(
        default=None, init=False, repr=False
    )
    allowed_tool_roots: tuple[str, ...] = ()
    """Additional harness-local directories (such as installed `skills` roots) that
    file-reading tools are permitted to access alongside `workspace_root`."""
    tool_gate_can_deny: Callable[[ToolCall], bool] | None = None
    check_tool_call: Callable | None = None
    # Retries for one call await the same task. Independent calls can run in parallel.
    _tool_receipts: dict[ToolResultKey, tuple[ToolCall, asyncio.Task[dict]]] = field(
        default_factory=dict
    )
    pinned_tool_results: dict[ToolResultKey, ToolMessage] = field(default_factory=dict)
    """Reapply these results before matching the harness's history against the graph."""
    gated_tools: set[ToolResultKey] = field(default_factory=set)
    """Calls the harness's gate asked about before executing."""
    codex_version: str | None = None
    """The actual Codex harness pin. Other harnesses always require their own receipts."""
    codex_gate_probe: CodexGateProbe | None = None
    """Startup PreToolUse probe that must hit and be denied by `/tool` before turn 1."""
    codex_threads: dict[int, str] = field(default_factory=dict)
    """Native Codex thread IDs for matching hook events to sampled branches."""
    codex_compactions: dict[int, int | None] = field(default_factory=dict)
    """Compaction replies, mapped to the resumed user message once observed."""
    codex_non_compactions: set[int] = field(default_factory=set)
    """Replies explicitly identified as another request kind, ineligible for inference."""
    delegated_denials: set[ToolResultKey] = field(default_factory=set)
    """Legacy exec calls whose nested tool was denied on their behalf."""
    open_legacy_execs: dict[tuple[int, str], str | None] = field(default_factory=dict)
    """Legacy scripts that can still issue hooks, with their cell ID once yielded."""
    tool_dialects: dict[int, DialectName] = field(default_factory=dict)
    """Wire dialect of each issuing node, used when its harness asks the tool gate."""
    tool_issuers: dict[tuple[str, str], set[int]] = field(default_factory=dict)
    """Sampled nodes that issued a call ID under a replay-equivalent prefix."""
    prepared_users: Counter[str] = field(default_factory=Counter)
    prepared_rewrites: list[tuple[int, InterceptRecord]] = field(default_factory=list)
    """`(user_slot, record)` pairs from `prepare_users` awaiting their prompt commit."""
    _prepared_user_count: int = 0
    pinned_rewrites: list[tuple[ToolResultKey, InterceptRecord]] = field(
        default_factory=list
    )
    """`(tool_key, record)` pairs for pinned tool results awaiting their node commit."""
    inflight_rewrites: dict[str, list[tuple[int, InterceptRecord]]] = field(
        default_factory=dict
    )
    """Unpinned `(pos, record)` pairs keyed by `replay_key`, flushed if the turn never commits."""
    last_request: tuple[list, Messages] = ((), [])
    """The last chat request's raw messages (copied: the server rewrites a body in place) and
    their parse, which the next request's equal prefix reuses instead of parsing again."""
    judge_only: bool = False
    """Serve packaged grader calls without touching the solver graph, limits, or state."""
    network_policy_source: Callable[[], NetworkPolicyConfig] | None = field(
        default=None, repr=False
    )
    """Optional live network policy reader (e.g. when a task lifts egress mid-scoring)."""
    flowing: asyncio.Event = field(default_factory=_FlowGate, repr=False)
    """Block replies during snapshots so the VM and the trace stop at the same turn."""
    settled: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    """Set when committed replies can be replayed and tool VM calls have drained."""
    _committing: int = 0

    def __post_init__(self) -> None:
        self.flowing.set()
        self.settled.set()

    def bind_hooks(self, task: "Task", harness: "Harness") -> dict[str, float | None]:
        """Use identical hook boundaries in the evaluator and the harness VM."""
        from verifiers.v1.harnesses.codex import CodexHarness

        if isinstance(harness, CodexHarness):
            self.codex_version = harness.config.version
            self.codex_gate_probe = CodexGateProbe(
                prompt=f"vf-codex-gate-probe:{self.trace.id}"
            )
        interceptors: dict[type, list[Callable]] = {
            Request: self.request_interceptors,
            Response: self.response_interceptors,
        }
        stops: dict[type, list[Callable]] = {
            Request: self.request_stops,
            Response: self.response_stops,
            Trace: self.trace_stops,
        }
        for fn in discover_decorated(task, "intercept"):
            interceptors[hook_boundary(fn, allow_trace=False)].append(fn)
        skip_scoring = {}
        for fn in task.hooks("stop"):
            stops[hook_boundary(fn, allow_trace=True)].append(fn)
            if (skip := getattr(fn, "stop_skip_scoring", False)) is not False:
                skip_scoring[_hook_name(fn)] = None if skip is True else float(skip)
        self.gates_tools = harness.SUPPORTS_TOOL_INTERCEPTION
        self.requires_sampled_tools = harness.REQUIRES_SAMPLED_TOOLS
        self.tool_gate_can_deny = harness.can_gate_tool
        self.check_tool_call = harness.check_tool_call
        return skip_scoring

    async def _call_hook(
        self, handler: Callable, available: dict[str | type, Any]
    ) -> object:
        context = contextlib.nullcontext()
        if self.hook_state and any(
            (get_origin(t) or t) is Trace
            for name, t in get_type_hints(handler).items()
            if name != "return"
        ):
            context = self.hook_state()
        async with context:
            result = invoke(handler, available)
            return await result if inspect.isawaitable(result) else result

    @contextlib.contextmanager
    def committing(self) -> Iterator[None]:
        """Exclude a model commit or an in-flight tool call from a checkpoint."""
        self._committing += 1
        self.settled.clear()
        try:
            yield
        finally:
            self._committing -= 1
            if not self._committing:
                self.settled.set()

    def hold(self) -> None:
        """Stop answering the box: replies, tool verdicts and state writes wait."""
        self.flowing.clear()

    async def wait_settled(self) -> bool:
        """Skip the snapshot if a running tool or worker write would hold up the box."""
        try:
            async with asyncio.timeout(_SETTLE_SECONDS):
                while True:
                    await self.settled.wait()
                    if self.execution_bridge is not None:
                        await self.execution_bridge.drain()
                    # Another commit may have begun since we were woken.
                    if self.settled.is_set():
                        # A disconnected caller can leave a shielded tool
                        # running. Only finished receipts survive restore.
                        return all(
                            task.done() for _, task in self._tool_receipts.values()
                        )
        except TimeoutError:
            return False

    def resume(self) -> None:
        self.flowing.set()

    def checkpoint(self) -> dict[str, Any]:
        """Save evaluator state outside the Prime network snapshot.

        The harness VM retains its running session, including tool decisions,
        pending calls, and hook state. Only gateway replies need replay here.
        """
        now = time.monotonic()
        data: dict[str, Any] = {
            "state": BaseModel.model_dump(self.trace.state, mode="json"),
            "info": copy.deepcopy(self.trace.info),
            "rewrites": (
                len(self.trace.request_rewrites),
                len(self.trace.response_rewrites),
            ),
            "outcomes": sorted(self.applied_outcome_ids),
            "replays": {
                key: (
                    *request.binding,
                    request.response.status,
                    request.response.body,
                    request.response.content_type,
                )
                for key, request in self.idempotent_requests.items()
                if request.response is not None
                and request.completed_at is not None
                # One that still waits for the box, or that may be on its way.
                and (not request.sent or now - request.completed_at <= REPLAY_SECONDS)
            },
        }
        # Only a session handling the harness directly has Codex branch metadata.
        # On Prime it lives in the snapshotted daemon, not on the gateway.
        if self.codex_threads or self.codex_compactions or self.codex_non_compactions:
            data["codex_threads"] = list(self.codex_threads.items())
            data["codex_compactions"] = list(self.codex_compactions.items())
            data["codex_non_compactions"] = sorted(self.codex_non_compactions)
        return data

    def restore(self, data: dict[str, Any]) -> None:
        """Rebuild the gateway replay window before the harness reconnects."""
        self.applied_outcome_ids.update(data.get("outcomes", ()))
        self.codex_threads.update(data.get("codex_threads", ()))
        self.codex_compactions.update(data.get("codex_compactions", ()))
        self.codex_non_compactions.update(data.get("codex_non_compactions", ()))
        now = time.monotonic()
        for key, (path, digest, status, body, content_type) in data["replays"].items():
            self.idempotent_requests[key] = IdempotentRequest(
                binding=(path, digest),
                response=ReplayResponse(status, body, content_type),
                completed_at=now,
            )

    @property
    def current_network_policy(self) -> NetworkPolicyConfig:
        if self.network_policy_source is not None:
            return self.network_policy_source()
        return self.network_policy

    @property
    def ctx(self) -> ModelContext:
        """The model, client config and sampling of its next model turn: the route's, with
        `max_turn_tokens` capping its `max_tokens` whatever sampling the route was given."""
        ctx = self.route.ctx
        cap = self.limits.max_turn_tokens
        max_tokens = ctx.sampling.max_tokens
        if cap is None or (max_tokens is not None and max_tokens <= cap):
            return ctx
        return replace(
            ctx, sampling=ctx.sampling.model_copy(update={"max_tokens": cap})
        )

    @property
    def stopped(self) -> bool:
        return self.trace.stop_condition is not None

    def tool_result_keys(
        self,
        request: Request,
        dialect: DialectName | None = None,
        known_path: Sequence[int] | Mapping[int, int] = (),
    ) -> dict[int, ToolResultKey]:
        """Use the sampled node and call ID for a model-issued tool. A harness-supplied
        call outside the sampled graph uses its conversation prefix instead."""
        prefix = hashlib.blake2b(digest_size=16)
        calls: dict[str, ToolResultKey] = {}
        keys: dict[int, ToolResultKey] = {}
        for position, message in enumerate(request.messages):
            if isinstance(message, ToolMessage) and message.tool_call_id in calls:
                key = calls[message.tool_call_id]
                issuer, call_id = key
                if isinstance(issuer, str) and (
                    issuers := self.tool_issuers.get((issuer, call_id))
                ):
                    # A follow-up can change tools independently of its conversation.
                    if len(issuers) != 1:
                        raise HarnessError(
                            f"Ambiguous issuing turn for tool call {call_id!r}"
                        )
                    key = (next(iter(issuers)), call_id)
                keys[position] = key
                message = self.pinned_tool_results.get(key, message)
            prefix.update(
                graph.replay_message_hash(self.trace, message, dialect).encode()
            )
            if isinstance(message, AssistantMessage) and message.tool_calls:
                prefix_hash = prefix.hexdigest()
                issuer_node: int | None = (
                    known_path.get(position)
                    if isinstance(known_path, Mapping)
                    else (known_path[position] if position < len(known_path) else None)
                )
                for call in message.tool_calls:
                    if (
                        issuer_node is not None
                        and self.trace.nodes[issuer_node].sampled
                    ):
                        calls[call.id] = (issuer_node, call.id)
                    else:
                        calls[call.id] = (prefix_hash, call.id)
        return keys

    @property
    def _legacy_codex_gate(self) -> bool:
        # Releases 0.170.0 through 0.179.0 gate tools inside a script but never gate
        # exec itself: its handler sends no PreToolUse payload for a custom tool.
        # https://github.com/openai/codex/blob/rust-v0.179.0/codex-rs/core/src/tools/code_mode/execute_handler.rs#L246-L250
        # https://github.com/openai/codex/blob/rust-v0.179.0/codex-rs/core/src/tools/registry.rs#L166-L175
        # Unknown releases and custom builds must consult the gate for the original ID.
        try:
            version = tuple(int(part) for part in (self.codex_version or "").split("."))
        except ValueError:
            return False
        return (0, 170, 0) <= version <= (0, 179, 0)

    def _link_codex_handoff(self, node: int) -> None:
        """Connect a resumed prompt to the checkpoint whose text Codex copied."""
        handoff = self.trace.nodes[node].parent
        if handoff is None or not isinstance(
            message := self.trace.nodes[handoff].message, UserMessage
        ):
            return
        prefix = POST_COMPACTION_FRAMING + "\n"
        prompt = content_text(message.content)
        if not prompt.startswith(prefix):
            return
        summary = prompt[len(prefix) :]
        thread = self.codex_threads.get(node)
        matches = []
        for leaf in graph.leaves(self.trace):
            if leaf >= handoff or self.codex_threads.get(leaf) != thread:
                continue
            if self.codex_compactions.get(leaf) is not None:
                continue  # Already linked to an earlier handoff.
            turn = self.trace.nodes[leaf]
            if (
                not isinstance(turn.message, AssistantMessage)
                or content_text(turn.message.content) != summary
            ):
                continue
            if leaf not in self.codex_compactions:
                # Only infer a checkpoint when the original request lacked
                # metadata, regardless of how the resumed request was tagged.
                if (
                    leaf in self.codex_non_compactions
                    or not turn.sampled
                    or turn.parent is None
                ):
                    continue
                request = self.trace.nodes[turn.parent].message
                if (
                    not isinstance(request, UserMessage)
                    or content_text(request.content).strip() != CODEX_COMPACTION_PROMPT
                    or any(
                        (leaf, c.id) in self.gated_tools
                        for c in turn.message.tool_calls or []
                    )
                ):
                    continue
            matches.append(leaf)
        if len(matches) != 1:
            return
        origin = matches[0]
        self.codex_compactions[origin] = handoff
        # Replay has already seen the discarded proposals as ordinary calls.
        for key in list(self.open_legacy_execs):
            if key[0] == origin:
                del self.open_legacy_execs[key]

    def _legacy_ancestors(self, node: int) -> set[int]:
        """A yielded cell can survive one or more Codex context resets."""
        ancestors = set(graph.path_node_ids(self.trace, node)[:-1])
        for origin, handoff in reversed(self.codex_compactions.items()):
            if handoff in ancestors:
                ancestors.update(graph.path_node_ids(self.trace, origin)[:-1])
        return ancestors

    def _observe_legacy_cells(
        self, request: Request, known_path: Sequence[int]
    ) -> None:
        """Track yielded legacy exec cells until exec or a later wait finishes them."""
        for pos, (node, call_id) in self.tool_result_keys(
            request, "responses", known_path
        ).items():
            if not isinstance(node, int):
                continue
            message = request.messages[pos]
            assert isinstance(message, ToolMessage)
            status = content_text(message.content).partition("\n")[0]
            key = (node, call_id)
            terminal = status in _LEGACY_TERMINAL_STATUSES
            if key in self.open_legacy_execs:
                blocked = self.tool_decisions.get(key) is not None
                if terminal or (blocked and key in self.gated_tools):
                    del self.open_legacy_execs[key]
                elif blocked:
                    raise HarnessError(
                        f"Cannot confirm completion of blocked legacy exec {call_id!r}"
                    )
                elif status.startswith(_LEGACY_RUNNING_PREFIX):
                    self.open_legacy_execs[key] = status.removeprefix(
                        _LEGACY_RUNNING_PREFIX
                    )
                continue
            if not terminal:
                continue
            assistant = self.trace.nodes[node].message
            assert isinstance(assistant, AssistantMessage)
            wait = next(
                (
                    c
                    for c in assistant.tool_calls or []
                    if c.id == call_id and _is_code_mode_wrapper(c, "wait")
                ),
                None,
            )
            if wait is None:
                continue
            try:
                args = json.loads(wait.arguments)
            except ValueError:
                continue
            cell = args.get("cell_id") if isinstance(args, dict) else None
            if not isinstance(cell, str):
                continue
            thread_id = self.codex_threads.get(node)
            ancestors = self._legacy_ancestors(node)
            for origin, active in list(self.open_legacy_execs.items()):
                origin_thread = self.codex_threads.get(origin[0])
                same_thread = (
                    origin_thread == thread_id
                    if thread_id and origin_thread
                    else origin[0] in ancestors
                )
                if active == cell and origin[0] < node and same_thread:
                    del self.open_legacy_execs[origin]

    def _legacy_nested_candidates(
        self, leaves: list[tuple[int, AssistantMessage]], codex_thread_id: str | None
    ) -> list[tuple[int, AssistantMessage]]:
        """Include yielded legacy cells that can still issue hooks on this thread."""
        leaf_ancestors = (
            {anc for leaf, _ in leaves for anc in self._legacy_ancestors(leaf)}
            if codex_thread_id is not None
            else set()
        )
        open_on_thread = [
            key
            for key in self.open_legacy_execs
            if codex_thread_id is None
            or self.codex_threads.get(key[0]) == codex_thread_id
            or (self.codex_threads.get(key[0]) is None and key[0] in leaf_ancestors)
        ]
        blocked = [
            origin
            for origin, call_id in open_on_thread
            if (origin, call_id) not in self.gated_tools
            and self.tool_decisions.get((origin, call_id)) is not None
        ]
        candidates = {
            leaf: message
            for leaf, message in leaves
            if any(
                not _is_code_mode_wrapper(call, "wait")
                for call in message.tool_calls or []
            )
        }
        if blocked:
            origins = blocked
        elif not candidates and open_on_thread:
            # Wait-only turn with yielded allowed cells: collapse overlapping cells only
            # when they share the same known thread or one is an ancestor of a kept cell,
            # so independent branches or threads still fail closed.
            by_thread: dict[str, int] = {}
            threadless: list[int] = []
            for origin, _ in open_on_thread:
                if (tid := self.codex_threads.get(origin)) is not None:
                    by_thread[tid] = max(by_thread.get(tid, -1), origin)
                else:
                    threadless.append(origin)
            kept_ancestors = {
                anc
                for origin in (*by_thread.values(), *threadless)
                for anc in self._legacy_ancestors(origin)
            }
            origins = [
                *by_thread.values(),
                *(origin for origin in threadless if origin not in kept_ancestors),
            ]
        else:
            origins = []
        for origin in origins:
            parent = self.trace.nodes[origin].message
            assert isinstance(parent, AssistantMessage)
            candidates[origin] = parent
        return list(candidates.items())

    def _legacy_delegated_denial(
        self,
        spawn_node: int,
        spawn_message: AssistantMessage,
        tool_call_id: str,
        name: str,
    ) -> ToolMessage | None:
        """Delegate a single blocked legacy exec's denial to its nested tool hook."""
        proposed = spawn_message.tool_calls or []
        if not (
            self._legacy_codex_gate
            and self.tool_dialects.get(spawn_node) == "responses"
            and len(proposed) == 1
            and _is_code_mode_wrapper(proposed[0], "exec")
        ):
            return None
        key = (spawn_node, proposed[0].id)
        blocked = self.tool_decisions.get(key)
        if key in self.gated_tools or blocked is None:
            return None
        if key not in self.open_legacy_execs or not _CODEX_NESTED_ID.fullmatch(
            tool_call_id
        ):
            raise HarnessError(
                f"Cannot attribute tool gate {tool_call_id!r} to legacy exec {key[1]!r}"
            )
        self.delegated_denials.add(key)
        return blocked.model_copy(update={"tool_call_id": tool_call_id, "name": name})

    def pin_tool_results(
        self,
        request: Request,
        dialect: DialectName | None = None,
        known_path: Sequence[int] = (),
    ) -> Request:
        """Re-impose the pinned results on the harness's request. A result for a blocked call
        the harness never gated means the call ran anyway: the transcript would no longer
        describe the sandbox, so that fails the rollout instead of being papered over."""
        if not self.pinned_tool_results:
            return request
        messages = list(request.messages)
        changed = False
        for position, key in self.tool_result_keys(
            request, dialect, known_path
        ).items():
            pinned = self.pinned_tool_results.get(key)
            if pinned is None:
                continue
            if (
                self.tool_decisions.get(key) is not None
                and key not in self.gated_tools
                and not (self._legacy_codex_gate and key in self.delegated_denials)
            ):
                raise HarnessError(
                    f"tool call {key[1]!r} executed although the policy "
                    "blocked it: the harness never consulted the tool gate"
                )
            messages[position] = pinned
            changed = True
        return request.model_copy(update={"messages": messages}) if changed else request

    async def _rewrite_boundary(
        self, current: Request, active: set[int], node: int | None
    ) -> tuple[Request, list[PendingRewrite]]:
        if not active:
            return current, []
        history = chain((n.message for n in self.trace.nodes), current.messages)
        calls = {
            call.id: call
            for msg in history
            if isinstance(msg, AssistantMessage)
            for call in msg.tool_calls or ()
        }
        records: list[PendingRewrite] = []
        for handler in self.request_interceptors:
            raw = await self._call_hook(
                handler, {Request: current.model_copy(deep=True), Trace: self.trace}
            )
            if raw is None:
                continue
            result, info = unpack_hook(raw, Request)
            if changed := _diff_request_rewrite(current, result, active):
                current = result
                for pos in changed:
                    record = InterceptRecord(
                        handler=_hook_name(handler),
                        node=node,
                        tool_call=_tool_call(calls, result.messages[pos]),
                        info=copy.deepcopy(info),
                    )
                    records.append((pos if node is None else None, record))
        return current, records

    async def _check_stops(self, current: Request | Response) -> StopVerdict | None:
        boundary = Response if isinstance(current, Response) else Request
        stops = self.response_stops if boundary is Response else self.request_stops
        for stop in stops:
            candidate = (
                _hook_copy(current)
                if isinstance(current, Response)
                else current.model_copy(deep=True)
            )
            raw = await self._call_hook(stop, {boundary: candidate, Trace: self.trace})
            triggered, info = unpack_hook(raw, bool)
            if triggered:
                return _hook_name(stop), info
        return None

    async def rewrite_request(
        self,
        request: Request,
        *,
        run_stops: bool = True,
        dialect: DialectName | None = None,
        known_path: Sequence[int] = (),
        node: int | None = None,
    ) -> tuple[Request, list[PendingRewrite], StopVerdict | None]:
        """Run typed request interceptors and stops over one canonical request. Only the
        uncommitted tail's user and tool messages may change; a rewritten tool result is
        pinned for the rest of the rollout."""
        native_request = request
        request = self.pin_tool_results(request, dialect, known_path)
        if node is None and dialect == "responses" and self.open_legacy_execs:
            self._observe_legacy_cells(native_request, known_path)
        if not self.request_interceptors and (not run_stops or not self.request_stops):
            return request, [], None
        tool_keys = self.tool_result_keys(request, dialect, known_path)
        candidates: set[int] = set()
        tail_start = graph.message_prefix_len(self.trace, request.messages, dialect)
        # A tool hook observes each result at the tail, including parallel calls.
        boundaries = []
        prepared = self.prepared_users.copy()
        for pos, message in enumerate(request.messages[tail_start:], tail_start):
            if isinstance(message, ToolMessage):
                if tool_keys.get(pos) in self.pinned_tool_results:
                    continue
                boundaries.append(pos + 1)
            elif isinstance(message, UserMessage):
                if prepared and prepared[key := graph.message_hash(message)]:
                    prepared[key] -= 1
                    continue
            else:
                continue
            if self.request_interceptors:
                candidates.add(pos)
        if not boundaries or boundaries[-1] != len(request.messages):
            boundaries.append(len(request.messages))
        messages = list(request.messages)
        records: list[PendingRewrite] = []
        previous = 0
        try:
            for end in boundaries:
                active = {pos for pos in candidates if previous <= pos < end}
                current = request.model_copy(update={"messages": messages[:end]})
                current, step_records = await self._rewrite_boundary(
                    current, active, node
                )
                records.extend(step_records)
                messages[:end] = current.messages
                if run_stops and (stopped := await self._check_stops(current)):
                    return (
                        request.model_copy(update={"messages": messages}),
                        records,
                        stopped,
                    )
                previous = end
        except RolloutError:
            raise
        except Exception as error:
            raise TaskError(
                f"request interception failed: {type(error).__name__}: {error}"
            ) from error
        current = request.model_copy(update={"messages": messages})
        if not candidates:
            return current, records, None
        tool_keys = self.tool_result_keys(current, dialect, known_path)
        pinned_positions: dict[int, ToolResultKey] = {}
        for position in candidates:
            after = current.messages[position]
            if (
                isinstance(after, ToolMessage)
                and after != request.messages[position]
                and position in tool_keys
            ):
                tkey = tool_keys[position]
                self.pinned_tool_results[tkey] = after
                pinned_positions[position] = tkey
        if node is None and pinned_positions:
            replaced = set(pinned_positions.values())
            self.pinned_rewrites = [
                item for item in self.pinned_rewrites if item[0] not in replaced
            ]
            for pos, rec in records:
                if pos in pinned_positions:
                    self.pinned_rewrites.append((pinned_positions[pos], rec))
        return current, records, None

    def stage_rewrites(
        self, replay_key: str, records: Iterable[PendingRewrite]
    ) -> None:
        """Hold in-request rewrites in case the model call fails before commit."""
        staged = [(pos, rec) for pos, rec in records if pos is not None]
        if staged:
            self.inflight_rewrites[replay_key] = staged
        else:
            self.inflight_rewrites.pop(replay_key, None)

    def commit_rewrites(
        self,
        turn: graph.PendingTurn,
        last_prompt_node: int | None,
        response_rewrites: Iterable[InterceptRecord] = (),
        assistant_node: int | None = None,
        *,
        pre_request: Request | None = None,
        replay_key: str,
    ) -> None:
        """Consume prepared user turns and attach committed node ids in execution order."""
        pending_in_turn = self.inflight_rewrites.pop(replay_key, [])
        for message in turn.tail:
            if isinstance(message, UserMessage) and self.prepared_users:
                key = graph.message_hash(message)
                if self.prepared_users[key]:
                    self.prepared_users[key] -= 1
        prompt_nodes = (
            []
            if last_prompt_node is None
            else graph.path_node_ids(self.trace, last_prompt_node)
        )
        tail_nodes = prompt_nodes[turn.tail_start :]
        base = pre_request if pre_request is not None else Request(messages=turn.prompt)
        node_by_pos = _align_nodes(base.messages, turn.prompt, prompt_nodes)
        in_turn: list[InterceptRecord] = []
        for pos, rec in pending_in_turn:
            rec.node = node_by_pos.get(pos)
            in_turn.append(rec)
        in_turn_nodes = {rec.node for rec in in_turn}
        aligned_nodes = set(node_by_pos.values())
        users = [
            nid
            for nid in tail_nodes
            if nid in aligned_nodes
            and isinstance(self.trace.nodes[nid].message, UserMessage)
            and nid not in in_turn_nodes
        ]
        if self._prepared_user_count and users:
            if self.prepared_rewrites:
                targets = users[-self._prepared_user_count :]
                for slot, rec in self.prepared_rewrites:
                    rec.node = targets[min(slot, len(targets) - 1)]
                    self.trace.request_rewrites.append(rec)
                self.prepared_rewrites.clear()
            self._prepared_user_count = 0
        if self.pinned_rewrites:
            in_turn_ids = {id(rec) for rec in in_turn}
            tool_nodes = {
                tkey: node_by_pos[pos]
                for pos, tkey in self.tool_result_keys(
                    base, turn.dialect, node_by_pos
                ).items()
                if pos in node_by_pos
            }
            if any(
                tkey not in tool_nodes and isinstance(tkey[0], str)
                for tkey, _ in self.pinned_rewrites
            ):
                for pos, tkey in self.tool_result_keys(base, turn.dialect).items():
                    if pos in node_by_pos:
                        tool_nodes.setdefault(tkey, node_by_pos[pos])
            remaining: list[tuple[ToolResultKey, InterceptRecord]] = []
            committed_pinned: set[int] = set()
            for tkey, rec in self.pinned_rewrites:
                if id(rec) in in_turn_ids:
                    continue
                if (nid := tool_nodes.get(tkey)) is None:
                    remaining.append((tkey, rec))
                    continue
                rec.node = nid
                self.trace.request_rewrites.append(rec)
                committed_pinned.add(id(rec))
            self.pinned_rewrites = remaining
            if committed_pinned and self.inflight_rewrites:
                self.inflight_rewrites = {
                    key: kept
                    for key, items in self.inflight_rewrites.items()
                    if (
                        kept := [
                            item
                            for item in items
                            if id(item[1]) not in committed_pinned
                        ]
                    )
                }
        self.trace.request_rewrites.extend(in_turn)
        for rec in response_rewrites:
            rec.node = assistant_node
            self.trace.response_rewrites.append(rec)

    def flush_rewrites(self) -> None:
        """Flush any request rewrites whose prompt never committed (`node=None`)."""
        seen = {id(rec) for rec in self.trace.request_rewrites}
        pending = chain(
            (rec for _, rec in self.prepared_rewrites),
            (rec for _, rec in self.pinned_rewrites),
            (rec for _, rec in chain.from_iterable(self.inflight_rewrites.values())),
        )
        for rec in pending:
            if id(rec) not in seen:
                seen.add(id(rec))
                self.trace.request_rewrites.append(rec)
        self.prepared_rewrites.clear()
        self._prepared_user_count = 0
        self.pinned_rewrites.clear()
        self.inflight_rewrites.clear()

    async def prepare_users(self, messages: Messages) -> Messages:
        """Intercept caller-owned user turns before the harness stores them."""
        known_path = (
            graph.path_node_ids(self.trace, len(self.trace.nodes) - 1)
            if self.trace.nodes
            else []
        )
        branch = [self.trace.nodes[i].message for i in known_path]
        rewritten, pending, _ = await self.rewrite_request(
            Request(messages=[*branch, *messages]),
            run_stops=False,
            known_path=known_path,
        )
        tail = rewritten.messages[len(branch) :]
        user_slots: dict[int, int] = {}
        for offset, message in enumerate(tail):
            if isinstance(message, UserMessage):
                self.prepared_users[graph.message_hash(message)] += 1
                user_slots[len(branch) + offset] = self._prepared_user_count
                self._prepared_user_count += 1
        self.prepared_rewrites.extend(
            (user_slots[pos], record) for pos, record in pending if pos in user_slots
        )
        return tail

    async def rewrite_response(
        self, response: Response
    ) -> tuple[Response, list[InterceptRecord], StopVerdict | None]:
        """Run typed response interceptors and stops before harness delivery."""
        records: list[InterceptRecord] = []
        try:
            for handler in self.response_interceptors:
                candidate = _hook_copy(response)
                raw = await self._call_hook(
                    handler, {Response: candidate, Trace: self.trace}
                )
                if raw is None:
                    continue
                result, info = unpack_hook(raw, Response)
                if _outside_message(result) != _outside_message(response):
                    raise ValueError(
                        "response interceptors can only replace the assistant message"
                    )
                if (
                    result.message == response.message
                    and result.finish_reason == response.finish_reason
                ):
                    continue
                if (
                    result.message.reasoning_content
                    or result.message.tool_calls
                    or result.message.provider_state
                ):
                    raise ValueError(
                        "response interceptors must return an inert text-only message"
                    )
                # Only the message is taken: the response keeps its own token carrier.
                response = response.model_copy(
                    update={"message": result.message, "finish_reason": "stop"}
                )
                records.append(InterceptRecord(handler=_hook_name(handler), info=info))

            return response, records, await self._check_stops(response)
        except RolloutError:
            raise
        except Exception as error:
            raise TaskError(
                f"response interception failed: {type(error).__name__}: {error}"
            ) from error

    async def gate_tool_calls(
        self,
        node: int,
        dialect: DialectName | None = None,
        harness_history: Messages | None = None,
        *,
        codex_thread_id: str | None = None,
        codex_request_kind: str | None = None,
    ) -> StopVerdict | None:
        """Probe each committed call with an empty result. A stop blocks the whole
        response; a rewrite denies that call and substitutes the rewritten result."""
        assistant = self.trace.nodes[node].message
        if dialect is not None:
            self.tool_dialects[node] = dialect
        # Live calls supply harness_history. A trace-only replay can lack a
        # version pin, so let it identify Codex by the paired handoff messages.
        if dialect == "responses" and (self.codex_version or harness_history is None):
            if self.codex_version and codex_thread_id:
                self.codex_threads[node] = codex_thread_id
            if self.codex_version and codex_request_kind == "compaction":
                # Codex consumes only the text, even if the model also emitted
                # an exec. Keep the sample on the trace without opening a cell.
                self.codex_compactions[node] = None
                return None
            if codex_request_kind is not None:
                self.codex_non_compactions.add(node)
            self._link_codex_handoff(node)
        intercepted = bool(self.request_interceptors or self.request_stops)
        if not intercepted and not self.requires_sampled_tools:
            return None
        if not isinstance(assistant, AssistantMessage) or not assistant.tool_calls:
            return None
        if self.requires_sampled_tools and not self.gates_tools:
            raise HarnessError("split tool execution requires a harness tool gate")
        legacy = self._legacy_codex_gate and dialect == "responses"
        known_path = graph.path_node_ids(self.trace, node)
        branch = [self.trace.nodes[i].message for i in known_path]
        tools = self.trace.nodes[known_path[0]].tools
        # Live harnesses replay their own input. A resumed harness may replay the
        # model-facing transcript, including any policy notices or rewritten user turns.
        histories = [branch]
        if harness_history is not None and harness_history != branch[:-1]:
            histories.append([*harness_history, assistant])
        for history in histories:
            prefix = hashlib.blake2b(digest_size=16)
            for message in history:
                prefix.update(
                    graph.replay_message_hash(self.trace, message, dialect).encode()
                )
            prefix_hash = prefix.hexdigest()
            for call in assistant.tool_calls:
                self.tool_issuers.setdefault((prefix_hash, call.id), set()).add(node)
        for call in assistant.tool_calls:
            if self.check_tool_call is not None:
                self.check_tool_call(call, intercepted=intercepted)
            probe = ToolMessage(tool_call_id=call.id, content="", name=call.name)
            request = Request(messages=[*branch, probe], tools=tools or None)
            key: ToolResultKey = (node, call.id)
            if key in self.tool_decisions:
                raise HarnessError(
                    f"tool call id {call.id!r} was reused in the same assistant turn"
                )
            request, pending, stopped = await self.rewrite_request(
                request, dialect=dialect, known_path=known_path, node=node
            )
            records = [rec for _, rec in pending]
            self.trace.request_rewrites.extend(records)
            if stopped is not None:
                return stopped
            verdict = request.messages[-1]
            assert isinstance(verdict, ToolMessage)
            if verdict == probe:
                self.tool_decisions[key] = None
                continue
            if not self.gates_tools or (
                self.tool_gate_can_deny is not None
                and not self.tool_gate_can_deny(call)
            ):
                return records[-1].handler, records[-1].info
            # A wait controls an existing cell. A nested gate cannot distinguish
            # sibling scripts, so only a single isolated exec can be denied.
            if (
                legacy
                and _is_code_mode_wrapper(call)
                and (
                    call.name == "wait"
                    or len(assistant.tool_calls) != 1
                    or any(
                        codex_thread_id is None
                        or self.codex_threads.get(origin) in (None, codex_thread_id)
                        for origin, _ in self.open_legacy_execs
                    )
                )
            ):
                return records[-1].handler, records[-1].info
            self.tool_decisions[key] = verdict
        if legacy:
            for call in assistant.tool_calls:
                if _is_code_mode_wrapper(call, "exec"):
                    self.open_legacy_execs[node, call.id] = None
        return None

    @staticmethod
    def _decision_payload(
        verdict: ToolMessage | None,
    ) -> dict:
        if verdict is None:
            return {"action": "allow"}
        return {"action": "deny", "message": verdict.model_dump(exclude_none=True)}

    async def _tool_once(
        self,
        leaf: int,
        call: ToolCall,
        decide: Callable[[int, ToolCall], Coroutine[Any, Any, dict]],
    ) -> dict:
        key = (leaf, call.id)
        if receipt := self._tool_receipts.get(key):
            previous, task = receipt
            if previous != call:
                raise HarnessError("tool call id was reused with different arguments")
            if not task.done() or (not task.cancelled() and task.exception() is None):
                return await asyncio.shield(task)
        task = asyncio.create_task(decide(leaf, call))
        self.adopt(task)
        self._tool_receipts[key] = (call, task)
        return await asyncio.shield(task)

    async def decide_tool(
        self,
        tool_call_id: str,
        name: str | None = None,
        arguments: object = None,
        *,
        codex_thread_id: str | None = None,
    ) -> dict:
        """Answer the harness's gate for a call it is about to execute with the verdict
        `gate_tool_calls` recorded. Native gates may wrap the model's call id or carry it
        in their input, and some only know the arguments. Request hooks judge nested calls
        against the issuing branch. A single blocked legacy exec delegates its denial to
        the nested tool gate."""
        if self.stopped:
            return {"action": "stop", "reason": self.trace.stop_condition}
        probe = self.codex_gate_probe
        if probe is not None and not probe.verified:
            if tool_call_id != probe.call_id:
                raise HarnessError(
                    "Codex tool gate received a call before startup verification completed"
                )
            probe.gated = True
            return {
                "action": "deny",
                "message": {
                    "role": "tool",
                    "tool_call_id": probe.call_id,
                    "name": name,
                    "content": f"vf_probe_denied_{probe.deny_nonce}",
                },
            }
        # A compaction reply stays a physical leaf even when Codex discarded its calls.
        all_leaves = graph.leaves(self.trace)
        leaves = [
            (leaf, message)
            for leaf in all_leaves
            if leaf not in self.codex_compactions
            and isinstance(message := self.trace.nodes[leaf].message, AssistantMessage)
            and message.tool_calls
        ]
        known_codex_thread = bool(
            self.codex_version
            and codex_thread_id
            and codex_thread_id in self.codex_threads.values()
        )
        if known_codex_thread:
            leaves = [
                (leaf, message)
                for leaf, message in leaves
                if self.codex_threads.get(leaf) == codex_thread_id
            ]
        calls = [
            (leaf, call)
            for leaf, message in leaves
            for call in message.tool_calls or []
            # Native Code Mode checks the wrapper with its exact model call ID.
            # Argument matches and a nested tool's ID cannot acknowledge it.
            if not (
                self.codex_version
                and self.tool_dialects.get(leaf) == "responses"
                and _is_code_mode_wrapper(call)
            )
            or (call.id == tool_call_id and call.name == name)
        ]
        keys = {tool_call_id}
        if isinstance(arguments, dict):
            keys.update(
                arguments[key]
                for key in ("tool_call_id", "call_id", "toolCallId")
                if isinstance(arguments.get(key), str)
            )
        matches = [
            (leaf, call)
            for leaf, call in calls
            if any(
                key == call.id
                or key.startswith(f"{call.id}|")
                or key.endswith(f":{call.id}")
                for key in keys
            )
        ]
        if len(matches) != 1:
            matches = [
                (leaf, call)
                for leaf, call in (matches or calls)
                if (name is None or call.name == name)
                and same_arguments(call, arguments)
            ] or matches
        if len(matches) == 1:
            leaf, call = matches[0]
            if self.requires_sampled_tools and name not in (None, call.name):
                raise HarnessError("split tool gate call differs from the sampled call")
            key: ToolResultKey = (leaf, call.id)
            self.gated_tools.add(key)
            if self.requires_sampled_tools and key not in self.tool_decisions:
                raise HarnessError("split tool gate has no policy decision")
            return self._decision_payload(self.tool_decisions.get(key))
        if matches or not name or (self.codex_version and name in ("exec", "wait")):
            raise HarnessError(
                f"tool gate asked about {tool_call_id!r}, which matches "
                f"{len(matches)} proposed calls"
            )
        if self.requires_sampled_tools:
            raise HarnessError("split tool gate received an unsampled call")
        if self._legacy_codex_gate and self.open_legacy_execs:
            leaves = self._legacy_nested_candidates(
                leaves, codex_thread_id if known_codex_thread else None
            )

        # Nested commands need one issuing turn. A workspace worker such as RLM
        # can also issue setup requests before the first model turn.
        if self.codex_version or not (
            self.execution_bridge and self.execution_bridge.enabled
        ):
            if len(leaves) != 1:
                raise HarnessError(
                    f"Cannot identify the issuing turn for nested tool {tool_call_id!r}: {len(leaves)} candidate turns"
                )
            leaf, message = leaves[0]
            verdict = self._legacy_delegated_denial(leaf, message, tool_call_id, name)
            if verdict is not None:
                return self._decision_payload(verdict)
        elif len(all_leaves) <= 1:
            leaf = all_leaves[0] if all_leaves else -1
        elif len(leaves) == 1:
            leaf = leaves[0][0]
        elif self.request_interceptors or self.request_stops:
            raise HarnessError(
                "native tool gate cannot determine conversation branch "
                "across multiple active branches"
            )
        else:
            return {"action": "allow"}

        args = (
            arguments
            if isinstance(arguments, str)
            else json.dumps(arguments, sort_keys=True)
        )
        call = ToolCall(id=tool_call_id, name=name, arguments=args)
        return await self._tool_once(leaf, call, self._judge_native_tool)

    async def _judge_native_tool(self, leaf: int, call: ToolCall) -> dict:
        known_path = graph.path_node_ids(self.trace, leaf) if leaf >= 0 else []
        branch = [self.trace.nodes[i].message for i in known_path]
        tools = (
            self.trace.nodes[known_path[0]].tools if known_path else self.trace.tools
        )
        if branch and isinstance(assistant := branch[-1], AssistantMessage):
            branch.pop()
            known_path = known_path[:-1]
            siblings = [c for c in assistant.tool_calls or () if c.id != call.id]
            assistant = assistant.model_copy(update={"tool_calls": [*siblings, call]})
        else:
            assistant = AssistantMessage(content="", tool_calls=[call])
        probe = ToolMessage(tool_call_id=call.id, content="", name=call.name)
        request, pending, stopped = await self.rewrite_request(
            Request(messages=[*branch, assistant, probe], tools=tools or None),
            dialect=self.tool_dialects.get(leaf),
            known_path=known_path,
            node=leaf if leaf >= 0 else None,
        )
        records = [rec for _, rec in pending]
        self.trace.request_rewrites.extend(records)
        if stopped is not None:
            stop_name, stop_info = stopped
            self.trace.stop(stop_name, info=stop_info)
            self.trace.notify()
            return {"action": "stop", "reason": stop_name}
        if records:
            self.trace.notify()
        verdict = request.messages[-1]
        assert isinstance(verdict, ToolMessage)
        return self._decision_payload(None if verdict == probe else verdict)

    @cached_property
    def state_adapter(self) -> TypeAdapter:
        """The rollout's state codec, built only when a state channel is used."""
        return TypeAdapter(type(self.trace.state))

    def adopt(self, task: "asyncio.Task | None") -> None:
        """Track a handler task serving this session, for cancellation at release.
        Callers adopt in the same synchronous stretch that fetched the session, so
        `release()` can't interleave; the released check keeps the seal even if a
        future caller breaks that invariant (an await before adopting)."""
        if task is None:
            return
        if self.released:  # sealed while this handler was scheduled — don't serve
            task.cancel()
            return
        if task is asyncio.current_task():
            enter_scope(self.log_scope)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    def abort(self, error: "RolloutError") -> None:
        """End the running segment with `error`. The first abort wins."""
        if self.aborted is None:
            self.aborted = error
            self.abort_event.set()

    def release(self) -> None:
        """Seal the session: no further trace mutation, and in-flight handlers cancel."""
        self.released = True
        for task in list(self.tasks):
            task.cancel()
        self.flush_rewrites()
        self.idempotent_requests.clear()

    def record_call(self, call: ModelCall) -> None:
        if self.released:
            return
        self.trace.calls.append(call)
        if self.limits.turn_capped(call):
            self.trace.stop("max_turn_tokens")
        self.trace.notify()

    async def refused(self) -> str | None:
        """Check limits and trace stops before each model call, including the first."""
        if (limit := self.limits.reached(self.trace)) is not None:
            self.trace.stop(limit)
            logger.debug("Reached the %s limit", limit)
            return limit
        for stop in self.trace_stops:
            try:
                triggered, info = unpack_hook(
                    await self._call_hook(stop, {Trace: self.trace}), bool
                )
            except RolloutError:
                raise
            except Exception as error:
                raise TaskError(
                    f"@stop {_hook_name(stop)} failed: {type(error).__name__}: {error}"
                ) from error
            if triggered:
                self.trace.stop(_hook_name(stop), info=info)
                logger.debug("Stopped by @stop %s", _hook_name(stop))
                return _hook_name(stop)
        return None
