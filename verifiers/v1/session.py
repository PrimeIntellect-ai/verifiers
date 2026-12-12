"""The per-rollout unit the interception layer serves.

One `RolloutSession` per rollout, registered on an interception server under the rollout's
secret. The rollout constructs it (model ctx, trace, task `@stop`s, limits) and the server
drives it: assigns its model client at register, routes each intercepted model call to it,
runs `refused()` before each turn, and stashes the real failure on `error`. `RolloutLimits` is the framework's per-rollout
budget (turns / tokens), checked between turns.

Tool calls are policed from the same two boundaries. When a response commits, the request
hooks run once per proposed call (`gate_tool_calls`) — before the harness receives the
response — and their verdicts are served to the harness's gate (`decide_tool`). Tool results
are rewritten when the harness's next request carries them (`rewrite_request`), and every
rewrite is pinned to its call occurrence so the harness's own copy never reaches the model
or the graph.
"""

import asyncio
import contextlib
import copy
import hashlib
import inspect
import json
import re
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from functools import cached_property
from itertools import chain
from typing import TYPE_CHECKING, Any, Literal, TypeVar, get_origin, get_type_hints

from pydantic import TypeAdapter

from verifiers.v1 import graph
from verifiers.v1.clients import Client, ModelContext, ModelRoute
from verifiers.v1.configs.harness import DialectName
from verifiers.v1.configs.runtime import NetworkPolicyConfig
from verifiers.v1.dialects.base import CAPABILITY_NOTICE
from verifiers.v1.errors import HarnessError, RolloutError, TaskError
from verifiers.v1.harnesses.utils.compaction import bound_tool_message
from verifiers.v1.runtimes.deployment import ExecutionConnection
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
from verifiers.v1.utils.logging import (
    LogScope,
    current_scope,
    enter_scope,
    get_logger,
)

if TYPE_CHECKING:
    from verifiers.v1.harness import Harness, RemoteToolHandler
    from verifiers.v1.task import Task

logger = get_logger(__name__)

MCPProxy = Callable[[str, str], AbstractAsyncContextManager[str]]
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


async def call_hook(handler: Callable, available: dict[type, object]) -> object:
    result = invoke(handler, available)
    return await result if inspect.isawaitable(result) else result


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


def _tool_calls(messages: Iterable[Message]) -> dict[str, ToolCall]:
    calls: dict[str, ToolCall] = {}
    for msg in messages:
        if isinstance(msg, AssistantMessage) and msg.tool_calls:
            calls.update((call.id, call) for call in msg.tool_calls)
    return calls


def _tool_call(calls: dict[str, ToolCall], message: Message) -> ToolCall | None:
    if not isinstance(message, ToolMessage):
        return None
    return calls.get(
        message.tool_call_id,
        ToolCall(id=message.tool_call_id, name=message.name or "", arguments=""),
    )


def _make_record(
    handler: Callable,
    node: int | None,
    pos: int,
    calls: dict[str, ToolCall],
    message: Message,
    info: dict[str, Any],
) -> PendingRewrite:
    rec = InterceptRecord(
        handler=_hook_name(handler),
        node=node,
        tool_call=_tool_call(calls, message),
        info=copy.deepcopy(info),
    )
    return (pos if node is None else None, rec)


def _role_key(message: Message) -> tuple[type, str]:
    return (
        type(message),
        message.tool_call_id if isinstance(message, ToolMessage) else "",
    )


def _align_role_slice(
    before: Messages, after: Messages, nodes: list[int]
) -> Iterator[tuple[int, int]]:
    b_keys = [_role_key(m) for m in before]
    a_keys = [_role_key(m) for m in after]
    for tag, i1, i2, j1, j2 in SequenceMatcher(
        None, b_keys, a_keys, autojunk=False
    ).get_opcodes():
        if tag == "equal":
            yield from zip(range(i1, i2), nodes[j1:j2])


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
    if [_role_key(m) for m in before] == [_role_key(m) for m in trimmed]:
        return {i: prompt_nodes[i] for i in range(len(trimmed))}
    b_hashes = [graph.message_hash(m) for m in before]
    a_hashes = [graph.message_hash(_strip_notice(m)) for m in trimmed]
    mapping: dict[int, int] = {}
    for tag, i1, i2, j1, j2 in SequenceMatcher(
        None, b_hashes, a_hashes, autojunk=False
    ).get_opcodes():
        if tag == "equal":
            mapping.update(zip(range(i1, i2), prompt_nodes[j1:j2]))
        elif tag == "replace":
            mapping.update(
                (i1 + rel_i, nid)
                for rel_i, nid in _align_role_slice(
                    before[i1:i2], trimmed[j1:j2], prompt_nodes[j1:j2]
                )
            )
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
    """Per-rollout framework limits (None = no cap), checked before each turn is served.
    The first limit reached refuses the turn — halting any harness, the same mechanism as
    a @stop — and becomes the trace's stop condition. Each caps a trace computed property:
    `max_turns` -> num_turns, `max_input_tokens` -> num_input_tokens, `max_output_tokens` ->
    num_output_tokens, `max_total_tokens` -> num_total_tokens. Token caps are soft by one turn:
    they're checked between turns, so the turn that crosses a cap still completes.
    `max_turn_tokens` caps each response (applied through sampling) and stops the trace
    as soon as a response hits it, so a clean end after that response cannot name the
    trace instead."""

    max_turns: int | None = None
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    max_total_tokens: int | None = None
    max_turn_tokens: int | None = None

    def reached(self, trace: Trace) -> str | None:
        """The name of the first limit `trace` has reached, or None if within all caps."""
        if self.max_turns is not None and trace.num_turns >= self.max_turns:
            return "max_turns"
        if (
            self.max_input_tokens is not None
            and trace.num_input_tokens >= self.max_input_tokens
        ):
            return "max_input_tokens"
        if (
            self.max_output_tokens is not None
            and trace.num_output_tokens >= self.max_output_tokens
        ):
            return "max_output_tokens"
        if (
            self.max_total_tokens is not None
            and trace.num_total_tokens >= self.max_total_tokens
        ):
            return "max_total_tokens"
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
class RolloutSession:
    route: ModelRoute
    """Where its model turns go; `ctx` is the route's current context."""
    trace: Trace
    network_policy: NetworkPolicyConfig = field(default_factory=NetworkPolicyConfig)
    """The resolved execution policy, including task-level restrictions."""
    trace_stops: list[Callable] = field(default_factory=list)
    limits: RolloutLimits = field(default_factory=RolloutLimits)
    request_interceptors: list[Callable] = field(default_factory=list)
    response_interceptors: list[Callable] = field(default_factory=list)
    request_stops: list[Callable] = field(default_factory=list)
    response_stops: list[Callable] = field(default_factory=list)
    on_turn_input: Callable[[], None] | None = None
    """One-shot acknowledgement when a resumed harness reaches model inference."""
    log_scope: LogScope = field(default_factory=current_scope)
    """The rollout's log scope, re-entered by the handler tasks that serve it."""
    gates_tools: bool = False
    """Whether the harness asks `/tool` before executing each call (see
    `Harness.SUPPORTS_TOOL_INTERCEPTION`). Without that gate a pre-execution rewrite
    cannot be enforced, so it ends the rollout instead of letting the call run."""
    client: Client | None = None
    """The model client serving this rollout's turns. The interception server gives it the
    server-owned client for its route's endpoint config (one per distinct config) at
    `register` and again when the route changes, so every rollout it multiplexes shares one
    keepalive connection pool instead of opening its own."""
    proxy_mcp: MCPProxy | None = field(default=None, repr=False)
    """Register a host MCP backend on this session's interception server while serving."""
    reroute: Callable[[str], Awaitable[None]] | None = field(default=None, repr=False)
    """Point everything this rollout reaches the interception server through at a new
    base URL (the server replaced its tunnel). None when the rollout cannot move: its
    tunnel loss then fails it."""
    error: "RolloutError | None" = None
    """The latest unresolved model-call failure. The harness only sees it as an HTTP error, so
    when its program dies on it the rollout records this original error instead of a secondary
    `HarnessError`. A harness that completes cleanly after the failure handled it. Reset before
    each model turn, so a successful retry clears it."""
    aborted: "RolloutError | None" = None
    """A request hook's failure: the task, not the provider, refused a turn. The rollout
    ends the running segment with it (`Rollout.step`); the harness never sees it."""
    abort_event: asyncio.Event = field(default_factory=asyncio.Event)
    idempotent_requests: dict[str, IdempotentRequest] = field(default_factory=dict)
    """Explicit keys or marked SDK retries mapped to their replay state."""
    applied_outcome_ids: set[str] = field(default_factory=set, repr=False)
    """Hook outcomes already applied to the host trace, including retried deliveries."""
    released: bool = False
    """Set when the rollout unregisters the session: the trace is sealed (its conclusion is
    what scored and persisted), so a handler still in flight must not commit turns, record
    calls, or write state onto it — the in-memory trace must stay what the run produced."""
    tasks: set["asyncio.Task"] = field(default_factory=set)
    """Handler tasks currently serving this session. aiohttp does not cancel a handler when
    its client disconnects, so a request whose program died at teardown would keep driving
    the exchange (upstream call, simulator turn) — unregistering cancels these instead."""
    tool_decisions: dict[ToolResultKey, ToolMessage | None] = field(
        default_factory=dict
    )
    """The pre-execution verdict per proposed call occurrence: None to run it, else the result
    to return in place of local execution (a policy replacement or a remote execution result)."""
    remote_tool_results: set[ToolResultKey] = field(default_factory=set)
    """Keys in `tool_decisions` whose stored message came from remote execution (`"result"`)
    rather than a policy replacement (`"deny"`)."""
    remote_tool_handler: "RemoteToolHandler | None" = None
    execution_bridge: ExecutionConnection | None = None
    workspace_auth_provider: Callable[[], Awaitable[dict[str, Any]]] | None = field(
        default=None, repr=False
    )
    """Host callback that mints/refreshes a per-sandbox scoped gateway auth blob for the
    rollout's workspace VM (`POST /gateway/workspace-auth`)."""
    workspace_root: str | None = None
    """Mounted workspace directory inside the Harness VM (Prime FUSE or Docker volume).
    When set, `/tool` blocks harness-local file tools whose path arguments escape it."""
    check_volume_paths: Callable[[list[str]], Awaitable[bool]] | None = field(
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
    """The results the model must see, by issuing turn (or prefix) and call id: rewrites and
    results it substituted for blocked calls. The harness keeps its own copy of each in its
    history and re-sends it forever, so every request has these re-applied before the graph is
    matched — the trace holds the pinned version, and a differing copy would fork it at that node."""
    gated_tools: set[ToolResultKey] = field(default_factory=set)
    """Calls the harness's gate asked about before executing."""
    codex_version: str | None = None
    """The actual Codex harness pin. Other harnesses always require their own receipts."""
    codex_threads: dict[int, str] = field(default_factory=dict)
    """Native Codex thread IDs for matching hook events to sampled branches."""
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
    """Cleared while a memory snapshot of the box is taken (`hold`): nothing the box
    asked for is answered or written until it is set again, so the box the snapshot
    stops has seen exactly what the trace held when the hold began."""

    settled: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    """Cleared while a turn is between its commit and its reply being ready to send
    again (`committing`). A snapshot records the trace only when it is set: every
    reply on the trace can then be replayed to a box that did not get it."""
    _committing: int = 0
    asking: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    """Set while the box waits for a model turn or a tool gate verdict (`waits`): a
    harness that runs one tool at a time then runs none, so the box's tool servers are
    at rest too."""
    _asking: int = 0

    def __post_init__(self) -> None:
        self.flowing.set()
        self.settled.set()

    def bind_hooks(self, task: "Task", harness: "Harness") -> dict[str, float | None]:
        """Use identical hook boundaries in the evaluator and the harness VM."""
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
        self.tool_gate_can_deny = harness.can_gate_tool
        self.check_tool_call = harness.check_tool_call
        return skip_scoring

    @contextlib.contextmanager
    def waits(self) -> Iterator[None]:
        """The box waits for the answer to a request that comes before any tool runs."""
        self._asking += 1
        self.asking.set()
        try:
            yield
        finally:
            self._asking -= 1
            if not self._asking:
                self.asking.clear()

    @contextlib.contextmanager
    def committing(self) -> Iterator[None]:
        """A turn commits its reply to the trace and then stores it for replay."""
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
        """What a box restored from a snapshot taken now needs beside the trace, as plain
        data that survives a pickle or a msgpack round trip (`Checkpoint.session`).
        `Trace.rewind` takes the trace's part and `restore` the session's."""
        now = time.monotonic()
        return {
            "state": TypeAdapter(type(self.trace.state)).dump_python(
                self.trace.state, mode="json"
            ),
            "info": copy.deepcopy(self.trace.info),
            "rewrites": (
                len(self.trace.request_rewrites),
                len(self.trace.response_rewrites),
            ),
            "pins": [
                (prefix, call_id, message.model_dump(mode="json"))
                for (prefix, call_id), message in self.pinned_tool_results.items()
            ],
            "decisions": [
                (
                    prefix,
                    call_id,
                    None if verdict is None else verdict.model_dump(mode="json"),
                )
                for (prefix, call_id), verdict in self.tool_decisions.items()
            ],
            "remote_results": sorted(self.remote_tool_results),
            "outcomes": sorted(self.applied_outcome_ids),
            "gated": sorted(self.gated_tools),
            "codex_threads": list(self.codex_threads.items()),
            "delegated_denials": sorted(self.delegated_denials),
            "open_legacy_execs": [
                (node, call, cell)
                for (node, call), cell in self.open_legacy_execs.items()
            ],
            # A pin is keyed by the node that issued its call; requests that do not name
            # their path reach that node only through these.
            "issuers": [
                (prefix, call_id, sorted(nodes))
                for (prefix, call_id), nodes in self.tool_issuers.items()
            ],
            "dialects": list(self.tool_dialects.items()),
            "prepared": {k: n for k, n in self.prepared_users.items() if n > 0},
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
            "tool_receipts": [
                (
                    leaf,
                    call_id,
                    call.model_dump(mode="json"),
                    task.result(),
                )
                for (leaf, call_id), (call, task) in self._tool_receipts.items()
                if task.done() and not task.cancelled() and task.exception() is None
            ],
        }

    def restore(self, data: dict[str, Any]) -> None:
        """Take the session's part of a checkpoint (`checkpoint`), before the restored
        box reaches this session: its relay repeats the requests that waited."""
        self.pinned_tool_results.update(
            {
                (prefix, call_id): ToolMessage.model_validate(message)
                for prefix, call_id, message in data["pins"]
            }
        )
        self.tool_decisions.update(
            {
                (prefix, call_id): (
                    None if verdict is None else ToolMessage.model_validate(verdict)
                )
                for prefix, call_id, verdict in data["decisions"]
            }
        )
        self.applied_outcome_ids.update(data.get("outcomes", ()))
        self.remote_tool_results.update(
            (prefix, call_id) for prefix, call_id in data.get("remote_results", ())
        )
        self.gated_tools.update((prefix, call_id) for prefix, call_id in data["gated"])
        self.codex_threads.update(data.get("codex_threads", []))
        self.delegated_denials.update(
            (node, call_id) for node, call_id in data.get("delegated_denials", [])
        )
        self.open_legacy_execs.update(
            ((node, call), cell)
            for node, call, cell in data.get("open_legacy_execs", [])
        )
        for prefix, call_id, nodes in data.get("issuers", []):
            self.tool_issuers.setdefault((prefix, call_id), set()).update(nodes)
        self.tool_dialects.update(
            (node, dialect) for node, dialect in data.get("dialects", [])
        )
        self.prepared_users.update(data["prepared"])
        now = time.monotonic()
        for key, (path, digest, status, body, content_type) in data["replays"].items():
            self.idempotent_requests[key] = IdempotentRequest(
                binding=(path, digest),
                response=ReplayResponse(status, body, content_type),
                completed_at=now,
            )
        for leaf, call_id, call_data, decision in data.get("tool_receipts", ()):
            fut: asyncio.Future[dict] = asyncio.get_running_loop().create_future()
            fut.set_result(decision)
            self._tool_receipts[(leaf, call_id)] = (
                ToolCall.model_validate(call_data),
                fut,  # type: ignore[arg-type]
            )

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
        # These released CLIs gate tools inside a script but never gate exec itself.
        # Unknown releases and custom builds must consult the gate for the original ID.
        return self.codex_version in {"0.170.0", "0.171.0", "0.172.0"}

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
            ancestors = set(graph.path_node_ids(self.trace, node))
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
        self,
        leaves: list[tuple[int, AssistantMessage]],
        codex_thread_id: str | None,
    ) -> list[tuple[int, AssistantMessage]]:
        """Include yielded legacy cells that can still issue hooks on this thread."""
        leaf_ancestors = (
            {anc for leaf, _ in leaves for anc in graph.path_node_ids(self.trace, leaf)}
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
                for anc in graph.path_node_ids(self.trace, origin)[:-1]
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
        self,
        current: Request,
        active: set[int],
        node: int | None,
    ) -> tuple[Request, list[PendingRewrite]]:
        calls = _tool_calls((*(n.message for n in self.trace.nodes), *current.messages))
        records: list[PendingRewrite] = []
        for handler in self.request_interceptors if active else ():
            raw = await call_hook(
                handler, {Request: current.model_copy(deep=True), Trace: self.trace}
            )
            if raw is None:
                continue
            result, info = unpack_hook(raw, Request)
            changed = _diff_request_rewrite(current, result, active)
            if not changed:
                continue
            current = result
            records.extend(
                _make_record(handler, node, pos, calls, current.messages[pos], info)
                for pos in changed
            )
        return current, records

    async def _check_request_stops(self, current: Request) -> StopVerdict | None:
        for stop in self.request_stops:
            triggered, info = unpack_hook(
                await call_hook(
                    stop, {Request: current.model_copy(deep=True), Trace: self.trace}
                ),
                bool,
            )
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
        if self.request_interceptors:
            prepared_users = self.prepared_users.copy()
            for position in range(tail_start, len(request.messages)):
                message = request.messages[position]
                if isinstance(message, UserMessage):
                    if prepared_users:
                        key = graph.message_hash(message)
                        if prepared_users[key]:
                            prepared_users[key] -= 1
                            continue
                    candidates.add(position)
                elif (
                    isinstance(message, ToolMessage)
                    and tool_keys.get(position) not in self.pinned_tool_results
                ):
                    candidates.add(position)

        # A tool hook observes each result at the tail, including parallel calls.
        boundaries = [
            position + 1
            for position in range(tail_start, len(request.messages))
            if isinstance(request.messages[position], ToolMessage)
            and tool_keys.get(position) not in self.pinned_tool_results
        ]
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
                if run_stops and (stopped := await self._check_request_stops(current)):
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
        request_rewrites: Iterable[PendingRewrite] = (),
        response_rewrites: Iterable[InterceptRecord] = (),
        assistant_node: int | None = None,
        *,
        pre_request: Request | None = None,
        replay_key: str | None = None,
    ) -> None:
        """Consume prepared user turns and attach committed node ids in execution order."""
        pending_in_turn = list(
            self.inflight_rewrites.pop(replay_key, ())
            if replay_key is not None
            else request_rewrites
        )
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
        in_turn_ids: set[int] = set()
        in_turn_nodes: set[int] = set()
        for pos, rec in pending_in_turn:
            if pos is None:
                continue
            nid = node_by_pos.get(pos)
            rec.node = nid
            if nid is not None:
                in_turn_nodes.add(nid)
            in_turn.append(rec)
            in_turn_ids.add(id(rec))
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

    async def prepare_users(
        self, request: Request
    ) -> tuple[Request, list[InterceptRecord]]:
        """Intercept caller-owned user turns before the harness stores them."""
        known_path = (
            graph.path_node_ids(self.trace, len(self.trace.nodes) - 1)
            if self.trace.nodes
            else []
        )
        branch = [self.trace.nodes[i].message for i in known_path]
        rewritten, pending, _ = await self.rewrite_request(
            Request(messages=[*branch, *request.messages]),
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
        records: list[InterceptRecord] = []
        for pos, rec in pending:
            records.append(rec)
            if pos in user_slots:
                self.prepared_rewrites.append((user_slots[pos], rec))
        return Request(messages=tail), records

    async def rewrite_response(
        self, response: Response
    ) -> tuple[Response, list[InterceptRecord], StopVerdict | None]:
        """Run typed response interceptors and stops before harness delivery."""
        records: list[InterceptRecord] = []
        try:
            for handler in self.response_interceptors:
                candidate = _hook_copy(response)
                raw = await call_hook(handler, {Response: candidate, Trace: self.trace})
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

            for stop in self.response_stops:
                candidate = _hook_copy(response)
                triggered, info = unpack_hook(
                    await call_hook(stop, {Response: candidate, Trace: self.trace}),
                    bool,
                )
                if triggered:
                    return response, records, (_hook_name(stop), info)
        except RolloutError:
            raise
        except Exception as error:
            raise TaskError(
                f"response interception failed: {type(error).__name__}: {error}"
            ) from error
        return response, records, None

    async def gate_tool_calls(
        self,
        node: int,
        dialect: DialectName | None = None,
        harness_history: Messages | None = None,
        *,
        codex_thread_id: str | None = None,
    ) -> StopVerdict | None:
        """Police the tool calls the assistant committed at `node` before the harness sees
        them: the request hooks run over the branch plus an empty result for each call, so a
        `@stop` refuses the whole response and a rewrite becomes that call's verdict — the
        harness's gate denies it and the model sees the rewritten result instead. Returns
        the stop verdict that fired, if any."""
        assistant = self.trace.nodes[node].message
        if dialect is not None:
            self.tool_dialects[node] = dialect
        if not (
            self.request_interceptors or self.request_stops or self.remote_tool_handler
        ) or not (isinstance(assistant, AssistantMessage) and assistant.tool_calls):
            return None
        if self.remote_tool_handler is not None and not self.gates_tools:
            raise HarnessError("split tool execution requires a harness tool gate")
        if self.codex_version and dialect == "responses" and codex_thread_id:
            self.codex_threads[node] = codex_thread_id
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
                self.check_tool_call(
                    call,
                    intercepted=bool(self.request_interceptors or self.request_stops),
                )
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
            if (
                not self.gates_tools
                or (
                    self.tool_gate_can_deny is not None
                    and not self.tool_gate_can_deny(call)
                )
                or (
                    self._legacy_codex_gate
                    and dialect == "responses"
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
                )
            ):
                # The harness would run the call regardless; only ending the rollout keeps
                # the transcript and the sandbox in agreement. A legacy wait controls an
                # existing cell, and a nested gate cannot distinguish sibling scripts.
                return records[-1].handler, records[-1].info
            self.tool_decisions[key] = verdict
        if self._legacy_codex_gate and dialect == "responses":
            for call in assistant.tool_calls:
                if _is_code_mode_wrapper(call, "exec"):
                    self.open_legacy_execs[node, call.id] = None
        return None

    @staticmethod
    def _decision_payload(
        verdict: ToolMessage | None, *, action: Literal["deny", "result"] = "deny"
    ) -> dict:
        if verdict is None:
            return {"action": "allow"}
        return {"action": action, "message": verdict.model_dump(exclude_none=True)}

    async def _run_remote_tool(self, call: ToolCall) -> ToolMessage:
        assert self.remote_tool_handler is not None
        verdict = await self.remote_tool_handler(call)
        if verdict.tool_call_id != call.id or verdict.name != call.name:
            raise HarnessError("remote tool handler returned the wrong call")
        return ToolMessage.model_validate(
            bound_tool_message(verdict.model_dump(exclude_none=True))
        )

    async def _tool_once(
        self,
        leaf: int,
        call: ToolCall,
        decide: Callable[[int, ToolCall], Awaitable[dict]],
    ) -> dict:
        key = (leaf, call.id)
        receipt = self._tool_receipts.get(key)
        if receipt is not None:
            previous, task = receipt
            if task.done() and (task.cancelled() or task.exception() is not None):
                self._tool_receipts.pop(key, None)
                receipt = None
            elif previous != call:
                raise HarnessError("tool call id was reused with different arguments")
        if receipt is None:
            task = asyncio.create_task(decide(leaf, call))
            self.adopt(task)
            self._tool_receipts[key] = (call, task)
        try:
            return await asyncio.shield(task)
        except BaseException:
            if task.done() and (task.cancelled() or task.exception() is not None):
                self._tool_receipts.pop(key, None)
            raise

    async def _execute_sampled_tool(self, leaf: int, call: ToolCall) -> dict:
        verdict = await self._run_remote_tool(call)
        key: ToolResultKey = (leaf, call.id)
        self.tool_decisions[key] = verdict
        self.remote_tool_results.add(key)
        self.pinned_tool_results[key] = verdict
        return self._decision_payload(verdict, action="result")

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
        leaves = [
            (leaf, message)
            for leaf in graph.leaves(self.trace)
            if isinstance(message := self.trace.nodes[leaf].message, AssistantMessage)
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
        ] or [
            (leaf, call)
            for leaf, call in calls
            if (name is None or call.name == name) and same_arguments(call, arguments)
        ]
        if len(matches) > 1:
            matches = [
                (leaf, call)
                for leaf, call in matches
                if (name is None or call.name == name)
                and same_arguments(call, arguments)
            ] or matches
        handler = self.remote_tool_handler
        if len(matches) == 1:
            leaf, call = matches[0]
            if handler is not None and name is not None and name != call.name:
                raise HarnessError("split tool gate call differs from the sampled call")
            key: ToolResultKey = (leaf, call.id)
            self.gated_tools.add(key)
            verdict = self.tool_decisions.get(key)
            if verdict is None and handler is not None:
                native_tools = handler.native_tools
                if native_tools is None or call.name in native_tools:
                    if key not in self.tool_decisions:
                        raise HarnessError("split tool gate has no policy decision")
                    return await self._tool_once(leaf, call, self._execute_sampled_tool)
            action: Literal["deny", "result"] = (
                "result" if key in self.remote_tool_results else "deny"
            )
            return self._decision_payload(verdict, action=action)
        elif matches or not name or (self.codex_version and name in ("exec", "wait")):
            raise HarnessError(
                f"tool gate asked about {tool_call_id!r}, which matches "
                f"{len(matches)} proposed calls"
            )
        else:
            if self.remote_tool_handler is not None:
                raise HarnessError("split tool gate received an unsampled call")
            if self.codex_version:
                # A completed summary is an assistant leaf too, but cannot issue a hook.
                leaves = [
                    (leaf, message) for leaf, message in leaves if message.tool_calls
                ]
            if self._legacy_codex_gate and self.open_legacy_execs:
                leaves = self._legacy_nested_candidates(
                    leaves, codex_thread_id if known_codex_thread else None
                )
            # Non-matching native calls (e.g. RLM `jobs.start` / `services.start` or
            # Codex Code Mode nested tools) have no single sampled model tool_call.
            native_worker = (
                self.remote_tool_handler is None
                and self.execution_bridge is not None
                and bool(self.execution_bridge.commands)
                and not self.codex_version
            )
            assistant_leaves = [leaf for leaf, _ in leaves]
            native_leaves = (
                graph.leaves(self.trace) if native_worker else assistant_leaves
            )
            if self.codex_version:
                if len(leaves) != 1:
                    raise HarnessError(
                        f"Cannot identify the issuing turn for nested tool {tool_call_id!r}: {len(leaves)} candidate turns"
                    )
                spawn_node, spawn_message = leaves[0]
                verdict = self._legacy_delegated_denial(
                    spawn_node, spawn_message, tool_call_id, name
                )
                if verdict is not None:
                    return self._decision_payload(verdict, action="deny")
                return await self._decide_native_tool(
                    spawn_node, tool_call_id, name, arguments
                )
            if not native_leaves and not native_worker:
                raise HarnessError(
                    "native tool gate requires one active conversation branch"
                )
            if len(native_leaves) > 1:
                if not native_worker:
                    raise HarnessError(
                        "native tool gate requires one active conversation branch"
                    )
                if len(assistant_leaves) == 1:
                    target_leaf = assistant_leaves[0]
                elif self.request_interceptors or self.request_stops:
                    raise HarnessError(
                        "native tool gate cannot determine conversation branch "
                        "across multiple active branches"
                    )
                else:
                    return {"action": "allow"}
            else:
                target_leaf = native_leaves[0] if native_leaves else -1
            return await self._decide_native_tool(
                target_leaf, tool_call_id, name, arguments
            )

    async def _decide_native_tool(
        self, leaf: int, tool_call_id: str, name: str, arguments: object
    ) -> dict:
        """Judge native commands after their harness has resolved arguments.

        Some environments also issue setup commands before the first model turn.
        These use the same policy boundary and retry receipts as sampled calls.
        """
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
        if branch and isinstance(branch[-1], AssistantMessage):
            assistant = branch.pop()
            known_path = known_path[:-1]
            assistant = assistant.model_copy(
                update={
                    "tool_calls": [
                        *(
                            previous
                            for previous in assistant.tool_calls or []
                            if previous.id != call.id
                        ),
                        call,
                    ]
                }
            )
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
            decision = {"action": "stop", "reason": stop_name}
        else:
            if records:
                self.trace.notify()
            verdict = request.messages[-1]
            assert isinstance(verdict, ToolMessage)
            if verdict == probe:
                if self.remote_tool_handler is not None:
                    decision = self._decision_payload(
                        await self._run_remote_tool(call), action="result"
                    )
                else:
                    decision = self._decision_payload(None)
            else:
                decision = self._decision_payload(verdict, action="deny")
        return decision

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

    async def refused(self) -> str | None:
        """The framework's limits (turns / token budget) and `@stop` checks, run before each
        model call. Sets the stop condition and returns its name, else None. A refused first
        call halts the harness (its model call errors out); HarnessSession.turn treats it as clean. A task
        that ends a trajectory from `trace.state` does it with its own `@stop` (run here generically),
        so the interception server holds no opinion about the state's contents."""
        if (limit := self.limits.reached(self.trace)) is not None:
            self.trace.stop(limit)
            logger.debug("Reached the %s limit", limit)
            return limit
        for stop in self.trace_stops:
            try:
                triggered, info = unpack_hook(
                    await call_hook(stop, {Trace: self.trace}), bool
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
