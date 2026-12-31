from __future__ import annotations

import copy
import functools
import math
import time
import traceback
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import TYPE_CHECKING, Annotated, Any, Generic, Literal, Self, get_args

import numpy as np
from pydantic import (
    BaseModel,
    Field,
    PlainSerializer,
    PrivateAttr,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    TypeAdapter,
    computed_field,
    field_serializer,
    model_validator,
)
from pydantic_core import to_json as pydantic_to_json
from typing_extensions import TypeVar

if TYPE_CHECKING:
    from verifiers.v1.judge import JudgeResponse

from verifiers.v1 import graph
from verifiers.v1.configs.agent import AgentConfig, WireAgentConfig
from verifiers.v1.configs.sampling import SamplingConfig
from verifiers.v1.errors import ProviderError, stop_condition
from verifiers.v1.graph import RECORD_FLOAT_DECIMALS, MessageNode
from verifiers.v1.runtimes import RuntimeInfo, Snapshot
from verifiers.v1.semantic import ACPInfo, ParentLink, SemanticEdgeSet
from verifiers.v1.state import State, StateT
from verifiers.v1.task import DataT, Task, WireTaskData
from verifiers.v1.types import (
    AssistantMessage,
    FinishReason,
    Message,
    Messages,
    Response,
    SamplerSupport,
    Tool,
    ToolCall,
    ToolMessage,
    Usage,
    content_text,
)

TRACE_VERSION = 1
"""Current version of the trace schema."""


TRAINING_ARRAY_FIELDS = frozenset({"routed_experts", "sampler_support"})
EXCLUDE_FIELDS: dict = {"nodes": {"__all__": set(TRAINING_ARRAY_FIELDS)}}
"""Raw tensor fields kept by `model_dump` but excluded from disk serialization."""

RECORD_DUMP_EXCLUDE: dict = {
    "nodes": {"__all__": set(graph.RECORD_STREAMS) | TRAINING_ARRAY_FIELDS}
}
"""What `to_record` leaves out of its pydantic dump: the wire-only tensors, and the per-token
streams, which the record encoder adds as numpy arrays. Pydantic's JSON mode cannot emit
numpy arrays, and building the streams as lists of Python numbers would be most of the cost
of a record."""


def merge_exclude(*excludes: dict | set | None) -> dict:
    """Pydantic `exclude` specs combined into one. A field that any spec excludes whole
    stays excluded whole."""
    merged: dict = {}
    for exclude in excludes:
        if not exclude:
            continue
        items = dict.fromkeys(exclude, True) if isinstance(exclude, set) else exclude
        for key, value in items.items():
            current = merged.get(key)
            if current is True or value is True or value is ...:
                merged[key] = True
            else:
                merged[key] = merge_exclude(current, value)
    return merged


def _json_fallback(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def encode_record_json(value: Any) -> bytes:
    """Compact UTF-8 JSON bytes for a trace/episode record, converting numpy arrays
    and mapping NaN/infinity to `null`."""
    return pydantic_to_json(value, inf_nan_mode="null", fallback=_json_fallback)


_SPLICE = f"\x00splice-{uuid.uuid4().hex}"
"""Holds a list field's place in a record head until its encoded items replace it."""
_SPLICE_JSON = encode_record_json(_SPLICE)
YIELD_INTERVAL_S = 0.001
"""How long `to_json` encodes before it releases the GIL to other threads."""


@functools.cache
def item_adapter(model: type[BaseModel], field: str) -> TypeAdapter:
    """Dumps one item of `model`'s list `field` as `model` itself does: as the declared
    item type, not the item's own class."""
    return TypeAdapter(get_args(model.model_fields[field].annotation)[0])


def _item_mask(index: int, info: SerializationInfo) -> tuple[int, Any]:
    return index, info.exclude


_Item = TypeVar("_Item")
_Position = Annotated[int, PlainSerializer(_item_mask)]
_INDEX_MASKS = TypeAdapter(list[_Position])
_FIELD_MASKS = TypeAdapter(dict[str, _Position])


def record_exclude(model: BaseModel, exclude: dict) -> dict:
    """Resolve a model-wide wildcard before splitting out its list field."""
    if "__all__" not in exclude:
        return exclude
    cls = type(model)
    fields = dict.fromkeys(
        [*cls.model_fields, *cls.model_computed_fields, *(model.model_extra or {})], 0
    )
    selected = _FIELD_MASKS.dump_python(fields, exclude=exclude)
    return {
        key: (selected[key][1] or {}) if key in selected else True for key in fields
    }


def record_items(
    items: list[_Item], exclude: dict, field: str
) -> Iterator[tuple[_Item, dict]]:
    """Pair each surviving item with its own exclusion mask.

    Stream uniform and unambiguous positional masks directly. Let Pydantic
    resolve wildcards and overlapping or out-of-range indices on positions only.
    """
    spec = exclude.get(field, {})
    if spec is True:
        return
    if spec.keys() <= {"__all__"}:
        mask = spec.get("__all__", {})
        if mask is not True:
            for item in items:
                yield item, mask
        return
    size = len(items)
    # Each item can be addressed from either end. Avoid choosing a precedence
    # when the same item appears under both keys.
    if all(
        type(i) is int and -size <= i < size and (i >= 0 or size + i not in spec)
        for i in spec
    ):
        for index, item in enumerate(items):
            mask = spec.get(index) or spec.get(index - size)
            if mask is not True:
                yield item, mask or {}
        return
    for index, mask in _INDEX_MASKS.dump_python(list(range(size)), exclude=spec):
        yield items[index], mask or {}


def head_exclude(exclude: dict, field: str) -> dict:
    """Leave an empty list to splice into, unless the field itself was removed."""
    if exclude.get(field) is True:
        return exclude
    return {**exclude, field: {"__all__": True}}


def splice_json(head: dict, field: str, items: Iterable[list[bytes]]) -> list[bytes]:
    """`head` as JSON parts, with the encoded `items` as the array at its `field`. A head
    without `field` (excluded whole) is encoded alone."""
    if field not in head:
        return [encode_record_json(head)]
    head[field] = _SPLICE
    before, after = encode_record_json(head).split(_SPLICE_JSON, 1)
    parts = [before, b"["]
    for index, item in enumerate(items):
        if index:
            parts.append(b",")
        parts.extend(item)
    parts += [b"]", after]
    return parts


def trace_record_parts(
    trace: Trace[Any, Any, Any],
    dump: Callable[..., dict[str, Any]],
    exclude: dict,
    float_decimals: int | None,
    exclude_none: bool,
) -> tuple[dict, Iterator[dict]]:
    """Dump the record head and encode the selected nodes in source order."""
    head = dump(
        mode="json",
        exclude=head_exclude(exclude, "nodes"),
        exclude_none=exclude_none,
    )

    def nodes() -> Iterator[dict]:
        adapter = item_adapter(type(trace), "nodes")
        skipped = dict.fromkeys(RECORD_DUMP_EXCLUDE["nodes"]["__all__"], True)
        for node, mask in record_items(trace.nodes, exclude, "nodes"):
            record = adapter.dump_python(
                node,
                mode="json",
                exclude=mask | skipped if mask else skipped,
                exclude_none=exclude_none,
            )
            record.update(node.record_streams(float_decimals, exclude_none))
            yield record

    return head, nodes()


def trace_record(
    trace: Trace[Any, Any, Any],
    dump: Callable[..., dict[str, Any]],
    exclude: dict,
    float_decimals: int | None,
    exclude_none: bool,
) -> dict:
    exclude = record_exclude(trace, exclude)
    # Dump together when all nodes survive and no indexed rule overrides
    # the array exclusions. The streams are attached in source order below.
    spec = exclude.get("nodes", {})
    arrays = RECORD_DUMP_EXCLUDE["nodes"]["__all__"]
    if spec is not True and all(
        mask is not True and (key == "__all__" or arrays.isdisjoint(mask))
        for key, mask in spec.items()
    ):
        record = dump(
            mode="json",
            exclude=merge_exclude(RECORD_DUMP_EXCLUDE, exclude),
            exclude_none=exclude_none,
        )
        for fields, node in zip(record["nodes"], trace.nodes, strict=True):
            fields.update(node.record_streams(float_decimals, exclude_none))
        return record

    head, nodes = trace_record_parts(trace, dump, exclude, float_decimals, exclude_none)
    if "nodes" in head:
        head["nodes"] = list(nodes)
    return head


def trace_json_parts(
    trace: Trace[Any, Any, Any],
    dump: Callable[..., dict[str, Any]],
    exclude: dict,
    float_decimals: int | None,
    exclude_none: bool,
) -> list[bytes]:
    exclude = record_exclude(trace, exclude)
    head, nodes = trace_record_parts(trace, dump, exclude, float_decimals, exclude_none)

    def encoded_nodes() -> Iterator[list[bytes]]:
        last_yield = time.perf_counter()
        for record in nodes:
            # Release the GIL periodically so a waking event loop needn't wait for
            # CPython's full switch interval on each turn.
            if time.perf_counter() - last_yield > YIELD_INTERVAL_S:
                time.sleep(0)
                last_yield = time.perf_counter()
            yield [encode_record_json(record)]

    return splice_json(head, "nodes", encoded_nodes())


class PolicySpan(BaseModel):
    """Live policy versions spanned while generating an episode."""

    start: int
    end: int

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if self.end < self.start:
            raise ValueError("policy span end must be at least its start")
        return self

    @computed_field
    @property
    def drift(self) -> int:
        return self.end - self.start


class TrainWorkInfo(BaseModel):
    type: Literal["train"] = "train"
    step: int
    """The training step at which the episode was dispatched."""
    policy: PolicySpan | None = None
    """The live policy used for generation; None for frozen-policy work."""


class EvalWorkInfo(BaseModel):
    type: Literal["eval"] = "eval"
    step: int
    """The training step at which the episode was dispatched."""
    policy: PolicySpan | None = None
    """The live policy used for generation; None for frozen-policy work."""


WorkInfo = Annotated[TrainWorkInfo | EvalWorkInfo, Field(discriminator="type")]


class TrainRunInfo(BaseModel):
    """A training run and the kind of work this episode performed for it."""

    type: Literal["train"] = "train"
    id: str
    name: str | None = None
    work: WorkInfo


class EvalRunInfo(BaseModel):
    """A standalone evaluation run."""

    type: Literal["eval"] = "eval"
    id: str
    name: str | None = None


RunInfo = Annotated[TrainRunInfo | EvalRunInfo, Field(discriminator="type")]


class TimeSpan(BaseModel):
    """Wall-clock timestamps, with their duration in seconds."""

    start: float = 0.0
    end: float = 0.0

    @computed_field
    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start) if self.end else 0.0


class TimeSplit(BaseModel):
    """Records a measured duration in seconds."""

    duration: float = 0.0


class AgentSpan(TimeSpan):
    model: TimeSplit = Field(default_factory=TimeSplit)
    harness: TimeSplit = Field(default_factory=TimeSplit)
    checkpoint: TimeSplit = Field(default_factory=TimeSplit)
    """Time the sandbox spent taking checkpoint captures (`Checkpoint.held`)."""


class Timing(BaseModel):
    start: float = Field(default_factory=time.time)
    boot: TimeSpan = Field(default_factory=TimeSpan)
    setup: TimeSpan = Field(default_factory=TimeSpan)
    agent: AgentSpan = Field(default_factory=AgentSpan)
    finalize: TimeSpan = Field(default_factory=TimeSpan)
    scoring: TimeSpan = Field(default_factory=TimeSpan)


class Error(BaseModel):
    type: str
    message: str
    status_code: int | None = None
    traceback: str | None = None
    attempt: int = 0
    stage: str | None = None
    """The rollout stage that failed (`setup`, `agent`, `finalize`, `scoring`), when known."""

    @classmethod
    def from_exception(
        cls, error: BaseException, *, attempt: int = 0, stage: str | None = None
    ) -> Self:
        """Record `error`. The traceback is formatted from the exception object, so
        this also works after its handler has exited (e.g. in a `finally`)."""
        return cls(
            type=type(error).__name__,
            message=str(error),
            status_code=getattr(error, "status_code", None),
            attempt=attempt,
            stage=stage,
            # Provider errors already carry the actionable upstream diagnostic.
            traceback=None
            if isinstance(error, ProviderError)
            else "".join(traceback.format_exception(error)),
        )


class VersionInfo(BaseModel):
    version: str
    commit: str | None = None


def _current_build() -> VersionInfo:
    # Lazy: `verifiers/__init__` (and its v0 surface) must not load with this module.
    from verifiers import __version__
    from verifiers.v1.utils.version import verifiers_commit

    return VersionInfo(version=__version__, commit=verifiers_commit())


AgentConfigT = TypeVar("AgentConfigT", bound=AgentConfig, default=AgentConfig)
_MISSING = object()


def _is_all(spec: Any) -> bool:
    return spec is True or spec is ...


def _field_excluded(key: Any, spec: Any, *, allow_all: bool = False) -> bool:
    if _is_all(spec):
        return True
    if isinstance(spec, set):
        return key in spec or (allow_all and "__all__" in spec)
    if isinstance(spec, dict):
        return _is_all(spec.get(key)) or (allow_all and _is_all(spec.get("__all__")))
    return False


def _field_included(key: Any, spec: Any, *, allow_all: bool = False) -> bool:
    if spec is None or _is_all(spec):
        return True
    if isinstance(spec, set):
        return key in spec or (allow_all and "__all__" in spec)
    if isinstance(spec, dict):
        if key in spec:
            return spec[key] is not False
        return allow_all and "__all__" in spec and spec["__all__"] is not False
    return True


def _combine_filter_specs(base: Any, override: Any) -> Any:
    if base is None:
        return override
    if override is None:
        return base
    if _is_all(base) or _is_all(override):
        return True
    if isinstance(base, (dict, set)) and isinstance(override, (dict, set)):
        return merge_exclude(base, override)
    return override


def _child_filter(spec: Any, *keys: Any) -> Any:
    if not isinstance(spec, dict):
        return None
    result: Any = None
    for key in keys:
        result = _combine_filter_specs(result, spec.get(key))
    return result


def _preserve_significant_nones(
    value: Any,
    dumped: Any,
    full: Any,
    *,
    by_alias: bool | None,
    include: Any,
    exclude: Any,
) -> Any:
    """Restore `None` values dropped by `exclude_none=True` when omitting them would
    change reloading (required fields, fields whose default is not `None`, and
    `extra="allow"` entries such as `WireHarnessConfig` overrides).

    `full` is the same serialization with `exclude_none=False`. A key is restored
    only if `full` has it, so Pydantic's own choices about which fields to emit
    (declared vs. runtime type of nested models, include/exclude, exclude_unset,
    `exclude_if`, `Field(exclude=True)`) carry over unchanged."""

    def recurse(child: Any, dumped_child: Any, full_child: Any, *keys: Any):
        _preserve_significant_nones(
            child,
            dumped_child,
            full_child,
            by_alias=by_alias,
            include=_child_filter(include, *keys),
            exclude=_child_filter(exclude, *keys),
        )

    if (
        isinstance(value, BaseModel)
        and isinstance(dumped, dict)
        and isinstance(full, dict)
    ):
        model_cls = type(value)
        use_alias = (
            bool(model_cls.model_config.get("serialize_by_alias", False))
            if by_alias is None
            else by_alias
        )
        for name, field in model_cls.model_fields.items():
            key = (
                (field.serialization_alias or field.alias or name)
                if use_alias
                else name
            )
            if key not in full:
                continue
            attr = getattr(value, name, _MISSING)
            if attr is _MISSING:
                continue
            if attr is None:
                if key not in dumped and (
                    field.is_required()
                    or field.get_default(
                        call_default_factory=True, validated_data=value.__dict__
                    )
                    is not None
                ):
                    dumped[key] = None
            elif key in dumped:
                recurse(attr, dumped[key], full[key], name)
        if model_cls.model_config.get("extra") == "allow":
            for name, attr in (value.model_extra or {}).items():
                if name not in full:
                    continue
                if attr is None:
                    dumped.setdefault(name, None)
                elif name in dumped:
                    recurse(attr, dumped[name], full[name], name)
    elif (
        isinstance(value, (list, tuple))
        and isinstance(dumped, (list, tuple))
        and isinstance(full, (list, tuple))
    ):
        # `exclude_none` keeps `None` items, so `dumped` and `full` align by index.
        n = len(value)
        dumped_iter = iter(zip(dumped, full))
        for i, item in enumerate(value):
            neg = i - n
            if (
                _field_excluded(i, exclude, allow_all=True)
                or _field_excluded(neg, exclude, allow_all=True)
                or not (
                    _field_included(i, include, allow_all=True)
                    or _field_included(neg, include, allow_all=True)
                )
            ):
                continue
            pair = next(dumped_iter, None)
            if pair is None:
                break
            recurse(item, pair[0], pair[1], "__all__", i, neg)
    elif (
        isinstance(value, dict) and isinstance(dumped, dict) and isinstance(full, dict)
    ):
        for k, v in value.items():
            if _field_excluded(k, exclude, allow_all=True) or not _field_included(
                k, include, allow_all=True
            ):
                continue
            dk = k if k in dumped else str(k)
            if dk in dumped and dk in full:
                recurse(v, dumped[dk], full[dk], "__all__", k)
    return dumped


@functools.cache
def _declared_config_adapter(info_cls: type[BaseModel]) -> TypeAdapter[Any]:
    """Serializer for `AgentInfo.config`'s declared type (the TypeVar's bound when
    unparameterized), matching what Pydantic's own field `handler` uses."""
    annotation = info_cls.model_fields["config"].annotation
    if not isinstance(annotation, type):
        annotation = getattr(annotation, "__bound__", None) or AgentConfig
    return TypeAdapter(annotation)


class AgentInfo(BaseModel, Generic[AgentConfigT]):
    config: AgentConfigT
    """The resolved config that rebuilds the agent (`Agent(trace.agent.config)`)."""
    runtime: RuntimeInfo | None = None
    """The box the rollout ran in; None until provisioning."""
    name: str = "agent"
    """The env agent that produced this trace (the config field name, e.g. `solver`)."""
    trainable: bool = True
    """Whether this trace's tokens train the run's policy."""

    @field_serializer("config", mode="wrap")
    def _serialize_config(
        self,
        config: AgentConfigT,
        handler: SerializerFunctionWrapHandler,
        info: SerializationInfo,
    ) -> Any:
        # Pydantic wrap field serializers bind `handler` to the field's declared
        # type and ignore `serialize_as_any=True` (used by `verifiers.v1.delta`).
        options: dict[str, Any] = {
            "mode": info.mode,
            "include": None if _is_all(info.include) else info.include,
            "exclude": None if _is_all(info.exclude) else info.exclude,
            "context": info.context,
            "by_alias": info.by_alias,
            "exclude_unset": info.exclude_unset,
            "exclude_defaults": info.exclude_defaults,
            "round_trip": info.round_trip,
        }
        as_any = info.serialize_as_any and isinstance(config, BaseModel)
        if as_any:
            dumped = config.model_dump(
                **options, exclude_none=info.exclude_none, serialize_as_any=True
            )
        else:
            dumped = handler(config)
        if not info.exclude_none:
            return dumped
        # The same serialization keeping `None`s: its keys are the fields Pydantic
        # emitted for the declared types, so subclass-only fields stay out.
        if as_any:
            full = config.model_dump(**options, serialize_as_any=True)
        else:
            full = _declared_config_adapter(type(self)).dump_python(config, **options)
        return _preserve_significant_nones(
            config,
            dumped,
            full,
            by_alias=info.by_alias,
            include=info.include,
            exclude=info.exclude,
        )


class TraceTask(BaseModel, Generic[DataT]):
    """The task as recorded on the trace, self-describing without the run's config."""

    type: str
    """The Task class name (`type(task).__name__`)."""
    data: DataT
    """The (immutable) row being solved."""
    key: str | None = None
    """Stable task identity (``Task.key``); defaults to a hash of data excluding ``idx``."""
    hash: str | None = None
    """Content hash of ``data`` (``Task.hash``)."""

    @classmethod
    def from_task(cls, task: Task) -> Self:
        return cls(
            type=type(task).__name__, data=task.data, key=task.key, hash=task.hash
        )


class InterceptRecord(BaseModel):
    handler: str
    node: int | None = None
    """Index into `Trace.nodes` of the intercepted message node, or the issuing
    assistant node when a tool call was gated before execution."""
    tool_call: ToolCall | None = None
    """The tool call whose execution or output was intercepted, when applicable."""
    info: dict[str, Any] = Field(default_factory=dict)
    """Hook-supplied metadata (for example matched rule or reason)."""


class Reward(BaseModel):
    score: float
    weight: float = 1.0

    @property
    def value(self) -> float:
        return self.score * self.weight


class PolicyEvent(BaseModel):
    """A framework policy decision applied to a model call before inference."""

    code: str
    """Stable machine-readable reason for the decision."""
    paths: list[str]
    """Value-free native request paths affected by the decision."""


class ModelCall(BaseModel):
    """A model call, automatically recorded at intercept time."""

    node: int | None = None
    """Index into `Trace.nodes` of the assistant node this call committed."""
    model: str | None = None
    """The model requested from the provider."""
    sampling: SamplingConfig | None = None
    """The call's effective sampling settings (may differ from trace-level sampling)."""
    endpoint: str | None = None
    """The provider endpoint path the request went to (e.g. `/chat/completions`)."""
    finish_reason: FinishReason = None
    """Why the model stopped, normalized (`stop` / `length` / `tool_calls`)."""
    usage: Usage | None = None
    """Provider-reported token usage for this exchange, cache reads included."""
    time: TimeSpan = Field(default_factory=TimeSpan)
    """Wall-clock span from sending the request to the fully received response."""
    error: Error | None = None
    """The failure that ended this call, coupled to the exchange that caused it."""
    policy: PolicyEvent | None = None
    """Policy mediation applied to the request before this call."""
    acp: ACPInfo | None = None
    """Metadata advertised by the ACP harness for this model request."""


def min_new_input_tokens(calls: Iterable[ModelCall]) -> Iterator[tuple[ModelCall, int]]:
    """Per-call lower bound on newly fed-in tokens: each call's prompt beyond the
    previous call's final sequence, clamped at zero. Exact while the history is
    append-only; tokens the engine drops between calls (stripped reasoning, truncated
    history) register as an undercount of that call's new input rather than going
    negative."""
    prev_total = 0
    for call in calls:
        if call.usage is None:
            continue
        yield call, max(0, call.usage.input_tokens - prev_total)
        prev_total = call.usage.total_tokens


WORKSPACE = "workspace"
"""The key of the box's own snapshot in `Checkpoint.snapshots`."""


def tool_snapshot_key(server: str) -> str:
    """The key of a tool server VM's snapshot in `Checkpoint.snapshots`."""
    return f"tool:{server}"


class Checkpoint(BaseModel):
    """Snapshots of the rollout's running VMs, memory included, taken in one stop: the
    box holds the effects of `node`'s conversation and still runs the harness program.
    A retry restores it (`Trace.rewind`) into new VMs that continue every process."""

    id: str
    """The id of the box's snapshot, which names the checkpoint."""
    snapshots: dict[str, Snapshot]
    """Each VM's snapshot (`RuntimeBackend.snapshot`), by the VM's role: the box's under
    `WORKSPACE`, each tool server VM's under `tool_snapshot_key`. A restore needs all
    of them, and whoever deletes the checkpoint deletes each."""
    node: int | None = None
    """The last committed node when the snapshot was taken; None before the first
    turn. The restored box asks again for whatever was open after it."""
    session: dict[str, Any] | None = Field(None, exclude=True)
    """What the host held beside the trace when the snapshot was taken, as plain data
    (`RolloutSession.checkpoint`): the trace's state, `info` and rewrite counts, the
    pinned tool results, tool verdicts, prepared user messages, the replies not yet in
    the box, and under `live` what continues the restored box (its program, relay and
    the harness and tool server credentials). A trace saved for another process carries it on the
    checkpoint it continues from (`verifiers.v1.restore.restorable`)."""
    agent_time: float = 0.0
    """Seconds of the agent's time budget the rollout had spent when the snapshot was
    taken; a restore gets the rest."""
    time: TimeSpan = Field(default_factory=TimeSpan)
    """From the snapshot request until it was durable (restorable); `end` stays 0 while
    it is not."""
    captured: float = 0.0
    """When the provider named the snapshot. The box had seen its last reply before
    then, so the snapshot holds what the trace holds at this point."""
    held: float = 0.0
    """Wall time from the snapshot request until the box ran again, excluding the
    background upload."""
    bytes: int | None = None
    """The snapshot's stored size, which the provider bills, once it is durable."""
    restored: bool = False
    """Whether a retry restored the run from this snapshot."""
    pinned: bool = False
    """Whether the rollout's owner holds the snapshot (`save_all`): no rollout deletes
    it, the owner does."""
    deleted: bool = False
    """Whether a snapshot of the checkpoint was deleted (by
    `RolloutCheckpointConfig.keep`, or once the run is final): it can no longer be
    restored."""

    @model_validator(mode="before")
    @classmethod
    def _legacy_snapshot(cls, data: Any) -> Any:
        # TODO: remove once restore files from before `snapshots` (2026-12) are gone.
        if isinstance(data, dict) and "snapshot" in data and "snapshots" not in data:
            data = {**data, "snapshots": {WORKSPACE: data["snapshot"]}}
            del data["snapshot"]
        return data

    @property
    def workspace(self) -> Snapshot:
        """The box's snapshot."""
        return self.snapshots[WORKSPACE]

    def tool_snapshots(self) -> dict[str, Snapshot]:
        """The tool server VMs' snapshots, by server name."""
        prefix = tool_snapshot_key("")
        return {
            key.removeprefix(prefix): snapshot
            for key, snapshot in self.snapshots.items()
            if key.startswith(prefix)
        }


def _concat(parts: list[list | np.ndarray], dtype: type[np.generic]) -> np.ndarray:
    """Node streams (lists or arrays) joined into one array of `dtype`."""
    if not parts:
        return np.zeros(0, dtype=dtype)
    return np.concatenate([np.asarray(part, dtype=dtype) for part in parts])


class Branch(BaseModel):
    """A root-to-leaf message-graph path; each branch becomes one training sample."""

    index: int
    nodes: list[MessageNode]
    calls: list[ModelCall] = Field(default_factory=list)
    trainable: bool = True
    """Whether this physical path contributes a training sample."""
    mm_token_type_id_map: dict[int, int] = Field(default_factory=dict)
    """The trace's `mm_token_type_id_map`, carried so `mm_token_type_ids` is self-contained."""

    @property
    def messages(self) -> Messages:
        return [n.message for n in self.nodes]

    @property
    def tools(self) -> list[Tool]:
        return self.nodes[0].tools if self.nodes else []

    @property
    def token_ids(self) -> np.ndarray:
        """int32 training input IDs formed by concatenating node token spans."""
        return _concat([n.token_ids for n in self.nodes], np.int32)

    @property
    def sampled_mask(self) -> np.ndarray:
        """Per-token trainable flag aligned to `token_ids`: True for the model-sampled
        (completion) tokens, False for prompt/template scaffold."""
        return _concat([n.mask for n in self.nodes], np.bool_)

    def spread(
        self, values: Callable[[MessageNode], list[float] | np.ndarray | None]
    ) -> np.ndarray:
        """A per-sampled-token node field widened to `token_ids` (float32): each node's values
        land on its sampled positions in order, 0.0 everywhere else. A node holding fewer values
        than sampled tokens reads 0.0 past them; extra values are dropped."""
        out = np.zeros(sum(len(n.mask) for n in self.nodes), dtype=np.float32)
        offset = 0
        for node in self.nodes:
            node_values = values(node)
            if node_values is not None and len(node_values):
                positions = np.flatnonzero(node.mask)
                k = min(len(positions), len(node_values))
                out[offset + positions[:k]] = node_values[:k]
            offset += len(node.mask)
        return out

    @property
    def logprobs(self) -> np.ndarray:
        """Per-token sampling logprobs aligned to `token_ids` — the node logprobs spread onto
        their sampled positions, 0.0 on every non-sampled token."""
        return self.spread(lambda node: node.logprobs)

    @property
    def advantages(self) -> np.ndarray | None:
        """Per-token credit aligned to `token_ids`, spread like `logprobs` — or `None` when no node
        on the path was ever assigned any, which a branch of zeros would otherwise be
        indistinguishable from. A partially assigned path spreads, the unassigned nodes reading
        0.0."""
        if all(node.advantages is None for node in self.nodes):
            return None
        return self.spread(lambda node: node.advantages)

    @property
    def reference_logprobs(self) -> np.ndarray | None:
        """Reference-model logprobs aligned to `token_ids`, or None when unscored."""
        if all(node.reference_logprobs is None for node in self.nodes):
            return None
        return self.spread(lambda node: node.reference_logprobs)

    @property
    def trainer_logprobs(self) -> np.ndarray | None:
        """Trainer-recomputed logprobs aligned to `token_ids`, or None when unannotated."""
        if all(node.trainer_logprobs is None for node in self.nodes):
            return None
        return self.spread(lambda node: node.trainer_logprobs)

    @property
    def entropies(self) -> np.ndarray | None:
        """Trainer policy entropies aligned to `token_ids`, or None when unannotated."""
        if all(node.entropies is None for node in self.nodes):
            return None
        return self.spread(lambda node: node.entropies)

    def loss_weights(self, name: str) -> np.ndarray | None:
        """One named float32 loss-weight stream aligned to `token_ids`, or None when absent."""
        if all(
            node.loss_weights is None or name not in node.loss_weights
            for node in self.nodes
        ):
            return None
        parts = []
        for node in self.nodes:
            node_weights = (node.loss_weights or {}).get(name)
            if node_weights is None:
                parts.append(np.zeros(len(node.token_ids), dtype=np.float32))
                continue
            if len(node_weights) != len(node.token_ids):
                raise ValueError(
                    f"loss weight stream {name!r} must align with node token_ids: "
                    f"got {len(node_weights)}, expected {len(node.token_ids)}"
                )
            parts.append(node_weights)
        return _concat(parts, np.float32)

    @property
    def mm_token_type_ids(self) -> np.ndarray | None:
        """Per-token int32 modality markers aligned to `token_ids` (0 = text, 1 = image
        placeholder, 2 = video placeholder); None when none are present."""
        if not self.mm_token_type_id_map:
            return None
        token_ids = self.token_ids
        token_types = np.zeros(len(token_ids), dtype=np.int32)
        for token, token_type in self.mm_token_type_id_map.items():
            token_types[token_ids == token] = token_type
        return token_types if token_types.any() else None

    @property
    def routed_experts(self) -> np.ndarray | None:
        nodes = [n for n in self.nodes if len(n.token_ids)]
        if not nodes or any(n.routed_experts is None for n in nodes):
            return None
        merged = np.concatenate([n.routed_experts for n in nodes], axis=0)
        total = sum(len(n.token_ids) for n in nodes)
        return merged if merged.shape[0] == total else None

    @property
    def sampler_support(self) -> SamplerSupport | None:
        """The sampler support aligned to this branch's token ids: one row per token, empty
        for tokens without one. `logprobs` is None unless every node's support carries them."""
        supports = [
            n.sampler_support for n in self.nodes if n.sampler_support is not None
        ]
        if not supports:
            return None
        counts_parts: list[np.ndarray] = []
        replayed_parts: list[np.ndarray] = []
        for node in self.nodes:
            counts = np.zeros(len(node.mask), dtype=np.int32)
            replayed = np.zeros(len(node.mask), dtype=np.bool_)
            if node.sampler_support is not None:
                sampled = np.nonzero(node.mask)[0]
                counts[sampled] = node.sampler_support.counts
                replayed[sampled] = node.sampler_support.replayed
            counts_parts.append(counts)
            replayed_parts.append(replayed)
        logprobs = None
        if all(support.logprobs is not None for support in supports):
            logprobs = np.concatenate([support.logprobs for support in supports])
        return SamplerSupport(
            ids=np.concatenate([support.ids for support in supports]),
            counts=np.concatenate(counts_parts),
            replayed=np.concatenate(replayed_parts),
            logprobs=logprobs,
        )

    @property
    def usage(self) -> Usage | None:
        return Usage.aggregate(c.usage for c in self.calls if c.usage is not None)

    @property
    def last_usage(self) -> Usage | None:
        return next(
            (c.usage for c in reversed(self.calls) if c.usage is not None), None
        )

    @computed_field
    @property
    def num_total_tokens(self) -> int:
        last = self.last_usage
        return last.total_tokens if last is not None else 0

    @computed_field
    @property
    def num_output_tokens(self) -> int:
        return sum(c.usage.completion_tokens for c in self.calls if c.usage is not None)

    @computed_field
    @property
    def num_input_tokens(self) -> int:
        """Fed-in tokens (system + user + tool), counted once; a lower bound whenever
        the engine drops tokens between calls."""
        return sum(increment for _, increment in min_new_input_tokens(self.calls))


class Trace(BaseModel, Generic[DataT, StateT, AgentConfigT]):
    version: int = TRACE_VERSION
    """The trace schema this trace serializes as."""
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    """Unique ID for this agent run, auto-generated. Stable across retries."""
    attempt: int = 1
    """Which attempt of the agent run this trace records, from 1."""
    verifiers: VersionInfo = Field(default_factory=_current_build)
    """The verifiers version that produced this trace."""
    task: TraceTask[DataT]
    """The task data that seeded this trace."""
    run: RunInfo | None = None
    """The run this trace belongs to, consumer-stamped with its episode's
    (`Episode.record_run`): trace stores such as Prime Traces key traces by it."""
    agent: AgentInfo[AgentConfigT]
    """The agent (harness x model x runtime) that produced this trace."""
    tools: list[Tool] = Field(default_factory=list)
    """Tools observed across requests; the latest definition wins for each identity."""

    nodes: list[MessageNode] = Field(default_factory=list)
    """The message graph, including physical and semantic parent links."""
    calls: list[ModelCall] = Field(default_factory=list)
    """Every model call; automatically recorded at intercept time + linked into `nodes`."""
    mm_token_type_id_map: dict[int, int] = Field(default_factory=dict)
    """Special-token id -> modality marker (1 = image placeholder, 2 = video placeholder)
    from the renderer that tokenized this trace, stamped at turn commit. Applied to a
    branch's `token_ids` by `Branch.mm_token_type_ids`; empty for text-only renderers."""
    request_rewrites: list[InterceptRecord] = Field(default_factory=list)
    """Request changes made by `@intercept`, in execution order."""
    response_rewrites: list[InterceptRecord] = Field(default_factory=list)
    """Response changes made by `@intercept`, in execution order."""
    checkpoints: list[Checkpoint] = Field(default_factory=list)
    """Snapshots of the run's box, oldest first; a retry restores the newest."""

    rewards: dict[str, Reward | None] = Field(default_factory=dict)
    """Named, weighted rewards; `None` means scoring didn't run (e.g. because of a
    preceding error)."""
    metrics: dict[str, float | None] = Field(default_factory=dict)
    """Unweighted, named metrics; `None` as in `rewards`."""
    passed: bool | None = None
    """Whether the trace solved its task (`Task.passed`), stamped once the episode
    is scored; `None` when the task gives no verdict or the episode failed first."""
    info: dict[str, Any] = Field(default_factory=dict)
    """Scratch space for task-specific metadata."""
    root_reply: str | None = None
    """The root agent's response when a trace contains descendant branches."""
    state: StateT = Field(default_factory=State, exclude=True)
    """Runtime (possibly, non-serializable) state shared across runtimes; excluded from serialization."""

    extra_usage: list[Usage] = Field(default_factory=list)
    """Usage from judges and other calls outside the agent's message graph."""

    is_completed: bool = False
    """Whether the trace completed."""
    ok: bool = False
    """Whether the trace completed successfully."""
    stop_condition: str | None = None
    """What stopped the trace."""
    stop_info: dict[str, Any] = Field(default_factory=dict)
    """Metadata attached when stopping (for example matched rule or reason)."""
    is_timeout: bool = False
    """Whether a stage deadline (setup, agent, finalize, or scoring) expired."""
    errors: list[Error] = Field(default_factory=list)
    """Every error captured across attempts, oldest to newest."""
    dropped: str | None = None
    """Why consumers leave this trace out of reward means and training batches; `None`
    keeps it. Independent of `ok`: a trace that completed cleanly can be dropped."""
    timing: Timing = Field(default_factory=Timing)

    _retry_usage: dict[str, int] | None = PrivateAttr(default=None)
    """Spent rollout retries, transferred with running checkpoints only."""
    _earlier_errors: tuple[Error, ...] = PrivateAttr(default=())
    """Errors of earlier fresh attempts until the owner joins them to this trace."""
    _head_index: dict = PrivateAttr(default_factory=dict)
    """Dialect -> replay key -> physical node ids in commit order."""
    _replay_view: Any = PrivateAttr(default=None)
    """The harness's `replay_view`, applied to both sides when the graph builder matches
    a replayed message against a stored node, with the request's dialect."""
    _on_change: Any = PrivateAttr(default=None)
    _task: Any = PrivateAttr(default=None)
    """The `Task` this trace ran, which judges it (`Task.passed`): in a multi-agent
    episode, each seat may run a task other than the episode's."""
    _pending: dict[int, list[Message]] = PrivateAttr(default_factory=dict)
    """The messages of the request in flight that no node holds yet (the harness's tool
    results and user turns): a preview for live watchers until the turn commits."""
    _generation: int = PrivateAttr(default=0)
    """Bumped by `rewind`: the graph is no longer an extension of what it was, so a
    consumer streaming it incrementally starts over."""

    @property
    def generation(self) -> int:
        """How many times the trace was rewound (`rewind`)."""
        return self._generation

    def watch(self, on_change: Callable[[Trace], None]) -> None:
        """Have `on_change` called at each of this trace's phase changes and turns."""
        self._on_change = on_change

    def notify(self) -> None:
        """The trace just changed shape (a phase span, a committed turn)."""
        if self._on_change is not None:
            self._on_change(self)

    @property
    def pending(self) -> list[Message]:
        """The uncommitted messages of every request in flight, in request order."""
        return [message for messages in self._pending.values() for message in messages]

    def preview(self, key: object, messages: Iterable[Message]) -> None:
        """Show watchers the uncommitted messages of one request in flight. Requests
        run concurrently (parallel agents share a trace), so each previews under its
        own `key` (the request object, held by identity) and only clears its own."""
        self._pending[id(key)] = list(messages)
        self.notify()

    def clear_preview(self, key: object) -> None:
        """The request's previewed messages are committed (or abandoned)."""
        self._pending.pop(id(key), None)

    @field_serializer("mm_token_type_id_map")
    def serialize_mm_token_type_id_map(self, mapping: dict[int, int]) -> dict[str, int]:
        """Binary wire formats forbid int map keys (msgpack's `strict_map_key`) —
        dump str keys; validation coerces them back to int."""
        return {str(k): v for k, v in mapping.items()}

    @computed_field
    @property
    def reward(self) -> float:
        return sum(r.value for r in self.rewards.values() if r is not None)

    @computed_field
    @property
    def is_format_violation(self) -> bool:
        """The harness rejected a terminal model response as invalid training output."""
        return self.stop_condition == "format_violation" or any(
            link.type == "format_violation"
            for node in self.nodes
            for link in node.semantic_parents
        )

    @computed_field
    @property
    def has_error(self) -> bool:
        return not self.ok

    @property
    def is_dropped(self) -> bool:
        return self.dropped is not None

    def _calls_by_node(self) -> dict[int, ModelCall]:
        return {c.node: c for c in self.calls if c.node is not None}

    @computed_field
    @property
    def num_input_tokens(self) -> int:
        """Fed-in tokens (system + user + tool), counted once across all branches —
        calls on shared branch prefixes contribute once, not once per branch."""
        calls = self._calls_by_node()
        if not calls:
            return 0
        # Parents precede children. Carry the last reported sequence length
        # through prompt nodes and calls without usage, including across forks.
        lengths: list[int] = []
        total = 0
        for i, node in enumerate(self.nodes):
            previous = lengths[node.parent] if node.parent is not None else 0
            call = calls.get(i)
            if call is not None and call.usage is not None:
                total += max(0, call.usage.input_tokens - previous)
                previous = call.usage.total_tokens
            lengths.append(previous)
        return total

    @computed_field
    @property
    def num_output_tokens(self) -> int:
        """Generated tokens per branch, counting shared completions once per leaf."""
        calls = self._calls_by_node()
        if not calls:
            return 0
        # Propagate leaf counts back to each shared prefix without building branches.
        leaves = [0] * len(self.nodes)
        total = 0
        for i in reversed(range(len(self.nodes))):
            count = leaves[i] or 1
            parent = self.nodes[i].parent
            if parent is not None:
                leaves[parent] += count
            call = calls.get(i)
            if call is not None and call.usage is not None:
                total += count * call.usage.completion_tokens
        return total

    @computed_field
    @property
    def num_total_tokens(self) -> int:
        """New input on the graph plus all generated tokens, including completions
        unlinked by a rewind. Input is a lower bound when the engine drops tokens."""
        return self.num_input_tokens + sum(
            c.usage.completion_tokens for c in self.calls if c.usage is not None
        )

    @computed_field
    @property
    def usage(self) -> Usage | None:
        """Provider-reported usage summed once per actual model call in this rollout."""
        return Usage.aggregate(c.usage for c in self.calls if c.usage is not None)

    @property
    def branches(self) -> list[Branch]:
        """One root-to-leaf view per graph leaf, with no duplicated node storage.

        A compaction attempt is a dangling physical leaf. It is trainable only when
        the harness resumed from it or declared it a terminal format violation.
        """
        by_node = self._calls_by_node()
        accepted_compaction_attempts = {
            link.node
            for node in self.nodes
            for link in node.semantic_parents
            if link.type == "compaction"
        }
        branches: list[Branch] = []
        for i, leaf in enumerate(graph.leaves(self)):
            path = graph.path_node_ids(self, leaf)
            is_compaction_attempt = any(
                link.type == "compaction_attempt"
                for link in self.nodes[leaf].semantic_parents
            )
            branches.append(
                Branch(
                    index=i,
                    nodes=[self.nodes[n] for n in path],
                    calls=[by_node[n] for n in path if n in by_node],
                    trainable=(
                        not is_compaction_attempt
                        or leaf in accepted_compaction_attempts
                        or any(
                            link.type == "format_violation"
                            for link in self.nodes[leaf].semantic_parents
                        )
                    ),
                    mm_token_type_id_map=self.mm_token_type_id_map,
                )
            )
        return branches

    def add_semantic_edges(self, edge_set: SemanticEdgeSet) -> None:
        """Add newly advertised ACP edges; cumulative replays are idempotent."""
        node_by_request: dict[str, int] = {}
        for call in self.calls:
            if call.acp is None or call.node is None:
                continue
            if not 0 <= call.node < len(self.nodes):
                raise ValueError(f"model call has invalid message node {call.node}")
            if not self.nodes[call.node].sampled:
                raise ValueError(f"model call node {call.node} is not sampled")
            # SDK retries are sequential. If more than one attempt commits, the last
            # sampled response is the logical request result consumed by the harness.
            node_by_request[call.acp.request_id] = call.node

        resolved_identities: set[tuple[int, int, str]] = set()
        additions: list[tuple[int, ParentLink]] = []
        for edge in edge_set.edges:
            endpoints: list[int] = []
            for request_id in (
                edge.source_request_id,
                edge.target_request_id,
            ):
                node = node_by_request.get(request_id)
                if node is None:
                    raise ValueError(
                        f"semantic edge request {request_id!r} has no committed message node"
                    )
                endpoints.append(node)
            source, target = endpoints
            if source == target:
                raise ValueError("semantic edge resolves to the same message node")
            identity = (source, target, edge.type)
            if identity in resolved_identities:
                raise ValueError(f"duplicate resolved semantic edge: {identity!r}")
            resolved_identities.add(identity)
            link = ParentLink(node=source, type=edge.type)
            if link in self.nodes[target].semantic_parents:
                continue

            additions.append((target, link))

        for target, link in additions:
            self.nodes[target].semantic_parents.append(link)

    @property
    def messages(self) -> Messages:
        """Messages on the final branch."""
        return graph.path(self, len(self.nodes) - 1) if self.nodes else []

    @property
    def last_message(self) -> Message:
        """The most recently stored message."""
        if not self.nodes:
            raise ValueError("trace has no messages")
        return self.nodes[-1].message

    @computed_field
    @property
    def num_branches(self) -> int:
        return len(graph.leaves(self))

    @computed_field
    @property
    def num_turns(self) -> int:
        return sum(1 for n in self.nodes if n.sampled)

    @computed_field
    @property
    def is_truncated(self) -> bool:
        """True for framework limits, failed compaction, or a length-finished response."""
        if self.stop_condition in (
            "max_turns",
            "max_input_tokens",
            "max_output_tokens",
            "max_total_tokens",
            "max_turn_tokens",
            "compaction_failed",
        ):
            return True
        last = next((c for c in reversed(self.calls) if c.error is None), None)
        return bool(last and last.finish_reason == "length")

    @property
    def assistant_messages(self) -> list[AssistantMessage]:
        """Every model response, in order — one per turn, branch-independent. Excludes
        prompt-supplied assistant messages (`sampled` is the provenance signal)."""
        return [
            n.message
            for n in self.nodes
            if n.sampled and isinstance(n.message, AssistantMessage)
        ]

    @property
    def tool_messages(self) -> list[ToolMessage]:
        """Every tool result, in order — branch-independent."""
        return [n.message for n in self.nodes if isinstance(n.message, ToolMessage)]

    @computed_field
    @property
    def last_reply(self) -> str:
        """The root agent's response, falling back to the last assistant message."""
        if self.root_reply is not None:
            return self.root_reply.strip()
        for node in reversed(self.nodes):
            if node.sampled and isinstance(node.message, AssistantMessage):
                return (node.message.content or "").strip()
        return ""

    @property
    def last_error(self) -> Error | None:
        """The last error captured across attempts."""
        return self.errors[-1] if self.errors else None

    @property
    def has_restored(self) -> bool:
        """Whether a retry restored this run from a checkpoint rather than starting over."""
        return any(checkpoint.restored for checkpoint in self.checkpoints)

    @property
    def transcript(self) -> str:
        """Text transcript of the last branch's messages."""
        blocks: list[str] = []
        for message in self.messages:
            lines = [f"[{message.role}]"]
            if isinstance(message, AssistantMessage):
                if message.content:
                    lines.append(message.content)
                lines.extend(
                    f"[tool_call {call.namespace + '.' if call.namespace else ''}"
                    f"{call.name}({call.arguments})]"
                    for call in message.tool_calls or []
                )
            else:
                if isinstance(message, ToolMessage) and message.name:
                    lines[0] = f"[{message.role} {message.name}]"
                if text := content_text(message.content):
                    lines.append(text)
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)

    def record_metric(self, name: str, value: float) -> None:
        self.metrics[name] = float(value)

    def record_metrics(self, values: Mapping[str, float]) -> None:
        for name, value in values.items():
            self.record_metric(name, value)

    def record_reward(self, name: str, value: float, weight: float = 1.0) -> None:
        """Record a finite reward; a trace that has no reward signal is dropped instead."""
        if not math.isfinite(value):
            raise ValueError(f"reward {name!r} must be finite, got {value}")
        reward = Reward(score=float(value), weight=float(weight))
        self.rewards[name] = reward

    def record_judge_call(
        self,
        *,
        name: str,
        request: Mapping[str, Any],
        response: JudgeResponse | Response,
    ) -> None:
        """Record one complete judge request/response exchange."""
        response_record = response.model_dump(
            exclude={"tokens"} if isinstance(response, Response) else None
        )
        if not isinstance(response, Response):
            message = AssistantMessage(content=response_record.pop("text"))
            response_record = {"message": message.model_dump(), **response_record}
        self.info.setdefault("judge_calls", []).append(
            {
                "name": name,
                "request": copy.deepcopy(dict(request)),
                "response": response_record,
            }
        )
        if response.usage is not None:
            self.extra_usage.append(response.usage)

    def stop(
        self,
        condition: str,
        override: bool = False,
        info: Mapping[str, Any] | None = None,
    ) -> None:
        """Stop the trace with a stop condition. The first condition wins unless
        `override` replaces it."""
        self.is_completed = True
        if override or self.stop_condition is None:
            self.stop_condition = condition
            self.stop_info = copy.deepcopy(dict(info)) if info else {}

    def drop(self, reason: str) -> None:
        """Leave the trace out of reward means and training batches. The first reason
        wins."""
        if self.dropped is None:
            self.dropped = reason

    def split_agent_time(self) -> None:
        """Split the agent span into model, checkpoint and harness time."""
        span = self.timing.agent
        if not span.end:
            return
        # A restored trace keeps the calls and checkpoints of the attempts before
        # this span.
        calls = sum(
            call.time.duration for call in self.calls if call.time.start >= span.start
        )
        held = sum(c.held for c in self.checkpoints if c.captured >= span.start)
        overlap = sum(
            max(
                0.0,
                min(call.time.end, c.time.start + c.held)
                - max(call.time.start, c.time.start),
            )
            for c in self.checkpoints
            if c.captured >= span.start and c.held
            for call in self.calls
            if call.time.start >= span.start
        )
        span.checkpoint.duration = min(held, span.duration)
        span.model.duration = min(
            max(0.0, calls - overlap), span.duration - span.checkpoint.duration
        )
        span.harness.duration = (
            span.duration - span.model.duration - span.checkpoint.duration
        )

    def record_timeout(self, stage: str) -> None:
        """Record a stage deadline's expiry, and stop the trace as `<stage>_timeout`.
        The deadline is what ended the trace, so it replaces any earlier stop
        condition (a finalize deadline can expire after `agent_completed`)."""
        self.is_timeout = True
        self.stop(f"{stage}_timeout", override=True)

    def rewind(self, checkpoint: Checkpoint) -> list[Snapshot]:
        """Roll the graph back to `checkpoint` — the nodes committed after it go, its own
        conversation stays sampled — and reopen the trace for another attempt: the outcome
        stamps reset, while `errors` and every call stay as the attempts' history (the
        calls of the dropped nodes unlinked, so usage still counts them). Returns the
        later box snapshots this drops."""
        keep = 0 if checkpoint.node is None else checkpoint.node + 1
        if keep > len(self.nodes):
            raise ValueError(f"checkpoint {checkpoint.id!r} is past this trace's graph")
        position = next(
            (i for i, c in enumerate(self.checkpoints, 1) if c.id == checkpoint.id),
            None,
        )
        if position is None:
            raise ValueError(f"checkpoint {checkpoint.id!r} is not on this trace")
        del self.nodes[keep:]
        for node in self.nodes:
            node.semantic_parents = [
                link for link in node.semantic_parents if link.node < keep
            ]
        self._head_index = {}
        self._pending = {}
        self._generation += 1
        for call in self.calls:
            if call.node is not None and call.node >= keep:
                call.node = None
        session = checkpoint.session
        if session is not None:
            self.state = TypeAdapter(type(self.state)).validate_python(session["state"])
            self.info = copy.deepcopy(session["info"])
            requests, responses = session["rewrites"]
            del self.request_rewrites[requests:]
            del self.response_rewrites[responses:]
        # The restored rollout re-stamps every stage span; the run's start stays.
        self.timing = Timing(start=self.timing.start)
        # Checkpoints are in the order they were taken: the ones after `checkpoint` hold
        # the future it rewinds past, including those at its own node.
        rewound = self.checkpoints[position:]
        del self.checkpoints[position:]
        dropped = [s for c in rewound if not c.pinned for s in c.snapshots.values()]
        self.rewards = {}
        self.metrics = {}
        self.dropped = None
        self.root_reply = None
        self.is_completed = False
        self.ok = False
        self.stop_condition = None
        self.stop_info = {}
        self.is_timeout = False
        return dropped

    def record_error(
        self, error: Exception, *, attempt: int = 0, stage: str | None = None
    ) -> None:
        """Record an error, and stop the trace as failed: `<boundary>_error` for a
        typed rollout error (`errors.stop_condition`), `error` for any other."""
        self.errors.append(Error.from_exception(error, attempt=attempt, stage=stage))
        self.ok = False
        self.stop(stop_condition(error))

    def to_record(
        self,
        float_decimals: int | None = RECORD_FLOAT_DECIMALS,
        exclude: dict | set | None = None,
    ) -> dict[str, Any]:
        """JSON record without raw tensors, which a python-mode `model_dump` keeps.
        Per-token node streams are numpy arrays (`graph.RECORD_STREAMS`): encode it with
        `to_json` or `encode_record_json`. Per-token float streams are
        rounded to `float_decimals` (`None` keeps every digit). `exclude` is a pydantic
        exclude spec for the other fields; the streams are always included."""
        return trace_record(
            self,
            self.model_dump,
            merge_exclude(exclude),
            float_decimals,
            exclude_none=False,
        )

    def to_json(
        self,
        float_decimals: int | None = RECORD_FLOAT_DECIMALS,
        exclude: dict | set | None = None,
    ) -> bytes:
        """`to_record` as compact UTF-8 JSON, byte for byte. NaN and infinity become
        `null`. Encoded one node at a time, like `Episode.to_json`, so a long trace does
        not stall other threads."""
        parts = trace_json_parts(
            self,
            self.model_dump,
            merge_exclude(exclude),
            float_decimals,
            exclude_none=False,
        )
        return b"".join(parts)


WireTrace = Trace[WireTaskData, State, WireAgentConfig]
"""Record loader for consumers without the run's packages (e.g. a trainer):
task fields survive in `task.data.model_extra`, and the agent config parses loose
(`WireAgentConfig` — no harness plugin resolution). A bare `Trace` is the
strict read: the harness narrows by id, so its package must be importable."""
