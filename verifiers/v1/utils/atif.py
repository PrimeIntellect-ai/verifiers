"""Export a Verifiers v1 ``Trace`` to ATIF v1.x (JSON) or ATIF v2.0 (NDJSON).

ATIF v1.x (``ATIF-v1.7`` / ``ATIF-v1.8``) is a single JSON object written to
``/logs/agent/trajectory.json`` by Harbor 0.24+ verifiers and RewardKit graders.
ATIF v2.0 (``ATIF-v2.0``) is a consolidated ``trajectories`` NDJSON document
(``/logs/agent/trajectory.atif.jsonl``) that represents every branch in
``Trace.nodes`` with exact Delta Mode lineage, interleaved content/actions,
per-step metrics, and a line-1 ``meta.manifest`` index.

Both exporters operate purely on ``verifiers.v1`` data structures so core
verifiers needs no ``harbor`` or ``atif`` dependency.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

from verifiers.v1 import graph
from verifiers.v1.trace import ModelCall, Trace
from verifiers.v1.types import (
    AssistantMessage,
    ImageUrlContentPart,
    Message,
    SystemMessage,
    TextContentPart,
    Tool,
    ToolCall,
    ToolMessage,
    Usage,
)

ATIF_V1_PATH = "/logs/agent/trajectory.json"
ATIF_V2_PATH = "/logs/agent/trajectory.atif.jsonl"

AtifV1SchemaVersion = Literal["ATIF-v1.7", "ATIF-v1.8"]
AtifVersion = Literal["v1", "v2"]

_DATA_URL_RE = re.compile(r"^data:([^;,]+)", re.ASCII)
_V1_IMAGE_MEDIA_TYPES = frozenset(
    {"image/jpeg", "image/png", "image/gif", "image/webp"}
)
_EXTENSION_NAMESPACE = "ai.primeintellect.verifiers"


def _utc_timestamp(epoch: float | None) -> str | None:
    if epoch is None or epoch <= 0:
        return None
    dt = datetime.fromtimestamp(epoch, tz=UTC)
    return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _function_name(call: ToolCall) -> str:
    return f"{call.namespace}_{call.name}" if call.namespace else call.name


def _tool_name(tool: Tool) -> str:
    return f"{tool.namespace}_{tool.name}" if tool.namespace else tool.name


def _parse_arguments(raw: str) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        loaded = json.loads(raw)
        return loaded if isinstance(loaded, dict) else {"value": loaded}
    except (TypeError, ValueError):
        return {"raw": str(raw)}


def _image_media_type(url: str) -> str:
    match = _DATA_URL_RE.match(url)
    if match:
        media_type = match.group(1).strip().lower()
        if media_type == "image/jpg":
            return "image/jpeg"
        if media_type.startswith("image/"):
            return media_type
    lower = url.split("?", 1)[0].split("#", 1)[0].lower()
    if lower.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    if lower.endswith(".gif"):
        return "image/gif"
    if lower.endswith(".webp"):
        return "image/webp"
    return "image/png"


def _v1_message_content(content: Any) -> str | list[dict[str, Any]]:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)
    parts: list[dict[str, Any]] = []
    has_media = False
    for part in content:
        if isinstance(part, TextContentPart):
            parts.append({"type": "text", "text": part.text})
        elif isinstance(part, ImageUrlContentPart):
            media_type = _image_media_type(part.image_url.url)
            if media_type in _V1_IMAGE_MEDIA_TYPES:
                has_media = True
                parts.append(
                    {
                        "type": "image",
                        "source": {
                            "media_type": media_type,
                            "path": part.image_url.url,
                        },
                    }
                )
            else:
                parts.append({"type": "text", "text": "[image]"})
    if not has_media:
        return "\n".join(part["text"] for part in parts)
    return parts


def _v2_content_parts(content: Any) -> list[dict[str, Any]]:
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    if not isinstance(content, list):
        text = str(content)
        return [{"type": "text", "text": text}] if text else []
    parts: list[dict[str, Any]] = []
    for part in content:
        if isinstance(part, TextContentPart):
            if part.text:
                parts.append({"type": "text", "text": part.text})
        elif isinstance(part, ImageUrlContentPart):
            parts.append(
                {
                    "type": "image",
                    "source": {
                        "media_type": _image_media_type(part.image_url.url),
                        "uri": part.image_url.url,
                    },
                }
            )
    return parts


def _agent_identity(trace: Trace[Any, Any, Any]) -> tuple[str, str, str | None]:
    harness = trace.agent.config.harness
    name = (
        getattr(harness, "id", None) if harness is not None else None
    ) or "verifiers"
    version = trace.verifiers.version or "1"
    model = trace.agent.config.model
    if not model:
        model = next((call.model for call in trace.calls if call.model), None)
    return str(name), str(version), model


def _trajectory_status(trace: Trace[Any, Any, Any]) -> str:
    stop = trace.stop_condition
    if stop == "agent_completed":
        return "completed"
    if stop in ("max_turns",):
        return "max_steps"
    if stop in (
        "max_input_tokens",
        "max_output_tokens",
        "max_total_tokens",
        "max_turn_tokens",
        "compaction_failed",
    ):
        return "context_limit"
    if stop is None and not trace.is_completed:
        return "running"
    if stop and "cancel" in stop:
        return "cancelled"
    return "failed"


def _step_stop_reason(
    call: ModelCall | None, *, is_last: bool, trace: Trace[Any, Any, Any]
) -> str | None:
    if call is not None:
        if call.finish_reason == "tool_calls":
            return "tools"
        if call.finish_reason == "length":
            return "max_tokens"
        if call.finish_reason == "stop":
            return "completed"
        if call.error is not None:
            return "errored"
    if is_last:
        stop = trace.stop_condition
        if stop == "agent_completed":
            return "completed"
        if stop and stop.endswith("_timeout"):
            return "timed_out"
        if stop in (
            "max_input_tokens",
            "max_output_tokens",
            "max_total_tokens",
            "max_turn_tokens",
            "compaction_failed",
        ):
            return "context_limit"
    return None


def _v1_tool_definitions(tools: list[Tool]) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    definitions: list[dict[str, Any]] = []
    for tool in tools:
        fn: dict[str, Any] = {
            "name": _tool_name(tool),
            "description": tool.description,
            "parameters": tool.parameters,
        }
        if tool.strict is not None:
            fn["strict"] = tool.strict
        definitions.append({"type": "function", "function": fn})
    return definitions


def _v2_tool_definitions(tools: list[Tool]) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    definitions: list[dict[str, Any]] = []
    for tool in tools:
        entry: dict[str, Any] = {"name": _tool_name(tool)}
        if tool.description:
            entry["description"] = tool.description
        if tool.parameters:
            entry["input_schema"] = tool.parameters
        definitions.append(entry)
    return definitions


def _v1_step_metrics(
    node_idx: int,
    trace: Trace[Any, Any, Any],
    call: ModelCall | None,
) -> dict[str, Any] | None:
    node = trace.nodes[node_idx]
    metrics: dict[str, Any] = {}
    usage = call.usage if call is not None else None
    if usage is not None:
        metrics["prompt_tokens"] = usage.input_tokens
        metrics["completion_tokens"] = usage.completion_tokens
        if usage.cached_input_tokens is not None:
            metrics["cached_tokens"] = usage.cached_input_tokens
        if usage.cost is not None:
            metrics["cost_usd"] = usage.cost
        if usage.reasoning_tokens is not None:
            metrics.setdefault("extra", {})["reasoning_tokens"] = usage.reasoning_tokens
    if node.sampled and len(node.token_ids):
        mask = node.mask
        completion_ids = node.token_ids[mask].tolist()
        if completion_ids:
            metrics["completion_token_ids"] = completion_ids
        if len(node.logprobs):
            metrics["logprobs"] = [float(x) for x in node.logprobs.tolist()]
    return metrics or None


def _v2_step_metrics(
    node_idx: int,
    trace: Trace[Any, Any, Any],
    call: ModelCall | None,
) -> dict[str, Any] | None:
    node = trace.nodes[node_idx]
    metrics: dict[str, Any] = {}
    usage = call.usage if call is not None else None
    if usage is not None:
        # ATIF v2.0 inclusive token accounting:
        # input_tokens >= cache_read_tokens + cache_write_tokens,
        # output_tokens >= reasoning_tokens.
        input_tokens = max(0, int(usage.input_tokens))
        output_tokens = max(0, int(usage.completion_tokens))
        metrics["input_tokens"] = input_tokens
        metrics["output_tokens"] = output_tokens
        if usage.cached_input_tokens is not None:
            cache_read = max(0, int(usage.cached_input_tokens))
            if cache_read <= input_tokens:
                metrics["cache_read_tokens"] = cache_read
        if usage.reasoning_tokens is not None:
            reasoning = max(0, int(usage.reasoning_tokens))
            if reasoning <= output_tokens:
                metrics["reasoning_tokens"] = reasoning
        if usage.cost is not None and usage.cost >= 0:
            metrics["cost_usd"] = float(usage.cost)
            metrics["cost_source"] = "reported"
    if call is not None:
        if call.time.duration > 0:
            metrics["duration_ms"] = round(call.time.duration * 1000.0, 3)
        if call.acp is not None:
            metrics["response_id"] = call.acp.request_id
    if node.sampled and len(node.token_ids):
        completion_ids = node.token_ids[node.mask].tolist()
        if completion_ids:
            metrics["completion_token_ids"] = completion_ids
        if len(node.logprobs):
            metrics["logprobs"] = [float(x) for x in node.logprobs.tolist()]
    return metrics or None


def _rollup_v2_final_metrics(
    steps: list[tuple[dict[str, Any], bool]],
    *,
    duration_ms: float | None = None,
    native_only: bool = False,
) -> dict[str, Any] | None:
    """Compute ATIF v2 ``FinalMetrics`` from serialized step dicts.

    When ``native_only`` is true (session rollups), steps with
    ``original_trajectory_id`` are excluded from both ``total_steps`` and
    token/cost/LLM-call totals so re-emitted shared steps are never
    double-counted. Trajectory rollups pass ``native_only=False`` so every
    serialized step in the trajectory is included.
    """
    included = [
        (step, is_llm_call)
        for step, is_llm_call in steps
        if not (native_only and step.get("original_trajectory_id") is not None)
    ]
    if not included:
        return None
    total_input = 0
    total_output = 0
    total_cache_read = 0
    total_reasoning = 0
    total_cost = 0.0
    has_input = False
    has_output = False
    has_cache_read = False
    has_reasoning = False
    cost_complete = True
    cost_count = 0
    llm_calls = 0

    for step, is_llm_call in included:
        metrics = step.get("metrics")
        if is_llm_call:
            llm_calls += 1
        if not isinstance(metrics, dict):
            if is_llm_call:
                cost_complete = False
            continue
        if "input_tokens" in metrics:
            total_input += int(metrics["input_tokens"])
            has_input = True
        if "output_tokens" in metrics:
            total_output += int(metrics["output_tokens"])
            has_output = True
        if "cache_read_tokens" in metrics:
            total_cache_read += int(metrics["cache_read_tokens"])
            has_cache_read = True
        if "reasoning_tokens" in metrics:
            total_reasoning += int(metrics["reasoning_tokens"])
            has_reasoning = True
        if "cost_usd" in metrics:
            total_cost += float(metrics["cost_usd"])
            cost_count += 1
        else:
            cost_complete = False

    final: dict[str, Any] = {"total_steps": len(included)}
    if llm_calls:
        final["total_llm_calls"] = llm_calls
    if has_input:
        final["total_input_tokens"] = total_input
    if has_output:
        final["total_output_tokens"] = total_output
    if has_cache_read and has_input and total_cache_read <= total_input:
        final["total_cache_read_tokens"] = total_cache_read
    if has_reasoning and has_output and total_reasoning <= total_output:
        final["total_reasoning_tokens"] = total_reasoning
    if cost_complete and cost_count > 0:
        final["total_cost_usd"] = round(total_cost, 10)
        final["cost_source"] = "reported"
    if duration_ms is not None and duration_ms >= 0:
        final["total_duration_ms"] = round(duration_ms, 3)
    return final


def _rollup_v1_final_metrics(
    trace: Trace[Any, Any, Any],
    *,
    total_steps: int,
    calls: list[ModelCall],
) -> dict[str, Any] | None:
    usage = Usage.aggregate(call.usage for call in calls if call.usage is not None)
    final: dict[str, Any] = {"total_steps": total_steps}
    if usage is not None:
        final["total_prompt_tokens"] = usage.input_tokens
        final["total_completion_tokens"] = usage.completion_tokens
        if usage.cached_input_tokens is not None:
            final["total_cached_tokens"] = usage.cached_input_tokens
        if usage.cost is not None:
            final["total_cost_usd"] = usage.cost
        if usage.reasoning_tokens is not None:
            final.setdefault("extra", {})["reasoning_tokens"] = usage.reasoning_tokens
    if trace.timing.agent.duration > 0:
        final.setdefault("extra", {})["total_duration_ms"] = round(
            trace.timing.agent.duration * 1000.0, 3
        )
    return final


@dataclass
class _FoldedStep:
    """Intermediate representation of one logical ATIF step backed by trace node(s)."""

    node_idx: int | None
    source: Literal["system", "user", "agent"]
    message: Message
    sampled: bool
    timestamp: float | None
    end_timestamp: float | None
    call: ModelCall | None
    tool_results: list[tuple[int, ToolMessage, float | None]] = field(
        default_factory=list
    )


def _message_source(message: Message) -> Literal["system", "user", "agent"]:
    if isinstance(message, SystemMessage):
        return "system"
    if isinstance(message, AssistantMessage):
        return "agent"
    return "user"


def _fold_node_sequence(
    trace: Trace[Any, Any, Any],
    node_ids: list[int],
    calls_by_node: dict[int, ModelCall],
) -> tuple[list[_FoldedStep], dict[int, int]]:
    """Fold a sequence of ``trace.nodes`` indexes into logical ATIF steps.

    ``ToolMessage`` nodes attach as observations/outputs onto the issuing
    ``agent`` step resolved along the tool node's physical parent chain
    (matching ATIF's colocated call + observation model without cross-attaching
    reused ``tool_call_id``s across sibling branches). Returns the folded steps
    and a ``node_idx -> 1-based step_id`` index.
    """
    steps: list[_FoldedStep] = []
    node_to_step: dict[int, int] = {}

    for node_idx in node_ids:
        node = trace.nodes[node_idx]
        msg = node.message
        if isinstance(msg, ToolMessage):
            target: _FoldedStep | None = None
            target_step_id = 0
            # Walk physical ancestors first so sibling branches that reuse the same
            # tool_call_id never steal each other's tool results.
            ancestor = node.parent
            while ancestor is not None:
                step_id = node_to_step.get(ancestor)
                if step_id is not None:
                    candidate = steps[step_id - 1]
                    if (
                        candidate.source == "agent"
                        and isinstance(candidate.message, AssistantMessage)
                        and candidate.message.tool_calls
                    ):
                        call_ids = {tc.id for tc in candidate.message.tool_calls}
                        if not msg.tool_call_id or msg.tool_call_id in call_ids:
                            target = candidate
                            target_step_id = step_id
                            break
                ancestor = trace.nodes[ancestor].parent
            if target is not None:
                target.tool_results.append((node_idx, msg, node.timestamp))
                if node.timestamp and (
                    target.end_timestamp is None
                    or node.timestamp > target.end_timestamp
                ):
                    target.end_timestamp = node.timestamp
                node_to_step[node_idx] = target_step_id
            else:
                # Orphan tool message (e.g. truncated prefix before tool call):
                # keep as a system observation step rather than dropping evidence.
                steps.append(
                    _FoldedStep(
                        node_idx=node_idx,
                        source="system",
                        message=msg,
                        sampled=False,
                        timestamp=node.timestamp,
                        end_timestamp=node.timestamp,
                        call=None,
                    )
                )
                node_to_step[node_idx] = len(steps)
            continue

        call = calls_by_node.get(node_idx)
        start_ts = (
            call.time.start
            if call is not None and call.time.start > 0
            else node.timestamp
        )
        end_ts = call.time.end if call is not None and call.time.end > 0 else start_ts
        if end_ts and start_ts and end_ts < start_ts:
            end_ts = start_ts
        # New prompt nodes are stamped at turn commit (~call.time.end), which is
        # later than call.time.start; cap immediately preceding non-agent steps
        # along this node's physical parent chain so the inference span stays
        # intact without touching steps from earlier branches in flat v1 exports.
        if call is not None and call.time.start > 0:
            ancestor = node.parent
            while ancestor is not None:
                prev_step_id = node_to_step.get(ancestor)
                if prev_step_id is not None:
                    prev = steps[prev_step_id - 1]
                    if prev.source == "agent":
                        break
                    if prev.timestamp and prev.timestamp > call.time.start:
                        prev.timestamp = call.time.start
                    if prev.end_timestamp and prev.end_timestamp > call.time.start:
                        prev.end_timestamp = call.time.start
                ancestor = trace.nodes[ancestor].parent
        steps.append(
            _FoldedStep(
                node_idx=node_idx,
                source=_message_source(msg),
                message=msg,
                sampled=node.sampled,
                timestamp=start_ts,
                end_timestamp=end_ts,
                call=call,
            )
        )
        node_to_step[node_idx] = len(steps)

    return steps, node_to_step


def _linear_v1_node_ids(trace: Trace[Any, Any, Any]) -> list[int]:
    """Select the ordered node sequence for a flat ATIF v1.x export.

    For a single-branch trace this is the root-to-leaf path. For a multi-branch
    trace (dynamic toolbelt updates, ReSum compaction, retries), walking every
    branch in creation order while emitting each physical node at most once keeps
    pre-compaction tool calls in the evidence without duplicating shared prefixes.
    """
    leaf_ids = graph.leaves(trace)
    if not leaf_ids:
        return []
    if len(leaf_ids) == 1:
        return graph.path_node_ids(trace, leaf_ids[0])

    # Put the branch containing the final committed node last so the final reply
    # lands at the end of `steps` (matching `final_answer()` in Harbor verifiers).
    final_node = len(trace.nodes) - 1
    ordered_leaves = sorted(
        leaf_ids,
        key=lambda leaf: (leaf == final_node, leaf),
    )
    seen: set[int] = set()
    ordered: list[int] = []
    for leaf in ordered_leaves:
        for node_idx in graph.path_node_ids(trace, leaf):
            if node_idx not in seen:
                seen.add(node_idx)
                ordered.append(node_idx)
    return ordered


def _append_root_reply_step(
    steps: list[_FoldedStep],
    trace: Trace[Any, Any, Any],
) -> None:
    """Append ``trace.root_reply`` when ACP/subagent flows deliver it outside the last node."""
    if trace.stop_condition != "agent_completed":
        return
    answer = trace.last_reply
    if not answer:
        return
    if steps and steps[-1].source == "agent":
        last_msg = steps[-1].message
        if (
            isinstance(last_msg, AssistantMessage)
            and (last_msg.content or "").strip() == answer
        ):
            return
    ts = trace.timing.agent.end or (steps[-1].end_timestamp if steps else None)
    steps.append(
        _FoldedStep(
            node_idx=None,
            source="agent",
            message=AssistantMessage(content=answer),
            sampled=False,
            timestamp=ts,
            end_timestamp=ts,
            call=None,
        )
    )


def _ensure_valid_v2_timestamps(steps: list[dict[str, Any]]) -> None:
    """Ensure every ATIF v2.0 step satisfies ``start_time <= end_time`` without shifting
    recorded model-call ``start_time`` values forward."""
    for step in steps:
        start = step.get("start_time")
        end = step.get("end_time")
        if start is not None and end is not None and end < start:
            step["end_time"] = start


def _build_v1_step(
    step_id: int,
    folded: _FoldedStep,
    trace: Trace[Any, Any, Any],
    *,
    default_model: str | None,
) -> dict[str, Any]:
    step: dict[str, Any] = {
        "step_id": step_id,
        "source": folded.source,
    }
    ts = _utc_timestamp(folded.timestamp)
    if ts is not None:
        step["timestamp"] = ts

    msg = folded.message
    if isinstance(msg, ToolMessage):
        step["message"] = ""
        step["observation"] = {
            "results": [
                {
                    "source_call_id": None,
                    "content": _v1_message_content(msg.content),
                }
            ]
        }
        return step

    step["message"] = _v1_message_content(msg.content)

    if folded.source != "agent":
        return step

    model_name = (
        folded.call.model
        if folded.call is not None and folded.call.model
        else default_model
    )
    if model_name:
        step["model_name"] = model_name

    if isinstance(msg, AssistantMessage):
        if msg.reasoning_content:
            step["reasoning_content"] = msg.reasoning_content

        seen_call_ids: set[str] = set()
        call_id_map: dict[str, str] = {}
        if msg.tool_calls:
            tool_calls: list[dict[str, Any]] = []
            for idx, call in enumerate(msg.tool_calls, 1):
                raw_id = call.id or f"step-{step_id}-call-{idx}"
                unique_id = raw_id
                suffix = 2
                while unique_id in seen_call_ids:
                    unique_id = f"{raw_id}-{suffix}"
                    suffix += 1
                seen_call_ids.add(unique_id)
                call_id_map.setdefault(call.id, unique_id)
                tool_calls.append(
                    {
                        "tool_call_id": unique_id,
                        "function_name": _function_name(call),
                        "arguments": _parse_arguments(call.arguments),
                    }
                )
            step["tool_calls"] = tool_calls

        if folded.tool_results:
            results: list[dict[str, Any]] = []
            for _, tool_msg, _ in folded.tool_results:
                mapped_id = call_id_map.get(tool_msg.tool_call_id)
                results.append(
                    {
                        "source_call_id": mapped_id
                        if mapped_id in seen_call_ids
                        else None,
                        "content": _v1_message_content(tool_msg.content),
                    }
                )
            step["observation"] = {"results": results}

    if folded.node_idx is not None:
        metrics = _v1_step_metrics(folded.node_idx, trace, folded.call)
        if metrics is not None:
            step["metrics"] = metrics
        if folded.sampled:
            step["llm_call_count"] = 1
    else:
        step["llm_call_count"] = 0

    return step


def trace_to_atif_v1(
    trace: Trace[Any, Any, Any],
    *,
    schema_version: AtifV1SchemaVersion = "ATIF-v1.8",
) -> dict[str, Any]:
    """Convert ``trace`` to an ATIF v1.x (``ATIF-v1.7`` / ``ATIF-v1.8``) dict.

    Produces a single-document ATIF v1 trajectory matching Harbor's
    ``Trajectory`` model and RewardKit / APEX-Agents Pro verifier readers.
    Raises ``ValueError`` when ``trace`` has no recorded nodes and no reply.
    """
    calls_by_node = {call.node: call for call in trace.calls if call.node is not None}
    node_ids = _linear_v1_node_ids(trace)
    folded, _ = _fold_node_sequence(trace, node_ids, calls_by_node)
    _append_root_reply_step(folded, trace)
    if not folded:
        raise ValueError("Cannot export ATIF trajectory from a trace with no steps")

    agent_name, agent_version, model_name = _agent_identity(trace)
    steps = [
        _build_v1_step(step_id, item, trace, default_model=model_name)
        for step_id, item in enumerate(folded, 1)
    ]

    agent: dict[str, Any] = {
        "name": agent_name,
        "version": agent_version,
    }
    if model_name:
        agent["model_name"] = model_name
    tool_defs = _v1_tool_definitions(trace.tools)
    if tool_defs:
        agent["tool_definitions"] = tool_defs

    included_calls = [
        calls_by_node[node_idx] for node_idx in node_ids if node_idx in calls_by_node
    ]
    final_metrics = _rollup_v1_final_metrics(
        trace,
        total_steps=len(steps),
        calls=included_calls,
    )

    extra: dict[str, Any] = {
        "status": _trajectory_status(trace),
        "time_elapsed": trace.timing.agent.duration,
        "verifiers_trace_id": trace.id,
        "verifiers_attempt": trace.attempt,
        "num_branches": trace.num_branches,
    }
    if trace.stop_condition is not None:
        extra["stop_condition"] = trace.stop_condition

    doc: dict[str, Any] = {
        "schema_version": schema_version,
        "session_id": trace.id,
        "trajectory_id": trace.id,
        "agent": agent,
        "steps": steps,
        "extra": extra,
    }
    if final_metrics is not None:
        doc["final_metrics"] = final_metrics
    return doc


def _infer_branch_reason(
    trace: Trace[Any, Any, Any],
    branch_nodes: list[int],
    shared_len: int,
) -> str:
    """Infer an ATIF v2.0 ``parent_reason`` from Verifiers semantic edges."""
    for node_idx in branch_nodes[shared_len:]:
        for link in trace.nodes[node_idx].semantic_parents:
            if link.type in ("subagent_call", "subagent_return"):
                return "subagent"
            if link.type in ("compaction", "compaction_attempt"):
                return "compaction"
            if link.type == "continuation":
                return "continuation"
    if shared_len > 0:
        first_new = trace.nodes[branch_nodes[shared_len]].message
        if isinstance(first_new, AssistantMessage):
            return "retry"
        return "fork"
    return "continuation"


def _build_v2_step(
    step_id: int,
    folded: _FoldedStep,
    trace: Trace[Any, Any, Any],
    *,
    default_model: str | None,
    is_last: bool,
    seen_action_ids: set[str],
) -> dict[str, Any]:
    step: dict[str, Any] = {
        "step_id": step_id,
        "source": folded.source,
    }
    start_ts = _utc_timestamp(folded.timestamp)
    end_ts = _utc_timestamp(folded.end_timestamp or folded.timestamp)
    if start_ts is not None:
        step["start_time"] = start_ts
    if end_ts is not None:
        step["end_time"] = end_ts

    msg = folded.message
    content: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []

    if isinstance(msg, ToolMessage):
        obs_id = f"step-{step_id}-obs-1"
        while obs_id in seen_action_ids:
            obs_id = f"{obs_id}-dup"
        seen_action_ids.add(obs_id)
        output_parts = _v2_content_parts(msg.content)
        action: dict[str, Any] = {
            "action_id": obs_id,
            "type": "internal",
            "name": msg.name or "observation",
        }
        if output_parts:
            action["output"] = output_parts
        if end_ts is not None:
            action["end_time"] = end_ts
        actions.append(action)
        content.append({"type": "action", "action_id": obs_id})
    elif isinstance(msg, AssistantMessage):
        if msg.reasoning_content:
            content.append(
                {
                    "type": "reasoning",
                    "reasoning": {"text": msg.reasoning_content},
                }
            )
        content.extend(_v2_content_parts(msg.content))

        model_name = (
            folded.call.model
            if folded.call is not None and folded.call.model
            else default_model
        )
        if model_name:
            model_meta: dict[str, Any] = {"name": model_name}
            sampling = (
                folded.call.sampling
                if folded.call is not None and folded.call.sampling is not None
                else trace.agent.config.sampling
            )
            if sampling is not None and getattr(sampling, "reasoning_effort", None):
                model_meta["reasoning_effort"] = str(sampling.reasoning_effort)
            step["model"] = model_meta

        # Group tool results by tool_call_id so each Action carries its output.
        results_by_call_id: dict[str, list[tuple[int, ToolMessage, float | None]]] = {}
        unmatched_results: list[tuple[int, ToolMessage, float | None]] = []
        declared_raw_ids = {tc.id for tc in msg.tool_calls or []}
        for item in folded.tool_results:
            _, tool_msg, _ = item
            if tool_msg.tool_call_id and tool_msg.tool_call_id in declared_raw_ids:
                results_by_call_id.setdefault(tool_msg.tool_call_id, []).append(item)
            else:
                unmatched_results.append(item)

        if msg.tool_calls:
            for idx, call in enumerate(msg.tool_calls, 1):
                raw_id = call.id or f"step-{step_id}-call-{idx}"
                action_id = raw_id
                if action_id in seen_action_ids:
                    action_id = f"{step_id}:{raw_id}"
                suffix = 2
                while action_id in seen_action_ids:
                    action_id = f"{step_id}:{raw_id}:{suffix}"
                    suffix += 1
                seen_action_ids.add(action_id)

                action = {
                    "action_id": action_id,
                    "type": "tool",
                    "name": _function_name(call),
                    "arguments": _parse_arguments(call.arguments),
                }
                matched = results_by_call_id.get(call.id, [])
                if matched:
                    out_parts: list[dict[str, Any]] = []
                    latest_end: float | None = None
                    for _, tool_msg, tool_ts in matched:
                        out_parts.extend(_v2_content_parts(tool_msg.content))
                        if tool_ts and (latest_end is None or tool_ts > latest_end):
                            latest_end = tool_ts
                    if out_parts:
                        action["output"] = out_parts
                    act_end = _utc_timestamp(latest_end)
                    if act_end is not None:
                        action["end_time"] = act_end
                actions.append(action)
                content.append({"type": "action", "action_id": action_id})

        for idx, (_, tool_msg, tool_ts) in enumerate(unmatched_results, 1):
            obs_id = f"step-{step_id}-obs-{idx}"
            while obs_id in seen_action_ids:
                obs_id = f"{obs_id}-dup"
            seen_action_ids.add(obs_id)
            action = {
                "action_id": obs_id,
                "type": "internal",
                "name": tool_msg.name or "observation",
            }
            out_parts = _v2_content_parts(tool_msg.content)
            if out_parts:
                action["output"] = out_parts
            act_end = _utc_timestamp(tool_ts)
            if act_end is not None:
                action["end_time"] = act_end
            actions.append(action)
            content.append({"type": "action", "action_id": obs_id})

        stop_reason = _step_stop_reason(folded.call, is_last=is_last, trace=trace)
        if stop_reason is not None:
            step["stop_reason"] = stop_reason

        if folded.node_idx is not None:
            metrics = _v2_step_metrics(folded.node_idx, trace, folded.call)
            if metrics is not None:
                step["metrics"] = metrics
    else:
        content.extend(_v2_content_parts(msg.content))

    if content:
        step["content"] = content
    if actions:
        step["actions"] = actions
    if folded.node_idx is not None:
        node = trace.nodes[folded.node_idx]
        if node.semantic_parents:
            step["extensions"] = {
                _EXTENSION_NAMESPACE: {
                    "node_id": folded.node_idx,
                    "semantic_parents": [
                        {"node": link.node, "type": link.type}
                        for link in node.semantic_parents
                    ],
                }
            }
    return step


@dataclass
class _EmittedBranch:
    """Metadata retained for each emitted ATIF v2.0 trajectory to resolve child lineage."""

    tid: str
    path: list[int]
    folded_steps: list[_FoldedStep]
    node_to_step: dict[int, int]
    step_action_ids: dict[int, set[str]]
    max_step: int


def _step_matches_parent(child: _FoldedStep, parent: _FoldedStep) -> bool:
    """True when child and parent folded steps carry the exact same node and tool results."""
    return child.node_idx == parent.node_idx and [
        res_node for res_node, _, _ in child.tool_results
    ] == [res_node for res_node, _, _ in parent.tool_results]


def _order_v2_branch_paths(trace: Trace[Any, Any, Any]) -> list[tuple[list[int], bool]]:
    """Order graph leaves for ATIF v2.0 emission, returning ``(path, is_final)``.

    Groups branches by their root node index ascending so earlier roots (such as
    a pre-compaction context or parent agent) are emitted before later roots
    whose ``semantic_parents`` link back into them. Within a root group, the
    branch containing the latest committed node is emitted first as the trunk so
    displaced sibling forks/retries become Delta Mode children of that trunk.
    """
    leaf_ids = graph.leaves(trace)
    if not leaf_ids:
        return [([], True)]

    final_node = len(trace.nodes) - 1
    groups: dict[int, list[tuple[int, list[int]]]] = {}
    for leaf in leaf_ids:
        path = graph.path_node_ids(trace, leaf)
        groups.setdefault(path[0], []).append((leaf, path))

    ordered: list[tuple[list[int], bool]] = []
    for root in sorted(groups):
        entries = groups[root]
        trunk_leaf = max(
            (leaf for leaf, _ in entries),
            key=lambda leaf: (leaf == final_node, leaf),
        )
        entries.sort(key=lambda item: (item[0] != trunk_leaf, item[0]))
        for leaf, path in entries:
            ordered.append((path, leaf == final_node))
    return ordered


def trace_to_atif_v2(trace: Trace[Any, Any, Any]) -> list[dict[str, Any]]:
    """Convert ``trace`` to ATIF v2.0 consolidated ``trajectories`` NDJSON records.

    Emits a line-1 ``meta`` record (with ``manifest``), a ``session`` record, and
    one ``trajectory`` + contiguous ``step`` sequence per graph leaf in
    ``trace.nodes``.

    Multi-branch ``vf.Trace`` graphs map naturally onto ATIF v2.0 lineage:
    - Branches sharing a physical node prefix with an earlier branch use Delta
      Mode (``parent_trajectory_id``, ``parent_step_id``, ``parent_steps_excluded: true``,
      ``first_step_id``) so shared prefix steps are never duplicated.
    - Disjoint roots (e.g. post-compaction continuation or subagents) link via
      ``semantic_parents`` when present or inherit the root trajectory as parent.

    Raises ``ValueError`` when ``trace`` has no recorded nodes and no reply.
    """
    calls_by_node = {call.node: call for call in trace.calls if call.node is not None}
    ordered_branches = _order_v2_branch_paths(trace)

    if ordered_branches == [([], True)]:
        probe: list[_FoldedStep] = []
        _append_root_reply_step(probe, trace)
        if not probe:
            raise ValueError("Cannot export ATIF v2.0 from a trace with no steps")

    agent_name, agent_version, model_name = _agent_identity(trace)
    base_agent: dict[str, Any] = {
        "name": agent_name,
        "version": agent_version,
    }
    if model_name:
        base_agent["model"] = {"name": model_name}
    if trace.task.data.system_prompt:
        base_agent["system_instructions"] = trace.task.data.system_prompt
    tool_defs = _v2_tool_definitions(trace.tools)
    if tool_defs:
        base_agent["tools"] = tool_defs

    environments: list[dict[str, Any]] = []
    runtime_info = trace.agent.runtime
    if runtime_info is not None:
        env_def: dict[str, Any] = {"os": "linux"}
        workdir = getattr(runtime_info, "workdir", None)
        if workdir:
            env_def["cwd"] = str(workdir)
        image = getattr(runtime_info, "image", None)
        runtime_type = getattr(runtime_info, "type", None)
        sandbox: dict[str, Any] = {}
        if runtime_type:
            sandbox["type"] = str(runtime_type)
        if image:
            sandbox["image"] = str(image)
        if sandbox:
            env_def["sandbox"] = sandbox
        environments.append(env_def)

    session_id = trace.id
    traj_entries: list[
        tuple[
            str, dict[str, Any], list[dict[str, Any]], list[tuple[dict[str, Any], bool]]
        ]
    ] = []
    # Track emitted branches to resolve physical prefix parents, action_ids, and semantic parents.
    emitted_branches: list[_EmittedBranch] = []
    node_owner: dict[int, tuple[str, int]] = {}
    ancestors_by_tid: dict[str, list[str]] = {}
    children_by_tid: dict[str, list[str]] = {}
    has_root_tools = any(
        bool(trace.nodes[path[0]].tools) for path, _ in ordered_branches if path
    )
    accepted_compaction_attempts = {
        link.node
        for node in trace.nodes
        for link in node.semantic_parents
        if link.type == "compaction"
    }

    for branch_idx, (path, is_final) in enumerate(ordered_branches):
        is_root = branch_idx == 0
        folded_steps, node_to_step = _fold_node_sequence(trace, path, calls_by_node)
        if is_final:
            _append_root_reply_step(folded_steps, trace)

        parent_tid: str | None = None
        parent_reason: str | None = None
        parent_step_id: int | None = None
        parent_steps_excluded: bool | None = None
        delta_prefix_steps = 0
        copied_prefix_steps = 0
        shared_node_set: set[int] = set()
        inherited_action_ids: set[str] = set()
        branch_step_action_ids: dict[int, set[str]] = {}

        if not is_root:
            # Find the emitted trajectory sharing the longest physical node prefix.
            best_shared = 0
            best_parent: _EmittedBranch | None = None
            for candidate in emitted_branches:
                shared = 0
                for a, b in zip(path, candidate.path):
                    if a != b:
                        break
                    shared += 1
                if shared > best_shared:
                    best_shared = shared
                    best_parent = candidate

            parent_reason = _infer_branch_reason(trace, path, best_shared)

            if best_parent is not None and best_shared > 0:
                shared_node_set = set(path[:best_shared])
                # Only omit leading steps that are finalized identically on parent
                # and child (same node AND same attached tool results).
                unmodified_prefix = 0
                for step_pos, (child_step, parent_step) in enumerate(
                    zip(folded_steps, best_parent.folded_steps), 1
                ):
                    if child_step.node_idx not in shared_node_set:
                        break
                    if not _step_matches_parent(child_step, parent_step):
                        break
                    unmodified_prefix = step_pos

                parent_tid = best_parent.tid
                # Track the fork step (last shared node on the parent, including
                # a shared assistant step whose tool results diverged) separately
                # from the unchanged prefix omitted in Delta Mode.
                fork_step = best_parent.node_to_step.get(path[best_shared - 1])
                if fork_step is not None and 0 < fork_step <= best_parent.max_step:
                    parent_step_id = fork_step
                elif (
                    unmodified_prefix > 0 and unmodified_prefix <= best_parent.max_step
                ):
                    parent_step_id = unmodified_prefix
                if unmodified_prefix > 0 and unmodified_prefix <= best_parent.max_step:
                    if unmodified_prefix < len(folded_steps):
                        parent_steps_excluded = True
                        delta_prefix_steps = unmodified_prefix
                        # Seed seen_action_ids with every inherited prefix step's
                        # action_ids so hydrated Delta trajectories never collide.
                        for pref_step in range(1, delta_prefix_steps + 1):
                            pref_ids = best_parent.step_action_ids.get(pref_step, set())
                            branch_step_action_ids[pref_step] = set(pref_ids)
                            inherited_action_ids.update(pref_ids)
                    else:
                        copied_prefix_steps = unmodified_prefix
            else:
                # Disjoint root (e.g. compaction continuation or subagent): check semantic parents.
                for node_idx in path:
                    for link in trace.nodes[node_idx].semantic_parents:
                        if link.node in node_owner:
                            parent_tid, parent_step_id = node_owner[link.node]
                            break
                    if parent_tid is not None:
                        break
                if parent_tid is None and emitted_branches:
                    parent_tid = emitted_branches[0].tid

        tid = (
            trace.id
            if is_root
            else f"{trace.id}#{parent_reason or 'branch'}-{branch_idx}"
        )

        # Build step dicts (in delta mode, omit unchanged prefix steps 1..delta_prefix_steps).
        seen_action_ids: set[str] = set(inherited_action_ids)
        serialized_steps: list[dict[str, Any]] = []
        rollup_inputs: list[tuple[dict[str, Any], bool]] = []
        for step_id, folded_step in enumerate(folded_steps, 1):
            if step_id <= delta_prefix_steps:
                continue
            before_ids = set(seen_action_ids)
            step_dict = _build_v2_step(
                step_id,
                folded_step,
                trace,
                default_model=model_name,
                is_last=(step_id == len(folded_steps)),
                seen_action_ids=seen_action_ids,
            )
            branch_step_action_ids[step_id] = seen_action_ids - before_ids
            # Mark steps whose primary node belongs to a physical ancestor already
            # emitted on parent (copied full prefix, or a shared assistant step
            # re-emitted because a suffix tool result diverged) so session rollups
            # never double-count that inference's tokens or cost.
            is_reemitted_shared = (
                parent_tid is not None
                and folded_step.node_idx is not None
                and folded_step.node_idx in shared_node_set
            )
            if (
                copied_prefix_steps > 0
                and parent_tid is not None
                and step_id <= copied_prefix_steps
            ) or is_reemitted_shared:
                step_dict["original_trajectory_id"] = parent_tid
                step_dict["original_trajectory_reason"] = parent_reason or "fork"
            is_llm_call = (
                folded_step.source == "agent"
                and folded_step.node_idx is not None
                and (folded_step.sampled or folded_step.call is not None)
            )
            serialized_steps.append(step_dict)
            rollup_inputs.append((step_dict, is_llm_call))

        _ensure_valid_v2_timestamps(serialized_steps)

        if parent_tid is not None:
            ancestors = [*ancestors_by_tid.get(parent_tid, []), parent_tid]
            children_by_tid.setdefault(parent_tid, []).append(tid)
        else:
            ancestors = []
        ancestors_by_tid[tid] = ancestors

        traj_agent = dict(base_agent)
        if path and has_root_tools:
            branch_tools = _v2_tool_definitions(trace.nodes[path[0]].tools)
            if branch_tools:
                traj_agent["tools"] = branch_tools
            else:
                traj_agent.pop("tools", None)

        start_times = [s["start_time"] for s in serialized_steps if "start_time" in s]
        end_times = [s["end_time"] for s in serialized_steps if "end_time" in s]
        traj_start = (
            min(start_times)
            if start_times
            else _utc_timestamp(trace.timing.agent.start)
        )
        traj_end = (
            max(end_times) if end_times else _utc_timestamp(trace.timing.agent.end)
        )
        if traj_start and traj_end and traj_end < traj_start:
            traj_end = traj_start

        traj_duration_ms: float | None = None
        if is_root and len(ordered_branches) == 1 and trace.timing.agent.duration > 0:
            traj_duration_ms = trace.timing.agent.duration * 1000.0
        elif traj_start and traj_end:
            dt_start = datetime.fromisoformat(traj_start)
            dt_end = datetime.fromisoformat(traj_end)
            traj_duration_ms = max(0.0, (dt_end - dt_start).total_seconds() * 1000.0)

        if is_final:
            status = _trajectory_status(trace)
        elif (
            path
            and any(
                link.type == "compaction_attempt"
                for link in trace.nodes[path[-1]].semantic_parents
            )
            and path[-1] not in accepted_compaction_attempts
        ):
            status = "cancelled"
        else:
            status = "completed"

        traj_body: dict[str, Any] = {
            "ancestor_trajectory_ids": ancestors,
            "trajectory_depth": len(ancestors),
            "status": status,
            "agent": traj_agent,
            "step_count": len(serialized_steps),
        }
        if parent_tid is not None:
            traj_body["parent_trajectory_id"] = parent_tid
        if parent_reason is not None:
            traj_body["parent_reason"] = parent_reason
        if parent_step_id is not None:
            traj_body["parent_step_id"] = parent_step_id
        if parent_steps_excluded:
            traj_body["parent_steps_excluded"] = True
        if serialized_steps:
            traj_body["first_step_id"] = serialized_steps[0]["step_id"]
        if traj_start is not None:
            traj_body["start_time"] = traj_start
        if traj_end is not None:
            traj_body["end_time"] = traj_end
        if environments:
            traj_body["environments"] = environments
        final_metrics = _rollup_v2_final_metrics(
            rollup_inputs, duration_ms=traj_duration_ms
        )
        if final_metrics is not None:
            traj_body["final_metrics"] = final_metrics
        if is_root:
            verifiers_ext: dict[str, Any] = {
                "trace_id": trace.id,
                "attempt": trace.attempt,
            }
            if trace.stop_condition is not None:
                verifiers_ext["stop_condition"] = trace.stop_condition
            if trace.task.data.name:
                traj_body["title"] = trace.task.data.name
            traj_body["extensions"] = {_EXTENSION_NAMESPACE: verifiers_ext}

        traj_entries.append((tid, traj_body, serialized_steps, rollup_inputs))
        max_step = (
            serialized_steps[-1]["step_id"] if serialized_steps else delta_prefix_steps
        )
        emitted_branches.append(
            _EmittedBranch(
                tid=tid,
                path=path,
                folded_steps=folded_steps,
                node_to_step=node_to_step,
                step_action_ids=branch_step_action_ids,
                max_step=max_step,
            )
        )
        for node_idx, step_num in node_to_step.items():
            node_owner.setdefault(node_idx, (tid, step_num))

    # Populate child_trajectory_ids now that every branch has been linked.
    for tid, traj_body, _, _ in traj_entries:
        children = children_by_tid.get(tid)
        if children:
            traj_body["child_trajectory_ids"] = children

    # Build session rollup across all native steps in the trace.
    all_rollup_inputs = [
        item for _, _, _, branch_inputs in traj_entries for item in branch_inputs
    ]
    session_starts = [
        t["start_time"] for _, t, _, _ in traj_entries if "start_time" in t
    ]
    session_ends = [t["end_time"] for _, t, _, _ in traj_entries if "end_time" in t]
    session_start = (
        min(session_starts)
        if session_starts
        else _utc_timestamp(trace.timing.agent.start)
    )
    session_end = (
        max(session_ends) if session_ends else _utc_timestamp(trace.timing.agent.end)
    )
    if session_start and session_end and session_end < session_start:
        session_end = session_start

    session_duration_ms: float | None = None
    if trace.timing.agent.duration > 0:
        session_duration_ms = trace.timing.agent.duration * 1000.0
    elif session_start and session_end:
        dt_start = datetime.fromisoformat(session_start)
        dt_end = datetime.fromisoformat(session_end)
        session_duration_ms = max(0.0, (dt_end - dt_start).total_seconds() * 1000.0)

    session_body: dict[str, Any] = {}
    if trace.task.data.name:
        session_body["title"] = trace.task.data.name
    if session_start is not None:
        session_body["start_time"] = session_start
    if session_end is not None:
        session_body["end_time"] = session_end
    session_metrics = _rollup_v2_final_metrics(
        all_rollup_inputs, duration_ms=session_duration_ms, native_only=True
    )
    if session_metrics is not None:
        session_body["final_metrics"] = session_metrics

    session_record: dict[str, Any] = {
        "type": "session",
        "session_id": session_id,
        "session": session_body,
    }

    # Build lightweight manifest preview (omitting large catalogs like tools / system_instructions).
    manifest_trajectories: list[dict[str, Any]] = []
    for tid, traj_body, _, _ in traj_entries:
        preview_agent: dict[str, Any] = {"name": traj_body["agent"]["name"]}
        if "model" in traj_body["agent"]:
            preview_agent["model"] = {"name": traj_body["agent"]["model"]["name"]}
        preview: dict[str, Any] = {"agent": preview_agent}
        for key in (
            "parent_trajectory_id",
            "parent_reason",
            "parent_step_id",
            "parent_steps_excluded",
            "title",
            "status",
            "step_count",
            "first_step_id",
            "start_time",
            "end_time",
            "final_metrics",
        ):
            if key in traj_body:
                preview[key] = traj_body[key]
        manifest_trajectories.append(
            {
                "type": "trajectory",
                "session_id": session_id,
                "trajectory_id": tid,
                "trajectory": preview,
            }
        )

    meta_record: dict[str, Any] = {
        "type": "meta",
        "meta": {
            "schema_version": "ATIF-v2.0",
            "document_type": "trajectories",
            "create_time": _utc_timestamp(datetime.now(UTC).timestamp()),
            "manifest": {
                "sessions": [session_record],
                "trajectories": manifest_trajectories,
            },
        },
    }

    records: list[dict[str, Any]] = [meta_record, session_record]
    for tid, traj_body, steps, _ in traj_entries:
        records.append(
            {
                "type": "trajectory",
                "session_id": session_id,
                "trajectory_id": tid,
                "trajectory": traj_body,
            }
        )
        for step in steps:
            records.append(
                {
                    "type": "step",
                    "session_id": session_id,
                    "trajectory_id": tid,
                    "step": step,
                }
            )
    return records


def encode_atif(
    trace: Trace[Any, Any, Any],
    *,
    version: AtifVersion = "v1",
    v1_schema_version: AtifV1SchemaVersion = "ATIF-v1.8",
) -> bytes:
    """Serialize ``trace`` as UTF-8 ATIF v1.x JSON or ATIF v2.0 NDJSON bytes."""
    if version == "v1":
        doc = trace_to_atif_v1(trace, schema_version=v1_schema_version)
        return json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode()
    if version == "v2":
        records = trace_to_atif_v2(trace)
        lines = [
            json.dumps(record, ensure_ascii=False, separators=(",", ":"))
            for record in records
        ]
        return ("\n".join(lines) + "\n").encode()
    raise ValueError(f"Unsupported ATIF version: {version!r}")
