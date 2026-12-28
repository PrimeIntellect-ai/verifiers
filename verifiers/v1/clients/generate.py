"""One turn against vLLM's /inference/v1/generate, the endpoint `TrainClient` samples from.

messages → Renderer.render() → token IDs → POST /inference/v1/generate
→ completion tokens → Renderer.parse_response() → structured message
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import math
from collections.abc import Mapping
from itertools import islice, pairwise
from typing import Any, cast
from weakref import WeakKeyDictionary

import httpx
import numpy as np
from openai import APIConnectionError, APIStatusError, AsyncOpenAI
from renderers.base import (
    MediaPlaceholder,
    Message,
    RenderedTokens,
    Renderer,
    ToolCallParseStatus,
    ToolSpec,
    is_multimodal,
)

from verifiers.v1.utils.logging import get_logger

logger = get_logger(__name__)

ROUTED_EXPERTS_DATA_PREFIX = b'"routed_experts":{"data":"'
# vLLM uses this value both when sampled-token evidence is missing and as a
# lower-bound clamp, so receiving it cannot prove the real logprob was returned.
VLLM_LOGPROB_SENTINEL = -9999.0


class OverlongPromptError(Exception):
    """The rendered prompt exceeds the engine's context window.

    Raised by :func:`generate` when the rendered token sequence is strictly
    longer than the resolved cap — either an explicit ``max_prompt_len`` the
    caller passed in, or the engine's ``max_model_len`` discovered via
    ``GET /v1/models``. Caught client-side before the engine ever sees the
    request, so callers route the failure to a deterministic policy (skip /
    truncate / count) instead of round-tripping through an engine 4xx.
    """

    def __init__(self, *, prompt_len: int, max_prompt_len: int) -> None:
        self.prompt_len = prompt_len
        self.max_prompt_len = max_prompt_len
        super().__init__(
            f"Prompt length ({prompt_len}) exceeds maximum context length ({max_prompt_len})."
        )


class MalformedGenerateResponseError(ValueError):
    """The generate endpoint returned unusable sampled-token evidence."""


# Per-process cache of resolved engine context-length caps, keyed by
# ``(base_url, model)``. ``None`` is the "we asked the engine and it didn't
# tell us" sentinel — distinct from "key missing" (haven't asked yet).
_max_prompt_len_cache: dict[tuple[str, str], int | None] = {}
# Lookups that are still running. Concurrent callers share one, also when it
# fails. A task only works in one event loop, so each loop has its own.
_max_prompt_len_lookups: WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[tuple[str, str], asyncio.Task[int | None]]
] = WeakKeyDictionary()


async def _resolve_max_prompt_len(client: AsyncOpenAI, model: str) -> int | None:
    """Discover ``max_model_len`` from the engine via ``GET /v1/models``.

    OpenAI-API-compatible engines expose model metadata at this endpoint;
    vLLM extends its ``ModelCard`` with a ``max_model_len`` field. Engines
    that don't (SGLang as of this writing, third-party gateways, etc.) get
    a cached ``None`` and the pre-flight overflow check silently disables —
    callers fall back to whatever reactive handling they have for engine
    4xx.

    Any exception during lookup is treated as "unknown cap". It is cached, so
    we don't retry on every call, unless the failure is temporary (timeout,
    connection error, 408, 409, 429 or 5xx): then the next call asks again.
    """
    key = (str(getattr(client, "base_url", "")), model)
    if key in _max_prompt_len_cache:
        return _max_prompt_len_cache[key]
    loop = asyncio.get_running_loop()
    lookups = _max_prompt_len_lookups.setdefault(loop, {})
    lookup = lookups.get(key)
    if lookup is None:
        lookup = lookups[key] = loop.create_task(_look_up_max_prompt_len(client, key))
        lookup.add_done_callback(lambda _: lookups.pop(key))
    # A caller that is cancelled must not cancel the lookup for the others.
    return await asyncio.shield(lookup)


async def _look_up_max_prompt_len(
    client: AsyncOpenAI, key: tuple[str, str]
) -> int | None:
    value: int | None = None
    try:
        payload = await client.get("/models", cast_to=cast(Any, dict[str, Any]))
        for card in payload.get("data") or []:
            if isinstance(card, Mapping) and card.get("id") == key[1]:
                raw = card.get("max_model_len")
                if isinstance(raw, int) and raw > 0:
                    value = raw
                break
    except Exception as exc:  # noqa: BLE001
        logger.debug("max_prompt_len lookup failed: %s", exc)
        if _is_temporary(exc):
            return None
    _max_prompt_len_cache[key] = value
    return value


def _is_temporary(exc: Exception) -> bool:
    """Whether the OpenAI client itself would retry after this error."""
    if isinstance(exc, APIStatusError):
        return exc.status_code in (408, 409, 429) or exc.status_code >= 500
    return isinstance(exc, APIConnectionError)


def _strip_base64_fields(raw: bytes, prefix: bytes) -> tuple[bytes, list[memoryview]]:
    """Splice a large base64 string field out of raw JSON bytes.

    Avoids json-decoding megabytes of base64; the returned memoryview
    references ``raw`` and is re-inserted into the parsed payload.
    """
    chunks = []
    fields = []
    cursor = 0
    while (start := raw.find(prefix, cursor)) >= 0:
        start += len(prefix)
        end = raw.index(b'"', start)
        chunks.append(raw[cursor:start])
        fields.append(memoryview(raw)[start:end])
        cursor = end
    if not fields:
        return raw, fields
    chunks.append(raw[cursor:])
    return b"".join(chunks), fields


def parse_generate_response(raw: bytes) -> dict[str, Any]:
    stripped, routed_data = _strip_base64_fields(raw, ROUTED_EXPERTS_DATA_PREFIX)
    stripped, compact_data = _strip_base64_fields(
        stripped, b'"compact_logprobs":{"data":"'
    )
    payload: dict[str, Any] = json.loads(stripped)
    for field, buffers in (
        ("routed_experts", routed_data),
        ("compact_logprobs", compact_data),
    ):
        if buffers:
            pending = iter(buffers)
            for choice in payload["choices"]:
                if (
                    isinstance(choice.get(field), dict)
                    and choice[field].get("data") == ""
                ):
                    data = next(pending)
                    # routed_experts is passed through to the `Response`, which is
                    # deep-copied before the response interceptors and stops; a
                    # memoryview cannot be deep-copied, so hand over bytes.
                    # compact_logprobs is decoded into arrays here and keeps the view.
                    if field == "routed_experts":
                        data = bytes(data)
                    choice[field]["data"] = data
    return payload


def _parse_packed_completion_logprobs(
    packed: Mapping[str, Any], completion_ids: list[int]
) -> np.ndarray:
    """prime-rl's packed form: base64 float32 ``{data, shape, dtype}``, one per token."""
    values = np.frombuffer(base64.b64decode(packed["data"]), dtype=packed["dtype"])
    valid = np.isfinite(values) & (values > VLLM_LOGPROB_SENTINEL)
    if len(values) != len(completion_ids) or not valid.all():
        raise MalformedGenerateResponseError(
            f"Engine response choice.completion_logprobs: {len(values)} values for "
            f"{len(completion_ids)} completion tokens, or a non-finite or missing (-9999) logprob."
        )
    return values.astype(np.float32, copy=False)


def _decode_compact_logprobs(
    choice: Mapping[str, Any], completion_ids: list[int]
) -> tuple[np.ndarray, np.ndarray, list[int], int]:
    """Flat ids and logprobs of every compact row, the row offsets and the head size."""
    packed: Mapping[str, Any] | None = choice.get("compact_logprobs")
    if not isinstance(packed, Mapping) or packed.get("format") != "u32-f32-le-v1":
        raise MalformedGenerateResponseError("Unsupported compact logprob format")
    offsets: list[int] | None = packed.get("offsets")
    if (
        not isinstance(offsets, list)
        or len(offsets) != len(completion_ids) + 1
        or any(type(x) is not int or x < 0 for x in offsets)
        or offsets[0] != 0
        or any(end <= start for start, end in pairwise(offsets))
    ):
        raise MalformedGenerateResponseError("Invalid compact logprob offsets")
    num_top = packed.get("num_top_logprobs")
    if type(num_top) is not int or num_top < -1:
        raise MalformedGenerateResponseError("Invalid compact logprob candidate count")
    try:
        raw = base64.b64decode(packed["data"], validate=True)
    except (KeyError, TypeError, ValueError, binascii.Error) as exc:
        raise MalformedGenerateResponseError("Invalid compact logprob base64") from exc
    count = offsets[-1]
    if len(raw) != count * 8:
        raise MalformedGenerateResponseError("Invalid compact logprob buffer length")
    ids = np.frombuffer(raw, dtype="<u4", count=count)
    values = np.frombuffer(raw, dtype="<f4", count=count, offset=count * 4)
    if not np.isfinite(values).all() or (values > 1e-6).any():
        raise MalformedGenerateResponseError("Invalid compact logprob values")
    return ids, values, offsets, num_top


def _sampler_support(
    ids: np.ndarray, counts: np.ndarray, logprobs: np.ndarray | None, replayed: bool
) -> dict[str, Any]:
    """The sampler's per-token support in CSR form: completion token ``i`` owns ``counts[i]`` entries of
    the flat ``ids`` (and ``logprobs``, the sampler's logprob of each id). ``replayed`` rows are the exact
    set the token was sampled from; other rows are a head of the sampler's distribution."""
    return {
        "ids": ids.astype(np.int32, copy=False),
        "counts": counts.astype(np.int32, copy=False),
        "logprobs": None
        if logprobs is None
        else logprobs.astype(np.float32, copy=False),
        "replayed": replayed,
    }


def _pack_sampler_rows(
    ids: list[list[int]], logprobs: list[list[float]], replayed: bool
) -> dict[str, Any]:
    return _sampler_support(
        np.fromiter((i for row in ids for i in row), dtype=np.int32),
        np.fromiter((len(row) for row in ids), dtype=np.int32, count=len(ids)),
        np.fromiter((p for row in logprobs for p in row), dtype=np.float32),
        replayed,
    )


def _sampled_entries(
    ids: np.ndarray, counts: np.ndarray, completion_ids: list[int]
) -> np.ndarray:
    """Which entry of each replayed row is the sampled token. Every row must be non-empty, hold distinct
    ids and contain its sampled token."""
    if (
        len(counts) != len(completion_ids)
        or int(counts.sum()) != len(ids)
        or (counts <= 0).any()
    ):
        raise MalformedGenerateResponseError("Sampling mask token count mismatch")
    ids = ids.astype(np.int64)
    rows = np.repeat(np.arange(len(counts)), counts)
    order = np.lexsort((ids, rows))
    sorted_ids, sorted_rows = ids[order], rows[order]
    repeated = (sorted_ids[1:] == sorted_ids[:-1]) & (
        sorted_rows[1:] == sorted_rows[:-1]
    )
    sampled = ids == np.asarray(completion_ids, dtype=np.int64)[rows]
    if repeated.any() or np.count_nonzero(sampled) != len(counts):
        raise MalformedGenerateResponseError("Invalid recorded sampling support")
    return sampled


def _parse_replayed_support(
    choice: Mapping[str, Any], completion_ids: list[int]
) -> tuple[np.ndarray, dict[str, Any]]:
    """A replayed request's sampled logprobs and support: the recorded sampling mask with the sampler's
    logprob of every kept id, which must normalize over it."""
    ids, values, offsets, _ = _decode_compact_logprobs(choice, completion_ids)
    mask = choice.get("sampling_mask")
    if not isinstance(mask, Mapping):
        raise MalformedGenerateResponseError("Invalid packed sampling mask")
    mask_ids, counts = _decode_packed_sampling_mask(mask)
    if not np.array_equal(counts, np.diff(offsets)) or not np.array_equal(
        mask_ids, ids
    ):
        raise MalformedGenerateResponseError(
            "Sampler logprobs must cover exactly the recorded sampling support"
        )
    if (values == VLLM_LOGPROB_SENTINEL).any():
        raise MalformedGenerateResponseError("Missing sampling-support probabilities")
    sampled = _sampled_entries(mask_ids, counts, completion_ids)
    if len(counts):
        mass = np.add.reduceat(np.exp(values.astype(np.float64)), offsets[:-1])
        if not np.allclose(mass, 1.0, rtol=0, atol=1e-4):
            raise MalformedGenerateResponseError(
                "Sampler probabilities must normalize over the recorded support"
            )
    return values[sampled], _sampler_support(mask_ids, counts, values, replayed=True)


def _parse_mask_support(
    choice: Mapping[str, Any], completion_ids: list[int]
) -> dict[str, Any]:
    """The recorded sampling mask of a request that returned no sampler logprobs for it."""
    mask = choice.get("sampling_mask")
    if isinstance(mask, Mapping):
        ids, counts = _decode_packed_sampling_mask(mask)
        _sampled_entries(ids, counts, completion_ids)
        return _sampler_support(ids, counts, None, replayed=True)
    rows = _parse_sampling_mask(choice, completion_ids)
    assert rows is not None
    return _sampler_support(
        np.fromiter((i for row in rows for i in row), dtype=np.int32),
        np.fromiter((len(row) for row in rows), dtype=np.int32, count=len(rows)),
        None,
        replayed=True,
    )


def _parse_compact_logprobs(
    choice: Mapping[str, Any], completion_ids: list[int], k: int | None
) -> tuple[np.ndarray, list[list[int]] | None, list[list[float]] | None]:
    ids, values, offsets, num_top = _decode_compact_logprobs(choice, completion_ids)
    sampled = []
    top_ids: list[list[int]] = []
    top_logprobs: list[list[float]] = []
    for token_id, start, end in zip(completion_ids, offsets, offsets[1:]):
        # FlatLogprobs can repeat the sampled ID. Match vLLM's dict order/value semantics.
        items = list(zip(ids[start:end].tolist(), values[start:end].tolist()))
        row = dict(items)
        if any(row[i] != p for i, p in items):
            raise MalformedGenerateResponseError("Repeated compact logprobs disagree")
        if token_id not in row or row[token_id] == VLLM_LOGPROB_SENTINEL:
            raise MalformedGenerateResponseError(
                "Missing compact sampled-token evidence"
            )
        sampled.append(row[token_id])
        if k is not None:
            head = dict(islice(row.items(), max(num_top, 1)))
            selected_ids, selected_logprobs = _select_sampler_head(
                head, token_id, row[token_id], k
            )
            top_ids.append(selected_ids)
            top_logprobs.append(selected_logprobs)
    return (
        np.asarray(sampled, dtype=np.float32),
        top_ids if k is not None else None,
        top_logprobs if k is not None else None,
    )


def _logprob_token_id(entry: Mapping[str, Any]) -> int | None:
    if "token_id" in entry:
        token_id = entry["token_id"]
        return token_id if type(token_id) is int and token_id >= 0 else None
    token = entry.get("token")
    if isinstance(token, str) and token.startswith("token_id:") and token[9:].isdigit():
        return int(token[9:])
    return None


def _parse_completion_logprobs(
    choice: Mapping[str, Any], completion_ids: list[int]
) -> np.ndarray:
    packed = choice.get("completion_logprobs")
    if packed is not None:
        return _parse_packed_completion_logprobs(packed, completion_ids)
    raw_logprobs: Mapping[str, Any] | None = choice.get("logprobs")
    if not isinstance(raw_logprobs, Mapping):
        raise MalformedGenerateResponseError(
            "Engine response choice.logprobs must be an object."
        )

    content: list[Mapping[str, Any]] | None = raw_logprobs.get("content")
    if not isinstance(content, list):
        raise MalformedGenerateResponseError(
            "Engine response choice.logprobs.content must be a list."
        )
    if len(content) != len(completion_ids):
        raise MalformedGenerateResponseError(
            "Engine response completion token count "
            f"({len(completion_ids)}) does not match logprob count ({len(content)})."
        )

    completion_logprobs: list[float] = []
    for index, entry in enumerate(content):
        if not isinstance(entry, Mapping):
            raise MalformedGenerateResponseError(
                f"Engine response choice.logprobs.content[{index}] must be an object."
            )
        expected_token = f"token_id:{completion_ids[index]}"
        if _logprob_token_id(entry) != completion_ids[index]:
            raise MalformedGenerateResponseError(
                f"Engine response choice.logprobs.content[{index}].token must be {expected_token!r}."
            )
        raw_logprob = entry.get("logprob")
        if isinstance(raw_logprob, bool) or not isinstance(raw_logprob, (int, float)):
            raise MalformedGenerateResponseError(
                f"Engine response choice.logprobs.content[{index}].logprob must be a number."
            )
        try:
            logprob = float(raw_logprob)
        except OverflowError as exc:
            raise MalformedGenerateResponseError(
                f"Engine response choice.logprobs.content[{index}].logprob must be finite."
            ) from exc
        if not math.isfinite(logprob):
            raise MalformedGenerateResponseError(
                f"Engine response choice.logprobs.content[{index}].logprob must be finite."
            )
        if logprob == VLLM_LOGPROB_SENTINEL:
            raise MalformedGenerateResponseError(
                f"Engine response choice.logprobs.content[{index}].logprob does not contain sampling evidence."
            )
        completion_logprobs.append(logprob)
    return np.asarray(completion_logprobs, dtype=np.float32)


def _decode_packed_sampling_mask(
    mask: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    arrays = {}
    for name in ("ids", "counts"):
        packed = mask.get(name)
        if not isinstance(packed, Mapping) or packed.get("dtype") != "int32":
            raise MalformedGenerateResponseError("Invalid packed sampling mask")
        try:
            values = np.frombuffer(
                base64.b64decode(packed["data"], validate=True), dtype=np.int32
            )
        except (KeyError, TypeError, ValueError, binascii.Error) as exc:
            raise MalformedGenerateResponseError(
                "Invalid packed sampling mask"
            ) from exc
        if packed.get("shape") != [len(values)] or (values < 0).any():
            raise MalformedGenerateResponseError("Invalid packed sampling mask")
        arrays[name] = values
    return arrays["ids"], arrays["counts"]


def _parse_sampling_mask(
    choice: Mapping[str, Any], completion_ids: list[int]
) -> list[list[int]] | None:
    mask = choice.get("sampling_mask")
    if mask is None:
        return None
    if isinstance(mask, Mapping):
        ids, counts = _decode_packed_sampling_mask(mask)
        if len(counts) != len(completion_ids) or int(counts.sum()) != len(ids):
            raise MalformedGenerateResponseError("Sampling mask token count mismatch")
        mask = [row.tolist() for row in np.split(ids, np.cumsum(counts)[:-1])]
        if not len(counts):
            mask = []
    if not isinstance(mask, list) or len(mask) != len(completion_ids):
        raise MalformedGenerateResponseError("Sampling mask token count mismatch")
    for sampled, support in zip(completion_ids, mask, strict=True):
        if (
            not isinstance(support, list)
            or not support
            or any(type(i) is not int or i < 0 for i in support)
            or len(set(support)) != len(support)
            or sampled not in support
        ):
            raise MalformedGenerateResponseError("Invalid recorded sampling support")
    return mask


def _select_sampler_head(
    head: dict[int, float],
    sampled_id: int,
    sampled_logprob: float,
    k: int,
    support: list[int] | None = None,
) -> tuple[list[int], list[float]]:
    """Keep an action-independent head, or the complete recorded replay support."""
    if sampled_id in head and not math.isclose(
        head[sampled_id], sampled_logprob, rel_tol=1e-6, abs_tol=1e-5
    ):
        raise MalformedGenerateResponseError(
            "Sampler head and sampled-token logprob disagree"
        )
    # vLLM serializes filtered-out (-inf) candidates as -9999.
    ranked = sorted(
        ((i, p) for i, p in head.items() if p != VLLM_LOGPROB_SENTINEL),
        key=lambda x: (-x[1], x[0]),
    )
    if support is not None:
        support_set = set(support)
        if not support_set.issubset(i for i, _ in ranked):
            raise MalformedGenerateResponseError(
                "Missing sampling-support probabilities"
            )
        ranked = [(i, p) for i, p in ranked if i in support_set]
        if not math.isclose(
            math.fsum(math.exp(p) for _, p in ranked), 1.0, rel_tol=0, abs_tol=1e-4
        ):
            raise MalformedGenerateResponseError(
                "Sampler probabilities must normalize over the recorded support"
            )
    elif len(ranked) > k and ranked[k - 1][1] == ranked[k][1]:
        boundary = ranked[k][1]
        ranked = [(i, p) for i, p in ranked if p > boundary]
    else:
        ranked = ranked[:k]
    if not ranked or math.fsum(math.exp(p) for _, p in ranked) > 1.0001:
        raise MalformedGenerateResponseError("Invalid sampler head probability mass")
    if support is None and len(head) < k + 2:
        raise MalformedGenerateResponseError(
            "Engine returned fewer top logprobs than requested"
        )
    return [i for i, _ in ranked], [p for _, p in ranked]


def _parse_completion_top_logprobs(
    choice: Mapping[str, Any], completion_ids: list[int], k: int
) -> tuple[list[list[int]], list[list[float]]]:
    """Select an action-independent head from k+2 candidates."""
    logprobs: Mapping[str, Any] | None = choice.get("logprobs")
    content: list[Mapping[str, Any]] | None = (
        logprobs.get("content") if isinstance(logprobs, Mapping) else None
    )
    if not isinstance(content, list) or len(content) != len(completion_ids):
        raise MalformedGenerateResponseError("Missing requested top logprobs")
    top_ids: list[list[int]] = []
    top_logprobs: list[list[float]] = []
    supports = _parse_sampling_mask(choice, completion_ids)
    for index, (sampled_id, entry) in enumerate(
        zip(completion_ids, content, strict=True)
    ):
        candidates = entry.get("top_logprobs")
        if not isinstance(candidates, list) or not candidates:
            raise MalformedGenerateResponseError("Missing requested top logprobs")
        head: dict[int, float] = {}
        for candidate in candidates:
            if not isinstance(candidate, Mapping):
                raise MalformedGenerateResponseError("Top logprob must be an object")
            token_id = _logprob_token_id(candidate)
            if token_id is None:
                raise MalformedGenerateResponseError(
                    "Top logprob must identify a nonnegative token id"
                )
            logprob = candidate.get("logprob")
            if (
                isinstance(logprob, bool)
                or not isinstance(logprob, (int, float))
                or not math.isfinite(logprob)
            ):
                raise MalformedGenerateResponseError("Top logprob must be finite")
            if logprob > 1e-6:
                raise MalformedGenerateResponseError("Top logprob cannot be positive")
            if token_id in head:
                raise MalformedGenerateResponseError("Duplicate top logprob token id")
            head[token_id] = float(logprob)
        selected_ids, selected_logprobs = _select_sampler_head(
            head,
            sampled_id,
            entry["logprob"],
            k,
            supports[index] if supports is not None else None,
        )
        top_ids.append(selected_ids)
        top_logprobs.append(selected_logprobs)
    return top_ids, top_logprobs


async def generate(
    *,
    client: AsyncOpenAI,
    renderer: Renderer,
    messages: list[Message],
    model: str,
    prompt_ids: list[int] | None = None,
    prompt_attribution: RenderedTokens | None = None,
    media: list[MediaPlaceholder] | None = None,
    tools: list[ToolSpec] | None = None,
    sampling_params: dict[str, Any] | None = None,
    cache_salt: str | None = None,
    priority: int | None = None,
    extra_headers: dict[str, str] | None = None,
    max_prompt_len: int | None = None,
) -> dict[str, Any]:
    """Tokenize messages, call vLLM /inference/v1/generate, parse the response.

    ``sampling_params`` is forwarded to vLLM, with ``stop_token_ids`` taken
    from the renderer and ``logprobs`` set to at least one for sampled-token
    evidence. A positive integer requests a top-k head; we ask the engine
    for two extra candidates to select that head independently of the sampled
    action, excluding ties at its boundary.
    Head requests opt into compact numeric HTTP logprobs; set
    ``extra_args.prl_compact_logprobs=False`` to use native JSON. Servers without
    the extension can still return native JSON. Sampled-only requests keep the
    native path by default.

    Pass ``prompt_ids`` to skip rendering and use a prebuilt token sequence.
    Pair it with ``prompt_attribution`` (a :class:`RenderedTokens` whose
    ``token_ids`` match the passed-in ``prompt_ids``) to carry the renderer's
    per-token attribution (``is_content`` / ``sampled_mask`` /
    ``message_indices`` / ``message_roles``) into the result without
    re-rendering. Pass ``media`` too: the images, audio and videos of the
    whole prompt, in its order. Without it, messages with a list as content
    are rendered here to find them.

    vLLM processes images, audio and videos. The request has them as
    ``content_parts``, in the order of their tokens in the prompt. vLLM returns
    the prompt with as many tokens for each as the model needs, and where
    those are.

    ``max_prompt_len`` controls the pre-flight overflow check. When the
    rendered prompt is strictly longer than the cap, the request is never
    sent and ``OverlongPromptError`` is raised. If ``max_prompt_len`` is
    ``None`` (the default), the cap is auto-discovered once per
    ``(base_url, model)`` via ``GET /v1/models`` (vLLM's
    ``ModelCard.max_model_len`` extension); engines that don't expose it
    cache a ``None`` cap and the pre-flight silently disables. Engine 4xx
    that still slip through propagate raw — converting them into a domain
    error is the calling client's job (its error shape is engine-specific).
    Only vLLM knows the length of a prompt with images. The pre-flight counts
    one token for each, so such a prompt can pass and still be too long.

    Returns a dict with: request_id, prompt_ids, renderer_prompt_ids,
    mm_placeholders, completion_ids, completion_logprobs, content,
    reasoning_content, tool_calls, finish_reason, routed_experts,
    sampler_support, weight_versions, prompt_attribution.
    ``completion_logprobs`` is a float32 numpy array, one value per completion
    token: vLLM samples in float32, so the packed form decodes without a copy
    and the JSON forms narrow losslessly.
    ``renderer_prompt_ids`` is the prompt as rendered if it has images, audio
    or videos, and ``None`` otherwise. ``weight_versions``
    is vLLM's (>= 0.32) list of ``{version, start, end}`` spans over
    completion-token indexes, or ``None`` when the engine labels none.

    ``sampler_support`` is the sampler's per-token support in CSR form, or ``None`` when
    the engine returned none: ``counts[i]`` entries of the flat int32 ``ids`` (and float32
    ``logprobs``, or ``None``) per completion token. With ``replayed`` the rows are the
    recorded sampling masks of truncated sampling, with logprobs normalized over each
    mask when the engine returned them. Otherwise, when ``sampling_params["logprobs"]``
    is a positive int, the rows are that many top candidates of the sampler's
    distribution, independent of the sampled token and full-vocabulary normalized.

    ``prompt_attribution`` is the renderer's :class:`RenderedTokens` for
    the prompt — either the one this call computed via
    ``renderer.render(...)`` or the one the caller threaded in alongside
    ``prompt_ids``. Carries ``token_ids``, ``message_indices``,
    ``sampled_mask``, ``is_content`` and ``message_roles``, so downstream
    consumers (``TrainClient`` → prime-rl) can build loss masks
    (``content_mask_for_roles({"tool"})`` for SFT-on-tool-body,
    ``sampled_mask`` for RL trainable spans) without a second render
    pass. ``None`` when the caller passed pre-built ``prompt_ids``
    without attribution.
    """
    if not is_multimodal(renderer) and _has_media(messages):
        raise NotImplementedError(
            f"{type(renderer).__name__} does not support images, audio or videos"
        )

    # Only a render knows the order of the media. Some templates sort tool results.
    if prompt_ids is None:
        prompt_attribution = renderer.render(
            messages, tools=tools, add_generation_prompt=True
        )
        prompt_ids = prompt_attribution.token_ids
        media = prompt_attribution.media
    elif (
        media is None
        and is_multimodal(renderer)
        and any(isinstance(message.get("content"), list) for message in messages)
    ):
        # ``prompt_attribution`` lists only the new media if it is from a bridge.
        media = renderer.render(messages, tools=tools).media
    content_parts = [_content_part(placeholder) for placeholder in media or ()]
    prompt_ids = list(prompt_ids)

    if max_prompt_len is None:
        max_prompt_len = await _resolve_max_prompt_len(client, model)
    if max_prompt_len is not None and len(prompt_ids) > max_prompt_len:
        raise OverlongPromptError(
            prompt_len=len(prompt_ids), max_prompt_len=max_prompt_len
        )

    sp: dict[str, Any] = dict(sampling_params or {})
    sp["stop_token_ids"] = renderer.get_stop_token_ids()
    requested_logprobs = sp.get("logprobs")
    head_size = (
        requested_logprobs
        if type(requested_logprobs) is int and requested_logprobs > 0
        else None
    )
    sp["logprobs"] = head_size + 2 if head_size is not None else 1
    if head_size is not None:
        sp["extra_args"] = {
            "prl_compact_logprobs": True,
            **(sp.get("extra_args") or {}),
        }
    sp.setdefault("skip_special_tokens", False)

    body: dict[str, Any] = {
        "model": model,
        "token_ids": prompt_ids,
        "sampling_params": sp,
    }
    if content_parts:
        body["content_parts"] = content_parts
        body["return_token_ids"] = True
    if cache_salt is not None:
        body["cache_salt"] = cache_salt
    if priority is not None:
        body["priority"] = priority

    # /inference/v1/generate is mounted at the server root, not under /v1
    # like the OpenAI-compatible endpoints. Build an absolute URL so the
    # AsyncOpenAI client doesn't prepend its automatic /v1.
    base = str(client.base_url).rstrip("/").removesuffix("/v1")
    endpoint = f"{base}/inference/v1/generate"
    logger.debug(
        "POST %s prompt_len=%d max_tokens=%s",
        endpoint,
        len(prompt_ids),
        sp.get("max_tokens"),
    )
    post_kwargs: dict[str, Any] = {
        "cast_to": httpx.Response,
        "body": body,
    }
    if extra_headers:
        post_kwargs["options"] = cast(Any, {"headers": extra_headers})
    raw_response = await client.post(endpoint, **post_kwargs)
    data = parse_generate_response(raw_response.content)

    choice = (data.get("choices") or [{}])[0]
    completion_ids = choice.get("token_ids") or []
    effective_prompt_ids = data.get("prompt_token_ids")
    if content_parts and not isinstance(effective_prompt_ids, list):
        raise MalformedGenerateResponseError(
            "Engine response must include prompt_token_ids for a prompt with media."
        )
    mm_placeholders = data.get("mm_placeholders")
    if content_parts and not isinstance(mm_placeholders, dict):
        raise MalformedGenerateResponseError(
            "Engine response must include mm_placeholders for a prompt with media."
        )

    sampler_support = None
    replayed = choice.get("sampling_mask") is not None
    if choice.get("compact_logprobs") is not None and replayed:
        completion_logprobs, sampler_support = _parse_replayed_support(
            choice, completion_ids
        )
    elif choice.get("compact_logprobs") is not None:
        completion_logprobs, top_ids, top_logprobs = _parse_compact_logprobs(
            choice, completion_ids, head_size
        )
        if top_ids is not None and top_logprobs is not None:
            sampler_support = _pack_sampler_rows(top_ids, top_logprobs, replayed=False)
    else:
        completion_logprobs = _parse_completion_logprobs(choice, completion_ids)
        if head_size is not None:
            sampler_support = _pack_sampler_rows(
                *_parse_completion_top_logprobs(choice, completion_ids, head_size),
                replayed=replayed,
            )
        elif replayed:
            sampler_support = _parse_mask_support(choice, completion_ids)

    parsed = renderer.parse_response(
        completion_ids,
        prompt_ids=list(effective_prompt_ids or prompt_ids),
        tools=tools,
    )

    routed_experts = choice.get("routed_experts")

    # /inference/v1/generate returns finish_reason in {"stop","length",...} —
    # never "tool_calls" (a chat-completions concept). Promote stop→tool_calls
    # when we extracted at least one well-formed tool call client-side, so
    # OpenAI-compatible agent loops continue past the tool turn instead of
    # treating the response as final. Malformed attempts (INVALID_JSON,
    # UNCLOSED_BLOCK, ...) don't qualify — those still surface on
    # ``parsed.tool_calls`` so the caller can inspect them, but they don't
    # trigger the tool-loop continuation.
    finish_reason = choice.get("finish_reason")
    ok_tool_calls = [
        tc for tc in parsed.tool_calls if tc.status == ToolCallParseStatus.OK
    ]
    if ok_tool_calls and finish_reason == "stop":
        finish_reason = "tool_calls"

    engine_prompt_ids = list(effective_prompt_ids or prompt_ids)
    return {
        "request_id": data.get("request_id") or "",
        # Engines without usage reporting (Dynamo's /inference/v1/generate) get
        # exact counts from the token ids; they report no cache or reasoning details.
        "usage": data.get("usage") or _token_usage(engine_prompt_ids, completion_ids),
        "prompt_ids": engine_prompt_ids,
        "renderer_prompt_ids": list(prompt_ids) if content_parts else None,
        "mm_placeholders": mm_placeholders,
        "completion_ids": list(completion_ids),
        "completion_logprobs": completion_logprobs,
        "sampler_support": sampler_support,
        "content": parsed.content,
        "reasoning_content": parsed.reasoning_content,
        "tool_calls": parsed.tool_calls,
        "finish_reason": finish_reason,
        "reasoning_complete": parsed.reasoning_complete,
        "routed_experts": routed_experts,
        "weight_versions": choice.get("weight_versions"),
        # The renderer's per-token attribution for the prompt — either
        # the RenderedTokens computed here via renderer.render(...) or
        # the one threaded in by the caller alongside prompt_ids (the
        # bridge path). Lets downstream consumers (``TrainClient`` →
        # prime-rl) build SFT-on-tool-body and other selective loss
        # masks without a second render pass. ``None`` when the caller
        # passed prompt_ids without attribution.
        "prompt_attribution": prompt_attribution,
    }


_MEDIA_TYPES = {
    *("image", "image_url", "input_image"),
    *("audio", "audio_url", "input_audio"),
    *("video", "video_url"),
}


def _token_usage(prompt_ids: list[int], completion_ids: list[int]) -> dict[str, int]:
    return {
        "prompt_tokens": len(prompt_ids),
        "completion_tokens": len(completion_ids),
        "total_tokens": len(prompt_ids) + len(completion_ids),
    }


def _media_url(source: Any) -> Any:
    if not isinstance(source, Mapping):
        return source
    if isinstance(source.get("data"), str):  # OpenAI's ``input_audio``
        return f"data:audio/{source.get('format', 'wav')};base64,{source['data']}"
    return source.get("url")


def _has_media(messages: list[Message]) -> bool:
    return any(
        part.get("type") in _MEDIA_TYPES
        or (part.get("type") is None and any(part.get(key) for key in _MEDIA_TYPES))
        for message in messages
        if isinstance(content := message.get("content"), list)
        for part in content
        if isinstance(part, Mapping)
    )


def _content_part(media: MediaPlaceholder) -> dict[str, Any]:
    """The part for vLLM's token generate endpoint."""
    url_type = f"{media.kind}_url"
    keys = (media.part.get("type"), url_type, media.kind, "url")
    source = next((value for key in keys if (value := media.part.get(key))), None)
    url = _media_url(source)
    if not isinstance(url, str) or not url:
        raise ValueError(f"The {media.kind} of a message needs a URL")
    return {"type": url_type, "url": url}
