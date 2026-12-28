import asyncio
import base64
import copy
import itertools
import json
import math

import httpx
import numpy as np
import pytest
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)
from renderers.base import (
    MediaPlaceholder,
    ParsedResponse,
    ParsedToolCall,
    RenderedTokens,
    ToolCallParseStatus,
)

from verifiers.v1.clients.generate import (
    MalformedGenerateResponseError,
    OverlongPromptError,
    _content_part,
    _has_media,
    _max_prompt_len_cache,
    _parse_compact_logprobs,
    _parse_completion_top_logprobs,
    _parse_replayed_support,
    _resolve_max_prompt_len,
    generate,
    parse_generate_response,
)


def _compact_choice(choice):
    entries = choice["logprobs"]["content"]
    ids, values, offsets = [], [], [0]
    for entry in entries:
        # Flat vLLM storage retains the sampled token even when it repeats in top-k.
        for candidate in [entry, *entry.get("top_logprobs", [])]:
            ids.append(
                candidate["token_id"]
                if "token_id" in candidate
                else int(candidate["token"].removeprefix("token_id:"))
            )
            values.append(candidate["logprob"])
        offsets.append(len(ids))
    raw = (
        np.asarray(ids, dtype="<u4").tobytes()
        + np.asarray(values, dtype="<f4").tobytes()
    )
    return {
        **choice,
        "logprobs": None,
        "compact_logprobs": {
            "data": base64.b64encode(raw).decode("ascii"),
            "format": "u32-f32-le-v1",
            "offsets": offsets,
            "num_top_logprobs": max(
                (len(e.get("top_logprobs", [])) for e in entries), default=0
            ),
        },
    }


def _parse_test_head(choice, sampled, k, compact):
    if compact:
        _, ids, logprobs = _parse_compact_logprobs(_compact_choice(choice), sampled, k)
        return ids, logprobs
    return _parse_completion_top_logprobs(choice, sampled, k)


def _replayed_choice(rows, sampled):
    """A paired replay response: each row's kept ids and their sampler probabilities."""
    ids = np.asarray([i for row in rows for i, _ in row], dtype=np.int32)
    counts = np.asarray([len(row) for row in rows], dtype=np.int32)
    values = np.log(np.asarray([p for row in rows for _, p in row], dtype=np.float32))
    return {
        "token_ids": sampled,
        "compact_logprobs": {
            "data": base64.b64encode(
                ids.astype("<u4").tobytes() + values.astype("<f4").tobytes()
            ).decode("ascii"),
            "format": "u32-f32-le-v1",
            "offsets": [0, *np.cumsum(counts).tolist()],
            "num_top_logprobs": int(counts.max(initial=0)),
        },
        "sampling_mask": {
            name: {
                "data": base64.b64encode(array.tobytes()).decode(),
                "shape": [len(array)],
                "dtype": "int32",
            }
            for name, array in (("ids", ids), ("counts", counts))
        },
    }


@pytest.mark.parametrize(
    "error", [None, "mass", "unsampled", "duplicate", "mask", "empty"]
)
def test_replayed_support_keeps_the_recorded_mask_with_its_probabilities(error):
    rows = [[(3, 0.2), (1, 0.6), (2, 0.2)], [(9, 1.0)]]
    sampled = [3, 9]
    if error == "mass":
        rows[0][1] = (1, 0.5)
    elif error == "unsampled":
        sampled = [4, 9]
    elif error == "duplicate":
        rows[0] = [(3, 0.2), (1, 0.6), (3, 0.2)]
    choice = _replayed_choice(rows, sampled)
    if error == "mask":
        choice["sampling_mask"] = _replayed_choice(
            [[(3, 0.2), (1, 0.6), (5, 0.2)], [(9, 1.0)]], sampled
        )["sampling_mask"]
    elif error == "empty":
        choice = _replayed_choice([], [])
    if error not in (None, "empty"):
        with pytest.raises(MalformedGenerateResponseError):
            _parse_replayed_support(choice, sampled)
        return
    logprobs, support = _parse_replayed_support(choice, choice["token_ids"])
    expected = [] if error == "empty" else [0.2, 1.0]
    np.testing.assert_allclose(np.exp(logprobs), expected, rtol=1e-6)
    assert support["replayed"]
    assert support["ids"].tolist() == [i for row in rows for i, _ in row] * (not error)
    assert support["counts"].tolist() == [len(row) for row in rows] * (not error)
    assert len(support["logprobs"]) == len(support["ids"])


@pytest.mark.parametrize(
    "update",
    [
        {"format": "unknown"},
        {"offsets": None},
        {"offsets": []},
        {"offsets": [1, 2]},
        {"offsets": [0, 0]},
        {"offsets": [0, -1]},
        {"offsets": [False, 1]},
        {"offsets": [0, 1.5]},
        {"offsets": [0, 100]},
        {"num_top_logprobs": True},
        {"num_top_logprobs": -2},
        {"data": "?"},
        {"data": None},
        {"data": ""},
    ],
)
def test_compact_logprobs_reject_malformed_payload(update):
    choice = _compact_choice(
        {"logprobs": {"content": [{"token": "token_id:7", "logprob": -0.1}]}}
    )
    choice["compact_logprobs"].update(update)
    with pytest.raises(MalformedGenerateResponseError):
        _parse_compact_logprobs(choice, [7], None)


@pytest.mark.parametrize(
    "logprob", [float("nan"), float("inf"), float("-inf"), 0.1, -9999.0]
)
def test_compact_logprobs_require_valid_sampled_evidence(logprob):
    choice = _compact_choice(
        {"logprobs": {"content": [{"token": "token_id:7", "logprob": logprob}]}}
    )
    with pytest.raises(MalformedGenerateResponseError):
        _parse_compact_logprobs(choice, [7], None)
    choice = _compact_choice(
        {"logprobs": {"content": [{"token": "token_id:7", "logprob": -0.1}]}}
    )
    with pytest.raises(MalformedGenerateResponseError, match="Missing compact sampled"):
        _parse_compact_logprobs(choice, [8], None)


def test_parse_generate_response_routed_experts_survive_deepcopy():
    # Each response is deep-copied before the response interceptors and stops;
    # a memoryview in routed_experts made every call fail with "cannot pickle".
    payload = parse_generate_response(
        json.dumps(
            {
                "choices": [
                    {
                        "routed_experts": {
                            "data": base64.b64encode(b"\x01\x02").decode("ascii"),
                            "shape": [2, 1, 1],
                        }
                    }
                ]
            },
            separators=(",", ":"),
        ).encode()
    )
    assert isinstance(payload["choices"][0]["routed_experts"]["data"], bytes)
    copied = copy.deepcopy(payload)
    data = copied["choices"][0]["routed_experts"]["data"]
    assert base64.b64decode(data) == b"\x01\x02"


@pytest.mark.parametrize("separators", [(",", ":"), (", ", ": ")])
def test_parse_generate_response_preserves_multiple_compact_choices(separators):
    choices = [
        _compact_choice(
            {
                "logprobs": {"content": [{"token": f"token_id:{i}", "logprob": -0.5}]},
                "routed_experts": {
                    "data": base64.b64encode(bytes([i])).decode("ascii"),
                    "shape": [1, 1, 1],
                },
            }
        )
        for i in (7, 8)
    ]
    choices.append(_compact_choice({"logprobs": {"content": []}}))
    payload = parse_generate_response(
        json.dumps({"choices": choices}, separators=separators).encode(),
    )
    for i, choice in zip((7, 8), payload["choices"]):
        sampled, top_ids, top_logprobs = _parse_compact_logprobs(choice, [i], None)
        assert sampled.dtype == np.float32 and sampled.tolist() == [-0.5]
        assert top_ids is None and top_logprobs is None
        assert base64.b64decode(choice["routed_experts"]["data"]) == bytes([i])
    sampled, top_ids, top_logprobs = _parse_compact_logprobs(
        payload["choices"][2], [], 2
    )
    assert sampled.tolist() == [] and top_ids == [] and top_logprobs == []


@pytest.mark.parametrize("sampled", [1, 3, 5])
@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize(
    "probabilities, expected_ids",
    [
        ({1: 0.6, 2: 0.25, 3: 0.1, 4: 0.04, 5: 0.01}, [1, 2]),
        ({1: 0.4, 2: 0.2, 3: 0.2, 4: 0.1, 5: 0.1}, [1]),
    ],
)
def test_top_logprobs_head_is_independent_of_sampled_action(
    sampled, probabilities, expected_ids, compact
):
    order = [sampled, *[i for i in probabilities if i != sampled]][:4]
    entry = {
        "token": f"token_id:{sampled}",
        "logprob": math.log(probabilities[sampled]),
        "top_logprobs": [
            {"token": f"token_id:{i}", "logprob": math.log(probabilities[i])}
            for i in order
        ],
    }
    ids, logprobs = _parse_test_head(
        {"logprobs": {"content": [entry]}}, [sampled], 2, compact
    )
    assert ids == [expected_ids]
    np.testing.assert_allclose(
        np.exp(logprobs), [[probabilities[i] for i in expected_ids]]
    )

    entry["top_logprobs"] = entry["top_logprobs"][:2]
    with pytest.raises(MalformedGenerateResponseError, match="fewer top logprobs"):
        _parse_test_head({"logprobs": {"content": [entry]}}, [sampled], 2, compact)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("error", [None, "missing", "mass", "mask"])
def test_top_logprobs_preserve_complete_replay_support(packed, error):
    probabilities = {1: 0.6, 2: 0.2, 3: 0.2}
    if error == "mass":
        probabilities[1] = 0.5
    entry = {
        "token": "token_id:3",
        "logprob": math.log(probabilities[3]),
        "top_logprobs": [
            {"token": f"token_id:{i}", "logprob": math.log(p)}
            for i, p in probabilities.items()
            if error != "missing" or i != 2
        ],
    }
    support = [1, 2] if error == "mask" else [3, 1, 2]
    mask = [support]
    if packed:
        mask = {
            name: {
                "data": base64.b64encode(np.asarray(values, dtype=np.int32)).decode(),
                "shape": [len(values)],
                "dtype": "int32",
            }
            for name, values in (("ids", support), ("counts", [len(support)]))
        }
    choice = {"logprobs": {"content": [entry]}, "sampling_mask": mask}
    if error is not None:
        with pytest.raises(MalformedGenerateResponseError):
            _parse_completion_top_logprobs(choice, [3], 2)
    else:
        ids, logprobs = _parse_completion_top_logprobs(choice, [3], 2)
        assert ids == [[1, 2, 3]]
        np.testing.assert_allclose(np.exp(logprobs), [[0.6, 0.2, 0.2]])


@pytest.mark.parametrize("compact", [False, True])
def test_top_logprobs_preserve_filtered_candidates(compact):
    entry = {
        "token": "token_id:1",
        "logprob": -0.5,
        "top_logprobs": [
            {"token": f"token_id:{i}", "logprob": p}
            for i, p in [(1, -0.5), (2, -2.0), (3, -9999.0)]
        ],
    }
    choice = {"logprobs": {"content": [entry]}}
    assert _parse_test_head(choice, [1], 1, compact) == ([[1]], [[-0.5]])
    entry["top_logprobs"][0]["logprob"] = -0.6
    with pytest.raises(MalformedGenerateResponseError, match="disagree"):
        _parse_test_head(choice, [1], 1, compact)


class _FakeRenderer:
    def render(self, messages, *, tools=None, add_generation_prompt=False):
        assert messages == [{"role": "user", "content": "hi"}]
        assert tools == [{"type": "function", "function": {"name": "echo"}}]
        assert add_generation_prompt is True
        # Populate the full attribution surface so the test can verify
        # ``generate`` threads it through to the result dict unchanged.
        return RenderedTokens(
            token_ids=[1, 2, 3],
            message_indices=[0, 0, -1],
            sampled_mask=[False, False, False],
            is_content=[False, True, False],
            message_roles=["user"],
        )

    def render_ids(self, messages, *, tools=None, add_generation_prompt=False):
        return self.render(
            messages, tools=tools, add_generation_prompt=add_generation_prompt
        ).token_ids

    def get_stop_token_ids(self):
        return [99]

    def parse_response(
        self, completion_ids: list[int], *, tools=None, prompt_ids=None
    ) -> ParsedResponse:
        assert completion_ids == [7, 8]
        # Stores tools so tests can assert the client plumbed them through.
        self._last_parse_tools = tools
        return ParsedResponse(
            content="done",
            reasoning_content="think",
            tool_calls=[
                ParsedToolCall(
                    raw='{"name": "echo", "arguments": {"text": "hello"}}',
                    name="echo",
                    arguments={"text": "hello"},
                    status=ToolCallParseStatus.OK,
                )
            ],
        )


class _FakeClient:
    """Mocks AsyncOpenAI's `.post()`. The renderer client builds an absolute
    URL off ``client.base_url``, so we expose one that includes the /v1 suffix
    the OpenAI SDK normally appends."""

    def __init__(self):
        self.calls = []
        self.base_url = "http://fake-host:8000/v1"
        self.usage = None
        routed_experts = np.array([[[1]], [[2]]], dtype=np.uint8)
        self.choice = {
            "index": 0,
            "token_ids": [7, 8],
            "logprobs": {
                "content": [
                    {"token": "token_id:7", "logprob": -0.1},
                    {"token": "token_id:8", "logprob": -0.2},
                ]
            },
            "finish_reason": "stop",
            "routed_experts": {
                "data": base64.b64encode(routed_experts.tobytes()).decode("ascii"),
                "shape": list(routed_experts.shape),
            },
        }

    async def post(self, path, *, cast_to=dict, body=None, options=None):
        self.calls.append(
            {"path": path, "cast_to": cast_to, "body": body, "options": options}
        )
        payload = {
            "request_id": "gen-test",
            "choices": [self.choice],
        }
        if self.usage is not None:
            payload["usage"] = self.usage
        if body and body.get("content_parts"):
            payload["prompt_token_ids"] = [1, 2, 2, 3]
            payload["mm_placeholders"] = {"image": [{"offset": 1, "length": 2}]}
        return httpx.Response(
            200,
            content=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        )


def _run_generate(client, renderer=None, **kwargs):
    kwargs = {
        "messages": [{"role": "user", "content": "hi"}],
        "model": "test-model",
        "tools": [{"type": "function", "function": {"name": "echo"}}],
        **kwargs,
    }
    return asyncio.run(
        generate(client=client, renderer=renderer or _FakeRenderer(), **kwargs)
    )


@pytest.mark.parametrize(
    "usage",
    [
        None,
        {
            "prompt_tokens": 3,
            "completion_tokens": 2,
            "total_tokens": 5,
            "prompt_tokens_details": {"cached_tokens": 2},
            "completion_tokens_details": {"reasoning_tokens": 1},
        },
    ],
)
@pytest.mark.parametrize("head_size", [None, 2])
@pytest.mark.parametrize("transport", ["native", "compact", "opt_out"])
@pytest.mark.parametrize("numeric_ids", [False, True])
def test_generate_builds_request_body_and_parses_response(
    usage, head_size, transport, numeric_ids
):
    client = _FakeClient()
    client.usage = usage
    renderer = _FakeRenderer()
    sampling_params = {"temperature": 0.3, "max_tokens": 7, "min_tokens": 2}
    if head_size is not None:
        sampling_params["logprobs"] = head_size
        for entry in client.choice["logprobs"]["content"]:
            entry["top_logprobs"] = [
                {"token": entry["token"], "logprob": entry["logprob"]},
                {"token": "token_id:20", "logprob": -4.0},
                {"token": "token_id:21", "logprob": -5.0},
                {"token": "token_id:22", "logprob": -6.0},
            ]
    if numeric_ids:
        for entry in client.choice["logprobs"]["content"]:
            for candidate in [entry, *entry.get("top_logprobs", [])]:
                candidate["token_id"] = int(candidate.pop("token")[9:])
    extra_args = (
        {"prl_compact_logprobs": False, "custom_arg": 7}
        if transport == "opt_out"
        else None
    )
    if extra_args is not None:
        sampling_params["extra_args"] = extra_args
    if head_size is not None and transport == "compact":
        client.choice = _compact_choice(client.choice)

    result = _run_generate(
        client, renderer, sampling_params=sampling_params, cache_salt="ckpt-42"
    )

    # The client must plumb `tools` through to parse_response so XML-style
    # parsers can preserve declared-string args verbatim.
    assert renderer._last_parse_tools == [
        {"type": "function", "function": {"name": "echo"}}
    ]

    assert len(client.calls) == 1
    # /inference/v1/generate is mounted at the server root, so we post to
    # an absolute URL stripped of the OpenAI SDK's automatic /v1 prefix.
    assert client.calls[0]["path"] == "http://fake-host:8000/inference/v1/generate"
    assert client.calls[0]["cast_to"] is httpx.Response
    assert client.calls[0]["body"] == {
        "model": "test-model",
        "token_ids": [1, 2, 3],
        "cache_salt": "ckpt-42",
        "sampling_params": {
            "temperature": 0.3,
            "max_tokens": 7,
            "min_tokens": 2,
            "stop_token_ids": [99],
            "logprobs": head_size + 2 if head_size is not None else 1,
            **(
                {
                    "extra_args": {"prl_compact_logprobs": True},
                }
                if head_size
                else {}
            ),
            **({"extra_args": extra_args} if extra_args is not None else {}),
            "skip_special_tokens": False,
        },
    }
    # finish_reason promoted from "stop" → "tool_calls" because the renderer
    # extracted at least one well-formed tool call client-side.
    assert result["finish_reason"] == "tool_calls"
    assert result["content"] == "done"
    assert result["reasoning_content"] == "think"
    assert result["prompt_ids"] == [1, 2, 3]
    assert result["completion_ids"] == [7, 8]
    np.testing.assert_allclose(result["completion_logprobs"], [-0.1, -0.2])
    if head_size is not None:
        support = result["sampler_support"]
        assert not support["replayed"]
        assert support["ids"].tolist() == [7, 20, 8, 20]
        assert support["counts"].tolist() == [2, 2]
        np.testing.assert_allclose(support["logprobs"], [-0.1, -4.0, -0.2, -4.0])
    else:
        assert result["sampler_support"] is None
    if extra_args is not None:
        assert extra_args == {"prl_compact_logprobs": False, "custom_arg": 7}
    assert result["routed_experts"]["shape"] == [2, 1, 1]
    assert isinstance(result["routed_experts"]["data"], bytes)
    assert result["routed_experts"]["data"] == base64.b64encode(b"\x01\x02")
    assert result["request_id"] == "gen-test"
    # Without engine usage, the counts come from the token ids.
    token_usage = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    assert result["usage"] == (usage or token_usage)
    # Per-token attribution from the renderer surfaces on the result so
    # downstream consumers (TrainClient → prime-rl) can
    # build selective loss masks without a second render pass.
    attr = result["prompt_attribution"]
    assert attr is not None
    assert isinstance(attr, RenderedTokens)
    assert attr.token_ids == [1, 2, 3]
    assert attr.is_content == [False, True, False]
    assert attr.sampled_mask == [False, False, False]
    assert attr.message_indices == [0, 0, -1]
    assert attr.message_roles == ["user"]
    assert len(result["tool_calls"]) == 1
    tc = result["tool_calls"][0]
    assert tc.name == "echo"
    assert tc.arguments == {"text": "hello"}
    assert tc.status == ToolCallParseStatus.OK


class _ImageRenderer(_FakeRenderer):
    is_multimodal = True

    def render(self, messages, *, tools=None, add_generation_prompt=False):
        media = MediaPlaceholder("image", 1, messages[0]["content"][1])
        return RenderedTokens(token_ids=[1, 2, 3], media=[media])


_IMAGE_URL = "data:image/png;base64,aW1hZ2U="
_IMAGE_MESSAGES = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": _IMAGE_URL}},
        ],
    }
]


@pytest.mark.parametrize("prompt_ids", [None, [1, 2, 3]])
def test_generate_sends_raw_images(prompt_ids):
    client = _FakeClient()
    result = _run_generate(
        client, _ImageRenderer(), messages=_IMAGE_MESSAGES, prompt_ids=prompt_ids
    )
    body = client.calls[0]["body"]
    assert body["token_ids"] == [1, 2, 3]
    assert body["content_parts"] == [{"type": "image_url", "url": _IMAGE_URL}]
    assert body["return_token_ids"] is True
    assert result["renderer_prompt_ids"] == [1, 2, 3]
    assert result["prompt_ids"] == [1, 2, 2, 3]
    assert result["mm_placeholders"] == {"image": [{"offset": 1, "length": 2}]}


@pytest.mark.parametrize("given", ["nothing", "prompt", "prompt and media"])
def test_images_are_sent_in_prompt_order(given):
    """Some templates put tool results in the order of the calls."""
    urls = [f"https://a.invalid/{name}.png" for name in "ab"]
    messages = [
        {"role": "tool", "content": [{"type": "image_url", "image_url": {"url": url}}]}
        for url in urls
    ]
    media = [
        MediaPlaceholder("image", offset, message["content"][0])
        for offset, message in enumerate(reversed(messages))
    ]

    class Renderer(_FakeRenderer):
        is_multimodal = True
        renders = 0

        def render(self, messages, *, tools=None, add_generation_prompt=False):
            self.renders += 1
            return RenderedTokens(token_ids=[1, 2, 3], media=media)

    kwargs = {}
    if given != "nothing":
        # A bridge lists only the media of the new messages.
        kwargs["prompt_ids"] = [1, 2, 3]
        kwargs["prompt_attribution"] = RenderedTokens(
            token_ids=[1, 2, 3], media=media[1:]
        )
    if given == "prompt and media":
        kwargs["media"] = media
    client, renderer = _FakeClient(), Renderer()
    _run_generate(client, renderer, messages=messages, **kwargs)
    assert client.calls[0]["body"]["content_parts"] == [
        {"type": "image_url", "url": url} for url in reversed(urls)
    ]
    assert renderer.renders == (given != "prompt and media")


@pytest.mark.parametrize("prompt_ids", [None, [1, 2, 3]])
def test_media_that_the_model_does_not_support_are_not_sent(prompt_ids):
    class Renderer(_ImageRenderer):
        def render(self, messages, *, tools=None, add_generation_prompt=False):
            raise NotImplementedError("does not support video")

    client = _FakeClient()
    with pytest.raises(NotImplementedError, match="does not support video"):
        _run_generate(
            client, Renderer(), messages=_IMAGE_MESSAGES, prompt_ids=prompt_ids
        )
    assert client.calls == []


def test_generate_refuses_images_for_a_text_model():
    client = _FakeClient()
    with pytest.raises(NotImplementedError, match="_FakeRenderer does not support"):
        _run_generate(client, messages=_IMAGE_MESSAGES)
    assert client.calls == []


def test_empty_media_keys_are_not_media():
    """``Dataset.from_list`` adds the keys of the other parts, set to ``None``."""
    assert not _has_media([{"role": "user", "content": [{"text": "a", "image": None}]}])
    assert _has_media([{"role": "user", "content": [{"image": "a.png", "text": None}]}])


_URL = "https://a.invalid/b"


@pytest.mark.parametrize(
    ("kind", "part"),
    [
        ("image", {"type": "image", "image": _URL}),
        ("image", {"type": "image_url", "image_url": {"url": _URL}}),
        ("image", {"type": "input_image", "image_url": _URL}),
        ("image", {"type": "input_image", "input_image": {"url": _URL}}),
        ("audio", {"type": "audio_url", "audio_url": {"url": _URL}}),
        ("video", {"type": "video", "url": _URL}),
    ],
)
def test_content_part_of_every_spelling(kind, part):
    expected = {"type": f"{kind}_url", "url": _URL}
    assert _content_part(MediaPlaceholder(kind, 0, part)) == expected


def test_content_part_with_audio_data():
    part = {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "mp3"}}
    assert _content_part(MediaPlaceholder("audio", 0, part)) == {
        "type": "audio_url",
        "url": "data:audio/mp3;base64,UklGRg==",
    }


def test_content_part_needs_a_url():
    with pytest.raises(ValueError, match="needs a URL"):
        _content_part(MediaPlaceholder("image", 0, {"type": "image", "image": b"png"}))


def test_missing_logprobs_are_rejected_before_parsing():
    client, renderer = _FakeClient(), _FakeRenderer()
    client.choice.pop("logprobs")
    with pytest.raises(
        MalformedGenerateResponseError, match=r"choice\.logprobs must be an object"
    ):
        _run_generate(client, renderer)
    assert not hasattr(renderer, "_last_parse_tools")


_NOT_A_NUMBER = r"content\[0\]\.logprob must be a number"
_NOT_FINITE = r"content\[0\]\.logprob must be finite"
_OTHER_TOKEN = r"content\[0\]\.token must be 'token_id:7'"


@pytest.mark.parametrize(
    ("entry", "error"),
    [
        ({"token": "token_id:7"}, _NOT_A_NUMBER),
        ({"token": "token_id:7", "logprob": None}, _NOT_A_NUMBER),
        ({"token": "token_id:7", "logprob": "-0.1"}, _NOT_A_NUMBER),
        ({"token": "token_id:7", "logprob": True}, _NOT_A_NUMBER),
        ({"token": "token_id:7", "logprob": float("nan")}, _NOT_FINITE),
        ({"token": "token_id:7", "logprob": float("inf")}, _NOT_FINITE),
        ({"token": "token_id:7", "logprob": float("-inf")}, _NOT_FINITE),
        ({"token": "token_id:7", "logprob": -9999.0}, "not contain sampling evidence"),
        ({"token": "token_id:8", "logprob": -0.1}, _OTHER_TOKEN),
        *[
            ({"token": "token_id:7", "token_id": other, "logprob": -0.1}, _OTHER_TOKEN)
            for other in (8, True, -1, "7", None)
        ],
    ],
)
def test_malformed_logprobs_are_rejected(entry, error):
    client = _FakeClient()
    client.choice["logprobs"]["content"][0] = entry
    with pytest.raises(MalformedGenerateResponseError, match=error):
        _run_generate(client)


def test_every_token_needs_a_logprob():
    client = _FakeClient()
    del client.choice["logprobs"]["content"][1]
    with pytest.raises(
        MalformedGenerateResponseError,
        match=r"completion token count \(2\) does not match logprob count \(1\)",
    ):
        _run_generate(client)


def test_a_logprob_may_be_zero():
    client = _FakeClient()
    client.choice["logprobs"]["content"][0]["logprob"] = 0.0
    result = _run_generate(client)
    assert result["completion_logprobs"] == pytest.approx([0.0, -0.2])


@pytest.mark.parametrize(
    ("last", "error"), [(0.0, None), (-9999.0, "missing"), (np.inf, "non-finite")]
)
def test_packed_completion_logprobs(last, error):
    client = _FakeClient()
    client.choice.pop("logprobs")
    values = np.array([-0.1, last], dtype=np.float32)
    client.choice["completion_logprobs"] = {
        "data": base64.b64encode(values.tobytes()).decode(),
        "shape": [2],
        "dtype": "float32",
    }
    if error:
        with pytest.raises(MalformedGenerateResponseError, match=error):
            _run_generate(client)
        return
    logprobs = _run_generate(client)["completion_logprobs"]
    assert logprobs.dtype == np.float32
    assert logprobs.tolist() == values.tolist()


def _packed_mask(mask):
    arrays = {"ids": [i for row in mask for i in row], "counts": [len(r) for r in mask]}
    return {
        name: {
            "data": base64.b64encode(np.asarray(values, dtype=np.int32)).decode(),
            "shape": [len(values)],
            "dtype": "int32",
        }
        for name, values in arrays.items()
    }


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("error", [None, "unsampled", "count"])
def test_a_sampling_mask_without_probabilities(packed, error):
    """The engine returns only the mask if no sampler logprobs were requested."""
    mask = {None: [[7, 3], [8]], "unsampled": [[3], [8]], "count": [[7, 3]]}[error]
    client = _FakeClient()
    client.choice["sampling_mask"] = _packed_mask(mask) if packed else mask
    if error:
        with pytest.raises(MalformedGenerateResponseError):
            _run_generate(client)
        return
    support = _run_generate(client)["sampler_support"]
    assert support["replayed"] and support["logprobs"] is None
    assert support["ids"].tolist() == [7, 3, 8]
    assert support["counts"].tolist() == [2, 1]


class _ParsedRenderer(_FakeRenderer):
    """Every completion parses to ``response``."""

    def __init__(self, **response):
        self.response = ParsedResponse(**response)

    def parse_response(self, completion_ids, *, tools=None, prompt_ids=None):
        assert (prompt_ids, completion_ids) == ([1, 2, 3], [7, 8])
        return self.response


def test_a_malformed_tool_call_does_not_change_the_finish_reason():
    """It is still returned, but the agent must not take the turn for a tool call."""
    call = ParsedToolCall(raw="{", status=ToolCallParseStatus.INVALID_JSON)
    result = _run_generate(
        _FakeClient(), _ParsedRenderer(content="", tool_calls=[call])
    )
    assert result["finish_reason"] == "stop"
    assert result["tool_calls"] == [call]


@pytest.mark.parametrize(
    "finish,reasoning_complete", [("stop", False), ("length", True), ("stop", None)]
)
def test_the_reasoning_state_is_passed_on(finish, reasoning_complete):
    client = _FakeClient()
    client.choice["finish_reason"] = finish
    renderer = _ParsedRenderer(
        content="", reasoning_content="r", reasoning_complete=reasoning_complete
    )
    result = _run_generate(client, renderer)
    assert result["reasoning_complete"] is reasoning_complete
    assert result["finish_reason"] == finish
    assert result["completion_ids"] == [7, 8]
    assert result["completion_logprobs"] == pytest.approx([-0.1, -0.2])
    assert result["content"] == ""


@pytest.mark.parametrize("attribution", [None, RenderedTokens(token_ids=[11, 12])])
def test_a_given_prompt_is_not_rendered(attribution):
    """``prompt_attribution`` comes from the bridge, and is returned as it is."""

    class Renderer(_FakeRenderer):
        def render(self, *args, **kwargs):
            raise AssertionError("There is a prompt already")

        render_ids = render

    client = _FakeClient()
    result = _run_generate(
        client, Renderer(), prompt_ids=[11, 12], prompt_attribution=attribution
    )
    assert client.calls[0]["body"]["token_ids"] == [11, 12]
    assert result["prompt_ids"] == [11, 12]
    assert result["prompt_attribution"] is attribution


@pytest.mark.parametrize("images", [False, True])
def test_a_prompt_that_is_too_long_is_not_sent(images):
    client = _FakeClient()
    kwargs = {"messages": _IMAGE_MESSAGES} if images else {}
    renderer = _ImageRenderer() if images else _FakeRenderer()
    with pytest.raises(OverlongPromptError) as error:
        _run_generate(client, renderer, max_prompt_len=2, **kwargs)
    assert (error.value.prompt_len, error.value.max_prompt_len) == (3, 2)
    assert client.calls == []

    _run_generate(client, renderer, max_prompt_len=3, **kwargs)
    assert len(client.calls) == 1


def test_the_engine_knows_the_longest_prompt():
    class Client(_FakeClient):
        async def get(self, path, *, cast_to):
            assert path == "/models"
            cards = {"other": 999, "test-model": 2}
            return {"data": [{"id": m, "max_model_len": n} for m, n in cards.items()]}

    client = Client()
    client.base_url = "http://knows-the-limit:8000/v1"
    with pytest.raises(OverlongPromptError) as error:
        _run_generate(client)
    assert (error.value.prompt_len, error.value.max_prompt_len) == (3, 2)
    assert client.calls == []


def test_an_engine_without_models_has_no_limit():
    client = _FakeClient()
    client.base_url = "http://no-models:8000/v1"
    _run_generate(client)
    assert len(client.calls) == 1
    assert _max_prompt_len_cache[(client.base_url, "test-model")] is None


class _ModelsClient:
    _count = itertools.count()

    def __init__(self, *failures):
        # Results are cached by URL, so every client needs its own.
        self.base_url = f"http://models-{next(self._count)}:8000/v1"
        self.failures = list(failures)
        self.calls = 0

    async def get(self, path, *, cast_to):
        self.calls += 1
        await asyncio.sleep(0)
        if self.failures:
            raise self.failures.pop(0)
        return {"data": [{"id": "m", "max_model_len": 4}]}


_REQUEST = httpx.Request("GET", "http://models/v1/models")


@pytest.mark.parametrize(
    "failure",
    [
        APITimeoutError(_REQUEST),
        APIConnectionError(request=_REQUEST),
        InternalServerError(
            "", response=httpx.Response(503, request=_REQUEST), body=None
        ),
        RateLimitError("", response=httpx.Response(429, request=_REQUEST), body=None),
        APIStatusError("", response=httpx.Response(408, request=_REQUEST), body=None),
    ],
    ids=["timeout", "connection", "503", "429", "408"],
)
def test_max_prompt_len_lookup_is_repeated_after_a_temporary_failure(failure):
    client = _ModelsClient(failure)
    assert asyncio.run(_resolve_max_prompt_len(client, "m")) is None
    assert asyncio.run(_resolve_max_prompt_len(client, "m")) == 4


def test_concurrent_callers_share_a_failed_max_prompt_len_lookup():
    async def race():
        client = _ModelsClient(*[APITimeoutError(_REQUEST)] * 3)
        caps = await asyncio.gather(
            *(_resolve_max_prompt_len(client, "m") for _ in range(3))
        )
        return caps, client.calls

    assert asyncio.run(race()) == ([None] * 3, 1)


def test_cancelled_caller_does_not_cancel_the_max_prompt_len_lookup():
    async def race():
        client = _ModelsClient()
        first, second = (
            asyncio.create_task(_resolve_max_prompt_len(client, "m")) for _ in range(2)
        )
        await asyncio.sleep(0)
        first.cancel()
        return await second, client.calls

    assert asyncio.run(race()) == (4, 1)


def test_max_prompt_len_lookup_works_in_several_event_loops():
    async def race():
        client = _ModelsClient()
        caps = await asyncio.gather(
            *(_resolve_max_prompt_len(client, "m") for _ in range(3))
        )
        return caps, client.calls

    for _ in range(2):
        assert asyncio.run(race()) == ([4, 4, 4], 1)
