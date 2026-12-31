from __future__ import annotations

import asyncio
import base64
import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from pydantic import Field, TypeAdapter
from pydantic_core import from_json, to_json

import verifiers.v1 as vf
from verifiers.v1.episode import EnvInfo, Episode
from verifiers.v1.graph import MessageNode
from verifiers.v1.trace import AgentInfo, Trace, TraceTask
from verifiers.v1.types import (
    AssistantMessage,
    ImageUrlContentPart,
    ImageUrlSource,
    SamplerSupport,
    TextContentPart,
    UserMessage,
    WeightVersionSpan,
)
from verifiers.v1.utils import trace_store
from verifiers.v1.utils.blobs import (
    BLOB_SCHEME,
    BLOBS_DIR,
    externalize_blobs,
    rehydrate_json_bytes,
    store_data_uri,
)
from verifiers.v1.utils.trace_store import (
    RECORD_EXCLUDE,
    TRACES_FILE,
    _prepare_episode,
    append_episode,
    write_episode,
)


def _png_uri(payload: bytes) -> tuple[str, str]:
    raw = b"\x89PNG\r\n\x1a\n" + payload
    uri = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
    ref = f"{BLOB_SCHEME}{hashlib.sha256(raw).hexdigest()}.png"
    return uri, ref


def _legacy_serialize(episode: Episode, blobs_dir: Path | None) -> bytes:
    data = TypeAdapter(type(episode)).dump_json(
        episode, exclude_none=True, exclude=RECORD_EXCLUDE
    )
    if blobs_dir is not None and b"data:image/" in data:
        data = to_json(
            externalize_blobs(from_json(data), blobs_dir), inf_nan_mode="null"
        )
    return data + b"\n"


class _CustomTaskData(vf.TaskData):
    answer: str = ""
    extra_image: str | None = None


class _CustomTrace(Trace[_CustomTaskData, vf.State, vf.AgentConfig]):
    custom_tag: str = "tag"


class _CustomEpisode(Episode[_CustomTaskData, vf.State, vf.AgentConfig]):
    traces: list[_CustomTrace] = Field(default_factory=list)


def _rich_episode(*, include_images: bool = True) -> tuple[Episode, str, str, str, str]:
    uri_a, ref_a = _png_uri(b"frame-a" * 32)
    uri_b, ref_b = _png_uri(b"frame-b" * 32)
    svg_uri = "data:image/svg+xml;base64," + base64.b64encode(b"<svg/>").decode("ascii")
    bad_uri = "data:image/png;base64,not-valid-base64!!!"

    user_content = (
        [
            TextContentPart(text="look at these"),
            ImageUrlContentPart(image_url=ImageUrlSource(url=uri_a)),
            ImageUrlContentPart(image_url=ImageUrlSource(url=uri_b)),
            ImageUrlContentPart(image_url=ImageUrlSource(url=svg_uri)),
            ImageUrlContentPart(image_url=ImageUrlSource(url=bad_uri)),
        ]
        if include_images
        else "plain text prompt"
    )
    repeat_content = (
        [ImageUrlContentPart(image_url=ImageUrlSource(url=uri_a))]
        if include_images
        else "follow-up"
    )

    n0 = MessageNode(
        parent=None,
        message=UserMessage(content=user_content),
        sampled=False,
        token_ids=np.array([1, 2, 3, 4], dtype=np.int32),
        mask=np.array([False, False, False, False], dtype=np.bool_),
        is_content=np.array([False, True, True, False], dtype=np.bool_),
        routed_experts=np.zeros((4, 2, 2), dtype=np.int32),
    )
    n1 = MessageNode(
        parent=0,
        message=AssistantMessage(content="answer"),
        sampled=True,
        token_ids=np.array([10, 11, 12], dtype=np.int32),
        mask=np.array([False, True, True], dtype=np.bool_),
        is_content=np.array([False, True, True], dtype=np.bool_),
        logprobs=np.array([float("nan"), -0.123456], dtype=np.float32),
        advantages=np.array([float("inf"), -float("inf")], dtype=np.float32),
        loss_weights={"policy": np.array([0.0, 0.25, 0.75], dtype=np.float32)},
        sampler_support=SamplerSupport(
            ids=np.array([[1, 2], [3, 4]], dtype=np.int32),
            counts=np.array([2, 2], dtype=np.int32),
            replayed=np.array([True, False], dtype=np.bool_),
            logprobs=np.array([[-0.1, -0.2], [-0.3, -0.4]], dtype=np.float32),
        ),
        weight_versions=[WeightVersionSpan(version="1", start=0, end=2)],
    )
    n2 = MessageNode(
        parent=1,
        message=UserMessage(content=repeat_content),
        sampled=False,
        token_ids=np.array([20, 21], dtype=np.int32),
        mask=np.array([False, False], dtype=np.bool_),
    )

    task_data = _CustomTaskData(
        idx=0,
        prompt="solve",
        answer="42",
        extra_image=uri_a if include_images else None,
    )
    task = TraceTask(type="_CustomTaskData", data=task_data)
    stop_info = (
        {
            "screenshot": uri_b,
            uri_a: "dict-key-must-not-change",
            "nested": [uri_a, None],
        }
        if include_images
        else {"reason": "done"}
    )
    tr = _CustomTrace(
        id="trace-1",
        agent=AgentInfo(config=vf.AgentConfig(model="test-model")),
        task=task,
        nodes=[n0, n1, n2],
        stop_info=stop_info,
        ok=True,
        is_completed=True,
        custom_tag="kept",
    )
    ep = _CustomEpisode(
        env=EnvInfo(id="demo"),
        task=task,
        traces=[tr],
        ok=True,
    )
    return ep, uri_a, ref_a, uri_b, ref_b


@pytest.mark.parametrize("include_images", [False, True])
@pytest.mark.parametrize("use_blobs", [False, True])
def test_prepare_episode_matches_legacy_serialization(
    tmp_path: Path, include_images: bool, use_blobs: bool
) -> None:
    episode, uri_a, ref_a, uri_b, ref_b = _rich_episode(include_images=include_images)
    run_new = tmp_path / "new"
    run_old = tmp_path / "old"
    run_new.mkdir()
    run_old.mkdir()
    blobs_new = run_new / BLOBS_DIR if use_blobs else None
    blobs_old = run_old / BLOBS_DIR if use_blobs else None

    line_new = _prepare_episode(run_new, episode, blobs_dir=blobs_new)
    line_old = _legacy_serialize(episode, blobs_old)

    assert line_new.endswith(b"\n")
    parsed_new = from_json(line_new)
    parsed_old = from_json(line_old)
    assert parsed_new == parsed_old

    # Training-only arrays stay excluded, custom subclass fields survive.
    node0, node1 = parsed_new["traces"][0]["nodes"][:2]
    assert "routed_experts" not in node0
    assert "sampler_support" not in node1
    assert node1["logprobs"] == [None, -0.1235]
    assert node1["advantages"] == [None, None]
    assert parsed_new["traces"][0]["custom_tag"] == "kept"
    assert parsed_new["task"]["data"]["answer"] == "42"

    # In-memory episode objects are never mutated.
    if include_images:
        assert episode.task.data.extra_image == uri_a
        assert episode.traces[0].stop_info["screenshot"] == uri_b
        content = episode.traces[0].nodes[0].message.content
        assert isinstance(content, list) and isinstance(content[1], ImageUrlContentPart)
        assert content[1].image_url.url == uri_a
        if use_blobs:
            assert parsed_new["task"]["data"]["extra_image"] == ref_a
            assert parsed_new["traces"][0]["stop_info"]["screenshot"] == ref_b
            assert (
                parsed_new["traces"][0]["stop_info"][uri_a]
                == "dict-key-must-not-change"
            )
            assert parsed_new["traces"][0]["stop_info"]["nested"] == [ref_a, None]
            assert (
                parsed_new["traces"][0]["nodes"][0]["message"]["content"][1][
                    "image_url"
                ]["url"]
                == ref_a
            )
            assert (
                parsed_new["traces"][0]["nodes"][2]["message"]["content"][0][
                    "image_url"
                ]["url"]
                == ref_a
            )
            rehydrated = rehydrate_json_bytes(line_new, run_new)
            assert b"vf-blob://" not in rehydrated
            assert uri_a.encode() in rehydrated and uri_b.encode() in rehydrated
    elif use_blobs:
        assert not (run_new / BLOBS_DIR).exists()


def test_prepare_episode_deduplicates_blobs_across_episode_head_traces_and_nodes(
    tmp_path: Path,
) -> None:
    episode, uri_a, _, uri_b, _ = _rich_episode(include_images=True)
    blobs_dir = tmp_path / BLOBS_DIR
    seen: list[str] = []

    def counting_store(directory: Path, uri: str) -> str:
        seen.append(uri)
        return store_data_uri(directory, uri)

    with patch.object(trace_store, "store_data_uri", side_effect=counting_store):
        _prepare_episode(tmp_path, episode, blobs_dir=blobs_dir)

    # Valid repeated URIs are stored once across episode head, trace head, and all nodes.
    assert seen.count(uri_a) == 1
    assert seen.count(uri_b) == 1


def test_append_and_write_episode_round_trip(tmp_path: Path) -> None:
    episode, _, _, _, _ = _rich_episode(include_images=True)
    blobs_dir = tmp_path / BLOBS_DIR

    write_episode(tmp_path, episode, blobs_dir=blobs_dir)
    asyncio.run(append_episode(tmp_path, episode, asyncio.Lock(), blobs_dir=blobs_dir))

    lines = (tmp_path / TRACES_FILE).read_bytes().splitlines()
    assert len(lines) == 2
    assert lines[0] == lines[1]
    rehydrated = rehydrate_json_bytes(lines[0], tmp_path)
    loaded = _CustomEpisode.model_validate_json(rehydrated)
    assert loaded.traces[0].custom_tag == "kept"
    assert loaded.traces[0].nodes[1].weight_versions == [
        WeightVersionSpan(version="1", start=0, end=2)
    ]


def test_prepare_episode_handles_empty_and_symlinked_blobs_dir(tmp_path: Path) -> None:
    empty_ep = Episode(
        env=EnvInfo(id="empty"),
        task=TraceTask(type="Task", data=vf.TaskData(prompt="p")),
        traces=[],
        ok=True,
    )
    assert from_json(
        _prepare_episode(tmp_path, empty_ep, blobs_dir=tmp_path / BLOBS_DIR)
    ) == from_json(_legacy_serialize(empty_ep, tmp_path / BLOBS_DIR))
    assert not (tmp_path / BLOBS_DIR).exists()

    ep, uri_a, _, _, _ = _rich_episode(include_images=True)
    sym_run = tmp_path / "sym"
    sym_run.mkdir()
    sym_blobs = sym_run / BLOBS_DIR
    sym_blobs.symlink_to(tmp_path, target_is_directory=True)
    line = _prepare_episode(sym_run, ep, blobs_dir=sym_blobs)
    assert uri_a.encode() in line and b"vf-blob://" not in line
