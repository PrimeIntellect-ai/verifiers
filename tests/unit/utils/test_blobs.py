"""Content-addressed raster image blob externalization, validation, and rehydration."""

import base64
import hashlib
import os
import stat
from pathlib import Path

import pytest

import verifiers.v1 as vf
from verifiers.v1.delta import DeltaStreamer
from verifiers.v1.episode import EnvInfo, Episode
from verifiers.v1.graph import MessageNode
from verifiers.v1.trace import AgentInfo, TraceTask
from verifiers.v1.types import ImageUrlContentPart, ImageUrlSource, UserMessage
from verifiers.v1.utils.blobs import (
    BLOB_SCHEME,
    BLOBS_DIR,
    blob_media_type,
    blob_path,
    externalize_blobs,
    read_blob,
    rehydrate_blobs,
    rehydrate_json_bytes,
    resolve_image_url,
)
from verifiers.v1.utils.trace_store import TRACES_FILE, write_episode


@pytest.mark.asyncio
async def test_image_blobs_externalize_validate_and_rehydrate(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    blobs_dir = run / BLOBS_DIR

    png = b"\x89PNG\r\n\x1a\nfake-png-payload-0123456789"
    sha = hashlib.sha256(png).hexdigest()
    name, uri = f"{sha}.png", f"{BLOB_SCHEME}{sha}.png"
    data_uri = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    img_msg = UserMessage(
        content=[ImageUrlContentPart(image_url=ImageUrlSource(url=data_uri))]
    )
    trace = vf.Trace(
        id="t-img",
        task=TraceTask(type="Task", data=vf.TaskData(prompt="solve")),
        agent=AgentInfo(config=vf.AgentConfig(model="m")),
        nodes=[MessageNode(message=img_msg), MessageNode(parent=0, message=img_msg)],
        ok=True,
        is_completed=True,
    )

    # DeltaStreamer externalizes and deduplicates screenshots when blobs_dir is set.
    sent: list[dict] = []

    async def send(delta: dict) -> None:
        sent.append(delta)

    async with DeltaStreamer(lambda: [trace], send, blobs_dir=blobs_dir):
        pass
    assert any(
        n["message"]["content"][0]["image_url"]["url"] == uri
        for d in sent
        for n in d.get("nodes", [])
    )
    assert list((blobs_dir / sha[:2]).iterdir()) == [blobs_dir / sha[:2] / name]

    # write_episode leaves inline screenshots intact by default and externalizes when blobs_dir is passed.
    episode = Episode(env=EnvInfo(id="demo"), task=trace.task, traces=[trace], ok=True)
    plain_run = tmp_path / "plain"
    plain_run.mkdir()
    write_episode(plain_run, episode)
    plain_line = (plain_run / TRACES_FILE).read_bytes().splitlines()[0]
    assert data_uri.encode() in plain_line and b"vf-blob://" not in plain_line

    write_episode(run, episode, blobs_dir=blobs_dir)
    saved_line = (run / TRACES_FILE).read_bytes().splitlines()[0]
    assert uri.encode() in saved_line and b"data:image/" not in saved_line
    assert blob_path(run, name) == (blobs_dir / sha[:2] / name).resolve()
    assert blob_media_type(name) == "image/png"

    # SVG is excluded; symlinks are rejected symmetrically by both reader and writer.
    svg_uri = "data:image/svg+xml;base64," + base64.b64encode(b"<svg/>").decode("ascii")
    assert externalize_blobs({"url": svg_uri}, blobs_dir) == {"url": svg_uri}
    assert blob_path(run, f"{sha}.svg") is None

    (tmp_path / "secret.txt").write_text("nope")
    link = blobs_dir / "aa" / f"{'a' * 64}.png"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(tmp_path / "secret.txt")
    assert blob_path(run, link.name) is None

    sym_blobs = tmp_path / "sym-run" / BLOBS_DIR
    sym_blobs.parent.mkdir()
    sym_blobs.symlink_to(tmp_path, target_is_directory=True)
    assert externalize_blobs({"url": data_uri}, sym_blobs) == {"url": data_uri}

    # Resolver + exporter rehydration handle both inline and blob URIs and fail loudly on missing blobs.
    assert read_blob(run, uri) == read_blob(run, data_uri) == (png, "image/png")
    assert resolve_image_url(run, uri) == resolve_image_url(run, data_uri) == data_uri
    rehydrated = rehydrate_json_bytes(saved_line, run)
    assert b"vf-blob://" not in rehydrated and data_uri.encode() in rehydrated
    with pytest.raises(FileNotFoundError):
        rehydrate_blobs({"url": f"{BLOB_SCHEME}{'0' * 64}.png"}, run)


def test_parse_rejects_non_base64_and_accepts_line_wrapped_base64(
    tmp_path: Path,
) -> None:
    run = tmp_path / "run"
    run.mkdir()
    blobs_dir = run / BLOBS_DIR

    # Non-base64 characters (e.g. underscores or punctuation) must not be silently stripped.
    malformed = [
        "data:image/png;base64,placeholder_image_data",
        "data:image/png;base64,AAAA!!!",
        "data:image/png;base64,not-a-real-image",
    ]
    for bad in malformed:
        assert externalize_blobs({"text": bad}, blobs_dir) == {"text": bad}
        with pytest.raises(ValueError, match="unsupported image URI"):
            read_blob(run, bad)
    assert not blobs_dir.exists()

    # Standard ASCII whitespace (line-wrapped base64) is still accepted.
    png = b"\x89PNG\r\n\x1a\nline-wrapped-payload"
    b64 = base64.b64encode(png).decode("ascii")
    wrapped = f"data:image/png;base64,{b64[:8]}\r\n {b64[8:16]}\t\n{b64[16:]}"
    ref = externalize_blobs({"url": wrapped}, blobs_dir)["url"]
    assert ref == f"{BLOB_SCHEME}{hashlib.sha256(png).hexdigest()}.png"
    assert read_blob(run, ref) == read_blob(run, wrapped) == (png, "image/png")


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_stored_blob_respects_umask(tmp_path: Path) -> None:
    png = b"\x89PNG\r\n\x1a\numask-mode-payload"
    sha = hashlib.sha256(png).hexdigest()
    name = f"{sha}.png"
    data_uri = "data:image/png;base64," + base64.b64encode(png).decode("ascii")

    prev_umask = os.umask(0o022)
    try:
        for run_name, mask, expected in (
            ("u022", 0o022, 0o644),
            ("u027", 0o027, 0o640),
        ):
            os.umask(mask)
            blobs_dir = tmp_path / run_name / BLOBS_DIR
            assert (
                externalize_blobs({"url": data_uri}, blobs_dir)["url"]
                == f"{BLOB_SCHEME}{name}"
            )
            shard = blobs_dir / sha[:2]
            blob = shard / name
            assert list(shard.iterdir()) == [blob]
            assert stat.S_IMODE(blob.stat().st_mode) == expected
    finally:
        os.umask(prev_umask)
