"""Content-addressed raster image blob sidecar (`<run_dir>/blobs/<sha[:2]>/<sha>.<ext>`).

Replaces inline `data:image/...;base64,...` raster screenshots inside streamed deltas and saved traces
with compact `vf-blob://<sha256>.<ext>` references before IPC serialization and `traces.jsonl` writes.
Identical screenshots across turns, branches, and retries are written once and deduplicated by SHA-256.

Callers that need raw image bytes or self-contained `data:` URIs (such as durable trace exporters or
downstream stages forwarding screenshots to a vision judge) should resolve references lazily via
`read_blob`, `resolve_image_url`, `rehydrate_blobs`, or `rehydrate_json_bytes`. All helpers accept
both `vf-blob://` references and inline `data:image/` URIs.
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import hashlib
import os
import re
import secrets
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic_core import from_json, to_json

if TYPE_CHECKING:
    from collections.abc import Callable

BLOBS_DIR = "blobs"
BLOB_SCHEME = "vf-blob://"
DATA_IMAGE_PREFIX = "data:image/"

_DATA_URI_RE = re.compile(
    r"^data:(image/[a-zA-Z0-9.+-]+)(?:;[^,]*)?;base64,(.+)$", re.DOTALL
)

# Raster formats only: SVG is intentionally excluded so blobs served by UIs cannot execute scripts.
_MIME_TO_EXT: dict[str, str] = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/jpg": "jpg",
    "image/webp": "webp",
    "image/gif": "gif",
    "image/bmp": "bmp",
    "image/avif": "avif",
}
_EXT_TO_MIME: dict[str, str] = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
    "gif": "image/gif",
    "bmp": "image/bmp",
    "avif": "image/avif",
}
_BLOB_NAME_RE = re.compile(r"^[0-9a-f]{64}\.(?:png|jpe?g|webp|gif|bmp|avif)$")

_MAX_SEEN = 16_384
_SEEN: set[Path] = set()
_SEEN_LOCK = threading.Lock()


def _remember(path: Path) -> bool:
    """True if `path` was already confirmed on disk in this process."""
    with _SEEN_LOCK:
        return path in _SEEN


def _mark(path: Path) -> None:
    with _SEEN_LOCK:
        if len(_SEEN) >= _MAX_SEEN:
            _SEEN.clear()
        _SEEN.add(path)


def _has_symlink(blobs_dir: Path, shard: Path, target: Path) -> bool:
    return blobs_dir.is_symlink() or shard.is_symlink() or target.is_symlink()


_ASCII_WHITESPACE = str.maketrans("", "", " \t\r\n")


def _parse_raster_data_uri(uri: str) -> tuple[bytes, str, str] | None:
    """Return `(raw_bytes, mime, ext)` for a valid raster `data:image/...;base64,...` URI, else None."""
    if not uri.startswith(DATA_IMAGE_PREFIX):
        return None
    match = _DATA_URI_RE.match(uri)
    if match is None:
        return None
    mime = match.group(1).lower()
    ext = _MIME_TO_EXT.get(mime)
    if ext is None:
        return None
    payload = match.group(2).translate(_ASCII_WHITESPACE)
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        return None
    if not raw:
        return None
    return raw, _EXT_TO_MIME[ext], ext


def _write_blob_atomic(target: Path, raw: bytes) -> None:
    """Atomically publish `raw` to `target` with unpredictable temp path and umask-respecting mode."""
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_BINARY", 0)
    )
    for _ in range(16):
        tmp = target.parent / f".{target.name}.{secrets.token_hex(8)}.tmp"
        try:
            fd = os.open(tmp, flags, 0o666)
        except FileExistsError:
            continue
        break
    else:
        raise FileExistsError(f"failed to create temporary blob for {target.name}")

    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
        os.replace(tmp, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def store_data_uri(blobs_dir: Path, uri: str) -> str:
    """Persist one raster `data:image/...;base64,...` URI into `blobs_dir` and return `vf-blob://<sha>.<ext>`.

    Non-matching, non-raster (e.g. SVG), malformed strings, or symlinked blob paths are returned
    unchanged so the writer never emits a `vf-blob://` reference that `blob_path()` would reject.
    """
    parsed = _parse_raster_data_uri(uri)
    if parsed is None:
        return uri
    raw, _, ext = parsed
    sha = hashlib.sha256(raw).hexdigest()
    name = f"{sha}.{ext}"
    shard = blobs_dir / sha[:2]
    target = shard / name
    if _has_symlink(blobs_dir, shard, target):
        return uri
    cache_key = target.absolute()
    if not _remember(cache_key):
        if not target.is_file():
            shard.mkdir(parents=True, exist_ok=True)
            _write_blob_atomic(target, raw)
        _mark(cache_key)
    return f"{BLOB_SCHEME}{name}"


def _map_uris(
    value: Any, prefix: str, replace: Callable[[str], str], cache: dict[str, str]
) -> Any:
    """Transform matching string values, copying only containers on changed paths."""
    if isinstance(value, str):
        if not value.startswith(prefix):
            return value
        if (cached := cache.get(value)) is not None:
            return cached
        result = replace(value)
        if result is not value:
            cache[value] = result
        return result
    if isinstance(value, dict):
        items = value.items()
    elif isinstance(value, list):
        items = enumerate(value)
    else:
        return value
    out = value
    for key, child in items:
        mapped = _map_uris(child, prefix, replace, cache)
        if mapped is not child:
            if out is value:
                out = dict(value) if isinstance(value, dict) else list(value)
            out[key] = mapped
    return out


def externalize_blobs(value: Any, blobs_dir: Path) -> Any:
    """Store each distinct inline raster URI once per traversal and replace it with a blob reference.

    Returns the original container untouched when no descendant changed.
    """
    return _map_uris(
        value, DATA_IMAGE_PREFIX, lambda uri: store_data_uri(blobs_dir, uri), {}
    )


def blob_path(root: Path, name: str) -> Path | None:
    """Resolve a validated raster `<sha256>.<ext>` blob inside `<root>/blobs/`, or None if invalid, a symlink, or missing."""
    if not _BLOB_NAME_RE.fullmatch(name):
        return None
    blobs_dir = root / BLOBS_DIR
    shard = blobs_dir / name[:2]
    candidate = shard / name
    if _has_symlink(blobs_dir, shard, candidate):
        return None
    blobs_root = blobs_dir.resolve()
    resolved = candidate.resolve()
    if not resolved.is_relative_to(blobs_root) or not resolved.is_file():
        return None
    return resolved


def blob_media_type(name: str) -> str:
    """MIME type for a validated raster `<sha256>.<ext>` blob name."""
    _, _, ext = name.rpartition(".")
    return _EXT_TO_MIME[ext]


def read_blob(root: Path, uri: str) -> tuple[bytes, str]:
    """Read `(raw_bytes, mime_type)` from either a `vf-blob://` reference or an inline raster `data:image/` URI."""
    if uri.startswith(BLOB_SCHEME):
        name = uri[len(BLOB_SCHEME) :]
        path = blob_path(root, name)
        if path is None:
            raise FileNotFoundError(f"missing or invalid blob: {uri!r}")
        return path.read_bytes(), blob_media_type(name)
    parsed = _parse_raster_data_uri(uri)
    if parsed is None:
        raise ValueError(f"unsupported image URI: {uri[:64]!r}")
    return parsed[0], parsed[1]


def resolve_image_url(root: Path, uri: str) -> str:
    """Resolve a `vf-blob://` URI to a self-contained `data:image/<mime>;base64,...` URI.

    Non-blob URLs (inline `data:image/...`, `https://...`, etc.) are returned unchanged.
    """
    if not uri.startswith(BLOB_SCHEME):
        return uri
    raw, mime = read_blob(root, uri)
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def rehydrate_blobs(value: Any, root: Path, *, strict: bool = True) -> Any:
    """Replace `vf-blob://` references in `value` with self-contained `data:image/...;base64,...` URIs.

    Intended for durable trace exporters before shipping an episode off the run VM. Each unique blob
    is read and base64-encoded once per call; containers without blob references are returned
    untouched. Raises `FileNotFoundError` when `strict=True` (default) and a referenced blob is missing.
    """

    def resolve(uri: str) -> str:
        try:
            return resolve_image_url(root, uri)
        except FileNotFoundError:
            if strict:
                raise
            return uri

    return _map_uris(value, BLOB_SCHEME, resolve, {})


def rehydrate_json_bytes(data: bytes, root: Path, *, strict: bool = True) -> bytes:
    """Rehydrate any `vf-blob://` references inside serialized episode/trace JSON bytes.

    Skip JSON parsing when the payload contains no blob references.
    """
    if b"vf-blob://" not in data:
        return data
    return to_json(
        rehydrate_blobs(from_json(data), root, strict=strict), inf_nan_mode="null"
    )
