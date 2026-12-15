"""Read public linux/amd64 image defaults without fetching filesystem layers."""

import asyncio
import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from weakref import WeakValueDictionary

import httpx

from verifiers.v1.errors import SandboxError
from verifiers.v1.utils.retries import retrying

_HUB = "registry-1.docker.io"
# Prime accepts these public source registries. Task files cannot select an
# arbitrary evaluator URL, supply credentials or specify a token server.
_REGISTRIES = {
    _HUB,
    "ghcr.io",
    "quay.io",
    "public.ecr.aws",
    "registry.k8s.io",
    "mcr.microsoft.com",
}
_ACCEPT = (
    "application/vnd.oci.image.index.v1+json, "
    "application/vnd.oci.image.manifest.v1+json, "
    "application/vnd.docker.distribution.manifest.list.v2+json, "
    "application/vnd.docker.distribution.manifest.v2+json"
)
_DIGEST = re.compile(r"sha256:[a-f0-9]{64}")


@dataclass(frozen=True, slots=True)
class Image:
    ref: str
    config: dict = field(default_factory=dict)
    size: int = 0
    # Digest-pinned source for a Prime transfer or Alpine compatibility build.
    source: str | None = None
    # Reuse existing private VM imports of official images and local builds.
    rootfs: dict | None = None
    container: str | None = None

    def identity(self, workdir: str | None) -> str:
        """Existing private imports use Docker's RootFS and working directory as key."""
        if self.rootfs:
            return json.dumps([self.rootfs, workdir], sort_keys=True)
        return self.source or self.ref


class ImageNotFound(SandboxError):
    """Only a missing image permits falling back to an authored build."""


_cache: dict[str, tuple[float, Image]] = {}
_locks: WeakValueDictionary[tuple, asyncio.Lock] = WeakValueDictionary()


# Split off an explicit registry before parsing the repository, tag and digest.
_PART = r"[a-z0-9]+(?:[._-]+[a-z0-9]+)*"
_REF = re.compile(
    rf"({_PART}(?:/{_PART})*)(?::([\w][\w.-]{{0,127}}))?(?:@({_DIGEST.pattern}))?",
    re.ASCII,
)
_MAX_METADATA = 16 * 1024**2


def _reference(ref: str) -> tuple[str, str, str]:
    host, slash, path = ref.partition("/")
    if not slash or ("." not in host and ":" not in host and host != "localhost"):
        host, path = _HUB, ref
    if host in {"docker.io", "index.docker.io"}:
        host = _HUB
    if host not in _REGISTRIES or not (match := _REF.fullmatch(path)):
        raise SandboxError(
            "Invalid image or unsupported public registry. Use a prebuilt prime/ image."
        )
    repo, tag, digest = match.groups()
    if host == _HUB and "/" not in repo:
        repo = f"library/{repo}"
    return host, repo, digest or tag or "latest"


async def _read(
    client: httpx.AsyncClient, url, **kwargs
) -> tuple[httpx.Response, bytearray]:
    """Read only bounded metadata. Redirects can use signed URLs, so redact retries."""
    try:
        async with client.stream("GET", url, **kwargs) as response:
            if response.status_code in {429, 500, 502, 503, 504}:
                raise OSError(f"Registry returned HTTP {response.status_code}")
            data = bytearray()
            async for chunk in response.aiter_bytes():
                data.extend(chunk)
                if len(data) > _MAX_METADATA:
                    raise SandboxError("Excessive OCI metadata size")
            return response, data
    except httpx.TransportError as exc:
        raise OSError(type(exc).__name__) from None


async def _fetch(client: httpx.AsyncClient, ref: str) -> Image:
    host, repo, version = _reference(ref)
    headers = {"Accept": _ACCEPT}
    request = retrying(on=OSError, retries=2, label="registry request").wraps(_read)

    async def authorize(challenge: str) -> str:
        scheme, _, params = challenge.partition(" ")
        fields = dict(re.findall(r'(\w+)="([^"]*)"', params))
        realm = httpx.URL(fields.get("realm", ""))
        auth_host = "auth.docker.io" if host == _HUB else host
        if (
            scheme.lower() != "bearer"
            or realm.scheme != "https"
            or realm.host != auth_host
        ):
            raise SandboxError(
                f"Image {ref!r} requires credentials. Use a prebuilt prime/ image."
            )
        query = {
            "service": fields.get("service", host),
            "scope": f"repository:{repo}:pull",
        }
        auth, body = await request(client, realm, params=query)
        auth.raise_for_status()
        token = json.loads(body)
        return "Bearer " + (token.get("token") or token["access_token"])

    async def get(kind: str, key: str, *, initial=False) -> tuple[dict, str]:
        if not initial and not _DIGEST.fullmatch(key):
            raise SandboxError(f"Invalid descriptor for {ref!r}")
        url = f"https://{host}/v2/{repo}/{kind}/{key}"
        response, data = await request(client, url, headers=headers)
        if response.status_code == 401:
            challenge = response.headers.get("www-authenticate", "")
            headers["Authorization"] = await authorize(challenge)
            response, data = await request(client, url, headers=headers)
        if initial and response.status_code == 404:
            raise ImageNotFound(f"Image {ref!r} was not found")
        response.raise_for_status()
        digest = "sha256:" + hashlib.sha256(data).hexdigest()
        if key.startswith("sha256:") and key != digest:
            raise SandboxError(f"Registry digest mismatch for {ref!r}")
        return json.loads(data), digest

    manifest, digest = await get("manifests", version, initial=True)
    if "manifests" in manifest:
        for child in manifest["manifests"]:
            if _linux_amd64(child.get("platform", {})):
                manifest, _ = await get("manifests", child["digest"])
                break
        else:
            raise SandboxError(f"Image {ref!r} has no linux/amd64 manifest")
    if manifest["config"].get("size", 0) > _MAX_METADATA:
        raise SandboxError(f"Excessive OCI configuration size for {ref!r}")
    image, _ = await get("blobs", manifest["config"]["digest"])
    if not _linux_amd64(image):
        raise SandboxError(f"Image {ref!r} requires linux/amd64")
    # OCI reports wire sizes. Estimate 3:1 expansion for compressed layers,
    # without downloading the filesystem to measure it on the evaluator.
    size = sum(
        layer["size"]
        * (3 if layer.get("mediaType", "").endswith(("gzip", "zstd")) else 1)
        for layer in manifest["layers"]
    )
    config = image.get("config") or {}
    # Transfer the same immutable image whose defaults we just inspected.
    if host != _HUB:
        return Image(ref, config, size, source=f"{host}/{repo}@{digest}")
    name = repo.removeprefix("library/")
    # Official Hub images can reuse cached private imports keyed by Docker RootFS.
    rootfs = None
    if repo.startswith("library/") and (fs := image.get("rootfs")):
        rootfs = {"Type": fs["type"], "Layers": fs["diff_ids"]}
    return Image(ref, config, size, source=f"{name}@{digest}", rootfs=rootfs)


def _linux_amd64(platform: dict) -> bool:
    return platform.get("os") == "linux" and platform.get("architecture") == "amd64"


async def inspect_image(ref: str, *, refresh: bool = False) -> Image:
    """Cache public metadata only. Each rollout merges its own service settings."""
    if ref.startswith("prime/") or (
        re.search(r":sha256-[0-9a-f]{16}$", ref) and _reference(ref)[0] == _HUB
    ):
        # Prime VM-only references have no public OCI configuration.
        return Image(ref)
    # Rollouts commonly request the same image at once. Keep only live locks,
    # scoped to this event loop so one cancelled rollout can't cancel another.
    key = (asyncio.get_running_loop(), ref)
    async with _locks.setdefault(key, asyncio.Lock()):
        return await _inspect(ref, refresh)


async def _inspect(ref: str, refresh: bool) -> Image:
    cached = _cache.get(ref)
    if not refresh and cached and cached[0] > time.monotonic():
        return cached[1]
    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=30) as client:
            image = await _fetch(client, ref)
    except OSError as exc:
        raise SandboxError(f"Image inspection failed: {exc}") from None
    except httpx.HTTPStatusError as exc:
        raise SandboxError(
            f"Image inspection for {ref!r} failed with HTTP {exc.response.status_code}"
        ) from None
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
        raise SandboxError(
            f"Cannot read OCI configuration for {ref!r}: {type(exc).__name__}"
        ) from None
    if len(_cache) >= 256:
        _cache.pop(next(iter(_cache)))
    _cache[ref] = (time.monotonic() + (86400 if "@" in ref else 300), image)
    return image
