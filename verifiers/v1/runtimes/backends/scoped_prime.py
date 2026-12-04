"""Workspace-scoped Prime backend for the harness-side session server.

Unlike `PrimeBackend`, which holds an org-wide `PRIME_API_KEY` on the cluster host to
provision and manage sandboxes, `ScopedPrimeBackend` operates strictly on one existing
workspace sandbox using the short-lived gateway auth blob minted by the host
(`POST /sandbox/{workspace_id}/auth`). It never holds `PRIME_API_KEY` and refreshes the
scoped auth token through the host gateway's `POST /gateway/workspace-auth` endpoint.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime, timedelta
from typing import Any, ClassVar

import httpx

from verifiers.v1.configs.runtime import PrimeConfig
from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes.backends.prime import (
    PrimeBackend,
    PrimeRuntimeInfo,
    _collect_tail,
    _prime_attach_exec,
    _prime_exec,
    _prime_open_run,
    _prime_read,
    _prime_run_background,
    _prime_write,
)
from verifiers.v1.runtimes.base import (
    Program,
    ProgramResult,
    RuntimeBackend,
    RuntimeProcess,
)
from verifiers.v1.runtimes.runtime import Runtime
from verifiers.v1.utils.aio import run_shielded

# Refresh slightly earlier than the SDK's own margin so concurrent tool calls never
# hit an expired gateway token mid-rollout.
_AUTH_REFRESH_MARGIN_SECONDS = 60.0

AuthFetcher = Callable[[], Awaitable[dict[str, Any]]]


def _is_fresh(auth: dict[str, Any] | None) -> bool:
    if not auth or not auth.get("token") or not auth.get("gateway_url"):
        return False
    expires_at_raw = auth.get("expires_at")
    if not expires_at_raw:
        return True
    try:
        expires_at = datetime.fromisoformat(str(expires_at_raw))
    except ValueError:
        return False
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=UTC)
    return datetime.now(UTC) < expires_at - timedelta(
        seconds=_AUTH_REFRESH_MARGIN_SECONDS
    )


class _ScopedAuthCache:
    """Drop-in replacement for `AsyncSandboxAuthCache` backed by a host refresh callback."""

    def __init__(
        self,
        workspace_id: str,
        fetcher: AuthFetcher,
        initial: dict[str, Any] | None = None,
    ) -> None:
        self.workspace_id = workspace_id
        self._fetcher = fetcher
        self._auth: dict[str, Any] | None = dict(initial) if initial else None
        self._lock = asyncio.Lock()

    async def get_or_refresh(self, sandbox_id: str) -> dict[str, Any]:
        if sandbox_id != self.workspace_id:
            raise SandboxError(
                f"scoped workspace client refused access to sandbox {sandbox_id!r}"
            )
        if _is_fresh(self._auth):
            assert self._auth is not None
            return dict(self._auth)
        async with self._lock:
            if _is_fresh(self._auth):
                assert self._auth is not None
                return dict(self._auth)
            fresh = await self._fetcher()
            self._auth = dict(fresh)
            return dict(self._auth)

    async def set(self, sandbox_id: str, auth_info: dict[str, Any]) -> None:
        if sandbox_id != self.workspace_id:
            raise SandboxError(
                f"scoped workspace client refused access to sandbox {sandbox_id!r}"
            )
        async with self._lock:
            self._auth = dict(auth_info)

    async def invalidate(self, sandbox_id: str) -> None:
        if sandbox_id != self.workspace_id:
            return
        async with self._lock:
            self._auth = None

    async def clear(self) -> None:
        async with self._lock:
            self._auth = None

    async def aclose(self) -> None:
        return


class _DisabledAPIClient:
    """Prevents any accidental org-API request from a workspace-scoped client."""

    async def request(self, *args: Any, **kwargs: Any) -> Any:
        raise SandboxError(
            "scoped workspace client has no Prime API credentials; only gateway RPCs are allowed"
        )

    async def aclose(self) -> None:
        return


def build_scoped_sandbox_client(
    workspace_id: str,
    fetcher: AuthFetcher,
    *,
    initial_auth: dict[str, Any] | None = None,
    max_connections: int = 128,
    max_keepalive_connections: int = 32,
) -> Any:
    """Create an `AsyncSandboxClient` restricted strictly to `workspace_id`'s gateway."""
    from prime_sandboxes import AsyncSandboxClient

    client = AsyncSandboxClient(
        api_key="vf-scoped-disabled",
        max_connections=max_connections,
        max_keepalive_connections=max_keepalive_connections,
    )
    # Close the unused org-API httpx client and replace both API client and auth cache.
    old_api = client.client
    client.client = _DisabledAPIClient()  # type: ignore[assignment]
    client._auth_cache = _ScopedAuthCache(  # type: ignore[assignment]
        workspace_id, fetcher, initial=initial_auth
    )
    # Best-effort close of the unused AsyncAPIClient's internal httpx client.
    with contextlib.suppress(Exception):
        loop = asyncio.get_running_loop()
        loop.create_task(old_api.aclose())
    return client


async def fetch_workspace_auth_via_gateway(
    gateway_url: str,
    session_secret: str,
    *,
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Request a fresh scoped workspace auth blob from the host gateway."""
    url = f"{gateway_url.rstrip('/')}/gateway/workspace-auth"
    headers = {"Authorization": f"Bearer {session_secret}"}
    if http_client is not None:
        resp = await http_client.post(url, headers=headers, timeout=30.0)
    else:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(url, headers=headers)
    if resp.status_code >= 400:
        raise SandboxError(
            f"workspace auth refresh failed (HTTP {resp.status_code}): {resp.text[:300]}"
        )
    data = resp.json()
    if not isinstance(data, dict) or "token" not in data or "gateway_url" not in data:
        raise SandboxError("workspace auth refresh returned an invalid payload")
    return data


class ScopedPrimeBackend(RuntimeBackend):
    """Attach-only Prime runtime backend using a per-sandbox scoped gateway token.

    Runs inside the harness sandbox to drive the workspace VM's built-in `sandboxd`
    (process execution, streaming stdio, file read/write) without org credentials or a
    custom workspace daemon. Lifecycle operations (start/stop/snapshot) stay on the host.
    """

    SUPPORTS_TASK_IMAGES: ClassVar[bool] = True
    SUPPORTS_USER_SWITCHING: ClassVar[bool] = True
    SUPPORTS_MEMORY_SNAPSHOTS: ClassVar[bool] = False

    def __init__(
        self,
        workspace_id: str,
        *,
        workdir: str = "/app",
        user: str | None = None,
        fetcher: AuthFetcher,
        initial_auth: dict[str, Any] | None = None,
        client: Any = None,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name or f"scoped-{workspace_id}")
        self.workspace_id = workspace_id
        self.user = user
        self.config = PrimeConfig(workdir=workdir)
        self.info = PrimeRuntimeInfo(**self.config.model_dump())
        self.info.id = workspace_id
        self._fetcher = fetcher
        self._initial_auth = dict(initial_auth) if initial_auth else None
        self._client = client
        self._awake = asyncio.Event()
        self._awake.set()
        self._snapshots = 0

    def _ensure_client(self) -> Any:
        if self._client is None:
            self._client = build_scoped_sandbox_client(
                self.workspace_id,
                self._fetcher,
                initial_auth=self._initial_auth,
            )
        return self._client

    def _stopped_by_snapshot(self, error: Exception) -> bool:
        return not self._awake.is_set() or "sandbox is paused" in str(error).lower()

    async def update_auth(
        self,
        *,
        auth: dict[str, Any] | None = None,
        fetcher: AuthFetcher | None = None,
    ) -> None:
        """Swap the scoped workspace token and/or refresh callback (e.g. after restore).

        Always drops any existing `AsyncSandboxClient` so post-snapshot/restore RPCs
        never try to reuse stale TCP/HTTP2 connections frozen across the VM pause,
        and adopts a new `sandbox_id` when restoring into a newly created workspace VM.
        """
        if fetcher is not None:
            self._fetcher = fetcher
        if auth is not None:
            new_id = auth.get("sandbox_id")
            if isinstance(new_id, str) and new_id:
                self.workspace_id = new_id
                self.info.id = new_id
            self._initial_auth = dict(auth)
        old_client, self._client = self._client, None
        self._ensure_client()
        if old_client is not None:
            # Drop stale sockets in the background without blocking on drained leases
            # from connections frozen across a VM memory snapshot.
            with contextlib.suppress(RuntimeError):
                asyncio.get_running_loop().create_task(self._close_stale(old_client))

    @staticmethod
    async def _close_stale(client: Any) -> None:
        with contextlib.suppress(Exception):
            await asyncio.wait_for(client.aclose(), timeout=5.0)

    def reset_client(self) -> None:
        """Drop cached HTTP/RPC transports after an in-place VM pause/resume."""
        old_client, self._client = self._client, None
        self._ensure_client()
        if old_client is not None:
            with contextlib.suppress(RuntimeError):
                asyncio.get_running_loop().create_task(self._close_stale(old_client))

    def pause(self) -> None:
        self._awake.clear()

    def resume(self) -> None:
        self._snapshots += 1
        self._awake.set()

    def bind(self, *, env: Mapping[str, str] | None = None) -> Runtime:
        return super().bind(env=env).with_user(self.user)

    async def start(self) -> None:
        self._ensure_client()

    async def teardown(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            with contextlib.suppress(Exception):
                await client.aclose()

    def cleanup(self) -> None:
        return

    async def run(
        self,
        runtime: Runtime,
        argv: list[str],
        env: dict[str, str],
        *,
        program: Program | None = None,
    ) -> ProgramResult:
        del program
        process = await _prime_open_run(
            self,
            self._ensure_client(),
            self.workspace_id,
            runtime,
            argv,
            env,
            label="scoped prime",
        )
        stdout, stderr = bytearray(), bytearray()
        try:
            *_, exit_code = await asyncio.gather(
                _collect_tail(process.stdout, stdout),
                _collect_tail(process.stderr, stderr),
                process.wait(),
            )
        except Exception as e:
            raise SandboxError(f"scoped prime exec failed: {e}") from e
        finally:
            await run_shielded(process.aclose())
        return ProgramResult(
            exit_code=exit_code,
            stdout=stdout.decode(errors="replace"),
            stderr=stderr.decode(errors="replace"),
        )

    async def exec(
        self, runtime: Runtime, argv: list[str], env: dict[str, str]
    ) -> RuntimeProcess:
        return await _prime_exec(
            self,
            self._ensure_client(),
            self.workspace_id,
            runtime,
            argv,
            env,
            label="scoped prime",
        )

    async def attach_exec(
        self, runtime: Runtime, state: dict[str, Any]
    ) -> RuntimeProcess:
        del runtime
        return await _prime_attach_exec(
            self,
            self._ensure_client(),
            self.workspace_id,
            state,
            label="scoped prime",
        )

    async def run_background(
        self, runtime: Runtime, argv: list[str], env: dict[str, str], log: str
    ) -> None:
        await _prime_run_background(
            self,
            self._ensure_client(),
            self.workspace_id,
            runtime,
            argv,
            env,
            log,
            label="scoped prime",
        )

    async def read(
        self, runtime: Runtime, path: str, max_bytes: int | None = None
    ) -> bytes:
        return await _prime_read(
            self, self._ensure_client(), self.workspace_id, runtime, path, max_bytes
        )

    async def write(self, runtime: Runtime, path: str, data: bytes) -> None:
        await _prime_write(
            self, self._ensure_client(), self.workspace_id, runtime, path, data
        )


async def mint_workspace_auth(backend: PrimeBackend) -> dict[str, Any]:
    """Mint a workspace-scoped gateway auth blob on the host using the host's Prime client."""
    if backend._client is None or backend.info.id is None:
        raise SandboxError("workspace Prime backend is not started")
    try:
        auth = await backend._client._auth_cache.get_or_refresh(backend.info.id)
    except Exception as e:
        raise SandboxError(
            f"failed to mint scoped workspace auth for {backend.info.id}: {e}"
        ) from e
    return {"sandbox_id": backend.info.id, **auth}
