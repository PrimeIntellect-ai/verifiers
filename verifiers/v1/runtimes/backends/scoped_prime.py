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
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any, ClassVar

from verifiers.v1.configs.runtime import PrimeConfig
from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes.backends.prime import PrimeBackend, PrimeRuntimeInfo
from verifiers.v1.runtimes.base import RuntimeBackend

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
        fetcher: AuthFetcher,
        initial: dict[str, Any],
    ) -> None:
        self.workspace_id = initial["sandbox_id"]
        self._fetcher = fetcher
        self._auth: dict[str, Any] | None = dict(initial)
        self._lock = asyncio.Lock()

    def _check_scope(self, sandbox_id: str) -> None:
        if sandbox_id != self.workspace_id:
            raise SandboxError(
                f"scoped workspace client refused access to sandbox {sandbox_id!r}"
            )

    async def get_or_refresh(self, sandbox_id: str) -> dict[str, Any]:
        self._check_scope(sandbox_id)
        async with self._lock:
            if not _is_fresh(self._auth):
                self._auth = await self._fetcher()
            assert self._auth is not None
            return dict(self._auth)

    async def set(self, sandbox_id: str, auth_info: dict[str, Any]) -> None:
        self._check_scope(sandbox_id)
        async with self._lock:
            self._auth = dict(auth_info)

    async def invalidate(self, sandbox_id: str) -> None:
        if sandbox_id == self.workspace_id:
            await self.clear()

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


class ScopedPrimeBackend(PrimeBackend):
    """Attach-only Prime runtime backend using a per-sandbox scoped gateway token.

    Runs inside the harness sandbox to drive the workspace VM's built-in `sandboxd`
    (process execution, streaming stdio, file read/write) without org credentials or a
    custom workspace daemon. Inherits `run`, `exec`, `run_background`, `read`, and
    `write` directly from `PrimeBackend`; lifecycle stays on the host.
    """

    SUPPORTS_MEMORY_SNAPSHOTS: ClassVar[bool] = False

    def __init__(
        self,
        *,
        initial_auth: dict[str, Any],
        workdir: str,
        fetcher: AuthFetcher,
        direct_lan: bool,
    ) -> None:
        # Skip PrimeBackend.__init__: the harness has no organization credentials.
        RuntimeBackend.__init__(self, name=f"scoped-{initial_auth['sandbox_id']}")
        self.user = None
        self.config = PrimeConfig(workdir=workdir)
        self.info = PrimeRuntimeInfo(**self.config.model_dump())
        self.restore_auth(initial_auth)
        self._fetcher = fetcher
        self._direct_lan = direct_lan
        self._client = None
        self._awake = asyncio.Event()
        self._awake.set()
        self._snapshots = 0

    def direct_lan_active(self) -> bool:
        """Whether the scoped client currently routes workspace RPCs over the LAN."""
        routes = getattr(self._client, "_direct_lan", None)
        return self.info.id in getattr(routes, "_ok", ())

    def _new_client(self) -> Any:
        from prime_sandboxes import AsyncSandboxClient

        client = AsyncSandboxClient(
            api_key="scoped-unused",
            max_connections=128,
            max_keepalive_connections=32,
            direct_lan=self._direct_lan,
        )
        if self._direct_lan:
            # Multiplex sandboxd command streams over one authorized h2c connection.
            client._plaintext_client = client._new_command_http_client()
        asyncio.create_task(client.client.aclose())
        client.client = _DisabledAPIClient()  # type: ignore[assignment]
        client._auth_cache = _ScopedAuthCache(  # type: ignore[assignment]
            self._fetcher, self._initial_auth
        )
        return client

    def pause(self) -> None:
        self._awake.clear()
        self._snapshots += 1

    def restore_auth(self, auth: dict[str, Any]) -> None:
        """Rebind to the restored VM before any detached streams reconnect."""
        self.info.id = auth["sandbox_id"]
        self._initial_auth = dict(auth)

    def resume(self) -> None:
        """Replace frozen transports once, including on a partial reattach retry."""
        if self._awake.is_set():
            return
        old_client, self._client = self._client, self._new_client()
        self._awake.set()
        if old_client is not None:
            asyncio.create_task(self._close_stale(old_client))

    @staticmethod
    async def _close_stale(client: Any) -> None:
        with contextlib.suppress(Exception):
            await asyncio.wait_for(client.aclose(), timeout=5.0)

    async def start(self) -> None:
        self._client = self._new_client()

    async def teardown(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            with contextlib.suppress(Exception):
                await client.aclose()

    def cleanup(self) -> None:
        return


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
    return {**auth, "sandbox_id": backend.info.id}
