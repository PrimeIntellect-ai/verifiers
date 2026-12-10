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

import httpx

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


def _enable_direct_lan_h2c_pooling() -> None:
    """Pool direct-LAN (`http://<id>.sandbox.internal:49983`) command streams over h2c.

    In `prime-sandboxes==0.5.24`, `_is_tls_gateway()` only matches `https://`, so
    plaintext LAN URLs bypass `_command_pool` and allocate a fresh `HTTPTransport`
    on every `open_process` call (plus drop keep-alive on `execute_command`), paying
    conduitd's connection-auth round trip on every shell call instead of once per
    pooled h2c connection.
    """
    try:
        from prime_sandboxes import _direct_lan
        from prime_sandboxes import sandbox as ps_sandbox
        from pyqwest import HTTPTransport, HTTPVersion
    except ImportError:
        return
    if getattr(ps_sandbox, "_vf_lan_h2c_patched", False):
        return
    orig_is_tls = getattr(ps_sandbox, "_is_tls_gateway", None)
    if orig_is_tls is None:
        return
    lan_suffix = getattr(_direct_lan, "LAN_SUFFIX", ".sandbox.internal")
    lan_keepalive = getattr(_direct_lan, "KEEPALIVE_EXPIRY_SECONDS", 300.0)

    def _is_pooled_gateway(base_url: str) -> bool:
        return orig_is_tls(base_url) or f"{lan_suffix}:" in base_url

    ps_sandbox._is_tls_gateway = _is_pooled_gateway  # type: ignore[attr-defined]
    ps_sandbox._vf_lan_h2c_patched = True  # type: ignore[attr-defined]

    orig_cmd_transport = getattr(ps_sandbox, "_command_transport", None)
    if orig_cmd_transport is not None:

        def _pooled_command_transport() -> Any:
            return HTTPTransport(
                tls_ca_cert=ps_sandbox._ca_bundle(),
                http_version=HTTPVersion.HTTP2,
                pool_idle_timeout=lan_keepalive,
            )

        ps_sandbox._command_transport = _pooled_command_transport  # type: ignore[attr-defined]


def build_scoped_sandbox_client(
    workspace_id: str,
    fetcher: AuthFetcher,
    *,
    initial_auth: dict[str, Any] | None = None,
    direct_lan: bool = True,
    max_connections: int = 128,
    max_keepalive_connections: int = 32,
) -> Any:
    """Create an `AsyncSandboxClient` restricted strictly to `workspace_id`.

    When `direct_lan=True` and `prime-sandboxes>=0.5.24` is installed, RPCs to a
    co-located workspace go directly over the rollout's private LAN on port 49983
    (`http://<workspace_id>.sandbox.internal:49983`) instead of hairpinning through
    the public gateway, falling back to the gateway automatically if LAN access fails.
    """
    import inspect

    from prime_sandboxes import AsyncSandboxClient

    extra_kwargs: dict[str, Any] = {}
    if (
        direct_lan
        and "direct_lan" in inspect.signature(AsyncSandboxClient.__init__).parameters
    ):
        extra_kwargs["direct_lan"] = True
        _enable_direct_lan_h2c_pooling()
    client = AsyncSandboxClient(
        api_key="scoped-unused",
        max_connections=max_connections,
        max_keepalive_connections=max_keepalive_connections,
        **extra_kwargs,
    )
    # Close the unused org-API httpx client and replace both API client and auth cache.
    old_api = client.client
    client.client = _DisabledAPIClient()  # type: ignore[assignment]
    client._auth_cache = _ScopedAuthCache(  # type: ignore[assignment]
        workspace_id, fetcher, initial=initial_auth
    )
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


class ScopedPrimeBackend(PrimeBackend):
    """Attach-only Prime runtime backend using a per-sandbox scoped gateway token.

    Runs inside the harness sandbox to drive the workspace VM's built-in `sandboxd`
    (process execution, streaming stdio, file read/write) without org credentials or a
    custom workspace daemon. Inherits `run`, `exec`, `attach_exec`, `run_background`,
    `read`, and `write` directly from `PrimeBackend`; lifecycle stays on the host.
    """

    SUPPORTS_MEMORY_SNAPSHOTS: ClassVar[bool] = False

    def __init__(
        self,
        workspace_id: str,
        *,
        workdir: str = "/app",
        user: str | None = None,
        fetcher: AuthFetcher,
        initial_auth: dict[str, Any] | None = None,
        direct_lan: bool = True,
        client: Any = None,
        name: str | None = None,
    ) -> None:
        # Bypass `PrimeBackend.__init__` so `ensure_prime_auth()` is not called inside
        # the harness sandbox (which has no `PRIME_API_KEY`).
        RuntimeBackend.__init__(self, name=name or f"scoped-{workspace_id}")
        self.workspace_id = workspace_id
        self.user = user
        self._workdir_override = workdir
        self.config = PrimeConfig(workdir=workdir)
        self.info = PrimeRuntimeInfo(**self.config.model_dump())
        self.info.id = workspace_id
        self._fetcher = fetcher
        self._initial_auth = dict(initial_auth) if initial_auth else None
        self._direct_lan = direct_lan
        self._client = client
        self.lan = None
        self._egress_enforced = False
        self._expose_network_id = None
        self._exposed_ports = []
        self._expose_lock = asyncio.Lock()
        self._awake = asyncio.Event()
        self._awake.set()
        self._snapshots = 0
        self._network_pauses = set()

    def direct_lan_active(self) -> bool:
        """Whether the scoped client is currently routing workspace RPCs over the LAN."""
        client = self._client
        routes = getattr(client, "_direct_lan", None) if client is not None else None
        ok = getattr(routes, "_ok", None)
        return bool(ok and self.workspace_id in ok)

    def _ensure_client(self) -> Any:
        if self._client is None:
            self._client = build_scoped_sandbox_client(
                self.workspace_id,
                self._fetcher,
                initial_auth=self._initial_auth,
                direct_lan=self._direct_lan,
            )
        return self._client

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

    async def start(self) -> None:
        self._ensure_client()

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
    return {"sandbox_id": backend.info.id, **auth}
