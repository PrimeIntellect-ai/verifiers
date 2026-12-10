"""Unit tests for the slimmed split harness session, gateway, and host interception stack."""

from __future__ import annotations

import subprocess
import sys

import aiohttp

import verifiers.v1 as vf
from verifiers.v1.clients import EvalClientConfig
from verifiers.v1.interception import InterceptionServer
from verifiers.v1.interception.harness_session import (
    GatewayClient,
    HarnessSessionServer,
)
from verifiers.v1.interception.launcher import (
    _DIRECT_LAN_CHECK,
    _SESSION_IMPORT_CHECK,
)
from verifiers.v1.session import ModelContext, ModelRoute, RolloutSession
from verifiers.v1.state import State


class _CustomState(State):
    count: int = 0


def test_launcher_probe_uses_find_spec_without_importing_heavy_packages() -> None:
    """`_SESSION_IMPORT_CHECK` and `_DIRECT_LAN_CHECK` must verify availability via
    `importlib.util.find_spec` without importing heavy modules like `anthropic`,
    `openai`, `numpy`, or `renderers`."""
    check = (
        f"import sys\n{_SESSION_IMPORT_CHECK}\n{_DIRECT_LAN_CHECK}\n"
        "for heavy in ('anthropic', 'numpy', 'openai', 'renderers'):\n"
        "    assert heavy not in sys.modules, f'{heavy} was imported'\n"
    )
    probe = "import importlib.util as u; print(all(u.find_spec(m) is not None for m in ('aiohttp','anthropic','fuse','httpx','loguru','numpy','openai','orjson','prime_sandboxes','pydantic','pydantic_config','renderers','tomli_w')))"
    has_all = (
        subprocess.run(
            [sys.executable, "-c", probe],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        == "True"
    )
    if not has_all:
        # Stub `fuse` if fusepy is absent in the host test env while checking the rest.
        check = (
            "import sys, types; sys.modules.setdefault('fuse', types.ModuleType('fuse')); import importlib.machinery as m; sys.modules['fuse'].__spec__ = m.ModuleSpec('fuse', None)\n"
            + check
        )
    subprocess.run([sys.executable, "-c", check], check=True)


async def test_host_interception_rejects_removed_workspace_fs_route_and_header() -> (
    None
):
    """Host `InterceptionServer` no longer serves `/workspace-fs`, and `RolloutSession`
    holds no host-side `workspace_fs` attribute."""
    async with InterceptionServer() as server:
        trace = vf.Trace(
            agent=vf.AgentInfo(config=vf.AgentConfig()),
            task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="x")),
        )
        session = RolloutSession(
            ModelRoute(
                ModelContext(
                    model="scripted",
                    client=EvalClientConfig(base_url="http://127.0.0.1:9/v1"),
                )
            ),
            trace,
        )
        assert not hasattr(session, "workspace_fs")
        model_secret, _ = server.register(session)
        try:
            async with (
                aiohttp.ClientSession() as http,
                http.post(
                    f"{server.base_url}/workspace-fs",
                    json={"op": "stat", "path": ""},
                    headers={"Authorization": f"Bearer {model_secret}"},
                ) as resp,
            ):
                assert resp.status == 404
        finally:
            server.unregister(model_secret, _)


async def test_harness_session_server_owns_workspace_fs_and_tracks_hook_state_dirty(
    tmp_path,
) -> None:
    """`HarnessSessionServer` serves `/workspace-fs` from `self.workspace_fs`, does not
    expose `/state`, and tracks hook mutations to `trace.state` across quiesce/finalize."""

    class FakeFS:
        def __init__(self) -> None:
            self.closed = 0

        async def call(self, op: str, path: str = "", **kwargs):
            return {"op": op, "path": path, "extra": kwargs}

        async def close_reader(self) -> None:
            self.closed += 1

    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="x")),
        state=_CustomState(count=1),
    )
    session = RolloutSession(
        ModelRoute(
            ModelContext(
                model="scripted",
                client=EvalClientConfig(base_url="http://127.0.0.1:9/v1"),
            )
        ),
        trace,
        workspace_root="/workspace",
    )
    gw = GatewayClient("http://127.0.0.1:9", "gw-token")
    fs = FakeFS()
    sock_path = str(tmp_path / "control.sock")
    server = HarnessSessionServer(
        session,
        box_secret="box-secret",
        gateway=gw,
        control_socket_path=sock_path,
        workspace_fs=fs,
    )
    base_url = await server.start()
    try:
        headers = {"Authorization": "Bearer box-secret"}
        async with aiohttp.ClientSession() as http:
            async with http.post(
                f"{base_url}/workspace-fs",
                json={"op": "stat", "path": "foo.txt"},
                headers=headers,
            ) as resp:
                assert resp.status == 200
                data = await resp.json()
                assert data["ok"] is True and data["path"] == "foo.txt"

            async with http.get(f"{base_url}/state", headers=headers) as resp:
                assert resp.status == 404

        connector = aiohttp.UnixConnector(path=sock_path)
        async with aiohttp.ClientSession(connector=connector) as ctrl:
            # Unmodified state -> state_dirty is False
            async with ctrl.post("http://localhost/quiesce", json={}) as resp:
                q1 = await resp.json()
                assert q1["state_dirty"] is False
                assert q1["state"]["count"] == 1
            assert fs.closed == 1
            await ctrl.post("http://localhost/resume", json={})

            # Hook mutates session.trace.state -> state_dirty becomes True once, then resets
            assert isinstance(session.trace.state, _CustomState)
            session.trace.state.count = 42
            async with ctrl.post("http://localhost/quiesce", json={}) as resp:
                q2 = await resp.json()
                assert q2["state_dirty"] is True
                assert q2["state"]["count"] == 42
            await ctrl.post("http://localhost/resume", json={})

            # Finalize with no further mutation -> state_dirty is False
            async with ctrl.post("http://localhost/finalize", json={}) as resp:
                fin = await resp.json()
                assert fin["state_dirty"] is False
                assert fin["state"]["count"] == 42
    finally:
        await server.stop()
