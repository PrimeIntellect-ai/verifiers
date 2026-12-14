"""A Prime harness session survives a lost tunnel and reports its own failures."""

import asyncio
import os
from contextlib import asynccontextmanager

import pytest

import verifiers.v1 as vf
from verifiers.v1.harnesses.bash import BashHarnessConfig
from verifiers.v1.interception import InterceptionServer
from verifiers.v1.interception.launcher import HarnessSessionHandle
from verifiers.v1.utils.prime import load_prime_config

pytestmark = pytest.mark.skipif(
    not (os.environ.get("PRIME_API_KEY") or load_prime_config().get("api_key")),
    reason="needs Prime credentials",
)


@asynccontextmanager
async def held_rollout(models):
    """Hold the second model call while the test interrupts the connection."""
    models.scripts["scripted"] = [
        ("bash", {"command": "echo before-the-tunnel-loss > /tmp/note"}),
        ("bash", {"command": "cat /tmp/note"}),
    ]
    models.hold("scripted", 2)
    async with InterceptionServer(requires_tunnel=True) as server, asyncio.timeout(600):
        agent = vf.make_agent(
            vf.AgentConfig(
                harness=BashHarnessConfig(id="bash"),
                runtime=vf.PrimeConfig(image="python:3.11-slim", labels=["vf-ci"]),
                model="scripted",
                client=vf.EvalClientConfig(**models.client),
            ),
            interception=server,
        )
        run = asyncio.create_task(agent.run(vf.Task(vf.TaskData(idx=0, prompt="Go."))))
        held = asyncio.create_task(models.held("scripted", 2))
        try:
            await asyncio.wait([run, held], return_when=asyncio.FIRST_COMPLETED)
            assert not run.done(), run.result().errors
            yield run, server
        finally:
            models.release()
            held.cancel()
            run.cancel()
            await asyncio.gather(run, held, return_exceptions=True)


@pytest.fixture
def drop_tunnel(monkeypatch):
    """Drop only the frpc connection and registration opened by this test."""
    from prime_tunnel import Tunnel, TunnelClient

    tunnels = {}
    start = Tunnel.start

    async def track(self):
        url = await start(self)
        tunnels[str(url).rstrip("/")] = self
        return url

    monkeypatch.setattr(Tunnel, "start", track)

    async def drop(server):
        tunnel = tunnels[server.base_url]
        async with TunnelClient() as api:
            assert await api.delete_tunnel(tunnel.tunnel_id)
        # A deleted registration keeps serving until the existing connection ends.
        tunnel._process.kill()

    return drop


async def test_rollout_survives_a_replaced_tunnel(models, drop_tunnel):
    async with held_rollout(models) as (run, server):
        first_url = server.base_url
        await drop_tunnel(server)
        async with asyncio.timeout(180):
            while server.base_url == first_url:
                await asyncio.sleep(1)
        models.release()
        trace = await run

    assert server.base_url != first_url
    assert trace.ok, [error.message for error in trace.errors]
    assert trace.errors == []
    tool_results = [str(m.content) for m in trace.messages if m.role == "tool"]
    assert tool_results[-1].strip() == "before-the-tunnel-loss"
    assert models.calls["scripted", 2] == 1
    assert len(trace.branches) == 1


async def test_a_dead_relay_is_named_in_the_trace(models, monkeypatch):
    handles: list[HarnessSessionHandle] = []
    start = HarnessSessionHandle.start

    async def recording(self, **kwargs):
        handles.append(self)
        return await start(self, **kwargs)

    monkeypatch.setattr(HarnessSessionHandle, "start", recording)
    async with held_rollout(models) as (run, _):
        (handle,) = handles
        await handle.runtime.run(
            ["sh", "-c", f'kill -9 "$(cat {handle.pid_path})"'], {}
        )
        trace = await run

    assert not trace.ok
    assert [error.type for error in trace.errors] == ["RelayError"]
    assert "the harness session server exited" in trace.errors[0].message
