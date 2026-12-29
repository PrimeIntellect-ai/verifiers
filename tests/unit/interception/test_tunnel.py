"""A prime tunnel is kept serving by the SDK through the service's health route. A tunnel
that can never work again retires its server: the pools skip it, its rollouts that reach
it through a harness session move to a new tunnel, and the others fail."""

import asyncio
import logging
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest
from prime_tunnel import TunnelClient, TunnelGoneError, TunnelTimeoutError

from verifiers.v1.configs.interception import (
    InterceptionServerConfig,
    PrimeTunnelConfig,
    StaticInterceptionPoolConfig,
)
from verifiers.v1.errors import TunnelError
from verifiers.v1.interception.pool import (
    ElasticInterceptionPool,
    StaticInterceptionPool,
)
from verifiers.v1.interception.server import InterceptionServer
from verifiers.v1.interception.tunnel import prime
from verifiers.v1.interception.tunnel.base import HEALTH_PATH


class FakeClient:
    gone = False

    def __init__(self, local_port):
        self.health_paths = []
        self.stops = 0
        type(self).instance = self

    async def start(self):
        return "https://t.example/"

    async def keep_serving(self, health_path):
        self.health_paths.append(health_path)
        if self.gone:
            raise TunnelGoneError("inactive")
        await asyncio.Future()

    def sync_stop(self):
        self.stops += 1


@asynccontextmanager
async def unlimited():
    yield


@pytest.fixture
def tunnel(monkeypatch):
    monkeypatch.setattr(prime, "ensure_prime_auth", lambda: None)
    monkeypatch.setattr(prime, "tunnel_limiter", unlimited)
    monkeypatch.setattr("prime_tunnel.Tunnel", FakeClient)
    return prime.PrimeTunnel(PrimeTunnelConfig())


async def test_held_tunnel_is_kept_serving_and_stopped_on_exit(tunnel):
    async with tunnel.expose(1234) as url:
        assert url == "https://t.example"
        await asyncio.sleep(0)
        assert FakeClient.instance.health_paths == [HEALTH_PATH]
        assert FakeClient.instance.stops == 0
    assert FakeClient.instance.stops == 1


@pytest.fixture
def starts(tunnel, monkeypatch):
    """Make every start raise `starts.error`, and count them."""
    state = SimpleNamespace(count=0, error=None)

    async def start(self):
        state.count += 1
        raise state.error

    async def no_wait(_):
        pass

    monkeypatch.setattr(FakeClient, "start", start)
    monkeypatch.setattr(asyncio, "sleep", no_wait)
    return state


@pytest.mark.parametrize(
    "error, expected",
    [
        # The service may still create the tunnel, and nobody would know its ID.
        (httpx.ReadTimeout, 1),
        # The request never reached the service.
        (httpx.ConnectTimeout, 8),
    ],
)
async def test_create_request_is_retried_only_if_it_was_never_sent(
    tunnel, starts, error, expected
):
    def time_out(request):
        raise error("slow", request=request)

    sdk = TunnelClient(api_key="test")
    sdk._client = httpx.AsyncClient(transport=httpx.MockTransport(time_out))
    with pytest.raises(TunnelTimeoutError) as raised:
        await sdk.create_tunnel(local_port=1234)
    starts.error = raised.value

    with pytest.raises(TunnelError, match="Request timed out"):
        async with tunnel.expose(1234):
            pass
    assert starts.count == expected


async def test_frpc_that_was_slow_to_connect_is_retried(tunnel, starts):
    starts.error = TunnelTimeoutError("Tunnel connection timed out after 30.0s")
    with pytest.raises(TunnelError, match="connection timed out"):
        async with tunnel.expose(1234):
            pass
    assert starts.count == 8


async def test_gone_tunnel_reports_once_and_is_still_stopped_on_exit(
    tunnel, monkeypatch
):
    monkeypatch.setattr(FakeClient, "gone", True)
    reports = []
    tunnel.on_gone = lambda: reports.append(True)
    async with tunnel.expose(1234):
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert reports == [True]
    assert FakeClient.instance.stops == 1


async def test_sdk_restarts_reach_the_run_logs(caplog):
    with caplog.at_level(logging.WARNING, logger=prime.logger.name):
        logging.getLogger("prime_tunnel.tunnel").warning(
            "Tunnel %s: frpc restarted", "https://t"
        )
    assert "tunnel https://t: frpc restarted" in caplog.messages


async def test_server_answers_the_health_route_on_a_connection_it_closes():
    async with InterceptionServer() as server, httpx.AsyncClient() as client:
        response = await client.get(f"{server.base_url}{HEALTH_PATH}")
    assert response.status_code == 200
    assert response.headers["connection"] == "close"


def test_gone_tunnel_fails_the_servers_rollouts_and_refuses_new_ones():
    server = InterceptionServer()
    released = []
    session = SimpleNamespace(
        error=None, release=lambda: released.append(True), reroute=None
    )
    server.sessions["secret"] = session

    server._handle_tunnel_gone()

    assert isinstance(session.error, TunnelError)
    assert released == [True]
    with pytest.raises(TunnelError):
        server.register(SimpleNamespace())


class ReplacingTunnel:
    """Exposes the server at a new URL each time and records which URLs are open;
    `fail` makes the next expose fail."""

    def __init__(self) -> None:
        self.on_gone = None
        self.urls = iter(["https://first.example", "https://second.example"])
        self.fail = False
        self.open: list[str] = []

    @asynccontextmanager
    async def expose(self, port):
        if self.fail:
            raise TunnelError("no tunnel")
        url = next(self.urls)
        self.open.append(url)
        try:
            yield url
        finally:
            self.open.remove(url)


def movable_session(trace_id: str, moved: list) -> SimpleNamespace:
    async def reroute(url: str) -> None:
        moved.append((trace_id, url))

    session = SimpleNamespace(
        error=None, released=False, reroute=reroute, trace=SimpleNamespace(id=trace_id)
    )
    session.release = lambda: setattr(session, "released", True)
    return session


async def test_gone_tunnel_moves_movable_rollouts_to_a_new_tunnel():
    server = InterceptionServer()
    server.tunnel = ReplacingTunnel()
    server.base_url = await server._expose()
    moved: list = []
    movable = movable_session("movable", moved)
    stuck = SimpleNamespace(
        error=None, released=False, reroute=None, trace=SimpleNamespace(id="stuck")
    )
    stuck.release = lambda: setattr(stuck, "released", True)
    server.sessions.update(movable=movable, stuck=stuck)

    server._handle_tunnel_gone()
    await server._replacing

    assert moved == [("movable", "https://second.example")]
    assert server.base_url == "https://second.example"
    # The lost tunnel is closed, not held until the server stops.
    assert server.tunnel.open == ["https://second.example"]
    assert movable.error is None and not movable.released
    assert isinstance(stuck.error, TunnelError) and stuck.released
    # The server still takes no new rollouts; the pools retire it once these leave.
    assert not server.healthy
    await server.stop()


async def test_tunnel_lost_during_a_replacement_is_replaced_again():
    server = InterceptionServer()
    server.tunnel = ReplacingTunnel()
    server.tunnel.urls = iter(
        ["https://first.example", "https://second.example", "https://third.example"]
    )
    server.base_url = await server._expose()
    moved: list = []

    async def reroute(url: str) -> None:
        moved.append(url)
        if len(moved) == 1:
            # The new tunnel is lost while the rollouts are rerouted to it.
            server._handle_tunnel_gone()

    session = SimpleNamespace(
        error=None, released=False, reroute=reroute, trace=SimpleNamespace(id="m")
    )
    session.release = lambda: setattr(session, "released", True)
    server.sessions["m"] = session

    server._handle_tunnel_gone()
    await server._replacing

    assert moved == ["https://second.example", "https://third.example"]
    assert server.base_url == "https://third.example"
    assert server.tunnel.open == ["https://third.example"]
    assert session.error is None
    await server.stop()


async def test_failed_replacement_fails_the_movable_rollouts():
    server = InterceptionServer()
    server.tunnel = ReplacingTunnel()
    server.tunnel.fail = True
    moved: list = []
    movable = movable_session("movable", moved)
    server.sessions["movable"] = movable

    server._handle_tunnel_gone()
    await server._replacing

    assert moved == []
    assert isinstance(movable.error, TunnelError) and movable.released
    await server.stop()


async def test_elastic_pool_replaces_a_retired_server_and_frees_it():
    async with ElasticInterceptionPool() as pool:
        retired = await pool._warm_task
        health = f"{retired.base_url}{HEALTH_PATH}"
        retired._handle_tunnel_gone()

        replacement = await pool._server()

        assert replacement is not retired
        assert pool.servers == [replacement]
        async with httpx.AsyncClient() as client:
            with pytest.raises(httpx.ConnectError):
                await client.get(health)


async def test_elastic_pool_keeps_a_retired_server_until_its_rollouts_leave():
    async with ElasticInterceptionPool() as pool:
        retired = await pool._warm_task
        retired.sessions["secret"] = SimpleNamespace(
            error=None, release=lambda: None, reroute=None
        )
        retired._handle_tunnel_gone()

        replacement = await pool._server()
        assert pool.servers == [retired, replacement]

        retired.sessions.clear()
        assert await pool._server() is replacement
        assert pool.servers == [replacement]


async def test_cancelling_a_rollout_does_not_interrupt_freeing_a_retired_server():
    stopping = asyncio.Event()
    finish = asyncio.Event()
    stopped = []

    async def stop():
        stopping.set()
        await finish.wait()
        stopped.append(True)

    pool = ElasticInterceptionPool()
    pool.servers = [SimpleNamespace(healthy=False, load=0, stop=stop)]
    freeing = asyncio.create_task(pool._free_retired())
    await asyncio.wait_for(stopping.wait(), 1)

    freeing.cancel()
    await asyncio.sleep(0)
    finish.set()

    with pytest.raises(asyncio.CancelledError):
        await freeing
    assert stopped == [True]


async def test_static_pool_with_only_retired_servers_fails_the_rollout():
    pool = StaticInterceptionPool(
        StaticInterceptionPoolConfig(servers=[InterceptionServerConfig()])
    )
    pool.servers[0].healthy = False
    with pytest.raises(TunnelError):
        async with pool.acquire(SimpleNamespace()):
            pass
