"""Unit tests for interception, runtime, and telemetry security hardening."""

from __future__ import annotations

import asyncio
import contextlib
import sys
from itertools import pairwise
from types import SimpleNamespace
from typing import Any

import aiohttp
import httpx
import pytest
from aiohttp import web

import verifiers.v1 as vf
import verifiers.v1.interception.server as server_module
from verifiers.v1.clients import EvalClientConfig
from verifiers.v1.configs.runtime import DockerConfig, NetworkPolicyConfig, PrimeConfig
from verifiers.v1.errors import SandboxError
from verifiers.v1.interception import InterceptionServer
from verifiers.v1.runtimes.backends import docker as docker_module
from verifiers.v1.runtimes.backends import prime as prime_module
from verifiers.v1.runtimes.backends.docker import DockerBackend
from verifiers.v1.runtimes.backends.prime import PrimeBackend
from verifiers.v1.runtimes.egress import EgressProxy, NetworkPolicy
from verifiers.v1.session import ModelContext, ModelRoute, RolloutSession
from verifiers.v1.trace import (
    MAX_SECURITY_EVENTS,
    SECURITY_EVENT_COUNTS_KEY,
    SECURITY_EVENTS_KEY,
    record_security_event,
)


def _trace() -> vf.Trace:
    return vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="hello")),
    )


def _session(
    base_url: str,
    *,
    network_policy: NetworkPolicyConfig | None = None,
) -> RolloutSession:
    return RolloutSession(
        ModelRoute(
            ModelContext(model="test-model", client=EvalClientConfig(base_url=base_url))
        ),
        _trace(),
        network_policy=network_policy or NetworkPolicyConfig(),
    )


async def test_models_endpoint_caches_single_flight_and_rate_limits(
    monkeypatch,
) -> None:
    calls = 0
    started = asyncio.Event()
    release = asyncio.Event()

    async def handle_models(request: web.Request) -> web.Response:
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return web.json_response({"data": [{"id": "test-model"}]})

    app = web.Application()
    app.router.add_get("/v1/models", handle_models)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    upstream_url = f"http://127.0.0.1:{port}/v1"

    monkeypatch.setattr(server_module, "MAX_MODELS_REQUESTS_PER_SESSION", 3)
    try:
        async with InterceptionServer() as server:
            session_a = _session(upstream_url)
            session_b = _session(upstream_url)
            secret_a, state_a = server.register(session_a)
            secret_b, state_b = server.register(session_b)
            try:
                async with aiohttp.ClientSession() as http:
                    # Two concurrent cold requests coalesce into one upstream call.
                    req1 = asyncio.create_task(
                        http.get(
                            f"{server.base_url}/v1/models",
                            headers={"Authorization": f"Bearer {secret_a}"},
                        )
                    )
                    await started.wait()
                    req2 = asyncio.create_task(
                        http.get(
                            f"{server.base_url}/v1/models",
                            headers={"Authorization": f"Bearer {secret_b}"},
                        )
                    )
                    await asyncio.sleep(0.02)
                    release.set()
                    resp1, resp2 = await asyncio.gather(req1, req2)
                    assert resp1.status == 200
                    assert resp2.status == 200
                    assert calls == 1

                    # Subsequent calls hit the cache until per-session cap triggers 429.
                    for expected_status in (200, 200, 429):
                        async with http.get(
                            f"{server.base_url}/v1/models",
                            headers={"Authorization": f"Bearer {secret_a}"},
                        ) as resp:
                            assert resp.status == expected_status
                    assert calls == 1
                    assert session_a.trace.info[SECURITY_EVENT_COUNTS_KEY] == {
                        "models_rate_limited": 1
                    }
                    assert session_b.trace.info == {}
            finally:
                server.unregister(secret_a, state_a)
                server.unregister(secret_b, state_b)
    finally:
        await runner.cleanup()


async def test_aux_endpoint_allowlists_headers_and_enforces_quotas(monkeypatch) -> None:
    seen_headers: list[dict[str, str]] = []
    started = asyncio.Event()
    release = asyncio.Event()

    async def handle_count_tokens(request: web.Request) -> web.Response:
        seen_headers.append({k.lower(): v for k, v in request.headers.items()})
        started.set()
        await release.wait()
        return web.json_response({"input_tokens": 42})

    app = web.Application()
    app.router.add_post("/v1/messages/count_tokens", handle_count_tokens)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    upstream_url = f"http://127.0.0.1:{port}"

    monkeypatch.setattr(server_module, "MAX_AUX_IN_FLIGHT_PER_SESSION", 1)
    monkeypatch.setattr(server_module, "MAX_AUX_REQUESTS_PER_SESSION", 2)
    try:
        async with InterceptionServer() as server:
            session = _session(upstream_url)
            secret, state = server.register(session)
            try:
                async with aiohttp.ClientSession() as http:
                    headers = {
                        "x-api-key": secret,
                        "anthropic-beta": "token-counting-2024-11-01",
                        "anthropic-version": "2023-06-01",
                        "X-Forwarded-For": "10.0.0.1",
                        "X-Smuggled-Header": "evil",
                        "Cookie": "session=stolen",
                    }
                    payload = {
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "hi"}],
                    }
                    in_flight = asyncio.create_task(
                        http.post(
                            f"{server.base_url}/v1/messages/count_tokens",
                            json=payload,
                            headers=headers,
                        )
                    )
                    await started.wait()
                    # Concurrent request hits MAX_AUX_IN_FLIGHT_PER_SESSION.
                    async with http.post(
                        f"{server.base_url}/v1/messages/count_tokens",
                        json=payload,
                        headers=headers,
                    ) as blocked:
                        assert blocked.status == 429
                    release.set()
                    first = await in_flight
                    assert first.status == 200
                    assert await first.json() == {"input_tokens": 42}

                    # Second succeeds; third hits MAX_AUX_REQUESTS_PER_SESSION.
                    async with http.post(
                        f"{server.base_url}/v1/messages/count_tokens",
                        json=payload,
                        headers=headers,
                    ) as second:
                        assert second.status == 200
                    async with http.post(
                        f"{server.base_url}/v1/messages/count_tokens",
                        json=payload,
                        headers=headers,
                    ) as third:
                        assert third.status == 429

                    assert len(seen_headers) == 2
                    for forwarded in seen_headers:
                        assert (
                            forwarded.get("anthropic-beta")
                            == "token-counting-2024-11-01"
                        )
                        assert "x-forwarded-for" not in forwarded
                        assert "x-smuggled-header" not in forwarded
                        assert "cookie" not in forwarded
                    assert session.trace.info[SECURITY_EVENT_COUNTS_KEY] == {
                        "aux_rate_limited": 2
                    }
            finally:
                server.unregister(secret, state)
    finally:
        await runner.cleanup()


async def test_mcp_proxy_enforces_in_flight_limit(monkeypatch) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def handle_mcp_backend(request: web.Request) -> web.Response:
        started.set()
        await release.wait()
        return web.json_response({"ok": True})

    app = web.Application()
    app.router.add_post("/mcp", handle_mcp_backend)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]

    monkeypatch.setattr(server_module, "MAX_MCP_IN_FLIGHT_PER_ROUTE", 1)
    try:
        async with InterceptionServer() as server:
            session = _session("http://127.0.0.1:9999/v1")
            secret, state = server.register(session)
            try:
                async with (
                    server.proxy_mcp(
                        secret, f"http://127.0.0.1:{port}/mcp"
                    ) as proxy_url,
                    aiohttp.ClientSession() as http,
                ):
                    # Verify MCP client uses a finite pool timeout and uncapped connections
                    # (concurrency is already capped by handle_mcp).
                    (route,) = server.mcp_routes.values()
                    assert route.client.timeout.pool == 5.0
                    assert route.client.timeout.connect == 5.0
                    assert route.client.timeout.read is None
                    assert isinstance(route.client._transport, httpx.AsyncHTTPTransport)
                    assert route.client._transport._pool._max_connections == sys.maxsize
                    first = asyncio.create_task(http.post(proxy_url, json={}))
                    await started.wait()
                    async with http.post(proxy_url, json={}) as second:
                        assert second.status == 429
                    release.set()
                    resp = await first
                    assert resp.status == 200
                    assert session.trace.info[SECURITY_EVENT_COUNTS_KEY] == {
                        "mcp_rate_limited": 1
                    }
            finally:
                server.unregister(secret, state)
    finally:
        await runner.cleanup()


async def test_egress_proxy_records_blocked_events() -> None:
    proxy = EgressProxy(NetworkPolicy(NetworkPolicyConfig(allow=["pypi.org"]), []))
    await proxy.start("127.0.0.1")
    try:
        reader, writer = await asyncio.open_connection("127.0.0.1", proxy.port)
        writer.write(
            b"GET http://example.com/ HTTP/1.1\r\nHost: example.com\r\nConnection: close\r\n\r\n"
        )
        await writer.drain()
        response = await reader.read()
        writer.close()
        await writer.wait_closed()
        assert response.startswith(b"HTTP/1.1 403 Forbidden")

        events = proxy.drain_security_events()
        assert proxy.blocked_count == 1
        assert len(events) == 1
        assert events[0]["kind"] == "egress_blocked"
        assert events[0]["host"] == "example.com"
        assert events[0]["reason"] == "policy"
        # Draining clears the buffer.
        assert proxy.drain_security_events() == []
    finally:
        await proxy.stop()


async def test_docker_backend_applies_unconditional_hardening_flags(
    monkeypatch,
) -> None:
    captured_commands: list[tuple[str, ...]] = []

    async def fake_cli(*args: str, **kwargs: Any) -> SimpleNamespace:
        captured_commands.append(args)
        if args[:2] == ("docker", "version"):
            return SimpleNamespace(exit_code=0, stdout="27.0.0", stderr="")
        if args[:2] == ("docker", "run"):
            return SimpleNamespace(exit_code=0, stdout="abcdef1234567890\n", stderr="")
        if args[:2] == ("docker", "inspect"):
            return SimpleNamespace(
                exit_code=0,
                stdout='{"Env": [], "WorkingDir": "/app", "User": "0"}',
                stderr="",
            )
        if args[:2] == ("docker", "exec"):
            return SimpleNamespace(exit_code=0, stdout="", stderr="")
        if args[:2] == ("docker", "port"):
            return SimpleNamespace(exit_code=0, stdout="127.0.0.1:41234\n", stderr="")
        return SimpleNamespace(exit_code=0, stdout="", stderr="")

    async def noop(*args: Any, **kwargs: Any) -> None:
        return None

    monkeypatch.setattr(docker_module, "cli", fake_cli)
    monkeypatch.setattr(docker_module, "validate_runtime_mounts", noop)
    monkeypatch.setattr(DockerBackend, "_start_proxy", noop)

    # Unrestricted DockerConfig still gets baseline caps, no-new-privileges, pids-limit, and oci_runtime.
    backend = DockerBackend(DockerConfig(oci_runtime="kata-runtime", pids_limit=512))
    await backend.start()
    run_cmd = next(cmd for cmd in captured_commands if cmd[:2] == ("docker", "run"))
    run_pairs = list(pairwise(run_cmd))
    assert ("--security-opt", "no-new-privileges") in run_pairs
    assert ("--cap-drop", "NET_ADMIN") in run_pairs
    assert ("--cap-drop", "NET_RAW") in run_pairs
    assert ("--cap-drop", "MKNOD") in run_pairs
    assert ("--pids-limit", "512") in run_pairs
    assert ("--runtime", "kata-runtime") in run_pairs
    assert "net.ipv6.conf.all.disable_ipv6=1" not in run_cmd

    # Restricted DockerConfig additionally disables IPv6; pids_limit=None omits --pids-limit.
    captured_commands.clear()
    monkeypatch.setattr(docker_module, "_ensure_network_image", noop)
    restricted = DockerBackend(DockerConfig(allow=[], pids_limit=None))
    await restricted.start()
    restricted_cmd = next(
        cmd for cmd in captured_commands if cmd[:2] == ("docker", "run")
    )
    assert ("--sysctl", "net.ipv6.conf.all.disable_ipv6=1") in list(
        pairwise(restricted_cmd)
    )
    assert "--pids-limit" not in restricted_cmd

    # Linux + runsc fails closed for both restricted and unrestricted containers because
    # both call _container_listener() and gVisor's loopback cannot share that socket.
    monkeypatch.setattr(docker_module, "_LINUX", True)
    with pytest.raises(SandboxError, match="oci_runtime='runsc'"):
        await DockerBackend(DockerConfig(allow=[], oci_runtime="runsc")).start()
    with pytest.raises(SandboxError, match="oci_runtime='runsc'"):
        await DockerBackend(DockerConfig(oci_runtime="runsc")).start()


def test_prime_boot_offline_validation_and_request(monkeypatch) -> None:
    with pytest.raises(ValueError, match="boot_offline requires a restricted"):
        PrimeConfig(boot_offline=True)

    monkeypatch.setattr(prime_module, "ensure_prime_auth", lambda: None)
    backend = PrimeBackend(PrimeConfig(allow=[], boot_offline=True))
    assert backend.boot_offline is True
    req = backend._create_request("vf-test")
    assert req.network_allowlist == []


async def test_prime_prepare_execution_rejects_policy_mismatch(monkeypatch) -> None:
    class MismatchedClient:
        async def set_network(self, sandbox_id: str, **policy: Any) -> Any:
            # Pretend the platform reported applied=True with an open policy instead.
            return SimpleNamespace(
                applied=True,
                policy=SimpleNamespace(allowlist=None, denylist=[], rules=None),
            )

        async def get_network(self, sandbox_id: str) -> Any:
            return SimpleNamespace(
                applied=True,
                policy=SimpleNamespace(allowlist=None, denylist=[], rules=None),
            )

    monkeypatch.setattr(prime_module, "ensure_prime_auth", lambda: None)
    backend = PrimeBackend(PrimeConfig(allow=["pypi.org"]))
    backend._client = MismatchedClient()
    backend.info.id = "sb-1"

    with pytest.raises(SandboxError, match="prime egress policy mismatch"):
        await backend.prepare_execution(["https://tunnel.example/v1"])


def test_record_security_event_caps_details_but_keeps_exact_counts() -> None:
    trace = _trace()
    assert trace.info == {}
    for idx in range(MAX_SECURITY_EVENTS + 10):
        record_security_event(trace, "egress_blocked", idx=idx)
    assert trace.info[SECURITY_EVENT_COUNTS_KEY] == {
        "egress_blocked": MAX_SECURITY_EVENTS + 10
    }
    assert len(trace.info[SECURITY_EVENTS_KEY]) == MAX_SECURITY_EVENTS


def test_prime_egress_policy_matches_canonical_cidr() -> None:
    # Prime platform returns host IPs in canonical /32 (or /128) CIDR form.
    policy = SimpleNamespace(
        allowlist=["127.0.0.1/32", "PYPI.ORG", "::1/128"],
        denylist=None,
    )
    assert prime_module._egress_policy_matches(
        policy, {"allow": ["127.0.0.1", "pypi.org.", "::1"]}
    )
    deny_policy = SimpleNamespace(
        allowlist=None,
        denylist=["169.254.169.254/32"],
    )
    assert prime_module._egress_policy_matches(
        deny_policy, {"deny": ["169.254.169.254"]}
    )


def test_prime_boot_offline_composes_with_unrestricted_task_network() -> None:
    cfg = PrimeConfig(allow=[], boot_offline=True)
    composed = cfg.with_task_network_policy(NetworkPolicyConfig(allow=["*"]))
    assert composed.allow == []
    assert composed.boot_offline is True


async def test_models_endpoint_coalesces_concurrent_failures_and_isolates_cookies() -> (
    None
):
    calls = 0
    seen_cookies: list[str | None] = []
    release = asyncio.Event()

    async def models_handler(request: web.Request) -> web.Response:
        nonlocal calls
        calls += 1
        seen_cookies.append(request.headers.get("Cookie"))
        if calls == 1:
            await release.wait()
            return web.Response(status=503, text="upstream down")
        return web.json_response(
            {"data": [{"id": "m"}]},
            headers={"Set-Cookie": "session=secret-cookie; Path=/"},
        )

    app = web.Application()
    app.router.add_get("/v1/models", models_handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        async with InterceptionServer() as server:
            s1 = _session(f"http://127.0.0.1:{port}/v1")
            s2 = _session(f"http://127.0.0.1:{port}/v1")
            sec1, st1 = server.register(s1)
            sec2, st2 = server.register(s2)
            try:
                async with aiohttp.ClientSession() as http:
                    # Two concurrent requests share one failing upstream call.
                    t1 = asyncio.create_task(
                        http.get(
                            f"{server.base_url}/v1/models",
                            headers={"Authorization": f"Bearer {sec1}"},
                        )
                    )
                    t2 = asyncio.create_task(
                        http.get(
                            f"{server.base_url}/v1/models",
                            headers={"Authorization": f"Bearer {sec2}"},
                        )
                    )
                    while calls < 1:
                        await asyncio.sleep(0.01)
                    await asyncio.sleep(0.02)
                    release.set()
                    r1, r2 = await asyncio.gather(t1, t2)
                    assert r1.status == 503
                    assert r2.status == 503
                    assert calls == 1

                    # Subsequent request to a different endpoint config never replays cookies.
                    s3 = _session(f"http://localhost:{port}/v1")
                    sec3, st3 = server.register(s3)
                    try:
                        async with http.get(
                            f"{server.base_url}/v1/models",
                            headers={"Authorization": f"Bearer {sec1}"},
                        ) as ok1:
                            assert ok1.status == 200
                        async with http.get(
                            f"{server.base_url}/v1/models",
                            headers={"Authorization": f"Bearer {sec3}"},
                        ) as ok2:
                            assert ok2.status == 200
                    finally:
                        server.unregister(sec3, st3)
                assert all(cookie is None for cookie in seen_cookies)
            finally:
                server.unregister(sec1, st1)
                server.unregister(sec2, st2)
    finally:
        await runner.cleanup()


def test_egress_proxy_drain_preserves_overflow_counts() -> None:
    proxy = EgressProxy(NetworkPolicy(NetworkPolicyConfig(allow=["pypi.org"]), []))
    total = MAX_SECURITY_EVENTS + 42
    for idx in range(total):
        proxy._record_blocked(
            method="GET",
            scheme="http",
            host=f"evil-{idx}.example",
            port=80,
            reason="policy",
        )
    events = proxy.drain_security_events()
    trace = _trace()
    for event in events:
        kind = str(event.get("kind", "security_event"))
        count = int(event.get("_count", 1))
        details = {k: v for k, v in event.items() if k not in ("kind", "_count")}
        record_security_event(trace, kind, count=count, **details)
    assert trace.info[SECURITY_EVENT_COUNTS_KEY] == {"egress_blocked": total}
    assert len(trace.info[SECURITY_EVENTS_KEY]) == MAX_SECURITY_EVENTS
    assert proxy.drain_security_events() == []


async def test_models_single_flight_survives_leader_cancel_and_setup_error(
    monkeypatch,
) -> None:
    calls = 0
    started = asyncio.Event()
    release = asyncio.Event()

    async def models_handler(request: web.Request) -> web.Response:
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return web.json_response({"data": [{"id": "shared-model"}]})

    app = web.Application()
    app.router.add_get("/v1/models", models_handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        async with InterceptionServer() as server:
            s1 = _session(f"http://127.0.0.1:{port}/v1")
            s2 = _session(f"http://127.0.0.1:{port}/v1")
            sec1, st1 = server.register(s1)
            sec2, st2 = server.register(s2)
            try:
                async with aiohttp.ClientSession() as http:
                    # Leader starts the single-flight fetch, waiter coalesces onto it,
                    # then the leader session is released (cancelling its handler).
                    # The waiter MUST still receive 200 without re-fetching.
                    leader = asyncio.create_task(
                        http.get(
                            f"{server.base_url}/v1/models",
                            headers={"Authorization": f"Bearer {sec1}"},
                        )
                    )
                    await started.wait()
                    waiter = asyncio.create_task(
                        http.get(
                            f"{server.base_url}/v1/models",
                            headers={"Authorization": f"Bearer {sec2}"},
                        )
                    )
                    await asyncio.sleep(0.02)
                    s1.release()
                    await asyncio.sleep(0.02)
                    release.set()
                    waiter_resp = await asyncio.wait_for(waiter, timeout=5.0)
                    assert waiter_resp.status == 200
                    assert await waiter_resp.json() == {
                        "data": [{"id": "shared-model"}]
                    }
                    assert calls == 1
                    assert server._models_inflight == {}
                    with contextlib.suppress(Exception):
                        await asyncio.wait_for(leader, timeout=5.0)

                    # Setup failure (e.g. resolve_headers raising) cleans up _models_inflight
                    # so later requests do not hang forever.
                    s3 = _session(f"http://localhost:{port}/v1")
                    sec3, st3 = server.register(s3)
                    try:
                        real_resolve = server_module.resolve_headers
                        fail_once = True

                        def flaky_resolve(cfg):
                            nonlocal fail_once
                            if fail_once:
                                fail_once = False
                                raise RuntimeError("bad header config")
                            return real_resolve(cfg)

                        monkeypatch.setattr(
                            server_module, "resolve_headers", flaky_resolve
                        )
                        async with http.get(
                            f"{server.base_url}/v1/models",
                            headers={"Authorization": f"Bearer {sec3}"},
                        ) as failed:
                            assert failed.status == 500
                        assert server._models_inflight == {}

                        async with http.get(
                            f"{server.base_url}/v1/models",
                            headers={"Authorization": f"Bearer {sec3}"},
                        ) as recovered:
                            assert recovered.status == 200
                    finally:
                        server.unregister(sec3, st3)
            finally:
                server.unregister(sec1, st1)
                server.unregister(sec2, st2)
    finally:
        await runner.cleanup()


async def test_private_network_preserves_member_boot_offline(monkeypatch) -> None:
    from verifiers.v1.runtimes import private_network as pn_module

    monkeypatch.setattr(prime_module, "ensure_prime_auth", lambda: None)

    class _FakeNetwork:
        id = "lan-1"

    class _FakeClient:
        async def create_lan_network(self, name, rules):
            return _FakeNetwork()

        async def delete_lan_network(self, network_id):
            return None

    @contextlib.asynccontextmanager
    async def fake_leased_client():
        yield _FakeClient()

    monkeypatch.setattr(pn_module, "leased_client", fake_leased_client)
    monkeypatch.setattr(pn_module, "_can_gang", lambda backends: False)

    started: list[PrimeBackend] = []

    async def fake_start(self: PrimeBackend) -> None:
        started.append(self)

    async def fake_stop(self: PrimeBackend) -> None:
        return None

    monkeypatch.setattr(PrimeBackend, "start", fake_start)
    monkeypatch.setattr(PrimeBackend, "stop", fake_stop)

    workspace = PrimeBackend(PrimeConfig(allow=[], boot_offline=True), name="ws")
    members = {
        "prebaked": PrimeConfig(allow=[], boot_offline=True),
        "online": PrimeConfig(allow=["pypi.org"]),
        "internal_svc": PrimeConfig(allow=[]),
    }

    async with pn_module.private_network(
        workspace,
        members,
        workspace.start,
        boot_offline={"internal_svc"},
    ) as backends:
        for key, expected in (
            ("prebaked", True),
            ("online", False),
            ("internal_svc", True),
        ):
            backend = backends[key]
            assert isinstance(backend, PrimeBackend)
            assert backend.boot_offline is expected
