import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
from types import SimpleNamespace

import pytest

import verifiers.v1 as vf
from verifiers.v1.errors import SandboxError, ToolsetError
from verifiers.v1.interception import Slot
from verifiers.v1.mcp import launch
from verifiers.v1.runtimes import (
    DockerBackend,
    DockerConfig,
    PrimeBackend,
    PrimeConfig,
    private_network,
)
from verifiers.v1.runtimes.backends import prime
from verifiers.v1.runtimes.strategies import (
    _ContainerDeployment,
    _DirectDeployment,
    _PrivateNetworkDeployment,
)

ATLAS = PrimeConfig(image="atlas:1", cpu=4, memory=10)  # open egress by default
FORTH = PrimeConfig(image="forth:1", allow=[])


def toolset(name, **config):
    return SimpleNamespace(server_name=name, config=vf.ToolsetConfig(**config))


def test_tool_servers_on_prime_runtimes_beside_a_prime_workspace_get_vms():
    toolsets = [
        toolset("atlas", runtime=ATLAS),
        toolset("search"),  # the evaluator
        toolset("remote", url="https://tools.example/mcp"),
        toolset("gym", service="tools"),  # a named task service
        toolset("local", runtime=DockerConfig()),  # a published port
    ]
    vms = private_network.tool_vms
    assert vms(toolsets, PrimeConfig(), borrowed=False) == {"atlas": ATLAS}
    # A task-scoped remote server requires an owned Prime workspace.
    for workspace, borrowed in [
        (DockerConfig(), False),
        (PrimeConfig(), True),
    ]:
        assert vms(toolsets, workspace, borrowed=borrowed) == {}
    with pytest.raises(ValueError, match="cannot be named 'main'"):
        vms(
            [toolset("main", runtime=ATLAS)],
            PrimeConfig(),
            borrowed=False,
        )


def test_deploy_defaults_to_a_prime_pair_on_one_lan_or_a_docker_pair(monkeypatch):
    monkeypatch.setattr(prime, "ensure_prime_auth", lambda: None)
    workspace = PrimeBackend(PrimeConfig())
    docker = DockerBackend(DockerConfig())
    assert isinstance(workspace.deploy()._strategy, _PrivateNetworkDeployment)
    assert isinstance(
        workspace.deploy(borrowed_runtime=workspace.bind())._strategy, _DirectDeployment
    )
    with pytest.raises(TypeError, match="harness"):
        workspace.deploy(harness=None)
    assert isinstance(docker.deploy()._strategy, _DirectDeployment)
    assert isinstance(
        docker.deploy(spec=vf.ComposeSpec("task"))._strategy, _ContainerDeployment
    )


async def test_pair_rejects_two_backends_for_the_same_container(monkeypatch):
    async def start(backend):
        backend.info.id = "shared"

    monkeypatch.setattr(DockerBackend, "start", start)
    monkeypatch.setattr(DockerBackend, "cleanup", lambda self: None)
    with pytest.raises(ValueError, match="requires its own runtime"):
        await DockerBackend(DockerConfig()).deploy().start()


async def test_pair_start_failures_keep_a_retryable_sandbox_error(monkeypatch):
    async def fail(backend):
        raise SandboxError(backend.name)

    monkeypatch.setattr(DockerBackend, "start", fail)
    monkeypatch.setattr(DockerBackend, "cleanup", lambda self: None)
    with pytest.raises(SandboxError) as exc:
        await DockerBackend(DockerConfig()).deploy().start()
    assert isinstance(exc.value.__cause__, ExceptionGroup)
    assert len(exc.value.__cause__.exceptions) == 2


def test_the_private_network_needs_a_prime_workspace():
    workspace = SimpleNamespace(config=DockerConfig())

    async def enter():
        async with private_network.private_network(workspace, {"atlas": ATLAS}):
            pass

    with pytest.raises(TypeError, match="needs the workspace on Prime, not docker"):
        asyncio.run(enter())


class FakeLanClient:
    def __init__(self, events):
        self.events = events

    async def create_lan_network(self, name, rules):
        self.events.append(
            ("network", [(rule.from_, rule.to, rule.ports) for rule in rules])
        )
        return SimpleNamespace(id="net1")

    async def delete_lan_network(self, network_id):
        self.events.append("network deleted")


def boot(monkeypatch, members, **kwargs):
    """Enter `private_network` with a fake LAN client and Prime VMs that record their
    boot and stop there."""
    events = []

    @asynccontextmanager
    async def leased_client():
        yield FakeLanClient(events)

    async def start_gang(cls, backends):
        for backend in backends:
            events.append(("boot", backend.name, backend.config, backend.lan))
        raise RuntimeError("booted")

    monkeypatch.setattr(private_network, "leased_client", leased_client)
    monkeypatch.setattr(prime, "ensure_prime_auth", lambda: None)
    monkeypatch.setattr(PrimeBackend, "start_gang", classmethod(start_gang))
    workspace = PrimeBackend(PrimeConfig(allow=[]), name="ws")

    async def enter():
        async with private_network.private_network(workspace, members, **kwargs):
            pass

    with pytest.raises(RuntimeError, match="booted"):
        asyncio.run(enter())
    return events


def test_each_vm_boots_its_server_runtime_as_given(monkeypatch):
    events = boot(monkeypatch, {"atlas": ATLAS, "forth": FORTH})
    vms = {e[1]: e[2] for e in events if isinstance(e, tuple) and e[0] == "boot"}

    def shape(config):
        return config.image, config.cpu, config.memory, config.allow

    assert shape(vms["ws-vf-tool-0"]) == ("atlas:1", 4, 10, ["*"])
    assert shape(vms["ws-vf-tool-1"]) == ("forth:1", FORTH.cpu, FORTH.memory, [])
    assert vms["ws"].allow == []  # the workspace keeps its own policy


def test_the_network_starts_with_its_rules_and_every_vm_joins_as_it_boots(monkeypatch):
    events = boot(monkeypatch, {"atlas": ATLAS, "forth": FORTH})
    assert events[0] == (
        "network",
        [
            ("tag:vf-workspace", "tag:vf-tool-0", None),
            ("tag:vf-workspace", "tag:vf-tool-1", None),
        ],
    )
    boots = {name: lan for kind, name, _, lan in events[1:-1] if kind == "boot"}
    assert boots == {
        "ws": ("net1", ["vf-workspace"]),
        "ws-vf-tool-0": ("net1", ["vf-tool-0"]),
        "ws-vf-tool-1": ("net1", ["vf-tool-1"]),
    }
    assert events[-1] == "network deleted"


def test_split_harness_joins_lan_with_sandboxd_port_49983_rule(monkeypatch):
    monkeypatch.setattr(prime, "ensure_prime_auth", lambda: None)
    harness = PrimeBackend(PrimeConfig(allow=[]), name="ws-harness")
    events = boot(
        monkeypatch,
        {"sidecar": FORTH, "atlas": ATLAS},
        interconnect=True,
        workspace_only=["atlas"],
        harness=harness,
    )
    assert events[0] == (
        "network",
        [
            ("tag:vf-services", "tag:vf-services", None),
            ("tag:vf-workspace", "tag:vf-tool-1", None),
            ("tag:vf-harness", "tag:vf-tool-1", None),
            ("tag:vf-harness", "tag:vf-workspace", [49983]),
        ],
    )
    boots = {name: lan for kind, name, _, lan in events[1:-1] if kind == "boot"}
    assert boots == {
        "ws": ("net1", ["vf-workspace", "vf-services"]),
        "ws-vf-tool-0": ("net1", ["vf-tool-0", "vf-services"]),
        "ws-vf-tool-1": ("net1", ["vf-tool-1"]),
        "ws-harness": ("net1", ["vf-harness"]),
    }


async def test_scoped_prime_backend_binds_the_lan_client_to_each_restored_workspace():
    from verifiers.v1.runtimes.backends.scoped_prime import ScopedPrimeBackend

    auth = {
        "sandbox_id": "sbx-ws",
        "gateway_url": "https://gateway.example.test",
        "user_ns": "ns",
        "job_id": "sbx-ws",
        "token": "scoped-token",
    }

    async def fetcher():
        return dict(auth)

    backend = ScopedPrimeBackend(
        fetcher=fetcher, initial_auth=auth, workdir="/app", direct_lan=True
    )
    await backend.start()
    try:
        client = backend._client
        assert client._direct_lan is not None
        assert not backend.direct_lan_active()
        client._direct_lan._ok.add("sbx-ws")
        assert backend.direct_lan_active()
        with pytest.raises(SandboxError, match="refused"):
            await client._auth_cache.get_or_refresh("another-workspace")
        with pytest.raises(SandboxError, match="no Prime API credentials"):
            await client.client.request("GET", "/sandbox")
        await client._auth_cache.invalidate("sbx-ws")
        assert await client._auth_cache.get_or_refresh("sbx-ws") == auth
        backend.pause()
        restored = {**auth, "sandbox_id": "new-ws", "job_id": "new-ws"}
        backend.restore_auth(restored)
        backend.resume()
        fresh = backend._client
        assert fresh is not client and not backend.direct_lan_active()
        assert await fresh._auth_cache.get_or_refresh("new-ws") == restored
        # A stale evaluator reply cannot bind the restored client to the old VM.
        await fresh._auth_cache.invalidate("new-ws")
        with pytest.raises(SandboxError, match="different workspace"):
            await fresh._auth_cache.get_or_refresh("new-ws")
        backend.resume()
        assert backend._client is fresh
    finally:
        await backend.teardown()


def test_a_tool_vm_keeps_only_its_state_channel_and_the_harness_its_routes():
    applied = []

    def backend(name):
        async def prepare_execution(routes):
            applied.append((name, routes))

        def host_url(url):
            return url.replace("http://127.0.0.1:9000", "https://tunnel.example")

        @asynccontextmanager
        async def workspace_network(policy, routes, *, borrowed=False):
            applied.append((f"{name}:workspace", routes))
            yield

        return SimpleNamespace(
            prepare_execution=prepare_execution,
            host_url=host_url,
            workspace_network=workspace_network,
            config=PrimeConfig(),
        )

    strategy = _PrivateNetworkDeployment()
    main = backend("main")
    deployment = SimpleNamespace(
        harness_backend=backend("harness"),
        execution_backend=main,
        borrowed_runtime=None,
        resources=AsyncExitStack(),
        target_backends={"main": main, "forth": backend("forth")},
    )
    # The harness reaches the model and a remote tool server; the tool VM needs neither.
    routes = ["https://tunnel.example/v1", "https://tools.example/mcp"]
    asyncio.run(
        strategy.prepare_execution(
            deployment,
            routes,
            state_route="http://127.0.0.1:9000/state",
            control_routes=["https://tunnel.example"],
        )
    )
    assert sorted(applied) == [
        ("forth", ["https://tunnel.example/state"]),
        ("harness", routes),
        ("main:workspace", ["https://tunnel.example"]),
    ]


def test_the_workspace_stops_before_tool_evidence_and_is_released_regardless():
    from verifiers.v1.runtimes.deployment import Deployment

    events = []

    async def stop():
        events.append("workspace stopped")

    async def aclose():
        events.append("tool VMs released")
        raise RuntimeError("network deletion failed")

    strategy = _PrivateNetworkDeployment()
    deployment = Deployment.__new__(Deployment)
    deployment.resources = AsyncExitStack()
    deployment.resources.push_async_callback(aclose)
    deployment._strategy = strategy
    deployment.borrowed_runtime = None
    deployment.harness_backend = None
    deployment.execution_backend = SimpleNamespace(stop=stop)  # type: ignore[assignment]

    # As Compose stops its workspace, before finalize_services reads the targets.
    asyncio.run(deployment.stop_execution())
    assert events == ["workspace stopped"]

    # A failed tool VM or network release neither skips the workspace's nor raises.
    events.clear()
    asyncio.run(deployment.prepare_verifier())
    assert events == ["tool VMs released"]


def served_url(monkeypatch, server, *, hosts=None, placements=(), services=()):
    monkeypatch.setattr(prime, "ensure_prime_auth", lambda: None)
    workspace = PrimeBackend(PrimeConfig())
    deployment = workspace.deploy(
        spec=vf.ServicesSpec(dict.fromkeys(services, ATLAS)) if services else None,
        tool_vms=dict.fromkeys(placements, FORTH),
    )
    deployment.hosts = hosts or {}
    deployment.target_backends = {
        "main": workspace,
        **{name: PrimeBackend(ATLAS) for name in (*placements, *services)},
    }

    routes = {}

    async def write_route(runtime, path, url, tokens):
        routes[path] = (url, tokens)

    async def serve_in_runtime(server, runtime, **options):
        assert options["listen_all"]
        if server.server_name in placements:
            assert routes[options["state_file"]] == (
                "https://host/state",
                {"state": "s1"},
            )
        else:
            assert not routes and options["state_file"] is None
        return 1234

    monkeypatch.setattr(launch, "write_route", write_route)
    monkeypatch.setattr(launch, "serve_in_runtime", serve_in_runtime)

    async def url():
        slot = Slot(SimpleNamespace(base_url="https://host"), "model", "s1")
        async with launch.serve(server, deployment=deployment, slot=slot) as served:
            return served.url

    return asyncio.run(url())


def test_a_tool_server_on_its_own_vm_is_reached_by_its_lan_name(monkeypatch):
    # Its restricted runtime is enforced on its own VM, so it is not refused.
    server = toolset("forth", runtime=FORTH)
    assert (
        served_url(
            monkeypatch,
            server,
            hosts={"forth": "sb1.sandbox.internal"},
            placements={"forth"},
        )
        == "http://sb1.sandbox.internal:1234/mcp"
    )
    # A server in a declared service uses its private address too.
    server = toolset("echo", service="tools")
    url = served_url(
        monkeypatch, server, services={"tools"}, hosts={"tools": "sb2.sandbox.internal"}
    )
    assert url == "http://sb2.sandbox.internal:1234/mcp"
    with pytest.raises(ToolsetError, match="native Prime service VM"):
        served_url(monkeypatch, server, services={"tools"})


@pytest.mark.parametrize("service", ["main", "forth"])
def test_an_explicit_service_needs_a_task_service_spec(monkeypatch, service):
    # Without a service spec, these are targets for independent tool placement.
    with pytest.raises(ToolsetError, match="services define it"):
        served_url(
            monkeypatch,
            toolset("echo", service=service),
            services={},
            hosts={"forth": "sb1.sandbox.internal"},
            placements={"forth"},
        )


def test_a_prime_tool_without_a_private_lan_cannot_publish_a_port(monkeypatch):
    with pytest.raises(ToolsetError, match="no host-local service URL"):
        served_url(monkeypatch, toolset("atlas", runtime=ATLAS))


def test_a_restricted_runtime_without_a_private_network_is_refused(monkeypatch):
    with pytest.raises(ToolsetError, match="joins the rollout's private network"):
        served_url(monkeypatch, toolset("forth", runtime=FORTH))


async def test_borrowed_workspace_restores_each_rollouts_network(monkeypatch):
    monkeypatch.setattr(prime, "ensure_prime_auth", lambda: None)
    backend = PrimeBackend(PrimeConfig())
    applied = []

    async def prepare(routes, network=None):
        applied.append(network.block if network else [])

    monkeypatch.setattr(backend, "prepare_execution", prepare)
    policy = backend.config
    async with backend.workspace_network(
        policy, ["https://outer.example/v1"], borrowed=True
    ):
        async with backend.workspace_network(
            policy, ["https://judge.example/v1"], borrowed=True
        ):
            assert backend.config.block == []
            assert set(backend.info.block) == {"outer.example", "judge.example"}
            await backend.bind().set_network(vf.NetworkPolicyConfig())
        assert backend.info.block == ["outer.example"]
    assert backend.info.block == []
    assert applied == [
        ["outer.example"],
        ["judge.example", "outer.example"],
        ["judge.example", "outer.example"],
        ["outer.example"],
        [],
    ]


async def test_private_network_tears_down_vms_and_lan_concurrently(monkeypatch):
    active = 0
    peak_active = 0
    all_entered = asyncio.Event()
    expected = 3  # workspace + harness + network delete

    async def overlap_step():
        nonlocal active, peak_active
        active += 1
        peak_active = max(peak_active, active)
        if active >= expected:
            all_entered.set()
        try:
            await asyncio.wait_for(all_entered.wait(), timeout=2.0)
        finally:
            active -= 1

    class ConcurrentLanClient:
        async def create_lan_network(self, name, rules):
            del name, rules
            return SimpleNamespace(id="net-par")

        async def delete_lan_network(self, network_id):
            assert network_id == "net-par"
            await overlap_step()

    @asynccontextmanager
    async def leased_client():
        yield ConcurrentLanClient()

    async def start_gang(cls, backends):
        for b in backends:
            b.info.id = f"sbx-{b.name}"

    monkeypatch.setattr(private_network, "leased_client", leased_client)
    monkeypatch.setattr(prime, "ensure_prime_auth", lambda: None)
    monkeypatch.setattr(PrimeBackend, "start_gang", classmethod(start_gang))
    monkeypatch.setattr(PrimeBackend, "teardown", lambda self: overlap_step())

    workspace = PrimeBackend(
        PrimeConfig(image="task", cpu=6, memory=12, labels=["test"], allow=[]),
        name="ws",
    )
    deployment = workspace.deploy(env={"TASK_ONLY": "yes"})
    try:
        await deployment.start()
        harness = await deployment.bind_harness(deployment.workspace)
        assert harness.info.id != deployment.workspace.info.id
        cfg = harness.config
        assert cfg.image == "prime/primeintellect/verifiers-harness-base:v1"
        assert (cfg.cpu, cfg.memory, cfg.disk) == (1, 4, 4)
        assert cfg.labels == ["test"] and cfg.allow == []
        assert harness.env == {} and deployment.workspace.env == {"TASK_ONLY": "yes"}
    finally:
        await deployment.close()
    assert peak_active == expected


async def test_shared_prime_tool_server_uses_private_lan_and_joins_prime_consumers(
    monkeypatch,
):
    events = []

    class Client(FakeLanClient):
        async def _join_lan(self, network_id, sandbox_id, tags):
            events.append(("join", network_id, sandbox_id, tags))

    @asynccontextmanager
    async def leased_client():
        yield Client(events)

    async def start(backend):
        backend.info.id = "tool-sb"
        events.append(("boot", backend.lan))

    async def stop(backend):
        events.append(("stop", backend.info.id))

    async def serve_in_runtime(server, runtime, **options):
        assert options["listen_all"]
        assert options["state_file"] is None
        return 4321

    monkeypatch.setattr(private_network, "leased_client", leased_client)
    monkeypatch.setattr(prime, "ensure_prime_auth", lambda: None)
    monkeypatch.setattr(PrimeBackend, "start", start)
    monkeypatch.setattr(PrimeBackend, "stop", stop)
    monkeypatch.setattr(launch, "serve_in_runtime", serve_in_runtime)

    class SharedTool(vf.Toolset[vf.SharedToolsetConfig, vf.State]):
        pass

    shared_tool = SharedTool(vf.SharedToolsetConfig(runtime=ATLAS))
    shared_tool.TOOL_PREFIX = "atlas"
    with pytest.raises(ToolsetError, match="requires a Prime harness runtime"):
        async with launch.serve_shared([shared_tool], harness_is_local=True):
            pass

    restricted_tool = SharedTool(vf.SharedToolsetConfig(runtime=FORTH))
    restricted_tool.TOOL_PREFIX = "forth"
    with pytest.raises(ToolsetError, match="per-rollout network policy"):
        async with launch.serve_shared([restricted_tool], harness_is_local=False):
            pass

    consumer = PrimeBackend(PrimeConfig(), name="harness")
    consumer.info.id = "harness-sb"
    async with launch.serve_shared([shared_tool], harness_is_local=False) as servers:
        shared = servers["atlas"]
        assert shared.network_id == "net1"
        slot = Slot(SimpleNamespace(), "model", "state")
        async with shared.connect(consumer.bind(), slot) as endpoint:
            assert endpoint.url == "http://tool-sb.sandbox.internal:4321/mcp"
            assert endpoint.secret
        with pytest.raises(TypeError, match="Prime consumer"):
            async with shared.connect(DockerBackend(DockerConfig()).bind(), slot):
                pass

    assert events == [
        ("network", [("tag:consumer", "tag:tool", None)]),
        ("boot", ("net1", ["tool"])),
        ("join", "net1", "harness-sb", ["consumer"]),
        ("stop", "tool-sb"),
        "network deleted",
    ]


async def test_managed_mcp_always_has_bearer_auth(monkeypatch):
    starts = []

    async def serve_in_runtime(server, runtime, **options):
        starts.append(options["mcp_secret"])
        return 4321

    @asynccontextmanager
    async def proxy(token, url, secret):
        assert token == "model"
        assert url == "http://127.0.0.1:4321/mcp"
        assert secret == starts[-1]
        yield "https://tunnel.example/mcp"

    monkeypatch.setattr(launch, "serve_in_runtime", serve_in_runtime)

    class LocalTool(vf.Toolset[vf.SharedToolsetConfig, vf.State]):
        pass

    server = LocalTool(vf.SharedToolsetConfig())
    server.TOOL_PREFIX = "echo"

    async with launch.serve(server) as local:
        assert starts[-1] and local.secret == starts[-1]
        assert local.url == "http://127.0.0.1:4321/mcp"

    slot = Slot(SimpleNamespace(proxy_mcp=proxy), "model", "state")
    async with (
        launch.serve_shared([server], harness_is_local=False) as shared,
        shared["echo"].connect(SimpleNamespace(is_local=False), slot) as endpoint,
    ):
        secret = starts[-1]
        assert secret and secret != local.secret
        assert endpoint.url == "https://tunnel.example/mcp"
        assert secret not in repr(endpoint)
        monkeypatch.setenv("TEAM_ID", "team")
        config = vf.HarnessConfig(
            mcp_header_env={
                "echo": {"authorization": "MISSING", "X-Team": "TEAM_ID"},
            }
        )
        assert config.mcp_servers({"echo": endpoint}, header_key="http_headers") == {
            "echo": {
                "url": endpoint.url,
                "http_headers": {"Authorization": f"Bearer {secret}", "X-Team": "team"},
            }
        }
        monkeypatch.delenv("MISSING", raising=False)
        with pytest.raises(ValueError, match="MISSING"):
            config.mcp_servers({"echo": vf.MCPEndpoint(local.url)})


def test_mcp_bearer_authorization_helper():
    from verifiers.v1.mcp.auth import authorized

    assert authorized([(b"Authorization", b"Bearer s3cr3t")], "s3cr3t")
    assert not authorized([], "s3cr3t")
    assert not authorized([(b"Authorization", b"Bearer wrong")], "s3cr3t")
    assert not authorized(
        [(b"Authorization", b"Bearer s3cr3t"), (b"authorization", b"Bearer s3cr3t")],
        "s3cr3t",
    )
