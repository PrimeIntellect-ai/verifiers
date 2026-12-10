import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

import verifiers.v1 as vf
from verifiers.v1.errors import ToolsetError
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
    _ColocatedDeployment,
    _ContainerDeployment,
    _deployment_strategy,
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
    # Without an owned Prime workspace, servers keep their published port.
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


def test_the_deployment_joins_tool_vms_over_a_private_network():
    assert isinstance(
        _deployment_strategy(None, PrimeBackend, None, {"atlas": ATLAS}),
        _PrivateNetworkDeployment,
    )
    assert isinstance(
        _deployment_strategy(None, PrimeBackend, None, {}), _ColocatedDeployment
    )
    spec = vf.ComposeSpec("task")
    assert isinstance(
        _deployment_strategy(None, DockerBackend, spec), _ContainerDeployment
    )


def test_the_private_network_needs_a_prime_workspace():
    workspace = SimpleNamespace(config=DockerConfig())

    async def enter():
        async with private_network.private_network(workspace, {"atlas": ATLAS}, None):
            pass

    with pytest.raises(TypeError, match="needs the workspace on Prime, not docker"):
        asyncio.run(enter())


class FakeLanClient:
    def __init__(self, events):
        self.events = events

    async def create_lan_network(self, name, rules):
        self.events.append(("network", [(rule.from_, rule.to) for rule in rules]))
        return SimpleNamespace(id="net1")

    async def delete_lan_network(self, network_id):
        self.events.append("network deleted")


def boot(monkeypatch, members):
    """Enter `private_network` with a fake LAN client and Prime VMs that record their
    boot and stop there."""
    events = []

    @asynccontextmanager
    async def leased_client():
        yield FakeLanClient(events)

    async def start_gang(cls, backends, **kwargs):
        for backend in backends:
            events.append(("boot", backend.name, backend.config, backend.lan))
        raise RuntimeError("booted")

    monkeypatch.setattr(private_network, "leased_client", leased_client)
    monkeypatch.setattr(prime, "ensure_prime_auth", lambda: None)
    monkeypatch.setattr(PrimeBackend, "start_gang", classmethod(start_gang))
    workspace = PrimeBackend(PrimeConfig(allow=[]), name="ws")

    async def enter():
        async with private_network.private_network(workspace, members, workspace.start):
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
        [("tag:vf-workspace", "tag:vf-tool-0"), ("tag:vf-workspace", "tag:vf-tool-1")],
    )
    boots = {name: lan for kind, name, _, lan in events[1:-1] if kind == "boot"}
    assert boots == {
        "ws": ("net1", ["vf-workspace"]),
        "ws-vf-tool-0": ("net1", ["vf-tool-0"]),
        "ws-vf-tool-1": ("net1", ["vf-tool-1"]),
    }
    assert events[-1] == "network deleted"


def test_a_tool_vm_keeps_only_its_state_channel_and_the_harness_its_routes():
    applied = []

    def backend(name):
        async def prepare_execution(routes):
            applied.append((name, routes))

        def host_url(url):
            return url.replace("http://127.0.0.1:9000", "https://tunnel.example")

        return SimpleNamespace(prepare_execution=prepare_execution, host_url=host_url)

    strategy = _PrivateNetworkDeployment()
    deployment = SimpleNamespace(
        target_backends={"main": backend("main"), "forth": backend("forth")}
    )
    # The harness reaches the model and a remote tool server; the tool VM needs neither.
    routes = ["https://tunnel.example/v1", "https://tools.example/mcp"]
    asyncio.run(
        strategy.prepare_execution(
            deployment, routes, state_route="http://127.0.0.1:9000/state"
        )
    )
    assert sorted(applied) == [
        ("forth", ["https://tunnel.example/state"]),
        ("main", routes),
    ]


def test_the_workspace_stops_before_tool_evidence_and_is_released_regardless():
    events = []

    async def stop():
        events.append("workspace stopped")

    async def aclose():
        events.append("tool VMs released")
        raise RuntimeError("network deletion failed")

    strategy = _PrivateNetworkDeployment()
    strategy._services = SimpleNamespace(aclose=aclose)
    deployment = SimpleNamespace(execution_backend=SimpleNamespace(stop=stop))

    # As Compose stops its workspace, before finalize_services reads the targets.
    asyncio.run(strategy.stop_execution(deployment))
    assert events == ["workspace stopped"]

    # A failed tool VM or network release neither skips the workspace's nor raises.
    events.clear()
    asyncio.run(strategy.prepare_verifier(deployment))
    assert events == ["workspace stopped", "tool VMs released"]


def served_url(monkeypatch, server, **kwargs):
    async def serve_in_runtime(server, runtime, **options):
        assert options["listen_all"]
        return 1234

    monkeypatch.setattr(launch, "serve_in_runtime", serve_in_runtime)

    async def url():
        async with launch._serve(server, **kwargs) as served:
            return served.url

    return asyncio.run(url())


def test_a_tool_server_on_its_own_vm_is_reached_by_its_lan_name(monkeypatch):
    runtime = SimpleNamespace(is_local=False, host_url=lambda url: url)
    # Its restricted runtime is enforced on its own VM, so it is not refused.
    server = toolset("forth", runtime=FORTH)
    assert (
        served_url(
            monkeypatch,
            server,
            hosts={"forth": "sb1.sandbox.internal"},
            placements={"forth": runtime},
        )
        == "http://sb1.sandbox.internal:1234/mcp"
    )
    # A Compose service keeps its name.
    compose = toolset("echo", service="tools")
    assert served_url(monkeypatch, compose, services={"tools": runtime}) == (
        "http://tools:1234/mcp"
    )


@pytest.mark.parametrize("service", ["main", "forth"])
def test_an_explicit_service_needs_a_task_service_spec(monkeypatch, service):
    # Without a service spec, these are targets for independent tool placement.
    runtime = SimpleNamespace(is_local=False, host_url=lambda url: url)
    with pytest.raises(ToolsetError, match="services define it"):
        served_url(
            monkeypatch,
            toolset("echo", service=service),
            services={},
            hosts={"forth": "sb1.sandbox.internal"},
            placements={"forth": runtime},
        )


def test_a_restricted_runtime_without_a_private_network_is_refused(monkeypatch):
    with pytest.raises(ToolsetError, match="joins the rollout's private network"):
        served_url(monkeypatch, toolset("forth", runtime=FORTH))


def test_services_spec_validates_services_networks_and_internal():
    with pytest.raises(ValueError, match="name its services separately"):
        vf.ServicesSpec({"main": FORTH})
    with pytest.raises(ValueError, match="PrimeConfig runtimes"):
        vf.ServicesSpec({"tools": DockerConfig()})  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="unknown target"):
        vf.ServicesSpec(
            {"tools": FORTH},
            networks={"front": ["main", "tools", "missing"]},
        )
    with pytest.raises(ValueError, match="non-empty string"):
        vf.ServicesSpec({"tools": FORTH}, networks={"": ["main", "tools"]})
    with pytest.raises(TypeError, match="sequence of target names"):
        vf.ServicesSpec(
            {"tools": FORTH},
            networks={"front": "tools"},  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(TypeError, match="mapping of network names"):
        vf.ServicesSpec(
            {"tools": FORTH},
            networks=["main", "tools"],  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="internal services must name declared"):
        vf.ServicesSpec({"tools": FORTH}, internal=["main"])
    with pytest.raises(ValueError, match="internal services must name declared"):
        vf.ServicesSpec({"tools": FORTH}, internal=["missing"])
    with pytest.raises(TypeError, match="collection of service names"):
        vf.ServicesSpec(
            {"tools": FORTH},
            internal="tools",  # ty: ignore[invalid-argument-type]
        )

    spec = vf.ServicesSpec(
        {"tools": ATLAS, "gym": ATLAS},
        networks={"front": ("main", "tools", "tools"), "back": ["tools", "gym"]},
        internal=["gym"],
    )
    assert spec.networks == {"front": ["main", "tools"], "back": ["tools", "gym"]}
    assert spec.internal == frozenset({"gym"})
    # Internal services get offline egress even if their input config was unrestricted.
    assert spec.services["gym"].allow == []
    assert spec.services["gym"].block == ["*"]
    assert spec.services["tools"].allow == ["*"]


def boot_deployment(monkeypatch, spec, *, tool_vms=None, after_start=None):
    """Run `Deployment.start()` (and optional callback, then `close()`) for a
    `ServicesSpec` with fake LAN and Prime VMs."""
    events = []

    @asynccontextmanager
    async def leased_client():
        yield FakeLanClient(events)

    async def start_gang(cls, backends, *, on_ready=None, **kwargs):
        for index, backend in enumerate(backends):
            backend.info.id = f"sb{index}"
            events.append(
                (
                    "boot",
                    backend.name,
                    backend.config,
                    backend.lan,
                    backend.boot_offline,
                )
            )
            if on_ready is not None:
                on_ready(backend)

    async def prepare_execution(self, routes, network=None):
        events.append(("prepare_execution", self.name, routes))

    async def stop(self):
        events.append(("stop", self.name))

    monkeypatch.setattr(private_network, "leased_client", leased_client)
    monkeypatch.setattr(prime, "ensure_prime_auth", lambda: None)
    monkeypatch.setattr(PrimeBackend, "start_gang", classmethod(start_gang))
    monkeypatch.setattr(PrimeBackend, "prepare_execution", prepare_execution)
    monkeypatch.setattr(PrimeBackend, "stop", stop)
    workspace = PrimeBackend(PrimeConfig(allow=[]), name="ws")
    deployment = workspace.deploy(spec=spec, tool_vms=tool_vms)

    async def run():
        try:
            await deployment.start()
            if after_start is not None:
                await after_start(deployment, events)
        finally:
            await deployment.close()
        return deployment

    deployment = asyncio.run(run())
    return deployment, events


def test_services_spec_default_creates_all_to_all_lan(monkeypatch):
    spec = vf.ServicesSpec({"tools": FORTH, "gym": FORTH})
    deployment, events = boot_deployment(monkeypatch, spec)
    assert events[0] == ("network", [("*", "*")])
    boots = {e[1]: e[3] for e in events if isinstance(e, tuple) and e[0] == "boot"}
    assert boots == {
        "ws": ("net1", ["vf-workspace"]),
        "ws-vf-tool-0": ("net1", ["vf-tool-0"]),
        "ws-vf-tool-1": ("net1", ["vf-tool-1"]),
    }
    assert sorted(deployment.hosts) == ["gym", "main", "tools"]
    assert not any(isinstance(e, tuple) and e[0] == "prepare_execution" for e in events)


def test_services_spec_networks_install_partitioned_lan_rules_before_boot(monkeypatch):
    spec = vf.ServicesSpec(
        {"tools": FORTH, "gym_a": FORTH, "gym_b": FORTH},
        networks={
            "front": ["main", "tools"],
            "back": ["tools", "gym_a", "gym_b"],
        },
        internal={"gym_a", "gym_b"},
    )
    exec_egress = []
    routes = ["https://tunnel.example/v1"]

    async def run_prepare(deployment, events):
        before = len(events)
        await deployment.prepare_execution(
            routes, state_route="http://127.0.0.1:9000/state"
        )
        exec_egress.extend(
            (e[1], e[2])
            for e in events[before:]
            if isinstance(e, tuple) and e[0] == "prepare_execution"
        )

    deployment, events = boot_deployment(monkeypatch, spec, after_start=run_prepare)
    assert events[0] == (
        "network",
        [
            ("tag:vf-network-0", "tag:vf-network-0"),
            ("tag:vf-network-1", "tag:vf-network-1"),
        ],
    )
    boots = {e[1]: e[3] for e in events if isinstance(e, tuple) and e[0] == "boot"}
    boot_offline = {
        e[1]: e[4] for e in events if isinstance(e, tuple) and e[0] == "boot"
    }
    assert boots == {
        "ws": ("net1", ["vf-workspace", "vf-network-0"]),
        "ws-vf-tool-0": ("net1", ["vf-tool-0", "vf-network-0", "vf-network-1"]),
        "ws-vf-tool-1": ("net1", ["vf-tool-1", "vf-network-1"]),
        "ws-vf-tool-2": ("net1", ["vf-tool-2", "vf-network-1"]),
    }
    assert boot_offline == {
        "ws": False,
        "ws-vf-tool-0": False,
        "ws-vf-tool-1": True,
        "ws-vf-tool-2": True,
    }
    # Internal services are locked down during startup before task setup runs.
    all_egress = [
        (e[1], e[2])
        for e in events
        if isinstance(e, tuple) and e[0] == "prepare_execution"
    ]
    assert sorted(all_egress[:2]) == [
        ("ws-vf-tool-1", []),
        ("ws-vf-tool-2", []),
    ]
    # During execution, `tools` keeps its state route while internal gyms get none.
    assert sorted(exec_egress) == [
        ("ws", routes),
        ("ws-vf-tool-0", ["http://127.0.0.1:9000/state"]),
        ("ws-vf-tool-1", []),
        ("ws-vf-tool-2", []),
    ]
    assert sorted(deployment.hosts) == ["gym_a", "gym_b", "main", "tools"]


def test_services_spec_networks_with_empty_network_and_tool_vms(monkeypatch):
    spec = vf.ServicesSpec(
        {"tools": FORTH, "gym": FORTH},
        networks={"front": ["main", "tools"], "empty": []},
    )
    _, events = boot_deployment(monkeypatch, spec, tool_vms={"atlas": ATLAS})
    # Empty network emits no rule; independent tool VM keeps its workspace-only rule.
    assert events[0] == (
        "network",
        [
            ("tag:vf-network-0", "tag:vf-network-0"),
            ("tag:vf-workspace", "tag:vf-tool-2"),
        ],
    )
    boots = {e[1]: e[3] for e in events if isinstance(e, tuple) and e[0] == "boot"}
    assert boots == {
        "ws": ("net1", ["vf-workspace", "vf-network-0"]),
        "ws-vf-tool-0": ("net1", ["vf-tool-0", "vf-network-0"]),
        "ws-vf-tool-1": ("net1", ["vf-tool-1"]),
        "ws-vf-tool-2": ("net1", ["vf-tool-2"]),
    }


def test_services_spec_empty_networks_isolates_all_targets(monkeypatch):
    spec = vf.ServicesSpec({"gym": FORTH}, networks={})
    _, events = boot_deployment(monkeypatch, spec)
    assert events[0] == ("network", [])
    boots = {e[1]: e[3] for e in events if isinstance(e, tuple) and e[0] == "boot"}
    assert boots == {
        "ws": ("net1", ["vf-workspace"]),
        "ws-vf-tool-0": ("net1", ["vf-tool-0"]),
    }


def test_prime_create_request_sets_empty_allowlist_only_for_boot_offline(monkeypatch):
    monkeypatch.setattr(prime, "ensure_prime_auth", lambda: None)

    regular = PrimeBackend(PrimeConfig(image="app:1", allow=[]), name="regular")
    assert regular._create_request("scope").network_allowlist is None

    internal = PrimeBackend(
        PrimeConfig(image="gym:1", allow=[], block=["*"]), name="internal"
    )
    internal.boot_offline = True
    req = internal._create_request("scope")
    assert req.network_allowlist == []
    assert req.network_denylist is None

    restored = PrimeBackend(
        PrimeConfig(
            image="gym:1",
            checkpoint="cp-123",
            restore_memory=True,
            allow=[],
            block=["*"],
        ),
        name="restored",
    )
    restored.boot_offline = True
    restored_req = restored._create_request("scope")
    assert restored_req.restore_memory is True
    assert restored_req.network_allowlist == []
    assert restored_req.network_denylist is None
