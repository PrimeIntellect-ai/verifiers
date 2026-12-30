import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import verifiers.v1 as vf
from verifiers.v1.errors import ToolsetError
from verifiers.v1.mcp import launch
from verifiers.v1.mcp.server import MCPURL
from verifiers.v1.rollout import _relayed_url
from verifiers.v1.runtimes import (
    DockerBackend,
    DockerConfig,
    PrimeBackend,
    PrimeConfig,
    SubprocessBackend,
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
        _deployment_strategy(PrimeBackend, None, {"atlas": ATLAS}),
        _PrivateNetworkDeployment,
    )
    assert isinstance(
        _deployment_strategy(PrimeBackend, None, {}), _ColocatedDeployment
    )
    spec = vf.ComposeSpec("task")
    assert isinstance(_deployment_strategy(DockerBackend, spec), _ContainerDeployment)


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
        return 1234, "private-token"

    monkeypatch.setattr(launch, "serve_in_runtime", serve_in_runtime)

    async def url():
        async with launch.serve(server, **kwargs) as served:
            assert vf.HarnessConfig().resolve_mcp_headers({"tool": served}) == {
                "tool": {"Authorization": "Bearer private-token"}
            }
            return served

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
        return 4321, "shared-token"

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

    consumer = PrimeBackend(PrimeConfig(), name="ws")
    consumer.info.id = "ws-sb"
    async with launch.serve_shared([shared_tool], harness_is_local=False) as servers:
        assert servers["atlas"].url == "http://tool-sb.sandbox.internal:4321/mcp"
        assert servers["atlas"].network_id == "net1"
        async with launch.serve_tools([], consumer.bind(), shared=servers) as urls:
            assert urls == {"atlas": "http://tool-sb.sandbox.internal:4321/mcp"}
            assert vf.HarnessConfig().resolve_mcp_headers(urls) == {
                "atlas": {"Authorization": "Bearer shared-token"}
            }

    assert events == [
        ("network", [("tag:consumer", "tag:tool")]),
        ("boot", ("net1", ["tool"])),
        ("join", "net1", "ws-sb", ["consumer"]),
        ("stop", "tool-sb"),
        "network deleted",
    ]


@pytest.mark.parametrize("proxied", [False, True])
async def test_published_mcp_port_requires_its_own_bearer(monkeypatch, proxied):
    backend = DockerBackend(DockerConfig())
    backend._service_url = "http://127.0.0.1:4321"
    start = AsyncMock()
    monkeypatch.setattr(backend, "run_background", start)
    monkeypatch.setattr(
        backend, "run", AsyncMock(return_value=SimpleNamespace(exit_code=0))
    )
    monkeypatch.setattr(launch, "_install_in_sandbox", AsyncMock(return_value="python"))

    @asynccontextmanager
    async def provision(config):
        yield backend

    @asynccontextmanager
    async def proxy(url):
        assert url == "http://127.0.0.1:4321/mcp"
        yield "https://proxy.example/mcp/route"

    monkeypatch.setattr(launch, "provision_backend", provision)
    server = toolset("echo", runtime=backend.config)
    async with launch.serve(
        server, harness_is_local=not proxied, proxy_mcp=proxy
    ) as url:
        env = start.await_args.args[2]
        assert env["MCP_HOST"] == "0.0.0.0"
        secret = env["TOOL_SERVICE_MCP_SECRET"]
        assert secret and secret not in url
        assert url == (
            "https://proxy.example/mcp/route"
            if proxied
            else "http://127.0.0.1:4321/mcp"
        )
        assert vf.HarnessConfig().resolve_mcp_headers({"echo": url}) == {
            "echo": {"Authorization": f"Bearer {secret}"}
        }


async def test_loopback_and_tunneled_mcp_servers_get_distinct_bearers(monkeypatch):
    @asynccontextmanager
    async def expose(self, port):
        yield "https://tunnel.example"

    start = AsyncMock()
    monkeypatch.setattr(SubprocessBackend, "run_background", start)
    monkeypatch.setattr(
        SubprocessBackend, "run", AsyncMock(return_value=SimpleNamespace(exit_code=0))
    )
    monkeypatch.setattr(launch, "_read_back_port", AsyncMock(return_value=4321))
    monkeypatch.setattr(launch.PrimeTunnel, "__init__", lambda self, config=None: None)
    monkeypatch.setattr(launch.PrimeTunnel, "expose", expose)

    class LocalTool(vf.Toolset[vf.SharedToolsetConfig, vf.State]):
        pass

    server = LocalTool(vf.SharedToolsetConfig())
    server.TOOL_PREFIX = "echo"

    async with launch.serve(server, harness_is_local=True) as local_url:
        env = start.await_args.args[2]
        assert env["MCP_HOST"] == "127.0.0.1"
        local_secret = env["TOOL_SERVICE_MCP_SECRET"]
        assert local_secret and local_secret not in local_url
        assert vf.HarnessConfig().resolve_mcp_headers({"echo": local_url}) == {
            "echo": {"Authorization": f"Bearer {local_secret}"}
        }

    # Remote consumer without proxy_mcp: tunneled and protected with a bearer token.
    async with launch.serve_shared([server], harness_is_local=False) as shared:
        secret = start.await_args.args[2]["TOOL_SERVICE_MCP_SECRET"]
        assert secret and secret != local_secret
        assert shared["echo"].mcp_secret == secret
        remote_harness = SimpleNamespace(is_local=False, host_url=lambda url: url)
        async with launch.serve_tools([], remote_harness, shared=shared) as urls:
            assert urls["echo"] == "https://tunnel.example/mcp"
            assert secret not in urls["echo"]
            assert vf.HarnessConfig().resolve_mcp_headers(urls) == {
                "echo": {"Authorization": f"Bearer {secret}"}
            }


async def test_restored_tool_vm_keeps_its_bearer_through_the_relay(monkeypatch):
    monkeypatch.setattr(launch, "write_route", AsyncMock())
    runtime = SimpleNamespace(is_local=False, host_url=lambda url: url)
    original = MCPURL("http://first:1234/mcp", "first-token")
    async with launch.serve(
        toolset("forth", runtime=FORTH),
        hosts={"forth": "next"},
        placements={"forth": runtime},
        restored={"forth": original},
    ) as url:
        assert url == "http://next:1234/mcp"
        relayed = _relayed_url(url, "http://localhost:4321")
        assert relayed == "http://localhost:4321/mcp"
        assert vf.HarnessConfig().resolve_mcp_headers({"forth": relayed}) == {
            "forth": {"Authorization": "Bearer first-token"}
        }


async def test_external_mcp_endpoint_keeps_configured_authorization(monkeypatch):
    monkeypatch.setenv("EXTERNAL_AUTH", "Basic external")
    config = vf.HarnessConfig(
        mcp_header_env={"remote": {"Authorization": "EXTERNAL_AUTH"}}
    )
    remote = vf.Toolset(vf.ToolsetConfig(url="https://tools.example/mcp"))
    remote.TOOL_PREFIX = "remote"
    runtime = SimpleNamespace(host_url=lambda url: url)
    async with launch.serve_tools([remote], runtime) as urls:
        assert config.resolve_mcp_headers(urls) == {
            "remote": {"Authorization": "Basic external"}
        }


def test_mcp_server_requires_a_credential_before_binding(monkeypatch):
    monkeypatch.delenv("TOOL_SERVICE_MCP_SECRET", raising=False)
    with pytest.raises(ValueError, match="TOOL_SERVICE_MCP_SECRET"):
        vf.Toolset(vf.ToolsetConfig())._serve()


def test_mcp_bearer_authorization_helper():
    from verifiers.v1.mcp.server import _authorized

    assert _authorized([(b"Authorization", b"Bearer s3cr3t")], "s3cr3t")
    assert not _authorized([], "s3cr3t")
    assert not _authorized([(b"Authorization", b"Bearer wrong")], "s3cr3t")
    assert not _authorized(
        [(b"Authorization", b"Bearer s3cr3t"), (b"authorization", b"Bearer s3cr3t")],
        "s3cr3t",
    )
