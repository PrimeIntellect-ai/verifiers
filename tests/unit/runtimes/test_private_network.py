import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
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
    _ContainerDeployment,
    _deployment_strategy,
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


def test_the_deployment_joins_prime_split_and_tool_vms_over_a_private_network():
    monkey_prime = PrimeBackend.__new__(PrimeBackend)
    assert isinstance(
        _deployment_strategy(monkey_prime, None, {"atlas": ATLAS}),
        _PrivateNetworkDeployment,
    )
    # Every owned Prime split rollout (even with no tool VMs) joins a private LAN.
    assert isinstance(
        _deployment_strategy(monkey_prime, None, {}, has_harness=True),
        _PrivateNetworkDeployment,
    )
    # Borrowed Prime workspaces and standalone (no-harness) Prime workspaces stay direct.
    assert isinstance(
        _deployment_strategy(monkey_prime, None, {}, has_harness=True, borrowed=True),
        _DirectDeployment,
    )
    assert isinstance(
        _deployment_strategy(monkey_prime, None, {}),
        _DirectDeployment,
    )
    assert isinstance(
        _deployment_strategy(DockerBackend, None, {}, has_harness=True),
        _DirectDeployment,
    )
    spec = vf.ComposeSpec("task")
    assert isinstance(_deployment_strategy(DockerBackend, spec), _ContainerDeployment)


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

    async def start_gang(cls, backends, **gang_kwargs):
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
    from verifiers.v1.errors import SandboxError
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

    backend = ScopedPrimeBackend("sbx-ws", fetcher=fetcher, initial_auth=auth)
    try:
        client = backend._ensure_client()
        assert client._direct_lan is not None
        assert not backend.direct_lan_active()
        client._direct_lan._ok.add("sbx-ws")
        assert backend.direct_lan_active()
        with pytest.raises(SandboxError, match="refused"):
            await client._auth_cache.get_or_refresh("another-workspace")
        backend.pause()
        restored = {**auth, "sandbox_id": "new-ws", "job_id": "new-ws"}
        backend.restore_auth(restored)
        backend.resume()
        fresh = backend._ensure_client()
        assert fresh is not client and not backend.direct_lan_active()
        assert await fresh._auth_cache.get_or_refresh("new-ws") == restored
        backend.resume()
        assert backend._ensure_client() is fresh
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
        )

    strategy = _PrivateNetworkDeployment()
    main = backend("main")
    deployment = SimpleNamespace(
        harness_backend=backend("harness"),
        execution_backend=main,
        execution_network=PrimeConfig(),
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
    started = asyncio.Event()
    all_entered = asyncio.Event()
    expected = 3  # workspace + harness + network delete

    async def overlap_step():
        nonlocal active, peak_active
        active += 1
        peak_active = max(peak_active, active)
        started.set()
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

    async def start_gang(cls, backends, **gang_kwargs):
        del cls, gang_kwargs
        for b in backends:
            b.info.id = f"sbx-{b.name}"

    monkeypatch.setattr(private_network, "leased_client", leased_client)
    monkeypatch.setattr(prime, "ensure_prime_auth", lambda: None)
    monkeypatch.setattr(PrimeBackend, "start_gang", classmethod(start_gang))
    monkeypatch.setattr(PrimeBackend, "teardown", lambda self: overlap_step())

    workspace = PrimeBackend(PrimeConfig(), name="ws")
    harness = PrimeBackend(PrimeConfig(), name="ws-harness")
    async with private_network.private_network(workspace, {}, harness=harness):
        pass
    assert peak_active == expected


async def test_install_archive_binaries_python_fetch_and_parallel_chunk_upload(
    monkeypatch, tmp_path
):
    import gzip
    import io
    import shutil
    import tarfile

    from verifiers.v1.harnesses.utils import install as install_mod
    from verifiers.v1.runtimes import SubprocessBackend, SubprocessConfig

    tar_buf = io.BytesIO()
    payload_bytes = b"A" * 1024 + b"B" * 2048 + b"C" * 777
    with tarfile.open(fileobj=tar_buf, mode="w:gz") as tf:
        for rel, content in (
            ("bin/worker", payload_bytes),
            ("res/helper", b"#!/bin/sh\necho ok\n"),
        ):
            info = tarfile.TarInfo(f"package/vendor/x86_64/{rel}")
            info.size = len(content)
            info.mode = 0o755
            tf.addfile(info, io.BytesIO(content))
    archive_bytes = tar_buf.getvalue()

    # 1. In-VM python3 fallback when curl and wget are absent.
    from aiohttp import web

    app = web.Application()
    app.router.add_get(
        "/pkg.tgz",
        lambda _req: web.Response(body=archive_bytes, content_type="application/gzip"),
    )
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    url = f"http://127.0.0.1:{port}/pkg.tgz"

    # Build a minimal PATH directory exposing python3 + core POSIX tools, without curl/wget.
    bin_dir = tmp_path / "no-curl-bin"
    bin_dir.mkdir()
    for tool in (
        "sh",
        "mkdir",
        "rm",
        "mv",
        "chmod",
        "cat",
        "dirname",
        "gzip",
        "python3",
    ):
        found = shutil.which(tool)
        if found:
            (bin_dir / tool).symlink_to(found)

    backend = SubprocessBackend(SubprocessConfig())
    await backend.start()
    try:
        rt = backend.bind(env={"PATH": str(bin_dir)})
        target_py = str(tmp_path / "out-py")
        install_mod._ARCHIVE_CACHE.clear()
        await install_mod.install_archive_binaries(
            rt,
            directory=target_py,
            url=url,
            prefix="package/vendor/x86_64/",
            files=("bin/worker", "res/helper"),
            check="bin/worker",
            label="test worker",
        )
        assert (tmp_path / "out-py" / "bin" / "worker").read_bytes() == payload_bytes
        assert (tmp_path / "out-py" / "res" / "helper").exists()

        # 2. Parallel chunked host upload fallback when curl, wget, AND python3 are absent.
        (bin_dir / "python3").unlink()
        monkeypatch.setattr(install_mod, "_BUNDLE_MIN_CHUNK_BYTES", 8)
        monkeypatch.setattr(install_mod, "_BUNDLE_UPLOAD_CHUNKS", 4)
        install_mod._ARCHIVE_CACHE[
            (url, "package/vendor/x86_64/", ("bin/worker", "res/helper"))
        ] = {
            "bin/worker": gzip.compress(payload_bytes, compresslevel=1),
            "res/helper": gzip.compress(b"#!/bin/sh\necho ok\n", compresslevel=1),
        }
        writes: list[str] = []
        orig_upload = install_mod._upload_file

        async def recording_upload(runtime, dest, data):
            writes.append(dest)
            await orig_upload(runtime, dest, data)

        monkeypatch.setattr(install_mod, "_upload_file", recording_upload)
        target_chunks = str(tmp_path / "out-chunks")
        await install_mod.install_archive_binaries(
            rt,
            directory=target_chunks,
            url=url,
            prefix="package/vendor/x86_64/",
            files=("bin/worker", "res/helper"),
            check="bin/worker",
            label="test worker",
        )
        part_writes = [w for w in writes if "/part-" in w]
        assert len(part_writes) >= 2
        assert (
            tmp_path / "out-chunks" / "bin" / "worker"
        ).read_bytes() == payload_bytes
        assert not list((tmp_path).rglob("part-*"))
    finally:
        install_mod._ARCHIVE_CACHE.clear()
        await backend.stop()
        await runner.cleanup()
