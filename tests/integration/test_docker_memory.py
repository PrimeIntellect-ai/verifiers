"""Docker admission uses real engine limits. The test containers only sleep."""

import asyncio
import math
import shutil
import sys
import uuid
from contextlib import AsyncExitStack

import pytest

import verifiers.v1 as vf
from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes import (
    DockerBackend,
    docker_memory,
    provision_backend,
    provision_runtime,
)
from verifiers.v1.runtimes.backends.docker import cli
from verifiers.v1.runtimes.deployment import HarnessSpec

pytestmark = pytest.mark.docker


@pytest.fixture
async def capacity():
    if not shutil.which("docker"):
        pytest.skip("needs Docker")
    info = await cli("docker", "info", "--format={{.MemTotal}}")
    if info.exit_code:
        pytest.skip("needs a reachable Docker daemon")
    return int(info.stdout) / 1024**3


@pytest.mark.parametrize("commit", ["never", "before_cleanup", "after_cleanup"])
async def test_docker_failed_reservation_preserves_error(capacity, monkeypatch, commit):
    docker = docker_memory._docker
    create = None

    async def fail_create(*args):
        nonlocal create
        if args[:2] == ("volume", "create"):
            create = args
            if commit == "before_cleanup":
                await docker(*args)
            raise SandboxError("lost create reply")
        return await docker(*args)

    with monkeypatch.context() as patch:
        patch.setattr(docker_memory, "_docker", fail_create)
        with pytest.raises(SandboxError, match="lost create reply"):
            async with docker_memory.reserve_memory(workspace=1):
                pytest.fail("reservation should have failed")
    if commit == "after_cleanup":
        assert create is not None
        await docker(*create)
    async with docker_memory.reserve_memory(workspace=int(capacity * 1024**3)):
        pass


async def test_docker_exit_releases_unfinished_reservation(capacity):
    # Close the loop before the async context manager can release its lease.
    result = await cli(
        sys.executable,
        "-c",
        """
import asyncio
from verifiers.v1.runtimes.docker_memory import reserve_memory
loop = asyncio.new_event_loop()
lease = reserve_memory(workspace=1)
loop.run_until_complete(lease.__aenter__())
loop.close()
""",
    )
    assert result.exit_code == 0, result.stderr
    async with docker_memory.reserve_memory(workspace=int(capacity * 1024**3)):
        pass


async def test_docker_rejects_oversized_pair_before_seeding_volume(capacity):
    # On the 7.84 GiB benchmark host even the first 4+4 GiB pair must fail.
    memory = max(1, math.floor(capacity) + 1 - 4)
    task = vf.Task(
        vf.TaskData(
            prompt="Do nothing",
            image="invalid image",
            resources=vf.TaskResources(memory=memory),
        )
    )
    config = vf.AgentConfig(
        model="unused", harness={"id": "bash"}, runtime=vf.DockerConfig()
    )
    async with vf.Agent(config) as agent:
        trace = await agent.run(task)
    assert trace.last_error and trace.last_error.type == "SandboxError"
    assert f"requested {memory + 4:.2f} GiB" in trace.last_error.message
    assert f"{capacity:.2f} GiB available" in trace.last_error.message
    assert trace.agent.runtime is not None and trace.agent.runtime.id is None
    assert trace.agent.harness_runtime is None


async def test_docker_concurrent_admission_keeps_both_fitting_leases(
    capacity, monkeypatch
):
    # Force all three preflights and publications to finish before any verification.
    ready = asyncio.Barrier(3)
    docker = docker_memory._docker

    async def publish_together(*args):
        if args[:2] != ("volume", "create"):
            return await docker(*args)
        await asyncio.wait_for(ready.wait(), 15)
        result = await docker(*args)
        await asyncio.wait_for(ready.wait(), 15)
        return result

    monkeypatch.setattr(docker_memory, "_docker", publish_together)
    half = int(capacity * 1024**3) // 2
    async with AsyncExitStack() as stack:
        results = await asyncio.gather(
            *(
                stack.enter_async_context(docker_memory.reserve_memory(workspace=half))
                for _ in range(3)
            ),
            return_exceptions=True,
        )
        assert sum(isinstance(result, str) for result in results) == 2, results
        assert sum(isinstance(result, SandboxError) for result in results) == 1, results


async def test_docker_concurrent_admission_and_release(capacity):
    if capacity < 5:
        pytest.skip("needs room for one harness and workspace")
    # Make each pair fit by itself, but never together, even on large CI hosts.
    config = vf.DockerConfig(memory=capacity - 4)
    deployments = [DockerBackend(config).deploy() for _ in range(2)]
    try:
        results = await asyncio.gather(
            *(d.start() for d in deployments), return_exceptions=True
        )
        assert results.count(None) == 1, results
        (error,) = [r for r in results if r is not None]
        assert isinstance(error, SandboxError) and "0.00 GiB available" in str(error)
        winner = deployments[results.index(None)]
        assert winner.harness_backend is not None
        harness = winner.harness_backend.info.id
        workspace = winner.execution_backend.info.id
        assert harness and workspace and harness != workspace
        limits = await cli(
            "docker", "inspect", "--format={{.HostConfig.Memory}}", harness, workspace
        )
        assert [int(size) for size in limits.stdout.split()] == [
            4 * 1024**3,
            (capacity - 4) * 1024**3,
        ]
    finally:
        await asyncio.gather(*(d.close() for d in deployments))

    # A partial startup failure after the workspace starts must free the full pair.
    failed = DockerBackend(config).deploy()
    with pytest.raises(SandboxError, match="invalid reference format"):
        await failed.start(
            HarnessSpec(image=lambda _: "bad image", needs_workspace_fs=True)
        )
    await failed.execution_backend.verify_stopped()

    # Keep the workspace reservation across borrows, but never charge it twice.
    async with provision_runtime(config) as workspace:
        borrowed = workspace.backend.deploy(borrowed_runtime=workspace)
        try:
            await borrowed.start()
            assert borrowed.harness_backend and borrowed.harness_backend.info.id
        finally:
            await borrowed.close()
        assert (await workspace.run(["true"], {})).exit_code == 0


async def test_docker_cancellation_releases_pair(capacity):
    if capacity < 6:
        pytest.skip("needs room for a default pair")
    started = asyncio.Event()

    class HoldSetup(vf.Task):
        async def setup(self, trace, runtime):
            started.set()
            await asyncio.Future()

    async with vf.Agent(
        vf.AgentConfig(model="unused", runtime=vf.DockerConfig())
    ) as agent:
        attempt = asyncio.create_task(agent.run(HoldSetup(vf.TaskData(prompt="Hold"))))
        try:
            await asyncio.wait_for(started.wait(), 120)
        finally:
            attempt.cancel()
            with pytest.raises(asyncio.CancelledError):
                await attempt

    # Even a one-byte leak would prevent this exact fit. No memory is allocated.
    pair = DockerBackend(vf.DockerConfig(memory=capacity - 4)).deploy()
    try:
        await pair.start()
    finally:
        await pair.close()


async def test_docker_failed_teardown_keeps_budget(capacity, monkeypatch):
    if capacity < 5:
        pytest.skip("needs room for a harness and workspace")
    run_id = f"vf-test-{uuid.uuid4().hex}"
    monkeypatch.setenv("VF_RUN_ID", run_id)
    config = vf.DockerConfig(memory=capacity - 4)
    pair = DockerBackend(config).deploy()
    other = DockerBackend(config).deploy()
    try:
        await pair.start()
        assert pair.harness_backend and pair.harness_backend.info.id
        # Leave the real harness alive when teardown removes it by its old name.
        renamed = await cli("docker", "rename", pair.harness_backend.info.id, run_id)
        assert renamed.exit_code == 0, renamed.stderr
        await pair.close()
        assert (await cli("docker", "exec", run_id, "true")).exit_code == 0
        with pytest.raises(SandboxError, match="0.00 GiB available"):
            await other.start()
    finally:
        await other.close()
        await pair.close()
        await cli("docker", "rm", "--force", run_id)
        volumes = await cli(
            "docker", "volume", "ls", "-q", f"--filter=label=verifiers.run={run_id}"
        )
        for volume in volumes.stdout.split():
            assert (await cli("docker", "volume", "rm", volume)).exit_code == 0


async def test_docker_compose_accounts_for_service_limits(capacity, tmp_path):
    if capacity < 6 or (await cli("docker", "compose", "version")).exit_code:
        pytest.skip("needs Compose and room for one small pair")
    spec = vf.ComposeSpec(directory=str(tmp_path), file="compose.yaml")
    (tmp_path / spec.file).write_text(
        "services:\n"
        "  main: {image: 'python:3.11-slim'}\n"
        "  cache:\n"
        "    image: python:3.11-slim\n"
        "    command: sleep infinity\n"
        "    deploy: {resources: {limits: {memory: 128M}}}\n"
    )
    policy = vf.DeploymentConfig(trust_compose=True)
    full = DockerBackend(vf.DockerConfig(memory=capacity - 4))
    with pytest.raises(SandboxError, match="services 0.125"):
        await full.deploy(spec=spec, config=policy).start()
    small = DockerBackend(vf.DockerConfig(memory=1)).deploy(spec=spec, config=policy)
    try:
        await small.start()
        assert small.workspace.info.memory == 1
        assert small.target("cache").info.memory == 0.125
    finally:
        await small.close()


async def test_docker_tool_server_accounts_for_memory(capacity):
    if capacity < 7:
        pytest.skip("needs room for a pair and default tool server")

    class EchoTools(vf.Toolset[vf.ToolsetConfig]):
        @vf.tool
        def ping(self) -> str:
            return "pong"

    class ToolTask(vf.Task):
        def toolsets(self, config):
            return [
                EchoTools(
                    vf.ToolsetConfig(runtime=vf.DockerConfig(image="invalid image"))
                )
            ]

    workspace_gib = max(1, math.floor(capacity) - 5)
    task = ToolTask(vf.TaskData(prompt="Do nothing", image="invalid image"))
    config = vf.AgentConfig(
        model="unused",
        harness={"id": "bash"},
        runtime=vf.DockerConfig(memory=workspace_gib),
    )
    async with vf.Agent(config) as agent:
        trace = await agent.run(task)
    assert trace.last_error and trace.last_error.type == "SandboxError"
    assert "services 2" in trace.last_error.message
    assert trace.agent.runtime is not None and trace.agent.runtime.id is None
    assert trace.agent.harness_runtime is None

    pair_cfg = vf.DockerConfig(memory=capacity - 5)
    async with provision_backend(vf.DockerConfig()) as service:
        assert isinstance(service, DockerBackend) and not service.filter_workspace
        assert service.info.id and service.info.memory == 2
        limit = await cli(
            "docker", "inspect", "--format={{.HostConfig.Memory}}", service.info.id
        )
        assert int(limit.stdout) == 2 * 1024**3
        blocked = DockerBackend(pair_cfg).deploy()
        with pytest.raises(SandboxError, match="available on the daemon"):
            await blocked.start()

    allowed = DockerBackend(pair_cfg).deploy()
    try:
        await allowed.start()
    finally:
        await allowed.close()
