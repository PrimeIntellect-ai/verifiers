"""A rollout snapshots its tool server VMs with its box in one network pause, and its
teardown frees every snapshot nothing restores."""

import asyncio
from types import SimpleNamespace

import pytest

from verifiers.v1.errors import SandboxError
from verifiers.v1.rollout import Rollout
from verifiers.v1.runtimes import PrimeBackend, PrimeConfig
from verifiers.v1.runtimes.backends import prime
from verifiers.v1.runtimes.base import Snapshot
from verifiers.v1.trace import Checkpoint


class Network:
    """A LAN network of boxes `a` (the box) and `b`, paused together."""

    def __init__(self, status: str = "FROZEN", pause_lost: bool = False):
        self.status = status
        self.pause_lost = pause_lost
        self.calls: list[str] = []
        self.running = {"a": True, "b": True}

    def checkpoint(self, status: str, id: str = "n1"):
        members = [
            SimpleNamespace(sandbox_id=s, checkpoint_id=f"s-{s}", error=None)
            for s in "ab"
        ]
        if status == "FAILED":
            members[1].error = "disk full"
        return SimpleNamespace(id=id, status=status, members=members)

    async def pause_lan_network(self, network):
        self.calls.append("pause")
        self.running = {"a": False, "b": False}
        if self.pause_lost:
            raise RuntimeError("connection lost")
        return self.checkpoint("PENDING")

    async def get_lan_network_checkpoint(self, network, checkpoint_id):
        await asyncio.sleep(0.01)
        self.calls.append(self.status)
        return self.checkpoint(self.status)

    async def list_lan_network_checkpoints(self, network):
        return [self.checkpoint("FROZEN", id="n-latest"), self.checkpoint("DURABLE")]

    async def resume_lan_network(self, network, checkpoint_id):
        self.calls.append(f"resume:{checkpoint_id}")
        self.running = {"a": True, "b": True}

    async def get(self, sandbox_id):
        return SimpleNamespace(
            status="RUNNING" if self.running[sandbox_id] else "PAUSED"
        )

    async def wait_for_resume(self, sandbox_id, timeout_seconds):
        return None


def members(monkeypatch, client: Network) -> tuple[PrimeBackend, PrimeBackend]:
    monkeypatch.setattr(prime, "ensure_prime_auth", lambda: None)
    sleep = asyncio.sleep
    # The waits between polls and resumes take no time.
    monkeypatch.setattr(prime.asyncio, "sleep", lambda seconds: sleep(0))
    box, vm = PrimeBackend(PrimeConfig()), PrimeBackend(PrimeConfig())
    box.info.id, vm.info.id = "a", "b"
    box._client = vm._client = client
    box.lan = ("net", ["tag"])
    return box, vm


async def test_a_network_snapshot_names_every_member_and_resumes_them(monkeypatch):
    client = Network()
    box, vm = members(monkeypatch, client)
    named: list = []
    snapshots = await box.snapshot_network(
        [vm], lambda s: named.append((list(s), list(client.calls)))
    )
    assert snapshots == [Snapshot(id="s-a"), Snapshot(id="s-b")]
    # Named once the pause is accepted, before the members stopped.
    assert named == [(snapshots, ["pause"])]
    assert client.calls == ["pause", "FROZEN", "FROZEN", "resume:n1"]
    # Until they are durable, the box's teardown frees both.
    assert box.stray_snapshots == snapshots and vm.stray_snapshots == []
    assert box._awake.is_set() and vm._awake.is_set()


async def test_a_failed_network_pause_still_resumes_every_member(monkeypatch):
    client = Network(status="FAILED")
    box, vm = members(monkeypatch, client)
    with pytest.raises(SandboxError, match="disk full"):
        await box.snapshot_network([vm])
    assert client.calls == ["pause", "FAILED", "FAILED", "resume:n1"]
    assert {s.id for s in box.stray_snapshots} == {"s-a", "s-b"}


async def test_a_failed_network_pause_waits_for_pending_member_and_falls_back_to_vm_resume(
    monkeypatch,
):
    """When a network checkpoint reports FAILED while one member is still PENDING (or
    its sandbox status briefly lags as RUNNING after FROZEN) and `resume_lan_network`
    returns 409, `_resume` must wait for the member to settle and resume it directly."""

    class LaggingFailedNetwork(Network):
        def __init__(self):
            super().__init__(status="FAILED")
            self.polls = 0
            self.status_checks = 0
            self.running = {"a": True, "b": True}

        async def pause_lan_network(self, network):
            self.calls.append("pause")
            return self.checkpoint("PENDING")

        async def get_lan_network_checkpoint(self, network, checkpoint_id):
            self.polls += 1
            self.calls.append(f"poll:{self.polls}")
            # Poll 1 (_wait_network_pause): cp is FAILED, member `a` failed immediately,
            # member `b` is still PENDING.
            # Poll 2 (_resume): member `b` still PENDING.
            # Poll 3 (_resume): member `b` reaches FROZEN while sandbox API still lags as RUNNING.
            b_state = "PENDING" if self.polls < 3 else "FROZEN"
            return SimpleNamespace(
                id=checkpoint_id,
                status="FAILED",
                members=[
                    SimpleNamespace(
                        sandbox_id="a",
                        checkpoint_id="s-a",
                        state="FAILED",
                        error="platform_interrupted: sandbox stopped running",
                    ),
                    SimpleNamespace(
                        sandbox_id="b",
                        checkpoint_id="s-b",
                        state=b_state,
                        error=None,
                    ),
                ],
            )

        async def get(self, sandbox_id):
            if sandbox_id == "b":
                self.status_checks += 1
                # First status check after FROZEN still lags as RUNNING; second flips to PAUSED.
                if self.status_checks == 2:
                    self.running["b"] = False
            return await super().get(sandbox_id)

        async def resume_lan_network(self, network, checkpoint_id):
            self.calls.append(f"resume_lan:{checkpoint_id}")
            raise RuntimeError(
                "HTTP 409: Network checkpoint cannot be resumed while FAILED"
            )

        async def resume(self, sandbox_id):
            self.calls.append(f"resume_vm:{sandbox_id}")
            self.running[sandbox_id] = True

    client = LaggingFailedNetwork()
    box, vm = members(monkeypatch, client)
    with pytest.raises(SandboxError, match="platform_interrupted"):
        await box.snapshot_network([vm])
    assert "resume_lan:n1" in client.calls
    assert "resume_vm:b" in client.calls
    assert client.running == {"a": True, "b": True}


async def test_ensure_running_resumes_paused_sandbox(monkeypatch):
    class Single(Network):
        def __init__(self):
            super().__init__()
            self.running = {"a": False, "b": True}

        async def resume(self, sandbox_id):
            self.calls.append(f"resume_vm:{sandbox_id}")
            self.running[sandbox_id] = True

    client = Single()
    box, _ = members(monkeypatch, client)
    await box.ensure_running()
    assert client.calls == ["resume_vm:a"]
    assert client.running["a"] is True


async def test_network_pause_retries_transient_already_queued_409(monkeypatch):
    class QueuedOnce(Network):
        def __init__(self):
            super().__init__()
            self.attempts = 0

        async def pause_lan_network(self, network):
            self.attempts += 1
            if self.attempts == 1:
                self.calls.append("pause:409")
                raise RuntimeError(
                    "HTTP 409: Failed to network pause sandbox: Checkpoint is already queued as a checkpoint"
                )
            return await super().pause_lan_network(network)

    client = QueuedOnce()
    box, vm = members(monkeypatch, client)
    snapshots = await box.snapshot_network([vm])
    assert [s.id for s in snapshots] == ["s-a", "s-b"]
    assert client.calls[:2] == ["pause:409", "pause"]


async def test_a_lost_network_pause_resumes_the_newest_network_checkpoint(
    monkeypatch,
):
    client = Network(pause_lost=True)
    box, vm = members(monkeypatch, client)
    with pytest.raises(SandboxError, match="connection lost"):
        await box.snapshot_network([vm])
    assert client.calls == ["pause", "FROZEN", "resume:n-latest"]
    # No one owns the lost pause's snapshots: the box's teardown frees them.
    assert {s.id for s in box.stray_snapshots} == {"s-a", "s-b"}
    assert box._awake.is_set() and vm._awake.is_set()


async def test_a_lost_network_pause_that_freezes_later_is_resumed(monkeypatch):
    """The platform freezes the members seconds after it accepts a network pause:
    they still run when its lost answer is noticed, and still when a lookup of the
    pause fails."""

    class Late(Network):
        async def pause_lan_network(self, network):
            self.calls.append("pause")
            raise RuntimeError("connection lost")

        async def list_lan_network_checkpoints(self, network):
            return [self.checkpoint("PENDING", id="n-latest")]

        async def get_lan_network_checkpoint(self, network, checkpoint_id):
            if "429" not in self.calls:
                self.calls.append("429")
                raise RuntimeError("HTTP 429")
            self.running = {"a": False, "b": False}
            self.calls.append("FROZEN")
            return self.checkpoint("FROZEN", id=checkpoint_id)

    client = Late()
    box, vm = members(monkeypatch, client)
    with pytest.raises(SandboxError, match="connection lost"):
        await box.snapshot_network([vm])
    assert client.calls == ["pause", "429", "FROZEN", "resume:n-latest"]
    assert all(client.running.values())


async def test_a_lost_network_pause_not_listed_yet_is_resumed(monkeypatch):
    """The platform may still be taking a pause whose request the client gave up on."""

    class Slow(Network):
        async def pause_lan_network(self, network):
            self.calls.append("pause")
            self.running = {"a": False, "b": False}
            raise RuntimeError("read timeout")

        async def list_lan_network_checkpoints(self, network):
            self.calls.append("list")
            if self.calls.count("list") == 1:
                return [self.checkpoint("DURABLE", id="n0")]
            return [self.checkpoint("FROZEN", id="n-latest")]

    client = Slow()
    box, vm = members(monkeypatch, client)
    box._network_pauses.add("n0")
    with pytest.raises(SandboxError, match="read timeout"):
        await box.snapshot_network([vm])
    assert client.calls == ["pause", "list", "list", "FROZEN", "resume:n-latest"]
    assert all(client.running.values())


async def test_a_pause_that_never_reached_the_platform_resumes_nothing(
    monkeypatch,
):
    """The newest network checkpoint is then an earlier pause of the box."""

    class Unsent(Network):
        async def pause_lan_network(self, network):
            if "pause" in self.calls:
                raise RuntimeError("connection refused")
            return await super().pause_lan_network(network)

        async def list_lan_network_checkpoints(self, network):
            return [self.checkpoint("DURABLE")]

    client = Unsent()
    box, vm = members(monkeypatch, client)
    monkeypatch.setattr(prime, "_LOST_PAUSE_SECONDS", 0)
    await box.snapshot_network([vm])
    with pytest.raises(SandboxError, match="connection refused"):
        await box.snapshot_network([vm])
    assert client.calls == ["pause", "FROZEN", "FROZEN", "resume:n1"]
    assert len(box.stray_snapshots) == 2


async def test_a_gone_member_does_not_block_the_others_resume(monkeypatch):
    class Gone(Network):
        async def get(self, sandbox_id):
            if sandbox_id == "b":
                raise RuntimeError("HTTP 404: sandbox not found")
            return await super().get(sandbox_id)

        async def wait_for_resume(self, sandbox_id, timeout_seconds):
            self.calls.append(f"wait:{sandbox_id}")

    client = Gone()
    box, vm = members(monkeypatch, client)
    await box.snapshot_network([vm])
    assert client.calls == ["pause", "FROZEN", "FROZEN", "resume:n1", "wait:a"]


async def test_a_cancelled_network_snapshot_still_resumes_and_keeps_its_parts(
    monkeypatch,
):
    """A pause goes on when its caller is cancelled: every member must run again,
    and every snapshot must reach the box's strays, which its teardown frees."""
    client = Network(status="PENDING")
    box, vm = members(monkeypatch, client)
    capture = asyncio.create_task(box.snapshot_network([vm]))
    while "PENDING" not in client.calls:
        await asyncio.sleep(0)
    capture.cancel()
    client.status = "FROZEN"
    with pytest.raises(asyncio.CancelledError):
        await capture
    assert client.calls[-1] == "resume:n1" and all(client.running.values())
    assert {s.id for s in box.stray_snapshots} == {"s-a", "s-b"}


def make_deployment(box, vms: dict):
    from verifiers.v1.runtimes.deployment import Deployment

    deployment = Deployment.__new__(Deployment)
    deployment.execution_backend = box
    deployment.harness_backend = "s-harness"
    deployment.borrowed_runtime = None
    deployment.tool_vms = dict.fromkeys(vms)
    deployment.target_backends = vms
    return deployment


async def test_a_rollout_snapshot_names_each_part_by_role():
    class Box:
        async def snapshot_network(self, peers, taken):
            snapshots = [Snapshot(id="s-box"), *(Snapshot(id=p) for p in peers)]
            taken(snapshots)
            return snapshots

    named: list = []
    snapshots = await make_deployment(Box(), {"t": "s-tool"}).snapshot(named.append)
    assert snapshots == {
        "workspace": Snapshot(id="s-box"),
        "harness": Snapshot(id="s-harness"),
        "tool:t": Snapshot(id="s-tool"),
    }
    assert named == [snapshots]


@pytest.mark.parametrize("fail", [False, True])
async def test_borrowed_snapshot_waits_for_both_vms_and_tracks_every_upload(fail):
    resumed, named = [], []

    class VM:
        def __init__(self, name):
            self.name, self.stray_snapshots = name, []

        async def snapshot(self, taken):
            part = Snapshot(id=self.name)
            self.stray_snapshots.append(part)
            taken(part)
            if self.name == "harness":
                await asyncio.sleep(0)
            resumed.append(self.name)
            if fail and self.name == "workspace":
                raise SandboxError("pause failed")
            return part

    d = make_deployment(VM("workspace"), {})
    d.harness_backend = None
    with pytest.raises(ValueError, match="both workspace and harness"):
        await d.snapshot()
    d.borrowed_runtime = object()
    d.harness_backend = VM("harness")
    if fail:
        with pytest.raises(SandboxError, match="pause failed"):
            await d.snapshot(named.append)
    else:
        parts = await d.snapshot(named.append)
        assert named == [parts]
    assert resumed == ["workspace", "harness"]
    assert len(named) == 1 and set(named[0]) == set(resumed)
    assert d.execution_backend.stray_snapshots == list(named[0].values())
    assert not d.harness_backend.stray_snapshots


def test_checkpoint_snapshots_round_trip_by_role():
    solo = Checkpoint(id="s-box", snapshots={"workspace": Snapshot(id="s-box")})
    assert (
        solo.workspace == Snapshot(id="s-box")
        and solo.harness is None
        and solo.tool_snapshots() == {}
    )
    split = Checkpoint(
        id="s-box",
        snapshots={
            "workspace": Snapshot(id="s-box"),
            "harness": Snapshot(id="s-harness"),
            "tool:t": Snapshot(id="s-tool"),
        },
    )
    assert split.harness == Snapshot(id="s-harness")
    assert split.tool_snapshots() == {"t": Snapshot(id="s-tool")}
    assert Checkpoint.model_validate(split.model_dump()) == split


def test_a_checkpoint_missing_any_snapshot_restores_no_more():
    run = Rollout.__new__(Rollout)
    checkpoint = Checkpoint(
        id="s-box",
        snapshots={"workspace": Snapshot(id="s-box"), "tool:t": Snapshot(id="s-tool")},
    )
    run.trace = SimpleNamespace(checkpoints=[checkpoint])  # type: ignore[assignment]
    run.deleted_snapshots = set()
    run.record_deleted(["s-box"])
    assert checkpoint.deleted and checkpoint.session is None


async def test_a_tool_proxy_release_is_retried(monkeypatch):
    from verifiers.v1.interception import launcher as launcher_module

    attempts: list[int] = []

    class Runtime:
        type = "prime"

        async def run(self, argv, env):
            attempts.append(1)
            failed = len(attempts) < 3
            return SimpleNamespace(
                exit_code=int(failed), stderr="busy", stdout="{}" if not failed else ""
            )

    async def sleep(seconds):
        return None

    monkeypatch.setattr(launcher_module.asyncio, "sleep", sleep)
    handle = launcher_module.HarnessSessionHandle(
        Runtime(),  # type: ignore[arg-type]
        "t",
        running={"dir": "/r", "url": "", "control_socket": "/r/control.sock"},
    )
    await handle.release_tools()
    assert len(attempts) == 3
