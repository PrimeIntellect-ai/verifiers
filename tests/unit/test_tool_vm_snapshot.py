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


async def test_a_network_snapshot_kept_stopped_resumes_every_member_on_wake(
    monkeypatch,
):
    client = Network()
    box, vm = members(monkeypatch, client)
    await box.snapshot_network([vm], stay_stopped=True)
    assert client.calls == ["pause", "FROZEN"]
    assert client.running == {"a": False, "b": False}
    assert not box._awake.is_set() and not vm._awake.is_set()
    await box.wake()
    assert client.calls == ["pause", "FROZEN", "FROZEN", "resume:n1"]
    assert client.running == {"a": True, "b": True}
    assert box._awake.is_set() and vm._awake.is_set()


async def test_a_failed_network_pause_still_resumes_every_member(monkeypatch):
    client = Network(status="FAILED")
    box, vm = members(monkeypatch, client)
    with pytest.raises(SandboxError, match="disk full"):
        await box.snapshot_network([vm])
    assert client.calls == ["pause", "FAILED", "FAILED", "resume:n1"]
    assert {s.id for s in box.stray_snapshots} == {"s-a", "s-b"}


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


def make_rollout(box, vms: dict) -> Rollout:
    run = Rollout.__new__(Rollout)
    run.runtime = SimpleNamespace(backend=box)  # type: ignore[assignment]
    run.deployment = SimpleNamespace(  # type: ignore[assignment]
        tool_vms=dict.fromkeys(vms), target_backends=vms
    )
    return run


async def test_a_rollout_snapshot_names_each_part_by_role():
    class Box:
        async def snapshot_network(self, peers, taken):
            snapshots = [Snapshot(id="s-box"), *(Snapshot(id=p) for p in peers)]
            taken(snapshots)
            return snapshots

    named: list = []
    snapshots = await make_rollout(Box(), {"t": "s-tool"})._snapshot(named.append)
    assert snapshots == {
        "workspace": Snapshot(id="s-box"),
        "tool:t": Snapshot(id="s-tool"),
    }
    assert named == [snapshots]


def test_a_checkpoint_from_before_snapshots_loads_as_the_box_alone():
    checkpoint = Checkpoint.model_validate({"id": "s-box", "snapshot": {"id": "s-box"}})
    assert checkpoint.snapshots == {"workspace": Snapshot(id="s-box")}
    assert (
        checkpoint.workspace == Snapshot(id="s-box")
        and checkpoint.tool_snapshots() == {}
    )
    split = Checkpoint(
        id="s-box",
        snapshots={"workspace": Snapshot(id="s-box"), "tool:t": Snapshot(id="s-tool")},
    )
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


async def test_a_relay_release_is_retried(monkeypatch):
    from verifiers.v1.interception import relay as relay_module

    attempts: list[int] = []

    class Runtime:
        async def run(self, argv, env):
            attempts.append(1)
            failed = len(attempts) < 3
            return SimpleNamespace(exit_code=int(failed), stderr="busy", stdout="")

    async def sleep(seconds):
        return None

    monkeypatch.setattr(relay_module.asyncio, "sleep", sleep)
    relay = relay_module.Relay(Runtime(), "t", running={"dir": "/r", "url": ""})
    await relay.release()
    assert len(attempts) == 3
