"""A rollout snapshots its tool server VMs with its box, and its teardown frees every
snapshot nothing restores."""

import asyncio
import contextlib
from types import SimpleNamespace

import pytest

import verifiers.v1.rollout as rollout_module
from verifiers.v1.errors import SandboxError
from verifiers.v1.rollout import Rollout
from verifiers.v1.runtimes import private_network
from verifiers.v1.runtimes.backends.prime import PrimeBackend
from verifiers.v1.runtimes.base import Snapshot
from verifiers.v1.trace import Checkpoint


class VM:
    """A VM whose snapshot is named, then fails while the VM resumes when `fails`."""

    def __init__(self, snapshot_id: str, *, fails: bool = False):
        self.snapshot_id = snapshot_id
        self.fails = fails
        self.stray_snapshots: list[Snapshot] = []

    async def snapshot(self, taken=None) -> Snapshot:
        snapshot = Snapshot(id=self.snapshot_id)
        self.stray_snapshots.append(snapshot)
        if taken is not None:
            taken(snapshot)
        if self.fails:
            raise SandboxError("resume failed")
        return snapshot


def make_rollout(box: VM, vms: dict[str, VM]) -> Rollout:
    run = Rollout.__new__(Rollout)
    run.runtime = SimpleNamespace(backend=box)  # type: ignore[assignment]
    run.deployment = SimpleNamespace(  # type: ignore[assignment]
        tool_vms=dict.fromkeys(vms), target_backends=vms
    )
    return run


async def test_snapshot_names_each_vm_and_leaves_every_part_to_the_box(monkeypatch):
    events: list = []

    async def rejoin(backends):
        events.append(("rejoin", backends))

    monkeypatch.setattr(rollout_module, "rejoin", rejoin)
    box, tool = VM("s-box"), VM("s-tool")
    snapshots = await make_rollout(box, {"t": tool})._snapshot(
        lambda named: events.append(("taken", named))
    )
    assert snapshots == {
        "workspace": Snapshot(id="s-box"),
        "tool:t": Snapshot(id="s-tool"),
    }
    # The owner's save ends once every part is named, before the VMs rejoin.
    assert events == [("taken", snapshots), ("rejoin", [box, tool])]
    # Until they are durable, the box's teardown frees both.
    assert (
        box.stray_snapshots == list(snapshots.values()) and tool.stray_snapshots == []
    )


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


async def test_a_failed_tool_vm_snapshot_is_freed_with_the_box(monkeypatch):
    async def rejoin(backends):
        return None

    monkeypatch.setattr(rollout_module, "rejoin", rejoin)
    box, good, bad = VM("s-box"), VM("s-good"), VM("s-bad", fails=True)
    run = make_rollout(box, {"good": good, "bad": bad})
    with pytest.raises(SandboxError):
        await run._snapshot(lambda snapshot: None)
    assert {s.id for s in box.stray_snapshots} == {"s-box", "s-good", "s-bad"}
    assert good.stray_snapshots == [] and bad.stray_snapshots == []


async def test_rejoin_brings_back_every_vm_that_left_though_one_fails(monkeypatch):
    calls: list[str] = []

    class Client:
        async def remove_lan_member(self, network, sandbox):
            calls.append(f"leave:{sandbox}")
            if sandbox == "b":
                raise RuntimeError("platform error")

        async def _join_lan(self, network, sandbox, tags):
            calls.append(f"join:{sandbox}")

    @contextlib.asynccontextmanager
    async def leased_client():
        yield Client()

    async def sleep(seconds):
        return None

    monkeypatch.setattr(private_network, "leased_client", leased_client)
    monkeypatch.setattr(private_network.asyncio, "sleep", sleep)
    backends = []
    for sandbox in "abc":
        backend = PrimeBackend.__new__(PrimeBackend)
        backend.lan = ("net", ["tag"])
        backend.info = SimpleNamespace(id=sandbox)
        backends.append(backend)
    with pytest.raises(SandboxError):
        await private_network.rejoin(backends)
    # Each step is retried before it counts as failed.
    assert calls == [
        "leave:a",
        *["leave:b"] * private_network.REJOIN_ATTEMPTS,
        "leave:c",
        "join:a",
        "join:c",
    ]


async def test_a_cancelled_snapshot_still_leaves_every_part_to_the_box(monkeypatch):
    """A pause goes on when its caller is cancelled: the VM's snapshot must still reach
    the box's strays, which its teardown frees."""
    rejoined = asyncio.Event()

    async def rejoin(backends):
        rejoined.set()

    monkeypatch.setattr(rollout_module, "rejoin", rejoin)

    class SlowVM(VM):
        async def snapshot(self, taken=None) -> Snapshot:
            await asyncio.sleep(0.2)
            return await super().snapshot(taken)

    box, tool = VM("s-box"), SlowVM("s-tool")
    capture = asyncio.create_task(
        make_rollout(box, {"t": tool})._snapshot(lambda named: None)
    )
    await asyncio.sleep(0.05)
    capture.cancel()
    with pytest.raises(asyncio.CancelledError):
        await capture
    await asyncio.wait_for(rejoined.wait(), 1)
    assert {s.id for s in box.stray_snapshots} == {"s-box", "s-tool"}
    assert tool.stray_snapshots == []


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


async def test_a_failed_rejoin_ends_the_rollout(monkeypatch):
    """A VM left off the network fails every later tool call: the segment ends with
    the rejoin's error instead, and no parked request writes the trace after it."""
    error = SandboxError("rejoining the private network failed: gone")

    async def rejoin(backends):
        raise error

    monkeypatch.setattr(rollout_module, "rejoin", rejoin)
    ended: list = []
    run = make_rollout(VM("s-box"), {"t": VM("s-tool")})
    run._session = SimpleNamespace(  # type: ignore[assignment]
        abort=ended.append, release=lambda: ended.append("released")
    )
    with pytest.raises(SandboxError):
        await run._snapshot(lambda named: None)
    assert ended == [error, "released"]
