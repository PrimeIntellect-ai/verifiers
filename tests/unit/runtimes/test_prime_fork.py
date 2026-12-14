import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from prime_sandboxes import SandboxNotRunningError

from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes import PrimeBackend, PrimeConfig, Snapshot
from verifiers.v1.runtimes.backends import prime


class FakeClient:
    """Creates boxes from a memory snapshot; the first one ends before it runs."""

    def __init__(self, durable: bool = True):
        self.created: list[str] = []
        self.deleted: list[str] = []
        self.durable = durable

    async def wait_for_checkpoint(self, checkpoint_id, timeout_seconds):
        if not self.durable:
            raise RuntimeError(
                f"Checkpoint {checkpoint_id} cannot become durable (state=FAILED)"
            )
        return SimpleNamespace(id=checkpoint_id, state="DURABLE")

    async def create(self, request):
        self.created.append(f"sb{len(self.created)}")
        return SimpleNamespace(id=self.created[-1], pending_image_build_id=None)

    async def wait_for_creation(self, sandbox_id, max_attempts):
        if sandbox_id == "sb0":
            raise SandboxNotRunningError(sandbox_id, "TERMINATED")

    async def delete(self, sandbox_id):
        self.deleted.append(sandbox_id)


async def test_loss_probe_survives_a_broken_workdir_and_transient_failure(monkeypatch):
    monkeypatch.setattr(prime, "ensure_prime_auth", lambda: None)
    backend = PrimeBackend(PrimeConfig(workdir="/work"))
    backend.info.id = "workspace"
    backend._client = SimpleNamespace(
        get=AsyncMock(return_value=SimpleNamespace(status="RUNNING"))
    )
    probe = AsyncMock(
        side_effect=[SandboxError("offline"), SimpleNamespace(exit_code=0)]
    )
    monkeypatch.setattr(backend, "run", probe)
    monkeypatch.setattr(prime.asyncio, "sleep", AsyncMock())
    async with asyncio.timeout(1):
        assert await backend.lost() is None
    assert probe.await_count == 2
    assert all(c.kwargs["working_dir"] == "/" for c in probe.await_args_list)


def test_a_memory_restore_retry_deletes_the_box_that_died(monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(prime, "ensure_prime_auth", lambda: None)
    monkeypatch.setattr(prime, "_lease_client", lambda: client)
    backend = PrimeBackend(PrimeConfig(checkpoint="ckpt", restore_memory=True))
    asyncio.run(backend.start())
    assert client.created == ["sb0", "sb1"]
    assert client.deleted == ["sb0"]
    assert backend.info.id == "sb1"


def test_a_memory_restore_waits_for_a_durable_snapshot(monkeypatch):
    """A save returns before its snapshot is uploaded: a restore from one that never
    becomes durable fails before it creates a box, and the rollout starts over."""
    client = FakeClient(durable=False)
    monkeypatch.setattr(prime, "ensure_prime_auth", lambda: None)
    monkeypatch.setattr(prime, "_lease_client", lambda: client)
    backend = PrimeBackend(PrimeConfig(checkpoint="ckpt", restore_memory=True))
    with pytest.raises(SandboxError, match="cannot become durable"):
        asyncio.run(backend.start())
    assert client.created == []


def test_attach_waits_until_sandbox_is_awake(monkeypatch):
    class FakeProcess:
        session_uuid = "sess-1"

        async def _empty(self):
            if False:
                yield b""

        @property
        def stdout(self):
            return self._empty()

        @property
        def stderr(self):
            return self._empty()

        async def wait(self):
            return 0

        async def aclose(self):
            return None

    events: list[str] = []

    class AttachClient:
        async def attach_process(self, sandbox_id, session_uuid):
            events.append(f"attach:{sandbox_id}:{session_uuid}")
            return FakeProcess()

    async def scenario():
        monkeypatch.setattr(prime, "ensure_prime_auth", lambda: None)
        backend = PrimeBackend(PrimeConfig())
        backend._client = AttachClient()
        backend.info.id = "sb1"
        backend._awake.clear()

        task = asyncio.create_task(
            backend.attach(backend.bind(), {"session": "sess-1"})
        )
        await asyncio.sleep(0)
        assert events == []
        events.append("awake")
        backend._awake.set()
        result = await task
        assert result.exit_code == 0
        assert events == ["awake", "attach:sb1:sess-1"]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "lookup,resumed",
    [
        ("PAUSED", True),
        (RuntimeError("HTTP 429: Too Many Requests"), True),
        ("RUNNING", False),
        ("TERMINATED", False),
        (RuntimeError("HTTP 404: sandbox not found"), False),
    ],
)
def test_a_lost_pause_resumes_only_a_box_that_may_be_paused(
    monkeypatch, lookup, resumed
):
    """A pause that raised may still have stopped the box: a box that may be paused
    runs again, a running, dead or missing one is left as it is."""
    calls: list[str] = []

    class Client:
        async def pause(self, sandbox_id):
            raise RuntimeError("connection lost")

        async def get(self, sandbox_id):
            if isinstance(lookup, Exception):
                raise lookup
            return SimpleNamespace(status=lookup)

    async def resume(self, peers, network_checkpoint):
        calls.append("resume")

    async def scenario():
        monkeypatch.setattr(prime, "ensure_prime_auth", lambda: None)
        monkeypatch.setattr(PrimeBackend, "_resume", resume)
        backend = PrimeBackend(PrimeConfig())
        backend._client = Client()
        backend.info.id = "sb1"
        with pytest.raises(SandboxError, match="connection lost"):
            await backend.snapshot()
        assert calls == (["resume"] if resumed else [])
        assert backend._awake.is_set()

    asyncio.run(scenario())


@pytest.mark.parametrize("taken_fails", [False, True])
def test_a_snapshot_is_named_before_the_box_stops(monkeypatch, taken_fails):
    """`taken` gets the snapshot once the pause is accepted, before the box has
    stopped. The box runs again whatever `taken` does."""
    calls: list[str] = []

    class Client:
        async def pause(self, sandbox_id):
            calls.append("pause")
            return SimpleNamespace(checkpoint_id="ck1")

        async def wait_for_pause(self, sandbox_id, timeout_seconds):
            calls.append("paused")

    async def resume(self, peers, network_checkpoint):
        calls.append("resume")

    def taken(snapshot):
        calls.append(f"taken:{snapshot.id}")
        if taken_fails:
            raise RuntimeError("taken failed")

    async def scenario():
        monkeypatch.setattr(prime, "ensure_prime_auth", lambda: None)
        monkeypatch.setattr(PrimeBackend, "_resume", resume)
        backend = PrimeBackend(PrimeConfig())
        backend._client = Client()
        backend.info.id = "sb1"
        if taken_fails:
            with pytest.raises(SandboxError, match="taken failed"):
                await backend.snapshot(taken)
            assert calls == ["pause", "taken:ck1", "resume"]
        else:
            assert (await backend.snapshot(taken)).id == "ck1"
            assert calls == ["pause", "taken:ck1", "paused", "resume"]
        assert backend._awake.is_set()

    asyncio.run(scenario())


def test_teardown_retries_transient_delete_errors(monkeypatch):
    calls: list[str] = []

    async def no_sleep(_):
        return None

    async def release(_):
        calls.append("released")

    class FlakyDeleteClient:
        async def delete(self, sandbox_id):
            calls.append(f"delete:{sandbox_id}")
            if len([c for c in calls if c.startswith("delete:")]) == 1:
                raise RuntimeError(
                    "HTTP 500: Failed to dispatch sandbox cleanup request"
                )

    async def scenario():
        monkeypatch.setattr(asyncio, "sleep", no_sleep)
        monkeypatch.setattr(prime, "ensure_prime_auth", lambda: None)
        monkeypatch.setattr(prime, "_release_client", release)
        backend = PrimeBackend(PrimeConfig())
        backend._client = FlakyDeleteClient()
        backend.info.id = "sb1"
        await backend.teardown()

    asyncio.run(scenario())
    assert calls == ["delete:sb1", "delete:sb1", "released"]


def test_discard_retries_transient_errors_but_not_conflict(monkeypatch):
    calls: list[str] = []

    async def no_sleep(_):
        return None

    class FlakyCheckpointClient:
        async def delete_checkpoint(self, checkpoint_id):
            calls.append(checkpoint_id)
            if checkpoint_id == "ck-500" and calls.count("ck-500") == 1:
                raise RuntimeError("HTTP 500: transient failure")
            if checkpoint_id == "ck-409":
                raise RuntimeError(
                    "HTTP 409: Checkpoint is required as the parent of an active sandbox"
                )
            if checkpoint_id == "ck-404":
                raise RuntimeError("HTTP 404: not found")

    async def scenario():
        monkeypatch.setattr(asyncio, "sleep", no_sleep)
        monkeypatch.setattr(prime, "ensure_prime_auth", lambda: None)
        monkeypatch.setattr(prime, "_lease_client", lambda: FlakyCheckpointClient())
        monkeypatch.setattr(prime, "_release_client", lambda _: asyncio.sleep(0))
        return await PrimeBackend.discard(
            [Snapshot(id="ck-500"), Snapshot(id="ck-409"), Snapshot(id="ck-404")]
        )

    deleted = asyncio.run(scenario())
    assert deleted == ["ck-500", "ck-404"]
    assert calls == ["ck-500", "ck-500", "ck-409", "ck-404"]


def test_write_and_read_retry_transient_transfer_errors(monkeypatch):
    from pathlib import Path

    from prime_sandboxes import SandboxDiskFullError, SandboxFileNotFoundError

    uploads: list[str] = []
    downloads: list[str] = []

    async def no_sleep(_):
        return None

    class FlakyTransferClient:
        async def upload_bytes(self, sandbox_id, path, data, filename):
            uploads.append(path)
            if path == "/tmp/transient" and uploads.count(path) == 1:
                raise RuntimeError("Upload failed: ")
            if path == "/tmp/full":
                raise SandboxDiskFullError("disk full")

        async def download_file(self, sandbox_id, path, local_path):
            downloads.append(path)
            if path == "/tmp/transient" and downloads.count(path) == 1:
                raise RuntimeError("Download failed: connection reset")
            if path == "/tmp/missing":
                raise SandboxFileNotFoundError("not found")
            Path(local_path).write_bytes(b"ok")

    async def scenario():
        monkeypatch.setattr(asyncio, "sleep", no_sleep)
        monkeypatch.setattr(prime, "ensure_prime_auth", lambda: None)
        backend = PrimeBackend(PrimeConfig())
        backend._client = FlakyTransferClient()
        backend.info.id = "sb1"
        rt = backend.bind().with_user(None)

        await backend.write(rt, "/tmp/transient", b"hi")
        assert uploads.count("/tmp/transient") == 2

        with pytest.raises(SandboxError, match="disk full"):
            await backend.write(rt, "/tmp/full", b"hi")
        assert uploads.count("/tmp/full") == 1

        assert await backend.read(rt, "/tmp/transient") == b"ok"
        assert downloads.count("/tmp/transient") == 2

        with pytest.raises(SandboxError, match="not found"):
            await backend.read(rt, "/tmp/missing")
        assert downloads.count("/tmp/missing") == 1

    asyncio.run(scenario())


async def test_prime_process_tracks_and_restores_replay_cursor_sequence(monkeypatch):
    from prime_sandboxes import sandbox as sdk
    from prime_sandboxes.rpc_command_session import command_session_pb2

    constructor = sdk.AsyncSandboxProcess.__init__
    build = sdk.build_command_session_connect_request
    connections = []

    async def stream(self, *, request, **kwargs):
        # Other attaches in this process must see the unmodified SDK.
        assert sdk.AsyncSandboxProcess.__init__ is constructor
        assert sdk.build_command_session_connect_request is build
        connections.append(request.after_sequence)
        frame = command_session_pb2.ConnectResponse
        yield frame(event={"start": {"pid": 3, "output_replay": True}})
        if len(connections) == 1:
            yield frame(event={"data": {"stdout": b"a", "sequence": 1}})
            yield frame(event={"data": {"stderr": b"warning", "sequence": 2}})
            yield frame(event={"data": {"stdout": b"b", "sequence": 3}})
            yield frame(event={"data": {"stderr": b"!", "sequence": 4}})
            await asyncio.Future()
        yield frame(event={"data": {"stdout": b"after", "sequence": 5}})
        yield frame(event={"data": {"stderr": b"restored", "sequence": 6}})
        yield frame(event={"end": {"exit_code": 7, "output_sequence": 6}})

    monkeypatch.setattr(prime, "ensure_prime_auth", lambda: None)
    monkeypatch.setattr(sdk.ConnectClient, "execute_server_stream", stream)
    backend = PrimeBackend(PrimeConfig())
    backend.info.id = "sb1"
    auth = {
        "gateway_url": "http://lan",
        "user_ns": "ns",
        "job_id": "sb1",
        "token": "test",
    }
    async with sdk.AsyncSandboxClient(api_key="test") as client:
        monkeypatch.setattr(client, "_sandbox_auth", AsyncMock(return_value=auth))
        backend._client = client
        initial = await client.attach_process("sb1", "sess-42")
        proc = prime.PrimeProcess(initial, backend)
        out = proc.stdout
        assert await anext(out) == b"a"
        waiting = asyncio.create_task(proc.wait())
        await asyncio.sleep(0)
        assert await proc.detach()
        assert proc._after_sequence == 4
        await proc.reattach()
        assert await asyncio.wait_for(waiting, 1) == 7
        # A second snapshot after exit has no live worker to attach to. It
        # preserves both pipes even when some of the first snapshot is still unread.
        assert await proc.detach()
        await proc.reattach()
        assert proc._after_sequence == 6
        assert [chunk async for chunk in out] == [b"b", b"after"]
        assert [chunk async for chunk in proc.stderr] == [b"warning", b"!", b"restored"]
        assert await proc.wait() == await proc.poll() == 7
        assert connections == [0, 4]


def test_prime_run_converts_uncancelled_inner_cancel_to_sandbox_error(monkeypatch):
    from verifiers.v1.utils.aio import run_shielded

    class SpuriousCancelClient:
        async def open_process(self, sandbox_id, command, **kwargs):
            fut = asyncio.get_running_loop().create_future()
            fut.cancel()
            return await fut

    async def scenario():
        monkeypatch.setattr(prime, "ensure_prime_auth", lambda: None)
        backend = PrimeBackend(PrimeConfig())
        backend._client = SpuriousCancelClient()
        backend.info.id = "sb1"
        rt = backend.bind()

        # Inner cancelled future (without outer Task.cancel()) becomes SandboxError.
        with pytest.raises(SandboxError, match=r"\(unavailable\)"):
            await run_shielded(rt.run(["echo", "hi"], {}))

        # Genuine outer task cancellation still propagates as CancelledError.
        slow_client = SimpleNamespace()

        async def slow_open(*args, **kwargs):
            await asyncio.sleep(10)

        slow_client.open_process = slow_open
        backend._client = slow_client
        task = asyncio.create_task(rt.run(["sleep", "10"], {}))
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
