"""Host side of the in-box relay (`server.py`).

A harness in a remote box reaches the interception server through a relay that runs in
its box, at `127.0.0.1`. The relay forwards every request to its current upstream and
swaps the harness's bearer tokens for the upstream's, so the host can move the harness
to a new URL or new secrets without the harness noticing: `Relay.reroute`.

Each rollout runs its own relay, under `RELAY_ROOT/<name>` and on a port of its own, so
rollouts that share a box never share one. A rollout that can continue from a memory
snapshot also reaches each tool server VM through a relay of its own (`direct`): the
harness's connections then end in the box, and a restore moves only the relay. The host
holds those relays while it snapshots the box with its tool server VMs (`Relay.hold`).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import shlex
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

from verifiers.v1.errors import RelayError

if TYPE_CHECKING:
    from verifiers.v1.runtimes.runtime import Runtime

RELAY_SOURCE = (Path(__file__).resolve().parent / "server.py").read_text()
RELAY_ROOT = "/tmp/vf-relay"
RELAY_START_SECONDS = 60
"""How long a launched relay gets to accept connections."""
RELEASE_ATTEMPTS = 5
"""Attempts to end a relay's hold, 1 s apart and doubling: about 15 s in all."""


def route_config(upstream: str, tokens: dict[str, str]) -> bytes:
    """Where a process in a VM reaches the host: the upstream base URL, and named
    tokens for it. A relay maps the harness's tokens to the upstream's."""
    return json.dumps({"upstream": upstream, "tokens": tokens}).encode()


def read_route(path: str) -> tuple[str, dict[str, str]]:
    """The upstream and tokens of a route config (`route_config`)."""
    with open(path) as f:
        route = json.load(f)
    return route["upstream"], route["tokens"]


async def write_route(
    runtime: Runtime,
    path: str,
    upstream: str,
    tokens: dict[str, str],
    *,
    then: str = "",
) -> None:
    """Move whatever in `runtime` reads the route config at `path` to `upstream`, as
    after the host moved: a relay, or a tool server that reads it on each call. Written
    whole, then moved, so a reader never sees a partial config; `then` runs after the
    move in the same call (a relay's reload)."""
    staged = f"{path}.next"
    await runtime.write(staged, route_config(upstream, tokens))
    move = f"mv {shlex.quote(staged)} {shlex.quote(path)}"
    result = await runtime.run(["sh", "-c", f"{move} && {then}" if then else move], {})
    if result.exit_code:
        raise RelayError(
            f"the route at {path} did not move: {result.stderr.strip()[-500:]}"
        )


class Relay:
    """A rollout's relay in its box. It launches when created, before its upstream is
    known, so its start overlaps the harness setup once its program is installed
    (`installed`); `connect` points it at the interception server, `reroute` moves it,
    `stop` ends it."""

    def __init__(
        self,
        runtime: Runtime,
        name: str,
        *,
        running: dict[str, str] | None = None,
        direct: bool = False,
    ) -> None:
        """`running` is the `state` of a relay the box already runs (a box restored
        from a memory snapshot): nothing is launched, and `connect` moves that relay.
        `direct` launches one for an upstream the box reaches without a tunnel
        (`server.py`)."""
        self.runtime = runtime
        self.direct = direct
        self.dir = f"{RELAY_ROOT}/{name}" if running is None else running["dir"]
        self.url = "" if running is None else running["url"]
        """The base URL the harness reaches the interception server at, once launched."""
        self.upstream = ""
        self.tokens: dict[str, str] = {}
        self._connected = asyncio.Event()
        self._configuring = asyncio.Lock()
        """One config change at a time: each stages the same file before moving it."""
        self._installed = asyncio.Event()
        if running is not None:
            self._installed.set()
        self._launch = asyncio.create_task(
            self._start() if running is None else asyncio.sleep(0)
        )

    @property
    def state(self) -> dict[str, str]:
        """What a later `Relay(..., running=)` needs to take this relay over in a box
        restored from a memory snapshot."""
        return {"dir": self.dir, "url": self.url}

    @property
    def config_path(self) -> str:
        return f"{self.dir}/config.json"

    @property
    def pid_path(self) -> str:
        return f"{self.dir}/pid"

    @property
    def fs_invalidate_path(self) -> str:
        """Touched by the relay whenever `/tool` returns a workspace-mutating result."""
        return f"{self.dir}/fs-invalidate"

    @property
    def failures_path(self) -> str:
        """Where the relay appends the reason for each request it gives up on."""
        return f"{self.dir}/failures"

    @property
    def hold_path(self) -> str:
        """Present while the host holds the relay (`hold`)."""
        return f"{self.dir}/hold"

    @property
    def drained_path(self) -> str:
        """Present while the relay is held and has no request open."""
        return f"{self.dir}/drained"

    async def _start(self) -> None:
        # Each launch reads its port from a file of its own: a relay an earlier attempt
        # left in the box can never answer for this one.
        ready = f"{self.dir}/port-{uuid.uuid4().hex}"
        # The gateway creates the directory. Nothing listens on port 9 (discard).
        await self.runtime.write(
            self.config_path, route_config("http://127.0.0.1:9", {})
        )
        program = await self.runtime.prepare_uv_script(RELAY_SOURCE, activate=False)
        self._installed.set()
        args = ["--config", self.config_path, "--port", "0", "--ready", ready]
        args += ["--failures", self.failures_path]
        if self.direct:
            args += ["--direct", "--hold", self.hold_path]
            args += ["--drained", self.drained_path]
        await self.runtime.run_background(
            [*program, *args, "--pid", self.pid_path], {}, log=f"{self.dir}/relay.log"
        )
        deadline = time.monotonic() + RELAY_START_SECONDS
        while True:
            port = (await self.runtime.run(["cat", ready], {})).stdout.strip()
            if port.isdigit():
                self.url = f"http://127.0.0.1:{port}"
                return
            if time.monotonic() > deadline:
                raise RelayError(
                    f"the relay did not start within {RELAY_START_SECONDS}s"
                )
            await asyncio.sleep(0.1)

    async def installed(self) -> None:
        """Wait until the relay's program is in the box, or its launch failed. The
        install puts `uv` in the box when it has none, and a harness setup that does
        the same must not run at the same time: one would run the other's half-written
        binary."""
        waiter = asyncio.create_task(self._installed.wait())
        try:
            await asyncio.wait(
                {waiter, self._launch}, return_when=asyncio.FIRST_COMPLETED
            )
        finally:
            waiter.cancel()

    async def connect(self, upstream: str, tokens: dict[str, str]) -> str:
        """Point the relay at the interception server once it runs, and return the base
        URL the harness reaches the server at."""
        try:
            await self._launch
            await self._configure(upstream, tokens)
        finally:
            self._connected.set()
        return self.url

    async def wait_connected(self) -> None:
        """Wait until `connect` finished; raise if the relay did not start."""
        await self._connected.wait()
        if not self.upstream:
            raise RelayError("the relay did not start")

    async def reroute(
        self, upstream: str | None = None, tokens: dict[str, str] | None = None
    ) -> None:
        """Move the relay to `upstream` (by default, reload it where it is), with
        `tokens` if the secrets changed. Its requests in flight retry against the
        new upstream."""
        await self.wait_connected()
        await self._configure(upstream, tokens)

    async def _configure(
        self, upstream: str | None, tokens: dict[str, str] | None
    ) -> None:
        async with self._configuring:
            # Read under the lock: a concurrent move may have changed them.
            upstream = upstream or self.upstream
            tokens = self.tokens if tokens is None else tokens
            await self._write_config(upstream, tokens)

    async def _write_config(self, upstream: str, tokens: dict[str, str]) -> None:
        pid = shlex.quote(self.pid_path)
        try:
            await write_route(
                self.runtime,
                self.config_path,
                upstream,
                tokens,
                then=f'kill -HUP "$(cat {pid})"',
            )
        except RelayError as e:
            raise RelayError(f"the relay did not reload: {e}") from e
        self.upstream, self.tokens = upstream, tokens

    async def hold(self, timeout: float) -> bool:
        """Make the relay send no new request upstream, and wait up to `timeout`
        seconds until no tool call is open. False when one still is. The relay stays held
        until `release`, also in a box that a snapshot taken meanwhile restores."""
        pid, drained = shlex.quote(self.pid_path), shlex.quote(self.drained_path)
        script = (
            f"touch {shlex.quote(self.hold_path)} || exit 2; "
            f'kill -USR1 "$(cat {pid})" || exit 2; '
            f"end=$(($(date +%s) + {math.ceil(timeout)})); "
            f"until [ -e {drained} ]; do "
            '[ "$(date +%s)" -ge "$end" ] && exit 1; sleep 0.05; done'
        )
        result = await self.runtime.run(["sh", "-c", script], {})
        if result.exit_code == 2:
            raise RelayError(f"the relay did not hold: {result.stderr.strip()[-500:]}")
        return result.exit_code == 0

    async def release(self, *, attempts: int = RELEASE_ATTEMPTS) -> None:
        """End a `hold`. Retried: a relay left held sends none of the harness's calls
        again."""
        pid, hold = shlex.quote(self.pid_path), shlex.quote(self.hold_path)
        delay = 1.0
        for attempt in range(attempts):
            try:
                result = await self.runtime.run(
                    ["sh", "-c", f'rm -f {hold} && kill -USR1 "$(cat {pid})"'], {}
                )
                if not result.exit_code:
                    return
                error = result.stderr.strip()[-500:]
            except Exception as e:  # noqa: BLE001 - raised after the last attempt
                error = repr(e)
            if attempt + 1 < attempts:
                await asyncio.sleep(delay)
                delay *= 2
        raise RelayError(f"the relay did not release: {error}")

    async def failure(self) -> RelayError | None:
        """The relay's failure, if it gave up on a request or exited; for a harness that
        died, so the trace names the relay rather than the harness."""
        if not self.upstream:
            return None
        failures, pid = shlex.quote(self.failures_path), shlex.quote(self.pid_path)
        check = (
            f"tail -n 1 {failures} 2>/dev/null; "
            f'kill -0 "$(cat {pid})" 2>/dev/null || echo "the relay exited"'
        )
        with contextlib.suppress(Exception):
            result = await self.runtime.run(["sh", "-c", check], {})
            # "ok": a request went through after the last failure.
            reasons = [r for r in result.stdout.strip().splitlines() if r != "ok"]
            if reasons:
                return RelayError("; ".join(reasons))
        return None

    async def stop(self) -> None:
        """End the relay and remove its files; best effort, the box may be gone."""
        self._connected.set()
        if not self._launch.done():
            self._launch.cancel()
        await asyncio.wait({self._launch})
        # Also after a failed or cancelled launch: the process may run already.
        pid, directory = shlex.quote(self.pid_path), shlex.quote(self.dir)
        # Best effort: the box may be gone already.
        with contextlib.suppress(Exception):
            await self.runtime.run(
                ["sh", "-c", f'kill "$(cat {pid})" 2>/dev/null; rm -rf {directory}'],
                {},
            )
