"""Workspace shell/process execution for split harnesses.

Every file, search, patch, image, notebook, PDF, todo, and plan tool runs natively
inside the Harness VM against the mounted workspace (FUSE on Prime, shared Docker
volume on Docker). Only arbitrary shell / process / background-job tools execute
remotely in the Workspace VM through `WorkspaceShellTools`.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import fnmatch
import json
import posixpath
import shlex
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, ValidationError

from verifiers.v1.runtimes import Runtime
from verifiers.v1.runtimes.base import RuntimeProcess, collect_process
from verifiers.v1.types import ToolCall, ToolMessage


async def write_chunks(
    process: RuntimeProcess, data: bytes, *, chunk_size: int = 65536
) -> None:
    """Write `data` to `process` stdin in bounded chunks."""
    for offset in range(0, len(data), chunk_size):
        await process.write(data[offset : offset + chunk_size])


def _with_cwd(command: str, cwd: str | None) -> str:
    return f"cd -- {shlex.quote(cwd)} && {command}" if cwd else command


async def start_shell(
    runtime: Runtime,
    command: str,
    env: dict[str, str],
    *,
    shell: str = "bash",
    cwd: str | None = None,
) -> RuntimeProcess:
    """Start a shell process, piping oversized scripts on stdin to avoid MAX_ARG_STRLEN."""
    command = _with_cwd(command, cwd)
    data = command.encode()
    if len(data) <= 65536:
        return await runtime.exec([shell, "-c", command], env)
    process = await runtime.exec([shell, "-s"], env)
    payload = data + (b"" if data.endswith(b"\n") else b"\n") + b"\nexit $?\n"
    await write_chunks(process, payload)
    return process


async def run_shell(
    runtime: Runtime,
    command: str,
    env: dict[str, str],
    *,
    shell: str = "bash",
    cwd: str | None = None,
):
    """Run a shell command, piping oversized scripts on stdin to avoid MAX_ARG_STRLEN."""
    command = _with_cwd(command, cwd)
    data = command.encode()
    if len(data) <= 65536:
        return await runtime.run([shell, "-c", command], env)
    process = await runtime.exec([shell, "-s"], env)
    drain = asyncio.create_task(collect_process(process))
    try:
        payload = data + (b"" if data.endswith(b"\n") else b"\n") + b"\nexit $?\n"
        await write_chunks(process, payload)
        return await drain
    finally:
        if not drain.done():
            drain.cancel()
            await asyncio.gather(drain, return_exceptions=True)


class _Arguments(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True, populate_by_name=True)


class _Shell(_Arguments):
    command: str = Field(validation_alias=AliasChoices("command", "cmd"))
    cwd: str | None = Field(
        default=None, validation_alias=AliasChoices("cwd", "workdir")
    )
    timeout: float = Field(default=300, ge=0)
    timeoutMs: int | None = Field(default=None, gt=0)
    run_in_background: bool = Field(
        default=False, validation_alias=AliasChoices("run_in_background", "background")
    )


class _Directory(_Arguments):
    cd: str | None = None


class _Task(_Arguments):
    task_id: str = Field(validation_alias=AliasChoices("task_id", "shell_id"))
    block: bool = False
    timeout: int = Field(default=30000, ge=0)


class _ProcessManage(_Arguments):
    action: Literal[
        "list",
        "poll",
        "log",
        "wait",
        "kill",
        "write",
        "submit",
        "close",
        "handoff",
        "send-keys",
        "paste",
        "clear",
        "remove",
    ]
    session_id: str | None = Field(
        default=None, validation_alias=AliasChoices("session_id", "sessionId")
    )
    data: str = ""
    keys: list[str] = Field(default_factory=list)
    hex: list[str] = Field(default_factory=list)
    literal: str = ""
    text: str = ""
    bracketed: bool = False
    eof: bool = False
    timeout: float = Field(default=30, ge=0)
    offset: int | None = Field(default=None, ge=0)
    limit: int = Field(default=200, ge=0)


class _OpenClawExec(_Arguments):
    command: str
    workdir: str | None = None
    env: dict[str, str] = Field(default_factory=dict)
    yieldMs: float = Field(default=10000, ge=0)
    awaitResults: bool = False
    background: bool = False
    timeoutSeconds: float = Field(default=1800, ge=0)
    pty: bool = False


# Encode stdin chunks so EOF can close OpenClaw's child pipe without closing
# the provider's control stream. A PTY receives the terminal's EOF character.
_OPENCLAW_WORKER = r"""
if [[ -n $1 ]]; then cd -- "$1" || exit; fi
cmdfile=$(mktemp)
while IFS= read -r data; do
    [[ $data == . ]] && break
    [[ -n $data ]] && { printf '%s' "$data" | base64 -d >> "$cmdfile" || exit; }
done
exec 0< <(
    while IFS= read -r data; do
        if [[ $data == . ]]; then
            [[ $2 == pty ]] || break
            printf '\004'
        elif [[ -n $data ]]; then
            printf '%s' "$data" | base64 -d || break
        fi
    done
)
reader=$!
trap 'rm -f "$cmdfile"; kill "$reader" 2>/dev/null || :' EXIT
if [[ $2 != pty ]]; then
    bash "$cmdfile" 2>&1
elif [[ $OSTYPE == darwin* ]] && command -v script >/dev/null; then
    script -qe /dev/null bash "$cmdfile"
elif script --version 2>/dev/null | grep -q util-linux; then
    script -qe -c "bash $(printf '%q' "$cmdfile")" /dev/null
else
    python3 -c 'import os, pty, sys; sys.exit(os.waitstatus_to_exitcode(pty.spawn(sys.argv[1:])))' bash "$cmdfile"
fi
"""

_NAMED_KEYS = {
    "Enter": "\r",
    "Return": "\r",
    "Tab": "\t",
    "Space": " ",
    "Escape": "\x1b",
    "Esc": "\x1b",
    "BSpace": "\x7f",
    "Up": "\x1b[A",
    "Down": "\x1b[B",
    "Right": "\x1b[C",
    "Left": "\x1b[D",
}


class _Wait(_Arguments):
    timeout: int = Field(gt=0, le=90)
    task_id: str | None = None


@dataclass
class _Job:
    process: RuntimeProcess | None
    log: str
    command: str = ""
    done: asyncio.Task | None = None
    output: bytearray = field(default_factory=bytearray)
    cursor: int = 0
    max_bytes: int = 100_000
    status: int | None = None
    timeout: float = 0.0
    started_at: float = 0.0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    @property
    def state(self) -> str:
        return "running" if self.status is None else "completed"

    def tail(self, offset: int | None, limit: int) -> str:
        lines = self.output.decode(errors="replace").splitlines()
        start = offset if offset is not None else max(0, len(lines) - limit)
        return "\n".join(lines[start : start + limit])

    async def wait_for(self, timeout: float | None) -> None:
        if self.done is None:
            return
        if timeout is None:
            await asyncio.shield(self.done)
        elif timeout > 0:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(asyncio.shield(self.done), timeout)

    async def stop(self, *, wait: float | None = None) -> None:
        if self.status is None and self.process is not None:
            await self.process.kill()
        if wait is not None or self.process is not None:
            with contextlib.suppress(Exception):
                await self.wait_for(wait)


@dataclass(frozen=True)
class _ShellHarnessSpec:
    shell_tools: frozenset[str]
    timeout_unit_ms: bool = False
    default_timeout: float | None = None
    allow_cwd: bool = True
    allow_background: bool = True
    persistent_shell: bool = False
    exit_code_format: Literal["none", "bracket", "prefix"] = "bracket"
    timeout_noun: str = "command"


_SHELL_SPECS: dict[str, _ShellHarnessSpec] = {
    "bash": _ShellHarnessSpec(
        shell_tools=frozenset({"bash"}),
        default_timeout=3600.0,
        allow_cwd=False,
        allow_background=False,
        exit_code_format="none",
        timeout_noun="tool",
    ),
    "claude_code": _ShellHarnessSpec(
        shell_tools=frozenset(
            {"Bash", "TaskOutput", "TaskStop", "TaskList", "KillShell"}
        ),
        timeout_unit_ms=True,
    ),
    "kimi_code": _ShellHarnessSpec(
        shell_tools=frozenset(
            {"Bash", "TaskOutput", "TaskStop", "TaskList", "WaitFor"}
        ),
    ),
    "pi": _ShellHarnessSpec(shell_tools=frozenset({"bash"})),
    "deepseek": _ShellHarnessSpec(
        shell_tools=frozenset({"bash", "working_directory"}),
        persistent_shell=True,
    ),
    "opencode": _ShellHarnessSpec(
        shell_tools=frozenset({"shell"}),
        timeout_unit_ms=True,
    ),
    "openclaw": _ShellHarnessSpec(shell_tools=frozenset({"exec", "process"})),
    "mini_swe_agent": _ShellHarnessSpec(shell_tools=frozenset({"bash"})),
    "hermes_agent": _ShellHarnessSpec(
        shell_tools=frozenset({"terminal", "process", "process_manage"}),
        persistent_shell=True,
    ),
    "stirrup": _ShellHarnessSpec(
        shell_tools=frozenset({"code_exec"}),
        exit_code_format="prefix",
    ),
}


_SHELL_OPERATIONS: dict[str, tuple[type[_Arguments], str]] = {
    "bash": (_Shell, "bash"),
    "shell": (_Shell, "bash"),
    "terminal": (_Shell, "bash"),
    "code_exec": (_Shell, "bash"),
    "exec": (_OpenClawExec, "openclaw_exec"),
    "working_directory": (_Directory, "directory"),
    "taskoutput": (_Task, "task_output"),
    "taskstop": (_Task, "task_stop"),
    "killshell": (_Task, "task_stop"),
    "tasklist": (_Arguments, "task_list"),
    "process": (_ProcessManage, "process_manage"),
    "process_manage": (_ProcessManage, "process_manage"),
    "waitfor": (_Wait, "wait"),
}


def shell_tool_names(harness: str) -> frozenset[str]:
    """Tool names that must execute remotely inside the Workspace VM."""
    return _SHELL_SPECS[harness].shell_tools


# Guard harness-local file/search/patch tools against path escapes outside the
# mounted workspace (prevents reading Harness VM secrets like /proc or /tmp).
_PATH_KEYS = (
    "file_path",
    "path",
    "filePath",
    "notebook_path",
    "directory",
    "dir",
    "root",
    "cwd",
    "target",
)


def _path_within_workspace(raw_path: str, workspace_root: str) -> bool:
    if not raw_path:
        return True
    norm = posixpath.normpath(
        raw_path
        if raw_path.startswith("/")
        else posixpath.join(workspace_root, raw_path)
    )
    root = posixpath.normpath(workspace_root)
    return norm == root or norm.startswith(root + "/")


def validate_workspace_tool_paths(arguments: object, workspace_root: str) -> str | None:
    """Return an error reason if any path argument escapes `workspace_root`."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return None
    if not isinstance(arguments, dict):
        return None
    for key in _PATH_KEYS:
        val = arguments.get(key)
        if isinstance(val, str) and not _path_within_workspace(val, workspace_root):
            return (
                f"access denied: path {val!r} is outside workspace {workspace_root!r}"
            )
    for patch_key in ("patch", "patchText", "input"):
        patch = arguments.get(patch_key)
        if not isinstance(patch, str) or "*** " not in patch:
            continue
        for line in patch.splitlines():
            for prefix in (
                "*** Add File: ",
                "*** Update File: ",
                "*** Delete File: ",
                "*** Move to: ",
            ):
                if line.startswith(prefix):
                    target = line[len(prefix) :].strip()
                    if target and not _path_within_workspace(target, workspace_root):
                        return f"access denied: patch path {target!r} is outside workspace {workspace_root!r}"
    return None


@dataclass
class WorkspaceShellTools:
    """Remote shell & background-job executor for split harnesses.

    File, search, patch, media, PDF, and todo tools are NOT re-implemented here:
    the workspace filesystem is mounted into the Harness VM (via FUSE on Prime or
    a shared volume on Docker) so every harness runs its own native file tools.
    """

    runtime: Runtime
    harness: str
    disabled_tools: tuple[str, ...] = ()
    native_tools: frozenset[str] = field(default_factory=frozenset)
    defer_until_gate: bool = False
    _spec: _ShellHarnessSpec = field(init=False, repr=False)
    _cwd: str = ""
    _pending_cwd: str | None = None
    _shell: RuntimeProcess | None = None
    _shell_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _shell_buffer: bytes = b""
    _jobs: dict[str, _Job] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._spec = _SHELL_SPECS[self.harness]
        if not self.native_tools:
            self.native_tools = self._spec.shell_tools

    async def checkpoint(self) -> dict[str, Any]:
        """Detach live `RuntimeProcess` handles (`_shell`, `_jobs`) before pause."""
        async with self._shell_lock:
            shell_state = (
                await self._shell.detach() if self._shell is not None else None
            )
            shell_buffer = bytes(self._shell_buffer)
        now = asyncio.get_running_loop().time()
        jobs_state: dict[str, Any] = {}
        for task_id, job in self._jobs.items():
            proc_state = (
                await job.process.detach()
                if job.status is None and job.process is not None
                else None
            )
            has_timeout = bool(job.timeout and job.started_at)
            remaining = (
                max(0.0, job.timeout - (now - job.started_at)) if has_timeout else None
            )
            jobs_state[task_id] = {
                "log": job.log,
                "command": job.command,
                "output": bytes(job.output),
                "cursor": job.cursor,
                "max_bytes": job.max_bytes,
                "status": job.status,
                "remaining_timeout": remaining,
                "process": proc_state,
            }
        return {
            "cwd": self._cwd,
            "pending_cwd": self._pending_cwd,
            "shell": shell_state,
            "shell_buffer": shell_buffer,
            "jobs": jobs_state,
        }

    async def reattach(self) -> None:
        targets: list[RuntimeProcess] = []
        if self._shell is not None:
            targets.append(self._shell)
        for job in self._jobs.values():
            if job.status is None and job.process is not None:
                targets.append(job.process)
        if not targets:
            return
        results = await asyncio.gather(
            *(proc.reattach() for proc in targets), return_exceptions=True
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result

    def _start_job_collector(self, job: _Job, timeout: float | None) -> None:
        assert job.process is not None
        process = job.process

        async def collect(stream) -> None:
            last_flush = 0.0
            async for chunk in stream:
                job.output.extend(chunk)
                if len(job.output) > job.max_bytes:
                    removed = len(job.output) - job.max_bytes
                    del job.output[:removed]
                    job.cursor = max(0, job.cursor - removed)
                if job.log:
                    now = asyncio.get_running_loop().time()
                    if now - last_flush >= 0.5:
                        last_flush = now
                        async with job.lock:
                            with contextlib.suppress(Exception):
                                await self.runtime.write(job.log, bytes(job.output))

        async def complete() -> None:
            try:
                async with asyncio.timeout(timeout):
                    await asyncio.gather(
                        collect(process.stdout), collect(process.stderr)
                    )
                    job.status = await process.wait()
            except TimeoutError:
                with contextlib.suppress(Exception):
                    await process.kill()
                with contextlib.suppress(Exception):
                    job.status = await process.wait()
                if job.status is None:
                    job.status = -9
                if job.log:
                    job.output.extend(b"\nerror: background command timed out")
            except Exception as error:  # noqa: BLE001 - record failed background command
                job.status = -1
                if job.log:
                    job.output.extend(
                        f"\nerror: background command failed: {error}".encode()
                    )
            finally:
                if job.log:
                    async with job.lock:
                        with contextlib.suppress(Exception):
                            await self.runtime.write(job.log, bytes(job.output))

        job.done = asyncio.create_task(complete())

    async def restore(self, data: dict[str, Any]) -> None:
        self._cwd = str(data.get("cwd") or "")
        self._pending_cwd = data.get("pending_cwd")
        self._shell_buffer = bytes(data.get("shell_buffer") or b"")
        shell_state = data.get("shell")
        if shell_state is not None:
            self._shell = await self.runtime.attach_exec(shell_state)
        now = asyncio.get_running_loop().time()
        for task_id, entry in (data.get("jobs") or {}).items():
            proc_state = entry.get("process")
            common = {
                "log": entry.get("log", ""),
                "command": entry.get("command", ""),
                "output": bytearray(entry.get("output") or b""),
                "cursor": int(entry.get("cursor", 0)),
                "max_bytes": int(entry.get("max_bytes", 100_000)),
            }
            if proc_state is None:
                self._jobs[task_id] = _Job(
                    None, status=entry.get("status", 0), **common
                )
                continue
            proc = await self.runtime.attach_exec(proc_state)
            raw_remaining = entry.get("remaining_timeout")
            remaining = float(raw_remaining) if raw_remaining is not None else None
            job = _Job(
                proc,
                status=entry.get("status"),
                timeout=remaining or 0.0,
                started_at=now,
                **common,
            )
            self._start_job_collector(job, remaining)
            self._jobs[task_id] = job

    def start_job(
        self,
        process: RuntimeProcess,
        *,
        command: str = "",
        log: str = "",
        timeout: float = 0.0,
        max_bytes: int = 100_000,
    ) -> tuple[str, _Job]:
        task_id = uuid.uuid4().hex
        job = _Job(
            process,
            log=log,
            command=command,
            max_bytes=max_bytes,
            timeout=timeout,
            started_at=asyncio.get_running_loop().time(),
        )
        self._start_job_collector(job, timeout if timeout > 0 else None)
        self._jobs[task_id] = job
        return task_id, job

    async def aclose(self, *, abandon: bool = False) -> None:
        if self._shell is not None:
            if abandon:
                await self._shell.abandon()
            else:
                await self._shell.terminate()
            self._shell = None
        for job in self._jobs.values():
            if job.status is None and job.process is not None:
                if abandon:
                    await job.process.abandon()
                else:
                    await job.process.terminate()
            if job.done is not None:
                job.done.cancel()
        await asyncio.gather(
            *(job.done for job in self._jobs.values() if job.done is not None),
            return_exceptions=True,
        )

    async def _background(
        self, command: str, timeout: float, cwd: str | None = None
    ) -> str:
        log = self.runtime.temp_path(f"vf-bg-{uuid.uuid4().hex[:8]}.log")
        process = await start_shell(self.runtime, command, {}, cwd=cwd)
        task_id, job = self.start_job(
            process, command=command, log=log, timeout=timeout
        )
        return f"task_id: {task_id}\nstatus: running\noutput_path: {job.log}\nRead output_path for the latest output (last 100000 bytes)"

    async def _persistent_bash(
        self, command: str, timeout: float | None, cwd: str | None = None
    ) -> str:
        async with self._shell_lock:
            if self._shell is None or await self._shell.poll() is not None:
                self._shell = await self.runtime.exec(
                    [
                        "bash",
                        "--noprofile",
                        "--norc",
                        "-c",
                        "exec bash --noprofile --norc 2>&1",
                    ],
                    {},
                )
                cwd = cwd or self._pending_cwd or self._cwd
                self._shell_buffer = b""
            cwd = cwd or self._pending_cwd
            self._pending_cwd = None
            if cwd:
                command = f"cd -- {shlex.quote(cwd)} && {command}"
            marker = "__vf_" + uuid.uuid4().hex + ":"
            payload = (
                f"eval -- {shlex.quote(command)}; printf '\\n{marker}%s\\n' \"$?\"\n"
            ).encode()
            await write_chunks(self._shell, payload)
            truncated = False
            try:
                async with asyncio.timeout(timeout):
                    while True:
                        marker_at = self._shell_buffer.find(marker.encode())
                        if marker_at >= 0:
                            end = self._shell_buffer.find(b"\n", marker_at)
                            if end >= 0:
                                content = (
                                    self._shell_buffer[:marker_at]
                                    .decode(errors="replace")
                                    .rstrip("\n")
                                )
                                status = self._shell_buffer[
                                    marker_at + len(marker) : end
                                ].decode()
                                self._shell_buffer = self._shell_buffer[end + 1 :]
                                if truncated:
                                    content = "[Earlier output truncated]\n" + content
                                return f"{content}\n[Command finished with exit code {status}]"
                        self._shell_buffer += await anext(self._shell.stdout)
                        if len(self._shell_buffer) > 1024 * 1024:
                            self._shell_buffer = self._shell_buffer[-1024 * 1024 :]
                            truncated = True
            except (TimeoutError, StopAsyncIteration):
                await self._shell.kill()
                self._shell = None
                return "error: persistent shell stopped or timed out; the next call starts a fresh shell"

    def _is_disabled(self, call_name: str) -> bool:
        return any(
            fnmatch.fnmatchcase(call_name, pattern) for pattern in self.disabled_tools
        )

    async def _exec_bash(self, args: _Shell) -> str:
        spec = self._spec
        if spec.default_timeout is not None:
            timeout = spec.default_timeout
        elif args.timeoutMs is not None:
            timeout = args.timeoutMs / 1000
        elif spec.timeout_unit_ms and "timeout" in args.model_fields_set:
            timeout = args.timeout / 1000
        else:
            timeout = args.timeout
        cwd = (args.cwd if spec.allow_cwd else None) or self._cwd or None
        if args.run_in_background and spec.allow_background:
            return await self._background(args.command, timeout, cwd=cwd)
        if spec.persistent_shell:
            return await self._persistent_bash(args.command, timeout or None, args.cwd)
        try:
            async with asyncio.timeout(timeout or None):
                result = await run_shell(self.runtime, args.command, {}, cwd=cwd)
            content = result.stdout + result.stderr
            if result.exit_code and spec.exit_code_format != "none":
                if spec.exit_code_format == "prefix":
                    return f"exit_code: {result.exit_code}\n{content}"
                return (
                    f"{content}\n[Command finished with exit code {result.exit_code}]"
                )
            return content
        except TimeoutError:
            return f"error: {spec.timeout_noun} timed out after {timeout:g} seconds"

    async def _exec_openclaw_exec(self, args: _OpenClawExec) -> str:
        process = await self.runtime.exec(
            [
                "bash",
                "-c",
                _OPENCLAW_WORKER,
                "openclaw",
                args.workdir or "",
                "pty" if args.pty else "pipe",
            ],
            args.env,
        )
        raw = args.command.encode()
        for offset in range(0, len(raw), 49152):
            await process.write(base64.b64encode(raw[offset : offset + 49152]) + b"\n")
        await process.write(b".\n")
        session_id, job = self.start_job(
            process,
            command=args.command,
            timeout=args.timeoutSeconds,
            max_bytes=1024 * 1024,
        )
        await job.wait_for(
            0 if args.background else None if args.awaitResults else args.yieldMs / 1000
        )
        return json.dumps(self._openclaw_session_result(job, session_id))

    @staticmethod
    def _openclaw_session_result(
        job: _Job, session_id: str, *, log: _ProcessManage | None = None
    ) -> dict[str, Any]:
        if log is None:
            content = bytes(job.output[job.cursor :]).decode(errors="replace")
            job.cursor = len(job.output)
        else:
            content = job.tail(log.offset, log.limit)
        return {
            "sessionId": session_id,
            "status": job.state,
            "exitCode": job.status,
            "output": content,
        }

    async def _exec_openclaw_process(self, args: _ProcessManage) -> str:
        sessions = self._jobs
        if args.action == "list":
            return json.dumps(
                {
                    "sessions": [
                        {
                            "sessionId": key,
                            "command": job.command,
                            "running": job.status is None,
                        }
                        for key, job in sessions.items()
                    ]
                }
            )
        sid = args.session_id or ""
        if sid not in sessions:
            raise ValueError("unknown sessionId")
        job = sessions[sid]
        if args.action in {"kill", "remove"}:
            await job.stop()
        if args.action in {"clear", "remove"}:
            if job.status is None:
                raise ValueError("cannot clear a running session")
            del sessions[sid]
            return json.dumps({"sessionId": sid, "status": "removed"})
        if args.action in {"write", "send-keys", "submit", "paste"}:
            if job.status is not None or job.process is None:
                raise ValueError("session has exited")
            data = args.data.encode()
            if args.action == "submit":
                data = b"\r"
            elif args.action == "paste":
                data = args.text.encode()
                if args.bracketed:
                    data = b"\x1b[200~" + data + b"\x1b[201~"
            elif args.action == "send-keys":
                pieces = []
                for key in args.keys:
                    if key in _NAMED_KEYS:
                        pieces.append(_NAMED_KEYS[key])
                    elif (
                        key.startswith("C-")
                        and len(key) == 3
                        and "@" <= key[-1].upper() <= "_"
                    ):
                        pieces.append(chr(ord(key[-1].upper()) & 31))
                    elif len(key) == 1:
                        pieces.append(key)
                    else:
                        raise ValueError(f"unsupported key {key!r}; use literal or hex")
                data = (
                    "".join(pieces).encode()
                    + bytes.fromhex("".join(args.hex))
                    + args.literal.encode()
                )
            await job.process.write(
                base64.b64encode(data) + b"\n" + (b".\n" if args.eof else b"")
            )
        if args.action == "poll":
            await job.wait_for(min(args.timeout, 30000) / 1000)
        return json.dumps(
            self._openclaw_session_result(
                job, sid, log=args if args.action == "log" else None
            )
        )

    async def _exec_mini_swe_bash(self, raw_args: dict[str, Any]) -> str:
        command = raw_args.get("command")
        if not isinstance(command, str):
            raise TypeError("remote environment requires a bash command")
        if raw_args.get("combine_output"):
            command = "exec 2>&1\n" + command
        env = raw_args.get("env") or {}
        if not isinstance(env, dict) or any(
            not isinstance(k, str) or not isinstance(v, str) for k, v in env.items()
        ):
            raise TypeError("remote command environment must contain strings")
        try:
            async with asyncio.timeout(raw_args.get("timeout") or 86400):
                result = await run_shell(
                    self.runtime,
                    command,
                    env,
                    shell="sh",
                    cwd=raw_args.get("cwd") or None,
                )
            output = {
                "stdout": result.stdout,
                "stderr": result.stderr,
                "returncode": result.exit_code,
                "exception_info": "",
            }
        except TimeoutError:
            output = {
                "stdout": "",
                "stderr": "",
                "returncode": -1,
                "exception_info": "Command timed out",
            }
        return json.dumps({"_vf_shell_result": True, **output})

    async def _exec_process_manage(self, args: _ProcessManage) -> str:
        if args.action == "list":
            return json.dumps(
                {
                    "sessions": [
                        {
                            "session_id": key,
                            "command": job.command,
                            "status": job.state,
                            "exit_code": job.status,
                        }
                        for key, job in self._jobs.items()
                    ]
                }
            )
        job = self._jobs.get(args.session_id or "")
        if job is None:
            return json.dumps({"error": f"session {args.session_id!r} not found"})
        if args.action == "kill":
            await job.stop(wait=5)
        elif args.action == "wait":
            await job.wait_for(args.timeout or None)
        elif args.action in {"write", "submit"} and job.process is not None:
            payload = args.data + ("\n" if args.action == "submit" else "")
            await write_chunks(job.process, payload.encode())
        elif args.action == "close" and job.process is not None:
            await job.process.kill()
        if args.action == "poll":
            new = job.output[job.cursor :].decode(errors="replace")
            job.cursor = len(job.output)
            return json.dumps(
                {"status": job.state, "exit_code": job.status, "output": new}
            )
        return json.dumps(
            {
                "status": job.state,
                "exit_code": job.status,
                "output": job.tail(args.offset, args.limit),
            }
        )

    async def _exec_directory(self, args: _Directory) -> str:
        if args.cd is None:
            res = await run_shell(self.runtime, "pwd -P", {}, cwd=self._cwd or None)
            return res.stdout.strip()
        target = args.cd
        res = await run_shell(
            self.runtime,
            f"cd -- {shlex.quote(target)} && pwd -P",
            {},
            cwd=self._cwd or None,
        )
        if res.exit_code != 0:
            return f"error: {res.stderr.strip() or f'cannot cd to {target}'}"
        self._cwd = res.stdout.strip()
        self._pending_cwd = self._cwd
        return self._cwd

    async def __call__(self, call: ToolCall) -> ToolMessage:
        if self._is_disabled(call.name):
            return ToolMessage(
                tool_call_id=call.id,
                name=call.name,
                content=f"error: tool {call.name!r} is disabled",
            )
        if self.harness == "mini_swe_agent":
            if call.name != "bash":
                raise ValueError("remote environment requires a bash command")
            return ToolMessage(
                tool_call_id=call.id,
                name=call.name,
                content=await self._exec_mini_swe_bash(
                    json.loads(call.arguments or "{}")
                ),
            )
        name = call.name.lower()
        entry = _SHELL_OPERATIONS.get(name)
        if entry is None:
            return ToolMessage(
                tool_call_id=call.id,
                name=call.name,
                content=f"error: no remote implementation for tool {call.name!r}",
            )
        schema, operation = entry
        content: str
        try:
            args = schema.model_validate_json(call.arguments or "{}")
            if operation == "bash":
                assert isinstance(args, _Shell)
                content = await self._exec_bash(args)
            elif operation == "openclaw_exec":
                assert isinstance(args, _OpenClawExec)
                content = await self._exec_openclaw_exec(args)
            elif operation == "directory":
                assert isinstance(args, _Directory)
                content = await self._exec_directory(args)
            elif operation in {"task_output", "task_stop"}:
                assert isinstance(args, _Task)
                job = self._jobs.get(args.task_id)
                if job is None:
                    content = f"error: task {args.task_id!r} not found"
                else:
                    if operation == "task_stop":
                        await job.stop(wait=args.timeout / 1000)
                    elif args.block:
                        await job.wait_for(args.timeout / 1000)
                    content = f"task_id: {args.task_id}\nstatus: {job.state}\nexit_code: {job.status}\n{job.output.decode(errors='replace')}"
            elif operation in {"task_list", "wait"}:
                task_id = args.task_id if isinstance(args, _Wait) else None
                if isinstance(args, _Wait):
                    jobs = (
                        ([self._jobs[task_id]] if task_id in self._jobs else [])
                        if task_id
                        else list(self._jobs.values())
                    )
                    pending = [
                        j.done for j in jobs if j.done is not None and not j.done.done()
                    ]
                    if pending:
                        await asyncio.wait(
                            pending,
                            timeout=args.timeout,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                content = json.dumps(
                    {
                        key: {"status": job.state, "exit_code": job.status}
                        for key, job in self._jobs.items()
                        if task_id is None or key == task_id
                    }
                )
            elif operation == "process_manage":
                assert isinstance(args, _ProcessManage)
                if self.harness == "openclaw":
                    content = await self._exec_openclaw_process(args)
                else:
                    content = await self._exec_process_manage(args)
            else:
                content = f"error: unsupported operation {operation!r}"
        except (ValidationError, ValueError) as error:
            content = f"error: invalid arguments for {call.name}: {error}"
        return ToolMessage(tool_call_id=call.id, name=call.name, content=content)
