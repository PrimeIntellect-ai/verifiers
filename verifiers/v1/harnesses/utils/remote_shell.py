"""Workspace shell/process execution for split harnesses.

Every file, search, patch, image, notebook, PDF, todo, and plan tool runs natively
inside the Harness VM against the mounted workspace (FUSE on Prime, shared Docker
volume on Docker). Only arbitrary shell / process / background-job tools execute
remotely in the Workspace VM through `WorkspaceShellTools`.
"""

from __future__ import annotations

import asyncio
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

_JOB_MAX_BYTES = 100_000


async def write_chunks(
    process: RuntimeProcess, data: bytes, *, chunk_size: int = 65536
) -> None:
    """Write `data` to `process` stdin in bounded chunks."""
    for offset in range(0, len(data), chunk_size):
        await process.write(data[offset : offset + chunk_size])


def _with_cwd(command: str, cwd: str | None) -> str:
    return f"cd -- {shlex.quote(cwd)} && {command}" if cwd else command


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
    command: str = Field(validation_alias=AliasChoices("command", "cmd", "CommandLine"))
    cwd: str | None = Field(
        default=None, validation_alias=AliasChoices("cwd", "workdir", "Cwd")
    )
    timeout: float = Field(
        default=300,
        ge=0,
        validation_alias=AliasChoices("timeout", "timeoutSeconds"),
    )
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
        "close",
        "clear",
        "remove",
    ]
    session_id: str | None = Field(
        default=None, validation_alias=AliasChoices("session_id", "sessionId")
    )
    timeout: float = Field(default=30, ge=0)
    offset: int | None = Field(default=None, ge=0)
    limit: int = Field(default=200, ge=0)


class _Wait(_Arguments):
    timeout: int = Field(gt=0, le=90)
    task_id: str | None = None


@dataclass
class _Job:
    log: str
    pid_file: str
    exit_file: str
    command: str = ""
    cursor: int = 0
    status: int | None = None

    @property
    def state(self) -> str:
        return "running" if self.status is None else "completed"


@dataclass(frozen=True)
class _ShellHarnessSpec:
    shell_tools: frozenset[str]
    timeout_unit_ms: bool = False


_SHELL_SPECS: dict[str, _ShellHarnessSpec] = {
    "bash": _ShellHarnessSpec(shell_tools=frozenset({"bash"})),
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
    "antigravity": _ShellHarnessSpec(
        shell_tools=frozenset({"run_command"}),
    ),
    "deepseek": _ShellHarnessSpec(
        shell_tools=frozenset({"bash", "working_directory"}),
    ),
    "opencode": _ShellHarnessSpec(
        shell_tools=frozenset({"shell"}),
        timeout_unit_ms=True,
    ),
    "openclaw": _ShellHarnessSpec(shell_tools=frozenset({"exec", "process"})),
    "mini_swe_agent": _ShellHarnessSpec(shell_tools=frozenset({"bash"})),
    "hermes_agent": _ShellHarnessSpec(
        shell_tools=frozenset({"terminal", "process", "process_manage"}),
    ),
    "stirrup": _ShellHarnessSpec(shell_tools=frozenset({"code_exec"})),
}


_SHELL_OPERATIONS: dict[str, tuple[type[_Arguments], str]] = {
    "bash": (_Shell, "bash"),
    "shell": (_Shell, "bash"),
    "terminal": (_Shell, "bash"),
    "code_exec": (_Shell, "bash"),
    "exec": (_Shell, "bash"),
    "run_command": (_Shell, "bash"),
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
    timeout: float | None = None
    _spec: _ShellHarnessSpec = field(init=False, repr=False)
    _cwd: str = ""
    _jobs: dict[str, _Job] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._spec = _SHELL_SPECS[self.harness]
        if not self.native_tools:
            self.native_tools = self._spec.shell_tools

    async def checkpoint(self) -> dict[str, Any] | None:
        return {"cwd": self._cwd} if self._cwd else None

    async def reattach(self) -> None:
        return None

    async def restore(self, state: dict[str, Any]) -> None:
        self._cwd = str(state.get("cwd") or "")

    async def aclose(self, *, abandon: bool = False) -> None:
        if abandon:
            return
        for job in self._jobs.values():
            if job.status is None:
                with contextlib.suppress(Exception):
                    await self._kill_job(job)

    async def _poll_job(self, job: _Job) -> int | None:
        if job.status is not None:
            return job.status
        with contextlib.suppress(Exception):
            raw = (await self.runtime.read(job.exit_file)).decode().strip()
            if raw:
                job.status = int(raw)
        return job.status

    async def _wait_job(self, job: _Job, timeout: float | None) -> int | None:
        deadline = (
            asyncio.get_running_loop().time() + timeout if timeout is not None else None
        )
        while await self._poll_job(job) is None:
            if deadline is not None:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    break
                await asyncio.sleep(min(0.2, remaining))
            else:
                await asyncio.sleep(0.2)
        return job.status

    async def _read_job_output(self, job: _Job) -> str:
        with contextlib.suppress(Exception):
            data = await self.runtime.read(job.log)
            if len(data) > _JOB_MAX_BYTES:
                data = data[-_JOB_MAX_BYTES:]
            return data.decode(errors="replace")
        return ""

    async def _kill_job(self, job: _Job) -> None:
        if job.status is not None:
            return
        pid_q = shlex.quote(job.pid_file)
        exit_q = shlex.quote(job.exit_file)
        await self.runtime.run(
            [
                "sh",
                "-c",
                (
                    f"if [ -s {pid_q} ]; then pid=$(cat {pid_q}); "
                    'kill -TERM -"$pid" "$pid" 2>/dev/null || true; '
                    'sleep 0.2; kill -KILL -"$pid" "$pid" 2>/dev/null || true; fi; '
                    f'[ -f {exit_q} ] || printf "%s\\n" -9 > {exit_q}'
                ),
            ],
            {},
        )
        await self._poll_job(job)

    async def _background(
        self, command: str, timeout: float, cwd: str | None = None
    ) -> tuple[str, _Job]:
        task_id = uuid.uuid4().hex
        prefix = self.runtime.temp_path(f"vf-bg-{task_id[:8]}")
        log = f"{prefix}.log"
        pid_file = f"{prefix}.pid"
        exit_file = f"{prefix}.exit"
        script_file = f"{prefix}.sh"
        body = _with_cwd(command, cwd)
        await self.runtime.write(script_file, (body + "\n").encode())
        # Run in the workspace with file-backed PID and exit-code tracking so
        # background jobs hold no host stream and survive VM checkpoints.
        runner = (
            f"bash {shlex.quote(script_file)} & pid=$!; "
            f'printf "%s\\n" "$pid" > {shlex.quote(pid_file)}; '
            f'wait "$pid"; rc=$?; '
            f'printf "%s\\n" "$rc" > {shlex.quote(exit_file)}; '
            f"rm -f {shlex.quote(script_file)}"
        )
        if timeout > 0:
            runner = (
                f"bash {shlex.quote(script_file)} & pid=$!; "
                f'printf "%s\\n" "$pid" > {shlex.quote(pid_file)}; '
                f'(sleep {timeout:g}; kill -TERM "$pid" 2>/dev/null || true; '
                f'sleep 0.2; kill -KILL "$pid" 2>/dev/null || true) & watcher=$!; '
                f'wait "$pid"; rc=$?; '
                f'kill "$watcher" 2>/dev/null || true; '
                f'printf "%s\\n" "$rc" > {shlex.quote(exit_file)}; '
                f"rm -f {shlex.quote(script_file)}"
            )
        await self.runtime.run_background(["sh", "-c", runner], {}, log)
        job = _Job(
            log=log,
            pid_file=pid_file,
            exit_file=exit_file,
            command=command,
        )
        self._jobs[task_id] = job
        return task_id, job

    def _is_disabled(self, call_name: str) -> bool:
        return any(
            fnmatch.fnmatchcase(call_name, pattern) for pattern in self.disabled_tools
        )

    async def _exec_bash(self, args: _Shell) -> str:
        spec = self._spec
        if args.timeoutMs is not None:
            timeout = args.timeoutMs / 1000
        elif spec.timeout_unit_ms and "timeout" in args.model_fields_set:
            timeout = args.timeout / 1000
        else:
            timeout = args.timeout
        cwd = args.cwd or self._cwd or None
        if args.run_in_background:
            task_id, job = await self._background(args.command, timeout, cwd=cwd)
            if self.harness == "openclaw":
                return json.dumps(
                    {
                        "sessionId": task_id,
                        "status": job.state,
                        "exitCode": job.status,
                        "output": "",
                    }
                )
            return (
                f"task_id: {task_id}\nstatus: running\noutput_path: {job.log}\n"
                f"Read output_path for the latest output (last {_JOB_MAX_BYTES} bytes)"
            )
        try:
            async with asyncio.timeout(timeout or None):
                result = await run_shell(self.runtime, args.command, {}, cwd=cwd)
            content = result.stdout + result.stderr
            if self.harness == "openclaw":
                return json.dumps(
                    {
                        "status": "completed",
                        "exitCode": result.exit_code,
                        "output": content,
                    }
                )
            if result.exit_code:
                return (
                    f"{content}\n[Command finished with exit code {result.exit_code}]"
                )
            return content
        except TimeoutError:
            return f"error: command timed out after {timeout:g} seconds"

    async def _exec_mini_swe_bash(self, raw_args: dict[str, Any]) -> str:
        command = raw_args.get("command")
        if not isinstance(command, str):
            raise TypeError("remote environment requires a bash command")
        command = "exec 2>&1\n" + command
        timeout = raw_args.get("timeout") or self.timeout or 86400
        try:
            async with asyncio.timeout(timeout):
                result = await run_shell(
                    self.runtime,
                    command,
                    {},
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
        is_openclaw = self.harness == "openclaw"
        if args.action == "list":
            if is_openclaw:
                sessions = []
                for key, job in self._jobs.items():
                    await self._poll_job(job)
                    sessions.append(
                        {
                            "sessionId": key,
                            "command": job.command,
                            "running": job.status is None,
                        }
                    )
                return json.dumps({"sessions": sessions})
            sessions = []
            for key, job in self._jobs.items():
                await self._poll_job(job)
                sessions.append(
                    {
                        "session_id": key,
                        "command": job.command,
                        "status": job.state,
                        "exit_code": job.status,
                    }
                )
            return json.dumps({"sessions": sessions})
        sid = args.session_id or ""
        job = self._jobs.get(sid)
        if job is None:
            return json.dumps({"error": f"session {args.session_id!r} not found"})
        if args.action in {"kill", "close", "remove"}:
            await self._kill_job(job)
        if args.action in {"clear", "remove"}:
            await self._poll_job(job)
            if job.status is None:
                return json.dumps({"error": "cannot clear a running session"})
            del self._jobs[sid]
            return json.dumps(
                {"sessionId" if is_openclaw else "session_id": sid, "status": "removed"}
            )
        if args.action == "wait":
            await self._wait_job(job, args.timeout or None)
        elif args.action == "poll":
            if is_openclaw and args.timeout:
                await self._wait_job(job, min(args.timeout, 30000) / 1000)
            else:
                await self._poll_job(job)
        else:
            await self._poll_job(job)
        text = await self._read_job_output(job)
        if args.action == "poll":
            output = text[job.cursor :]
            job.cursor = len(text)
        else:
            lines = text.splitlines()
            start = (
                args.offset
                if args.offset is not None
                else max(0, len(lines) - args.limit)
            )
            output = "\n".join(lines[start : start + args.limit])
        if is_openclaw:
            return json.dumps(
                {
                    "sessionId": sid,
                    "status": job.state,
                    "exitCode": job.status,
                    "output": output,
                }
            )
        return json.dumps(
            {"status": job.state, "exit_code": job.status, "output": output}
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
                        await self._kill_job(job)
                    elif args.block:
                        await self._wait_job(job, args.timeout / 1000)
                    else:
                        await self._poll_job(job)
                    output = await self._read_job_output(job)
                    content = f"task_id: {args.task_id}\nstatus: {job.state}\nexit_code: {job.status}\n{output}"
            elif operation in {"task_list", "wait"}:
                task_id = args.task_id if isinstance(args, _Wait) else None
                if isinstance(args, _Wait):
                    targets = (
                        [self._jobs[task_id]]
                        if task_id and task_id in self._jobs
                        else list(self._jobs.values())
                    )
                    deadline = asyncio.get_running_loop().time() + args.timeout
                    while targets:
                        done = False
                        for job in targets:
                            if await self._poll_job(job) is not None:
                                done = True
                        if done:
                            break
                        remaining = deadline - asyncio.get_running_loop().time()
                        if remaining <= 0:
                            break
                        await asyncio.sleep(min(0.2, remaining))
                status_map: dict[str, dict[str, Any]] = {}
                for key, job in self._jobs.items():
                    if task_id is None or key == task_id:
                        await self._poll_job(job)
                        status_map[key] = {"status": job.state, "exit_code": job.status}
                content = json.dumps(status_map)
            elif operation == "process_manage":
                assert isinstance(args, _ProcessManage)
                content = await self._exec_process_manage(args)
            else:
                content = f"error: unsupported operation {operation!r}"
        except (ValidationError, ValueError) as error:
            content = f"error: invalid arguments for {call.name}: {error}"
        return ToolMessage(tool_call_id=call.id, name=call.name, content=content)
