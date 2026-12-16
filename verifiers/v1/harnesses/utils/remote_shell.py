"""Execute shell commands and manage background jobs in the workspace."""

from __future__ import annotations

import asyncio
import fnmatch
import json
import posixpath
import re
import shlex
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from verifiers.v1.harnesses.utils.compaction import TOOL_OUTPUT_MAX_BYTES
from verifiers.v1.runtimes import DockerBackend, PrimeBackend, Runtime, base
from verifiers.v1.runtimes.runtime import run_control
from verifiers.v1.types import ToolCall, ToolMessage

# Leave room for the job identifier, status and exit code inside the tool
# message budget. Escaping can expand the output further (see _shell_result).
_JOB_MAX_BYTES = TOOL_OUTPUT_MAX_BYTES - 256
# A background descendant can hold the provider's pipes indefinitely. Give
# process substitutions half a second to finish, then drain any remaining
# output inside the workspace so the job can keep writing without SIGPIPE.
_DRAIN_BACKGROUND = r"""
cat=$(command -pv cat) || exec "$@"
relay() {
    set +e
    "$cat" <&0 &
    copy=$!
    trap 'kill "$copy" 2>/dev/null; wait "$copy" 2>/dev/null; exec "$cat" >/dev/null 2>&1' USR1
    wait "$copy"
}
# Keep the two streams separate. Only the command should inherit both writers.
exec 3> >(relay)
out=$!
exec 4> >(relay 3>&- >&2)
err=$!
status=0
"$@" >&3 2>&4 3>&- 4>&- || status=$?
exec 3>&- 4>&-
for _ in {1..10}; do
    kill -0 "$out" "$err" 2>/dev/null || exit "$status"
    command -p sleep .05
done
if kill -USR1 "$out" "$err" 2>/dev/null; then
    echo '[A background process is still running. Later output is omitted.]' >&2
fi
exit "$status"
"""

# Used by both the timeout watchdog and an explicit stop. Include descendants
# when setsid is unavailable in the workspace.
_STOP_JOB = """
for signal in TERM KILL; do
    kill -"$signal" -"$pid" "$pid" 2>/dev/null || true
    pkill -"$signal" -P "$pid" 2>/dev/null || true
    if [ "$signal" = TERM ]; then sleep 0.2; fi
done
"""
# Check the stop marker in sh before Bash can run BASH_ENV. exec
# preserves the published PID and process group across startup.
_JOB_RUNNER = f"""
group=
if command -v setsid >/dev/null 2>&1; then group=setsid; fi
$group sh -c '
    echo "$$" > "$1" || exit 1
    [ ! -d "$1.stop" ] || exit 143
    exec bash "$2"
' sh "$1" "$2" &
pid=$!
if [ "$4" != 0 ]; then
    (
        trap 'kill "$!" 2>/dev/null; wait "$!" 2>/dev/null; exit' TERM
        sleep "$4" & wait "$!"
        trap '' TERM
        {_STOP_JOB}
    ) & watcher=$!
fi
rc=0
wait "$pid" || rc=$?
if [ "$4" != 0 ]; then
    kill "$watcher" 2>/dev/null || true
    wait "$watcher" 2>/dev/null || true
fi
printf "%s\\n" "$rc" > "$3"
rm -f "$2"
"""
# Read all active exit files in one exec. A single-job poll can also return
# the new log bytes. Never wait for a writer if a job replaced a file with a pipe.
_JOB_QUERY = r"""
log=$1; limit=$2; cursor=$3; shift 3
for file do
    code=
    if [ -e "$file" ]; then
        [ -f "$file" ] && code=$(head -c 32 < "$file") || exit 1
    fi
    printf '%s\0' "$code"
done
[ -f "$log" ] || exit 0
size=$(wc -c < "$log") || exit 1
start=$((size - limit))
if [ "$start" -lt "$cursor" ]; then start=$cursor; fi
printf '%s\n' "$size"
if [ "$start" -lt "$size" ]; then
    tail -c "+$((start + 1))" "$log" | head -c "$((size - start))"
fi
"""


def _with_cwd(command: str, cwd: str | None) -> str:
    return f"cd -- {shlex.quote(cwd)} || exit 1\n{command}" if cwd else command


async def collect_tool_output(stream: AsyncIterator[bytes]) -> bytearray:
    """Keep the beginning and end of the stream within the tool output budget."""
    data = bytearray()
    size = 0
    half = _JOB_MAX_BYTES // 2
    async for chunk in stream:
        size += len(chunk)
        data.extend(chunk)
        del data[half:-half]
    if size > len(data):
        note = f"\n[... output truncated from {size} bytes ...]\n".encode()
        keep = (_JOB_MAX_BYTES - len(note)) // 2
        data[keep:-keep] = note
    return data


def _shell_result(output: str, **fields: Any) -> str:
    """Keep the exit status and valid JSON even when escaping expands the output."""
    while (
        len(encoded := json.dumps({"output": output, **fields})) > TOOL_OUTPUT_MAX_BYTES
    ):
        excess = len(encoded) - TOOL_OUTPUT_MAX_BYTES
        keep = max(len(output) // 4, (len(output) - excess - 32) // 2)
        if keep < 1:
            break
        output = output[:keep] + "\n[... output truncated ...]\n" + output[-keep:]
    return encoded


async def run_shell(
    runtime: Runtime,
    command: str,
    env: dict[str, str],
    *,
    shell: str = "bash",
    cwd: str | None = None,
):
    """Run a shell command, piping oversized scripts on stdin to avoid MAX_ARG_STRLEN."""
    backend = getattr(runtime, "backend", None)
    if isinstance(backend, (PrimeBackend, DockerBackend)):
        # A missing workdir should fail the tool, not process startup. An
        # explicit absolute cwd can then repair it, even in an oversized script.
        cwd = posixpath.join(backend.config.workdir or "/", cwd or "")
    else:
        backend = None
    command = _with_cwd(command, cwd)
    data = command.encode()
    if len(data) <= 65536:
        argv = [shell, "-c", "exec </dev/null\n" + command]
        stdin = b""
    else:
        # Parse the complete script before executing it. A command reading
        # stdin must see EOF, not consume the rest of the script or block.
        argv = [shell, "-s"]
        stdin = b"{ :\n" + data + b"\n\n} </dev/null\nexit $?\n"
    # Keep ordinary commands, including && and 2>&1, on the direct path.
    if shell == "bash" and re.search(r"(?<![&<>])&(?![&>])|[<>]\(", command):
        argv = [shell, "-c", _DRAIN_BACKGROUND, "vf-shell", *argv]
    # Retain a process handle to stop the guest on timeout. Dropping the
    # Docker CLI alone would leave the command running.
    if backend is not None:
        process = await backend.exec(runtime, argv, env, working_dir="/")
    else:
        process = await runtime.exec(argv, env)
    return await base.collect_process(process, collect=collect_tool_output, stdin=stdin)


class _ShellFailure(Exception):
    """A failed workspace operation with its model-facing output."""


class _Arguments(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True, populate_by_name=True)


class _Shell(_Arguments):
    command: str = Field(validation_alias=AliasChoices("command", "cmd", "CommandLine"))
    cwd: str | None = Field(
        default=None, validation_alias=AliasChoices("cwd", "workdir", "Cwd")
    )
    env: dict[str, str] = Field(default_factory=dict)
    timeout: float | None = Field(
        default=None,
        ge=0,
        validation_alias=AliasChoices("timeout", "timeoutSeconds"),
    )
    timeoutMs: int | None = Field(default=None, gt=0)
    run_in_background: bool = Field(
        default=False, validation_alias=AliasChoices("run_in_background", "background")
    )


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


_TASKS = {
    "Bash": _Shell,
    "TaskOutput": _Task,
    "TaskStop": _Task,
    "TaskList": _Arguments,
}
_SHELL_TOOLS: dict[str, dict[str, type[_Arguments]]] = {
    "bash": {"bash": _Shell},
    "claude_code": {**_TASKS, "KillShell": _Task},
    "kimi_code": {**_TASKS, "WaitFor": _Wait},
    "pi": {"bash": _Shell},
    "antigravity": {"run_command": _Shell},
    "deepseek": {"bash": _Shell},
    "opencode": {"shell": _Shell},
    "openclaw": {"exec": _Shell, "process": _ProcessManage},
    "mini_swe_agent": {"bash": _Shell},
    "hermes_agent": {
        "terminal": _Shell,
        "process": _ProcessManage,
        "process_manage": _ProcessManage,
    },
    "stirrup": {"code_exec": _Shell},
}
_TIMEOUT_MS_HARNESSES = frozenset({"claude_code", "opencode"})


def shell_tool_names(harness: str) -> frozenset[str]:
    """Tools whose calls must run in the workspace."""
    return frozenset(_SHELL_TOOLS[harness])


# Normalize plugin argument spellings (file_path, filePath, Path, Cwd, ...).
_PATH_KEYS = {
    "filepath",
    "path",
    "notebookpath",
    "directory",
    "dir",
    "root",
    "cwd",
    "workspace",
    "target",
}
_PATCH_KEYS = {"patch", "patchtext", "input"}
_WRITE_KEYS = _PATCH_KEYS | {
    "oldstr",
    "newstr",
    "oldstring",
    "newstring",
    "content",
    "contents",
    "text",
    "edits",
    "newsource",
}
_PATCH_HEADERS = {"Add File", "Update File", "Delete File", "Move to", "Move File"}
_READ_ONLY_TOOL_NAMES = {
    "read",
    "read_file",
    "view",
    "cat",
    "glob",
    "grep",
    "rg",
    "ripgrep",
    "search",
    "find",
    "find_by_name",
    "grep_search",
    "list",
    "ls",
    "list_dir",
    "list_directory",
    "view_file",
    "view_file_outline",
    "view_code_item",
}


async def validate_workspace_tool_paths(
    arguments: str | dict[str, Any] | None,
    workspace_root: str,
    *,
    tool_name: str | None = None,
    allowed_roots: tuple[str, ...] = (),
    check_volume: Callable[[dict[str, str]], Awaitable[bool]] | None = None,
) -> str | None:
    """Confine native file tools to the mount and read-only skill directories."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return None
    if not isinstance(arguments, dict):
        return None

    read_only = (tool_name or "").lower() in _READ_ONLY_TOOL_NAMES
    paths: list[str] = []
    for name, value in arguments.items():
        key = name.replace("_", "").lower()
        if key in _WRITE_KEYS:
            read_only = False
        if not isinstance(value, str) or not value:
            continue
        if key in _PATH_KEYS:
            paths.append(value)
        elif key in _PATCH_KEYS and (
            key != "input" or "***" in value or tool_name == "apply_patch"
        ):
            before = len(paths)
            update_line = None
            for index, line in enumerate(value.split("\n")):
                marker = line.lstrip()
                if not marker.startswith("***"):
                    continue
                header, _, target = marker[3:].partition(":")
                op = " ".join(header.split())
                # A space marks unchanged text inside an update. Some tools
                # also accept an indented Move to immediately after its header.
                if (
                    update_line is not None
                    and line.startswith(" ")
                    and (op != "Move to" or index != update_line + 1)
                ):
                    continue
                if op in {"Begin Patch", "End Patch", "End of File"}:
                    continue
                if op != "Move to":
                    update_line = index if op == "Update File" else None
                endpoints = target.split("->") if op == "Move File" else [target]
                if (
                    op not in _PATCH_HEADERS
                    or (op == "Move File" and len(endpoints) != 2)
                    or not all(path.strip() for path in endpoints)
                ):
                    return "access denied: unrecognized patch header"
                paths.extend(path.strip() for path in endpoints)
            if len(paths) == before:
                return "access denied: no patch path"

    roots = (workspace_root, *allowed_roots) if read_only else (workspace_root,)
    volume_paths = {}
    for raw in paths:
        path = posixpath.join(workspace_root, raw)
        target = PurePosixPath(posixpath.normpath(path))
        root = next((r for r in roots if target.is_relative_to(r)), None)
        if not root or raw.startswith("~") or "\x00" in raw:
            return (
                f"access denied: path {raw!r} is outside workspace {workspace_root!r}"
            )
        # Docker resolves links in the harness mount namespace. FUSE confines
        # links itself, but a parent traversal can depend on a link's target.
        if check_volume:
            volume_paths[path] = root
        elif ".." in raw.split("/"):
            resolved = await asyncio.to_thread(Path(path).resolve)
            if not resolved.is_relative_to(root):
                return f"access denied: path {raw!r} leaves {root!r}"
    if check_volume and volume_paths:
        try:
            if not await check_volume(volume_paths):
                return "access denied: links outside the workspace and named pipes require a workspace shell"
        except (RuntimeError, OSError):
            return "access denied: could not check the shared workspace"
    return None


@dataclass
class WorkspaceShellTools:
    """Remote shell & background-job executor for split harnesses."""

    runtime: Runtime
    harness: str
    disabled_tools: tuple[str, ...] = ()
    native_tools: frozenset[str] = field(init=False)
    timeout: float = 300
    _jobs: dict[str, _Job] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.native_tools = shell_tool_names(self.harness)

    async def aclose(self) -> None:
        await asyncio.gather(
            *(self._kill_job(job) for job in self._jobs.values()),
            return_exceptions=True,
        )

    async def _job_command(self, script: str, *args: str) -> str:
        async with asyncio.timeout(5):
            result = await run_control(self.runtime, ["sh", "-c", script, "sh", *args])
        if result.exit_code:
            raise ValueError("could not access background job status")
        return result.stdout

    async def _poll_jobs(
        self, jobs: list[_Job], *, read: Literal["tail", "poll"] | None = None
    ) -> str:
        pending = [j for j in jobs if j.status is None]
        if not pending and read is None:
            return ""
        log = jobs[0].log if read else ""
        cursor = jobs[0].cursor if read == "poll" else 0
        result = await self._job_command(
            _JOB_QUERY,
            log,
            str(_JOB_MAX_BYTES),
            str(cursor),
            *(j.exit_file for j in pending),
        )
        *statuses, tail = result.split("\0", len(pending))
        for job, code in zip(pending, statuses, strict=True):
            if code:
                job.status = int(code)
        size, sep, output = tail.partition("\n")
        if sep and read == "poll":
            jobs[0].cursor = int(size)
        return output

    async def _wait_jobs(self, jobs: list[_Job], timeout: float | None = 0) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout if timeout is not None else float("inf")
        while jobs:
            await self._poll_jobs(jobs)
            remaining = deadline - loop.time()
            if remaining <= 0 or any(j.status is not None for j in jobs):
                return
            await asyncio.sleep(min(0.2, remaining))

    async def _kill_job(self, job: _Job) -> None:
        if job.status is not None:
            return
        # Record an early stop before checking the PID. A delayed job must
        # still see it if the caller disconnects while waiting for the exit.
        script = (
            '[ ! -e "$2" ] || exit 0; '
            '[ -s "$1" ] || mkdir "$1.stop" 2>/dev/null || [ -d "$1.stop" ] || exit 1; '
            '[ -s "$1" ] && [ ! -e "$2" ] || exit 0; [ -f "$1" ] || exit 1; '
            'pid=$(head -c 16 < "$1"); case "$pid" in ""|0*|1|*[!0-9]*) exit 1;; esac; '
            + _STOP_JOB
        )
        await self._job_command(script, job.pid_file, job.exit_file)
        await self._wait_jobs([job], timeout=5)

    async def _background(
        self, args: _Shell, timeout: float | None
    ) -> tuple[str, _Job]:
        task_id = uuid.uuid4().hex
        prefix = self.runtime.temp_path(f"vf-bg-{task_id[:8]}")
        log, pid_file, exit_file = f"{prefix}.log", f"{prefix}.pid", f"{prefix}.exit"
        script_file = f"{prefix}.sh"
        script = _with_cwd(args.command, args.cwd) + "\n"
        await self.runtime.write(script_file, script.encode())
        params = [pid_file, script_file, exit_file, f"{timeout or 0:g}"]
        await self.runtime.run_background(
            ["sh", "-c", _JOB_RUNNER, "sh", *params], args.env, log
        )
        job = _Job(log, pid_file, exit_file, args.command)
        self._jobs[task_id] = job
        return task_id, job

    async def _exec_bash(self, args: _Shell) -> str:
        mini = self.harness == "mini_swe_agent"
        timeout: float | None = None
        if args.timeoutMs is not None:
            timeout = args.timeoutMs / 1000
        elif args.timeout is not None:
            timeout = (
                args.timeout / 1000
                if self.harness in _TIMEOUT_MS_HARNESSES
                else args.timeout
            )
        if args.run_in_background and not mini:
            # A job such as a server the task wants left running must outlive
            # the default command limit; only an explicit timeout bounds it.
            task_id, job = await self._background(args, timeout)
            if self.harness == "openclaw":
                return _shell_result(
                    "", sessionId=task_id, status=job.state, exitCode=job.status
                )
            return (
                f"task_id: {task_id}\nstatus: running\noutput_path: {job.log}\n"
                f"Read output_path for the latest output (last {_JOB_MAX_BYTES} bytes)"
            )
        if timeout is None:
            timeout = self.timeout
        try:
            async with asyncio.timeout(timeout or None):
                result = await run_shell(
                    self.runtime,
                    "exec 2>&1\n" + args.command if mini else args.command,
                    {
                        "PAGER": "cat",
                        "MANPAGER": "cat",
                        "PIP_PROGRESS_BAR": "off",
                        **args.env,
                    }
                    if mini
                    else args.env,
                    shell="sh" if mini else "bash",
                    cwd=args.cwd,
                )
        except TimeoutError:
            if mini:
                return _shell_result(
                    "",
                    _vf_shell_result=True,
                    returncode=-1,
                    exception_info="Command timed out",
                )
            raise _ShellFailure(
                f"error: command timed out after {timeout:g} seconds"
            ) from None
        content = result.stdout + result.stderr
        if mini:
            return _shell_result(
                content,
                _vf_shell_result=True,
                returncode=result.exit_code,
                exception_info="",
            )
        if self.harness == "openclaw":
            return _shell_result(content, status="completed", exitCode=result.exit_code)
        if result.exit_code:
            raise _ShellFailure(
                f"{content}\n[Command finished with exit code {result.exit_code}]"
            )
        return content

    async def _exec_process_manage(self, args: _ProcessManage) -> str:
        is_openclaw = self.harness == "openclaw"
        id_key = "sessionId" if is_openclaw else "session_id"
        if args.action == "list":
            await self._wait_jobs(list(self._jobs.values()))
            sessions = []
            for key, job in self._jobs.items():
                sessions.append(
                    {id_key: key, "command": job.command, "running": job.status is None}
                    if is_openclaw
                    else {
                        id_key: key,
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
            await self._poll_jobs([job])
            if job.status is None:
                return json.dumps({"error": "cannot clear a running session"})
            del self._jobs[sid]
            return json.dumps({id_key: sid, "status": "removed"})
        if args.action == "wait":
            seconds = args.timeout / 1000 if is_openclaw else args.timeout
            await self._wait_jobs([job], seconds or None)
        elif args.action == "poll" and is_openclaw and args.timeout:
            await self._wait_jobs([job], min(args.timeout, 30000) / 1000)
        output = await self._poll_jobs(
            [job], read="poll" if args.action == "poll" else "tail"
        )
        if args.action != "poll":
            lines = output.splitlines()
            start = (
                args.offset
                if args.offset is not None
                else max(0, len(lines) - args.limit)
            )
            output = "\n".join(lines[start : start + args.limit])
        if is_openclaw:
            return _shell_result(
                output, sessionId=sid, status=job.state, exitCode=job.status
            )
        return _shell_result(output, status=job.state, exit_code=job.status)

    async def _execute(self, call: ToolCall) -> str:
        if any(
            fnmatch.fnmatchcase(call.name, pattern) for pattern in self.disabled_tools
        ):
            raise _ShellFailure(f"error: tool {call.name!r} is disabled")
        schema = _SHELL_TOOLS[self.harness].get(call.name)
        if schema is None:
            raise _ShellFailure(
                f"error: no remote implementation for tool {call.name!r}"
            )
        args = schema.model_validate_json(call.arguments or "{}")
        if isinstance(args, _Shell):
            return await self._exec_bash(args)
        if isinstance(args, _ProcessManage):
            return await self._exec_process_manage(args)
        if isinstance(args, _Task):
            job = self._jobs.get(args.task_id)
            if job is None:
                raise _ShellFailure(f"error: task {args.task_id!r} not found")
            if call.name != "TaskOutput":
                await self._kill_job(job)
            elif args.block:
                await self._wait_jobs([job], args.timeout / 1000)
            output = await self._poll_jobs([job], read="tail")
            return f"task_id: {args.task_id}\nstatus: {job.state}\nexit_code: {job.status}\n{output}"

        jobs = self._jobs
        if isinstance(args, _Wait) and args.task_id is not None:
            jobs = {key: job for key, job in jobs.items() if key == args.task_id}
        await self._wait_jobs(
            list(jobs.values()), args.timeout if isinstance(args, _Wait) else 0
        )
        return json.dumps(
            {
                key: {"status": job.state, "exit_code": job.status}
                for key, job in jobs.items()
            }
        )

    async def __call__(self, call: ToolCall) -> ToolMessage:
        result = ToolMessage(
            tool_call_id=call.id, name=call.name, content="", is_error=True
        )
        try:
            result.content = await self._execute(call)
            result.is_error = False
        except _ShellFailure as error:
            result.content = str(error)
        except TimeoutError:
            result.content = f"error: {call.name} timed out"
        except ValueError as error:
            result.content = f"error: invalid arguments for {call.name}: {error}"
        return result
