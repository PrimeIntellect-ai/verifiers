"""Workspace shell/process execution and Bash's optional edit tool for split harnesses."""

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

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from verifiers.v1.runtimes import Runtime
from verifiers.v1.runtimes.base import RuntimeProcess, collect_process
from verifiers.v1.types import ToolCall, ToolMessage

_JOB_MAX_BYTES = 100_000
# Used by both the timeout watchdog and an explicit stop. Include descendants
# when setsid is unavailable in the workspace.
_STOP_JOB = """
for signal in TERM KILL; do
    kill -"$signal" -"$pid" "$pid" 2>/dev/null || true
    pkill -"$signal" -P "$pid" 2>/dev/null || true
    if [ "$signal" = TERM ]; then sleep 0.2; fi
done
"""
# Frame just the requested tail with the byte offset to resume at. Bound the
# read at the sampled size even when a running process keeps appending.
_JOB_TAIL = r"""
size=$(wc -c < "$1") || exit 1
start=$((size - $2))
if [ "$start" -lt "$3" ]; then start=$3; fi
printf '%s\n' "$size"
if [ "$start" -lt "$size" ]; then
    tail -c "+$((start + 1))" "$1" | head -c "$((size - start))"
fi
"""


async def _write_chunks(
    process: RuntimeProcess, data: bytes, *, chunk_size: int = 65536
) -> None:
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
        await _write_chunks(process, payload)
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


class _Edit(_Arguments):
    path: str
    old_str: str
    new_str: str


# Check the opened file in the workspace, not a path on the harness. Both reads
# and writes use that descriptor so a symlink swap can't redirect a checked path.
_OPEN_EDIT_FILE = """
[ -e "$path" ] || exit 10
[ -f "$path" ] || exit 11
exec 3<"$path"
file=/proc/self/fd/3
root=$(pwd -P) || exit 11
target=$(readlink "$file") || exit 11
case "$target" in "${root%/}"/*) ;; *) exit 11 ;; esac
[ -f "$file" ] || exit 11
"""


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


_SHELL_TOOLS: dict[str, frozenset[str]] = {
    "bash": frozenset({"bash"}),
    "claude_code": frozenset(
        {"Bash", "TaskOutput", "TaskStop", "TaskList", "KillShell"}
    ),
    "kimi_code": frozenset({"Bash", "TaskOutput", "TaskStop", "TaskList", "WaitFor"}),
    "pi": frozenset({"bash"}),
    "antigravity": frozenset({"run_command"}),
    "deepseek": frozenset({"bash", "working_directory"}),
    "opencode": frozenset({"shell"}),
    "openclaw": frozenset({"exec", "process"}),
    "mini_swe_agent": frozenset({"bash"}),
    "hermes_agent": frozenset({"terminal", "process", "process_manage"}),
    "stirrup": frozenset({"code_exec"}),
}

_TIMEOUT_MS_HARNESSES = frozenset({"claude_code", "opencode"})

_SHELL_ARGS: dict[str, type[_Arguments]] = {
    **dict.fromkeys(
        ("bash", "shell", "terminal", "code_exec", "exec", "run_command"), _Shell
    ),
    "edit": _Edit,
    "working_directory": _Directory,
    "taskoutput": _Task,
    "taskstop": _Task,
    "killshell": _Task,
    "tasklist": _Arguments,
    "process": _ProcessManage,
    "process_manage": _ProcessManage,
    "waitfor": _Wait,
}


def shell_tool_names(harness: str) -> frozenset[str]:
    """Tool names that must execute remotely inside the Workspace VM."""
    return _SHELL_TOOLS[harness]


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


def _path_within_roots(
    raw_path: str, workspace_root: str, extra_roots: tuple[str, ...] = ()
) -> bool:
    if not raw_path:
        return True
    norm = posixpath.normpath(
        raw_path
        if raw_path.startswith("/")
        else posixpath.join(workspace_root, raw_path)
    )
    for raw_root in (workspace_root, *extra_roots):
        if not raw_root:
            continue
        root = posixpath.normpath(raw_root)
        if norm == root or norm.startswith(root + "/"):
            return True
    return False


_READ_ONLY_TOOL_NAMES = frozenset(
    {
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
)


def validate_workspace_tool_paths(
    arguments: object,
    workspace_root: str,
    *,
    tool_name: str | None = None,
    allowed_roots: tuple[str, ...] = (),
) -> str | None:
    """Return an error reason if any path argument escapes `workspace_root` (or read-only `allowed_roots`)."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return None
    if not isinstance(arguments, dict):
        return None
    has_write_key = any(
        k in arguments
        for k in (
            "old_str",
            "new_str",
            "oldString",
            "newString",
            "old_string",
            "new_string",
            "content",
            "contents",
            "text",
            "edits",
            "patch",
            "patchText",
            "new_source",
        )
    )
    is_read_only = (
        bool(tool_name and tool_name.lower() in _READ_ONLY_TOOL_NAMES)
        and not has_write_key
    )
    roots = allowed_roots if is_read_only else ()
    for key in _PATH_KEYS:
        val = arguments.get(key)
        if isinstance(val, str) and not _path_within_roots(val, workspace_root, roots):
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
                    if target and not _path_within_roots(target, workspace_root):
                        return f"access denied: patch path {target!r} is outside workspace {workspace_root!r}"
    return None


@dataclass
class WorkspaceShellTools:
    """Remote shell & background-job executor for split harnesses."""

    runtime: Runtime
    harness: str
    disabled_tools: tuple[str, ...] = ()
    native_tools: frozenset[str] = frozenset()
    timeout: float | None = None
    _cwd: str = ""
    _jobs: dict[str, _Job] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.native_tools:
            self.native_tools = shell_tool_names(self.harness)

    async def aclose(self, *, abandon: bool = False) -> None:
        if not abandon:
            await asyncio.gather(
                *(self._kill_job(job) for job in self._jobs.values()),
                return_exceptions=True,
            )

    async def _poll_job(self, job: _Job) -> int | None:
        if job.status is not None:
            return job.status
        with contextlib.suppress(Exception):
            job.status = int(await self.runtime.read(job.exit_file, max_bytes=32))
        return job.status

    async def _wait_jobs(self, jobs: list[_Job], timeout: float | None = 0) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout if timeout is not None else float("inf")
        while jobs:
            statuses = await asyncio.gather(*(self._poll_job(job) for job in jobs))
            remaining = deadline - loop.time()
            if remaining <= 0 or any(status is not None for status in statuses):
                return
            await asyncio.sleep(min(0.2, remaining))

    async def _read_job_output(self, job: _Job, *, poll: bool = False) -> str:
        start = job.cursor if poll else 0
        result = await self.runtime.run(
            ["sh", "-c", _JOB_TAIL, "sh", job.log, str(_JOB_MAX_BYTES), str(start)], {}
        )
        size, separator, output = result.stdout.partition("\n")
        if result.exit_code or not separator:
            return ""
        if poll:
            job.cursor = int(size)
        return output

    async def _kill_job(self, job: _Job) -> None:
        if job.status is not None:
            return
        script = (
            'if [ ! -s "$2" ] && [ -s "$1" ]; then pid=$(cat "$1"); '
            + _STOP_JOB
            + 'fi; [ -f "$2" ] || echo -9 > "$2"'
        )
        await self.runtime.run(
            ["sh", "-c", script, "sh", job.pid_file, job.exit_file], {}
        )
        await self._poll_job(job)

    async def _background(
        self, command: str, timeout: float, cwd: str | None = None
    ) -> tuple[str, _Job]:
        task_id = uuid.uuid4().hex
        prefix = self.runtime.temp_path(f"vf-bg-{task_id[:8]}")
        log, pid_file, exit_file = f"{prefix}.log", f"{prefix}.pid", f"{prefix}.exit"
        script_file = f"{prefix}.sh"
        await self.runtime.write(script_file, (_with_cwd(command, cwd) + "\n").encode())
        # Run in a dedicated session (`setsid` when available) with file-backed PID
        # and exit-code tracking so background jobs hold no host stream, survive VM
        # checkpoints, and `_kill_job` / timeout watchdogs reap the entire process group.
        watchdog = (
            f"(sleep {timeout:g}; {_STOP_JOB}) & watcher=$!; " if timeout > 0 else ""
        )
        cleanup_watcher = 'kill "$watcher" 2>/dev/null || true; ' if timeout > 0 else ""
        q_script = shlex.quote(script_file)
        runner = (
            f"if command -v setsid >/dev/null 2>&1; then setsid bash {q_script} & else bash {q_script} & fi; "
            "pid=$!; "
            f'printf "%s\\n" "$pid" > {shlex.quote(pid_file)}; '
            f"{watchdog}"
            f'wait "$pid"; rc=$?; {cleanup_watcher}'
            f'printf "%s\\n" "$rc" > {shlex.quote(exit_file)}; '
            f"rm -f {q_script}"
        )
        await self.runtime.run_background(["sh", "-c", runner], {}, log)
        job = _Job(log=log, pid_file=pid_file, exit_file=exit_file, command=command)
        self._jobs[task_id] = job
        return task_id, job

    async def _exec_bash(self, args: _Shell) -> str:
        if args.timeoutMs is not None:
            timeout = args.timeoutMs / 1000
        elif (
            self.harness in _TIMEOUT_MS_HARNESSES and "timeout" in args.model_fields_set
        ):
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

    async def _exec_edit(self, args: _Edit) -> str:
        path = args.path
        if not path or "\x00" in path:
            return "error: 'path' is required"
        if not args.old_str:
            return "error: 'old_str' must be a non-empty string"
        root = getattr(self.runtime.info, "workdir", None)
        if (
            root
            and root != "/"
            and (reason := validate_workspace_tool_paths({"path": path}, root))
        ):
            return f"error: {reason}"

        # Keep all I/O on the user-bound runtime. The workspace needn't have
        # Python, and streaming avoids Prime's run() output-tail truncation.
        guard = f"path={shlex.quote(path)}\n{_OPEN_EDIT_FILE}"
        process = await self.runtime.exec(["sh", "-c", guard + "base64 <&3"], {})
        read = await collect_process(process)
        if read.exit_code == 10:
            return f"error: {path} not found"
        if read.exit_code == 11:
            return f"error: access denied: {path} is outside workspace or not a regular file"
        if read.exit_code:
            return f"error: could not read {path}: {read.stderr.strip()}"
        try:
            content = base64.b64decode(read.stdout).decode()
        except ValueError as error:
            return f"error: could not read {path}: {error}"
        # Match Path.read_text's universal newline handling.
        content = content.replace("\r\n", "\n").replace("\r", "\n")
        count = content.count(args.old_str)
        if count != 1:
            return f"error: old_str must appear exactly once in {path} (found {count})"
        edited = content.replace(args.old_str, args.new_str, 1)
        data = base64.b64encode(edited.encode()).decode()
        # A background job can replace the file between the two commands. Compare
        # its exact bytes on the checked write descriptor before truncating it.
        original = shlex.quote(read.stdout.rstrip("\n"))
        write = await run_shell(
            self.runtime,
            f"original={original}\ndata={data}\n{guard}"
            "current=$(base64 <&3) || exit 1\n"
            '[ "$current" = "$original" ] || exit 12\n'
            'printf %s "$data" | base64 -d > "$file"',
            {},
            shell="sh",
        )
        if write.exit_code == 12:
            return f"error: {path} changed since it was read; edit not applied"
        if write.exit_code:
            return f"error: could not write {path}: {write.stderr.strip()}"
        return f"Edited {path}"

    async def _exec_mini_swe_bash(self, raw_args: dict[str, Any]) -> str:
        command = raw_args.get("command")
        if not isinstance(command, str):
            raise TypeError("remote environment requires a bash command")
        timeout = raw_args.get("timeout") or self.timeout or 86400
        raw_env = raw_args.get("env")
        env = (
            {str(k): str(v) for k, v in raw_env.items()}
            if isinstance(raw_env, dict)
            else {}
        )
        try:
            async with asyncio.timeout(timeout):
                result = await run_shell(
                    self.runtime,
                    "exec 2>&1\n" + command,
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
            await self._poll_job(job)
            if job.status is None:
                return json.dumps({"error": "cannot clear a running session"})
            del self._jobs[sid]
            return json.dumps({id_key: sid, "status": "removed"})
        if args.action == "wait":
            wait_s = (
                (args.timeout / 1000 if args.timeout else None)
                if is_openclaw
                else (args.timeout or None)
            )
            await self._wait_jobs([job], wait_s)
        elif args.action == "poll" and is_openclaw and args.timeout:
            await self._wait_jobs([job], min(args.timeout, 30000) / 1000)
        else:
            await self._poll_job(job)
        output = await self._read_job_output(job, poll=args.action == "poll")
        if args.action != "poll":
            lines = output.splitlines()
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
        res = await run_shell(
            self.runtime,
            f"cd -- {shlex.quote(args.cd)} && pwd -P",
            {},
            cwd=self._cwd or None,
        )
        if res.exit_code != 0:
            return f"error: {res.stderr.strip() or f'cannot cd to {args.cd}'}"
        self._cwd = res.stdout.strip()
        return self._cwd

    async def _execute(self, call: ToolCall) -> str:
        if any(
            fnmatch.fnmatchcase(call.name, pattern) for pattern in self.disabled_tools
        ):
            return f"error: tool {call.name!r} is disabled"
        if self.harness == "mini_swe_agent":
            if call.name != "bash":
                raise ValueError("remote environment requires a bash command")
            return await self._exec_mini_swe_bash(json.loads(call.arguments or "{}"))
        name = call.name.lower()
        schema = _SHELL_ARGS.get(name)
        if schema is None or call.name not in self.native_tools:
            return f"error: no remote implementation for tool {call.name!r}"
        args = schema.model_validate_json(call.arguments or "{}")
        if isinstance(args, _Shell):
            return await self._exec_bash(args)
        if isinstance(args, _Edit):
            return await self._exec_edit(args)
        if isinstance(args, _Directory):
            return await self._exec_directory(args)
        if isinstance(args, _ProcessManage):
            return await self._exec_process_manage(args)
        if isinstance(args, _Task):
            job = self._jobs.get(args.task_id)
            if job is None:
                return f"error: task {args.task_id!r} not found"
            if name != "taskoutput":
                await self._kill_job(job)
            elif args.block:
                await self._wait_jobs([job], args.timeout / 1000)
            else:
                await self._poll_job(job)
            output = await self._read_job_output(job)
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
        try:
            content = await self._execute(call)
        except ValueError as error:
            content = f"error: invalid arguments for {call.name}: {error}"
        return ToolMessage(tool_call_id=call.id, name=call.name, content=content)
