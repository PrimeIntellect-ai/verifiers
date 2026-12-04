"""Native coding tool adapters for the harness sandbox.

File access and commands use the bound workspace Runtime.
"""

import asyncio
import base64
import contextlib
import fnmatch
import json
import mimetypes
import posixpath
import shlex
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, ValidationError

from verifiers.v1.errors import SandboxError
from verifiers.v1.harnesses.utils.remote_files import (
    file_tool,
    run_shell,
    start_shell,
    write_chunks,
)
from verifiers.v1.runtimes import Runtime
from verifiers.v1.runtimes.base import RuntimeProcess
from verifiers.v1.types import (
    ImageUrlContentPart,
    ImageUrlSource,
    ToolCall,
    ToolMessage,
)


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


class _Path(_Arguments):
    path: str = Field(validation_alias=AliasChoices("path", "file_path", "filePath"))


class _Read(_Path):
    offset: int = Field(
        default=1, validation_alias=AliasChoices("offset", "line_offset")
    )
    limit: int = Field(
        default=2000, gt=0, validation_alias=AliasChoices("limit", "n_lines")
    )
    column_offset: int = Field(default=0, ge=0)
    max_chars: int = Field(default=100000, gt=0)


class _Write(_Path):
    content: str
    mode: Literal["overwrite", "append"] = "overwrite"


class _Edit(_Path):
    old: str = Field(
        min_length=1,
        validation_alias=AliasChoices("old_string", "oldText", "oldString", "old_str"),
    )
    new: str = Field(
        validation_alias=AliasChoices("new_string", "newText", "newString", "new_str")
    )
    replace_all: bool = Field(
        default=False, validation_alias=AliasChoices("replace_all", "replaceAll")
    )


class _Search(_Arguments):
    pattern: str
    path: str = "."
    target: Literal["content", "files"] = "content"
    glob: str | None = Field(
        default=None, validation_alias=AliasChoices("glob", "include", "file_glob")
    )
    caseSensitive: bool | None = None
    output_mode: Literal[
        "content", "files_with_matches", "files_only", "count", "count_matches"
    ] = "files_with_matches"
    ignore_case: bool = Field(
        default=False, validation_alias=AliasChoices("-i", "ignoreCase", "ignore_case")
    )
    literal: bool = False
    multiline: bool = False
    context: int = Field(
        default=0, ge=0, validation_alias=AliasChoices("-C", "context")
    )
    before: int = Field(default=0, ge=0, validation_alias="-B")
    after: int = Field(default=0, ge=0, validation_alias="-A")
    limit: int = Field(
        default=250, ge=0, validation_alias=AliasChoices("head_limit", "limit")
    )
    offset: int = Field(default=0, ge=0)


class _List(_Arguments):
    path: str = "."
    limit: int = Field(default=500, gt=0)


class _Directory(_Arguments):
    cd: str | None = None


class _Task(_Arguments):
    task_id: str = Field(validation_alias=AliasChoices("task_id", "shell_id"))
    block: bool = False
    timeout: int = Field(default=30000, ge=0)


class _Todos(_Arguments):
    todos: list[dict] | None = None
    merge: bool = False


class _ProcessManage(_Arguments):
    action: Literal[
        "list", "poll", "log", "wait", "kill", "write", "submit", "close", "handoff"
    ]
    session_id: str | None = None
    data: str = ""
    timeout: int = Field(default=30, ge=0)
    offset: int | None = None
    limit: int = Field(default=200, ge=1)


class _Patch(_Arguments):
    patch: str = Field(validation_alias=AliasChoices("patchText", "patch", "input"))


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
class _HarnessToolSpec:
    native_tools: frozenset[str]
    timeout_unit_ms: bool = False
    default_timeout: float | None = None
    allow_cwd: bool = True
    allow_background: bool = True
    persistent_shell: bool = False
    exit_code_format: Literal["none", "bracket", "prefix"] = "bracket"
    timeout_noun: str = "command"
    permission_aliases: Mapping[str, str] = field(default_factory=dict)
    default_grep_output_mode: Literal["files_with_matches", "content"] = (
        "files_with_matches"
    )
    patch_allows_edit_args: bool = False


_HARNESS_SPECS: dict[str, _HarnessToolSpec] = {
    "bash": _HarnessToolSpec(
        native_tools=frozenset({"bash", "edit"}),
        default_timeout=3600.0,
        allow_cwd=False,
        allow_background=False,
        exit_code_format="none",
        timeout_noun="tool",
    ),
    "claude_code": _HarnessToolSpec(
        native_tools=frozenset(
            {
                "Bash",
                "Read",
                "Write",
                "Edit",
                "Glob",
                "Grep",
                "TaskOutput",
                "TaskStop",
                "TaskList",
                "KillShell",
                "TodoWrite",
                "TodoRead",
                "EnterPlanMode",
                "ExitPlanMode",
            }
        ),
        timeout_unit_ms=True,
    ),
    "kimi_code": _HarnessToolSpec(
        native_tools=frozenset(
            {
                "Bash",
                "Read",
                "Write",
                "Edit",
                "Glob",
                "Grep",
                "ReadMediaFile",
                "TaskOutput",
                "TaskStop",
                "TaskList",
                "WaitFor",
            }
        ),
    ),
    "pi": _HarnessToolSpec(
        native_tools=frozenset({"bash", "read", "write", "edit", "grep", "find", "ls"}),
        default_grep_output_mode="content",
    ),
    "deepseek": _HarnessToolSpec(
        native_tools=frozenset({"bash", "read_image", "working_directory"}),
        persistent_shell=True,
    ),
    "opencode": _HarnessToolSpec(
        native_tools=frozenset(
            {
                "shell",
                "read",
                "write",
                "edit",
                "glob",
                "grep",
                "patch",
                "todowrite",
            }
        ),
        timeout_unit_ms=True,
        permission_aliases={"write": "edit", "patch": "edit"},
        default_grep_output_mode="content",
    ),
    "openclaw": _HarnessToolSpec(
        native_tools=frozenset({"read", "write", "edit", "apply_patch"}),
    ),
    "hermes_agent": _HarnessToolSpec(
        native_tools=frozenset(
            {
                "terminal",
                "process",
                "process_manage",
                "read_file",
                "write_file",
                "patch",
                "search_files",
                "todo",
                "todo_list",
                "todo_write",
                "todo_read",
                "read_image",
            }
        ),
        persistent_shell=True,
        default_grep_output_mode="content",
        patch_allows_edit_args=True,
    ),
    "stirrup": _HarnessToolSpec(
        native_tools=frozenset({"code_exec"}),
        exit_code_format="prefix",
    ),
}


_OPERATIONS: dict[str, tuple[type[_Arguments], str]] = {
    "bash": (_Shell, "bash"),
    "shell": (_Shell, "bash"),
    "terminal": (_Shell, "bash"),
    "code_exec": (_Shell, "bash"),
    "read": (_Read, "read"),
    "read_file": (_Read, "read"),
    "write": (_Write, "write"),
    "write_file": (_Write, "write"),
    "edit": (_Edit, "edit"),
    "glob": (_Search, "glob"),
    "find": (_Search, "glob"),
    "grep": (_Search, "grep"),
    "search_files": (_Search, "grep"),
    "ls": (_List, "ls"),
    "read_image": (_Path, "image"),
    "readmediafile": (_Path, "image"),
    "working_directory": (_Directory, "directory"),
    "taskoutput": (_Task, "task_output"),
    "taskstop": (_Task, "task_stop"),
    "killshell": (_Task, "task_stop"),
    "tasklist": (_Arguments, "task_list"),
    "process": (_ProcessManage, "process_manage"),
    "process_manage": (_ProcessManage, "process_manage"),
    "todowrite": (_Todos, "todos"),
    "todo": (_Todos, "todos"),
    "todo_list": (_Todos, "todos"),
    "todo_write": (_Todos, "todos"),
    "todoread": (_Todos, "todos"),
    "todo_read": (_Todos, "todos"),
    "enterplanmode": (_Arguments, "plan"),
    "exitplanmode": (_Arguments, "plan"),
    "patch": (_Patch, "patch"),
    "apply_patch": (_Patch, "patch"),
    "waitfor": (_Wait, "wait"),
}


_READ_ONLY_OPERATIONS: frozenset[str] = frozenset(
    {"read", "glob", "grep", "ls", "image", "task_output", "task_list"}
)

# Operations handled natively by the harness itself when the workspace is mounted
# via FUSE inside the Harness VM (only shell / process / job tools still execute
# remotely on the Workspace VM).
_FUSE_NATIVE_OPERATIONS: frozenset[str] = frozenset(
    {"read", "write", "edit", "glob", "grep", "ls", "image", "patch", "todos", "plan"}
)

# Harnesses whose own built-in file/search/patch/media/PDF tools work directly on
# a FUSE-mounted workspace when `/tool` returns `action="allow"`.
_FUSE_LOCAL_HARNESSES: frozenset[str] = frozenset(
    {
        "claude_code",
        "kimi_code",
        "pi",
        "opencode",
        "openclaw",
        "hermes_agent",
        "deepseek",
    }
)


def native_tool_names(harness: str, *, fuse_mounted: bool = False) -> frozenset[str]:
    names = _HARNESS_SPECS[harness].native_tools
    if not fuse_mounted or harness not in _FUSE_LOCAL_HARNESSES:
        return names
    return frozenset(
        tool
        for tool in names
        if (op := _OPERATIONS.get(tool.lower())) is None
        or op[1] not in _FUSE_NATIVE_OPERATIONS
    )


def fuse_local_tool_names(harness: str) -> frozenset[str]:
    """Native harness tools that execute directly on the FUSE-mounted workspace."""
    if harness not in _FUSE_LOCAL_HARNESSES:
        return frozenset()
    return frozenset(
        tool
        for tool in _HARNESS_SPECS[harness].native_tools
        if (op := _OPERATIONS.get(tool.lower())) is not None
        and op[1] in _FUSE_NATIVE_OPERATIONS
    )


# Guarded file tools when workspace is mounted via FUSE: check that any path
# arguments passed to harness-local file tools stay within the workspace root
# (preventing prompt-injected reads of Harness VM secrets like /proc or /tmp).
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


def validate_fuse_local_tool_paths(
    arguments: object, workspace_root: str
) -> str | None:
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
    # Also inspect Codex/OpenClaw/OpenCode unified patch headers (`*** Update File: ...`).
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
class NativeRemoteTools:
    """Execution-side implementations of the core native coding tool vocabulary.

    Unknown tools fail closed instead of granting the supervisor permission to
    run them. Harness-specific model/orchestration tools require their own bridge.
    """

    runtime: Runtime
    harness: str
    disabled_tools: tuple[str, ...] = ()
    native_tools: frozenset[str] = field(default=frozenset())
    defer_until_gate: bool = False
    fuse_mounted: bool = False
    _spec: _HarnessToolSpec = field(init=False, repr=False)
    _cwd: str = ""
    _pending_cwd: str | None = None
    _shell: RuntimeProcess | None = None
    _shell_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _shell_buffer: bytes = b""
    _jobs: dict[str, _Job] = field(default_factory=dict)
    _todos: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._spec = _HARNESS_SPECS[self.harness]
        if not self.native_tools:
            self.native_tools = native_tool_names(
                self.harness, fuse_mounted=self.fuse_mounted
            )

    def enable_fuse_workspace(self) -> None:
        """Delegate file/search/patch/media/PDF tools to the harness over FUSE."""
        if self.harness not in _FUSE_LOCAL_HARNESSES:
            return
        self.fuse_mounted = True
        fuse_local = fuse_local_tool_names(self.harness)
        self.native_tools = frozenset(self.native_tools - fuse_local)

    @property
    def read_only_tools(self) -> frozenset[str]:
        return frozenset(
            tool
            for tool in self.native_tools
            if (op := _OPERATIONS.get(tool.lower())) is not None
            and op[1] in _READ_ONLY_OPERATIONS
        )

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
            # Capture output/cursor synchronously right after `detach()` returns:
            # `collect()` extends `job.output` with zero `await` after receiving a
            # chunk from the stream, so every byte already popped is in `job.output`
            # and every remaining byte is in `proc_state["pending_*"]` (re-seeded
            # on the local queue for in-place continuation).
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
            "todos": list(self._todos),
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
                # Append synchronously with no `await` between receiving `chunk` and
                # updating `job.output` so a concurrent `checkpoint()` can never observe
                # a chunk popped from the process queue but missing from `job.output`.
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
        self._todos = list(data.get("todos") or ())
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
        process = await start_shell(self.runtime, command, {}, cwd=cwd)
        log = f"/tmp/verifiers-background-{uuid.uuid4().hex}.log"
        await self.runtime.write(log, b"")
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
        permission = self._spec.permission_aliases.get(call_name, call_name)
        return any(
            fnmatch.fnmatchcase(permission, pattern) for pattern in self.disabled_tools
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
            return await self._persistent_bash(
                args.command, timeout or None, args.cwd if spec.allow_cwd else None
            )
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

    async def _exec_process_manage(self, args: _ProcessManage) -> str:
        if args.action == "list":
            return json.dumps(
                {
                    "sessions": [
                        {
                            "session_id": key,
                            "status": job.state,
                            "exit_code": job.status,
                        }
                        for key, job in self._jobs.items()
                    ]
                }
            )
        if args.action == "handoff":
            return "error: process handoff is not supported in split execution"
        sid = next(
            (
                k
                for k in self._jobs
                if args.session_id and k.startswith(args.session_id)
            ),
            args.session_id or "",
        )
        job = self._jobs.get(sid)
        if job is None:
            return f"error: session {args.session_id!r} not found"
        if args.action in {"kill", "close"}:
            await job.stop()
            if args.action == "close":
                self._jobs.pop(sid, None)
        elif args.action == "wait":
            await job.wait_for(args.timeout)
        elif (
            args.action in {"write", "submit"}
            and job.status is None
            and job.process is not None
        ):
            payload = (args.data + ("\n" if args.action == "submit" else "")).encode()
            await job.process.write(payload)
        text_out = (
            job.tail(args.offset, args.limit)
            if args.action == "log"
            else job.output.decode(errors="replace")
        )
        return json.dumps(
            {
                "session_id": sid,
                "status": job.state,
                "exit_code": job.status,
                "output": text_out,
            }
        )

    async def _exec_image(self, path: str) -> str | list[ImageUrlContentPart]:
        if self._cwd and not path.startswith("/"):
            path = f"{self._cwd}/{path}"
        mime = mimetypes.guess_type(path)[0] or "application/octet-stream"
        if not mime.startswith("image/"):
            return "error: the requested file is not a supported image"
        try:
            data = await self.runtime.read(path, max_bytes=20 * 1024 * 1024)
        except (OSError, SandboxError) as error:
            return f"error: {error}"
        return [
            ImageUrlContentPart(
                image_url=ImageUrlSource(
                    url=f"data:{mime};base64,{base64.b64encode(data).decode()}"
                )
            )
        ]

    async def __call__(self, call: ToolCall) -> ToolMessage:
        if self._is_disabled(call.name):
            return ToolMessage(
                tool_call_id=call.id,
                name=call.name,
                content=f"error: tool {call.name!r} is disabled",
            )
        name = call.name.lower()
        if name not in _OPERATIONS or call.name not in self.native_tools:
            return ToolMessage(
                tool_call_id=call.id,
                name=call.name,
                content=f"error: split {self.harness} has no remote implementation for tool {call.name!r}",
            )
        model, operation = _OPERATIONS[name]
        if name == "patch" and self._spec.patch_allows_edit_args:
            try:
                raw_parsed = json.loads(call.arguments or "{}")
            except json.JSONDecodeError:
                raw_parsed = None
            if isinstance(raw_parsed, dict) and "patch" not in raw_parsed:
                model, operation = _Edit, "edit"
        content: str | list[ImageUrlContentPart]
        try:
            args = model.model_validate_json(call.arguments or "{}")
        except ValidationError as error:
            content = (
                f"error: invalid {call.name} arguments ({error.errors()[0]['msg']})"
            )
        else:
            if (
                operation == "read"
                and isinstance(args, _Read)
                and (mimetypes.guess_type(args.path)[0] or "").startswith("image/")
            ):
                operation = "image"
            if operation == "bash":
                assert isinstance(args, _Shell)
                content = await self._exec_bash(args)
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
                content = await self._exec_process_manage(args)
            elif operation == "todos":
                assert isinstance(args, _Todos)
                if args.todos is not None:
                    if args.merge:
                        by_id = {
                            item.get("id", i): item
                            for i, item in enumerate(self._todos)
                        }
                        for item in args.todos:
                            by_id[item.get("id", len(by_id))] = item
                        self._todos = list(by_id.values())
                    else:
                        self._todos = args.todos
                content = json.dumps(self._todos)
            elif operation == "plan":
                content = (
                    "Plan mode enabled"
                    if name == "enterplanmode"
                    else "Plan mode finished"
                )
            elif operation == "image":
                assert isinstance(args, _Path)
                content = await self._exec_image(args.path)
            else:
                if isinstance(args, _Search):
                    if args.output_mode == "files_only":
                        args.output_mode = "files_with_matches"
                    elif args.output_mode == "count_matches":
                        args.output_mode = "count"
                    if name == "search_files" and args.target == "files":
                        operation = "glob"
                    if (
                        name in {"find", "search_files"}
                        and operation == "glob"
                        and "/" not in args.pattern
                    ):
                        args.pattern = "**/" + args.pattern
                    if args.caseSensitive is not None:
                        args.ignore_case = not args.caseSensitive
                    if "output_mode" not in args.model_fields_set:
                        args.output_mode = self._spec.default_grep_output_mode
                try:
                    content = await file_tool(
                        self.runtime, operation, args.model_dump(), self._cwd
                    )
                except (
                    OSError,
                    SandboxError,
                    ValueError,
                    IndexError,
                    TypeError,
                ) as error:
                    content = f"error: {error}"
                else:
                    if operation == "directory":
                        self._cwd = content
                        if isinstance(args, _Directory) and args.cd is not None:
                            self._pending_cwd = content
        return ToolMessage(tool_call_id=call.id, name=call.name, content=content)
