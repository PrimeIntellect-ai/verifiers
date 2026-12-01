"""Native coding tool adapters for the harness sandbox.

File access and commands use the bound workspace Runtime.
"""

import asyncio
import base64
import contextlib
import fnmatch
import json
import mimetypes
import shlex
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, ValidationError

from verifiers.v1.errors import SandboxError
from verifiers.v1.harnesses.utils.remote_files import file_tool, run_shell
from verifiers.v1.harnesses.utils.sandbox_tools import RemoteToolsSpec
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

    async def wait_for(self, timeout: float | None) -> None:
        if self.done is None:
            return
        if timeout is None:
            await asyncio.shield(self.done)
        elif timeout > 0:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(asyncio.shield(self.done), timeout)


_NATIVE_NAMES: dict[str, frozenset[str]] = {
    "bash": frozenset({"bash", "edit"}),
    "claude_code": frozenset(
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
    "kimi_code": frozenset(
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
    "pi": frozenset({"bash", "read", "write", "edit", "grep", "find", "ls"}),
    "deepseek": frozenset({"bash", "read_image", "working_directory"}),
    "opencode": frozenset(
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
    "openclaw": frozenset({"read", "write", "edit", "apply_patch"}),
    "hermes_agent": frozenset(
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
    "stirrup": frozenset({"code_exec"}),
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
    "todoread": (_Arguments, "todo_read"),
    "todo_read": (_Arguments, "todo_read"),
    "enterplanmode": (_Arguments, "plan"),
    "exitplanmode": (_Arguments, "plan"),
    "patch": (_Patch, "patch"),
    "apply_patch": (_Patch, "patch"),
    "waitfor": (_Wait, "wait"),
}


def native_tool_names(harness: str) -> frozenset[str]:
    return _NATIVE_NAMES[harness]


def native_remote_tools(
    runtime: Runtime, harness: str, disabled_tools: list[str] | None
) -> RemoteToolsSpec:
    names = native_tool_names(harness)
    return RemoteToolsSpec(
        NativeRemoteTools,
        {"harness": harness, "disabled_tools": tuple(disabled_tools or ())},
        native_tools=names,
    )


@dataclass
class NativeRemoteTools:
    """Execution-side implementations of the core native coding tool vocabulary.

    Unknown tools fail closed instead of granting the supervisor permission to
    run them. Harness-specific model/orchestration tools require their own bridge.
    """

    runtime: Runtime
    harness: str
    disabled_tools: tuple[str, ...] = ()
    _cwd: str = ""
    _pending_cwd: str | None = None
    _shell: RuntimeProcess | None = None
    _shell_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _shell_buffer: bytes = b""
    _jobs: dict[str, _Job] = field(default_factory=dict)
    _todos: list[dict] = field(default_factory=list)

    async def detach(self) -> dict[str, Any] | None:
        """Detach live `RuntimeProcess` handles (`_shell`, `_jobs`) before pause."""
        async with self._shell_lock:
            shell_state = (
                await self._shell.detach() if self._shell is not None else None
            )
            shell_buffer = bytes(self._shell_buffer)
        now = asyncio.get_running_loop().time()
        jobs_state: dict[str, Any] = {}
        for task_id, job in self._jobs.items():
            async with job.lock:
                proc_state = (
                    await job.process.detach()
                    if job.status is None and job.process is not None
                    else None
                )
                remaining = (
                    max(0.0, job.timeout - (now - job.started_at))
                    if job.timeout and job.started_at
                    else 0.0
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
        if self._shell is not None:
            await self._shell.reattach()
        for job in self._jobs.values():
            if job.status is None and job.process is not None:
                await job.process.reattach()

    def _start_job_collector(self, job: _Job, timeout: float) -> None:
        assert job.process is not None
        process = job.process

        async def collect(stream) -> None:
            last_flush = 0.0
            async for chunk in stream:
                async with job.lock:
                    job.output.extend(chunk)
                    if len(job.output) > job.max_bytes:
                        removed = len(job.output) - job.max_bytes
                        del job.output[:removed]
                        job.cursor = max(0, job.cursor - removed)
                    if job.log:
                        now = asyncio.get_running_loop().time()
                        if now - last_flush >= 0.5:
                            last_flush = now
                            with contextlib.suppress(Exception):
                                await self.runtime.write(job.log, bytes(job.output))

        async def complete() -> None:
            try:
                async with asyncio.timeout(timeout or None):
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
                job = _Job(None, status=entry.get("status", 0), **common)
                fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
                fut.set_result(None)
                job.done = fut  # type: ignore[assignment]
                self._jobs[task_id] = job
                continue
            proc = await self.runtime.attach_exec(proc_state)
            remaining = float(entry.get("remaining_timeout") or 0.0)
            job = _Job(
                proc,
                status=entry.get("status"),
                timeout=remaining,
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
        self._start_job_collector(job, timeout)
        self._jobs[task_id] = job
        return task_id, job

    async def aclose(self) -> None:
        if self._shell is not None:
            await self._shell.terminate()
            self._shell = None
        for job in self._jobs.values():
            if job.status is None and job.process is not None:
                await job.process.terminate()
            if job.done is not None:
                job.done.cancel()
        await asyncio.gather(
            *(job.done for job in self._jobs.values() if job.done is not None),
            return_exceptions=True,
        )

    async def _background(self, command: str, timeout: float) -> str:
        if len(command.encode()) <= 65536:
            process = await self.runtime.exec(["bash", "-c", command], {})
        else:
            process = await self.runtime.exec(["bash", "-s"], {})
            data = command.encode()
            for offset in range(0, len(data), 65536):
                await process.write(data[offset : offset + 65536])
            await process.write(b"\nexit $?\n")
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
            for offset in range(0, len(payload), 65536):
                await self._shell.write(payload[offset : offset + 65536])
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

    async def __call__(self, call: ToolCall) -> ToolMessage:
        permission = (
            "edit"
            if self.harness == "opencode" and call.name in {"write", "patch"}
            else call.name
        )
        if any(
            fnmatch.fnmatchcase(permission, pattern) for pattern in self.disabled_tools
        ):
            return ToolMessage(
                tool_call_id=call.id,
                name=call.name,
                content=f"error: tool {call.name!r} is disabled",
            )
        name = call.name.lower()
        if name not in _OPERATIONS or call.name not in _NATIVE_NAMES.get(
            self.harness, set()
        ):
            return ToolMessage(
                tool_call_id=call.id,
                name=call.name,
                content=f"error: split {self.harness} has no remote implementation for tool {call.name!r}",
            )
        model, operation = _OPERATIONS[name]
        if name == "patch" and self.harness == "hermes_agent":
            try:
                raw_parsed = json.loads(call.arguments or "{}")
            except json.JSONDecodeError:
                raw_parsed = None
            if isinstance(raw_parsed, dict) and "patch" not in raw_parsed:
                model, operation = _Edit, "edit"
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
                if self.harness == "bash":
                    timeout = 3600.0
                    command = args.command
                    if self._cwd:
                        command = f"cd -- {shlex.quote(self._cwd)} && {command}"
                    try:
                        async with asyncio.timeout(timeout):
                            result = await run_shell(self.runtime, command, {})
                        content = result.stdout + result.stderr
                    except TimeoutError:
                        content = f"error: tool timed out after {timeout:g} seconds"
                else:
                    # Claude's timeout is milliseconds; Pi and Kimi use seconds.
                    timeout = (
                        args.timeoutMs / 1000
                        if args.timeoutMs is not None
                        else args.timeout
                        / (
                            1000
                            if self.harness in {"claude_code", "opencode"}
                            and "timeout" in args.model_fields_set
                            else 1
                        )
                    )
                    command = args.command
                    cwd = args.cwd or self._cwd
                    if cwd:
                        command = f"cd -- {shlex.quote(cwd)} && {command}"
                    if args.run_in_background:
                        content = await self._background(command, timeout)
                    elif self.harness in {"deepseek", "hermes_agent"}:
                        content = await self._persistent_bash(
                            args.command, timeout or None, args.cwd
                        )
                    else:
                        try:
                            async with asyncio.timeout(timeout or None):
                                result = await run_shell(self.runtime, command, {})
                            content = result.stdout + result.stderr
                            if result.exit_code:
                                if self.harness == "stirrup":
                                    content = (
                                        f"exit_code: {result.exit_code}\n{content}"
                                    )
                                else:
                                    content += f"\n[Command finished with exit code {result.exit_code}]"
                        except TimeoutError:
                            content = (
                                f"error: command timed out after {timeout:g} seconds"
                            )
            elif operation in {"task_output", "task_stop"}:
                assert isinstance(args, _Task)
                job = self._jobs.get(args.task_id)
                if job is None:
                    content = f"error: task {args.task_id!r} not found"
                else:
                    if (
                        operation == "task_stop"
                        and job.status is None
                        and job.process is not None
                    ):
                        await job.process.kill()
                    if args.block or operation == "task_stop":
                        assert job.done is not None
                        try:
                            await asyncio.wait_for(
                                asyncio.shield(job.done), args.timeout / 1000
                            )
                        except TimeoutError:
                            pass
                    content = f"task_id: {args.task_id}\nstatus: {'running' if job.status is None else 'completed'}\nexit_code: {job.status}\n{job.output.decode(errors='replace')}"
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
                        key: {
                            "status": "running" if job.status is None else "completed",
                            "exit_code": job.status,
                        }
                        for key, job in self._jobs.items()
                        if task_id is None or key == task_id
                    }
                )
            elif operation == "process_manage":
                assert isinstance(args, _ProcessManage)
                if args.action == "list":
                    content = json.dumps(
                        {
                            "sessions": [
                                {
                                    "session_id": key,
                                    "status": "running"
                                    if job.status is None
                                    else "completed",
                                    "exit_code": job.status,
                                }
                                for key, job in self._jobs.items()
                            ]
                        }
                    )
                else:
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
                        content = f"error: session {args.session_id!r} not found"
                    else:
                        if (
                            args.action == "kill"
                            and job.status is None
                            and job.process is not None
                        ):
                            await job.process.kill()
                            if job.done is not None:
                                await asyncio.shield(job.done)
                        elif args.action == "wait" and job.done is not None:
                            try:
                                await asyncio.wait_for(
                                    asyncio.shield(job.done), args.timeout
                                )
                            except TimeoutError:
                                pass
                        elif (
                            args.action in {"write", "submit"}
                            and job.status is None
                            and job.process is not None
                        ):
                            payload = (
                                args.data + ("\n" if args.action == "submit" else "")
                            ).encode()
                            await job.process.write(payload)
                        text_out = job.output.decode(errors="replace")
                        if args.action == "log":
                            lines = text_out.splitlines()
                            start = (
                                args.offset
                                if args.offset is not None
                                else max(0, len(lines) - args.limit)
                            )
                            text_out = "\n".join(lines[start : start + args.limit])
                        content = json.dumps(
                            {
                                "session_id": sid,
                                "status": "running"
                                if job.status is None
                                else "completed",
                                "exit_code": job.status,
                                "output": text_out,
                            }
                        )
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
            elif operation == "todo_read":
                content = json.dumps(self._todos)
            elif operation == "plan":
                content = (
                    "Plan mode enabled"
                    if name == "enterplanmode"
                    else "Plan mode finished"
                )
            elif operation == "image":
                assert isinstance(args, _Path)
                path = args.path
                if self._cwd and not path.startswith("/"):
                    path = f"{self._cwd}/{path}"
                mime = mimetypes.guess_type(path)[0] or "application/octet-stream"
                if not mime.startswith("image/"):
                    content = "error: the requested file is not a supported image"
                else:
                    try:
                        data = await self.runtime.read(path, max_bytes=20 * 1024 * 1024)
                    except (OSError, SandboxError) as error:
                        content = f"error: {error}"
                    else:
                        content = [
                            ImageUrlContentPart(
                                image_url=ImageUrlSource(
                                    url=f"data:{mime};base64,{base64.b64encode(data).decode()}"
                                )
                            )
                        ]
            else:
                if isinstance(args, _Search):
                    if args.output_mode == "files_only":
                        args.output_mode = "files_with_matches"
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
                    if (
                        self.harness in {"pi", "opencode", "hermes_agent"}
                        and "output_mode" not in args.model_fields_set
                    ):
                        args.output_mode = "content"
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
