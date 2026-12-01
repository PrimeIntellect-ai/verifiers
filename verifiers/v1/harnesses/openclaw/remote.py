"""OpenClaw's shell/process tools executed through the task Runtime."""

import base64
import contextlib
import fnmatch
import json
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from verifiers.v1.harnesses.utils.remote import (
    NativeRemoteTools,
    _Job,
    native_tool_names,
)
from verifiers.v1.types import ToolCall, ToolMessage


class _Exec(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)

    command: str
    workdir: str | None = None
    env: dict[str, str] = Field(default_factory=dict)
    yieldMs: float = Field(default=10000, ge=0)
    awaitResults: bool = False
    background: bool = False
    timeoutSeconds: float = Field(default=1800, ge=0)
    pty: bool = False


class _Process(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)

    action: Literal[
        "list",
        "poll",
        "log",
        "write",
        "send-keys",
        "submit",
        "paste",
        "kill",
        "clear",
        "remove",
    ]
    sessionId: str | None = None
    data: str = ""
    keys: list[str] = Field(default_factory=list)
    hex: list[str] = Field(default_factory=list)
    literal: str = ""
    text: str = ""
    bracketed: bool = False
    eof: bool = False
    offset: int | None = Field(default=None, ge=0)
    limit: int = Field(default=200, ge=0)
    timeout: float = Field(default=0, ge=0)


# Encode stdin chunks so EOF can close the child's pipe without closing the
# provider's control stream. A PTY receives the terminal's EOF character.
_WORKER = r"""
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


def _session_result(job: _Job, session_id: str, *, log: _Process | None = None) -> dict:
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


_OPENCLAW_NATIVE = native_tool_names("openclaw") | {"exec", "process"}


@dataclass
class OpenClawRemoteTools(NativeRemoteTools):
    harness: str = "openclaw"
    native_tools: frozenset[str] = _OPENCLAW_NATIVE

    async def __call__(self, call: ToolCall) -> ToolMessage:
        if call.name not in {"exec", "process"}:
            return await super().__call__(call)
        if any(
            fnmatch.fnmatchcase(call.name, pattern) for pattern in self.disabled_tools
        ):
            return ToolMessage(
                tool_call_id=call.id,
                name=call.name,
                content=f"error: tool {call.name!r} is disabled",
            )
        try:
            if call.name == "exec":
                args = _Exec.model_validate_json(call.arguments or "{}")
                process = await self.runtime.exec(
                    [
                        "bash",
                        "-c",
                        _WORKER,
                        "openclaw",
                        args.workdir or "",
                        "pty" if args.pty else "pipe",
                    ],
                    args.env,
                )
                raw = args.command.encode()
                for offset in range(0, len(raw), 49152):
                    await process.write(
                        base64.b64encode(raw[offset : offset + 49152]) + b"\n"
                    )
                await process.write(b".\n")
                session_id, job = self.start_job(
                    process,
                    command=args.command,
                    timeout=args.timeoutSeconds,
                    max_bytes=1024 * 1024,
                )
                await job.wait_for(
                    0
                    if args.background
                    else None
                    if args.awaitResults
                    else args.yieldMs / 1000
                )
                result = _session_result(job, session_id)
            else:
                result = await self.control(
                    _Process.model_validate_json(call.arguments or "{}")
                )
            content = json.dumps(result)
        except (ValidationError, ValueError) as error:
            content = f"error: invalid {call.name} arguments: {error}"
        return ToolMessage(tool_call_id=call.id, name=call.name, content=content)

    async def control(self, args: _Process) -> dict:
        sessions = self._jobs
        if args.action == "list":
            return {
                "sessions": [
                    {
                        "sessionId": key,
                        "command": job.command,
                        "running": job.status is None,
                    }
                    for key, job in sessions.items()
                ]
            }
        if args.sessionId not in sessions:
            raise ValueError("unknown sessionId")
        job = sessions[args.sessionId]
        if args.action in {"kill", "remove"}:
            if job.process is not None and job.status is None:
                await job.process.kill()
            with contextlib.suppress(Exception):
                await job.wait_for(None)
        if args.action in {"clear", "remove"}:
            if job.status is None:
                raise ValueError("cannot clear a running session")
            del sessions[args.sessionId]
            return {"sessionId": args.sessionId, "status": "removed"}
        if args.action in {"write", "send-keys", "submit", "paste"}:
            if job.status is not None or job.process is None:
                raise ValueError("session has exited")
            data = args.data.encode()
            if args.action == "submit":
                data = (args.data + "\r").encode()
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
        return _session_result(
            job, args.sessionId, log=args if args.action == "log" else None
        )
