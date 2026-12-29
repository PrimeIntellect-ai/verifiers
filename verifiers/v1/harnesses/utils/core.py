"""Chat loop, local tools, and interception hook for bundled chat programs."""

import argparse
import asyncio
import fcntl
import hashlib
import json
import logging
import os
import select
import selectors
import struct
import subprocess
import termios
import threading
import time
import traceback
from contextlib import AsyncExitStack, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

import certifi
import httpx
from openai import (
    APIConnectionError,
    APIStatusError,
    AsyncOpenAI,
    DefaultAsyncHttpxClient,
    omit,
)
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice, ChoiceLogprobs
from openai.types.chat.chat_completion_message import FunctionCall
from openai.types.chat.chat_completion_message_custom_tool_call import (
    ChatCompletionMessageCustomToolCall,
    Custom,
)
from openai.types.chat.chat_completion_message_tool_call import (
    ChatCompletionMessageToolCall,
    Function,
)
from pydantic import AnyHttpUrl, ValidationError
from tenacity import (
    AsyncRetrying,
    before_sleep_log,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

if TYPE_CHECKING:
    # The harness bundles this module into the generated script before execution.
    from verifiers.v1.harnesses.utils.compaction import (  # noqa: TC004
        COMPACTION_ATTEMPTS,
        TOOL_OUTPUT_MAX_BYTES,
        CompactionFailed,
        CompactionFormatViolation,
        Compactor,
        bound_tool_message,
        compactable,
        discover_threshold,
        estimated_tokens,
        is_context_overflow,
    )
    from verifiers.v1.harnesses.utils.mcp import call_mcp, connect_mcp  # noqa: TC004
    from verifiers.v1.utils.network import network_rule_matches  # noqa: TC004

# Mirrors of verifiers.v1.errors' reserved exit codes;
# this bundled script cannot import verifiers.
MODEL_TRANSPORT_ERROR_EXIT_CODE = 97
COMPACTION_FAILED_EXIT_CODE = 98
COMPACTION_FORMAT_VIOLATION_EXIT_CODE = 99

SERPER_URL = "https://google.serper.dev/search"

BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a bash command and return its combined stdout and stderr.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The bash command to run."}
            },
            "required": ["command"],
        },
    },
}

EDIT_TOOL = {
    "type": "function",
    "function": {
        "name": "edit",
        "description": (
            "Replace a unique string in a file. old_str must appear exactly once in the file."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "File path (relative to cwd or absolute).",
                },
                "old_str": {
                    "type": "string",
                    "description": "Exact string to find (must appear exactly once).",
                },
                "new_str": {"type": "string", "description": "Replacement string."},
            },
            "required": ["path", "old_str", "new_str"],
        },
    },
}

SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search",
        "description": (
            "Run a web search via Serper (Google) and return the top organic results as title, "
            "URL, and snippet. Issue focused queries and call it several times to cover different "
            "angles; use the bash tool (e.g. curl) to read a result page in full."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The search query."},
                "num_results": {
                    "type": "integer",
                    "description": "Number of results to return (default 5).",
                },
            },
            "required": ["query"],
        },
    },
}


def format_results(results, query: str) -> str:
    """Format Serper organic results as title/URL/snippet blocks."""
    sections = []
    for i, result in enumerate(results, 1):
        title = (result.get("title") or "").strip() or "Untitled"
        lines = [f"Result {i}: {title}"]
        link = (result.get("link") or "").strip()
        if link:
            lines.append(f"URL: {link}")
        snippet = (result.get("snippet") or "").strip()
        if snippet:
            lines.append(f"  - {snippet}")
        sections.append("\n".join(lines))
    if not sections:
        return f"No results returned for query: {query}"
    return "\n\n---\n\n".join(sections)


def run_search(
    query: str,
    api_key: str,
    num_results: int = 5,
    network_block: list[str] | None = None,
) -> str:
    """Serper Google web search -> formatted organic results.

    The key arrives as an argument (handed in by the harness over argv, like the interception
    secret) instead of from `$SERPER_API_KEY`, so the agent's `bash` subprocesses never inherit it.
    The whole call is wrapped so a bad query or malformed payload becomes a tool error rather than
    raising out of the chat loop and killing the rollout."""
    if not api_key:
        return "Error: no Serper API key (SERPER_API_KEY was not set in the eval environment)"
    # num_results comes straight from model tool JSON, so it may be a non-int (e.g. "ten"); coerce
    # defensively — `organic[:num_results]` would otherwise raise on a bad slice.
    try:
        num_results = max(1, int(num_results))
    except (TypeError, ValueError):
        num_results = 5
    try:
        response = httpx.post(
            SERPER_URL,
            json={"q": query},
            headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
            timeout=45,
        )
        response.raise_for_status()
        organic = response.json().get("organic") or []
        if network_block:
            filtered = []
            for result in organic:
                try:
                    url = AnyHttpUrl(result.get("link", ""))
                except ValidationError:
                    continue
                if not any(
                    network_rule_matches(
                        rule,
                        url.scheme,
                        url.host.strip("[]"),
                        url.port,
                        subdomains=True,
                    )
                    for rule in network_block
                ):
                    filtered.append(result)
            organic = filtered
        return format_results(organic[:num_results], query)
    except Exception as e:  # noqa: BLE001 - tool failures are returned to the model
        return f"search failed ({e}). Try again or rephrase the query."


class _BashOutput:
    def __init__(self) -> None:
        self.head = b""
        self.tail = b""
        self.size = 0

    def add(self, chunk: bytes) -> None:
        self.head += chunk[: max(0, TOOL_OUTPUT_MAX_BYTES - len(self.head))]
        self.tail = (self.tail + chunk)[-TOOL_OUTPUT_MAX_BYTES:]
        self.size += len(chunk)


BASH_TIMEOUT = 3600

EXIT_GRACE = 0.5
"""Seconds to keep reading after bash exits, e.g. for a process substitution."""

BACKGROUND_NOTE = "[a process started by this command is still running and holds its output; later output is not shown]"


def _pending(fd: int) -> int:
    """Bytes waiting in a pipe right now."""
    return struct.unpack("i", fcntl.ioctl(fd, termios.FIONREAD, b"\0" * 4))[0]


def _at_end(fd: int) -> bool:
    """Whether every writer has closed the pipe; late bytes read here are dropped."""
    poller = select.poll()  # select.select rejects fds >= 1024
    poller.register(fd, select.POLLIN)
    if not poller.poll(0):
        return False
    return not os.read(fd, 65536)


def _discard_until_eof(fd: int) -> None:
    """Read a held pipe to EOF, so its writer neither blocks nor gets SIGPIPE."""
    with open(fd, "rb", buffering=0) as pipe:
        while pipe.read(65536):
            pass


def _drain_in_background(fd: int) -> None:
    """Drain a held pipe on a daemon thread; never raises."""
    try:
        copy = os.dup(fd)
    except OSError:
        return
    try:
        threading.Thread(target=_discard_until_eof, args=(copy,), daemon=True).start()
    except Exception:  # noqa: BLE001 - e.g. no more threads
        with suppress(OSError):
            os.close(copy)


_WORKSPACE_REV_MAX_ENTRIES = 512
_WORKSPACE_REV_MAX_FILE_BYTES = 1_048_576
_WORKSPACE_REV_TIMEOUT = 1.0


def workspace_revision(cwd: str | Path | None = None) -> str | None:
    """Return a deterministic `git:<head>:<worktree-digest>` fingerprint, or None outside git.

    Captures HEAD plus the exact dirty/untracked worktree state (file contents up to 1 MiB,
    stat metadata for larger files) so trace analysis can tell whether a later edit modified
    the workspace after an earlier passing test run.
    """
    workdir = str(cwd) if cwd is not None else os.getcwd()
    try:
        top = subprocess.run(
            ["git", "rev-parse", "--show-toplevel", "HEAD"],
            cwd=workdir,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=_WORKSPACE_REV_TIMEOUT,
            check=False,
        )
        if top.returncode != 0:
            return None
        lines = top.stdout.splitlines()
        if len(lines) < 2:
            return None
        root, head = Path(lines[0]), lines[1].strip()
        status = subprocess.run(
            ["git", "status", "--porcelain=v1", "-z", "--untracked-files=normal"],
            cwd=root,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=_WORKSPACE_REV_TIMEOUT,
            check=False,
        )
        if status.returncode != 0:
            return None
    except (OSError, subprocess.SubprocessError):
        return None

    entries: list[tuple[bytes, bytes]] = []
    tokens = status.stdout.split(b"\0")
    i = 0
    while i < len(tokens):
        token = tokens[i]
        i += 1
        if not token or len(token) < 4:
            continue
        xy = token[:2]
        rel = token[3:]
        entries.append((xy, rel))
        # Renames/copies emit an extra NUL-terminated source path immediately after.
        if xy[:1] in (b"R", b"C") or xy[1:2] in (b"R", b"C"):
            i += 1
    entries.sort()

    digest = hashlib.sha256()
    digest.update(head.encode("utf-8"))
    digest.update(b"\0")
    digest.update(str(len(entries)).encode("ascii"))
    digest.update(b"\0")
    for xy, rel in entries[:_WORKSPACE_REV_MAX_ENTRIES]:
        digest.update(xy)
        digest.update(b":")
        digest.update(rel)
        digest.update(b"\0")
        try:
            target = root / os.fsdecode(rel)
            if target.is_file() and not target.is_symlink():
                stat = target.stat()
                if stat.st_size <= _WORKSPACE_REV_MAX_FILE_BYTES:
                    digest.update(target.read_bytes())
                else:
                    digest.update(f"stat:{stat.st_size}:{stat.st_mtime_ns}".encode())
        except OSError:
            digest.update(b"<unreadable>")
        digest.update(b"\0")
    return f"git:{head[:12]}:{digest.hexdigest()[:16]}"


def _run_bash_detailed(command: str) -> tuple[str, dict[str, Any]]:
    started = time.time()
    cwd = os.getcwd()
    held_open = False
    timed_out = False
    returncode: int | None = None
    size: int | None = None
    truncated = False
    try:
        with subprocess.Popen(
            ["bash", "-c", command],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as process:
            stdout, stderr = _BashOutput(), _BashOutput()
            deadline = time.monotonic() + BASH_TIMEOUT
            exited = None
            try:
                with selectors.DefaultSelector() as selector:
                    assert process.stdout is not None and process.stderr is not None
                    selector.register(process.stdout, selectors.EVENT_READ, stdout)
                    selector.register(process.stderr, selectors.EVENT_READ, stderr)
                    while selector.get_map():
                        now = time.monotonic()
                        if exited is None and process.poll() is not None:
                            exited = now
                        if exited is None:
                            if now >= deadline:
                                timed_out = True
                                raise subprocess.TimeoutExpired(
                                    process.args, BASH_TIMEOUT
                                )
                            wait = min(deadline - now, 0.1)
                        elif now - exited < EXIT_GRACE:
                            # A process bash did not wait for may still be writing.
                            wait = exited + EXIT_GRACE - now
                        else:
                            # A pipe still open is held by a job left running.
                            for key in list(selector.get_map().values()):
                                pending = _pending(key.fd)
                                while pending > 0:
                                    chunk = os.read(key.fd, min(pending, 65536))
                                    if not chunk:
                                        break
                                    pending -= len(chunk)
                                    key.data.add(chunk)
                                selector.unregister(key.fileobj)
                                if not _at_end(key.fd):
                                    held_open = True
                                    _drain_in_background(key.fd)
                            break
                        for key, _ in selector.select(wait):
                            chunk = os.read(key.fd, 8192)
                            if chunk:
                                key.data.add(chunk)
                            else:
                                selector.unregister(key.fileobj)
                    process.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                timed_out = True
                raise
            finally:
                # Do not communicate() here: descendants may still hold the pipes.
                if process.returncode is None:
                    process.kill()
                    process.wait()
                returncode = process.returncode
        size = stdout.size + stderr.size
        # Leave room for the note.
        budget = TOOL_OUTPUT_MAX_BYTES - (
            len(BACKGROUND_NOTE.encode()) + 1 if held_open else 0
        )
        if size <= budget:
            # A held pipe may be cut mid-character.
            text = "".join(
                output.head.decode(errors="replace")
                .replace("\r\n", "\n")
                .replace("\r", "\n")
                for output in (stdout, stderr)
            )
        else:
            truncated = True
            marker = f"\n[... bash output truncated; {size} bytes total ...]\n"
            keep = (budget - len(marker.encode())) // 2
            # Preserve stdout-then-stderr ordering, including when just one is large.
            head = (stdout.head + stderr.head)[:keep].decode(errors="ignore")
            tail = (stdout.tail + stderr.tail)[-keep:].decode(errors="ignore")
            text = head + marker + tail
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        if held_open:
            text += ("\n" if text and not text.endswith("\n") else "") + BACKGROUND_NOTE
        meta = {
            "status": "ok" if returncode == 0 else "error",
            "exit_code": returncode,
            "timed_out": False,
            "detached_jobs": held_open,
            "cwd": cwd,
            "command": command if isinstance(command, str) else None,
            "workspace_revision": workspace_revision(cwd),
            "output_bytes": size,
            "truncated": truncated,
            "time": {"start": started, "end": time.time()},
        }
        return text, meta
    except Exception as e:  # noqa: BLE001 - tool failures are returned to the model
        text = f"error: {e}"
        meta = {
            "status": "timeout" if timed_out else "error",
            "exit_code": returncode,
            "timed_out": timed_out,
            "detached_jobs": held_open,
            "cwd": cwd,
            "command": command if isinstance(command, str) else None,
            "workspace_revision": workspace_revision(cwd),
            "output_bytes": len(text.encode("utf-8")) if size is None else size,
            "truncated": truncated,
            "time": {"start": started, "end": time.time()},
        }
        return text, meta


def run_bash(command: str) -> str:
    return _run_bash_detailed(command)[0]


def _run_edit_detailed(
    path: Any, old_str: Any, new_str: Any
) -> tuple[str, dict[str, Any]]:
    started = time.time()
    cwd = os.getcwd()

    def _error(text: str, resolved: Path | None = None) -> tuple[str, dict[str, Any]]:
        return text, {
            "status": "error",
            "cwd": cwd,
            "path": str(resolved)
            if resolved is not None
            else (path if isinstance(path, str) else None),
            "file_sha256": None,
            "workspace_revision": workspace_revision(
                resolved.parent
                if resolved is not None and resolved.parent.exists()
                else cwd
            ),
            "output_bytes": len(text.encode("utf-8")),
            "truncated": False,
            "time": {"start": started, "end": time.time()},
        }

    if not isinstance(path, str) or not path:
        return _error("error: 'path' is required")
    if not isinstance(old_str, str) or not isinstance(new_str, str):
        return _error("error: 'old_str' and 'new_str' must be strings")
    if not old_str:
        # '' matches everywhere (''.count('') == 1 on an empty file), so it would insert
        # rather than replace — reject it to keep the "exactly once" contract honest.
        return _error("error: 'old_str' must be a non-empty string")
    filepath = Path(path)
    if not filepath.is_absolute():
        filepath = Path.cwd() / filepath
    if not filepath.exists():
        return _error(f"error: {path} not found", filepath)
    # Reading/writing can fail on a directory, permissions, or non-text content; return the
    # error as a tool result instead of letting it abort the chat loop.
    try:
        content = filepath.read_text()
    except Exception as e:  # noqa: BLE001 - tool failures are returned to the model
        return _error(f"error: could not read {path}: {e}", filepath)
    count = content.count(old_str)
    if count != 1:
        return _error(
            f"error: old_str must appear exactly once in {path} (found {count})",
            filepath,
        )
    updated = content.replace(old_str, new_str, 1)
    try:
        filepath.write_text(updated)
    except Exception as e:  # noqa: BLE001 - tool failures are returned to the model
        return _error(f"error: could not write {path}: {e}", filepath)
    text = f"Edited {path}"
    return text, {
        "status": "ok",
        "cwd": cwd,
        "path": str(filepath),
        "file_sha256": hashlib.sha256(updated.encode("utf-8")).hexdigest(),
        "workspace_revision": workspace_revision(filepath.parent),
        "output_bytes": len(text.encode("utf-8")),
        "truncated": False,
        "time": {"start": started, "end": time.time()},
    }


def run_edit(path: str, old_str: str, new_str: str) -> str:
    return _run_edit_detailed(path, old_str, new_str)[0]


def _accumulate_reasoning_details(
    details: list[dict],
    detail_parts: dict[int, tuple[str, list[str]]],
    delta_details: list[dict],
) -> None:
    """Fold streamed `reasoning_details` blocks in O(1) amortized per delta."""
    for detail in delta_details:
        previous = details[-1] if details else {}
        detail_type = detail.get("type")
        content_field = {
            "reasoning.summary": "summary",
            "reasoning.text": "text",
        }.get(detail_type)
        if (
            content_field
            and detail_type == previous.get("type")
            and all(
                previous.get(field_name) is None
                or detail.get(field_name) is None
                or previous[field_name] == detail[field_name]
                for field_name in ("id", "index", "format")
            )
        ):
            detail_parts.setdefault(
                len(details) - 1,
                (content_field, [previous.get(content_field) or ""]),
            )[1].append(detail.get(content_field) or "")
            for field_name in ("id", "index", "signature", "format"):
                if (
                    previous.get(field_name) is None
                    and detail.get(field_name) is not None
                ):
                    previous[field_name] = detail[field_name]
        else:
            details.append(dict(detail))


class _ExtraAccumulator:
    """O(N) recursive accumulator for arbitrary extra delta fields (strings, lists, dicts)."""

    def __init__(self) -> None:
        self.values: dict[str, Any] = {}
        self.str_parts: dict[str, list[str]] = {}
        self.nested: dict[str, _ExtraAccumulator] = {}

    def feed(self, key: str, value: Any) -> None:
        if value is None:
            return
        if key in self.str_parts:
            if isinstance(value, str):
                self.str_parts[key].append(value)
                return
            self.str_parts.pop(key)
        if key in self.nested:
            if isinstance(value, dict):
                self.nested[key].feed_dict(value)
                return
            self.nested.pop(key)
        if key not in self.values:
            if isinstance(value, str):
                self.str_parts[key] = [value]
                return
            if isinstance(value, dict):
                child = _ExtraAccumulator()
                child.feed_dict(value)
                self.nested[key] = child
                return
            self.values[key] = list(value) if isinstance(value, list) else value
            return
        existing = self.values[key]
        if isinstance(existing, list) and isinstance(value, list):
            existing.extend(value)
        elif isinstance(value, str):
            self.values.pop(key)
            self.str_parts[key] = [value]
        elif isinstance(value, dict):
            self.values.pop(key)
            child = _ExtraAccumulator()
            child.feed_dict(value)
            self.nested[key] = child
        else:
            self.values[key] = value

    def feed_dict(self, mapping: dict[str, Any]) -> None:
        for key, value in mapping.items():
            self.feed(key, value)

    def build(self) -> dict[str, Any]:
        result: dict[str, Any] = dict(self.values)
        for key, parts in self.str_parts.items():
            result[key] = "".join(parts)
        for key, child in self.nested.items():
            result[key] = child.build()
        return result


class _ToolCallAccumulator:
    def __init__(self) -> None:
        self.id_parts: list[str] = []
        self.type: str | None = None
        self.name_parts: list[str] = []
        self.arguments_parts: list[str] = []
        self.function_extras = _ExtraAccumulator()
        self.custom_name_parts: list[str] = []
        self.custom_input_parts: list[str] = []
        self.custom_extras = _ExtraAccumulator()
        self.extras = _ExtraAccumulator()

    def feed(self, delta) -> None:
        if delta.id is not None:
            self.id_parts.append(delta.id)
        if delta.type is not None:
            self.type = delta.type
        if delta.function is not None:
            if delta.function.name is not None:
                self.name_parts.append(delta.function.name)
            if delta.function.arguments is not None:
                self.arguments_parts.append(delta.function.arguments)
            if delta.function.model_extra:
                self.function_extras.feed_dict(delta.function.model_extra)
        extras = delta.model_extra or {}
        if extras:
            custom = extras.get("custom")
            if isinstance(custom, dict):
                if self.type is None:
                    self.type = "custom"
                if custom.get("name") is not None:
                    self.custom_name_parts.append(custom["name"])
                if custom.get("input") is not None:
                    self.custom_input_parts.append(custom["input"])
                for key, value in custom.items():
                    if key not in ("name", "input"):
                        self.custom_extras.feed(key, value)
            for key, value in extras.items():
                if key != "custom":
                    self.extras.feed(key, value)

    def build(self):
        extras = self.extras.build()
        call_id = "".join(self.id_parts)
        if self.type == "custom":
            return ChatCompletionMessageCustomToolCall.model_construct(
                id=call_id,
                type="custom",
                custom=Custom.model_construct(
                    name="".join(self.custom_name_parts),
                    input="".join(self.custom_input_parts),
                    **self.custom_extras.build(),
                ),
                **extras,
            )
        return ChatCompletionMessageToolCall.model_construct(
            id=call_id,
            type=self.type or "function",
            function=Function.model_construct(
                name="".join(self.name_parts),
                arguments="".join(self.arguments_parts),
                **self.function_extras.build(),
            ),
            **extras,
        )


class _ChoiceAccumulator:
    def __init__(self, index: int) -> None:
        self.index = index
        self.role: str | None = None
        self.content_parts: list[str] | None = None
        self.refusal_parts: list[str] | None = None
        self.function_call_name: list[str] | None = None
        self.function_call_args: list[str] | None = None
        self.tool_calls: dict[int, _ToolCallAccumulator] = {}
        self.reasoning_parts: list[str] = []
        self.reasoning_content_parts: list[str] = []
        self.reasoning_details: list[dict] = []
        self.reasoning_detail_parts: dict[int, tuple[str, list[str]]] = {}
        self.extras = _ExtraAccumulator()
        self.finish_reason: str | None = None
        self.logprobs_seen = False
        self.logprobs_content: list | None = None
        self.logprobs_refusal: list | None = None

    def feed(self, choice) -> None:
        delta = choice.delta
        if delta.role:
            self.role = delta.role
        if delta.content is not None:
            if self.content_parts is None:
                self.content_parts = []
            self.content_parts.append(delta.content)
        if delta.refusal is not None:
            if self.refusal_parts is None:
                self.refusal_parts = []
            self.refusal_parts.append(delta.refusal)
        audio = getattr(delta, "audio", None)
        if audio is not None:
            # Declared field on openai>=3.x ChoiceDelta (extra dict on 2.x).
            audio_dict = (
                audio
                if isinstance(audio, dict)
                else audio.model_dump(exclude_none=True)
            )
            self.extras.feed("audio", audio_dict)
        if delta.function_call is not None:
            if delta.function_call.name is not None:
                if self.function_call_name is None:
                    self.function_call_name = []
                self.function_call_name.append(delta.function_call.name)
            if delta.function_call.arguments is not None:
                if self.function_call_args is None:
                    self.function_call_args = []
                self.function_call_args.append(delta.function_call.arguments)
        for tool_delta in delta.tool_calls or ():
            slot = self.tool_calls.get(tool_delta.index)
            if slot is None:
                slot = _ToolCallAccumulator()
                self.tool_calls[tool_delta.index] = slot
            slot.feed(tool_delta)

        extras = delta.model_extra
        if extras:
            for key, value in extras.items():
                if value is None:
                    continue
                if key == "reasoning":
                    if value:
                        self.reasoning_parts.append(value)
                elif key == "reasoning_content":
                    if value:
                        self.reasoning_content_parts.append(value)
                elif key == "reasoning_details":
                    if value:
                        _accumulate_reasoning_details(
                            self.reasoning_details,
                            self.reasoning_detail_parts,
                            value,
                        )
                elif key == "audio":
                    continue
                else:
                    self.extras.feed(key, value)

        if choice.finish_reason:
            self.finish_reason = choice.finish_reason

        if choice.logprobs is not None:
            self.logprobs_seen = True
            if choice.logprobs.content is not None:
                if self.logprobs_content is None:
                    self.logprobs_content = []
                self.logprobs_content.extend(choice.logprobs.content)
            if choice.logprobs.refusal is not None:
                if self.logprobs_refusal is None:
                    self.logprobs_refusal = []
                self.logprobs_refusal.extend(choice.logprobs.refusal)

    def build(self) -> Choice:
        message_kwargs = self.extras.build()
        if self.reasoning_parts:
            message_kwargs["reasoning"] = "".join(self.reasoning_parts)
        if self.reasoning_content_parts:
            message_kwargs["reasoning_content"] = "".join(self.reasoning_content_parts)
        if self.reasoning_details:
            for detail_index, (
                content_field,
                parts,
            ) in self.reasoning_detail_parts.items():
                self.reasoning_details[detail_index][content_field] = "".join(parts)
            message_kwargs["reasoning_details"] = self.reasoning_details

        function_call = None
        if self.function_call_name is not None or self.function_call_args is not None:
            function_call = FunctionCall.model_construct(
                name="".join(self.function_call_name or ()),
                arguments="".join(self.function_call_args or ()),
            )
        tool_calls = (
            [self.tool_calls[idx].build() for idx in sorted(self.tool_calls)]
            if self.tool_calls
            else None
        )
        message = ChatCompletionMessage.model_construct(
            role=self.role or "assistant",
            content=(
                "".join(self.content_parts) if self.content_parts is not None else None
            ),
            refusal=(
                "".join(self.refusal_parts) if self.refusal_parts is not None else None
            ),
            function_call=function_call,
            tool_calls=tool_calls,
            **message_kwargs,
        )
        logprobs = (
            ChoiceLogprobs.model_construct(
                content=self.logprobs_content,
                refusal=self.logprobs_refusal,
            )
            if self.logprobs_seen
            else None
        )
        return Choice.model_construct(
            index=self.index,
            finish_reason=self.finish_reason,
            message=message,
            logprobs=logprobs,
        )


async def chat(
    client: AsyncOpenAI,
    model: str,
    messages: list[dict],
    tools: list[dict],
    *,
    tool_choice: str | None = None,
):
    kwargs = {"model": model, "messages": messages}
    if tools:
        kwargs["tools"] = tools
    if tools and tool_choice is not None:
        kwargs["tool_choice"] = tool_choice
    try:
        async for attempt in AsyncRetrying(
            retry=retry_if_exception_type((APIConnectionError, httpx.TransportError)),
            stop=stop_after_attempt(client.max_retries + 1),
            wait=wait_random_exponential(multiplier=0.5, max=8.0),
            before_sleep=before_sleep_log(logging.getLogger(__name__), logging.WARNING),
            reraise=True,
        ):
            # Reuse the interception server's body-digest replay guard on stream retries.
            retry_count = attempt.retry_state.attempt_number - 1
            headers = (
                {"x-stainless-retry-count": str(retry_count)} if retry_count else omit
            )
            raw_stream = await client.chat.completions.create(
                **kwargs,
                stream=True,
                stream_options={"include_usage": True},
                extra_headers=headers,
            )
            # The SDK retries request setup; only stream consumption is retried here.
            with attempt:
                return await _read_chat_completion(raw_stream)
    except (APIConnectionError, httpx.TransportError) as error:
        # Preserve the original transport error in stderr for the host's diagnostic.
        traceback.print_exc()
        raise SystemExit(MODEL_TRANSPORT_ERROR_EXIT_CODE) from error


async def _read_chat_completion(raw_stream) -> ChatCompletion:
    # Accumulate chunks directly in O(N) instead of via AsyncChatCompletionStream,
    # whose LogprobsContentDeltaEvent re-validates the full logprobs list on every
    # chunk (O(N^2)), and without auto-parsing tool arguments or treating
    # finish_reason="length" as an exception (compaction owns that decision).
    head = None
    choices: dict[int, _ChoiceAccumulator] = {}
    usage = None
    system_fingerprint = None
    service_tier = None
    async with raw_stream:
        async for chunk in raw_stream:
            if chunk.object != "chat.completion.chunk":
                continue
            if head is None:
                head = chunk
            if chunk.usage is not None:
                usage = chunk.usage
            if chunk.system_fingerprint is not None:
                system_fingerprint = chunk.system_fingerprint
            if chunk.service_tier is not None:
                service_tier = chunk.service_tier
            for choice in chunk.choices:
                acc = choices.get(choice.index)
                if acc is None:
                    acc = _ChoiceAccumulator(choice.index)
                    choices[choice.index] = acc
                acc.feed(choice)
    if (
        head is None
        or not choices
        or any(acc.finish_reason is None for acc in choices.values())
    ):
        raise APIConnectionError(
            message="Model stream ended before a completion finished",
            request=raw_stream.response.request,
        )
    return ChatCompletion.model_construct(
        id=head.id,
        object="chat.completion",
        created=head.created,
        model=head.model,
        choices=[choices[idx].build() for idx in sorted(choices)],
        usage=usage,
        system_fingerprint=system_fingerprint,
        service_tier=service_tier,
    )


async def gate_tool_call(
    client: httpx.AsyncClient, url: str, api_key: str, call
) -> dict:
    """Ask the rollout's gate before running `call`. A denial carries the result to record
    in place of executing; a stopped rollout ends the program."""
    try:
        arguments = json.loads(call.function.arguments or "{}")
    except json.JSONDecodeError:
        arguments = call.function.arguments
    response = await client.post(
        url,
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "tool_call_id": call.id,
            "name": call.function.name,
            "arguments": arguments,
        },
    )
    response.raise_for_status()
    decision = response.json()
    if decision["action"] == "stop":
        raise RuntimeError(decision["reason"])
    return decision


def _tool_result_url(args: argparse.Namespace) -> str:
    interception_url = getattr(args, "tool_interception_url", "")
    if interception_url:
        return interception_url.rstrip("/") + "/result"
    base_url = getattr(args, "base_url", "")
    if not base_url:
        return ""
    base = base_url.rstrip("/").removesuffix("/v1")
    return f"{base}/tool/result"


async def report_tool_execution(
    client: httpx.AsyncClient | None,
    url: str,
    api_key: str,
    record: dict[str, Any],
) -> None:
    """Best-effort out-of-band provenance report to `POST /tool/result`."""
    if client is None or not url:
        return
    try:
        await client.post(
            url,
            json=record,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=5.0,
        )
    except Exception:
        logging.getLogger(__name__).debug(
            "tool execution provenance report failed", exc_info=True
        )


async def run_chat_loop(
    args: argparse.Namespace,
    compactor: "Compactor",
    messages: list[dict],
    dispatch: dict,
    servers: dict,
    tool_client: httpx.AsyncClient | None,
) -> None:
    """Run the tool-calling conversation until a text-only reply or context exhaustion."""
    result_url = _tool_result_url(args)
    while True:
        try:
            completion, messages = await compactor.complete(messages)
        except APIStatusError as error:
            # Without compaction (off, or on with no discoverable window to compact
            # against), context exhaustion is a budget limit, not a crash: end the run
            # with the transcript so far. When the compactor could act, it already
            # tried, so an overflow reaching here is a real failure.
            compacting = compactor.enabled and compactor.threshold is not None
            if compacting or not is_context_overflow(error):
                raise
            return
        message = completion.choices[0].message
        messages.append(message.model_dump(exclude_none=True))
        if not message.tool_calls:
            return
        tool_result_tokens = 0
        for call in message.tool_calls:
            name = call.function.name
            tool_message = {
                "role": "tool",
                "tool_call_id": call.id,
                "content": "",
                "name": name,
            }
            if args.tool_interception_url:
                assert tool_client is not None
                started = time.time()
                decision = await gate_tool_call(
                    tool_client, args.tool_interception_url, args.api_key, call
                )
                if decision["action"] == "deny":
                    denied = bound_tool_message(decision["message"])
                    messages.append(denied)
                    denied_text = str(denied.get("content", ""))
                    tool_result_tokens += estimated_tokens(denied_text)
                    await report_tool_execution(
                        tool_client,
                        result_url,
                        args.api_key,
                        {
                            "tool_call_id": call.id,
                            "tool": name,
                            "status": "denied",
                            "output_bytes": len(denied_text.encode("utf-8")),
                            "truncated": False,
                            "time": {"start": started, "end": time.time()},
                        },
                    )
                    continue
            started = time.time()
            meta: dict[str, Any] | None = None
            try:
                tool_args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError as e:
                content = f"error: invalid JSON in tool arguments ({e}); resend the call with valid JSON"
                meta = {"status": "error"}
            else:
                # Valid JSON can still be a non-object (`[]`, `42`, `null`).
                if not isinstance(tool_args, dict):
                    content = f"error: tool arguments must be a JSON object, got {type(tool_args).__name__}; resend as an object"
                    meta = {"status": "error"}
                elif name in dispatch:
                    content = await call_mcp(servers, dispatch, name, tool_args)
                    meta = {"status": "error" if content.startswith("error:") else "ok"}
                elif name == "bash" and args.bash:
                    content, meta = await asyncio.to_thread(
                        _run_bash_detailed, tool_args.get("command", "")
                    )
                elif name == "edit" and args.edit:
                    content, meta = await asyncio.to_thread(
                        _run_edit_detailed,
                        tool_args.get("path"),
                        tool_args.get("old_str"),
                        tool_args.get("new_str"),
                    )
                elif name == "search" and args.search:
                    content = await asyncio.to_thread(
                        run_search,
                        tool_args.get("query", ""),
                        args.serper_key,
                        tool_args.get("num_results", 5),
                        args.search_block,
                    )
                    meta = {"status": "error" if content.startswith("error:") else "ok"}
                else:
                    content = f"error: unknown tool {name!r}"
                    meta = {"status": "error"}
            raw_bytes = len(content.encode("utf-8"))
            tool_message["content"] = content
            tool_message = bound_tool_message(tool_message)
            bounded_content = str(tool_message["content"])
            messages.append(tool_message)
            tool_result_tokens += estimated_tokens(bounded_content)
            record: dict[str, Any] = {
                "tool_call_id": call.id,
                "tool": name,
                "output_bytes": raw_bytes,
                "truncated": bounded_content != content,
                "time": {"start": started, "end": time.time()},
            }
            if meta is not None:
                record.update(meta)
                if bounded_content != content:
                    record["truncated"] = True
            await report_tool_execution(tool_client, result_url, args.api_key, record)
        if compactor.reached(completion, tool_result_tokens) and compactable(messages):
            messages = await compactor.compact(messages)


def read_staged(path: str) -> bytes:
    """Read and delete a file the harness staged for this launch; empty without one."""
    if not path:
        return b""
    file = Path(path)
    data = file.read_bytes()
    file.unlink()
    return data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--system-prompt-file", default="")
    parser.add_argument("--initial-messages-file", default="")
    parser.add_argument("--mcp-config", default="")
    parser.add_argument("--tool-interception-url", default="")
    parser.add_argument("--bash", action="store_true")
    parser.add_argument("--compaction", action="store_true")
    parser.add_argument("--summarize-at-tokens", type=int)
    parser.add_argument("--compaction-attempts", type=int, default=COMPACTION_ATTEMPTS)
    parser.add_argument("--edit", action="store_true")
    parser.add_argument("--search", action="store_true")
    parser.add_argument("--search-block", type=json.loads, default=[])
    parser.add_argument("--serper-key", default="")
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    system_prompt = read_staged(args.system_prompt_file).decode()
    initial = json.loads(read_staged(args.initial_messages_file) or b"[]")
    # Minimal task images may lack a system CA bundle.
    client = AsyncOpenAI(
        base_url=args.base_url,
        api_key=args.api_key,
        timeout=httpx.Timeout(600.0 if args.bash else None, connect=5.0),
        http_client=DefaultAsyncHttpxClient(verify=certifi.where()),
    )
    tool_client = (
        httpx.AsyncClient(
            timeout=httpx.Timeout(None, connect=5.0),
            verify=certifi.where(),
        )
        if args.tool_interception_url or args.base_url
        else None
    )
    config = json.loads(args.mcp_config or "{}")
    tools = [BASH_TOOL] if args.bash else []
    reserved = {"bash"} if args.bash else set()
    if args.edit:
        tools.append(EDIT_TOOL)
        reserved.add("edit")
    if args.search:
        tools.append(SEARCH_TOOL)
        reserved.add("search")
    async with AsyncExitStack() as mcp_stack:
        if config.get("mcpServers"):
            mcp_tools, dispatch, servers = await asyncio.wait_for(
                connect_mcp(config, mcp_stack, reserved),
                timeout=None if args.bash else 60,
            )
        else:
            mcp_tools, dispatch, servers = [], {}, {}
        tools += mcp_tools
        messages = (
            [{"role": "system", "content": system_prompt}] if system_prompt else []
        )
        messages.extend(initial)
        compactor = Compactor(
            client,
            args.model,
            tools,
            args.compaction,
            args.summarize_at_tokens,
            args.compaction_attempts,
        )
        if compactor.enabled and compactor.threshold is None:
            compactor.threshold = await discover_threshold(client, args.model)
        # The initial conversation is the floor for checkpoint fallbacks: a first-turn
        # checkpoint must never retry from an empty base.
        compactor.note_good(messages)
        try:
            await run_chat_loop(
                args, compactor, messages, dispatch, servers, tool_client
            )
        except CompactionFormatViolation as error:
            traceback.print_exc()
            raise SystemExit(COMPACTION_FORMAT_VIOLATION_EXIT_CODE) from error
        except CompactionFailed as error:
            traceback.print_exc()
            raise SystemExit(COMPACTION_FAILED_EXIT_CODE) from error
    if tool_client is not None:
        await tool_client.aclose()


# Inert on package import; the entry point once this module ends the bundled script.
if __name__ == "__main__":
    asyncio.run(main())
