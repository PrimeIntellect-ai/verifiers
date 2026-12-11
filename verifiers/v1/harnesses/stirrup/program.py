# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#     "stirrup[mcp] @ https://github.com/ArtificialAnalysis/Stirrup/archive/{version}.tar.gz",
#     "mcp==1.30.0",
#     "agent-client-protocol==1.1.0",
# ]
# ///
"""Expose Stirrup's agent loop as a rollout-scoped ACP agent over stdio."""

import argparse
import asyncio
import json
import sys
from contextlib import redirect_stdout, suppress
from contextvars import ContextVar
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from acp import (
    PROTOCOL_VERSION,
    RequestError,
    run_agent,
    stdio_streams,
)
from acp.schema import (
    AgentCapabilities,
    AgentMessageChunk,
    CloseSessionResponse,
    InitializeResponse,
    McpCapabilities,
    NewSessionResponse,
    PromptResponse,
    SessionCapabilities,
    SessionCloseCapabilities,
    SessionSystemPromptCapabilities,
    TextContentBlock,
)
from openai import APIError
from pydantic import BaseModel, Field
from stirrup import Agent
from stirrup.clients import chat_completions_client as _stirrup_cc
from stirrup.clients.chat_completions_client import ChatCompletionsClient
from stirrup.core.agent import SessionAgent
from stirrup.core.exceptions import OutputTokenLimitError
from stirrup.core.models import ToolMessage, UserMessage
from stirrup.tools import LocalCodeExecToolProvider, WebToolProvider
from stirrup.tools.mcp import MCPConfig, MCPToolProvider

# REMOTE_TOOL_CLIENT


class RuntimeCodeExecutionParams(BaseModel):
    """Shell command to execute in the sandboxed runtime."""

    cmd: Annotated[
        str,
        Field(description="Shell command to execute (bash syntax)."),
    ]


class RuntimeCodeExecToolProvider(LocalCodeExecToolProvider):
    """Expose Stirrup's `code_exec` schema; execution is routed over `/tool`."""

    def __init__(self, cwd: str, *, exec_url: str = "", exec_secret: str = ""):
        super().__init__()
        self.workspace = Path(cwd)
        self.exec_url = exec_url
        self.exec_secret = exec_secret
        self._check_lock = asyncio.Lock()
        self._check_pid = f"vf-stirrup-check-{uuid4().hex}"
        self._check_opened = False
        self._check_seq = 0

    async def __aenter__(self):
        # The pinned local backend only exposes temporary directories and its
        # default parameter schema forbids absolute paths. Verifiers owns
        # sandbox isolation, so expose an unrestricted schema for this workspace.
        self._temp_dir = self.workspace
        tool = self.get_code_exec_tool()
        return tool.model_copy(update={"parameters": RuntimeCodeExecutionParams})

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        self._temp_dir = None
        await self._close_check_worker()

    async def _close_check_worker(self) -> None:
        if not self._check_opened or not self.exec_url:
            return
        old_pid = self._check_pid
        self._check_opened = False
        self._check_pid = f"vf-stirrup-check-{uuid4().hex}"
        self._check_seq = 0
        with suppress(Exception):
            await asyncio.to_thread(
                _vf_post_json,  # noqa: F821 - injected shared client
                self.exec_url,
                self.exec_secret,
                {
                    "operation": "kill",
                    "process_id": old_pid,
                    "request_id": uuid4().hex,
                },
                retries=1,
                timeout=10,
            )

    def _reset_check_worker_sync(self) -> None:
        old_pid = self._check_pid
        was_opened = self._check_opened
        self._check_opened = False
        self._check_pid = f"vf-stirrup-check-{uuid4().hex}"
        self._check_seq = 0
        if was_opened and self.exec_url:
            with suppress(Exception):
                _vf_post_json(  # noqa: F821
                    self.exec_url,
                    self.exec_secret,
                    {
                        "operation": "kill",
                        "process_id": old_pid,
                        "request_id": uuid4().hex,
                    },
                    retries=1,
                    timeout=5,
                )

    def _query_check_worker_sync(self, path_str: str) -> bool:
        import base64
        import http.client
        import struct
        import urllib.parse

        def _read_exact_stream(resp, n: int) -> bytes | None:
            out = bytearray()
            while len(out) < n:
                part = resp.read1(n - len(out))
                if not part:
                    return None
                out.extend(part)
            return bytes(out)

        if "\n" in path_str or "\r" in path_str:
            return False
        if not self._check_opened:
            _vf_post_json(  # noqa: F821
                self.exec_url,
                self.exec_secret,
                {
                    "operation": "open",
                    "process_id": self._check_pid,
                    "request_id": uuid4().hex,
                    "worker": "vf_stirrup_check",
                },
                retries=2,
                timeout=30,
            )
            self._check_opened = True
            self._check_seq = 0
        nonce = uuid4().hex
        _vf_post_json(  # noqa: F821
            self.exec_url,
            self.exec_secret,
            {
                "operation": "write",
                "process_id": self._check_pid,
                "request_id": uuid4().hex,
                "data": base64.b64encode(f"{nonce}\t{path_str}\n".encode()).decode(),
            },
            retries=2,
            timeout=30,
        )
        parts = urllib.parse.urlsplit(self.exec_url)
        stream_path = (parts.path or "/execution").rstrip("/") + "/stream"
        query = urllib.parse.urlencode(
            {
                "process_id": self._check_pid,
                "stream": "stdout",
                "after_seq": self._check_seq,
            }
        )
        cls = (
            http.client.HTTPSConnection
            if parts.scheme == "https"
            else http.client.HTTPConnection
        )
        conn = cls(parts.hostname, parts.port, timeout=30)
        buf = bytearray()
        prefix = f"{nonce}\t".encode()
        try:
            conn.request(
                "GET",
                f"{stream_path}?{query}",
                headers={"Authorization": f"Bearer {self.exec_secret}"},
            )
            resp = conn.getresponse()
            if resp.status != 200:
                raise RuntimeError(
                    f"vf_stirrup_check stream returned HTTP {resp.status}"
                )
            while True:
                while b"\n" in buf:
                    idx = buf.index(b"\n")
                    line = bytes(buf[:idx]).rstrip(b"\r")
                    del buf[: idx + 1]
                    if line.startswith(prefix):
                        return line[len(prefix) :].strip() == b"1"
                hdr = _read_exact_stream(resp, 12)
                if hdr is None:
                    raise EOFError("vf_stirrup_check stream ended before reply")
                seq, size = struct.unpack("!QI", hdr)
                if (seq == 0 and size == 0) or seq == (1 << 64) - 1:
                    raise EOFError("vf_stirrup_check worker exited")
                if size == 0:
                    continue
                chunk = _read_exact_stream(resp, size)
                if chunk is None:
                    raise EOFError("vf_stirrup_check frame truncated")
                self._check_seq = seq
                buf.extend(chunk)
        finally:
            conn.close()

    async def file_exists(self, path: str) -> bool:
        if self._temp_dir is None:
            raise RuntimeError("ExecutionEnvironment not started.")
        target = Path(path)
        if not target.is_absolute():
            target = self._temp_dir / target
        try:
            resolved = target.resolve()
            in_workspace = resolved.is_relative_to(self._temp_dir.resolve())
        except OSError:
            in_workspace = False
        if in_workspace:
            return resolved.exists() and resolved.is_file()
        # Files outside the mounted workspace (e.g. `/tmp/verdict.json` in an
        # agentic judge) live in the worker sandbox; verify existence through one
        # persistent `vf_stirrup_check` worker on `/execution` (without going through
        # the sampled `/tool` gate) while keeping local `read_file_bytes` /
        # `write_file_bytes` confined by `super()._resolve_and_validate_path`.
        if not self.exec_url:
            return False
        async with self._check_lock:
            for attempt in range(2):
                try:
                    return await asyncio.to_thread(
                        self._query_check_worker_sync, str(target)
                    )
                except Exception:  # noqa: BLE001
                    await asyncio.to_thread(self._reset_check_worker_sync)
                    if attempt == 1:
                        return False
        return False

    async def run_command(self, cmd, *, timeout=None):
        raise RuntimeError(
            "Stirrup code_exec must execute through the remote tool gate"
        )


_RAW_REASONING_KEY = "_vf_raw_reasoning"
_raw_reasoning: ContextVar[list[dict] | None] = ContextVar(
    "_vf_raw_reasoning", default=None
)
_orig_to_openai_messages = _stirrup_cc.to_openai_messages


def _to_openai_messages_with_raw_reasoning(msgs, *args, **kwargs):
    wire_messages = _orig_to_openai_messages(msgs, *args, **kwargs)
    for msg, wire in zip(msgs, wire_messages, strict=True):
        metadata = getattr(msg, "metadata", None)
        raw = metadata.get(_RAW_REASONING_KEY) if isinstance(metadata, dict) else None
        if not raw:
            continue
        if raw.get("reasoning"):
            wire.pop("reasoning_content", None)  # Stirrup's copy of `reasoning`
        wire.update(raw)
    return wire_messages


_stirrup_cc.to_openai_messages = _to_openai_messages_with_raw_reasoning


class _ReasoningChatClient(ChatCompletionsClient):
    """Replay the provider's `reasoning` and `reasoning_details` fields verbatim."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        orig_create = self._client.chat.completions.create

        async def _create(**req_kwargs):
            resp = await orig_create(**req_kwargs)
            msg = resp.choices[0].message if resp.choices else None
            raw = {}
            if msg is not None:
                details = getattr(msg, "reasoning_details", None)
                if isinstance(details, list) and details:
                    raw["reasoning_details"] = details
                reasoning = getattr(msg, "reasoning", None)
                if isinstance(reasoning, str) and reasoning:
                    raw["reasoning"] = reasoning
            slot = _raw_reasoning.get()
            if raw and slot is not None:
                slot.append(raw)
            if (
                msg is not None
                and not getattr(msg, "reasoning_content", None)
                and "reasoning" in raw
            ):
                msg.reasoning_content = raw["reasoning"]
            return resp

        self._client.chat.completions.create = _create

    async def generate(self, messages, tools):
        slot: list[dict] = []
        token = _raw_reasoning.set(slot)
        try:
            result = await super().generate(messages, tools)
        finally:
            _raw_reasoning.reset(token)
        if slot:
            result.metadata[_RAW_REASONING_KEY] = slot[-1]
        return result


class RuntimeSessionAgent(SessionAgent):
    """Retain accepted history when a model or summarizer hits its output limit."""

    async def run_tool(self, tool_call, run_metadata):
        if tool_call.name not in ("code_exec", "fetch_web_page"):
            return await super().run_tool(tool_call, run_metadata)
        try:
            arguments = json.loads(tool_call.arguments)
        except json.JSONDecodeError:
            arguments = tool_call.arguments
        decision = await asyncio.to_thread(
            remote_tool_decision,  # noqa: F821 - injected shared client
            self.gate_url,
            self.gate_secret,
            tool_call.name,
            arguments,
            tool_call.tool_call_id,
        )
        if decision["action"] in ("result", "deny"):
            content = decision["message"]["content"]
            return ToolMessage(
                content=content if isinstance(content, str) else json.dumps(content),
                tool_call_id=tool_call.tool_call_id,
                name=tool_call.name,
                success=decision["action"] == "result",
            )
        if decision["action"] != "allow" or tool_call.name == "code_exec":
            raise RuntimeError("Tool gate did not return a remote result for code_exec")
        return await super().run_tool(tool_call, run_metadata)

    async def step(self, messages, *args, **kwargs):
        self.accepted_history = list(messages[1:])
        result = await super().step(messages, *args, **kwargs)
        assistant, tools, _ = result
        self.accepted_history.extend([assistant, *tools])
        return result

    async def summarize_messages(self, messages, *args, **kwargs):
        # Tools may already have changed the workspace or an MCP service. Save
        # their results before the summarizer makes another fallible model call.
        self.accepted_history = list(messages[1:])
        removed, active = await super().summarize_messages(messages, *args, **kwargs)
        self.accepted_history = list(active[1:])
        return removed, active


class Session:
    """One worker owns the tool context for its entire lifetime.

    MCP uses task-scoped context managers. Entering in session/new and exiting in
    session/close's separate RPC task would violate their lifetime rules.
    """

    def __init__(self, args, cwd, servers, system_prompt=None):
        self.args = args
        self.cwd = cwd
        self.servers = servers
        self.system_prompt = system_prompt
        self.queue = asyncio.Queue()
        self.ready = asyncio.get_running_loop().create_future()
        self.worker = asyncio.create_task(self.run())

    async def run(self):
        current = None
        client = None
        try:
            args = self.args
            client = _ReasoningChatClient(
                model=args.model,
                base_url=args.base_url,
                api_key=args.api_key,
                max_tokens=args.max_tokens,
                context_window_tokens=args.context_window_tokens,
                max_retries=0,  # Verifiers owns request recovery.
            )
            tools = [
                RuntimeCodeExecToolProvider(
                    self.cwd,
                    exec_url=args.execution_url,
                    exec_secret=args.api_key,
                ),
                WebToolProvider(),
            ]
            if self.servers:
                tools.append(
                    MCPToolProvider(
                        MCPConfig.model_validate(
                            {
                                "mcpServers": self.servers,
                            }
                        )
                    )
                )
            agent = Agent(
                name="stirrup",
                client=client,
                tools=tools,
                system_prompt=self.system_prompt,
                max_turns=sys.maxsize,  # Verifiers owns per-run limits.
            )
            async with agent.session(
                skills_dir=args.skills_dir if Path(args.skills_dir).is_dir() else None,
                cache_on_interrupt=False,
            ) as active_session:
                # The pinned API requires the parent and its live session state.
                session = RuntimeSessionAgent.from_agent(
                    active_session, active_session._output_state
                )
                session.gate_url = args.tool_interception_url
                session.gate_secret = args.api_key
                for name in json.loads(args.disabled_tools):
                    session.tools.pop(name, None)
                self.ready.set_result(None)
                history = []
                while item := await self.queue.get():
                    prompt, current = item
                    session.accepted_history = [*history, UserMessage(content=prompt)]
                    try:
                        finish, groups, _ = await session.run(session.accepted_history)
                    except OutputTokenLimitError as error:
                        history = session.accepted_history
                        current.set_exception(error)
                        current = None
                        continue
                    except Exception as error:  # noqa: BLE001 - preserve the original error before MCP teardown can group it
                        current.set_exception(error)
                        current = None
                        return
                    # run() prepends its system prompt each time. Retain only
                    # the active tail (including any summary), not compacted groups.
                    history = groups[-1][1:]
                    if finish is None:
                        raise RuntimeError("Stirrup ended without a finish result")
                    if not current.done():
                        current.set_result(finish.reason)
                    current = None
        except asyncio.CancelledError:
            if current is not None and not current.done():
                current.set_result(None)
        except Exception as error:  # noqa: BLE001 - propagate worker failures to RPC callers
            target = current if self.ready.done() else self.ready
            if target is not None and not target.done():
                target.set_exception(error)
        finally:
            if not self.ready.done():
                self.ready.set_exception(
                    RuntimeError("Stirrup session closed during setup")
                )
            while not self.queue.empty():
                item = self.queue.get_nowait()
                if item is not None and not item[1].done():
                    item[1].set_exception(RuntimeError("Stirrup session is closed"))
            if client is not None:
                await client._client.close()

    async def prompt(self, text):
        if self.worker.done():
            raise RuntimeError("Stirrup session is closed")
        future = asyncio.get_running_loop().create_future()
        await self.queue.put((text, future))
        return await asyncio.shield(future)

    async def close(self, *, cancel=False):
        if cancel:
            self.worker.cancel()
        else:
            await self.queue.put(None)
        await self.worker


class StirrupACPAgent:
    def __init__(self, args):
        self.args = args
        self.sessions = {}

    def on_connect(self, conn):
        self.connection = conn

    async def initialize(self, protocol_version, **kwargs):
        return InitializeResponse(
            protocol_version=PROTOCOL_VERSION,
            agent_capabilities=AgentCapabilities(
                mcp_capabilities=McpCapabilities(http=True, sse=False),
                session_capabilities=SessionCapabilities(
                    close=SessionCloseCapabilities(),
                    system_prompt=SessionSystemPromptCapabilities(),
                ),
            ),
        )

    async def new_session(self, cwd, mcp_servers=None, system_prompt=None, **kwargs):
        if not Path(cwd).is_absolute() or not Path(cwd).is_dir():
            raise RequestError.invalid_params(
                {"details": "cwd must be an existing absolute directory"}
            )
        prompt_text = None
        if system_prompt is not None:
            if system_prompt.mode != "append" or not system_prompt.content:
                raise RequestError.invalid_params(
                    {"details": "Stirrup supports non-empty append systemPrompt only"}
                )
            if any(block.type != "text" for block in system_prompt.content):
                raise RequestError.invalid_params(
                    {"details": "Stirrup accepts text systemPrompt blocks only"}
                )
            prompt_text = "\n\n".join(block.text for block in system_prompt.content)
        servers = {}
        for server in mcp_servers or []:
            if getattr(server, "type", None) != "http":
                raise RequestError.invalid_params(
                    {"details": "Stirrup accepts HTTP MCP servers only"}
                )
            servers[server.name] = {
                "url": server.url,
                "headers": {header.name: header.value for header in server.headers},
                "timeout": self.args.tool_timeout,
                "sse_read_timeout": self.args.tool_timeout,
            }
        session_id = uuid4().hex
        session = Session(self.args, cwd, servers, system_prompt=prompt_text)
        self.sessions[session_id] = session
        try:
            await session.ready
        except BaseException:
            self.sessions.pop(session_id, None)
            await session.close(cancel=True)
            raise
        return NewSessionResponse(session_id=session_id)

    def session(self, session_id):
        if session_id not in self.sessions:
            raise RequestError.resource_not_found(session_id)
        return self.sessions[session_id]

    async def prompt(self, session_id, prompt, **kwargs):
        if not prompt or any(block.type != "text" for block in prompt):
            raise RequestError.invalid_params(
                {"details": "Stirrup accepts text prompts only"}
            )
        try:
            reply = await self.session(session_id).prompt(
                "".join(block.text for block in prompt)
            )
        except OutputTokenLimitError:
            return PromptResponse(stop_reason="max_tokens")
        except APIError as error:
            raise RequestError.internal_error(
                {
                    "kind": "model_transport",
                    "details": str(error),
                }
            ) from error
        if reply is None:
            return PromptResponse(stop_reason="cancelled")
        await self.connection.session_update(
            session_id=session_id,
            update=AgentMessageChunk(content=TextContentBlock(text=reply)),
        )
        return PromptResponse(stop_reason="end_turn")

    async def cancel(self, session_id, **kwargs):
        await self.session(session_id).close(cancel=True)

    async def close_session(self, session_id, **kwargs):
        session = self.sessions.pop(session_id, None)
        if session is not None:
            await session.close()
        return CloseSessionResponse()

    async def close(self):
        for session in self.sessions.values():
            await session.close(cancel=True)
        self.sessions.clear()


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--context-window-tokens", type=int, required=True)
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--skills-dir", required=True)
    parser.add_argument("--tool-timeout", type=float, required=True)
    parser.add_argument("--disabled-tools", default="[]")
    parser.add_argument("--tool-interception-url", required=True)
    parser.add_argument("--execution-url", default="")
    args = parser.parse_args()
    agent = StirrupACPAgent(args)
    reader, writer = await stdio_streams()
    # Reserve stdout for ACP packets; Stirrup's logger prints rich console output.
    with redirect_stdout(sys.stderr):
        try:
            await run_agent(
                agent,
                input_stream=writer,
                output_stream=reader,
            )
        finally:
            await agent.close()


if __name__ == "__main__":
    asyncio.run(main())
