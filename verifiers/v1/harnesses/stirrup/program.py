"""Expose Stirrup's agent loop as a rollout-scoped ACP agent over stdio."""

import asyncio
import json
import os
import signal
import sys
from contextlib import redirect_stdout, suppress
from contextvars import ContextVar
from importlib import import_module

from acp import PROTOCOL_VERSION, RequestError, run_agent, stdio_streams
from acp.schema import (
    AgentMessageChunk,
    InitializeResponse,
    NewSessionResponse,
    PromptResponse,
    TextContentBlock,
)
from openai import APIError
from pydantic import BaseModel, Field
from stirrup import Agent
from stirrup.clients import chat_completions_client as _stirrup_cc
from stirrup.core.agent import SessionAgent
from stirrup.core.exceptions import OutputTokenLimitError
from stirrup.core.models import ToolMessage, UserMessage, tool_call_blocks
from stirrup.tools import LocalCodeExecToolProvider, WebToolProvider
from stirrup.tools.mcp import MCPConfig, MCPToolProvider

from verifiers.v1.harnesses.utils.gate_client import ToolGate, workspace_file

CommandResult = import_module("stirrup.tools.code_backends").CommandResult
gate = ToolGate()


class RuntimeCodeExecutionParams(BaseModel):
    """Shell command to execute in the sandboxed runtime."""

    cmd: str = Field(description="Shell command to execute (bash syntax).")


async def _stop_command(launch):
    try:
        process = await launch
    except (OSError, ValueError):
        return  # Startup failed concurrently; preserve the cancellation.
    # TERM lets the syscall relay release its workspace worker before ACP
    # acknowledges cancellation. Also kill any remaining group members.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        with suppress(ProcessLookupError):
            os.killpg(process.pid, sig)
        if process.returncode is None:
            with suppress(TimeoutError):
                await asyncio.wait_for(process.communicate(), 5)


class RuntimeCodeExecToolProvider(LocalCodeExecToolProvider):
    """Run approved commands from the mounted cwd. The supervisor moves them."""

    async def __aenter__(self):
        # Stirrup uploads skills to the provider on entry. Keep that copy in
        # its own scratch directory, separate from the discovery source.
        await super().__aenter__()
        # Don't advertise the local backend's uv instructions or path limits
        # for commands that actually run in the task's workspace.
        tool = self.get_code_exec_tool()
        return tool.model_copy(update={"parameters": RuntimeCodeExecutionParams})

    async def file_exists(self, path: str) -> bool:
        return await asyncio.to_thread(workspace_file, path)

    async def run_command(self, cmd, *, timeout=None):
        # Stirrup's local-only path checks and upload directory don't apply.
        argv, rejection = self._prepare_command(cmd)
        if rejection is not None:
            return rejection
        if timeout is None:
            timeout = self._shell_timeout
        launch = asyncio.create_task(
            asyncio.create_subprocess_exec(
                *(argv or ["bash", "-c", cmd]),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
        )
        try:
            async with asyncio.timeout(timeout):
                try:
                    process = await asyncio.shield(launch)
                    stdout, stderr = await process.communicate()
                except asyncio.CancelledError:
                    # Cancellation can race startup or repeat during cleanup.
                    cleanup = asyncio.create_task(_stop_command(launch))
                    while not cleanup.done():
                        with suppress(asyncio.CancelledError):
                            await asyncio.shield(cleanup)
                    cleanup.result()
                    raise
        except TimeoutError:
            return CommandResult(
                exit_code=1,
                stdout="",
                stderr=f"Command timed out after {timeout} seconds",
                error_kind="timeout",
            )
        except (OSError, ValueError) as error:
            return CommandResult(1, "", str(error), error_kind="execution_error")
        return CommandResult(
            exit_code=process.returncode,
            stdout=stdout.decode(errors="replace"),
            stderr=stderr.decode(errors="replace"),
        )


_RAW_REASONING_KEY = "_vf_raw_reasoning"
_raw_reasoning: ContextVar[dict] = ContextVar(_RAW_REASONING_KEY)
_step_assistant: ContextVar = ContextVar("_vf_step_assistant", default=None)
_step_tools: ContextVar = ContextVar("_vf_step_tools", default=None)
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


class _ReasoningChatClient(_stirrup_cc.ChatCompletionsClient):
    """Replay the provider's `reasoning` and `reasoning_details` fields verbatim."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        orig_create = self._client.chat.completions.create

        async def _create(**req_kwargs):
            resp = await orig_create(**req_kwargs)
            msg = resp.choices[0].message
            raw = msg.model_dump(
                include={"reasoning", "reasoning_details"}, exclude_none=True
            )
            _raw_reasoning.set(raw)
            if raw.get("reasoning") and not getattr(msg, "reasoning_content", None):
                msg.reasoning_content = raw["reasoning"]
            return resp

        self._client.chat.completions.create = _create

    async def generate(self, messages, tools):
        result = await super().generate(messages, tools)
        if raw := _raw_reasoning.get():
            result.metadata[_RAW_REASONING_KEY] = raw
        _step_assistant.set(result)
        return result


class RuntimeSessionAgent(SessionAgent):
    """Retain accepted history when a model or summarizer hits its output limit."""

    async def run_tool(self, tool_call, run_metadata):
        name = tool_call.name
        if name in ("code_exec", "fetch_web_page", "finish"):
            args, call_id = tool_call.arguments, tool_call.tool_call_id
            with suppress(json.JSONDecodeError):
                args = json.loads(args)
            decision = await asyncio.to_thread(gate, name, args, call_id)
            if decision["action"] != "allow":
                content = decision["message"]["content"]
                msg = ToolMessage(
                    content=content
                    if isinstance(content, str)
                    else json.dumps(content),
                    tool_call_id=call_id,
                    name=name,
                    success=False,
                )
                if (completed := _step_tools.get()) is not None:
                    completed[call_id] = msg
                return msg
        msg = await super().run_tool(tool_call, run_metadata)
        if (completed := _step_tools.get()) is not None:
            completed[tool_call.tool_call_id] = msg
        return msg

    async def step(self, messages, *args, **kwargs):
        base = list(messages[1:])
        self.accepted_history = base
        completed: dict[str, ToolMessage] = {}
        tok_a = _step_assistant.set(None)
        tok_t = _step_tools.set(completed)
        try:
            result = await super().step(messages, *args, **kwargs)
        except asyncio.CancelledError:
            if (assistant := _step_assistant.get()) is not None:
                calls = sorted(
                    tool_call_blocks(assistant.blocks),
                    key=lambda tc: tc.name in self._finish_tools,
                )
                partial = [
                    completed.get(tc.tool_call_id)
                    or ToolMessage(
                        content="Tool execution cancelled.",
                        tool_call_id=tc.tool_call_id,
                        name=tc.name,
                        success=False,
                    )
                    for tc in calls
                ]
                self.accepted_history = [*base, assistant, *partial]
            raise
        finally:
            _step_assistant.reset(tok_a)
            _step_tools.reset(tok_t)
        assistant, tools, _ = result
        self.accepted_history = [*base, assistant, *tools]
        return result

    async def summarize_messages(self, messages, *args, **kwargs):
        # Tools may already have changed the workspace or an MCP service. Save
        # their results before the summarizer makes another fallible model call.
        self.accepted_history = list(messages[1:])
        removed, active = await super().summarize_messages(messages, *args, **kwargs)
        self.accepted_history = list(active[1:])
        return removed, active


class StirrupACPAgent:
    """One ACP peer, one native session for the lifetime of the harness process."""

    def __init__(self, session):
        self.session = session
        self.history = []
        self.current = None

    def on_connect(self, conn):
        self.connection = conn

    async def initialize(self, protocol_version, **kwargs):
        return InitializeResponse(protocol_version=PROTOCOL_VERSION)

    async def new_session(self, cwd, **kwargs):
        return NewSessionResponse(session_id="stirrup")

    async def prompt(self, session_id, prompt, **kwargs):
        if not prompt or any(block.type != "text" for block in prompt):
            raise RequestError.invalid_params(
                {"details": "Stirrup accepts text prompts only"}
            )
        text = "".join(block.text for block in prompt)
        self.session.accepted_history = [*self.history, UserMessage(content=text)]
        self.current = asyncio.current_task()
        try:
            finish, groups, _ = await self.session.run(self.session.accepted_history)
        except OutputTokenLimitError:
            self.history = self.session.accepted_history
            return PromptResponse(stop_reason="max_tokens")
        except APIError as error:
            raise RequestError.internal_error(
                {"kind": "model_transport", "details": str(error)}
            ) from error
        except asyncio.CancelledError:
            self.history = self.session.accepted_history
            return PromptResponse(stop_reason="cancelled")
        finally:
            self.current = None

        # run() prepends the system prompt each time. Keep the active tail,
        # including any summary, without the earlier compacted groups.
        self.history = groups[-1][1:]
        if finish is None:
            raise RuntimeError("Stirrup ended without a finish result")
        await self.connection.session_update(
            session_id=session_id,
            update=AgentMessageChunk(content=TextContentBlock(text=finish.reason)),
        )
        return PromptResponse(stop_reason="end_turn")

    async def cancel(self, session_id, **kwargs):
        if self.current:
            self.current.cancel()


async def main() -> None:
    args = gate.config
    output_stream, input_stream = await stdio_streams()
    # Reserve stdout for ACP packets. The same task opens and closes Stirrup
    # and MCP, with the runner's stdin providing the session lifetime.
    with redirect_stdout(sys.stderr):
        client = _ReasoningChatClient(
            model=args.model,
            base_url=args.base_url,
            api_key=args.api_key,
            max_tokens=args.max_tokens,
            context_window_tokens=args.context_window_tokens,
            max_retries=0,  # Verifiers owns request recovery.
        )
        tools = [RuntimeCodeExecToolProvider(), WebToolProvider()]
        if args.servers:
            mcp = MCPConfig.model_validate({"mcpServers": args.servers})
            tools.append(MCPToolProvider(mcp))
        agent = Agent(
            name="stirrup",
            client=client,
            tools=tools,
            system_prompt=args.system_prompt,
            max_turns=sys.maxsize,
        )
        options = {"skills_dir": args.skills_dir, "cache_on_interrupt": False}
        async with client._client, agent.session(**options) as active:
            session = RuntimeSessionAgent.from_agent(active, active._output_state)
            for name in args.disabled_tools:
                session.tools.pop(name, None)
            await run_agent(
                StirrupACPAgent(session),
                input_stream=input_stream,
                output_stream=output_stream,
            )


if __name__ == "__main__":
    asyncio.run(main())
