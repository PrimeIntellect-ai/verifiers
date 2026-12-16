"""Expose Stirrup's agent loop as a rollout-scoped ACP agent over stdio."""

import asyncio
import json
import sys
from contextlib import redirect_stdout
from contextvars import ContextVar
from copy import copy
from pathlib import Path
from typing import Annotated

from acp import (
    PROTOCOL_VERSION,
    RequestError,
    run_agent,
    stdio_streams,
)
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
from stirrup.clients.chat_completions_client import ChatCompletionsClient
from stirrup.core.agent import SessionAgent
from stirrup.core.exceptions import OutputTokenLimitError
from stirrup.core.models import ToolMessage, UserMessage
from stirrup.tools import LocalCodeExecToolProvider, WebToolProvider
from stirrup.tools.mcp import MCPConfig, MCPToolProvider

from verifiers.v1.harnesses.utils.gate_client import ToolGate, workspace_file

gate = ToolGate()


class RuntimeCodeExecutionParams(BaseModel):
    """Shell command to execute in the sandboxed runtime."""

    cmd: Annotated[
        str,
        Field(description="Shell command to execute (bash syntax)."),
    ]


class RuntimeCodeExecToolProvider(LocalCodeExecToolProvider):
    """Expose Stirrup's `code_exec` schema; execution is routed over `/tool`."""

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
        if "code_exec" in gate.config.native_tools:
            raise RuntimeError(
                "Stirrup code_exec must execute through the remote tool gate"
            )
        # Keep the provider's disposable upload directory separate: its exit
        # hook recursively deletes that directory, never the mounted cwd.
        backend = copy(self)
        backend._temp_dir = Path.cwd()
        return await LocalCodeExecToolProvider.run_command(
            backend, cmd, timeout=timeout
        )


_RAW_REASONING_KEY = "_vf_raw_reasoning"
_raw_reasoning: ContextVar[dict] = ContextVar(_RAW_REASONING_KEY)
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
            gate,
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
            tools.append(
                MCPToolProvider(MCPConfig.model_validate({"mcpServers": args.servers}))
            )
        agent = Agent(
            name="stirrup",
            client=client,
            tools=tools,
            system_prompt=args.system_prompt,
            max_turns=sys.maxsize,
        )
        async with (
            client._client,
            agent.session(
                skills_dir=args.skills_dir, cache_on_interrupt=False
            ) as active,
        ):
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
