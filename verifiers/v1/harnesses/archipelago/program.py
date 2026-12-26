"""Expose Mercor's Archipelago ReAct Toolbelt agent loop as a rollout-scoped ACP agent over stdio.

Runs inside Archipelago's isolated `.venv` provisioned by `ArchipelagoHarness.setup`,
preserving MCP tool registration, model stream failure handling, and ATIF-v1.7
trajectory export.
"""

import argparse
import asyncio
import contextlib
import json
import sys
import time
import traceback
from contextlib import redirect_stdout
from pathlib import Path
from types import TracebackType
from typing import Any, Self
from uuid import uuid4

import litellm  # ty: ignore[unresolved-import]
from acp import (  # ty: ignore[unresolved-import]
    PROTOCOL_VERSION,
    RequestError,
    run_agent,
    stdio_streams,
)
from acp.schema import (  # ty: ignore[unresolved-import]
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
from fastmcp import Client as FastMCPClient  # ty: ignore[unresolved-import]
from litellm.completion_extras.litellm_responses_transformation.transformation import (  # ty: ignore[unresolved-import]
    OpenAiResponsesToChatCompletionStreamIterator as ResponsesStream,
)
from litellm.types.utils import (  # ty: ignore[unresolved-import]
    Delta,
    ModelResponseStream,
    StreamingChoices,
)
from loguru import logger as loguru_logger  # ty: ignore[unresolved-import]
from openai import APIError as OpenAIAPIError
from runner.agents.models import (  # ty: ignore[unresolved-import]
    AgentRunInput,
    AgentStatus,
)
from runner.agents.react_toolbelt_agent.main import (  # ty: ignore[unresolved-import]
    ReActAgent,
)
from runner.agents.react_toolbelt_agent.tools import (  # ty: ignore[unresolved-import]
    MetaToolHandler,
)
from runner.utils import llm as runner_llm  # ty: ignore[unresolved-import]
from runner.utils.decorators import (  # ty: ignore[unresolved-import]
    llm_terminal_exceptions_ctx,
    mcp_servers_ctx,
)
from runner.utils.error import (  # ty: ignore[unresolved-import]
    is_gateway_connection_error,
    is_system_error,
)
from runner.utils.file_staging import (  # ty: ignore[unresolved-import]
    TurnFileStagingError,
    stage_message_files,
)
from runner.utils.logging.terminal_error import (  # ty: ignore[unresolved-import]
    Budget,
    budget_exhausted,
)
from runner.utils.mcp import probe_gateway_health  # ty: ignore[unresolved-import]
from runner.utils.sandbox_files import (  # ty: ignore[unresolved-import]
    SandboxUploadError,
)

TURN_METADATA_KEY = "ai.mercor.archipelago/turn-v1"
_MODEL_TRANSPORT_ERRORS = (
    OpenAIAPIError,
    litellm.APIError,
    litellm.APIConnectionError,
    litellm.BadGatewayError,
    litellm.BadRequestError,
    litellm.InternalServerError,
    litellm.RateLimitError,
    litellm.ServiceUnavailableError,
    litellm.Timeout,
    litellm.AuthenticationError,
    litellm.NotFoundError,
)


def _get(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def _surface_stream_failures() -> None:
    """Stop a failed model stream from reaching the agent as an empty reply."""
    translate = ResponsesStream.translate_responses_chunk_to_openai_stream

    def checked(chunk: Any) -> ModelResponseStream:
        kind = _get(chunk, "type")
        if kind in ("error", "response.failed"):
            error = (
                _get(chunk, "error")
                or _get(_get(chunk, "response") or {}, "error")
                or chunk
            )
            raise litellm.APIConnectionError(
                f"model stream {kind}: {_get(error, 'code')}: {_get(error, 'message')}",
                llm_provider="openai",
                model="",
            )
        if kind == "response.incomplete":
            reason = _get(
                _get(_get(chunk, "response") or {}, "incomplete_details") or {},
                "reason",
            )
            return ModelResponseStream(
                choices=[
                    StreamingChoices(
                        index=0,
                        delta=Delta(content=""),
                        finish_reason=(
                            "length"
                            if reason == "max_output_tokens"
                            else "content_filter"
                        ),
                    )
                ]
            )
        return translate(chunk)

    ResponsesStream.translate_responses_chunk_to_openai_stream = staticmethod(checked)
    build = litellm.stream_chunk_builder

    def built(chunks: list[Any], *args: Any, **kwargs: Any) -> Any:
        choices = [c for chunk in chunks for c in (_get(chunk, "choices") or [])]
        deltas = [_get(c, "delta") for c in choices]
        if (
            chunks
            and not any(_get(c, "finish_reason") for c in choices)
            and not any(
                d is not None and (_get(d, "content") or _get(d, "tool_calls"))
                for d in deltas
            )
        ):
            raise litellm.APIConnectionError(
                "model stream ended with no finish reason and no output",
                llm_provider="",
                model="",
            )
        return build(chunks, *args, **kwargs)

    litellm.stream_chunk_builder = built


def _patch_llm_runtime() -> None:
    """Keep Verifiers 4xx stops immediate and replay provider reasoning fields verbatim."""
    # Verifiers' interception server uses HTTP 400 for rollout stops (e.g. max_turns)
    # and non-retriable faults; stop retrying BadRequestError while keeping transient
    # stream/5xx retries intact.
    llm_terminal_exceptions_ctx.set((litellm.BadRequestError,))

    # LiteLLM nests OpenRouter/Prime `reasoning` and `reasoning_details` under
    # `provider_specific_fields`; promote them back to top-level wire keys on replay
    # so Verifiers' trace graph stays on one branch.
    orig_acompletion = runner_llm.acompletion

    async def _acompletion_with_reasoning(*args: Any, **kwargs: Any) -> Any:
        messages = kwargs.get("messages")
        if isinstance(messages, list):
            promoted = []
            for msg in messages:
                raw = (
                    msg.model_dump(exclude_none=True)
                    if hasattr(msg, "model_dump")
                    else dict(msg)
                )
                psf = raw.get("provider_specific_fields")
                if raw.get("role") == "assistant" and isinstance(psf, dict):
                    details = psf.get("reasoning_details")
                    reasoning = psf.get("reasoning")
                    if details or reasoning:
                        remaining = {
                            k: v
                            for k, v in psf.items()
                            if k not in ("reasoning_details", "reasoning")
                        }
                        if remaining:
                            raw["provider_specific_fields"] = remaining
                        else:
                            raw.pop("provider_specific_fields", None)
                        if isinstance(details, list) and details:
                            raw["reasoning_details"] = details
                        if isinstance(reasoning, str) and reasoning:
                            raw["reasoning"] = reasoning
                            raw.pop("reasoning_content", None)
                promoted.append(raw)
            kwargs = {**kwargs, "messages": promoted}
        return await orig_acompletion(*args, **kwargs)

    runner_llm.acompletion = _acompletion_with_reasoning


def _as_dict(message: Any) -> dict[str, Any]:
    if isinstance(message, dict):
        return message
    if hasattr(message, "model_dump"):
        return message.model_dump()
    return dict(message)


def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            part = _as_dict(part) if not isinstance(part, str) else {"text": part}
            if part.get("type") in (None, "text") and "text" in part:
                parts.append(str(part["text"]))
            else:
                parts.append(f"[{part.get('type', 'content')}]")
        return "\n".join(parts)
    return str(content)


def _arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        loaded = json.loads(raw or "{}")
        return loaded if isinstance(loaded, dict) else {"value": loaded}
    except (TypeError, ValueError):
        return {"raw": str(raw)}


def to_atif(
    messages: list[Any],
    model: str,
    final_answer: str | None,
    extra: dict[str, Any],
) -> dict[str, Any]:
    steps: list[dict[str, Any]] = []
    for message in messages:
        m = _as_dict(message)
        role = m.get("role")
        if role == "tool":
            result = {
                "source_call_id": m.get("tool_call_id"),
                "content": _text(m.get("content")),
            }
            for step in reversed(steps):
                if step["source"] == "agent" and step.get("tool_calls"):
                    step.setdefault("observation", {"results": []})["results"].append(
                        result
                    )
                    break
            continue
        step: dict[str, Any] = {
            "step_id": len(steps) + 1,
            "source": {"system": "system", "user": "user"}.get(str(role), "agent"),
            "message": _text(m.get("content")),
        }
        if step["source"] == "agent":
            step["model_name"] = model
            if m.get("reasoning_content"):
                step["reasoning_content"] = str(m["reasoning_content"])
            calls = []
            for call in m.get("tool_calls") or []:
                call = _as_dict(call)
                function = _as_dict(call.get("function") or {})
                calls.append(
                    {
                        "tool_call_id": str(call.get("id") or ""),
                        "function_name": str(function.get("name") or ""),
                        "arguments": _arguments(function.get("arguments")),
                    }
                )
            if calls:
                step["tool_calls"] = calls
        steps.append(step)
    if final_answer:
        steps.append(
            {
                "step_id": len(steps) + 1,
                "source": "agent",
                "model_name": model,
                "message": final_answer,
            }
        )
    return {
        "schema_version": "ATIF-v1.7",
        "session_id": extra.get("trajectory_id"),
        "agent": {
            "name": "react-toolbelt",
            "version": extra.get("archipelago_commit", ""),
            "model_name": model,
        },
        "steps": steps,
        "extra": extra,
    }


def _resolve_trajectory_dir(configured: str | None, *, optional: bool) -> Path | None:
    if configured is None:
        return None
    path = Path(configured)
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError:
        if optional:
            return None
        raise
    return path


def _write_trajectory(
    trajectory_dir: Path | None,
    messages: list[Any],
    model: str,
    final_answer: str | None,
    extra: dict[str, Any],
    *,
    write_answer: bool,
    optional: bool,
) -> None:
    if trajectory_dir is None:
        return
    trajectory = to_atif(messages, model, final_answer, extra)
    try:
        (trajectory_dir / "trajectory.json").write_text(
            json.dumps(trajectory, indent=2, default=str)
        )
        if write_answer:
            (trajectory_dir / "final_answer.md").write_text(final_answer or "")
        else:
            (trajectory_dir / "final_answer.md").unlink(missing_ok=True)
    except OSError as exc:
        if not optional:
            raise
        print(
            f"Skipping optional trajectory export to {trajectory_dir}: {exc}",
            file=sys.stderr,
        )


class _EmptyMCPClient:
    """No-op MCP client context manager for tasks with no MCP servers."""

    session = None

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        return None


class Session:
    """One worker owns the FastMCP client context for its entire lifetime.

    MCP uses task-scoped context managers. Entering in session/new and exiting in
    session/close's separate RPC task would violate their lifetime rules.
    """

    def __init__(
        self,
        args: argparse.Namespace,
        servers: dict[str, str],
        server_headers: dict[str, dict[str, str]],
        system_prompt: str | None = None,
    ) -> None:
        self.args = args
        self.servers = servers
        self.server_headers = server_headers
        self.system_prompt = system_prompt
        self.queue: asyncio.Queue[tuple[str, asyncio.Future[dict[str, Any]]] | None] = (
            asyncio.Queue()
        )
        self.ready: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._active_future: asyncio.Future[dict[str, Any]] | None = None
        self._active_turn: asyncio.Task[dict[str, Any]] | None = None
        self._pending_futures: list[asyncio.Future[dict[str, Any]]] = []
        self.worker = asyncio.create_task(self.run())

    def _build_agent(self) -> ReActAgent:
        args = self.args
        initial_messages: list[dict[str, Any]] = []
        if self.system_prompt:
            initial_messages.append({"role": "system", "content": self.system_prompt})

        mcp_servers_ctx.set(self.servers or None)
        gateway_url = (
            next(iter(self.servers.values()))
            if self.servers
            else "http://127.0.0.1:0/mcp"
        )
        run_input = AgentRunInput(
            trajectory_id=args.trajectory_id,
            initial_messages=initial_messages,
            mcp_gateway_url=gateway_url,
            mcp_gateway_auth_token=None,
            orchestrator_model=args.model,
            orchestrator_extra_args=json.loads(args.extra_args) or None,
            agent_config_values=json.loads(args.agent_config) or {},
        )
        agent = ReActAgent(run_input)
        if not self.servers:
            agent.mcp_client = _EmptyMCPClient()
        elif any(self.server_headers.values()):
            mcp_servers = agent._gateway_schema.get("mcpServers", {})
            for name, headers in self.server_headers.items():
                if headers and name in mcp_servers:
                    mcp_servers[name].setdefault("headers", {}).update(headers)
            agent.mcp_client = FastMCPClient(agent._gateway_schema)
        return agent

    async def _init_tools(self, agent: ReActAgent, client: Any) -> None:
        if self.servers:
            await agent._initialize_tools(client)
        else:
            agent.meta_tool_handler = MetaToolHandler(
                agent.all_tools,
                agent.toolbelt,
                agent.max_toolbelt_size,
                served_builtins=agent._served_builtins,
            )
        for name in json.loads(self.args.disabled_tools):
            agent.all_tools.pop(name, None)
            agent.toolbelt.discard(name)

    async def _run_turn(
        self, agent: ReActAgent, client: Any, prompt: str
    ) -> dict[str, Any]:
        args = self.args
        agent_config = json.loads(args.agent_config) or {}
        trajectory_optional = bool(args.trajectory_dir_optional)
        trajectory_dir = _resolve_trajectory_dir(
            args.trajectory_dir, optional=trajectory_optional
        )
        agent.messages.append({"role": "user", "content": prompt})
        agent._finalized = False
        agent._final_answer = None
        agent._final_status = "completed"
        agent._consecutive_truncations = 0
        agent.status = AgentStatus.RUNNING
        agent.start_time = time.time()
        started = agent.start_time
        extra: dict[str, Any] = {
            "trajectory_id": args.trajectory_id,
            "archipelago_commit": args.archipelago_version,
            "agent_config": agent_config,
        }
        steps_taken = 0
        backstop: asyncio.Timeout | None = None
        try:
            if agent._progress_config_error is not None:
                output = agent._progress_config_failure(agent._progress_config_error)
            else:
                backstop = asyncio.timeout(
                    agent.policy.backstop_s if agent.policy else agent.timeout
                )
                async with backstop:
                    if agent.stage_files_to_env:
                        try:
                            agent.messages = await stage_message_files(
                                agent.messages,
                                mcp_gateway_url=agent._mcp_gateway_url,
                                auth_token=agent._mcp_gateway_auth_token,
                            )
                        except TurnFileStagingError as exc:
                            agent.status = (
                                AgentStatus.ERROR
                                if isinstance(exc.__cause__, SandboxUploadError)
                                else AgentStatus.FAILED
                            )
                            output = agent._build_output()
                        else:
                            output = None
                    else:
                        output = None

                    if output is None:
                        if agent.monitor is not None:
                            output = await agent._run_with_progress(client)
                            steps_taken = agent._progress_step
                        else:
                            for step in range(agent.max_steps):
                                if agent._finalized:
                                    break
                                if agent._truncation_limit_reached():
                                    break
                                loguru_logger.bind(message_type="step").info(
                                    f"Starting step {step + 1}"
                                )
                                await agent.step(client)
                                steps_taken = step + 1

                            if (
                                not agent._finalized
                                and agent._truncation_limit_reached()
                            ):
                                agent._fail_truncated()
                            elif not agent._finalized:
                                loguru_logger.bind(
                                    fault=budget_exhausted(
                                        Budget.STEPS, agent.max_steps
                                    )
                                ).error(f"Not finalized after {agent.max_steps} steps")
                                agent.status = AgentStatus.FAILED
                            else:
                                agent.status = AgentStatus.COMPLETED
                            output = agent._build_output()
        except TimeoutError:
            if agent.monitor is not None and agent._progress_ended:
                output = agent._build_output()
            elif (
                agent.monitor is not None
                and agent.status == AgentStatus.RUNNING
                and backstop is not None
                and backstop.expired()
            ):
                output = agent._end_progress("wall_clock_hard")
            else:
                agent.status = AgentStatus.ERROR
                output = agent._build_output()
                extra.update(
                    status="error",
                    error=f"Timeout after {agent.timeout}s",
                    usage=output.usage,
                    time_elapsed=output.time_elapsed,
                )
                _write_trajectory(
                    trajectory_dir,
                    output.messages,
                    args.model,
                    agent._final_answer or output.final_answer,
                    extra,
                    write_answer=False,
                    optional=trajectory_optional,
                )
                raise
        except asyncio.CancelledError:
            agent.status = AgentStatus.CANCELLED
            output = agent._build_output()
            extra.update(
                status="cancelled",
                error=output.error,
                usage=output.usage,
                time_elapsed=output.time_elapsed,
            )
            _write_trajectory(
                trajectory_dir,
                output.messages,
                args.model,
                agent._final_answer or output.final_answer,
                extra,
                write_answer=False,
                optional=trajectory_optional,
            )
            raise
        except Exception as exc:
            error_text = traceback.format_exc()
            print(error_text, file=sys.stderr)
            if is_gateway_connection_error(exc) and self.servers:
                await probe_gateway_health(
                    agent._gateway_schema, reason=type(exc).__name__
                )
            agent.status = (
                AgentStatus.ERROR if is_system_error(exc) else AgentStatus.FAILED
            )
            extra.update(
                status="error",
                error=error_text,
                time_elapsed=time.time() - started,
            )
            _write_trajectory(
                trajectory_dir,
                agent.resum.get_full_history(agent.messages),
                args.model,
                agent._final_answer,
                extra,
                write_answer=False,
                optional=trajectory_optional,
            )
            raise

        answer = agent._final_answer or output.final_answer or ""
        status = str(getattr(output.status, "value", output.status))
        extra.update(
            status=status,
            error=output.error,
            usage=output.usage,
            time_elapsed=output.time_elapsed,
        )
        _write_trajectory(
            trajectory_dir,
            output.messages,
            args.model,
            answer or None,
            extra,
            write_answer=status not in {"error", "cancelled"},
            optional=trajectory_optional,
        )
        if status == "error":
            raise RuntimeError(
                f"Archipelago runner status error: {output.error or 'unknown error'}"
            )
        if status == "cancelled":
            return {
                "reply": answer,
                "stop_reason": "cancelled",
                "metadata": {
                    "status": status,
                    "archipelago_commit": args.archipelago_version,
                },
            }
        stop_reason = (
            "max_turn_requests"
            if not agent._finalized and steps_taken >= agent.max_steps
            else "end_turn"
        )
        return {
            "reply": answer,
            "stop_reason": stop_reason,
            "metadata": {
                "status": status,
                "archipelago_commit": args.archipelago_version,
            },
        }

    async def run(self) -> None:
        current: asyncio.Future[dict[str, Any]] | None = None
        try:
            agent = self._build_agent()
            async with agent.mcp_client as client:
                await self._init_tools(agent, client)
                self.ready.set_result(None)
                while item := await self.queue.get():
                    prompt, current = item
                    with contextlib.suppress(ValueError):
                        self._pending_futures.remove(current)
                    if current.done():
                        current = None
                        continue
                    turn_task = asyncio.create_task(
                        self._run_turn(agent, client, prompt)
                    )
                    self._active_future = current
                    self._active_turn = turn_task
                    try:
                        outcome = await turn_task
                    except asyncio.CancelledError:
                        if not turn_task.done():
                            turn_task.cancel()
                            with contextlib.suppress(BaseException):
                                await turn_task
                        worker_task = asyncio.current_task()
                        if worker_task is not None and worker_task.cancelling():
                            raise
                        if not current.done():
                            current.set_result(
                                {
                                    "reply": "",
                                    "stop_reason": "cancelled",
                                    "metadata": {"status": "cancelled"},
                                }
                            )
                        current = None
                        continue
                    except Exception as error:  # noqa: BLE001 - preserve the original error before MCP teardown can group it
                        if not current.done():
                            current.set_exception(error)
                        current = None
                        return
                    finally:
                        if self._active_turn is turn_task:
                            self._active_turn = None
                            self._active_future = None
                    if not current.done():
                        current.set_result(outcome)
                    current = None
        except asyncio.CancelledError:
            if current is not None and not current.done():
                current.set_result(
                    {
                        "reply": "",
                        "stop_reason": "cancelled",
                        "metadata": {"status": "cancelled"},
                    }
                )
        except Exception as error:  # noqa: BLE001 - propagate worker failures to RPC callers
            target = current if self.ready.done() else self.ready
            if target is not None and not target.done():
                target.set_exception(error)
        finally:
            if not self.ready.done():
                self.ready.set_exception(
                    RuntimeError("Archipelago session closed during setup")
                )
            while not self.queue.empty():
                item = self.queue.get_nowait()
                if item is not None and not item[1].done():
                    item[1].set_exception(RuntimeError("Archipelago session is closed"))

    async def prompt(self, text: str) -> dict[str, Any]:
        if self.worker.done():
            raise RuntimeError("Archipelago session is closed")
        future: asyncio.Future[dict[str, Any]] = (
            asyncio.get_running_loop().create_future()
        )
        self._pending_futures.append(future)
        await self.queue.put((text, future))
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            with contextlib.suppress(ValueError):
                self._pending_futures.remove(future)
            if not future.done():
                future.set_result(
                    {
                        "reply": "",
                        "stop_reason": "cancelled",
                        "metadata": {"status": "cancelled"},
                    }
                )
            if self._active_future is future:
                await self._cancel_active_turn()
            raise

    async def _cancel_active_turn(self) -> None:
        turn_task = self._active_turn
        if turn_task is not None and not turn_task.done():
            turn_task.cancel()
            with contextlib.suppress(BaseException):
                await turn_task

    async def cancel_turn(self) -> None:
        for future in list(self._pending_futures):
            if not future.done():
                future.set_result(
                    {
                        "reply": "",
                        "stop_reason": "cancelled",
                        "metadata": {"status": "cancelled"},
                    }
                )
        self._pending_futures.clear()
        await self._cancel_active_turn()

    async def close(self, *, cancel: bool = False) -> None:
        if cancel:
            self.worker.cancel()
        else:
            await self.queue.put(None)
        await self.worker


class ArchipelagoACPAgent:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.sessions: dict[str, Session] = {}
        self.connection: Any = None

    def on_connect(self, conn: Any) -> None:
        self.connection = conn

    async def initialize(self, protocol_version: Any, **kwargs: Any) -> Any:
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

    async def new_session(
        self,
        cwd: str,
        mcp_servers: list[Any] | None = None,
        system_prompt: Any = None,
        **kwargs: Any,
    ) -> Any:
        if not Path(cwd).is_absolute() or not Path(cwd).is_dir():
            raise RequestError.invalid_params(
                {"details": "cwd must be an existing absolute directory"}
            )
        prompt_text = None
        if system_prompt is not None:
            if system_prompt.mode != "append" or not system_prompt.content:
                raise RequestError.invalid_params(
                    {
                        "details": (
                            "Archipelago supports non-empty append systemPrompt only"
                        )
                    }
                )
            if any(block.type != "text" for block in system_prompt.content):
                raise RequestError.invalid_params(
                    {"details": "Archipelago accepts text systemPrompt blocks only"}
                )
            prompt_text = "\n\n".join(block.text for block in system_prompt.content)

        servers: dict[str, str] = {}
        server_headers: dict[str, dict[str, str]] = {}
        for server in mcp_servers or []:
            if getattr(server, "type", None) != "http":
                raise RequestError.invalid_params(
                    {"details": "Archipelago accepts HTTP MCP servers only"}
                )
            servers[server.name] = server.url
            server_headers[server.name] = {
                header.name: header.value for header in server.headers
            }

        session_id = uuid4().hex
        session = Session(self.args, servers, server_headers, system_prompt=prompt_text)
        self.sessions[session_id] = session
        try:
            await session.ready
        except BaseException:
            self.sessions.pop(session_id, None)
            await session.close(cancel=True)
            raise
        return NewSessionResponse(session_id=session_id)

    def session(self, session_id: str) -> Session:
        if session_id not in self.sessions:
            raise RequestError.resource_not_found(session_id)
        return self.sessions[session_id]

    async def prompt(self, session_id: str, prompt: list[Any], **kwargs: Any) -> Any:
        if not prompt or any(block.type != "text" for block in prompt):
            raise RequestError.invalid_params(
                {"details": "Archipelago accepts text prompts only"}
            )
        try:
            outcome = await self.session(session_id).prompt(
                "".join(block.text for block in prompt)
            )
        except _MODEL_TRANSPORT_ERRORS as error:
            raise RequestError.internal_error(
                {
                    "kind": "model_transport",
                    "details": str(error),
                }
            ) from error
        reply = outcome.get("reply") or ""
        stop_reason = outcome.get("stop_reason") or "end_turn"
        if stop_reason == "cancelled":
            return PromptResponse(stop_reason="cancelled")
        if reply:
            await self.connection.session_update(
                session_id=session_id,
                update=AgentMessageChunk(content=TextContentBlock(text=reply)),
            )
        return PromptResponse(
            stop_reason=stop_reason,
            field_meta={TURN_METADATA_KEY: outcome.get("metadata") or {}},
        )

    async def cancel(self, session_id: str, **kwargs: Any) -> None:
        await self.session(session_id).cancel_turn()

    async def close_session(self, session_id: str, **kwargs: Any) -> Any:
        session = self.sessions.pop(session_id, None)
        if session is not None:
            await session.close()
        return CloseSessionResponse()

    async def close(self) -> None:
        for session in self.sessions.values():
            await session.close(cancel=True)
        self.sessions.clear()


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--trajectory-id", required=True)
    parser.add_argument("--archipelago-version", required=True)
    parser.add_argument("--agent-config", default="{}")
    parser.add_argument("--extra-args", default="{}")
    parser.add_argument("--disabled-tools", default="[]")
    parser.add_argument("--trajectory-dir", default=None)
    parser.add_argument("--trajectory-dir-optional", action="store_true")
    args = parser.parse_args()

    # Reserve stdout for ACP JSON-RPC packets; route loguru and prints to stderr.
    loguru_logger.remove()
    loguru_logger.add(sys.stderr)
    _surface_stream_failures()
    _patch_llm_runtime()

    agent = ArchipelagoACPAgent(args)
    reader, writer = await stdio_streams()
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
