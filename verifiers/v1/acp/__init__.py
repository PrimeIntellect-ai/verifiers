"""Public Agent Client Protocol support for harness programs."""

import asyncio
import contextlib
import json
import shlex
from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, TypeAlias, TypeVar, cast

from pydantic import BaseModel, ConfigDict, Field

from verifiers.v1.configs.harness import HarnessConfig
from verifiers.v1.errors import HarnessError, InterceptionError
from verifiers.v1.harness import ExecutionEnv, Harness, HarnessSession
from verifiers.v1.runtimes import ProgramResult
from verifiers.v1.runtimes.runtime import post_control, run_control, start_control
from verifiers.v1.semantic import (
    ACP_SEMANTIC_EDGES_METADATA_KEY,
    SemanticEdgeSet,
)
from verifiers.v1.trace import Trace
from verifiers.v1.types import Messages
from verifiers.v1.utils.aio import run_shielded

if TYPE_CHECKING:
    from verifiers.v1.mcp.auth import MCPEndpoint

ACP_SOURCE = Path(__file__).with_name("runner.py").read_bytes()
_STOP_CONDITIONS = {
    "max_tokens": "max_output_tokens",
    "max_turn_requests": "max_turns",
    "refusal": "refusal",
    "cancelled": "cancelled",
}

__all__ = ["ACPConfig", "ACPHarness", "ACPTurn"]

ConfigT = TypeVar("ConfigT", bound=HarnessConfig)
JsonValue: TypeAlias = (
    str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]
)
JsonObject: TypeAlias = dict[str, JsonValue]


class ACPTurn(BaseModel):
    """One completed ACP prompt and its extension metadata."""

    model_config = ConfigDict(extra="forbid", strict=True)

    reply: str
    stop_reason: str | None = None
    response_metadata: dict[str, Any] = Field(default_factory=dict)
    update_metadata: list[dict[str, Any]] = Field(default_factory=list)


@dataclass
class ACPConfig:
    """One harness's ACP process and initial prompt."""

    env: dict[str, str]
    command: list[str]
    prompt: str | Messages | None
    mcp: Mapping[str, "MCPEndpoint"] | None = None
    system_prompt: str | None = None
    session_meta: JsonObject | None = None
    client_capabilities: JsonObject | None = None
    required_agent_metadata: str | None = None
    ready_file: str | None = None
    """A trusted native plugin must create this file before the first prompt."""
    session_title: str | None = None


class ACPHarness(Harness[ConfigT]):
    """Harness backed by one live ACP process and native session per rollout."""

    SUPPORTS_MEMORY_RESTORE: ClassVar[bool] = True

    def acp_turn_result(self, trace: Trace, result: ACPTurn) -> None:
        """Consume the typed result of one ACP prompt."""

    def acp_close_result(self, trace: Trace, response_metadata: dict[str, Any]) -> None:
        """Consume extension metadata returned by `session/close`, when supported."""

    def _consume_protocol_metadata(
        self, trace: Trace, response_metadata: dict[str, Any]
    ) -> None:
        """Attach optional protocol extensions understood by every ACP harness."""
        if ACP_SEMANTIC_EDGES_METADATA_KEY in response_metadata:
            edge_set = SemanticEdgeSet.model_validate(
                response_metadata[ACP_SEMANTIC_EDGES_METADATA_KEY]
            )
            trace.add_semantic_edges(edge_set)

    @abstractmethod
    async def prepare_acp(self, env: ExecutionEnv) -> ACPConfig:
        """Prepare the ACP client in the harness sandbox."""

    async def session(self, env: ExecutionEnv) -> HarnessSession:
        # Prepare private state before the client writes any config or credentials.
        paths = [env.agent_dir, f"{env.agent_dir}/.acp"]
        if not self.needs_workspace_fs and env.workspace.info.workdir:
            paths.append(env.workspace.info.workdir)
        created = await run_control(
            env.harness, ["mkdir", "-p", "-m", "700", "--", *paths]
        )
        if created.exit_code:
            raise HarnessError(f"cannot create private ACP directory: {created.stderr}")
        return ACPHarnessSession(self, env, await self.prepare_acp(env))

    async def restore_session(self, env: ExecutionEnv) -> HarnessSession:
        """Reattach to the detached ACP runner without starting a new client."""
        return ACPHarnessSession(self, env, config=None)

    async def launch(self, env: ExecutionEnv) -> ProgramResult:
        raise HarnessError(
            f"harness {self.config.id!r} requires a rollout-scoped session"
        )


def _require_model_turn(trace: Trace, calls_before: int, result: ProgramResult) -> None:
    if (
        result.exit_code
        or trace.stop_condition is not None
        or any(call.node is not None for call in trace.calls[calls_before:])
    ):
        return
    detail = (result.stderr or result.stdout).strip()[-500:] or "<no output>"
    raise RuntimeError("ACP agent completed without committing a model turn: " + detail)


class ACPHarnessSession(HarnessSession):
    """A live ACP process, connection, and native session for one rollout."""

    def __init__(
        self, harness: ACPHarness, env: ExecutionEnv, config: ACPConfig | None
    ) -> None:
        super().__init__(harness, env)
        self.config = config
        self._lock = asyncio.Lock()
        self._dir = f"{env.agent_dir}/.acp"
        self._socket = f"{self._dir}/socket"
        self._running = False
        self._prompt: dict[str, Any] | None = None

    async def _start(self) -> None:
        assert self.config is not None
        runner = f"{self._dir}/runner.py"
        await self.env.harness.write(runner, ACP_SOURCE)
        await start_control(
            self.env.harness,
            ["python3", "-I", runner, self._socket],
            self.config.env,
            log=f"{self._dir}/runner.log",
            ready=self._socket,
        )
        self._running = True

    async def _runner_log(self) -> str:
        with contextlib.suppress(Exception):
            log = await run_control(
                self.env.harness, ["tail", "-c", "4000", f"{self._dir}/runner.log"]
            )
            return log.stdout.strip()
        return ""

    async def _request(self, operation: str, **payload: Any) -> JsonObject:
        # A prompt is a job in the harness VM. Its socket connection and reply
        # file survive a snapshot, so only the host's wait needs to reattach.
        prompt = operation == "prompt"
        reply = f"{self._dir}/prompt.reply" if prompt else None
        if prompt:
            self._prompt = {"reply": reply, "calls_before": len(self.env.trace.calls)}
        try:
            result = await post_control(
                self.env.harness,
                self._socket,
                f"/{operation}",
                payload,
                program=self.program if prompt else None,
                reply=reply,
            )
            return await self._reply(result, reply)
        finally:
            if prompt:
                self._prompt = None

    async def _reply(self, result: ProgramResult, reply: str | None) -> JsonObject:
        if result.exit_code:
            detail = (result.stderr or result.stdout).strip()[-1000:]
            raise RuntimeError(
                f"ACP runner request failed (exit {result.exit_code}): {detail}"
            )
        response = json.loads(
            await self.env.harness.read(reply) if reply else result.stdout
        )
        if not response.get("ok"):
            response["stderr"] = await self._runner_log()
        return response

    def memory_state(self) -> dict[str, Any] | None:
        state = super().memory_state()
        return {**state, **self._prompt} if state and self._prompt else None

    async def _continue(self, state: dict[str, Any]) -> ProgramResult:
        # The restored box runs the runner and the request's job; only their result
        # is still to collect.
        self._running = True
        async with self._lock:
            self._prompt = {
                "reply": state["reply"],
                "calls_before": state["calls_before"],
            }
            try:
                result = await self.env.harness.attach(
                    state["job"], program=self.program
                )
                response = await self._reply(result, state["reply"])
            except BaseException:
                await run_shielded(self._stop(graceful=False))
                raise
            finally:
                self._prompt = None
        return self._finish(response, state["calls_before"])

    async def check_volume_paths(self, paths: list[str]) -> bool:
        """Check Docker's shared files in the running harness."""
        async with asyncio.timeout(5):
            reply = await self._request("check_paths", paths=paths)
        return reply.get("ok") is True and reply.get("result") is True

    async def steer(self, message: str, *, message_id: str | None = None) -> dict:
        if self._closed:
            raise RuntimeError("ACP session is closed")
        if not isinstance(message, str) or not message.strip():
            raise ValueError("steering requires a nonempty user message")
        if not self._running:
            return {"outcome": "promptRequired", "reason": "noRunningTurn"}
        response = await self._request("steer", message=message, message_id=message_id)
        if not response.get("ok"):
            if response.get("error_type") == "NotImplementedError":
                error = str(response.get("error"))
                raise NotImplementedError(error.removeprefix("NotImplementedError: "))
            raise RuntimeError(response.get("error") or "ACP steering failed")
        result = response.get("result")
        if not isinstance(result, dict):
            raise TypeError("invalid ACP steering receipt")
        return result

    async def _run(self, messages: Messages | None) -> ProgramResult:
        if self.config is None:
            raise HarnessError("restored ACP session cannot start a fresh turn")
        prompt = self.config.prompt if messages is None else messages
        if prompt is None:
            raise ValueError("ACP requires a prompt")
        if not isinstance(prompt, str) and (
            not prompt or any(message.role != "user" for message in prompt)
        ):
            raise ValueError("an ACP turn must contain user messages only")
        user_contents = (
            [prompt]
            if isinstance(prompt, str)
            else [
                message.model_dump(mode="json", include={"content"})["content"]
                for message in prompt
            ]
        )
        mcp = self.env.mcp if self.config.mcp is None else self.config.mcp
        config = {
            "command": self.config.command,
            "cwd": self.env.workspace.info.workdir,
            "ready_file": self.config.ready_file,
            "user_contents": user_contents,
            "mcp_urls": {name: ep.url for name, ep in mcp.items()},
            "mcp_headers": self.harness.config.resolve_mcp_headers(mcp),
            "system_prompt": self.config.system_prompt or "",
            "session_meta": self.config.session_meta or {},
            "client_capabilities": self.config.client_capabilities or {},
            "required_agent_metadata": self.config.required_agent_metadata,
            "session_title": self.config.session_title,
            "tool_interception": {
                "url": self.env.gate_url,
                "secret": self.env.secret,
            }
            if self.harness.SUPPORTS_TOOL_INTERCEPTION
            else None,
        }
        async with self._lock:
            if self._closed:
                raise HarnessError(
                    f"harness {self.harness.config.id!r} session is already closed"
                )
            if not self._running:
                await self._start()
            calls_before = len(self.env.trace.calls)
            try:
                response = await self._request("prompt", config=config)
            except BaseException:
                await run_shielded(self._stop(graceful=False))
                raise
        return self._finish(response, calls_before)

    def _finish(self, response: JsonObject, calls_before: int) -> ProgramResult:
        """Consume a prompt request's response as the segment's result."""
        turn = ACPTurn.model_validate(response.get("result"))
        self.env.trace.root_reply = turn.reply.strip()
        self.env.trace.info["acp_stop_reason"] = turn.stop_reason
        if not response.get("ok"):
            detail = response.get("error") or "ACP session request failed"
            if stderr := response.get("stderr"):
                detail = f"{detail}\n\nACP process stderr:\n{stderr}"
            error_data = response.get("error_data")
            if (
                isinstance(error_data, dict)
                and error_data.get("kind") == "model_transport"
            ):
                raise InterceptionError(detail)
            raise RuntimeError(detail)
        harness = cast(ACPHarness, self.harness)
        harness._consume_protocol_metadata(self.env.trace, turn.response_metadata)
        harness.acp_turn_result(self.env.trace, turn)
        if condition := _STOP_CONDITIONS.get(turn.stop_reason or ""):
            self.env.trace.stop(condition)
        result = ProgramResult(exit_code=0, stdout=turn.reply, stderr="")
        _require_model_turn(self.env.trace, calls_before, result)
        return result

    async def _stop(self, *, graceful: bool) -> dict[str, Any]:
        if not self._running:
            return {}
        self._running = False
        try:
            if graceful:
                with contextlib.suppress(Exception):
                    async with asyncio.timeout(30):
                        response = await self._request("shutdown")
                        if response.get("ok"):
                            return response["result"]["response_metadata"]
        finally:
            # Best effort on cancellation or if the harness VM is already gone.
            pid = shlex.quote(f"{self._socket}.pid")
            with contextlib.suppress(Exception):
                async with asyncio.timeout(30):
                    await run_control(
                        self.env.harness, ["sh", "-c", f'kill "$(cat {pid})"']
                    )
        return {}

    async def close(self) -> None:
        if self._closed:
            return
        # Publish closure before waiting for the process lock. A turn that
        # already passed HarnessSession.turn()'s fast check rechecks under the
        # same lock in _run(), so it cannot restart after teardown.
        await super().close()

        async def close_process() -> None:
            async with self._lock:
                response_metadata = await self._stop(graceful=True)
                if response_metadata:
                    harness = cast(ACPHarness, self.harness)
                    harness._consume_protocol_metadata(
                        self.env.trace, response_metadata
                    )
                    harness.acp_close_result(self.env.trace, response_metadata)

        await run_shielded(close_process())
