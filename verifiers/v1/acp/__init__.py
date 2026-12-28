"""Public Agent Client Protocol support for harness programs."""

import asyncio
import json
import shlex
from abc import abstractmethod
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, TypeAlias, TypeVar

from pydantic import JsonValue

from verifiers.v1.acp import protocol
from verifiers.v1.acp.protocol import ACPTurn
from verifiers.v1.configs.harness import HarnessConfig
from verifiers.v1.errors import HarnessError, InterceptionError
from verifiers.v1.harness import ExecutionEnv, Harness, HarnessSession
from verifiers.v1.runtimes import ProgramResult, oom, session_client
from verifiers.v1.runtimes.runtime import (
    post_control,
    python_program,
    run_control,
    stage_program,
    start_control,
)
from verifiers.v1.semantic import ACP_SEMANTIC_EDGES_METADATA_KEY, SemanticEdgeSet
from verifiers.v1.trace import Trace
from verifiers.v1.types import Messages
from verifiers.v1.utils.aio import run_shielded

if TYPE_CHECKING:
    from verifiers.v1.mcp.auth import MCPEndpoint

ACP_PROGRAM = python_program(
    Path(__file__).with_name("runner.py"), session_client, protocol, oom
)
_STOP_CONDITIONS = {
    "max_tokens": "max_output_tokens",
    "max_turn_requests": "max_turns",
    "refusal": "refusal",
    "cancelled": "cancelled",
}

__all__ = ["ACPConfig", "ACPHarness", "ACPTurn"]

ConfigT = TypeVar("ConfigT", bound=HarnessConfig)
JsonObject: TypeAlias = dict[str, JsonValue]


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
    gate_probe: str | None = None
    """Startup prompt on a disposable session that must hit and be denied by `/tool`."""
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
            edges = response_metadata[ACP_SEMANTIC_EDGES_METADATA_KEY]
            trace.add_semantic_edges(SemanticEdgeSet.model_validate(edges))

    @abstractmethod
    async def prepare_acp(self, env: ExecutionEnv) -> ACPConfig:
        """Prepare the ACP client in the harness sandbox."""

    async def session(self, env: ExecutionEnv) -> HarnessSession:
        if env.restored_program is not None:
            return ACPHarnessSession(self, env, config=None)
        # Prepare private state before the client writes any config or credentials.
        paths = [env.agent_dir, f"{env.agent_dir}/.acp"]
        created = await run_control(
            env.harness, ["mkdir", "-p", "-m", "700", "--", *paths]
        )
        if created.exit_code:
            raise HarnessError(f"cannot create private ACP directory: {created.stderr}")
        if not self.needs_workspace_fs and (workdir := env.workspace.info.workdir):
            owner = (
                env.harness.with_user("root")
                if getattr(env.harness.backend, "SUPPORTS_USER_SWITCHING", False)
                else env.harness
            )
            created_wd = await run_control(owner, ["mkdir", "-p", "--", workdir])
            if created_wd.exit_code:
                raise HarnessError(
                    f"cannot create ACP working directory {workdir!r}: {created_wd.stderr}"
                )
        return ACPHarnessSession(self, env, await self.prepare_acp(env))

    async def launch(self, env: ExecutionEnv) -> ProgramResult:
        raise HarnessError(
            f"harness {self.config.id!r} requires a rollout-scoped session"
        )


class ACPHarnessSession(HarnessSession):
    """A live ACP process, connection, and native session for one rollout."""

    harness: ACPHarness

    def __init__(
        self, harness: ACPHarness, env: ExecutionEnv, config: ACPConfig | None
    ) -> None:
        super().__init__(harness, env)
        self.config = config
        self._lock = asyncio.Lock()
        self._dir = f"{env.agent_dir}/.acp"
        self._socket = f"{self._dir}/socket"
        self._log = f"{self._dir}/runner.log"
        self._running = config is None
        self._calls_before = 0

    async def _start(self) -> None:
        env, config = self.env, self.config
        assert config is not None
        mcp = env.mcp if config.mcp is None else config.mcp
        gate = {"url": env.base_url, "secret": env.secret}
        settings = {
            "command": config.command,
            "cwd": env.workspace.info.workdir,
            "ready_file": config.ready_file,
            "gate_probe": config.gate_probe,
            "mcp": self.harness.config.mcp_servers(mcp),
            "system_prompt": config.system_prompt or "",
            "session_meta": config.session_meta or {},
            "client_capabilities": config.client_capabilities or {},
            "required_agent_metadata": config.required_agent_metadata,
            "session_title": config.session_title,
            "tool_interception": gate
            if self.harness.SUPPORTS_TOOL_INTERCEPTION
            else None,
        }
        runner = await stage_program(
            env.harness, ACP_PROGRAM, settings, prefix=f"{self._dir}/runner"
        )
        await start_control(
            env.harness,
            [*runner, self._socket],
            config.env,
            log=self._log,
            ready=self._socket,
        )
        self._running = True

    async def _request(
        self, operation: str, *, attached: dict | None = None, **payload: Any
    ) -> JsonObject:
        runtime = self.env.harness
        # Only the prompt job and its reply file survive a VM snapshot.
        reply = f"{self._dir}/prompt.reply" if operation == "prompt" else None
        if attached is not None:
            result = await super()._run(None, attached)
        else:
            result = await post_control(
                runtime,
                self._socket,
                f"/{operation}",
                payload,
                program=self.env.program if reply else None,
                reply=reply,
            )
        if result.exit_code:
            detail = (result.stderr or result.stdout).strip()[-1000:]
            raise RuntimeError(
                f"ACP runner request failed (exit {result.exit_code}): {detail}"
            )
        response = json.loads(await runtime.read(reply) if reply else result.stdout)
        if not isinstance(response, dict):
            raise TypeError(f"invalid ACP {operation} response")
        if reply and not response.get("ok"):
            with suppress(Exception):
                log = await run_control(runtime, ["tail", "-c", "4000", self._log])
                response["stderr"] = log.stdout.strip()
        return response

    def memory_state(self) -> dict[str, Any] | None:
        state = super().memory_state()
        return {**state, "calls_before": self._calls_before} if state else None

    async def check_volume_paths(self, paths: dict[str, str]) -> bool:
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

    def _prompt(self, messages: Messages | None) -> dict:
        prompt = messages
        if prompt is None and self.config is not None:
            prompt = self.config.prompt
        if prompt is None:
            raise ValueError("ACP requires a prompt")
        if isinstance(prompt, str):
            return {"user_contents": [prompt]}
        if not prompt or any(message.role != "user" for message in prompt):
            raise ValueError("an ACP turn must contain user messages only")
        return {"user_contents": [m.model_dump(mode="json")["content"] for m in prompt]}

    async def _run(
        self, messages: Messages | None, attached: dict[str, Any] | None
    ) -> ProgramResult:
        async with self._lock:
            self._ensure_open()
            prompt = self._prompt(messages) if attached is None else None
            try:
                if attached is not None:
                    self._calls_before = attached["calls_before"]
                    response = await self._request("prompt", attached=attached)
                else:
                    assert prompt is not None
                    if not self._running:
                        await self._start()
                    self._calls_before = len(self.env.trace.calls)
                    response = await self._request("prompt", **prompt)
            except BaseException:
                await run_shielded(self._stop(graceful=False))
                raise
        return self._finish(response)

    def _finish(self, response: JsonObject) -> ProgramResult:
        trace = self.env.trace
        turn = ACPTurn.model_validate(response.get("result"))
        trace.root_reply = turn.reply.strip()
        trace.info["acp_stop_reason"] = turn.stop_reason
        if not response.get("ok"):
            detail = response.get("error") or "ACP session request failed"
            if stderr := response.get("stderr"):
                detail = f"{detail}\n\nACP process stderr:\n{stderr}"
            data = response.get("error_data")
            if isinstance(data, dict) and data.get("kind") == "model_transport":
                raise InterceptionError(detail)
            raise RuntimeError(detail)
        self.harness._consume_protocol_metadata(trace, turn.response_metadata)
        self.harness.acp_turn_result(trace, turn)
        if condition := _STOP_CONDITIONS.get(turn.stop_reason or ""):
            trace.stop(condition)
        if trace.stop_condition is None and not any(
            call.node is not None for call in trace.calls[self._calls_before :]
        ):
            detail = turn.reply.strip()[-500:] or "<no output>"
            raise RuntimeError(
                "ACP agent completed without committing a model turn: " + detail
            )
        return ProgramResult(exit_code=0, stdout=turn.reply, stderr="")

    async def _stop(self, *, graceful: bool) -> None:
        if not self._running:
            return
        self._running = False
        response = {}
        try:
            if graceful:
                with suppress(Exception):
                    response = await asyncio.wait_for(self._request("shutdown"), 30)
        finally:
            # Best effort on cancellation or if the harness VM is already gone.
            pid = shlex.quote(f"{self._socket}.pid")
            kill = ["sh", "-c", f'kill "$(cat {pid})"']
            with suppress(Exception):
                await asyncio.wait_for(run_control(self.env.harness, kill), 30)
        meta = response.get("result")
        if response.get("ok") and isinstance(meta, dict) and meta:
            self.harness._consume_protocol_metadata(self.env.trace, meta)
            self.harness.acp_close_result(self.env.trace, meta)

    async def close(self) -> None:
        if self._closed:
            return
        # Publish closure before waiting for the process lock. A turn that
        # already passed HarnessSession.turn()'s fast check rechecks under the
        # same lock in _run(), so it cannot restart after teardown.
        await super().close()

        async def close_process() -> None:
            async with self._lock:
                await self._stop(graceful=True)

        await run_shielded(close_process())
