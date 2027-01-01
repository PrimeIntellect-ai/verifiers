"""Run Mercor's pinned Archipelago ReAct Toolbelt agent over ACP."""

import json
from contextlib import suppress
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, PositiveInt, model_validator

from verifiers.v1.acp import ACPConfig, ACPHarness, ACPHarnessSession, ACPTurn
from verifiers.v1.configs.harness import HarnessConfig, PinnedVersion
from verifiers.v1.errors import HarnessError, SandboxError
from verifiers.v1.harness import ExecutionEnv, HarnessSession
from verifiers.v1.runtimes import ProgramResult
from verifiers.v1.runtimes.runtime import run_control
from verifiers.v1.trace import Trace
from verifiers.v1.types import Messages
from verifiers.v1.utils.aio import run_shielded

PROGRAM_SOURCE = (Path(__file__).resolve().parent / "program.py").read_text()
ARCHIPELAGO_DIR = "/var/tmp/vf-archipelago"
ARCHIPELAGO_PYTHON = f"{ARCHIPELAGO_DIR}/.venv/bin/python"
TURN_METADATA_KEY = "ai.mercor.archipelago/turn-v1"


class ArchipelagoHarnessConfig(HarnessConfig):
    dialect: Literal["chat_completions"] = "chat_completions"
    version: PinnedVersion = "888cfeef61d2b2244e9db2abd33d4241aa155c85"
    """Archipelago Git revision used by the harness image."""
    max_steps: PositiveInt = 1000
    """Maximum ReAct steps per turn before stopping."""
    wall_clock_timeout_sec: PositiveInt = 21600
    """Wall-clock timeout in seconds for a single ReAct turn."""
    tool_call_timeout_sec: PositiveInt | None = None
    """Timeout in seconds for an individual MCP tool call. Defaults to `tool_timeout`."""
    llm_call_timeout_sec: PositiveInt = 600
    """Timeout in seconds for an individual LLM call."""
    use_toolbelt: bool = True
    """Start with meta-tools only and dynamically add MCP tools to the toolbelt."""
    context_window_tokens: PositiveInt | None = None
    """Optional model context window override for ReSum history summarization."""
    trajectory_dir: str | None = None
    """Optional directory inside the workspace runtime for ATIF-v1.7 trajectory.json and
    final_answer.md. On isolated container runtimes, defaults to `/logs/agent`
    when writable; unset on shared host runtimes."""
    orchestrator_extra_args: dict[str, Any] = Field(default_factory=dict)
    """Extra keyword arguments forwarded to Archipelago's LiteLLM orchestrator."""

    @model_validator(mode="after")
    def reject_disabled_final_answer(self) -> "ArchipelagoHarnessConfig":
        if "final_answer" in (self.disabled_tools or []):
            raise ValueError(
                "Archipelago requires its final_answer tool to terminate the run"
            )
        return self


class _ArchipelagoSession(ACPHarnessSession):
    async def _run(
        self, messages: Messages | None, attached: dict[str, Any] | None
    ) -> ProgramResult:
        assert isinstance(self.harness, ArchipelagoHarness)
        failed = False
        try:
            result = await super()._run(messages, attached)
        except BaseException:
            failed = True
            raise
        finally:
            if failed:
                with suppress(Exception):
                    await run_shielded(
                        self.harness._sync_trajectory(self.env, clear_answer=True)
                    )
            else:
                await run_shielded(
                    self.harness._sync_trajectory(self.env, clear_answer=False)
                )
        return result


class ArchipelagoHarness(ACPHarness[ArchipelagoHarnessConfig]):
    HARNESS_TARGET = "archipelago"
    APPENDS_SYSTEM_PROMPT = True
    SUPPORTS_MCP = True
    EXECUTES_CODE = False

    def _trajectory_target(self, env: ExecutionEnv) -> tuple[str | None, bool]:
        if self.config.trajectory_dir is not None:
            return self.config.trajectory_dir, False
        if getattr(env.workspace.backend, "SUPPORTS_TASK_IMAGES", False):
            return "/logs/agent", True
        return None, False

    async def session(self, env: ExecutionEnv) -> HarnessSession:
        base = await super().session(env)
        assert isinstance(base, ACPHarnessSession)
        return _ArchipelagoSession(self, env, base.config)

    async def prepare_acp(self, env: ExecutionEnv) -> ACPConfig:
        system_prompt, prompt = self.resolve_text_prompt(env.data)
        program_path = await env.write_agent_file("program.py", PROGRAM_SOURCE)

        tool_call_timeout = (
            self.config.tool_call_timeout_sec
            if self.config.tool_call_timeout_sec is not None
            else self.config.tool_timeout
        )
        agent_config: dict[str, Any] = {
            "max_steps": self.config.max_steps,
            "wall_clock_timeout_sec": self.config.wall_clock_timeout_sec,
            "tool_call_timeout_sec": tool_call_timeout,
            "llm_call_timeout_sec": self.config.llm_call_timeout_sec,
            "use_toolbelt": self.config.use_toolbelt,
        }
        if self.config.context_window_tokens is not None:
            agent_config["context_window_tokens"] = self.config.context_window_tokens

        extra_args = {
            **self.config.orchestrator_extra_args,
            "custom_llm_provider": "openai",
        }
        command = [
            ARCHIPELAGO_PYTHON,
            "-P",
            program_path,
            f"--model={env.ctx.model}",
            f"--trajectory-id={env.trace.id}",
            f"--archipelago-version={self.config.version}",
            f"--agent-config={json.dumps(agent_config)}",
            f"--extra-args={json.dumps(extra_args)}",
            f"--disabled-tools={json.dumps(self.config.disabled_tools or [])}",
        ]
        target_dir, _ = self._trajectory_target(env)
        if target_dir is not None:
            command.append(f"--trajectory-dir={env.agent_dir}/trajectory")

        process_env = {
            **self.config.resolved_env,
            "PYTHONPATH": ARCHIPELAGO_DIR,
            "OPENAI_API_BASE": env.endpoint,
            "OPENAI_BASE_URL": env.endpoint,
            "OPENAI_API_KEY": env.secret,
            "LITELLM_PROXY_API_BASE": "",
            "LITELLM_PROXY_API_KEY": "",
            "LLM_GATEWAY_API_BASE": "",
            "LLM_GATEWAY_API_KEY": "",
        }
        return ACPConfig(
            env=process_env,
            command=command,
            prompt=prompt,
            system_prompt=system_prompt,
        )

    async def _sync_trajectory(
        self, env: ExecutionEnv, *, clear_answer: bool = False
    ) -> None:
        target_dir, optional = self._trajectory_target(env)
        if target_dir is None:
            return
        staging = f"{env.agent_dir}/trajectory"
        probe = await run_control(
            env.harness,
            [
                "sh",
                "-c",
                '[ -f "$1/trajectory.json" ] && echo T; [ -f "$1/final_answer.md" ] && echo A; true',
                "vf-traj",
                staging,
            ],
        )
        if probe.exit_code:
            return
        present = set(probe.stdout.split())
        if not present and not clear_answer:
            return
        try:
            if "T" in present:
                data = await env.harness.read(f"{staging}/trajectory.json")
                await env.workspace.write(f"{target_dir}/trajectory.json", data)
            if "A" in present and not clear_answer:
                answer = await env.harness.read(f"{staging}/final_answer.md")
                await env.workspace.write(f"{target_dir}/final_answer.md", answer)
            else:
                removed = await env.workspace.run(
                    ["rm", "-f", "--", f"{target_dir}/final_answer.md"], {}
                )
                if removed.exit_code and not optional:
                    raise SandboxError(removed.stderr.strip())
        except SandboxError as exc:
            if not optional:
                raise HarnessError(
                    f"could not export Archipelago trajectory to {target_dir!r}: {exc}"
                ) from exc

    def acp_turn_result(self, trace: Trace, result: ACPTurn) -> None:
        meta = result.response_metadata.get(TURN_METADATA_KEY)
        if isinstance(meta, dict):
            trace.info["archipelago"] = meta
