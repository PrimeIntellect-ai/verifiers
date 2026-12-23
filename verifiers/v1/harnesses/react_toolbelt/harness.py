"""Run Mercor's pinned ReAct Toolbelt agent over ACP."""

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, PositiveInt, model_validator

from verifiers.v1.acp import ACPConfig, ACPHarness, ACPTurn
from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.harness import HarnessConfig, PinnedVersion
from verifiers.v1.harnesses.utils.install import DOWNLOAD, ensure_installed, remove_dir
from verifiers.v1.runtimes import Runtime
from verifiers.v1.runtimes.base import _ENSURE_UV
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace

PROGRAM_SOURCE = (Path(__file__).resolve().parent / "program.py").read_text()
TOOLBELT_DIR = "/var/tmp/vf-react-toolbelt-{version}-{digest}"
TURN_METADATA_KEY = "ai.mercor.react-toolbelt/turn-v1"
ACP_SDK_VERSION = "1.1.0"

INSTALL = f"""
set -e
unset UV_SYSTEM_PYTHON
{_ENSURE_UV}
{DOWNLOAD}
download_release "$AGENT_TOOLBELT_DIR" archipelago.tar.gz --retry-max-time 60 \\
    "https://github.com/Mercor-Intelligence/archipelago/archive/$AGENT_TOOLBELT_VERSION.tar.gz"
extract_dir="$(mktemp -d "$AGENT_TOOLBELT_DIR/extract.XXXXXX")"
trap 'rm -rf "$extract_dir" "$download_dir"' EXIT
tar -xzf "$download" -C "$extract_dir"
cp -a "$extract_dir"/*/agents/. "$AGENT_TOOLBELT_DIR/"
UV_PYTHON_DOWNLOADS=automatic UV_LINK_MODE=copy uv sync \\
    --project "$AGENT_TOOLBELT_DIR" --python 3.13 --frozen --no-default-groups --no-install-project
UV_LINK_MODE=copy uv pip install \\
    --python "$AGENT_TOOLBELT_DIR/.venv/bin/python" "agent-client-protocol=={ACP_SDK_VERSION}"
touch "$AGENT_TOOLBELT_DIR/.ready"
"""
INSTALL_DIGEST = hashlib.sha256(INSTALL.encode()).hexdigest()[:12]


class ReactToolbeltHarnessConfig(HarnessConfig):
    dialect: Literal["chat_completions"] = "chat_completions"
    version: PinnedVersion = "888cfeef61d2b2244e9db2abd33d4241aa155c85"
    """Archipelago Git revision to install, pinned for reproducibility."""
    max_steps: PositiveInt = 1000
    """Maximum ReAct steps per turn before stopping."""
    wall_clock_timeout_sec: PositiveInt = 21600
    """Wall-clock timeout in seconds for a single ReAct turn."""
    tool_call_timeout_sec: PositiveInt = 180
    """Timeout in seconds for an individual MCP tool call."""
    llm_call_timeout_sec: PositiveInt = 600
    """Timeout in seconds for an individual LLM call."""
    use_toolbelt: bool = True
    """Start with meta-tools only and dynamically add MCP tools to the toolbelt."""
    context_window_tokens: PositiveInt | None = None
    """Optional model context window override for ReSum history summarization."""
    trajectory_dir: str | None = None
    """Optional directory inside the runtime for ATIF-v1.7 trajectory.json and
    final_answer.md. Defaults to `/logs/agent` when writable."""
    orchestrator_extra_args: dict[str, Any] = Field(default_factory=dict)
    """Extra keyword arguments forwarded to Archipelago's LiteLLM orchestrator."""

    @model_validator(mode="after")
    def reject_disabled_final_answer(self) -> "ReactToolbeltHarnessConfig":
        if "final_answer" in (self.disabled_tools or []):
            raise ValueError(
                "ReAct Toolbelt requires its final_answer tool to terminate the run"
            )
        return self


class ReactToolbeltHarness(ACPHarness[ReactToolbeltHarnessConfig]):
    APPENDS_SYSTEM_PROMPT = True
    SUPPORTS_MCP = True
    EXECUTES_CODE = False

    def _install_dir(self) -> str:
        return TOOLBELT_DIR.format(version=self.config.version, digest=INSTALL_DIGEST)

    async def setup(self, runtime: Runtime) -> None:
        directory = self._install_dir()
        await ensure_installed(
            runtime,
            directory=directory,
            ready=f"test -f {directory}/.ready",
            install=INSTALL,
            env={
                **self.config.resolved_env,
                "AGENT_TOOLBELT_DIR": directory,
                "AGENT_TOOLBELT_VERSION": self.config.version,
            },
            label="ReAct Toolbelt",
            shell=("bash", "-o", "pipefail", "-c"),
        )
        await super().setup(runtime)

    async def prepare_acp(
        self,
        ctx: ModelContext,
        trace: Trace,
        runtime: Runtime,
        endpoint: str,
        secret: str,
        mcp_urls: dict[str, str],
        data: TaskData,
    ) -> ACPConfig:
        system_prompt, prompt = self.resolve_text_prompt(data)
        directory = self._install_dir()
        state_dir = f"/tmp/vf-react-toolbelt-{trace.id}"
        program_path = f"{state_dir}/program.py"
        await runtime.write(program_path, PROGRAM_SOURCE.encode())

        agent_config: dict[str, Any] = {
            "max_steps": self.config.max_steps,
            "wall_clock_timeout_sec": self.config.wall_clock_timeout_sec,
            "tool_call_timeout_sec": self.config.tool_call_timeout_sec,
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
            f"{directory}/.venv/bin/python",
            "-P",
            program_path,
            f"--model={ctx.model}",
            f"--trajectory-id={trace.id}",
            f"--archipelago-version={self.config.version}",
            f"--agent-config={json.dumps(agent_config)}",
            f"--extra-args={json.dumps(extra_args)}",
            f"--disabled-tools={json.dumps(self.config.disabled_tools or [])}",
        ]
        if self.config.trajectory_dir is not None:
            command.append(f"--trajectory-dir={self.config.trajectory_dir}")

        env = {
            **self.config.resolved_env,
            "PYTHONPATH": directory,
            "OPENAI_API_BASE": endpoint,
            "OPENAI_BASE_URL": endpoint,
            "OPENAI_API_KEY": secret,
            "LITELLM_PROXY_API_BASE": "",
            "LITELLM_PROXY_API_KEY": "",
            "LLM_GATEWAY_API_BASE": "",
            "LLM_GATEWAY_API_KEY": "",
        }
        return ACPConfig(
            env=env,
            command=command,
            prompt=prompt,
            system_prompt=system_prompt,
        )

    def acp_turn_result(self, trace: Trace, result: ACPTurn) -> None:
        meta = result.response_metadata.get(TURN_METADATA_KEY)
        if isinstance(meta, dict):
            trace.info["react_toolbelt"] = meta

    async def cleanup(self, trace: Trace, runtime: Runtime) -> None:
        await remove_dir(
            runtime, f"/tmp/vf-react-toolbelt-{trace.id}", "ReAct Toolbelt state"
        )
