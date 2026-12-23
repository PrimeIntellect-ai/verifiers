"""Prime Agent over its native ACP mode."""

import hashlib
import io
import json
import shlex
import tarfile
from pathlib import Path
from typing import Literal

from verifiers.v1.acp import ACPConfig, ACPHarness, ACPTurn
from verifiers.v1.configs.harness import DialectName
from verifiers.v1.errors import HarnessError
from verifiers.v1.harness import ExecutionEnv
from verifiers.v1.harnesses.utils.install import install_python_worker_bundle
from verifiers.v1.harnesses.utils.launch import (
    SyscallProxyConfig,
    local_exec,
    stage_supervisor,
)
from verifiers.v1.harnesses.utils.pi import install_wrapper, prepare_pi_args
from verifiers.v1.harnesses.utils.replay import drop_blank_text
from verifiers.v1.runtimes.execution import ExecutionConnection
from verifiers.v1.runtimes.worker_install import download
from verifiers.v1.trace import Trace
from verifiers.v1.types import Message

PRIME_AGENT_COMMIT: Literal["a554686d7bc867fa2d4789e0c3c6da54e04b8e5a"] = (
    "a554686d7bc867fa2d4789e0c3c6da54e04b8e5a"
)
PRIME_AGENT_DIR = "/var/tmp/vf-prime-agent"
EXECUTOR_DIR = "/var/tmp/agent-tools/prime-agent-worker-{commit}"
WORKER_PYTHON_VERSION = "3.11"
# The broker in the image and the workspace REPL must speak the same protocol.
_SOURCE_URL = "https://codeload.github.com/PrimeIntellect-ai/prime-agent/tar.gz"
_SOURCE_SHA256 = "24367a404e0cd0cd7ec67bafda28ccd7159d48faab44dda78f83fb8b8cffd66b"
_KERNEL_EXTRA_PACKAGES = (
    "dill",
    "requests",
    "httpx",
    "pyyaml",
    "tomli",
    "python-dotenv",
    "pandas",
    "numpy",
    "scipy",
    "beautifulsoup4",
    "lxml",
    "pydantic",
    "tyro",
    "pillow",
)
LIFECYCLE_META_NAMESPACE = "ai.primeintellect.prime-agent"
KEY_VAR = "PRIME_AGENT_INTERCEPT_KEY"
ENV_AGENT_DIR = "PRIME_AGENT_CODING_AGENT_DIR"


class PrimeAgentHarnessConfig(SyscallProxyConfig):
    commit: Literal["a554686d7bc867fa2d4789e0c3c6da54e04b8e5a"] = PRIME_AGENT_COMMIT
    """Prime Agent runtime commit used by the harness image and workspace kernel."""

    autonomous: bool = False
    """Enable Prime Agent's autonomous continuation loop."""
    api: str | None = None
    """The API Prime Agent speaks to the model's provider, e.g. `openai-completions` for an
    OpenAI-compatible endpoint that serves only chat completions. Unset, Prime Agent picks the
    provider's native API (Responses for `openai`)."""
    dialect: Literal["auto"] = "auto"


class PrimeAgentHarness(ACPHarness[PrimeAgentHarnessConfig]):
    HARNESS_TARGET = "prime-agent"
    APPENDS_SYSTEM_PROMPT = True
    SUPPORTS_MCP = True
    SUPPORTS_SKILLS = True

    # Its chat-completions provider drops whitespace-only assistant text on replay. Recheck on bumps:
    # https://github.com/PrimeIntellect-ai/prime-agent/blob/v0.10.10/crates/pa-ai/src/providers/openai_completions/convert.rs#L112
    def replay_view(self, message: Message, dialect: DialectName | None) -> Message:
        return drop_blank_text(message)

    def acp_turn_result(self, trace: Trace, result: ACPTurn) -> None:
        # Match the last terminal event to its own response boundary, not a
        # subagent's. Both events may be absent on an interrupted turn.
        terminal, boundaries = {}, []
        for update in result.update_metadata:
            event = update.get(LIFECYCLE_META_NAMESPACE)
            if not isinstance(event, dict):
                continue
            if event.get("phase") == "terminalQuiescence":
                terminal = event
            elif event.get("phase") == "responseBoundary":
                boundaries.append(event)
        turn_id = terminal.get("promptTurnId")
        boundary = None
        for event in reversed(boundaries):
            if event.get("promptTurnId") == turn_id:
                boundary = event
                break
        state = terminal.get("quiescence")
        quiescent = isinstance(state, dict) and state.get("outstandingSubagents") == 0
        status = {
            "prompt_turn_id": turn_id,
            "stop_reason": result.stop_reason,
            "infrastructure_status": "ok" if boundary and quiescent else "unverified",
            "autonomous_completion": quiescent and terminal.get("outcome") == "result",
            "terminal_quiescence_observed": bool(terminal),
            "last_lifecycle_phase": (terminal or boundary or {}).get("phase"),
            "response_boundary": boundary,
            "terminal_quiescence": terminal or None,
        }
        if not isinstance(lifecycle := trace.info.get("acp_lifecycle"), dict):
            lifecycle = trace.info["acp_lifecycle"] = {}
        if not isinstance(statuses := lifecycle.get(LIFECYCLE_META_NAMESPACE), list):
            statuses = lifecycle[LIFECYCLE_META_NAMESPACE] = []
        statuses.append(status)

    async def setup_worker(self, connection: ExecutionConnection) -> None:
        """Stage a host-built relocatable kernel bundle in the worker sandbox without uv or Python."""

        def prepare_requirements(sources_dir: Path) -> list[str]:
            root = sources_dir / f"prime-agent-{self.config.commit}"
            source = download(f"{_SOURCE_URL}/{self.config.commit}")
            if hashlib.sha256(source).hexdigest() != _SOURCE_SHA256:
                raise HarnessError("Prime Agent runtime checksum mismatch")
            with tarfile.open(fileobj=io.BytesIO(source), mode="r:gz") as tar:
                tar.extractall(sources_dir, filter="data")
            skills = sorted(root.glob("skills/*/pyproject.toml"))
            return [
                str(root / "prime-agent-runtime"),
                *_KERNEL_EXTRA_PACKAGES,
                *(str(skill.parent) for skill in skills),
            ]

        await connection.register_process_worker()
        python = await install_python_worker_bundle(
            connection.runtime.with_user(None),
            directory=EXECUTOR_DIR.format(commit=self.config.commit),
            python_version=WORKER_PYTHON_VERSION,
            requirements=prepare_requirements,
        )
        await connection.runtime.write(
            f"{connection.worker_home}/python",
            f'exec {shlex.join(python)} "$@"\n'.encode(),
        )

    async def prepare_acp(self, env: ExecutionEnv) -> ACPConfig:
        if self.config.disabled_tools:
            raise ValueError(
                "prime-agent has no per-tool disable flag; its model-facing tool "
                "surface is ipython"
            )

        internal = env.ctx.model.startswith(("internal/", "dev/"))
        options, prompt = await prepare_pi_args(
            self,
            env,
            api_key=KEY_VAR,
            base_url=env.base_url,
            api=self.config.api,
            provider_override="prime-inference" if internal else None,
        )
        bindir = f"{PRIME_AGENT_DIR}/{self.config.commit}/bin"
        executable = f"{bindir}/prime-agent"
        socket = f"{env.agent_dir}/daemon.sock"
        args = [
            executable,
            "--mode",
            "acp",
            "--no-session",
            "--daemon-socket",
            socket,
            "--offline",
            *options,
        ]
        if self.config.autonomous:
            args.append("--autonomous")
        if env.mcp:
            # ACP servers need discovery guidance; importing the SDK shadows the REPL helper.
            args += [
                "--append-system-prompt",
                (
                    f"Connected MCP servers: {json.dumps(list(env.mcp))}. "
                    "Use the pre-imported `mcp` helper in `ipython`, or `from rlm import mcp`. "
                    "Do not `import mcp`: that loads the unrelated SDK and overwrites the helper. "
                    "Discover tools with `print(await mcp.list_tools(server))`, then call them "
                    "with `print(await mcp.call_tool(server, tool, arguments))`."
                ),
            ]

        settings = await env.write_agent_file(
            "kernel.json",
            {
                "python": ["/bin/sh", f"{env.bridge.worker_home}/python"],
                "mcp_servers": self.config.mcp_servers(
                    env.mcp, type="http", credentialSource="acp"
                ),
            },
        )
        broker = [
            "/usr/local/bin/python3",
            "-I",
            f"{bindir}/prime-agent-runtime/src/rlm/workspace.py",
            settings,
        ]
        wrapper = await install_wrapper(env, "kernel-python", broker)
        # The CLI spawns a daemon, then a session worker. Only the trusted
        # broker stays with them; its interpreter probes and REPL run remotely.
        edges = [
            local_exec(
                "root",
                "daemon",
                executable,
                "--mode",
                "daemon",
                "--daemon-socket",
                socket,
            ),
            local_exec("daemon", "worker", executable, "worker"),
            local_exec("worker", "wrapper", wrapper, "-P", "-s", prefix=True),
            local_exec("wrapper", "broker", *broker, "-P", "-s", prefix=True),
        ]
        process_env = {
            **self.config.resolved_env,
            KEY_VAR: env.secret,
            ENV_AGENT_DIR: env.agent_dir,
            "TMPDIR": env.agent_dir,
            "PRIME_AGENT_TELEMETRY": "0",
            "PRIME_AGENT_KERNEL_PYTHON": wrapper,
        }
        return ACPConfig(
            env=process_env,
            command=await stage_supervisor(env, args, edges),
            prompt=prompt,
            mcp={},
        )
