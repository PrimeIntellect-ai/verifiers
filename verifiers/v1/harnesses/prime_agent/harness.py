"""Prime Agent over its native ACP mode."""

import hashlib
import io
import json
import tarfile
from pathlib import Path
from typing import Literal

from verifiers.v1.acp import ACPConfig, ACPHarness, ACPTurn
from verifiers.v1.configs.harness import DialectName, HarnessConfig
from verifiers.v1.errors import HarnessError
from verifiers.v1.harness import ExecutionEnv
from verifiers.v1.harnesses.utils.install import install_python_worker_bundle
from verifiers.v1.harnesses.utils.launch import worker_command
from verifiers.v1.harnesses.utils.pi import install_wrapper, prepare_pi_args
from verifiers.v1.harnesses.utils.replay import drop_blank_text
from verifiers.v1.runtimes.execution import ExecutionConnection
from verifiers.v1.runtimes.worker_install import download
from verifiers.v1.trace import Trace
from verifiers.v1.types import Message

GITHUB_RELEASE_URL = (
    "https://github.com/PrimeIntellect-ai/prime-agent/releases/download"
)
PRIME_AGENT_COMMIT: Literal["e955fba0803be8450ade01644e3d8082052ae763"] = (
    "e955fba0803be8450ade01644e3d8082052ae763"
)
PRIME_AGENT_VERSION = "0.10.7"
PRIME_AGENT_DIR = "/var/tmp/vf-prime-agent"
EXECUTOR_DIR = "/var/tmp/agent-tools/prime-agent-worker-{commit}"
WORKER_PYTHON_VERSION = "3.11"
# Platform-independent release tarball used on the host only to extract
# `prime-agent-runtime` and bundled Python `skills/` when building the worker bundle.
_RELEASE_SOURCE_TARBALL = f"prime-agent-{PRIME_AGENT_VERSION}-linux-x64.tar.gz"
_RELEASE_SOURCE_SHA256 = (
    "a14141f82aebc88c98f0bc9c78a3def758c5c9d8851acdddcacae1ea337bd600"
)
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

_KERNEL = r"""
import rlm, rlm.mcp as _mcp, rlm.repl as _repl

_mcp.list_tools = lambda server: rlm.host_request("mcp.tools", {"server": server})
_mcp.call_tool = lambda server, tool, arguments=None: rlm.host_request(
    "mcp.call", {"server": server, "tool": tool, "arguments": arguments}
)
_mcp.describe_tool = lambda connection_id, tool: rlm.host_request(
    "mcp.describe", {"server": connection_id, "tool": tool}
)
_mcp.search_tools = lambda query, connection_id=None, limit=20: rlm.host_request(
    "mcp.search", {"query": query, "server": connection_id, "limit": limit}
)
_repl.main()
"""


class PrimeAgentHarnessConfig(HarnessConfig):
    commit: Literal["e955fba0803be8450ade01644e3d8082052ae763"] = PRIME_AGENT_COMMIT
    """Prime Agent release commit used by the harness image."""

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
    # https://github.com/PrimeIntellect-ai/prime-agent/blob/v0.10.7/crates/pa-ai/src/providers/openai_completions/convert.rs#L106
    def replay_view(self, message: Message, dialect: DialectName | None) -> Message:
        return drop_blank_text(message)

    def acp_turn_result(self, trace: Trace, result: ACPTurn) -> None:
        events = [
            event
            for metadata in result.update_metadata
            if isinstance(event := metadata.get(LIFECYCLE_META_NAMESPACE), dict)
        ]
        terminal = next(
            (
                event
                for event in reversed(events)
                if event.get("phase") == "terminalQuiescence"
            ),
            None,
        )
        prompt_turn_id = terminal.get("promptTurnId") if terminal else None
        boundary = next(
            (
                event
                for event in reversed(events)
                if event.get("phase") == "responseBoundary"
                and event.get("promptTurnId") == prompt_turn_id
            ),
            None,
        )
        quiescence = terminal.get("quiescence") if terminal else None
        quiescent = bool(
            isinstance(quiescence, dict) and quiescence.get("outstandingSubagents") == 0
        )
        status = {
            "prompt_turn_id": prompt_turn_id,
            "stop_reason": result.stop_reason,
            "infrastructure_status": "ok" if boundary and quiescent else "unverified",
            "autonomous_completion": bool(
                quiescent and terminal and terminal.get("outcome") == "result"
            ),
            "terminal_quiescence_observed": terminal is not None,
            "last_lifecycle_phase": terminal.get("phase")
            if terminal
            else boundary.get("phase")
            if boundary
            else None,
            "response_boundary": boundary,
            "terminal_quiescence": terminal,
        }
        lifecycle = trace.info.setdefault("acp_lifecycle", {})
        if not isinstance(lifecycle, dict):
            lifecycle = trace.info["acp_lifecycle"] = {}
        statuses = lifecycle.setdefault(LIFECYCLE_META_NAMESPACE, [])
        if not isinstance(statuses, list):
            statuses = lifecycle[LIFECYCLE_META_NAMESPACE] = []
        statuses.append(status)

    async def setup_worker(self, connection: ExecutionConnection) -> None:
        """Stage a host-built relocatable kernel bundle in the worker sandbox without uv or Python."""
        target_root = connection.runtime.with_user(None)
        directory = EXECUTOR_DIR.format(commit=self.config.commit)
        release_url = (
            f"{GITHUB_RELEASE_URL}/v{PRIME_AGENT_VERSION}/{_RELEASE_SOURCE_TARBALL}"
        )

        def prepare_requirements(sources_dir: Path) -> list[str]:
            extract_dir = sources_dir / "prime-agent"
            release = download(release_url)
            if hashlib.sha256(release).hexdigest() != _RELEASE_SOURCE_SHA256:
                raise HarnessError("Prime Agent worker release checksum mismatch")
            with tarfile.open(fileobj=io.BytesIO(release), mode="r:gz") as tar:
                tar.extractall(extract_dir, filter="data")
            skills = [
                str(pyproject.parent)
                for pyproject in sorted(
                    (extract_dir / "skills").glob("*/pyproject.toml")
                )
            ]
            return [
                str(extract_dir / "prime-agent-runtime"),
                *_KERNEL_EXTRA_PACKAGES,
                *skills,
            ]

        python = await install_python_worker_bundle(
            target_root,
            directory=directory,
            python_version=WORKER_PYTHON_VERSION,
            requirements=prepare_requirements,
        )
        connection.register("prime_agent", [*python, "-c", _KERNEL], {})
        # The pinned CLI also issues one-line import checks (-P -s -c).
        # Check the interpreter and installed packages the kernel will use.
        connection.register(
            "prime_probe",
            [
                "sh",
                "-ec",
                'IFS= read -r code; exec "$@" -c "$code" >/dev/null 2>&1',
                "sh",
                *python,
            ],
            {},
        )

    async def prepare_acp(self, env: ExecutionEnv) -> ACPConfig:
        if self.config.disabled_tools:
            raise ValueError(
                "prime-agent has no per-tool disable flag; its model-facing tool "
                "surface is ipython"
            )

        options, prompt = await prepare_pi_args(
            self,
            env,
            api_key=KEY_VAR,
            base_url=env.base_url,
            api=self.config.api,
            provider_override="prime-inference"
            if env.ctx.model.startswith(("internal/", "dev/"))
            else None,
        )
        bindir = f"{PRIME_AGENT_DIR}/{self.config.commit}/bin"
        args = [
            f"{bindir}/prime-agent",
            "--mode",
            "acp",
            "--no-session",
            "--daemon-socket",
            f"{env.agent_dir}/daemon.sock",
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

        command = await worker_command(
            env,
            "prime_agent",
            protocol="prime",
            # The supervisor only needs the CLI's bundled MCP client.
            module_dir=f"{bindir}/prime-agent-runtime/src",
            mcp_configs=self.config.mcp_servers(
                env.mcp, type="http", credentialSource="acp"
            ),
        )
        process_env = {
            **self.config.resolved_env,
            KEY_VAR: env.secret,
            ENV_AGENT_DIR: env.agent_dir,
            "TMPDIR": env.agent_dir,
            "PRIME_AGENT_TELEMETRY": "0",
            "PRIME_AGENT_KERNEL_PYTHON": await install_wrapper(
                env, "kernel-python", command
            ),
        }
        return ACPConfig(
            env=process_env,
            command=args,
            prompt=prompt,
            mcp={},
        )
