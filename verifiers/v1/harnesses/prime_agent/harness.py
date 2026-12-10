"""Prime Agent over its native ACP mode."""

import hashlib
import json
import shlex
from pathlib import Path
from typing import Literal

from verifiers.v1.acp import ACPConfig, ACPHarness, ACPTurn
from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.harness import DialectName, HarnessConfig, skill_destination
from verifiers.v1.dialects.base import OPENAI_REASONING_PREFIXES
from verifiers.v1.harness import ExecutionEnv
from verifiers.v1.harnesses.utils.install import (
    download_and_extract_tar_gz,
    install_python_worker_bundle,
    require_prebaked,
)
from verifiers.v1.harnesses.utils.remote_runtime import prepare_remote_bridge
from verifiers.v1.harnesses.utils.replay import drop_blank_text
from verifiers.v1.runtimes import Runtime
from verifiers.v1.runtimes.deployment import ExecutionConnection
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace
from verifiers.v1.types import Message
from verifiers.v1.utils.logging import get_logger

logger = get_logger(__name__)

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
STATE_ROOT = "/tmp/vf-prime-agent-runs"
_PRIME_AGENT_PRECOMPILE_MODULES = ("rlm", "dill", "tyro", "edit")
LIFECYCLE_META_NAMESPACE = "ai.primeintellect.prime-agent"
KEY_VAR = "PRIME_AGENT_INTERCEPT_KEY"
ENV_AGENT_DIR = "PRIME_AGENT_CODING_AGENT_DIR"

_SPLIT_KERNEL_SHIM = r"""
import os, sys, rlm, rlm.mcp as _mcp, rlm.repl as _repl

_venv_bin = os.path.dirname(os.path.abspath(sys.executable))
_path = os.environ.get("PATH", "")
if _venv_bin not in _path.split(os.pathsep):
    os.environ["PATH"] = f"{_path}{os.pathsep}{_venv_bin}" if _path else _venv_bin
os.environ.setdefault("VIRTUAL_ENV", os.path.dirname(_venv_bin))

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
    """Prime Agent release commit to install."""

    autonomous: bool = False
    """Enable Prime Agent's autonomous continuation loop."""
    api: str | None = None
    """The API Prime Agent speaks to the model's provider, e.g. `openai-completions` for an
    OpenAI-compatible endpoint that serves only chat completions. Unset, Prime Agent picks the
    provider's native API (Responses for `openai`)."""
    dialect: Literal["auto"] = "auto"


class PrimeAgentHarness(ACPHarness[PrimeAgentHarnessConfig]):
    HARNESS_TARGET = "prime-agent"
    NEEDS_WORKSPACE_FS = False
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
        lifecycle = trace.info.get("acp_lifecycle")
        if not isinstance(lifecycle, dict):
            lifecycle = {}
            trace.info["acp_lifecycle"] = lifecycle
        statuses = lifecycle.get(LIFECYCLE_META_NAMESPACE)
        if not isinstance(statuses, list):
            statuses = []
            lifecycle[LIFECYCLE_META_NAMESPACE] = statuses
        statuses.append(status)

    async def setup_execution(
        self, runtime: Runtime, connection: ExecutionConnection
    ) -> None:
        """Stage a host-built relocatable kernel bundle in the worker sandbox without uv or Python."""
        target_root = connection.runtime.with_user(None)
        directory = EXECUTOR_DIR.format(commit=self.config.commit)
        release_url = (
            f"{GITHUB_RELEASE_URL}/v{PRIME_AGENT_VERSION}/{_RELEASE_SOURCE_TARBALL}"
        )

        def prepare_requirements(sources_dir: Path) -> list[str]:
            extract_dir = sources_dir / "prime-agent"
            download_and_extract_tar_gz(
                release_url,
                extract_dir,
                expected_sha256=_RELEASE_SOURCE_SHA256,
                label="prime-agent worker",
            )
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
            cache_id=f"prime-agent:{self.config.commit}:{PRIME_AGENT_VERSION}",
            python_version=WORKER_PYTHON_VERSION,
            prepare_requirements=prepare_requirements,
            precompile=_PRIME_AGENT_PRECOMPILE_MODULES,
            include_uv=True,
            label="prime-agent",
        )
        connection.register(
            "prime_agent",
            [
                python,
                "-P",
                "-s",
                "-u",
                "-c",
                _SPLIT_KERNEL_SHIM,
            ],
            {"VIRTUAL_ENV": f"{directory}/venv"},
        )

    async def setup(self, runtime: Runtime) -> None:
        logger.debug("Verifying prime-agent %s is pre-installed", self.config.commit)
        ready = f"{PRIME_AGENT_DIR}/{self.config.commit}/.ready"
        await require_prebaked(
            runtime,
            check=(
                f"[ -f {shlex.quote(ready)} ] && "
                f"[ -x {shlex.quote(self._bin())} ] && "
                f"[ -x {shlex.quote(f'{self._kernel_venv()}/bin/python')} ]"
            ),
            label="Prime Agent",
            version=self.config.commit,
        )
        await super().setup(runtime)

    async def prepare_acp(
        self,
        ctx: ModelContext,
        trace: Trace,
        env: ExecutionEnv,
        endpoint: str,
        secret: str,
        data: TaskData,
    ) -> ACPConfig:
        if self.config.disabled_tools:
            raise ValueError(
                "prime-agent has no per-tool disable flag; its model-facing tool "
                "surface is ipython"
            )

        root = self._root(trace)
        agent_dir = f"{root}/agent"
        skills_dir = f"{agent_dir}/skills"
        created = await env.harness.run(
            [
                "mkdir",
                "-p",
                "-m",
                "700",
                root,
                agent_dir,
                f"{root}/tmp",
            ],
            {},
        )
        if created.exit_code != 0:
            raise RuntimeError(
                f"prime-agent state directory failed: {created.stderr.strip()[-500:]}"
            )
        # Prime Agent puts skill file paths in its system prompt for the kernel to read.
        await self.install_skills(env, skills_dir, mirror=True)
        reasoning = ctx.sampling.reasoning_effort not in (
            None,
            "none",
        ) or ctx.model.rsplit("/", 1)[-1].startswith(OPENAI_REASONING_PREFIXES)
        provider, separator, model = ctx.model.partition("/")
        if not separator:
            provider, model = "openai", ctx.model
        elif provider in ("internal", "dev"):
            provider, model = "prime-inference", ctx.model
        models = {
            "providers": {
                provider: {
                    # The native provider owns its API path, including any version prefix.
                    "baseUrl": endpoint.removesuffix("/v1"),
                    "apiKey": KEY_VAR,
                    **({"api": self.config.api} if self.config.api else {}),
                    "models": [
                        {
                            "id": model,
                            "reasoning": reasoning,
                            "input": ["text", "image"],
                        }
                    ],
                }
            }
        }
        models_path = f"{agent_dir}/models.json"
        await env.harness.write(models_path, json.dumps(models).encode())
        secured = await env.harness.run(["chmod", "600", models_path], {})
        if secured.exit_code != 0:
            raise RuntimeError(
                f"prime-agent model config chmod failed: {secured.stderr.strip()[-500:]}"
            )

        system_prompt, prompt = self.resolve_prompt(data)
        args = [
            self._bin(),
            "--mode",
            "acp",
            "--no-session",  # The ACP connection owns the session's lifetime.
            "--provider",
            provider,
            "--model",
            model,
            "--daemon-socket",
            f"{root}/daemon.sock",
            "--offline",
        ]
        if self.config.autonomous:
            args.append("--autonomous")
        for skill in self.config.skills:
            args += ["--skill", skill_destination(skill, skills_dir)]
        if system_prompt:
            # prime-agent reads a path argument as the file's contents when it
            # builds a session, so the file stays for the rollout.
            path = f"{agent_dir}/system-prompt.md"
            await env.harness.write(path, system_prompt.encode())
            args += ["--append-system-prompt", path]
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

        process_env = self._env(trace, secret)
        cwd = env.workspace.info.workdir
        # The supervisor launches its interpreter with the session cwd.
        # Keep only the directory in A; all task content lives in B.
        created = await env.harness.run(["mkdir", "-p", cwd], {})
        if created.exit_code:
            raise RuntimeError("could not prepare Prime Agent supervisor cwd")
        mcp_configs = None
        if env.mcp:
            mcp_headers = self.config.resolve_mcp_headers(env.mcp)
            mcp_configs = {
                name: {
                    "type": "http",
                    "url": ep.url,
                    "headers": mcp_headers.get(name, {}),
                    "credentialSource": "acp",
                }
                for name, ep in env.mcp.items()
            }
        command = await prepare_remote_bridge(
            env.harness,
            f"{endpoint.removesuffix('/v1')}/execution",
            secret,
            "prime_agent",
            protocol="prime",
            mcp_configs=mcp_configs,
            python=f"{self._kernel_venv()}/bin/python",
        )
        # The pinned supervisor uses this interpreter for trusted import
        # probes and starts every user cell with `-m rlm.repl`.
        # Only probes use A's installed Python; the persistent kernel is B.
        wrapper = f"{root}/kernel-python"
        source = (
            "#!/bin/sh\nset -eu\n"
            'prev=""\n'
            'for arg in "$@"; do\n'
            '  if [ "$prev" = "-m" ] && [ "$arg" = "rlm.repl" ]; then\n'
            f"    exec {shlex.join(command)}\n"
            "  fi\n"
            '  prev="$arg"\n'
            "done\n"
            f'exec {shlex.quote(self._kernel_venv() + "/bin/python")} "$@"\n'
        )
        await env.harness.write(wrapper, source.encode())
        result = await env.harness.run(["chmod", "700", wrapper], {})
        if result.exit_code:
            raise RuntimeError("could not install Prime Agent execution bridge")
        process_env["PRIME_AGENT_KERNEL_PYTHON"] = wrapper
        return ACPConfig(
            env=process_env,
            cwd=cwd,
            # Expand the sandbox's PATH while keeping every agent argument literal.
            command=[
                "/bin/sh",
                "-eu",
                "-c",
                'export PATH="$HOME/.local/bin:$PATH"; exec "$@"',
                "prime-agent",
                *args,
            ],
            prompt=prompt,
            mcp={},
        )

    def _bin(self) -> str:
        return f"{PRIME_AGENT_DIR}/{self.config.commit}/bin/prime-agent"

    def _kernel_venv(self) -> str:
        """One venv path for install and session, in the shared install dir so the
        agent user can read the venv the root run bootstrapped."""
        return f"{PRIME_AGENT_DIR}/{self.config.commit}/kernel-venv"

    @staticmethod
    def _root(trace: Trace) -> str:
        digest = hashlib.sha256(trace.id.encode()).hexdigest()[:16]
        return f"{STATE_ROOT}/{digest}"

    def _env(self, trace: Trace, secret: str) -> dict[str, str]:
        root = self._root(trace)
        return {
            **self.config.resolved_env,
            KEY_VAR: secret,
            ENV_AGENT_DIR: f"{root}/agent",
            "TMPDIR": f"{root}/tmp",
            "PRIME_AGENT_TELEMETRY": "0",
        }
