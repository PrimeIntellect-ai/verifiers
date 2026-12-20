"""Prime Agent over its native ACP mode."""

import hashlib
import json
from typing import Any, Literal

from pydantic import Field, model_validator

from verifiers.v1.acp import ACPConfig, ACPHarness, ACPTurn
from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.harness import DialectName, HarnessConfig, skill_destination
from verifiers.v1.dialects.base import OPENAI_REASONING_PREFIXES
from verifiers.v1.harnesses.utils.install import ensure_installed, remove_dir
from verifiers.v1.harnesses.utils.replay import drop_blank_text
from verifiers.v1.runtimes import Runtime
from verifiers.v1.runtimes.base import _ENSURE_UV
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace
from verifiers.v1.types import Message
from verifiers.v1.utils.logging import get_logger

logger = get_logger(__name__)

GITHUB_RELEASE_URL = (
    "https://github.com/PrimeIntellect-ai/prime-agent/releases/download"
)
PrimeAgentVersion = Literal["0.9.8", "0.10.2", "0.10.5", "0.10.7", "0.10.10"]

PRIME_AGENT_RELEASES: dict[str, tuple[str, dict[str, str]]] = {
    "0.9.8": (
        "7d442aafa985f9342134fac16c2ef41f03fb45c1",
        {
            "linux-x64": "83fb09129bf78e3e60268212cd70932166591b15188caa70c1b0efbcc76235e2",
            "linux-arm64": "88a98ceff22d56f9a28ad8c41f38857f6586165f06761641f2190b0d5f8e4626",
            "darwin-x64": "0ddac4fa06eb47043f661bee8da8d16d9a7d740a09adb8269d12bf3a76ded87a",
            "darwin-arm64": "078c9abd519978ef27f6404367e37a2981267db47f1b95b60940ea7fe6ead8b9",
        },
    ),
    "0.10.2": (
        "ea9d9602ec0938d9e454e8963107cd85af1565c6",
        {
            "linux-x64": "09659961dfde201cc39f1e69b607385d708da3e591f267a4fea04970afb8b005",
            "linux-arm64": "cd31de3a52dac3bdee44b723f10341cc5255f135acbcde8894575e324fa852b7",
            "darwin-x64": "32683ec045940093f6fea66ad234894f0361fd7c466932365c09097edf97499a",
            "darwin-arm64": "2f0894811f8ba047eb1874cc1d7392f45c0d6135be6090e7601983de17a6d1d7",
        },
    ),
    "0.10.5": (
        "033eea1705c5ae953fe7cd7a5e7e7c45317e0dfe",
        {
            "linux-x64": "b9f653f4c32e83a2270f0b52edea6a72c7bdbd1f7b5c3e64c55e75157094f3b3",
            "linux-arm64": "8ddee5f1ed1a4443829944117509212f1294abbf0cbed22765f8a6efefaa2516",
            "darwin-x64": "2a19423b21e79ac45050a246a18d507db66801072437e321b1f7063c6bcf9a4b",
            "darwin-arm64": "6eb082c66f5259b953c38f21c72055d11942fa61372718a5eab25603247bd49c",
        },
    ),
    "0.10.7": (
        "e955fba0803be8450ade01644e3d8082052ae763",
        {
            "linux-x64": "a14141f82aebc88c98f0bc9c78a3def758c5c9d8851acdddcacae1ea337bd600",
            "linux-arm64": "2fdaff57954552d3d638b6ca5fc832af7b336aed1b34a680758844cf93203167",
            "darwin-x64": "81067d60469593395e73ad17ef64292cab736db676f932ddfb1bcd3e8f672c76",
            "darwin-arm64": "704e23ec7d18336b1e7bf581f7b6445d34f7c80ad91a5690e58f5353f3f07f64",
        },
    ),
    "0.10.10": (
        "f607828c5d60fb5d49470f638a214855f30857ff",
        {
            "linux-x64": "e9296ca88b4a452d2557b43121d9ef13854ea879cf64cb4bd2a92adc73c2a8e2",
            "linux-arm64": "b4e87d833e01f18b890d3d49a8f5a1ba2b69a3ddd5b1591b19b9873a60f85527",
            "darwin-x64": "46b12867414923178c72f5d5f328c2e53648efe40bd09085b356ba7d8e48080d",
            "darwin-arm64": "ded8f71d6498a5e7bad968da1db99bf4d7b11447f2104fab5772426fdcd7a0a5",
        },
    ),
}
_COMMIT_TO_VERSION = {commit: ver for ver, (commit, _) in PRIME_AGENT_RELEASES.items()}
PRIME_AGENT_VERSION: PrimeAgentVersion = "0.10.10"
PRIME_AGENT_COMMIT = PRIME_AGENT_RELEASES[PRIME_AGENT_VERSION][0]
PRIME_AGENT_DIR = "/var/tmp/vf-prime-agent"
STATE_ROOT = "/tmp/vf-prime-agent-runs"
LIFECYCLE_META_NAMESPACE = "ai.primeintellect.prime-agent"
KEY_VAR = "PRIME_AGENT_INTERCEPT_KEY"
ENV_AGENT_DIR = "PRIME_AGENT_CODING_AGENT_DIR"


INSTALL = (
    "set -e\n"
    + _ENSURE_UV
    + r"""
prefix="$AGENT_PRIME_AGENT_DIR/$PRIME_AGENT_COMMIT"
rm -f "$prefix/.ready"
if [ ! -x "$prefix/bin/prime-agent" ]; then
    case "$(uname -s)-$(uname -m)" in
        Linux-x86_64) platform=linux-x64; sha="$PRIME_AGENT_SHA_LINUX_X64" ;;
        Linux-aarch64|Linux-arm64) platform=linux-arm64; sha="$PRIME_AGENT_SHA_LINUX_ARM64" ;;
        Darwin-x86_64) platform=darwin-x64; sha="$PRIME_AGENT_SHA_DARWIN_X64" ;;
        Darwin-arm64) platform=darwin-arm64; sha="$PRIME_AGENT_SHA_DARWIN_ARM64" ;;
        *) echo "unsupported prime-agent platform: $(uname -s)-$(uname -m)" >&2; exit 1 ;;
    esac
    command -v curl >/dev/null || { apt-get update -qq && apt-get install -y -qq curl ca-certificates; } || apk add --no-cache curl ca-certificates
    release_url="$AGENT_PRIME_AGENT_GITHUB_RELEASE_URL/v$PRIME_AGENT_RELEASE_VERSION"
    tarball="prime-agent-$PRIME_AGENT_RELEASE_VERSION-$platform.tar.gz"
    download_dir="$(mktemp -d "$AGENT_PRIME_AGENT_DIR/install.XXXXXX")"
    trap 'rm -rf "$download_dir"' EXIT
    curl -fsSL --retry 5 --retry-all-errors "$release_url/$tarball" -o "$download_dir/$tarball"
    printf '%s  %s\n' "$sha" "$tarball" > "$download_dir/SHA256SUMS"
    if command -v sha256sum >/dev/null; then
        (cd "$download_dir" && sha256sum -c SHA256SUMS)
    else
        (cd "$download_dir" && shasum -a 256 -c SHA256SUMS)
    fi
    mkdir "$download_dir/bin"
    tar -xzf "$download_dir/$tarball" -C "$download_dir/bin"
    [ "$("$download_dir/bin/prime-agent" --version)" = "$PRIME_AGENT_RELEASE_VERSION" ]
    mkdir -p "$prefix"
    mv "$download_dir/bin" "$prefix/bin"
fi
# Let the released binary validate the kernel cache and prepare its Python runtime.
"$prefix/bin/prime-agent" --prime-agent-bootstrap
# Bootstrap installs only the runtime; sessions also import the bundled Python skills.
set --
for pyproject in "$prefix/bin/skills/"*/pyproject.toml; do
    set -- "$@" --editable "${pyproject%/pyproject.toml}"
done
uv pip install --python "$PRIME_AGENT_KERNEL_VENV/bin/python" "$@"
touch "$prefix/.ready"
"""
)


class PrimeAgentHarnessConfig(HarnessConfig):
    version: PrimeAgentVersion = PRIME_AGENT_VERSION
    """Pinned Prime Agent stable release version to install."""
    commit: str | None = None
    """Release commit SHA (resolved automatically from `version` when omitted)."""

    @model_validator(mode="after")
    def _resolve_release(self):
        if "commit" in self.model_fields_set and self.commit is not None:
            matched = _COMMIT_TO_VERSION.get(self.commit)
            if matched is None:
                raise ValueError(
                    f"Unknown prime-agent commit {self.commit!r}; supported versions: {sorted(PRIME_AGENT_RELEASES)}"
                )
            if "version" in self.model_fields_set and self.version != matched:
                raise ValueError(
                    f"prime-agent version {self.version!r} does not match commit {self.commit!r} (expected {matched!r})"
                )
            self.version = matched  # type: ignore[assignment]
        self.commit = PRIME_AGENT_RELEASES[self.version][0]
        return self

    autonomous: bool = False
    """Enable Prime Agent's autonomous continuation loop."""
    rlm_max_depth: int | None = Field(None, ge=0)
    """Maximum subagent recursion depth written to `settings.json` (`rlmMaxDepth`; 0 disables subagents)."""
    subagent_effort: Literal["off", "low", "medium", "high"] | None = None
    """Subagent delegation effort passed via `--subagent-effort`."""
    context_window: int | None = Field(None, gt=0)
    """Optional `contextWindow` written to `models.json` to control auto-compaction trigger length."""
    compaction: dict[str, Any] | None = None
    """Compaction settings written to `settings.json` (`compaction`, e.g. `{"enabled": True, "reserveTokens": 16384}`)."""
    settings: dict[str, Any] = Field(default_factory=dict)
    """Extra `settings.json` entries merged beneath `rlm_max_depth` and `compaction`."""
    api: str | None = None
    """The API Prime Agent speaks to the model's provider, e.g. `openai-completions` for an
    OpenAI-compatible endpoint that serves only chat completions. Unset, Prime Agent picks the
    provider's native API (Responses for `openai`)."""
    dialect: Literal["auto"] = "auto"

    def resolved_settings(self) -> dict[str, Any]:
        merged = dict(self.settings)
        if self.rlm_max_depth is not None:
            merged["rlmMaxDepth"] = self.rlm_max_depth
        if self.compaction is not None:
            existing = merged.get("compaction")
            merged["compaction"] = (
                {**existing, **self.compaction}
                if isinstance(existing, dict)
                else dict(self.compaction)
            )
        return merged


class PrimeAgentHarness(ACPHarness[PrimeAgentHarnessConfig]):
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

    async def setup(self, runtime: Runtime) -> None:
        commit, shas = PRIME_AGENT_RELEASES[self.config.version]
        logger.debug(
            "Ensuring prime-agent %s (%s) is installed", self.config.version, commit
        )
        ready = f"{PRIME_AGENT_DIR}/{commit}/.ready"
        await ensure_installed(
            runtime,
            directory=PRIME_AGENT_DIR,
            # A finished install skips the script: its skills install resolves against
            # the package index on every run, which a runtime reused after its network
            # is restricted can no longer reach.
            ready=(
                f"[ -f {ready} ] && [ -x {self._bin()} ] "
                f"&& [ -x {self._kernel_venv()}/bin/python ]"
            ),
            install=INSTALL,
            env={
                **self.config.resolved_env,
                "AGENT_PRIME_AGENT_DIR": PRIME_AGENT_DIR,
                "AGENT_PRIME_AGENT_GITHUB_RELEASE_URL": GITHUB_RELEASE_URL,
                "PRIME_AGENT_COMMIT": commit,
                "PRIME_AGENT_RELEASE_VERSION": self.config.version,
                "PRIME_AGENT_SHA_LINUX_X64": shas["linux-x64"],
                "PRIME_AGENT_SHA_LINUX_ARM64": shas["linux-arm64"],
                "PRIME_AGENT_SHA_DARWIN_X64": shas["darwin-x64"],
                "PRIME_AGENT_SHA_DARWIN_ARM64": shas["darwin-arm64"],
                "PRIME_AGENT_KERNEL_VENV": self._kernel_venv(),
            },
            label=f"prime-agent-{self.config.version}",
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
        if self.config.disabled_tools:
            raise ValueError(
                "prime-agent has no per-tool disable flag; its model-facing tool "
                "surface is ipython"
            )

        root = self._root(trace)
        agent_dir = f"{root}/agent"
        skills_dir = f"{agent_dir}/skills"
        created = await runtime.run(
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
        await self.install_skills(runtime, skills_dir)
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
                            **(
                                {"contextWindow": self.config.context_window}
                                if self.config.context_window is not None
                                else {}
                            ),
                        }
                    ],
                }
            }
        }
        models_path = f"{agent_dir}/models.json"
        await runtime.write(models_path, json.dumps(models).encode())
        secured = await runtime.run(["chmod", "600", models_path], {})
        if secured.exit_code != 0:
            raise RuntimeError(
                f"prime-agent model config chmod failed: {secured.stderr.strip()[-500:]}"
            )

        agent_settings = dict(self.config.resolved_settings())
        if mcp_urls:
            mcp_headers = self.config.resolve_mcp_headers(mcp_urls)
            agent_settings["mcpServers"] = {
                name: {
                    "type": "http",
                    "url": url,
                    **(
                        {"headers": mcp_headers[name]}
                        if mcp_headers.get(name)
                        else {}
                    ),
                }
                for name, url in mcp_urls.items()
            }
        if agent_settings:
            await runtime.write(
                f"{agent_dir}/settings.json",
                json.dumps(agent_settings).encode(),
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
        if self.config.subagent_effort is not None:
            args += ["--subagent-effort", self.config.subagent_effort]
        for skill in self.config.skills:
            args += ["--skill", skill_destination(skill, skills_dir)]
        if system_prompt:
            # prime-agent reads a path argument as the file's contents when it
            # builds a session, so the file stays until cleanup.
            path = f"{agent_dir}/system-prompt.md"
            await runtime.write(path, system_prompt.encode())
            args += ["--append-system-prompt", path]
        if mcp_urls:
            # ACP servers need discovery guidance; importing the SDK shadows the REPL helper.
            args += [
                "--append-system-prompt",
                (
                    f"Connected MCP servers: {json.dumps(list(mcp_urls))}. "
                    "Use the pre-imported `mcp` helper in `ipython`, or `from rlm import mcp`. "
                    "Do not `import mcp`: that loads the unrelated SDK and overwrites the helper. "
                    "Discover tools with `print(await mcp.list_tools(server))`, then call them "
                    "with `print(await mcp.call_tool(server, tool, arguments))`."
                ),
            ]

        return ACPConfig(
            env=self._env(trace, secret),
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
        )

    async def cleanup(self, trace: Trace, runtime: Runtime) -> None:
        root = self._root(trace)
        await remove_dir(runtime, root, "prime-agent state")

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
            # Sessions use the installed interpreter without writing to the shared venv.
            "PRIME_AGENT_KERNEL_PYTHON": f"{self._kernel_venv()}/bin/python",
            "PRIME_AGENT_TELEMETRY": "0",
        }
