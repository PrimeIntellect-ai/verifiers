"""Run Google Antigravity CLI's native ACP server (`agy acp`) against interception."""

import json
import re
import shlex
from pathlib import Path
from typing import Literal

from verifiers.v1.acp import ACPConfig, ACPHarness, ACPTurn, JsonObject
from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.harness import DialectName, HarnessConfig, PinnedVersion
from verifiers.v1.errors import HarnessError, InterceptionError
from verifiers.v1.harnesses.utils.install import RELEASE, ensure_installed, remove_dir
from verifiers.v1.harnesses.utils.replay import drop_blank_text
from verifiers.v1.runtimes import Runtime
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace
from verifiers.v1.types import AssistantMessage, Message, ToolCall
from verifiers.v1.utils.logging import get_logger

logger = get_logger(__name__)

ANTIGRAVITY_DIR = "/var/tmp/vf-antigravity"
ANTIGRAVITY_RELEASE = "1.6.2-4793453788397568"
RELEASE_BASE_URL = "https://storage.googleapis.com/antigravity-public/antigravity-cli"
# Gateway model IDs matching Antigravity's built-in Gemini family receive a 1M-token
# context window and 65536 max output tokens; unrecognized IDs fall back to a small
# context window and a 4096-token output cap. Interception rewrites the wire model
# to `ctx.model`, so non-Gemini models still reach their configured upstream target.
GATEWAY_FAMILY_FALLBACK_MODEL = "gemini-4-neon"
# `agy acp` spawns a background title-generation call on the first turn using the
# FLASH_LITE tier (`ResolveUtilityModel`). Pointing that tier at a `gemini-api://`
# custom model URL while clearing `GEMINI_API_KEY`/`GOOGLE_API_KEY` makes the Go
# Gemini client fail locally before any HTTP request is issued, keeping auxiliary
# title traffic out of the interception trace. Built-in `search_web` also resolves
# its model ID from this tier (`web_search_model_ids`), but routes through the
# gateway (`GenerateContentFromGateway`), where interception matches the request
# and rewrites the wire model to `ctx.model`.
DISABLED_UTILITY_MODEL = "gemini-api://127.0.0.1:1/models/disabled"
TRANSPORT_ERROR_MARKER = "⚠ There was a network issue connecting to the server"

HERE = Path(__file__).resolve().parent
GATE_HOOK = (HERE / "gate.py").read_text()

INSTALL = (
    RELEASE
    + r"""
set -e
prefix="$AGENT_AGY_DIR/$AGENT_AGY_RELEASE"
rm -f "$prefix/.ready"
if [ ! -x "$prefix/bin/agy" ]; then
    case "$(uname -s)" in
        Darwin) os=darwin ;;
        Linux) os=linux ;;
        *) echo "unsupported antigravity platform: $(uname -s)" >&2; exit 1 ;;
    esac
    case "$(uname -m)" in
        x86_64|amd64) arch=amd64 ;;
        arm64|aarch64) arch=arm64 ;;
        *) echo "unsupported antigravity arch: $(uname -m)" >&2; exit 1 ;;
    esac
    musl=
    if [ "$os" = linux ]; then
        if [ -f /lib/libc.musl-x86_64.so.1 ] || [ -f /lib/libc.musl-aarch64.so.1 ] || ldd /bin/ls 2>&1 | grep -q musl; then
            musl=_musl
        fi
    fi
    case "${os}_${arch}${musl}" in
        linux_amd64)
            relpath="linux-x64/cli_linux_x64.tar.gz"
            sha="12aa870b1774d590c5ab26fb688b8b7b660aa18d2bdb8682b52c8a1ca9a0d553c5ca4410ab28974e16a1a98b987b81e5526a337210dc9d0d94703a753390a7f0"
            ;;
        linux_arm64)
            relpath="linux-arm/cli_linux_arm64.tar.gz"
            sha="659275ca323c8c7925179032e7cf364cb7574a6e400dfb7a7e470fd6e87185ca26a7f2ca46061497e743632676ebff918f1e37ac87793326eceb101086cc851a"
            ;;
        linux_amd64_musl)
            relpath="linux-x64-musl/cli_linux_x64_musl.tar.gz"
            sha="aab962bedc63d73d1cdee29cab8c00763e21e59a8eeb1a355a07bd8f614b07d01f2b244a1fe3167eced63f527c01b2b615918f86cc5af19aced3c662a1436bb7"
            ;;
        linux_arm64_musl)
            relpath="linux-arm-musl/cli_linux_arm64_musl.tar.gz"
            sha="a05c4bdaab114cb349b2e689d26726c1fa3e29f7dd9c9ab0ee2943bb8187b66ad03dbf9420acf3fdc7ceea757f2d68fcc4d460e4a37073c0a9dc7853e791c6b6"
            ;;
        darwin_amd64)
            relpath="darwin-x64/cli_mac_x64.tar.gz"
            sha="3b950cbb1a6a29add1edf4c13842f029c9a8cf6878b232e374de1395198194bb4fc4b724e800ba14d2f7a911facc963ee2e6d8b7b9b4d450adbf852375adafee"
            ;;
        darwin_arm64)
            relpath="darwin-arm/cli_mac_arm64.tar.gz"
            sha="391e2da0c8c346da3fc2d4e8e72ce2c93d502a6782ad1d4cce3cf96e12dfd82dd6e0440cd1c5abb02c6ccf955f60d63ffd29fdaad64ffada451ebd3c566cefb8"
            ;;
        *) echo "unsupported antigravity platform: ${os}_${arch}${musl}" >&2; exit 1 ;;
    esac
    download_release "$AGENT_AGY_DIR" agy.tar.gz --retry-all-errors "$AGENT_AGY_RELEASE_BASE/$AGENT_AGY_RELEASE/$relpath"
    if [ "$AGENT_AGY_RELEASE" = "$AGENT_AGY_DEFAULT_RELEASE" ]; then
        verify_release 512 "$sha" >/dev/null
    fi
    mkdir -p "$download_dir/bin"
    tar -xzf "$download" -C "$download_dir/bin" antigravity
    mv "$download_dir/bin/antigravity" "$download_dir/bin/agy"
    chmod +x "$download_dir/bin/agy"
    mkdir -p "$prefix"
    mv "$download_dir/bin" "$prefix/bin"
fi
touch "$prefix/.ready"
"""
)


class AntigravityHarnessConfig(HarnessConfig):
    version: PinnedVersion = ANTIGRAVITY_RELEASE
    """Antigravity CLI release (`<version>-<build>`) to install, pinned for reproducibility."""
    dialect: Literal["gemini_generate_content", "chat_completions"] = "chat_completions"
    """Wire protocol for Antigravity Enterprise Gateway mode (`genai` or `openai`)."""
    web_search: bool = True
    """Allow Antigravity's built-in `search_web` tool. On by default; set `False` to
    deny `search_web` via a `PreToolUse` hook (e.g. for providers without grounded web
    search or rollouts that should not make auxiliary search model calls)."""
    openrouter_search_engine: Literal["native", "auto"] | None = None
    """Opt into OpenRouter's billable web search for `search_web` over Chat Completions.
    Use `native` to request Google Search on Gemini, or `auto` for OpenRouter's default."""

    def apply_search_tool(self, body: dict) -> None:
        # agy sends search_web as a non-streaming call on the utility tier. The
        # main agent has its own tools and title generation never hits the gateway.
        if (
            self.openrouter_search_engine is not None
            and self.web_search
            and "search_web" not in (self.disabled_tools or [])
            and body.get("model") == DISABLED_UTILITY_MODEL
            and not body.get("stream")
            and not body.get("tools")
        ):
            body.pop("stream_options", None)
            body["tools"] = [
                {
                    "type": "openrouter:web_search",
                    "parameters": {"engine": self.openrouter_search_engine},
                }
            ]


class AntigravityHarness(ACPHarness[AntigravityHarnessConfig]):
    APPENDS_SYSTEM_PROMPT = True
    SUPPORTS_MCP = True
    SUPPORTS_SKILLS = True
    SUPPORTS_TOOL_INTERCEPTION = True

    def replay_view(self, message: Message, dialect: DialectName | None) -> Message:
        message = drop_blank_text(message)
        if dialect != "gemini_generate_content":
            return message
        return _normalize_gemini_replay(message)

    def acp_turn_result(self, trace: Trace, result: ACPTurn) -> None:
        # `agy acp` reports model/transport failures as a `⚠ ...` assistant message with
        # `stopReason: end_turn` instead of a JSON-RPC error. Surface them so rollouts
        # record the underlying error and retry rather than succeeding silently.
        if trace.stop_condition is not None:
            return
        if trace.calls and trace.calls[-1].error is not None:
            raise RuntimeError(
                f"Antigravity turn ended after model error: {trace.calls[-1].error}"
            )
        if TRANSPORT_ERROR_MARKER in result.reply:
            raise InterceptionError(result.reply.strip())

    async def setup(self, runtime: Runtime) -> None:
        logger.debug("Ensuring Antigravity CLI %s is installed", self.config.version)
        ready = f"{ANTIGRAVITY_DIR}/{self.config.version}/.ready"
        await ensure_installed(
            runtime,
            directory=ANTIGRAVITY_DIR,
            ready=f"[ -f {ready} ] && [ -x {self._bin()} ]",
            install=INSTALL,
            env={
                **self.config.resolved_env,
                "AGENT_AGY_DIR": ANTIGRAVITY_DIR,
                "AGENT_AGY_RELEASE": self.config.version,
                "AGENT_AGY_DEFAULT_RELEASE": ANTIGRAVITY_RELEASE,
                "AGENT_AGY_RELEASE_BASE": RELEASE_BASE_URL,
            },
            label="Antigravity CLI",
        )
        await runtime.prepare_uv_script(
            GATE_HOOK, {**self.config.resolved_env, "UV_FROZEN": "false"}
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
        system_prompt, prompt = self.resolve_prompt(data)
        state_dir = self.state_dir(trace)
        gemini_dir = f"{state_dir}/gemini"
        app_data_dir = f"{gemini_dir}/antigravity-cli"
        config_dir = f"{gemini_dir}/config"
        await self.install_skills(runtime, f"{config_dir}/skills")

        pwd = await runtime.run(["pwd", "-P"], {})
        workspace = pwd.stdout.strip() if pwd.exit_code == 0 else ""
        settings = {
            "toolPermission": "always-proceed",
            "artifactReviewPolicy": "always-proceed",
            "allowNonWorkspaceAccess": True,
            "showFeedbackSurvey": False,
            "showTips": False,
            "notifications": False,
            **({"trustedWorkspaces": [workspace]} if workspace else {}),
        }
        await runtime.write(
            f"{app_data_dir}/settings.json", json.dumps(settings).encode()
        )

        disabled = list(self.config.disabled_tools or [])
        if not self.config.web_search and "search_web" not in disabled:
            disabled.append("search_web")

        hooks: dict[str, object] = {}
        if disabled:
            pattern = "^(" + "|".join(re.escape(t) for t in disabled) + ")$"
            deny_cmd = "printf '%s\\n' " + shlex.quote(
                json.dumps(
                    {
                        "decision": "deny",
                        "reason": "Disabled by the current configuration.",
                    }
                )
            )
            hooks["vf-disabled-tools"] = {
                "PreToolUse": [
                    {
                        "matcher": pattern,
                        "hooks": [
                            {"type": "command", "command": deny_cmd, "timeout": 10}
                        ],
                    }
                ]
            }
        await runtime.write(f"{config_dir}/hooks.json", json.dumps(hooks).encode())

        wire_protocol = {
            "gemini_generate_content": "genai",
            "chat_completions": "openai",
        }[self.config.dialect]
        gateway_model = (
            ctx.model
            if "gemini" in ctx.model.lower()
            else GATEWAY_FAMILY_FALLBACK_MODEL
        )
        env = {
            **self.config.resolved_env,
            "AGY_CLI_DISABLE_AUTO_UPDATE": "1",
            "AGY_LLM_GATEWAY_URL": endpoint.removesuffix("/v1"),
            "AGY_LLM_GATEWAY_API_KEY": secret,
            "AGY_LLM_GATEWAY_WIRE_PROTOCOL": wire_protocol,
            "AGY_LLM_GATEWAY_MODELS": gateway_model,
            "AGY_LLM_GATEWAY_TIER_FLASH_LITE": DISABLED_UTILITY_MODEL,
            "GEMINI_API_KEY": "",
            "GOOGLE_API_KEY": "",
            "VF_AGY_STATE_DIR": state_dir,
        }
        antigravity_meta: JsonObject = {}
        if system_prompt:
            antigravity_meta["systemPrompt"] = {"append": system_prompt}
        if mcp_urls:
            # Since 1.5.26 `agy acp` hides client MCP tools behind `call_mcp_tool`
            # unless their server is listed here; advertise task tools directly.
            antigravity_meta["eagerMcpServers"] = list(mcp_urls)
        session_meta: JsonObject | None = (
            {"antigravity": antigravity_meta} if antigravity_meta else None
        )
        return ACPConfig(
            env=env,
            command=[
                self._bin(),
                "acp",
                "--disable-telemetry",
                "--dangerously-skip-permissions",
                "--gemini-dir",
                gemini_dir,
                "--app-data-dir",
                "antigravity-cli",
            ],
            prompt=prompt,
            session_meta=session_meta,
        )

    async def gate_tools(
        self, config: ACPConfig, runtime: Runtime, url: str, secret: str
    ) -> None:
        state_dir = config.env["VF_AGY_STATE_DIR"]
        gemini_dir = f"{state_dir}/gemini"
        hooks_path = f"{gemini_dir}/config/hooks.json"
        python, script = await runtime.prepare_uv_script(
            GATE_HOOK,
            {**self.config.resolved_env, "UV_FROZEN": "false"},
            activate=False,
        )
        # agy starts a fresh hook for every call. Resolve uv's symlink inside the
        # runtime now so pruning the cache mid-rollout can't break this stdlib-only hook.
        base = await runtime.run(
            [
                python,
                "-IS",
                "-c",
                "import os, sys; print(os.path.realpath(sys.executable))",
            ],
            {},
        )
        if base.exit_code or not base.stdout.strip():
            raise HarnessError(
                f"Cannot resolve Antigravity tool gate Python: {base.stderr.strip()}"
            )
        gate_program = [base.stdout.strip(), "-IS", script]
        config.env["VF_AGY_GATE_URL"] = url
        config.env["VF_AGY_GATE_SECRET"] = secret
        existing = await runtime.read(hooks_path)
        hooks = json.loads(existing.decode()) if existing else {}
        hooks["vf-tool-gate"] = {
            "PreToolUse": [
                {
                    "matcher": "*",
                    "hooks": [
                        {
                            "type": "command",
                            "command": shlex.join(gate_program),
                            "timeout": 120,
                        }
                    ],
                }
            ]
        }
        await runtime.write(hooks_path, json.dumps(hooks).encode())

    async def cleanup(self, trace: Trace, runtime: Runtime) -> None:
        await remove_dir(runtime, self.state_dir(trace), "Antigravity state")

    def _bin(self) -> str:
        return f"{ANTIGRAVITY_DIR}/{self.config.version}/bin/agy"

    @staticmethod
    def state_dir(trace: Trace) -> str:
        return f"/tmp/vf-antigravity-{trace.id}"


def _normalize_gemini_replay(message: Message) -> Message:
    """Normalize `agy` 1.5.23's Gemini `generateContent` replay quirks so sampled
    and replayed turns hash to the same node in the trace graph:

    - `agy` drops `functionCall.id` on replay (which `GeminiGenerateContentDialect`
      then synthesizes as `<name>_<index>`).
    - `agy` omits `thought: true` summary text parts when replaying a turn, keeping
      only the opaque `thoughtSignature` on the action/text part.
    """
    if not isinstance(message, AssistantMessage):
        return message

    update: dict[str, object] = {}
    if message.reasoning_content is not None:
        update["reasoning_content"] = None
    if message.tool_calls:
        update["tool_calls"] = [
            ToolCall(
                id="",
                type=tc.type,
                name=tc.name,
                namespace=tc.namespace,
                arguments=tc.arguments,
            )
            for tc in message.tool_calls
        ]
    if message.provider_state:
        normalized_state: list[dict] = []
        for item in message.provider_state:
            if item.get("thought"):
                continue
            fn_key = (
                "functionCall"
                if isinstance(item.get("functionCall"), dict)
                else "function_call"
                if isinstance(item.get("function_call"), dict)
                else None
            )
            if fn_key is not None and "id" in item[fn_key]:
                fn_copy = {k: v for k, v in item[fn_key].items() if k != "id"}
                normalized_state.append({**item, fn_key: fn_copy})
            else:
                normalized_state.append(item)
        update["provider_state"] = normalized_state or None
    return message.model_copy(update=update) if update else message
