"""Run Hermes Agent against interception through its native ACP server."""

import hashlib
import json
from pathlib import Path
from typing import Literal

from verifiers.v1.acp import ACPConfig, ACPHarness
from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.harness import DialectName, HarnessConfig, PinnedVersion
from verifiers.v1.harnesses.utils.install import ensure_installed
from verifiers.v1.harnesses.utils.remote import native_remote_tools, native_tool_names
from verifiers.v1.harnesses.utils.replay import strip_text
from verifiers.v1.harnesses.utils.sandbox_tools import RemoteToolsSpec
from verifiers.v1.runtimes import Runtime
from verifiers.v1.runtimes.base import _ENSURE_UV
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace
from verifiers.v1.types import Message

PROGRAM_SOURCE = (Path(__file__).resolve().parent / "program.py").read_text()
HERMES_DIR = "/var/tmp/vf-hermes-agent-{version}-{digest}"
INSTALL = f"""
set -e
{_ENSURE_UV}
archive=$(mktemp)
trap 'rm -f "$archive"' EXIT
$(command -v python3 || command -v python) -c '
import shutil, sys, urllib.request
req = urllib.request.Request(sys.argv[1], headers={{"User-Agent": "verifiers"}})
with urllib.request.urlopen(req, timeout=90) as r, open(sys.argv[2], "wb") as f:
    shutil.copyfileobj(r, f)
' "https://codeload.github.com/NousResearch/hermes-agent/tar.gz/refs/tags/$AGENT_HERMES_VERSION" "$archive"
tar -xzf "$archive" --strip-components=1 -C "$AGENT_HERMES_DIR"
# Replay reasoning_content and reasoning_details (not the duplicated `reasoning` alias) on custom routes.
# Recheck: https://github.com/NousResearch/hermes-agent/blob/v0.23.2/agent/message_sanitization.py#L733
sed -i '/^_REASONING_CARRIER_ROUTES: tuple = (/a\\
    (frozenset({{RC, RD}}), frozenset({{"custom"}}), ()),' "$AGENT_HERMES_DIR/agent/message_sanitization.py"
grep -qF '(frozenset({{RC, RD}}), frozenset({{"custom"}}), ())' "$AGENT_HERMES_DIR/agent/message_sanitization.py"
# Interception relays to the configured upstream; keep Claude on native and other unmatched models on minimax (signed + invalidation).
# Recheck: https://github.com/NousResearch/hermes-agent/blob/v0.23.2/agent/anthropic_thinking_policy.py#L80-L91
sed -i 's/_is_claude_platform_endpoint(url)),/_is_claude_platform_endpoint(url) or (isinstance(model, str) and "claude" in model.lower())),/' "$AGENT_HERMES_DIR/agent/anthropic_thinking_policy.py"
sed -i 's/), "third_party")/), "minimax")/' "$AGENT_HERMES_DIR/agent/anthropic_thinking_policy.py"
grep -qF '"claude" in model.lower()' "$AGENT_HERMES_DIR/agent/anthropic_thinking_policy.py"
grep -qF '), "minimax")' "$AGENT_HERMES_DIR/agent/anthropic_thinking_policy.py"
# Preserve empty-string signatures (e.g. `signature: ""`) verbatim on Anthropic thinking replay without bypassing invalidation.
# Recheck: https://github.com/NousResearch/hermes-agent/blob/v0.23.2/agent/anthropic_message_convert.py#L301
# Recheck: https://github.com/NousResearch/hermes-agent/blob/v0.23.2/agent/anthropic_message_convert.py#L571
sed -i 's/if b.get("signature") else out/if isinstance(b.get("signature"), str) else out/' "$AGENT_HERMES_DIR/agent/anthropic_message_convert.py"
sed -i 's/signed = b.get("data") if is_redacted else b.get("signature")/signed = bool(b.get("data")) if is_redacted else isinstance(b.get("signature"), str)/' "$AGENT_HERMES_DIR/agent/anthropic_message_convert.py"
grep -qF 'if isinstance(b.get("signature"), str) else out' "$AGENT_HERMES_DIR/agent/anthropic_message_convert.py"
grep -qF 'signed = bool(b.get("data")) if is_redacted else isinstance(b.get("signature"), str)' "$AGENT_HERMES_DIR/agent/anthropic_message_convert.py"
# Replay tool-call ids verbatim: the upstream minted them and takes them back, and rewriting Kimi's `functions.<name>:<n>` ids forks the trace.
# Recheck: https://github.com/NousResearch/hermes-agent/blob/v0.23.2/agent/anthropic_message_convert.py#L117
sed -i 's/return (re\\.sub(r"\\[^a-zA-Z0-9_-]", "_", tool_id) if tool_id else "") or "tool_0"/return tool_id or "tool_0"/' "$AGENT_HERMES_DIR/agent/anthropic_message_convert.py"
grep -qF 'return tool_id or "tool_0"' "$AGENT_HERMES_DIR/agent/anthropic_message_convert.py"
uv sync --project "$AGENT_HERMES_DIR" --python 3.14 --locked --no-dev --extra acp --extra mcp --extra anthropic
touch "$AGENT_HERMES_DIR/.ready"
"""
INSTALL_DIGEST = hashlib.sha256(INSTALL.encode()).hexdigest()[:12]


class HermesAgentHarnessConfig(HarnessConfig):
    version: PinnedVersion = "v0.23.2"
    """Hermes Agent Git release tag to install, pinned for reproducibility."""
    use_bundled_skill: bool = False
    """Enable optional bundled skills; Hermes always includes its own operating manual."""
    # Over Responses it replays an earlier turn without its reasoning.
    dialect: Literal["chat_completions", "anthropic_messages", "auto"] = "auto"
    """`auto` lets Hermes pick the transport from the model name on eval clients, and
    chat completions on others."""


class HermesAgentHarness(ACPHarness[HermesAgentHarnessConfig]):
    HARNESS_TARGET = "hermes-agent"
    APPENDS_SYSTEM_PROMPT = True
    SUPPORTS_MCP = True
    SUPPORTS_SKILLS = True
    SUPPORTS_TOOL_INTERCEPTION = True

    async def remote_tools(self, runtime: Runtime, data: TaskData) -> RemoteToolsSpec:
        return native_remote_tools(runtime, "hermes_agent", self.config.disabled_tools)

    # Hermes strips stored assistant text and pads missing reasoning with " " on
    # routes requiring reasoning replay. Recheck on version bumps:
    # https://github.com/NousResearch/hermes-agent/blob/v0.23.2/agent/chat_completion_helpers.py#L1563
    # https://github.com/NousResearch/hermes-agent/blob/v0.23.2/agent/message_sanitization.py#L1007
    def replay_view(self, message: Message, dialect: DialectName | None) -> Message:
        return strip_text(message)

    async def setup(self, runtime: Runtime) -> None:
        # Hermes needs its source-tree assets and supports editable installs only.
        directory = HERMES_DIR.format(
            version=self.config.version, digest=INSTALL_DIGEST
        )
        await ensure_installed(
            runtime,
            directory=directory,
            ready=f"test -f {directory}/.ready",
            install=INSTALL,
            env={
                **self.config.resolved_env,
                "AGENT_HERMES_DIR": directory,
                "AGENT_HERMES_VERSION": self.config.version,
            },
            label="Hermes Agent",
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
        tool_interception_url: str | None = None,
    ) -> ACPConfig:
        if self.config.disabled_tools:
            raise ValueError("Hermes Agent ACP does not support disabling tools")

        home = f"/tmp/vf-hermes/{trace.id}"
        # Keep interception routing separate from vendor names that Hermes may resolve
        # to built-in cloud providers instead of the configured endpoint.
        model = {
            "provider": "openai",
            "default": ctx.model,
            **(
                {"max_tokens": ctx.sampling.max_tokens}
                if ctx.sampling.max_tokens is not None
                else {}
            ),
        }
        provider = {
            "api": endpoint,
            "api_key": secret,
            "discover_models": False,
        }
        if self.config.dialect != "auto":
            provider["transport"] = self.config.dialect
        elif ctx.client.type == "eval":
            provider["transport"] = "${HERMES_INTERCEPT_TRANSPORT}"
        mcp_headers = self.config.resolve_mcp_headers(mcp_urls)
        config = {
            "model": model,
            # The ACP client already approves tool requests. Avoid routing Hermes'
            # redundant smart-approval model calls through interception as turns.
            "approvals": {"mode": "off"},
            # Session titles are UI metadata, not part of the agent conversation.
            "auxiliary": {"title_generation": {"enabled": False}},
            # Keep MCP and built-in tools eager on the wire so sampled tool names
            # match the execution gate directly instead of wrapping in `tool_call`.
            "tools": {"tool_search": {"enabled": "off"}},
            "providers": {"openai": provider},
            # The gateway owns MCP connections and snapshots tools before the first turn.
            "mcp_discovery_timeout": self.config.tool_timeout,
            "mcp_servers": {
                name: {
                    "url": url,
                    "headers": mcp_headers.get(name, {}),
                    "timeout": self.config.tool_timeout,
                }
                for name, url in mcp_urls.items()
            },
        }
        await runtime.write(f"{home}/config.yaml", json.dumps(config).encode())
        if not self.config.use_bundled_skill:
            await runtime.write(f"{home}/.no-bundled-skills", b"")
        await self.install_skills(runtime, f"{home}/skills")

        env = {
            **self.config.resolved_env,
            "HERMES_HOME": home,
            "HERMES_INFERENCE_MODEL": ctx.model,
        }
        if tool_interception_url is not None:
            env["VF_TOOL_GATE_URL"] = tool_interception_url
            env["VF_TOOL_GATE_SECRET"] = secret
            env["VF_NATIVE_TOOLS"] = json.dumps(
                sorted(native_tool_names("hermes_agent"))
            )
        system_prompt, prompt = self.resolve_prompt(data)
        return ACPConfig(
            env=env,
            command=[
                f"{HERMES_DIR.format(version=self.config.version, digest=INSTALL_DIGEST)}/.venv/bin/python",
                "-P",  # Keep task files from shadowing installed Hermes modules.
                "-c",
                PROGRAM_SOURCE,
            ],
            prompt=prompt,
            system_prompt=system_prompt,
            mcp_urls={},
        )
