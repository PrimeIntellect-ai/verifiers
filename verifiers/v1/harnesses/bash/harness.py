from typing import Literal

from verifiers.v1.configs.harness import HarnessConfig
from verifiers.v1.harnesses.utils.launch import (
    ChatHarness,
    CompactionConfig,
    compaction_args,
)
from verifiers.v1.harnesses.utils.remote_shell import WorkspaceShellTools
from verifiers.v1.runtimes import Runtime
from verifiers.v1.task import TaskData

# Frames the model as a coding agent and names its tools (a pure-text chat loop gets no
# harness-injected prompt). The edit clause is appended only when enabled.
BASH_SYSTEM_PROMPT = (
    "You are a coding agent. You have access to a bash tool for running shell commands."
)
EDIT_SYSTEM_PROMPT = (
    "You also have an edit tool for single-occurrence string replacement in a file."
)


class BashHarnessConfig(HarnessConfig):
    dialect: Literal["chat_completions"] = "chat_completions"
    edit: bool = True
    """Offer the workspace `edit` tool (single-occurrence string replacement in a file) alongside
    `bash`. On by default; set `--env.agent.harness.edit false` for a bash-only agent."""

    compaction: CompactionConfig | None = CompactionConfig()
    """Context compaction. Auto-compaction by default; set `summarize_at_tokens`
    for a fixed threshold, and `null` (`"None"` in TOML) to disable it."""


class BashHarness(ChatHarness[BashHarnessConfig]):
    SUPPORTS_MEMORY_RESTORE = True

    async def remote_tools(
        self, runtime: Runtime, data: TaskData
    ) -> WorkspaceShellTools:
        tools = WorkspaceShellTools(
            runtime, "bash", tuple(self.config.disabled_tools or ())
        )
        if self.config.edit:
            tools.native_tools |= {"edit"}
        return tools

    def _chat_options(self) -> tuple[str | None, list[str]]:
        args = ["--bash", *compaction_args(self.config.compaction)]
        if self.config.edit:
            return f"{BASH_SYSTEM_PROMPT} {EDIT_SYSTEM_PROMPT}", [*args, "--edit"]
        return BASH_SYSTEM_PROMPT, args
