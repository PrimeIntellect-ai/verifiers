import fnmatch
from typing import Literal

from verifiers.v1.configs.harness import HarnessConfig
from verifiers.v1.harnesses.utils.launch import ChatHarness, CompactionConfig
from verifiers.v1.harnesses.utils.remote_shell import WorkspaceShellTools
from verifiers.v1.runtimes.execution import ExecutionConnection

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

    @property
    def needs_workspace_fs(self) -> bool:
        return self.config.edit and not any(
            fnmatch.fnmatchcase("edit", pattern)
            for pattern in self.config.disabled_tools or ()
        )

    def remote_tools(self, connection: ExecutionConnection) -> WorkspaceShellTools:
        return WorkspaceShellTools(
            connection.runtime, "bash", tuple(self.config.disabled_tools or ())
        )

    def _launch_system_prompt(self, system: str | None) -> str:
        preamble = BASH_SYSTEM_PROMPT
        if self.needs_workspace_fs:
            preamble = f"{preamble} {EDIT_SYSTEM_PROMPT}"
        return "\n\n".join(p for p in (preamble, system) if p)

    def _chat_options(self):
        tools = ["bash", "edit"] if self.needs_workspace_fs else ["bash"]
        return None, tools, self.config.compaction
