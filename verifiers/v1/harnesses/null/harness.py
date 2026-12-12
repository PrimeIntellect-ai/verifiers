from typing import Literal

from verifiers.v1.configs.harness import HarnessConfig
from verifiers.v1.harnesses.utils.launch import (
    ChatHarness,
    CompactionConfig,
    compaction_args,
)


class NullHarnessConfig(HarnessConfig):
    dialect: Literal["chat_completions"] = "chat_completions"
    compaction: CompactionConfig | None = None
    """Context compaction, off by default. Set it (e.g. an empty `[compaction]` table for
    auto thresholds, or `summarize_at_tokens`) to summarize the conversation and continue
    instead of ending the run when the context window fills."""


class NullHarness(ChatHarness[NullHarnessConfig]):
    SUPPORTS_MEMORY_RESTORE = True
    EXECUTES_CODE = False

    def _chat_options(self) -> tuple[str | None, list[str]]:
        return None, compaction_args(self.config.compaction)
