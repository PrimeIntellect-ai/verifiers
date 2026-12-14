"""The compacting harness: a context-rewrite loop.

Each compaction sends a fresh `[system, user]` — the task on the first turn, then only
the model's saved notes — so every compaction is its own branch. See `program.py` for
the turn protocol.
"""

import inspect
from pathlib import Path

from verifiers.v1.configs.harness import HarnessConfig
from verifiers.v1.harness import ExecutionEnv, Harness
from verifiers.v1.harnesses.utils import mcp
from verifiers.v1.harnesses.utils.launch import run_python_program
from verifiers.v1.runtimes import ProgramResult

PROGRAM_SOURCE = (
    inspect.getsource(mcp) + "\n" + Path(__file__).with_name("program.py").read_text()
)


class CompactingHarnessConfig(HarnessConfig):
    """A context-rewrite harness: it rebuilds its prompt from carried-over notes each
    compaction instead of appending, so the trajectory branches at every compaction."""


class CompactingHarness(Harness[CompactingHarnessConfig]):
    SUPPORTS_MCP = True
    EXECUTES_CODE = False

    async def launch(self, env: ExecutionEnv) -> ProgramResult:
        _, prompt = self.resolve_text_prompt(env.data)
        if prompt is None:
            raise ValueError("Compacting harness requires a string task prompt")
        process_env = {
            **self.config.resolved_env,
            "OPENAI_BASE_URL": env.endpoint,
            "OPENAI_API_KEY": env.secret,
            "OPENAI_MODEL": env.ctx.model,
        }
        return await run_python_program(
            env.harness,
            process_env,
            PROGRAM_SOURCE,
            {
                "prompt": prompt,
                "servers": self.config.mcp_servers(
                    env.mcp, timeout=self.config.tool_timeout
                ),
            },
        )
