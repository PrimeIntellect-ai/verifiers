"""Harness-agnostic symmetric peer-to-peer `team` meta-harness (`id = "team"`).

Runs N concurrent symmetric peers (`peer_0 .. peer_{N-1}`) wrapping any MCP-capable
inner v1 harness inside one rollout, one runtime, and one multi-branch `Trace`:

- `harness.py`: `TeamHarnessConfig` and `TeamHarness` symmetric peer lifecycle, quiescence
  termination, idle wake-on-DM, shared limits, causal DAG edge stamping, and `team_*` metrics.
- `bus.py`: `TeamBus` message router (DMs, broadcasts, silent `"board"` notes, `references`
  and `supersedes` invalidation, deterministic lazy resource leases) and `TeamMCPServer`.
- `workspace.py`: `TeamWorkspaceManager` generalized workspace isolation (`shared` vs
  `isolated` git worktree / hash-tracked snapshot with serialized `publish_workspace`).
- `prompts.py`: symmetric peer prompt framing and byte-bounded `<peer-message>` XML formatting.
"""

from verifiers.v1.harnesses.team.harness import TeamHarness, TeamHarnessConfig

__all__ = ["TeamHarness", "TeamHarnessConfig"]
