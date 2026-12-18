"""Harness-agnostic multi-agent `team` meta-harness (`id = "team"`).

Runs N concurrent peers (`peer_0` lead + `peer_1..peer_{N-1}` teammates) wrapping any
MCP-capable inner v1 harness inside one rollout, one runtime, and one multi-branch `Trace`:

- `harness.py`: `TeamHarnessConfig` and `TeamHarness` peer lifecycle, mixed team-size
  sampling, idle wake-on-DM, shared limits, causal DAG edge stamping, and `team_*` metrics.
- `bus.py`: `TeamBus` message router (DMs, broadcasts, silent `"board"` notes, quiescence
  unblock) and `TeamMCPServer` exposing `send_message`, `wait_messages`, and `read_messages`.
- `prompts.py`: peer role prompt framing and byte-bounded `<peer-message>` XML formatting.
"""

from verifiers.v1.harnesses.team.harness import TeamHarness, TeamHarnessConfig

__all__ = ["TeamHarness", "TeamHarnessConfig"]
