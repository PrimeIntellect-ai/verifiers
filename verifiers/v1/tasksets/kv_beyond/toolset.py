"""Read-once MCP toolset (`beyond_*`) for `kv-beyond` single-agent archetypes."""

from __future__ import annotations

import json
from typing import Any

import verifiers.v1 as vf
from pydantic import Field

from verifiers.v1.tasksets.kv_beyond.generator import parse_json_answer


class BeyondState(vf.State):
    cursor: int = 0
    total_items: int = 0
    query_served: bool = False
    query_turn_idx: int = 0
    total_query_turns: int = 0
    payload_served: bool = False
    submitted_answers: dict[str, Any] = Field(default_factory=dict)
    turns_submitted: int = 0


class BeyondToolsetConfig(vf.ToolsetConfig):
    pass


class BeyondToolset(vf.Toolset[BeyondToolsetConfig, BeyondState]):
    """Read-once forward-only MCP toolset for `kv-beyond` tasks.

    Exposes:
      - `beyond_next_item()`: serves the next dossier/batch/frame, then the query (Turn 1).
      - `beyond_submit_turn(answers_json)`: records answers for multi-turn steering queries and
        delivers the next query turn (never re-serves context).
      - `beyond_fetch_payload()`: delivers the ~4.5k-token final cross-reference ledger for
        `probe_bulk_triage` after the delayed query has been served.
      - `beyond_status()`: returns progress counters without re-sending any content.
    """

    TOOL_PREFIX = "beyond"

    async def setup_task(self, task: Any) -> None:
        self._items: list[dict[str, Any]] = list(task.items)
        self._query_turns: list[dict[str, Any]] = list(task.query_turns)
        self._final_payload: str | None = task.final_payload
        self._archetype: str = str(task.archetype)

    @vf.tool
    def next_item(self) -> str:
        """Advance the read-once feed and return the next context item, or the query once all items are read."""
        items = getattr(self, "_items", [])
        q_turns = getattr(self, "_query_turns", [])
        self.state.total_items = len(items)
        self.state.total_query_turns = len(q_turns)

        idx = int(self.state.cursor)
        if idx < len(items):
            self.state.cursor = idx + 1
            return str(items[idx]["body"])

        # All context items have been delivered -> serve Query Turn 1 once
        if not self.state.query_served and q_turns:
            self.state.query_served = True
            self.state.query_turn_idx = 0
            return str(q_turns[0]["prompt"])

        return json.dumps(
            {
                "eof": True,
                "items_read": int(self.state.cursor),
                "total_items": len(items),
                "query_served": bool(self.state.query_served),
                "turns_submitted": int(self.state.turns_submitted),
                "total_query_turns": len(q_turns),
                "message": "No further stream items. Use `beyond_submit_turn`, `beyond_fetch_payload`, or emit your final `<answer>...</answer>`.",
            }
        )

    @vf.tool
    def submit_turn(self, answers_json: str) -> str:
        """Submit JSON answers for the current query turn and receive the next query turn (multi-turn tasks)."""
        q_turns = getattr(self, "_query_turns", [])
        if not self.state.query_served:
            return json.dumps({"error": "Load all context items and read Query Turn 1 via `beyond_next_item()` first."})

        cur = int(self.state.query_turn_idx)
        if cur >= len(q_turns):
            return json.dumps(
                {
                    "done": True,
                    "turns_submitted": int(self.state.turns_submitted),
                    "message": "All query turns already submitted. Emit `<answer>{\"status\": \"complete\"}</answer>`.",
                }
            )

        parsed = parse_json_answer(str(answers_json or ""))
        merged = dict(self.state.submitted_answers)
        merged.update(parsed)
        self.state.submitted_answers = merged
        self.state.turns_submitted = int(self.state.turns_submitted) + 1
        next_idx = cur + 1
        self.state.query_turn_idx = next_idx

        if next_idx < len(q_turns):
            return (
                f"[Recorded Turn {cur + 1} answers ({len(parsed)} keys).]\n\n"
                + str(q_turns[next_idx]["prompt"])
            )

        return json.dumps(
            {
                "done": True,
                "turns_submitted": int(self.state.turns_submitted),
                "total_query_turns": len(q_turns),
                "message": "All query turns recorded. Emit `<answer>{\"status\": \"complete\"}</answer>`.",
            }
        )

    @vf.tool
    def fetch_payload(self) -> str:
        """Fetch the final cross-reference verification payload (only available after reading the delayed query)."""
        payload = getattr(self, "_final_payload", None)
        if not payload:
            return json.dumps({"error": "This task has no final payload."})
        if not self.state.query_served:
            return json.dumps({"error": "Read all archive batches and the delayed query via `beyond_next_item()` first."})
        if self.state.payload_served:
            return json.dumps({"error": "Final payload is read-once and has already been delivered."})
        self.state.payload_served = True
        return str(payload)

    @vf.tool
    def status(self) -> str:
        """Return progress counters without re-sending any previous content."""
        return json.dumps(
            {
                "archetype": getattr(self, "_archetype", ""),
                "items_read": int(self.state.cursor),
                "total_items": len(getattr(self, "_items", [])),
                "query_served": bool(self.state.query_served),
                "turns_submitted": int(self.state.turns_submitted),
                "total_query_turns": len(getattr(self, "_query_turns", [])),
                "payload_served": bool(self.state.payload_served),
            }
        )


__all__ = ["BeyondState", "BeyondToolset", "BeyondToolsetConfig"]


if __name__ == "__main__":
    BeyondToolset.run()
