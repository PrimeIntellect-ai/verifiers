"""Prompt framing and message formatting for `TeamHarness`."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from verifiers.v1.harnesses.team.bus import TeamMessage


def format_message(msg: TeamMessage) -> str:
    """Format one team message as an XML-tagged block matching Hydra's peer protocol."""
    scope = ' to="all"' if msg.to == "all" else ""
    return (
        f'<peer-message seq="{msg.seq}" from="{msg.sender}"{scope} '
        f'type="{msg.kind}">\n{msg.text}\n</peer-message>'
    )


def format_messages(messages: Sequence[TeamMessage]) -> str:
    """Render one or more team messages in sequence order."""
    return "\n\n".join(format_message(m) for m in messages)


def render_team_prompt(
    *,
    peer_id: str,
    peer_ids: Sequence[str],
    transcripts_dir: str | None = None,
    wake_idle_peers: bool = True,
    custom_prompt: str | None = None,
) -> str:
    """Build the peer-specific team instructions appended after the shared task prompt.

    Keeping this short block at the end lets all peers share the entire system/task prompt
    KV-cache prefix while giving each peer a clear role and coordination protocol.
    """
    if custom_prompt is not None:
        return custom_prompt.format(
            peer_id=peer_id,
            lead_id=peer_ids[0],
            peers=", ".join(peer_ids),
            size=len(peer_ids),
            transcripts_dir=transcripts_dir or "",
        )

    is_lead = peer_id == peer_ids[0]
    others = [p for p in peer_ids if p != peer_id]
    peer_list = ", ".join(peer_ids)
    others_list = ", ".join(others)

    role_lines = (
        [
            f"You are `{peer_id}` (the team lead and coordinator) in a team of {len(peer_ids)} peers: {peer_list}.",
            f"Your teammates are: {others_list}.",
            "Responsibilities as lead:",
            "- Quickly form a plan, divide independent work across teammates via `send_message`, and work in parallel yourself.",
            "- Actively steer teammates, deduplicate overlapping work, and ask teammates to review or verify critical results.",
            "- Only you produce the team's final deliverable and final response. When you finish without tool calls, the team run ends.",
        ]
        if is_lead
        else [
            f"You are `{peer_id}` (a teammate) in a team of {len(peer_ids)} peers: {peer_list}.",
            f"`{peer_ids[0]}` is the team lead and coordinator.",
            "Responsibilities as teammate:",
            f"- Coordinate with `{peer_ids[0]}` and your peers ({others_list}) via `send_message` and `wait_messages`.",
            f"- Start by calling `wait_messages` briefly if you need `{peer_ids[0]}`'s plan, or begin clearly non-overlapping exploration and share findings promptly.",
            "- Coordinate edits to shared workspace files so peers do not overwrite each other's changes; only `peer_0` writes the final deliverable unless explicitly asked.",
            (
                f"- When you finish an assignment, report concise findings and artifact paths to `{peer_ids[0]}` via `send_message` (or reply normally: your reply is delivered to `{peer_ids[0]}` and you will stay ready to be woken if more work arrives)."
                if wake_idle_peers
                else f"- When you finish an assignment, send your results to `{peer_ids[0]}` and call `wait_messages` for follow-up work; only emit a final reply once told to finish."
            ),
        ]
    )

    lines = [
        "## Team Coordination",
        *role_lines,
        "Messaging tools (MCP server `team`):",
        (
            "- `send_message(to, text)`: send a message to one peer (`peer_0`, `peer_1`, ...) or "
            '`"all"` (broadcast). Keep messages concise and self-contained; put large outputs in workspace files and share paths.'
        ),
        "- `wait_messages(timeout_s)`: wait for incoming peer messages (returns immediately if messages are already waiting or if all other peers are idle/done).",
        "- `read_messages(after, limit)`: read earlier messages on the shared team board from sequence number `after`.",
    ]
    if transcripts_dir:
        lines.append(
            f"- Peer transcripts: read-only JSONL logs of each peer's turns are mirrored in `{transcripts_dir}/<peer_id>.jsonl` so you can verify teammates' findings or tool outputs directly."
        )
    return "\n".join(lines)
