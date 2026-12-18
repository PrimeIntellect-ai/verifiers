"""Prompt framing and message formatting for `TeamHarness`."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from verifiers.v1.harnesses.team.bus import TeamMessage


def format_message(
    msg: TeamMessage,
    *,
    max_chars: int | None = None,
    offset_chars: int = 0,
) -> str:
    """Format one team message as an XML-tagged block, optionally sliced/preview-bounded."""
    scope = f' to="{msg.to}"' if msg.to in ("all", "board") else ""
    total = len(msg.text)
    start = max(0, min(int(offset_chars), total))
    body = msg.text[start:]
    suffix = ""
    if max_chars is not None and len(body) > max_chars:
        end = start + max_chars
        body = body[:max_chars]
        suffix = (
            f"\n[truncated: showing chars {start}..{end} of {total}; "
            f"call read_messages(after={msg.seq - 1}, limit=1, offset_chars={end}) for more]"
        )
    return (
        f'<peer-message seq="{msg.seq}" from="{msg.sender}"{scope} '
        f'type="{msg.kind}">\n{body}{suffix}\n</peer-message>'
    )


def format_messages(messages: Sequence[TeamMessage]) -> str:
    """Render one or more team messages in sequence order."""
    return "\n\n".join(format_message(m) for m in messages)


def _fit_single_message(
    msg: TeamMessage,
    *,
    max_bytes: int,
    preview_chars: int | None = None,
    offset_chars: int = 0,
) -> str:
    """Render one message guaranteed to fit inside `max_bytes` UTF-8 bytes when possible."""
    rendered = format_message(msg, max_chars=preview_chars, offset_chars=offset_chars)
    if len(rendered.encode("utf-8")) <= max_bytes:
        return rendered
    total = len(msg.text)
    start = max(0, min(int(offset_chars), total))
    hi = (
        min(total - start, preview_chars)
        if preview_chars is not None
        else total - start
    )
    lo = 0
    best = format_message(msg, max_chars=0, offset_chars=start)
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = format_message(msg, max_chars=mid, offset_chars=start)
        if len(cand.encode("utf-8")) <= max_bytes:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def format_messages_bounded(
    messages: Sequence[TeamMessage],
    *,
    max_bytes: int,
    preview_chars: int | None = None,
    offset_chars: int = 0,
) -> tuple[str, list[TeamMessage], int]:
    """Render a prefix of `messages` fitting within `max_bytes` UTF-8 bytes.

    Always includes at least the first message (slicing its body if needed). Returns
    `(rendered_text, included_messages, remaining_count)`.
    """
    if not messages:
        return "", [], 0

    budget = max(256, int(max_bytes))
    chunks: list[str] = []
    included: list[TeamMessage] = []
    used = 0
    footer_reserve = 128

    for idx, msg in enumerate(messages):
        msg_offset = offset_chars if idx == 0 else 0
        has_more_after = idx + 1 < len(messages)
        if idx == 0:
            first_budget = max(256, budget - (footer_reserve if has_more_after else 0))
            chunk = _fit_single_message(
                msg,
                max_bytes=first_budget,
                preview_chars=preview_chars,
                offset_chars=msg_offset,
            )
            chunks.append(chunk)
            included.append(msg)
            used = len(chunk.encode("utf-8"))
            continue

        chunk = format_message(msg, max_chars=preview_chars)
        sep_bytes = 2  # "\n\n"
        chunk_bytes = len(chunk.encode("utf-8"))
        reserve = footer_reserve if has_more_after else 0
        if used + sep_bytes + chunk_bytes + reserve > budget:
            break
        chunks.append(chunk)
        included.append(msg)
        used += sep_bytes + chunk_bytes

    remaining = len(messages) - len(included)
    body = "\n\n".join(chunks)
    if remaining > 0:
        last_seq = included[-1].seq
        body = (
            f"{body}\n\n[{remaining} more message(s) omitted due to response budget; "
            f"call read_messages(after={last_seq}) to continue]"
        )
    return body, included, remaining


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
            "- `send_message(to, text)`: send a message to one peer (`peer_0`, `peer_1`, ...), "
            '`"all"` (broadcast), or `"board"` (silent shared blackboard note — logs findings for teammates to read without interrupting or waking them). '
            "Keep messages concise and self-contained; put large outputs in workspace files and share paths."
        ),
        "- `wait_messages(timeout_s)`: wait for incoming peer messages (returns immediately if messages are already waiting or if all other peers are idle/done).",
        '- `read_messages(after, limit, offset_chars, query, sender, kind)`: read or search messages and blackboard notes (`kind="note"`) on the shared team board (use `offset_chars` to page long entries).',
    ]
    if transcripts_dir:
        lines.append(
            f"- Peer transcripts: read-only JSONL logs of each peer's turns are mirrored in `{transcripts_dir}/<peer_id>.jsonl` so you can verify teammates' findings or tool outputs directly."
        )
    return "\n".join(lines)
