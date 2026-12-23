"""Prompt framing and message formatting for `TeamHarness`."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from verifiers.v1.harnesses.team.bus import TeamMessage


def _format_read_call(
    *,
    after: int,
    limit: int | None = None,
    offset_chars: int | None = None,
    filters: Mapping[str, str] | None = None,
) -> str:
    parts = [f"after={after}"]
    if limit is not None:
        parts.append(f"limit={limit}")
    if offset_chars is not None:
        parts.append(f"offset_chars={offset_chars}")
    if filters:
        for key in ("query", "sender", "kind"):
            val = filters.get(key)
            if val is not None:
                parts.append(f"{key}={json.dumps(val)}")
    return f"read_messages({', '.join(parts)})"


def _format_message_with_status(
    msg: TeamMessage,
    *,
    max_chars: int | None = None,
    offset_chars: int = 0,
    superseded_by: Mapping[int, int] | None = None,
) -> tuple[str, int | None]:
    """Format one team message, returning `(rendered, next_offset_if_truncated)`."""
    attrs = [f'seq="{msg.seq}"', f'from="{msg.sender}"']
    if msg.to in ("all", "board"):
        attrs.append(f'to="{msg.to}"')
    attrs.append(f'type="{msg.kind}"')
    if msg.references:
        max_shown_refs = 10
        if len(msg.references) > max_shown_refs:
            shown = ",".join(str(r) for r in msg.references[:max_shown_refs])
            refs = f"{shown},...(+{len(msg.references) - max_shown_refs})"
        else:
            refs = ",".join(str(r) for r in msg.references)
        attrs.append(f'references="{refs}"')
    if msg.supersedes is not None:
        attrs.append(f'supersedes="{msg.supersedes}"')
    if superseded_by and msg.seq in superseded_by:
        attrs.append(f'superseded-by="{superseded_by[msg.seq]}"')

    total = len(msg.text)
    start = max(0, min(int(offset_chars), total))
    body = msg.text[start:]
    suffix = ""
    next_offset: int | None = None
    if max_chars is not None and len(body) > max_chars:
        end = start + max_chars
        next_offset = end
        body = body[:max_chars]
        read_call = _format_read_call(
            after=msg.seq - 1, limit=1, offset_chars=end, filters=None
        )
        suffix = (
            f"\n[truncated: showing chars {start}..{end} of {total}; "
            f"call {read_call} for more]"
        )
    rendered = f"<peer-message {' '.join(attrs)}>\n{body}{suffix}\n</peer-message>"
    return rendered, next_offset


def format_message(
    msg: TeamMessage,
    *,
    max_chars: int | None = None,
    offset_chars: int = 0,
    superseded_by: Mapping[int, int] | None = None,
) -> str:
    """Format one team message as an XML-tagged block, optionally sliced/preview-bounded."""
    rendered, _ = _format_message_with_status(
        msg,
        max_chars=max_chars,
        offset_chars=offset_chars,
        superseded_by=superseded_by,
    )
    return rendered


def _fit_single_message(
    msg: TeamMessage,
    *,
    max_bytes: int,
    preview_chars: int | None = None,
    offset_chars: int = 0,
    superseded_by: Mapping[int, int] | None = None,
) -> tuple[str, int | None]:
    """Render one message guaranteed to fit inside `max_bytes` UTF-8 bytes when possible."""
    rendered, next_offset = _format_message_with_status(
        msg,
        max_chars=preview_chars,
        offset_chars=offset_chars,
        superseded_by=superseded_by,
    )
    if len(rendered.encode("utf-8")) <= max_bytes:
        return rendered, next_offset
    total = len(msg.text)
    start = max(0, min(int(offset_chars), total))
    hi = (
        min(total - start, preview_chars)
        if preview_chars is not None
        else total - start
    )
    lo = 1 if total > start else 0
    best = _format_message_with_status(
        msg, max_chars=lo, offset_chars=start, superseded_by=superseded_by
    )
    while lo <= hi:
        mid = (lo + hi) // 2
        cand, cand_next = _format_message_with_status(
            msg, max_chars=mid, offset_chars=start, superseded_by=superseded_by
        )
        if len(cand.encode("utf-8")) <= max_bytes:
            best = (cand, cand_next)
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _format_omitted_footer(
    *,
    remaining: int,
    last_seq: int,
    last_truncated_offset: int | None,
    continuation_filters: Mapping[str, str] | None,
    reapply_filters_note: bool = False,
) -> str:
    next_call = _format_read_call(after=last_seq, filters=continuation_filters)
    filter_hint = " with the same filters" if reapply_filters_note else ""
    if last_truncated_offset is not None:
        finish_call = _format_read_call(
            after=last_seq - 1,
            limit=1,
            offset_chars=last_truncated_offset,
        )
        return (
            f"\n\n[{remaining} more message(s) omitted due to response budget; "
            f"finish seq {last_seq} via {finish_call}, "
            f"then call {next_call}{filter_hint} to continue]"
        )
    return (
        f"\n\n[{remaining} more message(s) omitted due to response budget; "
        f"call {next_call}{filter_hint} to continue]"
    )


def format_messages_bounded(
    messages: Sequence[TeamMessage],
    *,
    max_bytes: int,
    preview_chars: int | None = None,
    offset_chars: int = 0,
    continuation_filters: Mapping[str, str] | None = None,
    superseded_by: Mapping[int, int] | None = None,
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
    last_truncated_offset: int | None = None
    used = 0

    # Reserve exact UTF-8 byte space for the continuation footer so long filters
    # never push the rendered response past `max_bytes` or starve the first message.
    min_first_message_bytes = 256
    effective_filters = continuation_filters
    reapply_filters_note = False
    if len(messages) > 1:
        max_seq = max(m.seq for m in messages)
        max_len = max(len(m.text) for m in messages)
        worst_footer = _format_omitted_footer(
            remaining=len(messages) - 1,
            last_seq=max_seq,
            last_truncated_offset=max_len,
            continuation_filters=effective_filters,
        )
        footer_reserve = len(worst_footer.encode("utf-8"))
        if effective_filters and budget - footer_reserve < min_first_message_bytes:
            effective_filters = None
            reapply_filters_note = True
            worst_footer = _format_omitted_footer(
                remaining=len(messages) - 1,
                last_seq=max_seq,
                last_truncated_offset=max_len,
                continuation_filters=None,
                reapply_filters_note=True,
            )
            footer_reserve = len(worst_footer.encode("utf-8"))
    else:
        footer_reserve = 0

    for idx, msg in enumerate(messages):
        msg_offset = offset_chars if idx == 0 else 0
        has_more_after = idx + 1 < len(messages)
        if idx == 0:
            first_budget = max(
                min_first_message_bytes,
                budget - (footer_reserve if has_more_after else 0),
            )
            chunk, next_off = _fit_single_message(
                msg,
                max_bytes=first_budget,
                preview_chars=preview_chars,
                offset_chars=msg_offset,
                superseded_by=superseded_by,
            )
            chunks.append(chunk)
            included.append(msg)
            last_truncated_offset = next_off
            used = len(chunk.encode("utf-8"))
            continue

        chunk, next_off = _format_message_with_status(
            msg, max_chars=preview_chars, superseded_by=superseded_by
        )
        sep_bytes = 2  # "\n\n"
        chunk_bytes = len(chunk.encode("utf-8"))
        reserve = (
            len(
                _format_omitted_footer(
                    remaining=len(messages) - (idx + 1),
                    last_seq=msg.seq,
                    last_truncated_offset=next_off,
                    continuation_filters=effective_filters,
                    reapply_filters_note=reapply_filters_note,
                ).encode("utf-8")
            )
            if has_more_after
            else 0
        )
        if used + sep_bytes + chunk_bytes + reserve > budget:
            break
        chunks.append(chunk)
        included.append(msg)
        last_truncated_offset = next_off
        used += sep_bytes + chunk_bytes

    remaining = len(messages) - len(included)
    body = "\n\n".join(chunks)
    if remaining > 0:
        footer = _format_omitted_footer(
            remaining=remaining,
            last_seq=included[-1].seq,
            last_truncated_offset=last_truncated_offset,
            continuation_filters=effective_filters,
            reapply_filters_note=reapply_filters_note,
        )
        body = f"{body}{footer}"
    return body, included, remaining


def render_team_prompt(
    *,
    peer_id: str,
    peer_ids: Sequence[str],
    transcripts_dir: str | None = None,
    wake_idle_peers: bool = True,
    workspace_mode: Literal["shared", "isolated"] = "shared",
    peer_workspace: str | None = None,
    canonical_workspace: str | None = None,
    publish_check_cmd: str | None = None,
    custom_prompt: str | None = None,
) -> str:
    """Build symmetric peer-to-peer team instructions appended after the shared task prompt.

    All peers share identical capabilities and coordination rules (no privileged lead seat),
    and appending this short block at the end maximizes KV-cache prefix sharing across peers.
    """
    if custom_prompt is not None:
        return custom_prompt.format(
            peer_id=peer_id,
            lead_id=peer_ids[0],
            peers=", ".join(peer_ids),
            size=len(peer_ids),
            transcripts_dir=transcripts_dir or "",
            workspace_mode=workspace_mode,
            peer_workspace=peer_workspace or "",
        )

    others = [p for p in peer_ids if p != peer_id]
    peer_list = ", ".join(peer_ids)
    others_list = ", ".join(others)

    idle_line = (
        "- When you finish your current work without tool calls, you park idle at zero cost and wake automatically if a peer sends you a message or supersedes a message you relied on. The team turn finishes once all peers are idle/done or any peer calls `submit_final_answer`."
        if wake_idle_peers
        else "- When you finish your work without tool calls, you exit the turn. The team turn finishes once all peers exit or any peer calls `submit_final_answer`."
    )

    workspace_line = (
        f"- Workspace isolation (`isolated`): your current working directory (`{peer_workspace}`) "
        "is already a full isolated copy of the repository. Work directly with relative paths here; "
        "your edits do not affect other peers or the shared canonical workspace until you call "
        "`publish_workspace` (which also syncs teammates' already-published non-conflicting files "
        "back into your workspace). "
        + (
            f"Each `publish_workspace` call validates changes via `{publish_check_cmd}` and rolls back automatically on failure."
            if publish_check_cmd
            else "Each `publish_workspace` call checks for conflicts before merging cleanly into the shared workspace."
        )
        if workspace_mode == "isolated" and peer_workspace
        else "- Shared workspace: all peers see the same workspace files. Use `claim_resource` before editing files or running conflicting operations so peers do not overwrite each other's changes."
    )

    lines = [
        "## Team Coordination",
        f"You are `{peer_id}` in a symmetric peer-to-peer team of {len(peer_ids)} equal peers: {peer_list}.",
        f"Your teammates are: {others_list}. There is no fixed leader — coordinate directly with peers to divide work, cross-check results, and avoid duplicate effort.",
        workspace_line,
        idle_line,
        "Coordination tools (MCP server `team`):",
        (
            "- `send_message(to, text, references?, supersedes?)`: send a DM (`peer_k`), "
            '`"all"` (broadcast), or `"board"` (silent shared blackboard note). '
            "Pass `references=[seq, ...]` to cite earlier messages, or `supersedes=seq` to correct/replace an earlier message "
            "(which automatically notifies the original author and any peer who read or referenced it, even for `board` notes)."
        ),
        "- `wait_messages(timeout_s)`: wait for incoming messages (returns immediately if messages are already queued or all other peers are idle/waiting/done).",
        '- `read_messages(after, limit, offset_chars, query, sender, kind)`: read or search visible messages and `"board"` notes (`kind="note"`). Superseded messages are annotated with `superseded-by="<seq>"`.',
        "- `claim_resource(resource, note?)` / `release_resource(resource, note?)` / `list_resources(prefix?)`: acquire/release exclusive leases on canonical resources (e.g. file paths like `src/auth.py` or test targets) to avoid colliding edits; leases expire automatically if an owner goes inactive.",
        "- `submit_final_answer(answer)`: optionally record the team's final response and conclude the current turn once the team's work is verified and complete.",
    ]
    if workspace_mode == "isolated":
        lines.append(
            "- `publish_workspace(message?, paths?)`: merge your isolated workspace changes cleanly into the shared canonical workspace (pass `paths=[...]` to publish only specific files you own; syncs teammates' non-conflicting published files back into your workspace, and rejects on conflict without corrupting shared files). Tell teammates via `send_message` after publishing."
        )
    if transcripts_dir:
        lines.append(
            f"- Peer transcripts: read-only JSONL logs of each peer's turns are mirrored in `{transcripts_dir}/<peer_id>.jsonl` so you can verify teammates' findings or tool outputs directly."
        )
    return "\n".join(lines)
