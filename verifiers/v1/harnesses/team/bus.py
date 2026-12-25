"""In-process team message bus and Streamable HTTP MCP server for `TeamHarness`."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import dataclasses
import json
import socket
import time
from collections.abc import Awaitable, Callable, Sequence
from typing import TYPE_CHECKING, Annotated, Any, Literal

import uvicorn
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import Field
from starlette.responses import PlainTextResponse

from verifiers.v1.harnesses.team.prompts import format_messages_bounded
from verifiers.v1.interception.tunnel.base import HEALTH_PATH
from verifiers.v1.utils.logging import get_logger

if TYPE_CHECKING:
    from verifiers.v1.harnesses.team.workspace import TeamWorkspaceManager

logger = get_logger(__name__)

MessageKind = Literal["message", "note", "final-response", "notice"]
PeerStatus = Literal["running", "waiting", "idle", "done"]

_CURRENT_PEER: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "vf_team_peer", default=None
)
_CURRENT_IDEMPOTENCY_KEY: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "vf_team_idempotency_key", default=None
)

PushHook = Callable[[str, "TeamMessage"], Awaitable[bool]]
ClockFn = Callable[[], float]
_IdempotencyPayload = tuple[str, str, tuple[int, ...], int | None]


def _canonicalize_resource(resource: str) -> str:
    """Normalize a canonical resource identifier (e.g. `./src/auth.py` -> `src/auth.py`)."""
    if not isinstance(resource, str):
        raise TypeError("resource identifier must be a string")
    cleaned = resource.strip()
    if not cleaned:
        raise ValueError("resource identifier must be non-empty")
    if len(cleaned.encode("utf-8")) > 512:
        raise ValueError("resource identifier exceeds 512 bytes")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned


@dataclasses.dataclass(frozen=True)
class TeamMessage:
    """One message routed across the team bus."""

    seq: int
    sender: str
    to: str
    """Target peer id (`peer_k`), `"all"` (broadcast), or `"board"` (silent shared note)."""
    text: str
    sender_node: int | None = None
    """Committed `Trace.nodes` index of the sender's most recent turn when sent."""
    kind: MessageKind = "message"
    references: tuple[int, ...] = ()
    """Optional sequence numbers of earlier messages this message builds on or cites."""
    supersedes: int | None = None
    """Optional sequence number of an earlier message that this message corrects/replaces."""
    ts: float = dataclasses.field(default_factory=time.time)


@dataclasses.dataclass
class ResourceLease:
    """Exclusive lease over one canonical resource with lazy deterministic expiry."""

    resource: str
    owner: str
    note: str = ""
    acquired_clock: float | None = None
    last_active_clock: float | None = None
    acquired_turn: int = 0
    last_active_turn: int = 0


@dataclasses.dataclass
class PeerState:
    """Live per-peer inbox, wake state, and causal tracking."""

    peer_id: str
    status: PeerStatus = "running"
    unread: list[TeamMessage] = dataclasses.field(default_factory=list)
    delivered_senders: set[int] = dataclasses.field(default_factory=set)
    """Sender `MessageNode` indices whose messages were shown to this peer since its last
    model request; snapshotted before upstream inference to attach `agent_message` links."""
    delivered_seqs: set[int] = dataclasses.field(default_factory=set)
    """Sequence numbers already delivered to this peer so historical `read_messages` calls
    do not restamp causal edges for already-acknowledged messages."""
    wake_event: asyncio.Event = dataclasses.field(default_factory=asyncio.Event)
    """Set whenever new unread messages arrive, all other peers become inactive, or shutdown."""
    last_node: int | None = None
    root_node: int | None = None
    turns: int = 0
    sent_count: int = 0
    wake_ups: int = 0


class TeamBus:
    """Symmetric peer-to-peer message bus, resource lease table, and causal-edge tracker."""

    def __init__(
        self,
        peer_ids: list[str],
        *,
        max_message_bytes: int = 16_384,
        notification_preview_chars: int = 1000,
        max_response_bytes: int = 12_000,
        default_wait_timeout_s: float = 60.0,
        push_hook: PushHook | None = None,
        clock: ClockFn | None = None,
        resource_lease_seconds: float | None = 120.0,
        resource_lease_turns: int = 8,
        auto_pause_on_quiescence: bool = False,
    ) -> None:
        if not peer_ids:
            raise ValueError("TeamBus requires at least one peer")
        self.peer_ids = list(peer_ids)
        self.max_message_bytes = max_message_bytes
        self.notification_preview_chars = notification_preview_chars
        self.max_response_bytes = max_response_bytes
        self.default_wait_timeout_s = default_wait_timeout_s
        self._push_hook = push_hook
        self._clock = clock
        self.resource_lease_seconds = resource_lease_seconds
        self.resource_lease_turns = max(1, int(resource_lease_turns))
        self.auto_pause_on_quiescence = auto_pause_on_quiescence

        self.peers: dict[str, PeerState] = {pid: PeerState(pid) for pid in peer_ids}
        self.history: list[TeamMessage] = []
        self.messages_by_seq: dict[int, TeamMessage] = {}
        self.superseded_by: dict[int, int] = {}
        self.readers_by_seq: dict[int, set[str]] = {}
        self.referencers_by_seq: dict[int, set[str]] = {}
        self._notified_by_seq: dict[int, set[str]] = {}

        self.leases: dict[str, ResourceLease] = {}
        self._handoff_notes: dict[str, tuple[str, str]] = {}
        self.total_turns: int = 0

        self._seq = 0
        self.closed = False
        self.turn_paused = False
        self.final_answer: tuple[str, str] | None = None
        self.finalized_event = asyncio.Event()

        self.dms = 0
        self.broadcasts = 0
        self.notes = 0
        self.supersedes_count = 0
        self.resource_claims = 0
        self.resource_conflicts = 0
        self.lease_expirations = 0

        self._idempotency: dict[
            tuple[str, str],
            tuple[_IdempotencyPayload, TeamMessage, list[str], list[TeamMessage]],
        ] = {}
        self._inflight_idempotency: dict[
            tuple[str, str],
            tuple[
                _IdempotencyPayload,
                asyncio.Future[tuple[TeamMessage, list[str], list[TeamMessage]]],
            ],
        ] = {}

    def set_push_hook(self, hook: PushHook | None) -> None:
        self._push_hook = hook

    def _require_peer(self, peer_id: str) -> PeerState:
        state = self.peers.get(peer_id)
        if state is None:
            raise ValueError(
                f"unknown peer {peer_id!r}; valid peers are {', '.join(self.peer_ids)}"
            )
        return state

    def _now_clock(self) -> float | None:
        return float(self._clock()) if self._clock is not None else None

    def _is_visible_to(self, msg: TeamMessage, peer_id: str) -> bool:
        return (
            msg.to in ("all", "board")
            or msg.to == peer_id
            or msg.sender == peer_id
            or peer_id in self._notified_by_seq.get(msg.seq, ())
        )

    def _all_others_quiescent(self, peer_id: str) -> bool:
        """True when every peer other than `peer_id` is waiting, idle, or done."""
        return all(
            other.status in ("waiting", "idle", "done")
            for pid, other in self.peers.items()
            if pid != peer_id
        )

    def is_globally_quiescent(self) -> bool:
        """True when every peer is done or idle with no unread messages pending."""
        return all(
            st.status == "done" or (st.status == "idle" and not st.unread)
            for st in self.peers.values()
        )

    def _notify_quiescent_waiters(self) -> None:
        """Wake any waiting peer if no other peer is actively working anymore."""
        for pid, state in self.peers.items():
            if state.status == "waiting" and (
                self.closed or self.turn_paused or self._all_others_quiescent(pid)
            ):
                state.wake_event.set()

    def _maybe_pause_on_quiescence(self) -> None:
        if (
            self.auto_pause_on_quiescence
            and not self.turn_paused
            and not self.closed
            and self.is_globally_quiescent()
        ):
            self.pause_turn()

    def set_status(self, peer_id: str, status: PeerStatus) -> None:
        state = self._require_peer(peer_id)
        state.status = status
        if status in ("idle", "done", "waiting"):
            self._notify_quiescent_waiters()
        if status in ("idle", "done"):
            self._maybe_pause_on_quiescence()

    def submit_final_answer(self, peer_id: str, answer: str) -> dict[str, Any]:
        """Record a symmetric final answer from any peer and pause the current turn."""
        self._require_peer(peer_id)
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("final answer must be a non-empty string")
        cleaned = answer.strip()
        if self.final_answer is not None:
            prev_peer, _ = self.final_answer
            return {
                "ok": False,
                "already_finalized": True,
                "finalized_by": prev_peer,
            }
        self.final_answer = (peer_id, cleaned)
        self.finalized_event.set()
        self.pause_turn()
        return {"ok": True, "finalized_by": peer_id}

    def pause_turn(self) -> None:
        """End the current outer turn and release waiting/idle peer runners without closing the bus."""
        self.turn_paused = True
        for state in self.peers.values():
            state.wake_event.set()

    def resume_turn(self) -> None:
        """Begin a follow-up outer turn on the existing bus while preserving history and inboxes."""
        self.turn_paused = False
        self.final_answer = None
        self.finalized_event.clear()
        for state in self.peers.values():
            state.status = "running"
            if not state.unread:
                state.wake_event.clear()

    def close(self) -> None:
        """Signal team shutdown and wake every waiting/idle peer immediately."""
        self.closed = True
        self.turn_paused = True
        for state in self.peers.values():
            state.wake_event.set()

    # ── Deterministic lazy resource leases ────────────────────────────────────

    def _is_lease_expired(
        self, lease: ResourceLease, *, now_clock: float | None = None
    ) -> bool:
        owner_state = self.peers.get(lease.owner)
        if owner_state is None or owner_state.status == "done":
            return True
        if self._clock is not None and self.resource_lease_seconds is not None:
            now = float(self._clock()) if now_clock is None else now_clock
            if lease.last_active_clock is None:
                return False
            return (now - lease.last_active_clock) >= self.resource_lease_seconds
        return (self.total_turns - lease.last_active_turn) >= self.resource_lease_turns

    def _expire_lease(self, resource: str, lease: ResourceLease) -> tuple[str, str]:
        self.leases.pop(resource, None)
        self.lease_expirations += 1
        handoff = (lease.owner, lease.note)
        self._handoff_notes[resource] = handoff
        return handoff

    def _prune_expired_leases(self) -> None:
        now = self._now_clock()
        for resource, lease in list(self.leases.items()):
            if self._is_lease_expired(lease, now_clock=now):
                self._expire_lease(resource, lease)

    def _touch_peer_leases(
        self, peer_id: str, *, allow_turn_boundary: bool = False
    ) -> None:
        """Refresh active leases owned by `peer_id` on turn commit or coordination activity."""
        now = self._now_clock()
        for resource, lease in list(self.leases.items()):
            if lease.owner != peer_id:
                continue
            if self._clock is not None and self.resource_lease_seconds is not None:
                if self._is_lease_expired(lease, now_clock=now):
                    self._expire_lease(resource, lease)
                    continue
            else:
                turn_delta = (
                    (self.total_turns - 1) - lease.last_active_turn
                    if allow_turn_boundary
                    else self.total_turns - lease.last_active_turn
                )
                if (
                    self.peers[peer_id].status == "done"
                    or turn_delta >= self.resource_lease_turns
                ):
                    self._expire_lease(resource, lease)
                    continue
            lease.last_active_turn = self.total_turns
            if now is not None:
                lease.last_active_clock = now

    def _lease_ttl_fields(
        self, lease: ResourceLease, *, now_clock: float | None = None
    ) -> dict[str, Any]:
        if self._clock is not None and self.resource_lease_seconds is not None:
            now = float(self._clock()) if now_clock is None else now_clock
            elapsed = (
                0.0
                if lease.last_active_clock is None
                else max(0.0, now - lease.last_active_clock)
            )
            return {
                "remaining_s": round(max(0.0, self.resource_lease_seconds - elapsed), 3)
            }
        remaining_turns = max(
            0, self.resource_lease_turns - (self.total_turns - lease.last_active_turn)
        )
        return {"remaining_turns": remaining_turns}

    def claim_resource(
        self, peer_id: str, resource: str, *, note: str | None = None
    ) -> dict[str, Any]:
        """Acquire or renew an exclusive lease on a canonical resource identifier."""
        self._require_peer(peer_id)
        key = _canonicalize_resource(resource)
        clean_note = (note or "").strip()[:1000]
        now = self._now_clock()
        self._touch_peer_leases(peer_id)

        existing = self.leases.get(key)
        taken_over_from: str | None = None
        handoff_note = ""

        if existing is not None:
            if not self._is_lease_expired(existing, now_clock=now):
                if existing.owner == peer_id:
                    existing.last_active_turn = self.total_turns
                    if now is not None:
                        existing.last_active_clock = now
                    if note is not None:
                        existing.note = clean_note
                    return {
                        "ok": True,
                        "resource": key,
                        "owner": peer_id,
                        "renewed": True,
                        "note": existing.note,
                        **self._lease_ttl_fields(existing, now_clock=now),
                    }
                self.resource_conflicts += 1
                return {
                    "ok": False,
                    "resource": key,
                    "owner": existing.owner,
                    "note": existing.note,
                    **self._lease_ttl_fields(existing, now_clock=now),
                }
            taken_over_from, handoff_note = self._expire_lease(key, existing)
            self._handoff_notes.pop(key, None)
        elif key in self._handoff_notes:
            prev_owner, prev_note = self._handoff_notes.pop(key)
            taken_over_from = prev_owner
            handoff_note = prev_note

        lease = ResourceLease(
            resource=key,
            owner=peer_id,
            note=clean_note,
            acquired_clock=now,
            last_active_clock=now,
            acquired_turn=self.total_turns,
            last_active_turn=self.total_turns,
        )
        self.leases[key] = lease
        self.resource_claims += 1
        result: dict[str, Any] = {
            "ok": True,
            "resource": key,
            "owner": peer_id,
            "note": clean_note,
            **self._lease_ttl_fields(lease, now_clock=now),
        }
        if taken_over_from is not None:
            result["previous_owner"] = taken_over_from
            if handoff_note:
                result["handoff_note"] = handoff_note
        return result

    def release_resource(
        self, peer_id: str, resource: str, *, note: str | None = None
    ) -> dict[str, Any]:
        """Release a resource lease currently owned by `peer_id`."""
        self._require_peer(peer_id)
        key = _canonicalize_resource(resource)
        now = self._now_clock()
        self._touch_peer_leases(peer_id)

        existing = self.leases.get(key)
        if existing is None:
            return {
                "ok": False,
                "resource": key,
                "error": "resource is not currently held",
            }
        if self._is_lease_expired(existing, now_clock=now):
            self._expire_lease(key, existing)
            return {
                "ok": False,
                "resource": key,
                "error": "resource lease had already expired",
            }
        if existing.owner != peer_id:
            return {
                "ok": False,
                "resource": key,
                "owner": existing.owner,
                "error": f"owned by {existing.owner}, not {peer_id}",
            }
        self.leases.pop(key, None)
        final_note = (note.strip() if note is not None else existing.note)[:1000]
        if final_note:
            self._handoff_notes[key] = (peer_id, final_note)
        return {
            "ok": True,
            "resource": key,
            "released_by": peer_id,
            **({"handoff_note": final_note} if final_note else {}),
        }

    def list_resources(self, *, prefix: str | None = None) -> list[dict[str, Any]]:
        """List active (non-expired) resource leases, pruning expired entries lazily."""
        self._prune_expired_leases()
        now = self._now_clock()
        norm_prefix = (
            _canonicalize_resource(prefix) if prefix and prefix.strip() else None
        )
        entries: list[dict[str, Any]] = []
        for resource in sorted(self.leases):
            if norm_prefix is not None and not resource.startswith(norm_prefix):
                continue
            lease = self.leases[resource]
            entries.append(
                {
                    "resource": lease.resource,
                    "owner": lease.owner,
                    "note": lease.note,
                    **self._lease_ttl_fields(lease, now_clock=now),
                }
            )
        return entries

    # ── Turn & causal tracking ────────────────────────────────────────────────

    def record_turn_committed(self, peer_id: str, node: int) -> int | None:
        """Record a committed model turn for `peer_id`; return its previous node index."""
        state = self._require_peer(peer_id)
        prev = state.last_node
        if state.root_node is None:
            state.root_node = node
        state.last_node = node
        state.turns += 1
        self.total_turns += 1
        self._touch_peer_leases(peer_id, allow_turn_boundary=True)
        return prev

    def snapshot_delivered_senders(self, peer_id: str) -> set[int]:
        """Snapshot sender nodes delivered to `peer_id` before its model call starts."""
        return set(self._require_peer(peer_id).delivered_senders)

    def ack_delivered_senders(self, peer_id: str, senders: set[int]) -> None:
        """Remove committed sender nodes after `peer_id`'s model turn commits."""
        if senders:
            self._require_peer(peer_id).delivered_senders.difference_update(senders)

    def requeue_unread(self, peer_id: str, messages: list[TeamMessage]) -> None:
        """Push undelivered messages back to the front of `peer_id`'s unread inbox."""
        if not messages:
            return
        state = self._require_peer(peer_id)
        skip_seqs = {m.seq for m in state.unread} | state.delivered_seqs
        to_prepend = [m for m in messages if m.seq not in skip_seqs]
        if not to_prepend:
            return
        state.unread = [*to_prepend, *state.unread]
        state.wake_event.set()

    def mark_delivered(self, peer_id: str, messages: list[TeamMessage]) -> None:
        """Mark `messages` as read/delivered and record reader/sender causal tracking."""
        if not messages:
            return
        state = self._require_peer(peer_id)
        seen_seqs = {m.seq for m in messages}
        if state.unread:
            state.unread = [m for m in state.unread if m.seq not in seen_seqs]
        for msg in messages:
            if msg.sender != peer_id:
                self.readers_by_seq.setdefault(msg.seq, set()).add(peer_id)
            if msg.seq in state.delivered_seqs:
                continue
            state.delivered_seqs.add(msg.seq)
            if msg.sender != peer_id and msg.sender_node is not None:
                state.delivered_senders.add(msg.sender_node)

    def drain_unread(
        self, peer_id: str, *, record_delivery: bool = True
    ) -> list[TeamMessage]:
        """Drain unread messages for `peer_id`, optionally recording delivery now."""
        state = self._require_peer(peer_id)
        if not state.unread:
            return []
        batch = list(state.unread)
        state.unread.clear()
        if record_delivery:
            self.mark_delivered(peer_id, batch)
        return batch

    # ── Messaging with `references` and `supersedes` ──────────────────────────

    async def send_message(
        self,
        sender: str,
        to: str,
        text: str,
        *,
        kind: MessageKind = "message",
        sender_node: int | None = None,
        references: Sequence[int] | None = None,
        supersedes: int | None = None,
        record_delivery: bool = True,
        idempotency_key: str | None = None,
    ) -> tuple[TeamMessage, list[str], list[TeamMessage]]:
        """Route a message to one peer, `"all"` (broadcast), or `"board"` (silent note).

        Supports optional `references` (cited sequence numbers) and `supersedes` (sequence
        number of an earlier message replaced by this one, automatically notifying the
        original author and every peer that read or referenced it even when `to="board"`).

        Returns `(message, delivered_recipient_ids, piggybacked_unread_for_sender)`.
        """
        sender_state = self._require_peer(sender)
        if not isinstance(text, str) or not text.strip():
            raise ValueError("message text must be a non-empty string")
        encoded = text.encode("utf-8")
        if len(encoded) > self.max_message_bytes:
            if kind in ("message", "note"):
                raise ValueError(
                    f"message exceeds {self.max_message_bytes} bytes ({len(encoded)} bytes); "
                    "write large outputs to a workspace file and send the path"
                )
            suffix = "\n[truncated]"
            budget = max(64, self.max_message_bytes - len(suffix.encode("utf-8")))
            text = encoded[:budget].decode("utf-8", errors="ignore") + suffix

        norm_refs: tuple[int, ...] = (
            tuple(dict.fromkeys(int(r) for r in references)) if references else ()
        )
        for ref_seq in norm_refs:
            ref_msg = self.messages_by_seq.get(ref_seq)
            if ref_msg is None or not self._is_visible_to(ref_msg, sender):
                raise ValueError(
                    f"unknown or invisible referenced message seq {ref_seq}"
                )

        norm_supersedes: int | None = (
            int(supersedes) if supersedes is not None else None
        )
        if norm_supersedes is not None:
            old_msg = self.messages_by_seq.get(norm_supersedes)
            if old_msg is None or not self._is_visible_to(old_msg, sender):
                raise ValueError(
                    f"unknown or invisible superseded message seq {norm_supersedes}"
                )

        payload_key: _IdempotencyPayload = (to, text, norm_refs, norm_supersedes)
        if idempotency_key:
            cached = self._idempotency.get((sender, idempotency_key))
            if cached is not None:
                prev_payload, prev_msg, prev_recipients, prev_piggyback = cached
                if prev_payload != payload_key:
                    raise ValueError(
                        f"idempotency key {idempotency_key!r} reused with different payload"
                    )
                return prev_msg, list(prev_recipients), list(prev_piggyback)
            inflight = self._inflight_idempotency.get((sender, idempotency_key))
            if inflight is not None:
                prev_payload, fut = inflight
                if prev_payload != payload_key:
                    raise ValueError(
                        f"idempotency key {idempotency_key!r} reused with different payload"
                    )
                prev_msg, prev_recipients, prev_piggyback = await asyncio.shield(fut)
                return prev_msg, list(prev_recipients), list(prev_piggyback)

        effective_kind: MessageKind = kind
        if to == "board":
            explicit_recipients: list[str] = []
            if kind == "message":
                effective_kind = "note"
                self.notes += 1
        elif to == "all":
            explicit_recipients = [pid for pid in self.peer_ids if pid != sender]
            if kind == "message":
                self.broadcasts += 1
        else:
            if to == sender:
                raise ValueError(f"cannot send a message to yourself ({sender!r})")
            self._require_peer(to)
            explicit_recipients = [to]
            if kind == "message":
                self.dms += 1

        # Compute targeted invalidation recipients when superseding an earlier message.
        supersedes_targets: list[str] = []
        if norm_supersedes is not None:
            old_msg = self.messages_by_seq[norm_supersedes]
            unread_holders = {
                pid
                for pid, st in self.peers.items()
                if any(m.seq == norm_supersedes for m in st.unread)
            }
            affected: set[str] = {
                old_msg.sender,
                *self.readers_by_seq.get(norm_supersedes, ()),
                *self.referencers_by_seq.get(norm_supersedes, ()),
                *self._notified_by_seq.get(norm_supersedes, ()),
                *unread_holders,
            }
            affected.discard(sender)
            already = set(explicit_recipients)
            supersedes_targets = [
                pid for pid in self.peer_ids if pid in affected and pid not in already
            ]

        recipients = [*explicit_recipients, *supersedes_targets]

        inflight_fut: (
            asyncio.Future[tuple[TeamMessage, list[str], list[TeamMessage]]] | None
        ) = None
        if idempotency_key:
            inflight_fut = asyncio.get_running_loop().create_future()
            self._inflight_idempotency[(sender, idempotency_key)] = (
                payload_key,
                inflight_fut,
            )

        self._seq += 1
        resolved_sender_node = (
            sender_node if sender_node is not None else sender_state.last_node
        )
        msg = TeamMessage(
            seq=self._seq,
            sender=sender,
            to=to,
            text=text,
            sender_node=resolved_sender_node,
            kind=effective_kind,
            references=norm_refs,
            supersedes=norm_supersedes,
        )
        self.history.append(msg)
        self.messages_by_seq[msg.seq] = msg
        for ref_seq in norm_refs:
            self.referencers_by_seq.setdefault(ref_seq, set()).add(sender)
        if norm_supersedes is not None:
            self.superseded_by[norm_supersedes] = msg.seq
            self.supersedes_count += 1
        if recipients:
            self._notified_by_seq[msg.seq] = set(recipients)
        if effective_kind in ("message", "note"):
            sender_state.sent_count += 1
        self._touch_peer_leases(sender)

        delivered_idx = 0
        try:
            for idx, recipient_id in enumerate(recipients):
                delivered_idx = idx
                target = self.peers[recipient_id]
                pushed = False
                if self._push_hook is not None and target.status == "running":
                    with contextlib.suppress(Exception):
                        pushed = await self._push_hook(recipient_id, msg)
                if pushed:
                    self.readers_by_seq.setdefault(msg.seq, set()).add(recipient_id)
                    target.delivered_seqs.add(msg.seq)
                    if msg.sender_node is not None:
                        target.delivered_senders.add(msg.sender_node)
                else:
                    target.unread.append(msg)
                    target.wake_event.set()
                delivered_idx = idx + 1
        except BaseException:
            for rem_id in recipients[delivered_idx:]:
                rem_target = self.peers[rem_id]
                rem_target.unread.append(msg)
                rem_target.wake_event.set()
            if idempotency_key:
                self._idempotency[(sender, idempotency_key)] = (
                    payload_key,
                    msg,
                    list(recipients),
                    [],
                )
                self._inflight_idempotency.pop((sender, idempotency_key), None)
                if inflight_fut is not None and not inflight_fut.done():
                    inflight_fut.set_result((msg, list(recipients), []))
            raise

        piggyback = (
            self.drain_unread(sender, record_delivery=record_delivery)
            if kind == "message"
            else []
        )
        if idempotency_key:
            self._idempotency[(sender, idempotency_key)] = (
                payload_key,
                msg,
                list(recipients),
                list(piggyback),
            )
            self._inflight_idempotency.pop((sender, idempotency_key), None)
            if inflight_fut is not None and not inflight_fut.done():
                inflight_fut.set_result((msg, list(recipients), list(piggyback)))
        return msg, recipients, piggyback

    async def wait_messages(
        self,
        peer_id: str,
        timeout_s: float | None = None,
        *,
        record_delivery: bool = True,
    ) -> tuple[list[TeamMessage], str]:
        """Wait for unread messages for `peer_id`.

        Returns `(messages, status)` where `status` is one of:
        `"received"`, `"quiescent"`, `"closed"`, `"timeout"`.
        """
        state = self._require_peer(peer_id)
        immediate = self.drain_unread(peer_id, record_delivery=record_delivery)
        if immediate:
            return immediate, "received"
        if self.closed or self.turn_paused:
            return [], "closed"
        if self._all_others_quiescent(peer_id):
            return [], "quiescent"

        wait_s = (
            self.default_wait_timeout_s
            if timeout_s is None
            else max(0.0, min(float(timeout_s), 900.0))
        )
        prev_status = state.status
        state.status = "waiting"
        state.wake_event.clear()
        self._notify_quiescent_waiters()
        try:
            if wait_s == 0.0:
                return [], "timeout"
            try:
                await asyncio.wait_for(state.wake_event.wait(), timeout=wait_s)
            except TimeoutError:
                return (
                    self.drain_unread(peer_id, record_delivery=record_delivery),
                    "timeout",
                )
        finally:
            if state.status == "waiting":
                state.status = prev_status

        batch = self.drain_unread(peer_id, record_delivery=record_delivery)
        if batch:
            return batch, "received"
        if self.closed or self.turn_paused:
            return [], "closed"
        return [], "quiescent"

    async def wait_for_wake(
        self, peer_id: str, *, record_delivery: bool = True
    ) -> list[TeamMessage]:
        """Park an idle peer until a message arrives for it, all peers reach quiescence, or shutdown."""
        state = self._require_peer(peer_id)
        if self.closed or self.turn_paused:
            return []
        batch = self.drain_unread(peer_id, record_delivery=record_delivery)
        if batch:
            state.status = "running"
            state.wake_ups += 1
            return batch
        state.status = "idle"
        state.wake_event.clear()
        self._notify_quiescent_waiters()
        self._maybe_pause_on_quiescence()
        while not self.closed and not self.turn_paused:
            await state.wake_event.wait()
            state.wake_event.clear()
            if self.closed or self.turn_paused:
                return []
            batch = self.drain_unread(peer_id, record_delivery=record_delivery)
            if batch:
                state.status = "running"
                state.wake_ups += 1
                return batch
        return []

    def read_messages(
        self,
        peer_id: str,
        *,
        after: int = 0,
        limit: int = 50,
        query: str | None = None,
        sender: str | None = None,
        kind: str | None = None,
        record_delivery: bool = True,
    ) -> list[TeamMessage]:
        """Return messages and blackboard notes visible to `peer_id` with `seq > after`."""
        self._require_peer(peer_id)
        cap = max(1, min(int(limit), 200))
        needle = query.lower() if query else None
        visible = [
            m
            for m in self.history
            if m.seq > after
            and self._is_visible_to(m, peer_id)
            and (sender is None or m.sender == sender)
            and (kind is None or m.kind == kind)
            and (needle is None or needle in m.text.lower())
        ][:cap]
        if record_delivery:
            self.mark_delivered(peer_id, visible)
        return visible

    def summary(self) -> dict[str, Any]:
        """Return structured collaboration telemetry for `trace.info['team']`."""
        size = len(self.peer_ids)
        silent_peers = (
            [pid for pid, st in self.peers.items() if st.sent_count == 0]
            if size > 1
            else []
        )
        messages_sent = sum(st.sent_count for st in self.peers.values())
        now = self._now_clock()
        active_resources = sum(
            1
            for lease in self.leases.values()
            if not self._is_lease_expired(lease, now_clock=now)
        )
        return {
            "size": size,
            "messages_sent": messages_sent,
            "dms": self.dms,
            "broadcasts": self.broadcasts,
            "notes": self.notes,
            "supersedes": self.supersedes_count,
            "resource_claims": self.resource_claims,
            "resource_conflicts": self.resource_conflicts,
            "lease_expirations": self.lease_expirations,
            "active_resources": active_resources,
            "silent_peers": silent_peers,
            "silent_peer_rate": len(silent_peers) / size if size > 1 else 0.0,
            "silent_team": messages_sent == 0 if size > 1 else False,
            "wake_ups": sum(st.wake_ups for st in self.peers.values()),
            "finalized_by": self.final_answer[0] if self.final_answer else None,
            "peer_turns": {pid: st.turns for pid, st in self.peers.items()},
            "peer_roots": {
                pid: st.root_node
                for pid, st in self.peers.items()
                if st.root_node is not None
            },
        }


class _RetryIdempotentDispatch(Exception):
    """Internal signal telling an overlapping retry to re-run after caller 1 was cancelled."""


class _NoSignalServer(uvicorn.Server):
    """In-process uvicorn server that leaves process signal handlers untouched."""

    def install_signal_handlers(self) -> None:
        return None


class TeamMCPServer:
    """In-process Streamable HTTP MCP server serving peer-scoped `/mcp/{peer_id}` routes."""

    def __init__(
        self,
        bus: TeamBus,
        *,
        workspace_manager: TeamWorkspaceManager | None = None,
    ) -> None:
        self.bus = bus
        self.workspace_manager = workspace_manager
        self._sock: socket.socket | None = None
        self._server: uvicorn.Server | None = None
        self._serve_task: asyncio.Task | None = None
        self.port: int = 0
        self._idempotent_responses: dict[
            tuple[str, str], tuple[_IdempotencyPayload, str]
        ] = {}
        self._inflight_responses: dict[
            tuple[str, str], tuple[_IdempotencyPayload, asyncio.Future[str]]
        ] = {}
        self._peer_delivery_locks: dict[str, asyncio.Lock] = {
            pid: asyncio.Lock() for pid in bus.peer_ids
        }

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def peer_url(self, peer_id: str) -> str:
        return f"{self.base_url}/mcp/{peer_id}"

    async def start(self) -> None:
        recipients_desc = ", ".join([*self.bus.peer_ids, "all", "board"])
        default_timeout = self.bus.default_wait_timeout_s
        mcp = MCPServer("team")

        @mcp.tool(
            name="send_message",
            description=(
                f"Send a message to a teammate ({recipients_desc}). Use 'all' to broadcast or "
                "'board' to append a silent shared blackboard note without interrupting peers. "
                "Optionally cite prior messages via `references` or correct an earlier message via "
                "`supersedes` (which automatically notifies the original author and any peer who read "
                "or referenced it). Returns a delivery receipt plus any unread messages waiting for you."
            ),
        )
        async def send_message(
            to: Annotated[
                str,
                Field(
                    description=(
                        "Recipient: one peer id (e.g. 'peer_0', 'peer_1'), "
                        "'all' (broadcast to every other peer), or 'board' (silent shared "
                        "blackboard note that does not interrupt or wake peers unless superseding)."
                    )
                ),
            ],
            text: Annotated[
                str,
                Field(
                    description=(
                        "Message body (concise and self-contained; put large outputs in "
                        "workspace files and share their paths)."
                    )
                ),
            ],
            ctx: Context,
            references: Annotated[
                list[int] | None,
                Field(
                    description=(
                        "Optional list of earlier message sequence numbers that this message builds on or cites."
                    )
                ),
            ] = None,
            supersedes: Annotated[
                int | None,
                Field(
                    description=(
                        "Optional sequence number of an earlier message that this message corrects or replaces; "
                        "automatically notifies the original author and any peer that read or referenced it."
                    )
                ),
            ] = None,
        ) -> str:
            peer_id = _CURRENT_PEER.get()
            if peer_id is None:
                raise ValueError("missing peer identity")
            idem_key = _CURRENT_IDEMPOTENCY_KEY.get()
            if idem_key is None:
                meta = getattr(ctx.request_context, "meta", None)
                if isinstance(meta, dict):
                    raw_key = meta.get("idempotency_key")
                    if isinstance(raw_key, str) and raw_key.strip():
                        idem_key = raw_key.strip()
            return await self._dispatch(
                peer_id,
                "send_message",
                {
                    "to": to,
                    "text": text,
                    "references": references,
                    "supersedes": supersedes,
                    "idempotency_key": idem_key,
                },
            )

        @mcp.tool(
            name="wait_messages",
            description=(
                "Wait for incoming messages from teammates. Returns immediately if unread messages "
                "are already waiting or if all other peers are idle/done."
            ),
        )
        async def wait_messages(
            timeout_s: Annotated[
                float,
                Field(
                    description=(
                        "Maximum seconds to wait before returning (0 for a non-blocking inbox check)."
                    )
                ),
            ] = default_timeout,
        ) -> str:
            peer_id = _CURRENT_PEER.get()
            if peer_id is None:
                raise ValueError("missing peer identity")
            return await self._dispatch(
                peer_id, "wait_messages", {"timeout_s": timeout_s}
            )

        @mcp.tool(
            name="read_messages",
            description=(
                "Read or search messages and silent blackboard notes on the shared team board "
                "starting after sequence number `after`. Optional filters: `query` (substring), "
                "`sender` (`peer_k`), `kind` (`message`, `note`, `final-response`), and "
                "`offset_chars` to continue reading a long message."
            ),
        )
        async def read_messages(
            after: Annotated[
                int,
                Field(
                    description="Return only entries with sequence number strictly greater than `after` (0 reads from the start)."
                ),
            ] = 0,
            limit: Annotated[
                int,
                Field(description="Maximum number of messages to return (1..200)."),
            ] = 50,
            offset_chars: Annotated[
                int,
                Field(
                    description="Character offset into the first returned message's body to continue reading a truncated entry."
                ),
            ] = 0,
            query: Annotated[
                str | None,
                Field(
                    description="Optional case-insensitive substring filter over message text."
                ),
            ] = None,
            sender: Annotated[
                str | None,
                Field(description="Optional sender filter (e.g. 'peer_0', 'peer_1')."),
            ] = None,
            kind: Annotated[
                str | None,
                Field(
                    description="Optional kind filter: 'message' (DM/broadcast), 'note' (board entry), or 'final-response'."
                ),
            ] = None,
        ) -> str:
            peer_id = _CURRENT_PEER.get()
            if peer_id is None:
                raise ValueError("missing peer identity")
            return await self._dispatch(
                peer_id,
                "read_messages",
                {
                    "after": after,
                    "limit": limit,
                    "offset_chars": offset_chars,
                    "query": query,
                    "sender": sender,
                    "kind": kind,
                },
            )

        @mcp.tool(
            name="claim_resource",
            description=(
                "Acquire or renew an exclusive lease on a canonical resource (such as a workspace "
                "file path like 'src/auth.py' or a test target) to avoid colliding edits with peers. "
                "Leases expire lazily if the owner goes inactive and transfer with any handoff note."
            ),
        )
        async def claim_resource(
            resource: Annotated[
                str,
                Field(
                    description="Canonical resource identifier (e.g. 'src/auth.py', 'tests/test_api.py')."
                ),
            ],
            note: Annotated[
                str | None,
                Field(
                    description="Optional brief note describing your intended edit or handoff context."
                ),
            ] = None,
        ) -> str:
            peer_id = _CURRENT_PEER.get()
            if peer_id is None:
                raise ValueError("missing peer identity")
            return await self._dispatch(
                peer_id, "claim_resource", {"resource": resource, "note": note}
            )

        @mcp.tool(
            name="release_resource",
            description=(
                "Release a resource lease that you currently own, optionally recording a handoff "
                "note for the next peer that claims it."
            ),
        )
        async def release_resource(
            resource: Annotated[
                str,
                Field(description="Canonical resource identifier to release."),
            ],
            note: Annotated[
                str | None,
                Field(
                    description="Optional handoff note summarizing changes made before release."
                ),
            ] = None,
        ) -> str:
            peer_id = _CURRENT_PEER.get()
            if peer_id is None:
                raise ValueError("missing peer identity")
            return await self._dispatch(
                peer_id, "release_resource", {"resource": resource, "note": note}
            )

        @mcp.tool(
            name="list_resources",
            description=(
                "List currently active (non-expired) canonical resource leases and their owners."
            ),
        )
        async def list_resources(
            prefix: Annotated[
                str | None,
                Field(
                    description="Optional prefix filter (e.g. 'src/') to restrict listed resources."
                ),
            ] = None,
        ) -> str:
            peer_id = _CURRENT_PEER.get()
            if peer_id is None:
                raise ValueError("missing peer identity")
            return await self._dispatch(peer_id, "list_resources", {"prefix": prefix})

        @mcp.tool(
            name="submit_final_answer",
            description=(
                "Optionally record the team's final response and conclude the current turn once "
                "the team's work is verified and complete. Any peer may call this."
            ),
        )
        async def submit_final_answer(
            answer: Annotated[
                str,
                Field(
                    description="The final verified response to return for this turn."
                ),
            ],
        ) -> str:
            peer_id = _CURRENT_PEER.get()
            if peer_id is None:
                raise ValueError("missing peer identity")
            return await self._dispatch(
                peer_id, "submit_final_answer", {"answer": answer}
            )

        if self.workspace_manager is not None:

            @mcp.tool(
                name="publish_workspace",
                description=(
                    "Merge your isolated workspace changes cleanly into the shared canonical "
                    "workspace. Rejects on conflict without corrupting shared files, and runs "
                    "the configured verification check (rolling back on failure) if enabled."
                ),
            )
            async def publish_workspace(
                message: Annotated[
                    str,
                    Field(
                        description="Optional short description of the changes being published."
                    ),
                ] = "",
                paths: Annotated[
                    list[str] | None,
                    Field(
                        description="Optional list of relative file or directory paths to publish (defaults to all modified/added/deleted files)."
                    ),
                ] = None,
            ) -> str:
                peer_id = _CURRENT_PEER.get()
                if peer_id is None:
                    raise ValueError("missing peer identity")
                return await self._dispatch(
                    peer_id,
                    "publish_workspace",
                    {"message": message, "paths": paths},
                )

        @mcp.custom_route(HEALTH_PATH, methods=["GET"])
        async def _health(_request: Any) -> PlainTextResponse:
            return PlainTextResponse("ok", headers={"Connection": "close"})

        inner_app = mcp.streamable_http_app(
            streamable_http_path="/mcp",
            json_response=True,
            stateless_http=True,
            transport_security=TransportSecuritySettings(
                enable_dns_rebinding_protection=False
            ),
        )

        bus = self.bus

        async def app(scope: dict[str, Any], receive: Any, send: Any) -> None:
            if scope["type"] != "http":
                await inner_app(scope, receive, send)
                return
            path = str(scope.get("path", "")).rstrip("/")
            if path.startswith("/mcp/"):
                peer_id = path[len("/mcp/") :]
                if peer_id not in bus.peers:
                    resp = PlainTextResponse("unknown team peer", status_code=404)
                    await resp(scope, receive, send)
                    return
                query_bytes = scope.get("query_string") or b""
                if scope.get(
                    "method"
                ) == "POST" and b"drain_inbox=1" in query_bytes.split(b"&"):
                    if bus.closed or bus.turn_paused:
                        resp = PlainTextResponse("", status_code=204)
                        await resp(scope, receive, send)
                        return
                    async with self._peer_delivery_locks.setdefault(
                        peer_id, asyncio.Lock()
                    ):
                        if bus.closed or bus.turn_paused:
                            resp = PlainTextResponse("", status_code=204)
                            await resp(scope, receive, send)
                            return
                        unread = bus.drain_unread(peer_id, record_delivery=False)
                        if not unread:
                            resp = PlainTextResponse("", status_code=204)
                            await resp(scope, receive, send)
                            return
                        rendered, included, _ = format_messages_bounded(
                            unread,
                            max_bytes=bus.max_response_bytes,
                            preview_chars=bus.notification_preview_chars,
                            superseded_by=bus.superseded_by,
                        )
                        peer_state = bus.peers[peer_id]
                        added_seqs = {
                            m.seq
                            for m in included
                            if m.seq not in peer_state.delivered_seqs
                        }
                        added_senders = {
                            m.sender_node
                            for m in included
                            if m.seq in added_seqs
                            and m.sender != peer_id
                            and m.sender_node is not None
                            and m.sender_node not in peer_state.delivered_senders
                        }
                        added_readers = {
                            m.seq
                            for m in included
                            if m.sender != peer_id
                            and peer_id not in bus.readers_by_seq.get(m.seq, ())
                        }
                        bus.mark_delivered(peer_id, included)
                        if len(included) < len(unread):
                            bus.requeue_unread(peer_id, unread[len(included) :])
                        resp = PlainTextResponse(
                            rendered,
                            status_code=200,
                            headers={"X-VF-Team-Inbox": "1"},
                        )
                        try:
                            await resp(scope, receive, send)
                        except BaseException:
                            peer_state.delivered_seqs.difference_update(added_seqs)
                            still_needed_senders = {
                                m.sender_node
                                for seq in peer_state.delivered_seqs
                                if (m := bus.messages_by_seq.get(seq)) is not None
                                and m.sender != peer_id
                                and m.sender_node is not None
                            }
                            peer_state.delivered_senders.difference_update(
                                added_senders - still_needed_senders
                            )
                            for seq in added_readers:
                                readers = bus.readers_by_seq.get(seq)
                                if readers is not None:
                                    readers.discard(peer_id)
                            bus.requeue_unread(peer_id, included)
                            raise
                    return
                rewritten = {**scope, "path": "/mcp", "raw_path": b"/mcp"}
                idem_key: str | None = None
                for k, v in scope.get("headers") or ():
                    if k.lower() == b"x-idempotency-key":
                        idem_key = v.decode("utf-8", errors="ignore").strip() or None
                        break
                token = _CURRENT_PEER.set(peer_id)
                idem_token = _CURRENT_IDEMPOTENCY_KEY.set(idem_key)
                try:
                    await inner_app(rewritten, receive, send)
                finally:
                    _CURRENT_IDEMPOTENCY_KEY.reset(idem_token)
                    _CURRENT_PEER.reset(token)
                return
            await inner_app(scope, receive, send)

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.bind(("127.0.0.1", 0))
        self.port = int(sock.getsockname()[1])
        self._sock = sock

        config = uvicorn.Config(
            app,
            host="127.0.0.1",
            port=self.port,
            log_level="error",
            access_log=False,
        )
        server = _NoSignalServer(config)
        self._server = server
        self._serve_task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            while not server.started:
                if self._serve_task.done():
                    exc = self._serve_task.exception()
                    raise RuntimeError(f"TeamMCPServer failed to start: {exc}") from exc
                await asyncio.sleep(0.01)
        except BaseException:
            await self.stop()
            raise

    async def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._serve_task is not None:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(self._serve_task, timeout=5.0)
            self._serve_task = None
        if self._sock is not None:
            with contextlib.suppress(OSError):
                self._sock.close()
            self._sock = None
        self._server = None

    async def _dispatch(self, peer_id: str, name: str, args: dict[str, Any]) -> str:
        if name == "send_message":
            to = str(args.get("to", ""))
            text = str(args.get("text", ""))
            raw_refs = args.get("references")
            norm_refs: tuple[int, ...] = (
                tuple(dict.fromkeys(int(r) for r in raw_refs)) if raw_refs else ()
            )
            raw_sup = args.get("supersedes")
            norm_sup: int | None = int(raw_sup) if raw_sup is not None else None
            payload_key: _IdempotencyPayload = (to, text, norm_refs, norm_sup)

            idem_raw = args.get("idempotency_key")
            idem_key = str(idem_raw) if idem_raw else None
            if idem_key is not None:
                while True:
                    cached = self._idempotent_responses.get((peer_id, idem_key))
                    if cached is not None:
                        prev_payload, cached_resp = cached
                        if prev_payload == payload_key:
                            return cached_resp
                        raise ValueError(
                            f"idempotency key {idem_key!r} reused with different payload"
                        )
                    inflight = self._inflight_responses.get((peer_id, idem_key))
                    if inflight is None:
                        break
                    prev_payload, fut = inflight
                    if prev_payload != payload_key:
                        raise ValueError(
                            f"idempotency key {idem_key!r} reused with different payload"
                        )
                    try:
                        return await asyncio.shield(fut)
                    except _RetryIdempotentDispatch:
                        continue

            resp_fut: asyncio.Future[str] | None = None
            if idem_key is not None:
                resp_fut = asyncio.get_running_loop().create_future()
                self._inflight_responses[(peer_id, idem_key)] = (payload_key, resp_fut)
            pending_piggyback: list[TeamMessage] = []
            try:
                msg, recipients, piggyback = await self.bus.send_message(
                    peer_id,
                    to,
                    text,
                    references=norm_refs or None,
                    supersedes=norm_sup,
                    record_delivery=False,
                    idempotency_key=idem_key,
                )
                pending_piggyback = piggyback
                receipt_obj: dict[str, Any] = {
                    "ok": True,
                    "seq": msg.seq,
                    "to": "board" if msg.to == "board" else recipients,
                    "kind": msg.kind,
                    "delivered": len(recipients),
                }
                if msg.references:
                    receipt_obj["references"] = list(msg.references)
                if msg.supersedes is not None:
                    receipt_obj["supersedes"] = msg.supersedes
                    receipt_obj["notified"] = recipients
                receipt = json.dumps(receipt_obj)
                if len(receipt.encode("utf-8")) > self.bus.max_response_bytes:
                    # Keep the receipt compact even with large reference/recipient lists.
                    if "references" in receipt_obj:
                        receipt_obj["references"] = list(msg.references[:10])
                        receipt_obj["references_count"] = len(msg.references)
                    if "notified" in receipt_obj:
                        receipt_obj["notified"] = recipients[:10]
                    if isinstance(receipt_obj["to"], list) and len(recipients) > 10:
                        receipt_obj["to"] = recipients[:10]
                    receipt = json.dumps(receipt_obj)
                if piggyback:
                    async with self._peer_delivery_locks.setdefault(
                        peer_id, asyncio.Lock()
                    ):
                        remaining_budget = (
                            self.bus.max_response_bytes
                            - len(receipt.encode("utf-8"))
                            - 2
                        )
                        if remaining_budget > 0:
                            rendered, included, _ = format_messages_bounded(
                                piggyback,
                                max_bytes=remaining_budget,
                                preview_chars=self.bus.notification_preview_chars,
                                superseded_by=self.bus.superseded_by,
                            )
                            candidate = f"{receipt}\n\n{rendered}" if included else ""
                            if (
                                included
                                and len(candidate.encode("utf-8"))
                                <= self.bus.max_response_bytes
                            ):
                                self.bus.mark_delivered(peer_id, included)
                                if len(included) < len(piggyback):
                                    self.bus.requeue_unread(
                                        peer_id, piggyback[len(included) :]
                                    )
                                pending_piggyback = []
                                response = candidate
                            else:
                                self.bus.requeue_unread(peer_id, piggyback)
                                pending_piggyback = []
                                response = receipt
                        else:
                            self.bus.requeue_unread(peer_id, piggyback)
                            pending_piggyback = []
                            response = receipt
                else:
                    response = receipt
                if idem_key is not None:
                    self._idempotent_responses[(peer_id, idem_key)] = (
                        payload_key,
                        response,
                    )
                    self._inflight_responses.pop((peer_id, idem_key), None)
                    if resp_fut is not None and not resp_fut.done():
                        resp_fut.set_result(response)
                return response
            except asyncio.CancelledError:
                if pending_piggyback:
                    self.bus.requeue_unread(peer_id, pending_piggyback)
                if idem_key is not None:
                    self._inflight_responses.pop((peer_id, idem_key), None)
                    if resp_fut is not None and not resp_fut.done():
                        resp_fut.set_exception(_RetryIdempotentDispatch())
                        resp_fut.exception()
                raise
            except BaseException as exc:
                if pending_piggyback:
                    self.bus.requeue_unread(peer_id, pending_piggyback)
                if idem_key is not None:
                    self._inflight_responses.pop((peer_id, idem_key), None)
                    if resp_fut is not None and not resp_fut.done():
                        resp_fut.set_exception(exc)
                        resp_fut.exception()
                raise

        if name == "wait_messages":
            timeout_raw = args.get("timeout_s")
            timeout_s = None if timeout_raw is None else float(timeout_raw)
            messages, status = await self.bus.wait_messages(
                peer_id, timeout_s=timeout_s, record_delivery=False
            )
            if messages:
                delivery_committed = False
                try:
                    async with self._peer_delivery_locks.setdefault(
                        peer_id, asyncio.Lock()
                    ):
                        rendered, included, _ = format_messages_bounded(
                            messages,
                            max_bytes=self.bus.max_response_bytes,
                            preview_chars=self.bus.notification_preview_chars,
                            superseded_by=self.bus.superseded_by,
                        )
                        self.bus.mark_delivered(peer_id, included)
                        if len(included) < len(messages):
                            self.bus.requeue_unread(peer_id, messages[len(included) :])
                        delivery_committed = True
                        return rendered
                except BaseException:
                    if not delivery_committed:
                        self.bus.requeue_unread(peer_id, messages)
                    raise
            if status == "quiescent":
                return "No new messages. All other peers are currently idle, waiting, or finished."
            if status == "closed":
                return "Team run is concluding; no further messages will arrive."
            return "No new messages arrived before timeout."

        if name == "read_messages":
            after = int(args.get("after", 0))
            limit = int(args.get("limit", 50))
            offset_chars = max(0, int(args.get("offset_chars", 0)))
            query = str(args["query"]) if args.get("query") else None
            sender = str(args["sender"]) if args.get("sender") else None
            kind = str(args["kind"]) if args.get("kind") else None
            async with self._peer_delivery_locks.setdefault(peer_id, asyncio.Lock()):
                messages = self.bus.read_messages(
                    peer_id,
                    after=after,
                    limit=limit,
                    query=query,
                    sender=sender,
                    kind=kind,
                    record_delivery=False,
                )
                if not messages:
                    return f"No matching messages after seq {after}."
                filters = {
                    k: v
                    for k, v in (
                        ("query", query),
                        ("sender", sender),
                        ("kind", kind),
                    )
                    if v is not None
                }
                rendered, included, _ = format_messages_bounded(
                    messages,
                    max_bytes=self.bus.max_response_bytes,
                    offset_chars=offset_chars,
                    continuation_filters=filters or None,
                    superseded_by=self.bus.superseded_by,
                )
                self.bus.mark_delivered(peer_id, included)
                return rendered

        if name == "claim_resource":
            resource = str(args.get("resource", ""))
            note = args.get("note")
            return json.dumps(
                self.bus.claim_resource(
                    peer_id, resource, note=None if note is None else str(note)
                )
            )

        if name == "release_resource":
            resource = str(args.get("resource", ""))
            note = args.get("note")
            return json.dumps(
                self.bus.release_resource(
                    peer_id, resource, note=None if note is None else str(note)
                )
            )

        if name == "list_resources":
            prefix = args.get("prefix")
            return json.dumps(
                {
                    "resources": self.bus.list_resources(
                        prefix=None if prefix is None else str(prefix)
                    )
                }
            )

        if name == "submit_final_answer":
            answer = str(args.get("answer", ""))
            return json.dumps(self.bus.submit_final_answer(peer_id, answer))

        if name == "publish_workspace":
            if self.workspace_manager is None:
                raise ValueError(
                    "publish_workspace is only available when workspace_mode='isolated'"
                )
            message = str(args.get("message", ""))
            raw_paths = args.get("paths")
            paths = list(raw_paths) if raw_paths is not None else None
            self.bus._touch_peer_leases(peer_id)
            return json.dumps(
                await self.workspace_manager.publish(
                    peer_id, message=message, paths=paths
                )
            )

        raise ValueError(f"unknown team tool {name!r}")


def format_turn_jsonl(node_idx: int, peer_id: str, message: Any) -> str:
    """Serialize one committed turn message into a compact JSONL line for peer inspection."""
    payload: dict[str, Any] = {
        "node": node_idx,
        "peer": peer_id,
        "role": getattr(message, "role", "assistant"),
        "content": getattr(message, "content", None),
    }
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        payload["tool_calls"] = [
            {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
            for tc in tool_calls
        ]
    return json.dumps(payload, ensure_ascii=False) + "\n"
