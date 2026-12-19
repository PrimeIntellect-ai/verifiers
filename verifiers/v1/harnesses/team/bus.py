"""In-process team message bus and Streamable HTTP MCP server for `TeamHarness`."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import dataclasses
import json
import socket
import time
from collections.abc import Awaitable, Callable
from typing import Annotated, Any, Literal

import uvicorn
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import Field
from starlette.responses import PlainTextResponse

from verifiers.v1.harnesses.team.prompts import format_messages_bounded
from verifiers.v1.interception.tunnel.base import HEALTH_PATH
from verifiers.v1.utils.logging import get_logger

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
    ts: float = dataclasses.field(default_factory=time.time)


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
    """Async message bus, wake coordinator, and causal-edge tracker for an N-peer team."""

    def __init__(
        self,
        peer_ids: list[str],
        *,
        max_message_bytes: int = 16_384,
        notification_preview_chars: int = 1000,
        max_response_bytes: int = 12_000,
        default_wait_timeout_s: float = 60.0,
        push_hook: PushHook | None = None,
    ) -> None:
        if not peer_ids:
            raise ValueError("TeamBus requires at least one peer")
        self.peer_ids = list(peer_ids)
        self.lead_id = peer_ids[0]
        self.max_message_bytes = max_message_bytes
        self.notification_preview_chars = notification_preview_chars
        self.max_response_bytes = max_response_bytes
        self.default_wait_timeout_s = default_wait_timeout_s
        self._push_hook = push_hook
        self.peers: dict[str, PeerState] = {pid: PeerState(pid) for pid in peer_ids}
        self.history: list[TeamMessage] = []
        self._seq = 0
        self.closed = False
        self.turn_paused = False
        self.dms = 0
        self.broadcasts = 0
        self.notes = 0
        self._idempotency: dict[
            tuple[str, str],
            tuple[str, str, TeamMessage, list[str], list[TeamMessage]],
        ] = {}
        self._inflight_idempotency: dict[
            tuple[str, str],
            tuple[
                str,
                str,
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

    def _all_others_quiescent(self, peer_id: str) -> bool:
        """True when every peer other than `peer_id` is waiting, idle, or done."""
        return all(
            other.status in ("waiting", "idle", "done")
            for pid, other in self.peers.items()
            if pid != peer_id
        )

    def _notify_quiescent_waiters(self) -> None:
        """Wake any waiting peer if no other peer is actively working anymore."""
        for pid, state in self.peers.items():
            if state.status == "waiting" and (
                self.closed or self.turn_paused or self._all_others_quiescent(pid)
            ):
                state.wake_event.set()

    def set_status(self, peer_id: str, status: PeerStatus) -> None:
        state = self._require_peer(peer_id)
        state.status = status
        if status in ("idle", "done", "waiting"):
            self._notify_quiescent_waiters()

    def pause_turn(self) -> None:
        """End the current outer turn and release waiting/idle peer runners without closing the bus."""
        self.turn_paused = True
        for state in self.peers.values():
            state.wake_event.set()

    def resume_turn(self) -> None:
        """Begin a follow-up outer turn on the existing bus while preserving history and inboxes."""
        self.turn_paused = False
        for state in self.peers.values():
            if not state.unread:
                state.wake_event.clear()

    def close(self) -> None:
        """Signal team shutdown and wake every waiting/idle peer immediately."""
        self.closed = True
        self.turn_paused = True
        for state in self.peers.values():
            state.wake_event.set()

    def record_turn_committed(self, peer_id: str, node: int) -> int | None:
        """Record a committed model turn for `peer_id`; return its previous node index."""
        state = self._require_peer(peer_id)
        prev = state.last_node
        if state.root_node is None:
            state.root_node = node
        state.last_node = node
        state.turns += 1
        return prev

    def snapshot_delivered_senders(self, peer_id: str) -> set[int]:
        """Snapshot sender nodes delivered to `peer_id` before its model call starts."""
        return set(self._require_peer(peer_id).delivered_senders)

    def ack_delivered_senders(self, peer_id: str, senders: set[int]) -> None:
        """Remove committed sender nodes after `peer_id`'s model turn commits."""
        if senders:
            self._require_peer(peer_id).delivered_senders.difference_update(senders)

    def requeue_unread(self, peer_id: str, messages: list[TeamMessage]) -> None:
        """Push budget-deferred messages back to the front of `peer_id`'s unread inbox."""
        if not messages:
            return
        state = self._require_peer(peer_id)
        existing_seqs = {m.seq for m in state.unread}
        to_prepend = [m for m in messages if m.seq not in existing_seqs]
        if not to_prepend:
            return
        state.unread = [*to_prepend, *state.unread]
        state.wake_event.set()

    def mark_delivered(self, peer_id: str, messages: list[TeamMessage]) -> None:
        """Mark `messages` as read/delivered and record sender nodes for `agent_message` edges."""
        if not messages:
            return
        state = self._require_peer(peer_id)
        seen_seqs = {m.seq for m in messages}
        if state.unread:
            state.unread = [m for m in state.unread if m.seq not in seen_seqs]
        for msg in messages:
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

    async def send_message(
        self,
        sender: str,
        to: str,
        text: str,
        *,
        kind: MessageKind = "message",
        sender_node: int | None = None,
        record_delivery: bool = True,
        idempotency_key: str | None = None,
    ) -> tuple[TeamMessage, list[str], list[TeamMessage]]:
        """Route a message to one peer, `"all"` (broadcast), or `"board"` (silent blackboard note).

        Returns `(message, recipient_ids, piggybacked_unread_for_sender)`.
        When `idempotency_key` is repeated by `sender` with the same `(to, text)`,
        the original message is returned without double-posting or re-notifying.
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
            # Harness-generated final-response / notice messages must never abort a rollout.
            suffix = "\n[truncated]"
            budget = max(64, self.max_message_bytes - len(suffix.encode("utf-8")))
            text = encoded[:budget].decode("utf-8", errors="ignore") + suffix

        if idempotency_key:
            cached = self._idempotency.get((sender, idempotency_key))
            if cached is not None:
                prev_to, prev_text, prev_msg, prev_recipients, prev_piggyback = cached
                if prev_to != to or prev_text != text:
                    raise ValueError(
                        f"idempotency key {idempotency_key!r} reused with different payload"
                    )
                return prev_msg, list(prev_recipients), list(prev_piggyback)
            inflight = self._inflight_idempotency.get((sender, idempotency_key))
            if inflight is not None:
                prev_to, prev_text, fut = inflight
                if prev_to != to or prev_text != text:
                    raise ValueError(
                        f"idempotency key {idempotency_key!r} reused with different payload"
                    )
                prev_msg, prev_recipients, prev_piggyback = await asyncio.shield(fut)
                return prev_msg, list(prev_recipients), list(prev_piggyback)

        effective_kind: MessageKind = kind
        if to == "board":
            recipients: list[str] = []
            if kind == "message":
                effective_kind = "note"
                self.notes += 1
        elif to == "all":
            recipients = [pid for pid in self.peer_ids if pid != sender]
            if kind == "message":
                self.broadcasts += 1
        else:
            if to == sender:
                raise ValueError(f"cannot send a message to yourself ({sender!r})")
            self._require_peer(to)
            recipients = [to]
            if kind == "message":
                self.dms += 1

        inflight_fut: (
            asyncio.Future[tuple[TeamMessage, list[str], list[TeamMessage]]] | None
        ) = None
        if idempotency_key:
            inflight_fut = asyncio.get_running_loop().create_future()
            self._inflight_idempotency[(sender, idempotency_key)] = (
                to,
                text,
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
        )
        self.history.append(msg)
        if effective_kind in ("message", "note"):
            sender_state.sent_count += 1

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
                    target.delivered_seqs.add(msg.seq)
                    if msg.sender_node is not None:
                        target.delivered_senders.add(msg.sender_node)
                else:
                    target.unread.append(msg)
                    target.wake_event.set()
                delivered_idx = idx + 1
        except BaseException:
            # Never leave a posted message partially routed if cancelled mid-push:
            # queue it synchronously for any remaining recipients before propagating.
            for rem_id in recipients[delivered_idx:]:
                rem_target = self.peers[rem_id]
                rem_target.unread.append(msg)
                rem_target.wake_event.set()
            if idempotency_key:
                self._idempotency[(sender, idempotency_key)] = (
                    to,
                    text,
                    msg,
                    list(recipients),
                    [],
                )
                self._inflight_idempotency.pop((sender, idempotency_key), None)
                if inflight_fut is not None and not inflight_fut.done():
                    inflight_fut.set_result((msg, list(recipients), []))
            raise

        # Piggyback unread messages for the sender on normal send_message calls so
        # active peers receive teammate updates without burning extra polling turns.
        piggyback = (
            self.drain_unread(sender, record_delivery=record_delivery)
            if kind == "message"
            else []
        )
        if idempotency_key:
            self._idempotency[(sender, idempotency_key)] = (
                to,
                text,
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
        """Park an idle teammate until a message arrives for it, the turn pauses, or the team closes."""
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
            and (m.to in ("all", "board") or m.to == peer_id or m.sender == peer_id)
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
        return {
            "size": size,
            "messages_sent": messages_sent,
            "dms": self.dms,
            "broadcasts": self.broadcasts,
            "notes": self.notes,
            "silent_peers": silent_peers,
            "silent_peer_rate": len(silent_peers) / size if size > 1 else 0.0,
            "silent_team": messages_sent == 0 if size > 1 else False,
            "wake_ups": sum(st.wake_ups for st in self.peers.values()),
            "peer_turns": {pid: st.turns for pid, st in self.peers.items()},
            "peer_roots": {
                pid: st.root_node
                for pid, st in self.peers.items()
                if st.root_node is not None
            },
        }


class _RetryIdempotentDispatch(Exception):
    """Internal signal telling an overlapping retry to re-run after caller 1 was cancelled."""


class TeamMCPServer:
    """In-process Streamable HTTP MCP server serving peer-scoped `/mcp/{peer_id}` routes."""

    def __init__(self, bus: TeamBus) -> None:
        self.bus = bus
        self._sock: socket.socket | None = None
        self._server: uvicorn.Server | None = None
        self._serve_task: asyncio.Task | None = None
        self.port: int = 0
        self._idempotent_responses: dict[tuple[str, str], tuple[str, str, str]] = {}
        self._inflight_responses: dict[
            tuple[str, str], tuple[str, str, asyncio.Future[str]]
        ] = {}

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
                "Returns a delivery receipt plus any unread messages waiting for you."
            ),
        )
        async def send_message(
            to: Annotated[
                str,
                Field(
                    description=(
                        "Recipient: one peer id (e.g. 'peer_0', 'peer_1'), "
                        "'all' (broadcast to every other peer), or 'board' (silent shared "
                        "blackboard note that does not interrupt or wake peers)."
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
                    description="Optional kind filter: 'message' (DM/broadcast), 'note' (board entry), or 'final-response' (teammate completion reply)."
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

        @mcp.custom_route(HEALTH_PATH, methods=["GET"])
        async def _health(_request: Any) -> PlainTextResponse:
            return PlainTextResponse("ok", headers={"Connection": "close"})

        # Reached via localhost, proxy_mcp, or sandbox tunnel (never a browser);
        # matches `verifiers/v1/mcp/server.py`.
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
                    unread = bus.drain_unread(peer_id, record_delivery=False)
                    if not unread:
                        resp = PlainTextResponse("", status_code=204)
                        await resp(scope, receive, send)
                        return
                    rendered, included, _ = format_messages_bounded(
                        unread,
                        max_bytes=bus.max_response_bytes,
                        preview_chars=bus.notification_preview_chars,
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
                        peer_state.delivered_senders.difference_update(added_senders)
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
        server = uvicorn.Server(config)
        server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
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
            idem_raw = args.get("idempotency_key")
            idem_key = str(idem_raw) if idem_raw else None
            if idem_key is not None:
                while True:
                    cached = self._idempotent_responses.get((peer_id, idem_key))
                    if cached is not None:
                        prev_to, prev_text, cached_resp = cached
                        if prev_to == to and prev_text == text:
                            return cached_resp
                        raise ValueError(
                            f"idempotency key {idem_key!r} reused with different payload"
                        )
                    inflight = self._inflight_responses.get((peer_id, idem_key))
                    if inflight is None:
                        break
                    prev_to, prev_text, fut = inflight
                    if prev_to != to or prev_text != text:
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
                self._inflight_responses[(peer_id, idem_key)] = (to, text, resp_fut)
            try:
                msg, recipients, piggyback = await self.bus.send_message(
                    peer_id, to, text, record_delivery=False, idempotency_key=idem_key
                )
                receipt = json.dumps(
                    {
                        "ok": True,
                        "seq": msg.seq,
                        "to": "board" if msg.to == "board" else recipients,
                        "kind": msg.kind,
                        "delivered": len(recipients),
                    }
                )
                if piggyback:
                    remaining_budget = max(
                        512,
                        self.bus.max_response_bytes - len(receipt.encode("utf-8")) - 2,
                    )
                    rendered, included, _ = format_messages_bounded(
                        piggyback,
                        max_bytes=remaining_budget,
                        preview_chars=self.bus.notification_preview_chars,
                    )
                    self.bus.mark_delivered(peer_id, included)
                    if len(included) < len(piggyback):
                        self.bus.requeue_unread(peer_id, piggyback[len(included) :])
                    response = f"{receipt}\n\n{rendered}"
                else:
                    response = receipt
                if idem_key is not None:
                    self._idempotent_responses[(peer_id, idem_key)] = (
                        to,
                        text,
                        response,
                    )
                    self._inflight_responses.pop((peer_id, idem_key), None)
                    if resp_fut is not None and not resp_fut.done():
                        resp_fut.set_result(response)
                return response
            except asyncio.CancelledError:
                if idem_key is not None:
                    self._inflight_responses.pop((peer_id, idem_key), None)
                    if resp_fut is not None and not resp_fut.done():
                        resp_fut.set_exception(_RetryIdempotentDispatch())
                        resp_fut.exception()
                raise
            except BaseException as exc:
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
                rendered, included, _ = format_messages_bounded(
                    messages,
                    max_bytes=self.bus.max_response_bytes,
                    preview_chars=self.bus.notification_preview_chars,
                )
                self.bus.mark_delivered(peer_id, included)
                if len(included) < len(messages):
                    self.bus.requeue_unread(peer_id, messages[len(included) :])
                return rendered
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
                for k, v in (("query", query), ("sender", sender), ("kind", kind))
                if v is not None
            }
            rendered, included, _ = format_messages_bounded(
                messages,
                max_bytes=self.bus.max_response_bytes,
                offset_chars=offset_chars,
                continuation_filters=filters or None,
            )
            self.bus.mark_delivered(peer_id, included)
            return rendered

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
