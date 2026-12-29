"""Meta-harness running a symmetric peer-to-peer team of N wakeable peers over any inner harness.

Each rollout runs `size` concurrent, symmetric sessions of the inner harness (`peer_0 ..
peer_{N-1}`) inside one shared `Rollout`, one `Runtime`, and one multi-branch `Trace`:

- Every peer connects to the interception server at `{endpoint}/team/{peer_id}/v1` and gets
  a peer-scoped `team` MCP tool server (`send_message`, `wait_messages`, `read_messages`,
  `claim_resource`, `release_resource`, `list_resources`, `submit_final_answer`, plus
  `publish_workspace` when `workspace_mode="isolated"`).
- Incoming messages push directly into active peers via `steer("notice:...")` when the inner
  harness supports steering, drain automatically after each tool turn via `?drain_inbox=1`
  for built-in chat harnesses (`bash`, `null`), and piggyback on `send_message` / unblock
  `wait_messages`.
- Messages support `references` and `supersedes`; superseding an earlier message automatically
  notifies the original author and any peer that read or referenced it (even on `"board"`).
- Canonical resource leases (`claim_resource` / `release_resource` / `list_resources`) use
  deterministic lazy expiry (modeled clock when present, otherwise committed team turns).
- Optional generalized workspace isolation (`workspace_mode="isolated"`) gives each peer an
  isolated git worktree (for clean git repos) or hash-tracked snapshot directory (for non-git
  or dirty workspaces), with conflict-checked `publish_workspace` and optional rollback gate.
- Any peer that finishes a turn without tool calls parks idle at zero inference cost and
  wakes on its own trace branch if messaged; the outer turn concludes automatically once all
  peers reach global quiescence or any peer calls `submit_final_answer`.
- Exact `continuation` and `agent_message` `ParentLink` edges are attached on commit so
  modeled-clock and critical-path metrics work natively across every inner harness.
"""

from __future__ import annotations

import asyncio
import contextlib
import shlex
import weakref
from functools import cached_property
from typing import TYPE_CHECKING, Any, Literal, cast
from urllib.parse import urlsplit

from pydantic import Field, FiniteFloat, SerializeAsAny, model_validator

from verifiers.v1 import graph
from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.harness import DialectName, HarnessConfig
from verifiers.v1.harness import Harness, HarnessSession
from verifiers.v1.harnesses.bash import BashHarnessConfig
from verifiers.v1.harnesses.team.bus import (
    ClockFn,
    TeamBus,
    TeamMCPServer,
    TeamMessage,
    format_turn_jsonl,
)
from verifiers.v1.harnesses.team.prompts import (
    format_message,
    format_messages_bounded,
    render_team_prompt,
)
from verifiers.v1.harnesses.team.workspace import TeamWorkspaceManager
from verifiers.v1.runtimes import ProgramResult, Runtime
from verifiers.v1.semantic import ParentLink
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace
from verifiers.v1.types import (
    AssistantMessage,
    Message,
    Messages,
    UserMessage,
    content_text,
)
from verifiers.v1.utils.logging import get_logger

if TYPE_CHECKING:
    from verifiers.v1.session import RolloutSession

logger = get_logger(__name__)

WorkspaceMode = Literal["shared", "isolated"]


class TeamHarnessConfig(HarnessConfig):
    """Configuration for a symmetric peer-to-peer team of N peers wrapping any inner harness."""

    id: str = "team"
    size: int = Field(2, ge=1)
    """Number of symmetric peers (`peer_0 .. peer_{N-1}`). `size=1` runs the inner harness
    directly as a solo baseline without team MCP or prompt overhead."""
    harness: SerializeAsAny[HarnessConfig] = Field(default_factory=BashHarnessConfig)
    """Inner harness config executed by every peer in the team."""
    isolated_home: bool = True
    """Give each peer its own `$HOME`, `$XDG_CONFIG_HOME`, `$XDG_STATE_HOME`, `$XDG_CACHE_HOME`,
    and `$TMPDIR` under a rollout temp directory."""
    peer_transcripts: bool = True
    """Mirror each peer's committed turns to read-only JSONL files under a rollout temp
    directory so peers can inspect teammates' findings and tool outputs without polluting
    the workspace."""
    wait_timeout_s: FiniteFloat = Field(60.0, gt=0)
    """Default timeout (seconds) for `wait_messages` when omitted by a peer."""
    max_message_bytes: int = Field(16_384, ge=256)
    """Maximum UTF-8 byte length of a single `send_message` body."""
    notification_preview_chars: int = Field(1000, ge=100)
    """Maximum characters shown per message body in push notices, piggybacked unreads,
    `wait_messages`, and wake turns; peers can call `read_messages` for the full body."""
    max_response_bytes: int = Field(12_000, ge=1024)
    """Maximum UTF-8 byte budget for any single team MCP tool response or wake payload."""
    wake_idle_peers: bool = True
    """Park peers idle after completing a turn without tool calls so later messages or
    superseding updates can wake them on their own branch (falls back cleanly if absent)."""
    resource_lease_seconds: FiniteFloat | None = Field(120.0, gt=0)
    """Idle lease TTL in deterministic modeled-clock seconds when the session provides a
    clock; otherwise falls back to `resource_lease_turns`."""
    resource_lease_turns: int = Field(8, ge=1)
    """Deterministic fallback idle lease TTL measured in total team committed turns when
    no modeled clock is attached to the rollout session."""
    workspace_mode: WorkspaceMode = "shared"
    """`"shared"` (default): all peers share the canonical workspace directory. `"isolated"`:
    each peer gets an isolated git worktree or hash-tracked snapshot and publishes merged
    changes back via `publish_workspace`."""
    publish_check_cmd: str | None = None
    """Optional shell verification command run inside the canonical workspace during
    `publish_workspace` (requires `workspace_mode="isolated"`); rolls back on non-zero exit."""
    peer_prompt: str | None = None
    """Optional custom team-coordination prompt template formatted with `{peer_id}`,
    `{peers}`, `{size}`, `{transcripts_dir}`, `{workspace_mode}`, and `{peer_workspace}`."""

    @model_validator(mode="before")
    @classmethod
    def _resolve_inner_harness(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("harness") is not None:
            from verifiers.v1.utils.loaders import (
                harness_config_type,
                narrow_plugin_field,
            )

            narrow_plugin_field(data, "harness", harness_config_type, "bash")
        return data

    @model_validator(mode="after")
    def _validate_team_config(self) -> TeamHarnessConfig:
        if isinstance(self.harness, TeamHarnessConfig) or self.harness.id == "team":
            raise ValueError(
                "TeamHarnessConfig.harness cannot nest another 'team' harness"
            )
        if self.publish_check_cmd is not None and self.workspace_mode != "isolated":
            raise ValueError(
                "TeamHarnessConfig.publish_check_cmd requires workspace_mode='isolated'"
            )
        return self


def _peer_endpoint(endpoint: str, peer_id: str) -> str:
    """Insert `/team/{peer_id}` before the trailing `/v1` segment of an interception endpoint."""
    stripped = endpoint.rstrip("/")
    if stripped.endswith("/v1"):
        base = stripped[: -len("/v1")].rstrip("/")
        return f"{base}/team/{peer_id}/v1"
    return f"{stripped}/team/{peer_id}"


def _peer_tool_interception_url(url: str | None, peer_id: str) -> str | None:
    if not url:
        return None
    stripped = url.rstrip("/")
    if stripped.endswith("/tool"):
        base = stripped[: -len("/tool")].rstrip("/")
        return f"{base}/team/{peer_id}/tool"
    return url


def _rewrite_proxy_origin(proxied_url: str, harness_base: str) -> str:
    """Preserve `/mcp/{capability}` from `proxy_mcp` on the harness-reachable base URL."""
    parts = urlsplit(proxied_url)
    suffix = parts.path + (f"?{parts.query}" if parts.query else "")
    return f"{harness_base.rstrip('/')}{suffix}"


def _append_role_prompt(inner: Harness, data: TaskData, role_block: str) -> TaskData:
    """Append the short peer role block at the end of the prompt to maximize KV-cache sharing."""
    if inner.APPENDS_SYSTEM_PROMPT:
        system = (
            f"{data.system_prompt}\n\n{role_block}"
            if data.system_prompt
            else role_block
        )
        return data.model_copy(update={"system_prompt": system})
    if isinstance(data.prompt, str):
        return data.model_copy(update={"prompt": f"{data.prompt}\n\n{role_block}"})
    if isinstance(data.prompt, list):
        return data.model_copy(
            update={"prompt": [*data.prompt, UserMessage(content=role_block)]}
        )
    return data


def _extract_peer_reply(trace: Trace, node_idx: int | None) -> str:
    if node_idx is None or not (0 <= node_idx < len(trace.nodes)):
        return ""
    msg = trace.nodes[node_idx].message
    if isinstance(msg, AssistantMessage):
        return content_text(msg.content).strip()
    return ""


def _merge_skills(outer: list[Any], inner: list[Any]) -> list[Any]:
    """Merge outer (task/team) and inner harness skills preserving order without duplicates."""
    merged: list[Any] = []
    for skill in (*outer, *inner):
        if skill not in merged:
            merged.append(skill)
    return merged


def _resolve_session_clock(rollout_session: RolloutSession | None) -> ClockFn | None:
    """Extract an optional deterministic clock callback from `rollout_session` if available."""
    if rollout_session is None:
        return None
    raw = getattr(rollout_session, "clock", None)
    if raw is None:
        return None
    if callable(raw):
        return cast(ClockFn, raw)
    now_fn = getattr(raw, "now", None)
    if callable(now_fn):
        return cast(ClockFn, now_fn)
    return None


def _format_branch_recap(messages: Messages, *, max_chars: int = 8000) -> str:
    """Format a compact transcript recap when restoring a cancelled stateful peer session."""
    if not messages:
        return ""
    lines: list[str] = []
    for msg in messages:
        if msg.role == "system":
            continue
        text = content_text(msg.content).strip()
        if not text:
            continue
        lines.append(f"[{msg.role}]\n{text}")
    if not lines:
        return ""
    recap = "\n\n".join(lines)
    if len(recap) > max_chars:
        recap = "...[earlier turns truncated]...\n\n" + recap[-max_chars:]
    return (
        "<prior-session-context>\n"
        "Your previous session was interrupted when an earlier turn concluded. "
        "Continue with your prior task context below.\n\n"
        f"{recap}\n"
        "</prior-session-context>"
    )


class _PeerTrace:
    """Peer-scoped view over a shared `Trace` giving each peer a unique `trace.id`.

    Inner CLI/ACP harnesses (`prime_agent`, `claude_code`, `codex`, `opencode`, `pi`,
    `ACPHarnessSession._dir`, etc.) derive per-session state directories, sockets, and
    config paths from `trace.id`. Scoping `id` per peer isolates those directories
    automatically while keeping `nodes`, `calls`, `info`, `stop()`, metrics, and
    semantic edges on the single shared rollout `Trace`.

    `root_reply` writes are captured locally per peer so concurrent peers never race on
    `trace.root_reply`; `TeamHarnessSession.turn()` stamps `trace.root_reply` once all
    peers have settled.
    """

    def __init__(self, trace: Trace, peer_id: str) -> None:
        object.__setattr__(self, "_trace", trace)
        object.__setattr__(self, "_peer_id", peer_id)
        object.__setattr__(self, "_id", f"{trace.id}-{peer_id}")
        object.__setattr__(self, "_peer_root_reply", None)

    @property
    def id(self) -> str:
        return object.__getattribute__(self, "_id")

    @property
    def peer_root_reply(self) -> str | None:
        return object.__getattribute__(self, "_peer_root_reply")

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_trace"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "root_reply":
            object.__setattr__(self, "_peer_root_reply", value)
            return
        setattr(object.__getattribute__(self, "_trace"), name, value)


def _peer_trace(trace: Trace, peer_id: str) -> Trace:
    return cast(Trace, _PeerTrace(trace, peer_id))


class TeamHarnessSession(HarnessSession):
    """Rollout-scoped session running N concurrent symmetric inner harness sessions on one Trace."""

    def __init__(
        self,
        harness: TeamHarness,
        inner: Harness,
        rollout_session: RolloutSession | None,
        ctx: ModelContext,
        trace: Trace,
        runtime: Runtime,
        endpoint: str,
        secret: str,
        mcp_urls: dict[str, str],
        data: TaskData,
        tool_interception_url: str | None = None,
    ) -> None:
        super().__init__(
            harness,
            ctx,
            trace,
            runtime,
            endpoint,
            secret,
            mcp_urls,
            data,
            tool_interception_url,
        )
        self.team_harness = harness
        self.inner = inner
        self.rollout_session = rollout_session
        self._peer_sessions: dict[str, HarnessSession] = {}
        self._peer_runtimes: dict[str, Runtime] = {}
        self._peer_data: dict[str, TaskData] = {}
        self._peer_traces: dict[str, _PeerTrace] = {}
        self._peer_team_mcp_urls: dict[str, str] = {}
        self._solo_session: HarnessSession | None = None
        self._turn_count: int = 0
        self._prev_hooks: tuple[Any, Any] | None = None
        self._can_steer: dict[str, bool] = {}
        self._cancelled_stateful_peers: set[str] = set()
        self._resumed_stateless_peers: set[str] = set()
        self._transcript_tasks: set[asyncio.Task[Any]] = set()
        self._transcript_locks: dict[str, asyncio.Lock] = {}
        self._transcript_buffers: dict[str, bytearray] = {}
        self._transcripts_dir: str | None = None
        self._bus: TeamBus | None = None
        self._workspace_manager: TeamWorkspaceManager | None = None
        self._mcp_server: TeamMCPServer | None = None
        self._stack = contextlib.AsyncExitStack()

    async def steer(self, message: str, *, message_id: str | None = None) -> dict:
        if not self._peer_sessions:
            raise NotImplementedError("no active team peer sessions")
        receipts: dict[str, dict[str, Any]] = {}
        for pid, sess in self._peer_sessions.items():
            try:
                receipts[pid] = await sess.steer(message, message_id=message_id)
            except NotImplementedError:
                continue
        if not receipts:
            raise NotImplementedError("no active team peer supports steer()")
        if len(receipts) == 1:
            return next(iter(receipts.values()))
        first = next(iter(receipts.values()))
        return {**first, "peers": receipts}

    async def _push_to_peer(self, peer_id: str, msg: TeamMessage) -> bool:
        """Attempt mid-turn notice injection via `inner_session.steer` if supported."""
        if not self._can_steer.get(peer_id, True):
            return False
        sess = self._peer_sessions.get(peer_id)
        if sess is None:
            return False
        try:
            receipt = await sess.steer(
                format_message(
                    msg,
                    max_chars=self.team_harness.config.notification_preview_chars,
                    superseded_by=self._bus.superseded_by if self._bus else None,
                ),
                message_id=f"notice:team-{msg.seq}",
            )
        except NotImplementedError:
            self._can_steer[peer_id] = False
            return False
        except Exception:  # noqa: BLE001 - fall back cleanly to inbox queue
            return False
        return receipt.get("outcome") in ("injected", "delivered")

    def _schedule_transcript_append(self, peer_id: str, node_idx: int) -> None:
        if not self._transcripts_dir:
            return
        if not (0 <= node_idx < len(self.trace.nodes)):
            return
        line = format_turn_jsonl(node_idx, peer_id, self.trace.nodes[node_idx].message)
        path = f"{self._transcripts_dir}/{peer_id}.jsonl"
        tmp_path = f"{self._transcripts_dir}/.{peer_id}.jsonl.tmp"
        lock = self._transcript_locks.setdefault(peer_id, asyncio.Lock())

        async def _write() -> None:
            async with lock:
                with contextlib.suppress(Exception):
                    buf = self._transcript_buffers.setdefault(peer_id, bytearray())
                    buf.extend(line.encode("utf-8"))
                    await self.runtime.write(tmp_path, bytes(buf))
                    res = await self.runtime.run(["mv", "-f", tmp_path, path], {})
                    if res.exit_code != 0:
                        logger.warning(
                            "TeamHarness transcript publish failed for %s (exit=%s): %s",
                            peer_id,
                            res.exit_code,
                            (res.stderr or res.stdout).strip()[:200],
                        )

        task = asyncio.create_task(_write())
        self._transcript_tasks.add(task)
        task.add_done_callback(self._transcript_tasks.discard)

    def _install_session_hooks(self, bus: TeamBus) -> tuple[Any, Any]:
        session = self.rollout_session
        if session is None:
            return None, None
        prev_on_request = session.on_peer_request
        prev_on_commit = session.on_peer_commit

        def _on_request(peer_id: str | None) -> Any:
            if peer_id is None or peer_id not in bus.peers:
                return None
            return bus.snapshot_delivered_senders(peer_id)

        def _on_commit(peer_id: str | None, node: int, token: Any) -> None:
            if peer_id is None or peer_id not in bus.peers:
                return
            prev_node = bus.record_turn_committed(peer_id, node)
            links = self.trace.nodes[node].semantic_parents
            if prev_node is not None and prev_node != node:
                cont = ParentLink(node=prev_node, type="continuation")
                if cont not in links:
                    links.append(cont)
            if isinstance(token, set) and token:
                bus.ack_delivered_senders(peer_id, token)
                for src in sorted(token):
                    if src != node:
                        edge = ParentLink(node=src, type="agent_message")
                        if edge not in links:
                            links.append(edge)
            roots = sorted(
                st.root_node for st in bus.peers.values() if st.root_node is not None
            )
            self.trace.info["team_peer_roots"] = roots
            self.trace.info.setdefault("team_peer_nodes", {})[str(node)] = peer_id
            self._schedule_transcript_append(peer_id, node)

        session.on_peer_request = _on_request
        session.on_peer_commit = _on_commit
        return prev_on_request, prev_on_commit

    def _restore_session_hooks(self, previous: tuple[Any, Any]) -> None:
        if self.rollout_session is not None:
            (
                self.rollout_session.on_peer_request,
                self.rollout_session.on_peer_commit,
            ) = previous

    def _get_peer_trace(self, peer_id: str) -> Trace:
        pt = self._peer_traces.get(peer_id)
        if pt is None:
            pt = _PeerTrace(self.trace, peer_id)
            self._peer_traces[peer_id] = pt
        return cast(Trace, pt)

    async def _prepare_peer_runtime(self, peer_id: str) -> Runtime:
        if not self.team_harness.config.isolated_home or not self.inner.EXECUTES_CODE:
            rt = self.runtime.with_env({**self.runtime.env, "VF_TEAM_PEER_ID": peer_id})
        else:
            root = self.runtime.temp_path(f"vf-team-{self.trace.id[:12]}-{peer_id}")
            home = f"{root}/home"
            tmp = f"{root}/tmp"
            cfg = f"{root}/config"
            state = f"{root}/state"
            cache = f"{root}/cache"
            await self.runtime.run(
                [
                    "sh",
                    "-c",
                    (
                        f"mkdir -p {shlex.quote(home)} {shlex.quote(tmp)} "
                        f"{shlex.quote(cfg)} {shlex.quote(state)} {shlex.quote(cache)}"
                    ),
                ],
                {},
            )
            rt = self.runtime.with_env(
                {
                    **self.runtime.env,
                    "HOME": home,
                    "TMPDIR": tmp,
                    "XDG_CONFIG_HOME": cfg,
                    "XDG_STATE_HOME": state,
                    "XDG_CACHE_HOME": cache,
                    "VF_TEAM_PEER_ID": peer_id,
                }
            )
        if self._workspace_manager is not None:
            rt = self._workspace_manager.wrap_runtime(peer_id, rt)
        return rt

    async def _start_team_mcp(self, bus: TeamBus) -> dict[str, str]:
        server = TeamMCPServer(bus, workspace_manager=self._workspace_manager)
        await server.start()
        self._mcp_server = server
        self._stack.push_async_callback(server.stop)

        harness_base = self.endpoint.rstrip("/").removesuffix("/v1").rstrip("/")
        proxy_mcp = (
            self.rollout_session.proxy_mcp if self.rollout_session is not None else None
        )
        peer_mcp_urls: dict[str, str] = {}
        for peer_id in bus.peer_ids:
            local_url = server.peer_url(peer_id)
            if proxy_mcp is not None:
                proxied = await self._stack.enter_async_context(proxy_mcp(local_url))
                peer_mcp_urls[peer_id] = _rewrite_proxy_origin(proxied, harness_base)
            else:
                peer_mcp_urls[peer_id] = self.runtime.host_url(local_url)
        return peer_mcp_urls

    async def _run_stateless_branch_turn(
        self,
        peer_id: str,
        bus: TeamBus,
        peer_runtime: Runtime,
        peer_endpoint: str,
        peer_mcp_urls: dict[str, str],
        peer_data: TaskData,
        peer_tool_url: str | None,
        incoming: str | Messages,
    ) -> None:
        """Resume a stateless `HarnessSession` (`BashHarness`, `NullHarness`, ...) on
        *this peer's exact branch* (`graph.path(trace, last_node)`), never `trace.messages`."""
        last_node = bus.peers[peer_id].last_node
        if last_node is not None and 0 <= last_node < len(self.trace.nodes):
            branch_msgs = [
                m
                for m in graph.path(self.trace, last_node)
                if m.role != "system" or peer_data.system_prompt is None
            ]
        else:
            branch_msgs = []
        appended: Messages = (
            [UserMessage(content=incoming)]
            if isinstance(incoming, str)
            else list(incoming)
        )
        conversation: Messages = [*branch_msgs, *appended]
        kwargs = (
            {"tool_interception_url": peer_tool_url}
            if self.inner.SUPPORTS_TOOL_INTERCEPTION and peer_tool_url
            else {}
        )
        result = await self.inner.launch(
            self.ctx,
            self._get_peer_trace(peer_id),
            peer_runtime,
            peer_endpoint,
            self.secret,
            peer_mcp_urls,
            peer_data.model_copy(update={"prompt": conversation}),
            **kwargs,
        )
        await self.inner._check_result(self.trace, peer_runtime, result)

    async def _recreate_peer_session(self, pid: str) -> HarnessSession:
        """Close and replace a stateful peer session whose native turn was cancelled."""
        old = self._peer_sessions.get(pid)
        if old is not None:
            with contextlib.suppress(Exception):
                await old.close()
        p_endpoint = _peer_endpoint(self.endpoint, pid)
        p_tool_url = _peer_tool_interception_url(self.tool_interception_url, pid)
        p_mcp = {**self.mcp_urls, "team": self._peer_team_mcp_urls[pid]}
        session_kwargs = (
            {"tool_interception_url": p_tool_url}
            if self.inner.SUPPORTS_TOOL_INTERCEPTION and p_tool_url
            else {}
        )
        sess = await self.inner.session(
            self.ctx,
            self._get_peer_trace(pid),
            self._peer_runtimes[pid],
            p_endpoint,
            self.secret,
            p_mcp,
            self._peer_data[pid],
            **session_kwargs,
        )
        self._peer_sessions[pid] = sess
        return sess

    def _build_team_summary(self, bus: TeamBus) -> dict[str, Any]:
        summary = bus.summary()
        if self._workspace_manager is not None:
            summary.update(self._workspace_manager.summary())
        else:
            summary.update(
                {
                    "workspace_mode": self.team_harness.config.workspace_mode,
                    "workspace_publishes": 0,
                    "workspace_conflicts": 0,
                    "workspace_check_failures": 0,
                }
            )
        return summary

    def _resolve_team_root_reply(self, bus: TeamBus) -> str | None:
        if bus.final_answer is not None:
            return bus.final_answer[1]
        best_node = -1
        best_reply: str | None = None
        for pid in bus.peer_ids:
            last_node = bus.peers[pid].last_node
            if last_node is not None and last_node > best_node:
                reply = _extract_peer_reply(self.trace, last_node)
                if reply:
                    best_node = last_node
                    best_reply = reply
        if best_reply is not None:
            return best_reply
        for pid in reversed(bus.peer_ids):
            pt = self._peer_traces.get(pid)
            if (
                pt is not None
                and isinstance(pt.peer_root_reply, str)
                and pt.peer_root_reply.strip()
            ):
                return pt.peer_root_reply.strip()
        return None

    async def _run_solo(self, messages: Messages | None) -> None:
        if self._solo_session is None:
            session_kwargs = (
                {"tool_interception_url": self.tool_interception_url}
                if self.inner.SUPPORTS_TOOL_INTERCEPTION and self.tool_interception_url
                else {}
            )
            self._solo_session = await self.inner.session(
                self.ctx,
                self.trace,
                self.runtime,
                self.endpoint,
                self.secret,
                self.mcp_urls,
                self.data,
                **session_kwargs,
            )
            self._peer_sessions["peer_0"] = self._solo_session
        await self._solo_session.turn(messages)
        self.trace.info["team"] = {
            "size": 1,
            "messages_sent": 0,
            "dms": 0,
            "broadcasts": 0,
            "notes": 0,
            "supersedes": 0,
            "resource_claims": 0,
            "resource_conflicts": 0,
            "lease_expirations": 0,
            "active_resources": 0,
            "silent_peers": [],
            "silent_peer_rate": 0.0,
            "silent_team": False,
            "wake_ups": 0,
            "finalized_by": None,
            "workspace_mode": self.team_harness.config.workspace_mode,
            "workspace_publishes": 0,
            "workspace_conflicts": 0,
            "workspace_check_failures": 0,
        }

    async def _ensure_team_started(self, size: int) -> TeamBus:
        if self._bus is not None:
            return self._bus
        cfg = self.team_harness.config
        if not self.inner.SUPPORTS_MCP:
            raise ValueError(
                f"TeamHarness requires an inner harness with SUPPORTS_MCP=True when size > 1 "
                f"(got {self.inner.config.id!r})"
            )

        peer_ids = [f"peer_{i}" for i in range(size)]
        bus = TeamBus(
            peer_ids,
            max_message_bytes=cfg.max_message_bytes,
            notification_preview_chars=cfg.notification_preview_chars,
            max_response_bytes=cfg.max_response_bytes,
            default_wait_timeout_s=cfg.wait_timeout_s,
            push_hook=self._push_to_peer,
            clock=_resolve_session_clock(self.rollout_session),
            resource_lease_seconds=cfg.resource_lease_seconds,
            resource_lease_turns=cfg.resource_lease_turns,
            auto_pause_on_quiescence=True,
        )
        self._bus = bus

        if cfg.peer_transcripts and self.inner.EXECUTES_CODE:
            # Keep transcripts in the runtime's temp dir (never inside /workspace) so
            # git-diff / coding verifiers never see untracked team log files.
            self._transcripts_dir = self.runtime.temp_path(
                f"vf-team-{self.trace.id[:12]}/transcripts"
            )
            with contextlib.suppress(Exception):
                await self.runtime.run(
                    ["sh", "-c", f"mkdir -p {shlex.quote(self._transcripts_dir)}"], {}
                )

        if cfg.workspace_mode == "isolated" and self.inner.EXECUTES_CODE:
            wm = TeamWorkspaceManager(
                self.runtime,
                self.trace.id,
                publish_check_cmd=cfg.publish_check_cmd,
            )
            await wm.setup(peer_ids)
            self._workspace_manager = wm
            self._stack.push_async_callback(wm.cleanup)

        self._prev_hooks = self._install_session_hooks(bus)
        self._peer_team_mcp_urls = await self._start_team_mcp(bus)
        peer_runtimes = await asyncio.gather(
            *(self._prepare_peer_runtime(pid) for pid in peer_ids)
        )
        self._peer_runtimes = dict(zip(peer_ids, peer_runtimes, strict=True))

        for pid in peer_ids:
            role_block = render_team_prompt(
                peer_id=pid,
                peer_ids=peer_ids,
                transcripts_dir=self._transcripts_dir,
                wake_idle_peers=cfg.wake_idle_peers,
                workspace_mode=(
                    "isolated" if self._workspace_manager is not None else "shared"
                ),
                peer_workspace=(
                    self._workspace_manager.peer_dirs[pid]
                    if self._workspace_manager is not None
                    else None
                ),
                canonical_workspace=(
                    self._workspace_manager.canonical_dir
                    if self._workspace_manager is not None
                    else None
                ),
                publish_check_cmd=cfg.publish_check_cmd,
                custom_prompt=cfg.peer_prompt,
            )
            pdata = _append_role_prompt(self.inner, self.data, role_block)
            self._peer_data[pid] = pdata
            p_endpoint = _peer_endpoint(self.endpoint, pid)
            p_tool_url = _peer_tool_interception_url(self.tool_interception_url, pid)
            p_mcp = {**self.mcp_urls, "team": self._peer_team_mcp_urls[pid]}
            session_kwargs = (
                {"tool_interception_url": p_tool_url}
                if self.inner.SUPPORTS_TOOL_INTERCEPTION and p_tool_url
                else {}
            )
            sess = await self.inner.session(
                self.ctx,
                self._get_peer_trace(pid),
                self._peer_runtimes[pid],
                p_endpoint,
                self.secret,
                p_mcp,
                pdata,
                **session_kwargs,
            )
            self._peer_sessions[pid] = sess
        return bus

    async def turn(self, messages: Messages | None = None) -> None:
        if self._closed:
            raise RuntimeError("TeamHarnessSession is already closed")
        cfg = self.team_harness.config
        if cfg.size == 1:
            await self._run_solo(messages)
            self._turn_count += 1
            return

        bus = await self._ensure_team_started(cfg.size)
        is_followup = self._turn_count > 0
        bus.auto_pause_on_quiescence = True
        bus.resume_turn()
        cancelling_peers = False

        async def _run_peer(pid: str) -> None:
            sess = self._peer_sessions[pid]
            is_stateful = (
                type(sess) is not HarnessSession
                and pid not in self._resumed_stateless_peers
            )
            can_wake = cfg.wake_idle_peers and (
                is_stateful or self.inner.SUPPORTS_RESUME
            )
            p_endpoint = _peer_endpoint(self.endpoint, pid)
            p_tool_url = _peer_tool_interception_url(self.tool_interception_url, pid)
            p_mcp = {**self.mcp_urls, "team": self._peer_team_mcp_urls[pid]}
            in_stateful_turn = False

            async def _execute_peer_turn(payload: str | Messages | None) -> None:
                nonlocal sess, is_stateful, in_stateful_turn
                bus.set_status(pid, "running")
                if is_stateful:
                    turn_input: Messages | None
                    if payload is None:
                        turn_input = None
                    elif isinstance(payload, str):
                        turn_input = [UserMessage(content=payload)]
                    else:
                        turn_input = list(payload)

                    if pid in self._cancelled_stateful_peers:
                        self._cancelled_stateful_peers.discard(pid)
                        if self.inner.SUPPORTS_RESUME:
                            with contextlib.suppress(Exception):
                                await sess.close()
                            self._resumed_stateless_peers.add(pid)
                            is_stateful = False
                            await self._run_stateless_branch_turn(
                                pid,
                                bus,
                                self._peer_runtimes[pid],
                                p_endpoint,
                                p_mcp,
                                self._peer_data[pid],
                                p_tool_url,
                                payload if payload is not None else [],
                            )
                            return
                        sess = await self._recreate_peer_session(pid)
                        last_node = bus.peers[pid].last_node
                        if last_node is not None and 0 <= last_node < len(
                            self.trace.nodes
                        ):
                            recap = _format_branch_recap(
                                graph.path(self.trace, last_node)
                            )
                            if recap:
                                if isinstance(payload, str):
                                    turn_input = [
                                        UserMessage(content=f"{recap}\n\n{payload}")
                                    ]
                                elif turn_input:
                                    turn_input = [
                                        UserMessage(content=recap),
                                        *turn_input,
                                    ]
                                else:
                                    turn_input = [UserMessage(content=recap)]
                    in_stateful_turn = True
                    try:
                        await sess.turn(cast(Messages | None, turn_input))
                    finally:
                        in_stateful_turn = False
                else:
                    if is_followup or payload is not None:
                        await self._run_stateless_branch_turn(
                            pid,
                            bus,
                            self._peer_runtimes[pid],
                            p_endpoint,
                            p_mcp,
                            self._peer_data[pid],
                            p_tool_url,
                            payload if payload is not None else [],
                        )
                    else:
                        await sess.turn(None)

            try:
                # On outer turn 1 (or any follow-up outer turn carrying user messages),
                # every peer starts symmetrically; on an empty follow-up turn without
                # user messages, a previously cancelled peer stays idle until woken.
                run_initial = (
                    (not is_followup)
                    or (messages is not None)
                    or (pid not in self._cancelled_stateful_peers)
                )
                if run_initial:
                    await _execute_peer_turn(messages)

                while (
                    not bus.closed
                    and not bus.turn_paused
                    and self.trace.stop_condition is None
                ):
                    if not can_wake:
                        bus.set_status(pid, "done")
                        return
                    incoming = await bus.wait_for_wake(pid, record_delivery=False)
                    if (
                        not incoming
                        or bus.closed
                        or bus.turn_paused
                        or self.trace.stop_condition is not None
                    ):
                        if incoming:
                            bus.requeue_unread(pid, incoming)
                        if self.trace.stop_condition is not None:
                            bus.pause_turn()
                            bus.set_status(pid, "done")
                        elif bus.closed:
                            bus.set_status(pid, "done")
                        else:
                            # Outer turn paused cleanly (quiescence or finalization); keep
                            # status "idle" so held resource leases survive follow-up turns.
                            bus.set_status(pid, "idle")
                        return
                    wake_text, included, _ = format_messages_bounded(
                        incoming,
                        max_bytes=cfg.max_response_bytes,
                        preview_chars=cfg.notification_preview_chars,
                        superseded_by=bus.superseded_by,
                    )
                    bus.mark_delivered(pid, included)
                    if len(included) < len(incoming):
                        bus.requeue_unread(pid, incoming[len(included) :])
                    await _execute_peer_turn(wake_text)
                if self.trace.stop_condition is not None:
                    bus.pause_turn()
                    bus.set_status(pid, "done")
                elif bus.closed:
                    bus.set_status(pid, "done")
                else:
                    bus.set_status(pid, "idle")
            except asyncio.CancelledError:
                if is_stateful and in_stateful_turn:
                    self._cancelled_stateful_peers.add(pid)
                bus.set_status(
                    pid, "idle" if (bus.turn_paused and not bus.closed) else "done"
                )
                raise
            except Exception:
                bus.set_status(pid, "done")
                if self.trace.stop_condition is not None:
                    bus.close()
                    return
                if cancelling_peers:
                    return
                bus.close()
                raise

        tasks = {
            pid: asyncio.create_task(_run_peer(pid), name=f"team-{pid}")
            for pid in bus.peer_ids
        }
        finalize_waiter = asyncio.create_task(
            bus.finalized_event.wait(), name="team-finalize-waiter"
        )
        try:
            pending: set[asyncio.Task[Any]] = {*tasks.values(), finalize_waiter}
            while any(t in pending for t in tasks.values()):
                done, pending = await asyncio.wait(
                    pending, return_when=asyncio.FIRST_COMPLETED
                )
                # Always inspect every completed peer task for errors before accepting
                # finalization or quiescence so a peer failure in the same batch is never lost.
                failed_exc: BaseException | None = None
                for task in done:
                    if task is finalize_waiter or task.cancelled():
                        continue
                    exc = task.exception()
                    if exc is not None:
                        failed_exc = exc
                        break
                if failed_exc is not None:
                    # Hydra rule: any peer infra/harness error aborts the whole team attempt.
                    bus.close()
                    for other in pending:
                        other.cancel()
                    if pending:
                        await asyncio.gather(*pending, return_exceptions=True)
                    raise failed_exc
                if bus.finalized_event.is_set():
                    # A peer called `submit_final_answer`: allow its MCP response to flush,
                    # then settle remaining peers cleanly while preserving the bus/sessions.
                    await asyncio.sleep(0)
                    bus.pause_turn()
                    peer_pending = [t for t in pending if t is not finalize_waiter]
                    if peer_pending:
                        cancelling_peers = True
                        for other in peer_pending:
                            other.cancel()
                        results = await asyncio.gather(
                            *peer_pending, return_exceptions=True
                        )
                        for res in results:
                            if isinstance(res, Exception):
                                bus.close()
                                raise res
                    break
        finally:
            if not finalize_waiter.done():
                finalize_waiter.cancel()
            for task in tasks.values():
                if not task.done():
                    task.cancel()
            await asyncio.gather(
                finalize_waiter, *tasks.values(), return_exceptions=True
            )
            resolved_reply = self._resolve_team_root_reply(bus)
            if resolved_reply is not None:
                self.trace.root_reply = resolved_reply
            if self._transcript_tasks:
                await asyncio.gather(
                    *list(self._transcript_tasks), return_exceptions=True
                )
            self.trace.info["team"] = self._build_team_summary(bus)
            self._turn_count += 1

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._bus is not None:
            self._bus.close()
        for pid in list(self._peer_sessions):
            sess = self._peer_sessions.pop(pid, None)
            if sess is not None:
                with contextlib.suppress(Exception):
                    await sess.close()
        self._solo_session = None
        if self._prev_hooks is not None:
            self._restore_session_hooks(self._prev_hooks)
            self._prev_hooks = None
        if self._transcript_tasks:
            await asyncio.gather(*list(self._transcript_tasks), return_exceptions=True)
            self._transcript_tasks.clear()
        if self._bus is not None:
            self.trace.info["team"] = self._build_team_summary(self._bus)
        await self._stack.aclose()
        self._stack = contextlib.AsyncExitStack()


class TeamHarness(Harness[TeamHarnessConfig]):
    """Meta-harness that runs a symmetric peer-to-peer team of `config.size` peers over any inner `Harness`."""

    SUPPORTS_MEMORY_RESTORE = False
    SUPPORTS_RESUME = False

    @cached_property
    def _inner_by_backend(self) -> weakref.WeakKeyDictionary[Any, Harness]:
        return weakref.WeakKeyDictionary()

    def _runtime_key(self, runtime: Runtime) -> Any:
        # Derived `Runtime` views (`with_user` / `with_env` / `_WorkdirRuntime`) share one
        # backend, so keying by `backend` guarantees `setup`, `session`, `score`, and
        # `cleanup` all resolve to the exact same inner harness instance.
        return getattr(runtime, "backend", runtime)

    def _inner_config(self) -> HarnessConfig:
        updates: dict[str, Any] = {}
        merged_skills = _merge_skills(self.config.skills, self.config.harness.skills)
        if merged_skills != list(self.config.harness.skills):
            updates["skills"] = merged_skills
        if self.config.disabled_tools:
            merged_disabled = list(
                dict.fromkeys(
                    [
                        *(self.config.harness.disabled_tools or ()),
                        *self.config.disabled_tools,
                    ]
                )
            )
            if merged_disabled != list(self.config.harness.disabled_tools or ()):
                updates["disabled_tools"] = merged_disabled
        if updates:
            return self.config.harness.model_copy(update=updates)
        return self.config.harness

    def _inner_for(self, runtime: Runtime) -> Harness:
        """Return a rollout/runtime-isolated inner harness so concurrent rollouts never share
        mutable setup state (such as RLM's `_skills_install_dir`)."""
        key = self._runtime_key(runtime)
        inner = self._inner_by_backend.get(key)
        if inner is None:
            from verifiers.v1.utils.loaders import load_harness

            inner = load_harness(self._inner_config())
            self._inner_by_backend[key] = inner
        return inner

    @cached_property
    def inner(self) -> Harness:
        from verifiers.v1.utils.loaders import load_harness

        return load_harness(self._inner_config())

    @property
    def APPENDS_SYSTEM_PROMPT(self) -> bool:  # type: ignore[override]  # ty: ignore[invalid-attribute-override]
        return bool(self.inner.APPENDS_SYSTEM_PROMPT)

    @property
    def SUPPORTS_MCP(self) -> bool:  # type: ignore[override]  # ty: ignore[invalid-attribute-override]
        return bool(self.inner.SUPPORTS_MCP)

    @property
    def SUPPORTS_TOOL_INTERCEPTION(self) -> bool:  # type: ignore[override]  # ty: ignore[invalid-attribute-override]
        return bool(self.inner.SUPPORTS_TOOL_INTERCEPTION)

    @property
    def EXECUTES_CODE(self) -> bool:  # type: ignore[override]  # ty: ignore[invalid-attribute-override]
        return bool(self.inner.EXECUTES_CODE)

    @property
    def SUPPORTS_SKILLS(self) -> bool:  # type: ignore[override]  # ty: ignore[invalid-attribute-override]
        return bool(self.inner.SUPPORTS_SKILLS)

    @property
    def NEEDS_CONTAINER(self) -> bool:  # type: ignore[override]  # ty: ignore[invalid-attribute-override]
        return bool(self.inner.NEEDS_CONTAINER)

    def replay_view(self, message: Message, dialect: DialectName | None) -> Message:
        return self.inner.replay_view(message, dialect)

    async def setup(self, runtime: Runtime) -> None:
        await self._inner_for(runtime).setup(runtime)

    async def cleanup(self, trace: Trace, runtime: Runtime) -> None:
        inner = (
            self._inner_by_backend.pop(self._runtime_key(runtime), None) or self.inner
        )
        if self.config.size == 1:
            await inner.cleanup(trace, runtime)
            return
        for i in range(self.config.size):
            with contextlib.suppress(Exception):
                await inner.cleanup(_peer_trace(trace, f"peer_{i}"), runtime)

    async def score(self, trace: Trace, runtime: Runtime) -> None:
        await self._inner_for(runtime).score(trace, runtime)
        if isinstance(team := trace.info.get("team"), dict):
            trace.record_metrics(
                {
                    "team_size": float(team["size"]),
                    "team_messages_sent": float(team["messages_sent"]),
                    "team_notes": float(team.get("notes", 0)),
                    "team_supersedes": float(team.get("supersedes", 0)),
                    "team_resource_claims": float(team.get("resource_claims", 0)),
                    "team_lease_expirations": float(team.get("lease_expirations", 0)),
                    "team_workspace_publishes": float(
                        team.get("workspace_publishes", 0)
                    ),
                    "team_workspace_conflicts": float(
                        team.get("workspace_conflicts", 0)
                    ),
                    "team_silent_peer_rate": float(team["silent_peer_rate"]),
                    "team_silent_team": float(bool(team["silent_team"])),
                    "team_wake_ups": float(team["wake_ups"]),
                }
            )

    async def launch(
        self,
        ctx: ModelContext,
        trace: Trace,
        runtime: Runtime,
        endpoint: str,
        secret: str,
        mcp_urls: dict[str, str],
        data: TaskData,
        tool_interception_url: str | None = None,
    ) -> ProgramResult:
        sess = await self.session(
            ctx,
            trace,
            runtime,
            endpoint,
            secret,
            mcp_urls,
            data,
            tool_interception_url=tool_interception_url,
        )
        try:
            await sess.turn()
        finally:
            await sess.close()
        return ProgramResult(exit_code=0, stdout="", stderr="")

    async def session(
        self,
        ctx: ModelContext,
        trace: Trace,
        runtime: Runtime,
        endpoint: str,
        secret: str,
        mcp_urls: dict[str, str],
        data: TaskData,
        tool_interception_url: str | None = None,
    ) -> HarnessSession:
        from verifiers.v1.session import current_rollout_session

        return TeamHarnessSession(
            self,
            self._inner_for(runtime),
            current_rollout_session.get(),
            ctx,
            trace,
            runtime,
            endpoint,
            secret,
            mcp_urls,
            data,
            tool_interception_url=tool_interception_url,
        )
