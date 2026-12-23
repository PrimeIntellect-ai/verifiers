"""Unit and end-to-end tests for `TeamHarness`, `TeamBus`, and `TeamMCPServer`."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from aiohttp import web

from verifiers.v1.clients import EvalClientConfig, ModelContext, ModelRoute
from verifiers.v1.configs.agent import AgentConfig
from verifiers.v1.configs.runtime import SubprocessConfig
from verifiers.v1.configs.sampling import SamplingConfig
from verifiers.v1.harnesses import (
    BashHarnessConfig,
    ClaudeCodeHarnessConfig,
    NullHarnessConfig,
    TeamHarness,
    TeamHarnessConfig,
)
from verifiers.v1.harnesses.team.bus import TeamBus, TeamMCPServer, TeamMessage
from verifiers.v1.harnesses.team.harness import _peer_endpoint
from verifiers.v1.harnesses.team.prompts import format_messages_bounded
from verifiers.v1.interception import InterceptionServer
from verifiers.v1.rollout import Rollout, RolloutTimeouts
from verifiers.v1.session import RolloutLimits
from verifiers.v1.task import Task, TaskData
from verifiers.v1.utils.loaders import builtin_harness_ids, load_harness


class _SimpleTask(Task):
    NEEDS_CONTAINER = False


def test_team_harness_discovery_and_config_delegation() -> None:
    assert "team" in builtin_harness_ids()

    cfg = TeamHarnessConfig.model_validate(
        {"id": "team", "size": 4, "harness": {"id": "bash", "edit": False}}
    )
    assert isinstance(cfg.harness, BashHarnessConfig)
    assert cfg.harness.edit is False

    harness = load_harness(cfg)
    assert isinstance(harness, TeamHarness)
    assert harness.SUPPORTS_MCP is True
    assert harness.NEEDS_CONTAINER is False
    assert harness.APPENDS_SYSTEM_PROMPT is True

    cc_harness = load_harness(
        TeamHarnessConfig(size=2, harness=ClaudeCodeHarnessConfig(id="claude-code"))
    )
    assert cc_harness.NEEDS_CONTAINER is True

    with pytest.raises(ValueError, match="cannot nest"):
        TeamHarnessConfig.model_validate(
            {"id": "team", "size": 2, "harness": {"id": "team", "size": 2}}
        )

    with pytest.raises(ValueError, match="workspace_mode='isolated'"):
        TeamHarnessConfig.model_validate(
            {
                "id": "team",
                "size": 2,
                "workspace_mode": "shared",
                "publish_check_cmd": "pytest",
            }
        )


def test_peer_endpoint_rewriting() -> None:
    assert (
        _peer_endpoint("http://127.0.0.1:9000/v1", "peer_0")
        == "http://127.0.0.1:9000/team/peer_0/v1"
    )
    assert (
        _peer_endpoint("http://127.0.0.1:9000/v1/", "peer_2")
        == "http://127.0.0.1:9000/team/peer_2/v1"
    )
    assert (
        _peer_endpoint("http://127.0.0.1:9000", "peer_1")
        == "http://127.0.0.1:9000/team/peer_1"
    )


@pytest.mark.asyncio
async def test_team_bus_messaging_quiescent_wakeup_and_causal_tracking() -> None:
    bus = TeamBus(["peer_0", "peer_1", "peer_2"])
    bus.record_turn_committed("peer_0", 1)
    bus.record_turn_committed("peer_1", 3)

    # Broadcast from peer_0 to all teammates.
    msg, recipients, piggyback = await bus.send_message("peer_0", "all", "split work")
    assert recipients == ["peer_1", "peer_2"]
    assert piggyback == []
    assert msg.sender_node == 1

    # peer_1 waits and receives immediately; causal sender node 1 is recorded.
    received, status = await bus.wait_messages("peer_1", timeout_s=1.0)
    assert status == "received"
    assert [m.text for m in received] == ["split work"]

    # Snapshot before peer_1's request; concurrent message arriving during flight stays pending!
    snap = bus.snapshot_delivered_senders("peer_1")
    assert snap == {1}

    bus.record_turn_committed("peer_2", 5)
    await bus.send_message("peer_2", "peer_1", "extra finding")
    # peer_1 has not drained "extra finding" yet; acking snap only clears {1}.
    bus.ack_delivered_senders("peer_1", snap)
    assert bus.snapshot_delivered_senders("peer_1") == set()

    # When peer_1 sends a reply to peer_0, "extra finding" piggybacks automatically!
    _, _, piggyback = await bus.send_message("peer_1", "peer_0", "part A done")
    assert [m.text for m in piggyback] == ["extra finding"]
    assert bus.snapshot_delivered_senders("peer_1") == {5}

    # Quiescent wake-up: if peer_1 and peer_2 are idle/done, peer_0 does NOT block until timeout.
    bus.set_status("peer_1", "idle")
    bus.set_status("peer_2", "done")
    # First drain peer_0's unread reply.
    p0_msgs, status = await bus.wait_messages("peer_0", timeout_s=1.0)
    assert status == "received"
    assert [m.text for m in p0_msgs] == ["part A done"]

    # Now peer_0 waits with everyone else quiescent -> returns immediately!
    none_msgs, status = await bus.wait_messages("peer_0", timeout_s=30.0)
    assert none_msgs == []
    assert status == "quiescent"

    # Idle peer wake-up on DM.
    wake_task = asyncio.create_task(bus.wait_for_wake("peer_1"))
    await asyncio.sleep(0.02)
    await bus.send_message("peer_0", "peer_1", "please double check")
    woken = await asyncio.wait_for(wake_task, timeout=1.0)
    assert [m.text for m in woken] == ["please double check"]

    summary = bus.summary()
    assert summary["size"] == 3
    assert summary["messages_sent"] == 4
    assert summary["broadcasts"] == 1
    assert summary["dms"] == 3
    assert summary["silent_peers"] == []
    assert summary["silent_team"] is False
    assert summary["wake_ups"] == 1


@pytest.mark.asyncio
async def test_team_mcp_server_streamable_http() -> None:
    from verifiers.v1.harnesses.utils.mcp import mcp_client

    bus = TeamBus(["peer_0", "peer_1"])
    bus.record_turn_committed("peer_0", 10)
    server = TeamMCPServer(bus)
    await server.start()
    try:
        async with (
            mcp_client({"url": server.peer_url("peer_0")}) as c0,
            mcp_client({"url": server.peer_url("peer_1")}) as c1,
        ):
            tools0 = await c0.list_tools()
            by_name = {t.name: t for t in tools0.tools}
            assert set(by_name) == {
                "send_message",
                "wait_messages",
                "read_messages",
                "claim_resource",
                "release_resource",
                "list_resources",
                "submit_final_answer",
            }
            for tool in by_name.values():
                props = tool.input_schema["properties"]
                assert props
                for param, schema in props.items():
                    assert schema.get("description"), (
                        f"{tool.name}.{param} missing description"
                    )
            res0 = await c0.call_tool(
                "send_message", {"to": "peer_1", "text": "hello from peer_0"}
            )
            assert json.loads(res0.content[0].text)["ok"] is True

            res1 = await c1.call_tool("wait_messages", {"timeout_s": 2.0})
            text1 = res1.content[0].text
            assert "hello from peer_0" in text1
            assert 'from="peer_0"' in text1

            board = await c1.call_tool("read_messages", {"after": 0, "limit": 10})
            assert "hello from peer_0" in board.content[0].text
    finally:
        await server.stop()


def _chat_completion_response(
    *,
    content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    prompt_tokens: int = 100,
    completion_tokens: int = 20,
    stream: bool = False,
) -> web.Response:
    finish_reason = "tool_calls" if tool_calls else "stop"
    usage = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    if stream:
        delta: dict[str, Any] = {"role": "assistant"}
        if content is not None:
            delta["content"] = content
        if tool_calls:
            delta["tool_calls"] = [
                {"index": idx, **tc} for idx, tc in enumerate(tool_calls)
            ]
        chunks = [
            {
                "id": "chatcmpl-test",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "mock-model",
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            },
            {
                "id": "chatcmpl-test",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "mock-model",
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                "usage": usage,
            },
        ]
        sse = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return web.Response(text=sse, content_type="text/event-stream")

    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return web.json_response(
        {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "mock-model",
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": usage,
        }
    )


@pytest.mark.asyncio
async def test_team_harness_end_to_end_rollout_with_wake_and_causal_edges() -> None:
    """Full end-to-end 2-peer rollout through InterceptionServer + TeamMCPServer + NullHarness:

    1. peer_0 sends a plan to peer_1 via MCP `send_message`, then calls `wait_messages`.
    2. peer_1 calls `wait_messages`, receives peer_0's plan, and finishes turn 1 with its finding
       (auto-delivered to peer_0 as `final-response`, parking peer_1 idle!).
    3. peer_0 receives peer_1's finding, sends a follow-up DM to wake peer_1, and waits.
    4. peer_1 wakes on its OWN branch (preserving its conversation history!), replies, and finishes.
    5. peer_0 receives peer_1's second reply and emits the team's final answer.

    Verifies: single Trace, 2 peer branches, exact `continuation` + `agent_message` semantic edges,
    `team_peer_roots`, `root_reply`, wake-up count, and collaboration metrics.
    """
    peer_turn_counts: dict[str, int] = {"peer_0": 0, "peer_1": 0}
    peer_1_final_sent = asyncio.Event()
    seen_prompts_by_peer: dict[str, list[list[dict[str, Any]]]] = {
        "peer_0": [],
        "peer_1": [],
    }

    async def handle_chat(request: web.Request) -> web.Response:
        body = await request.json()
        stream = bool(body.get("stream"))
        messages = body["messages"]
        full_text = "\n".join(str(m.get("content", "")) for m in messages)
        peer = "peer_0" if "You are `peer_0`" in full_text else "peer_1"
        turn_idx = peer_turn_counts[peer]
        peer_turn_counts[peer] += 1
        seen_prompts_by_peer[peer].append(messages)

        if peer == "peer_0":
            if turn_idx == 0:
                return _chat_completion_response(
                    tool_calls=[
                        {
                            "id": "tc_p0_send1",
                            "type": "function",
                            "function": {
                                "name": "team_send_message",
                                "arguments": json.dumps(
                                    {"to": "peer_1", "text": "compute part B"}
                                ),
                            },
                        }
                    ],
                    prompt_tokens=100,
                    completion_tokens=20,
                    stream=stream,
                )
            if turn_idx == 1:
                return _chat_completion_response(
                    tool_calls=[
                        {
                            "id": "tc_p0_wait1",
                            "type": "function",
                            "function": {
                                "name": "team_wait_messages",
                                "arguments": json.dumps({"timeout_s": 20.0}),
                            },
                        }
                    ],
                    prompt_tokens=140,
                    completion_tokens=15,
                    stream=stream,
                )
            if turn_idx == 2:
                # Should have received peer_1's auto-delivered final-response ("part B = 42").
                assert "part B = 42" in full_text
                return _chat_completion_response(
                    tool_calls=[
                        {
                            "id": "tc_p0_send2",
                            "type": "function",
                            "function": {
                                "name": "team_send_message",
                                "arguments": json.dumps(
                                    {"to": "peer_1", "text": "verify 42 * 2"}
                                ),
                            },
                        }
                    ],
                    prompt_tokens=180,
                    completion_tokens=20,
                    stream=stream,
                )
            if turn_idx == 3:
                return _chat_completion_response(
                    tool_calls=[
                        {
                            "id": "tc_p0_wait2",
                            "type": "function",
                            "function": {
                                "name": "team_wait_messages",
                                "arguments": json.dumps({"timeout_s": 20.0}),
                            },
                        }
                    ],
                    prompt_tokens=220,
                    completion_tokens=15,
                    stream=stream,
                )
            assert "verified = 84" in full_text
            await asyncio.wait_for(peer_1_final_sent.wait(), timeout=5.0)
            await asyncio.sleep(0.05)
            return _chat_completion_response(
                content="FINAL TEAM ANSWER: 84",
                prompt_tokens=260,
                completion_tokens=10,
                stream=stream,
            )

        # peer_1 turns
        if turn_idx == 0:
            return _chat_completion_response(
                tool_calls=[
                    {
                        "id": "tc_p1_wait1",
                        "type": "function",
                        "function": {
                            "name": "team_wait_messages",
                            "arguments": json.dumps({"timeout_s": 5.0}),
                        },
                    }
                ],
                prompt_tokens=100,
                completion_tokens=15,
                stream=stream,
            )
        if turn_idx == 1:
            assert "compute part B" in full_text
            return _chat_completion_response(
                tool_calls=[
                    {
                        "id": "tc_p1_send1",
                        "type": "function",
                        "function": {
                            "name": "team_send_message",
                            "arguments": json.dumps(
                                {"to": "peer_0", "text": "part B = 42"}
                            ),
                        },
                    }
                ],
                prompt_tokens=140,
                completion_tokens=15,
                stream=stream,
            )
        if turn_idx == 2:
            # Finish turn without tool calls -> peer_1 parks idle!
            return _chat_completion_response(
                content="part B = 42",
                prompt_tokens=150,
                completion_tokens=12,
                stream=stream,
            )
        if turn_idx == 3:
            # Woken turn! Must still have peer_1's own history ("part B = 42") AND the waking DM,
            # and must NOT have peer_0's private turns.
            assert "part B = 42" in full_text
            assert "verify 42 * 2" in full_text
            assert "You are `peer_0`" not in full_text
            return _chat_completion_response(
                tool_calls=[
                    {
                        "id": "tc_p1_send2",
                        "type": "function",
                        "function": {
                            "name": "team_send_message",
                            "arguments": json.dumps(
                                {"to": "peer_0", "text": "verified = 84"}
                            ),
                        },
                    }
                ],
                prompt_tokens=200,
                completion_tokens=12,
                stream=stream,
            )
        peer_1_final_sent.set()
        return _chat_completion_response(
            content="verified = 84",
            prompt_tokens=210,
            completion_tokens=10,
            stream=stream,
        )

    mock_app = web.Application()
    mock_app.router.add_post("/v1/chat/completions", handle_chat)
    runner = web.AppRunner(mock_app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    mock_port = site._server.sockets[0].getsockname()[1]

    interception = InterceptionServer()
    await interception.start()
    try:
        harness_cfg = TeamHarnessConfig(
            size=2,
            harness=NullHarnessConfig(id="null"),
            peer_transcripts=False,
            isolated_home=False,
            wake_idle_peers=True,
        )
        harness = load_harness(harness_cfg)
        task = _SimpleTask(TaskData(prompt="Solve the joint math problem."))
        route = ModelRoute(
            ctx=ModelContext(
                model="mock-model",
                client=EvalClientConfig(
                    base_url=f"http://127.0.0.1:{mock_port}/v1",
                    api_key_var="EMPTY",
                ),
                sampling=SamplingConfig(max_tokens=128),
            )
        )
        agent_cfg = AgentConfig(
            harness=harness_cfg,
            runtime=SubprocessConfig(),
        )
        rollout = Rollout(
            task=task,
            harness=harness,
            route=route,
            runtime_config=SubprocessConfig(),
            agent_config=agent_cfg,
            interception=interception,
            timeouts=RolloutTimeouts(),
            limits=RolloutLimits(),
        )
        started = await rollout.open()
        assert started is True
        await rollout.step()
        await rollout.close()

        trace = rollout.trace
        assert not trace.has_error
        assert trace.last_reply == "FINAL TEAM ANSWER: 84"
        assert trace.root_reply == "FINAL TEAM ANSWER: 84"
        # Two distinct peer branches inside ONE unified trace.
        assert trace.num_branches == 2
        assert len(trace.info["team_peer_roots"]) == 2
        assert trace.info["team"]["size"] == 2
        assert trace.info["team"]["messages_sent"] == 4
        assert trace.info["team"]["wake_ups"] == 1
        assert trace.info["team"]["silent_team"] is False

        # Verify both `continuation` and cross-peer `agent_message` semantic parents exist!
        edge_types = {
            link.type for node in trace.nodes for link in node.semantic_parents
        }
        assert "continuation" in edge_types
        assert "agent_message" in edge_types

        # Verify peer_1's woken turn links back via BOTH continuation (peer_1's prev turn)
        # AND agent_message (peer_0's sending turn).
        peer_nodes = trace.info["team_peer_nodes"]
        p1_nodes = sorted(int(k) for k, v in peer_nodes.items() if v == "peer_1")
        assert len(p1_nodes) == 5
        woken_links = {link.type for link in trace.nodes[p1_nodes[3]].semantic_parents}
        assert {"continuation", "agent_message"}.issubset(woken_links)
    finally:
        await interception.stop()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_team_harness_size_one_solo_fast_path() -> None:
    """`TeamHarnessConfig(size=1)` runs inner harness directly without team prompt/MCP."""
    seen_tools: list[list[Any]] = []
    seen_prompts: list[str] = []

    async def handle_chat(request: web.Request) -> web.Response:
        body = await request.json()
        seen_tools.append(body.get("tools") or [])
        seen_prompts.append(
            "\n".join(str(m.get("content", "")) for m in body["messages"])
        )
        return _chat_completion_response(
            content="solo ok", stream=bool(body.get("stream"))
        )

    mock_app = web.Application()
    mock_app.router.add_post("/v1/chat/completions", handle_chat)
    runner = web.AppRunner(mock_app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    mock_port = site._server.sockets[0].getsockname()[1]

    interception = InterceptionServer()
    await interception.start()
    try:
        harness_cfg = TeamHarnessConfig(size=1, harness=NullHarnessConfig(id="null"))
        rollout = Rollout(
            task=_SimpleTask(TaskData(prompt="Solo prompt.")),
            harness=load_harness(harness_cfg),
            route=ModelRoute(
                ctx=ModelContext(
                    model="mock-model",
                    client=EvalClientConfig(
                        base_url=f"http://127.0.0.1:{mock_port}/v1",
                        api_key_var="EMPTY",
                    ),
                    sampling=SamplingConfig(max_tokens=64),
                )
            ),
            runtime_config=SubprocessConfig(),
            agent_config=AgentConfig(harness=harness_cfg, runtime=SubprocessConfig()),
            interception=interception,
            timeouts=RolloutTimeouts(),
            limits=RolloutLimits(),
        )
        assert await rollout.open()
        await rollout.step()
        await rollout.close()

        assert rollout.trace.last_reply == "solo ok"
        assert seen_tools == [[]]
        assert "Team Coordination" not in seen_prompts[0]
        assert rollout.trace.info["team"]["silent_peers"] == []
        assert rollout.trace.info["team"]["silent_peer_rate"] == 0.0
        assert rollout.trace.info["team"]["silent_team"] is False
    finally:
        await interception.stop()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_team_harness_bash_shared_workspace_and_transcripts() -> None:
    """Two `BashHarness` peers share workspace files, isolate $HOME, and mirror transcripts."""
    peer_turns: dict[str, int] = {"peer_0": 0, "peer_1": 0}

    async def handle_chat(request: web.Request) -> web.Response:
        body = await request.json()
        stream = bool(body.get("stream"))
        full_text = "\n".join(str(m.get("content", "")) for m in body["messages"])
        peer = "peer_0" if "You are `peer_0`" in full_text else "peer_1"
        turn_idx = peer_turns[peer]
        peer_turns[peer] += 1

        if peer == "peer_1":
            if turn_idx == 0:
                return _chat_completion_response(
                    tool_calls=[
                        {
                            "id": "tc_b1_write",
                            "type": "function",
                            "function": {
                                "name": "bash",
                                "arguments": json.dumps(
                                    {
                                        "command": "echo 'from-peer-1' > shared_note.txt && echo $HOME"
                                    }
                                ),
                            },
                        }
                    ],
                    stream=stream,
                )
            if turn_idx == 1:
                return _chat_completion_response(
                    tool_calls=[
                        {
                            "id": "tc_b1_msg",
                            "type": "function",
                            "function": {
                                "name": "team_send_message",
                                "arguments": json.dumps(
                                    {"to": "peer_0", "text": "wrote shared_note.txt"}
                                ),
                            },
                        }
                    ],
                    stream=stream,
                )
            return _chat_completion_response(content="peer_1 done", stream=stream)

        # peer_0 waits for peer_1's message, then reads shared_note.txt via bash
        if turn_idx == 0:
            return _chat_completion_response(
                tool_calls=[
                    {
                        "id": "tc_b0_wait",
                        "type": "function",
                        "function": {
                            "name": "team_wait_messages",
                            "arguments": json.dumps({"timeout_s": 5.0}),
                        },
                    }
                ],
                stream=stream,
            )
        if turn_idx == 1:
            return _chat_completion_response(
                tool_calls=[
                    {
                        "id": "tc_b0_read",
                        "type": "function",
                        "function": {
                            "name": "bash",
                            "arguments": json.dumps(
                                {
                                    "command": "cat shared_note.txt && echo HOME=$HOME && test ! -e .vf-team"
                                }
                            ),
                        },
                    }
                ],
                stream=stream,
            )
        assert "from-peer-1" in full_text
        assert "peer_0" in full_text
        return _chat_completion_response(content="READ OK: from-peer-1", stream=stream)

    mock_app = web.Application()
    mock_app.router.add_post("/v1/chat/completions", handle_chat)
    runner = web.AppRunner(mock_app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    mock_port = site._server.sockets[0].getsockname()[1]

    interception = InterceptionServer()
    await interception.start()
    try:
        harness_cfg = TeamHarnessConfig(
            size=2,
            harness=BashHarnessConfig(id="bash", edit=False),
            isolated_home=True,
            peer_transcripts=True,
        )
        rollout = Rollout(
            task=_SimpleTask(TaskData(prompt="Collaborate via shared workspace.")),
            harness=load_harness(harness_cfg),
            route=ModelRoute(
                ctx=ModelContext(
                    model="mock-model",
                    client=EvalClientConfig(
                        base_url=f"http://127.0.0.1:{mock_port}/v1",
                        api_key_var="EMPTY",
                    ),
                    sampling=SamplingConfig(max_tokens=128),
                )
            ),
            runtime_config=SubprocessConfig(),
            agent_config=AgentConfig(harness=harness_cfg, runtime=SubprocessConfig()),
            interception=interception,
            timeouts=RolloutTimeouts(),
            limits=RolloutLimits(),
        )
        assert await rollout.open()
        await rollout.step()
        # Verify peer JSONL transcript files were actually written before teardown removes tmpdir.
        transcripts_dir = rollout._harness_session._transcripts_dir
        assert transcripts_dir is not None
        p0_log = (
            await rollout.runtime.read(f"{transcripts_dir}/peer_0.jsonl")
        ).decode()
        p1_log = (
            await rollout.runtime.read(f"{transcripts_dir}/peer_1.jsonl")
        ).decode()
        p0_rows = [json.loads(line) for line in p0_log.splitlines() if line.strip()]
        p1_rows = [json.loads(line) for line in p1_log.splitlines() if line.strip()]
        assert len(p0_rows) >= 1 and all(r["peer"] == "peer_0" for r in p0_rows)
        assert len(p1_rows) >= 1 and all(r["peer"] == "peer_1" for r in p1_rows)
        await rollout.close()

        trace = rollout.trace
        assert not trace.has_error
        assert trace.last_reply == "READ OK: from-peer-1"
        assert trace.num_branches == 2
        assert len(trace.info["team_peer_roots"]) == 2
        await rollout.harness.score(trace, rollout.runtime)
        assert trace.metrics["team_size"] == 2.0
        assert trace.metrics["team_messages_sent"] == 1.0
        assert trace.metrics["team_silent_team"] == 0.0
    finally:
        await interception.stop()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_team_harness_peer_error_aborts_whole_team() -> None:
    """Hydra rule: an infra/provider failure on any peer marks the entire team trace errored."""
    peer1_failed = asyncio.Event()

    async def handle_chat(request: web.Request) -> web.Response:
        body = await request.json()
        full_text = "\n".join(str(m.get("content", "")) for m in body["messages"])
        if "You are `peer_1`" in full_text:
            peer1_failed.set()
            return web.json_response({"error": "bad request"}, status=400)
        # Hold peer_0 open until peer_1's error lands and aborts the team (avoid timing flake).
        try:
            await asyncio.wait_for(peer1_failed.wait(), timeout=15.0)
            await asyncio.sleep(5.0)
        except TimeoutError:
            pass
        return _chat_completion_response(
            content="lead finished", stream=bool(body.get("stream"))
        )

    mock_app = web.Application()
    mock_app.router.add_post("/v1/chat/completions", handle_chat)
    runner = web.AppRunner(mock_app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    mock_port = site._server.sockets[0].getsockname()[1]

    interception = InterceptionServer()
    await interception.start()
    try:
        harness_cfg = TeamHarnessConfig(
            size=2,
            harness=NullHarnessConfig(id="null"),
            peer_transcripts=False,
            isolated_home=False,
        )
        rollout = Rollout(
            task=_SimpleTask(TaskData(prompt="Test failure propagation.")),
            harness=load_harness(harness_cfg),
            route=ModelRoute(
                ctx=ModelContext(
                    model="mock-model",
                    client=EvalClientConfig(
                        base_url=f"http://127.0.0.1:{mock_port}/v1",
                        api_key_var="EMPTY",
                    ),
                    sampling=SamplingConfig(max_tokens=64),
                )
            ),
            runtime_config=SubprocessConfig(),
            agent_config=AgentConfig(harness=harness_cfg, runtime=SubprocessConfig()),
            interception=interception,
            timeouts=RolloutTimeouts(),
            limits=RolloutLimits(),
        )
        assert await rollout.open()
        await rollout.step()
        await rollout.close()

        assert rollout.trace.has_error is True
    finally:
        await interception.stop()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_team_mcp_bounded_previews_pagination_and_large_final_response() -> None:
    """Notifications and wait_messages preview-bound long bodies and requeue overflow cleanly."""
    bus = TeamBus(
        ["peer_0", "peer_1"],
        max_message_bytes=4096,
        notification_preview_chars=120,
        max_response_bytes=1024,
    )
    bus.record_turn_committed("peer_1", 10)
    bus.record_turn_committed("peer_1", 11)
    server = TeamMCPServer(bus)
    await server.start()
    try:
        # 1. Long message is preview-truncated on wait_messages, then paged in full via read_messages.
        long_body = ("A" * 500) + ("B" * 500) + ("C" * 500)
        await bus.send_message("peer_1", "peer_0", long_body, sender_node=10)

        preview_text = await server._dispatch(
            "peer_0", "wait_messages", {"timeout_s": 1.0}
        )
        assert len(preview_text.encode("utf-8")) <= 1024
        assert "truncated: showing chars 0..120 of 1500" in preview_text
        assert "read_messages(after=0, limit=1, offset_chars=120)" in preview_text
        assert bus.snapshot_delivered_senders("peer_0") == {10}
        bus.ack_delivered_senders("peer_0", {10})

        page1 = await server._dispatch(
            "peer_0", "read_messages", {"after": 0, "limit": 1, "offset_chars": 0}
        )
        assert len(page1.encode("utf-8")) <= 1024
        assert "AAAA" in page1 and "offset_chars=" in page1
        # Continue from the reported offset_chars until the tail ("CCCC") is received.
        marker = "offset_chars="
        idx = page1.index(marker) + len(marker)
        next_offset = int(page1[idx : page1.index(")", idx)])
        page2 = await server._dispatch(
            "peer_0",
            "read_messages",
            {"after": 0, "limit": 1, "offset_chars": next_offset},
        )
        assert len(page2.encode("utf-8")) <= 1024
        assert "CCCC" in page2

        # 2. A burst of unread messages exceeding max_response_bytes requeues overflow without loss.
        for i in range(6):
            await bus.send_message(
                "peer_1", "peer_0", f"burst-{i}-" + ("x" * 180), sender_node=11
            )
        first_batch = await server._dispatch(
            "peer_0", "wait_messages", {"timeout_s": 1.0}
        )
        assert len(first_batch.encode("utf-8")) <= 1024
        assert "omitted due to response budget" in first_batch
        assert len(bus.peers["peer_0"].unread) > 0

        # Drain remaining unread bursts cleanly via wait_messages without dropping any message.
        seen_bursts = {i for i in range(6) if f"burst-{i}-" in first_batch}
        while bus.peers["peer_0"].unread:
            nxt = await server._dispatch("peer_0", "wait_messages", {"timeout_s": 1.0})
            assert len(nxt.encode("utf-8")) <= 1024
            seen_bursts.update(i for i in range(6) if f"burst-{i}-" in nxt)
        assert seen_bursts == set(range(6))

        # 3. Harness-emitted final-response exceeding max_message_bytes truncates safely instead of raising.
        huge_reply = "Z" * 8000
        msg, recipients, _ = await bus.send_message(
            "peer_1", "peer_0", huge_reply, kind="final-response", sender_node=11
        )
        assert recipients == ["peer_0"]
        assert len(msg.text.encode("utf-8")) <= 4096
        assert msg.text.endswith("[truncated]")
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_team_blackboard_silent_notes_search_and_idempotency() -> None:
    """`to='board'` appends silent notes without waking peers; `read_messages` filters & links edges."""
    pushed: list[tuple[str, int]] = []

    async def push(peer_id: str, msg: Any) -> bool:
        pushed.append((peer_id, msg.seq))
        return True

    bus = TeamBus(["peer_0", "peer_1", "peer_2"], push_hook=push)
    bus.record_turn_committed("peer_1", 21)
    bus.record_turn_committed("peer_2", 22)
    server = TeamMCPServer(bus)
    await server.start()
    try:
        # 1. Silent blackboard note does not push or queue unread for anyone.
        receipt_json = await server._dispatch(
            "peer_1",
            "send_message",
            {
                "to": "board",
                "text": "Found SEC 10-K revenue = $4.2B in filing.txt",
                "idempotency_key": "req-1",
            },
        )
        receipt = json.loads(receipt_json)
        assert receipt["ok"] is True
        assert receipt["to"] == "board"
        assert receipt["kind"] == "note"
        assert receipt["delivered"] == 0
        assert pushed == []
        assert bus.peers["peer_0"].unread == []
        assert bus.peers["peer_2"].unread == []
        assert bus.notes == 1

        # 2. Retrying the same idempotency_key with identical payload deduplicates cleanly.
        retry_json = await server._dispatch(
            "peer_1",
            "send_message",
            {
                "to": "board",
                "text": "Found SEC 10-K revenue = $4.2B in filing.txt",
                "idempotency_key": "req-1",
            },
        )
        assert json.loads(retry_json)["seq"] == receipt["seq"]
        assert len(bus.history) == 1
        assert bus.notes == 1

        # Conflicting payload on the same idempotency_key raises ValueError.
        with pytest.raises(ValueError, match="different payload"):
            await server._dispatch(
                "peer_1",
                "send_message",
                {
                    "to": "board",
                    "text": "Different text",
                    "idempotency_key": "req-1",
                },
            )

        # 3. Another peer sends a normal DM, then peer_0 searches only blackboard notes by query/sender.
        await bus.send_message("peer_2", "peer_0", "Working on margins", sender_node=22)
        found = await server._dispatch(
            "peer_0",
            "read_messages",
            {"after": 0, "query": "10-k", "sender": "peer_1", "kind": "note"},
        )
        assert 'to="board"' in found
        assert 'type="note"' in found
        assert "4.2B" in found
        assert "margins" not in found
        # Reading peer_1's silent note records peer_1's sender node for an exact causal edge!
        assert 21 in bus.snapshot_delivered_senders("peer_0")
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_team_shared_max_turns_stops_whole_team_cleanly() -> None:
    """Shared `RolloutLimits(max_turns=...)` caps total team turns and marks the trace truncated."""
    calls = 0

    async def handle_chat(request: web.Request) -> web.Response:
        nonlocal calls
        calls += 1
        body = await request.json()
        stream = bool(body.get("stream"))
        return _chat_completion_response(
            tool_calls=[
                {
                    "id": f"call_{calls}",
                    "type": "function",
                    "function": {
                        "name": "team_send_message",
                        "arguments": json.dumps({"to": "board", "text": f"n-{calls}"}),
                    },
                }
            ],
            stream=stream,
        )

    mock_app = web.Application()
    mock_app.router.add_post("/v1/chat/completions", handle_chat)
    runner = web.AppRunner(mock_app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    mock_port = site._server.sockets[0].getsockname()[1]

    interception = InterceptionServer()
    await interception.start()
    try:
        harness_cfg = TeamHarnessConfig(
            size=2,
            harness=NullHarnessConfig(id="null"),
            peer_transcripts=False,
            isolated_home=False,
        )
        rollout = Rollout(
            task=_SimpleTask(TaskData(prompt="Test shared team turn cap.")),
            harness=load_harness(harness_cfg),
            route=ModelRoute(
                ctx=ModelContext(
                    model="mock-model",
                    client=EvalClientConfig(
                        base_url=f"http://127.0.0.1:{mock_port}/v1",
                        api_key_var="EMPTY",
                    ),
                    sampling=SamplingConfig(max_tokens=128),
                )
            ),
            runtime_config=SubprocessConfig(),
            agent_config=AgentConfig(harness=harness_cfg, runtime=SubprocessConfig()),
            interception=interception,
            timeouts=RolloutTimeouts(),
            limits=RolloutLimits(max_turns=3),
        )
        assert await rollout.open()
        await rollout.step()
        await rollout.close()

        trace = rollout.trace
        assert not trace.has_error
        assert trace.stop_condition == "max_turns"
        assert trace.is_truncated is True
        # Two concurrent peers can have one extra turn already in flight as the 3rd commits.
        assert 3 <= trace.num_turns <= 4
    finally:
        await interception.stop()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_team_multi_turn_persists_bus_and_peer_branches() -> None:
    """Multiple outer `turn()` calls preserve TeamBus history/blackboard and peer branches."""
    p1_turn2_done = asyncio.Event()

    async def handle_chat(request: web.Request) -> web.Response:
        body = await request.json()
        messages = body["messages"]
        stream = bool(body.get("stream"))
        full_text = "\n".join(str(m.get("content", "")) for m in messages)
        tool_msgs = [m for m in messages if m.get("role") == "tool"]

        if "You are `peer_1`" in full_text:
            # Outer turn 1: write a silent blackboard note, then finish turn.
            if "FOLLOWUP_TURN_2" not in full_text:
                if not tool_msgs:
                    return _chat_completion_response(
                        tool_calls=[
                            {
                                "id": "p1_note",
                                "type": "function",
                                "function": {
                                    "name": "team_send_message",
                                    "arguments": json.dumps(
                                        {"to": "board", "text": "FACT=42"}
                                    ),
                                },
                            }
                        ],
                        stream=stream,
                    )
                return _chat_completion_response(
                    content="p1-turn1-ready", stream=stream
                )

            # Outer turn 2 on peer_1's preserved branch: read the persisted blackboard note and report.
            assert "p1-turn1-ready" in full_text
            if len(tool_msgs) == 1:
                return _chat_completion_response(
                    tool_calls=[
                        {
                            "id": "p1_read_board",
                            "type": "function",
                            "function": {
                                "name": "team_read_messages",
                                "arguments": json.dumps(
                                    {"after": 0, "kind": "note", "query": "fact"}
                                ),
                            },
                        }
                    ],
                    stream=stream,
                )
            if len(tool_msgs) == 2:
                assert "FACT=42" in str(tool_msgs[-1].get("content", ""))
                return _chat_completion_response(
                    tool_calls=[
                        {
                            "id": "p1_send_confirmed",
                            "type": "function",
                            "function": {
                                "name": "team_send_message",
                                "arguments": json.dumps(
                                    {"to": "peer_0", "text": "CONFIRMED_FACT_42"}
                                ),
                            },
                        }
                    ],
                    stream=stream,
                )
            p1_turn2_done.set()
            return _chat_completion_response(content="p1-turn2-done", stream=stream)

        # peer_0 path
        if "FOLLOWUP_TURN_2" not in full_text:
            if not tool_msgs:
                return _chat_completion_response(
                    tool_calls=[
                        {
                            "id": "p0_wait_1",
                            "type": "function",
                            "function": {
                                "name": "team_wait_messages",
                                "arguments": json.dumps({"timeout_s": 20.0}),
                            },
                        }
                    ],
                    stream=stream,
                )
            return _chat_completion_response(content="OUTER_TURN_1_OK", stream=stream)

        # Outer turn 2 on peer_0's preserved branch (still sees OUTER_TURN_1_OK!).
        assert "OUTER_TURN_1_OK" in full_text
        if len(tool_msgs) == 1:
            return _chat_completion_response(
                tool_calls=[
                    {
                        "id": "p0_wait_2",
                        "type": "function",
                        "function": {
                            "name": "team_wait_messages",
                            "arguments": json.dumps({"timeout_s": 20.0}),
                        },
                    }
                ],
                stream=stream,
            )
        assert "CONFIRMED_FACT_42" in str(tool_msgs[-1].get("content", ""))
        await asyncio.wait_for(p1_turn2_done.wait(), timeout=5.0)
        await asyncio.sleep(0.05)
        return _chat_completion_response(content="OUTER_TURN_2_OK", stream=stream)

    mock_app = web.Application()
    mock_app.router.add_post("/v1/chat/completions", handle_chat)
    runner = web.AppRunner(mock_app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    mock_port = site._server.sockets[0].getsockname()[1]

    interception = InterceptionServer()
    await interception.start()
    try:
        harness_cfg = TeamHarnessConfig(
            size=2,
            harness=NullHarnessConfig(id="null"),
            peer_transcripts=False,
            isolated_home=False,
        )
        rollout = Rollout(
            task=_SimpleTask(TaskData(prompt="Multi-turn team task.")),
            harness=load_harness(harness_cfg),
            route=ModelRoute(
                ctx=ModelContext(
                    model="mock-model",
                    client=EvalClientConfig(
                        base_url=f"http://127.0.0.1:{mock_port}/v1",
                        api_key_var="EMPTY",
                    ),
                    sampling=SamplingConfig(max_tokens=128),
                )
            ),
            runtime_config=SubprocessConfig(),
            agent_config=AgentConfig(harness=harness_cfg, runtime=SubprocessConfig()),
            interception=interception,
            timeouts=RolloutTimeouts(),
            limits=RolloutLimits(),
        )
        assert await rollout.open()
        await rollout.step()
        assert rollout.trace.last_reply == "OUTER_TURN_1_OK"
        from verifiers.v1.types import UserMessage

        await rollout.step([UserMessage(content="FOLLOWUP_TURN_2")])
        assert rollout.trace.last_reply == "OUTER_TURN_2_OK"
        await rollout.close()

        trace = rollout.trace
        assert not trace.has_error
        assert trace.info["team"]["notes"] == 1
        assert trace.info["team"]["dms"] == 1
    finally:
        await interception.stop()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_team_harness_isolates_prime_agent_acp_peers() -> None:
    """Each peer gets its own trace.id-derived state dir, daemon socket, models.json,
    system prompt, and ACP runner dir when wrapping PrimeAgentHarness (and other CLI/ACP
    harnesses), while sharing one rollout Trace and cleaning up every peer."""
    from verifiers.v1.acp import ACPHarnessSession
    from verifiers.v1.harnesses.prime_agent.harness import (
        ENV_AGENT_DIR,
        PrimeAgentHarness,
        PrimeAgentHarnessConfig,
    )
    from verifiers.v1.runtimes.backends.subprocess import SubprocessBackend
    from verifiers.v1.trace import AgentInfo, Trace, TraceTask

    harness_cfg = TeamHarnessConfig(
        size=2,
        harness=PrimeAgentHarnessConfig(id="prime_agent"),
        peer_transcripts=False,
        isolated_home=True,
    )
    team = load_harness(harness_cfg)
    assert isinstance(team.inner, PrimeAgentHarness)

    backend = SubprocessBackend(SubprocessConfig())
    await backend.start()
    runtime = backend.bind()
    data = TaskData(prompt="Collaborate on the repo.", system_prompt="Base system.")
    trace = Trace(
        id="trace-pa-isolation-test",
        agent=AgentInfo(config=AgentConfig(harness=harness_cfg)),
        task=TraceTask(type="Task", data=data),
    )
    ctx = ModelContext(
        model="openai/gpt-5",
        client=EvalClientConfig(
            base_url="http://127.0.0.1:8000/v1",
            api_key_var="EMPTY",
        ),
        sampling=SamplingConfig(max_tokens=128),
    )

    session = await team.session(
        ctx,
        trace,
        runtime,
        "http://127.0.0.1:9999/v1",
        "secret-key",
        {},
        data,
    )
    try:
        await session._ensure_team_started(2)
        s0 = session._peer_sessions["peer_0"]
        s1 = session._peer_sessions["peer_1"]
        assert isinstance(s0, ACPHarnessSession)
        assert isinstance(s1, ACPHarnessSession)

        # 1) ACP runner dirs and PrimeAgent state dirs / daemon sockets are completely disjoint.
        assert s0._dir != s1._dir
        assert s0._dir.endswith("-peer_0")
        assert s1._dir.endswith("-peer_1")

        dir0 = s0.config.env[ENV_AGENT_DIR]
        dir1 = s1.config.env[ENV_AGENT_DIR]
        assert dir0 != dir1
        sock0 = s0.config.command[s0.config.command.index("--daemon-socket") + 1]
        sock1 = s1.config.command[s1.config.command.index("--daemon-socket") + 1]
        assert sock0 != sock1

        # 2) models.json points each peer to its own /team/{peer_id} interception prefix.
        m0 = json.loads((await runtime.read(f"{dir0}/models.json")).decode())
        m1 = json.loads((await runtime.read(f"{dir1}/models.json")).decode())
        assert (
            m0["providers"]["openai"]["baseUrl"] == "http://127.0.0.1:9999/team/peer_0"
        )
        assert (
            m1["providers"]["openai"]["baseUrl"] == "http://127.0.0.1:9999/team/peer_1"
        )

        # 3) Each peer gets a symmetric peer prompt (no lead role) and peer-scoped team MCP URL.
        sp0 = (await runtime.read(f"{dir0}/system-prompt.md")).decode()
        sp1 = (await runtime.read(f"{dir1}/system-prompt.md")).decode()
        assert "You are `peer_0` in a symmetric peer-to-peer team" in sp0
        assert "You are `peer_1` in a symmetric peer-to-peer team" in sp1
        assert "team lead" not in sp0.lower()
        assert "team lead" not in sp1.lower()
        assert s0.mcp_urls["team"] != s1.mcp_urls["team"]

        # 4) Peer root_reply writes are captured locally on _PeerTrace without racing on trace.root_reply.
        s0.trace.root_reply = "PEER0_ANSWER"
        s1.trace.root_reply = "PEER1_ANSWER"
        assert trace.root_reply is None
        assert s0.trace.peer_root_reply == "PEER0_ANSWER"
        assert s1.trace.peer_root_reply == "PEER1_ANSWER"
        s1.trace.info["shared_marker"] = True
        assert trace.info["shared_marker"] is True
    finally:
        await session.close()
        await team.cleanup(trace, runtime)
        await backend.stop()

    # 5) cleanup() removed both peer state directories cleanly.
    import os

    assert not os.path.exists(dir0)
    assert not os.path.exists(dir1)


@pytest.mark.asyncio
async def test_team_bus_edge_cases_idempotency_cancellation_and_wake_pause() -> None:
    """Verify history read edge dedup, idempotent piggyback/cancellation, MCP _meta,
    filtered pagination hints, and wait_for_wake pause/status semantics."""
    from verifiers.v1.harnesses.team.prompts import format_messages_bounded
    from verifiers.v1.harnesses.utils.mcp import mcp_client

    # 1) Historical read_messages must NOT restamp already-delivered causal edges.
    bus = TeamBus(["peer_0", "peer_1", "peer_2"])
    bus.record_turn_committed("peer_1", 10)
    await bus.send_message("peer_1", "peer_0", "first update", sender_node=10)
    msgs, _ = await bus.wait_messages("peer_0", timeout_s=1.0)
    assert len(msgs) == 1
    assert bus.snapshot_delivered_senders("peer_0") == {10}
    bus.ack_delivered_senders("peer_0", {10})
    assert bus.snapshot_delivered_senders("peer_0") == set()
    # Re-reading history must not re-add node 10 to delivered_senders.
    hist = bus.read_messages("peer_0", after=0)
    assert len(hist) == 1
    assert bus.snapshot_delivered_senders("peer_0") == set()

    # 2) Idempotent retry preserves piggybacked unread messages without double-requeue.
    bus.record_turn_committed("peer_2", 20)
    await bus.send_message("peer_2", "peer_0", "piggyback payload", sender_node=20)
    server = TeamMCPServer(bus)
    await server.start()
    try:
        r1 = await server._dispatch(
            "peer_0",
            "send_message",
            {"to": "peer_1", "text": "hello", "idempotency_key": "idem-pb-1"},
        )
        assert "piggyback payload" in r1
        r2 = await server._dispatch(
            "peer_0",
            "send_message",
            {"to": "peer_1", "text": "hello", "idempotency_key": "idem-pb-1"},
        )
        assert r2 == r1

        # 3) MCP _meta.idempotency_key deduplicates retries over Streamable HTTP.
        async with mcp_client({"url": server.peer_url("peer_0")}) as c0:
            res_a = await c0.call_tool(
                "send_message",
                {"to": "board", "text": "mcp-idem-note"},
                meta={"idempotency_key": "mcp-key-42"},
            )
            res_b = await c0.call_tool(
                "send_message",
                {"to": "board", "text": "mcp-idem-note"},
                meta={"idempotency_key": "mcp-key-42"},
            )
            assert (
                json.loads(res_a.content[0].text)["seq"]
                == json.loads(res_b.content[0].text)["seq"]
            )
    finally:
        await server.stop()

    # 4) Cancellation mid-_push_hook delivers to remaining recipients before propagating.
    push_entered = asyncio.Event()

    async def slow_push(peer_id: str, _msg: Any) -> bool:
        push_entered.set()
        await asyncio.sleep(10.0)
        return True

    bus2 = TeamBus(["peer_0", "peer_1", "peer_2"], push_hook=slow_push)
    send_task = asyncio.create_task(
        bus2.send_message(
            "peer_0", "all", "broadcast under cancel", idempotency_key="k-c"
        )
    )
    await push_entered.wait()
    send_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await send_task
    assert [m.text for m in bus2.peers["peer_1"].unread] == ["broadcast under cancel"]
    assert [m.text for m in bus2.peers["peer_2"].unread] == ["broadcast under cancel"]

    # 5) wait_for_wake sets status="running" on immediate return and preserves unread when paused.
    bus3 = TeamBus(["peer_0", "peer_1"])
    bus3.set_status("peer_1", "done")
    await bus3.send_message("peer_0", "peer_1", "wake now")
    bus3.pause_turn()
    assert await bus3.wait_for_wake("peer_1") == []
    assert len(bus3.peers["peer_1"].unread) == 1
    bus3.resume_turn()
    woken = await bus3.wait_for_wake("peer_1")
    assert [m.text for m in woken] == ["wake now"]
    assert bus3.peers["peer_1"].status == "running"

    # 6) Filtered pagination preserves filters, omits filters on single-message continuation,
    # and strictly respects max_bytes even with long filter strings.
    bus4 = TeamBus(["peer_0", "peer_1"])
    m1, _, _ = await bus4.send_message("peer_1", "board", "ALPHA " + ("x" * 600))
    m2, _, _ = await bus4.send_message("peer_1", "board", "ALPHA second " + ("y" * 300))
    rendered, included, remaining = format_messages_bounded(
        [m1, m2],
        max_bytes=500,
        preview_chars=100,
        continuation_filters={"query": "ALPHA", "kind": "note"},
    )
    assert len(included) == 1 and remaining == 1
    assert len(rendered.encode("utf-8")) <= 500
    assert 'query="ALPHA"' in rendered
    assert 'kind="note"' in rendered
    assert "finish seq 1 via read_messages(after=0, limit=1, offset_chars=" in rendered
    assert 'then call read_messages(after=1, query="ALPHA", kind="note")' in rendered

    # Long query (200 chars): exact footer reservation keeps response <= max_bytes and advances preview.
    long_query = "q" * 200
    rendered_long, inc_long, rem_long = format_messages_bounded(
        [m1, m2],
        max_bytes=800,
        continuation_filters={"query": long_query, "kind": "note"},
    )
    assert len(inc_long) == 1 and rem_long == 1
    assert len(rendered_long.encode("utf-8")) <= 800
    assert "offset_chars=0)" not in rendered_long  # preview actually advanced past 0
    assert f'query="{long_query}"' in rendered_long

    # Extremely long query (> max_bytes): falls back to filter-free footer and still fits budget.
    huge_query = "z" * 1200
    rendered_huge, inc_huge, rem_huge = format_messages_bounded(
        [m1, m2],
        max_bytes=500,
        continuation_filters={"query": huge_query},
    )
    assert len(inc_huge) == 1 and rem_huge == 1
    assert len(rendered_huge.encode("utf-8")) <= 500
    assert "offset_chars=0)" not in rendered_huge
    assert "with the same filters" in rendered_huge

    # 7) Concurrent overlapping send_message retries with the same idempotency key deduplicate in-flight.
    push_gate = asyncio.Event()
    push_started = asyncio.Event()
    push_calls = 0

    async def gated_push(_peer_id: str, _msg: Any) -> bool:
        nonlocal push_calls
        push_calls += 1
        push_started.set()
        await push_gate.wait()
        return True

    bus5 = TeamBus(["peer_0", "peer_1"])
    bus5.set_status("peer_0", "idle")
    await bus5.send_message("peer_1", "peer_0", "pending piggyback")
    bus5.set_status("peer_1", "running")
    bus5.set_push_hook(gated_push)
    srv5 = TeamMCPServer(bus5)
    t1 = asyncio.create_task(
        srv5._dispatch(
            "peer_0",
            "send_message",
            {"to": "peer_1", "text": "once only", "idempotency_key": "race-1"},
        )
    )
    await push_started.wait()
    t2 = asyncio.create_task(
        srv5._dispatch(
            "peer_0",
            "send_message",
            {"to": "peer_1", "text": "once only", "idempotency_key": "race-1"},
        )
    )
    await asyncio.sleep(0.01)
    push_gate.set()
    resp1, resp2 = await asyncio.gather(t1, t2)
    assert resp1 == resp2
    assert "pending piggyback" in resp1
    assert push_calls == 1
    assert sum(1 for m in bus5.history if m.text == "once only") == 1


def _make_dummy_trace() -> Any:
    from verifiers.v1.trace import AgentInfo, Trace, TraceTask

    return Trace(
        task=TraceTask(type="Task", data=TaskData(prompt="go")),
        agent=AgentInfo(config=AgentConfig()),
    )


@pytest.mark.asyncio
async def test_team_harness_forwards_skills_and_isolates_per_runtime_inner() -> None:
    """Task/team skills merge onto inner harness, isolate per backend, and match derived runtime views on cleanup."""
    from verifiers.v1.runtimes.backends.subprocess import SubprocessBackend

    cfg = TeamHarnessConfig(
        size=2,
        skills=["outer-skill"],
        harness=BashHarnessConfig(id="bash", skills=["inner-skill", "outer-skill"]),
    )
    team = load_harness(cfg)
    assert [str(p) for p in team.inner.config.skills] == ["outer-skill", "inner-skill"]

    rt1 = SubprocessBackend(SubprocessConfig()).bind()
    rt1_view = rt1.with_env({"FOO": "bar"})
    rt2 = SubprocessBackend(SubprocessConfig()).bind()
    inner1 = team._inner_for(rt1_view)
    inner2 = team._inner_for(rt2)
    assert inner1 is not inner2
    assert inner1 is team._inner_for(rt1)
    assert [str(p) for p in inner1.config.skills] == ["outer-skill", "inner-skill"]

    cleaned: list[Any] = []

    async def fake_cleanup(trace: Any, runtime: Any) -> None:
        cleaned.append((inner1, runtime))

    inner1.cleanup = fake_cleanup  # type: ignore[method-assign]
    await team.cleanup(_make_dummy_trace(), rt1)
    assert len(cleaned) == 2
    assert team._runtime_key(rt1) not in team._inner_by_backend


@pytest.mark.asyncio
async def test_team_harness_same_batch_lead_completion_does_not_hide_peer_error() -> (
    None
):
    """A teammate failure in the same scheduling window as lead completion must still fail the turn."""
    from verifiers.v1.harness import HarnessSession
    from verifiers.v1.harnesses.team.harness import TeamHarnessSession
    from verifiers.v1.runtimes.backends.subprocess import SubprocessBackend

    class _FakeStatefulSession(HarnessSession):
        def __init__(self, peer_id: str, gate: asyncio.Event) -> None:
            self.peer_id = peer_id
            self.gate = gate

        async def turn(self, messages: Any = None) -> None:
            await self.gate.wait()
            if self.peer_id == "peer_1":
                raise RuntimeError("teammate boom")

        async def close(self) -> None:
            return None

    cfg = TeamHarnessConfig(size=2, peer_transcripts=False, harness=BashHarnessConfig())
    team = load_harness(cfg)
    rt = SubprocessBackend(SubprocessConfig()).bind()
    trace = _make_dummy_trace()
    gate = asyncio.Event()
    sess = TeamHarnessSession(
        team,
        team.inner,
        None,
        ModelContext(model="test-model", client=None),  # type: ignore[arg-type]
        trace,
        rt,
        "http://127.0.0.1:1/v1",
        "secret",
        {},
        TaskData(prompt="go"),
    )
    bus = TeamBus(["peer_0", "peer_1"])
    sess._bus = bus
    sess._peer_runtimes = {"peer_0": rt, "peer_1": rt}
    sess._peer_data = {"peer_0": TaskData(prompt="go"), "peer_1": TaskData(prompt="go")}
    sess._peer_team_mcp_urls = {
        "peer_0": "http://127.0.0.1:1/mcp/peer_0",
        "peer_1": "http://127.0.0.1:1/mcp/peer_1",
    }
    sess._peer_sessions = {
        "peer_0": _FakeStatefulSession("peer_0", gate),
        "peer_1": _FakeStatefulSession("peer_1", gate),
    }

    async def _release() -> None:
        await asyncio.sleep(0.01)
        gate.set()

    releaser = asyncio.create_task(_release())
    try:
        with pytest.raises(RuntimeError, match="teammate boom"):
            await sess.turn()
    finally:
        await releaser
        await sess.close()


@pytest.mark.asyncio
async def test_team_harness_cancelled_resumable_peer_stays_on_resume_for_subsequent_wakes() -> (
    None
):
    """After a cancelled stateful peer falls back to `resume`, later wakes must not touch the dead session."""
    from verifiers.v1.harness import HarnessSession
    from verifiers.v1.harnesses.team.harness import TeamHarnessSession
    from verifiers.v1.runtimes.backends.subprocess import SubprocessBackend

    resume_calls: list[str] = []
    dead_session_turns = 0
    dead_session_closed = False

    class _LeadSession(HarnessSession):
        def __init__(self, bus: TeamBus, resume_events: list[asyncio.Event]) -> None:
            self.bus = bus
            self.resume_events = resume_events

        async def turn(self, messages: Any = None) -> None:
            await self.bus.send_message("peer_0", "peer_1", "wake 1")
            await asyncio.wait_for(self.resume_events[0].wait(), timeout=2.0)
            await self.bus.send_message("peer_0", "peer_1", "wake 2")
            await asyncio.wait_for(self.resume_events[1].wait(), timeout=2.0)

        async def close(self) -> None:
            return None

    class _CancelledPeerSession(HarnessSession):
        def __init__(self) -> None:
            pass

        async def turn(self, messages: Any = None) -> None:
            nonlocal dead_session_turns
            dead_session_turns += 1
            raise AssertionError("dead cancelled session must not be reused")

        async def close(self) -> None:
            nonlocal dead_session_closed
            dead_session_closed = True

    class _ResumableInner:
        SUPPORTS_RESUME = True
        EXECUTES_CODE = False

    cfg = TeamHarnessConfig(size=2, peer_transcripts=False, harness=BashHarnessConfig())
    team = load_harness(cfg)
    rt = SubprocessBackend(SubprocessConfig()).bind()
    trace = _make_dummy_trace()
    bus = TeamBus(["peer_0", "peer_1"])
    resume_events = [asyncio.Event(), asyncio.Event()]
    sess = TeamHarnessSession(
        team,
        _ResumableInner(),  # type: ignore[arg-type]
        None,
        ModelContext(model="test-model", client=None),  # type: ignore[arg-type]
        trace,
        rt,
        "http://127.0.0.1:1/v1",
        "secret",
        {},
        TaskData(prompt="go"),
    )
    sess._bus = bus
    sess._turn_count = (
        1  # Simulate follow-up outer turn after peer_1 was cancelled mid-turn.
    )
    sess._cancelled_stateful_peers.add("peer_1")
    sess._peer_runtimes = {"peer_0": rt, "peer_1": rt}
    sess._peer_data = {"peer_0": TaskData(prompt="go"), "peer_1": TaskData(prompt="go")}
    sess._peer_team_mcp_urls = {
        "peer_0": "http://127.0.0.1:1/mcp/peer_0",
        "peer_1": "http://127.0.0.1:1/mcp/peer_1",
    }
    sess._peer_sessions = {
        "peer_0": _LeadSession(bus, resume_events),
        "peer_1": _CancelledPeerSession(),
    }

    async def _fake_stateless_turn(
        pid: str,
        _bus: Any,
        _rt: Any,
        _endpoint: str,
        _mcp: dict[str, str],
        _data: Any,
        _tool_url: str | None,
        messages: Any,
    ) -> None:
        resume_calls.append(str(messages))
        resume_events[len(resume_calls) - 1].set()

    sess._run_stateless_branch_turn = _fake_stateless_turn  # type: ignore[method-assign]
    try:
        await sess.turn()
    finally:
        await sess.close()

    assert dead_session_closed
    assert dead_session_turns == 0
    assert len(resume_calls) == 2
    assert "wake 1" in resume_calls[0]
    assert "wake 2" in resume_calls[1]
    assert "peer_1" in sess._resumed_stateless_peers


@pytest.mark.asyncio
async def test_team_harness_bash_mid_turn_inbox_delivery() -> None:
    """A `BashHarness` peer running shell tools receives incoming team messages on the very next turn
    via `TeamMCPServer`'s `?drain_inbox=1` hook without calling `team_wait_messages` or `team_read_messages`."""
    peer_turns: dict[str, int] = {"peer_0": 0, "peer_1": 0}
    peer_1_sent = asyncio.Event()
    peer_0_saw_msg = False

    async def handle_chat(request: web.Request) -> web.Response:
        nonlocal peer_0_saw_msg
        body = await request.json()
        stream = bool(body.get("stream"))
        full_text = "\n".join(str(m.get("content", "")) for m in body["messages"])
        peer = "peer_0" if "You are `peer_0`" in full_text else "peer_1"
        turn_idx = peer_turns[peer]
        peer_turns[peer] += 1

        if peer == "peer_1":
            if turn_idx == 0:
                return _chat_completion_response(
                    tool_calls=[
                        {
                            "id": "tc_p1_send",
                            "type": "function",
                            "function": {
                                "name": "team_send_message",
                                "arguments": json.dumps(
                                    {
                                        "to": "peer_0",
                                        "text": "URGENT_PLAN_OVERRIDE_TOKEN",
                                    }
                                ),
                            },
                        }
                    ],
                    stream=stream,
                )
            peer_1_sent.set()
            return _chat_completion_response(content="peer_1 done", stream=stream)

        # peer_0 never calls team_wait_messages or team_read_messages — only bash!
        if turn_idx == 0:
            # Wait for peer_1 to send its message before peer_0's bash call completes.
            await asyncio.wait_for(peer_1_sent.wait(), timeout=5.0)
            return _chat_completion_response(
                tool_calls=[
                    {
                        "id": "tc_p0_bash",
                        "type": "function",
                        "function": {
                            "name": "bash",
                            "arguments": json.dumps({"command": "echo working"}),
                        },
                    }
                ],
                stream=stream,
            )
        if "URGENT_PLAN_OVERRIDE_TOKEN" in full_text:
            peer_0_saw_msg = True
        return _chat_completion_response(content="peer_0 done", stream=stream)

    mock_app = web.Application()
    mock_app.router.add_post("/v1/chat/completions", handle_chat)
    runner = web.AppRunner(mock_app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    mock_port = site._server.sockets[0].getsockname()[1]

    interception = InterceptionServer()
    await interception.start()
    try:
        harness_cfg = TeamHarnessConfig(
            size=2,
            harness=BashHarnessConfig(id="bash", edit=False),
            peer_transcripts=False,
        )
        rollout = Rollout(
            task=_SimpleTask(TaskData(prompt="Test mid-turn inbox drain.")),
            harness=load_harness(harness_cfg),
            route=ModelRoute(
                ctx=ModelContext(
                    model="mock-model",
                    client=EvalClientConfig(
                        base_url=f"http://127.0.0.1:{mock_port}/v1",
                        api_key_var="EMPTY",
                    ),
                    sampling=SamplingConfig(max_tokens=128),
                )
            ),
            runtime_config=SubprocessConfig(),
            agent_config=AgentConfig(harness=harness_cfg, runtime=SubprocessConfig()),
            interception=interception,
            timeouts=RolloutTimeouts(),
            limits=RolloutLimits(),
        )
        assert await rollout.open()
        await rollout.step()
        trace = await rollout.close()

        assert peer_0_saw_msg, (
            "peer_0 did not receive peer_1's message on the turn right after bash"
        )
        # Verify the causal agent_message edge was stamped onto peer_0's turn 1 node.
        agent_edges = [
            (idx, pl.node)
            for idx, node in enumerate(trace.nodes)
            for pl in node.semantic_parents
            if pl.type == "agent_message"
        ]
        assert agent_edges, "expected agent_message edge from drained inbox delivery"
    finally:
        await interception.stop()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_team_symmetric_peer_0_woken_by_peer_1_and_submit_final_answer() -> None:
    """True peer symmetry: `peer_0` finishes first and parks idle; `peer_1` wakes `peer_0`
    via DM and later calls `submit_final_answer`, recording `trace.root_reply` cleanly."""
    peer_turns: dict[str, int] = {"peer_0": 0, "peer_1": 0}
    p0_initial_done = asyncio.Event()

    async def handle_chat(request: web.Request) -> web.Response:
        body = await request.json()
        stream = bool(body.get("stream"))
        full_text = "\n".join(str(m.get("content", "")) for m in body["messages"])
        peer = "peer_0" if "You are `peer_0`" in full_text else "peer_1"
        turn_idx = peer_turns[peer]
        peer_turns[peer] += 1

        if peer == "peer_0":
            if turn_idx == 0:
                p0_initial_done.set()
                # peer_0 finishes immediately without tool calls -> parks idle!
                return _chat_completion_response(
                    content="peer_0 initial idle", stream=stream
                )
            # peer_0 was woken by peer_1's DM!
            assert "WAKE_PEER_0_CHECK" in full_text
            if turn_idx == 1:
                return _chat_completion_response(
                    tool_calls=[
                        {
                            "id": "p0_reply_p1",
                            "type": "function",
                            "function": {
                                "name": "team_send_message",
                                "arguments": json.dumps(
                                    {"to": "peer_1", "text": "PEER0_CONFIRMED_42"}
                                ),
                            },
                        }
                    ],
                    stream=stream,
                )
            return _chat_completion_response(
                content="peer_0 back to idle", stream=stream
            )

        # peer_1 waits for peer_0 to finish turn 0, then wakes peer_0 via DM and waits for confirmation.
        if turn_idx == 0:
            await asyncio.wait_for(p0_initial_done.wait(), timeout=5.0)
            await asyncio.sleep(0.05)
            return _chat_completion_response(
                tool_calls=[
                    {
                        "id": "p1_wake_p0",
                        "type": "function",
                        "function": {
                            "name": "team_send_message",
                            "arguments": json.dumps(
                                {"to": "peer_0", "text": "WAKE_PEER_0_CHECK"}
                            ),
                        },
                    }
                ],
                stream=stream,
            )
        if turn_idx == 1:
            return _chat_completion_response(
                tool_calls=[
                    {
                        "id": "p1_wait",
                        "type": "function",
                        "function": {
                            "name": "team_wait_messages",
                            "arguments": json.dumps({"timeout_s": 10.0}),
                        },
                    }
                ],
                stream=stream,
            )
        assert "PEER0_CONFIRMED_42" in full_text
        return _chat_completion_response(
            tool_calls=[
                {
                    "id": "p1_finalize",
                    "type": "function",
                    "function": {
                        "name": "team_submit_final_answer",
                        "arguments": json.dumps({"answer": "PEER1_FINAL_42"}),
                    },
                }
            ],
            stream=stream,
        )

    mock_app = web.Application()
    mock_app.router.add_post("/v1/chat/completions", handle_chat)
    runner = web.AppRunner(mock_app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    mock_port = site._server.sockets[0].getsockname()[1]

    interception = InterceptionServer()
    await interception.start()
    try:
        harness_cfg = TeamHarnessConfig(
            size=2,
            harness=NullHarnessConfig(id="null"),
            peer_transcripts=False,
            isolated_home=False,
            wake_idle_peers=True,
        )
        rollout = Rollout(
            task=_SimpleTask(TaskData(prompt="Verify pure peer symmetry.")),
            harness=load_harness(harness_cfg),
            route=ModelRoute(
                ctx=ModelContext(
                    model="mock-model",
                    client=EvalClientConfig(
                        base_url=f"http://127.0.0.1:{mock_port}/v1",
                        api_key_var="EMPTY",
                    ),
                    sampling=SamplingConfig(max_tokens=128),
                )
            ),
            runtime_config=SubprocessConfig(),
            agent_config=AgentConfig(harness=harness_cfg, runtime=SubprocessConfig()),
            interception=interception,
            timeouts=RolloutTimeouts(),
            limits=RolloutLimits(),
        )
        assert await rollout.open()
        await rollout.step()
        trace = await rollout.close()

        assert not trace.has_error
        assert trace.root_reply == "PEER1_FINAL_42"
        assert trace.last_reply == "PEER1_FINAL_42"
        assert trace.info["team"]["finalized_by"] == "peer_1"
        assert trace.info["team"]["wake_ups"] >= 1
    finally:
        await interception.stop()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_team_references_and_supersedes_targeted_notifications() -> None:
    """`references` + `supersedes` notify the original author, readers, and referencers
    automatically (even on `to='board'`) without spamming unaffected peers."""
    pushed: list[tuple[str, int]] = []

    async def push(peer_id: str, msg: Any) -> bool:
        pushed.append((peer_id, msg.seq))
        return True

    bus = TeamBus(["peer_0", "peer_1", "peer_2", "peer_3"], push_hook=push)
    bus.record_turn_committed("peer_0", 1)
    bus.record_turn_committed("peer_1", 2)
    bus.record_turn_committed("peer_2", 3)
    server = TeamMCPServer(bus)
    await server.start()
    try:
        # peer_0 posts initial claim on board (seq 1).
        r1 = json.loads(
            await server._dispatch(
                "peer_0",
                "send_message",
                {"to": "board", "text": "claim: timeout is 30s"},
            )
        )
        assert r1["seq"] == 1
        assert pushed == []

        # peer_1 reads seq 1 (becomes reader); peer_2 cites seq 1 (becomes referencer);
        # peer_3 never touches seq 1.
        read_p1 = await server._dispatch("peer_1", "read_messages", {"after": 0})
        assert 'seq="1"' in read_p1
        r2 = json.loads(
            await server._dispatch(
                "peer_2",
                "send_message",
                {
                    "to": "board",
                    "text": "building on seq 1",
                    "references": [1],
                },
            )
        )
        assert r2["seq"] == 2
        assert r2["references"] == [1]
        assert pushed == []

        # peer_2 supersedes seq 1 on "board": must notify peer_0 (author) and peer_1 (reader),
        # must NOT notify peer_2 (sender) or peer_3 (unaffected).
        # Also test idempotency with references/supersedes payload validation!
        r3 = json.loads(
            await server._dispatch(
                "peer_2",
                "send_message",
                {
                    "to": "board",
                    "text": "correction: timeout is actually 60s",
                    "references": [1, 2],
                    "supersedes": 1,
                    "idempotency_key": "sup-1",
                },
            )
        )
        assert r3["seq"] == 3
        assert r3["supersedes"] == 1
        assert r3["notified"] == ["peer_0", "peer_1"]
        assert pushed == [("peer_0", 3), ("peer_1", 3)]

        # Same idempotency key with identical payload deduplicates cleanly.
        r3_dup = json.loads(
            await server._dispatch(
                "peer_2",
                "send_message",
                {
                    "to": "board",
                    "text": "correction: timeout is actually 60s",
                    "references": [1, 2],
                    "supersedes": 1,
                    "idempotency_key": "sup-1",
                },
            )
        )
        assert r3_dup["seq"] == 3
        assert len(pushed) == 2

        # Same idempotency key with different supersedes raises ValueError.
        with pytest.raises(ValueError, match="different payload"):
            await server._dispatch(
                "peer_2",
                "send_message",
                {
                    "to": "board",
                    "text": "correction: timeout is actually 60s",
                    "references": [1, 2],
                    "supersedes": 2,
                    "idempotency_key": "sup-1",
                },
            )

        # Reading messages annotates seq 1 with superseded-by="3" and seq 3 with references/supersedes.
        board_view = await server._dispatch("peer_3", "read_messages", {"after": 0})
        assert 'seq="1"' in board_view and 'superseded-by="3"' in board_view
        assert (
            'seq="3"' in board_view
            and 'references="1,2"' in board_view
            and 'supersedes="1"' in board_view
        )

        # Causal sender node 3 (peer_2) was recorded for peer_0 and peer_1, not peer_3.
        assert 3 in bus.snapshot_delivered_senders("peer_0")
        assert 3 in bus.snapshot_delivered_senders("peer_1")
        assert bus.summary()["supersedes"] == 1
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_team_canonical_resource_leases_deterministic_clock_and_turn_expiry() -> (
    None
):
    """Canonical resource leases enforce exclusivity, refresh on activity, and expire
    deterministically under both modeled-clock seconds and fallback committed-turn TTL."""
    # 1) Modeled-clock mode (deterministic clock callback, zero real wall-clock sleeps).
    now = [100.0]
    bus_clk = TeamBus(
        ["peer_0", "peer_1"],
        clock=lambda: now[0],
        resource_lease_seconds=60.0,
    )
    c0 = bus_clk.claim_resource("peer_0", "./src/auth.py", note="fixing token parser")
    assert c0["ok"] is True
    assert c0["resource"] == "src/auth.py"
    assert c0["remaining_s"] == 60.0

    # Conflicting claim by peer_1 fails cleanly with owner + remaining TTL.
    now[0] = 125.0
    c1 = bus_clk.claim_resource("peer_1", "src/auth.py", note="want auth")
    assert c1["ok"] is False
    assert c1["owner"] == "peer_0"
    assert c1["remaining_s"] == 35.0

    # Heartbeat on peer_0's turn commit refreshes lease deadline to 125 + 60 = 185.0.
    bus_clk.record_turn_committed("peer_0", 1)
    now[0] = 170.0
    listed = bus_clk.list_resources(prefix="src/")
    assert len(listed) == 1 and listed[0]["owner"] == "peer_0"
    assert listed[0]["remaining_s"] == 15.0

    # Advance past 185.0 -> lease lazily expires and transfers with handoff note!
    now[0] = 190.0
    c1_takeover = bus_clk.claim_resource("peer_1", "src/auth.py", note="taking over")
    assert c1_takeover["ok"] is True
    assert c1_takeover["owner"] == "peer_1"
    assert c1_takeover["previous_owner"] == "peer_0"
    assert c1_takeover["handoff_note"] == "fixing token parser"
    assert bus_clk.lease_expirations == 1

    # Explicit release stores handoff note for next claimer.
    rel = bus_clk.release_resource("peer_1", "src/auth.py", note="done; run pytest")
    assert rel["ok"] is True
    c0_next = bus_clk.claim_resource("peer_0", "src/auth.py")
    assert c0_next["ok"] is True
    assert c0_next["previous_owner"] == "peer_1"
    assert c0_next["handoff_note"] == "done; run pytest"

    # 2) Turn-count fallback mode (`clock=None`, deterministic committed turns).
    bus_turns = TeamBus(["peer_0", "peer_1"], clock=None, resource_lease_turns=2)
    t0 = bus_turns.claim_resource(
        "peer_0", "tests/test_api.py", note="updating fixtures"
    )
    assert t0["ok"] is True
    assert t0["remaining_turns"] == 2

    # Turn 1 by peer_1 -> age 1 < 2 (still held).
    bus_turns.record_turn_committed("peer_1", 1)
    assert bus_turns.claim_resource("peer_1", "tests/test_api.py")["ok"] is False

    # Turn 2 by peer_0 -> heartbeat refreshes peer_0's lease!
    bus_turns.record_turn_committed("peer_0", 2)
    assert bus_turns.list_resources()[0]["remaining_turns"] == 2

    # Two consecutive turns by peer_1 without peer_0 activity -> expires!
    bus_turns.record_turn_committed("peer_1", 3)
    bus_turns.record_turn_committed("peer_1", 4)
    takeover = bus_turns.claim_resource("peer_1", "tests/test_api.py")
    assert takeover["ok"] is True
    assert takeover["previous_owner"] == "peer_0"
    assert takeover["handoff_note"] == "updating fixtures"

    # Marking owner "done" immediately releases un-released leases on lazy check.
    bus_turns.set_status("peer_1", "done")
    assert bus_turns.list_resources() == []


@pytest.mark.asyncio
async def test_team_workspace_isolation_git_and_nongit_publish_conflict_and_rollback() -> (
    None
):
    """`TeamWorkspaceManager` isolates peers for BOTH non-git snapshots and clean git
    worktrees, enforces conflict rejection without corrupting canonical, and rolls back
    completely when `publish_check_cmd` fails."""
    from verifiers.v1.harnesses.team.workspace import TeamWorkspaceManager
    from verifiers.v1.runtimes.backends.subprocess import SubprocessBackend

    # ── Part A: Non-git workspace (`snapshot` backend) ───────────────────────
    backend_ng = SubprocessBackend(SubprocessConfig())
    await backend_ng.start()
    try:
        rt = backend_ng.bind()
        await rt.write("shared.txt", b"v0\n")

        wm = TeamWorkspaceManager(rt, "trace-nongit-test")
        await wm.setup(["peer_0", "peer_1"])
        assert wm.backend_kind == "snapshot"

        rt0 = wm.wrap_runtime("peer_0", rt)
        rt1 = wm.wrap_runtime("peer_1", rt)

        # Peer edits are isolated before publish.
        await rt0.write("a.txt", b"from-p0\n")
        await rt1.write("b.txt", b"from-p1\n")
        assert (await rt.run(["test", "!", "-e", "a.txt"], {})).exit_code == 0
        assert (await rt.run(["test", "!", "-e", "b.txt"], {})).exit_code == 0

        # Disjoint publishes succeed cleanly and sync teammates' clean files.
        pub0 = await wm.publish("peer_0", message="add a.txt")
        assert pub0["ok"] is True and pub0["published"] == ["a.txt"]
        pub1 = await wm.publish("peer_1", message="add b.txt")
        assert pub1["ok"] is True and pub1["published"] == ["b.txt"]
        assert "a.txt" in pub1["synced_from_canonical"]
        assert (await rt.read("a.txt")) == b"from-p0\n"
        assert (await rt.read("b.txt")) == b"from-p1\n"

        # Concurrent edits to shared.txt -> second peer gets merge conflict, canonical stays intact.
        await rt0.write("shared.txt", b"p0-version\n")
        await rt1.write("shared.txt", b"p1-version\n")
        assert (await wm.publish("peer_0"))["ok"] is True
        conflict = await wm.publish("peer_1")
        assert conflict["ok"] is False
        assert conflict["error"] == "merge conflict"
        assert conflict["conflicts"] == ["shared.txt"]
        assert (await rt.read("shared.txt")) == b"p0-version\n"
        assert wm.conflicts == 1

        await wm.cleanup()
    finally:
        await backend_ng.stop()

    # ── Part B: Clean git repo (`git` worktree backend + publish_check_cmd rollback) ──
    backend_git = SubprocessBackend(SubprocessConfig())
    await backend_git.start()
    try:
        rt = backend_git.bind()
        init_res = await rt.run(
            [
                "sh",
                "-c",
                (
                    "git init -q && git config user.email test@example.com "
                    "&& git config user.name Test && echo 'VALUE=1' > app.py "
                    "&& git add app.py && git commit -q -m init"
                ),
            ],
            {},
        )
        assert init_res.exit_code == 0
        head_before = (await rt.run(["git", "rev-parse", "HEAD"], {})).stdout.strip()

        wm = TeamWorkspaceManager(
            rt,
            "trace-git-test",
            publish_check_cmd='python3 -c "import app; assert app.VALUE == 2"',
        )
        await wm.setup(["peer_0", "peer_1"])
        assert wm.backend_kind == "git"

        rt0 = wm.wrap_runtime("peer_0", rt)
        rt1 = wm.wrap_runtime("peer_1", rt)

        # Failing check rolls back canonical workspace completely!
        await rt0.write("app.py", b"VALUE=999\n")
        bad = await wm.publish("peer_0", message="bad value")
        assert bad["ok"] is False
        assert bad["error"] == "publish_check_cmd failed"
        assert bad["rolled_back"] is True
        assert (await rt.read("app.py")) == b"VALUE=1\n"
        assert wm.check_failures == 1

        # Valid change passes check, lands in canonical working tree (`git diff`), HEAD untouched!
        await rt1.write("app.py", b"VALUE=2\n")
        good = await wm.publish("peer_1", message="good value")
        assert good["ok"] is True and good["published"] == ["app.py"]
        assert (await rt.read("app.py")) == b"VALUE=2\n"
        head_after = (await rt.run(["git", "rev-parse", "HEAD"], {})).stdout.strip()
        assert head_after == head_before
        diff = (await rt.run(["git", "diff"], {})).stdout
        assert "-VALUE=1" in diff and "+VALUE=2" in diff

        await wm.cleanup()
        wt_list = (
            (await rt.run(["git", "worktree", "list"], {})).stdout.strip().splitlines()
        )
        assert len(wt_list) == 1
    finally:
        await backend_git.stop()


@pytest.mark.asyncio
async def test_team_harness_isolated_workspace_end_to_end_bash() -> None:
    """Full end-to-end 2-peer `BashHarness` rollout with `workspace_mode='isolated'` and
    `publish_workspace` merges both peers' isolated edits into the canonical workspace."""
    peer_turns: dict[str, int] = {"peer_0": 0, "peer_1": 0}

    async def handle_chat(request: web.Request) -> web.Response:
        body = await request.json()
        stream = bool(body.get("stream"))
        full_text = "\n".join(str(m.get("content", "")) for m in body["messages"])
        peer = "peer_0" if "You are `peer_0`" in full_text else "peer_1"
        turn_idx = peer_turns[peer]
        peer_turns[peer] += 1

        filename = "part_a.txt" if peer == "peer_0" else "part_b.txt"
        content = "ALPHA_OK" if peer == "peer_0" else "BETA_OK"

        if turn_idx == 0:
            return _chat_completion_response(
                tool_calls=[
                    {
                        "id": f"tc_{peer}_write",
                        "type": "function",
                        "function": {
                            "name": "bash",
                            "arguments": json.dumps(
                                {"command": f"echo '{content}' > {filename} && pwd"}
                            ),
                        },
                    }
                ],
                stream=stream,
            )
        if turn_idx == 1:
            return _chat_completion_response(
                tool_calls=[
                    {
                        "id": f"tc_{peer}_pub",
                        "type": "function",
                        "function": {
                            "name": "team_publish_workspace",
                            "arguments": json.dumps(
                                {"message": f"publish {filename}", "paths": [filename]}
                            ),
                        },
                    }
                ],
                stream=stream,
            )
        return _chat_completion_response(content=f"{peer} published", stream=stream)

    mock_app = web.Application()
    mock_app.router.add_post("/v1/chat/completions", handle_chat)
    runner = web.AppRunner(mock_app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    mock_port = site._server.sockets[0].getsockname()[1]

    interception = InterceptionServer()
    await interception.start()
    try:
        harness_cfg = TeamHarnessConfig(
            size=2,
            harness=BashHarnessConfig(id="bash", edit=False),
            workspace_mode="isolated",
            publish_check_cmd="true",
            peer_transcripts=False,
        )
        rollout = Rollout(
            task=_SimpleTask(TaskData(prompt="Edit isolated workspaces and publish.")),
            harness=load_harness(harness_cfg),
            route=ModelRoute(
                ctx=ModelContext(
                    model="mock-model",
                    client=EvalClientConfig(
                        base_url=f"http://127.0.0.1:{mock_port}/v1",
                        api_key_var="EMPTY",
                    ),
                    sampling=SamplingConfig(max_tokens=128),
                )
            ),
            runtime_config=SubprocessConfig(),
            agent_config=AgentConfig(harness=harness_cfg, runtime=SubprocessConfig()),
            interception=interception,
            timeouts=RolloutTimeouts(),
            limits=RolloutLimits(),
        )
        assert await rollout.open()
        await rollout.step()
        # Verify BOTH files landed in the canonical workspace before teardown!
        assert (await rollout.runtime.read("part_a.txt")).decode().strip() == "ALPHA_OK"
        assert (await rollout.runtime.read("part_b.txt")).decode().strip() == "BETA_OK"
        trace = await rollout.close()

        assert not trace.has_error
        assert trace.info["team"]["workspace_mode"] == "isolated"
        assert trace.info["team"]["workspace_publishes"] == 2
        assert trace.info["team"]["workspace_conflicts"] == 0
        await rollout.harness.score(trace, rollout.runtime)
        assert trace.metrics["team_workspace_publishes"] == 2.0
    finally:
        await interception.stop()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_team_bus_edge_cases_quiescence_supersedes_unread_budget_and_type_error() -> (
    None
):
    """Regression tests for PR #3533 review findings on TeamBus & prompts."""
    # 1) Non-string resource raises TypeError.
    bus = TeamBus(["peer_0", "peer_1", "peer_2"], max_response_bytes=400)
    with pytest.raises(TypeError, match="string"):
        bus.claim_resource("peer_0", 123)  # type: ignore[arg-type]

    # 2) A `done` peer with unread messages must NOT block global quiescence.
    await bus.send_message("peer_0", "peer_1", "unread for done peer")
    bus.set_status("peer_1", "done")
    bus.set_status("peer_2", "idle")
    bus.set_status("peer_0", "idle")
    assert bus.peers["peer_1"].unread
    assert bus.is_globally_quiescent() is True

    # 3) Superseding a message notifies peers that still have it unread.
    bus2 = TeamBus(["peer_0", "peer_1", "peer_2"], max_response_bytes=350)
    m1, _, _ = await bus2.send_message("peer_0", "all", "initial claim")
    assert any(m.seq == m1.seq for m in bus2.peers["peer_1"].unread)
    _, sup_recipients, _ = await bus2.send_message(
        "peer_2", "board", "actually corrected", supersedes=m1.seq
    )
    assert "peer_0" in sup_recipients
    assert "peer_1" in sup_recipients

    # 4) `send_message` receipt + piggyback strictly stays within `max_response_bytes`,
    # and `format_messages_bounded` advances even with many references.
    server = TeamMCPServer(bus2)
    await server.start()
    try:
        refs = []
        for i in range(15):
            msg, _, _ = await bus2.send_message("peer_0", "board", f"note {i}")
            refs.append(msg.seq)
        # Queue a piggyback message for peer_0.
        await bus2.send_message("peer_1", "peer_0", "x" * 200)
        resp = await server._dispatch(
            "peer_0",
            "send_message",
            {"to": "board", "text": "citing many", "references": refs},
        )
        assert len(resp.encode("utf-8")) <= bus2.max_response_bytes

        # Formatting a message with many references within a tight budget must still advance.
        big_ref_msg = bus2.history[-1]
        rendered, included, remaining = format_messages_bounded(
            [big_ref_msg], max_bytes=200
        )
        assert len(included) == 1
        assert remaining == 0
        assert rendered
    finally:
        await server.stop()

    # 5) `summary()` is pure / read-only and does not mutate `lease_expirations`.
    now = [0.0]
    bus3 = TeamBus(
        ["peer_0", "peer_1"], clock=lambda: now[0], resource_lease_seconds=10.0
    )
    bus3.claim_resource("peer_0", "src/a.py")
    now[0] = 20.0
    s = bus3.summary()
    assert s["active_resources"] == 0
    assert s["lease_expirations"] == 0
    assert "src/a.py" in bus3.leases


@pytest.mark.asyncio
async def test_team_workspace_edge_cases_ignored_files_paths_dot_chmod_dir_symlink_and_staging_isolation() -> (
    None
):
    """Regression tests for workspace isolation edge cases: ignored git files,
    `paths=['.']`, chmod-only changes, directory symlinks, dir<->file replacements,
    and side-effect-free `publish_check_cmd` staging."""
    from verifiers.v1.harnesses.team.workspace import TeamWorkspaceManager
    from verifiers.v1.runtimes.backends.subprocess import SubprocessBackend

    # 1) Git repo with ignored `.env` falls back to snapshot and preserves `.env`.
    backend_ign = SubprocessBackend(SubprocessConfig())
    await backend_ign.start()
    try:
        rt = backend_ign.bind()
        init_res = await rt.run(
            [
                "sh",
                "-c",
                (
                    "git init -q && git config user.email test@example.com "
                    "&& git config user.name Test && echo '.env' > .gitignore "
                    "&& echo 'SECRET=1' > .env && echo 'a=1' > app.py "
                    "&& git add .gitignore app.py && git commit -q -m init"
                ),
            ],
            {},
        )
        assert init_res.exit_code == 0
        wm = TeamWorkspaceManager(rt, "trace-git-ignored")
        await wm.setup(["peer_0"])
        assert wm.backend_kind == "snapshot"
        rt0 = wm.wrap_runtime("peer_0", rt)
        await rt0.write("app.py", b"a=2\n")
        pub = await wm.publish("peer_0", paths=["."])
        assert pub["ok"] is True
        assert pub["published"] == ["app.py"]
        assert (await rt.read(".env")) == b"SECRET=1\n"
        assert (await rt.read("app.py")) == b"a=2\n"
        await wm.cleanup()
    finally:
        await backend_ign.stop()

    # 2) chmod-only, directory symlink, dir<->file transition, and staging check isolation.
    backend_edge = SubprocessBackend(SubprocessConfig())
    await backend_edge.start()
    try:
        rt = backend_edge.bind()
        await rt.write("run.sh", b"#!/bin/sh\necho hi\n")
        await rt.run(
            ["sh", "-c", "mkdir -p target_dir replace_me && echo x > replace_me/f.txt"],
            {},
        )

        wm = TeamWorkspaceManager(
            rt,
            "trace-ws-edges",
            # Side-effecting failing check: writes marker file before failing.
            publish_check_cmd=(
                "echo dirty > .check_side_effect && test ! -f fail.flag"
            ),
        )
        await wm.setup(["peer_0"])
        rt0 = wm.wrap_runtime("peer_0", rt)

        # Failing check must leave canonical completely clean (no `.check_side_effect`!).
        await rt0.write("fail.flag", b"1\n")
        bad = await wm.publish("peer_0")
        assert bad["ok"] is False
        assert bad["error"] == "publish_check_cmd failed"
        assert (
            await rt.run(["test", "!", "-e", ".check_side_effect"], {})
        ).exit_code == 0
        assert (await rt.run(["test", "!", "-e", "fail.flag"], {})).exit_code == 0

        # Remove fail.flag, apply chmod +x, dir symlink, and dir -> file replacement.
        await rt0.run(
            [
                "sh",
                "-c",
                (
                    "rm -f fail.flag && chmod +x run.sh "
                    "&& ln -s target_dir dir_link "
                    "&& rm -rf replace_me && echo 'now a file' > replace_me"
                ),
            ],
            {},
        )
        good = await wm.publish("peer_0")
        assert good["ok"] is True
        assert "run.sh" in good["published"]
        assert "dir_link" in good["published"]
        assert "replace_me" in good["published"]
        assert (await rt.run(["test", "-x", "run.sh"], {})).exit_code == 0
        assert (await rt.run(["test", "-L", "dir_link"], {})).exit_code == 0
        assert (await rt.read("replace_me")) == b"now a file\n"
        # Side effect from check ran only inside staging, never in canonical.
        assert (
            await rt.run(["test", "!", "-e", ".check_side_effect"], {})
        ).exit_code == 0

        await wm.cleanup()
    finally:
        await backend_edge.stop()


def test_team_inner_config_forwards_disabled_tools() -> None:
    """Wrapper `disabled_tools` is merged into the inner harness config."""
    cfg = TeamHarnessConfig(
        size=2,
        disabled_tools=["web_search", "read_file"],
        harness=BashHarnessConfig(id="bash", disabled_tools=["read_file"]),
    )
    harness = TeamHarness(cfg)
    inner_cfg = harness._inner_config()
    assert inner_cfg.disabled_tools == ["read_file", "web_search"]


@pytest.mark.asyncio
async def test_team_workspace_path_overlap_sync_back_and_staging_symlink_safety() -> (
    None
):
    """Regression tests for path-prefix conflicts, sync-back preservation of dirty/replaced
    ancestors and descendants, and staging symlink remapping during `publish_check_cmd`."""
    from verifiers.v1.harnesses.team.workspace import TeamWorkspaceManager
    from verifiers.v1.runtimes.backends.subprocess import SubprocessBackend

    # 1) File `d` vs directory `d/child` conflict detection (both directions).
    backend_conflict = SubprocessBackend(SubprocessConfig())
    await backend_conflict.start()
    try:
        rt = backend_conflict.bind()
        await rt.write("base.txt", b"ok\n")
        wm = TeamWorkspaceManager(rt, "trace-path-overlap")
        await wm.setup(["peer_0", "peer_1"])
        rt0 = wm.wrap_runtime("peer_0", rt)
        rt1 = wm.wrap_runtime("peer_1", rt)

        # Direction A: peer_0 publishes `d/child`, peer_1 tries to publish file `d`.
        await rt0.run(["sh", "-c", "mkdir -p d && echo child > d/child"], {})
        pub0 = await wm.publish("peer_0")
        assert pub0["ok"] is True

        await rt1.write("d", b"file-at-d\n")
        pub1 = await wm.publish("peer_1")
        assert pub1["ok"] is False
        assert pub1["error"] == "merge conflict"
        assert "d" in pub1["conflicts"]
        assert "d/child" in pub1["conflicts"]
        assert (await rt.read("d/child")) == b"child\n"

        # Direction B: peer_0 publishes file `e`, peer_1 tries to publish `e/child`.
        await rt0.write("e", b"file-at-e\n")
        pub0_e = await wm.publish("peer_0")
        assert pub0_e["ok"] is True

        await rt1.run(["sh", "-c", "mkdir -p e && echo nested > e/child"], {})
        pub1_e = await wm.publish("peer_1", paths=["e/child"])
        assert pub1_e["ok"] is False
        assert pub1_e["error"] == "merge conflict"
        assert "e" in pub1_e["conflicts"]
        assert "e/child" in pub1_e["conflicts"]
        assert (await rt.read("e")) == b"file-at-e\n"

        await wm.cleanup()
    finally:
        await backend_conflict.stop()

    # 2) Sync-back preserves peer's unpublished `d/old` when canonical replaced `d/` with file `d`,
    # and preserves `x/child` when canonical replaced file `x` with directory `x/child`.
    backend_sync = SubprocessBackend(SubprocessConfig())
    await backend_sync.start()
    try:
        rt = backend_sync.bind()
        await rt.run(["sh", "-c", "mkdir -p d && echo v0 > d/old"], {})
        await rt.write("x", b"orig-file-x\n")
        await rt.write("other.txt", b"other-v0\n")

        wm = TeamWorkspaceManager(rt, "trace-sync-back")
        await wm.setup(["peer_0", "peer_1"])
        rt0 = wm.wrap_runtime("peer_0", rt)
        rt1 = wm.wrap_runtime("peer_1", rt)

        # peer_0 replaces dir `d/` with file `d` AND replaces file `x` with dir `x/child`.
        await rt0.run(
            [
                "sh",
                "-c",
                "rm -rf d && echo file-d > d && rm -f x && mkdir -p x && echo child-x > x/child",
            ],
            {},
        )
        pub0 = await wm.publish("peer_0")
        assert pub0["ok"] is True

        # peer_1 has unpublished edits in `d/old` and publishes only `other.txt`.
        await rt1.write("d/old", b"peer1-unpublished-edit\n")
        await rt1.write("other.txt", b"other-v1\n")
        pub1 = await wm.publish("peer_1", paths=["other.txt"])
        assert pub1["ok"] is True

        # peer_1's unpublished `d/old` must be preserved (NOT wiped by canonical file `d`).
        assert (await rt1.read("d/old")) == b"peer1-unpublished-edit\n"
        # Clean canonical replacement `x` -> `x/child` must be synced and NOT deleted by the deletion loop.
        assert (await rt1.read("x/child")) == b"child-x\n"
        assert "x" not in wm._peer_base_manifests["peer_1"]
        assert "x/child" in wm._peer_base_manifests["peer_1"]

        await wm.cleanup()
    finally:
        await backend_sync.stop()

    # 3) Staging copy remaps symlinks pointing into `canonical_dir` so `publish_check_cmd`
    # cannot mutate canonical files through absolute/escaping symlinks.
    backend_sym = SubprocessBackend(SubprocessConfig())
    await backend_sym.start()
    try:
        rt = backend_sym.bind()
        await rt.write("secret.txt", b"untouched\n")
        await rt.run(["sh", "-c", "mkdir -p sub && echo intact > sub/data.txt"], {})
        canon_pwd = (await rt.run(["pwd", "-P"], {})).stdout.strip().splitlines()[-1]
        await rt.run(
            [
                "sh",
                "-c",
                (
                    f'ln -s "{canon_pwd}/secret.txt" abs_file_link '
                    f'&& ln -s "{canon_pwd}/sub" abs_dir_link'
                ),
            ],
            {},
        )

        wm = TeamWorkspaceManager(
            rt,
            "trace-staging-symlink",
            publish_check_cmd=(
                "echo MUTATED > abs_file_link "
                "&& echo MUTATED_DIR > abs_dir_link/data.txt "
                "&& exit 1"
            ),
        )
        await wm.setup(["peer_0"])
        rt0 = wm.wrap_runtime("peer_0", rt)
        await rt0.write("change.txt", b"trigger-check\n")

        res = await wm.publish("peer_0")
        assert res["ok"] is False
        assert res["error"] == "publish_check_cmd failed"
        # Canonical targets MUST remain untouched despite failing check writing through symlinks.
        assert (await rt.read("secret.txt")) == b"untouched\n"
        assert (await rt.read("sub/data.txt")) == b"intact\n"

        await wm.cleanup()
    finally:
        await backend_sym.stop()


@pytest.mark.asyncio
async def test_team_bus_piggyback_strict_budget_and_inflight_supersedes() -> None:
    """Regression tests for strict `max_response_bytes` enforcement on tight budgets
    (both `format_messages_bounded` and `send_message` piggyback) and `supersedes`
    notifying recipients whose original push is still in-flight."""
    # 1) `send_message` piggyback strictly bounded <= `max_response_bytes` even with
    # multiple queued messages and a tight budget where `footer_reserve` leaves < 256 bytes.
    bus = TeamBus(["peer_0", "peer_1"], max_response_bytes=320)
    server = TeamMCPServer(bus)
    await server.start()
    try:
        m1, _, _ = await bus.send_message("peer_1", "peer_0", "alpha " + ("a" * 200))
        m2, _, _ = await bus.send_message("peer_1", "peer_0", "beta " + ("b" * 200))

        # Tight `format_messages_bounded` with 2 messages must not inflate `first_budget` to 256.
        rendered, included, remaining = format_messages_bounded([m1, m2], max_bytes=360)
        assert len(included) == 1
        assert remaining == 1
        assert len(rendered.encode("utf-8")) <= 360

        # When receipt + bounded piggyback cannot fit in `max_response_bytes`, `send_message`
        # returns receipt only and requeues both unread messages without losing them.
        resp = await server._dispatch(
            "peer_0",
            "send_message",
            {"to": "board", "text": "tight budget reply"},
        )
        assert len(resp.encode("utf-8")) <= bus.max_response_bytes
        parsed = json.loads(resp.split("\n\n", 1)[0])
        assert parsed["ok"] is True
        # Any undelivered piggyback messages remain queued in peer_0's inbox.
        unread_seqs = {m.seq for m in bus.peers["peer_0"].unread}
        delivered_seqs = bus.peers["peer_0"].delivered_seqs
        assert {m1.seq, m2.seq}.issubset(unread_seqs | delivered_seqs)
        if "\n\n" not in resp:
            assert m1.seq in unread_seqs and m2.seq in unread_seqs
    finally:
        await server.stop()

    # 2) `supersedes` notifies recipients in `_notified_by_seq` while original push is in-flight.
    push_started = asyncio.Event()
    push_release = asyncio.Event()

    async def slow_push(peer_id: str, msg: TeamMessage) -> bool:
        if peer_id == "peer_1" and msg.supersedes is None:
            push_started.set()
            await push_release.wait()
        return True

    bus2 = TeamBus(["peer_0", "peer_1", "peer_2"])
    bus2.set_push_hook(slow_push)
    bus2.set_status("peer_0", "running")
    bus2.set_status("peer_1", "running")
    bus2.set_status("peer_2", "running")

    orig_task = asyncio.create_task(
        bus2.send_message("peer_0", "all", "initial broadcast")
    )
    await push_started.wait()
    orig_seq = bus2.history[0].seq
    # While peer_1's push is still in-flight, peer_1 is not yet in readers_by_seq or unread.
    assert "peer_1" not in bus2.readers_by_seq.get(orig_seq, set())
    assert not any(m.seq == orig_seq for m in bus2.peers["peer_1"].unread)
    assert "peer_1" in bus2._notified_by_seq.get(orig_seq, set())

    _, sup_recipients, _ = await bus2.send_message(
        "peer_2", "board", "corrected broadcast", supersedes=orig_seq
    )
    assert "peer_1" in sup_recipients
    assert "peer_0" in sup_recipients

    push_release.set()
    await orig_task


@pytest.mark.asyncio
async def test_team_mcp_dispatch_requeues_drained_messages_on_lock_cancel() -> None:
    """Cancelling `_dispatch` while awaiting `peer_lock` requeues drained messages."""
    bus = TeamBus(["peer_0", "peer_1"])
    server = TeamMCPServer(bus)
    peer_lock = server._peer_delivery_locks["peer_0"]

    # 1) `wait_messages`: drained message must be requeued when cancelled waiting on peer_lock.
    m1, _, _ = await bus.send_message("peer_1", "peer_0", "wait payload")
    async with peer_lock:
        wait_task = asyncio.create_task(
            server._dispatch("peer_0", "wait_messages", {"timeout_s": 1.0})
        )
        await asyncio.sleep(0)
        assert bus.peers["peer_0"].unread == []
        assert not wait_task.done()
        wait_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await wait_task

    assert [m.seq for m in bus.peers["peer_0"].unread] == [m1.seq]
    assert m1.seq not in bus.peers["peer_0"].delivered_seqs
    delivered_wait = await server._dispatch(
        "peer_0", "wait_messages", {"timeout_s": 1.0}
    )
    assert "wait payload" in delivered_wait
    assert m1.seq in bus.peers["peer_0"].delivered_seqs

    # 2) `send_message` piggyback: drained piggyback batch must be requeued on cancel too.
    m2, _, _ = await bus.send_message("peer_1", "peer_0", "piggyback payload")
    async with peer_lock:
        send_task = asyncio.create_task(
            server._dispatch(
                "peer_0",
                "send_message",
                {"to": "board", "text": "note while locked"},
            )
        )
        await asyncio.sleep(0)
        assert bus.peers["peer_0"].unread == []
        assert not send_task.done()
        send_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await send_task

    assert [m.seq for m in bus.peers["peer_0"].unread] == [m2.seq]
    assert m2.seq not in bus.peers["peer_0"].delivered_seqs
    delivered_piggyback = await server._dispatch(
        "peer_0", "wait_messages", {"timeout_s": 1.0}
    )
    assert "piggyback payload" in delivered_piggyback
    assert m2.seq in bus.peers["peer_0"].delivered_seqs
