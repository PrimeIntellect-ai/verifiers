"""`Interaction` segments: a failed segment reports its own partial reply, and an
expired agent deadline stops the rollout as a timeout."""

import asyncio
from types import SimpleNamespace

import pytest

import verifiers.v1 as vf
from verifiers.v1 import graph
from verifiers.v1.agent import Interaction
from verifiers.v1.clients import EvalClientConfig, ModelContext, ModelRoute
from verifiers.v1.configs.runtime import NetworkPolicyConfig
from verifiers.v1.dialects.anthropic import AnthropicDialect
from verifiers.v1.errors import HarnessError
from verifiers.v1.graph import MessageNode
from verifiers.v1.harnesses.utils.replay import drop_blank_text_blocks
from verifiers.v1.rollout import Rollout, RolloutTimeouts
from verifiers.v1.session import RolloutSession
from verifiers.v1.types import AssistantMessage


class FailingSegmentRollout:
    ok = Rollout.ok
    closed = Rollout.closed
    fail = Rollout.fail
    step = Rollout.step
    _turn = Rollout._turn
    _segment_agent_time = Rollout._segment_agent_time
    timeout = Rollout.timeout
    _workspace_lost = Rollout._workspace_lost


def make_trace() -> vf.Trace:
    return vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(
            type="Task",
            data=vf.TaskData(idx=0, prompt=None),
            key="dataset/example-0",
            hash="content-digest",
        ),
    )


async def test_each_sample_keeps_its_tool_result_across_assistant_replays():
    replacements = iter(
        ["First result", "Second result", "Follow-up result", "Third result"]
    )

    def replace_result(request: vf.Request) -> vf.Request | None:
        tool = request.messages[-1]
        if isinstance(tool, vf.ToolMessage) and tool.content == "":
            tool.content = next(replacements)
            return request
        return None

    trace = make_trace()
    trace._replay_view = lambda message, dialect: (
        drop_blank_text_blocks(message) if dialect == "anthropic_messages" else message
    )
    sampled = AssistantMessage(
        content="Ready\n",
        text_block_offsets=[5],
        tool_calls=[vf.ToolCall(id="call", name="lookup", arguments="{}")],
    )
    session = RolloutSession(
        ModelRoute(ModelContext(model="test", client=EvalClientConfig())),
        trace,
        request_interceptors=[replace_result],
        gates_tools=True,
    )
    replay = sampled.model_copy(update={"content": "Ready", "text_block_offsets": None})
    other = replay.model_copy(update={"content": "Another action"})
    prompt = [vf.UserMessage(content="go")]
    dialect = AnthropicDialect()

    def restrict(provider_tool: str):
        body = {
            "messages": [{"role": "user", "content": "go"}],
            "tools": [
                {"name": "lookup", "input_schema": {"type": "object"}},
                {"name": provider_tool.rsplit("_", 1)[0], "type": provider_tool},
            ],
        }
        native = dialect.parse_request(body)
        filtered, _ = dialect.mediate_external_capabilities(
            body, NetworkPolicyConfig(allow=[])
        )
        return native, dialect.parse_request(filtered)

    def commit(messages, assistant, tools=None):
        turn = graph.prepare_turn(
            trace, messages, tools=tools, dialect="anthropic_messages"
        )
        return turn.commit(
            vf.Response(
                id="", created=0, model="test", message=assistant, finish_reason="stop"
            )
        )

    # Removing a provider tool also adds a notice to the model-facing prompt.
    first_native, filtered = restrict("web_search_20250305")
    second_native, second_filtered = restrict("web_fetch_20250910")
    assert filtered == second_filtered
    assert [tool.name for tool in filtered.tools or []] == ["lookup"]
    assert filtered.messages != prompt
    for assistant, replayed, expected, native in [
        (sampled, replay, "First result", first_native),
        (other, other, "Second result", second_native),
    ]:
        node = commit(filtered.messages, assistant, filtered.tools)
        await session.gate_tool_calls(node, "anthropic_messages", native.messages)
        assert (await session.decide_tool("call"))["action"] == "deny"
        request = vf.Request(
            messages=[
                *prompt,
                replayed,
                vf.ToolMessage(tool_call_id="call", content="Tool unavailable"),
            ],
            tools=native.tools,
        )
        rewritten, _, _ = await session.rewrite_request(
            request, dialect="anthropic_messages"
        )
        assert rewritten.messages[-1].content == expected
        if assistant is sampled:
            first_request = request
            first_path = graph.path_node_ids(trace, node)
        model_history = [*filtered.messages, *rewritten.messages[len(prompt) :]]
        model_receipt = vf.Request(
            messages=[*filtered.messages, replayed, request.messages[-1]],
            tools=filtered.tools,
        )
        restored = session.pin_tool_results(model_receipt, "anthropic_messages")
        assert restored.messages[-1].content == expected
        if native is first_native:
            first_model_receipt = model_receipt
        commit(model_history, AssistantMessage(content="done"), filtered.tools)

    # The next request can change its available tools independently of its history.
    changed_catalog = first_request.model_copy(update={"tools": second_native.tools})
    earlier, _, _ = await session.rewrite_request(
        changed_catalog, dialect="anthropic_messages"
    )
    assert earlier.messages[-1].content == "First result"

    # An unrelated branch adds a tool to the trace-wide catalog. The next gate
    # still knows exactly which sampled ancestors issued its historical calls.
    commit(prompt, AssistantMessage(content="other branch"), [vf.Tool(name="other")])
    follow_up = AssistantMessage(
        tool_calls=[vf.ToolCall(id="next", name="lookup", arguments="{}")]
    )
    node = commit(model_history, follow_up, filtered.tools)
    await session.gate_tool_calls(node, "anthropic_messages", rewritten.messages)
    verdict = await session.decide_tool("next")
    assert verdict["message"]["content"] == "Follow-up result"
    continued = request.model_copy(
        update={
            "messages": [
                *request.messages,
                follow_up,
                vf.ToolMessage(tool_call_id="next", content="Tool unavailable"),
            ]
        }
    )
    final, _, _ = await session.rewrite_request(continued, dialect="anthropic_messages")
    assert [m.content for m in final.messages if isinstance(m, vf.ToolMessage)] == [
        "Second result",
        "Follow-up result",
    ]

    # The third sample reuses the first sample's replay and call ID under a new catalog.
    node = commit(filtered.messages, sampled, filtered.tools)
    await session.gate_tool_calls(node, "anthropic_messages", second_native.messages)
    assert (await session.decide_tool("call"))["message"]["content"] == "Third result"
    with pytest.raises(HarnessError, match="Ambiguous issuing turn"):
        await session.rewrite_request(changed_catalog, dialect="anthropic_messages")
    with pytest.raises(HarnessError, match="Ambiguous issuing turn"):
        await session.rewrite_request(first_request, dialect="anthropic_messages")
    with pytest.raises(HarnessError, match="Ambiguous issuing turn"):
        session.pin_tool_results(
            first_request.model_copy(update={"tools": None}), "anthropic_messages"
        )
    with pytest.raises(HarnessError, match="Ambiguous issuing turn"):
        session.pin_tool_results(first_model_receipt, "anthropic_messages")
    restored = session.pin_tool_results(
        changed_catalog, "anthropic_messages", first_path
    )
    assert restored.messages[-1].content == "First result"


async def test_retried_tool_call_shares_execution_after_the_first_request_is_cancelled():
    started, finish = asyncio.Event(), asyncio.Event()
    executed = []
    call = vf.ToolCall(id="lookup", name="read", arguments="{}")
    result = vf.ToolMessage(tool_call_id=call.id, name=call.name, content="found")

    class _FakeRemoteTools:
        native_tools: frozenset[str] | None = None
        read_only_tools: frozenset[str] = frozenset()
        defer_until_gate: bool = False

        async def __call__(self, proposed: vf.ToolCall) -> vf.ToolMessage:
            executed.append(proposed)
            started.set()
            await finish.wait()
            return result

    trace = make_trace()
    session = RolloutSession(
        ModelRoute(ModelContext(model="test", client=EvalClientConfig())),
        trace,
        remote_tool_handler=_FakeRemoteTools(),
        gates_tools=True,
    )
    node = graph.prepare_turn(trace, [vf.UserMessage(content="go")]).commit(
        vf.Response(
            id="",
            created=0,
            model="test",
            message=AssistantMessage(tool_calls=[call]),
            finish_reason="tool_calls",
        )
    )
    await session.gate_tool_calls(node)
    async with asyncio.timeout(5):
        original = asyncio.create_task(session.decide_tool(call.id, call.name, {}))
        await started.wait()
        original.cancel()
        with pytest.raises(asyncio.CancelledError):
            await original
        retry = asyncio.create_task(session.decide_tool(call.id, call.name, {}))
        finish.set()
        decision = await retry
        assert await session.decide_tool(call.id, call.name, {}) == decision
    assert executed == [call]
    assert decision == {
        "action": "result",
        "message": result.model_dump(exclude_none=True),
    }
    assert session.pinned_tool_results[node, call.id] == result


def make_rollout(trace: vf.Trace, session, time_remaining=None):
    run = FailingSegmentRollout()
    run.trace = trace
    run._opened = True
    run._closed = False
    run._failed = False
    run._attempt = 0
    run._failure = None
    run._borrowed_runtime = None
    run.runtime = None
    run._agent_time_remaining = time_remaining
    run._agent_time_spent = 0.0
    run._memory = False
    run._snapshot_timer = None
    run._segment_start = None
    run._deadline = None
    run._hold_started = None
    run._hold_deadline = None
    run._held_time = 0.0
    run._unheld = asyncio.Event()
    run._unheld.set()
    run._timeouts = RolloutTimeouts()
    run._harness_session = session
    run._relay = None
    run.deployment = SimpleNamespace(run=lambda turn: turn, execution_backend=None)
    run._session = SimpleNamespace(
        request_interceptors=[],
        error=None,
        aborted=None,
        abort_event=asyncio.Event(),
        stopped=False,
    )
    run.deadline_at = None
    return run


@pytest.mark.asyncio
async def test_failed_segment_does_not_reuse_prior_root_reply():
    trace = make_trace()
    trace.root_reply = "previous reply"

    class FailingSession:
        async def turn(self, messages):
            trace.nodes.append(
                MessageNode(
                    parent=None,
                    message=AssistantMessage(content="current partial reply"),
                    sampled=True,
                )
            )
            raise RuntimeError("segment failed after sampling")

    run = make_rollout(trace, FailingSession())

    segment = await Interaction(run).turn("next")

    assert segment.last_reply == "current partial reply"
    assert trace.root_reply is None
    assert trace.last_reply == "current partial reply"


@pytest.mark.asyncio
async def test_expired_deadline_is_a_timeout_when_the_runtime_reports_an_error():
    """A runtime can turn the deadline's cancellation into its own error, as Prime's SDK
    does for a cancelled request. The rollout still stops on its agent timeout."""
    trace = make_trace()

    class CancelReportingSession:
        async def turn(self, messages):
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                raise RuntimeError("request was cancelled") from None

    run = make_rollout(trace, CancelReportingSession(), time_remaining=0.05)

    await Interaction(run).turn("next")

    assert trace.is_timeout and not trace.errors
    assert trace.stop_condition == "agent_timeout"


@pytest.mark.parametrize("outcome", ["keeps waiting", "dies"])
async def test_request_hook_failure_fails_the_rollout(outcome):
    """A request hook's failure is the task's verdict: it ends the segment at once and
    fails the rollout, whatever the harness does meanwhile."""
    trace = make_trace()
    error = vf.ProviderError("hook refused the turn", status_code=503)
    cancelled = []

    class WaitingSession:
        async def turn(self, messages):
            run._session.aborted = error
            run._session.abort_event.set()
            try:
                if outcome == "keeps waiting":
                    await asyncio.sleep(60)
                else:
                    raise RuntimeError("harness died")
            except asyncio.CancelledError:
                cancelled.append(True)
                raise

    run = make_rollout(trace, WaitingSession(), time_remaining=5)

    await asyncio.wait_for(Interaction(run).turn("next"), timeout=1)

    assert [(e.type, e.stage) for e in trace.errors] == [("ProviderError", "agent")]
    assert not trace.is_timeout
    assert cancelled == ([True] if outcome == "keeps waiting" else [])


async def test_task_nudge_loop_errors_and_timeout(monkeypatch):
    """`Task.nudge` drives follow-up segments until None, records `TaskError`
    without aborting, and honors the remaining agent timeout budget."""
    from verifiers.v1 import agent as agent_mod

    seen_steps: list = []
    time_remaining: float | None = None

    class FakeRollout:
        ok, fail, timeout = Rollout.ok, Rollout.fail, Rollout.timeout
        runtime, deployment = object(), None
        _borrowed_runtime, _attempt, rewound_snapshots = None, 1, ()
        resumes_scoring = False

        def __init__(self, *, task, **_kwargs):
            self.task, self.trace = task, make_trace()
            self._failed, self._failure = False, None
            self._agent_time_remaining = time_remaining
            self._agent_time_spent = 0.0
            self.deleted_snapshots = set()

        async def open(self) -> bool:
            return True

        async def step(self, messages=None) -> bool:
            seen_steps.append(messages)
            return True

        async def close(self) -> vf.Trace:
            self.trace.ok = not self._failed
            return self.trace

        async def abort(self) -> None:
            raise AssertionError("nudge failure must close, not abort")

    monkeypatch.setattr(agent_mod, "Rollout", FakeRollout)
    agent = vf.Agent(vf.AgentConfig(model="m"))
    data = vf.TaskData(idx=0, prompt="go")

    class RepairTask(vf.Task):
        async def nudge(self, trace, runtime):
            trace.info["n"] = trace.info.get("n", 0) + 1
            return "fix it" if trace.info["n"] == 1 else None

    trace = await agent.run(RepairTask(data))
    assert trace.ok and trace.info["n"] == 2
    assert seen_steps == [None, [vf.UserMessage(content="fix it")]]

    class FailingTask(vf.Task):
        async def nudge(self, trace, runtime):
            raise ValueError("bad output")

    failed = await agent.run(FailingTask(data))
    assert not failed.ok and [(e.type, e.stage) for e in failed.errors] == [
        ("TaskError", "agent")
    ]

    class SlowTask(vf.Task):
        async def nudge(self, runtime):
            await asyncio.sleep(10)

    time_remaining = 0.02
    timed_out = await agent.run(SlowTask(data))
    assert timed_out.stop_condition == "agent_timeout" and not timed_out.errors


async def test_pre_execute_approved_tool_overlaps_and_respects_policy_blocks():
    executed: list[str] = []
    started = asyncio.Event()
    release = asyncio.Event()

    class _FakeRemoteTools:
        native_tools: frozenset[str] | None = frozenset({"Read", "Edit", "bash"})
        read_only_tools: frozenset[str] = frozenset({"Read"})
        defer_until_gate: bool = False

        async def __call__(self, call: vf.ToolCall) -> vf.ToolMessage:
            executed.append(call.id)
            started.set()
            await release.wait()
            return vf.ToolMessage(
                tool_call_id=call.id, name=call.name, content="ran-ok"
            )

    remote_handler = _FakeRemoteTools()

    def block_first(request: vf.Request) -> vf.Request | None:
        tool = request.messages[-1]
        if isinstance(tool, vf.ToolMessage) and tool.tool_call_id == "blocked":
            tool.content = "POLICY_BLOCKED"
            return request
        return None

    trace = make_trace()
    session = RolloutSession(
        ModelRoute(ModelContext(model="test", client=EvalClientConfig())),
        trace,
        request_interceptors=[block_first],
        gates_tools=True,
        remote_tool_handler=remote_handler,
    )
    msg = AssistantMessage(
        content="",
        tool_calls=[
            vf.ToolCall(id="blocked", name="Read", arguments='{"path": "secret"}'),
            vf.ToolCall(id="allowed", name="Read", arguments='{"path": "a.py"}'),
            vf.ToolCall(id="second", name="Read", arguments='{"path": "b.py"}'),
        ],
    )
    turn = graph.prepare_turn(
        trace, [vf.UserMessage(content="go")], dialect="chat_completions"
    )
    node = turn.commit(
        vf.Response(
            id="", created=0, model="test", message=msg, finish_reason="tool_calls"
        )
    )
    assert await session.gate_tool_calls(node, "chat_completions") is None

    # Pre-execution skips the blocked call and starts ONLY the first approved read-only call.
    session.pre_execute_approved_tool(node)
    await asyncio.wait_for(started.wait(), timeout=1.0)
    assert executed == ["allowed"]
    # Session is unsettled while pre-execution is running (blocks snapshot pause mid-exec).
    assert not session.settled.is_set()

    # Blocked call returns its policy replacement without executing.
    blocked_decision = await session.decide_tool("blocked", "Read", {"path": "secret"})
    assert blocked_decision == {
        "action": "deny",
        "message": {
            "role": "tool",
            "tool_call_id": "blocked",
            "name": "Read",
            "content": "POLICY_BLOCKED",
        },
    }
    assert executed == ["allowed"]

    # Completing pre-exec lets decide_tool join the cached receipt without re-running.
    release.set()
    allowed_decision = await session.decide_tool("allowed", "Read", {"path": "a.py"})
    assert allowed_decision["action"] == "result"
    assert allowed_decision["message"]["content"] == "ran-ok"
    # Repeat calls after pre-exec and policy blocks preserve their distinct actions.
    assert (
        await session.decide_tool("allowed", "Read", {"path": "a.py"})
        == allowed_decision
    )
    assert (
        await session.decide_tool("blocked", "Read", {"path": "secret"})
        == blocked_decision
    )
    assert executed == ["allowed"]
    assert session.settled.is_set()

    # Checkpoint / restore preserves `"result"` vs `"deny"` verdicts.
    snap = session.checkpoint()
    restored = RolloutSession(
        ModelRoute(ModelContext(model="test", client=EvalClientConfig())),
        trace,
        gates_tools=True,
        remote_tool_handler=remote_handler,
    )
    restored.restore(snap)
    assert (
        await restored.decide_tool("allowed", "Read", {"path": "a.py"})
        == allowed_decision
    )
    assert (
        await restored.decide_tool("blocked", "Read", {"path": "secret"})
        == blocked_decision
    )


async def test_pre_execute_skips_mutating_tools_and_does_not_skip_ahead():
    executed: list[str] = []

    class _FakeRemoteTools:
        native_tools: frozenset[str] | None = frozenset({"Read", "Edit", "bash"})
        read_only_tools: frozenset[str] = frozenset({"Read"})
        defer_until_gate: bool = False

        async def __call__(self, call: vf.ToolCall) -> vf.ToolMessage:
            executed.append(call.id)
            return vf.ToolMessage(
                tool_call_id=call.id, name=call.name, content=f"ran:{call.id}"
            )

    trace = make_trace()
    session = RolloutSession(
        ModelRoute(ModelContext(model="test", client=EvalClientConfig())),
        trace,
        gates_tools=True,
        remote_tool_handler=_FakeRemoteTools(),
    )
    msg = AssistantMessage(
        content="",
        tool_calls=[
            vf.ToolCall(
                id="mutating",
                name="Edit",
                arguments='{"path": "a.py", "old_string": "x", "new_string": "y"}',
            ),
            vf.ToolCall(id="later_read", name="Read", arguments='{"path": "a.py"}'),
        ],
    )
    turn = graph.prepare_turn(
        trace, [vf.UserMessage(content="go")], dialect="chat_completions"
    )
    node = turn.commit(
        vf.Response(
            id="", created=0, model="test", message=msg, finish_reason="tool_calls"
        )
    )
    assert await session.gate_tool_calls(node, "chat_completions") is None

    # Mutating call must not pre-execute, and must block pre-execution of later reads.
    session.pre_execute_approved_tool(node)
    await asyncio.sleep(0)
    assert executed == []
    assert session.settled.is_set()

    # Execution happens only once decide_tool() arrives.
    decision = await session.decide_tool(
        "mutating", "Edit", {"path": "a.py", "old_string": "x", "new_string": "y"}
    )
    assert decision["action"] == "result"
    assert decision["message"]["content"] == "ran:mutating"
    assert executed == ["mutating"]


async def test_pre_executed_read_rejected_before_gate_does_not_crash_pin():
    """If a harness rejects a pre-executed read-only call before `/tool`,
    `pin_tool_results` must keep the harness's validation error without crashing."""

    class _ReadHandler:
        native_tools: frozenset[str] | None = frozenset({"Read"})
        read_only_tools: frozenset[str] = frozenset({"Read"})
        defer_until_gate: bool = False

        async def __call__(self, call: vf.ToolCall) -> vf.ToolMessage:
            return vf.ToolMessage(
                tool_call_id=call.id, name=call.name, content="speculative-body"
            )

    trace = make_trace()
    session = RolloutSession(
        ModelRoute(ModelContext(model="test", client=EvalClientConfig())),
        trace,
        gates_tools=True,
        remote_tool_handler=_ReadHandler(),
    )
    call = vf.ToolCall(id="r1", name="Read", arguments='{"file_path": "a.txt"}')
    turn = graph.prepare_turn(
        trace, [vf.UserMessage(content="read")], dialect="chat_completions"
    )
    node = turn.commit(
        vf.Response(
            id="",
            created=0,
            model="test",
            message=AssistantMessage(content="", tool_calls=[call]),
            finish_reason="tool_calls",
        )
    )
    assert await session.gate_tool_calls(node, "chat_completions") is None
    session.pre_execute_approved_tool(node)
    await session.settled.wait()

    # Harness never calls `/tool` and sends its local validation error on the next turn.
    key = (node, "r1")
    assert key not in session.pinned_tool_results
    assert session.tool_decisions[key] is None
    next_req = vf.Request(
        messages=[
            vf.UserMessage(content="read"),
            AssistantMessage(content="", tool_calls=[call]),
            vf.ToolMessage(
                tool_call_id="r1", name="Read", content="local validation error"
            ),
        ]
    )
    pinned = session.pin_tool_results(
        next_req, "chat_completions", known_path=[0, node]
    )
    assert pinned.messages[-1].content == "local validation error"


async def test_deferred_native_tool_distinguishes_result_from_policy_deny():
    executed: list[str] = []

    class _DeferredRemoteTools:
        native_tools: frozenset[str] | None = None
        read_only_tools: frozenset[str] = frozenset()
        defer_until_gate: bool = True

        async def __call__(self, call: vf.ToolCall) -> vf.ToolMessage:
            executed.append(call.id)
            return vf.ToolMessage(tool_call_id=call.id, name=call.name, content="ran")

    remote_handler = _DeferredRemoteTools()

    def block_secret(request: vf.Request) -> vf.Request | None:
        tool = request.messages[-1]
        if isinstance(tool, vf.ToolMessage) and tool.tool_call_id == "blocked":
            tool.content = "BLOCKED"
            return request
        return None

    trace = make_trace()
    session = RolloutSession(
        ModelRoute(ModelContext(model="test", client=EvalClientConfig())),
        trace,
        request_interceptors=[block_secret],
        gates_tools=True,
        remote_tool_handler=remote_handler,
    )
    ok = await session.decide_tool("ok", "bash", {"command": "echo hi"})
    blocked = await session.decide_tool("blocked", "bash", {"command": "cat secret"})
    assert ok == {
        "action": "result",
        "message": {
            "role": "tool",
            "tool_call_id": "ok",
            "name": "bash",
            "content": "ran",
        },
    }
    assert blocked == {
        "action": "deny",
        "message": {
            "role": "tool",
            "tool_call_id": "blocked",
            "name": "bash",
            "content": "BLOCKED",
        },
    }
    assert executed == ["ok"]


async def test_multi_branch_native_tool_gate_guard_and_native_worker_resolution():
    def _make_two_assistant_branches(trace: vf.Trace) -> tuple[int, int]:
        n1 = graph.prepare_turn(
            trace, [vf.UserMessage(content="branch 1")], dialect="chat_completions"
        ).commit(
            vf.Response(
                id="",
                created=0,
                model="test",
                message=AssistantMessage(
                    content="",
                    tool_calls=[vf.ToolCall(id="call-1", name="exec", arguments="{}")],
                ),
                finish_reason="tool_calls",
            )
        )
        n2 = graph.prepare_turn(
            trace, [vf.UserMessage(content="branch 2")], dialect="chat_completions"
        ).commit(
            vf.Response(
                id="",
                created=0,
                model="test",
                message=AssistantMessage(
                    content="",
                    tool_calls=[vf.ToolCall(id="call-2", name="exec", arguments="{}")],
                ),
                finish_reason="tool_calls",
            )
        )
        return n1, n2

    # 1. Split rollout with an empty execution_bridge (no registered native worker)
    #    must NOT bypass the single-branch guard.
    trace1 = make_trace()
    _make_two_assistant_branches(trace1)
    session1 = RolloutSession(
        ModelRoute(ModelContext(model="test", client=EvalClientConfig())),
        trace1,
        gates_tools=True,
        execution_bridge=SimpleNamespace(commands={}),
    )
    with pytest.raises(
        HarnessError, match="native tool gate requires one active conversation branch"
    ):
        await session1.decide_tool("nested-1", "bash", {"command": "ls"})

    # 2. Native worker with multiple assistant branches and an active request
    #    interceptor fails closed instead of judging with empty context (leaf = -1).
    trace2 = make_trace()
    _make_two_assistant_branches(trace2)
    seen_histories: list[int] = []

    def inspect_policy(request: vf.Request) -> vf.Request | None:
        seen_histories.append(len(request.messages))
        return None

    session2 = RolloutSession(
        ModelRoute(ModelContext(model="test", client=EvalClientConfig())),
        trace2,
        request_interceptors=[inspect_policy],
        gates_tools=True,
        execution_bridge=SimpleNamespace(commands={"rlm": (["python"], {})}),
    )
    with pytest.raises(
        HarnessError,
        match="native tool gate cannot determine conversation branch across multiple active branches",
    ):
        await session2.decide_tool("rlm:1", "jobs.start", {"command": "ls"})
    assert seen_histories == []

    # 3. Native worker with multiple graph leaves where only one leaf is an
    #    AssistantMessage resolves to that assistant leaf with real history.
    trace3 = make_trace()
    assistant_leaf = graph.prepare_turn(
        trace3, [vf.UserMessage(content="main")], dialect="chat_completions"
    ).commit(
        vf.Response(
            id="",
            created=0,
            model="test",
            message=AssistantMessage(
                content="",
                tool_calls=[vf.ToolCall(id="exec-1", name="exec", arguments="{}")],
            ),
            finish_reason="tool_calls",
        )
    )
    # Add a second branch whose leaf is a UserMessage (e.g. pending turn).
    trace3.nodes.append(MessageNode(parent=None, message=vf.UserMessage(content="sub")))
    assert len(graph.leaves(trace3)) == 2
    seen_contexts: list[list[str]] = []

    def record_context(request: vf.Request) -> vf.Request | None:
        seen_contexts.append([m.role for m in request.messages])
        return None

    session3 = RolloutSession(
        ModelRoute(ModelContext(model="test", client=EvalClientConfig())),
        trace3,
        request_interceptors=[record_context],
        gates_tools=True,
        execution_bridge=SimpleNamespace(commands={"rlm": (["python"], {})}),
    )
    decision3 = await session3.decide_tool("rlm:2", "jobs.start", {"command": "pwd"})
    assert decision3 == {"action": "allow"}
    assert seen_contexts == [["user", "assistant", "tool"]]
    assert (assistant_leaf, "rlm:2") in session3._tool_receipts

    # 4. Native worker with multiple assistant branches and NO policy hooks allows
    #    without colliding on leaf=-1 receipt keys even if call_id is reused.
    trace4 = make_trace()
    _make_two_assistant_branches(trace4)
    session4 = RolloutSession(
        ModelRoute(ModelContext(model="test", client=EvalClientConfig())),
        trace4,
        gates_tools=True,
        execution_bridge=SimpleNamespace(commands={"rlm": (["python"], {})}),
    )
    assert await session4.decide_tool("rlm:1", "jobs.start", {"cmd": "a"}) == {
        "action": "allow"
    }
    assert await session4.decide_tool("rlm:1", "jobs.start", {"cmd": "b"}) == {
        "action": "allow"
    }
    assert not session4._tool_receipts
