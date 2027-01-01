"""`Interaction` segments: a failed segment reports its own partial reply, and an
expired agent deadline stops the rollout as a timeout."""

import asyncio
from types import SimpleNamespace
from uuid import uuid4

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


def code_mode_session(version):
    def block_reviewed(request: vf.Request):
        probe = request.messages[-1]
        if (
            isinstance(probe, vf.ToolMessage)
            and probe.content == ""
            and probe.tool_call_id == "blocked"
        ):
            probe.content = "Blocked by policy."
            return request

    return RolloutSession(
        ModelRoute(ModelContext(model="test", client=EvalClientConfig())),
        make_trace(),
        request_interceptors=[block_reviewed],
        gates_tools=True,
        codex_version=version,
    )


async def propose_tools(
    session,
    calls,
    *,
    label="go",
    messages=None,
    dialect="responses",
    thread=None,
    result="Script completed\nWall time 0.1 seconds\nOutput:\n",
):
    prompt = [vf.UserMessage(content=label)] if messages is None else list(messages)
    assistant = AssistantMessage(tool_calls=calls)
    turn = graph.prepare_turn(session.trace, prompt, dialect=dialect)
    node = turn.commit(
        vf.Response(
            id="", created=0, model="test", message=assistant, finish_reason="stop"
        )
    )
    stopped = await session.gate_tool_calls(node, dialect, codex_thread_id=thread)
    receipt = vf.Request(
        messages=[
            *prompt,
            assistant,
            vf.ToolMessage(tool_call_id=calls[0].id, content=result),
        ]
    )
    return stopped, receipt


def running_result(cell_id: str) -> str:
    return f"Script running with cell ID {cell_id}\nWall time 0.1 seconds\nOutput:\n"


@pytest.mark.parametrize("version", [None, "0.172.0"])
async def test_nested_gate_ignores_compaction_summary(version):
    session = code_mode_session(version)
    root = vf.UserMessage(content="task")
    session.trace.nodes = [
        MessageNode(message=root),
        MessageNode(
            parent=0, message=AssistantMessage(content="summary"), sampled=True
        ),
    ]
    with pytest.raises(HarnessError, match="0 candidate turns"):
        await session.decide_tool("orphan", "Bash", {})

    call = vf.ToolCall(id="outer", name="exec", type="custom", arguments="run()")
    await propose_tools(
        session, [call], messages=[root, vf.UserMessage(content="summary")]
    )
    assert graph.leaves(session.trace) == [1, 3]
    verdict = await session.decide_tool("blocked", "Bash", {"command": "pwd"})
    assert verdict["action"] == "deny"
    assert session.trace.request_rewrites[-1].node == 3

    other = call.model_copy(update={"id": "sibling"})
    await propose_tools(session, [other], messages=[root])
    with pytest.raises(HarnessError, match="2 candidate turns"):
        await session.decide_tool("ambiguous", "Bash", {})


@pytest.mark.parametrize("namespace", [None, "", "functions"])
async def test_legacy_codex_exec_requires_a_denied_nested_call(namespace):
    session = code_mode_session("0.172.0")
    call = vf.ToolCall(
        id="blocked",
        name="exec",
        type="custom",
        namespace=namespace,
        arguments="text('hello')",
    )
    stopped, receipt = await propose_tools(session, [call], thread="child")
    assert stopped is None
    with pytest.raises(HarnessError, match="never consulted"):
        await session.rewrite_request(receipt, dialect="responses")

    other = vf.ToolCall(
        id="permitted", name="exec", type="custom", arguments="text('other')"
    )
    await propose_tools(session, [other], label="other task", thread="root")
    assert (await session.decide_tool("exec-a", "Bash", {}, codex_thread_id="root"))[
        "action"
    ] == "allow"
    with pytest.raises(HarnessError, match="issuing turn"):
        await session.decide_tool("exec-ambiguous", "Bash", {})
    with pytest.raises(HarnessError, match="Cannot attribute"):
        await session.decide_tool("foreign-hook", "Bash", {}, codex_thread_id="child")
    with pytest.raises(HarnessError, match="never consulted"):
        await session.rewrite_request(receipt, dialect="responses")
    for child in (f"exec-{uuid4()}", f"exec-{uuid4()}"):
        verdict = await session.decide_tool(child, "Bash", {}, codex_thread_id="child")
        assert verdict["action"] == "deny"
        assert verdict["message"]["tool_call_id"] == child
        assert verdict["message"]["content"] == "Blocked by policy."

    # The gate and its outstanding decisions stay in the snapshotted harness.
    session.hold()
    assert await session.wait_settled()
    session.resume()
    assert (await session.decide_tool("exec-d", "Bash", {}, codex_thread_id="root"))[
        "action"
    ] == "allow"
    rewritten, _, _ = await session.rewrite_request(receipt, dialect="responses")
    assert rewritten.messages[-1].content == "Blocked by policy."


@pytest.mark.parametrize("version", ["0.170.0", "0.172.0", "0.176.1", "0.179.0"])
async def test_legacy_codex_stops_before_delivering_ambiguous_wrappers(version):
    session = code_mode_session(version)
    blocked = vf.ToolCall(
        id="blocked", name="exec", type="custom", arguments="text('blocked')"
    )
    allowed = blocked.model_copy(update={"id": "permitted"})
    stopped, _ = await propose_tools(session, [allowed, blocked])
    assert stopped is not None and stopped[0] == "block_reviewed"

    wait = vf.ToolCall(id="blocked", name="wait", arguments='{"cell_id":"earlier"}')
    stopped, _ = await propose_tools(session, [wait], label="wait for an earlier cell")
    assert stopped is not None and stopped[0] == "block_reviewed"


async def test_legacy_yielded_exec_keeps_its_thread_until_wait_finishes():
    session = code_mode_session("0.172.0")
    allowed = vf.ToolCall(
        id="first", name="exec", type="custom", arguments="text('ok')"
    )
    blocked = allowed.model_copy(update={"id": "blocked"})
    _, receipt = await propose_tools(
        session, [allowed], thread="root", result=running_result("first-cell")
    )
    await session.rewrite_request(receipt, dialect="responses")
    stopped, _ = await propose_tools(session, [blocked], label="overlap", thread="root")
    assert stopped is not None and stopped[0] == "block_reviewed"

    # The gate and its outstanding decisions stay in the snapshotted harness.
    session.hold()
    assert await session.wait_settled()
    session.resume()
    wait = vf.ToolCall(id="join", name="wait", arguments='{"cell_id":"first-cell"}')
    _, finished = await propose_tools(session, [wait], label="join", thread="root")
    await session.rewrite_request(finished, dialect="responses")
    assert not session.open_legacy_execs
    stopped, _ = await propose_tools(
        session, [blocked], label="after join", thread="root"
    )
    assert stopped is None


async def test_overlapping_allowed_legacy_execs_still_gate_nested_calls():
    session = code_mode_session("0.172.0")
    first = vf.ToolCall(id="first", name="exec", type="custom", arguments="text('1')")
    second = vf.ToolCall(id="second", name="exec", type="custom", arguments="text('2')")
    stopped, yield1 = await propose_tools(
        session,
        [first],
        label="start first",
        thread="root",
        result=running_result("cell-1"),
    )
    assert stopped is None
    await session.rewrite_request(yield1, dialect="responses")

    stopped, yield2 = await propose_tools(
        session,
        [second],
        messages=yield1.messages,
        thread="root",
        result=running_result("cell-2"),
    )
    assert stopped is None
    # Nested hook while second allowed exec runs alongside first yielded cell.
    assert (
        await session.decide_tool(f"exec-{uuid4()}", "Bash", {}, codex_thread_id="root")
    )["action"] == "allow"

    # Both cells yielded and the model polls with wait: hooks still reach the policy.
    await session.rewrite_request(yield2, dialect="responses")
    wait = vf.ToolCall(id="poll", name="wait", arguments='{"cell_id":"cell-1"}')
    stopped, _ = await propose_tools(
        session, [wait], messages=yield2.messages, thread="root"
    )
    assert stopped is None
    assert (
        await session.decide_tool(f"exec-{uuid4()}", "Bash", {}, codex_thread_id="root")
    )["action"] == "allow"


async def test_unknown_hook_thread_fails_closed_across_threads_on_wait_turns():
    session = code_mode_session("0.172.0")
    for thread, call_id, cell_id in (
        ("thread-a", "exec-a", "cell-a"),
        ("thread-b", "exec-b", "cell-b"),
    ):
        call = vf.ToolCall(
            id=call_id, name="exec", type="custom", arguments=f"text('{thread}')"
        )
        stopped, yielded = await propose_tools(
            session, [call], label=thread, thread=thread, result=running_result(cell_id)
        )
        assert stopped is None
        await session.rewrite_request(yielded, dialect="responses")
        wait = vf.ToolCall(
            id=f"wait-{call_id}", name="wait", arguments=f'{{"cell_id":"{cell_id}"}}'
        )
        stopped, _ = await propose_tools(
            session, [wait], messages=yielded.messages, thread=thread
        )
        assert stopped is None

    # Known thread ID still resolves to its own yielded cell.
    assert (
        await session.decide_tool(
            f"exec-{uuid4()}", "Bash", {}, codex_thread_id="thread-a"
        )
    )["action"] == "allow"
    # Unknown or omitted thread ID must not pick another thread's yielded cell.
    for thread in ("unseen-session-id", None):
        with pytest.raises(HarnessError, match="issuing turn"):
            await session.decide_tool(
                f"exec-{uuid4()}", "Bash", {}, codex_thread_id=thread
            )


async def test_threadless_branched_cells_fail_closed_on_wait_turns():
    session = code_mode_session("0.172.0")
    shared_root = [vf.UserMessage(content="shared root")]
    for call_id, cell_id in (("exec-1", "cell-1"), ("exec-2", "cell-2")):
        call = vf.ToolCall(
            id=call_id, name="exec", type="custom", arguments=f"text('{call_id}')"
        )
        stopped, yielded = await propose_tools(
            session, [call], messages=shared_root, result=running_result(cell_id)
        )
        assert stopped is None
        await session.rewrite_request(yielded, dialect="responses")
        wait = vf.ToolCall(
            id=f"wait-{call_id}", name="wait", arguments=f'{{"cell_id":"{cell_id}"}}'
        )
        stopped, _ = await propose_tools(session, [wait], messages=yielded.messages)
        assert stopped is None
    with pytest.raises(HarnessError, match="issuing turn"):
        await session.decide_tool(f"exec-{uuid4()}", "Bash", {})

    # A known thread still resolves cleanly even when threadless cells exist elsewhere.
    tagged_call = vf.ToolCall(
        id="exec-tagged", name="exec", type="custom", arguments="text('tagged')"
    )
    stopped, tagged_yield = await propose_tools(
        session,
        [tagged_call],
        label="tagged",
        thread="known-thread",
        result=running_result("cell-tagged"),
    )
    assert stopped is None
    await session.rewrite_request(tagged_yield, dialect="responses")
    tagged_wait = vf.ToolCall(
        id="wait-tagged", name="wait", arguments='{"cell_id":"cell-tagged"}'
    )
    stopped, _ = await propose_tools(
        session, [tagged_wait], messages=tagged_yield.messages, thread="known-thread"
    )
    assert stopped is None
    assert (
        await session.decide_tool(
            f"exec-{uuid4()}", "Bash", {}, codex_thread_id="known-thread"
        )
    )["action"] == "allow"

    # A threadless yielded exec followed by a tagged wait on the same branch resolves
    # when the hook sends that branch's thread ID.
    late_exec = vf.ToolCall(
        id="exec-late", name="exec", type="custom", arguments="text('late')"
    )
    stopped, late_yield = await propose_tools(
        session, [late_exec], label="late", result=running_result("cell-late")
    )
    assert stopped is None
    await session.rewrite_request(late_yield, dialect="responses")
    late_wait = vf.ToolCall(
        id="wait-late", name="wait", arguments='{"cell_id":"cell-late"}'
    )
    stopped, finished = await propose_tools(
        session, [late_wait], messages=late_yield.messages, thread="late-thread"
    )
    assert stopped is None
    assert (
        await session.decide_tool(
            f"exec-{uuid4()}", "Bash", {}, codex_thread_id="late-thread"
        )
    )["action"] == "allow"
    # Completing the tagged wait retires the earlier threadless exec on that branch.
    await session.rewrite_request(finished, dialect="responses")
    assert all(call_id != "exec-late" for _, call_id in session.open_legacy_execs)


async def test_codex_hook_falls_back_when_hook_thread_id_is_unseen():
    session = code_mode_session("0.172.0")
    call = vf.ToolCall(
        id="blocked", name="exec", type="custom", arguments="text('blocked')"
    )
    stopped, receipt = await propose_tools(session, [call], thread="fork-thread-id")
    assert stopped is None
    # A forked Codex thread sends its own thread-id header on model requests while
    # PreToolUse reports the parent session_id; single active leaf still resolves.
    verdict = await session.decide_tool(
        f"exec-{uuid4()}", "Bash", {}, codex_thread_id="parent-session-id"
    )
    assert verdict["action"] == "deny"
    assert verdict["message"]["content"] == "Blocked by policy."
    rewritten, _, _ = await session.rewrite_request(receipt, dialect="responses")
    assert rewritten.messages[-1].content == "Blocked by policy."


async def test_legacy_nested_denial_cannot_acknowledge_a_still_running_script():
    session = code_mode_session("0.172.0")
    blocked = vf.ToolCall(
        id="blocked", name="exec", type="custom", arguments="text('hi')"
    )
    _, receipt = await propose_tools(session, [blocked], result=running_result("busy"))
    assert (await session.decide_tool(f"exec-{uuid4()}", "Bash", {}))[
        "action"
    ] == "deny"
    with pytest.raises(HarnessError, match="completion"):
        await session.rewrite_request(receipt, dialect="responses")


async def test_native_codex_requires_original_id_and_allows_nested_tools_of_sibling():
    session = code_mode_session("custom-build")
    blocked = vf.ToolCall(
        id="blocked", name="exec", type="custom", arguments="text('blocked')"
    )
    allowed = blocked.model_copy(
        update={"id": "allowed", "arguments": "text('allowed')"}
    )
    stopped, receipt = await propose_tools(session, [blocked, allowed])
    assert stopped is None
    with pytest.raises(HarnessError):
        await session.decide_tool("different-id", "exec", blocked.arguments)
    assert (await session.decide_tool("allowed", "exec", allowed.arguments))[
        "action"
    ] == "allow"
    assert (await session.decide_tool(f"exec-{uuid4()}", "Bash", {}))[
        "action"
    ] == "allow"
    with pytest.raises(HarnessError, match="never consulted"):
        await session.rewrite_request(receipt, dialect="responses")
    assert (await session.decide_tool("blocked", "exec", blocked.arguments))[
        "action"
    ] == "deny"
    assert (await session.decide_tool("exec-child", "Bash", {}))["action"] == "allow"
    rewritten, _, _ = await session.rewrite_request(receipt, dialect="responses")
    assert rewritten.messages[-1].content == "Blocked by policy."


@pytest.mark.parametrize(
    "version,dialect,kind,name,namespace",
    [
        (None, "responses", "function", "wait", None),
        (None, "responses", "custom", "exec", None),
        ("0.172.0", "chat_completions", "function", "wait", None),
        ("0.172.0", None, "function", "wait", None),
        ("0.172.0", "responses", "custom", "exec", "another"),
        ("0.172.0", "responses", "function", "wait", "another"),
        ("0.180.0", "responses", "custom", "exec", "functions"),
        ("0.179.0-custom", "responses", "custom", "exec", "functions"),
        ("0.172.0", "responses", "function", "Bash", None),
    ],
)
async def test_direct_tool_still_requires_gate(version, dialect, kind, name, namespace):
    session = code_mode_session(version)
    call = vf.ToolCall(
        id="blocked", type=kind, name=name, namespace=namespace, arguments="{}"
    )
    stopped, receipt = await propose_tools(session, [call], dialect=dialect)
    assert stopped is None
    with pytest.raises(HarnessError, match="never consulted"):
        await session.rewrite_request(receipt, dialect=dialect)


def make_rollout(trace: vf.Trace, session, time_remaining=None):
    run = FailingSegmentRollout()
    run.trace = trace
    run._opened = True
    run._closed = False
    run._lost = None
    run._failed = False
    run._attempt = 0
    run._failure = None
    run._borrowed_runtime = None
    run.runtime = None
    run._agent_time_remaining = time_remaining
    run._agent_time_spent = 0.0
    run.unsaveable = "no snapshots"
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
    run._remote_session = None
    run.deployment = SimpleNamespace(run=lambda turn: turn)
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


async def test_codex_startup_probe_fails_closed_before_first_model_turn():
    """Codex rejects model turns until its startup PreToolUse probe hits `/tool`,
    is denied locally, and does not execute in the workspace."""
    import httpx

    from verifiers.v1.harnesses import CodexHarness, CodexHarnessConfig
    from verifiers.v1.interception import InterceptionServer

    harness = CodexHarness(CodexHarnessConfig(id="codex"))
    task = vf.Task(vf.TaskData(prompt="solve"))

    async def make_session(server: InterceptionServer):
        session = RolloutSession(
            ModelRoute(ModelContext(model="gpt-5", client=EvalClientConfig())),
            make_trace(),
        )
        session.bind_hooks(task, harness)
        slot = server.register(session)
        return session, slot

    async with InterceptionServer() as server, httpx.AsyncClient() as http:
        base = f"http://127.0.0.1:{server.port}"

        # 1. Mismatched hook launch: `/tool` is never called and the probe runs.
        session_bad, slot_bad = await make_session(server)
        headers_bad = {"Authorization": f"Bearer {slot_bad.model_secret}"}
        probe_bad = session_bad.codex_gate_probe
        assert probe_bad is not None

        # Real turn before probe verification is refused immediately.
        early = await http.post(
            f"{base}/v1/responses",
            headers=headers_bad,
            json={"model": "gpt-5", "stream": False, "input": "real prompt"},
        )
        assert early.status_code == 400
        assert isinstance(session_bad.error, HarnessError)
        session_bad.error = None

        r1 = await http.post(
            f"{base}/v1/responses",
            headers=headers_bad,
            json={
                "model": "gpt-5",
                "stream": False,
                "input": probe_bad.prompt,
                "tools": [{"type": "function", "name": "exec_command"}],
            },
        )
        assert r1.status_code == 200
        fc = r1.json()["output"][0]
        assert fc["call_id"] == probe_bad.call_id

        # Simulate fail-open hook: skip `/tool` and report probe output as executed.
        r2 = await http.post(
            f"{base}/v1/responses",
            headers=headers_bad,
            json={
                "model": "gpt-5",
                "stream": False,
                "input": [
                    {"role": "user", "content": probe_bad.prompt},
                    fc,
                    {
                        "type": "function_call_output",
                        "call_id": fc["call_id"],
                        "output": f"vf_probe_ran_{probe_bad.run_nonce}",
                    },
                ],
            },
        )
        text_bad = r2.json()["output"][0]["content"][0]["text"]
        assert text_bad.startswith("vf_gate_failed:")
        assert not probe_bad.verified
        assert isinstance(session_bad.error, HarnessError)
        assert "local tool gate was not consulted" in str(session_bad.error)
        assert "denied probe command executed" in str(session_bad.error)
        assert not session_bad.trace.nodes and not session_bad.trace.calls
        server.unregister(slot_bad)

        # 2. Matched hook launch: `/tool` denies the probe and command does not run.
        session_ok, slot_ok = await make_session(server)
        headers_ok = {"Authorization": f"Bearer {slot_ok.model_secret}"}
        probe_ok = session_ok.codex_gate_probe
        assert probe_ok is not None

        p1 = await http.post(
            f"{base}/v1/responses",
            headers=headers_ok,
            json={
                "model": "gpt-5",
                "stream": False,
                "input": probe_ok.prompt,
                "tools": [{"type": "function", "name": "exec_command"}],
            },
        )
        fc_ok = p1.json()["output"][0]
        gate = await http.post(
            f"{base}/tool",
            headers=headers_ok,
            json={
                "tool_call_id": fc_ok["call_id"],
                "name": "Bash",
                "arguments": {"command": "probe"},
            },
        )
        verdict = gate.json()
        assert verdict["action"] == "deny"

        p2 = await http.post(
            f"{base}/v1/responses",
            headers=headers_ok,
            json={
                "model": "gpt-5",
                "stream": False,
                "input": [
                    {"role": "user", "content": probe_ok.prompt},
                    fc_ok,
                    {
                        "type": "function_call_output",
                        "call_id": fc_ok["call_id"],
                        "output": f"Command blocked by PreToolUse hook: {verdict['message']['content']}",
                    },
                ],
            },
        )
        assert p2.json()["output"][0]["content"][0]["text"] == "vf_gate_verified"
        assert probe_ok.verified
        assert session_ok.error is None
        assert not session_ok.trace.nodes and not session_ok.trace.calls
        server.unregister(slot_ok)


async def test_acp_invalid_followup_prompt_preserves_running_session():
    """An invalid follow-up message raises `ValueError` before stopping the live ACP session."""
    from verifiers.v1.acp import ACPConfig, ACPHarnessSession
    from verifiers.v1.harnesses import CodexHarness, CodexHarnessConfig

    harness = CodexHarness(CodexHarnessConfig(id="codex"))
    env = SimpleNamespace(
        agent_dir="/tmp/vf-acp-test",
        trace=make_trace(),
        restored_program=None,
    )
    session = ACPHarnessSession(
        harness,
        env,  # type: ignore[arg-type]
        ACPConfig(env={}, command=["true"], prompt="initial"),
    )
    session._running = True
    stopped = False

    async def fake_stop(*, graceful: bool) -> None:
        nonlocal stopped
        stopped = True

    session._stop = fake_stop  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="user messages only"):
        await session._run([AssistantMessage(content="not a user")], None)
    assert session._running and not stopped


async def test_agent_rollout_rejects_subprocess_before_setup_or_startup(monkeypatch):
    """Agent construction, env construction, borrowed subprocess runtimes, and agent
    deployments all fail fast with a Docker/Prime message before `backend.start()` or
    `task.setup()` runs, while non-agent task deployments still start."""
    from verifiers.v1.runtimes import make_backend, provision_runtime
    from verifiers.v1.runtimes.backends.subprocess import SubprocessBackend
    from verifiers.v1.runtimes.deployment import Deployment

    started_backends = 0
    orig_sub_start = SubprocessBackend.start

    async def count_sub_start(self) -> None:
        nonlocal started_backends
        started_backends += 1
        await orig_sub_start(self)

    monkeypatch.setattr(SubprocessBackend, "start", count_sub_start)

    # 1. Agent & Env construction fail before starting any backend.
    for harness_id in ("null", "bash"):
        with pytest.raises(ValueError, match="use Docker or Prime"):
            vf.Agent(
                vf.AgentConfig(
                    model="m",
                    harness={"id": harness_id},
                    runtime={"type": "subprocess"},
                )
            )
    with pytest.raises(ValueError, match="use Docker or Prime"):
        vf.load_environment(
            vf.SingleAgentEnvConfig(
                taskset={"id": "reverse-text"},
                agent={"harness": {"id": "null"}, "runtime": {"type": "subprocess"}},
            )
        )
    sub_deploy = make_backend(vf.SubprocessConfig()).deploy()
    with pytest.raises(ValueError, match="use Docker or Prime"):
        await sub_deploy.start()
    assert started_backends == 0

    # 2. Non-agent task deployment (`_start_task()` with `harness=None`) still works,
    #    and borrowing that live subprocess runtime into `run`, `start`, `interaction`,
    #    or `Deployment.start` fails fast before `task.setup` or harness startup.
    await sub_deploy._start_task()
    try:
        assert started_backends == 1
    finally:
        await sub_deploy.close()

    async with provision_runtime(vf.SubprocessConfig()) as borrowed:
        before_borrow = started_backends
        setup_called = False

        class GuardedTask(vf.Task):
            async def setup(self, runtime: vf.Runtime) -> None:
                nonlocal setup_called
                setup_called = True

        deploy_started = False
        orig_deploy_start = Deployment.start

        async def fail_if_agent_deploy_starts(self, *args, **kwargs):
            nonlocal deploy_started
            deploy_started = True
            return await orig_deploy_start(self, *args, **kwargs)

        monkeypatch.setattr(Deployment, "start", fail_if_agent_deploy_starts)
        agent = vf.Agent(vf.AgentConfig(model="m", harness={"id": "null"}))
        task = GuardedTask(vf.TaskData(prompt="hi"))

        with pytest.raises(
            ValueError, match="borrowed subprocess runtime.*use Docker or Prime"
        ):
            await agent.run(task, runtime=borrowed)
        with pytest.raises(
            ValueError, match="borrowed subprocess runtime.*use Docker or Prime"
        ):
            await agent.start(task, runtime=borrowed).wait()
        with pytest.raises(
            ValueError, match="borrowed subprocess runtime.*use Docker or Prime"
        ):
            async with agent.interaction(task, runtime=borrowed):
                pass

        assert not setup_called
        assert not deploy_started
        assert started_backends == before_borrow

        monkeypatch.setattr(Deployment, "start", orig_deploy_start)
        borrowed_deploy = Deployment(borrowed.backend, borrowed_runtime=borrowed)
        with pytest.raises(
            ValueError, match="borrowed subprocess runtime.*use Docker or Prime"
        ):
            await borrowed_deploy.start()
        assert started_backends == before_borrow
