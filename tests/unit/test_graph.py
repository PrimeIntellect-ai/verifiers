import base64

import numpy as np
import pytest

import verifiers.v1 as vf
from verifiers.v1 import graph
from verifiers.v1.harnesses.utils.replay import drop_blank_text, strip_text
from verifiers.v1.types import TurnTokens


def _response(message: vf.AssistantMessage) -> vf.Response:
    return vf.Response(
        id="",
        created=0,
        model="test",
        message=message,
        finish_reason="stop",
    )


def _routed_payload(
    num_tokens: int, start: int, base: int, layers: int = 2, top_k: int = 1
):
    """A fake `generate` router-replay sidecar (uint8 `[num_tokens, layers, top_k]`, base64)."""
    arr = (
        np.arange(num_tokens * layers * top_k)
        .reshape(num_tokens, layers, top_k)
        .astype(np.uint8)
        + base
    )
    return {
        "data": base64.b64encode(arr.tobytes()).decode(),
        "shape": list(arr.shape),
        "start": start,
    }


def test_routed_experts_attributed_and_aligned_across_turns():
    """Each turn's full routing (start=0) is attributed to the nodes it created; the new turn's
    nodes get this turn's slice and reused nodes keep theirs, so `Branch.routed_experts`
    concatenates back to a `[tokens, layers, top_k]` array aligned 1:1 with `branch.token_ids` —
    and survives the base64 wire round-trip."""
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="x")),
    )
    user = vf.UserMessage(content="u1")
    graph.prepare_turn(trace, [user]).commit(
        vf.Response(
            id="a",
            created=0,
            model="t",
            message=vf.AssistantMessage(content="a1"),
            finish_reason="stop",
            tokens=TurnTokens(
                prompt_ids=[10, 11, 12],
                completion_ids=[20, 21],
                message_spans=[(0, 2)],
                routed_experts=_routed_payload(5, 0, 0),
            ),
        )
    )
    graph.prepare_turn(
        trace,
        [user, vf.AssistantMessage(content="a1"), vf.UserMessage(content="u2")],
    ).commit(
        vf.Response(
            id="b",
            created=0,
            model="t",
            message=vf.AssistantMessage(content="a2"),
            finish_reason="stop",
            tokens=TurnTokens(
                prompt_ids=[10, 11, 12, 20, 21, 30, 31],
                completion_ids=[40, 41],
                message_spans=[(0, 2), None, (5, 7)],
                routed_experts=_routed_payload(9, 0, 100),
            ),
        )
    )
    branch = trace.branches[-1]
    re = branch.routed_experts
    assert re is not None
    assert re.shape[0] == len(branch.token_ids)

    restored = type(trace).model_validate(trace.model_dump())
    re2 = restored.branches[-1].routed_experts
    assert re2 is not None and re2.shape == re.shape and bool((re2 == re).all())
    assert all(
        node.routed_experts is None or node.routed_experts.flags.owndata
        for node in trace.nodes
    )


def test_out_of_order_message_spans_are_rejected():
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="x")),
    )
    # Results arrived as B, C, A. The renderer tokenized them as A, B, C.
    messages = [vf.ToolMessage(content=k, tool_call_id=k) for k in ("B", "C", "A")]
    response = _response(vf.AssistantMessage(content="0"))
    response.tokens = TurnTokens(
        prompt_ids=[10, 20, 30, 40],
        message_spans=[(1, 2), (2, 3), (0, 1)],
        completion_ids=[50],
    )

    with pytest.raises(ValueError, match="not in prompt order"):
        graph.prepare_turn(trace, messages).commit(response)
    assert trace.nodes == []


def test_bridged_turn_recovers_the_prior_turn_unforwarded_row():
    """A turn never forwards its own final sampled token, so the engine returns one routing row
    fewer than the turn has prompt plus completion positions, and that final position is filled
    with a copy of its predecessor: a placeholder, effectively. The next turn's prefill does
    forward it and reports it as row 0, so the placeholder must be replaced by that real row
    rather than discarded."""
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="x")),
    )
    user = vf.UserMessage(content="u1")

    # Start first turn
    graph.prepare_turn(trace, [user]).commit(
        vf.Response(
            id="a",
            created=0,
            model="t",
            message=vf.AssistantMessage(content="a1"),
            finish_reason="stop",
            tokens=TurnTokens(
                prompt_ids=[10, 11, 12],
                completion_ids=[20, 21],
                message_spans=[(0, 2)],
                routed_experts=_routed_payload(4, 0, 0),
            ),
        )
    )
    sampled_node = trace.nodes[-1]
    assert sampled_node.routed_experts is not None
    # First turn has the placeholder routing assignments:
    assert bool(
        (sampled_node.routed_experts[-1] == sampled_node.routed_experts[-2]).all()
    )
    forwarded_rows = sampled_node.routed_experts[:-1].copy()

    # Start second turn
    bridged = _routed_payload(4, 4, 100)
    true_row = np.frombuffer(base64.b64decode(bridged["data"]), dtype=np.uint8).reshape(
        bridged["shape"]
    )[0]
    graph.prepare_turn(
        trace,
        [user, vf.AssistantMessage(content="a1"), vf.UserMessage(content="u2")],
    ).commit(
        vf.Response(
            id="b",
            created=0,
            model="t",
            message=vf.AssistantMessage(content="a2"),
            finish_reason="stop",
            tokens=TurnTokens(
                prompt_ids=[10, 11, 12, 20, 21, 30, 31],
                completion_ids=[40, 41],
                message_spans=[(0, 2), None, (5, 7)],
                routed_experts=bridged,
            ),
        )
    )

    recovered = sampled_node.routed_experts
    assert recovered is not None
    # Did the first turn's final placeholder get corrected?
    assert bool((recovered[-1] == true_row).all()), (
        f"expected turn 1's final position to hold {true_row.tolist()}, "
        f"got {recovered[-1].tolist()}"
    )
    assert bool((recovered[:-1] == forwarded_rows).all()), (
        "only the fabricated final row may change"
    )
    assert recovered.flags.owndata
    branch = trace.branches[-1]
    assert branch.routed_experts is not None
    assert branch.routed_experts.shape[0] == len(branch.token_ids)


def test_routed_experts_none_when_absent():
    """No routing captured (engine ran without `enable_return_routed_experts`) -> the branch
    reports None and the trainer simply skips replay."""
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="x")),
    )
    graph.prepare_turn(trace, [vf.UserMessage(content="u1")]).commit(
        vf.Response(
            id="a",
            created=0,
            model="t",
            message=vf.AssistantMessage(content="a1"),
            finish_reason="stop",
            tokens=TurnTokens(
                prompt_ids=[1, 2], completion_ids=[3], message_spans=[(0, 2)]
            ),
        )
    )
    assert trace.branches[-1].routed_experts is None


def test_tool_call_hash_matches_v0_content_and_arguments_normalization():
    left = vf.AssistantMessage(
        content=None,
        tool_calls=[
            vf.ToolCall(id="call_0", name="lookup", arguments='{"b": 2, "a": 1}')
        ],
    )
    right = vf.AssistantMessage(
        content="",
        tool_calls=[vf.ToolCall(id="call_0", name="lookup", arguments='{"a":1,"b":2}')],
    )

    assert graph.message_hash(left) == graph.message_hash(right)

    # Identical call IDs and short names can occur in different agent branches.
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="lookup")),
    )
    user = vf.UserMessage(content="lookup")
    calls = [
        vf.AssistantMessage(
            tool_calls=[
                vf.ToolCall(id="call_0", name="lookup", namespace=ns, arguments="{}")
            ]
        )
        for ns in (None, "alpha", "beta")
    ]
    node_ids = [
        graph.prepare_turn(trace, [user]).commit(_response(message))
        for message in calls
    ]
    for message, node_id in zip(calls, node_ids, strict=True):
        turn = graph.prepare_turn(
            trace,
            [user, message, vf.ToolMessage(content="result", tool_call_id="call_0")],
        )
        assert turn.prefix_node_ids == [0, node_id]


def test_reasoning_content_participates_in_graph_prefix_matching():
    task = vf.TaskData(idx=0, prompt="use a tool")
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=task),
    )
    user = vf.UserMessage(content="use a tool")
    call = vf.ToolCall(id="call_0", name="lookup", arguments="{}")

    graph.prepare_turn(trace, [user]).commit(
        _response(
            vf.AssistantMessage(
                content=None,
                reasoning_content="plan A",
                tool_calls=[call],
            )
        )
    )
    graph.prepare_turn(
        trace,
        [
            user,
            vf.AssistantMessage(
                content=None,
                reasoning_content="plan B",
                tool_calls=[call],
            ),
            vf.ToolMessage(content="result", tool_call_id="call_0"),
        ],
    ).commit(_response(vf.AssistantMessage(content="done")))

    tool_call_nodes = [
        node
        for node in trace.nodes
        if isinstance(node.message, vf.AssistantMessage) and node.message.tool_calls
    ]
    assert len(tool_call_nodes) == 2


def _replayed_trace(replay_view, sampled, replayed, dialect=None):
    """One tool turn sampled as `sampled` and re-sent as `replayed` on the next turn."""
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="go")),
    )
    trace._replay_view = replay_view
    user = vf.UserMessage(content="go")
    call = vf.ToolCall(id="call_0", name="lookup", arguments="{}")
    graph.prepare_turn(trace, [user], dialect=dialect).commit(
        _response(vf.AssistantMessage(tool_calls=[call], **sampled))
    )
    graph.prepare_turn(
        trace,
        [
            user,
            vf.AssistantMessage(tool_calls=[call], **replayed),
            vf.ToolMessage(content="result", tool_call_id="call_0"),
        ],
        dialect=dialect,
    ).commit(_response(vf.AssistantMessage(content="done")))
    return trace


@pytest.mark.parametrize(
    "view,sampled,replayed",
    [
        (drop_blank_text, {"content": "\n\n"}, {"content": None}),
        (
            drop_blank_text,
            {"content": "\n\n", "reasoning_content": "plan"},
            {"reasoning_content": "plan"},
        ),
        (strip_text, {"content": "Calling it.\n\n"}, {"content": "Calling it."}),
        (strip_text, {"content": None}, {"reasoning_content": " "}),
        (
            strip_text,
            {"content": "\n\n"},
            {
                "reasoning_content": " ",
                "provider_state": [{"type": "thinking", "thinking": " "}],
            },
        ),
    ],
)
def test_replay_view_matches_cosmetically_rewritten_turns(view, sampled, replayed):
    assert _replayed_trace(None, sampled, replayed).num_branches == 2
    trace = _replayed_trace(lambda message, _: view(message), sampled, replayed)
    assert trace.num_branches == 1


@pytest.mark.parametrize(
    "dialect,branches", [("chat_completions", 1), ("responses", 2)]
)
def test_replay_view_receives_the_request_dialect(dialect, branches):
    def view(message, dialect):
        return drop_blank_text(message) if dialect == "chat_completions" else message

    trace = _replayed_trace(view, {"content": "\n\n"}, {"content": None}, dialect)
    assert trace.num_branches == branches


def test_overlapping_requests_keep_their_own_dialect():
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="go")),
    )
    trace._replay_view = lambda message, dialect: (
        drop_blank_text(message) if dialect == "chat_completions" else message
    )
    user = vf.UserMessage(content="go")
    call = vf.ToolCall(id="call_0", name="lookup", arguments="{}")
    graph.prepare_turn(trace, [user], dialect="chat_completions").commit(
        _response(vf.AssistantMessage(content="\n\n", tool_calls=[call]))
    )
    replay = [
        user,
        vf.AssistantMessage(tool_calls=[call]),
        vf.ToolMessage(content="result", tool_call_id="call_0"),
    ]
    chat = graph.prepare_turn(trace, replay, dialect="chat_completions")
    responses = graph.prepare_turn(trace, replay, dialect="responses")
    responses.commit(_response(vf.AssistantMessage(content="other")))
    done = chat.commit(_response(vf.AssistantMessage(content="done")))

    assert chat.prefix_node_ids == [0, 1]
    assert responses.prefix_node_ids == [0]
    assert graph.path(trace, done)[1] == trace.nodes[1].message


@pytest.mark.parametrize("same_tools", [False, True])
def test_parallel_commits_reconcile_shared_prompt_prefix(same_tools):
    """Two requests prepared from the same graph snapshot share any common prompt prefix that
    the first response commits while the second is in flight. A later turn must keep following
    its original child path rather than re-rooting through the sibling and stranding an orphan."""
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="root")),
    )
    system = vf.SystemMessage(content="shared")
    user_a = vf.UserMessage(content="child A")
    user_b = vf.UserMessage(content="child B")
    assistant_a = vf.AssistantMessage(content="A1")

    # Both model requests leave before either response has committed its prompt.
    tool_a = vf.Tool(name="echo", namespace="a")
    tool_b = vf.Tool(name="echo", namespace="a" if same_tools else "b")
    pending_a = graph.prepare_turn(trace, [system, user_a], [tool_a])
    pending_b = graph.prepare_turn(trace, [system, user_b], [tool_b])
    assistant_a_id = pending_a.commit(_response(assistant_a))
    pending_b.commit(_response(vf.AssistantMessage(content="B1")))
    assert trace.tools == ([tool_a] if same_tools else [tool_a, tool_b])

    graph.prepare_turn(
        trace,
        [
            system,
            user_a,
            assistant_a,
            vf.ToolMessage(content="tool A", tool_call_id="call_a"),
        ],
        [tool_a],
    ).commit(_response(vf.AssistantMessage(content="A2")))

    roots = [node for node in trace.nodes if node.parent is None]
    identities = [
        (
            node.parent,
            tuple(tool.namespace for tool in node.tools),
            graph.message_hash(node.message),
        )
        for node in trace.nodes
    ]
    assert len(roots) == (1 if same_tools else 2)
    assert len(identities) == len(set(identities))
    assert trace.num_branches == 2
    assert assistant_a_id not in graph.leaves(trace)
    assert [branch.tools for branch in trace.branches] == [[tool_b], [tool_a]]


def test_parallel_commit_reconciles_only_token_identical_prefixes():
    """Content-equivalent prompt nodes share exact physical variants and retain token forks."""
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="root")),
    )
    system = vf.SystemMessage(content="shared")

    first = graph.prepare_turn(trace, [system])
    second = graph.prepare_turn(trace, [system])
    third = graph.prepare_turn(trace, [system])
    first.commit(
        vf.Response(
            id="a",
            created=0,
            model="test",
            message=vf.AssistantMessage(content="A"),
            finish_reason="stop",
            tokens=TurnTokens(
                prompt_ids=[1, 2], completion_ids=[3], message_spans=[(0, 2)]
            ),
        )
    )
    second.commit(
        vf.Response(
            id="b",
            created=0,
            model="test",
            message=vf.AssistantMessage(content="B"),
            finish_reason="stop",
            tokens=TurnTokens(
                prompt_ids=[1, 2], completion_ids=[4], message_spans=[(0, 2)]
            ),
        )
    )
    third.commit(
        vf.Response(
            id="c",
            created=0,
            model="test",
            message=vf.AssistantMessage(content="C"),
            finish_reason="stop",
            tokens=TurnTokens(
                prompt_ids=[1, 99], completion_ids=[5], message_spans=[(0, 2)]
            ),
        )
    )

    roots = [node for node in trace.nodes if node.parent is None]
    assert [node.token_ids.tolist() for node in roots] == [[1, 2], [1, 99]]
    assert trace.num_branches == 3


def test_parallel_commit_reconciles_unspanned_assistant_tokens():
    """A concurrently committed sampled assistant can be unspanned when it reappears in a
    prompt. Its stored physical tokens still delimit that message and must not shift onto the
    following input node."""
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="root")),
    )
    user = vf.UserMessage(content="question")
    assistant = vf.AssistantMessage(content="answer")
    follow_up = vf.UserMessage(content="follow up")

    pending = graph.prepare_turn(trace, [user, assistant, follow_up])
    graph.prepare_turn(trace, [user]).commit(
        vf.Response(
            id="first",
            created=0,
            model="test",
            message=assistant,
            finish_reason="stop",
            tokens=TurnTokens(
                prompt_ids=[1], completion_ids=[2, 3], message_spans=[(0, 1)]
            ),
        )
    )
    pending.commit(
        vf.Response(
            id="second",
            created=0,
            model="test",
            message=vf.AssistantMessage(content="done"),
            finish_reason="stop",
            tokens=TurnTokens(
                prompt_ids=[1, 2, 3, 4],
                completion_ids=[5],
                message_spans=[(0, 1), None, (3, 4)],
            ),
        )
    )

    assert trace.num_branches == 1
    assert [node.token_ids.tolist() for node in trace.nodes] == [[1], [2, 3], [4], [5]]


def test_unspanned_reconciliation_stops_at_next_message_boundary():
    """A longer sampled variant may share the prompt's token prefix only by consuming the next
    message. Reconciliation must choose the variant ending before that attributed boundary."""
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="root")),
    )
    user = vf.UserMessage(content="question")
    assistant = vf.AssistantMessage(content="answer")
    follow_up = vf.UserMessage(content="follow up")

    pending = graph.prepare_turn(trace, [user, assistant, follow_up])
    first = graph.prepare_turn(trace, [user])
    second = graph.prepare_turn(trace, [user])
    first.commit(
        vf.Response(
            id="short",
            created=0,
            model="test",
            message=assistant,
            finish_reason="stop",
            tokens=TurnTokens(
                prompt_ids=[1], completion_ids=[2, 3], message_spans=[(0, 1)]
            ),
        )
    )
    second.commit(
        vf.Response(
            id="long",
            created=0,
            model="test",
            message=assistant,
            finish_reason="stop",
            tokens=TurnTokens(
                prompt_ids=[1], completion_ids=[2, 3, 4], message_spans=[(0, 1)]
            ),
        )
    )
    pending.commit(
        vf.Response(
            id="continued",
            created=0,
            model="test",
            message=vf.AssistantMessage(content="done"),
            finish_reason="stop",
            tokens=TurnTokens(
                prompt_ids=[1, 2, 3, 4],
                completion_ids=[5],
                message_spans=[(0, 1), None, (3, 4)],
            ),
        )
    )

    follow_up_node = next(node for node in trace.nodes if node.message == follow_up)
    assert list(follow_up_node.token_ids) == [4]
    assert list(trace.nodes[follow_up_node.parent].token_ids) == [2, 3]


def test_renderer_level_break_forks_by_token_id():
    """Two turns with the *same* message sequence and identical message hashes, but the prior
    assistant turn is retokenized (renderer drift — e.g. a chat template dropping a `<think>`
    block on re-render): the stored prefix tokens no longer match this turn's `prompt_ids`.
    Message-hash dedup alone would silently reuse the stale prefix; token-identity prefix reuse
    must fork at the diverging node. Each branch's leaf→root token concatenation still equals
    its own `prompt_ids + completion_ids`."""
    user = vf.UserMessage(content="u1")
    a1 = vf.AssistantMessage(content="a1")
    u2 = vf.UserMessage(content="u2")

    def first_turn(trace):
        graph.prepare_turn(trace, [user]).commit(
            vf.Response(
                id="a",
                created=0,
                model="t",
                message=a1,
                finish_reason="stop",
                tokens=TurnTokens(
                    prompt_ids=[1, 2, 3], completion_ids=[4, 5], message_spans=[(0, 2)]
                ),
            )
        )

    def second_turn(trace, prompt_ids):
        graph.prepare_turn(trace, [user, a1, u2]).commit(
            vf.Response(
                id="b",
                created=0,
                model="t",
                message=vf.AssistantMessage(content="a2"),
                finish_reason="stop",
                tokens=TurnTokens(
                    prompt_ids=prompt_ids,
                    completion_ids=[8],
                    message_spans=[(0, 2), (2, 5), (5, 7)],
                ),
            )
        )

    # Control: the prior turn re-renders to the same tokens -> stays one linear branch.
    linear = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="x")),
    )
    first_turn(linear)
    second_turn(linear, [1, 2, 3, 4, 5, 6, 7])
    assert linear.num_branches == 1
    assert list(linear.branches[0].token_ids) == [1, 2, 3, 4, 5, 6, 7, 8]

    # Break: the assistant turn retokenizes (4 -> 99), so prompt_ids diverge at that node.
    broken = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="x")),
    )
    first_turn(broken)
    second_turn(broken, [1, 2, 3, 99, 5, 6, 7])
    assert broken.num_branches == 2
    assert sorted(b.token_ids.tolist() for b in broken.branches) == [
        [1, 2, 3, 4, 5],
        [1, 2, 3, 99, 5, 6, 7, 8],
    ]


def test_expanded_prompt_is_attributed_while_bridge_uses_logical_tokens():
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="x")),
    )
    user = vf.UserMessage(content="image")
    assistant = vf.AssistantMessage(content="looked")
    assert graph.MessageNode(message=user, token_ids=[9]).logical_ids.tolist() == [9]
    assert (
        graph.MessageNode(
            message=user, token_ids=[9], renderer_token_ids=[]
        ).logical_ids.tolist()
        == []
    )
    graph.prepare_turn(trace, [user]).commit(
        vf.Response(
            id="a",
            created=0,
            model="t",
            message=assistant,
            finish_reason="stop",
            tokens=TurnTokens(
                prompt_ids=[1, 9, 9, 3],
                renderer_prompt_ids=[1, 9, 3],
                completion_ids=[4],
                message_spans=[(0, 2)],
                is_content=[False, True, False],
                mm_placeholders=[(1, 2)],
                mm_token_type_id_map={9: 1},
            ),
        )
    )

    assert list(trace.branches[0].token_ids) == [1, 9, 9, 3, 4]
    assert list(trace.branches[0].mm_token_type_ids) == [0, 1, 1, 0, 0]
    assert list(trace.nodes[0].token_ids) == [1, 9, 9]
    assert list(trace.nodes[0].is_content) == [False, True, True]
    turn = graph.prepare_turn(trace, [user, assistant, vf.UserMessage(content="next")])
    assert turn.previous_renderer_token_ids() == ([1, 9, 3], [4])

    with pytest.raises(ValueError, match="exactly extend"):
        turn.commit(
            vf.Response(
                id="b",
                created=0,
                model="t",
                message=vf.AssistantMessage(content="bad"),
                finish_reason="stop",
                tokens=TurnTokens(
                    prompt_ids=[1, 9, 8, 3, 4, 5],
                    renderer_prompt_ids=[1, 9, 3, 4, 5],
                    bridged=True,
                    completion_ids=[6],
                    message_spans=[None, None, (4, 5)],
                ),
            )
        )

    tool = vf.ToolMessage(content="result", tool_call_id="call_0")
    graph.prepare_turn(trace, [user, assistant, tool]).commit(
        vf.Response(
            id="b",
            created=0,
            model="t",
            message=vf.AssistantMessage(content="done"),
            finish_reason="stop",
            tokens=TurnTokens(
                prompt_ids=[1, 9, 9, 3, 4, 5, 6, 7],
                renderer_prompt_ids=[1, 9, 3, 4, 5, 6, 7],
                bridged=True,
                completion_ids=[8],
                message_spans=[None, None, (4, 6)],
                is_content=[False, True, False, True, False, True, False],
                mm_placeholders=[(1, 2)],
                mm_token_type_id_map={9: 1},
            ),
        )
    )

    tool_node = trace.nodes[-2]
    assert tool_node.message == tool
    assert list(tool_node.token_ids) == [5, 6]
    assert tool_node.renderer_token_ids.tolist() == [5, 6]
    assert list(tool_node.is_content) == [False, True]


def test_prompt_supplied_assistant_messages_are_not_sampled_turns():
    task = vf.TaskData(idx=0, prompt="few-shot")
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=task),
    )
    fabricated = vf.AssistantMessage(
        content=None,
        tool_calls=[vf.ToolCall(id="call_0", name="lookup", arguments="{}")],
    )
    response = vf.AssistantMessage(content="real answer")

    graph.prepare_turn(
        trace,
        [
            vf.UserMessage(content="question"),
            fabricated,
            vf.ToolMessage(content="fabricated result", tool_call_id="call_0"),
        ],
    ).commit(_response(response))

    assert [n.sampled for n in trace.nodes] == [False, False, False, True]
    assert trace.num_turns == 1
    assert trace.assistant_messages == [response]


@pytest.mark.parametrize(
    "shape", [[2, 1, 1], [1]], ids=["wrong_size", "missing_dimensions"]
)
def test_malformed_routed_experts_leaves_graph_unchanged_and_allows_clean_retry(shape):
    """A commit rejected for a malformed routed-experts payload must not leave orphan
    nodes in the trace or corrupt a subsequent retry into two trainable branches."""
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="question")),
    )
    user = vf.UserMessage(content="question")
    bad_payload = {
        "data": base64.b64encode(b"\x01").decode(),
        "shape": shape,
        "start": 0,
    }

    with pytest.raises(ValueError):
        graph.prepare_turn(trace, [user]).commit(
            vf.Response(
                id="bad",
                created=0,
                model="test",
                message=vf.AssistantMessage(content="rejected"),
                finish_reason="stop",
                tokens=TurnTokens(
                    prompt_ids=[10],
                    completion_ids=[20],
                    completion_logprobs=[-0.5],
                    routed_experts=bad_payload,
                ),
            )
        )

    assert trace.nodes == []
    assert trace.num_turns == 0

    graph.prepare_turn(trace, [user]).commit(
        vf.Response(
            id="ok",
            created=0,
            model="test",
            message=vf.AssistantMessage(content="accepted"),
            finish_reason="stop",
            tokens=TurnTokens(
                prompt_ids=[10],
                completion_ids=[20],
                completion_logprobs=[-0.5],
            ),
        )
    )

    assert trace.num_turns == 1
    assert [(b.trainable, [m.content for m in b.messages]) for b in trace.branches] == [
        (True, ["question", "accepted"])
    ]


def test_malformed_routed_experts_on_second_turn_preserves_prefix_routing():
    """A malformed routed-experts payload on turn 2 must not append nodes or alter
    turn 1's stored routing rows."""
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="x")),
    )
    user1 = vf.UserMessage(content="u1")
    graph.prepare_turn(trace, [user1]).commit(
        vf.Response(
            id="a",
            created=0,
            model="t",
            message=vf.AssistantMessage(content="a1"),
            finish_reason="stop",
            tokens=TurnTokens(
                prompt_ids=[10, 11, 12],
                completion_ids=[20, 21],
                message_spans=[(0, 2)],
                routed_experts=_routed_payload(4, 0, 0),
            ),
        )
    )
    nodes_before = len(trace.nodes)
    assert trace.nodes[-1].routed_experts is not None
    routing_before = trace.nodes[-1].routed_experts.copy()

    prompt2: list[vf.Message] = [
        user1,
        vf.AssistantMessage(content="a1"),
        vf.UserMessage(content="u2"),
    ]
    bad_payload = {
        "data": base64.b64encode(b"\x01\x02").decode(),
        "shape": [9, 2, 1],
        "start": 0,
    }
    with pytest.raises(ValueError):
        graph.prepare_turn(trace, prompt2).commit(
            vf.Response(
                id="bad2",
                created=0,
                model="t",
                message=vf.AssistantMessage(content="rejected2"),
                finish_reason="stop",
                tokens=TurnTokens(
                    prompt_ids=[10, 11, 12, 20, 21, 30, 31],
                    completion_ids=[40, 41],
                    message_spans=[(0, 2), None, (5, 7)],
                    routed_experts=bad_payload,
                ),
            )
        )

    assert len(trace.nodes) == nodes_before
    assert trace.num_turns == 1
    assert trace.nodes[-1].routed_experts is not None
    assert bool((trace.nodes[-1].routed_experts == routing_before).all())


@pytest.mark.parametrize(
    ("rejected", "match"),
    [
        ({"renderer_prompt_ids": [1, 9]}, "cannot align"),
        ({"message_spans": [(2, 3), (0, 2)]}, "not in prompt order"),
    ],
    ids=["prompt_projection", "span_order"],
)
def test_rejected_turn_does_not_replace_the_multimodal_token_map(rejected, match):
    """A turn rejected by a prompt check must not leave its renderer's token map on the trace."""
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="x")),
    )
    prompt = [vf.SystemMessage(content="s"), vf.UserMessage(content="u")]

    def response(**overrides) -> vf.Response:
        tokens = {
            "prompt_ids": [1, 9, 3],
            "completion_ids": [4],
            "message_spans": [(0, 2), (2, 3)],
            "mm_token_type_id_map": {9: 1},
            **overrides,
        }
        return vf.Response(
            id="r",
            created=0,
            model="t",
            message=vf.AssistantMessage(content="a"),
            finish_reason="stop",
            tokens=TurnTokens(**tokens),
        )

    with pytest.raises(ValueError, match=match):
        graph.prepare_turn(trace, prompt).commit(response(**rejected))
    assert trace.nodes == []
    assert trace.mm_token_type_id_map == {}

    graph.prepare_turn(trace, prompt).commit(response())
    assert trace.mm_token_type_id_map == {9: 1}
