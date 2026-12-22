"""Trace construction, serialization round trips, and the judge-facing transcript."""

import json

import numpy as np
import orjson
import pytest

import verifiers.v1 as vf
from verifiers.v1.configs.agent import resolve_agent
from verifiers.v1.dialects.chat import ChatDialect
from verifiers.v1.dialects.responses import ResponsesDialect, fold_assistant
from verifiers.v1.graph import MessageNode, prepare_turn, round_stream
from verifiers.v1.session import RolloutLimits
from verifiers.v1.trace import EXCLUDE_FIELDS
from verifiers.v1.types import AssistantMessage, UserMessage
from verifiers.v1.utils.trace_store import write_episode


class MyTask(vf.TaskData):
    answer: str = ""  # a task-specific field WireTaskData must absorb


class MyState(vf.State):
    score: int = 0


@pytest.mark.parametrize(
    "sampling",
    [
        None,
        {},
        {"reasoning_effort": "high"},
        {"temperature": 0.7, "max_tokens": 128, "reasoning_effort": "high"},
        {"temperature": None},
        {"max_completion_tokens": None},
        {"extra_body": {"top_k": None}},
        {"extra_body": None},
        {"top_k": 10, "extra_body": {"frequency_penalty": 0.5}},
        {"extra_body": {"top_k": 20, "max_completion_tokens": None}},
    ],
)
def test_bare_trace_round_trip(sampling):
    spec = vf.AgentConfig(sampling=sampling)
    defaults = vf.SamplingConfig(temperature=0.7, max_tokens=128, top_k=40)
    # Resolve the live overrides before serializing the effective config on a trace.
    resolved = resolve_agent(spec, sampling=defaults)
    assert set(vf.SamplingConfig.model_fields) <= resolved.sampling.model_fields_set
    # The minimal trace: a base task, no nodes, no extras — dump and back into a plain Trace.
    tr = vf.Trace(
        agent=vf.AgentInfo(config=resolved),
        task=vf.TraceTask(
            type="Task",
            data=vf.TaskData(idx=3, prompt="hello"),
            key="dataset/example-3",
            hash="content-digest",
        ),
    )
    episode = vf.Episode(task=tr.task, traces=[tr], ok=True)
    for rt in (
        vf.Trace.model_validate(tr.model_dump()),
        vf.Trace.model_validate_json(tr.model_dump_json(exclude_none=True)),
        vf.Trace.model_validate(tr.to_record()),
        vf.Episode.model_validate_json(
            episode.model_dump_json(exclude_none=True)
        ).traces[0],
        vf.Episode.model_validate(episode.to_record()).traces[0],
    ):
        assert rt.id == tr.id
        assert rt.task.type == "Task"
        assert rt.task.data.idx == 3 and rt.task.data.prompt == "hello"
        assert rt.task.key == "dataset/example-3" and rt.task.hash == "content-digest"
        assert rt.num_turns == 0 and rt.num_branches == 0
        assert rt.reward == 0.0 and rt.errors == []
        assert rt.agent.config == tr.agent.config
        assert rt.agent.config.sampling.model_dump() == resolved.sampling.model_dump()


def _streamed_trace() -> vf.Trace:
    return vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="q")),
        nodes=[
            MessageNode(
                message=UserMessage(content="q"),
                token_ids=[1, 2, 3],
                is_content=[False, True, True],
            ),
            MessageNode(
                parent=0,
                message=AssistantMessage(content="a"),
                sampled=True,
                token_ids=[4, 5, 6],
                mask=[False, True, True],
                logprobs=[-0.123456, -1.00005],
                advantages=[0.333333, 0.333333],
                loss_weights={"policy": [0.0, 1 / 3, 1 / 3]},
            ),
        ],
    )


@pytest.mark.parametrize("float_decimals", [4, None])
def test_record_streams_are_arrays_with_json_dump_content(float_decimals):
    tr = _streamed_trace()
    episode = vf.Episode(task=tr.task, traces=[tr], ok=True)
    context = {"float_decimals": float_decimals}
    cases = [
        (
            tr.to_record(float_decimals),
            tr.model_dump(mode="json", exclude=EXCLUDE_FIELDS, context=context),
        ),
        (
            episode.to_record(float_decimals),
            episode.model_dump(
                mode="json",
                exclude={"traces": {"__all__": EXCLUDE_FIELDS}},
                exclude_none=True,
                context=context,
            ),
        ),
    ]
    for record, json_dump in cases:
        nodes = (record["traces"][0] if "traces" in record else record)["nodes"]
        assert isinstance(nodes[1]["token_ids"], np.ndarray)
        assert isinstance(nodes[1]["loss_weights"]["policy"], np.ndarray)
        assert orjson.loads(
            orjson.dumps(record, option=orjson.OPT_SERIALIZE_NUMPY)
        ) == orjson.loads(json.dumps(json_dump))
    assert orjson.loads(tr.to_json(float_decimals)) == orjson.loads(
        json.dumps(cases[0][1])
    )
    assert orjson.loads(episode.to_json(float_decimals)) == orjson.loads(
        json.dumps(cases[1][1])
    )
    for record, encoded in (
        (tr.to_record(float_decimals), tr.to_json(float_decimals)),
        (episode.to_record(float_decimals), episode.to_json(float_decimals)),
    ):
        assert encoded == orjson.dumps(record, option=orjson.OPT_SERIALIZE_NUMPY)


def test_record_exclude_merges_with_the_record_excludes():
    tr = _streamed_trace()
    tr.nodes[1].message.reasoning_content = "hidden"
    exclude = {"ok": True, "nodes": {"__all__": {"message": {"reasoning_content"}}}}
    record = tr.to_record(exclude=exclude)
    assert "ok" not in record
    assert "reasoning_content" not in record["nodes"][1]["message"]
    assert record["nodes"][1]["message"]["content"] == "a"
    assert "sampler_support" not in record["nodes"][1]
    assert record["nodes"][1]["token_ids"].tolist() == [4, 5, 6]
    assert tr.to_json(exclude=exclude) == orjson.dumps(
        record, option=orjson.OPT_SERIALIZE_NUMPY
    )
    episode = vf.Episode(task=tr.task, traces=[tr, _streamed_trace()], ok=True)
    exclude = {"ok": True, "traces": {"__all__": exclude, 1: {"tools"}}}
    assert episode.to_json(exclude=exclude) == orjson.dumps(
        episode.to_record(exclude=exclude), option=orjson.OPT_SERIALIZE_NUMPY
    )


def test_episode_json_keeps_task_subclass_fields_like_its_record():
    tr = _streamed_trace()
    tr.task.data = MyTask(idx=0, prompt="q", answer="42")
    episode = vf.Episode(task=tr.task, traces=[tr], ok=True)
    assert episode.to_json() == orjson.dumps(
        episode.to_record(), option=orjson.OPT_SERIALIZE_NUMPY
    )


def test_record_run_stamps_the_episode_and_every_trace():
    work = vf.TrainWorkInfo(step=3, policy=vf.PolicySpan(start=0, end=1))
    episode = vf.Episode(
        task=_streamed_trace().task, traces=[_streamed_trace(), _streamed_trace()]
    )
    run = vf.TrainRunInfo(id="run-1", work=work)
    episode.record_run(run)

    record = orjson.loads(episode.to_json())
    expected = run.model_dump(mode="json", exclude_none=True)
    assert record["run"] == expected
    assert [trace["run"] for trace in record["traces"]] == [expected, expected]
    assert episode.to_json() == orjson.dumps(
        episode.to_record(), option=orjson.OPT_SERIALIZE_NUMPY
    )
    assert vf.Episode.model_validate(record).traces[1].run == run


def test_round_stream_matches_round():
    values = np.random.default_rng(0).standard_normal(100_000).astype(np.float32) * 10
    values = np.concatenate([values, np.float32([0.00005, -0.00015, 1.23445, 2.5e-5])])
    expected = [round(value, 4) for value in values.tolist()]
    assert round_stream(values, 4).tolist() == expected


def test_custom_task_state_round_trip(tmp_path):
    # Custom data and state round-trip into the same parameterization. Data fields are
    # typed (not just `model_extra`); `state` is runtime-only and never crosses the wire.
    tr = vf.Trace[MyTask, MyState](
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="MyTask", data=MyTask(idx=0, prompt="q", answer="gold")),
        state=MyState(score=7, artifacts={"/artifact.bin": b"\xff\x00\xfe"}),
        nodes=[
            MessageNode(parent=None, message=UserMessage(content="q"), sampled=False),
            MessageNode(parent=0, message=AssistantMessage(content="a"), sampled=True),
        ],
    )
    tr.record_reward("r", 0.5)
    wire = tr.model_dump()
    assert "state" not in wire  # transient state is excluded from the dump

    rt = vf.Trace[MyTask, MyState].model_validate(wire)
    assert (
        isinstance(rt.task.data, MyTask) and rt.task.data.answer == "gold"
    )  # typed custom field
    assert rt.task.type == "MyTask"  # the producing class's name survives the wire
    assert rt.num_turns == 1 and rt.num_branches == 1
    assert rt.reward == 0.5  # property recomputed from `rewards`
    write_episode(tmp_path, vf.Episode(task=tr.task, traces=[tr], ok=True))
    saved = json.loads((tmp_path / "traces.jsonl").read_bytes())
    assert "state" not in saved["traces"][0]
    assert tr.state.artifacts["/artifact.bin"] == b"\xff\x00\xfe"


@pytest.mark.parametrize("history_type", ["additional_tools", "tool_search_output"])
def test_wire_trace_round_trip(history_type):
    mcp = {
        "type": "mcp",
        "server_label": "alpha",
        "server_url": "https://example.invalid/mcp",
        "authorization": "trace-test-oauth-token",
        "headers": {"Authorization": "Bearer trace-test-header-token"},
        "Authorization": "trace-test-case-oauth-token",
        "Headers": {"X-Api-Key": "trace-test-case-header-token"},
    }
    function = {
        "type": "function",
        "name": "echo",
        "description": "Echo the supplied text.",
        "parameters": {"type": "object", "properties": {"text": {"type": "string"}}},
        "strict": False,
    }
    stale = function | {"parameters": {"type": "object"}, "strict": True}
    request = ResponsesDialect().parse_request(
        {
            "input": [
                {
                    "type": history_type,
                    "call_id": "search",
                    "tools": [
                        stale,
                        {"type": "namespace", "name": "mcp__world", "tools": [stale]},
                    ],
                }
            ],
            "tools": [
                function,
                {"type": "namespace", "name": "mcp__world", "tools": [function]},
                {"type": "namespace", "name": "mcp__other", "tools": [function]},
                {"type": "custom", "name": "patch", "format": {"type": "text"}},
                {"type": "web_search", "search_context_size": "low"},
                mcp,
                mcp | {"server_label": "beta"},
            ],
        }
    )
    assert request.tools is not None and len(request.tools) == 7
    assert all(tool.parameters == function["parameters"] for tool in request.tools[:3])
    assert all(tool.strict is False for tool in request.tools[:3])
    assistant = fold_assistant(
        [
            {
                "type": "function_call",
                "call_id": "call_0",
                "name": "echo",
                "namespace": "mcp__world",
                "arguments": '{"text":"hello"}',
            }
        ]
    )
    # Two leaves off one root → 2 branches (a compaction-shaped trace), so the round-trip has to
    # carry node `parent` links for `num_branches` to survive.
    tr = vf.Trace[MyTask, vf.State](
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="MyTask", data=MyTask(idx=0, prompt="q", answer="a")),
        tools=request.tools,
        nodes=[
            MessageNode(parent=None, message=UserMessage(content="q"), sampled=False),
            MessageNode(parent=0, message=assistant, sampled=True),
            MessageNode(parent=0, message=AssistantMessage(content="a2"), sampled=True),
        ],
    )
    tr.record_reward("r", 1.0)
    tr.rewards.setdefault("solved", None)  # seeded: expected but never scored
    tr.metrics.setdefault("acc", None)
    tr.info = {"build": "ok"}
    tr.root_reply = "root answer"
    tr.stop("done")
    prepare_turn(tr, [], request.tools).commit_prompt()

    # derived values are computed fields: serialized for readers, recomputed on load
    data = json.loads(tr.model_dump_json(exclude_none=True))
    assert "trace-test-" not in json.dumps(data)
    assert mcp["authorization"] == "trace-test-oauth-token"
    assert mcp["headers"] == {"Authorization": "Bearer trace-test-header-token"}
    assert mcp["Authorization"] == "trace-test-case-oauth-token"
    assert mcp["Headers"] == {"X-Api-Key": "trace-test-case-header-token"}
    chat_request = ChatDialect().parse_request(
        {"tools": [mcp, mcp | {"server_label": "beta"}]}
    )
    chat_trace = tr.model_copy(update={"tools": []})
    prepare_turn(chat_trace, [], chat_request.tools).commit_prompt()
    assert [tool.name for tool in chat_trace.tools] == ["alpha", "beta"]
    assert "trace-test-" not in chat_trace.model_dump_json()
    assert (
        vf.WireTrace.model_validate_json(chat_trace.model_dump_json()).tools
        == chat_request.tools
    )
    assert data["reward"] == 1.0 and data["is_truncated"] is False
    assert data["num_branches"] == 2 and data["num_turns"] == 2
    assert data["last_reply"] == "root answer" and data["has_error"] is True
    # exclude_none drops None FIELDS, not None dict values — unscored seeds survive
    assert data["rewards"]["solved"] is None and data["metrics"]["acc"] is None

    rt = vf.WireTrace.model_validate(data)
    assert rt.num_branches == tr.num_branches == 2  # branch topology survived
    assert rt.num_turns == tr.num_turns == 2
    assert rt.reward == 1.0  # recomputed from `rewards`, seeds contribute 0
    assert rt.rewards["solved"] is None
    assert rt.stop_condition == "done"
    assert rt.info == {"build": "ok"}
    assert rt.root_reply == "root answer"
    assert rt.last_reply == "root answer"
    rt.root_reply = ""
    assert rt.last_reply == ""
    assert (
        rt.tools == tr.tools
    )  # the advertised tools persist (tool-use SFT reads them)
    assert [tool.namespace for tool in rt.tools[:3]] == [
        None,
        "mcp__world",
        "mcp__other",
    ]
    assert all(tool.parameters == function["parameters"] for tool in rt.tools[:3])
    assert all(tool.strict is False for tool in rt.tools[:3])
    assert rt.tools[3].type == "custom"
    assert rt.tools[3].model_extra == {"format": {"type": "text"}}
    assert rt.tools[4].type == "web_search"
    assert rt.tools[4].model_extra == {"search_context_size": "low"}
    assert [tool.name for tool in rt.tools[5:]] == ["alpha", "beta"]
    assert rt.nodes[1].message.tool_calls[0].namespace == "mcp__world"
    assert rt.task.data.model_extra == {
        "answer": "a"
    }  # taskset extras preserved on WireTaskData

    # a plain model_dump loads too
    assert vf.WireTrace.model_validate(tr.model_dump()).num_branches == 2


def test_transcript(make_full_trace):
    transcript = make_full_trace().transcript
    assert "[user]\nCapital of France?" in transcript
    assert '[tool_call search({"q": "france"})]' in transcript
    assert "[tool search]\nTOOL RESULT: Paris is the capital." in transcript
    assert "It is Paris." in transcript
    assert "SECRET REASONING" not in transcript  # reasoning is excluded


def test_branch_sampler_support_spans_every_token():
    import numpy as np

    from verifiers.v1.graph import MessageNode
    from verifiers.v1.trace import Branch
    from verifiers.v1.types import SamplerSupport

    def node(token_ids, mask, support=None):
        return MessageNode.model_construct(
            token_ids=np.asarray(token_ids, np.int32),
            mask=np.asarray(mask, np.bool_),
            sampler_support=support,
        )

    replayed = SamplerSupport.from_response(
        {
            "ids": [4, 7, 9],
            "counts": [2, 1],
            "logprobs": np.log([0.75, 0.25, 1.0]),
            "replayed": True,
        }
    )
    head = SamplerSupport.from_response(
        {"ids": [3], "counts": [1], "logprobs": [-0.5], "replayed": False}
    )
    nodes = [node([1, 2], [False, False]), node([4, 9], [True, True], replayed)]
    support = Branch.model_construct(nodes=nodes).sampler_support
    np.testing.assert_array_equal(support.ids, [4, 7, 9])
    np.testing.assert_array_equal(support.counts, [0, 0, 2, 1])
    np.testing.assert_array_equal(support.replayed, [False, False, True, True])
    np.testing.assert_allclose(np.exp(support.logprobs), [0.75, 0.25, 1.0])

    nodes.append(node([8, 3], [False, True], head))
    support = Branch.model_construct(nodes=nodes).sampler_support
    np.testing.assert_array_equal(support.ids, [4, 7, 9, 3])
    np.testing.assert_array_equal(support.counts, [0, 0, 2, 1, 0, 1])
    np.testing.assert_array_equal(support.replayed, [0, 0, 1, 1, 0, 0])

    head.logprobs = None
    assert Branch.model_construct(nodes=nodes).sampler_support.logprobs is None
    wire = nodes[2].serialize_sampler_support(head)
    assert "logprobs" not in wire
    restored = MessageNode.deserialize_sampler_support(wire)
    np.testing.assert_array_equal(restored.ids, [3])
    np.testing.assert_array_equal(restored.replayed, [False])
    assert Branch.model_construct(nodes=nodes[:1]).sampler_support is None


def test_max_turn_tokens_limit():
    limits = RolloutLimits(max_turn_tokens=16)
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt=None)),
    )
    trace.calls.append(vf.ModelCall(finish_reason="stop"))
    assert limits.reached(trace) is None
    # A length finish below the cap ran out of context: not this limit.
    usage = vf.Usage(prompt_tokens=100, completion_tokens=8)
    trace.calls.append(vf.ModelCall(finish_reason="length", usage=usage))
    assert limits.reached(trace) is None
    usage = vf.Usage(prompt_tokens=100, completion_tokens=16)
    trace.calls.append(vf.ModelCall(finish_reason="length", usage=usage))
    assert limits.reached(trace) == "max_turn_tokens"
    assert limits.turn_capped(trace.calls[-1])
    assert not limits.turn_capped(trace.calls[-2])
    errored = vf.ModelCall(
        finish_reason="length", usage=usage, error=vf.Error(type="X", message="x")
    )
    assert not limits.turn_capped(errored)
    trace.stop("max_turn_tokens")
    assert trace.is_truncated


@pytest.mark.parametrize("max_tokens,expected", [(None, 16), (8, 8), (64, 16)])
def test_max_turn_tokens_caps_sampling(max_tokens, expected):
    spec = vf.AgentConfig(max_turn_tokens=16)
    sampling = vf.SamplingConfig(max_tokens=max_tokens)
    assert resolve_agent(spec, sampling=sampling).sampling.max_tokens == expected


@pytest.mark.parametrize("pinned", [False, True])
def test_run_sampling_stays_with_run_client(pinned):
    run_sampling = vf.SamplingConfig(temperature=0.8, top_k=20)
    client = vf.EvalClientConfig(base_url="http://judge.invalid/v1") if pinned else None
    spec = vf.AgentConfig(client=client, sampling={"reasoning_effort": "high"})
    resolved = resolve_agent(
        spec, client=vf.TrainClientConfig(), sampling=run_sampling
    ).sampling
    expected = {"reasoning_effort": "high"}
    if not pinned:
        expected |= {"temperature": 0.8, "top_k": 20}
    assert resolved.model_dump(exclude_none=True) == expected


def test_saved_episode_preserves_none_agent_settings(tmp_path):
    config = vf.AgentConfig(
        checkpoint=None,
        runtime={"type": "prime", "idle_timeout": None},
        harness={"id": "bash", "compaction": None},
        client={
            "type": "train",
            "timeout": {"connect": None},
            "renderer": {"name": "inkling-2", "tool_parser": None},
        },
    )
    rlm_config = vf.AgentConfig(
        checkpoint=None,
        harness={"id": "rlm", "max_total_tokens": None},
    )
    task = vf.TraceTask(type="Task", data=vf.TaskData(prompt="hello"))
    trace = vf.Trace(agent=vf.AgentInfo(config=config), task=task)
    rlm_trace = vf.Trace(agent=vf.AgentInfo(config=rlm_config), task=task)
    episode = vf.Episode(task=task, traces=[trace, rlm_trace], ok=True)

    assert episode.to_json() == orjson.dumps(
        episode.to_record(), option=orjson.OPT_SERIALIZE_NUMPY
    )

    write_episode(tmp_path, episode)
    saved_line = (tmp_path / "traces.jsonl").read_bytes()

    for reloaded in (
        vf.Episode.model_validate_json(episode.to_json()),
        vf.Episode.model_validate(episode.to_record()),
        vf.Episode.model_validate_json(saved_line),
        vf.Episode.model_validate_json(episode.model_dump_json(exclude_none=True)),
    ):
        cfg = reloaded.traces[0].agent.config
        assert cfg.checkpoint is None
        assert cfg.runtime.idle_timeout is None
        assert cfg.harness.compaction is None
        assert cfg.client.timeout.connect is None
        assert cfg.client.renderer.tool_parser is None
        assert reloaded.traces[1].agent.config.harness.max_total_tokens is None

    reloaded_trace = vf.Trace.model_validate_json(
        trace.model_dump_json(exclude_none=True)
    )
    assert reloaded_trace.agent.config == config

    # WireEpisode keeps harness-specific None overrides across re-serialization.
    wire = vf.WireEpisode.model_validate_json(episode.to_json())
    assert wire.traces[0].agent.config.harness.model_extra["compaction"] is None
    resaved = vf.Episode.model_validate_json(wire.to_json())
    assert resaved.traces[0].agent.config.harness.compaction is None
    assert resaved.traces[0].agent.config.checkpoint is None
    assert resaved.traces[0].agent.config.runtime.idle_timeout is None


def test_saved_episode_still_omits_default_none_and_respects_filters():
    default_task = vf.TraceTask(type="Task", data=vf.TaskData(prompt="hello"))
    default_trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()), task=default_task
    )
    default_episode = vf.Episode(task=default_task, traces=[default_trace], ok=True)
    default_cfg = default_episode.to_record()["traces"][0]["agent"]["config"]
    for key in ("harness", "model", "client", "sampling", "max_turns"):
        assert key not in default_cfg
    assert "workdir" not in default_cfg["runtime"]
    assert "region" not in default_cfg["runtime"]

    off_config = vf.AgentConfig(
        checkpoint=None, runtime={"type": "prime", "idle_timeout": None}
    )
    off_trace = vf.Trace(agent=vf.AgentInfo(config=off_config), task=default_task)
    off_episode = vf.Episode(task=default_task, traces=[off_trace], ok=True)

    exclude_spec = {
        "traces": {
            "__all__": {
                "agent": {"config": {"checkpoint": True, "runtime": {"idle_timeout"}}}
            }
        }
    }
    excluded_record = off_episode.to_record(exclude=exclude_spec)
    excluded = excluded_record["traces"][0]["agent"]["config"]
    assert "checkpoint" not in excluded
    assert "idle_timeout" not in excluded["runtime"]
    assert off_episode.to_json(exclude=exclude_spec) == orjson.dumps(
        excluded_record, option=orjson.OPT_SERIALIZE_NUMPY
    )

    included = off_trace.model_dump(
        exclude_none=True, include={"agent": {"config": {"runtime"}}}
    )["agent"]["config"]
    assert "checkpoint" not in included
    assert included["runtime"]["idle_timeout"] is None

    unset_dump = off_trace.model_dump(exclude_none=True, exclude_unset=True)["agent"][
        "config"
    ]
    assert unset_dump["checkpoint"] is None
    assert unset_dump["runtime"]["idle_timeout"] is None
    assert "network_notice" not in unset_dump

    defaults_dump = off_trace.model_dump(exclude_none=True, exclude_defaults=True)[
        "agent"
    ]["config"]
    assert defaults_dump["checkpoint"] is None
    assert defaults_dump["runtime"]["idle_timeout"] is None


def test_agent_config_serializer_handles_tuples_aliases_and_negative_indices():
    from pydantic import BaseModel, ConfigDict, Field

    class AliasedItem(BaseModel):
        model_config = ConfigDict(serialize_by_alias=True)
        opt: int | None = Field(default=5, alias="optKey")
        other: int | None = 10

    class CustomAgentConfig(vf.AgentConfig):
        items: tuple[AliasedItem, ...] = ()

    cfg = CustomAgentConfig(
        items=(AliasedItem(optKey=None, other=1), AliasedItem(optKey=2, other=None))
    )
    task = vf.TraceTask(type="Task", data=vf.TaskData(prompt="hello"))
    trace = vf.Trace[vf.TaskData, vf.State, CustomAgentConfig](
        agent=vf.AgentInfo[CustomAgentConfig](config=cfg), task=task
    )

    # Python mode keeps tuples as tuples and respects ConfigDict(serialize_by_alias=True).
    py_items = trace.model_dump(mode="python", exclude_none=True)["agent"]["config"][
        "items"
    ]
    assert isinstance(py_items, tuple)
    assert py_items == ({"optKey": None, "other": 1}, {"optKey": 2, "other": None})

    # Explicit by_alias=False overrides serialize_by_alias=True.
    no_alias = trace.model_dump(mode="json", exclude_none=True, by_alias=False)[
        "agent"
    ]["config"]["items"]
    assert no_alias == [{"opt": None, "other": 1}, {"opt": 2, "other": None}]

    # Negative sequence indices in exclude / include match Pydantic's own filtering.
    neg_excluded = trace.model_dump(
        exclude_none=True,
        exclude={"agent": {"config": {"items": {-2: True}}}},
    )["agent"]["config"]["items"]
    assert neg_excluded == ({"optKey": 2, "other": None},)

    neg_field_excluded = trace.model_dump(
        exclude_none=True,
        exclude={"agent": {"config": {"items": {-2: {"opt"}}}}},
    )["agent"]["config"]["items"]
    assert neg_field_excluded == ({"other": 1}, {"optKey": 2, "other": None})

    neg_included = trace.model_dump(
        exclude_none=True,
        include={"agent": {"config": {"items": {-1: True}}}},
    )["agent"]["config"]["items"]
    assert neg_included == ({"optKey": 2, "other": None},)


def test_agent_config_subclass_serialization_respects_serialize_as_any(tmp_path):
    class CustomAgentConfig(vf.AgentConfig):
        custom_label: str = "default"
        custom_limit: int | None = 10
        custom_optional: str | None = None

    cfg = CustomAgentConfig(
        checkpoint=None,
        custom_label="specialized",
        custom_limit=None,
    )
    task = vf.TraceTask(type="Task", data=vf.TaskData(prompt="hello"))

    # Unparameterized Trace: serialize_as_any=False stays scoped to base AgentConfig;
    # serialize_as_any=True preserves subclass fields (both non-None and non-default None).
    bare_trace = vf.Trace(agent=vf.AgentInfo(config=cfg), task=task)
    base_dumped = bare_trace.model_dump(exclude_none=True)["agent"]["config"]
    assert base_dumped["checkpoint"] is None
    assert "custom_label" not in base_dumped
    assert "custom_limit" not in base_dumped

    any_dumped = bare_trace.model_dump(exclude_none=True, serialize_as_any=True)[
        "agent"
    ]["config"]
    assert any_dumped["checkpoint"] is None
    assert any_dumped["custom_label"] == "specialized"
    assert any_dumped["custom_limit"] is None
    assert "custom_optional" not in any_dumped

    # Parameterized Trace/Episode preserves subclass fields across to_record, to_json, and traces.jsonl.
    typed_trace = vf.Trace[vf.TaskData, vf.State, CustomAgentConfig](
        agent=vf.AgentInfo[CustomAgentConfig](config=cfg), task=task
    )
    typed_episode = vf.Episode[vf.TaskData, vf.State, CustomAgentConfig](
        task=task, traces=[typed_trace], ok=True
    )
    assert typed_episode.to_json() == orjson.dumps(
        typed_episode.to_record(), option=orjson.OPT_SERIALIZE_NUMPY
    )
    write_episode(tmp_path, typed_episode)
    saved_line = (tmp_path / "traces.jsonl").read_bytes()
    for reloaded in (
        vf.Episode[vf.TaskData, vf.State, CustomAgentConfig].model_validate_json(
            typed_episode.to_json()
        ),
        vf.Episode[vf.TaskData, vf.State, CustomAgentConfig].model_validate(
            typed_episode.to_record()
        ),
        vf.Episode[vf.TaskData, vf.State, CustomAgentConfig].model_validate_json(
            saved_line
        ),
    ):
        assert reloaded.traces[0].agent.config == cfg


def test_nested_subclass_fields_follow_declared_type_under_exclude_none():
    from pydantic import BaseModel, ConfigDict, Field

    class Parent(BaseModel):
        model_config = ConfigDict(extra="forbid")
        label: str = "parent"

    class Child(Parent):
        opt: int | None = 5

    class Config(vf.AgentConfig):
        nested: Parent
        many: list[Parent] = Field(default_factory=list)

    info = vf.AgentInfo[Config](
        config=Config(nested=Child(opt=None), many=[Child(opt=None)])
    )
    dumped = info.model_dump(exclude_none=True)["config"]
    # Pydantic serializes `Child` instances by the declared `Parent` schema, so the
    # subclass-only `opt=None` must not be restored either.
    assert dumped["nested"] == {"label": "parent"}
    assert dumped["many"] == [{"label": "parent"}]
    reloaded = vf.AgentInfo[Config].model_validate_json(
        info.model_dump_json(exclude_none=True)
    )
    assert reloaded.config.nested == Parent()
