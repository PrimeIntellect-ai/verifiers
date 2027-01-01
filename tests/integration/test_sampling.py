"""Sampling overrides reach the provider: the eval's temperature, top_p, and reasoning
effort replace whatever the harness sends, across every harness. codex speaks Responses,
claude-code Anthropic messages, and the rest chat completions."""

import httpx
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from grid import grid

import verifiers.v1 as vf
from verifiers.v1.interception import InterceptionServer
from verifiers.v1.session import RolloutSession

SAMPLING = {"temperature": 0.3, "top_p": 0.9, "reasoning_effort": "high"}


@pytest.mark.parametrize("harness,harness_runtime", grid(), indirect=True)
async def test_sampling_overrides(run, harness, harness_runtime):
    (episode,) = await run(
        "echo",
        harness=harness,
        runtime=harness_runtime,
        env={"agent": {"sampling": SAMPLING}},
    )
    (trace,) = episode.traces
    assert trace.ok, [error.message for error in trace.errors]
    assert trace.calls
    # Each call records the sampling parsed from the request that went upstream.
    for call in trace.calls:
        assert call.sampling is not None
        assert call.sampling.temperature == SAMPLING["temperature"]
        assert call.sampling.top_p == SAMPLING["top_p"]
        assert call.sampling.reasoning_effort == SAMPLING["reasoning_effort"]


@pytest.mark.parametrize("replay_timing", [False, True], ids=["codex", "full-history"])
async def test_persistent_reasoning_through_gateway(replay_timing):
    requests = []
    output = [
        {
            "type": "reasoning_deadline",
            "id": "rd_1",
            "deadline": "2027-01-02T00:00:00Z",
            "reason": "activated",
        },
        {
            "type": "current_time_reminder",
            "id": "ctr_1",
            "current_time": "2027-01-01T00:00:00Z",
        },
        {"type": "clock_call", "id": "cc_1", "call_id": "time"},
        {
            "type": "clock_call_output",
            "id": "cco_1",
            "call_id": "time",
            "output": "2027-01-01T00:01:00Z",
        },
        {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "work",
            "name": "lookup",
            "arguments": "{}",
        },
    ]

    async def respond(request):
        requests.append(await request.json())
        final = {"type": "message", "role": "assistant", "content": "done"}
        return web.json_response({"output": output if len(requests) == 1 else [final]})

    app = web.Application()
    app.router.add_post("/v1/responses", respond)
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="test")),
    )
    prompt = {"role": "user", "content": "test"}
    tool = {"type": "function", "name": "lookup"}
    clock = {"type": "clock"}
    result = {"type": "function_call_output", "call_id": "work", "output": "ok"}
    async with TestServer(app) as provider, InterceptionServer() as server:
        ctx = vf.ModelContext(
            model="gpt-6.3-astra",
            client=vf.EvalClientConfig(
                base_url=str(provider.make_url("/v1")), api_key_var="TEST_KEY"
            ),
            sampling=vf.SamplingConfig(reasoning_effort="persistent"),
        )
        session = RolloutSession(
            vf.ModelRoute(ctx), trace, network_policy=vf.NetworkPolicyConfig(allow=[])
        )
        async with (
            server.acquire(session) as (url, secret, _),
            httpx.AsyncClient(
                base_url=url,
                headers={"Authorization": f"Bearer {secret}"},
                trust_env=False,
            ) as client,
        ):
            body = {
                "input": [prompt],
                "tools": [tool],
                "reasoning": {"effort": "low", "summary": "auto"},
                "truncation": "disabled",
                "store": False,
            }
            first = await client.post("/v1/responses", json=body)
            history = first.raise_for_status().json()["output"]
            # Codex 0.179 retains the function call but drops the hosted clock items.
            body["input"] = [
                prompt,
                *(history if replay_timing else history[-1:]),
                result,
            ]
            body["tools"].append(clock)
            second = await client.post("/v1/responses", json=body)
            second.raise_for_status()

    assert requests[1]["input"] == [prompt, *output, result]
    for request in requests:
        assert request["reasoning"] == {
            "summary": "auto",
            "experimental": {"persistent": {"deadline": "24h"}},
        }
        assert request["tools"] == [tool, clock]
        assert "reasoning.encrypted_content" in request["include"]
        assert "truncation" not in request
    assert trace.num_branches == 1
    assert [call.sampling.reasoning_effort for call in trace.calls] == [
        "persistent"
    ] * 2
