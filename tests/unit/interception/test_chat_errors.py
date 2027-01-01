"""A provider can report a failed Chat Completion in an HTTP 200 response."""

import openai
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

import verifiers.v1 as vf
from verifiers.v1.clients import EvalClientConfig, ModelContext, ModelRoute
from verifiers.v1.interception import InterceptionServer
from verifiers.v1.session import RolloutSession


@pytest.mark.parametrize(
    "error,status,nested,detail",
    [
        (
            {
                "code": 429,
                "message": "Provider returned error",
                "metadata": {
                    "provider_name": "Google",
                    "raw": '{"error":{"message":"quota exhausted","details":"internal"}}',
                },
            },
            429,
            True,
            "quota exhausted",
        ),
        (
            {"type": "invalid_request_error", "message": "bad input"},
            400,
            False,
            "bad input",
        ),
    ],
)
async def test_chat_failure_reaches_the_sdk_and_trace(error, status, nested, detail):
    async def complete(request):
        if not nested:
            return web.json_response({"error": error})
        choice = {
            "index": 0,
            "message": {"role": "assistant", "content": "partial"},
            "finish_reason": "error",
            "error": error,
        }
        return web.json_response(
            {
                "id": "c",
                "object": "chat.completion",
                "created": 0,
                "model": "scripted",
                "choices": [choice],
            }
        )

    app = web.Application()
    app.router.add_post("/v1/chat/completions", complete)
    async with TestServer(app) as provider, InterceptionServer() as server:
        ctx = ModelContext(
            model="scripted",
            client=EvalClientConfig(
                base_url=str(provider.make_url("/v1")), api_key_var="TEST_CHAT_KEY"
            ),
        )
        trace = vf.Trace(
            agent=vf.AgentInfo(config=vf.AgentConfig()),
            task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="q")),
        )
        async with (
            server.acquire(RolloutSession(ModelRoute(ctx), trace)) as slot,
            openai.AsyncOpenAI(
                api_key=slot.model_secret,
                base_url=f"{slot.server.base_url}/v1",
                max_retries=0,
            ) as client,
        ):
            with pytest.raises(openai.APIStatusError, match=error["message"]) as raised:
                await client.chat.completions.create(
                    model=ctx.model, messages=[{"role": "user", "content": "q"}]
                )
            assert raised.value.status_code == status
            assert detail in str(raised.value)
            assert "internal" not in str(raised.value)
        assert trace.num_turns == 0
        [call] = trace.calls
        assert call.error.type == "ProviderError"
        assert detail in call.error.message
