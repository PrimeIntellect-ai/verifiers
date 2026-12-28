"""`TrainClient` over a scripted renderer and engine: what it renders, and where."""

import json
import threading

import httpx
import numpy as np
import pytest
from openai import AsyncOpenAI
from renderers.base import MediaPlaceholder, ParsedResponse, RenderedTokens

import verifiers.v1 as vf
from verifiers.v1 import graph
from verifiers.v1.clients.train import (
    ElasticRendererPool,
    RendererSlot,
    TrainClient,
    response_from_generate,
)
from verifiers.v1.configs.sampling import SamplingConfig
from verifiers.v1.dialects import ChatDialect
from verifiers.v1.errors import ProviderError
from verifiers.v1.types import ImageUrlContentPart, UserMessage

MODEL = "scripted-image-model"
IMAGE, STOP = 7, 99


class ScriptedRenderer:
    """One token per message, and one per image. Encoding must hold the slot's lock."""

    is_multimodal = True

    def __init__(self) -> None:
        self.slot = RendererSlot(self)
        self.mm_token_type_id_map: dict[int, int] = {}
        self.calls: list[str] = []

    def _encode(self, name: str, messages: list[dict], start: list[int]):
        assert self.slot._thread_lock.locked(), f"{name} outside of the slot's lock"
        assert threading.current_thread() is not threading.main_thread()
        self.calls.append(name)
        ids, media, indices = list(start), [], [-1] * len(start)
        for index, message in enumerate(messages):
            ids.append(1)
            parts = message["content"] if isinstance(message["content"], list) else []
            for part in parts:
                media.append(MediaPlaceholder("image", len(ids), part))
                ids.append(IMAGE)
            indices += [index] * (len(ids) - len(indices))
        return RenderedTokens(
            token_ids=ids,
            media=media,
            message_indices=indices,
            message_roles=[message["role"] for message in messages],
        )

    def render(self, messages, *, tools=None, add_generation_prompt=False):
        return self._encode("render", messages, [])

    def bridge_to_next_turn(self, prompt_ids, completion_ids, messages, *, tools=None):
        return self._encode("bridge", messages, [*prompt_ids, *completion_ids])

    def get_stop_token_ids(self) -> list[int]:
        return [STOP]

    def parse_response(self, completion_ids, *, prompt_ids=None, tools=None):
        return ParsedResponse(content="ok")


@pytest.fixture
def renderer():
    renderer = ScriptedRenderer()
    pool = ElasticRendererPool(MODEL, None, multiplex=1)
    pool.renderers.append(renderer.slot)
    yield renderer
    del ElasticRendererPool._renderers[pool.key]


def _engine(requests: list[dict], *, truncate_logprobs: bool = False) -> AsyncOpenAI:
    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": []})
        body = json.loads(request.content)
        requests.append(body)
        ids = body["token_ids"]
        images = [i for i, token in enumerate(ids) if token == IMAGE]
        logprobs = [{"token": f"token_id:{i}", "logprob": -0.5} for i in (5, STOP)]
        if truncate_logprobs:
            logprobs.pop()
        choice = {
            "token_ids": [5, STOP],
            "finish_reason": "stop",
            "logprobs": {"content": logprobs},
        }
        return httpx.Response(
            200,
            json={
                "prompt_token_ids": ids,
                "mm_placeholders": {
                    "image": [{"offset": i, "length": 1} for i in images]
                },
                "choices": [choice],
            },
        )

    return AsyncOpenAI(
        api_key="scripted",
        base_url="http://scripted-engine/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )


def _trace() -> vf.Trace:
    return vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="Look.")),
    )


def _user(url: str) -> UserMessage:
    part = ImageUrlContentPart.model_validate({"image_url": {"url": url}})
    return UserMessage(content=[part])


async def test_every_turn_sends_all_images_and_renders_in_the_slot(
    monkeypatch, renderer
):
    monkeypatch.setenv("SCRIPTED_KEY", "scripted")
    client = TrainClient(vf.TrainClientConfig(api_key_var="SCRIPTED_KEY"))
    requests: list[dict] = []
    client.client = _engine(requests)
    trace = _trace()
    prompt, urls = [], []
    for turn in range(3):
        urls.append(f"https://a.invalid/{turn}.png")
        prompt.append(_user(urls[-1]))
        pending = graph.prepare_turn(trace, prompt)
        response = await client.get_response(
            ChatDialect(), {"model": MODEL}, SamplingConfig(), turn=pending
        )
        pending.commit(response)
        prompt.append(response.message)
        assert requests[-1]["content_parts"] == [
            {"type": "image_url", "url": url} for url in urls
        ]
        assert response.tokens.bridged is (turn > 0)
    # A bridge knows only the new images, so the whole prompt is rendered for the others.
    assert renderer.calls == ["render", *["bridge", "render"] * 2]
    await client.close()


async def test_images_for_a_text_model_are_not_sent(monkeypatch, renderer):
    monkeypatch.setenv("SCRIPTED_KEY", "scripted")
    monkeypatch.setattr(renderer, "is_multimodal", False, raising=False)
    client = TrainClient(vf.TrainClientConfig(api_key_var="SCRIPTED_KEY"))
    requests: list[dict] = []
    client.client = _engine(requests)
    turn = graph.prepare_turn(_trace(), [_user("https://a.invalid/0.png")])
    with pytest.raises(NotImplementedError, match="does not support images"):
        await client.get_response(
            ChatDialect(), {"model": MODEL}, SamplingConfig(), turn=turn
        )
    assert (requests, renderer.calls) == ([], [])
    await client.close()


@pytest.mark.parametrize(
    "values",
    [[], [0.0, 0.0], [True], ["0"], [np.nan], [np.inf], [1e100], [[0.0]], None],
)
def test_invalid_sampled_evidence_is_a_provider_error(values):
    with pytest.raises(ProviderError, match="logprobs"):
        response_from_generate(
            {"completion_ids": [42], "completion_logprobs": values},
            "test",
            RenderedTokens(token_ids=[]),
        )


async def test_truncated_engine_logprobs_are_a_provider_error(monkeypatch, renderer):
    monkeypatch.setenv("SCRIPTED_KEY", "scripted")
    client = TrainClient(vf.TrainClientConfig(api_key_var="SCRIPTED_KEY"))
    client.client = _engine([], truncate_logprobs=True)
    turn = graph.prepare_turn(_trace(), [_user("https://a.invalid/0.png")])
    try:
        with pytest.raises(ProviderError, match="does not match logprob count"):
            await client.get_response(
                ChatDialect(), {"model": MODEL}, SamplingConfig(), turn=turn
            )
    finally:
        await client.close()
