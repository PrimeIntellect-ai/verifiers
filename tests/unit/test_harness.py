"""A harness written against the pre-split API fails when its class is defined."""

import pytest

import verifiers.v1 as vf
from verifiers.v1.acp import ACPHarness


def test_current_api_defines() -> None:
    class Current(vf.Harness):
        async def launch(self, env):
            raise NotImplementedError

        async def resume(self, env, messages, *, extra=None):
            raise NotImplementedError


@pytest.mark.parametrize(
    ("hook", "match"),
    [
        ("setup", r"setup\(\) is no longer called; prepare per-rollout state"),
        ("cleanup", r"cleanup\(\) is no longer called; .*HarnessSession\.close"),
    ],
)
def test_removed_lifecycle_hook_is_rejected(hook: str, match: str) -> None:
    async def removed(self, *args):
        pass

    with pytest.raises(TypeError, match=match):
        type("Legacy", (vf.Harness,), {hook: removed})


def test_pre_split_launch_signature_is_rejected() -> None:
    with pytest.raises(TypeError, match=r"Legacy\.launch\(\) must take \(self, env\)"):

        class Legacy(vf.Harness):
            async def launch(
                self, ctx, trace, runtime, endpoint, secret, mcp_urls, data
            ):
                raise NotImplementedError


def test_pre_split_resume_signature_is_rejected() -> None:
    with pytest.raises(
        TypeError, match=r"Legacy\.resume\(\) must take \(self, env, messages\)"
    ):

        class Legacy(vf.Harness):
            async def resume(
                self, ctx, trace, runtime, endpoint, secret, mcp_urls, data, messages
            ):
                raise NotImplementedError


def test_pre_split_prepare_acp_signature_is_rejected() -> None:
    with pytest.raises(TypeError, match=r"prepare_acp\(\) must take \(self, env\)"):

        class Legacy(ACPHarness):
            async def prepare_acp(
                self, ctx, trace, runtime, endpoint, secret, mcp_urls, data
            ):
                raise NotImplementedError
