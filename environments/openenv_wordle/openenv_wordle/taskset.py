"""OpenEnv's official Wordle environment."""

from typing import Any, Literal

import verifiers.v1 as vf
from verifiers.v1.tasksets import (
    OpenEnvConfig,
    OpenEnvEnv,
    OpenEnvTask,
    OpenEnvTaskset,
)

__all__ = ["OpenEnvEnv", "OpenEnvWordleConfig", "OpenEnvWordleTaskset"]


class OpenEnvWordleConfig(OpenEnvConfig):
    env: Literal["openenv/wordle"] = "openenv/wordle"

    def model_post_init(self, __context: Any, /) -> None:
        # Wordle uses a non-default ASGI app in its Space repository.
        self.provider_kwargs.setdefault("app", "textarena_env.server.app:app")
        # The HF Space's `uv.lock` is stale vs. its `pyproject.toml`, so `uv run`
        # re-resolves unpinned deps on every boot. Apply the same 7-day release
        # cooldown as the repo so day-zero breaking PyPI uploads don't break boot.
        env_vars = dict(self.provider_kwargs.get("env_vars") or {})
        env_vars.setdefault("UV_EXCLUDE_NEWER", "7 days")
        self.provider_kwargs["env_vars"] = env_vars


class OpenEnvWordleTaskset(
    OpenEnvTaskset, vf.Taskset[OpenEnvTask, OpenEnvWordleConfig]
):
    pass
