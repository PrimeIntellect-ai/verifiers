"""OpenEnv's official Wordle environment."""

import tempfile
from pathlib import Path
from typing import Any, Literal

import verifiers.v1 as vf
from verifiers.v1.tasksets import (
    OpenEnvConfig,
    OpenEnvEnv,
    OpenEnvTask,
    OpenEnvTaskset,
)

__all__ = ["OpenEnvEnv", "OpenEnvWordleConfig", "OpenEnvWordleTaskset"]

_UV_CONFIG_PATH: str | None = None


def _default_uv_config_path() -> str:
    global _UV_CONFIG_PATH
    content = '[exclude-newer-package]\nopentelemetry-api = "2026-12-05T00:00:00Z"\n'
    if (
        _UV_CONFIG_PATH is None
        or not Path(_UV_CONFIG_PATH).is_file()
        or Path(_UV_CONFIG_PATH).read_text(encoding="utf-8") != content
    ):
        path = Path(tempfile.gettempdir()) / "vf-openenv-wordle-uv.toml"
        path.write_text(content, encoding="utf-8")
        _UV_CONFIG_PATH = str(path)
    return _UV_CONFIG_PATH


class OpenEnvWordleConfig(OpenEnvConfig):
    env: Literal["openenv/wordle"] = "openenv/wordle"

    def model_post_init(self, __context: Any, /) -> None:
        # Wordle uses a non-default ASGI app in its Space repository.
        self.provider_kwargs.setdefault("app", "textarena_env.server.app:app")
        # The HF Space's `uv.lock` is stale vs. its `pyproject.toml`, so `uv run`
        # re-resolves unpinned deps on every boot. Apply the same 7-day release
        # cooldown as the repo so day-zero breaking PyPI uploads don't break boot,
        # and exclude `opentelemetry-api==1.46.0` (published hours before 1.46.1
        # with a broken `_logs.get_logger` signature that crashes FastAPI boot when
        # the 7-day cutoff lands between 1.46.0 and 1.46.1).
        env_vars = dict(self.provider_kwargs.get("env_vars") or {})
        env_vars.setdefault("UV_EXCLUDE_NEWER", "7 days")
        env_vars.setdefault("UV_CONFIG_FILE", _default_uv_config_path())
        self.provider_kwargs["env_vars"] = env_vars


class OpenEnvWordleTaskset(
    OpenEnvTaskset, vf.Taskset[OpenEnvTask, OpenEnvWordleConfig]
):
    pass
