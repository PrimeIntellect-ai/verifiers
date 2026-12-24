"""OpenEnv's official Wordle environment."""

import re
from datetime import UTC, datetime, timedelta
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

_UV_CONFIG_PATH = str(Path(__file__).resolve().with_name("uv.toml"))
# `opentelemetry-api` 1.46.0 (2026-12-04T17:20:17Z) broke `_logs.get_logger`
# until 1.46.1 (2026-12-04T21:25:41Z). Only apply the package-specific
# `2026-12-04T17:00:00Z` cap when the active `UV_EXCLUDE_NEWER` cutoff falls
# inside that broken window, so stricter or newer cutoffs are never overridden.
_OTEL_BROKEN_START = datetime(2026, 12, 4, 17, 20, 17, tzinfo=UTC)
_OTEL_FIXED_AT = datetime(2026, 12, 4, 21, 25, 42, tzinfo=UTC)


def _cutoff_hits_broken_otel(raw: str, *, now: datetime | None = None) -> bool:
    value = raw.strip()
    now = now or datetime.now(UTC)
    if m := re.fullmatch(r"(\d+)\s*(d|day|days)", value, flags=re.IGNORECASE):
        cutoff = now - timedelta(days=int(m.group(1)))
    elif m := re.fullmatch(r"(\d+)\s*(w|week|weeks)", value, flags=re.IGNORECASE):
        cutoff = now - timedelta(weeks=int(m.group(1)))
    elif m := re.fullmatch(r"(\d+)\s*(h|hour|hours)", value, flags=re.IGNORECASE):
        cutoff = now - timedelta(hours=int(m.group(1)))
    else:
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            return False
        cutoff = (
            parsed.replace(tzinfo=UTC)
            if parsed.tzinfo is None
            else parsed.astimezone(UTC)
        )
    return _OTEL_BROKEN_START <= cutoff < _OTEL_FIXED_AT


class OpenEnvWordleConfig(OpenEnvConfig):
    env: Literal["openenv/wordle"] = "openenv/wordle"

    def model_post_init(self, __context: Any, /) -> None:
        # Wordle uses a non-default ASGI app in its Space repository.
        self.provider_kwargs.setdefault("app", "textarena_env.server.app:app")
        # The HF Space's `uv.lock` is stale vs. its `pyproject.toml`, so `uv run`
        # re-resolves unpinned deps on every boot. Apply the same 7-day release
        # cooldown as the repo so day-zero breaking PyPI uploads don't break boot,
        # and cap `opentelemetry-api` before 1.46.0 only when the active cutoff
        # lands in the four-hour window between 1.46.0 and 1.46.1.
        env_vars = dict(self.provider_kwargs.get("env_vars") or {})
        cutoff = env_vars.setdefault("UV_EXCLUDE_NEWER", "7 days")
        if isinstance(cutoff, str) and _cutoff_hits_broken_otel(cutoff):
            env_vars.setdefault("UV_CONFIG_FILE", _UV_CONFIG_PATH)
        self.provider_kwargs["env_vars"] = env_vars


class OpenEnvWordleTaskset(
    OpenEnvTaskset, vf.Taskset[OpenEnvTask, OpenEnvWordleConfig]
):
    pass
