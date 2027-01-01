"""Unit tests for the `openenv_wordle` example taskset config."""

from datetime import UTC, datetime

from openenv_wordle.taskset import (
    _UV_CONFIG_PATH,
    OpenEnvWordleConfig,
    _cutoff_hits_broken_otel,
)


def test_openenv_wordle_config_defaults_app_and_uv_cooldown() -> None:
    config = OpenEnvWordleConfig()

    assert config.provider_kwargs["app"] == "textarena_env.server.app:app"
    assert config.provider_kwargs["env_vars"] == {"UV_EXCLUDE_NEWER": "7 days"}


def test_openenv_wordle_config_preserves_caller_env_vars_and_stricter_cutoffs() -> None:
    caller_env = {"TEXTARENA_MAX_TURNS": "6"}
    config = OpenEnvWordleConfig(provider_kwargs={"env_vars": caller_env})

    assert config.provider_kwargs["env_vars"] == {
        "TEXTARENA_MAX_TURNS": "6",
        "UV_EXCLUDE_NEWER": "7 days",
    }
    assert caller_env == {"TEXTARENA_MAX_TURNS": "6"}

    # A stricter cutoff before 1.46.0 must not be widened by UV_CONFIG_FILE.
    stricter = OpenEnvWordleConfig(
        provider_kwargs={"env_vars": {"UV_EXCLUDE_NEWER": "2026-12-03T00:00:00Z"}}
    )
    assert stricter.provider_kwargs["env_vars"] == {
        "UV_EXCLUDE_NEWER": "2026-12-03T00:00:00Z",
    }

    # A cutoff inside the broken 1.46.0..1.46.1 window caps opentelemetry-api < 1.46.0.
    in_window = OpenEnvWordleConfig(
        provider_kwargs={"env_vars": {"UV_EXCLUDE_NEWER": "2026-12-04T19:00:00Z"}}
    )
    assert in_window.provider_kwargs["env_vars"] == {
        "UV_EXCLUDE_NEWER": "2026-12-04T19:00:00Z",
        "UV_CONFIG_FILE": _UV_CONFIG_PATH,
    }
    assert _cutoff_hits_broken_otel(
        "7 days", now=datetime(2026, 12, 11, 19, 0, tzinfo=UTC)
    )
    assert not _cutoff_hits_broken_otel(
        "7 days", now=datetime(2026, 12, 23, 19, 0, tzinfo=UTC)
    )
