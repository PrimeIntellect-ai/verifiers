"""Unit tests for the `openenv_wordle` example taskset config."""

from openenv_wordle.taskset import _UV_CONFIG_PATH, OpenEnvWordleConfig


def test_openenv_wordle_config_defaults_app_and_uv_cooldown() -> None:
    config = OpenEnvWordleConfig()

    assert config.provider_kwargs["app"] == "textarena_env.server.app:app"
    assert config.provider_kwargs["env_vars"] == {
        "UV_EXCLUDE_NEWER": "7 days",
        "UV_CONFIG_FILE": _UV_CONFIG_PATH,
    }


def test_openenv_wordle_config_preserves_caller_env_vars_and_overrides() -> None:
    caller_env = {"TEXTARENA_MAX_TURNS": "6"}
    config = OpenEnvWordleConfig(provider_kwargs={"env_vars": caller_env})

    assert config.provider_kwargs["env_vars"] == {
        "TEXTARENA_MAX_TURNS": "6",
        "UV_EXCLUDE_NEWER": "7 days",
        "UV_CONFIG_FILE": _UV_CONFIG_PATH,
    }
    assert caller_env == {"TEXTARENA_MAX_TURNS": "6"}

    overridden = OpenEnvWordleConfig(
        provider_kwargs={"env_vars": {"UV_EXCLUDE_NEWER": "2026-12-03T00:00:00Z"}}
    )
    assert overridden.provider_kwargs["env_vars"] == {
        "UV_EXCLUDE_NEWER": "2026-12-03T00:00:00Z",
        "UV_CONFIG_FILE": _UV_CONFIG_PATH,
    }
