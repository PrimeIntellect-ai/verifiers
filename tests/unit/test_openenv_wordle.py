"""Unit tests for the `openenv_wordle` example taskset config."""

from pathlib import Path

from openenv_wordle.taskset import OpenEnvWordleConfig


def test_openenv_wordle_config_defaults_app_and_uv_cooldown() -> None:
    config = OpenEnvWordleConfig()

    assert config.provider_kwargs["app"] == "textarena_env.server.app:app"
    env_vars = config.provider_kwargs["env_vars"]
    assert env_vars["UV_EXCLUDE_NEWER"] == "7 days"
    uv_cfg = Path(env_vars["UV_CONFIG_FILE"])
    assert uv_cfg.name == "uv.toml"
    assert not uv_cfg.is_symlink()
    assert 'opentelemetry-api = "2026-12-05T00:00:00Z"' in uv_cfg.read_text(
        encoding="utf-8"
    )


def test_openenv_wordle_config_preserves_caller_env_vars_and_overrides() -> None:
    caller_env = {"TEXTARENA_MAX_TURNS": "6"}
    config = OpenEnvWordleConfig(provider_kwargs={"env_vars": caller_env})

    env_vars = config.provider_kwargs["env_vars"]
    assert env_vars["TEXTARENA_MAX_TURNS"] == "6"
    assert env_vars["UV_EXCLUDE_NEWER"] == "7 days"
    assert "UV_CONFIG_FILE" in env_vars
    assert caller_env == {"TEXTARENA_MAX_TURNS": "6"}

    overridden = OpenEnvWordleConfig(
        provider_kwargs={
            "env_vars": {
                "UV_EXCLUDE_NEWER": "2026-12-03T00:00:00Z",
                "UV_CONFIG_FILE": "/custom/uv.toml",
            }
        }
    )
    assert overridden.provider_kwargs["env_vars"] == {
        "UV_EXCLUDE_NEWER": "2026-12-03T00:00:00Z",
        "UV_CONFIG_FILE": "/custom/uv.toml",
    }
