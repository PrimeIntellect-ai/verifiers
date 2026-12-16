"""Plugin resolution by id: every bundled harness, env, and judge loads, each with its
own config type, and an unknown id fails with the bundled ids in the message."""

import re
from pathlib import Path

import pytest

import verifiers.v1 as vf
from verifiers.v1.harness import Harness
from verifiers.v1.utils.loaders import (
    builtin_harness_ids,
    env_config_type,
    environment_class,
    harness_class,
    harness_config_type,
    judge_class,
    judge_config_type,
    load_harness,
)


def test_every_builtin_harness_loads() -> None:
    ids = builtin_harness_ids()
    assert {"bash", "null", "codex", "claude-code", "rlm"} <= set(ids)
    for harness_id in ids:
        cls = harness_class(harness_id)
        assert issubclass(cls, Harness)
        config_type = harness_config_type(harness_id)
        assert isinstance(load_harness(config_type(id=harness_id)), cls)


def test_harness_images_match_published_stages() -> None:
    dockerfile = Path(__file__).parents[3] / "images/harness/Dockerfile"
    versions = dict(
        re.findall(r"FROM base AS (\S+)\nARG VERSION=(\S+)", dockerfile.read_text())
    )
    versions["base"] = "v1"
    targets = set()
    for name in builtin_harness_ids():
        harness = load_harness(harness_config_type(name)(id=name))
        target = harness.HARNESS_TARGET
        targets.add(target)
        version = versions[target]
        tag = version[:24] if len(version) == 40 else version
        image = f"verifiers-harness-{target}:{tag}"
        assert harness.harness_image() == f"prime/primeintellect/{image}"
        assert harness.harness_image("docker") == f"ghcr.io/primeintellect-ai/{image}"
    assert targets == versions.keys()

    pi = load_harness(harness_config_type("pi")(id="pi", version="1.2.3"))
    assert pi.harness_image().endswith("verifiers-harness-pi:1.2.3")


def test_harness_config_narrows_to_its_own_type() -> None:
    config = vf.AgentConfig.model_validate(
        {"harness": {"id": "kimi-code", "dialect": "responses"}}
    )
    assert type(config.harness) is harness_config_type("kimi-code")
    assert config.harness.dialect == "responses"


def test_unknown_harness_names_the_builtins() -> None:
    with pytest.raises(Exception, match="built-in harnesses are: .*bash"):
        harness_class("no-such-harness")


@pytest.mark.parametrize(
    "env_id", ["best-of-n", "best-of-n-judge", "user-sim", "agentic-judge"]
)
def test_bundled_envs_load_with_a_role_typed_config(env_id: str) -> None:
    cls = environment_class("", env_id)
    assert issubclass(cls, vf.Env)
    config_type = env_config_type("", env_id)
    assert issubclass(config_type, vf.EnvConfig)
    seats = [
        name
        for name, field in config_type.model_fields.items()
        if isinstance(field.default, vf.AgentConfig)
    ]
    assert seats, f"{env_id} declares no agent seat"


@pytest.mark.parametrize(
    "judge_id,config", [("reference", {}), ("rubric", {"path": "rubric.toml"})]
)
def test_bundled_judges_load(judge_id: str, config: dict) -> None:
    assert issubclass(judge_class(judge_id), vf.Judge)
    assert judge_config_type(judge_id)(**config).id == judge_id
