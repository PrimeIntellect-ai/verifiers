import json

import pytest
from pydantic_config import cli
from pydantic_config.cli import ConfigFileError

from verifiers.v1.cli.debug import _narrow as narrow_debug
from verifiers.v1.cli.resolve import extract_id, narrow_config
from verifiers.v1.cli.run import main as run_main
from verifiers.v1.cli.validate import _narrow as narrow_validate
from verifiers.v1.configs.cli.run import RunnerConfig


@pytest.fixture
def required_plugins(tmp_path, monkeypatch):
    (tmp_path / "required_rows.py").write_text(
        "import verifiers.v1 as vf\n"
        "class Config(vf.TasksetConfig):\n"
        "    split: str\n"
        "    batch_size: int = 2\n"
        "class Rows(vf.Taskset[vf.Task, Config]):\n"
        "    def load(self):\n"
        "        raise AssertionError('config parsing must not load tasks')\n"
        "__all__ = ['Rows']\n"
    )
    (tmp_path / "required_env.py").write_text(
        "import verifiers.v1 as vf\n"
        "class Config(vf.EnvConfig):\n"
        "    threshold: int\n"
        "    agent: vf.AgentConfig = vf.AgentConfig(harness={'id': 'null'})\n"
        "class Environment(vf.Env[Config]):\n"
        "    async def run(self, task, agents):\n"
        "        raise AssertionError('config parsing must not run agents')\n"
        "__all__ = ['Environment']\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))


@pytest.mark.parametrize("command", ["run", "debug", "validate"])
def test_required_taskset_options_parse_after_narrowing(required_plugins, command):
    prefix = "env.taskset" if command == "run" else "taskset"
    args = [f"--{prefix}.id", "required-rows", f"--{prefix}.split", "train"]
    if command == "debug":
        args += ["--command", "echo config-only"]
    config_type = (
        narrow_config(RunnerConfig, args)
        if command == "run"
        else {"debug": narrow_debug, "validate": narrow_validate}[command](args)
    )
    config = cli(config_type, args=args)
    taskset = config.env.taskset if command == "run" else config.taskset
    assert taskset.id == "required-rows"
    assert taskset.split == "train"
    assert taskset.batch_size == 2


def test_required_env_and_taskset_options_match_toml(required_plugins, tmp_path):
    args = [
        "--env.id",
        "required-env",
        "--env.threshold",
        "3",
        "--env.taskset.id",
        "required-rows",
        "--env.taskset.split",
        "train",
    ]
    config = cli(narrow_config(RunnerConfig, args), args=args)
    source = tmp_path / "config.toml"
    source.write_text(
        '[env]\nid = "required-env"\nthreshold = 3\n'
        '[env.taskset]\nid = "required-rows"\nsplit = "train"\n'
    )
    from_file = cli(RunnerConfig, args=["@", str(source)])
    assert config.env.model_dump() == from_file.env.model_dump()
    assert config.env.agent.harness.id == "null"


@pytest.mark.parametrize(
    "options", [[], ["--env.taskset.split", "train", "--env.taskset.batch-size", "bad"]]
)
def test_required_and_typed_validation_remain_active(required_plugins, options):
    args = ["--env.taskset.id", "required-rows", *options]
    config_type = narrow_config(RunnerConfig, args)
    with pytest.raises(ConfigFileError):
        cli(config_type, args=args)


def test_required_plugin_help_does_not_instantiate_config(required_plugins, capsys):
    args = ["--env.taskset.id", "required-rows", "--help"]
    with pytest.raises(SystemExit) as error:
        cli(narrow_config(RunnerConfig, args), args=args)
    assert error.value.code == 0
    assert "--env.taskset.split" in capsys.readouterr().out


def test_dry_run_writes_supplied_required_option(
    required_plugins, tmp_path, monkeypatch
):
    monkeypatch.setattr("sys.argv", ["vf-run"])
    run_main(
        [
            "required-rows",
            "--env.taskset.split",
            "train",
            "--dry-run",
            "--output-dir",
            str(tmp_path / "out"),
            "--run.dir",
            "required",
        ]
    )
    saved = json.loads(
        (tmp_path / "out/required/configs/resolved/run.json").read_text()
    )
    assert saved["env"]["taskset"]["split"] == "train"


def test_conflicting_plugin_ids_still_fail():
    with pytest.raises(SystemExit, match="set twice"):
        extract_id(
            ["--env.taskset.id", "first", "--env.taskset.id", "second"], "env.taskset"
        )
