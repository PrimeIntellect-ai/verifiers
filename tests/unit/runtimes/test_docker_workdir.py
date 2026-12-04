import json

import pytest

from verifiers.v1.configs.runtime import DockerConfig
from verifiers.v1.runtimes.backends import docker as docker_module
from verifiers.v1.runtimes.backends.docker import DockerBackend
from verifiers.v1.runtimes.base import ProgramResult


@pytest.mark.parametrize(
    ("configured_workdir", "image_workdir", "expected_workdir"),
    [
        (None, "/workspace", "/workspace"),
        (None, "", "/app"),
        (None, None, "/app"),
        ("/custom", "/workspace", "/custom"),
        ("/custom", "", "/custom"),
    ],
)
async def test_docker_start_resolves_workdir(
    monkeypatch,
    configured_workdir: str | None,
    image_workdir: str | None,
    expected_workdir: str,
) -> None:
    calls: list[tuple[str, ...]] = []

    async def fake_cli(*argv: str, input=None, env=None) -> ProgramResult:
        calls.append(argv)
        if argv[:2] == ("docker", "version"):
            return ProgramResult(0, "29.0.0\n", "")
        if argv[:2] == ("docker", "run"):
            return ProgramResult(0, "1234567890abcdef\n", "")
        if argv[:2] == ("docker", "inspect"):
            config = {
                "Env": ["PATH=/usr/bin"],
                "User": "",
                **({"WorkingDir": image_workdir} if image_workdir is not None else {}),
            }
            return ProgramResult(0, json.dumps(config), "")
        if argv[:2] == ("docker", "exec"):
            return ProgramResult(0, "", "")
        if argv[:2] == ("docker", "port"):
            return ProgramResult(0, "127.0.0.1:43210\n", "")
        raise AssertionError(f"unexpected cli call: {argv}")

    async def fake_start_proxy(self, policy) -> None:
        return None

    monkeypatch.setattr(docker_module, "cli", fake_cli)
    monkeypatch.setattr(DockerBackend, "_start_proxy", fake_start_proxy)

    backend = DockerBackend(
        DockerConfig(image="test:latest", workdir=configured_workdir)
    )
    await backend.start()

    assert backend.config.workdir == expected_workdir
    assert backend.info.workdir == expected_workdir

    run_call = next(argv for argv in calls if argv[:2] == ("docker", "run"))
    assert "--workdir" not in run_call

    workdir_setup = next(
        argv
        for argv in calls
        if argv[:2] == ("docker", "exec") and "workspace-directory" in argv
    )
    assert (
        workdir_setup[workdir_setup.index("workspace-directory") + 1]
        == expected_workdir
    )

    exec_cmd = backend._exec_command({}, stdin=False, user=None)
    assert exec_cmd[exec_cmd.index("--workdir") + 1] == expected_workdir
