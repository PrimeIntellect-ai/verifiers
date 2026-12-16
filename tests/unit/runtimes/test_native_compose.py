import asyncio
from types import SimpleNamespace

import pytest

from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes import PrimeConfig, native_compose
from verifiers.v1.runtimes.base import ProgramResult
from verifiers.v1.runtimes.native_compose import NativeProcesses, NativeService


class FakeRuntime:
    def __init__(self, responses: list[ProgramResult]):
        self.responses = list(responses)
        self.commands: list[list[str]] = []

    def with_user(self, user):
        return self

    def with_env(self, env):
        return self

    async def run(self, argv, env):
        self.commands.append(argv)
        if argv[:2] == ["getent", "hosts"]:
            return self.responses.pop(0)
        return ProgramResult(exit_code=0, stdout="", stderr="")

    async def exec(self, argv, env):
        async def wait():
            return 0

        async def poll():
            return None

        return SimpleNamespace(wait=wait, poll=poll)


class FakeBackend:
    def __init__(self, sandbox_id: str, runtime: FakeRuntime):
        self.info = SimpleNamespace(id=sandbox_id, lan_host=f"{sandbox_id}.lan")
        self.runtime = runtime
        self.env = {}
        self.user = None

    def bind(self):
        return self.runtime


def _service() -> NativeService:
    return NativeService(
        config=PrimeConfig(),
        argv=[],
        env={},
        health={},
        shell=["sh", "-c"],
        definition={"networks": {"front": {}}},
    )


def test_native_compose_retries_peer_dns_resolution(monkeypatch):
    async def no_sleep(_):
        return None

    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    monkeypatch.setattr(
        native_compose, "lan_host", lambda backend: backend.info.lan_host
    )

    main_rt = FakeRuntime(
        [
            ProgramResult(exit_code=2, stdout="", stderr=""),
            ProgramResult(exit_code=0, stdout="", stderr=""),
            ProgramResult(exit_code=0, stdout="10.0.0.2 sidecar-id.lan\n", stderr=""),
        ]
    )
    sidecar_rt = FakeRuntime(
        [ProgramResult(exit_code=0, stdout="10.0.0.1 main-id.lan\n", stderr="")]
    )
    deployment = SimpleNamespace(
        target_backends={
            "main": FakeBackend("main-id", main_rt),
            "sidecar": FakeBackend("sidecar-id", sidecar_rt),
        },
        target=lambda name: {"main": main_rt, "sidecar": sidecar_rt}[name],
    )
    processes = NativeProcesses({"main": _service(), "sidecar": _service()})

    asyncio.run(processes.start(deployment))

    getent_calls = [cmd for cmd in main_rt.commands if cmd[:2] == ["getent", "hosts"]]
    assert len(getent_calls) == 3
    hosts_cmd = next(
        cmd
        for cmd in main_rt.commands
        if cmd[:2] == ["sh", "-c"] and "/etc/hosts" in cmd[2]
    )
    assert "10.0.0.2 sidecar" in hosts_cmd[2]


def test_native_compose_raises_after_dns_retries_exhausted(monkeypatch):
    async def no_sleep(_):
        return None

    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    monkeypatch.setattr(
        native_compose, "lan_host", lambda backend: backend.info.lan_host
    )

    main_rt = FakeRuntime([ProgramResult(exit_code=2, stdout="", stderr="")] * 5)
    sidecar_rt = FakeRuntime(
        [ProgramResult(exit_code=0, stdout="10.0.0.1 main-id.lan\n", stderr="")]
    )
    deployment = SimpleNamespace(
        target_backends={
            "main": FakeBackend("main-id", main_rt),
            "sidecar": FakeBackend("sidecar-id", sidecar_rt),
        },
        target=lambda name: {"main": main_rt, "sidecar": sidecar_rt}[name],
    )
    processes = NativeProcesses({"main": _service(), "sidecar": _service()})

    with pytest.raises(SandboxError, match="could not resolve peers on 'main'"):
        asyncio.run(processes.start(deployment))
    assert len([cmd for cmd in main_rt.commands if cmd[:2] == ["getent", "hosts"]]) == 5


@pytest.mark.parametrize(
    "health,expected",
    [
        ({}, None),
        ({"Test": ["NONE"]}, None),
        ({"Test": ["CMD", "true"]}, None),
        ({"Test": ["CMD", "true"], "Timeout": 0}, 0),
        ({"Test": ["CMD", "true"], "Timeout": 5}, 20),
        ({"Test": ["CMD", "true"], "Timeout": 30}, 30),
    ],
)
def test_native_service_health_timeout(health, expected) -> None:
    original = health.copy()
    args = {
        "argv": ["sleep", "1"],
        "env": {},
        "user": "app",
        "shell": ["sh", "-c"],
        "health": health,
        "depends_on": {},
        "aliases": ["app"],
    }
    service = NativeService.from_process(**args, min_health_timeout_ns=20)
    assert service.health.get("Timeout") == expected
    assert service.definition["networks"]["default"]["aliases"] == ["app"]
    assert NativeService.from_process(**args).health == original == health
    if health.get("Test") == ["CMD", "true"]:
        raised = NativeService.from_process(
            **args, min_health_timeout_ns=60_000_000_000
        )
        assert raised.health["Timeout"] == 60_000_000_000
