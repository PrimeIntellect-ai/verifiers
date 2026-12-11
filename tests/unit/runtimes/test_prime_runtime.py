"""Unit tests for PrimeConfig and PrimeBackend sandbox timeout configuration."""

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from verifiers.v1.runtimes import PrimeBackend, PrimeConfig
from verifiers.v1.runtimes.backends import prime as prime_module


def test_prime_config_timeout_minutes_default_and_validation() -> None:
    assert PrimeConfig().timeout_minutes == 1440
    assert PrimeConfig(timeout_minutes=240).timeout_minutes == 240
    for bad in (-1, 0):
        with pytest.raises(ValidationError):
            PrimeConfig(timeout_minutes=bad)


class _FakeClient:
    def __init__(self, captured: list) -> None:
        self._captured = captured

    async def wait_for_checkpoint(self, checkpoint_id: str, **_kwargs):
        return SimpleNamespace(id=checkpoint_id, state="DURABLE")

    async def create(self, request):
        self._captured.append(request)
        return SimpleNamespace(id="sbx-1", pending_image_build_id=None)

    async def wait_for_creation(self, sandbox_id: str, **_kwargs) -> None:
        pass

    async def execute_command(self, sandbox_id: str, command: str) -> None:
        pass

    async def delete(self, sandbox_id: str) -> None:
        pass

    async def aclose(self) -> None:
        pass


@pytest.mark.parametrize(
    ("configured", "idle_timeout", "expected_timeout", "expected_idle"),
    [
        (None, 3600, 1440, 60),
        (45, 3600, 45, 45),
        (45, None, 45, None),
    ],
)
@pytest.mark.asyncio
async def test_prime_backend_start_sends_finite_timeout_minutes(
    monkeypatch: pytest.MonkeyPatch,
    configured: int | None,
    idle_timeout: float | None,
    expected_timeout: int,
    expected_idle: int | None,
) -> None:
    captured: list = []

    monkeypatch.setattr(prime_module, "ensure_prime_auth", lambda: None)
    monkeypatch.setattr(
        "prime_sandboxes.AsyncSandboxClient", lambda **_kwargs: _FakeClient(captured)
    )
    prime_module._shared_clients.clear()

    kwargs: dict = {"idle_timeout": idle_timeout}
    if configured is not None:
        kwargs["timeout_minutes"] = configured
    backend = PrimeBackend(PrimeConfig(**kwargs), name="test-sbx")
    try:
        await backend.start()
    finally:
        await backend.stop()
        prime_module._shared_clients.clear()

    assert len(captured) == 1
    assert captured[0].timeout_minutes == expected_timeout
    assert captured[0].idle_timeout_minutes == expected_idle


@pytest.mark.asyncio
async def test_prime_backend_memory_restore_sends_finite_timeout_minutes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list = []

    monkeypatch.setattr(prime_module, "ensure_prime_auth", lambda: None)
    monkeypatch.setattr(
        "prime_sandboxes.AsyncSandboxClient", lambda **_kwargs: _FakeClient(captured)
    )
    prime_module._shared_clients.clear()

    backend = PrimeBackend(
        PrimeConfig(checkpoint="ckpt-1", restore_memory=True, timeout_minutes=45),
        name="test-sbx-restore",
    )
    try:
        await backend.start()
    finally:
        await backend.stop()
        prime_module._shared_clients.clear()

    assert len(captured) == 1
    assert captured[0].timeout_minutes == 45
    assert captured[0].idle_timeout_minutes == 45
