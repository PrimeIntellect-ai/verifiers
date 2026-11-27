"""Unit tests for PrimeConfig and PrimeRuntime sandbox timeout configuration."""

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from verifiers.v1.runtimes import prime as prime_module
from verifiers.v1.runtimes.prime import PrimeConfig, PrimeRuntime


def test_prime_config_timeout_minutes_default_and_validation() -> None:
    assert PrimeConfig().timeout_minutes == 1440
    assert PrimeConfig(timeout_minutes=240).timeout_minutes == 240
    for bad in (-1, 0):
        with pytest.raises(ValidationError):
            PrimeConfig(timeout_minutes=bad)


@pytest.mark.parametrize(("configured", "expected"), [(None, 1440), (45, 45)])
@pytest.mark.asyncio
async def test_prime_runtime_start_sends_finite_timeout_minutes(
    monkeypatch: pytest.MonkeyPatch, configured: int | None, expected: int
) -> None:
    captured: list = []

    class FakeClient:
        def __init__(self, **_kwargs) -> None:
            pass

        async def create(self, request):
            captured.append(request)
            return SimpleNamespace(id="sbx-1", pending_image_build_id=None)

        async def wait_for_creation(self, sandbox_id: str, **_kwargs) -> None:
            pass

        async def execute_command(self, sandbox_id: str, command: str) -> None:
            pass

        async def delete(self, sandbox_id: str) -> None:
            pass

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(prime_module, "ensure_prime_auth", lambda: None)
    monkeypatch.setattr("prime_sandboxes.AsyncSandboxClient", FakeClient)
    prime_module._shared_clients.clear()

    config = PrimeConfig() if configured is None else PrimeConfig(timeout_minutes=configured)
    runtime = PrimeRuntime(config, name="test-sbx")
    try:
        await runtime.start()
    finally:
        await runtime.stop()
        prime_module._shared_clients.clear()

    assert len(captured) == 1
    assert captured[0].timeout_minutes == expected
    assert captured[0].idle_timeout_minutes <= captured[0].timeout_minutes
