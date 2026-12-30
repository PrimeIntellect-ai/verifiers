import pytest

from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes import PrimeConfig
from verifiers.v1.runtimes.compose import ComposeSpec, compose_project


async def test_explicit_default_network_needs_no_top_level_declaration(tmp_path):
    (tmp_path / "compose.yaml").write_text(
        "services:\n"
        "  main:\n"
        "    networks: [default, backend]\n"
        "  db:\n"
        "    image: postgres\n"
        "    networks: [backend]\n"
        "networks:\n"
        "  backend: {internal: true}\n"
    )
    spec = ComposeSpec(directory=str(tmp_path), file="compose.yaml")
    async with compose_project(PrimeConfig(), spec, {}) as project:
        assert set(project.config["networks"]) == {"default", "backend"}
        services = project.config["services"]
        assert set(services["main"]["networks"]) == {"default", "backend"}
        assert set(services["db"]["networks"]) == {"backend"}


async def test_undeclared_named_network_is_rejected(tmp_path):
    (tmp_path / "compose.yaml").write_text(
        "services:\n  main:\n    networks: [missing]\n"
    )
    spec = ComposeSpec(directory=str(tmp_path), file="compose.yaml")
    with pytest.raises(SandboxError, match="requires project networks"):
        async with compose_project(PrimeConfig(), spec, {}):
            pass
