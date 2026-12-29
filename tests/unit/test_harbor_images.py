"""Static inspection of Harbor Compose builds without a Docker daemon."""

import pytest

from verifiers.v1.tasksets.harbor import read_environment


def test_compose_build_finds_lowercase_dockerfile_in_its_context(tmp_path):
    (tmp_path / "docker-compose.yaml").write_text(
        "services:\n  main:\n    build: .\n  worker:\n    build: ./worker\n"
    )
    (tmp_path / "Dockerfile").write_text("FROM python:3.13-slim\n")
    worker = tmp_path / "worker"
    worker.mkdir()
    (worker / "dockerfile").write_text("FROM alpine:3.20\n")

    _, files = read_environment(tmp_path)

    assert files["main"].base_image == "python:3.13-slim"
    assert files["worker"].base_image == "alpine:3.20"


def test_missing_custom_dockerfile_does_not_use_default(tmp_path):
    (tmp_path / "docker-compose.yaml").write_text(
        "services:\n  main:\n    build:\n      dockerfile: custom.Dockerfile\n"
    )
    (tmp_path / "dockerfile").write_text("FROM alpine:3.20\n")

    with pytest.raises(ValueError, match="custom.Dockerfile"):
        read_environment(tmp_path)
