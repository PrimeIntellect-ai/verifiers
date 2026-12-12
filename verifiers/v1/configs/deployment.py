"""Sandbox images and local Compose policy."""

from pydantic_config import BaseConfig


def harness_image(runtime_type: str, target: str = "base", tag: str = "v1") -> str:
    registry = (
        "ghcr.io/primeintellect-ai"
        if runtime_type == "docker"
        else "prime/primeintellect"
    )
    return f"{registry}/verifiers-harness-{target}:{tag}"


class DeploymentConfig(BaseConfig):
    trust_compose: bool = False
    """Permit task-authored Compose privileges and bind mounts on local Docker."""
