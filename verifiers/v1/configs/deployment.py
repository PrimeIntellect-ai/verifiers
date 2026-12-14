"""Sandbox images and local Compose policy."""

import re

from pydantic_config import BaseConfig


def harness_image(runtime_type: str, target: str = "base", tag: str = "v1") -> str:
    registry = (
        "ghcr.io/primeintellect-ai"
        if runtime_type == "docker"
        else "prime/primeintellect"
    )
    # The Prime registry uses short tags for full Git revisions.
    if re.fullmatch(r"[a-fA-F0-9]{40}", tag):
        tag = tag[:24]
    tag = re.sub(r"[^a-zA-Z0-9_.-]", "-", tag).strip(".-")
    if not tag or len(tag) > 128:
        raise ValueError(f"invalid image tag for {target}")
    return f"{registry}/verifiers-harness-{target}:{tag}"


class DeploymentConfig(BaseConfig):
    trust_compose: bool = False
    """Permit task-authored Compose privileges and bind mounts on local Docker."""
