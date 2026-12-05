"""Deployment policy and per-harness sandbox configuration."""

from pydantic import Field
from pydantic_config import BaseConfig

HARNESS_IMAGE_PREFIX = "prime/primeintellect/verifiers-harness"
DOCKER_HARNESS_IMAGE_PREFIX = "ghcr.io/primeintellect-ai/verifiers-harness"
HARNESS_IMAGE = f"{HARNESS_IMAGE_PREFIX}-base:v1"
DOCKER_HARNESS_IMAGE = f"{DOCKER_HARNESS_IMAGE_PREFIX}-base:v1"

DEFAULT_HARNESS_CPU = 2.0
DEFAULT_HARNESS_MEMORY = 4.0


class HarnessRuntimeConfig(BaseConfig):
    """Per-harness sandbox overrides; unset fields inherit from the workspace or defaults."""

    image: str | None = None
    cpu: float | None = None
    memory: float | None = None
    disk: float | None = None
    labels: list[str] = Field(default_factory=list)


class DeploymentConfig(BaseConfig):
    harness: HarnessRuntimeConfig = Field(default_factory=HarnessRuntimeConfig)
    """The harness's sandbox overrides: defaults to the active harness's prepared image at
    2 CPU / 4 GB, inheriting the workspace's placement and the task's network policy."""
    trust_compose: bool = False
    """Permit task-authored Compose privileges and bind mounts on local Docker."""
