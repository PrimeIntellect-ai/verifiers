"""Deployment policy and per-harness sandbox configuration."""

from typing import Any

from pydantic import Field, model_validator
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
    gpu: str | None = None
    disk: float | None = None
    region: str | None = None
    labels: list[str] = Field(default_factory=list)
    checkpoint: str | None = None
    restore_memory: bool | None = None
    idle_timeout: float | None = None
    creates_per_min: int | None = None
    snapshots_per_min: int | None = None
    allow: list[str] | None = None
    block: list[str] | None = None

    @model_validator(mode="before")
    @classmethod
    def _coerce_runtime_config(cls, value: Any) -> Any:
        if isinstance(value, BaseConfig) and not isinstance(value, cls):
            fields = set(cls.model_fields) & set(type(value).model_fields)
            explicit = value.model_fields_set
            return {
                name: getattr(value, name)
                for name in fields
                if name in explicit or (name == "labels" and bool(getattr(value, name)))
            }
        return value


class DeploymentConfig(BaseConfig):
    harness: HarnessRuntimeConfig = Field(default_factory=HarnessRuntimeConfig)
    """The harness's sandbox overrides: defaults to the active harness's prepared image at
    2 CPU / 4 GB, inheriting the workspace's placement and the task's network policy."""
    trust_compose: bool = False
    """Permit task-authored Compose privileges and bind mounts on local Docker."""
