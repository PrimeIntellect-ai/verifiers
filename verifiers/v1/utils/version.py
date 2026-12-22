"""Build provenance: installed packages' versions and git commits, when resolvable."""

import json
import subprocess
from functools import cache
from importlib.metadata import (
    PackageNotFoundError,
    distribution,
    packages_distributions,
)
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

if TYPE_CHECKING:
    from verifiers.v1.configs.env import EnvConfig


class PackageProvenance(BaseModel):
    package: str
    version: str | None = None
    commit: str | None = None
    dirty: bool | None = None
    """Whether the checkout has uncommitted changes; None when not a git checkout."""


def _git(directory: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-c", "safe.directory=*", "-C", str(directory), *args],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout if result.returncode == 0 else None


@cache
def package_provenance(
    package: str, *, module_path: Path | None = None
) -> PackageProvenance:
    """`package`'s installed version and commit: a git-pinned install records the
    commit in `direct_url.json` (`vcs_info.commit_id`); an editable or source checkout
    at `module_path` (the package's import directory) answers git."""
    try:
        dist = distribution(package)
    except PackageNotFoundError:
        version = direct_url = None
    else:
        version, direct_url = dist.version, dist.read_text("direct_url.json")
    try:
        commit = json.loads(direct_url or "{}").get("vcs_info", {}).get("commit_id")
    except ValueError:
        commit = None
    if module_path is None:
        return PackageProvenance(package=package, version=version, commit=commit)
    directory = module_path if module_path.is_dir() else module_path.parent
    # git discovers `.git` upward, so an installed package in a venv inside an
    # unrelated git project would answer with that project's repo: the package's
    # own files must be tracked there.
    if _git(directory, "ls-files", "--error-unmatch", "--", str(module_path)) is None:
        return PackageProvenance(package=package, version=version, commit=commit)
    head = _git(directory, "rev-parse", "HEAD")
    status = _git(directory, "status", "--porcelain")
    if status is None:
        status = _git(directory, "status", "--porcelain", "--ignore-submodules=dirty")
    return PackageProvenance(
        package=package,
        version=version,
        commit=(head or "").strip() or commit,
        dirty=None if status is None else bool(status.strip()),
    )


def verifiers_commit() -> str | None:
    """The git commit of the installed verifiers, when resolvable. None otherwise
    (e.g. a PyPI wheel)."""
    return package_provenance(
        "verifiers", module_path=Path(__file__).resolve().parents[2]
    ).commit


def module_provenance(module: ModuleType) -> PackageProvenance:
    """Provenance of the distribution that provides `module`."""
    top = module.__name__.partition(".")[0]
    package = packages_distributions().get(top, [top])[0]
    raw_path = getattr(module, "__file__", None)
    if raw_path is None:
        paths = getattr(module, "__path__", None)
        raw_path = next(iter(paths), None) if paths else None
    module_path = Path(str(raw_path)).resolve() if raw_path else None
    return package_provenance(package, module_path=module_path)


def env_provenance(config: "EnvConfig") -> dict[str, Any]:
    """Provenance of the packages a run of `config` loads: verifiers, its taskset,
    its env (when set), and each role's harness."""
    import verifiers
    from verifiers.v1.utils.loaders import (
        import_environment,
        import_harness,
        import_taskset,
    )

    result: dict[str, Any] = {"verifiers": module_provenance(verifiers).model_dump()}
    if config.taskset.id:
        result["taskset"] = module_provenance(
            import_taskset(config.taskset.id)
        ).model_dump()
    if config.id:
        result["env"] = module_provenance(import_environment(config.id)).model_dump()
    result["harnesses"] = {
        role: module_provenance(import_harness(harness.id)).model_dump()
        for role, harness in config.agent_harnesses().items()
        if harness.id
    }
    return result
