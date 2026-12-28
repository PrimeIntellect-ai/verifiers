"""Package provenance: versions and commits of installed and checked-out packages."""

import json
import subprocess
from types import SimpleNamespace

import verifiers
from verifiers.v1.utils import version
from verifiers.v1.utils.loaders import resolve_env_config
from verifiers.v1.utils.version import env_provenance, package_provenance


def git(cwd, *args):
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        cwd=cwd,
        check=True,
        capture_output=True,
    )


def checkout(root):
    package = root / "pkg"
    package.mkdir()
    (package / "__init__.py").write_text("")
    git(root, "init", "-q")
    git(root, "add", ".")
    git(root, "commit", "-qm", "init")
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return package, head


def test_a_git_pinned_install_reports_its_recorded_commit(monkeypatch):
    direct_url = json.dumps({"vcs_info": {"vcs": "git", "commit_id": "abc123"}})
    monkeypatch.setattr(
        version,
        "distribution",
        lambda name: SimpleNamespace(version="1.2.3", read_text=lambda f: direct_url),
    )
    assert package_provenance("pinned-pkg") == version.PackageProvenance(
        package="pinned-pkg", version="1.2.3", commit="abc123"
    )


def test_a_checkout_reports_head_and_dirty_state(tmp_path):
    package, head = checkout(tmp_path)
    clean = package_provenance("clean-checkout", module_path=package)
    assert (clean.version, clean.commit, clean.dirty) == (None, head, False)
    (package / "__init__.py").write_text("x = 1\n")
    dirty = package_provenance("dirty-checkout", module_path=package)
    assert (dirty.commit, dirty.dirty) == (head, True)


def test_an_untracked_package_in_an_unrelated_repo_reports_no_commit(tmp_path):
    checkout(tmp_path)
    installed = tmp_path / ".venv" / "site-packages" / "other"
    installed.mkdir(parents=True)
    (installed / "__init__.py").write_text("")
    provenance = package_provenance("other-pkg", module_path=installed)
    assert (provenance.commit, provenance.dirty) == (None, None)


def test_env_provenance_resolves_builtin_plugins_to_verifiers():
    provenance = env_provenance(resolve_env_config({}))
    assert provenance["verifiers"]["package"] == "verifiers"
    assert provenance["verifiers"]["version"] == verifiers.__version__
    assert "taskset" not in provenance and "env" not in provenance
    assert provenance["harnesses"]["agent"] == provenance["verifiers"]


def test_module_provenance_handles_namespace_package(tmp_path):
    """PEP 420 namespace packages have __file__ = None and resolve via __path__."""
    from types import ModuleType

    from verifiers.v1.utils.version import module_provenance

    pkg_dir, commit = checkout(tmp_path)
    ns_mod = ModuleType("ns_pkg")
    ns_mod.__file__ = None
    ns_mod.__path__ = [str(pkg_dir)]

    prov = module_provenance(ns_mod)
    assert prov.commit == commit
    assert prov.dirty is False
