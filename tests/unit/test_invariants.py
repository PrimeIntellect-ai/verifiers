"""Repository invariants enforced mechanically instead of by prose in AGENTS.md / skills."""

from __future__ import annotations

import ast
import json
import re
import tomllib
from pathlib import Path

import pytest

import verifiers.v1 as vf
from verifiers.v1.utils.loaders import (
    builtin_harness_ids,
    harness_class,
    harness_config_type,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_taskset_forbids_overriding_init() -> None:
    with pytest.raises(TypeError, match="implement load\\(\\) instead"):

        class BadTaskset(vf.Taskset[vf.Task, vf.TasksetConfig]):
            def __init__(self, config: vf.TasksetConfig) -> None:
                super().__init__(config)

            def load(self):
                return []


def test_harness_forbids_overriding_init() -> None:
    with pytest.raises(TypeError, match="use setup\\(\\) instead"):

        class BadHarness(vf.Harness[vf.HarnessConfig]):
            def __init__(self, config: vf.HarnessConfig) -> None:
                super().__init__(config)

            async def launch(self, *args, **kwargs):
                raise NotImplementedError


def test_all_builtin_harnesses_comply_with_init_invariant() -> None:
    """Every bundled harness complies with Harness.__init_subclass__."""
    for hid in builtin_harness_ids():
        cls = harness_class(hid)
        assert issubclass(cls, vf.Harness)
        assert "__init__" not in cls.__dict__


def test_replay_view_links_match_pinned_harness_versions() -> None:
    """Upstream source links above `replay_view` overrides stay aligned with the harness pin."""
    blob_re = re.compile(r"https://github\.com/[^/\s]+/[^/\s]+/blob/([^/\s]+)/[^\s]+")
    prime_ver_re = re.compile(r'PRIME_AGENT_VERSION\s*=\s*["\']([^"\']+)["\']')
    mismatches: list[str] = []

    for hid in builtin_harness_ids():
        cls = harness_class(hid)
        if cls.replay_view is vf.Harness.replay_view:
            continue
        module_path = (
            REPO_ROOT / "verifiers/v1/harnesses" / hid.replace("-", "_") / "harness.py"
        )
        src = module_path.read_text()
        cfg = harness_config_type(hid)()
        pinned = getattr(cfg, "version", None)
        if pinned is None and (m := prime_ver_re.search(src)):
            pinned = m.group(1)
        if not pinned:
            continue
        lines = src.splitlines()
        def_idx = next(i for i, line in enumerate(lines) if "def replay_view(" in line)
        header = "\n".join(lines[max(0, def_idx - 10) : def_idx])
        for match in blob_re.finditer(header):
            url = match.group(0)
            after_blob = url.split("/blob/", 1)[1]
            if pinned not in after_blob and pinned.lstrip("v") not in after_blob:
                mismatches.append(f"{hid}: pinned={pinned!r} not found in {url}")

    assert not mismatches, "Stale replay_view upstream links:\n" + "\n".join(mismatches)


def test_forks_links_match_pinned_harness_versions() -> None:
    """`tests/integration/grid.py` FORKS upstream links stay aligned with each harness pin."""
    grid_src = (REPO_ROOT / "tests/integration/grid.py").read_text()
    m = re.search(r"FORKS\s*=\s*\{(.*?)\n\}", grid_src, re.DOTALL)
    assert m is not None
    entries = re.findall(r'"([^"]+)":\s*"(https://github\.com/[^"]+)"', m.group(1))
    mismatches: list[str] = []
    for hid, url in entries:
        cfg = harness_config_type(hid)()
        pinned = getattr(cfg, "version", None)
        if pinned and pinned not in url and pinned.lstrip("v") not in url:
            mismatches.append(f"{hid}: pinned={pinned!r} not found in {url}")
    assert not mismatches, "Stale FORKS upstream links:\n" + "\n".join(mismatches)


def test_grid_harnesses_have_pytest_markers() -> None:
    """Every harness in `tests/integration/grid.py` has a matching pytest marker in `pyproject.toml`."""
    from tests.integration.grid import HARNESSES, harness_id

    pp = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    markers = {
        m.split(":")[0].strip() for m in pp["tool"]["pytest"]["ini_options"]["markers"]
    }
    grid_marks = {harness_id(h).replace("-", "_") for h in HARNESSES}
    missing = sorted(grid_marks - markers)
    assert not missing, f"Missing pytest markers in pyproject.toml: {missing}"


def test_retry_logs_follow_standard_warning_format() -> None:
    """Every `Retrying ...` log line in `verifiers/v1` is WARNING and includes `(attempt %d/%d) - %s: %s`."""
    bad: list[str] = []
    for path in sorted((REPO_ROOT / "verifiers/v1").rglob("*.py")):
        tree = ast.parse(path.read_text(), str(path))
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            ):
                continue
            if node.func.attr not in ("debug", "info", "warning", "error", "exception"):
                continue
            if not (
                isinstance(node.func.value, ast.Name) and node.func.value.id == "logger"
            ):
                continue
            if not (
                node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                continue
            msg = node.args[0].value
            if not msg.startswith("Retrying "):
                continue
            if (
                node.func.attr != "warning"
                or "(attempt %d/%d)" not in msg
                or " - %s: %s" not in msg
            ):
                bad.append(
                    f"{path.relative_to(REPO_ROOT)}:{node.lineno} [{node.func.attr}] {msg!r}"
                )
    assert not bad, "Non-conforming retry log lines:\n" + "\n".join(bad)


def test_all_docs_pages_and_mint_nav_stay_in_sync() -> None:
    """Every page in docs/mint.json exists and every docs/*.md is listed in docs/mint.json."""
    mint = json.loads((REPO_ROOT / "docs/mint.json").read_text())
    nav_pages = {page for group in mint["navigation"] for page in group["pages"]}
    disk_pages = {p.stem for p in (REPO_ROOT / "docs").glob("*.md")}
    assert nav_pages == disk_pages


def test_docs_vf_references_exist_in_public_api() -> None:
    """Every `vf.<symbol>` referenced in docs/*.md exists in `verifiers.v1.__all__`."""
    exports = set(vf.__all__)
    missing: list[str] = []
    for path in sorted((REPO_ROOT / "docs").glob("*.md")):
        refs = sorted(
            set(re.findall(r"\bvf\.([A-Za-z_][A-Za-z0-9_]*)", path.read_text()))
        )
        for ref in refs:
            if ref not in exports:
                missing.append(f"{path.name}: vf.{ref}")
    assert not missing, "Docs reference missing verifiers.v1 symbols:\n" + "\n".join(
        missing
    )


def test_relative_markdown_links_resolve() -> None:
    """Every relative markdown link in README.md, AGENTS.md, and docs/*.md resolves to an existing file."""
    md_files = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "AGENTS.md",
        *sorted((REPO_ROOT / "docs").glob("*.md")),
    ]
    broken: list[str] = []
    for md in md_files:
        if not md.exists():
            continue
        for target in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", md.read_text()):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            if not (md.parent / target).resolve().exists():
                broken.append(f"{md.relative_to(REPO_ROOT)} -> {target}")
    assert not broken, "Broken relative markdown links:\n" + "\n".join(broken)


def test_all_toml_files_parse_cleanly() -> None:
    """Every tracked TOML file in the repo is syntactically valid TOML."""
    for path in sorted(REPO_ROOT.rglob("*.toml")):
        if any(part.startswith(".") for part in path.relative_to(REPO_ROOT).parts):
            continue
        tomllib.loads(path.read_text())
