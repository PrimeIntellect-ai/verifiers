"""Include both remote targets regardless of the Python evaluator's platform."""

import subprocess
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class WorkerBuild(BuildHookInterface):
    def initialize(self, version, build_data):
        if version == "editable":
            return
        crate = Path(self.root) / "native/vf-worker"
        for arch in ("x86_64", "aarch64"):
            dest = f"verifiers/v1/runtimes/vf-worker-linux-{arch}"
            if (Path(self.root) / dest).is_file():
                continue  # Building a wheel from the prebuilt sdist.
            target = f"{arch}-unknown-linux-musl"
            subprocess.run(
                [
                    "cargo",
                    "build",
                    "--locked",
                    "--release",
                    "--target",
                    target,
                    "--target-dir",
                    "target",
                ],
                cwd=crate,
                check=True,
            )
            binary = crate / "target" / target / "release/vf-worker"
            build_data["force_include"][str(binary)] = dest
