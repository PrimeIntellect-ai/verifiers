"""Compare the v1 type errors in this checkout with a second checkout.

Run from the proposed tree with `uv run python scripts/check_v1_types.py BASE_DIR`.
Both trees use the proposed environment. Compare counts per file, rule and
message so moving a line leaves its diagnostics unchanged.
"""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path


def errors(root: Path) -> list[dict]:
    result = subprocess.check_output(
        [
            "ty",
            "check",
            "--python",
            sys.executable,
            "--no-force-exclude",
            "--exit-zero",
            "--output-format",
            "gitlab",
            "verifiers/v1",
        ],
        cwd=root,
    )
    # Match ty's default failure threshold. GitLab calls warnings "minor".
    return [
        issue
        for issue in json.loads(result)
        if issue["severity"] not in {"info", "minor"}
    ]


def key(issue: dict) -> tuple[str, str, str]:
    return issue["location"]["path"], issue["check_name"], issue["description"]


def check(base: Path) -> int:
    previous = Counter(map(key, errors(base)))
    current = errors(Path.cwd())
    print(f"v1 type errors: {previous.total()} on base, {len(current)} here")
    added = 0
    for issue in current:
        identity = key(issue)
        if previous[identity]:
            previous[identity] -= 1
            continue
        added += 1
        location = issue["location"]
        start = location["positions"]["begin"]
        print(
            f"{location['path']}:{start['line']}:{start['column']}: {issue['description']}"
        )
    print(f"{added} new v1 type error(s)")
    return int(added > 0)


if __name__ == "__main__":
    sys.exit(check(Path(sys.argv[1])))
