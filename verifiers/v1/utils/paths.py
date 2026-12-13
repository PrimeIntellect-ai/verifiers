import tempfile
from pathlib import Path, PurePosixPath


def home_dir() -> Path:
    """Best-effort home directory; fall back to the temp dir so import never fails."""
    try:
        return Path.home()
    except RuntimeError:
        return Path(tempfile.gettempdir())


CACHE_DIR = home_dir() / ".cache" / "verifiers"


class PathIndex:
    """Index outermost POSIX paths. A key maps to its children or None for a claim."""

    def __init__(self, *paths: PurePosixPath) -> None:
        self._trees: dict[str, dict | None] = {}
        for path in paths:
            self.add(path)

    def add(self, path: PurePosixPath) -> bool:
        """Record the path and return whether it was disjoint from earlier claims."""
        # The anchor separates relative and absolute paths. For ".", which has
        # no parts, the anchor itself is the final key.
        node = self._trees
        key = path.anchor
        for part in path.parts:
            node = node.setdefault(key, {})
            if node is None:
                return False  # A claimed ancestor already covers this path.
            key = part
        disjoint = key not in node
        node[key] = None  # Drop descendants covered by the new claim.
        return disjoint

    def overlaps(self, path: PurePosixPath) -> bool:
        node = self._trees
        key = path.anchor
        for part in path.parts:
            if key not in node:
                return False
            node = node[key]
            if node is None:
                return True
            key = part
        return key in node  # An exact claim or a subtree below it.
