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
    """Index POSIX paths by component for lexical ancestor and descendant checks."""

    def __init__(self, *paths: PurePosixPath) -> None:
        self._trees: dict[str, dict] = {}
        for path in paths:
            self.add(path)

    def add(self, path: PurePosixPath) -> None:
        node = self._trees.setdefault(path.anchor, {})
        for part in path.parts:
            node = node.setdefault(part, {})
        node[None] = None  # Marks an exact path, including one with children.

    def overlaps(self, path: PurePosixPath) -> bool:
        node = self._trees.get(path.anchor)
        for part in path.parts:
            if not node:
                return False
            if None in node:
                return True
            node = node.get(part)
        return bool(node)  # An exact path or a subtree below it.
