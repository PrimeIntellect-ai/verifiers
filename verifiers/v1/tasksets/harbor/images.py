"""Static inspection of an exported Harbor environment/ or tests/ directory."""

from collections.abc import Mapping
from pathlib import Path

from verifiers.v1.utils.dockerfile import Dockerfile, parse_dockerfile


def read_environment(
    directory: Path, *, env: Mapping[str, str] | None = None
) -> tuple[dict, dict[str, Dockerfile]]:
    """Return the Compose configuration and local Dockerfiles keyed by service name."""
    from verifiers.v1.utils.compose import build_args, parse_compose

    root = directory.resolve(strict=True)

    def read(path: Path) -> str:
        path = path.resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Expected a local file inside {root}: {path}")
        return path.read_text(encoding="utf-8")

    config = {"services": {}}
    for filename in (
        "docker-compose.yaml",
        "docker-compose.yml",
        "compose.yaml",
        "compose.yml",
    ):
        if (root / filename).exists():
            config = parse_compose(read(root / filename), env=env)
            break

    services = config["services"]
    main = services.get("main", {})
    if not {"image", "build"} & main.keys() and (root / "Dockerfile").is_file():
        services.setdefault("main", {})["build"] = {
            "context": ".",
            "dockerfile": "Dockerfile",
        }

    files = {}
    for name, service in services.items():
        if not (build := service.get("build")):
            continue
        source = build.get("dockerfile_inline")
        if source is None:
            path = root / build["context"] / build["dockerfile"]
            # BuildKit also looks for the lowercase default in the same directory.
            if path.name == "Dockerfile" and not path.exists():
                fallback = path.with_name("dockerfile")
                if fallback.is_file():
                    path = fallback
            source = read(path)
        files[name] = parse_dockerfile(
            source, build_args=build_args(build), target=build.get("target")
        )
    return config, files
