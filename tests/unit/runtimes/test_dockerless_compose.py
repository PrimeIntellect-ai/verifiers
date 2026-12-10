"""Unit tests for pure-Python Compose resolution, OCI/Dockerfile metadata, and Dockerless native Compose."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes import PrimeConfig, native_compose, oci
from verifiers.v1.runtimes.compose import ComposeSpec
from verifiers.v1.runtimes.compose_resolve import (
    expand_vars,
    parse_bytes,
    parse_duration_ns,
    resolve_compose,
)
from verifiers.v1.runtimes.oci import (
    ImageMeta,
    fetch_oci_meta,
    package_build_context,
    parse_image_ref,
    resolve_dockerfile_meta,
)


def test_parse_duration_and_bytes():
    assert parse_duration_ns("2s", field="interval") == 2_000_000_000
    assert parse_duration_ns("1m30s", field="timeout") == 90_000_000_000
    assert parse_duration_ns("500ms", field="interval") == 500_000_000
    assert parse_duration_ns("1h", field="timeout") == 3_600_000_000_000
    assert parse_bytes("4096m", field="mem_limit") == 4096 * 1024**2
    assert parse_bytes("12g", field="mem_limit") == 12 * 1024**3
    assert parse_bytes("256MiB", field="mem_limit") == 256 * 1024**2
    assert parse_bytes(1024, field="mem_limit") == 1024
    with pytest.raises(SandboxError):
        parse_duration_ns("nonsense", field="interval")
    with pytest.raises(SandboxError):
        parse_bytes("not-a-size", field="mem_limit")


def test_compose_interpolation_operators():
    env = {"SET": "hello", "EMPTY": ""}
    assert expand_vars("${SET}", env) == "hello"
    assert expand_vars("${MISSING:-fallback}", env) == "fallback"
    assert expand_vars("${EMPTY:-fallback}", env) == "fallback"
    assert expand_vars("${EMPTY-fallback}", env) == ""
    assert expand_vars("${MISSING-fallback}", env) == "fallback"
    assert expand_vars("${SET:+alt}", env) == "alt"
    assert expand_vars("${EMPTY:+alt}", env) == ""
    assert expand_vars("${EMPTY+alt}", env) == "alt"
    assert expand_vars("a$$b/$SET", env) == "a$b/hello"
    assert expand_vars("${MISSING:-${SET}-x}", env) == "hello-x"
    assert expand_vars("${SET:-${MISSING:?must not fire}}", env) == "hello"
    with pytest.raises(SandboxError, match="required"):
        expand_vars("${MISSING:?must set}", env)


def test_resolve_compose_harbor_and_tb_science_patterns(tmp_path: Path):
    env_dir = tmp_path / "environment"
    (env_dir / "fabricator").mkdir(parents=True)
    (env_dir / "Dockerfile").write_text("FROM python:3.11-slim\nWORKDIR /root\n")
    (env_dir / "fabricator" / "Dockerfile").write_text(
        'FROM python:3.11-slim\nCMD ["python3", "/opt/fabricator/server.py"]\n'
    )
    (env_dir / "docker-compose.yaml").write_text(
        """\
services:
  main:
    depends_on:
      fabricator:
        condition: service_healthy
    environment:
      BASE_URL: http://fabricator:8080
  fabricator:
    build:
      context: ${CONTEXT_DIR}
      dockerfile: fabricator/Dockerfile
    init: true
    cpus: ${CPUS:-1.0}
    mem_limit: ${MEMORY:-4096m}
    volumes:
      - ${HOST_VERIFIER_LOGS_PATH}:${ENV_VERIFIER_LOGS_PATH}
    healthcheck:
      test: ["CMD", "python3", "-c", "print('ok')"]
      interval: 2s
      timeout: 3s
      retries: 15
      start_period: 2s
"""
    )

    spec = ComposeSpec(directory=str(tmp_path), build_dockerfile=True)
    resolved = resolve_compose(
        PrimeConfig(cpu=2, memory=4),
        spec,
        {"LITERAL": "a$b"},
        tmp_path,
        project_name="vf-test",
    )

    assert sorted(resolved["services"]) == ["fabricator", "main"]
    main = resolved["services"]["main"]
    assert main["build"] == {
        "context": str(env_dir.resolve()),
        "dockerfile": "Dockerfile",
    }
    assert main["environment"]["BASE_URL"] == "http://fabricator:8080"
    # Rollout env arrives verbatim without Compose `$` interpolation.
    assert main["environment"]["LITERAL"] == "a$b"
    assert main["networks"] == {"default": {}}

    fab = resolved["services"]["fabricator"]
    assert fab["init"] is True
    assert fab["cpus"] == 2.0
    assert fab["mem_limit"] == 4096 * 1024**2
    assert fab["healthcheck"] == {
        "test": ["CMD", "python3", "-c", "print('ok')"],
        "interval": 2_000_000_000,
        "timeout": 3_000_000_000,
        "retries": 15,
        "start_period": 2_000_000_000,
    }
    assert fab["volumes"] == [
        {
            "type": "volume",
            "source": "harbor-verifier-logs",
            "target": "/logs/verifier",
        }
    ]
    assert "default" in resolved["networks"]
    # Passes native validation cleanly (including `init: true`).
    native_compose.validate_native(resolved, tmp_path)


def test_resolve_compose_rejects_escape_and_unsupported(tmp_path: Path):
    env_dir = tmp_path / "environment"
    env_dir.mkdir(parents=True)
    secret = tmp_path.parent / "outside.env"
    secret.write_text("SECRET=1\n")
    (env_dir / "docker-compose.yaml").write_text(
        """\
services:
  main:
    image: python:3.11-slim
    env_file:
      - ../../outside.env
"""
    )
    with pytest.raises(SandboxError, match="env_file must be inside the task"):
        resolve_compose(
            PrimeConfig(),
            ComposeSpec(directory=str(tmp_path)),
            {},
            tmp_path,
            project_name="vf-test",
        )

    (env_dir / "docker-compose.yaml").write_text(
        """\
include:
  - other.yaml
services:
  main:
    image: python:3.11-slim
"""
    )
    with pytest.raises(SandboxError, match="include or extends"):
        resolve_compose(
            PrimeConfig(),
            ComposeSpec(directory=str(tmp_path)),
            {},
            tmp_path,
            project_name="vf-test",
        )


def test_parse_image_ref():
    assert parse_image_ref("python:3.11-slim") == (
        "registry-1.docker.io",
        "library/python",
        "3.11-slim",
    )
    assert parse_image_ref("python") == (
        "registry-1.docker.io",
        "library/python",
        "latest",
    )
    assert parse_image_ref(
        "python:3.11-slim@sha256:673719e071ecf27434fd2635bbd8d00f49f4fdd81f243143438a42ced8bedf60"
    ) == (
        "registry-1.docker.io",
        "library/python",
        "sha256:673719e071ecf27434fd2635bbd8d00f49f4fdd81f243143438a42ced8bedf60",
    )
    assert parse_image_ref(
        "public.ecr.aws/docker/library/python:3.13-slim-bookworm@sha256:01f42367"
    ) == (
        "public.ecr.aws",
        "docker/library/python",
        "sha256:01f42367",
    )
    assert parse_image_ref("ghcr.io/org/app:v1") == ("ghcr.io", "org/app", "v1")


async def test_fetch_oci_meta_bearer_and_manifest_list(monkeypatch):
    oci._OCI_META_CACHE.clear()
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if request.url.host == "auth.example.com":
            return httpx.Response(200, json={"token": "tok-123"})
        if request.headers.get("authorization") != "Bearer tok-123":
            return httpx.Response(
                401,
                headers={
                    "www-authenticate": 'Bearer realm="https://auth.example.com/token",service="reg",scope="repository:org/app:pull"'
                },
            )
        if request.url.path.endswith("/manifests/v1"):
            return httpx.Response(
                200,
                headers={"docker-content-digest": "sha256:index"},
                json={
                    "mediaType": "application/vnd.oci.image.index.v1+json",
                    "manifests": [
                        {
                            "digest": "sha256:arm64",
                            "platform": {"os": "linux", "architecture": "arm64"},
                        },
                        {
                            "digest": "sha256:amd64",
                            "platform": {"os": "linux", "architecture": "amd64"},
                        },
                    ],
                },
            )
        if request.url.path.endswith("/manifests/sha256:amd64"):
            return httpx.Response(
                200,
                headers={"docker-content-digest": "sha256:amd64"},
                json={
                    "mediaType": "application/vnd.oci.image.manifest.v1+json",
                    "config": {"digest": "sha256:cfg"},
                    "layers": [{"size": 1000}, {"size": 2500}],
                },
            )
        if request.url.path.endswith("/blobs/sha256:cfg"):
            return httpx.Response(
                200,
                json={
                    "config": {
                        "Env": ["PATH=/usr/local/bin:/usr/bin:/bin", "LANG=C.UTF-8"],
                        "Cmd": ["python3"],
                        "WorkingDir": "/srv",
                        "User": "appuser",
                        "ExposedPorts": {"8080/tcp": {}},
                        "StopSignal": "SIGINT",
                    }
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        meta = await fetch_oci_meta("registry.example.com/org/app:v1", client=client)
        # Second call hits process cache without network traffic.
        meta2 = await fetch_oci_meta("registry.example.com/org/app:v1", client=client)

    assert meta == meta2
    assert meta.cmd == ["python3"]
    assert meta.env == {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8"}
    assert meta.workdir == "/srv"
    assert meta.user == "appuser"
    assert meta.exposed_ports == frozenset({"8080/tcp"})
    assert meta.stop_signal == "SIGINT"
    assert meta.size_bytes == 3500
    assert meta.digest == "sha256:amd64"
    assert len(calls) == 5  # initial 401, token, index, amd64 manifest, config blob


async def test_resolve_dockerfile_meta_multistage_env_and_heredoc(
    tmp_path: Path, monkeypatch
):
    async def fake_fetch(ref: str, *, client=None) -> ImageMeta:
        assert ref == "public.ecr.aws/docker/library/python:3.13-slim-bookworm"
        return ImageMeta(
            cmd=["python3"],
            env={"PATH": "/usr/local/bin:/usr/bin:/bin", "PYTHON_VERSION": "3.13"},
            workdir="/",
            size_bytes=50_000_000,
            digest="sha256:base",
        )

    monkeypatch.setattr(oci, "fetch_oci_meta", fake_fetch)

    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text(
        """\
# multi-stage + heredoc + ENV expansion + multi-pair ENV
FROM denoland/deno:bin-2.9.4 AS deno
WORKDIR /ignored
CMD ["deno"]

FROM public.ecr.aws/docker/library/python:3.13-slim-bookworm
ENV PATH="/opt/venv/bin:$PATH"
ENV A=1 \\
    B="two words"
RUN <<EOF
ENV FAKE=should_not_be_parsed
CMD ["fake"]
EOF
WORKDIR /service
WORKDIR sub
USER submission
EXPOSE 8081 9000-9001/tcp
HEALTHCHECK --interval=5s --timeout=2s --retries=3 CMD ["python3", "-c", "print(1)"]
CMD ["python3", "/service/server.py"]
"""
    )

    meta = await resolve_dockerfile_meta(dockerfile)
    assert meta.workdir == "/service/sub"
    assert meta.user == "submission"
    assert meta.env["PATH"] == "/opt/venv/bin:/usr/local/bin:/usr/bin:/bin"
    assert meta.env["A"] == "1"
    assert meta.env["B"] == "two words"
    assert "FAKE" not in meta.env
    assert meta.cmd == ["python3", "/service/server.py"]
    assert meta.exposed_ports == frozenset({"8081/tcp", "9000/tcp", "9001/tcp"})
    assert meta.healthcheck == {
        "Interval": 5_000_000_000,
        "Timeout": 2_000_000_000,
        "Retries": 3,
        "Test": ["CMD", "python3", "-c", "print(1)"],
    }


def test_package_build_context_dockerignore_and_determinism(tmp_path: Path):
    env_dir = tmp_path / "environment"
    (env_dir / "assay").mkdir(parents=True)
    (env_dir / "main_data").mkdir(parents=True)
    (env_dir / "Dockerfile").write_text("FROM python:3.13-slim\n")
    (env_dir / ".dockerignore").write_text(
        "# ignore private sidecars\nassay/\n**/*.pyc\n"
    )
    (env_dir / "assay" / "secret.json").write_text('{"secret": true}\n')
    (env_dir / "main_data" / "cases.json").write_text("[]\n")
    (env_dir / "main_data" / "cache.pyc").write_bytes(b"\x00\x01")

    out1 = tmp_path / "out1.tar.gz"
    out2 = tmp_path / "out2.tar.gz"
    h1 = package_build_context(env_dir, "Dockerfile", tmp_path, out1)
    h2 = package_build_context(env_dir, "Dockerfile", tmp_path, out2)
    assert h1 == h2

    with tarfile.open(out1, "r:gz") as tar:
        names = set(tar.getnames())
    assert "Dockerfile" in names
    assert "main_data/cases.json" in names
    assert not any(n.startswith("assay") for n in names)
    assert "main_data/cache.pyc" not in names


def test_package_build_context_rejects_escaping_symlink(tmp_path: Path):
    outside = tmp_path / "outside.txt"
    outside.write_text("nope")
    task_dir = tmp_path / "task"
    env_dir = task_dir / "environment"
    env_dir.mkdir(parents=True)
    (env_dir / "Dockerfile").write_text("FROM scratch\n")
    (env_dir / "leak.txt").symlink_to(outside)

    with pytest.raises(SandboxError, match="symlink escapes task"):
        package_build_context(env_dir, "Dockerfile", task_dir, tmp_path / "out.tar.gz")


async def test_prepare_native_dockerless_end_to_end_mocked(tmp_path: Path, monkeypatch):
    """Verify prepare_native completes with zero Docker CLI calls using mocked OCI + Prime image APIs."""
    native_compose._REMOTE_IMAGE_CACHE.clear()
    env_dir = tmp_path / "environment"
    (env_dir / "broker").mkdir(parents=True)
    (env_dir / "web").mkdir(parents=True)
    (env_dir / "web" / "answer").write_text("42\n")
    (env_dir / "Dockerfile").write_text(
        "FROM python:3.11-slim\nWORKDIR /root\nENV TASK_VAR=from_df\n"
    )
    (env_dir / "broker" / "Dockerfile").write_text(
        'FROM python:3.11-slim\nWORKDIR /srv/broker\nEXPOSE 8000\nCMD ["python3", "/srv/broker/server.py"]\n'
    )
    (env_dir / "docker-compose.yaml").write_text(
        """\
services:
  main:
    depends_on:
      broker:
        condition: service_healthy
    environment:
      CLINENV_BROKER_URL: http://broker:8000
    networks: [front, back]
  broker:
    build:
      context: ./broker
    volumes:
      - ./web:/srv/web:ro
    networks: [back]
    healthcheck:
      test: ["CMD", "python3", "-c", "print('ok')"]
      interval: 2s
      retries: 5
  redis:
    image: redis:7-alpine
    networks: [front]
networks:
  front: {}
  back:
    internal: true
"""
    )

    assert not hasattr(native_compose, "cli")

    async def fake_fetch_oci(ref: str, *, client=None) -> ImageMeta:
        if "redis" in ref:
            return ImageMeta(
                entrypoint=["docker-entrypoint.sh"],
                cmd=["redis-server"],
                env={"PATH": "/usr/local/bin:/usr/bin:/bin"},
                workdir="/data",
                size_bytes=40_000_000,
                digest="sha256:redisdigest",
            )
        return ImageMeta(
            cmd=["python3"],
            env={"PATH": "/usr/local/bin:/usr/bin:/bin"},
            workdir="/",
            size_bytes=120_000_000,
            digest="sha256:pydigest",
        )

    monkeypatch.setattr(native_compose, "fetch_oci_meta", fake_fetch_oci)
    monkeypatch.setattr(oci, "fetch_oci_meta", fake_fetch_oci)

    built_requests: list[tuple[str, str]] = []

    class FakeImageClient:
        def __init__(self):
            self.client = SimpleNamespace(
                config=SimpleNamespace(team_id="team-1"),
                aclose=self._aclose,
            )

        async def _aclose(self):
            return None

        async def list(self, *, search=None, **kwargs):
            return SimpleNamespace(data=[])

        async def initiate_build(self, req):
            built_requests.append((req.image_name, req.dockerfile_path))
            return SimpleNamespace(
                build_id=f"build-{len(built_requests)}",
                upload_url=f"https://upload.example.com/{req.image_name}",
                full_image_path=f"prime/team/{req.image_name}:{req.image_tag}",
            )

        async def start_build(self, build_id):
            return {"status": "BUILDING"}

        async def get_build_status(self, build_id):
            return {"status": "COMPLETED"}

    monkeypatch.setattr(native_compose, "AsyncImageClient", FakeImageClient)

    def fake_put(url, *, content, headers, timeout):
        # Drain stream to verify readable tar.gz upload.
        data = content.read()
        assert len(data) > 0
        return SimpleNamespace(is_success=True, status_code=200)

    monkeypatch.setattr(httpx, "put", fake_put)

    services = await native_compose.prepare_native(
        PrimeConfig(cpu=2, memory=4),
        ComposeSpec(directory=str(tmp_path), build_dockerfile=True),
        {"LITERAL": "a$b"},
    )

    assert sorted(services) == ["broker", "main", "redis"]
    assert len(built_requests) == 3

    assert services["main"].config.workdir == "/root"
    assert services["main"].env["TASK_VAR"] == "from_df"
    assert services["main"].env["CLINENV_BROKER_URL"] == "http://broker:8000"
    assert services["main"].env["LITERAL"] == "a$b"
    assert services["main"].image_env["TASK_VAR"] == "from_df"
    assert "CLINENV_BROKER_URL" not in services["main"].image_env
    assert services["main"].internal is False

    assert services["broker"].config.workdir == "/srv/broker"
    assert services["broker"].argv == ["python3", "/srv/broker/server.py"]
    assert services["broker"].internal is True
    assert services["broker"].config.allow == []
    assert services["broker"].config.block == ["*"]
    assert len(services["broker"].mounts) == 1
    assert services["broker"].mounts[0].target == "/srv/web"
    assert services["broker"].mounts[0].read_only is True

    assert services["redis"].argv == ["docker-entrypoint.sh", "redis-server"]
    assert services["redis"].config.workdir == "/data"
    assert services["redis"].config.image.startswith("prime/team/vf-compose-")
    assert json.dumps(services["broker"].health)


async def test_prepare_native_rejects_unsupported_build_and_image_features(
    tmp_path: Path, monkeypatch
):
    env_dir = tmp_path / "environment"
    env_dir.mkdir(parents=True)
    (env_dir / "Dockerfile").write_text("ARG FOO=1\nFROM python:3.11-slim\n")

    for yaml_text, match in [
        (
            "services:\n  main:\n    build:\n      context: .\n      args:\n        FOO: bar\n",
            "unsupported build options",
        ),
        (
            "services:\n  main:\n    build:\n      context: .\n      target: prod\n",
            "unsupported build options",
        ),
        (
            "services:\n  main:\n    build:\n      context: .\n      no_cache: true\n",
            "unsupported build options",
        ),
        (
            "services:\n  main:\n    image: python:3.11-slim\n    depends_on: [a]\n  a:\n    image: python:3.11-slim\n    depends_on: [main]\n",
            "cyclic depends_on",
        ),
        (
            "services:\n  main:\n    image: prime/team/prebuilt:v1\n",
            "prebuilt prime/ image",
        ),
    ]:
        (env_dir / "docker-compose.yaml").write_text(yaml_text)
        with pytest.raises(SandboxError, match=match):
            await native_compose.prepare_native(
                PrimeConfig(), ComposeSpec(directory=str(tmp_path)), {}
            )

    (env_dir / "docker-compose.yaml").write_text(
        "services:\n  main:\n    build:\n      context: .\n"
    )

    async def fake_onbuild(dockerfile, *, client=None):
        return ImageMeta(cmd=["python3"], onbuild=("RUN echo hi",))

    monkeypatch.setattr(native_compose, "resolve_dockerfile_meta", fake_onbuild)
    with pytest.raises(SandboxError, match="ONBUILD"):
        await native_compose.prepare_native(
            PrimeConfig(), ComposeSpec(directory=str(tmp_path)), {}
        )


def test_compose_resolve_edge_cases(tmp_path: Path):
    env_dir = tmp_path / "environment"
    env_dir.mkdir(parents=True)
    (env_dir / ".env").write_text(
        "BASE=3.11\nTAG=\"${BASE}-slim\" # inline comment\nSINGLE='${BASE}' # literal\n"
    )
    (env_dir / "svc.env").write_text("FEATURE=enabled\nFROM_DOTENV=${BASE}\n")
    (env_dir / "docker-compose.yaml").write_text(
        """\
services:
  main:
    image: python:${TAG}
    command: null
    env_file: svc.env
    environment:
      FEATURE: null
      CONFIG_${UNSET}: "${SINGLE}"
    healthcheck:
      test: ["CMD", "true"]
      disable: "${DISABLE_HC:-false}"
    networks: {}
networks:
  default:
    internal: "${IS_INTERNAL:-false}"
"""
    )
    resolved = resolve_compose(
        PrimeConfig(),
        ComposeSpec(directory=str(tmp_path)),
        {},
        tmp_path,
        project_name="vf-edge",
    )
    main = resolved["services"]["main"]
    assert main["image"] == "python:3.11-slim"
    assert "command" not in main
    assert "FEATURE" not in main["environment"]
    assert main["environment"]["FROM_DOTENV"] == "3.11"
    assert main["environment"]["CONFIG_${UNSET}"] == "${BASE}"
    assert main["healthcheck"]["test"] == ["CMD", "true"]
    assert main["networks"] == {"default": {}}
    assert resolved["networks"]["default"]["internal"] is False

    # env_file format: raw is rejected.
    (env_dir / "docker-compose.yaml").write_text(
        "services:\n  main:\n    image: python:3.11-slim\n    env_file:\n      - path: svc.env\n        format: raw\n"
    )
    with pytest.raises(SandboxError, match="unsupported env_file"):
        resolve_compose(
            PrimeConfig(),
            ComposeSpec(directory=str(tmp_path)),
            {},
            tmp_path,
            project_name="vf-edge",
        )


async def test_dockerfile_heredoc_and_chained_stage_args(tmp_path: Path, monkeypatch):
    async def fake_fetch(ref: str, *, client=None) -> ImageMeta:
        return ImageMeta(cmd=["sh"], env={"PATH": "/usr/bin"}, workdir="/")

    monkeypatch.setattr(oci, "fetch_oci_meta", fake_fetch)

    df = tmp_path / "Dockerfile"
    df.write_text(
        """\
FROM alpine:3.20 AS base
ARG APP_USER=appuser
ENV MARKER="<<EOF"

FROM base AS final
RUN echo "1 << 2"
USER ${APP_USER:-root}
CMD ["run"]
"""
    )
    meta = await resolve_dockerfile_meta(df)
    assert meta.env["MARKER"] == "<<EOF"
    assert meta.user == "appuser"
    assert meta.cmd == ["run"]


def test_dockerignore_star_does_not_cross_dirs(tmp_path: Path):
    ctx = tmp_path / "ctx"
    (ctx / "dir" / "sub").mkdir(parents=True)
    (ctx / "Dockerfile").write_text("FROM scratch\n")
    (ctx / ".dockerignore").write_text("dir/*\n!dir/sub\n")
    (ctx / "dir" / "top.txt").write_text("skip")
    (ctx / "dir" / "sub" / "keep.txt").write_text("keep")

    out = tmp_path / "out.tar.gz"
    package_build_context(ctx, "Dockerfile", tmp_path, out)
    with tarfile.open(out, "r:gz") as tar:
        names = set(tar.getnames())
    assert "dir/top.txt" not in names
    assert "dir/sub/keep.txt" in names
