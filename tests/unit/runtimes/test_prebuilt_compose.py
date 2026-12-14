import asyncio
import hashlib
import json
import tarfile
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes import PrimeConfig, native_compose, oci
from verifiers.v1.runtimes.compose import ComposeSpec
from verifiers.v1.runtimes.native_compose import prepare_native


@pytest.fixture
def project(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail(f"Unexpected Docker or image build call: {args!r}")

    monkeypatch.setattr("verifiers.v1.runtimes.compose.cli", unexpected)
    monkeypatch.setattr(native_compose, "cli", unexpected)
    monkeypatch.setattr(native_compose, "AsyncImageClient", unexpected)
    directory = tmp_path / "environment"
    directory.mkdir()

    async def prepare(text, *, config=None, env=None, **options):
        (directory / "docker-compose.yaml").write_text(text)
        spec = ComposeSpec(str(tmp_path), **options)
        return await prepare_native(config or PrimeConfig(), spec, env or {})

    return prepare


@pytest.fixture
def image_client(project, monkeypatch, tmp_path):
    """Opt into just the remote image operations a test needs."""
    client = AsyncMock()
    client.__aenter__.return_value = client
    client.client.config.team_id = None
    client.list.return_value = SimpleNamespace(data=[])
    client.get_build_status.return_value = {"status": "COMPLETED"}
    monkeypatch.setattr(native_compose, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(native_compose, "AsyncImageClient", lambda: client)
    return client


@pytest.fixture
def alpine(monkeypatch):
    rootfs = {"Type": "layers", "Layers": ["sha256:" + "b" * 64]}
    image = oci.Image("alpine:3.20", source="alpine@sha256:" + "a" * 64, rootfs=rootfs)
    monkeypatch.setattr(native_compose, "inspect_image", AsyncMock(return_value=image))
    return image


async def test_prebuilt_project_preserves_image_defaults_and_overrides(
    tmp_path, project, monkeypatch
):
    image = oci.Image(
        "python:3.11-slim",
        {
            "Entrypoint": ["/init"],
            "Cmd": ["serve"],
            "User": "worker",
            "WorkingDir": "/srv",
            "Shell": ["bash", "-c"],
            "StopSignal": "SIGINT",
            "Env": ["KEY=image", "BASE=a=b", "DROP=default"],
            "Healthcheck": {"Test": ["CMD", "check"], "Interval": 250000000},
        },
    )
    inspect = AsyncMock(return_value=image)
    monkeypatch.setattr(native_compose, "inspect_image", inspect)
    monkeypatch.setenv("HOST_SECRET", "private")
    directory = tmp_path / "environment"
    (directory / ".env").write_text("TAG=3.11-slim\nNETWORK=back\n")
    (directory / "vars").write_text(
        "KEY=file\nFROM_FILE='literal$TAG'\nEXPANDED=$TAG\n"
    )
    (directory / "payload").write_text("hello")
    services = await project(
        """
services:
  main:
    depends_on: {api: {condition: service_healthy}}
    volumes: [./payload:/data:ro]
    networks: [front]
    environment: {KEY: main, TEST: $TEST_DIR}
    user: root
    entrypoint: []
    command: 'echo "two words"'
    healthcheck: {disable: true}
  api:
    image: python:$TAG
    env_file: [vars, {path: missing, required: false}]
    environment: [KEY=api, DROP, HOST_SECRET]
    healthcheck: {timeout: 1m2.5s, start_period: 1h, retries: 8}
    networks:
      back: {aliases: [web]}
    mem_limit: 4G
    shm_size: 64m
    storage_opt: {size: 10GB}
networks:
  back: {internal: true}
  front:
""",
        config=PrimeConfig(workdir="/workspace"),
        env={"KEY": "$literal"},
    )
    inspect.assert_awaited_once()
    main, api = services["main"], services["api"]
    assert main.config.image == api.config.image == image.ref
    assert main.argv == ["echo", "two words"] and main.user == "root"
    assert main.config.workdir == "/workspace"
    assert main.health["Test"] == ["NONE"]
    assert main.env["KEY"] == "$literal" and main.env["TEST"] == "/tests"
    assert (
        main.image_env
        == api.image_env
        == {"BASE": "a=b", "KEY": "image", "DROP": "default"}
    )
    assert main.mounts[0].read_only
    with tarfile.open(fileobj=BytesIO(main.mounts[0].archive)) as archive:
        assert archive.extractfile("file").read() == b"hello"
    assert api.argv == ["/init", "serve"]
    assert api.user == "worker" and api.shell == ["bash", "-c"]
    assert api.stop_signal == "SIGINT" and api.config.workdir == "/srv"
    assert api.env == {
        "BASE": "a=b",
        "KEY": "api",
        "FROM_FILE": "literal$TAG",
        "EXPANDED": "3.11-slim",
    }
    assert api.internal and api.config.allow == [] and api.config.block == ["*"]
    assert api.health == {
        "Test": ["CMD", "check"],
        "Interval": 250000000,
        "Timeout": 62500000000,
        "StartPeriod": 3600000000000,
        "Retries": 8,
    }
    assert api.config.memory == 4 and api.config.disk == 10
    assert api.definition["shm_size"] == 64 * 1024**2


async def test_prime_images_and_explicit_override(tmp_path, project):
    (tmp_path / "environment" / "Dockerfile").write_text("FROM local")
    services = await project(
        """
services:
  main: {build: ., pull_policy: build}
  worker:
    image: prime/my-team/worker:stable
    command: [run]
    network_mode: service:main
    expose: [8123]
  monitor:
    image: prime/my-team/monitor:stable
    command: [watch]
    network_mode: service:worker
    expose: [8124]
""",
        image_override=True,
        build_dockerfile=True,
        config=PrimeConfig(image="prime/team/prebuilt:1"),
    )
    assert services["main"].config.image == "prime/team/prebuilt:1"
    assert services["main"].argv[:2] == ["sh", "-c"]
    assert services["main"].localhost_forwards == {8123: "worker", 8124: "monitor"}
    assert services["monitor"].localhost_forwards == {8123: "worker"}
    assert services["monitor"].definition["networks"] == {"default": {}}


async def test_mixed_builds_only_send_required_services_to_docker(
    project, monkeypatch, image_client
):
    image = oci.Image(
        "local", {"Cmd": ["run"]}, rootfs={"Layers": ["a"]}, container="id"
    )
    build = AsyncMock(return_value={"custom": image, "forced": image})
    upload = AsyncMock(return_value="prime/team/built:v1")
    monkeypatch.setattr(native_compose, "_build_images", build)
    monkeypatch.setattr(native_compose, "_import_image", upload)
    services = await project("""
services:
  main: {image: prime/team/existing:v1, build: .}
  custom: {build: {context: ./custom, args: [HOST_SECRET, FLAG=1]}}
  forced: {image: other, build: ., pull_policy: build}
""")
    builds = build.await_args.args[1]
    assert builds.keys() == {"custom", "forced"}
    assert builds["custom"]["args"] == {"FLAG": "1"}
    upload.assert_awaited_once()
    assert services["main"].config.image == "prime/team/existing:v1"
    assert (
        services["custom"].config.image
        == services["forced"].config.image
        == "prime/team/built:v1"
    )


async def test_implicit_build_requires_docker(tmp_path, project, monkeypatch):
    (tmp_path / "environment" / "Dockerfile").write_text("FROM local")
    monkeypatch.setattr(
        "verifiers.v1.runtimes.compose.cli", AsyncMock(side_effect=FileNotFoundError)
    )
    with pytest.raises(
        SandboxError, match="Docker Compose v2 is required to build: main"
    ):
        await project("services: {main: {}}", build_dockerfile=True)


@pytest.mark.parametrize(
    "body, message",
    [
        ("main: {depends_on: [main]}", "Cyclic"),
        ("main: {env_file: ../../outside}", "inside the task"),
        ("main: {env_file: shortcut}", "inside the task"),
        ("main: {volumes: ['./shortcut:/data:ro']}", "only task files"),
        ("main: {storage_opt: {size: 2bit}}", "Invalid Compose size"),
        ("main: {volumes: ['../../outside:/outside']}", "only task files"),
        ("main: {privileged: true}", "privileged"),
        ("main: {network_mode: host}", "network_mode"),
        ("main: {volumes: ['./files:/']}", "invalid mount"),
        ("main: {networks: [missing]}", "project networks"),
        ("main: {depends_on: [missing]}", "dependency"),
        ("main: {build: {context: ., dockerfile: ../../outside}}", "inside the task"),
        ("main: {volumes: ['.://.vf-compose']}", "invalid mount"),
    ],
)
async def test_rejects_before_registry_lookup(
    project, tmp_path, monkeypatch, body, message
):
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid Compose projects must not fetch images")

    (tmp_path / "environment" / "shortcut").symlink_to(tmp_path.parent / "outside")
    monkeypatch.setattr(native_compose, "inspect_image", unexpected)
    with pytest.raises(SandboxError, match=message):
        await project(f"services:\n  {body}")


async def test_registry_linux_amd64_only_and_digest_verification():
    def digest(body):
        return "sha256:" + hashlib.sha256(body).hexdigest()

    blob = json.dumps(
        {"architecture": "amd64", "os": "linux", "config": {"Cmd": ["app"]}}
    ).encode()
    manifest = json.dumps(
        {"config": {"digest": digest(blob)}, "layers": [{"size": 123}]}
    ).encode()

    def platform(arch, key):
        return {"digest": key, "platform": {"os": "linux", "architecture": arch}}

    manifests = [platform("arm64", "unused"), platform("amd64", digest(manifest))]
    index = json.dumps({"manifests": manifests}).encode()

    def handler(request):
        if request.url.host == "auth.docker.io":
            assert request.url.params["scope"] == "repository:library/demo:pull"
            return httpx.Response(200, json={"token": "mock"})
        assert request.url.host == "registry-1.docker.io"
        if "authorization" not in request.headers:
            return httpx.Response(
                401,
                headers={
                    "www-authenticate": 'Bearer realm="https://auth.docker.io/token",service="registry.docker.io"'
                },
            )
        assert request.headers["authorization"] == "Bearer mock"
        content = {
            "manifests/latest": index,
            "manifests/" + digest(manifest): manifest,
            "blobs/" + digest(blob): blob,
        }.get(request.url.path.removeprefix("/v2/library/demo/"), b"corrupt")
        return httpx.Response(200, content=content)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        image = await oci._fetch(client, "demo")
        assert image == oci.Image("demo:latest", {"Cmd": ["app"]}, 123)
        with pytest.raises(SandboxError, match="digest mismatch"):
            await oci._fetch(client, "demo@sha256:" + "a" * 64)


async def test_pinned_transfer_is_shared(project, monkeypatch, image_client):
    source = "quay.io/team/tool@sha256:" + "a" * 64
    monkeypatch.setattr(
        native_compose,
        "inspect_image",
        AsyncMock(return_value=oci.Image(source, {"Cmd": ["run"]}, source=source)),
    )
    transfer = image_client.transfer_image
    transfer.return_value = SimpleNamespace(
        build_id="build", full_image_path="prime/team/tool:v1"
    )
    services = await project(
        f"services:\n  main: {{image: {source}}}\n  side: {{image: {source}}}"
    )
    transfer.assert_awaited_once()
    assert transfer.await_args.args == (source,)
    assert (
        services["main"].config.image
        == services["side"].config.image
        == "prime/team/tool:v1"
    )


async def test_unavailable_registry_never_triggers_a_build(project, monkeypatch):
    inspect = AsyncMock(side_effect=SandboxError("HTTP 401"))
    monkeypatch.setattr(native_compose, "inspect_image", inspect)
    with pytest.raises(SandboxError, match="401"):
        await project("services: {main: {image: private, build: .}}")
    inspect.side_effect = oci.ImageNotFound("missing")
    with pytest.raises(oci.ImageNotFound):
        await project(
            "services: {main: {image: private, build: ., pull_policy: never}}"
        )
    build = AsyncMock(return_value={"main": oci.Image("built")})
    monkeypatch.setattr(native_compose, "_build_images", build)
    await project("services: {main: {image: missing, build: .}}")
    assert set(build.await_args.args[1]) == {"main"}


async def test_false_is_not_uid_zero(project):
    with pytest.raises(SandboxError, match="named user"):
        await project("services: {main: {image: prime/team/demo:1, user: false}}")


async def test_vm_references_skip_the_registry(project, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Prebuilt Prime VMs need neither a registry nor local staging")

    monkeypatch.setattr(oci, "_fetch", unexpected)
    monkeypatch.setattr("tempfile.TemporaryDirectory", unexpected)
    services = await project("""
services:
  main: {image: prime/team/prebuilt:1, user: 0}
  tool: {image: org/tool:sha256-0123456789abcdef, command: [serve]}
""")
    assert services["main"].user == "root"
    assert services["tool"].argv == ["serve"]


async def test_alpine_uses_existing_vm_cache_without_docker(
    project, image_client, alpine
):
    key = json.dumps([alpine.rootfs, "/"], sort_keys=True).encode()
    name = "vf-compose-" + hashlib.sha256(key).hexdigest()
    cached = SimpleNamespace(
        image_name=name,
        image_tag="v4",
        artifact_type="VM_SANDBOX",
        display_ref="prime/team/alpine:v4",
        status="COMPLETED",
    )
    image_client.list.return_value = SimpleNamespace(data=[cached])
    services = await project("services: {main: {image: alpine:3.20}}")
    image_client.list.assert_awaited_once_with(search=f"{name}:v4", platform=False)
    image_client.initiate_build.assert_not_called()
    assert services["main"].config.image == cached.display_ref


async def test_registry_caches_defaults_without_service_overrides(monkeypatch):
    monkeypatch.setattr(oci, "_cache", {})

    async def delayed(client, ref):
        await asyncio.sleep(0)
        return oci.Image("demo:latest")

    fetch = AsyncMock(side_effect=delayed)
    monkeypatch.setattr(oci, "_fetch", fetch)
    await asyncio.gather(*(oci.inspect_image("demo") for _ in range(12)))
    await oci.inspect_image("demo")
    fetch.assert_awaited_once()
    await oci.inspect_image("demo", refresh=True)
    assert fetch.await_count == 2


async def test_override_skips_required_build_args(project):
    services = await project(
        """
services:
  main:
    build:
      args: {TOKEN: "${TOKEN:?missing}"}
    image: "${UNUSED:?missing}"
""",
        image_override=True,
        config=PrimeConfig(image="prime/team/task:v2"),
    )
    assert services["main"].config.image == "prime/team/task:v2"


async def test_cold_alpine_uploads_only_a_pinned_dockerfile(
    project, image_client, alpine, monkeypatch
):
    image_client.initiate_build.return_value = SimpleNamespace(
        build_id="job",
        upload_url="https://example.invalid/upload",
        full_image_path="prime/team/base:v4",
    )

    def upload(url, *, content, **kwargs):
        with tarfile.open(fileobj=content, mode="r:gz") as archive:
            assert archive.getnames() == ["Dockerfile"]
            dockerfile = archive.extractfile("Dockerfile").read().decode()
            assert dockerfile.startswith(f"FROM {alpine.source}\n")
            assert "apk add --no-cache bash" in dockerfile
        return httpx.Response(200)

    monkeypatch.setattr(native_compose.httpx, "put", upload)
    services = await project("services: {main: {image: alpine:3.20}}")
    assert services["main"].config.image == "prime/team/base:v4"
    image_client.start_build.assert_awaited_once_with("job")
