"""Sidecar wiring for running an air-gapped `autoworld` HTTPS replay proxy beside `main`."""

from __future__ import annotations

import shlex
from collections.abc import Mapping
from typing import TYPE_CHECKING

from pydantic import Field
from pydantic_config import BaseConfig

from verifiers.v1.configs.runtime import PrimeConfig

if TYPE_CHECKING:
    from verifiers.v1.runtimes.deployment import ServicesSpec


class AutoworldSidecarConfig(BaseConfig):
    """Configuration for a native Prime `ServicesSpec` sidecar running `autoworld proxy`.

    Places the replay proxy on an ``internal`` service VM (zero internet egress from
    startup onward) sharing a private LAN network with ``main``, so browsers, ``curl``,
    and HTTP clients inside ``main`` replay captured sites and ``search.autoworld.local``
    with zero route to the live internet.
    """

    service_name: str = Field("autoworld", min_length=1)
    image: str = "primeintellect/autoworld:latest"
    port: int = Field(8080, ge=1, le=65535)
    world_dir: str = "/data/autoworld"
    ca_dir: str = "/etc/autoworld/ca"
    ca_cert_filename: str = "mitmproxy-ca-cert.pem"
    as_of: str | None = None
    offline_web_url: str | None = None
    """Optional `offline-web serve` base URL used to back `search.autoworld.local`."""
    cpu: float = Field(2.0, gt=0)
    memory: float = Field(4.0, gt=0)
    disk: float = Field(20.0, gt=0)
    network_name: str = "offline_web"

    @property
    def ca_cert_path(self) -> str:
        return f"{self.ca_dir.rstrip('/')}/{self.ca_cert_filename}"

    def build_services_spec(
        self,
        *,
        extra_services: Mapping[str, PrimeConfig] | None = None,
        extra_internal: set[str] | frozenset[str] = frozenset(),
    ) -> ServicesSpec:
        """Build a `ServicesSpec` with `autoworld` isolated as an internal (no-egress) service."""
        from verifiers.v1.runtimes.deployment import ServicesSpec

        if self.service_name == "main":
            raise ValueError("autoworld service_name cannot be 'main'")
        sidecar_cfg = PrimeConfig(
            image=self.image,
            cpu=self.cpu,
            memory=self.memory,
            disk=self.disk,
            allow=[],
        )
        services: dict[str, PrimeConfig] = {self.service_name: sidecar_cfg}
        if extra_services:
            for name, cfg in extra_services.items():
                if name == self.service_name:
                    raise ValueError(f"duplicate service name {name!r}")
                services[name] = cfg
        return ServicesSpec(
            services=services,
            networks={
                self.network_name: [
                    "main",
                    self.service_name,
                    *(extra_services or ()),
                ]
            },
            internal={self.service_name, *extra_internal},
        )

    def proxy_start_command(self) -> str:
        """Shell command to launch `autoworld proxy` inside the sidecar VM."""
        parts = [
            "autoworld",
            "proxy",
            "--root",
            self.world_dir,
            "--host",
            "0.0.0.0",
            "--port",
            str(self.port),
            "--ca-dir",
            self.ca_dir,
        ]
        if self.as_of:
            parts += ["--as-of", self.as_of]
        cmd = shlex.join(parts)
        if self.offline_web_url:
            return f"OFFLINE_WEB_URL={shlex.quote(self.offline_web_url)} {cmd}"
        return cmd

    def client_env(
        self,
        hosts: Mapping[str, str],
        *,
        ca_cert_path: str | None = None,
        no_proxy: str = "localhost,127.0.0.1",
    ) -> dict[str, str]:
        """Environment variables for `main` so browsers/curl/httpx route via `autoworld`.

        Because `main` and the `autoworld` sidecar run on separate VMs, the sidecar's
        `self.ca_cert_path` is not automatically present inside `main`. Pass
        `ca_cert_path` (the path inside `main` after copying or mounting the CA
        certificate there) to also set `SSL_CERT_FILE`, `REQUESTS_CA_BUNDLE`, and
        `NODE_EXTRA_CA_CERTS`.
        """
        host = hosts.get(self.service_name)
        if not host:
            raise KeyError(
                f"deployment.hosts does not contain service {self.service_name!r}"
            )
        proxy_url = f"http://{host}:{self.port}"
        env = {
            "HTTP_PROXY": proxy_url,
            "HTTPS_PROXY": proxy_url,
            "http_proxy": proxy_url,
            "https_proxy": proxy_url,
            "NO_PROXY": no_proxy,
            "no_proxy": no_proxy,
        }
        if ca_cert_path:
            env["SSL_CERT_FILE"] = ca_cert_path
            env["REQUESTS_CA_BUNDLE"] = ca_cert_path
            env["NODE_EXTRA_CA_CERTS"] = ca_cert_path
        return env
