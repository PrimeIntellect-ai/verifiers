# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["nemo-gym==0.4.0"]
#
# [[tool.uv.dependency-metadata]]
# name = "nemo-gym"
# version = "0.4.0"
# requires-python = ">=3.12"
# requires-dist = [
#     "aiohttp>=3.14.1",
#     "fastapi",
#     "gprof2dot",
#     "hydra-core",
#     "itsdangerous",
#     "mcp>=1.27,<2",
#     "meteorjson[orjson]>=3.13.0,<4",  # NeMo's server_utils imports orjson.
#     "omegaconf",
#     "openai>=2.9",
#     "pandas",
#     "pydantic",
#     "pydot",
#     "ray>=2.55.1",
#     "requests",
#     "rich",
#     "typing-extensions",
#     "uvicorn",
#     "wandb",
#     "yappi",
# ]
# ///
"""Serve one resource-server class from the published NeMo Gym package."""

import os
import socket
from importlib import import_module
from pathlib import Path

import uvicorn
from nemo_gym.config_types import BaseServerConfig
from nemo_gym.server_utils import ServerClient
from omegaconf import OmegaConf

# Managed Gym servers share the evaluator host and never need a routable bind.
HOST = "127.0.0.1"


def main() -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.bind((HOST, 0))
    port = sock.getsockname()[1]

    module_name, class_name = os.environ["NEMO_GYM_RESOURCE_SERVER"].split(":", 1)
    server_class = getattr(import_module(module_name), class_name)
    config_class = server_class.model_fields["config"].annotation
    name = module_name.rsplit(".", 2)[-2] if "." in module_name else module_name
    server = server_class(
        config=config_class(name=name, host=HOST, port=port, entrypoint="app.py"),
        server_client=ServerClient(
            head_server_config=BaseServerConfig(host=HOST, port=11000),
            global_config_dict=OmegaConf.create({}),
        ),
    )
    app = server.setup_webserver()
    server.setup_liveness(app)
    server.setup_exception_middleware(app)
    Path("nemo_gym.port").write_text(str(port), encoding="ascii")
    uvicorn.Server(uvicorn.Config(app, host=HOST, port=port)).run(sockets=[sock])


if __name__ == "__main__":
    main()
