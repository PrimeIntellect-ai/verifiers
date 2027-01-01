from typing import TYPE_CHECKING, Any

from verifiers.v1.clients.client import (
    Client,
    ModelContext,
    ModelRoute,
    RouteRejected,
    resolve_client,
)
from verifiers.v1.clients.eval import EvalClient
from verifiers.v1.configs.client import (
    BaseClientConfig,
    ClientConfig,
    EvalClientConfig,
    TrainClientConfig,
)

if TYPE_CHECKING:
    from verifiers.v1.clients.train import TrainClient as TrainClient

__all__ = [
    "BaseClientConfig",
    "Client",
    "ClientConfig",
    "EvalClient",
    "EvalClientConfig",
    "ModelContext",
    "ModelRoute",
    "RouteRejected",
    "TrainClient",
    "TrainClientConfig",
    "resolve_client",
]


def __getattr__(name: str) -> Any:
    if name == "TrainClient":
        from verifiers.v1.clients.train import TrainClient

        globals()[name] = TrainClient
        return TrainClient
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
