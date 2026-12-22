"""The verifiers v1 API, imported as `import verifiers.v1 as vf`.

Resolve names on first access (PEP 562) so validating config doesn't load the runtime.
"""

import importlib
import logging as _logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pydantic_config import BaseConfig as BaseConfig

    from verifiers.v1.acp import ACPConfig as ACPConfig
    from verifiers.v1.acp import ACPHarness as ACPHarness
    from verifiers.v1.acp import ACPTurn as ACPTurn
    from verifiers.v1.agent import Agent as Agent
    from verifiers.v1.agent import AgentRun as AgentRun
    from verifiers.v1.agent import Agents as Agents
    from verifiers.v1.agent import Interaction as Interaction
    from verifiers.v1.agent import Segment as Segment
    from verifiers.v1.agent import make_agent as make_agent
    from verifiers.v1.clients import Client as Client
    from verifiers.v1.clients import ModelContext as ModelContext
    from verifiers.v1.clients import ModelRoute as ModelRoute
    from verifiers.v1.clients import RouteRejected as RouteRejected
    from verifiers.v1.clients import resolve_client as resolve_client
    from verifiers.v1.configs.agent import AgentConfig as AgentConfig
    from verifiers.v1.configs.cli.env import (
        narrowed_env_annotation as narrowed_env_annotation,
    )
    from verifiers.v1.configs.cli.env import resolve_env_field as resolve_env_field
    from verifiers.v1.configs.client import BaseClientConfig as BaseClientConfig
    from verifiers.v1.configs.client import ClientConfig as ClientConfig
    from verifiers.v1.configs.client import EvalClientConfig as EvalClientConfig
    from verifiers.v1.configs.client import TrainClientConfig as TrainClientConfig
    from verifiers.v1.configs.deployment import DeploymentConfig as DeploymentConfig
    from verifiers.v1.configs.env import EnvConfig as EnvConfig
    from verifiers.v1.configs.env import SharedEnvConfig as SharedEnvConfig
    from verifiers.v1.configs.env import SingleAgentEnvConfig as SingleAgentEnvConfig
    from verifiers.v1.configs.env import default_agent_harness as default_agent_harness
    from verifiers.v1.configs.harness import ID as ID
    from verifiers.v1.configs.harness import HarnessConfig as HarnessConfig
    from verifiers.v1.configs.judge import JudgeConfig as JudgeConfig
    from verifiers.v1.configs.judge import Judges as Judges
    from verifiers.v1.configs.retries import RetryConfig as RetryConfig
    from verifiers.v1.configs.retries import RetryRule as RetryRule
    from verifiers.v1.configs.runtime import BindMount as BindMount
    from verifiers.v1.configs.runtime import CustomRuntimeConfig as CustomRuntimeConfig
    from verifiers.v1.configs.runtime import DockerConfig as DockerConfig
    from verifiers.v1.configs.runtime import NetworkPolicyConfig as NetworkPolicyConfig
    from verifiers.v1.configs.runtime import PrimeConfig as PrimeConfig
    from verifiers.v1.configs.runtime import PrimeVolume as PrimeVolume
    from verifiers.v1.configs.runtime import RuntimeConfig as RuntimeConfig
    from verifiers.v1.configs.runtime import SubprocessConfig as SubprocessConfig
    from verifiers.v1.configs.sampling import SamplingConfig as SamplingConfig
    from verifiers.v1.configs.scoring import ScoringConfig as ScoringConfig
    from verifiers.v1.configs.scoring import ScoringJudgeConfig as ScoringJudgeConfig
    from verifiers.v1.configs.select import SelectCLIConfig as SelectCLIConfig
    from verifiers.v1.configs.select import SelectConfig as SelectConfig
    from verifiers.v1.configs.select import TaskMatchConfig as TaskMatchConfig
    from verifiers.v1.configs.task import (
        DecoratedFunctionConfig as DecoratedFunctionConfig,
    )
    from verifiers.v1.configs.task import RewardFunctionConfig as RewardFunctionConfig
    from verifiers.v1.configs.task import StopFunctionConfig as StopFunctionConfig
    from verifiers.v1.configs.task import TaskConfig as TaskConfig
    from verifiers.v1.configs.taskset import SharedTasksetConfig as SharedTasksetConfig
    from verifiers.v1.configs.taskset import TasksetConfig as TasksetConfig
    from verifiers.v1.env import Env as Env
    from verifiers.v1.envs.single_agent import SingleAgentEnv as SingleAgentEnv
    from verifiers.v1.episode import EnvInfo as EnvInfo
    from verifiers.v1.episode import Episode as Episode
    from verifiers.v1.episode import GroupInfo as GroupInfo
    from verifiers.v1.episode import WireEpisode as WireEpisode
    from verifiers.v1.errors import EnvError as EnvError
    from verifiers.v1.errors import HarnessError as HarnessError
    from verifiers.v1.errors import InterceptionError as InterceptionError
    from verifiers.v1.errors import ProviderError as ProviderError
    from verifiers.v1.errors import RelayError as RelayError
    from verifiers.v1.errors import RolloutError as RolloutError
    from verifiers.v1.errors import SandboxError as SandboxError
    from verifiers.v1.errors import TaskError as TaskError
    from verifiers.v1.errors import ToolsetError as ToolsetError
    from verifiers.v1.errors import TunnelError as TunnelError
    from verifiers.v1.grading import grade_submission as grade_submission
    from verifiers.v1.graph import MessageNode as MessageNode
    from verifiers.v1.harness import ExecutionEnv as ExecutionEnv
    from verifiers.v1.harness import Harness as Harness
    from verifiers.v1.harness import HarnessSession as HarnessSession
    from verifiers.v1.harness import RemoteToolHandler as RemoteToolHandler
    from verifiers.v1.judge import Judge as Judge
    from verifiers.v1.judge import JudgeResponse as JudgeResponse
    from verifiers.v1.judge import JudgeView as JudgeView
    from verifiers.v1.judges import Criterion as Criterion
    from verifiers.v1.judges import DecisionJudge as DecisionJudge
    from verifiers.v1.judges import DecisionJudgeConfig as DecisionJudgeConfig
    from verifiers.v1.judges import ReferenceJudge as ReferenceJudge
    from verifiers.v1.judges import ReferenceJudgeConfig as ReferenceJudgeConfig
    from verifiers.v1.judges import RubricJudge as RubricJudge
    from verifiers.v1.judges import RubricJudgeConfig as RubricJudgeConfig
    from verifiers.v1.mcp import MCPEndpoint as MCPEndpoint
    from verifiers.v1.mcp import SharedToolsetConfig as SharedToolsetConfig
    from verifiers.v1.mcp import Toolset as Toolset
    from verifiers.v1.mcp import ToolsetConfig as ToolsetConfig
    from verifiers.v1.mcp import ToolsetTimeoutConfig as ToolsetTimeoutConfig
    from verifiers.v1.runtimes import ProgramResult as ProgramResult
    from verifiers.v1.runtimes import Runtime as Runtime
    from verifiers.v1.runtimes import RuntimeInfo as RuntimeInfo
    from verifiers.v1.runtimes import RuntimeProcess as RuntimeProcess
    from verifiers.v1.runtimes import Snapshot as Snapshot
    from verifiers.v1.runtimes.compose import ComposeSpec as ComposeSpec
    from verifiers.v1.runtimes.deployment import Deployment as Deployment
    from verifiers.v1.runtimes.deployment import HarnessSpec as HarnessSpec
    from verifiers.v1.runtimes.deployment import ServicesSpec as ServicesSpec
    from verifiers.v1.runtimes.execution import (
        ExecutionConnection as ExecutionConnection,
    )
    from verifiers.v1.semantic import (
        ACP_SEMANTIC_EDGES_METADATA_KEY as ACP_SEMANTIC_EDGES_METADATA_KEY,
    )
    from verifiers.v1.semantic import ACPInfo as ACPInfo
    from verifiers.v1.semantic import ParentLink as ParentLink
    from verifiers.v1.semantic import SemanticEdge as SemanticEdge
    from verifiers.v1.semantic import SemanticEdgeSet as SemanticEdgeSet
    from verifiers.v1.state import State as State
    from verifiers.v1.state import StateT as StateT
    from verifiers.v1.submission import run_submission as run_submission
    from verifiers.v1.task import Task as Task
    from verifiers.v1.task import TaskData as TaskData
    from verifiers.v1.task import TaskResources as TaskResources
    from verifiers.v1.task import TaskTimeout as TaskTimeout
    from verifiers.v1.task import WireTaskData as WireTaskData
    from verifiers.v1.taskset import Taskset as Taskset
    from verifiers.v1.trace import TRACE_VERSION as TRACE_VERSION
    from verifiers.v1.trace import AgentInfo as AgentInfo
    from verifiers.v1.trace import AgentSpan as AgentSpan
    from verifiers.v1.trace import Branch as Branch
    from verifiers.v1.trace import Checkpoint as Checkpoint
    from verifiers.v1.trace import Error as Error
    from verifiers.v1.trace import EvalRunInfo as EvalRunInfo
    from verifiers.v1.trace import EvalWorkInfo as EvalWorkInfo
    from verifiers.v1.trace import InterceptRecord as InterceptRecord
    from verifiers.v1.trace import ModelCall as ModelCall
    from verifiers.v1.trace import PolicyEvent as PolicyEvent
    from verifiers.v1.trace import PolicySpan as PolicySpan
    from verifiers.v1.trace import Reward as Reward
    from verifiers.v1.trace import RunInfo as RunInfo
    from verifiers.v1.trace import TimeSpan as TimeSpan
    from verifiers.v1.trace import TimeSplit as TimeSplit
    from verifiers.v1.trace import Timing as Timing
    from verifiers.v1.trace import Trace as Trace
    from verifiers.v1.trace import TraceTask as TraceTask
    from verifiers.v1.trace import TrainRunInfo as TrainRunInfo
    from verifiers.v1.trace import TrainWorkInfo as TrainWorkInfo
    from verifiers.v1.trace import VersionInfo as VersionInfo
    from verifiers.v1.trace import WireTrace as WireTrace
    from verifiers.v1.trace import WorkInfo as WorkInfo
    from verifiers.v1.types import AssistantMessage as AssistantMessage
    from verifiers.v1.types import ContentPart as ContentPart
    from verifiers.v1.types import ImageUrlContentPart as ImageUrlContentPart
    from verifiers.v1.types import ImageUrlSource as ImageUrlSource
    from verifiers.v1.types import Message as Message
    from verifiers.v1.types import MessageContent as MessageContent
    from verifiers.v1.types import Messages as Messages
    from verifiers.v1.types import Request as Request
    from verifiers.v1.types import Response as Response
    from verifiers.v1.types import SamplerSupport as SamplerSupport
    from verifiers.v1.types import SystemMessage as SystemMessage
    from verifiers.v1.types import TextContentPart as TextContentPart
    from verifiers.v1.types import Tool as Tool
    from verifiers.v1.types import ToolCall as ToolCall
    from verifiers.v1.types import ToolMessage as ToolMessage
    from verifiers.v1.types import TurnTokens as TurnTokens
    from verifiers.v1.types import Usage as Usage
    from verifiers.v1.types import UserMessage as UserMessage
    from verifiers.v1.utils.artifacts import ARTIFACTS_DIR as ARTIFACTS_DIR
    from verifiers.v1.utils.artifacts import Artifact as Artifact
    from verifiers.v1.utils.artifacts import collect as collect
    from verifiers.v1.utils.artifacts import restore as restore
    from verifiers.v1.utils.decorators import intercept as intercept
    from verifiers.v1.utils.decorators import metric as metric
    from verifiers.v1.utils.decorators import reward as reward
    from verifiers.v1.utils.decorators import stop as stop
    from verifiers.v1.utils.decorators import tool as tool
    from verifiers.v1.utils.generic import merge_defaults as merge_defaults
    from verifiers.v1.utils.git import PATCH_CAP_BYTES as PATCH_CAP_BYTES
    from verifiers.v1.utils.git import capture_patch as capture_patch
    from verifiers.v1.utils.git import resolve_head as resolve_head
    from verifiers.v1.utils.loaders import default_harness_id as default_harness_id
    from verifiers.v1.utils.loaders import env_config_type as env_config_type
    from verifiers.v1.utils.loaders import environment_class as environment_class
    from verifiers.v1.utils.loaders import harness_config_type as harness_config_type
    from verifiers.v1.utils.loaders import import_environment as import_environment
    from verifiers.v1.utils.loaders import import_harness as import_harness
    from verifiers.v1.utils.loaders import import_judge as import_judge
    from verifiers.v1.utils.loaders import import_taskset as import_taskset
    from verifiers.v1.utils.loaders import judge_config_type as judge_config_type
    from verifiers.v1.utils.loaders import load_environment as load_environment
    from verifiers.v1.utils.loaders import load_harness as load_harness
    from verifiers.v1.utils.loaders import load_judge as load_judge
    from verifiers.v1.utils.loaders import load_taskset as load_taskset
    from verifiers.v1.utils.loaders import resolve_env_config as resolve_env_config
    from verifiers.v1.utils.loaders import task_type as task_type
    from verifiers.v1.utils.loaders import taskset_config_type as taskset_config_type
    from verifiers.v1.utils.score import (
        compare_stdout_results as compare_stdout_results,
    )
    from verifiers.v1.utils.score import extract_boxed_answer as extract_boxed_answer
    from verifiers.v1.utils.score import parse_judge_choice as parse_judge_choice
    from verifiers.v1.utils.score import parse_pytest_outcomes as parse_pytest_outcomes
    from verifiers.v1.utils.score import (
        read_answer_file_or_last_reply as read_answer_file_or_last_reply,
    )
    from verifiers.v1.utils.score import (
        verify_boxed_math_answer as verify_boxed_math_answer,
    )


# Public names grouped by the module that owns them. The API tests compare this
# registry with the re-exports above without importing the runtime at startup.
_EXPORTS = {
    "pydantic_config": "BaseConfig",
    "verifiers.v1.acp": "ACPConfig ACPHarness ACPTurn",
    "verifiers.v1.agent": "Agent AgentRun Agents Interaction Segment make_agent",
    "verifiers.v1.clients": "Client ModelContext ModelRoute RouteRejected resolve_client",
    "verifiers.v1.configs.agent": "AgentConfig",
    "verifiers.v1.configs.cli.env": "narrowed_env_annotation resolve_env_field",
    "verifiers.v1.configs.client": "BaseClientConfig ClientConfig EvalClientConfig TrainClientConfig",
    "verifiers.v1.configs.deployment": "DeploymentConfig",
    "verifiers.v1.configs.env": "EnvConfig SharedEnvConfig SingleAgentEnvConfig default_agent_harness",
    "verifiers.v1.configs.harness": "ID HarnessConfig",
    "verifiers.v1.configs.judge": "JudgeConfig Judges",
    "verifiers.v1.configs.retries": "RetryConfig RetryRule",
    "verifiers.v1.configs.runtime": (
        "BindMount CustomRuntimeConfig DockerConfig NetworkPolicyConfig "
        "PrimeConfig PrimeVolume RuntimeConfig SubprocessConfig"
    ),
    "verifiers.v1.configs.sampling": "SamplingConfig",
    "verifiers.v1.configs.scoring": "ScoringConfig ScoringJudgeConfig",
    "verifiers.v1.configs.select": "SelectCLIConfig SelectConfig TaskMatchConfig",
    "verifiers.v1.configs.task": (
        "DecoratedFunctionConfig RewardFunctionConfig StopFunctionConfig TaskConfig"
    ),
    "verifiers.v1.configs.taskset": "SharedTasksetConfig TasksetConfig",
    "verifiers.v1.env": "Env",
    "verifiers.v1.envs.single_agent": "SingleAgentEnv",
    "verifiers.v1.episode": "EnvInfo Episode GroupInfo WireEpisode",
    "verifiers.v1.errors": (
        "EnvError HarnessError InterceptionError ProviderError RelayError "
        "RolloutError SandboxError TaskError ToolsetError TunnelError"
    ),
    "verifiers.v1.grading": "grade_submission",
    "verifiers.v1.graph": "MessageNode",
    "verifiers.v1.harness": "ExecutionEnv Harness HarnessSession RemoteToolHandler",
    "verifiers.v1.judge": "Judge JudgeResponse JudgeView",
    "verifiers.v1.judges": (
        "Criterion DecisionJudge DecisionJudgeConfig ReferenceJudge "
        "ReferenceJudgeConfig RubricJudge RubricJudgeConfig"
    ),
    "verifiers.v1.mcp": "MCPEndpoint SharedToolsetConfig Toolset ToolsetConfig ToolsetTimeoutConfig",
    "verifiers.v1.runtimes": "ProgramResult Runtime RuntimeInfo RuntimeProcess Snapshot",
    "verifiers.v1.runtimes.compose": "ComposeSpec",
    "verifiers.v1.runtimes.deployment": "Deployment HarnessSpec ServicesSpec",
    "verifiers.v1.runtimes.execution": "ExecutionConnection",
    "verifiers.v1.semantic": (
        "ACP_SEMANTIC_EDGES_METADATA_KEY ACPInfo ParentLink SemanticEdge SemanticEdgeSet"
    ),
    "verifiers.v1.state": "State StateT",
    "verifiers.v1.submission": "run_submission",
    "verifiers.v1.task": "Task TaskData TaskResources TaskTimeout WireTaskData",
    "verifiers.v1.taskset": "Taskset",
    "verifiers.v1.trace": (
        "TRACE_VERSION AgentInfo AgentSpan Branch Checkpoint Error EvalRunInfo "
        "EvalWorkInfo InterceptRecord ModelCall PolicyEvent PolicySpan Reward RunInfo "
        "TimeSpan TimeSplit Timing Trace TraceTask TrainRunInfo TrainWorkInfo "
        "VersionInfo WireTrace WorkInfo"
    ),
    "verifiers.v1.types": (
        "AssistantMessage ContentPart ImageUrlContentPart ImageUrlSource Message "
        "MessageContent Messages Request Response SamplerSupport SystemMessage "
        "TextContentPart Tool ToolCall ToolMessage TurnTokens Usage UserMessage"
    ),
    "verifiers.v1.utils.artifacts": "ARTIFACTS_DIR Artifact collect restore",
    "verifiers.v1.utils.decorators": "intercept metric reward stop tool",
    "verifiers.v1.utils.generic": "merge_defaults",
    "verifiers.v1.utils.git": "PATCH_CAP_BYTES capture_patch resolve_head",
    "verifiers.v1.utils.loaders": (
        "default_harness_id env_config_type environment_class harness_config_type "
        "import_environment import_harness import_judge import_taskset judge_config_type "
        "load_environment load_harness load_judge load_taskset resolve_env_config "
        "task_type taskset_config_type"
    ),
    "verifiers.v1.utils.score": (
        "compare_stdout_results extract_boxed_answer parse_judge_choice "
        "parse_pytest_outcomes read_answer_file_or_last_reply verify_boxed_math_answer"
    ),
}
_NAME_TO_MODULE = {
    name: module for module, names in _EXPORTS.items() for name in names.split()
}
__all__ = list(_NAME_TO_MODULE)


def __getattr__(name: str):
    module = _NAME_TO_MODULE.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_NAME_TO_MODULE))


_logging.getLogger(__name__).addHandler(_logging.NullHandler())
