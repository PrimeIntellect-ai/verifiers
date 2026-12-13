"""The verifiers v1 API, imported as `import verifiers.v1 as vf`.

Names resolve on first access (PEP 562), so importing one module, such as the
config tree a trainer validates against, loads only that module's dependencies
and not the whole runtime.
"""

import importlib
import logging as _logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pydantic_config import BaseConfig

    from verifiers.v1.acp import ACPConfig, ACPHarness, ACPTurn
    from verifiers.v1.agent import (
        Agent,
        AgentRun,
        Agents,
        Interaction,
        Segment,
        make_agent,
    )
    from verifiers.v1.clients import (
        Client,
        ModelContext,
        ModelRoute,
        RouteRejected,
        resolve_client,
    )
    from verifiers.v1.configs.agent import AgentConfig
    from verifiers.v1.configs.cli.env import narrowed_env_annotation, resolve_env_field
    from verifiers.v1.configs.client import (
        BaseClientConfig,
        ClientConfig,
        EvalClientConfig,
        TrainClientConfig,
    )
    from verifiers.v1.configs.deployment import DeploymentConfig
    from verifiers.v1.configs.env import (
        EnvConfig,
        SharedEnvConfig,
        SingleAgentEnvConfig,
        default_agent_harness,
    )
    from verifiers.v1.configs.harness import ID, HarnessConfig
    from verifiers.v1.configs.judge import JudgeConfig, Judges
    from verifiers.v1.configs.retries import RetryConfig, RetryRule
    from verifiers.v1.configs.runtime import (
        BindMount,
        CustomRuntimeConfig,
        DockerConfig,
        NetworkPolicyConfig,
        PrimeConfig,
        PrimeVolume,
        RuntimeConfig,
        SubprocessConfig,
    )
    from verifiers.v1.configs.sampling import SamplingConfig
    from verifiers.v1.configs.scoring import ScoringConfig, ScoringJudgeConfig
    from verifiers.v1.configs.select import (
        SelectCLIConfig,
        SelectConfig,
        TaskMatchConfig,
    )
    from verifiers.v1.configs.task import (
        DecoratedFunctionConfig,
        RewardFunctionConfig,
        StopFunctionConfig,
        TaskConfig,
    )
    from verifiers.v1.configs.taskset import SharedTasksetConfig, TasksetConfig
    from verifiers.v1.env import Env
    from verifiers.v1.envs.single_agent import SingleAgentEnv
    from verifiers.v1.episode import EnvInfo, Episode, GroupInfo, WireEpisode
    from verifiers.v1.errors import (
        EnvError,
        HarnessError,
        InterceptionError,
        ProviderError,
        RelayError,
        RolloutError,
        SandboxError,
        TaskError,
        ToolsetError,
        TunnelError,
    )
    from verifiers.v1.grading import grade_submission
    from verifiers.v1.graph import MessageNode
    from verifiers.v1.harness import Harness, HarnessSession
    from verifiers.v1.judge import Judge, JudgeResponse, JudgeView
    from verifiers.v1.judges import (
        Criterion,
        DecisionJudge,
        DecisionJudgeConfig,
        ReferenceJudge,
        ReferenceJudgeConfig,
        RubricJudge,
        RubricJudgeConfig,
    )
    from verifiers.v1.mcp import (
        SharedToolsetConfig,
        Toolset,
        ToolsetConfig,
        ToolsetTimeoutConfig,
    )
    from verifiers.v1.runtimes import (
        ProgramResult,
        Runtime,
        RuntimeInfo,
        RuntimeProcess,
        Snapshot,
    )
    from verifiers.v1.runtimes.compose import ComposeSpec
    from verifiers.v1.runtimes.deployment import Deployment, ServicesSpec
    from verifiers.v1.semantic import (
        ACP_SEMANTIC_EDGES_METADATA_KEY,
        ACPInfo,
        ParentLink,
        SemanticEdge,
        SemanticEdgeSet,
    )
    from verifiers.v1.state import State, StateT
    from verifiers.v1.submission import run_submission
    from verifiers.v1.task import (
        Task,
        TaskData,
        TaskResources,
        TaskTimeout,
        WireTaskData,
    )
    from verifiers.v1.taskset import Taskset
    from verifiers.v1.trace import (
        TRACE_VERSION,
        AgentInfo,
        AgentSpan,
        Branch,
        Checkpoint,
        Error,
        EvalRunInfo,
        EvalWorkInfo,
        InterceptRecord,
        ModelCall,
        PolicyEvent,
        PolicySpan,
        Reward,
        RunInfo,
        TimeSpan,
        TimeSplit,
        Timing,
        Trace,
        TraceTask,
        TrainRunInfo,
        TrainWorkInfo,
        VersionInfo,
        WireTrace,
        WorkInfo,
    )
    from verifiers.v1.types import (
        AssistantMessage,
        ContentPart,
        ImageUrlContentPart,
        ImageUrlSource,
        Message,
        MessageContent,
        Messages,
        Request,
        Response,
        SamplerSupport,
        SystemMessage,
        TextContentPart,
        Tool,
        ToolCall,
        ToolMessage,
        TurnTokens,
        Usage,
        UserMessage,
    )
    from verifiers.v1.utils.artifacts import ARTIFACTS_DIR, Artifact, collect, restore
    from verifiers.v1.utils.decorators import intercept, metric, reward, stop, tool
    from verifiers.v1.utils.generic import merge_defaults
    from verifiers.v1.utils.git import PATCH_CAP_BYTES, capture_patch, resolve_head
    from verifiers.v1.utils.loaders import (
        default_harness_id,
        env_config_type,
        environment_class,
        harness_config_type,
        import_environment,
        import_harness,
        import_judge,
        import_taskset,
        judge_config_type,
        load_environment,
        load_harness,
        load_judge,
        load_taskset,
        resolve_env_config,
        task_type,
        taskset_config_type,
    )
    from verifiers.v1.utils.score import (
        compare_stdout_results,
        extract_boxed_answer,
        parse_judge_choice,
        parse_pytest_outcomes,
        read_answer_file_or_last_reply,
        verify_boxed_math_answer,
    )

_NAME_TO_MODULE = {
    name: module
    for module, names in (
        ("pydantic_config", ("BaseConfig",)),
        ("verifiers.v1.acp", ("ACPConfig", "ACPHarness", "ACPTurn")),
        ("verifiers.v1.agent", ("Agent", "AgentRun", "Agents", "Interaction")),
        ("verifiers.v1.agent", ("Segment", "make_agent")),
        ("verifiers.v1.clients", ("Client", "ModelContext", "ModelRoute")),
        ("verifiers.v1.clients", ("RouteRejected", "resolve_client")),
        ("verifiers.v1.configs.agent", ("AgentConfig",)),
        ("verifiers.v1.configs.cli.env", ("narrowed_env_annotation",)),
        ("verifiers.v1.configs.cli.env", ("resolve_env_field",)),
        ("verifiers.v1.configs.client", ("BaseClientConfig", "ClientConfig")),
        ("verifiers.v1.configs.client", ("EvalClientConfig", "TrainClientConfig")),
        ("verifiers.v1.configs.deployment", ("DeploymentConfig",)),
        ("verifiers.v1.configs.env", ("EnvConfig", "SharedEnvConfig")),
        ("verifiers.v1.configs.env", ("SingleAgentEnvConfig", "default_agent_harness")),
        ("verifiers.v1.configs.harness", ("HarnessConfig", "ID")),
        ("verifiers.v1.configs.judge", ("JudgeConfig", "Judges")),
        ("verifiers.v1.configs.retries", ("RetryConfig", "RetryRule")),
        ("verifiers.v1.configs.runtime", ("BindMount", "CustomRuntimeConfig")),
        ("verifiers.v1.configs.runtime", ("DockerConfig", "NetworkPolicyConfig")),
        ("verifiers.v1.configs.runtime", ("PrimeConfig", "PrimeVolume")),
        ("verifiers.v1.configs.runtime", ("RuntimeConfig", "SubprocessConfig")),
        ("verifiers.v1.configs.sampling", ("SamplingConfig",)),
        ("verifiers.v1.configs.scoring", ("ScoringConfig", "ScoringJudgeConfig")),
        ("verifiers.v1.configs.select", ("SelectCLIConfig", "SelectConfig")),
        ("verifiers.v1.configs.select", ("TaskMatchConfig",)),
        ("verifiers.v1.configs.task", ("DecoratedFunctionConfig",)),
        ("verifiers.v1.configs.task", ("RewardFunctionConfig", "StopFunctionConfig")),
        ("verifiers.v1.configs.task", ("TaskConfig",)),
        ("verifiers.v1.configs.taskset", ("SharedTasksetConfig", "TasksetConfig")),
        ("verifiers.v1.env", ("Env",)),
        ("verifiers.v1.envs.single_agent", ("SingleAgentEnv",)),
        ("verifiers.v1.episode", ("EnvInfo", "Episode", "GroupInfo", "WireEpisode")),
        ("verifiers.v1.errors", ("EnvError", "HarnessError", "InterceptionError")),
        ("verifiers.v1.errors", ("ProviderError", "RolloutError", "SandboxError")),
        ("verifiers.v1.errors", ("TaskError", "ToolsetError", "TunnelError")),
        ("verifiers.v1.errors", ("RelayError",)),
        ("verifiers.v1.grading", ("grade_submission",)),
        ("verifiers.v1.graph", ("MessageNode",)),
        ("verifiers.v1.harness", ("Harness", "HarnessSession")),
        ("verifiers.v1.judge", ("Judge", "JudgeResponse", "JudgeView")),
        ("verifiers.v1.judges", ("Criterion", "DecisionJudge", "DecisionJudgeConfig")),
        ("verifiers.v1.judges", ("ReferenceJudge", "ReferenceJudgeConfig")),
        ("verifiers.v1.judges", ("RubricJudge", "RubricJudgeConfig")),
        ("verifiers.v1.mcp", ("SharedToolsetConfig", "Toolset", "ToolsetConfig")),
        ("verifiers.v1.mcp", ("ToolsetTimeoutConfig",)),
        ("verifiers.v1.runtimes", ("ProgramResult", "Runtime", "RuntimeInfo")),
        ("verifiers.v1.runtimes", ("RuntimeProcess", "Snapshot")),
        ("verifiers.v1.runtimes.compose", ("ComposeSpec",)),
        ("verifiers.v1.runtimes.deployment", ("Deployment", "ServicesSpec")),
        ("verifiers.v1.semantic", ("ACPInfo", "ACP_SEMANTIC_EDGES_METADATA_KEY")),
        ("verifiers.v1.semantic", ("ParentLink", "SemanticEdge", "SemanticEdgeSet")),
        ("verifiers.v1.state", ("State", "StateT")),
        ("verifiers.v1.submission", ("run_submission",)),
        ("verifiers.v1.task", ("Task", "TaskData", "TaskResources", "TaskTimeout")),
        ("verifiers.v1.task", ("WireTaskData",)),
        ("verifiers.v1.taskset", ("Taskset",)),
        ("verifiers.v1.trace", ("AgentInfo", "AgentSpan", "Branch", "Checkpoint")),
        ("verifiers.v1.trace", ("Error", "EvalRunInfo", "EvalWorkInfo")),
        ("verifiers.v1.trace", ("InterceptRecord", "ModelCall", "PolicyEvent")),
        ("verifiers.v1.trace", ("PolicySpan", "Reward", "RunInfo", "TRACE_VERSION")),
        ("verifiers.v1.trace", ("TimeSpan", "TimeSplit", "Timing", "Trace")),
        ("verifiers.v1.trace", ("TraceTask", "TrainRunInfo", "TrainWorkInfo")),
        ("verifiers.v1.trace", ("VersionInfo", "WireTrace", "WorkInfo")),
        ("verifiers.v1.types", ("AssistantMessage", "ContentPart")),
        ("verifiers.v1.types", ("ImageUrlContentPart", "ImageUrlSource", "Message")),
        ("verifiers.v1.types", ("MessageContent", "Messages", "Request", "Response")),
        ("verifiers.v1.types", ("SamplerSupport", "SystemMessage", "TextContentPart")),
        ("verifiers.v1.types", ("Tool", "ToolCall", "ToolMessage", "TurnTokens")),
        ("verifiers.v1.types", ("Usage", "UserMessage")),
        ("verifiers.v1.utils.artifacts", ("ARTIFACTS_DIR", "Artifact", "collect")),
        ("verifiers.v1.utils.artifacts", ("restore",)),
        ("verifiers.v1.utils.decorators", ("intercept", "metric", "reward", "stop")),
        ("verifiers.v1.utils.decorators", ("tool",)),
        ("verifiers.v1.utils.generic", ("merge_defaults",)),
        ("verifiers.v1.utils.git", ("PATCH_CAP_BYTES", "capture_patch")),
        ("verifiers.v1.utils.git", ("resolve_head",)),
        ("verifiers.v1.utils.loaders", ("default_harness_id", "env_config_type")),
        ("verifiers.v1.utils.loaders", ("environment_class", "harness_config_type")),
        ("verifiers.v1.utils.loaders", ("import_environment", "import_harness")),
        ("verifiers.v1.utils.loaders", ("import_judge", "import_taskset")),
        ("verifiers.v1.utils.loaders", ("judge_config_type", "load_environment")),
        ("verifiers.v1.utils.loaders", ("load_harness", "load_judge", "load_taskset")),
        ("verifiers.v1.utils.loaders", ("resolve_env_config", "task_type")),
        ("verifiers.v1.utils.loaders", ("taskset_config_type",)),
        ("verifiers.v1.utils.score", ("compare_stdout_results",)),
        ("verifiers.v1.utils.score", ("extract_boxed_answer", "parse_judge_choice")),
        ("verifiers.v1.utils.score", ("parse_pytest_outcomes",)),
        ("verifiers.v1.utils.score", ("read_answer_file_or_last_reply",)),
        ("verifiers.v1.utils.score", ("verify_boxed_math_answer",)),
    )
    for name in names
}

__all__ = [  # noqa: RUF022 - grouped by public API area
    # types
    "ID",
    "AssistantMessage",
    "ContentPart",
    "ImageUrlContentPart",
    "ImageUrlSource",
    "Message",
    "MessageContent",
    "Messages",
    "Request",
    "Response",
    "SamplingConfig",
    "SystemMessage",
    "TextContentPart",
    "Tool",
    "ToolCall",
    "ToolMessage",
    "Usage",
    "UserMessage",
    # task / trace / state
    "Task",
    "TaskData",
    "WireTaskData",
    "TaskResources",
    "TaskTimeout",
    "Trace",
    "TraceTask",
    "WireTrace",
    "Reward",
    "EnvInfo",
    "Episode",
    "WireEpisode",
    "GroupInfo",
    "TRACE_VERSION",
    "AgentInfo",
    "RunInfo",
    "EvalRunInfo",
    "EvalWorkInfo",
    "ModelCall",
    "ACPInfo",
    "ACP_SEMANTIC_EDGES_METADATA_KEY",
    "ParentLink",
    "SemanticEdge",
    "SemanticEdgeSet",
    "PolicyEvent",
    "TrainRunInfo",
    "TrainWorkInfo",
    "WorkInfo",
    "PolicySpan",
    "VersionInfo",
    "State",
    "StateT",
    "MessageNode",
    "Branch",
    "Checkpoint",
    "TurnTokens",
    "SamplerSupport",
    "Timing",
    "TimeSpan",
    "TimeSplit",
    "AgentSpan",
    "Error",
    # decorators
    "intercept",
    "stop",
    "tool",
    "metric",
    "reward",
    # interception
    "InterceptRecord",
    # errors
    "RolloutError",
    "EnvError",
    "ProviderError",
    "HarnessError",
    "ToolsetError",
    "SandboxError",
    "TaskError",
    "InterceptionError",
    "TunnelError",
    "RelayError",
    # clients
    "Client",
    "BaseClientConfig",
    "ClientConfig",
    "EvalClientConfig",
    "TrainClientConfig",
    "resolve_client",
    # taskset / harness / runtime / environment
    "Taskset",
    "TaskConfig",
    "SelectConfig",
    "SelectCLIConfig",
    "TaskMatchConfig",
    "TasksetConfig",
    "SharedTasksetConfig",
    "DecoratedFunctionConfig",
    "RewardFunctionConfig",
    "StopFunctionConfig",
    "BaseConfig",
    "Harness",
    "HarnessSession",
    "HarnessConfig",
    "ACPConfig",
    "ACPHarness",
    "ACPTurn",
    "ModelContext",
    "ModelRoute",
    "RouteRejected",
    "Runtime",
    "RuntimeProcess",
    "RuntimeConfig",
    "RuntimeInfo",
    "Snapshot",
    "ProgramResult",
    "SubprocessConfig",
    "DockerConfig",
    "BindMount",
    "CustomRuntimeConfig",
    "NetworkPolicyConfig",
    "PrimeConfig",
    "PrimeVolume",
    "Env",
    "SingleAgentEnv",
    "EnvConfig",
    "SharedEnvConfig",
    "resolve_env_field",
    "merge_defaults",
    "narrowed_env_annotation",
    "SingleAgentEnvConfig",
    "AgentConfig",
    "default_agent_harness",
    "RetryConfig",
    "RetryRule",
    # agent
    "Agent",
    "AgentRun",
    "Agents",
    "make_agent",
    # loaders
    "import_taskset",
    "import_harness",
    "import_judge",
    "import_environment",
    "load_environment",
    "load_taskset",
    "load_harness",
    "load_judge",
    "environment_class",
    "task_type",
    "taskset_config_type",
    "harness_config_type",
    "judge_config_type",
    "env_config_type",
    "resolve_env_config",
    "default_harness_id",
    # judge
    "Judge",
    "JudgeConfig",
    "Judges",
    "JudgeResponse",
    "JudgeView",
    "DecisionJudge",
    "DecisionJudgeConfig",
    "ReferenceJudge",
    "ReferenceJudgeConfig",
    "RubricJudge",
    "RubricJudgeConfig",
    "Criterion",
    # git patch capture
    "PATCH_CAP_BYTES",
    "capture_patch",
    "resolve_head",
    "grade_submission",
    "run_submission",
    # grading artifacts
    "ARTIFACTS_DIR",
    "Artifact",
    "collect",
    "restore",
    # scoring
    "compare_stdout_results",
    "extract_boxed_answer",
    "parse_judge_choice",
    "parse_pytest_outcomes",
    "read_answer_file_or_last_reply",
    "verify_boxed_math_answer",
    # mcp
    "Toolset",
    "SharedToolsetConfig",
    "ToolsetConfig",
    "ToolsetTimeoutConfig",
    # the user channel
    "Interaction",
    "Segment",
    # deployment and scoring
    "ComposeSpec",
    "Deployment",
    "DeploymentConfig",
    "ServicesSpec",
    "ScoringConfig",
    "ScoringJudgeConfig",
]


def __getattr__(name: str):
    module = _NAME_TO_MODULE.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(globals().keys() | _NAME_TO_MODULE.keys())


# The library logs via stdlib logging (per-module `getLogger(__name__)`), but is
# silent until an app opts in: a NullHandler on the package root absorbs records
# so nothing is emitted (and no "no handler" warning) unless handlers are added.
_logging.getLogger(__name__).addHandler(_logging.NullHandler())
