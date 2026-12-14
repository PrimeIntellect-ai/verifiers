"""KV-cache weight-space programming control plane and RLM skill for verifiers v1."""

from pathlib import Path

from verifiers.v1.kv.client import KVTrainClient
from verifiers.v1.kv.controller import (
    AgentBusyError,
    KVBudgetError,
    KVRolloutRegistry,
    KVSessionController,
)
from verifiers.v1.kv.optimizer import CompileResult, compile_staged_ops
from verifiers.v1.kv.types import (
    KV_MUTATION_PROGRAM_INFO_KEY,
    KV_MUTATION_PROGRAMS_INFO_KEY,
    KV_UNIT_BLOCK_SIZE_INFO_KEY,
    AgentTraceProgram,
    ForkSpec,
    KVSubagentConfig,
    MutationOp,
    MutationProgram,
    SpanRecord,
    StagedOp,
    TurnSegment,
)

KV_SKILL_DIR = Path(__file__).resolve().parent / "skills" / "kv"

__all__ = [
    "KV_MUTATION_PROGRAM_INFO_KEY",
    "KV_MUTATION_PROGRAMS_INFO_KEY",
    "KV_SKILL_DIR",
    "KV_UNIT_BLOCK_SIZE_INFO_KEY",
    "AgentBusyError",
    "AgentTraceProgram",
    "CompileResult",
    "ForkSpec",
    "KVBudgetError",
    "KVRolloutRegistry",
    "KVSessionController",
    "KVSubagentConfig",
    "KVTrainClient",
    "MutationOp",
    "MutationProgram",
    "SpanRecord",
    "StagedOp",
    "TurnSegment",
    "compile_staged_ops",
]
