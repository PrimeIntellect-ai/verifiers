"""End-to-end Harbor ATIF trajectory export: a real rollout stages ATIF v1.8 and
ATIF v2.0 files exported from ``vf.Trace`` into shared and isolated grading containers,
replacing any stale harness trajectory file while leaving ``trajectory_source="harness"``
untouched."""

import shutil

import pytest

import verifiers.v1 as vf
from verifiers.v1.configs.agent import TimeoutConfig
from verifiers.v1.graph import MessageNode
from verifiers.v1.tasksets.harbor.taskset import (
    HarborArtifact,
    HarborData,
    HarborTask,
    HarborTaskConfig,
)
from verifiers.v1.types import (
    AssistantMessage,
    ImageUrlContentPart,
    ImageUrlSource,
    SystemMessage,
    TextContentPart,
    Tool,
    ToolCall,
    ToolMessage,
    Usage,
    UserMessage,
)

pytestmark = [
    pytest.mark.docker,
    pytest.mark.skipif(not shutil.which("docker"), reason="needs Docker"),
]

IMAGE = "python:3.11-slim"

VERIFY_VERIFIERS_SCRIPT = """\
python - <<'EOF'
import json
from pathlib import Path

v1_path = Path("/logs/agent/trajectory.json")
v2_path = Path("/logs/agent/trajectory.atif.jsonl")
assert v1_path.is_file(), "missing ATIF v1 trajectory.json"
assert v2_path.is_file(), "missing ATIF v2 trajectory.atif.jsonl"

v1 = json.loads(v1_path.read_text())
assert v1["schema_version"] == "ATIF-v1.8", v1["schema_version"]
assert v1["agent"]["name"] == "bash", v1["agent"]
assert [step["step_id"] for step in v1["steps"]] == list(range(1, len(v1["steps"]) + 1))
# Shared prefix nodes must appear once, not once per branch.
user_steps = [step for step in v1["steps"] if step["source"] == "user"]
assert len(user_steps) == 2
assert isinstance(user_steps[0]["message"], list)
assert user_steps[0]["message"][1]["type"] == "image"
tool_calls = [
    call
    for step in v1["steps"]
    for call in (step.get("tool_calls") or [])
]
assert [call["function_name"] for call in tool_calls] == ["web_search"]
assert v1["steps"][-1]["source"] == "agent"
assert v1["steps"][-1]["message"] == "Final answer after compaction."

records = [json.loads(line) for line in v2_path.read_text().splitlines() if line.strip()]
assert records[0]["type"] == "meta"
assert records[0]["meta"]["schema_version"] == "ATIF-v2.0"
assert records[0]["meta"]["document_type"] == "trajectories"
assert records[1]["type"] == "session"

trajs = [rec for rec in records if rec["type"] == "trajectory"]
assert len(trajs) == 3
assert trajs[0]["trajectory"]["trajectory_depth"] == 0
delta = trajs[1]["trajectory"]
assert delta["parent_trajectory_id"] == trajs[0]["trajectory_id"]
assert delta["parent_steps_excluded"] is True
assert delta["first_step_id"] == delta["parent_step_id"] + 1
assert delta["status"] == "cancelled"
compacted = trajs[2]["trajectory"]
assert compacted["parent_trajectory_id"] == trajs[0]["trajectory_id"]
assert compacted["parent_reason"] == "compaction"
assert compacted["status"] == "completed"
# Disjoint continuation steps are native, not copied parent steps, and keep their metrics.
compacted_steps = [
    rec["step"]
    for rec in records
    if rec["type"] == "step" and rec["trajectory_id"] == trajs[2]["trajectory_id"]
]
assert all("original_trajectory_id" not in step for step in compacted_steps)
assert compacted["final_metrics"]["total_input_tokens"] == 60
assert compacted["final_metrics"]["total_output_tokens"] == 12
assert not Path("/tmp/symlink-target/trajectory.json").exists()

Path("/logs/verifier/reward.json").write_text(json.dumps({"reward": 1.0}))
EOF
"""

VERIFY_HARNESS_SCRIPT = """\
python - <<'EOF'
import json
from pathlib import Path

v1 = json.loads(Path("/logs/agent/trajectory.json").read_text())
assert v1["extra"]["marker"] == "from-harness"
assert not Path("/logs/agent/trajectory.atif.jsonl").exists()
Path("/logs/verifier/reward.json").write_text(json.dumps({"reward": 1.0}))
EOF
"""


class BranchingHarness(vf.Harness):
    """Records a multi-branch trace and plants a harness trajectory (or symlink) in /logs/agent."""

    plant_symlink: bool = False

    async def launch(self, ctx, trace, runtime, endpoint, secret, mcp_urls, data):
        t0 = 1761847200.0
        trace.tools = [
            Tool(
                name="search",
                namespace="web",
                description="Search docs",
                parameters={"type": "object", "properties": {"q": {"type": "string"}}},
            )
        ]
        trace.nodes = [
            MessageNode(
                parent=None,
                message=SystemMessage(content="Be concise."),
                timestamp=t0,
            ),
            MessageNode(
                parent=0,
                message=UserMessage(
                    content=[
                        TextContentPart(text="Inspect image and search."),
                        ImageUrlContentPart(
                            image_url=ImageUrlSource(url="data:image/png;base64,AAAA")
                        ),
                    ]
                ),
                timestamp=t0 + 1,
            ),
            MessageNode(
                parent=1,
                message=AssistantMessage(
                    content="Searching now.",
                    reasoning_content="Need context first.",
                    tool_calls=[
                        ToolCall(
                            id="call_1",
                            name="search",
                            namespace="web",
                            arguments='{"q": "atif"}',
                        )
                    ],
                ),
                sampled=True,
                timestamp=t0 + 2,
            ),
            MessageNode(
                parent=2,
                message=ToolMessage(
                    tool_call_id="call_1",
                    content="ATIF v2.0 NDJSON specification.",
                ),
                timestamp=t0 + 3,
            ),
            MessageNode(
                parent=3,
                message=AssistantMessage(content="Rejected summary."),
                sampled=True,
                timestamp=t0 + 4,
                semantic_parents=[vf.ParentLink(node=2, type="compaction_attempt")],
            ),
            MessageNode(
                parent=3,
                message=AssistantMessage(content="Accepted summary."),
                sampled=True,
                timestamp=t0 + 5,
                semantic_parents=[vf.ParentLink(node=2, type="compaction_attempt")],
            ),
            MessageNode(
                parent=None,
                message=UserMessage(content="Resume from summary."),
                timestamp=t0 + 6,
            ),
            MessageNode(
                parent=6,
                message=AssistantMessage(content="Final answer after compaction."),
                sampled=True,
                timestamp=t0 + 7,
                semantic_parents=[vf.ParentLink(node=5, type="compaction")],
            ),
        ]
        trace.calls = [
            vf.ModelCall(
                node=2,
                model="test-model",
                finish_reason="tool_calls",
                usage=Usage(
                    prompt_tokens=100,
                    completion_tokens=40,
                    cached_input_tokens=20,
                    reasoning_tokens=10,
                    cost=0.001,
                ),
                time=vf.TimeSpan(start=t0 + 1.5, end=t0 + 2.0),
            ),
            vf.ModelCall(
                node=4,
                model="test-model",
                finish_reason="stop",
                usage=Usage(prompt_tokens=120, completion_tokens=15, cost=0.0005),
                time=vf.TimeSpan(start=t0 + 3.5, end=t0 + 4.0),
            ),
            vf.ModelCall(
                node=5,
                model="test-model",
                finish_reason="stop",
                usage=Usage(prompt_tokens=120, completion_tokens=20, cost=0.0005),
                time=vf.TimeSpan(start=t0 + 4.5, end=t0 + 5.0),
            ),
            vf.ModelCall(
                node=7,
                model="test-model",
                finish_reason="stop",
                usage=Usage(prompt_tokens=60, completion_tokens=12, cost=0.0003),
                time=vf.TimeSpan(start=t0 + 6.5, end=t0 + 7.0),
            ),
        ]
        if self.plant_symlink:
            await runtime.run(
                [
                    "sh",
                    "-c",
                    (
                        "mkdir -p /tmp/symlink-target /logs && rm -rf /logs/agent && "
                        "ln -s /tmp/symlink-target /logs/agent"
                    ),
                ],
                {},
            )
        else:
            await runtime.write("/logs/agent/notes.txt", b"keep-me")
            await runtime.write(
                vf.ATIF_V1_PATH,
                b'{"schema_version":"ATIF-v1.7","extra":{"marker":"from-harness"}}',
            )
        return await runtime.run(["true"], {})


async def _run_harbor_task(
    task: HarborTask, *, plant_symlink: bool = False
) -> vf.Trace:
    config = vf.AgentConfig(
        model="test-model",
        runtime=vf.DockerConfig(),
        timeout=TimeoutConfig(setup=180, finalize=30, scoring=120),
    )
    async with vf.Agent(config) as agent:
        harness = BranchingHarness(vf.HarnessConfig(id="atif-e2e"))
        harness.plant_symlink = plant_symlink
        agent.harness = harness
        return await agent.run(task)


@pytest.mark.parametrize("mode", ["shared", "isolated"])
async def test_harbor_stages_verifiers_atif_v1_and_v2(tmp_path, mode):
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test.sh").write_text(VERIFY_VERIFIERS_SCRIPT)
    artifacts = (
        [
            HarborArtifact(source=vf.ATIF_V1_PATH, required=False),
            HarborArtifact(source="/logs/agent", required=False),
        ]
        if mode == "isolated"
        else [HarborArtifact(source=vf.ATIF_V1_PATH, required=False)]
    )
    task = HarborTask(
        HarborData(
            prompt="Inspect image and search.",
            task_dir=str(tmp_path),
            image=IMAGE,
            artifacts=artifacts,
            scoring=vf.ScoringConfig(mode=mode, retries=vf.RetryConfig(max_retries=0)),
        ),
        HarborTaskConfig(
            trajectory_source="verifiers",
            trajectory_format="both",
        ),
    )
    trace = await _run_harbor_task(task, plant_symlink=(mode == "shared"))
    assert trace.ok, trace.errors
    assert trace.reward == 1.0
    assert vf.ATIF_V1_PATH not in trace.state.artifacts
    if mode == "isolated":
        import io
        import tarfile

        archive = trace.state.artifacts["/logs/agent"]
        assert archive is not None
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
            names = set(tar.getnames())
        assert "logs/agent/notes.txt" in names
        assert "logs/agent/trajectory.json" not in names
        assert "logs/agent/trajectory.atif.jsonl" not in names


async def test_harbor_preserves_harness_trajectory_by_default(tmp_path):
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test.sh").write_text(VERIFY_HARNESS_SCRIPT)
    task = HarborTask(
        HarborData(
            prompt="Inspect image and search.",
            task_dir=str(tmp_path),
            image=IMAGE,
            artifacts=[HarborArtifact(source=vf.ATIF_V1_PATH, required=False)],
            scoring=vf.ScoringConfig(
                mode="isolated", retries=vf.RetryConfig(max_retries=0)
            ),
        ),
        HarborTaskConfig(),
    )
    trace = await _run_harbor_task(task)
    assert trace.ok, trace.errors
    assert trace.reward == 1.0
