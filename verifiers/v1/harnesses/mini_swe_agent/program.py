import json
import sys

from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.litellm_model import LitellmModel
from minisweagent.run.mini import app

from verifiers.v1.harnesses.utils.gate_client import ToolGate

# LiteLLM nests OpenRouter `reasoning` and `reasoning_details` under
# `provider_specific_fields` and sends them nested on replay; promote them back
# to top-level wire keys without altering `reasoning_content`-only turns.
_orig_prepare = LitellmModel._prepare_messages_for_api


def _prepare_with_reasoning_details(self, messages):
    prepared = _orig_prepare(self, messages)
    for msg in prepared:
        psf = msg.get("provider_specific_fields")
        if msg.get("role") != "assistant" or not isinstance(psf, dict):
            continue
        details = psf.get("reasoning_details")
        reasoning = psf.get("reasoning")
        if not details and not reasoning:
            continue
        remaining = {
            k: v for k, v in psf.items() if k not in ("reasoning_details", "reasoning")
        }
        if remaining:
            msg["provider_specific_fields"] = remaining
        else:
            msg.pop("provider_specific_fields", None)
        if isinstance(details, list) and details:
            msg["reasoning_details"] = details
        if isinstance(reasoning, str) and reasoning:
            msg["reasoning"] = reasoning
            msg.pop("reasoning_content", None)  # LiteLLM's copy of `reasoning`
    return prepared


LitellmModel._prepare_messages_for_api = _prepare_with_reasoning_details

gate = ToolGate()


def execute(self, action, cwd="", *, timeout=None):
    payload = {"command": action.get("command", "")}
    resolved_cwd = cwd or getattr(self.config, "cwd", "")
    if resolved_cwd:
        payload["cwd"] = str(resolved_cwd)
    env = getattr(self.config, "env", None)
    if isinstance(env, dict) and env:
        payload["env"] = {str(k): str(v) for k, v in env.items()}
    resolved_timeout = (
        timeout if timeout is not None else getattr(self.config, "timeout", None)
    )
    if resolved_timeout:
        payload["timeout"] = float(resolved_timeout)
    content = gate("bash", payload, action.get("tool_call_id"))["message"]["content"]
    try:
        output = json.loads(content)
    except (TypeError, ValueError):
        output = None
    if not isinstance(output, dict) or not output.pop("_vf_shell_result", False):
        # A hook can supply a synthetic result without executing a command.
        text = content if isinstance(content, str) else json.dumps(content)
        output = {"output": text, "returncode": 0, "exception_info": ""}
    self._check_finished(output)
    return output


LocalEnvironment.execute = execute

# Set the CLI options in process, keeping the prompt and credentials off argv.
config = gate.config
sys.argv[1:] = [
    "--model",
    config.model,
    "--model-class",
    "litellm",
    "--task",
    config.prompt,
    "--exit-immediately",
    "--yolo",
    "-c",
    "mini",
    "-c",
    "agent.cost_limit=0",
    "-c",
    f"environment.timeout={config.timeout}",
    "-c",
    "model.cost_tracking=ignore_errors",
    "-c",
    "model.model_kwargs.custom_llm_provider=openai",
    "-c",
    "model.model_kwargs.parallel_tool_calls=true",
    "-c",
    f"model.model_kwargs.api_base={config.base_url}",
    "-c",
    f"model.model_kwargs.api_key={config.api_key}",
]

agent = app(standalone_mode=False)
if isinstance(agent, int):
    sys.exit(agent)

messages = getattr(agent, "messages", None)
if (
    messages
    and messages[-1].get("extra", {}).get("exit_status") == "RepeatedFormatError"
):
    sys.exit(config.format_exit_code)
