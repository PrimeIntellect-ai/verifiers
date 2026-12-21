import json
import sys
from importlib import import_module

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
        remaining = psf.copy()
        details = remaining.pop("reasoning_details", None)
        reasoning = remaining.pop("reasoning", None)
        if not details and not reasoning:
            continue
        if remaining:
            msg["provider_specific_fields"] = remaining
        else:
            del msg["provider_specific_fields"]
        if isinstance(details, list) and details:
            msg["reasoning_details"] = details
        if isinstance(reasoning, str) and reasoning:
            msg["reasoning"] = reasoning
            msg.pop("reasoning_content", None)  # LiteLLM's copy of `reasoning`
    return prepared


LitellmModel._prepare_messages_for_api = _prepare_with_reasoning_details
LitellmModel.abort_exceptions.append(
    import_module("litellm.exceptions").BadRequestError
)

gate = ToolGate()
LocalEnvironment = import_module("minisweagent.environments.local").LocalEnvironment
native_execute = LocalEnvironment.execute


def execute(self, action, cwd="", *, timeout=None):
    verdict = gate(
        "bash", {"command": action.get("command", "")}, action.get("tool_call_id")
    )
    if verdict["action"] == "allow":
        return native_execute(self, action, cwd=cwd, timeout=timeout)
    content = verdict["message"]["content"]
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
sys.argv[1:] = ["--model", config.model, "--model-class", "litellm"]
sys.argv.extend(["--task", config.prompt, "--exit-immediately", "--yolo"])
for setting in (
    "mini",
    "agent.cost_limit=0",
    # 3.1 compacts by default and needs the model's context window, which
    # LiteLLM's registry lacks for most served models. Recheck:
    # https://github.com/SWE-agent/mini-swe-agent/blob/v3.1.0/src/minisweagent/models/litellm_model.py#L68-L74
    "agent.context.context_class=full",
    f"environment.timeout={config.timeout}",
    "model.cost_tracking=ignore_errors",
    "model.model_kwargs.custom_llm_provider=openai",
    "model.model_kwargs.parallel_tool_calls=true",
    f"model.model_kwargs.api_base={config.base_url}",
    f"model.model_kwargs.api_key={config.api_key}",
):
    sys.argv.extend(["-c", setting])

agent = app(standalone_mode=False)
if isinstance(agent, int):
    sys.exit(agent)

messages = getattr(agent, "messages", None)
extra = messages[-1].get("extra", {}) if messages else {}
if extra.get("exit_status") == "RepeatedFormatError":
    sys.exit(config.format_exit_code)
