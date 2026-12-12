# /// script
# requires-python = ">=3.10,<3.15"
# dependencies = ["mini-swe-agent=={version}", "litellm[proxy]==1.110.0"]
# ///

import os
import sys
from pathlib import Path

from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.litellm_model import LitellmModel
from minisweagent.run.mini import app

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

# REMOTE_TOOL_CLIENT


remote_url = os.environ["VF_REMOTE_TOOL_URL"]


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
    content = remote_tool(  # noqa: F821 - injected shared client
        remote_url,
        os.environ["VF_REMOTE_TOOL_SECRET"],
        "bash",
        payload,
        action.get("tool_call_id"),
    )
    result = remote_shell_result(content)  # noqa: F821
    output = {
        "output": result["stdout"] + result["stderr"],
        "returncode": result["returncode"],
        "exception_info": result["exception_info"],
    }
    self._check_finished(output)
    return output


LocalEnvironment.execute = execute

# The harness passes the task as a file. Expanding it in sys.argv keeps it out of
# this process's /proc/<pid>/cmdline, which stays as exec'd.
index = sys.argv.index("--task-file")
task_file = Path(sys.argv[index + 1])
sys.argv[index : index + 2] = ["--task", task_file.read_text(encoding="utf-8")]
task_file.unlink()

agent = app(standalone_mode=False)
if isinstance(agent, int):
    sys.exit(agent)

messages = getattr(agent, "messages", None)
if (
    messages
    and messages[-1].get("extra", {}).get("exit_status") == "RepeatedFormatError"
):
    sys.exit(int("{repeated_format_error_exit_code}"))
