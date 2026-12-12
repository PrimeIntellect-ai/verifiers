# /// script
# requires-python = ">=3.14,<3.15"
# dependencies = []
# ///
"""Start Hermes Agent's native ACP server in its installed project environment."""

import json
import os

from hermes_cli.models import detect_provider_for_model
from hermes_cli.providers import determine_api_mode

model = os.environ["HERMES_INFERENCE_MODEL"].rsplit("/", 1)[-1]
provider, _ = detect_provider_for_model(model, "auto") or ("auto", model)
os.environ.setdefault("HERMES_INTERCEPT_TRANSPORT", determine_api_mode(provider))

# REMOTE_TOOL_CLIENT

# Hermes' plugin pre-tool hooks intentionally fail open. Wrap its common native
# dispatcher instead: both sequential and concurrent execution pass this point,
# and a failed gate can never fall back to the local callable.
gate_url = os.environ["VF_TOOL_GATE_URL"]
from agent import tool_executor

original_dispatch = tool_executor._dispatch_authorized_once
gate_secret = os.environ.pop("VF_TOOL_GATE_SECRET")
native_tools = set(json.loads(os.environ.get("VF_NATIVE_TOOLS", "[]")))


def gated_dispatch(agent, state, ref, **kwargs):
    verdict = remote_tool_decision(  # noqa: F821 - injected shared client
        gate_url, gate_secret, ref.name, ref.args, ref.call_id
    )
    if verdict["action"] in ("result", "deny"):
        if kwargs.get("begin_execution") is not None:
            kwargs["begin_execution"]()
        state.blocked = verdict["action"] == "deny"
        state.dispatched = True
        content = verdict["message"]["content"]
        return content if isinstance(content, str) else json.dumps(content)
    if verdict["action"] != "allow" or ref.name in native_tools:
        raise RuntimeError("Tool gate did not return a remote result")
    return original_dispatch(agent, state, ref, **kwargs)


tool_executor._dispatch_authorized_once = gated_dispatch

# The default ACP factory launches a separate gateway, which would not
# inherit this dispatcher. Select its native in-process execution owner so
# every sequential and concurrent call crosses the installed gate.
from acp_adapter import server


class GatedACPAgent(server.HermesACPAgent):
    # `gated_dispatch` already enforces the rollout's `/tool` gate before any
    # file mutation executes; disable Hermes' redundant ACP edit-approval
    # prompt, which emits synthetic `edit-approval-*` IDs unknown to `/tool`.
    _EDIT_APPROVAL_POLICY_DEFAULT = "session"
    _MODE_DEFAULT = "dont_ask"

    def __new__(cls, session_manager=None):
        return object.__new__(cls)

    def _wire_turn_callbacks(self, *args, **kwargs):
        cbs = super()._wire_turn_callbacks(*args, **kwargs)
        cbs.edit_approval_requester = None
        return cbs


server.HermesACPAgent = GatedACPAgent

from acp_adapter.entry import main

if __name__ == "__main__":
    main()
