"""Start Hermes Agent's native ACP server in its installed project environment."""

import json
import os

from hermes_cli.models import detect_provider_for_model
from hermes_cli.providers import determine_api_mode

from verifiers.v1.harnesses.utils.gate_client import ToolGate

model = os.environ["HERMES_INFERENCE_MODEL"].rsplit("/", 1)[-1]
provider, _ = detect_provider_for_model(model, "auto") or ("auto", model)
os.environ.setdefault("HERMES_INTERCEPT_TRANSPORT", determine_api_mode(provider))

gate = ToolGate()

# Hermes' plugin pre-tool hooks intentionally fail open. Wrap its common native
# dispatcher instead: both sequential and concurrent execution pass this point,
# and a failed gate can never fall back to the local callable.
from agent import tool_executor

original_dispatch = tool_executor._dispatch_authorized_once


def gated_dispatch(agent, state, ref, *, execute, **kwargs):
    # Hermes runs scope, plugin, context-pruning and guardrail checks before
    # calling the executor. Replace only this last step.
    def checked(args):
        verdict = gate(ref.name, args, ref.call_id)
        if verdict["action"] == "allow":
            return execute(args)
        state.blocked = verdict["action"] == "deny"
        content = verdict["message"]["content"]
        return content if isinstance(content, str) else json.dumps(content)

    return original_dispatch(agent, state, ref, execute=checked, **kwargs)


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
