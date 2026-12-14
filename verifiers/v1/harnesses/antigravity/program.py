"""PreToolUse hook for Antigravity CLI tool interception."""

import json
import sys

from verifiers.v1.harnesses.utils.gate_client import ToolGate


def deny(reason: str) -> None:
    print(json.dumps({"decision": "deny", "reason": reason}))


def main() -> None:
    try:
        gate = ToolGate()
        call = json.load(sys.stdin)["toolCall"]
        decision = gate(call["name"], call.get("args"), call.get("id"))
    except Exception as error:  # noqa: BLE001 - an unreachable gate lets nothing run
        deny(str(error))
        return

    if decision["action"] == "allow":
        if call["name"] in gate.config.disabled:
            deny("Disabled by the current configuration.")
            return
        print(json.dumps({"decision": "allow"}))
        return
    reason = decision["message"]["content"]
    # Antigravity reports even a completed remote command via a denial.
    if (
        decision["action"] == "result"
        and isinstance(reason, str)
        and not reason.strip()
    ):
        reason = "(command succeeded with no output)"
    deny(reason if isinstance(reason, str) else json.dumps(reason or ""))


if __name__ == "__main__":
    main()
