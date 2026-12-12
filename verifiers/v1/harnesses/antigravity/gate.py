# /// script
# requires-python = ">=3.10,<3.15"
# dependencies = []
# ///
"""PreToolUse hook for Antigravity CLI tool interception."""

import json
import os
import sys
import urllib.request


def deny(reason: str) -> None:
    print(json.dumps({"decision": "deny", "reason": reason}))


def main() -> None:
    url = os.environ["VF_AGY_GATE_URL"]
    secret = os.environ["VF_AGY_GATE_SECRET"]
    hook = json.load(sys.stdin)
    tool_call = hook.get("toolCall") or {}
    payload = json.dumps(
        {
            "tool_call_id": str(tool_call.get("id") or ""),
            "name": tool_call.get("name"),
            "arguments": tool_call.get("args"),
        }
    ).encode()
    request = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Authorization": f"Bearer {secret}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            decision = json.loads(response.read().decode())
    except Exception as error:  # noqa: BLE001 - an unreachable gate lets nothing run
        deny(f"tool gate unavailable: {error}")
        return

    native = set(json.loads(os.environ.get("VF_NATIVE_TOOLS", "[]")))
    if decision.get("action") == "allow":
        if tool_call.get("name") in native:
            deny("tool gate returned a local allow for a native tool")
            return
        print(json.dumps({"decision": "allow"}))
        return
    if decision.get("action") == "stop":
        reason = decision.get("reason")
    else:
        reason = (decision.get("message") or {}).get("content")
        # Antigravity denies tool calls via PreToolUse hook even when the gate already
        # ran the shell command remotely (`action == "result"`). When the remote command
        # succeeds with empty output, returning `""` makes the model think the hook
        # blocked the call; return a non-empty confirmation so the agent continues.
        if (
            decision.get("action") == "result"
            and isinstance(reason, str)
            and not reason.strip()
        ):
            reason = "(command succeeded with no output)"
    deny(reason if isinstance(reason, str) else json.dumps(reason or ""))


if __name__ == "__main__":
    main()
