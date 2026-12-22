"""PreToolUse hook for Antigravity CLI tool interception."""

import json
import signal
import sys


def _timeout(_signum, _frame) -> None:
    # TimeoutError is an OSError and can become a retryable HTTP transport error.
    raise RuntimeError("Tool gate timed out")


def deny(reason: str) -> None:
    print(json.dumps({"decision": "deny", "reason": reason}))


def main() -> None:
    # agy runs the tool if its 120 s timeout expires. Bound the whole hook,
    # including all ToolGate retries, rather than each HTTP request separately.
    signal.signal(signal.SIGALRM, _timeout)
    signal.alarm(100)
    try:
        from verifiers.v1.harnesses.utils.gate_client import ToolGate

        gate = ToolGate()
        call = json.load(sys.stdin)["toolCall"]
        decision = gate(call["name"], call.get("args"), call.get("id"))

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
    except Exception as error:  # noqa: BLE001 - an unreachable gate lets nothing run
        deny(str(error))
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    main()
