"""Shared client bundled with Python harnesses that dispatch native tools."""

import json
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import httpx


def workspace_file(path: str) -> bool:
    """Check a finish path inside the mount, including links on a Docker volume."""
    try:
        target = Path(path).resolve(strict=True)
        return target.is_relative_to(Path.cwd()) and target.is_file()
    except (OSError, ValueError, RuntimeError):
        return False


class ToolGate:
    def __init__(self):
        self.config = SimpleNamespace(**json.loads(Path(sys.argv.pop(1)).read_bytes()))
        self.client = httpx.Client(
            headers={"Authorization": f"Bearer {self.config.api_key}"},
            timeout=httpx.Timeout(None, connect=5),
            trust_env=False,
        )

    def __call__(self, name, arguments, call_id=None):
        body = {
            "tool_call_id": call_id or uuid.uuid4().hex,
            "name": name,
            "arguments": arguments,
        }
        for attempt in range(3):
            try:
                response = self.client.post(self.config.gate_url, json=body)
                break
            except httpx.TransportError:
                if attempt == 2:
                    raise
                time.sleep(0.2 * (attempt + 1))
        decision = response.raise_for_status().json()
        action = decision["action"]
        if action == "stop":
            raise RuntimeError(decision.get("reason", "Tool execution stopped"))
        if action in ("result", "deny"):
            return decision
        if action != "allow" or name in self.config.native_tools:
            raise RuntimeError(f"Tool gate did not return a remote result for {name}")
        return decision
