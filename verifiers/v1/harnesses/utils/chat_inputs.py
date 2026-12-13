"""Input handling shared by the standalone chat programs."""

import argparse
import json
from pathlib import Path
from typing import Any


def chat_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--system-prompt-file", default="")
    parser.add_argument("--initial-messages-file", default="")
    parser.add_argument("--mcp-config", default="")
    return parser


def read_staged(path: str) -> bytes:
    """Read and delete a staged file, returning empty bytes if no path was passed."""
    if not path:
        return b""
    file = Path(path)
    data = file.read_bytes()
    file.unlink()
    return data


def initial_messages(args: argparse.Namespace) -> list[dict]:
    system = read_staged(args.system_prompt_file).decode()
    messages = [{"role": "system", "content": system}] if system else []
    if initial := read_staged(args.initial_messages_file):
        messages.extend(json.loads(initial))
    return messages


def parse_tool_arguments(raw: str | None) -> tuple[Any, str | None]:
    """Return the value for the tool gate and any error to report on execution."""
    try:
        arguments = json.loads(raw or "{}")
    except json.JSONDecodeError as error:
        return (
            raw,
            f"error: invalid JSON in tool arguments ({error}); resend the call with valid JSON",
        )
    if not isinstance(arguments, dict):
        return (
            arguments,
            f"error: tool arguments must be a JSON object, got {type(arguments).__name__}; resend as an object",
        )
    return arguments, None
