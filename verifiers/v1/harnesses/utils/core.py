"""Chat loop and interception hook for bundled chat programs."""

import asyncio
import json
import logging
import os
import stat
import sys
import traceback
from collections import defaultdict
from contextlib import AsyncExitStack
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import httpx
from openai import APIConnectionError, APIStatusError, AsyncOpenAI, omit
from openai.types.chat import ChatCompletion
from tenacity import (
    AsyncRetrying,
    before_sleep_log,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from verifiers.v1 import errors
from verifiers.v1.dialects.chat_stream import ChatMessage
from verifiers.v1.harnesses.utils.chat_tools import run_bash, run_browser
from verifiers.v1.harnesses.utils.compaction import (
    COMPACTION_ATTEMPTS,
    CompactionFailed,
    CompactionFormatViolation,
    Compactor,
    bound_tool_message,
    compactable,
    discover_threshold,
    estimated_tokens,
    is_context_overflow,
)
from verifiers.v1.harnesses.utils.mcp import call_mcp, connect_mcp
from verifiers.v1.runtimes.session_client import SessionClient


def _tool(name: str, description: str, **arguments: str) -> dict:
    properties = {
        key: {"type": "string", "description": text} for key, text in arguments.items()
    }
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(arguments),
            },
        },
    }


BASH_TOOL = _tool(
    "bash",
    "Run a bash command and return its combined stdout and stderr.",
    command="The bash command to run.",
)
EDIT_TOOL = _tool(
    "edit",
    "Replace a unique string in a file. old_str must appear exactly once in the file.",
    path="File path (relative to cwd or absolute).",
    old_str="Exact string to find (must appear exactly once).",
    new_str="Replacement string.",
)
BROWSER_TOOL = _tool(
    "browser",
    "Execute Python code that drives the browser through browser-harness. "
    "Helpers are pre-imported; use print() to see values. Each call runs in "
    "a fresh process: Python variables do not persist between calls, but the "
    "browser (tabs, cookies, page state) does.",
    code="The Python code to execute.",
)


async def chat(
    client: AsyncOpenAI,
    model: str,
    messages: list[dict],
    tools: list[dict],
    *,
    tool_choice: str | None = None,
):
    kwargs = {"model": model, "messages": messages}
    if tools:
        kwargs["tools"] = tools
    if tools and tool_choice is not None:
        kwargs["tool_choice"] = tool_choice
    try:
        async for attempt in AsyncRetrying(
            retry=retry_if_exception_type((APIConnectionError, httpx.TransportError)),
            stop=stop_after_attempt(client.max_retries + 1),
            wait=wait_random_exponential(multiplier=0.5, max=8.0),
            before_sleep=before_sleep_log(logging.getLogger(__name__), logging.WARNING),
            reraise=True,
        ):
            # Reuse the interception server's body-digest replay guard on stream retries.
            retry_count = attempt.retry_state.attempt_number - 1
            headers = (
                {"x-stainless-retry-count": str(retry_count)} if retry_count else omit
            )
            raw_stream = await client.chat.completions.create(
                **kwargs,
                stream=True,
                stream_options={"include_usage": True},
                extra_headers=headers,
            )
            # The SDK retries request setup; only stream consumption is retried here.
            with attempt:
                return await _read_chat_completion(raw_stream)
    except (APIConnectionError, httpx.TransportError) as error:
        # Preserve the original transport error in stderr for the host's diagnostic.
        traceback.print_exc()
        raise SystemExit(errors.MODEL_TRANSPORT_ERROR_EXIT_CODE) from error


async def _read_chat_completion(raw_stream) -> ChatCompletion:
    # The SDK's stream helper parses tool arguments and revalidates the entire
    # logprobs list per token. Keep the SDK's decoded tokens and assemble once.
    head = None
    metadata = {}
    messages: dict[int, ChatMessage] = defaultdict(ChatMessage)
    reasons = {}
    logprobs: dict[int, dict] = defaultdict(dict)
    async with raw_stream:
        async for chunk in raw_stream:
            if chunk.object != "chat.completion.chunk":
                continue
            if head is None:
                head = chunk
            for key in ("usage", "system_fingerprint", "service_tier"):
                if (value := getattr(chunk, key, None)) is not None:
                    metadata[key] = value
            for choice in chunk.choices:
                index = choice.index
                messages[index].add(choice.delta.model_dump(exclude_none=True))
                if choice.finish_reason:
                    reasons[index] = choice.finish_reason
                if choice.logprobs is not None:
                    probs = logprobs[index]
                    for key in ("content", "refusal"):
                        if (tokens := getattr(choice.logprobs, key)) is not None:
                            probs.setdefault(key, []).extend(tokens)
    if head is None or not messages or messages.keys() != reasons.keys():
        raise APIConnectionError(
            message="Model stream ended before a completion finished",
            request=raw_stream.response.request,
        )
    return ChatCompletion.model_construct(
        id=head.id,
        object="chat.completion",
        created=head.created,
        model=head.model,
        choices=[
            {
                "index": i,
                "message": message.build(),
                "finish_reason": reasons[i],
                "logprobs": logprobs.get(i),
            }
            for i, message in sorted(messages.items())
        ],
        **metadata,
    )


@dataclass
class ChatRequest:
    session_url: str
    api_key: str
    model: str
    messages: list[dict]
    tools: list[str]
    servers: dict
    compaction: dict | None
    edit_root: str | None


EDIT_LIMIT = 10 * 1024 * 1024


def edit_file(workspace: str, arguments: dict) -> str:
    """Replace one match through a checked descriptor on the workspace mount."""
    path, old, new = (arguments.get(k) for k in ("path", "old_str", "new_str"))
    if not isinstance(path, str) or not path or "\x00" in path:
        return "error: 'path' is required"
    if not isinstance(old, str) or not old:
        return "error: 'old_str' must be a non-empty string"
    if not isinstance(new, str):
        return "error: invalid arguments: 'new_str' must be a string"

    def opener(name, flags):
        return os.open(name, flags | os.O_NONBLOCK | os.O_NOFOLLOW)

    denied = f"error: access denied: {path} is outside workspace or not a regular file"
    try:
        root = Path(workspace).resolve(strict=True)
        target = (root / path).resolve()
        if (
            root == Path("/")
            or not target.is_relative_to(root)
            or not stat.S_ISREG(target.stat().st_mode)
        ):
            return denied
        with open(target, "r+b", opener=opener) as file:
            # Check the actual open file, even if a workspace process swapped a
            # symlink. O_NONBLOCK keeps a named pipe from hanging the agent.
            fd = file.fileno()
            opened = Path(os.readlink(f"/proc/self/fd/{fd}"))
            if not opened.is_relative_to(root) or not stat.S_ISREG(
                os.fstat(fd).st_mode
            ):
                return denied
            original = file.read(EDIT_LIMIT + 1)
            if len(original) > EDIT_LIMIT:
                return "error: file too large for edit. Use a workspace shell command."
            content = original.decode().replace("\r\n", "\n").replace("\r", "\n")
            if (count := content.count(old)) != 1:
                return (
                    f"error: old_str must appear exactly once in {path} (found {count})"
                )
            edited = content.replace(old, new, 1).encode()
            file.seek(0)
            if (
                not os.path.samefile(fd, target)
                or file.read(EDIT_LIMIT + 1) != original
            ):
                return f"error: {path} changed since it was read; edit not applied"
            file.seek(0)
            file.write(edited)
            file.truncate()
        return f"Edited {path}"
    except FileNotFoundError:
        return f"error: {path} not found"
    except (IsADirectoryError, PermissionError):
        return denied
    except (OSError, ValueError, RuntimeError) as error:
        return f"error: could not edit {path}: {error}"


async def execute_tool(
    client: SessionClient, args: ChatRequest, call, dispatch: dict, servers: dict
) -> dict:
    """Every call needs a verdict, including edits on the mounted directory."""
    name = call.function.name
    try:
        arguments = json.loads(call.function.arguments or "{}")
    except json.JSONDecodeError:
        arguments = call.function.arguments
    decision = await client.tool(call.id, name, arguments)
    action = decision["action"]
    if action == "stop":
        raise RuntimeError(decision["reason"])
    if action == "deny":
        return decision["message"]
    if action != "allow":
        raise RuntimeError(f"unexpected tool verdict {action!r}")
    if not isinstance(arguments, dict):
        content = "error: tool arguments must be a JSON object; resend with valid JSON"
    elif name in dispatch:
        content = await call_mcp(servers, dispatch, name, arguments)
    elif name not in args.tools:
        content = f"error: unknown tool {name!r}"
    elif name == "bash":
        content = await run_bash(client, arguments)
    elif name == "browser":
        content = await run_browser(client, arguments)
    elif name == "edit" and args.edit_root:
        content = await asyncio.to_thread(edit_file, args.edit_root, arguments)
    else:
        raise RuntimeError(f"unhandled chat tool {name!r}")
    return {"role": "tool", "tool_call_id": call.id, "content": content, "name": name}


async def run_chat_loop(
    args: ChatRequest,
    compactor: Compactor,
    messages: list[dict],
    dispatch: dict,
    servers: dict,
    tool_client: SessionClient,
) -> None:
    """Run the tool-calling conversation until a text-only reply or context exhaustion."""
    while True:
        try:
            completion, messages = await compactor.complete(messages)
        except APIStatusError as error:
            # Without compaction (off, or on with no discoverable window to compact
            # against), context exhaustion is a budget limit, not a crash: end the run
            # with the transcript so far. When the compactor could act, it already
            # tried, so an overflow reaching here is a real failure.
            compacting = compactor.enabled and compactor.threshold is not None
            if compacting or not is_context_overflow(error):
                raise
            return
        message = completion.choices[0].message
        messages.append(message.model_dump(exclude_none=True))
        if not message.tool_calls:
            return
        tool_result_tokens = 0
        for call in message.tool_calls:
            result = await execute_tool(tool_client, args, call, dispatch, servers)
            tool_message = bound_tool_message(result)
            messages.append(tool_message)
            tool_result_tokens += estimated_tokens(str(tool_message.get("content", "")))
        if compactor.reached(completion, tool_result_tokens) and compactable(messages):
            messages = await compactor.compact(messages)


async def main(args: ChatRequest) -> None:
    bash = "bash" in args.tools
    client = AsyncOpenAI(
        base_url=f"{args.session_url}/v1",
        api_key=args.api_key,
        timeout=httpx.Timeout(600.0 if bash else None, connect=5.0),
    )
    native = {"bash": BASH_TOOL, "edit": EDIT_TOOL, "browser": BROWSER_TOOL}
    tools = [native[name] for name in args.tools]
    async with (
        SessionClient(args.session_url, args.api_key) as tool_client,
        AsyncExitStack() as mcp_stack,
    ):
        mcp_tools, dispatch, servers = await asyncio.wait_for(
            connect_mcp(args.servers, mcp_stack, set(args.tools)),
            timeout=None if bash else 60,
        )
        tools += mcp_tools
        messages = args.messages
        policy = args.compaction or {}
        compactor = Compactor(
            partial(chat, client, args.model, tools=tools),
            args.compaction is not None,
            policy.get("summarize_at_tokens"),
            policy.get("max_attempts", COMPACTION_ATTEMPTS),
        )
        if compactor.enabled and compactor.threshold is None:
            compactor.threshold = await discover_threshold(client, args.model)
        # The initial conversation is the floor for checkpoint fallbacks: a first-turn
        # checkpoint must never retry from an empty base.
        compactor.note_good(messages)
        try:
            await run_chat_loop(
                args, compactor, messages, dispatch, servers, tool_client
            )
        except CompactionFormatViolation as error:
            traceback.print_exc()
            raise SystemExit(errors.COMPACTION_FORMAT_VIOLATION_EXIT_CODE) from error
        except CompactionFailed as error:
            traceback.print_exc()
            raise SystemExit(errors.COMPACTION_FAILED_EXIT_CODE) from error


if __name__ == "__main__":
    with open(sys.argv[1]) as source:
        os.unlink(source.name)
        request = ChatRequest(**json.load(source))
    asyncio.run(main(request))
