# /// script
# requires-python = ">=3.10,<3.15"
# dependencies = ["agent-client-protocol==1.1.0", "httpx"]
# ///
"""Run harness segments through an ACP agent."""

import asyncio
import json
import os
import signal
import sys
import traceback
from contextlib import AsyncExitStack, suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx
from acp import (
    PROTOCOL_VERSION,
    Client,
    RequestError,
    spawn_agent_process,
)
from acp.schema import (
    AgentMessageChunk,
    AllowedOutcome,
    ClientCapabilities,
    DeniedOutcome,
    HttpHeader,
    HttpMcpServer,
    ImageContentBlock,
    PermissionOption,
    RequestPermissionResponse,
    SystemPrompt,
    TextContentBlock,
)

MAX_PACKET_BYTES = 128 * 1024 * 1024


@dataclass(frozen=True)
class ACPTurn:
    reply: str
    stop_reason: str | None
    response_metadata: dict[str, Any]
    update_metadata: list[dict[str, Any]]


class ToolGate:
    """The rollout's `/tool` gate, asked before every tool call the agent wants to run."""

    def __init__(self, url: str, secret: str) -> None:
        self.url = url
        self.client = httpx.AsyncClient(
            headers={"Authorization": f"Bearer {secret}"},
            # The host may execute a remote tool before answering. Its tool and
            # rollout deadlines own that work; timing out here could let the harness
            # continue while a denied-looking command still runs in the workspace.
            timeout=httpx.Timeout(None, connect=5),
        )

    async def decision(
        self, tool_call_id: str, arguments: Any, name: str | None = None
    ) -> str:
        try:
            # pi-acp wraps extension confirmations in a separate UI permission call.
            if (
                tool_call_id.startswith("pi-ui-")
                and isinstance(arguments, dict)
                and arguments.get("method") == "confirm"
            ):
                tool_call_id, arguments = (
                    arguments["title"],
                    json.loads(arguments["message"]),
                )
            payload: dict[str, Any] = {
                "tool_call_id": tool_call_id,
                "arguments": arguments,
            }
            if name is not None:
                payload["name"] = name
            response = await self.client.post(self.url, json=payload)
            response.raise_for_status()
            return response.json()["action"]
        except Exception as error:  # noqa: BLE001 - an unreachable gate lets nothing run
            print(f"tool gate denied {tool_call_id}: {error}", file=sys.stderr)
            return "deny"


class VerifiersACPClient(Client):
    def __init__(self) -> None:
        self.gate: ToolGate | None = None
        self.prompt_task: asyncio.Task | None = None
        self.visible_reply = ""
        self.message_id: str | None = None
        self.stop_reason: str | None = None
        self.response_metadata: dict[str, Any] = {}
        self.update_metadata: list[dict[str, Any]] = []
        self.tool_inputs: dict[tuple[str, str], Any] = {}

    def reset(self) -> None:
        self.visible_reply = ""
        self.message_id = None
        self.stop_reason = None
        self.response_metadata = {}
        self.update_metadata = []
        self.tool_inputs = {}

    def turn_result(self) -> ACPTurn:
        return ACPTurn(
            reply=self.visible_reply,
            stop_reason=self.stop_reason,
            response_metadata=self.response_metadata,
            update_metadata=self.update_metadata,
        )

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        tool_call_id = getattr(update, "tool_call_id", None)
        raw_input = getattr(update, "raw_input", None)
        if tool_call_id is not None and raw_input is not None:
            self.tool_inputs[session_id, tool_call_id] = raw_input
        elif tool_call_id is not None and getattr(update, "status", None) in {
            "pending",
            "in_progress",
        }:
            content = getattr(update, "content", None) or []
            if len(content) == 1 and isinstance(
                block := getattr(content[0], "content", None), TextContentBlock
            ):
                with suppress(json.JSONDecodeError):
                    arguments = json.loads(block.text)
                    if isinstance(arguments, dict):
                        self.tool_inputs.setdefault(
                            (session_id, tool_call_id), arguments
                        )
        metadata = dict(kwargs)
        if isinstance(field_meta := getattr(update, "field_meta", None), dict):
            metadata.update(field_meta)
        if metadata:
            self.update_metadata.append(metadata)
        if isinstance(update, AgentMessageChunk) and isinstance(
            update.content, TextContentBlock
        ):
            message_id = getattr(update, "message_id", None)
            if message_id is not None and message_id != self.message_id:
                self.visible_reply = ""
                self.message_id = message_id
            self.visible_reply += update.content.text

    async def request_permission(
        self,
        session_id: str,
        tool_call: Any,
        options: list[PermissionOption],
        **kwargs: Any,
    ) -> RequestPermissionResponse:
        """Ask the rollout before execution: deny rejects one call; stop cancels the turn."""
        kinds = ("allow_once", "allow_always")
        if self.gate is not None:
            arguments = tool_call.raw_input
            if arguments is None:
                arguments = self.tool_inputs.get((session_id, tool_call.tool_call_id))
            decision = await self.gate.decision(
                tool_call.tool_call_id,
                arguments,
                name=getattr(tool_call, "name", None),
            )
            if decision == "stop":
                self.stop_reason = "cancelled"
                if self.prompt_task is not None:
                    self.prompt_task.cancel()
                return RequestPermissionResponse(
                    outcome=DeniedOutcome(outcome="cancelled")
                )
            if decision != "allow":
                kinds = ("reject_once", "reject_always")
        option = next(
            (item for kind in kinds for item in options if item.kind == kind), None
        )
        outcome = (
            AllowedOutcome(outcome="selected", option_id=option.option_id)
            if option
            else DeniedOutcome(outcome="cancelled")
        )
        return RequestPermissionResponse(outcome=outcome)


def user_content_blocks(contents: list, supports_images: bool) -> list:
    """Render one user turn's ordered VF contents as ACP prompt blocks."""
    blocks = []
    for index, content in enumerate(contents):
        if index:
            blocks.append(TextContentBlock(text="\n\n"))
        content = content or ""
        parts = (
            [{"type": "text", "text": content}] if isinstance(content, str) else content
        )
        for part in parts:
            if part["type"] == "text":
                blocks.append(TextContentBlock(text=part["text"]))
                continue
            if not supports_images:
                raise ValueError("ACP agent does not support image prompts")
            url = part["image_url"]["url"]
            metadata, separator, data = url.partition(",")
            media_type, *parameters = metadata.removeprefix("data:").split(";")
            if (
                not separator
                or not metadata.startswith("data:image/")
                or not any(value.lower() == "base64" for value in parameters)
            ):
                raise ValueError("ACP image prompts require base64 data:image URLs")
            blocks.append(ImageContentBlock(data=data, mime_type=media_type))
    return blocks


def mcp_servers(config: dict) -> list[HttpMcpServer]:
    return [
        HttpMcpServer(
            type="http",
            name=name,
            url=url,
            headers=[
                HttpHeader(name=key, value=value)
                for key, value in config.get("mcp_headers", {}).get(name, {}).items()
            ],
        )
        for name, url in config["mcp_urls"].items()
    ]


async def prompt(
    client: VerifiersACPClient,
    connection: Any,
    capabilities: Any,
    session_id: str,
    config: dict,
    *,
    is_new: bool,
    sent_system_prompt: bool,
) -> ACPTurn:
    client.reset()
    prompt_capabilities = capabilities and capabilities.prompt_capabilities
    supports_images = bool(prompt_capabilities and prompt_capabilities.image)
    blocks = []
    if is_new and config["system_prompt"] and not sent_system_prompt:
        blocks.append(
            TextContentBlock(text=f"(system)\n{config['system_prompt']}\n\n[user]\n")
        )
    blocks.extend(user_content_blocks(config["user_contents"], supports_images))
    if not blocks:
        raise ValueError("ACP prompt has no content")
    try:
        client.prompt_task = asyncio.create_task(
            connection.prompt(session_id=session_id, prompt=blocks)
        )
        response = await client.prompt_task
        client.stop_reason = response.stop_reason
        client.response_metadata = dict(response.field_meta or {})
    except asyncio.CancelledError:
        if client.stop_reason != "cancelled":
            raise
        await connection.cancel(session_id=session_id)
    finally:
        client.prompt_task = None
    return client.turn_result()


class ACPSession:
    """One live ACP process, connection, and session shared by several turns."""

    def __init__(self) -> None:
        self.client = VerifiersACPClient()
        self._reset()

    def _reset(self) -> None:
        self.stack = AsyncExitStack()
        self.connection: Any = None
        self.capabilities: Any = None
        self.supports_steering = False
        self.sent_system_prompt = False
        self.session_id: str | None = None
        self.is_new = True

    async def start(self, config: dict) -> None:
        command = config["command"]
        cwd = config.get("cwd") or os.getcwd()
        try:
            agent_process = await self.stack.enter_async_context(
                spawn_agent_process(
                    self.client,
                    command[0],
                    *command[1:],
                    cwd=cwd,
                    env=os.environ.copy(),
                    transport_kwargs={"stderr": None},
                )
            )
            self.connection = agent_process[0]
            initialized = await self.connection.initialize(
                protocol_version=PROTOCOL_VERSION,
                client_capabilities=ClientCapabilities.model_validate(
                    config["client_capabilities"]
                ),
            )
            required = config.get("required_agent_metadata")
            if required and required not in (initialized.field_meta or {}):
                raise ValueError(f"ACP agent does not advertise {required}")
            self.capabilities = initialized.agent_capabilities
            self.supports_steering = (initialized.field_meta or {}).get(
                "steering", {}
            ).get("supported") is True
            session_caps = self.capabilities and self.capabilities.session_capabilities
            system_prompt = (
                SystemPrompt(
                    mode="append",
                    content=[TextContentBlock(text=config["system_prompt"])],
                )
                if config["system_prompt"]
                and session_caps
                and session_caps.system_prompt is not None
                else None
            )
            session = await self.connection.new_session(
                cwd=cwd,
                mcp_servers=mcp_servers(config),
                system_prompt=system_prompt,
                **config["session_meta"],
            )
            self.sent_system_prompt = system_prompt is not None
            if title := config.get("session_title"):
                await self.connection.set_session_title(
                    session_id=session.session_id, title=title
                )
            if ready_file := config.get("ready_file"):
                deadline = asyncio.get_running_loop().time() + 30
                while not os.path.isfile(ready_file):
                    if asyncio.get_running_loop().time() >= deadline:
                        raise RuntimeError(
                            "Native tool gate did not activate before the first prompt"
                        )
                    await asyncio.sleep(0.05)
        except BaseException:
            with suppress(BaseException):
                await self.stack.aclose()
            self._reset()
            raise
        self.session_id = session.session_id
        self.is_new = True

    async def run(self, config: dict) -> ACPTurn:
        gate = config.get("tool_interception")
        if gate and self.client.gate is None:
            self.client.gate = ToolGate(gate["url"], gate["secret"])
        if self.connection is None:
            await self.start(config)
        assert self.session_id is not None
        result = await prompt(
            self.client,
            self.connection,
            self.capabilities,
            self.session_id,
            config,
            is_new=self.is_new,
            sent_system_prompt=self.sent_system_prompt,
        )
        self.is_new = False
        return result

    async def steer(self, message: str, message_id: str | None = None) -> dict:
        if self.connection is None or self.session_id is None:
            return {"outcome": "promptRequired", "reason": "noRunningTurn"}
        if not self.supports_steering:
            raise NotImplementedError("ACP agent does not advertise steering support")
        params = {
            "sessionId": self.session_id,
            "prompt": [{"type": "text", "text": message}],
            "_meta": {"steering": {"idleBehavior": "promptRequired"}},
        }
        if message_id is not None:
            params["messageId"] = message_id
        return await self.connection.ext_method("session/steering", params)

    async def close(self) -> dict[str, Any]:
        response_metadata: dict[str, Any] = {}
        try:
            if self.connection is not None and self.session_id is not None:
                session_capabilities = (
                    self.capabilities and self.capabilities.session_capabilities
                )
                if session_capabilities and session_capabilities.close is not None:
                    with suppress(Exception):
                        response = await self.connection.close_session(
                            session_id=self.session_id
                        )
                        response_metadata = dict(
                            (response.field_meta if response is not None else None)
                            or {}
                        )
        finally:
            try:
                await self.stack.aclose()
            finally:
                if self.client.gate is not None:
                    await self.client.gate.client.aclose()
                    self.client.gate = None
                self._reset()
        return response_metadata


async def read_packet(stream: asyncio.StreamReader) -> dict | None:
    try:
        header = await stream.readexactly(8)
    except asyncio.IncompleteReadError as error:
        if not error.partial:
            return None
        raise EOFError("ACP session packet ended early") from error
    size = int.from_bytes(header, "big")
    if size > MAX_PACKET_BYTES:
        raise ValueError(f"ACP session packet is too large: {size} bytes")
    try:
        return json.loads((await stream.readexactly(size)).decode())
    except asyncio.IncompleteReadError as error:
        raise EOFError("ACP session packet ended early") from error


def write_packet(stream: Any, value: dict) -> None:
    data = json.dumps(value, ensure_ascii=False).encode()
    if len(data) > MAX_PACKET_BYTES:
        raise ValueError(f"ACP session packet is too large: {len(data)} bytes")
    stream.write(len(data).to_bytes(8, "big"))
    stream.write(data)
    stream.flush()


class Server:
    """Serves the host's session requests, over whichever transport carries them."""

    def __init__(self) -> None:
        self.session = ACPSession()
        self.tasks: set[asyncio.Task] = set()
        self.prompt_lock = asyncio.Lock()

    async def handle(self, request: dict) -> dict:
        session = self.session
        operation = request.get("operation")
        try:
            if operation == "prompt":
                async with self.prompt_lock:
                    result = asdict(await session.run(request["config"]))
            elif operation == "check_paths":
                # In a Docker volume a native open of a FIFO can block
                # indefinitely. Stat in the harness's own mount namespace.
                result = await asyncio.to_thread(
                    lambda: not any(Path(p).is_fifo() for p in request["paths"])
                )
            elif operation == "steer":
                result = await session.steer(
                    request["message"], request.get("message_id")
                )
            elif operation == "shutdown":
                if self.tasks:
                    await asyncio.gather(*self.tasks, return_exceptions=True)
                result = {"response_metadata": await session.close()}
            else:
                raise ValueError(f"unknown ACP session operation: {operation!r}")
            response = {"ok": True, "result": result}
        except Exception as error:  # noqa: BLE001 - serialize protocol failures
            traceback.print_exc()
            response = {
                "ok": False,
                "error": f"{type(error).__name__}: {error}",
                "error_type": type(error).__name__,
            }
            if isinstance(error, RequestError) and isinstance(error.data, dict):
                response["error"] = error.data.get("details") or str(error)
                response["error_data"] = error.data
            if operation == "prompt":
                response["result"] = asdict(session.client.turn_result())
        response["id"] = request.get("id")
        return response

    def spawn(self, request: dict, reply) -> asyncio.Task:
        """Handle `request` in a task of its own and hand its response to `reply`."""

        async def run() -> None:
            reply(await self.handle(request))

        task = asyncio.create_task(run())
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    async def close(self) -> None:
        for task in self.tasks:
            task.cancel()
        if self.tasks:
            await asyncio.gather(*self.tasks, return_exceptions=True)
        await self.session.close()


async def serve_stream() -> None:
    server = Server()
    reader = asyncio.StreamReader()
    protocol = asyncio.StreamReaderProtocol(reader)
    await asyncio.get_running_loop().connect_read_pipe(
        lambda: protocol, sys.stdin.buffer
    )

    def reply(response: dict) -> None:
        write_packet(sys.stdout.buffer, response)

    try:
        while request := await read_packet(reader):
            if request.get("operation") == "shutdown":
                reply(await server.handle(request))
                break
            server.spawn(request, reply)
    finally:
        await server.close()


async def serve_socket(path: str) -> None:
    """Serve session requests on a Unix socket, one per connection, until a shutdown
    request: the host's memory snapshots stop the box, which no connection from the
    host survives, so each request comes from a job of the box (`call`) instead."""
    server = Server()
    stopped = asyncio.Event()

    async def connected(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            request = await read_packet(reader)
            if request is None:
                return
            response = await server.handle(request)
            data = json.dumps(response, ensure_ascii=False).encode()
            writer.write(len(data).to_bytes(8, "big") + data)
            await writer.drain()
            if request.get("operation") == "shutdown":
                stopped.set()
        finally:
            writer.close()

    with suppress(FileNotFoundError):
        os.unlink(path)
    listener = await asyncio.start_unix_server(connected, path, limit=MAX_PACKET_BYTES)
    # A few bytes, once, before any request is served.
    with open(f"{path}.pid", "w") as file:  # noqa: ASYNC230
        file.write(f"{os.getpid()}\n")
    try:
        async with listener:
            await stopped.wait()
    finally:
        await server.close()


def call(path: str, request_path: str, reply_path: str) -> None:
    """Send the request in `request_path` to the server on the socket at `path` and
    write its response to `reply_path`."""
    import socket

    with open(request_path, "rb") as file:
        data = file.read()
    with socket.socket(socket.AF_UNIX) as connection:
        connection.connect(path)
        connection.sendall(len(data).to_bytes(8, "big") + data)
        stream = connection.makefile("rb")
        header = stream.read(8)
        if len(header) != 8:
            raise EOFError(
                "ACP runner closed the connection before its response header"
            )
        size = int.from_bytes(header, "big")
        response = stream.read(size)
    if len(response) != size:
        raise EOFError("ACP runner closed the connection before its response")
    staged = f"{reply_path}.tmp"
    with open(staged, "wb") as file:
        file.write(response)
    os.replace(staged, reply_path)


async def main(socket_path: str | None) -> None:
    task = asyncio.current_task()
    loop = asyncio.get_running_loop()
    if task is not None:
        for sig in (signal.SIGTERM, signal.SIGINT):
            with suppress(NotImplementedError):
                loop.add_signal_handler(sig, task.cancel)
    with suppress(asyncio.CancelledError):
        if socket_path is None:
            await serve_stream()
        else:
            await serve_socket(socket_path)


if __name__ == "__main__":
    arguments = sys.argv[1:]
    if arguments[:1] == ["--call"]:
        call(*arguments[1:4])
    else:
        asyncio.run(main(arguments[1] if arguments[:1] == ["--socket"] else None))
