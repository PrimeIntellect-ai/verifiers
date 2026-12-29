"""Run harness segments through an ACP agent."""

import asyncio
import json
import os
import sys
import traceback
from contextlib import AsyncExitStack, suppress
from pathlib import Path
from typing import Any

from acp import PROTOCOL_VERSION, Client, RequestError, spawn_agent_process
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
from aiohttp import web

from verifiers.v1.acp.protocol import ACPTurn
from verifiers.v1.runtimes.oom import (
    DAEMON_OOM_SCORE_ADJ,
    cgroup_oom_killed,
    confined_agent_command,
    read_cgroup_oom_kills,
    set_oom_score_adj,
    setup_agent_cgroup,
)
from verifiers.v1.runtimes.session_client import SessionClient


class ACPSession(Client):
    """One ACP process and client, with per-prompt output and a shared tool gate."""

    def __init__(self) -> None:
        self.stack = AsyncExitStack()
        self.connection: Any = None
        self.session_id: str | None = None
        self.supports_steering = self.supports_close = self.supports_images = False
        self.gate: SessionClient | None = None
        self.prompt_task: asyncio.Task | None = None
        self.message_id: str | None = None
        self.tool_inputs: dict[tuple[str, str], Any] = {}
        self.turn = ACPTurn(reply="")
        self._oom_kills_before: int | None = None

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        if isinstance(field_meta := getattr(update, "field_meta", None), dict):
            kwargs.update(field_meta)
        if kwargs:
            self.turn.update_metadata.append(kwargs)
        content = getattr(update, "content", None)
        if isinstance(update, AgentMessageChunk) and isinstance(
            content, TextContentBlock
        ):
            message_id = getattr(update, "message_id", None)
            if message_id is not None and message_id != self.message_id:
                self.turn.reply = ""
                self.message_id = message_id
            self.turn.reply += content.text

        call_id = getattr(update, "tool_call_id", None)
        if call_id is None:
            return
        key = session_id, call_id
        if (raw := getattr(update, "raw_input", None)) is not None:
            self.tool_inputs[key] = raw
        elif getattr(update, "status", None) in ("pending", "in_progress"):
            # Some agents send the arguments as a single text block first.
            if not content or len(content) != 1:
                return
            block = getattr(content[0], "content", None)
            if isinstance(block, TextContentBlock):
                with suppress(json.JSONDecodeError):
                    if isinstance(args := json.loads(block.text), dict):
                        self.tool_inputs.setdefault(key, args)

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
            call_id = tool_call.tool_call_id
            args = tool_call.raw_input
            if args is None:
                args = self.tool_inputs.get((session_id, call_id))
            try:
                name = getattr(tool_call, "name", None)
                # Pi's UI permission call carries the original tool in its message.
                match args:
                    case {"method": "confirm"} if call_id.startswith("pi-ui-"):
                        call_id = args["title"]
                        tool = json.loads(args["message"])
                        name, args = tool["name"], tool["arguments"]
                verdict = await self.gate.tool(call_id, name, args)
                decision = verdict["action"]
            except Exception as error:  # noqa: BLE001 - an unreachable gate lets nothing run
                print(f"tool gate denied {call_id}: {error}", file=sys.stderr)
                decision = "deny"
            if decision == "stop":
                self.turn.stop_reason = "cancelled"
                if self.prompt_task is not None:
                    self.prompt_task.cancel()
                kinds = ()
            elif decision != "allow":
                kinds = ("reject_once", "reject_always")
        for kind in kinds:
            for item in options:
                if item.kind == kind:
                    choice = AllowedOutcome(
                        outcome="selected", option_id=item.option_id
                    )
                    return RequestPermissionResponse(outcome=choice)
        return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))

    async def start(self, config: dict) -> list:
        cwd = config.get("cwd") or os.getcwd()
        if gate := config.get("tool_interception"):
            self.gate = await self.stack.enter_async_context(SessionClient(**gate))
        setup_agent_cgroup()
        self._oom_kills_before = read_cgroup_oom_kills()
        command = confined_agent_command(config["command"])
        try:
            process = spawn_agent_process(
                self,
                *command,
                cwd=cwd,
                env=os.environ.copy(),
                transport_kwargs={"stderr": None},
            )
            self.connection = (await self.stack.enter_async_context(process))[0]
            client = ClientCapabilities.model_validate(config["client_capabilities"])
            init = await self.connection.initialize(
                protocol_version=PROTOCOL_VERSION, client_capabilities=client
            )
            metadata = init.field_meta or {}
            required = config.get("required_agent_metadata")
            if required and required not in metadata:
                raise ValueError(f"ACP agent does not advertise {required}")
            self.supports_steering = (
                metadata.get("steering", {}).get("supported") is True
            )
            caps = init.agent_capabilities
            prompts = caps and caps.prompt_capabilities
            self.supports_images = bool(prompts and prompts.image)
            sessions = caps and caps.session_capabilities
            self.supports_close = bool(sessions and sessions.close is not None)
            if gate_probe := config.get("gate_probe"):
                await self._verify_gate_probe(cwd, gate_probe)
            system = config["system_prompt"]
            prompt = None
            if system and sessions and sessions.system_prompt is not None:
                prompt = SystemPrompt(
                    mode="append", content=[TextContentBlock(text=system)]
                )
            params = dict(
                cwd=cwd,
                mcp_servers=mcp_servers(config),
                system_prompt=prompt,
                **config["session_meta"],
            )
            session = await self.connection.new_session(**params)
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
            raise
        self.session_id = session.session_id
        if system and prompt is None:
            return [TextContentBlock(text=f"(system)\n{system}\n\n[user]\n")]
        return []

    async def _verify_gate_probe(self, cwd: str, gate_probe: str) -> None:
        probe = await self.connection.new_session(cwd=cwd, mcp_servers=[])
        try:
            await self.connection.set_session_title(
                session_id=probe.session_id, title="vf-gate-probe"
            )
            self.turn = ACPTurn(reply="")
            self.message_id = None
            await self.connection.prompt(
                session_id=probe.session_id,
                prompt=[TextContentBlock(text=gate_probe)],
            )
            reply = self.turn.reply.strip()
            if reply != "vf_gate_verified":
                detail = (
                    reply.removeprefix("vf_gate_failed:").strip()
                    or "Codex PreToolUse tool gate probe did not verify"
                )
                raise RuntimeError(detail)
        finally:
            self.turn = ACPTurn(reply="")
            self.message_id = None
            self.tool_inputs.clear()
            if self.supports_close:
                with suppress(Exception):
                    await self.connection.close_session(session_id=probe.session_id)

    async def run(self, config: dict, user_contents: list) -> ACPTurn:
        self.turn = ACPTurn(reply="")
        self.message_id = None
        self.tool_inputs.clear()
        blocks = await self.start(config) if self.session_id is None else []
        blocks.extend(user_content_blocks(user_contents, self.supports_images))
        if not blocks:
            raise ValueError("ACP prompt has no content")
        try:
            self.prompt_task = asyncio.create_task(
                self.connection.prompt(session_id=self.session_id, prompt=blocks)
            )
            response = await self.prompt_task
            self.turn.stop_reason = response.stop_reason
            self.turn.response_metadata = dict(response.field_meta or {})
        except asyncio.CancelledError:
            if self.turn.stop_reason != "cancelled":
                raise
            await self.connection.cancel(session_id=self.session_id)
        finally:
            self.prompt_task = None
        return self.turn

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
        session_id, self.session_id = self.session_id, None
        try:
            if session_id is not None and self.supports_close:
                with suppress(Exception):
                    reply = await self.connection.close_session(session_id=session_id)
                    return dict(getattr(reply, "field_meta", None) or {})
            return {}
        finally:
            await self.stack.aclose()


def user_content_blocks(contents: list, supports_images: bool) -> list:
    """Render one user turn's ordered VF contents as ACP prompt blocks."""
    blocks = []
    for index, content in enumerate(contents):
        if index:
            blocks.append(TextContentBlock(text="\n\n"))
        content = content or ""
        if isinstance(content, str):
            blocks.append(TextContentBlock(text=content))
            continue
        for part in content:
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
    servers = []
    for name, server in config["mcp"].items():
        headers = [HttpHeader(name=k, value=v) for k, v in server["headers"].items()]
        servers.append(
            HttpMcpServer(type="http", name=name, url=server["url"], headers=headers)
        )
    return servers


def _safe_volume_paths(paths: dict[str, str]) -> bool:
    """Check Docker volume paths in the harness's own mount namespace."""
    for path, root in paths.items():
        target = Path(path).resolve()
        if not target.is_relative_to(root) or target.is_fifo():
            return False
    return True


def serve(socket: str, config: dict) -> None:
    """One detached session per harness, including during memory snapshots."""
    # Keep the ACP runner outside the agent cgroup and protected from VM OOM so
    # an OOM-killed agent still returns a structured error to the host.
    set_oom_score_adj(DAEMON_OOM_SCORE_ADJ)
    session = ACPSession()

    async def handle(request: web.Request) -> web.Response:
        operation = request.match_info["operation"]
        body = await request.json()
        try:
            if operation == "prompt":
                turn = await session.run(config, body["user_contents"])
                result = turn.model_dump(mode="json")
            elif operation == "check_paths":
                result = await asyncio.to_thread(_safe_volume_paths, body["paths"])
            elif operation == "steer":
                result = await session.steer(body["message"], body.get("message_id"))
            elif operation == "shutdown":
                result = await session.close()
            else:
                raise ValueError(f"unknown ACP session operation: {operation!r}")
            return web.json_response({"ok": True, "result": result})
        except Exception as error:  # noqa: BLE001 - serialize protocol failures
            traceback.print_exc()
            kind = type(error).__name__
            response = {"ok": False, "error": f"{kind}: {error}", "error_type": kind}
            if isinstance(error, RequestError) and isinstance(error.data, dict):
                response["error"] = error.data.get("details") or str(error)
                response["error_data"] = error.data
            if cgroup_oom_killed(session._oom_kills_before):
                response["error"] = (
                    f"ACP agent OOM-killed by harness memory limit ({response['error']})"
                )
            if operation == "prompt":
                response["result"] = session.turn.model_dump(mode="json")
            return web.json_response(response)

    async def cleanup(app: web.Application) -> None:
        await session.close()

    app = web.Application(client_max_size=128 * 1024 * 1024)
    app.router.add_post("/{operation}", handle)
    app.on_cleanup.append(cleanup)
    Path(f"{socket}.pid").write_text(f"{os.getpid()}\n")
    web.run_app(app, path=socket, print=None, access_log=None, shutdown_timeout=1)


if __name__ == "__main__":
    # Only startup selects the command, gate marker, and credentials.
    with open(sys.argv[1]) as source:
        os.unlink(source.name)
        settings = json.load(source)
    serve(sys.argv[2], settings)
