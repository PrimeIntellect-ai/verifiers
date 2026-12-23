"""Workspace clients for approved calls from the built-in chat loop."""

import asyncio
import base64
import json
import math
import re

from verifiers.v1.harnesses.utils.compaction import TOOL_OUTPUT_MAX_BYTES
from verifiers.v1.harnesses.utils.execution_bridge import Bridge, pack, packets
from verifiers.v1.runtimes.session_client import SessionClient

# Give process substitutions half a second to finish, then drain any remaining
# output in the workspace so a background writer can continue without SIGPIPE.
_DRAIN_BACKGROUND = r"""
cat=$(command -pv cat) || exec "$@"
relay() {
    set +e
    "$cat" <&0 &
    copy=$!
    trap 'kill "$copy" 2>/dev/null; wait "$copy" 2>/dev/null; exec "$cat" >/dev/null 2>&1' USR1
    wait "$copy"
}
# Keep the two streams separate. Only the command should inherit both writers.
exec 3> >(relay)
out=$!
exec 4> >(relay 3>&- >&2)
err=$!
status=0
"$@" >&3 2>&4 3>&- 4>&- || status=$?
exec 3>&- 4>&-
for _ in {1..10}; do
    kill -0 "$out" "$err" 2>/dev/null || exit "$status"
    command -p sleep .05
done
if kill -USR1 "$out" "$err" 2>/dev/null; then
    echo '[A background process is still running. Later output is omitted.]' >&2
fi
exit "$status"
"""


class _Output:
    """Keep the head and tail of each stream without buffering the whole result."""

    def __init__(self):
        self.data = bytearray()
        self.size = 0

    def append(self, chunk: bytes) -> None:
        self.size += len(chunk)
        self.data.extend(chunk)
        half = TOOL_OUTPUT_MAX_BYTES // 2
        del self.data[half:-half]

    def text(self) -> str:
        if self.size > len(self.data):
            note = f"\n[... output truncated from {self.size} bytes ...]\n".encode()
            keep = (TOOL_OUTPUT_MAX_BYTES - len(note)) // 2
            self.data[keep:-keep] = note
        return self.data.decode(errors="replace")


async def run_browser(client: SessionClient, arguments: dict) -> str:
    code = arguments.get("code")
    if not isinstance(code, str):
        return "error: expected a browser call with a string code argument"

    async def collect(stream: str) -> str:
        output = _Output()
        async for chunk in bridge.chunks(stream):
            output.append(chunk)
        return output.text()

    try:
        async with asyncio.timeout(3600), Bridge(client).open("browser") as bridge:
            async with asyncio.TaskGroup() as tasks:
                stdout = tasks.create_task(collect("stdout"))
                stderr = tasks.create_task(collect("stderr"))
                # Each worker reads one JSON line. Only its Chromium session persists.
                await bridge.write(json.dumps(code).encode() + b"\n")
                await bridge.rpc("wait")
            return stdout.result() + stderr.result() or "(no output)"
    except TimeoutError:
        return "error: browser command timed out"


async def run_bash(client: SessionClient, arguments: dict) -> str:
    command = arguments.get("command")
    cwd = arguments.get("cwd", ".")
    timeout = arguments.get("timeout", 300)
    if not isinstance(command, str) or not isinstance(cwd, str):
        return "error: expected a string command and optional string cwd"
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout < 0:
        return "error: expected a nonnegative timeout in seconds"

    # Linux caps the length of each argument. Parse a large script as one
    # compound command so that reads from stdin cannot consume the script.
    script = command.encode()
    argv = ["bash", "-c", command]
    stdin = b""
    if len(script) > 65536:
        argv = ["bash", "-s"]
        stdin = b"{ :\n" + script + b"\n\n} </dev/null\nexit $?\n"
    if re.search(r"(?<![&<>])&(?![&>])|[<>]\(", command):
        argv = ["bash", "-c", _DRAIN_BACKGROUND, "vf-shell", *argv]

    # The worker already starts in the task's working directory, even without a mount.
    launch = pack({"argv": argv, "cwd": cwd or "."})
    if stdin:
        launch += pack({"stdin": base64.b64encode(stdin).decode()})
    stdout, stderr = _Output(), _Output()
    status = None
    try:
        async with (
            asyncio.timeout(timeout or None),
            Bridge(client).open("process") as bridge,
            asyncio.TaskGroup() as tasks,
        ):
            await bridge.connect_stderr(tasks)
            await bridge.write(launch + b'{"eof":true}\n')
            async for event in packets(bridge.chunks("stdout")):
                if "exit" in event:
                    status = event["exit"]
                elif "error" in event:
                    return f"error: {event['error']}"
                elif "stdout" in event:
                    stdout.append(base64.b64decode(event["stdout"], validate=True))
                else:
                    stderr.append(base64.b64decode(event["stderr"], validate=True))
    except TimeoutError:
        return f"error: command timed out after {timeout:g} seconds"
    if status is None:
        raise RuntimeError("workspace exited without reporting status")
    content = stdout.text() + stderr.text()
    if status:
        content += f"\n[Command finished with exit code {status}]"
    return content
