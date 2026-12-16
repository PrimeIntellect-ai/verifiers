"""Authenticated tool and worker requests from programs in the harness image."""

import asyncio
import struct

import httpx

# Stream frames carry a sequence number and byte count in network order.
STREAM_HEADER = struct.Struct("!QI")
STREAM_READY = 1 << 63
STREAM_ERROR = (1 << 64) - 1


class SessionClient(httpx.AsyncClient):
    def __init__(
        self, url: str, secret: str, *, timeout: float | None = None, **options
    ):
        super().__init__(
            base_url=url,
            headers={"Authorization": f"Bearer {secret}"},
            # A tool can keep running in the workspace until its own deadline.
            timeout=httpx.Timeout(timeout, connect=5),
            # Only a shared HTTPS tunnel needs the evaluator's proxy settings.
            # Keep loopback and Docker host calls off any configured proxy.
            trust_env=url.startswith("https://"),
            **options,
        )

    async def rpc(self, route: str, **body) -> dict:
        # The session deduplicates retries by tool call ID or worker input sequence.
        for attempt in range(4):
            try:
                response = await self.post(route, json=body)
                return response.raise_for_status().json()
            except httpx.TransportError:
                if attempt == 3:
                    raise
                await asyncio.sleep(0.2 * (attempt + 1))
        raise AssertionError("unreachable")

    async def tool(self, call_id: str, name: str | None, arguments: object) -> dict:
        return await self.rpc(
            "tool", tool_call_id=call_id, name=name, arguments=arguments
        )
