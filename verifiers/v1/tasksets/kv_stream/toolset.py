"""Strictly read-once forward-only MCP streaming toolset for `kv-stream`."""

from __future__ import annotations

import json
from typing import Any

import verifiers.v1 as vf
from pydantic import Field


class StreamState(vf.State):
    cursor: int = 0
    total_chunks: int = 0
    completed_stream: bool = False


class StreamToolsetConfig(vf.ToolsetConfig):
    pass


class StreamToolset(vf.Toolset[StreamToolsetConfig, StreamState]):
    """Exposes a strictly forward-only, read-once chunk stream (`stream_next_chunk`).

    Once a chunk has been delivered into the conversation, the toolset NEVER re-serves it.
    Combined with `StatelessKVPythonHarness` (no disk, no cross-turn RAM), the agent's live
    GPU KV cache is the ONLY memory across turns.
    """

    TOOL_PREFIX = "stream"

    async def setup_task(self, task: Any) -> None:
        self._chunks: list[dict[str, Any]] = list(task.chunks)

    @vf.tool
    def next_chunk(self) -> str:
        """Advance the stream and return the next chunk (strictly read-once; cannot seek back)."""
        chunks = getattr(self, "_chunks", [])
        total = len(chunks)
        self.state.total_chunks = total
        idx = int(self.state.cursor)
        if idx >= total:
            self.state.completed_stream = True
            return json.dumps(
                {
                    "eof": True,
                    "chunks_read": idx,
                    "total_chunks": total,
                    "message": "End of stream reached. Return your final JSON answer inside <answer>...</answer>.",
                }
            )
        chunk = chunks[idx]
        self.state.cursor = idx + 1
        if self.state.cursor >= total:
            self.state.completed_stream = True
        return str(chunk["body"])

    @vf.tool
    def status(self) -> str:
        """Return stream progress (`chunks_read`, `total_chunks`, `remaining`) without re-sending content."""
        total = len(getattr(self, "_chunks", []))
        cur = int(self.state.cursor)
        return json.dumps(
            {
                "chunks_read": cur,
                "total_chunks": total,
                "remaining": max(0, total - cur),
                "eof": cur >= total,
            }
        )


__all__ = ["StreamState", "StreamToolset", "StreamToolsetConfig"]


if __name__ == "__main__":
    StreamToolset.run()
