"""Worker memory management: hand glibc's freed arenas back to the OS."""

import asyncio
import ctypes

# Resolved once on first use: glibc's malloc_trim, or False where it isn't available.
_malloc_trim: object = None

# Large requests can leave free memory in glibc arenas. Trim occasionally
# after an episode finishes to limit how often we walk those arenas.
_TRIM_EVERY_ROLLOUTS = 16
_rollouts_since_trim = 0


def trim_memory() -> None:
    """Best-effort `malloc_trim(0)` — return glibc's freed arenas to the OS. A no-op off
    glibc (musl, macOS), resolved once and then cached. Walks every arena's free lists, so it
    can block for tens of ms on a large heap — call it off the event loop (see
    `trim_memory_periodically`)."""
    global _malloc_trim
    if _malloc_trim is None:
        try:
            _malloc_trim = ctypes.CDLL("libc.so.6").malloc_trim
        except (OSError, AttributeError):
            _malloc_trim = False
    if _malloc_trim:
        _malloc_trim(0)


async def trim_memory_periodically() -> None:
    """Count finished episodes and periodically call `trim_memory` in a worker
    thread so the heap walk leaves the event loop responsive."""
    global _rollouts_since_trim
    if _malloc_trim is False:
        return
    _rollouts_since_trim += 1
    if _rollouts_since_trim >= _TRIM_EVERY_ROLLOUTS:
        _rollouts_since_trim = 0
        await asyncio.to_thread(trim_memory)
