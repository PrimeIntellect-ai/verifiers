"""Host-side MCP toolset exposing an offline web search & fetch daemon to air-gapped rollouts."""

from __future__ import annotations

import os
from typing import Any

import httpx
from pydantic import Field

from verifiers.v1.mcp.toolset import SharedToolsetConfig, Toolset
from verifiers.v1.state import State
from verifiers.v1.utils.decorators import tool


class OfflineWebToolsetConfig(SharedToolsetConfig):
    """Configuration for the host-side offline web MCP toolset.

    Runs on the evaluator host (`SubprocessConfig()` by default) and talks to a
    stateless read-only `offline-web` HTTP daemon (`POST /search`, `POST /fetch`,
    `POST /find_in_page`), allowing agent sandboxes to stay completely air-gapped
    (`allow=[]` / `boot_offline=True`) while retaining fast web search & fetch.
    """

    endpoint: str = ""
    """HTTP base URL of the offline-web daemon (falls back to ``OFFLINE_WEB_URL``)."""
    as_of: str | None = None
    """Optional ISO date cutoff (``YYYY-MM-DD``) sent with every request. The host
    daemon enforces its own policy cutoff fail-closed."""
    request_timeout: float = Field(15.0, gt=0)
    default_num_results: int = Field(10, ge=1, le=50)
    default_max_chars: int = Field(12_000, ge=256, le=100_000)


class OfflineWebToolset(Toolset[OfflineWebToolsetConfig, State]):
    """Read-only offline web search, fetch, and in-page search over MCP.

    Exposes three tools (`web_search`, `web_fetch`, `find_in_page`) with strictly
    zero live-network fallback on cache miss.
    """

    def __init__(self, config: OfflineWebToolsetConfig | None = None) -> None:
        super().__init__(config or OfflineWebToolsetConfig())
        self._base_url: str = ""
        self._client: httpx.AsyncClient | None = None

    async def setup(self) -> None:
        endpoint = (
            self.config.endpoint.strip()
            or os.environ.get("OFFLINE_WEB_URL", "").strip()
        )
        if not endpoint:
            raise ValueError(
                "OfflineWebToolset requires `endpoint` or OFFLINE_WEB_URL in the environment"
            )
        self._base_url = endpoint.rstrip("/")
        self._client = httpx.AsyncClient(
            timeout=self.config.request_timeout,
            trust_env=False,
        )

    async def teardown(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _require_client(self) -> httpx.AsyncClient:
        if self._client is None:
            raise RuntimeError(
                "OfflineWebToolset.setup() must be called before tool use"
            )
        return self._client

    def _with_cutoff(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.config.as_of:
            payload["as_of"] = self.config.as_of
        return payload

    @tool
    async def web_search(
        self,
        query: str,
        num_results: int | None = None,
        domain: str | None = None,
    ) -> str:
        """Search the offline web index. Supports ``site:example.com`` or ``domain`` filtering."""
        client = self._require_client()
        limit = (
            self.config.default_num_results
            if num_results is None
            else max(1, min(int(num_results), 50))
        )
        payload = self._with_cutoff(
            {"query": query, "num_results": limit, "domain": domain}
        )
        try:
            resp = await client.post(f"{self._base_url}/search", json=payload)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:  # noqa: BLE001 - surface tool failure cleanly to agent
            return (
                f"Offline web_search failed ({exc}). Try again or rephrase the query."
            )

        results = data.get("results") or []
        if not results:
            return f'No offline results found for query: "{query}". Try broader or alternative terms.'

        lines = [f'Offline search results for "{query}" ({len(results)} hits):']
        for i, hit in enumerate(results, start=1):
            title = (hit.get("title") or "").strip() or "Untitled"
            url = (hit.get("url") or "").strip()
            meta = [
                p
                for p in (hit.get("domain") or hit.get("source"), hit.get("date"))
                if p
            ]
            header = f"{i}. **{title}**" + (f" ({' | '.join(meta)})" if meta else "")
            snippet = (hit.get("snippet") or "").strip()
            block = [header]
            if url:
                block.append(f"   URL: {url}")
            if snippet:
                block.append(f"   {snippet}")
            lines.append("\n".join(block))
        return "\n\n".join(lines)

    @tool
    async def web_fetch(
        self,
        url: str,
        max_chars: int | None = None,
        offset: int = 0,
    ) -> str:
        """Fetch a cached page from the offline web snapshot. No live network fallback."""
        client = self._require_client()
        cap = (
            self.config.default_max_chars
            if max_chars is None
            else max(256, min(int(max_chars), 100_000))
        )
        off = max(0, int(offset))
        payload = self._with_cutoff({"url": url, "max_chars": cap, "offset": off})
        try:
            resp = await client.post(f"{self._base_url}/fetch", json=payload)
            if resp.status_code not in (200, 404):
                resp.raise_for_status()
            data = resp.json()
        except Exception as exc:  # noqa: BLE001 - surface tool failure cleanly to agent
            return f"Offline web_fetch failed for {url} ({exc})."

        if not data.get("found"):
            err = data.get("error") or (
                "URL not found in offline web snapshot. Live network access is disabled."
            )
            return f"Fetch failed for {url}: {err}"

        title = (data.get("title") or "").strip() or url
        resolved_url = (data.get("url") or url).strip()
        content = data.get("content") or ""
        header = f"# {title}\nURL: {resolved_url}\n"
        if data.get("truncated"):
            next_off = int(data.get("offset", off)) + len(content)
            total = int(data.get("total_chars", next_off))
            footer = (
                f"\n\n[Showing chars {off}..{next_off} of {total}. "
                f"Call web_fetch(url=..., offset={next_off}) or find_in_page(url=..., pattern=...) for more.]"
            )
        else:
            footer = ""
        return f"{header}\n{content}{footer}"

    @tool
    async def find_in_page(
        self,
        url: str,
        pattern: str,
        max_matches: int = 20,
        regex: bool = False,
    ) -> str:
        """Search inside an offline cached page for a literal string or regex pattern."""
        client = self._require_client()
        payload = self._with_cutoff(
            {
                "url": url,
                "pattern": pattern,
                "max_matches": max(1, min(int(max_matches), 50)),
                "regex": bool(regex),
            }
        )
        try:
            resp = await client.post(f"{self._base_url}/find_in_page", json=payload)
            if resp.status_code not in (200, 404):
                resp.raise_for_status()
            data = resp.json()
        except Exception as exc:  # noqa: BLE001 - surface tool failure cleanly to agent
            return f"Offline find_in_page failed for {url} ({exc})."

        if not data.get("found"):
            err = data.get("error") or "URL not found in offline web snapshot."
            return f"find_in_page failed for {url}: {err}"
        if data.get("error"):
            return f"find_in_page error for {url}: {data['error']}"
        matches = data.get("matches") or []
        if not matches:
            return f'No matches for "{pattern}" in {url}.'
        total = int(data.get("total_matches", len(matches)))
        lines = [f'Found {total} match(es) for "{pattern}" in {url}:']
        for i, m in enumerate(matches, start=1):
            lines.append(
                f"{i}. [line {m.get('line_number', '?')}, offset {m.get('char_offset', '?')}] "
                f"{m.get('excerpt', '')}"
            )
        return "\n".join(lines)


if __name__ == "__main__":
    OfflineWebToolset.run()
