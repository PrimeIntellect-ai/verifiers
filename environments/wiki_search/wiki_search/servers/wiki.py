import re
import sqlite3

import verifiers.v1 as vf

DATASET = "willcb/rare-wiki-pages"
_WORD_RE = re.compile(r"\w+")


class WikiSearchToolset(vf.Toolset[vf.SharedToolsetConfig]):
    """Read-only wiki tools sharing a corpus and SQLite FTS5 index per server."""

    TOOL_PREFIX = "wiki"  # the model sees `wiki_search_pages` / `wiki_view_sections` / `wiki_read_section`

    async def setup(self) -> None:
        from datasets import load_dataset

        rows = load_dataset(DATASET, split="train")
        self.pages = {
            r["id"]: {"title": r["title"], "content": r["content"]} for r in rows
        }
        self._db = sqlite3.connect(":memory:")
        self._db.execute(
            "CREATE VIRTUAL TABLE pages_fts USING fts5("
            "page_id UNINDEXED, title, content, tokenize='porter unicode61')"
        )
        self._db.executemany(
            "INSERT INTO pages_fts (page_id, title, content) VALUES (?, ?, ?)",
            ((pid, p["title"], p["content"]) for pid, p in self.pages.items()),
        )

    @staticmethod
    def _norm(text: str) -> str:
        """lowercase, spaces -> underscores (section ids)."""
        return text.strip().lower().replace(" ", "_")

    @vf.tool
    def search_pages(self, query: str) -> list[dict]:
        """Search the wiki for the 10 most relevant pages. Returns
        `[{page_id, title}, ...]` — pass a page_id to view_sections."""
        tokens = _WORD_RE.findall(query)
        if not tokens:
            return []
        fts_query = " OR ".join(f'"{t}"' for t in tokens)
        rows = self._db.execute(
            "SELECT page_id, title FROM pages_fts "
            "WHERE pages_fts MATCH ? "
            "ORDER BY bm25(pages_fts, 0.0, 5.0, 1.0) LIMIT 10",
            (fts_query,),
        ).fetchall()
        return [{"page_id": pid, "title": title} for pid, title in rows]

    @vf.tool
    def view_sections(self, page_id: str) -> list[dict]:
        """List a page's sections. Returns `[{section_id, section_name}, ...]` — pass a
        section_id to read_section."""
        content = self.pages[page_id]["content"]
        sections = [
            {
                "section_id": f"{page_id}:{self._norm(line.lstrip('#').strip())}",
                "section_name": line.lstrip("#").strip(),
            }
            for line in content.split("\n")
            if line.startswith("#")
        ]
        return sections or [
            {"section_id": f"{page_id}:full", "section_name": "Full Page"}
        ]

    @vf.tool
    def read_section(self, section_id: str) -> str:
        """Read the text of a section (`page_id:section`; use `page_id:full` for all)."""
        page_id, section = section_id.split(":", 1)
        content = self.pages[page_id]["content"]
        if section == "full":
            return content
        lines = content.split("\n")
        start = end = None
        for i, line in enumerate(lines):
            if line.startswith("#"):
                if self._norm(line.lstrip("#").strip()) == section and start is None:
                    start = i
                elif start is not None:
                    end = i
                    break
        if start is None:
            return f"Section not found: {section_id}"
        return "\n".join(lines[start : end or len(lines)])


if __name__ == "__main__":
    WikiSearchToolset.run()
