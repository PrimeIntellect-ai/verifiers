import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import verifiers.v1 as vf

DATASET = "willcb/rare-wiki-pages"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "d13954661f83248295ba75c1ed411eef3b7b936e"


class WikiSearchToolset(vf.Toolset[vf.SharedToolsetConfig]):
    """Read-only wiki tools sharing a corpus and MiniLM title index per server."""

    TOOL_PREFIX = "wiki"  # the model sees `wiki_search_pages` / `wiki_view_sections` / `wiki_read_section`

    async def setup(self) -> None:
        import fastembed
        import numpy as np
        from datasets import load_dataset
        from filelock import FileLock
        from huggingface_hub import snapshot_download

        rows = load_dataset(DATASET, split="train")
        self.pages = {
            r["id"]: {"title": r["title"], "content": r["content"]} for r in rows
        }

        cache = Path(
            os.environ.get("WIKI_SEARCH_CACHE", Path.home() / ".cache" / "wiki_search")
        )
        cache.mkdir(parents=True, exist_ok=True)
        model_dir = snapshot_download(
            "Qdrant/all-MiniLM-L6-v2-onnx", revision=MODEL_REVISION, cache_dir=cache
        )
        self.embedder = fastembed.TextEmbedding(MODEL, specific_model_path=model_dir)
        self.page_ids = list(self.pages)
        titles = [self.pages[pid]["title"] for pid in self.page_ids]
        inputs = [MODEL, MODEL_REVISION, fastembed.__version__, titles]
        key = hashlib.sha256(json.dumps(inputs).encode()).hexdigest()
        index = cache / f"titles-{key}.npy"
        # Only one worker builds the index. Publish atomically in case it is interrupted.
        with FileLock(index.with_suffix(".lock")):
            if index.exists():
                self.embeddings = np.load(index)
            else:
                self.embeddings = np.stack(list(self.embedder.embed(titles)))
                with TemporaryDirectory(dir=cache) as tmp:
                    path = Path(tmp) / index.name
                    np.save(path, self.embeddings)
                    path.replace(index)

    @staticmethod
    def _norm(text: str) -> str:
        """lowercase, spaces -> underscores (section ids)."""
        return text.strip().lower().replace(" ", "_")

    @vf.tool
    def search_pages(self, query: str) -> list[dict]:
        """Search the wiki for the 10 most relevant pages (by title). Returns
        `[{page_id, title}, ...]` — pass a page_id to view_sections."""
        # MiniLM returns unit vectors. Exact cosine search is cheap for ~2,600 titles.
        (vector,) = self.embedder.query_embed(query)
        scores = self.embeddings @ vector
        matches = [self.page_ids[i] for i in (-scores).argsort()[:10]]
        return [{"page_id": pid, "title": self.pages[pid]["title"]} for pid in matches]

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
