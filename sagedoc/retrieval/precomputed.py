"""Visual page rankings computed beforehand (scripts/rank_visual.py), so ColQwen2 need not share the GPU."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from sagedoc.retrieval.base import Retriever
from sagedoc.types import Page


@lru_cache(maxsize=2)
def _load(path: str) -> dict:
    """{question: ranking} per PDF file stem."""
    return {Path(d).stem: {q: r["visual"] for q, r in qs.items()} for d, qs in json.loads(Path(path).read_text()).items()}


class PrecomputedVisualRetriever(Retriever):
    name = "visual"

    def __init__(self, path: str):
        self.table = _load(str(path))
        self.last: list[int] | None = None

    def index(self, pages: list[Page]) -> None:
        self.by_no = {p.page_no: p for p in pages}
        stem = _stem(pages[0])
        if stem not in self.table:
            raise KeyError(f"no precomputed rankings for {stem}")
        self.ranks = self.table[stem]

    def search(self, query: str, k: int) -> list[tuple[Page, float]]:
        # The agent first searches with the original question; a rewritten query reuses that question's ranking.
        self.last = self.ranks.get(query, self.last)
        if self.last is None:
            raise KeyError(f"no precomputed ranking for question: {query[:80]}")
        order = [n for n in self.last if n in self.by_no][:k]
        return [(self.by_no[n], 1.0 / (i + 1)) for i, n in enumerate(order)]


def _stem(page: Page) -> str:
    if not page.pdf_path:
        raise ValueError("precomputed rankings need pages loaded from a PDF")
    return Path(page.pdf_path).stem
