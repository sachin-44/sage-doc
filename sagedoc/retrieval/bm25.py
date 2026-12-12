"""Keyword retrieval over the page text (classic, fast, and a strong baseline for numbers and names)."""

from __future__ import annotations

import numpy as np
from rank_bm25 import BM25Okapi

from sagedoc.retrieval.base import Retriever, tokenize
from sagedoc.types import Page


class BM25Retriever(Retriever):
    name = "bm25"

    def index(self, pages: list[Page]) -> None:
        self.pages = pages
        corpus = [tokenize(p.text) or ["<empty>"] for p in pages]
        self.bm25 = BM25Okapi(corpus)

    def search(self, query: str, k: int) -> list[tuple[Page, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(-scores)[:k]
        return [(self.pages[i], float(scores[i])) for i in order]
