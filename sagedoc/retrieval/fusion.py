"""Hybrid retrieval: run several retrievers and merge their rankings.

Reciprocal Rank Fusion (RRF): score(page) = sum over retrievers of 1 / (k + rank).
It only uses ranks, so retrievers with very different score scales combine fairly.
"""

from __future__ import annotations

from sagedoc.config import RetrievalConfig
from sagedoc.retrieval.base import Retriever
from sagedoc.types import Page


def rrf(rankings: list[list[Page]], k: int = 60) -> list[tuple[Page, float]]:
    scores: dict[str, float] = {}
    by_uid: dict[str, Page] = {}
    for ranking in rankings:
        for rank, page in enumerate(ranking, start=1):
            scores[page.uid] = scores.get(page.uid, 0.0) + 1.0 / (k + rank)
            by_uid[page.uid] = page
    return sorted(((by_uid[u], s) for u, s in scores.items()), key=lambda x: -x[1])


class HybridRetriever:
    def __init__(self, retrievers: list[Retriever], rrf_k: int = 60, depth: int = 50):
        if not retrievers:
            raise ValueError("Need at least one retriever")
        self.retrievers = retrievers
        self.rrf_k = rrf_k
        self.depth = depth  # how deep each retriever's list goes into the fusion

    def index(self, pages: list[Page]) -> None:
        for r in self.retrievers:
            r.index(pages)

    def search(self, query: str, k: int, exclude: set[str] | None = None) -> list[tuple[Page, float]]:
        exclude = exclude or set()
        rankings = [[p for p, _ in r.search(query, self.depth)] for r in self.retrievers]
        fused = [(p, s) for p, s in rrf(rankings, self.rrf_k) if p.uid not in exclude]
        return fused[:k]


def build_retriever(cfg: RetrievalConfig) -> HybridRetriever:
    rs: list[Retriever] = []
    if cfg.use_bm25:
        from sagedoc.retrieval.bm25 import BM25Retriever

        rs.append(BM25Retriever())
    if cfg.use_dense:
        from sagedoc.retrieval.dense import DenseRetriever

        rs.append(DenseRetriever(cfg.dense_model, device=cfg.dense_device))
    if cfg.visual_rankings:
        from sagedoc.retrieval.precomputed import PrecomputedVisualRetriever

        rs.append(PrecomputedVisualRetriever(cfg.visual_rankings))
    elif cfg.use_visual:
        from sagedoc.retrieval.visual import ColQwenRetriever

        rs.append(ColQwenRetriever(cfg.visual_model))
    return HybridRetriever(rs, rrf_k=cfg.rrf_k)
