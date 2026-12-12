"""Dense text retrieval with bge-m3 (meaning-based, catches paraphrases BM25 misses).

Optional: pip install sentence-transformers
Embeddings are cached per document in `cache_dir`, so a run on a GPU (Kaggle) can be reused
on a laptop, and re-runs cost nothing.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from sagedoc.retrieval.base import Retriever
from sagedoc.types import Page


class DenseRetriever(Retriever):
    name = "dense"

    def __init__(self, model_name: str = "BAAI/bge-m3", device: str | None = None, max_seq_length: int = 512,
                 cache_dir: str | None = "data/emb_cache/bge-m3"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)
        self.model.max_seq_length = max_seq_length
        self.cache = Path(cache_dir) if cache_dir else None
        if self.cache:
            self.cache.mkdir(parents=True, exist_ok=True)

    def _key(self, pages: list[Page]) -> Path | None:
        if not self.cache:
            return None
        h = hashlib.sha1("|".join(f"{p.uid}:{len(p.text)}" for p in pages).encode()).hexdigest()[:16]
        return self.cache / f"{pages[0].doc_id}-{h}-{self.model.max_seq_length}.npy"

    def index(self, pages: list[Page]) -> None:
        self.pages = pages
        key = self._key(pages)
        if key and key.exists():
            self.emb = np.load(key)
            return
        texts = [p.text or " " for p in pages]
        self.emb = self.model.encode(texts, normalize_embeddings=True, batch_size=16, show_progress_bar=False)
        if key:
            np.save(key, self.emb)

    def search(self, query: str, k: int) -> list[tuple[Page, float]]:
        q = self.model.encode([query], normalize_embeddings=True)[0]
        scores = self.emb @ q
        order = np.argsort(-scores)[:k]
        return [(self.pages[i], float(scores[i])) for i in order]
