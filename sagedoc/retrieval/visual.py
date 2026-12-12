"""Visual page retrieval with ColQwen2 (ColPali family).

It embeds the page *image* into many small vectors (one per image patch) and
scores a query by late interaction (MaxSim): for every query token take the
best-matching patch, then sum. This keeps charts, tables and layout that OCR loses.

Optional: pip install colpali-engine torch. Needs a GPU for reasonable speed;
precompute embeddings on Kaggle/Colab and save them with `save()`.
"""

from __future__ import annotations

from pathlib import Path

from sagedoc.retrieval.base import Retriever
from sagedoc.types import Page


_MODELS: dict[tuple, tuple] = {}


class ColQwenRetriever(Retriever):
    name = "visual"

    def __init__(self, model_name: str = "vidore/colqwen2-v1.0", device: str | None = None, batch_size: int = 4):
        import torch
        from colpali_engine.models import ColQwen2, ColQwen2Processor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # T4 has no bfloat16: use float16 on GPU. One model per process, shared by all retrievers.
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        key = (model_name, self.device)
        if key not in _MODELS:
            _MODELS[key] = (ColQwen2.from_pretrained(model_name, torch_dtype=dtype, device_map=self.device).eval(),
                            ColQwen2Processor.from_pretrained(model_name))
        self.model, self.processor = _MODELS[key]
        self.batch_size = batch_size

    def index(self, pages: list[Page]) -> None:
        self.pages = pages
        self.emb = []
        for i in range(0, len(pages), self.batch_size):
            imgs = [p.load_image() for p in pages[i : i + self.batch_size]]
            batch = self.processor.process_images(imgs).to(self.model.device)
            with self.torch.no_grad():
                self.emb.extend(list(self.model(**batch).cpu()))

    def search(self, query: str, k: int) -> list[tuple[Page, float]]:
        batch = self.processor.process_queries([query]).to(self.model.device)
        with self.torch.no_grad():
            q = self.model(**batch).cpu()
        scores = self.processor.score_multi_vector(q, self.emb)[0]
        top = self.torch.topk(scores, min(k, len(self.pages)))
        return [(self.pages[i], float(s)) for s, i in zip(top.values.tolist(), top.indices.tolist())]

    def save(self, path: str | Path) -> None:
        self.torch.save({"uids": [p.uid for p in self.pages], "emb": self.emb}, path)

    def load(self, path: str | Path, pages: list[Page]) -> None:
        blob = self.torch.load(path)
        by_uid = {p.uid: p for p in pages}
        self.pages = [by_uid[u] for u in blob["uids"]]
        self.emb = blob["emb"]
