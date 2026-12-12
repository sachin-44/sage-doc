"""SageDoc: the one object you use from scripts, notebooks, the API and the demo.

    sd = SageDoc.from_config("configs/demo.yaml")
    sd.add_pdf("report.pdf")
    res = sd.ask("What was revenue in 2023?", doc_id)   # runs retrieval + look-again loop
    sd.set_threshold(lam)                                  # from calibration
"""

from __future__ import annotations

from pathlib import Path

from sagedoc.agent.loop import LookAgainAgent
from sagedoc.config import Config, ModelConfig, load_config
from sagedoc.ingest.pdf import load_pdf
from sagedoc.models.base import Reader, Verifier
from sagedoc.retrieval.fusion import HybridRetriever, build_retriever
from sagedoc.types import AgentResult, Page


def build_reader(cfg: ModelConfig, spot: bool, seed: int) -> Reader:
    if cfg.backend == "mock":
        from sagedoc.models.mock import MockReader

        return MockReader(seed=seed)
    if cfg.backend == "openai":
        from sagedoc.models.openai_compat import OpenAIReader

        return OpenAIReader(cfg, spot)
    if cfg.backend == "gemini":
        from sagedoc.models.gemini import GeminiReader

        return GeminiReader(cfg, spot)
    from sagedoc.models.local_qwen import QwenReader

    return QwenReader(cfg, spot)


def build_verifier(cfg: ModelConfig, spot: bool, seed: int) -> Verifier:
    if cfg.backend == "mock":
        from sagedoc.models.mock import MockVerifier

        return MockVerifier(seed=seed)
    if cfg.backend == "openai":
        from sagedoc.models.openai_compat import OpenAIVerifier

        return OpenAIVerifier(cfg, spot)
    if cfg.backend == "gemini":
        from sagedoc.models.gemini import GeminiVerifier

        return GeminiVerifier(cfg, spot)
    from sagedoc.models.local_qwen import QwenVerifier

    return QwenVerifier(cfg, spot)


class SageDoc:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.reader = build_reader(cfg.reader, cfg.guard.spotlight, cfg.seed)
        self.verifier = build_verifier(cfg.verifier, cfg.guard.spotlight, cfg.seed)
        self.docs: dict[str, list[Page]] = {}
        self._retrievers: dict[str, HybridRetriever] = {}
        self.threshold: float = 0.0  # 0 = always answer, until calibrated

    @classmethod
    def from_config(cls, path: str | Path | None = None, **overrides) -> "SageDoc":
        return cls(load_config(path, **overrides))

    # ----- documents -----
    def add_pdf(self, path: str | Path) -> str:
        pages = load_pdf(path, self.cfg.ingest.dpi, self.cfg.ingest.ocr, self.cfg.ingest.cache_dir)
        return self.add_pages(pages)

    def add_pages(self, pages: list[Page]) -> str:
        doc_id = pages[0].doc_id
        self.docs[doc_id] = pages
        self._retrievers.pop(doc_id, None)
        if hasattr(self.verifier, "attach_pages"):
            self.verifier.attach_pages([p for ps in self.docs.values() for p in ps])
        return doc_id

    def _retriever(self, doc_ids: list[str], window: tuple[int, ...] | None = None) -> HybridRetriever:
        key = "|".join(sorted(doc_ids)) + (f"@{window[0]}-{window[-1]}" if window else "")
        if key not in self._retrievers:
            if len(self._retrievers) > 8:  # keep memory bounded on long benchmark runs
                self._retrievers.pop(next(iter(self._retrievers)))
            r = build_retriever(self.cfg.retrieval)
            pages = [p for d in doc_ids for p in self.docs[d]]
            if window:
                keep = set(window)
                pages = [p for p in pages if p.page_no in keep]
            r.index(pages)
            self._retrievers[key] = r
        return self._retrievers[key]

    # ----- questions -----
    def run(self, question: str, doc_ids: list[str] | str | None = None,
            page_window: list[int] | None = None) -> AgentResult:
        """Run retrieval + look-again loop. Does NOT apply the threshold (use for calibration).

        page_window: optional 0-based page indices to search (LongDocURL's evaluation setting).
        """
        ids = [doc_ids] if isinstance(doc_ids, str) else (doc_ids or list(self.docs))
        window = tuple(page_window) if page_window else None
        agent = LookAgainAgent(self._retriever(ids, window), self.reader, self.verifier,
                               self.cfg.agent, self.cfg.guard, self.cfg.retrieval)
        return agent.run(question)

    def set_threshold(self, lam: float) -> None:
        self.threshold = lam

    def ask(self, question: str, doc_ids: list[str] | str | None = None) -> AgentResult:
        res = self.run(question, doc_ids)
        res.answered = res.score >= self.threshold
        res.answer = res.draft if res.answered else None
        return res
