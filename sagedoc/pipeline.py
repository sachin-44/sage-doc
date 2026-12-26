"""SageDoc: the one object you use from scripts, notebooks, the API and the demo.

    sd = SageDoc.from_config("configs/demo.yaml")
    sd.add_pdf("report.pdf")
    res = sd.ask("What was revenue in 2023?", doc_id)   # answers, or stays silent
    sd.set_limit(0.05)                                     # stricter: at most 5% of questions may get a wrong answer
"""

from __future__ import annotations

from pathlib import Path

from sagedoc.agent.loop import LookAgainAgent, OnStep, is_not_answerable
from sagedoc.calibration.profile import find, scope_notes
from sagedoc.config import Config, ModelConfig, load_config
from sagedoc.ingest.pdf import load_pdf
from sagedoc.models.base import Reader, Verifier
from sagedoc.retrieval.fusion import build_retriever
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
        if cfg.pipeline == "two_look":
            from sagedoc.models.gemma import GemmaReader

            self.reader, self.verifier = GemmaReader(cfg.reader.model), None
        else:
            self.reader = build_reader(cfg.reader, cfg.guard.spotlight, cfg.seed)
            self.verifier = build_verifier(cfg.verifier, cfg.guard.spotlight, cfg.seed)
        self.docs: dict[str, list[Page]] = {}
        self._retrievers: dict = {}
        self.profile = find(cfg)
        self.alpha: float | None = None
        self.threshold: float | None = None  # None = not calibrated: drafts are returned, but never as approved answers
        if self.profile:
            self.set_limit(cfg.calibration.alpha)

    @classmethod
    def from_config(cls, path: str | Path | None = None, **overrides) -> "SageDoc":
        return cls(load_config(path, **overrides))

    # ----- documents -----
    def add_pdf(self, path: str | Path) -> str:
        pages = load_pdf(path, self.cfg.ingest.dpi, self.cfg.ingest.ocr, self.cfg.ingest.cache_dir,
                         render=self.cfg.pipeline == "loop")  # two_look renders the few pages it reads itself
        return self.add_pages(pages)

    def add_pages(self, pages: list[Page]) -> str:
        doc_id = pages[0].doc_id
        self.docs[doc_id] = pages
        self._forget(doc_id)
        return doc_id

    def remove(self, doc_id: str) -> None:
        del self.docs[doc_id]
        self._forget(doc_id)

    def _forget(self, doc_id: str) -> None:
        """Drop every search index that contains this document, also those built over several documents."""
        self._retrievers = {k: v for k, v in self._retrievers.items() if doc_id not in k[0]}
        if hasattr(self.verifier, "attach_pages"):
            self.verifier.attach_pages([p for ps in self.docs.values() for p in ps])

    def _pages(self, doc_ids: list[str], window: tuple[int, ...] | None) -> list[Page]:
        return [p for d in doc_ids for p in self.docs[d] if not window or p.page_no in window]

    def _retriever(self, doc_ids: list[str], window: tuple[int, ...] | None = None):
        key = (tuple(sorted(doc_ids)), window)
        if key not in self._retrievers:
            if len(self._retrievers) > 8:  # keep memory bounded on long benchmark runs
                self._retrievers.pop(next(iter(self._retrievers)))
            pages = self._pages(doc_ids, window)
            if self.cfg.pipeline == "two_look":
                from sagedoc.agent.two_look import PageIndex

                self._retrievers[key] = PageIndex(pages)
            else:
                r = build_retriever(self.cfg.retrieval)
                r.index(pages)
                self._retrievers[key] = r
        return self._retrievers[key]

    # ----- questions -----
    def _where(self, doc_ids, page_window) -> tuple[list[str], tuple[int, ...] | None]:
        return [doc_ids] if isinstance(doc_ids, str) else (doc_ids or list(self.docs)), tuple(page_window) if page_window else None

    def run(self, question: str, doc_ids: list[str] | str | None = None,
            page_window: list[int] | None = None, on_step: OnStep = None) -> AgentResult:
        """Run retrieval + look-again loop. Does NOT apply the threshold (use for calibration).

        page_window: optional 0-based page indices to search (LongDocURL's evaluation setting).
        on_step: called with every step as soon as it is finished.
        """
        index = self._retriever(*self._where(doc_ids, page_window))
        if self.cfg.pipeline == "two_look":
            from sagedoc.agent.two_look import TwoLookAgent

            return TwoLookAgent(index, self.reader, self.cfg).run(question, on_step)
        return LookAgainAgent(index, self.reader, self.verifier, self.cfg.agent, self.cfg.guard, self.cfg.retrieval).run(question, on_step)

    def set_threshold(self, lam: float) -> None:
        """A threshold of your own, for example from `scripts/calibrate.py`. Replaces the profile's limit."""
        self.threshold, self.alpha = lam, None

    def set_limit(self, alpha: float) -> None:
        """Use the calibrated threshold for this share of questions that may get a wrong answer."""
        self.threshold, self.alpha = self._calibrated(alpha), alpha

    def _calibrated(self, alpha: float) -> float:
        if not self.profile:
            raise ValueError("This configuration has no calibration profile, so it has no risk limits.")
        return self.profile.threshold(alpha)

    def ask(self, question: str, doc_ids: list[str] | str | None = None, page_window: list[int] | None = None,
            on_step: OnStep = None, alpha: float | None = None) -> AgentResult:
        """Answer, or stay silent if the score is under the threshold. alpha: another calibrated limit, for this question only."""
        lam, alpha = (self.threshold, self.alpha) if alpha is None else (self._calibrated(alpha), alpha)
        res = self.run(question, doc_ids, page_window, on_step)
        if lam is None:
            return res
        res.threshold, res.alpha = lam, alpha
        res.answered = res.score >= lam and not is_not_answerable(res.draft)
        res.status = "answered" if res.answered else "abstained"
        res.answer = res.draft if res.answered else None
        if alpha is not None:
            res.notes += scope_notes(self.profile, self._pages(*self._where(doc_ids, page_window)), res.evidence)
        return res
