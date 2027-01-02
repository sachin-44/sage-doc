"""One hosted model, at most two looks: four pages first, and six pages if the first answer is a refusal.

The score is the chance that the model states, with ties broken by how many of the answer's words stand on one page.
The steps, prompt and score are those of scripts/second_system.py, whose output format all 1,266 calibration records share.
With `agent.confirm`, a first answer is asked for again on the same pages. If the second draft differs, or the answer only came
after a refusal, the score is 0, so the answer is never approved. Otherwise the score is the mean of both drafts.
This option is off and has no calibration: it did not pass its test (docs/PROTOCOL_3.md).
"""

from __future__ import annotations

import pypdfium2 as pdfium
from rank_bm25 import BM25Okapi

from sagedoc.agent.loop import OnStep, is_not_answerable
from sagedoc.agent.views import _paint
from sagedoc.config import Config
from sagedoc.guard.injection import find_instructions, instruction_boxes
from sagedoc.ingest.pdf import locate_text
from sagedoc.models.gemma import GemmaReader
from sagedoc.retrieval.base import tokenize
from sagedoc.types import PDFIUM, Action, AgentResult, Claim, EvidenceItem, Page, Step


def words_on_page(answer: str, words: list[str]) -> float:
    """Share of the answer's words that stand on this page."""
    t, have = tokenize(answer), set(words)
    return round(sum(x in have for x in t) / len(t), 3) if t else 0.0


def score_of(answer: str, chance: float, on_page: float) -> float:
    """Between 0 and 1. A refusal scores 0, so it is never shown as an answer."""
    return 0.0 if is_not_answerable(answer) else (chance + on_page / 2) / 100.5


class PageIndex:
    """Keyword search in the order the calibration records used: best score first, then page order."""

    def __init__(self, pages: list[Page]):
        self.pages, self.words = pages, [tokenize(p.text) or ["<empty>"] for p in pages]
        self.bm25 = BM25Okapi(self.words)

    def best(self, question: str, k: int) -> list[int]:
        s = self.bm25.get_scores(tokenize(question))
        return sorted(range(len(self.pages)), key=lambda i: (-s[i], i))[:k]


class TwoLookAgent:
    def __init__(self, index: PageIndex, reader: GemmaReader, cfg: Config):
        self.index, self.reader, self.cfg, self.notes = index, reader, cfg, []

    def _evidence(self, i: int) -> EvidenceItem:
        page = self.index.pages[i]
        item = EvidenceItem(page=page)
        found = find_instructions(page.text, follow=True) if self.cfg.guard.heuristic_filter else []
        if found:
            item.mask_boxes = instruction_boxes(page, found)
            if item.mask_boxes:
                item.removed_text = [f.text for f in found]
            else:  # a scan: OCR reads the sentence, but not where it stands
                self.notes.append(f"Page {page.page_no + 1} has text that looks like a planted instruction. It could not be painted over, so check this answer.")
        return item

    def _image(self, item: EvidenceItem):
        page, px = item.page, self.cfg.reader.max_image_side
        if page.pdf_path:  # rendered at the exact size, as in the calibration runs
            with PDFIUM:
                pg = pdfium.PdfDocument(page.pdf_path)[page.page_no]
                img = pg.render(scale=px / max(pg.get_size())).to_pil()
        else:
            img = page.load_image().copy()
            img.thumbnail((px, px))
        return _paint(img, item.mask_boxes, None)

    def _look(self, question: str, top: list[int], E: list[EvidenceItem], temperature: float = 0.0) -> tuple[str, float, int]:
        got = self.reader.answers(question, [self._image(e) for e in E], temperature)
        draft, chance = (got[0]["answer"], got[0]["chance"]) if got else ("Not answerable", 0.0)
        shares = [words_on_page(draft, self.index.words[i]) for i in top]
        best = max(range(len(top)), key=shares.__getitem__)
        return draft, score_of(draft, chance, shares[best]), best

    def run(self, question: str, on_step: OnStep = None) -> AgentResult:
        r, steps = self.cfg.retrieval, []
        top = self.index.best(question, r.top_k + r.more_k)
        E = [self._evidence(i) for i in top[: r.top_k]]

        def look(action: Action, detail: str, temperature: float = 0.0):
            draft, score, best = self._look(question, top[: len(E)], E, temperature)
            steps.append(Step(action, detail, score, draft))
            if on_step:
                on_step(steps[-1])
            return draft, score, best

        draft, score, best = look(Action.ANSWER, "initial draft")
        if is_not_answerable(draft) and len(top) > len(E):
            new = [self._evidence(i) for i in top[len(E):]]
            E += new
            draft, score, best = look(Action.RETRIEVE_MORE, f"retrieved {[e.page.uid for e in new]}")
            if self.cfg.agent.confirm:
                score = 0.0
        elif self.cfg.agent.confirm and not is_not_answerable(draft):
            again, second, _ = look(Action.CONFIRM, "second draft from the same pages", 1.0)
            score = (score + second) / 2 if again.strip().lower() == draft.strip().lower() else 0.0
        cites = [] if is_not_answerable(draft) else [Claim(draft, score, E[best].uid, locate_text(E[best].page, draft))]
        return AgentResult(question=question, answer=None, draft=draft, score=score, answered=False, steps=steps, evidence=E,
                           citations=cites, blocked_injections=[e.uid for e in E if e.removed_text], notes=self.notes)
