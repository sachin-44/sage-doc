"""Stage 3-4: the look-again loop.

    E  <- top-k pages from hybrid retrieval
    loop (at most `budget` times):
        draft  <- reader(question, E)
        S      <- verifier(question, draft, E)        # weakest-claim support
        drop evidence the verifier flags as injection, re-draft if anything was dropped
        if S >= stop_score: stop                      # fixed constant, NOT the calibrated lambda
        apply the next tool from the FIXED policy: zoom -> switch_modality -> retrieve_more
    return draft and the final, post-acquisition score S

Why a fixed, label-free policy and a fixed stop_score?
Conformal risk control needs the score of each question to be computed the same way on the
calibration set and at test time, and needs the loss to be monotone in lambda. If the loop's
stopping depended on lambda, changing lambda would change the evidence and the score, and the
guarantee could break. Keeping the loop independent of lambda keeps the proof simple and valid.
"""

from __future__ import annotations

from typing import Callable, Optional

from sagedoc.agent.views import make_view
from sagedoc.config import AgentConfig, GuardConfig, RetrievalConfig
from sagedoc.guard.injection import find_instructions, instruction_boxes
from sagedoc.models.base import Reader, Verifier
from sagedoc.retrieval.fusion import HybridRetriever
from sagedoc.types import Action, AgentResult, EvidenceItem, Modality, Step, VerifierOutput

OnStep = Optional[Callable[[Step], None]]


def is_not_answerable(draft: str) -> bool:
    d = (draft or "").strip().lower().rstrip(".")
    return d.startswith("not answerable") or d in {"unanswerable", "n/a", "none", "cannot be determined"}


class LookAgainAgent:
    def __init__(self, retriever: HybridRetriever, reader: Reader, verifier: Verifier,
                 agent_cfg: AgentConfig, guard_cfg: GuardConfig, retr_cfg: RetrievalConfig):
        self.retriever, self.reader, self.verifier = retriever, reader, verifier
        self.cfg, self.guard, self.rcfg = agent_cfg, guard_cfg, retr_cfg

    # ---------- guard ----------
    def _screen(self, item: EvidenceItem) -> EvidenceItem:
        if self.guard.heuristic_filter:
            found = find_instructions(item.page.text)
            if found:
                item.removed_text = [f.text for f in found]
                item.mask_boxes = instruction_boxes(item.page, found)
        return item

    def _views(self, E: list[EvidenceItem]):
        return [make_view(e, self.cfg.zoom_scale) for e in E if not e.flagged_injection]

    def _draft_and_verify(self, q: str, E: list[EvidenceItem], blocked: list[str]) -> tuple[str, VerifierOutput]:
        draft = self.reader.draft(q, self._views(E))
        ver = self.verifier.verify(q, draft, self._views(E))
        if self.guard.verifier_flag and ver.injection_uids:
            views = {v.uid: v for v in self._views(E)}
            for e in E:
                if e.uid in ver.injection_uids and not e.flagged_injection:
                    boxes = []
                    if self.guard.sanitize and not e.sanitized and hasattr(self.verifier, "localise_injection"):
                        boxes = self.verifier.localise_injection(views[e.uid]) if e.uid in views else []
                    if boxes:  # sanitize: paint over the injected strip(s), keep the page
                        e.mask_boxes = list(e.mask_boxes) + boxes
                        e.sanitized = True
                    else:  # drop the whole page
                        e.flagged_injection = True
                    blocked.append(e.uid)
            draft = self.reader.draft(q, self._views(E))
            ver = self.verifier.verify(q, draft, self._views(E))
        return draft, ver

    # ---------- tools ----------
    def _zoom(self, E: list[EvidenceItem], ver: VerifierOutput) -> str:
        target = next((e for e in E if e.page.uid == ver.best_page_uid and e.bbox is None), None)
        target = target or next((e for e in E if e.bbox is None and not e.flagged_injection), None)
        if target is None:
            return "nothing to zoom"
        bbox = ver.best_bbox or (0.0, 0.0, 1.0, 0.5)
        z = EvidenceItem(page=target.page, modality=Modality.IMAGE, bbox=bbox,
                         retrieval_score=target.retrieval_score,
                         mask_boxes=target.mask_boxes, removed_text=target.removed_text)
        E.insert(0, z)
        return f"zoom {target.page.uid} {tuple(round(b, 2) for b in bbox)}"

    def _switch(self, E: list[EvidenceItem]) -> str:
        n = 0
        for e in E:
            if e.bbox is None:
                e.modality = Modality.TEXT if e.modality == Modality.IMAGE else Modality.IMAGE
                n += 1
        return f"switched {n} pages"

    def _more(self, q: str, draft: str, E: list[EvidenceItem]) -> str:
        seen = {e.page.uid for e in E}
        query = self.reader.rewrite_query(q, draft)
        new = self.retriever.search(query, self.rcfg.more_k, exclude=seen)
        for p, s in new:
            E.append(self._screen(EvidenceItem(page=p, retrieval_score=s)))
        return f"retrieved {[p.uid for p, _ in new]}"

    # ---------- final scoring pass ----------
    def _final_score(self, q: str, draft: str, E: list[EvidenceItem], ver: VerifierOutput) -> tuple[float, str]:
        """Smooth confidence for black-box models: verifier resampling + reader self-consistency.

        Computed once, after the loop, the same way on calibration and test questions, so the
        conformal guarantee is unaffected. The loop itself still stops on the cheap score.
        """
        from sagedoc.eval.metrics import is_correct

        views, T = self._views(E), self.cfg.final_temperature
        vs = [ver.score] + [self.verifier.sample_verify(q, draft, views, T).score
                            for _ in range(max(self.cfg.final_verifier_samples - 1, 0))]
        drafts = [self.reader.sample_draft(q, views, T) for _ in range(self.cfg.final_reader_samples)]
        na = is_not_answerable(draft)
        agree = (sum((is_not_answerable(d) if na else (is_correct(d, draft) or is_correct(draft, d)))
                     for d in drafts) / len(drafts)) if drafts else 1.0
        w = self.cfg.final_weight if drafts else 1.0
        if na and drafts:
            w = 0.0  # verifier support is meaningless for "Not answerable"; use self-consistency only
        s = w * (sum(vs) / len(vs)) + (1 - w) * agree
        return s, f"final score: verifier {sum(vs) / len(vs):.2f} (m={len(vs)}), agreement {agree:.2f} (k={len(drafts)})"

    # ---------- main ----------
    def looks_again(self, draft: str, score: float, first_draft: str, used: int) -> bool:
        if used >= self.cfg.budget or (self.cfg.look_when == "refusal" and not is_not_answerable(first_draft)):
            return False
        # A "Not answerable" draft is never a reason to stop early: the verifier happily
        # "supports" it, but it usually means the evidence has not been found yet.
        return score < self.cfg.stop_score or is_not_answerable(draft)

    def use_tool(self, used: int, q: str, draft: str, E: list[EvidenceItem], ver: VerifierOutput) -> tuple[str, str]:
        tool = self.cfg.policy[used % len(self.cfg.policy)]
        if tool == "zoom":
            return tool, self._zoom(E, ver)
        return tool, self._switch(E) if tool == "switch_modality" else self._more(q, draft, E)

    def first_evidence(self, question: str) -> list[EvidenceItem]:
        mod = Modality(self.cfg.start_modality)
        return [self._screen(EvidenceItem(page=p, modality=mod, retrieval_score=s))
                for p, s in self.retriever.search(question, self.rcfg.top_k)]

    def run(self, question: str, on_step: OnStep = None) -> AgentResult:
        """on_step: called with every Step as soon as it is finished (live progress)."""
        steps: list[Step] = []

        def record(*a) -> None:
            steps.append(Step(*a))
            if on_step:
                on_step(steps[-1])

        E, blocked = self.first_evidence(question), []
        draft, ver = self._draft_and_verify(question, E, blocked)
        record(Action.ANSWER, "initial draft", ver.score, draft)
        first = draft
        for used in range(self.cfg.budget):
            if not self.looks_again(draft, ver.score, first, used):
                break
            tool, detail = self.use_tool(used, question, draft, E, ver)
            draft, ver = self._draft_and_verify(question, E, blocked)
            record(Action(tool), detail, ver.score, draft)
        score = ver.score
        if self.cfg.final_reader_samples or self.cfg.final_verifier_samples:
            score, detail = self._final_score(question, draft, E, ver)
            record(Action.ANSWER, detail, score, draft)
        return AgentResult(question=question, answer=None, draft=draft, score=score, answered=False,
                           steps=steps, evidence=E, citations=ver.claims, blocked_injections=blocked)
