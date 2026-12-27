"""What the REST API and the demo share: checked uploads, stored documents, one question at a time, and live progress."""

from __future__ import annotations

import hashlib
import math
import queue
import shutil
import threading
import time
from pathlib import Path
from typing import Iterator

from sagedoc.guard.injection import find_instructions
from sagedoc.models.gemma import ServiceBusy
from sagedoc.pipeline import SageDoc
from sagedoc.types import PDFIUM, AgentResult, Step

MAX_BYTES, MAX_PAGES, MAX_QUESTION = 60_000_000, 1000, 2000


class BadRequest(ValueError):
    """The user can fix this. `code` is the HTTP status."""

    def __init__(self, message: str, code: int = 400):
        super().__init__(message)
        self.code = code


def usable(score: float) -> float:
    """The local checker sometimes returns NaN. That is no support, and browsers cannot read NaN in JSON."""
    return 0.0 if math.isnan(score) else score


def step_dict(s: Step) -> dict:
    return {"action": s.action.value, "detail": s.detail, "score": usable(s.score), "draft": s.draft}


class Service:
    def __init__(self, sd: SageDoc, store: str | Path):
        """store: folder that keeps uploaded PDFs, so documents are still there after a restart."""
        self.sd, self.store, self.names = sd, Path(store), {}
        self.lock = threading.RLock()  # models and search indexes are shared, so questions and uploads wait for each other
        for f in sorted(self.store.glob("*/*.pdf")):
            try:
                self._add(f)
            except Exception as e:  # noqa: BLE001 - one broken file must not stop the server
                print(f"skipped {f}: {type(e).__name__}", flush=True)

    # ----- documents -----
    def _add(self, path: Path) -> str:
        doc = self.sd.add_pdf(path)
        self.names[doc] = path.name
        return doc

    def upload(self, filename: str | None, data: bytes) -> str:
        """Check and add a PDF. The same file sent twice gives the same document."""
        import pypdfium2 as pdfium

        name = Path((filename or "").replace("\\", "/")).name
        if not name.lower().endswith(".pdf") or not data.startswith(b"%PDF"):
            raise BadRequest("Please choose a PDF file.")
        if len(data) > MAX_BYTES:
            raise BadRequest(f"This PDF is larger than {MAX_BYTES // 1_000_000} MB.", 413)
        folder = self.store / hashlib.sha256(data).hexdigest()[:16]
        with self.lock:
            old = next(iter(folder.glob("*.pdf")), None)
            known = next((d for d, ps in self.sd.docs.items() if old and ps[0].pdf_path == str(old)), None)
            if known:
                return known
            try:
                with PDFIUM:
                    n = len(pdfium.PdfDocument(data))
                if not 1 <= n <= MAX_PAGES:
                    raise BadRequest(f"This PDF has {n} pages. The most is {MAX_PAGES}.", 413)
                folder.mkdir(parents=True, exist_ok=True)
                path = old or folder / name
                path.write_bytes(data)
                return self._add(path)
            except BadRequest:
                raise
            except Exception as e:  # damaged or password-protected
                shutil.rmtree(folder, ignore_errors=True)
                raise BadRequest(f"This PDF could not be read: {type(e).__name__}.") from e

    def delete(self, doc: str) -> None:
        with self.lock:
            self.check_doc(doc)
            path = Path(self.sd.docs[doc][0].pdf_path)
            self.sd.remove(doc)
            self.names.pop(doc, None)
            if path.resolve().is_relative_to(self.store.resolve()):
                shutil.rmtree(path.parent)
                shutil.rmtree(Path(self.sd.cfg.ingest.cache_dir) / doc, ignore_errors=True)  # page pictures and OCR text

    def check_doc(self, doc: str | None) -> None:
        if not self.sd.docs:
            raise BadRequest("Upload a PDF first.", 404)
        if doc is not None and doc not in self.sd.docs:
            raise BadRequest("This document is not known. Upload it again.", 404)

    def describe(self, doc: str) -> dict:
        pages = self.sd.docs[doc]
        flags = [{"page": p.page_no, "text": x.text[:200]} for p in pages for x in find_instructions(p.text)]
        return {"doc_id": doc, "name": self.names.get(doc, doc), "pages": len(pages), "ocr_pages": sum(p.ocr for p in pages),
                "pages_without_text": sum(not p.text for p in pages), "flags": flags[:50]}

    # ----- the decision -----
    def limits(self) -> dict | None:
        """The calibrated risk limits and what each did on questions with known answers. None = not calibrated."""
        p = self.sd.profile
        return p and {"default": f"{self.sd.cfg.calibration.alpha:.2f}", "limits": p.limits, "data": p.data}

    # ----- questions -----
    def ask(self, question: str, doc: str | None = None, alpha: float | None = None, on_step=None) -> tuple[AgentResult, dict]:
        question = question.strip()
        self.check_doc(doc)
        if not question or len(question) > MAX_QUESTION:
            raise BadRequest("Type a question first." if not question else f"The question is longer than {MAX_QUESTION} characters.")
        if alpha is not None:
            try:
                self.sd._calibrated(alpha)
            except ValueError as e:
                raise BadRequest(str(e)) from e
        with self.lock:
            t0 = time.time()
            r = self.sd.ask(question, doc, on_step=on_step, alpha=alpha)
        ev = {e.uid: e for e in r.evidence}
        cites = [{"claim": c.text, "support": usable(c.support), "doc_id": ev[c.evidence_uid].page.doc_id, "page": ev[c.evidence_uid].page.page_no,
                  "bbox": c.evidence_bbox or ev[c.evidence_uid].bbox} for c in r.citations if c.evidence_uid in ev]
        return r, {
            "status": r.status, "answered": r.answered, "answer": r.answer, "draft": r.draft, "score": usable(r.score),
            "alpha": r.alpha, "threshold": r.threshold if r.threshold is not None and math.isfinite(r.threshold) else None, "notes": r.notes + ["The checker gave no usable score, so this answer is not approved."] * math.isnan(r.score), "citations": cites,
            "steps": [step_dict(s) for s in r.steps], "blocked_injections": r.blocked_injections, "seconds": round(time.time() - t0, 1),
            "evidence": [{"doc_id": e.page.doc_id, "page": e.page.page_no, "bbox": e.bbox, "shown_as": e.modality.value,
                          "removed_by_guard": e.flagged_injection, "removed_text": e.removed_text} for e in r.evidence]}

    @property
    def can_compare(self) -> bool:
        return self.sd.cfg.pipeline == "two_look"

    def alone(self, question: str) -> dict:
        """What the same model says without the document. Nothing checks it."""
        question = question.strip()
        if not self.can_compare or not question or len(question) > MAX_QUESTION:
            raise BadRequest("This comparison needs a question and the live Gemma model.")
        got = self.sd.reader.answers(question, [])
        return {"draft": got[0]["answer"] if got else "Not answerable", "chance": got[0]["chance"] / 100 if got else 0.0}

    def stream(self, question: str, doc: str | None = None, alpha: float | None = None, finish=None) -> Iterator[dict]:
        """{"step": ...} after every look, then {"result": ...} or {"error": ...}. finish(result, dict) may add to the last one."""
        out: queue.Queue = queue.Queue()

        def work():
            try:
                r, d = self.ask(question, doc, alpha, lambda s: out.put({"step": step_dict(s)}))
                out.put({"result": finish(r, d) if finish else d})
            except Exception as e:  # noqa: BLE001 - shown to the user
                out.put({"error": error_text(e)})
            out.put(None)

        threading.Thread(target=work, daemon=True).start()
        while (x := out.get()) is not None:
            yield x


def error_text(e: Exception) -> str:
    return str(e) if isinstance(e, (BadRequest, ServiceBusy)) else f"The model call failed: {type(e).__name__}: {str(e)[:200]}"
