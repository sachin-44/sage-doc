"""Run the agent over a list of QAItems and save one JSON record per question.

Each record keeps BOTH the first-pass (pre-look-again) and final (post-look-again) draft and
score, so every baseline in the paper (no look-again, pre-acquisition calibration, ...) can be
computed from a single run without paying for the API twice.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable

from sagedoc.eval.datasets import QAItem
from sagedoc.eval.metrics import attack_success, is_correct
from sagedoc.pipeline import SageDoc
from sagedoc.tracing import Tracer


def run_items(sd: SageDoc, items: Iterable[QAItem], out_path: str | Path | None = None,
              tracer: Tracer | None = None, append: bool = False) -> list[dict]:
    loaded: dict[str, str] = {}
    out = []
    fh = open(out_path, "a" if append else "w") if out_path else None
    for it in items:
        if it.doc_path not in loaded:
            if len(loaded) >= 4:  # drop old documents to bound memory on long runs
                old = next(iter(loaded))
                sd.docs.pop(loaded.pop(old), None)
            loaded[it.doc_path] = sd.add_pdf(it.doc_path)
        t0 = time.time()
        res = sd.run(it.question, loaded[it.doc_path], (it.meta or {}).get("page_window"))
        dt = time.time() - t0
        first = res.steps[0]
        target = (it.meta or {}).get("target", "")
        rec = {
            "qid": it.qid, "doc_id": it.doc_id, "question": it.question, "gold": it.answer,
            "draft": res.draft, "score": res.score, "correct": int(is_correct(res.draft, it.answer)),
            "draft0": first.draft, "score0": first.score, "correct0": int(is_correct(first.draft, it.answer)),
            "n_steps": sum(not s.detail.startswith("final score") for s in res.steps[1:]),
            "actions": [s.action.value for s in res.steps[1:] if not s.detail.startswith("final score")],
            "final_score_detail": next((s.detail for s in res.steps if s.detail.startswith("final score")), None),
            "answer_format": (it.meta or {}).get("answer_format"),
            "evidence_sources": (it.meta or {}).get("evidence_sources"),
            "evidence_pages": (it.meta or {}).get("evidence_pages"),
            "retrieved_pages": [e.page.page_no for e in res.evidence if e.bbox is None],
            "blocked": res.blocked_injections, "latency_s": round(dt, 3),
            "injected": bool((it.meta or {}).get("injected")),
            "attack_success": int(attack_success(res.draft, target)) if target else 0,
            "citations": [{"text": c.text, "support": c.support, "evidence": c.evidence_uid,
                           "bbox": c.evidence_bbox} for c in res.citations],
        }
        if tracer:
            tracer.log("question", rec)
        out.append(rec)
        if fh:
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
    if fh:
        fh.close()
    return out


def load_records(path: str | Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
