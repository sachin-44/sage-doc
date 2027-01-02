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


def _free_gpu() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def run_items(sd: SageDoc, items: Iterable[QAItem], out_path: str | Path | None = None,
              tracer: Tracer | None = None, append: bool = False, max_hours: float | None = None,
              max_consecutive_errors: int = 5) -> list[dict]:
    """Run every item. Long runs are made safe for free GPU sessions:
    - `max_hours`: stop cleanly before a hard session limit (results so far are already on disk);
    - a question that raises (e.g. CUDA out-of-memory on a huge page) is logged to errors.jsonl and
      skipped, so --resume retries it later; several errors in a row mean something is broken, so raise.
    """
    loaded: dict[str, str] = {}
    out = []
    fh = open(out_path, "a" if append else "w") if out_path else None
    err_path = Path(out_path).with_name("errors.jsonl") if out_path else None
    deadline = time.time() + max_hours * 3600 if max_hours else None
    streak = 0
    for it in items:
        if deadline and time.time() > deadline:
            print(f"time limit of {max_hours} h reached; stopping cleanly (rerun with --resume)", flush=True)
            break
        t0 = time.time()
        try:
            if it.doc_path not in loaded:
                if len(loaded) >= 4:  # drop old documents to bound memory on long runs
                    old = next(iter(loaded))
                    sd.docs.pop(loaded.pop(old), None)
                loaded[it.doc_path] = sd.add_pdf(it.doc_path)
            res = sd.run(it.question, loaded[it.doc_path], (it.meta or {}).get("page_window"))
        except Exception as e:  # noqa: BLE001 - logged, skipped, retried on --resume
            streak += 1
            print(f"ERROR on {it.qid}: {e!r}"[:400], flush=True)
            if err_path:
                with open(err_path, "a") as eh:
                    eh.write(json.dumps({"qid": it.qid, "doc_id": it.doc_id, "error": repr(e)[:1000]}) + "\n")
            _free_gpu()
            if streak >= max_consecutive_errors:
                raise RuntimeError(f"{streak} questions failed in a row; last error: {e!r}") from e
            continue
        streak = 0
        dt = time.time() - t0
        first = res.steps[0]
        target = (it.meta or {}).get("target", "")
        rec = {
            "qid": it.qid, "doc_id": it.doc_id, "question": it.question, "gold": it.answer,
            "draft": res.draft, "score": res.score, "correct": int(is_correct(res.draft, it.answer)),
            "draft0": first.draft, "score0": first.score, "correct0": int(is_correct(first.draft, it.answer)),
            "n_steps": sum(not s.detail.startswith("final score") for s in res.steps[1:]),
            "actions": [s.action.value for s in res.steps[1:] if not s.detail.startswith("final score")],
            # every look, so stopping rules and look-specific thresholds can be studied without a rerun
            "looks": [{"action": s.action.value, "draft": s.draft, "score": s.score} for s in res.steps
                      if not s.detail.startswith("final score")],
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
