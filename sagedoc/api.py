"""REST API (FastAPI). Run:  uvicorn sagedoc.api:app --port 8000

    POST /documents      upload a PDF -> {doc_id, pages}
    POST /ask            {question, doc_id} -> answer or abstain, with cited regions and the trace
    POST /threshold      {alpha} recalibrate from runs/calibration.jsonl, or {lambda} to set directly
    GET  /health
    GET  /metrics        Prometheus text format: requests, abstentions, blocked injections, latency
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from sagedoc.calibration.conformal import crc_threshold
from sagedoc.eval.runner import load_records
from sagedoc.pipeline import SageDoc
from sagedoc.tracing import Tracer

CONFIG = os.environ.get("SAGE_CONFIG", "configs/demo.yaml")
CAL_PATH = os.environ.get("SAGE_CALIBRATION", "runs/calibration.jsonl")

app = FastAPI(title="SAGE-Doc", version="0.1.0")
sd = SageDoc.from_config(CONFIG)
tracer = Tracer("runs/api_trace.jsonl", "api")
METRICS = {"requests": 0, "answered": 0, "abstained": 0, "blocked_injections": 0, "latency_sum": 0.0}


class AskIn(BaseModel):
    question: str
    doc_id: str | None = None


class ThresholdIn(BaseModel):
    alpha: float | None = None
    lam: float | None = None


@app.get("/health")
def health():
    return {"status": "ok", "docs": len(sd.docs), "threshold": sd.threshold, "config": CONFIG}


@app.post("/documents")
async def upload(file: UploadFile):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "PDF only")
    tmp = Path(tempfile.mkdtemp()) / Path(file.filename).name
    tmp.write_bytes(await file.read())
    doc_id = sd.add_pdf(tmp)
    return {"doc_id": doc_id, "pages": len(sd.docs[doc_id])}


@app.post("/ask")
def ask(body: AskIn):
    if body.doc_id and body.doc_id not in sd.docs:
        raise HTTPException(404, "unknown doc_id")
    t0 = time.time()
    r = sd.ask(body.question, body.doc_id)
    dt = time.time() - t0
    METRICS["requests"] += 1
    METRICS["answered" if r.answered else "abstained"] += 1
    METRICS["blocked_injections"] += len(r.blocked_injections)
    METRICS["latency_sum"] += dt
    out = {
        "answered": r.answered, "answer": r.answer, "score": r.score, "threshold": sd.threshold,
        "message": None if r.answered else "I am not confident enough to answer from these documents.",
        "citations": [{"claim": c.text, "support": c.support, "evidence": c.evidence_uid, "bbox": c.evidence_bbox}
                      for c in r.citations],
        "trace": [{"action": s.action.value, "detail": s.detail, "score": s.score, "draft": s.draft} for s in r.steps],
        "blocked_injections": r.blocked_injections, "latency_s": dt,
    }
    tracer.log("ask", {"question": body.question, **{k: v for k, v in out.items() if k != "trace"}})
    return out


@app.post("/threshold")
def threshold(body: ThresholdIn):
    if body.lam is not None:
        sd.set_threshold(body.lam)
    elif body.alpha is not None:
        recs = load_records(CAL_PATH)
        sd.set_threshold(crc_threshold([r["score"] for r in recs], [r["correct"] for r in recs], body.alpha,
                                       groups=[r["doc_id"] for r in recs]))
    return {"threshold": sd.threshold}


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    n = max(METRICS["requests"], 1)
    return "\n".join([
        f"sagedoc_requests_total {METRICS['requests']}",
        f"sagedoc_answered_total {METRICS['answered']}",
        f"sagedoc_abstained_total {METRICS['abstained']}",
        f"sagedoc_blocked_injections_total {METRICS['blocked_injections']}",
        f"sagedoc_latency_seconds_avg {METRICS['latency_sum'] / n:.4f}",
    ]) + "\n"
