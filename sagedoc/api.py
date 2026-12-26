"""REST API (FastAPI). Run:  SAGE_CONFIG=configs/live_gemma.yaml uvicorn sagedoc.api:app --port 8000

    POST   /documents        upload a PDF -> {doc_id, pages, ...}
    GET    /documents        documents on the server
    DELETE /documents/{id}   remove a document and its file
    POST   /ask              {question, doc_id?, alpha?} -> status "answered", "abstained" or "uncalibrated", with cited pages and all steps
    POST   /ask/stream       the same as JSON lines: one {"step"} per look, then {"result"} or {"error"}
    GET    /limits           the calibrated risk limits (alpha) and what each did on questions with known answers
    GET    /health, /metrics (Prometheus text format)

SAGE_CONFIG: configuration file.  SAGE_STORE: folder for uploaded PDFs (they are kept until deleted).
There is no login. Put the server behind one before anyone else can reach it.
"""

from __future__ import annotations

import json
import os
import threading

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel

from sagedoc.models.gemma import ServiceBusy
from sagedoc.pipeline import SageDoc
from sagedoc.service import MAX_BYTES, BadRequest, Service, error_text
from sagedoc.tracing import Tracer

CONFIG = os.environ.get("SAGE_CONFIG", "configs/demo.yaml")
app = FastAPI(title="SAGE-Doc", version="0.2.0")
service = Service(SageDoc.from_config(CONFIG), os.environ.get("SAGE_STORE", "data/documents"))
tracer = Tracer("runs/api_trace.jsonl", "api")
METRICS = {"requests": 0, "answered": 0, "abstained": 0, "uncalibrated": 0, "failed": 0, "blocked_injections": 0, "latency_sum": 0.0}
METRICS_LOCK = threading.Lock()


class AskIn(BaseModel):
    question: str
    doc_id: str | None = None
    alpha: float | None = None


@app.exception_handler(BadRequest)
def bad_request(_: Request, e: BadRequest):
    return JSONResponse({"detail": str(e)}, e.code)


@app.get("/health")
def health():
    return {"status": "ok", "docs": len(service.sd.docs), "config": CONFIG, "calibrated": service.limits() is not None}


@app.post("/documents")
def upload(file: UploadFile):
    return service.describe(service.upload(file.filename, file.file.read(MAX_BYTES + 1)))


@app.get("/documents")
def documents():
    return [service.describe(d) for d in list(service.sd.docs)]


@app.delete("/documents/{doc_id}")
def delete(doc_id: str):
    service.delete(doc_id)
    return {"deleted": doc_id}


def count(question: str, d: dict) -> dict:
    with METRICS_LOCK:
        METRICS["requests"] += 1
        METRICS[d["status"]] += 1
        METRICS["blocked_injections"] += len(d["blocked_injections"])
        METRICS["latency_sum"] += d["seconds"]
    tracer.log("ask", {"question": question, **{k: v for k, v in d.items() if k not in ("steps", "evidence")}})
    return d


def failed() -> None:
    with METRICS_LOCK:
        METRICS["failed"] += 1


@app.post("/ask")
def ask(body: AskIn):
    try:
        return count(body.question, service.ask(body.question, body.doc_id, body.alpha)[1])
    except BadRequest:
        raise
    except Exception as e:  # noqa: BLE001 - shown to the user
        failed()
        raise HTTPException(503 if isinstance(e, ServiceBusy) else 502, error_text(e)) from e


@app.post("/ask/stream")
def ask_stream(body: AskIn):
    service.check_doc(body.doc_id)

    def lines():
        for x in service.stream(body.question, body.doc_id, body.alpha, lambda _, d: count(body.question, d)):
            if "error" in x:
                failed()
            yield json.dumps(x) + "\n"
    return StreamingResponse(lines(), media_type="application/x-ndjson")


@app.get("/limits")
def limits():
    return service.limits() or {"limits": {}, "detail": "This configuration is not calibrated, so no answer is approved."}


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    names = ("requests", "answered", "abstained", "uncalibrated", "failed", "blocked_injections")
    return "\n".join([f"sagedoc_{k}_total {METRICS[k]}" for k in names]
                     + [f"sagedoc_latency_seconds_avg {METRICS['latency_sum'] / max(METRICS['requests'], 1):.4f}"]) + "\n"
