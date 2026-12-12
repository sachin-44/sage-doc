"""Tracing and monitoring (LLMOps).

Always writes a local JSONL trace (one line per event) that the dashboard and CI can read.
If LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY are set and `langfuse` is installed, events are
also sent to Langfuse for a hosted trace UI. If `mlflow` is installed, `log_metrics` records
experiment metrics to an MLflow run.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path


class Tracer:
    def __init__(self, path: str | Path = "runs/trace.jsonl", run_name: str = "sagedoc"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_name = run_name
        self._lf = None
        if os.environ.get("LANGFUSE_PUBLIC_KEY"):
            try:
                from langfuse import Langfuse

                self._lf = Langfuse()
            except Exception:  # noqa: BLE001 - tracing must never break the pipeline
                self._lf = None

    def log(self, kind: str, payload: dict) -> None:
        event = {"ts": time.time(), "run": self.run_name, "kind": kind, **payload}
        with open(self.path, "a") as fh:
            fh.write(json.dumps(event, default=str) + "\n")
        if self._lf is not None:
            try:
                self._lf.create_event(name=kind, metadata=event)
            except Exception:  # noqa: BLE001
                pass


def log_metrics(metrics: dict, params: dict | None = None, run_name: str = "sagedoc") -> bool:
    """Log to MLflow if available. Returns True if logged."""
    try:
        import mlflow
    except ImportError:
        return False
    with mlflow.start_run(run_name=run_name):
        if params:
            mlflow.log_params({k: str(v) for k, v in params.items()})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))})
    return True
