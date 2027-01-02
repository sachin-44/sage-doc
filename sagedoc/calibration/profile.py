"""Calibration profiles: the link between saved, scored questions and a running system.

A profile holds the answer threshold for several risk limits, the exact settings it was computed for, and what
happened at each limit when every document was left out of calibration once. `scripts/build_profiles.py` writes them.

A threshold is only meaningful for the system that produced the scores. `find` therefore returns a profile only if every
setting that can change a score is identical. Without one the system reports "uncalibrated" and never shows an answer as approved.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from sagedoc.calibration.doc_risk import envelope_loss, macro_threshold, make_grid
from sagedoc.config import Config

DIR = Path(__file__).resolve().parent / "profiles"
LIMITS = (0.05, 0.10, 0.15, 0.20, 0.30)
GRID = make_grid(1001)


def settings(cfg: Config) -> dict:
    """Every setting that can change a draft or a score. Hardware placement, cache folders and OCR are left out;
    pages that needed OCR are reported by `scope_notes` instead."""
    d = cfg.model_dump(mode="json")
    hardware = ("device_map", "max_memory", "attn_implementation", "api_base", "dense_device")
    keep = {k: {a: b for a, b in d[k].items() if a not in hardware} for k in ("retrieval", "reader", "verifier", "agent", "guard")}
    return {"pipeline": d["pipeline"], "dpi": d["ingest"]["dpi"], **keep}


@dataclass
class Profile:
    name: str
    settings: dict
    data: dict  # what it was calibrated on: records, questions, documents, pages_searched, labels
    limits: dict  # "0.10" -> {threshold (None = never answer), risk (average over documents), shown, right, wrong, right_among_shown}

    def threshold(self, alpha: float) -> float:
        key = f"{alpha:.2f}"
        if key not in self.limits:
            raise ValueError(f"There is no threshold for a limit of {alpha}. Choose one of {', '.join(self.limits)}.")
        lam = self.limits[key]["threshold"]
        return float("inf") if lam is None else lam


def _threshold(score, wrong, docs, alpha) -> float:
    return macro_threshold(envelope_loss(score, wrong, GRID), docs, alpha, GRID)


def build(name: str, cfg: Config, score: Sequence, correct: Sequence, docs: Sequence, data: dict) -> Profile:
    s, y, d = np.asarray(score, float), np.asarray(correct, float), np.asarray(docs)
    limits = {}
    for alpha in LIMITS:
        lam, shown = _threshold(s, 1 - y, d, alpha), np.zeros(len(s), bool)
        for doc in np.unique(d):  # what the limit does on a document that calibration never saw
            out = d == doc
            shown[out] = s[out] >= _threshold(s[~out], 1 - y[~out], d[~out], alpha)
        wrong = shown & (y == 0)
        limits[f"{alpha:.2f}"] = {
            "threshold": round(lam, 4) if np.isfinite(lam) else None,
            "risk": round(float(np.mean([wrong[d == doc].mean() for doc in np.unique(d)])), 4), "shown": round(float(shown.mean()), 4),
            "right": round(float((shown & (y > 0)).mean()), 4), "wrong": round(float(wrong.mean()), 4),
            "right_among_shown": round(float(y[shown].mean()), 4) if shown.any() else None}
    return Profile(name, settings(cfg), {**data, "questions": len(s), "documents": len(np.unique(d))}, limits)


def save(p: Profile, folder: Path = DIR) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"{p.name}.json"
    out.write_text(json.dumps(p.__dict__, indent=1) + "\n")
    return out


def find(cfg: Config, folder: Path = DIR) -> Profile | None:
    want = settings(cfg)
    for f in sorted(folder.glob("*.json")):
        p = Profile(**json.loads(f.read_text()))
        if p.settings == want:
            return p
    return None


def scope_notes(p: Profile, pages: Sequence, evidence: Sequence) -> list[str]:
    """Reasons why this document or question differs from the calibration data, in words a user can read."""
    notes, most = [], p.data["pages_searched"]
    if len(pages) > most:
        notes.append(f"This search covers {len(pages)} pages. Calibration searched {most} pages at a time.")
    if any(e.page.ocr for e in evidence):
        notes.append("Some evidence pages are scans that were read with OCR. Calibration did not use OCR.")
    if any(e.mask_boxes or e.flagged_injection for e in evidence):
        notes.append("Text that looked like a planted instruction was removed from the evidence.")
    return notes
