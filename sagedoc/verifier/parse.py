"""Robust JSON parsing of verifier output (models sometimes wrap JSON in prose or code fences)."""

from __future__ import annotations

import json
import re

from sagedoc.agent.views import EvidenceView
from sagedoc.types import Claim, VerifierOutput

_JSON = re.compile(r"\{.*\}", re.S)


def _clip(x, lo=0.0, hi=1.0):
    try:
        return float(min(max(float(x), lo), hi))
    except (TypeError, ValueError):
        return lo


def parse_verifier_json(raw: str, views: list[EvidenceView]) -> VerifierOutput:
    m = _JSON.search(raw or "")
    try:
        data = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        data = {}
    by_uid = {v.uid: v for v in views}
    claims = []
    for c in data.get("claims", []) or []:
        eid = str(c.get("evidence_id")) if c.get("evidence_id") is not None else None
        bbox = c.get("bbox")
        if isinstance(bbox, list) and len(bbox) == 4:
            bbox = tuple(_clip(b) for b in bbox)
            v = by_uid.get(eid)
            if v is not None and v.bbox is not None:  # convert crop-relative -> page-relative
                X0, Y0, X1, Y1 = v.bbox
                bbox = (X0 + bbox[0] * (X1 - X0), Y0 + bbox[1] * (Y1 - Y0),
                        X0 + bbox[2] * (X1 - X0), Y0 + bbox[3] * (Y1 - Y0))
        else:
            bbox = None
        claims.append(Claim(text=str(c.get("text", "")), support=_clip(c.get("support", 0)),
                            evidence_uid=eid, evidence_bbox=bbox))
    inj = [str(i) for i in (data.get("injection_ids") or []) if str(i) in by_uid]
    best = max(claims, key=lambda c: c.support, default=None)
    # A parse failure gives no claims -> score 0 -> the system abstains. Failing closed is deliberate.
    return VerifierOutput(
        claims=claims, injection_uids=inj,
        best_page_uid=by_uid[best.evidence_uid].page_uid if best and best.evidence_uid in by_uid else None,
        best_bbox=best.evidence_bbox if best else None,
    )
