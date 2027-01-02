"""The fixed tests of docs/PROTOCOL_4.md. Run once, after every record exists.

    python scripts/protocol_4_test.py results/mmlb_gemma/records.jsonl          # writes results/protocol_4.json
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from evaluation_suite import curve, splits  # noqa: E402
from protocol_2_tests import second_score  # noqa: E402

from sagedoc.agent.loop import is_not_answerable as refused  # noqa: E402

EXPECTED, BOOT = 1091, 10000
THRESHOLD = json.loads((ROOT / "sagedoc/calibration/profiles/live_gemma.json").read_text())["limits"]["0.10"]["threshold"]


def main(path):
    rows = list({r["qid"]: r for r in map(json.loads, open(path))}.values())
    if len(rows) < 0.95 * EXPECTED:
        sys.exit(f"{len(rows)} of {EXPECTED} records: not complete, so nothing is computed.")
    look = [r["look2"] if refused(r["look1"]["draft"]) and "look2" in r else r["look1"] for r in rows]
    s = np.array([second_score(x) for x in look])
    y = np.array([x["correct"] for x in look], float)
    y1 = np.array([r["look1"]["correct"] for r in rows], float)
    d = np.unique([r["doc_id"] for r in rows], return_inverse=True)[1]
    nd, m = d.max() + 1, np.bincount(d).astype(float)
    shown = s >= THRESHOLD
    ix = np.random.default_rng(0).integers(0, nd, (BOOT, nd))
    mult = np.stack([np.bincount(x, minlength=nd) for x in ix]).astype(float)

    def per_doc(v):
        return np.bincount(d, v, minlength=nd)

    doc_risk = per_doc(shown * (1 - y)) / m
    m1 = [float(doc_risk.mean()), *np.percentile(mult @ doc_risk / nd, [2.5, 97.5]).tolist()]
    sr, sn, a1 = per_doc(shown * y), per_doc(shown * 1.0), per_doc(y1)
    with np.errstate(invalid="ignore", divide="ignore"):
        draws = (mult @ sr) / (mult @ sn) - (mult @ a1) / (mult @ m)
    point = sr.sum() / sn.sum() - a1.sum() / m.sum() if sn.sum() else float("nan")
    m2 = [float(point), *np.nanpercentile(draws, [2.5, 97.5]).tolist()] if sn.sum() else [float("nan")] * 3
    out = {"questions": len(rows), "documents": int(nd), "threshold": THRESHOLD,
           "M1_document_risk": {"value": m1, "passes": bool(m1[0] <= 0.10 and m1[2] < 0.15)},
           "M2_precision_minus_accuracy": {"value": m2, "passes": bool(sn.sum() > 0 and m2[1] > 0)}}
    out["transfers"] = out["M1_document_risk"]["passes"] and out["M2_precision_minus_accuracy"]["passes"]
    out["frozen_threshold"] = {"accuracy_first_look": float(y1.mean()), "accuracy_live_rule": float(y.mean()), "shown": float(shown.mean()),
                               "right_over_all": float((shown * y).mean()), "wrong_over_all": float((shown * (1 - y)).mean()),
                               "wrong_over_shown": float((shown * (1 - y)).sum() / max(shown.sum(), 1))}
    out["recalibrated_on_halves"] = {f"{a:.2f}": splits(d, s, y, a, d) for a in (0.05, 0.10, 0.15, 0.20)}
    out["aurc"], out["risk_coverage"] = curve(s, y)
    na = np.array([refused(r["gold"]) for r in rows])
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups["no answer in the document" if na[i] else "answer in the document"].append(i)
        groups["type: " + str(r["doc_type"])].append(i)
    out["by_group"] = {k: {"questions": len(v), "accuracy": float(y[v].mean()), "shown": float(shown[v].mean()), "right_over_all": float((shown * y)[v].mean()),
                           "wrong_over_all": float((shown * (1 - y))[v].mean())} for k, v in sorted(groups.items())}
    out["median_seconds"] = float(np.median([r["seconds"] for r in rows]))
    (ROOT / "results/protocol_4.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("questions", "M1_document_risk", "M2_precision_minus_accuracy", "transfers", "frozen_threshold", "aurc")}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
