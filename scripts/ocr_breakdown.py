"""Where the OCR arm (H3) gained and lost. Exploratory: this split is not in the protocol and was chosen after seeing the result.

    python scripts/get_logs.py logs
    python scripts/ocr_breakdown.py logs/confirm_mmlb_ocr.jsonl logs/mmlongbench_judged_all.jsonl
"""
import json
import sys
from pathlib import Path

import numpy as np

from confirmatory_analysis import boot, read, refused

ROOT = Path(__file__).resolve().parents[1]


def compare(d, new, old, mask):
    """Paired difference with a 95% document-bootstrap interval, on the questions in mask."""
    pt, dr = boot(np.unique(d[mask], return_inverse=True)[1], (new - old)[mask])
    lo, hi = np.percentile(dr[:, 0] / dr[:, 1], [2.5, 97.5])
    return {"n": int(mask.sum()), "without": float(old[mask].mean()), "with": float(new[mask].mean()), "gain": [float(pt[0] / pt[1]), float(lo), float(hi)],
            "became_right": int((new > old)[mask].sum()), "became_wrong": int((new < old)[mask].sum())}


def main(new_path, old_path):
    new, old = read([new_path]), {r["qid"]: r for r in read([old_path])}
    if len(new) != 262 or any(r.get("error") for r in new):
        sys.exit("The OCR run is incomplete.")
    prev = [old[r["qid"]] for r in new]
    d = np.unique([r["doc_id"] for r in new], return_inverse=True)[1]
    col = lambda rows, k: np.array([r[k] for r in rows], float)  # noqa: E731
    refuse = lambda rows: np.array([refused(r["draft"]) for r in rows], float)  # noqa: E731
    na = np.array([refused(r["gold"]) for r in new])
    everything = np.ones(len(new), bool)
    out = {"status": "exploratory, not in the protocol; rule-based labels in both arms"}
    for name, m in (("all", everything), ("answerable", ~na), ("unanswerable", na)):
        out[name] = {"one_look": compare(d, col(new, "correct0"), col(prev, "correct0_rule"), m),
                     "looking_again": compare(d, col(new, "correct"), col(prev, "correct_rule"), m),
                     "refusals": compare(d, refuse(new), refuse(prev), m)}
    # here "without" is one look and "with" is looking again, inside one arm
    out["looking_again_inside_ocr_arm"] = compare(d, col(new, "correct"), col(new, "correct0"), everything)
    out["looking_again_inside_old_arm"] = compare(d, col(prev, "correct_rule"), col(prev, "correct0_rule"), everything)
    return out


if __name__ == "__main__":
    res = main(*sys.argv[1:3])
    (ROOT / "results/ocr_breakdown.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
