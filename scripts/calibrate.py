"""Calibrate lambda from a results file and print the validity table.

    python scripts/calibrate.py runs/mmlb/results.jsonl --alpha 0.1 --method crc
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sagedoc.calibration.conformal import crc_threshold, ltt_threshold  # noqa: E402
from sagedoc.eval.report import fmt_table, summary, validity_table  # noqa: E402
from sagedoc.eval.runner import load_records  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("results")
ap.add_argument("--alpha", type=float, default=0.10)
ap.add_argument("--delta", type=float, default=0.10)
ap.add_argument("--method", choices=["crc", "ltt"], default="crc")
ap.add_argument("--reps", type=int, default=100)
a = ap.parse_args()
recs = load_records(a.results)
s, y, g = [r["score"] for r in recs], [r["correct"] for r in recs], [r["doc_id"] for r in recs]
lam = crc_threshold(s, y, a.alpha, groups=g) if a.method == "crc" else ltt_threshold(s, y, a.alpha, a.delta)
print(f"lambda ({a.method}, alpha={a.alpha}) on ALL records = {lam:.4f}  (use this for deployment)")
print(json.dumps(summary(recs), indent=2))
print(fmt_table(validity_table(recs, reps=a.reps, delta=a.delta)))
