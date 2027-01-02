"""Numbers behind docs/STATISTICS_AUDIT.md. Old logs only, no model calls.

    python scripts/statistics_audit.py --logs logs
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from coverage_study import FILES, load  # noqa: E402
from why_no_yield import GRID, ci, recalibrated, tables  # noqa: E402

LIMITS = (0.02, 0.05, 0.10, 0.15, 0.20)
Z = 1.96 + 0.84  # two-sided 5% test, 80% power


def clustering(d, v):
    e = v - v.mean()
    se, iid = np.sqrt((np.bincount(d, e) ** 2).sum()) / len(v), v.std() / np.sqrt(len(v))
    return {"mean": round(float(v.mean()), 4), "se_by_document": round(float(se), 4), "design_effect": round(float((se / iid) ** 2), 2)}


def optimism(d, s, y, alpha=0.10, reps=400):
    """Yield when the threshold is picked on all questions, against picked on half the documents and read on the other half."""
    right, wrong = tables(d, s, y)
    m = np.bincount(d).astype(float)
    pick = lambda w, k: (w.sum(0) / k <= alpha).argmax() if (w.sum(0) / k <= alpha).any() else len(GRID) - 1  # noqa: E731
    j = pick(wrong, m.sum())
    rng, out, risk = np.random.default_rng(0), [], []
    for _ in range(reps):
        c = rng.permutation(len(m)) < len(m) // 2
        k = pick(wrong[c], m[c].sum())
        out.append(right[~c][:, k].sum() / m[~c].sum())
        risk.append(wrong[~c][:, k].sum() / m[~c].sum())
    return {"yield_same_data": round(float(right[:, j].sum() / m.sum()), 4), "yield_held_out": round(float(np.mean(out)), 4),
            "wrong_shown_held_out": round(float(np.mean(risk)), 4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", type=Path, required=True)
    ap.add_argument("--boots", type=int, default=2000)
    a = ap.parse_args()
    res = {}
    for name in FILES:
        D = load(a.logs, name)
        d, s0, s1, y0, y1 = D["docs"], D["S"][:, 0], D["S"][:, 1], 1 - D["W"][:, 0], 1 - D["W"][:, 1]
        nd = int(d.max() + 1)
        r = {"questions": len(d), "documents": nd, "accuracy": clustering(d, y1), "accuracy_gain": clustering(d, y1 - y0), "threshold": optimism(d, s1, y1), "risk_curve": {}}
        for alpha in LIMITS:
            pt, dr, ac, acd = recalibrated(d, [(s0, y0), (s1, y1)], alpha, "document", a.boots)
            g, h = dr[1] - dr[0], dr[1] - dr[0] - (acd[1] - acd[0]) / 2
            r["risk_curve"][f"{alpha:.2f}"] = {"one_look": round(float(pt[0]), 4), "last_look": round(float(pt[1]), 4), "gain": ci(pt[1] - pt[0], g),
                                              "gain_minus_half_accuracy_gain": ci(pt[1] - pt[0] - (ac[1] - ac[0]) / 2, h)}
            if alpha == 0.10:
                # smallest true difference found 80% of the time, here and with the 236 unseen documents
                r["detectable"] = {k: {"this_set": round(Z * float(np.nanstd(x)), 4), "236_documents": round(Z * float(np.nanstd(x)) * np.sqrt(nd / 236), 4)}
                                   for k, x in (("yield_gain", g), ("yield_gain_minus_half_accuracy_gain", h), ("accuracy_gain", acd[1] - acd[0]))}
        res[name] = r
    Path("results/statistics_audit.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
