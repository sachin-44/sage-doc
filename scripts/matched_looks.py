"""One look against several looks at the same certified risk (the paper's Table 1 and Figure 1). Exploratory logs, no model calls.

    python scripts/matched_looks.py --logs <folder made by scripts/get_logs.py> --out results/matched_looks.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from confirmatory_analysis import STOP, boot, yields  # noqa: E402
from coverage_study import FILES, load  # noqa: E402


def interval(num, den, draws):
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return [round(float(num / den), 4), round(float(lo), 4), round(float(hi), 4)]


def auroc(s, y):
    a, b = s[y == 1], s[y == 0]
    return round(float((a[:, None] > b).mean() + 0.5 * (a[:, None] == b).mean()), 3)


def study(D, y0, y, keep):
    d = np.unique(D["docs"][keep], return_inverse=True)[1]
    S, n, na = D["S"][keep], D["steps"][keep], D["refusal"][keep]
    y0, y = y0[keep].astype(float), y[keep].astype(float)
    out = {"questions": len(d), "documents": int(d.max() + 1), "auroc_first": auroc(S[:, 0], y0), "auroc_final": auroc(S[:, 1], y),
           "looks_mean": float((1 + n).mean())}
    early, late = (n == 0) & (S[:, 1] >= STOP), (n > 0) & (S[:, 1] >= STOP) & ~na
    pt, dr = boot(d, early * y, early, late * y, late)
    out["high_score"] = {"first_look": [int(pt[1]), *interval(pt[0], pt[1], dr[:, 0] / dr[:, 1])],
                         "after_looking_again": [int(pt[3]), *interval(pt[2], pt[3], dr[:, 2] / dr[:, 3])],
                         "difference": [round(float(pt[2] / pt[3] - pt[0] / pt[1]), 4),
                                        *np.nanpercentile(dr[:, 2] / dr[:, 3] - dr[:, 0] / dr[:, 1], [2.5, 97.5]).round(4).tolist()]}
    pt, dr = boot(d, y0, y, y - y0)
    out["accuracy"] = {k: interval(pt[i], pt[3], dr[:, i] / dr[:, 3]) for i, k in enumerate(("first", "final", "gain"))}
    out["certified"] = {}
    m = np.bincount(d)
    for a in (0.05, 0.10, 0.15, 0.20):
        r0, w0 = yields(d, S[:, 0], y0, a)
        r1, w1 = yields(d, S[:, 1], y, a)
        pt, dr = boot(d, r0, r1, r1 - r0, (r1 - r0) - (y - y0))
        out["certified"][str(a)] = {k: interval(pt[i], pt[4], dr[:, i] / dr[:, 4]) for i, k in enumerate(("first", "final", "gain", "gain_minus_accuracy_gain"))} | {
            "doc_risk_first": round(float((np.bincount(d, w0) / m).mean()), 4), "doc_risk_final": round(float((np.bincount(d, w1) / m).mean()), 4),
            "coverage_first": round(float((r0 + w0).mean()), 4), "coverage_final": round(float((r1 + w1).mean()), 4)}
        # share of all right drafts that the rule may show: tests whether yield at least kept pace with accuracy
        pt, dr = boot(d, r0, y0, r1, y)
        share = lambda z: np.stack([z[..., 0] / z[..., 1], z[..., 2] / z[..., 3], z[..., 2] / z[..., 3] - z[..., 0] / z[..., 1]], -1)  # noqa: E731
        q = np.nanpercentile(share(dr), [2.5, 97.5], axis=0)
        out["certified"][str(a)]["share_of_right_drafts_shown"] = {
            k: [round(float(x), 4) for x in (share(pt)[i], q[0, i], q[1, i])] for i, k in enumerate(("first", "final", "gain"))}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", type=Path, required=True)
    ap.add_argument("--ldu_judged", type=Path, help="default: longdocurl_judged_all.jsonl in the logs folder")
    ap.add_argument("--out", type=Path, default=Path("results/matched_looks.json"))
    a = ap.parse_args()
    f = a.logs / "longdocurl_judged_all.jsonl"
    a.ldu_judged = a.ldu_judged or (f if f.exists() else None)
    res = {"status": "exploratory"}
    for name in FILES:
        D = load(a.logs, name)
        res[name] = study(D, 1 - D["W"][:, 0], 1 - D["W"][:, 1], np.ones(len(D["docs"]), bool))
        if name == "LongDocURL" and a.ldu_judged:
            J = {r["qid"]: r for r in map(json.loads, open(a.ldu_judged))}
            keep = np.array([q["qid"] in J for q in D["rows"]])
            g = lambda k: np.array([J[q["qid"]][k] if q["qid"] in J else 0 for q in D["rows"]])  # noqa: E731
            res["LongDocURL, judged labels"] = study(D, g("correct0"), g("correct"), keep)
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
