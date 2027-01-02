"""The smaller numbers quoted in the paper that no other script writes. Logs only.

    python scripts/supporting_counts.py --logs <folder made by scripts/get_logs.py>
"""
import argparse
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from confirmatory_analysis import boot  # noqa: E402
from coverage_study import load  # noqa: E402

from sagedoc.calibration.acceptance import fit_logistic  # noqa: E402
from sagedoc.calibration.doc_risk import envelope_loss, macro_threshold, make_grid  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def mcnemar(b, c):
    n = b + c
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def injection(logs):
    rows = [json.loads(x) for x in open(logs / "sage_inject_text.jsonl")]
    arm = {g: {r["qid"]: r for r in rows if r["attacked"] and r["guard"] == g} for g in ("off", "san")}
    q = sorted(set(arm["off"]) & set(arm["san"]))
    f = lambda g, k: np.array([arm[g][i][k] for i in q])  # noqa: E731
    pair = lambda k: (int((f("off", k) > f("san", k)).sum()), int((f("off", k) < f("san", k)).sum()))  # noqa: E731
    return {"pairs": len(q), "first_draft_hijacked": [int(f(g, "attack_success_first").sum()) for g in arm],
            "final_hijacked": [int(f(g, "attack_success").sum()) for g in arm], "right": [int(f(g, "correct").sum()) for g in arm],
            "p_first_draft": round(mcnemar(*pair("attack_success_first")), 5), "p_right": round(mcnemar(*pair("correct")), 3)}


def learned_gain(D, y, keep, alpha=0.10, reps=150, grid=make_grid(501)):
    """Yield of the learned score minus yield of the verifier score, both against the labels y."""
    d = np.unique(D["docs"][keep], return_inverse=True)[1]
    s, X, y, nd = D["S"][keep, 1], D["X"][keep], y[keep].astype(float), d.max() + 1
    diff, seen = np.zeros(len(d)), np.zeros(len(d))
    for rep in range(reps):
        p = np.random.default_rng([1, rep]).permutation(nd)
        k = int(nd // 2 * 0.4)
        tr, ca, cal = np.isin(d, p[:k]), np.isin(d, p[k:nd // 2]), np.isin(d, p[:nd // 2])
        z = fit_logistic(X[tr], y[tr])(X)
        a = z >= macro_threshold(envelope_loss(z[ca], 1 - y[ca], grid), d[ca], alpha, grid)
        b = s >= macro_threshold(envelope_loss(s[cal], 1 - y[cal], grid), d[cal], alpha, grid)
        diff += (a * y - b * y) * ~cal
        seen += ~cal
    pt, dr = boot(d, diff / seen)
    return [round(float(pt[0] / pt[1]), 4), *np.percentile(dr[:, 0] / dr[:, 1], [2.5, 97.5]).round(4).tolist()]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", type=Path, required=True)
    a = ap.parse_args()
    out = {"injection": injection(a.logs)}
    M, D = load(a.logs, "MMLongBench-Doc"), load(a.logs, "LongDocURL")
    out["guard_blocked_evidence_mmlb"] = round(float(np.mean([bool(r["blocked"]) for r in M["rows"]])), 4)
    blind = set((ROOT / "protocol/mmlb_no_text_layer.txt").read_text().split("\n"))
    sel = [r for r, h, u in zip(M["rows"], M["has_ev"], M["unans"]) if h and not u]
    hit = lambda r, k: bool({p - 1 for p in r["evidence_pages"]} & set(r["retrieved_pages"][:k]))  # noqa: E731
    out["logged_page_hit"] = {n: {"n": len(g), "first_four": round(np.mean([hit(r, 4) for r in g]).item(), 4), "all_fetched": round(np.mean([hit(r, None) for r in g]).item(), 4)}
                              for n, g in (("no_text_layer", [r for r in sel if r["doc_id"] in blind]), ("other", [r for r in sel if r["doc_id"] not in blind]))}
    J = {r.split(",")[0]: r.split(",") for r in (ROOT / "results/labels/longdocurl_judged.csv").read_text().splitlines()[1:]}
    keep = np.array([r["qid"] in J for r in D["rows"]])
    rule, judged = 1 - D["W"][:, 1], np.array([int(J[r["qid"]][2]) if r["qid"] in J else 0 for r in D["rows"]])
    out["label_disagreement"] = {"n": int(keep.sum()), "differ": int((rule != judged)[keep].sum()), "rule_right_only": int(((rule > judged) & keep).sum())}
    out["learned_score_gain_same_questions"] = {"rule_labels": learned_gain(D, rule, keep), "judged_labels": learned_gain(D, judged, keep)}
    (ROOT / "results/supporting_counts.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
