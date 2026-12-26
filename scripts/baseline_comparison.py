"""Published ideas replayed on our own logs at the same risk limit. Old logs only, no model calls.

    python scripts/baseline_comparison.py --logs logs --out results/baseline_comparison.json

These are re-implementations of the idea in each paper on our records, not runs of the authors' code or data.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from coverage_study import FILES, load  # noqa: E402
from look_again_rules import rules  # noqa: E402
from why_no_yield import ci, norm, recalibrated  # noqa: E402

ALPHA, RANDOM = 0.10, 20


def trained_trigger(D, s0, na0, target, budget, steps, folds=10):
    """A trained critic in the spirit of SIM-RAG and Stop-RAG: predicts from the first look how much another look would help. Every
    document is scored by a model fitted on the other documents. Questions with the largest predicted gain get looks until the budget is spent."""
    q = [r["question"].lower() for r in D["rows"]]
    X = np.c_[np.ones(len(s0)), s0, na0, s0 * na0, [np.log1p(len(r["draft0"].split())) for r in D["rows"]], [r["draft0"].count(",") for r in D["rows"]],
              [np.log1p(len(x.split())) for x in q], [any(w in x for w in ("list", "names", "what are")) for x in q], ["how many" in x for x in q], ["which" in x for x in q],
              [any(w in x for w in ("table", "figure", "chart")) for x in q], [any(c.isdigit() for c in r["draft0"]) for r in D["rows"]]].astype(float)
    mu, sd = X[:, 1:].mean(0), X[:, 1:].std(0) + 1e-9
    X[:, 1:] = (X[:, 1:] - mu) / sd
    d = D["docs"]
    fold, pred = np.random.default_rng(0).permutation(d.max() + 1)[d] % folds, np.zeros(len(s0))
    for f in range(folds):
        a = fold != f
        w = np.linalg.solve(X[a].T @ X[a] + 10 * np.diag([0] + [1] * (X.shape[1] - 1)), X[a].T @ target[a])
        pred[~a] = X[~a] @ w
    o = np.argsort(-pred, kind="stable")
    g = np.zeros(len(s0), bool)
    g[o[: np.searchsorted(np.cumsum(steps[o]), budget) + 1]] = True
    return g


def change_groups(d, s0, s1, y0, y1, steps, na0, na1, same, boots):
    """How often the last answer is right, by what the extra looks did to the first one."""
    nd = d.max() + 1
    mult = np.stack([np.bincount(x, minlength=nd) for x in np.random.default_rng(0).integers(0, nd, (boots, nd))])
    groups = {"stopped at the first look": (steps == 0) & ~na0, "same answer after more looks": same & ~na0 & (steps > 0),
              "another answer after more looks": ~same & ~na0 & ~na1, "refusal became an answer": na0 & ~na1}
    share = lambda g: (y1[g].mean(), (mult @ np.bincount(d[g], y1[g], minlength=nd)) / (mult @ np.bincount(d[g], minlength=nd)))  # noqa: E731
    out = {k: {"questions": int(g.sum()), "right_first": round(float(y0[g].mean()), 4), "right_last": ci(*share(g)), "median_first_score": round(float(np.median(s0[g])), 3),
               "median_last_score": round(float(np.median(s1[g])), 3)} for k, g in groups.items()}
    a, b = share(groups["same answer after more looks"]), share(groups["another answer after more looks"])
    out["same_minus_another"] = ci(a[0] - b[0], a[1] - b[1])
    return out


def honest_choice(d, arms, reps=60):
    """Pick the best rule on half of the documents, then measure it on the other half. Removes the reward for having tried several."""
    rng, nd, gain, chosen = np.random.default_rng(0), d.max() + 1, [], np.zeros(len(arms), int)
    for _ in range(reps):
        c, out = rng.permutation(nd) < nd // 2, []
        for side in (c, ~c):
            k = side[d]
            dd = np.unique(d[k], return_inverse=True)[1]
            out.append([recalibrated(dd, [(a[k], b[k])], ALPHA, "document", 2)[0][0] for a, b in arms])
        j = int(np.argmax(out[0]))
        chosen[j] += 1
        gain.append(out[1][j] - out[1][0])
    return {"times_chosen": chosen.tolist(), "yield_gain_on_the_other_half": round(float(np.mean(gain)), 4), "spread_over_splits": round(float(np.std(gain)), 4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", type=Path, required=True)
    ap.add_argument("--judged", type=Path, default=Path("results/labels/longdocurl_judged_full.csv"))
    ap.add_argument("--boots", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=Path("results/baseline_comparison.json"))
    a = ap.parse_args()
    res = {"risk_limit": ALPHA, "status": "exploratory"}
    sets = {n: load(a.logs, n) for n in FILES}
    if a.judged:  # LongDocURL again with model-judged labels, a CSV with qid, correct0, correct
        lab, D = {r["qid"]: r for r in csv.DictReader(open(a.judged))}, sets["LongDocURL"]
        sets["LongDocURL, judged labels"] = D | {"W": np.array([[1 - int(lab[r["qid"]][c]) for c in ("correct0", "correct")] for r in D["rows"]])}
    for name, D in sets.items():
        d, (s0, s1), steps, na0 = D["docs"], D["S"].T, D["steps"], D["refusal0"]
        y0, y1 = (1 - D["W"]).T
        same = np.array([norm(r["draft0"]) == norm(r["draft"]) for r in D["rows"]])
        R = rules(s0, y0, na0, s1, y1, steps)
        use = lambda g: (np.where(g, s1, s0), np.where(g, y1, y0))  # noqa: E731
        low, ref = R["lowest scores, same number of looks"], R["only after a refusal"]
        best, trig = s1 >= s0, trained_trigger(D, s0, na0, y1 - y0, steps[na0].sum(), steps)
        arms = {
            "one look (selective prediction with risk control)": ((s0, y0), 0),
            "always look again (our loop)": ((s1, y1), 1),
            "look again on low scores (targeted acquisition, as in BCEA)": (use(low), steps[low].sum() / steps.sum()),
            "keep the higher-scored of the two answers": (use(best), 1),
            "show only if both looks agree (self-consistency)": ((np.where(same, s1, 0), y1), 1),
            "look again only after a refusal (ours)": (use(ref), steps[ref].sum() / steps.sum()),
            "trained trigger, same number of looks (cross-fitted)": (use(trig), steps[trig].sum() / steps.sum())}
        rng = np.random.default_rng(0)
        picks = []
        for _ in range(RANDOM):
            o = rng.permutation(len(d))
            g = np.zeros(len(d), bool)
            g[o[: np.searchsorted(np.cumsum(steps[o]), steps[ref].sum()) + 1]] = True
            picks.append(use(g))
        pt, dr, ac, acd = recalibrated(d, [v[0] for v in arms.values()], ALPHA, "document", a.boots)
        rp, _, ra, _ = recalibrated(d, picks, ALPHA, "document", 2)
        out = {k: {"extra_looks": round(float(v[1]), 3), "accuracy": round(float(ac[i]), 4), "yield": round(float(pt[i]), 4),
                   "yield_minus_one_look": ci(pt[i] - pt[0], dr[i] - dr[0]), "accuracy_minus_always": ci(ac[i] - ac[1], acd[i] - acd[1])}
               for i, (k, v) in enumerate(arms.items())}
        out["random questions, same number of looks (mean of 20)"] = {"extra_looks": round(float(steps[ref].sum() / steps.sum()), 3), "accuracy": round(float(np.mean(ra)), 4),
                                                                    "yield": round(float(np.mean(rp)), 4)}
        out["trained_trigger_agrees_with_refusal_rule"] = round(float((trig == ref).mean()), 3)
        out["groups"] = change_groups(d, s0, s1, y0, y1, steps, na0, D["refusal"], same, a.boots)
        out["honest_choice"] = honest_choice(d, [v[0] for v in list(arms.values())[:6]])
        res[name] = out
        print(name)
        print("  ", out["honest_choice"], out["groups"])
        for k, v in list(out.items())[:8]:
            print(f"  {k:62s} {v['extra_looks']:.2f} acc {v['accuracy']:.3f} yield {v['yield']:.3f} {v.get('yield_minus_one_look', '')} {v.get('accuracy_minus_always', '')}")
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
