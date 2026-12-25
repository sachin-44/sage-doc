"""When is another look worth its cost? Logs only, no model calls.

    python scripts/look_again_rules.py --logs logs --out results/look_again_rules.json

1. exchange   Splits the change in certified yield into what a fixed threshold gains and what the stricter threshold takes back
              (docs/THEORY.md, identity 1), and gives the odds that new answers must beat.
2. rules      Replays simple rules for who gets the extra looks. Every question was logged with its full loop, and questions do not
              influence each other, so a rule only chooses between the first and the last record of each question.
Exploratory on these logs. The rules are tested on unseen documents by the same functions.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from why_no_yield import GRID, ci, recalibrated, tables  # noqa: E402

ALPHA = 0.10


def exchange(d, s0, y0, s1, y1, alpha=ALPHA, boots=2000):
    """In-sample thresholds with question-weighted risk, so the identity holds exactly. y = right real answer; w = any wrong shown draft."""
    nd, m = d.max() + 1, np.bincount(d).astype(float)
    T = [np.stack(tables(d, s, y)) for s, y in ((s0, y0), (s1, y1))]  # (right, wrong) x doc x threshold
    mult = np.vstack([np.ones(nd), [np.bincount(x, minlength=nd) for x in np.random.default_rng(0).integers(0, nd, (boots, nd))]])
    n = mult @ m
    (r0, w0), (r1, w1) = [[mult @ t / n[:, None] for t in arm] for arm in T]
    j = [np.where((w <= alpha + 1e-12).any(1), (w <= alpha + 1e-12).argmax(1), len(GRID) - 1) for w in (w0, w1)]
    i = np.arange(len(mult))
    right, wrong = r1[i, j[0]] - r0[i, j[0]], w1[i, j[0]] - w0[i, j[0]]
    back, freed = r1[i, j[0]] - r1[i, j[1]], w1[i, j[0]] - w1[i, j[1]]
    with np.errstate(divide="ignore", invalid="ignore"):
        price = np.where(np.abs(freed) > 1e-9, back / freed, np.nan)
    out = {k: ci(v[0], v[1:]) for k, v in (("right_gained_at_old_threshold", right), ("wrong_gained_at_old_threshold", wrong),
                                          ("right_given_back_to_restore_the_limit", back), ("yield_gain", right - back))}
    out["price_right_per_wrong"] = round(float(price[0]), 3)
    shown = float(r0[0, j[0][0]] / w0[0, j[0][0]])
    out["odds_among_all_shown_first_look"] = round(shown, 3)
    # share of a proportional rise in attempts that reaches yield, if new attempts were as good as old ones (docs/THEORY.md, proposition 4)
    lo = np.searchsorted(-w0[0], -(w0[0, j[0][0]] - .02))
    marginal = float((r0[0, j[0][0]] - r0[0, lo]) / (w0[0, j[0][0]] - w0[0, lo]))
    out["marginal_odds_at_the_limit_first_look"], out["share_of_attempts_that_reaches_yield"] = round(marginal, 3), round(1 - marginal / shown, 3)
    out["odds_of_new_answers_right_per_wrong"] = round(float(right[0] / wrong[0]), 3) if abs(wrong[0]) > 1e-9 else None
    return out


def rules(s0, y0, na0, s1, y1, steps, stop=0.9):
    """name -> (questions that get the extra looks). `steps` counts the extra looks the full loop used."""
    order = np.argsort(np.where(na0, 2, s0), kind="stable")  # lowest-scoring real answers first
    budget = steps[na0].sum()
    k = np.searchsorted(np.cumsum(steps[order]), budget)
    low = np.zeros(len(s0), bool)
    low[order[: k + 1]] = True
    both = np.argsort(s0, kind="stable")  # lowest scores first, refusals included
    k = np.searchsorted(np.cumsum(steps[both]), budget)
    mixed = np.zeros(len(s0), bool)
    mixed[both[: k + 1]] = True
    return {"never": np.zeros(len(s0), bool), "always (the system's loop)": np.ones(len(s0), bool), "only after a refusal": na0,
            "lowest scores, same number of looks": mixed, "lowest-scoring answers, same number of looks": low}


def study(d, s0, y0, na0, s1, y1, na1, steps, boots):
    out = {"questions": len(d), "documents": int(d.max() + 1), "exchange": exchange(d, np.where(na0, 0, s0), y0 * ~na0, np.where(na1, 0, s1), y1 * ~na1, boots=boots)}
    R = rules(s0, y0, na0, s1, y1, steps)
    arms = [(np.where(g, s1, s0), np.where(g, y1, y0)) for g in R.values()]
    pt, dr, ac, acd = recalibrated(d, arms, ALPHA, "document", boots)
    nd = d.max() + 1
    mult = np.stack([np.bincount(x, minlength=nd) for x in np.random.default_rng(0).integers(0, nd, (boots, nd))])
    out["rules"] = {}
    for i, (k, g) in enumerate(R.items()):
        used = np.bincount(d, steps * g, minlength=nd)
        tot = np.bincount(d, steps, minlength=nd)
        out["rules"][k] = {"accuracy": round(float(ac[i]), 4), "yield": round(float(pt[i]), 4),
                           "share_of_extra_looks": ci(used.sum() / tot.sum(), (mult @ used) / (mult @ tot)),
                           "accuracy_minus_never": ci(ac[i] - ac[0], acd[i] - acd[0]), "yield_minus_never": ci(pt[i] - pt[0], dr[i] - dr[0]),
                           "accuracy_minus_always": ci(ac[i] - ac[1], acd[i] - acd[1]), "yield_minus_always": ci(pt[i] - pt[1], dr[i] - dr[1])}
    return out


def main():
    from coverage_study import FILES, load
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", type=Path, required=True)
    ap.add_argument("--boots", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=Path("results/look_again_rules.json"))
    a = ap.parse_args()
    res = {"status": "exploratory", "risk_limit": ALPHA}
    for name in FILES:
        D = load(a.logs, name)
        f = lambda d, y0, y, k: study(np.unique(d[k], return_inverse=True)[1], D["S"][k, 0], y0[k].astype(float), D["refusal0"][k], D["S"][k, 1],  # noqa: E731
                                      y[k].astype(float), D["refusal"][k], D["steps"][k], a.boots)
        res[name] = f(D["docs"], 1 - D["W"][:, 0], 1 - D["W"][:, 1], np.ones(len(D["docs"]), bool))
        if name == "LongDocURL":
            J = {r["qid"]: r for r in map(json.loads, open(a.logs / "longdocurl_judged_all.jsonl"))}
            keep = np.array([q["qid"] in J for q in D["rows"]])
            g = lambda c: np.array([J[q["qid"]][c] if q["qid"] in J else 0 for q in D["rows"]])  # noqa: E731
            res["LongDocURL, judged labels"] = f(D["docs"], g("correct0"), g("correct"), keep)
    a.out.write_text(json.dumps(res, indent=1))
    for n in list(res)[2:]:
        print(n, res[n]["exchange"])
        for k, v in res[n]["rules"].items():
            print(f"  {k:45s} acc {v['accuracy']:.3f} yield {v['yield']:.3f} looks {v['share_of_extra_looks'][0]:.2f} "
                  f"acc-always {v['accuracy_minus_always']} yield-always {v['yield_minus_always']} yield-never {v['yield_minus_never']}")


if __name__ == "__main__":
    main()
