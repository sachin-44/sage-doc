"""Published ideas replayed on our own logs at the same risk limit. Old logs only, no model calls.

    python scripts/baseline_comparison.py --logs logs --out results/baseline_comparison.json

These are re-implementations of the idea in each paper on our records, not runs of the authors' code or data.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from coverage_study import FILES, load  # noqa: E402
from look_again_rules import rules  # noqa: E402
from why_no_yield import ci, norm, recalibrated  # noqa: E402

ALPHA, RANDOM = 0.10, 20


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", type=Path, required=True)
    ap.add_argument("--boots", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=Path("results/baseline_comparison.json"))
    a = ap.parse_args()
    res = {"risk_limit": ALPHA, "status": "exploratory"}
    for name in FILES:
        D = load(a.logs, name)
        d, (s0, s1), steps, na0 = D["docs"], D["S"].T, D["steps"], D["refusal0"]
        y0, y1 = (1 - D["W"]).T
        same = np.array([norm(r["draft0"]) == norm(r["draft"]) for r in D["rows"]])
        R = rules(s0, y0, na0, s1, y1, steps)
        use = lambda g: (np.where(g, s1, s0), np.where(g, y1, y0))  # noqa: E731
        low, ref = R["lowest scores, same number of looks"], R["only after a refusal"]
        best = s1 >= s0
        arms = {
            "one look (selective prediction with risk control)": ((s0, y0), 0),
            "always look again (our loop)": ((s1, y1), 1),
            "look again on low scores (targeted acquisition, as in BCEA)": (use(low), steps[low].sum() / steps.sum()),
            "keep the higher-scored of the two answers": (use(best), 1),
            "show only if both looks agree (self-consistency)": ((np.where(same, s1, 0), y1), 1),
            "look again only after a refusal (ours)": (use(ref), steps[ref].sum() / steps.sum())}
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
        res[name] = out
        print(name)
        for k, v in out.items():
            print(f"  {k:62s} {v['extra_looks']:.2f} acc {v['accuracy']:.3f} yield {v['yield']:.3f} {v.get('yield_minus_one_look', '')} {v.get('accuracy_minus_always', '')}")
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
