"""Tests added to docs/PROTOCOL.md on 23 December 2026, before any confirmatory run: H2b, H4 and H5.

    python scripts/confirmatory_amendment.py <results.jsonl> [more shards ...]
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from confirmatory_analysis import arrays, read, refused  # noqa: E402
from why_no_yield import norm, recalibrated  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MARGIN = 0.03
MISSING = {"score0": 0.0, "correct0": 0, "score": 0.0, "correct": 0, "n_steps": 0, "draft0": "Not answerable", "draft": "Not answerable"}


def complete(rows, expected):
    have = {r["qid"] for r in rows}
    lost = [q | MISSING for q in expected if q["qid"] not in have]
    print(f"{len(rows)} records, {len(lost)} questions without a record counted as wrong and never shown")
    return rows + lost


def two_sided(draws, null=0.0):
    """Bootstrap p-value: twice the smaller tail beyond the null value."""
    x = draws[~np.isnan(draws)]
    return min(1.0, 2 * (1 + min((x <= null).sum(), (x >= null).sum())) / (len(x) + 1))


def analyse(rows, boots=2000, verdicts=True):
    d, s0, y0, s1, y = arrays(rows)[:5]
    na0, na1 = (np.array([refused(r[k]) for r in rows]) for k in ("draft0", "draft"))
    same = np.array([norm(r["draft0"]) == norm(r["draft"]) for r in rows])
    replaced, both = ~na0 & ~na1 & ~same, ~na0 & ~na1
    pt, dr, acc, accd = recalibrated(d, [(s0, y0), (s1, y), (np.where(replaced, np.minimum(s0, s1), s1), y)], 0.10, "document", boots)
    nd = d.max() + 1
    mult = np.stack([np.bincount(x, minlength=nd) for x in np.random.default_rng(0).integers(0, nd, (boots, nd))])
    net = np.bincount(d, (y - y0) * both, minlength=nd)
    h5 = (mult @ net) / (mult @ np.bincount(d))
    half = dr[1] - dr[0] - (accd[1] - accd[0]) / 2
    tests = {
        "H2b": (pt[1] - pt[0] - (acc[1] - acc[0]) / 2, half, two_sided(half), lambda lo, hi: hi < 0),
        "H4": (pt[2] - pt[1], dr[2] - dr[1], two_sided(dr[2] - dr[1]), lambda lo, hi: lo > 0),
        "H5": (net.sum() / len(d), h5, max(((h5 <= -MARGIN).sum() + 1) / (boots + 1), ((h5 >= MARGIN).sum() + 1) / (boots + 1)) * 2,
               lambda lo, hi: lo > -MARGIN and hi < MARGIN)}
    out, alive = {"questions": len(d), "yield": {"one_look": pt[0], "last_look": pt[1], "discount": pt[2]},
                  "share_of_right_drafts_shown_change": float(pt[1] / acc[1] - pt[0] / acc[0]),
                  "H2_with_missing_as_wrong": [float(pt[1] - pt[0] - acc[1] + acc[0]), *np.nanpercentile(dr[1] - dr[0] - accd[1] + accd[0], [2.5, 97.5]).tolist()]}, True
    holm = sorted(("H4", "H5"), key=lambda k: tests[k][2])
    for k in ("H2b", *holm):  # H2b carries the title and is tested on its own at 5%; H4 and H5 share a Holm correction
        point, draws, p, passes = tests[k]
        lo, hi = np.nanpercentile(draws, [2.5, 97.5])
        if k == "H2b":
            ok = p <= 0.05
        else:
            ok = alive = alive and p <= 0.05 / (2 - holm.index(k))
        out[k] = {"point": float(point), "lo": float(lo), "hi": float(hi), "p": float(p), "supported": bool(ok and passes(lo, hi)) if verdicts else None}
        print(f"{k}: {point:+.4f} [{lo:+.4f}, {hi:+.4f}] p={p:.4f} {'no verdict, incomplete' if not verdicts else 'SUPPORTED' if out[k]['supported'] else 'NOT SUPPORTED'}")
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    want = list(csv.DictReader(open(ROOT / "protocol/longdocurl_unseen_questions.csv")))
    got = [r for r in read(sys.argv[1:]) if r["qid"] in {q["qid"] for q in want}]
    enough = len(got) >= 0.95 * len(want)
    if not enough:
        print("WARNING: more than 5% of the questions have no record. Finish the runs first. No verdicts are given.")
    (ROOT / "results/confirmatory_amendment.json").write_text(json.dumps(analyse(complete(got, want), verdicts=enough), indent=1))
