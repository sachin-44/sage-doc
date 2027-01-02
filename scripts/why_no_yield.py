"""Why accuracy gained by looking again does not become answers a risk-controlled system may give. Logs only, no model calls.

    python scripts/why_no_yield.py --logs <folder made by scripts/get_logs.py> --out results/why_no_yield.json

Written after a simulated review of the first draft. Exploratory. Five parts:
  transitions   what looking again does to refusals and to answers that already existed
  parts         accuracy and yield when only one of these two groups is allowed to change
  recalibrated  the main comparison with thresholds recomputed inside every bootstrap resample, for two ways of weighting risk
  discount      an answer that replaced a different answer keeps the lower of its two scores. Picked after trying four such
                rules on these logs, so its numbers are optimistic. docs/PROTOCOL.md fixes a test on unseen documents
  dilution      expected share of right answers shown if old answers stayed as they were and new attempts were as good as
                first-look attempts
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from coverage_study import FILES, load  # noqa: E402

GRID, STOP = np.linspace(0, 1, 1001), 0.9
norm = lambda t: " ".join(str(t).lower().split()).strip(" .")  # noqa: E731


def tables(d, s, y):
    """Per document and threshold: number of right and wrong answers shown."""
    nd, j = d.max() + 1, np.searchsorted(GRID, s, side="right") - 1  # shown at every threshold up to index j
    out = []
    for v in (y, 1 - y):
        t = np.zeros((nd, len(GRID)))
        np.add.at(t, (d, j), v)
        out.append(t[:, ::-1].cumsum(1)[:, ::-1])
    return out


def yield_draws(right, wrong, m, alpha, mult, rng, splits, weighting):
    """Yield for each row of document multiplicities, averaged over random half splits of the distinct documents."""
    tot = np.zeros(len(mult))
    seen = np.zeros(len(mult))
    loss = wrong / m[:, None] if weighting == "document" else wrong
    for _ in range(splits):
        cal = np.argsort(rng.random(mult.shape), 1) < mult.shape[1] // 2
        w = mult * cal
        if weighting == "document":
            r = (w @ loss + 1) / (w.sum(1, keepdims=True) + 1)
        else:  # plug-in question-level risk, no finite-sample term
            r = (w @ loss) / (w @ m)[:, None]
        ok = r <= alpha + 1e-12
        j = np.where(ok.any(1), ok.argmax(1), len(GRID) - 1)
        t = mult * ~cal
        tot += np.where(ok.any(1), np.einsum("bi,ib->b", t, right[:, j]), 0)
        seen += t @ m
    return tot / seen


def recalibrated(d, arms, alpha, weighting, boots, splits=20, splits0=400):
    """arms: list of (score, right). Returns point values and bootstrap draws. All arms share resamples and splits."""
    nd = d.max() + 1
    m = np.bincount(d).astype(float)
    mult = np.stack([np.bincount(x, minlength=nd) for x in np.random.default_rng(0).integers(0, nd, (boots, nd))]).astype(float)
    T = [tables(d, s, y) for s, y in arms]
    pt = [yield_draws(r, w, m, alpha, np.ones((1, nd)), np.random.default_rng(1), splits0, weighting)[0] for r, w in T]
    dr = [yield_draws(r, w, m, alpha, mult, np.random.default_rng(2), splits, weighting) for r, w in T]
    acc = [np.bincount(d, y, minlength=nd) for _, y in arms]
    return pt, dr, [a.sum() / m.sum() for a in acc], [(mult @ a) / (mult @ m) for a in acc]


def ci(point, draws):
    return [round(float(point), 4), *np.nanpercentile(draws, [2.5, 97.5]).round(4).tolist()]


def study(D, y0, y, keep, boots):
    d = np.unique(D["docs"][keep], return_inverse=True)[1]
    (s0, s1), na0, na1 = D["S"][keep].T, D["refusal0"][keep], D["refusal"][keep]
    y0, y, n = y0[keep].astype(float), y[keep].astype(float), D["steps"][keep]
    rows = [r for r, k in zip(D["rows"], keep) if k]
    same = np.array([norm(r["draft0"]) == norm(r["draft"]) for r in rows])
    out = {"questions": len(d), "refusals": [round(float(na0.mean()), 4), round(float(na1.mean()), 4)], "transitions": {}}
    for k, g in (("refusal_to_answer", na0 & ~na1), ("answer_to_answer", ~na0 & ~na1), ("answer_to_refusal", ~na0 & na1), ("refusal_to_refusal", na0 & na1)):
        out["transitions"][k] = {"n": int(g.sum()), "right_before": int(y0[g].sum()), "right_after": int(y[g].sum())}
    late = (n > 0) & (s1 >= STOP) & ~na1
    out["late_high_score"] = {k: {"n": int(g.sum()), "right": round(float(y[g].mean()), 4)} for k, g in (
        ("same_answer", late & ~na0 & same), ("answer_replaced", late & ~na0 & ~same), ("was_a_refusal", late & na0))}

    replaced = ~na0 & ~na1 & ~same
    discounted = np.where(replaced, np.minimum(s0, s1), s1)
    a0, a1 = y0 * ~na0, y * ~na1  # right real answers
    conv = na0 & ~na1
    arms = [(s0, y0), (s1, y), (np.where(conv, s1, s0), np.where(conv, y, y0)), (np.where(conv, s0, s1), np.where(conv, y0, y)), (discounted, y)]
    pick = lambda full: arms if full else [arms[0], arms[1], arms[4]]  # noqa: E731
    out["parts"], out["recalibrated"], out["discount"] = {}, {}, {"replaced": int(replaced.sum())}
    for w in ("document", "question"):
        for a in ("0.05", "0.1", "0.15", "0.2") if w == "document" else ("0.1",):
            pt, dr, ac, acd = recalibrated(d, pick(a == "0.1" and w == "document"), float(a), w, boots)
            real = [z.mean() for z in (a0, a1)]
            mult = np.stack([np.bincount(x, minlength=d.max() + 1) for x in np.random.default_rng(0).integers(0, d.max() + 1, (boots, d.max() + 1))])
            den = mult @ np.bincount(d)
            reald = [(mult @ np.bincount(d, z)) / den for z in (a0, a1)]
            out["recalibrated"][f"{w}|{a}"] = {
                "yield_first": ci(pt[0], dr[0]), "yield_final": ci(pt[1], dr[1]), "yield_gain": ci(pt[1] - pt[0], dr[1] - dr[0]),
                "accuracy_gain": ci(ac[1] - ac[0], acd[1] - acd[0]), "real_answer_gain": ci(real[1] - real[0], reald[1] - reald[0]),
                "yield_minus_real_answer_gain": ci(pt[1] - pt[0] - real[1] + real[0], dr[1] - dr[0] - reald[1] + reald[0]),
                "share_of_right_real_answers_shown": {"first": ci(pt[0] / real[0], dr[0] / reald[0]), "final": ci(pt[1] / real[1], dr[1] / reald[1]),
                                                      "gain": ci(pt[1] / real[1] - pt[0] / real[0], dr[1] / reald[1] - dr[0] / reald[0])}}
            out["discount"][f"{w}|{a}"] = {"yield": ci(pt[-1], dr[-1]), "gain_over_last_look": ci(pt[-1] - pt[1], dr[-1] - dr[1]),
                                           "gain_over_one_look": ci(pt[-1] - pt[0], dr[-1] - dr[0])}
            if len(pt) == 5:
                for i, k in ((2, "only_refusals_that_became_answers"), (3, "everything_else")):
                    out["parts"][k] = {"accuracy_gain": ci(ac[i] - ac[0], acd[i] - acd[0]), "yield_gain": ci(pt[i] - pt[0], dr[i] - dr[0])}
    # dilution: answers present at the first look keep their own score and label, and only new attempts are redrawn
    rng, pool, tgt, m, sh = np.random.default_rng(3), np.flatnonzero(~na0), np.flatnonzero(conv), np.bincount(d).astype(float), []
    for _ in range(300):
        q = rng.choice(pool, len(tgt))
        s, z = np.where(na0, 0, s0), a0.copy()
        s[tgt], z[tgt] = s0[q], y0[q]
        r, w = tables(d, s, z)
        w[:, 0] = w[:, 1]  # refusals sit at score 0 and are never shown
        sh.append(yield_draws(r, w, m, .1, np.ones((1, len(m))), rng, 40, "document")[0] / z.mean())
    out["dilution_share"] = ci(np.mean(sh), sh)
    both = ~na0 & ~na1
    out["flips_among_answered_twice"] = {"wrong_to_right": int((both & (y > y0)).sum()), "right_to_wrong": int((both & (y < y0)).sum())}
    pt, dr, ac, acd = recalibrated(d, arms[:2], 0.1, "document", boots)
    out["yield_gain_minus_half_accuracy_gain"] = ci(pt[1] - pt[0] - (ac[1] - ac[0]) / 2, dr[1] - dr[0] - (acd[1] - acd[0]) / 2)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", type=Path, required=True)
    ap.add_argument("--ldu_judged", type=Path)
    ap.add_argument("--boots", type=int, default=2000)
    ap.add_argument("--only", help="one benchmark name, to run parts side by side")
    ap.add_argument("--out", type=Path, default=Path("results/why_no_yield.json"))
    a = ap.parse_args()
    f = a.logs / "longdocurl_judged_all.jsonl"
    a.ldu_judged = a.ldu_judged or (f if f.exists() else None)
    res = {"status": "exploratory", "boots": a.boots}
    for name in FILES:
        D = load(a.logs, name)
        if a.only in (None, name):
            res[name] = study(D, 1 - D["W"][:, 0], 1 - D["W"][:, 1], np.ones(len(D["docs"]), bool), a.boots)
        k = "LongDocURL, judged labels"
        if name == "LongDocURL" and a.ldu_judged and a.only in (None, k):
            J = {r["qid"]: r for r in map(json.loads, open(a.ldu_judged))}
            keep = np.array([q["qid"] in J for q in D["rows"]])
            g = lambda c: np.array([J[q["qid"]][c] if q["qid"] in J else 0 for q in D["rows"]])  # noqa: E731
            res[k] = study(D, g("correct0"), g("correct"), keep, a.boots)
    a.out.write_text(json.dumps(res, indent=1))
