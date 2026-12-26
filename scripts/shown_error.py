"""What if the limit applied to the answers that are shown? Records only, no model calls.

    python scripts/shown_error.py --logs <logs with complete judged labels> --out results/shown_error.json
    python scripts/shown_error.py --unseen <shard 0> <shard 1> <shard 2> --out results/shown_error_unseen.json     # only after the fixed tests

The paper limits wrong shown answers as a share of ALL questions. A reader of one shown answer cares about the share of SHOWN answers
that are wrong (the selective error). Written on 26 December 2026 after an outside review asked for it. Exploratory: every record used here
had been analysed before. The unseen records of the first system are read only with --unseen, which runs after the fixed tests (docs/PROTOCOL_2.md).

1. at_the_10_limit  How often shown answers are wrong under the paper's own rule.
2. matched          The lowest threshold whose selective error on half of the documents, counted as (wrong + 1) / (shown + 1), is within a
                    target. Yield and selective error are then measured on the other half. This is a plug-in rule and carries no guarantee.
3. best_shown       Selective error of the highest-scoring 2, 5 and 10% of questions.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from confirmatory_amendment import complete  # noqa: E402
from coverage_study import FILES, load  # noqa: E402
from protocol_2_tests import ROOT, refused, second_score, whole_documents  # noqa: E402
from why_no_yield import ci, norm, tables  # noqa: E402

TARGETS = (0.10, 0.20, 0.30, 0.40, 0.50)


def draws(right, wrong, m, target, mult, rng, splits, rule):
    """Yield and selective error for each row of document multiplicities, pooled over random half splits."""
    R = W = N = 0
    for _ in range(splits):
        cal = np.argsort(rng.random(mult.shape), 1) < mult.shape[1] // 2
        w = mult * cal
        if rule == "shown":
            bad = w @ wrong
            ok = (bad + 1) / (bad + w @ right + 1) <= target + 1e-12
        else:  # the paper's rule: conformal risk control over documents, share of all questions
            ok = (w @ (wrong / m[:, None]) + 1) / (w.sum(1, keepdims=True) + 1) <= target + 1e-12
        j, some, t = ok.argmax(1), ok.any(1), mult * ~cal
        R = R + np.where(some, np.einsum("bi,ib->b", t, right[:, j]), 0)
        W = W + np.where(some, np.einsum("bi,ib->b", t, wrong[:, j]), 0)
        N = N + t @ m
    with np.errstate(invalid="ignore", divide="ignore"):
        return R / N, W / (R + W)


def study(d, arms, boots, splits=20, splits0=400):
    """arms: name -> (score, right). The first arm is the reference for differences. A score of 0 is never shown."""
    nd, m = d.max() + 1, np.bincount(d).astype(float)
    mult = np.stack([np.bincount(x, minlength=nd) for x in np.random.default_rng(0).integers(0, nd, (boots, nd))]).astype(float)
    T = {k: tables(d, s, y) for k, (s, y) in arms.items()}
    for r, w in T.values():
        r[:, 0], w[:, 0] = r[:, 1], w[:, 1]

    def run(target, rule):
        out, dr = {}, {}
        for k, (r, w) in T.items():
            (y0, e0), dr[k] = draws(r, w, m, target, np.ones((1, nd)), np.random.default_rng(1), splits0, rule), draws(r, w, m, target, mult, np.random.default_rng(2), splits, rule)
            out[k] = {"yield": ci(y0[0], dr[k][0]), "wrong_among_shown": ci(e0[0], dr[k][1]) if np.isfinite(e0[0]) else None}
        first = next(iter(T))
        for k in list(T)[1:]:
            out[k]["yield_minus_" + first] = ci(out[k]["yield"][0] - out[first]["yield"][0], dr[k][0] - dr[first][0])
        return out

    out = {"questions": len(d), "documents": int(nd), "at_the_10_limit": run(0.10, "all"), "matched": {f"{t:.2f}": run(t, "shown") for t in TARGETS}, "best_shown": {}}
    for k, (s, y) in arms.items():
        o = np.argsort(-s, kind="stable")
        out["best_shown"][k] = {str(p): round(1 - float(y[o[: round(p * len(s))]].mean()), 3) for p in (0.02, 0.05, 0.10)}
    return out


def first_system(D, y0, y1, keep, boots):
    rows = [r for r, k in zip(D["rows"], keep) if k]
    return looks(rows, D["docs"][keep], *D["S"][keep].T, y0[keep].astype(float), y1[keep].astype(float), boots)


def looks(rows, docs, s0, s1, y0, y1, boots):
    d = np.unique(docs, return_inverse=True)[1]
    same = np.array([norm(r["draft0"]) == norm(r["draft"]) for r in rows])
    return study(d, {"one look": (s0, y0), "last look": (s1, y1), "check": (np.where(same, s1, 0), y1)}, boots)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", type=Path)
    ap.add_argument("--unseen", type=Path, nargs=3)
    ap.add_argument("--boots", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=ROOT / "results/shown_error.json")
    a = ap.parse_args()
    if a.unseen:
        want = list(csv.DictReader(open(ROOT / "protocol/longdocurl_unseen_questions.csv")))
        ids = {q["qid"] for q in want}
        have = {r["qid"]: r for f in a.unseen for r in map(json.loads, open(f)) if r["qid"] in ids and not r.get("error")}
        if len(have) < 0.95 * len(want):
            sys.exit(f"{len(have)} of {len(want)} questions: the runs are not complete, so nothing is computed.")
        rows = complete(list(have.values()), want)
        col = lambda k: np.nan_to_num(np.array([float(r[k] or 0) for r in rows]))  # noqa: E731
        res = {"status": "description, planned on 26 December 2026 before the unseen records were opened",
               "unseen": looks(rows, [r["doc_id"] for r in rows], col("score0"), col("score"), col("correct0"), col("correct"), a.boots)}
        a.out.write_text(json.dumps(res, indent=1))
        return print(json.dumps(res["unseen"]))
    res = {"status": "exploratory, written after an outside review on 26 December 2026"}
    for name in FILES:
        D = load(a.logs, name)
        res[name] = first_system(D, 1 - D["W"][:, 0], 1 - D["W"][:, 1], np.ones(len(D["docs"]), bool), a.boots)
        if name == "LongDocURL":
            J = {r["qid"]: r for r in map(json.loads, open(a.logs / "longdocurl_judged_all.jsonl"))}
            g = lambda c: np.array([J[q["qid"]][c] if q["qid"] in J else 0 for q in D["rows"]])  # noqa: E731
            res["LongDocURL, judged labels"] = first_system(D, g("correct0"), g("correct"), np.array([q["qid"] in J for q in D["rows"]]), a.boots)
    want = list(csv.DictReader(open(ROOT / "protocol/longdocurl_unseen_questions.csv")))
    rows = whole_documents([json.loads(x) for x in open(ROOT / "results/second_system/unseen_documents.jsonl")], want, (ROOT / "protocol/second_system_docs.txt").read_text().split())
    d = np.unique([r["doc_id"] for r in rows], return_inverse=True)[1]
    S = {k: np.array([second_score(r[k]) for r in rows]) for k in ("look1", "redraft", "look2")}
    Y = {k: np.array([r[k]["correct"] and not refused(r[k]["draft"]) for r in rows], float) for k in S}
    same = {k: np.array([norm(r["look1"]["draft"]) == norm(r[k]["draft"]) for r in rows]) for k in ("redraft", "look2")}
    res["second system"] = study(d, {"one look": (S["look1"], Y["look1"]), "last look": (S["look2"], Y["look2"]), "check": (np.where(same["look2"], S["look2"], 0), Y["look2"]),
                                     "check by redraft": (np.where(same["redraft"], S["redraft"], 0), Y["redraft"])}, a.boots)
    a.out.write_text(json.dumps(res, indent=1))
    for n, r in list(res.items())[1:]:
        print(n, r["best_shown"])
        for t, x in [("paper rule 10%", r["at_the_10_limit"]), *r["matched"].items()]:
            print(" ", t, {k: (v["yield"][0], v["wrong_among_shown"], v.get("yield_minus_one look")) for k, v in x.items()})


if __name__ == "__main__":
    main()
