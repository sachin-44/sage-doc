"""Baselines, risk-coverage curves and risk at several limits, from saved records only. Exploratory: the unseen records were
already used by the fixed tests, so nothing here is a confirmatory claim.

    python scripts/evaluation_suite.py            # about a minute on a CPU; writes results/evaluation_suite.json

Both systems use the live rule: look again only after a refusal. Every method is calibrated the same way (conformal risk
control over whole documents, on a random half of the documents) and measured on the other half, 200 times.
Reported per limit: right answers shown over all questions, wrong answers over all questions, wrong answers over shown
answers, share answered, and how often nothing at all could be shown.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from build_profiles import gemma_rows, lines  # noqa: E402
from protocol_2_tests import second_score  # noqa: E402
from why_no_yield import ci, norm, recalibrated  # noqa: E402

from sagedoc.agent.loop import is_not_answerable as refused  # noqa: E402
from sagedoc.calibration.doc_risk import envelope_loss, macro_threshold, make_grid  # noqa: E402

LIMITS, SPLITS, GRID, BOOTS = (0.01, 0.02, 0.05, 0.10, 0.15, 0.20), 200, make_grid(1001), 1000


def gemma():
    rows = gemma_rows()
    look = [r["look2"] if refused(r["look1"]["draft"]) else r["look1"] for r in rows]
    y = np.array([x["correct"] for x in look], float)
    na = np.array([refused(x["draft"]) for x in look])
    said = np.array([x["said"] / 100 for x in look])
    same = np.array([np.mean([norm(r[k]["draft"]) == norm(x["draft"]) for k in ("look1", "redraft", "look2") if k in r]) for r, x in zip(rows, look)])
    tie = np.random.default_rng(5).random(len(rows)) * 1e-3
    methods = {
        "SAGE-Doc score (stated chance, ties by words found on the page)": np.array([second_score(x) for x in look]),
        "Stated confidence only": np.where(na, 0, said),
        "Words found on the page only": np.where(na, 0, [x["words_on_page"] for x in look]),
        "Self-consistency, share of drafts that agree (2 or 3)": np.where(na, 0, same * 0.99 + tie),
        "Random abstention": np.random.default_rng(7).random(len(rows)),
    }
    return "Gemma 4 26B, free API", rows, y, methods


def qwen():
    rows = [r for i in range(3) for r in lines(f"results/unseen/shard{i}.jsonl")]
    end = ["" if refused(r["draft0"]) else "0" for r in rows]
    y = np.array([float(r["correct" + e]) for r, e in zip(rows, end)])
    s = np.array([0.0 if refused(r["draft" + e]) else float(r["score" + e] or 0) for r, e in zip(rows, end)])
    methods = {"SAGE-Doc score (Qwen2.5-VL-3B support score)": s, "Random abstention": np.random.default_rng(7).random(len(rows))}
    return "Qwen2.5-VL-7B reader, free Kaggle GPUs", rows, y, methods


def curve(s, y):
    """Risk among answered questions at each coverage, answering the highest scores first. AURC = its mean."""
    o = np.argsort(-s, kind="stable")
    risk = np.cumsum(1 - y[o]) / np.arange(1, len(y) + 1)
    pts = np.linspace(0.01, 1, 100)
    at = risk[np.maximum(0, np.ceil(pts * len(y)).astype(int) - 1)]
    return float(risk.mean()), [[round(float(c), 2), round(float(r), 4)] for c, r in zip(pts, at)]


def splits(d, s, y, alpha, groups):
    """Mean over random document halves: right/all, wrong/all, wrong/shown, shown/all, share of splits showing nothing,
    and the per-document risk on the test half, which conformal risk control keeps at or below the limit on average."""
    nd, loss, out = d.max() + 1, envelope_loss(s, 1 - y, GRID), []
    for rep in range(SPLITS):
        cal = np.isin(d, np.random.default_rng([3, rep]).permutation(nd)[: nd // 2])
        t = macro_threshold(loss[cal], groups[cal], alpha, GRID)
        a, te = (s >= t) & ~cal, ~cal
        doc_risk = np.bincount(d[te], (a * (1 - y))[te], minlength=nd)[np.unique(d[te])] / np.bincount(d[te], minlength=nd)[np.unique(d[te])]
        out.append([(a * y).sum() / te.sum(), (a * (1 - y)).sum() / te.sum(), (a * (1 - y)).sum() / max(a.sum(), 1),
                    a.sum() / te.sum(), float(not np.isfinite(t)), doc_risk.mean()])
    m = np.array(out).mean(0)
    keys = ("right_over_all", "wrong_over_all", "wrong_over_shown", "shown", "splits_showing_nothing", "mean_document_risk")
    return dict(zip(keys, m.round(4).tolist()))


def system(load):
    name, rows, y, methods = load()
    d = np.unique([r["doc_id"] for r in rows], return_inverse=True)[1]
    qid = np.arange(len(rows))
    main = next(iter(methods))
    out = {"system": name, "questions": len(rows), "documents": int(d.max() + 1), "accuracy": round(float(y.mean()), 4),
           "always_answer": {"right_over_all": round(float(y.mean()), 4), "wrong_over_all": round(float(1 - y.mean()), 4), "shown": 1.0}, "methods": {}}
    for k, s in methods.items():
        aurc, pts = curve(s, y)
        out["methods"][k] = {"aurc": round(aurc, 4), "risk_coverage": pts,
                             "by_limit": {f"{a:.2f}": splits(d, s, y, a, d) for a in LIMITS}}
    out["methods"][main + ", calibrated per question instead of per document"] = {
        "by_limit": {f"{a:.2f}": splits(d, methods[main], y, a, qid) for a in LIMITS}}
    pt, dr, _, _ = recalibrated(d, [(s, y) for s in methods.values()], 0.10, "document", BOOTS)
    out["yield_at_10_minus_sage_doc"] = {k: ci(pt[i] - pt[0], dr[i] - dr[0]) for i, k in enumerate(methods) if i}
    rng, nd = np.random.default_rng(9), d.max() + 1
    draws = {k: [] for k in methods}
    for _ in range(500):
        ix = np.concatenate([np.flatnonzero(d == j) for j in rng.integers(0, nd, nd)])
        base = curve(methods[main][ix], y[ix])[0]
        for k, s in methods.items():
            draws[k].append(curve(s[ix], y[ix])[0] - base)
    out["aurc_minus_sage_doc"] = {k: ci(out["methods"][k]["aurc"] - out["methods"][main]["aurc"], np.array(v)) for k, v in draws.items() if k != main}
    best = y.copy()  # an oracle that shows exactly the right answers: the ceiling for any score
    out["oracle_aurc"] = round(curve(best, y)[0], 4)
    return out


if __name__ == "__main__":
    res = {"note": "Exploratory, from saved records. Labels: rule-based matching.", "systems": [system(gemma), system(qwen)]}
    (ROOT / "results/evaluation_suite.json").write_text(json.dumps(res, indent=1))
    for s in res["systems"]:
        print(s["system"], s["questions"], "acc", s["accuracy"], "oracle AURC", s["oracle_aurc"])
        for k, v in s["methods"].items():
            b = v["by_limit"]["0.10"]
            print(f"  {k[:60]:60s} AURC {v.get('aurc', '-')}  @10%: right {b['right_over_all']} wrong/all {b['wrong_over_all']} wrong/shown {b['wrong_over_shown']} shown {b['shown']} doc risk {b['mean_document_risk']}")
        print("  yield diff vs SAGE @10%", s["yield_at_10_minus_sage_doc"]); print("  AURC diff", s["aurc_minus_sage_doc"])
