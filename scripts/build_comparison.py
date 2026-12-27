"""Saved three-way comparison for the demo: the model alone, normal RAG and SAGE-Doc on the same questions. No model calls.

    python scripts/build_comparison.py

All three use Gemma 4 26B. Normal RAG is the first look at four pages, always shown. SAGE-Doc is the live rule at the 10% limit, with
every document left out of the calibration that decides about it. The examples are drawn at random within five kinds, with a fixed seed,
and two of the kinds are SAGE-Doc's own failures.
"""
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from build_profiles import gemma_rows  # noqa: E402
from no_document_baseline import score as baseline_score  # noqa: E402
from protocol_2_tests import second_score  # noqa: E402
from sagedoc.agent.loop import is_not_answerable as refused  # noqa: E402
from sagedoc.calibration.profile import _threshold  # noqa: E402

LIMIT, EACH = 0.10, 2
KINDS = {"rag_wrong_sage_silent": "Normal RAG is wrong, SAGE-Doc stays silent", "both_right": "Both give the right answer",
         "alone_right": "The model already knew the answer", "sage_wrong": "SAGE-Doc fails: it shows a wrong answer",
         "sage_missed": "SAGE-Doc fails: it hides a right answer"}


def decide(rows):
    """Final look and whether the app shows it, with the document itself left out of calibration."""
    look = [r["look2"] if refused(r["look1"]["draft"]) else r["look1"] for r in rows]
    s, y, d = np.array([second_score(x) for x in look]), np.array([x["correct"] for x in look], float), np.array([r["doc_id"] for r in rows])
    shown = np.zeros(len(rows), bool)
    for doc in np.unique(d):
        out = d == doc
        shown[out] = s[out] >= _threshold(s[~out], 1 - y[~out], d[~out], LIMIT)
    return look, shown


def kind(alone, first, last, shown):
    if shown and not last["correct"]:
        return "sage_wrong"
    if shown and alone["correct"] and first["correct"]:
        return "alone_right"
    if shown and first["correct"] and not alone["correct"]:
        return "both_right"
    if not shown and first["correct"]:
        return "sage_missed"
    if not shown and not refused(first["draft"]) and not first["correct"]:
        return "rag_wrong_sage_silent"
    return None


def share(right, silent):
    return {"right": round(float(np.mean(right)), 4), "wrong": round(float(np.mean(~right & ~silent)), 4), "silent": round(float(np.mean(silent)), 4)}


def main():
    alone = {r["qid"]: r for r in map(json.loads, (ROOT / "results/no_document/gemma.jsonl").open())}
    rows = gemma_rows()
    if missing := sum(r["qid"] not in alone for r in rows):
        sys.exit(f"{missing} questions have no answer without the document yet.")
    look, shown = decide(rows)
    a, f = [alone[r["qid"]] for r in rows], [r["look1"] for r in rows]
    ok = lambda xs: np.array([x["correct"] == 1 for x in xs])  # noqa: E731
    no = lambda xs: np.array([refused(x["draft"]) for x in xs])  # noqa: E731
    systems = {"The AI without the document": share(ok(a) & ~no(a), no(a)), "Normal RAG": share(ok(f) & ~no(f), no(f)), "SAGE-Doc at a 10% limit": share(ok(look) & shown, ~shown)}
    pools = {k: [] for k in KINDS}
    for i in sorted(range(len(rows)), key=lambda i: rows[i]["qid"]):
        k, r = kind(a[i], f[i], look[i], shown[i]), rows[i]
        if k and len(r["question"]) < 170 and max(len(r["gold"]), len(a[i]["draft"]), len(look[i]["draft"]), len(f[i]["draft"])) < 80:
            pools[k].append({"kind": k, "question": r["question"], "gold": r["gold"], "alone": a[i]["draft"], "rag": f[i]["draft"], "sage": look[i]["draft"] if shown[i] else None,
                             "correct": {"alone": a[i]["correct"], "rag": f[i]["correct"], "sage": int(look[i]["correct"] and shown[i])}, "doc_id": r["doc_id"]})
    rng = random.Random(26)
    cases = [c for k in KINDS for c in rng.sample(pools[k], min(EACH, len(pools[k])))]
    out = {"model": "Gemma 4 26B", "questions": len(rows), "documents": len({r["doc_id"] for r in rows}), "systems": systems, "kinds": KINDS,
           "pool_sizes": {k: len(v) for k, v in pools.items()}, "cases": cases}
    (ROOT / "app/demo_data/comparison.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({**out, "cases": len(cases)}, indent=1), json.dumps(baseline_score(a, rows)["accuracy_gain_from_the_pages"]))


if __name__ == "__main__":
    main()
