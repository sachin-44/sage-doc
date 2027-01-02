"""Score reliability, failure types, results by kind of question and document, and cost, from saved records only.

    python scripts/analysis_extra.py --meta LongDocURL_public_with_subtask_category.jsonl     # seconds; writes results/analysis_extra.json

Exploratory. Each system is held at its live threshold for the 10% limit (sagedoc/calibration/profiles), which was fitted on
these same questions, so risk inside a group here shows how evenly the errors fall, not a new guarantee.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from build_profiles import gemma_rows, lines  # noqa: E402
from protocol_2_tests import second_score  # noqa: E402

from sagedoc.agent.loop import is_not_answerable as refused  # noqa: E402


def threshold(name):
    return json.loads((ROOT / f"sagedoc/calibration/profiles/{name}.json").read_text())["limits"]["0.10"]["threshold"]


def gemma(meta):
    out = []
    for r in gemma_rows():
        again = refused(r["look1"]["draft"]) and "look2" in r
        x = r["look2"] if again else r["look1"]
        read = r["pages"][:6 if again else 4]
        out.append({"qid": r["qid"], "doc": r["doc_id"], "score": second_score(x), "conf": x["said"] / 100, "y": float(x["correct"]),
                    "refused": refused(x["draft"]), "hit": bool(set(read) & set(meta[r["qid"]]["ev"])), "seconds": r["seconds"], "calls": 1 + again})
    return "Gemma 4 26B", out, threshold("live_gemma")


def qwen(meta):
    out = []
    for r in (r for i in range(3) for r in lines(f"results/unseen/shard{i}.jsonl")):
        e = "" if refused(r["draft0"]) else "0"
        s = 0.0 if refused(r["draft" + e]) else float(r["score" + e] or 0)
        steps = int(r["n_steps"]) if e == "" else 0
        read = {p + 1 for p in r["retrieved_pages"]}  # logs count pages from 0, the benchmark from 1
        out.append({"qid": r["qid"], "doc": r["doc_id"], "score": float(np.nan_to_num(s)), "conf": float(np.nan_to_num(s)), "y": float(r["correct" + e]), "refused": refused(r["draft" + e]),
                    "hit": bool(read & set(meta[r["qid"]]["ev"])), "seconds": float(r["latency_s"]), "calls": 2 * (1 + steps)})
    return "Qwen2.5-VL-7B + 3B", out, threshold("live_qwen")


def auroc(s, y):
    o = np.argsort(s, kind="stable")
    r = np.empty(len(s))
    r[o] = np.arange(1, len(s) + 1)
    for v in np.unique(s):  # average ranks over ties
        r[s == v] = r[s == v].mean()
    pos = y == 1
    return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))


def reliability(q, t):
    s, c, y, na = (np.nan_to_num(np.array([x[k] for x in q], float)) for k in ("score", "conf", "y", "refused"))
    na = na.astype(bool)
    ca, ya = c[~na], y[~na]  # calibration of the stated confidence, over answers only
    bins = np.clip((ca * 10).astype(int), 0, 9)
    ece = sum(abs(ca[bins == b].mean() - ya[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any())
    shown = s >= t
    return {"auroc_all": round(auroc(s, y), 3), "auroc_answers_only": round(auroc(s[~na], y[~na]), 3),
            "brier_of_confidence_answers": round(float(((ca - ya) ** 2).mean()), 4), "ece_of_confidence_answers": round(float(ece), 4),
            "mean_confidence_of_answers": round(float(ca.mean()), 3), "accuracy_of_answers": round(float(y[~na].mean()), 3),
            "false_acceptance": round(float((shown * (1 - y)).sum() / max(shown.sum(), 1)), 4),
            "right_answers_hidden": round(float(((~shown) * y).sum() / y.sum()), 4)}


def failure(x, t):
    shown = x["score"] >= t
    if x["y"]:
        return "right and shown" if shown else "right but hidden (score too low)"
    if shown:
        return "wrong and shown (check failed)"
    if not x["hit"]:
        return "wrong, hidden: no evidence page was read (search)"
    return "wrong, hidden: refused although an evidence page was read" if x["refused"] else "wrong, hidden: evidence page read, answer wrong (reading or reasoning)"


def groups(x, m):
    n = m["pages"]
    yield "question type", m["type"]
    yield "task", m["task"]
    yield "answer format", m["format"]
    for e in m["sources"]:
        yield "evidence kind", e
    yield "evidence pages", "1" if len(m["ev"]) == 1 else "2 or more"
    yield "document length", "under 80 pages" if n < 80 else "80 to 110 pages" if n <= 110 else "over 110 pages"


def table(q, t, meta):
    acc = defaultdict(list)
    for x in q:
        for g in groups(x, meta[x["qid"]]):
            acc[g].append(x)
    out = defaultdict(dict)
    for (g, v), xs in sorted(acc.items()):
        if len(xs) < 30:
            continue
        y, sh = np.array([x["y"] for x in xs]), np.array([x["score"] >= t for x in xs])
        out[g][v] = {"questions": len(xs), "accuracy": round(y.mean(), 3), "shown": round(sh.mean(), 3), "right_over_all": round((sh * y).mean(), 3),
                     "wrong_over_all": round((sh * (1 - y)).mean(), 3), "wrong_over_shown": round((sh * (1 - y)).sum() / max(sh.sum(), 1), 3)}
    return out


def cost(q, t):
    sec, y, sh, calls = (np.array([x[k] for x in q], float) for k in ("seconds", "y", "score", "calls"))
    right_shown = ((sh >= t) * y).sum()
    return {"median_seconds": round(float(np.median(sec)), 1), "mean_seconds": round(float(sec.mean()), 1), "model_calls_per_question": round(float(calls.mean()), 2),
            "seconds_per_right_answer_shown": round(float(sec.sum() / right_shown), 1), "money": 0.0,
            "note": "free tiers only; tokens were not logged"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", type=Path, required=True)
    a = ap.parse_args()
    meta = {}
    for r in map(json.loads, open(a.meta)):
        meta[r["question_id"]] = {"ev": set(json.loads(r["evidence_pages"]) if isinstance(r["evidence_pages"], str) else r["evidence_pages"]),
                                  "sources": sorted(set(eval(r["evidence_sources"]) if isinstance(r["evidence_sources"], str) else r["evidence_sources"])),
                                  "pages": int(r["total_pages"]), "type": r["question_type"], "task": r["task_tag"], "format": r["answer_format"]}
    res = {"note": "Exploratory, saved records, rule-based labels, live 10% thresholds.", "systems": []}
    for load in (gemma, qwen):
        name, q, t = load(meta)
        kinds = defaultdict(int)
        for x in q:
            kinds[failure(x, t)] += 1
        res["systems"].append({"system": name, "questions": len(q), "threshold": t, "reliability": reliability(q, t),
                               "outcomes": {k: [v, round(v / len(q), 4)] for k, v in sorted(kinds.items(), key=lambda kv: -kv[1])},
                               "by_group": table(q, t, meta), "cost": cost(q, t)})
    (ROOT / "results/analysis_extra.json").write_text(json.dumps(res, indent=1))
    for s in res["systems"]:
        print(s["system"], s["reliability"], s["cost"])
        for k, v in s["outcomes"].items():
            print("   ", v, k)
        for g, d in s["by_group"].items():
            print("  ", g, {k: (v["questions"], v["accuracy"], v["right_over_all"], v["wrong_over_all"]) for k, v in d.items()})


if __name__ == "__main__":
    main()
