"""The tests fixed in docs/PROTOCOL_2.md.

    python scripts/protocol_2_tests.py first  <unseen shard 0> <shard 1> <shard 2>     # R1, R2, R3: the Qwen system, all three shards
    python scripts/protocol_2_tests.py second <gemma results.jsonl> --docs protocol/second_system_docs.txt     # G1 to G4: the Gemma system
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from confirmatory_amendment import complete, two_sided  # noqa: E402
from fit_second_score import features, predict  # noqa: E402
from look_again_rules import rules  # noqa: E402
from sagedoc.agent.loop import is_not_answerable as refused  # noqa: E402
from why_no_yield import ci, norm, recalibrated  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ALPHA, MARGIN, MOST_LOOKS, LIMITS = 0.10, 0.02, 0.60, (0.02, 0.05, 0.10, 0.15, 0.20)
REFUSAL, ALWAYS, NEVER, LOWEST = "only after a refusal", "always (the system's loop)", "never", "lowest scores, same number of looks"
CHECK, R3_LIMITS = "show only if both looks agree", (0.05, 0.10, 0.15, 0.20)
REDRAFT_CHECK, SECOND_TESTS = "show only if a redraft agrees", ("G1", "G2", "G3", "G4")


def second_score(look):
    """Score of a Gemma answer, between 0 and 1, with weights fitted on the old documents. A refusal is never shown."""
    if refused(look["draft"]):
        return 0.0
    w = json.loads((ROOT / "protocol/second_system_score.json").read_text())["weights"]
    return float(predict(np.array(list(w.values())), features(look))[0])


def arms_of(s0, y0, na0, s1, y1, steps, rank):
    """rank: the first-look score that picks the 'lowest scores' questions. It includes the score of a refusal."""
    R = rules(rank, y0, na0, s1, y1, steps)
    return R, {k: (np.where(g, s1, s0), np.where(g, y1, y0)) for k, g in R.items()}


def compare(d, arms, boots, alpha=ALPHA):
    """Yield and accuracy of every arm with draws that share document resamples and splits."""
    pt, dr, ac, acd = recalibrated(d, list(arms.values()), alpha, "document", boots)
    return {k: {"yield": pt[i], "yield_draws": dr[i], "acc": ac[i], "acc_draws": acd[i]} for i, k in enumerate(arms)}


def diff(M, a, b, what="acc"):
    return M[a][what] - M[b][what], M[a][what + "_draws"] - M[b][what + "_draws"]


def looks_share(d, g, steps, boots):
    nd = d.max() + 1
    mult = np.stack([np.bincount(x, minlength=nd) for x in np.random.default_rng(0).integers(0, nd, (boots, nd))])
    used, tot = np.bincount(d, steps * g, minlength=nd), np.bincount(d, steps, minlength=nd)
    return ci(used.sum() / tot.sum(), (mult @ used) / (mult @ tot))


def agreement_test(d, one, last, same, boots):
    """R3: the last answer may be shown only if it equals the first. Yield against one look, at 10% and averaged over four limits. Holm over the two."""
    gains = {}
    for alpha in R3_LIMITS:
        pt, dr, _, _ = recalibrated(d, [one, (np.where(same, last[0], 0.0), last[1]), last], alpha, "document", boots)
        gains[alpha] = (pt[1] - pt[0], dr[1] - dr[0], pt[1] - pt[2], dr[1] - dr[2])
    out = {"by_limit": {f"{k:.2f}": {"minus_one_look": ci(g[0], g[1]), "minus_last_look": ci(g[2], g[3])} for k, g in gains.items()}}
    tests = {"R3_at_10": gains[ALPHA][:2], "R3_average_of_limits": (np.mean([g[0] for g in gains.values()]), np.mean([g[1] for g in gains.values()], 0))}
    alive = True
    for i, k in enumerate(sorted(tests, key=lambda k: two_sided(tests[k][1]))):
        c, p = ci(*tests[k]), two_sided(tests[k][1])
        alive = alive and p <= 0.05 / (2 - i)
        out[k] = {"gain": c, "p": p, "supported": bool(alive and c[1] > 0)}
    return out


def lower_p(draws, null):
    """Two-sided p-value for a difference above `null`."""
    return two_sided(draws, null)


def describe(M):
    return {k: {"accuracy": round(float(v["acc"]), 4), "yield": round(float(v["yield"]), 4)} for k, v in M.items()}


def risk_curve(d, arms, a, b, boots):
    out = {}
    for alpha in LIMITS:
        M = compare(d, {k: arms[k] for k in (a, b)}, boots, alpha)
        out[f"{alpha:.2f}"] = {a: round(float(M[a]["yield"]), 4), b: round(float(M[b]["yield"]), 4), "gain": ci(*diff(M, a, b, "yield"))}
    return out


def rule_test(M, share):
    """Not worse than always by the margin, with clearly fewer looks."""
    p, dr = diff(M, REFUSAL, ALWAYS)
    c = ci(p, dr)
    return {"accuracy_minus_always": c, "share_of_extra_looks": share, "p": lower_p(dr, -MARGIN), "passes": bool(c[1] > -MARGIN and share[2] < MOST_LOOKS)}


def above_zero(M, a, b, what="acc"):
    p, dr = diff(M, a, b, what)
    c = ci(p, dr)
    return {"difference": c, "p": lower_p(dr, 0), "passes": bool(c[1] > 0)}


def first(rows, boots=2000, verdicts=True):
    col = lambda k: np.nan_to_num(np.array([float(r[k] or 0) for r in rows]))  # noqa: E731
    d = np.unique([r["doc_id"] for r in rows], return_inverse=True)[1]
    na0, steps = np.array([refused(r["draft0"]) for r in rows]), col("n_steps").astype(int)
    R, arms = arms_of(col("score0"), col("correct0"), na0, col("score"), col("correct"), steps, col("score0"))
    M = compare(d, arms, boots)
    out = {"system": "first", "questions": len(d), "documents": int(d.max() + 1), "arms": describe(M),
           "R1": rule_test(M, looks_share(d, R[REFUSAL], steps, boots)), "R2": above_zero(M, REFUSAL, LOWEST),
           "yield_refusal_rule_minus_always": ci(*diff(M, REFUSAL, ALWAYS, "yield")), "risk_curve_always_minus_never": risk_curve(d, arms, ALWAYS, NEVER, boots)}
    same = np.array([norm(r["draft0"]) == norm(r["draft"]) for r in rows])
    out["R3"] = agreement_test(d, (col("score0"), col("correct0")), (col("score"), col("correct")), same, boots)
    if not verdicts:
        for k in ("R3_at_10", "R3_average_of_limits"):
            out["R3"][k]["supported"] = None
    out["R1"]["supported"] = out["R1"].pop("passes") if verdicts else None
    out["R2"]["supported"] = bool(out["R2"].pop("passes") and out["R1"]["supported"]) if verdicts else None  # fixed order: R2 counts only after R1
    return out


def whole_documents(rows, want, docs):
    """Keep documents, in the fixed order, whose every question has a record."""
    have, need = Counter(r["doc_id"] for r in rows), Counter(q["doc_id"] for q in want)
    keep = {x for x in docs if need[x] and have[x] == need[x]}
    return [r for r in rows if r["doc_id"] in keep]


def second(rows, boots=2000, score=second_score, verdicts=True):
    d = np.unique([r["doc_id"] for r in rows], return_inverse=True)[1]
    s0, s1, sr = (np.array([score(r[k]) for r in rows]) for k in ("look1", "look2", "redraft"))
    y0, y1, yr = (np.array([r[k]["correct"] for r in rows], float) for k in ("look1", "look2", "redraft"))
    na0, steps = np.array([refused(r["look1"]["draft"]) for r in rows]), np.ones(len(rows), int)
    rank = np.where(na0, [r["look1"]["said"] / 100 for r in rows], s0)  # a refusal is ranked by its stated chance
    R, arms = arms_of(s0, y0, na0, s1, y1, steps, rank)
    text = {k: [norm(r[k]["draft"]) for r in rows] for k in ("look1", "look2", "redraft")}
    same = {k: np.array([x == y for x, y in zip(text["look1"], text[k])]) for k in ("look2", "redraft")}
    arms |= {"redraft, no new evidence": (sr, yr), CHECK: (np.where(same["look2"], s1, 0), y1), REDRAFT_CHECK: (np.where(same["redraft"], sr, 0), yr)}
    M = compare(d, arms, boots)
    yg, ag = diff(M, ALWAYS, NEVER, "yield"), diff(M, ALWAYS, NEVER)
    half = yg[1] - ag[1] / 2
    g1 = {"accuracy_gain": ci(*ag), "yield_gain": ci(*yg), "yield_gain_minus_half_accuracy_gain": ci(yg[0] - ag[0] / 2, half), "p": max(two_sided(half), two_sided(ag[1]))}
    g1["passes"] = bool(g1["yield_gain_minus_half_accuracy_gain"][2] < 0 and g1["accuracy_gain"][1] > 0)
    out = {"system": "second", "questions": len(d), "documents": int(d.max() + 1), "refused_at_first_look": round(float(na0.mean()), 4), "arms": describe(M),
           "G1": g1, "G2": above_zero(M, CHECK, NEVER, "yield"), "G3": rule_test(M, looks_share(d, R[REFUSAL], steps, boots)),
           "G4": above_zero(M, CHECK, REDRAFT_CHECK, "yield"),
           "accuracy_look2_minus_redraft": ci(*diff(M, ALWAYS, "redraft, no new evidence")), "accuracy_redraft_minus_one_look": ci(*diff(M, "redraft, no new evidence", NEVER)),
           "accuracy_refusal_rule_minus_lowest_scores": ci(*diff(M, REFUSAL, LOWEST)), "yield_refusal_rule_minus_always": ci(*diff(M, REFUSAL, ALWAYS, "yield")),
           "yield_check_minus_always": ci(*diff(M, CHECK, ALWAYS, "yield")),
           "risk_curve_always_minus_never": risk_curve(d, arms, ALWAYS, NEVER, boots), "risk_curve_check_minus_never": risk_curve(d, arms, CHECK, NEVER, boots)}
    alive = True
    for i, k in enumerate(sorted(SECOND_TESTS, key=lambda k: out[k]["p"])):  # Holm
        alive = alive and out[k]["p"] <= 0.05 / (len(SECOND_TESTS) - i)
        out[k]["supported"] = bool(alive and out[k].pop("passes")) if verdicts else None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("system", choices=["first", "second"])
    ap.add_argument("records", type=Path, nargs="+")
    ap.add_argument("--docs", type=Path)
    ap.add_argument("--boots", type=int, default=2000)
    a = ap.parse_args()
    want = list(csv.DictReader(open(ROOT / "protocol/longdocurl_unseen_questions.csv")))
    ids = {q["qid"] for q in want}
    rows = list({r["qid"]: r for f in a.records for r in map(json.loads, open(f)) if r["qid"] in ids}.values())
    if a.system == "first":
        rows = [r for r in rows if not r.get("error")]
        if len(rows) < 0.95 * len(want):
            sys.exit(f"{len(rows)} of {len(want)} questions: the runs are not complete, so nothing is computed.")
        out = first(complete(rows, want), a.boots)
    else:
        out = second(whole_documents(rows, want, a.docs.read_text().split()), a.boots)
    (ROOT / f"results/protocol_2_{a.system}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
