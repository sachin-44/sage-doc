"""The test fixed in docs/PROTOCOL_3.md: show an answer only if a second draft from the same pages agrees.

    python scripts/agreement_test.py freeze                                          # thresholds, from the old Gemma records only
    python scripts/agreement_test.py test results/agreement/new_documents.jsonl      # once, on the new documents
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from protocol_2_tests import second_score, whole_documents  # noqa: E402
from sagedoc.agent.loop import is_not_answerable as refused  # noqa: E402
from sagedoc.calibration.profile import _threshold  # noqa: E402
from why_no_yield import norm  # noqa: E402

LIMITS, MAIN, MOST_RISK, BOOTS = ("0.05", "0.10", "0.15", "0.20"), "0.10", 0.15, 10000
LIVE, AGREE, MEAN = "live rule", "a second draft agrees", "mean of two drafts, no agreement needed"
FROZEN = ROOT / "protocol/agreement_thresholds.json"


def lines(path):
    return [json.loads(x) for x in open(path)]


def wanted():
    return list(csv.DictReader(open(ROOT / "protocol/longdocurl_unseen_questions.csv")))


def table(rows):
    """Scores of the three rules, correctness of the shown answer, document numbers. Needs the redraft only where look 1 answered."""
    S, y = {LIVE: [], AGREE: [], MEAN: []}, []
    for r in rows:
        if refused(r["look1"]["draft"]):  # the second look is all there is, and no draft can confirm it
            s = second_score(r["look2"])
            S[LIVE].append(s), S[AGREE].append(0.0), S[MEAN].append(s)
            y.append(r["look2"]["correct"])
            continue
        s, t = second_score(r["look1"]), second_score(r["redraft"])
        S[LIVE].append(s), S[MEAN].append((s + t) / 2)
        S[AGREE].append((s + t) / 2 if norm(r["look1"]["draft"]) == norm(r["redraft"]["draft"]) else 0.0)
        y.append(r["look1"]["correct"])
    return {k: np.array(v) for k, v in S.items()}, np.array(y, float), np.unique([r["doc_id"] for r in rows], return_inverse=True)[1]


def freeze():
    rows = whole_documents(lines(ROOT / "results/second_system/unseen_documents.jsonl"), wanted(), (ROOT / "protocol/second_system_docs.txt").read_text().split())
    S, y, d = table(rows)
    return {"questions": len(y), "documents": int(d.max() + 1), "thresholds": {k: {a: round(float(_threshold(s, 1 - y, d, float(a))), 4) for a in LIMITS} for k, s in S.items()}}


def per_document(shown, d):
    return np.bincount(d, shown, minlength=d.max() + 1)


def ci(point, draws):
    return [round(float(x), 4) for x in (point, *np.percentile(draws, [2.5, 97.5]))]


def test(rows, thresholds, boots=BOOTS):
    S, y, d = table(rows)
    n = np.bincount(d)
    pick = np.random.default_rng(0).integers(0, len(n), (boots, len(n)))
    size = n[pick].sum(1)
    right = {k: {a: per_document(y * (s >= thresholds[k][a]), d) for a in LIMITS} for k, s in S.items()}
    wrong = {k: {a: per_document((1 - y) * (s >= thresholds[k][a]), d) for a in LIMITS} for k, s in S.items()}

    def share(c):  # of all questions
        return c.sum() / n.sum(), c[pick].sum(1) / size

    def risk(c):  # average over documents, which is what the threshold controls
        return (c / n).mean(), (c / n)[pick].mean(1)

    def gain(a, b=LIVE, x=AGREE):
        return share(right[x][a] - right[b][a])

    main_gain, many = gain(MAIN), [gain(a) for a in LIMITS]
    out = {"questions": len(y), "documents": len(n), "rules": {k: {a: {"right": ci(*share(right[k][a])), "wrong": ci(*share(wrong[k][a])), "risk": ci(*risk(wrong[k][a]))} for a in LIMITS} for k in S},
           "A1_risk_at_10": ci(*risk(wrong[AGREE][MAIN])), "A2_right_gain_at_10": ci(*main_gain),
           "A3_right_gain_average": ci(np.mean([g[0] for g in many]), np.mean([g[1] for g in many], 0)),
           "gain_by_limit": {a: ci(*gain(a)) for a in LIMITS}, "gain_over_mean_of_two": {a: ci(*gain(a, MEAN)) for a in LIMITS}}
    out["A1"] = out["A1_risk_at_10"][2] < MOST_RISK
    out["A2"] = bool(out["A1"] and out["A2_right_gain_at_10"][1] > 0)
    out["A3"] = bool(out["A2"] and out["A3_right_gain_average"][1] > 0)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["freeze", "test"])
    ap.add_argument("records", type=Path, nargs="?")
    a = ap.parse_args()
    if a.step == "freeze":
        out, to = freeze(), FROZEN
    else:
        rows = whole_documents(lines(a.records), wanted(), (ROOT / "protocol/agreement_docs.txt").read_text().split())
        out, to = test(rows, json.loads(FROZEN.read_text())["thresholds"]), ROOT / "results/agreement/test.json"
        if to.exists():
            sys.exit(f"{to} exists. This test runs once.")
    to.parent.mkdir(parents=True, exist_ok=True)
    to.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
