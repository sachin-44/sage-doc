"""Where do questions get lost? One end point for every question, and what the extra looks changed. Old logs only.

    python scripts/failure_analysis.py --logs logs --out results/failure_analysis.json

End points, in the order a question passes them (each question is counted once):
  page not fetched   no evidence page among the fetched pages
  refused            an evidence page was fetched, but the draft is a refusal
  wrong answer       an evidence page was fetched, and a wrong answer was drafted
  right              split into shown and withheld by the certified yield, over all questions
A page counts as fetched even if the reader did not use it, so "wrong answer" mixes reading and reasoning errors: the logs cannot split them.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from confirmatory_analysis import refused  # noqa: E402
from coverage_study import FILES, load  # noqa: E402
from why_no_yield import ci, norm, recalibrated  # noqa: E402


def end_points(D, boots=2000):
    d, y, na, hit = D["docs"], 1 - D["W"][:, 1], D["refusal"], D["hit"]
    ans = ~D["unans"] & D["has_ev"]  # answerable questions with a listed evidence page
    pt = recalibrated(d, [(D["S"][:, 1], y)], 0.10, "document", 2)[0][0]
    right = ans & (y == 1)
    parts = {"page not fetched": ans & (y == 0) & ~hit, "refused": ans & (y == 0) & hit & na, "wrong answer": ans & (y == 0) & hit & ~na, "right": right}
    n, nd = ans.sum(), d.max() + 1
    mult = np.stack([np.bincount(x, minlength=nd) for x in np.random.default_rng(0).integers(0, nd, (boots, nd))])
    den = mult @ np.bincount(d[ans], minlength=nd)
    out = {k: ci(v.sum() / n, (mult @ np.bincount(d[v], minlength=nd)) / den) for k, v in parts.items()}
    kind = Counter()
    for q in np.flatnonzero(parts["wrong answer"]):
        kind[str(D["rows"][q].get("answer_format"))] += 1
    total = Counter(str(D["rows"][q].get("answer_format")) for q in np.flatnonzero(ans))
    return {"questions": int(n), "end_points": out, "yield_all_questions": round(float(pt), 4), "accuracy_all_questions": round(float(y.mean()), 4),
            "wrong_with_page_by_answer_kind": {k: [v, total[k]] for k, v in kind.most_common()}}


def state(row, look, ok):
    return "refusal" if refused(row[look]) else "right" if ok else "wrong"


def transitions(D):
    c = Counter()
    for i, r in enumerate(D["rows"]):
        a, b = state(r, "draft0", 1 - D["W"][i, 0]), state(r, "draft", 1 - D["W"][i, 1])
        if a == b == "wrong" and norm(r["draft0"]) != norm(r["draft"]):
            b = "another wrong"
        c[f"{a} -> {b}"] += 1
    return dict(c.most_common())


def reach(D):
    """Accuracy by what page search achieved: the most that better search could add if the reader kept its present skill."""
    y, hit = 1 - D["W"][:, 1], D["hit"]
    ans = ~D["unans"] & D["has_ev"]
    a, b = y[ans & hit].mean(), y[ans & ~hit].mean()
    now = y[ans].mean()
    return {"page_fetched": round(float(hit[ans].mean()), 4), "accuracy_when_fetched": round(float(a), 4), "accuracy_when_missed": round(float(b), 4),
            "accuracy_now": round(float(now), 4), "perfect_search_adds_at_most_about": round(float(a - now), 4), "perfect_reading_of_fetched_pages_adds": round(float((1 - a) * hit[ans].mean()), 4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results/failure_analysis.json"))
    a = ap.parse_args()
    res = {}
    for name in FILES:
        D = load(a.logs, name)
        res[name] = {**end_points(D), "transitions": transitions(D), "search_against_reading": reach(D)}
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
