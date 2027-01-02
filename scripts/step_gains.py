"""Description, not a test: how much accuracy each kind of extra look added in the 1,287 unseen Qwen records.

    python scripts/step_gains.py

The order of the looks was the same for every question (zoom, page text, more pages), so each number is the gain
after the earlier looks, not the value of that look alone. Written after the main results were known.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sagedoc.agent.loop import is_not_answerable  # noqa: E402
from sagedoc.eval.metrics import is_correct  # noqa: E402

STEPS = ("zoom", "switch_modality", "retrieve_more")


def main():
    rows = [json.loads(x) for i in range(3) for x in (ROOT / f"results/unseen/shard{i}.jsonl").open()]
    d = np.unique([r["doc_id"] for r in rows], return_inverse=True)[1]
    n = np.bincount(d)
    pick = np.random.default_rng(0).integers(0, len(n), (10000, len(n)))
    size = n[pick].sum(1)

    def ci(x):
        c = np.bincount(d, x, minlength=len(n))
        return [round(float(v), 4) for v in (c.sum() / n.sum(), *np.percentile(c[pick].sum(1) / size, [2.5, 97.5]))]

    Y, no = np.zeros((len(rows), 4)), np.zeros((len(rows), 4), bool)
    for i, r in enumerate(rows):
        assert tuple(x["action"] for x in r["looks"][1:]) == STEPS[: len(r["looks"]) - 1]
        for k in range(4):  # a question that stopped keeps its last draft
            draft = r["looks"][min(k, len(r["looks"]) - 1)]["draft"]
            Y[i, k], no[i, k] = is_correct(draft, r["gold"]), is_not_answerable(draft)
        assert Y[i, 0] == r["correct0"] and Y[i, 3] == r["correct"], r["qid"]
    used = np.array([len(r["looks"]) - 1 for r in rows])
    out = {"questions": len(rows), "accuracy_after": [round(float(x), 4) for x in Y.mean(0)], "all_looks": ci(Y[:, 3] - Y[:, 0])}
    for k, s in enumerate(STEPS, 1):
        was = no[:, k - 1] & (used >= k)
        out[s] = {"looks": int((used >= k).sum()), "share_of_looks": round(float((used >= k).sum() / used.sum()), 3), "gain": ci(Y[:, k] - Y[:, k - 1]),
                  "gain_from_refusals": ci((Y[:, k] - Y[:, k - 1]) * was), "refusals_before": int(was.sum())}
    (ROOT / "results/step_gains.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
