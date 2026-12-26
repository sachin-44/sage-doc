"""Description of the second system's unseen records (exploratory, written after the fixed tests ran). Writes results/second_system_describe.json."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from protocol_2_tests import ROOT, refused, second_score, whole_documents  # noqa: E402
from why_no_yield import norm  # noqa: E402

want = list(csv.DictReader(open(ROOT / "protocol/longdocurl_unseen_questions.csv")))
rows = [json.loads(x) for x in open(ROOT / "results/second_system/unseen_documents.jsonl")]
rows = whole_documents(rows, want, (ROOT / "protocol/second_system_docs.txt").read_text().split())
out = {"questions": len(rows), "documents": len({r["doc_id"] for r in rows})}
right = lambda R, k: [sum(r[k]["correct"] for r in R), len(R)]  # noqa: E731
answered = [r for r in rows if not refused(r["look1"]["draft"])]
out["refused_first"] = {"n": len(rows) - len(answered), "answered_after_look2": sum(refused(r["look1"]["draft"]) and not refused(r["look2"]["draft"]) for r in rows),
                        "right_first": right([r for r in rows if refused(r["look1"]["draft"])], "look1")[0], "right_after": right([r for r in rows if refused(r["look1"]["draft"])], "look2")[0]}
for k in ("look2", "redraft"):
    same = [r for r in answered if norm(r["look1"]["draft"]) == norm(r[k]["draft"])]
    other = [r for r in answered if norm(r["look1"]["draft"]) != norm(r[k]["draft"])]
    out[k] = {"same_right_of": right(same, k), "changed_right_after_of": right(other, k), "changed_right_before_of": right(other, "look1"),
              "fixed": sum(r[k]["correct"] and not r["look1"]["correct"] for r in rows), "broke": sum(r["look1"]["correct"] and not r[k]["correct"] for r in rows)}
for k in ("look1", "redraft", "look2"):
    A = [r for r in rows if not refused(r[k]["draft"])]
    s, y = np.array([second_score(r[k]) for r in A]), np.array([r[k]["correct"] for r in A], bool)
    out[k + "_answers"] = {"n": len(A), "right": int(y.sum()), "auroc": round(float(roc_auc_score(y, s)), 3), "mean_stated_chance": round(float(np.mean([r[k]["said"] for r in A])), 1),
                           "stated_100": sum(r[k]["said"] >= 100 for r in A), "right_when_stated_100": int(sum(r[k]["correct"] for r in A if r[k]["said"] >= 100))}
(ROOT / "results/second_system_describe.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out))
