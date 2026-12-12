"""Re-score a results.jsonl with the LLM-extraction judge (adds correct/correct0 from the judge).

    python scripts/rejudge.py runs/gate1/results.jsonl --dataset mmlongbench --root data/mmlongbench
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sagedoc.eval.datasets import load_longdocurl, load_mmlongbench  # noqa: E402
from sagedoc.eval.judge import GeminiJudge  # noqa: E402
from sagedoc.eval.runner import load_records  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("results")
ap.add_argument("--dataset", choices=["mmlongbench", "longdocurl"], default="mmlongbench")
ap.add_argument("--root", default=None)
a = ap.parse_args()
items = {it.qid: it for it in (load_mmlongbench(a.root or "data/mmlongbench") if a.dataset == "mmlongbench"
                                else load_longdocurl(a.root or "data/longdocurl"))}
j = GeminiJudge()
recs = load_records(a.results)
changed = 0
for r in recs:
    it = items[r["qid"]]
    gold = it.meta.get("answer_raw", it.answer)
    fmt = it.meta.get("answer_format")
    for d, c in (("draft", "correct"), ("draft0", "correct0")):
        ok, s, ex = j.judge(it.question, r[d], gold, fmt)
        changed += int(ok) != r[c]
        r[c + "_rule"] = r[c]
        r[c], r[c.replace("correct", "judge_score")], r[c.replace("correct", "extracted")] = int(ok), s, ex
Path(a.results).with_name("results_judged.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
print(f"rejudged {len(recs)}; {changed} labels changed; acc final={sum(r['correct'] for r in recs)/len(recs):.3f} "
      f"first={sum(r['correct0'] for r in recs)/len(recs):.3f}; judge usage {j.c.usage}")
