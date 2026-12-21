"""Re-score a results.jsonl with the LLM-extraction judge (adds correct/correct0 from the judge).

    python scripts/rejudge.py runs/gate1/results.jsonl --dataset mmlongbench --root data/mmlongbench
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sagedoc.eval.datasets import load_longdocurl, load_mmlongbench  # noqa: E402
from sagedoc.eval.judge import GeminiJudge  # noqa: E402
from sagedoc.eval.runner import load_records  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("results")
ap.add_argument("--dataset", choices=["mmlongbench", "longdocurl"], default="mmlongbench")
ap.add_argument("--root", default=None)
ap.add_argument("--cache", default=None, help="JSON file that keeps extractions between runs (free-tier daily quota)")
ap.add_argument("--max_calls", type=int, default=None, help="stop cleanly after this many new LLM calls")
a = ap.parse_args()
items = {it.qid: it for it in (load_mmlongbench(a.root or "data/mmlongbench") if a.dataset == "mmlongbench"
                                else load_longdocurl(a.root or "data/longdocurl"))}
j = GeminiJudge()
if a.cache and Path(a.cache).exists():
    j.cache = json.loads(Path(a.cache).read_text())
recs = load_records(a.results)
n0 = len(j.cache)
def save_cache():
    if a.cache:
        Path(a.cache).write_text(json.dumps(j.cache))


# phase 1: LLM answer extraction (cached; resumable across days on the free tier)
stopped = False
for r in recs:
    for d in ("draft", "draft0"):
        key = it_q = items[r["qid"]].question + "\x00" + r[d]
        if key in j.cache:
            continue
        if a.max_calls is not None and len(j.cache) - n0 >= a.max_calls:
            stopped = True
            break
        err = None
        for attempt in range(4):  # transient timeouts are common on the free tier: retry before giving up
            try:
                j.extract(items[r["qid"]].question, r[d])
                err = None
                break
            except Exception as e:  # noqa: BLE001
                err = e
                if "429" in repr(e) or "quota" in repr(e).lower():
                    break
                time.sleep(15 * (attempt + 1))
        if err is not None:  # daily quota or persistent failure: keep what we have and stop cleanly
            print("stopping extraction:", repr(err)[:200])
            stopped = True
            break
        if (len(j.cache) - n0) % 25 == 0:
            save_cache()
    if stopped:
        break
save_cache()
todo = sum(1 for r in recs for d in ("draft", "draft0") if items[r["qid"]].question + "\x00" + r[d] not in j.cache)
print(f"extractions cached: {len(j.cache)} ({len(j.cache) - n0} new); records still missing an extraction: {todo}")
if todo:
    sys.exit(0)

# phase 2: format-specific scoring (no LLM)
changed = 0
for r in recs:
    it = items[r["qid"]]
    gold = it.meta.get("answer_raw", it.answer)
    fmt = it.meta.get("answer_format")
    for d, c in (("draft", "correct"), ("draft0", "correct0")):
        ok, sc, ex = j.judge(it.question, r[d], gold, fmt)
        changed += int(ok) != r[c]
        r[c + "_rule"] = r[c]
        r[c], r[c.replace("correct", "judge_score")], r[c.replace("correct", "extracted")] = int(ok), sc, ex
Path(a.results).with_name("results_judged.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
print(f"rejudged {len(recs)}; {changed} labels changed; acc final={sum(r['correct'] for r in recs)/len(recs):.3f} "
      f"first={sum(r['correct0'] for r in recs)/len(recs):.3f}")
