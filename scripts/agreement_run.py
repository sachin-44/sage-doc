"""New Gemma records for the agreement test (docs/PROTOCOL_3.md). Free Gemini API tier only. Rerun the same command to resume.

    python scripts/agreement_run.py --root data/longdocurl --out results/agreement/new_documents.jsonl --hours 4

The prompt, images, search and scoring facts are those of scripts/second_system.py. Only calls that no rule needs are skipped:
  look 1    always
  redraft   only if look 1 gave an answer
  look 2    only if look 1 refused
Prints counts, never accuracy.
"""
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from second_system import COUNT, QuotaGone, answer, evidence  # noqa: E402
from sagedoc.agent.loop import is_not_answerable  # noqa: E402
from sagedoc.eval.datasets import load_longdocurl  # noqa: E402

DOCS = ROOT / "protocol/agreement_docs.txt"


def run(item, cache):
    t = time.time()
    top, one, two, words, _ = evidence(item, cache)
    first = [words[p] for p in top[:4]]
    r = {"qid": item.qid, "doc_id": item.doc_id, "question": item.question, "gold": item.answer, "pages": top, "look1": answer(one, item, 0.0, first)}
    if is_not_answerable(r["look1"]["draft"]):
        r["look2"] = answer(two, item, 0.0, [words[p] for p in top])
    else:
        r["redraft"] = answer(one, item, 1.0, first)
    return r | {"seconds": round(time.time() - t, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--docs", type=Path, default=DOCS)
    ap.add_argument("--hours", type=float, default=4)
    ap.add_argument("--limit", type=int, default=10**9)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    order = {d: i for i, d in enumerate(a.docs.read_text().split())}
    items = sorted((x for x in load_longdocurl(a.root) if x.doc_id in order), key=lambda x: (order[x.doc_id], x.qid))[: a.limit]
    done = {json.loads(x)["qid"] for x in a.out.open()} if a.out.exists() else set()
    end, cache, lock, stop = time.time() + 3600 * a.hours, {}, threading.Lock(), []

    def work(item):
        if stop or time.time() > end:
            return
        try:
            r = run(item, cache)
        except QuotaGone as e:
            stop.append(str(e))
            return
        except RuntimeError as e:
            print("failed, will be retried on the next run:", item.qid, e, flush=True)
            return
        with lock, a.out.open("a") as f:
            f.write(json.dumps(r) + "\n")
            done.add(item.qid)

    def status():
        while True:
            time.sleep(60)
            print(time.strftime("%H:%M"), f"{len(done)}/{len(items)} saved, calls {COUNT}", flush=True)

    threading.Thread(target=status, daemon=True).start()
    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(work, [x for x in items if x.qid not in done]))
    print(f"SAVED {len(done)} of {len(items)}", COUNT, *stop, flush=True)


if __name__ == "__main__":
    main()
