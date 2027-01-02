"""Records for docs/PROTOCOL_4.md: the frozen live Gemma system on MMLongBench-Doc. Free Gemini API tier only. Rerun to resume.

    python scripts/mmlb_gemma_run.py --root data/mmlb --out results/mmlb_gemma/records.jsonl --hours 4

Live rule only: look 1 always, look 2 (the next two pages as well) only if look 1 refused. Prompt, images, search and scoring facts are those of
scripts/second_system.py. Search covers every page (MMLongBench-Doc has no page window). Prints counts, never accuracy.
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
from sagedoc.eval.datasets import load_mmlongbench  # noqa: E402


def items(root):
    out = load_mmlongbench(root)
    for x in out:
        x.meta["page_window"] = []  # empty: evidence() then searches every page
    return sorted(out, key=lambda x: (x.doc_id, int(x.qid.split("-")[1])))


def run(item, cache):
    t = time.time()
    top, one, two, words, _ = evidence(item, cache)
    r = {"qid": item.qid, "doc_id": item.doc_id, "doc_type": item.meta["doc_type"], "question": item.question, "gold": item.answer, "pages": top,
         "evidence_pages": item.meta["evidence_pages"], "answer_format": item.meta["answer_format"], "look1": answer(one, item, 0.0, [words[p] for p in top[:4]])}
    if is_not_answerable(r["look1"]["draft"]):
        r["look2"] = answer(two, item, 0.0, [words[p] for p in top])
    return r | {"seconds": round(time.time() - t, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hours", type=float, default=4)
    ap.add_argument("--limit", type=int, default=10**9)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    todo = items(a.root)[: a.limit]
    done = {json.loads(x)["qid"] for x in a.out.open()} if a.out.exists() else set()
    end, cache, lock, stop = time.time() + 3600 * a.hours, {}, threading.Lock(), []

    def work(item):
        if stop or time.time() > end:
            return
        try:
            r = run(item, cache)
        except QuotaGone as e:
            stop.append(str(e)[:200])
            return
        except Exception as e:  # noqa: BLE001 - one bad PDF page must not stop the run; retried next time
            print("failed, will be retried on the next run:", item.qid, repr(e)[:200], flush=True)
            return
        with lock, a.out.open("a") as f:
            f.write(json.dumps(r) + "\n")
            done.add(item.qid)

    def status():
        while True:
            time.sleep(60)
            print(time.strftime("%H:%M"), f"{len(done)}/{len(todo)} saved, calls {COUNT}", flush=True)

    threading.Thread(target=status, daemon=True).start()
    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(work, [x for x in todo if x.qid not in done]))
    print(f"SAVED {len(done)} of {len(todo)}", COUNT, *stop, flush=True)


if __name__ == "__main__":
    main()
