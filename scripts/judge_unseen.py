"""Second label set for the unseen documents: Gemini extracts the short answer, then the benchmark's rules score it. Resumable over days.

    python scripts/judge_unseen.py extract --cache judge_cache_unseen.json        # free tier, stops at the daily limit
    python scripts/judge_unseen.py score   --cache judge_cache_unseen.json --annotations LongDocURL_public.jsonl

docs/PROTOCOL.md names these labels as a robustness check. `score` refuses to run until every answer has an extraction, so no partial
result is seen. Prompt, model and scoring are those used for the 1,038 old questions. Prints counts only while extracting.
"""
import argparse
import csv
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sagedoc.agent.loop import is_not_answerable as refused  # noqa: E402
from sagedoc.eval.judge import GeminiJudge, score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SECONDS_BETWEEN_CALLS = 4.3  # free limit: 15 requests a minute


def records():
    return [json.loads(x) for i in range(3) for x in open(ROOT / f"results/unseen/shard{i}.jsonl")]


def missing(rows, cache):
    keys = dict.fromkeys((r["question"], r[d]) for r in rows for d in ("draft", "draft0"))
    return [k for k in keys if "\x00".join(k) not in cache]


def extract(path):
    judge = GeminiJudge()
    judge.cache = json.loads(path.read_text()) if path.exists() else {}
    before, stop, lock, last, errors = len(judge.cache), threading.Event(), threading.Lock(), [0.0], []
    send = judge.c._post

    def paced(p, body, retries=1):
        with lock:
            time.sleep(max(0, last[0] + SECONDS_BETWEEN_CALLS - time.time()))
            last[0] = time.time()
        return send(p, body, 1)

    judge.c._post = paced

    def one(k):
        for attempt in range(6):
            if stop.is_set():
                return
            try:
                return judge.extract(*k)
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e)[:300])
                if "429" in repr(e):
                    if "per day" in repr(e).lower() or "PerDay" in repr(e) or attempt == 5:
                        return stop.set()
                    time.sleep(30)
                else:
                    time.sleep(3)

    def save():
        path.write_text(json.dumps(dict(judge.cache)))

    def report():
        while not done.wait(30):
            save()
            print(f"{time.strftime('%H:%M')} {len(judge.cache) - before} new, {len(errors)} errors", flush=True)

    done, todo = threading.Event(), missing(records(), judge.cache)
    print(len(todo), "to do", flush=True)
    threading.Thread(target=report, daemon=True).start()
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(one, todo))
    done.set()
    save()
    print("END", len(missing(records(), judge.cache)), "still missing;", errors[-1:], flush=True)


def label(cache, r, key, gold):
    e = cache[r["question"] + "\x00" + r[key]]
    s = score(e.get("answer") if isinstance(e, dict) else e, gold, r["answer_format"])
    if r["answer_format"] == "String":  # the extractor drops units ("6%" becomes 6), so the raw answer is compared too
        s = max(s, score(r[key], gold, "String"))
    return int(s >= 0.5)


def write_labels(path, annotations):
    cache, rows = json.loads(path.read_text()), records()
    if left := len(missing(rows, cache)):
        sys.exit(f"{left} extractions are missing, so nothing is scored.")
    gold = {str(r["question_id"]): r["answer"] for r in map(json.loads, open(annotations))}
    out = [(r["qid"], label(cache, r, "draft0", gold[r["qid"]]), label(cache, r, "draft", gold[r["qid"]])) for r in rows]
    with open(ROOT / "results/labels/unseen_judged.csv", "w", newline="") as f:
        csv.writer(f).writerows([("qid", "correct0", "correct"), *out])
    print(len(out), "labelled; refusals", sum(refused(r["draft"]) for r in rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["extract", "score"])
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--annotations", type=Path)
    a = ap.parse_args()
    extract(a.cache) if a.step == "extract" else write_labels(a.cache, a.annotations)
