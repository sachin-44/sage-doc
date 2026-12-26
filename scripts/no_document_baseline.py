"""LLM-only baseline: Gemma answers the benchmark questions without the document. Free Gemini API tier only. Rerun to resume.

    python scripts/no_document_baseline.py run --root data/longdocurl --out results/no_document/gemma.jsonl
    python scripts/no_document_baseline.py score results/no_document/gemma.jsonl results/second_system/unseen_documents.jsonl [more Gemma records]

Same model, same output format and same scoring as scripts/second_system.py, so the only difference is that no pages are sent.
The comparison is with the first look at four pages on the same questions, which is a standard RAG pipeline without a check.
"""
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from second_system import COUNT, READ, READER, QuotaGone, ask  # noqa: E402
from sagedoc.agent.loop import is_not_answerable  # noqa: E402
from sagedoc.eval.datasets import load_longdocurl  # noqa: E402
from sagedoc.eval.metrics import is_correct  # noqa: E402

CHANGES = (("You see pages of a PDF document. Answer the question from these pages only.", "You get a question about a PDF document that you cannot see. Answer it from what you know."),
           ("If the pages do not contain the answer, write Not answerable.", "If you do not know the answer, write Not answerable."),
           ("the page may be hard to read, or the right page may be missing. On such questions about half of all answers are wrong.", "and you cannot see the document."))
PROMPT = READ
for old, new in CHANGES:
    assert PROMPT.count(old) == 1
    PROMPT = PROMPT.replace(old, new)


def run(a):
    a.out.parent.mkdir(parents=True, exist_ok=True)
    order = {d: i for i, d in enumerate((ROOT / "protocol/second_system_docs.txt").read_text().split())}
    items = sorted((x for x in load_longdocurl(a.root) if x.doc_id in order), key=lambda x: (order[x.doc_id], x.qid))[: a.limit]
    done = {json.loads(x)["qid"] for x in a.out.open()} if a.out.exists() else set()
    end, lock, stop = time.time() + 3600 * a.hours, threading.Lock(), []

    def work(item):
        if stop or time.time() > end:
            return
        try:
            j, raw = ask(READER, [], PROMPT.format(q=item.question), 0.0)
        except QuotaGone as e:
            stop.append(str(e))
            return
        except RuntimeError as e:
            print("failed, will be retried on the next run:", item.qid, e, flush=True)
            return
        draft = j[0]["answer"] if j else "Not answerable"
        r = {"qid": item.qid, "doc_id": item.doc_id, "question": item.question, "gold": item.answer, "draft": draft,
             "said": j[0]["chance"] if j else 0.0, "correct": int(is_correct(draft, item.answer)), "raw": "" if j else raw[:300]}
        with lock, a.out.open("a") as f:
            f.write(json.dumps(r) + "\n")
            done.add(item.qid)

    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(work, [x for x in items if x.qid not in done]))
    print(f"SAVED {len(done)} of {len(items)}", COUNT, *stop, flush=True)


def score(alone, rag, boots=10000):
    """Accuracy, refusals and wrong answers of both systems on their common questions. 95% intervals from document resamples."""
    looks = {r["qid"]: r["look1"] for r in rag}
    rows = [r for r in alone if r["qid"] in looks]
    d = np.unique([r["doc_id"] for r in rows], return_inverse=True)[1]
    n = np.bincount(d)
    pick = np.random.default_rng(0).integers(0, len(n), (boots, len(n)))
    size = n[pick].sum(1)

    def ci(x):
        c = np.bincount(d, x, minlength=len(n))
        return [round(float(v), 4) for v in (c.sum() / n.sum(), *np.percentile(c[pick].sum(1) / size, [2.5, 97.5]))]

    out, right = {"questions": len(rows), "documents": len(n)}, {}
    for name, got in (("no document", rows), ("first look at four pages", [looks[r["qid"]] for r in rows])):
        y, no = np.array([g["correct"] for g in got], float), np.array([is_not_answerable(g["draft"]) for g in got])
        right[name] = y
        out[name] = {"accuracy": ci(y), "refused": ci(no.astype(float)), "wrong_answers": ci(((y == 0) & ~no).astype(float))}
    out["accuracy_gain_from_the_pages"] = ci(right["first look at four pages"] - right["no document"])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    r = sub.add_parser("run")
    r.add_argument("--root", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--hours", type=float, default=4)
    r.add_argument("--limit", type=int, default=10**9)
    r.add_argument("--workers", type=int, default=6)
    s = sub.add_parser("score")
    s.add_argument("alone", type=Path)
    s.add_argument("rag", type=Path, nargs="+")
    a = ap.parse_args()
    if a.step == "run":
        return run(a)
    out = score([json.loads(x) for x in a.alone.open()], [json.loads(x) for f in a.rag for x in f.open()])
    a.alone.with_name("scores.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
