"""Check of the live Qwen system (configs/live_qwen.yaml) on a Kaggle session with two T4 GPUs. Rerun it to resume.

    python scripts/kaggle_live_check.py
    python scripts/kaggle_live_check.py --config configs/demo.yaml --limit 5 --no_sync      # dry run without a GPU

It asks 40 benchmark questions (protocol/live_check_questions.txt) through the same code as the app: at most four looks, extra looks only
after a refusal, and an answer only above the calibrated 10% threshold. The questions come from documents that were not used to calibrate it.
Two things are checked: does the live path run on a GPU, and does its first look give the same draft as the benchmark run on the same question.
40 questions are too few to measure accuracy or risk.
"""

import argparse
import json
import os
import statistics
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from kaggle_confirmatory import RAW, resume, run_info  # noqa: E402
from sagedoc.eval.datasets import load_longdocurl  # noqa: E402
from sagedoc.eval.metrics import is_correct  # noqa: E402
from sagedoc.eval.sync import sync_once  # noqa: E402
from sagedoc.pipeline import SageDoc  # noqa: E402

NAME = "live_qwen_check"


def benchmark_drafts() -> dict:
    """First drafts of the December benchmark run, by question."""
    rows = {}
    for i in range(3):
        for line in urllib.request.urlopen(f"{RAW}/longdocurl_s{i}/results.jsonl", timeout=60).read().decode().splitlines():
            r = json.loads(line)
            rows[r["qid"]] = r["draft0"]
    return rows


def check(sd: SageDoc, item, before: dict) -> dict:
    t = time.time()
    doc = sd.add_pdf(item.doc_path)
    r = sd.ask(item.question, doc, item.meta["page_window"])
    sd.remove(doc)  # keeps memory flat
    return {"qid": item.qid, "doc_id": item.doc_id, "question": item.question, "gold": item.answer, "status": r.status, "answer": r.answer,
            "draft": r.draft, "score": r.score, "threshold": r.threshold, "notes": r.notes, "correct": int(is_correct(r.draft, item.answer)),
            "steps": [{"action": s.action.value, "draft": s.draft, "score": s.score} for s in r.steps],
            "benchmark_first_draft": before.get(item.qid), "seconds": round(time.time() - t, 1)}


def report(rows: list[dict], wanted: int) -> str:
    shown = [r for r in rows if r["status"] == "answered"]
    known = [r for r in rows if r["benchmark_first_draft"] is not None]
    return (f"LIVE CHECK: {len(rows)} of {wanted} questions done.\n"
            f"  answered {len(shown)}, right among them {sum(r['correct'] for r in shown)}; silent {sum(r['status'] == 'abstained' for r in rows)}\n"
            f"  looked again on {sum(len(r['steps']) > 1 for r in rows)} questions; median {statistics.median(r['seconds'] for r in rows):.0f} s a question\n"
            f"  first draft equal to the benchmark run: {sum(r['steps'][0]['draft'] == r['benchmark_first_draft'] for r in known)} of {len(known)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/live_qwen.yaml")
    ap.add_argument("--root", default="data/longdocurl")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no_sync", action="store_true", help="do not save to GitHub")
    a = ap.parse_args()
    token, out = os.environ.get("GITHUB_TOKEN"), Path("runs") / (NAME + ("_dry" if a.no_sync else ""))
    if not a.no_sync:
        if not token:
            sys.exit("STOPPED: attach the GITHUB_TOKEN secret first (Add-ons > Secrets), or results could be lost.")
        resume(NAME, out)
        run_info(out)
        sync_once(out, NAME, token)  # fails here, before any GPU time is spent, if the token cannot write
    out.mkdir(parents=True, exist_ok=True)
    save = out / "results.jsonl"
    rows = [json.loads(x) for x in save.read_text().splitlines()] if save.exists() else []
    qids = (ROOT / "protocol/live_check_questions.txt").read_text().split()[: a.limit]
    items = {x.qid: x for x in load_longdocurl(a.root)}
    done, before = {r["qid"] for r in rows}, benchmark_drafts()
    todo = [items[q] for q in qids if q not in done]
    sd = SageDoc.from_config(a.config)
    if sd.profile is None and not a.no_sync:
        sys.exit(f"STOPPED: {a.config} has no calibration profile.")
    print(f"{len(rows)} done, {len(todo)} to go", flush=True)
    failed = 0
    for item in todo:
        try:
            rows.append(check(sd, item, before))
        except Exception as e:  # noqa: BLE001 - one bad question must not end the session; a rerun tries it again
            failed += 1
            print(f"ERROR on {item.qid}: {e!r}"[:400], flush=True)
            if failed == 5:
                raise
            continue
        r = rows[-1]
        print(f"{len(rows)}/{len(qids)}  {r['status']}  {len(r['steps'])} look(s)  {r['seconds']:.0f} s", flush=True)
        with save.open("a") as f:
            f.write(json.dumps(r) + "\n")
        if not a.no_sync and len(rows) % 10 == 0:
            sync_once(out, NAME, token)
    if not a.no_sync:
        sync_once(out, NAME, token)
    if rows:
        print(report(rows, len(qids)))
    print("SESSION DONE" if len(rows) >= len(qids) else "Not complete. Run this again to continue.", flush=True)


if __name__ == "__main__":
    main()
