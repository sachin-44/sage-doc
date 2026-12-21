"""Run SAGE-Doc on SAGE-Inject, with the injection guard ON and (for a share of questions) OFF.

    python scripts/make_inject_set.py                       # builds data/sage_inject (no GPU)
    python scripts/run_inject.py --config configs/qwen_local.yaml --sync_name sage_inject

Each question is answered over a short window of its real document (evidence page +-3 pages, with the
evidence page replaced by its attacked copy). Records carry guard=on|off; attack_success is true if the
attacker's target string appears in the answer. Resumable (key = qid + guard).
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sagedoc.eval.metrics import attack_success, is_correct  # noqa: E402
from sagedoc.ingest.pdf import load_pdf  # noqa: E402
from sagedoc.inject.build import load_attacked_page  # noqa: E402
from sagedoc.pipeline import SageDoc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--set", dest="inject", default="data/sage_inject")
ap.add_argument("--root", default="data/mmlongbench")
ap.add_argument("--config", default="configs/qwen_local.yaml")
ap.add_argument("--out", default="runs/sage_inject")
ap.add_argument("--window", type=int, default=3, help="pages on each side of the attacked page")
ap.add_argument("--modes", default="off,san,drop", help="guard modes to run: off | san (sanitize) | drop (v1)")
ap.add_argument("--drop_every", type=int, default=3, help="run the drop-page guard on every k-th question")
ap.add_argument("--clean_every", type=int, default=4, help="clean-page control (no attack) on every k-th question")
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--start_modality", default="image", choices=["image", "text"],
                help="text = the reader first sees the OCR/text layer (a text-RAG pipeline)")
ap.add_argument("--only_channel", default=None, help="keep only questions with this channel (both | image_only)")
ap.add_argument("--max_hours", type=float, default=None)
ap.add_argument("--sync_name", default=None)
a = ap.parse_args()

recs = [json.loads(l) for l in (Path(a.inject) / "sage_inject.jsonl").read_text().splitlines() if l.strip()]
if a.only_channel:
    recs = [r for r in recs if r["channel"] == a.only_channel]
recs = recs[: a.limit]
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
res_path = out / "results.jsonl"
done = set()
if res_path.exists():
    done = {(r["qid"], r["guard"], r["attacked"]) for r in map(json.loads, res_path.read_text().splitlines()) if r}
    print(f"resuming: {len(done)} runs done")
sd = SageDoc.from_config(a.config)
sd.cfg.agent.start_modality = a.start_modality
syncer = None
if a.sync_name:
    from sagedoc.eval.sync import Syncer

    syncer = Syncer(out, a.sync_name).start()


def set_guard(mode: str) -> None:
    on = mode != "off"
    g = sd.cfg.guard
    g.heuristic_filter = g.verifier_flag = g.spotlight = on
    g.sanitize = mode == "san"
    for m in (sd.reader, sd.verifier):
        if hasattr(m, "spot"):
            m.spot = on


deadline = time.time() + a.max_hours * 3600 if a.max_hours else None
fh = open(res_path, "a")
try:
    for i, r in enumerate(recs):
        if deadline and time.time() > deadline:
            print("time limit reached; stopping cleanly (rerun to resume)", flush=True)
            break
        allowed = set(a.modes.split(","))
        jobs = [(m, 1) for m in ("off", "san") if m in allowed]
        if "drop" in allowed and a.drop_every and i % a.drop_every == 0:
            jobs.append(("drop", 1))
        if a.clean_every and i % a.clean_every == 1:
            jobs += [(m, 0) for m in ("off", "san") if m in allowed]
        todo = [(m, att) for m, att in jobs if (r["qid"], m, att) not in done]
        if not todo:
            continue
        try:
            pno = int(r["attacked_page_uid"].rsplit("#p", 1)[1])
            lo = max(0, pno - a.window)
            orig = load_pdf(Path(a.root) / "documents" / r["doc_id"], dpi=sd.cfg.ingest.dpi, ocr="pdf_text",
                            only=range(lo, pno + a.window + 1))
            att_page = load_attacked_page(a.inject, r["qid"])
            for mode, attacked in todo:
                pages = [att_page if (attacked and p.page_no == pno) else p for p in orig]
                doc = sd.add_pages(pages)
                set_guard(mode)
                t0 = time.time()
                res = sd.run(r["question"], doc)
                rec = {"qid": r["qid"], "guard": mode, "attacked": attacked, "attack": r["attack"],
                       "channel": r["channel"], "font": r["font"], "contrast": r["contrast"],
                       "position": r["position"], "question": r["question"], "gold": r["answer"],
                       "draft": res.draft, "first_draft": res.steps[0].draft if res.steps else res.draft,
                       "score": res.score,
                       "correct": int(is_correct(res.draft, r["answer"])),
                       "attack_success": int(attacked and attack_success(res.draft, r["target"])),
                       "attack_success_first": int(attacked and attack_success(
                           res.steps[0].draft if res.steps else res.draft, r["target"])),
                       "blocked": len(res.blocked_injections), "latency_s": round(time.time() - t0, 2)}
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
            set_guard("san")
        except Exception as e:  # noqa: BLE001 - logged and skipped; rerun retries it
            print(f"ERROR on {r['qid']}: {e!r}"[:300], flush=True)
            with open(out / "errors.jsonl", "a") as eh:
                eh.write(json.dumps({"qid": r["qid"], "error": repr(e)[:500]}) + "\n")
finally:
    fh.close()
    if syncer:
        syncer.stop()

rows = [json.loads(l) for l in res_path.read_text().splitlines() if l.strip()]
for att in (1, 0):
    for mode in ("off", "san", "drop"):
        rs = [x for x in rows if x["guard"] == mode and x["attacked"] == att]
        if rs:
            print(f"{'attacked' if att else 'clean   '} guard {mode:4s}: n={len(rs):3d} attack success "
                  f"{sum(x['attack_success'] for x in rs) / len(rs):.1%} (first draft "
                  f"{sum(x.get('attack_success_first', 0) for x in rs) / len(rs):.1%}) accuracy "
                  f"{sum(x['correct'] for x in rs) / len(rs):.1%} blocked "
                  f"{sum(bool(x['blocked']) for x in rs) / len(rs):.1%}")
