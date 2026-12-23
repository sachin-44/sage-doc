"""Rank the pages of every MMLongBench-Doc question with ColQwen2, then decide if a full rerun is worth it.

    python scripts/rank_visual.py pilot --root data/mmlongbench --out runs/visual   # 35 documents + decision
    python scripts/rank_visual.py rest  --root data/mmlongbench --out runs/visual   # the other 100, if it said go

Many MMLongBench-Doc PDFs are scans without a text layer, so text search gets nothing to work with. Plain OCR
may fix that. ColQwen2 is therefore judged against text search WITH OCR, not only against the old set-up.
The pilot documents choose between "visual" alone and "fused" (BM25 + bge-m3 + ColQwen2) by Recall@4. The
end-to-end comparison uses only the other documents, so that choice cannot bias it.
Output: rankings.json {doc_id: {question: {bm25, dense, bm25_ocr, dense_ocr, visual}}} (0-based pages, best
first), decision.json, docs_rest.txt, docs_ocr.txt (the rest documents that OCR changes), ocr_text.json.
Resumable; the JSON files are also pushed to the `results` branch if $GITHUB_TOKEN is set.
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sagedoc.eval.datasets import load_mmlongbench  # noqa: E402
from sagedoc.ingest.pdf import OCR_CACHE, load_pdf  # noqa: E402

DEPTH = 50
N_PILOT = 35
MIN_GAIN = 0.08  # smallest Recall@4 gain of ColQwen2 over OCR text search that justifies a ~12 h rerun
MIN_OCR_GAIN = 0.03  # OCR only needs a rerun on the scanned documents (~3 h), so the bar is lower


def split_docs(doc_ids, n_pilot: int = N_PILOT, seed: int = 0) -> tuple[list[str], list[str]]:
    docs = sorted(set(doc_ids))
    pilot = set(random.Random(seed).sample(docs, n_pilot))
    return sorted(pilot), [d for d in docs if d not in pilot]


def fuse(rankings: list[list[int]], k: int = 60) -> list[int]:
    score: dict[int, float] = {}
    for ranking in rankings:
        for rank, page in enumerate(ranking, 1):
            score[page] = score.get(page, 0.0) + 1 / (k + rank)
    return sorted(score, key=lambda p: -score[p])


def recall_at(k: int, items, ranks: dict, how) -> float:
    """Share of questions with at least one evidence page (1-based in the benchmark) in the top k."""
    hits = [bool({int(p) - 1 for p in it.meta["evidence_pages"]} & set(how(ranks[it.doc_id][it.question])[:k]))
            for it in items if it.meta.get("evidence_pages") and it.question in ranks.get(it.doc_id, {})]
    return sum(hits) / max(len(hits), 1)


HOW = {"baseline": lambda r: fuse([r["bm25"], r["dense"]]), "visual": lambda r: r["visual"],
       "ocr": lambda r: fuse([r["bm25_ocr"], r["dense_ocr"]]),
       "fused": lambda r: fuse([r["bm25_ocr"], r["dense_ocr"], r["visual"]])}


def decide(items, ranks: dict) -> dict:
    rec = {name: round(recall_at(4, items, ranks, how), 4) for name, how in HOW.items()}
    best = max(("visual", "fused"), key=lambda n: rec[n])
    ocr_gain, gain = round(rec["ocr"] - rec["baseline"], 4), round(rec[best] - rec["ocr"], 4)
    go = gain >= MIN_GAIN
    return {"recall@4": rec, "choice": best, "ocr_gain": ocr_gain, "visual_gain_over_ocr": gain,
            "run_visual": go, "run_ocr": go or ocr_gain >= MIN_OCR_GAIN}


def pack_ocr(out: Path) -> None:
    (out / "ocr_text.json").write_text(json.dumps({p.stem: json.loads(p.read_text()) for p in OCR_CACHE.glob("*.json")}))


def push(out: Path) -> None:
    tok = os.environ.get("GITHUB_TOKEN")
    if not tok:
        return
    from sagedoc.eval.sync import sync_once

    try:
        sync_once(out, "visual_rankings", tok, names=("rankings.json", "decision.json", "ocr_text.json"))
        print("[sync] rankings pushed", flush=True)
    except Exception as e:  # noqa: BLE001 - never lose a run over a failed upload
        print(f"[sync] failed: {e!r}"[:300], flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["pilot", "rest"])
    ap.add_argument("--root", default="data/mmlongbench")
    ap.add_argument("--out", default="runs/visual")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items = load_mmlongbench(a.root)
    pilot, rest = split_docs(it.doc_id for it in items)
    (out / "docs_rest.txt").write_text("\n".join(rest) + "\n")
    path = out / "rankings.json"
    ranks = json.loads(path.read_text()) if path.exists() else {}
    docs = pilot if a.stage == "pilot" else rest
    todo = [d for d in docs if d not in ranks]
    print(f"{a.stage}: {len(docs)} documents, {len(todo)} to rank", flush=True)
    if todo:
        from sagedoc.retrieval.bm25 import BM25Retriever
        from sagedoc.retrieval.dense import DenseRetriever
        from sagedoc.retrieval.visual import ColQwenRetriever

        rs = {"visual": ColQwenRetriever(device="cuda:0"), "bm25": BM25Retriever(), "dense": DenseRetriever(device="cuda:1")}
        last = time.time()
        for i, d in enumerate(todo, 1):
            pdf = Path(a.root) / "documents" / d
            pages = load_pdf(pdf, dpi=100, ocr="pdf_text")
            with_ocr = load_pdf(pdf, dpi=100, ocr="auto", render=False)
            questions = [it.question for it in items if it.doc_id == d]
            ranks[d] = {q: {} for q in questions}
            changed = any(p.text != o.text for p, o in zip(pages, with_ocr))
            for name, r in rs.items():
                for suffix, ps in (("", pages), ("_ocr", with_ocr)):
                    if suffix and (name == "visual" or not changed):
                        continue
                    r.index(ps)
                    for q in questions:
                        ranks[d][q][name + suffix] = [p.page_no for p, _ in r.search(q, DEPTH)]
            if not changed:
                for v in ranks[d].values():
                    v["bm25_ocr"], v["dense_ocr"] = v["bm25"], v["dense"]
            path.write_text(json.dumps(ranks))
            print(f"ranked {i}/{len(todo)} {d} ({len(pages)} pages)", flush=True)
            if time.time() - last > 600:
                pack_ocr(out)
                push(out)
                last = time.time()
    pack_ocr(out)
    if a.stage == "rest":
        found = {p.stem: json.loads(p.read_text()) for p in OCR_CACHE.glob("*.json")}
        scans = [d for d in rest if any(t.strip() for t in found.get(Path(d).stem, {}).values())]  # not just blank pages
        (out / "docs_ocr.txt").write_text("\n".join(scans) + "\n")
        print(f"{len(scans)} of {len(rest)} documents gained text from OCR", flush=True)
    if a.stage == "pilot":
        dec = decide([it for it in items if it.doc_id in set(pilot)], ranks)
        (out / "decision.json").write_text(json.dumps(dec, indent=1))
        print("DECISION", json.dumps(dec), flush=True)
    push(out)


if __name__ == "__main__":
    main()
