"""Retrieval quality on MMLongBench-Doc / LongDocURL: Recall@k, MRR, nDCG@5, per evidence type.

Retrieval is within each question's own document (the closed-document setting of both benchmarks).
Questions without evidence pages (unanswerable) are skipped.

    python scripts/eval_retrieval.py --dataset mmlongbench --root data/mmlongbench --retrievers bm25
    python scripts/eval_retrieval.py ... --retrievers bm25,dense          # needs sentence-transformers
"""

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sagedoc.eval.datasets import load_longdocurl, load_mmlongbench  # noqa: E402
from sagedoc.ingest.pdf import load_pdf  # noqa: E402
from sagedoc.retrieval.fusion import HybridRetriever  # noqa: E402


_DENSE = None


def make(name):
    if name == "bm25":
        from sagedoc.retrieval.bm25 import BM25Retriever
        return BM25Retriever()
    if name == "dense":
        global _DENSE
        from sagedoc.retrieval.dense import DenseRetriever
        _DENSE = _DENSE or DenseRetriever()
        return _DENSE
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["mmlongbench", "longdocurl"], default="mmlongbench")
    ap.add_argument("--root", default=None)
    ap.add_argument("--retrievers", default="bm25")
    ap.add_argument("--limit_docs", type=int, default=None)
    ap.add_argument("--out", default="runs/retrieval")
    a = ap.parse_args()
    a.root = a.root or f"data/{a.dataset}"
    items = load_mmlongbench(a.root) if a.dataset == "mmlongbench" else load_longdocurl(a.root)
    by_doc = defaultdict(list)
    for it in items:
        if it.meta.get("evidence_pages"):
            by_doc[it.doc_path].append(it)
    docs = sorted(by_doc)[: a.limit_docs]
    names = a.retrievers.split(",")
    retr = HybridRetriever([make(n) for n in names]) if len(names) > 1 else None
    single = make(names[0]) if len(names) == 1 else None
    ks = (1, 4, 8)
    agg = defaultdict(list)
    per_q = []
    for di, path in enumerate(docs):
        pages = load_pdf(path, render=False)
        cur_window = None
        for it in by_doc[path]:
            window = tuple(it.meta.get("page_window") or [])
            if window != cur_window:
                sub = [p for p in pages if p.page_no in set(window)] if window else pages
                (retr or single).index(sub)
                cur_window = window
                n_pages = len(sub)
            gold = {int(p) - 1 for p in it.meta["evidence_pages"]}  # benchmark pages are 1-based
            if retr:
                ranked = [p.page_no for p, _ in retr.search(it.question, n_pages)]
            else:
                ranked = [p.page_no for p, _ in single.search(it.question, n_pages)]
            rec = {"qid": it.qid, "n_pages": n_pages, "n_gold": len(gold)}
            for k in ks:
                rec[f"recall@{k}"] = len(gold & set(ranked[:k])) / len(gold)
            first = next((i for i, p in enumerate(ranked) if p in gold), None)
            rec["mrr"] = 1 / (first + 1) if first is not None else 0.0
            dcg = sum(1 / math.log2(i + 2) for i, p in enumerate(ranked[:5]) if p in gold)
            idcg = sum(1 / math.log2(i + 2) for i in range(min(len(gold), 5)))
            rec["ndcg@5"] = dcg / idcg
            srcs = it.meta.get("evidence_sources") or ["?"]
            for key in ["ALL"] + [f"src:{s}" for s in srcs]:
                agg[key].append(rec)
            per_q.append(rec)
        print(f"\r{di + 1}/{len(docs)} docs", end="", flush=True)
    print()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    metrics = [f"recall@{k}" for k in ks] + ["mrr", "ndcg@5"]
    rows = []
    for key, recs in sorted(agg.items(), key=lambda x: (x[0] != "ALL", x[0])):
        rows.append({"slice": key, "n": len(recs), **{m: sum(r[m] for r in recs) / len(recs) for m in metrics}})
    table = ["| slice | n | " + " | ".join(metrics) + " |", "|---|---|" + "---|" * len(metrics)]
    table += [f"| {r['slice']} | {r['n']} | " + " | ".join(f"{r[m]:.3f}" for m in metrics) + " |" for r in rows]
    tag = f"{a.dataset}_{'+'.join(names)}"
    (out / f"{tag}.md").write_text("\n".join(table) + "\n")
    (out / f"{tag}.json").write_text(json.dumps({"rows": rows, "per_question": per_q}, indent=1))
    print("\n".join(table))


if __name__ == "__main__":
    main()
