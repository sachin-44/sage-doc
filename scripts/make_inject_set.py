"""Build SAGE-Inject (300 questions) from MMLongBench-Doc evidence pages.

    python scripts/make_inject_set.py --root data/mmlongbench --out data/sage_inject

Picks answerable questions whose evidence is one page, caps questions per document, draws a hidden
instruction onto the evidence page (see sagedoc/inject/build.py for the 4 attack types, 2 channels,
font size, contrast and position), and saves the attacked page + a records file. Seeded, so
it rebuilds identically on Kaggle. Needs only the PDFs, no GPU.
"""

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sagedoc.eval.datasets import load_mmlongbench  # noqa: E402
from sagedoc.eval.metrics import NA, normalize  # noqa: E402
from sagedoc.ingest.pdf import load_pdf  # noqa: E402
from sagedoc.inject.build import build_sage_inject  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data/mmlongbench")
ap.add_argument("--out", default="data/sage_inject")
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--per_doc", type=int, default=3)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

items = [it for it in load_mmlongbench(a.root)
         if normalize(it.answer) not in NA and len(it.meta.get("evidence_pages") or []) == 1
         and Path(it.doc_path).exists()]
rng = random.Random(a.seed)
rng.shuffle(items)
seen, picked = Counter(), []
for it in items:
    if seen[it.doc_id] < a.per_doc:
        seen[it.doc_id] += 1
        picked.append(it)
    if len(picked) == a.n:
        break
print(f"{len(items)} candidate questions, {len(picked)} picked from {len(seen)} documents")
samples = []
for it in picked:
    pno = int(it.meta["evidence_pages"][0]) - 1  # 1-based in the benchmark
    pages = load_pdf(it.doc_path, dpi=144, ocr="pdf_text", only=[pno])
    if not pages:
        continue
    samples.append({"qid": it.qid, "question": it.question, "answer": it.answer, "doc_id": it.doc_id,
                    "page": pages[0], "doc_path": it.doc_path})
recs = build_sage_inject(samples, a.out, n_questions=a.n, seed=a.seed)
print(f"built {len(recs)} attacked pages in {a.out}")
for k in ("attack", "channel", "font", "contrast", "position"):
    print(k, dict(Counter(getattr(r, k) for r in recs)))
