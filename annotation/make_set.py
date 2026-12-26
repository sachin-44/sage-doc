"""Draw a blinded, stratified sample for human checking.

    python annotation/make_set.py --logs logs --root data --out annotation_set [--n 260] [--practice 20]
    python annotation/make_set.py --records unseen_s0.jsonl unseen_s1.jsonl unseen_s2.jsonl --root data/longdocurl --out annotation_unseen

Strata: automatic label (right or wrong) x look (first or last) x kind of answer (answer or refusal). Where a stratum is small, all of it is taken.
At most three answers a document and one a question. Writes items.json, tool.html and pages/ for the annotators, and key.csv, which they must not see.
"""
import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pypdfium2 as pdfium

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from sagedoc.agent.loop import is_not_answerable as refused  # noqa: E402


def candidates(rows):
    for r in rows:
        for look, d, c, s in (("first", r["draft0"], r["correct0"], r["score0"]), ("last", r["draft"], r["correct"], r["score"])):
            yield {"qid": r["qid"], "doc_id": r["doc_id"], "question": r["question"], "reference": r["gold"], "answer": d, "look": look,
                   "auto": int(c), "score": s, "pages": (r["evidence_pages"] or [])[:4], "stratum": f"{'right' if c else 'wrong'}|{look}|{'refusal' if refused(d) else 'answer'}"}


def draw(rows, n, seed=2026):
    rng, by = random.Random(seed), defaultdict(list)
    for c in candidates(rows):
        by[c["stratum"]].append(c)
    size = {k: len(v) for k, v in by.items()}
    for v in by.values():
        rng.shuffle(v)
    # equal shares for answers, half shares for refusals, whose labels are mostly mechanical
    want = {k: (1 if k.endswith("refusal") else 2) for k in by}
    quota = {k: round(n * w / sum(want.values())) for k, w in want.items()}
    out, docs, qids = [], Counter(), set()
    for k in sorted(by):
        got = 0
        for c in by[k]:
            if got == quota[k]:
                break
            if docs[c["doc_id"]] < 3 and c["qid"] not in qids:
                docs[c["doc_id"]] += 1
                qids.add(c["qid"])
                out.append(c)
                got += 1
        for c in out:
            if c["stratum"] == k:
                c["weight"] = size[k] / got
    rng.shuffle(out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", type=Path)
    ap.add_argument("--records", type=Path, nargs="*", default=[])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=260)
    ap.add_argument("--practice", type=int, default=20)
    a = ap.parse_args()
    files = a.records or [a.logs / f"longdocurl_s{i}.jsonl" for i in range(3)]
    rows = [json.loads(x) for f in files for x in open(f) if x.strip()]
    main_set = draw(rows, a.n)
    used = {c["qid"] for c in main_set}
    items = draw([r for r in rows if r["qid"] not in used], a.practice, seed=1)[: a.practice] + main_set
    pdfs = {p.stem: p for p in a.root.rglob("*.pdf")}
    (a.out / "for_annotators/pages").mkdir(parents=True, exist_ok=True)
    shown = []
    for i, c in enumerate(items):
        c["item"], c["part"] = f"A{i + 1:03d}", "practice" if i < len(items) - len(main_set) else "main"
        pdf, pics = pdfium.PdfDocument(pdfs[Path(c["doc_id"]).stem if c["doc_id"].endswith(".pdf") else c["doc_id"]]), []
        for p in c["pages"]:
            if 0 < p <= len(pdf):
                f = a.out / f"for_annotators/pages/{c['item']}_p{p}.jpg"
                pg = pdf[p - 1]
                pg.render(scale=1300 / max(pg.get_size())).to_pil().convert("RGB").save(f, quality=75)
                pics.append(f"pages/{f.name}")
        shown.append({k: c[k] for k in ("item", "part", "question", "reference", "answer")} | {"pages": pics})
    (a.out / "for_annotators/tool.html").write_text((HERE / "tool.html").read_text().replace("/*ITEMS*/[]", json.dumps(shown).replace("</", "<\\/")))
    (a.out / "for_annotators/GUIDELINES.md").write_text((HERE / "GUIDELINES.md").read_text())
    with (a.out / "key.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, ["item", "part", "qid", "doc_id", "look", "auto", "score", "stratum", "weight"], extrasaction="ignore")
        w.writeheader()
        w.writerows(items)
    print(len(items), Counter(c["stratum"] for c in main_set))


if __name__ == "__main__":
    main()
