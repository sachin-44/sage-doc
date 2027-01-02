"""Page search on MMLongBench-Doc with and without OCR for pages that have no text layer. CPU only, no answers generated.

    python scripts/page_search.py --root data/mmlongbench --logs <results-backup dir> --cache /tmp/page_search

Needs tesseract and sentence-transformers. Each stage is cached, so a stopped run resumes. The embedder is
bge-small-en-v1.5, not the bge-m3 of the logged GPU runs, in every arm.
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_THREAD_LIMIT", "1")
import numpy as np  # noqa: E402
import pypdfium2 as pdfium  # noqa: E402
from rank_bm25 import BM25Okapi  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sagedoc.retrieval.base import tokenize  # noqa: E402

MIN_CHARS, METHODS, ARMS = 50, ("bm25", "dense", "hybrid", "rerank"), ("text", "ocr")
QUERY = "Represent this sentence for searching relevant passages: "


def text_layer(path):
    pdf = pdfium.PdfDocument(path)
    return Path(path).name, [pdf[i].get_textpage().get_text_range() for i in range(len(pdf))]


def ocr_page(job):
    import pytesseract
    path, i, out = job
    if not Path(out).exists():
        img = pdfium.PdfDocument(path)[i].render(scale=200 / 72).to_pil().convert("L")
        Path(out).write_text(pytesseract.image_to_string(img))


def cached(path, make):
    if not path.exists():
        path.write_text(json.dumps(make()))
    return json.loads(path.read_text())


def chunks(text, n=180, step=140):
    w = text.split()
    return [" ".join(w[i:i + n]) for i in range(0, max(len(w) - (n - step), 1), step)][:12] or [""]


def rank_pages(T, qs):
    from sentence_transformers import CrossEncoder, SentenceTransformer
    emb = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
    emb.max_seq_length = 256
    ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2", device="cpu", max_length=256)

    def by_length(fn, items, key):  # similar lengths in one batch: far less padding
        order = np.argsort([key(x) for x in items], kind="stable")
        out = np.asarray(fn([items[i] for i in order]))
        back = np.empty_like(out)
        back[order] = out
        return back

    texts = list(dict.fromkeys(c for v in ARMS for d in {q["doc_id"] for q in qs} for t in T[v][d] for c in chunks(t)))
    E = dict(zip(texts, by_length(lambda x: emb.encode(x, batch_size=64, normalize_embeddings=True), texts, len)))
    Q = emb.encode([QUERY + q["question"] for q in qs], batch_size=64, normalize_embeddings=True)
    R, bm, seen = {}, {}, {}  # seen: reranker scores, shared by the arms because most pages are the same in both
    for v in ARMS:
        for k, q in enumerate(qs):
            pages = T[v][q["doc_id"]]
            if (v, q["doc_id"]) not in bm:
                bm[v, q["doc_id"]] = BM25Okapi([tokenize(t) or ["<empty>"] for t in pages])
            a = np.argsort(-bm[v, q["doc_id"]].get_scores(tokenize(q["question"])), kind="stable")
            b = np.argsort([-max(float(E[c] @ Q[k]) for c in chunks(t)) for t in pages], kind="stable")
            f = np.zeros(len(pages))
            f[a] += 1 / (61 + np.arange(len(pages)))
            f[b] += 1 / (61 + np.arange(len(pages)))
            R[f"{v}|{k}"] = {"bm25": a[:20].tolist(), "dense": b[:20].tolist(), "hybrid": np.argsort(-f, kind="stable")[:20].tolist()}
        own = [(k, p, c) for k, q in enumerate(qs) for p in R[f"{v}|{k}"]["hybrid"][:10] for c in chunks(T[v][q["doc_id"]][p])[:4]]
        pairs = [(qs[k]["question"], c) for k, _, c in own]
        new = [x for x in dict.fromkeys(pairs) if x not in seen]
        seen.update(zip(new, by_length(lambda x: ce.predict(x, batch_size=64, show_progress_bar=False), new, lambda x: len(x[1]))))
        s = [seen[x] for x in pairs]
        best = {}
        for (k, p, _), x in zip(own, s):
            best[k, p] = max(best.get((k, p), -1e9), float(x))
        for k in range(len(qs)):
            h = R[f"{v}|{k}"]["hybrid"]
            R[f"{v}|{k}"]["rerank"] = sorted(h[:10], key=lambda p: -best[k, p]) + h[10:]
    return R


def report(T, R, qs, blind_docs):
    gold = [{p - 1 for p in q["evidence_pages"]} for q in qs]
    d = np.unique([q["doc_id"] for q in qs], return_inverse=True)[1]
    blind = np.array([q["doc_id"] in blind_docs for q in qs])
    n = d.max() + 1
    ix = np.random.default_rng(0).integers(0, n, (5000, n))

    def ci(x, m=None):
        m = np.ones(len(x), bool) if m is None else m
        z = np.bincount(d[m], x[m], minlength=n)[ix].sum(1) / np.bincount(d[m], minlength=n)[ix].sum(1)
        return [round(float(x[m].mean()), 4), *np.percentile(z, [2.5, 97.5]).round(4).tolist()]

    def hit(v, m, k):
        return np.array([bool(g & set(R[f"{v}|{i}"][m][:k])) for i, g in enumerate(gold)], float)

    def recall(v, m, k):
        return np.array([len(g & set(R[f"{v}|{i}"][m][:k])) / len(g) for i, g in enumerate(gold)])

    out = {"questions": len(qs), "questions_in_blind_pdfs": int(blind.sum()), "pages": sum(map(len, T["text"].values())),
           "pages_without_text": sum(len(t.strip()) < MIN_CHARS for v in T["text"].values() for t in v), "methods": {}, "paired": {}}
    for v in ARMS:
        for m in METHODS:
            h4 = hit(v, m, 4)
            out["methods"][f"{m}|{v}"] = {"hit@1": ci(hit(v, m, 1)), "hit@4": ci(h4), "recall@4": ci(recall(v, m, 4)), "hit@8": ci(hit(v, m, 8)),
                                          "hit@4 blind": ci(h4, blind), "hit@4 other": ci(h4, ~blind)}
    for (v, m), (w, k) in ((("ocr", "hybrid"), ("text", "hybrid")), (("ocr", "rerank"), ("ocr", "hybrid")),
                           (("ocr", "rerank"), ("text", "hybrid")), (("text", "rerank"), ("text", "hybrid"))):
        x = hit(v, m, 4) - hit(w, k, 4)
        out["paired"][f"{m}|{v} minus {k}|{w}"] = {"all": ci(x), "blind": ci(x, blind), "other": ci(x, ~blind)}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--logs", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "results/page_search.json")
    a = ap.parse_args()
    (a.cache / "ocr").mkdir(parents=True, exist_ok=True)
    qs = [json.loads(x) for x in open(a.logs / "mmlongbench_judged_all.jsonl")]
    pdf = {q["doc_id"]: next(a.root.rglob(q["doc_id"])) for q in qs}
    qs = [q for q in qs if q["evidence_pages"] and not q["gold"].lower().startswith("not answerable")]
    with Pool(os.cpu_count()) as pool:
        P = cached(a.cache / "mmlb_pages.json", lambda: dict(pool.map(text_layer, map(str, pdf.values()))))
        o = lambda d, i: a.cache / "ocr" / f"{d}.{i}.txt"  # noqa: E731
        pool.map(ocr_page, [(str(pdf[d]), i, str(o(d, i))) for d, v in P.items() for i, t in enumerate(v) if len(t.strip()) < MIN_CHARS], chunksize=4)
    T = {"text": P, "ocr": {d: [t if len(t.strip()) >= MIN_CHARS else t + " " + o(d, i).read_text() for i, t in enumerate(v)] for d, v in P.items()}}
    R = cached(a.cache / "ranks_all.json", lambda: rank_pages(T, qs))
    res = report(T, R, qs, set((ROOT / "protocol/mmlb_no_text_layer.txt").read_text().split("\n")))
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
