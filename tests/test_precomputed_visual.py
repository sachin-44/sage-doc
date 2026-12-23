import importlib.util
import json
from pathlib import Path

import pytest

from sagedoc.config import RetrievalConfig
from sagedoc.eval.datasets import QAItem
from sagedoc.eval.runner import run_items
from sagedoc.pipeline import SageDoc
from sagedoc.retrieval.fusion import build_retriever
from sagedoc.types import Page

spec = importlib.util.spec_from_file_location("rank_visual", Path(__file__).parents[1] / "scripts" / "rank_visual.py")
rv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rv)


def _pages(n=5):
    return [Page(doc_id="d-hash", page_no=i, text=f"page {i}", pdf_path="/x/my.report.pdf") for i in range(n)]


def test_uses_saved_order_and_survives_a_rewritten_query(tmp_path):
    f = tmp_path / "r.json"
    f.write_text(json.dumps({"my.report.pdf": {"q1": {"visual": [3, 0, 4, 1, 2]}, "q2": {"visual": [1, 2, 0, 3, 4]}}}))
    r = build_retriever(RetrievalConfig(use_bm25=False, use_dense=False, visual_rankings=str(f)))
    r.index(_pages())
    assert [p.page_no for p, _ in r.search("q1", 2)] == [3, 0]
    assert [p.page_no for p, _ in r.search("q1 rewritten", 2, exclude={"d-hash#p3", "d-hash#p0"})] == [4, 1]
    assert [p.page_no for p, _ in r.search("q2", 2)] == [1, 2]


def test_missing_document_or_question_fails_loudly(tmp_path):
    f = tmp_path / "r.json"
    f.write_text(json.dumps({"my.report.pdf": {"q1": {"visual": [0]}}}))
    r = build_retriever(RetrievalConfig(use_bm25=False, visual_rankings=str(f)))
    r.index(_pages())
    with pytest.raises(KeyError):
        r.search("never ranked", 2)


def _decide(**hit):
    """hit[name]=True means that ranking puts the evidence page (1-based 6 = 0-based 5) first."""
    items = [QAItem(qid=str(i), question=f"q{i}", answer="a", doc_path="", doc_id="d", meta={"evidence_pages": [6]}) for i in range(4)]
    row = {n: [5, 0, 1, 2, 3] if hit.get(n) else [6, 7, 8, 9, 5] for n in ("bm25", "dense", "bm25_ocr", "dense_ocr", "visual")}
    return rv.decide(items, {"d": {it.question: row for it in items}})


def test_decision_uses_one_based_evidence_pages():
    d = _decide(visual=True)
    assert d["recall@4"]["visual"] == 1 and d["recall@4"]["baseline"] == 0
    assert d["choice"] == "visual" and d["run_visual"] and d["run_ocr"]


def test_visual_gets_no_credit_for_what_ocr_fixes():
    d = _decide(visual=True, bm25_ocr=True, dense_ocr=True)
    assert d["ocr_gain"] == 1 and d["visual_gain_over_ocr"] == 0 and d["run_ocr"] and not d["run_visual"]


def test_auto_ocr_only_touches_pages_without_text(demo_set, tmp_path, monkeypatch):
    from PIL import Image

    from sagedoc.ingest import pdf

    monkeypatch.setattr(pdf, "OCR_CACHE", tmp_path / "ocr")
    calls = []
    monkeypatch.setattr(pdf, "ocr_image", lambda im: calls.append(1) or "scanned words " * 10)
    _, rows = demo_set
    normal = rows[0]["doc_path"]
    assert [p.text for p in pdf.load_pdf(normal, ocr="auto", render=False)] == [p.text for p in pdf.load_pdf(normal, render=False)]
    scan = tmp_path / "scan.pdf"
    Image.new("RGB", (300, 400), "white").save(scan, save_all=True, append_images=[Image.new("RGB", (300, 400), "white")])
    calls.clear()
    assert all(p.text.startswith("scanned words") for p in pdf.load_pdf(scan, ocr="auto", render=False))
    pdf.load_pdf(scan, ocr="auto", render=False)
    assert len(calls) == 2  # the second load came from the cache


def test_split_is_stable_and_disjoint():
    ids = [f"{i}.pdf" for i in range(135)]
    a, b = rv.split_docs(ids)
    assert len(a) == 35 and len(b) == 100 and not set(a) & set(b) and rv.split_docs(ids[::-1]) == (a, b)


def test_pipeline_end_to_end_with_saved_rankings(demo_set, tmp_path):
    _, rows = demo_set
    items = [QAItem(**r) for r in rows]
    f = tmp_path / "r.json"
    table = {}
    for it in items:
        table.setdefault(Path(it.doc_path).name, {})[it.question] = {"visual": [2, 1, 0, 3]}
    f.write_text(json.dumps(table))
    sd = SageDoc.from_config("configs/demo.yaml", **{"ingest.cache_dir": str(tmp_path), "retrieval.use_bm25": False,
                                                      "retrieval.visual_rankings": str(f)})
    recs = run_items(sd, items)
    assert len(recs) == len(items) and all(r["retrieved_pages"][:2] == [2, 1] for r in recs)
