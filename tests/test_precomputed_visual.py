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


def test_decision_uses_one_based_evidence_pages():
    items = [QAItem(qid=str(i), question=f"q{i}", answer="a", doc_path="", doc_id="d", meta={"evidence_pages": [6]}) for i in range(4)]
    ranks = {"d": {f"q{i}": {"visual": [5, 0, 1, 2, 3], "bm25": [6, 7, 8, 9, 5], "dense": [6, 7, 8, 9, 5]} for i in range(4)}}
    d = rv.decide(items, ranks)
    assert d["recall@4"]["visual"] == 1 and d["recall@4"]["baseline"] == 0 and d["choice"] == "visual" and d["go"]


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
