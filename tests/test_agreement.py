import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import agreement_run  # noqa: E402
import agreement_test as t  # noqa: E402


def look(draft, said=95.0, correct=1):
    return {"draft": draft, "said": said, "words_on_page": 1.0, "correct": correct}


def test_scores_of_the_rules():
    S, y, d = t.table([{"doc_id": "a", "look1": look("Paris"), "redraft": look(" paris ", 75)},
                       {"doc_id": "a", "look1": look("Paris", correct=0), "redraft": look("Rome")},
                       {"doc_id": "b", "look1": look("Not answerable", correct=0), "look2": look("Oslo")}])
    assert np.allclose(S[t.AGREE], [85.5 / 100.5, 0, 0])
    assert np.allclose(S[t.LIVE], [95.5 / 100.5] * 3)
    assert y.tolist() == [1, 0, 1] and d.tolist() == [0, 0, 1]


def test_verdicts_follow_the_fixed_order():
    good = [{"doc_id": str(i), "look1": look("x", 90), "redraft": look("x", 100)} for i in range(40)]
    lam = {k: {a: 0.94 for a in t.LIMITS} for k in (t.LIVE, t.AGREE, t.MEAN)}
    r = t.test(good, lam, 200)
    assert r["A1"] and r["A2"] and r["A3"] and r["A2_right_gain_at_10"] == [1, 1, 1]
    bad = [{**x, "look1": look("x", 90, 0)} for x in good]
    r = t.test(bad, lam, 200)
    assert not (r["A1"] or r["A2"] or r["A3"])


def test_frozen_files_match_the_old_records():
    assert t.freeze() == json.loads(t.FROZEN.read_text())
    seen = {json.loads(x)["doc_id"] for x in open(ROOT / "results/second_system/unseen_documents.jsonl")}
    docs = agreement_run.DOCS.read_text().split()
    assert len(docs) == 103 and not seen & set(docs)


def test_run_makes_only_the_calls_a_rule_needs(monkeypatch):
    item = type("I", (), {"qid": "q", "doc_id": "d", "question": "?", "answer": "x"})()
    monkeypatch.setattr(agreement_run, "evidence", lambda i, c: ([0, 1, 2, 3, 4, 5], [1] * 4, [1] * 6, {k: [] for k in range(6)}, []))
    calls = []

    def fake(images, item, temperature, words):
        calls.append((len(images), temperature))
        return look(first if len(calls) == 1 else "x")

    monkeypatch.setattr(agreement_run, "answer", fake)
    for first, want, key in (("x", [(4, 0.0), (4, 1.0)], "redraft"), ("Not answerable", [(4, 0.0), (6, 0.0)], "look2")):
        calls.clear()
        r = agreement_run.run(item, {})
        assert calls == want and key in r and ("look2" in r) != ("redraft" in r)
