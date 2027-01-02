import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "scripts")]
import no_document_baseline as b  # noqa: E402


def test_prompt_never_mentions_pages():
    p = b.PROMPT.format(q="How many?")
    assert "page" not in p.lower() and "How many?" in p and '{"answers"' in p


def test_score_uses_common_questions_only():
    alone = [{"qid": str(i), "doc_id": str(i % 5), "draft": "Not answerable" if i % 2 else "x", "correct": 0} for i in range(10)]
    rag = [{"qid": str(i), "look1": {"draft": "y", "correct": 1}} for i in range(8)]
    s = b.score(alone, rag, 200)
    assert s["questions"] == 8 and s["no document"]["refused"][0] == 0.5 and s["no document"]["wrong_answers"][0] == 0.5
    assert s["accuracy_gain_from_the_pages"] == [1, 1, 1]


def test_the_app_asks_in_the_same_words():
    from sagedoc.models import gemma
    assert gemma.ALONE == b.PROMPT


def test_kinds_of_examples():
    from build_comparison import kind
    ok, bad, no = {"draft": "x", "correct": 1}, {"draft": "y", "correct": 0}, {"draft": "Not answerable", "correct": 0}
    assert [kind(no, bad, bad, False), kind(no, ok, ok, True), kind(ok, ok, ok, True), kind(no, bad, bad, True), kind(no, ok, ok, False), kind(no, no, no, False)] == [
        "rag_wrong_sage_silent", "both_right", "alone_right", "sage_wrong", "sage_missed", None]
