import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "scripts")]
import rag_scores as s  # noqa: E402


def test_context_precision_and_recall():
    assert s.precision_recall([3, 1, 2, 0], {1, 2}) == (pytest.approx((1 / 2 + 2 / 3) / 2), 1)
    assert s.precision_recall([3, 1], {1, 7}) == (0.5, 0.5) and s.precision_recall([3], {1}) == (0, 0)


def test_claims_and_faithfulness():
    got = s.parse('text {"claims": [{"claim": "a", "supported": true}, {"claim": "b", "supported": "maybe"}]}')
    assert [c["supported"] for c in got] == [True, False]
    with pytest.raises(ValueError):
        s.parse('{"claims": []}')
    look = {"draft": "x", "words_on_page": 1.0}
    f = s.faithfulness([{"qid": "1", "claims": got}, {"qid": "2", "claims": got[:1]}],
                       [{"qid": "1", "look1": {**look, "said": 40, "correct": 0}}, {"qid": "2", "look1": {**look, "said": 99, "correct": 1}}], 0.95)
    assert f["all answers"]["faithfulness"] == 0.75 and f["shown at 10%"] == {"answers": 1, "faithfulness": 1, "every_claim_supported": 1}


def test_sample_is_fixed():
    a = s.sample()
    assert len({r["qid"] for r in a}) == 100 and [r["qid"] for r in a] == [r["qid"] for r in s.sample()]
