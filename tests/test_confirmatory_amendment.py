import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from confirmatory_amendment import analyse, complete  # noqa: E402
from why_no_yield import recalibrated  # noqa: E402


def rows(n_docs=60, per=6, seed=0):
    """Extra looks turn refusals into attempts that are right a third of the time; earlier answers never change."""
    rng, out = np.random.default_rng(seed), []
    for i in range(n_docs * per):
        na, y0 = rng.random() < 0.3, int(rng.random() < 0.5)
        y1 = int(rng.random() < 0.33)
        r = {"qid": f"q{i:04d}", "doc_id": f"d{i // per}", "score0": 0.0 if na else 0.3 * y0 + 0.7 * rng.random(), "correct0": 0 if na else y0,
             "draft0": "Not answerable" if na else "a", "n_steps": 1 if na else 0}
        out.append(r | {"score": 0.3 * y1 + 0.7 * rng.random() if na else r["score0"], "correct": y1 if na else y0, "draft": "b" if na else "a"})
    return out


def test_missing_questions_count_as_wrong():
    full = complete(rows()[:10], [{"qid": "q0001", "doc_id": "d0"}, {"qid": "lost", "doc_id": "d9"}])
    assert len(full) == 11 and full[-1]["correct"] == 0 and full[-1]["score"] == 0


def test_gain_from_refusals_only():
    r = analyse(rows(), boots=300)
    assert r["H5"]["point"] == 0 and r["H5"]["supported"]      # nothing changed among answered questions
    assert analyse(rows(20), boots=50, verdicts=False)["H5"]["supported"] is None  # incomplete runs give no verdict
    assert r["H4"]["point"] == 0 and not r["H4"]["supported"]  # nothing was replaced, so the discount does nothing


def test_recalibrated_matches_the_library_rule():
    from sagedoc.calibration.doc_risk import envelope_loss, macro_threshold
    rng = np.random.default_rng(1)
    d, s, y = np.repeat(np.arange(40), 5), np.round(rng.random(200), 3), (rng.random(200) < 0.5).astype(float)
    grid = np.append(np.linspace(0, 1, 1001), np.inf)
    vals = []
    for _ in range(300):
        cal = np.isin(d, rng.permutation(40)[:20])
        lam = macro_threshold(envelope_loss(s[cal], 1 - y[cal], grid), d[cal], 0.2, grid)
        vals.append(((s >= lam) * y)[~cal].mean())
    pt = recalibrated(d, [(s, y)], 0.2, "document", 2, splits0=300)[0][0]
    assert abs(pt - np.mean(vals)) < 0.01
