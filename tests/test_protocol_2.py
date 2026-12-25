"""The second-protocol tests give the right verdicts on made-up records with a known answer."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import protocol_2_tests as p  # noqa: E402

NA = "Not answerable"


def world(help_refused, hurt_answered, docs=80, per=6, seed=0):
    rng, rows = np.random.default_rng(seed), []
    for d in range(docs):
        for q in range(per):
            na, right = rng.random() < .35, rng.random() < .55
            c0 = 0 if na else int(right)
            c1 = int(rng.random() < help_refused) if na else (0 if c0 and rng.random() < hurt_answered else c0)
            rows.append({"qid": f"{d}-{q}", "doc_id": str(d), "draft0": NA if na else "x", "draft": "y", "correct0": c0, "correct": c1,
                         "score0": rng.random(), "score": rng.random(), "n_steps": 3})
    return rows


def test_rule_passes_when_only_refusals_gain():
    out = p.first(world(.4, .1), boots=300)
    assert out["R1"]["supported"] and out["R2"]["supported"]
    assert out["arms"][p.REFUSAL]["accuracy"] >= out["arms"][p.ALWAYS]["accuracy"]


def test_rule_fails_when_answers_gain_too():
    rows = world(.3, 0)
    for r in rows:
        if r["draft0"] != NA:
            r["correct"] = 1
    out = p.first(rows, boots=300)
    assert not out["R1"]["supported"] and out["R2"]["supported"] is False


def second_world(redraft_same, seed=0):
    rows = []
    for r in world(.4, .05, seed=seed):
        look = lambda d, c, s: {"draft": d, "correct": c, "said": 100 * s, "seen": "", "raw": ""}  # noqa: E731
        last = look(r["draft"], r["correct"], r["score"])
        rows.append({"qid": r["qid"], "doc_id": r["doc_id"], "look1": look(r["draft0"], r["correct0"], r["score0"]), "look2": last,
                     "redraft": last if redraft_same else look(r["draft0"], r["correct0"], r["score0"])})
    return rows


def test_second_system_tells_new_evidence_from_a_second_try():
    plain = lambda x: 0.0 if x["draft"] == NA else x["said"] / 100  # noqa: E731
    a, b = (p.second(second_world(same), 300, score=plain) for same in (False, True))
    assert a["accuracy_look2_minus_redraft"][1] > 0 and b["accuracy_look2_minus_redraft"] == [0, 0, 0]
    assert a["G1"]["accuracy_gain"][1] > 0 and not b["G4"]["supported"]


def test_only_whole_documents_count():
    want = [{"qid": str(i), "doc_id": "ab"[i % 2]} for i in range(6)]
    assert {r["doc_id"] for r in p.whole_documents([w for w in want if w["qid"] != "0"], want, ["a", "b"])} == {"b"}


def test_agreement_raises_yield_only_when_it_carries_information():
    rng, n = np.random.default_rng(1), 900
    d, right, u = np.repeat(np.arange(150), 6), (rng.random(n) < .4).astype(float), rng.random(n)
    good, blind = np.where(right == 1, rng.random(n) < .9, rng.random(n) < .2), rng.random(n) < .5
    a, b = (p.agreement_test(d, (u, right), (u, right), s, 300) for s in (good, blind))
    assert a["R3_at_10"]["supported"] and not b["R3_at_10"]["supported"]


def test_score_model_learns_and_a_refusal_scores_zero():
    from fit_second_score import auroc, fit, predict
    rng = np.random.default_rng(0)
    X = rng.random((400, 5))
    y = (rng.random(400) < 1 / (1 + np.exp(4 - 8 * X[:, 0]))).astype(float)
    w = fit(X, y)
    assert auroc(predict(w, X), y) > .8 and w[1] > 1
    assert p.second_score({"draft": NA}) == 0
