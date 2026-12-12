import numpy as np

from sagedoc.calibration.conformal import (INF, aurc, clopper_pearson_upper, crc_threshold, evaluate,
                                           ltt_threshold, validity_experiment)


def synth(n, seed=0):
    """Scores where higher score => more likely correct."""
    rng = np.random.default_rng(seed)
    s = rng.uniform(size=n)
    y = (rng.uniform(size=n) < 0.3 + 0.7 * s).astype(int)
    return s, y


def test_crc_monotone_in_alpha():
    s, y = synth(500)
    lams = [crc_threshold(s, y, a) for a in (0.02, 0.05, 0.1, 0.2)]
    assert all(a >= b for a, b in zip(lams, lams[1:]))  # looser alpha -> lower threshold -> more answers


def test_crc_impossible_alpha_abstains():
    s, y = synth(9)
    assert crc_threshold(s, y, alpha=0.05) == INF  # need alpha >= 1/(n+1)


def test_crc_guarantee_holds_on_average():
    # Marginal guarantee: averaged over many fresh cal/test draws, test risk <= alpha.
    alpha, risks = 0.1, []
    for seed in range(300):
        s, y = synth(400, seed)
        lam = crc_threshold(s[:200], y[:200], alpha)
        risks.append(evaluate(s[200:], y[200:], lam).risk)
    assert np.mean(risks) <= alpha + 0.005


def test_group_crc_guarantee_on_documents():
    # Questions inside a document share difficulty; the unit of exchangeability is the document.
    alpha, risks = 0.1, []
    for seed in range(200):
        rng = np.random.default_rng(seed)
        doc_ease = rng.uniform(size=80)
        g = np.repeat(np.arange(80), 5)
        s = np.clip(doc_ease[g] + rng.normal(0, 0.15, size=g.size), 0, 1)
        y = (rng.uniform(size=g.size) < 0.2 + 0.8 * doc_ease[g]).astype(int)
        cal = g < 40
        lam = crc_threshold(s[cal], y[cal], alpha, groups=g[cal])
        risks.append(evaluate(s[~cal], y[~cal], lam).risk)
    assert np.mean(risks) <= alpha + 0.005


def test_ltt_selective_risk_high_probability():
    alpha, delta, ok = 0.15, 0.1, []
    for seed in range(200):
        s, y = synth(4000, seed)
        lam = ltt_threshold(s[:1000], y[:1000], alpha, delta)
        ok.append(evaluate(s[1000:], y[1000:], lam).selective_risk <= alpha + 0.01)
    assert np.mean(ok) >= 1 - delta


def test_metrics():
    assert clopper_pearson_upper(0, 10) > 0.2
    s = np.array([0.9, 0.8, 0.2]); y = np.array([1, 1, 0])
    assert aurc(s, y) == 0.0 + (0 + 0 + 1 / 3) / 3
    st = evaluate(s, y, 0.5)
    assert st.coverage == 2 / 3 and st.selective_risk == 0


def test_validity_experiment_shape():
    s, y = synth(200)
    g = np.repeat(np.arange(20), 10)
    v = validity_experiment(s, y, g, 0.2, reps=10)
    assert len(v["rows"]) == 10 and 0 <= v["mean_coverage"] <= 1
