import numpy as np
import pytest

from sagedoc.calibration.conformal import crc_threshold
from sagedoc.calibration.doc_risk import (coverage_ceiling, docs_needed, early_stop, envelope_loss, macro_threshold,
                                          make_grid, pooled_threshold)


def world(rng, n, looks=3, cap=12):
    """Documents with very different sizes; difficulty is shared inside a document and large ones are harder."""
    m = np.where(rng.random(n) < 0.2, cap, rng.integers(1, 4, n))
    g = np.repeat(np.arange(n), m)
    hard = np.clip(rng.beta(2, 2, n) + 0.25 * (m == cap), 0, 0.95)[g]
    wrong = (rng.random((len(g), looks)) < hard[:, None]).astype(float)
    score = np.clip(rng.normal(0.62 - 0.22 * wrong, 0.18), 0, 1)
    return score, wrong, g, m


def test_macro_matches_original_implementation():
    rng = np.random.default_rng(0)
    s, w, g, _ = world(rng, 60)
    grid = np.append(np.unique(s[:, 0]), np.inf)
    a = macro_threshold(envelope_loss(s[:, :1], w[:, :1], grid), g, 0.1, grid)
    assert a == crc_threshold(s[:, 0], 1 - w[:, 0], 0.1, groups=g)


def test_envelope_dominates_every_stopping_rule():
    rng = np.random.default_rng(1)
    s, w, _, _ = world(rng, 300)
    for lam in (0.3, 0.6, 0.8):
        env = envelope_loss(s, w, np.array([lam]))[:, 0]
        ok = s >= lam
        for _ in range(20):  # arbitrary choice among accepted drafts
            pick = np.where(ok, rng.random(s.shape), -1).argmax(1)
            loss = ok.any(1) * w[np.arange(len(s)), pick]
            assert (loss <= env).all()


def test_guarantees_hold_and_last_look_calibration_does_not():
    rng = np.random.default_rng(2)
    grid, alpha, cap = make_grid(201), 0.15, 12
    macro, pooled_w, pooled_m, naive = [], 0.0, 0, []
    for _ in range(1500):
        s, w, g, m = world(rng, 61)
        test = g == 60
        env = envelope_loss(s, w, grid)
        last = envelope_loss(s[:, -1:], w[:, -1:], grid)

        def risk(lam):
            t = early_stop(s[test], lam)
            return ((t >= 0) * w[test][np.arange(test.sum()), np.maximum(t, 0)])

        macro.append(risk(macro_threshold(env[~test], g[~test], alpha, grid)).mean())
        naive.append(risk(macro_threshold(last[~test], g[~test], alpha, grid)).mean())
        r = risk(pooled_threshold(env[~test], g[~test], alpha, grid, cap))
        pooled_w, pooled_m = pooled_w + r.sum(), pooled_m + len(r)
    se = np.std(macro) / np.sqrt(len(macro))
    assert np.mean(macro) <= alpha + 2 * se
    assert pooled_w / pooled_m <= alpha + 0.01
    assert np.mean(naive) > alpha + 4 * se  # calibrating on the last look, then stopping early, breaks the limit


def test_cap_is_enforced_and_helpers():
    grid = make_grid(11)
    with pytest.raises(ValueError):
        pooled_threshold(np.zeros((5, 12)), [0] * 5, 0.1, grid, m_max=4)
    assert coverage_ceiling(0.305, 0.10) == pytest.approx(0.405)
    assert docs_needed(0.02) == 49 and docs_needed(0.10) == 9
