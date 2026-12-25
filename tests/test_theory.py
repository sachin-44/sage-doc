"""Numerical checks of docs/THEORY.md."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from look_again_rules import exchange, rules  # noqa: E402


def best(right, wrong, alpha=0.10):
    """Largest right share over thresholds; right and wrong are shares by falling score."""
    return max([0] + [r for r, w in zip(np.cumsum(right), np.cumsum(wrong)) if w <= alpha + 1e-9])


def test_counterexamples():
    one, a, b = ((.15, .15), (.05, .10)), ((.10, .30), (.05, .20)), ((.25, 0), (.10, .20))
    acc = [sum(x[0]) for x in (one, a, b)]
    y = [best(*x) for x in (one, a, b)]
    assert np.allclose(acc, [.30, .40, .25]) and np.allclose(y, [.15, .10, .25])


def test_more_attempts_of_the_same_quality():
    q = np.linspace(1, 0, 20001)  # score, falling
    dens = np.full(len(q), .5 / len(q))
    for sharp in (0, 1, 3):  # 0 = the score carries no information
        p = .5 + (q - .5) * min(sharp, 1) * .8 if sharp < 2 else q**sharp
        f = lambda c: best(c * dens * p, c * dens * (1 - p))  # noqa: E731, B023
        v, c = f(1), 1.02
        rho = p[np.searchsorted(np.cumsum(dens * (1 - p)), .10)]
        price, average = rho / (1 - rho), v / .10
        assert f(c) >= v - 1e-4
        assert f(c) / c <= v + 1e-4
        assert abs(np.log(f(c) / v) / np.log(c) - (1 - price / average)) < .03


def test_identity_holds_on_random_records():
    rng = np.random.default_rng(0)
    d = np.repeat(np.arange(50), 6)
    s0, s1 = rng.random((2, 300)).round(3)
    y0, y1 = (rng.random((2, 300)) < [[.4], [.5]]).astype(float)
    r = exchange(d, s0, y0, s1, y1, boots=5)
    assert abs(r["right_gained_at_old_threshold"][0] - r["right_given_back_to_restore_the_limit"][0] - r["yield_gain"][0]) < 2e-4


def test_rules_use_the_same_number_of_looks():
    rng = np.random.default_rng(0)
    na0, s0, steps = rng.random(500) < .3, rng.random(500), rng.integers(1, 4, 500)
    r = rules(s0, None, na0, None, None, steps)
    for k in list(r)[3:]:
        assert abs((steps * r[k]).sum() - (steps * na0).sum()) <= 3
