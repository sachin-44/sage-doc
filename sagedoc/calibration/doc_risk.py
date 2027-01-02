"""Risk control for document agents that look several times and are asked several questions per document.

Notation. Document i has m_i questions. For question j, look t produces a draft with score S_ijt and
error W_ijt in {0,1}. A rule answers when a score reaches lambda and abstains otherwise. Documents are
exchangeable; questions inside one document may depend on each other in any way.

Three calibrators share one engine (`crc_index`). None of them is a new theorem: each is conformal
risk control (Angelopoulos et al., ICLR 2024) applied to a different document-level loss.

  macro     loss_i = mean_j answered&wrong                       -> E[document error rate] <= alpha
  pooled    loss_i = sum_j (answered&wrong - alpha)              -> E[#wrong answers] / E[#questions] <= alpha
  envelope  answered&wrong is replaced by max_t 1[S_ijt >= lambda] W_ijt, which bounds the loss of EVERY
            rule that only returns drafts whose score reached lambda, whatever makes it stop.

The pooled bound needs a cap m_max on questions per document that is fixed before seeing the data.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np

INF = float("inf")


def make_grid(size: int = 501) -> np.ndarray:
    """Fixed thresholds on [0, 1] plus +inf (always abstain). Fixed in advance, so it carries no data."""
    return np.append(np.linspace(0.0, 1.0, size), INF)


def envelope_loss(scores: np.ndarray, wrong: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """(questions, looks) arrays -> (questions, grid) loss max_t 1[S_t >= lam] * wrong_t. One look = plain loss."""
    s = np.nan_to_num(np.asarray(scores, float), nan=0.0).reshape(len(scores), -1)
    w = np.asarray(wrong, float).reshape(len(wrong), -1)
    worst = np.where(w > 0, s, -INF).max(1)  # highest score any wrong draft of this question received
    return (worst[:, None] >= grid[None, :]).astype(float)


def _group_sums(values: np.ndarray, groups: Sequence) -> tuple[np.ndarray, np.ndarray]:
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    out = np.zeros((inv.max() + 1, values.shape[1]))
    np.add.at(out, inv, values)
    return out, np.bincount(inv).astype(float)


def crc_index(unit_losses: np.ndarray, target: float, bound: float) -> int:
    """First column with (sum of unit losses + bound) / (n + 1) <= target; -1 if there is none.

    Needs: columns non-increasing left to right, losses <= bound, and exchangeable rows.
    """
    r = (unit_losses.sum(0) + bound) / (len(unit_losses) + 1)
    ok = np.flatnonzero(r <= target + 1e-12)
    return int(ok[0]) if len(ok) else -1


def macro_threshold(loss: np.ndarray, groups: Sequence, alpha: float, grid: np.ndarray) -> float:
    tot, m = _group_sums(loss, groups)
    j = crc_index(tot / m[:, None], alpha, 1.0)
    return float(grid[j]) if j >= 0 else INF


def pooled_threshold(loss: np.ndarray, groups: Sequence, alpha: float, grid: np.ndarray, m_max: int) -> float:
    tot, m = _group_sums(loss, groups)
    if m.max() > m_max:
        raise ValueError(f"a document has {int(m.max())} questions, more than the declared cap {m_max}")
    j = crc_index(tot - alpha * m[:, None], 0.0, (1 - alpha) * m_max)
    return float(grid[j]) if j >= 0 else INF


def early_stop(scores: np.ndarray, lam: float, budget: int | None = None) -> np.ndarray:
    """Index of the first look whose score reaches lam within the budget, -1 = abstain."""
    s = np.nan_to_num(np.asarray(scores, float), nan=0.0)
    ok = s[:, :budget] >= lam
    return np.where(ok.any(1), ok.argmax(1), -1)


def fit_then_calibrate(features: np.ndarray, correct: np.ndarray, groups: Sequence, alpha: float,
                       fit: Callable[[np.ndarray, np.ndarray], Callable[[np.ndarray], np.ndarray]],
                       rng: np.random.Generator, fit_frac: float = 0.4, grid: np.ndarray | None = None):
    """Learned acceptance score. Fits on some documents, calibrates on the others, so CRC stays valid."""
    grid = make_grid() if grid is None else grid
    g = np.asarray(groups)
    docs = rng.permutation(np.unique(g))
    fit_docs = docs[: int(len(docs) * fit_frac)]
    tr = np.isin(g, fit_docs)
    score = fit(features[tr], correct[tr])
    s = score(features[~tr])
    lam = macro_threshold(envelope_loss(s, 1 - correct[~tr], grid), g[~tr], alpha, grid)
    return score, lam


def coverage_ceiling(accuracy: float, alpha: float) -> float:
    """No rule with P(answered and wrong) <= alpha can answer more than accuracy + alpha of the questions.

    Coverage = P(answered, right) + P(answered, wrong) <= accuracy + alpha. This is the marginal-risk case
    of the abstention floor of Kotte (arXiv:2606.29054, 2026); we use it, we do not claim it.
    """
    return min(1.0, accuracy + alpha)


def docs_needed(alpha: float, bound: float = 1.0) -> int:
    """Smallest number of calibration documents for which anything can be answered."""
    return math.ceil(bound / alpha) - 1
