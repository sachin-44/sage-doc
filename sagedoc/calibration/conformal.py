"""Stage 5: choose the answer threshold lambda with a statistical guarantee.

Setting. For each calibration question i we ran the FULL agent (all look-again steps) and got
    S_i   = final post-acquisition score in [0, 1]
    y_i   = 1 if the final draft is correct, else 0
At test time the system answers iff S >= lambda, otherwise abstains.

Two guarantees are offered (config calibration.method):

(1) "crc"  Conformal Risk Control (Angelopoulos et al., ICLR 2024).
    Loss  L_i(lam) = 1[S_i >= lam and y_i = 0]   ("answered AND wrong"), in [0, B] with B = 1.
    L_i is non-increasing in lam, so
        lam_hat = min{ lam : n/(n+1) * Rhat_n(lam) + B/(n+1) <= alpha }
    gives  E[ L_test(lam_hat) ] <= alpha  for an exchangeable test question.
    In words: on average, at most alpha of ALL questions get a wrong answer.
    Group version: if questions share documents, treat each DOCUMENT as one exchangeable unit
    and use its average loss (still in [0,1], still monotone). This is the honest version when
    calibration and test are split by document, as we do.

(2) "ltt"  Learn-then-Test (Angelopoulos et al., 2021) on the SELECTIVE risk
    R_sel(lam) = P(wrong | answered). Fixed-sequence testing from strict to loose thresholds,
    with an exact binomial p-value, gives  P( R_sel(lam_hat) <= alpha ) >= 1 - delta.
    In words: among the questions we DO answer, the error rate is at most alpha, with
    confidence 1 - delta. This is what a user usually means by "error rate", and what BCEA reports.

Both are distribution-free: no assumption about the model, only exchangeability.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy import stats

INF = float("inf")


def _arr(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


def candidate_lambdas(scores: Sequence[float]) -> np.ndarray:
    """Every distinct score is a possible cut, plus +inf (= always abstain)."""
    return np.append(np.unique(_arr(scores)), INF)


def answered_wrong_loss(scores, correct, lam: float) -> np.ndarray:
    s, y = _arr(scores), _arr(correct)
    return ((s >= lam) & (y == 0)).astype(float)


def crc_threshold(scores, correct, alpha: float, groups: Optional[Sequence] = None, B: float = 1.0) -> float:
    """Smallest lambda that passes the conformal risk control condition. +inf means 'always abstain'."""
    s, y = _arr(scores), _arr(correct)
    if groups is not None:
        g = np.asarray(groups)
        uniq, inv = np.unique(g, return_inverse=True)
        counts = np.bincount(inv).astype(float)
    lams = candidate_lambdas(s)
    for lam in lams:  # increasing; risk is non-increasing, so the first lam that passes is the answer
        loss = answered_wrong_loss(s, y, lam)
        if groups is not None:
            unit = np.bincount(inv, weights=loss) / counts  # per-document average loss
            n, rhat = len(uniq), unit.mean()
        else:
            n, rhat = len(loss), loss.mean()
        if n / (n + 1) * rhat + B / (n + 1) <= alpha:
            return float(lam)
    return INF


def ltt_threshold(scores, correct, alpha: float, delta: float = 0.1) -> float:
    """Learn-then-Test with fixed-sequence testing on selective risk. +inf = always abstain."""
    s, y = _arr(scores), _arr(correct)
    lams = np.unique(s)[::-1]  # strictest (highest) first
    chosen = INF
    for lam in lams:
        ans = s >= lam
        n_ans, n_err = int(ans.sum()), int(((y == 0) & ans).sum())
        if n_ans == 0:
            continue
        # H0: selective risk > alpha.  p = P(Binomial(n_ans, alpha) <= n_err)
        p = stats.binom.cdf(n_err, n_ans, alpha)
        if p <= delta:
            chosen = float(lam)
        else:
            break  # fixed-sequence: stop at the first non-rejection
    return chosen


def clopper_pearson_upper(k: int, n: int, conf: float = 0.95) -> float:
    if n == 0:
        return 1.0
    return float(stats.beta.ppf(conf, k + 1, n - k)) if k < n else 1.0


@dataclass
class SelectiveStats:
    lam: float
    n: int
    coverage: float  # share answered
    risk: float  # P(answered and wrong) over all questions  (what CRC controls)
    selective_risk: float  # P(wrong | answered)              (what LTT controls)
    selective_risk_ub95: float  # Clopper-Pearson upper bound on selective risk
    selective_acc: float

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def evaluate(scores, correct, lam: float) -> SelectiveStats:
    s, y = _arr(scores), _arr(correct)
    ans = s >= lam
    n, n_ans = len(s), int(ans.sum())
    n_err = int(((y == 0) & ans).sum())
    sel = n_err / n_ans if n_ans else 0.0
    return SelectiveStats(lam, n, n_ans / n if n else 0.0, n_err / n if n else 0.0, sel,
                          clopper_pearson_upper(n_err, n_ans), 1 - sel if n_ans else 0.0)


def risk_coverage_curve(scores, correct) -> tuple[np.ndarray, np.ndarray]:
    """Coverage and selective risk when answering the top-m most confident, m = 1..n."""
    s, y = _arr(scores), _arr(correct)
    order = np.argsort(-s, kind="stable")
    err = np.cumsum(1 - y[order])
    m = np.arange(1, len(s) + 1)
    return m / len(s), err / m


def aurc(scores, correct) -> float:
    """Area under the risk-coverage curve. Lower is better."""
    cov, risk = risk_coverage_curve(scores, correct)
    return float(np.mean(risk))


def split_by_group(groups: Sequence, frac: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    g = np.asarray(groups)
    uniq = np.unique(g)
    rng.shuffle(uniq)
    cal_groups = set(uniq[: max(1, int(round(frac * len(uniq))))].tolist())
    cal = np.array([x in cal_groups for x in g])
    return np.where(cal)[0], np.where(~cal)[0]


def validity_experiment(scores, correct, groups, alpha: float, method: str = "crc", delta: float = 0.1,
                        cal_frac: float = 0.5, reps: int = 100, seed: int = 0) -> dict:
    """RQ1: repeat random document-level calibration/test splits and check the guarantee holds.

    Returns the per-split test stats plus summary numbers for the paper's validity table.
    """
    s, y = _arr(scores), _arr(correct)
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(reps):
        cal, test = split_by_group(groups, cal_frac, rng)
        if method == "crc":
            lam = crc_threshold(s[cal], y[cal], alpha, groups=np.asarray(groups)[cal])
        else:
            lam = ltt_threshold(s[cal], y[cal], alpha, delta)
        rows.append(evaluate(s[test], y[test], lam).as_dict())
    risk = np.array([r["risk"] for r in rows])
    sel = np.array([r["selective_risk"] for r in rows])
    cov = np.array([r["coverage"] for r in rows])
    return {
        "method": method, "alpha": alpha, "reps": reps,
        "mean_risk": float(risk.mean()),  # CRC promises this <= alpha
        "mean_selective_risk": float(sel.mean()),
        "frac_splits_selective_risk_le_alpha": float((sel <= alpha).mean()),  # LTT promises >= 1 - delta
        "mean_coverage": float(cov.mean()),
        "rows": rows,
    }
