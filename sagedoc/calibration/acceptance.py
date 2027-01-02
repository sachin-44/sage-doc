"""A learned acceptance score: how likely is the final draft to be right, given what the loop observed?

Ten features, all available at answer time. No benchmark metadata (answer format, evidence type) and no
question wording, because on LongDocURL the wording identifies the question template.
Fit it on documents that are used neither for calibration nor for testing (doc_risk.fit_then_calibrate).
"""

from __future__ import annotations

import numpy as np

from sagedoc.agent.loop import is_not_answerable as refused

FEATURES = ["logit_final_score", "logit_first_score", "min_score", "final_is_refusal", "first_is_refusal",
            "drafts_agree", "look_again_steps", "log_answer_length", "answer_is_list", "answer_has_digit"]


def acceptance_features(first: str, final: str, s0: float, s: float, steps: int) -> list[float]:
    def logit(p):
        return float(np.log((p + 0.01) / (1.01 - p)))

    a, b = (final or "").strip(), (first or "").strip()
    return [logit(s), logit(s0), min(s, s0), float(refused(a)), float(refused(b)), float(a.lower() == b.lower()),
            float(steps), float(np.log1p(len(a))), float(a.startswith("[")), float(any(c.isdigit() for c in a))]


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1 / 0.3, iters: int = 30):
    """L2-regularised logistic regression by Newton's method (standardised inputs, free intercept)."""
    mu, sd = X.mean(0), X.std(0) + 1e-6
    A = np.c_[np.ones(len(X)), (X - mu) / sd]
    P = np.diag(np.r_[1e-6, np.full(X.shape[1], l2)])
    w = np.zeros(A.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-A @ w))
        step = np.linalg.solve(A.T @ (A * (p * (1 - p))[:, None]) + P, A.T @ (y - p) - P @ w)
        w += step
        if np.abs(step).max() < 1e-8:
            break

    def predict(Z):
        return 1 / (1 + np.exp(-(np.c_[np.ones(len(Z)), (np.asarray(Z, float) - mu) / sd] @ w)))

    predict.weights = dict(zip(["intercept", *FEATURES], w.round(3).tolist()))
    predict.params = {"mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist()}
    return predict
