"""Fit the score of the second system on old documents. The unseen documents are never read here.

    python scripts/fit_second_score.py <pilot.jsonl>        writes protocol/second_system_score.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sagedoc.agent.loop import is_not_answerable as refused  # noqa: E402

NAMES, LOOKS, RIDGE = ("said", "on_page", "words_on_page", "log_items", "asks_list"), ("look1", "redraft", "look2"), 2.0


def features(look):
    return np.array([look["said"] / 100, look["on_page"], look["words_on_page"], np.log(look["n_items"]), look["asks_list"]], float)


def fit(X, y, ridge=RIDGE, steps=50):
    """Ridge logistic regression by Newton steps. The first weight is the intercept and is not shrunk."""
    A = np.c_[np.ones(len(X)), X]
    w, R = np.zeros(A.shape[1]), ridge * np.diag([0.0] + [1.0] * X.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-A @ w))
        w -= np.linalg.solve((A * (p * (1 - p))[:, None]).T @ A + R + 1e-9 * np.eye(len(w)), A.T @ (p - y) + R @ w)
    return w


def predict(w, X):
    return 1 / (1 + np.exp(-(w[0] + np.atleast_2d(X) @ w[1:])))


def auroc(s, y):
    a, b = s[y == 1], s[y == 0]
    return float(((a[:, None] > b).mean() + (a[:, None] >= b).mean()) / 2)


def main(path):
    rows = [json.loads(x) for x in open(path)]
    use = [(r["doc_id"], r[k]) for r in rows for k in LOOKS if not refused(r[k]["draft"])]
    X, y = np.stack([features(k) for _, k in use]), np.array([k["correct"] for _, k in use], float)
    d = np.unique([x for x, _ in use], return_inverse=True)[1]
    fold = np.random.default_rng(0).permutation(d.max() + 1)[d] % 5
    held = np.zeros(len(y))
    for f in range(5):
        held[fold == f] = predict(fit(X[fold != f], y[fold != f]), X[fold == f])
    w = fit(X, y)
    out = {"weights": dict(zip(("intercept", *NAMES), w.round(4).tolist())), "answers": len(y), "questions": len(rows), "documents": int(d.max() + 1), "right": round(float(y.mean()), 3),
           "auroc_held_out_documents": round(auroc(held, y), 3), "auroc_stated_chance_only": round(auroc(X[:, 0], y), 3)}
    (ROOT / "protocol/second_system_score.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
