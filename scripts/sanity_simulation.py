"""Numerical check of the guarantees and of one tempting mistake, on synthetic documents (no model output).

Documents differ in size, large ones are harder, and questions in a document share its difficulty.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sagedoc.calibration.doc_risk import early_stop, envelope_loss, macro_threshold, make_grid, pooled_threshold  # noqa: E402


def world(rng, n, looks=3, cap=12):
    m = np.where(rng.random(n) < 0.2, cap, rng.integers(1, 4, n))
    g = np.repeat(np.arange(n), m)
    hard = np.clip(rng.beta(2, 2, n) + 0.25 * (m == cap), 0, 0.95)[g]
    wrong = (rng.random((len(g), looks)) < hard[:, None]).astype(float)
    return np.clip(rng.normal(0.62 - 0.22 * wrong, 0.18), 0, 1), wrong, g


rng, grid, alpha, cap, out = np.random.default_rng(7), make_grid(201), 0.10, 12, {"alpha": 0.10, "trials": 6000}
rows = {k: [] for k in ("per_document", "question_weighted", "last_look_calibration")}
for _ in range(out["trials"]):
    s, w, g = world(rng, 81)
    te, env, last = g == 80, envelope_loss(s, w, grid), envelope_loss(s[:, -1:], w[:, -1:], grid)
    lams = {"per_document": macro_threshold(env[~te], g[~te], alpha, grid),
            "question_weighted": pooled_threshold(env[~te], g[~te], alpha, grid, cap),
            "last_look_calibration": macro_threshold(last[~te], g[~te], alpha, grid)}
    for k, lam in lams.items():
        t = early_stop(s[te], lam)
        rows[k].append((((t >= 0) * w[te][np.arange(te.sum()), np.maximum(t, 0)]).sum(), te.sum()))
for k, v in rows.items():
    v = np.array(v, float)
    r = v[:, 0] / v[:, 1]
    out[k] = {"document_risk": round(r.mean(), 4), "se": round(r.std() / len(r) ** 0.5, 4), "question_risk": round(v[:, 0].sum() / v[:, 1].sum(), 4)}
Path("results/sanity_simulation.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
