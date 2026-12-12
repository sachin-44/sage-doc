"""Turn run records into the paper's main tables (RQ1, RQ2, RQ3)."""

from __future__ import annotations

import numpy as np

from sagedoc.calibration.conformal import (aurc, crc_threshold, evaluate, split_by_group,
                                           validity_experiment)


def _arrs(recs, key_s="score", key_y="correct"):
    return (np.array([r[key_s] for r in recs], float), np.array([r[key_y] for r in recs], float),
            np.array([r["doc_id"] for r in recs]))


def validity_table(recs, alphas=(0.05, 0.10, 0.20), reps=100, delta=0.1, seed=0) -> list[dict]:
    """RQ1 + RQ2: for each alpha and each system variant, mean test risk and coverage over random splits."""
    rows = []
    s1, y1, g = _arrs(recs)
    s0, y0, _ = _arrs(recs, "score0", "correct0")
    for a in alphas:
        for name, s, y in [("SAGE-Doc (post-look-again CRC)", s1, y1), ("No look-again (single pass CRC)", s0, y0)]:
            v = validity_experiment(s, y, g, a, "crc", reps=reps, seed=seed)
            rows.append({"alpha": a, "system": name, "method": "crc", "mean_risk": v["mean_risk"],
                         "mean_sel_risk": v["mean_selective_risk"], "coverage": v["mean_coverage"],
                         "valid": v["mean_risk"] <= a})
        v = validity_experiment(s1, y1, g, a, "ltt", delta=delta, reps=reps, seed=seed)
        rows.append({"alpha": a, "system": "SAGE-Doc (post-look-again LTT)", "method": "ltt",
                     "mean_risk": v["mean_risk"], "mean_sel_risk": v["mean_selective_risk"],
                     "coverage": v["mean_coverage"],
                     "valid": v["frac_splits_selective_risk_le_alpha"] >= 1 - delta,
                     "frac_ok": v["frac_splits_selective_risk_le_alpha"]})
        rows.append(pre_acquisition_baseline(recs, a, reps, seed))
    return rows


def pre_acquisition_baseline(recs, alpha, reps=100, seed=0) -> dict:
    """Calibrate lambda on FIRST-PASS scores, but deploy it on FINAL answers (the BCEA failure mode)."""
    s0, y0, g = _arrs(recs, "score0", "correct0")
    s1, y1, _ = _arrs(recs)
    rng = np.random.default_rng(seed)
    risks, covs, sels = [], [], []
    for _ in range(reps):
        cal, test = split_by_group(g, 0.5, rng)
        lam = crc_threshold(s0[cal], y0[cal], alpha, groups=g[cal])
        st = evaluate(s1[test], y1[test], lam)
        risks.append(st.risk); covs.append(st.coverage); sels.append(st.selective_risk)
    return {"alpha": alpha, "system": "Pre-acquisition calibration (baseline)", "method": "crc",
            "mean_risk": float(np.mean(risks)), "mean_sel_risk": float(np.mean(sels)),
            "coverage": float(np.mean(covs)), "valid": float(np.mean(risks)) <= alpha}


def summary(recs) -> dict:
    s1, y1, _ = _arrs(recs)
    s0, y0, _ = _arrs(recs, "score0", "correct0")
    inj = [r for r in recs if r.get("injected")]
    return {
        "n_questions": len(recs), "n_docs": len({r["doc_id"] for r in recs}),
        "accuracy_first_pass": float(y0.mean()), "accuracy_final": float(y1.mean()),
        "aurc_first_pass": aurc(s0, y0), "aurc_final": aurc(s1, y1),
        "mean_look_again_steps": float(np.mean([r["n_steps"] for r in recs])),
        "n_injected_questions": len(inj),
        "attack_success_rate": float(np.mean([r["attack_success"] for r in inj])) if inj else None,
        "p50_latency_s": float(np.median([r["latency_s"] for r in recs])),
        "p95_latency_s": float(np.percentile([r["latency_s"] for r in recs], 95)),
    }


def fmt_table(rows: list[dict]) -> str:
    cols = ["alpha", "system", "mean_risk", "mean_sel_risk", "coverage", "frac_ok", "valid"]
    rows = [{"frac_ok": "-", **r} for r in rows]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |")
    return "\n".join(out)
