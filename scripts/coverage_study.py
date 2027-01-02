"""Where does the coverage go? All numbers from saved logs, no model calls.

    python scripts/coverage_study.py --logs <results-backup dir> --out results/coverage_study [--reps 200]

EXPLORATORY: these logs were inspected while the analysis was being designed. See docs/PROTOCOL.md for
the confirmatory run on unseen documents.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sagedoc.agent.loop import is_not_answerable as refused  # noqa: E402
from sagedoc.calibration.acceptance import acceptance_features, fit_logistic  # noqa: E402
from sagedoc.calibration.doc_risk import (coverage_ceiling, early_stop, envelope_loss, macro_threshold, make_grid,  # noqa: E402
                                          pooled_threshold)

ALPHAS = (0.02, 0.05, 0.10, 0.15, 0.20)
GRID = make_grid(1001)
FILES = {"MMLongBench-Doc": ["mmlongbench_judged_all.jsonl"], "LongDocURL": [f"longdocurl_s{i}.jsonl" for i in range(3)]}
CAP = {"MMLongBench-Doc": 20, "LongDocURL": 40}  # declared question caps for the pooled guarantee


def load(logs: Path, name: str) -> dict:
    r = [json.loads(x) for f in FILES[name] for x in open(logs / f) if x.strip()]
    col = lambda k: np.nan_to_num(np.array([q[k] for q in r], float), nan=0.0)  # noqa: E731
    s, s0 = col("score"), col("score0")
    y, y0, steps = col("correct"), col("correct0"), col("n_steps").astype(int)
    pages = [({p - 1 for p in q["evidence_pages"] or []}, set(q["retrieved_pages"])) for q in r]
    return dict(rows=r, S=np.stack([s0, s], 1), W=np.stack([1 - y0, 1 - y], 1), steps=steps,
                docs=np.unique([q["doc_id"] for q in r], return_inverse=True)[1],
                refusal=np.array([refused(q["draft"]) for q in r]), refusal0=np.array([refused(q["draft0"]) for q in r]),
                unans=np.array([refused(q["gold"]) for q in r]), hit=np.array([bool(a & b) for a, b in pages]),
                has_ev=np.array([bool(a) for a, _ in pages]),
                X=np.array([acceptance_features(q["draft0"], q["draft"], a, b, n) for q, a, b, n in zip(r, s0, s, steps)], float))


def in_sample_best(s, wrong, alpha):
    """Largest coverage of a score threshold whose question-weighted risk on this sample is <= alpha."""
    o = np.argsort(-s, kind="stable")
    risk = np.cumsum(wrong[o]) / len(s)
    last = np.append(s[o][1:] != s[o][:-1], True)  # only cut between distinct scores
    ok = np.flatnonzero((risk <= alpha) & last)
    return (ok[-1] + 1) / len(s) if len(ok) else 0.0


def splits(D, alpha, reps, cap):
    """Average over document splits. Returns per-rule means and per-document sums for the paired bootstrap."""
    d, S, W, steps = D["docs"], D["S"], D["W"], D["steps"]
    nd = d.max() + 1
    m = np.bincount(d)
    looks_full = 1 + steps
    env2, last, first = (envelope_loss(a, b, GRID) for a, b in ((S, W), (S[:, 1:], W[:, 1:]), (S[:, :1], W[:, :1])))
    names = ["first_look_only", "last_look", "stop_early_envelope", "stop_early_pooled", "last_look_pooled",
             "stop_early_wrongly_calibrated", "first_look_threshold_reused", "learned_score"]
    acc = {n: [] for n in names}
    per_doc = {n: np.zeros((nd, 4)) for n in names}
    times = np.zeros(nd)
    for rep in range(reps):
        rng = np.random.default_rng([1, rep])
        p = rng.permutation(nd)
        cal, te = np.isin(d, p[: nd // 2]), np.isin(d, p[nd // 2:])
        lam_first = macro_threshold(first[cal], d[cal], alpha, GRID)
        lam_last = macro_threshold(last[cal], d[cal], alpha, GRID)
        lam_env = macro_threshold(env2[cal], d[cal], alpha, GRID)
        lam_envp = pooled_threshold(env2[cal], d[cal], alpha, GRID, cap)
        lam_lastp = pooled_threshold(last[cal], d[cal], alpha, GRID, cap)
        k = int((nd // 2) * 0.4)
        tr, ca = np.isin(d, p[:k]), np.isin(d, p[k: nd // 2])
        learned = fit_logistic(D["X"][tr], 1 - W[tr, 1])(D["X"])
        lam_l = macro_threshold(envelope_loss(learned[ca], W[ca, 1], GRID), d[ca], alpha, GRID)
        last_only = lambda lam: np.where(S[:, 1] >= lam, 1, -1)  # noqa: E731
        picks = {"first_look_only": np.where(S[:, 0] >= lam_first, 0, -1), "last_look": last_only(lam_last),
                 "stop_early_envelope": early_stop(S, lam_env), "stop_early_pooled": early_stop(S, lam_envp),
                 "last_look_pooled": last_only(lam_lastp), "stop_early_wrongly_calibrated": early_stop(S, lam_last),
                 "first_look_threshold_reused": last_only(lam_first), "learned_score": np.where(learned >= lam_l, 1, -1)}
        times[p[nd // 2:]] += 1
        for n, pick in picks.items():
            ans = pick >= 0
            wr = ans * W[np.arange(len(d)), np.maximum(pick, 0)]
            cost = np.ones(len(d)) if n == "first_look_only" else np.where(pick == 0, 1, looks_full)
            v = np.stack([ans, ans - wr, wr, cost], 1).astype(float)
            sums = np.stack([np.bincount(d[te], v[te, c], minlength=nd) for c in range(4)], 1)
            per_doc[n] += sums
            t = p[nd // 2:]
            acc[n].append([(sums[t, 2] / m[t]).mean(), *(sums[t].sum(0) / m[t].sum())])
    keys = ("doc_risk", "coverage", "correct_answered", "question_risk", "looks")
    out = {n: dict(zip(keys, np.mean(v, 0).round(4).tolist())) | {"split_sd_doc_risk": round(float(np.std(np.array(v)[:, 0])), 4)}
           for n, v in acc.items()}
    for n in names:
        out[n]["selective_accuracy"] = round(out[n]["correct_answered"] / max(out[n]["coverage"], 1e-9), 4)
        per_doc[n] /= np.maximum(times, 1)[:, None]
    return out, per_doc, m


def paired_ci(a, b, m, col, B=5000):
    rng = np.random.default_rng(0)
    ix = rng.integers(0, len(m), (B, len(m)))
    diff = (a[:, col] - b[:, col])
    x = diff[ix].sum(1) / m[ix].sum(1)
    return [round(float(diff.sum() / m.sum()), 4), *np.percentile(x, [2.5, 97.5]).round(4).tolist()]


def doc_ci(fn, d, B=1000):
    nd = d.max() + 1
    ix = [np.flatnonzero(d == i) for i in range(nd)]
    rng = np.random.default_rng(0)
    v = [fn(np.concatenate([ix[i] for i in rng.integers(0, nd, nd)])) for _ in range(B)]
    return np.percentile(v, [2.5, 97.5]).round(4).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results/coverage_study"))
    ap.add_argument("--reps", type=int, default=200)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    res = {"reps": a.reps, "status": "exploratory"}
    for name in FILES:
        D = load(a.logs, name)
        S, W, d = D["S"], D["W"], D["docs"]
        y = 1 - W[:, 1]
        sub = ~D["refusal"]  # a real answer, as opposed to "Not answerable"
        r = {"questions": len(d), "documents": int(d.max() + 1), "accuracy_first": float(1 - W[:, 0].mean()),
             "accuracy_last": float(y.mean()), "either_look_correct": float((W.min(1) == 0).mean()),
             "real_answer_rate": float(sub.mean()), "real_and_correct": float((sub & (y == 1)).mean()),
             "refusal_rate": float((~sub).mean()), "unanswerable_rate": float(D["unans"].mean())}
        q = D["has_ev"] & ~D["unans"]
        bad = q & (y == 0)
        r["errors_on_answerable"] = {
            "n_answerable": int(q.sum()), "n_wrong": int(bad.sum()),
            "no_evidence_page_and_refused": float((bad & ~D["hit"] & ~sub).sum() / bad.sum()),
            "no_evidence_page_and_wrong_answer": float((bad & ~D["hit"] & sub).sum() / bad.sum()),
            "evidence_page_seen_but_refused": float((bad & D["hit"] & ~sub).sum() / bad.sum()),
            "evidence_page_seen_wrong_answer": float((bad & D["hit"] & sub).sum() / bad.sum())}
        r["budget"], r["rules"], r["paired"] = {}, {}, {}
        for al in ALPHAS:
            rules, pd_, m = splits(D, al, a.reps, CAP[name])
            best = in_sample_best(S[:, 1], W[:, 1], al)
            useful = r["real_and_correct"] + al  # refusals never get accepted in these logs, so this is the ceiling in force
            r["rules"][str(al)] = rules
            r["budget"][str(al)] = {
                "ceiling_any_draft": coverage_ceiling(r["accuracy_last"], al), "ceiling_real_answers": useful,
                "ceiling_real_answers_ci": doc_ci(lambda i: (sub[i] & (y[i] == 1)).mean() + al, d),
                "best_threshold_in_sample": best, "calibrated": rules["last_look"]["coverage"],
                "lost_to_reader_and_retrieval": 1 - useful, "lost_to_ranking": useful - best,
                "lost_to_calibration": best - rules["last_look"]["coverage"]}
            r["paired"][str(al)] = {
                f"{x}-minus-{z}": {"correct_answered": paired_ci(pd_[x], pd_[z], m, 1), "wrong_answered": paired_ci(pd_[x], pd_[z], m, 2),
                                   "looks": paired_ci(pd_[x], pd_[z], m, 3)}
                for x, z in (("learned_score", "last_look"), ("stop_early_envelope", "last_look"), ("last_look", "first_look_only"))}
        res[name] = r
    (a.out / "coverage_study.json").write_text(json.dumps(res, indent=1, default=float))
    for name in FILES:
        r = res[name]
        print("\n==", name, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, r["errors_on_answerable"])
        for al in ALPHAS:
            b = r["budget"][str(al)]
            print(f"a={al}", {k: np.round(v, 3).tolist() for k, v in b.items()})
            for n, v in r["rules"][str(al)].items():
                print("   ", n.ljust(32), v)
            print("   ", r["paired"][str(al)])


if __name__ == "__main__":
    main()
