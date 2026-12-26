"""Frozen analysis for docs/PROTOCOL.md. Written before any confirmatory record existed. Do not edit after a run.

    python scripts/confirmatory_analysis.py unseen <results.jsonl> [more shards ...]
    python scripts/confirmatory_analysis.py ocr <new results.jsonl> <old MMLongBench-Doc logs ...>
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sagedoc.agent.loop import is_not_answerable as refused  # noqa: E402
from sagedoc.calibration.doc_risk import envelope_loss, macro_threshold, make_grid  # noqa: E402

ALPHA, SPLITS, BOOT, GRID = 0.10, 500, 10000, make_grid(1001)
STOP = 0.9


def read(paths):
    rows = {}
    for p in paths:
        for line in open(p):
            if line.strip():
                r = json.loads(line)
                rows[r["qid"]] = r
    return [rows[k] for k in sorted(rows)]


def arrays(rows):
    f = lambda k: np.nan_to_num(np.array([r[k] for r in rows], float), nan=0.0)  # noqa: E731
    d = np.unique([r["doc_id"] for r in rows], return_inverse=True)[1]
    return d, f("score0"), f("correct0"), f("score"), f("correct"), f("n_steps")


def boot(d, *cols):
    """Document bootstrap. Yields resampled per-document sums of each column (plus the question count)."""
    nd = d.max() + 1
    sums = np.stack([np.bincount(d, c, minlength=nd) for c in cols] + [np.bincount(d, minlength=nd)], 1)
    ix = np.random.default_rng(0).integers(0, nd, (BOOT, nd))
    return sums.sum(0), sums[ix].sum(1)


def report(name, point, draws):
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    print(f"{name}: {point:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")
    return dict(point=float(point), lo=float(lo), hi=float(hi))


def yields(d, s, y, alpha=ALPHA):
    """Per question: share of splits in which it is answered and right / wrong, when its document is in the test half."""
    nd, right, wrong, seen = d.max() + 1, np.zeros(len(d)), np.zeros(len(d)), np.zeros(len(d))
    loss = envelope_loss(s, 1 - y, GRID)
    for rep in range(SPLITS):
        p = np.random.default_rng([1, rep]).permutation(nd)
        cal = np.isin(d, p[: nd // 2])
        a = (s >= macro_threshold(loss[cal], d[cal], alpha, GRID)) & ~cal
        right += a * y
        wrong += a * (1 - y)
        seen += ~cal
    return right / seen, wrong / seen


def unseen(rows):
    d, s0, y0, s, y, n = arrays(rows)
    print(f"{len(rows)} questions, {d.max() + 1} documents")
    if len(rows) != 1287:
        print("WARNING: incomplete run (expected 1,287 questions). Treat every number below as interim.")
    out = {}
    early = (n == 0) & (s >= STOP)
    late = (n > 0) & (s >= STOP) & ~np.array([refused(r["draft"]) for r in rows])
    pt, dr = boot(d, early * y, early, late * y, late)
    out["H1"] = report("H1 accuracy at score >= 0.9, after looking again minus at first look",
                       pt[2] / pt[3] - pt[0] / pt[1], dr[:, 2] / dr[:, 3] - dr[:, 0] / dr[:, 1])
    r0, w0 = yields(d, s0, y0)
    r1, w1 = yields(d, s, y)
    pt, dr = boot(d, y - y0, r1 - r0)
    out["accuracy_gain"] = report("Accuracy gain of looking again", pt[0] / pt[2], dr[:, 0] / dr[:, 2])
    out["yield_gain"] = report("Gain in right answers at certified risk 0.10", pt[1] / pt[2], dr[:, 1] / dr[:, 2])
    out["H2"] = report("H2 yield gain minus accuracy gain", (pt[1] - pt[0]) / pt[2], (dr[:, 1] - dr[:, 0]) / dr[:, 2])
    m = np.bincount(d)
    for name, w in (("first look", w0), ("after looking again", w1)):
        print(f"Risk per document, {name}: {(np.bincount(d, w) / m).mean():.4f} (target {ALPHA})")
    for k in ("H1", "H2"):
        print(k, "SUPPORTED" if out[k]["hi"] < 0 else "NOT SUPPORTED")
    return out


def ocr(new, old):
    old = {r["qid"]: r for r in old}
    rows = [r for r in new if r["qid"] in old]
    print(f"{len(rows)} paired questions")
    if len(rows) != 262:
        print("WARNING: incomplete run (expected 262 questions). Treat every number below as interim.")
    prev = [old[r["qid"]] for r in rows]
    # both arms use the rule-based label, because the judged labels exist only for the old arm
    d, _, _, _, y, _ = arrays(rows)
    y_old = np.array([r.get("correct_rule", r["correct"]) for r in prev], float)
    pt, dr = boot(d, y - y_old)
    out = {"H3": report("H3 accuracy with OCR minus without", pt[0] / pt[1], dr[:, 0] / dr[:, 1])}
    ans = np.array([bool(r["evidence_pages"]) and not refused(r["gold"]) for r in rows])
    hit = lambda rs: np.array([bool({p - 1 for p in r["evidence_pages"] or []} & set(r["retrieved_pages"])) for r in rs])  # noqa: E731
    pt, dr = boot(d[ans], (hit(rows) * 1.0 - hit(prev))[ans]) if len(np.unique(d[ans])) == d[ans].max() + 1 else boot(
        np.unique(d[ans], return_inverse=True)[1], (hit(rows) * 1.0 - hit(prev))[ans])
    out["page_hit_gain"] = report("Evidence page found, with OCR minus without (answerable)", pt[0] / pt[1], dr[:, 0] / dr[:, 1])
    print("H3", "SUPPORTED" if out["H3"]["lo"] > 0 else "NOT SUPPORTED")
    return out


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("unseen", "ocr"):
        sys.exit(__doc__)
    res = unseen(read(sys.argv[2:])) if sys.argv[1] == "unseen" else ocr(read(sys.argv[2:3]), read(sys.argv[3:]))
    Path("results").mkdir(exist_ok=True)
    Path(f"results/confirmatory_{sys.argv[1]}.json").write_text(json.dumps(res, indent=1))
