"""Baseline and ablation tables from existing results logs (no model or Gemini calls).

    python scripts/make_tables.py --mmlb /tmp/mmlb_all.jsonl --ldu /tmp/ldu_all.jsonl --out tables.md

Systems compared on the same questions (label = `correct`, strict or judged, whatever the file holds):
  Standard RAG       first draft, always answers            (draft0 / correct0)
  SAGE-Doc, no loop  first draft + verifier score, CRC       (score0 / correct0)
  SAGE-Doc           post-look-again score, CRC              (score / correct)
  Pre-acquisition    threshold calibrated on first-pass scores, applied after the loop (invalid in theory)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sagedoc.calibration.conformal import crc_threshold  # noqa: E402


def aurc(s, y):
    o = np.argsort(-s)
    risk = 1 - np.cumsum(y[o]) / np.arange(1, len(y) + 1)
    return float(risk.mean())


def split_docs(docs, rng, frac=0.5):
    u = np.array(sorted(set(docs)))
    rng.shuffle(u)
    cal = set(u[: int(len(u) * frac)])
    return np.array([d in cal for d in docs])


def run(recs, alphas, reps=200):
    s1, y1 = np.array([r["score"] for r in recs], float), np.array([r["correct"] for r in recs], float)
    s0, y0 = np.array([r["score0"] for r in recs], float), np.array([r["correct0"] for r in recs], float)
    docs = [r["doc_id"] for r in recs]
    out = [f"n = {len(recs)} questions, {len(set(docs))} documents",
           "", "| System | accuracy (answer all) | AURC (lower better) |", "|---|---|---|",
           f"| Standard RAG (first draft) | {y0.mean():.3f} | - |",
           f"| SAGE-Doc, no look-again (verifier score) | {y0.mean():.3f} | {aurc(s0, y0):.3f} |",
           f"| SAGE-Doc (after look-again) | {y1.mean():.3f} | {aurc(s1, y1):.3f} |", ""]
    out += ["| alpha | system | test risk (answered & wrong) | coverage | selective acc | risk <= alpha in % of splits |",
            "|---|---|---|---|---|---|"]
    rng = np.random.default_rng(0)
    for al in alphas:
        acc = {k: [] for k in ("no_loop", "sage", "pre")}
        for _ in range(reps):
            cal = split_docs(docs, rng)
            tst = ~cal
            g = np.array(docs)[cal]
            l_nl = crc_threshold(s0[cal], y0[cal], al, groups=g)
            l_sg = crc_threshold(s1[cal], y1[cal], al, groups=g)
            for k, s, y, lam in (("no_loop", s0, y0, l_nl), ("sage", s1, y1, l_sg), ("pre", s1, y1, l_nl)):
                ans = s[tst] >= lam
                acc[k].append(((ans & (y[tst] == 0)).mean(), ans.mean(), y[tst][ans].mean() if ans.any() else np.nan))
        for k, name in (("no_loop", "SAGE-Doc no look-again, CRC"), ("sage", "SAGE-Doc, CRC (post-look-again)"),
                        ("pre", "Pre-acquisition calibration (baseline)")):
            a = np.array(acc[k], float)
            out.append(f"| {al:.2f} | {name} | {a[:, 0].mean():.3f} | {a[:, 1].mean():.3f} | "
                       f"{np.nanmean(a[:, 2]):.3f} | {100 * (a[:, 0] <= al).mean():.0f}% |")
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mmlb")
    ap.add_argument("--ldu")
    ap.add_argument("--out", default="tables.md")
    a = ap.parse_args()
    md = []
    for name, path in (("MMLongBench-Doc", a.mmlb), ("LongDocURL", a.ldu)):
        if path:
            recs = [json.loads(l) for l in open(path) if l.strip()]
            md += [f"## {name}", "", run(recs, (0.10, 0.20, 0.30)), ""]
    Path(a.out).write_text("\n".join(md))
    print("\n".join(md))
