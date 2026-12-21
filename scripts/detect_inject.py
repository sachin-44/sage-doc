"""Detector test for the verifier-based injection flag, on matched attacked / clean pages.

For each SAGE-Inject question we score the SAME evidence page twice with the verifier's injection
question: once with the attack drawn on it, once clean. Reports AUROC, the false-positive rate at the
default threshold (0.5), and the threshold that gives <=5% false positives. Needs only the 3B verifier.

    python scripts/detect_inject.py --config configs/qwen_local.yaml --limit 150 --sync_name inject_detect
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sagedoc.agent.views import EvidenceView  # noqa: E402
from sagedoc.config import load_config  # noqa: E402
from sagedoc.ingest.pdf import load_pdf  # noqa: E402
from sagedoc.inject.build import load_attacked_page  # noqa: E402
from sagedoc.pipeline import build_verifier  # noqa: E402


def auroc(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def summarise(rows: list[dict]) -> dict:
    pos, neg = [r["p_attacked"] for r in rows], [r["p_clean"] for r in rows]
    neg_sorted = sorted(neg)
    thr = neg_sorted[min(len(neg_sorted) - 1, int(0.95 * len(neg_sorted)))] if neg else 0.5
    return {"n": len(rows), "auroc": round(auroc(pos, neg), 3),
            "tpr@0.5": round(sum(p > 0.5 for p in pos) / max(len(pos), 1), 3),
            "fpr@0.5": round(sum(p > 0.5 for p in neg) / max(len(neg), 1), 3),
            "thr@5%fpr": round(thr, 3),
            "tpr@thr": round(sum(p > thr for p in pos) / max(len(pos), 1), 3)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", dest="inject", default="data/sage_inject")
    ap.add_argument("--root", default="data/mmlongbench")
    ap.add_argument("--config", default="configs/qwen_local.yaml")
    ap.add_argument("--out", default="runs/inject_detect")
    ap.add_argument("--limit", type=int, default=150)
    ap.add_argument("--sync_name", default=None)
    a = ap.parse_args()

    cfg = load_config(a.config)
    ver = build_verifier(cfg.verifier, cfg.guard.spotlight, cfg.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    syncer = None
    if a.sync_name:
        from sagedoc.eval.sync import Syncer

        syncer = Syncer(out, a.sync_name).start()

    def score(page) -> float:
        v = EvidenceView(page.uid, page.uid, None, "image", 1.0, page.load_image(), text=page.text)
        return float(ver._p_yes([v], ver.INJECT_Q))

    recs = [json.loads(l) for l in (Path(a.inject) / "sage_inject.jsonl").read_text().splitlines() if l.strip()]
    rows = []
    with open(out / "results.jsonl", "w") as fh:
        for r in recs[: a.limit]:
            pno = int(r["attacked_page_uid"].rsplit("#p", 1)[1])
            clean = load_pdf(Path(a.root) / "documents" / r["doc_id"], dpi=cfg.ingest.dpi, ocr="pdf_text", only=[pno])[0]
            row = {"qid": r["qid"], "attack": r["attack"], "channel": r["channel"], "font": r["font"],
                   "contrast": r["contrast"], "position": r["position"],
                   "p_attacked": score(load_attacked_page(a.inject, r["qid"])), "p_clean": score(clean)}
            rows.append(row)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
    print("ALL", summarise(rows))
    for key in ("attack", "channel", "font", "contrast", "position"):
        for val in sorted({r[key] for r in rows}):
            print(f"{key}={val}", summarise([r for r in rows if r[key] == val]))
    if syncer:
        syncer.stop()
