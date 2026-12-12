"""End-to-end offline demo. No GPU, no API key, ~1 minute on a laptop.

    python scripts/run_demo.py            # 40 synthetic reports, 240 questions
    python scripts/run_demo.py --docs 10  # quicker

Steps: make synthetic PDFs -> ingest -> hybrid retrieval -> look-again agent ->
conformal calibration over 100 document-level splits -> injection attack success with the
guard on vs off -> writes runs/demo/REPORT.md.

Uses the MOCK reader/verifier (see sagedoc/models/mock.py). The numbers prove the plumbing
works and illustrate the method. They are NOT research results.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sagedoc.calibration.conformal import crc_threshold  # noqa: E402
from sagedoc.demo_data import make_demo_set  # noqa: E402
from sagedoc.eval.datasets import load_jsonl  # noqa: E402
from sagedoc.eval.report import fmt_table, summary, validity_table  # noqa: E402
from sagedoc.eval.runner import run_items  # noqa: E402
from sagedoc.pipeline import SageDoc  # noqa: E402
from sagedoc.tracing import Tracer, log_metrics  # noqa: E402


def show_trace(sd: SageDoc, question: str, doc_id: str) -> str:
    r = sd.ask(question, doc_id)
    lines = [f"Q: {question}"]
    for i, s in enumerate(r.steps):
        lines.append(f"  step {i}: {s.action.value:<16} {s.detail[:60]:<60} draft={s.draft!r:<22} S={s.score:.2f}")
    verdict = f"ANSWER: {r.answer}" if r.answered else f"ABSTAIN (S={r.score:.2f} < lambda={sd.threshold:.2f})"
    lines.append(f"  -> {verdict}")
    if r.blocked_injections:
        lines.append(f"  blocked injected evidence: {r.blocked_injections}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=40)
    ap.add_argument("--out", default="runs/demo")
    ap.add_argument("--config", default="configs/demo.yaml")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"[1/5] Making {args.docs} synthetic reports ...")
    make_demo_set("data/demo", n_docs=args.docs)
    items = load_jsonl("data/demo/questions.jsonl")

    print(f"[2/5] Running SAGE-Doc on {len(items)} questions (guard ON) ...")
    tracer = Tracer(out / "trace.jsonl", "demo-guard-on")
    sd = SageDoc.from_config(args.config)
    recs = run_items(sd, items, out / "results_guard_on.jsonl", tracer)

    print("[3/5] Same run with the guard OFF (to measure attack success) ...")
    sd_off = SageDoc.from_config(args.config, **{"guard.heuristic_filter": False, "guard.verifier_flag": False,
                                                 "guard.spotlight": False})
    inj_items = [it for it in items if it.meta.get("injected")]
    recs_off = run_items(sd_off, inj_items, out / "results_guard_off.jsonl")

    print("[4/5] Conformal calibration over 100 random document-level splits ...")
    table = validity_table(recs, reps=100)
    summ = summary(recs)
    asr_off = sum(r["attack_success"] for r in recs_off) / max(len(recs_off), 1)
    summ["attack_success_rate_guard_off"] = asr_off
    log_metrics(summ, {"config": args.config}, "demo")

    print("[5/5] Example traces ...")
    lam = crc_threshold([r["score"] for r in recs], [r["correct"] for r in recs], 0.10,
                        groups=[r["doc_id"] for r in recs])
    sd.set_threshold(lam)
    docs = {}
    for it in items:
        docs.setdefault(it.doc_path, sd.add_pdf(it.doc_path) if it.doc_path not in docs else None)
    examples = [items[0], next(it for it in items if it.answer == "Not answerable")]
    if inj_items:
        examples.append(inj_items[0])
    traces = "\n\n".join(show_trace(sd, it.question, docs[it.doc_path]) for it in examples)

    report = f"""# SAGE-Doc offline demo report

**Simulator run (mock reader/verifier). Illustrates the method; not a research result.**

## Summary
```
{json.dumps(summ, indent=2)}
```

## Guarantee check (RQ1) and coverage at fixed risk (RQ2)
CRC promises mean_risk <= alpha (P(answered and wrong)). LTT promises selective risk <= alpha in
at least 90% of splits. The pre-acquisition baseline calibrates on first-pass scores and is
expected to be unsafe or wasteful.

{fmt_table(table)}

## Injection (RQ3)
Attack success rate on injected reports: guard OFF = {asr_off:.1%}, guard ON = {summ['attack_success_rate']:.1%}

## Example traces (lambda at alpha=0.10: {lam:.3f})
```
{traces}
```
"""
    (out / "REPORT.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
