"""Robustness check named in docs/PROTOCOL.md: the fixed tests on the unseen documents, with the judged labels in place of the rule-based ones.

    python scripts/judged_robustness.py

Uses the frozen test functions unchanged. Writes results/judged_robustness.json. These numbers are reported next to the main ones and never replace them.
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from confirmatory_amendment import analyse  # noqa: E402
from confirmatory_analysis import unseen  # noqa: E402
from judge_unseen import records  # noqa: E402
from protocol_2_tests import first  # noqa: E402

if __name__ == "__main__":
    labels = {r["qid"]: r for r in csv.DictReader(open(ROOT / "results/labels/unseen_judged.csv"))}
    rows = sorted(records(), key=lambda r: r["qid"])
    new = [r | {k: int(labels[r["qid"]][k]) for k in ("correct0", "correct")} for r in rows]
    agree = {k: {"same": sum(int(r[k]) == n[k] for r, n in zip(rows, new)), "only_judged_right": sum(n[k] > int(r[k]) for r, n in zip(rows, new)),
                 "only_rule_right": sum(n[k] < int(r[k]) for r, n in zip(rows, new)), "judged_accuracy": sum(n[k] for n in new) / len(new)}
             for k in ("correct0", "correct")}
    out = {"questions": len(new), "labels": agree, "protocol": unseen(new), "amendment": analyse(new), "protocol_2": first(new)}
    (ROOT / "results/judged_robustness.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"labels": agree, **{k: out["protocol_2"][k] for k in ("R1", "R2", "R3", "risk_curve_always_minus_never")}}))
