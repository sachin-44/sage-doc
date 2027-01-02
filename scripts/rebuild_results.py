"""Rebuild every analysis result that needs no model call, from the saved records, in one command. CPU only.

    python scripts/rebuild_results.py --meta <LongDocURL_public_with_subtask_category.jsonl>

Runs the descriptive and exploratory scripts, then checks that each output file is byte-for-byte what the repository holds, and prints
a SHA-256 of each. The fixed tests (confirmatory_analysis, confirmatory_amendment, protocol_2_tests, agreement_test, judged_robustness) are not rerun:
each protocol allows one run. Their outputs are only hashed.
"""
import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = [
    (["scripts/build_profiles.py"], ["sagedoc/calibration/profiles/live_gemma.json", "sagedoc/calibration/profiles/live_qwen.json"]),
    (["scripts/build_comparison.py"], ["app/demo_data/comparison.json"]),
    (["scripts/evaluation_suite.py"], ["results/evaluation_suite.json"]),
    (["scripts/analysis_extra.py", "--meta", "{meta}"], ["results/analysis_extra.json"]),
]
FROZEN = ["results/confirmatory_unseen.json", "results/confirmatory_amendment.json", "results/protocol_2_first.json", "results/protocol_2_second.json", "results/judged_robustness.json",
          "results/human_check/result.json"]


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", required=True)
    a = ap.parse_args()
    bad = 0
    for cmd, outs in STEPS:
        before = {p: sha(p) for p in outs if (ROOT / p).exists()}
        subprocess.run([sys.executable, *[c.format(meta=a.meta) for c in cmd]], cwd=ROOT, check=True, capture_output=True)
        for p in outs:
            same = before.get(p) == sha(p)
            bad += not same
            print(f"{'same   ' if same else 'CHANGED'} {sha(p)} {p}")
    for p in FROZEN:
        print(f"frozen  {sha(p)} {p}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
