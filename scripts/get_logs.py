"""Download the benchmark logs and join the judged labels, in the layout the analysis scripts expect.

    python scripts/get_logs.py logs

Logs come from the `results` branch of the public repository. Judged labels are in results/labels/.
"""
import csv
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = "https://raw.githubusercontent.com/sachin-44/sage-doc/results/results"
RUNS = [*(f"mmlongbench_s{i}" for i in range(4)), *(f"longdocurl_s{i}" for i in range(3)), "sage_inject_text", "confirm_mmlb_ocr"]


def labels(name):
    return {r["qid"]: r for r in csv.DictReader(open(ROOT / f"results/labels/{name}.csv"))}


def judged(rows, lab):
    return [r | {"correct_rule": r["correct"], "correct0_rule": r["correct0"], "correct": int(lab[r["qid"]]["correct"]),
                 "correct0": int(lab[r["qid"]]["correct0"])} for r in rows if r["qid"] in lab]


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rows = {}
    for run in RUNS:
        text = urllib.request.urlopen(f"{RAW}/{run}/results.jsonl", timeout=60).read().decode()
        (out / f"{run}.jsonl").write_text(text)
        rows[run] = list(({(r["qid"], r.get("guard"), r.get("attacked")): r for r in map(json.loads, filter(None, text.split("\n")))}).values())
    for name, prefix in (("mmlongbench_judged", "mmlongbench_s"), ("longdocurl_judged", "longdocurl_s")):
        got = judged([r for k in RUNS if k.startswith(prefix) for r in rows[k]], labels(name))
        if len(got) != len(labels(name)):
            sys.exit(f"{name}: {len(got)} questions matched, expected {len(labels(name))}")
        (out / (name + "_all.jsonl")).write_text("".join(json.dumps(r) + "\n" for r in got))
        print(name, len(got))


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "logs"))
