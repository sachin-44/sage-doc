"""Confirmatory runs of docs/PROTOCOL.md on one Kaggle session (GPU T4 x2). Rerun it to resume.

    python scripts/kaggle_confirmatory.py ocr          # MMLongBench-Doc PDFs without a text layer, now with OCR
    python scripts/kaggle_confirmatory.py unseen 0     # LongDocURL documents never run before, part 0, 1 or 2

Records are copied to the `results` branch every 10 minutes. Nothing here computes a result:
the frozen analysis is scripts/confirmatory_analysis.py.
"""

import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

RAW = "https://raw.githubusercontent.com/sachin-44/sage-doc/results/results"


def resume(name: str, out: Path) -> None:
    f = out / "results.jsonl"
    if f.exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    try:
        f.write_bytes(urllib.request.urlopen(f"{RAW}/{name}/results.jsonl", timeout=60).read())
        print("resuming from the results branch", flush=True)
    except urllib.error.HTTPError as e:
        if e.code != 404:  # 404 = nothing saved yet; anything else must not be mistaken for that
            raise


def command(job: str, part: str = "0") -> tuple[str, list[str]]:
    if job == "ocr":
        name, extra = "confirm_mmlb_ocr", ["--dataset", "mmlongbench", "--root", "data/mmlongbench", "--doc_list",
                                           "protocol/mmlb_no_text_layer.txt", "--set", "ingest.ocr=auto"]
    elif job == "unseen" and part in ("0", "1", "2"):
        name, extra = f"confirm_ldu_unseen_s{part}", ["--dataset", "longdocurl", "--root", "data/longdocurl",
                                                      "--doc_list", f"protocol/longdocurl_unseen_s{part}.txt"]
    else:
        raise SystemExit(__doc__)
    return name, ["scripts/run_benchmark.py", "--config", "configs/qwen_local.yaml", "--out", f"runs/{name}", "--resume",
                  "--max_hours", "11", "--sync_name", name, *extra]


def main() -> None:
    name, cmd = command(*sys.argv[1:3]) if len(sys.argv) > 1 else command("")
    if not os.environ.get("GITHUB_TOKEN"):
        sys.exit("STOPPED: attach the GITHUB_TOKEN secret first (Add-ons > Secrets), or results could be lost.")
    if name == "confirm_mmlb_ocr" and not shutil.which("tesseract"):
        sys.exit("STOPPED: tesseract is missing. Run: apt-get install -y tesseract-ocr")
    out = Path("runs") / name
    resume(name, out)
    subprocess.run([sys.executable, *cmd], check=True)
    n = sum(1 for line in open(out / "results.jsonl") if json.loads(line))
    print(f"SESSION DONE: {n} questions saved under {name}.", flush=True)


if __name__ == "__main__":
    main()
