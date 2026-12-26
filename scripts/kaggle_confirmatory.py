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
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sagedoc.eval.sync import sync_once  # noqa: E402

EXPECTED = {"confirm_mmlb_ocr": 262, "confirm_ldu_unseen_s0": 447, "confirm_ldu_unseen_s1": 475, "confirm_ldu_unseen_s2": 365}
RAW = "https://raw.githubusercontent.com/sachin-44/sage-doc/results/results"


def resume(name: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for file in ("results.jsonl", "errors.jsonl", "run_info.json"):
        f = out / file
        if f.exists():
            continue
        try:
            f.write_bytes(urllib.request.urlopen(f"{RAW}/{name}/{file}", timeout=60).read())
            print(f"resuming {file} from the results branch", flush=True)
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


def run_info(out: Path) -> None:
    """Code commit, package versions and model revisions of this session, appended to run_info.json."""
    from importlib.metadata import version

    from huggingface_hub import model_info

    info = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip(),
            "packages": {p: version(p) for p in ("torch", "transformers", "accelerate", "bitsandbytes", "sentence-transformers", "qwen-vl-utils")},
            "models": {m: model_info(m).sha for m in ("Qwen/Qwen2.5-VL-7B-Instruct", "Qwen/Qwen2.5-VL-3B-Instruct", "BAAI/bge-m3")}}
    f = out / "run_info.json"
    old = json.loads(f.read_text()) if f.exists() else []
    f.write_text(json.dumps([*old, info], indent=1))


def main() -> None:
    name, cmd = command(*sys.argv[1:3]) if len(sys.argv) > 1 else command("")
    if not os.environ.get("GITHUB_TOKEN"):
        sys.exit("STOPPED: attach the GITHUB_TOKEN secret first (Add-ons > Secrets), or results could be lost.")
    if name == "confirm_mmlb_ocr" and not shutil.which("tesseract"):
        sys.exit("STOPPED: tesseract is missing. Run: apt-get install -y tesseract-ocr")
    out = Path("runs") / name
    resume(name, out)
    run_info(out)
    tok = os.environ["GITHUB_TOKEN"]
    sync_once(out, name, tok)  # fails here, before any GPU time is spent, if the token cannot write
    subprocess.run([sys.executable, *cmd], check=True)
    n = len({json.loads(line)["qid"] for line in open(out / "results.jsonl") if line.strip()})
    sync_once(out, name, tok)  # raises if the last upload failed
    print(f"SESSION DONE: {n} of {EXPECTED[name]} questions saved under {name}."
          + ("" if n >= EXPECTED[name] else " Not complete yet. Run this again to continue."), flush=True)


if __name__ == "__main__":
    main()
