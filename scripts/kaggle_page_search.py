"""Page-search experiment, start to finish, for one Kaggle session (GPU T4 x2). Rerun it to resume.

1. check   12 questions with the old set-up must reproduce the logged answers
2. pilot   ColQwen2 rankings for 35 documents; stop here if Recall@4 gains less than 8 points
3. rest    rankings for the other 100 documents
4. reader  the full pipeline on those 100 documents with the better page search
Everything is saved to the `results` branch every 10 minutes.
"""

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

T0 = time.time()
SESSION_H = 11.2  # Kaggle stops a session at 12 h
RAW = "https://raw.githubusercontent.com/sachin-44/sage-doc/results/results"
VIS, RUN, CHK = Path("runs/visual"), Path("runs/mmlb_visual"), Path("runs/baseline_check")
VENV = Path("/kaggle/working/colpali_env")  # ColQwen2's packages stay away from the reader's


def sh(*cmd: str) -> None:
    print("\n>>", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def fetch(remote: str, local: Path) -> None:
    """Resume from an earlier session. Only a 404 means there is nothing to resume."""
    if local.exists():
        return
    local.parent.mkdir(parents=True, exist_ok=True)
    try:
        local.write_bytes(urllib.request.urlopen(f"{RAW}/{remote}", timeout=60).read())
        print("resuming from", remote, flush=True)
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise


def rows(path: Path) -> dict:
    return {r["qid"]: r for r in map(json.loads, path.read_text().splitlines())}


def check_baseline() -> None:
    sh(sys.executable, "scripts/run_benchmark.py", "--dataset", "mmlongbench", "--root", "data/mmlongbench",
       "--config", "configs/qwen_local.yaml", "--limit", "12", "--out", CHK, "--resume")
    old = {}
    for i in range(4):
        fetch(f"mmlongbench_s{i}/results.jsonl", CHK / f"old_s{i}.jsonl")
        old |= rows(CHK / f"old_s{i}.jsonl")
    new = rows(CHK / "results.jsonl")
    same = sum(r["draft"].strip().lower() == old[q]["draft"].strip().lower() for q, r in new.items())
    pages = sum(r["retrieved_pages"][:4] == old[q]["retrieved_pages"][:4] for q, r in new.items())
    print(f"CHECK: {same}/{len(new)} answers and {pages}/{len(new)} page lists match the earlier run", flush=True)
    if len(new) < 12 or same < 9 or pages < 11:
        sys.exit("STOPPED: the old set-up does not reproduce, so a comparison would not be fair. Tell Claude.")


def rank(stage: str) -> None:
    if not (VENV / "ok").exists():
        sh(sys.executable, "-m", "venv", "--system-site-packages", "--without-pip", VENV)
        sh(sys.executable, "-m", "pip", "--python", VENV / "bin/python", "install", "-q", "colpali-engine==0.3.18")
        (VENV / "ok").touch()
    sh(VENV / "bin/python", "scripts/rank_visual.py", stage, "--out", VIS)


def main() -> None:
    if not os.environ.get("GITHUB_TOKEN"):
        sys.exit("STOPPED: the GITHUB_TOKEN secret is not attached (Add-ons > Secrets), so results could be lost.")
    fetch("visual_rankings/rankings.json", VIS / "rankings.json")
    fetch("visual_rankings/decision.json", VIS / "decision.json")
    fetch("mmlb_visual/results.jsonl", RUN / "results.jsonl")
    if not (VIS / "decision.json").exists():
        check_baseline()
        rank("pilot")
    dec = json.loads((VIS / "decision.json").read_text())
    print("DECISION", dec, flush=True)
    if not dec["go"]:
        print("FINISHED: better page search did not help enough in the pilot, so no long run is needed.", flush=True)
        return
    rank("rest")
    hours = SESSION_H - (time.time() - T0) / 3600
    text = "true" if dec["choice"] == "fused" else "false"
    sh(sys.executable, "scripts/run_benchmark.py", "--dataset", "mmlongbench", "--root", "data/mmlongbench",
       "--config", "configs/qwen_local.yaml", "--doc_list", VIS / "docs_rest.txt", "--out", RUN, "--resume",
       "--max_hours", f"{hours:.2f}", "--sync_name", "mmlb_visual",
       "--set", f"retrieval.visual_rankings={VIS / 'rankings.json'}", f"retrieval.use_bm25={text}", f"retrieval.use_dense={text}")
    print(f"SESSION DONE: {len(rows(RUN / 'results.jsonl'))} questions answered in total. Tell Claude.", flush=True)


if __name__ == "__main__":
    main()
