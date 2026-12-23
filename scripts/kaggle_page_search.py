"""Page-search experiment, start to finish, for one Kaggle session (GPU T4 x2). Rerun it to resume.

1. check   12 questions with the old set-up must reproduce the logged answers
2. pilot   page rankings for 35 documents: old text search, text search with OCR, and ColQwen2.
           Stop here if neither helps. ColQwen2 must beat OCR, not just the old set-up.
3. rest    rankings for the other 100 documents
4. ocr     the full pipeline with OCR text, only on documents that OCR changes (the others stay the same)
5. visual  the full pipeline on all 100 documents with ColQwen2, only if the pilot said so
Everything is saved to the `results` branch every 10 minutes.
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

T0 = time.time()
SESSION_H = 11.2  # Kaggle stops a session at 12 h
RAW = "https://raw.githubusercontent.com/sachin-44/sage-doc/results/results"
VIS, CHK = Path("runs/visual"), Path("runs/baseline_check")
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


def setup_ocr() -> None:
    if not shutil.which("tesseract"):
        sh("apt-get", "-qq", "update")
        sh("apt-get", "-qq", "install", "-y", "tesseract-ocr")
    sh(sys.executable, "-m", "pip", "install", "-q", "pytesseract")
    fetch("visual_rankings/ocr_text.json", VIS / "ocr_text.json")
    if (VIS / "ocr_text.json").exists():
        cache = Path("data/ocr_cache")
        cache.mkdir(parents=True, exist_ok=True)
        for stem, pages in json.loads((VIS / "ocr_text.json").read_text()).items():
            if not (cache / f"{stem}.json").exists():
                (cache / f"{stem}.json").write_text(json.dumps(pages))


def reader(arm: str, docs: Path, *settings: str) -> bool:
    """Run one arm; returns False if the session's time ran out first."""
    out = Path("runs") / arm
    fetch(f"{arm}/results.jsonl", out / "results.jsonl")
    hours = SESSION_H - (time.time() - T0) / 3600
    if hours < 0.2:
        return False
    sh(sys.executable, "scripts/run_benchmark.py", "--dataset", "mmlongbench", "--root", "data/mmlongbench",
       "--config", "configs/qwen_local.yaml", "--doc_list", docs, "--out", out, "--resume",
       "--max_hours", f"{hours:.2f}", "--sync_name", arm, "--set", "ingest.ocr=auto", *settings)
    print(f"{arm}: {len(rows(out / 'results.jsonl'))} questions answered in total", flush=True)
    return SESSION_H - (time.time() - T0) / 3600 > 0.2


def main() -> None:
    if not os.environ.get("GITHUB_TOKEN"):
        sys.exit("STOPPED: the GITHUB_TOKEN secret is not attached (Add-ons > Secrets), so results could be lost.")
    fetch("visual_rankings/rankings.json", VIS / "rankings.json")
    fetch("visual_rankings/decision.json", VIS / "decision.json")
    setup_ocr()
    if not (VIS / "decision.json").exists():
        check_baseline()
        rank("pilot")
    dec = json.loads((VIS / "decision.json").read_text())
    print("DECISION", dec, flush=True)
    if not dec["run_ocr"]:
        print("FINISHED: neither OCR nor ColQwen2 helped enough in the pilot, so no long run is needed.", flush=True)
        return
    rank("rest")
    done = reader("mmlb_ocr", VIS / "docs_ocr.txt")
    if done and dec["run_visual"]:
        text = "true" if dec["choice"] == "fused" else "false"
        done = reader("mmlb_visual", VIS / "docs_rest.txt", f"retrieval.visual_rankings={VIS / 'rankings.json'}",
                      f"retrieval.use_bm25={text}", f"retrieval.use_dense={text}")
    print("FINISHED: all runs are complete. Tell Claude." if done else
          "SESSION DONE: time is up. Click Run All again to continue.", flush=True)


if __name__ == "__main__":
    main()
