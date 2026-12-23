"""Copy a run's output files to GitHub every few minutes (interactive Kaggle sessions lose
/kaggle/working when they end, and background commits were stuck in Kaggle's queue in Dec 2026).

Uses the GitHub REST contents API with a token in $GITHUB_TOKEN (contents: read/write on this repo).
Files go to branch `results` under results/<run_name>/. No git checkout needed.
"""

from __future__ import annotations

import base64
import os
import threading
import time
from pathlib import Path

REPO = os.environ.get("SAGEDOC_REPO", "sachin-44/sage-doc")
BRANCH = "results"
API = "https://api.github.com"


def _h(tok: str) -> dict:
    return {"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json"}


def _ensure_branch(tok: str) -> None:
    import requests

    r = requests.get(f"{API}/repos/{REPO}/branches/{BRANCH}", headers=_h(tok), timeout=30)
    if r.status_code == 200:
        return
    main = requests.get(f"{API}/repos/{REPO}/git/ref/heads/main", headers=_h(tok), timeout=30).json()
    requests.post(f"{API}/repos/{REPO}/git/refs", headers=_h(tok), timeout=30,
                  json={"ref": f"refs/heads/{BRANCH}", "sha": main["object"]["sha"]}).raise_for_status()


def push_file(tok: str, local: Path, remote: str) -> None:
    import requests

    url = f"{API}/repos/{REPO}/contents/{remote}"
    cur = requests.get(url, headers=_h(tok), params={"ref": BRANCH}, timeout=30)
    body = {"message": f"results: {remote}", "branch": BRANCH,
            "content": base64.b64encode(local.read_bytes()).decode()}
    if cur.status_code == 200:
        body["sha"] = cur.json()["sha"]
    requests.put(url, headers=_h(tok), json=body, timeout=120).raise_for_status()


def sync_once(out_dir: Path, run_name: str, tok: str, names=("results.jsonl", "errors.jsonl", "run_info.json")) -> int:
    n = 0
    for name in names:
        p = out_dir / name
        if p.exists() and p.stat().st_size:
            push_file(tok, p, f"results/{run_name}/{name}")
            n += 1
    return n


class Syncer:
    """Background thread: push every `every_min` minutes and once more on stop()."""

    def __init__(self, out_dir: str | Path, run_name: str, every_min: float = 10.0):
        self.out, self.name, self.every = Path(out_dir), run_name, every_min * 60
        self.tok = os.environ.get("GITHUB_TOKEN", "")
        self._stop = threading.Event()
        self._t = None

    def _push(self) -> bool:
        try:
            n = sync_once(self.out, self.name, self.tok)
            print(f"[sync] pushed {n} file(s) to {REPO}@{BRANCH}/results/{self.name}", flush=True)
            return True
        except Exception as e:  # noqa: BLE001 - never kill the run over a failed upload
            print(f"[sync] failed (check the token has Contents: Read and write on {REPO}): {e!r}"[:300], flush=True)
            return False

    def start(self) -> "Syncer":
        if not self.tok:
            print("[sync] no GITHUB_TOKEN; results stay in", self.out, flush=True)
            return self
        try:
            _ensure_branch(self.tok)
        except Exception as e:  # noqa: BLE001 - keep trying every cycle (e.g. token permissions fixed later)
            print(f"[sync] cannot create branch {BRANCH} ({e!r}); will still try to push every cycle"[:300], flush=True)

        def loop():
            while not self._stop.wait(self.every):
                self._push()

        self._t = threading.Thread(target=loop, daemon=True)
        self._t.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self.tok:
            self._push()
