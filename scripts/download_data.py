"""Download both benchmarks into data/. MMLongBench-Doc ~0.6 GB; LongDocURL PDFs ~2.6 GB (PNGs skipped).

Usage: python scripts/download_data.py [mmlongbench|longdocurl|all]

Some MMLongBench-Doc files have wrong size metadata on the Hub (e.g. mi_phone.pdf), which makes
huggingface_hub abort; those files are fetched straight from the resolve URL instead.
"""

import fnmatch
import subprocess
import sys
from pathlib import Path

import requests
from huggingface_hub import hf_hub_download, list_repo_files


def robust_download(repo: str, local_dir: str, allow: list[str] | None = None) -> None:
    files = list_repo_files(repo, repo_type="dataset")
    if allow:
        files = [f for f in files if any(fnmatch.fnmatch(f, a) for a in allow)]
    for f in files:
        dst = Path(local_dir) / f
        if dst.exists() and dst.stat().st_size > 0:
            continue
        try:
            hf_hub_download(repo, f, repo_type="dataset", local_dir=local_dir)
        except Exception as e:  # noqa: BLE001 - size-mismatch / xet errors
            print("fallback download:", f, type(e).__name__, str(e)[:120])
            dst.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/datasets/{repo}/resolve/main/{f}"
            with requests.get(url, stream=True, timeout=600) as r:
                r.raise_for_status()
                with open(dst, "wb") as fh:
                    fh.writelines(r.iter_content(1 << 20))


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("mmlongbench", "all"):
        robust_download("yubo2333/MMLongBench-Doc", "data/mmlongbench")
    if which in ("longdocurl", "all"):
        robust_download("dengchao/LongDocURL", "data/longdocurl",
                        allow=["*.jsonl", "README.md", "pdf_files.tar.gz"])
        tar = Path("data/longdocurl/pdf_files.tar.gz")
        if tar.exists():
            subprocess.run(["tar", "-xzf", tar.name], cwd=tar.parent, check=True)
    print("done")
