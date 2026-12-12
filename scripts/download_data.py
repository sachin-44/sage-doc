"""Download both benchmarks into data/. MMLongBench-Doc ~0.6 GB; LongDocURL PDFs ~2.6 GB (PNGs skipped)."""

import subprocess
from pathlib import Path

from huggingface_hub import snapshot_download

snapshot_download("yubo2333/MMLongBench-Doc", repo_type="dataset", local_dir="data/mmlongbench")
snapshot_download("dengchao/LongDocURL", repo_type="dataset", local_dir="data/longdocurl",
                  allow_patterns=["*.jsonl", "README.md", "pdf_files.tar.gz"])
tar = Path("data/longdocurl/pdf_files.tar.gz")
if tar.exists():
    subprocess.run(["tar", "-xzf", tar.name], cwd=tar.parent, check=True)
print("done")
