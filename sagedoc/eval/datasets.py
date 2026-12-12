"""Loaders for the two benchmarks. Each returns a list of QAItem.

Both datasets are on the Hugging Face Hub. Download once (on Kaggle/Colab or your laptop):
    python scripts/download_data.py   (needs network access to huggingface.co and its CDN hosts)

Field names below match the public releases as described in their papers/READMEs.
VERIFY them on first download (print one record) and adjust KEYS if they differ.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class QAItem:
    qid: str
    question: str
    answer: str
    doc_path: str
    doc_id: str  # used for document-level calibration/test splits
    meta: dict = field(default_factory=dict)


def _read_records(path: Path) -> list[dict]:
    if path.suffix == ".jsonl":
        return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    data = json.loads(path.read_text())
    return data if isinstance(data, list) else data.get("data", [])


def load_mmlongbench(root: str | Path, annotations: str = "data/train-00000-of-00001.parquet",
                     docs_dir: str = "documents") -> list[QAItem]:
    """MMLongBench-Doc: 1,091 questions over 135 PDFs (checked 12 Dec 2026; 244 are 'Not answerable').

    Fields: doc_id (PDF file name), doc_type, question, answer, evidence_pages ('[5]'),
    evidence_sources ("['Chart']"), answer_format (Str/Int/Float/List/None).
    """
    import ast

    import pandas as pd

    root = Path(root)
    df = pd.read_parquet(root / annotations)
    items = []
    for i, r in enumerate(df.to_dict("records")):
        meta = {"doc_type": r.get("doc_type"), "answer_format": r.get("answer_format")}
        for k in ("evidence_pages", "evidence_sources"):
            try:
                meta[k] = ast.literal_eval(r.get(k) or "[]")
            except (ValueError, SyntaxError):
                meta[k] = r.get(k)
        items.append(QAItem(qid=f"mmlb-{i}", question=r["question"], answer=str(r["answer"]),
                            doc_path=str(root / docs_dir / r["doc_id"]), doc_id=str(r["doc_id"]), meta=meta))
    return items


_BOX = re.compile(r"<box>\(([\d.]+),\s*([\d.]+),\s*([\d.]+),\s*([\d.]+)\)</box>,\s*page\s*(\d+)")
_IMG = re.compile(r"_(\d+)\.png$")


def load_longdocurl(root: str | Path, annotations: str = "LongDocURL_public_with_subtask_category.jsonl") -> list[QAItem]:
    """LongDocURL: 2,325 questions over 396 PDFs (Understanding 1,243 / Locating 695 / Reasoning 387).

    Format checked 12 Dec 2026. Page numbers in evidence_pages are 1-based; the `images` list
    (0-based) is the page window the benchmark authors fed to models, kept as meta['page_window']
    (0-based) so we can evaluate in the same setting. Evidence boxes in `detailed_evidences`
    are parsed into meta['evidence_boxes'] = [(page_1based, (x0, y0, x1, y1))] - these let us
    score how well the verifier LOCALISES evidence, not just whether the answer is right.
    """
    root = Path(root)
    pdfs = {p.stem: p for p in root.rglob("*.pdf")}
    items = []
    for i, r in enumerate(_read_records(root / annotations)):
        doc = str(r["doc_no"])
        ans = r.get("answer")
        ans = ", ".join(map(str, ans)) if isinstance(ans, list) else str(ans)
        window = sorted(int(m.group(1)) for x in r.get("images", []) if (m := _IMG.search(x)))
        boxes = [(int(m.group(5)), tuple(float(m.group(k)) for k in range(1, 5)))
                 for m in _BOX.finditer(r.get("detailed_evidences") or "")]
        items.append(QAItem(
            qid=str(r.get("question_id", f"ldu-{i}")), question=r["question"], answer=ans,
            doc_path=str(pdfs.get(doc, root / f"{doc}.pdf")), doc_id=doc,
            meta={"task_tag": r.get("task_tag"), "answer_format": r.get("answer_format"),
                  "evidence_pages": r.get("evidence_pages") or [], "evidence_sources": r.get("evidence_sources") or [],
                  "sub_task": r.get("subTask"), "page_window": window, "evidence_boxes": boxes,
                  "answer_raw": r.get("answer")},
        ))
    return items


def load_jsonl(path: str | Path) -> list[QAItem]:
    """Our own format (demo set, SAGE-Inject): one QAItem dict per line."""
    return [QAItem(**json.loads(l)) for l in Path(path).read_text().splitlines() if l.strip()]
