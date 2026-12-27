"""Write the calibration profiles of the live systems from the saved, scored questions. CPU, under a minute.

    python scripts/build_profiles.py

The rule "look again only after a refusal" is replayed from the logs: the last look counts for questions whose first draft was a refusal,
the first look for all others. Nothing here is a test of a hypothesis; those are in scripts/protocol_2_tests.py.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from protocol_2_tests import second_score, whole_documents  # noqa: E402
from sagedoc.agent.loop import is_not_answerable  # noqa: E402
from sagedoc.calibration.profile import build, save  # noqa: E402
from sagedoc.config import load_config  # noqa: E402

DATA = {"benchmark": "LongDocURL", "pages_searched": 30, "labels": "rule-based matching, not checked by people"}


def lines(path):
    return [json.loads(x) for x in open(ROOT / path)]


def qwen():
    rows = [r for i in range(3) for r in lines(f"results/unseen/shard{i}.jsonl")]
    end = ["" if is_not_answerable(r["draft0"]) else "0" for r in rows]
    score = [0.0 if is_not_answerable(r["draft" + e]) else r["score" + e] or 0.0 for r, e in zip(rows, end)]
    return score, [r["correct" + e] for r, e in zip(rows, end)], [r["doc_id"] for r in rows], "results/unseen/shard0.jsonl to shard2.jsonl"


def gemma_rows():
    """All 1,266 Gemma questions from whole documents."""
    want = list(csv.DictReader(open(ROOT / "protocol/longdocurl_unseen_questions.csv")))
    rows = whole_documents(lines("results/second_system/unseen_documents.jsonl"), want, (ROOT / "protocol/second_system_docs.txt").read_text().split())
    rows += lines("results/agreement/new_documents.jsonl")  # the other 103 documents, from docs/PROTOCOL_3.md
    return rows


def gemma():
    rows = gemma_rows()
    look = [r["look2"] if is_not_answerable(r["look1"]["draft"]) else r["look1"] for r in rows]
    return [second_score(x) for x in look], [x["correct"] for x in look], [r["doc_id"] for r in rows], "results/second_system/unseen_documents.jsonl and results/agreement/new_documents.jsonl"


def main():
    for name, load in (("live_qwen", qwen), ("live_gemma", gemma)):
        score, correct, docs, source = load()
        p = build(name, load_config(ROOT / f"configs/{name}.yaml"), score, correct, docs, {**DATA, "records": source})
        print(save(p).relative_to(ROOT), f"{p.data['questions']} questions, {p.data['documents']} documents, accuracy {np.mean(correct):.3f}")
        for alpha, x in p.limits.items():
            print(f"  limit {alpha}: threshold {x['threshold']}, measured {x['risk']:.1%}, shown {x['shown']:.1%}, right {x['right']:.1%}, wrong {x['wrong']:.1%}")


if __name__ == "__main__":
    main()
