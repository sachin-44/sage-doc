"""RAGAS-style scores for the live Gemma system. The definitions follow RAGAS; its package is not used.

    python scripts/rag_scores.py search                                    # context precision and recall, no model calls
    python scripts/rag_scores.py claims --root data/longdocurl             # claim check on 100 answers, about 100 free calls, resumable
    python scripts/rag_scores.py report

search   precision@4: how high the pages with the evidence stand among the four pages read. Recall@4: the share of evidence pages read.
         Both use the benchmark's page labels.
claims   another model (Gemini Flash-Lite) sees the same four pages, splits the answer into claims and says for each whether the pages support it.
         Faithfulness = supported claims / all claims. The judge is an AI, not a person, and it can be wrong. It is not told the right answer.
Answer relevance is left out: it is made for long answers, and these are single words, numbers, names or lists.
"""
import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from protocol_2_tests import second_score  # noqa: E402
from second_system import evidence  # noqa: E402
from sagedoc.agent.loop import is_not_answerable  # noqa: E402

RECORDS, OUT = ROOT / "results/second_system/unseen_documents.jsonl", ROOT / "results/rag_scores"
JUDGE, SAMPLE, SECONDS_BETWEEN_CALLS = "gemini-3.1-flash-lite", 100, 4.3
PROMPT = """You check whether an answer is supported by the pages of a document. Judge only from these pages, not from what you know.
Question: {q}
Answer to check: {a}
Split the answer into its separate claims. A single value, name or title is one claim, read together with the question. In a list, every item is one claim. For each claim say whether the pages state it or directly imply it as an answer to the question.
Reply with JSON only: {{"claims": [{{"claim": "...", "supported": true}}]}}"""


def load(path):
    return [json.loads(x) for x in path.open()] if path.exists() else []


def precision_recall(read, relevant):
    """RAGAS context precision (mean of precision@k over the ranks that hold a relevant page) and recall."""
    hit = [p in relevant for p in read]
    at = [sum(hit[: k + 1]) / (k + 1) for k in range(len(hit)) if hit[k]]
    return (sum(at) / len(at) if at else 0.0), sum(hit) / len(relevant)


def search():
    rows = [r for r in load(RECORDS) if r["evidence_pages"]]
    v = np.array([precision_recall(r["pages"][:4], {p - 1 for p in r["evidence_pages"]}) for r in rows])  # labels count pages from 1
    return {"questions": len(rows), "context_precision_at_4": round(float(v[:, 0].mean()), 4), "context_recall_at_4": round(float(v[:, 1].mean()), 4),
            "at_least_one_evidence_page_read": round(float((v[:, 1] > 0).mean()), 4)}


def sample():
    rows = sorted((r for r in load(RECORDS) if not is_not_answerable(r["look1"]["draft"])), key=lambda r: r["qid"])
    return random.Random(26).sample(rows, SAMPLE)


def parse(raw):
    c = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))["claims"]
    out = [{"claim": str(x["claim"])[:300], "supported": x["supported"] is True} for x in c]
    if not out:
        raise ValueError("no claims")
    return out


def claims(root):
    from sagedoc.config import ModelConfig
    from sagedoc.eval.datasets import load_longdocurl
    from sagedoc.models.gemini import GeminiClient

    OUT.mkdir(parents=True, exist_ok=True)
    out, client, cache = OUT / "claims.jsonl", GeminiClient(ModelConfig(backend="gemini", model=JUDGE)), {}
    items, done = {x.qid: x for x in load_longdocurl(root)}, {r["qid"] for r in load(out)}
    for r in sample():
        if r["qid"] in done:
            continue
        _, one, _, _, _ = evidence(items[r["qid"]], cache)
        body = {"contents": [{"parts": [{"inlineData": {"mimeType": "image/jpeg", "data": i}} for i in one] + [{"text": PROMPT.format(q=r["question"], a=r["look1"]["draft"])}]}],
                "generationConfig": {"temperature": 0.0, "maxOutputTokens": 1500, "responseMimeType": "application/json"}}
        for attempt in range(4):
            time.sleep(SECONDS_BETWEEN_CALLS)
            try:
                raw = "".join(p.get("text", "") for p in client._post(f"models/{JUDGE}:generateContent", body, 1)["candidates"][0]["content"]["parts"])
                got = parse(raw)
                break
            except (AttributeError, KeyError, IndexError, TypeError, ValueError, OSError, RuntimeError) as e:
                if "PerDay" in str(e) or "per day" in str(e).lower():
                    print("daily limit reached; run again tomorrow", flush=True)
                    return
                print("retry", r["qid"], repr(e)[:150], flush=True)
        else:
            continue
        with out.open("a") as f:
            f.write(json.dumps({"qid": r["qid"], "doc_id": r["doc_id"], "answer": r["look1"]["draft"], "claims": got}) + "\n")
    print(len(load(out)), "of", SAMPLE, "checked", flush=True)


def faithfulness(checked, records, threshold):
    """Mean share of supported claims, for all answers and split by what the app would show and by the benchmark's label."""
    by = {r["qid"]: r["look1"] for r in records}
    f = np.array([np.mean([c["supported"] for c in r["claims"]]) for r in checked])
    show = np.array([second_score(by[r["qid"]]) >= threshold for r in checked])
    right = np.array([by[r["qid"]]["correct"] == 1 for r in checked])
    groups = {"all answers": np.ones(len(f), bool), "shown at 10%": show, "kept silent at 10%": ~show, "right by the benchmark": right, "wrong by the benchmark": ~right}
    return {k: {"answers": int(g.sum()), "faithfulness": round(float(f[g].mean()), 4) if g.any() else None,
                "every_claim_supported": round(float((f[g] == 1).mean()), 4) if g.any() else None} for k, g in groups.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["search", "claims", "report"])
    ap.add_argument("--root", type=Path, default=ROOT / "data/longdocurl")
    a = ap.parse_args()
    if a.step == "claims":
        return claims(a.root)
    out = {"search": search()}
    if a.step == "report":
        checked = load(OUT / "claims.jsonl")
        if len(checked) < SAMPLE:
            sys.exit(f"{len(checked)} of {SAMPLE} answers are checked, so nothing is reported.")
        lam = json.loads((ROOT / "sagedoc/calibration/profiles/live_gemma.json").read_text())["limits"]["0.10"]["threshold"]
        out |= {"judge": JUDGE, "claims": sum(len(r["claims"]) for r in checked), "faithfulness": faithfulness(checked, load(RECORDS), lam)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "scores.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
