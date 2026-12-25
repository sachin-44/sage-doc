"""A second system that shares no model with the first: Gemma 4 26B reads page images and, in a separate call, checks the answer.

    python scripts/second_system.py --root data/longdocurl --docs <file with document ids> --out runs/gemma/results.jsonl [--hours 6]

Three recorded steps for every question, whatever the scores say, so that any stopping rule can be replayed offline:
  look 1    the four best pages by keyword search, one image each            -> answer, check
  redraft   the same four pages, the same prompt, sampled again              -> answer   (control: no new evidence)
  look 2    those pages again, cut in two halves at twice the resolution,
            plus the next two pages                                          -> answer, check
A refusal is not checked: it is never shown.
Uses the free Gemini API tier only. Rerun the same command to resume.
"""
import argparse
import base64
import io
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pypdfium2 as pdfium
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sagedoc.agent.loop import is_not_answerable as refused  # noqa: E402
from sagedoc.eval.datasets import load_longdocurl  # noqa: E402
from sagedoc.eval.metrics import is_correct  # noqa: E402
from sagedoc.retrieval.bm25 import tokenize  # noqa: E402

READER = CHECKER = "gemma-4-26b-a4b-it"  # 31B was tried first and was too slow on the free tier
API = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"
PDF_LOCK = threading.Lock()  # PDFium is not thread-safe

READ = """You see pages of a PDF document. Answer the question from these pages only.
Question: {q}
Give the shortest exact answer: a word, number, name, title, or a comma-separated list. If the pages do not contain the answer, write Not answerable.
Reply with JSON only: {{"answer": "...", "confidence": <0-100, the chance that the answer is exactly right>}}"""
CHECK = """You see pages of a PDF document. Another system answered a question about it. About half of its answers are wrong.
Question: {q}
Proposed answer: {a}
Look for the evidence yourself. Is the proposed answer complete and exactly right?
Reply with JSON only: {{"evidence": "<at most 20 words that you read on the page, or none>", "probability": <0-100, the chance that the answer is exactly right>}}"""


class Limiter:
    """Free tier: 30 requests and 16,000 input tokens a minute for each model."""

    def __init__(self, rpm=27, tpm=15000):
        self.rpm, self.tpm, self.log, self.lock = rpm, tpm, [], threading.Lock()

    def wait(self, tokens):
        while True:
            with self.lock:
                now = time.time()
                self.log = [x for x in self.log if now - x[0] < 61]
                if len(self.log) < self.rpm and sum(x[1] for x in self.log) + tokens <= self.tpm:
                    self.log.append((now, tokens))
                    return
            time.sleep(0.5)

    def refund(self, tokens):
        """A call the busy service turned away used no quota."""
        with self.lock:
            k = next((i for i in range(len(self.log) - 1, -1, -1) if self.log[i][1] == tokens), None)
            if k is not None:
                del self.log[k]


LIMIT = {READER: Limiter()}
COUNT = {}


class QuotaGone(Exception):
    pass


def ask(model, images, text, temperature, field):
    """One call. Returns (parsed JSON, raw text). Busy and rate errors are retried; bad JSON is retried twice."""
    body = {"contents": [{"parts": [{"inlineData": {"mimeType": "image/jpeg", "data": i}} for i in images] + [{"text": text}]}],
            "generationConfig": {"temperature": temperature, "maxOutputTokens": 400, "thinkingConfig": {"thinkingLevel": "minimal"}}}
    data, raw, bad = json.dumps(body).encode(), "", 0
    need = 270 * len(images) + 200
    for attempt in range(120):
        LIMIT[model].wait(need)
        req = urllib.request.Request(API.format(model), data, {"content-type": "application/json",
                                                               "x-goog-api-key": os.environ.get("GEMINI_API_KEY", "set-by-proxy")})
        try:
            out = json.load(urllib.request.urlopen(req, timeout=120))
            COUNT[model, 200] = COUNT.get((model, 200), 0) + 1
            raw = "".join(p.get("text", "") for p in out["candidates"][0].get("content", {}).get("parts", []) if not p.get("thought"))
            m = re.search(r"\{.*\}", raw, re.S)
            j = json.loads(m.group(0))
            float(j[field])
            return j, raw
        except urllib.error.HTTPError as e:
            msg = e.read().decode()
            COUNT[model, e.code] = COUNT.get((model, e.code), 0) + 1
            if e.code == 429 and "PerDay" in msg:
                raise QuotaGone(msg[:600]) from None
            if e.code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"{e.code} {msg[:300]}") from None
            if e.code != 429:
                LIMIT[model].refund(need)
            time.sleep(min(1 + attempt / 2, 10) if e.code != 429 else min(5 + attempt, 20))
        except (AttributeError, KeyError, TypeError, ValueError):  # unreadable reply
            bad += 1
            if bad == 3:
                return {}, raw
        except OSError:  # time-out or dropped connection
            COUNT[model, 0] = COUNT.get((model, 0), 0) + 1
    raise RuntimeError("the service stayed busy")


def jpeg(page, px, half=None):
    im = page.render(scale=px / max(page.get_size())).to_pil().convert("RGB")
    if half is not None:
        w, h = im.size
        im = im.crop((0, 0, w, int(h * .53)) if half == 0 else (0, int(h * .47), w, h)) if h >= w else im.crop(
            (0, 0, int(w * .53), h) if half == 0 else (int(w * .47), 0, w, h))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=85)
    return base64.b64encode(b.getvalue()).decode()


def evidence(item, cache):
    with PDF_LOCK:
        pdf = pdfium.PdfDocument(item.doc_path)
        pages = [p for p in item.meta["page_window"] if p < len(pdf)] or list(range(len(pdf)))
        key = (item.doc_id, tuple(pages))
        if key not in cache:
            cache[key] = BM25Okapi([tokenize(pdf[p].get_textpage().get_text_range()) or ["<empty>"] for p in pages])
        s = cache[key].get_scores(tokenize(item.question))
        top = [pages[i] for i in sorted(range(len(pages)), key=lambda i: (-s[i], i))[:6]]
        one = [jpeg(pdf[p], 1024) for p in top[:4]]
        two = [jpeg(pdf[p], 2048, h) for p in top[:4] for h in (0, 1)] + [jpeg(pdf[p], 1024) for p in top[4:6]]
    return top, one, two


def answer(images, item, temperature, check=True):
    j, raw = ask(READER, images, READ.format(q=item.question), temperature, "confidence")
    a = j.get("answer", "Not answerable")
    a = ", ".join(map(str, a)) if isinstance(a, list) else str(a)
    c = ask(CHECKER, images, CHECK.format(q=item.question, a=a), 0.0, "probability")[0] if check and not refused(a) else {}
    return {"draft": a, "said": float(j.get("confidence", 0)), "checked": float(c.get("probability", 0)), "seen": str(c.get("evidence", ""))[:200],
            "correct": int(is_correct(a, item.answer)), "raw": "" if j else raw[:300]}


def run(item, cache):
    t = time.time()
    top, one, two = evidence(item, cache)
    looks = {"look1": answer(one, item, 0.0), "redraft": answer(one, item, 1.0, check=False), "look2": answer(two, item, 0.0)}
    return {"qid": item.qid, "doc_id": item.doc_id, "question": item.question, "gold": item.answer, "pages": top,
            "evidence_pages": item.meta["evidence_pages"], "answer_format": item.meta["answer_format"], **looks, "seconds": round(time.time() - t, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--docs", type=Path, required=True, help="one document id a line, in the order to run")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hours", type=float, default=6)
    ap.add_argument("--limit", type=int, default=10**9, help="stop after this many questions (pilots)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    order = {d: i for i, d in enumerate(a.docs.read_text().split())}
    items = sorted((x for x in load_longdocurl(a.root) if x.doc_id in order), key=lambda x: (order[x.doc_id], x.qid))[: a.limit]
    done = {json.loads(x)["qid"] for x in a.out.open()} if a.out.exists() else set()
    todo, end, cache, lock, stop = [x for x in items if x.qid not in done], time.time() + 3600 * a.hours, {}, threading.Lock(), []

    def work(item):
        if stop or time.time() > end:
            return
        try:
            r = run(item, cache)
        except QuotaGone as e:
            stop.append(str(e))
            return
        except RuntimeError as e:
            print("failed, will be retried on the next run:", item.qid, e, flush=True)
            return
        with lock, a.out.open("a") as f:
            f.write(json.dumps(r) + "\n")
            done.add(item.qid)

    def status():
        while not stop:
            time.sleep(60)
            print(time.strftime("%H:%M"), f"{len(done)}/{len(items)} saved, calls {COUNT}", flush=True)  # counts only, never accuracy

    threading.Thread(target=status, daemon=True).start()
    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(work, todo))
    print(f"SAVED {len(done)} of {len(items)}", COUNT, *stop, flush=True)


if __name__ == "__main__":
    main()
