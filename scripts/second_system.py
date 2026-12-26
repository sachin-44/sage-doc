"""A second system that shares no model with the first: Gemma 4 26B reads page images and states three candidate answers with their chances.

    python scripts/second_system.py --root data/longdocurl --docs <file with document ids> --out runs/gemma/results.jsonl [--hours 6]

Three recorded steps for every question, whatever the scores say, so that any stopping rule can be replayed offline:
  look 1    the four best pages by keyword search, one image each
  redraft   the same four pages, the same prompt, sampled at temperature 1      (control: no new evidence)
  look 2    those pages again together with the next two pages
Each step stores the answer, the stated chance and a few facts about how well the page text supports the answer. The score is the stated chance,
with ties broken by the page text (`protocol_2_tests.second_score`). There is no separate verifier: a check by the same model always said 100%.
Uses the free Gemini API tier only. Rerun the same command to resume.
"""
import argparse
import base64
import io
import json
import os
import random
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
from sagedoc.eval.datasets import load_longdocurl  # noqa: E402
from sagedoc.eval.metrics import is_correct  # noqa: E402
from sagedoc.retrieval.bm25 import tokenize  # noqa: E402

READER = "gemma-4-26b-a4b-it"  # 31B was tried first and was too slow on the free tier
API = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"
PDF_LOCK = threading.Lock()  # PDFium is not thread-safe

READ = """You see pages of a PDF document. Answer the question from these pages only.
Question: {q}
Give the shortest exact answer: a word, number, name, title, or a comma-separated list. If the pages do not contain the answer, write Not answerable.
Give your best answer, then your second and third best different answers. For each give the chance (0-100) that it is exactly right and complete. The three chances add up to at most 100. Be honest about doubt: the question may ask for more than one item, the page may be hard to read, or the right page may be missing. On such questions about half of all answers are wrong.
Reply with JSON only: {{"answers": [{{"answer": "...", "chance": 0}}, {{"answer": "...", "chance": 0}}, {{"answer": "...", "chance": 0}}]}}"""


class Limiter:
    """Free tier: 30 requests and 16,000 input tokens a minute for each model."""

    def __init__(self, rpm=27, tpm=15000):
        self.rpm, self.tpm, self.log, self.lock, self.turn = rpm, tpm, [], threading.Lock(), threading.Lock()

    def wait(self, tokens):
        with self.turn:  # one caller at a time, or small calls keep pushing large ones back
            self._wait(tokens)

    def _wait(self, tokens):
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


def flat(a):
    return ", ".join(map(str, a)) if isinstance(a, list) else str(a)


class QuotaGone(Exception):
    pass


def ask(model, images, text, temperature):
    """One call. Returns (list of {answer, chance}, raw text). Busy and rate errors are retried; bad JSON is retried twice."""
    body = {"contents": [{"parts": [{"inlineData": {"mimeType": "image/jpeg", "data": i}} for i in images] + [{"text": text}]}],
            "generationConfig": {"temperature": temperature, "maxOutputTokens": 400, "thinkingConfig": {"thinkingLevel": "minimal"}}}
    data, raw, bad = json.dumps(body).encode(), "", 0
    need = 270 * len(images) + 350
    for attempt in range(120):
        LIMIT[model].wait(need)
        req = urllib.request.Request(API.format(model), data, {"content-type": "application/json",
                                                               "x-goog-api-key": os.environ.get("GEMINI_API_KEY", "set-by-proxy")})
        t = time.time()
        try:
            out = json.load(urllib.request.urlopen(req, timeout=120))
            COUNT["seconds in good calls"] = round(COUNT.get("seconds in good calls", 0) + time.time() - t)
            COUNT[model, 200] = COUNT.get((model, 200), 0) + 1
            raw = "".join(p.get("text", "") for p in out["candidates"][0].get("content", {}).get("parts", []) if not p.get("thought"))
            m = re.search(r"\{.*\}", raw, re.S)
            j = [{"answer": flat(x["answer"]), "chance": float(x["chance"])} for x in json.loads(m.group(0))["answers"]]
            j[0]  # at least one answer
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
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):  # unreadable reply
            bad += 1
            if bad == 3:
                return [], raw
        except OSError:  # time-out or dropped connection
            COUNT[model, 0] = COUNT.get((model, 0), 0) + 1
    raise RuntimeError("the service stayed busy")


def jpeg(page, px):
    b = io.BytesIO()
    page.render(scale=px / max(page.get_size())).to_pil().convert("RGB").save(b, "JPEG", quality=85)
    return base64.b64encode(b.getvalue()).decode()


def evidence(item, cache):
    with PDF_LOCK:
        pdf = pdfium.PdfDocument(item.doc_path)
        pages = [p for p in item.meta["page_window"] if p < len(pdf)] or list(range(len(pdf)))
        key = (item.doc_id, tuple(pages))
        if key not in cache:
            words = [tokenize(pdf[p].get_textpage().get_text_range()) or ["<empty>"] for p in pages]
            cache[key] = BM25Okapi(words), dict(zip(pages, words))
        bm25, words = cache[key]
        s = bm25.get_scores(tokenize(item.question))
        top = [pages[i] for i in sorted(range(len(pages)), key=lambda i: (-s[i], i))[:6]]
        one = [jpeg(pdf[p], 1024) for p in top[:4]]
        two = one + [jpeg(pdf[p], 1024) for p in top[4:6]]
    return top, one, two, {p: words[p] for p in top}, sorted(map(float, s), reverse=True)[:6]


def support(a, question, words):
    """How well the text of the pages supports the answer. Pages without text support nothing."""
    t = tokenize(a)
    runs = [" " + " ".join(w) + " " for w in words]
    return {"on_page": int(bool(t) and any(" " + " ".join(t) + " " in r for r in runs)),
            "words_on_page": round(max((sum(x in set(w) for x in t) / len(t) for w in words), default=0) if t else 0, 3),
            "n_words": len(t), "n_items": a.count(",") + 1, "asks_list": int(bool(re.search(r"\b(list|names|which .*s|what are|enumerate)\b", question.lower())))}


def answer(images, item, temperature, words):
    j, raw = ask(READER, images, READ.format(q=item.question), temperature)
    a = j[0]["answer"] if j else "Not answerable"
    return {"draft": a, "said": j[0]["chance"] if j else 0.0, "others": [[x["answer"][:200], x["chance"]] for x in j[1:3]],
            **support(a, item.question, words), "correct": int(is_correct(a, item.answer)), "raw": "" if j else raw[:300]}


def run(item, cache):
    t = time.time()
    top, one, two, words, scores = evidence(item, cache)
    first, both = [words[p] for p in top[:4]], [words[p] for p in top]
    looks = {"look1": answer(one, item, 0.0, first), "redraft": answer(one, item, 1.0, first), "look2": answer(two, item, 0.0, both)}
    return {"qid": item.qid, "doc_id": item.doc_id, "question": item.question, "gold": item.answer, "pages": top, "search_scores": [round(x, 2) for x in scores],
            "evidence_pages": item.meta["evidence_pages"], "answer_format": item.meta["answer_format"], **looks, "seconds": round(time.time() - t, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--docs", type=Path, required=True, help="one document id a line, in the order to run")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hours", type=float, default=6)
    ap.add_argument("--limit", type=int, default=10**9, help="stop after this many questions (pilots)")
    ap.add_argument("--per_doc", type=int, default=10**9, help="questions per document, picked at random (pilots)")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    order = {d: i for i, d in enumerate(a.docs.read_text().split())}
    items = sorted((x for x in load_longdocurl(a.root) if x.doc_id in order), key=lambda x: (order[x.doc_id], x.qid))
    if a.per_doc < 10**9:
        by = {}
        for x in items:
            by.setdefault(x.doc_id, []).append(x)
        items = [x for v in by.values() for x in random.Random(v[0].doc_id).sample(v, min(a.per_doc, len(v)))]
    items = items[: a.limit]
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
