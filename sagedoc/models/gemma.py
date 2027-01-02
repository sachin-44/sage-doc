"""Gemma 4 on the free Gemini API tier: page images in, three candidate answers with their stated chances out.

The prompt, the settings and the parsing are those of the frozen experiment script `scripts/second_system.py`, because its records
calibrate this reader (tests/test_live_system.py checks that they stay equal). Only the waiting differs: a live user gets a clear error
after `patience` seconds and is not left waiting for an hour.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections import deque

from PIL import Image

API = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"
PROMPT = """You see pages of a PDF document. Answer the question from these pages only.
Question: {q}
Give the shortest exact answer: a word, number, name, title, or a comma-separated list. If the pages do not contain the answer, write Not answerable.
Give your best answer, then your second and third best different answers. For each give the chance (0-100) that it is exactly right and complete. The three chances add up to at most 100. Be honest about doubt: the question may ask for more than one item, the page may be hard to read, or the right page may be missing. On such questions about half of all answers are wrong.
Reply with JSON only: {{"answers": [{{"answer": "...", "chance": 0}}, {{"answer": "...", "chance": 0}}, {{"answer": "...", "chance": 0}}]}}"""

# The same request without a document, for comparison (scripts/no_document_baseline.py uses the same words).
ALONE = """You get a question about a PDF document that you cannot see. Answer it from what you know.
Question: {q}
Give the shortest exact answer: a word, number, name, title, or a comma-separated list. If you do not know the answer, write Not answerable.
Give your best answer, then your second and third best different answers. For each give the chance (0-100) that it is exactly right and complete. The three chances add up to at most 100. Be honest about doubt: the question may ask for more than one item, and you cannot see the document.
Reply with JSON only: {{"answers": [{{"answer": "...", "chance": 0}}, {{"answer": "...", "chance": 0}}, {{"answer": "...", "chance": 0}}]}}"""


class ServiceBusy(RuntimeError):
    """The free service did not answer in time, or today's free quota is used up."""


class Limiter:
    """Keeps calls under the free limits: 30 requests and 16,000 input tokens a minute."""

    def __init__(self, rpm: int = 27, tpm: int = 15000):
        self.rpm, self.tpm, self.log, self.lock = rpm, tpm, deque(), threading.Lock()

    def refund(self, entry: tuple) -> None:
        """A call that the busy service turned away used no quota."""
        with self.lock:
            if entry in self.log:
                self.log.remove(entry)

    def wait(self, tokens: int, until: float) -> tuple:
        while True:
            with self.lock:
                now = time.time()
                while self.log and now - self.log[0][0] > 61:
                    self.log.popleft()
                if len(self.log) < self.rpm and sum(x[1] for x in self.log) + tokens <= self.tpm:
                    self.log.append((now, tokens))
                    return self.log[-1]
            if time.time() > until:
                raise ServiceBusy("The free limit of requests a minute is reached. Try again in a minute.")
            time.sleep(0.5)


def jpeg(img: Image.Image) -> str:
    b = io.BytesIO()
    img.convert("RGB").save(b, "JPEG", quality=85)
    return base64.b64encode(b.getvalue()).decode()


def parse(raw: str) -> list[dict]:
    """[{answer, chance}], best first. Raises ValueError if the reply cannot be read."""
    try:
        answers = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))["answers"]
        out = [{"answer": ", ".join(map(str, x["answer"])) if isinstance(x["answer"], list) else str(x["answer"]),
                "chance": float(x["chance"])} for x in answers]
        if not out:
            raise ValueError("no answers")
        return out
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as e:
        raise ValueError("unreadable reply") from e


class GemmaReader:
    def __init__(self, model: str, patience: float = 150):
        self.model, self.patience, self.limit, self.calls = model, patience, Limiter(), 0

    def answers(self, question: str, images: list[Image.Image], temperature: float = 0.0) -> list[dict]:
        """Best three answers. Without images the model is told that it cannot see the document. An empty list means that the model's reply could not be read three times."""
        body = {"contents": [{"parts": [{"inlineData": {"mimeType": "image/jpeg", "data": jpeg(i)}} for i in images]
                                       + [{"text": (PROMPT if images else ALONE).format(q=question)}]}],
                "generationConfig": {"temperature": temperature, "maxOutputTokens": 400, "thinkingConfig": {"thinkingLevel": "minimal"}}}
        data, until, bad, pause = json.dumps(body).encode(), time.time() + self.patience, 0, 0.5
        while bad < 3:
            entry = self.limit.wait(270 * len(images) + 350, until)
            try:
                raw = self._post(data, max(5.0, until - time.time()))
                self.calls += 1
                return parse(raw)
            except ValueError:
                bad += 1
            except urllib.error.HTTPError as e:
                msg = e.read().decode(errors="replace")
                if e.code == 429 and "PerDay" in msg:
                    raise ServiceBusy("Today's free quota for this model is used up.") from None
                if e.code not in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"The model service refused the request ({e.code}).") from None
                if e.code != 429:
                    self.limit.refund(entry)
                self._pause(10 if e.code == 429 else pause, until)
            except OSError:  # time-out or dropped connection
                self._pause(pause, until)
            pause = min(pause * 1.3, 3)  # at busy times about one call in eight gets through, and refusals come back at once
        return []

    @staticmethod
    def _pause(seconds: float, until: float) -> None:
        if time.time() + seconds > until:
            raise ServiceBusy("The free model service is overloaded right now. Try again in a few minutes.")
        time.sleep(seconds)

    def _post(self, data: bytes, timeout: float) -> str:
        req = urllib.request.Request(API.format(self.model), data, {
            "content-type": "application/json", "x-goog-api-key": os.environ.get("GEMINI_API_KEY", "set-by-proxy")})
        out = json.load(urllib.request.urlopen(req, timeout=min(timeout, 60)))
        parts = (out.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts if not p.get("thought"))
