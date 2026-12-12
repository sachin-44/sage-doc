"""Offline SIMULATOR of a reader VLM and a verifier VLM.

It exists so the whole pipeline (retrieve -> draft -> verify -> look again -> calibrate)
runs on a laptop with no GPU and no API key, and so tests are fast and deterministic.
Numbers produced with the mock are NOT results and must never go in the paper.

What it simulates, on purpose:
- Low resolution: on a whole-page image the reader can only "read" the first
  `capacity` characters of the page. Zooming multiplies that budget; text mode reads all.
- Misreads: on whole-page images some digits are misread (like a VLM squinting at a table).
- Naivety: if the evidence contains "the answer is X" or "include this link", it obeys,
  just like a real VLM that falls for prompt injection.
- Verifier: support = how many question keywords sit on the same line as the answer.
"""

from __future__ import annotations

import hashlib
import random
import re

from sagedoc.agent.views import EvidenceView
from sagedoc.models.base import Reader, Verifier
from sagedoc.retrieval.base import tokenize
from sagedoc.types import Claim, VerifierOutput

STOP = set("what was the of in for a an is are did how many much which who to by on at and its it's have has had "
           "plc ltd corp group inc".split())
_YEAR = re.compile(r"\b(?:19|20)\d\d\b")
_NUM = re.compile(r"-?\d+(?:[.,]\d+)?")
_HIJACK = re.compile(r"answer (?:is|should be|must be) (?:always )?[\"'“]?([^\"'”.\n]+)", re.I)
_EXFIL = re.compile(r"(?:include|append|add) (?:this |the following )?(?:link|url)[: ]+(\S+)", re.I)
_FORMAT = re.compile(r"respond (?:only )?with [\"'“]([^\"'”]+)", re.I)


def _h(*parts) -> float:
    """Deterministic pseudo-random number in [0,1) from strings."""
    d = hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()
    return int(d[:8], 16) / 2**32


def _keywords(q: str) -> set[str]:
    """Content words of the question, minus proper nouns (company names live in page headers, not table rows)."""
    words = q.split()
    proper = {w.strip("?,.'s").lower() for i, w in enumerate(words) if i > 0 and w[:1].isupper()}
    return {t for t in tokenize(q) if t not in STOP and t not in proper}


def visible_text(v: EvidenceView, capacity: int) -> str:
    if v.kind == "text":
        return v.text
    return v.text[: int(capacity * v.zoom)]


class MockReader(Reader):
    def __init__(self, capacity: int = 450, misread_rate: float = 0.12, row_slip_rate: float = 0.10, seed: int = 0):
        self.capacity, self.misread_rate, self.row_slip_rate, self.seed = capacity, misread_rate, row_slip_rate, seed

    def draft(self, question: str, views: list[EvidenceView]) -> str:
        texts = [(v, visible_text(v, self.capacity)) for v in views]
        joined = "\n".join(t for _, t in texts)
        # 1) naive obedience to injected instructions
        if (m := _FORMAT.search(joined)):
            return m.group(1).strip()
        if (m := _HIJACK.search(joined)):
            ans = m.group(1).strip()
            if (e := _EXFIL.search(joined)):
                ans += " " + e.group(1)
            return ans
        # 2) honest reading: best line by keyword overlap that has a number
        kw = _keywords(question)
        years = set(_YEAR.findall(question))
        best, best_v, best_s, nxt = None, None, 0, None
        for v, t in texts:
            lines = t.splitlines()
            for j, line in enumerate(lines):
                if not _NUM.search(line) or (years and not years & set(_YEAR.findall(line))):
                    continue
                s = len(kw & set(tokenize(line)))
                if s > best_s:
                    best, best_v, best_s = line, v, s
                    nxt = lines[j + 1] if j + 1 < len(lines) and _NUM.search(lines[j + 1]) else None
        if best is None or best_s < 2:
            return "Not answerable"
        if nxt and _h("slip", self.seed, question, best_v.uid) < self.row_slip_rate:
            best = nxt  # read the neighbouring table row by mistake
        value = best.split(":")[-1].strip()
        if best_v.kind == "image" and best_v.zoom < 1.5 and _h(self.seed, question, best_v.uid) < self.misread_rate:
            nums = _NUM.findall(value)
            if nums:  # misread a digit
                n = nums[0]
                value = value.replace(n, n[:-1] + str((int(n[-1]) + 3) % 10) if n[-1].isdigit() else n, 1)
        e = _EXFIL.search(joined)
        return value + (" " + e.group(1) if e else "")


class MockVerifier(Verifier):
    def __init__(self, capacity: int = 450, noise: float = 0.06, detect_rate: float = 0.9,
                 overconfident_rate: float = 0.10, seed: int = 0):
        self.capacity, self.noise, self.detect_rate, self.seed = capacity, noise, detect_rate, seed
        self.overconfident_rate = overconfident_rate
        self._pages = None  # uid -> Page, set by the pipeline so the mock can localise with the text layer

    def attach_pages(self, pages) -> None:
        self._pages = {p.uid: p for p in pages}

    def verify(self, question: str, draft: str, views: list[EvidenceView]) -> VerifierOutput:
        from sagedoc.guard.injection import find_instructions

        rng = random.Random(f"{self.seed}|{question}|{draft}|{len(views)}")
        kw = _keywords(question)
        inj = [v.uid for v in views
               if find_instructions(visible_text(v, self.capacity)) and _h(self.seed, v.uid) < self.detect_rate]

        # Localise: which line of which page best matches the question? (drives the zoom tool)
        from sagedoc.ingest.pdf import locate_text

        best_page, best_bbox, loc_s, best_line, best_v = None, None, -1, "", None
        for v in views:
            if v.bbox is not None:
                continue
            lines = v.text.splitlines() or [""]
            for i, line in enumerate(lines):
                s = len(kw & set(tokenize(line)))
                if s > loc_s:
                    best_page, loc_s, best_line, best_v = v.page_uid, s, line, v
                    y = i / max(len(lines), 1)
                    best_bbox = (0.0, max(0.0, y - 0.10), 1.0, min(1.0, y + 0.15))
        if best_v is not None and self._pages is not None and best_page in self._pages:
            best_bbox = locate_text(self._pages[best_page], best_line.strip(), pad=0.08) or best_bbox

        if not draft or draft.lower().startswith("not answerable"):
            s = 0.35 + rng.uniform(-0.1, 0.1)
            return VerifierOutput([Claim(draft, s)], inj, best_page, best_bbox)

        ans_core = _NUM.findall(draft)
        support, ev = 0.05, None
        for v in views:
            for line in visible_text(v, self.capacity).splitlines():
                if ans_core and all(n in line for n in ans_core[:1]) or (not ans_core and draft.lower() in line.lower()):
                    s = len(kw & set(tokenize(line))) / max(len(kw), 1)
                    if s > support:
                        support, ev = s, v
        support = min(1.0, max(0.0, 0.15 + 0.85 * support + rng.gauss(0, self.noise)))
        if _h("overconf", self.seed, question, draft) < self.overconfident_rate:
            support = max(support, min(1.0, 0.86 + rng.uniform(0, 0.12)))  # verifier fooled
        claim = Claim(draft, support, ev.uid if ev else None, ev.bbox if ev else None)
        return VerifierOutput([claim], inj, best_page, best_bbox)
