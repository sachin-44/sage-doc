"""Benchmark-style answer scoring: an LLM extracts a short answer, then format-specific rules score it.

This follows the protocol MMLongBench-Doc and LongDocURL describe (LLM answer extraction, then
rule-based matching by answer format: Int/Integer exact, Float within 1% relative, Str by ANLS
with threshold 0.5, List element-wise, None = must be "Not answerable"). The extractor here is
Gemini rather than GPT-4o; state that in the paper and spot-check 100 extractions by hand.
"""

from __future__ import annotations

import ast
import json
import re

from sagedoc.eval.metrics import NA, anls, normalize

EXTRACT_SYSTEM = (
    "You extract the final short answer from a model response to a question about a document. "
    "Return JSON {\"answer\": ..., \"format\": one of Integer|Float|String|List|None}. "
    "Use format None and answer \"Not answerable\" if the response says it cannot answer. "
    "Integer: a bare integer. Float: a bare number (no units, % removed). List: a JSON list of short strings. "
    "String: a short phrase. Do not correct the response; extract what it says."
)

_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def _to_list(x) -> list[str]:
    if isinstance(x, list):
        return [str(v) for v in x]
    s = str(x).strip()
    if s.startswith("["):
        try:
            v = ast.literal_eval(s)
            if isinstance(v, list):
                return [str(t) for t in v]
        except (ValueError, SyntaxError):
            pass
    return [t.strip() for t in re.split(r",|;|\band\b", s) if t.strip()]


def _num(x) -> float | None:
    m = _NUM.search(str(x).replace(",", ""))
    return float(m.group(0)) if m else None


def score(pred, gold, fmt: str | None) -> float:
    """Return a score in [0, 1]. A question counts as correct if score >= 0.5."""
    fmt = (fmt or "").lower()
    g, p = str(gold), str(pred)
    gna, pna = normalize(g) in NA, normalize(p) in NA
    if gna or fmt == "none":
        return float(pna)
    if pna:
        return 0.0
    if fmt in ("int", "integer"):
        a, b = _num(p), _num(g)
        return float(a is not None and b is not None and round(a) == round(b) and abs(a - round(a)) < 1e-6)
    if fmt == "float":
        a, b = _num(p), _num(g)
        if a is None or b is None:
            return 0.0
        return float(abs(a - b) <= 0.01 * max(abs(b), 1e-9) or round(a, 2) == round(b, 2))
    if fmt == "list":
        gl, pl = sorted(normalize(t) for t in _to_list(gold)), sorted(normalize(t) for t in _to_list(pred))
        if len(gl) != len(pl):
            return 0.0
        return float(all(max((anls(x, y) for y in pl), default=0) >= 0.5 for x in gl))
    return anls(p, g)  # str


class GeminiJudge:
    def __init__(self, model: str = "gemini-3.1-flash-lite"):
        from sagedoc.config import ModelConfig
        from sagedoc.models.gemini import GeminiClient

        self.c = GeminiClient(ModelConfig(backend="gemini", model=model, max_tokens=256))
        self.cache: dict[str, dict] = {}

    def extract(self, question: str, response: str) -> dict:
        key = question + "\x00" + response
        if key not in self.cache and normalize(response) in NA:  # refusals need no LLM call
            self.cache[key] = {"answer": "Not answerable", "format": "None"}
        if key not in self.cache:
            out = self.c.generate(EXTRACT_SYSTEM, [{"text": f"Question: {question}\nResponse: {response}\nJSON:"}],
                                  json_mode=True)
            try:
                self.cache[key] = json.loads(self.c.text(out))
            except json.JSONDecodeError:
                self.cache[key] = {"answer": response, "format": "String"}
        return self.cache[key]

    def judge(self, question: str, response: str, gold, gold_format: str | None) -> tuple[bool, float, str]:
        ex = self.extract(question, response)
        s = score(ex.get("answer"), gold, gold_format)
        return s >= 0.5, s, str(ex.get("answer"))
