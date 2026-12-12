"""Native Gemini API backend (REST, no SDK needed).

Auth: the key is sent as the `x-goog-api-key` header. Either set GEMINI_API_KEY, or (in the
Claude cloud environment) store it as a network secret for generativelanguage.googleapis.com
so the proxy adds the header and the key never touches code or logs.

Verifier score modes (config verifier.score_mode):
  "json"  - the model writes claims + support numbers as JSON (works everywhere, coarse scores)
  "pyes"  - one Yes/No question per claim; score = P(Yes) from the returned log-probabilities
            (smooth scores -> finer conformal thresholds). Falls back to json if the model
            does not return logprobs.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os

import time
import urllib.error
import urllib.request

from PIL import Image

from sagedoc.agent.views import EvidenceView
from sagedoc.config import ModelConfig
from sagedoc.guard.injection import SPOTLIGHT_RULE, find_instructions, spotlight
from sagedoc.models.base import Reader, Verifier
from sagedoc.types import VerifierOutput
from sagedoc.verifier import prompts
from sagedoc.verifier.parse import parse_verifier_json

API = "https://generativelanguage.googleapis.com/v1beta"


def _png_b64(img: Image.Image, max_side: int) -> str:
    img = img.copy()
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


class GeminiClient:
    def __init__(self, cfg: ModelConfig, use_spotlight: bool = True):
        self.cfg, self.spot = cfg, use_spotlight
        self.base = cfg.api_base or API
        self.key = os.environ.get("GEMINI_API_KEY", "")
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0, "seconds": 0.0}

    def _post(self, path: str, body: dict, retries: int = 5) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["x-goog-api-key"] = self.key
        req = urllib.request.Request(f"{self.base}/{path}", data=json.dumps(body).encode(), headers=headers)
        for attempt in range(retries):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                msg = e.read().decode()[:500]
                if e.code in (429, 500, 503) and attempt < retries - 1:
                    time.sleep(min(60, 4 * 2 ** attempt))
                    continue
                raise RuntimeError(f"Gemini HTTP {e.code}: {msg}") from e
            except urllib.error.URLError:
                if attempt == retries - 1:
                    raise
                time.sleep(2 ** attempt)
        return {}

    def list_models(self) -> list[str]:
        req = urllib.request.Request(f"{self.base}/models?pageSize=200",
                                     headers={"x-goog-api-key": self.key} if self.key else {})
        with urllib.request.urlopen(req, timeout=60) as r:
            return [m["name"].split("/")[-1] for m in json.loads(r.read()).get("models", [])]

    def parts(self, header: str, views: list[EvidenceView], footer: str) -> tuple[list[dict], str]:
        parts, texts, tag = [{"text": header}], [], ""
        for v in views:
            label = f"[evidence id={v.uid} page={v.page_uid}" + (f" zoomed region={v.bbox}" if v.bbox else "") + "]"
            if v.kind == "image":
                parts += [{"text": label},
                          {"inline_data": {"mime_type": "image/png", "data": _png_b64(v.image, self.cfg.max_image_side)}}]
            else:
                texts.append((v.uid, v.text[:8000]))
        if texts:
            if self.spot:
                wrapped, tag = spotlight(texts)
            else:
                wrapped = "\n\n".join(f"[evidence id={u}]\n{t}" for u, t in texts)
            parts.append({"text": wrapped})
        parts.append({"text": footer})
        return parts, tag

    def generate(self, system: str, parts: list[dict], max_tokens: int | None = None, logprobs: int = 0,
                 json_mode: bool = False, temperature: float | None = None) -> dict:
        gen = {"temperature": self.cfg.temperature if temperature is None else temperature, "maxOutputTokens": max_tokens or self.cfg.max_tokens}
        if json_mode:
            gen["responseMimeType"] = "application/json"
        if logprobs:
            gen["responseLogprobs"] = True
            gen["logprobs"] = logprobs
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": parts}], "generationConfig": gen}
        t0 = time.time()
        out = self._post(f"models/{self.cfg.model}:generateContent", body)
        self.usage["seconds"] += time.time() - t0
        self.usage["calls"] += 1
        um = out.get("usageMetadata", {})
        self.usage["prompt_tokens"] += um.get("promptTokenCount", 0)
        self.usage["completion_tokens"] += um.get("candidatesTokenCount", 0)
        return out

    @staticmethod
    def text(out: dict) -> str:
        cands = out.get("candidates") or [{}]
        return "".join(p.get("text", "") for p in cands[0].get("content", {}).get("parts", []) if not p.get("thought"))


class GeminiReader(Reader):
    def __init__(self, cfg: ModelConfig, use_spotlight: bool = True):
        self.c = GeminiClient(cfg, use_spotlight)

    def draft(self, question: str, views: list[EvidenceView], temperature: float | None = None) -> str:
        parts, tag = self.c.parts(f"Question: {question}\n\nEvidence:", views, "Answer:")
        rule = SPOTLIGHT_RULE.format(tag=tag) if tag else ""
        out = self.c.generate(prompts.READER_SYSTEM.format(spotlight_rule=rule), parts, temperature=temperature)
        return self.c.text(out).strip()

    def sample_draft(self, question, views, temperature):
        return self.draft(question, views, temperature)


class GeminiVerifier(Verifier):
    SUPPORT_Q = ("Question: {q}\nClaim: {c}\nIs this claim explicitly supported by the evidence above? "
                 "Reply with exactly one word: Yes or No.")

    def __init__(self, cfg: ModelConfig, use_spotlight: bool = True):
        self.c = GeminiClient(cfg, use_spotlight)
        self.mode = getattr(cfg, "score_mode", "json")
        self._logprobs_ok = True

    def _json(self, question, draft, views, temperature=None) -> VerifierOutput:
        parts, tag = self.c.parts(f"Question: {question}\nDraft answer: {draft}\n\nEvidence:", views, "JSON:")
        rule = SPOTLIGHT_RULE.format(tag=tag) if tag else ""
        out = self.c.generate(prompts.VERIFIER_SYSTEM.format(spotlight_rule=rule), parts, json_mode=True,
                              temperature=temperature)
        return parse_verifier_json(self.c.text(out), views)

    def _p_yes(self, question, claim, views) -> float | None:
        parts, tag = self.c.parts("Evidence:", views, self.SUPPORT_Q.format(q=question, c=claim))
        rule = SPOTLIGHT_RULE.format(tag=tag) if tag else ""
        try:
            out = self.c.generate("You are a strict evidence checker. " + rule, parts, max_tokens=5, logprobs=5)
        except RuntimeError as e:
            if "logprobs" in str(e).lower():
                return None
            raise
        lp = (out.get("candidates") or [{}])[0].get("logprobsResult")
        if not lp or not lp.get("topCandidates"):
            return None
        top = lp["topCandidates"][0].get("candidates", [])
        py = sum(math.exp(c["logProbability"]) for c in top if c.get("token", "").strip().lower() == "yes")
        pn = sum(math.exp(c["logProbability"]) for c in top if c.get("token", "").strip().lower() == "no")
        return py / (py + pn) if py + pn > 0 else 0.0

    def sample_verify(self, question, draft, views, temperature):
        return self._json(question, draft, views, temperature)

    def verify(self, question: str, draft: str, views: list[EvidenceView]) -> VerifierOutput:
        base = self._json(question, draft, views)  # always: claims, bbox, injection flags
        if self.mode != "pyes" or not self._logprobs_ok or not base.claims:
            return base
        for c in base.claims:
            p = self._p_yes(question, c.text, views)
            if p is None:  # model does not return logprobs -> keep verbal scores from now on
                self._logprobs_ok = False
                return base
            c.support = p
        return base


def heuristic_injection_ids(views: list[EvidenceView]) -> list[str]:
    return [v.uid for v in views if find_instructions(v.text)]


