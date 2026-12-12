"""Reader and verifier backed by any OpenAI-compatible chat API that accepts images.

Works with Google Gemini's OpenAI-compatible endpoint, OpenRouter, Together, or a vLLM
server running Qwen2.5-VL. Set SAGE_API_BASE and SAGE_API_KEY (see .env.example).
"""

from __future__ import annotations

import base64
import io
import os
import time

from PIL import Image

from sagedoc.agent.views import EvidenceView
from sagedoc.config import ModelConfig
from sagedoc.guard.injection import SPOTLIGHT_RULE, spotlight
from sagedoc.models.base import Reader, Verifier
from sagedoc.types import VerifierOutput
from sagedoc.verifier import prompts
from sagedoc.verifier.parse import parse_verifier_json


def _b64(img: Image.Image, max_side: int) -> str:
    img = img.copy()
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class _Client:
    def __init__(self, cfg: ModelConfig, use_spotlight: bool = True):
        from openai import OpenAI

        self.cfg = cfg
        self.spot = use_spotlight
        self.client = OpenAI(base_url=cfg.api_base or os.environ.get("SAGE_API_BASE"),
                             api_key=os.environ.get("SAGE_API_KEY", "none"))
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0, "seconds": 0.0}

    def content(self, header: str, views: list[EvidenceView], footer: str) -> tuple[list[dict], str]:
        """Interleave text and images. Returns (content parts, spotlight tag)."""
        tag = ""
        parts: list[dict] = [{"type": "text", "text": header}]
        text_blocks = []
        for v in views:
            label = f"[evidence id={v.uid} page={v.page_uid}" + (f" zoomed region={v.bbox}" if v.bbox else "") + "]"
            if v.kind == "image":
                parts.append({"type": "text", "text": label})
                parts.append({"type": "image_url", "image_url": {"url": _b64(v.image, self.cfg.max_image_side)}})
            else:
                text_blocks.append((v.uid, v.text[:6000]))
        if text_blocks:
            if self.spot:
                wrapped, tag = spotlight(text_blocks)
            else:
                wrapped = "\n\n".join(f"[evidence id={u}]\n{t}" for u, t in text_blocks)
            parts.append({"type": "text", "text": wrapped})
        parts.append({"type": "text", "text": footer})
        return parts, tag

    def chat(self, system: str, parts: list[dict], retries: int = 3) -> str:
        for attempt in range(retries):
            try:
                t0 = time.time()
                r = self.client.chat.completions.create(
                    model=self.cfg.model, temperature=self.cfg.temperature, max_tokens=self.cfg.max_tokens,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": parts}],
                )
                self.usage["seconds"] += time.time() - t0
                self.usage["calls"] += 1
                if r.usage:
                    self.usage["prompt_tokens"] += r.usage.prompt_tokens or 0
                    self.usage["completion_tokens"] += r.usage.completion_tokens or 0
                return r.choices[0].message.content or ""
            except Exception:  # noqa: BLE001 - network errors, rate limits
                if attempt == retries - 1:
                    raise
                time.sleep(2 ** attempt)
        return ""


class OpenAIReader(Reader):
    def __init__(self, cfg: ModelConfig, use_spotlight: bool = True):
        self.c = _Client(cfg, use_spotlight)

    def draft(self, question: str, views: list[EvidenceView]) -> str:
        parts, tag = self.c.content(f"Question: {question}\n\nEvidence:", views, "Answer:")
        rule = SPOTLIGHT_RULE.format(tag=tag) if tag else ""
        return self.c.chat(prompts.READER_SYSTEM.format(spotlight_rule=rule), parts).strip()


class OpenAIVerifier(Verifier):
    def __init__(self, cfg: ModelConfig, use_spotlight: bool = True):
        self.c = _Client(cfg, use_spotlight)

    def verify(self, question: str, draft: str, views: list[EvidenceView]) -> VerifierOutput:
        parts, tag = self.c.content(f"Question: {question}\nDraft answer: {draft}\n\nEvidence:", views, "JSON:")
        rule = SPOTLIGHT_RULE.format(tag=tag) if tag else ""
        raw = self.c.chat(prompts.VERIFIER_SYSTEM.format(spotlight_rule=rule), parts)
        return parse_verifier_json(raw, views)
