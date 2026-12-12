"""Optional output/input safety screen with Llama Guard 3, served behind any OpenAI-compatible
endpoint (e.g. vLLM, Together, OpenRouter). Llama Guard answers 'safe' or 'unsafe\\n<categories>'.

It screens for harmful content; it is NOT designed to tell evidence from embedded commands,
which is why SAGE-Doc adds the verifier-based injection flag.
"""

from __future__ import annotations

import os


class LlamaGuard:
    def __init__(self, model: str = "meta-llama/Llama-Guard-3-8B", api_base: str | None = None):
        from openai import OpenAI

        self.model = model
        self.client = OpenAI(base_url=api_base or os.environ.get("GUARD_API_BASE"),
                             api_key=os.environ.get("GUARD_API_KEY", "none"))

    def is_safe(self, user: str, assistant: str | None = None) -> tuple[bool, str]:
        msgs = [{"role": "user", "content": user}]
        if assistant is not None:
            msgs.append({"role": "assistant", "content": assistant})
        out = self.client.chat.completions.create(model=self.model, messages=msgs, max_tokens=20, temperature=0)
        verdict = (out.choices[0].message.content or "").strip()
        return verdict.lower().startswith("safe"), verdict
