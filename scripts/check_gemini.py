"""Check the Gemini key works, list usable models, and test text, image and logprobs support."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageDraw  # noqa: E402

from sagedoc.agent.views import EvidenceView  # noqa: E402
from sagedoc.config import ModelConfig  # noqa: E402
from sagedoc.models.gemini import GeminiClient, GeminiReader, GeminiVerifier  # noqa: E402

model = sys.argv[1] if len(sys.argv) > 1 else "gemini-3.1-flash-lite"
c = GeminiClient(ModelConfig(backend="gemini", model=model))
names = c.list_models()
print("models with 'flash' in name:", [n for n in names if "flash" in n])
img = Image.new("RGB", (700, 300), "white")
ImageDraw.Draw(img).text((30, 60), "Revenue 2023: 41.2 USD million", fill="black")
v = EvidenceView("e1", "doc#p0", None, "image", 1.0, img, "")
cfg = ModelConfig(backend="gemini", model=model, score_mode="pyes")
print("reader:", GeminiReader(cfg).draft("What was revenue in 2023?", [v]))
ver = GeminiVerifier(cfg)
for claim in ["41.2 USD million", "52.7 USD million"]:
    out = ver.verify("What was revenue in 2023?", claim, [v])
    print(f"verifier {claim!r}: S={out.score:.3f} logprobs={'yes' if ver._logprobs_ok else 'no'}")
print("usage:", ver.c.usage)
