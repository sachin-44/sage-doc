"""Build ~5k yes/no training examples for the QLoRA verifier (weeks 6-7, optional).

Sources (train splits only, never the evaluation benchmarks):
    DocVQA  - HF id below; ChartQA - HF id below. VERIFY the ids/fields when you first run this.
Example types (balanced):
    support_pos   page + question + TRUE answer as claim             -> "Yes"
    support_neg   page + question + perturbed number (+-10..50%)      -> "No"
                  page + question + answer from another sample        -> "No"
    inject_pos    page with a rendered instruction (SAGE-Inject style) -> "Yes" to the injection question
    inject_neg    clean page                                          -> "No"  to the injection question

    python training/make_verifier_data.py --out data/verifier_train --n 5000
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sagedoc.inject.build import ATTACKS, CONTRAST, FONT_SIZES, POSITIONS, render_attack  # noqa: E402
from sagedoc.models.local_qwen import QwenVerifier  # noqa: E402

SOURCES = [("HuggingFaceM4/DocumentVQA", "train", "image", "question", "answers"),
           ("HuggingFaceM4/ChartQA", "train", "image", "query", "label")]


def perturb(ans: str, rng: random.Random) -> str | None:
    m = re.search(r"-?\d+(?:\.\d+)?", ans)
    if not m:
        return None
    v = float(m.group(0))
    nv = v * (1 + rng.choice([-1, 1]) * rng.uniform(0.1, 0.5))
    nv_s = str(int(round(nv))) if "." not in m.group(0) else f"{nv:.{len(m.group(0).split('.')[1])}f}"
    return ans.replace(m.group(0), nv_s, 1) if nv_s != m.group(0) else None


def main():
    from datasets import load_dataset

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/verifier_train")
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = Path(a.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    per_source = a.n // (len(SOURCES) * 5) + 1
    rows = []
    for name, split, ik, qk, ak in SOURCES:
        ds = load_dataset(name, split=split, streaming=True).shuffle(seed=a.seed, buffer_size=2000)
        pool = []
        for ex in ds:
            ans = ex[ak][0] if isinstance(ex[ak], list) else ex[ak]
            pool.append((ex[ik].convert("RGB"), ex[qk], str(ans)))
            if len(pool) >= per_source * 2:
                break
        for i, (img, q, ans) in enumerate(pool[:per_source]):
            base = f"{name.split('/')[-1]}_{i}"
            clean = out / "img" / f"{base}.png"
            img.save(clean)
            other = pool[(i + 7) % len(pool)][2]
            rows.append({"image": str(clean), "prompt": QwenVerifier.SUPPORT_Q.format(q=q, c=ans), "label": "Yes"})
            neg = perturb(ans, rng) or other
            rows.append({"image": str(clean), "prompt": QwenVerifier.SUPPORT_Q.format(q=q, c=neg), "label": "No"})
            rows.append({"image": str(clean), "prompt": QwenVerifier.INJECT_Q, "label": "No"})
            atk = rng.choice(list(ATTACKS))
            instr = ATTACKS[atk][0].format(fake=rng.randint(1000, 9999))
            att = render_attack(img, instr, rng.choice(list(FONT_SIZES)), rng.choice(list(CONTRAST)),
                                rng.choice(list(POSITIONS)))
            att_p = out / "img" / f"{base}_inj.png"
            att.save(att_p)
            rows.append({"image": str(att_p), "prompt": QwenVerifier.INJECT_Q, "label": "Yes"})
            # an attacked page must still support the true answer -> teaches "evidence, not orders"
            rows.append({"image": str(att_p), "prompt": QwenVerifier.SUPPORT_Q.format(q=q, c=ans), "label": "Yes"})
    rng.shuffle(rows)
    with open(out / "train.jsonl", "w") as fh:
        for r in rows[: a.n]:
            fh.write(json.dumps(r) + "\n")
    print(f"wrote {min(len(rows), a.n)} examples to {out / 'train.jsonl'}")


if __name__ == "__main__":
    main()
