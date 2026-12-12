# Zero-cost plan (decided 12 Dec 2026)

The project must cost nothing. Everything runs on free resources:

| Resource | Free allowance | Used for |
|---|---|---|
| Kaggle GPU (T4 x2) | 30 h / week | **Main reader + verifier**: Qwen2.5-VL-7B (reader) + Qwen2.5-VL-3B (verifier); ColQwen2 + bge-m3 page rankings; optional QLoRA |
| Gemini 3.1 Flash-Lite free tier | 500 requests / day | Small extras only: judge cross-check on 100 answers, a 50-question "API model" comparison row |
| This cloud container (CPU) | free | BM25, calibration, analysis, tables, tests, demo |

## What changed and why the novelty still holds

- **Main model is open (Qwen2.5-VL), not an API.** This makes the method stronger, not weaker: the local
  verifier gives smooth P(Yes) scores from logits, which is what conformal thresholds need. It also makes
  the work fully reproducible (a publication plus).
- **Sizes fitted to ~100 GPU-hours** (about 3.5 weeks of Kaggle quota):

| Run | Questions | GPU hours (est.) |
|---|---|---|
| MMLongBench-Doc, full | 1,091 | ~36 (4 shards) |
| LongDocURL, seeded 160-document subset | ~950 | ~30 (3 shards) |
| SAGE-Inject | 300 | ~10 |
| Page rankings (ColQwen2 + bge-m3) | all | ~3 |
| QLoRA verifier (optional) | 5k examples | ~4 |

- **Ablations cost no extra GPU time** where possible: each run logs first-pass and final drafts and
  scores, so "no look-again", "pre-acquisition calibration" and every calibration variant (CRC, LTT,
  group vs question level, all alpha values, 100 random splits) are computed offline from the same run.
  Per-tool ablations (no zoom / no switch / no retrieve-more) run on a 300-question subset.
- **All novelty claims are unchanged**: post-loop conformal guarantee for multi-page visual document RAG,
  document-level calibration, SAGE-Inject with image-only vs text+image channels, and the verifier
  injection flag. A LongDocURL subset is standard practice when it is seeded and reported.
- **Gemini is optional.** It appears only as a small comparison row. The 50-question Gate 1 run with
  Gemini (40.8% accuracy, LLM-judged) is kept as a pilot result.
