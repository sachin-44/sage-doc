# Design notes

Written in December 2026 while the system was built, moved here from the README. For current results and claims see
[the audit](AUDIT.md) and [the ledger](LEDGER.md); where the two differ, they win.

## 2. How it works, in plain words

```
 PDF ──► [1 Ingest] page images + text
           │
 question ─► [2 Hybrid retrieval] BM25 + bge-m3 + ColQwen2, fused with RRF ─► top-k pages
           │
           ▼
   ┌──► [3 Reader VLM] drafts an answer from the evidence
   │       │
   │    [4 Verifier VLM] score S = support of the weakest claim; flags pages that give orders
   │       │
   │    S high enough, or budget used? ── no ──► look again: zoom ▸ switch modality ▸ retrieve more
   │       │ yes                                          │
   └───────┼──────────────────────────────────────────────┘
           ▼
   [5 Calibrated decision]  answer if S ≥ λ̂, else abstain     (λ̂ from conformal risk control)
           ▲
   [Guard] runs around everything: pattern filter, verifier injection flag, spotlighting
```

| Stage | File | What it does, simply |
|---|---|---|
| 1 Ingest | `sagedoc/ingest/pdf.py` | Turns each PDF page into a picture and its text. Can crop and enlarge a region (the "zoom" tool). |
| 2 Retrieve | `sagedoc/retrieval/` | Three searchers vote on which pages matter: keywords (BM25), meaning (bge-m3), and page pictures (ColQwen2). Reciprocal Rank Fusion merges their lists. |
| 3 Read | `sagedoc/models/` | A vision-language model (VLM) writes a short draft answer from the pages. Hosted API by default, Qwen2.5-VL on a free GPU as backup. |
| 4 Verify | `sagedoc/verifier/`, `models/local_qwen.py` | A second model splits the draft into claims and scores how well the evidence supports each. The weakest claim is the answer's score S. It also says which evidence contains instructions aimed at the AI. |
| Look again | `sagedoc/agent/loop.py` | If S is low, try the next tool in a **fixed** order: zoom on the region the verifier pointed at, switch image↔text, then fetch more pages. Up to 3 steps. |
| 5 Decide | `sagedoc/calibration/conformal.py` | On a held-out calibration set, find the smallest threshold λ̂ that keeps the error rate ≤ α. At test time: answer only if S ≥ λ̂. |
| Guard | `sagedoc/guard/` | Removes instruction-like text, paints it over on the image, drops evidence the verifier flags, and wraps evidence in random "this is data" markers. Optional Llama Guard screen. |
| SAGE-Inject | `sagedoc/inject/build.py` | Builds the new test set: real benchmark pages with attack text drawn in (4 attack types × text+image or image-only × font size × contrast × position). |
| Evaluate | `sagedoc/eval/` | Benchmark loaders, answer matching, attack success, and the paper's tables (guarantee check, coverage, baselines). |
| Serve | `sagedoc/api.py`, `app/gradio_app.py`, `Dockerfile` | REST API with metrics, a demo UI that draws the cited region, a container. |

## 3. The parts you will be asked about in your defence

**Why conformal risk control, and what exactly does it guarantee?**
Define the loss for one question as 1 if the system *answers and is wrong*, else 0. Raising λ can
only make the system answer less, so this loss can only go down as λ goes up (it is *monotone*).
For any such loss, conformal risk control (Angelopoulos et al., ICLR 2024) picks

    λ̂ = smallest λ such that  n/(n+1) · (average loss on calibration at λ) + 1/(n+1) ≤ α

and proves that on a new question the expected loss is ≤ α. No assumption about the model is
needed, only that calibration and test questions are *exchangeable* (drawn the same way). The
`+1/(n+1)` term is the price of a finite calibration set: with n = 20 documents you cannot ask
for α below 1/21 ≈ 0.048, and the code returns "always abstain" if you try.

**Two flavours, both implemented.** `crc` bounds *P(answered and wrong)* on average. `ltt`
(Learn-then-Test) bounds the error *among answered questions*, with probability 1 − δ over the
calibration draw. LTT is what users usually mean by "error rate"; CRC gives more coverage.
Report both.

**Why calibrate after the look-again loop?** Look-again changes the evidence, so it changes the
score. If λ is calibrated on first-pass scores and then applied after zooming, the scores at test
time no longer come from the same distribution as calibration, and the guarantee can fail. BCEA
showed this for single images. We keep it as a sanity check, not as a finding.

**Why a fixed look-again order and a fixed `stop_score`?** If the loop's behaviour depended on λ
or on labels, the score would depend on λ and the monotone-loss proof would break. A fixed,
label-free policy keeps the proof valid. A learned policy is a stretch goal.

**Why split by document, and why "group" CRC?** Questions from the same PDF are related (same
layout, same difficulty). If they appeared in both calibration and test, results would look
better than they are. We split by document, and treat each document as one unit whose loss is
the average over its questions. That loss is still between 0 and 1 and still monotone, so CRC
still applies, and exchangeability is now a fair assumption. Published work already treats
documents this way, so it is not a contribution of ours.

**Why P(Yes) scores instead of asking the model for a number?** Models asked to "rate 0 to 1"
give a few round numbers (0.8, 0.9). Conformal thresholds then jump in big steps and coverage
suffers. Reading P("Yes") from the logits gives a smooth score. The local Qwen verifier does this;
for hosted APIs that return logprobs, add the same trick.

**How is injection defended?** Three layers you can switch off one at a time (ablation):
pattern filter (cheap, text only), verifier flag (a VLM looks at the pixels, so it also catches
image-only attacks the text layer never sees), spotlighting (evidence wrapped in random markers
and declared to be data). The research question (RQ3) is whether the verifier flag cuts attack
success without hurting clean accuracy.

**What does the mock prove?** Only that the plumbing is correct: retrieval, tools, guard,
calibration and metrics connect and behave sensibly. It is not evidence for the method.

## 4. GenAI engineer skills covered

| Job skill (from the proposal's posting survey) | Where it lives in this repo |
|---|---|
| RAG: hybrid retrieval, reranking, vector search | `retrieval/bm25.py`, `dense.py` (bge-m3), `visual.py` (ColQwen2 late interaction), `fusion.py` (RRF) |
| Agents and tool use | `agent/loop.py` (zoom, switch modality, retrieve more, answer/abstain under a budget), `agent/graph.py` (LangGraph version) |
| Multimodal models | page-image retrieval, region crops, `models/openai_compat.py` (hosted VLM), `models/local_qwen.py` (Qwen2.5-VL) |
| Fine-tuning (LoRA / QLoRA) | `training/make_verifier_data.py`, `training/train_qlora_verifier.py` (4-bit NF4, rank 16, loss on the Yes/No token) |
| Evaluation and statistics | `calibration/conformal.py` (CRC, LTT, Clopper-Pearson, AURC), `eval/report.py` (100-split validity, baselines), `eval/metrics.py` |
| Guardrails and security | `guard/injection.py`, `guard/llama_guard.py`, `inject/build.py` (SAGE-Inject red-team set) |
| Structured outputs | pydantic config, JSON verifier output with fail-closed parsing (`verifier/parse.py`) |
| Deployment / LLMOps | `api.py` (FastAPI + Prometheus-style `/metrics`), `Dockerfile`, `docker-compose.yml` (API + MLflow), `tracing.py` (JSONL + Langfuse), MLflow logging |
| CI/CD with eval gates | `.github/workflows/ci.yml` + `scripts/ci_gate.py`: build fails if the guarantee or the injection defence regresses |
| Cost and latency | per-call token and time accounting in the API client; p50/p95 latency in every report |

