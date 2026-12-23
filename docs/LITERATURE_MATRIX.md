# Closest published work (searched 23 December 2026)

Method: web search on 12 queries covering conformal and selective prediction for language models, adaptive
stopping, agentic and cost-aware retrieval, long-document question answering, page retrieval and OCR.
Prompt injection was not searched again; `LITERATURE_UPDATE.md` (12 December) covers it. "Read" means the paper's page was opened in this pass and the row was filled from a
model-made summary of it. Those rows must be checked against the PDF by a person before the paper is
submitted. "Known" means a standard reference cited from general knowledge.

## Work that takes away a claim we used to make

| Paper | What it already does | What this means for SAGE-Doc |
|---|---|---|
| Xu et al., *Look Again Before You Abstain* (BCEA), [arXiv 2606.16667](https://arxiv.org/abs/2606.16667), 2026. Read | Calibrates after evidence acquisition, on single images (COCO, POPE). High-probability guarantee per claim. Shows that calibrating before acquisition breaks the limit. | "Calibrate after the loop" is **not ours**. |
| Opoku & Banahene, *ToolChain-CRC*, [2606.18467](https://arxiv.org/abs/2606.18467), 2026. Read | Conformal risk control on complete agent runs, with drift handling. | The whole run as the calibration unit is not ours. |
| Hegazy, Jordan & Dieuleveut, *Valid Stopping in Adaptive Generator-Verifier Loops*, [2610.06432](https://arxiv.org/abs/2610.06432), 2026. Read | Valid false-discovery control for any stopping time in generate-and-verify loops, including an envelope over rounds. | A stopping-rule-proof guarantee is not ours. |
| Guo et al., *Whose Risk Is It?* (SeRC), [2612.03821](https://arxiv.org/abs/2612.03821), 2026. Read | Risk of the first accepted answer over repeated attempts. One certificate covers every stopping time. Shows that risk grows with retries. | The effect of retries on a per-question guarantee is known for rephrased text questions. |
| Kotte, *When Can Risk Control Certify LLM Outputs?*, [2606.29054](https://arxiv.org/abs/2606.29054), 2026. Read | Abstention floor from base accuracy and risk target, and a split of the excess into shape, information and ordering terms. | The coverage ceiling (accuracy + α) is a special case. We use it and cite it. |
| Gurram, *Valid Per-Field Selective Risk Control for Document Extraction*, [2608.14639](https://arxiv.org/abs/2608.14639), 2026. Read | Shows document clustering breaks field-level guarantees (design effect 1.8 to 2.5) and gives a document-level tier. | Documents as the calibration unit are not new either. |

## Close neighbours that leave room

| Paper | Problem and data | Guarantee | Reported result | What it leaves open |
|---|---|---|---|---|
| Rehman & Yeh, [2610.34872](https://arxiv.org/abs/2610.34872), 2026. Read | Conformal factuality after agentic text retrieval; HotpotQA, NQ, TriviaQA, 60 questions each | split conformal | full support 89 to 96% at a 95% target, coverage 17 to 60% | States that it has **no matched comparison** isolating the effect of the agent's extra retrieval |
| Chhikara, *Matched Trajectory Replay*, [2608.26846](https://arxiv.org/abs/2608.26846), 2026. Read | Confidence-gated text retrieval; HotpotQA, MuSiQue | none | a confidence map fitted before retrieval is worse than raw confidence at depth 3 | No risk control, no documents or images. **Closest to our central finding** |
| Zhou et al., *MiCP*, [2604.01413](https://arxiv.org/abs/2604.01413), 2026. Read | Adaptive stopping over turns; five text QA sets | marginal coverage of answer sets | up to 41% fewer turns | Sets of answers, not one answer or none |
| Jia et al., *BalanceRAG*, [2605.20084](https://arxiv.org/abs/2605.20084), 2026. Read | Two-stage cascade with a cap on retrieval use; TriviaQA, SQuAD v2, NQ | high probability | more accepted correct answers than single-stage rules | Two branches; agentic extension left open |
| Cho & Sun, [2605.12947](https://arxiv.org/abs/2605.12947), 2026. Read | Release rule for generate-and-verify; MBPP+ | always valid under a dominance assumption | 0 of 30 false releases at α 0.10 | Code only |
| Sethi, *Consistency Is Not Correction*, [2611.21651](https://arxiv.org/abs/2611.21651), 2026. Read | Separates ranking, abstention and recovery in agents; GSM8K, MiniHouse | none | AUROC 0.990 with no changed outcome | Same spirit as "accuracy is not yield", without risk control or documents |
| *Locating Failure in Visually Rich Document Understanding Systems*, [2608.07943](https://arxiv.org/abs/2608.07943), 2026. Read | Failure causes on MMLongBench-Doc and LongDocURL with gold pages | none | asking for abstention raises false refusals from 6.2% to 27.7% | Single pass, no agent, no risk control |
| Ak et al., *VLM Pipelines for Long-Document QA*, [2609.29933](https://arxiv.org/abs/2609.29933), 2026. Read | Retrieval and readers on both our benchmarks | none | accuracy 0.51 to 0.63 on MMLongBench-Doc; BM25 Hit@5 65.6, ColQwen2.5 84.2 | No abstention. **Our 0.305 is far below these systems** |
| Xia et al., *Found but Not Read*, [2610.02880](https://arxiv.org/abs/2610.02880), 2026. Read | Adding OCR text for document VLMs | none | +13 to 16 points on its own benchmark, +0.4 on MMLongBench-Doc | Does not look at missing text layers for page search |
| Madhusudhan et al., *MM-AQA*, [2604.14799](https://arxiv.org/abs/2604.14799), 2026. Known from the earlier check | Multimodal abstention benchmark | none | models rarely abstain | No risk control |
| Doc-V\*, [ACL 2026](https://aclanthology.org/2026.acl-long.2129/). Known from the earlier check | Coarse-to-fine visual reasoning over pages | none | | No abstention |

## Foundations we rely on

Conformal risk control, Angelopoulos et al., ICLR 2024 ([2208.02814](https://arxiv.org/abs/2208.02814)). Learn then Test,
Angelopoulos et al. ([2110.01052](https://arxiv.org/abs/2110.01052)). Fast yet Safe: early exit with risk control, NeurIPS 2024
([2405.20915](https://arxiv.org/abs/2405.20915)). Inference with hierarchical data ([2306.06342](https://arxiv.org/abs/2306.06342)).
MMLongBench-Doc, NeurIPS 2024. LongDocURL, ACL 2025.

## What we can still claim

To our knowledge, after this search: **a matched comparison of one look against several looks at the same certified
risk, on long visual documents, with documents as the calibration unit.** It shows that accuracy gained by looking
again need not become extra answers a risk-controlled system may give, and why: the verifier's score means less
after a retry. This is an empirical contribution. The theorems are not ours.
