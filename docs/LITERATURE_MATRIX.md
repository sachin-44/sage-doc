# Closest published work (searched 23 December 2026)

Method: web search on 12 queries covering conformal and selective prediction for language models, adaptive
stopping, agentic and cost-aware retrieval, long-document question answering, page retrieval and OCR.
Prompt injection was not searched again; `LITERATURE_UPDATE.md` (12 December) covers it. "Read" means the paper's page was opened in this pass and the row was filled from a
model-made summary of it. Those rows must be checked against the PDF by a person before the paper is
submitted. "Known" means a standard reference cited from general knowledge.

## Work that takes away a claim we used to make

| Paper | What it already does | What this means for SAGE-Doc |
|---|---|---|
| Xu et al., *Look Again Before You Abstain* (BCEA), [arXiv 2606.16667](https://arxiv.org/abs/2606.16667), 2026. Read | Calibrates after evidence acquisition, on single images (COCO, POPE). High-probability guarantee per claim. Shows that calibrating before acquisition breaks the limit. **Also compares coverage at equal risk**: 0.23 without acquisition, 0.22 with the full budget, 0.32 when targeted (its Table 1, α = 0.10). | "Calibrate after the loop" is **not ours**. |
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

## Added after the simulated review

| Paper | Why it matters |
|---|---|
| Xie et al., *Over-Searching in Search-Augmented LLMs*, [2601.05503](https://arxiv.org/abs/2601.05503). Read | Search raises accuracy (55.5 to 68.8%) and lowers correct abstention (54.7 to 47.7%). Nearest text precedent for "refusals become attempts". No risk limit. |
| Asenov et al., *Retrieval or Representation?*, [2603.04238](https://arxiv.org/abs/2603.04238). Read | Transcription, not the retriever, explains much of the gap between text and visual search. OCR mattering for search is therefore **not ours**. Does not use MMLongBench-Doc. |
| Dong et al., *MMDocIR*, [2501.08828](https://arxiv.org/abs/2501.08828). Read | Compares OCR text, model-written text and visual retrievers on MMLongBench-Doc queries, and corrects 21.3% of that benchmark's page labels. |

## Added on 25 December 2026

| Paper | What it does | What this means for us |
|---|---|---|
| Thakur, Saparov & Ribeiro, *DeclineCraft*, [2610.28340](https://arxiv.org/abs/2610.28340), 2026. Read | Iterative text retrieval lowers correct abstention in 30 of 40 settings (about 56 to 46%) while accuracy hardly changes (68.5 to 69.3%). | **Closest threat.** "Accuracy is the wrong measure of extra retrieval" is theirs too, for text and without a risk limit. We may only claim the certified-risk version on long visual documents. |
| Yang et al., *Knowing You Don't Know* (SIM-RAG), [2505.02811](https://arxiv.org/abs/2505.02811), SIGIR 2025. Read | A trained critic rejects an answer and starts another search round. | Conditional search after a failed attempt is **not new**. Our refusal rule is an untrained special case. What we add is a paired test against always looking and against the same number of looks spent on low scores. |
| Park, Cho & Lee, *Stop-RAG*, [2510.14337](https://arxiv.org/abs/2510.14337), NeurIPS 2025 workshop. Read | A learned value function decides when to stop. | We ran only a small trained trigger of our own in this spirit (`scripts/baseline_comparison.py`), not their model. No abstention or risk reported. |
| Wei et al., *Skill-RAG*, [2604.15771](https://arxiv.org/abs/2604.15771), 2026. Read | A probe on hidden states detects failure, then picks a repair. | Same family. Needs hidden states and training. |
| *SURE-RAG*, [2605.03534](https://arxiv.org/abs/2605.03534), 2026. Read | Better ranking helps at low coverage; strict thresholds collapse coverage. | Our low coverage at 10% risk is a known effect. |
| Franc, Prusa & Voracek, *Optimal Strategies for Reject Option Classifiers*, [JMLR 24(11), 2023](https://jmlr.org/papers/v24/21-0048.html). Read | The same optimal rule solves the cost, bounded-risk and bounded-coverage problems. | Our maths note uses this setting. Nothing in it is a new theorem. |
| *MMLongBench-Doc-V2*, [2608.03397](https://arxiv.org/abs/2608.03397), 2026. Read | Corrects 106 of 1,082 annotations, 64 of them answers. | About 6% of our reference answers on that benchmark may be wrong. We have not rescored with it. A limitation to state. |
| Do, Nguyen & Truong, *Look Again, Then Trust*, [2612.05322](https://arxiv.org/abs/2612.05322), December 2026. Read (first part) | Re-reads the attended region at full resolution. Whether the answer **stays the same** predicts trust better than confidence. Single images (TextVQA, DocVQA, InfoVQA); "right" means equal to the full-image answer. Its tests of cheaper risk-controlled cascades were negative. | **Closest work to our test R3.** The second look as a stability check is theirs. Open: correctness against reference answers, long documents with page search, and a paired comparison of the *same* looks used as new answers and as a check. |
| Kieback et al., *TASR*, [2606.13814](https://arxiv.org/abs/2606.13814), 2026. Read | Stops iterative text retrieval when the answer repeats and a margin is large. | Agreement across rounds as a stopping signal is known. No risk or abstention reported. |
| Julka, *Retrieval-State Lock-In*, [2606.22728](https://arxiv.org/abs/2606.22728), 2026. Read (first part) | Sampling again from the same retrieved evidence misses stable errors: 42 to 59% of errors show no disagreement. | Predicts that agreement after *new* evidence should be worth more than agreement after a second try on the same pages. We test that with the second system. |
| *SIEVES*, [2604.25855](https://arxiv.org/abs/2604.25855), 2026. Seen in search only | Selective prediction from scored visual evidence. | Trained selector, not compared here. |

BCEA already shows that *targeted* acquisition beats full acquisition at equal risk (coverage 0.32 against 0.22 on single images). "Spend looks selectively" is therefore
not our idea either.

## What we can still claim

Comparing extra steps at equal certified risk is **not new** (BCEA, BalanceRAG). To our knowledge, after this search, these parts are:

1. The comparison on long visual documents, with documents as the calibration unit, set against the gain in accuracy.
2. The account of why the two differ: the accuracy gain is made of refusals that became attempts, and the lower share of right answers shown is
   the size that this dilution alone predicts. The accounting identity in `THEORY.md` splits any such change into right answers gained and right answers given back.
3. The count of MMLongBench-Doc PDFs that text-layer search cannot see (29 of 135).

4. If `PROTOCOL_2.md` part A passes on unseen documents: the simplest trigger, a refusal, keeps the accuracy of the full loop with well under 60% of its extra looks.

This is an empirical contribution. A small second system is tested in `PROTOCOL_2.md` part B. The theorems are not ours.
