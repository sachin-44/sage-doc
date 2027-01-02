# The 36 improvements of 2 January 2027: status and evidence

Everything marked "exploratory" reuses records that the fixed tests had already used, so it adds description, not confirmation.
Numbers: rule-based labels, 10% limit unless stated, brackets are 95% intervals over whole documents.

## P0

| # | Item | Status | Evidence |
|---|---|---|---|
| 1 | Controlled second look | Done (Gemma), partly (Qwen) | Gemma, same pages redrafted vs two new pages, 745 questions: redraft +0.9 [+0.3, +1.8] accuracy over one look; new pages +2.3 [+0.4, +4.1] over the redraft (`results/protocol_2_second.json`). Qwen, gain after each look in fixed order: zoom +1.0 [−0.4, +2.4], page text +4.2 [+2.3, +6.2], more pages 0.0 [−1.1, +1.1] (`results/step_gains.json`). OCR: evidence page found 20% to 75%, accuracy +4.2 [−1.5, +10.4] (test H3, not supported). Adaptive: looking only after a refusal keeps the accuracy with 41% of the looks (test R1). Missing: a same-evidence redraft for Qwen (needs GPU) |
| 2 | Independent human evaluation | Partly | 219 answers labelled jointly by the author and one helper (`results/human_check`). Independence, agreement and adjudication need a second person working alone |
| 3 | Strong baselines | Done, exploratory | `scripts/evaluation_suite.py`. Gemma at 10%: SAGE-Doc score 28.7% right shown; stated confidence only 28.4% (−0.2 [−5.9, 0.0]); self-consistency over 2 to 3 drafts shows nothing until 20%; words found on the page show nothing; random abstention 11.8% (−17.0 [−23.8, −10.4]). Qwen: random −8.9 [−14.1, −4.1]. Standard conformal per question instead of per document: similar yield and risk |
| 4 | Risk–coverage | Done, exploratory | Curves and AURC in `results/evaluation_suite.json`. Gemma AURC 0.266 (oracle 0.137, random 0.452); self-consistency worse by 0.060 [0.031, 0.094]. Qwen 0.447 (oracle 0.231, random 0.573) |
| 5 | Dual risk | Done | Gemma at 10%: wrong 6.2% of all questions, 17.8% of shown answers. Qwen: 10.4% and 38.5%. At 1% Qwen shows 0.5% of questions and 34% of those are wrong |
| 6 | Untouched benchmark | Done, fixed tests run once | `docs/PROTOCOL_4.md` (plan f36f5f1, records 11807f8, `results/protocol_4.json`). Frozen Gemma system and threshold on all 1,091 MMLongBench-Doc questions. M1 passed: wrong answers shown 5.5% [4.0, 7.2] per document. M2 passed: shown answers are right 20.8 points [12.4, 29.1] more often than all answers. But the system is far less useful there: accuracy 39.8%, right answers shown 8.3%, and 40% of shown answers are wrong. On the 245 questions with no answer in the document it can only err, because a refusal is never shown |
| 7 | Agentic decision trace | See the demo items below | |
| 8 | Component ablation | Done from records | Table below |
| 9 | Statistical robustness | Done | Document bootstrap, Holm correction, fixed tests, selection effect measured (`docs/STATISTICS_AUDIT.md`) |
| 10 | Calibration audit | Done | Section below |

### Ablation, Gemma system, 1,266 questions

| Setting | Right shown | Wrong shown (of all) | Source |
|---|---|---|---|
| Full live system | 28.6% | 6.1% | `sagedoc/calibration/profiles/live_gemma.json` |
| Without the document | 5.5% (no threshold) | 5.5% | `app/demo_data/comparison.json` |
| Without the threshold (normal RAG) | 50.7% | 28.6% | same |
| Score replaced by random numbers | 11.8% | 9.1% | `results/evaluation_suite.json` |
| Without the text tie-break (stated confidence only) | 28.4% | 6.1% | same |
| Without looking again (745 questions) | 29.9% | | `results/protocol_2_second.json` |
| Looking again every time (745 questions) | 28.3% | | same |
| Calibrated per question, not per document | 28.4% | 6.1% | `results/evaluation_suite.json` |

Document attacks (Qwen, 120 questions): 14 first drafts hijacked without the guard, 0 with it.

### Calibration audit (item 10)

- Calibration and test documents never overlap: every split is by document (`scripts/evaluation_suite.py::splits`, `confirmatory_analysis.yields`).
- Document weighting: risk is the mean over documents of each document's error rate (`doc_risk.macro_threshold`), as conformal risk control with documents as the exchangeable units requires.
- Over 200 random halves, the mean per-document risk on the test half stayed at or below the limit at every limit from 1% to 20%, for both systems (Gemma 6.0% at 10%, Qwen 9.7% at 10%).
- A simulation (`results/sanity_simulation.json`, 6,000 trials) and unit tests (`tests/test_doc_risk.py`, `tests/test_conformal.py`) check the guarantee and show that calibrating on the last look alone breaks it (19.1% at a 10% target).
- Limit: the guarantee is on average over documents, not for every kind of question. At the live threshold Gemma's "Reasoning" questions have 14.0% wrong shown and "calculate" questions 20.5% (`results/analysis_extra.json`). Exchangeability is assumed across LongDocURL documents; Protocol 4 tests a change of benchmark.

## P1

| # | Item | Status | Evidence |
|---|---|---|---|
| 11 | Adaptive evidence routing | Tested | The fixed order (zoom, page text, more pages) and the refusal rule; page text helps most, more pages least (item 1) |
| 12 | Budget-aware agent | Exists | `agent.budget`, `retrieval.more_k`, API limits at `/limits` |
| 13 | Verifier reliability | Done, exploratory | Gemma: AUROC 0.83 (0.74 among answers); stated confidence averages 0.91 where accuracy is 0.63, calibration error 0.28; false acceptance 17.5%. Qwen 3B scorer: AUROC 0.72 (0.64), false acceptance 37.8% |
| 14 | Stronger model | Done | Gemma 4 26B second system (accuracy 52.5% against 40.3%) |
| 15 | Coverage optimisation | Tried | Learned score (gain vanished with judged labels), agreement rule (failed A1). None kept |
| 16 to 18 | Explanations, evidence highlights, citation check | Partly | Pages and support scores per answer in the demo; claim check on 100 answers (`results/rag_scores`) |
| 19 | Failure types | Done, exploratory | Gemma: right and shown 28.6%, right but hidden 23.9%, search missed the evidence page 25.2%, read it but answered wrong 11.8%, shown wrong 6.1%, refused with the page in view 4.3%. Qwen: reading or reasoning errors are the largest group, 28.4%. Label errors: 15.6% of automatic labels (human check) |
| 20 | Document complexity | Done, exploratory | By question type, task, answer format, evidence kind, number of evidence pages and document length in `results/analysis_extra.json`. Lists and counting are hardest |
| 21 | Cost | Done | Free tiers, no money. Qwen median 53 s a question, 3.75 model calls, 310 s per right answer shown. Gemma research run median 182 s (three calls each, busy free service), 1.21 calls with the live rule. Tokens were not logged |
| 22 | Distribution shift | Done | Protocol 4 (item 6): risk held on a new benchmark; by document type it ranged from 2.6% (financial reports) to 10.8% (tutorials) |
| 23 | Risk budgets | Done | 1%, 2%, 5%, 10%, 15%, 20% in `results/evaluation_suite.json`; Gemma shows nothing at 1% and 2%, and nothing in 72% of splits at 5% |
| 24 | Refusal-only non-inferiority | Done | Test R1, margin 2 points, passed |

## P2

| # | Item | Status | Where |
|---|---|---|---|
| 25 | Interactive trace | Exists | Demo "Ask your own PDF": each look, its score and the final decision stream in as they happen (`/ask/stream`) |
| 26 | Comparison view | Exists | Demo tab "Three ways" and the live side-by-side view (model alone, normal RAG, SAGE-Doc) |
| 27 | Configurable risk budget | Exists | Limits calibrated separately (5, 10, 15, 20%); the API refuses a limit that has no calibration |
| 28 | Document security | Exists | Guard, attack set, clean-page control; `tests/test_sanitize.py`, `tests/test_detect.py` |
| 29 | Robust PDF handling | Tested | Damaged, locked, non-PDF, too large and rotated files: `tests/test_upload_robustness.py` |
| 30 | Caching | Exists | Uploads keyed by SHA-256 of their bytes; rendered pages and OCR text cached per document |
| 31 | Reproducibility | Exists | `requirements.lock`, model revisions and package versions in each GPU run's `run_info.json`, fixed seeds |
| 32 | Integration tests | Exists | Upload to answer: `tests/test_api.py`, `tests/test_end_to_end.py` |
| 33 | Experiment tracking | Exists | Every record file, with code commit and settings; protocol commits before runs |
| 34 | One-command execution | Exists | `docker compose up`, Kaggle notebooks in `notebooks/` |
| 35 | Results rebuilt from records | Done | `python scripts/rebuild_results.py --meta ...` reruns every analysis that needs no model call and checks each output is unchanged |
| 36 | Independent reproducibility audit | Needs another person | Anyone can run item 35 and the notebooks |
