# Research ledger

Updated 26 December 2026 (Indian time). "Executed" means the code ran on real benchmark data or real models. "Coded" means it was written
and dry-run with stand-in models only.

## Results

| Item | State | Evidence |
|---|---|---|
| Benchmark runs, 1,091 MMLongBench-Doc and 1,038 LongDocURL questions | executed (14 to 20 December), exploratory | branch `results` |
| One look against several at equal certified risk | executed on logs, exploratory | `results/matched_looks.json` |
| Why accuracy did not become yield: transitions, dilution, recalibrated intervals | executed on logs, exploratory | `results/why_no_yield.json` |
| Coverage budget, oracles, error breakdown | executed on logs, exploratory | `results/coverage_study/coverage_study.json` |
| Page search with and without OCR | executed on CPU | `results/page_search.json` |
| H3, full system with OCR on 29 PDFs, 262 questions | executed 24 December, pre-specified, **not supported**: accuracy +4.2 [−1.5, +10.4] | `results/confirmatory_ocr.json`, branch `results`, `confirm_mmlb_ocr` |
| Where H3 gained and lost | executed, exploratory, chosen after the result | `results/ocr_breakdown.json` |
| Simulation of the guarantees | executed, synthetic data | `results/sanity_simulation.json` |
| Live demo with a hosted model on a sample report | executed, two questions; a demonstration, not an evaluation | `app/research_demo.py` |
| Six uses of the same looks, with our versions of published ideas | executed on logs, exploratory. The check rule gains +2.1 [+0.4, +5.4] on LongDocURL, +0.1 on MMLongBench-Doc; +1.5 and 0.0 when the rule is chosen on other documents | `results/baseline_comparison.json` |
| Who should get the extra looks; right answers gained and given back | executed on logs, exploratory | `results/look_again_rules.json` |
| Judged labels for all 1,038 old LongDocURL questions | executed 25 December; `results/labels/longdocurl_judged_full.csv`, results in `results/judged_full/` | used by the research version only; the course paper keeps its 627 |
| Statistics audit: clustering, detectable effects, five risk limits | executed on logs | `docs/STATISTICS_AUDIT.md` |
| Where answerable questions end | executed on logs | `results/failure_analysis.json` |
| Paper numbers recomputed from raw logs in a clean checkout, 25 December | executed: `why_no_yield`, `matched_looks`, `supporting_counts` and `coverage_study` files identical | |
| Full Docker image and both services | built and tested on GitHub's machines, 25 December | `.github/workflows/ci.yml`, job `docker` |
| Unseen documents, shards 0 and 1 of 3 (922 of 1,287 questions) | executed, **sealed** | branches `results/confirm_ldu_unseen_s0`, `_s1` |
| Planted-instruction test, 119 pairs | executed 21 December, supporting only | branch `results` |

## Negative or withdrawn

| Item | Outcome |
|---|---|
| "Looking again damages the score, so fewer right answers can be shown" | withdrawn after the simulated review: dilution by new attempts predicts the same drop |
| "First comparison of one and several looks at equal risk" | withdrawn: BCEA and BalanceRAG compare extra steps at equal risk |
| OCR raises accuracy on PDFs without text (H3) | not supported. More right answers on answerable questions, fewer correct refusals on unanswerable ones. No accuracy benefit is claimed |
| Learned acceptance score | gain on rule-based labels disappears on judged labels; not used |
| Stopping at the calibrated threshold | valid, saves 0.02 looks per question at α = 0.10 |
| "Calibrate after the loop" as our contribution | withdrawn, already in BCEA |
| Whole runs or documents as calibration units as our contribution | withdrawn, already published |
| Guard protects final answers | withdrawn, no final answer was hijacked with or without it |

## Coded, not executed

| Item | Needs |
|---|---|
| Last unseen shard, 365 questions, then H1 and H2 | about 5 GPU hours, `notebooks/kaggle_confirmatory.ipynb` |
| Added tests H2b, H4, H5 | same records, `scripts/confirmatory_amendment.py`, tested on synthetic records |
| R1, R2, R3 (`docs/PROTOCOL_2.md`) | same records, `scripts/protocol_2_tests.py first` |
| Human check of labels, 219 answers and 20 for practice | two people and a third for disagreements, `annotation/` |

## Not done

| Item | Why |
|---|---|
| Ablation of single tools | the logs keep the first and last look only; new runs log every look |
| Stronger reader or verifier | GPU time |
| Published systems run as baselines | GPU time; compared by reported numbers only |

## Risks

1. On the present 160 documents H4 is borderline and H2b, on which the title rests, passes with rule-based labels but not with judged
   ones. Its test plan was changed after that dry run, which the protocol discloses. Either may fail on the unseen documents. The protocol
   says what is withdrawn in that case.
2. The confirmatory documents come from the same benchmark, so success would not show transfer.
3. A stronger verifier may remove the effect. The claim is about what to measure, not about every system.
4. Labels: 120 of 1,038 final drafts are labelled differently by the two methods, and H2b passes on old data only with rule-based labels.

## Readiness by venue

This is our own judgement, informed by the simulated reviews. It is not a prediction by any venue.

| Venue type | Now | After the unseen run, if H2b holds | What would still be missing |
|---|---|---|---|
| Course project and viva | ready | ready | author details |
| Preprint | possible, as an exploratory report | good | author details |
| Workshop on trustworthy or agentic retrieval | borderline; the second system supported none of its tests | realistic | a redraft control for the first system |
| Main conference or journal | no | unlikely | a second, stronger system, published baselines run on the same questions, labels checked by people |

## What to run next, in order

| # | Experiment | Objection it answers | Cost | Chance of a useful result | Waits for |
|---|---|---|---|---|---|
| 1 | Last unseen shard, then the frozen tests once | everything is exploratory | 5 GPU h, free | high: either outcome is informative | the author's Kaggle sign-in |
| 2 | Two people label 219 answers, then the comparison is repeated with a limit on the share of **shown** answers that are wrong. The present sample measures label errors; more shown answers must be added for a direct estimate of that share | labels are automatic; "10% risk" can mean 40% wrong among shown answers (outside review, 26 December) | 4 h a person, more with the added answers | high | two people |
| 3 | Redraft arm for the first system on the unseen documents | is it new evidence or a second try? The second system found no advantage for new evidence | about 5 GPU h | medium | 1 |
| 4 | Ablation of single looks from the unseen records, which keep every look | which tool matters? | none | medium | 1 |
| 5 | Judged labels for the unseen records | label sensitivity | free daily limit, 3 to 5 days | medium | 1 |
| 6 | The authors' own SIM-RAG or Stop-RAG models on our questions | weak baselines (a small trained trigger is done) | about 10 GPU h | medium | 1 |
| 7 | One stronger reader on the same questions | weak system | GPU beyond the free limit, or money | high for a main conference | the author's decision |
