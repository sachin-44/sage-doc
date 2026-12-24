# Research ledger

Updated 24 December 2026. "Executed" means the code ran on real benchmark data or real models. "Coded" means it was written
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
| Confirmatory run H1 and H2, 236 unseen PDFs, 1,287 questions | about 18.5 GPU hours, `notebooks/kaggle_confirmatory.ipynb` |
| Added tests H2b, H4, H5 | same records, `scripts/confirmatory_amendment.py`, tested on synthetic records |

## Not done

| Item | Why |
|---|---|
| Ablation of single tools | the logs keep the first and last look only; new runs log every look |
| Stronger reader or verifier | GPU time |
| Published systems run as baselines | GPU time; compared by reported numbers only |
| Human check of labels | needs a person |
| Judged labels for the other 411 LongDocURL questions | free daily limit of the labelling model |

## Risks

1. On the present 160 documents H4 is borderline and H2b, on which the title rests, passes with rule-based labels but not with judged
   ones. Its test plan was changed after that dry run, which the protocol discloses. Either may fail on the unseen documents. The protocol
   says what is withdrawn in that case.
2. The confirmatory documents come from the same benchmark, so success would not show transfer.
3. A stronger verifier may remove the effect. The claim is about what to measure, not about every system.
4. Rule-based labels are noisy: 78 of 627 final drafts are labelled differently by the two methods.

## Readiness by venue

This is our own judgement, informed by the simulated reviews. It is not a prediction by any venue.

| Venue type | Now | After the unseen run, if H2b holds | What would still be missing |
|---|---|---|---|
| Course project and viva | ready | ready | author details |
| Preprint | possible, as an exploratory report | good | author details |
| Workshop on trustworthy or agentic retrieval | borderline | realistic | a redraft control would help |
| Main conference or journal | no | unlikely | a second, stronger system, published baselines run on the same questions, labels checked by people |

## Next action

Run the notebook jobs `unseen 0`, `1` and `2`, then `scripts/confirmatory_analysis.py` and
`scripts/confirmatory_amendment.py`.
