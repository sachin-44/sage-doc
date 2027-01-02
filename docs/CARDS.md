# Model and experiment cards

## System card

| | |
|---|---|
| Reader | Qwen2.5-VL-7B-Instruct, 4-bit NF4, greedy decoding |
| Verifier | Qwen2.5-VL-3B-Instruct, 4-bit NF4, probability of "Yes", minimum over claims |
| Search | BM25 and bge-m3, reciprocal rank fusion, 4 pages |
| Extra looks | zoom, switch modality, fetch 2 pages; at most 3; stops at score 0.9 |
| Intended use | research on abstention and risk control in document question answering |
| Not intended for | medical, legal or financial decisions, or any use where a shown answer is trusted unchecked |
| Known failures | refuses too often (35% of errors on answerable MMLongBench-Doc questions are refusals with no evidence page found); cannot score "Not answerable" drafts; loses track of pages without text unless OCR is on |
| Guarantee | expected per-document share of questions with a wrong answer shown is at most α, for documents exchangeable with the calibration documents, with this exact configuration |
| Voids the guarantee | another model, prompt, page count, document type or language without new calibration |
| Live system | `live_qwen` and `live_gemma` have their own thresholds from saved questions; any other configuration reports `uncalibrated`. The live system names what differs from the calibration data (over 30 pages, OCR, removed text) |

The exact revisions of the model weights were not recorded in the December runs. New runs should record them.

## Experiment cards

| | Benchmark runs | Page search | Planted instructions | Confirmatory |
|---|---|---|---|---|
| Date | 14 to 20 December 2026 | 23 December 2026 | 21 December 2026 | not run |
| Data | MMLongBench-Doc, all 1,091 questions; LongDocURL, 160 seeded PDFs, 1,038 questions | MMLongBench-Doc answerable questions with annotated pages | 119 question pairs on benchmark pages | 236 unseen LongDocURL PDFs; 29 MMLongBench-Doc PDFs |
| Hardware | two T4 GPUs, 47 to 52 s per question | 4 CPU cores | two T4 GPUs | two T4 GPUs, about 22 hours |
| Labels | model-extracted (MMLongBench-Doc), rules (LongDocURL), model-extracted for 627 | annotated evidence pages | string match for hijacking, rules for accuracy | rules, fixed in advance |
| Status | exploratory | exploratory | supporting; filter tuned on 60 of the pairs | frozen protocol |
| Output | branch `results` | `results/page_search.json` | branch `results` | to be written |

## Dependency check, 25 December 2026

`pip-audit` on `requirements.txt` and `requirements.lock`: one known issue, CVE-2026-137940 in Pillow 13.0.0 (a crash in `ImageMath` division). No fixed release exists yet. This code does not use `ImageMath`.
