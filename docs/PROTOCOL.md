# Evaluation protocol (frozen before the confirmatory runs)

Written 23 December 2026. The commit that adds this file, `protocol/*.txt` and
`scripts/confirmatory_analysis.py` is the freeze point. Any later change must be listed at the bottom.

Everything computed from the existing logs (1,091 MMLongBench-Doc and 1,038 LongDocURL questions) is
**exploratory**. Those logs were read while the hypotheses below were being formed.

## Hypotheses

| | Statement | Test | Supported if |
|---|---|---|---|
| **H1** (primary) | A verifier score of 0.9 or more is worth less when it is reached only after looking again than when it is reached at the first look. | Accuracy of final answers with score ≥ 0.9 and at least one extra look, minus accuracy of answers accepted at the first look. | upper end of the 95% interval < 0 |
| **H2** (secondary) | Looking again gains less at a fixed certified risk than it gains in accuracy. | (gain in right answers given at certified risk 0.10) − (gain in accuracy when every question is answered). | upper end of the 95% interval < 0 |
| **H3** (secondary) | OCR on pages without a text layer raises accuracy on the MMLongBench-Doc PDFs that have none. | Paired accuracy difference on the same 262 questions, rule-based labels in both arms. | lower end of the 95% interval > 0 |

H1 describes what a score means at decision time. It does not say that looking again *causes* errors:
questions that need more looks are also harder.

H2 was seen on LongDocURL in the exploratory logs and **not** on MMLongBench-Doc, where looking again did
not raise accuracy at all. The confirmatory test is on LongDocURL only, and the paper must say so.

## Data

| Run | Documents | Questions | Status |
|---|---|---|---|
| H1, H2 | the 236 LongDocURL PDFs that were never run (`protocol/longdocurl_unseen_s0..2.txt`) | 1,287 | unseen |
| H3 | the 29 MMLongBench-Doc PDFs where over 95% of pages have under 50 characters of text (`protocol/mmlb_no_text_layer.txt`) | 262 | documents seen before, OCR arm not yet run |

The unseen documents were defined as "everything not in the earlier seeded sample". Nobody has looked at
model outputs on them. Their questions come from the same benchmark, so this is a test on new documents
from the same source, not a test of transfer to another kind of document.

## Fixed settings

- Reader Qwen2.5-VL-7B-Instruct, verifier Qwen2.5-VL-3B-Instruct, both 4-bit NF4, greedy decoding,
  `configs/qwen_local.yaml` unchanged. The OCR run changes one setting: `ingest.ocr=auto`.
- Retrieval BM25 + bge-m3 with reciprocal rank fusion, 4 pages, then 2 more per "retrieve more" step.
- At most 3 extra looks in the order zoom, switch modality, retrieve more. Stop score 0.9.
- Labels: the rule-based matcher in `sagedoc/eval/metrics.py` is primary, because it needs no outside service.
  Gemini-extracted labels are a robustness check, reported next to it whatever they show.
- Risk control: per-document loss, target 0.10, 500 random half splits of documents, thresholds on a fixed
  grid of 1,001 values. Seeds are fixed in the script.
- Intervals: 10,000 bootstrap resamples of documents. The calibration draws are averaged inside each
  question first, so splits are not treated as independent experiments.

## Order, stopping and multiplicity

H1 is tested first. H2 is tested only if H1 is supported, so the pair needs no correction. H3 is a separate
question with its own data and is reported as secondary. All 1,287 questions are run; there is no early
look at H1 or H2. If a session quota makes that impossible, the paper reports the run as incomplete.
Questions that still fail after two resumed attempts are listed and counted as wrong in both arms.

## What failure means

- H1 not supported: the "retry inflation" finding is withdrawn from the abstract and kept only as an
  exploratory observation.
- H2 not supported: the title and the central claim change.
- H3 not supported: OCR stays, because it repairs page search, but no accuracy benefit is claimed.

## Budget

At the logged average of 47 to 52 seconds per question: about 3.5 GPU hours for H3 and 18.5 for H1 and H2,
22 in total, inside one 30-hour Kaggle week.

## Changes after the freeze

None.
