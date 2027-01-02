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
- H2 not supported: the title and the central claim change. *(Superseded on 23 December, before any run: the title now rests on H2b, see below.)*
- H3 not supported: OCR stays, because it repairs page search, but no accuracy benefit is claimed.

## Budget

At the logged average of 47 to 52 seconds per question: about 3.5 GPU hours for H3 and 18.5 for H1 and H2,
22 in total, inside one 30-hour Kaggle week.

## Changes after the freeze

All made on 23 December 2026, before any confirmatory run, after a simulated review of the paper draft
(`SIMULATED_REVIEW.md`). The frozen script `scripts/confirmatory_analysis.py` is unchanged. The additions are in
`scripts/confirmatory_amendment.py`, which must be run on the same records.

1. **H2 is weak and no longer carries the title.** Yield can only take up part of an accuracy gain, so H2 is likely to hold
   whenever accuracy rises. It is still run and reported as written.
2. **H2b (the title rests on this).** Less than half of the accuracy gain turns into yield. Test: yield gain minus half the accuracy gain at
   risk 0.10, upper end of the 95% interval below 0. If yield only kept pace with accuracy, at the 43% share seen at the first look, this
   would not pass. The change in the share itself is reported as a description, because new attempts of average quality lower it anyway.
   An earlier version of this amendment, never used, tested the share.
3. **H4, a candidate fix.** An answer that replaced a different, non-refusal answer keeps the lower of its first and last scores.
   Test: yield of this rule minus yield of the last look at risk 0.10, lower end of the 95% interval above 0. The rule was picked
   after trying four on the old logs, so its old numbers do not count as evidence.
4. **H5, where the accuracy gain comes from.** Among questions answered at both looks, the change in right answers, as a share of all
   questions, stays within ±3 points (95% interval inside −0.03 to +0.03), which is a little over half of the exploratory accuracy gain. An
   earlier version said ±2 points. On the old logs the interval is about 2 points wide on each side, so that margin would have failed
   even if the statement were true.
5. **Order.** H1 first, then H2, as frozen. If H1 fails, the claim about late high scores is withdrawn and the title still rests on H2b.
   H2b is tested on its own at the 5% level. H4 and H5 are secondary, with a Holm correction over the two. All are reported whatever they show. **Disclosure:** the first
version of this amendment corrected over all three tests. We changed that, and the H5 margin, after a dry run on the 160 old documents, where
H2b (p = 0.026) and H4 (p = 0.034) did not pass the three-way correction. No unseen document had been run. The analysis script prints the
p-values, so a reader can apply the stricter correction (0.0167 for the smallest p-value), and the paper must report that outcome too.
6. **Intervals.** The amendment recomputes thresholds inside every document resample (2,000 resamples, 20 splits each). The
   frozen script fixes them first, which makes its intervals too narrow. Both are reported; H2b, H4 and H5 use the wider ones.
7. **Failed questions.** The frozen script skips questions with no record. The amendment counts them as wrong and never shown in both
   arms, as this protocol always said, using the list in `protocol/longdocurl_unseen_questions.csv`. It repeats H2 on
   those completed records and gives no verdicts if more than 5% of the questions have no record.
8. **Versions.** Each session now stores the code commit, package versions and model revisions in `run_info.json`. The December
   runs did not, so H3 compares runs whose library versions may differ. If GPU time allows, the 29 PDFs are also rerun without OCR.

## Results log

- **24 December, H3:** complete, 262 of 262 questions, code commit `aafcc23`, frozen script unchanged. Accuracy +4.2 points, 95% interval
  −1.5 to +10.4. **Not supported.** As stated above, OCR stays because it repairs page search, and no accuracy benefit is claimed. The run
  without OCR on the same library versions has not been done.
- **25 and 26 December, unseen documents:** shards 0 and 1 complete (447 and 475 of 1,287 questions, 158 of 236 documents, no failed questions). Shard 2 is still to
  run. H1, H2, H2b, H4 and H5: not run.
- **Seal broken in part, 26 December (Indian time):** the run script prints a summary when a shard ends. The summary of shard 1 (first and last accuracy, area under
  the risk curve at both looks, mean number of steps) was seen by the author and by the AI assistant that writes the code. No yield, risk or per-question
  outcome was seen, and shard 0 was not summarised. All tests above were fixed before this and stay as they are. The tests in `PROTOCOL_2.md` were written
  afterwards, so for the first system they are **not** blind to the shard 1 accuracies. They compare rules that the summary does not report on.
- **Shard 2, 26 December:** run in several resumed sessions (see its `run_info.json`). A session seen in a screenshot, which resumed at 306 of 365 questions, was on a second Kaggle account of the author. Its outcomes stay closed.
- **Sessions:** shard 1 was finished over five resumed sessions, and part of it ran on another Kaggle account of the author. Each session stored the same code commit, package versions
  and model revisions.
- **26 December, H1, H2, H2b, H4, H5: complete.** 1,287 of 1,287 questions, no failed questions, ids match the fixed list. Records were committed (56e58f2) before any test; the frozen script and the amendment were each run once.
  - H1 −13.7 points [−23.3, −4.3], **supported**. H2 −6.8 [−9.0, −4.7], **supported** (−6.8 [−10.1, −3.6] with thresholds recomputed in every resample).
  - H2b −4.2 [−7.4, −1.1], p = 0.007, **supported**. H4 +2.5 [+0.2, +5.0], p = 0.030, **supported**. H5 +0.2 [−1.3, +1.7], p = 0.001, **supported**. The stricter correction over all three gives the same verdicts.
  - Accuracy +5.2 [+3.1, +7.4]. Yield −1.6: [−3.1, −0.1] in the frozen script, whose intervals are too narrow (item 6 above), and [−4.9, +1.7] with thresholds recomputed. The paper uses the wider one and does not claim that yield falls.
  - Shard 2 took three sessions (commits bb40e5c, 74e9852, b7b99dc). The pipeline code, packages and model revisions are identical in all nine sessions of the three shards.
- **Robustness labels:** extraction by Gemini started on 26 December (`scripts/judge_unseen.py`). It takes about three days on the free limit and is scored only when complete.
- **Robustness labels, result (2 January 2027):** all 1,287 questions scored once, then `scripts/judged_robustness.py` ran the frozen tests on them
  (`results/judged_robustness.json`). The two label sets agree on 1,181 first and 1,165 last answers. Accuracy gain +6.0 [+4.0, +8.0]; H1, H2, H2b
  (−4.7 [−7.5, −1.7], p = 0.004), H5, R1 and R2 hold again, and R3 fails again. **H4 does not hold:** +2.3 [−0.1, +4.8], p = 0.079, against +2.5 [+0.2, +5.0]
  with the rule labels. So H4 depends on the labels. The judged labels come from an AI model and are not a human check.
