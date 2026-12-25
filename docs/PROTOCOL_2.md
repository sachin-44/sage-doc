# Second protocol: when to look again

Part A was fixed on 25 December 2026 (UTC), while the last third of the unseen documents had not been run and no per-question outcome of the unseen documents had been opened.
The accuracies of shard 1 had been seen (see the results log of `PROTOCOL.md`). Test script: `scripts/protocol_2_tests.py`.

## Why

On the old logs, looking again pays mainly where the first look refused. A question with a right answer can only lose. `results/look_again_rules.json`
(160 old LongDocURL documents, 1,038 questions):

| Who gets the extra looks | Accuracy | Yield at 10% risk | Share of the extra looks |
|---|---|---|---|
| nobody | 34.8% | 14.8% | 0% |
| everybody | 40.1% | 14.2% | 100% |
| **only questions that were refused at the first look** | **41.0%** | 15.0% | 38% |
| lowest first scores, same number of looks | 38.0% | 15.0% | 38% |

We tried four rules on these logs, so the table is not evidence. The rule needs no training and no threshold.

## Part A. The first system (Qwen2.5-VL), all 1,287 unseen questions

Run once, after `scripts/confirmatory_analysis.py` and `scripts/confirmatory_amendment.py`. The records of the full loop contain both the first and the last look
of each question, and questions do not influence each other, so the rule is replayed exactly without new model calls.

- **R1.** Accuracy of "only after a refusal" minus accuracy of the full loop: lower end of the 95% interval above −2 points, **and** the upper end of
  its share of the extra looks below 60%.
- **R2.** Accuracy of "only after a refusal" minus "lowest first scores, same number of looks": lower end of the 95% interval above 0.
- **Order.** R2 counts only if R1 passes, so no further correction between them. Intervals: 2,000 document resamples. Questions without a record count as wrong.
- **Margin.** 2 points is under half of the 5.3-point gain of the full loop on the old logs. The interval on the old logs was −1.4 to +3.1 (300-resample check: −1.3 to +3.2).
  With 236 documents its half-width should be near 2 points, so if the rules are truly equal the test passes only about half the time. A failure
  would therefore not show that the rule is worse.
- **R3. The second look as a check.** The loop still runs in full, but its last answer may be shown only if it equals the first answer (same text after lowercasing and trimming).
  Test: yield of this rule minus yield of one look at 10% risk, lower end of the 95% interval above 0. Secondary: the same difference averaged over the
  limits 5, 10, 15 and 20%. Holm correction over the two. R3 is a separate claim from R1 and R2. The difference to the full loop is described.
  - Why: on the old LongDocURL logs the yield was 16.9% against 14.8% for one look and 14.2% for the full loop (+2.1 points, +0.4 to +5.4, against one look), and
    it was higher at all four limits and with judged labels too. On MMLongBench-Doc it was about equal (+0.1, −0.8 to +1.0).
  - It was found on these logs while replaying six published ideas, so the old numbers are inflated. If the effect is as large as it looked, the test at 10% passes about half the time.
  - Agreement between answers is a known confidence signal (self-consistency). The claim would be only that the same extra looks raise yield as a check and not as new answers.
- Yields, and the full loop against one look at risk limits of 2, 5, 10, 15 and 20%, are described with intervals and carry no verdict. 10% stays the primary limit.
- If R1 fails, the paper does not recommend the rule. If only R2 fails, the paper says that the rule is no better than spending the same looks on low scores.
