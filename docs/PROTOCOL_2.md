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

**Note, 25 December, 21:50 UTC, after part A was fixed.** The judged labels of the old documents were completed. With them the check gains +4.1 points (+1.7 to +6.6) at 10%, and R1 and R2 also hold. No test was changed.

**Note, 26 December, before the unseen records of the first system were opened.** An outside review asked two things.

1. *Which tests came before the partial seal breach?* H1, H2, H2b, H3, H4 and H5 did. R1, R2 and R3 were written after it, so they are not blind to the accuracies and the average risk score of shard 1.
   If H-tests and R-tests disagree, the H-tests count for more.
2. *How often are shown answers wrong?* After all fixed tests have run once, `scripts/shown_error.py --unseen` describes the unseen records with a limit on the share of **shown** answers that are wrong
   (targets 10, 20, 30, 40 and 50%), for one look, the last look and the check. It carries no verdict and no guarantee. On old data the first system can show almost nothing at 10%.

No test was changed.

### Result of part A (26 December 2026)

Run once, after the two scripts of `PROTOCOL.md`. Output: `results/protocol_2_first.json`.

| Test | Estimate, points | Verdict |
|---|---|---|
| R1 | +0.5 [−1.0, +2.0] accuracy, with 41% [36, 46] of the extra looks | **supported** |
| R2 | +2.0 [+0.9, +3.1] | **supported** |
| R3 at 10% | +1.2 [−1.5, +3.5], p = 0.36 | **not supported** |
| R3, average of four limits | +1.5 [−0.2, +2.6], p = 0.08 | **not supported** |

The paper recommends the refusal rule for accuracy and no longer recommends the check. The description with a limit on shown answers is in `results/shown_error_unseen.json`.

## Part B. A second system on unseen documents

Fixed on 25 December 2026, 21:05 UTC, before any unseen document was sent to this system. No unseen outcome of the first system is opened for it.

**System** (`scripts/second_system.py`). It shares no model with the first one. Gemma 4 26B reads page images and states three candidate answers with their chances. Page
search is keyword search only. Every question gets three recorded steps, whatever the score:

1. *look 1*: the four best pages;
2. *redraft*: the same pages and prompt, sampled again at temperature 1 (no new evidence);
3. *look 2*: the same pages together with the next two pages.

Every question gets look 2, so "always looking again" costs one extra look per question.

**Score.** The stated chance of the best answer. Ties are broken by the share of the answer's words found on one of the pages. A refusal scores 0 and is never shown. Nothing is trained.

**Choices made on old documents** (34 questions from 34 documents, `results/second_system/pilot_old_documents.jsonl`, and a few early trials):
- A separate check by the same model was dropped, because it said 100% for every answer. Three candidate answers with chances give more spread (AUROC 0.82 on 70 answers).
- A small trained score was dropped: 0.61 on held-out documents.
- Two versions of look 2 were tried. Halves of pages at twice the resolution gave 11 right answers of 34, the version kept here gave 14, the first look 13. This choice favours look 2 slightly, and only the unseen run counts.
- In the pilot, look 2 repeated 14 real answers, 11 of them right, and changed 8, of which 2 had been right and 3 were right afterwards. The redraft changed only 2 of 22. That is why G4 is a test.

**Data.** The 236 unseen documents in the seeded order of `protocol/second_system_docs.txt`. The run goes through them in that order and stops at the clock, not at a result: at
02:30 UTC on 26 December, or earlier if the free daily limit is used up. Only documents with a record for every question count. The run prints counts and never accuracy. The test script is run once, after the stop.

**Tests** (`scripts/protocol_2_tests.py second`), 2,000 document resamples, Holm correction over the four, 10% risk limit:

- **G1. Accuracy is not yield.** Look 2 raises accuracy (lower end above 0) **and** the yield gain minus half of the accuracy gain is below 0 (upper end). If accuracy does not rise, G1 fails and
  the question does not arise for this system.
- **G2. The second look as a check** (as R3): yield when an answer is shown only if look 2 repeats look 1, minus yield of look 1, is above 0.
- **G3. Look again only after a refusal** (as R1): accuracy minus always looking again, lower end above −2 points, and under 60% of the extra looks.
- **G4. New evidence or just a second try?** Yield of the check with look 2 minus yield of the same check with the redraft is above 0.

Everything else in the output is description: accuracy of look 2 against the redraft, risk limits from 2 to 20%, and the refusal rule against the lowest scores.

**Power.** With about 120 documents the smallest effects found 80% of the time are near 5 points for yield and accuracy. These tests can support a large effect. **A failed test here will say little**,
and will not be reported as "no effect".


### Result of part B (26 December 2026, 02:35 UTC)

The run stopped by the clock with 761 of 1,287 questions. The raw records were committed (7d90917) before the test script ran, and the script ran once. 745 questions from 132 whole documents count. Output: `results/protocol_2_second.json`.

| Test | Estimate, points | p | First Holm limit it faced | Verdict |
|---|---|---|---|---|
| G1 | accuracy +3.2 [+1.4, +5.0]; yield −1.6 [−10.9, +1.6]; yield minus half of accuracy −3.2 [−12.4, −0.2] | 0.036 | 0.0125 | **not supported** |
| G2 | +1.2 [−6.2, +5.9] | 0.79 | not reached | **not supported** |
| G3 | −1.5 [−2.9, 0.0], with 23% of the looks | 0.49 | not reached | **not supported** |
| G4 | −3.7 [−9.8, +2.0] | 0.27 | not reached | **not supported** |

As fixed above, a failed test here is not reported as "no effect". G1 has the predicted sign but does not pass the correction. Descriptions written after the tests are in `results/second_system_describe.json`
(`scripts/second_system_describe.py`). Labels are automatic.

**The power estimate above was too hopeful.** The yield intervals are about 12 points wide, so an effect near 9 points, not 5, would be needed to be found 80% of the time.
