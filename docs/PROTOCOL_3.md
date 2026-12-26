# Third protocol: show an answer only if a second draft agrees

Fixed on 26 December 2026, before any of the documents below was sent to Gemma. Scripts: `scripts/agreement_run.py`, `scripts/agreement_test.py`.

## Why

The live Gemma system shows few right answers at the 10% limit. In its 745 old records the model rarely changes an answer when it is sampled again on the same pages
(8% of its answers), but the answers it changes are right only 25% of the time, against 68% for those it repeats. The rule below was found on these records, after trying
five variants, so the numbers that suggested it (40% right answers shown, against 28%) are inflated. Part of the gap may come from many answers sharing one stated chance.
In random halves of the old documents the typical gain was only about 2 points at 10%, and 5 points averaged over four limits.
R3 and G2 in `PROTOCOL_2.md` tested agreement with a *second look at more pages*, and were not supported. This test is about a second draft from the *same* pages.

## Rules compared

- **Live rule**: the first answer, or the second look's answer if the first was a refusal. Score: the stated chance.
- **Agreement rule**: if the first look gives an answer, ask again with the same pages and prompt at temperature 1. Show the first answer only if both texts are equal after
  lowercasing and trimming, and the mean of the two scores reaches the threshold. An answer found only after a refusal is never shown as approved.
- **Mean of two** (description only): the same mean without the need to agree. It tells whether agreement matters, or only the averaging.

## Data

The 103 documents (521 questions) of the 236 unseen LongDocURL documents that have no Gemma record at all, in the seeded order of `protocol/agreement_docs.txt`.
The first system (Qwen) has answered these questions and its results are known, but no Gemma answer on them exists.
The run goes through all of them. If it is not complete by 27 December, 23:59 UTC, the whole documents finished by then count. The run prints counts and never accuracy.

## Thresholds

Computed once from the 745 old records with the method of the app and stored in `protocol/agreement_thresholds.json`. They are not refitted on the new documents,
so the test asks what a user would get.

## Tests, in fixed order, run once

Intervals: 95%, 10,000 document resamples. Each test counts only if the one before it passes, so no further correction is needed.

- **A1. Risk.** At the 10% limit, the share of questions with a wrong shown answer, averaged over documents: upper end below 15%.
- **A2. Use.** At the 10% limit, right answers shown with the agreement rule minus the live rule, as a share of all questions: lower end above 0.
- **A3. Not only at one limit.** The same difference averaged over the limits 5, 10, 15 and 20%: lower end above 0.

**Decision.** The app switches to the agreement rule only if A1 and A2 pass. Otherwise it stays as it is and the result is reported.
A1 is a loose check: with 103 documents the interval is about ±3 points, so it cannot show that the risk is at most 10%. The measured value is reported too.
A2 can pass although more wrong answers are shown, as long as they stay within the limit. Wrong answers are therefore reported beside right ones.
Labels are rule-based, as in the earlier tests.

## Result (26 December 2026, 17:10 UTC)

All 521 questions were answered. The raw records were committed before the test script ran, and the script ran once. Output: `results/agreement/test.json`.

| Test | Estimate, points | Verdict |
|---|---|---|
| A1, risk at 10% | 12.6 [8.5, 17.3], needed an upper end below 15 | **not passed** |
| A2, right answers shown at 10% | +11.9 [+8.4, +15.4] | does not count, because A1 failed |
| A3, average of four limits | +3.7 [+2.0, +5.5] | does not count |

**The app keeps the live rule.** The agreement rule showed far more right answers at 10% (40.9% against 29.0%), but also twice as many wrong ones (12.9% against 6.5%). At 15% and 20% it had no gain.

Description, after the test: with all 1,266 Gemma questions as calibration data, the agreement rule needs a threshold of 0.951 instead of 0.947 at the 10% limit, and then shows 29.1% right answers against
28.6% for the live rule. The gain came from one group of answers that share a stated chance of 95%, which sits just at the border of the 10% limit. It was not a better way to tell right from wrong answers.

The live rule kept near its limits on the new documents: measured risk 5.8, 7.1, 16.6 and 22.4% at limits of 5, 10, 15 and 20%. The app is now calibrated on all 1,266 questions. The 10% threshold did not change. At 5% it
now shows no answers, because even the surest answers are wrong slightly too often.
