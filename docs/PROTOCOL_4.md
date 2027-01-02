# Protocol 4: the frozen Gemma system on a benchmark it has never seen

Written on 2 January 2027, before any Gemma answer on MMLongBench-Doc existed. Run once. Nothing below may change after the run starts.

## What is frozen

- The live system `configs/live_gemma.yaml`: Gemma 4 26B (`gemma-4-26b-a4b-it`, free Gemini API) reads the four best pages by keyword search,
  and the next two pages as well only if it refused. Prompt, image size and scoring are those of `scripts/second_system.py`.
- The threshold for the 10% limit, **0.951**, from `sagedoc/calibration/profiles/live_gemma.json`, fitted on 1,266 LongDocURL questions.
- The score `protocol_2_tests.second_score`. The labels: `sagedoc.eval.metrics.is_correct` (rule-based).

## Data

All 1,091 questions over the 135 PDFs of MMLongBench-Doc, in the order of `scripts/mmlb_gemma_run.py`. The Gemma system and its threshold have never
seen this benchmark. The Qwen system was developed on it in December, which does not touch anything frozen here. Unlike LongDocURL, search runs over
every page of the PDF, and 244 questions have no answer in the document ("Not answerable" is then right). These are part of the shift being tested.

## Tests (both must pass for "the threshold transfers")

- **M1, risk holds under a change of benchmark.** Wrong answers shown, averaged over documents, at the frozen threshold. Passes if the upper end of the
  95% interval (10,000 resamples of whole documents) is below 15% and the point value is at most 10%. The same margin as test A1 of Protocol 3.
- **M2, the score still ranks answers.** Share of shown answers that are right, minus the accuracy of always answering (first look).
  Passes if the lower end of the 95% interval is above 0.

## Reported whatever the tests show (descriptive)

Right answers shown, wrong answers over all questions and over shown answers, share shown, the same with a threshold recalibrated on random halves of the
MMLongBench-Doc documents, risk–coverage curve and AURC, results by document type and for questions without an answer, and cost per question.

## Stopping and failures

Questions that fail after retries are retried on the next run. If more than 5% of the questions have no record after all runs, no verdict is given.
The free daily limit may spread the run over several days; no result is looked at before all records exist (the run prints counts only).
