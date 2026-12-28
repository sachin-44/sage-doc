# Checking answers by hand

**Goal.** Measure how often the automatic labels are wrong, and whether the main findings survive the corrections. No human labels exist yet.

## Who and how much

- Two annotators who read English well, working alone. They do not see each other's labels, the automatic label, the score, or which look
  the answer came from. A third person settles disagreements.
- 239 answers: the first 20 are practice, the other 219 count. About one minute each, so about four hours a person. Take breaks.
- Why this many: with a label error rate near 12% (the two automatic methods disagree on 120 of 1,038 answers), the 95% interval on the error rate is
  about ±4 points for a simple random sample. The sample is stratified, and `analyse_annotations.py` weights it back.

## What to do for each answer

Open `tool.html` in a browser. You see a question, the reference answer from the benchmark, the page images the benchmark lists as evidence,
and one answer to judge.

1. Read the question and find the answer on the pages yourself.
2. Choose one label:
   - **Right**: a reader would accept the answer as complete and correct. Different wording, units written out, or a different order of a list is fine.
   - **Wrong**: any required part is missing, extra wrong items are added, or the value differs. A refusal is wrong if the pages hold the answer.
   - **Ambiguous**: the question or the reference allows more than one reading, and the answer fits one of them.
   - **Cannot tell**: the pages shown are not enough to decide.
3. Tick **reference is wrong** if the pages contradict the benchmark's own answer. Judge the answer against the pages, not against the reference.
4. Write a short note for Ambiguous and Cannot tell.

Numbers: the same value after normal rounding is right. "12.4 million" and "12,400,000" are the same. A missing unit is right if only one unit is possible.
Lists: all items must be there. Titles: small differences in punctuation or numbering are fine.

Do not search the web. Do not ask an AI model. Do not change labels after the practice round is discussed.

## Practice round

Both annotators label the first 20 alone, then compare and discuss. These 20 are never counted. The guidelines may be clarified once, now.
The clarified text is saved with a date before the rest are labelled.

## After labelling

1. Each annotator exports `labels_<initials>.csv` from the tool.
2. `python annotation/analyse_annotations.py agree labels_A.csv labels_B.csv` prints raw agreement, Cohen's kappa and Gwet's AC1, and writes the
   list of disagreements.
3. The third person labels only that list, without seeing who chose what.
4. `python annotation/analyse_annotations.py result labels_A.csv labels_B.csv labels_third.csv key.csv` gives the weighted error rates.

## Decided in advance

- If kappa is under 0.6, the labels are not used. The guidelines are rewritten and a new sample is drawn.
- Ambiguous and Cannot tell are left out of the main error rate. They are then counted once as all right and once as all wrong.
- Sensitivity of the paper: the error rates of the automatic label (separately for right and wrong labels, and separately for the first and the last look) are used
  to correct the accuracy gain. If the corrected gain or its sign changes, the paper reports both and the abstract says so.
- A clear difference in error rate between first-look and last-look answers would be a threat to every comparison, and is reported first.
- Labels made by AI models are never entered as human labels.

## Change of 29 Dec 2026, before any answer was labelled

The author works alone, so there is one checker and no third person. The two-checker plan above stays the better design.

- The checker labels the 20 practice answers and then the next 100 in the order shown (A021 to A120). The order is random, so these 100 are a random part
  of the 219. The stopping point is fixed now. All 219 may be labelled instead, but only if that is decided before the key is opened.
- At least three days later the checker labels A021 to A050 again, in a private browser window, without seeing the first labels.
- Agreement of the two rounds is reported as consistency of one person. It is not agreement between people.
- Every report says: "checked by one person, the author, who did not see the automatic label, the score or the look". It is not called independent validation.
- The checker does not open the key file before both rounds are exported.
