# Hostile review of the research version

25 December 2026. Written by the same AI assistant that did the work, acting as an unfriendly reviewer. **It is not an independent or human review.** An outside reader is still needed.

**Verdict as that reviewer: reject at a main conference (4/10), borderline accept at a workshop (6/10).**

| # | Objection | Is it right? | What was done, or what is left |
|---|---|---|---|
| 1 | *Everything rests on logs you had read.* | Yes. | Tests H1 to H5 and R1 to R3 are fixed; two of three unseen shards are run and sealed. The paper labels each result as exploratory. |
| 2 | *You tried six rules and report the best.* | Yes. | Picking the rule on half of the documents and measuring on the other half cuts the gain from +2.1 to about +1.5 points on LongDocURL (+4.1 to +2.7 with judged labels), and to 0 on MMLongBench-Doc. Both are in the paper. R3 tests it on unseen documents. |
| 3 | *The check rule works on one benchmark only.* | Yes. | Stated in the abstract. MMLongBench-Doc has few shown answers and many scans, so there is little to gain or detect, but we cannot prove that this is the reason. |
| 4 | *"Unchanged" is trivially true if the loop stopped at once. Then there was no check.* | Partly. 223 LongDocURL answers stopped at the first look, 241 were looked at again and stayed the same. | The two groups are now reported apart. The second group is right as often as the first (59 against 61%), with much lower first scores, so the check does add information. |
| 5 | *"Look Again, Then Trust" (December 2026) already uses stability under a second look.* | Yes, on single images, with agreement with the full-image answer as the target. | Cited as the closest work. Our claim is limited to certified yield against reference answers on long documents, and to the paired comparison with using the same looks for new answers. |
| 6 | *That retrieval hurts abstention is known (DeclineCraft, Over-Searching).* | Yes. | Cited. No priority claimed. |
| 7 | *The theory is one line of algebra.* | Yes. | Called an identity with elementary consequences. No theorem claimed. |
| 8 | *One weak system at 30 to 40% accuracy. A better verifier could remove the effect.* | Possible. | A second, unrelated system (Gemma 4) was run on 745 questions from 132 unseen documents. **None of its four fixed tests is supported after correction.** Accuracy +3.2 [+1.4, +5.0], yield −1.6 [−10.9, +1.6], check +1.2 [−6.2, +5.9]. Only the direction of accuracy against yield agrees. It is also small, uses keyword search only, and has the same kind of weak self-confidence. A strong commercial system was not run because of cost. |
| 9 | *You do not run published systems.* | Yes. | Only our versions of their ideas, on our records. The table says so. A small trained trigger was added after this objection. On LongDocURL it learns the refusal rule (99% the same choices) and does not beat it. The published SIM-RAG and Stop-RAG models were not run. |
| 10 | *Labels are automatic and noisy.* | Yes. 120 of 1,038 answers differ between two methods. After completing the judged labels, H2b passes with rule labels (−3.3 [−5.9, −0.5]) and **not** with judged labels (−2.1 [−5.3, +0.8]) on old data. The check rule passes with both (+2.1 and +4.1). | Blinded package for two annotators is ready. No human label exists. This is the largest open threat to validity. |
| 11 | *You saw the accuracy of one unseen shard.* | Yes. | Disclosed in both protocols and the paper. Tests H1 to H5 were fixed before. R1 to R3 were not blind to those numbers. |
| 12 | *Many tests at 5% each.* | Yes. | Every test is listed with its p-value; the family structure is written down before the run. The chance of one false positive over all of them is above 5%, and we say so. |
| 13 | *10% risk with 25% coverage means about 40% of shown answers are wrong. Who would use that?* | Fair. | The paper states it in Section 3. The study is about what to measure, not a product. |
| 14 | *The check costs all the extra looks to gain two points.* | Fair. | Cost is in the table. For accuracy alone, the refusal rule is cheaper. |
| 15 | *Your own second system shows that a plain redraft gives the same agreement signal, so the "second look" is not what matters.* | Fair for that system: G4 is not supported and points the other way (−3.7 [−9.8, +2.0]). | Reported in Section 5.8. The first system has no redraft arm, so it cannot answer this. A redraft arm is the next GPU experiment. |

## What would change the verdict

1. R3 and H2b pass on unseen documents. (The second system did not help: its version of R3 was not supported.)
2. Two people label the sample and the sign of the main gains survives.
3. One stronger reader and one trained trigger are run on the same questions.
