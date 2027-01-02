# Accuracy against safe coverage

What a second look does to accuracy and to the right answers that may be shown under a risk limit. Everything here is elementary: an
identity, consequences of concavity, and counterexamples. We claim no new theorem. The use of it is practical: it gives two numbers that can
be read from logs and that say whether extra attempts can pay. Checked numerically in `tests/test_theory.py`; measured on the logs by
`scripts/look_again_rules.py`.

## Setting

A question is drawn at random. Arm k (0 = one look, 1 = after looking again) gives a draft with score S_k. A refusal has score 0 and is never
shown. For a threshold t let

- R_k(t) = P(score at least t and right), W_k(t) = P(score at least t and wrong). Both fall as t rises.
- a_k = R_k(0): share of questions with a right real answer ("accuracy without refusals").
- α: limit on wrong answers shown, as a share of **all** questions. t_k is the smallest threshold with W_k(t_k) ≤ α.
- V_k = R_k(t_k): certified yield. ΔR(t) = R_1(t) − R_0(t), ΔW(t) = W_1(t) − W_0(t).

Finite-sample calibration replaces t_k by a slightly larger value. It does not change the argument.

## Identity 1: what the limit takes back

> V_1 − V_0 = ΔR(t_0) − [R_1(t_0) − R_1(t_1)]

*Proof.* Add and subtract R_1(t_0). ∎

The first term is the gain if the threshold could stay. The second is the price of restoring the limit. Suppose both arms use the whole
limit (W_0(t_0) = W_1(t_1) = α), and ΔW(t_0) > 0. Then t_1 > t_0, and exactly ΔW(t_0) wrong answers must be removed. With

> ρ = [R_1(t_0) − R_1(t_1)] / [W_1(t_0) − W_1(t_1)], the right answers lost per wrong answer removed,

we get **V_1 − V_0 = ΔR(t_0) − ρ ΔW(t_0)**. So yield rises if and only if the new answers that pass the old threshold have odds
ΔR/ΔW above ρ. Three conditions follow for "accuracy rises, yield does not":

1. a_1 > a_0, and
2. either the new right answers score below t_0 (then ΔR(t_0) ≤ 0), or
3. their odds above t_0 do not exceed the price ρ.

These are necessary and sufficient under the assumptions above. They are a restatement, not a discovery.

If the odds of being right do not fall as the score rises, ρ lies between the odds at t_0 and at t_1, because it is an average of the odds over
the answers between the two thresholds. New answers that are only as good as the *marginal* old ones therefore add nothing.

## Proposition 4: more attempts of the same quality

Let f(w) be the largest right share that can be shown with wrong share w in arm 0. Assume f is concave with f(0) ≥ 0 (true if the odds do not fall as
the score rises, or if one may randomise between thresholds). Let arm 1 make c > 1 times as many attempts, with the same mix of scores and
correctness. Then:

1. V(c) = c f(α/c), and V(c) ≥ V(1): yield does not fall.
2. The share of right answers that is shown, V(c)/(c a_0) = f(α/c)/a_0, does not rise.
3. Where f is differentiable, d log V / d log c = 1 − ρ/ρ̄ at c = 1, with ρ = f′(α) the odds at the threshold and ρ̄ = f(α)/α the odds among
   all shown answers.

*Proof.* Arm 1 has R_1 = c R_0 and W_1 = c W_0, so the limit α allows W_0 = α/c, which gives the formula. For concave f with f(0) ≥ 0, f(w)/w does not
increase in w, so c f(α/c) = α · f(α/c)/(α/c) does not decrease in c. f is non-decreasing, which gives 2. Differentiate log c + log f(α/c) for 3. ∎

**Reading.** Accuracy grows in proportion to attempts. Yield grows only by the fraction 1 − ρ/ρ̄ of that.
- A score that carries no information has ρ = ρ̄. **Then no number of extra attempts raises yield**, although accuracy rises in proportion.
- A score that ranks perfectly shows every right answer before any wrong one. Then ρ = 0 at the limit and yield rises in full.

So the ability of the score to rank, not the number of attempts, decides how much of an accuracy gain survives.

## Counterexamples

Score values are 0.9 and 0.8. Limit α = 0.10. Shares of all questions.

| | right at 0.9 | wrong at 0.9 | right at 0.8 | wrong at 0.8 | accuracy | yield |
|---|---|---|---|---|---|---|
| One look | 0.15 | 0.05 | 0.15 | 0.10 | 0.30 | 0.15 |
| A: accuracy up, yield down | 0.10 | 0.05 | 0.30 | 0.20 | 0.40 | 0.10 |
| B: accuracy down, yield up | 0.25 | 0.10 | 0.00 | 0.20 | 0.25 | 0.25 |

So neither quantity bounds the change in the other. The only general limit is V_k ≤ a_k.

## When is another look worth it?

For one question x, let g(x) be the expected change in "right and shown" and h(x) the expected change in "wrong and shown" at the current
threshold, and c the cost of a look in units of right answers. To first order, looking again helps if g(x) − ρ h(x) > c. This is the usual
Lagrangian argument for selective prediction (Franc, Prusa and Voracek, *Optimal Strategies for Reject Option Classifiers*, JMLR 2023, cover the one-look
case). A question that already has a shown right answer can only lose. A refusal can only gain a right answer, but it can also bring a new wrong one. This
motivates the rule tested in `docs/PROTOCOL_2.md`: look again only after a refusal.
