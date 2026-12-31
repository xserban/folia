# Statistics of evaluation scores

Source: https://xserban.github.io/folia/frontier-systems/posts/f8-score-statistics/ · Version 0.22 (2026-12-27) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Miller 2024, Section 2 Analysis framework], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how much a score says about a model, and when a difference between two models is more than chance. No knowledge of statistics is assumed. This lecture opens Part 8. Lecture 8.2 continues with scores that are given by people and by other models, and 8.3 with the construction of benchmarks.*

## Introduction

A language model answers 200 test questions, and 124 of its answers are right. The report states a score of 62%. A second model reaches 68% on the same questions. Is it better, or would the order change if the test had contained 200 other questions of the same kind? Decisions about releases, purchases, and further training depend on differences of this size, and the two percentages alone do not answer the question.

This lecture explains how far chance can move a score, and how large a difference has to be before it is more than chance. It begins with one small evaluation, which is calculated completely by hand. General rules follow only afterwards, each with the conditions under which it holds. Throughout, we assume that every answer has been graded correctly. Whether the grading is right, and whether the questions measure what they should, are subjects of Lectures 8.2 and 8.3.

**Running example.** An evaluation consists of 200 questions about 40 texts, with five questions about each text. Every answer is either right or wrong. Model A answers 124 questions correctly, or 62%, and Model B 136, or 68%. Later, Model A answers every question five times. All these numbers are invented. They were chosen so that each step can be recalculated by hand, and so that the conclusion changes when a further property of the data is taken into account. In real evaluations, the methods can also agree. §4, §5, and §7 add published results.

**Outline.** The background defines the basic terms. §1 follows the example from the score to the comparison of the two models and shows what six ways to read the same numbers would conclude. §2 generalises the comparison, plans the number of questions, and explains why the best of many scores is too high. §3 treats small samples and scores close to 0% or 100%. §4 examines repeated attempts, §5 questions that belong together, and §6 questions of different difficulty. §7 applies the methods to published reports of five companies.

**To remember.** A score is a measurement on a sample of questions. It needs a statement of how far chance can move it before it can support a decision.

## Background: question, attempt, score, and grader

**In short.** An evaluation asks a model a fixed set of questions and grades the answers. The score is the share of right answers. If a model answers the same question several times, each answer is one attempt.

An *evaluation* presents a fixed set of *questions* to a model. If the model has to carry out work, for example to repair a program, the unit is called a *task*. This lecture says “question” for both unless the difference matters.

An *attempt* is one answer of the model to one question. Models usually select their tokens at random with probabilities that they calculate, so two attempts at one question can differ. They can even differ when this randomness is switched off (see Lecture 1.4 §6). Sources also call an attempt a trial, a sample, or a run.

A *group* consists of questions that are related to each other, for example because they refer to the same text.

A *grader* decides whether an attempt is right. It can be a program that compares the answer with a solution, a person, or another model.

The *score* is the share of right answers among all graded answers. We state differences between scores in *points*: 68% is 6 points higher than 62%.

**To remember.** Attempts, questions, and groups are three different things to count. Most errors in this lecture arise when one of them is counted in place of another.

## 1. One small evaluation by hand

**In short.** With 200 independent questions, a score of 62% means that values between about 55% and 69% are plausible for the model. Two models are compared most precisely question by question on the same questions. If several questions belong to one text, the texts have to be counted and not the questions. In the example, which was constructed for this purpose, the advantage of 6 points is then no longer shown.

The example needs only means, squares, and square roots. Each subsection adds one property of real evaluations to the numbers.

### The score as an estimate

The 200 questions are of interest only as representatives of many others that could have been asked: other questions, about other texts of the same kind. The *true score* of a model is the share that it would answer correctly over all of them. It cannot be observed. The score of 62% is an estimate of it.

This view is an assumption about how the questions came about. Miller, who described it for language models in 2024, supposes that “the questions in an eval do not represent all possible questions, but instead were drawn at random from a (hypothetical, infinite, unseen) super-population of questions” [Miller 2024, Section 2 Analysis framework]. Real benchmarks are rarely drawn at random. Their authors collect what is available and select from it. The calculation then holds for questions that would have been collected and selected in the same way, and for no others. A score on school mathematics says nothing about medical questions, however many there were.

**To remember.** A score estimates the share of right answers over all questions of the same kind. State which kind this is.

### Standard error and interval

How much would the score change with 200 other questions? For answers that are right or wrong, the usual size of this change can be calculated from the score alone, provided that the questions are independent of each other. It is called the standard error. Multiply the share of right answers by the share of wrong ones, divide by the number of questions, and take the square root. The questions of the example are not independent, since five of them belong to each text. We ignore this at first and correct it below.

For Model A, this gives √(0.62 × 0.38 ÷ 200) = 0.034, or 3.4 points. The 95% interval (short for 95% confidence interval, as in Lecture 1.4 §7) reaches 1.96 standard errors to each side, so it extends from about 55% to 69%. For Model B it extends from about 62% to 74%.

> **Calculation.** Standard error and interval of Model A: 0.62 × 0.38 = 0.2356; √(0.2356 ÷ 200) = 0.0343, or 3.4 points; 1.96 × 3.43 = 6.7 points; 62 ± 6.7, or 55.3 to 68.7

> **Calculation.** The same for Model B: √(0.68 × 0.32 ÷ 200) = 0.0330, or 3.3 points; 68 ± 6.5, or 61.5 to 74.5

The factor 1.96 belongs to the *normal distribution*, the bell-shaped curve that averages of many independent values approach. In this distribution, 95% of the values lie within 1.96 standard errors of the centre.

Two rules follow. The product of the shares is largest at 50%, so the interval of a score extends at most about 100 ÷ √N points to each side, where N is the number of independent questions: 7 points for 200 and 3 points for 1,000. And the number stands under a square root, so an interval half as wide requires four times as many questions.

**To remember.** With 200 independent questions, a score lies within about 7 points of the true score in at least 95 of 100 evaluations. The closer the true score is to 0% or 100%, the smaller the usual distance. An interval half as wide requires 800 questions.

### What the interval means

An interval of 55% to 69% can be read as follows: these are the true scores with which a result of 62% is compatible. The figure of 95% describes the method. If many evaluations were carried out, each with new questions and its own interval, about 95 of 100 intervals would contain the true score. We tested this by simulation: for a model with a true score of 62%, 200 questions were drawn again and again, and 94% of the intervals contained the 62%.

Three other readings are common and wrong.

- *“The true score lies in this interval with a probability of 95%.”* The method does not state this. The statement needs an additional assumption about which true scores were plausible before the evaluation (§3).
- *“A repetition would give a score between 55% and 69% in 95% of cases.”* The repetition has its own chance. In the simulation, only 83% of the repeated scores fell into the first interval.
- *“All uncertainty is contained in the interval.”* It covers the selection of the questions, and in the answers the chance of a single attempt. It does not cover errors of the grader, a different prompt, questions that the model has seen in training, or questions of another kind. These can shift a score by more than its interval (§7).

**To remember.** The 95% belong to the method: in 95 of 100 evaluations, such an interval contains the true score. It covers only the chance in the selection of questions and in the answers.

### Two models on the same questions

The texts are still ignored in this subsection. The intervals of the two models overlap, since they share the range from 61.5% to 68.7%. It does not follow that no difference is shown. Overlap is the wrong criterion, for two reasons. The first is that the standard error of a difference is smaller than the sum of the two standard errors, because it is unlikely that chance moves both scores by a large amount in opposite directions.

If each model had received 200 questions of its own, the squares of the standard errors would add up. The standard error of the difference would be √(3.43² + 3.30²) = 4.8 points, and the difference would be 6 ± 9.3 points. This interval contains zero, so a difference would not be shown.

> **Calculation.** Difference of two separate samples: √(3.43² + 3.30²) = 4.76 points; 6 ± 1.96 × 4.76 = 6 ± 9.3, or −3.3 to 15.3

The second reason is more important. Both models answered *the same* questions. Some questions are easy for both and some are difficult for both. Such questions influence both scores in the same way and say nothing about the difference. A comparison *question by question* removes them. This is also called a *paired* comparison.

We now need the result for every question, and not only the two scores.

|             | B right | B wrong | Sum |
|:------------|--------:|--------:|----:|
| **A right** |     117 |       7 | 124 |
| **A wrong** |      19 |      57 |  76 |
| **Sum**     |     136 |      64 | 200 |

The models agree on 174 questions. Only 26 questions distinguish them: B wins 19 and A wins 7. For each question we write +1 if only B is right, −1 if only A is right, and 0 otherwise. The mean of these 200 values is 0.06, the same 6 points as before. Its standard error is only 2.5 points, and the difference is 6 ± 4.9 points, or 1 to 11.

> **Calculation.** Difference question by question: 19 differences of +1, 7 of −1, and 174 of 0; Mean: (19 − 7) ÷ 200 = 0.06; Mean of the squares: 26 ÷ 200 = 0.13; Variance: 0.13 − 0.06² = 0.1264; √(0.1264 ÷ 200) = 0.0251, or 2.5 points; 6 ± 1.96 × 2.51 = 6 ± 4.9, or 1.1 to 10.9

This interval does not contain zero. The same answers that showed nothing as separate samples now show an advantage of B. No further question was asked. If the questions are independent, this conclusion is justified.

**To remember.** Compare two models on the same questions and calculate with the difference for each question. Two overlapping intervals do not mean that no difference is shown.

### Questions that belong together

The questions of the example are not independent. Five of them refer to the same text. If a model misunderstands a text, it probably answers several of the five questions wrongly. The 200 questions then contain less information than 200 questions about 200 different texts.

Figure 1 shows where the 26 questions are. The two models differ in 16 of the 40 texts by their number of right answers, and in the other 24 they are level. In two texts, B answers three questions more than A. These are not three independent observations in favour of B, but possibly the consequence of a single passage that A misread.

**Figure 1.** Results of both models on the 200 questions. Each column is a text, and each square one question about it. Only 26 squares distinguish the models, and many of them belong to the same few texts. Below, the difference of 6 points is shown with three 95% intervals, of which the first two ignore the texts. *Try:* spread the differences over more texts. The scores and the first two intervals stay the same, and only the interval by text becomes narrower. *Simplified:* the data are constructed, and the texts are ordered by their difference.

The remedy is to count texts. For each text, we subtract the number of right answers of A from that of B:

| Difference in a text (B − A) |  +3 |  +2 |  +1 |   0 |  −1 |  −2 |
|:-----------------------------|----:|----:|----:|----:|----:|----:|
| Number of texts              |   2 |   4 |   5 |  24 |   3 |   2 |

The mean of the 40 values is 0.3 of five questions, again 6 points. Their standard deviation, the usual distance of a single value from the mean (calculated as in Lecture 1.4 §7), is 1.09 questions. The standard error is 1.09 ÷ √40 = 0.17 questions of five, or 3.4 points. The difference is 6 ± 7.0 points, or −1 to 13.

> **Calculation.** Difference text by text: Sum of the 40 differences: 12 questions, mean 0.30; Sum of their squares: 50; Variance: (50 − 40 × 0.30²) ÷ 39 = 1.19, standard deviation 1.09 questions; 1.09 ÷ √40 = 0.172 questions of five, or 3.45 points; 6 ± 2.02 × 3.45 = 6 ± 7.0, or −1.0 to 13.0

With 40 values, the factor is 2.02 and not 1.96. The standard deviation was itself estimated from these few values, and the t distribution takes this into account (see Lecture 1.4 §7).

The interval now contains zero. The evaluation does not show that B is better, and it does not show that the models are equal. Anything between a small disadvantage and an advantage of 13 points remains plausible.

The example was constructed so that the conclusion changes at this step. Within a text, the differences between the models have a correlation of about 0.2. With a sufficiently weaker relation or a larger advantage, both calculations would lead to the same conclusion. The published values in §5 range from almost no effect to an interval three times as wide, and we do not know what is usual for current benchmarks.

In the example, ignoring the texts would have been a serious error. In our simulation with two equally good models and texts of this kind, the comparison question by question declared one of them better in about one of six evaluations, whereas a 95% interval promises one of twenty.

The interval of a single score widens for the same reason. By text, the score of Model A is known only to 53% to 71%.

**To remember.** If questions belong together, calculate by group and not by question. In the example, the advantage of B is then no longer shown.

### Five attempts at each question

One may hope to compensate for the small number of questions by asking each of them several times. Let Model A answer every question five times. It produces 1,000 answers, of which 620 are right.

| Right answers in five attempts |   0 |   1 |   2 |   3 |   4 |   5 |
|:-------------------------------|----:|----:|----:|----:|----:|----:|
| Number of questions            |  36 |  18 |  20 |  22 |  24 |  80 |

For each question we take the share of right attempts, that is 0, 0.2, and so on up to 1. The 200 shares have a mean of 0.62 and a standard deviation of 0.39. The standard error is 0.39 ÷ √200 = 2.8 points, and the interval is ± 5.4 points. With one attempt it was ± 6.7. If the 1,000 answers were counted as 1,000 questions, the result would be ± 3.0.

> **Calculation.** Five attempts at each question: Standard deviation of the 200 averages: 39 points; 39.0 ÷ √200 = 2.76 points, interval ± 5.4; Counted wrongly as 1,000 questions: √(0.2356 ÷ 1,000) = 1.53 points, interval ± 3.0

Five times the work has reduced the interval by only a fifth. The reason is visible in the table: 116 of the 200 questions are answered always or never correctly, and further attempts at them add nothing. Attempts remove the chance in the *answers*. The chance in the *selection of questions* remains, since there are still only 200. The narrow interval of ± 3.0 is wrong. In our simulation, such intervals contained the true score in 72% of cases and not in 95%.

For simplicity, this calculation treats the 200 questions as independent. With the 40 texts, one would average over all attempts at the questions of a text and calculate by text, as before. The interval would then be wider.

**To remember.** Average the attempts at each question first, and then count questions. More attempts cannot replace more questions.

### The same numbers read in six ways

| Way of reading                     | Result             | Conclusion                 | What is wrong                                                                                    |
|:-----------------------------------|:-------------------|:---------------------------|:-------------------------------------------------------------------------------------------------|
| Compare the two scores             | 68% against 62%    | B is better                | Chance and the texts are ignored                                                                 |
| Compare the two intervals          | 55–69% and 62–74%  | No difference              | An overlap does not exclude a difference, and the texts are ignored                              |
| Two separate samples               | 6 ± 9.3 points     | Not shown                  | The same questions were used, so information is lost, and the texts are ignored                  |
| Question by question               | 6 ± 4.9 points     | B is better                | The questions of a text are treated as independent                                               |
| Five attempts counted as questions | A: 62 ± 3.0%       | A is clearly below B’s 68% | 1,000 answers are not 1,000 questions, the texts are ignored, and B’s own uncertainty is missing |
| **Text by text**                   | **6 ± 7.0 points** | **Not shown**              | **Nothing, if the texts are independent**                                                        |

The third and the last row arrive at the same conclusion, but not for the same reason, and with other data they would differ. The last one is preferable because it uses the common questions and also respects the texts.

What should be done with the result? It depends on the decision. If B costs the same as A, one may still choose B, because the best estimate is in its favour. A claim that B is better requires more texts. §2 calculates how many.

**To remember.** Depending on the calculation, the same answers seem to support three different conclusions. The right one follows from the question: what was drawn independently?

## 2. Comparing two models

**In short.** One rule covers all designs: calculate one difference for each independent unit, and compare the mean of these differences with its standard error. The same rule, read backwards, gives the number of units that an evaluation needs. If an interval contains zero, the models are not shown to be equal. And the best of many scores is too high on average.

### One rule for all designs

§1 used the same calculation three times, for questions, texts, and averages of attempts. Only the *unit* changed, that is, the smallest thing that was drawn independently. In general, let there be n units, and let each one contribute one difference between the two models. Then

$$
\text{difference} = \bar d \;\pm\; t\,\frac{s}{\sqrt{n}}
$$

where $\bar d$ is the mean of the n differences and $s$ their standard deviation. The factor $t$ is 1.96 for hundreds of units, 2.02 for 40, 2.26 for 10, and 2.78 for 5. If the interval does not contain zero, the difference is called *statistically significant*.

The method has four conditions. Each has a substitute if it fails.

| Condition                                                  | How it fails                                                                     | What to do                                                                                                                    |
|:-----------------------------------------------------------|:---------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------|
| The units are independent                                  | Questions share a text, a translation, or a program repository                   | Use the group as the unit (§5)                                                                                                |
| Both models had the same questions and the same conditions | One result comes from a published report with other questions or another prompt  | If only the questions differ, treat them as separate samples. If the prompt or another condition differs, evaluate both again |
| There are enough units, and no single one dominates        | 20 questions, or a score near 100%                                               | Methods for small samples (§3)                                                                                                |
| The comparison was fixed in advance                        | The best of ten models, or the most favourable of twenty benchmarks, is reported | Repeat it with new questions (below)                                                                                          |

The second condition deserves attention. Comparison question by question requires results for every question, and most reports contain only the score. For separate samples, the squares of the two standard errors are added. This is possible even if two reports used different random questions of one evaluation [Miller 2024, Section 4.1 Unpaired analysis], but the interval is wider. Miller calls the gain of the comparison by question a “free” reduction in estimator variance [Miller 2024, Section 4.2 Paired analysis], since it costs no further answer. It is large when the models find the same questions difficult. If they do not, nothing is gained.

How much the same questions save

Let r be the correlation between the results of the two models. It is 0 if they have nothing in common and 1 if they agree on every question. If both have about the same standard error, the squared standard error of the difference shrinks by the factor 1 − r. The number of questions for a given precision shrinks by the same factor.

| Correlation r      | Factor for the number of questions | Factor for the interval |
|:-------------------|-----------------------------------:|------------------------:|
| 0                  |                                  1 |                       1 |
| 0.3                |                                0.7 |                    0.84 |
| 0.5                |                                0.5 |                    0.71 |
| 0.72 (our example) |                               0.28 |                    0.53 |

In the example, 4.76 points become 4.76 × 0.53 = 2.5. In a fictional example by Miller, the correlations of two models on three evaluations are 0.50 [Miller 2024, Table 5], 0.64 [Miller 2024, Table 5], and 0.37 [Miller 2024, Table 5]. A negative correlation, which is unusual, would increase the variance [Bowyer et al. 2025, Section 3.4 Failure of CLT-Based Confidence Intervals in Paired Model Comparison Settings].

**To remember.** Two models that find the same questions difficult need far fewer questions for a comparison.

**To remember.** First determine the independent unit. Then calculate one difference for each unit, their mean, and its standard error.

### Planning the number of questions

Before an evaluation, the calculation can be reversed. How many units are needed so that a difference of a given size is detected? *Detected* means that the interval excludes zero. Since chance affects every evaluation, one has to state how often this should succeed. The usual requirement is 80%, called the power of the evaluation. This leads to the rule of Lecture 1.4 §7, which rounds the factor to 8 and adds two units, because the standard deviation is itself only estimated. For many units, the addition is negligible:

$$
n \approx 7.85 \left(\frac{s}{\text{difference}}\right)^2
$$

The standard deviation of the difference for one text was 1.09 of five questions, or 21.8 points. To detect a true difference of 6 points in 80% of evaluations, 104 texts with 520 questions are needed, in place of 40 texts with 200. For 3 points it would be 415 texts. Conversely, the 40 texts detect with this reliability only a difference of about 10 points.

> **Calculation.** Texts needed to detect 6 points: Factor: (1.96 + 0.842)² = 7.85; Standard deviation for one text: 1.09 of five questions = 21.8 points; 7.85 × (21.8 ÷ 6)² = 104 texts, or 520 questions; For 3 points: 7.85 × (21.8 ÷ 3)² = 415 texts

> **Calculation.** Smallest difference that 40 texts detect: (2.02 + 0.85) × 3.45 = 9.9 points

This last number, the minimum detectable effect, is the most useful one to calculate before an evaluation is run. If it is larger than any difference that one expects, the evaluation will probably not answer the question. If B were truly better by 6 points, an evaluation with 40 texts would show this in only about 40% of cases.

> **Calculation.** Power of 40 texts for a true difference of 6 points: 6 ÷ 3.45 = 1.74 standard errors; The interval excludes zero if the observed difference exceeds 2.02 standard errors; Noncentral t distribution with 39 degrees of freedom: 40%

Two conditions apply. The standard deviation has to come from earlier data of similar models, or from a small preliminary evaluation. And the difference in the formula should be the smallest one that would matter for the decision. It should not be the difference that was just observed, because an observed difference contains chance.

Where the factor 7.85 comes from

1.  The interval excludes zero if the observed difference is larger than 1.96 standard errors.
2.  The observed difference varies around the true one with the same standard error. In 80% of evaluations it is larger than the true difference minus 0.842 standard errors.
3.  Both conditions meet if the true difference is 1.96 + 0.842 = 2.802 standard errors.
4.  The standard error is s ÷ √n. Setting the difference equal to 2.802 × s ÷ √n and solving for n gives n = 2.802² × (s ÷ difference)², and 2.802² = 7.85.

For 90% power, 0.84 is replaced by 1.28 and the factor becomes 10.5. With fewer than about 30 units, two or three more are needed, because t is larger than 1.96. With inputs that he calls fictional, Miller obtains 969 questions for a difference of 3 points [Miller 2024, Section 5 Power analysis] and concludes that new evaluations should contain at least 1,000 questions [Miller 2024, Section 5 Power analysis]. This number holds for independent questions and his assumptions. It is not a general threshold.

**To remember.** A true difference has to be 2.8 standard errors large to be detected in four of five evaluations.

**To remember.** Before the evaluation, calculate the smallest difference that it can detect. If it is too large for the decision, more questions are needed, not another way of calculating.

### When no difference is shown

An interval that contains zero has two possible causes: the models are equally good, or the evaluation was too small. The width of the interval distinguishes them. For A and B, −1 to 13 points is too wide for a conclusion. If it were −0.5 to 0.7, the models would be shown to be equal within a margin of 1 point. Whether this margin is small enough depends on the use.

Whoever wants to show that a change does *no* harm, for example a compressed version of a model, needs a different question. The largest harm that would be acceptable is fixed in advance, and the interval has to exclude any larger one. Lecture 1.6 §4 derives this method and its number of questions. Lecture 6.1 §1 applies the interval of this section to two short training runs. Both use a simplified standard error, √(share of questions with different results ÷ number of questions), which is almost the same as long as the difference is small.

**To remember.** “No difference shown” is a statement about the evaluation. “Equal within a margin” has to be shown separately.

### The best of many scores

A developer evaluates ten versions of a model on the same 200 questions and publishes the best result. Even if all ten are equally good, their scores differ by chance, and the best one lies above the true score.

For ten models with a true score of 62%, each evaluated on 200 independent questions of its own, the best score is 5.3 points too high on average. If all answer the same questions and have as much in common as A and B, it is still about 3 points. With two models it would be 1.9 points, and with twenty 6.4, on separate questions.

> **Calculation.** The best of ten equal models: The largest of ten normal values lies 1.54 standard errors above the mean on average; Separate questions: 1.54 × 3.43 = 5.3 points; The same questions, correlation 0.72: × √(1 − 0.72), or 2.8 points

This effect is called the winner’s curse. Xu et al. estimated it in 2026 for public leaderboards. Over 14 benchmarks, the score of the first place had to be corrected by between 0.09 and 3.86 points [Xu et al. 2026d, Abstract]. On SWE-bench Verified, a set of 500 programming tasks, the correction was from 79.2% to 78.3% [Xu et al. 2026d, Section 4.1 Leaderboard Results]. By their method, 13 of the 173 entries [Xu et al. 2026d, Abstract] belong to a leading group. For each of them, a range of plausible ranks was calculated, at the 80% level and not at 95%. All 13 ranges contain rank 6 [Xu et al. 2026d, Section 4.1 Leaderboard Results], which the authors read as a sign that the group cannot be distinguished [Xu et al. 2026d, Section 1 Introduction].

The same happens when many comparisons are made. If 20 pairs of equally good models are compared, on average one of them shows a difference by chance, since each has an error rate of 5%. The remedies are to fix the main comparison in advance, to report how many were made, and to confirm a selected result with questions that were not used for the selection. A service that evaluates every checkpoint of a training run makes hundreds of such comparisons (see Lecture 9.3 §3).

**To remember.** A score that was selected because it was the highest is too high on average. Confirm it with new questions.

## 3. Small samples and scores near 0% or 100%

**In short.** The simple interval of §1 is too narrow for a few dozen questions, and for scores close to 0% or 100%. If every answer is right, it even has no width at all. The Wilson interval largely corrects this and is as easy to calculate. For a single score on independent questions, each answered once as right or wrong, it can always be used in place of the simple one.

Many evaluations of demanding abilities are small, because each question has to be written by an expert or requires an environment of its own. Bowyer et al. name benchmarks with 15 mathematics problems, 75 competitions, and about 55 questions for each task [Bowyer et al. 2025, Section 1 Introduction].

### Where the simple interval fails

In a different, smaller evaluation with 20 independent questions, Model A answers all of them correctly. The simple formula gives a standard error of √(1 × 0 ÷ 20) = 0. The interval would be exactly 100%, as if no uncertainty remained.

A true score of 90% would also produce 20 right answers out of 20 with a probability of 12%, so the interval is obviously wrong. A second failure is less visible. With 27 right answers out of 30, the simple interval extends from 79% to 101%, beyond what is possible. The formula fails for two reasons. The distribution of possible scores is not symmetrical near the limits, whereas the formula adds the same amount on both sides. And it calculates the standard error from the observed score. Near 100%, a score that is too high by chance also yields a standard error that is too small.

Figure 2 shows the consequence. It gives the share of intervals that contain the true score, called the *coverage*. For 30 independent questions and a true score of 90%, the simple interval contains it in 81% of cases, and for 95% in 78%.

**Figure 2.** Share of 95% intervals that contain the true score, for every true score, calculated exactly. The simple interval falls far below 95% near the edges. The Wilson interval stays much closer to it and falls clearly below only at the outermost edges. *Try:* start with 30 questions and increase the number. For scores near 50% both methods soon agree, but close to 0% and 100% the simple one still fails with 200 questions. *Simplified:* independent questions with one attempt each.

The size of the evaluation in §1 is sufficient in this respect. For 200 independent questions and a score of 62%, the simple interval has a coverage of 94%, and the Wilson interval extends from 55.1% to 68.4%, almost the same range.

**To remember.** The simple interval requires that both right and wrong answers are numerous. With fewer than about 100 questions, or a score near 0% or 100%, it is too narrow.

### What to use in its place

The *Wilson interval* asks a slightly different question: for which true scores would the observed result lie within 1.96 standard errors? The standard error is calculated for each candidate and not for the observed score. The result never leaves the range from 0% to 100% and never has zero width.

| Result     | Simple interval |     Wilson | Bayesian, uniform |      Exact |
|:-----------|----------------:|-----------:|------------------:|-----------:|
| 124 of 200 |      55.3–68.7% | 55.1–68.4% |        55.1–68.4% | 54.9–68.8% |
| 27 of 30   |     79.3–100.7% | 74.4–96.5% |        74.2–96.4% | 73.5–97.9% |
| 20 of 20   |        100–100% |  83.9–100% |        83.9–99.9% |  83.2–100% |
| 200 of 200 |        100–100% |  98.1–100% |         98.2–100% |  98.2–100% |

The *Bayesian* interval starts with an assumption about which true scores are plausible before the evaluation, here that all are equally plausible. In return, it permits the statement that §1 had to refuse: the true score lies in the interval with a probability of 95%, under this assumption. The *exact* interval, also called Clopper–Pearson, guarantees at least 95% coverage in all cases and is therefore wider than necessary in most.

Bowyer et al. compared these methods in simulations of small evaluations. They found that the simple interval had a coverage of only 92.5% even with 100 questions [Bowyer et al. 2025, Section 3.1 Failure of CLT-Based Confidence Intervals in IID Questions Setting], averaged over all true scores, and recommend the Wilson or the Bayesian interval [Bowyer et al. 2025, Section 3.1 Failure of CLT-Based Confidence Intervals in IID Questions Setting]. The bootstrap, which draws new samples from the observed answers, performs poorly for small samples as well [Bowyer et al. 2025, Section 5 Conclusion]: if all observed answers are right, all new samples are right too.

All four intervals in the table assume independent questions [Bowyer et al. 2025, Section 3.2 Failure of CLT-Based Confidence Intervals in Clustered Questions Setting]. None of them repairs questions that belong together (§5).

The Wilson interval as a formula

For a score p on N questions, with z = 1.96:

- centre = (p + z² ÷ 2N) ÷ (1 + z² ÷ N)
- half width = z ÷ (1 + z² ÷ N) × √( p(1 − p) ÷ N + z² ÷ 4N² )

For 27 of 30, z² ÷ N = 0.128. The centre is (0.9 + 0.064) ÷ 1.128 = 0.8546, and the half width is 0.1108. The interval extends from 74.4% to 96.5%. Its centre is moved from the score towards 50%, by about as much as if two right and two wrong answers had been added. For N in the hundreds and scores in the middle, all additional terms become negligible, and the simple formula remains.

**To remember.** The Wilson interval moves the centre towards 50% and adds a small constant width. Both corrections disappear with many questions.

Rare failures: intervals for a count

A safety evaluation finds 6 harmful answers in many thousand attempts. Lecture 5.1 §2 gave a rule for counts, 2 ÷ √N as a relative range, which should not be used for a few events. Below about ten, the exact interval of a Poisson distribution is used. It assumes that the events are independent and that each is unlikely in a single attempt.

| Events observed | 95% interval for the expected number |
|----------------:|:-------------------------------------|
|               0 | 0 to 3.7                             |
|               1 | 0.03 to 5.6                          |
|               3 | 0.6 to 8.8                           |
|               6 | 2.2 to 13.1                          |
|              10 | 4.8 to 18.4                          |

To obtain a rate, both ends are divided by the number of attempts. Six events in 10,000 attempts give between 2 and 13 in 10,000. No event in 10,000 attempts leaves up to 3.7 in 10,000 open. If only the upper limit is of interest, it is 3.0 at the 95% level, the rule used in Lecture 1.6 §3. Lecture 5.4 §4 applies the table to silent errors.

**To remember.** No failure observed does not mean that none occurs. Up to about three in the number of attempts remain possible.

The median of a few runs

Running times and latencies have a long tail: most runs take about equally long, and a few take much longer. The median is then more useful than the mean. A safe interval for it needs no formula. With six independent runs, the range from the smallest to the largest value contains the true median with a probability of 97%, because it misses the median only if all six runs lie on the same side of it, which happens in 2 × 0.5⁶ = 3% of cases. With five runs it is 94%, and with three only 75%.

The first runs after a start are often slower than the later ones and belong to another distribution. They have to be left out by a rule that was fixed before (see Lecture 1.4 §4).

**To remember.** For a median, at least six independent runs are needed before the smallest and the largest value form a 95% interval.

### Few differences between two models

A comparison question by question can also be too small, even if there are many questions. What counts is the number of questions on which the models differ. In the example, it was 26. A simple exact test uses only these: if the models were equally good, each would win such a question with a probability of 50%, as in tossing a coin. If the questions were independent, a result of 19 to 7, or a more extreme one in either direction, would then occur with a probability of 2.9%. In the example they are not, so the test has to count texts: B is ahead in 11 and A in 5, and a result at least as uneven has a probability of 21%. As in §1, no difference is shown. Below about ten differing questions, this *sign test* is preferable to the standard error. With five questions, even 5 to 0 has a probability of 6% and shows nothing at the usual level.

> **Calculation.** Sign test by text: 16 texts with a difference: 11 for B and 5 for A; Probability of 11 or more of 16 with a fair coin: 10.5%; In either direction: 21%

**To remember.** In a comparison, the independent units on which the models differ carry the information. With fewer than six, the sign test cannot show a difference at the 95% level.

## 4. Repeated attempts

**In short.** Repeated attempts at a question remove the chance in the answers, and after a few of them little is left to gain. Their second use is more important. They show whether a model is right *once* in several attempts or *every time*. These two numbers can be far apart for the same score, and each belongs to a different use.

### How many attempts per question

The squared standard error of a score is the sum of two parts. One comes from the selection of the questions, the other from the chance in the answers. K attempts at each question divide the second part by K and leave the first unchanged (Miller 2024).

For Model A, the five attempts permit an estimate of both parts. The table shows the standard error for other numbers of attempts, with 200 independent questions.

| Attempts per question    |   1 |   2 |     5 |    10 | Unlimited |
|:-------------------------|----:|----:|------:|------:|----------:|
| Standard error in points | 3.4 | 3.0 |   2.8 |   2.7 |       2.6 |
| Answers to compute       | 200 | 400 | 1,000 | 2,000 |           |

One thousand answers to 1,000 different questions would give 1.5 points.

The gain ends early. As long as further questions exist, new questions are the better use of an equal number of answers. Attempts are useful if the questions are exhausted, as with the 30 problems of a mathematics competition, or if a task is expensive to construct but cheap to repeat. Miller’s rule is that further attempts have little effect once the remaining chance in the answers is much smaller than the variation between questions [Miller 2024, Section 3.1 Resampling].

A *temperature* of zero, at which the model always selects the most probable token, seems to remove the chance without additional attempts. But it changes the subject of the measurement: the score then belongs to the model at temperature zero, and users usually receive answers at another setting. A single deterministic answer also hides how close the decision was. Miller advises against changing the temperature for this purpose, “unless the purpose is to study the model at the new temperature” [Miller 2024, Section 3.3 Don’t touch the thermostat!].

**To remember.** Prefer new questions to further attempts. If there are no more questions, add attempts until the chance in the answers is small compared with the variation between questions. In the example, about five are sufficient.

### Once or every time

The table of five attempts in §1 contains more than the score. In 80 questions, Model A was right every time, and in 164 at least once.

A user who can verify an answer, for example by running a program, may take the best of five attempts and succeeds with 82% of the questions (see Lecture 7.8 §2 for a check that errs). A user who has to rely on every answer succeeds with only 40%. If all questions were equally hard, the same score of 62% would lead to 99% and 9%.

> **Calculation.** If all questions were equally hard: Right five times: 0.62⁵ = 9%; Right at least once: 1 − 0.38⁵ = 99%; Counted: 80 ÷ 200 = 40%, and (200 − 36) ÷ 200 = 82%

The two quantities have names. *Pass@k* is the probability that at least one of k attempts is right. *Pass^k*, read “pass hat k”, is the probability that all k are right. The first was defined for code that tests can verify. Yao et al. introduced the second in 2024 for agents that need reliability and consistency, as in customer service [Yao et al. 2024b, Section 3 τ tau -bench: A benchmark for T ool- A gent- U ser Interaction]. Lecture 6.3 §5 uses pass@k to ask whether reinforcement learning creates new abilities.

Their benchmark τ-bench (tau-bench) provides a published example. An agent serves simulated customers of a shop in 115 tasks [Yao et al. 2024b, Table 1]. With GPT-4o, it solved about 61% of them in one attempt, but only about 25% in eight out of eight attempts [Yao et al. 2024b, Section 1 Introduction]. With 115 tasks, the second value is known only to about ± 8 points if the tasks are independent. For a shop, it is closer to what matters: a type of request that fails in one of eight cases will fail regularly.

> **Calculation.** Interval of the 25%: 1.96 × √(0.25 × 0.75 ÷ 115) = 7.9 points

If all tasks had been equally hard, only 2% would have been solved eight times out of eight. The measured 25% suggests that the tasks are very unequal for this agent, so that some succeed almost always and others almost never. Attempts that fail together for a common reason would have a similar effect (§9). Figure 3 shows this relation.

> **Calculation.** Eight attempts at equally hard tasks: Every time: 0.612⁸ = 2.0%; At least once: 1 − 0.388⁸ = 99.95%

**Figure 3.** Success at least once (upper curves) and every time (lower curves) against the number of attempts, for equally hard tasks and for tasks of unequal difficulty with the same score. Unequal tasks bring both curves closer to the score. The dots mark τ-bench. *Try:* change how unequal the tasks are, and observe that the score stays the same. *Simplified:* the difficulty of the tasks follows a beta distribution that we fitted to a single published value.

This leads to two rules. Neither pass@k nor pass^k can be calculated from the score, since they depend on how unequal the questions are. And both have to be counted from complete attempts. A power of the score, such as 0.612⁸, is not an estimate of pass^8.

Estimating both from a limited number of attempts

If each question was attempted n times with c right answers, pass^k is estimated by the share of all selections of k attempts that contain only right ones. This works for every k up to n. Yao et al. give this estimate, which has no systematic error [Yao et al. 2024b, Section 3 τ tau -bench: A benchmark for T ool- A gent- U ser Interaction]. For two attempts and the example, the result is 51.5%, and pass@2 is 72.5%. Calculating with the square of each share would give 53.6%, which is too high.

> **Calculation.** Two attempts, from five observed: A question with c right answers contributes the share of pairs in which both are right: 0, 0, 1, 3, 6, or 10 of 10 pairs; (20 × 0.1 + 22 × 0.3 + 24 × 0.6 + 80 × 1) ÷ 200 = 51.5%; Squares of the shares: (18 × 0.04 + 20 × 0.16 + 22 × 0.36 + 24 × 0.64 + 80) ÷ 200 = 53.6%; At least once in two: 2 × 62 − 51.5 = 72.5%

An attempt has to be a complete and independent run. Jiang et al. describe implementations of pass@k that count the unit tests of a single program as attempts [Jiang et al. 2026b, Abstract]. In their constructed case, two agents each submit one program that passes 40% of its tests, 4 of 10 and 2 of 5. For pass@5 they receive 0.976 and 1.000, only because the numbers of tests differ [Jiang et al. 2026b, Section 4.6 Summary of Findings]. The data are synthetic, and the paper does not name the implementations.

The interval of pass^k is calculated like that of a score, with one value for each question. For the 40% of the example, it is ± 7 points if the questions are treated as independent, and wider by text.

**To remember.** Estimate pass^k from the selections of k attempts at each question. The tests of one attempt are not attempts.

**To remember.** Report the success in one attempt together with the success every time, or at least once, depending on the use. Count both from complete attempts.

#### Why one attempt per task cannot show its own precision (research level)

A narrower question than in the rest of the lecture arises if the tasks are regarded as fixed and complete, for example the 880 tasks of a benchmark. The aim is then the mean score that five attempts at every task would give. Can one attempt per task estimate it?

The estimate is good, but nobody can tell how good. In the words of Cheng et al., “if all five outcomes agree within each task, one run per task gives the exact” score, but with one observation per task nobody can know from it if four further runs would have agreed [Cheng et al. 2026a, Section 1 Introduction]. They prove a consequence for every interval that is valid for all possible outcomes: with single attempts, it can remain wide on average even if all attempts at each task agree, and it narrows only with the square root of the number of tasks. The remedy is to repeat a part of the tasks. With 1,100 runs, they took “one run for each of the 880 tasks and a second” one for 220 randomly selected tasks [Cheng et al. 2026a, Section 1 Introduction]. The intervals were narrower than with random sampling in 15 of 16 configurations, by 30.6% in the median [Cheng et al. 2026a, Section 1 Introduction].

If the questions stand for many others, as in §1, this limitation does not arise. The variation between questions then contains the chance of the answers, and one attempt per question is sufficient for a valid interval.

**To remember.** For a statement about these tasks only, repeat at least a part of them. For a statement about all tasks of this kind, one attempt per task is sufficient.

## 5. Questions in groups

**In short.** Many benchmarks contain groups of related questions. The interval has to be calculated from the groups. In the published measurements that we found, this changed it by between 10% and a factor of three. With a handful of groups, or groups of very unequal size, even this calculation is not reliable.

### Where groups occur, and how much they matter

Groups are common in language model evaluations. Miller names reading tests with several questions about one passage, and multilingual tests that contain the same question in many languages [Miller 2024, Section 2.2 Clustered questions]. Programming tasks from the same repository, questions generated from one template, and the turns of one conversation belong here as well.

How strongly the questions of a group are related cannot be seen from the benchmark. It has to be measured with the results of a model. Miller did so for models of Anthropic:

| Evaluation                         | What forms a group            | Standard error by group ÷ by question |
|:-----------------------------------|:------------------------------|--------------------------------------:|
| DROP                               | passage                       |           3.05 [Miller 2024, Table 4] |
| MGSM                               | question in several languages |           1.88 [Miller 2024, Table 4] |
| RACE-H                             | passage                       |           1.10 [Miller 2024, Table 4] |
| Our example, difference of A and B | text                          |                                  1.37 |

For DROP, Miller gives 9,622 questions in 588 groups [Miller 2024, Table 3], in a table whose scores are fictional. Because the standard error is 3.05 times as large, these questions are worth only as much as about 1,030 independent ones. RACE-H shows the opposite case. Its questions also belong to passages, and it makes almost no difference.

> **Calculation.** Independent questions in DROP: 3.05² = 9.3; 9,622 ÷ 9.3 = about 1,030

A comparison of two models may be affected more or less than a single score. If both models misunderstand the same text, the group disappears from the difference. The calculation by group therefore has to be repeated for the difference.

From the correlation within a group to the interval

Let m be the number of questions in each group and r the correlation between two answers of one group, the intra-cluster correlation. The squared standard error is then multiplied by the design effect

design effect = 1 + (m − 1) × r

With r = 0 the questions are independent, and the factor is 1. With r = 1 the whole group is a single observation, and the factor is m. In the example, the difference has a design effect of 1.37² = 1.88 with m = 5, so r is about 0.22. The formula assumes groups of equal size. It is useful for planning, and for an existing result the calculation by group is simpler and needs no assumption about r.

**To remember.** Large groups are harmful even with a weak correlation, because the factor grows with the size of the group.

**To remember.** The stronger the relation within the groups, the more the precision depends on the number of groups and the less on the number of questions. Calculate by group to find out.

### What to do with few groups

The calculation by group requires enough groups. With the data of our example, the interval by text had a coverage of 94% to 95% for 20 and 40 texts, 94% for 10, and 90% for 5. This was with the factor of the t distribution. With 1.96 in place of 2.78, it was only 81% for 5 texts. These groups had equal sizes. In another simulation with 12 groups, one of which contained almost half of the questions, the coverage was also only slightly above 80%.

Three measures are available. The first is to add groups, even if fewer questions are taken from each. The second is a statistical model that describes the variation between and within groups explicitly. In the simulations of Bowyer et al., only such a Bayesian model had the right coverage for all sample sizes [Bowyer et al. 2025, Section 3.2 Failure of CLT-Based Confidence Intervals in Clustered Questions Setting]. The third is a narrower claim: with a handful of groups, or about a dozen of very unequal size, state the result for each group and make no claim about others. For SWE-bench Verified, whose 500 tasks come from only 12 repositories, Xu et al. found a leading group of 13 models when tasks were counted, and of 4 when repositories were kept together [Xu et al. 2026d, F.1 Beyond i.i.d. tasks]. They call the second result a stress test [Xu et al. 2026d, F.1 Beyond i.i.d. tasks], because the groups are few, and add that their proof for independent tasks does not cover it. If it holds, it also shows that a calculation by group does not always make differences disappear.

For quantities that are not simple averages, such as a ratio or a median over questions, the bootstrap is the usual method: draw as many units as there are, with repetition, calculate the quantity, repeat this a few thousand times, and take the range of the middle 95%. The unit has to be the group here as well. Drawing single questions or single attempts would repeat the errors of §1.

**To remember.** Use the t distribution for groups, which is indispensable below about 20. With about five, no simple method is reliable, and more groups are needed.

## 6. Questions of different difficulty

**In short.** A plain score counts every question equally, although some questions distinguish models well and others do not at all. Item response theory estimates the difficulty of each question together with the ability of each model. It can save most of the questions if many models are compared. For a comparison of two models it is not needed.

### What a plain score ignores

In the example, 117 questions were answered correctly by both models. If they had been left out, B would still have been ahead by the same 12 questions. Questions that all models answer correctly, or none, contribute effort but no information about differences.

Item response theory (IRT) makes this idea usable. It was developed for examinations of people. Each question receives a *difficulty* and a *discrimination*, which describes how sharply it separates weaker from stronger models. Each model receives an *ability*. All these values are estimated together from a large table that contains the results of many models on all questions. A question is most informative for models whose ability is close to its difficulty.

This has two uses. First, questions can be selected. An adaptive test chooses the next question according to the previous answers, and stops when the ability is known precisely enough. In a study by Li et al. with thousands of open models, the authors report up to 90% fewer questions [Li et al. 2025e, Abstract]. On one benchmark with 5,600 questions the reduction was even larger: 41 were sufficient to estimate the ability with a mean error of 0.16, on a scale on which the models extend from about −3 to 3. Second, models with the same score can be distinguished: in the same study, two models with the same score of 0.833 had clearly different abilities, 1.2 and 0.6 [Li et al. 2025e, Section 4.3 Items Are Not Equally Informative], because they failed on questions of different difficulty.

**To remember.** Among questions that separate equally sharply, the most informative one for a model is the one that it answers correctly about half of the time.

### Conditions and limits

The method has a price. The questions have to be calibrated with the results of many models, and new models should resemble them. The answers have to follow the assumed curve, which Li et al. say is rarely reported [Li et al. 2025e, Section 5 Discussion]. In its usual form, the method also assumes that a single ability explains all results, and that the answers of a model of given ability are independent of each other. Several questions about one text violate the second assumption (§5), and the ability then appears more precise than it is. In the five public benchmarks that they examined, Li et al. found that independence holds reasonably well [Li et al. 2025e, C.3 Calibration Data, Item-Bank Partitioning, and Fit Statistics] for a benchmark as a whole, with exceptions for a small share of the pairs of questions. If the first one fails, the ability depends on which questions were selected.

Whether one ability is sufficient depends on the questions. METR, an organisation that measures how long the tasks are that models complete, finds one dimension [AI R&D-relevant model capabilities are improving rapidly and, \### E MCI Robustness Checks, ‘Multidimensionality Check’] in its suite of tasks for agents. For a set of safety benchmarks, Rivera et al. conclude that there are at least two [Rivera et al. 2026, Factor-Count Selection Criteria]. A single number for safety would then hide differences between the models.

An ability is also not easy to explain. A score of 62% has a direct meaning, and an ability of 0.6 has one only in relation to the calibrated models. For a comparison of two models on the same questions, the calculation of §1 needs none of these assumptions.

The model, and wrong answers in the answer key

In the common form with two values for each question, the probability of a right answer is

probability = 1 ÷ (1 + e^(−a × (ability − difficulty)))

where a is the discrimination. If ability and difficulty are equal, the probability is 50%. A larger a makes the curve steeper. A third value can describe the chance of guessing.

The method can also find errors in the answer key. If strong models answer a question *less* often correctly than weak ones, the solution in the key is suspicious. Land and Bikel examined 20,986 questions with 114 models. Among the 200 most suspicious ones, 95% had a wrong solution [Land and Bikel 2026, Abstract], if debatable questions are left out [Land and Bikel 2026, Table 1]. What counted as wrong was decided by a language model, GPT-5.4, from the judgments of several strong models [Land and Bikel 2026, Section 3.1 Data]. The authors call this the main limitation of their evaluation [Land and Bikel 2026, Limitations]. They regard these labels as a means to compare methods, and not as a final correction of each question [Land and Bikel 2026, Limitations].

**To remember.** A question that strong models miss more often than weak ones should be checked for a wrong solution.

**To remember.** Item response theory pays off when many models are evaluated on many questions. Report how well the model of the answers fits, and give the plain score beside the ability.

## 7. Reading published scores

**In short.** Companies report uncertainty in different ways: with an interval over questions, an interval over attempts, an average of several attempts, or not at all. Each of these describes a different part of the uncertainty. With the number of questions and of attempts, a reader can often calculate two limits between which the proper interval lies, provided that the questions are independent.

### Five reports

The following table contains one case each from five companies. The cases illustrate methods. They do not rank the companies, whose practice also differs between their own reports, and several of the reports name the limits themselves. All of them are evaluations that a developer carried out or selected.

| Report                                  | What was measured                                                                                               | What is said about chance                                                                         | What can be calculated                                                                                                          |
|:----------------------------------------|:----------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------|
| Meta, Llama 3 (2024)                    | DROP, questions about passages: 59.5% for the 8B model                                                          | An interval for every score that is a simple average, here ± 1.0                                  | About ± 3 as an estimate, if the questions of a passage are as closely related as Miller found for other models                 |
| OpenAI, GPT-5 (2025)                    | 52 laboratory protocols with three questions each                                                               | Intervals from repeated attempts                                                                  | At most about ± 14 for one score, if protocols are counted. The best model leads o3 by 1 point, or about 1.6 questions          |
| Anthropic, Claude Mythos Preview (2026) | Terminal-Bench 2.0, 89 tasks, five attempts each: 82%, against 68.3% for GPT-5.4 of OpenAI with another harness | The number of tasks and attempts                                                                  | Between ± 3.6 and ± 8.0 for the 82%. Difference of 13.7 points, as separate samples at most ± 12.5 if the tasks are independent |
| DeepSeek, DeepSeek-V3 (2024)            | AIME 2024, a competition with 30 problems: 39.2%, against 23.3% for the next two models in the table            | An average of 16 attempts                                                                         | Difference of 15.9 points, as separate samples at most ± 23, or ± 6 if all models had 16 independent attempts                   |
| Google, Gemini 2.5 (2025)               | AIME 2025, 30 problems: 88.0%, against 88.9% and 92.7% for two models of OpenAI                                 | No interval. Averages of several attempts on smaller benchmarks, here results of a public website | At most from about 72% to 95% for the 88.0%. The differences are 0.3 and 1.4 questions                                          |

**An interval over questions.** Meta states 95% intervals [Grattafiori et al. 2024, Section 5.1 Pre-trained Language Model, ‘5.1.1 Standard Benchmarks’] for its benchmark scores, except for those that are not simple averages [Grattafiori et al. 2024, Section 5.1 Pre-trained Language Model, ‘5.1.1 Standard Benchmarks’], and calculates them with the simple formula of §1. The authors add that their values are a lower bound of the actual variation [Grattafiori et al. 2024, Section 5.1 Pre-trained Language Model, ‘5.1.1 Standard Benchmarks’]. One omitted part can be estimated. On DROP, Llama 3 8B reaches 59.5 ± 1.0 and Gemma 7B 56.3 ± 1.0 [Grattafiori et al. 2024, Table 12]. If the questions about a passage are as closely related as Miller measured with other models, the intervals are ± 3.0 (with his count of 9,622 questions). As separate samples, the difference of 3.2 points then has an interval of ± 4.3 and not ± 1.4, and would not be shown. A comparison by passage could be more precise, but requires results for each question.

> **Calculation.** DROP with the questions of a passage kept together: As independent: 1.96 × √(0.595 × 0.405 ÷ 9,622) = 1.0 points; × 3.05 = 3.0 points; Difference of 3.2 points between two models, as separate samples: ± 1.4, or ± 4.3 with the factor

**An interval over attempts.** OpenAI calculated intervals by drawing repeatedly from the attempts at each problem [GPT-5 System Card, Section 5.1 Capabilities Assessment]. The report states that this captures only the chance in the answers and not the variation between problems [GPT-5 System Card, Section 5.1 Capabilities Assessment], and can therefore be too narrow. It is thus a statement about these problems and not about others of the same kind. One of the evaluations has 52 protocols with three questions each [GPT-5 System Card, Section 5.1.1.5 TroubleshootingBench], and the best model scored one point more than an earlier one, o3 [GPT-5 System Card, Section 5.1.1.5 TroubleshootingBench]. This corresponds to between one and two of 156 questions. The report gives no interval for the difference. If protocols are counted, the interval of a single score is at most ± 14 points. A lead of this size does not show which model would be better on other protocols.

> **Calculation.** Points and questions: 52 × 3 = 156 questions; 1% of 156 = 1.6 questions

> **Calculation.** Largest interval for 52 protocols: The product of the shares is at most 0.25; 1.96 × √(0.25 ÷ 52) = 13.6 points

**Attempts and tasks.** Anthropic reports 82%, averaged over five attempts at each of 89 tasks, or 445 attempts [System Card: Claude Mythos Preview, Section 6.5 Terminal-Bench 2.0]. Since both numbers are given, a reader can calculate two limits. If all attempts were independent, the interval would be ± 3.6 points, and if all five attempts at a task had the same result, ± 8.0. If the tasks are independent, the interval for tasks of this kind lies between them. If 445 is taken as the sample size, the result is the smaller limit, which is too optimistic.

> **Calculation.** Limits for 82% on 89 tasks: If all 445 attempts were independent: 1.96 × √(0.82 × 0.18 ÷ 445) = 3.6 points; If all five attempts at a task agreed: 1.96 × √(0.82 × 0.18 ÷ 89) = 8.0 points

The same paragraph of the report compares this result with GPT-5.4 of OpenAI, which reached 68.3% with the Codex CLI harness [System Card: Claude Mythos Preview, Section 6.5 Terminal-Bench 2.0], whereas Anthropic’s own model ran with the Terminus-2 harness. It does not state the number of attempts for GPT-5.4. As separate samples of independent tasks, the difference of 13.7 points has an interval of at most ± 12.5, which excludes zero by only about one point. This is cautious about the attempts, but it assumes that the tasks are independent. If related tasks increased the standard error by only 10%, as for RACE-H in §5, the interval would be ± 13.8 and would contain zero. From these totals, the lead is therefore shown only under this assumption. A comparison task by task could be more precise, but requires results for each task. The interval applies to the two combinations of model and harness. Which part of the difference is due to the model cannot be determined from these numbers.

> **Calculation.** Largest interval for a difference of 13.7 points on 89 tasks: All attempts at a task agree: 89 independent results for each model; 1.96 × √((0.82 × 0.18 + 0.683 × 0.317) ÷ 89) = 12.5 points; 13.7 ± 12.5, or 1.2 to 26.2

**Averages of several attempts.** DeepSeek averaged 16 runs [DeepSeek-AI et al. 2024b, Section 5.3 Evaluations, ‘Detailed Evaluation Configurations’] of a mathematics competition with 30 problems. This almost removes the chance in the answers. The 30 problems remain. Compared as separate samples, the difference has an interval of at most ± 23 points, however many attempts the other models had. The smaller limit, ± 6 points, assumes that they had 16 as well and that all attempts are independent. The report states that small benchmarks were tested several times, but gives no number for each model. With a single attempt for the others, the smaller limit would be about ± 16. The lead of 15.9 points is therefore not shown by these data without further assumptions. A comparison problem by problem would decide the matter, but the report does not contain the necessary data. Google also states that it averages several attempts on smaller benchmarks to reduce the variation [Comanici et al. 2025, Section 3.1 Methodology]. On AIME 2025, for which the report takes the results from a public website, its model has 88.0%, and two models of OpenAI have 88.9% and 92.7% [Comanici et al. 2025, Table 4]. The report gives no interval. On 30 independent problems, the Wilson interval (§3) of the 88.0% alone extends at most from about 72% to 95%, and the differences correspond to 0.3 and 1.4 questions. They do not support an order of the three models.

> **Calculation.** Limits for a difference of 15.9 points on 30 problems: If all attempts were independent: 1.96 × √((0.392 × 0.608 + 0.233 × 0.767) ÷ 480) = 5.8 points; 16 attempts for DeepSeek-V3 and one for the other model, all independent: 1.96 × √(0.392 × 0.608 ÷ 480 + 0.233 × 0.767 ÷ 30) = 15.7 points; If all attempts at a problem agreed: ÷ 30 in place of ÷ 480, or 23.1 points

> **Calculation.** Largest interval for 88% on 30 problems: All attempts at a problem agree: 30 independent results; Centre: (0.88 + 0.064) ÷ 1.128 = 0.837; Half width by the formula in §3: 0.118; 71.9% to 95.5%

> **Calculation.** Points and questions: 88.9 − 88.0 = 0.9 points, × 30 questions = 0.3 questions; 92.7 − 88.0 = 4.7 points, × 30 questions = 1.4 questions

**To remember.** Look for the number of questions, the number of attempts, the groups, and the harness. Convert small differences into questions: a lead of one or two questions is not a result.

### What no interval contains

An interval describes the variation caused by what was repeated or drawn: other questions, other attempts. Everything that stayed the same remains outside.

- *The prompt, the harness, and the machine.* Anthropic ran a test for agents with different limits on memory and processors. The score changed by 6 points between the extremes [Infrastructure noise in agentic coding evals, Why we care], and the authors advise scepticism about differences below 3 points as long as the configurations are not documented and equal [Infrastructure noise in agentic coding evals, Why we care].
- *Questions that the model knows from training.* They raise the score without a higher ability (see Lecture 2.2 §8).
- *Errors of the grader*, which Lectures 8.2 and 8.3 treat.
- *The choice of the benchmark*, including the choice of what to publish (§2).

These are shifts and not chance. A thousand more questions make the interval narrower around the same wrong value. They can be found only by changing the condition in question on purpose and comparing the results question by question.

**To remember.** More questions reduce chance. They do not correct a shift that affects every question.

## 8. Summary

**In short.** A score estimates the result over all questions of the same kind. Determine what was drawn independently, calculate one value for each of these units, and state the interval. Two models are compared question by question, or group by group. An interval that contains zero does not show equality, and no interval contains the shifts caused by the conditions of the test.

- **One score.** With N independent questions, the interval is at most 100 ÷ √N points to each side. For 62% on 200 independent questions, it extends from 55% to 69%, and in the example, by text, from 53% to 71%.
- **Two models.** The same questions for both make the comparison more precise. In the example, ± 9.3 points became ± 4.9, as long as the texts were ignored.
- **Groups.** Questions about one text are usually not independent. In the constructed example, by text, the interval was ± 7.0, and the advantage of 6 points was no longer shown.
- **Attempts.** They reduce only the chance in the answers. A thousand answers to 200 questions remain 200 questions.
- **Planning.** The number of units grows with the square of the variation and falls with the square of the difference. Half the difference requires four times as many.
- **Selection.** The best of several scores is too high on average.

| Situation                           | Method                                   | Condition                                                      | If it fails                                                               |
|:------------------------------------|:-----------------------------------------|:---------------------------------------------------------------|:--------------------------------------------------------------------------|
| One score, hundreds of questions    | Score ± 1.96 standard errors             | Independent questions, score not near 0% or 100%               | Wilson interval, or groups                                                |
| One score, few questions or extreme | Wilson interval                          | Independent questions                                          | Groups. With very few, a Bayesian model of the groups                     |
| Two models, the same questions      | Difference for each question             | Independent questions, at least about ten on which they differ | One difference for each group. For few differing questions, the sign test |
| Two models, different questions     | Add the squares of the standard errors   | Same kind of questions, same conditions                        | Evaluate both again                                                       |
| Questions in groups                 | One value for each group, t distribution | At least about ten independent groups of similar size          | More groups, or no general claim                                          |
| Several attempts                    | Average for each question first          | Independent questions                                          | One average for each group                                                |
| Reliability                         | pass^k from complete attempts            | At least k independent attempts per question                   | Smaller k, or new complete attempts. No power of the score                |
| Not a simple average                | Bootstrap of the units                   | Not too few units                                              | Bayesian model                                                            |

**To remember.** A complete report states the score, the number of questions, groups, and attempts, the interval with its method, and the results for each question.

## 9. Open questions

- **How closely are the questions of current benchmarks related?** The measured values in §5 come from three older evaluations. For evaluations of agents and of long reasoning, we found no comparable measurements.
- **How much of the variation comes from the answers?** Without this value, nobody can choose the best number of attempts in advance. It could be calculated from results by question, which are seldom published.
- **Do attempts fail together?** A high pass^k can arise because tasks are unequal, as assumed in §4, or because all attempts at a task share a cause on that day, such as a service that was not available. The published totals do not distinguish the two.
- **How many published claims would survive?** A report on a new model compares it with several others on many benchmarks. We know of no study that corrected such reports for the number of comparisons.

## 10. Check yourself

**Explain**

1.  A colleague says: “The interval is 55% to 69%, so the true score lies in it with a probability of 95%.” What is wrong, and what may be said?
2.  Why does the same set of questions for both models make a comparison more precise, whereas several questions about the same text make it less precise?

**Estimate**

3.  Two models answer the same 300 independent questions. Both are right on 201, only the first on 9, only the second on 24, and neither on 66. Calculate both scores, the difference, and its interval question by question. Compare it with the interval for separate samples. What do you have to know about the questions before you use the result?
4.  The standard deviation of the difference for one group is 15 points. How many groups are needed to detect a difference of 5 points in 80% of evaluations? And for 2.5 points?

**Diagnose**

5.  A report states “71.2% ± 0.9 (10,000 answers)”. The evaluation has 500 questions. What happened, and how wide is the interval at least and at most?
6.  A team evaluates 20 variants of a prompt on 100 questions. The best one is 8 points above the average. In service, the advantage disappears. Explain this without assuming an error.

**Decide**

7.  An agent for bookings solves 80% of the tasks in one attempt and 45% in eight out of eight. A second agent has 76% and 65%. Which do you choose for unattended work, and for suggestions that an employee verifies? What else would you request?
8.  You have a budget of 2,000 answers for the comparison of two models. Do you prefer 200 questions with five attempts for each model, or 1,000 questions with one? When would you decide differently?

Answers

1.  The 95% describe the method: of many such intervals, about 95 in 100 contain the true score. A probability for this one interval requires an assumption about which true scores were plausible before (§1, §3).
2.  The same questions influence both scores in the same way, and this common part disappears from the difference. Questions about one text influence the same score in the same direction, so their chance does not average out (§1).
3.  Scores: 210 ÷ 300 = 70% and 225 ÷ 300 = 75%. Difference: 15 ÷ 300 = 5 points. Mean of the squares: 33 ÷ 300 = 0.11, variance 0.11 − 0.05² = 0.1075, standard error √(0.1075 ÷ 300) = 1.9 points, interval 5 ± 3.7. The difference is shown. As separate samples it would be √(2.65² + 2.50²) = 3.6 points, or 5 ± 7.1, and would not be shown. The result requires independent questions. If several belong to one text or one source, the calculation has to be repeated by group (§1, §5).
4.  7.85 × (15 ÷ 5)² = 71 groups, and four times as many, or 283, for 2.5 points.
5.  Twenty attempts per question were counted as independent questions: 1.96 × √(0.712 × 0.288 ÷ 10,000) = 0.9 points. This is the lower limit. If all attempts at a question agreed, it would be 1.96 × √(0.712 × 0.288 ÷ 500) = 4.0 points, the upper limit. If the questions form groups, the interval can be wider still.
6.  With 100 questions, the standard error of a score is up to 5 points, and the best of 20 equal variants lies almost two standard errors, or 9 points, above the average if the variants vary independently. On the same questions it is less, but a large part of the 8 points can still be chance. The best score was selected for being high. New questions would have shown this (§2).
7.  For unattended work the second, since it is more reliable on repetition. For verified suggestions the first, because a wrong suggestion is recognised, although pass@k would be the better measure. In both cases, request the number of tasks, the groups, and the intervals of the differences (§4).
8.  In general 1,000 questions with one attempt, because attempts remove only the chance in the answers. Decide differently if no more questions exist, if a question is expensive to construct, or if you want to know how reliable each model is (§4).

## 11. Limits of the evidence

**The example is constructed.** Its numbers were chosen so that the three methods lead to different conclusions, with a correlation of about 0.2 within a text. In a real evaluation they may agree. We do not know how strong such relations usually are, so the example shows what can happen and not what is frequent. Our simulations confirm the methods under their own assumptions, that is, for independent groups and for answers without grading errors.

**The formulas are older than language models.** Standard errors, the Wilson interval, pairing, and groups are established statistics. New is only their application, for which we rely mainly on Miller and on Bowyer et al. Miller’s worked example is fictional, and his measurements of groups concern models of a single company.

**The published cases were calculated from the outside.** Without results by question, we can state only limits. The factor for DROP was measured on other models. The five cases were selected because they contain usable numbers, and they do not represent the practice of a company or of the field.

**Some results are single studies.** This applies to the correction of first places, the width of valid intervals with one attempt per task, the misuse of pass@k, and the number of abilities. Several are preprints of 2026.

Evidence for the main statements

| Statement                                                    | Source                  | Kind of source                                               | Year      |
|:-------------------------------------------------------------|:------------------------|:-------------------------------------------------------------|:----------|
| Questions as a sample, pairs, groups, planning               | Miller                  | preprint, established statistics applied                     | 2024      |
| Groups increase the standard error by a factor of up to 3.05 | Miller                  | own measurement, models of one company                       | 2024      |
| The simple interval fails for small samples                  | Bowyer et al.           | position paper with simulations. Coverage recalculated by us | 2025      |
| Correction of the first place, leading groups                | Xu et al.               | preprint, public leaderboards                                | 2026      |
| Success in eight of eight attempts                           | Yao et al., τ-bench     | paper of the authors of the benchmark                        | 2024      |
| Attempts per task and precision                              | Cheng et al.            | preprint, proof and measurement                              | 2026      |
| Unit tests counted as attempts                               | Jiang et al.            | preprint, synthetic data                                     | 2026      |
| Fewer questions by adaptive testing                          | Li et al., ATLAS        | preprint of the developers                                   | 2025      |
| One ability or several                                       | METR, and Rivera et al. | report and preprint, different questions                     | 2026      |
| Limits on memory change a score                              | Anthropic               | report of a developer                                        | 2026      |
| Published scores in §7                                       | the five companies      | reports on their own models                                  | 2024–2026 |

## Further reading

- Miller, *Adding Error Bars to Evals* (2024): questions as a sample, groups, pairs, and planning, in a few pages with all derivations (Miller 2024).
- Bowyer, Aitchison, and Ivanova, *Don’t Use the CLT in LLM Evals With Fewer Than a Few Hundred Datapoints* (2025): simulations of small evaluations, with code for the better intervals (Bowyer et al. 2025).
- Yao et al., *τ-bench* (2024), sections 3 and 5: the definition of pass^k and what repeated attempts reveal about agents (Yao et al. 2024b).
- Xu et al., *SOTA or Luck? The Winner’s Curse in LLM Leaderboards* (2026): why the first place is overestimated, and which models cannot be ranked (Xu et al. 2026d).

## References

- AI R&D-relevant model capabilities are improving rapidly and. AI R&D-relevant model capabilities are improving rapidly and are getting harder to measure. https://metr.org/blog/2026-11-20-q4-2026-capability-update/
- Bowyer et al. 2025. Position: Don't Use the CLT in LLM Evals With Fewer Than a Few Hundred Datapoints. https://arxiv.org/abs/2503.01747
- Cheng et al. 2026a. Cost-Efficient LLM Evaluation: A Framework for Narrow Confidence Intervals Under Fixed Budgets. https://arxiv.org/abs/2609.29140
- Comanici et al. 2025. Gemini 2.5: Pushing the Frontier with Advanced Reasoning, Multimodality, Long Context, and Next Generation Agentic Capabilities. https://arxiv.org/abs/2507.06261
- DeepSeek-AI et al. 2024b. DeepSeek-V3 Technical Report. https://arxiv.org/abs/2412.19437
- GPT-5 System Card. GPT-5 System Card. https://cdn.openai.com/gpt-5-system-card.pdf
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Infrastructure noise in agentic coding evals. Infrastructure noise in agentic coding evals. https://www.anthropic.com/engineering/infrastructure-noise
- Jiang et al. 2026b. Beyond Pass@k: Measuring Reliability and Security of Agentic Code Generation. https://arxiv.org/abs/2608.14711
- Land and Bikel 2026. Auditing LLM Benchmarks with Item Response Theory. https://arxiv.org/abs/2605.30504
- Li et al. 2025e. Adaptive Testing for LLM Evaluation: A Psychometric Alternative to Static Benchmarks. https://arxiv.org/abs/2511.04689
- Miller 2024. Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations. https://arxiv.org/abs/2411.00640
- Rivera et al. 2026. Item Response Theory for AI Safety. https://arxiv.org/abs/2608.05086
- System Card: Claude Mythos Preview. System Card: Claude Mythos Preview. https://www.anthropic.com/document/claude-mythos-preview-system-card
- Xu et al. 2026d. SOTA or Luck? The Winner's Curse in LLM Leaderboards. https://arxiv.org/abs/2611.22227
- Yao et al. 2024b. $τ$-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains. https://arxiv.org/abs/2406.12045
