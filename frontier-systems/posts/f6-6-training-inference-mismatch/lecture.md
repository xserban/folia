# Training-inference mismatch

Source: https://xserban.github.io/folia/frontier-systems/posts/f6-6-training-inference-mismatch/ · Version 0.24 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Zheng et al. 2025 (GSPO), Section 5.3 Benefit of GSPO for MoE Training, ‘Background’], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains why two programs with the same weights assign different probabilities to the same token, and why this matters in reinforcement learning. It follows one token and then a whole answer, separates the causes, examines what is known about the harm to training, and compares the remedies. The lecture closes Part 6. It builds on 6.3 (loss and importance ratio), 6.5 (the job and lag), 1.4 §6 (reproducible inference), and 1.2 §2 (number formats).*

## Introduction

Reinforcement learning for a language model alternates between two activities. The model writes answers, and it is then trained on them. In most systems two different programs do this work. A *generating program*, also called an inference engine, writes the answers and is built for speed at many small requests. A *training program* reads the answers, computes the loss, and updates the weights. Both load the same model. Nevertheless, for the same token after the same text they obtain probabilities that differ, on average by about one or two percent of their value in the measurements that we read, and occasionally by much more.

A difference of this size is hardly visible in a chat service. In reinforcement learning it matters more, for two reasons. First, the training program assumes that the answers were drawn from its own probabilities, which is no longer exactly true. Second, an answer has thousands of tokens, and the small differences accumulate over them. The literature calls the effect the *training-inference mismatch*. This lecture explains how it arises, how it is measured, what harm it causes, and which remedies exist.

The question of harm requires care. In many published runs the difference between the two programs increases before the training fails. This order in time does not show that the difference caused the failure, since a run that is failing for another reason also changes its probabilities. The lecture therefore states for each study what was varied and what was only observed.

**Running examples.** The small example continues the one from the other lectures of Part 6. A user asks “What is 12 × 7?”, and the model answers “It is 84.” We follow the token “84” through both programs, with scores that we have assumed. The large example is Qwen3-30B-A3B, a mixture-of-experts model with 48 layers [Zheng et al. 2025 (GSPO), Section 5.3 Benefit of GSPO for MoE Training, ‘Background’], which appears in most of the published measurements.

**Outline.** The background section recalls the two programs and the ratio of two probabilities. §1 follows one token, and §2 a whole answer. §3 separates six causes and explains how to identify them. §4 examines what is known about the harm to training. §5 describes corrections in the loss, and §6 methods that remove the difference itself. §7 discusses how to choose among them. Most results come from the authors of the methods and from models of moderate size, and §11 summarises these limits.

**To remember.** Two programs with the same weights assign slightly different probabilities to the same token. Reinforcement learning compares these probabilities, so the difference enters the training.

## Background: two programs and one ratio

**In short.** The generating program records for each token the probability with which it was drawn. The training program computes the probability of the same token again. The ratio of the two should be 1 if the weights are equal. This lecture is about the part of the deviation from 1 that remains with equal weights.

**One step of reinforcement learning.** The generating program writes several answers, or *rollouts*, to each question. A checking program or a second model gives each answer a reward. The training program turns the rewards into advantages, which are positive for answers better than the average of their group, and changes the weights so that the tokens of good answers become more probable. The new weights are then sent to the generating program (see Lecture 6.5). Lecture 6.3 explains the loss, and only one of its elements is needed here.

**The importance ratio.** The loss contains the probability of each token under the current weights, divided by the probability with which it was drawn. This ratio has two uses. As a weight, it corrects for the fact that the answers come from another distribution. As an argument of a clip function, it limits how far one batch may change the model.

**Two parts of one ratio.** The ratio can differ from 1 because the weights have changed since the answer was written. This part, due to *lag*, belongs to Lecture 6.5. It can also differ from 1 although the weights are equal, because the two programs compute differently. Lecture 9.2 §3 discusses whether a team should keep two definitions of the same model. We write the second part for token $t$ of answer $i$ as

$$
\omega_{i,t} = \frac{\pi^{\mathrm{tr}}_\theta(\text{token } t)}{\pi^{\mathrm{inf}}_\theta(\text{token } t)} .
$$

Here $\pi$ is the probability of the token given all the text before it, $\theta$ are the weights with which the answer was written, “tr” marks the training program, and “inf” (for inference) the generating program. If the two programs agreed exactly, every $\omega_{i,t}$ would be 1.

**To remember.** At equal weights the ratio of the two probabilities should be 1. Any deviation at equal weights comes from the programs and not from the training.

## 1. One token in two programs

**In short.** In our example the training program assigns the token “84” a probability of 57.1%, and the generating program 55.6%, because it stores the scores in a coarser number format. The training program therefore finds 84 slightly too seldom in the answers it receives. A weight of 1.026 on this token would correct the count. In a service the same difference changes few answers.

A small example shows where the difference arises and what the training does with it. All scores in it are assumed. The format that causes the difference is a real one.

### From scores to two probabilities

After “It is” the model has to choose the next token. For each token of its vocabulary it computes a score, the logit, and the softmax function converts the scores into probabilities. Suppose that only three candidates matter, and that the model has already been trained on this question for a while, so that “84” is the most probable. The training program computes their scores in a 32-bit format as 12.28, 11.47, and 11.10.

The generating program loads the same weights and computes the same scores, but it stores them in the 16-bit format BF16. This format has only eight significant binary digits, so between 8 and 16 its numbers are 1/16 = 0.0625 apart. Each score is rounded to the nearest of them.

| Next token | Score, training | Score, generating | Probability, training | Probability, generating | Ratio |
|:-----------|----------------:|------------------:|----------------------:|------------------------:|------:|
| 84         |           12.28 |             12.25 |                 57.1% |                   55.6% | 1.026 |
| 74         |           11.47 |             11.50 |                 25.4% |                   26.3% | 0.966 |
| 94         |           11.10 |            11.125 |                 17.5% |                   18.1% | 0.971 |

The rounding lowers the first score and raises the other two, and “84” loses 1.4 percentage points (calculated before rounding).

> **Calculation.** Probabilities in both programs: Training program, relative to the highest score: e⁰ = 1, e^(11.47 − 12.28) = 0.445, e^(11.10 − 12.28) = 0.307, sum 1.752; “84”: 1 ÷ 1.752 = 57.1%; Generating program: 1, e^(11.50 − 12.25) = 0.472, e^(11.125 − 12.25) = 0.325, sum 1.797; “84”: 1 ÷ 1.797 = 55.6%; Ratio before rounding: 0.5707 ÷ 0.5565 = 1.026

Neither program contains an error in the usual sense. Both evaluate the same function and round at different places. Thinking Machines found that its generating program stored these last scores in BF16 and converted them back to 32 bits [Thinking Machines 2026, zero mismatch, Extra truncation], whereas the training program retained the 32-bit result. In general the difference has many small sources, because rounding occurs in every layer. Lecture 1.4 §6 shows with three numbers why even the order of an addition changes its result.

**To remember.** The weights are equal, but the arithmetic is not. Every operation that rounds differently in the two programs can shift the probabilities.

### What the update does with the token

The generating program draws the answers. Among 1,000 of them, about 556 therefore contain “84”, 263 contain “74”, and 181 contain “94”. The training program assumes that the answers follow its own probabilities, and these would have given 571, 254, and 175. It thus sees the correct token about 14 times too seldom (before rounding).

Importance weights correct such a count. Each token is multiplied by its ratio, so an answer with “84” counts 1.026 times and an answer with “74” 0.966 times. The weighted counts are 571, 254, and 175, exactly those that the training program expects. Without the weights, the update is computed for a mixture of answers that the model in the training program would not have written.

> **Calculation.** Counts among 1,000 answers: “84”: 556.5 × 1.0256 = 571; “74”: 262.9 × 0.9659 = 254; “94”: 180.7 × 0.9707 = 175

The size of an update for one token is proportional to its advantage and to its weight. In a group of four answers of which two are correct, a correct answer has the advantage 1 − 0.5 = 0.5. The uncorrected update uses 0.5 and the corrected one 0.5 × 1.026 = 0.513. For one token this change is much smaller than the scatter between answers, but it has the same direction at every occurrence.

Many systems do not notice the difference at all. If the training program computes the reference probability again by itself, before the first update, it divides 57.1% by 57.1% and obtains a ratio of 1. The deviation is then hidden, although the answers still come from the other distribution. One study states that the bias exists also when the loss contains no importance ratio, or when the training program recomputes the recorded probabilities [Zhu et al. 2026b, Section 2.2 RL Post-Training and TIM]. If the recorded probability is used instead, the ratio starts at 1.026. If the ratio of a token with a positive advantage starts beyond the clip range, for example above 1.2, the clip excludes this token before the first update (see Lecture 6.3 §2).

**To remember.** An importance weight compensates for tokens that were drawn too seldom or too often. Recomputing the reference probability in the training program hides the difference but does not remove it.

### Why a service hardly notices

In a service only the drawn token leaves the program. Its probability is not compared with that of another program. In the example, about 14 of 1,000 users would receive a different answer than with exact scores, and this is far less than the variation that sampling causes anyway.

One group ran the same 1,319 mathematics problems through a common serving program at three levels of load. The load changes the size of the batches and with it the rounding. The text of the answer changed for 790 problems, but the final result for only 33 [Xin et al. 2026, Section 8.4 Accuracy, ‘Only Stock’s answers depend on the load’] with Qwen3-30B-A3B. In another study a model of 1.5 billion parameters was evaluated in three number formats [Qi et al. 2025b (FP16), Table 2], and the accuracies were largely comparable [Qi et al. 2025b (FP16), Section 3.5 Offline Analysis Results].

In reinforcement learning the comparison is with a much smaller quantity. A single update changes the model very little, because the learning rate is low, and thousands of updates follow one another. On Qwen3-30B-A3B, for tokens of equal uncertainty, the median difference between the two programs was 65 to 96% of the median change that one optimizer step caused [Zhu et al. 2026b, Section 3.2 How TIM Harms RL]. In this model the numerical error is thus nearly as large as the change to be controlled.

A second reason is feedback. A service does not change its model. In training, the updated model writes the next answers, so a small systematic error can influence all later steps.

**To remember.** A service uses only the drawn token. Reinforcement learning uses its probability, compares it with changes of similar size, and feeds the result back into the model.

## 2. A whole answer

**In short.** The ratio of a whole answer is the product of the ratios of its tokens. Part of the deviations is random and partly cancels. Another part always has the same direction, because the generating program prefers the tokens that it rates higher. With the measured difference of Qwen3-30B-A3B, a simple model gives two thirds of the answers of 1,000 tokens a ratio between about 1/27 and 1.2.

Reasoning models write thousands of tokens, and the probability of an answer is the product of the probabilities of all its tokens. The ratio of the answer is therefore also a product, $\Omega_i = \prod_t \omega_{i,t}$.

### Ratios multiply

**The random part.** For some tokens the training program gives a higher probability, for others a lower one. These deviations partly cancel. Their sum on a logarithmic scale increases with the square root of the number of tokens if they are independent, as in a random walk.

**The systematic part.** The generating program draws each token according to its own probabilities. It thus draws more often those tokens that it rates higher than the training program does. In the example, “74” and “94” are drawn too often and have ratios below 1. On average over the drawn tokens, the logarithm of the ratio is therefore always negative. The effect is tiny for one token, but it has the same sign for all of them and increases in proportion to the length. On Qwen3-30B-A3B it amounted to 7 to 10% of the mean deviation of a token [Zhu et al. 2026b, Section 3.2 How TIM Harms RL] during normal training.

**The large example.** For Qwen3-30B-A3B, the mean difference between two common programs was measured as 1.535 × 10⁻³, and for the smaller Qwen3-8B without experts as 6.4 × 10⁻⁴ [Ma et al. 2025a (R3), Section 3.1 Policy Discrepancies Analysis, ‘KL Divergence Estimation’]. The quantity is a KL divergence for each token (see Lecture 6.2), averaged over the tokens that the generating program draws. It equals the average drop of the logarithm described above. The two distributions of our small example have a divergence of 4.1 × 10⁻⁴, so the assumed scores give a difference of realistic size.

> **Calculation.** KL divergence of the example: 0.556477 × ln(0.556477 ÷ 0.570732) + 0.262861 × ln(0.262861 ÷ 0.253895) + 0.180662 × ln(0.180662 ÷ 0.175374) = 4.1 × 10⁻⁴

To see what this means for an answer, we use a model of our own. It assumes that the deviations of the tokens are independent and follow a normal distribution. The measured divergence then corresponds to a standard deviation of 5.5% for one token. That this exceeds the usual one or two percent suggests that a few large deviations dominate it. Over 1,000 tokens the random part gives a factor of about 5.8 in either direction, and the systematic part lowers the ratio by a factor of 4.6. Together they place two thirds of the answers between 4.6 × 5.8 = 27 times less probable and about 1.2 times more probable. An answer that is entirely typical for the generating program is thus several times less probable for the training program.

> **Calculation.** One answer of 1,000 tokens under the model: Standard deviation for one token: √(2 × 0.001535) = 0.055; Random part: 0.0554 × √1,000 = 1.752, a factor of e^1.752 = 5.8; Systematic part: 0.001535 × 1,000 = 1.535, a factor of e^1.535 = 4.6; About two thirds of the answers: from e^(−1.535 − 1.752) = 1/27 to e^(−1.535 + 1.752) = 1.2

Figure 1 shows twelve such answers. At 1,000 tokens, 21% of all answers still have a ratio between 1/2 and 2. At 8,000 tokens only 0.5% do, and the typical ratio is about 1 to 220,000.

> **Calculation.** Answers of 8,000 tokens: Systematic part: 0.001535 × 8,000 = 12.3, a factor of e^12.3 = about 220,000; Random part: 0.0554 × √8,000 = 4.96, a factor of about 142; Within a factor of 2: 0.5%, against 21% at 1,000 tokens

**Figure 1.** The ratio of an answer drifts away from 1 as the answer becomes longer. Each thin line follows one answer and shows how probable its text up to this token is for the training program, relative to the generating program. The dashed line is the typical course, and the shaded band contains about two thirds of all answers. *Try:* extend the answers to 8,000 tokens, then choose the smaller difference of Qwen3-8B. *Simplified:* the lines are random draws from a model with independent, normally distributed deviations, whose size is set by the measured mean. In real answers the deviations are uneven and larger where the model is uncertain.

The systematic part increases with the length whatever the distribution of the deviations, because average drops add up. The square root requires independent deviations, and the shares above also the normal distribution. Real deviations are uneven: they grow with the uncertainty of the model about the token [Zhu et al. 2026b, Section 3.2 How TIM Harms RL]. The model therefore does not predict the ratio of a given answer. A measurement supports the systematic part. Over long answers, the sum recorded in training was three times that of a replay, in which neither program draws tokens [Zhu et al. 2026b, Section 3.2 How TIM Harms RL].

**To remember.** Over an answer, the systematic deviation increases with the length itself. Random deviations increase only with its square root, if they are independent. Long answers therefore suffer most.

The model behind the figure

Let $D$ be the mean difference of a token, measured as a KL divergence. If the logarithm of the token ratio follows a normal distribution with variance $\sigma^2$, and the ratios average to 1 over the drawn tokens, as they must when the generating program can draw every token, then its mean is $-\sigma^2/2$ and $D = \sigma^2/2$. For an answer of $T$ independent tokens,

$$
\ln \Omega \;\text{has the mean}\; -D\,T \quad\text{and the standard deviation}\quad \sqrt{2 D\,T} .
$$

For $D = 1.535 \times 10^{-3}$ the two are equal at about 1,300 tokens. Beyond this length the systematic part dominates.

The same model shows why weights for whole answers are difficult to use. If each answer is weighted by $\Omega$, a few answers receive most of the weight. The effective sample size, as a share of all answers, is $e^{-2DT}$. It is 4.6% at 1,000 tokens for the large model and 28% for the smaller one.

> **Calculation.** Effective share of the answers: e^(−2 × 0.001535 × 1,000) = 4.6%; With 0.00064: e^(−2 × 0.00064 × 1,000) = 28%

**To remember.** From a measured mean difference $D$ and a length $T$, the product $D\,T$ tells, under this model, whether a weight for the whole answer is still usable. Above 1, less than a third of the answers retain a ratio between 1/2 and 2.

### Four measures

Studies report the difference in several measures, which cannot be converted into one another.

| Measure                                        | Definition                                                       | What it shows                | What it conceals                                      |
|:-----------------------------------------------|:-----------------------------------------------------------------|:-----------------------------|:------------------------------------------------------|
| Mean KL divergence, often as the “k3” estimate | mean of ω − 1 − ln ω over the drawn tokens                       | overall size, never negative | whether all tokens deviate a little or a few strongly |
| Mean absolute difference                       | mean of the absolute value of ln ω                               | typical size for one token   | the direction                                         |
| Share of extreme tokens                        | share whose ratio exceeds a limit such as 2, in either direction | rare large deviations        | everything below the limit                            |
| Ratio of whole answers                         | sum of ln ω along each answer                                    | accumulation and direction   | depends on the length                                 |

The k3 estimate is the measure used by the study of Qwen3-30B-A3B [Ma et al. 2025a (R3), Section 3.1 Policy Discrepancies Analysis, ‘KL Divergence Estimation’]. A mean gives an upper bound on the extremes. At a mean of 1.535 × 10⁻³, at most 0.8% of the tokens can deviate by more than a factor of 2. For an answer of 1,000 tokens this still allows eight of them.

> **Calculation.** Upper bound on the share of extreme tokens: Smallest contribution of a token whose ratio is 0.5 or less: 0.5 − 1 − ln 0.5 = 0.193; 0.001535 ÷ 0.193 = 0.8%

All four are meaningful for this lecture only at equal weights. The difference that a system records during asynchronous training also contains the lag. The lag was the larger part in one study (§3), whereas in another the numerical part grew to 1.2 × 10⁻³ [REINFORCE Zero (Hu et al. 2026), 3. Kernel alignment unlocks unclipped importance sampling] in the authors’ own measure, about six times the lag part.

**To remember.** A stated difference needs its measure, its model, and the information whether both programs held the same weights. Numbers in different measures must not be compared.

## 3. Six causes

**In short.** The same token can receive different probabilities because the weights differ, the additions are ordered differently, the number formats differ, other experts are chosen, or the token was drawn with other settings. Different kernels, batches, and layouts act mainly through the order of the additions and the rounding of partial sums. Each cause leaves a different pattern. One isolates it by fixing the weights and the tokens and changing one thing at a time.

The recorded and the recomputed probability can differ for reasons that call for different remedies. The measured sizes in the table come from different models and programs and use different measures, so the rows must not be ranked. Only the value for lag isolates its cause. The values for kernels and formats are complete differences between two programs, to which batch and load also contribute. The row on experts counts changed choices and not their effect on the probabilities.

| Cause              | What differs                                   | Measured size and setting                                                                                              | How it is identified                                                          |
|:-------------------|:-----------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------|
| Lag                | the weights                                    | 0.020 to 0.058 for each token, measure not named, Qwen3.6-35B-A3B, asynchronous                                        | disappears when both programs hold the same version                           |
| Kernels and layout | the order of additions                         | KL 6.4 × 10⁻⁴, Qwen3-8B, two common programs                                                                           | remains at equal weights, small at nearly every token                         |
| Batch and load     | the kernel or the division of a sum            | one changed setting, such as the batch size: 95 to 99% of the difference between two programs, Qwen3-30B-A3B           | the same program disagrees with itself at another load                        |
| Number format      | the rounding                                   | KL 0.0007 with BF16 in both programs, 0.0013 with FP8 in both, and 0.0029 with an FP8 cache in addition, Qwen3-30B-A3B | changes with the format of one program                                        |
| Choice of experts  | which weights are used                         | 10% of the choices, 94% of the tokens, Qwen3-30B-A3B                                                                   | the recorded choices differ, with large deviations at some tokens             |
| Sampling settings  | the distribution from which the token is drawn | no isolated measurement found                                                                                          | the ratio follows the setting, or a token has probability zero in one program |

The first row belongs to Lecture 6.5. It is listed here because lag and numerical causes end up in the same recorded number. The Miles team measured both parts in two asynchronous runs of one experiment, the numerical part with ordinary programs and the lag with identical ones. The numerical part was 0.006 to 0.0095 for each token, and the part due to lag was about two to ten times as large [Miles 2026, true on-policy RL, Staleness: separating weight lag from kernel mismatch].

### Kernels, batches, and layouts

A kernel is the program for one operation on the accelerator. Training and generation use different kernels for the same operation, because one processes whole sequences and the other a few new tokens at a time. A kernel also divides large sums into parts, and this division can depend on the size of the batch. If a model is split over several accelerators, their number determines the parts as well. Lecture 1.4 §6 explains why each of these changes the last digits of a result.

A study of Qwen3-30B-A3B examined which of these causes matters most. The researchers replayed the same tokens with one setting changed, for example the size of the batch or the layout, and compared the result with the difference between two complete programs. Every single change produced 95 to 99% of the full difference [Zhu et al. 2026b, Section 3.4 Why Algorithmic Mitigations Fall Short]. Two runs of one program with the same configuration also differed by 95 to 97% [Zhu et al. 2026b, Section 3.4 Why Algorithmic Mitigations Fall Short]. The authors then altered one input number of one token by a single rounding step. In the following tokens, the replays with and without this step differed by 69 to 91% of the full difference [Zhu et al. 2026b, Section 3.4 Why Algorithmic Mitigations Fall Short].

In this model the final size of the difference therefore depended little on which source of rounding remained. The authors explain that a deviation reaches all later tokens through attention and the choice of experts [Zhu et al. 2026b, Section 3.4 Why Algorithmic Mitigations Fall Short]. That this *amplification* ends at a level set by the model is our reading, from one model with experts. If it holds more generally, sources of rounding do not add up, and removing one of several may achieve almost nothing. Two findings limit this reading. Coarser formats raised the difference by a factor of 2 to 4.5, and a replay of the experts halved it in the same model (§6). The level thus depends on the format and on the choice of experts.

**To remember.** In this experiment one remaining source of rounding restored nearly the whole difference. Partial alignment of kernels may therefore bring little.

### Number formats

Fewer digits increase the rounding error. Lecture 1.2 §2 describes the formats and Lecture 3.4 their use in training. The generating program often uses a coarser format than the training program, because 8-bit arithmetic accelerates the generation, which can be the largest part of a job, above all with long answers (see Lecture 6.5).

The library verl published measurements with Qwen3-30B-A3B over 100 steps. The mean KL divergence in the last 20 steps was 0.00065 when both programs used BF16, 0.00131 with 8-bit numbers in both, and 0.00290 when the cache was stored in 8 bits as well [verl FP8 documentation, Experiments and Results, ‘Qwen3-30B-A3B MoE Model on H20, with FP8 KV Cache’]. The cache matters because every later token reads from it. The accuracy of the three runs stayed within the noise of the evaluation [verl FP8 documentation, Experiments and Results, ‘Qwen3-30B-A3B MoE Model on H20, with FP8 KV Cache’]. All three used capped token weights (§5). In another test, with a dense model of 8 billion parameters and 8 bits in the generating program only, the accuracy dropped without them [verl FP8 documentation, Experiments and Outcomes, ‘Qwen3-8B-Base Dense Model’].

A coarse format has more effect at some places than at others. MiniMax found large values in the output layer to be the main source of its difference [MiniMax 2025 (MiniMax-M1), Section 3.2 Efficient RL Scaling with Lightning Attention – Challenges and Recipes]. Computing this layer in 32 bits raised the correlation between the probabilities of the two programs from about 0.9 to 0.99 [MiniMax 2025 (MiniMax-M1), Section 3.2 Efficient RL Scaling with Lightning Attention – Challenges and Recipes]. This is the operation of our small example. Another study cites cases in which the same measure was not sufficient [Qi et al. 2025b (FP16), Section 2.2 Engineering Attempts to Reduce the Mismatch].

**To remember.** A coarser format increases the difference, and the output layer and the cache are sensitive places. The size of the difference alone does not predict the accuracy of a run.

### The choice of experts

In a mixture-of-experts model, a small network in each layer, the router, selects a few experts for each token (see Lecture 3.3 §1). The selection is discrete. If two experts at the limit of the selection have nearly equal scores, a rounding error is enough to exchange them [Ma et al. 2025a (R3), Section 3.2 Routing Discrepancies Analysis], and the token is then processed with other weights.

In Qwen3-30B-A3B, about 10% of the routers chose different experts [Ma et al. 2025a (R3), Section 3.2 Routing Discrepancies Analysis] in the two programs, and 94% of the tokens had a different choice in at least one layer [Ma et al. 2025a (R3), Section 3.2 Routing Discrepancies Analysis]. The two numbers agree qualitatively. Each token passes 48 layers, and if every router deviated independently with a probability of 10%, 99.4% of the tokens would be affected. The measured share is lower, which indicates that the deviations are concentrated on some tokens.

> **Calculation.** Tokens with at least one different choice: No difference in 48 layers: 0.9⁴⁸ = 0.6%; At least one: 99.4%; Different choices for each token: 0.1 × 48 = 4.8

Figure 2 shows how a rare event for each router becomes common for each token. The same study considers the choice of experts the main reason why the difference is larger than in models without experts [Ma et al. 2025a (R3), Section 3.2 Routing Discrepancies Analysis]. The comparison involves two different models, so other properties may contribute. A replay of the choices within the same model supports the claim (§6).

**Figure 2.** Few choices differ, but almost every token is affected. Each column is one token of an answer, and each row is one of the 48 layers with experts. A filled cell marks a choice of experts that differs between the two programs. The strip below marks every token with at least one filled cell. *Try:* lower the share of different choices to 1% and compare the two shares. *Simplified:* the cells are drawn at random and independently. In measurements the differences are concentrated on some tokens.

**To remember.** A rounding error can exchange an expert. With many layers this happens somewhere for nearly every token.

### Sampling settings

A token is often not drawn from the probabilities of the model itself. A temperature below 1 sharpens the distribution, and top-p sampling excludes improbable tokens. The two programs then use different distributions by design, even without any rounding.

In our example a temperature of 0.7 raises the probability of “84” from 57.1 to 66.7%. If the training program compares its own 57.1% with this value, the ratio is 0.86. If only the two most probable candidates are allowed, the ratio is 0.82, and “94” can never be drawn. Both deviations are far larger than the 1.026 due to rounding.

> **Calculation.** Temperature 0.7 for the drawing: Scores divided by 0.7: 17.54, 16.39, 15.86; Probability of “84”: 66.7%; Ratio: 0.571 ÷ 0.667 = 0.86

> **Calculation.** Only the two most probable candidates: Probability of “84”: 0.5707 ÷ (0.5707 + 0.2539) = 69.21%; Ratio: 0.5707 ÷ 0.6921 = 0.82, and the same for “74”

A temperature can be corrected if the training program applies it as well. An excluded token cannot be recovered by any weight, because it does not occur in the answers. DeepSeek describes the excluded tokens as a difference between the sets of possible tokens, which violates the assumptions of importance sampling [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 3.1 Scaling GRPO, ‘Keep Sampling Mask’]. It therefore records the permitted tokens while generating and applies the same restriction in training [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 3.1 Scaling GRPO, ‘Keep Sampling Mask’].

**To remember.** The recorded probability must describe the distribution from which the token was drawn, including temperature and excluded tokens.

### Identifying the cause

An efficient search begins with the largest and simplest differences. The order below is our recommendation, assembled from the methods of the studies.

| Step | Comparison                                                                            | If the difference disappears or changes sharply  |
|:-----|:--------------------------------------------------------------------------------------|:-------------------------------------------------|
| 1    | The recorded answers of a run against a replay with the exact version that wrote them | Lag was the main part.                           |
| 2    | The same tokens with temperature 1 and all tokens permitted                           | The settings were treated differently.           |
| 3    | The generating program against itself, at another load                                | The result depends on the batch.                 |
| 4    | Replay with the recorded choice of experts                                            | The choice of experts was the main part.         |
| 5    | Both programs in the same number format, then in 32 bits                              | The format contributes.                          |
| 6    | One sequence in both programs, layer by layer                                         | The first layer that differs contains the cause. |

Steps 1 and 2 need no change to either program. Step 6 is the comparison with a reference that Lecture 1.5 describes. If small deviations are amplified as in the experiment above, only the first layer that differs is informative.

Small deviations at nearly all tokens suggest formats or kernels, and rare large ones suggest the choice of experts. A deviation that begins at one position and persists suggests an error in the cache or in the positions. A software fault can resemble numerical noise, so an unusually large difference should first be treated as a fault.

**To remember.** We recommend comparing first at equal weights and equal tokens, and then changing one thing at a time. The first deviating layer points to the cause, whereas the final difference does not.

Faults found by an exact comparison

Thinking Machines made its two programs agree bit by bit and reports the faults that thereby became visible (Thinking Machines 2026, zero mismatch).

- **Concurrent access to the cache.** While one batch is computed, the next is prepared, and both use the same cache. Without proper synchronisation they disturb each other. This may happen only once in millions of tokens [Thinking Machines 2026, zero mismatch, Race conditions in the scheduler].
- **A window that is too wide by one.** Some layers let a token attend only to a limited number of earlier tokens. The setting of a widely used kernel counts the tokens before the present one [Thinking Machines 2026, zero mismatch, FlashAttention sliding window API subtleties], whereas other programs include it. The company found this fault in several public libraries and in its own [Thinking Machines 2026, zero mismatch, FlashAttention sliding window API subtleties].
- **A rounded output layer.** This is the case of our small example.
- **Weights loaded in the wrong format.** A checkpoint stored a few weights in BF16 instead of 32 bits. An earlier test with a tolerance had not detected it [Thinking Machines 2026, zero mismatch, Incorrect checkpoints].

An exact comparison detects such faults because any deviation is an error. A comparison with a tolerance accepts every deviation below the limit.

**To remember.** If the programs are supposed to agree exactly, every difference indicates a fault. This is a benefit of exact agreement that does not depend on its effect on the training.

## 4. Harm to training

**In short.** In several runs the difference grew before the training collapsed. This observation does not separate cause from effect. More informative are experiments in which only the difference was removed. In several of them the collapse did not occur. In others, removing it gave no clear gain. The difference can cause a failure in some settings, but it is not established that it causes most failures.

A run is said to collapse when its reward falls sharply and does not recover. Many authors attribute such failures to the mismatch.

### Two kinds of harm

The first kind concerns the update. If answers from one distribution are treated as if they came from another, the average update points in a slightly wrong direction. It has a *bias*, an error that does not disappear with more answers. §5 deals with its correction.

The second kind concerns the use of the model. The weights are optimised for the arithmetic of the training program, but they are later used with that of the generating program, both for the next answers and in the final service. One study calls this the parameters being optimal for one program but not for the other [Qi et al. 2025b (FP16), Section 2 Background, ‘Deployment Gap’], and notes that weights in the loss repair the first kind but not the second [Qi et al. 2025b (FP16), Section 2 Background, ‘Deployment Gap’]. The size of the second kind was not measured separately in the studies we read.

**To remember.** Weights in the loss can correct the update. They do not change the fact that the model is trained with one arithmetic and used with another.

### A difference that grows before a collapse

Several groups report the same course. In one, algorithms that eventually collapsed showed a growing difference beforehand [Qi et al. 2025b (FP16), Section 4.2 Comparison with Existing Algorithmic Corrections, ‘Training Dynamics’]. In another, the measured difference rose 12 to 28 steps before the size of the gradient and the reward changed [Zhu et al. 2026b, Section 7.5 Impact on RL Training]. The difference is therefore useful as a warning.

As evidence of a cause it is weak, because three explanations fit the same curve.

1.  The difference disturbs the updates, and the model deteriorates.
2.  The updates are harmful for another reason, for example because the learning rate is too high. They move the weights to a region in which rounding has more effect, and the difference grows as a consequence.
3.  Both amplify each other. A larger difference damages the update, and the damaged update increases the difference.

Some observations support the second or third explanation. Microsoft compared its two programs on identical inputs at two checkpoints and found a larger difference at the later one [RL infrastructure at Microsoft AI, ¶174]. The programs and the inputs were the same, so the training of the weights alone had enlarged the difference. Another study reduced the learning rate from 10⁻⁶ to 10⁻⁷ [Zhang et al. 2026a (Beyond Precision), Section 3.1 Why LR Scheduler] and found that the difference remained small [Zhang et al. 2026a (Beyond Precision), Abstract]. The change of the learning rate acted on the difference, so the difference cannot be independent of the optimisation. The authors’ explanation, that the weights enter regions of high curvature, is stated as a hypothesis [Zhang et al. 2026a (Beyond Precision), Section 3.1 Why LR Scheduler]. Qi and colleagues likewise suspect an effect of the optimisation behind the extreme differences that they observed before a collapse, and call for further validation [Qi et al. 2025b (FP16), Section 4.2 Comparison with Existing Algorithmic Corrections, ‘Training Dynamics’].

**To remember.** A difference that grows before a collapse is a warning sign. Its position in time does not show that it is the cause.

### Experiments that remove the difference

A stronger test compares two runs that differ only in the difference between the programs. The table gives the experiments that come closest to this.

| Study and setting                                             | What was changed                                            | What happened                                                         |
|:--------------------------------------------------------------|:------------------------------------------------------------|:----------------------------------------------------------------------|
| Zhu et al., Qwen3-30B-A3B, synchronous, 300 steps             | programs made identical bit by bit                          | AIME 2024 at step 300: 36.7% against 2.2%                             |
| Xin et al., R1-Distill-Qwen-1.5B, sanity test on few problems | programs made identical                                     | reward 0.84 after 600 steps, against a fall from 0.73 to 0.44         |
| REINFORCE Zero, the same 1.5B model, synchronous, no lag      | kernels aligned                                             | mean of five tests after 2,000 updates: 45.2% against 27.4%           |
| Qi et al., the same 1.5B model                                | FP16 in place of BF16                                       | no collapse, difference about 24 times smaller                        |
| vLLM, DeepSeek-V4-Flash, 100 steps                            | programs made identical                                     | reward held, against a fall in an untuned comparison run              |
| Microsoft, model with 180B parameters, 7B of them active      | programs made identical, the two runs started a month apart | higher evaluation scores at comparable steps, values only in a figure |
| Wang et al., Qwen3.5-9B and 35B-A3B, asynchronous             | kernels made identical                                      | no clear gain in most settings, slightly better in two                |
| Zhang et al., Qwen3 base models, filtered data                | FP16 in place of BF16                                       | both collapsed                                                        |

The first three rows are the strongest support for a causal role. In the first, the runs used the same recipe, and the training with identical programs improved for all 300 steps [Zhu et al. 2026b, Section 3.2 How TIM Harms RL]. In the second, the reward of the ordinary run fell from 0.733 to 0.436, while the other reached 0.843 [Xin et al. 2026, Section 8.6 On-Policy RL Rollouts and Training, ‘BF16 GRPO stability’]. In the third there was no lag that could explain the failure, and the numerical part of the difference grew almost a hundredfold within 1,800 updates [REINFORCE Zero (Hu et al. 2026), 3. Kernel alignment unlocks unclipped importance sampling] while the accuracy fell from 43.7 to 27.4% between updates 1,000 and 2,000 [REINFORCE Zero (Hu et al. 2026), 3. Kernel alignment unlocks unclipped importance sampling]. All three come from the developers of the methods, the first with one run for each setting and the others without stating the number of runs. The two experiments with larger models are weaker evidence. The comparison run of vLLM was not tuned, and might not collapse so easily with tuning [Finish RL Training Faster: Bitwise-Consistent, High-Performa, Finish RL Training Faster: Bitwise-Consistent, High-Performance, Agent-Driven]. The two runs of Microsoft started a month apart [RL infrastructure at Microsoft AI, ¶194], so other parts of the system may have changed.

The last two rows restrict the conclusion. Wang and colleagues removed the difference in asynchronous runs and state that this brings no clear gain in accuracy [Wang 2026, GDN mismatch blog, Full setup]. For a model with experts there was no gain in reward [Wang 2026, GDN mismatch blog, MoE: Qwen3.5-35B-A3B on the same MATH recipe]. Lag remained in these runs, so another disturbance was present. In most of them the reward also rose without the measure, and a run that is stable anyway cannot be rescued. Zhang and colleagues found that the finer format did not prevent the collapse in their setting [Zhang et al. 2026a (Beyond Precision), Section 4.4 Ablations on FP16 Precision]. The finer format reduces the difference but does not remove it.

With FP16 in both programs, the training arithmetic also becomes more precise, so these tests change more than the difference.

**To remember.** In some recipes, removing only the difference prevented a collapse, which supports a causal role there. In other recipes it changed little. A general statement for large models is not yet possible.

## 5. Corrections in the loss

**In short.** Importance weights can correct the update without changing the programs. Exact weights are right on average, but a few answers with large weights make the estimate scatter widely. A cap on the weights reduces the scatter and leaves a lasting error. Weights for single tokens scatter little, but ignore how the rest of the answer was produced. Published comparisons do not agree: capped token weights prevented a collapse in two cases and only delayed it in three.

A correction in the loss leaves both programs as they are and changes the influence of each token or answer on the update. It also acts on lag, which methods that align the arithmetic cannot do.

### Bias and variance of a weight

Two properties describe an estimate. Its *bias* is the deviation of its average from the true value. Its *variance* describes how widely single estimates scatter around this average. More data reduce the scatter, but not the bias.

Consider answers of three kinds, with assumed probabilities. The generating program writes kind A with 90%, kind B with 9%, and kind C with 1%. For the training program the probabilities are 80, 10, and 10%. We want to estimate the share of kind C from 1,000 answers of the generating program. The exact weights are 0.89, 1.11, and 10.

| Weights                               | Estimate of the share of C, on average | Typical scatter for 1,000 answers | Error on average |
|:--------------------------------------|---------------------------------------:|----------------------------------:|-----------------:|
| true value                            |                                    10% |                                   |                  |
| none                                  |                                     1% |                        0.3 points |        −9 points |
| exact                                 |                                    10% |                        3.1 points |             none |
| exact, but at most 2                  |                                     2% |                        0.6 points |        −8 points |
| answers with a weight above 2 omitted |                                     0% |                              none |       −10 points |

The exact weights are right on average, but their scatter is ten times that of the unweighted estimate. The estimate depends on about ten answers of kind C, each of which counts ten times. In a batch of 100 answers, kind C is absent with a probability of 37%, and the estimate is then zero. The cap reduces the scatter to a fifth and leaves most of the error.

> **Calculation.** Estimates of the share of the third kind: Weights: 0.80 ÷ 0.90 = 0.89, 0.10 ÷ 0.09 = 1.11, 0.10 ÷ 0.01 = 10; Without weights: 0.01; Exact weights: 0.01 × 10 = 0.10, standard deviation √((0.01 × 10² − 0.10²) ÷ 1,000) = 0.031; Cap of 2: 0.01 × 2 = 0.02, standard deviation √((0.01 × 2² − 0.02²) ÷ 1,000) = 0.006

> **Calculation.** A batch of 100 answers: No answer of the third kind: 0.99¹⁰⁰ = 37%

This example is extreme on purpose. Most tokens in real runs have ratios near 1, and a cap of 2 does not affect them. The cap acts on the few tokens or answers with a large ratio, and it can only lower a weight, never raise one. What the training program considers much more probable than the generating program is therefore always counted too little.

A cap that introduces a bias can still be the better choice. The total error of an estimate contains both parts, and with small batches the scatter can dominate.

**To remember.** A cap on importance weights exchanges scatter for a lasting error. More answers reduce the scatter only.

### Weights for tokens and for answers

An answer has as many ratios as tokens, and its exact weight is their product. For an answer of three tokens with the assumed ratios 1.1, 0.9, and 1.2, it is 1.19. §2 showed that such products become extreme over thousands of tokens. Three groups of methods avoid the product or its extremes.

> **Calculation.** An answer of three tokens: Weight of the answer: 1.1 × 0.9 × 1.2 = 1.19

| Method                                                           | Effect on the update                                           | What it corrects                                                                                  | What it leaves                                                              |
|:-----------------------------------------------------------------|:---------------------------------------------------------------|:--------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------|
| Capped token weights (*truncated importance sampling*, TIS)      | each token counts by its own ratio, at most for example 2      | the draw of this token                                                                            | the earlier and later tokens of the answer, and the effect of the cap       |
| Answer weights with omission (*masked importance sampling*, MIS) | each answer counts by its product and is omitted above a limit | the whole answer below the limit                                                                  | the omitted answers, and a large scatter                                    |
| Masks for deviating answers or tokens                            | whatever deviates too far is omitted                           | by itself nothing, but it removes the most harmful samples. Some masks also weight what they keep | the difference in the rest where it is not weighted, and a selection effect |

The first method is the most common among the systems that we read. Olmo 3 multiplies its loss by the capped ratio [Olmo Team 2025 (Olmo 3), Section 4.4 Reinforcement Learning with OlmoRL : The Cherry on Top, ‘4.4.1 OlmoRL Algorit…], and the recipes of verl for 8-bit answers use a cap of 2 [Qiu et al. 2026 (FP8-RL), Section 2.3.2 Experiments]. It is cheap if the generating program records its probabilities and the training program computes its own for equal weights. The latter may need an additional forward pass, about a quarter more computation in the training [Qi et al. 2025b (FP16), Section 2.1 Correcting Biased Gradient via Importance Sampling, ‘2.1.1 Existing Implement…].

A token weight is incomplete even without a cap. In the three-token answer, the second token receives the weight 0.9. The text before it, however, was also drawn with other probabilities, and so was the token after it, which influences the reward. The weight of the second token contains neither. The resulting error is small if all ratios are close to 1, and it increases with the length of the answer.

DeepSeek-V3.2 uses a mask for whole answers. It omits an answer only if its advantage is negative and its mean deviation is large, on the grounds that a model learns most from its own mistakes, whereas foreign mistakes can be harmful [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 3.1 Scaling GRPO, ‘Off-Policy Sequence Masking’]. The authors observed better stability in some runs [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 3.1 Scaling GRPO, ‘Off-Policy Sequence Masking’] but the passage gives no numbers.

A fourth method, *score centring*, addresses a different consequence. Suppose that every answer received the same positive reward, and that no average was subtracted from it. The model should then not change. In the example of §1, however, “84” is drawn too seldom, so the training program lowers its score. Subtracting the average of the group (see Lecture 6.3) removes the push if all rewards are equal. If they differ, capped token weights generally still bias the update for longer answers. Score centring calculates the average push at each position and subtracts it. In three short runs with a model of 0.6 billion parameters, it sufficed against rounding to 8 bits. Against lag it ended at 12% accuracy, and at 32% together with importance weights [Li et al. 2026l, Section 4.1 Source dependence of the corrections].

**To remember.** A token weight corrects one draw and scatters little. An answer weight corrects the whole answer and scatters widely. A mask alone corrects nothing and limits the damage.

The corrections as formulas

Let $g_{i,t}$ be the contribution of token $t$ of answer $i$ to the gradient (see Lecture 6.3), $m_i$ a weight for the answer, and $w_{i,t}$ a weight for the token. The corrected gradient is the average over answers of

$$
m_i \sum_t w_{i,t}\, g_{i,t} .
$$

| Method                    | $m_i$                                                                              | $w_{i,t}$                                                                                                                                                               |
|:--------------------------|:-------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| No correction             | 1                                                                                    | 1                                                                                                                                                                     |
| Exact weights for answers | $\Omega_i$                                                                              | 1                                                                                                                                                                     |
| TIS with cap $C$      | 1                                                                                    | $\min(\omega_{i,t}, C)$                                                                                                                                                               |
| MIS with limit $C$    | $\Omega_i$ if $\Omega_i \le C$, otherwise 0                                                      | 1                                                                                                                                                                     |
| DeepSeek-V3.2             | 0 if the advantage is negative and the mean of $-\ln \omega_{i,t}$ is above a limit, otherwise 1 | 1                                                                                                                                                                     |
| IcePop, as in INTELLECT-4 | 1                                                                                    | $\omega_{i,t}$ within a band, otherwise 0. The band is for example 0.2 to 5 [Intellect et al. 2026, Section 3.4 Reinforcement Learning, ‘IcePop with exact score centering’] |

The original texts on TIS and MIS were not available to us. The formulas follow a later paper, which gives the token weight [Qi et al. 2025b (FP16), Section 2.1 Correcting Biased Gradient via Importance Sampling, ‘2.1.1 Existing Implement…] and the single ratio for the whole answer [Qi et al. 2025b (FP16), Section 2.1 Correcting Biased Gradient via Importance Sampling, ‘2.1.1 Existing Implement…]. In these two formulas both probabilities belong to the weights that wrote the answer. A later change of the weights enters separately, through the clipped ratio of the loss. IcePop and other forms without this second ratio divide the current training probability by the recorded one [Intellect et al. 2026, Section 3.4 Reinforcement Learning, ‘IcePop with exact score centering’], so that the weight includes the lag.

The exact answer weight is unbiased only for the plain policy gradient. If the loss also contains a clip, the clip introduces a bias of its own.

**To remember.** The methods differ in the unit that receives a weight, token or answer, and in what happens above the limit, cap or omission.

Score centring: a constant reward should not push the model

If every answer receives the same reward $c$ and no average is subtracted, the average push on the score of “84” is the reward times the difference between the probability with which “84” was drawn and its probability in the training program. This is −0.014 $c$ and not 0. Exact weights remove this push. A cap or a mask restores a part of it.

> **Calculation.** Push on the score of “84” for the same reward c: c × (0.5565 − 0.5707) = -0.014 c; With the ratios as weights: c × (0.5565 × 1.0256 − 0.5707) = 0

To calculate the push at each position, the probabilities of all candidates in the generating program must be recorded, and not only that of the drawn token. Han and Hu show that with capped weights a constant added to the reward changes the update [Han and Hu 2026, Abstract], and that subtracting the group mean, which cancels the constant, generally still leaves a bias for capped token weights if the rewards differ [Han and Hu 2026, Abstract]. INTELLECT-4 applied centring together with a mask. In its developers’ test the difference grew without limit under the mask alone, and stayed bounded with centring [Intellect et al. 2026, Section 3.4 Reinforcement Learning, ‘IcePop with exact score centering’]. The report does not state the size of the model in this test. A preprint with models of 0.6 and 1.7 billion parameters reports that the numerical part stays roughly constant and that centring removes most of its bias [Li et al. 2026l, Abstract]. Its runs lasted 40 steps, and longer runs show growth (§4).

Centring does not correct the choice of earlier tokens or the reward itself.

**To remember.** With capped weights even an equal reward for all answers pushes the model in some direction if no average is subtracted. If the rewards differ, capped token weights generally leave a bias even after this subtraction. Score centring removes both, but not the error of the cap itself.

### Published comparisons

Several comparisons test corrections, and they disagree above all on capped token weights.

Qi and colleagues trained a model of 1.5 billion parameters on 1,460 problems that it can learn, with both programs in BF16 (Qi et al. 2025b (FP16)). Without a correction the training collapsed early [Qi et al. 2025b (FP16), Section 4.2 Comparison with Existing Algorithmic Corrections]. Capped token weights delayed the collapse slightly [Qi et al. 2025b (FP16), Section 4.2 Comparison with Existing Algorithmic Corrections]. Only the variant with weights for whole answers remained stable [Qi et al. 2025b (FP16), Section 4.2 Comparison with Existing Algorithmic Corrections], at a training accuracy of 95% [Qi et al. 2025b (FP16), Section 4.2 Comparison with Existing Algorithmic Corrections], against 99% for a run in FP16. The authors explain the slower progress by the variance of these weights [Qi et al. 2025b (FP16), Section 6 Discussions, ‘The Bias-Variance Tradeoff under BF16 Precision’].

Zhang and colleagues used Qwen3 base models with other data. Omission by token weights did not prevent the collapse [Zhang et al. 2026a (Beyond Precision), Section 4.3 Ablation Experiments on Importance Sampling; Zhang et al. 2026a (Beyond Precision), Figure 11; Zhang et al. 2026a (Beyond Precision), Section 4.3 Ablation Experiments on Importance Sampling], whereas capped token weights did [Zhang et al. 2026a (Beyond Precision), Section 3.1 Why LR Scheduler]. Their text does not mention a test of omission by whole answers. Ma and colleagues obtained both outcomes with Qwen3-30B-A3B. Capped token weights delayed the collapse from step 60 to step 105 from one starting model, and no collapse occurred within 180 steps from another [Ma et al. 2025a (R3), Table 1].

Zhu and colleagues found with the same model that capped token weights delayed the collapse by 20 steps only [Zhu et al. 2026b, Section 7.5 Impact on RL Training]. A combination of several corrections with replay, switched on at step 200, avoided it, at 35 to 47% more time for each step [Zhu et al. 2026b, Section 3.4 Why Algorithmic Mitigations Fall Short]. In contrast, Thinking Machines trained a model of 8 billion parameters with at most 4,096 tokens for each answer. Identical programs trained smoothly there. For ordinary programs the authors report that the reward collapsed without weights, and that the training proceeded smoothly with importance weights [He 2025, Thinking Machines blog, True on-policy RL].

This last post does not state whether these weights were capped or applied to tokens. The settings of all these studies differ in model, data, length, and learning rate, and each result rests on few runs, so we do not derive an order of rank.

**To remember.** Of the six cases described here, capped token weights only delayed the collapse in three and prevented it in two. In the sixth case, weights of an unstated kind prevented it. The studies do not show which conditions decide this.

## 6. Removing the difference

**In short.** Instead of correcting the loss, one can make the programs agree. Replaying the recorded experts roughly halves the difference in one model. Using the same number format in both programs removes a further part. With the same kernels and a fixed order of all additions, both programs obtain the same bits. This last method removes the numerical part completely, at costs from almost nothing to several times the training time. None of them removes lag.

The methods of this section act on the cause, from partial to complete removal.

### Replaying the experts

The generating program records which experts it chose for each token, and the training program uses the same ones. The scores of the experts are computed again, and only the choice is taken from the record [Ma et al. 2025a (R3), Section 4.1 Implementation]. The method is called *rollout routing replay*, or R3 (Ma et al. 2025a (R3)).

On Qwen3-30B-A3B, replay reduced the mean difference from 1.535 × 10⁻³ to 7.5 × 10⁻⁴ [Ma et al. 2025a (R3), Section 4.3 Empirical Analysis of R3 on Training-Inference Discrepancies]. This is close to the value of 6.4 × 10⁻⁴ for the smaller model without experts. In the authors’ test with one update for each batch, three runs without replay collapsed [Ma et al. 2025a (R3), Section 5.2 Experimental Results], whereas those with replay did not. A fourth run without replay, with capped token weights, remained stable.

In the authors’ measurement, the time for each token increased by 3.45%. DeepSeek uses the method since its version V3-0324 and considers it crucial for stability [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 3.1 Scaling GRPO, ‘Keep Routing’], and INTELLECT-4 reports that it reduced the difference by 60% [Intellect et al. 2026, Section 3.4 Reinforcement Learning, ‘Router replay and high-staleness stability’].

> **Calculation.** Time for each token with replay: 42,321 ÷ 40,910 = 1.0345

Zhu and colleagues found it slower than capped token weights [Zhu et al. 2026b, Section 3.4 Why Algorithmic Mitigations Fall Short], which added 15 to 21% to the time of a step in their system. Replay leaves all other causes in place. In the same study it was combined with three corrections in the loss. The combination avoided the collapse, but 27 to 56% of the difference remained [Zhu et al. 2026b, Section 3.4 Why Algorithmic Mitigations Fall Short]. In addition, replay is appropriate only for nearly equal weights. After several updates, the current model may prefer other experts than those in the record.

**To remember.** Replay ensures that both programs use the same experts. It does not align their arithmetic, and it becomes questionable when the weights have changed.

When replay itself does harm

Jin and colleagues point out that an expert which the current model would choose, but which is not in the record, receives no gradient from this token [Jin et al. 2026 (RDC), Section 3.3 Routing Determines Gradient Support]. In their view replay therefore introduces a bias [Jin et al. 2026 (RDC), Abstract]. Their alternative, *router drift control*, compares for each answer how often the two programs used each expert, and omits the answers with the largest difference. In asynchronous training of Qwen3-30B-A3B with 8-bit answers, it was combined with capped weights. Its mean on AIME 2024 and 2025 was 5.5 points better than with capped weights alone and 4.5 points better than with replay [Jin et al. 2026 (RDC), Abstract]. These are the authors’ best values during each run. The runs with replay had no capped weights [Jin et al. 2026 (RDC), Section 4.1 Experimental Setup], so the second comparison contains the effect of both measures.

The report on openPangu-2.0 describes harm from another cause. In deep layers and long answers, the internal values of the two programs drifted apart [Huawei 2026 (openPangu-2.0), Section 4.4.1 Current Practices]. A full replay then distorted the output strongly [Huawei 2026 (openPangu-2.0), Section 4.4.1 Current Practices], and its authors replay the choices of a token only if the recorded and the recomputed ones overlap sufficiently.

**To remember.** The larger the lag or the numerical drift, the less suitable is a record of the choices. The published comparisons cover one model and few runs.

### The same number format in both programs

Two different strategies are available. The first uses a finer format in both programs. The older 16-bit format FP16 has ten fraction bits in place of seven, and thus eight times the precision [Qi et al. 2025b (FP16), Section 3.4 Why FP16 is the Key for RL Fine-Tuning] of BF16. In our example, FP16 numbers between 8 and 16 would be 1/128 apart, and the ratio of “84” would be 0.999. On R1-Distill-Qwen-1.5B, the difference became about 24 times smaller [Qi et al. 2025b (FP16), Section 3.5 Offline Analysis Results], measured on whole answers before training, and all tested algorithms trained stably. In the test of Zhang and colleagues, FP16 did not prevent the collapse (§4). The price is a smaller range. Small gradients can become zero [Qi et al. 2025b (FP16), Section 3.2 Stabilizing FP16 Training with Loss Scaling], so the loss has to be scaled, and the authors note that very large models may present difficulties [Qi et al. 2025b (FP16), Section 6 Discussions, ‘Rethinking the Precision Tradeoff in RL Fine-Tuning’]. A finer format in the generating program only can also stabilise the training, but at a high cost. With training in BF16 and generation in 32 bits, the run was stable, but generation took nearly three times as long [Qi et al. 2025b (FP16), Section 4.4 Ablation on the Precision].

The second strategy accepts a coarse format and uses it in both programs. The training program computes its forward pass with the same rounded weights as the generating program, and keeps finer master weights for the update. With 8-bit answers and 16-bit training, a run on Qwen3-8B-Base with answers of up to 16,000 tokens collapsed after 20 steps [Xi et al. 2026 (Jet-RL), Section 3.3 BF16-Train-FP8-Rollout without Calibration is Unstable]. With 8 bits in both programs, it converged [Xi et al. 2026 (Jet-RL), Section 5.2 Accuracy Evaluation], 2.7 points below 16-bit training. With the same base model and capped token weights, however, verl reports that the mixed formats matched 16-bit training [verl FP8 documentation, Experiments and Outcomes, ‘Qwen3-8B-Base Dense Model’].

**To remember.** A shared coarse format can be better than two different ones, because equal rounding cancels in the ratio. A finer format in both programs reduces the difference but does not remove it.

Speed and precision of 8-bit answers

The attraction of 8-bit formats is the speed of generation. Published gains depend on the model and the software. verl reports about 12%, and up to 18% with newer software [verl FP8 documentation, Experiments and Outcomes, ‘Qwen3-8B-Base Dense Model’], for a dense model of 8 billion parameters and over 35% [verl FP8 documentation, Experiments and Outcomes, ‘Qwen3-30B-A3B-Base MoE Model’] for Qwen3-30B-A3B. A separate report on the same library gives 44% for a model of 8 billion parameters if both the matrices and the cache are stored in 8 bits [Qiu et al. 2026 (FP8-RL), Section 2.3.2 Experiments]. None of these numbers is the gain for a whole training step.

Some parts are usually excluded from the rounding. In verl these are the routers, the output layer, and the embeddings [verl FP8 documentation, Usage], because errors in them have a large effect on the result.

**To remember.** Coarser formats accelerate the generation, and the routers and the output layer commonly retain a finer format.

### Bit-identical programs

The strictest method lets both programs compute every number identically. This requires the same kernels, the same formats, and a fixed order of all additions, independent of the batch and of the number of accelerators. Lecture 1.4 §6 describes kernels whose result does not depend on the batch. In reinforcement learning, the training program has to follow the same rules. The recorded and the recomputed probabilities are then equal in every bit, and the ratio at equal weights is exactly 1.

In our example both programs would round to 12.25, 11.50, and 11.125, and both would assign “84” a probability of 55.6%. Agreement does not mean that the numbers are more accurate. Both programs now contain the same rounding error, and the model is trained with exactly the arithmetic that will be used later.

The published costs range widely. All of them come from the developers. For Miles we converted tokens per second into time.

> **Calculation.** Duration of a step: 1 ÷ 0.93 = 1.08 and 1 ÷ 0.90 = 1.11

| System and setting                                      | Cost relative to ordinary programs                                                                                                                                                                                 |
|:--------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Unimatch, Qwen3-30B-A3B and Qwen3.6-35B-A3B             | 0.98 to 1.04 times [Zhu et al. 2026b, Section 1 Introduction] the time of a step                                                                                                                                   |
| Detent, dense models of 1.5B and 8B                     | up to 1.18 times [Xin et al. 2026, Section 1 Introduction] the time of a step                                                                                                                                      |
| Miles, GLM-5.2 and DeepSeek-V4-Flash on 64 H200 GPUs    | 0.93 and 0.90 times [Miles 2026, true on-policy RL, Intro] the tokens per second, or 1.08 and 1.11 times the time                                                                                                  |
| vLLM, DeepSeek-V4-Flash on 32 GB200 GPUs                | 91% of the speed of generation [Finish RL Training Faster: Bitwise-Consistent, High-Performa, Section 3.2 Results and who pays], training not measured                                                             |
| MiniMax Forge, MiniMax-M4 with 2.74 trillion parameters | 95.6% of the efficiency [MiniMax 2026, Forge V2.0, Bitwise Rollout–Training Alignment with Minimal Overhead] of the whole job                                                                                      |
| Wang et al., vLLM and TorchTitan, Qwen3.5               | 2 to 3 times [Wang 2026, GDN mismatch blog, Full setup] the training time, and about 5 times [Wang 2026, GDN mismatch blog, 5. Conclusion: a debugging tool, not a production default] with an agent in a terminal |

Zhu and colleagues also timed VeXact, a competing system that generated without tensor, context, or expert parallelism, and found 7.3 to 10.9 times [Zhu et al. 2026b, Section 7.4 Performance] the ordinary duration of a step.

The differences have two main reasons. Early solutions replaced fast kernels by slower ones whose result is independent of the batch, and some do not support all forms of parallelism [Zhu et al. 2026b, Section 3.3 Why Bitwise Consistency Is Hard]. Later ones keep the fast kernels and fix only those properties that change the result. The support is also limited to certain models, layouts, and generations of accelerators.

Identical programs do not remove lag, so corrections in the loss remain useful in asynchronous training. Miles found that with identical programs but without a cap, single weights still reached the thousands, and only the combination with replay remained smooth [Miles 2026, true on-policy RL, Staleness: separating weight lag from kernel mismatch]. Ordinary programs with replay also lost accuracy without a cap. With a cap of 2, identical programs without replay and ordinary ones with it remained smooth [Miles 2026, true on-policy RL, Staleness: separating weight lag from kernel mismatch]. REINFORCE Zero, with aligned kernels and a dense model of 1.5 billion parameters, remained stable over 20,000 asynchronous updates without a cap [REINFORCE Zero (Hu et al. 2026), 6.2. Stable asynchronous learning over 20,000 updates]. The Miles authors found that changes in the choice of experts made up most of these extreme weights [Miles 2026, true on-policy RL, Staleness: separating weight lag from kernel mismatch].

A second benefit concerns the search for faults. Wang and colleagues, who found no clear gain in accuracy, recommend identical programs as a tool for finding faults [Wang 2026, GDN mismatch blog, 5. Conclusion: a debugging tool, not a production default]. If the difference is exactly zero and the run still fails, the cause lies in the data or in the algorithm.

**To remember.** Bit-identical programs remove the whole numerical part, but neither lag nor errors in the method. Their cost depends mainly on whether the fast kernels and the parallel layout can be retained.

How identical bits are obtained

- **The training program calls the kernels of the generating program.** The vLLM team lets the forward pass of the training call the inference kernels directly [Finish RL Training Faster: Bitwise-Consistent, High-Performa, Finish RL Training Faster: Bitwise-Consistent, High-Performance, Agent-Driven]. It also changed these kernels, so that batch, parallel layout, and reading or writing of a token do not affect the result [Finish RL Training Faster: Bitwise-Consistent, High-Performa, Finish RL Training Faster: Bitwise-Consistent, High-Performance, Agent-Driven].
- **The selection of the kernels is fixed.** Many fast kernels already give the same result for every batch, but the program selects among them by the batch. It suffices to fix the few values on which this selection depends [Xin et al. 2026, Abstract].
- **The sums are made independent of the order.** Unimatch converts the numbers into integers before it adds them, because the order does not matter for integers [Zhu et al. 2026b, Section 1 Introduction].
- **Rules by position in the model.** IsoExec makes every choice that affects a result depend on the position of a number in the model, and not on the layout of the run [Jiang et al. 2026f, Section 1 Introduction].

Different generations of accelerators are a separate problem. IsoExec reproduced the probabilities of 106,008 tokens exactly between H100 and B200 GPUs [Jiang et al. 2026f, Section 5.4 Heterogeneous Rollout and Scoring] in BF16. For 8-bit matrices the two generations keep different numbers of digits within the hardware [vLLM 2026, zero mismatch across GPUs, Section 1.1 Why Two GPUs Disagree on the Same Matmul: The (G, F) Model]. A solution of the vLLM team therefore needed 51 to 148% more time for each token [vLLM 2026, zero mismatch across GPUs, Route A: Symmetric Unified Protocol (Full 552B 0 bit diff Achieved)].

A bit-identical forward pass does not prove that the gradients are right. The backward pass needs its own test.

**To remember.** Identical bits require the same kernels, or rules that fix every sum. Between generations of accelerators this can be expensive.

## 7. Choosing a remedy

**In short.** We recommend the following order, which was not tested as a whole. The first step is to record the probabilities and to measure the difference at equal weights. Large causes with a simple remedy come next: settings, faults, and different formats. A model with experts usually also needs replay. Corrections in the loss are needed wherever lag remains. Bit-identical programs are worth their price if they are available for the model at low cost, or for a limited search for faults.

Most systems combine several remedies.

| Remedy                         | What it corrects                         | Cost                                                                                                               | What it leaves                                                         |
|:-------------------------------|:-----------------------------------------|:-------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------|
| Capped token weights           | the draw of single tokens, including lag | 15 to 21% more time for a step [Zhu et al. 2026b, Section 3.4 Why Algorithmic Mitigations Fall Short] in one study | the rest of the answer, the effect of the cap, the second kind of harm |
| Weights or masks for answers   | whole answers, or the most harmful ones  | omitted answers, scatter                                                                                           | the omitted answers, and with masks alone the difference in all others |
| Score centring                 | the average push at each position        | recorded probabilities of many candidates                                                                          | earlier tokens and rewards, a large part of the error due to lag       |
| Replay of experts              | other choices of experts                 | about 3% by its authors, more than capped token weights in another study                                           | all other rounding, suitable only for small lag                        |
| FP16 in both programs          | most of the rounding error               | smaller range, scaled loss                                                                                         | a smaller difference, and in one study the collapse                    |
| The same coarse format in both | the difference between two formats       | work on the training program                                                                                       | different kernels                                                      |
| Bit-identical programs         | the whole numerical part                 | from almost none to several times the training time                                                                | lag                                                                    |

### An order of steps

This order follows from the mechanisms and was not tested as a whole.

1.  **Record.** Store for each token its probability, the version of the weights, the settings of the drawing, and in models with experts the choices.
2.  **Measure at equal weights.** Compare both programs on the same tokens before the first update, and repeat this at intervals with a saved version. The numerical part can grow during the training.
3.  **Remove faults and differences in settings.** They can exceed all rounding and cost nothing afterwards.
4.  **Align the formats, and replay the experts where there are any.** Both act on large causes and are widely available.
5.  **Correct what remains, above all lag.** Begin with capped token weights and observe how often the cap acts. If it acts often or if answers are very long, a mask for answers is a possible addition, or score centring together with the weights.
6.  **Consider bit-identical programs** if they are available for the model and layout. The decision depends on their cost in the actual job and on the value of an exact test for faults.

### What to monitor

Four curves are useful: the mean difference, the share of extreme tokens, the sum along whole answers, and the share of tokens or answers affected by a cap or mask. A suitable limit depends on the model and measure. INTELLECT-4 kept its mean difference below the value of 0.01, above which its training had become unstable [Intellect et al. 2026, Section 3.4 Reinforcement Learning, ‘Router replay and high-staleness stability’]. The production model Mistral Large 4 stayed below 5 × 10⁻³ in a different measure [Mistral Large 4, Section 4.4.2 Train-inference mismatch]. Both values include the lag of asynchronous training, so they are not values at equal weights. Neither can be transferred to another system without a test.

If a curve rises, the answers of this moment should be replayed at equal weights. The replay shows whether lag or arithmetic has increased.

**The large example.** For Qwen3-30B-A3B with answers of about 8,000 tokens, the product of mean difference and length is about 12, so weights for whole answers are out of the question. This limit does not apply to token weights. Replay halves the product and is the first measure. If the training is asynchronous, capped token weights are added for the lag. If collapses still occur, a comparison with identical programs would show whether the numerical part is responsible.

**To remember.** Our recommendation is to measure first, at equal weights. Then remove the large and simple causes, and correct in the loss what remains.

## 8. Summary

**In short.** Two programs with the same weights round differently and therefore assign different probabilities. The difference is small for a token and large for a long answer. Its causes can be separated by experiments at equal weights. Several studies show that it can cause a collapse, and others found no clear gain from removing it.

- **One token.** In the example the rounding of three scores changes 57.1 into 55.6%. The ratio of 1.026 corrects the number of draws. A service uses only the drawn token, whereas reinforcement learning uses its probability.
- **A whole answer.** Systematic deviations increase with the length, and random ones, if independent, with its square root. The systematic part exists because the generating program prefers the tokens that it rates higher.
- **Causes.** Lag, the order of additions, the batch, the number format, the choice of experts, and the settings of the drawing must be separated. Replays of the same tokens with one change at a time achieve this.
- **Harm.** A difference that grows before a collapse does not prove a cause. Experiments that removed only the difference support a causal role in some recipes and show little effect in others.
- **Corrections in the loss.** Exact weights are right on average and scatter widely. A cap reduces the scatter and leaves a lasting error. Token weights ignore the rest of the answer. Alone, such weights prevented a collapse in some studies and only delayed it in others.
- **Removing the difference.** Replay aligns the experts, a shared format aligns the rounding, and identical programs align everything except lag.

**To remember.** Two numbers summarise the state of a system. The ratio at equal weights should be close to 1. The mean difference multiplied by the length of an answer should be well below 1 if weights for whole answers are to be used.

## 9. Open questions

- **How much of the harm remains in large models?** The two experiments with more than 35 billion parameters that we found do not settle this. In that of Microsoft the runs were a month apart, and in that of vLLM the comparison run was not tuned (§4).
- **Why does the difference grow during training?** It has been observed at equal inputs and weights. Whether the updates seek regions in which the programs disagree, or whether these regions are merely frequent, is not known.
- **Which correction suits which part?** Lag and rounding enter the same ratio but behave differently. Li et al. compared the corrections for both parts, with three runs for each setting, but only on models of up to 1.7 billion parameters over 40 steps (Li et al. 2026l). A test on larger models and long runs is missing.
- **How large is the second kind of harm?** Models are trained with one arithmetic and used with another. The loss in quality that is due to this alone has not been published in the texts we read.
- **What is the cost of a fault in the settings?** A wrong temperature or a missing restriction to permitted tokens produces large ratios. Its effect on a complete run has not been measured, to our knowledge.

## 10. Check yourself

**Explain**

1.  The training program computes the reference probabilities again and obtains a ratio of 1 at every token. A colleague concludes that there is no mismatch. What is wrong with this conclusion?
2.  A chat service and a reinforcement-learning job use the same generating program with BF16 scores. Why is the rounding a concern only for the second?

**Estimate**

3.  For a token with three candidates, the training program gives 50, 30, and 20%, and the generating program 48, 31, and 21%. Calculate the three ratios. How many of 1,000 draws fall on each candidate, and what are the weighted counts?
4.  A dense model has a mean difference of 6.4 × 10⁻⁴, and its answers have 4,000 tokens. By what factor does the systematic part lower the ratio of a typical answer, and what factor corresponds to the random part?
5.  Answers of a rare kind occur with 2% in the generating program and with 10% in the training program. What share does a weighted estimate give on average, with exact weights and with a cap of 2? Does the error decrease with ten times as many answers?

**Diagnose**

6.  In an asynchronous run the difference rises for 50 steps, and then the reward falls. Name two explanations, and an experiment that separates them.
7.  At equal weights, nearly all tokens agree closely, but about 0.5% deviate by more than a factor of 2. The model has 48 layers with experts. What do you examine first, and how?

**Decide**

8.  You train a dense model of 8 billion parameters synchronously, with answers of 500 tokens and a mean difference of 6 × 10⁻⁴. Bit-identical programs would double the training time. Would you use them?

Answers

1.  The recomputation compares the training program with itself. The answers were still drawn from the distribution of the generating program. The recorded probabilities are needed to see the difference.
2.  The service uses only the drawn token, and few answers change. The job uses the probability itself, compares it with changes of similar size, and feeds the result back into the model.
3.  The ratios are 1.042, 0.968, and 0.952. The draws are 480, 310, and 210, and the weighted counts are 500, 300, and 200.
4.  The systematic part is 6.4 × 10⁻⁴ × 4,000 = 2.56, a factor of about 13. The random part is √(2 × 2.56) = 2.26, a factor of about 10 in either direction.
5.  The exact weight is 5, and the estimate is 10% on average. With the cap it is 2% × 2 = 4%. More answers reduce the scatter but not this error.
6.  The difference may have damaged the updates, or a learning rate that is too high may have moved the weights to a region in which both the difference and the reward deteriorate. Lag may also have increased. First replay the answers at equal weights, which separates lag from arithmetic. Then repeat the run from the same checkpoint with the difference removed, for example with identical programs, and in another run with a lower learning rate only.
7.  Rare and large deviations suggest the choice of experts. Compare the recorded choices of the affected tokens with those of the training program, and repeat the comparison with replay. If the deviations persist, search for a fault in the cache or in the settings.
8.  Probably not for the whole run. The product of difference and length is 0.3, so under our model about 60% of the answers have a ratio between 1/2 and 2, and there is no lag. A short test with identical programs would still help to exclude faults. Should the difference grow during the run, the decision has to be reviewed.

## 11. Limits of the evidence

**In short.** That the difference exists and accumulates is well supported. Its effect on training was studied mostly with models of 1.5 to 35 billion parameters, by the authors of the methods, mostly with one run for each setting or an unstated number. The comparisons of corrections contradict one another in part.

- **Scale.** The better controlled comparisons use models of up to about 35 billion parameters. Reports on larger models describe what was done and its cost, but rarely compare it with a run without the measure.
- **Few runs.** Most studies that we read either have one run for each setting or do not state the number. Li et al. are an exception, with three short runs for each setting on small models. AIME 2024 has 30 problems, so one problem corresponds to 3.3 points.
- **Selected values.** Some papers report the best value during a run. This favours methods that rise quickly and collapse later.
- **Own systems.** The results on identical programs, replay, and FP16 come from their developers. The contrary results of Wang et al. come from a group that had built the method itself.
- **Our own numbers.** The scores of the small example and the probabilities of the three kinds of answers are assumed. The model of independent, normally distributed deviations is ours and simplifies strongly.

**To remember.** The mechanisms of §1 and §5 and the systematic part of §2 follow from the arithmetic. The size of the random part rests on our model. How much these effects matter in a particular large run has to be measured there.

The main results and their settings

| Result                                                                                  | Source and setting                                          | Kind of source                                           |
|:----------------------------------------------------------------------------------------|:------------------------------------------------------------|:---------------------------------------------------------|
| Size of the difference, choice of experts, replay                                       | Ma et al., Qwen3-30B-A3B and Qwen3-8B, 2,048 problems       | preprint, 2025, own method                               |
| Systematic part, spread of one rounding step, identical programs, effect of corrections | Zhu et al., Qwen3-30B-A3B, 300 steps                        | preprint, 2026, own method                               |
| FP16 and comparison of corrections                                                      | Qi et al., 1.5B sanity test, further models of up to 30B    | preprint, 2025, own method                               |
| FP16 does not help, learning rate does                                                  | Zhang et al., Qwen3 base models of 4B and 8B                | preprint, 2026, own method                               |
| Text and answers under different loads                                                  | Xin et al., Qwen3-30B-A3B and Llama-3.1-70B, 1,319 problems | preprint, 2026                                           |
| Failure without lag                                                                     | REINFORCE Zero, 1.5B                                        | paper by the developers, 2026, number of runs not stated |
| No clear gain from identical kernels                                                    | Wang et al., Qwen3.5 models, three tasks                    | blog of the developers, 2026, mostly one run each        |
| Growth at equal inputs                                                                  | Microsoft, model not named                                  | company report, 2026, size not given                     |
| Higher scores with identical programs                                                   | Microsoft, 180B parameters, 7B active                       | the same report, two runs started a month apart          |
| Corrections for rounding and for lag separately                                         | Li et al., Qwen3-0.6B and 1.7B, 40 steps                    | preprint, 2026, three runs for each setting              |
| Same coarse format in both programs                                                     | Xi et al., Qwen3-8B and Qwen2.5-7B                          | preprint, 2026, own method                               |
| Measurements by format                                                                  | verl, Qwen3-30B-A3B, 100 steps                              | documentation of the library                             |
| Replay under lag                                                                        | Jin et al., Qwen3-30B-A3B, 8-bit answers                    | preprint, 2026, own method                               |

## Further reading

- Qi et al., *Defeating the Training-Inference Mismatch via FP16* (2025), §2 to §4: the two kinds of harm, the corrections in one notation, and the test on few problems (Qi et al. 2025b (FP16)).
- Zhu et al., *Different Parallelism, Same Bits* (2026), §3 and §7: the most detailed measurement of the causes and of the systematic part (Zhu et al. 2026b).
- Ma et al., on aligning the routers of training and inference (2025), §2 and §3: the choice of experts and its replay (Ma et al. 2025a (R3)).
- Wang et al., on mismatch in asynchronous reinforcement learning (2026): a careful report in which identical programs bring no clear gain (Wang 2026, GDN mismatch blog).
- Zhang et al., *Beyond Precision* (2026): the mismatch as a consequence of the optimisation (Zhang et al. 2026a (Beyond Precision)).

## References

- DeepSeek-AI 2025 (DeepSeek-V3.2). DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models. https://arxiv.org/abs/2512.02556
- Finish RL Training Faster: Bitwise-Consistent, High-Performa. Finish RL Training Faster: Bitwise-Consistent, High-Performance, Agent-Driven. https://vllm.ai/blog/2026-10-14-train-inference-consistency
- Han and Hu 2026. Baselines and Score Centering in Policy Gradient Estimation. https://arxiv.org/abs/2610.22263
- He 2025, Thinking Machines blog. Defeating Nondeterminism in LLM Inference. https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/
- Huawei 2026 (openPangu-2.0). openPangu-2.0: Towards Reliable and Efficient Agentic Reasoning. https://huggingface.co/openpangu/openPangu-2.0-Pro/blob/main/openPangu-2.0%20Tech%20Report.pdf
- Intellect et al. 2026. INTELLECT-4: Technical Report. https://arxiv.org/abs/2612.35428
- Jiang et al. 2026f. IsoExec: Eliminating Training-Inference Mismatch in LLM Reinforcement Learning Systems. https://arxiv.org/abs/2612.27534
- Jin et al. 2026 (RDC). Router Drift Control: Mitigating Off-Policy Degradation in Mixture-of-Experts Reinforcement Learning. https://arxiv.org/abs/2610.21682
- Li et al. 2026l. On the Origin and Evolution of Training-Inference Mismatch in LLM Reinforcement Learning. https://arxiv.org/abs/2610.40945
- Ma et al. 2025a (R3). Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers. https://arxiv.org/abs/2510.11370
- Miles 2026, true on-policy RL. True On-Policy RL: Bit-Exact Rollout and Training with SGLang and Miles. https://www.lmsys.org/blog/2026-11-23-miles-true-on-policy
- MiniMax 2025 (MiniMax-M1). MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention. https://arxiv.org/abs/2506.13585
- MiniMax 2026, Forge V2.0. Forge V2.0: Cluster-Scale Agentic RL Systems and Algorithms Behind MiniMax M4. https://www.minimax.io/blog/forge-v2
- Mistral Large 4. Mistral Large 4. https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/main/assets/technical_report.pdf
- Olmo Team 2025 (Olmo 3). Olmo 3. https://arxiv.org/abs/2512.13961
- Qi et al. 2025b (FP16). Defeating the Training-Inference Mismatch via FP16. https://arxiv.org/abs/2510.26788
- Qiu et al. 2026 (FP8-RL). FP8-RL: A Practical and Stable Low-Precision Stack for LLM Reinforcement Learning. https://arxiv.org/abs/2601.18150
- REINFORCE Zero (Hu et al. 2026). REINFORCE Zero: Kernel Alignment Unlocks Stable Asynchronous RL with Importance Sampling. https://github.com/hijkzzz/REINFORCE-Zero/blob/main/REINFORCE-Zero.pdf
- RL infrastructure at Microsoft AI. RL infrastructure at Microsoft AI. https://microsoft.ai/news/rl-infrastructure-at-microsoft-ai/
- Thinking Machines 2026, zero mismatch. Zero Train-Inference Mismatch on Tinker. https://thinkingmachines.ai/news/zero-train-inference-mismatch/
- verl FP8 documentation. FP8 RL in verl. https://verl.readthedocs.io/en/latest/low_precision/fp8.html
- vLLM 2026, zero mismatch across GPUs. Toward Zero-Mismatch RL on Any Mix of NVIDIA GPUs. https://vllm.ai/blog/2026-12-18-zero-mismatch-gb200-h200-deepseek-v41
- Wang 2026, GDN mismatch blog. Defending Against the Training–Inference Numeric Mismatch in RL (Especially Linear Attention) — and Whether It Helps Async RL. https://yichuan-w.github.io/blog/GDN-train-inference-mismatch-asyncRL/
- Xi et al. 2026 (Jet-RL). Jet-RL: Enabling On-Policy FP8 Reinforcement Learning with Unified Training and Rollout Precision Flow. https://arxiv.org/abs/2601.14243
- Xin et al. 2026. Detent: Batch-Invariant LLM Serving and RL Rollouts at Near-Stock Speed. https://arxiv.org/abs/2611.10611
- Zhang et al. 2026a (Beyond Precision). Beyond Precision: Training-Inference Mismatch is an Optimization Problem and Simple LR Scheduling Fixes It. https://arxiv.org/abs/2602.01826
- Zheng et al. 2025 (GSPO). Group Sequence Policy Optimization. https://arxiv.org/abs/2507.18071
- Zhu et al. 2026b. Different Parallelism, Same Bits: Bitwise-Consistent LLM Reinforcement Learning with Unimatch. https://arxiv.org/abs/2611.37869
