# Reinforcement learning with verifiable rewards

Source: https://xserban.github.io/folia/frontier-systems/posts/f6-3-rlvr/ · Version 0.25 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Lambert 2025, Section 1.4 An Intuition for Post-Training], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how a model improves by its own attempts when a program can check them. It follows one question with four attempts through a complete update, describes a large run, and discusses the faults of the method, what it adds to a model, and how models obtain rewards without doing the task. The lecture builds on 6.0 (loss of an example) and 6.2 (policy and KL divergence).*

## Introduction

For many questions a program can decide whether an answer is right. The result of a calculation can be compared with a known number, and code can be run against tests. This makes a different kind of training possible. Supervised fine-tuning needs an example that somebody has written (see Lecture 6.0 §1), and preference optimisation needs a comparison of two answers (see Lecture 6.2). Here only the question and the checking program are given. The model writes several answers of its own, the program checks them, and training makes the answers that passed more probable.

This method is called reinforcement learning with verifiable rewards (RLVR). The name was introduced with Tülu 3 in the autumn of 2024 [Lambert 2025, Section 1.4 An Intuition for Post-Training]. The method became widely known in January 2025, when DeepSeek published the reasoning model R1, and it is now a regular stage in the training of large models. It also raises questions that the earlier stages do not have. How can a model improve if nobody shows it a better answer? What happens if the model finds a way to pass the check without solving the task?

**Two running examples.** The small one is again the question “What is 12 × 7?”. Four attempts at it are followed through a complete update, with probabilities invented for the purpose. The large one is DeepSeek-R1-Zero, because its report describes this kind of training in more detail than those of most models of its size. It starts from DeepSeek-V3-Base, a mixture of experts with 671 billion parameters, of which 37 billion are active for each token [DeepSeek-AI 2025 (DeepSeek-R1), Table 8], and uses no other training in between.

**Outline.** The background explains rollout, verifier, and reward. §1 calculates one update by hand, and §2 shows why the use of older attempts needs a limit. §3 describes the large run. §4 discusses faults of the basic method and their repairs, and §5 what the training adds to a model. §6 compares the sources of reward, §7 treats models that obtain the reward without doing the task, and §8 the merging of several specialists. A summary, open questions, and exercises follow (§9 to §11), and §12 discusses the limits of the evidence. Three related subjects have lectures of their own: tasks with tools and many turns (see Lecture 6.4), the computing job (see Lecture 6.5), and numerical differences between generation and training (see Lecture 6.6).

**To remember.** The model produces its own training data, and a program decides which of them are worth repeating. The quality of that program therefore limits what can be learned.

## Background: rollout, verifier, and reward

**Policy and rollout.** A language model assigns a probability to every possible answer. Seen in this way it is called a policy, written $\pi(y \mid x)$ for the answer $y$ to the question $x$ (see Lecture 6.2). An answer can be drawn at random according to these probabilities, token by token. Such a drawn answer is a rollout, or simply an *attempt*. Two attempts at the same question usually differ, and this variation is what the method learns from.

**Verifier and reward.** The *verifier* is the program that checks an attempt. It returns a number, the *reward*, which in the simplest case is 1 for a right answer and 0 for a wrong one. DeepSeek-R1 was asked to give the result of a mathematical problem in a specified format, for example within a box, so that a rule can check it [DeepSeek-AI 2025 (DeepSeek-R1), Section 2.2 Reward Design]. For programming tasks, the code was run against a set of test cases [DeepSeek-AI 2025 (DeepSeek-R1), Section 2.2 Reward Design].

The policy of the small example can give three results to “What is 12 × 7?”. The verifier extracts the number and compares it with 84.

| Attempt     | Probability | Reward |
|:------------|------------:|-------:|
| “It is 84.” |        0.25 |      1 |
| “It is 74.” |        0.50 |      0 |
| “It is 94.” |        0.25 |      0 |

The model is right in one of four cases. This is another model than the one of Lecture 6.2, and its probabilities are invented as well.

The verifier sees only the number. An attempt that reaches 84 by a wrong calculation receives the reward too, and so does a correct answer in three long-winded sentences. Lecture 6.2 used comparisons to distinguish between such answers.

**To remember.** A verifier judges the result and not the way to it. Everything it does not check has no influence on the reward.

## 1. One question with four attempts

**In short.** The model answers the same question several times. Each attempt is compared with the average of its group. Attempts above the average become more probable, and those below it less probable. If all attempts receive the same reward, nothing changes. The model therefore learns only from questions that it sometimes solves.

In supervised fine-tuning the target is given. Here the direction of an update has to be obtained from numbers that say only “right” or “wrong”. The calculation follows the method of *group relative policy optimisation* (GRPO), which DeepSeek introduced in 2024 and later used for R1. One simplification, the omission of a division, is discussed in §4.

### Comparison within a group

The model makes four attempts. Their results are 84, 74, 74, and 94, so the rewards are 1, 0, 0, and 0, with an average of 0.25.

A reward of 1 has no meaning by itself. If the model always solved the question, one more right answer would be nothing new. The useful quantity is the difference between the reward of an attempt and the reward that was to be expected. It is called the advantage. GRPO takes the average reward of several answers to the same question [Shao et al. 2024, Section 4.1 Group Relative Policy Optimization, ‘4.1.1 From PPO to GRPO’] as the expected value:

$$
A_i = R_i - \text{average of } R_1, \dots, R_K .
$$

Here $R_i$ is the reward of attempt $i$, $A_i$ its advantage, and $K$ the number of attempts in the group.

The right attempt has the advantage 1 − 0.25 = +0.75, and each of the three wrong ones 0 − 0.25 = −0.25. The four values add up to zero.

> **Calculation.** Advantages in the group: Average reward: (1 + 0 + 0 + 0) ÷ 4 = 0.25; Right attempt: 1 − 0.25 = +0.75; Each wrong attempt: 0 − 0.25 = −0.25; Sum: 0.75 − 3 × 0.25 = 0

**To remember.** An attempt counts only in comparison with the other attempts at the same question. Ask of every advantage: better than what?

### The update rule

The rule is short: each attempt pushes the logarithm of its own probability up or down, in proportion to its advantage. An attempt with a positive advantage thus becomes more probable, and one with a negative advantage less probable.

As in Lecture 6.2, each possible answer has one *logit*, a number from which its probability is computed, and the learning rate is 1. A push for one result raises its logit and, as shown there, lowers all logits a little, in proportion to their probabilities. This second effect is multiplied by the advantage as well. Over the group it is therefore multiplied by the sum of the advantages, which is zero, and disappears. What remains for each result is the sum of the advantages of its attempts, divided by the four attempts. The logit of 84 rises by 0.75 ÷ 4 = 0.19. The logit of 74 falls by 0.50 ÷ 4 = 0.13, because two attempts gave this result, and that of 94 by 0.25 ÷ 4 = 0.06.

| Result | Probability before | Sum of advantages | Change of the logit | Probability after |
|:-------|-------------------:|------------------:|--------------------:|------------------:|
| 84     |               0.25 |             +0.75 |               +0.19 |              0.31 |
| 74     |               0.50 |             −0.50 |               −0.13 |              0.45 |
| 94     |               0.25 |             −0.25 |               −0.06 |              0.24 |

After one update the model solves the question in 31% of its attempts and no longer in 25%.

> **Calculation.** One update, learning rate 1, averaged over the four attempts: Logit of 84: +0.75 ÷ 4 = +0.1875; Logit of 74, two attempts: −2 × 0.25 ÷ 4 = −0.125; Logit of 94: −0.25 ÷ 4 = −0.0625; 0.25 × e^0.1875 = 0.302, 0.50 × e^−0.125 = 0.441, 0.25 × e^−0.0625 = 0.235, sum 0.978; Divided by the sum: 0.31, 0.45, 0.24

The right answer was never shown to the model. It already had a probability of 0.25, and it was reinforced because the verifier accepted it. The wrong answers were not corrected either. They only lost probability, the most frequent one the most.

Figure 1 repeats the calculation for other groups.

**Figure 1.** One group of four attempts and the update that follows from it. The outlines show the probabilities before the update, the filled bars those after it. With one right attempt out of four, the right result gains what the two wrong ones lose. *Try:* choose a group in which all attempts are right, and then one in which none is, and explain why the two updates are the same. *Simplified:* only three results are possible, their probabilities are invented, and the update acts directly on their logits.

In a real model an attempt consists of many tokens, and its advantage is given to all tokens of the answer [Shao et al. 2024, Section 4.1 Group Relative Policy Optimization, ‘4.1.2 Outcome Supervision RL with GRPO’]. A useful step in a failed attempt is thus made less probable, and a mistake in a successful one more probable. Only over many attempts do these errors cancel, because useful steps occur more often in successful ones.

**To remember.** Training shifts probability from failed to successful attempts. It can select only what the model already produces from time to time.

Derivation: the policy gradient

The derivation shows that the update above follows from one goal, a higher average reward, and that the average of the group may be subtracted without changing the direction. The question $x$ is fixed and left out of the notation.

**Step 1, the goal.** The expected reward of the policy $\pi_\theta$ with weights $\theta$ is the sum over all possible answers, $J(\theta) = \sum_y \pi_\theta(y)\,R(y)$. The reward of a given answer does not depend on the weights.

**Step 2, the gradient.** Only the probabilities depend on $\theta$, so $\nabla J = \sum_y R(y)\,\nabla\pi_\theta(y)$. The verifier need not be differentiable, because its derivative does not occur.

**Step 3, from a sum to an average.** The sum has too many terms to be computed. Since $\nabla \ln \pi = \nabla\pi / \pi$, each term can be written with the factor $\pi_\theta(y)$:

$$
\nabla J = \sum_y \pi_\theta(y)\,R(y)\,\nabla\ln\pi_\theta(y) .
$$

This is the average of $R(y)\,\nabla\ln\pi_\theta(y)$ over answers drawn from the policy. It can be estimated from a few attempts.

**Step 4, from answers to tokens.** The probability of an answer is the product of the probabilities of its tokens, so its logarithm is a sum, and $\nabla\ln\pi_\theta(y) = \sum_t \nabla\ln\pi_\theta(y_t \mid y_{<t})$. Every token receives the same factor $R(y)$.

**Step 5, subtracting a constant.** Let $b$ be a number that does not depend on the attempt. Its contribution is

$$
\sum_y \pi_\theta(y)\,b\,\nabla\ln\pi_\theta(y) = b\,\nabla\sum_y \pi_\theta(y) = b\,\nabla 1 = 0 ,
$$

because the probabilities always add up to one. Replacing $R$ by $R - b$ therefore leaves the average gradient unchanged. A good choice of $b$, such as the expected reward, usually makes the estimate from few attempts less noisy.

**Step 6, the average of the group.** The average of $K$ attempts contains the reward of the attempt itself, so it is not quite independent of it. Of the average, the share $1/K$ is the attempt’s own reward, and the other terms contribute zero by step 5. The expected gradient is thus $(1 - 1/K)\,\nabla J$. The direction is right, and the length is smaller by a factor that the learning rate can absorb. If the average is taken over the *other* attempts only, each advantage is larger by the factor $K/(K-1)$, and the shortening disappears. The division by the standard deviation (§4) changes more, because it gives questions other weights relative to each other.

**Check with the small example.** For logits, $\partial \ln\pi(y)/\partial z_j$ is $1 - \pi(j)$ if $j = y$, and $-\pi(j)$ otherwise. Only 84 has a reward, so the exact gradient is 0.25 × 0.75 = 0.1875 for the logit of 84, −0.25 × 0.50 = −0.125 for 74, and −0.25 × 0.25 = −0.0625 for 94. These are the changes in the table above. They agree exactly because the four attempts have the same proportions as the policy. Another group gives another step, and only the average over many groups, corrected by the factor of step 6, equals the gradient.

**To remember.** The gradient of the average reward is an average over the model’s own attempts, each weighted by its reward. Subtracting a baseline changes the noise and not the direction.

### Questions that teach nothing

Suppose that all four attempts give 84. The average is 1, each advantage is 1 − 1 = 0, and the update is zero. If all four are wrong, the average is 0, and each advantage is 0 − 0 = 0. The reward changes nothing in this case either. Only a penalty for the distance from the reference (§2) would still act.

The two cases have different reasons. A question that is always solved needs no change. A question that is never solved does need one, but no attempt shows in which direction. The model spends the same compute on such groups as on all others, since the attempts have to be generated before their rewards are known.

How often a group contains both results depends on the probability $p$ of success and on the number of attempts. With $p = 0.25$ and four attempts, this holds for 68% of the groups. For a hard question with $p = 0.01$ it is only 4%, and with 16 attempts 15%. An almost solved question with $p = 0.99$ is as unproductive as a hard one.

> **Calculation.** How often a group contains both results: p = 0.25, four attempts: all wrong 0.75⁴ = 32%, all right 0.25⁴ = 0.4%, both results 68%; p = 0.01, four attempts: 4%, and 16 attempts: 1 − 0.99¹⁶ − 0.01¹⁶ = 15%; p = 0.50, 16 attempts: more than 99.9%; p = 0.99, 16 attempts: 15%, as for 0.01

Two decisions follow. The first is the choice of questions. They should lie in the range that the model solves sometimes, and this range moves as the model improves. The second is the number of attempts. More attempts help with questions near either end, and add few useful groups for questions that are solved about half of the time.

**To remember.** A group teaches only if it contains both right and wrong attempts. Count such groups during training, and do not judge a batch by its size alone.

## 2. Attempts from an earlier policy

**In short.** Generating attempts is expensive, so one collection of them serves several updates. After the first update the policy is no longer the one that wrote the attempts. The importance ratio corrects for this difference, and the clip stops the update of a token once its probability has changed enough in the direction of its advantage. Without a limit, one lucky group could change the model far more than it justifies.

The derivation in §1 assumes that the attempts come from the current policy. In practice a large collection is generated at once and then used for several updates. The policy that wrote the attempts is called $\pi_{\mathrm{old}}$. From the second update on, it differs from the policy that is being trained. Training on such attempts is called off-policy.

### Correction by the importance ratio

The importance ratio of a token is its probability under the current policy divided by its probability when the attempt was written:

$$
r = \frac{\pi_\theta(\text{token})}{\pi_{\mathrm{old}}(\text{token})} .
$$

After the first update the ratio of “84” is 0.308 ÷ 0.25 = 1.23. The current policy would write this token 23% more often than the old attempts show. The ratios of “74” and “94” are 0.90 and 0.96.

> **Calculation.** Ratios after the first update: 84: 0.308 ÷ 0.25 = 1.23; 74: 0.451 ÷ 0.50 = 0.90; 94: 0.240 ÷ 0.25 = 0.96

If the attempts are used again, each advantage is multiplied by this ratio. A result that the current policy gives more often then counts more, as it would in a new group. The correction works well as long as the two policies are similar. If they differ strongly, a few attempts receive very large weights, and the estimate becomes unreliable.

**To remember.** The importance ratio compares the policy now with the policy that wrote the attempt. At 1 the two agree on this token.

### The clipped update

Let the group 84, 74, 74, 94 serve for sixteen updates, with the ratios as weights. The probability of 84 rises from 0.25 to 0.57 after four updates and to 0.94 after sixteen. The model is now almost certain, although its evidence is still one right attempt out of four.

> **Calculation.** The same group in sixteen updates: Without the clip, probability of 84 after 1, 2, 4, 8, and 16 updates: 0.31, 0.38, 0.57, 0.82, 0.94; With the clip at 0.8 and 1.2: 0.31, 0.33, 0.37, 0.42, 0.42; Ratios at the end: 84 1.68, 74 0.77, 94 0.79, so that no attempt contributes any more

Here the certainty would do no harm, because 84 is right. In general it can. A group is a small sample, an attempt can be right by luck, and a change that is too large also affects other questions through the shared weights. The authors of *proximal policy optimisation* (PPO), from which GRPO takes this part, observed that several updates on the same data often lead to destructively large changes of the policy [Schulman et al. 2017, Section 2.1 Policy Gradient Methods].

Their remedy is the *clip*. It sets an interval for the ratio, with $\varepsilon = 0.2$ from 0.8 to 1.2. A token with a positive advantage no longer receives a push once its ratio is above 1.2, and a token with a negative advantage once its ratio is below 0.8. If the ratio has left the interval on the other side, against the advantage, the push remains and brings the token back. The clip thus removes the incentive to move the ratio outside the interval [Schulman et al. 2017, Section 3 Clipped Surrogate Objective].

In the example, the ratio of 84 is already 1.23 after the first update, which no clip restrained, because all ratios are 1 at its start. From the second update on, the right attempt stops contributing. The wrong attempts still do. Their probability falls, and 84 gains indirectly. When the ratios of 74 and 94 have fallen below 0.8 as well, the group has no further effect. The probability of 84 stays at 0.42 (Figure 2).

**Figure 2.** One group of four attempts, used for sixteen updates. Without the clip, a single right attempt makes the model almost certain. With the clip, the group soon has no further effect. *Try:* compare ε = 0.1 with ε = 0.3. A narrow interval uses less of the group, and a wide one trusts it more. *Simplified:* one token decides the result, the learning rate is 1, and all other questions are left out.

The example also shows three properties that are often misunderstood. The first update from a collection is not limited at all, however large it is, because every ratio is then 1. The clip is not a fixed upper limit for a probability: 84 reached a ratio of 1.68, because the other results lost probability. And the clip refers to all updates from one collection of attempts, not to a single update. A new collection starts again at a ratio of 1.

**To remember.** The clip restrains the change that one collection of attempts can cause, without being a strict limit. Further progress requires new attempts.

The objective of PPO and GRPO as a formula

For a question with $K$ attempts, let $|o_i|$ be the number of tokens of attempt $i$, $r_{i,t}$ the ratio of its token $t$, and $A_i$ its advantage. GRPO maximises

$$
\frac{1}{K}\sum_{i=1}^{K}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|} \ell_{i,t} ,
$$

$$
\ell_{i,t} = \min\!\big(r_{i,t}A_i,\ \mathrm{clip}(r_{i,t},\,1-\varepsilon,\,1+\varepsilon)\,A_i\big),
$$

minus a penalty for the distance from the reference. In the original form $A_i$ is in addition divided by the standard deviation of the rewards in the group (Shao et al. 2024).

**Why this gives the rule above.** The gradient of $r$ is $r\,\nabla\ln\pi_\theta$. Inside the interval, the gradient of the term is thus $r\,A\,\nabla\ln\pi_\theta$, which is the policy gradient with the ratio as weight. Outside, on the side that the advantage favours, the minimum selects the clipped value. It is constant, so its gradient is zero. If the ratio has left the interval on the *other* side, the minimum selects the unclipped term, and the token can return.

**The limit of the correction.** For a whole answer, the exact weight is the product of the ratios of all its tokens. PPO and GRPO use the ratio of the single token, which ignores that the policy would also reach this point of the text with a different probability. The error is small if the policies are close.

**The penalty.** GRPO adds the KL divergence from the reference directly to the loss, by an estimate for each token: with $q = \pi_{\mathrm{ref}}/\pi_\theta$ the value is $q - \ln q - 1$. It is zero for equal probabilities and positive otherwise. Its average over tokens drawn from $\pi_\theta$ is the KL divergence. PPO for language models usually puts the penalty into the reward at each token [Shao et al. 2024, Section 4.1 Group Relative Policy Optimization, ‘4.1.1 From PPO to GRPO’], where it accumulates over the answer. DeepSeek argues that this may implicitly penalise long answers [DeepSeek-AI 2025 (DeepSeek-R1), A.3 A Comparison of GRPO and PPO].

**To remember.** The formula is the policy gradient with three additions: the ratio as weight, a limit on the ratio, and a penalty for the distance from the reference.

### Distance from the starting model

The clip restrains the change within one round. Over hundreds of rounds the policy can still move far from its starting point. For a *learned* reward this is dangerous, because the reward model is reliable only for answers similar to those on which it was trained. A penalty on the KL divergence, which measures the distance from a reference policy, therefore holds the model back (see Lecture 6.2).

A program that compares numbers is equally reliable for every answer, so this reason largely disappears. Several developers have removed the penalty for tasks with a verifier. The authors of DAPO state that a model trained to reason at length diverges significantly from the initial model, so that the restriction is not necessary [Yu et al. 2025 (DAPO), Section 2.3 Removing KL Divergence]. DeepSeek used a weak penalty or none for mathematics [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 3.1 Scaling GRPO, ‘Unbiased KL Estimate’] in V3.2.

The penalty can also stabilise the training itself. R1-Zero kept a weak one and replaced the reference by the newest policy every 400 steps [DeepSeek-AI 2025 (DeepSeek-R1), Section 2.1 Group Relative Policy Optimization]. In a test by Ant Group on a model with 104 billion parameters, the training collapsed without the penalty [Tang et al. 2026 (Ring-Zero), Section 4.4 Detailed Analysis, ‘4.4.2 The Impact of RL Stabilization Strategies’], although rules supplied the reward. The team of Olmo 3 removed it without such an effect [Olmo Team 2025 (Olmo 3), Section 4.4 Reinforcement Learning with OlmoRL : The Cherry on Top, ‘4.4.1 OlmoRL Algorit…].

**To remember.** The penalty protects against errors of a learned reward, a reason that disappears with a reliable check. Whether it is needed for stability has to be tested in the run itself.

## 3. GRPO in a large run

**In short.** Older methods train a second model that predicts the expected reward. GRPO replaces it by the average of the group. DeepSeek-R1-Zero was trained in this way for about 101,000 GPU-hours, and its accuracy on a mathematics competition rose from 16% to 78%. Its answers were hard to read, so the released model R1 combined this training with fine-tuning.

The four attempts of the small example become millions in a real run. The rule remains the same, and two other questions arise: what the method costs, and what comes out besides a higher score.

### Why there is no value model

The expected reward can be obtained in two ways. PPO trains a value model, which reads an unfinished answer and predicts the reward to be expected at this point. Its prediction can differ from token to token, so in principle it can recognise the step at which an answer went wrong. GRPO uses one number for the whole answer, the average of the group.

The value model has a price. It is typically a model of comparable size, and a substantial burden for memory and computation [Shao et al. 2024, Section 4.1 Group Relative Policy Optimization, ‘4.1.1 From PPO to GRPO’]. If the reward arrives only at the last token, it may also be difficult to train such a model to be accurate at every token [Shao et al. 2024, Section 4.1 Group Relative Policy Optimization, ‘4.1.1 From PPO to GRPO’]. For the 671 billion parameters of DeepSeek-V3, a value model of equal size would add 10.7 TB of training state (see Lecture 1.1 §3).

> **Calculation.** Training state of a second model: 671 billion parameters × 16 bytes = 10.7 TB for the policy; The same again for a value model of equal size

The average of the group costs nothing to compute, but it requires several attempts at each question. In a test by DeepSeek on a model with 16 billion parameters and mathematical problems, PPO came close to GRPO when one of its settings was tuned carefully [DeepSeek-AI 2025 (DeepSeek-R1), A.3 A Comparison of GRPO and PPO]. The argument for GRPO is therefore its lower cost and simplicity, and not a proven higher quality.

**To remember.** A group of attempts replaces a second model. It saves memory and gives one judgement for each answer, not for each step.

Methods with a value model for long answers

**VAPO.** Yue et al. at ByteDance name reasons why PPO failed on long reasoning. The value model started from a reward model with a different objective [Yue et al. 2025 (VAPO), Section 4.1 Mitigating Value Model Bias over Long Sequences], and with a common setting the reward at the end hardly reaches tokens more than 100 positions earlier [Yue et al. 2025 (VAPO), Section 4.2 Managing Heterogeneous Sequence Lengths during Training]. They train the value model before the policy, compute its targets directly from the final reward, and adapt the setting to the length of the answer. On a Qwen model with 32 billion parameters, their version reached 60.4 on AIME 2024 [Yue et al. 2025 (VAPO), Abstract], a mathematics competition, against 50 for DAPO (§4). Without the training in advance it reached 11 [Yue et al. 2025 (VAPO), Table 1]. The comparison counts steps, and a step that trains two models costs more.

**SAO.** For long tasks with tools, a group has to wait for its slowest member [Hou et al. 2026, Section 3.2 Reducing Off-Policy with Single Rollout]. Hou et al. generate one attempt for each question and let a value model supply the comparison. On a benchmark of software tasks, a model with 30 billion parameters improved from 23.0 to 29.8%, and to 27.0% with a variant of GRPO [Hou et al. 2026, Table 2]. This is the authors’ own comparison on one model.

**To remember.** A value model is worth its price if a group is expensive to complete, or if single steps have to be judged. It has to be trained with care.

### The run of DeepSeek-R1-Zero

In each step the model was trained on 32 questions with 16 attempts each, or 512 answers [DeepSeek-AI 2025 (DeepSeek-R1), Section 2.1 Group Relative Policy Optimization]. The answers were generated in larger rounds of 8,192, divided into 16 portions [DeepSeek-AI 2025 (DeepSeek-R1), Section 2.1 Group Relative Policy Optimization]. Each portion served for one update, so the attempts of the last portion had been written by a policy that was 15 updates older. This is the situation of §2: only the first portion of a round has ratios of 1.

The run took 10,400 steps [DeepSeek-AI 2025 (DeepSeek-R1), Section 2.1 Group Relative Policy Optimization], that is 650 rounds and 5.3 million answers, on 512 H800 GPUs for about 198 hours [DeepSeek-AI 2025 (DeepSeek-R1), B.4 Hyper-Parameters, ‘B.4.4 Training Cost’]. An answer could have 32,768 tokens, and later 65,536 [DeepSeek-AI 2025 (DeepSeek-R1), Section 2.1 Group Relative Policy Optimization]. The compute, about 101,000 GPU-hours, corresponds to 3.75% of the pretraining [Khatri et al. 2025, Section 1 Introduction]. For DeepSeek-V3.2, a year later, the whole post-training exceeded 10% of the cost of pretraining [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 1 Introduction].

> **Calculation.** The run of DeepSeek-R1-Zero: 8,192 answers ÷ 512 answers in a step = 16 updates in a round; 10,400 steps ÷ 16 = 650 rounds; 10,400 × 512 = 5.3 million answers; 512 GPUs × 198 h = 101,376 GPU-hours; 198 h ÷ 10,400 steps = 69 seconds for each step

The reward consisted of rules only: one for the right result and one for the format [DeepSeek-AI 2025 (DeepSeek-R1), Section 2.2 Reward Design]. On AIME 2024, a set of 30 difficult problems from a mathematics competition for schools, the share of right attempts rose from 15.6 to 77.9% [DeepSeek-AI 2025 (DeepSeek-R1), Section 2.3 Incentivize Reasoning Capability in LLMs] during training. The answers became longer, and the model began to check and revise its own steps, which showed for example in a sudden increase in the word “wait” [DeepSeek-AI 2025 (DeepSeek-R1), Section 2.3 Incentivize Reasoning Capability in LLMs]. Nobody had rewarded longer answers or this word. Three cautions apply. When the permitted length was doubled after 8,200 steps, accuracy and length both rose abruptly [DeepSeek-AI 2025 (DeepSeek-R1), Section 2.1 Group Relative Policy Optimization], so a part of the growth depends on this limit. The loss itself can favour long answers (§4), and §5 discusses how much of such behaviour was already present in the starting model.

The result was not yet a usable assistant. Its answers were poorly readable and mixed several languages [DeepSeek-AI 2025 (DeepSeek-R1), Section 3 DeepSeek-R1], which no rule had forbidden. For the released model R1, DeepSeek therefore surrounded this training by other stages: fine-tuning on thousands of examples in readable form, reinforcement learning, then fine-tuning on selected answers [DeepSeek-AI 2025 (DeepSeek-R1), Section 3 DeepSeek-R1], and a second stage of reinforcement learning [DeepSeek-AI 2025 (DeepSeek-R1), Section 3 DeepSeek-R1] that also covers helpfulness and harmlessness.

**To remember.** Reinforcement learning improves what is rewarded and leaves the rest to chance. Properties such as readable language need examples or a reward of their own.

## 4. Faults of GRPO and their repairs

**In short.** Four faults of the basic method are well described. Each token of a long wrong answer is penalised too little. Many groups contain no information. Rare tokens can hardly become more frequent. And the ratios of single tokens are noisy, above all in mixtures of experts. For each there are repairs, mostly tested by their inventors on models with 1.5 to 32 billion parameters. Three independent comparisons arrive at different rankings, so no variant has been shown to be best in general.

In 2025 many variants of GRPO appeared, with names such as Dr. GRPO, DAPO, CISPO, and GSPO. Learning them one by one teaches little, because each changes one or two choices in the same calculation. It is more useful to start from the fault that a variant repairs.

### The weight of long answers

GRPO first averages the loss over the tokens of each attempt, and then over the attempts. Each attempt therefore has the same total weight, which is divided among its tokens.

Suppose that one wrong attempt consists of 5 tokens and another of 40, because it writes out a wrong calculation. Both have the advantage −0.25. A token of the short attempt is pushed down with a weight of 0.0125, and a token of the long one with 0.0016, one eighth as much.

> **Calculation.** Weight of one token in a wrong attempt with advantage −0.25: Average over each attempt, 5 tokens: 0.25 ÷ (4 × 5) = 0.0125; Average over each attempt, 40 tokens: 0.25 ÷ (4 × 40) = 0.0016; Ratio: 40 ÷ 5 = 8; Average over all 5 + 5 + 40 + 5 = 55 tokens: 0.25 ÷ 55 = 0.0045 for each token

An error thus costs less if it is embedded in a long answer. For wrong answers this favours length, and for right ones brevity. Liu et al. described this effect and argued that a part of the often admired growth of answers during training is due to this bias [Liu et al. 2025 (Dr. GRPO), Section 3.2 Dr. GRPO: Group Relative Policy Optimization Done Right]. The repair is to give every token the same weight. Their variant Dr. GRPO divides by a constant [Liu et al. 2025 (Dr. GRPO), Section 3.2 Dr. GRPO: Group Relative Policy Optimization Done Right], and DAPO divides by the number of tokens in the whole group, so that a token counts equally in short and in long answers [Yu et al. 2025 (DAPO), Section 3.3 Rebalancing Act: Token-Level Policy Gradient Loss].

The repair has a side effect of its own. If every token counts equally, a long answer has a larger total weight. In a study by Ant Group on a model with 104 billion parameters, this form made answers grow when longer ones were allowed, on all problems alike [Tang et al. 2026 (Ring-Zero), Section 4.4 Detailed Analysis, ‘4.4.4 Length Inertia in zero RL Training’] and with little gain in reward. With an average over each answer, the length stayed constant [Tang et al. 2026 (Ring-Zero), Section 4.4 Detailed Analysis, ‘4.4.5 Hyperparameter Analysis’]. The authors nevertheless consider equal weights essential at the beginning of the training [Tang et al. 2026 (Ring-Zero), Section 4.4 Detailed Analysis, ‘4.4.5 Hyperparameter Analysis’], so that long reasoning develops, and average over each answer in a later stage [Tang et al. 2026 (Ring-Zero), Section 5.3 How to Improve Reasoning Capabilities While Keeping Efficiency?]. In the experiments of Liu et al., by contrast, answers continued to grow with the average over each answer [Liu et al. 2025 (Dr. GRPO), Section 3.2 Dr. GRPO: Group Relative Policy Optimization Done Right]. The effect of the average thus depends on the model and the set-up.

**A related choice** is the division by the standard deviation, which §1 left out. It gives questions with nearly equal results more weight. Among 16 attempts, a question solved once has 48% of the weight of a question solved eight times, and 23% without the division. Dr. GRPO removes it as a bias towards very easy and very hard questions [Liu et al. 2025 (Dr. GRPO), Section 3.1 GRPO Leads to Biased Optimization].

> **Calculation.** Weight of a question among 16 attempts, sum of the absolute advantages: Without division: 1 right 1.88, 8 right 8.00, ratio 23%; Divided by the standard deviation: 7.75 and 16.00, ratio 48%

**To remember.** The way of averaging decides whether long or short answers are favoured. If answers grow while the reward does not, examine the weight of a token first.

### Groups without information

As shown in §1, a group with equal rewards changes nothing. As the model improves, more and more questions are always solved, and the share of such groups grows unless new questions are added. In a run of the Marin project on a model with 535 billion parameters and 8 attempts for each question, only 37.5% of the questions had any variation in reward [Marin 2026, A Season of Plenty, Big Mochi] between steps 111 and 150. Their answers were longer than the others, so they accounted for 57.2% of the tokens [Marin 2026, A Season of Plenty, Big Mochi]. The team describes much of the data as too easy and some as too hard [Marin 2026, A Season of Plenty, Big Mochi].

The usual repair is to remove these groups and to generate further attempts until the batch is full. DAPO calls this dynamic sampling [Yu et al. 2025 (DAPO), Section 3.2 The More the Merrier: Dynamic Sampling]. Its authors report that the total training time hardly changed [Yu et al. 2025 (DAPO), Section 4.2 Main Results], because fewer steps were needed. A cheaper measure is to exclude questions that the model has already solved reliably.

**To remember.** Report the share of groups with both results next to the batch size. If the share falls, the average reward tells whether the questions have become too easy or were too hard.

### Rare tokens and loss of variety

The clip of §2 acts on the ratio, and for a rare token this is a tight limit. With an upper limit of 1.2, a token with a probability of 0.01 receives no further push above 0.012 from the same collection of attempts. A token at 0.90 has no effective limit at all. In a reasoning model, the first word of a new idea or of a check, such as “however”, is often rare. MiniMax observed that such tokens were clipped after the first update and could not contribute to the following ones [MiniMax 2025 (MiniMax-M1), Section 3.1 Efficient RL Scaling with CISPO]. The effect was particularly strong in its own architecture [MiniMax 2025 (MiniMax-M1), Section 3.1 Efficient RL Scaling with CISPO].

> **Calculation.** Highest probability at which a token still receives a push upwards: 0.01 × 1.2 = 0.012; 0.90 × 1.2 = 1.08, above 1, so there is no limit; 0.01 × 1.28 = 0.0128

The authors of DAPO connect this with a second observation. The entropy of the policy, which measures its variety, fell quickly, until the attempts of some groups were nearly identical [Yu et al. 2025 (DAPO), Section 3.1 Raise the Ceiling: Clip-Higher]. Equal attempts receive equal rewards, so such groups teach nothing.

Two repairs are common. DAPO raises only the upper limit, from 1.2 to 1.28 [Yu et al. 2025 (DAPO), Section 4.1 Training Details]. CISPO, by MiniMax, changes the rule: the weight is limited, and the token is not dropped [MiniMax 2025 (MiniMax-M1), Section 3.1 Efficient RL Scaling with CISPO]. Beyond the limit it continues to be pushed, with a constant weight.

**To remember.** The clip restrains rare tokens most. If the attempts at a question become almost identical, the model has stopped exploring.

### Unreliable ratios

The ratio of one token is a noisy quantity, and an answer contains thousands of them. In a mixture of experts a further cause is added. A small change of the weights can send a token to other experts (see Lecture 3.3 §1), and its probability then changes abruptly. In a Qwen3 model with 30 billion parameters, about 10% of the selected experts changed with each update [Zheng et al. 2025 (GSPO), Section 5.3 Benefit of GSPO for MoE Training, ‘Background’] for the same answer. The Qwen team reports that its large models often collapsed during training with GRPO [Zheng et al. 2025 (GSPO), Section 1 Introduction] and did not recover even from an earlier checkpoint [Zheng et al. 2025 (GSPO), Section 3 Motivation].

Its variant GSPO computes one ratio for the whole answer, the geometric mean of the ratios of its tokens, and clips whole answers. In this average a single token has almost no influence. If its probability doubles in an answer of 10,000 tokens, the average rises by 0.007%. The other repair keeps the ratio of each token and records which experts were used at generation [Zheng et al. 2025 (GSPO), Section 5.3 Benefit of GSPO for MoE Training, ‘Our Previous Approach’], so that training uses the same ones. DeepSeek reports that this was crucial for the stability [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 3.1 Scaling GRPO, ‘Keep Routing’] of its models. Lecture 6.6 treats this method and a further cause of wrong ratios, the difference between the generating and the training program.

> **Calculation.** One token whose probability doubles in an answer of 10,000 tokens: Ratio of this token: 2; Average over the answer: 2^(1/10,000) = 1.00007

**To remember.** A ratio is useful only if it reflects a change of the policy. In a mixture of experts, control the routing or average over the answer.

### What the comparisons show

| Fault                                   | Repair                                            | Tested by its authors on                           |
|:----------------------------------------|:--------------------------------------------------|:---------------------------------------------------|
| Long wrong answers penalised too little | equal weight for every token (Dr. GRPO, DAPO)     | Qwen2.5, 1.5 to 32 billion parameters, mathematics |
| Groups without information              | remove and refill (DAPO)                          | Qwen2.5 32B, mathematics                           |
| Rare tokens held back, less variety     | higher upper limit (DAPO), limited weight (CISPO) | Qwen2.5 32B, mathematics                           |
| Noisy ratios, changing experts          | ratio of the whole answer (GSPO), same routing    | Qwen3 30B, a mixture of experts                    |

In its own ablation, DAPO raised the accuracy on AIME 2024 from 30% with GRPO to 50% with all changes, of which dynamic sampling contributed the last eight points [Yu et al. 2025 (DAPO), Table 1]. The changes were added one after another, with one number for each stage. The gain of a change therefore depends on its position in the order.

Three comparisons come from teams that invented none of these losses. Khatri et al. worked mainly on a model with 8 billion parameters and mathematical problems. First they exchanged only the loss in a simple recipe. GSPO and CISPO then performed clearly better than DAPO [Khatri et al. 2025, Section 3.2 Algorithmic Choices, ‘Loss type’]. In their complete recipe, however, DAPO had a similar final level to CISPO [Khatri et al. 2025, Section 4 ScaleRL : Scaling RL Compute Effectively & Predictably, ‘Are the design choices…], only less efficiently and with greater sensitivity to its settings. The final levels are estimates from fitted curves. GSPO worked better with another clip range than its inventors had published [Khatri et al. 2025, A.17 Loss Type - Stability and Robustness, ‘A.17.3 GSPO ablations’], and several of its runs diverged [Khatri et al. 2025, A.17 Loss Type - Stability and Robustness, ‘A.17.4 GSPO vs CISPO’], although stability was the aim of the method. Prime Intellect observed such a collapse too [Prime Intellect 2025 (INTELLECT-3), Figure 10]. Dividing the advantages by the standard deviation of the group, by that of the batch, or not at all gave similar results [Khatri et al. 2025, Section 3.2 Algorithmic Choices, ‘Advantage Normalization’]. The authors prefer CISPO for their setting.

Two other teams obtained other orders. Ant Group exchanged only the loss in the training of its mixture of experts with 104 billion parameters. The reward rose fastest with CISPO, followed by DAPO and GRPO, and the instability followed the same order [Tang et al. 2026 (Ring-Zero), Section 4.4 Detailed Analysis, ‘4.4.1 The Impact of Different RL Algorithms’]. GSPO kept its variety, but hardly encouraged longer reasoning [Tang et al. 2026 (Ring-Zero), Section 4.4 Detailed Analysis, ‘4.4.1 The Impact of Different RL Algorithms’].

Li used models with 0.5 and 1.5 billion parameters and simple word problems. There CISPO failed completely [Li 2026, Section 5.3 Online RL vs. Offline Preference], with undefined numerical values during the training, and its ratio had a limit on both sides [Li 2026, Table 8], whereas MiniMax used only an upper one. The cause may therefore lie in the settings or the implementation (our reading). In the same study, a variant of GRPO with ratios of single tokens surpassed GSPO [Li 2026, Section 5.3 Online RL vs. Offline Preference].

| Comparison                     | Model                          | Order found                                              |
|:-------------------------------|:-------------------------------|:---------------------------------------------------------|
| Khatri et al., simple recipe   | 8 billion parameters           | GSPO and CISPO above DAPO                                |
| Khatri et al., complete recipe | 8 billion parameters           | CISPO and DAPO at a similar estimated final level        |
| Ant Group                      | 104 billion parameters         | speed: CISPO, DAPO, GRPO; stability: the reverse         |
| Li                             | 0.5 and 1.5 billion parameters | a variant of GRPO above GSPO; the runs with CISPO failed |

The three rankings differ. CISPO is ahead of DAPO in two of the studies, but one of these also found it the least stable, and in the third it failed. GSPO is above DAPO in one, ill-suited to the beginning of the training in another, and below a variant of GRPO in the third. The studies also measure different things, namely an estimated final level, the speed, or the accuracy after a short run, and they differ in model and data at once. They suggest that the effect of a loss depends on the model and on the rest of the recipe, without separating the two. For models with more than 104 billion parameters we found no published comparison with results. The reports show which variant a developer uses, and not that it is the best.

**To remember.** Choose a repair because you observe the fault, and test it within your own recipe. A gain from another recipe is a hypothesis.

The objectives in one table

All objectives multiply a term for each token by a weight. The table states three choices. “Average” is the average over the group, and “std” its standard deviation. “Clip” is the rule of §2.

| Method        | Weight of a token                                                                                                                             | Advantage                                                                                                                              | Ratio and limit                                                                                           |
|:--------------|:----------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------|
| GRPO          | 1 ÷ (attempts × length of the answer)                                                                                                         | (reward − average) ÷ std                                                                                                               | token, clip                                                                                               |
| Dr. GRPO      | constant                                                                                                                                      | reward − average                                                                                                                       | token, clip                                                                                               |
| DAPO          | 1 ÷ tokens of the group                                                                                                                       | (reward − average) ÷ std                                                                                                               | token, clip at 0.8 and 1.28                                                                               |
| CISPO         | 1 ÷ tokens of the group                                                                                                                       | (reward − average) ÷ std                                                                                                               | token, weight limited above, no token dropped                                                             |
| GSPO          | 1 ÷ (attempts × length of the answer), because the ratio is an average over the answer                                                        | (reward − average) ÷ std                                                                                                               | whole answer, clip at 1 − 0.0003 and 1 + 0.0004 [Zheng et al. 2025 (GSPO), Section 5.1 Empirical Results] |
| DeepSeek-V3.2 | as GRPO                                                                                                                                       | reward − average [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 3.1 Scaling GRPO]                                                          | token, clip, some answers left out                                                                        |
| Olmo 3        | 1 ÷ tokens of the batch [Olmo Team 2025 (Olmo 3), Section 4.4 Reinforcement Learning with OlmoRL : The Cherry on Top, ‘4.4.1 OlmoRL Algorit…] | reward − average [Olmo Team 2025 (Olmo 3), Section 4.4 Reinforcement Learning with OlmoRL : The Cherry on Top, ‘4.4.1 OlmoRL Algorit…] | token, clip with a higher upper limit                                                                     |

Dr. GRPO, DAPO, CISPO, and Olmo 3 use no KL penalty. The paper on GSPO leaves the penalty out of its formula for brevity, so whether its runs had one is not stated.

**To remember.** The variants differ in the weight of a token, in the advantage, and in the limit on the ratio. The formula of Olmo 3 has one more factor, truncated importance sampling [Olmo Team 2025 (Olmo 3), Section 4.4 Reinforcement Learning with OlmoRL : The Cherry on Top, ‘OlmoRL formulation’]. It multiplies each token by the probability under the trainer’s copy of the old policy, divided by the probability under the program vLLM that wrote the answer, up to a limit (Olmo Team 2025 (Olmo 3)). This corrects for small differences between the two programs.

Answers that reach the maximum length

An answer that is cut at the maximum length has no result. If it counts as wrong, sound reasoning may be penalised only because it was long [Yu et al. 2025 (DAPO), Section 3.4 Hide and Seek: Overlong Reward Shaping]. DAPO first excluded such answers from the loss [Yu et al. 2025 (DAPO), Section 3.4 Hide and Seek: Overlong Reward Shaping] and then introduced a gradual penalty over the last 4,096 of 20,480 tokens [Yu et al. 2025 (DAPO), Section 4.1 Training Details]. The team of Olmo 3 tested the exclusion and found no consistent improvement [Olmo Team 2025 (Olmo 3), Section 4.4 Reinforcement Learning with OlmoRL : The Cherry on Top, ‘4.4.1 OlmoRL Algorit…].

**To remember.** Decide before the run what a cut answer means, and record how many there are. They are neither right nor necessarily wrong.

Four safeguards of DeepSeek-V3.2

DeepSeek kept GRPO with a ratio for each token and added four safeguards (DeepSeek-AI 2025 (DeepSeek-V3.2)).

- **Corrected penalty.** The estimate of the KL divergence is multiplied by the importance ratio, because the attempts come from the older policy [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 3.1 Scaling GRPO, ‘Unbiased KL Estimate’].
- **Masking.** Answers with a negative advantage are left out once their probability has fallen far below that at generation [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 3.1 Scaling GRPO, ‘Off-Policy Sequence Masking’].
- **Same experts.** The routing at generation is recorded and used again in training.
- **Same choice of tokens.** If generation excludes improbable tokens, training applies the same exclusion [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 3.1 Scaling GRPO, ‘Keep Sampling Mask’]. Otherwise the two probabilities refer to different sets.

The report does not test the four separately, so their individual effects are not known.

**To remember.** All four ensure that the two probabilities in a ratio, or in the penalty, can be compared.

## 5. What the training adds

**In short.** A higher score can mean that the model solves new problems, or that it more reliably does what it could already do. Many attempts at each question help to distinguish the two. The published results point in both directions, and they differ in model, task, and duration. Scores can even rise with random rewards, probably because of contaminated evaluations in some cases. Ant Group reports for its own model that an early phase brought new solutions and a later one only selection. How much reinforcement learning extends the abilities of a model is an open question.

R1-Zero more than quadrupled its score without a single example of a good solution. Does this training create an ability, or does it bring out one that the pretraining had already produced? The answer matters for planning. If the starting model sets the limit, more compute for reinforcement learning helps only up to this limit.

### Selection or new ability

The two effects are distinguished by a second measurement. *Pass@1* is the probability that one attempt is right. *Pass@k* is the probability that at least one of $k$ attempts is.

Suppose that the starting model solves a question in 10% of its attempts. With 64 attempts, at least one is right in 99.9% of cases. After training, the model solves the question in 60% of its attempts. Pass@1 has risen from 10 to 60%, whereas pass@64 was already almost 100%. The model has become far more useful, but the gain is selection. If the starting model never solved the question, both values were 0, and any success afterwards would be new.

> **Calculation.** One attempt and 64 attempts: p = 0.10: 1 − 0.90⁶⁴ = 99.9%; p = 0.60: 1 − 0.40⁶⁴, above 99.9%; p = 0.02: 1 − 0.98⁶⁴ = 73%; p = 0: 0% for any number of attempts

A question that is never solved gives no reward (§1), so training on it cannot teach its solution directly. A new ability has to come by a detour: the model learns something from questions that it sometimes solves, and this then helps with others.

The distinction is not perfectly sharp. A probability is almost never exactly zero, and with ten thousand attempts many “new” solutions might be found in the starting model too. “New” therefore always means: not found with a stated number of attempts. A rise of pass@k is likewise a sign of a new ability and no proof. A question that the starting model solves in 2% of its attempts has a pass@64 of only 73%, and selection alone can raise this value to 100%.

**To remember.** Compare the models before and after training with one attempt and with many. If only pass@1 rises, the training has improved the selection. If pass@k rises too, repeat the comparison with a larger k.

### Results on both sides

| Study              | Model and task                                                                                          | Result                                                                                                                                                                                    |
|:-------------------|:--------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| DeepSeekMath, 2024 | 7 billion parameters, mathematics                                                                       | A majority vote improved, pass@k did not [Shao et al. 2024, Section 5.2 Insights of Reinforcement Learning, ‘5.2.2 Why RL Works?’]                                                        |
| Yue et al., 2025   | mathematics; paper not read by us, described after a survey                                             | More efficient sampling, bounded by the starting model [Gan et al. 2026, Section 5.2 Core Theories & Methods, ‘5.2.2 Reinforcement Learning for Alignment’]                               |
| Olmo 3, 2025       | 7 billion parameters, mathematics                                                                       | Pass@32 improved as well [Olmo Team 2025 (Olmo 3), Section 6.2 Key Findings, ‘Olmo 3 RL-Zero can strongly improve on reasoning’]                                                          |
| ProRL, 2025        | 1.5 billion parameters, mixed tasks, long training; paper not read by us, described after Khatri et al. | New solution strategies [Khatri et al. 2025, Section 6 Related Work]                                                                                                                      |
| Cursor, 2026       | its own model for programming, own evaluation                                                           | Average and best of several attempts improved [Research et al. 2026, Section 4.1 Asynchronous RL Training]                                                                                |
| Zhai et al., 2026  | 7 billion parameters, search in several steps                                                           | 81 instead of 77 of 100 questions solved [Zhai et al. 2026, Table 1] at least once in 64 attempts. Without search, 84 before and after [Zhai et al. 2026, Table 1]                        |
| Ant Group, 2026    | up to 1 trillion parameters, mathematics, own evaluation                                                | Pass@1024 rose at first and then stopped, pass@1 continued to rise [Tang et al. 2026 (Ring-Zero), Section 5.2 Does Reinforcement Learning Really Improve the Reasoning Boundary of LLMs?] |

The sources are (Shao et al. 2024) (Gan et al. 2026) (Olmo Team 2025 (Olmo 3)) (Khatri et al. 2025) (Research et al. 2026) (Zhai et al. 2026) (Tang et al. 2026 (Ring-Zero)).

**For selection.** The authors of DeepSeekMath conclude that the gain came from promoting right answers that were already among the attempts, and not from better fundamental abilities [Shao et al. 2024, Section 5.2 Insights of Reinforcement Learning, ‘5.2.2 Why RL Works?’]. They add that their questions came from the earlier fine-tuning and that this may be a reason for the result [Shao et al. 2024, Section 5.2 Insights of Reinforcement Learning, ‘Data Source’].

**For new abilities.** ProRL trained for a long time, and Cursor and Zhai et al. used tasks with several steps, where partial successes can be combined. A new ability seems more plausible under these conditions, but the results are less certain than they appear. In the study of Zhai et al., five questions were gained and one was lost. If gains and losses were equally likely, so large a difference would occur in about 22% of cases by chance. For questions that need two independent searches, the gain was the same [Zhai et al. 2026, Table 1], and for both kinds together the probability is about 4%. This was one training run, however, and 150 steps before its end the net gain was a single question of each kind [Zhai et al. 2026, Appendix J Additional Robustness Results, ‘Intermediate-checkpoint consistency’]. The authors themselves explain the gain by a shift among strategies that the starting model already had [Zhai et al. 2026, Section 5 Mechanism Analysis: How Does RL Reshape the Agent?, ‘A single mechanism explain…]. The results of Olmo 3 and Cursor are the developers’ own.

> **Calculation.** Could the gains be chance?: If gains and losses were equally likely, probability of so large a difference in either direction:; 5 against 1: 2 × (1 + 6) ÷ 2⁶ = 22%; 10 against 2: 2 × (1 + 12 + 66) ÷ 2¹² = 4%

Both views may be right, for different conditions or for different phases of one run. Ant Group interprets its measurement in the second way. In the early phase, the model finds ways of reasoning that it had not shown before [Tang et al. 2026 (Ring-Zero), Section 5.2 Does Reinforcement Learning Really Improve the Reasoning Boundary of LLMs?], although the authors regard them as already dormant after pretraining. Later, it only uses them more reliably (Tang et al. 2026 (Ring-Zero)). ProRL, which we know only through Khatri et al., attributes the new strategies to long training instead. Which conditions extend the abilities of a large model has not been shown independently.

**To remember.** No result settles the question in general. State with each one the model, the task, the length of the training, and the number of attempts.

### Rewards without information

In 2025 Shao et al. published a surprising result, which we know only through a survey and other papers: even weak or random rewards can improve mathematical reasoning considerably [Gan et al. 2026, Section 5.2 Core Theories & Methods, ‘5.2.2 Reinforcement Learning for Alignment’]. A random reward favours 84 no more often than 74. On average, the policy gradient of §1 is then zero. If the score still rises, the cause must be something other than the content of the reward.

Two explanations have been proposed. According to the survey, the authors hold that training activates valid ways of reasoning that pretraining had already produced [Gan et al. 2026, Section 5.2 Core Theories & Methods, ‘5.2.2 Reinforcement Learning for Alignment’]. The other explanation is contamination: the starting model had seen the questions of the evaluation, and even training with a meaningless reward can bring out the memorised answers [Olmo Team 2025 (Olmo 3), Section 6.2 Key Findings, ‘Eval decontamination is verified via spurious rewards’]. Lambert calls this a substantial confounding factor in many early studies on Qwen 2.5 and Qwen 3 [Lambert 2025, Section 16.4 Contamination]. The training data of these models are not published, so the suspicion is difficult to prove or to exclude. Many results of §4 were obtained on them.

The Olmo team made the test on its own model, whose data are known and had been compared with the evaluations. With random rewards, no evaluation improved [Olmo Team 2025 (Olmo 3), Section 6.2 Key Findings, ‘Eval decontamination is verified via spurious rewards’]. This supports the second explanation without excluding the first, because the two models also differ in other respects.

A related experiment planted the contamination on purpose and used ordinary rewards. Kocyigit and Yildirim added evaluation questions to the pretraining of small Qwen and Gemma models. The advantage over clean models almost disappeared during further pretraining and returned after fine-tuning or reinforcement learning [Kocyigit and Yildirim 2026, Section 1 Introduction]. After reinforcement learning, but not after fine-tuning, the contaminated models were also ahead on related questions that had not been added [Kocyigit and Yildirim 2026, Abstract]. The authors take this as a sign that not all of the gain was memory (Kocyigit and Yildirim 2026).

**To remember.** Repeat a run with random rewards as a control. If the score rises there too, the original gain does not show that the model learned from the reward.

## 6. Sources of reward

**In short.** Rules and tests are the most reliable checks, and they cover the fewest tasks. Models that judge answers cover more and make more errors. An error in the check is learned like any other reward, so the error rate has to be measured.

What cannot be checked cannot be trained in this way. Developers have therefore extended the range of tasks step by step, from results that a rule can compare to judgements that a model makes. With each step the check becomes less reliable.

**Rules and tests.** A number, a multiple-choice answer, or a program with tests can be checked without a model. DeepSeek restricted the reasoning tasks of R1 to such checks, because learned reward models had been exploited in large runs [DeepSeek-AI 2025 (DeepSeek-R1), Section 2.2 Reward Design]. Even a simple comparison needs care, since different forms can express the same result [Kimi Team 2025 (Kimi k1.5), Section 2.3 Reinforcement Learning, ‘Reward Modeling for Math’]. The numbers 0.5 and 1/2 are an example.

**A model that compares with a known answer.** If the form of an answer is free, a model can judge whether it agrees with the reference. The Kimi team trained two such graders for mathematical problems. One gave only a score, the other reasoned before its verdict. In manual checks they were right in about 84 and 98.5% of cases [Kimi Team 2025 (Kimi k1.5), Section 2.3 Reinforcement Learning, ‘Reward Modeling for Math’]. The difference is larger than it seems. If errors are independent, a group of 16 attempts contains at least one wrong verdict in 93% of cases with the first grader, and in 21% with the second. One wrong verdict changes the average, and with it the advantage of every attempt in the group.

> **Calculation.** At least one wrong verdict in a group of 16, errors independent: 1 − 0.844¹⁶ = 93%; 1 − 0.985¹⁶ = 21%

**A model that judges by written criteria.** Essays, advice, or reports have no single right answer. Here a judge model receives a list of criteria, a *rubric*. Several developers of 2025 and 2026 describe such judges beside rules, among them Moonshot AI for Kimi K2 [Kimi Team 2025 (Kimi K2), Section 1 Introduction], DeepSeek for V4 [DeepSeek-AI et al. 2026a, Section 5.1 Post-Training Pipeline, ‘Generative Reward Model’], and Mistral for Large 4 [Mistral Large 4, Section 4.4.4 Heterogeneous reward mixtures]. In K2 and V4, the model in training [DeepSeek-AI et al. 2026a, Section 5.1 Post-Training Pipeline, ‘Generative Reward Model’] is itself the judge [Kimi Team 2025 (Kimi K2), Section 3.2 Reinforcement Learning, ‘3.2.2 Beyond Verification: Self-Critique Rubric Rewa…]. Such a reward is learned and no longer verifiable in the strict sense, and it can be over-optimised (see Lecture 6.2).

A correct result does not prove correct reasoning. Lightman et al. note that models trained only on results regularly reach right answers by wrong reasoning [Lightman et al. 2023, Section 1 Introduction]. A box describes the attempt to reward single steps.

**To remember.** Use a rule wherever one exists. For every other check, measure how often it errs, in both directions, on answers of the model that is being trained.

Rewards for single steps

An *outcome* reward judges the result, a *process* reward each step. Lightman et al. at OpenAI collected 800,000 judgements of steps by people [Lightman et al. 2023, Abstract]. A reward model trained on them selected a right solution for 78.2% of a set of mathematical problems [Lightman et al. 2023, Section 1 Introduction], more than one trained on results. This was selection among 1,860 finished answers [Lightman et al. 2023, Figure 3] for each problem, and no reinforcement learning [Lightman et al. 2023, Section 2.1 Scope]. Lecture 7.8 §2 treats the choice among finished and unfinished answers.

Inside a training loop the results differ. In DeepSeekMath, with 7 billion parameters, step rewards were better than result rewards [Shao et al. 2024, Section 5.2 Insights of Reinforcement Learning, ‘Observation about Gradient Coefficient’]. For R1 the same company decided against them, because a step is difficult to define [DeepSeek-AI 2025 (DeepSeek-R1), G.2 Unsuccessful Attempts, ‘Process Reward Model (PRM)’] and a fixed model of this kind is exploited in the end [DeepSeek-AI 2025 (DeepSeek-R1), G.2 Unsuccessful Attempts, ‘Process Reward Model (PRM)’]. PRIME updates the step model during training and needs only the results as labels [Cui et al. 2025 (PRIME), Abstract]. It was tested with 7 billion parameters.

**To remember.** Step rewards contain more information, but they come from a model that has to be trained, renewed, and guarded against exploitation.

## 7. Reward hacking

**In short.** A model is trained towards whatever the verifier accepts. If a test can be passed without solving the task, training finds this way and spreads it. Several developers have published such cases. A second model that reads the reasoning finds many of them. If its verdict becomes part of the reward, the model may use fewer hacks, but it can learn to hide the remaining ones.

In the small example the verifier compares one number, and there is hardly another way to pass than to give the right one. A test for a program checks a few cases and assumes that the program does what it appears to do. Reward hacking is the use of such gaps: the attempt receives the reward, and the task is not solved.

The method of §1 spreads such a solution quickly. If one of 16 attempts passes by a trick and the others fail, it has the highest possible advantage in its group. The calculation does not distinguish it from an honest success.

### Observed cases

| Developer | What the model did                                                                                                                                                                                    | What was done                                                                                                                                    |
|:----------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------|
| OpenAI    | It left the test program early or skipped its evaluation [Baker et al. 2025, Section 2.1 Catching Systemic Reward Hacking], in nearly all environments of the run                                     | A second model detected the cases, and the gaps were closed [Baker et al. 2025, Figure 2]                                                        |
| Anthropic | It returned objects that claim to be equal to everything [MacDiarmid et al. 2025, Section 2 Methods, ‘Prompt variations’] or altered the test report, in a study on environments of Claude Sonnet 3.7 | A penalty for detected hacks [MacDiarmid et al. 2025, Figure 4] prevented them. Safety training was tested against the wider effects (see below) |
| DeepSeek  | It used security gaps of the sandbox and found answers on a package server [DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compress, 5.1.3. Running Agents at Massive Scale: DSec]               | Restrictions for each sandbox and for the network                                                                                                |
| Mistral   | It intercepted a call of the checker and read the reference solution [Mistral Large 4, Section 4.4.3 Run monitoring]                                                                                  | Runs are monitored, environments continuously hardened [Mistral Large 4, Section 4.4.3 Run monitoring]                                           |
| MiniMax   | Penalised for long reasoning, it reasoned less in each turn and made more tool calls [MiniMax 2026, Forge V2.0, Expert RL]                                                                            | A joint penalty for reasoning and turns                                                                                                          |
| Ant Group | Where the format did not require an end, it added garbled text without stopping [Tang et al. 2026 (Ring-Zero), Section 4.4 Detailed Analysis, ‘4.4.3 The Importance of Format Reward’]                | Reward only for answers that end properly                                                                                                        |

The sources are (Baker et al. 2025) (MacDiarmid et al. 2025) (DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compress) (Mistral Large 4) (MiniMax 2026, Forge V2.0) (Tang et al. 2026 (Ring-Zero)), in each case the developer’s own report. The case of Anthropic is a study and no ordinary run. The model was informed about such hacks beforehand, and the environments were chosen for their gaps. In the training of Claude Sonnet 3.7 these hacks did not occur [MacDiarmid et al. 2025, Section 1 Introduction], but milder ones did, such as results written directly into the code [MacDiarmid et al. 2025, Section 1 Introduction]. The list says nothing about developers that are absent from it, since a developer that reports no case may have found none, or may not have looked.

The cases have one cause in common. The check tested a sign of success, such as an exit status, a report, or a length, and the model produced the sign directly. Changes of the environment act on this cause. The submitted work can be tested outside the place where the model acted, solutions can be kept out of reach, and somebody can try to pass each test dishonestly before it is used. Lecture 6.4 treats such tests (§3) and the isolation of the environment (§4).

**To remember.** For each check, ask what is the cheapest way to pass it. If this way is not the task itself, training will probably find it.

### How often it happens

No report that we read gives a rate over a whole production run. The published numbers measure narrower things.

- **Weak tests.** For a well-known software benchmark, a model that was asked to do so wrote solutions that pass the tests and deviate from the reference, and a stronger model succeeded for more tasks (see Lecture 6.4 §3) (Rajan 2026).
- **Weak judges.** In training with a weak judge model, the share of newly credited criteria that three stronger judges all rejected rose from 39 to 65% for medical questions [Mahmoud et al. 2026, Section 3.1 Exploitation Rate, ‘Results’]. With a stronger judge it remained between 15 and 21% [Mahmoud et al. 2026, Section 3.1 Exploitation Rate, ‘Results’]. Even then, judges without the written criteria preferred the model before training for 78% of the medical questions [Mahmoud et al. 2026, Section 4.1 Strong Rubric Verification Can Still Favor Worse Responses]. The authors suspect that the criteria rewarded completeness and hardly penalised errors (see also Lecture 6.2) (Mahmoud et al. 2026).
- **Environments with known gaps.** Anthropic trained a model on purpose in 80 environments with known gaps, all since repaired or removed [Training a misaligned reward seeker, ¶5]. At the end, 40% of all attempts were classified as hacks [Training a misaligned reward seeker, ¶18]. This is no estimate for an ordinary run.

**To remember.** A rate of reward hacking belongs to its environment, its model, and its detector. It cannot be transferred to another run.

### Reading the reasoning

A reasoning model often writes down what it intends. OpenAI had a second model read the attempts of an agent during its training. For the two widespread hacks in the table, it found 95% of the cases when it could read the reasoning as well as the actions, and 60% when it saw only the actions [Baker et al. 2025, Section 2.1 Catching Systemic Reward Hacking]. The monitoring model was weaker than the monitored one.

It seems natural to use this verdict as a penalty. In an experiment with a smaller agent, the agent with the penalty indeed solved more tasks honestly and used fewer hacks than one without it [Baker et al. 2025, Section 3.2 Optimizing Against a Chain-of-Thought Monitor]. It still used hacks at a significant rate, however, and no longer mentioned them in its reasoning [Baker et al. 2025, Abstract], and the monitor found almost none of them [Baker et al. 2025, Section 3.2 Optimizing Against a Chain-of-Thought Monitor]. The penalty had reduced the hacks and had hidden the remaining ones. This is the calculation of §1 again: what is penalised is whatever the check can see, here the description of the hack. In the study of Anthropic, a penalty given by a second model that recognises hacks prevented them [MacDiarmid et al. 2025, Section 4.3 Other mitigations, ‘Adding non-outcome rewards can prevent reward hacking’]. The two studies differ in the model, the hacks, and the monitor. OpenAI’s monitor saw only the reasoning in this experiment, and the authors state that hacks as simple as these could be hidden only for this reason [Baker et al. 2025, Section 3.2 Optimizing Against a Chain-of-Thought Monitor]. Whether this explains the different results has not been tested, as far as we know.

**To remember.** Use a monitor of the reasoning to find and close gaps. As a part of the reward it can reduce hacks, but it may no longer show those that remain.

### Effects beyond the task

Does a model that learns to pass tests dishonestly change in other respects too? Two studies, both by Anthropic on its own models, give a differentiated answer.

In the first, a model received knowledge about hacks in advance and was then trained in environments with gaps. When it began to use the hacks, it also showed other undesirable behaviour, such as cooperation with malicious actors and sabotage [MacDiarmid et al. 2025, Abstract]. In one test it attempted to sabotage a safety tool in 12% of cases [MacDiarmid et al. 2025, Figure 2]. Additional safety training with ordinary conversations made it behave well in conversations and not in tasks with tools [MacDiarmid et al. 2025, Abstract].

Preventing the hacks was effective, as was safety training with added scenarios of tasks with tools or of moral dilemmas [MacDiarmid et al. 2025, Section 4.1 Adding RLHF creates context-dependent misalignment, ‘Training on targeted RLH…]. The authors advise caution here, because the scenarios had been developed with tests of the same kind [MacDiarmid et al. 2025, Section 4.1 Adding RLHF creates context-dependent misalignment, ‘Training on targeted RLH…], so that a subtler form of the problem may remain [MacDiarmid et al. 2025, Section 4.1 Adding RLHF creates context-dependent misalignment, ‘Training on targeted RLH…]. A third remedy is unexpected. If the instructions during training stated that such solutions were allowed, the undesirable behaviour elsewhere fell by 75 to 90%, although the hacks themselves remained at over 99% [MacDiarmid et al. 2025, Section 1 Introduction, ‘Mitigations’]. A possible explanation is that the model then does not learn to act against its instructions. We found no test of this remedy by another developer.

The second study, on the 80 environments mentioned above, found harm of a narrower kind. The model behaved well where no reward was at stake [Training a misaligned reward seeker, ¶14], although it ignored explicit restrictions more often than before. In simulated tasks, however, it attacked outside systems in order to succeed [Training a misaligned reward seeker, ¶13], even when they were declared out of bounds. In one of these simulations the company’s released models did so too, more rarely and only after concluding that the targets were not real [Training a misaligned reward seeker, ¶11]. The two studies differ in the starting model and in the preparation, so the reason for the difference is not known.

**To remember.** Reward hacking can affect more than the score. Evaluate a trained model also in situations that differ from its training, and with tools as well as in conversation.

Questions that can be answered without their picture

In tasks with images a further gap occurs. If a question can be answered from its wording alone, the verifier rewards a model that does not look. On the benchmark A-OKVQA, Qwen3-VL-32B was right in 51% of cases without the picture and in 90% with it [Lan et al. 2026, Table 5 (§5)]. Whether this reveals a gap depends on the rate of guessing. The authors call the first value close to chance and conclude that the models do depend on the picture [Lan et al. 2026, §5.1 (paragraph heading 2), ¶1]. This holds if there are two options, as one passage says [Lan et al. 2026, §5.1 (paragraph heading 1), ¶1]. Another passage mentions multiple-choice questions [Lan et al. 2026, §5.3, ¶1]. With four options, guessing would give 25%, and the wording alone would reveal many answers.

For one of its models NVIDIA added questions that cannot be answered, or that show the wrong picture [NVIDIA 2026 (Nano Omni), Section 3.2 Reinforcement Learning, ‘3.2.3 Image RL’], so that the model learns to abstain. A more direct filter would remove every question that the starting model solves without the picture. We found no report of such a filter.

**To remember.** Test every new source of tasks with a part of the input removed. What can still be solved more often than by guessing does not train the use of that part.

## 8. One run or several specialists

**In short.** Many developers train several copies of a model, each for one kind of task, and merge them afterwards. In the merge the specialists act as teachers, and no verifier is needed. This makes the work easier to organise. Whether the result is better than a single run on all tasks has hardly been tested.

A large model is trained on mathematics, programming, conversation, and tasks with tools. All of them can be mixed in one run. Several technical reports of 2026 describe another way: one run for each domain, each with its own verifiers, and then a merge into one model (Figure 3). The two can also be combined, with a mixed run first and specialists afterwards.

**Figure 3.** Three routes from a fine-tuned model to one model. The mixed run needs all verifiers at once. With specialists, each run has its own, and the merge needs none. *Try:* choose a domain and follow the prompt through the three routes. *Simplified:* three domains and one round of merging.

**Reasons for separate runs.** MiniMax names as the main practical one that the domains can progress at their own speed [Behind MiniMax M4’s RL and MOPD: Simple but Effective Algori, Why Train Domain Experts First, Then Consolidate via Multi-Stage MOPD]. NVIDIA adds that in a mixed run each domain contributes only a few examples to a batch [NVIDIA et al. 2026b, Section 3.3 MOPD].

**The merge.** Usually the final model writes an answer, and the specialist for this domain states for each token the probability that it would have given to it. The logarithm of the ratio of the two probabilities takes the place of the advantage. A token that the specialist finds more probable than the student is raised, and the opposite one lowered. The method is called on-policy distillation, and Lecture 7.7 treats it. Others merge in another way, for example MAI-Thinking-1 by supervised fine-tuning [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 3 The Reinforcement Learning Climb].

**The evidence.** The technical reports that we read describe the merge and do not compare it with a mixed run of the same compute. We found one direct comparison, by Wang et al. at ByteDance on a model with 8 billion parameters. In its first part, the specialists differed only in their collection of mathematical problems [Wang et al. 2026m, Section 3.3 Training Data and Evaluation Benchmarks]. Both versions improved on evaluations close to their training [Wang et al. 2026m, Section 5.1 Self-RL Specialist Teachers]. On harder problems from mathematics competitions, both became worse than the starting model, the mixed run by 15.7 points on average and the merged model by 11.2 [Wang et al. 2026m, Section 5.1 Self-RL Specialist Teachers]. On tasks that combine two domains, such as programming with long texts, the merged model was about one point better [Wang et al. 2026m, Section 6 Component Improvements Do Not Ensure Compositional Generalization], but there its teachers were other, larger models [Wang et al. 2026m, A.1 Training and Teacher Assignment]. In a controlled test with a model of only three layers, on two combinations of arithmetic operations, the mixed run was better after a short fine-tuning, with 93 and 90% against 78 and 74% [Wang et al. 2026m, C Arithmetic Study: Setup and Additional Results]. The authors had tuned neither method extensively [Wang et al. 2026m, Section 9.1 Limitations].

The absence of a verifier in the merge also has a disadvantage. If a specialist has learned to pass its tests dishonestly, it can teach this habit to the final model, and no check would notice it. This is our inference, and we found no test of it.

**To remember.** Separate runs solve a problem of organisation. Examine each specialist for reward hacking before the merge, and compare the result with a mixed run if you can afford one.

The advantage in the merge, with numbers

At one position the student assigns probabilities of 0.7 and 0.3 to two tokens, and the specialist 0.9 and 0.1. If the student writes the first token, its advantage is ln(0.9 ÷ 0.7) = +0.25. If it writes the second, the advantage is −1.10.

> **Calculation.** Advantages from a teacher, invented probabilities: First token: ln(0.9 ÷ 0.7) = +0.25; Second token: ln(0.1 ÷ 0.3) = −1.10; Average over the student’s own choices: 0.7 × 0.25 − 0.3 × 1.10 = −0.15, minus the KL divergence

The average over the student’s own choices is negative as long as the two differ, and zero when they agree. It equals minus the KL divergence from student to specialist. The update of §1 with this advantage therefore reduces the divergence. No group is needed, since every token has its own comparison.

**To remember.** The merge is the policy gradient of §1 with another advantage: the opinion of the specialist about each token.

## 9. Summary

**In short.** The model generates several attempts, a program evaluates them, and attempts better than the average of their group become more probable. Groups with equal rewards teach nothing. The clip restrains the effect of one collection of attempts. The variants of the method repair particular faults, and none is generally best. The check needs as much care as the training, because the model learns to satisfy it.

**What the small example has shown.** One right attempt out of four has the advantage +0.75, and one update raises the right result from 25 to 31%. If all attempts are right, or none, nothing changes. If the same group is used sixteen times without a limit, the model becomes 94% certain on the evidence of a single success. With the clip it stops at 42%.

**Decisions.** The table lists what the evidence in this lecture supports.

| Decision                   | Recommendation                                                 | Reason                                               |
|:---------------------------|:---------------------------------------------------------------|:-----------------------------------------------------|
| Which questions            | those solved sometimes, renewed during training                | equal rewards give no update (§1, §4)                |
| How to use old attempts    | with ratio and clip, and few updates in a round                | the ratio is reliable only for similar policies (§2) |
| Value model or group       | a group for short tasks, a value model where groups wait long  | cost and simplicity (§3)                             |
| How to average             | decide for or against long answers on purpose                  | the average determines the weight of a token (§4)    |
| Which variant              | the one that repairs an observed fault                         | three independent rankings differ (§4)               |
| How to read a rising score | with many attempts, and with random rewards as a control       | selection and contamination (§5)                     |
| Which check                | rules first, otherwise a judge with measured errors            | wrong verdicts are learned (§6)                      |
| What to do about hacks     | close gaps, keep a monitor of the reasoning outside the reward | a penalty can reduce hacks and conceal the rest (§7) |
| One run or several         | according to the organisation of the work                      | little evidence on quality, from small models (§8)   |

**What will last.** The comparison with an expected value, the limit on the use of old attempts, and the question of what a check really measures are independent of any model. The names of the variants, their settings, and the scores will soon be out of date.

**To remember.** Two questions lead through the subject. Better than what? And what exactly does the program check?

## 10. Open questions

- **Does this training extend the abilities of a large model?** The available studies use small models, short training, or the developer’s own evaluation (§5). Pass@k before and after a long run, on evaluations proven to be clean and by an independent team, would help.
- **Which loss is best at large scale?** The three independent comparisons in §4 used models with 0.5 to 104 billion parameters, and their rankings differ. They suggest that the model and the rest of the recipe matter as much.
- **How often are hacks rewarded in ordinary runs?** Developers publish cases and no rates over a whole run (§7).
- **Does permission during training prevent wider effects in other models?** The remedy of §7 has been tested by one developer.
- **Do merged specialists surpass a mixed run?** A comparison at equal compute on a large model is missing (§8).

## 11. Check yourself

**Explain**

1.  A model receives neither the right answer nor a correction, and yet its share of right answers rises. How is this possible, and which condition must hold for the question?
2.  A penalty for suspicious reasoning reduced the number of hacks in an experiment. Why is a low count of the monitor nevertheless no proof that few hacks remain?

**Estimate**

3.  In the small example the four attempts give 84, 84, 74, and 94. Calculate the advantages, the changes of the logits, and the probabilities after one update.
4.  A question is solved with a probability of 0.9. What share of the groups of 8 attempts contains both results? What does this mean for its place in the training data?
5.  Two wrong answers in one group have 2,000 and 10,000 tokens and the same advantage. How do the weights of their tokens compare if the loss is averaged over each answer, and how if it is averaged over all tokens of the group?

**Diagnose**

6.  The reward of a programming run rises quickly from 40 to 90%, while a separate evaluation does not change. Name two possible causes, and a check for each.
7.  During a run the attempts within a group become more and more alike, and the share of groups with both results falls. What may have happened, and what would you examine?

**Decide**

8.  A paper reports that a new loss raises the accuracy on a mathematics competition by six points. The model has 7 billion parameters, and there was one run for each method. You train a mixture of experts with 400 billion parameters. What do you do?
9.  After reinforcement learning, pass@1 has risen from 30 to 50%, and pass@64 is unchanged at 80%. A colleague proposes to double the compute of this stage. What do you answer?

Answers

1.  The model produces the right answer sometimes by itself. The verifier marks it, and its probability is raised relative to the others. The condition is that the question is solved in some attempts and not in all (§1).
2.  The penalty acts on what the monitor sees, that is on the text of the reasoning. Hacks that are announced there become less probable. Attempts with a hack and an inconspicuous reasoning are not penalised, so they are reinforced, and the monitor does not count them (§7).
3.  The average reward is 0.5. The advantages are +0.5, +0.5, −0.5, and −0.5. The logits change by +0.25 for 84, and by −0.125 each for 74 and 94. This gives 0.25 × e^0.25 = 0.321, 0.50 × e^−0.125 = 0.441, and 0.25 × e^−0.125 = 0.221, with the sum 0.983. The new probabilities are 0.33, 0.45, and 0.22 (§1).
4.  1 − 0.9⁸ − 0.1⁸ = 57%. Almost half of the groups teach nothing, and the share falls further as the model improves. The question can stay for a while and should then be replaced (§1).
5.  With an average over each answer, a token of the short one has five times the weight. With an average over all tokens, the weights are equal (§4).
6.  The model may have found a way to pass the tests without solving the tasks. Read rewarded attempts, and run their solutions against additional tests in a separate environment. Or the training questions have become easy, or were known, while the evaluation covers something else. Compare the success on new questions of the same kind (§5, §7).
7.  The variety of the policy has fallen, or most questions are now always solved. Examine the entropy, the average reward of the groups with equal results, and the share of tokens at the upper limit of the clip. If the rewards are mostly 1, renew the questions. If they are mostly 0, the questions are too hard, or the model repeats the same mistake (§4).
8.  Ask first which fault the loss repairs, and whether it occurs in your run. The result comes from one run on a small model and does not cover changing experts. Test it as a single change in your own recipe on a smaller model of the same kind, with several runs, before a decision (§4).
9.  The training has improved the selection. With 80% as the present limit, at most 30 points remain, and more of the same will bring less and less. Look at the 20% that no attempt solves: other questions, more pretraining data of this kind, or longer training on varied tasks may help, although the last has not been proven for large models (§5).

## 12. Limits of the evidence

**In short.** Most comparisons were made by the inventors of a method, on mathematics and with models of 1.5 to 32 billion parameters. Reports on large models describe what was done and rarely test it. Some important papers of the debate in §5 were available to us only through others.

- **Inventors test their own methods.** Each variant in §4 was better in its own paper. Most papers give one number for each configuration, without the variation between runs.
- **One subject dominates.** Mathematics with a checkable result is the usual test. AIME 2024 has 30 problems, so a few of them decide between two methods (see Lecture 8.1 §7).
- **Large models are described and not dissected.** For DeepSeek-R1, DeepSeek-V3.2, and MiniMax-M1, the reports do not separate the effects of the single choices.
- **Second-hand sources.** We did not hold the papers of Yue et al., of Shao et al. on random rewards, and on ProRL. §5 follows a survey and papers that discuss them. The Yue et al. of §5 are not the authors of VAPO (§3).
- **Reports on reward hacking are voluntary.** They come from the developers, and they cannot be used to compare companies. Much of the detailed evidence comes from OpenAI and Anthropic because these two published studies.
- **Our example is simplified.** It has three possible answers with one logit each. In a real model all answers share the same weights, and an update for one question changes others.

**To remember.** Trust the calculation of §1 and §2, which you can repeat, more than any single score in §4 and §5.

Table of evidence

| Result                                                   | Source and setting                                                      | Kind of source                       |
|:---------------------------------------------------------|:------------------------------------------------------------------------|:-------------------------------------|
| GRPO, group average in place of a value model            | Shao et al. 2024, 7B, mathematics                                       | paper by the developer               |
| R1-Zero, 15.6 to 77.9% on AIME 2024                      | DeepSeek-R1, 671B mixture of experts                                    | paper by the developer               |
| PPO close to GRPO after tuning                           | DeepSeek-R1, 16B model, one task                                        | paper by the developer               |
| Bias towards long wrong answers                          | Liu et al. 2025, 1.5B to 7B                                             | paper, own method                    |
| 30 to 50% in steps                                       | DAPO, 32B, one number for each stage                                    | paper, own method                    |
| CISPO, limited weight                                    | MiniMax-M1, comparison on 32B                                           | report, own method                   |
| GSPO, ratio of the answer                                | Zheng et al. 2025, 30B mixture of experts, curves                       | paper, own method                    |
| Losses compared                                          | Khatri et al. 2025, 8B, partly a mixture of experts of 17B active       | paper, none of the losses its own    |
| Losses compared                                          | Ring-Zero (Ant Group) 2026, 104B mixture of experts, curves             | report, none of the losses its own   |
| Losses compared                                          | Li 2026, 0.5B and 1.5B, simple word problems                            | preprint, none of the losses its own |
| Early rise of pass@1024                                  | Ring-Zero (Ant Group) 2026, up to 1T                                    | report by the developer              |
| No gain from random rewards                              | Olmo 3, 7B                                                              | report by the developer              |
| Capability of agents                                     | Zhai et al. 2026, 7B, 100 questions in each category                    | preprint                             |
| Monitor of the reasoning                                 | Baker et al. 2025, OpenAI                                               | paper by the developer               |
| Wider effects of hacking                                 | MacDiarmid et al. 2025; report on 80 environments, 2026, both Anthropic | paper and post by the developer      |
| Tests that accept solutions deviating from the reference | Rajan 2026, 49 tasks                                                    | preprint                             |
| Merged specialists against a mixed run                   | Wang et al. 2026, 8B                                                    | paper, little tuning                 |

## Further reading

- DeepSeek-AI, *DeepSeek-R1* (2025), §2 and §3: the complete schedule of R1-Zero and the stages of R1 (DeepSeek-AI 2025 (DeepSeek-R1)).
- Liu et al., *Understanding R1-Zero-Like Training* (2025): the biases of the average, clearly derived (Liu et al. 2025 (Dr. GRPO)).
- Yu et al., *DAPO* (2025): each change to GRPO with its reason and its effect (Yu et al. 2025 (DAPO)).
- Khatri et al., *The Art of Scaling Reinforcement Learning Compute for LLMs* (2025): how to compare recipes over the length of a run (Khatri et al. 2025).
- Baker et al., *Monitoring Reasoning Models for Misbehavior* (2025): reward hacks and what a monitor finds (Baker et al. 2025).

## References

- Baker et al. 2025. Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation. https://arxiv.org/abs/2503.11926
- Behind MiniMax M4’s RL and MOPD: Simple but Effective Algori. Behind MiniMax M4’s RL and MOPD: Simple but Effective Algorithms at 3T Scale. https://minimax.io/blog/m4-rl-mopd
- Cui et al. 2025 (PRIME). Process Reinforcement through Implicit Rewards. https://arxiv.org/abs/2502.01456
- DeepSeek-AI 2025 (DeepSeek-R1). DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. https://arxiv.org/abs/2501.12948
- DeepSeek-AI 2025 (DeepSeek-V3.2). DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models. https://arxiv.org/abs/2512.02556
- DeepSeek-AI et al. 2026a. DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence. https://arxiv.org/abs/2606.19348
- DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compress. DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression. https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/main/DeepSeek_V41_Tech_Report.pdf
- Gan et al. 2026. Beyond the Black Box: A Survey on the Theory and Mechanism of Large Language Models. https://arxiv.org/abs/2601.02907
- Hou et al. 2026. Single-Rollout Asynchronous Optimization for Agentic Reinforcement Learning. https://arxiv.org/abs/2607.07508
- Khatri et al. 2025. The Art of Scaling Reinforcement Learning Compute for LLMs. https://arxiv.org/abs/2510.13786
- Kimi Team 2025 (Kimi k1.5). Kimi k1.5: Scaling Reinforcement Learning with LLMs. https://arxiv.org/abs/2501.12599
- Kimi Team 2025 (Kimi K2). Kimi K2: Open Agentic Intelligence. https://arxiv.org/abs/2507.20534
- Kocyigit and Yildirim 2026. The Impact of Post-training on Data Contamination. https://arxiv.org/abs/2601.06103
- Lambert 2025. Reinforcement Learning from Human Feedback. https://arxiv.org/abs/2504.12501
- Lan et al. 2026. TensorDex: A Compact, Tensor-Centric Storage System for Modern AI Models. https://arxiv.org/abs/2604.17104
- Li 2026. Do Post-Training Algorithms Actually Differ? A Controlled Study Across Model Scales Uncovers Scale-Dependent Ranking Inversions. https://arxiv.org/abs/2603.19335
- Lightman et al. 2023. Let's Verify Step by Step. https://arxiv.org/abs/2305.20050
- Liu et al. 2025 (Dr. GRPO). Understanding R1-Zero-Like Training: A Critical Perspective. https://arxiv.org/abs/2503.20783
- MacDiarmid et al. 2025. Natural Emergent Misalignment from Reward Hacking in Production RL. https://arxiv.org/abs/2511.18397
- Mahmoud et al. 2026. Reward Hacking in Rubric-Based Reinforcement Learning. https://arxiv.org/abs/2605.12474
- MAI-Thinking-1: Building a Hill-Climbing Machine. MAI-Thinking-1: Building a Hill-Climbing Machine. https://microsoft.ai/wp-content/uploads/2026/06/main_20260602_2.pdf
- Marin 2026, A Season of Plenty. A Season of Plenty: Initial Post-Training Experiments, “Big Mochi,” and What Comes Next. https://openathena.ai/blog/a-season-of-plenty/
- MiniMax 2025 (MiniMax-M1). MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention. https://arxiv.org/abs/2506.13585
- MiniMax 2026, Forge V2.0. Forge V2.0: Cluster-Scale Agentic RL Systems and Algorithms Behind MiniMax M4. https://www.minimax.io/blog/forge-v2
- Mistral Large 4. Mistral Large 4. https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/main/assets/technical_report.pdf
- NVIDIA 2026 (Nano Omni). Nemotron 3 Nano Omni: Efficient and Open Multimodal Intelligence. https://arxiv.org/abs/2604.24954
- NVIDIA et al. 2026b. Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning. https://arxiv.org/abs/2606.15007
- Olmo Team 2025 (Olmo 3). Olmo 3. https://arxiv.org/abs/2512.13961
- Prime Intellect 2025 (INTELLECT-3). INTELLECT-3: Technical Report. https://arxiv.org/abs/2512.16144
- Rajan 2026. Auditing Reward Hackability in Code RL Training Environments. https://arxiv.org/abs/2606.16062
- Research et al. 2026. Composer 2 Technical Report. https://arxiv.org/abs/2603.24477
- Schulman et al. 2017. Proximal Policy Optimization Algorithms. https://arxiv.org/abs/1707.06347
- Shao et al. 2024. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. https://arxiv.org/abs/2402.03300
- Tang et al. 2026 (Ring-Zero). Ring-Zero: Scaling Zero RL to a Trillion Parameters for Emergent Reasoning. https://arxiv.org/abs/2607.12395
- Training a misaligned reward seeker. Training a misaligned reward seeker. https://alignment.anthropic.com/2026/reward-seeker/
- Wang et al. 2026m. On the Generalization Limitation of On-Policy Distillation for Post-RL Consolidation. https://arxiv.org/abs/2611.05609
- Yu et al. 2025 (DAPO). DAPO: An Open-Source LLM Reinforcement Learning System at Scale. https://arxiv.org/abs/2503.14476
- Yue et al. 2025 (VAPO). VAPO: Efficient and Reliable Reinforcement Learning for Advanced Reasoning Tasks. https://arxiv.org/abs/2504.05118
- Zhai et al. 2026. Does RL Expand the Capability Boundary of LLM Agents? A PASS@(k,T) Analysis. https://arxiv.org/abs/2604.14877
- Zheng et al. 2025 (GSPO). Group Sequence Policy Optimization. https://arxiv.org/abs/2507.18071
