# Speculative, parallel, and diffusion decoding

Source: https://xserban.github.io/folia/frontier-systems/posts/f7-4-speculative-decoding/ · Version 0.24 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Leviathan et al. 2022, Section 2.1 Overview], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how a language model can write several tokens in one pass: by verifying the proposals of a small drafter, or by writing whole blocks at once. This lecture builds on 1.1 §2 and 7.1 §1 and §2, which explain the time of a step and the batch.*

## Introduction

When a language model with 70 billion parameters answers a single user, each token of the answer requires that all weights are read from memory. Lecture 1.1 §2 showed that this reading takes almost the whole time, while less than one percent of the arithmetic is used. Lecture 7.1 §2 used the idle arithmetic for the tokens of other users. This lecture examines a second possibility, namely to use it for further tokens of the same user.

The obstacle is that each token depends on the ones before it. The model cannot compute the third token of an answer as long as the second is unknown. It can, however, verify a guess. If a much smaller model proposes the next four tokens, the large model can process all of them in one pass, because they are now known, and determine which of them it would have accepted. This method is called speculative decoding. With a suitable rule for the acceptance, the answer has the same distribution as if the large model had written it alone.

**Running example.** The model is that of Lecture 7.1: 70 billion parameters in two bytes each, distributed over four H100s, with contexts of 4,096 tokens. A small model proposes four tokens at a time. We follow it first for one user and then in a full batch. We assume that each proposed token is accepted with a probability of 0.8 and takes 1 ms to propose.

**Outline.** The background repeats the estimate of a step. §1 follows one short text through a complete round of drafting and verification and shows why the result is exact. §2 derives the speed-up for a single user. §3 explains why verification costs hardly more than a normal step in a small batch, why this advantage is lost as the batch fills, and how far the estimates depend on their assumptions. §4 compares the kinds of drafters, and §5 asks how many tokens should be verified. §6 treats diffusion models, which write many tokens at once in another way. §7 shows how published speed-ups can be read.

**To remember.** Verifying several proposed tokens can take hardly longer than generating one, because the arithmetic for them would otherwise be idle. Speculative decoding gains most while such idle arithmetic exists.

## Background: the example and the time of a pass

**In short.** A decode step reads all weights once and the cache of every request once. This takes much longer than the arithmetic, unless several hundred tokens are processed in the same pass.

Lecture 7.1 §1 followed a request through prefill and decode. This lecture concerns decode only. A normal decode step processes one token for each request of the batch and yields the next one.

We estimate the time of a pass as Lecture 1.1 §2 does. The layers take the larger of two times, for computing all tokens in the pass and for reading the weights. The time to read the key-value caches is added.

For one user on four H100s, reading the 140 GB of weights takes 10.45 ms, and reading the cache of 4,096 tokens adds 0.10 ms. A step takes 10.55 ms. With 32 users it takes 13.7 ms, and with 134, the most that fit into the memory, 23.9 ms (see Lecture 7.1 §2). Computing one token requires 140 billion operations, or 0.035 ms.

These times are estimates at the peak rates of the hardware, without communication and without the work of the CPU. A real engine is slower. In the two published cases of Lecture 7.1 §2, measured steps for few requests took about five times as long as calculated. The speed-ups below are ratios of such estimates, so they show which limit applies and in which direction the gain changes, and not what an engine reaches. We also omit the arithmetic of attention, which would add 8% to the operations of a token at 4,096 tokens of context.

Three words are used throughout. The *large model* is the one whose answers are wanted. The literature calls it the target model. The *drafter* is whatever proposes the tokens, and its proposal is the *draft*. One draft with its verification is a *round*.

## 1. One round of drafting and verification

**In short.** The drafter proposes a few tokens, and the large model computes its own probabilities for all of them in one pass. A token that the large model finds at least as probable as the drafter did is accepted. Otherwise it is accepted only with a certain probability, and after a rejection the replacement is drawn from the words that the drafter had underestimated. The two steps together give exactly the distribution of the large model.

A verification has to answer two questions. Which of the proposed tokens may stay, and what replaces the first one that may not? We answer them first for one short text, with probabilities that were chosen for easy calculation.

### Four tokens, proposed and verified

The text so far is “The train leaves”. The drafter proposes one token after another, each based on the ones before it. In our example each word is one token, and only three words are possible at each position. The drafter draws “at”, then “nine”, then “from”, and then “platform”.

The large model now receives five tokens in a single pass: the last word of the text, which it has not yet processed, and the four proposals. As in the prefill of a prompt, it returns its probabilities for the next word at every position. For the first three positions, they compare as follows.

| Text before the position | Possible words      | Drafter       | Large model   |
|:-------------------------|:--------------------|:--------------|:--------------|
| The train leaves         | **at**, from, daily | 0.5, 0.2, 0.3 | 0.6, 0.3, 0.1 |
| The train leaves at      | **nine**, ten, noon | 0.5, 0.2, 0.3 | 0.4, 0.4, 0.2 |
| The train leaves at nine | **from**, in, sharp | 0.6, 0.3, 0.1 | 0.3, 0.5, 0.2 |

The proposals, in bold, are examined from left to right. The rule divides the probability of the large model by that of the drafter. If the result is 1 or more, the token is accepted. If it is smaller, the token is accepted with this probability, which is decided by a random number between 0 and 1. The quotient is the importance ratio of Lecture 6.3 §2. There, it weights attempts that were written by an earlier policy. Here, it decides whether a token proposed by another model is kept.

- **“at”**: 0.6 ÷ 0.5 is more than 1. The token is accepted without a random number.
- **“nine”**: 0.4 ÷ 0.5 = 0.8. The random number is 0.35, which is below 0.8, so the token is accepted.
- **“from”**: 0.3 ÷ 0.6 = 0.5. The random number is 0.71, so the token is rejected.
- **“platform”** is discarded without examination. It was proposed as the continuation of “from”, and this word is no longer in the text.

The rejected word needs a replacement, and no further pass is necessary, because the probabilities of the large model for this position are already known. The replacement is not drawn from these probabilities directly. It is drawn from what remains of them after those of the drafter have been subtracted: 0.2 for “in”, 0.1 for “sharp”, and nothing for “from”. Divided by their sum, this gives two thirds and one third. The draw yields “in”.

> **Calculation.** Correction at the third position: in: 0.5 − 0.3 = 0.2, sharp: 0.2 − 0.1 = 0.1, from: nothing; Divided by the sum 0.3: in 2/3, sharp 1/3

The round ends with “The train leaves at nine in”. One pass of the large model has produced three tokens. The entries that the discarded words left in the cache are removed, and the next draft begins after “in”.

Two other cases complete the rule. If the first proposal is rejected, the round still yields its replacement, and thus one token, as a normal step does. If all four are accepted, the large model has also computed the probabilities after the fourth, and a fifth token is drawn from them. A round with four proposals therefore yields between one and five tokens. Leviathan et al. of Google, who published the method in 2022, state the general form: a pass yields at least one new token, and at most one more than was proposed [Leviathan et al. 2022, Section 2.1 Overview]. Chen et al. of DeepMind described the method shortly afterwards as speculative sampling (Chen et al. 2023b). Leviathan et al. call this an independent implementation [Leviathan et al. 2022, Section 5 Related work].

**To remember.** Proposals are examined from left to right. The first rejection ends the round, but it yields a corrected token. No round yields fewer tokens than a normal step.

### The distribution of the large model

Why does this procedure not distort the answer? The drafter has a strong influence on which words are proposed. The third position of the example shows how the rule removes it.

Imagine that the text “The train leaves at nine” is continued 100 times. On average, the drafter proposes “from” 60 times, “in” 30 times, and “sharp” 10 times. “In” and “sharp” are always accepted. “From” is accepted in half of the cases, so 30 proposals remain and 30 are rejected. Of these 30, the correction turns 20 into “in” and 10 into “sharp”. The result is 30 times “from”, 50 times “in”, and 20 times “sharp”. These are the probabilities of the large model, 0.3, 0.5, and 0.2.

Figure 1 shows the same count for all three positions. The rejection removes exactly the surplus of the words that the drafter proposes too often. The correction assigns this surplus to the words that it proposes too rarely, in proportion to what each of them lacks. Surplus and lack are always equal, since the probabilities of both models add up to 1.

**Figure 1.** Rejection and correction for one word, in 100 repetitions of the example. For each word, the upper bar shows how often the drafter proposes it, and which part is rejected. The lower bar shows the result, with the tokens added by the correction. It ends at the mark of the large model for every word. *Try:* change to the first or the second word. *Simplified:* three possible words, and the mean of many repetitions in place of random counts.

This argument holds for each position, given the text before it. The probability of a whole answer is the product of the probabilities of its tokens, so the whole answer also has the distribution of the large model. Nothing was assumed about the quality of the drafter. If its probabilities are poor, more proposals are rejected, and the method becomes slower, but the distribution remains the same.

The numbers also show how often a proposal is accepted. At the third position it is 70 of 100 cases. In general, the acceptance probability is the sum over all words of the smaller of the two probabilities. It is 1 if both models agree completely, and it decreases as they differ.

> **Calculation.** Acceptance at the third position: Smaller value of each pair: from 0.3, in 0.3, sharp 0.1; Sum: 0.7

**To remember.** The rule rejects what the drafter proposes too often and replaces it by what it proposes too rarely. The quality of the drafter therefore affects the speed and not the distribution of the answers.

The proof in symbols

Let $p(x)$ be the probability of the large model for token $x$, and $\tilde p(x)$ that of the drafter, both after the settings for sampling such as temperature. A proposed token is accepted with probability $\min(1, p(x)/\tilde p(x))$. The probability that $x$ is proposed and accepted is

$$
\tilde p(x)\,\min\!\Big(1, \frac{p(x)}{\tilde p(x)}\Big) = \min\big(p(x), \tilde p(x)\big).
$$

The probability that any proposal is accepted is the sum of this over all tokens,

$$
\beta_{\mathrm{acc}} = \sum_x \min\big(p(x), \tilde p(x)\big),
$$

which is one minus the total variation distance of the two distributions. After a rejection, $x$ is drawn with probability

$$
p_{\mathrm{res}}(x) = \frac{\max\big(0,\, p(x) - \tilde p(x)\big)}{1 - \beta_{\mathrm{acc}}}.
$$

The denominator is correct because the numerators add up to $1 - \beta_{\mathrm{acc}}$: the sum of all $p(x)$ is 1, and the smaller values that are subtracted add up to $\beta_{\mathrm{acc}}$. A rejection occurs with probability $1 - \beta_{\mathrm{acc}}$, so this second way contributes $p(x) - \min(p(x), \tilde p(x))$. Both ways together give $p(x)$. Leviathan et al. present the same proof [Leviathan et al. 2022, A.1 Correctness of Speculative Sampling], with $q$ for the drafter. Chen et al. write $q$ for the large model and $p$ for the drafter.

**To remember.** Acceptance contributes the smaller of the two probabilities, and correction contributes the rest of the probability of the large model.

### What can still differ

“Exact” refers to the distribution and not to a single answer. With random sampling, two runs differ even without a drafter, and speculative decoding uses the random numbers in another way. It therefore yields a different text from the same distribution.

With greedy decoding, the large model gives all probability to its most likely token. A proposal is then accepted exactly if it is this token, and the answer should be identical to that of the large model alone. In practice it can deviate, because a pass over several tokens can add its numbers in another order than a pass over one, so the rounding differs (see Lecture 1.4 §6). Chen et al. therefore claim that the distribution is preserved within hardware numerics [Chen et al. 2023b, Abstract].

Some methods accept more than the rule permits. Their answers no longer follow the distribution of the large model, and they have to be evaluated like those of a changed model.

**To remember.** Expect equal quality from the exact rule, but not identical texts. If a method uses another rule for acceptance, request an evaluation of its answers.

Rules that accept more tokens

The *typical acceptance* of Medusa is a relaxed rule. Its authors argue that “it is typically unnecessary to match the distribution of the original model” [Cai et al. 2024a, Section 2.3 Extensions, ‘2.3.1 Typical Acceptance’]. A proposal is accepted if the large model does not consider it exceedingly improbable. They report a better speed-up at similar quality [Cai et al. 2024a, Section 2.3 Extensions, ‘2.3.1 Typical Acceptance’], in their own tests. The authors of EAGLE-3 exclude such methods from their comparison with random sampling, because they do not guarantee lossless acceleration [Li et al. 2025c, Table 1].

**To remember.** A relaxed rule gives up a guarantee for speed. In this lecture, speculative decoding means the exact rule.

## 2. The speed-up for a single user

**In short.** If each proposal is accepted with a probability of 0.8, four proposals yield 3.4 tokens for each round on average. Longer drafts add less and less, because a token counts only if all tokens before it were accepted. By our estimate, a single user receives 2.4 times as many tokens a second. Early measurements for one user lie between 1.4 and 3.4.

The speed-up depends on two quantities, the number of tokens from a round and the duration of the round. We calculate both for one user, for whom the verification costs the same as a normal step.

### Tokens from one round

The first token of a round is certain, since either the first proposal or its replacement is obtained. A second token is obtained if the first proposal was accepted, a third if the first two were accepted, and so on.

We assume that every proposal is accepted with the same probability, independently of the others. This probability is called the *acceptance rate*, written $\alpha_{\mathrm{acc}}$. With a draft of $\gamma$ tokens, the expected number of tokens from one round is

$$
n_{\mathrm{v}} = 1 + \alpha_{\mathrm{acc}} + \alpha_{\mathrm{acc}}^2 + \dots + \alpha_{\mathrm{acc}}^{\gamma}.
$$

With an acceptance rate of 0.8 and four proposals, a round yields 3.36 tokens on average.

> **Calculation.** Tokens from one round: First token: always, 1; Second to fifth: 0.8, 0.64, 0.51, and 0.41; Sum: 3.36

The terms decrease, so each further proposal contributes less than the one before. With eight proposals, the round yields 4.3 tokens, and even with an unlimited draft it would yield only 5. The acceptance rate has a much larger effect. At 0.6, the limit is 2.5 tokens, and at 0.9 it is 10.

Real acceptances are neither equal nor independent. Some passages, such as a fixed phrase or repeated code, are easy to predict, and others are not. Measured values can therefore lie above or below the formula.

**To remember.** A longer draft cannot compensate for a low acceptance rate, because a token counts only if all tokens before it were accepted.

Derivation of the expected number

**Assumption.** Each proposal is accepted with the same probability $\alpha_{\mathrm{acc}}$, independently of all others.

Let $n$ be the number of tokens from one round. It is at least $i + 1$ exactly if the first $i$ proposals are accepted, which has the probability $\alpha_{\mathrm{acc}}^i$. This holds for $i = 0, \dots, \gamma$, and more than $\gamma + 1$ tokens are impossible. The expected value of a count is the sum of the probabilities that it is at least 1, at least 2, and so on:

$$
n_{\mathrm{v}} = \sum_{i=0}^{\gamma} \alpha_{\mathrm{acc}}^{\,i} = \frac{1 - \alpha_{\mathrm{acc}}^{\,\gamma+1}}{1 - \alpha_{\mathrm{acc}}}.
$$

The second form follows from multiplying the sum by $1 - \alpha_{\mathrm{acc}}$, which cancels all terms except the first and the last. For an unlimited draft it approaches $1/(1 - \alpha_{\mathrm{acc}})$. Leviathan et al. derive the same formula under the same simplifying assumption [Leviathan et al. 2022, Section 3.1 Number of Generated Tokens].

If the acceptance differs between passages but is constant within a round, the round yields more tokens than the formula gives for the mean rate, because easy passages produce long accepted runs. If it decreases along the draft, as with many drafters, the round yields fewer than the formula gives for the rate of the first proposal.

**To remember.** The sum adds the probabilities that the first, second, and each further token is obtained. It rests on equal and independent acceptance.

### Time of one round

A round consists of the drafting, one token after another, and one verification. Without a drafter, the same number of tokens would need one normal step each. The speed-up is therefore

$$
\mathcal{S} = \frac{n_{\mathrm{v}}\, T_{\mathrm{T}}}{\gamma\, T_{\mathrm{D}} + T_{\mathrm{V}}},
$$

where $T_{\mathrm{T}}$ is the time of a normal step of the large model, $T_{\mathrm{D}}$ the time to draft one token, and $T_{\mathrm{V}}$ the time of the verification.

For one user, the verification processes five tokens. Computing them takes 0.2 ms and is hidden by the reading of the weights, so the verification takes 10.55 ms, as a normal step does. Drafting takes 4 ms. A round of 14.55 ms yields 3.36 tokens. The user receives a token every 4.3 ms on average and not every 10.55 ms, which is 2.4 times as fast.

> **Calculation.** One round for one user: Drafting: 4 × 1 ms = 4 ms, verification: 10.55 ms; Together 14.55 ms for 3.36 tokens, or 4.3 ms for each; 10.55 ÷ 4.33 = 2.4 times as fast, 231 tokens a second and not 95

The time for the drafting is an assumption. By its bytes alone, a drafter with one layer would need about 0.3 ms for each token. The start of each pass and the sampling come in addition, and they hardly become shorter with a smaller model. The exchange between the GPUs is added as well, although a drafter with fewer layers needs fewer exchanges (§4). With 2 ms instead of 1 ms, the speed-up falls to 1.9. In a real engine, the step of the large model also takes longer than calculated. The ratio can therefore deviate in both directions.

> **Calculation.** Bytes of one draft step: One of 80 layers: 140 ÷ 80 = 1.75 GB; Output layer for a vocabulary of 128,000 tokens (assumed): 8,192 × 128,000 × 2 bytes = 2.1 GB; 3.85 GB ÷ 13.4 TB/s = 0.3 ms

Figure 2 shows the effect of the length of the draft. The number of tokens rises steadily, but the speed-up reaches a maximum, since each proposal costs drafting time and later ones are rarely used. The maximum is broad. Between four and eight proposals, the speed-up varies only between 2.4 and 2.5.

**Figure 2.** Tokens from one round and speed-up for a single user, for drafts of one to 16 tokens. The upper curve counts the tokens of a round, and the lower one includes the time for the drafting. The best length is marked. *Try:* lower the acceptance rate from 0.8 to 0.6. The speed-up falls, and shorter drafts become better. *Simplified:* equal and independent acceptance, 1 ms for each drafted token, and a verification that costs one normal step.

**To remember.** Speed-up = tokens from one round ÷ duration of the round, measured in normal steps. For a single user, the acceptance rate and the drafting time matter more than the exact length of the draft.

### Estimate and measurement

Leviathan et al. compared their formula with measurements. They translated from English to German with T5-XXL, a model with 11 billion parameters, for one request at a time on one TPU v4 [Leviathan et al. 2022, Section 4.1 Empirical Walltime Improvement, ‘Setup’]. The table shows three drafters, with greedy decoding and seven proposals (Leviathan et al. 2022).

| Parameters of the drafter | Acceptance rate | Time to draft one token, in steps | Calculated |                             Measured |
|:--------------------------|----------------:|----------------------------------:|-----------:|-------------------------------------:|
| 77 million                |            0.75 |                              0.02 |        3.2 | 3.4 [Leviathan et al. 2022, Table 4] |
| 250 million               |            0.80 |                              0.04 |        3.3 | 2.8 [Leviathan et al. 2022, Table 4] |
| 800 million               |            0.82 |                              0.11 |        2.5 | 1.7 [Leviathan et al. 2022, Table 4] |

The smallest drafter was the fastest, although its proposals were accepted least often. The formula predicts the size of the gain roughly. For the largest drafter in this table it is considerably too high. For summaries, the second task of the paper, it was too low in all six cases, for instance 2.4 calculated and 3.1 measured with the smallest drafter [Leviathan et al. 2022, Table 4]. The authors name two reasons for the larger deviations, that their program and the baseline were not optimised equally, and the assumption of equal and independent acceptance [Leviathan et al. 2022, A.3 Theoretical Predictions vs. Empirical Runtimes].

Chen et al. measured a model of the size of our example, Chinchilla with 70 billion parameters on 16 TPU v4s, for one request at a time and four proposals. Drafting one token took 1.8 ms, against 14.1 ms for a step [Chen et al. 2023b, Section 6 Results], or 13% of it. With random sampling, the speed-up was 1.92 for summaries and 2.46 for code [Chen et al. 2023b, Table 1]. The same pair of models thus gave different gains on different tasks.

> **Calculation.** Share of the drafter in the example of Chinchilla: 1.8 ÷ 14.1 = 13% of a step

**To remember.** The task and the drafting time change the gain considerably, even for the same large model. Measure it with your own requests.

#### Operations, and drafts of varying length (research level)

Speculative decoding saves time by performing more operations. The large model computes $\gamma + 1$ positions in each round and keeps $n_{\mathrm{v}}$ of them on average. In the example, it performs 5 ÷ 3.36 = 1.5 times the operations for each token of the answer, without those of the drafter. In return, its weights and caches are read once for each round [Leviathan et al. 2022, Section 3.4 Number of Arithmetic Operations] and not for each token. The exchange is favourable only while arithmetic is idle.

A fixed length wastes proposals in difficult passages and stops too early in easy ones. If the next rejection were known in advance, the speed-up could be up to about 60% higher than with a fixed length [Leviathan et al. 2022, Section 3.5 Choosing γ gamma], according to the estimate of Leviathan et al., which assumes unlimited arithmetic. No real method has this knowledge. The methods of §5 try to recover part of the difference from the confidence of the drafter.

**To remember.** Speculation exchanges memory traffic for arithmetic. How much a varying length can add depends on how well rejections can be predicted.

## 3. Verification in a batch

**In short.** For a few users, a verification costs hardly more than a normal step, because the additional tokens use arithmetic that would otherwise be idle. In a large batch, the tokens of the other users already occupy this arithmetic, and each verified token takes time. In our estimate, the limit is about 295 tokens in one pass. Prompts that are processed in the same passes use the idle arithmetic as well. The gain therefore becomes smaller at full load. Whether it disappears depends on the engine and the drafter, and has to be measured.

The gain of §2 rests on one assumption, that the verification of five tokens costs as much as a step for one. We now examine when this holds.

### Why a verification costs hardly more than a step

A pass performs three kinds of work. They respond differently when each request sends five tokens and not one.

- **The weights** are read once for the pass, regardless of the number of tokens.
- **The cache** of a request is read once, and all its tokens in the pass use the values that were read.
- **The arithmetic** is five times as much.

Only the arithmetic grows. As long as it takes place while the weights are read, it does not extend the pass. Four H100s can process about 295 tokens in the 10.45 ms that they need for reading the weights. This is the balance point of Lecture 1.1 §2 expressed in tokens. A normal step for one user processes one of these 295 tokens, and a verification processes five.

> **Calculation.** Tokens in one pass until arithmetic takes over: Reading the weights: 10.45 ms; In this time four H100s perform 3,956 TFLOP/s × 10.45 ms = 41.3 TFLOP; ÷ 0.14 TFLOP for each token = 295 tokens

**To remember.** A verification is almost free because weights and caches are read once for all its tokens. It remains so while the whole pass contains fewer tokens than the arithmetic can process in the time for reading the weights.

### When the batch fills

Every request of the batch sends its own five tokens. The limit of 295 tokens is therefore reached with 59 requests, whereas normal steps would reach it only with 295. Beyond 59 requests, the arithmetic takes longer than the reading of the weights, and every verified token extends the pass, even if it is rejected afterwards.

With 134 requests, the pass contains 670 tokens. The layers take 23.7 ms and no longer 10.45 ms. The verification takes 37.1 ms, compared with 23.9 ms for a normal step. The speed-up falls to about 2.0.

> **Calculation.** One round for the full batch of 134: Tokens in the pass: 134 × 5 = 670, so the layers take 23.7 ms; Caches: 13.4 ms, as in a normal step; With drafting: 23.7 + 13.4 + 4 = 41.1 ms for 3.36 tokens; 12.2 ms for each token of a user, and 23.9 ms without a drafter: 2.0 times as fast

The gain does not disappear here, because the contexts are long. Reading the caches takes 13.4 ms, more than half of a normal step, and a verification still needs it only once. With contexts of 1,024 tokens, up to 536 requests fit into the memory, and a normal step already uses all of the arithmetic. A verification of five tokens for each request then takes 108 ms, more than three times as long as a normal step, while it yields 3.36 tokens. With the time for the drafting, speculation is slightly slower than decoding without it in this estimate.

> **Calculation.** One round for 536 requests with short contexts: Normal step: layers 19.0 ms + caches 13.4 ms = 32.4 ms; Verification: 2,680 tokens, 94.8 ms + 13.4 = 108.3 ms; With drafting 112.3 ms for 3.36 tokens, or 33.4 ms for each

| Context | Requests | Tokens in the verification | Normal step | Verification | Speed-up |
|--------:|---------:|---------------------------:|------------:|-------------:|---------:|
|   4,096 |        1 |                          5 |     10.5 ms |      10.5 ms |      2.4 |
|   4,096 |       32 |                        160 |     13.7 ms |      13.7 ms |      2.6 |
|   4,096 |      134 |                        670 |     23.9 ms |      37.1 ms |      2.0 |
|   1,024 |       32 |                        160 |     11.2 ms |      11.2 ms |      2.5 |
|   1,024 |      134 |                        670 |     13.8 ms |      27.1 ms |      1.5 |
|   1,024 |      536 |                      2,680 |     32.4 ms |       108 ms |     0.97 |

Figure 3 shows the course between these points. The speed-up rises slightly at first, because the drafting time stays the same while the steps become longer. After the limit it falls. With a shorter draft, more requests fit below the limit: up to 73 with three proposals, which put four tokens into the pass, and up to 147 with one. For the full batch with short contexts, a single proposal still gives 1.1.

**Figure 3.** Speed-up in decode against the number of requests in the batch, for contexts of 4,096 and 1,024 tokens. Each curve rises slightly until the pass contains 295 tokens and falls afterwards. Once normal steps are limited by arithmetic as well, it changes more slowly. It ends where the memory is full. *Try:* reduce the draft from four tokens to one, or add 25 ms to each pass. In both cases, a gain remains in the full batch with short contexts. *Simplified:* acceptance rate of 0.8 for every batch and context, 1 ms for each drafted token, decode only, and no memory for the drafter. Measured gains can be much smaller (§3 and §5).

The drafter also occupies memory. With one layer of the large model, it would reduce the number of requests that fit from 134 to 131. A separate model with a cache of its own takes more.

**To remember.** Multiply the number of requests by the tokens verified for each of them. Below the balance point, about 295 tokens in the example, verification is almost free. Above it, a rejected token costs as much arithmetic as an accepted one. Short contexts lose the gain first.

### Prompts in the same replica

So far, the batch contained only requests in decode. In operation, new requests arrive with their prompts, and engines often process pieces of these prompts in the same passes as the decode steps (see Lecture 7.1 §4). The pieces use the same idle arithmetic. A pass with $b$ requests in decode has room for about 295 − $b$ prompt tokens at almost no additional time. Speculative decoding competes with them for this room.

Each finished request is replaced by a new one with a prompt of 3,840 tokens and an answer of 512. With 32 running requests, every normal step has to process about 240 prompt tokens, which fits below the limit. The prompts are then almost free. With a drafter, the answers advance 3.36 tokens in each round, so 3.36 times as many requests finish during one pass on average. If each of them is replaced at once, 3.36 times as many prompt tokens have to be processed in each pass. The pass now contains about 970 tokens and takes 37.5 ms. The estimated speed-up is 1.1 and not 2.6.

> **Calculation.** 32 requests with their prompts in the same passes: Without a drafter, each pass needs 32 ÷ 511 × 3,840 = 240 prompt tokens and 32 others, together below 295; The pass takes 13.65 ms, as without prompts; With one, a round advances each answer by 3.36 tokens, so it needs 3.36 × 240 = 808 prompt tokens and 160 others; Layers 34.3 ms + caches 3.2 ms + drafting 4 ms = 41.5 ms for 3.36 tokens, or 12.3 ms for each; 13.7 ÷ 12.3 = 1.1 times as fast

This is an unfavourable case, because the prompts are more than seven times as long as the answers and none of their tokens is in the cache already. If only as many requests arrive as the replica can finish without a drafter, the throughput cannot rise. The answers then end sooner, fewer requests run at the same time, and each user receives a larger part of the gain, 2.1 times the speed in our calculation. If separate machines process the prompts (see Lecture 7.3), the gain in decode remains as well.

> **Calculation.** The same number of arrivals as without a drafter: 32 requests ÷ (511 × 13.65 ms) = 4.6 requests a second; With a drafter, about 15 requests run at the same time, and a round takes 21.8 ms; In this time 384 prompt tokens arrive, and the 15 requests add 76 tokens; Layers 16.3 ms + caches 1.5 ms + drafting 4 ms = 21.8 ms for 3.36 tokens, or 6.5 ms for each; 13.7 ÷ 6.5 = 2.1 times as fast

**To remember.** Idle arithmetic can be used only once. Before you estimate the gain from speculative decoding, determine whether prompts already use the arithmetic of the decode steps.

### How far the estimates can be trusted

The calculated speed-ups depend on assumptions that a real engine does not meet exactly. The table repeats five cases with other values. In the two published cases of Lecture 7.1 §2, a step took about 25 ms longer than calculated. The second row adds this time to every pass of the large model, and the third row also lets each drafted token take 5 ms.

| Assumption                                | One user | 32 requests, 4,096 tokens | 134 requests, 4,096 tokens | 536 requests, 1,024 tokens | 32 requests with prompts |
|:------------------------------------------|---------:|--------------------------:|---------------------------:|---------------------------:|-------------------------:|
| As calculated above                       |      2.4 |                       2.6 |                        2.0 |                       0.97 |                      1.1 |
| 25 ms more for each pass                  |      3.0 |                      3.05 |                        2.5 |                        1.4 |                      2.0 |
| The same, and 5 ms for each drafted token |      2.2 |                       2.2 |                        2.0 |                        1.3 |                      1.6 |
| 2 ms for each drafted token               |      1.9 |                       2.1 |                        1.8 |                       0.94 |                      1.0 |
| Acceptance rate of 0.6                    |      1.7 |                       1.8 |                        1.3 |                       0.67 |                     0.97 |

A fixed additional time favours speculation, because a round needs only one pass of the large model for several tokens, so this time is spent less often. A lower acceptance rate and slower drafting have the opposite effect. In every row, the gain is smaller in the full batch than for one user, short contexts lose it first, and prompts reduce it. Whether it disappears completely, however, depends on the assumptions.

> **Calculation.** One user, with 25 ms more for each pass: Normal step: 10.55 + 25 = 35.55 ms; One round: 14.55 + 25 = 39.55 ms for 3.36 tokens, or 11.8 ms for each; 35.55 ÷ 11.8 = 3.0 times as fast

**To remember.** Use the calculation to identify the conditions under which the gain shrinks. Whether a drafter still helps at full load has to be measured.

### Measurements in batches

Two studies with small models show the influence of batch and context. The authors of MagicDec measured Llama-2-7B in a version for long contexts on eight A100s [Sadhukhan et al. 2024, A.2 Results of Various Batch Size and Context Length on A100], with a separate drafter of 1.1 billion parameters. The baseline is their own program without a drafter.

|      Context |                                                                           Speed-up with 32 requests |                                                                          Speed-up with 128 requests |
|-------------:|----------------------------------------------------------------------------------------------------:|----------------------------------------------------------------------------------------------------:|
| 1,024 tokens | 0.95 [Sadhukhan et al. 2024, Table in A.2 Results of Various Batch Size and Context Length on A100] | 0.94 [Sadhukhan et al. 2024, Table in A.2 Results of Various Batch Size and Context Length on A100] |
| 4,000 tokens | 1.13 [Sadhukhan et al. 2024, Table in A.2 Results of Various Batch Size and Context Length on A100] | 1.32 [Sadhukhan et al. 2024, Table in A.2 Results of Various Batch Size and Context Length on A100] |
| 8,000 tokens | 1.27 [Sadhukhan et al. 2024, Table in A.2 Results of Various Batch Size and Context Length on A100] | 1.60 [Sadhukhan et al. 2024, Table in A.2 Results of Various Batch Size and Context Length on A100] |

With short contexts, the drafter brought no gain, not even for 32 requests, where our calculation for the example gives 2.5. The main reason was the drafting. With 32 requests it took 8.2 ms for each round, as long as a normal step, while the verification took 9.6 ms [Sadhukhan et al. 2024, Table in A.2 Results of Various Batch Size and Context Length on A100], and a round yielded only 2.2 tokens. With long contexts, the gain increased with the batch, since the reading of the caches dominated. The length from which this holds depends on the model, and it is greater for models with a smaller cache for each token [Sadhukhan et al. 2024, Section 3.2 KV Cache Bottleneck Enables Speculative Decoding Speedup].

The team of the engine SGLang measured Llama 3.1 with 8 billion parameters on one H100, with short questions from the chat benchmark MT-Bench and three proposals. With the drafter EAGLE-3, the throughput was 1.81 times that without a drafter for 2 requests and 1.38 times for 64 [Li et al. 2025c, Table 3]. With its predecessor EAGLE, whose proposals are accepted less often, the throughput was lower than without a drafter at 24 requests [Li et al. 2025c, Section 4.3 EAGLE-3 in SGLang]. In a second test, by the authors of EAGLE-3 with the engine vLLM and two proposals, the gain of EAGLE-3 fell further, from 1.75 with 2 requests to 1.01 with 56 [Li et al. 2025c, Table 5]. For EAGLE, the gain turned into a loss from 32 requests on [Li et al. 2025c, Table 5]. The paper names two different GPUs for this test. The direction agrees with our calculation. The size of the gain and the limits do not transfer, because model, hardware, drafter, and engine differ.

**To remember.** The measurements agree with the calculation in the direction and not in the size. The gain shrinks as the batch grows if contexts are short, and it survives longer with long contexts and high acceptance. A slow drafter can cancel it even in a small batch. Do not infer the gain of a full server from that of one request.

Long contexts, and a model that drafts for itself

At long contexts, a separate drafter has a disadvantage: it needs a cache of its own, which grows with the batch. MagicDec therefore lets the large model draft for itself, but with only a part of its cache [Sadhukhan et al. 2024, Section 3.3 Compressed KV Cache Enables More Efficient Speculation], for instance 512 tokens.

For one user this helps little as long as the cache is much smaller than the weights, because a draft step reads all weights and costs almost as much as a normal step. For a large batch with long contexts, the reading of the caches dominates, and a draft step that reads only a small part of them is comparatively cheap. The gain thus grows with the batch, in contrast to that of a small drafter with short contexts.

On eight H100s, with 41 requests of 100,000 tokens and Llama 3.1 with 8 billion parameters, the authors measured 2.51 [Sadhukhan et al. 2024, Section 5.2 Comparing Different KV Compression Methods] on one task, against their own program without drafting. This is their highest value. A simpler choice of the part that is kept gave 1.68 [Sadhukhan et al. 2024, Section 5.1 End-to-End Speedup] at 64 requests of 8,000 tokens on four H100s, with another model.

**To remember.** With many long contexts, the caches and not the weights determine the time of a step. A drafter then has to save cache reads.

## 4. Drafters

**In short.** A drafter should propose what the large model would write, and it should take little time. A separate small model, text copied from the prompt, a layer that reads the internal state of the large model, and a module that proposes a whole block at once are different compromises between these two aims. A higher acceptance rate is useful only if it is not paid for with longer drafting or verification.

The rule of §1 works with every drafter. The choice therefore concerns speed, memory, and the effort of training. We compare four kinds by what they read and what they cost.

### A small model, or a copy

The original method uses a separate small model. It needs no change of the large one, but the two must share their vocabulary, and the small model occupies memory for its weights and its cache. If no suitable model exists, one has to be trained. Lecture 7.7 explains how a small model is trained with the help of a large one.

The size alone does not determine the drafting time. In a study with variants of a small model, all with about 350 million parameters, the time for one token grew in proportion to the number of layers [Yan et al. 2024, Section 3.2 Understanding Draft Model Latency]. The layers have to be computed one after another, and each requires its own start on the GPU. The drafter for Chinchilla was almost as wide as the large model, but had only 8 layers [Chen et al. 2023b, Section 6 Results]. Its authors give a further reason: with few layers, the 16 chips on which both models run have to exchange data less often [Chen et al. 2023b, Section 6 Results].

The cheapest drafter has no weights. It searches the prompt and the answer so far for the last few tokens and proposes what followed them there [Leviathan et al. 2022, Section 3.6 Approximation Models]. This is useful when the answer repeats its input, for instance in changes to existing code, and of little use in free text.

**To remember.** When you choose a separate drafter, consider its number of layers and not only its number of parameters, because the layers add to the time for each token. If answers repeat their prompts, try copying first, because it needs neither training nor memory.

### A layer that reads the state of the large model

The large model has computed much more about the text than the last token shows. Its hidden state at the last position contains information about what may follow. Several drafters read it.

Medusa adds output heads, small networks that convert the state into probabilities for the words. They predict the next few positions, each for its own position [Cai et al. 2024a, Section 2.1 Key Components, ‘2.1.1 Medusa Heads’]. All heads work at the same time, but none knows what the others have chosen. EAGLE instead trains one additional layer that works token by token. It reads the state of the large model together with the token chosen last [Li et al. 2024b, Abstract]. By the measurement of its authors, about 0.8 of its proposals are correct, against 0.6 for Medusa [Li et al. 2024b, Section 1 Introduction]. For LLaMA2-Chat with 70 billion parameters, the layer has fewer than a billion parameters and was trained within one to two days on four A100s [Li et al. 2024b, Section 1 Introduction]. EAGLE-3 reads the states of low, middle, and high layers [Li et al. 2025c, Section 1 Introduction] and is trained on more data.

Such a layer can also be trained together with the large model. This is the module for multi-token prediction of Lecture 3.3 §4. For DeepSeek-V3, its single proposal was accepted in 85 to 90% of the cases [DeepSeek-AI et al. 2024b, Section 5.4 Discussion, ‘5.4.3 Multi-Token Prediction Evaluation’], and the developer reports 1.8 times as many tokens a second, without stating the batch or the hardware. The two values are consistent: a round yields 1.85 to 1.90 tokens, so it may take about 3 to 6% longer than a normal step. The same team adds that the method shortens the time for an answer considerably but slightly reduces the throughput [Zhao et al. 2025a, 2.3. Increasing Inference Speed, ‘2.3.3. Multi-Token Prediction’]. We therefore read the factor of 1.8 as the speed for one user and not as the throughput of the service.

> **Calculation.** Overhead implied by the report: One drafted token accepted at 85 to 90%: 1.85 to 1.90 tokens for each round; ÷ 1.8 = 1.03 to 1.06 normal steps for each round

**To remember.** A single layer that reads the state of the large model can propose well at a low cost. It fits only the model for which it was trained.

### A whole block at once

All drafters that work token by token pay the drafting time once for each proposal. A *block drafter* predicts all positions of the draft in a single pass. DFlash is a method of this kind. Its own paper is not available to us, so we rely on the reports of others who used it. Its second version, as trained for the model Beam by Reflection, is a small diffusion model [Team et al. 2026c, Section 4.6 Speculative Decoding, ‘4.6.1 Architecture’]. §6 explains this kind of model.

The disadvantage is that the positions do not know each other’s choice. If both “of course” and “no problem” are likely, the block may contain “of problem”. The authors of DSpark at DeepSeek observed that the acceptance of such drafters decreases rapidly along the block for this reason [Cheng et al. 2026c, Abstract]. DSpark adds a very small step that works token by token and adjusts each position to the one before it. In the authors’ comparison, with Qwen3-8B on mathematical tasks from GSM8K, a round yielded 5.33 tokens with DFlash and 6.17 with DSpark [Cheng et al. 2026c, Table 1]. On three chat benchmarks it was 2.81 to 3.11 with DFlash and 3.21 to 3.72 with DSpark (Cheng et al. 2026c).

**To remember.** A block drafter removes the waiting between proposals. Its later proposals are accepted less often unless they are adjusted to the earlier ones.

### Acceptance is not speed

A study of 2026 compared six drafters under equal conditions. Its authors, who also propose a drafter of their own, trained all of them on the same data and ran them in the same engine [Long et al. 2026, Section 4 Alignment Narrows the Observed Gaps], for models with 4 and 8 billion parameters. Two results matter for a choice.

First, much of the published difference between methods came from the conditions. On a chat benchmark, the distance between the best and the worst of four drafters fell from 1.36 in the published results to 0.85 when the published drafters were measured under the same conditions, and to 0.23 after equal training [Long et al. 2026, Section 4 Alignment Narrows the Observed Gaps], in multiples of the speed without a drafter. On mathematical tasks it fell from 4.60 to 2.84 and then to 1.53, so a considerable difference remained there.

Second, more accepted tokens did not always mean more speed. With 16 verified tokens for each round, on the half of the tasks that is harder to predict, EAGLE-3 obtained 3.67 tokens from a round and was 2.05 times as fast as decoding without a drafter, whereas DFlash obtained 3.19 and was 2.24 times as fast [Long et al. 2026, Section 5 Acceptance Gains and Execution Costs, ‘Higher acceptance does not guarantee hig…].

**To remember.** Compare drafters by tokens a second at your own load, after equal training. The number of accepted tokens describes only one side of the exchange.

Mixtures of experts as the large model

For a dense model, a pass reads all weights regardless of its tokens. In a mixture of experts (see Lecture 3.3 §1), each token activates only a few experts, and further tokens may activate others, whose weights have to be read in addition. For one request, a verification can therefore cost clearly more than a normal step.

How much more depends on the experts. Cohere measured ten public models with three proposals. For Mixtral 8x7B, with few and large experts and the drafter EAGLE, a normal step for one request took 0.49 of the time of a verification [Ranjan et al. 2026 (Cohere), Table 10], and for Qwen3-30B, with many small ones and EAGLE-3, 0.82 [Ranjan et al. 2026 (Cohere), Table 10], both with one byte for each weight on one H100. The study derives these ratios from the speed-up and the accepted tokens [Ranjan et al. 2026 (Cohere), Appendix B Experimental Setup], so by our reading they also contain the time for the drafting, and they change with the drafter. Models of the first kind gained most at a medium batch, those of the second often with a single request [Ranjan et al. 2026 (Cohere), Section 4 Speedup Curve Regimes].

In a large batch, most experts are read anyway. In another study with Qwen3-30B-A3B on one H100, three proposals extended the step by 61% for one request, but only by 31% for 128 [Malvankar et al. 2026, Section 6.2 Q1: measured tables against fixed lengths], and three was the best fixed length from 2 to 96 requests [Malvankar et al. 2026, Section 6.2 Q1: measured tables against fixed lengths]. DeepSeek reports the opposite for its much larger models, without figures: fixed drafts of three or five tokens lowered the throughput at high load [Cheng et al. 2026c, Section 5.4 Performance under Live User Traffic], so its service kept to a single proposal before DSpark.

**To remember.** The limit of 295 tokens does not transfer to a mixture of experts. Measure the time of a verification for each batch.

Cases in which a drafter needs special care

**Pictures.** In an answer about a picture, some tokens follow from the picture and not from the text before them. With Qwen3.5-4B and block drafters, the acceptance was 46% for the quarter of the tokens that depended least on the picture and 22% for the quarter that depended most [Feng et al. 2026 (MMFlash), Section 4.1 Motivation].

**Reinforcement learning.** Here the large model changes at every step, and a fixed drafter fits it less and less. MiniMax observed a decrease of the accepted length from 4.42 to 4.23 over one training run [MiniMax 2026, Forge V2.0, DSpark Co-Training and Rollout Anchor Replay]. The answers remain correct, since the rule of §1 does not depend on the drafter.

**Recurrent layers.** The entries of a rejected token can simply be deleted from a cache. A recurrent state (see Lecture 3.2 §4) “has already advanced beyond the last accepted token and cannot be” rolled back easily [Team et al. 2026b, Section 5.4 Inference and Online Serving, ‘KDA’], so the engine for Kimi K3 rebuilds it for the accepted tokens.

**To remember.** Test a drafter on the kind of requests that it will serve, and again whenever the large model changes.

## 5. How many tokens to verify

**In short.** For one user, it can be useful to verify many proposals, even several alternatives for the same position. In a full batch, each unnecessary proposal costs time. In the two measurements of this section with 64 requests, the speed-up was below 2, and drafts with many tokens brought less than short ones or a loss. Newer engines therefore choose the number of verified tokens at each step, from the load and from the confidence of the drafter.

The number of verified tokens is the quantity that an engine can change from one round to the next. §3 showed that the best value depends on the load. Two approaches use this, one for few requests and one for many.

### Trees of proposals

A single sequence of proposals is lost from the first rejection on. A *token tree* contains several alternatives for the same position, for instance “at nine from”, “at nine in”, and “at ten”. The large model verifies all of them in one pass. An attention mask ensures that each token sees only the tokens before it on its own branch [Li et al. 2024d, Section 4.2 Reranking Phase]. The longest accepted branch is kept, and the rule of §1 can be extended so that the distribution remains exact.

EAGLE-2 builds the tree from the confidence of the drafter and verifies 48 proposals for models with 70 billion parameters [Li et al. 2024d, Appendix A Implementation Details]. Over all models and tasks in the authors’ tests, a round yielded about 4 to 5.5 tokens [Li et al. 2024d, Section 5.1 Effectiveness].

In our example, a pass with 49 tokens for each request stays below the limit of 295 tokens for at most six requests. With 32 requests, it takes 58.7 ms, more than four times a normal step, and the tree has lost almost all of its gain even if it yields five tokens.

> **Calculation.** A tree of 48 tokens in a batch of 32: Tokens in the pass: 32 × 49 = 1,568; Layers: 55.5 ms, caches: 3.2 ms; Together 58.7 ms, or 4.3 times a normal step of 13.7 ms

A measurement by the authors of Scylla shows the same course for a dense model with 72 billion parameters on four H800s [Yan et al. 2025, Section 4 Experiments]. With the tree of EAGLE-2, their engine was 3.3 times as fast as without a drafter for one request, but only 0.56 times as fast for 64 [Yan et al. 2025, Table 5]. Their own drafter, with a tree that becomes smaller as the batch grows, reached 1.22 for 64 [Yan et al. 2025, Table 5].

> **Calculation.** Ratios from the table of the paper: One request: 200 ÷ 60 = 3.3; 64 requests: 980 ÷ 1,763 = 0.56, and with an adapted tree 2,150 ÷ 1,763 = 1.22

Of the measurements in our sources, this one is closest to our example, and it shows the limits of the calculation. Without a drafter, a step took 16.7 ms for one request and 36 ms for 64. For contexts of 1,024 tokens we would calculate about 11 and 12 ms. The paper does not state the lengths. In this engine, additional requests thus extended the step much earlier than the balance point suggests. With 64 requests the best tree gained only a fifth, a speed-up of 1.22, whereas our model gives 2.4 for four proposals and the same number of short contexts.

> **Calculation.** Steps in the measured case: One request: 1 ÷ 60 tokens a second = 16.7 ms; 64 requests: 64 ÷ 1,763 tokens a second = 36 ms; Calculated: 144 GB ÷ 13.4 TB/s = 10.7 ms for the weights, and 1.6 ms for 64 caches of 1,024 tokens of our example

Why is the measured gain so much smaller? The authors attribute the difference between their own theory and practice to communication and incomplete use of the GPU by its programs [Yan et al. 2025, Section 4.4 Scylla Built on Scaling Laws]. We consider three further reasons likely, none of which the paper tests. The arithmetic may be exhausted earlier than at peak rates, which the growth of the normal step suggests. The drafting may take longer than the 1 ms that we assume. The acceptance on the tasks of the test may be lower than 0.8.

**To remember.** A tree raises the number of tokens from a round by using much more arithmetic. Use it for one or a few requests, and reduce it before the batch grows.

### A length that follows the load

The study of Long et al. (§4) shows the effect of the length with several drafters in one engine. For Qwen3-8B with random sampling and 64 concurrent requests, all drafters except EAGLE-3 kept a speed-up of 1.43 to 1.50 with 8 verified tokens for each round, but only 0.98 to 1.10 with 16 [Long et al. 2026, Section 6.2 Serving conditions and execution costs, ‘Concurrency: the preferred budget an…], if the drafter always proposed its most probable token. With greedy decoding by the large model as well, the speed-ups were higher, 1.67 to 1.78 with 8 tokens and 1.19 to 1.36 with 16 [Long et al. 2026, Appendix K Speedup Under Concurrency, ‘The preferred budget depends on load’]. The shorter draft was better in both cases.

When arithmetic is scarce, a proposal should be verified only if it is likely enough to be used. A proposal late in the draft counts only if all before it are accepted. In the example, the first has a probability of 0.8 of being used, and the fourth one of 0.41. If the drafter estimates its own confidence, the probability can be given for each proposal separately. A fixed phrase then justifies a long draft, and the beginning of a new thought a short one.

DSpark, which DeepSeek uses in its service, follows this idea. A small part of the drafter estimates for each proposal the probability of acceptance. When the engine starts, it measures how many passes it completes in a second for each number of tokens in the pass. Before each verification, the scheduler sorts the proposals of all requests by the probability that they will be used and chooses the number that gives the highest expected throughput [Cheng et al. 2026c, Section 3.2 Confidence-Scheduled Verification, ‘3.2.2 Hardware-Aware Prefix Scheduler’]. With few requests it verifies long drafts, and with many only the most reliable proposals [Cheng et al. 2026c, Section 5.4 Performance under Live User Traffic, ‘Throughput Dynamics under Load’].

One condition must be observed. The decision to verify a proposal must not depend on which token was drawn at this position or later [Cheng et al. 2026c, Appendix A Counterexample: Selection Bias Without Early-Stopping]. Otherwise, certain words would be verified more often than others, and the distribution would no longer be exact. The basic algorithm of DSpark therefore adds proposals in their order and stops as soon as the expected throughput no longer rises [Cheng et al. 2026c, Section 3.2 Confidence-Scheduled Verification, ‘3.2.2 Hardware-Aware Prefix Scheduler’]. The version in the service compares all numbers of proposals, but it determines this number only from predictions made two steps earlier [Cheng et al. 2026c, Section 5.2 Hardware-Aware Prefix Scheduler in Practice].

How much does the choice of the length contribute? By DeepSeek’s own estimate from benchmark data for its model V4.1-Flash, compared with always verifying five proposals, it changes the throughput by −1.5% with 16 requests for each GPU process, and +11% with 96 [deepseek-ai/DeepInfer: doc/inference_deployment_qa.md, Speculative decoding]. At the usual load of the service, about 60 requests, the estimate is 4 to 7% [deepseek-ai/DeepInfer: doc/inference_deployment_qa.md, Speculative decoding]. In this case the gain grows with the load.

A prediction can also be wrong. In one test on a single model with the drafter EAGLE-3, adaptive verification in the engine vLLM was up to 26% slower than the best fixed length [Malvankar et al. 2026, Section 6.3 Q2: against prior adaptive control, ‘vLLM’s adaptive verification’]. The authors, who propose another method, call this result preliminary, because vLLM’s method was designed for large mixtures of experts and for drafters that estimate their own confidence [Malvankar et al. 2026, Section 6.3 Q2: against prior adaptive control, ‘vLLM’s adaptive verification’].

**To remember.** Choose the length of the draft by the load. If your engine cannot adapt it, measure two or three fixed lengths at the load that you expect, and include decoding without a drafter.

## 6. Diffusion models of text

**In short.** A diffusion model writes a whole block of tokens in several passes over all of its positions. It needs far fewer passes than tokens, and it was much faster for a single user in its developers’ tests. It is a different model, however, and its answers have to be evaluated. With several dozen users, one developer found that the advantage was lost, while another still measured one.

Speculative decoding leaves the model unchanged and only guesses ahead. A second way to obtain several tokens from a pass is to change the model, so that it no longer writes from left to right. Such models are used as drafters (§4), but also to write complete answers.

### What changes

A *diffusion language model* starts from a block of positions whose content is unknown or random. In each pass it predicts the tokens at all positions of the block at once. It keeps the predictions of which it is confident and predicts the others again in the next pass, when more of the surrounding text is known. After several passes the block is complete.

A common form works autoregressively from block to block and by diffusion within a block [Arriola et al. 2025, Abstract]. Finished blocks do not change any more, so their keys and values can be kept in a cache, as in a normal model.

This changes three things for serving:

- **Work of a pass.** A pass processes all positions of the block, for instance 256 for each request. It uses the idle arithmetic as a verification does, but much more of it.
- **Number of passes.** It depends on the difficulty of the text and on the confidence that is required, and not directly on the number of tokens.
- **Distribution.** Tokens that are accepted in the same pass are drawn independently of each other. The authors of Fast-dLLM name this as the main reason why quality decreases when many tokens are accepted at once [Wu et al., Fast-dLLM (ICLR 2026 poster page), Abstract]. No verification by a large model restores the distribution. There is no large model whose distribution would be the reference.

**To remember.** A diffusion model exchanges many short passes for a few long ones. The result is not guaranteed by a rule, so it has to be evaluated like that of any other new model.

### What was measured

Google published DiffusionGemma in 2026, an experimental model that was obtained from Gemma 4 by further training [Team et al. 2026f, Abstract]. Because the original model writes from left to right, the report permits a rare comparison, by the developer itself, of both kinds on the same H100 with one byte for each weight.

For a single request with 4,096 tokens of input, a pass over a block of 256 tokens took 13.56 ms. On average over seven benchmarks, a pass yielded about 20 tokens [Team et al. 2026f, Section 6 Inference Optimizations, ‘Throughput for batch size of 1 serving’]. From these two values the report calculates 1,456 tokens a second, against 204 for Gemma 4 alone and 303 for Gemma 4 with speculative decoding [Team et al. 2026f, Section 6 Inference Optimizations, ‘Throughput for batch size of 1 serving’]. The value with speculative decoding was measured on another set of tasks [Team et al. 2026f, Table 3].

> **Calculation.** Tokens a second of DiffusionGemma: 19.74 tokens ÷ 13.56 ms = 1,456 a second; ÷ 204 = 7.1, and ÷ 303 = 4.8; One pass against one step of the original model: 13.56 ms ÷ (1 ÷ 204 s) = 2.8

The speed has two limits. The first is quality. Google states lower results than the original model [Team et al. 2026f, Section 10 Limitations & Known Issues]. On the difficult mathematical tasks of AIME 2026, the score is 69.1 and that of Gemma 4 is 88.3 [Team et al. 2026f, Table 3], while on simpler ones, from GSM8K, the two are almost equal, with 96.3 and 96.7 [Team et al. 2026f, Table 3]. DiffusionGemma can also write from left to right. It then reaches 84.2 on AIME 2026, which suggests that a part of the loss is due to the way of writing and another part to the further training (our reading). The second limit is the batch. From about 32 concurrent requests on, Gemma 4 with speculative decoding had the higher throughput [Team et al. 2026f, Section 6 Inference Optimizations, ‘Multi-user throughput’]. The report adds that the diffusion model was not yet optimised for larger batches. §3 suggests a further reason, which the report does not test: 256 positions for each request fill the arithmetic quickly.

The authors of Fast-dLLM v2, a model made from Qwen2.5 with 7 billion parameters, report another result. On mathematical tasks from GSM8K, it had a higher throughput than the original model in all batches they tested, up to 1.5 times on an A100 with 64 requests and up to 1.8 times on an H100 [Wu et al. 2025a, Section 4.2 Main Results: Performance and Speed], at a setting that causes a marginal decrease of the score compared with the same diffusion model without parallel acceptance [Wu et al. 2025a, Section 4.2 Main Results: Performance and Speed]. Its blocks are shorter, 32 tokens that are processed in parts of 8 [Wu et al. 2025a, Section 4.1 Experimental Setup], so a pass adds much less arithmetic for each request, which may explain a part of the difference. The conditions differ in other respects too. The model is dense and not a mixture of experts, the baseline is decoding without a drafter, and the section with the comparison does not name the engine that ran it. The two results therefore do not refute each other, and neither can be generalised.

**To remember.** For single users, the developers’ measurements show a clear advantage in speed, at a loss of quality that depends on the model and the task. For larger batches, the published results do not agree.

### What stays open

No independent group has compared, as far as our sources show, a diffusion model with a model of equal quality that uses a good drafter, on the same hardware and at several loads. Three questions decide whether these models become a general alternative.

- Can the quality of the original model be reached at the same speed, or does each gain in quality require more passes?
- Can the work of a pass be reduced enough for a full batch?
- How long are the answers? A faster model that needs more tokens for the same task can be slower in total.

A service can also combine both kinds. NVIDIA trained one model that drafts by diffusion and verifies its own draft from left to right (box below).

**To remember.** Consider a diffusion model where few users need long answers quickly and where its quality has been shown for the task. For a full server, there is not yet sufficient evidence.

One model with three ways of writing

The Nemotron-Labs-Diffusion models of NVIDIA, with 3, 8, and 14 billion parameters, can write from left to right, by diffusion, or by drafting with diffusion and verifying the draft from left to right (Fu et al. 2026 (Nemotron-Labs-Diffusion)). The authors recommend writing from left to right for many concurrent requests [Fu et al. 2026 (Nemotron-Labs-Diffusion), Section 3.1 Mode 1: AR Decoding].

For one request on a GB200, the combined way was up to 3.3 times as fast as writing from left to right, and 2.4 times as fast as a system with the drafter EAGLE-3 [Fu et al. 2026 (Nemotron-Labs-Diffusion), Section 6.5 Inference Efficiency]. The second comparison used another large model, Qwen3-8B [Fu et al. 2026 (Nemotron-Labs-Diffusion), Section 6.5 Inference Efficiency], so it does not compare the drafters alone. Because the same model drafts and verifies, each round needs two of its passes [Fu et al. 2026 (Nemotron-Labs-Diffusion), Section 4.2 SOL Evaluation on SPEED-Bench].

**To remember.** A model can draft for itself by diffusion, but each round then takes two passes of the full model, whereas a small drafter adds only its shorter drafting time. Compare such methods by tokens a second and not by tokens from a round.

## 7. Reading published speed-ups

**In short.** A speed-up is a ratio, and its value depends on the baseline as much as on the method. Many published values were measured by the authors of the method, often for one request at a time. They show that a method works in its setting, but they do not permit a ranking.

A statement such as “up to 6.5 times faster” leaves five questions open: faster than what, with which model on which hardware, at which load, on which task, and measured by whom.

The table lists results of the methods in this lecture under these headings, as of December 2026. In most rows, the developers of the method measured themselves. The third row was measured by the team of the engine, and the last by Reflection, the developer of Beam, which trained the drafter for its own model.

| Method                                             | Model and hardware                                              | Load and task                                             | Baseline                                                                                                 | Speed-up                                                                                                                       |
|:---------------------------------------------------|:----------------------------------------------------------------|:----------------------------------------------------------|:---------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------|
| Small separate drafter                             | T5-XXL, 11B, one TPU v4                                         | one request, translation and summaries                    | the program T5X                                                                                          | 1.4 [Leviathan et al. 2022, Table 2] to 3.4 [Leviathan et al. 2022, Table 2]                                                   |
| EAGLE-3 with a tree                                | four models of 8B to 70B, hardware not stated beside the result | one request, five tasks                                   | no drafter                                                                                               | 3.0 to 6.5 [Li et al. 2025c, Section 4.1 Effectiveness]                                                                        |
| EAGLE-3, three tokens, measured by the SGLang team | Llama 3.1 8B, one H100                                          | 2 to 64 requests, chat                                    | SGLang without a drafter                                                                                 | 1.82 to 1.32 [Li et al. 2025c, Table 3]                                                                                        |
| Scylla, adapted tree                               | Qwen2.5-72B, four H800s                                         | 1 to 64 requests, task not stated in the table            | own engine without a drafter                                                                             | 4.2 to 1.2 [Yan et al. 2025, Table 5]                                                                                          |
| Module of DeepSeek-V3                              | DeepSeek-V3, hardware not stated                                | own service, load not stated                              | without the module [Zhao et al. 2025a, 2.3. Increasing Inference Speed, ‘2.3.3. Multi-Token Prediction’] | 1.8 [DeepSeek-AI et al. 2024b, Section 5.4 Discussion, ‘5.4.3 Multi-Token Prediction Evaluation’] for each user (our reading)  |
| DSpark                                             | DeepSeek-V4-Flash, hardware not stated here                     | live traffic, at equal throughput                         | the module with one proposal                                                                             | 1.6 to 1.85 for each user [Cheng et al. 2026c, Section 5.4 Performance under Live User Traffic, ‘The Serving Pareto Frontier’] |
| DFlash 2                                           | Beam, 501B, four B300s                                          | 32 requests, greedy decoding, mathematics, code, and chat | no drafter                                                                                               | 1.89 to 2.75 [Team et al. 2026c, Section 4.6 Speculative Decoding, ‘4.6.5 Results’]                                            |

The rows cannot be ranked, for four reasons.

- **Load.** The highest value was measured for one request. The same method, with three tokens and no tree, gave a much smaller gain at 64 requests, and in another test with vLLM it had almost none at 56 (§3).
- **Baseline.** DSpark is compared with another drafter and not with decoding without one. Its smaller factor says nothing about its rank.
- **Task and sampling.** Code is easier to predict than chat. Greedy decoding usually leads to more accepted proposals than random sampling.
- **Quantity.** Some rows state the speed for one user, and others the throughput of the replica. The last row concerns decode alone, and most others do not say whether prompts are included. §3 showed how much they matter.

**To remember.** Before you use a published speed-up, find its baseline, model, hardware, load, and task. Then measure throughput and latency at your own load, with prompts, against the best configuration without a drafter.

## 8. Summary

**In short.** A drafter proposes several tokens, and the large model verifies them in one pass without changing its distribution. The method is fast as long as arithmetic is idle. The gain shrinks as the batch grows, most with short contexts and with prompts in the same passes. How much remains at full load has to be measured.

- **The rule.** A proposal is accepted with a probability that depends on the ratio of the two probabilities. A rejected one is replaced from what the drafter had underestimated. The result has the distribution of the large model, whatever the drafter proposes.
- **One user.** The gain is the number of tokens from a round divided by its duration in normal steps. With an acceptance rate of 0.8 and four proposals, our estimate is 2.4, and 1.7 with an acceptance rate of 0.6.
- **A batch.** Verification is almost free while the pass contains fewer tokens than the balance point allows, about 295 in the example. With four proposals this holds for up to 59 requests. In a full batch with short contexts the gain disappears by our estimate. With 25 ms more for each pass, a speed-up of 1.4 remains.
- **Prompts.** They use the same idle arithmetic. With the prompts of the example in the same passes, the estimated gain at 32 requests falls from 2.6 to 1.1, or to 2.0 if each pass takes 25 ms longer.
- **Drafters.** Acceptance, drafting time, and memory have to be considered together. Under equal conditions and after equal training, methods differ less than their publications suggest.
- **Length of the draft.** Verify many proposals for few users and few for many. Newer engines decide this at each step. In the measured case closest to our example, an adapted tree gained 1.22 with 64 requests, whereas our estimate for a similar case is 2.4.
- **Diffusion models.** They write blocks in a few long passes. Developers report large gains for single users. The answers come from another model and need an evaluation.

## 9. Open questions

- **How large is the gain in a service with prompts?** Few of the published measurements state whether prompts are included. We found no study that varies the batch, the context, and the share of prompts for a dense model with about 70 billion parameters.
- **How well can acceptance be predicted?** A scheduler is only as good as its estimates. One developer reports gains at high load, and one preliminary test found losses with another drafter.
- **Which drafter fits which model?** Results for mixtures of experts disagree on the best length, and the causes have not been separated.
- **Can diffusion models reach the quality and the full batch?** Both are needed before they can replace models that write from left to right in large services.

## 10. Check yourself

Use the values of the example: four H100s, 140 GB of weights, 140 GFLOP for each token, 10.45 ms for reading the weights, 0.10 ms for reading each cache of 4,096 tokens, and 1 ms for each drafted token. 295 tokens in one pass are free.

**Explain**

1.  The drafter gives the words A, B, and C the probabilities 0.3, 0.3, and 0.4, and the large model 0.6, 0.3, and 0.1. Which proposals can be rejected, what replaces them, and how often does A appear in the result?
2.  Why does a poor drafter not lower the quality of the answers, although it chooses the proposals?

**Estimate**

3.  A drafter has an acceptance rate of 0.6 and proposes three tokens. How many tokens does a round yield on average, and what is the speed-up for one user with a context of 4,096 tokens?
4.  100 requests with 4,096 tokens each are in decode, and the acceptance rate is 0.8. Calculate the speed-up with two proposals. Is the verification still free?

**Diagnose**

5.  A team adds a drafter. A single test user receives 2.5 times as many tokens a second. In service, with 400 requests of 1,024 tokens on each replica, the throughput falls slightly. Give the reason and two possible changes.
6.  A service gains a factor of 2.4 in a test with decode only and 1.1 with real traffic. The number of requests is the same. What do you check first?

**Decide**

7.  A paper reports 6.5 times the speed with its drafter, and another 1.6 times. Which information do you need before you prefer the first?
8.  A service writes long drafts of code for few users, who wait for each answer. A diffusion model is offered that is 4 times as fast as the present model with a drafter. What do you test before you decide?

Answers

1.  A and B are always accepted, because the large model gives them at least the probability of the drafter. C is accepted with 0.1 ÷ 0.4 = 0.25. In 100 cases C is proposed 40 times and rejected 30 times. Only A has a remainder, 0.6 − 0.3 = 0.3, so A replaces every rejected C. It appears 30 + 30 = 60 times, as the large model requires (§1).
2.  The probability of accepting a proposal and the replacement both depend on the probabilities of the large model. What the drafter proposes too often is rejected in exactly this proportion (§1).
3.  1 + 0.6 + 0.36 + 0.22 = 2.18 tokens. The round takes 10.55 + 3 = 13.55 ms, and the same tokens would take 2.18 × 10.55 = 23.0 ms without a drafter. The speed-up is 1.7 (§2).
4.  The pass contains 300 tokens, slightly more than 295, so the layers take 10.6 ms and the verification is almost free. With the caches it takes 20.6 ms, and with the drafting 22.6 ms, for 1 + 0.8 + 0.64 = 2.44 tokens. A normal step takes 20.5 ms. The speed-up is 2.44 × 20.5 ÷ 22.6 = 2.2 (§3).
5.  With 400 requests, a verification of five tokens for each contains 2,000 tokens, far above the balance point. The layers take 71 ms and the caches of the short contexts only 10 ms, so a round lasts 85 ms with the drafting. A normal step takes 24 ms, and 3.36 × 24.2 ÷ 84.8 = 0.96. Shorten the draft when the batch is large, or switch the drafter off above a certain load. A drafter with a higher acceptance rate also helps (§3, §5).
6.  Whether prompts are processed in the same passes, and how many tokens each pass contains. If the prompts already use the arithmetic, the verification is not free. Reuse of cached prompts or separate machines for them would change this (§3).
7.  Baseline, model, hardware, number of requests, task, sampling, and whether prompts are included. The larger factor may come from a single request on code against decoding without a drafter, and the smaller one from a full server against another drafter (§7).
8.  The quality on the service’s own tasks, the length of the answers, and the speed at the number of requests that really occur. A verification does not guarantee anything here, since the diffusion model is another model (§6).

## 11. Limits of the evidence

**Our calculations are estimates.** They assume peak rates, 1 ms for each drafted token, and an acceptance rate of 0.8 in every case. Measured steps for few requests took about five times as long as calculated in the two cases of Lecture 7.1 §2. In the engine of Scylla (§5), a step for one request took only 1.6 times as long as calculated for weights of two bytes, so the factor is not general. A fixed additional time in each pass favours speculation, and slower drafting reduces its gain (§3). With 25 ms more for each pass, no case of our table shows a loss. The direction of the effects agrees with the measurements in §3, but the limit of 295 tokens itself has not been measured for this model. For a similar model on other GPUs, the measured limit was 2.5 to 3 times as high as the calculated one (see Lecture 7.1 §12).

**Most measurements come from the developers of the measured method.** They chose the task, the load, and the baseline. The comparison under equal training is an exception in its method, although its authors also propose a drafter. It covers models with 4 and 8 billion parameters.

**The first papers are old.** The measurements on T5 and Chinchilla date from 2022 and 2023. They support the principle, and not the factors that a present engine reaches.

**Diffusion models change quickly.** §6 rests on reports of developers from 2025 and 2026. We did not find a test by others in our sources.

## Further reading

- Leviathan et al., *Fast Inference from Transformers via Speculative Decoding* (2022), sections 2 and 3: the rule, its proof, and the formula for the speed-up (Leviathan et al. 2022).
- Chen et al., *Accelerating Large Language Model Decoding with Speculative Sampling* (2023), sections 4 to 6: why scoring several tokens takes hardly longer, with measurements on a model of 70 billion parameters (Chen et al. 2023b).
- Sadhukhan et al., *MagicDec* (2024), section 3 and the appendix: the effect of batch and context, with measured times (Sadhukhan et al. 2024).
- Cheng et al., *DSpark* (2026), sections 3 and 5: a block drafter and a scheduler in a large service (Cheng et al. 2026c).
- Long et al., *When Does Better Acceptance Pay?* (2026), sections 4 and 6: six drafters under equal training (Long et al. 2026).
- The report on *DiffusionGemma* (2026), sections 3, 6, and 10: how a diffusion model is served, and its limits (Team et al. 2026f).

## References

- Arriola et al. 2025. Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models. https://arxiv.org/abs/2503.09573
- Cai et al. 2024a. Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads. https://arxiv.org/abs/2401.10774
- Chen et al. 2023b. Accelerating Large Language Model Decoding with Speculative Sampling. https://arxiv.org/abs/2302.01318
- Cheng et al. 2026c. DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation. https://arxiv.org/abs/2607.05147
- DeepSeek-AI et al. 2024b. DeepSeek-V3 Technical Report. https://arxiv.org/abs/2412.19437
- deepseek-ai/DeepInfer: doc/inference_deployment_qa.md. deepseek-ai/DeepInfer: doc/inference_deployment_qa.md. https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md
- Feng et al. 2026 (MMFlash). MMFlash: Faster Speculative Decoding for Vision-Language Models. https://arxiv.org/abs/2611.18482
- Fu et al. 2026 (Nemotron-Labs-Diffusion). Nemotron-Labs-Diffusion: A Tri-Mode Language Model Unifying Autoregressive, Diffusion, and Self-Speculation Decoding. https://arxiv.org/abs/2607.05722
- Leviathan et al. 2022. Fast Inference from Transformers via Speculative Decoding. https://arxiv.org/abs/2211.17192
- Li et al. 2024b. EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty. https://arxiv.org/abs/2401.15077
- Li et al. 2024d. EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees. https://arxiv.org/abs/2406.16858
- Li et al. 2025c. EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test. https://arxiv.org/abs/2503.01840
- Long et al. 2026. When Does Better Acceptance Pay? A Controlled Study of Speculative Decoding. https://arxiv.org/abs/2610.24993
- Malvankar et al. 2026. TableTune: Measured, Self-Correcting Draft-Length Tables for Dynamic Speculative Decoding. https://arxiv.org/abs/2610.38968
- MiniMax 2026, Forge V2.0. Forge V2.0: Cluster-Scale Agentic RL Systems and Algorithms Behind MiniMax M4. https://www.minimax.io/blog/forge-v2
- Ranjan et al. 2026 (Cohere). Why Speculative Decoding Works Better Than Predicted on Sparse MoE Models. https://arxiv.org/abs/2610.38981
- Sadhukhan et al. 2024. MagicDec: Breaking the Latency-Throughput Tradeoff for Long Context Generation with Speculative Decoding. https://arxiv.org/abs/2408.11049
- Team et al. 2026b. Kimi K3: Open Frontier Intelligence. https://arxiv.org/abs/2607.24653
- Team et al. 2026c. Beam Model Technical Report. https://arxiv.org/abs/2611.26358
- Team et al. 2026f. DiffusionGemma Technical Report. https://arxiv.org/abs/2608.00146
- Wu et al. 2025a. Fast-dLLM v2: Efficient Block-Diffusion LLM. https://arxiv.org/abs/2509.26328
- Wu et al., Fast-dLLM (ICLR 2026 poster page). Fast-dLLM: Training-free Acceleration of Diffusion LLM by Enabling KV Cache and Parallel Decoding. https://iclr.cc/virtual/2026/poster/10011631
- Yan et al. 2024. Decoding Speculative Decoding. https://arxiv.org/abs/2402.01528
- Yan et al. 2025. Scaling Laws for Speculative Decoding. https://arxiv.org/abs/2505.07858
- Zhao et al. 2025a. Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures. https://arxiv.org/abs/2505.09343
