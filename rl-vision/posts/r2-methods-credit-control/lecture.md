# Learning from steps and from finished images

Source: https://xserban.github.io/folia/rl-vision/posts/r2-methods-credit-control/ · Version 0.22 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Xue et al. 2025b, Table 2], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how the training of an image generator with a score can be made cheaper, what such a training aims at, and how a published speed-up is taken apart. The lecture builds on Lecture 1, whose small cases, words, and symbols it uses.*

## Introduction

Lecture 1 trained an image generator with a score. The method Flow-GRPO draws a group of images through ten random steps, scores the finished images, and makes every step of a good image more probable and every step of a poor one less probable. It works, and it is expensive: a repeated training for legible text took 416 processor hours [Xue et al. 2025b, Table 2] in the hands of another group.

Two properties of the method look wasteful. All ten steps of an image receive the same credit, although only some of them may have decided whether the image is good. And the images are drawn step by step with added noise only because the update needs a probability for every step, while users draw their images without that noise. Many studies since 2025 repair one of the two. The first family keeps the steps and *distributes the credit* better, or treats the steps more evenly. The second family *gives up the steps*. It looks only at finished images and trains with the loss that generators are trained with anyway.

Both families report large savings, from twice to fifty times. One study states a training that was 34.67 times faster [Xue et al. 2025b, Section 4.1 Main Results] than Flow-GRPO. The table behind this number also contains a longer run of the new method, which reached a higher score and took slightly more hours than Flow-GRPO had needed for the lower one. The factor of 35 therefore holds for the lower score only. For the higher one the table gives no factor, because Flow-GRPO did not reach it there. A student who wants to choose a method therefore needs two things, an understanding of what each method changes and the skill of taking such a number apart.

**Running example.** The lecture uses the two small cases of Lecture 1. Both are made up, and all values were chosen by us. In the first, a generator draws a shop sign with the word OPEN in two decisions, first the size of the letters and then the spelling. A program that reads text gives the reward: 0.6 for small letters, 0.8 for large ones, 1.0 for letters that fill the picture, and 0 for a misspelled word. In the second, the **small flow**, the image is a single number. It ends near 1.5 for the right word and near −1.5 for a misspelled one. The untrained flow gives the right word in 30% of its images, in ten steps, and a noise level of $a = 0.7$ turns it into a random sampler.

**Words and symbols** are those of Lecture 1. Time $t$ runs from 1 (noise) to 0 (image), and one step has the length $h$. The network predicts a velocity $v_\theta$. The *advantage* $A_i$ of image $i$ is its reward minus the mean of its group, divided by the standard deviation of the group. The *ratio* $\rho$ is the probability of a step under the present weights divided by its probability under the weights that drew it, and the clip limits it to the range from $1-\varepsilon$ to $1+\varepsilon$.

**Outline.** The first three sections belong to the family that keeps the steps. §1 asks which step deserves the credit, §2 why one limit does not suit all steps, and §3 what happens because training and use draw images in different ways. §4 explains how one can learn from finished images only and compares the noise of the two kinds of update. §5 asks which result such a training aims at, and what the starting noise has to do with it. §6 returns to rewards that have a gradient. §7 takes published speed-ups apart. Lecture 1 is assumed, in particular its §2 on the group comparison and its §5 on the random sampler.

**To remember.** Ask of every improved method which part of the training it changes: the credit, the size of an update, the way in which images are drawn, or the goal. Two methods that change different parts can often be combined, and a comparison of their speeds says little about either change.

## 1. Credit

**In short.** A single score arrives after the last step, and Flow-GRPO gives it to all steps alike. For a reward of right or wrong this is correct on average, but each single image credits steps that decided nothing. Several continuations from the same intermediate state show how much was still open there. In the small flow, continuations that separate after half of the steps nearly always end alike, so the late steps have little to learn. Published methods with better credit gain clearly in speed in some tests and little in the final score.

### Two decisions and one score

The sign is made in two decisions, and the expected reward can be followed from one to the next. Before the first decision it is 0.224. After large letters have been chosen it is 0.32, and after they have been spelled correctly it is 0.80. The choice of large letters has thus contributed 0.096, and the correct spelling 0.48.

> **Calculation.** Expected reward of the sign after each decision: Before the first decision: 0.60 × 0.2 × 0.6 + 0.35 × 0.4 × 0.8 + 0.05 × 0.8 × 1.0 = 0.224; After large letters: 0.4 × 0.8 = 0.32; After large letters, spelled right: 0.80. Misspelled: 0

The change of the expected reward caused by a decision is its **credit**. Flow-GRPO does not know these intermediate values. It gives both decisions the difference between the final reward and the average.

For a large and correct sign this common advantage is 0.80 − 0.224 = 0.576, six times what the choice of the size has earned. For a large and misspelled sign it is −0.224, and the choice of the size is blamed, although it was good. Over many signs both errors cancel. The average of the common advantage for the choice of large letters is 0.096, which is exactly its credit.

> **Calculation.** Average of the common advantage for the choice of large letters: Spelled right in 40% of the cases: 0.80 − 0.224 = 0.576; Misspelled in 60%: 0 − 0.224 = −0.224; Average: 0.4 × 0.576 − 0.6 × 0.224 = 0.096

This holds in general. A common score for all steps leads to the right update on average, as long as the score is compared with a mean that does not contain the image itself, since the effect of the other steps averages out. Counting the image in its own mean, as GRPO does, changes this only by a factor. Dividing by the standard deviation of the group does the same for each prompt if the reward has only two values, such as right and wrong, although the factor then differs between prompts. For such rewards, the price of the common score is *noise* and not a systematic error. More images reduce it, and better credit reduces it with the same number of images.

With other rewards and small groups, the division can favour the wrong outcome. Suppose that one outcome always has the reward 0.5, and that another, equally frequent one has 1.5 in 40% of the cases and 0 otherwise. The second earns more on average, 0.6. In groups of four, however, the first receives a mean advantage of 0.09 and the second one of −0.09. A rare high reward spreads the group, and the division then makes its advantage smaller. In groups of 24 the order is right.

### Several continuations from one state

The expected reward of an intermediate state can be measured. One stops at the state, draws several random continuations, and scores their final images. If they end differently, the steps after this state still decide something. If all of them end alike, the matter was settled before.

In the small flow, four continuations were drawn from a common state, 20,000 times for each state. If they separate at the start, all four receive the same reward in 30% of the cases. After two common steps it is 52%, after five 90%, and after seven 99%. The exact expected reward of each state gives the same picture from the other side. The first five steps, together with the starting noise, account for 87% of the variation of the reward, and the last three for less than 1%.

**Figure 1.** Late branches show little because the image is already decided. On the left, four continuations of one common path in the small flow. On the right, the share of the variation of the reward that the starting noise and each of the ten steps decide, with the steps after the branch in colour. *Try:* move the branch to step 7 and draw several new examples. Nearly all of them end four times alike. *Simplified:* one number instead of an image, a reward of 1 or 0, and an exact velocity.

The observation in real generators is similar. The authors of TempFlow-GRPO added noise at a single step of an otherwise deterministic path and measured how much a preference score varied. The variation was largest at the first steps [He et al. 2025a, Section 1 Introduction] and nearly zero at steps 6 to 8 [He et al. 2025a, Section 1 Introduction]. Lecture 1 explained the reason. The first steps settle the composition, and the later ones the details. Which steps are decisive thus depends on the reward. A score for sharp texture would place more weight on the late steps than a count of objects.

**To remember.** Before you credit single steps, draw a few continuations from each of many states of different age, and score them. The age from which they nearly always agree marks the end of the steps that can learn from this reward. The test needs a reward that is sometimes obtained and sometimes missed. If only 2% of the images are right, four continuations agree in about nine of ten cases from the start, because all of them fail.

### Three ways to measure the credit

**A branch at each step.** TempFlow-GRPO uses the measurement itself for the training. A path runs without noise up to one step, takes this step at random several times, and then continues without noise [He et al. 2025a, Section 4.1 Temporal Flow-GRPO, ‘4.1.1 Trajectory Branching for Process Rewards’]. The images differ only because of the one random step, so their rewards are compared for this step alone. A group consists of four starting noises with six branches each [He et al. 2025a, Section 5 Experiment].

**A tree.** Separate branches at every step need many images. A tree shares the common beginnings. A state is split at chosen steps into several children, the finished images are scored, and each common part receives an average over the images that grew from it. In a test of this kind, early splits raised the reward faster than late ones, in agreement with the small flow (box below).

Two methods with trees: BranchGRPO and TreeGRPO

BranchGRPO splits the state at chosen steps into several children [Li et al. 2025c, Section 3.2 Branch Rollout Algorithm, ‘Branch sampling’], and TreeGRPO works in the same way inside a window of random steps [Ding and Ye 2025, Section 4 Method]. BranchGRPO reports that early splits raise the reward faster than late ones [Li et al. 2025c, Section 4.4 Ablation Studies], in agreement with the small flow.

**How the rewards are passed back.** Four images grow from one tree with two pairs, and their rewards are 1, 0 and 1, 1. Each image first receives its advantage within the four. TreeGRPO gives a common part the weighted average of the advantages of its children [Ding and Ye 2025, Section 4.6 Leaf-to-Root Advantage Propagation], and the weights follow the probabilities with which the children were drawn [Ding and Ye 2025, Section 4.6 Leaf-to-Root Advantage Propagation]. With equal weights, the common part of the first pair receives −0.58 and that of the second 0.58.

> **Calculation.** Credits in a tree with the rewards 1, 0 and 1, 1: Mean of the four: 0.75. Standard deviation: square root of (0.25² × 3 + 0.75²)/4 = 0.433; Images: (1 − 0.75)/0.433 = 0.58 and (0 − 0.75)/0.433 = −1.73; Common part of the first pair: (0.58 − 1.73)/2 = −0.58, of the second pair: 0.58

BranchGRPO forms a weighted average of the rewards below each branch [Li et al. 2025c, Section 3.3 Reward Fusion and Depth-wise Advantage Estimation, ‘Reward fusion’] and then standardises the averages among all branches of the same depth [Li et al. 2025c, Section 3.3 Reward Fusion and Depth-wise Advantage Estimation, ‘Depth-wise normalization’]. With equal weights, the averages 0.5 and 1 become −1 and 1. The order is the same, but the early parts of the tree receive more weight.

In both cases the common beginning of the whole tree receives nothing, because the advantages of all its images add up to zero. Whether the beginning was good can only be seen by comparing several trees for the same prompt. TreeGRPO uses one tree for each prompt as its default, and a second one doubles the computation [Ding and Ye 2025, Section 6.3 Ablation Studies, ‘Tree Structure Analysis’].

**The gain.** The gain of BranchGRPO in the table of the next part depends on the setting with which it is compared. On three further preference scores it lies slightly below DanceGRPO with every step trained [Li et al. 2025c, Table 1] and slightly above its usual setting [Li et al. 2025c, Table 1], which needs no more time for an iteration. A faster variant follows in §7.

**To remember.** A tree compares only what grows from a common state. If the starting noise matters for your reward, use several trees for each prompt.

**An estimate for each step.** The network can guess the finished image from any intermediate state. The guess is scored, and each step is credited with the gain in this score from one step to the next. No branches are needed. The estimate has a weakness. The reward model sees a predicted image, which may look unlike the finished one, and at the noisiest states this prediction is blurred.

Credit from predicted images: Stepwise-Flow-GRPO

Stepwise-Flow-GRPO improves the guess of the finished image with five additional deterministic steps [Savani et al. 2026, Section 5.1 Stepwise Rewards], scores the result, and credits each step with the gain in this score from one step to the next [Savani et al. 2026, Section 5.2 Stepwise Policy Optimization]. In its measurement the gains are large at first and shrink towards the end [Savani et al. 2026, Section 5.2 Stepwise Policy Optimization].

The saving in the table of the next part already contains its additional work, since drawing the images takes 1.8 to 2.4 times as long [Savani et al. 2026, Appendix D Runtime Analysis]. Scoring the predicted images takes longer too, and with a large reward model this part dominates, 115 s instead of 49 s for each update [Savani et al. 2026, Appendix D Runtime Analysis] in one case.

The small difference in the final score, which the table also shows, does not hold for every reward. With a reward that consisted mostly of legible text, Flow-GRPO became unstable after about 500 updates while the new method went on improving [Savani et al. 2026, E.1 OCR Text Rendering].

**To remember.** An estimate for each step replaces the branches by additional work on each image. Count this work when you compare the times.

### What better credit is worth

In the small flow the exact credit is known, so its value can be measured. We compared the update from groups of eight images in two versions, once with the common advantage and once with the exact credit of each step. The measure is the mean of the update divided by its spread between groups. If the update changes the share of right words, the exact credit improves this measure from 1.85 to 2.00, which saves about a seventh of the groups. If it pushes the velocity in one constant direction, the measure rises from 0.53 to 2.35, and one group does the work of 19.

> **Calculation.** Groups needed for the same relative precision, common advantage against exact credit: Share of right words: (1.998/1.855)² = 1.16, so 1/1.16 = 86% of the groups suffice; Constant push: (2.345/0.534)² = 19

The difference has a simple cause. The share of right words influences the velocity only where the word is still open, and the late steps then contribute nothing, neither signal nor noise. A constant push acts at every step, and under the common advantage the late steps add much noise. A real network has millions of directions of both kinds, and nobody knows in advance to which kind the useful ones belong. The size of the gain can therefore only be measured in a training.

The published measurements are mixed. In the table, HPS and PickScore are learned scores of human preference, and GenEval is the checked composition of Lecture 1.

| Method                                  | Compared with                                  | Speed                                                                                           | Final score                                                                                                                             |
|:----------------------------------------|:-----------------------------------------------|:------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------|
| TempFlow-GRPO (He et al. 2025a)         | Flow-GRPO, numbers partly taken from its paper | GenEval 0.95 after 2,000 instead of 5,600 updates                                               | GenEval 0.97 after 3,800 updates, Flow-GRPO 0.95 after 5,600                                                                            |
| BranchGRPO (Li et al. 2025c)            | DanceGRPO, repeated by the authors             | 493 s for one iteration, DanceGRPO 698 s if it trains every step and 469 s in its usual setting | HPS 0.363, DanceGRPO 0.360 with every step and 0.353 in its usual setting                                                               |
| Stepwise-Flow-GRPO (Savani et al. 2026) | Flow-GRPO, repeated by the authors             | 20% to 40% fewer hours                                                                          | GenEval after training on PickScore: 0.71 against 0.68 with guidance, 0.60 for both without. Untrained 0.63 with guidance, 0.28 without |

The final scores differ far less than the speeds, as in the first [He et al. 2025a, Table 1], the second [Li et al. 2025c, Table 1], and the third row [Savani et al. 2026, Table 1]. All results come from the authors of the respective method, and we found no repeated trainings among them.

The two boxes above give what has to be counted beside these values. The advantage of the tree depends on how many steps the baseline trains. The estimate for each step needs more time for each image, and the small difference in its final score does not hold for every reward.

TempFlow-GRPO also tested its parts separately. Its largest gain, from 0.82 to 0.92 after 1,200 updates [He et al. 2025a, Section 5.2 Analysis], came from another change, a weight for each step that §2 explains. The branches added about 5%.

How three other methods set the credit

- **DeFlowCritic** trains a judge that scores noisy states directly [Khan et al. 2026, Abstract], built from the generator itself. It reports a tenfold speed-up [Khan et al. 2026, Section 4.2 Comparison with State-of-the-Art Methods, ‘Comparison with GRPO methods’], but the plain method in the same fast setting, without guidance and KL penalty, has the same relative time [Khan et al. 2026, Table 1]. The gain of the judge lies in unrewarded quality. The authors also find that it prefers images similar to its own training images [Khan et al. 2026, Section 4.3 Ablation Studies, ‘Critic’s preference on image quality’].
- **D3PO** trains on preferences between pairs and credits every step of the preferred image [Yang et al. 2023, Section 4.3 Direct preference for Denoising Diffusion Policy Optimization]. The credit is as uniform as in Flow-GRPO.
- **GCPO** joins several steps into one unit. It keeps the common advantage [Luo et al. 2025b, Section 2.2 Reinforcement Learning for Flow-matching-based Image Generation] and changes only the ratio, which becomes an average over the unit. It belongs to the question of §2.

**To remember.** A learned judge replaces many branches, and it brings its own taste. Test it on images that are good and unlike its training images.

#### Weights from probabilities in a large image (research level)

One of the two tree methods (first box of this section) weights the children of a branch by their probabilities. For a random step with $d$ values, the logarithms of the probabilities of two children differ by $\tfrac12(\lVert z_1\rVert^2 - \lVert z_2\rVert^2)$, where $z_1$ and $z_2$ are their noise draws. The variance of $\lVert z\rVert^2$ is $2d$, so the difference has a standard deviation of $\sqrt{d}$. An image of 512 by 512 pixels in Stable Diffusion 3.5 Medium has 65,536 values in its compressed form, which gives a standard deviation of 256. With such a difference, nearly all weight falls on one child, for a reason that has nothing to do with its reward. If a program averages the logarithms over the values of the image instead of adding them, the difference is about 0.004, and the weights are nearly equal. The paper does not say which of the two was done, and this calculation is ours.

In either case the weights do not help. The authors of this method argue that weighting reduces the variance by a factor called the effective sample size [Ding and Ye 2025, Section 5.1 Variance Reduction via Weighted Aggregation]. This number is largest for equal weights. A plain average over the children is therefore the best choice by the same argument. The authors of the other tree method tested both and found the opposite, a higher and steadier reward with weights from the probabilities [Li et al. 2025c, Section 4.4 Ablation Studies]. How they added up the logarithms over the image is not stated, so the test does not decide the question.

**To remember.** Probabilities of large images differ by enormous factors for reasons of chance. Do not use them as weights without checking how many samples keep a noticeable weight.

**To remember.** Better credit cannot create signal that the images do not contain. First make sure that the images of a group differ in their reward, then that the random steps lie where this difference arises, and only then refine the credit.

## 2. One limit for all steps

**In short.** The same change of the predicted velocity moves the probability of a late step far more than that of an early one, because late steps contain little noise. In Flow-GRPO with ten steps, the factor differs about ninefold between the second and the last step. One clip for all steps therefore holds back some of them and never touches others. Several methods put the steps on one scale. This speeds up the training in the published tests, and it does not repair a faulty reward.

### Why the late steps weigh more

A random step is a normal distribution around a centre that the network predicts. If the network changes, the centre moves. What matters for the probability is this movement in units of the spread of the noise. The same movement is nothing within a wide distribution and a great deal within a narrow one.

For the sampler of Flow-GRPO this can be written down. A change of the velocity by $\Delta v$ moves the centre by $h\,(1 + a^2/2)\,\Delta v$, and the spread is $\sigma_t\sqrt{h}$. Their quotient is

$$
\text{shift} = f_t \cdot \lVert\Delta v\rVert, \qquad f_t = \Big(1 + \frac{a^2}{2}\Big)\frac{\sqrt{h}}{\sigma_t}.
$$

The strength of the noise $\sigma_t = a\sqrt{t/(1-t)}$ falls towards zero at the end of the path, so the factor $f_t$ grows. With ten steps and $a = 0.7$, it is 0.19 for the second step and 1.69 for the last. The first step is a special case, because the formula for the noise is infinite at its beginning. With the convention of Lecture 1 its factor is 0.15. The same factor multiplies the gradient of the logarithm of the probability. In a plain average over the steps, the late steps thus receive the largest gradients.

> **Calculation.** Factor of the second and of the last of ten steps, a = 0.7: 1 + 0.7²/2 = 1.245, and the square root of the step length 0.1 is 0.316; At t = 0.9: strength of the noise 2.10, factor 1.245 × 0.316/2.10 = 0.19; At t = 0.1: strength of the noise 0.233, factor 1.245 × 0.316/0.233 = 1.69; Ratio of the two: 9

### What the clip then does

**Figure 2.** The same change of the velocity hardly moves the ratio at early steps and moves it strongly at late ones. The bars show the range that contains 95% of the ratios of each step, and the shaded band is the range allowed by the clip. *Try:* find a change of the velocity that suits the band at the second step, and look at the last one. Then put all steps on one scale. *Simplified:* one number instead of an image, and the same change of the velocity at every step, which a real update does not produce.

The clip has the same width at every step. In Figure 2, a change of the velocity that stays well inside the band at the first steps leaves it at the last ones. Early steps are then never limited, and late steps are limited most of the time. No single width can be right for both.

The small flow adds a second influence. If an update raises the share of right words from 30% to 40%, the ratio leaves the range from 0.8 to 1.2 in about 13% of the steps at $t = 0.6$, and in fewer than 1% at the last step. The factor is largest at the end, but the word is settled there, and the velocity no longer changes. How far a step moves is the product of both, the sensitivity $f_t$ and the change of the velocity at this time.

A network that is trained on millions of images also changes its velocity in the late steps. One study measured the gradients of Flow-GRPO and found them about 20 times larger at some steps than at others [Wang et al. 2025a, Figure 3]. In their measurement the clip cut only the final step, and only on one side [Wang et al. 2025a, Section 4.5 Analysis, ‘Clip Fraction’].

**To remember.** A setting that acts on all steps, such as a clip, a learning rate, or a penalty, acts on each of them with a different strength. Plot its effect step by step before you change it.

### Three remedies

The remedies change the scale and leave the reward and its credit alone.

| Method                                                     | Change                                                                                                 | Effect on the factor of a step  |
|:-----------------------------------------------------------|:-------------------------------------------------------------------------------------------------------|:--------------------------------|
| TempFlow-GRPO (He et al. 2025a)                            | the loss of each step is multiplied by the spread of its noise                                         | equal for steps of equal length |
| CPS, a sampler explained in a box of §3 (Wang and Yu 2025) | the division by the variance of the noise is left out                                                  | the early steps weigh most      |
| GRPO-Guard (Wang et al. 2025a)                             | the logarithm of the ratio is multiplied by the spread, and the loss divided by the length of the step | equal for all steps             |

The last column is our calculation from the formulas of the papers. It concerns the gradient.

TempFlow-GRPO gives each step a weight in proportion to its noise [He et al. 2025a, Section 4.1 Temporal Flow-GRPO, ‘4.1.2 Noise-Aware Policy Weighting’], and this weight brought its largest gain (§1). It multiplies the finished loss [He et al. 2025a, Section 4.1 Temporal Flow-GRPO, ‘4.1.2 Noise-Aware Policy Weighting’] and stands outside the clip, so the ratios of its steps remain as unequal as before, and one clip still does not suit them all. The other two methods change the ratio itself.

The box describes what these two changes did in the trainings of their authors. The authors of the third method in the table also measured unrewarded quality. After training on composition, the new scale made the loss of this quality smaller and did not remove it. They state that the method cannot remove exploitation that comes from the reward itself [Wang et al. 2025a, Section 5 Conclusion and Limitation, ‘Limitation’].

What a new scale did in the trainings: CPS and GRPO-Guard

CPS, the second row of the table, does not converge without its change [Wang and Yu 2025, Figure 10]. Applied to Flow-GRPO, the same change made the training faster at first and led to a similar final result [Wang and Yu 2025, Appendix D Ablation on the logprob].

GRPO-Guard reduced the spread of the gradients from 20-fold to 2.5-fold [Wang et al. 2025a, Figure 3].

GRPO-Guard also examined what the training costs in unrewarded quality. It combined three preference scores into one, with the value 1.00 for the untrained model. After training on GenEval, Flow-GRPO stood at 0.84 and GRPO-Guard at 0.89 [Wang et al. 2025a, Table 1], at nearly the same rewarded score. The new method avoided about a third of the loss, and after this training both models are worse than the untrained one on these scores. Other rewards gave a better picture on the same generator. After training on legible text the value was 0.88 for Flow-GRPO and 0.99 for GRPO-Guard [Wang et al. 2025a, Table 1], and after training on PickScore, a relative of the three scores, both stood above the untrained model, at 1.16 and 1.20. The two runs also differed in the learning rate and in the width of the clip.

> **Calculation.** How much of the loss was avoided: Loss of Flow-GRPO: 1.00 − 0.84 = 0.16. Loss of GRPO-Guard: 1.00 − 0.89 = 0.11; Avoided: 0.05/0.16 = 31%

**To remember.** A common scale makes the updates more even. Whether unrewarded quality is kept has to be measured for each reward.

### Is the clip needed at all?

One study compared the same training with and without a clip. With a clip GenEval reached 0.94, and three variants without it about 0.96 [Choi et al. 2026, Section 4.3 Further Discussion]. The clipped version was trained once and also differed in the division by the standard deviation, so 0.02 is not a reliable difference. The study used the update from finished images (§4), which has only one ratio for each image. It shows that the clip can be omitted there. It does not answer whether a clip with the right scale helps the methods of this section.

Why the average ratio is 1 and most ratios are below 1

The logarithm of the ratio of a step is $s z - s^2/2$, where $s$ is the shift from above and $z$ the noise draw in the direction of the shift. Its mean is $-s^2/2$, and half of all ratios are below $\exp(-s^2/2)$. The average of the ratio itself is exactly 1, since a few large values balance the many small ones. GRPO-Guard describes the negative mean of the logarithm [Wang et al. 2025a, Section 3.2 Analysis and Solution, ‘3.2.1 Inherent Distributional Anomalies’] as a cause of one-sided clipping and adds a term that removes it [Wang et al. 2025a, Section 3.2 Analysis and Solution, ‘3.2.2 Regulated Clipping’].

For a small shift the asymmetry is negligible, because $s^2/2$ is then much smaller than $s$. A clip range of 0.0001 corresponds to a shift of this size, if the logarithms of all values of the image are added. If a program averages them, the same clip allows a far larger shift, and the asymmetry becomes important. With 65,536 values, half of the ratios have left the range when the shift reaches 3.6. The papers do not state which convention they use. This may explain why a range of 0.0001 works for images, while 0.2 is common for language models. The explanation is ours.

**To remember.** A clip range is a number without meaning until it is known whether the program adds or averages the logarithms over the image.

#### Derivation of the factor (research level)

Lecture 1 gives the centre of a random step as $x_t - h\,[v_\theta + \tfrac{\sigma_t^2}{2t}(x_t + (1-t)v_\theta)]$. Its derivative with respect to $v_\theta$ is $-h\,(1 + \tfrac{\sigma_t^2(1-t)}{2t})$. Inserting $\sigma_t^2 = a^2 t/(1-t)$ makes the second term equal to $a^2/2$ at every time. Division by the spread $\sigma_t\sqrt{h}$ gives $f_t$. TempFlow-GRPO finds the same dependence on time [He et al. 2025a, Section 4.2 Policy Gradient-Based Theoretical Justification].

For a clip with the half-width $\varepsilon$, the change of the velocity that is allowed at time $t$ is about $\varepsilon/f_t$. Multiplying the logarithm of the ratio by $\sigma_t\sqrt h$, as the last method of the table does, replaces $f_t$ by $h\,(1 + a^2/2)$. This is the same for all steps if they have the same length. The remaining $h$ is the reason for the division by the length of the step.

**To remember.** Put the steps on one scale before you compare clip ranges or learning rates. This removes an accident of the noise schedule, and it cannot tell a good reward from a poor one.

## 3. Training and use

**In short.** During the training a flow model draws images with noise in few steps, and users draw them without noise in more steps. The scored images are therefore not quite those that users see. Confining the noise to a few steps narrows this gap and saves computation, and samplers with a more careful treatment of the noise narrow it as well. The noise should lie in the steps that decide the reward.

### Two samplers

Flow-GRPO trains with ten random steps and tests with 40 deterministic ones [Liu et al. 2025b, B.3 Hyperparameters Specification]. Lecture 1 showed that both samplers agree only for small steps. With ten steps there is a difference, and it can be seen. One group describes visible noise in the training images [Wang and Yu 2025, Abstract]. Another describes training images that become blurred when more noise is added [Guo et al. 2026b, Abstract]. The two groups disagree about the kind of fault, and both present a remedy of their own. They agree that the reward judges images that differ from those of the final use.

The consequence is a reward for the wrong thing. The training can learn to compensate faults of the noisy sampler, which no user ever sees. A score that rises on the training images proves little, therefore, until it has been measured with the sampler of the final use.

**To remember.** Report every score with the sampler, the number of steps, and the guidance weight that users will have. Report the score of the training images beside it, since a growing distance between the two is a warning.

### Randomness in a few steps

The update needs random steps, but not all steps have to be random. MixGRPO uses noise and training only inside a window of steps, and draws the others without noise [Li et al. 2025b, Abstract]. The window begins at the early steps and moves to later ones during the training. The authors report that a window that stays at the early steps does nearly as well [Li et al. 2025b, Section 3.2 Sliding Window as Optimized Timestep Scheduler].

The small flow shows why the place of the window matters. We trained it 100 times for each setting, with 60 updates of 24 images each, and averaged the contributions over the random steps. With noise in all ten steps the share of right words rises from 30% to 85%. With noise only in the first four steps it reaches 92%, in steps four to seven 94%, and in the last four 46%. The last steps can hardly learn, because the word is already decided when their noise arrives.

The saving comes from the update. In MixGRPO, the whole path is still computed for each image, but only four steps are trained. One iteration took 149 s instead of 291 s [Li et al. 2025b, Table 1] with DanceGRPO in its usual setting. The same table contains DanceGRPO with only four trained steps, at 150 s [Li et al. 2025b, Table 1]. The time was thus saved by training fewer steps, whatever the method, as a comparison of the three values shows.

> **Calculation.** Time for one iteration, divided by the 149 s of MixGRPO: DanceGRPO with 14 trained steps: 291/149 = 2.0; DanceGRPO with 4 trained steps: 150/149 = 1.0

According to the paper, the trainings of this comparison used several preference scores together [Li et al. 2025b, Section 4.1 Experiment Setup], and HPS is one of them. At equal time, MixGRPO reached an HPS score of 0.369 and DanceGRPO 0.334, with the untrained model at 0.313. This is the real advantage of the method in this experiment, and it includes a changed sampler inside the window. Training fewer steps with the old method was not free. DanceGRPO reached 0.356 with 14 trained steps [Li et al. 2025b, Table 1], so about half of its gain was lost with four.

> **Calculation.** Gain in HPS that is left with fewer trained steps: 14 steps: 0.356 − 0.313 = 0.043. 4 steps: 0.334 − 0.313 = 0.021; 0.021/0.043 = 49%

Further savings in the update

- **JAGG** computes the exact gradient of the network only at the two ends of a group of steps and interpolates between them [Ding et al. 2026, Abstract]. The time for a training step fell by 17% to 18% [Ding et al. 2026, Conclusion].
- **Faster samplers** become possible outside a window of random steps. A variant of MixGRPO draws its images in eight evaluations instead of 25 and needs 83 s for an iteration [Li et al. 2025b, Table 1]. Its HPS score of 0.357 is below the 0.369 of the slower version.

**To remember.** Before a new method is introduced to save time, train fewer steps with the old one and measure again. Every method of this section has to be compared with this. Compare the scores as well as the times, since fewer trained steps can also mean a smaller gain.

### Samplers that keep the amount of noise

The usual random step adds more noise than the next step expects when the step is long [Wang and Yu 2025, Section 4.2 Flow-SDE is not Coefficients-Preserving Sampling]. A random step can also be built differently, so that exactly the expected amount remains. Two such samplers are described in the box.

In a comparison of both with the usual sampler, the gains in the rewarded score were small for legible text. The differences were larger in properties that were not rewarded. With the visual quality of videos as the reward, the amount of motion fell after every training, but by very different amounts. The sampler of the training can apparently decide how much motion survives. This is one experiment, by the authors of the method that kept the most motion.

Two samplers that keep the amount of noise: CPS and LC-GRPO

CPS takes the present state apart into the predicted image and the predicted noise, replaces a part of this noise by a fresh draw, and puts both together again with exactly the amount of noise that the next step expects (Wang and Yu 2025). LC-GRPO first makes the ordinary deterministic step and then corrects the result with a small random movement towards more probable states [Guo et al. 2026b, Abstract]. This costs two evaluations of the network in each step.

For legible text, the gains in the rewarded score are small. The study of LC-GRPO reports 0.914 for Flow-GRPO, 0.935 for CPS, and 0.960 for its own method [Guo et al. 2026b, Table 1], with a different noise level and penalty for each. The competitors were also trained with twice as many steps, and the better result was reported [Guo et al. 2026b, Section 5.1 Experimental Setup, ‘Fair Comparison on Computation’], so that the computation is comparable.

The differences are larger in properties that were not rewarded. In the same table, ImageReward was 0.83 for the untrained model, 0.94 after Flow-GRPO, 0.75 with CPS [Guo et al. 2026b, Table 1], and 1.00 with LC-GRPO.

On the video generator HunyuanVideo, the reward was the visual quality. It rose from −0.368 [Guo et al. 2026b, Table 2] to −0.205 with DanceGRPO [Guo et al. 2026b, Table 2], −0.276 with CPS [Guo et al. 2026b, Table 2], and 0.063 with LC-GRPO. The amount of motion was measured separately. It was 52.8 for the untrained model, 12.5 after DanceGRPO, 19.4 with CPS, and 45.8 with LC-GRPO [Guo et al. 2026b, Table 2].

LC-GRPO did not lead in every column. The agreement of the video with the text fell from 1.247 to 1.151, whereas it rose to 1.312 with DanceGRPO, and the learned score of motion quality was highest with CPS.

**To remember.** Compare samplers by the properties that were not rewarded, and not only by the reward.

### No random steps at all

If the noise exists only for the sake of the probability of a step, a method that needs no such probability can draw its images as users do, without noise, with any number of steps and any solver. Training and use then agree. This is the starting point of the second family.

**To remember.** Place the noise where the reward is decided, use as little of it as the learning permits, and test without it.

## 4. Learning from finished images only

**In short.** A second family of methods never asks how an image was drawn. It adds noise to the finished image, as in the original training of the generator, and trains the network with the original loss, with a positive weight for good images and a negative one for poor ones. The images can then be drawn without noise. Whether this update is less noisy than the step-by-step one depends on the reward, on what the network has to learn, on the noise level and the choice of the steps, and on the number of noise draws for each image. In our small tests at equal cost, finished images lead for a reward of right or wrong, if all steps are trained as they come. For a reward on a detail, the steps lead slightly at the noise levels 0.7 and 1.4, but not with little noise. Several studies report large savings in hours. The method needs care when the images were not drawn by the network that is trained.

### The original loss with a sign

A flow model is trained on finished images $x_0$. A random time $t$ and a noise image $x_1$ are drawn and mixed to $x_t = (1-t)x_0 + t x_1$, and the network learns to predict the velocity $x_1 - x_0$ from the mixture (see Lecture 1 §3). After such a training on an image, the generator draws similar images more often. This suggests a simple use of a reward. Generate a group of images, compute their advantages, and minimise

$$
\mathcal{L}(\theta) = \sum_i A_i \;\mathbb{E}_{t,\,x_1}\Big[w(t)\,\big\lVert v_\theta(x_t,t) - (x_1 - x_0^{\,i})\big\rVert^2\Big].
$$

A good image has a positive advantage, and the network is trained towards it. A poor image has a negative one, and the network is trained away from it. The function $w(t)$ weights the times. The probabilities of the steps have disappeared, and with them the need for random steps.

The formula can also be read as the policy gradient of Lecture 1 with another estimate of the probability. The probability of a finished image cannot be computed cheaply, but the loss of the original training, with a suitable weight, approximates its negative logarithm [Choi et al. 2026, Section 3.2 Keystone in Diffusion RL: Likelihood Estimation]. Raising the probability of a good image and lowering its loss are then nearly the same thing. In practice, the weight is often chosen by trial, and the relation holds only roughly.

A negative advantage contains a danger. The distance between two velocities can grow without limit, so a poor image can push the network arbitrarily far. Every method of this family therefore has a term that ties the network to an earlier state.

**AWM**, Advantage Weighted Matching, uses the formula nearly as it stands, with the signed advantage as a weight [Xue et al. 2025b, E.3 Reward Weighted Regression] and a penalty for the distance from a slowly changing copy of the network. Each finished image is used with six draws of time and noise [Xue et al. 2025b, Section 4 Experiments]. **DiffusionNFT** arrives at a similar loss from another idea. It defines a velocity for good images and one for poor ones, on opposite sides of the present velocity, and fits both (Zheng et al. 2025a). Without the part for the poor images, the training collapsed almost at once [Zheng et al. 2025a, Section 4.4 Ablation Studies].

The small flow can be trained in this way. We drew groups of 24 words with the deterministic sampler, used each word with one draw of time and noise, and never computed a probability of a step. After 60 updates the share of right words was 87% with a learning rate of 0.05, and 95% with 0.1, averaged over 100 trainings each. No random step was needed.

The two velocities of DiffusionNFT, and what they amount to

The reward is brought to the range from 0 to 1 and read as the probability that the image is a good one [Zheng et al. 2025a, Section 3.1 Problem Setup, ‘Online RL’]. Let $v^{\text{old}}$ be the velocity of the network that drew the images and $b$ a strength (the paper calls it $\beta$, a letter that stands for the KL penalty in this series). The two velocities are

$$
v^{+} = v^{\text{old}} + b\,(v_\theta - v^{\text{old}}), \qquad v^{-} = v^{\text{old}} - b\,(v_\theta - v^{\text{old}}).
$$

The loss fits $v^{+}$ with the weight $r$ and $v^{-}$ with the weight $1-r$ to the velocity $u = x_1 - x_0$ of the noised image. Expanding the squares, with $A = 2r - 1$, gives, up to a constant,

$$
b^2\,\lVert v_\theta - v^{\text{old}}\rVert^2 + 2bA\,(v_\theta - v^{\text{old}})\cdot(v^{\text{old}} - u).
$$

The first term holds the network near its old state. The second moves it towards the images with positive $A$ and away from the others. Near the old state its gradient is that of AWM up to a factor. The expansion is ours. It shows that the two methods differ in how they hold the network back, and hardly in what they learn from the images.

DiffusionNFT is often called free of likelihoods. This is right in the sense that no probability of a step is computed.

**To remember.** When two methods arrive at similar results by different arguments, write out both losses and compare the gradients. The remaining differences are the ones to test.

### Which update is less noisy?

The step-by-step update learns by comparing the random draws of the steps with the reward, as if one shook the generator and watched when the result became better. The update from finished images compares images directly with the prediction of the network. One might expect that the second is always less noisy. We tested this in the small flow.

We drew 5,000 groups of eight words, computed the update of each group in both ways, and counted how often it pointed in the wrong direction. The second number is the mean of the update divided by its spread. Two directions were examined. In the first, the parameter is the share of right words, as in all trainings of the small flow. In the second, it moves the velocity by the same amount everywhere. This is the constant push of §1.

The first row reads as follows. With the common advantage and little noise, $a = 0.3$, the update for the share of right words points the wrong way in 15% of the groups, and its mean is 0.84 times its spread. For the constant push it points the wrong way in 37%. A larger second number means a more precise update.

| Update from a group of eight            | Share of right words: wrong way, mean/spread | Constant push: wrong way, mean/spread |
|:----------------------------------------|:---------------------------------------------|:--------------------------------------|
| Common advantage, a = 0.3               | 15%, 0.84                                    | 37%, 0.24                             |
| Common advantage, a = 0.7               | 1%, 1.85                                     | 28%, 0.53                             |
| Common advantage, a = 1.4               | below 1%, 2.33                               | 21%, 0.75                             |
| Common advantage, a = 0.7, 40 steps     | below 1%, 2.11                               | 32%, 0.39                             |
| Finished words, one new noise for each  | 1%, 1.33                                     | 9%, 1.19                              |
| Finished words, ten new noises for each | below 1%, 2.74                               | below 1%, 2.30                        |

In the first direction, the step-by-step update is more precise than the update from finished words with one draw, if the noise level is 0.7 or higher. With little noise in the steps the order is reversed. In the second direction, the finished words win clearly at every noise level. Up to $a = 1.4$, more noise in the steps helps the step-by-step update in both directions. At $a = 2$, the value for the first direction falls again, to 1.77. More steps help it in one direction and harm it in the other.

The two rows for finished words show another point. A finished image can be used with several new draws of time and noise, and each draw costs one evaluation of the network, as one step of the path does. Ten draws and ten steps thus cost about the same in the update. At this equal cost the finished words gave the more precise update in every setting of the table.

**The limits of this advantage.** The table has a reward of right or wrong, and it uses all steps as they come. Two further tests change this.

In the first test the reward asks for a detail. It is 1 if the number lies within 0.2 of the place of its word, and the update changes the width of the words. The table gives the mean of the update divided by its spread, at equal cost. In both columns, the noise level is that of the sampler that drew the words.

| Noise level, reward on a detail | Step-by-step update, ten steps | Finished words, ten new noises for each |
|:--------------------------------|-------------------------------:|----------------------------------------:|
| a = 0.3                         |                            0.7 |                                     1.2 |
| a = 0.7                         |                            1.3 |                                     1.2 |
| a = 1.4                         |                            1.5 |                                     1.3 |

At the noise levels 0.7 and 1.4, the step-by-step update is slightly more precise. This agrees with §1, where the late steps matter for details. With little noise the finished words lead clearly.

In the second test the step-by-step update uses the means of §2 and §3. All steps are put on one scale, and only the first five are trained, at $a = 0.7$. It is then as precise as the update from five draws for each word, which costs the same, with 2.3 against 2.3 for the share of right words and 2.1 against 1.9 for the constant push. The draws can be improved as well. If their times are placed where the word is decided, between 0.5 and 0.95, the finished words lead again, with 2.8 to 2.9 in both directions.

Finished images thus lead when the reward is decided early and the steps are used without a choice. For a reward on details, or against well-chosen steps, the order can change. The two families can be compared fairly only if both are tuned.

**Figure 3.** Which update is less noisy depends on what has to be learned. Each strip shows the updates from 5,000 groups of eight words, divided by their mean, so that 1 is the correct value and everything below 0 points the wrong way. *Try:* change the direction from the share of right words to a constant push, and compare the noise levels. *Simplified:* one number instead of an image, a reward of right or wrong, one trained parameter at a time, and an exact velocity.

What does the comparison support? It shows that no general order exists and that the reward, the weights of the steps, and the number of draws belong to every such statement. It does not show how large the difference is in a real generator, where the useful directions are unknown.

One study measured it there. For Stable Diffusion 3.5 Medium and a preference score, the step-by-step update had 13.8 times the variance [Xu et al. 2026b, Section 4.1 Settings, ‘Direct bias–variance measurement’] of the update from finished images, with four prompts, 40 steps, and more noise than Flow-GRPO uses [Xu et al. 2026b, Section 4.1 Settings, ‘Direct bias–variance measurement’]. This resembles our second direction more than the first. The authors also found that less variance was not sufficient. With its original weights for the times, the less noisy update became unstable and failed [Xu et al. 2026b, Section 4.1 Settings, ‘How the variance-reduction trick works’], and it became faster only with other weights.

**To remember.** Use each finished image with several draws of time and noise, since one more draw costs less than a new image. Finished images are the first candidate if the reward is decided early in the path. For a reward on details, test both families. Do not choose a method because of a measured variance alone. Look at the training curve at equal cost.

### What saves the hours

In a study by Choi and others, most of the saving appears only when finished images are drawn without noise. The study separated the parts that the methods change at once: the loss, the estimate of the probability, and the way of drawing images. In their table for GenEval, one and the same loss reached 0.92 with random steps and the step-by-step estimate [Choi et al. 2026, Table 1], 0.90 with random steps and the estimate from finished images [Choi et al. 2026, Table 1], and 0.96 with deterministic images and that estimate [Choi et al. 2026, Table 1]. For this loss, the change of the estimate alone did not raise the score. What helped was that it permits images without noise.

The result is not the same for every loss. For two other losses the two ways of drawing differed by 0 and by 0.02. Where the difference was 0, four of the five scores that were not rewarded were even higher with random steps, for example ImageReward with 1.35 [Choi et al. 2026, Table 1] compared with 1.26 [Choi et al. 2026, Table 1]. Guidance matters as well. The step-by-step version of the first loss reached 0.95 when it was trained with guidance [Choi et al. 2026, Table 1].

The main result of the authors concerns the loss itself. With finished images drawn without noise, four different losses ended between 0.94 and 0.96, and the authors conclude that the choice of the loss matters little [Choi et al. 2026, Section 4.2 Main Results]. They name the estimate as the decisive factor [Choi et al. 2026, Abstract]. In their comparison of speed, most of the saving appears only together with the noiseless images: up to a score of 0.95, the new estimate was 4.68 times faster than Flow-GRPO with them and 1.24 times faster with random steps [Choi et al. 2026, Section 4.2 Main Results].

The authors explain the saving by the number of steps. Random drawing needs about four times as many evaluations of the network, 40 steps in place of ten [Choi et al. 2026, Section 4.2 Main Results]. The paper says there that both ways need a similar number of training prompts [Choi et al. 2026, Section 4.2 Main Results]. The two factors above therefore hardly count prompts, and probably count hours.

The hours differ more than the scores. The variant with finished, deterministic images needed 90 hours in the mean of three trainings [Choi et al. 2026, Table 9] to reach a GenEval score of 0.95. For Flow-GRPO the study gives 423, a single value without further description, which is 4.7 times as many. The authors’ own step-by-step version needed 750 hours and ended at 0.93. The comparison is one of the best available, and its limits are visible: Flow-GRPO trains with guidance and the new variant without it, and the two step-by-step versions differ by nearly a factor of two between themselves.

> **Calculation.** Hours for a GenEval score of 0.95: 423/90 = 4.7

### A condition that is easily broken

The advantage subtracts the mean of the group. For the step-by-step update this is allowed, since the random draws of the steps have the mean zero under the weights that drew them. If a group serves for several updates, the ratio of Lecture 1 §5 preserves this property, as long as the clip does not act. For finished images the argument needs one more condition. The velocity of the network that is trained must be the velocity of the images that were drawn. A recent analysis shows that otherwise subtracting the mean adds a drift that pushes the network away from these images [Luo 2026, Section 3.4 Theoretical Analysis].

Three common situations break the condition. Images are drawn with guidance, while the network is trained without it. Images are collected once and used for a long time. Or they come from another model. In the experiments of this study, DiffusionNFT with a fixed set of images fell below the untrained model, to 0.52 against 0.63 on GenEval [Luo 2026, Section 4.3 Offline RL and Diagnostic Analysis]. With guided images the competing methods reached 0.70 to 0.76 for legible text [Luo 2026, Section 4.2 Online Reinforcement Post-Training] and the authors’ method 0.96. Without guidance the competing methods did learn the text, with an accuracy of 0.97 and a loss of image quality [Luo 2026, Section 4.2 Online Reinforcement Post-Training]. The method of the authors trains a second network that follows the velocity of the images actually drawn. All these experiments were made by the authors, who compare their own method with others, and the text available to us gives most values only in sentences.

Users of Stable Diffusion 3.5 draw their images with guidance. A method that must be trained without it leaves two possibilities. The trained network is used without guidance, which halves the cost of an image, or guidance is added afterwards, and its effect has to be tested again. §7 shows how much this choice changes a comparison.

**To remember.** Before you train on finished images, ask who drew them. If it was not the present network with the present guidance, fresh images or a correction are needed.

#### From random draws to a regression (research level)

The relation between the two updates can be calculated for the noise level $a = \sqrt2$, an exact velocity, and small steps. By §2, step $k$ contributes $-A\,f_t\,z\cdot\nabla_\theta v_\theta$ to the step-by-step update, where $z$ is its random draw. Given the state $x_t$ and the finished image $x_0$, the draw is not free any more. At this noise level the random sampler is the time reversal of the mixing with noise (§5), so the mean of the next state, given both, is the one that belongs to the velocity $u = \bar{x}_1 - x_0$, where $\bar{x}_1 = (x_t - (1-t)x_0)/t$ is the noise contained in $x_t$. Therefore

$$
\mathbb{E}[z\mid x_t, x_0] = -f_t\,(u - v_\theta), \qquad -A\,f_t\,\mathbb{E}[z\mid x_t,x_0]\cdot\nabla_\theta v_\theta = -\tfrac{1}{2}A\,f_t^{\,2}\;\nabla_\theta\lVert v_\theta - u\rVert^2 .
$$

With $a = \sqrt2$, $f_t^2 = 4h/\sigma_t^2 = 2h\,(1-t)/t$. The sum over the steps is the gradient of the signed loss with the weight $w(t) = (1-t)/t$, taken along the path. The update from finished images thus replaces each random draw by its mean, given the image that resulted. The part of the draw that did not influence the image disappears, and with it a part of the noise of this step. The study with the 13.8-fold variance reaches the same connection in general form [Xu et al. 2026b, Abstract].

The mean of a quantity never varies more than the quantity itself, so in each single step the noise becomes smaller. For the sum over a path this does not follow. The random draws of different steps are independent and partly cancel, whereas their means all depend on the same finished image and add up. In the small flow with 200 steps, the sum of the means along one path has about three times the variance of the step-by-step update for the share of right words, and nearly five times for the constant push. The gain appears when each finished image is used with many *fresh* noises. In this limit the update is the mean of the step-by-step update, given the finished images, and it cannot be noisier. With few draws either order is possible. The table above uses $w(t) = 1$ and not the weight of this derivation, so its order does not follow from it.

**To remember.** At $a = \sqrt2$, with small steps, an exact velocity, and matching weights, both families follow the same gradient on average. The first estimates it from the random draws, the second from the finished image. At other noise levels the times receive different weights. Choose by cost, by the noise that remains, and by whether the images come from the trained network.

## 5. The goal of the training

**In short.** A training with a KL penalty has a goal that can be calculated before it begins. The usual step-by-step penalty reaches this goal only if the generator forgets its starting noise on the way. With little noise in the steps, every starting noise is improved separately, and the training stops short of the goal. Every noise level forgets the start in the limit of very small steps, but only slowly if it is low. One particular noise level, called memoryless, forgets it at once, and it is the only one at which the trained network leads to the same goal in every other sampler. This needs many small steps.

### A goal that can be calculated

Lecture 1 §2 trained the sign with a KL penalty of weight $\beta$. The best compromise between reward and penalty multiplies the share of each outcome in the untrained model by $\exp(r/\beta)$ and rescales the shares to a sum of 1. In a formula, with $p_{\text{ref}}$ for the untrained model,

$$
p^{*}(x_0) \;\propto\; p_{\text{ref}}(x_0)\,\exp\!\big(r(x_0)/\beta\big).
$$

In the small flow, a right word has the reward 1 and a misspelled one 0. With $\beta = 0.5$ the goal is a share of 76% right words.

> **Calculation.** Goal of the training with β = 0.5: Weight of the right word: 0.30 × exp(2) = 2.22. Weight of the misspelled one: 0.70; Share: 2.22/(2.22 + 0.70) = 0.76

A weight of the penalty is therefore a statement about the final distribution. A training that ends elsewhere has not converged, or it pursues another goal than the formula. The second case is less known, and it concerns every method that penalises the steps of a path.

### The starting noise as an obstacle

The step-by-step penalty compares the trained with the untrained generator *from the same starting noise*. A generator that is trained with it can change what happens after the start. It cannot change how often each start is drawn.

Without random steps, each start of the small flow leads to one word. The starts that lead to a misspelled word do so with certainty, and exponential weighting of a certain outcome changes nothing. The share stays at 30%, whatever the reward. With a little noise, a start has a certain probability $q$ of the right word, and the training can raise it to the goal that belongs to this $q$. From the start −1, ten steps with $a = 0.7$ lead to the right word in 17% of the untrained runs, and the goal for this start is 60%. From the start 2 the values are 60% and 92%. The common goal of 76% would be right for neither of them.

> **Calculation.** Two starts, each trained to its own optimum: From −1: 0.17 × 7.39/(0.17 × 7.39 + 0.83) = 0.60; From 2: 0.60 × 7.39/(0.60 × 7.39 + 0.40) = 0.92

For all starts together, the result is the average of these separate goals, and this average is lower than the common goal. In ten steps the small flow reaches 29% without noise (one point less than 30% because of the coarse steps), 51% with $a = 0.3$, and 73% with $a = 0.7$. The authors of Adjoint Matching described this effect as a bias that comes from the starting noise [Domingo-Enrich et al. 2024, Section 4.2 The initial value function bias problem] and noted that without random steps such a training has no effect at all [Domingo-Enrich et al. 2024, Section 4.2 The initial value function bias problem]. An earlier study solves the problem by training the distribution of the starting noise as well [Uehara et al. 2024, Section 5.1 Stochastic Control Formulation].

A test on images shows that the effect can be large. With a constant and unsuitable noise schedule, the rewarded score after training was 0.009 [Domingo-Enrich et al. 2024, Table 7], against 0.882 with the memoryless schedule [Domingo-Enrich et al. 2024, Table 7], each with an uncertainty below 0.1 and in the random sampler of its training. In the deterministic sampler the paper gives 0.454 against 0.778. The row with 0.454 is identical in all its values with a row of another experiment in the same paper, so it may be a copying error.

**To remember.** A result that stays below the calculated goal need not be a lack of computing time. To test this, draw several images from each of several starting noises, with the *random* sampler of the training, and compare the mean rewards of the starting noises. If they still differ clearly, more noise in the steps can help. The deterministic sampler does not suit this test, because there the starting noise decides the image even when the goal is reached.

### Forgetting the start

The remedy is a sampler whose finished image does not depend on the starting noise. Then every start has the same $q$, and the separate goals agree with the common one.

How quickly does the small flow forget? With $a = 0.7$ and ten steps, the untrained share of right words is 17% from the start −1 and 60% from the start 2. With 200 steps the values are 23% and 45%, and with 1,000 steps 26% and 40%. They approach each other very slowly. With $a = \sqrt2 \approx 1.4$ both are equal after ten steps.

The Research part below derives the rule. With the noise schedule $\sigma_t = a\sqrt{t/(1-t)}$, the influence of the start shrinks in proportion to $h^{a^2/2}$, where $h$ is the length of a step. For every $a > 0$ it vanishes in the limit of infinitely small steps, so in theory every noise level forgets. For $a = 0.7$ the exponent is only about 0.25, and a hundred times as many steps reduce the influence to a third. For $a = \sqrt2$ the exponent is 1, and in this formula the very first step already removes the start completely.

The name memoryless [Domingo-Enrich et al. 2024, Section 4.3 The memoryless noise schedule for fine-tuning dynamical generative models] is used for any process whose finished image is independent of its start, and the paper gives a whole family of such schedules [Domingo-Enrich et al. 2024, Section 4.3 The memoryless noise schedule for fine-tuning dynamical generative models]. By our calculation every $a > 0$ belongs to it. What is then special about $a = \sqrt2$, which the paper calls *the* memoryless schedule?

### What the special schedule adds

The trained network will be used with another sampler, usually the deterministic one. This is legitimate only if its velocity fits the new distribution of images at every time. In the original training this holds by construction: the states at time $t$ are finished images mixed with fresh noise. After a training with rewards it holds only if the random sampler *itself* mixes in this way when it is read backwards. The noise level $a = \sqrt2$ has exactly this property. The paper proves that only this schedule permits the use of any other sampler after the training [Domingo-Enrich et al. 2024, Section 4.3 The memoryless noise schedule for fine-tuning dynamical generative models].

The small flow makes the difference visible. For each noise level we calculated the best trained sampler with $\beta = 0.5$ and 200 steps, read its new velocity, and used it in the deterministic sampler.

| Noise level $a$ | Untrained share from the starts −1 and 2 | After training, random sampler | The same velocity, deterministic sampler |
|:---------------------|:-----------------------------------------|-------------------------------:|-----------------------------------------:|
| 0.3                  | 3% and 93%                               |                            59% |                                      65% |
| 0.7                  | 23% and 45%                              |                            75% |                                      87% |
| 1.4 (memoryless)     | 30% and 30%                              |                            76% |                                      76% |
| 2.0                  | 30% and 30%                              |                            76% |                                      62% |

The goal is 76%. With $a = 0.7$ the random sampler nearly reaches it, and the deterministic sampler overshoots to 87%. With $a = 2$ the start is forgotten, the random sampler reaches the goal, and the deterministic one yields only 62%. Only at $a = 1.4$ do both agree with the goal, within one point.

Reaching the goal does not mean that the start has no influence on a deterministic image. For $a = \sqrt2$, the deterministic images are right in 20% of the cases from starts below −0.5 and in all cases from starts above 1. Only the average over the starts has to be 76%.

**The agreement needs small steps.** The table was calculated with 200 steps, and Flow-GRPO trains with ten.

Take first the velocity that was *trained* at $a = \sqrt2$. With ten steps it yields only about 65% in the deterministic sampler, although the goal is 76%. With 20 steps it yields 71%, with 40 steps 73%, and with 80 steps 75%. The velocity trained at $a = 0.7$ behaves in the opposite way. Trained with ten steps it comes closer to the goal, with 73% to 76%, depending on whether the images are then drawn in 40 or in ten steps. Trained with 40 steps it is already at 83%. Its good value at ten steps is a balance of two errors, the coarse steps and the wrong noise level.

**Figure 4.** Only one noise level leads both samplers to the goal. On the left, the probability of the right word for each starting noise in the untrained small flow. A flat curve means that the start is forgotten. On the right, the share of right words before the training, at the goal, and after the training in both samplers. *Try:* compare the noise levels 0, 0.7, 1.4, and 2. At 2 the curve is flat, and the deterministic sampler still misses the goal. *Simplified:* one number instead of an image, a calculated optimum instead of a training, and 200 steps. With ten steps the level 1.4 loses its advantage.

How much does this matter in practice? Flow-GRPO uses $a = 0.7$ with ten steps and a small penalty, and no study known to us has measured how far it ends from its calculated goal. In the small flow the shortfall in ten steps is 3 points, about as much as many published methods differ from one another. Many methods use no penalty at all, and then no such goal exists. The point matters where the *distribution* of the images is the purpose, for example when variety shall be kept or when the penalty is meant as a guarantee.

**To remember.** If the weight of the penalty shall have its calculated meaning, train with the memoryless noise schedule *and* with many small steps, and check the result in the sampler of the final use. With about ten steps, a lower noise level can come closer to the goal. A lower level can also serve if only the score counts.

The same goal from finished images: RAM

At the memoryless noise level, the best generator only changes how often each finished image occurs, and mixes in the noise as before [Bergmeister et al. 2026, Abstract]. The training can therefore use finished images with fresh noise, as in §4, and still aim at the goal of this section. The method RAM, Reinforce Adjoint Matching, trains the network towards

$$
v_{\text{ref}}(x_t,t) + r(x_0)\,\big[(x_1 - x_0) - v_\theta(x_t,t)\big],
$$

which is the velocity of the untrained model plus the reward times the present error of the network on this image. Here $r$ stands for the reward divided by $\beta$, in practice as an advantage. Unlike AWM and DiffusionNFT, the method is anchored to the untrained model and not to the last state of the network.

The simplification has a price. A term that is hard to estimate is left out, and the result agrees with the exact goal only for small rewards [Bergmeister et al. 2026, Section 4.1 Relating the RAM fixed point to the KL optimum], or in a special case with normal distributions. The published comparison is discussed in §7.

**To remember.** An anchor to the untrained model gives the training a goal that does not move. It also limits how far the training can go.

The same goal without a training

A method called FK steering aims at the same distribution while images are drawn. It runs several paths at once, scores them on the way, and copies the promising ones in place of the others [Singhal et al. 2025, Abstract]. On Stable Diffusion 2.1, a single path has a GenEval score of 0.510 [Singhal et al. 2025, Table 1]. With four paths, FK steering reached a GenEval score of 0.629 [Singhal et al. 2025, Table 1], and the best of four finished images reached 0.617 [Singhal et al. 2025, Table 1]. Nearly the whole gain is thus obtained by simple choice. Both ways compute four paths for each image, FK steering also scores intermediate states, and nothing has to be trained. Lecture 4 compares training and choice (see Lecture 4 §5 and §6).

**To remember.** A calculated goal can also be approached by selection. For a small number of images this is the cheaper way.

#### How fast the start is forgotten, and why one level is special (research level)

**Forgetting.** Near $t = 1$ the state is almost pure noise, the velocity of the small flow is $x_t$ minus the mean of the finished images, and the constant does not matter for the influence of the start. The noise estimate $x_t + (1-t)v$ is about $x_t$. The centre of the random step is then $x_t\,(1 - h\,\sigma_t^2/(2t))$ plus terms that vanish with $1-t$ relative to it, once the shrinking by $v$, which stays finite, is left aside. With $\sigma_t^2 = a^2 t/(1-t)$ the factor is $1 - \tfrac{a^2}{2}\tfrac{h}{1-t}$. The product of these factors from the first step to a fixed time is proportional to

$$
\exp\Big(-\frac{a^2}{2}\int_{h}\frac{ds}{s}\Big) \;\propto\; h^{\,a^2/2}, \qquad s = 1-t.
$$

For $a = 0.7$ and a hundredfold number of steps the influence should fall to $100^{-0.245} = 0.32$ of its value. The counted difference between the starts −1 and 2 falls from 43 to 14 points, to 0.33. For $a = \sqrt2$ the first step uses the strength of the noise at $s = h$, $\sigma^2 = 2(1-h)/h$. With the shrinking by $v$ included, its exact factor is $1 - h - (1-h) = 0$. The start is removed in one step, and this explains the equal values with only ten steps.

The paper describes the whole family of memoryless schedules by comparing each schedule with the special one. The difference of the squared noise strengths is called $\chi$. In our notation the special schedule has the square $2t/(1-t)$, and the schedule with the noise level $a$ has $a^2t/(1-t)$, so $\chi = (a^2-2)\,t/(1-t)$. The paper demands that a certain expression in $\chi$ vanishes, and with this $\chi$ it becomes $h^{1 + (a^2-2)/2} = h^{a^2/2}$. The condition is satisfied for every $a>0$, in agreement with our result.

**The special level.** The goal multiplies the probability of each path by a function of its finished image. The distribution of the states at time $t$ after the training is therefore

$$
p^{*}_t(x_t) = \int p(x_t\mid x_0)\,p^{*}(x_0)\,dx_0,
$$

where $p(x_t\mid x_0)$ belongs to the untrained random sampler. A velocity that fits in every sampler needs the kernel of the original training, $x_t = (1-t)x_0 + t\,x_1$ with fresh normal noise. All noise levels have the same distribution of $x_t$, but not the same relation between $x_t$ and $x_0$. With less noise, a state is tied more closely to the image that it becomes, and with more noise more loosely. Only for $a = \sqrt2$ is the random sampler the time reversal of the mixing process, and the relation is the right one. For the other levels the trained drift contains a part that corrects for this difference, and this part becomes an error when it is read as a velocity.

**To remember.** Two properties have to be kept apart. Forgetting the start makes the goal reachable. The match with the original mixing makes the trained velocity valid in every sampler, and it holds for one noise level only. Both are statements about small steps.

## 6. Rewards with a gradient

**In short.** If the reward is a neural network, its gradient tells each image how to become better, and far fewer images are needed. The methods differ in the steps through which the gradient passes and in the goal that they pursue. Adjoint Matching aims at the calculated goal of §5 and lost less variety than training through the last step, which pursued the reward further. A newer version cut its cost to a quarter or less. None of this helps with a reward that only counts or compares.

Lecture 1 §8 introduced the idea. The chain rule leads from the reward through the finished image back to the weights, and backpropagation through all steps is too expensive and unstable. Two questions remained open: through which steps the gradient should pass, and how variety can be kept.

### Which steps receive the gradient

DRaFT uses the last step alone, and ReFL one randomly chosen late step. Both therefore train mainly the end of the path, where the details are formed (§1). A recent study compared such choices with one another on the same generators (Wang et al. 2026e). It draws an image without storing the intermediate results, chooses three to five steps, and computes the gradient only through these. The reward is applied to the finished image. ReFL instead scores a prediction of the finished image from an intermediate state. When only this one point was changed, all five measured scores rose slightly [Wang et al. 2026e, Section 5.4 Ablation Studies].

On Stable Diffusion 3.5 Medium the rewarded preference score was 0.288 for the untrained model with guidance, 0.387 after ReFL [Wang et al. 2026e, Table 2], and 0.400 for the best new variant [Wang et al. 2026e, Table 2]. For this rewarded score, the training itself explains nearly the whole gain, and the choice of the method little.

On FLUX, prompt following on GenEval rose from 63% to 70% [Wang et al. 2026e, Table 3], although only preference was rewarded. ReFL reached 66% [Wang et al. 2026e, Table 3], so measured against ReFL, which gained least of the methods compared, the method accounts for more than half of the gain in this unrewarded score. In the study of DanceGRPO on the same generator, such a training had lowered it (see Lecture 1 §7). Training on preference can therefore move prompt following in either direction, and it has to be measured each time.

The authors of the study give no repeated trainings and no measurement of variety, which is the known weakness of this kind of training.

**To remember.** Apply the reward to the image that a user would receive, and not to a predicted one. This removes one source of error, and in the test above it raised all measured scores.

### Adjoint Matching

Adjoint Matching starts from the goal of §5 (Domingo-Enrich et al. 2024). It asks for the smallest change of the sampler that leads to the distribution $p_{\text{ref}}\exp(r/\beta)$, and “smallest” is measured by the KL divergence between the paths. For such problems the best change is known in principle. At each state it points in the direction in which the expected reward grows fastest.

The method estimates this direction in three steps. It draws a path with the memoryless noise schedule. It computes the gradient of the reward at the finished image and carries it back along the path [Domingo-Enrich et al. 2024, Section 5.2 Adjoint Matching, ‘The “Lean” Adjoint’], step by step, through the *untrained* network. Finally, it trains the network by ordinary regression, so that its velocity differs from the untrained one by the amount that the carried gradient demands. The third step needs no backpropagation through the path, and each step of the path can be trained by itself.

The authors compared it with other methods at about the same computing time [Domingo-Enrich et al. 2024, Section 7 Experiments, ‘Evaluation results’], with three trainings each. The study used a generator of its own. Its reward was ImageReward, a learned score of preference and agreement with the prompt. The test images were drawn with the deterministic sampler.

|                                        | ImageReward (rewarded) | Preference (HPS, not rewarded) | Agreement with the prompt | Variety |
|:---------------------------------------|-----------------------:|-------------------------------:|--------------------------:|--------:|
| Untrained model                        |                  −0.92 |                           17.9 |                      28.3 |    56.5 |
| Gradient through the last step (DRaFT) |                   1.25 |                           24.4 |                      31.0 |    27.4 |
| Gradient through all 40 steps (DRaFT)  |                   0.42 |                           24.1 |                      30.1 |    36.5 |
| Adjoint Matching                       |                   0.78 |                           24.5 |                      31.7 |    37.2 |

Adjoint Matching and training through the last step reached the same preference score, which neither was trained on. Adjoint Matching [Domingo-Enrich et al. 2024, Table 7] kept more of the variety than training through the last step [Domingo-Enrich et al. 2024, Table 2], and both lost much of it. The gradient through all steps kept as much variety as Adjoint Matching, but its rewarded score was lower [Domingo-Enrich et al. 2024, Table 3].

The comparison is not one at equal reward. Training through the last step raised the rewarded score to 1.25 [Domingo-Enrich et al. 2024, Table 5], much further than Adjoint Matching with 0.78. After a quarter of its updates it stood at 0.63, with a variety of 38.5 [Domingo-Enrich et al. 2024, Table 5] and a lower preference score of 21.9. By our reading of the table, a large part of the difference in variety therefore comes from how far the reward was pursued. The advantage of Adjoint Matching that remains at equal variety lies in the scores that were not rewarded.

The goal of §5 itself favours images with a high reward, so some loss of variety is intended. Its amount is set by $\beta$.

The method is expensive in two places. The memoryless sampler needs many small steps [Shin et al. 2026, Section 3.1 Inefficiency of Adjoint Matching], and the gradient has to pass through the network once for each step of the path. A later version, Efficient Adjoint Matching, avoids both costs. In the test of its authors it needed a quarter or a fifth of the hours, at nearly equal scores (box).

A cheaper version: Efficient Adjoint Matching

A later version changes the reference process so that the path can be drawn without noise and the gradient can be carried back by a formula (Shin et al. 2026). The authors prove that its goal is the same [Shin et al. 2026, Section 1 Introduction] and add that the training need not reach it in every case [Shin et al. 2026, Section 3.2 Characterizing an Efficient Base Dynamic].

The later version, Efficient Adjoint Matching, reached a PickScore of 23.16 in 16 processor hours. The untrained model has 20.34, and 21.82 with guidance [Shin et al. 2026, Table 2], which needs no training. The original method needed 64 hours for 23.00 with 40 steps [Shin et al. 2026, Table 3] and 80 hours for 23.03 with ten [Shin et al. 2026, Table 3]. The factor is thus 4 or 5, at nearly equal scores.

> **Calculation.** Efficient Adjoint Matching against Adjoint Matching: 64/16 = 4 against 40 steps, 80/16 = 5 against ten steps

The agreement with the prompt was not rewarded, and it has to be compared at equal guidance. Without guidance it rose from 0.226 in the untrained model [Shin et al. 2026, Table 2] to 0.259 with the original method and 0.252 with the later one [Shin et al. 2026, Table 2]. With guidance in the test it hardly changed, from 0.275 [Shin et al. 2026, Table 5] to 0.275 and 0.273 [Shin et al. 2026, Table 5]. A comparison of the trained models without guidance and the untrained one with it would show a loss that the training did not cause (§7).

These hours can be placed beside those of §4 only with care. They concern a smooth preference score, for which gradients are available, and a level of 23.0 to 23.2.

**To remember.** Compare the hours at equal scores, and the scores that were not rewarded at equal guidance.

**To remember.** A method with a stated goal can be judged by its distance from this goal. For all others only the scores remain. If you train through a reward, measure the variety at several times during the training, and stop by it.

A reward learned from real images

A reward can also say how much an image looks like a real one. The method DRL trains a small network to tell real images from those of the untrained generator [Beltran-Velez et al. 2026, Abstract], on the features of a pretrained image network, and uses its output as the reward. The formula of §5 explains why. If the reward is the logarithm of the ratio between the real and the generated distribution and $\beta = 1$, then $p_{\text{ref}}\exp(r)$ is the distribution of the real images [Beltran-Velez et al. 2026, Section 4 Method: Discriminator-Guided RL, ‘From samples to rewards’]. The training uses Adjoint Matching.

For a generator of image classes without guidance, the distance between generated and real images, measured by the FID, fell from 9.38 to 2.62 [Beltran-Velez et al. 2026, Abstract]. With the best guidance weight, the untrained models are already much closer to the real images [Beltran-Velez et al. 2026, Section 5 Experiments, ‘DRL Reduces the Distributional Gap Along Semantically Meani…’], and the gain is smaller. For two of the generators, among them the one with the values 9.38 and 2.62, the FID then becomes slightly worse [Beltran-Velez et al. 2026, Section 5 Experiments, ‘DRL Reduces the Distributional Gap Along Semantically Meani…’] than that of the untrained model. Guidance is again the simpler way that covers a part of the gain.

DDO, a method without rewards, reaches a similar aim. It uses the ratio between the trained network and a frozen copy as the judge [Zheng et al. 2025b, Abstract], so that no second network is needed. For the token generators of Lecture 3 it lowered the FID without guidance from 4.74 to 1.79 [Zheng et al. 2025b, Section 5.3 Results on Autoregressive Models] for the larger of two models. The untrained model reaches 1.90 with guidance [Zheng et al. 2025b, Section 5.3 Results on Autoregressive Models], which costs twice the computation for each image.

**To remember.** A judge that compares with real images rewards what the original training wanted all along. Compare such a gain with guidance first.

### Choice between the families

| The reward                                        | First choice                                                                                              | Reason                                                                                                            | Watch                                                     |
|:--------------------------------------------------|:----------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------|
| a count, a spelling check, a rule                 | finished images (§4)                                                                                      | no gradient exists, and images can be drawn without noise                                                         | guidance during the training, unrewarded quality          |
| the same, but images must be drawn with guidance  | step-by-step update with noise in the deciding steps (§1 to §3), or a method that corrects for the source | the condition of §4 is violated                                                                                   | the distance between training and use                     |
| the same, but the images come from another source | fresh images from the present network, or a method that corrects for the source                           | the condition of §4 is violated, and the step-by-step update needs random steps that the network itself has taken | how far the source is from the network                    |
| a detail such as sharp texture, judged by a rule  | either family, compared at equal cost                                                                     | no gradient exists, and the late steps carry the signal, so finished images need not be the more precise way (§4) | noise and trained steps where the detail is formed        |
| a smooth network, short training                  | gradient through few steps                                                                                | few images are needed                                                                                             | variety, exploited reward                                 |
| a smooth network, variety shall be kept           | Adjoint Matching with a chosen $\beta$                                                                   | the goal is known                                                                                                 | cost of the memoryless path, which needs many small steps |

The table is our summary. No study compares all these methods with one reward and one budget.

**To remember.** Choose the family by the reward and by the way in which images will be drawn. The differences between the methods within a family are smaller than the differences between their published settings, as the next section shows.

## 7. Published speed-ups

**In short.** A speed-up is the quotient of two costs, and both depend on choices of the authors: the unit, the score at which the clock is stopped, the baseline, and the guidance. For several headline numbers, the same paper contains a second comparison with a much smaller factor. Results for one method differ between studies by more than many claimed gains. Four questions are sufficient to bring most of these claims to their true size.

### Four questions

1.  **What is counted?** Updates, seconds for one update, or hours to a score. Processor hours add up the hours of all processors. Wall-clock time is what a clock on the wall shows, whatever the number of processors. Fewer updates mean nothing if each of them costs more. Shorter updates mean nothing if more of them are needed.
2.  **At which score is the clock stopped?** Curves flatten at the top. A low threshold favours the method that starts fast, and a high one the method that ends high.
3.  **What is the baseline, and who ran it?** It may be an old setting, a copied number, or a repetition by a competitor.
4.  **What else differs, and what was lost?** Guidance, the number of prompts, and additional rewards change the result as much as the method does.

Figure 5 shows eight published factors, each with a second comparison from the same study. The table below it gives the unit and the baseline of each. One of the methods, RAM, learns from finished images and is described in a box of §5.

**Figure 5.** Several headline factors have a smaller companion in the same paper. The filled mark is the published factor, and the open mark is another comparison from the same study, with another baseline, another task, or another reading of the table. The colour gives the unit. *Try:* select a row to see what was compared with what. *Simplified:* one companion for each claim, chosen by us, and the axis multiplies.

| Claim                                                  | Unit                                       | Baseline                         | Smaller factor from the same paper or its table                                                                        |
|:-------------------------------------------------------|:-------------------------------------------|:---------------------------------|:-----------------------------------------------------------------------------------------------------------------------|
| RAM: 50, 48, and 34 times (Bergmeister et al. 2026)    | updates to the best score of Flow-GRPO     | copied numbers                   | more than 18.5 for GenEval, 20 for text, more than 10 for PickScore, from the table, at the higher final scores of RAM |
| AWM: 34.7 times (Xue et al. 2025b)                     | processor hours to a PickScore of about 23 | repeated by the authors          | 19.1 for text, 16.5 for GenEval, 8.5 and 6.8 on FLUX                                                                   |
| DiffusionNFT: 3 to 25 times (Zheng et al. 2025a)       | wall-clock time to a score                 | repeated by the authors          | about 4 in updates for GenEval (1,000 against 4,000)                                                                   |
| BranchGRPO-Mix: 4.7 times (Li et al. 2025c)            | seconds for one update                     | DanceGRPO that trains every step | 3.2 against its usual setting, 2.0 against MixGRPO                                                                     |
| TreeGRPO: 2.4 times (Ding and Ye 2025)                 | seconds for one update                     | DanceGRPO, repeated              | 2.0 against MixGRPO                                                                                                    |
| MixGRPO: nearly half the time (Li et al. 2025b)        | seconds for one update                     | DanceGRPO with 14 trained steps  | none against DanceGRPO with 4 trained steps                                                                            |
| Choi and others: 4.6 times (Choi et al. 2026)          | processor hours to GenEval 0.95            | a single number for Flow-GRPO    | 2 against DiffusionNFT                                                                                                 |
| Efficient Adjoint Matching: 4 times (Shin et al. 2026) | processor hours at nearly equal scores     | Adjoint Matching, repeated       | none, 5 against the variant with ten steps                                                                             |

Two rows show how such differences arise. In the row with 4.7 times, the baseline trains all steps of the path. Against the setting that the authors of the baseline themselves recommend, the factor becomes 3.2 (box).

The other row is that of RAM. Here the counts of updates in the table [Bergmeister et al. 2026, Table 2] give smaller factors than the text, because they were taken at another score. The factors 50, 48, and 34 hold at the best score of Flow-GRPO, and the counts in the table belong to the higher final scores of RAM, 0.97 for GenEval and for text. A lower threshold raises the factor. At a GenEval score of 0.90 the authors report 75 times [Bergmeister et al. 2026, Section 6 Text-to-Image Experiments, ‘Training efficiency’]. An update costs about the same with both methods [Bergmeister et al. 2026, Section 6 Text-to-Image Experiments, ‘Training efficiency’], so here the ratio of the updates is also that of the hours.

> **Calculation.** Updates in the table of the study, Flow-GRPO divided by RAM: GenEval: 5,000/270 = 18.5, a lower bound, since Flow-GRPO needed more than 5,000; Text: 1,200/60 = 20

How the baseline changes a factor: BranchGRPO

The abstract of BranchGRPO names 4.7 times [Li et al. 2025c, Abstract], and the table gives 148 s for one update [Li et al. 2025c, Table 1]. The baseline with 698 s trains all steps of the path. DanceGRPO itself recommends 60% of the steps [Xue et al. 2025a, Table 6], and the same table lists this setting with 469 s [Li et al. 2025c, Table 1]. The factor becomes 3.2. None of these times says how many updates are needed for a certain score.

> **Calculation.** Time for one iteration, divided by the 148 s of BranchGRPO-Mix: DanceGRPO that trains all steps: 698/148 = 4.7; DanceGRPO that trains 60% of the steps: 469/148 = 3.2; MixGRPO: 289/148 = 2.0

**To remember.** Look for the setting that the authors of the baseline recommend, and calculate the factor against it.

**To remember.** Copy a factor only together with its unit, its score, and its baseline. If one of the three is missing in your notes, the number is useless.

### A worked example: 34.67 times faster

The claim belongs to AWM, and the reward was PickScore on Stable Diffusion 3.5 Medium.

1.  **The unit is good.** Processor hours include everything. The new method needed 27.56 hours and Flow-GRPO 956.1.
2.  **The threshold is moderate.** The clock was stopped at 23.11 for the new method and 23.01 for the old one. The authors of Flow-GRPO had themselves reported 23.31 [Liu et al. 2025b, Table 2]. A second run of AWM reached 24.03 and took 992.0 hours [Xue et al. 2025b, Table 2]. This is more than the hours of the baseline and 36 times those of the short run. [Calculation: Hours of the two runs: 956.1/27.56 = 34.7 at a score of about 23; The run with the score 24.03: 956.1/992.0 = 0.96; Additional cost of the higher score: 992.0/27.56 = 36 times the hours of the short run]
3.  **The baseline was repeated by the competitor.** For legible text, this repetition of Flow-GRPO ended at 0.89 [Xue et al. 2025b, Table 2], while its authors had reported 0.92. The old method may therefore have run below its best.
4.  **Other rewards and generators give other factors.** In the same table they are 19 for text, and 8.5 and 6.8 on FLUX.
5.  **Something else changed as well.** The new method draws its images without guidance and with another sampler. The factor belongs to the whole recipe and not to the idea alone.
6.  **The number of runs is not stated,** and unrewarded qualities have to be looked up in other studies.

What remains is a useful statement. In the setting of its authors, the new recipe reached a moderate preference score in about one day of a single GPU, for which the old one needed weeks. It did not reach the highest score cheaply. That one image now does the work of 34, or that a project will become 34 times cheaper, does not follow.

### A second example: quality lost on text

The study of RAM reports that two competitors, trained on legible text, reached a high accuracy and lost their image quality. ImageReward, which was not rewarded, stood at 0.82 for the untrained model and at −0.85 for AWM [Bergmeister et al. 2026, Table 2] and −0.97 for DiffusionNFT [Bergmeister et al. 2026, Table 2]. The authors’ own method had 0.44 [Bergmeister et al. 2026, Table 2] and Flow-GRPO 0.95 [Bergmeister et al. 2026, Table 2]. This looks like a collapse of the two methods. The fourth question changes the picture, because the authors evaluated their own method with guidance and the two others without [Bergmeister et al. 2026, Section 6 Text-to-Image Experiments, ‘Results’].

| Training on legible text, Stable Diffusion 3.5 Medium | Guidance in the test | ImageReward | Source                    |
|:------------------------------------------------------|:---------------------|------------:|:--------------------------|
| Untrained                                             | no                   |       −0.58 | (Zheng et al. 2025a)      |
| Untrained                                             | yes                  |        0.85 | (Zheng et al. 2025a)      |
| Flow-GRPO, with a KL penalty                          | yes                  |        0.95 | (Liu et al. 2025b)        |
| Flow-GRPO, without the penalty                        | yes                  |        0.58 | (Liu et al. 2025b)        |
| Flow-GRPO, training started without guidance          | yes                  |        0.31 | (Zheng et al. 2025a)      |
| RAM                                                   | yes                  |        0.44 | (Bergmeister et al. 2026) |
| AWM                                                   | no                   |       −0.85 | (Bergmeister et al. 2026) |
| DiffusionNFT                                          | no                   |       −0.97 | (Bergmeister et al. 2026) |
| DiffusionNFT                                          | yes                  |        0.37 | (Zheng et al. 2025a)      |
| DiffusionNFT, with further rewards                    | no                   |        0.97 | (Choi et al. 2026)        |

If the guidance is equal, RAM, AWM, and DiffusionNFT, trained on legible text alone, each lost about 0.3 to 0.5 of ImageReward, and the table does not show a collapse of any of them. The following paragraphs show how these losses are obtained.

Without guidance, the *untrained* model already has −0.58 [Zheng et al. 2025a, Table 1]. Measured from there, AWM lost about 0.3 and DiffusionNFT about 0.4. RAM lost about 0.4 from its starting value of 0.82. The study does not say how this starting value was obtained, but it agrees with the values of other studies with guidance and is far from those without it. The starting value of −0.58 comes from another study, so the differences are approximate. DiffusionNFT tested with guidance by its own authors has 0.37 [Zheng et al. 2025a, Table 2], a loss of about 0.5. In a third study it even reached 0.97 [Choi et al. 2026, Table 2], after a training that added further rewards [Choi et al. 2026, Appendix C Implementation Details, ‘Other Benchmarks’].

Flow-GRPO kept its value when it was trained with guidance and a KL penalty. Without the penalty it fell to 0.58 [Liu et al. 2025b, Table 2], and in a training that started without guidance to 0.31 [Zheng et al. 2025a, Table 2]. The recipe protected the quality, and not the family of the method.

The choice of guidance in the study of RAM has a reason. According to its authors, guidance in the test lowers the rewarded score of the two others [Bergmeister et al. 2026, Section 6 Text-to-Image Experiments, ‘Results’] and not that of RAM. RAM thus has its accuracy of 0.97 and its ImageReward of 0.44 in one setting, while a user of the two others has to choose. This is an advantage for the use, reported by the authors of RAM. The conclusion from above remains. Training on legible text alone costs image quality with all three methods.

Whether the loss can be avoided is a different question, and the last row suggests an answer. A second reward for the endangered quality protects it. Lecture 1 §7 describes how several rewards are combined.

**To remember.** When a competitor collapses in a table, look first for the settings in which its column differs. Compare every trained model with the untrained one *under the same guidance*.

### One baseline, many values

| Method and test on Stable Diffusion 3.5 Medium |          Its own authors | Other studies                                                                                                                   |
|:-----------------------------------------------|-------------------------:|:--------------------------------------------------------------------------------------------------------------------------------|
| Flow-GRPO, text accuracy                       |  0.92 (Liu et al. 2025b) | 0.89 (Xue et al. 2025b), 0.91 (Guo et al. 2026b), 0.94 (Wang et al. 2025a), 0.97 (Wang and Yu 2025)                             |
| Flow-GRPO, GenEval                             |  0.95 (Liu et al. 2025b) | 0.95 to 0.97 (Wang and Yu 2025), 0.97 (Zheng et al. 2025a), 0.72 after 400 hours, copied from the original (Savani et al. 2026) |
| AWM, GenEval                                   | 0.985 (Xue et al. 2025b) | 0.89 (Choi et al. 2026), 0.83 (Bergmeister et al. 2026)                                                                         |
| AWM, text accuracy                             |  0.96 (Xue et al. 2025b) | 0.80 (Choi et al. 2026), 0.97 (Bergmeister et al. 2026)                                                                         |

The same method with the same reward yields text accuracies from 0.89 to 0.97, depending on who trains it. Many papers claim a gain of 0.02 to 0.05 over such a baseline. Some of the differences have understandable reasons: the penalty, the number of prompts in each update, guidance, and the duration. The GenEval value of 0.83 for AWM, for example, comes from a study that used fewer prompts [Bergmeister et al. 2026, Section 6 Text-to-Image Experiments, ‘Training efficiency’]. Other low values remain unexplained. Choi and others report 0.89 on GenEval and a text accuracy of 0.80 for AWM. They state that they used the published settings and switched off guidance [Choi et al. 2026, Appendix C Implementation Details, ‘Other Benchmarks’], but the authors of AWM had also drawn their images without it [Xue et al. 2025b, Section 4 Experiments].

One value for Flow-GRPO stands apart. The study with 0.72 after 400 hours did not train this baseline itself. It takes the number from the original paper [Savani et al. 2026, E.2 Extended GenEval Training] and compares its own 0.87 with it. The original paper shows the hours only in its learning curves [Liu et al. 2025b, B.4 Compute Resources Specification] and ends at 0.95, so 0.72 is probably a point on the way and not the final result. It does not fit the 423 hours that Choi and others give for 0.95 with the same method (§4).

Repeated trainings are rare. Where they exist, the spread within one laboratory is small, about 0.01 on GenEval for one recipe in three runs [Choi et al. 2026, Table 8]. The differences between laboratories are several times larger. The setting matters more than chance, therefore, and repeating a run with another random start does not test it.

At least one common code base exists. Flow-Factory offers Flow-GRPO, DiffusionNFT, and AWM with the same models and rewards [Ping et al. 2026, Section 3 Supported Algorithms]. It reports curves of the reward and no comparison at equal cost. A fair comparison could be made with it.

**To remember.** Trust an ordering of methods only if an independent group obtained it with one code base, one budget, and settings tuned with equal effort for each method. For the methods of this lecture, such a comparison does not exist among the papers that we read.

## 8. Summary

**In short.** Improved methods change the credit of the steps, the size of an update, the way in which images are drawn, or the goal. The strongest saving in the studies of this lecture comes from learning from finished images that are drawn without noise. The advantage appears in several studies, and its size depends on the reward and the setting. A published factor becomes useful only when its unit, its score, its baseline, and its guidance are known.

- **Credit.** For a reward of right or wrong, one score for all steps gives the right update on average and a noisy one from few images. Continuations from intermediate states show where the reward is decided, in the small flow within the first five of ten steps. Better credit brought gains in speed and small gains in the final score.
- **One limit for all steps.** The probability of a late step reacts about nine times as strongly to the same change of the velocity as that of an early one, with ten steps and the noise level of Flow-GRPO. A common scale corrects this. It reduced the loss of unrewarded quality in one study and did not remove it.
- **Training and use.** Noisy images in ten steps are scored, and noiseless images in 40 steps are used. Noise in a few deciding steps brings both closer together and saves time.
- **Finished images.** The original loss with a signed weight needs no probability of a step. Which update is less noisy depends on the reward, the direction, the noise level, the choice and weights of the steps, and the number of draws. At equal cost, finished images gave the more precise update in our small flow for a reward of right or wrong, if all steps are trained as they come. For a reward on a detail they did not at noise levels of 0.7 and 1.4, and against well-chosen steps they did so only when their own times were chosen as well. The images have to come from the network that is trained.
- **The goal.** With a KL penalty for the steps, a training reaches its calculated goal only if the starting noise is forgotten. Every noise level forgets it with sufficiently small steps. Only the memoryless level also makes the trained velocity valid in every other sampler, and this needs small steps as well.
- **Gradients of the reward.** They save images when the reward is a smooth network. Adjoint Matching kept more variety than training through the last step at the same preference score, but it raised the rewarded score less.
- **Speed-ups.** The factor 34.67 belongs to one threshold in one setting. The same table contains factors of 7 to 19, and a run to a higher score that took as long as the baseline.

**The three questions of the series,** answered for three cases of this lecture:

|                                        | AWM on PickScore                                                                                                                                                   | RAM on legible text                                                                                  | Adjoint Matching on ImageReward                                                                                                                                                                                       |
|:---------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| What was rewarded?                     | a learned score of human preference                                                                                                                                | the letters that a program reads                                                                     | a learned score of preference and agreement with the prompt                                                                                                                                                           |
| What was lost that nobody rewarded?    | for this reward no loss in the scores of a second study (Bergmeister et al. 2026), variety not measured                                                            | ImageReward from 0.82 to 0.44, the second with guidance and the first, judging by its value, as well | variety, 56.5 to 37.2                                                                                                                                                                                                 |
| Would a simpler way have done as well? | guidance alone gives the untrained model 21.7 on the test prompts of this reward (Liu et al. 2025b), the training reached 23.1 to 24.0 there. Best of N not tested | guidance alone raises the accuracy from 0.12 to 0.59, the training reached 0.97                      | less well: strong guidance alone gives the untrained model a rewarded score of 0.21 and a variety of 32.1 [Domingo-Enrich et al. 2024, Table 5], compared with 0.78 and 37.2 after the training. Best of N not tested |

For the sign, credit alone changes nothing about the main fault of Lecture 1. A better method reaches the maximum of the reward faster, and at this maximum the letters fill the picture. The choice of large letters earns 0.096, and the choice of letters that fill the picture earns 0.80 − 0.224 = 0.576. Exact credit points to the exploited outcome with less noise.

The last point holds for the whole lecture. Every method here pursues the given reward, and a faster one also reaches the faults of the reward faster. Lecture 4 deals with these faults (see Lecture 4 §2).

## 9. Open questions

- **A comparison on equal terms.** No independent study trains the main methods with one code base, one budget, and the same effort of tuning. At least one shared code base exists (§7), so the obstacle is mainly the cost.
- **Learning with guidance.** Users draw images with guidance, and the methods for finished images are mostly trained without it. A correction exists that uses a second network (Luo 2026). It has been tested by its authors only.
- **The size of the missed goal.** How far Flow-GRPO and similar methods end from the goal that their penalty defines has not been measured on an image generator, as far as we know. The test is simple in principle: draw several images from each of many starting noises with the random sampler of the training, and see whether the mean reward still differs between the starting noises.
- **The use of credit.** In the small flow, exact credit saves a seventh of the images for one direction of the update and nearly all of them for another. Which case resembles a real generator is unknown. A measurement of the update with and without branches, on one generator and one reward, would show it.
- **Variety.** Most studies of faster methods do not report it. The faster a training approaches the maximum of its reward, the more this omission matters.

## 10. Check yourself

**Explain**

1.  A misspelled sign with large letters lowers the probability of large letters in Flow-GRPO, although large letters are a good choice. Why does the training succeed all the same?
2.  Why can a method that learns from finished images draw them without noise, while Flow-GRPO cannot?
3.  A generator is trained with a KL penalty for its steps and with very little noise. The reward is easy to raise. Why does the training stop short of its goal?
4.  Two noise levels both forget the starting noise. Why may only one of them be used if the images will later be drawn without noise?

**Estimate**

5.  For the sign, calculate the credit of the choice of small letters and of their correct spelling. The expected reward is 0.224 at the beginning.
6.  A random sampler uses 20 steps and $a = 1$. Calculate the factor $f_t$ at $t = 0.95$, $0.5$, and $0.05$. How large is the ratio of the last to the first?
7.  Half of all starting noises lead to the right word with a probability of 0.50, the other half with 0.02. With $\beta = 0.5$, which share of right words does a training with kept starting noise reach, and which one is the common goal?
8.  A method needs 12 hours to a score of 0.90 and 80 hours to 0.95. The old one needs 60 and 100 hours. Which speed-ups can be reported, and which would you report?

**Diagnose**

9.  A tree with branches after steps 7 and 8 of ten yields hardly any progress for a reward that counts objects. The same tree works well for a score of sharpness. What is the reason?
10. The score of the training images rises from 0.55 to 0.90. Images that are drawn without noise in 40 steps show 0.70. Name two possible causes, and a test for each.
11. A colleague trains on 50,000 images that were drawn once from the untrained model with guidance, with the loss of §4 and the group mean subtracted. The score first rises and then falls below its starting value. What do you suspect?
12. A table shows ImageReward 0.90 for method A and −0.60 for method B, both trained on legible text. The untrained model has 0.85 in the same table. Which question do you ask first?
13. A generator was trained with the memoryless schedule and 200 steps. A colleague draws images without noise from many starting noises, finds that some of them always lead to poor images, and concludes that the training has missed its goal. Is this right?

**Decide**

14. A generator shall draw the right number of objects. It will be used with guidance. You have 200 processor hours. Which method do you try, and what do you measure before and after?
15. A network that scores style is available as a reward, and the images for one prompt shall stay varied. Which family do you choose, and which setting carries the wish for variety?
16. Two papers each report that their method is five times faster than Flow-GRPO. One counts updates to a GenEval score of 0.95, the other seconds for one update. Can you say which one is faster? What do you need?
17. A training uses ten steps, $a = 0.7$, and a KL penalty. Someone proposes to change only the noise level to $a = \sqrt2$, so that $\beta$ has its calculated meaning. What do you answer?

**Research**

18. Derive the share $q\,e^{1/\beta}/\big(1 + (e^{1/\beta}-1)\,q\big)$ for a start with the probability $q$ of a right image, and show that the average over the starts never exceeds the common goal.
19. The expected value of a ratio is 1 for the images of the old model. Show this for one random step, and explain why more than half of the ratios are nevertheless below 1. The box in §2 on the average ratio helps.
20. Suppose that all images of a group have the same reward and that the group mean is *not* subtracted. What does the signed loss of §4 then do, if the images come from the network itself, and if they come from another one?

Answers

1.  Large letters are spelled right in 40% of the cases and then receive more than they have earned. The two errors cancel on average, and without the division by the standard deviation the mean is exactly the credit of the choice. The single updates are noisy, so more images are needed.
2.  Its update uses the finished image, new noise, and the original loss. The way in which the image was drawn does not enter. Flow-GRPO raises the probability of the random steps themselves, and without noise a step has no such probability.
3.  The penalty compares both models from the same starting noise. With little noise, the start nearly determines the image. A start that nearly always leads to poor images can be improved only at the price of a large penalty, and its share among all starts cannot be changed.
4.  Forgetting makes the goal reachable for the random sampler. Drawing without noise uses the velocity alone, and this fits the new distribution at every time only if the relation between a noisy state and its finished image is that of the original training. This holds for $a = \sqrt2$, with small steps.
5.  After small letters the expected reward is 0.2 × 0.6 = 0.12, so the choice earns −0.104. The correct spelling earns 0.6 − 0.12 = 0.48.
6.  $f_t = 1.5\sqrt{0.05}/\sigma_t$ with $\sigma_t = \sqrt{t/(1-t)}$, which is 4.36, 1, and 0.23. The factors are 0.08, 0.34, and 1.46. The last is 19 times the first.
7.  For $q = 0.50$ the share becomes 0.88, for 0.02 it becomes 0.13, and the mean is 0.51. The common share in the untrained model is 0.26, and its goal is 0.72.
8.  At 0.90 the factor is 5, and at 0.95 it is 1.25. Both should be reported, best as the whole curve of score against hours. If one number is wanted, take the score that the project needs.
9.  The number of objects is settled in the early steps, so branches after step 7 have equal rewards. Sharpness is formed late, and there the branches differ.
10. The noisy sampler with few steps may have faults that the training has learned to compensate. Draw the training prompts without noise and with ten steps, then with 40. Or the training prompts are easier or have been learned by heart. Compare training and test prompts in the same sampler. A difference in guidance is a third possibility.
11. The images come from another distribution than that of the trained network, because of the guidance and because the network changes while the images stay. Subtracting the mean then adds a drift away from the images. Fresh images from the present network, or a method that follows the source of the images, would test this.
12. Whether both methods and the untrained model were tested with the same guidance. Without guidance the untrained model of this family has about −0.58, and then method B has lost nothing.
13. Not by this test. Without noise the starting noise alone decides the image, also in a perfectly trained generator. The colleague should draw several images from each starting noise with the random sampler of the training. Only if the mean rewards still differ there does the start still matter for the goal.
14. First measure the untrained model with guidance, the best of four images, and the amount of variety. A counting reward has no gradient. A method for finished images fits the budget, since about 90 hours sufficed for a similar reward in one study. It is trained without guidance, so the result is compared with the untrained model with guidance, and the trained model is tested both with and without it. If guidance has to be part of the training, a step-by-step method with noise in the early steps is the alternative. Afterwards measure quality scores that were not rewarded, and variety.
15. The reward is a smooth network, so its gradient can be used. Adjoint Matching has a stated goal, and the weight $\beta$ sets how far the distribution may move. A larger $\beta$ keeps more variety and gains less reward. Variety is measured during the training.
16. No. Updates to a score times seconds for one update gives the time, and each paper supplies one of the two factors, for different methods. Needed are both numbers for each method on the same hardware, at the same score, and with the same guidance.
17. The change removes the influence of the start, and it makes the trained velocity valid in other samplers only if the steps are small. In the small flow with ten steps, the level $\sqrt2$ led to about 65% without noise, and 0.7 to about 75%, with the goal at 76%. So use more steps as well, about 40 or more in the small flow, or keep 0.7 and measure the result in the sampler of the final use. More steps cost more computation.
18. From this start, right images have the weight $q\,e^{1/\beta}$ and the others $1-q$, and rescaling gives the formula. As a function of $q$ it is concave for $\beta > 0$, since its slope $e^{1/\beta}/(1+(e^{1/\beta}-1)q)^2$ falls. By Jensen’s inequality, the average of the function is at most its value at the average of $q$, which is the common goal. Equality requires the same $q$ for all starts.
19. The mean is $\int p_{\text{old}}\,\frac{p_{\text{new}}}{p_{\text{old}}}\,dx = \int p_{\text{new}}\,dx = 1$. The logarithm of the ratio is $sz - s^2/2$ with a standard normal $z$. Its median is $-s^2/2$, so more than half of the ratios are below 1. The few large ones balance the mean.
20. Every image then has the same positive weight, and the loss is that of the original training on these images. If they come from the network itself, it is already at the minimum, and nothing changes on average. If they come from another one, the network is drawn towards it. This is the pull that is lost when the mean is subtracted, and with below-average images it turns into a push.

## 11. Limits of the evidence

**In short.** Our own calculations concern one number with an exact velocity and show what can happen, not how large an effect is in an image generator. The published results come nearly always from the authors of a method, from one training for each setting, and from automatic scores. They support that learning from finished images is much cheaper in several settings. They do not support an order of the methods.

- **The small flow has no fault of its own.** Its velocity is exact, and it has one trainable parameter. In a real network the change of one step influences all others, and the network errs. The comparison of the two updates and the results on the starting noise are therefore statements about the principle.
- **Directions were chosen by us.** The comparison in §4 examines two directions out of the millions of a real network. That the order can change with the direction, the reward, and the choice of the steps is certain. Which order holds in practice is not.
- **Single trainings.** Repeated trainings are reported for Adjoint Matching, for two variants of Choi and others, and for one experiment of the study on the variance of the two updates. Differences of 0.01 to 0.03 between single runs are uncertain.
- **Authors who test their own method.** This holds for every speed-up in §7. The competitors were repeated with settings that the authors chose, and in some cases their numbers were copied.
- **Guidance.** It differs between the compared methods in most of the studies of §4 and §7. This alone can shift an unrewarded score by more than the training does.
- **New papers.** Many conclusions rest on studies of 2026: those on credit, on samplers that keep the amount of noise, on the hours and the variance of learning from finished images and on its condition, on RAM, on the cost of Adjoint Matching, and on the steps for a reward gradient. No other group has confirmed them so far, as far as we know.
- **One generator.** Most numbers concern Stable Diffusion 3.5 Medium.

**To remember.** The kind of an effect can be learned from this literature, such as which change saves time and which loss accompanies it. For the size of an effect in your own setting, plan a short test with your own baseline.

Table of evidence

| Result                                                                                       | Source                                                     | Kind of evidence                                   | Runs and check                                                                    |
|:---------------------------------------------------------------------------------------------|:-----------------------------------------------------------|:---------------------------------------------------|:----------------------------------------------------------------------------------|
| Common credit is right on average and noisy                                                  | ours, general argument                                     | calculation                                        | exact for the sign                                                                |
| Late branches agree in 90% and more                                                          | ours                                                       | small flow                                         | 20,000 groups for each point                                                      |
| Branches, trees, and gains in the predicted score speed up the training                      | He et al., Li et al., Ding et al. 2025, Savani et al. 2026 | authors’ own methods                               | no repetition stated                                                              |
| Factor of late against early steps, about 9                                                  | ours                                                       | calculation                                        | exact for ten steps, $a = 0.7$                                                     |
| Gradients differ 20-fold, 2.5-fold after correction                                          | Wang et al. 2025                                           | authors’ own measurement                           | one generator                                                                     |
| Four random steps in the right place suffice                                                 | ours, Li et al. 2025                                       | small flow, 100 trainings, and authors’ own method | no repetition stated for images                                                   |
| Motion 52.8, after training 12.5, 19.4, and 45.8                                             | Guo et al. 2026                                            | authors of the best method                         | one training each                                                                 |
| Order of the two updates changes with the direction, the reward, and the choice of the steps | ours                                                       | small flow                                         | 5,000 groups for each cell of the table, five sets of 3,000 for the further tests |
| 13.8 times the variance                                                                      | Xu et al. 2026                                             | authors’ own measurement                           | four prompts                                                                      |
| 90 against 423 hours to GenEval 0.95                                                         | Choi et al. 2026                                           | authors’ own method                                | three trainings against a single number                                           |
| Subtracting the mean needs a condition                                                       | Luo 2026                                                   | proof and authors’ own experiments                 | not repeated by others                                                            |
| Kept starting noise stops short of the goal                                                  | Domingo-Enrich et al. 2024, ours                           | proof, one test on images, small flow              | the test with an estimate of its uncertainty                                      |
| Only $a = \sqrt2$ fits all samplers, with small steps                                            | Domingo-Enrich et al. 2024, ours                           | proof, small flow                                  | 40,000 samples for each value with 200 steps, five sets of 10,000 for fewer steps |
| Adjoint Matching keeps more variety than DRaFT through the last step                         | Domingo-Enrich et al. 2024                                 | authors’ own method                                | three trainings, not at equal reward                                              |
| Its cost can fall to a quarter                                                               | Shin et al. 2026                                           | authors’ own method                                | no repetition stated                                                              |
| Speed-ups of 1.2 to 50                                                                       | many                                                       | authors’ own methods                               | mostly no repetition stated, mixed units                                          |

## Further reading

- He et al., *TempFlow-GRPO* (2025): the clearest measurement of the steps that decide a reward, with separate tests of its parts (He et al. 2025a).
- Xue et al., *Advantage Weighted Matching* (2025): why the original loss can carry a reward (Xue et al. 2025b).
- Choi et al., *a study of the design choices* (2026): the most careful separation of loss, estimate, and sampler (Choi et al. 2026).
- Domingo-Enrich et al., *Adjoint Matching* (2024): the goal of a training, the starting noise, and the memoryless schedule. The paper demands more mathematics than this lecture (Domingo-Enrich et al. 2024).
- Luo, *Instantaneous Trajectory Distribution Matching* (2026): the condition under which one may learn from finished images (Luo 2026).

## References

- Beltran-Velez et al. 2026. The Reward Was in Your Data All Along: Correcting Flow Matching with Discriminator-Guided RL. https://arxiv.org/abs/2606.19162
- Bergmeister et al. 2026. Reinforce Adjoint Matching: Scaling RL Post-Training of Diffusion and Flow-Matching Models. https://arxiv.org/abs/2605.10759
- Choi et al. 2026. Rethinking the Design Space of Reinforcement Learning for Diffusion Models: On the Importance of Likelihood Estimation Beyond Loss Design. https://arxiv.org/abs/2602.04663
- Ding and Ye 2025. TreeGRPO: Tree-Advantage GRPO for Online RL Post-Training of Diffusion Models. https://arxiv.org/abs/2512.08153
- Ding et al. 2026. JAGG: Jacobian-Aggregated Group Gradient for Efficient GRPO Training of Diffusion Models. https://arxiv.org/abs/2607.17572
- Domingo-Enrich et al. 2024. Adjoint Matching: Fine-tuning Flow and Diffusion Generative Models with Memoryless Stochastic Optimal Control. https://arxiv.org/abs/2409.08861
- Guo et al. 2026b. LC-GRPO: Bridging Train-Inference Gap for Flow-Based GRPO with Langevin Correction. https://arxiv.org/abs/2608.05600
- He et al. 2025a. TempFlow-GRPO: When Timing Matters for GRPO in Flow Models. https://arxiv.org/abs/2508.04324
- Khan et al. 2026. DeFlowCritic: Dense Latent Reward Alignment for Text-to-Image Flow Matching Models. https://arxiv.org/abs/2611.28265
- Li et al. 2025b. MixGRPO: Unlocking Flow-based GRPO Efficiency with Mixed ODE-SDE. https://arxiv.org/abs/2507.21802
- Li et al. 2025c. BranchGRPO: Stable and Efficient GRPO with Structured Branching in Diffusion Models. https://arxiv.org/abs/2509.06040
- Liu et al. 2025b. Flow-GRPO: Training Flow Matching Models via Online RL. https://arxiv.org/abs/2505.05470
- Luo 2026. Reinforcing Diffusion Models by Instantaneous Trajectory Distribution Matching. https://arxiv.org/abs/2611.30986
- Luo et al. 2025b. Principled RL for Flow Matching Emerges from the Chunk-level Policy Optimization. https://arxiv.org/abs/2510.21583
- Ping et al. 2026. Flow-Factory: A Unified Framework for Reinforcement Learning in Flow-Matching Models. https://arxiv.org/abs/2602.12529
- Savani et al. 2026. Stepwise Credit Assignment for GRPO on Flow-Matching Models. https://arxiv.org/abs/2603.28718
- Shin et al. 2026. Efficient Adjoint Matching for Fine-tuning Diffusion Models. https://arxiv.org/abs/2605.11480
- Singhal et al. 2025. A General Framework for Inference-time Scaling and Steering of Diffusion Models. https://arxiv.org/abs/2501.06848
- Uehara et al. 2024. Fine-Tuning of Continuous-Time Diffusion Models as Entropy-Regularized Control. https://arxiv.org/abs/2402.15194
- Wang and Yu 2025. Coefficients-Preserving Sampling for Reinforcement Learning with Flow Matching. https://arxiv.org/abs/2509.05952
- Wang et al. 2025a. GRPO-Guard: Mitigating Implicit Over-Optimization in Flow Matching via Regulated Clipping. https://arxiv.org/abs/2510.22319
- Wang et al. 2026e. Exploring the Design Space of Reward Backpropagation for Flow Matching. https://arxiv.org/abs/2606.11075
- Xu et al. 2026b. Designing Reinforcement Learning for Diffusion Models: A Unified Path-Space View. https://arxiv.org/abs/2608.14430
- Xue et al. 2025a. DanceGRPO: Unleashing GRPO on Visual Generation. https://arxiv.org/abs/2505.07818
- Xue et al. 2025b. Advantage Weighted Matching: Aligning RL with Pretraining in Diffusion Models. https://arxiv.org/abs/2509.25050
- Yang et al. 2023. Using Human Feedback to Fine-tune Diffusion Models without Any Reward Model. https://arxiv.org/abs/2311.13231
- Zheng et al. 2025a. DiffusionNFT: Online Diffusion Reinforcement with Forward Process. https://arxiv.org/abs/2509.16117
- Zheng et al. 2025b. Direct Discriminative Optimization: Your Likelihood-Based Visual Generative Model is Secretly a GAN Discriminator. https://arxiv.org/abs/2503.01103
