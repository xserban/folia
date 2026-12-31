# Optimisers and the training step

Source: https://xserban.github.io/folia/frontier-systems/posts/f3-6-training-step/ · Version 0.5 (2026-12-27) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Kimi Team 2025 (Kimi K2), Table 2], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how a batch of tokens becomes a change of the weights, and how the settings of this step are chosen for a large run: the batch size, the learning rate and its schedule, and the optimiser. This lecture builds on Lectures 1.1 and 3.1, and can be read directly after 3.1.*

## Introduction

**In short.** Training changes the weights of a model in many small updates. Each update turns the losses of a batch of tokens into one gradient, limits it, combines it with the gradients of earlier steps, and moves every weight by a small amount. These steps have a fixed order, and several faults leave a program that runs and still learns, but not what was intended. The settings of the update, above all the batch size, the learning rate, its course, and the optimiser, are chosen on small models, because the large run can be afforded only once.

A language model computes a loss for every token that it predicts. Lecture 3.1 describes the layers in which this happens, and Lecture 1.1 §1 counts the operations of the forward and the backward pass, which end with a gradient for every weight. The gradient is not yet a change of the weights. Between the two lies the *update*, also called the optimiser step, and it consists of several operations: a training program adds the gradients of all parts of the batch, divides by the number of tokens, limits the size of the result, updates two running averages, and then changes the weights.

Each of these operations is simple. Their order and their settings decide the result. An average taken over the wrong number can reverse the direction in which a weight moves, as the example of §1 shows, and no error is raised, because the numbers have the expected shape. A learning rate that is too high makes a run diverge, and one that is too low wastes a part of the tokens. A batch that is too large consumes data and compute without a corresponding gain.

These settings also determine what a run costs. The compute of a run is the cost of a token times the number of tokens. The architecture sets the first factor (see Lecture 3.3 for the largest saving, the mixture of experts). The settings of the update influence the second, because better ones reach the same loss with fewer tokens. They cannot be tuned on the large model itself. The question of this lecture is therefore twofold: how does a batch of tokens become a change of the weights, and how are the settings of this step chosen for a large run?

**Running examples.** §1 uses an invented model with four parameters, small enough to calculate by hand. From §2 on, two large models serve as examples: Kimi K2 (Kimi Team 2025 (Kimi K2)) and DeepSeek-V3 (DeepSeek-AI et al. 2024b). Both are mixtures of experts, in which a token uses only a few of many small feed-forward networks. Kimi K2 has 1.04T parameters, 32.6B of them active for a token, and DeepSeek-V3 has 671B, 37B of them active [Kimi Team 2025 (Kimi K2), Table 2]. DeepSeek-V3 was trained with AdamW [DeepSeek-AI et al. 2024b, Section 4.2 Hyper-Parameters, ‘Training Hyper-Parameters’], the most common optimiser for such models, and Kimi K2 on 15.5T tokens [Kimi Team 2025 (Kimi K2), Section 2.5 Training recipe] with a newer one, Muon, and a safeguard of its own. The two runs differ in their experts, their tokens, and their optimiser, so that a comparison of the two models does not show which optimiser is better.

**Outline.** §1 follows one complete update, step by step. §2 asks what a larger batch improves and when it stops paying. §3 explains how a learning rate tuned on a small model is carried over to a large one, and §4 how the rate changes during the run. §5 and §6 treat optimisers that use the structure of a weight matrix, first their principle and then what large runs with Muon required. The lecture builds on Lectures 1.1 and 3.1 and can be read directly after 3.1. Where it mentions experts, it explains them briefly or links to Lecture 3.3.

**To remember.** An update is a fixed sequence of steps: sum, average, clip, adapt, and move. When two training programs give different results on the same data, compare them after each of these steps.

## Background: gradients, updates, and hyperparameters

**In short.** The loss measures how far the outputs of the model are from the desired ones, in a language model how badly it predicted the next tokens. Its gradient states for each weight how fast the loss changes when that weight increases. An update moves every weight against its gradient by an amount that the learning rate and the optimiser determine. The values that are chosen and not learned, such as the learning rate, are called hyperparameters.

Readers who have trained a transformer can proceed to §1.

Training lowers the *loss*, a number that measures how far the outputs of the model for a batch are from the desired ones. In a language model it measures how badly the next tokens were predicted. The *gradient* of the loss contains, for each weight, how fast the loss changes when that weight increases. A gradient of 2 for a weight means that a small increase of this weight raises the loss by twice the increase. To lower the loss, the weight has to be reduced. A training step therefore moves every weight a little against its gradient. The simplest rule, *stochastic gradient descent* (SGD), subtracts the gradient times the learning rate $\eta$, a small number such as $10^{-4}$. The gradient of a batch is an estimate, because it is computed from a small sample of all possible data.

The *optimiser* is the rule that turns gradients into a step. Adam keeps two running averages for every weight, and §1 explains what they do. AdamW is Adam with a separate weight decay, which also shrinks the weights by a small fraction in each step.

The *batch* is all data of one update. If it does not fit into memory at once, an accelerator processes it in parts, called micro-batches, and adds their gradients (see Lecture 1.1 §3). With many accelerators, each processes other parts of the same batch.

The learning rate, its schedule over the run, the weight decay, the batch size, and the scale of the initial weights are *hyperparameters*: they are chosen and not learned. They are usually tuned on a proxy model, a smaller model trained for fewer tokens. Whether its best values also suit the large model is the question of §3.

**To remember.** The gradient gives the direction of a step, the optimiser shapes it, and the learning rate sets its size. All three are fixed before the large run, mostly on small models.

## 1. One complete update

**In short.** An update begins with one average for the whole step: the summed loss of all micro-batches divided by all tokens that count. If the averages of unequal micro-batches are averaged instead, the gradient can even point the wrong way. The gradient is then clipped, which means that one common factor shortens it if it is too long. Adam divides a running average of the gradient by the root of a running average of its square, so that the learning rate and not the size of the gradient sets the size of a step. Weight decay shrinks the weights separately. The learning rate usually begins near zero and rises during a warm-up.

The five operations of an update can be followed with a model small enough for a sheet of paper. The numbers of the example are invented, but the rules are those of a real run, and the settings are of the kind that large runs use.

**The example.** A model has three weights and one *gain*, a factor that a normalisation layer applies to its output. Their values are 1, −2, 0.5, and 1. One step has two micro-batches. In the first, 9 tokens count, with an average loss of 2.0. In the second, one token counts, with a loss of 6.0. The backward passes give these gradients, each an average over the tokens of its own micro-batch:

|                                                  | Weight 1 | Weight 2 | Weight 3 | Gain |
|:-------------------------------------------------|---------:|---------:|---------:|-----:|
| Value before the update                          |        1 |       −2 |      0.5 |    1 |
| Mean gradient of the first micro-batch, 9 tokens |        1 |     −1.5 |      0.5 | 0.25 |
| Mean gradient of the second micro-batch, 1 token |        7 |      5.5 |      3.5 | 1.75 |

The two micro-batches disagree on weight 2. The nine tokens ask for a higher value, because their gradient is negative, and the single token for a lower one.

### The loss of the whole step

Not every token of a batch counts in the loss. Padding contains no data, and in conversations usually only the answers of the assistant are trained (see Lecture 6.0 §1). The number of counted tokens therefore differs between micro-batches and between accelerators.

The loss of the step is the average over all counted tokens, so that each token has the same weight. The correct procedure adds the summed losses, or their gradients, of all parts of the batch, and divides once by the counted tokens of the whole step. Lecture 1.5 §2 derives this for the value of the loss, and Lecture 6.0 §6 shows how the factors are set in a program. Here the question is what a mistake does to the gradient.

**The correct average.** The summed gradient of weight 1 is 9 × 1 from the first micro-batch and 1 × 7 from the second. Divided by 10 tokens, this gives 1.6. The other three follow in the same way: −0.8, 0.8, and 0.4. The loss of the step is 2.4.

> **Calculation.** The gradient of weight 1 and of weight 2: Loss: (9 × 2.0 + 1 × 6.0) ÷ 10 = 2.4; Weight 1: (9 × 1 + 1 × 7) ÷ 10 = 1.6; Weight 2: (9 × (−1.5) + 1 × 5.5) ÷ 10 = −0.8; Weight 3: (9 × 0.5 + 1 × 3.5) ÷ 10 = 0.8; Gain: (9 × 0.25 + 1 × 1.75) ÷ 10 = 0.4

**The wrong average.** A program that averages the two averages gives the single token as much weight as the other nine together. The loss is then reported as 4.0, and the gradients are 4, +2, 2, and 1. The gradient of weight 2 has changed its sign.

> **Calculation.** The average of the two averages: Loss: (2.0 + 6.0) ÷ 2 = 4.0; Weight 1: (1 + 7) ÷ 2 = 4; Weight 2: (−1.5 + 5.5) ÷ 2 = +2; Weight 3: (0.5 + 3.5) ÷ 2 = 2; Gain: (0.25 + 1.75) ÷ 2 = 1

The program does not stop, and the wrong loss can still fall during training. The fault often stays hidden in pretraining, where nearly all micro-batches hold equally many counted tokens, and appears when the same program is used for conversations.

**To remember.** Divide the summed gradients by the counted tokens of the whole step, over all micro-batches and accelerators. To test a program, cut one batch into different micro-batches: the gradient must stay the same, apart from rounding.

### Clipping

Some batches produce a gradient many times larger than usual, which can be a sign of a sensitive model (see Lecture 3.1 §5). Such a gradient would also influence the steps after it. *Gradient clipping* limits it. The program computes the *norm* of the gradient, the square root of the sum of the squares over all parameters of the model. If the norm exceeds a threshold, all gradients are multiplied by the same factor, so that the norm equals the threshold.

In the example the norm is 2, and the threshold is 1. All four gradients are therefore halved, to 0.8, −0.4, 0.4, and 0.2.

> **Calculation.** Norm and clipping: √(1.6² + 0.8² + 0.8² + 0.4²) = √4 = 2; Factor: 1 ÷ 2 = 0.5; Clipped: 0.8, −0.4, 0.4, 0.2

Because the factor is the same for all parameters, the clipped gradient has the direction of the original one. This holds only if the clipping takes place once, after all gradients have been summed. If each micro-batch were clipped separately, the large gradient of the second would be shortened much more than that of the first, and the mixture of the two would change. In the example, weight 1 would receive a smaller gradient than weight 2, and not one twice as large. In the first step Adam would hide this difference, because it uses the sign alone, but the running averages would carry it into the later steps.

> **Calculation.** Clipping each micro-batch before the sum: Norms: 1.89 for the first micro-batch, 9.72 for the second; Weight 1: (9 × 1 ÷ 1.89 + 7 ÷ 9.72) ÷ 10 = 0.55; Weight 2: (9 × (−1.5) ÷ 1.89 + 5.5 ÷ 9.72) ÷ 10 = −0.66; Weight 1 to weight 2: 0.8 to −0.4 when the sum is clipped, 0.55 to −0.66 here

Pascanu et al. proposed clipping by the norm for recurrent networks, in which gradients can grow exponentially over many time steps. They suggest choosing the threshold from the average norm over many updates [Pascanu et al. 2012, Section 3.2 Scaling down the gradients]. DeepSeek-V3 states a threshold of 1.0 [DeepSeek-AI et al. 2024b, Section 4.2 Hyper-Parameters, ‘Training Hyper-Parameters’]. A threshold cannot be interpreted without the usual norm of the run: at a usual norm of 0.2, a threshold of 1 acts on rare events only, and at a usual norm of 5 on every step. In the run of Open-1B, a model with an openly recorded training, a threshold of 1.0 acted on only 0.16% of the steps [Donaghy et al. 2026, Section 3.4 Convergence Deep Dive, ‘3.4.2 Gradient behavior, Clipping, and Spike Protocol’] after the beginning.

**To remember.** Clip once, after the gradients of the whole step have been summed and averaged. Record the norm before clipping, because a threshold that acts on almost every step is no longer a safeguard against rare events.

### The two averages of Adam

A step could now be the learning rate times the clipped gradient, as in SGD. The gradients of different weights, however, differ in size by orders of magnitude, so that no single rate would suit all of them. In addition, each gradient is a noisy estimate from one batch. Adam addresses both problems with two running averages for every parameter (Kingma and Ba 2014).

The *first average* is that of the gradient. In each step it keeps 90% of its previous value and adds 10% of the new gradient. It smooths the noise: contributions that point in the same direction add up over the steps, and those that change their sign cancel. The *second average* is that of the squared gradient. It keeps, for example, 95% of its previous value and adds 5% of the new square, and its square root states how large the gradients of this weight usually are. The step of a weight is the first average divided by the root of the second.

Both averages start at zero, so that in the first steps they are too small. Adam therefore divides each by the share that it has received so far: after one step, the first by 1 − 0.9 = 0.1, and the second by 1 − 0.95 = 0.05. This is the *correction for the start*.

**The first step of weight 1.** The clipped gradient is 0.8. The first average becomes 0.08, and after the correction 0.8. The second becomes 0.032, and after the correction 0.64. The step is 0.8 divided by the root of 0.64, which is exactly 1. The four parameters give

> **Calculation.** The two averages of weight 1 after the first step: First: 0.9 × 0 + 0.1 × 0.8 = 0.08, corrected 0.08 ÷ (1 − 0.9) = 0.8; Second: 0.95 × 0 + 0.05 × 0.8² = 0.032, corrected 0.032 ÷ (1 − 0.95) = 0.64; Step: 0.8 ÷ √0.64 = 1

|                               | Weight 1 | Weight 2 | Weight 3 |  Gain |
|:------------------------------|---------:|---------:|---------:|------:|
| First average                 |     0.08 |    −0.04 |     0.04 |  0.02 |
| Second average                |    0.032 |    0.008 |    0.008 | 0.002 |
| First average, corrected      |      0.8 |     −0.4 |      0.4 |   0.2 |
| Second average, corrected     |     0.64 |     0.16 |     0.16 |  0.04 |
| Step before the learning rate |        1 |       −1 |        1 |     1 |

With a learning rate of 0.01, each parameter moves by 0.01 against its gradient. All four move by the same amount, although their gradients differ by a factor of up to four.

This is the main property of Adam: the size of the gradient cancels. If all gradients were a thousand times larger, both the average and the root would be a thousand times larger, and the step would be the same. In the authors’ words, the size of a step is approximately bounded by the learning rate [Kingma and Ba 2014, Section 2.1 ADAM'S UPDATE RULE]. Later steps are usually smaller than this bound, because successive gradients disagree, as the folded box below shows. In practice a typical entry is 0.2 to 0.4 of the rate (§6). A weight whose gradients keep their sign moves by nearly the full rate, and one whose gradients change their sign hardly moves.

Two consequences follow for reading a run. First, a constant factor in front of the loss does not change the steps of Adam, apart from its influence on the clipping, whose threshold is fixed. For the same reason clipping does not change the first step of the example. It matters in later steps, where it decides how strongly one unusual gradient counts in the averages. Second, the correction is needed only at the beginning. Without it, the first step of the example would have 0.45 of its size. With 0.999 in place of 0.95, the value that the authors proposed for their tests, it would be about three times too large. Kingma and Ba tested the correction on a small autoencoder with a single hidden layer [Kingma and Ba 2014, Section 6.4 EXPERIMENT: BIAS-CORRECTION TERM], where training without it became unstable when the second share was close to 1 [Kingma and Ba 2014, Section 6.4 EXPERIMENT: BIAS-CORRECTION TERM]. Among the texts held for this course, we found no experiment that isolates its effect in a large language model.

> **Calculation.** The first step without the correction: With 0.9 and 0.95: 0.1 ÷ √0.05 = 0.45 of the full size; With 0.9 and 0.999: 0.1 ÷ √0.001 = 3.2 times the full size

One small constant is left out here. Programs add a number such as $10^{-8}$ to the root, so that a weight whose gradient has always been zero does not cause a division by zero.

**To remember.** In Adam the learning rate sets the size of a step, and the gradients set its direction and how much of the rate is used. If all steps are too large, change the learning rate, because Adam cancels a rescaling of the loss.

### Weight decay

Weights can grow steadily during a long run, because nothing in the prediction loss limits them. Weight decay pulls each weight towards zero by a small fraction of its value in every step. In AdamW this fraction is the learning rate times a setting that is also called the weight decay. DeepSeek-V3 set it to 0.1.

In the example, the fraction is 0.01 × 0.1 = 0.001. Weight 1 changes by −0.001, weight 2 by +0.002, and weight 3 by −0.0005. The gain has no decay. Together with the step of Adam, the update is complete:

> **Calculation.** The change by weight decay: Rate × decay = 0.01 × 0.1 = 0.001; Weight 1: 0.001 × 1 = 0.001, thus −0.001; Weight 2: 0.001 × 2 = 0.002, towards zero, thus +0.002; Weight 3: 0.001 × 0.5 = 0.0005, thus −0.0005

|                        |  Weight 1 |   Weight 2 |   Weight 3 |     Gain |
|:-----------------------|----------:|-----------:|-----------:|---------:|
| Before the update      |         1 |         −2 |        0.5 |        1 |
| Change by Adam’s step  |     −0.01 |      +0.01 |      −0.01 |    −0.01 |
| Change by weight decay |    −0.001 |     +0.002 |    −0.0005 |        0 |
| **After the update**   | **0.989** | **−1.988** | **0.4895** | **0.99** |

An older form adds the decay to the gradient, before the averages. The two forms are equal for SGD but not for Adam, because the added term is then divided by the root of the second average like the gradient itself. As Loshchilov and Hutter explain, weights with large gradients are then decayed less than others [Loshchilov and Hutter 2017, Section 2 Decoupling the Weight Decay from the Gradient-based Update]. If the second averages stayed at the values of the example, the pull on each unit of weight 3 would be twice that on weight 1. In the very first step, in which the decay also enters the second average, it would even have no effect: the added term does not change any sign, and the first step of Adam depends on the sign alone. AdamW applies the decay outside, so that all weights shrink at the same rate.

> **Calculation.** Decay that passes through the second average: Weight 1, root of the second average 0.8: 0.01 × 0.1 ÷ 0.8 = 0.00125 for each unit of the weight; Weight 3, root of the second average 0.4: 0.01 × 0.1 ÷ 0.4 = 0.0025, twice as much; AdamW: 0.01 × 0.1 = 0.001 for both

The evidence for the separate form comes from images. Its authors reported a 15% lower test error [Loshchilov and Hutter 2017, Section 1 Introduction] than with the older form, on the small images of CIFAR-10 and of a reduced ImageNet. For a language model of 124 million parameters, D’Angelo et al. found the same effect from both forms [D’Angelo et al. 2023, Figure 21 (Appendix 4)]. We found no comparison on a large language model. AdamW is thus the established choice, but its advantage over the older form has not been shown at this scale in the texts held here.

Practice also differs in what is decayed. Many recipes exclude the parameters of normalisation layers, which Bergsma et al. call standard practice [Bergsma et al. 2025, Appendix C Experimental Details]. In the tests of D’Angelo et al., decaying them as well made no difference at a decay of 0.1 and gave a worse result at 0.3 [D’Angelo et al. 2023, Figure 20 (Appendix 4)].

**To remember.** Weight decay acts through the product of learning rate and decay, so that a change of the rate also changes the pull towards zero. State which parameters are decayed when a recipe is compared or copied.

### The step as a whole

The order of the operations, the numbers that remain in memory, and the cost follow from the parts above. Figure 1 shows the example from the two micro-batches to the new weights. Its steps cannot be exchanged freely: the sum has to come before the average, the average before the clipping, and the clipping before the running averages, because each result is the input of the next.

**Figure 1.** One update of four parameters, from the gradients of two micro-batches to the new weights. Averaging the two averages reverses the direction of weight 2 (dashed), although each of its steps looks plausible. *Try:* switch to the wrong average, and follow weight 2 to its new value. *Simplified:* the numbers are invented, Adam’s two averages are not drawn, and the rows in the lower part have scales of their own.

With the wrong average, weights 1 and 3 and the gain arrive at the same values as before, since in the first step only the sign counts. Weight 2 moves to −2.008, away from the correct −1.988.

**What is stored.** The two averages remain after the step, and the next one needs them. With 4 bytes for each value they account for 8 of the 16 bytes that Lecture 1.1 §3 counts for each parameter in training. A checkpoint has to contain them, because a run that resumes with averages of zero begins again with first steps of full size, as in the example (see Lecture 5.2, Background section).

**What it costs.** The update performs a small fixed number of operations for each parameter, whereas the forward and backward passes perform about six for each active weight and each token. With millions of tokens in a batch, its arithmetic is negligible. The norm has a different cost: it requires a sum over all parameters on all accelerators, so that in the usual program none can finish its update before all gradients are known (see Lecture 4.3 §3). For optimisers that treat whole matrices, the arithmetic is no longer negligible (§5, §6).

**To remember.** Store both averages with the weights, and expect the cost of the update to lie in the norm, which needs all gradients at once, and not in the arithmetic of Adam.

### The settings of a real run

The learning rate of the example, 0.01, belongs to a single step. In a run it changes from step to step. Large runs usually begin with a *warm-up*, during which the rate rises from about zero to its peak. The example shows a reason to be careful at the start: in the first step every weight moves by the full rate, although only a single gradient is known. This argument is ours, and the evidence for the warm-up is given in a box below. The course of the rate after the warm-up is the subject of §4.

The report of DeepSeek-V3 states every value of its update (DeepSeek-AI et al. 2024b), apart from the small constant:

| Setting                         | DeepSeek-V3                                                                                                                          | Role                                   |
|:--------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------|
| Shares kept by the two averages | 0.9 and 0.95 [DeepSeek-AI et al. 2024b, Section 4.2 Hyper-Parameters, ‘Training Hyper-Parameters’]                                   | how many past steps count              |
| Weight decay                    | 0.1                                                                                                                                  | pull towards zero, times the rate      |
| Threshold for the norm          | 1.0                                                                                                                                  | limit for unusual gradients            |
| Peak learning rate              | $2.2 \times 10^{-4}$, after a warm-up of 2,000 steps [DeepSeek-AI et al. 2024b, Section 4.2 Hyper-Parameters, ‘Training Hyper-Parameters’]         | size of a step                         |
| Batch                           | from 3,072 to 15,360 sequences of 4,096 tokens [DeepSeek-AI et al. 2024b, Section 4.2 Hyper-Parameters, ‘Training Hyper-Parameters’] | noise of the gradient, number of steps |

In tokens, the batch grows from 12.6 to 62.9 million. §2 asks why it grows, §3 how a rate of this kind is found, and §4 how it falls at the end of the run.

> **Calculation.** Batch of DeepSeek-V3 in tokens: 3,072 × 4,096 = 12.6 million at the start; 15,360 × 4,096 = 62.9 million after 469 billion tokens, 5 times as many

**To remember.** When a recipe is copied or compared, ask for the rate and its schedule, the shares of the two averages, the clipping threshold, the decay and what it applies to, and the batch size. A recipe that omits one of them cannot be repeated.

Why runs begin with a warm-up

The sources held for this course give observations and no measured single cause. In a study of image classification with SGD, Goyal et al. introduced a gradual warm-up because their rule for large batches failed while the network changed rapidly at the start [Goyal et al. 2017, Section 2.2 Warmup]. For small transformers with AdamW, Wortsman et al. found that a longer warm-up makes the result less sensitive to the learning rate, most clearly for their larger models [Wortsman et al. 2023, Section 3.2 Measuring the effect of other known interventions, ‘3.2.1 Warm-up’]. The need may depend on the optimiser. The team of Marin, a model of 535 billion parameters, writes that a warm-up is not necessary with Muon [Architecture Decisions for Marin 535B-A23B, Linear LR decay], the optimiser of §5, and kept a short one for the stability of its router, the part that assigns tokens to experts.

**To remember.** Begin with a warm-up when the peak rate is high or untested. Its length is a setting of the recipe, and a rate that fails without one may work with one.

The update in formulas

The five operations can be written in five lines. For step $t$, let $g_t$ be the gradient after the average over all counted tokens, and $\lVert g_t \rVert$ its norm over all parameters. With the threshold $c$, the shares $\beta_1$ and $\beta_2$ that the two averages keep, the learning rate $\eta_t$, and the weight decay $\lambda_{\mathrm{wd}}$, each parameter $w$ changes by

$$
\begin{gathered}
\hat g_t = g_t \cdot \min\!\big(1,\ c / \lVert g_t \rVert\big), \\
m_t = \beta_1\, m_{t-1} + (1-\beta_1)\, \hat g_t, \\
v_t = \beta_2\, v_{t-1} + (1-\beta_2)\, \hat g_t^{\,2}, \\
u_t = \frac{m_t / (1-\beta_1^{\,t})}{\sqrt{v_t / (1-\beta_2^{\,t})} + \epsilon}, \\
w_t = w_{t-1} - \eta_t\, u_t - \eta_t\, \lambda_{\mathrm{wd}}\, w_{t-1} .
\end{gathered}
$$

The averages start at $m_0 = v_0 = 0$, and $\epsilon$ is the small constant. In the first step, $m_1/(1-\beta_1) = \hat g_1$ and $v_1/(1-\beta_2) = \hat g_1^{\,2}$, so that $u_1$ is the sign of the gradient if $\epsilon$ is neglected. The correction loses its effect as $\beta^{\,t}$ approaches zero. With 0.95 it is 90% complete after about 45 steps, and with 0.999 after about 2,300. The symbols $\beta_1$ and $\beta_2$ are those of Adam’s authors and have nothing to do with the transfer time $\beta$ of Lecture 1.1.

**To remember.** The factor of the clip multiplies all parameters alike, whereas the root of the second average is different for each. The first keeps the direction of the gradient, and the second changes it.

The second step, with numbers

A second gradient shows what the two averages do when successive steps disagree. Let the next average gradient be 0.4, 0.4, 0.4, and −0.2. Its norm is 0.72, below the threshold, so that nothing is clipped. Weight 3 receives the same gradient as before, and that of weight 2 and of the gain is reversed.

|                                     |   Weight 1 |    Weight 2 |   Weight 3 |       Gain |
|:------------------------------------|-----------:|------------:|-----------:|-----------:|
| Gradient of the first step, clipped |        0.8 |        −0.4 |        0.4 |        0.2 |
| Gradient of the second step         |        0.4 |         0.4 |        0.4 |       −0.2 |
| First average, corrected            |      0.589 |       0.021 |        0.4 |     −0.011 |
| Second average, corrected           |      0.394 |        0.16 |       0.16 |       0.04 |
| Step before the learning rate       |       0.94 |        0.05 |       1.00 |      −0.05 |
| **After the update**                | **0.9786** | **−1.9865** | **0.4790** | **0.9905** |

Weight 3 again moves by the full rate. The two gradients of weight 2 nearly cancel, and its step is only 5% of the rate. Here the clipping of the first step matters. Without it, the first gradient of weight 2 would have been −0.8, twice as large, and would have outweighed the second: its step would be −0.27 in place of +0.05.

> **Calculation.** The second step of weight 2: First average: 0.9 × (−0.04) + 0.1 × 0.4 = 0.004, corrected 0.004 ÷ (1 − 0.9²) = 0.021; Second average: 0.95 × 0.008 + 0.05 × 0.4² = 0.0156, corrected 0.0156 ÷ (1 − 0.95²) = 0.16; Step: 0.021 ÷ √0.16 = 0.05; New value: −1.988 − 0.01 × 0.05 + 0.001 × 1.988 = −1.9865

**To remember.** Weights whose gradients agree move by the full rate, and weights whose gradients alternate hardly move. A single unusual gradient therefore influences the steps after it, which is what clipping limits.

What weight decay does when data are read once

Weight decay is usually introduced as a means against overfitting, the close fit to data that were seen repeatedly. A large language model, however, reads most of its data once. D’Angelo et al. examined this case with a GPT-2 model of 124 million parameters. The gap between the losses on training and on new data was close to zero even without weight decay [D’Angelo et al. 2023, §3, ¶2], so that there was no overfitting to prevent. Decay nevertheless lowered the training loss itself [D’Angelo et al. 2023, §3, ¶2].

Their explanation is the size of a step relative to the weights. Decay keeps the weights small, and a step of the same size then changes them more. A model without decay, trained with a learning rate chosen to give the same relative steps, followed the same course of the loss [D’Angelo et al. 2023, §3, ¶6], provided that it was trained in 32 bits. In BF16, a 16-bit format, such runs diverged [D’Angelo et al. 2023, §3, ¶6], and decay prevented this. The authors did not conduct truly large experiments [D’Angelo et al. 2023, §4, ¶1].

The case is different when the data are read many times. There a higher decay does limit overfitting, and Lecture 2.3 §2 gives measurements.

**To remember.** Tune weight decay as a setting of the training itself when data are read once, and as a protection against overfitting as well when they are repeated. The first statement rests on a small model.

## 2. Batch size and gradient noise

**In short.** The gradient of a batch is an estimate, and its random error falls with the square root of the batch size: four times the batch halves it. As long as the error dominates, a larger batch saves steps at little additional data. Beyond the critical batch size it mainly consumes data. An early theory predicts this size from the noise of the gradient. This agreed roughly with measurements in two studies, and was too low by several orders of magnitude in a third, on language models with 1 and 7 billion parameters. The size should therefore be measured with short runs. A batch that grows during the run saves steps against a small batch and costs steps against a large one. For Adam, the learning rate is often raised with the square root of the batch, which is a starting point and not a law.

DeepSeek-V3 enlarged its batch fivefold during the first part of its run. More accelerators can work on a larger batch at the same time, and fewer steps are then needed for the same number of tokens. The question is how far this can be taken before the additional tokens of a batch no longer improve the update.

### Noise of a gradient

The gradient that training would ideally follow is the average over all possible data. A batch contains only a sample, and another batch would give a slightly different gradient. The random difference between the gradient of a batch and the ideal one is called *gradient noise*.

If the sequences of a batch are drawn independently, the usual rule for averages applies: the typical error of the average falls with the square root of the number of sequences. Doubling the precision therefore requires four times the data.

**An example with invented numbers.** For one weight, let the ideal gradient be 1, and let the gradients of single sequences scatter around it with a standard deviation of 8. A batch of 16 sequences then has a typical error of 2, twice as large as the gradient itself, so that even its sign is often wrong. With 64 sequences the error is 1, with 256 it is 0.5, and with 1,024 it is 0.25.

> **Calculation.** Noise of the average gradient of one weight: 16 sequences: 8 ÷ √16 = 2; 64 sequences: 8 ÷ √64 = 1; 256 sequences: 8 ÷ √256 = 0.50; 1,024 sequences: 8 ÷ √1,024 = 0.25; Equal to the gradient of 1 at (8 ÷ 1)² = 64 sequences

The benefit of a larger batch thus declines. From 16 to 64 sequences, the update changes from mostly noise to a usable estimate. From 256 to 1,024, four times the computation improves a direction that was already known fairly well. The first range ends at the batch at which the error is as large as the gradient, 64 sequences in the example. McCandlish et al. call this quantity, summed over all weights, the *gradient noise scale* (McCandlish et al. 2018). The number of tokens behind a gradient differs between parts of a model: an expert receives only a part of the batch (§3).

**To remember.** Four times the batch halves the noise of the gradient. A larger batch is worth its data only while the noise is large compared with the gradient.

### The critical batch size

What the noise means for a whole run can be stated with two quantities: the number of steps and the number of training tokens needed to reach a given loss. In the usual description, a run with a very small batch needs the least data but many steps (§3 names results that contradict the first part). With a very large one it needs the fewest steps, which cannot be reduced further, but much more data. McCandlish et al. found that one curve describes the transition in most cases on a range of tasks, from images and games to a small language model [McCandlish et al. 2018, Section 3.1 Quantities Measured]. Kaplan et al. found the same relation for transformers [Kaplan et al. 2020, Section 5.1 Adjustment for Training at B crit ​ ( L ) Brm crit(L)] of two sizes.

The curve has one characteristic point, the critical batch size. There a run needs twice the fewest steps and twice the least data. For a batch $B$ and a critical batch size $B_{\mathrm{crit}}$, the number of steps is $1 + B_{\mathrm{crit}}/B$ times the smallest possible one, and the amount of data is $1 + B/B_{\mathrm{crit}}$ times the smallest possible one.

| Batch, relative to the critical size | Steps, relative to the fewest | Data, relative to the least |
|:-------------------------------------|------------------------------:|----------------------------:|
| a quarter                            |                             5 |                        1.25 |
| equal                                |                             2 |                           2 |
| four times                           |                          1.25 |                           5 |

The first row describes a run that is economical but slow. In the last row, a batch sixteen times larger than in the first makes the run four times shorter and requires four times the data. Which row is best depends on whether time or compute is scarcer.

> **Calculation.** Steps and data at three batch sizes: A quarter of the critical size: steps 1 + 1 ÷ 0.25 = 5 times the fewest, data 1 + 0.25 = 1.25 times the least; The critical size: steps 1 + 1 ÷ 1 = 2 times the fewest, data 1 + 1 = 2 times the least; Four times: steps 1 + 1 ÷ 4 = 1.25 times the fewest, data 1 + 4 = 5 times the least

The word *critical* is used in a second sense as well. Some studies use it for the largest batch that does not yet worsen the loss at a fixed amount of data. The two definitions describe the same effect but give different numbers, so every published value has to be read with its definition. In the following, the first sense means twice the fewest steps, and the second the largest harmless batch.

**To remember.** Well below the critical batch size, more accelerators shorten a run at little cost in data. Well above it, they mainly consume data. Before two values are compared, establish which of the two definitions each one uses.

The critical batch size as a formula

One relation connects steps and data. If $S$ steps with a batch $B$ reach a given loss, and $S_{\min}$ and $E_{\min}$ are the smallest number of steps and of training tokens that can reach it, then $S$ and $E = BS$ obey a simple relation [Kaplan et al. 2020, Section 5.1 Adjustment for Training at B crit ​ ( L ) Brm crit(L)]

$$
\left(\frac{S}{S_{\min}} - 1\right)\left(\frac{E}{E_{\min}} - 1\right) = 1 ,
$$

and the critical batch size is $B_{\mathrm{crit}} = E_{\min}/S_{\min}$ (Kaplan et al. 2020). Solving the relation for the two quantities gives

$$
S = S_{\min}\left(1 + \frac{B_{\mathrm{crit}}}{B}\right), \qquad E = E_{\min}\left(1 + \frac{B}{B_{\mathrm{crit}}}\right).
$$

The theory behind it treats one step of SGD on a loss that is approximated by a quadratic function. It predicts that the critical batch size is close to the noise scale. In the simplified form that is usually measured, the noise scale is the sum of the variances of all gradient components for a single sequence, divided by the squared norm of the ideal gradient. For the single weight of the example this is $8^2/1^2 = 64$. The simplified form assumes that the loss is equally curved in all directions, which its authors themselves call unrealistic [McCandlish et al. 2018, Section 2.2 Gradients, Batches, and the Gradient Noise Scale, ‘Implications and Simplific…].

**To remember.** The relation between steps and data was observed in many experiments. The prediction of its critical point from the noise requires further assumptions, so that the first can hold where the second fails.

### Measurements on language models

The following three studies asked what the critical batch size of a language model depends on. They used different definitions and came to different answers.

| Study                                | Models and optimiser                                            | Sense of *critical* | What the size follows                                                                                                                                     |
|:-------------------------------------|:----------------------------------------------------------------|:--------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------|
| Kaplan et al. (Kaplan et al. 2020)   | transformers of two sizes [Kaplan et al. 2020, Figure 18], Adam | first               | the loss: a loss lower by $13\%$ roughly doubles it [Kaplan et al. 2020, Figure 10]                                                                      |
| Bergsma et al. (Bergsma et al. 2025) | 111 million to 3.3 billion parameters, AdamW                    | first               | the number of training tokens, about with its square root, and not the loss [Bergsma et al. 2025, Section 1 Introduction]                                 |
| Merrill et al. (Merrill et al. 2025) | two OLMo models, 1 and 7 billion parameters, Adam               | second              | the stage of the run: near zero at first, then a rapid rise, and a level of about 4,096 documents [Merrill et al. 2025, Figure 2], or 16.8 million tokens |

On two points the studies agree. Within the range that each of them tested, the critical batch size showed no clear dependence on the size of the model. It was also larger late in a run, or for a longer run, than at the beginning. Whether it goes on growing is less clear, because the studies do not measure the same quantity. Kaplan et al. and Bergsma et al. determine one size for a whole run that reaches a given loss, whereas Merrill et al. measure the size at one point of a run [Merrill et al. 2025, Section 3.1 Method, ‘Implementation Details’]. A level within a run does not exclude that the size for a whole run is larger for a longer one, which Merrill et al. themselves expect [Merrill et al. 2025, Section 3.3 Results: CBS Over Training and Across Model Sizes, ‘Impact of Model and Data…].

**Does the noise predict the size?** The answers differ here as well. McCandlish et al. found that the noise scale predicts the critical size to within an order of magnitude [McCandlish et al. 2018, Section 3 Experiments] on their tasks. Their only language model was a recurrent network with a single layer [McCandlish et al. 2018, Section 3.2 Results, ‘Generative Modeling’], trained with Adam [McCandlish et al. 2018, A.4 Details of Learning Tasks, ‘A.4.3 Generative and Language Modeling’], for which they report good agreement [McCandlish et al. 2018, Section 3.2 Results, ‘Generative Modeling’]. Kaplan et al. found rough agreement [Kaplan et al. 2020, Figure 10] on their transformers. In the study of Merrill et al., by contrast, the noise scale underestimated the measured size by several orders of magnitude [Merrill et al. 2025, Section 3.3 Results: CBS Over Training and Across Model Sizes, ‘Comparison with Gradient…], for both models. The studies differ in the definition, the models, and the length of training. The optimiser alone cannot be the reason, because all three used Adam for their language models (our reading). The noise therefore explains why a critical batch size exists, but its value is not a reliable estimate for a new model.

Merrill et al. instead measure the size directly, with short runs that start from a checkpoint and differ in their batch (box below).

The batch of Kimi K2, 67 million tokens, is four times the level that Merrill et al. measured, and the final batch of DeepSeek-V3 almost four times. This is no contradiction. The two runs used more than twenty times the 600 billion tokens that the study planned for a run, their models are far larger and contain experts, and Kimi K2 uses another optimiser. Each of these differences can move the critical size. The comparison shows how far present runs lie outside the range that has been measured.

> **Calculation.** The plateau in tokens, and two large runs: 4,096 documents × 4,096 tokens = 16.8 million; Kimi K2: 67 ÷ 16.8 = 4.0 times as many; DeepSeek-V3: 15,360 ÷ 4,096 sequences of equal length = 3.75 times

**To remember.** Measure the useful batch size with short runs from a checkpoint of the planned model, or of a smaller one with the same optimiser. Do not rely on the gradient noise alone: it agreed roughly with the measured size in two studies, and was far too low in a third.

Measuring the useful batch with short runs

The procedure of Merrill et al. can be repeated for other models. From one checkpoint, several short runs start, each with a larger batch than the one before and with the same number of tokens. The useful size is the largest batch whose loss at the end is not higher than that of the smaller ones, within a tolerance.

The authors chose 2 billion tokens for each short run [Merrill et al. 2025, Section 3.1 Method, ‘Implementation Details’] and a tolerance of 0.01 in the loss [Merrill et al. 2025, Section 3.1 Method, ‘Implementation Details’]. They leave open how strongly the result depends on the length of the short runs [Merrill et al. 2025, Section 5 Conclusion]. The learning rate has to be adapted for each batch, which the last part of this section treats.

**To remember.** Repeat the measurement at several points of the run, because the useful size changes, and report the length of the short runs and the tolerance with the result.

### A batch that grows during the run

If the useful batch is small at the beginning and larger later, a run can start with a small batch and enlarge it. Large runs differ in this respect, with AdamW as well as with Muon. With AdamW, DeepSeek-V3 enlarged its batch fivefold, whereas the smaller DeepSeek-V2-Lite was trained with a constant one [DeepSeek-AI et al. 2024a, B.1 Model Description, ‘Training Details’]. DeepSeek-V4-Flash increased its batch to 75.5 million tokens [DeepSeek-AI et al. 2026a, Section 4.2 Pre-Training Setups, ‘DeepSeek-V4-Flash’] with Muon for most of its parameters. Kimi K2 kept one size for the whole run [Kimi Team 2025 (Kimi K2), Section 2.5 Training recipe], and the Qwen team did the same after the test described below.

Whether a growing batch is an advantage depends on what it is compared with. Compared with a constant *small* batch, it processes a part of the tokens in larger batches and therefore needs fewer steps. Compared with a constant *large* batch, the final size from the first step on, it needs more steps. It is then worthwhile only if the model becomes better. Three tests are described in enough detail to compare them, and each has its own baseline. *Later tasks* in the table means the loss on the correct answers of question-answering tests [Merrill et al. 2025, Section 4.2 Experimental Setup, ‘Evaluations’]:

| Test                                 | Setting                                                                                                   | Against a constant small batch                                                                                                                                                                                                                    | Against a constant large batch                                                                                                                                                                                                                                                                              |
|:-------------------------------------|:----------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Merrill et al. (Merrill et al. 2025) | 1 billion parameters, Adam, 658 billion tokens                                                            | 43% fewer steps [Merrill et al. 2025, Table 1], final loss 0.005 lower, later tasks slightly worse                                                                                                                                                | 2.3 times the steps, final loss 0.007 lower, later tasks better                                                                                                                                                                                                                                             |
| Qwen (Qiu et al. 2026c)              | expert model with 10.8 billion parameters, Muon, 4 trillion tokens                                        | not tested with the initial size. A constant batch of half the final size, with a learning rate chosen for it, ended 0.007 higher than the large one [Qiu et al. 2026c, Section 3.2 Hyperparameter Scaling, ‘Batch Size at a Large Token Budget’] | 18.8% more steps [Qiu et al. 2026c, Section 3.2 Hyperparameter Scaling, ‘Batch-Size Warmup Is No Longer Necessary’], final loss about 0.0003 higher, no larger than the difference between repeated runs [Qiu et al. 2026c, Section 3.2 Hyperparameter Scaling, ‘Batch-Size Warmup Is No Longer Necessary’] |
| Sakip et al. (Sakip et al. 2026)     | 3 to 32 billion parameters, AdamW, at most 0.33 billion tokens, fixed division of the model over the GPUs | a constant batch of 32 sequences learned most from each token [Sakip et al. 2026, 6.2. End-to-End Convergence] at 3 billion parameters                                                                                                            | the faster of two growing runs against the *fastest* constant batch: less time to the last target loss at 3 and 7 billion parameters, slightly more at 13 billion. At 32 billion, no constant batch reached this loss                                                                                       |

The numbers of steps in the first two rows do not contradict each other, since they refer to different baselines. The tests differ in what the small beginning did for the model. With Adam, in the test of Merrill et al., it seems to have helped slightly in comparison with the large batch: the final loss was lower, though by less than 0.01, the difference that the authors tolerate when they measure the useful batch, and the result on later tasks was better as well (our reading). With Muon, in the test of Qwen, it did not help. The log of nanochat, a small open training program that also uses Muon, by contrast reports small gains [nanochat, experiment log, One more thing (batch size ramp)] from a growing batch, without numbers, and the change was not kept because of the additional code. The optimiser may be the reason why the first two tests differ, because Muon kept its quality at batches at which AdamW became worse, in a study that did not retune all settings of AdamW (§5). The model and the length of the run differ as well, so that the cause is not known.

> **Calculation.** Steps with a growing batch: A batch of 1,024 documents of 4,096 tokens: 4.19 million tokens; Fixed: 658 billion ÷ 4.19 million = 157,000 steps; Growing: 168 billion ÷ 4.19 million + 335 billion ÷ 8.39 million + 155 billion ÷ 16.8 million = 89,000 steps; Saved: 1 − 89 ÷ 157 = 43%

> **Calculation.** Steps of the growing batch against the constant large one: Constant large batch: 658 billion ÷ 16.8 million = 39,000 steps; Growing batch: 89,000 steps, 2.3 times as many

> **Calculation.** Differences after the final decay: Growing against constant small: 2.5486 − 2.5433 = 0.0053; Growing against constant large: 2.5506 − 2.5433 = 0.0073; Later tasks: 1.0076 for the growing batch, 0.9999 for the small, and 1.0193 for the large one

**To remember.** A growing batch saves steps against a constant small batch, and costs steps against a constant large one. Compare it with both, using the planned optimiser, and choose it over the large batch only if the final model is better.

The three tests, and how two teams chose the growth

*Merrill et al.* began with 1,024 documents and doubled the batch after 168 and after 503 billion tokens. The learning rate rose with the square root of the batch. On the measure of later tasks, in which lower is better, the growing batch reached 1.008, the small batch 1.000, and the large one 1.019 [Merrill et al. 2025, Table 2]. The paper reports one result for each variant.

*Qwen* enlarged the batch in equal parts from 6.3 to 25.2 million tokens, which it reached after 524 billion tokens [Qiu et al. 2026c, Section 3.2 Hyperparameter Scaling, ‘Batch-Size Warmup Is No Longer Necessary’], once with the unchanged peak rate and once with a lower one.

*Sakip et al.* let the noise of the gradient decide when to enlarge the batch, after multiplying it by a factor of 2 that they chose themselves [Sakip et al. 2026, 6.1. Experimental Setup, ‘GNS estimation’], and which in their own words only partially corrects the gap [Sakip et al. 2026, 6.6. GNS Validation] to the critical size. The noise thus indicated when to enlarge the batch, but not the size itself. With the division of the model over the GPUs held fixed, the better of two growing runs needed 59.0 minutes to the last target loss at 3 billion parameters, against 67.3 for the fastest constant batch [Sakip et al. 2026, Table 1]. At 3 and 7 billion parameters, the slower of the two growing runs needed more time than the fastest constant batch. The method that the authors propose also changes the division over the GPUs when the batch grows. With it, the growing batch was at least about as fast as the best run without it [Sakip et al. 2026, 6.2. End-to-End Convergence] at every target, and the fastest at the last one for all four models. These times therefore also depend on how fast the machine processes each batch, and runs of at most 0.33 billion tokens show only the very beginning of a large run (Sakip et al. 2026).

> **Calculation.** Time to the last target loss, growing against the fastest constant batch: 3B: 59.0 ÷ 67.3 minutes = 0.88, or 12% less; 7B: 71.6 ÷ 77.2 = 0.93, or 7% less; 13B: 88.9 ÷ 86.7 = 1.03, or 3% more; 32B: 85.7 minutes, and no constant batch reached this loss

Two teams of large runs state how they chose the growth. MiniMax-01, with 456 billion parameters and AdamW, went from 16 to 128 million tokens. Its team fitted the critical batch size as a function of the loss on small models and doubled the batch when the corresponding loss was reached [MiniMax et al. 2025a, Section 4.2 Training Strategy]. The team of Mistral Large 4, a model with one trillion parameters, 52 billion of them active [Mistral Large 4, Abstract], also uses AdamW and predicts the best batch by a law fitted to smaller models. It found a growth from a quarter to twice the predicted batch best for the model [Mistral Large 4, Section 2.3.1 Batch size ramp-up]. It nevertheless chose one to four times the predicted batch, because large batches made better use of its machine [Mistral Large 4, Section 2.3.1 Batch size ramp-up]. The report gives no numbers for this comparison.

**To remember.** A schedule for the batch is a compromise between the tokens and the time that a run needs. When a report gives one, look for the baseline, the measure, and the learning rate at each size.

### Learning rate and batch size

A larger batch gives a more reliable direction, which permits a larger step. When the batch size of a tuned recipe changes, its learning rate therefore has to be chosen anew.

For SGD, the simplest rule is linear: twice the batch, twice the rate. Goyal et al. introduced it for image classification [Goyal et al. 2017, Section 2.1 Learning Rates for Large Minibatches]. For Adam, Malladi et al. derived a square root instead [Malladi et al. 2022, Abstract]. The reason lies in the second average of §1. When the noise dominates, the root of this average measures mainly the noise, and Adam divides by it. Four times the batch halves the noise, so that Adam already doubles the relative weight of the ideal gradient by itself. Doubling the rate as well keeps the progress for each token the same. They tested the rule on images, a RoBERTa model, and a small GPT (Malladi et al. 2022). In its complete form it also shortens the memory of the two averages [Malladi et al. 2022, Section 5 Square Root Scaling Rule] in proportion to the batch.

**An example.** A recipe has been tuned at a rate of $2 \times 10^{-4}$, and the batch is enlarged fourfold. The square root suggests $4 \times 10^{-4}$, and the linear rule $8 \times 10^{-4}$. The two differ by a factor of two after a single change of this size.

> **Calculation.** Learning rate for four times the batch: Square root: 2 × 10⁻⁴ × √4 = 4 × 10⁻⁴; Linear: 2 × 10⁻⁴ × 4 = 8 × 10⁻⁴

Experiments support neither rule in general. With Adam, the evidence is thin. McCandlish et al. found that with Adam the best rate grows with an exponent between 0.5 and 1.0, depending on the task, and then becomes roughly constant [McCandlish et al. 2018, Section 3.1 Quantities Measured]. Shallue et al. tuned the rate separately for each batch size in 35 combinations of model, data, and training algorithm, all of them SGD with or without momentum and none with Adam. It did not always follow a linear or a square-root rule, and in some cases it even decreased [Shallue et al. 2018, Section 4.7 The Best Learning Rate and Momentum Vary with Batch Size]. Both studies used small networks. In a mixture of experts with 23 billion parameters trained with AdamW, Tao et al. raised the rate with the square root at each increase of the batch, and still saw the course of the loss change at the later increases [Tao et al. 2026, Section 16.3 An Empirical Exponent of 0.53 Smoothed Batch Transitions in Internal Tuning]. An exponent of 0.53 in place of 0.5 [Tao et al. 2026, Section 16.3 An Empirical Exponent of 0.53 Smoothed Batch Transitions in Internal Tuning] removed this more often in their tests. The correction is small, because at a doubled batch it raises the rate by only about 2% more than the square root [Tao et al. 2026, Section 16.3 An Empirical Exponent of 0.53 Smoothed Batch Transitions in Internal Tuning]. In this run the square root was therefore a good approximation (our reading) (Tao et al. 2026). DeepSeek-V3 followed neither rule: it kept its rate constant after the warm-up of 2,000 steps [DeepSeek-AI et al. 2024b, Section 4.2 Hyper-Parameters, ‘Training Hyper-Parameters’], while its batch was still growing.

**To remember.** With Adam, multiply the rate by the square root of the change in batch size to obtain the centre of a search, and then test values below and above it. The batch size and the rate form one setting and should be tuned together.

#### The condition behind the square-root rule (research level)

The square root follows from a condition on the noise. In the limit of small steps, the path of the weights under SGD or Adam can be described by a stochastic differential equation, an equation of motion with a random term. Two runs with different batch sizes behave alike if they lead to the same equation. Malladi et al. derived this equation for Adam and proved the approximation [Malladi et al. 2022, Section 1 Introduction], under conditions on the distribution of the noise. The proof applies directly only after a first phase that is the same for all rates [Malladi et al. 2022, Section 5 Square Root Scaling Rule], although their experiments worked without one. The complete rule has a limit that is visible without a proof: with $\beta_1 = 0.9$, a batch ten times larger would leave the first average no memory at all.

Mlodozeniec et al. extend the condition to AdamW. In their rule [Mlodozeniec et al. 2025, Section 2.2 Hyperparameter transfer across batch-size], the learning rate and the weight decay both grow with the square root of the factor by which the batch grows. The pull towards zero in each step, their product, then grows in proportion to the batch, and the pull for each token stays the same. The condition says that two runs behave alike. It does not say that either of them has the best rate, which is one reason why measured values can deviate from the rule.

## 3. Hyperparameters from small to large models

**In short.** The large run is trained once, so its learning rate and other hyperparameters are chosen on small models. In the usual setup the best learning rate of a narrow model is too large for a wide one, because the output of a wider layer changes more for the same step. Parameterisations such as µP scale the initial weights and the learning rate of each kind of weight with the width, so that the best values stay the same. Experts add a further condition: the small model should have the same active share, and experts of the same size relative to the width. Where no rule is known, teams fit a law for how the best value moves, which describes only the architecture, optimiser, and data that were tested.

§2 treated the batch size and the rate of one model. This section treats models of different size. Lecture 3.0 §6 explains why a comparison of designs on small models misleads if the small models are tuned badly. Tuning them well requires a rule for how the best values change with the size of the model.

### Why the best learning rate changes with width

Consider one weight matrix that maps a vector of width $h$ to an output. Under Adam every entry of the matrix moves by about the learning rate in each step, whatever the size of its gradient (§1). One output is a sum over the $h$ inputs. Because the gradient is built from these same inputs, the changes of the entries point the same way as the inputs, and their effects on the output largely add up instead of cancelling. The change of the output therefore grows about in proportion to $h$.

**An example.** The following calculation gives an upper bound, because it assumes that every entry moves by the full learning rate and that all effects add up. Take inputs and outputs of size about 1 and a learning rate of 0.001. At width 256 one step then changes an output by about 0.26, a quarter of its size, and at width 4,096 by about 4.1, sixteen times as much and several times the output itself. Real steps are smaller, but the ratio between the widths remains about the same. Dividing the learning rate of the wider matrix by 16 restores the change. A learning rate tuned on the narrow model is thus far too large for the wide one, and a run that uses it may diverge.

> **Calculation.** Upper bound of the change of an output in one step: Width 256: 256 × 0.001 = 0.26; Width 4,096: 4,096 × 0.001 = 4.1, 16 times as much; Corrected learning rate: 0.001 × 256 ÷ 4,096 = 6.25 × 10⁻⁵, which gives 0.26 again

Yang et al. observed this in transformers: with the usual initialisation and one learning rate for all weights, the best learning rate changed with the width, whereas it stayed the same under their own rules [Yang et al. 2022, Section 1 Introduction].

**To remember.** The same learning rate moves the outputs of a wider layer more. A value tuned on a narrow model cannot be copied to a wide one without a rule.

### Rules that keep it constant

The *maximal update parameterisation* (µP) of Yang et al. sets the scale of the initial weights and the learning rate of each kind of weight as a function of the width. With it, a step changes each layer by a similar amount at any width [Yang et al. 2022, Section 1 Introduction]. For Adam the rule is the correction of the example: the learning rate of the hidden matrices is divided by the factor by which the width grows, while that of the input embeddings and the biases stays unchanged. The procedure built on it is to set up the large model by these rules, tune a small one, and use its best values for the large one without further tuning [Yang et al. 2022, Abstract]. For a model of 6.7B parameters, the tuning cost 7% of the pretraining [Yang et al. 2022, Section 7.4 GPT-3].

The rules have limits. They do not cover the settings that prevent overfitting, because these depend on the amount of data, which the rules do not contain [Yang et al. 2022, E.1 Further Discussions on Hyperparameter Categories, ‘Hyperparameters That Don’t Transfe…]. The small model also needs a minimum size, for example a width of 256 and a depth of 4 [Yang et al. 2022, Section 6.1 Empirical Validation and Limitations].

Depth needs a rule of its own, because with more layers the sum of their changes to the residual stream grows. One such rule, CompleteP, is described in the box below.

**To remember.** Scale each kind of weight by its own rule for width and depth, tune at a sufficient minimum size, and tune the settings against overfitting, such as weight decay, separately.

### What experts change

The rules of µP assume layers in which every weight sees every token. Jiang et al. point out that an expert sees only the active share of the tokens of a batch, whereas attention and the router, which assigns tokens to experts, see all of them [Jiang et al. 2026a, Section 3.2 Scaling that preserves sparsity versus topK], so that settings should not be expected to transfer across different shares.

In Kimi K2 a batch holds about 67 million tokens. If the load is even, each of the 384 experts of a layer receives about 1.4 million of them. An expert’s gradient thus averages over 48 times fewer tokens than that of an attention matrix, and can be expected to be noisier (our reasoning).

> **Calculation.** Tokens for one expert of Kimi K2 in one step: 67 million × 8 ÷ 384 = 1.4 million; Against all tokens of the batch: 67 ÷ 1.4 = 48 times fewer

Two studies give the conditions under which the rules still hold. Małasnicki et al. derive a µP for expert layers, in which the experts are scaled like hidden matrices and the router like an output layer [Małaśnicki et al. 2025, Section 3.4 Derivation, ‘3.4.2 Optimizer step’]. The learning rate then transfers across width. A larger number of experts shifted it only slightly [Małaśnicki et al. 2025, Section 4.4 Scaling other MoE dimensions], but a change of granularity, the division of the same feed-forward capacity into more and smaller experts, broke the transfer [Małaśnicki et al. 2025, Section 4.4 Scaling other MoE dimensions]. Jiang et al. keep the share of active experts fixed, add rules for the number and the size of the experts, and report reliable transfer from 51M to 2B total parameters at a fixed token budget [Jiang et al. 2026a, Abstract].

**To remember.** Give the small model the same active share as the large one, and experts of the same size relative to the width. Where this is not possible, use a parameterisation with a rule for them, or tune both as well.

### Fitting the best value

The alternative to a rule is to measure how the best value moves. Many small runs find the best learning rate at each size, and a fitted power law extends it to the large model. Tian et al. did this for sparse models with 1,800 runs of up to 6B parameters, and found that the best learning rate and batch size change with the active share, in a way that neither the total nor the active parameters explain alone [Tian et al. 2026, Abstract]. Their law, $\eta^{*}=0.8343\,C^{-0.1385}A^{0.1361}$ [Tian et al. 2026, Table 4], contains the training compute $C$ and the active share $A$. At equal compute, halving the active share lowers the predicted rate by 9%.

> **Calculation.** Half the active share in the fitted law: At equal compute: 0.5^0.1361 = 0.91, or 9% lower

Li et al. fitted a law of this kind, the *Step Law*, to more than 3,700 runs, among them dense models of 0.2 to 1.1 billion parameters (Li et al. 2025g). In their law the best learning rate falls with the size of the model and rises with the number of training tokens, whereas the best batch size depends on the tokens alone [Li et al. 2025g, Abstract]. For ten times the data it is about 3.7 times as large. Here the *best* batch is the one with the lowest loss at a given amount of data, a third quantity beside the two critical sizes of §2. A smaller batch than the best one then gives a higher loss, although by the usual description of §2 it should only cost time. Porian et al. also found a best batch size, below which the result becomes worse [Porian et al. 2024, Section 3.5 Correcting batch size, learning rate and β 2 beta2] for models of 5 to 108 million parameters, and add that the settings of the optimiser may need further tuning [Porian et al. 2024, Section 3.5 Correcting batch size, learning rate and β 2 beta2].

> **Calculation.** Best batch for ten times the data: 10^0.571 = 3.7

The two studies disagree on experts. Li et al. report that their law holds for dense and sparse models alike [Li et al. 2025g, Section 1 Introduction], and tested its prediction on an expert model of 6.5B parameters. Tian et al. find that the active share matters. Neither law has been tested near the size of the running examples in these papers, so that a value extrapolated from them to such a model would be a guess.

**To remember.** A fitted law describes the architecture, optimiser, and data on which it was fitted. Do not assume that it still holds when one of them changes.

The rules in detail

For Adam, the rules of µP are rows of Yang et al.’s Table 3. The *fan-in* of a matrix is its number of inputs, which for a hidden matrix grows with the width. With $h$ the width of the large model and $h_0$ that of the small one, In µP the Adam learning rate of hidden and output weights scales as 1/fan-in, while that of input weights and biases does not change with width [Yang et al. 2022, Table 3], so that hidden matrices receive $\eta_0\,h_0/h$. Hidden weights keep initial variance 1/fan-in, while output weights are initialised with variance 1/fan-in squared instead of 1/fan-in [Yang et al. 2022, Table 3]. The attention scores are divided by the width of a head instead of its square root, because queries and keys become correlated during training, so that their product $q^{\top}k$ grows roughly in proportion to this width [Yang et al. 2022, Section 4 Unlocking Zero-Shot Hyperparameter Transfer with μ mu P, ‘Transformers with μ m…].

The rules for depth multiply the contribution of each layer to the residual stream by $L^{-\alpha_L}$, where $L$ is the number of layers and the exponent $\alpha_L$ lies between 1/2 and 1. Dey et al. argue for the exponent 1, the rule that they call CompleteP, because no other exponent ensures complete feature learning when width and depth grow [Dey et al. 2025, Section 1 Introduction]. Models of 1.9B parameters, 1.5B without the embeddings, save 11.8% and 34.4% of the operations when trained with this exponent [Dey et al. 2025, Section 1 Introduction] instead of µP, the first for a model of the best shape and the second for a deep, narrow one. Mlodozeniec et al. found transfer for every exponent in this range, and a slightly lower loss at 1/2 for their largest model [Mlodozeniec et al. 2025, Section 2.1 Hyperparameter transfer across model size].

Dey et al. argue against 1/2, because the residual blocks then become linear in the limit of infinitely many layers [Dey et al. 2025, Section 6 Desiderata for Hyperparameter Transfer, ‘Complete Feature Learning’], and extend the rules to the learning rates of biases and normalisation layers, and to AdamW’s weight decay and $\epsilon$ [Dey et al. 2025, Section 1 Introduction]. With $\alpha_L = 1$ the learning rate of the hidden matrices, $\eta_0\,(h_0/h)\,(L/L_0)^{\alpha_L - 1}$, no longer depends on the depth.

**To remember.** µP divides the learning rate of hidden matrices by the growth of the width. CompleteP adds a scale for each layer so that the same rate also suits more layers.

Fitted rates tested on large models

Two teams tested a fitted rate on a large model. Qwen fitted a law for a new architecture with Muon and compared it on a model of 156B parameters, of which 7B are active, with its previous recipe, which also used a smaller batch [Qiu et al. 2026c, Section 3.2 Hyperparameter Scaling, ‘Learning Rate at a Larger Model Scale’]. The previous recipe ended $7.8\times 10^{-3}$ above the predicted optimum in loss, and four settings near the prediction ended within $7\times 10^{-4}$ of each other [Qiu et al. 2026c, Section 3.2 Hyperparameter Scaling, ‘Learning Rate at a Larger Model Scale’]. Kim et al. combined both routes for a model of 155B: a µP across width, then a fit across the number of tokens. Their only test at full size is one stable run, because sweeps that would verify the rate are computationally infeasible [Kim et al. 2026g, Section 5 Conclusion]. The reports of DeepSeek-V3 and Kimi K2 do not say how their learning rates were chosen, so neither can be cited as an example of µP or of a fitted law.

**To remember.** A fitted rate has been checked at full size against one earlier recipe, and otherwise only by the stability of a single run.

#### Length of the run and weight decay (research level)

A change in the length of the run also moves the best values. Mlodozeniec et al., whose rule for the batch size is given in §2, find for AdamW that over a longer run the best learning rate falls roughly as $\frac{1}{\sqrt{\kappa}}$ [Mlodozeniec et al. 2025, Section 2.3 Hyperparameter transfer in training duration], where $\kappa$ is the factor by which the steps grow and everything else, including the batch, is unchanged. In the Step Law, by contrast, the best rate rises with the number of tokens, but the best batch grows as well. With separate settings for 13 kinds of module, tuned at 50M parameters, per-module hyperparameters transferred to 1.3B parameters and 26B tokens (420 times the compute) reach equal loss 27% faster [Mlodozeniec et al. 2025, Section 3.3 Optimal per-module hyperparameters transfer with scale]. Bordelon et al. had combined µP with a factor of $1/\sqrt{\text{depth}}$ on each residual branch [Bordelon et al. 2023, Abstract].

Weight decay has a scale of its own. Bergsma et al. express it as a time scale in units of the run, $\tau_{\mathrm{wd}}$ = (batch size in tokens) / $(\eta_{\max} \lambda_{\mathrm{wd}} D)$ for $D$ training tokens and a peak learning rate $\eta_{\max}$ [Bergsma et al. 2025, Section 2.2 Methods: The AdamW timescale for LLMs, τ tau , and its scaling], whose best value falls from around 1.0 at 1 token per parameter to 0.01 [Bergsma et al. 2025, Section 2.4 Results: τ tau and scaling λ lambda] at 1,000 tokens per parameter. CompleteP holds this time scale fixed instead, and the two rules have not been compared in the texts read here.

## 4. Learning-rate schedules

**In short.** The learning rate is not constant during a run. A cosine schedule lowers it smoothly from the start and has to know when the run will end. A schedule with a long constant phase and a short final decay, warmup-stable-decay (WSD), can be stopped, extended, or branched at any checkpoint of the constant phase, and in small studies it matches the cosine schedule after a decay of 10 to 20% of the run. A law fitted on one small model describes why: in it, progress depends on the sum of the learning rates, and the decay at the end brings an additional reduction of the loss. In 2026 Kimi K3 and Marin returned to a decay over the whole run, which was better in their own comparisons.

§3 explained how the peak learning rate is chosen. A run also needs its course: a short warm-up from zero (§1), then a high rate, and a lower one at the end. The course affects the final loss, and also the freedom to change the plan of a run that is already under way. Lecture 2.3 §5 describes the data that large runs read while the rate falls.

### Decay over the whole run

The cosine schedule lowers the rate after the warm-up along half a period of a cosine, from its peak at the start to a minimum at a chosen last step. The last step is fixed when the run starts, and the schedule is best only if the run ends there. Hoffmann et al. found that a schedule longer than the run by more than 25% noticeably degrades the result [Hoffmann et al. 2022, D.1 Approach 1: Fixing model sizes and varying training sequences]. In a sweep on a small model, a schedule that ended before the run was not optimal either [Hu et al. 2024a, Section 4.1 Analysing Cosine LRS].

**To remember.** A cosine schedule has to know the end of the run. In two studies, a run that stopped earlier or went on longer than its schedule lost quality.

### A constant phase with a late decay

The alternative keeps the rate constant after the warm-up and lowers it only in a final phase. MiniCPM proposed to divide training into a stage of high learning rate and a stage of decay [Hu et al. 2024a, Section 4.2 WSD LRS] and called the schedule warmup-stable-decay (WSD). In MiniCPM’s runs with a model of 36 million parameters, a decay over 10% of the tokens sufficed for the best result, while 2.5% did not [Hu et al. 2024a, Section 4.3 Experiments]. Hägele et al. compared it with the cosine schedule on a model of 210M parameters and found that the best schedules of both kinds performed almost identically, also when the length of the run changed [Hägele et al. 2024, Section 3.2 Experimental Comparison]. In a sweep at 124M parameters, a decay longer than about 20% of the run brought no further benefit [Hägele et al. 2024, Section 3.2 Experimental Comparison].

The gain is freedom. Any checkpoint of the constant phase can be finished by a decay, and the run can go on from the checkpoint before the decay at the high rate [Hu et al. 2024a, Section 4.3 Experiments], so that one run yields models for several lengths. The checkpoints of the constant phase have to be kept for this.

Both models use a long constant phase and a late decay. Kimi K2 held $2 \times 10^{-4}$ for 10T tokens and then decayed it to a tenth over 5.5T [Kimi Team 2025 (Kimi K2), Section 2.5 Training recipe]. DeepSeek-V3 held $2.2 \times 10^{-4}$ for 10T tokens and decayed it to a tenth over 4.3T [DeepSeek-AI et al. 2024b, Section 4.2 Hyper-Parameters, ‘Training Hyper-Parameters’], followed by two constant steps over the last 500B tokens. The decay takes 35% of the run of Kimi K2 and 29% of that of DeepSeek-V3, more than the 10 to 20% that the small studies found sufficient.

> **Calculation.** Share of the run in which the learning rate falls: Kimi K2: 5.5 ÷ 15.5 trillion = 35%; DeepSeek-V3: 4.3 ÷ 14.8 trillion = 29%, or 32% with its last constant steps

**To remember.** A constant rate with a late decay lets any checkpoint of the constant phase become a finished model, so the length of the run can still be changed.

### Why a late decay suffices

A high rate held for most of the run might seem to waste progress that a falling rate would have made. A fitted formula describes why it need not.

Tissue et al. fitted a formula, the *annealing law*, which predicts the loss at each step from two sums. The first, $S_1$, is the area under the curve of the learning rate [Tissue et al. 2024, Section 3.1 Similarity between Learning Rate, Gradient Norm, and Loss, ‘Training Discount…], the sum of all rates so far, and stands for progress. The second, $S_2$, adds up past reductions of the rate with a slowly fading memory, and gives the additional reduction of the loss during the decay [Tissue et al. 2024, Abstract]. A constant rate has the largest $S_1$ and no $S_2$. A cosine schedule earns $S_2$ but loses half of $S_1$, whereas a decay over the last fifth of a run loses only a tenth.

> **Calculation.** Sum of the learning rates, as a share of a constant schedule: Cosine to zero: 50%; Constant for 80% of the steps, then linear to zero: 80% + 20% ÷ 2 = 90%

The constants were fitted on runs of 20,000 steps [Scaling Law with Learning Rate Annealing, Section 1 Introduction] of one model of 594M parameters. The authors then tested the law on four other schedules, among them a late decay over 20% of the run, in runs of 60,000 steps [Tissue et al. 2024, Section 3.4 Experiments, ‘Fitting and Prediction Results’]. It was wrong by 0.2% on average at best [Tissue et al. 2024, Section 3.4 Experiments, ‘Fitting and Prediction Results’], and it predicts a decay over about 10% to 20% of the run as the best [Tissue et al. 2024, Section 4.5 Determining Optimal Annealing Ratio of WSD LRS]. Figure 2 applies it to 60,000 steps, where the two schedules differ visibly. The curves are our calculation with the published constants. They show what the law implies for these schedules, and not measured runs.

**Figure 2.** In the annealing law, a late decay (shaded) brings the loss below that of a cosine schedule, although it was higher when the decay began. *Try:* a decay over 2% of the run, which leaves almost no advantage, and one over 60%. *Simplified:* these are predictions, not measured runs. The law was fitted to runs of 20,000 steps of one model at one peak rate, and its authors tested it at 60,000 steps with other schedules. Warm-up and the losses of the first tenth are not drawn.

**To remember.** In the fitted law, progress depends on the sum of the learning rates, and the decay adds a reduction of its own. A late decay keeps most of the sum and still collects most of the gain of the decay.

### Choices in large runs

Reports of 2026 choose different schedules. MiniMax-M4 keeps a warmup-stable-decay schedule [MiniMax et al. 2026, Section 4.2 Training Setups, ‘Training Strategy’], whereas two others decay the rate over the whole run. In the scaling study of Kimi K3, a cosine decay consistently ended at a lower loss than warmup-stable-decay when each had its own best settings [Team et al. 2026b, Section 3.2 Scaling Law]. The report gives no numbers for the difference, and warns that a comparison with shared settings favours one of the two. Marin also found that a linear decay over the whole run was better [Architecture Decisions for Marin 535B-A23B, Linear LR decay] in a sweep of small models, and attributes this to its optimiser, which holds the norm of each weight matrix fixed (§6).

**To remember.** Tune each schedule with its own peak rate. Prefer a constant phase when the end of the run may change. When it is fixed, test a decay over the whole run as well: two teams found it better in 2026, whereas earlier small studies found the two equal.

Formulas of the two schedules

After the warm-up the cosine schedule sets the rate at step $s'$ of the remaining $S'$ steps to

$$
\eta_{\min} + \tfrac12\,\Delta\eta\,\big(1 + \cos(\pi s'/S')\big),
$$

with $\Delta\eta = \eta_{\max} - \eta_{\min}$.

Warmup-stable-decay has a warm-up that ends at step $W$, a stable stage that ends at step $T$, and a decay for the rest of the run [Hu et al. 2024a, Section 4.2 WSD LRS]. With a share $\rho_{\mathrm{dec}}$ of a run of $S$ steps for the decay, which begins at step $s_{\mathrm d} = (1-\rho_{\mathrm{dec}})\,S$, the rate is

$$
\begin{gathered}
\eta_s \;=\; \begin{cases} \eta_{\max}\, s / W & s < W \\ \eta_{\max} & s < s_{\mathrm d} \\ \eta_{\min} + \Delta\eta\, g(x) & \text{after}, \end{cases} \\
x = \frac{s - s_{\mathrm d}}{S - s_{\mathrm d}},
\end{gathered}
$$

where $g$ falls from 1 to 0, linearly as $g = 1 - x$, or as $g = 1 - \sqrt{x}$, the form that Hägele et al. prefer. MiniCPM instead uses exponential annealing [Hu et al. 2024a, Section 6.2 Training Stages].

**To remember.** The cosine schedule needs its last step in advance, and warmup-stable-decay only the start of its decay.

The annealing law with numbers

The law reads, in our notation,

$$
\begin{gathered}
\bar{\mathcal L}(s) = \bar{\mathcal L}_\infty + A_{\mathrm{ann}}\, S_1^{-\gamma_S} - C_{\mathrm{ann}}\, S_2, \\
S_1 = \sum_{i \le s} \eta_i, \\
m_i = \lambda_{\mathrm{m}}\, m_{i-1} + (\eta_{i-1} - \eta_i), \\
S_2 = \sum_{i \le s} m_i ,
\end{gathered}
$$

in the authors’ notation $L(s)=L_{0}+A\cdot S_{1}^{-\alpha}-C\cdot S_{2}$ [Tissue et al. 2024, S0.Ex1]. The factor $\lambda_{\mathrm{m}}$ determines how fast the memory of past reductions fades, and lies typically between $0.99$ and $0.999$ [Tissue et al. 2024, Section 1 Introduction], so that a reduction of the rate goes on lowering the predicted loss for some hundreds to a thousand steps. The constants of the main fit, given in a caption, are L(s) = 2.628 + 0.429 · S1^−0.550 − 0.411 · S2 [Scaling Law with Learning Rate Annealing, Section 1 Introduction] for a peak rate of $2 \times 10^{-4}$ (Tissue et al. 2024).

With these constants, $\lambda_{\mathrm{m}} = 0.999$, and the warm-up ignored, a constant schedule, a cosine to zero, and a decay over the last 20% give the following.

> **Calculation.** The annealing law at 20,000 and 60,000 steps: Constant: S₁ = 4.00, S₂ = 0.000, loss 2.828 at 20,000 steps and 2.737 at 60,000; Cosine to zero: S₁ = 2.00, S₂ = 0.198, loss 2.840 at 20,000 steps and 2.706 at 60,000; Constant, then a linear decay over the last 20%: S₁ = 3.60, S₂ = 0.151, loss 2.778 at 20,000 steps and 2.669 at 60,000; Late decay against constant, S₁: 3.60 ÷ 4.00 = 90%; Late decay against cosine, S₂: 0.151 ÷ 0.198 = 76%

| Schedule                        | $S_1$, 20,000 steps | $S_2$, 20,000 steps | Loss, 20,000 steps | Loss, 60,000 steps |
|:--------------------------------|----------------------:|----------------------:|-------------------:|-------------------:|
| constant                        |                  4.00 |                     0 |              2.828 |              2.737 |
| cosine                          |                  2.00 |                 0.198 |              2.840 |              2.706 |
| warmup-stable-decay, 20% linear |                  3.60 |                 0.151 |              2.778 |              2.669 |

The values at 60,000 steps lie beyond the fitted runs, at the length at which the authors tested the law with other schedules. At 20,000 steps the cosine schedule ends behind even the constant rate, and at 60,000 steps ahead of it, as the paper reports: the cosine schedule is better than a constant rate in longer runs and worse in shorter ones [Tissue et al. 2024, Section 4.3 It verifies and explains the phenomenon, where constant LRS gets a lower loss…].

**To remember.** In the fitted law, a late decay keeps 90% of the progress of a constant rate and collects three quarters of the gain of a cosine decay.

#### Limits of the studies of schedules (research level)

The controlled studies are small. Hägele et al. train up to 1B parameters, with one short run at 8B, and make no claim to have found the best schedule [Hägele et al. 2024, Section 8 Conclusion]. In Wen et al.’s runs from 0.1B to 1.2B parameters, the validation losses of their schedule WSD-S and of the cosine schedule never differ by more than 6e-3 [Wen et al. 2024, Figure 10]. The annealing law was fitted on one model of $594$ M non-embedding parameters [Tissue et al. 2024, Section 3.4 Experiments, ‘Experimental Setups’], and its constants hold for one choice of training and validation data, of model size, and of the other training settings, such as the warm-up, the peak rate $\eta_{max}$, and the batch size [Tissue et al. 2024, Section 3.3 Final Formulation, ‘Scaling Law with LR Annealing’]. The authors acknowledge that it rests mainly on empirical observation and not on a rigorous proof [Scaling Law with Learning Rate Annealing, Section 6 Discussion] (Tissue et al. 2024). Wang et al. find that the best share of the decay changes with the peak learning rate according to a power law [Wang et al. 2025c, Across L ​ R m ​ a ​ x LRmax Transferability, ‘Observation 1: R opt Rtextopt Scaling Acro…], so the best length of the decay is not one number. The instabilities that appear during the phase of high rate are the subject of Lecture 3.1.

Wen et al. conjecture that the loss resembles a river valley [Wen et al. 2024, Abstract]: it falls slowly along the floor of the valley, while the walls are steep. A high rate moves fast along the valley, but the noise of the gradients makes the weights bounce between its walls [Wen et al. 2024, Section 1 Introduction]. A short decay then brings the weights down to the floor and keeps the distance travelled along it.

Nemotron 3 Ultra shows what a constant phase is worth in practice. After a divergence at about 16T tokens, starting the decay from the checkpoint at 15T tokens [NVIDIA et al. 2026b, Section 2.7 Model Stability, ‘Divergence 2: Undetermined’] mitigated it, and the run was shortened to 20T. The plan could be changed because a decay can begin at any checkpoint of the constant phase.

## 5. Matrix optimisers

**In short.** Adam adjusts each number of a weight matrix separately. The gradient of a matrix, however, usually has a few strong directions and many weak ones, and a step along it moves the weights mostly in the strong ones. Matrix optimisers equalise the directions. Muon does so cheaply: it replaces the step by a matrix whose directions all have about the same strength, computed with five rounds of matrix products. In one study of dense models of up to 1.5B parameters, trained on about as many tokens as is most economical for their size, it needed about half the training operations of AdamW for the same loss, in another it saved about a tenth or less, and Kimi K2 was trained with it. At the batch size of Kimi K2, its extra operations are below 1% of those of a training step.

§3 and §4 set the size of each step over the run, and the optimiser decides its direction. Adam treats a weight matrix as a list of independent numbers, whereas a matrix optimiser uses its structure.

### One matrix as a whole

Any matrix can be written as a sum of simple parts, each with a direction on the input side, a direction on the output side, and a strength. This is its singular value decomposition, and the strengths are its *singular values*. The gradient of a weight matrix usually has a few large singular values and many small ones. A step along the gradient then changes the weights mostly in the few strong directions and hardly in the others.

**An example.** Take a gradient with two directions, of strength 10 and 0.1. A step along it moves the weights a hundred times further in the first direction than in the second. An *orthogonalised* step keeps both directions but sets both strengths to 1. Adam, which rescales each number of the matrix by its own history, cannot do this, because the directions are combinations of many numbers.

> **Calculation.** Two directions of one gradient: Strengths 10 and 0.1: 10 ÷ 0.1 = 100; After orthogonalisation: 1 and 1

Matrix optimisers multiply the gradient by a further matrix on each side, which weakens the strong directions and strengthens the weak ones. This is called *preconditioning*. Two of them, Shampoo and its successor SOAP, keep large matrices of statistics for this purpose, which cost memory and operations (box below). Muon takes the idea to its limit and replaces the step by the orthogonalised one. According to Liu et al., who enlarged the recipe of Muon for their model Moonlight, this keeps the learning of a matrix from being confined to a few strong directions [Liu et al. 2025d, Section 2.1 Background, ‘The Muon Optimizer’]. Jordan et al., who introduced Muon in a blog post, found such uneven steps when they inspected the updates of transformers [Jordan 2024 (Muon), Why is it good to orthogonalize the update?]. That the weak directions are important for learning is, in their own words, a speculation [Jordan 2024 (Muon), Why is it good to orthogonalize the update?].

**To remember.** A gradient moves a matrix mostly along a few strong directions. A matrix optimiser equalises them, which Adam, working number by number, cannot.

### Muon and its iteration

Muon keeps one running average of the gradients, its *momentum*, where Adam keeps two. In each step it orthogonalises the momentum and moves the weights by the result times the learning rate. An exact orthogonalisation, through the singular value decomposition, is far too slow [Jordan 2024 (Muon), Eliminating alternatives to NS iteration] according to its authors. Muon instead applies a short sequence of matrix products, a *Newton–Schulz iteration*. The momentum is first scaled so that all its singular values lie between 0 and 1. Each round then changes every singular value $\sigma$ by the same polynomial and leaves the directions unchanged:

$$
\sigma \leftarrow 3.4445\,\sigma - 4.7750\,\sigma^3 + 2.0315\,\sigma^5 .
$$

Small values grow quickly, by a factor of about 3.4 in each round, and values near 1 stay near 1. The coefficients [Liu et al. 2025d, Section 2.1 Background, ‘Newton-Schulz Iterations for Matrix Orthogonalization’] were chosen for this fast growth rather than for an exact result. Jordan et al. observed that strengths up to 0.3 away from 1 did not harm the course of the loss [Jordan 2024 (Muon), Tuning the coefficients], and found five rounds sufficient. Moonlight uses five rounds as well (Liu et al. 2025d). After five rounds, every strength between 0.05 and 1 ends between about 0.7 and 1.1, as Figure 3 shows for five of its seven examples. Much weaker directions stay behind: a strength of 0.001 reaches only 0.47.

**Figure 3.** Five rounds of Muon’s polynomial bring all but the weakest direction to a similar strength. Each pair of bars shows one direction (one singular value) before and after the iteration. *Try:* one round, which leaves the weak directions behind, and eight, which also raise the weakest. *Simplified:* seven chosen strengths stand for the many singular values of a real matrix.

Reports differ on whether a more exact result is worth more rounds. Moonlight found that ten rounds did not improve the model [Liu et al. 2025d, Section 2.2 Scaling Up Muon, ‘Other Hyper-parameters’]. Step 3.5 Flash, in contrast, found a modest, consistent reduction of the loss with an iteration that converges faster [Huang et al. 2026h, Section 4.1 Training Stability, ‘4.1.1 Numerical Sensitivity of Muon’], and Qwen found that eight rounds reduced both the size and the number of spikes of the gradient norm in a stress test [Qiu et al. 2026c, Section 3.1 Optimizer, ‘Orthogonalization’].

The precision of the iteration matters as well. Jordan et al., with models of up to 1.5B parameters, found the iteration stable in bfloat16 [Jordan 2024 (Muon), Eliminating alternatives to NS iteration], a 16-bit format with few digits. In a larger model with another variant of the iteration, Polar Express, this was not so. Step 3.5 Flash, an expert model, met sharp loss spikes that often did not return when the run restarted from a checkpoint shortly before [Huang et al. 2026h, Section 4.1 Training Stability, ‘4.1.1 Numerical Sensitivity of Muon’]. Simulations pointed to rare extreme values that arise from rounding errors in the iteration [Huang et al. 2026h, Section 4.1 Training Stability, ‘4.1.1 Numerical Sensitivity of Muon’], which was computed in this format. The spikes did not recur [Huang et al. 2026h, Section 4.1 Training Stability, ‘4.1.1 Numerical Sensitivity of Muon’] once the iteration used a 16-bit format with more digits.

In Moonlight, Muon updates only the weight matrices inside the model, while the normalisation layers, the output layer, and the embeddings [Liu et al. 2025d, Section 2.2 Scaling Up Muon, ‘Matching update RMS of AdamW’] are trained with AdamW. This follows Jordan et al., who obtained the best results when the embeddings and the output layer used AdamW, although both are matrices [Jordan 2024 (Muon), Empirical considerations].

**To remember.** Muon orthogonalises its step with a few matrix products. The result is inexact by design. Test the number of rounds and the numerical precision of the iteration, since reports differ on the first, and rounding errors in the second caused loss spikes in one model.

### Gain and cost in operations

The gain was measured on small models. In the first comparison, by the authors of Muon, a model of 1.5B parameters reached the same score on HellaSwag, a benchmark of common sense, in 10 hours on eight H100 GPUs, against 13.3 hours with AdamW [Jordan 2024 (Muon), Results]. The post does not say how AdamW was tuned for this result. It states that both optimisers were tuned [Jordan 2024 (Muon), Results] for another, shorter comparison at the same size. With the changes described in §6 and the hyperparameters of AdamW, Moonlight’s scaling runs with dense models of up to 1.5B parameters found that Muon needed about 52% of the training operations of AdamW for the same loss [Liu et al. 2025d, Section 3.2 Scaling Law of Muon], if each model is trained on the number of tokens that gives the lowest loss for its operations (the *compute-optimal* setting). Large models are often trained on many more tokens for each parameter, for which this value was not measured (our remark). The savings differ between studies. The authors of NorMuon, a later variant, measured that Muon saved only 10% of the steps at 1.1B parameters and 6% at 5.4B, compared with Adam [Li et al. 2025b, Table 1]. On an expert model with 2.2B active parameters, Moonlight’s Muon scored higher than AdamW on ten of eleven benchmarks, with 37.2 against 29.3 on HumanEval, a set of programming tasks [Liu et al. 2025d, Table 4] after the same number of tokens.

> **Calculation.** Time saved at 1.5B parameters: 1 − 10 ÷ 13.3 = 25%

The iteration adds operations of its own. Five rounds on an $m \times n$ matrix with $n \le m$ cost about $20mn^{2}+10n^{3}$ [Ahn et al. 2025, Section 3.5 Computational Complexity (Unsharded)] operations, however many tokens the batch has. The forward and backward pass cost six operations for each weight and each token that the matrix receives. The share of the iteration therefore depends on the batch.

With evenly loaded experts, an expert matrix of Kimi K2, of 7,168 × 2,048, receives about 1.4 million tokens in a step (§3). Five rounds would then add about 0.6% to the operations of this matrix. In a batch of 1 million tokens, 67 times smaller, it would be about 37%.

> **Calculation.** Five steps of the iteration for one expert matrix of Kimi K2: Iteration: 20 × 7,168 × 2,048² + 10 × 2,048³ = 6.9 × 10¹¹ operations; Tokens in this matrix: 67 million × 8 ÷ 384 = 1.4 million; Forward and backward: 6 × 1.4 million × 7,168 × 2,048 = 1.2 × 10¹⁴ operations; Share: 0.6%; In a batch of 1 million tokens: 0.56% × 67 = 37%

**To remember.** Muon reached the same loss with about half the operations in one study of dense models of up to 1.5B parameters in the compute-optimal setting, and saved about a tenth of the steps or less in another. Its own operations are a small share only if each matrix receives many tokens in a step. Calculate this share for the planned batch and sparsity.

Shampoo and SOAP

Shampoo, in SOAP’s description, keeps a left factor L of size m x m and a right factor R of size n x n [Vyas et al. 2024, Section 2 Notation and Background] for each matrix and updates

$$
\begin{gathered}
\mathbf L \leftarrow \mathbf L + \mathbf G \mathbf G^\top, \\
\mathbf R \leftarrow \mathbf R + \mathbf G^\top \mathbf G, \\
\mathbf W \leftarrow \mathbf W - \eta_t\, \mathbf L^{-1/4}\, \mathbf G\, \mathbf R^{-1/4}.
\end{gathered}
$$

SOAP’s authors show that a modified Shampoo, with the power 1/2 in place of 1/4, corresponds exactly to Adafactor in the basis of its preconditioner’s eigenvectors [Vyas et al. 2024, Abstract], and SOAP runs AdamW in that rotated basis, with a single hyperparameter that AdamW does not have, the frequency of the preconditioning [Vyas et al. 2024, Section 1 Introduction]. In the version that Khona et al. describe, running averages replace the sums, with one share for the gradient and one for the two factors. If both shares are zero, $\mathbf L$ and $\mathbf R$ contain the present gradient alone, and Shampoo’s step has the form of Muon’s: it reduces to the orthogonalised gradient [Khona et al. 2026, Section 2 A Primer on Adam, Muon and SOAP], whereas Muon orthogonalises its momentum. The price is memory. For an $m \times n$ matrix SOAP stores $2m^2 + 2n^2 + 3mn$ values [Vyas et al. 2024, Section 7.2 Space usage of SOAP], against $3mn$ for AdamW [Vyas et al. 2024, Section 7.2 Space usage of SOAP], 3.5 times as much for an expert matrix of the running example.

> **Calculation.** Memory of SOAP against AdamW for a matrix of 7,168 × 2,048: (2 × 7,168² + 2 × 2,048² + 3 × 7,168 × 2,048) ÷ (3 × 7,168 × 2,048) = 3.5

**To remember.** Shampoo and SOAP precondition with full statistics on both sides, at several times the memory of AdamW. Muon is a cheaper method with the same aim.

Changes to the recipe since 2025

The recipe of Moonlight, five rounds on whole matrices, has been changed in several large runs of 2026.

- *One head at a time.* The query, key, and value matrices of a layer hold all attention heads side by side, and orthogonalising the whole matrix treats them as one coupled unit [Team et al. 2026b, Section 2.5 Per-Head Muon], so that heads with large gradients dominate. Jordan et al. had already found that separate query, key, and value matrices work better than one joint matrix [Jordan 2024 (Muon), Empirical considerations]. Kimi K3, DeepSeek-V4.1-Flash (queries and keys), Qwen3.8-Flash-Next, and MiniMax-M4 split them by head first (Team et al. 2026b) (DeepSeek-AI et al. 2026b) (Qiu et al. 2026c) (MiniMax et al. 2026). Qwen reports that this lowers the loss and raises the results on benchmarks [Qiu et al. 2026c, Section 3.1 Optimizer, ‘Splitting Fused Parameters’].
- *More rounds, with fitted coefficients.* Qwen runs 8 rounds [Qiu et al. 2026c, Section 3.1 Optimizer, ‘Orthogonalization’] with coefficients fitted for each round. MiniMax-M4 uses 10 rounds of its own, because even with ten rounds of Polar Express, a published schedule with coefficients fitted for each round, [MiniMax et al. 2026, Section 2.3 Muon Optimizer, ‘Small singular values’] the updates of a few layers stayed too small. DeepSeek-V4 runs Moonlight’s polynomial for 8 steps and then 2 steps with the coefficients 2, −1.5, and 0.5 [DeepSeek-AI et al. 2026a, Section 2.4 Muon Optimizer, ‘Hybrid Newton-Schulz Iterations’]. Step 3.5 Flash keeps a fixed 6 steps [Huang et al. 2026h, Section 4.1 Training Stability, ‘4.1.1 Numerical Sensitivity of Muon’].
- *Precision.* Step 3.5 Flash changed the format of the iteration from bfloat16, with 8 significant bits, to float16, with 11.
- *What stays outside Muon.* Qwen keeps the router on AdamW because Muon amplifies the fluctuations early in training and makes the router unstable [Qiu et al. 2026c, Section 3.1 Optimizer, ‘Which Parameters Use Muon’], and Marin keeps it on plain Adam [Architecture Decisions for Marin 535B-A23B, Notable components]. DeepSeek-V4.1-Flash updates embeddings, output layer, and lookup tables with a rescaled momentum step that did better than Adam in experiments, although it stores nothing but the momentum [DeepSeek-AI et al. 2026b, Section 2.5 Optimization].

**To remember.** The recipe is still changing. When a report says that it uses Muon, look for four details: the split by heads, the number of rounds, the precision, and the parameters that stay outside.

#### Comparisons at larger scale (research level)

The authors of NorMuon observe that Muon improves the conditioning of a matrix as a whole [Li et al. 2025b, Section 1 Introduction] but leaves the updates of single neurons uneven, and their method normalises each row afterwards. On SlimPajama it reached Adam’s final loss with 21.74% fewer steps at 1.1B and 13.91% at 5.4B, about twice the saving of Muon [Li et al. 2025b, Table 1]. On an expert model of 15.3B parameters, 2.2B of them active, Moonlight compared the two optimisers at 1.2T tokens. The one benchmark of eleven on which Muon scored lower was BBH, with 43.2 against 45.3 [Liu et al. 2025d, Table 4]. JetBrains, for a dense model of 7B parameters trained on 105B tokens, found that the Moonlight setup reduced the validation loss by 0.028, about 2.5%, against AdamW [Kojic et al. 2026 (Mellum2), Section 3.4 Training Setup, ‘3.4.1 Optimizer’]. The largest comparison we have, by Khona et al., trains dense models of 8B and expert models of up to 72B parameters on 1T or 3T tokens. AdamW was consistently behind SOAP and Muon at the scales tested [Khona et al. 2026, Abstract], and with batches of up to 100M tokens and next-token prediction, both keep the training stable and its quality intact [Khona et al. 2026, Abstract], while AdamW degrades. The authors list what they did not do: $\epsilon$ was not tuned systematically [Khona et al. 2026, Section 5.5 Comparing Muon and SOAP, ‘Limitations of our work’], the two shares and $\epsilon$ of AdamW were not retuned for large batches, and the results on benchmarks are mixed. For the expert model with 72B parameters, 8B of them active, Muon at twice the baseline batch scored 63.48 on the coding average against 58.97 for AdamW at the baseline batch [Khona et al. 2026, Table 5], but lower on mathematics, with 80.79 against 84.04. For the other expert model, with 30B parameters, it was ahead on both [Khona et al. 2026, Table 5]. That study runs Muon with 16 Newton-Schulz iterations [Khona et al. 2026, Table 4], not five.

## 6. Muon in large runs

**In short.** Three problems appeared when Muon moved from small experiments to large runs. The weights kept growing, which Moonlight corrected with weight decay. The size of Muon’s step depends on the shape of a matrix, which Moonlight corrected by rescaling every step to the size that AdamW’s would have, so that AdamW’s learning rate can be reused. In an experiment before Kimi K2 the largest attention scores grew beyond 1,000, and K2’s clip shrinks the query and key weights of such a head after each step. Beyond these, Muon needs whole matrices, while large runs split matrices over many accelerators, so its cost depends on the layout of the run.

§5 measured Muon on models of up to a few billion parameters, whereas Kimi K2 used it for a model of a trillion. Whether it would scale to such runs [Jordan 2024 (Muon), Remaining open questions] was an open question for its authors. Three problems appeared on the way.

### Size of the updates and of the weights

Moonlight reports that Muon’s gains became smaller with a larger model and more tokens [Liu et al. 2025d, Section 2.2 Scaling Up Muon, ‘Weight Decay’], and that the weights and the outputs of layers kept growing until they exceeded the range in which 16-bit numbers are precise. AdamW limits this growth with weight decay, which the original Muon lacked. On a model of 800M parameters trained on 100B tokens, Muon with weight decay was better than both the original Muon and AdamW [Liu et al. 2025d, Section 2.2 Scaling Up Muon, ‘Weight Decay’].

The second correction concerns shape. After orthogonalisation all strengths of the step are near 1, so the typical size of one entry depends only on the shape of the matrix: for a matrix of shape $m \times n$ it is about $\sqrt{1/\max(m,n)}$ [Liu et al. 2025d, Section 2.2 Scaling Up Muon, ‘Consistent update RMS’]. Large matrices thus receive small steps and small matrices large ones. Since a typical entry of AdamW’s step is about 0.2 to 0.4 [Liu et al. 2025d, Section 2.2 Scaling Up Muon, ‘Matching update RMS of AdamW’], Moonlight rescales every step of Muon to a typical entry of 0.2, both before the multiplication by the learning rate. Muon and AdamW can then share one learning rate and one weight decay, and the values tuned for AdamW carry over.

For an expert matrix of Kimi K2, of 7,168 × 2,048, a typical entry of the orthogonalised step is about 0.012, and the factor that brings it to 0.2 is about 17.

> **Calculation.** Rescaling the update of one expert matrix: Typical entry after orthogonalisation: √(1 ÷ 7,168) = 0.0118; Factor to reach 0.2: 0.2 × √7,168 = 16.9

**To remember.** Rescale Muon’s step to the size of AdamW’s, so that AdamW’s tuned values carry over, and control the norm of the weights by weight decay or by fixing it.

### Growing attention scores

Kimi K2 met a further instability when it enlarged the recipe: attention scores that grow very large, more often with Muon than with AdamW [Kimi Team 2025 (Kimi K2), Section 2.1 MuonClip: Stable Training with Weight Clipping, ‘Training instability when sc…] in the authors’ experiments. An attention score compares a query with a key (see Lecture 3.2), and both are products of the token with a weight matrix of the head. If both matrices grow, the score grows with the product of the two. In an expert model of 53B parameters, 9B of them active [Kimi Team 2025 (Kimi K2), Section 2.1 MuonClip: Stable Training with Weight Clipping, ‘MuonClip: The New Optimizer’], trained with Muon without a remedy, the largest scores quickly exceeded 1,000, a level that usually results in instability, including loss spikes and occasional divergence [Kimi Team 2025 (Kimi K2), Section 2.1 MuonClip: Stable Training with Weight Clipping, ‘MuonClip: The New Optimizer’]. The usual remedy, normalising queries and keys before the score (see Lecture 3.1), does not suit the latent attention of K2, which stores keys and values in a compressed form (see Lecture 3.2, and the box below). K2’s *clip* instead shrinks the query and key weights after a step to limit the scores [Kimi Team 2025 (Kimi K2), Section 2.1 MuonClip: Stable Training with Weight Clipping, ‘Taming Muon with QK-Clip’]. After each step, the largest score of each head in the batch is compared with a threshold $\tau_{\mathrm{clip}}$. If it is larger, the query and key weights of that head are shrunk so that the same inputs would give a largest score equal to the threshold.

**An example.** With a threshold of 100, a head whose largest score is 150 is scaled by 100/150, about 0.67. Since a score is the product of a query and a key, each of the two weight matrices is multiplied by the square root, about 0.82. K2 used this threshold, and 12.7% of its heads exceeded it at least once in the first 70,000 steps [Kimi Team 2025 (Kimi K2), Appendix D QK-Clip Does Not Impair Model Quality, ‘Self-deactivation’]. No run at K2’s size without the clip is reported, so the evidence that it was necessary comes from the smaller run.

> **Calculation.** Clip of one head: Largest score 150: 100 ÷ 150 = 0.67, and √0.67 = 0.82 for queries and keys; Largest score 1,000: 100 ÷ 1,000 = 0.10, and √0.10 = 0.32

Clipping is one of three remedies in large runs with Muon. Where the attention design allows it, the queries and keys are normalised, as in DeepSeek-V4, which therefore uses no clip [DeepSeek-AI et al. 2026a, Section 2.4 Muon Optimizer, ‘Avoiding Exploding Attention Logits’]. Qwen3.8-Flash-Next trained without a clip [Qiu et al. 2026c, Section 1 Introduction, ‘Training Stability’]. Its report attributes this to *gates* through which each layer reads the residual stream, and which lower the largest activations in the whole network [Qiu et al. 2026c, Section 3.3 Stability Stress Test, ‘Verification at the Production Run’], not the attention scores in particular. Kimi K3 keeps the clip [Team et al. 2026b, Section 3.3 Training Recipe].

**To remember.** Record the largest attention score of each head during training, and bound it by normalisation or by a clip after each step. One team avoided the clip with gates on the residual stream.

### Whole matrices on many accelerators

AdamW updates each number of a matrix by itself, so each accelerator can hold and update its own part of the matrix together with the optimiser’s state for it. This division of the state is called ZeRO-1 (see Lecture 4.1), and it is efficient because AdamW treats each element separately [Liu et al. 2025d, Section 2.3 Distributed Muon, ‘Method’]. Muon needs the whole matrix, so Moonlight’s version first gathers the parts of each gradient, and spends usually 1% to 3% of the time of the forward and backward passes [Liu et al. 2025d, Section 2.3 Distributed Muon, ‘Analysis’] on the optimiser. The authors of Dion3, a cheaper variant, give a wider range for different setups, between 1% and 17% of the training time [Amsel et al. 2026, Section 9 Conclusion].

The authors of Dion3 name several conditions that made Muon affordable for Kimi K2. One is that most of its matrices are small, because it is an expert model with a single dense layer [Amsel et al. 2026, Section 2.3 Scalability of Muon, ‘2.3.1 Kimi’s Success’]. Another is that its experts were already spread over the accelerators, which distributes the work of Muon with little communication [Amsel et al. 2026, Section 2.3 Scalability of Muon, ‘2.3.1 Kimi’s Success’]. A few large matrices would have to be divided instead (our reasoning).

**To remember.** Judge an optimiser by the time of a step in the planned layout and not by its operations. Estimates of the share of Muon’s step range from 1% to 17% of the training time.

The clip in latent attention

Normalisation of queries and keys does not apply to multi-head latent attention, because the full keys are not formed during inference [Kimi Team 2025 (Kimi K2), Section 2.1 MuonClip: Stable Training with Weight Clipping, ‘Training instability when sc…]. The clip acts on each head separately, because only a small number of heads develop very large scores [Kimi Team 2025 (Kimi K2), Section 2.1 MuonClip: Stable Training with Weight Clipping, ‘Taming Muon with QK-Clip’], and it leaves the forward and backward computation of the current step unchanged [Kimi Team 2025 (Kimi K2), Section 2.1 MuonClip: Stable Training with Weight Clipping, ‘Taming Muon with QK-Clip’]. A head at 1,000, the level of the run without a remedy, would be scaled by 0.1. For this, the matrices of its content parts, explained below, are multiplied by about 0.32 each. The first 70,000 steps of K2, in which the clip acted, are about 30% of its run at a batch of 67 million tokens. The run ended without a single loss spike [Kimi Team 2025 (Kimi K2), Section 1 Introduction].

> **Calculation.** Part of the run in which the clip acted: Steps: 15.5 trillion ÷ 67 million = 231,000; 70,000 ÷ 231,000 = 30%

For each head $j$, let $S^{(j)}_{\max}$ be its largest score in the batch. After the optimiser’s step,

$$
\begin{gathered}
\gamma^{(j)}_{\mathrm{clip}} = \min\!\big(1,\ \tau_{\mathrm{clip}} / S^{(j)}_{\max}\big), \\
\mathbf q^{C}_j, \mathbf k^{C}_j \leftarrow \sqrt{\gamma^{(j)}_{\mathrm{clip}}}\,(\cdot), \\
\mathbf q^{R}_j \leftarrow \gamma^{(j)}_{\mathrm{clip}}\,\mathbf q^{R}_j,
\end{gathered}
$$

applied to the weights that produce them. In latent attention a query and a key each have a content part ($\mathbf q^C, \mathbf k^C$) and a part that carries the position ($\mathbf q^R, \mathbf k^R$). The content parts of the head are each scaled by the square root, and the query’s position part by the full factor, while the shared rotary key $\mathbf k^R$ is left untouched to avoid effects across heads [Kimi Team 2025 (Kimi K2), Section 2.1 MuonClip: Stable Training with Weight Clipping, ‘Taming Muon with QK-Clip’], since all heads share it.

**To remember.** The clip scales each head’s own weights, and never a part that other heads share.

Fixed norms instead of weight decay

A later method replaces weight decay. *Hyperball* keeps the Frobenius norm of each weight matrix, and that of its update, at a constant value [Wen et al. 2026b, Abstract], so that the learning rate alone decides how far a matrix turns in each step. On models of up to 1.2B parameters, Muon with Hyperball is 20–30% faster than baselines with weight decay, counted in tokens [Wen et al. 2026b, Abstract] by its authors’ account. Marin used it for a model of 535B parameters, without a run with weight decay at that size to compare (Architecture Decisions for Marin 535B-A23B). Reflection’s Beam 2.0 optimises every weight matrix with two dimensions at a fixed norm, the router included, and trains the embeddings and the output layer with Adam at fixed row norms [Reflection 2026, Beam 2.0 post, Pretraining the Beam 2.0 foundation]. In a comparison at 5.6B parameters, spikes of the loss fell from 63 to 0 and spikes of the gradient norm from 25 to 1 [Reflection 2026, Beam 2.0 post, Pretraining the Beam 2.0 foundation]. The baseline was AdamC, Beam 1.0’s optimiser, so the comparison does not separate Muon’s step from the fixed norms.

**To remember.** Fixing the norms of the weights removes weight decay as a setting, but its gain at large size rests on comparisons by its users.

Muon and the image encoder

MiniMax-M4 uses Muon for the matrices of the language model and AdamW for its image encoder, since changing the encoder to Muon made the final model worse [MiniMax et al. 2026, Section 2.3 Muon Optimizer, ‘Parameter Selection’]. That encoder had been pre-trained with AdamW [MiniMax et al. 2026, Section 2.3 Muon Optimizer, ‘Parameter Selection’]. DeepSeek, which trained its encoder from the start, changed the encoder’s first layer to make it compatible with Muon [DeepSeek-AI et al. 2026b, Section 2.1 Overview, ‘DeepSeek-ViT’]. The two reports do not contradict each other. The difference may lie in the change of optimiser between two stages, and not in the encoder (our reading).

**To remember.** Changing the optimiser between the stages of a model’s training is a risk of its own. Test it, and keep the optimiser of a pretrained part unless a test favours a change.

#### Cheaper matrix updates (research level)

The time of the optimiser’s step also depends on the implementation. In the EUROPA project, a consortium of Domyn and two Fraunhofer institutes, the optimiser’s step fell by the team’s own account from 41.7 s to 2.2 s [EUROPA 2026, 1T MoE on JUPITER, FlexShard: Muon without the communication] for a model of 1T parameters when the iteration moved from the CPU to the GPU.

Two lines of work reduce the cost of Muon. Dion replaces Newton-Schulz with amortized power iteration [Ahn et al. 2025, Section 3.1 Design Intuition Behind Dion] and computes a step of low rank $r$, so that communication depends on $mr$ and $nr$ [Ahn et al. 2025, Section 4.4 Compute/Communication Complexity] rather than on the full matrix. It was tested from 160M to 3B parameters, where Dion of rank $r=d/2$ or $d/4$ matched full-rank Muon at the largest size, 3B [Ahn et al. 2025, Section 6.1 Larger Models Tolerate Lower Ranks]. Dion3 keeps the full iteration but computes it through a small square matrix, leaving just two rectangular matrix multiplications [Amsel et al. 2026, Section 4 Gram Newton-Schulz], and orthogonalises only a share of the rows in each step. Together with symmetric kernels, this lowers the cost of Muon’s step from 26 times that of AdamW to 4 times [Amsel et al. 2026, Figure 1] for a model of 7B parameters on four GH200 chips. Selecting rows changes the step and not only its cost. At 3B to 14B parameters on 10B tokens, Dion3 had lower validation loss than NorMuon [Amsel et al. 2026, Table 2] at every size.

## 7. Summary

**In short.** An update sums, averages, clips, adapts, and moves, in this order. The batch size decides how reliable its direction is, the learning rate how far it goes, and the optimiser how the distance is divided among the weights or the directions of a matrix. The values of these settings are found on small models and carried over by a rule, a fitted law, or a short test. Most of the choices in large runs rest on evidence from models much smaller than those that use them.

- **One update.** Divide the summed gradients by the counted tokens of the whole step, clip once, and apply weight decay outside the adaptive step. An average of averages can reverse the direction of a weight without any error message (§1).
- **Adam.** The learning rate and not the size of the gradient sets the size of a step. Weights whose gradients agree over time move by nearly the full rate (§1).
- **Batch size.** Four times the batch halves the noise. Well below the critical batch size a larger batch mainly saves steps, and well above it mainly costs data. Measure this size with short runs, because the noise of the gradient agreed with it roughly in two studies and was far too low in a third. Compare a growing batch with a constant small and a constant large one (§2).
- **Hyperparameters.** A learning rate tuned on a narrow model is too large for a wide one. Scale it by a rule such as µP, with the same active share and relative size of the experts in the small model, or fit a law (§3).
- **Schedule.** A constant rate with a late decay keeps the length of the run open and matched a cosine schedule in earlier small studies, but was worse than a decay over the whole run in two comparisons of 2026 (§4).
- **Optimiser.** Muon equalises the directions of each step. It needed about half the operations of AdamW in one study of dense models of up to 1.5B parameters in the compute-optimal setting, and saved less in another. At large size it needs a step size matched to AdamW’s, control of the weight norms, a bound on attention scores, and a layout that keeps whole matrices cheap (§5, §6).

| Sign during training                                                        | First suspect                                                  | First check                                                            |
|:----------------------------------------------------------------------------|:---------------------------------------------------------------|:-----------------------------------------------------------------------|
| The loss or the gradient changes when the same batch is divided differently | an average of averages                                         | the number by which the sum is divided (§1)                            |
| The gradient is clipped in almost every step                                | a threshold below the usual norm                               | the course of the norm before clipping (§1)                            |
| A larger batch gives fewer steps, but a higher loss after the same tokens   | a batch above the useful size, or a rate that was not adapted  | short runs from one checkpoint with several batch sizes and rates (§2) |
| A tuned learning rate diverges on the large model                           | the rate was copied without a rule                             | the parameterisation and the active share of the small model (§3)      |
| Spikes that disappear when the run is resumed from a nearby checkpoint      | the precision of Muon’s iteration                              | the iteration in a format with more digits (§5)                        |
| Loss spikes in a larger model with Muon                                     | growing attention scores                                       | the largest score of each head (§6)                                    |
| Steps much slower than estimated                                            | the optimiser’s step, if the model computes as fast as planned | time of the optimiser in a profile (§6)                                |

## 8. Open questions

**In short.** The methods of this lecture were adopted in large models on the strength of evidence from small ones. Whether they keep their advantage at full size, and how they interact, is open.

- **The useful batch size.** The studies of language models disagree on whether it follows the loss, the number of training tokens, or neither after an early rise. They use two definitions, and measure the size either for a whole run or at one point of it. No measurement on a model near the size of the running examples was found in the texts held for this course (§2).
- **Growing batches.** Whether a small batch at the start helps is not settled. The three tests of §2 use different baselines, optimisers, models, and lengths, so that no cause is isolated. None of them compares two optimisers.
- **Hyperparameters for experts.** The texts read here do not test whether one rule covers the active share, the size of the experts, and the size of the model at 100B parameters and more (§3).
- **Schedules at full size.** Kimi K3 and Marin find a decay over the whole run better, and earlier small studies find the two schedules equal. How much loss the freedom of a constant phase costs at trillions of tokens is not known (§4).
- **Muon against AdamW at a trillion parameters.** The published comparisons stop at 72B parameters, with baselines tuned to different degrees (§5).
- **Remedies for attention scores.** Normalisation, gates on the residual stream, and clipping have each worked in a large run with Muon, but no report compares them on one model (§6).
- **Optimisers across stages.** Li et al. found on language models of 30M to 600M parameters that Muon falls behind AdamW after fine-tuning once the pretraining data exceed a certain amount [Li et al. 2026m, Abstract] on four data sets. Whether this holds for large models is not known.

## 9. Check yourself

**Explain**

1.  Why must the gradients be summed over all micro-batches before they are divided and clipped, and not after?
2.  Why does AdamW apply weight decay outside the adaptive step?
3.  Why is a learning rate tuned on a narrow model too large for a wide one?
4.  A program multiplies the loss by 1,000 by mistake, in every step. Which steps of the update change, and which do not? Consider a run without clipping, and one with a threshold just above the usual norm.

**Estimate**

5.  A model has two weights, 0.5 and −1. In its first step, one micro-batch has 6 counted tokens, a loss of 1.5, and the mean gradient (2, −1). The other has 2 counted tokens, a loss of 5.5, and the mean gradient (−2, 7). The clipping threshold is 1, the learning rate 0.002, and the weight decay 0.1. Calculate the loss of the step, the clipped gradient, and the new weights under AdamW.
6.  Repeat exercise 5 with the average of the two averages. What changes in the loss and in the new weights?
7.  The noise of a gradient component is 0.8 times as large as the component itself. How large is this ratio with four times the batch?
8.  A run uses half the critical batch size and needs 100,000 steps to reach its target loss. A larger cluster permits a batch four times as large. How many steps does it need for the same loss, and how much more data?
9.  A small model of width 512 has its best learning rate at $2 \times 10^{-3}$ for its hidden matrices. Under µP, which rate do the hidden matrices of a model of width 8,192 receive? Which parameters keep $2 \times 10^{-3}$?
10. With a threshold of 100, the largest attention score of a head is 250. By which factor are its query and key weight matrices each multiplied?

**Diagnose**

11. A team changes only the number of micro-batches per step, and the reported loss of the same batch of conversations changes from 1.9 to 2.3. In pretraining the same program showed no difference. What is the likely cause, and why was it hidden?
12. A run with Muon shows sharp loss spikes that often disappear when it is resumed from a nearby checkpoint. Which cause does §5 suggest, and how would you test it?
13. In another run with Muon the spikes return at every restart and become more frequent. What do you examine first, and which remedies are known?

**Decide**

14. A team plans a run whose length may be extended if the results are good. Which learning-rate schedule do you recommend, and what must the team keep during the run?
15. A team can double its accelerators and wants to double the batch as well. A paper gives a critical batch size for a model of similar size. Which three questions do you ask before you use this number, and which test do you propose?
16. A report states that a growing batch saved 40% of the steps at the same loss. Which baseline do you ask for, and which second comparison does your decision need?
17. A team wants to compare Muon with AdamW before a large run of an expert model. Which properties must its small models share with the large one, and what must be tuned on each side?

**For readers of the Research parts**

18. What does the square-root rule for the learning rate preserve when the batch size changes, and why does this not guarantee the best rate?

Answers

1.  The micro-batches differ in their number of counted tokens, so that only the sum over all tokens, divided once, gives each token the same weight. If each part were clipped separately, a part with a large gradient would be shortened more than the others, and the direction of the sum would change (§1).
2.  Inside, the decay would be divided by the root of the second average. Weights with large gradients would then be pulled towards zero less than weights with small ones. Outside, all weights shrink by the same share (§1).
3.  Under Adam each entry of a matrix moves by about the learning rate, and an output sums the effects of all inputs, which add up because the step is built from these inputs. A wider matrix therefore changes its outputs more for the same rate (§3).
4.  Without clipping, both averages grow, the first by 1,000 and the second by 1,000², so that their quotient and the step stay the same. Weight decay does not depend on the loss. With the threshold, the norm is now far above it in every step, and all gradients are shortened to the same length. The direction is kept, but unusual gradients no longer stand out from the others, and small ones receive the same weight as large ones in the averages (§1).
5.  The loss is (6 × 1.5 + 2 × 5.5) ÷ 8 = 2.5. The average gradient is (6 × 2 − 2 × 2) ÷ 8 = 1 and (−6 + 2 × 7) ÷ 8 = 1, with the norm √2 = 1.41. After clipping both are 0.71. In the first step Adam moves each weight by the full rate against its gradient, −0.002. The decay adds −0.0002 × 0.5 = −0.0001 and +0.0002 × 1 = +0.0002. The new weights are 0.4979 and −1.0018 (§1).
6.  The loss is reported as 3.5, and the average gradient is (0, 3). The first weight now receives only its decay and becomes 0.4999, although it should have moved. The second becomes −1.0018 as before (§1).
7.  The noise falls with the square root of the batch and is halved, so that the ratio is 0.4 (§2).
8.  At half the critical size, the run needs 1 + 2 = 3 times the fewest steps and 1.5 times the least data. The new batch is twice the critical size: 1 + 0.5 = 1.5 times the fewest steps and 3 times the least data. The steps fall to 50,000, and the data double. This assumes that the learning rate is adapted and that the relation holds for this model (§2).
9.  $2 \times 10^{-3} \times 512 / 8{,}192 = 1.25 \times 10^{-4}$. The input embeddings and the biases keep $2 \times 10^{-3}$ (§3).
10. The head is scaled by 100 ÷ 250 = 0.4, and each matrix by √0.4 ≈ 0.63 (§6).
11. The program averages the averages of the micro-batches. In pretraining all micro-batches hold about the same number of counted tokens, and then both averages agree. In conversations the numbers differ, so that short answers receive too much weight. Add the summed losses and gradients, and divide once by all counted tokens (§1).
12. Rounding errors in Muon’s iteration can rarely produce extreme values, as Step 3.5 Flash found. Because they are rare, a run resumed from a checkpoint often passes the same steps without a spike. Repeat the run with the iteration in a format with more digits, and see whether the spikes recur (§5).
13. Examine the largest attention score of each head over time, because growing scores persist in a checkpoint. If they grow, the queries and keys can be normalised, or the clip can be applied after each step. One team reports that gates on the residual stream made a clip unnecessary (§6).
14. A constant rate with a late decay. The team must keep the checkpoints of the constant phase, from which a decay can start, and should tune its peak rate for this schedule (§4).
15. Which definition does the paper use, twice the fewest steps or the largest harmless batch? With which optimiser was it measured? At which point of training, or for how many training tokens, was it measured? Then start short runs from a checkpoint of the own model with the present and the doubled batch, the second also with a rate raised by about √2, and compare the losses after equal tokens (§2).
16. The baseline is probably a constant batch of the initial size, against which a growing batch needs fewer steps by construction. The second comparison is a constant batch of the final size from the first step on, which needs even fewer steps. The growing batch is worth using only if its final model is better than that one, at the same number of tokens and with the rate adapted to each batch (§2).
17. The width rules of its parameterisation, the active share of the experts, and their size relative to the width (§3). Each optimiser needs its own learning rate and weight decay tuned at each size, or Muon’s step must be matched to AdamW’s size so that one set of values serves both (§5, §6). The batch size should be compared as well, since in one study Muon kept its quality at large batches at which AdamW, not all of whose settings were retuned, became worse (§5).
18. It preserves the course of the weights in the limit of small steps, described by the same equation with the same strength of the noise. Two runs then behave alike, whether or not the rate of the first was the best one. Large steps, or noise that is not dominant, also violate the conditions of the derivation (§2).

## 10. Limits of the evidence

**In short.** The arithmetic of an update can be checked exactly, but the choice of its settings rests on experiments. Most measured results of this lecture come from one paper each, often by the team that proposed the method, and from models much smaller than the running examples. Several basic methods were first tested on images or on recurrent networks.

Four limits apply to the findings of this lecture.

- **Other tasks.** Clipping was proposed for recurrent networks, AdamW was tested on images, and the linear rule and its warm-up come from image classification with SGD. These papers explain the methods. That large language models use them today is documented by reports such as that of DeepSeek-V3, but this shows use and not an advantage.
- **Small models.** The comparisons of schedules stop at about 1B parameters with one run at 8B, the rules for hyperparameters at 2B for expert models, and the comparisons of optimisers at 72B. A growing batch was tested at 1B with Adam, at 10.8B with Muon, and at up to 32B with AdamW, the last only for a very short time. The running examples have 671B and 1.04T parameters.
- **Authors as judges.** The comparisons of optimisers are mostly by teams that developed or adopted one of them, with baselines tuned to different degrees: Moonlight tuned AdamW by a grid search and reused its settings for Muon, while Khona et al. state that some settings of AdamW were not retuned for large batches.
- **Reports without controls.** No report compares, at the size of the running examples, the choices that it made. Kimi K2’s evidence for its clip comes from a smaller run.

**To remember.** Most methods of this lecture were tested on small models and adopted on large ones. Before relying on one, test it on a model that shares the property on which it depends.

Table of evidence

The main measured results of the lecture, with their setting and source.

| Result                                                                                                                                                                                                                          | Setting                                                                                          | Source                                     |
|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------|:-------------------------------------------|
| Both forms of weight decay had the same effect                                                                                                                                                                                  | GPT-2 with 124M parameters                                                                       | D’Angelo et al. (D’Angelo et al. 2023)     |
| One relation between steps and data fits most tasks                                                                                                                                                                             | images, games, and a small recurrent language model                                              | McCandlish et al. (McCandlish et al. 2018) |
| The critical batch size doubles for a loss lower by 13%                                                                                                                                                                         | transformers of two sizes                                                                        | Kaplan et al. (Kaplan et al. 2020)         |
| The critical batch size follows the training tokens                                                                                                                                                                             | 111M to 3.3B parameters                                                                          | Bergsma et al. (Bergsma et al. 2025)       |
| The largest harmless batch levels off at 16.8M tokens, and the noise scale underestimates it                                                                                                                                    | 1B and 7B parameters, Adam                                                                       | Merrill et al. (Merrill et al. 2025)       |
| A growing batch saved 43% of the steps against a constant small batch, at a similar loss                                                                                                                                        | 1B parameters, one result reported for each variant, Adam                                        | Merrill et al. (Merrill et al. 2025)       |
| A growing batch gave no gain over a constant large batch and needed 18.8% more steps                                                                                                                                            | 10.8B parameters, 0.89B active, 4T tokens, Muon                                                  | Qwen (Qiu et al. 2026c)                    |
| CompleteP saves 11.8% and 34.4% of operations against µP                                                                                                                                                                        | 1.5B parameters without embeddings                                                               | Dey et al. (Dey et al. 2025)               |
| A fitted rate ends 0.0078 below the previous recipe in loss                                                                                                                                                                     | 156B parameters, 7B active, 419B tokens. The previous recipe also had a smaller batch            | Qwen (Qiu et al. 2026c)                    |
| The faster of two growing batches, set from the noise, took 7% and 12% less time to a target loss than the fastest constant batch with 7B and 3B parameters, and 3% more with 13B. With 32B, no constant batch reached the loss | AdamW, at most 0.33B tokens, fixed division over the GPUs                                        | Sakip et al. (Sakip et al. 2026)           |
| Constant rate with decay matches the cosine schedule                                                                                                                                                                            | 210M parameters                                                                                  | Hägele et al. (Hägele et al. 2024)         |
| The annealing law predicts four unseen schedules with a mean error of 0.2% at best                                                                                                                                              | one model of 594M parameters, fitted at 20,000 steps and tested at 60,000                        | Tissue et al. (Tissue et al. 2024)         |
| Muon needs about 52% of AdamW’s operations                                                                                                                                                                                      | dense models up to 1.5B parameters, compute-optimal number of tokens                             | Moonlight (Liu et al. 2025d)               |
| Muon and SOAP stay stable at batches of 100M tokens, AdamW degrades                                                                                                                                                             | models of up to 72B parameters, the largest of them at about 50M tokens, AdamW not fully retuned | Khona et al. (Khona et al. 2026)           |
| The clip acted on 12.7% of heads in the first 70,000 steps, no loss spike in 15.5T tokens                                                                                                                                       | Kimi K2                                                                                          | Kimi K2 (Kimi Team 2025 (Kimi K2))         |

## Further reading

- Kingma and Ba, *Adam* (2014), and Loshchilov and Hutter, *Decoupled Weight Decay Regularization* (2017): the two averages, the correction for the start, and decay outside the step (Kingma and Ba 2014) (Loshchilov and Hutter 2017).
- McCandlish et al., *An Empirical Model of Large-Batch Training* (2018), and Merrill et al., *Critical Batch Size Revisited* (2025): the theory of the noise scale, and its test on language models (McCandlish et al. 2018) (Merrill et al. 2025).
- Yang et al., *Tensor Programs V* (2022): µP and the transfer of hyperparameters across width (Yang et al. 2022).
- Hägele et al. (2024) and Tissue et al. (2024): a constant rate with a late decay, and the law that predicts its loss (Hägele et al. 2024) (Tissue et al. 2024).
- Jordan et al., *Muon* (2024), and Liu et al., *Muon is Scalable for LLM Training* (2025): the optimiser, then weight decay, the matched step size, and the distributed form (Jordan 2024 (Muon)) (Liu et al. 2025d).
- Kimi Team, *Kimi K2* (2025), §2: Muon at a trillion parameters, and the clip (Kimi Team 2025 (Kimi K2)).

## References

- Ahn et al. 2025. Dion: Distributed Orthonormalized Updates. https://arxiv.org/abs/2504.05295
- Amsel et al. 2026. Dion3: Full-Stack Orthogonal Updates. https://arxiv.org/abs/2608.11612
- Architecture Decisions for Marin 535B-A23B. Architecture Decisions for Marin 535B-A23B. https://openathena.ai/blog/marin-535b-architecture/
- Bergsma et al. 2025. Power Lines: Scaling Laws for Weight Decay and Batch Size in LLM Pre-training. https://arxiv.org/abs/2505.13738
- Bordelon et al. 2023. Depthwise Hyperparameter Transfer in Residual Networks: Dynamics and Scaling Limit. https://arxiv.org/abs/2309.16620
- DeepSeek-AI et al. 2024a. DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model. https://arxiv.org/abs/2405.04434
- DeepSeek-AI et al. 2024b. DeepSeek-V3 Technical Report. https://arxiv.org/abs/2412.19437
- DeepSeek-AI et al. 2026a. DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence. https://arxiv.org/abs/2606.19348
- DeepSeek-AI et al. 2026b. DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression. https://arxiv.org/abs/2609.19969
- Dey et al. 2025. Don't be lazy: CompleteP enables compute-efficient deep transformers. https://arxiv.org/abs/2505.01618
- Donaghy et al. 2026. OPEN-1B: A Fully Auditable Training Run. https://arxiv.org/abs/2609.17380
- EUROPA 2026, 1T MoE on JUPITER. Training a 1T-Parameter MoE on EU public infrastructure with PyTorch and TorchTitan. https://pytorch.org/blog/training-a-1t-parameter-moe-on-eu-public-infrastructure-with-pytorch-and-torchtitan/
- Goyal et al. 2017. Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour. https://arxiv.org/abs/1706.02677
- Hoffmann et al. 2022. Training Compute-Optimal Large Language Models. https://arxiv.org/abs/2203.15556
- Hu et al. 2024a. MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies. https://arxiv.org/abs/2404.06395
- Huang et al. 2026h. Step 3.5 Flash: Open Frontier-Level Intelligence with 11B Active Parameters. https://arxiv.org/abs/2602.10604
- Hägele et al. 2024. Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations. https://arxiv.org/abs/2405.18392
- Jiang et al. 2026a. Hyperparameter Transfer with Mixture-of-Expert Layers. https://arxiv.org/abs/2601.20205
- Jordan 2024 (Muon). Muon: An optimizer for hidden layers in neural networks. https://kellerjordan.github.io/posts/muon/
- Kaplan et al. 2020. Scaling Laws for Neural Language Models. https://arxiv.org/abs/2001.08361
- Khona et al. 2026. SOAP, Muon, and Beyond: Pushing LLM Pretraining Scales. https://arxiv.org/abs/2607.20548
- Kim et al. 2026g. Let's Scale Step by Step: Compute-Efficient Hyperparameter Transfer for Large-Scale Mixture-of-Experts. https://arxiv.org/abs/2608.20061
- Kimi Team 2025 (Kimi K2). Kimi K2: Open Agentic Intelligence. https://arxiv.org/abs/2507.20534
- Kingma and Ba 2014. Adam: A Method for Stochastic Optimization. https://arxiv.org/abs/1412.6980
- Kojic et al. 2026 (Mellum2). Mellum2 Technical Report. https://arxiv.org/abs/2605.31268
- Li et al. 2025b. NorMuon: Making Muon more efficient and scalable. https://arxiv.org/abs/2510.05491
- Li et al. 2025g. Predictable Scale: Part I, Step Law -- Optimal Hyperparameter Scaling Law in Large Language Model Pretraining. https://arxiv.org/abs/2503.04715
- Li et al. 2026m. Pretraining Data Scale Reverses the Muon-AdamW Fine-Tuning Gap. https://arxiv.org/abs/2611.03633
- Liu et al. 2025d. Muon is Scalable for LLM Training. https://arxiv.org/abs/2502.16982
- Loshchilov and Hutter 2017. Decoupled Weight Decay Regularization. https://arxiv.org/abs/1711.05101
- Malladi et al. 2022. On the SDEs and Scaling Rules for Adaptive Gradient Algorithms. https://arxiv.org/abs/2205.10287
- Małaśnicki et al. 2025. $μ$-Parametrization for Mixture of Experts. https://arxiv.org/abs/2508.09752
- McCandlish et al. 2018. An Empirical Model of Large-Batch Training. https://arxiv.org/abs/1812.06162
- Merrill et al. 2025. Critical Batch Size Revisited: A Simple Empirical Approach to Large-Batch Language Model Training. https://arxiv.org/abs/2505.23971
- MiniMax et al. 2025a. MiniMax-01: Scaling Foundation Models with Lightning Attention. https://arxiv.org/abs/2501.08313
- MiniMax et al. 2026. MiniMax-M4: Scaling Model Intelligence Under Compute Constraints. https://arxiv.org/abs/2612.11484
- Mistral Large 4. Mistral Large 4. https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/main/assets/technical_report.pdf
- Mlodozeniec et al. 2025. Completed Hyperparameter Transfer across Modules, Width, Depth, Batch and Duration. https://arxiv.org/abs/2512.22382
- nanochat, experiment log. karpathy/nanochat: dev/LOG.md. https://github.com/karpathy/nanochat/blob/master/dev/LOG.md
- NVIDIA et al. 2026b. Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning. https://arxiv.org/abs/2606.15007
- Pascanu et al. 2012. On the difficulty of training Recurrent Neural Networks. https://arxiv.org/abs/1211.5063
- Porian et al. 2024. Resolving Discrepancies in Compute-Optimal Scaling of Language Models. https://arxiv.org/abs/2406.19146
- Qiu et al. 2026c. On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability. https://arxiv.org/abs/2608.30320
- Reflection 2026, Beam 2.0 post. Pretraining Beam 2.0. https://reflection.ai/blog/pretraining-beam2
- Sakip et al. 2026. COPUS: Co-adaptive Parallelism and Batch Size Selection in Large Language Model Training. https://arxiv.org/abs/2604.26687
- Scaling Law with Learning Rate Annealing. Scaling Law with Learning Rate Annealing. https://papers.nips.cc/paper_files/paper/2025/file/830b1abc6d2da85f23d41169fa44d185-Paper-Conference.pdf
- Shallue et al. 2018. Measuring the Effects of Data Parallelism on Neural Network Training. https://arxiv.org/abs/1811.03600
- Tao et al. 2026. Supercharging Olmo-core for Efficient and Scalable MoE Training. https://arxiv.org/abs/2611.18956
- Team et al. 2026b. Kimi K3: Open Frontier Intelligence. https://arxiv.org/abs/2607.24653
- Tian et al. 2026. Hyperparameter Scaling Laws Across MoE Sparsity. https://arxiv.org/abs/2609.08690
- Tissue et al. 2024. Scaling Law with Learning Rate Annealing. https://arxiv.org/abs/2408.11029
- Vyas et al. 2024. SOAP: Improving and Stabilizing Shampoo using Adam. https://arxiv.org/abs/2409.11321
- Wang et al. 2025c. Scaling and Transferability of Annealing Strategies in Large Language Model Training. https://arxiv.org/abs/2512.13705
- Wen et al. 2024. Understanding Warmup-Stable-Decay Learning Rates: A River Valley Loss Landscape Perspective. https://arxiv.org/abs/2410.05192
- Wen et al. 2026b. Fantastic Pretraining Optimizers and Where to Find Them II: Hyperball Optimization. https://arxiv.org/abs/2606.16899
- Wortsman et al. 2023. Small-scale proxies for large-scale Transformer training instabilities. https://arxiv.org/abs/2309.14322
- Yang et al. 2022. Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer. https://arxiv.org/abs/2203.03466
