# The decoder block

Source: https://xserban.github.io/folia/frontier-systems/posts/f3-decoder-block/ · Version 0.21 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Grattafiori et al. 2024, Table 3], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains why a layer of a language model has its form, and which part of it keeps a deep model stable during training. This lecture builds on 1.1, which counts the work of a layer. Lecture 3.2 continues with attention, Lecture 3.3 with mixtures of experts, and Lecture 3.6 with optimisers.*

## Introduction

A large language model consists of many layers of the same form, applied one after another. Lecture 1.1 described what such a layer computes and how much work it requires. This lecture asks why the layer has this form. Its two computations, attention and a feed-forward network, are only part of the answer. Around them stand additions, normalisations, and sometimes gates, which contribute almost nothing to the operations of a model but determine whether it can be trained at all.

The reason is depth. In a model with 80 layers, every number passes through 160 computations on the way from the input to the output, and the gradient passes through the same number on the way back. A quantity that grows by a small factor in each of them becomes enormous at the end, and one that shrinks by a small factor disappears. During training the weights change as well, so that a quantity that was harmless at the start can become too large after thousands of steps. A run that fails for such a reason at the scale of thousands of accelerators can cost days of work.

The same question therefore returns in every section: which quantity can grow without limit, and which part of the layer limits it? The literature calls a layer of this kind a *decoder block*, because the design originated in the part of a translation model that generated the output. This lecture says “layer”.

**Running example.** The calculations use the model of Lecture 1.1, with the shape of Llama 3 70B: 80 layers, a width of 8,192, a feed-forward width of 28,672, 64 attention heads, and 8 key-value heads [Grattafiori et al. 2024, Table 3]. A second example is measured. Kim and co-authors trained models of up to 3.2 billion parameters with different normalisations and followed the size of the internal values through training (Kim et al. 2025a).

**Outline.** The background section describes the parts of a layer. §1 explains the residual stream and the place of the normalisation, §2 the limits inside attention and the feed-forward network, and §3 designs with several residual streams. §4 explains how attention learns the position of a token, and why long texts are difficult. §5 collects the signs of an unstable run, and §6 turns the results into a starting point for a new model. Attention itself is the subject of Lecture 3.2, Lecture 3.3 treats mixtures of experts, and Lecture 3.6 optimisers.

**To remember.** For each part of a layer, ask which quantity would grow without it. In a deep model, small factors multiply.

## Background: a layer and its operations

**In short.** A layer has two parts. Attention transfers information between tokens, and the feed-forward network processes each token on its own. Both add their results to a vector that runs through the whole model. Normalisation brings a vector to a standard size, and the softmax converts scores into weights that sum to one. If the scores are large, nearly all the weight falls on one entry.

Three operations occur in every section of this lecture: the two parts of a layer, normalisation, and the softmax. Readers who know them can go directly to §1.

### The parts of a layer

A model represents each token by a vector, whose length is the width of the model. A layer changes this vector in two steps.

**Attention** transfers information between tokens. Each token computes a *query*, which expresses what it is looking for, and is compared with the *keys* of all tokens up to and including itself. The result of a comparison is a score. The scores determine how strongly the *value* of each earlier token contributes to a weighted sum. All of this is done several times in parallel with different weights, in the attention heads. Lecture 3.2 explains attention in full.

**The feed-forward network** processes each token on its own. It expands the vector to a larger width, applies a function that is not linear, and projects the result back. It is widely hypothesised to work as a memory in which facts are stored [Cheng et al. 2026b, Section 7 Related Work, ‘Mechanisms of Knowledge Storage’].

The two alternate, so that the information which attention has collected is processed before the next layer collects more.

The result of each part is added to the vector of the token. This vector, which runs from the first layer to the last, is called the residual stream.

**To remember.** Attention transfers information between tokens, and the feed-forward network processes each token alone. Both add their results to the residual stream.

### Normalisation

Before a vector enters a part, it is usually brought to a standard size. The common method is RMSNorm. It divides every entry by the root mean square (RMS) of all entries, which measures the typical size of an entry, and then multiplies each by a learned factor, the *gain*:

$$
\mathrm{RMS}(\bm{x}) = \sqrt{\tfrac{1}{h}\textstyle\sum_i x_i^2}
$$

$$
\mathrm{Norm}(\bm{x}) = \bm{\gamma} \odot \frac{\bm{x}}{\mathrm{RMS}(\bm{x})} .
$$

Here $h$ is the width, $\bm{\gamma}$ the vector of gains, and $\odot$ the multiplication entry by entry. For example, the vector (3, 4) has an RMS of 3.54 and becomes (0.85, 1.13) if the gains are 1. The vector (3,000, 4,000) becomes exactly the same. The older layer normalisation (LN) subtracts the mean of the entries first. The literature still uses its abbreviation LN for both.

**To remember.** Normalisation removes the size of a vector and, apart from the learned gains, retains its direction. The part that follows cannot detect how large the vector was.

### From scores to weights

Attention has to convert its scores into weights that are positive and sum to 1. The softmax does this: it raises $e$ to the power of each score and divides by the sum of the results. The model uses the same function at its output, where it converts one score for each entry of the vocabulary into the probability of the next token.

Two properties of the softmax are important in this lecture. First, only the differences between scores matter, because a constant added to all of them cancels in the division. Second, the result depends strongly on the size of the scores. The scores 2, 1, and 0 give the weights 0.67, 0.24, and 0.09. Ten times larger scores, 20, 10, and 0, give 0.99995 to the first entry and almost nothing to the others. The order is the same in both cases, but the second result hardly uses the other tokens. Within attention, a softmax in this state also passes back a gradient close to zero, so that training can barely correct it. At the output of the model this does not happen, because the loss penalises a confident error strongly.

The spread of the weights is measured by their entropy. It is 0 if one entry has all the weight, and largest if all have the same.

**To remember.** Large scores concentrate the softmax on a single entry. In attention the gradient then almost vanishes.

## 1. The residual stream and normalisation

**In short.** Each part of a layer adds its result to the residual stream and does not replace it. This leaves one path through the model on which the gradient is not multiplied by anything. A normalisation in this path would keep the stream at a fixed size but can weaken the gradient, so many models normalise only the input of each part. Then nothing limits what a part adds, and in measured runs the stream grew during training beyond the range of a common 16-bit format. A second normalisation, at the output of each part, limits this growth at almost no cost.

The two parts of a layer have to be combined in some way, and the simplest one, in which each part passes its result to the next, fails for deep models. This section first explains why results are added. It then compares the places where a normalisation can stand, and follows the size of the stream through training.

### Adding instead of replacing

In a plain sequence, each part would replace the vector of a token by a new one. The gradient, which travels backwards from the loss to the early layers, would then be multiplied by the effect of every part on its way. Whether anything is left at the first layer depends on the product of all these factors.

**In the running example** there are 160 parts. If each of them reduced the gradient by only 10%, the first layer would receive 0.00000005 of it, and its weights would practically not be trained. If each part increased it by 10%, it would grow by a factor of several million.

> **Calculation.** A factor of 0.9 in each part: 80 layers × 2 parts = 160 parts; 0.9 to the power of 160 = 0.00000005

A residual connection avoids this. The part computes a correction $F(\bm{x})$, and the model adds it to its input:

$$
\bm{x}_{\text{new}} = \bm{x} + F(\bm{x}) .
$$

If the input changes by a small amount, the output changes by the same amount plus the effect of $F$. The gradient therefore passes through the addition unchanged, and the contribution of $F$ is added to it. Over many layers the gradient becomes a sum over smaller products in place of one long product [ivoverhoeven.nl, mHC blog post, Stable Gradients]. One term of this sum has no factor at all, so every layer receives the gradient of the output directly. The other terms can still become large or small, which is why the addition alone does not guarantee stability.

The forward direction benefits as well. What an early layer writes remains available to all later ones, so the residual stream can be regarded as a common memory, from which each part reads and into which it writes.

**To remember.** Because each part adds its result, one path through the model has no factors, and the gradient reaches even the first layer. Without it, a factor slightly below 1 in each part would remove the gradient.

### The place of the normalisation

If results are added 160 times, the stream can grow, and a part that was trained on small inputs would receive large ones. A normalisation prevents this, but its effect depends on where it stands. Three places are in use, and Figure 1 shows them for one part of a layer.

- **After the sum.** The stream itself is normalised after every addition. This is the original design, called Post-LN [Kim et al. 2025a, Section 3.1 Post- & Pre-Normalization in Transformers, ‘Post-LN’]. The stream then has the same size everywhere.
- **Before the part.** Only the input of each part is normalised, called Pre-LN [Kim et al. 2025a, Section 3.1 Post- & Pre-Normalization in Transformers, ‘Pre-LN’]. The stream itself passes by.
- **Before and after the part.** The input and the output of each part are normalised, called Peri-LN [Kim et al. 2025a, Section 3.3 Peri-Normalization in Transformers, ‘Peri-LN’], or sandwich normalisation. The stream again passes by, but what is added to it has a controlled size.

**Figure 1.** In the first design the normalisation stands in the path of the residual stream, so the size of the stream is fixed, but the gradient has to pass through every normalisation. In the other two the path is free. *Try:* follow the thick line from bottom to top in each design and count what it passes through. *Simplified:* one part of a layer is shown, either attention or the feed-forward network, and a layer consists of two of them.

The first design gives up part of the advantage of the addition. Every normalisation in the path rescales the gradient, and the product of many factors returns. Several analyses found that Post-LN can weaken the gradient in deeper networks, with slower convergence as a result [Kim et al. 2025a, Section 3.1 Post- & Pre-Normalization in Transformers, ‘Post-LN’]. With the normalisation before the part, the path contains only additions. LLaMA normalises the input of each part to improve the stability of training [Touvron et al. 2023, Section 2.2 Architecture, ‘Pre-normalization \[GPT3\]’].

The price is that the stream has no limit. The normalisation hides its size from each part, but does not reduce it. If a part writes a very large value, this value is maintained through the entire model [Kim et al. 2025a, Section 3.1 Post- & Pre-Normalization in Transformers, ‘Pre-LN’].

**To remember.** A normalisation in the path fixes the size of the stream but weakens the gradient. A normalisation before each part leaves the path free, and the stream may grow.

### Growth during training

How fast the stream grows depends on what the parts write into it. If the results of the parts are independent of each other, they partly cancel, and their sum grows only with the square root of their number. After 160 parts it is about 13 times as large as a single result, which is harmless.

> **Calculation.** Growth of a sum of independent results: 160 results of size 1 add up to about √160 = 12.6; 640 results: √640 = 25.3, twice as much

This describes the start of training. Kim and co-authors measured what happens later, in models with 400 million to 3.2 billion parameters. At the start, the models with one and with two normalisations showed a similar, roughly linear growth of the variance over the layers, and developed differently once training began [Kim et al. 2025a, Section 3.3 Peri-Normalization in Transformers, ‘Controlling Variance & Preserving Gradie…]. The variance is the square of the typical size, so this agrees with the square root above. During training, the variance in the models that normalise only the input grew exponentially over the layers, to extremely large values [Kim et al. 2025a, Section 5.1 Growth of Hidden State].

The authors attribute this to the output of the parts, which is not normalised, so that larger weights lead to larger additions [Kim et al. 2025a, Section 3.2 Variance Behavior from Initialization to Training]. Two steps lead from the moderate growth at the start to the growth observed later. The first concerns the size of a single addition. The weights increase during training, and a part contains several matrices in sequence. If two matrices each become four times as large, their result becomes sixteen times as large. The second step concerns the comparison between layers. Every part receives an input of standard size, so the size of its result does not depend on the size of the stream. If all layers wrote equally large results, the stream would be larger everywhere, but it would grow at most in proportion to the depth, and only with its square root if the results are independent. By this reasoning, which is ours, a growth that is exponential over the layers means that the additions themselves increase from layer to layer by a roughly constant factor. Figure 2 shows only the first step, in a small model with random weights that are equally large in all layers.

**Figure 2.** If only the input of each part is normalised, larger weights lead to a larger stream. If the output is normalised as well, the weights have no influence. With weights four times as large as at the start, the typical entry after 32 layers (solid lines) is 68 in the first case and 6 in the second. *Try:* return the weights to their initial size, and compare the two curves again. Then increase them until the largest entry passes the limit of the format FP16. *Simplified:* one part in each layer, a width of 128, random weights that are not trained. The figure shows the mechanism, and not the exponential growth that was measured in trained models.

**To remember.** The stream looks harmless at the start of training and grows with the weights. Record its size for each layer during the run.

### Large values and the number format

A large stream is not wrong in itself, because each part normalises it before use. It becomes a fault when the number format can no longer represent it. The 16-bit formats differ in this respect.

FP16 represents numbers only up to 65,504 [Kim et al. 2025a, Appendix K Additional Discussions of Precision Constraints Imposed by Pre-LN]. A larger value becomes infinite, and the results that depend on it are lost. BF16 uses more of its bits for the range and fewer for the digits. Its largest number is about $3 \times 10^{38}$, so the stream practically never exceeds it. In the 3.2B models of Kim and co-authors that normalise only the input, the largest values exceeded the maximum of FP16 after 0.5 billion training tokens, whereas they stayed below it with two normalisations [Kim et al. 2025a, Section 7.2 Precision Constraints Imposed by Pre-LN]. The runs themselves did not use FP16.

BF16 removes the problem of the range, but not that of the digits. It distinguishes only about 2 to 3 decimal digits, so small additions to a large number are rounded away.

**An example.** Near 60,000, neighbouring BF16 numbers are 256 apart, for example 59,904 and 60,160. If an entry of the stream has the value 59,904 and a later layer adds 100, the result is rounded back to 59,904, and the contribution of that layer to this entry is lost.

> **Calculation.** Rounding of a large entry in BF16: BF16 stores 8 significant binary digits; Between 32,768 and 65,536 neighbouring numbers are 32,768 ÷ 128 = 256 apart; 59,904 = 234 × 256 is such a number, and the next one is 60,160; 59,904 + 100 = 60,004 lies closer to 59,904 and is rounded back to it; An addition smaller than 256 ÷ 2 = 128 can be lost

One remedy is to store and add the stream in 32 bits, while the parts compute with fewer. The team of Beam, a model with 501 billion parameters, computed the entire residual stream in FP32 [Team et al. 2026c, Section 2.1 Recipe, ‘Residual Stability’]. The other remedy is to limit the values. This is also useful for formats with 8 bits or fewer, whose range is much smaller (see Lecture 3.4).

**To remember.** Check two things for a large stream: whether its largest entry fits the range of the format, and whether a typical addition is larger than the rounding. BF16 solves only the first.

### Normalising the output as well

A normalisation after each part, but before the addition, limits what the part can add. Its learned gain, and no longer the size of all its weights, determines the size of the addition.

In the experiments of Kim and co-authors, this removed the failures. With the normalisation at the input only, three of five runs with 3.2 billion parameters diverged [Kim et al. 2025a, Table 11], and two of five with 400 million, but none with 1.5 billion. With both normalisations none diverged. Among the runs that finished, the average benchmark score at 3.2 billion parameters was 58.6 instead of 56.7 [Kim et al. 2025a, Table 1]. All runs used the learning rate that was best for the normalisation of the input alone [Kim et al. 2025a, Section 4.2 Pre-Training Large Language Models].

The improvement in quality is less certain than that in stability. In two other studies the designs were nearly equal, with the same average perplexity at 1.3 billion parameters for a high learning rate [Li et al. 2026b, Table 1] and for a still higher one [Li et al. 2026b, Table 1] and average scores of 64.3 and 64.1 at 5 billion [Wang et al. 2026d, Table 2].

The cost is small in any case.

**In the running example** a second normalisation adds 1.3 million gains to 70 billion parameters, or 0.002%. It does read and write the vectors once more, which takes some time on the accelerator.

> **Calculation.** Weights added by a second normalisation: 80 layers × 2 parts × 8,192 learned factors = 1.3 million; 1.3 million ÷ 70.5 billion = 0.002%

Large models differ in this choice, as the first box below shows.

**To remember.** Normalising the output of each part limits what it can add to the stream. It costs almost nothing, and in a controlled study with models of up to 3.2 billion parameters no run with it diverged.

Use in large models

Large models use all three possibilities: a normalisation of the input, of the output, or of both. Qwen3 normalises the input [Yang et al. 2025a, Section 2 Architecture]. Beam normalises input and output [Team et al. 2026c, Section 2.1 Recipe, ‘Residual Stability’], and so does Trinity Large [Singh et al. 2026, Section 2.4 Normalization], with 400 billion parameters [Singh et al. 2026, Section 1 Introduction]. OLMo 2 and its successor Olmo 3 [Olmo Team 2025 (Olmo 3), Table 33] normalise the output instead of the input [OLMo et al. 2024, Section 2.1 Model Architecture], which leaves the path equally free. In its development runs, the OLMo 2 team combined this place of the normalisation with the normalisation of queries and keys described in §2. Neither change brought good results in isolation, but together they reduced the growth of the gradient during training and its spikes [OLMo et al. 2024, Section 3.3 Architecture Improvements, ‘3.3.2 Reordered norm and QK-norm’]. The report compares them with the preceding model of the same team and gives no numbers for the single changes. The result shows that two changes can depend on each other, and not that every model requires both.

**To remember.** Two changes can depend on each other, so test the placement of the normalisation together with the normalisation of queries and keys.

Newer placements compared

Three proposals of 2025 and 2026 return to a normalised stream and try to weaken the gradient less than Post-LN does. SiameseNorm keeps a second stream whose path is free. The other two have no free path, but normalise it once in each layer and not twice. Each performs best in the paper that introduces it, but the comparisons differ in size, data, and learning rate.

| Design       | Idea                                                                                                                             | Result in its own paper                                                                                                   |
|:-------------|:---------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------|
| HybridNorm\* | normalise queries, keys, and values inside attention, and the stream once in each layer [Zhuo et al. 2025, Section 3 HybridNorm] | average score 64.2 against 63.0 [Zhuo et al. 2025, Table 1] for normalisation before the part, 1.2B parameters, 1T tokens |
| SiameseNorm  | two streams, one normalised after each addition and one not [Li et al. 2026b, Section 3 SiameseNorm]                             | perplexity 10.43 [Li et al. 2026b, Table 1] against 10.84, 1.3B parameters, 100B tokens                                   |
| SpanNorm     | the addition spans the whole layer [Wang et al. 2026d, Section 3.2 The SpanNorm Architecture Design], and the sum is normalised  | average score 66.6 [Wang et al. 2026d, Table 2] against 64.1, 5B parameters, 200B tokens                                  |

The star denotes the variant whose first layer is normalised before the part. The plain HybridNorm was only slightly better in the same test, with 63.3 [Zhuo et al. 2025, Table 1], and slightly worse after 200B tokens, with 59.2 against 59.6 [Zhuo et al. 2025, Table 12].

The learning rate explains part of the contradictions. In the study of SiameseNorm, designs that normalise after the sum diverged or had severe spikes at a rate of 0.002, whereas those that normalise before the part converged [Li et al. 2026b, Section 4.2 Main Results]. The study of SpanNorm trained HybridNorm and the design with two normalisations at half the rate of SpanNorm, in the first case because its gradient vanished at higher rates [Wang et al. 2026d, Appendix B Detailed Experimental Setups, ‘Training Hyperparameters’]. A design that is trained at a rate chosen for another one is at a disadvantage. We found none of the three in a report on a very large model.

**To remember.** Compare placements only if the learning rate has been tuned for each of them.

#### The gradient in a single layer (research level)

Kim and co-authors support their measurements with an analysis of the output matrix of one feed-forward network. If only the input is normalised, the gradient of this matrix is proportional to the size of the values that enter it. A single extremely large value can therefore make the gradient very large, which leads to instability [Kim et al. 2025a, Section 3.4 Stability Analysis in Normalization Strategies]. With a normalisation of the output, the gradient is divided by the size of that output, which acts as a damping factor [Kim et al. 2025a, Section 3.4 Stability Analysis in Normalization Strategies].

The analysis has a limited scope. It considers one layer whose output enters the softmax directly, with a simpler activation function than the trained models use [Kim et al. 2025a, Appendix C Proof of Theoretical Insight]. It explains the mechanism and does not prove that a complete model is stable.

**To remember.** Without a normalisation of the output, the gradient grows with the values inside the layer. With it, large values reduce their own influence.

## 2. Inside attention and the feed-forward network

**In short.** Normalising the input of a part does not limit the values that arise inside it. Attention scores are products of two vectors, so they grow with the square of the weights, and large scores concentrate attention on one token. Normalising queries and keys sets an upper bound for the scores. A gate on the output of attention lets the model reduce the contribution of a head directly. The feed-forward network contains most of the weights, and its gated form can produce outliers of its own. The scores of the output need a limit as well, because the loss does not determine their level.

A stream of limited size does not make a run stable, because the two parts of a layer contain weights of their own, and these grow during training. This section follows the values from the input of attention to the output of the model, and identifies at each point what could grow and what limits it.

### Growth of the attention scores

In attention, a query $\bm{q}$ is compared with a key $\bm{k}$ by their product:

$$
\text{score} = \frac{\bm{q} \cdot \bm{k}}{\sqrt{d}} ,
$$

where $d$ is the number of entries that a head uses for each vector, 128 in the running example. Such a score is also called a logit. Queries and keys are computed from the same normalised input by two weight matrices. If the weights of both double, the query and the key double as well, and the score becomes four times as large. If they triple, it becomes nine times as large.

Wortsman and co-authors trained small models at high learning rates in order to reproduce the instabilities of large ones. They consider this square the reason why the attention scores become large first: among the quantities they tested, only the scores depend on the square of the size of the weights [Wortsman et al. 2023, Appendix C Output norm growth]. The growth came from longer queries and keys, and not from a better alignment between them [Wortsman et al. 2023, Section 3.1 Reproducing two known instabilities at small scale, ‘3.1.1 Attention logit gr…].

What follows is the behaviour of the softmax described in the background section. With large scores, attention selects a single token and ignores the others, and its gradient almost vanishes. Figure 3 shows this for one query and 128 keys.

**Figure 3.** As the weights grow, attention concentrates on one token, unless queries and keys are normalised. When the weights have doubled, half of the attention falls on a single one of 128 tokens. With normalised queries and keys the share remains at 7%, whatever the weights are. *Try:* increase the weights to four times their size and read off the share of the strongest token. *Simplified:* one query and 128 keys with random entries, 64 for each vector, and learned gains fixed at 1. In a trained model, concentrating on one token can be useful.

**To remember.** Attention scores grow with the square of the weights. When the weights double, the scores become four times as large.

### Normalising queries and keys

The remedy applies the method of §1 at another place. Each query and each key is brought to a standard size just before they are multiplied, which is called QK normalisation. The weights can then grow without any effect on the size of the scores.

This gives an upper bound that can be calculated. After normalisation with gains of 1, the entries of a vector have a typical size of 1, so its length is $\sqrt{d}$. The product of two vectors is largest if they point in the same direction, and is then the product of their lengths, which is $d$. Division by $\sqrt{d}$ leaves

$$
|\text{score}| \le \sqrt{d} .
$$

**In the running example** each head has 128 entries, so with gains of 1 no score can exceed 11.3. Without normalisation there is no such bound. The original Llama 3 does not state that it uses this method. The calculation shows what it would achieve in a model of this shape.

> **Calculation.** The largest attention score of the running example: Entries for each head: 8,192 ÷ 64 = 128; Length of a normalised vector: √128 = 11.3; Largest product of two such vectors: √128 × √128 = 128; Divided by √128: 11.3

The learned gains can raise the bound where a head has to select one token sharply. In Beam, fixing the gains bounded the scores strictly but degraded the extrapolation to long contexts [Team et al. 2026c, Section 2.1 Recipe, ‘Attention’], so the team retained them.

The main benefit is a tolerance for higher learning rates. From an experiment with a small model, which the folded box below describes, Gelberg and co-authors conclude that the primary role of the method is that of a stabiliser that permits a higher learning rate [Gelberg et al. 2025, D.3 The effect of QKNorm].

**Use in large models.** Qwen3 introduced it to ensure stable training [Yang et al. 2025a, Section 2 Architecture]. Beam [Team et al. 2026c, Section 2.1 Recipe, ‘2.1.1 Model Architecture’], Trinity Large [Singh et al. 2026, Section 2.2 Attention], and MiniMax-M4 [MiniMax et al. 2026, Section 2.3 Muon Optimizer, ‘Update Scaling and Attention Stability’] use it as well.

**To remember.** QK normalisation limits every attention score to the square root of the head dimension, times the learned gains. The benefit reported most clearly is stability at higher learning rates.

An experiment with and without QK normalisation

Gelberg and co-authors removed the position encoding (§4) from a trained model with 360 million parameters and trained it briefly further at three learning rates. Without QK normalisation, the run became unstable at the highest rate, with a final loss of 6.3 instead of 2.5 [Gelberg et al. 2025, Table 11]. At the two lower rates the loss was lower without the normalisation, 2.53 against 2.56 and 2.71 against 3.10 (Gelberg et al. 2025).

The normalisation thus avoided a failure at the highest rate. It gave a higher loss at the lowest rate and made little difference at the middle one. The setting is special, because the weights had been trained without it.

**To remember.** Compare a design with and without QK normalisation at several learning rates. At a low rate it can increase the loss.

Models without separate keys for each head

Some models store a compressed vector for each token in place of the keys of all heads, in order to save memory. In *latent attention* (see Lecture 3.2 §1) the keys are never computed in full during inference. QK normalisation needs them in full and is therefore not compatible with this design [Anson and Aitchison 2025, Abstract].

Two other methods limit the scores in such models. Kimi K2 rescales the weights of a head whenever its largest score exceeds a threshold [Kimi Team 2025 (Kimi K2), Section 2.1 MuonClip: Stable Training with Weight Clipping, ‘Taming Muon with QK-Clip’]. This method, QK-Clip, belongs to the optimiser and is explained in Lecture 3.6 §6. DeepSeek-V4, whose attention compresses keys and values in another way, normalises each query and the single compressed vector [DeepSeek-AI et al. 2026a, Section 2.3 Hybrid Attention with CSA and HCA, ‘Query and Key-Value Entry Normalization’], and for this reason does not use QK-Clip [DeepSeek-AI et al. 2026a, Section 2.4 Muon Optimizer, ‘Avoiding Exploding Attention Logits’].

**To remember.** If the keys are not computed in full, limit the compressed vector or the weights.

### Gates on the output of attention

The weights of a softmax always sum to 1. A head for which no earlier token is relevant must therefore still distribute its attention somewhere. Trained models often solve this by directing it to the first token, whose content contributes little, and extremely large values in the stream often accompany this pattern.

A *gate* offers a simpler way. For each entry of the output of a head, a number between 0 and 1 is computed from the current token and multiplied with the entry. If the gate is near 0, the head contributes nothing.

A team at Qwen compared more than 30 variants and found a separate gate for each head to be consistently better [Qiu et al. 2025b, Abstract]. In a mixture of experts with 15 billion parameters, the largest value in the stream, averaged over the layers, fell from 1,053 to 94, and the attention paid to the first token from 47% to 5% [Qiu et al. 2025b, Table 4]. The benchmark MMLU rose from 58.8 to 60.8 [Qiu et al. 2025b, Table 3]. This agrees with the explanation above but does not prove it. In the same study, a gate on the values alone also removed most of the extreme values, although the first token still received 30% of the attention. The authors conclude that extreme values are not a necessary condition for this pattern [Qiu et al. 2025b, Section 5.2 Attention Sink].

Gates of this kind are used in Kimi K3 [Team et al. 2026b, Section 2.1 Hybrid Attention, ‘2.1.2 Gated MLA’], and also in Beam and Trinity Large. The comparisons were published by the developers of the method.

**To remember.** A gate allows a head to contribute nothing. In the tests of one team, gates computed separately for each head removed most of the attention to the first token and most of the extreme values.

### The feed-forward network

The second part of a layer has the simplest structure and the most weights. In its original form it consists of two matrices with a non-linear function between them. The first expands the vector, usually to four times the width, and the second projects it back.

Most current models use a gated form, called SwiGLU. It expands the vector twice, with two different matrices $W_1$ and $W_3$, and multiplies the results entry by entry:

$$
\mathrm{FFN}(\bm{x}) = W_2\big(\mathrm{SiLU}(W_1\bm{x}) \odot W_3\bm{x}\big) .
$$

SiLU is a smooth function that suppresses negative values and retains positive ones. One of the two factors therefore acts as a gate for the other. PaLM adopted this form because it had been shown to give significantly better quality than the simpler functions [Chowdhery et al. 2022, Section 2 Model Architecture]. The comparison was made at equal compute [Chowdhery et al. 2022, Section 2 Model Architecture].

With a third matrix, the network would have half as many weights again. LLaMA therefore reduced the expansion from 4 to two thirds of 4 [Touvron et al. 2023, Section 2.2 Architecture, ‘SwiGLU activation function \[PaLM\]’], which gives 3 × 8/3 = 8 times the square of the width, exactly as many weights as 2 × 4. Llama 3 expands more.

**In the running example** the expansion is 28,672 ÷ 8,192 = 3.5. The three matrices of the feed-forward network have 3 × 8,192 × 28,672 = 705 million weights in each layer. Attention has two matrices of 8,192 × 8,192 weights, for the queries and for the output. The matrices for keys and values are smaller, 8,192 × 1,024, because the 64 heads share 8 key-value heads with 128 entries each (see Lecture 3.2 §1). Together these are 151 million, so 82% of the weights of a layer belong to the feed-forward network. Because most operations follow the weights, about the same share of the arithmetic belongs to it. Only the comparison of queries with keys and the weighted sum of the values use no weights, and together they add about 4% at 4,096 tokens (see Lecture 1.1 §1). This is why Lecture 3.3 replaces this part, and not attention, by a mixture of experts.

> **Calculation.** Weights in one layer of the running example: Queries and output of attention: 2 × 8,192 × 8,192 = 134.2 million; Keys and values: 2 × 8,192 × (8 heads × 128) = 16.8 million; Feed-forward network: 3 × 8,192 × 28,672 = 704.6 million; Share of the feed-forward network: 704.6 million ÷ 855.6 million = 82%; Model: 80 × 855.6 million + 2 × 128,000 × 8,192 for the tables of the vocabulary = 70.5 billion

The product of two factors can become very large when both are. DeepSeek-V4 therefore limits one factor to values between −10 and 10 and the other to at most 10 [DeepSeek-AI et al. 2026a, Section 4.2 Pre-Training Setups, ‘SwiGLU Clamping’]. Kimi K3 uses a smooth cap [Team et al. 2026b, Section 2.3 Stable LatentMoE, ‘2.3.2 Sigmoid Tanh Unit GLU’], and Beam 2.0, a later model from the developer of Beam, adopted the same kind of cap [Reflection 2026, Beam 2.0 post, Pretraining the Beam 2.0 foundation]. Lecture 3.4 §1 explains why such outliers are a problem for training with few bits.

**To remember.** The feed-forward network contains about four fifths of the weights of a layer. Its gated form multiplies two factors, so several large models limit both.

### The scores of the output

After the last layer, the model computes one score for each entry of the vocabulary, and the softmax converts these scores into probabilities. Here the danger is of another kind. Since a constant added to all scores does not change the probabilities, the loss does not determine the level of the scores, and they can drift during a long run.

Wortsman and co-authors reproduced this in small models at high learning rates. Without weight decay, the small reduction of all weights at every step, it occurred at every size they tested [Wortsman et al. 2023, Section 3.1 Reproducing two known instabilities at small scale, ‘3.1.2 Output logit diver…], and only towards the end of training [Wortsman et al. 2023, Section 3.1 Reproducing two known instabilities at small scale, ‘3.1.2 Output logit diver…]. One remedy is a small additional loss that penalises the drift. It is called z-loss, after the letter $Z$ for the sum in the denominator of the softmax:

$$
\text{z-loss} = 10^{-4} \cdot (\log Z)^2 .
$$

PaLM introduced it and found that it increased the stability of training [Chowdhery et al. 2022, Section 5 Training Setup]. In the larger models of Wortsman and co-authors, weight decay had the same effect [Wortsman et al. 2023, Section 3.1 Reproducing two known instabilities at small scale, ‘3.1.2 Output logit diver…].

**To remember.** The loss does not fix the level of the output scores. A small z-loss or weight decay keeps them from drifting.

#### Other choices with a stability motive (research level)

PaLM removed the constant terms (biases) from its matrices and normalisations and reports greater stability for large models [Chowdhery et al. 2022, Section 2 Model Architecture]. Most later designs follow. The same model computes attention and the feed-forward network side by side from the same input, and not one after the other. This was about 15% faster at large scale, with slightly lower quality at 8 billion parameters and no loss at 62 billion [Chowdhery et al. 2022, Section 2 Model Architecture].

The gates on the output of attention also made loss spikes rarer [Qiu et al. 2025b, Section 3.2 Main Results, ‘3.2.2 Gated Attention for Dense Models’]. In a later study from the Qwen team, another gate, on the normalised input of a part, lowered their number from 32.0 to 3.2 in 10,000 steps [Qiu et al. 2026c, Section 3.3 Stability Stress Test, ‘Mechanism: The Role of the Gate’]. The model had 28 layers and was trained at three times its best learning rate, so the number describes the tolerance at an extreme setting, and not a normal run.

**To remember.** Tests at an exaggerated learning rate show how much tolerance a design has. They do not predict the number of spikes in a normal run.

## 3. Several residual streams

**In short.** All layers read from and write into the same residual stream, which limits what early layers can pass on undisturbed. Several large models therefore use four streams, which each part combines and updates with learned weights. In a first version, matrices that mix the streams multiplied over depth and amplified the signal about 3,000 times. If these matrices are restricted to entries that are not negative, with rows and columns that sum to one, their product cannot amplify the signal. The designs reduce the loss, but they cost memory and time, so their benefit has to be compared at equal time.

Since 2024, several designs have changed the residual connection itself. One of them became unstable at large scale, and the mechanism of this failure, a product over many layers, is of more lasting interest than the designs, which are still changing.

### Reading and writing several streams

A single stream has to serve all layers. What an early layer writes is mixed with everything that is written after it, and a later layer cannot read the two separately.

*Hyper-connections* (HC) widen the stream into several, usually four. Each has the full width of the model. A part of a layer then performs three steps:

1.  **Read.** It forms its input as a weighted sum of the four streams.
2.  **Write.** It adds its result to each stream with a separate weight.
3.  **Mix.** Before the addition, the streams are mixed with each other by a matrix of 4 × 4 numbers.

All these weights are learned, and in most versions they depend on the current token. With one stream and all weights equal to 1, the design is the ordinary residual connection.

The additional arithmetic is very small, about 0.15% more operations in the forward pass [Zhu et al. 2024a, Table 8] of a model with 7 billion parameters. The effort lies elsewhere. Four vectors in place of one have to be read from memory and written back at every part, and the memory traffic of the stream grows about in proportion to their number [Xie et al. 2025a, Table 2; Xie et al. 2025a, Section 3.2 System Overhead]. In training they also have to be stored until the backward pass.

**To remember.** Several streams require almost no additional arithmetic, but a multiple of the memory traffic of the stream. A count of operations does not show this cost.

### Products of mixing matrices

The mixing step changes a property on which §1 relied. In the ordinary design, the stream passes from the first layer to the last unchanged. With mixing, it is multiplied by a matrix at every part. What arrives at the end is multiplied by the product of all these matrices, and the same holds for the gradient on its way back.

DeepSeek measured the consequence in a mixture of experts with 27 billion parameters [Xie et al. 2025a, Table 5] and 30 layers. The *amplification* of the product, that is, the largest factor by which it can enlarge a signal, reached peaks of about 3,000 [Xie et al. 2025a, Section 3.1 Numerical Instability]. The loss rose unexpectedly at about step 12,000, together with an unstable gradient [Xie et al. 2025a, Section 3.1 Numerical Instability; Xie et al. 2025a, Figure 2]. This was a single run. In a dense model with 7 billion parameters, the authors of hyper-connections had observed no spikes at all [Zhu et al. 2024a, Section 4.3 7B Models].

An amplification of 3,000 does not require extreme matrices. If it is shared equally among 60 steps, each step amplifies by a factor of only 1.14. Figure 4 shows the same effect with random matrices.

> **Calculation.** The amplification in a single step: 30 layers × 2 parts = 60 steps; 60th root of 3,000 = 1.14; With 1.05 in each step: 1.05 to the power of 60 = 19

**Figure 4.** The product of free mixing matrices amplifies the signal more and more, whereas the product of matrices with positive entries, whose rows and columns sum to one, has an amplification of 1 at every depth. Each free matrix differs only moderately from one that leaves the streams unchanged, but after 60 steps the amplification is 31. *Try:* set the deviation to 0, where nothing is amplified, and then raise it to 0.30. *Simplified:* four streams and one random matrix for each step. In a real model the matrices are learned and depend on the token. The amplification is the largest sum of absolute values in a row of the product.

**To remember.** An amplification slightly above 1 at each step multiplies over depth. Examine the product over all layers, and not the single matrix.

### A constraint on the mixing

DeepSeek’s solution, called *manifold-constrained hyper-connections* (mHC), restricts the mixing matrices. All entries must be positive or zero, and every row and every column must sum to 1 [Xie et al. 2025a, Section 4.1 Manifold-Constrained Hyper-Connections]. Such a matrix is called doubly stochastic.

The restriction has two useful consequences. Each stream after the mixing is a weighted average of the streams before it, and an average cannot be larger than the largest of its terms. Furthermore, the product of two such matrices is again such a matrix [Xie et al. 2025a, Section 4.1 Manifold-Constrained Hyper-Connections]. The bound therefore holds for the product over any number of layers, and this is what a limit on each single matrix does not usually guarantee.

The matrices are produced by an iteration that divides rows and columns by their sums in turn. It is stopped after 20 rounds [Xie et al. 2025a, Section 4.2 Parameterization and Manifold Projection], so the condition holds only approximately. The largest measured amplification over all layers was about 1.6 instead of 3,000 [Xie et al. 2025a, Section 5.4 Stability Analysis], and the loss of the 27B model ended 0.021 below that of the ordinary design [Xie et al. 2025a, Section 5.2 Main Results].

The bound has a price. Repeated averaging makes the streams more and more similar, so what distinguishes them is lost after some layers. The Research part at the end of this section estimates after how many.

**To remember.** If no mixing matrix has negative entries and all rows and columns sum to one, no product of them can amplify a signal. The same averaging lets the streams forget their differences.

### Benefits and costs

Whether more streams are worthwhile depends on how the benefit is measured. The developers report lower losses with small overheads. DeepSeek states 6.7% more training time [Xie et al. 2025a, Section 1 Introduction] for four streams, with kernels written for the purpose.

An independent group, Abreu and co-authors, implemented three designs and compared them with the ordinary connection. For each they determined how much less compute a model needs to reach the same loss, first in operations and then in time. The first row of the table is the design described above. The other two are explained in the box below.

| Design                                 | Saving in operations, 6B | Saving in time, 6B, with the overhead of 30B | Overhead in time for a step, 30B | Additional peak memory, 30B |
|:---------------------------------------|-------------------------:|---------------------------------------------:|---------------------------------:|----------------------------:|
| Constrained mixing (mHC), four streams |                      19% |                                         7.5% |                              15% |                         38% |
| Gated reading, four streams            |                       8% |                                           5% |                              19% |                         89% |
| Attention over earlier layers          |                      14% |                                          11% |                             4.5% |                          9% |

All three designs save compute, but their savings shrink when time is counted in place of operations [Abreu et al. 2026, Section 3.3 Discussion of Results, ‘Training and inference overhead’], and the additional memory is considerable for the designs with four streams [Abreu et al. 2026, Section 3.3 Discussion of Results, ‘Training and inference overhead’].

Several conditions limit these numbers. The authors regard them as a reference and not as an exact comparison [Abreu et al. 2026, Section 3.3 Discussion of Results, ‘Training and inference overhead’], because other implementations may be faster. The models were dense, whereas in a mixture of experts the stream is a smaller part of the step, so the overhead is smaller too. The table also combines two sizes. The savings in operations were measured at 6 billion parameters, in short runs with 20 training tokens for each parameter, but their conversion into time uses the overhead measured at 30 billion [Abreu et al. 2026, Section 4.4 Compute efficiency with ESC variants], and that of gated reading is an estimate, because the model did not fit into memory [Abreu et al. 2026, Table 10]. At 6 billion parameters the overhead was larger, 18% for constrained mixing and 7% for attention over earlier layers [Abreu et al. 2026, Table 10]. By our calculation, a model of this size would therefore save only about 4% and 8% of the time.

> **Calculation.** Saving in time with the overhead of a model with 6 billion parameters: Constrained mixing: 1 − (1 − 0.19) × 1.184 = 4%; Attention over earlier layers: 1 − (1 − 0.14) × 1.074 = 8%

**To remember.** Compare a new residual design at equal time. In the independent test, less than half of the operations saved by constrained mixing remained as saved time.

Three other designs in large models

Other laboratories have chosen designs without a free mixing matrix. The results of the three designs are reported by their developers. The last two paragraphs before the box to remember come from the independent comparison by Abreu and co-authors.

**Gated reading.** In the *gated residual* of Qwen3.8-Flash-Next, each part reads four streams through gates, one value for each entry, and adds its result to each stream. The streams are never mixed, so no product of matrices can grow. In a mixture of experts with 25 billion parameters, 3 billion of them active, the loss was 1.617 with one stream, 1.594 with constrained mixing that depends on the token, and 1.590 with gated reading [Qiu et al. 2026c, Table 5]. The authors consider the last two comparable [Qiu et al. 2026c, Section 2.2 Residual, ‘Gated Residual’].

**Attention over earlier layers.** In the *attention residuals* of Moonshot, a layer does not read a sum of all earlier results. It weights them with a softmax, as attention weights earlier tokens. To save memory, the results are first summed over groups of layers. This design reached the loss of an ordinary model that was trained with 1.25 times the compute [Team et al. 2026e, Section 1 Introduction]. Kimi K3 uses it with eight groups of up to 12 layers [Team et al. 2026b, Section 2.2 Attention Residuals, ‘Block Attention Residuals’].

**Streams of fixed length.** Beam 2.0 keeps four streams, whose length is held constant for each token [Reflection 2026, Beam 2.0 post, Pretraining the Beam 2.0 foundation]. A part changes only the direction of the vectors, so the size of the stream is limited by construction. The developer reports 20 to 25% more efficient use of compute in its series of model sizes [Reflection 2026, Beam 2.0 post, Pretraining the Beam 2.0 foundation], but not the models used for the comparison or the cost in time.

**Learning rate.** In the comparison by Abreu and co-authors, the best learning rate of the new designs was two to three times lower than that of the ordinary one [Abreu et al. 2026, Section 3.3 Discussion of Results, ‘Learning-rate sensitivity’] in short training runs, a difference that largely disappeared in runs five times as long [Abreu et al. 2026, Section 3.3 Discussion of Results, ‘Learning-rate sensitivity’]. A comparison therefore requires a separate search of the rate for each design.

A simpler change should be tested first. Abreu and co-authors added the vector of the input token to the stream again before every layer. This alone matched the ordinary design with about 11% fewer operations [Abreu et al. 2026, Abstract].

**To remember.** The designs differ in how they avoid growth: by a constraint, by leaving out the mixing, or by fixing the length.

Layers that are used twice

A model can also become deeper without additional weights if a group of layers is applied repeatedly. This saves memory for the weights, but no compute. Schwethelm and co-authors found that a model with 410 million parameters, in which one block of layers is used four times, performs like an ordinary one with 580 million and costs as much to train as one with 1 billion [Schwethelm et al. 2026, Abstract].

Z.ai also states that such models, trained from the start, lag behind ordinary ones at equal compute [GLM-5.4 - Overview, Key Advancements]. It converted a finished model instead: GLM-5.4 applies 28 layers of the GLM-5 base model twice [GLM-5.4 - Overview, Key Advancements]. The limit of this lecture’s main question appeared here as well. When the output of the first pass simply replaced its input, the size of the activations grew from pass to pass [GLM-5.4 - Overview, Key Advancements], and a gate for each token was added.

**To remember.** Using layers repeatedly saves weights and not compute. It is an option when memory is the limit.

#### How long the streams remember their differences (research level)

Li, Sha, and Yang analysed how fast the constrained mixing makes the streams equal (Li et al. 2026c). The four streams can be divided into their mean and their differences from the mean. The mean passes through every mixing matrix unchanged in size [Li et al. 2026c, Section 3 The mean channel and the difference channel], so with respect to the mean the model is an ordinary residual network. At every step, at most a share $\sigma_2$ of the differences remains, where $\sigma_2$ is the second largest singular value of the matrix. This share is below 1 if all entries are positive [Li et al. 2026c, Section 3 The mean channel and the difference channel].

After $k$ steps at most $\sigma_2^k$ of a difference remains if $\sigma_2$ is the same in all of them, so a difference lasts for at most about $1/(1-\sigma_2)$ steps. With $\sigma_2 = 0.9$ these are 10 steps, and little is left after 30. The authors describe such a model as a residual network on the mean with a memory of the last few results [Li et al. 2026c, Section 3 The mean channel and the difference channel]. The matrices that DeepSeek shows from training agree with this. Single ones have many entries between 0.05 and 0.5, while the products over 30 and more steps have entries between about 0.17 and 0.35 [Li et al. 2026c, Section 3 The mean channel and the difference channel, ‘What this explains’], close to the 0.25 of a plain average.

The analysis trained no model [Li et al. 2026c, Section 8 Numerical experiments], and it does not say whether a longer memory would improve a language model [Li et al. 2026c, G.2 Limits]. Its alternative, mixing matrices that preserve all lengths, gives up the positive entries [Li et al. 2026c, Section 7 Isometric mixers], and with them the property that each stream is an average of the others.

**To remember.** Constrained streams distinguish the results of at most about the last 1/(1 − σ₂) steps. Of earlier results only the mean over the streams remains.

## 4. Position

**In short.** Attention compares tokens by their content and has no direct information about their order. Most models supply it by rotating queries and keys by an angle proportional to the position, so that a score depends on the distance of two tokens. The entries are divided into pairs that rotate at different speeds. The slow pairs do not complete a turn within the training length, so a longer text shows them angles they have never met. Methods that extend the context slow these pairs down. Some models omit the rotation in part of their layers.

“The dog bites the man” and “the man bites the dog” consist of the same tokens. An attention score depends only on the query and the key, so without further information each word would be compared with the others in the same way in both sentences. This section explains how the position enters the score, and why a model that was trained on texts of one length can fail on longer ones.

### Rotation by position

The common method is the *rotary position embedding* (RoPE). It changes neither the tokens nor the values, but only the queries and keys. Their entries are divided into pairs, and each pair is regarded as an arrow in a plane. Before the comparison, the arrow is rotated by an angle that is proportional to the position of the token.

The product of two arrows depends on the angle between them. If a query at position 105 and a key at position 100 are rotated by 105 and 100 steps, the angle between them changes by 5 steps. The same holds for the positions 1,005 and 1,000. Apart from the content of the two tokens, the score therefore depends only on the distance of the two tokens, and not on their absolute positions [Shang et al. 2025, Section 2.1 Preliminary].

One speed of rotation would not suffice. After a full turn the arrow returns to its starting angle, so a fast rotation distinguishes neighbouring tokens but repeats itself at larger distances. A slow rotation distinguishes large distances but hardly changes from one token to the next. RoPE therefore uses many speeds at the same time.

**To remember.** A rotation proportional to the position makes the score depend on the distance of two tokens. Fast pairs encode small distances, and slow pairs large ones.

### Fast and slow pairs

The speeds are given by one formula. A head with $d$ entries has $d/2$ pairs, numbered from $c = 0$. The number of tokens after which pair $c$ has completed a turn, its *wavelength*, is

$$
\lambda_c = 2\pi \cdot \Theta^{\,2c/d} ,
$$

where $\Theta$, the *base*, is a number chosen by the designer. The first pair always completes a turn after about 6 tokens. The larger the base, the slower are the others. Early models used a base of 10,000 [Shang et al. 2025, Section 2.1 Preliminary], and Llama 3 raised it to 500,000 to support longer contexts [Grattafiori et al. 2024, Section 3.2 Model Architecture].

A pair whose wavelength exceeds the length of the training texts never completes a turn in training. The model has learned what its angles mean only for a part of the circle. In a longer text the pair reaches angles it has never met, and the scores computed from them are unreliable. The number of pairs that complete a turn within a training length $S$ follows from the formula:

$$
\text{number of pairs} = \tfrac{d}{2} \cdot \frac{\ln(S / 2\pi)}{\ln \Theta} , \quad \text{rounded up.}
$$

**In the running example** a head has 128 entries, or 64 pairs, and the base is 500,000. The longest texts in the main part of the training had 8,192 tokens [Grattafiori et al. 2024, Section 3.4 Training Recipe, ‘3.4.1 Initial Pre-Training’]. This length is stated for the largest model of the family. We assume the same for ours, since the report says of Llama 3 in general that its context was extended from 8K to 128K tokens in the final stage of pretraining [Grattafiori et al. 2024, Section 4.3 Capabilities, ‘4.3.4 Long Context’]. The calculation describes the model before this stage and has three steps. The length divided by 2π is 1,304. The logarithm of 1,304 divided by that of 500,000 is 0.547. Multiplied by 64, this gives 35 pairs. The other 29 do not complete a turn at this length, and the slowest covers only 0.3% of one. After the final stage with 128,000 tokens the same formula gives 49 pairs.

> **Calculation.** Pairs that complete a turn in the running example: 8,192 ÷ 2π = 1,304; ln(1,304) ÷ ln(500,000) = 7.17 ÷ 13.12 = 0.547; 64 × 0.547 = 34.98, so the pairs 0 to 34 complete a turn; Slowest pair: 2π × 500,000^(63/64) = 2.56 million tokens, of which 8,192 are 0.3%

> **Calculation.** Pairs that complete a turn after the final stage of the training: 128,000 tokens, base 500,000: 64 × 0.756 = 48.4, so 49 pairs

Figure 5 shows all 64 pairs. If the model had been trained only up to 8,192 tokens, then in a text of 32,768 tokens the 29 slow pairs would reach angles up to four times as large as any they had met.

**Figure 5.** Of the 64 pairs, 35 complete a turn within 8,192 tokens, the length assumed for the main part of the training. In a model trained only up to this length, the other 29 meet new angles as soon as the text is longer. *Try:* change the base to 10,000, where 50 pairs complete a turn. *Simplified:* the figure shows only which angles occur. How well a model uses them depends on its training as well. The final stage of training with 128,000 tokens is not shown.

With a base of 10,000, more pairs complete a turn, namely 50. A larger base alone is therefore no remedy, because at the same training length it leaves more pairs incomplete. It becomes useful when the model is also trained on longer texts.

> **Calculation.** The same count for other lengths and bases: 32,768 tokens, base 500,000: 64 × 0.652 = 41.7, so 42 pairs; 8,192 tokens, base 10,000: 64 × 0.779 = 49.8, so 50 pairs

**To remember.** Count the pairs that complete a turn within the training length: half the head dimension, times ln(length/2π), divided by ln(base). All others meet new angles in a text that is longer than those of the training.

### Longer contexts

A model is often expected to read texts that are much longer than most of its training data, because training entirely on long texts would be expensive. Methods for extending the context solve this in two steps. They slow the rotation down, so that the angles in the long text stay within the range that is known, and they then train the model briefly on longer texts.

The simplest method, *position interpolation*, divides all angles by the same factor. If the text becomes four times as long, every pair rotates at a quarter of its speed. No pair meets a new angle, but the fast pairs suffer: neighbouring tokens, which they distinguished well, now differ by only a quarter of the former angle and become harder to tell apart [Shang et al. 2025, Section 2.3 Review of Prior RoPE Rescaling Approaches].

*YaRN* treats the pairs differently. It leaves the fast pairs unchanged, slows the slow ones by the full factor, and changes gradually between them [Shang et al. 2025, Section 2.3 Review of Prior RoPE Rescaling Approaches]. This follows from the previous subsection: only the pairs that did not complete a turn need to be changed.

The rotation is only one part of the problem. A model also has to learn to use distant information, which requires suitable data, and it has to afford the KV cache of a long text. Lecture 6.1 treats the data and the training, and Lecture 3.2 the cost.

**To remember.** To extend the context, slow down the pairs that never completed a turn and leave the fast ones unchanged. Then train on longer texts.

### Layers without rotation

If the slow pairs cause the difficulty, one can also ask whether the rotation is needed in every layer. A language model is not entirely without order even if it is left out. Each token attends only to those before it, so the first token sees one token and the hundredth sees one hundred. From this a model can in principle reconstruct the positions [Gelberg et al. 2025, Section 3 Explicit positional embeddings are beneficial for training]. In the experiments of Gelberg and co-authors, models trained entirely without rotation learned more slowly and remained worse [Gelberg et al. 2025, Section 3 Explicit positional embeddings are beneficial for training].

Some large models therefore combine two kinds of layers. In Beam, five of six layers attend only to the last 512 tokens and use the rotation, and every sixth attends to the whole text without it [Team et al. 2026c, Section 2.1 Recipe, ‘Attention’]. The local layers never meet a distance beyond 512, and the global ones have no angles that could be new.

The choice can have effects that appear late. The Qwen team compared both variants in one of its models. During pretraining there was little difference, but after post-training the variant without rotation failed much more often to end its answers [Qiu et al. 2026c, Section 2.1 Attention, ‘GDN Parameterization’]. The team retained the rotation.

**To remember.** Local layers with rotation and global layers without it avoid unknown angles. Test such a change up to the end of post-training, because its faults can appear late.

Methods for longer contexts compared

The table compares methods for extending Llama 3 8B from 8,192 to 128,000 tokens. The numbers are average scores on RULER, a benchmark in which a model has to find and combine information in long synthetic texts. All methods received the same further training [Shang et al. 2025, Section 4.1 Setup], and the scores at 128,000 tokens are quoted [Shang et al. 2025, Table 2].

| Method            | Which pairs are slowed                               | Score at 128,000 tokens |
|:------------------|:-----------------------------------------------------|------------------------:|
| YaRN              | slow ones fully, fast ones not                       |                    49.4 |
| Larger base (NTK) | all except the first, the slow ones more             |                    73.2 |
| LongRoPE          | by a search                                          |                    73.4 |
| LongRoPE2         | by a search among the pairs above the measured limit |                    82.0 |

The authors of the table developed the last two methods. The models were evaluated without post-training [Shang et al. 2025, Section 4.2 Main Results], and the low score of YaRN holds for this setting. Several large models use YaRN successfully together with training on long texts. Olmo 3 tested it against two others and found YaRN best if it was applied only to the layers that attend to the whole text [Olmo Team 2025 (Olmo 3), Section 3.6 Stage 3: Long-context Extension, ‘RoPE extension’].

LongRoPE2 rests on a measured limit. The formula gives an upper estimate of what a model has learned. For Llama 3 8B, whose heads have the same dimension, a search based on measurements found about 30 usable pairs instead of 35 [Shang et al. 2025, Section 3.2 RoPE Rescaling Factor Search]. The authors attribute the difference to pairs that complete a turn only just or rarely, and are therefore insufficiently trained.

The base can also be raised during training. This slows all pairs except the first. Qwen3 raised it from 10,000 to 1,000,000 before its training on long texts, and used YaRN together with a second method, Dual Chunk Attention, for a further factor of four at inference [Yang et al. 2025a, Section 3.2 Pre-training Stage].

An older alternative uses no rotation. *ALiBi* subtracts from each score a penalty proportional to the distance [Press et al. 2021, Abstract]. Models with it handle longer texts than they were trained on without a loss in quality, but they do so mainly because they favour near tokens [Press et al. 2021, Section 3 Attention with Linear Biases (ALiBi)] and do not benefit from the additional context [Press et al. 2021, B.2 Extrapolation reduces the early token curse].

**To remember.** The ranking of these methods depends on the further training. Compare them with the data and length of your own model.

Positions in pictures and video

A picture has two directions and a video three, so a single position does not describe where a part of it lies. The usual solution divides the pairs into three groups, which rotate with the time, the height, and the width of a token. For text all three numbers are equal, which gives the ordinary rotation [Bai et al. 2025a, Section 2.1 Model Architecture, ‘2.1.3 Multimodal Rotary Position Embedding Aligned to Ab…]. Within a picture, the time is constant, and height and width vary [Bai et al. 2025a, Section 2.1 Model Architecture, ‘2.1.3 Multimodal Rotary Position Embedding Aligned to Ab…].

The division has to take the speeds into account. If the first third of the pairs belongs to the time, this direction receives only fast rotations and another only slow ones. Qwen3-VL therefore distributes all three directions over all speeds [Bai et al. 2025b, Section 2.1 Interleaved MRoPE], because the older order had been found to impair the understanding of long videos [Bai et al. 2025b, Section 2.1 Interleaved MRoPE]. Lecture 3.5 treats models for pictures and video.

**To remember.** Each direction of a picture or video needs both fast and slow pairs.

#### Removing the rotation after training (research level)

Gelberg and co-authors propose to use the rotation for training and to remove it afterwards. Their method, *DroPE*, removes the position encoding and then trains the model briefly at its original length [Gelberg et al. 2025, Section 5 DroPE: Dropping positional embeddings after pretraining]. The argument is that the rotation helps a model to learn quickly but later prevents the transfer to longer texts.

The results are strongest for the retrieval of single facts by small models. In a model with 360 million parameters, at eight times the training length, DroPE found 52% of the hidden facts and YaRN 12% [Gelberg et al. 2025, Table 10]. On a broader benchmark with long documents the difference was small, 13.8 against 13.1 [Gelberg et al. 2025, Table 7]. DroPE was also evaluated with a factor for the scores that had been fitted at the target length [Gelberg et al. 2025, C.2 Evaluation, ‘Long-context evaluations’]. No large model that uses the method is known to us.

It depends on the implicit order that comes from attending only to earlier tokens. In a model that attends in both directions, with a form of attention designed to restore the order, accuracy on texts longer than those of training was 0.31 without the rotation and 0.68 with it [Hallee and Gleghorn 2026, Masked language modeling on natural language]. The authors conclude that the method does not reliably transfer to such models [Hallee and Gleghorn 2026, DroPE does not reliably extend context for masked language modeling].

**To remember.** An improvement in retrieving single facts does not show that a model uses a long text better. Test both.

## 5. Signs of instability

**In short.** An unstable run shows itself either as a sudden spike in the loss or as a slow divergence. Both often begin elsewhere: a quantity inside a layer grows while the loss still falls. It is therefore useful to record a few such quantities for each layer from the first step. A quantity that changes early is not necessarily the cause. The cause is found by continuing from a checkpoint before the rise with one change at a time.

In a real run neither the design nor the settings are perfect, and the team has to decide from measurements whether something is going wrong. How a spike is handled during a running job is the subject of Lecture 1.5 §7.

### Loss spikes and slow divergence

Two patterns can be distinguished. A loss spike is a sudden rise of the loss within a few steps, after which the loss often returns to its former course. In a slow divergence the loss first stops falling and then rises over many steps, and it does not recover without intervention.

They tend to have different causes. A slow divergence points to a quantity that grows steadily, such as the attention scores in §2 or the output scores. A spike can be produced by particular batches in combination with a model that has become sensitive. The OLMo 2 team found many long repeated sequences [OLMo et al. 2024, Section 3.1 Repeated n-Grams] in such batches. When PaLM encountered spikes, the team restarted from a checkpoint about 100 steps earlier and skipped 200 to 500 batches [Chowdhery et al. 2022, Section 5.1 Training Instability]. The authors do not regard the data as faulty, because the same batches did no harm in another state of the model. They conclude that spikes occur only through the combination of specific batches with a particular state of the parameters [Chowdhery et al. 2022, Section 5.1 Training Instability]. Skipping the data removes the occasion, but not the sensitivity. DeepSeek-V4 also reports that going back to a checkpoint does not prevent the spikes from recurring [DeepSeek-AI et al. 2026a, Section 4.2 Pre-Training Setups, ‘4.2.3 Mitigating Training Instability’].

**To remember.** A spike can require both particular batches and a sensitive state of the model. Skipping the batches treats only the first, so look for the quantity that made the model sensitive.

### A large run that diverged twice

Of the reports cited here, that of Nemotron 3 Ultra, a mixture of experts, describes a failing run in most detail. The run diverged twice (NVIDIA et al. 2026b).

**The first divergence**, after about 8 trillion tokens, was attributed to a number format. To increase the throughput, the team had changed the format in which the gradient of the output layer was accumulated from FP32 to BF16 [NVIDIA et al. 2026b, Section 2.7 Model Stability, ‘Divergence 1: Local Gradient Accumulation Precision for Out…]. An additional loss with a small weight, which trains the model to predict further tokens ahead, contributes small numbers to this gradient. In BF16 they were rounded away. This is the same loss of digits as in §1, here in the gradient and not in the stream. The additional loss began to diverge before the main loss did. The team returned to an earlier checkpoint and to FP32, and the run was stable again.

**The second divergence**, after about 16 trillion tokens, was never explained. The team examined the internal values. The size of the residual stream differed by four orders of magnitude between layers, compared with three in the smaller model Super of the same family. In Super the size in the early layers became stable, whereas in Ultra it began to rise again at about 7.5 trillion tokens, with large spikes at 11 trillion [NVIDIA et al. 2026b, Section 2.7 Model Stability, ‘2. Imbalanced Residual Stream Activation Norms’]. The rise began trillions of tokens before the second divergence, but also shortly before the first one, so it cannot be assigned to the second alone. The team found no definite cause [NVIDIA et al. 2026b, Section 2.7 Model Stability, ‘Divergence 2: Undetermined’]. In tests from the checkpoint at 15 trillion tokens, an earlier reduction of the learning rate avoided the divergence. The team therefore went back to this point, began to lower the learning rate immediately [NVIDIA et al. 2026b, Section 2.7 Model Stability, ‘Divergence 2: Undetermined’], and ended the run at 20 trillion tokens [NVIDIA et al. 2026b, Section 2.7 Model Stability, ‘Divergence 2: Undetermined’].

The case shows what recording can and cannot achieve. The values had changed long before the loss did, although the team examined them only after the divergence. They did not show which of the many possible changes would have prevented the failure.

**To remember.** In this run, internal values changed trillions of tokens before the loss did. Such a sign can give time to react, but it does not identify the cause, and a single run does not show how often it is a false alarm.

### Quantities to record

The following table is our own selection and covers the mechanisms of this lecture. The quantities should be recorded for each layer, because a sum over the model hides the one layer in which something grows, and from the first step, so that a later value can be compared with a normal one.

| Quantity                                        | What a steady growth indicates                          | Section        |
|:------------------------------------------------|:--------------------------------------------------------|:---------------|
| Size of the residual stream (RMS and maximum)   | additions without a limit, risk of overflow or rounding | §1             |
| Largest attention score, entropy of the weights | attention concentrates on one token                     | §2             |
| Mean of the output scores or log Z              | the level of the output drifts                          | §2             |
| Size of the gradient                            | a sensitive state, or an effect of the schedule         | below          |
| Size of the update relative to the weights      | the learning rate is too high for this layer            | Lecture 3.6 §3 |
| Load of the busiest expert                      | the choice of experts becomes uneven                    | Lecture 3.3 §3 |

The first two rows are the most direct, because a limit can be named for them. For the stream it is the range of the number format. For the attention scores we have measurements: in a network with 10 million parameters, whose scores were set to chosen sizes, the loss deteriorated at scores of about 1,000 [Wortsman et al. 2023, Section 3.3 Predicting attention logit growth instability from scaling behavior of model…], and in the training runs of the same study, at different sizes and learning rates, all those above 10,000 diverged [Wortsman et al. 2023, Section 3.3 Predicting attention logit growth instability from scaling behavior of model…]. In a mixture of experts of Moonshot with 53 billion parameters, trained with the optimiser Muon, the scores quickly exceeded 1,000 [Kimi Team 2025 (Kimi K2), Section 2.1 MuonClip: Stable Training with Weight Clipping, ‘MuonClip: The New Optimizer’], a level at which the team usually sees loss spikes and occasionally divergence [Kimi Team 2025 (Kimi K2), Section 2.1 MuonClip: Stable Training with Weight Clipping, ‘MuonClip: The New Optimizer’]. For the remaining rows no general limits are known, and only the comparison with a stable run helps.

Recording is not free of cost. The size of the stream is easy to obtain. Attention scores, by contrast, exist only inside fast kernels that do not return them, so they are difficult to obtain without changing the kernel or computing them again [Huang et al. 2026a, Section 1 Introduction]. It is sufficient to do this every few hundred steps on a small batch.

A growing gradient has to be interpreted with care. It can announce a divergence, but it can also be a consequence of a falling learning rate, without any divergence, as the folded box below explains.

**To remember.** Record the size of the stream and the largest attention score for each layer from the first step. For these two, a level can be named at which problems have been observed.

### From an observation to a test

A sign suggests a cause but does not prove it, since several quantities often grow together. The reliable method is to go back to a checkpoint from before the rise and to continue with a single change. If the rise does not return, and does return without the change, the change acts on the cause or on something close to it.

| Observation                                                   | Plausible cause                                                | Test from an earlier checkpoint                                |
|:--------------------------------------------------------------|:---------------------------------------------------------------|:---------------------------------------------------------------|
| The stream grows in some layers                               | additions without a limit                                      | lower the learning rate, and in a new run normalise the output |
| The largest score rises, the entropy falls                    | growing query and key weights                                  | limit the scores (QK-Clip), and in a new run QK normalisation  |
| The loss spikes, all sizes are normal before                  | particular batches, possibly in a sensitive state of the model | skip the batches, then repeat them in another state            |
| One part of the loss diverges first                           | loss of digits, or an error in this part                       | compute this part in FP32                                      |
| The gradient rises while the learning rate falls, loss normal | the schedule                                                   | none, continue to observe                                      |

The table is our own summary. Two rules make such tests conclusive: change only one thing, and repeat the unchanged run as well, because a divergence that depends on particular data may not return at all.

A normalisation is difficult to test from a checkpoint, because the trained weights are adapted to the model without it and first have to adjust. Such a change is better tested in a new and smaller run.

**To remember.** Go back to before the rise, change one thing, and run the unchanged version as well. Only the difference between the two is evidence for a cause.

A gradient that grows at the end of training

In many runs the size of the gradient increases slowly while the learning rate falls. Defazio gives an explanation for layers that are followed by a normalisation. For such a layer the size of the weights has no influence on the result, and the gradient is orthogonal to the weights [Defazio 2025, Section 3 The Induced Weight Dynamics of Normalized Layers]. Each update therefore lengthens the weights, and weight decay shortens them. When the learning rate falls, this balance shifts towards shorter weights. The same relative change of a shorter vector corresponds to a larger gradient, so the gradient grows although the run does not diverge. In transformers the normalisation does not directly follow each layer, as the theory assumes [Defazio 2025, Section 6 Experimental Validation].

In the author’s experiment, a weight decay adapted to the learning rate lowered the loss and largely removed the rise [Defazio 2025, Section 6 Experimental Validation]. The theory covers only one component of the behaviour of the gradient [Defazio 2025, Conclusion].

**To remember.** If the gradient rises while the learning rate falls and the loss is normal, consider the schedule before suspecting an instability.

Updates that become too small

An optimiser such as Adam divides the gradient by its recent size and adds a small constant $\epsilon$ to the denominator, usually $10^{-8}$, to avoid a division by zero. In large models the entries of the gradient can become as small as this constant. The denominator is then dominated by it, and the updates become too small [Wortsman et al. 2023, Section 1 Introduction]. Learning slows down without any spike.

In a model with 4.8 billion parameters, trained at the very high learning rate of 0.3, reducing the constant to 10⁻¹⁵ improved the loss [Wortsman et al. 2023, Section 3.4 Searching for new instabilities via scaling trends of model characteristics]. DeepSeek-V4 uses 10⁻²⁰ [DeepSeek-AI et al. 2026a, Section 4.2 Pre-Training Setups, ‘DeepSeek-V4-Flash’].

**To remember.** Compare the typical entry of the gradient with the constant of the optimiser. If they are similar, test a smaller constant.

#### The shape of weights and updates (research level)

The quantities above measure size. Several studies of 2025 and 2026 propose the shape of a matrix as an earlier sign. Its *spectral norm* is the largest factor by which it can lengthen a vector. Its stable rank measures over how many directions its effect is spread. If the stable rank falls while the total size remains equal, the effect concentrates on few directions, and the spectral norm grows.

**In weights.** In runs that failed, Ren and co-authors observed that the stable rank of the weights fell rapidly while the directions of neighbouring layers became aligned [Ren et al. 2026, Abstract]. The amplification then multiplies over depth, as in §3. They regard this state as sufficient for a failure, but not necessary [Ren et al. 2026, Section 4.1 Part I: From Observations to Training Failure, ‘4.1.4 Summary: The Failure Pa…].

**In attention.** Low entropy alone does not prove a fault. Qi and co-authors distinguish a harmless form, in which each token attends to a different one, from a harmful form, in which the matrix of the attention weights also has a low rank [Qi et al. 2025a, Section 3.3 Rationale in Model Crash: Spectral Energy Concentration]. In a model that failed, the product of the query and key weights acted along a few directions only [Qi et al. 2025a, Section 3.3 Rationale in Model Crash: Spectral Energy Concentration].

**In updates.** Huang and co-authors argue that the weights react late, because the initial random values cover the change [Huang et al. 2026a, Section 2.1 FlashAttention: Fault Signals Masked by Raw Weights]. In an experiment with an artificially introduced fault, the stable rank of the update had fallen to 51% of the normal value at step 15,000, when that of the weights was still at 96% [Huang et al. 2026a, Section 4.2 Experiments on Low-Precision FA]. The loss rose only near step 19,000 [Huang et al. 2026a, Section 4.2 Experiments on Low-Precision FA].

All three rest on small models or on artificial faults, and none reports how often its sign appears in a run that remains healthy. Without this rate of false alarms, a sign cannot be used to stop a run automatically.

**To remember.** The shape of an update can change before the size of the weights does. Until false alarms have been measured, use it to direct attention, and not to stop a run.

## 6. Choosing a design

**In short.** A new model can start from a design whose main parts are shared by large models such as Beam and Trinity Large: a normalised input and output of each part, normalised queries and keys, a gated feed-forward network, and rotation for the position. Every further change should be tested at two or more sizes, with its own learning rate, and compared at equal time.

For a new model the parts have to be combined, and the evidence for the combination is thinner than for the single parts.

### A starting point

The table lists for each part a choice that is supported by at least one controlled comparison or by the use in several large models, and names the condition under which another choice is reasonable.

| Part                 | Starting point                | Reason                                 | When to deviate                                                                                     |
|:---------------------|:------------------------------|:---------------------------------------|:----------------------------------------------------------------------------------------------------|
| Residual connection  | one stream                    | simple, no additional memory           | several streams after a comparison at equal time                                                    |
| Normalisation        | input and output of each part | limits the stream, 0.002% more weights | input only, if a stable recipe already exists                                                       |
| Queries and keys     | normalised, gains learned     | upper bound for the scores             | other limits if the keys are compressed                                                             |
| Feed-forward network | gated, factors limited        | most weights, outliers possible        | no limit, if the activations stay small in 16 bits                                                  |
| Output               | small z-loss or weight decay  | fixes the level of the scores          | a cap on the scores, as in Beam [Team et al. 2026c, Section 2.1 Recipe, ‘2.1.1 Model Architecture’] |
| Position             | rotation with a large base    | used in most models of this lecture    | part of the layers without it for very long texts                                                   |

This is our recommendation. We found no study that tested exactly this combination, and the reports on large models usually state their design without a comparison.

**To remember.** Begin with limits that cost almost nothing: normalised outputs, queries, and keys. Add more elaborate parts one at a time, and test parts that may depend on each other also in combination, as OLMo 2 did (§1).

### Testing a change

Three faults make a comparison of designs misleading, and all of them occurred in this lecture.

**An unsuitable learning rate.** A design that tolerates a higher rate looks better at a high rate, and worse at a low one. The rate has to be tuned for each design (§1).

**An unsuitable unit.** Savings in operations can disappear in time or memory (§3). The comparison has to use the resource that is scarce.

**A size that is too small.** Hyper-connections were stable in a dense model with 7 billion parameters in one study and unstable in a mixture of experts with 27 billion in another. The two models differ in more than their size, but the smaller one gave no warning. At least two sizes are needed to see whether an effect grows or shrinks. Lecture 3.0 §6 explains why even this is not a proof for the large model.

**To remember.** Tune the learning rate for each design, compare at equal time, and test at two sizes, because an effect can grow or shrink with the size of the model.

## 7. Summary

**In short.** Around attention and the feed-forward network, a layer contains parts whose purpose is to limit a quantity that would otherwise grow: normalisations, gates, caps, and constraints. Each can be understood by asking what it limits.

A layer has two parts, attention and a feed-forward network. Each adds its result to the residual stream, because the addition leaves a path on which the gradient is not multiplied by any factor. This path makes deep models trainable, but it does not limit the size of the stream. In measured runs with a normalisation of the input only, the stream grew strongly during training, and a normalisation of the output prevented this at almost no cost.

Inside the parts, other quantities grow. Attention scores increase with the square of the weights, and normalised queries and keys limit them. The gated feed-forward network multiplies two factors, which several models cap. The level of the output scores is not determined by the loss and is held by a small penalty or by weight decay. If several residual streams are mixed, the product of the mixing matrices has to be limited as well.

The position enters through a rotation of queries and keys. The slow pairs do not complete a turn within the training length, and methods for longer contexts slow them down.

For a running model, the size of the stream and the largest attention score should be recorded for each layer from the beginning. In one large run such a quantity had changed long before the loss did. Only a test with a single change shows the cause.

**To remember.** For any new design of a layer, ask three questions: which quantity can grow, what limits it, and does the limit hold for the product over all layers?

## 8. Open questions

**In short.** It is not known which place of the normalisation is best at large scale, whether several residual streams are worth their cost there, or which internal sign predicts a failure reliably.

- **The best place of the normalisation at large scale.** The largest controlled comparison of dense models in our sources has 7 billion parameters (Zhuo et al. 2025), and large models use at least three different designs. A comparison would require a tuned learning rate for each.
- **The value of several streams in a mixture of experts.** The only independent comparison that we found used dense models. Whether the savings in time grow with the size of the model is not known.
- **A reliable early sign.** Many quantities changed before a failure, but none of our sources reports how often they also change in healthy runs.

**To remember.** Most open questions concern scale. Results from small models give a direction, and their size cannot be transferred.

## 9. Check yourself

**In short.** Six questions apply the main ideas to other cases.

1.  **Explain.** Why does a residual connection help the gradient, and why does a normalisation after the sum remove part of this advantage?
2.  **Estimate.** Llama 3 8B has a width of 4,096, a feed-forward width of 14,336, 32 heads, and 8 key-value heads. How many weights does one layer have in the feed-forward network and in attention, and what is the share of the first?
3.  **Estimate.** A model with 64 entries for each head and a base of 10,000 was trained on texts of up to 32,768 tokens. How many of its 32 pairs complete a turn? Which bound do normalised queries and keys with gains of 1 place on its attention scores?
4.  **Diagnose.** The weights that produce queries and keys have become three times as large since the start of a run without QK normalisation. By what factor have the scores grown, and what do you expect of the entropy of attention?
5.  **Diagnose.** In a run in BF16, the residual stream of the early layers has been rising for days, while the loss falls normally. What can go wrong, although BF16 cannot overflow here? What do you do?
6.  **Decide.** A colleague proposes a design with four residual streams that reaches the same loss with 19% fewer operations. The measurement was made at 6 billion parameters. What do you ask before adopting it for a model with 30 billion?

Answers

1.  The input is added unchanged, so the gradient passes through the addition with a factor of 1, whatever the part does. A normalisation after the sum stands in this path and rescales the gradient at every part, so that a product of many factors returns (§1).
2.  The feed-forward network has 3 × 4,096 × 14,336 = 176 million weights. Attention has 2 × 4,096 × 4,096 for queries and output and 2 × 4,096 × 1,024 for keys and values, together 42 million. The share of the feed-forward network is 81%, almost the same as in the 70B model (§2).
3.  32 × ln(32,768 ÷ 2π) ÷ ln(10,000) = 29.7, so 30 pairs complete a turn and 2 do not. The bound is √64 = 8 (§2 and §4).
4.  The scores depend on the square of the weights, so they are about nine times as large. The entropy falls, because the softmax concentrates on a few tokens. Record the largest score for each layer. If it approaches 1,000, limit it (§2 and §5).
5.  BF16 distinguishes only 2 to 3 decimal digits. If the entries of the stream are large, small additions of later layers are rounded away. Compare the size of the additions with that of the stream. Keep a checkpoint from before the rise, and test from it one change at a time, for example a stream in FP32 or a lower learning rate (§1 and §5).
6.  How much time and peak memory a step needs, because in the independent test the saving of 19% in operations became 7.5% in time, calculated with the overhead of a model with 30 billion parameters, whose peak memory grew by 38%. Further, whether the learning rate was tuned for both designs, whether the result holds at a second size, and what limits the product of the mixing matrices (§3 and §6).

**To remember.** If you can name for each part of a layer the quantity it limits, you can judge a design that this lecture does not mention.

## 10. Limits of the evidence

**In short.** Most controlled comparisons used models of at most 7 billion parameters, and most results come from the authors of the method. The reports on large models describe what was used, and rarely what was compared.

- **Small models.** The study on which §1 mainly rests used models of up to 3.2 billion parameters and 30 billion training tokens, about 9 tokens for each parameter of the largest. The results on attention scores come partly from small models at exaggerated learning rates.
- **Interested authors.** The comparisons of the newer normalisations, the gates, the designs with several streams, and the methods for longer contexts were published by their developers. The comparison in §3 by Abreu and co-authors is an exception for the three designs in its table, although these authors also study and recommend a simpler design.
- **Single failures.** The explosion of the mixing matrices and the two divergences of Nemotron 3 Ultra are single cases. They show that a mechanism exists, and not how frequent it is.
- **Random models in the figures.** The figures on the stream, the attention scores, and the mixing matrices use random and untrained weights. They show a mechanism and do not predict numbers for a trained model.

Where no source is given, the descriptions of a layer, of number formats, and of the way to test a cause are general knowledge or our own summary. The original papers on residual connections, rotary positions, and SwiGLU were not available to us, so their results are given as later papers report them.

**To remember.** Transfer the mechanisms of this lecture to other models, and measure the sizes of the effects again.

Table of evidence

The main measured results of the lecture are listed with their setting and source.

| Result                                                                                               | Setting                                                    | Source                                 |
|:-----------------------------------------------------------------------------------------------------|:-----------------------------------------------------------|:---------------------------------------|
| Normalised output: 0 of 5 runs diverged against 3 of 5                                               | 3.2B parameters, 30B tokens, five seeds                    | Kim et al. (Kim et al. 2025a)          |
| Average score 58.6 against 56.7                                                                      | the same, runs that finished                               | Kim et al. (Kim et al. 2025a)          |
| Equal perplexity with one and two normalisations                                                     | 1.3B parameters, 100B tokens, two of three learning rates  | Li et al. (Li et al. 2026b)            |
| Normalised output in place of the input, and normalised queries and keys: good results only together | OLMo 2 development runs, growth and spikes of the gradient | OLMo 2 (OLMo et al. 2024)              |
| All runs with scores above 10,000 diverged                                                           | small models, high learning rates                          | Wortsman et al. (Wortsman et al. 2023) |
| Gate: largest value 94 against 1,053                                                                 | mixture of experts, 15B parameters                         | Qiu et al. (Qiu et al. 2025b)          |
| Free mixing: amplification of up to 3,000, loss rises at step 12,000                                 | 27B parameters, one run                                    | DeepSeek (Xie et al. 2025a)            |
| Savings of 19% in operations and 7.5% in time                                                        | dense models, operations at 6B parameters, overhead at 30B | Abreu et al. (Abreu et al. 2026)       |
| About 30 usable pairs instead of 35                                                                  | Llama 3 8B                                                 | LongRoPE2 (Shang et al. 2025)          |
| No position encoding: more answers without an end                                                    | one model after post-training                              | Qwen (Qiu et al. 2026c)                |
| Two divergences, one unexplained                                                                     | one run of 20T tokens                                      | Nemotron 3 Ultra (NVIDIA et al. 2026b) |

## Further reading

- Kim et al., *Peri-LN* (2025): a comparison of the places of the normalisation, with measurements through training (Kim et al. 2025a).
- Wortsman et al., *Small-scale proxies for large-scale Transformer training instabilities* (2023): how to reproduce failures of large models in small ones (Wortsman et al. 2023).
- Xie et al., *mHC* (2025): the failure of free mixing matrices and its remedy (Xie et al. 2025a).
- Abreu et al. (2026): an independent comparison of residual designs at equal time (Abreu et al. 2026).
- Shang et al., *LongRoPE2* (2025): rotation, training length, and longer contexts (Shang et al. 2025).
- Nemotron 3 Ultra report (2026), §2.7: an open account of two divergences (NVIDIA et al. 2026b).

## References

- Abreu et al. 2026. Residual Stream Expansion in Practice: Costs, Trade-offs, and Embedding Skip Connections. https://arxiv.org/abs/2612.36000
- Anson and Aitchison 2025. Controlling changes to attention logits. https://arxiv.org/abs/2511.21377
- Bai et al. 2025a. Qwen2.5-VL Technical Report. https://arxiv.org/abs/2502.13923
- Bai et al. 2025b. Qwen3-VL Technical Report. https://arxiv.org/abs/2511.21631
- Cheng et al. 2026b. Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models. https://arxiv.org/abs/2601.07372
- Chowdhery et al. 2022. PaLM: Scaling Language Modeling with Pathways. https://arxiv.org/abs/2204.02311
- DeepSeek-AI et al. 2026a. DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence. https://arxiv.org/abs/2606.19348
- Defazio 2025. Why Gradients Rapidly Increase Near the End of Training. https://arxiv.org/abs/2506.02285
- Gelberg et al. 2025. Extending the Context of Pretrained LLMs by Dropping Their Positional Embeddings. https://arxiv.org/abs/2512.12167
- GLM-5.4 - Overview. GLM-5.4 - Overview. https://docs.z.ai/guides/llm/glm-5.4
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Hallee and Gleghorn 2026. Dual Triangle Attention: Effective Bidirectional Attention Without Positional Embeddings. https://arxiv.org/abs/2604.18603
- Huang et al. 2026a. Mechanism-Aligned Observability for Training Instability of Large Language Models. https://arxiv.org/abs/2606.28116
- ivoverhoeven.nl, mHC blog post. Manifold-Constrained Hyper-Connections. https://www.ivoverhoeven.nl/blog/mhc/
- Kim et al. 2025a. Peri-LN: Revisiting Normalization Layer in the Transformer Architecture. https://arxiv.org/abs/2502.02732
- Kimi Team 2025 (Kimi K2). Kimi K2: Open Agentic Intelligence. https://arxiv.org/abs/2507.20534
- Li et al. 2026b. SiameseNorm: Breaking the Barrier to Reconciling Pre/Post-Norm. https://arxiv.org/abs/2602.08064
- Li et al. 2026c. The Birkhoff Geometry of Manifold-Constrained Hyper-Connections: Two Channels, Vertex Viscosity, and Sinkhorn as a Retraction. https://arxiv.org/abs/2610.06653
- MiniMax et al. 2026. MiniMax-M4: Scaling Model Intelligence Under Compute Constraints. https://arxiv.org/abs/2612.11484
- NVIDIA et al. 2026b. Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning. https://arxiv.org/abs/2606.15007
- OLMo et al. 2024. 2 OLMo 2 Furious. https://arxiv.org/abs/2501.00656
- Olmo Team 2025 (Olmo 3). Olmo 3. https://arxiv.org/abs/2512.13961
- Press et al. 2021. Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation. https://arxiv.org/abs/2108.12409
- Qi et al. 2025a. Taming Transformer Without Using Learning Rate Warmup. https://arxiv.org/abs/2505.21910
- Qiu et al. 2025b. Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free. https://arxiv.org/abs/2505.06708
- Qiu et al. 2026c. On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability. https://arxiv.org/abs/2608.30320
- Reflection 2026, Beam 2.0 post. Pretraining Beam 2.0. https://reflection.ai/blog/pretraining-beam2
- Ren et al. 2026. MSign: An Optimizer Preventing Training Instability in Large Language Models via Stable Rank Restoration. https://arxiv.org/abs/2602.01734
- Schwethelm et al. 2026. How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models. https://arxiv.org/abs/2604.21106
- Shang et al. 2025. LongRoPE2: Near-Lossless LLM Context Window Scaling. https://arxiv.org/abs/2502.20082
- Singh et al. 2026. Arcee Trinity Large Technical Report. https://arxiv.org/abs/2602.17004
- Team et al. 2026b. Kimi K3: Open Frontier Intelligence. https://arxiv.org/abs/2607.24653
- Team et al. 2026c. Beam Model Technical Report. https://arxiv.org/abs/2611.26358
- Team et al. 2026e. Attention Residuals. https://arxiv.org/abs/2603.15031
- Touvron et al. 2023. LLaMA: Open and Efficient Foundation Language Models. https://arxiv.org/abs/2302.13971
- Wang et al. 2026d. SpanNorm: Reconciling Training Stability and Performance in Deep Transformers. https://arxiv.org/abs/2601.22580
- Wortsman et al. 2023. Small-scale proxies for large-scale Transformer training instabilities. https://arxiv.org/abs/2309.14322
- Xie et al. 2025a. mHC: Manifold-Constrained Hyper-Connections. https://arxiv.org/abs/2512.24880
- Yang et al. 2025a. Qwen3 Technical Report. https://arxiv.org/abs/2505.09388
- Zhu et al. 2024a. Hyper-Connections. https://arxiv.org/abs/2409.19606
- Zhuo et al. 2025. HybridNorm: Towards Stable and Efficient Transformer Training via Hybrid Normalization. https://arxiv.org/abs/2503.04598
