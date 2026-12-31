# Linear attention and its update rules

Source: https://xserban.github.io/folia/linear-attention/posts/la-primitives/ · Version 0.31 (2026-12-27) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [MHLA, 2026, Section 5.3 Video Generation], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how attention can be replaced by a memory of fixed size, what this memory loses, and how newer rules write into it. The lecture assumes that you know transformers, and it explains recurrent models where they are needed. Vectors are columns, and all formulas are for one attention head.*

## Introduction

A Vision Transformer cuts an image into small square patches and turns each patch into a vector, called a token. Its layers have two tasks. One is to process each token on its own. The other is to pass information between tokens, so that a patch can take the rest of the image into account. The layer that does the second is the token mixer, and in a standard transformer it is softmax attention.

Softmax attention compares every token with every other token, so its cost grows with the square of the number of tokens. This is acceptable for a small photograph and becomes prohibitive for large images, video, and volumes. *Linear attention* avoids the comparison. All tokens are first written into a memory of fixed size, a small table of numbers, and each token then reads from this memory. The cost grows only in proportion to the number of tokens. In exchange, the content of the entire image has to fit into the table, and something is lost.

This lecture asks what exactly is lost, and how much of it can be recovered by a better rule for writing into the memory. Several such *update rules* have been proposed, among them those of Mamba-2, DeltaNet, and Kimi Delta Attention. Their papers use different notations, but the rules differ in only three respects: how the memory fades, what is erased from it, and what is written into it.

**Running example.** Two inputs are used throughout. *The house picture* is a synthetic image of 64 × 64 pixels, which gives 64 patches. It is small enough to draw, and it shows how each mechanism works. *The large image* has 1024 × 1024 pixels and one token for every 4 × 4 pixels, 65,536 tokens in total. It is used for all costs, always for one attention head of size 64 in one layer.

**Outline.** The background section reviews attention and the softmax. §1 to §3 explain the cost of softmax attention and how linear attention avoids it. §4 and §5 describe the memory and its limits. §6 introduces the three operations, and §7 to §9 build the update rules from them. §10 reports what has been measured, almost all of it on text. The Research level adds §11, on training with these rules. How an image should be read by such a memory, and how focused its attention is, are the subjects of Lecture 2.

**To remember.** Linear attention replaces the comparison of all pairs of tokens with a memory of fixed size. This lowers the cost, and it limits what can be recalled.

## Background: attention and the softmax

**In short.** Attention gives each patch a weighted average of information from all patches, with larger weights for more relevant ones. Relevance is a score for each pair of patches. The softmax turns the scores of one patch into weights that are positive, add up to one, and strongly favour the highest scores.

Linear attention changes one component of attention, the softmax. What the softmax contributes determines what is lost when it is replaced. Readers who know the subject can proceed to §1.

A patch of sky should gather information mostly from other sky, and a patch on the edge of the roof from the roof and the wall below it. Attention implements this with three vectors for each token, all computed from the token by learned linear maps. The *query* describes what the token is looking for, the *key* what it offers to others, and the *value* the information it passes on.

The relevance of token $s$ to token $t$ is a *score*, the dot product of the query $\bm{q}_t$ with the key $\bm{k}_s$. The output for token $t$ is an average of all values $\bm{v}_s$, with weights $w_{ts}$ derived from the scores:

$$
\bm{o}_t = \sum_{s=1}^{N} w_{ts}\, \bm{v}_s , \qquad \text{score}_{ts} = \frac{\bm{q}_t^\top \bm{k}_s}{\sqrt{d_k}} .
$$

Here $N$ is the number of tokens and $d_k$ the number of entries of a query or key. The division by $\sqrt{d_k}$ keeps the scores in a moderate range.

Scores can be negative, and they do not add up to one, so they cannot serve as weights directly. The softmax takes the exponential of each score and divides by the sum over all scores of the same query:

$$
w_{ts} = \frac{\exp(\text{score}_{ts})}{\sum_{j=1}^{N} \exp(\text{score}_{tj})} .
$$

The weights are then positive and add up to one. The exponential also enlarges differences. Three scores of 2, 1, and 0 become weights of 0.67, 0.24, and 0.09. If the scores are doubled to 4, 2, and 0, the weights become 0.87, 0.12, and 0.02. If they are halved, the weights become 0.51, 0.31, and 0.19. A token can therefore concentrate on a few others when its scores are far apart, or average over many when they are close. Dividing all scores by a constant, the *temperature*, sets this focus, as Figure 1 shows on the house picture.

**Figure 1.** The softmax decides how far attention spreads. One patch of the house picture is the query, and the less weight another patch receives, the more it is veiled. *Try:* select the sun, then raise the temperature until its attention spreads over more than half of the picture, and lower it until only a few similar patches remain. *Simplified:* the scores come from the colour and position of each patch. A trained model computes queries and keys instead.

**To remember.** The weights depend only on the differences between scores. A token can focus on a few others only if their scores are well above the rest, or if the temperature is low.

## 1. Token counts in vision

**In short.** The number of tokens is the number of patches. An ordinary photograph for classification has about two hundred. Large images with fine detail, video, and volumes have thousands to tens of thousands. Because the cost of attention grows with the square of this number, it hardly matters for the first and dominates for the others.

Whether the cost of attention is a problem depends mainly on one number, the count of tokens. For an image this is the number of patches along the height times the number along the width. If the side of a patch, or the stride between patches, is halved, the count grows by a factor of four. A third axis, time or depth, multiplies it again.

| Input                                | Patch or stride |                                            Tokens |
|:-------------------------------------|:----------------|--------------------------------------------------:|
| Photograph, 224 × 224 pixels         | 16              |                                     14 × 14 = 196 |
| Image, 1024 × 1024 pixels            | 16              |                                   64 × 64 = 4,096 |
| Volume, 128 × 128 × 128 voxels       | 8               |                              16 × 16 × 16 = 4,096 |
| Video, 81 frames of 480 × 800 pixels | as in the paper | 31,500 [MHLA, 2026, Section 5.3 Video Generation] |
| The large image, 1024 × 1024 pixels  | 4               |                                256 × 256 = 65,536 |

The first row is the usual setting for classification. The other rows are typical of tasks that need more detail or more context. Segmentation assigns a class to every pixel, and its models are often run on large inputs. One study of backbones, MILA, counts its operations for this task at 512 × 2048 pixels [Han et al. 2024, Table 5]. Dense features, one vector for every small region, require a small stride. The video row comes from experiments on video generation, whose authors describe softmax attention as too slow in this regime [MHLA, 2026, Section 5.3 Video Generation].

A linear mixer is not the only remedy. Larger patches or crops reduce the number of tokens, at the price of detail or context. Local windows, as in the Swin Transformer (Liu et al. 2021), restrict each token to its neighbourhood. FlashAttention computes the same softmax attention without storing all scores (Dao et al. 2022). This lecture is about the remaining option: a different mixer that still connects every token with every other.

**To remember.** Count the tokens before choosing a mixer. At about 200 tokens the cost of attention is rarely the problem, whereas at tens of thousands it usually is.

## 2. The cost of softmax attention

**In short.** Each patch is scored against every patch, so $N$ patches need $N$ times $N$ scores. The cause is the exponential in the softmax. It is applied to each pair separately and cannot be split into one part for each patch of the pair. The later division by the sum of the scores is not the cause.

Softmax attention computes one score for every pair of tokens. To avoid the scores, one has to know which step makes them necessary, because only that step has to change.

The house picture has 64 patches, so attention computes 64 × 64 = 4,096 scores. The large image has 65,536 tokens and needs about 4.3 billion scores, for one head in one layer. If each score is stored with two bytes, the table occupies 8.6 GB. Doubling the side of an image multiplies the tokens by four and the scores by sixteen.

> **Calculation.** Size of the score table: 65,536 × 65,536 = 4.3×10⁹ scores; At 2 bytes per score: 8.6 GB

Let the rows of the matrices $\mathbf{Q}$, $\mathbf{K}$, and $\mathbf{V}$ be the queries, keys, and values of all tokens. Softmax attention is then

$$
\mathbf{O} = \operatorname{softmax}\!\big(\mathbf{Q}\mathbf{K}^\top / \sqrt{d_k}\big)\, \mathbf{V} .
$$

The product $\mathbf{Q}\mathbf{K}^\top$ is the table of scores, with $N$ rows and $N$ columns, and the softmax is applied to each row. Two steps could be responsible for the table, the exponential and the division by the sum.

The exponential is responsible. It is applied to the score of one query and one key, $\exp(\bm{q}_t^\top\bm{k}_s)$. This number cannot be written exactly as a product of a finite vector that depends only on the query and one that depends only on the key. The required vectors would have infinitely many entries [Katharopoulos et al. 2020, Section 3.2 Linearized Attention, ‘3.2.1 Feature Maps and Computational Cost’]. The keys can therefore not be combined with the values before the query is known, and every query has to be compared with every key.

The division is not responsible. It only needs one sum for each query, and §3 describes a form of attention that has such a sum and no table.

FlashAttention changes none of this. It processes the table in blocks and does not store it, so the 8.6 GB are avoided, but all 4.3 billion scores are still computed.

**To remember.** When a method promises cheaper attention between all tokens, ask whether it gives up the exponential or only avoids storing the scores. In the second case, twice the side length of an image still requires 16 times as many scores.

## 3. Linear attention

**In short.** If the exponential is replaced by a similarity that splits into a part for the query and a part for the key, all keys and values can be summarised first, in one small table. Every patch then reads this table. For the large image this takes about a thousand times fewer operations than softmax attention, whereas for a small photograph the difference is only about threefold.

Linear attention replaces the exponential by a similarity that can be split. The same three matrices are then multiplied in another order, and the table of scores is never formed. How much this saves depends on the number of tokens and on the head size, and local windows can save as much.

### Another order of the products

Consider first the plain product $\mathbf{Q}\mathbf{K}^\top\mathbf{V}$, without a softmax. Matrix multiplication is associative, so it can be computed in two orders:

$$
\big(\mathbf{Q}\mathbf{K}^\top\big)\,\mathbf{V} \;=\; \mathbf{Q}\,\big(\mathbf{K}^\top\mathbf{V}\big) .
$$

On the left, all queries first meet all keys, and the intermediate result has $N \times N$ entries. On the right, keys and values are combined first, and the intermediate result has only $d_k \times d_v$ entries, where $d_v$ is the size of a value. It is a summary of all tokens, and its size does not depend on their number. The result is the same. For the house picture with a head size of 16, the first order needs a table of 4,096 numbers and the second a summary of 256. Figure 2 draws both to scale.

> **Calculation.** The house picture with head size 16: Score table: 64 × 64 = 4,096 numbers; Summary: 16 × 16 = 256 numbers; 4,096 ÷ 256 = 16

**Figure 2.** The order of the products decides the size of the intermediate result. All matrices are drawn to scale, for a head size of 16. The opening state shows the 64 tokens of the house picture, where the table of scores is 16 times larger than the summary. *Try:* set 16 tokens, where the two are equal, and then 256 tokens, where the table is 256 times larger. *Simplified:* the feature map and the normalisation are left out.

With the softmax between $\mathbf{Q}\mathbf{K}^\top$ and $\mathbf{V}$, only the first order is possible. Linear attention therefore replaces $\exp(\bm{q}^\top\bm{k})$ by $\phi(\bm{q})^\top\phi(\bm{k})$. The feature map $\phi$ is applied to queries and keys separately and turns each into another vector, in the simplest case of the same size. The weights are divided by their sum as before:

$$
\begin{aligned}
\bm{o}_t
&= \frac{\sum_s \phi(\bm{q}_t)^\top\phi(\bm{k}_s)\,\bm{v}_s}{\sum_s \phi(\bm{q}_t)^\top\phi(\bm{k}_s)} \\[4pt]
&= \frac{\Big(\sum_s \bm{v}_s\, \phi(\bm{k}_s)^\top\Big)\, \phi(\bm{q}_t)}{\Big(\sum_s \phi(\bm{k}_s)\Big)^{\!\top} \phi(\bm{q}_t)} .
\end{aligned}
$$

Both brackets in the second line are sums over all tokens and do not contain the query. They are computed one time and serve all queries [Katharopoulos et al. 2020, Section 3.2 Linearized Attention]. This reuse is the central idea of linear attention.

The paper that introduced this form uses $\phi(x) = \operatorname{elu}(x) + 1$, applied to each entry. This function is always positive, so all weights are positive too. It is a different model and not an approximation of softmax attention. The weights no longer grow exponentially with the score, which makes it harder for a token to focus on a few others. Lecture 2 §6 examines this effect on images. There are also feature maps built to approximate the exponential [Dao and Gu 2024, Section 4.1 The Attention Framework, ‘4.1.3 Kernel Attention’], as in the Performer, but the methods of this lecture do not use them.

**To remember.** To see whether a form of attention can have linear cost, check whether its similarity splits into a function of the query times a function of the key. Only then can keys and values be summarised before any query arrives.

### Operations for the large image

The number of operations can be counted from the sizes of the matrices. The product of an $a \times b$ and a $b \times c$ matrix takes about $2abc$ FLOPs, half of them multiplications and half additions. We take $d_k = d_v = d$.

- Softmax attention forms $\mathbf{Q}\mathbf{K}^\top$ and multiplies the result by $\mathbf{V}$, with $2N^2d$ operations each, $4N^2d$ in total.
- Linear attention forms $\mathbf{K}^\top\mathbf{V}$ and multiplies $\mathbf{Q}$ by the result, with $2Nd^2$ operations each, $4Nd^2$ in total.

The ratio of the two is $N/d$. This is the main calculation of the first half of the lecture, here for the large image.

**Running example.** The large image has $N = 65{,}536$ tokens, and the head size is $d = 64$. Softmax attention takes $4 \times 65{,}536^2 \times 64$, about 1.1 × 10¹² operations. Linear attention takes $4 \times 65{,}536 \times 64^2$, about 1.1 × 10⁹. The ratio is 65,536 ÷ 64 = 1,024.

> **Calculation.** Operations for the large image, one head in one layer: Softmax attention: 4 × 65,536² × 64 = 1.10×10¹²; Linear attention: 4 × 65,536 × 64² = 1.07×10⁹; Ratio: 65,536 ÷ 64 = 1,024

For the photograph with 196 tokens the same ratio is only about 3, and for 4,096 tokens it is 64. Figure 3 shows the two costs side by side.

**Figure 3.** The gap between the two costs grows with the number of tokens. The vertical distance between the lines is the ratio $N/d$. For the large image it is 1,024, and the lines meet where $N$ equals the head size, 64. Both axes are logarithmic. *Try:* choose the photograph, where the ratio is about 3. *Simplified:* only the operations of one head in one layer are counted. Running time also depends on data transfer and on how well the operations suit the GPU.

These are counts of operations. A ratio of 3 need not appear in a measured time, because implementations of softmax attention are highly optimised. The projections and the MLP of a layer also cost the same for both mixers, so the ratio for an entire model is smaller. In one vision model whose first stage has as many tokens as the large image, softmax attention was even faster than a linear mixer (see Lecture 2 §10).

**To remember.** Divide the number of tokens by the head size. The result estimates how many times more operations softmax attention needs than linear attention. If it is only 2 or 3, expect little gain.

### Memory, and what each token sees

A count of operations hides two differences between the options: how much has to be stored, and which tokens can exchange information. The table compares five options for one head in one layer. Local windows divide the image into squares of $W \times W$ tokens, and each token attends only to the $W^2$ tokens of its own square.

| Option                          | Operations | Largest intermediate result             | Each token sees           |
|:--------------------------------|:-----------|:----------------------------------------|:--------------------------|
| Softmax, scores stored          | $4N^2d$    | $N \times N$ scores                          | all tokens                |
| Softmax with FlashAttention     | $4N^2d$    | blocks of scores, never the whole table | all tokens                |
| Softmax in local windows        | $4NW^2d$    | $W^2 \times W^2$ scores per window               | its window                |
| Linear, all tokens at once      | $4Nd^2$    | $d \times d$ summary                         | all tokens                |
| Linear, one token after another | $4Nd^2$    | $d \times d$ summary                         | itself and earlier tokens |

Local windows of 7 × 7 tokens would need slightly fewer operations for the large image than linear attention. Cost alone is therefore no argument for linear attention over windows. The argument is its reach: in a single layer, information can pass between any two tokens. The last row reads the tokens in an order, and the next section shows why this form is useful.

> **Calculation.** Windows of 7 × 7 tokens in the large image: 4 × 65,536 × 49 × 64 = 8.22×10⁸ operations; Against linear attention: 49 ÷ 64 = 0.77

**To remember.** Compare mixers by operations, memory, and reach together. Local windows are as cheap as linear attention, but each token then sees only its window.

## 4. The state as a memory

**In short.** The summary is a memory. Every patch writes a value into it under a key, and every patch reads from it with a query. If two keys point in perpendicular directions, both values are returned exactly. If they overlap, a read returns a mixture of the two values.

The summary $\mathbf{K}^\top\mathbf{V}$ of §3 arose from reordering a multiplication. It can also be read as a memory that is filled one token at a time. This view leads to all the update rules in the rest of the lecture, because each of them is a different way to fill the same memory.

### One token at a time

If the tokens are read in an order, the summary after token $t$ is the summary after token $t-1$ plus the contribution of token $t$. We call it the *state* $\mathbf{S}_t$, a matrix with $d_v$ rows and $d_k$ columns, and start from an empty state $\mathbf{S}_0 = \mathbf{0}$:

$$
\mathbf{S}_t = \mathbf{S}_{t-1} + \bm{v}_t \bm{k}_t^\top , \qquad \bm{o}_t = \mathbf{S}_t\, \bm{q}_t .
$$

The outer product $\bm{v}_t \bm{k}_t^\top$ is a matrix of the same size as the state. From here on, $\bm{q}_t$ and $\bm{k}_t$ stand for the query and key after the feature map, and the division by the sum of the weights is treated separately in §5.

A model that reads its input one element at a time and carries a state of fixed size is a recurrent network. Linear attention in which each token sees only itself and earlier tokens, called causal, is therefore a recurrent network whose state is a matrix. Katharopoulos et al. made this connection (Katharopoulos et al. 2020). When such a model generates text, it only has to update its state for each new token [Katharopoulos et al. 2020, Section 3.3 Causal Masking, ‘3.3.2 Training and Inference’], so a step costs the same after ten tokens as after ten thousand. Softmax attention has to keep the keys and values of all earlier tokens.

An image has no such order, and a vision model can use the complete sum for all tokens at once. The update rules of §7 to §9, however, are recurrences and need an order. Its choice is the subject of Lecture 2 §1 to §5.

**To remember.** Causal linear attention is a recurrent network. Its state is one matrix, and each token adds one outer product to it.

### Pairs of keys and values

The state stores pairs. A write adds the value $\bm{v}$ under the key $\bm{k}$, and a read with the query $\bm{q}$ returns $\mathbf{S}\bm{q}$. In the house picture, a patch of roof could write a description of the roof under a key that stands for “roof”. A wall patch that needs this information then reads with a query close to that key.

A small example shows when this works. Let all keys have length one, and let each value be a single number. The number 5 is stored under a first key and the number 3 under a second key perpendicular to it. Reading with the first key returns 5 × 1 + 3 × 0 = 5, because the dot product of a key with itself is 1 and that of perpendicular keys is 0. Both values are returned exactly. Now let the second key instead form an angle of 45° with the first. Reading with the first key then returns 5 plus about 0.71 times 3, which is 7.12. The read is contaminated by the second value. This is called *interference*.

> **Calculation.** Reading the first key after a write under the key at 45°: Overlap of the two keys: cos 45° = 0.707; Read: 5 + 3 × 0.707 = 7.12

In general, a read with a stored key $\bm{k}_i$ of length one returns

$$
\mathbf{S}\,\bm{k}_i = \sum_s \bm{v}_s\, \big(\bm{k}_s^\top \bm{k}_i\big) = \bm{v}_i + \sum_{s \ne i} \bm{v}_s\, \big(\bm{k}_s^\top \bm{k}_i\big) .
$$

The second sum is the interference. It vanishes only if all other keys are perpendicular to $\bm{k}_i$. Figure 4 shows the effect with colours as values.

**Figure 4.** A small memory blends its content as soon as keys overlap, and addition cannot replace a value. Four colours have been written under three keys. The table compares the last colour stored under each key with the colour that is read back. *Try:* go back to step 2, where the two keys are perpendicular and both colours are exact, then to step 3, where a third key between them blends every read. In step 4 the first key receives a new colour. Compare linear attention with the delta rule (§8). *Simplified:* the keys have two entries, and keys and colours are set by hand, whereas a model computes both from each token. A sum that is brighter than the screen can show is drawn as bright as possible, and the error uses the exact value.

**To remember.** If a stored value is recalled badly, look for other keys that overlap with its own. Each of them adds its value, multiplied by the overlap.

## 5. Limits of the memory

**In short.** The memory of plain linear attention has two limits. It can only add, so an old value stays when a new one is written under the same key. And its size is fixed, so it cannot keep more independent items than it has key directions, however large the image is. Whether its output should be divided by the sum of the weights is a third question, on which the papers disagree.

Interference is not the only weakness of this memory. Two limits follow directly from its form, and the update rules of the following sections address the first of them. A third point, the normalisation, remains unsettled.

### Addition only, and a fixed size

The rule of §4 adds a contribution for every token and never takes one away [Gated DeltaNet-2, 2026, Section 2.1 Linear attention as a recurrent state]. Suppose the memory holds 5 under a key, and a later token writes 2 under the same key. If the second value was meant to replace the first, a read should return 2. It returns 7. The same happens to information that is no longer needed: it stays in the state and interferes with every key that overlaps its own.

The second limit is the size. At most $d_k$ keys can be perpendicular to one another, because a key has only $d_k$ entries. Beyond this number, some keys overlap, and reads are no longer all exact. More tokens do not make the state larger. The limit holds for one head. A layer with several heads has one such state for each of them.

**Running example.** For the large image, the keys and values of one head contain 65,536 × 2 × 64, about 8.4 million numbers. The state holds 64 × 64 = 4,096 numbers, about 2,000 times fewer. Softmax attention keeps access to all of them.

> **Calculation.** What enters the memory, and what it holds: Keys and values: 65,536 tokens × 2 × 64 = 8,388,608 numbers; State: 64 × 64 = 4,096 numbers; 8,388,608 ÷ 4,096 = 2,048

The size of the state therefore influences how much a model can recall. In a synthetic test of associative recall, where a model sees many pairs and must return the value for a given key, the authors of Mamba-2 found that larger states gave consistently better results [Dao and Gu 2024, Section 9.1 Synthetics: Associative Recall]. An update rule cannot remove this limit. It can only make better use of the available space.

Not all of this is a loss. Neighbouring patches of an image are often similar, so their keys and values can be summarised without much damage. How much an image needs beyond this is an empirical question.

**To remember.** A state with $d_k$ key directions keeps at most $d_k$ independent values exactly. If a task needs more, increase the state or keep some softmax attention.

### The normaliser

The formula of §3 divides each output by the sum of the weights, which is called the *normaliser*. It can be updated in the same way as the state, with one additional vector. With a positive feature map the weights are positive and the output is an average, as in softmax attention.

The papers disagree on whether to keep this division. In language models, the authors of Mamba-2 found that it caused instabilities with most of the feature maps they tried, although it helped slightly with one of them, ReLU [Dao and Gu 2024, Section 9.4 Architecture Ablations, ‘9.4.3 Attention Kernel Approximations’]. DeltaNet’s authors also mention numerical problems, and models that leave it out [Yang et al. 2024b, Section 2.1 Linear Transformer: Transformers with Linear Attention]. In an image classifier the opposite was observed. When the division was removed from a Swin model with linear attention, the accuracy on ImageNet fell from 77.6% to 72.4% [Han et al. 2024, Section 5.2 Empirical Analysis of the Differences]. The two settings differ in their data, their architecture, and the order of reading, so neither result refutes the other.

The rules in the rest of this lecture leave the division out. Several of them scale queries and keys to length one instead, which is called L2 normalisation. These rules also no longer use a feature map that is always positive. The entries of queries and keys can therefore be negative, and so can the weights. The output is no longer an average, only a weighted sum.

**To remember.** Do not assume that the normaliser can be removed. It caused instabilities in most language-model variants of one study and was important in one image classifier.

## 6. Three operations

**In short.** All update rules in this lecture combine three operations. Decay weakens everything in the memory a little. Erasing removes what the memory holds under one key. Writing adds a new value under that key. Each rule applies them in two steps: first decay, then a correction that erases and writes.

The limits of §5 suggest what a better rule should be able to do: forget what is no longer needed, and replace a value under a given key. The rules proposed since then achieve this with three operations.

- *Decay* multiplies the state by numbers between 0 and 1, so that everything stored becomes weaker.
- *Erase* removes, fully or in part, what the state returns for the key of the current token.
- *Write* adds the new value under this key.

How strongly each operation acts is determined by *gates*. A gate is a number, usually between 0 and 1, that the layer computes from the current token. The model can thus learn to keep, forget, or replace, depending on what it reads.

One small memory accompanies all rules in §7 to §9. It holds 5 under a first key and 3 under a second key, perpendicular to the first. A new token writes 2 under the first key. The question for each rule is what the two keys return afterwards. If nothing decays and the old content under the first key is erased fully, they return 2 and 3. If nothing decays and nothing is erased, they return 7 and 3.

Every rule can be written in the same two steps. The first applies the decay, and the second corrects the state under the current key:

$$
\begin{aligned}
\tilde{\mathbf{S}}_t &= \mathbf{S}_{t-1}\,\mathbf{D}_t \\
\mathbf{S}_t &= \tilde{\mathbf{S}}_t + \big(\bm{z}_t - \tilde{\mathbf{S}}_t\,\bm{e}_t\big)\,\bm{k}_t^\top
\end{aligned}
$$

The rules differ only in the three quantities on the right.

- $\mathbf{D}_t$ is a diagonal matrix of decays, one for each entry of the key.
- $\bm{z}_t$ is what is written, the value $\bm{v}_t$ or a gated form of it.
- $\bm{e}_t$ determines what is erased. It is not the erased content itself but the vector with which the state is read before the erasure, in most rules a multiple of the key. The product $\tilde{\mathbf{S}}_t\bm{e}_t$ is the old content found in this way, which is then subtracted.

Plain linear attention is the simplest case. It has no decay ($\mathbf{D}_t = \mathbf{I}$), erases nothing ($\bm{e}_t = \bm{0}$), and writes the value as it is ($\bm{z}_t = \bm{v}_t$). This gives the 7 and 3 of the example.

**To remember.** To understand a new update rule, ask three questions: what fades, what is erased, and what is written.

## 7. Decay

**In short.** With decay, the whole memory is multiplied by a number just below one before each write, so old content fades. This makes room, but one common rate cannot distinguish useful from useless content. A separate rate for each key direction lets some of the memory last longer than the rest.

The simplest way to forget is to let everything fade. Mamba-2 does this with one number for the entire state, and GLA with one number for each entry of the key.

### One rate for the whole state

In Mamba-2 the state is multiplied by a decay $\alpha_t$ between 0 and 1 before each write (Dao and Gu 2024). In the small memory of §6, with a decay of 0.9, the first key returns 0.9 × 5 + 2 = 6.5 and the second 0.9 × 3 = 2.7. Both old values have faded, including the second, which this token did not concern. The first key still returns a mixture of the old and the new value, because nothing was erased.

$$
\begin{aligned}
\tilde{\mathbf{S}}_t &= \alpha_t\,\mathbf{S}_{t-1} \\
\mathbf{S}_t &= \tilde{\mathbf{S}}_t + \bm{v}_t\,\bm{k}_t^\top
\end{aligned}
$$

A value written $m$ tokens ago has been multiplied by $m$ decays. With a constant decay $\alpha$, its remaining share is $\alpha^m$. At 0.9, about 35% remains after ten tokens. A convenient summary is the half-life, the number of tokens after which half remains. It is about 7 tokens at 0.9, 69 at 0.99, and 693 at 0.999.

> **Calculation.** What remains after m further tokens: Decay 0.9, 10 tokens: 0.9¹⁰ = 0.35; Decay 0.9, 63 tokens: 0.9⁶³ = 0.0013; Decay 0.99, 63 tokens: 0.99⁶³ = 0.53

> **Calculation.** Half-life of a decay: 0.9: ln 0.5 ÷ ln 0.9 = 6.6 tokens; 0.99: ln 0.5 ÷ ln 0.99 = 69 tokens; 0.999: ln 0.5 ÷ ln 0.999 = 693 tokens

**Running example.** The 64 patches of the house picture are read one after another. With a constant decay of 0.9, about 0.1% of the first patch remains in the state at the end, and with 0.99 about 53%. For the large image to keep half of its first token until the last, the decay would have to be 0.99999.

> **Calculation.** A half-life of the whole large image: The first token is followed by 65,535 others; Decay per token: 0.5 to the power 1 ÷ 65,535 = 1 − 0.000011

Read as attention, the decay multiplies each score by a product of the decays between the two tokens [Dao and Gu 2024, Section 10.3 (Linear) Attention]. Mamba-2 was in fact not derived from linear attention but from state-space models, a family of recurrent models. Its paper shows that the two descriptions are equivalent for state-space models whose decay is a single number, as in Mamba-2 (Dao and Gu 2024). For its predecessor Mamba, a study of vision models reached a similar conclusion: it can be seen as a variant of linear attention [Han et al. 2024, Section 4.1 Interpreting Selective State Space Model as Linear Attention].

**To remember.** Convert a decay to its half-life and compare it with the number of tokens. One rate fades everything alike, whether it is still needed or not.

### One rate for each key channel

GLA (gated linear attention) replaces the single number by a vector $\bm{a}_t$ with one decay for each entry, or channel, of the key (Yang et al. 2023). In the small memory, let the two keys be the two channels, with decays of 0.9 and 0.5. The first key returns 6.5 as before, and the second 0.5 × 3 = 1.5. Different parts of the memory now fade at different rates. The update is still an addition.

$$
\begin{aligned}
\tilde{\mathbf{S}}_t &= \mathbf{S}_{t-1}\,\mathrm{Diag}(\bm{a}_t) \\
\mathbf{S}_t &= \tilde{\mathbf{S}}_t + \bm{v}_t\,\bm{k}_t^\top
\end{aligned}
$$

Mamba-2’s rule is the special case in which all entries of $\bm{a}_t$ are equal. The authors of GLA describe their choice as a compromise between one scalar and a more general gate [Yang et al. 2023, Section 4.1 Recurrent and Parallel Form of GLA, ‘Recurrent form’]. The original Mamba had a separate decay for every entry of its state. Mamba-2 gave up some of this flexibility for speed [Dao and Gu 2024, Section 10.1 State Space Models, ‘Structure’], because with a single number most of the computation becomes matrix multiplication.

In an experiment on text, both steps helped. The GLA authors trained variants of a language model with 340 million parameters in short runs and compared their perplexity on the training text, where lower is better. A perplexity of 23 means that the model is on average as uncertain as in a choice among 23 equally likely tokens. It was 23.2 without decay [Yang et al. 2023, Table 4], 15.6 with one decay computed from the token [Yang et al. 2023, Table 4], and 14.8 with one decay per channel [Yang et al. 2023, Table 4]. The first step was by far the larger. Most of it does not depend on computing the decay from the token, because a fixed decay already gave 16.6 [Yang et al. 2023, Table 4].

**To remember.** Decay per channel lets some directions of the memory last while others are cleared. It does not replace the value under a key.

## 8. The delta rule

**In short.** The delta rule first reads what the memory returns for the current key. It then writes only the difference between the new value and this old one, so the old value is replaced instead of added to. Content under perpendicular keys is untouched. The rule has no means of clearing content whose keys do not appear again.

Decay makes room by weakening everything. The delta rule, used in DeltaNet, makes room only where the new value goes. The idea is older than linear attention: DeltaNet’s authors trace it to a learning rule of Widrow and Hoff [Yang et al. 2024b, Section 2.2 DeltaNet: Linear Transformers with the Delta Update Rule], and Schlag et al. applied it to linear attention before them, at small scale [Yang et al. 2024b, Section 1 Introduction].

### Writing only the error

Before the token writes, the layer reads the state with the key of this token. The difference between the result and the new value is the error, and the write corrects it. This is the main calculation of the second half of the lecture.

The memory returns 5 for the current key, and the new value is 2. Addition gives 5 + 2 = 7. The delta rule computes the error 5 − 2 = 3 and subtracts it, and the key then returns 2. If the *write strength* $\beta_t$ is 0.5 instead of 1, half of the error is subtracted and the key returns 3.5, halfway between the old and the new value. The second key, perpendicular to the first, still returns 3.

> **Calculation.** One write under a key that holds 5: Addition: 5 + 2 = 7; Error: 5 − 2 = 3; Strength 1: 5 − 1 × 3 = 2; Strength 0.5: 5 − 0.5 × 3 = 3.5

In the two steps of §6, nothing decays, and the correction contains the old content:

$$
\begin{aligned}
\tilde{\mathbf{S}}_t &= \mathbf{S}_{t-1} \\
\mathbf{S}_t &= \tilde{\mathbf{S}}_t + \beta_t\big(\bm{v}_t - \tilde{\mathbf{S}}_t\,\bm{k}_t\big)\,\bm{k}_t^\top
\end{aligned}
$$

The write strength $\beta_t$ lies between 0 and 1 and is computed from the token. To see what a read returns after the write, multiply the second line by $\bm{k}_t$:

$$
\begin{aligned}
\mathbf{S}_t\,\bm{k}_t = \ &\big(1 - \beta_t \lVert\bm{k}_t\rVert^2\big)\,\mathbf{S}_{t-1}\bm{k}_t \\
&+ \beta_t \lVert\bm{k}_t\rVert^2\,\bm{v}_t .
\end{aligned}
$$

For a key of length one, the result is an average of the old value, with weight $1-\beta_t$, and the new value, with weight $\beta_t$. With $\beta_t = 1$ the old value is replaced exactly [Gated DeltaNet-2, 2026, Section 2.2 Forgetting and overwriting]. The length of the key matters. With a key of length 1.5 and strength 1, the read in our example would be −1.75 instead of 2. This is one reason why these models scale their keys to length one. An ablation of Gated DeltaNet, on language models with 400 million parameters [Yang et al. 2024a, Table in B.2 Ablation Study], found this step essential [Yang et al. 2024a, B.2 Ablation Study].

> **Calculation.** The same write with a key of length 1.5: The square of the length is 2.25; Read: (1 − 2.25) × 5 + 2.25 × 2 = −1.75

**To remember.** The effective strength of a write is $\beta_t$ times the squared length of the key. Keep keys at length one, so that $\beta_t$ alone decides how much of the old value is replaced.

### Side effects on other keys

The correction acts along the entire key $\bm{k}_t$, so it also changes what overlapping keys return. In the example, a third key at 45° between the two directions receives a contribution of 3.54 from the first value before the write, and of 1.41 afterwards. If something had been stored under this third key, its read would have changed although nobody wrote to it. The delta rule solves the problem of replacement, not that of interference. Step 4 of Figure 4 shows this for colours.

> **Calculation.** Contribution of the first key to a read at 45°: Before: 5 × 0.707 = 3.54; After: 2 × 0.707 = 1.41

The rule also changes only what lies along the keys it receives. Content whose key does not return stays in the memory indefinitely. The authors of Gated DeltaNet observed the consequence in synthetic tests of retrieval from long texts, where DeltaNet deteriorated because it could not clear its memory [Yang et al. 2024a, Section 3.2 Case study: Single Needle in a Haystack (S-NIAH), ‘Gating facilitates filteri…].

**To remember.** A correction disturbs every key that overlaps the current one, and it never clears content whose key does not return.

### Correction as learning

The same equation is known from another field. Consider the state as the weights of a small linear model that should predict the value $\bm{v}_t$ from the key $\bm{k}_t$. Its squared error is $\tfrac12\lVert\mathbf{S}\bm{k}_t - \bm{v}_t\rVert^2$. One step of gradient descent on this error, with learning rate $\beta_t$, is exactly the delta rule [Yang et al. 2024b, Section 2.2 DeltaNet: Linear Transformers with the Delta Update Rule]. The state thus consists of fast weights, which are trained while the input is being read. Work on *test-time training* starts from this view, and §10 describes an image model of this kind.

**To remember.** The delta rule is one step of gradient descent on the error of the memory. Methods of test-time training whose memory is linear can therefore be compared with it directly.

## 9. Combined rules

**In short.** Later rules combine decay and correction. Gated DeltaNet uses one decay and one strength for the whole memory. Kimi Delta Attention gives each key direction its own decay. Gated DeltaNet-2 also separates how much is erased from how much is written. The last rule contains all the others as special cases.

Decay can clear the memory but not replace a value. The delta rule can replace a value but not clear the memory. The rules in this section use both, and each adds one more degree of freedom to the previous one.

### Gated DeltaNet and Kimi Delta Attention

Gated DeltaNet first applies the decay of Mamba-2 and then the delta rule (Yang et al. 2024a). In the small memory, with decay 0.9 and strength 1, the first key holds 4.5 after the decay. The error is 2.5, and after the correction the key returns exactly 2. The second key returns 2.7.

> **Calculation.** Decay 0.9, then correction with strength 1: Second key: 0.9 × 3 = 2.7; First key after the decay: 0.9 × 5 = 4.5; Error: 4.5 − 2 = 2.5; First key after the correction: 4.5 − 2.5 = 2

$$
\begin{aligned}
\tilde{\mathbf{S}}_t &= \alpha_t\,\mathbf{S}_{t-1} \\
\mathbf{S}_t &= \tilde{\mathbf{S}}_t + \beta_t\big(\bm{v}_t - \tilde{\mathbf{S}}_t\,\bm{k}_t\big)\,\bm{k}_t^\top
\end{aligned}
$$

The two gates have separate tasks. A decay near 0 clears the entire state, for example at the start of a new topic in a text. A decay of 1 leaves the pure delta rule [Yang et al. 2024a, Section 1 Introduction], which changes the content under one key and keeps what is perpendicular to it.

Kimi Delta Attention (KDA) replaces the single decay by one for each key channel, as GLA does [Kimi Team 2025, Section 1 Introduction], and keeps the correction. In the small memory, with decays of 0.9 and 0.5, the first key returns 2 and the second 1.5.

$$
\begin{aligned}
\tilde{\mathbf{S}}_t &= \mathbf{S}_{t-1}\,\mathrm{Diag}(\bm{a}_t) \\
\mathbf{S}_t &= \tilde{\mathbf{S}}_t + \beta_t\big(\bm{v}_t - \tilde{\mathbf{S}}_t\,\bm{k}_t\big)\,\bm{k}_t^\top
\end{aligned}
$$

Some channels can thus keep content for a long time while others change quickly. KDA is the linear layer of Kimi Linear, a large language model that also keeps some layers of softmax attention. Lecture 2 §8 discusses such hybrids.

**To remember.** Decay clears and correction replaces, and neither can do the task of the other. A decay for each channel is a reasonable choice if some content should last longer than the rest, but in the tests of §10 it was not always better than one common decay.

### Gated DeltaNet-2: separate gates for erasing and writing

In DeltaNet, Gated DeltaNet, and KDA, one number $\beta_t$ determines both how much is erased and how much is written. These are two decisions. A token may announce that something is obsolete without offering a replacement, or add information without invalidating the old. Gated DeltaNet-2 (GDN-2) uses two gates: an erase gate $\bm{b}_t$ with one entry for each key channel, and a write gate $\bm{w}_t$ with one for each entry of the value (Gated DeltaNet-2, 2026). In the small memory, with full erasure and a write gate of 0.5, the first key returns 0.5 × 2 = 1.

$$
\begin{aligned}
\tilde{\mathbf{S}}_t &= \mathbf{S}_{t-1}\,\mathrm{Diag}(\bm{a}_t) \\
\mathbf{S}_t &= \tilde{\mathbf{S}}_t + \big(\bm{w}_t \odot \bm{v}_t - \tilde{\mathbf{S}}_t(\bm{b}_t \odot \bm{k}_t)\big)\,\bm{k}_t^\top
\end{aligned}
$$

The symbol $\odot$ denotes multiplication entry by entry. The write gate selects which entries of the value enter the memory. The erase gate selects the key channels through which the old content is read [Gated DeltaNet-2, 2026, Section 3.1 Decoupling erase and write] before it is subtracted. The subtraction itself still acts along the entire key.

**To remember.** Separate gates allow a token to erase without writing and to write without erasing. A single strength ties the two decisions together.

### The family in one table

The table lists all seven rules by the three quantities of §6. The last two columns give the result for the small memory, which held 5 and 3 before the token wrote 2 under the first key. All decays are 0.9, except that the second channel of GLA, KDA, and GDN-2 has 0.5. The strength is 1, and the write gate of GDN-2 is 0.5.

> **Calculation.** The seven rows: Linear attention: 5 + 2 = 7, and 3; Mamba-2: 0.9 × 5 + 2 = 6.5, and 0.9 × 3 = 2.7; GLA: 0.9 × 5 + 2 = 6.5, and 0.5 × 3 = 1.5; DeltaNet: 5 − 5 + 2 = 2, and 3; Gated DeltaNet: 4.5 − 4.5 + 2 = 2, and 2.7; KDA: 4.5 − 4.5 + 2 = 2, and 1.5; Gated DeltaNet-2: 4.5 − 4.5 + 0.5 × 2 = 1, and 1.5

| Rule             | Decay $\mathbf{D}_t$ | Erase $\bm{e}_t$ | Write $\bm{z}_t$ | First key | Second key |
|:-----------------|:---------------|:---------------|:---------------|----------:|-----------:|
| Linear attention | $\mathbf{I}$       | $\bm{0}$       | $\bm{v}_t$       |         7 |          3 |
| Mamba-2          | $\alpha_t\mathbf{I}$       | $\bm{0}$       | $\bm{v}_t$       |       6.5 |        2.7 |
| GLA              | $\mathrm{Diag}(\bm{a}_t)$       | $\bm{0}$       | $\bm{v}_t$       |       6.5 |        1.5 |
| DeltaNet         | $\mathbf{I}$       | $\beta_t\bm{k}_t$       | $\beta_t\bm{v}_t$       |         2 |          3 |
| Gated DeltaNet   | $\alpha_t\mathbf{I}$       | $\beta_t\bm{k}_t$       | $\beta_t\bm{v}_t$       |         2 |        2.7 |
| KDA              | $\mathrm{Diag}(\bm{a}_t)$       | $\beta_t\bm{k}_t$       | $\beta_t\bm{v}_t$       |         2 |        1.5 |
| GDN-2            | $\mathrm{Diag}(\bm{a}_t)$       | $\bm{b}_t\odot\bm{k}_t$       | $\bm{w}_t\odot\bm{v}_t$       |         1 |        1.5 |

The first three rules only add, so the first key returns a mixture. In the last four it is corrected. The second key shows the decay alone. The table follows one in the GDN-2 paper (Gated DeltaNet-2, 2026), to which we added the rows for linear attention and GLA, and the numbers.

Every row is a special case of GDN-2. With $\bm{b}_t = \bm{0}$ and all entries of $\bm{w}_t$ equal to 1, GDN-2 becomes GLA, and with equal decays also Mamba-2. With both gates equal to $\beta_t$ it becomes KDA [Gated DeltaNet-2, 2026, Section 3.1 Decoupling erase and write]. Mamba-2, however, is not a special case of KDA or Gated DeltaNet. Mamba-2 writes the full value and erases nothing. In KDA and Gated DeltaNet one strength controls both, so a strength of 0 switches off the erasing and also the writing. These relations hold for the equations. The published models also differ in their feature maps, their gates, and the design of their layers.

Figure 5 applies the rules to the colour memory of §4. At the Research level, Figure 5b repeats the comparison with many random pairs.

**Figure 5.** The same four writes leave a different memory under each rule. Red and then green are written under the first key, blue and then yellow under the second. The opening state shows Gated DeltaNet, which returns the latest colours, the first one dimmed by one decay. *Try:* linear attention returns mixtures of the old and new colours. Mamba-2 dims the old colours but still mixes them. GLA also mixes them, but it dims only those under the first key, because its decay for the second channel is set to 1 here. The delta rule returns the latest colours exactly. *Simplified:* the two keys are perpendicular, so nothing overlaps, and the gates are set by hand and stay constant.

**Figure 5b (research level).** No rule keeps more pairs exactly than the state has key directions, here 16. Pairs of random values are written one after another, and some keys are used again with a new value. The upper chart shows the error of each key, the lower one the mean error for every rule on the same pairs. *Try:* raise the number of pairs from 20 to 48. The mean error of the delta rule rises from 0 to about 1, as large as if nothing had been stored, and that of linear attention from 0.25 to about 1.5. *Simplified:* the values are random numbers, so nothing can be summarised, unlike in an image. A faded value counts as an error here. GDN-2 is left out, because with both gates set to the same number it is identical to KDA.

**To remember.** Read the table by columns. The first key shows whether a rule replaces, and the second how its memory fades.

Gates in practice

The published models compute all gates from the current token $\bm{x}_t$ alone, with learned weights. They differ in the functions they use and in how they prepare queries and keys.

**Queries, keys, and values.** Gated DeltaNet obtains them from a linear projection, a short convolution, and the SiLU function [Yang et al. 2024a, Section 3.4 Gated Delta Networks and Hybrid Models, ‘Token mixer block’] and scales queries and keys to length one. DeltaNet also uses SiLU and this scaling, and was trained with and without the convolution [Yang et al. 2024b, Section 4.2 Language Modeling, ‘Results’].

**Write strength.** In DeltaNet, $\beta_t = \sigma(\mathbf{W}_\beta\bm{x}_t)$, where $\sigma$ is the logistic sigmoid, with values between 0 and 1. In GDN-2, the erase and write gates come from two separate projections [Gated DeltaNet-2, 2026, Section 3.1 Decoupling erase and write] of the same form, $\bm{b}_t = \sigma(\mathbf{W}_b\bm{x}_t)$ and $\bm{w}_t = \sigma(\mathbf{W}_w\bm{x}_t)$.

**Decay.** The decay has to stay close to 1 if content is to last over many tokens. GLA takes a sigmoid to the power 1/16, so that the model forgets more slowly [Yang et al. 2023, Section 4.4 GLA Transformer, ‘Parameter allocation’]. GDN-2 computes the logarithm of the decay, $\bm{g}_t = -c\,\operatorname{softplus}(\mathbf{W}_f\bm{x}_t + \bm{\delta})$ and $\bm{a}_t = \exp(\bm{g}_t)$, where $c$ is a positive number for each head and $\bm{\delta}$ an offset for each key channel [Gated DeltaNet-2, 2026, C.1 Layer parameterization]. Since softplus is positive, the decay always lies between 0 and 1. Trained decays need not be close to 1. In an image model with the decay of the original Mamba, the average was about 0.2 in the shallow layers [Han et al. 2024, Section 5.2 Empirical Analysis of the Differences] and 0.6 to 0.8 in deeper ones. §11 explains why the logarithm is used.

**A wider range.** GDN-2 can also let the erase gate range from 0 to 2. The erasure can then reverse the sign of the old content. This helped in the authors’ synthetic tests of tracking a changing state, in which a model follows a sequence of permutations that is longer than in training. With three objects, the accuracy rose from 18% to 74%, but with five objects only from 0.9% to 2.8% [Gated DeltaNet-2, 2026, Table in Appendix I State tracking on permutation composition]. In language models with 1.3 billion parameters, the wider range brought no gain in language modelling or retrieval [Gated DeltaNet-2, 2026, Appendix I State tracking on permutation composition].

**To remember.** Gates depend only on the current token, not on the content of the memory. To learn how long a trained model remembers, measure its decays, because the formula only limits them to values between 0 and 1.

## 10. Evidence from retrieval

**In short.** In tests in which a language model must find one fact in a long text, decay and correction help with different tasks, and rules with both did better on most of them. No rule was best on all, and the papers on KDA and GDN-2 each found their own rule ahead on most tests. In retrieval from real documents the differences between the rules were small, and softmax attention remained ahead. On images, only one of the papers read here uses a correcting rule, and it does not compare that rule with the others.

The equations show what each rule can do, but not whether a trained model benefits from it. The most direct evidence comes from retrieval tests, in which a model must return something it has read earlier. Unless stated otherwise, the following results come from language models with 1.3 billion parameters that read text in order. Results are compared only within one paper, because the same type of model reaches different scores in two of them.

### What the tests measure

In a needle-in-a-haystack test, a short fact, the needle, is hidden in a long text, and the model is asked for it at the end. The papers use three versions, called S-NIAH-1 to S-NIAH-3. They place different demands on a memory of fixed size.

- **Passkey in filler text (S-NIAH-1).** The surrounding text is repetitive, so there is little else to store. The test measures how long one item is retained.
- **Number in essays (S-NIAH-2).** The needle is a number, and the surrounding text consists of real essays. The model does not know what will be asked, so much of the text competes for space in the memory.
- **Long identifier in essays (S-NIAH-3).** The needle is a long random string of characters, which is harder to store than a number.

A fourth version, MK-NIAH-1, hides several facts, of which one is requested.

**To remember.** A retrieval score is meaningful only together with its haystack. Repetitive filler tests retention, and real text tests how a full memory is managed.

### Decay and correction compared

The paper on Gated DeltaNet compares the three rules directly. The table shows accuracy in per cent, for texts of 2,000 and 8,000 tokens (Yang et al. 2024a).

| Rule                  |                       Passkey, 8K | Number, 2K | Number, 8K | Identifier, 2K |
|:----------------------|----------------------------------:|-----------:|-----------:|---------------:|
| Mamba-2 (decay)       | 30.4 [Yang et al. 2024a, Table 2] |       98.8 |       17.0 |           47.6 |
| DeltaNet (correction) | 98.8 [Yang et al. 2024a, Table 2] |       45.6 |       14.4 |           47.0 |
| Gated DeltaNet (both) | 91.8 [Yang et al. 2024a, Table 2] |       99.8 |       29.6 |           84.2 |

The first two columns show opposite weaknesses. Mamba-2 loses the passkey over long distances. The authors explain this by a decay that discards old information too early [Yang et al. 2024a, Section 3.2 Case study: Single Needle in a Haystack (S-NIAH), ‘Decay hurts memory retenti…]. DeltaNet retains the passkey but fails among essays, because nothing removes the irrelevant content [Yang et al. 2024a, Section 3.2 Case study: Single Needle in a Haystack (S-NIAH), ‘Gating facilitates filteri…]. Gated DeltaNet avoids both failures. On the passkey it is somewhat weaker than DeltaNet, which has no decay. With 8,000 tokens of essays all three rules fail most of the time. Two causes are possible, the fixed size of the memory and the length of the text, because the models were trained on texts of 4,000 tokens [Yang et al. 2024a, Section 4 Experiments, ‘Setup’]. The table cannot separate them.

**To remember.** Decay alone loses old items, and correction alone fails in a full memory. If a model must do both, use a rule with both operations.

### More gates

The authors of GDN-2 trained four of the rules in one setting, along with Mamba-3, which is not treated here. The training used texts of at most 4,000 tokens (Gated DeltaNet-2, 2026). A length of 8,000 is therefore again twice the training length. The number of parameters and the size of the state were the same for all rules [Gated DeltaNet-2, 2026, E.1 Training]. The first four models contain no softmax attention at all, and the last row is a transformer.

| Rule           |                            Passkey, 8K | Number, 8K | Identifier, 2K | Identifier, 4K | Several facts, 4K |
|:---------------|---------------------------------------:|-----------:|---------------:|---------------:|------------------:|
| Mamba-2        | 55.8 [Gated DeltaNet-2, 2026, Table 3] |       21.0 |           38.6 |           14.4 |              21.4 |
| Gated DeltaNet | 97.6 [Gated DeltaNet-2, 2026, Table 3] |       32.0 |           54.2 |           60.6 |              27.8 |
| KDA            | 70.6 [Gated DeltaNet-2, 2026, Table 3] |       30.6 |           63.2 |           26.2 |              28.0 |
| GDN-2          | 97.8 [Gated DeltaNet-2, 2026, Table 3] |       39.2 |           89.8 |           31.8 |              37.8 |
| Transformer    |  0.0 [Gated DeltaNet-2, 2026, Table 3] |        0.0 |           94.8 |           37.0 |              38.2 |

GDN-2 has the highest score of the four rules in four of the five columns. The order of the others varies. KDA, with its finer decay, is below Gated DeltaNet on the passkey at 8,000 tokens, and Gated DeltaNet is far ahead of GDN-2 on the identifier at 4,000. The numbers for GDN-2 come from a single training run [Gated DeltaNet-2, 2026, G.2 Matched comparison], and no repetition is reported for the other models of the table, so small differences should not be interpreted. The transformer fails completely beyond its training length, but is first or second in the last three columns, which lie within it. It is not ahead everywhere within this length, however. At 4,000 tokens it found the passkey in only 51% of the cases [Gated DeltaNet-2, 2026, Table 3], against at least 97% for the four rules (see Lecture 2 §8).

In this table, KDA and Gated DeltaNet are each ahead in some columns. In the paper on KDA, which uses other synthetic tasks and larger hybrid models, KDA was ahead of Gated DeltaNet on most tests (Kimi Team 2025). Each of the two papers thus finds its own rule ahead on most of its tests. The tasks, lengths, and models differ, so these results do not contradict each other. They do not settle the order of the rules either, because no independent group has repeated them among the papers read here.

Tests by the authors of KDA, and large hybrid models

The authors of KDA found their rule ahead in tests of their own. They trained small models of two layers on three synthetic tasks, among them associative recall, with sequences of 256 to 2,048 tokens. There, KDA reached the highest accuracy on all three [Kimi Team 2025, Section 5.1 Synthetic tests, ‘Stack’], measured during training [Kimi Team 2025, Section 5.1 Synthetic tests], ahead of Gated DeltaNet, and Mamba-2 failed on all of them. Both papers also compare much larger models that contain some softmax attention, mostly on general benchmarks. Again each finds its own rule ahead on most of them: KDA ahead of Gated DeltaNet [Kimi Team 2025, Section 5.5 Main results, ‘Pretrain results’] in one, and GDN-2 ahead of KDA and Mamba-2 [Gated DeltaNet-2, 2026, Section 4 Experiments, ‘Scaling to a global-attention hybrid’] in the other.

**To remember.** When the authors of two methods each find their own ahead, look for a test by a third group before relying on the order.

One control experiment in the GDN-2 paper separates the effect of the correction from that of the gates. A model with the same projections for the gates [Gated DeltaNet-2, 2026, Section 4 Experiments, ‘Removing the delta-rule correction’] and the same number of parameters, but without the correction, was 7.6, 17.7, and 6.9 points worse [Gated DeltaNet-2, 2026, Section 4 Experiments, ‘Removing the delta-rule correction’] on the number at 4,000 tokens, the identifier at 2,000, and several facts at 4,000 [Gated DeltaNet-2, 2026, Table 6]. Since nothing is erased without a correction, the erase gate was applied to the query [Gated DeltaNet-2, 2026, Section 4 Experiments, ‘Removing the delta-rule correction’] instead. In language modelling, the control remained competitive [Gated DeltaNet-2, 2026, Section 4 Experiments, ‘Removing the delta-rule correction’].

**To remember.** Correction accounts for a measurable part of the gain in retrieval, and additional gates helped on most tests but not on all. Test the candidate rules on your own task before choosing the most general one.

### Language tasks and the size of the state

These tests are artificial. On six tasks with real documents of up to 2,000 tokens, the same paper reports average accuracies between 26.8% for Mamba-2 [Gated DeltaNet-2, 2026, Table 4] and 29.9% for GDN-2 [Gated DeltaNet-2, 2026, Table 4], against 38.1% for the transformer [Gated DeltaNet-2, 2026, Table 4]. The rules differ much less here than in the synthetic tests, and all models without softmax attention remain behind the transformer. Hybrids of both, which the paper also tests, are treated in Lecture 2 §8.

The same six tasks also show how much the results vary between training runs. The authors trained GDN-2 and two related models, which are not in the table, three times each. Between the runs of one model, the average over the six tasks varied by only 0.1 to 0.2 points [Gated DeltaNet-2, 2026, Table in G.2 Matched comparison] (standard deviation). The three points between Mamba-2 and GDN-2 are many times larger, so this variation alone is unlikely to explain them. This inference is ours. It rests on only three runs of each model, and it assumes that Mamba-2, which was not repeated, varies as little as the others. For a single test with a needle, no such spread is given.

The size of the state can matter more than the rule. At 340 million parameters and equal state size, DeltaNet recalled more than GLA. At 1.3 billion parameters it fell behind GLA [Yang et al. 2024b, Section 4.2 Language Modeling, ‘Results’], whose state was larger.

**To remember.** Compare update rules at equal state size. On real documents, the rules were closer to one another than to softmax attention.

### Images

None of these comparisons used images. The combined rules, Gated DeltaNet, KDA, and GDN-2, have no results on images in the papers read here.

One image model does use a correcting rule. Vision-TTT describes its layer as a memory that is trained while the image is read (Kong et al. 2026). For each token, the state is adjusted to reduce the error between $\mathbf{S}\bm{k}_t$ and $\bm{v}_t$ [Kong et al. 2026, Section 4.1 TTT as a Vision Learner]. As the paper writes its equations, with a linear memory, this is the delta rule of §8 without decay, although the paper text does not name DeltaNet, and the comparison is ours. The layer nevertheless differs from DeltaNet in several respects. Its memory starts from a learned state [Kong et al. 2026, Appendix 0.B Implementation Details of Vittt Block, ‘0.B.1 Vittt Block Algorithm’] and not from an empty one, and the image is read in both directions [Kong et al. 2026, Section 4.3 Design of Vittt Block], with the two outputs added. The implementation also departs from the equations when it reads: the result, with an offset, passes through a layer normalisation and is added to the query [Kong et al. 2026, Appendix 0.B Implementation Details of Vittt Block, ‘0.B.1 Vittt Block Algorithm’]. For the errors, the description of the algorithm follows the equations [Kong et al. 2026, Appendix 0.B Implementation Details of Vittt Block, ‘0.B.1 Vittt Block Algorithm’], but the authors say that the algorithm simplifies some details [Kong et al. 2026, Appendix 0.B Implementation Details of Vittt Block, ‘0.B.1 Vittt Block Algorithm’]. The comparison with the delta rule is therefore certain only for the equations. One difference concerns the correction itself. For speed, the tokens are processed in groups of 16 [Kong et al. 2026, Section 4.1 TTT as a Vision Learner]. All errors within a group are computed from the state at its start, so tokens of the same group do not correct each other.

The smallest model reached 77.7% on ImageNet [Kong et al. 2026, Section 5.1 Image Classification], against 76.1% [Kong et al. 2026, Table 1] for the comparable model of Vision Mamba and 76.5% [Kong et al. 2026, Table 1] for ViT3, a model that makes a single step for the whole image. In the two larger sizes, the lead over Vision Mamba was 1.5 and 0.8 points [Kong et al. 2026, Table 1], but that over ViT3 was only 0.2 and 0.1 points [Kong et al. 2026, Table 1], although Vision-TTT has more parameters than ViT3 in each size. On detection and segmentation, the lead over ViT3 did not shrink in this way [Kong et al. 2026, Table 2] (see Lecture 2 §4). This shows that a correcting rule can be used in a competitive image model. It does not show that the correction is the cause, because the models also differ in other parts and in size. The size of the groups also had an effect that is not simple. Accuracy was high for groups of 4 to 16 tokens, lowest at 64, and slightly higher again for the whole image [Kong et al. 2026, Section 5.4 Ablation Study].

> **Calculation.** Lead of Vision-TTT on ImageNet, in points, from the smallest to the largest size: Over Vision Mamba: 77.7 − 76.1 = 1.6, 81.8 − 80.3 = 1.5, 82.7 − 81.9 = 0.8; Over ViT3: 77.7 − 76.5 = 1.2, 81.8 − 81.6 = 0.2, 82.7 − 82.6 = 0.1

Whether decay is useful on images is a question of Lecture 2 §4, because it cannot be separated from the order in which the patches are read.

**To remember.** For images there is evidence that a correcting rule works, but not that it is better than plain addition or decay. Do not transfer the ranking from text to images.

#### 11. Computation in chunks (research level)

**In short.** Updating the memory one token at a time uses a GPU poorly. In practice the tokens are divided into chunks. Within a chunk everything is computed at once, like attention, and only the memory is passed from one chunk to the next. The result is the same as with single steps.

The recurrences of §7 to §9 have a linear number of operations, but each step depends on the previous one. A GPU is efficient when it can perform large matrix products, and a loop over 65,536 tokens prevents this. The fewest operations therefore do not give the shortest running time [Yang et al. 2023, Section 3.2 Hardware Considerations for Linear Attention, ‘Recurrent form’].

### Two forms, and a form between them

The same output can be computed in two ways. The recurrent form updates the state token by token. The parallel form computes the causal attention matrix, with its $N^2$ entries, in one step. The chunkwise form combines them. The sequence is divided into chunks of $C$ tokens. Within a chunk, the interactions are computed in parallel as attention, and the state carries everything from earlier chunks. $C = 1$ gives the recurrent form and $C = N$ the parallel one. In practice $C$ is 64 or 128 [Yang et al. 2024b, Section 2.1 Linear Transformer: Transformers with Linear Attention, ‘Chunkwise parallel f…]. The large image then needs 1,024 sequential steps instead of 65,536.

> **Calculation.** Chunks in the large image: 65,536 ÷ 64 = 1,024 chunks

For plain linear attention, let $\mathbf{Q}$, $\mathbf{K}$, and $\mathbf{V}$ now hold only the $C$ rows of one chunk, let $\mathbf{S}$ be the state at its start and $\mathbf{S}'$ the state at its end, and let $\mathbf{M}_C$ be the $C \times C$ causal mask, with ones on and below the diagonal. Then

$$
\begin{aligned}
\mathbf{O} &= \mathbf{Q}\mathbf{S}^\top + \big(\mathbf{Q}\mathbf{K}^\top \odot \mathbf{M}_C\big)\,\mathbf{V} , \\
\mathbf{S}'^{\top} &= \mathbf{S}^\top + \mathbf{K}^\top\mathbf{V} .
\end{aligned}
$$

The first term reads the state from earlier chunks, and the second is attention within the chunk.

**To remember.** A chunk is computed as attention, and the state connects the chunks. The chunk size trades additional operations for fewer sequential steps.

### Decay within a chunk

With a scalar decay, each score within the chunk is multiplied by the decays between its two tokens. Let $G_r = \log\alpha_1 + \dots + \log\alpha_r$ be the sum of the log-decays up to position $r$ of the chunk. The product of the decays after position $s$ up to position $r$ is then $e^{G_r - G_s}$, and

$$
\begin{aligned}
\mathbf{O} &= \mathrm{Diag}\big(e^{G_1},\dots,e^{G_C}\big)\,\mathbf{Q}\mathbf{S}^\top \\
&\quad + \big(\mathbf{Q}\mathbf{K}^\top \odot \mathbf{L}\big)\,\mathbf{V} , \\
\mathbf{L}_{rs} &= e^{G_r - G_s} \ (r \ge s), \text{ else } 0 , \\
\mathbf{S}'^{\top} &= e^{G_C}\,\mathbf{S}^\top \\
&\quad + \mathbf{K}^\top\,\mathrm{Diag}\big(e^{G_C - G_1},\dots,e^{G_C - G_C}\big)\,\mathbf{V} .
\end{aligned}
$$

This follows from unrolling the recurrence of §7. The logarithms are needed for numerical precision. The product of many decays becomes extremely small, and dividing one such product by another is numerically unstable [Yang et al. 2023, Section 4.1 Recurrent and Parallel Form of GLA, ‘Parallel form’]. A difference of sums avoids the division. For the same reason, GDN-2 computes its decays in 32-bit precision [Gated DeltaNet-2, 2026, Section 3.1 Decoupling erase and write]. With one decay per channel, the matrix $\mathbf{L}$ would differ for each channel, so an ordinary matrix product no longer suffices. GLA divides each chunk again for this reason.

**To remember.** Accumulate logarithms of decays and exponentiate their differences. Products of many decays underflow, and dividing them fails.

### Correction within a chunk

With the delta rule, each error depends on what the previous tokens of the chunk have already corrected. At first sight, this rules out a parallel computation. DeltaNet’s authors found an equivalent form (Yang et al. 2024b). Without decay, the update of §8 multiplies the state by $\mathbf{I} - \beta_t\bm{k}_t\bm{k}_t^\top$, a generalised Householder matrix. The product of $r$ such matrices can be written as the identity minus one sum, the WY representation:

$$
\prod_{i=1}^{r}\big(\mathbf{I} - \beta_i\bm{k}_i\bm{k}_i^\top\big) = \mathbf{I} - \sum_{i=1}^{r}\bm{p}_i\bm{k}_i^\top ,
$$

$$
\begin{aligned}
\bm{p}_r &= \beta_r\Big(\bm{k}_r - \sum_{i<r}\bm{p}_i\,(\bm{k}_i^\top\bm{k}_r)\Big) , \\
\bm{u}_r &= \beta_r\Big(\bm{v}_r - \sum_{i<r}\bm{u}_i\,(\bm{k}_i^\top\bm{k}_r)\Big) .
\end{aligned}
$$

The vector $\bm{p}_r$ describes what token $r$ removes from the incoming state: its own key, reduced by what the earlier tokens of the chunk have already removed and multiplied by the write strength. The vector $\bm{u}_r$ is the value that the token writes, corrected in the same way for the earlier writes. With $\bm{p}_r$ and $\bm{u}_r$ as the rows of $\mathbf{P}$ and $\mathbf{U}$, the chunk becomes

$$
\begin{aligned}
\mathbf{R} &= \mathbf{U} - \mathbf{P}\mathbf{S}^\top , \\
\mathbf{O} &= \mathbf{Q}\mathbf{S}^\top + \big(\mathbf{Q}\mathbf{K}^\top \odot \mathbf{M}_C\big)\,\mathbf{R} , \\
\mathbf{S}'^{\top} &= \mathbf{S}^\top + \mathbf{K}^\top\mathbf{R} .
\end{aligned}
$$

This is the form of plain linear attention with $\mathbf{V}$ replaced by $\mathbf{R}$, the new content minus what the incoming state already returns. The equations are those of the DeltaNet paper in our notation. The two recursions for $\bm{p}_r$ and $\bm{u}_r$ are small triangular systems and depend only on the current chunk, so they can be solved for all chunks at the same time. Only $\mathbf{S}$ has to be passed on in order. With decay, the same steps apply after the decay has been absorbed into the two vectors of each erasure [Gated DeltaNet-2, 2026, Section 3.3 Chunkwise parallel training], the key $\bm{k}_r$ and the vector $\bm{e}_r$ of §6. For each channel, the key is divided by the decay accumulated since the start of the chunk, and $\bm{e}_r$ is multiplied by it [Gated DeltaNet-2, 2026, Section 3.3 Chunkwise parallel training]. Each query is multiplied by the accumulated decay as well [Gated DeltaNet-2, 2026, Section 3.3 Chunkwise parallel training], and the state at the end by the decay of the whole chunk [Gated DeltaNet-2, 2026, Section 3.3 Chunkwise parallel training]. In the products, the accumulated decays then appear only as quotients or alone, so they can be computed from the sums of logarithms as above, without a division.

**To remember.** In a chunk, the delta rule equals plain linear attention with corrected values. The corrections come from a small triangular system.

### Cost of the correction

In a loop over tokens, the correction adds one read of the state for each token, which makes the rule 1.5 times as expensive as plain linear attention. The chunkwise form costs more operations and runs faster. KDA’s authors count $6Nd^2 + 3NCd + NC^2$ for one head [Kimi Team 2025, Section 6.3 Complexity Analysis, ‘Training flops’] and $2N^2d$ for softmax attention. With $d = C = 64$ the first is $10Nd^2$. The paper does not state its convention, but the term $6Nd^2$ equals the $6d^2$ operations per token of the loop, in which multiplications and additions are counted separately, as in §3. On this reading, the kernel takes 2.5 times the $4Nd^2$ of plain linear attention. The two formulas of the paper are equal at 320 tokens. Their $2N^2d$ is half of the $4N^2d$ of §3, which suffices if each token attends only to itself and earlier tokens. If the full table of scores is computed, the two mixers need equal numbers of operations at 160 tokens. Both numbers are far below the token counts of large images. In a measurement with language models of 1.3 billion parameters, DeltaNet trained almost as fast as GLA [Yang et al. 2024b, Section 4.2 Language Modeling, ‘Training throughput’], although its authors name the remaining difference as a limitation [Yang et al. 2024b, Section 5.3 Limitations and Future Work].

> **Calculation.** Cost of the correction in a loop over tokens: Read under the key, write, and read under the query: 3 × 2d² = 6d² operations per token; Without the correction: 4d²; 6 ÷ 4 = 1.5

> **Calculation.** The KDA kernel at d = C = 64: 6Nd² + 3NCd + NC² = 10Nd²; Against 4Nd² for plain linear attention: 2.5 times; Equal to 2N²d, half of the table, at N = 5d = 320 tokens; Equal to 4N²d, the full table, at N = 2.5d = 160 tokens

**To remember.** The correction raises the cost by a constant factor and leaves it linear in the number of tokens. In operations, the break-even point with softmax attention moves to a few hundred tokens. In time, it can lie at much larger numbers, as measurements with vision models show (see Lecture 2 §10).

Code listing: the loop and the two chunkwise forms

The three functions compute the same kind of layer for one head: a loop over tokens for both rules, and the chunkwise forms for scalar decay and for the delta rule. The code is ours and uses PyTorch. We ran it on 20 random inputs of 256 tokens, with $d_k = 16$, $d_v = 8$, queries and keys of length one, decays between 0.9 and 1, and chunks of 16 and of 64 tokens. The chunkwise outputs agreed with the loop to within an absolute error of 10⁻¹⁴ in double precision and 2 × 10⁻⁶ in single precision, for outputs of size up to about 4.

``` sourceCode
import torch

def recurrent(q, k, v, decay, beta=None):
    """Loop over tokens. q, k: (N, dk), v: (N, dv), decay, beta: (N,)."""
    S = q.new_zeros(v.shape[1], k.shape[1])            # state, (dv, dk)
    out = []
    for t in range(len(q)):
        S = decay[t] * S                               # step 1: decay
        if beta is None:                               # step 2: add ...
            S = S + torch.outer(v[t], k[t])
        else:                                          # ... or correct
            S = S + beta[t] * torch.outer(v[t] - S @ k[t], k[t])
        out.append(S @ q[t])
    return torch.stack(out)

def chunked_decay(q, k, v, decay, C=64):
    """Scalar decay and addition, chunk by chunk."""
    St = q.new_zeros(k.shape[1], v.shape[1])           # S transposed
    out = []
    for n in range(0, len(q), C):
        Q, K, V = q[n:n+C], k[n:n+C], v[n:n+C]
        G = torch.cumsum(torch.log(decay[n:n+C]), 0)
        L = torch.tril(torch.exp(G[:, None] - G[None, :]))
        out.append(G.exp()[:, None] * (Q @ St) + (Q @ K.T * L) @ V)
        St = G[-1].exp() * St + K.T @ ((G[-1] - G).exp()[:, None] * V)
    return torch.cat(out)

def chunked_delta(q, k, v, beta, C=64):
    """Delta rule without decay, chunk by chunk."""
    St = q.new_zeros(k.shape[1], v.shape[1])
    out = []
    for n in range(0, len(q), C):
        Q, K, V, b = q[n:n+C], k[n:n+C], v[n:n+C], beta[n:n+C, None]
        A = torch.eye(len(K)).to(K) + torch.tril(b * K @ K.T, -1)
        P = torch.linalg.solve_triangular(A, b * K, upper=False)
        U = torch.linalg.solve_triangular(A, b * V, upper=False)
        R = U - P @ St                                 # corrected values
        out.append(Q @ St + torch.tril(Q @ K.T) @ R)
        St = St + K.T @ R
    return torch.cat(out)
```

The loop over `n` remains in both chunkwise functions because each chunk needs the state of the previous one. In a trained system, the matrices that depend on one chunk only would be computed for all chunks together.

**To remember.** Test a chunkwise implementation against the simple loop on short random inputs. The two must agree up to rounding.

## 12. Summary

**In short.** Softmax attention compares all pairs of patches, and its cost grows with the square of their number. Linear attention writes all patches into a memory of fixed size instead. This memory is exact only for perpendicular keys, and in its plain form it can only add. Decay lets it forget, and the delta rule lets it replace. Later rules combine the two with finer gates. The evidence for these rules comes almost entirely from text.

- **Cost.** The exponential in the softmax forces every query to meet every key. Without it, keys and values can be summarised first. The operations of the two forms differ by about the number of tokens divided by the head size, which is 3 for a small photograph and 1,024 for the large image.
- **Memory.** The summary stores pairs of keys and values. A read is exact if all other keys are perpendicular, and a mixture otherwise. At most as many values as the key has entries can be kept exactly.
- **Decay.** Mamba-2 fades the whole state with one rate, and GLA uses one rate for each key channel. Neither replaces a value.
- **Correction.** The delta rule writes only the error. With strength 1 and a key of length one it replaces the old value exactly, but it cannot clear content whose key does not return.
- **Combination.** Gated DeltaNet joins decay and correction, KDA adds a decay for each channel, and GDN-2 separates erasing from writing. All rules are special cases of GDN-2 as equations.
- **Evidence.** In synthetic retrieval from text, decay and correction helped with different tasks. No rule was best everywhere, and on real documents all models without softmax attention remained behind the transformer. For images, a comparison of all these rules is missing in the papers read here.

A linear mixer exchanges exact access to all tokens for a cost that stays affordable. Whether this is worthwhile depends on the number of tokens and on how much of the input has to be recalled exactly.

## 13. Open questions

- **Which rule suits images?** None of the papers read here compares addition, decay, and correction together in one image model. What has been compared, and with which other changes, is told in Lecture 2 (see Lecture 2 §4 and §12).
- **How much recall does an image need?** The retrieval tests hide one fact in a text. We know of no equivalent for dense prediction among the papers read. It is therefore unclear whether interference in the state affects the accuracy of a segmentation.
- **Can the normaliser be replaced?** Queries and keys of length one, together with a normalisation of the output, are common in language models. Whether they are sufficient in an image model that reads all tokens at once has not been tested in these papers.
- **When are finer gates worthwhile?** GDN-2 did better than KDA in most tests of one paper, but Gated DeltaNet, with simpler gates, was better than both at finding a long identifier in 4,000 tokens. Repeated training runs of all rules would show how much of this is chance.

## 14. Check yourself

**Explain**

1.  Linear attention also divides by a sum over all tokens. Why does it still not need the table of scores?
2.  What do a decay near 0, an erase gate near 0, and a write gate near 0 each do to the memory in GDN-2?

**Estimate**

3.  An image of 2048 × 2048 pixels is divided into patches of 16 pixels. How many tokens does it have? By which factor do the operations of softmax and linear attention differ for a head size of 64?
4.  A memory has a constant decay of 0.98 per token. How much of a value remains after 100 further tokens, and what is its half-life?
5.  Under Gated DeltaNet, a memory returns 8 for a first key and 6 for a second, perpendicular key. A token writes 4 under the first key, with a decay of 0.75. What do both keys return afterwards, with a strength of 1 and with a strength of 0.5?
6.  A head has keys and values with 128 entries each. How many numbers does its state hold? How many independent values can it keep exactly at most, and what share of the tokens of the large image is this?

**Diagnose**

7.  A model with one decay for the whole state finds a passkey in a text of 1,000 tokens but not in one of 8,000. Which operation is responsible, and what would you try?
8.  A model with the delta rule and no decay retrieves well from filler text but fails among essays of the same length. What is the likely cause?
9.  After an implementation error, the keys have a length of about 1.5 instead of 1. The write strength is close to 1. What happens to values that are written repeatedly under one key?
10. A memory of plain linear attention holds 4 under a first key and 2 under a second. Both keys have length one, and their dot product is 0.5. What do reads with the two keys return, and what is this effect called? The delta rule then writes 3 under the first key with strength 1. What do both reads return now?

**Decide**

11. You classify photographs with 196 tokens, and attention accounts for a small part of the running time. Is a linear mixer worthwhile?
12. A model reads long videos. It has to update the position of one object continuously, and scenes change completely from time to time. Which operations should its update rule have?

**Estimate, at the Research level**

13. The chunkwise form of KDA needs $6Nd^2 + 3NCd + NC^2$ operations for chunks of $C$ tokens (§11). For $d = 64$, by which factor does this number grow if the chunks have 128 tokens instead of 64, and what is gained?

Answers

1.  The sum over the keys can be computed once, without the query, and is then multiplied by each query. Only the exponential of each single score prevents such a split (§2, §3).
2.  A decay near 0 clears the entire state. An erase gate near 0 leaves the old content under the current key in place. A write gate near 0 means that the new value is not stored (§9).
3.  128 × 128 = 16,384 tokens. The factor is 16,384 ÷ 64 = 256 (§1, §3).
4.  0.98¹⁰⁰ is about 0.13, so 13% remains. The half-life is ln 0.5 ÷ ln 0.98, about 34 tokens (§7).
5.  After the decay the keys hold 6 and 4.5. The error under the first key is 6 − 4 = 2. With strength 1 it returns 4, and with strength 0.5 it returns 5. The second key returns 4.5 in both cases (§8, §9).
6.  The state holds 128 × 128 = 16,384 numbers. At most 128 values can be kept exactly, about 0.2% of the 65,536 tokens (§5).
7.  The decay, which fades the passkey while the filler is read. A rate for each channel or a decay closer to 1 would retain it longer. Adding the delta rule helped in the comparison of §10 (§7, §10).
8.  The memory fills with content from the essays and has no means of clearing it. A rule that also has a decay is the first candidate (§8, §10).
9.  The square of the length is 2.25, so each write multiplies the old error by 1 − 2.25 = −1.25. The read overshoots, and the error grows with every further write under this key. Scale the keys to length one (§8).
10. The first key returns 4 + 2 × 0.5 = 5, and the second 2 + 4 × 0.5 = 4. This is interference. The error under the first key is 5 − 3 = 2. After the write the first key returns 3, and the second 4 − 2 × 0.5 = 3. The second read has changed although nothing was written under its key (§4, §8).
11. Probably not. The ratio of operations is only about 3, and attention is a small part of the time. The change would also reduce recall (§1, §3).
12. Correction, to replace the old position under the same key, and decay, to clear the memory when the scene changes. This is Gated DeltaNet or a later rule. The evidence for this choice comes from text, so it should be tested on the videos (§9, §10).
13. With $C = d$ the number is $(6 + 3 + 1)\,Nd^2 = 10Nd^2$. With $C = 2d$ it is $(6 + 6 + 4)\,Nd^2 = 16Nd^2$, 1.6 times as much. In return, the number of sequential steps is halved (§11).

## 15. Limits of the evidence

**In short.** The equations and calculations of this lecture can be checked by hand. The evidence on which update rule works better comes from a few papers, most of which tested their own method on text. It says little about images.

The lecture contains two kinds of statements. The costs, the behaviour of the memory, and the relations between the rules follow from the equations. Which rule performs better in a trained model is an empirical question, and the evidence has four limitations.

- **The setting is text.** Almost all comparisons of update rules use language models that read a sequence in order. Images have no such order, and their tokens are often similar to their neighbours.
- **The authors tested their own methods.** Each comparison comes from the paper that proposes one of the rules. We found no comparison by an independent group among the texts read.
- **The models are small, and most runs are single.** The retrieval results of §10 come from models with at most 1.3 billion parameters. Repeated training is reported only for a few of them, and not for the tests with needles. The papers on KDA and GDN-2 also compare larger models, but these contain layers of softmax attention and are tested mainly on general benchmarks.
- **Whole models are compared.** Except in the ablations, models can differ in more than the update rule, for example in convolutions or in the size of the state. The GDN-2 paper matched the size of the state, whereas the comparison of DeltaNet with GLA at 1.3 billion parameters did not.

The descriptions of attention, matrix products, and operation counts that carry no numbered note are general knowledge or our own derivations. The small numerical examples and the reading of Vision-TTT as a delta rule are ours. This reading rests on the equations of the paper, from which the implementation departs in part (§10).

**To remember.** Trust the equations for what a rule can do. For what it achieves on your data, treat the published rankings as hypotheses.

Table of evidence

The table lists the main empirical results of the lecture with their source, the kind of data, and the size of the models.

| Result                                                         | Source               | Data                                          | Models                                      |
|:---------------------------------------------------------------|:---------------------|:----------------------------------------------|:--------------------------------------------|
| Decay lowers training perplexity, §7                           | GLA, 2023            | text                                          | 340 million parameters                      |
| The normaliser caused instabilities with most feature maps, §5 | Mamba-2, 2024        | text                                          | language models                             |
| Accuracy fell without the normaliser, §5                       | MILA, 2024           | images, ImageNet                              | Swin with linear attention                  |
| Larger states recall more, §5                                  | Mamba-2, 2024        | synthetic recall                              | small models                                |
| Decay against correction, §10                                  | Gated DeltaNet, 2024 | synthetic retrieval in text                   | 1.3 billion parameters                      |
| Finer gates and the control without correction, §10            | GDN-2, 2026          | synthetic retrieval in text                   | 1.3 billion parameters                      |
| KDA ahead of Gated DeltaNet and Mamba-2, §10                   | Kimi Linear, 2025    | synthetic recall, copying, and tracking       | 2 layers                                    |
| KDA ahead of Gated DeltaNet in hybrids, §10                    | Kimi Linear, 2025    | text, general benchmarks                      | 48 billion parameters, 3 billion active     |
| GDN-2 ahead of KDA and Mamba-2 in hybrids, §10                 | GDN-2, 2026          | text, general benchmarks                      | 31.6 billion parameters, 3.2 billion active |
| Retrieval from documents, §10                                  | GDN-2, 2026          | text                                          | 1.3 billion parameters                      |
| State size against rule, §10                                   | DeltaNet, 2024       | text                                          | 340 million and 1.3 billion parameters      |
| A correcting rule on images, §10                               | Vision-TTT, 2026     | images, ImageNet, detection, and segmentation | 7 to 102 million parameters on ImageNet     |

## Further reading

- Katharopoulos et al., *Transformers are RNNs* (2020), §3: a short and clear derivation of linear attention and its recurrent form (Katharopoulos et al. 2020).
- Yang et al., *Parallelizing Linear Transformers with the Delta Rule over Sequence Length* (2024), §2 and §3: the delta rule from three points of view, and its chunkwise form (Yang et al. 2024b).
- Yang et al., *Gated Delta Networks* (2024), §3: the retrieval study of decay and correction (Yang et al. 2024a).
- Yang et al., *Gated Linear Attention Transformers with Hardware-Efficient Training* (2023), §3 and §4: why the order of computation matters on a GPU (Yang et al. 2023).
- Dao and Gu, *Transformers are SSMs* (2024), §3 to §6: how state-space models and attention are related. It is long and mathematical (Dao and Gu 2024).
- *Gated DeltaNet-2* (2026), §2 and §3: the entire family in a uniform notation, the source of our table in §9 (Gated DeltaNet-2, 2026).

Papers read and notes

The lecture rests on ten papers, which were read in full. They are listed here with the sections that use them.

| Paper                                             | Used for       |
|:--------------------------------------------------|:---------------|
| Transformers are RNNs (Katharopoulos et al. 2020) | §2 to §4       |
| GLA (Yang et al. 2023)                            | §7, §9, §11    |
| Mamba-2 (Dao and Gu 2024)                         | §3, §5, §7     |
| MILA (Han et al. 2024)                            | §1, §5, §7, §9 |
| DeltaNet (Yang et al. 2024b)                      | §5, §8 to §11  |
| Gated DeltaNet (Yang et al. 2024a)                | §8 to §10      |
| Kimi Linear (Kimi Team 2025)                      | §9 to §11      |
| MHLA (MHLA, 2026)                                 | §1             |
| Gated DeltaNet-2 (Gated DeltaNet-2, 2026)         | §5, §8 to §11  |
| Vision-TTT (Kong et al. 2026)                     | §10            |

The papers on the Swin Transformer and FlashAttention are cited as background and were not read for this lecture. Mamba-3, which the GDN-2 paper also compares, is not treated. The papers write the state in different ways. We use $d_v$ rows and $d_k$ columns, as in DeltaNet. KDA and GDN-2 use the transposed matrix, and GLA writes vectors as rows.

## References

- Dao and Gu 2024. Transformers are SSMs. https://arxiv.org/abs/2405.21060
- Dao et al. 2022. FlashAttention. https://arxiv.org/abs/2205.14135
- Gated DeltaNet-2, 2026. Gated DeltaNet-2. https://arxiv.org/abs/2605.22791
- Han et al. 2024. Demystify Mamba in Vision. https://arxiv.org/abs/2405.16605
- Katharopoulos et al. 2020. Transformers are RNNs. https://arxiv.org/abs/2006.16236
- Kimi Team 2025. Kimi Linear. https://arxiv.org/abs/2510.26692
- Kong et al. 2026. Vision-TTT: Efficient and Expressive Visual Representation Learning with Test-Time Training. https://arxiv.org/abs/2603.00518
- Liu et al. 2021. Swin Transformer. https://arxiv.org/abs/2103.14030
- MHLA, 2026. MHLA. https://arxiv.org/abs/2601.07832
- Yang et al. 2023. Gated Linear Attention Transformers with Hardware-Efficient Training. https://arxiv.org/abs/2312.06635
- Yang et al. 2024a. Gated Delta Networks. https://arxiv.org/abs/2412.06464
- Yang et al. 2024b. Parallelizing Linear Transformers with the Delta Rule over Sequence Length. https://arxiv.org/abs/2406.06484
