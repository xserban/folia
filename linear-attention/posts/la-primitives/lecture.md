# Linear attention for vision: update rules, scan orders, and attention maps

Source: https://xserban.github.io/folia/linear-attention/posts/la-primitives/ · Version 0.21 (2026-12-14) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Han et al. 2024, Table 5], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*One head throughout. Vectors are columns.*

## Introduction

A Vision Transformer reads an image by cutting it into small square patches and turning each patch into a vector, called a token. Its layers then alternate between two jobs: mixing information *across* tokens, so that each patch can take into account the rest of the image, and processing each token *on its own*. Attention is the layer that does the mixing, which is why it is called the model’s token mixer.

The cost of attention grows with the square of the number of tokens. For classifying a 224 × 224 photograph this hardly matters, since a Vision Transformer with 16-pixel patches sees only 196 tokens. It matters as soon as a task needs fine spatial detail or more dimensions: segmentation and detection at high resolution, dense features at a small stride, video, and volumetric scans such as CT. There the number of tokens reaches tens or hundreds of thousands, and attention dominates the cost of the model.

**Token counts in vision.** The token count is the product of the grid sizes, so it grows with every added dimension and every halving of the patch size. Some reference points:

- *Large images.* Segmentation models work at high resolution. MILA’s (Mamba-Inspired Linear Attention) operation counts for the ADE20K benchmark, for example, are computed with input resolution of 512 × 2048 [Han et al. 2024, Table 5]. With 16-pixel patches that is 32 × 128 = 4,096 tokens. Dense features at stride 4 give 16 times as many.
- *Video.* Time is a third axis. In the video experiments of MHLA (Multi-Head Linear Attention), 81-frame videos at 480 × 800 resolution correspond to a sequence length of 31,500 tokens [MHLA, 2026, Section 5.3 Video Generation], a regime in which the authors note that quadratic attention becomes prohibitively slow [MHLA, 2026, Section 5.3 Video Generation].
- *Volumes.* A CT or MRI scan adds depth instead of time: a 512 × 512 × 300 volume cut into 16³ cubes gives 32 × 32 × 19 = 19,456 tokens (300/16 = 18.75, so the 300 slices are padded to 304), and 8³ cubes give eight times as many.

Vision models have met this cost in four broad ways, which can be combined. The module reviews only the last.

1.  **Use fewer tokens.** Larger patches, downsampling, or training on crops and tiles instead of whole images and volumes, as 3D segmentation commonly does. The price is resolution or context.
2.  **Restrict who attends to whom.** Local windows, as in the Swin Transformer (Liu et al. 2021), or attention to a spatially reduced set of keys, as in the Pyramid Vision Transformer (Wang et al. 2021). The cost becomes linear in the number of tokens, but each token sees only part of the image in one layer.
3.  **Compute exact attention faster.** Kernels such as FlashAttention (Dao et al. 2022) avoid storing the full table of attention scores, which removes the memory problem, but the number of operations stays quadratic.
4.  **Change the mixer.** Replace attention by a mixer whose cost is linear in the number of tokens and that still connects every token to every other. In MILA’s account, Mamba was applied to vision motivated by its potential for modeling high-resolution images [Han et al. 2024, Section 2 Related Works].

In practice the last option is often combined with ordinary attention rather than replacing it. In Mamba2D’s hybrid model (the small M2D-N), for instance, at 2048 × 2048 input, a model with two Mamba2D stages and two attention stages runs at 22.5 images per second [Mamba2D, 2024, Table 6] against 6.0 for an all-attention model [Mamba2D, 2024, Table 6], on one RTX 5090 GPU.

Three closely related lines of work offer a mixer whose cost is linear in the number of tokens.

- **Kernel linear attention** removes the softmax from attention, so that attention can be computed through a fixed-size summary of all keys and values (Katharopoulos et al. 2020). Sections 1 and 2 explain what this means.
- **State-space models**, Mamba and its successors, were developed as recurrent sequence models. Mamba-2 shows that its layer, called SSD (state space duality), is a form of masked attention: SSD multiplies the logits matrix by an input-dependent 1-semiseparable mask [Dao and Gu 2024, Section 10.3 (Linear) Attention] (the logits are the attention scores, and the mask multiplies each score by the product of per-token decay factors between the two tokens, Section 3a). From the vision side, Han et al. find that the selective state-space model resembles linear attention with an additional input gate, forget gate, and shortcut [Han et al. 2024, Section 4.1 Interpreting Selective State Space Model as Linear Attention].
- **Delta-rule models** (DeltaNet, Gated DeltaNet, Kimi Delta Attention, Gated DeltaNet-2) change how the summary is updated, so that it can overwrite what it stores. In Gated DeltaNet, the gating term enables adaptive memory management, while the delta update structure facilitates effective key-value association learning [Yang et al. 2024, Section 3.1 Formulation: Gated Delta Rule]. They have been scaled to large language models such as Kimi Linear (Kimi Team 2025), and the most recent, Gated DeltaNet-2, sets its predecessors side by side in one table of update rules (Gated DeltaNet-2, 2026).

All of these mixers share one update rule. Each keeps a small table of numbers of fixed size, the *state*, writes every token into it and reads every query out of it. They differ only in how the state fades, what it erases, and what it writes. This module develops that view and then asks what changes when the tokens are the patches of an image or a volume rather than a sequence. Two problems appear there. First, the update rule reads tokens in an order, and any order that lines up the patches of an image separates neighbouring pixels. Second, a fixed-size summary produces attention that cannot focus, which the authors of MHLA call global context collapse [MHLA, 2026, Section 3.2 Global Context Collapse, ‘Loss of sparsity’].

**Scope.** The module is built on eight papers, read in full and listed at the end. Its claims are limited to what those papers show. Most of the evidence for the delta-rule family comes from language modelling and synthetic recall tasks, not from vision, and we say so where it matters. Medical imaging is left for a later note.

**Overview.** The background section explains what attention computes and what the softmax does, on a small example image used throughout. Section 1 explains why attention is quadratic and how removing the softmax makes it linear. Section 2 reads the resulting summary as a memory with two limits, and Section 3 builds the family of update rules as fixes to them. Sections 4 and 5 turn to images: the order in which a recurrence reads the patches, and the diffuse attention maps of a fixed-size summary. Section 6 summarises the evidence. Takeaways, open problems, questions, and cards for each paper follow.

## Background: attention and the softmax

*Skip this section if you know how attention and the softmax work.*

**In short.** Attention lets every patch build a new description of itself as an average of all patches, giving more weight to the more relevant ones. Relevance is measured by a score for every pair of patches. The softmax turns a patch’s scores into weights: the weights are positive, add up to one, and favour the best matches strongly. Three scores of 2, 1, and 0, for example, become weights of 0.67, 0.24, and 0.09. Doubling the scores sharpens the weights to 0.87, 0.12, and 0.02, and halving them flattens the weights to 0.51, 0.31, and 0.19. Figure 1 shows this on the picture.

**The running example.** Figure 1 shows a small synthetic picture of 64 × 64 pixels: sky, a sun, a house, and grass. Cut into 8-pixel patches, it becomes a grid of 8 × 8 = 64 tokens.

**Attention as a weighted average.** Attention gives each token a new value that is an average of the values of all tokens, itself included, each weighted by how *relevant* that token is. A patch of sky should mostly gather information from other sky; a patch on the edge of the roof, from the roof and the wall below it. The output for token $t$ is

$$
\bm{o}_t = \sum_{s=1}^{N} w_{ts}\, \bm{v}_s , \qquad w_{ts} \ge 0, \quad \sum_{s} w_{ts} = 1 ,
$$

where $N$ is the number of tokens, $\bm{v}_s$ is the *value* of token $s$ (what it passes on) and $w_{ts}$ is the weight that token $t$ gives to token $s$.

**Queries, keys, and values.** Each token produces two more vectors: a *query* $\bm{q}_t$, which describes what it is looking for, and a *key* $\bm{k}_s$, which describes what it offers. Queries, keys, and values are computed from the token by three learned linear maps. The relevance of $s$ to $t$ is the dot product of a query with a key, the *score*

$$
\text{score}_{ts} = \bm{q}_t^\top \bm{k}_s / \sqrt{d_k},
$$

where $d_k$ is the dimension of queries and keys, and dividing by $\sqrt{d_k}$ keeps the scores in a moderate range.

**The softmax.** Scores can be any real numbers, positive or negative, and they do not add up to anything in particular. The softmax turns them into weights: it takes the exponential of each score and divides by the sum of all of them,

$$
w_{ts} = \frac{\exp(\text{score}_{ts})}{\sum_{j=1}^{N} \exp(\text{score}_{tj})} .
$$

The weights are then positive and add up to one, so the output is a true average. The exponential also stretches the differences between scores, so a token can concentrate on the few tokens that score highest. Three scores of 2, 1, and 0 become weights of 0.67, 0.24, and 0.09. Halve the scores to 1, 0.5, and 0, and the weights flatten to 0.51, 0.31, and 0.19. Double them to 4, 2, and 0, and they sharpen to 0.87, 0.12, and 0.02. Multiplying the scores by a constant therefore works like a focus control, often described as a *temperature*.

**Figure 1.** Attention on the running example. Click a patch to make it the query. Every other patch is shaded by the weight the query gives it. The temperature divides all scores before the softmax. *Try:* before clicking the sun, guess where its weight will go. Then raise the temperature and watch the weights spread over the whole picture, or lower it until the weight sits on the few patches most similar to the query. The scores here come from the colour and position of each patch, a stand-in for the learned queries and keys of a trained model.

## 1. The quadratic cost of softmax attention

**In short.** To compute its weights, each patch must score every other patch, because the softmax takes the exponential of each pair’s score, and that cannot be split exactly into a small part for each patch of the pair. For $N$ patches that is $N \times N$ scores, so doubling the side of an image multiplies the patches by four and the scores by sixteen. If the softmax is replaced by a simpler similarity that splits into one part for the query and one for the key, all keys and values can be summarised once in a small table, and each patch reads that table instead of scoring every other patch. The cost then grows with $N$, not with $N^2$.

**Number of scores.** Each token needs one score for every token, so $N$ tokens need $N^2$ scores. For the running example (the 8 × 8 patch grid of the primer, $N = 64$) that is 64 × 64 = 4,096. For a 1024 × 1024 image with 16-pixel patches it is 4,096 tokens and about 16.8 million scores, in every attention head of every layer. Doubling the side of the image multiplies the tokens by four and the scores by sixteen.

**The softmax in matrix form.** Once the weights are known, the weighted average is cheap. The cost lies in computing the weights. In matrix form, softmax attention computes

$$
\mathbf{O} = \operatorname{softmax}\!\big(\mathbf{Q}\mathbf{K}^\top / \sqrt{d_k}\big)\, \mathbf{V},
$$

where

- $\mathbf{Q}, \mathbf{K} \in \mathbb{R}^{N \times d_k}$ and $\mathbf{V} \in \mathbb{R}^{N \times d_v}$ stack the queries, keys, and values of all tokens as rows.
- $\mathbf{Q}\mathbf{K}^\top$ is the $N \times N$ table of scores, and the softmax is applied to each row.

One property of the softmax forces the whole table to be built: the exponential is applied to each score separately, $\exp(\bm{q}_t^\top \bm{k}_s)$, and this cannot be split, with a finite feature map, into a part that depends only on the query and a part that depends only on the key. (The denominator, a sum over *all* $N$ scores of the query, is not the cause: linear attention below has the same kind of denominator and needs no table.) So the keys cannot be combined with the values before a query arrives. Every query must meet every key: $N^2$ scores at a cost of order $N^2 d$, for $d = d_k = d_v$. Memory-efficient kernels avoid storing the table, but they still compute it.

**Linear attention.** Suppose the exponential is replaced by a similarity that *does* split: $\phi(\bm{q})^\top \phi(\bm{k})$, where $\phi$ is a fixed feature map that turns a vector into $d_\phi$ non-negative features. The weights are then

$$
w_{ts} = \frac{\phi(\bm{q}_t)^\top \phi(\bm{k}_s)}{\sum_j \phi(\bm{q}_t)^\top \phi(\bm{k}_j)},
$$

still non-negative and adding up to one whenever the denominator is positive, as it always is for a strictly positive map such as elu + 1, but without the exponential. Now the order of the products can be changed. Without normalisation, attention with a split similarity has the shape $\big(\phi(\mathbf{Q})\phi(\mathbf{K})^\top\big)\mathbf{V}$, with $\phi$ applied to each row: build the $N \times N$ table first, then use it on the values, as softmax attention must. Because the similarity splits, it can also be computed as $\phi(\mathbf{Q})\big(\phi(\mathbf{K})^\top\mathbf{V}\big)$: combine keys and values into a $d_\phi \times d_v$ summary first, then let each query read it. Figure 2 draws the two orders to scale.

**Figure 2.** The same product, computed in two orders, with every matrix drawn to scale for head size $d = 16$. Step through to see which product is formed at each stage, and drag the number of tokens $N$. *Try:* at $N = 16$ the two intermediate results have the same size. At $N = 64$, the running example, the $N \times N$ table of the first order is 16 times larger than the summary of the second, and at $N = 256$ it is 256 times larger. The second order is only possible once the softmax is gone.

With the feature map written out, the output is

$$
\bm{o}_t = \frac{\sum_s \bm{v}_s\, \phi(\bm{k}_s)^\top \phi(\bm{q}_t)}{\sum_j \phi(\bm{k}_j)^\top \phi(\bm{q}_t)}
= \frac{\Big(\sum_s \bm{v}_s \phi(\bm{k}_s)^\top\Big)\, \phi(\bm{q}_t)}{\Big(\sum_j \phi(\bm{k}_j)\Big)^{\!\top} \phi(\bm{q}_t)} ,
$$

where

- $\phi : \mathbb{R}^{d_k} \to \mathbb{R}^{d_\phi}$ maps queries and keys to non-negative features. We take $d_\phi = d_k$, as for elementwise maps such as elu + 1.
- The bracket in the numerator is a $d_v \times d_k$ matrix, the summary (the transpose of the $d_k \times d_v$ product $\phi(\mathbf{K})^\top\mathbf{V}$ above, since vectors are now written as columns), and the bracket in the denominator a $d_k$-vector. Neither depends on $t$.

Katharopoulos et al. rewrite self-attention as a linear dot product of kernel feature maps and use the associativity of matrix products to make its cost linear in the number of tokens [Katharopoulos et al. 2020, Abstract]. The two brackets are built once and reused for every query, so the cost falls from order $N^2 d$ to order $N d_k d_v$. The paper notes that the sums over keys are computed once and reused for every query [Katharopoulos et al. 2020, Section 3.2 Linearized Attention], and that the only property the similarity needs, for the result to be an attention, is that it is non-negative [Katharopoulos et al. 2020, Section 3.2 Linearized Attention]. Its experiments use $\phi(x) = \mathrm{elu}(x) + 1$, which is positive everywhere; elu was preferred to relu so that gradients are not zero for negative inputs [Katharopoulos et al. 2020, Section 3.2 Linearized Attention, ‘3.2.1 Feature Maps and Computational Cost’].

With a map such as elu + 1 this is a change of model, not an approximation of softmax attention. The exponential kernel has an infinite-dimensional feature map, so exact softmax attention cannot be linearised this way [Katharopoulos et al. 2020, Section 3.2 Linearized Attention, ‘3.2.1 Feature Maps and Computational Cost’]. Random-feature maps take the other route: Mamba-2’s survey of feature maps describes Performer’s positive random features, chosen so that the kernel elements are positive-valued and provably approximate the softmax attention [Dao and Gu 2024, Section 4.1 The Attention Framework, ‘4.1.3 Kernel Attention’]. Linear attention gives up the softmax, and with it the stretching of differences that lets a token focus. Sections 3 and 5 are about what losing it costs and how later designs win part of it back.

> **Summary.** The quadratic cost comes from applying the exponential to each query–key score before the scores meet the values. Without the exponential the product can be regrouped around a fixed-size summary of all keys and values.

**Cost at image resolutions.** Per head and per layer, softmax attention costs about $4N^2 d$ floating-point operations (FLOPs) for the scores and the weighted sum, and linear attention about $4 N d^2$ (with $d_k = d_v = d$). The count is ours: a product of an $a \times b$ and a $b \times c$ matrix takes $abc$ multiplications and as many additions, $2abc$ FLOPs, so $\mathbf{Q}\mathbf{K}^\top$ and the weighted sum cost $2N^2d$ each, and $\phi(\mathbf{K})^\top\mathbf{V}$ and the reads $2Nd^2$ each. The ratio is $N/d$, so the two are equal at $N \approx d$, and linear attention is cheaper by a factor $N/d$ beyond that (for plain linear attention; Section 6 gives the crossover for the delta-rule kernels). With $d = 64$ (these sizes are illustrative):

| Input                             | Patch / stride | Tokens $N$        | Softmax / linear cost |
|-----------------------------------|----------------|-----------------------|-----------------------|
| 224 × 224 image                   | 16             | 14 × 14 = 196         | 3×                    |
| 1024 × 1024 image                 | 16             | 64 × 64 = 4,096       | 64×                   |
| 1024 × 1024 image, dense features | 4              | 256 × 256 = 65,536    | 1,024×                |
| 128³ volume                       | 8³             | 16³ = 4,096           | 64×                   |
| 512 × 512 × 300 CT volume         | 16³            | 32 × 32 × 19 = 19,456 | 304×                  |

At ImageNet resolution the difference is small, and a well-optimised softmax kernel may well be faster in practice. The gap opens at the resolutions used for dense prediction and for volumes: at 65,536 tokens, one softmax head in one layer already computes $65{,}536^2 \approx 4.3 \times 10^9$ scores.

**Memory and reach.** Operation counts do not show memory. The table below adds, per head and per layer, the largest intermediate result each form holds and what one token sees in one layer (ours: $d_k = d_v = d$, a window of $W \times W$ patches, chunks of $C$ tokens, and scalar decay for the chunked form of Section 3f).

| Form                                     | FLOPs   | Largest intermediate                                          | Each token sees           |
|------------------------------------------|---------|---------------------------------------------------------------|---------------------------|
| Softmax, table stored                    | $4N^2d$ | $N \times N$ score table                                           | all tokens                |
| Softmax, FlashAttention                  | $4N^2d$ | nothing larger than the $N \times d$ inputs                        | all tokens                |
| Windowed softmax, as in Swin             | $4NW^2d$ | a $W^2 \times W^2$ table per window, $NW^2$ scores in all             | its window                |
| Linear, non-causal                       | $4Nd^2$ | the $d \times d$ summary                                           | all tokens                |
| Linear, recurrent (causal, at inference) | $4Nd^2$ | the $d \times d$ state                                             | itself and earlier tokens |
| Linear, chunked (causal)                 | $4Nd^2 + 4NCd$ | $N/C$ chunk states of $d \times d$ and a $C \times C$ table per chunk | itself and earlier tokens |

**Figure 3.** Cost calculator. Choose an input and a head dimension. The plot shows the operation count of both kinds of attention against $N$ on log axes, with the crossover at $N \approx d$. Notice how far to the right of the crossover high-resolution images and volumes sit. These are operation counts, not running times: the time also depends on memory traffic and on how well each method uses the GPU.

## 2. Linear attention as a fixed-size memory

**In short.** That summary is a memory of fixed size: a small table that every token writes into and every query reads from. Figure 4 stores colours in it. It has two limits. It only adds, so it never forgets and cannot replace what it stored under a key. And it has a fixed width, so once it holds more items than it has directions to keep them apart, the items blur into each other.

We write the summary of Section 1 as

$$
\mathbf{S}_t = \sum_{s \le t} \bm{v}_s\, \phi(\bm{k}_s)^\top \in \mathbb{R}^{d_v \times d_k},
\qquad
\bm{o}_t = \mathbf{S}_t\, \phi(\bm{q}_t) \;\; (\text{before normalisation}),
$$

where the sum runs over the tokens up to $t$, as in a causal model, which reads tokens in order and lets each see only itself and those before it. Then $\mathbf{S}_t$ can be updated one token at a time, starting from an empty memory $\mathbf{S}_0 = \mathbf{0}$:

$$
\mathbf{S}_t = \mathbf{S}_{t-1} + \bm{v}_t\, \phi(\bm{k}_t)^\top .
$$

This is a recurrent network whose state is a matrix. Katharopoulos et al. show that any transformer layer with causal masking, once linearised in this way, can be written as a model that updates an internal state and predicts an output, that is, as an RNN [Katharopoulos et al. 2020, Section 3.4 Transformers are RNNs]. With a finite feature map this state has a fixed size. A softmax layer would need the growing set of all past keys and values as its state. At inference the model keeps the outer-product matrix as its state and updates it at every step like a recurrent network [Katharopoulos et al. 2020, Section 3.3 Causal Masking, ‘3.3.2 Training and Inference’], so the cost per token is constant, whatever the length of the sequence. For a non-causal model, such as a vision encoder, the sum runs over all $N$ tokens and every query reads the same $\mathbf{S}$.

**A memory of key–value pairs.** $\mathbf{S}$ can be read as an associative memory, a store in which each item is filed under a key. Writing the pair $(\bm{k}, \bm{v})$ adds the outer product $\bm{v}\bm{k}^\top$. Reading with a query $\bm{q}$ returns $\mathbf{S}\bm{q}$. To keep the algebra simple, drop $\phi$ for a moment and take keys of length one. If the keys written so far are orthonormal, reading with one of them returns exactly its value, since $\mathbf{S}\bm{k}_i = \sum_s \bm{v}_s (\bm{k}_s^\top \bm{k}_i) = \bm{v}_i$. A $d_k$-dimensional space holds at most $d_k$ orthonormal keys, though. Beyond that, some keys must overlap, and a read along such a key returns its value plus a mixture of the values whose keys it overlaps. With $\phi$ put back and a strictly positive feature map such as elu + 1, no two feature vectors are orthogonal at all (all their entries are positive, so every dot product is), and once two items are stored every read mixes.

Figure 4 makes this concrete with the smallest memory that shows it: keys are arrows in a plane ($d_k = 2$) and values are colours ($d_v = 3$, the red, green, and blue intensities). Reading a key returns a colour, so interference is visible as a colour that has been mixed with others.

**Figure 4.** A memory of colours. Each step writes one colour under one key, drawn as an arrow. The table shows, for every key written so far, the colour stored and the colour read back. *Try:* step through the writes. The first two keys are at right angles, and both colours come back exactly. The third key points between them: from then on every read returns a blend. At step 4 the first key is written again with a new colour, and plain linear attention returns the sum of the old and new colours, plus part of the third colour, whose key overlaps the first. Switch to the delta rule (Section 3) to see the old colour replaced instead. Keys and values are set by hand here. In a model they are computed from each token.

Two limits follow.

1.  **The memory only adds.** Every outer product is added to the state and none is removed [Gated DeltaNet-2, 2026, Section 2.1 Linear attention as a recurrent state], so old associations stay until they are drowned out by new ones. Writing a new value under an existing key does not replace the old value. The read returns their sum.
2.  **The memory has a fixed size.** $\mathbf{S}$ has $d_v d_k$ entries, whatever $N$ is. For a 256 × 256 token grid and $d = 64$, the information of 65,536 tokens must pass through $64 \times 64 = 4{,}096$ numbers per head. Softmax attention keeps all keys and values instead. How much a model can recall therefore depends on the size of its state. Mamba-2’s authors make this point for associative recall tasks, in which a model must return the value paired with a key seen earlier: associative recall tasks are challenging for SSMs, which must memorize all relevant information into their recurrent state [Dao and Gu 2024, Figure 8].

**The normaliser.** The denominator $\big(\sum_j \phi(\bm{k}_j)\big)^\top \phi(\bm{q}_t)$ is kept by the same kind of recurrence, $\bm{n}_t = \bm{n}_{t-1} + \phi(\bm{k}_t)$ with $\bm{n}_0 = \bm{0}$, so that $\bm{o}_t = \mathbf{S}_t\phi(\bm{q}_t) / \bm{n}_t^\top\phi(\bm{q}_t)$. It is part of Katharopoulos et al.’s formulation, and the papers we read disagree on whether to keep it. In language modelling, Mamba-2’s authors report that adding such a normalising denominator introduced instabilities for most feature-map variants [Dao and Gu 2024, Section 9.4 Architecture Ablations, ‘9.4.3 Attention Kernel Approximations’], and Mamba-2 normalises the output with a norm layer instead. In vision, Han et al. find the opposite: removing the attention normalisation from a Swin-T linear-attention baseline lowered its ImageNet top-one accuracy from 77.6 to 72.4 [Han et al. 2024, Section 5.2 Empirical Analysis of the Differences]. The settings differ (causal language models against a non-causal image classifier), so the two results do not contradict each other directly.

## 3. A family of update rules

**In short.** The newer methods keep the same memory and change how it is written. Some let it forget a little at every step. Some correct what is stored under a key instead of adding to it. Later ones do both, with a separate forgetting rate for each column and separate controls for erasing and writing. They form one family with two branches, one that forgets and one that corrects: Gated DeltaNet joins the two, each later method adds one more control, and the newest, Gated DeltaNet-2, contains all the others as special cases.

Section 2 ended with a memory that only adds and has a fixed size. The methods in this section keep the fixed size, which is what keeps their cost linear, and change only the rule by which the memory is updated. We call each such update rule a *primitive*. Three operations are enough to describe all of them:

- *Decay*: before writing, multiply the memory by a number slightly below one, so that everything stored grows a little weaker.
- *Erase*: before writing under a key, remove what the memory currently holds under that key.
- *Write*: add the new value under the key, as before.

How strongly each operation acts is set by *gates*: numbers between 0 and 1 that the layer computes from the current token. A decay gate near 1 means “keep almost everything”; near 0, “clear the memory”. Because the gates depend on the token, the layer can decide, token by token, when to forget and what to overwrite. Figure 5, after Table 1, shows every primitive on the colour memory of Section 2. In equations, all of them fit one template:

$$
\mathbf{S}_t \;=\; \underbrace{\mathbf{S}_{t-1}\,\mathbf{D}_t}_{\text{decay}}\;\underbrace{\big(\mathbf{I} - \bm{e}_t \bm{k}_t^\top\big)}_{\text{erase}} \;+\; \underbrace{\bm{z}_t\,\bm{k}_t^\top}_{\text{write}},
\qquad \bm{o}_t = \mathbf{S}_t\,\bm{q}_t ,
$$

where

- $\mathbf{D}_t$ is a diagonal $d_k \times d_k$ decay: how much of the memory survives from one token to the next.
- $\bm{e}_t$ is the erase direction: what is removed along the current key before writing.
- $\bm{z}_t$ is what is written along the current key.
- From here on, $\bm{q}_t$ and $\bm{k}_t$ are the query and key after the model’s own feature map and normalisation, and we drop $\phi$. In Gated DeltaNet, for example, q, k and v are generated through linear projection, short convolution and SiLU, with L2 normalization applied to q and k for training stability [Yang et al. 2024, Section 3.4 Gated Delta Networks and Hybrid Models, ‘Token mixer block’], and its ablation found L2 normalization to be essential for optimal performance, though the choice of feature map was less influential [Yang et al. 2024, B.2 Ablation Study].
- The read-out $\bm{o}_t = \mathbf{S}_t\bm{q}_t$ is linear and has no normaliser. With L2-normalised queries and keys whose entries can be negative (SiLU outputs can be), the weight a query gives an earlier token in the additive rows of Table 1, $\bm{q}_t^\top\bm{k}_s$ times the decays between them, can be negative, and the weights need not add up to one: the output is no longer an average.

Each primitive is a choice of $\mathbf{D}_t$, $\bm{e}_t$, and $\bm{z}_t$:

| Primitive                  | Decay $\mathbf{D}_t$ | Erase $\bm{e}_t$ | Write $\bm{z}_t$ | Update   |
|----------------------------|----------------|----------------|----------------|----------|
| Linear attention           | $\mathbf{I}$       | $\bm{0}$       | $\bm{v}_t$       | $\mathbf{S}_{t-1} + \bm{v}_t\bm{k}_t^\top$ |
| Mamba-2                    | $\alpha_t \mathbf{I}$       | $\bm{0}$       | $\bm{v}_t$       | $\alpha_t\mathbf{S}_{t-1} + \bm{v}_t\bm{k}_t^\top$ |
| DeltaNet                   | $\mathbf{I}$       | $\beta_t\bm{k}_t$       | $\beta_t\bm{v}_t$       | $\mathbf{S}_{t-1}(\mathbf{I}-\beta_t\bm{k}_t\bm{k}_t^\top) + \beta_t\bm{v}_t\bm{k}_t^\top$ |
| Gated DeltaNet             | $\alpha_t \mathbf{I}$       | $\beta_t\bm{k}_t$       | $\beta_t\bm{v}_t$       | $\alpha_t\mathbf{S}_{t-1}(\mathbf{I}-\beta_t\bm{k}_t\bm{k}_t^\top) + \beta_t\bm{v}_t\bm{k}_t^\top$ |
| Kimi Delta Attention (KDA) | $\mathrm{Diag}(\bm{a}_t)$       | $\beta_t\bm{k}_t$       | $\beta_t\bm{v}_t$       | $\mathbf{S}_{t-1}\mathrm{Diag}(\bm{a}_t)(\mathbf{I}-\beta_t\bm{k}_t\bm{k}_t^\top) + \beta_t\bm{v}_t\bm{k}_t^\top$ |
| Gated DeltaNet-2           | $\mathrm{Diag}(\bm{a}_t)$       | $\bm{b}_t\odot\bm{k}_t$       | $\bm{w}_t\odot\bm{v}_t$       | $\mathbf{S}_{t-1}\mathrm{Diag}(\bm{a}_t)(\mathbf{I}-(\bm{b}_t\odot\bm{k}_t)\bm{k}_t^\top) + (\bm{w}_t\odot\bm{v}_t)\bm{k}_t^\top$ |

*Table 1. The family as one update, in this module’s notation ($\mathbf{S} \in \mathbb{R}^{d_v \times d_k}$). Rows 2–6 follow the unification table of Gated DeltaNet-2 (Gated DeltaNet-2, 2026), transposed. The first row is Section 2’s update. All gates are computed from the current token: $\alpha_t \in (0,1]$, $\beta_t \in [0,1]$, $\bm{a}_t \in (0,1]^{d_k}$, $\bm{b}_t \in [0,1]^{d_k}$, $\bm{w}_t \in [0,1]^{d_v}$.*

How the gates are computed differs between papers. In GDN-2, the layer produces the two gates with independent projections of the token representation [Gated DeltaNet-2, 2026, Section 3.1 Decoupling erase and write], each through a sigmoid, $\bm{b}_t = \sigma(\mathbf{W}_b\bm{x}_t)$ and $\bm{w}_t = \sigma(\mathbf{W}_w\bm{x}_t)$, where $\bm{x}_t$ is the token. The decay is computed through its logarithm, $\bm{g}_t = -c\,\mathrm{softplus}(\mathbf{W}_f\bm{x}_t + \bm{\delta})$ and $\bm{a}_t = \exp(\bm{g}_t)$, with a bias $\bm{\delta}$ per key channel and a positive scalar $c$ per head, the paper’s $\exp(\mathbf{a})$, broadcast across the key channels [Gated DeltaNet-2, 2026, C.1 Layer parameterization]. Since softplus is positive, $\bm{g}_t < 0$ and every decay lies in $(0,1)$. In practice this decay activation is computed in fp32 before the kernel consumes it, which avoids precision loss in the cumulative log-decay [Gated DeltaNet-2, 2026, Section 3.1 Decoupling erase and write] (Section 3f).

The table splits into two groups. In the words of the authors of Gated DeltaNet-2 (GDN-2), Mamba-2 and Mamba-3 add gated key-value correlations to a decayed state, while DeltaNet, Gated DeltaNet, KDA, and Gated DeltaNet-2 instead write a delta residual [Gated DeltaNet-2, 2026, Table 1] (Mamba-3 is a later state-space model that this module does not cover). The first group can only forget; the second can also correct. We take the rows in order, because each one answers a failure of the one before.

**Figure 5.** The family on the colour memory. Two keys at right angles are each written twice: red then green under k1, blue then yellow under k2. Choose an update rule and step through the four writes. *Try:* linear attention returns old and new colours mixed under both keys. Decay (Mamba-2) dims the older writes but still mixes. The delta rule returns the latest colours exactly. Gated DeltaNet returns them too, dimmed by α for every write since. KDA, with one decay per key direction, keeps one colour and lets the other fade. At the research level, GDN-2’s erase gate can be set per key direction and its write gate per colour. The keys are at right angles here, so the interference of Figure 4 does not occur. Gates are set by hand, where a model computes them from each token.

### 3a. Mamba-2: one decay for the whole memory

The simplest way to stop the memory filling up is to shrink it before each write by a scalar $\alpha_t \in (0,1]$ computed from the current token:

$$
\mathbf{S}_t = \alpha_t \mathbf{S}_{t-1} + \bm{v}_t\bm{k}_t^\top
\qquad\Longrightarrow\qquad
\mathbf{S}_t = \sum_{j \le t} \Big(\prod_{r=j+1}^{t} \alpha_r\Big)\, \bm{v}_j\bm{k}_j^\top .
$$

Unrolled, as on the right, an item written $m$ tokens ago is weighted by the product of the $m$ gates since, $\alpha^m$ for a constant gate. Mamba-2 is this update, and its authors derive it from state-space models and show that its parallel form is masked attention: each attention weight is multiplied by a mask entry, the product of the gates between the two tokens, where the mask entries are cumulative products of input-dependent scalars bounded in [Dao and Gu 2024, Section 2.4 Overview: Structured State Space Duality, ‘Dual (Quadratic) Form’] $[0, 1]$.

In state-space terms, MILA’s authors analyse Mamba (which is Mamba-1 in our terms), whose decay gives every element of the hidden state its own factor between 0 and 1 [Han et al. 2024, Section 4.1 Interpreting Selective State Space Model as Linear Attention]. They match Mamba’s hidden state to $\mathbf{S}$, its input matrix $\mathbf{B}$ to the key, its input $\bm{x}$ to the value and its output matrix $\mathbf{C}$ to the query, and conclude that selective SSM can be viewed as a special variation of linear attention [Han et al. 2024, Section 4.1 Interpreting Selective State Space Model as Linear Attention]; selective means that the decay and the write are computed from each input. Mamba-2 also has a step size $\Delta_t$, computed from the token: its discrete decay and input matrix are not directly learned but generated from underlying parameters [Dao and Gu 2024, Section 2.1 Structured State Space Models, ‘Continuous-time Models’] together with $\Delta_t$, so $\Delta_t$ sets the decay and also scales the write. The paper leaves it out of its equations, for simplifying exposition and notation [Dao and Gu 2024, Section 2.1 Structured State Space Models, ‘Continuous-time Models’], and so do we: $\Delta_t$ is absorbed into $\bm{k}_t$. MILA calls the Mamba-1 form of this factor, one step per channel, an input gate (Section 4).

Mamba-1 had a separate decay for every channel. Mamba-2 restricts it on purpose: the state transition is further simplified from diagonal to scalar times identity structure [Dao and Gu 2024, Section 2.4 Overview: Structured State Space Duality, ‘Recurrent (Linear) Form’], which trades off this expressivity for improved hardware efficiency [Dao and Gu 2024, Section 10.1 State Space Models, ‘Structure’]: with a scalar decay, most of the work becomes matrix multiplication (Section 3f).

One rate means every stored item fades at the same speed, whether or not it is still needed. The Gated DeltaNet authors point out that Mamba-2’s gate uniformly decays all key-value associations at each time step by a dynamic ratio [Yang et al. 2024, Section 1 Introduction], and on a passkey-retrieval task with 1.3B-parameter models, Mamba2 degrades significantly beyond 2K sequences since it decays historical information too quickly [Yang et al. 2024, Section 3.2 Case study: Single Needle in a Haystack (S-NIAH), ‘Decay hurts memory retenti…].

### 3b. DeltaNet: the delta rule

Decay makes room by forgetting everything a little. The delta rule makes room by replacing what is stored under the current key. Before writing $\bm{v}_t$, the layer reads what the memory currently returns for $\bm{k}_t$, namely $\mathbf{S}_{t-1}\bm{k}_t$, and writes only the difference:

$$
\mathbf{S}_t = \mathbf{S}_{t-1} - \beta_t\big(\mathbf{S}_{t-1}\bm{k}_t - \bm{v}_t\big)\bm{k}_t^\top ,
$$

which is the DeltaNet row of Table 1 rearranged. Here $\beta_t \in [0,1]$ is a write strength. The rows below all keep this *correction* step and change what is done to the memory before it. Written in their two-step form, 3b is the case $\tilde{\mathbf{S}}_t = \mathbf{S}_{t-1}$, with no decay. In DeltaNet with a unit-norm key, a write strength of 1 overwrites the association stored at that key, and a strength of 0 leaves it unchanged [Gated DeltaNet-2, 2026, Section 2.2 Forgetting and overwriting]. In general (ours), multiplying the update by $\bm{k}_t$ gives the read-back $\mathbf{S}_t\bm{k}_t = \mathbf{S}_{t-1}\bm{k}_t - \beta_t\big(\mathbf{S}_{t-1}\bm{k}_t - \bm{v}_t\big)\lVert\bm{k}_t\rVert^2 = \big(1-\beta_t\lVert\bm{k}_t\rVert^2\big)\,\mathbf{S}_{t-1}\bm{k}_t + \beta_t\lVert\bm{k}_t\rVert^2\,\bm{v}_t$, a blend of the old and the new value (a convex one when $\beta_t\lVert\bm{k}_t\rVert^2 \le 1$, as for unit keys) that is exactly $\bm{v}_t$ for a unit key and $\beta_t = 1$. The edit acts along all of $\bm{k}_t$, so an association stored under another key that overlaps $\bm{k}_t$ loses part of its component along $\bm{k}_t$ too. The same equation can also be read as learning: $\big(\mathbf{S}_{t-1}\bm{k}_t - \bm{v}_t\big)\bm{k}_t^\top$ is the gradient of $\tfrac12\lVert \mathbf{S}\bm{k}_t - \bm{v}_t \rVert^2$ with respect to $\mathbf{S}$ at $\mathbf{S}_{t-1}$, so the delta-rule update is one online gradient step on a local regression loss [Gated DeltaNet-2, 2026, Section 2.2 Forgetting and overwriting], with learning rate $\beta_t$. The state is a fast-weight model, trained on the sequence as it is read.

The delta rule edits only along the keys it sees, so it cannot clear memory that is no longer useful. On retrieval tasks with long, distracting contexts, DeltaNet’s performance drops significantly at longer sequences due to poor memory clearance [Yang et al. 2024, Section 3.2 Case study: Single Needle in a Haystack (S-NIAH), ‘Gating facilitates filteri…].

### 3c. Gated DeltaNet: decay with the delta rule

Gated DeltaNet first decays the memory with Mamba-2’s scalar gate, then applies the delta rule to the decayed memory (Yang et al. 2024):

$$
\begin{aligned}
\tilde{\mathbf{S}}_t &= \alpha_t \mathbf{S}_{t-1} && \text{(decay, as in 3a)}\\
\mathbf{S}_t &= \tilde{\mathbf{S}}_t - \beta_t\big(\tilde{\mathbf{S}}_t\bm{k}_t - \bm{v}_t\big)\bm{k}_t^\top && \text{(correct)}
\end{aligned}
$$

Substituting the first line into the second gives the Gated DeltaNet row of Table 1. The two mechanisms have different jobs: the gating term enables adaptive memory management, while the delta update structure facilitates effective key-value association learning [Yang et al. 2024, Section 3.1 Formulation: Gated Delta Rule]. When the gate is near zero the memory is cleared ($\alpha_t \to 0$ leaves only $\beta_t\bm{v}_t\bm{k}_t^\top$); when it is near one the layer behaves like DeltaNet ($\alpha_t = 1$ gives 3b’s update), effectively switching to the pure delta rule [Yang et al. 2024, Section 1 Introduction].

The needle-in-a-haystack retrieval results show that neither component dominates the other everywhere. At 8K tokens on the simplest needle-in-a-haystack task, S-NIAH-1, 1.3B models score 98.8 for DeltaNet, 30.4 for Mamba2, and 91.8 for Gated DeltaNet [Yang et al. 2024, Table 2]: the delta rule matters most for holding one item, and the gate costs a little there. On the harder variants with real-text haystacks, Gated DeltaNet holds up better than DeltaNet (the passage quoted in 3b).

### 3d. Kimi Delta Attention: one decay per key channel

A scalar gate gives the whole memory one half-life. Kimi Delta Attention (KDA) replaces it with a vector $\bm{a}_t \in (0,1]^{d_k}$, one decay per key channel: KDA introduces a channel-wise variant in which each feature dimension maintains an independent forgetting rate, akin to Gated Linear Attention (GLA) [Kimi Team 2025, Section 1 Introduction]. GLA is not among the papers read. The decay step changes and the correction step stays:

$$
\begin{aligned}
\tilde{\mathbf{S}}_t &= \mathbf{S}_{t-1}\,\mathrm{Diag}(\bm{a}_t) && \text{(decay per key channel)}\\
\mathbf{S}_t &= \tilde{\mathbf{S}}_t - \beta_t\big(\tilde{\mathbf{S}}_t\bm{k}_t - \bm{v}_t\big)\bm{k}_t^\top && \text{(correct)}
\end{aligned}
$$

Multiplying $\mathbf{S}_{t-1}$ on the right by $\mathrm{Diag}(\bm{a}_t)$ scales its $j$-th column, the part of the memory stored along key channel $j$, by $a_{t,j}$. With every $a_{t,j}$ equal to $\alpha_t$ this is Gated DeltaNet again. With different rates, some channels can keep information for thousands of tokens while others turn over quickly.

KDA is used as the linear layer of Kimi Linear, a hybrid in which, with MLA (Multi-head Latent Attention, a softmax attention layer), 3 KDA layers are repeated per full MLA layer, which provided the best quality–throughput trade-off [Kimi Team 2025, Section 4 The Kimi Linear Model Architecture, ‘Hybrid model architecture’] in the authors’ ablation. Section 6 returns to hybrids that keep some softmax layers.

### 3e. Gated DeltaNet-2: separate erase and write gates

In DeltaNet, Gated DeltaNet, and KDA, the same scalar $\beta_t$ sets how much is erased and how much is written. Gated DeltaNet-2 replaces the tied scalar delta gate with a channel-wise erase gate on the key axis and a channel-wise write gate on the value axis [Gated DeltaNet-2, 2026, Section 1 Introduction]. In the authors’ words, the erase gate weights the key coordinates used to read old content, while the write gate weights the value coordinates being inserted [Gated DeltaNet-2, 2026, Section 3.1 Decoupling erase and write]: $\bm{b}_t$ selects the key channels through which the old value is read before it is erased, but the erase itself still acts along all of $\bm{k}_t$, and $\bm{w}_t$ selects the value channels that are written. The decay step is KDA’s. The correction step changes:

$$
\begin{aligned}
\tilde{\mathbf{S}}_t &= \mathbf{S}_{t-1}\,\mathrm{Diag}(\bm{a}_t) && \text{(decay per key channel, as in 3d)}\\
\mathbf{S}_t &= \tilde{\mathbf{S}}_t - \big(\tilde{\mathbf{S}}_t(\bm{b}_t \odot \bm{k}_t) - \bm{w}_t \odot \bm{v}_t\big)\bm{k}_t^\top && \text{(correct)}
\end{aligned}
$$

Compared with 3d, $\beta_t\bm{k}_t$ in the erase term becomes $\bm{b}_t \odot \bm{k}_t$ and $\beta_t\bm{v}_t$ in the write term becomes $\bm{w}_t \odot \bm{v}_t$, where $\odot$ multiplies entry by entry. Setting both to $\beta_t \mathbf{1}$ gives KDA back, and Gated Delta Rule-2 recovers KDA exactly when [Gated DeltaNet-2, 2026, Section 3.1 Decoupling erase and write] the two gates are tied. Tying the decay to a scalar as well gives Gated DeltaNet, and a decay of 1 gives DeltaNet. The two additive rows fit in as well, but only here: with $\bm{b}_t = \bm{0}$ (no erase), $\bm{w}_t = \mathbf{1}$ (full write) and a scalar decay $\bm{a}_t = \alpha_t\mathbf{1}$, GDN-2 becomes Mamba-2, and linear attention when $\alpha_t = 1$. In the rows between, a single $\beta_t$ sets both erase and write, so switching off the erase switches off the write too. Mamba-2 is therefore not a special case of DeltaNet, Gated DeltaNet, or KDA. Every row is a special case of GDN-2. GDN-2 also offers a variant for state tracking [Gated DeltaNet-2, 2026, Appendix I State tracking on permutation composition]: we also support the negative-eigenvalue variant of Grazzi et al. by scaling only the erase gate to [Gated DeltaNet-2, 2026, Section 3.1 Decoupling erase and write] $[0,2]^{d_k}$, which lets the eigenvalue of the erase factor along $\bm{k}_t$, $1 - (\bm{b}_t \odot \bm{k}_t)^\top\bm{k}_t$, go down to $-1$ for a unit key, where Table 1’s range keeps it in $[0,1]$. Grazzi et al. is not among the papers read.

On a harder variant of the same retrieval task, the most general primitive scores highest. On RULER S-NIAH-2 at 8K context, recurrent-only 1.3B models score 39.2 for GDN-2, 32.0 for Gated DeltaNet, 30.6 for KDA, and 21.0 for Mamba-2 [Gated DeltaNet-2, 2026, Table 3; Gated DeltaNet-2, 2026, Section 4 Experiments, ‘Setup’]. These models were trained at 4K tokens, so 8K is twice the training length, and the paper reports one number per setting, with no variation across seeds. The Transformer baseline in the same table scores 0.0 at 8K on both S-NIAH-1 and S-NIAH-2 [Gated DeltaNet-2, 2026, Table 3], so at twice the training length the recurrent models do better than that baseline. The ablations point to the delta correction, not the extra gates alone, as the source of the gain: a parameter-matched control that keeps both channel-wise gates but removes the delta correction scores lower on S-NIAH-2, S-NIAH-3, and MK-NIAH-1, by 7.6, 17.7, and 6.9 points [Gated DeltaNet-2, 2026, Section 4 Experiments, ‘Removing the delta-rule correction’], measured at 4K, 2K, and 4K tokens. MK-NIAH-1 is the multi-key variant, where several keys are hidden and one must be retrieved.

**Figure 5b (research level).** A larger memory playground. Choose a primitive, write $n$ key–value pairs into a $d_k \times d_k$ state (some keys re-used with new values), and read every key back. Notice that linear attention cannot replace a re-used key’s value, that decay loses the oldest items first, that with orthogonal keys the delta rule replaces a value exactly when $\beta = 1$, and that in GDN-2 erasing and writing can be set apart.

**Scope of the evidence.** Every result in this section comes from language modelling or synthetic recall, with causal models reading a 1D sequence. Whether the differences in Table 1 matter for a vision encoder, which reads a 2D or 3D grid and is usually not causal, is the question of the next two sections, and an open one.

#### 3f. Chunkwise training (research level)

*This part can be skipped on a first reading.*

Run as a loop over tokens, the recurrence is linear in $N$ but sequential, and it uses the GPU’s matrix units poorly. Run as masked attention, it is parallel but quadratic. The *chunkwise* form combines the two: cut the sequence into chunks of $C$ tokens, compute the interactions inside each chunk in parallel, as attention, and pass the state $\mathbf{S}$ from chunk to chunk with the recurrence. For Mamba-2’s structured matrix, the diagonal blocks can be computed using the dual attention mode [Dao and Gu 2024, Section 6 A Hardware-Efficient Algorithm for SSD Models], and the off-diagonal blocks through the much smaller recurrence on chunk states. The cost is linear in $N$ for fixed $C$, and the reference PyTorch implementation of SSD uses a default chunk length of 64 [Dao and Gu 2024, Section 6.2 Low-Rank Blocks, ‘Left Factors’]. The GDN-2 kernels use the same fixed chunk size of 64 [Gated DeltaNet-2, 2026, C.2 Forward kernels; Gated DeltaNet-2, 2026, Appendix C Layer and kernel implementation].

**Scalar decay.** In matrix form it is convenient to keep the state transposed, $\mathbf{S}^\top \in \mathbb{R}^{d_k \times d_v}$, as GDN-2 does. Write $\mathbf{Q}_{[n]}, \mathbf{K}_{[n]}, \mathbf{V}_{[n]}$ for the $C$ rows of chunk $n$, $\mathbf{S}_{[n]}$ for the state at its start and $\mathbf{M}_C$ for the $C \times C$ causal mask (ones on and below the diagonal). Without decay, GDN-2’s Eq. 3 is $\mathbf{S}^\top_{[n+1]} = \mathbf{S}^\top_{[n]} + \mathbf{K}_{[n]}^\top\mathbf{V}_{[n]}$ and $\mathbf{O}_{[n]} = \mathbf{Q}_{[n]}\mathbf{S}^\top_{[n]} + (\mathbf{Q}_{[n]}\mathbf{K}_{[n]}^\top \odot \mathbf{M}_C)\mathbf{V}_{[n]}$, and the recurrence remains only across chunks, while all token interactions inside a chunk are expressed as dense matrix products [Gated DeltaNet-2, 2026, Section 2.1 Linear attention as a recurrent state, ‘Chunkwise form’]. With a decay $\alpha_t$, let $G_r = \sum_{i=1}^{r}\log\alpha_i$ be the cumulative log-decay up to position $r$ of the chunk, with $G_0 = 0$. The gates between positions $s$ and $r$ multiply to $\alpha_{s+1}\cdots\alpha_r = e^{\,G_r - G_s}$, so 3a’s unrolled sum gives, inside the chunk, $\mathbf{S}_r = e^{\,G_r}\mathbf{S}_{[n]} + \sum_{s \le r} e^{\,G_r - G_s}\,\bm{v}_s\bm{k}_s^\top$. Reading with $\bm{q}_r$ and stacking the rows of the chunk gives (ours)

$$
\begin{aligned}
\mathbf{O}_{[n]} &= \big(\mathbf{Q}_{[n]}\mathbf{K}_{[n]}^\top \odot \mathbf{L}_{[n]}\big)\mathbf{V}_{[n]} + \mathrm{Diag}\big(e^{\,G_1}, \dots, e^{\,G_C}\big)\,\mathbf{Q}_{[n]}\mathbf{S}^\top_{[n]}, \qquad (\mathbf{L}_{[n]})_{rs} = \begin{cases} e^{\,G_r - G_s} & r \ge s\\ 0 & r < s \end{cases}\\
\mathbf{S}^\top_{[n+1]} &= e^{\,G_C}\,\mathbf{S}^\top_{[n]} + \mathbf{K}_{[n]}^\top\,\mathrm{Diag}\big(e^{\,G_C - G_1}, \dots, e^{\,G_C - G_C}\big)\,\mathbf{V}_{[n]} .
\end{aligned}
$$

The first term of $\mathbf{O}_{[n]}$ is 3a’s masked attention inside the chunk, the second reads the incoming state, decayed up to each position, and the second line passes the state on to the next chunk. Every decay is the exponential of a difference of cumulative log-decays, never a quotient of small products. This is why the decays are kept in log space, and why GDN-2 computes them in fp32 (after Table 1). KDA’s authors note the same problem for per-channel decays: such fine-grained decay introduces numerical precision issues during division operations [Kimi Team 2025, Section 3.2 Efficiency Analysis].

**Delta rule.** With the delta rule, each write depends on what the previous writes in the chunk left in the memory. Over a chunk without decay, 3b’s update multiplies the state on the right by $(\mathbf{I} - \beta_1\bm{k}_1\bm{k}_1^\top)\cdots(\mathbf{I} - \beta_C\bm{k}_C\bm{k}_C^\top)$, a product of generalised Householder matrices. In Gated DeltaNet’s words, the chunk update involves cumulative products of generalized Householder matrices, which could be optimized by the classical WY representation [Yang et al. 2024, Section 2.2 Delta Networks: Linear Attention with Delta Rule, ‘Chunkwise parallel form’]. The WY representation writes the product of the first $r$ factors as one correction, and the values written so far as one sum:

$$
\prod_{i=1}^{r}\big(\mathbf{I} - \beta_i\bm{k}_i\bm{k}_i^\top\big) = \mathbf{I} - \sum_{i=1}^{r}\bm{p}_i\bm{k}_i^\top, \quad \bm{p}_r = \beta_r\Big(\bm{k}_r - \sum_{i<r}\bm{p}_i\,(\bm{k}_i^\top\bm{k}_r)\Big), \qquad \bm{u}_r = \beta_r\Big(\bm{v}_r - \sum_{i<r}\bm{u}_i\,(\bm{k}_i^\top\bm{k}_r)\Big),
$$

so that after $r$ tokens of the chunk $\mathbf{S}_r = \mathbf{S}_{[n]} + \sum_{i \le r}\big(\bm{u}_i - \mathbf{S}_{[n]}\bm{p}_i\big)\bm{k}_i^\top$. Stacking the $\bm{p}_r$ and $\bm{u}_r$ as the rows of $\mathbf{P}$ and $\mathbf{U}$, both recursions are one lower-triangular system, $\big(\mathbf{I} + \mathrm{tril}(\mathrm{Diag}(\bm{\beta})\mathbf{K}_{[n]}\mathbf{K}_{[n]}^\top, -1)\big)\,[\mathbf{P}\;\mathbf{U}] = \mathrm{Diag}(\bm{\beta})\,[\mathbf{K}_{[n]}\;\mathbf{V}_{[n]}]$, where $\mathrm{tril}(\cdot, -1)$ keeps the entries below the diagonal. Reading with $\bm{q}_r$ and stacking gives (ours)

$$
\mathbf{O}_{[n]} = \mathbf{Q}_{[n]}\mathbf{S}^\top_{[n]} + \big(\mathbf{Q}_{[n]}\mathbf{K}_{[n]}^\top \odot \mathbf{M}_C\big)\big(\mathbf{U} - \mathbf{P}\mathbf{S}^\top_{[n]}\big), \qquad \mathbf{S}^\top_{[n+1]} = \mathbf{S}^\top_{[n]} + \mathbf{K}_{[n]}^\top\big(\mathbf{U} - \mathbf{P}\mathbf{S}^\top_{[n]}\big),
$$

which is Eq. 3 with the values replaced by $\mathbf{U} - \mathbf{P}\mathbf{S}^\top_{[n]}$, the new content minus what the incoming state already returns for the chunk’s keys. With decay the same steps go through on decay-normalised quantities. GDN-2, for instance, absorbs the cumulative channel-wise decay into the two factors of each rank-one erase, so the update keeps the WY form of KDA [Gated DeltaNet-2, 2026, Section 3.3 Chunkwise parallel training].

**A listing.** The code below is ours, for one head. `chunked_decay` follows the four steps of Mamba-2’s reference `ssd` code (decay mask inside each chunk, the state each chunk writes, the recurrence over chunk states, and the read of the incoming state), and `chunked_delta` implements the WY form above. With L2-normalised queries and keys ($N = 256$, $d_k = 16$, $d_v = 8$, chunks of 16 and 64), both agree with the token loop `recurrent` to within an absolute error of $10^{-14}$ in double precision and $5 \times 10^{-6}$ in single precision.

``` sourceCode
import torch

def recurrent(q, k, v, log_a, beta=None):
    # naive loop; q, k: (N, dk), v: (N, dv), log_a: (N,) log of the decay, beta: (N,) or None (additive)
    S = q.new_zeros(v.shape[1], k.shape[1])                    # S_0 = 0, shape (dv, dk)
    out = []
    for t in range(q.shape[0]):
        S = log_a[t].exp() * S
        if beta is not None:                                   # delta correction
            S = S - beta[t] * torch.outer(S @ k[t] - v[t], k[t])
        else:
            S = S + torch.outer(v[t], k[t])
        out.append(S @ q[t])
    return torch.stack(out)

def segsum(x):
    # x: (..., C) log-decays -> (..., C, C) with entry (r, s) = sum_{i=s+1}^{r} x_i for r >= s, -inf above
    cs = torch.cumsum(x, -1)
    d = cs[..., :, None] - cs[..., None, :]
    mask = torch.tril(torch.ones(x.shape[-1], x.shape[-1], dtype=torch.bool, device=x.device))
    return d.masked_fill(~mask, -torch.inf)

def chunked_decay(q, k, v, log_a, C=64):
    # gated linear attention with a scalar decay, chunk by chunk (structure of Mamba-2's ssd)
    N, dk = k.shape
    q, k, v, log_a = (x.reshape(N // C, C, *x.shape[1:]) for x in (q, k, v, log_a))
    G = torch.cumsum(log_a, -1)                                # cumulative log-decay in each chunk
    L = torch.exp(segsum(log_a))                               # 1. decay mask inside each chunk
    y_diag = (q @ k.transpose(1, 2) * L) @ v
    w_in = torch.exp(G[:, -1:] - G)                            # 2. each token's decay to its chunk's end
    chunk_states = k.transpose(1, 2) @ (w_in[..., None] * v)   #    (chunks, dk, dv): written by the chunk alone
    S = q.new_zeros(dk, v.shape[-1])                           # 3. recurrence over chunk states (transposed S)
    states = []
    for n in range(N // C):
        states.append(S)
        S = torch.exp(G[n, -1]) * S + chunk_states[n]
    y_off = torch.exp(G)[..., None] * (q @ torch.stack(states))  # 4. read of the incoming state
    return (y_diag + y_off).reshape(N, -1)

def chunked_delta(q, k, v, beta, C=64):
    # delta rule (no decay), chunk by chunk with the WY form; S is kept transposed, (dk, dv)
    N, dk = k.shape
    S, out = q.new_zeros(dk, v.shape[1]), []
    for n in range(0, N, C):
        qc, kc, vc, bc = q[n:n+C], k[n:n+C], v[n:n+C], beta[n:n+C, None]
        A = torch.eye(len(kc), dtype=k.dtype, device=k.device) + torch.tril(bc * kc @ kc.T, -1)  # unit lower-triangular
        P = torch.linalg.solve_triangular(A, bc * kc, upper=False)         # rows p_r
        U = torch.linalg.solve_triangular(A, bc * vc, upper=False)         # rows u_r
        R = U - P @ S                                                      # new content minus what S held
        out.append(qc @ S + torch.tril(qc @ kc.T) @ R)
        S = S + kc.T @ R
    return torch.cat(out)
```

**Cost.** KDA’s authors give the cost per head for a sequence of length $T$ (our $N$), chunk size $C$, and head dimension $d$: per head with chunk size 64, the KDA kernel costs 6Td squared plus 3TCd plus TC squared FLOPs, against 2T squared d for full attention [Kimi Team 2025, Section 6.3 Complexity Analysis, ‘Training flops’]. In symbols, $6Nd^2 + 3NCd + NC^2$ against $2N^2 d$. Their count for attention, $2N^2 d$, is half of Section 1’s $4N^2 d$. The paper states no convention, and two fit (ours): two operations per multiply-add over the causal half of the score matrix, or one per multiply-add over the full matrix.

## 4. Scan orders on 2D and 3D grids

**In short.** These memories read tokens one after another, in an order. An image has no natural order. If it is read row by row, the pixel directly above is a whole row of steps away, and by the time the scan reaches a pixel, the trace of the one above it has faded. In a 3D scan the same pixel in the previous slice is a whole slice back. Vision models deal with this in three ways: they read the image in several orders, they make the memory two-dimensional so that the pixel above and the pixel to the left are both one step away, or they drop the order altogether.

Every update in Table 1 runs over $t = 1, \dots, N$, so it needs an order. A sentence comes with one; an image or a volume does not. This section looks at what an order does to spatial neighbours, and at three remedies.

**Distances in a raster scan.** Flatten an $h \times w$ grid of patch tokens row by row, the raster order, and run a decaying recurrence over it. With a constant decay, Section 3a’s update unrolls to

$$
\mathbf{S}_t = \alpha\,\mathbf{S}_{t-1} + \bm{v}_t\bm{k}_t^\top = \sum_{j \le t} \alpha^{\,t-j}\, \bm{v}_j\bm{k}_j^\top ,
$$

so a token read $t - j$ steps earlier is weighted by $\alpha^{t-j}$. The token to the left of a given token is one step back in the sequence. The token directly above it is $w$ steps back. With a constant decay $\alpha$ per step, the contribution of the left neighbour is weighted by $\alpha$ and that of the upper neighbour by $\alpha^{w}$. The token below has not been read yet and contributes nothing. For a 32 × 32 grid and $\alpha = 0.9$, the upper neighbour’s weight is $0.9^{32} \approx 0.034$, against $0.9$ for the left one, although both are at the same distance in the image. In a volume of $n_d \times h \times w$ tokens, the same token in the previous slice is $h \cdot w$ steps back: $0.9^{1024} \approx 10^{-47}$ for 32 × 32 slices. In effect, a causal raster scan treats the image as a sequence of rows. With a decay per key channel (KDA, GDN-2) and a constant rate $a_j$, the decay alone gives the upper neighbour a weight $a_j^{w}$ in channel $j$, but the erases along the keys read in between remove and mix part of it, so slow channels with $a_j$ near 1 can keep more of the row above, not all of it (ours).

**Figure 6b (research level).** Scan orders on 2D and 3D grids. Click a token. The map shows how strongly every other token can reach it under the chosen scan and decay, and the table compares the weight of its nearest neighbours along each axis across scans. Notice that under a 3D raster scan the same position in the previous slice, $h \cdot w$ steps back, falls far below both neighbours within the slice. The 3D cross-scan and 3D wavefront are our extrapolations. Neither is tested in the papers read.

**Multiple scans.** Run the 1D recurrence in several orders and combine the results: forward and backward over the rows, as in Vision Mamba (Zhu et al. 2024), or along rows and columns in both directions, as in VMamba’s cross-scan (Liu et al. 2024). Each added scan brings another set of tokens within a few steps, at the cost of another pass. Neither paper is in our read set. We know them through the papers below, which list Vision Mamba as bidirectional and VMamba’s SS2D as four independent parallel 1D scans [Mamba2D, 2024, Appendix 0.B Scan Operator Comparison].

**Mamba2D: a 2D recurrence.** Mamba2D (Mamba2D, 2024) makes the state itself two-dimensional. Each grid hidden state is updated from its top and left neighbour states only [Mamba2D, 2024, Section 3.3 CUDA 2D Wavefront Scan], with the two contributions averaged by a fixed factor of one half, without the need for a separate learned combination coefficient [Mamba2D, 2024, Section 3.2 Methodology]. Schematically, in this module’s notation and with a constant decay,

$$
\mathbf{S}_{r,s} = \frac{\alpha}{2}\big(\mathbf{S}_{r-1,s} + \mathbf{S}_{r,s-1}\big) + \bm{v}_{r,s}\bm{k}_{r,s}^\top ,
$$

against $\mathbf{S}_t = \alpha\,\mathbf{S}_{t-1} + \bm{v}_t\bm{k}_t^\top$ for the raster scan. Both neighbours are now one step away, each with weight $\alpha/2$. The order that remains is a wavefront: states on the same anti-diagonal are independent of each other and can be computed in parallel [Mamba2D, 2024, Section 3.3 CUDA 2D Wavefront Scan]. An anti-diagonal is a line of patches running from bottom-left to top-right, so an $h \times w$ grid takes $h + w - 1$ sequential steps instead of $h w$. This is why, in the authors’ kernel benchmark, latency scales sub-linearly [Mamba2D, 2024, Section 4.2 Computational Efficiency and Scalability] with the number of tokens, and why, on a grid of 1024 × 1024 tokens (about a million tokens, far more than the 4,096 of a 1024 × 1024-pixel image with 16-pixel patches), at 1024 × 1024 input the operator is about 50 times faster than Flash Attention, 2.5 times faster than VMamba’s SS2D, and 4 times faster than V2M [Mamba2D, 2024, Appendix 0.B Scan Operator Comparison; Mamba2D, 2024, Appendix 0.B Scan Operator Comparison], measured at batch size 1 on one GPU with 8 stacked blocks. VMamba’s SS2D and V2M are other vision state-space operators that scan in four directions. These numbers are latencies, the time to process one input, and the authors attribute the sub-linear growth to the wavefront’s diagonal-depth growth [Mamba2D, 2024, Section 4.2 Computational Efficiency and Scalability]: the $h + w - 1$ sequential steps grow like $\sqrt{N}$, while the total work stays linear in $N$, so latency grows sub-linearly only while each anti-diagonal fits in the GPU’s parallel capacity (ours). MILA’s images per second, below, are throughput, the number of inputs processed per second.

A token at $(r, s)$ still sees only the rectangle above and to its left. To counter this, successive blocks alternate the scan between top-left-to-bottom-right and bottom-right-to-top-left [Mamba2D, 2024, Section 3.2 Methodology]. The ablation shows that direction matters for dense prediction, measured by object-detection accuracy (box AP) on the COCO benchmark: with a single top-left to bottom-right scan, detection on COCO falls from 42.8 to 41.8 box AP, and alternating two directions recovers this at no throughput cost [Mamba2D, 2024, Section 5.3 Scan Direction Strategies]. The full model, M2D-T, is a hybrid: the 2M2A configuration used throughout our experiments [Mamba2D, 2024, Section 5.1 Stage-wise Token Mixer Selection] has two Mamba2D stages followed by two attention stages. It reaches 84.0% top-1 on ImageNet-1K with 27M parameters [Mamba2D, 2024, Section 4.1 Image Classification on ImageNet-1K].

The authors state that the influence between two points is determined solely by the Manhattan distance between those points [Mamba2D, 2024, Section 3.2 Methodology]. Unrolling the recurrence with constant gates suggests a slightly different picture: a source $\Delta_r$ rows up and $\Delta_s$ columns left reaches the target along every monotone lattice path, so its weight is $\binom{\Delta_r + \Delta_s}{\Delta_r} (\alpha/2)^{\Delta_r + \Delta_s}$, which favours the diagonal over the axes at equal Manhattan distance (the number of row and column steps between two patches). Summed over all sources at Manhattan distance $m$, the weights give $\sum_{i=0}^{m}\binom{m}{i}(\alpha/2)^m = \alpha^m$, the raster scan’s weight for the same number of steps, but along an axis the weight falls as $(\alpha/2)^m$: ten steps to the left it is $0.45^{10} \approx 3 \times 10^{-4}$, against $0.9^{10} \approx 0.35$ for the raster scan (ours, $\alpha = 0.9$). The paper uses two independent sets of axis-specific parameters [Mamba2D, 2024, Section 3.2 Methodology], computed from the input, so equal gates on both axes are only an illustration. In our reading, this is a small correction to the stated property, not a flaw in the design; Figure 6 uses the unrolled weights. [proposed view of the module's authors] The paper also suggests, without testing it, that the wavefront offers a principled path towards natively volumetric state-space models [Mamba2D, 2024, Section 6 Conclusion]. In 3D each state would have three predecessors and the wavefront $n_d + h + w - 2$ steps.

**MILA: non-causal linear attention.** The third approach drops the causal recurrence. Han et al. write Mamba’s selective state-space layer and linear attention in one formulation and identify six differences: input gate, forget gate, shortcut, no attention normalization, single-head and modified block design [Han et al. 2024, Section 1 Introduction]. The input gate is the Mamba-1 counterpart of 3a’s $\Delta_t$, a vector with one step per channel (the input is augmented by Hadamard product [Han et al. 2024, Section 4.1 Interpreting Selective State Space Model as Linear Attention] with it), which they view as an input gate, controlling whether to let the input [Han et al. 2024, Section 4.1 Interpreting Selective State Space Model as Linear Attention] into the state, and the shortcut is a learnable shortcut from the input [Han et al. 2024, Section 4.1 Interpreting Selective State Space Model as Linear Attention] to the output, a learned per-channel multiple of $\bm{x}_t$ added to it. They then add each difference, one at a time, to a linear-attention version of the Swin Transformer and measure it on ImageNet.

The forget gate, which is the recurrence’s decay, improves accuracy: adding it raises top-1 from 77.6 to 78.4 [Han et al. 2024, Section 5.2 Empirical Analysis of the Differences]. But the model throughput drops severely from 1152 to 743 [Han et al. 2024, Section 5.2 Empirical Analysis of the Differences] images per second, because in their implementation the forget gate has to employ recurrent calculation [Han et al. 2024, Section 5.2 Empirical Analysis of the Differences], even with Mamba’s hardware-aware algorithm. The authors read the measured gate values as local bias: in shallow layers they are about 0.2, so each token primarily focuses on itself and the preceding two tokens, demonstrating strong local bias [Han et al. 2024, Section 5.2 Empirical Analysis of the Differences], while in deeper layers, the average is approximately 0.6-0.8, suggesting a broad receptive field [Han et al. 2024, Section 5.2 Empirical Analysis of the Differences]. In their reading the gate supplies local bias and positional information [Han et al. 2024, Section 5.2 Empirical Analysis of the Differences], and replacing it by positional encodings, which provide locality without an order, works better. Two such encodings, LePE (locally-enhanced positional encoding) and CPE (conditional positional encoding), are small depthwise convolutions: LePE and CPE can both help the model yield better results than the forget gate, while maintaining high throughput [Han et al. 2024, Section 5.2 Empirical Analysis of the Differences; Han et al. 2024, Table 2], and the authors attribute the improved outcomes to a broader receptive field [Han et al. 2024, Section 5.2 Empirical Analysis of the Differences], global instead of causal. The other large gain comes from Mamba’s block design: substituting the attention sub-block yields better result, which creates our MILA block [Han et al. 2024, Section 5.2 Empirical Analysis of the Differences; Han et al. 2024, Table 1], at 80.9 top-1. The resulting model, MILA, is non-causal linear attention with positional encodings and a Mamba-style block. Its summary is built from all $N$ tokens, not from the tokens read so far:

$$
\bm{o}_t = \frac{\mathbf{S}\,\phi(\bm{q}_t)}{\bm{n}^\top\phi(\bm{q}_t)}, \qquad \mathbf{S} = \sum_{j=1}^{N} \bm{v}_j\,\phi(\bm{k}_j)^\top, \qquad \bm{n} = \sum_{j=1}^{N} \phi(\bm{k}_j),
$$

against $\sum_{j \le t}$ with decay weights above; every token reads the same summary, and position enters only through the positional encodings. MILA-B reaches 85.3 top-1 on ImageNet-1K [Han et al. 2024, Section 5.3 Comparison with Mamba in Vision].

**Status of the evidence.** The papers agree on the problem: a 1D causal order is a poor fit for a grid. None of the papers we read tests it directly, by comparing a causal and a non-causal version of the same network at matched cost. MHLA’s related work states that state-space models such as Mamba, when applied in a unidirectional form to tasks requiring bidirectional attention, exhibit substantial performance degradation [MHLA, 2026, Appendix A Full Related Works, ‘Linear Attention’]. The remark carries no citation or experiment. MILA’s ablation is the closest, and it changes the decay and the causality together. For the delta-rule primitives of Section 3, which are causal by construction, this is the central open question for vision: they would need a bidirectional or 2D form first. For a constant decay that form is easy (ours): adding a forward and a backward scan and subtracting the diagonal, which both count, gives the mask $\alpha^{|t-s|}$, so every token is weighted by its distance in the sequence, in both directions. For the delta rule it is not (Section 8).

## 5. Rank of linear attention maps and MHLA blocks

**In short.** With one summary for the whole image, every query reads the same summary, and in practice its attention spreads over the whole image and looks blurry. Splitting the image into blocks, each with its own summary, and letting a query give more weight to nearby blocks brings the focus back, at little extra cost.

The second problem is visible in the attention maps themselves. Softmax attention can concentrate almost all of a query’s weight on a few tokens. Linear attention spreads it, and in our synthetic example gives nearly the same weights whatever the query is. Figure 7 shows this on the running example.

**Figure 7.** One query, three kinds of attention, on the running example. Each picture is shaded by the weight that the outlined query patch gives to every patch. *Try:* click patches in the sky, on the roof, and on the grass. The softmax map moves with the query. The linear-attention map hardly changes: for every query its total variation distance from one average map (half the sum of the absolute differences) is at most about 11%, and 7% on average, spread over most of the picture. Splitting the picture into blocks of 2 × 2 patches, each with its own summary, and mixing the blocks by distance, as in MHLA’s initialisation, brings part of the focus back. All three use the same queries and keys, built from patch colour and position (softmax divides the scores by $\sqrt{d}$, as in Section 1). They are not learned, so the maps show the structure of each mechanism, not what a trained model attends to.

**Rank and entropy.** Write the linear attention map as $\mathbf{A} = \mathrm{diag}\big(\phi(\mathbf{Q})\bm{n}\big)^{-1}\, \phi(\mathbf{Q})\, \phi(\mathbf{K})^\top$, with the normaliser $\bm{n} = \sum_j \phi(\bm{k}_j)$. The product of an $N \times d$ and a $d \times N$ matrix has rank at most $d$, and the diagonal scaling does not change that. So however many tokens there are, the rows of the $N \times N$ map all lie in one $d$-dimensional subspace. This bounds the mixing patterns the map can express, not the rank of the output $\mathbf{A}\mathbf{V}$, which is at most $d_v$ for softmax attention too. The softmax map, $\mathbf{A}_{\text{soft}} = \mathrm{softmax}(\mathbf{Q}\mathbf{K}^\top/\sqrt{d_k})$, has no such bound, because the exponential is applied entry by entry. MHLA’s authors measure the consequence: in linear-attention models the rank of the attention scores is capped by the head dimension, which is typically at most 72 in these models, so that the relative expressivity of the attention map degrades as the sequence length increases [MHLA, 2026, Section 3.2 Global Context Collapse, ‘Rank limitation’]. They also compute the average entropy of the attention scores over 500 random samples for each attention variant [MHLA, 2026, Section 3.2 Global Context Collapse, ‘Loss of sparsity’], and linear attention’s is much higher than softmax’s: its rows are closer to uniform. (The entropy of a row of weights is low when the weight sits on a few tokens and highest when it is spread evenly.) Rank deficiency and high entropy together are what the authors call global context collapse [MHLA, 2026, Section 3.2 Global Context Collapse, ‘Loss of sparsity’]. The two measures differ: rank limits how different the rows can be from each other, entropy how spread out each row is. A map of rank one can have identical rows that all sit on one token (ours), so the high entropy is a measurement, not a consequence of the low rank. The cause is the one Section 2 described: this fixed-size design introduces an intrinsic information bottleneck [MHLA, 2026, Section 3.2 Global Context Collapse].

**Figure 7b (research level).** Attention maps on a synthetic image and volume. Click a query token. The three maps show its attention weights under softmax, kernel linear attention, and MHLA-style blocks, with each row’s entropy. Below, the singular values of the full attention matrix for a small image. Notice that the linear spectrum drops to zero after $d_\phi$ values, and that blocks lift it.

**MHLA: one summary per block of tokens.** MHLA splits the tokens, not the channels as multi-head attention does: the grid is cut into $M$ blocks, and on vision models the blocks are defined on spatial (2D) or spatiotemporal (3D) grids rather than by flattening to 1D [MHLA, 2026, Section 4.1 Overview]. Each block $b$ keeps its own summary $\mathbf{S}_b = \sum_{s \in b} \bm{v}_s \phi(\bm{k}_s)^\top$. A query in block $i$ reads a weighted mixture of all the summaries,

$$
\bm{o}_t = \frac{\big(\sum_{b} m_{ib}\, \mathbf{S}_b\big)\, \phi(\bm{q}_t)}{\big(\sum_b m_{ib}\, \bm{n}_b\big)^\top \phi(\bm{q}_t)}, \qquad t \in \text{block } i,
$$

where

- $m_{ib} \ge 0$ is a learned mixing coefficient from block $b$ to block $i$, the same for every token in block $i$.
- $\bm{n}_b = \sum_{s \in b} \phi(\bm{k}_s)$ is block $b$’s normaliser.

With $b(s)$ the block that contains token $s$, the weight of token $t$ on token $s$ becomes $m_{i,b(s)}\, \phi(\bm{q}_t)^\top \phi(\bm{k}_s)$, normalised: a choice of block, then a reweighting inside it, or in the authors’ words a two-stage manner (block selection × intra-block reweighting) [MHLA, 2026, Section 4.2 Multi-Head Mixing]. The mixing matrix starts from a locality prior based on the distance between blocks, and the coefficients are clipped to the interval (0, 1) on every update [MHLA, 2026, Section 4.2 Multi-Head Mixing]. With uniform mixing the model is plain linear attention again; with mixing concentrated on nearby blocks, it attends locally.

Because each block contributes its own summary, the rank of the map can grow with the number of blocks, whereas plain linear attention’s rank remains strictly limited by $d$ regardless of the sequence length $N$ [MHLA, 2026, Section 4.3 Analysis of Multi-Head Linear Attention, ‘Rank analysis’]. With blocks of $N_b$ tokens, the authors derive the global bound $\operatorname{rank}(\mathbf{A}_{\text{MHLA}}) \le \min\big(N, \sum_{b=1}^{M}\min(N_b, d)\big)$ [MHLA, 2026, Section 4.3 Analysis of Multi-Head Linear Attention, ‘Rank analysis’]. When every block holds at least $d$ tokens, as in Question 4, it is reached only if the mixing matrix $\mathbf{M} = (m_{ib})$ has full rank (ours): if $\mathbf{M} = \sum_{l=1}^{r}\bm{x}_l\bm{y}_l^\top$ has rank $r$, the unnormalised weight $m_{b(t),b(s)}\,\phi(\bm{q}_t)^\top\phi(\bm{k}_s) = \sum_{l=1}^{r}\big(x_{l,b(t)}\,\phi(\bm{q}_t)\big)^\top\big(y_{l,b(s)}\,\phi(\bm{k}_s)\big)$ is a dot product of two vectors of $rd$ entries, so the rank is at most $rd$, and uniform mixing ($r = 1$) gives $d$, as for plain linear attention. The blocks also lower the entropy: in the authors’ account the learned mixing lets each query block weight the relevant blocks more, leading to sharper and more concentrated attention distributions [MHLA, 2026, Section 4.3 Analysis of Multi-Head Linear Attention, ‘Sparsity analysis’]. The cost stays linear: MHLA costs $O(Nd^2 + M^2d^2)$, the second term for mixing the block summaries, and choosing $M$ so that $M^2 \le N$ makes $N d^2$ the leading term [MHLA, 2026, Section 4.3 Analysis of Multi-Head Linear Attention, ‘Efficiency analysis’], the same order as linear attention.

On ImageNet with a DeiT-Tiny backbone, the three variants differ only in the token mixer: linear attention, softmax, and MHLA all report 5.7M parameters and 1.1G FLOPs, at 69.8, 72.2, and 75.8 top-1 [MHLA, 2026, Table 2]. MHLA thus exceeds softmax attention at the same reported cost. Three details limit the comparison. The setup, with CPE the conditional positional encoding of Section 4, additionally adds CPE with a kernel size of 3, following previous works for a fair comparison [MHLA, 2026, Appendix E Extra Implementation Details, ‘Image Classification’], a depthwise convolution that supplies local information of its own. The authors replace the class token with average pooling and train all baselines under identical settings [MHLA, 2026, Appendix E Extra Implementation Details, ‘Image Classification’], but the softmax rows (72.2 and 79.8) appear to equal the published DeiT results (Mamba2D’s table also lists DeiT-S at 79.8 [Mamba2D, 2024, Table 2]), so it is not shown that the softmax runs had this setup and CPE (unchecked for DeiT-T: the DeiT paper is not among those read). And on ImageNet classification the matched-cost comparison with softmax and plain linear attention is reported for DeiT-Tiny and DeiT-Small only. The initialisation changes the result by less than a point: locality-biased initialisation with learnable coefficients gives 75.8, frozen locality-biased initialisation 75.1, and learnable uniform initialisation 75.4 [MHLA, 2026, Section 5.5 Ablation Study, ‘Multi-Head Mixing’; MHLA, 2026, Section 5.5 Ablation Study]. The largest gap is at long sequences: in video generation at 31,500 tokens, where the authors fine-tune a pretrained Wan2.1-1.3B model by replacing its FlashAttention modules [MHLA, 2026, Section 5.3 Video Generation] (and likewise for the linear-attention model), so both start from softmax weights, and scored with the VBench benchmark, the all-linear-attention model scores 58.24 on VBench against 82.62 for MHLA and 83.31 for the FlashAttention original [MHLA, 2026, Section 5.3 Video Generation].

**The update rules of Section 3.** MHLA measures rank and entropy for plain kernel linear attention only. Decay and the delta rule change how the summary is built, and a decayed causal scan is itself a kind of locality, so their maps need not collapse in the same way. Whether they do, on images, has not been measured in the papers we read.

## 6. What the evidence shows

**In short.** The papers read measure their models with different backbones, training recipes, and hardware, so a result can be compared only with others from the same paper. Three patterns run through them. In vision, the gains come from where and how a patch gathers information: information about each patch’s position in the grid, memories that run over the two-dimensional grid, and blocks of patches. In one vision study, letting the memory forget, computed as a recurrent scan, cost about a third of the throughput, and information about position did better. The update rules that correct what is stored under a key improve recall, the ability to find a stored item again, on one-dimensional sequences of language and synthetic tests, but have no vision results in the papers read. Models that keep some layers of ordinary softmax attention, called hybrids, did better than the pure models they were compared with. The exception is a hybrid whose attention sees only a short window of nearby tokens, which recalled items far beyond that window much worse than the model without attention.

The table collects the main results, grouped by setting. It is not a ranking: the papers use different backbones, training schedules, and hardware, so rows are comparable only within a paper. Segmentation is scored by mIoU (mean intersection over union between predicted and true regions, in per cent), here with the UperNet segmentation head on top of each backbone.

**Vision**

| Paper   | Setting                                   | Compared                                                | Result                                                                                                                                         |
|---------|-------------------------------------------|---------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------|
| MILA    | Swin-T with linear attention, ImageNet-1K | \+ forget gate                                          | top-1 77.6 → 78.4, throughput 1152 → 743 img/s [Han et al. 2024, Section 5.2 Empirical Analysis of the Differences]                            |
| MILA    | same                                      | forget gate replaced by positional encoding             | LePE 81.6 at 1074 img/s, CPE 81.7 at 1099 img/s [Han et al. 2024, Section 5.2 Empirical Analysis of the Differences; Han et al. 2024, Table 2] |
| MILA    | ImageNet-1K, comparison table             | Swin-T (windowed softmax attention), for reference      | 81.3 top-1 [Han et al. 2024, Table 3]                                                                                                          |
| MILA    | ADE20K, UperNet (FLOPs at 512 × 2048)     | MILA-B                                                  | 51.9 single-scale mIoU [Han et al. 2024, Table 5]                                                                                              |
| Mamba2D | ADE20K, UperNet                           | M2D-T (2 Mamba2D + 2 attention stages) against VMamba-T | 48.9 against 47.9 single-scale mIoU, at roughly half the FLOPs [Mamba2D, 2024, Section 4.4 Semantic Segmentation]                              |
| Mamba2D | COCO detection, M2D-N                     | one scan direction against two                          | 41.8 against 42.8 box AP, at the same throughput [Mamba2D, 2024, Section 5.3 Scan Direction Strategies]                                        |
| Mamba2D | M2D-N, 2048 × 2048 input, RTX 5090        | 2 Mamba2D + 2 attention stages against all attention    | 22.5 [Mamba2D, 2024, Table 6] against 6.0 img/s [Mamba2D, 2024, Table 6]                                                                       |
| MHLA    | DeiT-T, ImageNet-1K                       | linear / softmax / MHLA                                 | 69.8 / 72.2 / 75.8 top-1, all at 5.7M parameters and 1.1G FLOPs [MHLA, 2026, Table 2]                                                          |
| MHLA    | DeiT-S, ImageNet-1K                       | MHLA                                                    | 81.0 top-1, against 79.8 for softmax and 77.6 for linear attention [MHLA, 2026, Table 2]                                                       |
| MHLA    | video generation, 31,500 tokens           | all linear / MHLA / FlashAttention                      | VBench 58.24 / 82.62 / 83.31 [MHLA, 2026, Section 5.3 Video Generation]                                                                        |

**Language and synthetic recall** (causal 1D sequences, not vision, perplexity lower-is-better)

| Paper          | Setting                                                  | Compared                               | Result                                                                                                                                                                                                          |
|----------------|----------------------------------------------------------|----------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Gated DeltaNet | S-NIAH-1 at 8K, 1.3B models                              | DeltaNet / Mamba2 / Gated DeltaNet     | 98.8 / 30.4 / 91.8 [Yang et al. 2024, Table 2]                                                                                                                                                                  |
| GDN-2          | S-NIAH-2 at 8K, recurrent-only 1.3B models trained at 4K | GDN-2 / Gated DeltaNet / KDA / Mamba-2 | 39.2 / 32.0 / 30.6 / 21.0 [Gated DeltaNet-2, 2026, Table 3; Gated DeltaNet-2, 2026, Section 4 Experiments, ‘Setup’]                                                                                             |
| Mamba-2        | 350M hybrid, Pile                                        | share of attention layers              | about 10% attention best: 8.26 against 8.60 perplexity for pure Mamba-2 [Dao and Gu 2024, Section 9.2 Language Modeling, ‘9.2.3 Hybrid Models: Combining SSD Layer with MLP and Att…; Dao and Gu 2024, Table 2] |
| Kimi Linear    | KDA:MLA ratio, 16 layers                                 | 0:1 (all MLA) to 15:1                  | 3:1 best, validation perplexity 5.65 [Kimi Team 2025, Table 1; Kimi Team 2025, Section 5.2 Ablation on Key Components of Kimi Linear]                                                                           |

Three patterns run through the table. First, in vision the gains come from where and how a token gathers information, through positional encodings, 2D recurrences, and token blocks. In MILA’s implementation the decay, computed as a recurrent scan, cut throughput from 1152 to 743 images per second [Han et al. 2024, Section 5.2 Empirical Analysis of the Differences], and positional encodings did better. Second, the delta-rule family improves recall on 1D sequences, but has no vision results in the papers read. Third, hybrids that keep some full softmax attention did better than the pure models they were compared with: about one layer in ten in Mamba-2’s language-model ablation [Dao and Gu 2024, Table 2], one in four in Kimi Linear (compared there with all-attention and with sparser hybrids, not with an all-KDA model), and the later two of four stages in Mamba2D’s backbone [Mamba2D, 2024, Section 5.1 Stage-wise Token Mixer Selection]. In MHLA’s video experiments, replacing 2/3 of the layers with MHLA [MHLA, 2026, Section 5.3 Video Generation] scored above both the all-MHLA model and the original, at a latency of 103 s against 81 s for all-MHLA and 166 s for the original [MHLA, 2026, Section 5.3 Video Generation]. Hybrids with local attention behave differently on long retrieval: in GDN-2’s experiments, with a sliding-window attention layer of 2K tokens after each recurrent layer, at 8K tokens on S-NIAH-1 the hybrid GDN-2 scores 27.4 [Gated DeltaNet-2, 2026, Table 3] against 97.8 for the recurrent-only model [Gated DeltaNet-2, 2026, Table 3]. At 4K tokens the hybrid does better than the recurrent-only model on S-NIAH-3 and MK-NIAH-1 but worse on S-NIAH-1 and S-NIAH-2: it scores 55.2, 57.9, 55.6, and 48.0 [Gated DeltaNet-2, 2026, Table 3] against 100.0, 93.0, 31.8, and 37.8 [Gated DeltaNet-2, 2026, Table 3], on S-NIAH-1, S-NIAH-2, S-NIAH-3, and MK-NIAH-1 in that order.

To judge whether a linear mixer is worth it for a given input, compare $N$ with the head dimension. From Section 1, softmax costs about $N/d$ times as much as plain linear attention per head. The delta rule costs more. As a token loop it adds the read $\mathbf{S}\bm{k}_t$ before each write, about 1.5 times plain linear attention, the factor the delta option of Figure 3 uses (ours). For the chunked kernel, at $d = C = 64$ and assuming that KDA’s count (Section 3f) takes two operations per multiply-add, a KDA head costs 1.25 times the chunked row of Section 1’s memory table, about 1.67 times if that row’s $C \times C$ products are counted over the causal half, and 2.5 times the non-chunked $4Nd^2$ (ours). It matches softmax attention at $N \approx 2.5d$ against the non-causal count $4N^2d$, or at $N \approx 5d$ against the causal count $2N^2d$. Under each convention the crossover is a few times $d$, far below the token counts of dense vision. For a whole model the ratio is smaller again, since the projections and MLPs cost the same for both.

## 7. Summary

**In short.** Softmax attention scores every patch against every other, so its cost grows with the square of the number of patches. Linear attention replaces the softmax with a similarity that lets all patches be summarised once in a memory of fixed size, so the cost grows only with the number of patches. The newer update rules form one family with two branches, one that forgets and one that corrects, joined by Gated DeltaNet, with later methods adding further controls. On images the memory needs a reading order, and a row-by-row order puts the patch above a whole row of steps away. The remedies are reading in several orders, a memory that runs over the grid, or no order at all. A single summary for the whole image makes every patch’s attention nearly the same, and blocks of patches restore the focus at a similar cost. The correcting rules are untested on images in the papers read, and hybrids that keep some softmax attention did better than the pure models they were compared with, except on recall beyond the window of a hybrid whose attention sees only nearby tokens.

- Softmax attention is quadratic because the exponential is applied to each query–key score before the scores meet the values. Replacing it by a factorised kernel makes attention linear in the number of tokens and turns it into a fixed-size memory.
- That memory only adds and has a fixed size. The primitives of Table 1 change how it is updated: decay lets it forget (Mamba-2), the delta rule lets it overwrite (DeltaNet), and later designs combine both (Gated DeltaNet), with a decay per key channel (KDA) and with separate erase and write gates (GDN-2).
- The primitives are nested as update equations: each row of Table 1 is a special case of a later row, so they can be implemented and compared as one family. The published models also differ in feature map, normalisation, gate parameterisation, and block design.
- On images, a recurrence needs an order, and a 1D order puts vertical neighbours $w$ steps apart and neighbouring slices $h w$ steps apart. Remedies are more scans, a 2D recurrence (Mamba2D), or no order at all (MILA).
- A global linear-attention map has rank at most $d$ and high entropy. Token-level blocks (MHLA) raise its rank at the same order of cost.
- The evidence for the delta-rule family is from language and synthetic recall. For vision it is untested in the papers read.
- Hybrids that keep some full softmax attention did better than the pure models they were compared with in Mamba-2, Mamba2D, and MHLA, and Kimi Linear’s 3:1 ratio beat both all-attention and sparser hybrids. The share of attention ranges from about one layer in ten to half the stages. GDN-2’s hybrid with 2K sliding-window attention beat the recurrent-only model on 4K S-NIAH-3 and MK-NIAH-1 but scored far lower on S-NIAH-1 and S-NIAH-2 beyond its window (Section 6).

## 8. Open problems

**In short.** The papers read leave five questions open. The update rules that correct the memory have been used only on one-dimensional sequences, not in a two-dimensional or two-way form on vision benchmarks. Several papers state that a one-way scan, in which each patch sees only the patches read before it, hurts spatial accuracy, but none isolates this effect within one architecture. Volumes such as CT scans are untested: the memory that runs over the grid is only suggested for three dimensions, and the block design was used for video. How focused the attention of the forgetting and correcting memories is on images has not been measured. And whether to divide the memory’s output by the sum of its weights, so that they add up to one, is unsettled: one paper drops this step for stability in language models, while another loses accuracy without it in vision.

- **Delta rules for grids.** The delta-rule primitives are causal 1D recurrences, and no bidirectional or 2D form is evaluated on vision benchmarks in the papers read. A decayed two-way scan also depends on the order of the tokens, but after subtracting the diagonal its two directions add up to one symmetric mask, $\alpha^{|t-s|}$ for a constant decay. The delta rule’s two passes do not combine into one fixed weighting (ours, checked numerically), so a two-way delta rule is an untested design choice.
- **Causal against non-causal, at matched cost.** Several of the papers read state that causal scans hurt spatial accuracy, but none isolates the effect in one architecture.
- **Volumes.** Mamba2D’s wavefront is suggested for 3D but untested. MHLA’s 3D blocks were used for video, not for volumetric scans.
- **Diagnostics.** Rank and entropy were measured for plain linear attention. How decayed and delta-rule maps behave on images has not been measured in the papers read.
- **The normaliser.** Mamba-2 removes it for stability in causal language models and normalises the output with a norm layer instead (Section 2). MILA loses five points without it in non-causal vision. Whether L2-normalised queries and keys with an output norm layer can replace it in non-causal vision is untested in the papers read.

## 9. Check yourself

**In short.** Five questions, with answers, on the main steps of the argument: why the plain memory cannot replace what it stored under a key, how much weight the patch directly above and the patch ten steps to the left receive under a row-by-row scan and under a memory that runs over the grid, how the newest update rule reduces to an older one, how many independent patterns a linear attention map can hold with and without blocks, and how much more softmax attention costs than linear attention for a large image. They use the equations of the Mechanism level and are shown there.

1.  Why can plain linear attention not replace the value stored under a key it has already seen, and which term of the delta rule makes this possible?
2.  Under a causal raster scan of a 32 × 32 grid with a constant decay of 0.9, what is the weight of the token directly above a given token? What is it under Mamba2D’s 2D recurrence, with the same decay? And for the token ten steps to the left, under each?
3.  Starting from the GDN-2 update, which settings of $\bm{a}_t$, $\bm{b}_t$, and $\bm{w}_t$ give Gated DeltaNet?
4.  For $N = 4{,}096$ tokens and $d = 64$, what is the largest possible rank of a linear-attention map? Of an MHLA map with $M = 16$ blocks?
5.  A 1024 × 1024 image is turned into tokens at stride 4. With $d = 64$, roughly how much more does softmax attention cost than linear attention, per head and layer?

Answers

1.  Plain linear attention adds $\bm{v}\bm{k}^\top$, so a second write under the same key adds a second value. The read returns their sum. The delta rule first subtracts what the memory returns for the key, through the term $-\beta_t \mathbf{S}_{t-1}\bm{k}_t\bm{k}_t^\top$, so with $\beta_t = 1$ and a unit key the old value is removed before the new one is written.
2.  Under the raster scan it is $32$ steps back: $0.9^{32} \approx 0.034$. Under Mamba2D it is one step back, with the fixed factor of one half: $0.9 / 2 = 0.45$. Ten steps to the left, the raster scan gives $0.9^{10} \approx 0.35$ and Mamba2D only $0.45^{10} \approx 3 \times 10^{-4}$: at each distance the 2D recurrence spreads the weight over all paths and favours the diagonal, so it is not closer in every direction.
3.  $\bm{a}_t = \alpha_t \mathbf{1}$, $\bm{b}_t = \beta_t \mathbf{1}$, $\bm{w}_t = \beta_t \mathbf{1}$.
4.  At most $64$ for linear attention. For MHLA the bound is the sum over blocks of $\min(N_b, d)$: with 16 blocks of 256 tokens each, $16 \times 64 = 1{,}024$, reached only when the mixing matrix has full rank (with uniform mixing it is 64 again).
5.  $N = 256 \times 256 = 65{,}536$, and the ratio is about $N / d = 1{,}024$.

## References

- Dao and Gu 2024. Transformers are SSMs. https://arxiv.org/abs/2405.21060
- Dao et al. 2022. FlashAttention. https://arxiv.org/abs/2205.14135
- Gated DeltaNet-2, 2026. Gated DeltaNet-2. https://arxiv.org/abs/2605.22791
- Han et al. 2024. Demystify Mamba in Vision. https://arxiv.org/abs/2405.16605
- Katharopoulos et al. 2020. Transformers are RNNs. https://arxiv.org/abs/2006.16236
- Kimi Team 2025. Kimi Linear. https://arxiv.org/abs/2510.26692
- Liu et al. 2021. Swin Transformer. https://arxiv.org/abs/2103.14030
- Liu et al. 2024. VMamba. https://arxiv.org/abs/2401.10166
- Mamba2D, 2024. Mamba2D. https://arxiv.org/abs/2412.16146
- MHLA, 2026. MHLA. https://arxiv.org/abs/2601.07832
- Wang et al. 2021. Pyramid Vision Transformer. https://arxiv.org/abs/2102.12122
- Yang et al. 2024. Gated Delta Networks. https://arxiv.org/abs/2412.06464
- Yu and Wang 2024. MambaOut. https://arxiv.org/abs/2405.07992
- Zhu et al. 2024. Vision Mamba. https://arxiv.org/abs/2401.09417
