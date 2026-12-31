# Performance accounting

Source: https://xserban.github.io/folia/frontier-systems/posts/f1-performance-accounting/ · Version 0.31 (2026-12-27) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Shah et al. 2024, Section 3.1 Producer-Consumer asynchrony through warp-specialization and pingpong schedul…], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture shows how to estimate on paper the duration of a training or inference step, its memory footprint, and the volume of data exchanged between accelerators. Lecture 0.1 is a useful introduction, but not required.*

## Introduction

Training a large model can occupy thousands of accelerators for weeks or months. An *accelerator* is a processor designed for the arithmetic of such models, for example a GPU. Whether the model fits into memory, and whether the run will take a month or a year, should be known before resources are allocated. A few multiplications and divisions on paper often answer both questions.

This lecture teaches how to estimate the duration of a training or inference step, its memory footprint, and the volume of data that the accelerators have to exchange. *Inference* is the use of a trained model, for example to generate text.

Four resources can limit such a step. The accelerator has to perform the *computation*. It has to *fetch* the operands from its memory, which takes time as well. The data must *fit* into this memory. If the model is distributed over several accelerators, they have to *communicate* partial results to each other. For each of the four, a simple rule converts the size of the model and the rates of the machine into seconds or bytes.

The results are of two kinds. A calculation with the peak rates of the machine yields a *lower bound*: the time cannot be shorter than this, so a plan that misses its deadline even at these rates can be ruled out. A calculation with measured rates yields an *estimate* of the expected time, which can be too high or too low. If a real step is much slower than the estimate, the cause should be identified.

**Outline.** The background section introduces the terms and the running example. §1 counts the operations, and §2 derives the time they require on one accelerator. §3 treats memory, and §4 the communication between accelerators. §5 combines these parts into an estimate of one whole training step and determines how many accelerators a job requires. §6 compares estimates with measured runs and shows how to diagnose a slow step.

**To remember.** Before a run, estimate four quantities: the compute time, the time to fetch data from memory, the memory footprint, and the communication time. Any of them can limit the step.

## Background: the basic ideas

**In short.** Training passes many tokens at a time through the model, forward and backward, whereas inference generates one token after another. In both cases an accelerator fetches operands from a large memory and computes with them, and the slower of the two activities determines the throughput. The running example of this lecture is a model with 70 billion parameters and 80 layers on H100 GPUs.

This section describes training and inference, the two rates that characterise an accelerator, and the model and machine of all later calculations. Readers who know the first two can go directly to the running example.

### Training and inference

A language model processes text as tokens, which are words or parts of words. It consists of many *layers*, applied one after another. In each layer the vector of numbers that represents a token is multiplied by large matrices of *weights*, the adjustable numbers of the model, which are also called parameters.

**One training step.** The model receives a batch of training data, for example 32 sequences of 4,096 tokens. In the *forward pass* the batch passes through all layers, and the model predicts each next token. The error of these predictions is summarised in a single number, the loss. The *backward pass* traverses the layers in the opposite order and computes the *gradient*, which indicates for every weight how it should change to reduce the loss. This requires intermediate results of the forward pass, the activations, which are stored until then. At the end the *optimiser*, the algorithm that updates the weights, applies one small change to all of them.

**Inference.** A trained model generates text without a backward pass. It first processes the whole prompt in one pass. Then it generates one token, appends it to the sequence, and computes the next. For each preceding token the model keeps some intermediate results in memory, so that they need not be recomputed. This store is called the KV cache, and it grows with the length of the sequence.

The difference that matters for performance is the number of tokens in one pass. In training, thousands of tokens use the same weights in the same pass, whereas in inference one user requires a full pass through all layers for a single token.

**To remember.** Pay attention to the number of tokens in one pass: thousands in training, but only one for each user during generation. It determines how much computation is performed for each read of the weights.

### Computing and fetching data

In most accelerators for large models, the weights reside in a large main memory beside the chip, called HBM. The compute units, which perform the arithmetic, are located on the chip itself. The chip can hold only a small part of the weights at any moment, so the rest has to be transferred repeatedly.

Two rates characterise such a machine. The first is the number of operations per second, where an *operation* is one addition or one multiplication. The usual abbreviation is FLOP, for floating-point operation, and a TFLOP/s is a trillion (10¹²) operations per second. The highest value that the hardware can reach is its *peak rate*. The second rate is the bandwidth of the memory, the number of bytes transferred to the chip per second. A terabyte (TB) is a trillion bytes.

An accelerator can fetch and compute at the same time. If the data arrive faster than they are used, the path from the memory is idle for part of the time, and computation determines the duration. If they arrive more slowly, the compute units wait. Figure 1 shows both cases for one matrix of weights. The resource that determines the duration is called the *bottleneck*. Accelerating any other part does not shorten the work.

**Figure 1.** The weights take the same 40 µs to fetch, whether one token uses them or 2,048. With one token the compute units finish after 0.1 µs and wait. With 2,048 tokens they require 278 µs, and the path from the memory waits. *Try:* estimate how many tokens would make the two times equal (about 295). *Simplified:* one matrix of 8,192 × 8,192 weights, 134 MB, on an H100 at the rates of the data sheet. The squares are symbols, and only the weights are counted as fetched.

**To remember.** Determine whether computation or data transfer is the bottleneck before optimising either, because only the slower one determines the throughput.

### The running example

All sections use the same model. It has 70 billion parameters and 80 layers, similar in shape to Llama 3 70B. In each layer a token is represented by a vector of 8,192 numbers, and this number is called the *width*. Each parameter is stored in BF16, a format of 16 bits or 2 bytes, so the weights occupy 140 GB.

The machine is NVIDIA’s H100 in the SXM5 version, a GPU used in many published training runs. It multiplies matrices at a peak rate of 989 TFLOP/s [Shah et al. 2024, Section 3.1 Producer-Consumer asynchrony through warp-specialization and pingpong schedul…], and its memory has a capacity and bandwidth of 80 GiB and 3.35 TB/s [Shah et al. 2024, Table 1]. We calculate with 80 GB, which is slightly less. These are the rates of the data sheet. Eight of these GPUs form one server.

**To remember.** The example has 70 billion parameters in 80 layers of width 8,192, on accelerators with 989 TFLOP/s, 3.35 TB/s, and 80 GB.

Symbols and units

The following symbols and units are used throughout the lecture. The size of the KV cache is explained as well.

| Symbol                    | Meaning                                                                              | In the example                      |
|:--------------------------|:-------------------------------------------------------------------------------------|:------------------------------------|
| $N$                    | number of parameters                                                                 | 70 billion                          |
| $W$, $Q$            | operations of a computation, bytes it transfers                                      |                                     |
| $P$, $B$            | peak rate of computation, bandwidth of the memory                                    | 989 TFLOP/s, 3.35 TB/s              |
| $I = W/Q$, $I^{*} = P/B$            | arithmetic intensity (operations per byte) of the work, balance point of the machine |                                     |
| $m$                    | tokens that share one read of the weights                                            |                                     |
| $b$, $s$            | sequences processed together, tokens in a sequence                                   | $s$ = 4,096                     |
| $L$, $h$, $a$ | layers, width (numbers for each token), attention heads                              | 80, 8,192, 64                       |
| $p$                   | members of a group that computes or communicates together                            | 8 for a layer, 64 for the gradients |
| $M$                   | bytes of a message, or of the buffer that a group sums                               |                                     |
| $\alpha$, $\beta$          | latency of a message, transfer time for each byte                                    |                                     |
| $\kappa$                   | bytes of KV cache for each token                                                     | 327,680                             |
| $D$                   | tokens of a whole training run                                                       |                                     |

**KV cache.** A model of similar shape with published figures is Qwen-2.5 72B. It requires 327.680 KB for each token [Zhao et al. 2025a, Table 1].

**Units.** One byte has 8 bits. Network links are rated in bits, so a network card of 400 Gbit/s transfers at most 50 GB/s. For memory capacity, some sources use powers of two: 1 GiB is 2³⁰ bytes, and 80 GiB are 85.9 GB. The peak rate was stated for another 16-bit format, FP16, and we use it for BF16 as well. A multiplication followed by an addition counts as two operations here. Some authors count it as one, and their figures are then half as large.

**To remember.** Check the units and the counting convention before dividing two hardware figures.

## 1. Counting operations and bytes

**In short.** Almost all the arithmetic of a language model consists of multiplying tokens by weights. Each weight contributes one multiplication and one addition for each token, so a forward pass requires 2 operations per parameter and token, and training requires 6. The compute of a whole training run is therefore 6 times the parameters times the tokens. For Llama 3 405B this reproduces the published budget. If many tokens share one read of the weights, many operations are performed for each byte that is fetched.

The first quantity to estimate is the number of operations in a job. In a language model nearly all of them belong to one kind of computation, the product of two matrices. Once this product is counted, the counts for a token, a step, and a whole training run follow by multiplication.

### A matrix multiply

A layer transforms the vector of a token into a new one: each new number is a weighted sum over all old numbers, with its own weight for each of them. This is a matrix multiply.

**A small example.** Let a token be a vector of 3 numbers, and let the new vector also have 3. The layer then has a matrix of 3 × 3 = 9 weights. For one token each weight is used in one multiplication and one addition, which makes 18 operations. In 16 bits the matrix occupies 18 bytes, so one operation is performed for each byte of weights that is fetched. Ten tokens together require 180 operations, but still only one read of the same 18 bytes.

> **Calculation.** A small example: One token: 3 × 3 weights × 2 operations = 18 operations; Weights: 3 × 3 × 2 bytes = 18 bytes; Ten tokens: 10 × 18 = 180 operations, with the same 18 bytes of weights

In general, $m$ tokens and a matrix of $k \times n$ weights require

$$
W = 2\,m\,k\,n
$$

operations, where the 2 stands for one multiplication and one addition. The bytes to transfer are those of $kn$ weights, $mk$ inputs, and $mn$ outputs, at 2 bytes each in 16 bits.

**The running example.** A typical weight matrix of our model has 8,192 × 8,192 entries and occupies 134 MB. For one token the inputs and outputs are negligible beside the weights, and the ratio is again about one operation per byte. A long prompt of 2,048 tokens requires 275 billion operations. Inputs and outputs now add half as many bytes again, 201 MB in all, which gives about 1,400 operations per byte.

> **Calculation.** The matrix of the running example: Weights: 8,192 × 8,192 × 2 bytes = 134 MB; One token: 2 × 8,192 × 8,192 = 134 million operations; 2,048 tokens: 275 billion operations; Bytes with 2,048 tokens: 134.2 MB of weights + 33.6 MB of inputs + 33.6 MB of outputs = 201 MB; 275 billion ÷ 201 MB = 1,365 operations for each byte

**To remember.** The more tokens share one read of the weights, the more operations are performed for each byte.

### One token through a model

A model with 70 billion weights is a long sequence of such matrices. If each weight is used once for each token, the cost of a token follows directly from the number of parameters.

**Forward.** Almost all weights of a language model belong to matrices that are multiplied by the activations. They stand in the feed-forward part of each layer (often called the MLP), and in the projections of its attention part, which is explained below. In both places each weight takes part in one multiplication and one addition for each token, which gives 2 operations. A model with $N$ parameters therefore requires $2N$ operations for each token in the forward pass [Pope et al. 2022, Section 2 Inference Cost Tradeoffs, ‘Compute costs’]. In our example this is 140 billion.

**Backward.** The backward pass computes two quantities for every weight matrix: the gradient of the weights, and the error that is propagated to the preceding layer. Each requires another matrix multiply of the same size as the forward one. The backward pass therefore costs twice as much as the forward pass, or $4N$.

Together, training costs about $6N$ operations for each token [Kaplan et al. 2020, Section 2.1 Parameter and Compute Scaling of Transformers]. The rule was stated by Kaplan and co-authors, who excluded the embedding matrices, which convert tokens into vectors, and the part that grows with the sequence length. For the example it gives 420 billion operations.

> **Calculation.** Operations for one token: Forward: 2 × 70 billion = 140 billion; Training: 6 × 70 billion = 420 billion

The part that grows with the sequence length is due to *attention*, in which each token is compared with the tokens before it. These comparisons multiply activations with each other and not with weights, so they do not appear in $N$. For large models they are typically much smaller and can often be excluded [Pope et al. 2022, Section 2 Inference Cost Tradeoffs, ‘Compute costs’]. In training they add 6 operations for each layer, each token of the sequence, and each number of the width. In our example, with 4,096 tokens in a sequence, this is 6 × 80 × 4,096 × 8,192, or 16 billion operations for each token, which adds 4% to the 420 billion. At a sequence length of about 131,000 tokens it would exceed all other operations together.

> **Calculation.** Attention in the running example: 6 × 80 layers × 4,096 tokens × 8,192 = 16.1 billion operations for each token; 16.1 ÷ 420 = 3.8%; At 131,072 tokens: 123%; In the step of §5: 3.8% of 7.0 s = 0.3 s

**To remember.** The forward pass costs 2N operations for each token, and training costs 6N.

Why the backward pass costs twice the forward pass

The rule of $6N$ follows from the shapes of the matrices: each weight matrix requires two further products in the backward pass.

Let $X$ hold the inputs of $m$ tokens, one row of $k$ numbers for each, and let $A$ be the matrix of $k \times n$ weights. The forward pass computes $Y = XA$ with $2mkn$ operations. The backward pass receives $\bar Y$, the gradient of the loss with respect to $Y$, which has the same shape as $Y$. Two products follow.

- *The error for the preceding layer:* $\bar X = \bar Y\,A^{\top}$, an $m \times n$ matrix times an $n \times k$ matrix, with $2mnk$ operations.
- *The gradient of the weights:* $\bar A = X^{\top}\,\bar Y$, a $k \times m$ matrix times an $m \times n$ matrix, with $2kmn$ operations.

Both have the size of the forward product, so forward and backward pass together cost three times the forward pass, or $6N$ for each token.

The second product requires $X$, the input from the forward pass. This is why activations have to be stored or recomputed in training (§3).

**To remember.** In the backward pass each weight matrix requires two further products of the same size.

When attention has to be counted

Attention requires operations of its own, and their share increases with the sequence length. For long sequences $6N$ can be a substantial underestimate, and published figures do not always state whether attention is included.

A token that is compared with $j$ others costs $4jh$ operations in each layer: $2jh$ for the attention scores, which are the results of the comparisons, and $2jh$ for the weighted sum of the corresponding values. A token attends only to those before it, so $j$ is $s/2$ on average. The backward pass again costs twice the forward pass. In training this gives $6Lsh$ operations for each token.

The report on the model PaLM counts twice as many, $12Lsh$ in our symbols [Chowdhery et al. 2022, Appendix B Compute Usage and Environmental Impact]. It includes comparisons with later tokens, which many programs compute and then discard.

The share of attention increases in proportion to the sequence length. At 4,096 tokens it is 3.8% or 7.7% of $6N$, depending on the counting convention. The rule assumes that every token is compared with all those before it. Designs that avoid this are the subject of Lecture 3.2 (§3 to §6).

**To remember.** At long contexts attention is no longer negligible, so state whether it is counted.

### A whole training run

The operations of a whole run follow from those of one token. If training costs $6N$ for each token, a run over $D$ tokens requires

$$
C \approx 6\,N\,D
$$

operations. The rule can be compared with a published budget. Llama 3 405B has 405 billion parameters and was trained on 15.6 trillion tokens [Grattafiori et al. 2024, Section 1 Introduction]. The rule gives about 3.8 × 10²⁵ operations, and the report also states 3.8 × 10²⁵ [Grattafiori et al. 2024, Section 3.2 Model Architecture].

> **Calculation.** The budget of Llama 3 405B: 6 × 405 billion × 15.6 trillion = 3.79 × 10²⁵ operations

**A mixture of experts.** Many recent models do not use all their parameters for each token. In a mixture of experts, some layers consist of many parallel subnetworks, the experts, and each token is routed to only a few of them. DeepSeek-V3 has 671 billion parameters, of which only 37 billion are active for a token [Zhao et al. 2025a, 2.2. Cost-Effectiveness of MoE Models, ‘2.2.1. Reducing Computational Requirements for Tr…]. The operations follow the active parameters: 6 × 37 billion is 222 billion for each token. DeepSeek itself reports approximately 250 billion [Zhao et al. 2025a, 2.2. Cost-Effectiveness of MoE Models, ‘2.2.1. Reducing Computational Requirements for Tr…], or 13% more than our estimate. The memory has to hold all 671 billion (§3).

> **Calculation.** Operations of DeepSeek-V3 for each token: Active parameters: 6 × 37 billion = 222 billion; All parameters: 6 × 671 billion = 4,026 billion; 250 ÷ 222 = 1.13

**To remember.** Multiply 6 by the active parameters and by the tokens. For Llama 3 405B this reproduces the published budget.

## 2. Time on one accelerator

**In short.** Two times limit every computation: the compute time and the time to fetch the data. The larger one is the least time possible. An H100 can perform about 295 operations while one byte arrives, and work with fewer operations per byte is limited by the memory. Processing a prompt stays well above this point. Generating a token for one user stays far below it, because all weights are read for a single token. Serving more users together raises the throughput, but each user adds a KV cache that has to be read as well.

The duration of a job does not follow from its operations alone. The same number of operations can take a hundred times longer in one program than in another, although both run on the same chip, because the rate at which data arrive also limits the computation. This explains why a chat model processes a long prompt quickly and then generates its answer word by word.

### Two limits on time

Let $W$ be the operations of a computation and $Q$ the bytes it has to fetch. With $P$ for the peak rate of the machine and $B$ for the bandwidth of its memory, the compute time and the fetch time are

$$
T_{\text{compute}} = \frac{W}{P}, \qquad T_{\text{fetch}} = \frac{Q}{B} .
$$

If the two overlap completely, the work takes as long as the larger of the two [Reddi 2026, Section 4.1 Node (Single-Accelerator Resources)]. No program with these operations and bytes can be faster, so this is the lower bound.

If the machine performs one after the other, the two times add up. The sum is never more than twice the larger time. It is not an upper bound, because programs do not reach the peak rates, and every computation has some fixed overhead for starting.

**The running example.** In Figure 1 the prompt of 2,048 tokens required 278 µs for the computation and 40 µs for fetching the weights. With inputs and outputs, fetching takes 60 µs. The lower bound is 278 µs, and the sum 338 µs.

> **Calculation.** The two times for the prompt of 2,048 tokens: Computation: 275 billion ÷ 989 TFLOP/s = 278 µs; Fetching: 201 MB ÷ 3.35 TB/s = 60 µs; Sum: 338 µs

A computation with several parts is estimated part by part: the larger time is determined for each part, and these times are then summed. We use this in §5.

**To remember.** Calculate both times and take the larger one as the lower bound.

### The roofline

Two ratios, one for the work and one for the machine, indicate in advance which of the two times is the larger one.

The ratio for the work is its number of operations per byte, $I = W/Q$, called arithmetic intensity. The ratio for the machine is the number of operations it can perform while one byte arrives, $I^{*} = P/B$. We call it the *balance point*. In the literature it is also called the ridge point. For the H100 it is about 295. Work with an intensity below 295 operations per byte is limited by the memory bandwidth, or *memory-bound*. Work with a higher intensity is limited by the peak rate of computation, or *compute-bound*.

> **Calculation.** Balance point of the H100: 989 TFLOP/s ÷ 3.35 TB/s = 295 operations per byte

The attainable rate is

$$
\min(P,\; B \cdot I) .
$$

Drawn as a graph, this gives a slanted line, where the memory bandwidth is the limit, and a flat line, where the peak rate is. They meet at the balance point. The outline resembles a roof, so the model is called the roofline. Figure 2 shows it for the H100. On the slanted line the attainable rate increases in proportion to the arithmetic intensity. With 1 operation per byte the H100 reaches at most 0.3% of its peak, and with 100 about a third.

> **Calculation.** Attainable rate below the balance point: 1 operation per byte: 3.35 TFLOP/s, or 0.3% of the peak; 100 operations per byte: 335 TFLOP/s, or 34%

**Figure 2.** Below 295 operations for each byte read, an H100 waits for its memory. Generating one token for one user has an arithmetic intensity of about 1 operation per byte and can reach 0.3% of the peak. Processing a prompt of 2,048 tokens lies beyond the balance point and can reach all of it. *Try:* increase the number of users. The point moves right, but stops at 104, because each user adds a KV cache that has to be read too. *Simplified:* rates of the data sheet, 4,096 tokens for each user, and no check whether the caches fit into the memory.

In 16 bits the balance point also indicates how many tokens have to share one read of the weights: 295 if only the weights are counted, and about 320 for our matrix with inputs and outputs. Lecture 1.2 compares the balance points of chips.

**To remember.** Below about 295 operations per byte, an H100 is memory-bound: it waits for its memory.

### Processing a prompt and generating text

Inference has two phases with very different throughput. The model first processes the input and then generates the output [Pope et al. 2022, Section 2 Inference Cost Tradeoffs]. Both phases use the same weights and require the same $2N$ operations for each token. They differ in how many tokens share one read of the weights.

In the first phase, called prefill, all tokens of the prompt pass through the model together. All of them share one read of the weights. For a prompt of 2,048 tokens, §1 (“A matrix multiply”) calculated for a typical weight matrix 275 billion operations and 201 MB of weights, inputs, and outputs, or about 1,400 operations per byte. This is almost five times the balance point of 295, so the accelerator can operate near its peak rate.

In the second phase, called decode, each new token depends on the one before it, so the tokens of one answer cannot be computed together. For every single token all the weights have to be read again.

**A worked example.** Our 70B model serves one user. The weights occupy 140 GB and do not fit on one H100 with 80 GB, so we use two and assign one half to each.

- *Fetching.* Both read their half at 3.35 TB/s. This takes 20.9 ms.
- *Computation.* 140 billion operations at twice 989 TFLOP/s take 0.07 ms.

The limit for one user is therefore 48 tokens per second, whatever the peak rate of the chips. A published calculation obtains the same 20.9 ms for a model of this size [Reddi 2026, Section 6.1 Empirical Anchors].

> **Calculation.** One token on two H100s: Fetching: 140 GB ÷ (2 × 3.35 TB/s) = 20.9 ms; Computation: 140 billion ÷ (2 × 989 TFLOP/s) = 0.07 ms; 1 ÷ 20.9 ms = 48 tokens per second

Prefill behaves differently. The 2,048 tokens of the prompt take at least 145 ms on the same two chips, which is only 0.07 ms for each token.

> **Calculation.** A prompt of 2,048 tokens on two H100s: 2,048 × 140 billion ÷ (2 × 989 TFLOP/s) = 145 ms; 145 ms ÷ 2,048 = 0.07 ms for each token; 20.9 ÷ 0.07 = about 300

In decode, a chip with twice the peak rate would change nothing for this user. A memory with twice the bandwidth, or weights stored in half as many bytes, would halve the time.

**To remember.** In decode for one user, every token requires a read of all weights, so memory bandwidth determines the time.

### Larger batches

If several users are served in one batch, one read of the weights produces a token for each of them. This does not remove the limit, because each user has a separate KV cache, which the model reads in full for every new token. At large batch sizes and long sequences, reading the caches takes most of the time spent on fetching [Pope et al. 2022, Section 2 Inference Cost Tradeoffs, ‘Memory costs’].

**The running example.** For each token, every one of the 80 layers stores two vectors of 1,024 numbers of 2 bytes. This makes about 328 KB for a token, and 1.34 GB for a user with 4,096 tokens. Beside the weights, our two H100s have 20 GB left, which is enough for 14 such users if nothing else requires memory. One decode step then reads about 159 GB instead of 140 and takes at least 23.7 ms instead of 20.9. The throughput of the two chips rises to at most about 590 tokens per second, from 48.

> **Calculation.** Fourteen users on two H100s: KV cache of one user: 4,096 × 327,680 bytes = 1.34 GB; Free memory: 160 − 140 = 20 GB, enough for 14 users; Bytes in one step: 140 + 14 × 1.34 = 158.8 GB; 158.8 GB ÷ 6.7 TB/s = 23.7 ms; 14 ÷ 23.7 ms = 591 tokens per second

The gain diminishes with every further user. If there were room for 104 users, their caches would be as large as the weights. Beyond that, most of the bytes read are no longer shared. Lecture 3.2 §1 describes models that require fewer bytes for each token, and Lecture 7.2 §5 caches stored with fewer bits.

> **Calculation.** When the caches are as large as the weights: 140 GB ÷ 1.34 GB = 104 users

**To remember.** A larger batch shares the read of the weights, but not the KV cache that each user adds.

The limit for long contexts

With long contexts, even an unlimited batch may be too small to make a decode step compute-bound. To show this, we let the number of users $b$ grow without bound. One step performs $2Nb$ operations. It reads $2N$ bytes of weights and $b\,s\,\kappa$ bytes of caches, where $\kappa$ is the size for each token. The arithmetic intensity is

$$
I = \frac{2Nb}{2N + b\,s\,\kappa} \;\longrightarrow\; \frac{2N}{s\,\kappa} \quad\text{for large } b .
$$

At $s$ = 4,096 tokens the limit is 104, far below the balance point of 295. At 1,024 tokens it is 417, which is above it.

> **Calculation.** The limit at two lengths: 4,096 tokens: 2 × 70 billion ÷ (4,096 × 327,680 bytes) = 104 operations per byte; 1,024 tokens: 417

Even the second result is too optimistic, because it combines two kinds of work that cannot compensate for each other: the products with the weights, which can use the compute units well, and the reads of the caches, which cannot. With 1,000 users and 1,024 tokens each, the first takes about 71 ms and the second 50 ms. The step takes at least 121 ms if the two follow each other, whereas a single sum of all bytes would give only 71 ms. The caches would also require 336 GB, far more than two H100s have. The limit has to be calculated for each kind of work separately.

> **Calculation.** 1,000 users with 1,024 tokens each, on two H100s: Products with the weights: 1,000 × 140 billion ÷ (2 × 989 TFLOP/s) = 70.8 ms; Reading the caches: 336 GB ÷ 6.7 TB/s = 50.1 ms; Together 121 ms, and 71 ms if all bytes are counted in one sum

**To remember.** At 4,096 tokens in our example, no batch size makes the whole decode step compute-bound.

## 3. Memory

**In short.** Training stores much more than the weights. With the common optimiser Adam and 16-bit weights, it requires about 16 bytes for each parameter, or 20 if a second copy of the gradients is kept in 32 bits. For 70 billion parameters this is 1.12 TB, the memory of fourteen accelerators with 80 GB. Activations are added to this, and they grow with the batch size and the sequence length. Inference requires only the weights and a KV cache for each user.

The limits on time in §2 hold only if everything fits into the memory. A job that exceeds the capacity by one gigabyte usually stops with an error. The memory footprint is found by adding up all parts, and in training the weights are one of the smaller terms.

### The training state

Training stores more than the value of each weight. It also keeps the gradient, which indicates how the weight should change now, and running averages of earlier gradients.

The table lists what is stored for each parameter with Adam, a widely used optimiser. The forward and backward pass compute with 16-bit numbers, whereas the optimiser uses 32-bit numbers, because its updates are very small. This combination is called mixed precision.

| What is stored                 | Why                                               | Bytes for each parameter |
|:-------------------------------|:--------------------------------------------------|-------------------------:|
| Weights, 16 bits               | for the forward and backward pass                 |                        2 |
| Gradients, 16 bits             | the direction of the next update                  |                        2 |
| Weights, 32 bits (master copy) | a precise copy that accumulates the small updates |      4 (optimiser state) |
| First moment                   | the running average of the gradients              |      4 (optimiser state) |
| Second moment                  | the running average of their squares              |      4 (optimiser state) |
| Sum                            |                                                   |                       16 |

A published count arrives at the same 16 bytes [Rajbhandari et al. 2019, Section 3.1 Model States: Optimizer States, Gradients and Parameters]. Many programs sum the gradients in an additional 32-bit copy, which adds 4 bytes. The Ultra-Scale Playbook, a practical guide to large training runs, uses these 20 bytes as its baseline [Hugging Face, Ultra-Scale Playbook, t8]. The configuration of a program states which of the two it uses. The three rows marked *optimiser state* make up 12 of the 16 bytes.

**The running example.** At 16 bytes the training state of our model occupies 1.12 TB, and at 20 bytes 1.4 TB. The first number is exactly the memory of fourteen H100s.

> **Calculation.** Training state of the running example: 16 bytes × 70 billion = 1.12 TB; 20 bytes × 70 billion = 1.4 TB; 1.12 TB ÷ 80 GB = 14 accelerators

**To remember.** Training requires about 16 bytes for each parameter, or 20 with an additional 32-bit copy of the gradients.

Why 32-bit copies are kept

Training does not store everything in 16 bits. That would halve the memory footprint, but many updates of the weights would have no effect.

A number in BF16 has a precision of only two to three decimal digits. Just above 1, the next number that can be represented is 1.0078. A weight of 1 that should change by 0.001 is rounded back to 1, and the update is lost. If a thousand such updates are accumulated in a 32-bit copy, the weight changes by 1. The optimiser therefore updates the 32-bit master copy, and a rounded version of it is used in the next forward pass.

> **Calculation.** Spacing of 16-bit numbers: Just above 1, neighbours are 1/128 = 0.0078 apart; Half of that is 0.0039, so adding 0.001 changes nothing

The gradients are sometimes kept in 32 bits for a similar reason. They are often the sum of many small contributions, one from each part of the batch.

Mixed precision thus saves no memory in the training state itself. Training entirely in 32 bits requires 4 bytes for the parameter, 4 for the gradient, and 8 for the optimiser [Hugging Face, Ultra-Scale Playbook, ¶49], which is again 16. The benefit lies in faster computation and in smaller activations.

**To remember.** A small update of a 16-bit weight can be lost to rounding.

### Activations

The second large part of the memory footprint consists of the activations. During the backward pass each layer requires the inputs it had in the forward pass, so these are stored until the backward pass reaches the layer.

Unlike the training state, the activations grow with the number of tokens. For each token, a layer stores about 34 bytes for each number of the width. The count was derived for an older design of the layer, but it is accurate enough for a plan:

$$
\text{activations} \approx 34 \times \text{tokens} \times \text{width} \times \text{layers} .
$$

**The running example.** For one sequence of 4,096 tokens this gives 91 GB, more than the capacity of an H100. Twice as many sequences require twice the memory.

> **Calculation.** Activations of one sequence of 4,096 tokens: 34 × 4,096 × 8,192 × 80 = 91 GB; Over eight accelerators: 91 ÷ 8 = 11.4 GB

One part is excluded from the rule: the attention scores, the results of comparing each token with others. They grow with the square of the sequence length and would require more than four times as much memory as all the rest. Programs avoid storing them. They either recompute the scores when the backward pass requires them, or use a method such as FlashAttention that never stores them as a whole.

Computing something again to save memory is called activation recomputation, and it can be extended to everything in a layer. The overhead is then higher, because the forward pass is performed twice. In a test on one layer of a model with 22 billion parameters, recomputing only the attention scores took 7% more time, and recomputing the whole layer 39% [Korthikanti et al. 2022, Section 6.2 Execution Time per Layer].

**To remember.** Activations grow with the batch size and the sequence length. They can be recomputed to save memory, at the cost of a longer step.

The formula for activations

This box gives the full formula behind the factor 34, and its form for a layer that is divided over accelerators. It was derived by Korthikanti and co-authors, who added up all intermediate results that a layer has to store. For $b$ sequences of $s$ tokens, a width of $h$, and $a$ attention heads, a layer stores

$$
s\,b\,h\left(34 + 5\,\frac{a\,s}{h}\right) \text{ bytes,}
$$

if the model is not divided over accelerators [Korthikanti et al. 2022, Section 4.1 Activations Memory Per Transformer Layer]. The first term adds up what the attention part, the feed-forward part, and the normalisation of a layer store for each token. The second belongs to the attention scores and grows with the square of the sequence length. In our example it would increase the 91 GB to 521 GB.

> **Calculation.** The formula with the numbers of the example: s·b·h = 4,096 × 1 × 8,192 = 33.6 million; 5·a·s/h = 5 × 64 × 4,096 ÷ 8,192 = 160; One layer: 33.6 million × (34 + 160) = 6.5 GB, and 80 layers: 521 GB; Without the second term: 80 × 33.6 million × 34 = 91 GB

Dividing a layer over $p$ accelerators divides this by $p$ only if two methods are combined. *Tensor parallelism* splits the matrix products, and sequence parallelism splits the operations between them. With both, the memory is the formula divided by the number of accelerators [Korthikanti et al. 2022, Section 4.2 Model Parallelism, ‘4.2.2 Sequence Parallelism’].

**Other models.** The count assumes a simple feed-forward part and dropout, a method that switches off random activations during training. Our model differs in both, so 91 GB is an estimate. A count for its own design, in Lecture 4.1 §6, gives 33.5 bytes in place of 34, and therefore 90 GB.

**To remember.** The part that grows with the square of the sequence length need not be stored.

### Dividing memory over accelerators

There are two basic ways to distribute a state of 1.12 TB over many accelerators.

**Splitting each layer.** Several accelerators form a group. Each holds a part of every weight matrix, and all of them process the same sequences together. We use groups of eight H100s, because a server contains eight, connected by fast links. Each accelerator then holds an eighth of the training state. It also holds an eighth of the activations, if the operations between the matrix products are split as well.

**Several groups.** To use more accelerators, the group is replicated, and each group processes different sequences. We take 64 groups, or 512 accelerators. In one step each group processes 32 sequences of 4,096 tokens, one at a time, so that only the activations of one sequence are in memory. The gradients of the 32 sequences are summed as they are computed, which is called gradient accumulation.

Every group now holds the whole training state, but not all of this replication is necessary. The optimiser state is required only at the end of a step, when the weights are updated. Each of the 64 groups can therefore store one part of it, update the same part of the weights [Rajbhandari et al. 2019, Section 5.1 P os : Optimizer State Partitioning], and send the new weights to the others. This is the first stage of a method called ZeRO (Rajbhandari et al. 2019).

The second stage divides the gradients too, which are then communicated after each sequence. The third stage divides the weights as well, so that a group must collect the weights of a layer from the others each time before it uses them.

**The running example.** Figure 3 adds up the parts for one accelerator. If every group keeps its whole state, the footprint is 151 GB. With the optimiser state divided, 4 bytes for each parameter remain, and the other 12 are divided by 64. This gives 48 GB including the activations, and the job fits. The second and third stages would require 31 and 14 GB. Both have a communication cost. In the second stage the gradients would be sent for each of the 32 sequences, which takes about 11 s in a step between servers. In the third stage collecting the weights, forward and backward, would take about 22 s more. We therefore divide only the optimiser state.

> **Calculation.** Memory of one accelerator among 512: Training state without division among the 64 groups: 1,120 ÷ 8 = 140 GB; Optimiser state divided: (4 + 12 ÷ 64) × 70 billion ÷ 8 = 36.6 GB; Gradients too: (2 + 14 ÷ 64) × 70 billion ÷ 8 = 19.4 GB; Weights too: 16 ÷ 64 × 70 billion ÷ 8 = 2.2 GB; Each time 11.4 GB of activations are added

> **Calculation.** Sending gradients and collecting weights for every sequence: Once: 63/64 × 17.5 GB ÷ 50 GB/s = 0.345 s; Gradients for 32 sequences: 32 × 0.345 s = 11 s; Weights, forward and backward: 64 × 0.345 s = 22 s

**Figure 3.** Memory on each of 512 accelerators, in 64 groups of eight that each divide the model among their members. If every group keeps its whole training state, an accelerator requires 151 GB. Dividing the optimiser state among the groups reduces this to 48 GB, which fits. *Try:* choose 20 bytes, or 16,384 tokens, and see which ways still fit. *Simplified:* our calculation for an assumed shape of the model, one sequence at a time, without communication buffers or the memory of the software.

Our sum contains only the training state and the activations. A plan should add a margin for the memory that the training software itself occupies on each accelerator, such as the runtime of the framework and the compiled programs, and for the buffers used in communication.

**To remember.** Add up all parts for one layout before deciding that it fits, and check what the layout has to communicate.

### Memory for serving

After training, gradients, optimiser state, and stored activations are no longer required. The memory then holds mainly two things: the weights, and a KV cache for every user.

The weights occupy 140 GB in our example, or 70 GB if they are stored in 8 bits. The size of the caches depends on the load of the service. With 64 conversations of 4,096 tokens each, they occupy 86 GB. Together this is 226 GB, or at least three H100s.

> **Calculation.** 64 conversations of 4,096 tokens: 64 × 1.34 GB = 86 GB of KV cache; 140 + 86 = 226 GB, or 2.8 times the memory of one accelerator

For a mixture of experts the balance is different. DeepSeek-V3 uses 37 billion parameters for each token, but all 671 billion have to be in memory, because the next token may be routed to other experts. In 8 bits this is 671 GB.

**To remember.** For a service, add up the weights and a KV cache for every user. With many users the caches can exceed the weights.

## 4. Communication

**In short.** Every message costs a fixed latency and a transfer time for each byte, and a collective operation can start only when its slowest member is ready. To sum a buffer, a group can pass it around a ring. Each member then sends almost twice the buffer, whatever the size of the group, but the latency increases with every member. Splitting each layer requires communication in every layer and belongs on the fastest links, whereas groups that process different data exchange gradients once in each step. More accelerators divide the computation, but not all of the communication, so each further one contributes less.

If a model is distributed over accelerators, each of them requires results from the others, which have to be communicated. Even the fast links between the GPUs of one server have several times less bandwidth than the memory of a GPU, so an exchange can take longer than the computation it serves.

### The time of one message

The time of a message depends on its size, as in fetching from memory, and also on a fixed delay. Before the first byte arrives, both sides have to prepare the transfer, which takes some time even for a message of one byte.

The usual estimate for a message of $M$ bytes has these two parts [Won et al. 2026a, 4.6. Heterogeneous Networks]:

$$
T = \alpha + M\,\beta .
$$

Here $\alpha$ is the fixed delay, called latency, and $\beta$ is the transfer time for each byte, the reciprocal of the bandwidth.

**An example.** Let the latency be 5 µs and the bandwidth 100 GB/s, two round numbers that we assume. A message of 1 KB takes 5 µs, nearly all of which is latency. A message of 1 MB takes 15 µs. A message of 1 GB takes 10 ms, and the latency is negligible. A thousand messages of 1 KB, sent one after another, take 5 ms, against 15 µs for one message of 1 MB.

> **Calculation.** Three messages: 1 KB: 5 µs + 1 KB ÷ 100 GB/s = 5.01 µs; 1 MB: 5 µs + 10 µs = 15 µs; 1 GB: 5 µs + 10 ms = 10 ms; 1,000 messages of 1 KB: 1,000 × 5.01 µs = 5 ms

**Waiting for the slowest accelerator.** The estimate starts when all participants are ready [Devraj et al. 2026, 2.3. The Synchronization Delay]. In a real step the accelerators finish their computations at slightly different times, and those that finish early have to wait. A study of fine-tuning on servers with eight GPUs considered the exchanges inside the layers. An accelerator can spend nearly 40% of their time waiting [Devraj et al. 2026, 1. Introduction] for the slowest one, the straggler, and in some cases more than 80% [Devraj et al. 2026, 3.3. Severity of the Synchronization Delay]. The straggler differs from one exchange to the next [Devraj et al. 2026, 1. Introduction].

**To remember.** Each message costs a fixed latency and a transfer time for each byte, and communication begins only when the slowest participant is ready.

### Operations of a whole group

Accelerators often require a common result of a whole group. At the end of a training step, for example, each of our 64 groups has a gradient from its own data, and all of them require the sum. An operation in which a whole group takes part is a collective. The one that gives every member the sum is an all-reduce.

If one accelerator collected and summed all gradients, its link would be overloaded while the others were idle. A better algorithm is the *ring*, shown in Figure 4, in which each accelerator sends only to its neighbour, and all of them send at the same time. The buffer is divided into as many pieces as there are members, and the pieces travel around the ring twice. On the first trip, each piece accumulates the contributions of all members (reduce-scatter), after which every member holds one finished piece. On the second trip, the finished pieces are passed on to all members (all-gather).

**Figure 4.** An all-reduce in a ring of four accelerators. At the start each one has its own contribution to all four pieces of the buffer. After the first trip each holds one finished piece, to which all four have contributed. After the second trip each holds all of them. On each trip an accelerator sends three quarters of the buffer. *Try:* estimate how much each of eight members sends on both trips together (1.75 times the buffer). *Simplified:* all members start at the same time, and unfinished pieces are not drawn.

With $p$ members and a buffer of $M$ bytes the ring takes [Reddi 2026, Section 4.4 Fleet (Multi-Node Coordination)]

$$
T = 2(p-1)\,\alpha + 2\,\frac{p-1}{p}\,M\,\beta .
$$

The first term is the latency, which increases with every member. The second is the transfer time, and it shows that each member sends the buffer almost twice: 1.75 times in a group of eight.

With eight accelerators and the round numbers from above, the latency is 70 µs. The transfer of a buffer of 1 MB adds only 17.5 µs, and that of 1 GB adds 17.5 ms.

> **Calculation.** A ring of eight accelerators: Latency: 2 × 7 × 5 µs = 70 µs; Transfer of 1 MB: 2 × 7/8 × 1 MB ÷ 100 GB/s = 17.5 µs; Transfer of 1 GB: 17.5 ms; Equal at 8 × 5 µs × 100 GB/s = 4 MB

**Which bandwidth to use.** The links inside a server with H100s are rated at 450 GB/s in each direction [How to Scale Your Model, Ch. 12, ¶43]. The authors of *How to Scale Your Model* measured an all-reduce on such a server. They observed close to 370 GB/s, and only with very large buffers [How to Scale Your Model, Ch. 12, ¶85]. For a buffer of 58 MB it was only around 150 GB/s [How to Scale Your Model, Ch. 12, ¶86]. Such measured values already include the latency. For an expected time, use a bandwidth measured with buffers of about the same size. The rated bandwidth gives the lower bound.

**To remember.** In a ring, each member sends less than twice the buffer. Calculate with a bandwidth measured for buffers of that size.

The cost of a ring, and a tree

The formula of the ring follows from counting its rounds. A tree requires fewer rounds, but transfers more data in each.

**Derivation.** The buffer is divided into $p$ pieces of $M/p$ bytes. In each round every member sends one piece to its neighbour, which takes $\alpha + (M/p)\beta$. After $p-1$ rounds each piece has accumulated all contributions. After another $p-1$ rounds every member has all pieces. This gives $2(p-1)$ rounds, and the formula follows. The two terms are equal for a buffer of $M^{*} = p\,\alpha/\beta$, which is 4 MB in the example above.

**Assumptions.** Each link operates in both directions at the same time and carries no other traffic. The bandwidth is the one for a single direction. Data sheets often state the sum of both directions, and with that number the calculated transfer time is only half of the correct one.

**A tree.** For small buffers the number of rounds matters more than the bytes. In a tree, pairs of members sum their buffers, then pairs of pairs, and so on. With 64 members this requires 6 rounds up and 6 down, against 126 rounds in the ring. In its simplest form each round sends the whole buffer, so a tree is slow for large ones. Communication libraries select the algorithm by the size of the buffer and of the group.

**To remember.** A ring suits large buffers, and a tree small ones.

### What each way of splitting sends

Section 3 divided a model in two ways, and there are two more. The communication cost of each depends on how often the parts exchange data, and on the volume of each exchange.

- Data parallelism is the name for our 64 groups. Each has the whole model and processes different data.
- Tensor parallelism splits every weight matrix, as inside our groups of eight.
- Pipeline parallelism assigns some of the layers to each accelerator, and activations pass from one to the next.
- Expert parallelism places the experts of a mixture of experts on different accelerators and routes each token to its experts.

Our example uses the first two.

**Data parallelism** exchanges the gradients. An accelerator holds an eighth of the weights, so it has 140 ÷ 8 = 17.5 GB of gradients, which are exchanged once in a step.

**Tensor parallelism** exchanges activations. In a matrix multiply each new number is a sum over all old numbers of the token (§1). If the weight matrix is divided, each accelerator can compute only a partial sum, and the partial sums have to be added up. A layer has two parts, attention and feed-forward, and each requires one such sum. The backward pass requires two more, so there are four all-reduces in each layer [Shoeybi et al. 2019, Section 3 Model Parallel Transformers] for every sequence. The buffer holds one vector for each token:

$$
\text{bytes of one exchange} = \text{tokens} \times \text{width} \times 2 .
$$

In our example this is 4,096 × 8,192 × 2, or 67 MB, four times for each layer and sequence.

To divide the activations as well as the weights (§3), the program also splits the computation along the sequence, which is called sequence parallelism. In the backward pass each member must then collect the whole input of each of the two parts once more [Korthikanti et al. 2022, Section 4.2 Model Parallelism, ‘4.2.2 Sequence Parallelism’]. These further exchanges increase the bytes by a quarter.

**Where the exchange belongs.** In our example, eight accelerators require 0.9 ms to compute one layer forward for one sequence. One exchange takes 0.78 ms at the 150 GB/s measured inside a server, and there are two of them. If the eight accelerators stood in eight different servers, every byte would cross the network, and at an assumed 50 GB/s for each GPU a single exchange would take 2.3 ms.

> **Calculation.** One layer and one sequence on eight accelerators: Computation, forward: 2 × 70 billion ÷ 80 × 4,096 ÷ (8 × 989 TFLOP/s) = 0.9 ms; One all-reduce of 67 MB: 1.75 × 67 MB ÷ 150 GB/s = 0.78 ms; At 50 GB/s, with one accelerator in each server: 2.3 ms

Tensor parallelism is therefore usually confined to a server or a fast rack, and the slower network carries the gradients. Part 4 of the course treats the four ways one by one.

**To remember.** A split that communicates in every layer belongs on the fastest links.

### Adding accelerators to the same job

A step becomes shorter if more accelerators share the same batch, because each has less to compute. This is called strong scaling. The compute time decreases as planned, but the communication time does not always decrease with it.

With twice as many groups, each group in our example has half as many sequences. The computation and the exchange inside the layers are halved. The exchange of the gradients is not, because every accelerator still holds 17.5 GB of them. Relative to the computation it has doubled.

**A measured case.** ByteDance evaluated its training system MegaScale on a model with 175 billion parameters, with an increasing number of GPUs and a constant batch size [Jiang et al. 2024, Section 6.1 Training Performance]. From 3,072 to 12,288 GPUs the time for one step decreased from 23.66 s [Jiang et al. 2024, Table 2] to 6.34 s [Jiang et al. 2024, Table 2]. Four times the GPUs gave a speed-up of 3.73. The share of the peak rate that was used for the model decreased from 59.1% to 55.2% [Jiang et al. 2024, Section 6.1 Training Performance]. The authors’ explanation is that with a fixed batch size, computation shrinks relative to communication as GPUs are added [Jiang et al. 2024, Section 6.1 Training Performance].

> **Calculation.** Speed-up of MegaScale: 12,288 ÷ 3,072 = 4 times the accelerators; 23.66 s ÷ 6.34 s = 3.73 times as fast

If the batch grows with the number of accelerators, each keeps its full share of the computation, and the efficiency decreases less (weak scaling). But the batch size cannot grow without limit, because it affects the convergence of the training [Jiang et al. 2024, Section 6.1 Training Performance].

**To remember.** The computation for each accelerator shrinks faster than its communication, so each further accelerator contributes less.

Limits of speed-up

The speed-up of a job is bounded, even with an unlimited number of accelerators. The bound depends only on the part that cannot be divided among them.

Let $f$ be the fraction of the time that stays the same however many accelerators are used, measured on one of them. The rest is divided by $p$. The speed-up is at most

$$
\frac{1}{f + (1-f)/p} ,
$$

which is known as Amdahl’s law. If only 1% cannot be divided, 512 accelerators are 84 times as fast as one, and no number of them is more than 100 times as fast.

> **Calculation.** One per cent that cannot be divided: 512 accelerators: 1 ÷ (0.01 + 0.99 ÷ 512) = 84 times; However many: 1 ÷ 0.01 = 100 times

**To remember.** Estimate the part that cannot be divided, because it limits the speed-up.

## 5. Estimating a whole step

**In short.** A whole step is estimated in a fixed order: check the memory footprint, calculate the time for each part, and add up the parts that cannot overlap. For our example on 512 accelerators this gives 15.5 to 17.5 s. At the bandwidth measured for buffers of this size, computation accounts for less than half of it. At the bandwidth measured for very large buffers it accounts for about two thirds. Waiting, data loading, and restarts are additional. The number of accelerators follows from the memory and from the deadline, and the larger of the two counts.

A plan requires operations, bytes, memory, and messages together, because a layout that saves memory can increase the step time, and one with a short compute time can spend most of the step communicating.

### The job and its layout

The shape is given in the report on the model or in its configuration file. The rates are taken from data sheets and measurements, and the layout is a choice that the estimate will test.

| What                  | In the example                                             |
|:----------------------|:-----------------------------------------------------------|
| Model                 | 70 billion parameters, 80 layers, width 8,192              |
| Number format         | 16 bits, or 2 bytes                                        |
| Layout                | 64 groups of eight H100s, one server for each group        |
| Batch                 | 32 sequences of 4,096 tokens for each group, one at a time |
| Peak rate             | 989 TFLOP/s for each accelerator (data sheet)              |
| Links inside a server | 150 GB/s (measured for 58 MB)                              |
| Links between servers | 50 GB/s for each accelerator (assumed)                     |

First, the model has to fit into the memory [Reddi 2026, Section 5.2 The SystemEvaluation Scorecard]. With the optimiser state divided among the groups, each accelerator requires 48 GB of its 80 (§3), so the layout is feasible.

**To remember.** Write down the shape, the layout, and the rates, and check the memory footprint first.

### From the parts to one step

The estimate is the sum of three times.

**1. Computation.** Training costs 6 operations for each parameter and token (§1). One group processes 32 × 4,096 = 131,072 tokens and divides the work among eight accelerators:

$$
\frac{6 \times 70\cdot 10^{9} \times 131{,}072}{8 \times 989\cdot 10^{12}\ \text{per second}} = 7.0\ \text{s} .
$$

**2. The exchange inside the layers.** This communication time follows from three factors.

- *Number.* There are 4 exchanges for each layer and sequence: 4 × 80 × 32 = 10,240.
- *Bytes.* The buffer is tokens × width × 2 bytes, or 67 MB. In a ring of eight each member sends 1.75 times the buffer, or 117 MB.
- *Bandwidth.* The value measured for a buffer of similar size, 58 MB, is 150 GB/s.

One exchange takes 117 MB ÷ 150 GB/s = 0.78 ms, and all of them 8.0 s. We count this time in full, because the next matrix product usually has to wait for the sum.

> **Calculation.** Exchange inside the layers: 4,096 × 8,192 × 2 bytes = 67.1 MB, and × 1.75 = 117 MB; 117 MB ÷ 150 GB/s = 0.783 ms; 10,240 × 0.783 ms = 8.0 s; At 370 GB/s: 3.3 s, and at 450 GB/s: 2.7 s

**3. The gradients.** Each accelerator has 17.5 GB of them, and 64 groups form the ring. Each sends 34.5 GB at 50 GB/s, which takes 0.69 s. The second trip of the ring carries the updated weights in place of the gradients, with the same number of bytes.

A part of this exchange can overlap with computation and is then hidden behind it. The gradients are complete only when the last of the 32 sequences goes through the backward pass, so only this pass can hide the exchange. For one sequence of 4,096 tokens the backward pass costs 4 operations for each parameter and token. Divided by the peak rate of eight accelerators this is 0.15 s, and 0.54 s remain. This part, which is not hidden, is called exposed communication.

> **Calculation.** Exchange of the gradients: 2 × 63/64 × 17.5 GB = 34.5 GB, ÷ 50 GB/s = 0.689 s; Last backward pass, computation only: 4 × 70 billion × 4,096 ÷ (8 × 989 TFLOP/s) = 0.145 s; Exposed: 0.689 − 0.145 = 0.54 s

**The sum** is 7.0 + 8.0 + 0.5 = 15.5 s.

> **Calculation.** The whole step: 6.96 + 8.02 + 0.54 = 15.5 s; Share of computation: 6.96 ÷ 15.5 = 45%; At 370 GB/s: 6.96 + 3.25 + 0.54 = 10.8 s, and 65%; At 450 GB/s: 6.96 + 2.67 + 0.54 = 10.2 s, and 68%

The table states the rules in a form that applies to other models. Here $p$ is the number of accelerators in a group, and $s$ the tokens of one sequence.

| Part                       | Rule                                                                                                          | Example |
|:---------------------------|:--------------------------------------------------------------------------------------------------------------|--------:|
| Training state             | (4 + 12 ÷ groups) × parameters ÷ $p$                                                                     | 36.6 GB |
| Activations                | 34 × $s$ × width × layers ÷ $p$                                                                     | 11.4 GB |
| Computation                | 6 × parameters × $s$ × sequences ÷ ($p$ × peak rate)                                                |   7.0 s |
| Exchange inside the layers | 4 × layers × sequences × 2 ($p$ − 1) ÷ $p$ × $s$ × width × 2 bytes ÷ bandwidth inside a server |   8.0 s |
| Gradients, sent            | 2 (groups − 1) ÷ groups × 2 bytes × parameters ÷ $p$ ÷ bandwidth between servers                         |  0.69 s |
| Gradients, hidden          | 4 × parameters × $s$ ÷ ($p$ × peak rate)                                                            |  0.15 s |

Computation can hide at most half of the gradient exchange, its first trip around the ring. The second trip carries the updated weights and starts only after the optimiser.

**The further exchanges.** Sequence parallelism increases the bytes inside the layers by a quarter (§4), which takes 2.0 s. A program can overlap these exchanges with the computation of the error that is propagated to the preceding layer [Korthikanti et al. 2022, Section 4.2 Model Parallelism, ‘4.2.2 Sequence Parallelism’]. If all of them are hidden in this way, the step remains at 15.5 s. If none are, it takes 17.5 s. The estimate is therefore a range, which Figure 5 shows.

> **Calculation.** The two further exchanges of sequence parallelism: A quarter of 8.02 s = 2.0 s; 15.5 + 2.0 = 17.5 s

**Figure 5.** One training step of the example on 512 accelerators, built up from its parts. Computation takes 7.0 s, the exchange inside the layers 8.0 s, and the exposed part of the gradient exchange, which computation does not hide, 0.5 s. Together this is 15.5 s, and up to 17.5 s if the further exchanges of sequence parallelism are not hidden. *Try:* choose faster links and identify which part becomes the largest. *Simplified:* our calculation for 32 sequences in each group of eight, one at a time. Computation runs at the peak rate, and waiting is not counted.

**To remember.** Add up the computation, the exchange inside the layers, and the exposed part of the gradient exchange.

### Reading the result

The largest part indicates where an optimisation can have the greatest effect. Here it is the exchange inside the layers.

This conclusion depends on the bandwidth of the links. With the 370 GB/s measured for very large buffers, the exchange takes 3.3 s, the step 10.8 s, and computation accounts for about two thirds, so one would optimise the computation first. The bandwidth that the links reach with buffers of 67 MB is therefore the first quantity to measure on a real machine.

At the 450 GB/s of the data sheet the step takes 10.2 s. This is the lower bound for a program that waits for every sum inside a layer. Programs that overlap part of these exchanges with computation can be faster (see Lecture 1.3 §5). But overlap can slow computation. In a test on B200 GPUs, affected matrix products became, as a median, about 33% slower while an exchange ran beside them with an older method, and 6% with a newer one [He et al. 2026d, I Introduction].

**To remember.** The largest part shows where to optimise, and the measured bandwidth of the links decides which part it is.

### What the estimate leaves out

Our sum excludes the following parts of a real step.

- **Work below the peak.** No computation sustains the peak rate of the chip all the time.
- **Attention and the optimiser.** The attention scores would add 0.3 s (§1), and the update of the weights at the end also takes time.
- **Kernel launches.** The CPU has to start each program, or *kernel*, on the accelerator, which adds overhead.
- **Data loading.** The next batch has to be ready in time. For text the required bandwidth is small, typically below 1 MB/s [Reddi 2026, Section 4.2 Data (Movement & Pipelines)] for one server. Images, sound, and video require far more (see Lecture 2.5 §4).
- **Waiting and restarts.** Accelerators wait for the slowest one, and a run stops when a component fails.

**A measured step.** One report divides a real step into parts, for a demonstration on 384 of Huawei’s Ascend 910C cards [Sun et al. 2026a, 7.3. Topology-Aware FSDP/HSDP Comparison, ‘Experiment D: 505B-Parameter Scale Demonstrati…] with two dies each, and with a mixture of experts of 505 billion parameters. It reports 65.1% computation, 31.4% exposed communication, and 3.5% idle time [Sun et al. 2026a, 7.3. Topology-Aware FSDP/HSDP Comparison, ‘Experiment D: 505B-Parameter Scale Demonstrati…]. For a whole step on NVIDIA chips we found no such division. Lecture 1.4 §5 works with these numbers.

**To remember.** Expect a longer real step, because the parts left out, such as waiting and work below the peak, all add time.

### How many accelerators

The number of accelerators has to satisfy both the memory requirement and the deadline.

**Memory determines the minimum number.** The training state of 1,120 GB alone fills 14 accelerators of 80 GB. With the activations of one sequence it is about 1,210 GB, and 16 are required. Even this is feasible only if all 16 share the same sequence, over two servers.

> **Calculation.** Minimum number for the memory: Training state: 1,120 GB ÷ 80 GB = 14; Training state and activations of one sequence: 1,120 + 91 = 1,211 GB, ÷ 80 = 15.1, so 16; Two groups of eight with a sequence each: (1,120 + 2 × 91) ÷ 16 = 81 GB, too much

**Time determines a second number.** Let the model be trained on 15 trillion tokens, about as many as Llama 3. This requires 6.3 × 10²⁴ operations. We assume that 40% of the peak is reached, a value within the range of the runs in §6. Then 16 accelerators would require 32 years. To finish in 60 days we need about 3,070. The rule is

> **Calculation.** The run on 16 accelerators: 6 × 70 billion × 15 trillion = 6.3 × 10²⁴ operations; ÷ (16 × 989 TFLOP/s × 40%) = 1.00 billion seconds, or 32 years

> **Calculation.** Accelerators for 60 days: 60 days = 5.18 million seconds; 6.3 × 10²⁴ ÷ (5.18 million s × 989 TFLOP/s × 40%) = about 3,070

$$
\text{accelerators} = \frac{6 \times \text{parameters} \times \text{tokens}}{\text{time} \times \text{peak rate} \times \text{share of the peak}} .
$$

**Estimate the step again.** The share of the peak itself depends on the layout. With 3,072 accelerators there are 384 groups. If the batch size remains 64 × 32 sequences, or 8.4 million tokens, only five or six sequences remain for each group, and the groups with six determine the step time. Computation and the exchange inside the layers become about five times shorter, whereas the gradients take as long as before. The step takes 3.4 to 3.7 s, and the whole run 70 to 77 days. This exceeds the 60 days, before any waiting or restart. Lecture 5.6 §2 adds the time for these.

> **Calculation.** The step on 3,072 accelerators: 2,048 sequences ÷ 384 groups = 5.3, so 128 groups have six and 256 have five; Computation: 6.96 × 6/32 = 1.30 s; Exchange inside the layers: 8.02 × 6/32 = 1.50 s; Gradients: 2 × 383/384 × 17.5 GB ÷ 50 GB/s − 0.145 s = 0.55 s; Sum: 3.36 s, and 3.74 s if the further exchanges are not hidden; 15 trillion ÷ 8.39 million tokens = 1.79 million steps, or 70 to 77 days

**A published calculation** for Llama 3 70B on Google’s TPU v5p, in *How to Scale Your Model*, leads to the same conclusion. Even if the activations of a whole batch of about 4 million tokens [How to Scale Your Model, Ch. 6, ¶17] are in memory at once, which our estimate avoids, 117 chips would be enough [How to Scale Your Model, Ch. 6, ¶19]. With these the training would take nearly ten years [How to Scale Your Model, Ch. 6, ¶20], and with 8,960 chips about 44 days [How to Scale Your Model, Ch. 6, ¶16], also at an assumed 40%.

**To remember.** Memory determines the smallest feasible number. For a large training run, the deadline requires far more.

What the range assumes

Four assumptions in the estimate could change the result by a few tenths of a second up to a few seconds.

- **The bandwidth of 150 GB/s** was measured in one test of an all-reduce with 58 MB. Our program would send 67 MB, and it would perform the two halves of each all-reduce at different moments. In one published test this was slower than a single all-reduce [Korthikanti et al. 2022, Section 6.2 Execution Time per Layer].
- **The further exchanges** are probably hidden in part. Computing the error for the preceding layer takes long enough to hide them in the feed-forward part of a layer, but probably not in attention.
- **The exchange of the gradients** may be hidden more than we assume. The last backward pass also waits for its own exchanges, and these waiting times could hide about 0.1 s more. The limit is the first trip of the ring, which takes 0.34 s, because the second one can start only after the optimiser.
- **Gradients in 32 bits** would double the bytes of the gradient exchange.

**To remember.** State the assumptions beside the result, so that a measurement can correct them.

The same question for serving

The number of accelerators for serving a model can be estimated in the same way. A service has no deadline for a whole job. The requirement is instead a latency: each user should receive the next token within a certain time.

Section 2 showed that memory bandwidth limits this latency. The bandwidth required is therefore the number of bytes read for each token, divided by the time allowed. For a model with 140 GB of weights and 50 ms for each token, this is 2,800 GB/s [Reddi 2026, Section 4.6 Analysis (Cross-Cutting Diagnostics)]. One H100 has sufficient bandwidth for this, but its memory is too small for the weights, so two are required all the same.

If the time allowed is shorter, the bandwidth decides. Our 14 users with 4,096 tokens each read about 159 GB in each step. If they should wait only 10 ms, 15.9 TB/s are required, or five H100s. The result is a lower bound, because the bandwidth reached in practice is below that of the data sheet, and the chips also have to communicate.

> **Calculation.** Fourteen users and 10 ms: 158.8 GB ÷ 10 ms = 15.9 TB/s; 15.9 ÷ 3.35 = 4.7, so 5 accelerators

**To remember.** Divide the bytes read for each token by the time allowed, and check separately that everything fits.

## 6. Estimates and measurements

**In short.** Utilisation (MFU) is the rate of useful operations divided by the peak rate. The training runs listed here report 18% to 59%. A lower utilisation on a newer chip can still correspond to a higher throughput. If a step is slower than expected, change one factor and observe whether the time follows. Where computation and data transfer overlap, only the slower one is worth optimising. Where parts add up, the largest offers the most. Analytical estimates are suitable for ruling out plans and for identifying the limit. If small differences decide, or if requests queue, a calibrated simulator or a test on the machine is required.

A measured time will differ from the estimate. The difference can be normal, or it can indicate a fault.

### Utilisation

The duration of a step is difficult to compare between models and machines. The share of the peak rate that was spent on useful operations is easier to compare. It is called *model FLOPs utilisation*, or MFU: the observed throughput divided by the peak throughput [Pope et al. 2022, Section 2 Inference Cost Tradeoffs]. For training,

$$
\text{MFU} = \frac{6N \times \text{tokens per second}}{\text{number of accelerators} \times P} .
$$

**An example.** Llama 3 405B was trained on up to 16,384 H100s. Each sustained 400 TFLOP/s, reported as 41% of the peak [Grattafiori et al. 2024, Table 4]. With the peak rate used in this lecture it is 40%.

> **Calculation.** Utilisation of Llama 3 405B on 16,384 GPUs: 400 ÷ 989 TFLOP/s = 40%

**What counts as useful.** Only the operations that the model requires are counted. If activations are recomputed to save memory (§3), the chip is busy, but these operations do not count.

**Which peak.** Many chips have about twice the peak rate with 8-bit numbers as with 16-bit ones, and some newer ones even more. The same run then has half the utilisation or less if it is divided by the 8-bit peak.

Time lost between steps is not part of utilisation. Lecture 1.4 §2 shows how utilisation is measured, and §3 there adds the lost time.

**To remember.** MFU is the rate of useful operations divided by the peak rate. Always state which peak is meant.

### Typical values

Our plan in §5 assumed 40%. The table shows six real runs, all reported by the developers themselves. The peak is that of one chip with 16-bit numbers, in TFLOP/s.

| Run                          | Kind of model      | Accelerators                              |                                                            Peak | MFU                                                                                                                                                                                                            |
|:-----------------------------|:-------------------|:------------------------------------------|----------------------------------------------------------------:|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Beam, 2026                   | mixture of experts | 6,144 [Team et al. 2026c, Table 24] GB300 | 2,250 (B300 Max-Q) [Team et al. 2026c, Section 6.5 Performance] | 21% in steady operation, 18% over all steps [Team et al. 2026c, Section 6.5 Performance]                                                                                                                       |
| MAI-Base-2 (Microsoft), 2026 | mixture of experts | about 16,000 GB200                        |                                                           2,500 | 21% [Frontier Pre-training at Microsoft AI, ¶10]                                                                                                                                                               |
| Mistral Large 4, 2026        | mixture of experts | 3,840 GB200                               |                                2,500 (not named, the same chip) | 36% [Mistral Large 4, Section 2.3 Training]                                                                                                                                                                    |
| Llama 3 405B, 2024           | dense              | 8,192 and 16,384 H100                     |                                  989 (not named, the same chip) | 43% and 41% [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.2 Parallelism for Model Scaling’], and 38% with sequences of 131,072 tokens [Grattafiori et al. 2024, Table 4] |
| PaLM 540B, 2022              | dense              | 6,144 TPU v4                              |                                                             275 | 46.2% [Chowdhery et al. 2022, Appendix B Compute Usage and Environmental Impact]                                                                                                                               |
| MegaScale 175B, 2024, a test | dense              | 3,072 to 12,288 GPUs, probably A100       |                                                      not stated | 59.1% to 55.2%                                                                                                                                                                                                 |

The sources are the reports on these models (Team et al. 2026c) (Frontier Pre-training at Microsoft AI) (Mistral Large 4) (Grattafiori et al. 2024) (Chowdhery et al. 2022) (Jiang et al. 2024). Mistral and PaLM count attention, whereas Beam does not.

**Does a lower utilisation mean less work?** The three newest runs have the lowest utilisation, but their chips have a much higher peak rate. The product of the two is the useful throughput of one chip. For Mistral Large 4 this is 900 TFLOP/s, more than twice the 400 of Llama 3. For MAI-Base-2 it is 525, and for Beam about 470 in steady operation, not much above Llama 3. A newer chip can therefore deliver a much higher throughput at a lower utilisation, but it does not always do so. The number format matters too. Mistral [Mistral Large 4, Section 2.3 Training] and Microsoft [Frontier Pre-training at Microsoft AI, t2] trained partly in 8 bits, for which the peak of their chips is twice as high, whereas Beam used mainly 16 bits [Team et al. 2026c, Section 6.4 Efficient Model Execution, ‘6.4.5 Numerical Precision and Stability’].

> **Calculation.** Useful throughput of one chip, in TFLOP/s: Mistral Large 4: 36% × 2,500 = 900; MAI-Base-2: 21% × 2,500 = 525; Beam: 21% × 2,250 = 472, and 18% × 2,250 = 405 over all steps; Llama 3 405B: 400 (reported)

The three are also mixtures of experts, whose exchange of tokens may lower the utilisation, but the reports do not separate the causes.

**To remember.** For a plan, use the MFU of a run with a similar model, chip, and number of accelerators. The runs listed here report 18% to 59%.

### Finding what limits a slow step

If a step is slower than planned, the bottleneck has to be identified first. Where computation and data transfer overlap, improving the one that is not the bottleneck brings no measurable gain [Reddi 2026, Section 4.6 Analysis (Cross-Cutting Diagnostics)]. Where parts follow one another, as in the sum of §5, improving any of them helps, but at most by its share of the step.

Assume one limit, change only the factor that belongs to it, and observe whether the time follows. The tests in the table are our own and follow from the formulas of this lecture.

| Suspected limit        | What to change                                                                                  | If the suspicion is right                                                                                 |
|:-----------------------|:------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------|
| Computation            | lower the clock frequency of the chip and leave the memory as it is                             | the compute time increases by the same factor, and the step by nearly as much if computation dominates it |
| Memory bandwidth       | generate text for twice as many users with short contexts                                       | the time for one step hardly changes                                                                      |
| Kernel launches        | use narrower layers, but the same number of them, so that the number of launches stays the same | the time hardly changes, although there is less to compute and to fetch                                   |
| An exchange            | omit it for a few steps, only to measure the time                                               | the step becomes shorter by the exposed part                                                              |
| Bandwidth of the links | double the size of each message                                                                 | the time of the exchange doubles                                                                          |
| Latency of messages    | double the size of each message                                                                 | the time of the exchange hardly changes                                                                   |
| Data loading           | reuse a batch that is already in memory                                                         | the step becomes shorter                                                                                  |

**An example with invented measurements.** The step of §5 is estimated at 15.5 to 17.5 s, but the measured time is 22 s. Without the exchange inside the layers it takes 12 s. The exchange therefore costs 10 s, which agrees with the estimate of 8 to 10 s. The other 12 s do not agree, because computation and the gradients should take 7.5 s. The next tests are those for computation and for kernel launches.

Lecture 1.4 §4 shows tools that measure each part of a step directly.

**To remember.** Change one factor and observe whether the time follows. Then optimise the part with the largest share of the step.

### When a simulator is needed

For large matrix products the analytical estimate is accurate. In a study on A100 GPUs the average error was 6.1% [Karfakis et al. 2025, 5.4. Component-level validation, ‘5.4.1. Operator-model ablation’]. For a service with many users it is not, for two reasons. Requests arrive at random, wait in a queue, and share steps with others. The steps themselves also take longer: one study found that an estimate with fixed utilisation systematically underestimates the latency, because it omits overheads that depend on the load [Guhathakurta et al. 2026, 4.4. Ablations]. The 590 tokens per second in §2 are therefore an upper bound and not a forecast.

A *simulator* is a program that models the steps one after another, with queues, messages, and measured times for the single operators. It is *calibrated* if these times were measured on the machine in question. A calibrated simulator is worth the effort if requests queue, or if the decision depends on a difference smaller than the range of the estimate. Before a large purchase or a long run, a test on the machine is better still.

**To remember.** Use a calibrated simulator when small differences decide, or when requests queue.

How accurate simulators are

This box lists the errors that authors report for their own simulators, so the values cannot be used as a ranking. The error is the difference between prediction and measurement, in per cent.

| Tool      | Tested on                                          | Reported error                                                                                                                           |
|:----------|:---------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------|
| RAPID-LLM | 124 cases of training and serving on A100 and H100 | 10.0% on average [Karfakis et al. 2025, Abstract]                                                                                        |
| SimAI     | training on up to 1,024 GPUs                       | below 4% for a whole step [SimAI: Unifying Architecture Design and Performance Tuning f, Section 4.4 Precision of End-to-end Simulation] |
| BLIS      | 36 cases of serving                                | 5.5% on the H100 it was fitted to, 15.7% and 13.3% on two other chips [Guhathakurta et al. 2026, 4.2. Head-to-Head Comparison] (median)  |

The papers are cited in this order (Karfakis et al. 2025) (SimAI: Unifying Architecture Design and Performance Tuning f) (Guhathakurta et al. 2026). The last row shows the usual pattern: the error increases on hardware for which the tool was not calibrated. The same holds for software. A tool that models an older serving program can be inaccurate for a newer one.

**To remember.** Check that a simulator was calibrated for your hardware and software, because its error can increase on others.

## 7. Summary

**In short.** Count the operations and the bytes, divide them by the rates of the machine, and take the larger time as the lower bound. Add up what has to fit into memory. For each exchange, determine the number, the bytes, and a bandwidth measured for similar buffers. Then add up the parts of the step that cannot overlap, and compare the result with a real run.

The table lists the ten rules of the lecture. Its last column applies them to the model with 70 billion parameters, unless another is named.

| Question                                    | Rule                                                                              | Example                                           |
|:--------------------------------------------|:----------------------------------------------------------------------------------|:--------------------------------------------------|
| How many operations does a token require?   | 2 for each parameter forward, 6 in training                                       | 140 and 420 billion operations                    |
| How many operations does a run require?     | 6 × active parameters × tokens                                                    | Llama 3 405B: 3.8 × 10²⁵ operations               |
| What is the lower bound on time?            | the larger of operations ÷ peak rate and bytes ÷ bandwidth                        | one token for one user on two H100s: 20.9 ms      |
| Which limit applies?                        | compare the operations per byte of the work with the balance point of the machine | an H100 needs 295                                 |
| Does training fit?                          | 16 or 20 bytes for each parameter, plus 34 × tokens × width × layers              | 1.12 TB, plus 91 GB for a sequence                |
| Does serving fit?                           | weights, plus a KV cache for each user                                            | 140 GB, plus 1.34 GB for a user with 4,096 tokens |
| How long does an all-reduce take?           | the latency of its rounds, plus almost twice the buffer ÷ bandwidth of the link   | 67 MB among eight: 0.78 ms                        |
| How long is the exchange inside the layers? | 4 × layers × sequences, each with a buffer of tokens × width × 2 bytes            | 10,240 exchanges: 8.0 s                           |
| How many accelerators?                      | operations of the run ÷ (time × peak rate × share of the peak)                    | 60 days: about 3,070                              |
| How high is the utilisation?                | useful operations per second ÷ peak rate                                          | 18% to 59% in six training runs                   |

For a new job, the rules are applied in this order.

1.  **Describe the job.** Write down the active and all parameters, the number format, the tokens in a step, and the rates of the machine.
2.  **Check the memory.** Add up everything that one accelerator holds, with a margin.
3.  **Estimate the time.** Add up the parts that run in sequence, and exclude those that can be hidden. Give a range if you do not know whether a part is hidden, and the lower bound as well.
4.  **Identify the largest part.** Then determine how many accelerators the deadline requires, and estimate again for that number.
5.  **Compare with a measurement.** Compare the utilisation with that of a similar run. If the gap is large, test one suspected limit after another.

## 8. Open questions

The sources of this lecture leave three questions about such estimates open.

- **How much of the communication can be hidden?** In our example the answer changes the estimated step time by two seconds. It depends on the program and the machine, and there is no simple rule that predicts it.
- **Which peak is the appropriate one for mixed formats?** A run that multiplies partly in 8 bits and partly in 16 has no single peak rate. The reports in our table that name their peak divide by the 16-bit one.
- **Which tool can be trusted for a new machine?** Each simulator reports its accuracy on hardware selected by its authors. We found no independent evaluation that compares several of them on the same large training runs.

## 9. Check yourself

**Explain**

1.  A chat model processes a prompt of 2,000 tokens in a fraction of a second, and then requires much longer to generate an answer of 2,000 tokens. Both take the same number of operations. Why is the answer slower?
2.  Why does training cost about three times as many operations for each token as inference?

**Estimate**

3.  A dense model with 32 billion parameters is trained on 11 trillion tokens. How many operations does this require? How many days does it take on 1,024 H100s at 40% of the peak?
4.  *A whole step.* The model of question 3 has 64 layers and a width of 5,120. It is trained on 128 H100s, in 16 groups of eight. Each group processes 16 sequences of 4,096 tokens, one at a time. The links are those of §5, and each group divides the model among its members. Does it fit if the optimiser state is divided among the groups? How long does a step take? Which part is the largest?

**Diagnose**

5.  You replace the GPUs of a service by others with twice the peak rate and the same memory bandwidth. The throughput for a single user remains the same. What limited it, and what would have helped?
6.  A training job is moved from 1,000 to 4,000 accelerators with the same batch size. Each step becomes only 2.5 times as fast. Name two possible reasons, and one test.

**Decide**

7.  A colleague proposes to split every layer over 16 accelerators in two servers, to save memory. What do you calculate first, and what could you suggest instead?
8.  A plan states that the job fits on 200 accelerators. Is this the number to order?

Answers

1.  The tokens of the prompt pass through the model together and share one read of the weights. Each token of the answer requires a read of its own, so decode is memory-bound and the memory bandwidth determines the time (§2).
2.  The backward pass requires two matrix products for each one in the forward pass: one for the gradient of the weights, and one for the error that is propagated to the preceding layer (§1).
3.  6 × 32 billion × 11 trillion = 2.1 × 10²⁴ operations. 1,024 H100s at 40% perform about 4.05 × 10¹⁷ per second, so it takes about 5.2 million seconds, or 60 days (§1, §5).
4.  *Memory:* (4 + 12 ÷ 16) × 32 billion ÷ 8 = 19 GB of training state, and 34 × 4,096 × 5,120 × 64 ÷ 8 = 5.7 GB of activations. It fits. *Computation:* 6 × 32 billion × 65,536 tokens ÷ (8 × 989 TFLOP/s) = 1.6 s. *Exchange inside the layers:* 4 × 64 × 16 = 4,096 exchanges. The buffer is 4,096 × 5,120 × 2 bytes = 42 MB, and each member sends 1.75 times as much. At 150 GB/s this takes 0.49 ms, or 2.0 s in all. The bandwidth was measured for 58 MB, and for this smaller buffer it may be slightly lower. *Gradients:* 8 GB for each accelerator, 2 × 15/16 × 8 GB ÷ 50 GB/s = 0.30 s. The last backward pass hides 0.07 s, and 0.23 s remain. *Together* 3.8 s, or up to 4.3 s if the further exchanges, a quarter of 2.0 s, are not hidden. The exchange inside the layers is the largest part (§3, §5).
5.  Memory bandwidth limited it, because all weights are read for each token. More memory bandwidth, or weights stored in fewer bytes, would have helped (§2).
6.  The exchange of the gradients does not shrink when each group has fewer sequences, and more accelerators have to wait for the slowest one. A test: run a step without the exchange of the gradients and compare the times. If the step becomes much shorter, the exchange was the reason (§4, §6).
7.  The time of the exchange inside the layers, because it does not shrink with the computation. Forward, one layer and one sequence take 0.9 ms on eight accelerators, and 0.45 ms on sixteen. The sum now has three stages. A reduce-scatter inside each server leaves every accelerator with one eighth of the sum of its server, 8.4 MB. It combines this with the same eighth from the other server, which takes 0.17 ms at 50 GB/s. An all-gather inside each server then distributes the result. The first and the last stage together take 0.78 ms, as before. With two exchanges the layer takes 2.35 ms instead of 2.47 ms. [Calculation: Splitting over two servers: One server: 0.906 + 2 × 0.783 = 2.47 ms; Between the servers: 67.1 MB ÷ 8 = 8.4 MB, and in a ring of two each member sends 2 × 1/2 × 8.4 MB = 8.4 MB; 8.4 MB ÷ 50 GB/s = 0.17 ms; Two servers: 0.453 + 2 × (0.783 + 0.168) = 2.35 ms] Twice as many accelerators would thus save only about 5% of the time. Alternatives are to divide the training state among the groups, to recompute activations, or to split only inside one server (§3, §4).
8.  Only if the time is acceptable as well. Divide the operations of the whole run by the deadline, the peak rate, and a share of the peak that a similar run has reached. For large runs this number is usually the larger one (§5).

## 10. Limits of the evidence

**In short.** The counting rules follow from the shape of the model and can be verified. The throughput and utilisation of real runs are reported by the developers. The estimate of the whole step is our own calculation and was not validated against a measurement.

The numbers in this lecture are not equally certain.

- **The counts are arithmetic.** That a matrix product requires $2mkn$ operations can be verified directly. For whole models the counts agree with published values to within about 1% for Llama 3 405B, 9% for Qwen-72B, and 13% for DeepSeek-V3.
- **The utilisation of real runs is reported by their developers.** Their counting conventions are not identical.
- **The errors of simulators are reported by the authors of the tools,** who also selected the test cases.
- **The whole step is our calculation.** It rests on the shape of an assumed model, on one bandwidth measured for a similar buffer, and on assumptions about overlap. The latency of 5 µs, the 50 GB/s between servers, and the 40% in the number of accelerators are assumed values.

Sentences without a coloured underline are common engineering knowledge or our own summary.

**To remember.** Rely on the counts, treat reported utilisation and simulator errors with care, and measure a step before relying on our estimate of it.

## Further reading

- Williams, Waterman, and Patterson, *Roofline: An Insightful Visual Performance Model for Multicore Architectures* (2009): the original paper on the roofline.
- *How to Scale Your Model*: a free online book that derives the same estimates for TPUs and GPUs, with exercises (How to Scale Your Model).
- Pope et al., *Efficiently Scaling Transformer Inference* (2022): the cost of inference, derived step by step (Pope et al. 2022).
- Korthikanti et al., *Reducing Activation Recomputation in Large Transformer Models* (2022): the derivation of the formula for activations (Korthikanti et al. 2022).
- Rajbhandari et al., *ZeRO* (2019): how the training state is divided (Rajbhandari et al. 2019).
- *The Ultra-Scale Playbook*: memory and communication of training in practice, with measurements (Hugging Face, Ultra-Scale Playbook).

## References

- Chowdhery et al. 2022. PaLM: Scaling Language Modeling with Pathways. https://arxiv.org/abs/2204.02311
- Devraj et al. 2026. The Cost of Synchronization in GPU Scale-Up Domains. https://arxiv.org/abs/2608.22503
- Frontier Pre-training at Microsoft AI. Frontier Pre-training at Microsoft AI. https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Guhathakurta et al. 2026. Simulate Before You Scale: High-Fidelity LLM Inference Planning Without GPUs. https://arxiv.org/abs/2610.14255
- He et al. 2026d. Zero-SM NCCL: A Systematic Guide to Designing and Deploying SM-Free GPU Communication. https://arxiv.org/abs/2611.18075
- How to Scale Your Model. How to Scale Your Model. https://jax-ml.github.io/scaling-book/
- How to Scale Your Model, Ch. 12. How to Scale Your Model: How to Think About GPUs. https://jax-ml.github.io/scaling-book/gpus
- How to Scale Your Model, Ch. 6. How to Scale Your Model: Training LLaMA 3 on TPUs. https://jax-ml.github.io/scaling-book/applied-training
- Hugging Face, Ultra-Scale Playbook. The Ultra-Scale Playbook. https://nanotron-ultrascale-playbook.static.hf.space/
- Jiang et al. 2024. MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs. https://arxiv.org/abs/2402.15627
- Kaplan et al. 2020. Scaling Laws for Neural Language Models. https://arxiv.org/abs/2001.08361
- Karfakis et al. 2025. RAPID-LLM: Resilience-Aware Performance analysis of Infrastructure for Distributed LLM Training and Inference. https://arxiv.org/abs/2512.19606
- Korthikanti et al. 2022. Reducing Activation Recomputation in Large Transformer Models. https://arxiv.org/abs/2205.05198
- Mistral Large 4. Mistral Large 4. https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/main/assets/technical_report.pdf
- Pope et al. 2022. Efficiently Scaling Transformer Inference. https://arxiv.org/abs/2211.05102
- Rajbhandari et al. 2019. ZeRO: Memory Optimizations Toward Training Trillion Parameter Models. https://arxiv.org/abs/1910.02054
- Reddi 2026. MLSYSIM: First-Principles Infrastructure Modeling for Machine Learning Systems. https://arxiv.org/abs/2607.02558
- Shah et al. 2024. FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision. https://arxiv.org/abs/2407.08608
- Shoeybi et al. 2019. Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism. https://arxiv.org/abs/1909.08053
- SimAI: Unifying Architecture Design and Performance Tuning f. SimAI: Unifying Architecture Design and Performance Tuning for Large-Scale Large Language Model Training with Scalability and Precision. https://www.usenix.org/system/files/nsdi25-wang-xizheng-simai.pdf
- Sun et al. 2026a. HyperParallel-FSDP: Topology-Aware Fully Sharded Training with Layout-Driven Muon on Ascend SuperPods. https://arxiv.org/abs/2609.21594
- Team et al. 2026c. Beam Model Technical Report. https://arxiv.org/abs/2611.26358
- Won et al. 2026a. PCCL: Process Group-Aware Scalable and Generic Collective Algorithm Synthesizer. https://arxiv.org/abs/2606.07019
- Zhao et al. 2025a. Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures. https://arxiv.org/abs/2505.09343
