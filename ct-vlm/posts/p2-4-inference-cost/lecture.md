# Inference cost of 3D CT vision–language models: KV cache, prefill, decoding and quantization

Source: https://xserban.github.io/folia/ct-vlm/posts/p2-4-inference-cost/ · Version 0.7 (2026-12-07) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Liang et al. 2026c, Introduction], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Reading time about 60 minutes at the default depth. Numbers marked “our derivation” are computed in the figure code from published model configurations, not measured.*

## Introduction

A chest CT that has passed through a 3D vision encoder arrives at the language model as a long sequence of visual tokens. COLIPRI’s encoder, for example, emits a 24³ grid, or 13,824 visual tokens [Liang et al. 2026c, Introduction], and NV-Reason-CT keeps all 13,824 of them [Myronenko et al. 2026, Section 3.2 Model architecture and volumetric interface] when it hands them to its language model, Qwen3.5-4B (Myronenko et al. 2026). MedGemma 1.5 encodes a volume as up to 85 axial slices, which amount to 21,760 vision tokens [Sellergren et al. 2026, Section 2.3 Preprocessing, ‘2.3.1 Preprocessing of Volumetric Images’]. A chest radiograph, by comparison, is a few hundred tokens. Phase 1 of this series asked how such tokens are produced (P1.1) and what they encode (P1.2, P1.3); P2.1 to P2.3 ask how they are compressed, positioned, and grounded. This lecture asks what they cost once they reach the language model.

ORCA’s authors ran a LLaVA-style generator (an image encoder whose outputs are projected into a language model’s input) built on Llama-3.1-8B-Instruct [Liang et al. 2026c, A.3 Implementation details, ‘Text generation’] in bfloat16 on 13,824 uncompressed visual tokens and report, for reading the prompt (prefill) and its stored keys and values (KV cache), 324 TFLOP of prefill compute, 1,820 MB of key–value cache, 27.1 GB of peak memory, 371.5 ms of prefill on a B200 GPU, and out-of-memory on a 24 GB L4 [Liang et al. 2026c, Table 8]. A TFLOP is 10¹² floating-point operations. The B200 is a large NVIDIA data-centre GPU and the L4 a small inference card. Compressed to 216 tokens, the same model needs 4.5 TFLOP and 36.7 MB, and runs on the L4 [Liang et al. 2026c, Table 8]. Yet the time to write a report fell only from 1.84 s to 1.43 s on the B200. This measurement is the running example of the lecture.

Each of these numbers can be rebuilt from the model’s configuration and three or four formulas, and doing so explains them: why the cache is 1,820 MB and not 7 GB, why the FLOP count depends on a convention, why memory ran out on the L4 although the cache was under 2 GB, and why compressing the tokens 64 times barely changed the time per report. The same formulas then give the costs of the language models actually used in 3D CT systems (Qwen3.5-4B, and Gemma 3 under MedGemma 1.5), which do not attend to every token in every layer, and what quantisation, the other main lever, does to cost and to clinical behaviour.

The lecture has seven numbered content sections, followed by a summary, open problems, exercises, and the trail of sources. §1 counts memory (weights, the key–value cache, activations), §2 counts the compute of reading the prompt (prefill), and §3 turns both into time on a GPU. §4 treats a cost specific to clinical use, asking one question per finding. §5 lists the levers that reduce cost and what each one changes, §6 covers quantisation and the clinical evidence on it, and §7 combines them into a capacity estimate for a hospital. Each number computed here is marked “our derivation”; numbers measured by a paper carry its citation.

## Background: memory and compute in language-model inference

**In short.** A language model answers in two phases. In prefill it reads the whole prompt (the CT’s visual tokens and the question) in one pass and stores, for every token and every layer, two vectors called the key and the value. In decode it writes the answer one token at a time. Each new token looks back at all stored keys and values. The stored vectors are the KV cache. Prefill is limited by how fast the GPU can multiply; decode is limited by how fast it can read its memory.

### Prefill and decode

A decoder language model is autoregressive: it predicts one token from all the tokens before it, appends it, and repeats. The tokens of the prompt are all known in advance, so the first step can process them together. Pope et al. call this step prefill: the model runs over all input tokens in parallel, in a single forwards pass [Pope et al. 2022, Section 2.2 Inference Setup]. The answer is then produced by a loop in which each step consists of a single forwards pass through the model [Pope et al. 2022, Section 2.2 Inference Setup]. Serving papers name the two latencies after the phases: time to first token (TTFT) for prefill and time per output token (TPOT) for decoding [Zhong et al. 2024, Abstract].

### Queries, keys, values, and the cache

In each self-attention layer, every token is projected to a query, a key, and a value, each split into heads of dimension $d_h$. A token’s output is a weighted average of the values of the tokens before it, with weights from the softmax of its query’s dot products with their keys. The keys and values of a past token do not change when a new token arrives (the model is causal), so they are computed once and kept: this is the KV cache. During decode, each new token computes one query per head and reads every cached key and value of every layer.

The number of key/value heads $H_{kv}$ need not equal the number of query heads $H_q$. In the original multi-head attention they are equal. Multi-query attention (MQA) keeps a single key and value head shared across all query heads, greatly reducing the size of these tensors [Shazeer 2019, Abstract]. Grouped-query attention (GQA) uses an intermediate number of key-value heads, more than one and fewer than the query heads [Ainslie et al. 2023, Abstract]. Llama-3.1-8B has 32 query heads and 8 key/value heads [Grattafiori et al. 2024, Table 3]: groups of four query heads share one key head and one value head.

### Counting operations and bytes

Compute is counted in FLOPs. A multiply–add counts as two, so multiplying a vector of length $d$ by a $d \times d'$ weight matrix costs $2dd'$ FLOPs. Since almost all of a transformer’s parameters sit in such matrices, an $N$-parameter decoder needs about $2N$ matmul FLOPs per token [Pope et al. 2022, Section 2 Inference Cost Tradeoffs, ‘Compute costs’] (Pope et al. 2022; Kaplan et al. 2020). Attention adds products of queries with keys and of weights with values, whose cost grows with the number of earlier tokens.

Memory is counted in bytes per number. The running example uses bfloat16, a 16-bit format with 8 exponent bits [bfloat16 floating-point format, bfloat16 floating-point format], the same as 32-bit floats (bfloat16 floating-point format): 2 bytes per number. FP8 and INT8 take 1 byte, INT4 half a byte (§6).

### The GPU

A GPU holds weights and the KV cache in its main memory (on data-centre GPUs such as the H100, high-bandwidth memory, HBM. Smaller cards such as the L4 use other memory types) and computes in units that read from it. Two numbers bound what it can do: its peak rate of FLOPs and its memory bandwidth. Two GPUs recur in this lecture.

| GPU | memory | bandwidth | BF16 peak, dense |
|----|----|----|----|
| NVIDIA L4 | 24 GB [NVIDIA L4 Tensor Core GPU, Product Specifications] | 300 GB/s [NVIDIA L4 Tensor Core GPU, Product Specifications] | 121 TFLOP/s |
| NVIDIA H100 SXM | 80 GB [NVIDIA H100 GPU, Product Specifications] | 3.35 TB/s [NVIDIA H100 GPU, Product Specifications] | 989.5 TFLOP/s |

NVIDIA’s pages give 242 TFLOPS for the L4 [NVIDIA L4 Tensor Core GPU, Product Specifications] and 1,979 TFLOPS for the H100 SXM [NVIDIA H100 GPU, Product Specifications], both marked as figures with sparsity, a pattern of zero weights that dense models do not have. The L4 page states that specifications are one-half lower without sparsity [NVIDIA L4 Tensor Core GPU, Product Specifications]. The dense column above applies the same halving to the H100 (our assumption for the H100). ORCA’s measurements were made on a B200. The B200’s specifications are not among our sources, so this lecture computes bounds for the L4 and the H100 only.

## 1. Memory: weights, KV cache, and activations

**In short.** Three things occupy GPU memory while a model reads a CT: the weights (16 GB for an 8-billion-parameter model in 16-bit numbers), the KV cache (1.8 GB for one CT of 13,824 visual tokens in Llama-3.1-8B), and temporary activations. The cache grows in proportion to the number of tokens and to the number of layers that keep one. Models that share key/value heads, restrict most layers to a local window, or replace most attention layers by a fixed-size state keep much smaller caches. On ORCA’s L4, the uncompressed CT failed for lack of room for activations, not for the cache.

### Weights

Weight memory is the number of parameters times the bytes per parameter. Llama-3.1-8B has 32 layers, model dimension 4,096, feed-forward dimension 14,336, 32 attention heads and 8 key/value heads [Grattafiori et al. 2024, Table 3]. Counting its matrices (attention projections, the three matrices of the SwiGLU feed-forward block, a gated variant of the two-matrix MLP, and separate input and output embeddings of 128,256 × 4,096) gives 8.03 billion parameters, or 16.06 GB in bfloat16 (our derivation). That is two thirds of an L4 before any token is read.

### The KV cache

Each layer that keeps a cache stores, for every token, $H_{kv}$ keys and $H_{kv}$ values of $d_h$ numbers. With $b$ bytes per number, $L_{\text{cache}}$ such layers, and $S$ tokens, the cache occupies

$$
M_{\text{KV}} = 2 \cdot L_{\text{cache}} \cdot H_{kv} \cdot d_h \cdot b \cdot S.
$$

For Llama-3.1-8B, $d_h = 4{,}096 / 32 = 128$, so one token costs $2 \cdot 32 \cdot 8 \cdot 128 \cdot 2 = 131{,}072$ bytes (128 KiB). ORCA reports 1,820 MB of KV cache for the uncompressed CT [Liang et al. 2026c, Table 8]. Dividing, 1,820 MB corresponds to 13,888 tokens: the 13,824 visual tokens plus 64 text tokens, presumably the prompt. The same 64 extra tokens reproduce every KV value in ORCA’s table, down to 9.4 MB for an 8-token budget [Liang et al. 2026c, Table 8] (our derivation). The formula is linear in $S$, so the cache scales directly with the number of visual tokens: compressing 64-fold (13,824 to 216 tokens) shrinks it about 50-fold [Liang et al. 2026c, Abstract], not 64-fold, because the 64 text tokens are not compressed.

Three architectural choices change the factors in front of $S$, and the first two are visible in Figure 1 as variants of Llama-3.1-8B (only the attention layout is changed; our derivation).

*Fewer key/value heads.* With one key/value head per query head (32 instead of 8), the same model would need 7.28 GB per CT; with a single shared head, 0.23 GB. GQA’s authors report that grouped heads give quality close to multi-head attention with comparable speed to MQA [Ainslie et al. 2023, Abstract].

*Local layers.* In sliding-window attention a layer attends only to the last $W$ tokens, so the cache has a fixed size of $W$ [Jiang et al. 2023b, Section 2 Architectural details]. Gemma 3, the language model under MedGemma 1.5, interleaves local layers with a span of only 1024 tokens between global layers [Team et al. 2025, Section 1 Introduction], with 1 global for every 5 local layers [Team et al. 2025, Section 1 Introduction]. Applied to Llama-3.1-8B (5 global and 27 local layers), this layout would reduce the cache of one CT from 1.82 GB to 0.40 GB (our derivation). The Gemma 3 report does not give the layer count and head sizes of its 4B model, so we do not compute MedGemma’s own cache.

*Linear-attention layers.* Linear attention replaces the growing cache by a state of fixed size: linear transformers, the family to which Gated DeltaNet belongs, cut inference memory by reframing as a linear RNN with matrix-valued states [Yang et al. 2024, Section 1 Introduction]. Qwen3.5-4B, the language model of NV-Reason-CT, has the layout 8 × (3 × (Gated DeltaNet → FFN) → 1 × (Gated Attention → FFN)) [Qwen/Qwen3.5-4B, Model Overview]: only 8 of its 32 layers keep a growing cache, each with 16 query heads and 4 key/value heads of dimension 256 [Qwen/Qwen3.5-4B, Model Overview]. One token then costs $2 \cdot 8 \cdot 4 \cdot 256 \cdot 2 = 32{,}768$ bytes, and one CT of 13,888 tokens 455 MB. The 24 DeltaNet layers each keep a state of 32 value heads × 128 × 128 numbers. At 4 bytes per number (our assumption: the model card does not state the precision) that is 50.3 MB in total, whatever the length (our derivation).

**Figure 1.** KV-cache memory of one CT against the number of visual tokens (plus 64 prompt and 400 answer tokens), for Llama-3.1-8B as built, three variants of its attention layout, and Qwen3.5-4B. At 13,824 visual tokens in BF16, Llama-3.1-8B needs 1.87 GB, its 32-head variant 7.49 GB, and Qwen3.5-4B 0.52 GB. Beside its 16.06 GB of BF16 weights, an L4 holds the caches of 4 such CTs at once (before activations), an H100 34. Qwen3.5-4B fits 30 and 138. All values are our derivation from the published configurations.

### Peak memory and activations

ORCA’s table also reports 27.1 GB of peak memory [Liang et al. 2026c, Table 8] for the uncompressed CT, and out-of-memory on the 24 GB L4 [Liang et al. 2026c, Table 8]. Weights (16.06 GB) and cache (1.82 GB) together are 17.9 GB and would fit. The remaining 9.2 GB are activations, the temporary tensors of the forward pass (our derivation). Their size depends on the implementation, not only on the model. One plausible contributor (our conjecture. ORCA does not break down its peak) is the output head: computing next-token scores at every one of the 13,888 positions produces a 13,888 × 128,256 matrix, 3.56 GB in bfloat16 and twice that in 32-bit, although generation needs only the last row. ORCA’s own summary fits this reading: peak memory falls only modestly but crosses the threshold that lets the budget run at all [Liang et al. 2026c, Efficiency]. At 216 visual tokens the peak is 16.3 GB [Liang et al. 2026c, Table 8], essentially the weights alone.

For a deployment estimate, the cache formula is exact but not sufficient: a serving system needs room for activations, which can be several gigabytes for a long prompt unless the prefill is split into chunks. Mistral’s authors note that a very large prompt can be chunked into smaller pieces to pre-fill the cache [Jiang et al. 2023b, Section 2 Architectural details]. Chunking bounds activation memory at the price of more passes.

#### Concurrent CTs per GPU (research level)

Serving many requests at once requires one cache per request. Pope et al. stress that unlike the weights, the KV cache is unique for each sequence in the batch [Pope et al. 2022, Section 2 Inference Cost Tradeoffs, ‘Compute costs’]. With BF16 weights and a BF16 cache, and ignoring activations, the number of CTs (13,824 visual + 464 text tokens) whose caches fit at once is (our derivation):

| model | cache per CT | L4 (24 GB) | H100 (80 GB) | at 21,760 visual tokens: L4 / H100 |
|----|----|----|----|----|
| Llama-3.1-8B | 1.87 GB | 4 | 34 | 2 / 21 |
| Llama-3.1-8B, 5:1 local–global (variant) | 0.41 GB | 19 | 157 | 13 / 112 |
| Qwen3.5-4B | 0.52 GB | 30 | 138 | 20 / 91 |

An FP8 cache roughly doubles each count (8 and 68 for Llama-3.1-8B). The counts are upper bounds: memory allocators waste space unless the cache is paged. PagedAttention’s authors measured that in earlier systems only 20.4% - 38.2% of the KV cache memory is used to store the actual token states [Kwon et al. 2023, 1. Introduction], because each request reserved space for its maximum length.

#### The briefing’s KV formula (research level)

The briefing gives the cache formula above and a 5:1 local–global variant of it. Both are correct in form. Its worked numbers, however, treat Qwen3.5-4B as a decoder with full attention in every layer and $d = 2{,}560$ (it uses that reading for the prefill split of §2). The model card contradicts this: 8 cached layers, with 4 key/value heads of dimension 256. Read as a full-attention model, the formula would give Qwen3.5-4B 1.82 GB per CT of 13,888 tokens; the true layout gives 0.46 GB plus a 50 MB fixed state (our derivation). A capacity estimate for NV-Reason-CT therefore differs almost fourfold between the two readings.

## 2. Prefill compute

**In short.** Reading a prompt of $S$ tokens costs about 2 FLOPs per parameter per token in the weight matrices, plus attention products that grow with $S^2$. For Llama-3.1-8B and one CT (13,888 tokens) that is 193.9 TFLOP in the weights and 50.6 TFLOP in attention, 244.4 TFLOP in all. ORCA’s 324 TFLOP for the same prefill appears to count the full $S \times S$ attention matrix, the input embedding, and the output head at every position as well. The two counts differ in what they include, not in correctness. At CT lengths the weight matrices still dominate: attention overtakes them only beyond about 53,000 tokens for Llama-3.1-8B and beyond 100,000 for Qwen3.5-4B.

### Linear layers

Every token passes through every weight matrix once. A layer of Llama-3.1-8B has 41.9 million parameters in its attention projections and 176.2 million in its feed-forward block (our count from the configuration). With 2 FLOPs per parameter per token, the 32 layers cost 13.96 GFLOP per token, or 193.9 TFLOP for 13,888 tokens (our derivation). This part is linear in $S$: halving the number of tokens halves it.

### Attention

For one query head, comparing a query with $n$ earlier keys costs $2 d_h n$ FLOPs and averaging their values another $2 d_h n$. In a causal model token $i$ attends to $i$ tokens, so a full-attention layer costs

$$
F_{\text{attn}} = 4 H_q d_h \sum_{i=1}^{S} i = 2 H_q d_h S (S+1) \approx 2 H_q d_h S^2.
$$

For Llama-3.1-8B ($H_q d_h = 4{,}096$) and 13,888 tokens this is 1.58 TFLOP per layer and 50.6 TFLOP for 32 layers. A local layer with window $W$ costs at most $4 H_q d_h W$ per token. A linear-attention layer costs a few multiply–adds per element of its state per token (our approximation: about 1 TFLOP for all 24 DeltaNet layers of Qwen3.5-4B at 13,888 tokens).

### ORCA’s FLOP-counting convention

ORCA reports 324 TFLOP for the 13,824-token prefill [Liang et al. 2026c, Table 8] and 4.5 TFLOP for the 216-token one [Liang et al. 2026c, Table 8] without stating how it counts. The causal count above gives 244 TFLOP. The reported value is reproduced to within 0.2 TFLOP by a different convention: 2 FLOPs per token for every parameter including the input embedding (which is a table lookup, not a multiplication), the output head applied at every position, and the full $S \times S$ attention product rather than its lower triangle (our derivation: 193.9 + 101.1 + 14.6 + 14.6 = 324.2 TFLOP). The same convention gives 4.5 TFLOP at 280 tokens. ORCA’s convention is looser than the usual one. Kaplan et al. write the cost of a forward pass as $C_{\rm forward}\approx 2N+2n_{\rm layer}n_{\rm ctx}d_{\rm model}$ add-multiply operations [Kaplan et al. 2020, Section 2.1 Parameter and Compute Scaling of Transformers] per token (Kaplan et al. 2020), with $N$ the non-embedding parameters. Summed over a causal prompt, that is close to our 244 TFLOP. ORCA’s figure apparently counts the embedding and the output head at every position in $2N$ and doubles the attention term to the full $S \times S$ product (our inference from reproducing all five rows of its table). Read this way, it is an upper bound for what a causal kernel computes, not a measurement.

Figure 2 splits the prefill FLOPs into these parts against the sequence length and lets the reader switch between the two conventions.

**Figure 2.** Prefill FLOPs of one prompt against its length $S$, split into weight matrices (linear in $S$), attention (quadratic), and the output head. For Llama-3.1-8B at 13,888 tokens (one CT and a 64-token prompt), the causal count is 244 TFLOP, of which attention is 20.7%; ORCA’s convention gives 324 TFLOP. Attention equals the weight matrices at 53,247 tokens, not at the 49,152 of the 12·d rule. For Qwen3.5-4B, whose attention is full in only 8 of 32 layers, attention is 11.2% of 113 TFLOP and the crossover is beyond 100,000 tokens. Values are our derivation from the published configurations.

### The attention–weights crossover

The crossover length, where attention FLOPs equal the weight-matrix FLOPs, follows from equating the two counts per layer: $2 P_{\text{layer}} S = 2 H_q d_h S^2$, so $S^{*} = P_{\text{layer}} / (H_q d_h)$ under causal counting. Kaplan et al.’s “standard” model has $12 n_{\rm layer} d_{\rm model}^2$ non-embedding parameters, a count that holds with the standard choice [Kaplan et al. 2020, Section 2.1 Parameter and Compute Scaling of Transformers] $d_{\rm attn}=d_{\rm ff}/4=d_{\rm model}$, that is $12d^2$ per layer, which gives $S^{*} = 12d$. Modern layers are not standard. Llama-3.1-8B’s layer has 13.0·d² parameters (a SwiGLU block with three matrices of 4,096 × 14,336, and smaller key/value projections because of GQA), so $S^{*} = 218{,}103{,}808 / 4{,}096 = 53{,}248$ (53,247 when the causal sum $S(S+1)$ is kept exactly, as in Figure 2). Qwen3.5-4B mixes layer types, so the per-layer formula does not apply. Summing over the model, $S^{*} = P_{\text{blocks}} / (8 H_q d_h)$ with wider attention heads ($H_q d_h = 4{,}096$ against $d = 2{,}560$) in only 8 quadratic layers, which gives about 108,900 tokens (our derivation).

At 13,824 visual tokens, the prefill cost of a CT is still mostly linear in the number of tokens. Compressing tokens 64-fold cut ORCA’s prefill FLOPs from 324 [Liang et al. 2026c, Table 8] to 4.5 TFLOP [Liang et al. 2026c, Table 8], about 72-fold. That is more than the 50-fold reduction in total sequence length, because the quadratic attention term shrank faster, but most of the saving came from the linear term. At MedGemma’s 21,760 visual tokens (plus a 64-token prompt), attention is 29.1% of a Llama-sized prefill (our derivation), still below half.

#### The briefing’s crossover (research level)

The briefing computes the crossover as $12d$ and gives 30,720 tokens for Qwen3.5-4B and 49,152 for Llama-3.1-8B. It then states that at 13,824 visual tokens “FFN projections still represent 67.4% of prefill FLOPs on Qwen3.5-4B (attention share 32.6%)”. Three corrections follow from the sources. The 12·d rule assumes Kaplan’s standard layer, which neither model has. Qwen3.5-4B has softmax attention in 8 of its 32 layers, so its attention share at 13,888 tokens is about 11%, not 33% (our derivation). And the 67.4% covers all weight matrices, attention projections included, not the feed-forward blocks alone. The briefing’s qualitative conclusion, that 13,824 tokens sit below the crossover, holds; its numbers do not describe the model.

#### The vision encoder (research level)

This lecture counts the language model only. The 3D encoder runs once per CT, and its cost depends on its own architecture (Phase 1). None of the papers read here reports it next to the language model’s cost. When many questions are asked about one CT (§4), the encoder’s output can be reused as well as the language model’s cache.

## 3. Time on a GPU

**In short.** A GPU step takes at least as long as its FLOPs divided by the peak FLOP rate, and at least as long as the bytes it reads divided by the memory bandwidth. Prefill of a whole CT performs thousands of FLOPs per byte of weights read and is limited by compute: at least 0.25 s for Llama-3.1-8B on an H100. Decode performs about one FLOP per byte at batch size 1 and is limited by bandwidth: every generated token rereads all 15 GB of weight matrices and the cache, at least 5.0 ms per token on an H100 and 56 ms on an L4. This is why compressing visual tokens 64-fold changed ORCA’s time per report by only 22%.

### Compute and bandwidth bounds

Pope et al. separate the two limits: weights and cache need to be transferred from HBM to the compute cores of the chip once per forward pass [Pope et al. 2022, Section 2 Inference Cost Tradeoffs, ‘Memory costs’], which takes the “memory time”, while the matrix products take the “compute time” (Pope et al. 2022). A forward pass cannot be faster than the larger of the two. Which one binds depends on the arithmetic intensity of the work, the number of operations per byte of memory traffic [Roofline model, Arithmetic intensity]. A GPU’s ridge point is its peak FLOP rate divided by its bandwidth: 403 FLOP per byte for the L4 and 295 for the H100 (our derivation from the figures in the background section). Below the ridge, work is bandwidth-bound; above it, compute-bound. The roofline plot draws the attainable FLOP rate against intensity as the lower of the two limits.

*Prefill.* Each weight is read once and used for every one of the $S$ prompt tokens, at 2 FLOPs per use, so a BF16 prefill performs about $S$ FLOPs per byte of weights. One CT (13,888 tokens) is 30–50 times above either ridge, so prefill is compute-bound. At the dense peak, the 244 TFLOP of Llama-3.1-8B take at least 2.02 s on an L4 and 0.247 s on an H100. Qwen3.5-4B’s 113 TFLOP take 0.93 s and 0.114 s (our derivation). Real kernels reach a fraction of the peak, the model FLOP utilisation. At 40%, the H100 figure for Llama-3.1-8B becomes 0.62 s. A short prompt is different: 280 tokens are below the L4’s ridge, so even prefill is bandwidth-bound there (at least 50 ms to read the weight matrices, against ORCA’s measured 132.9 ms on the L4 [Liang et al. 2026c, Table 8]).

*Decode.* A decode step processes one new token per sequence. At batch size 1 it reads every weight matrix once and uses it once (2 FLOPs per 2 bytes), plus the whole cache: about 1 FLOP per byte, two orders of magnitude below either ridge. The input embedding table is not read in full: each new token needs one row of it. The time is the bytes read divided by the bandwidth: (15.01 GB of weight matrices + 1.82 GB of cache) / 3.35 TB/s = 5.02 ms per token on an H100, 56.1 ms on an L4 (our derivation). A 400-token report then takes at least 2.0 s on an H100 and 22 s on an L4, regardless of how fast the GPU multiplies.

**Figure 3.** Roofline of an L4 or H100 (attainable FLOP/s against arithmetic intensity), with the prefill of one CT (13,888 tokens) and one decode step placed on it. Prefill sits far right of the ridge (compute-bound, at least 2.02 s for Llama-3.1-8B on an L4 at peak); a decode step at batch 1 sits near 1 FLOP per byte (bandwidth-bound, at least 56.1 ms per token). Raising the batch to 32 moves decode right and raises total throughput on the H100 from 199 to 1,463 tokens/s, while each report slows from 5.0 to 22 ms per token. Values are our derivation. GPU figures from NVIDIA’s pages, dense BF16.

### Decode time in ORCA’s measurements

ORCA’s table gives 1.84 s per report for the uncompressed CT [Liang et al. 2026c, Table 8] and 1.43 s at the compressed budgets [Liang et al. 2026c, Table 8] on the B200, and its authors explain that these short runs are decode dominated [Liang et al. 2026c, Efficiency]. The arithmetic agrees. The difference of 0.41 s per report is mostly the prefill difference, 371.5 [Liang et al. 2026c, Table 8] − 11.8 [Liang et al. 2026c, Table 8] = 360 ms. The rest is consistent with each decode step reading 1.8 GB more cache (our inference). The 1.43 s spent on the compressed runs is decode: the weights are read once per generated token whatever the number of visual tokens. Compression saves prefill time and cache memory, and lets the model run on a small GPU. The decode time per generated token stays almost the same.

The same reasoning explains ORCA’s L4 column. With 15 GB of weight matrices and 300 GB/s, each decode step takes at least 50 ms, so 8.06 s per report [Liang et al. 2026c, Table 8] allows at most about 160 generated tokens (our inference. The paper does not state the report length).

### Batching

Decode is cheap in FLOPs and expensive in bytes, so serving systems run many sequences in one batch: one read of the weights then serves all of them. Pope et al. note that at small batch sizes and sequence lengths, the time to load weights dominates [Pope et al. 2022, Section 2 Inference Cost Tradeoffs, ‘Memory costs’], and that the cache takes over at large batch and length (Pope et al. 2022). For a CT the second regime arrives early, because each sequence brings 1.8 GB of cache: at batch 32 on an H100, one step reads 15 GB of weight matrices and 58 GB of caches, so caches already dominate the traffic (our derivation). Batching therefore raises throughput per GPU but not without limit, and it requires the memory of §1.

Prefill and decode compete for the same GPU when they share it. DistServe’s authors show that colocating them produces strong prefill-decoding interferences [Zhong et al. 2024, Abstract] and therefore assign prefill and decoding computation to different GPUs [Zhong et al. 2024, Abstract]. CT reports combine long compute-bound prefills with long bandwidth-bound decodes, the case this separation addresses. None of the papers read here measures the interference on CT-length prompts.

#### FlashAttention (research level)

FlashAttention is an IO-aware exact attention algorithm that uses tiling to reduce the number of memory reads/writes between GPU high bandwidth memory (HBM) and GPU on-chip SRAM [Dao et al. 2022, Abstract]. It avoids writing the $S \times S$ score matrix to memory, which removes most of the activation memory of attention and the time spent moving it. It computes the same products, so the FLOP counts of §2 are unchanged. As a result, attention takes less wall-clock time than in an implementation that writes the score matrix to memory.

## 4. Multiple questions per CT

**In short.** Clinical evaluation often asks one yes/no question per finding: 18 questions per chest CT for CT-RATE. Done naively, each question repeats the prefill of the whole CT, multiplying the dominant cost by 18. Because the image tokens come before the question, the 18 prompts share a long prefix whose cache can be computed once and reused (prefix caching), which cuts the prefill work about 17-fold for a Llama-sized model. Alternatively, all findings can be asked in one prompt. NV-Reason-CT reports almost the same macro-F1 that way.

### Cost of per-finding queries

MedGemma 1.5’s CT evaluation queried the model for each condition separately [Sellergren et al. 2026, Section 3.2 New Multi-Modal Evaluations, ‘3.2.1 Condition Classification from 3D CT and M…], with prompts of up to 85 axial slices, which amount to 21,760 vision tokens [Sellergren et al. 2026, Section 2.3 Preprocessing, ‘2.3.1 Preprocessing of Volumetric Images’]. Its authors report that due to the lengthy runtime associated with this eighteen-fold increase in query volume [Sellergren et al. 2026, Appendix A CT-RATE Evaluation], they evaluated only a subset of models on CT-RATE, and call the per-finding interrogation a substantial computational bottleneck compared with one-shot classifiers [Sellergren et al. 2026, Appendix A CT-RATE Evaluation].

The bottleneck is the prefill. For a model of Llama-3.1-8B’s size, 18 prefills of 21,824 tokens cost 7,700 TFLOP under the causal count; decoding 18 one-word answers costs almost nothing by comparison (our derivation).

### Prefix caching

The keys and values of a token depend only on the tokens before it. SGLang’s authors use this: KV cache computation depends only on prefix tokens. Therefore, requests with the same prompt prefix can reuse the KV cache, reducing redundant computation and memory usage. [Zheng et al. 2023a, Section 3 Efficient KV Cache Reuse with RadixAttention]. Their runtime maintains an LRU (least recently used) cache of the KV cache for all requests within a radix tree [Zheng et al. 2023a, Section 1 Introduction] (a prefix tree that stores each shared token sequence once), so that a request whose beginning matches an earlier one skips that part of the prefill. vLLM’s paged cache allows flexible sharing of KV cache within and across requests [Kwon et al. 2023, Abstract]. Reusing a shared prefix’s cache in this way is called prefix caching.

MedGemma 1.5’s prompts consisted of the sequence of selected image slices interleaved with slice indices [Sellergren et al. 2026, Section 3.2 New Multi-Modal Evaluations, ‘3.2.1 Condition Classification from 3D CT and M…], with the question after them, so its 18 prompts per CT share a prefix of about 21,760 tokens. With prefix caching, the CT is read once (429 TFLOP for a Llama-sized model) and each question adds only its own few dozen tokens (about 1 TFLOP each for 40 tokens): 448 TFLOP in all instead of 7,700, a 17-fold saving (our derivation). The price is memory: the CT’s cache (2.9 GB for a Llama-sized model at 21,824 tokens) must stay resident while its questions are served. The MedGemma report does not say whether its evaluation used prefix caching. Order matters: if the question came before the image, nothing after the first differing token could be reused.

### Single-prompt querying

The other option is to ask once. NV-Reason-CT’s authors tested a single prompt listing all findings and obtained macro-F1 0.6100, compared with 0.6140 for individual abnormality questions, while requiring only one inference call per CT [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’]. A difference of 0.004 in macro-F1 is small against the sampling error of CT-RATE metrics estimated in P1.3, so this evidence does not separate the two protocols, and the single call costs one prefill and a longer answer. The single prompt changes the task, though: answers can influence each other within one generation, and a structured answer must be parsed reliably.

#### Cost reporting in evaluation papers (research level)

The two papers illustrate a reporting gap. MedGemma 1.5 states that per-finding querying was slow but not how slow, on what hardware, or with what serving system. NV-Reason-CT reports the single-call accuracy but not the time saved. A comparison of CT language models that ask different numbers of questions per CT needs the number of calls, the prompt length, and whether prefixes were reused, alongside the accuracy.

## 5. Methods that reduce cost

**In short.** Each way of making inference cheaper acts on specific terms of the formulas above. Fewer visual tokens cut prefill FLOPs, cache, and activations together, but not decode time. Sharing key/value heads, local windows, and linear-attention layers shrink the cache and the attention FLOPs, and must be chosen when the model is trained. Quantising the cache halves or quarters its bytes; quantising the weights shortens every decode step. Paging, prefix reuse, and separating prefill from decode change how memory and GPUs are allocated, not the model’s arithmetic.

The table summarises what each lever changes, for the running example (Llama-3.1-8B, one CT of 13,824 visual tokens). Figures are our derivation unless cited.

| lever | prefill FLOPs | KV cache | decode time per token | what it requires or risks |
|----|----|----|----|----|
| fewer visual tokens (13,824 → 216; P2.1–P2.3) | 244 → 3.9 TFLOP | 1.82 GB → 37 MB | 5.02 → 4.49 ms (H100) | information lost in compression; ORCA’s evaluation |
| grouped-query attention (vs 32 KV heads) | slightly lower | 7.28 → 1.82 GB | 7.13 → 5.02 ms (H100) | set at training, or by uptraining (continuing to train a converted checkpoint) |
| 5:1 local–global layers, window 1,024 | 244 → 208 TFLOP | 1.82 → 0.40 GB | slightly lower | long-range access only in global layers; set at training |
| hybrid linear attention (Qwen3.5-4B layout) | attention 11% of total | fixed state for 24 of 32 layers | lower | retrieval from a fixed state is harder; set at training |
| FP8 KV cache | unchanged | halved | lower at large batch | small accuracy change, to be checked |
| 8-bit weights | unchanged (faster with W8A8 kernels, 8-bit weights and activations, or FP8) | unchanged | 5.02 → 2.78 ms (H100) | see §6 |
| 4-bit weights | unchanged | unchanged | 5.02 → 1.66 ms (H100) | see §6 |
| paged KV memory | unchanged | less waste | unchanged | serving software |
| prefix caching (18 questions) | 17× less for the set | one cache kept resident | unchanged | prompt order: image first |
| FlashAttention | unchanged | unchanged | unchanged | exact; saves activation memory and traffic, no accuracy risk |

### Attention layouts

The attention layout is fixed when a model is trained, so for a CT system it is chosen with the language model. Multi-query attention was proposed because incremental decoding is slow due to the memory-bandwidth cost of repeatedly loading the large “keys” and “values” tensors [Shazeer 2019, Abstract]. DeepSeek-V2’s multi-head latent attention goes further and compresses the Key-Value (KV) cache into a latent vector [DeepSeek-AI et al. 2024, Abstract]. The model reduces the KV cache by 93.3% [DeepSeek-AI et al. 2024, Abstract], a comparison against a different, older model (DeepSeek 67B) rather than a controlled ablation. Gemma 3’s report finds minimal impact on perplexity when changing this ratio [Team et al. 2025, Section 5.2 Local:Global attention layers] of local to global layers and that, for a 2B text-only model at 32K tokens, a global-only configuration has a memory overhead of 60%, reduced to less than 15% with 1:3 and sliding windows of 1024 [Team et al. 2025, Section 5.2 Local:Global attention layers] (the report labels its ratios local:global, but given the saving this is presumably three local layers per global one, our reading) (Team et al. 2025). Linear-attention layers have a known weakness: their fixed state size makes it hard for retrieval tasks [Yang et al. 2024, Section 3.4 Gated Delta Networks and Hybrid Models, ‘Hybrid models’], which is why hybrids such as Qwen3.5-4B keep some softmax layers. None of these evaluations used CT images. Whether a fixed-size state or a 1,024-token window loses small findings in a 13,824-token volume has not been measured in the papers read here.

### Quantising the cache

The cache can be stored with fewer bits independently of the weights. KIVI’s authors found that the key cache should be quantised per-channel, i.e., group elements along the channel dimension and quantise them together. In contrast, the value cache should be quantised per-token. [Liu et al. 2024a, Abstract] With 2-bit keys and values, they report 2.6× less peak memory, including model weights [Liu et al. 2024a, Abstract] on general language models (Liu et al. 2024a). For a CT, an FP8 cache halves the 1.82 GB per Llama-sized CT and doubles the number of CTs per GPU (§1). No paper read here measures cache quantisation on CT inputs.

#### Paging and serving software (research level)

PagedAttention divides the request’s KV cache into blocks [Kwon et al. 2023, 1. Introduction], allocated on demand like pages of virtual memory, so that a long CT prompt does not reserve memory for its maximum answer length. vLLM, built on it, improves the throughput of popular LLMs by 2-4× with the same level of latency [Kwon et al. 2023, Abstract]. SGLang reports up to 6.4× higher throughput [Zheng et al. 2023a, Abstract] on workloads with shared prefixes and structured outputs (Zheng et al. 2023a). These gains were measured on text and general multimodal workloads. CT prompts are longer than most of those workloads, which makes paging and prefix reuse matter at least as much.

## 6. Quantisation

**In short.** Quantisation stores weights (and sometimes activations and the cache) with 8 or 4 bits instead of 16, by rounding each number to one of a few levels scaled to its group. It halves or quarters weight memory and shortens decode steps. The risk comes from outliers: a few very large values stretch the scale so that the ordinary values are rounded coarsely. Methods such as LLM.int8(), GPTQ, AWQ, and SmoothQuant work around this. The clinical evidence comes from text-only 7–8B models: 8-bit weights changed benchmark accuracy little, except on one small subgroup; the effect of 4-bit weights varied between models, including on safety-relevant subsets. No study read here quantises a 3D CT vision–language model.

### Round-to-nearest quantisation with a shared scale

Symmetric round-to-nearest quantisation with $k$ bits maps each weight $w$ of a group to an integer $q = \text{round}(w / s)$ in $[-(2^{k-1}-1),\, 2^{k-1}-1]$, with one scale $s = \max|w| / (2^{k-1}-1)$ per group, and reconstructs $\hat w = s q$. With 4 bits there are 15 levels, and the step between them is set by the largest weight of the group. If one weight is 25 times larger than the typical one, the step becomes so coarse that most weights round to zero.

Figure 4 shows this on a synthetic row of 4,096 weights (normally distributed with standard deviation 0.02, plus four outliers of ±0.5). The two remedies in the figure correspond to published methods. Smaller groups (one scale per 128 weights, as in the GPTQ settings of the clinical study below) confine each outlier’s damage to its own group. Keeping outliers in 16-bit is the idea of LLM.int8().

**Figure 4.** A synthetic weight row (4,096 weights, standard deviation 0.02, four outliers of ±0.5) rounded to 4 bits. With one scale for the whole row, 92% of the weights round to zero and the relative error is 70%. With one scale per 128 weights, 25% round to zero (error 26%). Keeping the four outliers in 16-bit as well gives 9.5% error at 4.15 bits per weight. At 8 bits the per-row error is 4.4%, and 0.7% once the outliers are kept. Values are our derivation (js/math/quant.js). Real weight matrices and their outliers differ.

### Number formats

FP8 is a floating-point format, not an integer one: it comes in two encodings - E4M3 (4-bit exponent and 3-bit mantissa) and E5M2 (5-bit exponent and 2-bit mantissa) [Micikevicius et al. 2022, Abstract], with E4M3 recommended for weight and activation tensors [Micikevicius et al. 2022, Section 3 FP8 Binary Interchange Format]. Its largest normal value is 448 [Micikevicius et al. 2022, Table 1], so FP8 tensors also need a scale. Llama 3’s authors report that FP8 inference leads to throughput improvements of up to 50% during the pre-fill stage [Grattafiori et al. 2024, Section 6.2 FP8 Quantization] for their 405B model (Grattafiori et al. 2024). NF4, the 4-bit NormalFloat type, places its 16 levels at quantiles of a normal distribution. It was introduced as an information theoretically optimal quantisation data type for normally distributed data [Dettmers et al. 2023, Section 1 Introduction].

### Outliers and outlier-aware methods

Dettmers et al. found that in large transformers at the 6.7B scale, 150,000 outliers occur per sequence, but they are concentrated in only 6 feature dimensions across the entire transformer [Dettmers et al. 2022, Section 1 Introduction], and that zeroing these dimensions degrades validation perplexity by 600-1000% despite them only making up about 0.1% of all input features [Dettmers et al. 2022, Section 1 Introduction]. These outliers are in the activations, the hidden states that flow between layers. Figure 4 places them in a weight row only to show the arithmetic of a shared scale. LLM.int8() performs 16-bit matrix multiplication for the outlier feature dimensions and 8-bit matrix multiplication for the other 99.9% of the dimensions [Dettmers et al. 2022, Section 1 Introduction].

Three later methods treat outliers differently. GPTQ rounds the weights of a layer one column at a time and adjusts the remaining ones to compensate, using second-order information. It can quantise GPT models with 175 billion parameters in approximately four GPU hours, reducing the bitwidth down to 3 or 4 bits per weight [Frantar et al. 2022, Abstract]. AWQ observes that there is a small fraction (0.1%-1%) of salient weights [Lin et al. 2023a, Section 1 Introduction] and that we should refer to the activation distribution instead of the weight distribution [Lin et al. 2023a, Section 1 Introduction] to find them (Lin et al. 2023a). It then scales the salient channels up before rounding, so that they lose less precision. SmoothQuant, which quantises activations as well, smooths the activation outliers by offline migrating the quantisation difficulty from activations to weights with a mathematically equivalent transformation [Xiao et al. 2022, Abstract]. The notation W$a$A$b$KV$c$ gives the bits of weights, activations, and cache: weight-only INT4 is W4A16; SmoothQuant is W8A8.

### Effect of quantisation on memory and time

No form of quantisation changes the number of multiply–adds. Weight-only quantisation does not shorten a compute-bound prefill, because the weights are expanded back to 16-bit before multiplying. FP8 or INT8 kernels that multiply in 8 bits (W8A8) shorten it because the GPU’s 8-bit peak rate is twice its 16-bit one (485 against 242 TFLOPS on the L4 [NVIDIA L4 Tensor Core GPU, Product Specifications], 3,958 against 1,979 on the H100 [NVIDIA H100 GPU, Product Specifications], both with sparsity). What weight-only quantisation does reduce is the bytes read in every decode step. For Llama-3.1-8B at batch 1 on an H100, the lower bound per generated token falls from 5.02 ms in BF16 to 2.78 ms with 8-bit and 1.66 ms with 4-bit weights. On an L4, 4-bit weights (4.0 GB) leave 20 GB for caches instead of 8 GB (our derivation).

### The clinical evidence

Three studies in the briefing measure quantised models on medical tasks. All three are on text-only language models of 7–8B parameters.

*Twagirayezu et al. (2026)* evaluate five 7–8B parameter models at FP16, GPTQ-INT8, and GPTQ-INT4 [Twagirayezu and Mitra 2026, Abstract] with group size 128 and 128 WikiText-2 calibration samples [Twagirayezu and Mitra 2026, Quantization]. All changes are relative: Δ% = (quantised − FP16)/FP16 × 100 [Twagirayezu and Mitra 2026, Evaluation Protocol]. Under INT8, degradation never exceeds −1.9% relative to the FP16 baseline [Twagirayezu and Mitra 2026, INT8 GPTQ Preserves Performance on MCQ Benchmarks] on the three multiple-choice benchmarks. On HealthBench, a set of open-ended health conversations scored against rubrics and run only on the three instruction-tuned models, INT8 changes the overall score by between −3.5% (Llama-3.1-8B) and +1.0% (Med42-8B) [Twagirayezu and Mitra 2026, INT8 GPTQ Preserves Performance on MCQ Benchmarks], but on its emergency subgroup Qwen2.5-7B shows −9.4% INT8 degradation [Twagirayezu and Mitra 2026, INT8 GPTQ Preserves Performance on MCQ Benchmarks]. Under INT4, results diverge by model: on MedMCQA, from −19.7% (BioMistral-7B) to +0.0% (Meditron-7B) [Twagirayezu and Mitra 2026, INT4 GPTQ Degradation Is Model-Dependent, Not Universal]. On HealthBench, Llama-3.1-8B loses −23.0% overall [Twagirayezu and Mitra 2026, INT4 GPTQ Degradation Is Model-Dependent, Not Universal], while Qwen2.5-7B shows a smaller overall drop (−3.0%) but its emergency subgroup degrades by −26.8% [Twagirayezu and Mitra 2026, INT4 GPTQ Degradation Is Model-Dependent, Not Universal], and its refusal rate on MedSafetyBench’s harmful requests falls from 0.373 to 0.307 (−17.8%) [Twagirayezu and Mitra 2026, MedSafetyBench: Harmful Request Refusal].

The emergency subgroup has n = 19 [Twagirayezu and Mitra 2026, Benchmarks] items, and the authors treat this finding as a preliminary signal [Twagirayezu and Mitra 2026, HealthBench: Open-Ended Generation and Risk Stratification]. HealthBench is scored by the model judging its own response against each criterion [Twagirayezu and Mitra 2026, Benchmarks], which the authors note may inflate or deflate scores in a precision-dependent manner [Twagirayezu and Mitra 2026, Limitations and Future Work]. The MedMCQA baselines are low. MedMCQA questions have four options, so guessing scores 0.25 (our knowledge of the dataset. The paper does not state it). Llama-3.1-8B’s FP16 score is 0.178 [Twagirayezu and Mitra 2026, Table 1] and BioMistral-7B’s 0.213 [Twagirayezu and Mitra 2026, Table 1], both below chance, and BioMistral-7B’s −19.7% is a fall from 0.213 to 0.171. Med42-8B (0.272 [Twagirayezu and Mitra 2026, Table 1]) and Qwen2.5-7B (0.297 [Twagirayezu and Mitra 2026, Table 1]) are within 0.05 of chance. For four of the five models, the MedMCQA column probably measures the answer-extraction step more than medical knowledge, and its relative changes, including the headline −19.7%, say little about what quantisation does to knowledge (our reading). And the inter-model range in FP16 refusal rate (10.2%–74.9%) exceeds any single quantisation-induced change [Twagirayezu and Mitra 2026, MedSafetyBench: Harmful Request Refusal]: for refusal, the choice of model matters more than its precision. The authors conclude that INT8 GPTQ can be broadly recommended; INT4 deployment requires empirical validation against every clinical task [Twagirayezu and Mitra 2026, Conclusion].

*Rasmussen et al. (2026)* test three 7-billion-parameter Mistral variants [Rasmussen and Qin 2026, Abstract] on sentence classification in medical abstracts, with LLM.int8() for INT8 [Rasmussen and Qin 2026, Quantization Conditions] and NF4 for INT4 [Rasmussen and Qin 2026, Quantization Conditions]. Eight-bit quantisation changes accuracy by at most 1.1 percentage points for the adapted checkpoints [Rasmussen and Qin 2026, Abstract]. Four-bit effects are mixed. Its central observation concerns evaluation, not quantisation: switching from summed to mean-token log-likelihood reverses which model appears better calibrated [Rasmussen and Qin 2026, Abstract].

*The EMNLP 2026 study* quantises weights, activations, and cache to 4 bits with OSTQuant, a transformation-based post-training quantisation method that serves as the study’s baseline (OSTQuant under W4A4KV4 [When Quantization Preserves Accuracy but Not Evidence: Expla, Abstract]), on four 7–8B models. On MedExpQA, OSTQuant raises average accuracy from 31.80 to 36.80 but reduces full-precision agreement to 48.66 [When Quantization Preserves Accuracy but Not Evidence: Expla, Section 6.1 Answer Preservation and Rationale Reconstruction], and the share of rationales that support the chosen answer drops from the full-precision value of 90.40 to 56.54 [When Quantization Preserves Accuracy but Not Evidence: Expla, Section 6.1 Answer Preservation and Rationale Reconstruction]. Here accuracy rose while the rationales degraded. The authors’ own explanation-aware method brings this measure back close to the reference [When Quantization Preserves Accuracy but Not Evidence: Expla, Section 6.1 Answer Preservation and Rationale Reconstruction]. They add that their work is not evidence that any quantised model is safe [When Quantization Preserves Accuracy but Not Evidence: Expla, Limitations] for clinical use.

#### Gaps in the evidence for CT (research level)

None of these studies quantises a vision encoder, a projector, or a language model that reads image tokens. CT adds two reasons for caution that text benchmarks cannot test. Visual tokens pass through the language model’s layers as activations whose distribution differs from text, so activation outliers measured on WikiText calibration data (the calibration set of 2609.22216) may not be the ones that matter. And the findings that drive clinical risk are often small, a few visual tokens out of 13,824, which is the regime where coarse rounding of the attention inputs could lose them. Until a CT study exists, the evidence supports the briefing’s practical recommendation (BF16 or FP8 weights, INT8 with validation, an FP8 cache) as a conservative default, not as a tested result for 3D CT.

## 7. Deployment

**In short.** Putting the pieces together for one hospital GPU: an 8B model reading uncompressed CTs can serve on the order of a few thousand reports per hour on an H100 in the best case, while on a 24 GB L4 ORCA’s implementation ran out of memory with one uncompressed CT. The language model’s size and attention layout together change these numbers by a factor of two to three. No full-report system for 3D CT is deployed today, and regulators have only begun to track language-model components in devices, so these estimates describe engineering feasibility, not clinical readiness.

### Capacity of one H100

The formulas of §1–§3 give an upper bound on throughput. Take one H100, BF16 weights and cache, CTs of 13,824 visual tokens with a 64-token prompt and a 400-token report, and assume 40% utilisation during prefill. Llama-3.1-8B fits a batch of 32 CTs (76 GB of weights and caches, leaving about 4 GB for activations, so prefill must be chunked). Prefilling 32 CTs takes about 20 s and decoding 400 tokens for all of them about 9 s: about 4,000 reports per hour. In this schedule a batch of reports is ready after about 29 s; a single report needs at least its own prefill and decode, about 9.5 s. Qwen3.5-4B, with half the weights and a quarter of the cache, reaches about 9,500 reports per hour at the same batch, with batches ready after about 12 s and at least 3.2 s per report (our derivation. Real systems lose further time to scheduling, the vision encoder, and text processing).

For scale, the 5C Network review cites over 100 million CT scans performed annually in the United States alone [5C Network report 2026, Abstract], about 11,000 per hour on average. In the best case of the estimate above, that national volume would fit on three H100s, so compute does not limit clinical use. The binding constraints are elsewhere: memory on the GPUs a hospital already owns (on an L4-class card, an 8B model’s weights and one uncompressed CT’s cache fit in 17.9 GB, but ORCA’s run failed on activations, so prefill must be chunked or the tokens compressed), latency per report when batches are small, and above all validation.

### Deployed systems and regulation

The same review states that no deployed system generates complete radiology reports from raw imaging volumes [5C Network report 2026, Abstract], and estimates that among cleared devices few process volumes natively: of 1,200+ FDA-cleared radiology AI devices, we estimate fewer than 5% employ true 3D volumetric processing [5C Network report 2026, Section 5.1 Characterizing the Gap]. The FDA’s list of AI-enabled devices is not a comprehensive resource [List of Artificial Intelligence-Enabled Medical Devices, Contents of the AI-Enabled Medical Devices List], and the agency says it will explore methods to identify and tag medical devices that incorporate foundation models, from large language models (LLMs) to multimodal architectures [List of Artificial Intelligence-Enabled Medical Devices, Contents of the AI-Enabled Medical Devices List]: language-model components are not yet separately identified in it.

The review argues for hybrid designs that pair a vision–language model (VLM) with segmentation, because segmentation provides anatomical grounding that VLMs alone cannot guarantee [5C Network report 2026, Section 6.4 Architecture D: Hybrid (Recommended)], and rates the hybrid as leading in 3D understanding, report quality, and interpretability at the cost of latency and complexity [5C Network report 2026, Section 6.2 Architecture B: Modular Pipeline (Segmentation + Classification + LLM)]. In cost terms, a hybrid adds a segmentation model’s run per CT to the language model’s prefill and decode.

#### Contents of a deployment report (research level)

Few of the papers read here report enough to reproduce a cost. A deployment or evaluation report for a CT language model should state: (i) the number of visual and text tokens per CT, (ii) the language model’s attention layout (layers with a growing cache, key/value heads, and head size), (iii) the numeric formats of weights, activations, and cache, and the quantisation method and calibration data, (iv) the GPU, the serving software, the batch size, and whether prefixes are reused, and (v) prefill and decode times separately, with the FLOP-counting convention if FLOPs are given. ORCA’s Table 8 is the closest to this among the CT papers read, and it omits the counting convention and the answer length.

## 8. Summary

**In short.** One CT of 13,824 visual tokens costs an 8B language model 16 GB of weights, 1.8 GB of cache, about 244 TFLOP of prefill, and, for every generated token, one read of the 15 GB of weight matrices and of the cache. Prefill is compute-bound and scales with the number of visual tokens; decode is bandwidth-bound and scales with the bytes of weights and cache. Token compression reduces the first; quantisation and attention layouts reduce the second.

- The KV cache is $2 \cdot L_{\text{cache}} \cdot H_{kv} \cdot d_h \cdot b \cdot S$ bytes. For Llama-3.1-8B it is 128 KiB per token, which reproduces ORCA’s 1,820 MB exactly with a 64-token prompt. Grouped-query attention, local windows, and linear-attention layers change the factors in front of $S$. Qwen3.5-4B keeps a growing cache in only 8 of its 32 layers.
- Peak memory is weights plus caches plus activations. ORCA’s uncompressed CT failed on the L4 for lack of room for activations (about 9 GB), not for the cache.
- Prefill FLOPs are about $2 \times$ parameters $\times S$ plus $2 H_q d_h S^2$ per full-attention layer. Reported FLOPs depend on a counting convention: ORCA’s 324 TFLOP appears to count the full attention matrix, the input embedding, and the output head at every position, for a prefill that a causal kernel performs in 244.
- In a model with full attention in every layer, attention overtakes the weight matrices at $S^{*} = P_{\text{layer}} / (H_q d_h)$: about 53,000 tokens for Llama-3.1-8B, against $12d = 49{,}152$. Qwen3.5-4B, with attention in 8 of 32 layers, crosses over at about 109,000.
- Prefill time is bounded by FLOPs over peak FLOP rate, decode time by bytes over bandwidth. This is why 64-fold token compression shortened ORCA’s report time by only 22%.
- Asking one question per finding repeats the prefill. Prefix caching, with the image before the question, removes most of that cost.
- 8-bit weights changed text-only medical benchmarks by at most a few relative percent in either direction, with two exceptions (−9.4% on a 19-item subgroup, +4.2 points for an unadapted base model). 4-bit weights had model-dependent effects, including on refusal of harmful requests. No quantisation study exists for 3D CT vision–language models.

## 9. Open problems

1.  *Quantisation of CT vision–language models.* No study read here quantises a model that reads image tokens, let alone 3D CT. Which components (encoder, projector, language model, cache) tolerate 8 or 4 bits, and with what calibration data?
2.  *Small findings under cheap attention.* Local windows, linear-attention states, and latent caches were evaluated on text perplexity and retrieval. Whether they lose small lesions represented by a few of 13,824 visual tokens is unmeasured.
3.  *Cost reporting.* CT papers report accuracy without the cost of obtaining it (calls per CT, tokens, hardware, prefix reuse). A standard cost card, like the evaluation card of P1.3, would make cost–accuracy comparisons possible.
4.  *Activation memory of long multimodal prompts.* ORCA’s 9 GB gap between weights plus cache and peak memory is unexplained in the paper. Chunked prefill bounds it, but its effect on latency for CT-length prompts has not been reported.
5.  *Throughput at hospital scale.* The capacity estimate of §7 is an upper bound from formulas. Measured throughput of a CT report generator under a realistic mix of CT sizes and questions has not been published.

## 10. Check yourself

1.  Why does decode need a KV cache at all? What would each generated token cost without one?
2.  Compute the KV cache of one token for Llama-3.1-8B in BF16 (32 layers, 8 key/value heads of dimension 128). How many tokens correspond to ORCA’s 1,820 MB?
3.  ORCA’s KV cache shrinks 50-fold when the visual tokens shrink 64-fold. Why not 64-fold?
4.  Weights and cache of Llama-3.1-8B for one uncompressed CT total 17.9 GB. Why did ORCA’s run fail on a 24 GB GPU?
5.  Qwen3.5-4B has 32 layers. Why is its cache per token a quarter of what 32 layers with 4 key/value heads of dimension 256 would need, and what does it keep instead?
6.  Two papers report 244 and 324 TFLOP for the same prefill. Name the counting choices that could explain the difference.
7.  Derive the crossover length $S^{*}$ at which causal attention FLOPs equal weight-matrix FLOPs in one layer. Why is it 53,248 for Llama-3.1-8B rather than $12d = 49{,}152$?
8.  An H100 has a dense BF16 peak of about 990 TFLOP/s and 3.35 TB/s of bandwidth. Is the prefill of one CT compute-bound or bandwidth-bound? And one decode step at batch size 1?
9.  Compressing visual tokens 64-fold cut ORCA’s prefill latency 31-fold but its time per report by only 22%. Explain.
10. MedGemma 1.5 asked 18 questions per CT, with the slices before each question. Estimate how much prefill work prefix caching saves, and what it costs.
11. With one scale per row, why do 4-bit weights round mostly to zero when a row contains a single large outlier? Name two remedies.
12. A study reports that INT4 quantisation changed a model’s MedMCQA accuracy by −11.2% from an FP16 baseline of 0.178. What would you check before drawing a conclusion?

Answers

1.  Without a cache, each new token would have to recompute the keys and values of all earlier tokens in every layer, i.e. repeat the prefill of the whole prompt for every generated token. For a CT that is a 244 TFLOP prefill per word of the report. The cache trades this compute for memory.
2.  $2 \cdot 32 \cdot 8 \cdot 128 \cdot 2 = 131{,}072$ bytes (128 KiB). $1{,}820 \times 10^6 / 131{,}072 \approx 13{,}886$, i.e. 13,888 tokens within rounding: 13,824 visual tokens plus 64 text tokens.
3.  The text tokens (64, in ORCA’s runs) are not compressed: $(13{,}824 + 64)/(216 + 64) = 49.6$.
4.  Activations. The peak (27.1 GB) exceeds weights plus cache by about 9 GB of temporary tensors of the forward pass. Scores at every position of the output head alone could account for several gigabytes. Chunked prefill or computing logits only at the last position would reduce it.
5.  Only 8 of its 32 layers are softmax-attention layers with a growing cache; the other 24 are Gated DeltaNet layers that keep a fixed-size state (32 heads × 128 × 128 numbers each, about 50 MB in total at 4 bytes) whatever the length.
6.  1.  Full $S \times S$ attention instead of its causal lower triangle (a factor of 2 on attention), (ii) counting the input embedding as a matrix product, and (iii) applying the output head at every position instead of the last. For Llama-3.1-8B at 13,888 tokens these add 50.6, 14.6, and 14.6 TFLOP.
7.  Per layer and causal: $2 P_{\text{layer}} S = 2 H_q d_h S^2$, so $S^{*} = P_{\text{layer}}/(H_q d_h)$. Llama-3.1-8B’s layer has 218,103,808 parameters (13.0·d², because of its 3.5·d SwiGLU and its GQA projections), and $H_q d_h = 4{,}096$, so $S^{*} = 53{,}248$ (53,247 with the exact causal sum). Kaplan’s standard layer has 12·d².
8.  Ridge point ≈ 990 × 10¹² / 3.35 × 10¹² ≈ 295 FLOP per byte. Prefill of 13,888 tokens performs about 13,888 FLOPs per byte of BF16 weights: compute-bound. Decode at batch 1 performs about 1 FLOP per byte: bandwidth-bound.
9.  Prefill fell from 371.5 to 11.8 ms, but the report time is dominated by decode (about 1.4 s), which reads all weights once per generated token whatever the number of visual tokens.
10. For a Llama-sized model at 21,824 tokens: 18 full prefills ≈ 7,700 TFLOP; one prefill plus 18 short questions ≈ 450 TFLOP, about 17-fold less. The cost is keeping the CT’s cache (about 2.9 GB) in memory while its questions are served, and a serving system that matches prefixes.
11. The scale is set by the largest value: with 15 levels spread over ±0.5, the step is 0.07, and weights of typical size 0.02 round to zero. Remedies: smaller groups (one scale per 128 weights), keeping outliers in 16-bit (LLM.int8()), or rescaling channels before rounding (AWQ, SmoothQuant).
12. 1.  That the change is relative (−11.2% of 0.178 is 2 points), (ii) that 0.178 is below the 0.25 chance level of a four-option test (as is BioMistral-7B’s 0.213 in the same study), which points to an answer-extraction problem, (iii) the sample size and interval, and (iv) whether the same holds for other models and for the task you care about.

## References

- 5C Network report 2026. From Slices to Reports: The State of AI in Cross-Sectional Medical Imaging. https://www.5cnetwork.com/research/from-slices-to-reports-2026.pdf
- Ainslie et al. 2023. GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. https://arxiv.org/abs/2305.13245
- bfloat16 floating-point format. bfloat16 floating-point format. https://en.wikipedia.org/wiki/Bfloat16_floating-point_format
- Dao et al. 2022. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. https://arxiv.org/abs/2205.14135
- DeepSeek-AI et al. 2024. DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model. https://arxiv.org/abs/2405.04434
- Dettmers et al. 2022. LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale. https://arxiv.org/abs/2208.07339
- Dettmers et al. 2023. QLoRA: Efficient Finetuning of Quantized LLMs. https://arxiv.org/abs/2305.14314
- Frantar et al. 2022. GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. https://arxiv.org/abs/2210.17323
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Jiang et al. 2023b. Mistral 7B. https://arxiv.org/abs/2310.06825
- Kaplan et al. 2020. Scaling Laws for Neural Language Models. https://arxiv.org/abs/2001.08361
- Kwon et al. 2023. Efficient Memory Management for Large Language Model Serving with PagedAttention. https://arxiv.org/abs/2309.06180
- Liang et al. 2026c. ORCA: ORgan-Centroid Aggregation for Training-Free 3D CT Visual Token Compression. https://arxiv.org/abs/2608.00345
- Lin et al. 2023a. AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration. https://arxiv.org/abs/2306.00978
- List of Artificial Intelligence-Enabled Medical Devices. List of Artificial Intelligence-Enabled Medical Devices. https://www.fda.gov/medical-devices/software-medical-device-samd/artificial-intelligence-enabled-medical-devices
- Liu et al. 2024a. KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache. https://arxiv.org/abs/2402.02750
- Micikevicius et al. 2022. FP8 Formats for Deep Learning. https://arxiv.org/abs/2209.05433
- Myronenko et al. 2026. NV-Reason-CT: 3D Visual Language Model for CT Analysis. https://arxiv.org/abs/2609.27511
- NVIDIA H100 GPU. NVIDIA H100 GPU. https://www.nvidia.com/en-us/data-center/h100/
- NVIDIA L4 Tensor Core GPU. NVIDIA L4 Tensor Core GPU. https://www.nvidia.com/en-us/data-center/l4/
- Pope et al. 2022. Efficiently Scaling Transformer Inference. https://arxiv.org/abs/2211.05102
- Qwen/Qwen3.5-4B. Qwen/Qwen3.5-4B. https://huggingface.co/Qwen/Qwen3.5-4B/raw/main/README.md
- Rasmussen and Qin 2026. When Calibration Depends on the Scoring Rule: Quantized Biomedical LLM Classification. https://arxiv.org/abs/2608.03854
- Roofline model. Roofline model. https://en.wikipedia.org/wiki/Roofline_model
- Sellergren et al. 2026. MedGemma 1.5 Technical Report. https://arxiv.org/abs/2604.05081
- Shazeer 2019. Fast Transformer Decoding: One Write-Head is All You Need. https://arxiv.org/abs/1911.02150
- Team et al. 2025. Gemma 3 Technical Report. https://arxiv.org/abs/2503.19786
- Twagirayezu and Mitra 2026. The Effect of Quantization on Clinical Benchmarks: Accuracy and Safety Across Model Families. https://arxiv.org/abs/2609.22216
- When Quantization Preserves Accuracy but Not Evidence: Expla. When Quantization Preserves Accuracy but Not Evidence: Explanation-Aware Post-Training Quantization for Medical LLMs. https://aclanthology.org/2026.emnlp-main.1828.pdf
- Xiao et al. 2022. SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models. https://arxiv.org/abs/2211.10438
- Yang et al. 2024. Gated Delta Networks: Improving Mamba2 with Delta Rule. https://arxiv.org/abs/2412.06464
- Zheng et al. 2023a. SGLang: Efficient Execution of Structured Language Model Programs. https://arxiv.org/abs/2312.07104
- Zhong et al. 2024. DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving. https://arxiv.org/abs/2401.09670
