# Attention and its alternatives: KV cache, trainable sparse attention and linear-recurrent hybrids

Source: https://xserban.github.io/folia/frontier-systems/posts/f3-2-attention-and-alternatives/ · Version 0.13 (2026-12-14) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Pope et al. 2022, Section 3.3 Partitioning the attention layer], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Reading time about 60 minutes at the default depth. This lecture builds on 1.1 and 1.2.*

## Introduction

A transformer layer has two parts whose costs behave differently as the context grows. The feed-forward part does the same work for every token, whatever came before it. Attention does not: to produce token $t$, each attention layer compares a query from token $t$ with a key from every earlier token and mixes their values. In generation the keys and values of earlier tokens are kept in memory, the KV cache of 1.1 §2, and each new token reads all of them. Lecture 1.1 showed that, for a model with grouped-query attention, this read makes decoding at long context memory bound whatever the batch size, and named the levers: smaller caches, quantised caches, and the serving designs of Part 7. The designs below change how many bytes are read and how much arithmetic each byte serves. For DeepSeek’s latent attention the attention part of a decode step comes close to the compute limit (§1).

**Overview.** This lecture covers the levers that change the model. They fall into three families.

1.  **Cache less per token.** Let several query heads share one cached key and value (multi-query and grouped-query attention), or cache one compressed vector per token from which all heads’ keys and values can be recovered (DeepSeek’s multi-head latent attention, MLA). §1 counts the bytes and the arithmetic. §2 shows how MLA avoids rebuilding keys and values at every step, and why this requires a separate key for position information.
2.  **Read fewer tokens.** Train the model to attend, for each query, to a small learned subset of the cache: Native Sparse Attention (NSA), MoBA and DeepSeek Sparse Attention (DSA) in §3.
3.  **Keep a fixed-size memory.** Replace attention in most layers with a recurrence whose state has the same size at every context length: linear attention, Mamba-2, the delta rule and its gated variants (§4), trained with matrix multiplications as in §5, and interleaved with a few full-attention layers (§6).

Each family gives something up. Sharing and compression constrain what keys and values can express. Sparse attention can miss a token it did not select. A fixed-size memory can hold only so much, and retrieving one earlier token exactly is what it does worst. §7 sets out the evidence for each family with its setting (model size, training tokens, benchmark, baseline), and finds the last question, whether hybrids match full attention at the largest scales, contested.

**Running example.** One decode step of DeepSeek-V3’s attention at a context of 128K tokens ($s = 131{,}072$). DeepSeek-V3 has 61 layers and 128 query heads of dimension 128, and caches per token and layer a 512-dimensional latent vector plus a 64-dimensional rotary key, 576 values in all (§1). In BF16 that is 1,152 bytes per token per layer and 70,272 bytes per token over the model, so a 128K-token sequence holds about 9.2 GB of cache, all of which each decode step reads. Each section computes the same step for its design: an uncompressed multi-head cache of the same shape (§1), DeepSeek-V3.2’s sparse attention with 2,048 selected tokens per query (§3), and a hybrid that keeps full attention in one layer of four (§6).

**What this lecture does not cover.** The FLOP and byte counts of attention, the KV-cache bytes per token $\kappa$ and the decode intensity $I_{\text{decode}}$ are defined in 1.1 §2 and §3 and used here by reference. 1.2 §7 treats bytes per token as a parameter of the machine model. Rotary position embedding (RoPE) itself, position interpolation, query–key normalisation and attention-logit growth are in 3.1. The MuonClip optimiser and multi-token prediction are in 3.3, and attention kernels and low-precision arithmetic are in 3.4. Splitting attention across devices along the sequence (context parallelism) is Part 4 §2. Paging, quantising, evicting and sharing KV caches in a serving system are Part 7 §2.

**Notation.** The lecture uses 1.1’s symbols: $s$ (context length in tokens), $b$ (sequences in a batch), $a$ (query heads), $L$ (layers), $e$ (bytes per element), $n_{kv}$ (key–value heads), $d_{\mathrm{head}}$ (head dimension), $\kappa$ (KV-cache bytes per token), $I$ (arithmetic intensity) and $I^{*}$ (ridge point). It adds $d_c$ and $d_R$ (MLA’s latent and rotary-key dimensions), $s_q$ (query tokens per sequence in a decode step), $I_{\text{att}}$ (intensity of the attention part of a step), $n_{\text{sel}}$ (tokens selected per query), $\sigma_{t,j}$ (an indexer’s score), $\mathbf S_t$ (a recurrent state), $d_k, d_v$ (key and value dimensions of a recurrent layer), $\gamma_t$ (decay gate), $\zeta_t$ (writing strength), $\ell_{\text{ch}}$ (chunk length) and $\rho$ (cheap layers per full-attention layer in a hybrid). The papers write the decay gate and the writing strength as $\alpha_t$ and $\beta_t$. This series reserves $\alpha$ and $\beta$ for latency and inverse bandwidth (1.1 §4), so the gates are renamed. The same applies to DSA’s index score, which the paper writes $I_{t,s}$, and to the chunk length, which the papers write $C$.

## Background: attention, the KV cache and memories

**In short.** Attention lets each token look back at every earlier token and take a weighted mix of what they carry. To avoid recomputing, a model keeps for each earlier token two vectors, a key (what the token offers to be matched against) and a value (what it passes on if matched). This store, the KV cache, grows by one entry per token per layer. Generating the next token means reading the whole store. In the original design each number read is used for very little arithmetic, so at long contexts the reading, not the arithmetic, takes the time. The designs in this lecture change that balance.

### Queries, keys, values and heads

In one attention layer each token $t$ is projected into a query $\mathbf q_t$, a key $\mathbf k_t$ and a value $\mathbf v_t$. The output for token $t$ is a weighted average of the values of tokens $j \le t$, with weights from the softmax of the scores $\mathbf q_t^\top \mathbf k_j / \sqrt{d_{\mathrm{head}}}$: $$
\mathbf o_t = \sum_{j \le t} \frac{\exp(\mathbf q_t^\top\mathbf k_j/\sqrt{d_{\mathrm{head}}})}{\sum_{j' \le t}\exp(\mathbf q_t^\top\mathbf k_{j'}/\sqrt{d_{\mathrm{head}}})}\,\mathbf v_j .
$$ The restriction $j \le t$ is the causal mask: a token sees only its past. A layer runs $a$ such computations side by side, one per attention head, each with its own projections of dimension $d_{\mathrm{head}}$, and concatenates their outputs.

### The KV cache, prefill and decode

During generation the keys and values of earlier tokens do not change, so they are computed once and kept: the KV cache. Lecture 1.1 §2 separates the two phases of inference. Prefill processes the prompt in one pass, with large matrix products and high arithmetic intensity. Decode produces one token per sequence per step. Each step reads the weights and, in every attention layer, the cached keys and values of all earlier tokens. With multi-head attention, each cached number is used by one head for one multiply-add per query, so attention at decode does about one FLOP per byte read in BF16, far below the H100’s ridge point of 295 FLOPs per byte (1.1 §1). The cache per token over the whole model is $\kappa = 2\,L\,n_{kv}\,d_{\mathrm{head}}\,e$ bytes (1.1 §2), and the total for a batch is $b\,s\,\kappa$.

### State as a memory of outer products

The recurrent alternatives of §4 store the past differently. Take a matrix $\mathbf S$ and, for each token, add the outer product $\mathbf v_t\mathbf k_t^\top$. Multiplying the sum by a query gives $\mathbf S\mathbf q = \sum_j \mathbf v_j(\mathbf k_j^\top\mathbf q)$: each stored value weighted by how well its key matches the query. This is attention without the softmax, and the memory $\mathbf S$ has $d_v \times d_k$ entries however many tokens were written into it. If the keys are orthogonal unit vectors, querying with one of them returns its value exactly. A $d_k$-dimensional space has at most $d_k$ orthogonal directions, so beyond $d_k$ keys the stored values start to interfere.

### Other terms used

A low-rank matrix factors through a smaller intermediate dimension. Top-k selection keeps the $k$ highest-scoring items. Perplexity is the exponential of the average per-token loss. The KL divergence measures how far one distribution is from another. A needle-in-a-haystack test hides a fact in a long text and asks for it back. RULER is a suite of such retrieval tasks at set lengths, and LongBench a suite of long-document tasks. AIME is a set of competition mathematics problems, and AA-LCR a long-context reasoning benchmark. Supervised fine-tuning (SFT) trains a pretrained model on example responses. SRAM is the small on-chip memory of a GPU (1.2 §1). Triton is a Python-embedded language for writing GPU kernels (1.3). A mixture-of-experts model activates only some of its parameters per token, so it has a total and an active parameter count (Kimi Linear in §6, for example, has 48B total and 3B active parameters).

## 1. Sharing and compressing the cache: MHA, MQA, GQA and MLA

**In short.** In the original design every attention head keeps its own key and value for every token, so the cache grows with the number of heads. Letting heads share a key and value shrinks the cache in proportion: all heads sharing one (multi-query attention) or groups of heads sharing one each (grouped-query attention). DeepSeek’s latent attention goes further: it stores one short compressed vector per token from which every head’s key and value can be recovered, and caches about 57 times less than the original design at the same size. Sharing has a second effect: each number read from memory is now used by many heads, so the chip does more arithmetic per byte and waits less.

### Four ways to cache a token

All four designs fit one formula. Per token and per layer, a design caches some number of values, the *entries*. The cache per token over the model is entries $\times\, L \times e$. Pope et al. describe the first step away from one key and value per head: multiquery attention keeps all query heads but a single key and value head shared across them, which reduces the KV cache, and the time spent loading it, by a factor of the number of heads [Pope et al. 2022, Section 3.3 Partitioning the attention layer]. Grouped-query attention (GQA) sits between the two: $n_{kv}$ key–value heads, each shared by $a/n_{kv}$ query heads. Llama 3 uses GQA with 8 key-value heads to improve inference speed and to reduce the size of key-value caches during decoding [Grattafiori et al. 2024, Section 3.2 Model Architecture].

DeepSeek’s multi-head latent attention (MLA) caches neither keys nor values. Its core is a joint low-rank compression of keys and values [DeepSeek-AI et al. 2024a, Section 2.1 Multi-Head Latent Attention: Boosting Inference Efficiency, ‘2.1.2 Low-Rank K…]: each token’s hidden state $\mathbf h_t$ is projected down to a latent $\mathbf c_t = W^{DKV}\mathbf h_t$ of dimension $d_c$, and every head’s key and value are linear functions of it, $\mathbf k^C_{t,i} = W^{UK}_i\mathbf c_t$ and $\mathbf v^C_{t,i} = W^{UV}_i\mathbf c_t$. Only the latent is cached, $d_c\,l$ elements per token for $l$ layers [DeepSeek-AI et al. 2024a, Section 2.1 Multi-Head Latent Attention: Boosting Inference Efficiency, ‘2.1.2 Low-Rank K…]. A second, small vector per token carries position information (§2): a key of dimension $d_R$ shared by all heads, so the total cache is $(d_c + d_R)\,l$ elements [DeepSeek-AI et al. 2024a, Section 2.1 Multi-Head Latent Attention: Boosting Inference Efficiency, ‘2.1.3 Decoupled…].

The four counts of values per token per layer are therefore

| Design | Values per token per layer | Query heads per entry |
|:---|:---|:---|
| Multi-head attention (MHA) | $2\,a\,d_{\mathrm{head}}$ | 1 |
| Grouped-query attention (GQA) | $2\,n_{kv}\,d_{\mathrm{head}}$ | $a/n_{kv}$ |
| Multi-query attention (MQA) | $2\,d_{\mathrm{head}}$ | $a$ |
| Multi-head latent attention (MLA) | $d_c + d_R$ | $a$ (after absorption, §2) |

and $\kappa$ = values $\times\, L \times e$ for each, which for GQA is 1.1’s $\kappa = 2\,L\,n_{kv}\,d_{\mathrm{head}}\,e$. DeepSeek-V2’s own table counts elements rather than bytes: the cache is measured in elements regardless of storage precision, and with $d_c = 4d_h$ and $d_h^R = d_h/2$ MLA’s cache equals that of GQA with only 2.25 groups [DeepSeek-AI et al. 2024a, Table 1]. (DeepSeek’s $d_h$ and $d_h^R$ are our $d_{\mathrm{head}}$ and $d_R$, and $4 + 0.5 = 4.5$ head dimensions is $2 \times 2.25$.)

**Figure 1.** KV-cache bytes per token (left, log scale) and decode intensity of attention (right, log scale) for the four designs at DeepSeek-V3’s shape ($a = 128$, $d_{\mathrm{head}} = 128$, $L = 61$, BF16, GQA with 8 key–value heads), computed from the table above and the intensity formula below. At the caption state MLA caches 70,272 bytes per token, 57 times less than MHA’s 3,997,696, and one decode step does 241.8 attention FLOPs per byte of cache read, below the H100 ridge of 295 (dashed). *Try:* switch to 64 heads, as in Kimi K2, and see MLA’s intensity halve while its cache does not change. Switch to two query tokens per step and see every design’s intensity double. MLA’s intensity assumes the absorbed computation of §2. Projections, the softmax and the weight reads are not counted.

### Worked numbers

**DeepSeek-V2.** The configuration is 60 layers, 128 heads of dimension 128, $d_c = 512$ and $d_h^R = 64$ [DeepSeek-AI et al. 2024a, Section 3.1 Experimental Setups, ‘Model Hyper-Parameters’]. An MHA cache of the same shape would hold $2 \times 128 \times 128 \times 60 = 1{,}966{,}080$ elements per token, 3,932,160 bytes (3.75 MiB) in BF16. MLA holds $(512 + 64) \times 60 = 34{,}560$ elements, 69,120 bytes (67.5 KiB). The ratio is $1{,}966{,}080 / 34{,}560 \approx 56.9$, a 98.2% reduction. This is our arithmetic against a hypothetical model. The paper’s headline compares two different models: against DeepSeek 67B, DeepSeek-V2 reduces the KV cache by 93.3% and raises maximum generation throughput 5.76 times [DeepSeek-AI et al. 2024a, Abstract]. The 93.3% mixes architecture with quantisation: the deployed DeepSeek-V2 also stores its cache at about 6 bits per element (DeepSeek-AI et al. 2024a).

**DeepSeek-V3.** The shape is the same per layer, with 61 layers, 128 heads of dimension 128, $d_c = 512$ and $d_h^R = 64$ [DeepSeek-AI et al. 2024b, Section 4.2 Hyper-Parameters, ‘Model Hyper-Parameters’]: $576 \times 61 \times 2 = 70{,}272$ bytes per token. This matches the 70.272 KB per token that DeepSeek lists for V3 in BF16, against 327.680 KB for Qwen-2.5 72B and 516.096 KB for LLaMA-3.1 405B, both with GQA [Zhao et al. 2025a, Table 1]. The Llama value can be rebuilt from 126 layers and 8 key-value heads [Grattafiori et al. 2024, Table 3] with head dimension $16{,}384/128 = 128$: $2 \times 126 \times 8 \times 128 \times 2 = 516{,}096$ bytes. Its ratio to V3’s cache is 7.34 (ours), where the source table prints 7.28.

**The running example.** At $s = 131{,}072$, one DeepSeek-V3 sequence holds $70{,}272 \times 131{,}072 \approx 9.21 \times 10^{9}$ bytes of cache, 151 MB per layer. An MHA cache of the same shape would hold 57 times as much, about 524 GB, more than six H100s’ memory for one sequence.

### Decode intensity and head sharing

The cache size sets how many bytes a decode step reads. What the step does with each byte depends on how many query heads read it. With $s_q$ query tokens per sequence in the step (one normally, two when a multi-token-prediction draft is verified alongside), each cached entry (the values one key–value head stores for one token: $2d_{\mathrm{head}}$ for MHA and GQA, $d_c + d_R$ for MLA’s shared latent) is read once, assuming a fused kernel that reads each entry from HBM once (reading it twice halves the figure), and used by every query head that shares it. Each head does $2d$ FLOPs for a $d$-dimensional dot product with the key and $2d$ for the weighted sum of the value, so $$
I_{\text{att}} = \frac{\text{heads per entry} \times s_q \times \text{FLOPs per head per entry}}{\text{values per entry} \times e}.
$$ For MHA in BF16 this is $1 \times 1 \times 4d_{\mathrm{head}} / (2d_{\mathrm{head}} \cdot 2) = 1$ FLOP per byte. GQA multiplies it by $a/n_{kv}$ (16 for Llama 3 405B’s 128 heads and 8 key–value heads), and MQA by $a$. Absorbed MLA (§2) computes each head’s score over all $d_c + d_R = 576$ entries and its output over the $d_c = 512$ latent entries, so with 128 heads $$
I_{\text{att}} = \frac{128 \times (2 \times 576 + 2 \times 512)}{576 \times 2} = \frac{278{,}528}{1{,}152} \approx 242 \ \text{FLOPs per byte}.
$$ This is close to the H100 ridge of 295, which is the point: the attention part of MLA decode at 128 heads is no longer memory bound by a wide margin (compute time is about 82% of the time to read the cache), unlike MHA’s and GQA’s. Two query tokens per step ($s_q = 2$) give 484, past the ridge. These are our numbers from the shapes, not measurements, and they count the attention part of a step only. The ridge of 295 is a ratio of peak rates, and sustained rates are lower. If each tensor-parallel chip still reads the whole shared latent cache, splitting the heads divides the FLOPs per chip but not the bytes, and the figure falls (to about 60 at TP4, ours). At 128K tokens the attention part is about 2.2 TFLOP per token over 61 layers, about 30 times the 74 GFLOP of V3’s 37B active parameters (ours). The up-projections $W^{UK}$ and $W^{UV}$ (33.6 MB per layer in BF16, the size of one sequence’s latent cache at about 29K tokens) are also read each step and are not counted.

Kimi K2 kept MLA but cut the number of attention heads to 64, as opposed to 128 in DeepSeek-V3, to reduce computational overhead during inference [Kimi Team 2025 (Kimi K2), Section 2.3 Model Architecture]. In the formula above this halves the intensity, to about 121. The K2 authors weigh the two sides: DeepSeek-V3 sets heads to roughly twice the number of layers to use memory bandwidth better [Kimi Team 2025 (Kimi K2), Section 2.3 Model Architecture, ‘Number of Attention Heads’], but at a sequence length of 128K, going from 64 to 128 heads raises inference FLOPs by 83% [Kimi Team 2025 (Kimi K2), Section 2.3 Model Architecture, ‘Number of Attention Heads’], while doubling the heads lowers validation loss by only 0.5% to 1.2% at equal training tokens [Kimi Team 2025 (Kimi K2), Section 2.3 Model Architecture, ‘Number of Attention Heads’].

#### Quality ablations of MQA, GQA, and MLA (research level)

The DeepSeek-V2 authors trained three dense 7B models with MHA, GQA, and MQA, each on 1.33T tokens, with the same architecture apart from attention and parameters aligned to about 7B by the number of layers; MHA showed significant advantages on these benchmarks [DeepSeek-AI et al. 2024a, D.1 Ablation of MHA, GQA, and MQA]. They then trained pairs of mixture-of-experts models with MHA and MLA: two of about 16B parameters on 1.33T tokens and two of about 250B on 420B tokens; MLA performed better and needed 14% and 4% of MHA’s cache [DeepSeek-AI et al. 2024a, D.2 Comparison Between MLA and MHA].

| Comparison (DeepSeek-V2 appendix D) | Setting | MMLU (5-shot) | Other | Cache per token |
|:---|:---|:---|:---|:---|
| MQA / GQA (8 groups) / MHA | dense, about 7B, 1.33T tokens | 37.9 / 41.2 / 45.2 [DeepSeek-AI et al. 2024a, Table 8] | BBH (3-shot) 33.2 / 35.6 / 37.0 [DeepSeek-AI et al. 2024a, Table 8] | not reported |
| MHA / MLA, small | MoE, about 16B, 1.33T tokens | 48.7 / 50.0 [DeepSeek-AI et al. 2024a, Table 9] | C-Eval (5-shot) 51.6 / 50.9 [DeepSeek-AI et al. 2024a, Table 9] | 110.6K / 15.6K elements [DeepSeek-AI et al. 2024a, Table 9] |
| MHA / MLA, large | MoE, about 250B, 420B tokens | 57.5 / 59.0 [DeepSeek-AI et al. 2024a, Table 9] | C-Eval (5-shot) 57.9 / 59.2 [DeepSeek-AI et al. 2024a, Table 9] | 860.2K / 34.6K elements [DeepSeek-AI et al. 2024a, Table 9] |

The comparisons are the authors’ own, single runs as far as the paper reports, against baselines they configured. MLA is not uniformly ahead (C-Eval at the small scale favours MHA). They support the narrower statement the paper makes, that MQA and GQA need a smaller cache but do not match MHA [DeepSeek-AI et al. 2024a, Section 2.1 Multi-Head Latent Attention: Boosting Inference Efficiency], while MLA matched or beat MHA in these two MoE settings. We know of no independent replication at scale. The original MQA and GQA papers are not among the sources of this lecture (§11).

#### Kernels and delivered rates (research level)

Because absorbed MLA decode sits near the ridge, a kernel can approach the compute roof rather than the memory roof. DeepSeek’s FlashMLA kernels report up to 660 TFlops on NVIDIA H800 SXM5 GPUs [DeepSeek, FlashMLA repository README, News] and describe the update as an improvement for compute-bound workloads [DeepSeek, FlashMLA repository README, News], and the later sparse kernels for DSA up to 640 TFlops during prefilling and 410 TFlops during decoding [DeepSeek, FlashMLA repository README, News]. These are vendor-reported kernel peaks under conditions the README does not fully state. Kernel design is the subject of 3.4.

## 2. Weight absorption and the decoupled rotary key

**In short.** If MLA had to rebuild every head’s key and value from the stored compressed vectors at each step, it would save memory but do over a hundred times more arithmetic. It avoids this with a rearrangement: the step that expands a stored vector into a key can be moved onto the new token’s query instead, done once per step rather than once per stored token. The rearrangement breaks if the keys are rotated by position, as the common rotary position encoding does, because the rotation differs for every stored token. DeepSeek’s fix is to carry position in a small separate key that all heads share, and to leave the compressed part unrotated. Two later design choices follow from this: a common normalisation of keys cannot be applied, and models that drop position encoding from these layers can run them in the cheapest shared form.

### The equations of MLA

The equations below are rebuilt from DeepSeek-V2 (DeepSeek-AI et al. 2024a), in this lecture’s notation (bold for vectors, and $i$ indexes heads). Keys and values come from the cached latent, and queries are also compressed, to save activation memory in training, even though this does not reduce the cache [DeepSeek-AI et al. 2024a, Section 2.1 Multi-Head Latent Attention: Boosting Inference Efficiency, ‘2.1.2 Low-Rank K…]: $$
\begin{aligned}
\mathbf c_t &= W^{DKV}\mathbf h_t \in \mathbb R^{d_c}, &\quad \mathbf k^C_{t,i} &= W^{UK}_i\mathbf c_t, &\quad \mathbf v^C_{t,i} &= W^{UV}_i\mathbf c_t,\\
\mathbf c^Q_t &= W^{DQ}\mathbf h_t, & \mathbf q^C_{t,i} &= W^{UQ}_i\mathbf c^Q_t, & &\\
\mathbf q^R_{t,i} &= \mathrm{RoPE}_t(W^{QR}_i\mathbf c^Q_t) \in \mathbb R^{d_R}, & \mathbf k^R_t &= \mathrm{RoPE}_t(W^{KR}\mathbf h_t) \in \mathbb R^{d_R}. & &
\end{aligned}
$$ Head $i$ uses the query $[\mathbf q^C_{t,i};\mathbf q^R_{t,i}]$ and, for each earlier token $j$, the key $[\mathbf k^C_{j,i};\mathbf k^R_j]$. The rotary key $\mathbf k^R_j$ is the same for all heads. The output is $$
\mathbf o_{t,i} = \sum_{j\le t}\operatorname{softmax}_j\!\left(\frac{\mathbf q^{C\top}_{t,i}\mathbf k^C_{j,i} + \mathbf q^{R\top}_{t,i}\mathbf k^R_j}{\sqrt{d_{\mathrm{head}} + d_R}}\right)\mathbf v^C_{j,i},\qquad \mathbf u_t = W^O[\mathbf o_{t,1};\dots;\mathbf o_{t,a}].
$$ What is cached per token and layer is $\mathbf c_t$ and $\mathbf k^R_t$: $d_c + d_R = 576$ values for DeepSeek-V2 and V3.

### Absorption

Read naively, the equations rebuild $\mathbf k^C_{j,i}$ and $\mathbf v^C_{j,i}$ for every cached token at every step. The DeepSeek-V2 authors note that because matrix multiplication is associative, $W^{UK}$ can be absorbed into $W^{UQ}$ and $W^{UV}$ into $W^O$, so keys and values need not be computed for each query [DeepSeek-AI et al. 2024a, Appendix C Full Formulas of MLA]. For the score, $$
\mathbf q^{C\top}_{t,i}\,\mathbf k^C_{j,i} = \mathbf q^{C\top}_{t,i}W^{UK}_i\,\mathbf c_j = \big(W^{UK\top}_i\mathbf q^C_{t,i}\big)^{\!\top}\mathbf c_j ,
$$ so the step computes $\tilde{\mathbf q}_{t,i} = W^{UK\top}_i\mathbf q^C_{t,i} \in \mathbb R^{d_c}$ once and takes dot products with the cached latents directly. For the output, $\sum_j p_{j}\,W^{UV}_i\mathbf c_j = W^{UV}_i\sum_j p_j\mathbf c_j$: the attention-weighted sum is taken over latents, and $W^{UV}_i$ (or its product with the head’s block of $W^O$) is applied once. Each head then attends over the same cached vectors $[\mathbf c_j;\mathbf k^R_j]$ of dimension 576 with values of dimension 512, which is multi-query attention with an unusually wide head. DeepSeek-V3.2 calls this the MQA mode of MLA, in which each latent vector is shared across all query heads of the query token [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 2.1 DeepSeek Sparse Attention, ‘Instantiate DSA Under MLA’].

**Worked numbers (DeepSeek-V3, one layer, one query token).** Rebuilding the keys and values of one cached token costs $2 \times 128 \times 128 \times 512$ FLOPs for the keys and as many for the values, $3.36 \times 10^{7}$ in all. Absorbed, the same token costs $128 \times (2 \times 576 + 2 \times 512) = 278{,}528$ FLOPs, about 120 times less, and the absorption itself costs about $1.7 \times 10^{7}$ FLOPs for the query side and as much for the output side, once per step rather than once per cached token. At $s = 131{,}072$ the step costs about $4.4 \times 10^{12}$ FLOPs naive and $3.7 \times 10^{10}$ absorbed (Figure 2). An uncompressed MHA cache of the same shape needs $8.6 \times 10^{9}$ FLOPs, fewer than absorbed MLA, but reads 57 times more bytes. Latent compression trades bytes for FLOPs relative to MHA. Absorption keeps the FLOPs of that trade low, at a level that puts decode near the ridge (§1).

The absorbed form is not always the cheaper one. In prefill queries and keys are equally many, so absorbing per query saves nothing, and the absorbed dot products run over 576 and 512 dimensions instead of 192 and 128, about 3.4 times the arithmetic per query–key pair (ours), so materialising keys and values once can be cheaper. DeepSeek-V3.2 reports that for short-sequence prefilling it implements a masked MHA mode to simulate DSA, which is more efficient for short contexts [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 2.3 Inference Costs].

### RoPE and absorption

RoPE (3.1) rotates each query and key by an angle that depends on its position. The DeepSeek-V2 authors explain the consequence: RoPE is incompatible with low-rank KV compression; if keys are rotated, a position-dependent rotation for the current token lies between $W^Q$ and $W^{UK}$, matrix multiplication does not commute, and the keys of all prefix tokens must be recomputed during inference [DeepSeek-AI et al. 2024a, Section 2.1 Multi-Head Latent Attention: Boosting Inference Efficiency, ‘2.1.3 Decoupled…]. In symbols, with rotation $R_t$ for the query and $R_j$ for the key, the score is $\mathbf q^\top R_t^\top R_j W^{UK}\mathbf c_j = \mathbf q^\top R_{j-t} W^{UK}\mathbf c_j$, and the matrix between $\mathbf q$ and $\mathbf c_j$ changes with $j$: there is no single matrix to fold into the query. The second panel of Figure 2 checks this numerically on small random matrices.

The fix is to use additional multi-head queries $\mathbf q^R_{t,i}$ and a shared key $\mathbf k^R_t$, both of dimension $d_h^R$, to carry RoPE [DeepSeek-AI et al. 2024a, Section 2.1 Multi-Head Latent Attention: Boosting Inference Efficiency, ‘2.1.3 Decoupled…]. Only this part is rotated. The latent part is not, so absorption still applies to it. The rotary key is cached too, which is where $d_R = 64$ of the 576 entries come from.

**Figure 2.** FLOPs of one DeepSeek-V3 attention layer in one decode step against context length $s$ (log–log), computed from the shapes: MLA with keys and values rebuilt from the cached latents at every step (magenta), MLA absorbed (teal), and multi-head attention reading an uncompressed cache of the same shape (slate). At the caption state ($s = 131{,}072$) the rebuilt form costs 4.41 TFLOP, the absorbed form 36.5 GFLOP (121 times less) and the uncompressed cache 8.59 GFLOP. Below the plot, a numeric check on random matrices ($d_{\mathrm{head}} = 8$, $d_c = 4$, 16 cached tokens): without rotation, scores computed by rebuilding keys and by absorption agree to rounding error ($5 \times 10^{-16}$ relative). With RoPE applied to the rebuilt keys, the absorbed scores miss by 173% of the largest score. *Try:* move $s$ and see that the gap between the rebuilt and absorbed lines is nearly constant on the log scale (108 times at 1,024 tokens and 121 times at 131,072, so the per-step absorption cost matters only at short context). Switch RoPE on. Softmax, projections of the new token and weight reads are not counted.

#### Consequences for training and for later models (research level)

Because the per-head keys exist only implicitly, normalising them would need an extra cached norm per head and token, or recomputation: Kimi K2’s authors write that QK-Norm is not applicable to MLA because its key matrices are not fully materialized during inference [Kimi Team 2025 (Kimi K2), Section 2.1 MuonClip: Stable Training with Weight Clipping, ‘Training instability when sc…]. Their alternative, QK-Clip, rescales query and key weights per head when attention logits grow too large (3.1 and 3.3 treat logit growth and the optimiser). For MLA it can only touch per-head parts: $\mathbf q^C$ and $\mathbf k^C$ are each scaled by $\sqrt{\gamma_h}$ and $\mathbf q^R$ by $\gamma_h$, while the shared rotary key $\mathbf k^R$ is left untouched to avoid effects across heads [Kimi Team 2025 (Kimi K2), Section 2.1 MuonClip: Stable Training with Weight Clipping, ‘Taming Muon with QK-Clip’]. (K2’s $\gamma_h$ is a per-head clipping factor, unrelated to this lecture’s decay gate $\gamma_t$.)

Kimi Linear takes the other way out: it uses no position encoding (NoPE) in its MLA layers, which lets them convert to pure multi-query attention during inference [Team et al. 2025b, Section 4 The Kimi Linear Model Architecture, ‘No Position Encoding (NoPE) for MLA Layers’]. Position information is left to the recurrent layers of that hybrid (§4, §6). The trade is that the MLA layers have no positional signal of their own. 3.1 discusses NoPE as a positional design.

## 3. Trainable sparse attention: NSA, MoBA and DSA

**In short.** Most of the attention a token pays goes to a small share of earlier tokens. Sparse attention reads only those, chosen per query by a cheap scoring step. Older sparse methods chose by fixed rules or added sparsity after training, and gained less than expected. The recent designs learn which tokens to pick during training and pick contiguous blocks, or pick per token in a form every head can share, so that a GPU can read what was picked quickly. DeepSeek-V3.2 uses one such design, keeps the full cache but reads about 2,000 tokens of it per step plus a short index entry for every token. At long context those index entries are most of what it reads. DeepSeek reports no substantial loss in quality.

### Limits of earlier sparse attention

The NSA authors, working with grouped-query attention, list the reasons. Decoding and prefill have different bottlenecks: decoding is memory bound because each step loads the entire key-value cache, while training and prefill are compute bound [Yuan et al. 2025a, Section 3.1 Background]. Methods that sparsify only one phase fail to accelerate all stages, since at least one phase keeps costs comparable to full attention [Yuan et al. 2025a, Section 2.1 The Illusion of Efficient Inference]. Methods that let each head choose its own tokens conflict with shared caches: with GQA, the KV-cache memory access corresponds to the union of the selections of all query heads in a group [Yuan et al. 2025a, Section 2.1 The Illusion of Efficient Inference], so the bytes read barely fall. Sparsity imposed after training loses accuracy: the top 20% of attention covers only 70% of the attention scores [Yuan et al. 2025a, Section 2.2 The Myth of Trainable Sparsity]. And selection by clustering or hashing is not differentiable: such non-trainable components prevent gradient flow through token selection [Yuan et al. 2025a, Section 2.2 The Myth of Trainable Sparsity].

### Native Sparse Attention

NSA replaces each query’s view of the full cache by three smaller views and mixes their outputs: three mappings (compression, selection and a sliding window) combined with gate scores in $[0,1]$ from an MLP with a sigmoid [Yuan et al. 2025a, Section 3.2 Overall Framework]. In this lecture’s notation:

- **Compression.** Blocks of $\ell_{\text{cmp}}$ consecutive keys, taken every $\Delta_{\text{cmp}}$ tokens, are each mapped to one key by a learnable MLP with intra-block position encoding [Yuan et al. 2025a, Section 3.3 Algorithm Design, ‘3.3.1 Token Compression’]. The query attends to about $s/\Delta_{\text{cmp}}$ compressed keys.
- **Selection.** The cache is cut into blocks of $\ell_{\text{slc}}$ tokens, and the query attends in full to the $n_{\text{slc}}$ blocks with the highest importance. Blocks, not single tokens, because GPUs read contiguous blocks much faster than random indices, and blockwise computation uses tensor cores [Yuan et al. 2025a, Section 3.3 Algorithm Design, ‘3.3.2 Token Selection’]. The importance scores come almost free: the attention scores of the compressed tokens are reused to score the selection blocks [Yuan et al. 2025a, Section 3.3 Algorithm Design, ‘3.3.2 Token Selection’]. With GQA, selection must be consistent across the heads of a group to minimise KV-cache loading during decoding [Yuan et al. 2025a, Section 3.3 Algorithm Design, ‘3.3.2 Token Selection’].
- **Sliding window.** The last $w$ tokens, in full. A separate branch, because it lets the other branches learn their own features without being shortcut by local patterns [Yuan et al. 2025a, Section 3.3 Algorithm Design, ‘3.3.3 Sliding Window’].

The paper states the decode cost directly: each step loads at most $\lfloor (s-l)/d\rfloor$ compression tokens, $nl'$ selected tokens and $w$ neighbours [Yuan et al. 2025a, Section 5.2 Decoding Speed], which in our symbols is about $s/\Delta_{\text{cmp}} + n_{\text{slc}}\ell_{\text{slc}} + w$ tokens. With the experimental setting ($\ell_{\text{cmp}} = 32$, $\Delta_{\text{cmp}} = 16$, $\ell_{\text{slc}} = 64$, $n_{\text{slc}} = 16$, $w = 512$) this is $s/16 + 1{,}024 + 512$: 2,048 tokens at $s = 8{,}192$ and 5,632 at $s = 65{,}536$, matching the paper’s table. The training kernel, written in Triton, loads all query heads of a GQA group at one position, which share the same sparse KV blocks, into SRAM [Yuan et al. 2025a, Section 3.4 Kernel Design].

### MoBA

MoBA is a simpler block-sparse design that applies the principles of mixture of experts to attention [Lu et al. 2025, Abstract]: the cache is split into blocks and each block is scored by the inner product of the query with the mean of the block’s keys [Lu et al. 2025, Section 2.2 MoBA Architecture]. The query attends to the top-scoring blocks (Lu et al. 2025). MoBA keeps the same parameters as full attention [Lu et al. 2025, Section 2.2 MoBA Architecture], so a layer can switch between the two, and the authors report a speed-up of up to 6.5× when prefilling 1M tokens [Lu et al. 2025, Section 3.4 Efficiency and Scalability], timed for the attention layer alone in 8B Llama models trained to 1M context [Lu et al. 2025, Section 3.4 Efficiency and Scalability] and that MoBA is deployed for Kimi’s long-context requests [Lu et al. 2025, Abstract].

### DeepSeek Sparse Attention

DeepSeek-V3.2 is DeepSeek-V3.1-Terminus with one change: the only architectural modification is DSA, introduced through continued training [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 2.1 DeepSeek Sparse Attention]. DSA selects single tokens, not blocks, with a separate small scorer, the *lightning indexer*. For query token $t$ and earlier token $j$, the index score is $$
\sigma_{t,j} = \sum_{i=1}^{n_I} w^I_{t,i}\,\operatorname{ReLU}\!\big(\mathbf q^{I\top}_{t,i}\,\mathbf k^I_j\big),
$$ with $n_I$ indexer heads of dimension $d_I$, per-head weights $w^I_{t,i}$ computed from the query token, and one indexer key $\mathbf k^I_j$ per token (the paper writes the score $I_{t,s}$, with $s$ indexing tokens). ReLU is chosen for throughput, and with few heads and FP8 arithmetic the indexer is cheap [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 2.1 DeepSeek Sparse Attention, ‘Prototype of DSA’]. Only the key-value entries with the top-$k$ index scores are retrieved [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 2.1 DeepSeek Sparse Attention, ‘Prototype of DSA’] for attention, and attention runs in MLA’s MQA mode (§2), so each selected latent is read once for all 128 heads.

**Training.** DSA is trained in two stages from the dense checkpoint. In a dense warm-up, all model parameters except the indexer are frozen, and the indexer is trained to match the main attention summed over heads and L1-normalised [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 2.1 DeepSeek Sparse Attention, ‘Dense Warm-up Stage’], with a KL-divergence loss, for 1,000 steps of 16 sequences of 128K tokens, 2.1B tokens [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 2.1 DeepSeek Sparse Attention, ‘Dense Warm-up Stage’]. In the sparse stage, the model selects 2,048 key-value tokens per query and trains model and indexer for 15,000 steps of 480 sequences of 128K tokens, 943.7B tokens [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 2.1 DeepSeek Sparse Attention, ‘Sparse Training Stage’], and the indexer input is detached, so the indexer learns only from its KL loss and the model only from the language-modelling loss [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 2.1 DeepSeek Sparse Attention, ‘Sparse Training Stage’]. Selection is therefore never differentiated through: the indexer is a learned predictor of where dense attention would look, distilled (distillation) from the model it serves.

**Cost.** The paper states that DSA reduces core attention from $O(L^2)$ to $O(Lk)$, while the indexer remains $O(L^2)$ but needs much less computation than MLA [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 2.3 Inference Costs] ($L$ here is the sequence length and $k$ the number selected, our $s$ and $n_{\text{sel}}$). For decoding the question is bytes. The indexer keys are a second cache: in a DeepSeek-V3.2 FP8 implementation each indexer key takes 132 bytes, 128 FP8 values and one FP32 scale [Wang et al. 2026e, B.1 Cache Storage and Fixed Parameters], 8,052 bytes per token over 61 layers [Wang et al. 2026e, B.1 Cache Storage and Fixed Parameters]. Every step reads the indexer keys of all $s$ tokens and the latents of $n_{\text{sel}}$ of them. For prefill, take 64 indexer heads [Wang et al. 2026e, Table 5] of dimension 128 (the key’s 128 values). Scoring one query–key pair then costs $2 \times 64 \times 128 = 16{,}384$ FLOPs, in FP8, against $128 \times (2 \times 192 + 2 \times 128) = 81{,}920$ for MLA’s attention core in its multi-head form, about one fifth (ours, ignoring the weights $w^I$ and the ReLU).

**Running example.** Per layer at $s = 131{,}072$, writing $\kappa_I = 132$ bytes for the indexer key and 1,152 bytes for a latent entry: dense MLA reads $131{,}072 \times 1{,}152 \approx 151$ MB. DSA reads $131{,}072 \times 132 \approx 17.3$ MB of indexer keys plus $2{,}048 \times 1{,}152 \approx 2.4$ MB of latents, about 19.7 MB, 7.7 times less. The indexer keys are almost nine tenths of what DSA reads. DSA reads less than dense MLA once $s\,\kappa_I + n_{\text{sel}} \times 1{,}152 < s \times 1{,}152$, beyond $s \approx 2{,}313$ tokens. (Our arithmetic, from the byte sizes above, and the memory held grows by $132/1{,}152 \approx 11\%$, since DSA keeps the full latent cache. The comparison sets an FP8 indexer key against BF16 latents; with FP8 latents of 576 to 656 bytes the ratio would fall to about 4 to 4.6 times, ours.)

**Figure 3.** Bytes read by one attention layer in one decode step against context length (log–log), for designs with DeepSeek-V3’s MLA entry of 1,152 bytes: dense MLA (slate), an uncompressed MHA cache of the same shape, DSA (132-byte indexer key per cached token plus 2,048 selected entries), NSA’s selection rule ($s/16 + 1{,}024 + 512$ tokens, where black squares are the token counts of NSA’s own table times 1,152 bytes), a 4,096-token sliding window, and a 3:1 hybrid averaged over its layers (§6). At the caption state ($s = 131{,}072$) dense MLA reads 151 MB and DSA 20 MB, 7.68 times less. DSA reads less than dense MLA beyond about 2,313 tokens. *Try:* highlight the hybrid: it starts above dense MLA (its fixed states outweigh a short cache), crosses it near 1,800 tokens and approaches a factor of 4 below it. DSA and NSA also keep growing linearly at long context (indexer keys, compressed tokens), approaching 8.7 and 16 times below dense MLA (7.7 and 13.5 at the caption state). Only the sliding window is flat. NSA’s rule is applied to an MLA-sized entry, which NSA itself did not use (it was trained with GQA). The hybrid’s recurrent state size (32 heads of $128 \times 128$ FP32 values, 2.1 MB per layer) is our assumption, and the states are counted as read only (writing them back would add as much again). Weights and the query’s own computation are not counted.

#### Evidence for sparse attention (research level)

NSA was tested on a 27B-parameter GQA and mixture-of-experts backbone with 3B active parameters [Yuan et al. 2025a, Section 4.1 Pretraining Setup], pretrained on 270B tokens of 8K-length text [Yuan et al. 2025a, Section 4.1 Pretraining Setup] and then extended to 32K, against full attention trained the same way. Its results are the authors’ own, against their own baseline, at one scale:

| Claim (NSA) | Setting | Result |
|:---|:---|:---|
| general benchmarks | 9 benchmarks, average | 0.456 vs 0.443 for full attention [Yuan et al. 2025a, Table 1]; better on 7 of 9 metrics [Yuan et al. 2025a, Section 4.3 Performance Comparison] |
| needle retrieval | 64K context | perfect retrieval at all positions [Yuan et al. 2025a, Section 4.3 Performance Comparison] |
| LongBench | average | 0.469, +0.032 over full attention [Yuan et al. 2025a, Section 4.3 Performance Comparison] |
| reasoning after SFT | AIME 24, 8K / 16K generation limit | 0.121 / 0.146 vs 0.046 / 0.092 [Yuan et al. 2025a, Table 3] |
| training kernel speed | 64K, 8×A100, vs Triton FlashAttention-2 | up to 9.0× forward and 6.0× backward [Yuan et al. 2025a, Section 5.1 Training Speed] |
| decoding speed | 8K to 64K | expected, not measured: 4× to 11.6×, assumed linear in memory access [Yuan et al. 2025a, Table 4] |

The decoding row is a calculation from token counts, the same arithmetic as Figure 3, not a timed kernel.

DeepSeek-V3.2’s evidence is a comparison with V3.1-Terminus, the same model before continued training: no substantial performance degradation on short- and long-context tasks [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 2.2 Parity Evaluation, ‘Standard Benchmark’], and on one long-context reasoning benchmark, AA-LCR, four points higher in reasoning mode [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 2.2 Parity Evaluation, ‘Long Context Eval’]. The token-cost figures in the paper are estimated from the deployed service on H800 GPUs at 2 USD per GPU hour [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 2.3 Inference Costs]. The paper gives no numeric table for this comparison with V3.1-Terminus (its benchmark table compares the final DeepSeek-V3.2 with other developers’ models). §11 lists figures that circulate for it without a source.

#### Indexer caches and compressed sparse attention (research level)

The indexer’s cache and its $O(s^2)$ prefill are the next targets. LatentIndex observes that the indexer scans the full prefix at each layer, keeping quadratic prefill cost and a separate key cache [Wang et al. 2026e, Section 1 Introduction], and shares indexer state across groups of layers: with four-layer sharing it reduces logical indexer-cache storage by 61.1% on DeepSeek-V3.2 while keeping RULER and LongBench close to native DSA [Wang et al. 2026e, Abstract]. The per-token figure behind the percentage is 8,052 bytes for DSA against 3,132 for groups of four [Wang et al. 2026e, B.1 Cache Storage and Fixed Parameters], and $1 - 3{,}132/8{,}052 = 61.1\%$.

DeepSeek-V4 combines compression with selection. Compressed Sparse Attention (CSA) compresses the KV cache along the sequence and then applies DSA, while Heavily Compressed Attention (HCA) compresses more aggressively and keeps dense attention [DeepSeek-AI et al. 2026, Section 1 Introduction]. In both, core attention is MQA-style, each compressed entry serving as key and value [DeepSeek-AI et al. 2026, Section 2.3 Hybrid Attention with CSA and HCA, ‘Shared Key-Value MQA’]. For V4-Pro, CSA compresses 4 tokens into one and selects 1,024 entries, with 64 indexer heads of dimension 128, and HCA compresses 128 tokens into one [DeepSeek-AI et al. 2026, Section 4.2 Pre-Training Setups, ‘DeepSeek-V4-Pro’]. The reported result, against the previous generation at one context length: at 1M tokens V4-Pro needs 27% of V3.2’s single-token inference FLOPs and 10% of its KV cache [DeepSeek-AI et al. 2026, Abstract]. For this lecture, DeepSeek-V4 shows that sequence compression (NSA’s first branch) and token selection (DSA) have been combined in a production model.

## 4. Linear attention, decay, and the delta rule

**In short.** A recurrent layer keeps a fixed-size memory instead of a growing cache: a table that each token writes into and each query reads from. The simplest version only ever adds to the table, so old entries are never removed and new ones pile on top of them. Two repairs have been combined in recent designs. A forgetting gate shrinks the whole table a little at each step, which clears out old material but clears everything equally. The delta rule first reads what the table currently says for the new token’s key and replaces that answer with the new value, so it overwrites one entry without disturbing entries stored under keys at right angles to it. Even so, a table of fixed size can hold only so many separate entries. Past that point, what it returns for one key is mixed with others.

### Linear attention as a memory

Remove the softmax from attention and it becomes a recurrence. Gated DeltaNet’s authors write the linear transformer, without normalisation and query or key activations, as a linear recurrence [Yang et al. 2024a, Section 2.1 Mamba2: Linear Attention with decay]: $$
\mathbf S_t = \mathbf S_{t-1} + \mathbf v_t\mathbf k_t^\top, \qquad \mathbf o_t = \mathbf S_t\mathbf q_t, \qquad \mathbf S_t \in \mathbb R^{d_v\times d_k}.
$$ This is the outer-product memory of the background section. Its size, $d_v d_k$ per head, does not depend on $s$: decode reads the state, not a cache, and the cost per token is constant. Its limit is capacity: the number of orthogonal key–value pairs it can store is bounded by the dimension, and once the sequence is longer than that, memory collisions are inevitable and exact retrieval suffers [Yang et al. 2024a, Section 1 Introduction]. In practice plain linear attention underperforms transformers in language modelling by a large margin, and a decay term is commonly added to forget history [Yang et al. 2024a, Section 2.1 Mamba2: Linear Attention with decay].

### Update rules in a shared form

The designs below all fit one update, written in Gated DeltaNet’s convention: $$
\mathbf S_t = \mathbf S_{t-1}\,\mathbf A_t + \zeta_t\,\mathbf v_t\mathbf k_t^\top, \qquad \mathbf o_t = \mathbf S_t\mathbf q_t,
$$ where the transition $\mathbf A_t$ acts on the old state and $\zeta_t$ scales the new write.

| Design | $\mathbf A_t$ | $\zeta_t$ | What the old state undergoes |
|:---|:---|:---|:---|
| Linear attention | $\mathbf I$ | 1 | nothing: writes accumulate |
| Mamba-2 (as written by Gated DeltaNet) | $\gamma_t\mathbf I$ | 1 | every entry shrinks by the same factor |
| DeltaNet | $\mathbf I - \zeta_t\mathbf k_t\mathbf k_t^\top$ | in $(0,1)$ | the value stored under $\mathbf k_t$ is partly removed |
| Gated DeltaNet (GDN) | $\gamma_t(\mathbf I - \zeta_t\mathbf k_t\mathbf k_t^\top)$ | in $(0,1)$ | both |
| Kimi Delta Attention (KDA) | $\mathrm{Diag}(\boldsymbol\gamma_t)(\mathbf I - \zeta_t\mathbf k_t\mathbf k_t^\top)$ | in $(0,1)$ | both, with one decay rate per key channel |

The gates $\gamma_t$ and $\zeta_t$ are computed from the current token. The papers write them $\alpha_t$ and $\beta_t$. The KDA row is our transposition: the Kimi Linear paper stores the state as $d_k \times d_v$ and writes $\mathbf S_t = (\mathbf I - \beta_t\mathbf k_t\mathbf k_t^\top)\mathrm{Diag}(\boldsymbol\alpha_t)\mathbf S_{t-1} + \beta_t\mathbf k_t\mathbf v_t^\top$, a gated linear attention that refines GDN’s scalar decay with a fine-grained diagonal gate [Team et al. 2025b, Section 3 Kimi Delta Attention: Improving Delta Rule with Fine-grained Gating], and transposing it gives the row above.

**Decay.** Mamba-2 can be written with a data-dependent scalar decay $\alpha_t \in (0,1)$ [Yang et al. 2024a, Section 2.1 Mamba2: Linear Attention with decay], our $\gamma_t$. Decay frees capacity, but bluntly: to forget one key–value association, all associations are forgotten equally [Yang et al. 2024a, Section 1 Introduction].

**The delta rule.** DeltaNet erases the value associated with the current key and writes a new value, a mix of the current input value and the old value set by the writing strength $\beta_t \in (0,1)$ [Yang et al. 2024a, Section 2.2 Delta Networks: Linear Attention with Delta Rule]. Its transition is a generalised Householder matrix $(\mathbf I - \beta_t\mathbf k_t\mathbf k_t^\top)$ [Yang et al. 2024a, Section 2.2 Delta Networks: Linear Attention with Delta Rule]. To see the replacement, take a unit key and $\zeta_t = 1$: $\mathbf S_t\mathbf k_t = \mathbf S_{t-1}(\mathbf k_t - \mathbf k_t) + \mathbf v_t = \mathbf v_t$. The old value under $\mathbf k_t$ is gone, and for any key orthogonal to $\mathbf k_t$ the state returns what it returned before. The weakness is the converse of decay’s: it changes one key–value pair at a time, so it cannot rapidly clear outdated information [Yang et al. 2024a, Section 1 Introduction].

**Gated delta and channel-wise gates.** The gated delta rule combines the decay gate with the delta update [Yang et al. 2024a, Section 3.1 Formulation: Gated Delta Rule], and it can clear memory by setting $\alpha_t \to 0$ and update selectively by setting $\alpha_t \to 1$, the pure delta rule [Yang et al. 2024a, Section 1 Introduction]. KDA replaces the scalar gate by a vector: where GDN, like Mamba2, uses a head-wise forget gate, KDA gives each feature dimension its own forgetting rate [Team et al. 2025b, Section 1 Introduction].

**The delta rule as learning.** With loss $\tfrac12\|\mathbf S\mathbf k_t - \mathbf v_t\|^2$, the gradient with respect to $\mathbf S$ is $(\mathbf S\mathbf k_t - \mathbf v_t)\mathbf k_t^\top$, and one gradient step of size $\zeta_t$ gives $\mathbf S_{t-1} - \zeta_t(\mathbf S_{t-1}\mathbf k_t - \mathbf v_t)\mathbf k_t^\top = \mathbf S_{t-1}(\mathbf I - \zeta_t\mathbf k_t\mathbf k_t^\top) + \zeta_t\mathbf v_t\mathbf k_t^\top$, the DeltaNet update. Gated DeltaNet’s authors read it this way: $\beta_t$ is an adaptive learning rate, and the gate $\alpha_t$ acts as adaptive weight decay in the SGD update [Yang et al. 2024a, Section 3.1 Formulation: Gated Delta Rule]. The state is a small linear model trained online, one token at a time, to map keys to values. Figure 4 runs the first four rules of the table side by side on a small memory: rewriting a key, linear attention adds the new value to the old one, the delta rule replaces it, decay loses old keys gradually, and once there are more keys than dimensions, every rule starts to mix them.

**Figure 4.** An associative memory with $d_k = d_v = 8$, written token by token with each of four update rules in the form $\mathbf S_t = \mathbf S_{t-1}\mathbf A_t + \zeta_t\mathbf v_t\mathbf k_t^\top$, computed exactly in the page. The stream writes 8 orthogonal unit keys with random unit values (steps 1–8), then writes new values under the first four keys (steps 9–12), then four further random keys (steps 13–16), more keys than dimensions. The curve is the mean recall error $\|\mathbf S\mathbf k_i - \mathbf v_i\|/\|\mathbf v_i\|$ over the keys written so far, each against its latest value. At the caption state (gated delta, $\gamma = 0.9$, $\zeta = 1$) the error is 0.29 after step 8, 0.29 after the rewrites and 0.73 at the end. Linear attention reaches 0.50 after the rewrites (the old and new values add) and the delta rule stays at 0.00 until the keys run out (0.69 at the end). *Try:* set $\gamma = 1$ and see gated delta coincide with the delta rule. Lower $\zeta$ and watch rewrites become partial. With one fixed random seed, the numbers illustrate the mechanism, not the behaviour of trained models.

#### Selective state spaces: Mamba and Mamba-2 (research level)

The Mamba line reached the same family from state space models. Mamba’s step was to let the state space parameters depend on the input, so that the model can selectively propagate or forget information along the sequence [Gu and Dao 2023, Abstract], with 5× higher inference throughput than transformers and linear scaling in sequence length [Gu and Dao 2023, Abstract] as its authors measured it on an A100 80GB PCIe GPU with a 2,048-token prompt, 128 generated tokens and batch sizes up to 128. Mamba-2 simplified the transition from diagonal to a scalar times the identity [Dao and Gu 2024, Section 2.4 Overview: Structured State Space Duality, ‘Recurrent (Linear) Form’], the $\gamma_t\mathbf I$ of the table, trading a little expressive power for algorithms that use matrix multiplication units [Dao and Gu 2024, Section 2.4 Overview: Structured State Space Duality, ‘Recurrent (Linear) Form’]. Gated DeltaNet’s authors call the equivalence between the parallel and recurrent forms the state space duality (SSD) [Yang et al. 2024a, Section 2.1 Mamba2: Linear Attention with decay].

Two further readings of the transition matrix matter for design. First, it carries position: Kimi Linear’s authors argue that GDN can be read as a multiplicative positional encoding with a learnable, data-dependent transition, relaxing RoPE’s orthogonality [Team et al. 2025b, Section 2.2 Linear Attention and the Gated Delta Rule, ‘Gated DeltaNet as Weight Decay’], which is why their attention layers can do without RoPE (§2). Second, its eigenvalues limit what the recurrence can track: setting $\beta_t \in (0,2)$ allows negative eigenvalues and state tracking [Yang et al. 2024a, Section 2.2 Delta Networks: Linear Attention with Delta Rule], a result the Gated DeltaNet authors credit to Grazzi et al. and Siems et al. Their block applies L2 normalisation to the queries and keys [Yang et al. 2024a, Section 3.4 Gated Delta Networks and Hybrid Models, ‘Token mixer block’], so for a unit key $\mathbf k_t$ the transition $\mathbf I - \zeta_t\mathbf k_t\mathbf k_t^\top$ has eigenvalue $1 - \zeta_t$ along $\mathbf k_t$ and 1 on the orthogonal complement (ours). The eigenvalue is negative only for $\zeta_t > 1$, which is why the $(0,2)$ range matters.

#### Nonlinear and test-time-trained memories (research level)

If the state is a linear model trained online, it can be replaced by a nonlinear one. Test-time training (TTT) layers make the hidden state a machine-learning model and the update rule a step of self-supervised learning [Sun et al. 2024b, Abstract]. At 125M to 1.3B parameters, TTT-Linear and TTT-MLP keep reducing perplexity with more context, while Mamba does not after 16K [Sun et al. 2024b, Abstract]. Titans pairs such a memory with attention: attention acts as short-term memory and the neural memory as long-term memory [Behrouz et al. 2024, Abstract]. End-to-end TTT is not a recurrent layer: it uses a standard Transformer with sliding-window attention [Tandon et al. 2025, Abstract] whose weights keep learning from the context at test time, and reports that for 3B models trained on 164B tokens it scales with context like full attention, unlike Mamba 2 and Gated DeltaNet, and with constant latency is 2.7× faster than full attention at 128K [Tandon et al. 2025, Abstract].

Several 2025–2026 variants change the delta rule itself. They were read in abstract and introduction only, and their claims are the authors’ own at small scale. Residual Linear Attention keeps an auxiliary state that accumulates residual errors to correct the base prediction [Lai et al. 2025, Abstract]. Integral DeltaNet keeps a fast delta state and an integral state holding a weighted history of it [Oh et al. 2026, Abstract]. The Kronecker delta rule modifies memory along a single direction in matrix space, reducing interference with stored associations [Hartl et al. 2026, Section 1 Introduction]. Toaster has lower loss than KDA at five sizes from 0.2B to 1.6B non-embedding parameters, at matched backbones and token budgets [Li et al. 2026d, Abstract].

## 5. Training recurrences on tensor cores

**In short.** A recurrence processes tokens one after another, which suits generation but not training, where a GPU’s fast units want large blocks of work. The fix is to cut the sequence into chunks of a few dozen tokens: inside a chunk, the work is done as ordinary attention with small matrices. Between chunks, only the memory table is passed along. For the delta rule this needs an extra algebraic trick, because each step’s update depends on the table left by the previous one. With it, these layers train at speeds comparable to FlashAttention-2 and need fewer operations than attention once sequences pass a few hundred tokens.

### The chunkwise form

Run token by token, the recurrence of §4 is a sequence of small matrix–vector products, which leaves tensor cores idle (1.2 §1). Gated DeltaNet’s authors describe the standard alternative: the chunkwise parallel form splits the sequence into chunks of size $C$ and computes each chunk’s outputs from the final state of the previous chunk and the queries, keys and values of the current chunk [Yang et al. 2024a, Section 2.1 Mamba2: Linear Attention with decay, ‘Chunkwise training’]. For linear attention, stack the $\ell_{\text{ch}}$ queries, keys and values of chunk $[i]$ as rows of $\mathbf Q_{[i]}, \mathbf K_{[i]} \in \mathbb R^{\ell_{\text{ch}}\times d_k}$ and $\mathbf V_{[i]} \in \mathbb R^{\ell_{\text{ch}}\times d_v}$, and let $\mathbf M$ be the $\ell_{\text{ch}}\times\ell_{\text{ch}}$ lower-triangular mask of ones. Then $$
\mathbf S_{[i+1]} = \mathbf S_{[i]} + \mathbf V_{[i]}^\top\mathbf K_{[i]}, \qquad
\mathbf O_{[i]} = \mathbf Q_{[i]}\mathbf S_{[i]}^\top + \big(\mathbf Q_{[i]}\mathbf K_{[i]}^\top \odot \mathbf M\big)\mathbf V_{[i]} .
$$ The first term of the output reads everything before the chunk from the state. The second is causal attention without softmax inside the chunk. Both are matrix products of size $\ell_{\text{ch}}$ by $d$, and being rich in matrix multiplications, they suit tensor-core hardware [Yang et al. 2024a, Section 2.1 Mamba2: Linear Attention with decay, ‘Chunkwise training’]. Decay adds cumulative products of the gates inside the chunk, which scale rows and columns of the masked matrix.

### The delta rule in chunks

The delta rule is harder, because the transition $\mathbf I - \zeta_t\mathbf k_t\mathbf k_t^\top$ depends on the token, and a chunk’s effect on the state is a product of $\ell_{\text{ch}}$ such matrices. The authors use a classical result from numerical linear algebra: the cumulative products of generalised Householder matrices can be kept in the WY representation [Yang et al. 2024a, Section 2.2 Delta Networks: Linear Attention with Delta Rule, ‘Chunkwise parallel form’], which writes a product of $\ell_{\text{ch}}$ such matrices as $\mathbf I - \mathbf W\mathbf Y^\top$ with two $\ell_{\text{ch}}$-column factors, so that applying it is two matrix products. The factors are computed with one small triangular solve per chunk (the UT transform). Substituting back gives a chunkwise algorithm for DeltaNet built on matrix multiplications [Yang et al. 2024a, Section 2.2 Delta Networks: Linear Attention with Delta Rule, ‘Chunkwise parallel form’]. Gated DeltaNet adds the decay to the same algorithm, and it runs at essentially DeltaNet’s throughput, and both are slightly slower than Mamba2 (by 2–3K tokens per second, as the paper states it) because of their richer transitions [Yang et al. 2024a, Section 4 Experiments, ‘Throughput Comparison’]. For Mamba-2 itself, whose transition is a scalar, SSD is 2–8× faster than Mamba’s fused scan at state expansion 64 and faster than FlashAttention-2 from 2K tokens [Dao and Gu 2024, Figure 10].

### KDA’s constrained form

A per-channel gate makes the transition $\mathrm{Diag}(\boldsymbol\gamma_t)(\mathbf I - \zeta_t\mathbf k_t\mathbf k_t^\top)$, a diagonal-plus-low-rank (DPLR) matrix. General DPLR recurrences have two independent low-rank vectors, and suffer from high computational cost and poor parallelisability [Team et al. 2025b, Section 6.2 Relation to DPLR]. KDA is a constrained variant of DPLR [Team et al. 2025b, Section 6.2 Relation to DPLR] in which both vectors are tied to the key, and binding both to $\mathbf k$ cuts the second-level chunk matrix computations from four to two and removes three further matrix multiplications, improving operator efficiency by roughly 100% over DPLR [Team et al. 2025b, Section 3.2 Efficiency Analysis]. The per-channel gate has a numerical cost: fine-grained decay causes precision problems in the divisions of the intra-chunk computation [Team et al. 2025b, Section 3.2 Efficiency Analysis], which the paper handles inside the kernel (3.4 treats precision in kernels).

### FLOPs against attention

The Kimi Linear paper gives FLOP counts per head for a sequence of $T$ tokens (the paper’s symbol, our $s$) with head dimension $d$ and chunk length 64: $6Td^2 + 3TCd + TC^2$ for the KDA chunk kernel, and $2T^2d$ as the dominant term of full attention [Team et al. 2025b, Section 6.3 Complexity Analysis, ‘Training flops’]. With $d = 128$ and $\ell_{\text{ch}} = 64$, KDA costs $126{,}976\,T$ FLOPs per head and attention $256\,T^2$, so KDA needs fewer FLOPs beyond $T = 126{,}976/256 = 496$ tokens. At $T = 131{,}072$ the ratio is about 264. (Our arithmetic from the paper’s formulas, for the causal forward pass and the attention core only, with projections excluded from both. FLOPs are not time.)

The two phases use different kernels: prefill uses the FLOP-intensive chunk kernel and generation the recurrent kernel, with a fixed state of $d_k \times d_v$ per head ($d_k = d_v = 128$) regardless of sequence length [Team et al. 2025b, Section 6.3 Complexity Analysis, ‘Training flops’]. In decode, the recurrent kernel reads and writes the state once per token: about $7d^2$ to $9d^2$ FLOPs per head, depending on fusion ($9d^2$ for two state–vector products, two separate rank-one terms, and the decay, $7d^2$ with one retrieval and one combined rank-one update) against $8d^2$ bytes moved for an FP32 state, about one FLOP per byte (our estimate, 0.9 to 1.1). The intensity is as low as MHA’s, and, like a KV cache, the state is per sequence, so batching does not raise it. What changes is that the bytes do not grow with the context.

## 6. Hybrid stacks

**In short.** Pure recurrent models are cheap at long context but weak at finding one specific earlier fact. Hybrids keep a few full-attention layers, often one in four or one in eight, and make the rest recurrent or windowed. The full-attention layers still keep a growing cache, so memory falls by the share of layers replaced (three quarters for one in four), not to a constant. Several groups report that such hybrids match or beat full attention in their own comparisons. Whether that holds for the largest models is contested (§7).

### Ratios in use

Hybrids differ in what the cheap layers are and how many there are per full-attention layer, our $\rho$.

| Model | Cheap layer | $\rho$ (cheap : full) | Scale | Source |
|:---|:---|:---|:---|:---|
| MiniMax-01 | lightning (linear) attention | 7 : 1 (one softmax-attention block after every seven lightning blocks [MiniMax et al. 2025a, Section 1 Introduction]) | 456B total, 45.9B active [MiniMax et al. 2025a, Abstract] | (MiniMax et al. 2025a) |
| Jamba-1.5-Large | Mamba-1 | 7 : 1 [Team et al. 2024, Section 2 Model Architecture] | 398B total, 94B active | (Team et al. 2024) |
| Nemotron-H | Mamba-2 | about 5 to 6 : 1 among mixer layers, 24 Mamba-2 to 4 attention in the 8B model and 54 to 10 in the 56B, the rest being feed-forward layers (about 8% attention: 4 of 52 layers (8B), 10 of 118 (56B) [NVIDIA et al. 2025a, Section 2.1 Model Architecture]) | 8B and 56B | (NVIDIA et al. 2025a) |
| Olmo 3 | sliding window, 4,096 tokens | 3 : 1 (windows in three of every four layers, the last layer full [Olmo Team 2025 (Olmo 3), Section 3.2 Modeling and Architecture, ‘Architecture’]) | not stated here | (Olmo Team 2025 (Olmo 3)) |
| Gated DeltaNet-H1 / H2 | GDN with sliding window / Mamba2, GDN and sliding window | not stated as a ratio | 1.3B | (Yang et al. 2024a) |
| Kimi Linear | KDA | 3 : 1 [Team et al. 2025b, Section 1 Introduction] | 48B total, 3B active [Team et al. 2025b, Abstract] | (Team et al. 2025b) |

MiniMax-01 has 80 layers, 64 heads of dimension 128 [MiniMax et al. 2025a, Section 2 Model Architecture]. Jamba’s authors found that in a hybrid, Mamba-1 with attention worked better than Mamba-2 with attention [Team et al. 2024, Section 2 Model Architecture]. Gated DeltaNet’s hybrids were motivated by the same weakness as the others: linear transformers struggle with local shifts and comparisons, and their fixed state size makes retrieval hard [Yang et al. 2024a, Section 3.4 Gated Delta Networks and Hybrid Models, ‘Hybrid models’].

### Memory arithmetic

With $\rho$ cheap layers per full-attention layer, only a fraction $1/(\rho + 1)$ of the layers keeps a cache that grows with $s$. If the cheap layers’ state is small next to the cache, the cache shrinks by a factor $\rho + 1$: by 75% at 3:1, 87.5% at 7:1. Kimi Linear reports exactly the first number: the 3:1 hybrid reduces memory and KV-cache usage by up to 75% in long-sequence generation [Team et al. 2025b, Section 1 Introduction]. “Up to” is the long-context limit. The reduction is a constant factor, so the cache still grows linearly with context.

The states are not free. A recurrent layer with $a$ heads keeps $a\,d_k\,d_v$ numbers whatever the context. With an assumed 32 heads of $128 \times 128$ in FP32 (an assumption: Kimi Linear’s head count is not stated in the passages cited here), that is 2.1 MB per layer, the size of 1,820 tokens of a DeepSeek-V3 latent cache in the same layer. Below that context, a recurrent layer holds more than an MLA layer would. The state scales with the head count: with 128 heads it would be 8.4 MB per layer and the crossover about 7,300 tokens (ours). **Running example.** At $s = 131{,}072$, a 3:1 stack with MLA in its full layers reads per layer, on average, $(151\ \text{MB} + 3 \times 2.1\ \text{MB})/4 \approx 39$ MB per decode step: 3.8 times less than dense MLA, against 7.7 times for DSA (§3, Figure 3). (Our arithmetic, with the stated assumption, counting reads only. The states are also written back each step. Counting that, the figure is $(151 + 6 \times 2.1)/4 \approx 41$ MB, 3.7 times less than dense MLA.) The paper says I/O-bound decoding time approaches a maximum hybrid efficiency ratio of 3:1, which may be a label for the 3:1 layer mix, since on reads alone the limit would be 4×. The paper does not explain the figure, and the per-step costs it leaves out (weights, the recurrent layers’ computation) are one possible reason.

### Kimi Linear’s measurements

The Kimi Linear paper is the most complete published comparison of a hybrid against full attention trained the same way. Its ablation of the ratio compares variants of the first-scale scaling-law model, 16 heads and 16 layers, at the same FLOPs budget [Team et al. 2025b, Section 5.2 Ablation on Key Components of Kimi Linear]:

| Hybrid ratio (KDA : MLA) | 0 : 1 | 1 : 1 | 3 : 1 | 7 : 1 | 15 : 1 |
|:---|:---|:---|:---|:---|:---|
| Validation perplexity [Team et al. 2025b, Table 1] | 5.77 | 5.66 | 5.65 | 5.70 | 5.82 |

The paper’s Table 1 also gives training perplexities (9.45, 9.29, 9.23, 9.23 and 9.34 in the same order) (Team et al. 2025b). Its validation set is deliberately distributed differently from the training data. The authors note that 7:1 gave comparable training loss but significantly worse validation, while 1:1 kept validation loss at a higher inference cost [Team et al. 2025b, Section 5.2 Ablation on Key Components of Kimi Linear, ‘Hybrid ratio’] (5.70 against 5.65 validation perplexity, with no repeated runs reported in Table 1, and 5.82 at 15:1), and chose a layerwise mix over a headwise one for infrastructure simplicity and training stability [Team et al. 2025b, Section 4 The Kimi Linear Model Architecture, ‘Hybrid model architecture’]. All MLA layers use NoPE, leaving position and recency to the KDA layers [Team et al. 2025b, Section 4 The Kimi Linear Model Architecture, ‘No Position Encoding (NoPE) for MLA Layers’].

Speed against full MLA: prefill is comparable at short lengths, 2.3× faster at 512K and 2.9× at 1M; decoding at 1M is 6× faster [Team et al. 2025b, Section 5.6 Efficiency Comparison, ‘Prefilling & Decoding speed’]. The paper gives two further decoding figures: I/O-bound decoding time approaches the 3:1 efficiency ratio, a 2.3× speed-up at 1M tokens, and freeing cache memory for larger batches gives a theoretical decoding speed-up of up to 6.3× [Team et al. 2025b, Section 6.3 Complexity Analysis, ‘Training flops’]. The 6× and the 6.3× are both referred to the same figure (6× in the speed comparison [Team et al. 2025b, Section 5.6 Efficiency Comparison, ‘Prefilling & Decoding speed’], and 6.3× as theoretical [Team et al. 2025b, Section 6.3 Complexity Analysis, ‘Training flops’]). The paper does not separate a measured from a theoretical value, and the two are probably the same quantity rounded differently. What it does separate is the mechanism: 2.3× is what one sequence gains from reading less, and the figures near 6× come from fitting more sequences in memory at once, which depends on the serving configuration (Part 7 §2).

#### Layer order and languages (research level)

Where the few full-attention layers sit is also a design choice. A study of multilingual hybrids found a pronounced spike in cross-lingual alignment around the first full-attention layer, and in distillation on multilingual data all alternative layer orderings beat the standard one, learning up to 2.5× faster [Bandarkar et al. 2026, Abstract]. The same study points to a cost that falls unevenly: tokenisers make some languages’ contexts much longer, 2.6× longer in Yoruba than English with Qwen3.5’s tokenizer, and up to 10× in some non-Latin scripts with OLMo’s [Bandarkar et al. 2026, Section 4 Multilingual Tokenization]. A fixed-size state that suffices for an English document may not suffice for the same document in another language.

## 7. Evidence

**In short.** Each family has been tested mostly by the people who proposed it, against baselines they trained themselves, at one or two sizes. Cache compression (latent attention) has the broadest support, including deployment in several large models. Trainable sparse attention has positive results at 27B parameters and in DeepSeek’s own deployed model, with the quality comparison stated in words rather than numbers. Hybrids beat full attention in matched comparisons up to 48B parameters. A team that shipped one at larger scale went back to full attention, and the evidence that hybrids hold at the largest scale comes so far from the builders, through a report not examined here.

### Results by family, with their settings

| Claim | Model and setting | Result | Baseline | Source |
|:---|:---|:---|:---|:---|
| MLA matches or beats MHA with a smaller cache | MoE, about 16B and about 250B; 1.33T and 420B tokens | MMLU 50.0 vs 48.7 and 59.0 vs 57.5 [DeepSeek-AI et al. 2024a, Table 9], cache 14% and 4% of MHA | MHA, same architecture | (DeepSeek-AI et al. 2024a) |
| sharing heads costs quality | dense, about 7B, 1.33T tokens | MMLU 37.9 / 41.2 / 45.2 [DeepSeek-AI et al. 2024a, Table 8] for MQA / GQA / MHA | same | (DeepSeek-AI et al. 2024a) |
| trainable sparsity matches full attention | NSA, 27B total / 3B active, 270B tokens | average 0.456 vs 0.443 [Yuan et al. 2025a, Table 1] on 9 benchmarks | full attention, same recipe | (Yuan et al. 2025a) |
| sparse attention by continued training keeps quality | DeepSeek-V3.2, 943.7B tokens of sparse training | no substantial degradation [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 2.2 Parity Evaluation, ‘Standard Benchmark’] (no table) | V3.1-Terminus | (DeepSeek-AI 2025 (DeepSeek-V3.2)) |
| pure linear recurrences lag on recall | 1.3B, recall tasks truncated to 2K tokens | average 30.6 (GDN) vs 37.0 (Transformer++); hybrids 39.0 and 40.1 [Yang et al. 2024a, Table 4] | transformer, same recipe | (Yang et al. 2024a) |
| pure linear attention fails retrieval | MiniMax scaling experiments | comparable on most tasks except NIAH [MiniMax et al. 2025a, Section 2.2 Linear Attention, ‘2.2.2.3 Performance on Downstream Task’] | softmax attention | (MiniMax et al. 2025a) |
| 7:1 hybrid beats softmax attention | 28B total / 5B active, 1T tokens | better on most benchmarks [MiniMax et al. 2025a, Section 2.3 Module Ablations in MoE] | the same model with softmax in all layers | (MiniMax et al. 2025a) |
| hybrid beats full attention | Kimi Linear 48B total / 3B active, 1.4T tokens, 4K pretraining context | MMLU-Pro 51.0 vs 47.2 [Team et al. 2025b, Table 3]; at 128K, RULER 84.3 and long-context average 54.5 [Team et al. 2025b, Section 5.5 Main results, ‘Long Context Performance Evaluation’] | full MLA and a GDN hybrid, same recipe | (Team et al. 2025b) |
| hybrid ≈ transformers at up to 3× speed | Nemotron-H 8B and 56B | better or on-par accuracy, up to 3× faster [NVIDIA et al. 2025a, Abstract] | Qwen-2.5, Llama-3.1 (other teams’ models) | (NVIDIA et al. 2025a) |
| learned memory scales with context like attention | TTT-E2E, 3B, 164B tokens | same context scaling as full attention; 2.7× faster at 128K [Tandon et al. 2025, Abstract] | full attention, Mamba 2, GDN | (Tandon et al. 2025) |

The Nemotron-H speed-ups were measured with 65,536 input and 1,024 output tokens on H100 GPUs, using as large a batch size as possible per GPU [NVIDIA et al. 2025a, Section 2.6 Inference Speed]. The 56B model generates 2.4× more output tokens per second per GPU than Qwen-2.5-72B and Llama-3.1-70B [NVIDIA et al. 2025a, Section 2.6 Inference Speed]. The “up to 3×” is the conclusion’s wording, and the 8B model’s long-context figures are 1.8× against Qwen-2.5-7B and 3× against Llama-3.1-8B (NVIDIA et al. 2025a).

Three limits apply to the whole table. First, almost every comparison is against the authors’ own baseline at one scale. Only Nemotron-H compares with other teams’ models, which differ in data as well as architecture. Second, the long-context claims rest largely on retrieval suites such as RULER. MiniMax found that NIAH is inadequate for monitoring performance during training [MiniMax et al. 2025a, Section 4.2 Training Strategy], and the independent audit discussed below argues that RULER-style tasks, where query and needle share vocabulary, are the easiest test for a bounded memory [AcingAI 2026, audit of the Kimi K3 KDA claim, What it does not show]. Third, the hybrid results are not uniform even within one paper: in Kimi Linear’s comparison, at long context the GDN hybrid fell behind full MLA [Team et al. 2025b, Section 5.5 Main results, ‘RL results’], and Kimi Linear did not lead on LongBench V2 and Frames [Team et al. 2025b, Section 5.5 Main results, ‘Long Context Performance Evaluation’].

#### Counter-evidence and parity at scale (research level)

The strongest counter-evidence is a reversal, and it is known here only at second hand. MiniMax-01 was a 7:1 hybrid at 456B parameters (§6). According to an independent online audit, MiniMax then shipped M2 with full attention in every layer and published a postmortem [AcingAI 2026, audit of the Kimi K3 KDA claim, The Counterexample Moonshot Has to Answer], which the audit summarises as reporting that the hybrid matched full attention on the standard suite at development scale and then showed deficits [AcingAI 2026, audit of the Kimi K3 KDA claim, The Counterexample Moonshot Has to Answer] in multi-hop reasoning. The postmortem itself is not among the sources of this lecture.

The same audit describes Kimi K3 as a 2.8-trillion-parameter mixture of experts with 104B active parameters [AcingAI 2026, audit of the Kimi K3 KDA claim, The Claim, Stated Precisely] whose 93 layers are 69 KDA and 24 gated MLA [AcingAI 2026, audit of the Kimi K3 KDA claim, The Claim, Stated Precisely], and finds that every matched-baseline number comes from the 48B research model, which the K3 technical report did not change [AcingAI 2026, audit of the Kimi K3 KDA claim, What it does not show]. It adds that MiniMax’s reported failure was in multi-hop reasoning, not perplexity [AcingAI 2026, audit of the Kimi K3 KDA claim, What it does not show], so a good loss curve does not answer it, and that no shortcut-free retrieval curve at 512K to 1M tokens has been published [AcingAI 2026, audit of the Kimi K3 KDA claim, Verdict]. Neither is the K3 report. On the evidence available here: hybrids with roughly one full-attention layer in four to eight match or beat full attention in their builders’ comparisons up to 48B total parameters on standard and RULER-type benchmarks. Whether that holds at trillion-parameter scale on multi-hop and shortcut-free retrieval is contested, with one team’s reversal on one side and another team’s unverified deployment on the other.

The Kimi Linear authors themselves state the limit that motivates the hybrid: purely linear structures remain constrained by finite state capacity, which makes long-sequence modelling and in-context retrieval theoretically hard [Team et al. 2025b, Section 1 Introduction].

## 8. Summary and defaults

**In short.** With the original attention design, long-context generation is limited by reading the cache. Sharing or compressing what is cached per token cuts the bytes and lets each byte serve many heads. Latent attention does this at a small cost in extra design constraints. Reading only selected tokens cuts the bytes further at long context, at the price of a second, smaller cache and a scorer trained to imitate full attention. Replacing most layers with fixed-size memories removes most of the cache, at the price of weaker exact retrieval, which hybrids offset by keeping some full-attention layers. The cheaper the design, the weaker the published evidence that it matches full attention at the largest scale.

The running example in one table: one attention layer with DeepSeek-V3’s shape, one decode step, one sequence at $s = 131{,}072$, BF16 caches. All numbers are our arithmetic from §1–§6.

| Design | Bytes held per token per layer | Bytes read per step per layer | Attention FLOPs per byte read | What it risks |
|:---|:---|:---|:---|:---|
| MHA, same shape | 65,536 | 8.6 GB | 1 | nothing in quality; memory and bandwidth |
| GQA, 8 key–value heads | 4,096 | 537 MB | 16 | some quality (§1 evidence at 7B) |
| MLA, absorbed | 1,152 | 151 MB | 242 | design constraints: decoupled RoPE, no QK-Norm |
| MLA with DSA, top 2,048 | 1,284 | 19.7 MB | about 140 (64 indexer heads of 128, FP8 indexer; ours) | missed tokens; indexer cache and $O(s^2)$ indexer prefill |
| sliding window, 4,096 | 1,152 within the window | 4.7 MB | 242 | anything beyond the window |
| 3:1 hybrid, MLA in full layers | 288 on average, plus fixed states | about 39 MB reading the states, 41 MB with their write-back (assumed state size) | about 1 in recurrent layers | exact retrieval, multi-hop reasoning at scale (contested) |

**Defaults that follow.**

- Count the cache in bytes per token per layer and the bytes read per step, not parameters. Count the indexer cache and the recurrent states too.
- Absorbed MLA decodes in MQA mode. Prefill can be cheaper with keys and values materialised (MHA mode). Expect kernels to switch.
- Fewer query heads lowers decode intensity in proportion. Check where the result sits against the ridge of the target accelerator before cutting heads for speed.
- A sparse design pays off only above a crossover context (about 2.3K tokens for DSA’s byte counts) and still reads every token’s indexer key.
- For hybrids, compute the state size and compare it with the cache it replaces. At short contexts states can be larger.
- Evaluate long context on tasks that require multi-hop reasoning and retrieval without shared vocabulary between query and target, not only on needle-in-a-haystack or RULER.

**Code sketch: absorbed MLA decode.** One decode step for one query token in NumPy, with a naive version for comparison. The two agree to rounding on random inputs (largest difference of the order of $10^{-15}$ to $10^{-16}$, depending on the seed, in our run with 4 heads, $d_{\mathrm{head}} = 16$, $d_c = 32$, $d_R = 8$, 100 cached tokens).

``` python
import numpy as np

def mla_decode_step(q_c, q_r, C, K_r, W_uk, W_uv):
    """Absorbed MLA, one query token. q_c: (a, d_head); q_r: (a, d_R), rotated;
    C: (s, d_c) cached latents; K_r: (s, d_R) cached rotary keys, rotated;
    W_uk, W_uv: (a, d_head, d_c). Returns per-head outputs (a, d_head)."""
    a, d_head, d_c = W_uk.shape
    q_lat = np.einsum("ahc,ah->ac", W_uk, q_c)        # fold W_uk into the query, once per step
    scores = (q_lat @ C.T + q_r @ K_r.T) / np.sqrt(d_head + q_r.shape[1])
    p = np.exp(scores - scores.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    ctx = p @ C                                        # weighted sum of latents, (a, d_c)
    return np.einsum("ahc,ac->ah", W_uv, ctx)          # apply W_uv once per step

def mla_naive(q_c, q_r, C, K_r, W_uk, W_uv):
    K = np.einsum("ahc,sc->ash", W_uk, C)              # rebuild every head's keys and values
    V = np.einsum("ahc,sc->ash", W_uv, C)
    scores = (np.einsum("ah,ash->as", q_c, K) + q_r @ K_r.T) / np.sqrt(q_c.shape[1] + q_r.shape[1])
    p = np.exp(scores - scores.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    return np.einsum("as,ash->ah", p, V)
```

The absorbed version touches `C` twice per step, in two products shared by all heads. The naive version builds `K` and `V`, each $a\,d_{\mathrm{head}}/d_c$ times larger than `C` (32 times each for DeepSeek-V3).

## 9. Open questions

**In short.** The main contested question is whether models that replace most attention with fixed-size memories keep up with full attention at the largest scales and on the hardest long-context tasks. Smaller open questions concern how much the sparse designs’ scorers cost, where in a stack the full-attention layers should go, and how to test long-context ability without easy shortcuts.

1.  **Hybrid parity at scale (contested).** Matched comparisons of hybrids against full attention exist up to 48B total parameters (§7). The MiniMax reversal and the Kimi K3 deployment point in opposite directions, and neither is documented here by a primary text. A matched comparison at hundreds of billions of parameters, evaluated on multi-hop reasoning, would settle much of it.
2.  **Long-context evaluation.** Needle-in-a-haystack and RULER-type tests saturate early and reward shared vocabulary between query and target (§7). Which tests predict the failures that MiniMax reports, and at what context lengths do they separate the designs?
3.  **The indexer’s own cost.** DSA’s indexer keeps an $O(s^2)$ prefill and a cache that is most of what a sparse step reads at long context (§3). Layer sharing (LatentIndex) and sequence compression (DeepSeek-V4’s CSA) reduce it. How far, and at what cost in selection quality, is measured so far only by their authors.
4.  **What the state can hold.** The capacity argument (§4) bounds orthogonal keys by $d_k$. Trained models do not use orthogonal keys, and nonlinear memories (TTT, Titans, Toaster) change the bound. How state size should scale with model size and context is not established.
5.  **Layer placement and languages.** Alternative orderings of full-attention layers learned faster in one multilingual distillation study (§6), and tokenisers stretch some languages’ contexts by 2.6× to 10×. Whether a fixed ratio and placement serve all languages equally is open.
6.  **Serving hybrids.** Prefix caching, paging, and speculative decoding are designed around per-token caches. A fixed state per sequence changes them. Part 7 §2 takes this up.

## 10. Check yourself

1.  At a 128K-token context, how many bytes does DeepSeek-V3 read from its KV cache to generate one token of one sequence? Would an MHA cache of the same shape be limited by memory or by arithmetic, and where does MLA’s attention sit?
2.  With DeepSeek-V2’s shape (60 layers, 128 heads of dimension 128, $d_c = 512$, $d_R = 64$), compute the MHA and MLA caches per token in BF16 and their ratio. What does the paper itself report as the reduction, and against what?
3.  Llama 3 405B has 126 layers, 128 query heads, and 8 key–value heads of dimension 128. Compute its cache per token in BF16 and the decode intensity of its attention.
4.  Why does absorbed MLA with 128 heads reach about 242 FLOPs per byte at decode? What happens with 64 heads, and with two query tokens per step?
5.  Write the score of head $i$ against cached latent $\mathbf c_j$ in absorbed form. What breaks when keys are rotated by position, and how does DeepSeek work around it?
6.  Why can Kimi K2 not use QK-Norm with MLA, and what does its QK-Clip leave unscaled?
7.  For DSA at 128K, what does one layer read per decode step, and from what context length does it read less than dense MLA?
8.  NSA reports 11.6× for decoding at 64K. How was that number obtained?
9.  With unit keys and $\zeta_t = 1$, what does the delta rule do to the value stored under $\mathbf k_t$? What does linear attention do? What does a decay gate do?
10. Per head of dimension 128 with chunks of 64, beyond what sequence length does the KDA chunk kernel need fewer FLOPs than softmax attention?
11. Why is “up to 75% less KV cache” what a 3:1 hybrid gives, and when is the saving smaller?
12. Kimi Linear reports 6× and 6.3× decoding speed-ups at 1M tokens and 2.3× for I/O-bound decoding. What does the paper say about each, and which mechanism lies behind the larger figures?
13. What is the source for MiniMax’s return to full attention in M2, and what kind of source is it?
14. What can a model with a fixed-size recurrent memory not do that full attention can, and how do hybrids hedge against it?

Answers

1.  70,272 bytes per token (576 values × 61 layers × 2 bytes) times 131,072 tokens, about 9.2 GB. An MHA cache of the same shape would be 57 times larger and used for about 1 FLOP per byte: firmly memory bound. MLA’s absorbed attention does about 242 FLOPs per byte with 128 heads, close to the H100’s ridge of 295 (and past it, at 484, with two query tokens per step), so its attention is near the balance point rather than far on the memory side.
2.  MHA: $2 \times 128 \times 128 \times 60 = 1{,}966{,}080$ elements, 3,932,160 bytes (3.75 MiB). MLA: $576 \times 60 = 34{,}560$ elements, 69,120 bytes (67.5 KiB). Ratio about 56.9 (98.2% less). The paper reports a 93.3% reduction against DeepSeek 67B, a different model, and states that MLA’s cache equals GQA with 2.25 groups. In its own large ablation MLA needs 4% of MHA’s cache.
3.  $2 \times 126 \times 8 \times 128 \times 2 = 516{,}096$ bytes, matching DeepSeek’s table. Each key–value head serves $128/8 = 16$ query heads, so attention does about 16 FLOPs per byte in BF16 with one query token.
4.  One 1,152-byte entry serves all 128 heads, each doing $2 \times 576 + 2 \times 512 = 2{,}176$ FLOPs: $278{,}528/1{,}152 \approx 242$. With 64 heads, about 121, and with two query tokens, about 484.
5.  $(W^{UK\top}_i\mathbf q^C_{t,i})^\top\mathbf c_j$: $W^{UK}_i$ moves onto the query. With RoPE, the score becomes $\mathbf q^\top R_{j-t}W^{UK}\mathbf c_j$, and the rotation depends on $j$, so no single matrix can be folded into the query. DeepSeek adds a separate rotated query per head and one rotated key shared by all heads ($d_R = 64$ values, cached), and leaves the latent part unrotated.
6.  The per-head keys are never materialised at inference, so they cannot be normalised. QK-Clip scales $\mathbf q^C$, $\mathbf k^C$ and $\mathbf q^R$ per head and leaves the shared rotary key $\mathbf k^R$ untouched.
7.  $131{,}072 \times 132 \approx 17.3$ MB of indexer keys plus $2{,}048 \times 1{,}152 \approx 2.4$ MB of latents, about 19.7 MB against 151 MB, 7.7× less. It reads less beyond $s = 2{,}048 \times 1{,}152 / (1{,}152 - 132) \approx 2{,}313$ tokens.
8.  It is an expected speed-up: the ratio of tokens loaded per step (65,536 against 5,632), on the assumption that memory-bound decoding time is proportional to memory access. It is not a timed measurement.
9.  Delta rule: replaces it, $\mathbf S_t\mathbf k_t = \mathbf v_t$, leaving keys orthogonal to $\mathbf k_t$ unaffected. Linear attention adds $\mathbf v_t$ to whatever was stored. A decay gate shrinks every stored association by the same factor.
10. $(6 \times 128^2 + 3 \times 64 \times 128 + 64^2)/(2 \times 128) = 126{,}976/256 = 496$ tokens.
11. Only one layer in four keeps a cache that grows with context. The other three keep fixed states. When the states are negligible next to the cache, the cache is a quarter of full attention’s. At short contexts, or with large states, the saving is smaller (with an assumed 2.1 MB state per layer, below about 1,820 tokens a recurrent layer holds more than an MLA layer would).
12. The paper refers both 6× and 6.3× to the same figure (Fig. 1(b)). It calls 6.3× theoretical and does not label 6× as measured, so the two are best read as the same quantity rounded differently. 2.3× is the I/O-bound speed-up for one sequence’s decoding time (approaching a 3:1 ratio). The figures near 6× come from reallocating freed memory to larger batches.
13. An independent online audit of Kimi K3’s claims (AcingAI), quoting MiniMax’s postmortem. A secondary source. The postmortem itself is not among this lecture’s sources.
14. Retrieve an arbitrary earlier token exactly once the memory holds more associations than its dimension allows: stored values start to interfere (§4, Figure 4). Hybrids keep a few full-attention layers, which retain every token’s key and value.

## Further reading

- **For the cache arithmetic:** DeepSeek-V2 §2.1 and appendices C–D (DeepSeek-AI et al. 2024a), then the DeepSeek-V3 hardware retrospective’s Table 1 (Zhao et al. 2025a). Pope et al. §3 for multiquery attention in an inference cost model (Pope et al. 2022).
- **For sparse attention:** NSA §2–§3 for the failure modes of earlier sparse methods and the three-branch design (Yuan et al. 2025a). DeepSeek-V3.2 §2.1 for DSA’s training recipe (DeepSeek-AI 2025 (DeepSeek-V3.2)). LatentIndex for the indexer cache (Wang et al. 2026e).
- **For recurrences:** Gated DeltaNet §2–§3 is the clearest single account of linear attention, decay, the delta rule and the chunkwise algorithm (Yang et al. 2024a). Mamba-2 for the state space view (Dao and Gu 2024). Kimi Linear §3 and §6 for KDA and its kernel (Team et al. 2025b).
- **For hybrids and the open question:** Kimi Linear §5 for the matched comparison (Team et al. 2025b). MiniMax-01 §2 for the scaling experiments that led to its 7:1 design (MiniMax et al. 2025a). The AcingAI audit for the counter-evidence and its limits (AcingAI 2026, audit of the Kimi K3 KDA claim).
- **Surveys:** two surveys cover efficient attention and linear-recurrent models more broadly (Sun et al. 2025) (Tan et al. 2026).

## References

- AcingAI 2026, audit of the Kimi K3 KDA claim. Linear Attention at Frontier Scale: Kimi K3's KDA Claim, Fact-Checked. https://acingai.com/articles/linear-attention-kimi-k3
- Bandarkar et al. 2026. Multilinguality in Hybrid Attention LLMs. https://arxiv.org/abs/2609.35378
- Behrouz et al. 2024. Titans: Learning to Memorize at Test Time. https://arxiv.org/abs/2501.00663
- Dao and Gu 2024. Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality. https://arxiv.org/abs/2405.21060
- DeepSeek, FlashMLA repository README. deepseek-ai/FlashMLA. https://github.com/deepseek-ai/FlashMLA
- DeepSeek-AI 2025 (DeepSeek-V3.2). DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models. https://arxiv.org/abs/2512.02556
- DeepSeek-AI et al. 2024a. DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model. https://arxiv.org/abs/2405.04434
- DeepSeek-AI et al. 2024b. DeepSeek-V3 Technical Report. https://arxiv.org/abs/2412.19437
- DeepSeek-AI et al. 2026. DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence. https://arxiv.org/abs/2606.19348
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Gu and Dao 2023. Mamba: Linear-Time Sequence Modeling with Selective State Spaces. https://arxiv.org/abs/2312.00752
- Hartl et al. 2026. Kronecker Delta Rule for Long Context Linear Attention. https://arxiv.org/abs/2610.26834
- Kimi Team 2025 (Kimi K2). Kimi K2: Open Agentic Intelligence. https://arxiv.org/abs/2507.20534
- Lai et al. 2025. Enhancing Linear Attention with Residual Learning. https://arxiv.org/abs/2509.25223
- Li et al. 2026d. Toaster: Nonlinear Memory from Cascaded Linear Memories and Target Propagation. https://arxiv.org/abs/2611.23648
- Lu et al. 2025. MoBA: Mixture of Block Attention for Long-Context LLMs. https://arxiv.org/abs/2502.13189
- MiniMax et al. 2025a. MiniMax-01: Scaling Foundation Models with Lightning Attention. https://arxiv.org/abs/2501.08313
- NVIDIA et al. 2025a. Nemotron-H: A Family of Accurate and Efficient Hybrid Mamba-Transformer Models. https://arxiv.org/abs/2504.03624
- Oh et al. 2026. Integral DeltaNet: Improved Linear Attention with Adaptive Memory Integration. https://arxiv.org/abs/2611.32063
- Olmo Team 2025 (Olmo 3). Olmo 3. https://arxiv.org/abs/2512.13961
- Pope et al. 2022. Efficiently Scaling Transformer Inference. https://arxiv.org/abs/2211.05102
- Sun et al. 2024b. Learning to (Learn at Test Time): RNNs with Expressive Hidden States. https://arxiv.org/abs/2407.04620
- Sun et al. 2025. Efficient Attention Mechanisms for Large Language Models: A Survey. https://arxiv.org/abs/2507.19595
- Tan et al. 2026. The Evolution of Attention in Large Language Models: Mechanisms, Trade-offs, and Emerging Trends. https://arxiv.org/abs/2609.39661
- Tandon et al. 2025. End-to-End Test-Time Training for Long Context. https://arxiv.org/abs/2512.23675
- Team et al. 2024. Jamba-1.5: Hybrid Transformer-Mamba Models at Scale. https://arxiv.org/abs/2408.12570
- Team et al. 2025b. Kimi Linear: An Expressive, Efficient Attention Architecture. https://arxiv.org/abs/2510.26692
- Wang et al. 2026e. LatentIndex: Cross-Layer Sharing with Layer-Specific Selection for Sparse Attention. https://arxiv.org/abs/2610.04635
- Yang et al. 2024a. Gated Delta Networks: Improving Mamba2 with Delta Rule. https://arxiv.org/abs/2412.06464
- Yuan et al. 2025a. Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention. https://arxiv.org/abs/2502.11089
- Zhao et al. 2025a. Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures. https://arxiv.org/abs/2505.09343
