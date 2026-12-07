# Performance accounting: rooflines, memory and communication bounds

Source: https://xserban.github.io/folia/stage-fs2/posts/f1-performance-accounting/ · Version 0.7 (2026-12-07) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Shah et al. 2024, Section 3.1 Producer-Consumer asynchrony through warp-specialization and pingpong schedul…], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Reading time about 60 minutes at the default depth. This lecture opens the series; its notation and accounting rules are used by 1.2 (accelerators and fabrics), 1.3 (the software stack), 1.4 (delivered performance) and the later parts.*

## Introduction

Before a large model is trained or served, someone has to decide how many accelerators it needs, how to split it across them, and how long it will take. These decisions are made on paper first, because trying configurations on thousands of accelerators is expensive. The paper calculation rests on a small set of accounting rules: count the arithmetic an operation performs and the bytes it moves, compare both with what the machine can do per second, add up the bytes that must be resident in memory, and price every exchange of data between accelerators. The result is a set of lower bounds on time and memory. Measured performance always falls short of them, and the size of the shortfall says where to look next.

This lecture defines those rules once for the whole series. It asks: given a model and an accelerator, or a cluster of them, how can compute time, memory footprint, and communication time be bounded before anything runs, and how close do such bounds, and the simulators built on them, come to measured behaviour?

**Three resources.**

1.  *Arithmetic.* Every accelerator has a peak rate of floating-point operations per second. No program runs faster than its operation count divided by that rate (§1, §2).
2.  *Memory.* Data must fit in the accelerator’s memory (capacity) and must stream from that memory to the arithmetic units fast enough (bandwidth). The roofline model combines bandwidth with arithmetic into one bound (§1). Capacity is a separate account of weights, gradients, optimiser state, activations, and caches (§3).
3.  *Communication.* When a model is split across accelerators, partial results must be exchanged through collective operations, whose cost has a fixed latency part and a part proportional to the bytes sent (§4).

**Overview.** The first four sections take the three resources in turn. Two derived quantities summarise how close a run comes to the arithmetic bound: model FLOPs utilisation (MFU) and hardware FLOPs utilisation (HFU) (§5). The last section compares analytical bounds and simulators with measurements (§6).

**Running example.** A dense transformer with 70 billion parameters ($N = 7\times 10^{10}$) stored in BF16 (2 bytes per value), on H100 SXM accelerators. The FlashAttention-3 authors give the H100 SXM5 989 TFLOPS of FP16 matmul [Shah et al. 2024, Section 3.1 Producer-Consumer asynchrony through warp-specialization and pingpong schedul…] and 80 GiB of HBM at 3.35 TB/s [Shah et al. 2024, Table 1]. We use $P = 989$ TFLOP/s and $B = 3.35$ TB/s throughout. The 989 figure is stated for FP16, and we use it for BF16 as well, which Llama 3’s reported BF16 throughput and MFU are consistent with (§5). For training at cluster scale we use Llama 3 405B on up to 16,384 H100s, and for a mixture-of-experts model DeepSeek-V3, of whose 671B parameters 37B are active for each token.

**Related lectures.** Lecture 1.2 tabulates the accelerators’ specification sheets, explains why the H100 figures given at its launch differ from the later ones used here, and treats how scale-up and scale-out fabrics differ. The compilers, kernel languages and runtimes that try to reach the bounds are 1.3. How delivered performance is measured, including profiling and goodput, is 1.4. Later parts take up topics this lecture only touches: IO-aware kernels such as FlashAttention (Part 3), activation memory, sequence parallelism and the parallelism design space (Part 4), failures and checkpointing (Part 5), serving, KV-cache management and serving simulators (Part 7), and cost and energy (Part 8).

**Notation.** The symbols defined here are shared by the series: $W$ (FLOPs), $Q$ (bytes moved), $I = W/Q$ (arithmetic intensity), $P$ (peak FLOP/s), $B$ (bandwidth), $I^{*} = P/B$ (ridge point), $e$ (bytes per element), $N$ (parameters), $D$ (training tokens), $b, s, h, a, L, t$ (batch, sequence length, hidden size, heads, layers, tensor-parallel degree), $p$ (ranks in a collective), $M$ (bytes in a collective’s buffer), $\alpha$ and $\beta$ (latency per step and time per byte), $\kappa = 2\,L\,n_{kv}\,d_{\mathrm{head}}\,e$ (KV-cache bytes per token, with $n_{kv}$ key–value heads of dimension $d_{\mathrm{head}}$), $h_{\mathrm{ff}}$ (feed-forward width) and $n_{\mathrm{node}}$ (accelerators per node). $M$ is reserved for collective buffers. Memory totals are written out in words. Where a source uses other letters for these quantities, the text translates them.

## Background: operations, bytes and collectives

**In short.** An accelerator does two things: arithmetic, in units that multiply and add numbers, and data movement, between a large but comparatively slow memory and the small fast memories next to the arithmetic units. Both have a maximum rate. A program is limited by whichever of the two it needs more of. When a model is spread over many accelerators, they also have to exchange partial results, and that exchange has its own cost: a fixed delay per message and a time per byte.

This section collects the terms the rest of the lecture uses. Readers who know them can skip to §1.

### Operations and rates

A FLOP is one floating-point operation. A multiply followed by an add counts as two. We write $W$ for the FLOPs of an operation. A rate in FLOPs per second is written FLOP/s. An accelerator’s peak rate $P$ depends on the number format. On an H100, matrix multiplies in BF16 run on tensor cores at 989 TFLOP/s (1 TFLOP/s = $10^{12}$ FLOP/s), while elementwise work runs on general-purpose units at a small fraction of that rate. The number format also fixes the bytes per element $e$: 4 for FP32, 2 for BF16 or FP16, 1 for FP8, 0.5 for FP4.

The workhorse is the matrix multiply: an $(m\times k)$ matrix times a $(k\times n)$ matrix gives an $(m \times n)$ matrix, each entry a sum of $k$ products, so $2mkn$ FLOPs in all. In a transformer, $m$ is usually the number of tokens processed together, and $k$ and $n$ are dimensions of a weight matrix.

### Memory and bandwidth

The weights, activations, and caches of a model live in high-bandwidth memory (HBM), stacked DRAM next to the accelerator die: 80 GiB on an H100. Arithmetic units read their operands from much smaller on-chip memories (SRAM: registers, shared memory, caches), which must be filled from HBM. The rate of that transfer is the memory bandwidth $B$, in bytes per second: 3.35 TB/s for the H100’s HBM. We write $Q$ for the bytes an operation moves across a stated boundary, HBM to chip unless said otherwise. Capacity (how many bytes fit) and bandwidth (how fast they move) are separate limits. §1 is about the second, §3 about the first.

### Splitting a model across accelerators

Large models are spread over many accelerators by three basic schemes, treated in depth in Part 4. In data parallelism every accelerator holds a full copy of the model and processes different examples. Gradients are summed across copies after each step. In tensor parallelism each weight matrix is split across accelerators, which exchange partial results inside every layer. In pipeline parallelism consecutive layers sit on different accelerators and activations pass from one stage to the next. Mixture-of-experts models add expert parallelism: tokens are sent to the accelerators that hold the experts they are routed to.

### Collectives

These exchanges use collective operations, in which a group of $p$ accelerators (ranks) all take part:

- *all-reduce*: every rank has a buffer of $M$ bytes. Afterwards every rank has the elementwise sum of all buffers (gradient summation in data parallelism, partial sums in tensor parallelism).
- *reduce-scatter*: as all-reduce, but each rank ends with only one $1/p$ share of the sum.
- *all-gather*: each rank has one share. Afterwards every rank has all of them (gathering sharded weights).
- *all-to-all*: each rank sends a different piece to every other rank (routing tokens to experts).

An all-reduce can be built as a reduce-scatter followed by an all-gather. Each message between two ranks costs a latency that does not depend on its size, plus a time per byte set by the link bandwidth. §4 turns this into a cost model.

### Training state

Training with the Adam optimiser keeps, for every parameter, the parameter itself, its gradient, and two running averages (the first and second moments). In mixed-precision training the forward and backward passes use 16-bit values, and an FP32 master copy of the weights is kept for the update. During the backward pass, intermediate results of the forward pass (activations) are needed. They can be stored or recomputed (activation recomputation). In inference, the keys and values of past tokens are kept in a KV cache so that each new token attends to them without recomputation.

## 1. The roofline model

**In short.** Divide the arithmetic an operation performs by the bytes it has to fetch from memory. This ratio, its arithmetic intensity, decides which limit applies. If an operation does little arithmetic per byte, the accelerator waits for data and runs at the speed of its memory. If it does a lot, it runs at the speed of its arithmetic units. The ratio at which the two limits meet is a property of the machine, the ridge point. For an H100 it is about 295 operations per byte. Most of the decisions in this series, from batch sizes to kernel fusion, are attempts to move an operation to the right of that point.

### Arithmetic intensity and attainable throughput

An operation that performs $W$ FLOPs and moves $Q$ bytes across a memory boundary has arithmetic intensity

$$
I = \frac{W}{Q}\quad\text{(FLOPs per byte).}
$$

If the bytes arrive at rate $B$, the arithmetic can proceed at most at $B\,I$ FLOP/s. It can never exceed the peak $P$. The attainable throughput is therefore

$$
P_{\mathrm{att}}(I) = \min\big(P,\; B\,I\big),
$$

the roofline model introduced by Williams, Waterman, and Patterson in 2009 for multicore processors. Plotted on log–log axes, it is a slanted line (bandwidth) that meets a flat one (peak compute). The TPU’s designers used it to analyse their first chip. They describe its premise as follows: applications don’t fit in on-chip caches, so they are either computation-limited or memory bandwidth-limited [Jouppi et al. 2017, 4. Performance: Rooflines, Response-Time, and Throughput], and the X-axis is operational intensity, measured as floating-point operations per DRAM byte accessed [Jouppi et al. 2017, 4. Performance: Rooflines, Response-Time, and Throughput]. “Operational intensity” and “arithmetic intensity” name the same ratio.

The two lines meet at the ridge point

$$
I^{*} = \frac{P}{B},
$$

also called the machine balance. Below the ridge point workloads are memory-bound, above it compute-bound [Reddi 2026, Section 4.1 Node (Single-Accelerator Resources)]. For the H100, $I^{*} = 989\times10^{12} / 3.35\times10^{12} \approx 295$ FLOPs per byte, the figure given by MLSYSIM, a first-principles analytical modelling tool for machine-learning infrastructure on which this lecture draws for several formulas and planning ranges: an H100 reads HBM at 3.35 TB/s, yet its 989 TFLOP/s demand data at a rate that exceeds this bandwidth for any workload below about 295 flop/byte [Reddi 2026, Section 4.1 Node (Single-Accelerator Resources)].

**Worked numbers.** The ridge point moves with the machine and the number format. The TPU v1 die had its ridge point far to the right at 1350 operations per byte of weight memory fetched [Jouppi et al. 2017, 4. Performance: Rooflines, Response-Time, and Throughput], while an Intel Haswell server CPU of the same study had its ridge point at 13 operations/byte [Jouppi et al. 2017, 4. Performance: Rooflines, Response-Time, and Throughput]. For a TPU v5e, a figure of 197 TFLOP/s in BF16 and about 820 GB/s of HBM bandwidth is often quoted, which would give $197\times10^{12}/820\times10^{9} \approx 240$ FLOPs per byte. We could not check those specifications against a primary source here, so we give the arithmetic only. Using FP8 instead of BF16 on the same chip raises $P$ and so moves the ridge point to the right. Whether an operation changes regime depends on where its operands live. If the data stays in 16 bits in memory and only the arithmetic runs in FP8, $Q$ is unchanged, the intensity stays put, and the operation moves towards the memory-bound side. If the operands are also stored in FP8 ($e = 1$), $Q$ halves, the intensity doubles along with the ridge point, and the regime is unchanged (1.2 tabulates current accelerators).

**Figure 1.** The H100 roofline at the stated peak rates (989 TFLOP/s BF16 dense, 3.35 TB/s HBM, ridge point 295 FLOPs per byte), with three operations of the running 70B model placed on it: a decode step, a $(b\times 8192)\cdot(8192\times 8192)$ matrix multiply, and a 2,048-token prefill matrix multiply. At batch size $b = 1$ the decode step sits at about 1 FLOP per byte, where the roof is 3.35 TFLOP/s, 0.3% of peak. *Try:* raise $b$ and watch the decode point and the matmul point move right. The matmul crosses the ridge near $b = 318$, while the decode step, which also reads its KV cache, levels off below the ridge at a 4,096-token context. *Simplified:* peak rates, not measured ones, minimum traffic (each operand read once), and attention FLOPs of the decode step neglected.

### Time bounds and overlap

The same model gives a lower bound on time. Computing takes at least $T_{\mathrm{comp}} = W/P$ and moving the bytes at least $T_{\mathrm{mem}} = Q/B$. If the two overlap perfectly, the operation takes the maximum of the two bounds [Reddi 2026, Section 4.1 Node (Single-Accelerator Resources)]. If they do not overlap at all, it takes the sum:

$$
\max\!\left(\frac{W}{P},\frac{Q}{B}\right) \;\le\; T \;\le\; \frac{W}{P}+\frac{Q}{B}.
$$

Since the sum of two terms is at most twice the larger, the two bounds differ by at most a factor of 2. The same holds for communication: a step with compute time $T_{\mathrm{comp}}$ and communication time $T_{\mathrm{comm}}$ takes between $\max$ and the sum of the two, depending on how much of the communication is hidden behind computation. With three terms (compute, memory, and communication) the sum is at most three times the maximum, and in general the bracket is as wide as the number of terms. This bracket is a useful first estimate in a performance budget. Profiles then show where in the bracket a run sits (1.4).

### Rooflines for every level of the memory hierarchy

The boundary in $Q$ can be any level of the memory hierarchy: HBM to the L2 cache, L2 to the on-chip shared memory, or a network link between accelerators. A hierarchical roofline draws one slanted roof per level. Yang et al. built such rooflines for NVIDIA GPUs: to construct a hierarchical Roofline on NVIDIA GPUs, we need to collect the following quantities, kernel run time, the total number of FLOPs performed in each kernel, and the number of bytes being read and written at each level of the memory hierarchy [Yang et al. 2020, II-B Nsight Compute Metrics for Application Characterization]. The FlashAttention-3 authors list the H100’s levels: 80 GiB of HBM at 3.35 TB/s and 50 MiB of L2 at 12 TB/s [Shah et al. 2024, Table 1]. A kernel that keeps its working set in L2 or shared memory is bounded by the higher roof of that level. IO-aware kernels raise the effective intensity of attention this way: FlashAttention uses tiling to reduce the number of memory reads/writes between GPU high bandwidth memory (HBM) and GPU on-chip SRAM [Dao et al. 2022, Abstract] and, for typical head dimensions and SRAM sizes, needs up to 9× fewer HBM accesses than standard attention [Dao et al. 2022, Section 1 Introduction] (Part 3).

#### Peak rates and measured ceilings (research level)

The flat roof is usually the vendor’s peak, computed from unit counts and clock frequency. Yang et al. compute the V100’s Tensor Core peak as $80\times 8\times 1.312\times 4^{3}\times 2=107.479$ TFLOP/s [Yang et al. 2020, II-A ERT Extensions for Machine Characterization, ‘II-A 2 Tensor Core’] and then measure a ceiling with tuned micro-kernels: at $M=N=K=32768$, 103.7 TFLOP/s at 96.5% of the theoretical peak from the cuBLAS approach, and 58 TFLOP/s at 54% from the wmma approach [Yang et al. 2020, II-A ERT Extensions for Machine Characterization, ‘II-A 2 Tensor Core’]. They argue that such empirical ceilings give a more accurate understanding of the architecture’s capability in real programming environments [Yang et al. 2020, II-A ERT Extensions for Machine Characterization]. The practical consequence for accounting: state which roof was used. A bound computed from the vendor peak is a bound; a ratio to the vendor peak (MFU, §5) mixes the program’s inefficiency with the gap between peak and achievable.

The TPU study also notes that the distance below the roof is only one of two remedies: the gap between the actual operations per second of an application and the ceiling directly above it shows the potential benefit of further performance tuning while leaving operational intensity untouched [Jouppi et al. 2017, 4. Performance: Rooflines, Response-Time, and Throughput]. The other is to raise the intensity itself, by batching, fusion, or reuse.

#### The widening gap between compute and bandwidth (research level)

The ridge point has moved right over time. Gholami et al. report that over the past 20 years, peak server hardware FLOPS has been scaling at 3.0× every two years, while DRAM and interconnect bandwidth scaled at only 1.6× and 1.4× [Gholami et al. 2024, I Introduction]. Over the whole period, peak FLOPS grew 60,000× against 100× for DRAM and 30× for interconnect bandwidth [Gholami et al. 2024, IV Conclusion]. The two statements agree: $3.0^{10} \approx 59{,}000$, $1.6^{10} \approx 110$ and $1.4^{10} \approx 29$ (our arithmetic). Compounded over ten years, that is $3.0^5 \approx 243$ against $1.6^5 \approx 10.5$, a factor of about 23 in machine balance. Every operation whose intensity stays fixed slides further into the memory-bound region with each hardware generation. This is the “memory wall” behind much of Part 3 and Part 7.

## 2. Counting FLOPs and bytes

**In short.** A transformer’s arithmetic is almost all matrix multiplies against its weights, so a forward pass costs about two operations per parameter per token, and training about six (forward plus the two halves of the backward pass). That gives the total compute of a training run from two numbers, the model size and the token count, and Llama 3’s published budget agrees with it to within a few percent. The bytes behave differently. In training and in processing a prompt, many tokens share each weight read, so the work is compute-bound. In generating text one token at a time, every weight is read for one token per sequence in the batch, so a single request does about one operation per byte, while an H100 needs about 300 per byte to keep its arithmetic units busy.

### A matrix multiply

For an $(m\times k)\cdot(k\times n)$ matrix multiply in a format with $e$ bytes per element, reading both inputs and writing the output once,

$$
W = 2mkn,\qquad Q = e\,(mk + kn + mn),\qquad I = \frac{2mkn}{e\,(mk+kn+mn)} .
$$

Take a weight matrix of the running example’s size, $k = n = 8192$, in BF16 ($e = 2$), and let $m = b$ be the number of tokens processed together. For $b \ll k$ the weight term $kn$ dominates the bytes and $I \approx b$: each weight byte read is used for $b$ multiply-adds. Solving $I = 295$ gives $b \approx 318$. At $b = 256$, $I \approx 241$, and at $b = 4096$, $I = 2048$. The matrix multiply is memory-bound below a few hundred tokens and compute-bound above. This crossover in tokens per weight read recurs throughout LLM performance work. It is set by the ratio of hardware rates and by the number format (through $e$), with a small correction for the matrix shape (318 rather than 295 here), not by the model’s size.

### FLOPs of a transformer

Nearly all of a transformer’s FLOPs are matrix multiplies of activations with weights. Each parameter takes part in one multiply-add per token, so, in Pope et al.’s words, an $N$-parameter decoder-only model requires $2N$ matmul FLOPs in the forward pass per token seen [Pope et al. 2022, Section 2 Inference Cost Tradeoffs, ‘Compute costs’]. Attention scores add FLOPs that grow with context length. For large models at moderate context the matmuls in the attention mechanism typically add a much smaller number of FLOPs per token [Pope et al. 2022, Section 2 Inference Cost Tradeoffs, ‘Compute costs’].

The backward pass computes two products per weight matrix, one for the gradient with respect to the input and one for the gradient with respect to the weight, each as expensive as the forward product. Training therefore costs about $3 \times 2N = 6N$ FLOPs per token, and a run over $D$ tokens

$$
C \approx 6\,N\,D .
$$

This is the estimate of Kaplan et al., who, accounting for the backwards pass (approximately twice the compute as the forwards pass), define the estimated non-embedding compute as $C\approx 6N$ floating point operators per training token [Kaplan et al. 2020, Section 2.1 Parameter and Compute Scaling of Transformers], with $N$ counting the model parameters, excluding all vocabulary and positional embeddings [Kaplan et al. 2020, Section 1.3 Notation], and they drop the attention-score FLOPs because when the width exceeds a twelfth of the context length ($h > s/12$), the context-dependent computational cost per token is a relatively small fraction of the total [Kaplan et al. 2020, Section 2.1 Parameter and Compute Scaling of Transformers]. The compute-optimal scaling study of Hoffmann et al. minimises loss under the constraint $\text{FLOPs}(N,D)\approx 6ND$ [Hoffmann et al. 2022, Section 3.3 Approach 3: Fitting a parametric loss function, ‘Efficient frontier’]. Their own fuller count, which includes embeddings and attention, comes to between 0.99 [Hoffmann et al. 2022, Table A4] and 1.10 [Hoffmann et al. 2022, Table A4] times $6ND$ for models of 73M to 6.8B parameters (Hoffmann et al. 2022). When attention is counted, the conventions differ: the PaLM authors add $6LH(2QT)$ FLOPs per token [Chowdhery et al. 2022, Appendix B Compute Usage and Environmental Impact] for $L$ layers, $H$ heads of dimension $Q$, and sequence length $T$ (Chowdhery et al. 2022), that is $12\,L\,a\,d_{\mathrm{head}}\,s$ in our symbols, with $a$ heads of dimension $d_{\mathrm{head}}$. This equals $12\,L\,h\,s$ only when the heads together span the model width, $a\,d_{\mathrm{head}} = h$. That holds for Llama 3 and for the 70B example, but not for PaLM 540B itself: its attention head size is always 256 [Chowdhery et al. 2022, Table 1] and it has 48 heads at a width of 18,432 [Chowdhery et al. 2022, Table 1], so $a\,d_{\mathrm{head}} = 12{,}288$, two-thirds of $h$. Kaplan et al.’s forward-pass term, $2\,L\,s\,h$ per token in our symbols (three times that for training), gives half of $12\,L\,h\,s$. For the 70B example at $s = 4096$ the attention term is 3.8% or 7.7% of $6N$ depending on the convention (our arithmetic), small but not negligible at long context.

**Check against Llama 3.** Llama 3 405B had a training budget of $3.8\times 10^{25}$ FLOPs [Grattafiori et al. 2024, Section 3.2 Model Architecture] and was pre-trained on a corpus of about 15T multilingual tokens [Grattafiori et al. 2024, Section 1 Introduction]. More precisely, the flagship had 405B trainable parameters and was trained on 15.6T text tokens [Grattafiori et al. 2024, Section 1 Introduction]. With $N = 405\times10^9$ and $D = 15.6\times10^{12}$, $6ND = 3.79\times10^{25}$, which reproduces the stated budget (with the rounded 15T it would be $3.6\times10^{25}$, 4% low).

**Check against DeepSeek’s per-token figures.** DeepSeek’s ISCA 2025 paper gives about 250 GFLOPs per token for DeepSeek-V3, 394 for a 72B dense model and 2448 for a 405B dense model [Zhao et al. 2025a, 2.2. Cost-Effectiveness of MoE Models, ‘2.2.1. Reducing Computational Requirements for Tr…], labelled training cost at a sequence length of 4096 [Zhao et al. 2025a, Table 2]. The $6N$ rule gives 2,430 GFLOPs for 405B, within 1% of 2,448. The paper does not say how it counted, and the gap of 18 GFLOPs is smaller than either attention term of the previous paragraph: for a 405B model of Llama 3’s shape, 126 layers and a token representation dimension of 16,384 [Grattafiori et al. 2024, Section 3.2 Model Architecture], at 4,096 tokens, Kaplan et al.’s convention adds about 51 GFLOPs and PaLM’s about 101 (our arithmetic). A causally halved attention count comes closest (about 25 GFLOPs, 7 too many). A different parameter count could also explain the gap. For DeepSeek-V3, a mixture-of-experts model with 671B parameters but 37B activated per token [Zhao et al. 2025a, 2.2. Cost-Effectiveness of MoE Models, ‘2.2.1. Reducing Computational Requirements for Tr…], the rule applies to the active parameters, $6N_{\mathrm{act}} = 222$ GFLOPs, 11% below the reported 250. For the 72B model it gives 432, above the reported 394. The paper does not say how it counted parameters (embeddings, for instance), so this row cannot be reconciled from the text. The lesson for accounting is that a mixture-of-experts model pays compute for its active parameters and memory for all of them (§3).

### Prefill and decode

Inference has two phases with different intensities. Pope et al. separate the time to process the input tokens present at the start of the inference (which we call “prefill”) and the time to autoregressively generate output tokens (which we term “decode”) [Pope et al. 2022, Section 2 Inference Cost Tradeoffs]. Prefill runs the whole prompt through each weight matrix at once: for a 2,048-token prompt, $m = 2048$ and the matrix multiply above has $I \approx 1365$, far right of the ridge. Decode produces one token per sequence per step, so $m$ equals the number of sequences in the batch, $b$.

**Worked example: one decode step of the 70B model.** At $b = 1$ the step does $W = 2N = 1.4\times10^{11}$ FLOPs and reads at least the weights, $Q = 2N = 1.4\times10^{11}$ bytes: $I \approx 1$ FLOP per byte, about 300 times below the ridge (Figure 1). The 140 GB of weights do not fit on one 80 GB H100, so take two with the weights split between them. The memory bound per token is then $140\ \text{GB} / (2\times 3.35\ \text{TB/s}) = 20.9$ ms, while the compute bound is $1.4\times10^{11} / (2\times 989\times10^{12}) = 0.07$ ms. MLSYSIM computes the same floor for Llama-2-70B, $140$ GB$/(2\times 3.35$ TB/s$)=20.9$ ms for the weight-read phase alone [Reddi 2026, Section 6.1 Empirical Anchors], and compares a predicted inter-token latency of approximately 43 ms with published vLLM benchmarks in the 40–50 ms range [Reddi 2026, Section 6.1 Empirical Anchors] (vLLM is an open-source LLM serving engine, §3) (Reddi 2026). The measured latency is about twice the bandwidth floor. The bound identifies the bottleneck but not the overheads (§6).

**Batching and the KV cache.** Raising $b$ shares each weight read among $b$ tokens, and the matrix multiplies move right on the roofline. But each sequence also reads its own KV cache, which grows with its context. Pope et al. note that at small batch sizes and sequence lengths, the time to load weights dominates. At larger batch sizes and sequence lengths (e.g. 2048+ tokens with batch size 512+), the time to load the KV cache dominates [Pope et al. 2022, Section 2 Inference Cost Tradeoffs, ‘Memory costs’]. With $\kappa$ bytes of KV cache per token and a context of $s$ tokens per sequence, one decode step of a dense model moves about $Q = eN + b\,s\,\kappa$ bytes for $W = 2Nb$ FLOPs, so

$$
I_{\text{decode}} = \frac{2Nb}{eN + b\,s\,\kappa}\;\xrightarrow{\;b\to\infty\;}\;\frac{2N}{s\,\kappa}.
$$

DeepSeek’s paper lists a KV cache of 327.680 KB per token for Qwen-2.5 72B with grouped-query attention [Zhao et al. 2025a, Table 1]. Using that value for the 70B example, at $s = 4096$ the limit is $2\cdot 7\times10^{10} / (4096 \cdot 327{,}680) \approx 104$ FLOPs per byte: below the ridge at any batch size. (At $s = 1024$ the limit is 417 and batching can reach the ridge.) MLSYSIM finds the same pattern for a 7B model, whose decode intensity saturates near 10 FLOP/byte, far left of the ridge, because KV-cache and activation reads grow with the batch [Reddi 2026, Section 7.2 Instructor Use Cases, ‘7.2.1 I1: Live Roofline Demo, Batch Size Sweep’]. Decode at long context is bound by memory bandwidth whatever the batch. The levers are smaller KV caches (grouped-query and latent attention, Part 3), quantised weights and caches, and the serving designs of Part 7.

#### Attention FLOPs and the KV cache at scale (research level)

The KV cache can exceed the weights. Pope et al. give an example: for a 500B+ model with multihead attention, at batch size 512 and context length 2048, the KV cache totals 3TB, which is 3 times the size of the model’s parameters [Pope et al. 2022, Section 2.1 Expected tradeoffs and challenges], and point out that attention, though cheap in FLOPs, can still account for a significant fraction of memory capacity and bandwidth costs, since (unlike the weights) the KV cache is unique for each sequence in the batch [Pope et al. 2022, Section 2 Inference Cost Tradeoffs, ‘Compute costs’]. The per-token KV size is $2\,L\,n_{kv}\,d_{\mathrm{head}}\,e$ bytes (keys and values, per layer, per key–value head). The value 327,680 bytes is $2\cdot 80\cdot 8\cdot 128\cdot 2$, which matches a model with 80 layers and 8 key–value heads of dimension 128 in BF16 (our decomposition). DeepSeek’s table gives 70.272 KB per token for DeepSeek-V3’s multi-head latent attention [Zhao et al. 2025a, Table 1]. How latent and grouped-query attention shrink the cache is a topic of Part 3.

## 3. Memory accounting

**In short.** Training a model with the Adam optimiser in mixed precision keeps 16 bytes per parameter in accelerator memory before a single activation is stored: the 16-bit weights and gradients, a 32-bit master copy of the weights, and Adam’s two 32-bit running averages. Keeping a 32-bit copy of the gradients as well, a common default, makes it 20. For the 70B example that is 1.12 TB, the memory of about fourteen 80 GB accelerators. Splitting these states across the data-parallel copies, rather than replicating them, brings the per-accelerator share down in proportion to the number of copies. Activations come on top and grow with sequence length. They can be traded for recomputation. In inference the weights and the KV cache fill the memory.

### Static training state: 16 bytes per parameter, or 20

Memory for the model’s state is the number of parameters times the bytes kept per parameter. The Ultra-Scale Playbook counts it for Adam: in full precision, both parameters and gradients require 4 bytes while the optimizer, if we use Adam, requires the momentum and variance to be stored, adding another 8 bytes per parameter [Hugging Face, Ultra-Scale Playbook, ¶49]. In mixed precision, the usual default is BF16 for most of the computations – requiring 2 bytes per parameter and gradient – as well as storing an additional copy of the model weights and gradients in FP32 [Hugging Face, Ultra-Scale Playbook, ¶50]. Whether the FP32 gradient copy is kept decides the total. The Playbook’s table gives both cases, and its default is the larger: it labels the 20-byte row BF16 with FP32 mixed precision baseline [Hugging Face, Ultra-Scale Playbook, t8].

| Mixed-precision Adam | Bytes per parameter |
|:---|---:|
| BF16 weights and gradients, FP32 master weights and moments | 4 + 2 + 2 + 4 + 4 = 16 [Hugging Face, Ultra-Scale Playbook, t8] |
| the same with FP32 gradient accumulation | 4 + 4 + 2 + 2 + 4 + 4 = 20 [Hugging Face, Ultra-Scale Playbook, t8] |
| DeepSeek-V3’s FP8 recipe | 15 [Hugging Face, Ultra-Scale Playbook, t8] |

The 16-byte count is that of ZeRO, the Zero Redundancy Optimizer, which for mixed-precision Adam gives $2\Psi+2\Psi+K\Psi=16\Psi$ bytes [Rajbhandari et al. 2019, Section 3.1 Model States: Optimizer States, Gradients and Parameters] for $\Psi$ parameters (Rajbhandari et al. 2019). We adopt it as the series’ reference because the sharding formulas below are stated for it, written

$$
\text{static state} = (\underbrace{2}_{\text{weights}} + \underbrace{2}_{\text{gradients}} + \underbrace{4 + 4 + 4}_{\text{master, } m, v})\,N = 16\,N \ \text{bytes},
$$

and say “20” whenever FP32 gradients are kept. The Playbook adds that mixed precision training itself doesn’t save memory; it just distributes the memory differently [Hugging Face, Ultra-Scale Playbook, ¶54]: its gains are in speed and activation memory. MLSYSIM writes the full per-accelerator account as the sum of weights, gradients, optimizer state, activations and communication buffers [Reddi 2026, Section 4.1 Node (Single-Accelerator Resources)], with a term for communication buffers that is easy to forget.

**Worked numbers.** A 7B model needs $16 \times 7\times10^9 = 112$ GB of static state, more than one 80 GB accelerator holds. The 70B example needs 1.12 TB (1.4 TB at 20 bytes per parameter), the capacity of fourteen accelerators of 80 GB before any activation is stored. We take an H100’s capacity as 80 GB, as MLSYSIM does. FlashAttention-3 lists it as 80 GiB, which is 85.9 GB: 1,120 GB is then 13.04 accelerators’ worth, so fourteen devices are still needed.

### Sharding the state across data-parallel ranks

Plain data parallelism replicates all 16 bytes per parameter on every rank. Sharding removes the replication: with $p$ data-parallel ranks, the optimiser state, then the gradients, then the weights can each be split into $p$ parts, with each rank updating only its part and gathering the rest when needed. This is the scheme of ZeRO, which shards the 16 bytes in three stages: optimizer state partitioning, with a 4× memory reduction and the same communication volume as data parallelism [Rajbhandari et al. 2019, Section 1 Extended Introduction], adding gradient partitioning, an 8× reduction at the same volume [Rajbhandari et al. 2019, Section 1 Extended Introduction], and adding parameter partitioning, where memory reduction is linear with the data-parallel degree [Rajbhandari et al. 2019, Section 1 Extended Introduction]. PyTorch’s fully sharded data parallelism (FSDP) is motivated by the ZeroRedundancyOptimizer technique from DeepSpeed but with a revised design and implementation [Zhao et al. 2023, 1. Introduction]. Their communication costs are discussed in §4 and Part 4, their implementations in 1.3. Per rank, in bytes,

$$
\text{stage 1: } \Big(2 + 2 + \tfrac{12}{p}\Big)N,\qquad
\text{stage 2: } \Big(2 + \tfrac{2+12}{p}\Big)N,\qquad
\text{stage 3: } \tfrac{16}{p}\,N .
$$

The 4× and 8× of the stage descriptions are the limits of the first two expressions for large $p$ ($16/4$ and $16/2$). The formulas reproduce ZeRO’s own table, which for a 7.5B model at a data-parallel degree of 64 lists 31.4, 16.6 and 1.88 GB per device [Rajbhandari et al. 2019, Table 1]. The expressions give 31.4, 16.6 and 1.875 GB (our arithmetic). For the 70B example with data parallelism alone over $p = 64$ ranks: 1,120 GB unsharded, 293 GB at stage 1, 155 GB at stage 2, and 17.5 GB at stage 3 (our arithmetic). Whether a stage fits depends also on the activations and on tensor parallelism, which divides both. The combined account follows the next subsection (Figure 2).

### Activations

Activations are the intermediate tensors the backward pass needs. Korthikanti et al. derived how much a standard transformer layer stores: summing the memory required for attention, MLP, and the layer-norms, the memory required to store the activations for a single layer [Korthikanti et al. 2022, Section 4.1 Activations Memory Per Transformer Layer] is

$$
s\,b\,h\left(34 + 5\,\frac{a\,s}{h}\right)\ \text{bytes},
$$

with sequence length $s$, micro-batch $b$, hidden size $h$, and $a$ heads, when no model parallelism is used (Korthikanti et al. 2022). The derivation assumes that activations are stored in a 16-bit floating point format, 2 bytes per element, except the dropout masks, which need a single byte per element [Korthikanti et al. 2022, Section 4 Activation Memory], and a GeLU feed-forward block whose two linear layers store their inputs with size $2sbh$ and $8sbh$ [Korthikanti et al. 2022, Section 4.1 Activations Memory Per Transformer Layer]. The second term, quadratic in $s$, is the attention scores and their softmax and dropout mask. *Selective recomputation* drops it by recomputing the attention scores in the backward pass, which for GPT-3 and MT-NLG introduces only 2.7% and 1.6% FLOPs overhead [Korthikanti et al. 2022, Section 5 Selective Activation Recomputation]. *Sequence parallelism*, combined with tensor parallelism, splits the remaining activations along the sequence so that the per-layer memory is the figure without parallelism divided by the tensor-parallel size [Korthikanti et al. 2022, Section 4.2 Model Parallelism, ‘4.2.2 Sequence Parallelism’] $t$. With both, the total over $L$ layers is $34\,s\,b\,h\,L/t$ bytes (Korthikanti et al. 2022). MLSYSIM implements the same bounds as $34\,sbh$ bytes per layer with selective recomputation; $34\,sbh+5as^{2}b$ without [Reddi 2026, Section 4.1 Node (Single-Accelerator Resources)].

**Worked numbers.** Assume a 70B-class shape of $L = 80$ layers, $h = 8192$ and $a = 64$ heads (close to published 70B models, with $12Lh^2 \approx 64\times10^9$ parameters in the layers), and one sequence of $s = 4096$ tokens. Per layer, $sbh = 3.4\times10^7$ and $5as/h = 160$, so activations take $3.4\times10^7\cdot(34 + 160) \approx 6.5$ GB per layer and 521 GB for 80 layers. Selective recomputation reduces this to $34\,sbh \approx 1.14$ GB per layer, 91 GB in all, and with tensor and sequence parallelism of degree $t = 8$, 11.4 GB per accelerator. Without sequence parallelism, tensor parallelism alone leaves part of each layer unsplit, because the input activations to these blocks are not parallelized [Korthikanti et al. 2022, Section 4.2 Model Parallelism, ‘4.2.1 Tensor Parallelism’]. With selective recomputation the per-layer memory is then $sbh(10 + 24/t)$ [Korthikanti et al. 2022, Table 2], about 0.44 GB per layer and 35 GB for 80 layers at $t = 8$, three times as much (our arithmetic). These numbers keep Korthikanti et al.’s constants, which assume dropout and a GeLU feed-forward block of width $4h$. Models without dropout, with grouped-query attention, or with gated feed-forward layers have different constants, and attention kernels such as FlashAttention do not store the $s \times s$ score matrices at all. With pipeline parallelism the 11.4 GB still applies to the first stage, which must still store an equivalent of $L$ layers of activations [Korthikanti et al. 2022, Section 5 Selective Activation Recomputation]. The full derivation, sequence parallelism, and the choice of what to recompute belong to Part 4.

**Static state and activations in one configuration.** With data parallelism alone ($t = 1$), activations with selective recomputation take 91 GB per accelerator, more than the 80 GB capacity at any sharding stage: even stage 3 totals $17.5 + 91 \approx 109$ GB. Full recomputation or tensor parallelism is needed. Take instead $t = 8$ tensor and sequence parallelism inside each node and $p = 64$ data-parallel copies of that group, 512 accelerators in all. Tensor parallelism divides the weights, gradients, and optimiser state by 8 as well as the activations, so per accelerator the static state is 140 GB unsharded and 36.6, 19.4 and 2.2 GB at stages 1, 2, and 3, and activations add 11.4 GB: totals of 151, 48, 31, and 13.6 GB (our arithmetic, Figure 2). In this configuration stage 1 already fits. Stages 2 and 3 buy room for longer sequences or larger micro-batches, at the communication cost of §4, where stage 3 adds an all-gather of the weights in every forward and backward pass.

Recomputing everything instead of storing it costs compute: full recomputation comes at the cost of an extra forward pass, which can introduce as much as 30-40% computational time overhead [Korthikanti et al. 2022, Section 5 Selective Activation Recomputation], a range the Ultra-Scale Playbook repeats (up to 30-40% [Hugging Face, Ultra-Scale Playbook, ¶68]) (Hugging Face, Ultra-Scale Playbook). In Korthikanti et al.’s measurement on one layer of a 22B model, the overhead is 7% vs 39% [Korthikanti et al. 2022, Section 6.2 Execution Time per Layer] for selective against full recomputation, and on a 530B model on 2,240 A100 GPUs the two techniques raised Model Flops Utilization to 54.2%, from 42.1% with recomputation [Korthikanti et al. 2022, Abstract]. Recomputed FLOPs count towards hardware utilisation but not towards model utilisation (§5).

**Figure 2.** Memory per accelerator for training the 70B example with mixed-precision Adam, by sharding stage, against the 80 GB capacity of an H100 (dashed), on a linear axis clipped at 200 GB. One configuration: tensor and sequence parallelism of degree $t = 8$ times $p = 64$ data-parallel copies, 512 accelerators, one 4,096-token sequence per copy, selective recomputation. Per accelerator the static state is 140 GB unsharded and 36.6, 19.4 and 2.2 GB at stages 1, 2, and 3. Activations add 11.4 GB, for totals of 151, 48, 31, and 13.6 GB, so stages 1 to 3 fit. *Try:* set $t = 1$ to see that activations alone exceed the capacity, change $p$, switch between 16 and 20 bytes per parameter, and turn selective recomputation off to see the quadratic attention term. *Simplified:* our arithmetic for an assumed shape ($L = 80$, $h = 8192$, $a = 64$), the activation formula is for a standard transformer layer, and communication buffers, fragmentation, and the framework’s own memory are not shown.

### Inference memory

In inference there are no gradients or optimiser states. The weights take $eN$ bytes (140 GB for the 70B example in BF16, 70 GB in FP8) and the KV cache $b\,s\,\kappa$ bytes. With the 327,680 bytes per token used in §2, a batch of 64 sequences of 4,096 tokens needs $64\cdot 4096\cdot 327{,}680 \approx 86$ GB of KV cache, more than half the weights. A mixture-of-experts model must hold all its parameters although only the active ones are used per token: DeepSeek-V3’s 671B parameters would occupy 671 GB at one byte per parameter, for 37B parameters of compute per token. How that memory is allocated matters as much as its size: allocated in contiguous chunks of the maximum length, this memory can be significantly wasted by fragmentation and redundant duplication, limiting the batch size [Kwon et al. 2023, Abstract]. PagedAttention allocates the KV cache in fixed-size blocks, reaching near-zero waste in KV cache memory [Kwon et al. 2023, Abstract] and, through the larger batches this allows, 2-4× higher throughput at the same latency [Kwon et al. 2023, Abstract] than the systems it was compared with (Kwon et al. 2023). How serving systems allocate and share KV-cache memory, and how they split prefill and decode across machines, is Part 7.

## 4. Communication bounds

**In short.** Every message between accelerators costs a fixed start-up delay plus a time per byte. Small messages are dominated by the delay, large ones by the bandwidth. The standard collective algorithms pass data around a ring of accelerators. Their bandwidth cost hardly changes as the ring grows, but their delay grows with every accelerator added. Splitting a model more finely shrinks each accelerator’s arithmetic but not, or not as fast, the data it must exchange, so at some point communication sets the step time. A strong-scaling experiment on a 175B model shows this: at a fixed batch size, the fraction of peak compute reached falls, roughly, as accelerators are added.

### The alpha–beta model

The simplest cost model for a message of $M$ bytes between two ranks is

$$
T(M) = \alpha + M\,\beta ,
$$

where $\alpha$ is a fixed latency per message (software start-up, synchronisation, the link’s own delay) and $\beta$ is the time per byte, the inverse of the link bandwidth. This is Hockney’s model. PCCL, a synthesiser of collective algorithms, states it as the $\alpha$-$\beta$ model estimates the transfer time of a link as $\alpha+(m\times\beta)$ [Won et al. 2026a, 4.6. Heterogeneous Networks]. Thakur, Rabenseifner, and Gropp used it to analyse and select the collective algorithms of MPICH, and Patarasuk and Yuan proved the bandwidth optimality of ring all-reduce. Both papers are the canonical references for the formulas below, which we take here from later statements of them.

### Ring collectives

In a ring all-gather over $p$ ranks, each rank starts with one share of $M/p$ bytes and, in each of $p-1$ steps, passes one share to its neighbour. Each step costs $\alpha + (M/p)\beta$, so

$$
T_{\text{all-gather}} = T_{\text{reduce-scatter}} = (p-1)\,\alpha + \frac{p-1}{p}\,M\,\beta ,\qquad
T_{\text{all-reduce}} = 2(p-1)\,\alpha + 2\,\frac{p-1}{p}\,M\,\beta .
$$

The reduce-scatter has the same pattern with an addition at each step, and the all-reduce is one of each. MLSYSIM writes the all-reduce exactly so, $T_{\text{ring}}=\frac{2(N-1)}{N}\cdot\frac{M}{B_{\text{link}}}+2(N-1)\cdot\alpha$ [Reddi 2026, Section 4.4 Fleet (Multi-Node Coordination)] with $N$ ranks (Reddi 2026). Pope et al. derive the bandwidth term from the communication pattern, for an all-gather over $K$ partitions, where each chip produces an output of size $D$, chunks of size $\frac{D}{K}$ transferred over $(K-1)$ interconnect links [Pope et al. 2022, A.1 Cost of all-gather/reduce-scatter], and note that the total communication time for an all-reduce is $T_{\textrm{comm(all-reduce)}}=2\times T_{\textrm{comm(all-gather)}}$ [Pope et al. 2022, A.1 Cost of all-gather/reduce-scatter].

Two properties follow. The bandwidth term approaches $2M\beta$ as $p$ grows: each rank sends and receives about twice the buffer whatever the group size, which is why ring all-reduce is bandwidth-optimal. The latency term grows linearly in $p$. Trees cut the number of steps to about $\log_2 p$ at some cost in bandwidth. Recursive halving for the reduce-scatter followed by recursive doubling for the all-gather needs $2\log_2 p$ steps and keeps the ring’s bandwidth term, but it requires a power-of-two group and can suffer link contention on some topologies (our summary of the standard analysis of these algorithms). Libraries choose between algorithms by message size and group size.

**Worked numbers.** Take $p = 8$ ranks, $\alpha = 5\ \mu\text{s}$ per step and links of 100 GB/s ($\beta = 10^{-11}$ s per byte), illustrative values of the order of an intra-node fabric. A 1 MB all-reduce costs $2\cdot 7\cdot 5 = 70\ \mu$s of latency and $2\cdot\tfrac{7}{8}\cdot 10^{6}\cdot 10^{-11}$ s $= 17.5\ \mu$s of transfer: latency-bound. A 1 GB all-reduce costs the same 70 μs of latency and 17.5 ms of transfer: bandwidth-bound. The two terms are equal at

$$
M^{*} = \frac{p\,\alpha}{\beta},
$$

4 MB here (our arithmetic). Gradient buckets, tensor-parallel activations, and expert-parallel token batches are sized with this crossover in mind.

**Figure 3.** Ring all-reduce time against buffer size $M$ (log–log), split into its latency term $2(p-1)\alpha$ (flat) and bandwidth term $2\frac{p-1}{p}M\beta$ (slanted), for two tiers: a scale-up link and a slower scale-out link. At $p = 8$, $\alpha = 5\ \mu$s and 100 GB/s the terms cross at $M^* = 4$ MB. *Try:* raise $p$ and see the latency term and the crossover grow while the bandwidth term barely moves. Switch to the scale-out tier. *Simplified:* illustrative constants, not measurements of one fabric, one link per rank, no contention, no protocol switching, and the grey curve is a non-pipelined binary tree, $2\lceil\log_2 p\rceil(\alpha + M\beta)$ (our model): it has fewer latency steps than the ring but sends the whole buffer at every level, so it is faster only for small buffers (below about 0.9 MB at $p = 8$ on the scale-up tier). Pipelined tree variants reduce this bandwidth penalty and are not shown.

#### Measured constants and the limits of the model (research level)

The constants are measured, not read from a data sheet. ROCm InferaSim, a performance model for planning LLM serving on AMD accelerators, fits $T = \alpha + M/B_{\mathrm{link}}$ per collective (its $t = \alpha + m/B$, with $B_{\mathrm{link}} = 1/\beta$ the link bandwidth) on AMD MI355X systems. Inside a node its custom all-reduce has $\alpha$ of 4.9–11.0 μs and $B$ of 56–123 GB/s [Raina et al. 2026, Table 5], and across two nodes send/recv has $\alpha$ = 44 μs and 45 GB/s [Raina et al. 2026, Table 5]. These constants describe a whole collective, $T = \alpha + M/B_{\mathrm{link}}$, not one ring step, so they cannot be put into the per-step formula above without knowing the algorithm. The model’s main weakness is the boundary between regimes. NCCL, NVIDIA’s collective communication library, chooses an algorithm and protocol for each call from an analytic cost model of this kind. Calling each algorithm–protocol pair an *arm*, NCCL-BOT, a tuner that learns NCCL’s choice from measured latencies, compared NCCL’s automatic choice (AUTO) with a *forced-arm sweep* that runs every arm and measures it. On one H100 campaign AUTO picks the measured-best arm on about 80% of contexts [Shteingart et al. 2026, Section 3 Failure mode: on forced arms, AUTO is usually exact, with a thin tail], and where it loses more than 10%, the forced-arm sweep measures a protocol or algorithm crossover at a different message size than the cost model predicts [Shteingart et al. 2026, Section 3 Failure mode: on forced arms, AUTO is usually exact, with a thin tail, ‘Where t…]. ASTRA-sim’s authors make the same point analytically: with $\alpha$–$\beta$ costs, where the protocols cross over depends on the assumed link latency, and improper latency modeling can lead to wrong design conclusions [Won et al. 2026b, 3.2. Fine-Grained GPU Modeling].

### Communication by form of parallelism

Each form of parallelism has its own communication account (Part 4 treats them fully):

- *Data parallelism* all-reduces the gradients once per step: $M = eN$, 140 GB for the 70B example in BF16. Over $p = 64$ ranks at an assumed 50 GB/s per rank (an illustrative scale-out figure), the bandwidth term alone is $2\cdot\tfrac{63}{64}\cdot 140\ \text{GB} / 50\ \text{GB/s} \approx 5.5$ s per step, to be hidden behind the backward pass. ZeRO stage 3 replaces it with a reduce-scatter of the gradients and an all-gather of the weights in both the forward and the backward pass: three terms of $\frac{p-1}{p}M\beta$ instead of the all-reduce’s two. ZeRO’s authors count the same: stages 1 and 2 need a reduce-scatter and an all-gather, $\Psi+\Psi=2\Psi$, exactly the same as the baseline [Rajbhandari et al. 2019, Section 7.2 ZeRO -DP Communication Volume, ‘7.2.1 Communication Volume with P o ​ s + g P…], while stage 3 needs $3\Psi$, which is 1.5x compared to the baseline [Rajbhandari et al. 2019, Section 7.2 ZeRO -DP Communication Volume, ‘7.2.2 Communication Volume with P o ​ s + g +…].
- *Tensor parallelism* as introduced in Megatron-LM splits the two matrix multiplies of each attention and feed-forward block so that a layer needs only two all-reduces in the forward path and two in the backward path [Shoeybi et al. 2019, Section 3 Model Parallel Transformers], on activations rather than weights, each of $b\,s\,h\,e$ bytes: 67 MB per all-reduce for one 4,096-token sequence at $h = 8192$. These sit on the critical path of every layer, which is why tensor parallelism is kept inside the fast scale-up domain (1.2). Adding sequence parallelism (§3) replaces the four all-reduces [Korthikanti et al. 2022, Section 4.2 Model Parallelism, ‘4.2.2 Sequence Parallelism’] with four all-gathers and four reduce-scatters at the same volume, since a ring all-reduce is composed of two steps: a reduce-scatter followed by an all-gather [Korthikanti et al. 2022, Section 4.2 Model Parallelism, ‘4.2.2 Sequence Parallelism’].
- *Expert parallelism* sends tokens to experts with all-to-all, which MLSYSIM prices as $T_{\text{a2a}}=\frac{(N-1)}{N}\cdot\frac{M}{B_{\text{link}}}+(N-1)\cdot\alpha$ [Reddi 2026, Section 4.4 Fleet (Multi-Node Coordination)]. Its real cost depends on routing imbalance and on the scale-up to scale-out ratio. DeepSeek-V3’s training cluster had NVLink at 200GB/s (about 160GB/s achievable) and 50GB/s per 400Gbps IB NIC, with 40GB/s used as effective bandwidth [Zhao et al. 2025a, 4.3. Model Co-Design: Node-Limited Routing], a ratio of about 4:1 around which its expert routing was designed (Zhao et al. 2025a) (1.2, Part 4).

**Hierarchical collectives.** A two-level all-reduce first reduces inside each node over the fast links, then across nodes over the slow ones. MLSYSIM notes that after the intra-node reduce-scatter, each lead GPU holds $M/n_{\mathrm{node}}$ of the reduced result; the inter-node phase therefore operates on $M/n_{\mathrm{node}}$, not the full $M$ [Reddi 2026, Section 4.4 Fleet (Multi-Node Coordination)], with $n_{\mathrm{node}}$ accelerators per node (MLSYSIM’s $G$).

### Communication as accelerators are added

Splitting a fixed problem over more accelerators divides the compute and the weight traffic per accelerator, but not always the communication. Pope et al. state the general pattern, the time needed for chip-to-chip communication decreases less quickly (or not at all) with the number of chips used, so it becomes an increasingly important bottleneck [Pope et al. 2022, Section 2.1 Expected tradeoffs and challenges]. MegaScale, a production system for training LLMs on more than 10,000 GPUs, measured it in a strong-scaling experiment, in which it evaluated the training performance of a 175B model by increasing the number of GPUs and maintaining a constant batch size [Jiang et al. 2024, Section 6.1 Training Performance] (3,072 to 12,288 GPUs, batch 6,144): the MFU of MegaScale decreases from 59.1% to 55.2% [Jiang et al. 2024, Section 6.1 Training Performance], though not monotonically (59.1%, 57.3% and 54.9% at 3,072, 6,144 and 8,192 GPUs [Jiang et al. 2024, Table 2], then 55.2% at 12,288), which its authors explain as expected since the batch size is fixed and the computation-to-communication ratio decreases with more GPUs [Jiang et al. 2024, Section 6.1 Training Performance]. The batch cannot simply be raised to compensate, since it is constrained by convergence effects and cannot be indefinitely scaled with the number of GPUs [Jiang et al. 2024, Section 6.1 Training Performance].

#### One-dimensional and two-dimensional weight-stationary layouts (research level)

Pope et al. give a worked case of how the layout changes the communication bound. We write their quantities in this lecture’s symbols: $b$ sequences of length $s$ and width $h$ (their $B$, $L$, $E$), a feed-forward width $h_{\mathrm{ff}}$ (their $F$) and $p$ chips (their $n$). With each $h\times h_{\mathrm{ff}}$ feed-forward weight matrix split along one axis over the $p$ chips (one-dimensional weight-stationary, as in Megatron), each chip all-gathers and reduce-scatters full activations of $b\,s\,h$ elements, and the communication time is $2\,b\,s\,h$ divided by the network bandwidth [Pope et al. 2022, Section 3.2 Partitioning the feedforward layer, ‘Details’], independent of $p$. Splitting along both axes on a torus of $X\times Y\times Z$ chips gives $T_{\mathrm{comm}} = \frac{2\,b\,s}{\text{network bandwidth}}\left(\frac{h}{X}+\frac{h_{\mathrm{ff}}}{YZ}\right)$ [Pope et al. 2022, A.2 Details for communication time calculations, ‘A.2.1 Feedforward layer, 2D weight-stat…], minimised for $h_{\mathrm{ff}} = 4h$ with $X=0.5\sqrt{p}$ and $YZ=2\sqrt{p}$ [Pope et al. 2022, Section 3.2 Partitioning the feedforward layer, ‘Details’], which gives $8\,b\,s\,h/(\sqrt{p}\cdot\text{network bandwidth})$ (Pope et al. 2022). The ratio of the two is $\sqrt{p}/4$: the two-dimensional layout wins for $p > 16$ chips, by a factor of 2 at 64 chips (our arithmetic). In their benchmarks, NVIDIA’s FasterTransformer inference library achieves a maximum of 33% MFU with 32-way tensor parallelism, compared to 46% MFU in its 16-way configuration [Pope et al. 2022, Section 5 FasterTransformer Benchmarks], while Pope et al.’s implementation is able to scale up to 64-way tensor parallelism while still achieving 44% MFU [Pope et al. 2022, Section 5 FasterTransformer Benchmarks] on TPU v4. The comparison spans different hardware and implementations. It illustrates the bound but does not isolate it.

## 5. Utilisation: MFU and HFU

**In short.** Model FLOPs utilisation (MFU) compares the useful arithmetic a run performs per second, counted from the model alone, with the accelerators’ peak. It ignores how the run got there, so recomputation, padding, and idle time all lower it. Hardware FLOPs utilisation (HFU) counts every operation actually executed, recomputation included, and is therefore higher. Published large training runs report MFUs of 38–43% (Llama 3 405B), 46% (PaLM 540B), and 54% (a 530B model with selective recomputation), and a strong-scaling benchmark of a 175B model reached 55–59% (MegaScale). Serving at small batch sizes is far lower, because decoding is memory-bound. An MFU figure means little unless the peak it is divided by, and its number format, are stated.

### Definitions

Pope et al. define MFU as the ratio of the observed throughput to the theoretical maximum throughput if the benchmarked hardware setup were operating at peak FLOPS with no memory or communication overhead [Pope et al. 2022, Section 2 Inference Cost Tradeoffs]. For training with the $6N$ rule,

$$
\mathrm{MFU} = \frac{6\,N\,(\text{tokens per second})}{p\cdot P},\qquad
\mathrm{HFU} = \frac{(\text{FLOPs executed per second, recomputation included})}{p\cdot P},
$$

over $p$ accelerators of peak $P$. At a stated peak and precision, MFU depends only on the model and the throughput, so it compares implementations fairly. HFU says how busy the arithmetic units were. Both terms come from the PaLM paper, whose authors observed that most previous reported numbers on accelerator efficiency for language models use a metric we call hardware FLOPs utilization (HFU) [Chowdhery et al. 2022, Section 4.1 Training Efficiency] and proposed MFU in its place. In their definition the theoretical maximum throughput only accounts for the required operations to compute the forward+backward passes, and not rematerialization [Chowdhery et al. 2022, Section 4.1 Training Efficiency]. Their numerator includes the attention FLOPs of §2, $6N + 12\,L\,a\,d_{\mathrm{head}}\,s$ per token in the symbols of §2, where the formula above uses $6N$ alone.

PaLM 540B trained at 238.3K tokens per second [Chowdhery et al. 2022, Appendix B Compute Usage and Environmental Impact] on 6,144 TPU v4 chips of 275 TFLOP/s peak, which gives an MFU of 45.7% without self-attention ($238.3\times 6\times 540/(275\times 6144)$) or 46.2% with it [Chowdhery et al. 2022, Appendix B Compute Usage and Environmental Impact], against an analytically computed hardware FLOPs utilization, which includes rematerialization FLOPs, of 57.8% [Chowdhery et al. 2022, Appendix B Compute Usage and Environmental Impact]. The gap is the rematerialised forward work: in PaLM’s layout the rest of the activations are rematerialized during the backward pass [Chowdhery et al. 2022, Section 4 Training Infrastructure]. A later analysis also attributes the gap to the cross-pod gradient reduction [Reddi 2026, Section 6.1 Empirical Anchors]. Since communication adds no FLOPs to the HFU numerator, communication time lowers MFU and HFU alike and does not explain their difference.

### Reported values

| Run | Setting | MFU |
|:---|:---|---:|
| PaLM 540B training | 6,144 TPU v4 | 46.2% (HFU 57.8%) |
| GPT-3-style 530B training (Korthikanti et al., §3) | 2,240 A100 | 54.2% (42.1% with full recomputation) |
| Llama 3 405B training | 8,192 H100, 8K context | 43% |
| Llama 3 405B training | 16,384 H100, 8K context | 41% |
| Llama 3 405B training | 16,384 H100, 131K context | 38% |
| MegaScale 175B, strong-scaling experiment | 3,072 → 12,288 GPUs, batch 6,144 | 59.1% → 55.2% |
| PaLM 540B prefill (Pope et al.) | 64 TPU v4, large batch | 76% |

Llama 3 reports an overall BF16 Model FLOPs Utilization of 38-43% [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.2 Parallelism for Model Scaling’] and attributes the slight drop in MFU to 41% on 16K GPUs [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.2 Parallelism for Model Scaling’] to a smaller batch per data-parallel group (Grattafiori et al. 2024). Its table also gives throughput per GPU of 430, 400 and 380 TFLOP/s at 43%, 41% and 38% MFU [Grattafiori et al. 2024, Table 4], so the peak it divides by can be recovered: $430/0.43 = 1000$, $400/0.41 \approx 976$, $380/0.38 = 1000$ TFLOP/s, consistent with the H100’s BF16 dense peak of 989 TFLOP/s if both columns are rounded: $400/989 = 40.4\%$, so the 41% row needs a throughput between about 401 and 405 TFLOP/s before rounding (our arithmetic). Pope et al.’s 76% is during large-batch-size processing of input tokens [Pope et al. 2022, Abstract]: a prefill figure, reached when the communication overhead is almost negligible [Pope et al. 2022, Section 4.1 Partitioning feedforward layer]. The same abstract’s 29 ms per token is low-batch decode with int8 weights, a different operating point.

**Worked example: training time.** At Llama 3’s reported 400 TFLOP/s per GPU on 16,384 GPUs, its budget of $3.8\times10^{25}$ FLOPs takes $3.8\times10^{25} / (16{,}384\cdot 4\times10^{14}) \approx 5.8\times10^{6}$ s, about 67 days of uninterrupted pre-training (our arithmetic: the real run also had stages at other scales and interruptions, Part 5).

**Worked example: DeepSeek-V3’s implied utilisation.** DeepSeek-V3’s pre-training on 14.8T [DeepSeek-AI et al. 2024b, Section 4.1 Data Construction] tokens took 2,664K H800 GPU-hours, as part of 2.788M GPU hours for its full training [DeepSeek-AI et al. 2024b, Section 1 Introduction]. At the reported 250 GFLOPs per token, that is $3.7\times10^{24}$ FLOPs in $9.6\times10^{9}$ GPU-seconds, about 386 TFLOP/s per GPU. The H800 is built on the Hopper architecture, similar to the H100 [Zhao et al. 2025a, 4.1. Current Hardware Architecture], with reduced FP64 and NVLink bandwidth [Zhao et al. 2025a, 4.1. Current Hardware Architecture]. Assuming the H100’s BF16 dense peak of 989 TFLOP/s, the implied MFU is 39%. In DeepSeek-V3 the majority of core computation kernels, i.e., GEMM operations, are implemented in FP8 [DeepSeek-AI et al. 2024b, Section 3.3 FP8 Training, ‘3.3.1 Mixed Precision Framework’], while the embedding module, the output head, MoE gating modules, normalization operators, and attention operators [DeepSeek-AI et al. 2024b, Section 3.3 FP8 Training, ‘3.3.1 Mixed Precision Framework’] keep BF16 or FP32 (DeepSeek-AI et al. 2024b). The FP8 dense peak on Hopper is commonly given as twice the BF16 rate. Against it the same throughput is about 20% (our arithmetic, and the FP8 peak is not checked against a primary source here, see 1.2). The same run thus has an MFU of 39% or 20% depending on the denominator, and for a run that mixes precisions neither is the obvious choice: a peak weighted by each format’s share of the FLOPs would fall in between. Utilisation figures are comparable only at a stated precision (§8).

#### Limits of MFU (research level)

MFU is measured over steps that ran. Time lost to failures, restarts and checkpointing is outside it. The fraction of wall-clock time spent on useful steps is the subject of goodput and effective training time (1.4, Part 5). MegaScale found that a minor fraction of machines (approximately 0.5%) exhibit substantially slower performance during training, thereby hindering overall training progress [Jiang et al. 2024, Section 5.1 Performance Diagnosis with CUDA Event Monitor]: a synchronous step runs at the speed of its slowest rank, which no per-accelerator bound captures. And because MFU’s numerator is the model’s FLOPs, a change that removes work (a smaller KV cache, fewer recomputed layers) can lower MFU while making training faster. MLSYSIM’s planning ranges for its efficiency factor $\eta$, the achieved fraction of peak FLOP/s, reflect the spread: $\eta\approx 0.30$–$0.45$ for large-scale training, $\eta\approx 0.50$–$0.60$ for highly optimized GEMM-heavy workloads, and $\eta<0.10$ for memory-bound inference decode [Reddi 2026, Section 4.1 Node (Single-Accelerator Resources)].

## 6. Accuracy of bounds and simulators against measurement

**In short.** Bounds computed from peak rates are always optimistic (by about a factor of two in the serving example of §2, and by 1.7 to 2.6 times for training runs at 38–59% MFU), and they are blind to effects that depend on what happens over time: queues forming as load rises, the KV cache filling, slow machines, and how much communication hides behind computation. Tools that add measured kernel times and simulate the system step by step get within about 5 to 15% of measurements in their own validations, but mostly on the hardware they were calibrated on, and their errors grow near full load and on hardware they have not seen.

Tools for predicting performance fall into three groups: closed-form analytical models (rooflines with efficiency factors), models that combine profiled operator times with analytical laws, and discrete-event simulators that replay the schedule of a whole system, sometimes down to network packets. ASTRA-sim 2.0 is an example of the last kind for training: it supports arbitrary model parallelization strategies via a graph-based training-loop implementation [Won et al. 2023, Abstract] on multi-dimensional heterogeneous topologies with analytical performance estimates [Won et al. 2023, Abstract]. All report accuracy against measurements, but on different hardware, workloads, and metrics. The numbers below are each tool’s own validation unless said otherwise, and they are not directly comparable.

**Error metrics and latency terms.** Errors below are mostly mean absolute percentage errors (MAPE), the average of $|{\text{predicted}} - {\text{measured}}|/{\text{measured}}$, or the symmetric variant (sMAPE), which divides by the mean of the two. For serving, time to first token (TTFT) is the delay until a request’s first output token, time per output token (TPOT) the interval between later ones, and P90 or P95 the 90th or 95th percentile of a latency over requests. GenZ and Calculon are analytical performance models and vTrain a profile-calibrated training simulator. They appear here only through other papers’ comparisons.

### Accuracy of plain roofline estimates

Two studies measure how far a plain roofline is from reality, and a third points to a cost that rooflines omit. BLIS, a serving simulator, ran its own pipeline with a roofline step model scaled by fixed utilisation factors and found that the roofline configuration systematically under-predicts latency [Guhathakurta et al. 2026, 4.4. Ablations], with time-to-first-token errors above 100% on most models [Guhathakurta et al. 2026, 4.4. Ablations] (an absolute error above 100% cannot come from under-prediction alone, so some of those predictions overshoot, and the paper does not separate the two). Its authors note that steady-state analysis, which assumes a fixed or average batch [Guhathakurta et al. 2026, 2.2. Why Modeling Is Hard: Coupled Dynamics] misses the coupling between requests under continuous batching, and that closed-form estimators ignore continuous batching, KV-cache pressure, or queueing [Guhathakurta et al. 2026, 2.3. Existing Approaches]. ROCm InferaSim points to a fixed per-step cost that rooflines omit: ignoring it and naively halving a measured four-GPU step time of DeepSeek-V4-Pro to predict eight-GPU performance gives a 44% median error [Raina et al. 2026, Section 1 Introduction]. For single matrix multiplies the roofline does better: RAPID-LLM reports that its operator model reduces the error on profiled A100 GEMMs from 6.1% for a naive roofline to 1.9% [Karfakis et al. 2025, 5.4. Component-level validation, ‘5.4.1. Operator-model ablation’]. The roofline is a good model of a large kernel and a poor model of a serving system.

For training, LM-SimBench, a benchmark of performance simulators, points to the overlap problem. For vTrain on a small model (Qwen1.5-1.8B at 8K tokens on Ascend 910B3 NPUs), its component diagnostics give the prediction of non-overlapped communication time 136.20% [Dong et al. 2026a, Section 6.2 Diagnosis with Intermediate Profiles, ‘Communication’] symmetric error (Dong et al. 2026a). Separately, on six test configurations of the same model, vTrain’s iteration time was within 1.86% (table below). The two results are not on the same runs, so they do not show the errors cancelling. They caution that a simulator accurate on iteration time can still be far off in its communication breakdown, which is where the max-versus-sum bracket of §1 places the uncertainty.

### Reported accuracy of models and simulators

| Tool | Method | Validation setting | Reported error |
|:---|:---|:---|:---|
| MLSYSIM | analytical, per-anchor efficiency | 7 published anchors (Llama 3, PaLM, Llama-2-70B decode) | within reported ranges; PaLM MFU 43% vs 46.2% |
| LLMCompass | analytical hardware template | A100, TPUv3, MI210 | 4.1% inference, 10.4% per operator |
| RAPID-LLM | operator models, network backend | 124 A100/H100 cases (31 used for calibration) | 10.0% MAPE overall; 5.4% on 28 H100 inference cases |
| Vidur | profiling + random forests, discrete events | 4 models, 3 datasets | P95 latency within 3.33% (static); up to 12.65% at 95% load (7B model only) |
| BLIS | learned roofline coefficients, discrete events | 36 single-instance vLLM runs, 3 GPU types | 6.7% median end-to-end MAPE; 15.7% on unprofiled A100 |
| SimAI | profiled kernels, packet-level network | A100/H100 clusters, up to 1,024 GPUs | collectives 2.3–3.9%; end to end within 4% |
| ROCm InferaSim | measured anchors + analytical laws | MI355X serving | median 8.1% TPOT, 13.6% TTFT |
| LM-SimBench (benchmark) | compares simulators | Ascend 910B3 (V100 for two small models) | vTrain 1.86%, Calculon 8.88% sMAPE on six configurations |

The table’s entries rest on these statements: MLSYSIM predicts an aggregate MFU of $0.93\times 0.42\approx 39.1\%$, within the reported 38–43% range [Reddi 2026, Section 6.1 Empirical Anchors] for Llama 3, and about 43%, within about 3 percentage points of the reported 46.2% [Reddi 2026, Section 6.1 Empirical Anchors] for PaLM, but each anchor uses its own efficiency $\eta$, which captures kernel utilization, stragglers, load imbalance, checkpointing pauses, and thermal throttling, effects that the analytical communication model does not represent [Reddi 2026, Section 6.1 Empirical Anchors]. Agreement is partly by construction. LLMCompass reports an average error rate of 0.69% and 7.5% [Zhang et al. 2023a, III-C Performance Model Validation] for prefill and decode (Zhang et al. 2023a). RAPID-LLM reports 10.0% MAPE across 124 evaluation cases [Karfakis et al. 2025, Abstract], of which only 31 out of the 124 total validation cases [Karfakis et al. 2025, 5.1. Methodology, ‘Hardware configuration’] were used for calibration, and a MAPE of 5.4% [Karfakis et al. 2025, 5.2. Inference validation, ‘5.2.2. H100 SXM systems’] on 28 H100 inference cases against 25.3% for GenZ (Karfakis et al. 2025). Vidur predicts even the tail latency (P95) with upto 3.33% error [Agrawal et al. 2024a, Section 7.2 Simulator Fidelity] on static workloads, but as we approach capacity point, any small deltas in prediction [Agrawal et al. 2024a, Section 7.2 Simulator Fidelity] grow through queueing, reaching up to 12.65% maximum error [Agrawal et al. 2024a, A.1 Impact of Request Arrival Rate on Fidelity for Dynamic Workloads] at 95% of capacity for LLaMA2-7B, where CPU overheads add error, and for larger models the simulator retains high fidelity even at 95% of maximum system capacity [Agrawal et al. 2024a, A.1 Impact of Request Arrival Rate on Fidelity for Dynamic Workloads]. BLIS reports 6.7% median E2E MAPE [Guhathakurta et al. 2026, 4.1. Experimental Setup], with 5.5% on H100 and 15.7% and 13.3% on the unprofiled [Guhathakurta et al. 2026, 4.2. Head-to-Head Comparison] A100 and L40S (Guhathakurta et al. 2026). SimAI reports collective-communication deviations of 3.9% and 2.3% [SimAI: Unifying Architecture Design and Performance Tuning f, Section 4.2 Precision of Communication Simulation] on A100 and H100 and an end-to-end gap that is less than 4% even under the scale of 1024 GPUs [SimAI: Unifying Architecture Design and Performance Tuning f, Section 4.4 Precision of End-to-end Simulation]. ROCm InferaSim reports median error 8.1% on TPOT, 8.8% on throughput and 13.6% on TTFT [Raina et al. 2026, Section 5.4 Fixed-length workloads]. LM-SimBench’s profiles cover 23 model settings [Dong et al. 2026a, Section 4 LM-SimBench Dataset] on Ascend NPUs, with paired NVIDIA V100 and Ascend measurements [Dong et al. 2026a, Section 4 LM-SimBench Dataset] only for two small models. There vTrain achieves 1.86% iteration-time sMAPE [Dong et al. 2026a, Section 6.1 Simulator Accuracy, Selection, and Cost, ‘Accuracy, selection, and cost’] against 8.88% for the analytical Calculon (Dong et al. 2026a).

#### Cross-checks between tools (research level)

When one tool is run outside the setting it was built for, errors are much larger than in its own validation. BLIS found that Vidur, run on its shipped profiles against a newer serving engine, had a time-to-first-token error that exceeds 10,000% because it emulates an older [Guhathakurta et al. 2026, 4.2. Head-to-Head Comparison] scheduler (Guhathakurta et al. 2026). ROCm InferaSim reports Vidur ported to MI355X at median errors of 34%, 40% and 40% on TTFT, TPOT and throughput [Raina et al. 2026, Section 6 Related Work]. RAPID-LLM reports LLMCompass at a MAPE of $97.9\%$ on the A100 suite [Karfakis et al. 2025, Appendix A Inference Tool Comparisons, ‘LLMCompass’] because it lacks grouped-query attention (Karfakis et al. 2025). SimAI measured ASTRA-sim’s collective deviations at 74.8% and 51.7% against its own 3.9% and 2.3% [SimAI: Unifying Architecture Design and Performance Tuning f, Section 4.2 Precision of Communication Simulation]. These are comparisons by one tool’s authors of a competitor, under their own setup. They show how much accuracy depends on matching the software and hardware being modelled, not which tool is best.

### Summary of the evidence

- Peak-rate bounds locate the bottleneck reliably (decode is bandwidth-bound, and large matrix multiplies are compute-bound) but in steady state understate time by tens of percent to a factor of two, more under load. Per-request latencies such as time to first token can be off by more than 100% in either direction.
- Models calibrated with measured kernel times and fitted latency terms reach errors of about 5–15% on the hardware and software they were calibrated on, in the authors’ own validations.
- Errors grow near saturation (queueing), on unprofiled hardware, and when the modelled scheduler differs from the real one. No study read here compares several tools on one shared, independent benchmark of frontier-scale training.

## 7. Summary and defaults

**In short.** Count operations and bytes, divide by the machine’s rates, and take the larger time as the floor and the sum as the ceiling. Add up bytes per parameter and per token to see what fits. Price each exchange as a fixed delay plus a time per byte. Expect measurements to fall short of these floors, and treat the size of the gap as a diagnosis, not a failure.

| Quantity | Rule | Running example |
|:---|:---|:---|
| Ridge point | $I^{*} = P/B$ | H100: 989/3.35 ≈ 295 FLOPs per byte |
| Matrix multiply | $W = 2mkn$, $Q = e(mk+kn+mn)$ | $k = n = 8192$: compute-bound above $m \approx 318$ tokens |
| Forward pass | $2N$ FLOPs per token | 70B: 140 GFLOPs per token |
| Training | $C \approx 6ND$ ($6N_{\mathrm{act}}D$ for MoE) | Llama 3: 6 · 405B · 15.6T ≈ 3.8 × 10²⁵ |
| Decode step | $I = 2Nb/(eN + bs\kappa)$ | $b = 1$: about 1 FLOP per byte; 20.9 ms floor on two H100s |
| Training state | 16 bytes per parameter (20 with FP32 gradients) | 70B: 1.12 TB; 17.5 GB per rank at ZeRO stage 3 over 64 |
| Activations | $sbh(34 + 5as/h)$ per layer | 6.5 GB per layer at $s = 4096$; 1.14 GB with selective recomputation |
| Ring all-reduce | $2(p-1)\alpha + 2\frac{p-1}{p}M\beta$ | latency-bound below $M^* = p\alpha/\beta$ |
| MFU | model FLOPs per second / peak | Llama 3: 38–43% (BF16); state the precision of the peak |

**Defaults for a first estimate.**

1.  Use the vendor’s dense peak at the precision actually used for the matrix multiplies, and say which.
2.  Compute both $\max$ and the sum of compute, memory, and communication time. Report the bracket, not one number.
3.  For training memory, start from 16 bytes per parameter, divide the sharded parts by the data-parallel degree, then add activations at the chosen recomputation policy and a margin for buffers.
4.  For serving, compute decode intensity including the KV cache at the target context. If its limit $2N/(s\kappa)$ is below the ridge point, more batching will not make decode compute-bound.
5.  For collectives, compute $M^{*}$. Below it, reduce the number of messages (bucketing, fewer steps). Above it, reduce bytes or use faster links.
6.  Expect the measured time to exceed the peak-rate bound: by about 2 times in the decode example of §2, by 1.7 to 2.6 times for large training runs at 38–59% MFU (§5), and by more under load or with stragglers. Use a calibrated simulator (§6) when the decision depends on the last 20%.

## 8. Open questions

- **A shared benchmark for performance models.** Each simulator reports accuracy on its own hardware, workloads, and metrics. No independent benchmark compares analytical models and simulators on the same frontier-scale training and serving runs. LM-SimBench is a step in this direction, on Ascend NPUs.
- **Overlap as a first-class quantity.** Bounds bracket the step time between the maximum and the sum of its parts, but which fraction of communication is hidden is hard to predict (§6). Models of overlap that transfer across hardware are missing.
- **Behaviour near saturation.** Serving latency near full load is dominated by queueing and KV-cache pressure, where small prediction errors grow quickly. Deterministic simulators state that they cannot predict deep overload.
- **The right denominator for utilisation.** MFU against a BF16 peak and against an FP8 or FP4 peak differ by factors of 2 to 4 for the same run. As training moves to lower precision, a convention for reporting utilisation across mixed-precision runs is needed.
- **Collective cost models at the regime boundary.** Production cost models pick algorithms well on most message sizes but misplace crossovers on some (§4). How to calibrate them online, per cluster, is open.

## 9. Check yourself

1.  Generating one token of the 70B BF16 model at batch size 1 on H100s: what is its arithmetic intensity, and by what factor is it below the ridge point?
2.  How much memory do the weights, gradients, and Adam state of a 7B model take in mixed precision, before activations? When is the answer 20 bytes per parameter instead of 16?
3.  MegaScale’s MFU fell from 59.1% to 55.2% as GPUs were added at a fixed batch size. Which term of the step time grew relative to the others, and why could the batch not simply be raised?
4.  For a $(b\times 8192)\cdot(8192\times 8192)$ BF16 matrix multiply, write $W$, $Q$, and $I$. At roughly which $b$ does it reach the H100 ridge point, and why is the answer a little above 295?
5.  Check Llama 3’s budget of $3.8\times10^{25}$ FLOPs against 405B parameters and about 15T tokens. How many days does it take on 16,384 GPUs at 400 TFLOP/s each?
6.  What does ZeRO stage 3 over 64 data-parallel ranks leave per rank of the 16 bytes per parameter of the 70B model? What does it cost in communication?
7.  A ring all-reduce over 8 ranks with $\alpha = 5\ \mu$s and 100 GB/s links: which term dominates for 1 MB and for 1 GB? At what size are they equal?
8.  Why does decoding at a 4,096-token context stay memory-bound however large the batch, for the 70B example with 327,680 bytes of KV cache per token? What would change it?
9.  DeepSeek-V3’s training throughput implies an MFU of about 39% or about 20%. What decides which, and which should be reported?
10. Name two effects that a steady-state roofline estimate of serving latency leaves out, and one study that measured the resulting error.

Answers

1.  $W = 2N = 1.4\times10^{11}$ FLOPs, $Q \ge 2N = 1.4\times10^{11}$ bytes, so $I \approx 1$. The ridge is about 295, so the step is about 300 times too low in intensity to be compute-bound. On two H100s the memory floor is 20.9 ms against 0.07 ms of compute.
2.  $16\times 7\times10^9 = 112$ GB. 20 bytes when the gradients are also kept or accumulated in FP32 (4 more bytes per parameter).
3.  Communication: at fixed batch, the compute per GPU falls with more GPUs while the communication per GPU does not fall as fast, so the computation-to-communication ratio drops. The batch size is limited by convergence. It cannot grow with the GPU count indefinitely.
4.  $W = 2\cdot b\cdot 8192^2$, $Q = 2(8192b + 8192^2 + 8192b)$, $I = 8192^2 b/(8192^2 + 2\cdot 8192 b)$. Setting $I = 295$ gives $b \approx 318$. It is above 295 because the input and output activations add bytes beyond the weight read.
5.  $6\cdot 405\times10^9\cdot 15\times10^{12} = 3.6\times10^{25}$, 4% below the budget, and with the paper’s exact 15.6T tokens, $6ND = 3.79\times10^{25}$, the budget itself. $3.8\times10^{25}/(16{,}384\cdot 4\times10^{14}) \approx 5.8\times10^6$ s, about 67 days.
6.  $16N/64 = 17.5$ GB per rank. Weights must be all-gathered before use in the forward and backward passes, and gradients reduce-scattered, so the step communicates about 1.5 times the data of plain data parallelism, and more often. Whether it fits depends on the activations: with data parallelism alone, one 4,096-token sequence needs 91 GB of activations even with selective recomputation, so no stage fits in 80 GB. With tensor and sequence parallelism of degree 8 as well, the static state is divided by 8 and stage 1 already fits (48 GB in total, §3).
7.  Latency $2\cdot7\cdot5 = 70\ \mu$s in both cases. Bandwidth term 17.5 μs for 1 MB (latency dominates) and 17.5 ms for 1 GB (bandwidth dominates). Equal at $M^* = p\alpha/\beta = 4$ MB.
8.  Each sequence reads its own KV cache, so bytes grow with the batch as fast as FLOPs do. The intensity approaches $2N/(s\kappa) \approx 104$ FLOPs per byte, below 295. Shorter contexts, smaller KV caches (fewer key–value heads, latent attention, quantised caches), or a machine with a lower ridge point would change it.
9.  The peak in the denominator: 989 TFLOP/s for BF16 gives about 39%, and the FP8 peak, about twice as high, gives about 20%. Most of the run’s matrix multiplies used FP8, but attention, embeddings, the output head, and gating stayed in BF16 or FP32, so the right denominator lies between the two peaks and is not defined by convention. The precision of the peak must be stated.
10. Queueing under continuous batching and KV-cache pressure (also stragglers and the fixed per-step cost). BLIS found that a roofline step model with fixed utilisation factors systematically under-predicts latency, with TTFT errors above 100% on most models (§6). Vidur’s own errors grew near capacity for its 7B model, a measure of how much queueing adds even for a simulator that models it.

## 10. Further reading

- Williams, Waterman, and Patterson, “Roofline: an insightful visual performance model for multicore architectures” (Communications of the ACM, 2009): the original statement of the roofline model of §1, with the ceilings that refine it.
- Pope et al., “Efficiently scaling transformer inference” (Pope et al. 2022): the clearest worked accounting of inference cost, from per-token FLOPs and the KV cache to the one- and two-dimensional layouts of §4.
- Korthikanti et al., “Reducing activation recomputation in large transformer models” (Korthikanti et al. 2022): the derivation of the activation-memory formula of §3 and the reasoning behind sequence parallelism and selective recomputation.
- Rajbhandari et al., “ZeRO: memory optimizations toward training trillion parameter models” (Rajbhandari et al. 2019): the memory and communication accounting behind the sharding stages of §3 and §4.
- Chowdhery et al., “PaLM: scaling language modeling with Pathways” (Chowdhery et al. 2022), Section 4.1 and Appendix B: where MFU and HFU are defined and computed step by step (§5).
- The Ultra-Scale Playbook (Hugging Face, Ultra-Scale Playbook): a practitioner’s walk through memory, parallelism and communication for training at scale, with measurements.

## References

- Agrawal et al. 2024a. Vidur: A Large-Scale Simulation Framework For LLM Inference. https://arxiv.org/abs/2405.05465
- Chowdhery et al. 2022. PaLM: Scaling Language Modeling with Pathways. https://arxiv.org/abs/2204.02311
- Dao et al. 2022. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. https://arxiv.org/abs/2205.14135
- DeepSeek-AI et al. 2024b. DeepSeek-V3 Technical Report. https://arxiv.org/abs/2412.19437
- Dong et al. 2026a. LM-SimBench: A Unified Framework, Dataset, and Benchmark for Large Language Model Training Simulation. https://arxiv.org/abs/2611.14285
- Gholami et al. 2024. AI and Memory Wall. https://arxiv.org/abs/2403.14123
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Guhathakurta et al. 2026. Simulate Before You Scale: High-Fidelity LLM Inference Planning Without GPUs. https://arxiv.org/abs/2610.14255
- Hoffmann et al. 2022. Training Compute-Optimal Large Language Models. https://arxiv.org/abs/2203.15556
- Hugging Face, Ultra-Scale Playbook. The Ultra-Scale Playbook. https://nanotron-ultrascale-playbook.static.hf.space/
- Jiang et al. 2024. MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs. https://arxiv.org/abs/2402.15627
- Jouppi et al. 2017. In-Datacenter Performance Analysis of a Tensor Processing Unit. https://arxiv.org/abs/1704.04760
- Kaplan et al. 2020. Scaling Laws for Neural Language Models. https://arxiv.org/abs/2001.08361
- Karfakis et al. 2025. RAPID-LLM: Resilience-Aware Performance analysis of Infrastructure for Distributed LLM Training and Inference. https://arxiv.org/abs/2512.19606
- Korthikanti et al. 2022. Reducing Activation Recomputation in Large Transformer Models. https://arxiv.org/abs/2205.05198
- Kwon et al. 2023. Efficient Memory Management for Large Language Model Serving with PagedAttention. https://arxiv.org/abs/2309.06180
- Pope et al. 2022. Efficiently Scaling Transformer Inference. https://arxiv.org/abs/2211.05102
- Raina et al. 2026. ROCm InferaSim: Cut LLM Serving Trial Costs and Deploy the Best Configuration. https://arxiv.org/abs/2611.04032
- Rajbhandari et al. 2019. ZeRO: Memory Optimizations Toward Training Trillion Parameter Models. https://arxiv.org/abs/1910.02054
- Reddi 2026. MLSYSIM: First-Principles Infrastructure Modeling for Machine Learning Systems. https://arxiv.org/abs/2607.02558
- Shah et al. 2024. FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision. https://arxiv.org/abs/2407.08608
- Shoeybi et al. 2019. Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism. https://arxiv.org/abs/1909.08053
- Shteingart et al. 2026. NCCL-BOT: Closing the Loop on NCCL's Cost Model with Online Bandits. https://arxiv.org/abs/2611.11303
- SimAI: Unifying Architecture Design and Performance Tuning f. SimAI: Unifying Architecture Design and Performance Tuning for Large-Scale Large Language Model Training with Scalability and Precision. https://www.usenix.org/system/files/nsdi25-wang-xizheng-simai.pdf
- Won et al. 2023. ASTRA-sim2.0: Modeling Hierarchical Networks and Disaggregated Systems for Large-model Training at Scale. https://arxiv.org/abs/2303.14006
- Won et al. 2026a. PCCL: Process Group-Aware Scalable and Generic Collective Algorithm Synthesizer. https://arxiv.org/abs/2606.07019
- Won et al. 2026b. ASTRA-sim 3.0: Next-Level Distributed Machine Learning Simulations via High-Fidelity GPU and Infrastructure Modeling. https://arxiv.org/abs/2606.10440
- Yang et al. 2020. Hierarchical Roofline Performance Analysis for Deep Learning Applications. https://arxiv.org/abs/2009.05257
- Zhang et al. 2023a. A Hardware Evaluation Framework for Large Language Model Inference. https://arxiv.org/abs/2312.03134
- Zhao et al. 2023. PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel. https://arxiv.org/abs/2304.11277
- Zhao et al. 2025a. Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures. https://arxiv.org/abs/2505.09343
