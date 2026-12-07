# Production systems for 3D CT vision–language models: data loading, distributed training, hospital serving, quantization audits and regulation

Source: https://xserban.github.io/folia/ct-vlm/posts/p4-5-production/ · Version 0.6 (2026-12-07) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Myronenko et al. 2026, Section 3.9 Training and implementation details], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Reading time about 70 minutes at the default depth. Numbers marked “our derivation” are computed in the figure code from a stated model, not taken from a paper. This lecture builds on P2.4 (inference cost), P3.2 (memory of model states) and P1.1 (preprocessing and storage formats), and sits beside P4.1–P4.4.*

## Introduction

A chest CT reaches a hospital’s picture archive as a series of several hundred DICOM files. If a vision–language model is to draft its report, something must notice that the series has arrived, select it, convert it to the input the model was trained on, run the encoder and the language model, and put a draft in front of a radiologist, who edits and signs it. Before that, someone has trained the model: NV-Reason-CT, the running example of this series, reports that training uses 16 nodes, each equipped with eight NVIDIA H100 GPUs [Myronenko et al. 2026, Section 3.9 Training and implementation details], with a per-device batch size of one [Myronenko et al. 2026, Section 3.9 Training and implementation details]. Each training sample is one CT of 13,824 visual tokens (a 24 × 24 × 24 grid; P2.2) followed by its text.

This lecture is about the engineering between these two ends. It has four parts.

1.  **Data loading** (§1). A thin-slice CT stored as 16-bit integers occupies 268 MB; the model consumes a 192³ volume or 13,824 tokens. How fast must volumes be read and converted to keep 128 GPUs busy, and when is it worth storing the encoder’s tokens instead of the images?
2.  **Training memory and parallelism** (§2–§4). At about 15,000 tokens per sample, the memory of a training step is dominated by stored intermediate results, not by the weights. We count it, show which techniques remove which part, and apply the same accounting to reinforcement-learning rollouts.
3.  **Serving** (§5). Where the model sits in the hospital’s systems, which standards connect it, and which latencies matter.
4.  **Audits, regulation, and licences** (§6–§7). What must be measured before a quantised model is used, what the FDA and the EU require of a device that contains such a model, and which data and weight licences forbid commercial use.

Several quantities come from earlier lectures and are used here by reference: the memory of model states (16 bytes per trained parameter with Adam, and ZeRO sharding; P3.2), the KV cache, prefill FLOPs, decode time, and the clinical quantisation evidence (P2.4), and Hounsfield-unit calibration, storage formats, and preprocessing caches (P1.1). Training curricula (P4.1), the objectives of reinforcement learning (P4.2), agent designs (P4.3), and report metrics (P4.4) have their own lectures.

The language models of the worked examples are Llama-3.1-8B and Llama-3.1-70B, whose configurations are published in full and whose layers are all standard attention layers. NV-Reason-CT’s own language model, Qwen3.5-4B, keeps a cache in only 8 of its 32 layers (P2.4). We use it where that difference matters. A training sequence has $S = 13{,}824 + 1{,}024 = 14{,}848$ tokens: the visual tokens and an allowance of 1,024 text tokens for prompt and report.

## Background: model states, activations, and collective operations

### Model states and activations

A training step runs the model forward on a batch, computes the loss, runs backward to get a gradient for every trained parameter, and lets the optimiser update the parameters. Two kinds of memory are involved.

*Model states* are the parameters, their gradients, and the optimiser’s own variables. P3.2 derived their size: in mixed-precision training with Adam, Adam requires storing two optimiser states [Rajbhandari et al. 2019, Section 3.1 Model States: Optimizer States, Gradients and Parameters], and the mixed-precision optimiser keeps an fp32 copy of the parameters [Rajbhandari et al. 2019, Section 3.1 Model States: Optimizer States, Gradients and Parameters], so each trained parameter costs 2 + 2 + 4 + 4 + 4 = 16 bytes. Llama-3.1-8B has 8.03 billion parameters (P2.4), so full fine-tuning needs 128 GB of model states, more than one 80 GB GPU.

*Activations* are the intermediate results of the forward pass that the backward pass needs. To compute the gradient of $y = xW$ with respect to $W$, the backward pass needs $x$, so every matrix product, normalisation, and nonlinearity leaves behind at least its input until the backward pass has used it. Activation memory grows with the number of tokens in the batch, and for a CT model the visual tokens count. This is the part that §2 counts. Gradient checkpointing (also called activation recomputation) stores only some activations and recomputes the rest during the backward pass. In its classical form it costs O(√n) memory to train an n-layer network [Chen et al. 2016, Abstract] at the price of an extra forward pass.

### Ways to divide the work

Several GPUs can share a step in five ways, which are combined in practice.

- *Data parallelism*: a training minibatch is split across multiple workers [Shoeybi et al. 2019, Section 2.3 Data and Model Parallelism in Deep Learning]. Each GPU holds the whole model and processes its own samples. The gradients are averaged at the end of the step.
- *Sharded data parallelism* (ZeRO, the Zero Redundancy Optimizer, and PyTorch’s FSDP, Fully Sharded Data Parallel): as data parallelism, but each GPU stores only a fraction of the model states and fetches the rest when needed. With full sharding over $W$ GPUs, each device only holding 1/W of the model [Zhao et al. 2023b, 3.2. Sharding Strategies]. P3.2 describes ZeRO’s three stages (optimiser states, then gradients, then parameters).
- *Tensor parallelism*: one layer’s weight matrices are split across GPUs, which compute parts of the same product and exchange partial results (§3).
- *Pipeline parallelism*: consecutive layers are placed on different GPUs, and micro-batches flow through them like an assembly line.
- *Context parallelism*: the tokens of one long sequence are split across GPUs. Attention, the only operation that mixes tokens, needs the keys and values of the other parts (§3).

Only the last three divide the activations of a single sample. Pipeline parallelism does so only for one sample in isolation: a pipelined schedule keeps several micro-batches in flight, and the first stage then stores about as many layers’ activations as the whole model has. Data parallelism, sharded or not, gives each GPU a whole sample, so with a per-device batch of one, as in NV-Reason-CT, each GPU holds the activations of one full CT sequence.

### Collective operations

GPUs exchange data through collective operations, implemented by libraries such as NVIDIA’s NCCL (collective communications library). An *all-reduce* sums a tensor across all GPUs and gives every GPU the sum (used to average gradients). A *reduce-scatter* sums and gives each GPU one slice of the sum; an *all-gather* collects one slice from every GPU and gives everyone the whole tensor. The two halves make an all-reduce: a ring all-reduce is composed of two steps: a reduce-scatter followed by an all-gather [Korthikanti et al. 2022, Section 4.2 Model Parallelism, ‘4.2.2 Sequence Parallelism’]. Sharded data parallelism replaces the gradient all-reduce by a reduce-scatter (each GPU keeps the gradient slice it owns) and adds all-gathers of parameters before each layer is used. An *all-to-all* sends a different slice to each GPU. DeepSpeed-Ulysses uses it for context parallelism (§3).

### Units of cost

A GPU-hour is one GPU busy for one hour. A run on 128 GPUs for 10 hours costs 1,280 GPU-hours. Comparing GPU-hours across papers requires the GPU type, because GPU generations differ several-fold in arithmetic throughput. Training compute in FLOPs can be estimated from the model: about 6 FLOPs per trained parameter per token (2 forward, 4 backward), plus attention (§3).

### Medical devices

In the United States and the European Union, software intended for diagnosis is regulated as a medical device: *software as a medical device* if it is not part of a hardware device. A manufacturer must obtain marketing authorisation (in the US through a 510(k) clearance, a De Novo classification, or a premarket approval) before clinical use outside research. §7 describes what this means for a report-drafting model.

## 1. Volumes from storage to the GPU

**In short.** One thin-slice CT occupies about a quarter of a gigabyte on disk; the model sees a much smaller resampled volume or a grid of tokens. Turning one into the other takes seconds of processor time per scan. Whether this slows training depends on how long the GPU spends on each scan. For a vision–language model with an 8-billion-parameter language model and 15,000 tokens per scan, the GPU needs a few seconds per scan, and one or two loader processes per GPU keep up. Smaller models, frozen encoders, and encoder pretraining consume scans much faster, and then the slow steps must be done once and stored. Storing the encoder’s output tokens instead of the images saves the encoder’s computation, but the tokens take about as much space as the images and fix the encoder and the augmentations.

### Bytes per CT

The same CT passes through several representations on its way to the language model. Their sizes follow from shape × bytes per number (our derivation; 1 MB = 10⁶ bytes):

| Representation | Shape | Bytes per number | Size |
|----|----|----|----|
| Thin-slice volume as stored | 512 × 512 × 512 | 2 (int16) | 268 MB |
| The same in float32 | 512³ | 4 | 537 MB |
| NV-Reason-CT’s input (P1.1) | 192³ at 2 mm | 4 (float32) | 28.3 MB |
| The same in bfloat16 | 192³ | 2 | 14.2 MB |
| Encoder output | 13,824 tokens × 864 | 2 | 23.9 MB |
| Projected tokens (the language model’s input) | 13,824 × 2,560 | 2 | 70.8 MB |

The last two rows use NV-Reason-CT’s interface: a 24×24×24 grid of 864-dimensional features [Myronenko et al. 2026, Section 3.2 Model architecture and volumetric interface], and a projector that maps each feature to the language model’s 2,560-dimensional embedding space without spatial merging, preserving all 13,824 visual tokens [Myronenko et al. 2026, Section 3.2 Model architecture and volumetric interface]. Preprocessing shrinks the volume about tenfold (268 MB to 28 MB), mostly by resampling to 2 mm. The encoder does not shrink it further: 13,824 tokens of width 864 occupy 23.9 MB, close to the 28.3 MB float32 input, and after projection the tokens are 2.5 times larger than the input.

### Loader throughput

A training run consumes CTs at a rate set by the GPUs. If each of $G$ GPUs needs $t$ seconds of computation per CT, the loader must deliver $G/t$ CTs per second, and if preparing one CT costs $c$ seconds of processor time, it needs $c/t$ worker processes per GPU.

For Llama-3.1-8B with full fine-tuning at $S = 14{,}848$, one sample costs about 1.06 × 10¹⁵ FLOPs: 6 FLOPs per parameter per token for the linear layers, the causal attention terms, and one extra forward pass for recomputation (§2; our derivation). An H100 delivers 989.5 × 10¹² dense BF16 FLOP/s (P2.4). At 40% of that, one sample takes about 2.7 s. With NV-Reason-CT’s 128 GPUs, that is about 48 CTs per second: 1.3 GB/s of preprocessed float32 volumes, or about 13 GB/s if the raw 268 MB volumes were read and preprocessed on the fly. Processor time per CT for reading and preprocessing on the fly is of the order of seconds. DeepTumorVQA measured, while evaluating agents rather than training, that loading and processing one NIfTI file [Chen et al. 2026a, Appendix f Agent Tool Cache Pre-computation, ‘Why pre-computation is needed’] at native resolution takes about 3–4 s (Chen et al. 2026a). We take 3.5 s as the order of magnitude for preprocessing one CT on the fly. At 3.5 s per CT and 2.7 s per sample, 1.3 worker processes per GPU keep up (our derivation). With volumes preprocessed once in advance, the loader reads 1.3 GB/s and runs only the random steps each epoch.

The balance changes when the GPU needs less time per sample. A frozen encoder with a 2B language model under LoRA, or an encoder pretrained on small crops, consumes samples ten to a hundred times faster, and the same 3.5 s per CT would then need tens of workers per GPU, more processor cores than a GPU node has. Figure 1 computes these rates for a chosen setting.

**Figure 1.** Bytes per CT in six representations, and the loader load for a training run: CTs per second, read bandwidth, and loader processes per GPU, for a chosen number of GPUs, GPU time per sample, and processor time per CT. At NV-Reason-CT’s scale (128 GPUs) and 2.7 s per sample, reading and preprocessing the stored 512³ volumes on the fly needs 12.7 GB/s and, at 3.5 s per CT, about 1.3 loader processes per GPU. At 0.1 s per sample the same pipeline would need 35 processes per GPU. Reading volumes preprocessed in advance (192³ float32) needs 1.3 GB/s. All values are our derivation. The 3.5 s default is DeepTumorVQA’s 3–4 s per NIfTI file, measured during agent evaluation, not in a training loader.

### Caching the deterministic steps

P1.1 describes the split that makes loading cheap: the deterministic steps (reading, rescaling to Hounsfield units, reorientation, resampling, intensity mapping) are done once and stored, and only the random steps (crops, intensity jitter) run every epoch. MONAI provides this split as dataset classes. CacheDataset provides the ability to cache deterministic operations in a pre-processing pipeline [Cardoso et al. 2022, Section 2.7 Datasets and IO, ‘2.7.2 Extended dataset functionality’] in RAM, and the use of PersistentDataset is recommended for 3D datasets or where the overall dataset size is much larger than RAM [Cardoso et al. 2022, Section 2.7 Datasets and IO, ‘2.7.2 Extended dataset functionality’]. LMDBDataset is PersistentDataset with an LMDB database [MONAI 1.0.0 documentation, Data, LMDBDataset] as storage (LMDB, the Lightning Memory-Mapped Database, is an embedded key–value store), and SmartCacheDataset keeps a rotating subset in memory: another thread is preparing replacement items [MONAI 1.0.0 documentation, Data, SmartCacheDataset]. A MONAI workshop notebook states, of multi-thread versions of CacheDataset and LMDBDataset, that enabling this could potentially give 10x training speedups [MONAI Bootcamp notebook, Datasets and caching, 2. What is Dataset Caching and how do I use it?] in its Datasets experiment (MONAI Bootcamp notebook, Datasets and caching). That is a tutorial figure, and the speed-up for a given model follows from the rates above, not from the cache class.

A cache does not remove all per-epoch cost: even with CacheDataset, one still needs to copy the same data to GPU memory for random transforms or network computation for every epoch [Cardoso et al. 2022, Section 3.4 Benchmarks]. Storage formats that read a slice or crop without decompressing the whole volume help here (P1.1): on uncompressed NIfTI files nibabel’s array proxy reads only what is sliced (a gzip-compressed .nii.gz must still be decompressed up to the slice, though the whole volume need not be held in memory), since the slicing call will only load the data from disk that you need [Images and memory#, Saving time and memory], and safetensors is a new simple format for storing tensors safely (as opposed to pickle) and that is still fast (zero-copy) [Safetensors, Safetensors].

### Precomputed visual tokens

If the encoder is frozen, its output for a given CT never changes, so it can be computed once and stored. MedGemma’s developers did this for training: MedGemma leveraged pre-computed visual tokens for memory saving, and used data and model shardings for multi-pod training [Sellergren et al. 2025, Section 2.2 Modeling Methodology, ‘2.2.1 Modeling Architecture and Training Infrastructur…]. The VoxForge blog gives the same advice for its frozen encoder: run the encoder once per series, cache the tokens, and attach small heads [PYCAD blog on VoxForge, Where it fits in a product]. This is the blog’s recommendation, not a measured result.

Precomputation saves the encoder’s forward pass and its activations in every step. It costs three things.

- *Storage.* At 23.9 MB per CT for NV-Reason-CT’s grid, 50,000 CTs need 1.2 TB, about the same as their preprocessed float32 volumes (our derivation). Storing projected tokens is worse (70.8 MB per CT) and fixes the projector too.
- *Augmentation.* Random crops, flips, and intensity jitter change the encoder’s input, so they cannot be applied to stored tokens. Either training runs without them, or several augmented versions per CT are encoded and stored.
- *A frozen encoder.* Systems that train the encoder cannot use it. NV-Reason-CT updates its encoder during fine-tuning at a reduced rate: its component-specific learning rates are 0.1× the base rate for the 3D encoder [Myronenko et al. 2026, Section 3.9 Training and implementation details]. Resolution Meets Reduction keeps the encoder frozen, training on vision tokens produced by the frozen Vision Encoder and trainable projector [Suprijadi et al. 2026, Section 3.3 Training Setup], so it could precompute them. The paper does not say whether it did.

#### Hounsfield-unit scaling at read time (research level)

A loader that reads a file directly must agree with the file about what its numbers mean. LightAlign’s model card states its reader’s assumption: voxels are read from `dataobj` with no rescale slope or intercept. The CT-RATE fixed release already stores corrected Hounsfield units. A file that still stores unscaled values in `dataobj` will be wrong. [LightAlign model card, Limitations]. Nibabel itself does apply the NIfTI header’s scaling when data are read through the array proxy: the slope and intercept are built into the array proxy when you load a NIfTI image [nibabel documentation, NIfTI images, Data scaling], and after loading the scaling values read from the header on load only appear in the array proxy object [nibabel documentation, NIfTI images, Data scaling]. The failure case is therefore a file whose stored values were never converted to Hounsfield units and whose header does not say how to convert them, for example after a DICOM-to-NIfTI conversion that dropped the DICOM rescale slope and intercept (P1.1). The check that catches it is the intensity assertion of P1.1 (air near −1000 HU), run on every cached volume. A token cache built from wrongly scaled volumes carries the error into every epoch.

## 2. Memory of a training step at 15,000 tokens

**In short.** During training, a model must keep the intermediate results of the forward pass until the backward pass has used them. For a CT model these intermediate results scale with the 15,000 tokens of each scan, and the largest of them, the attention weights between every pair of tokens, scale with the square of that number. Counted naively, one CT on Llama-3.1-8B would need hundreds of gigabytes for them, while the model’s weights are 16 GB. Two techniques remove almost all of it: fused attention, which never stores the attention weights, and recomputation, which stores only the input of each layer and recomputes the rest during the backward pass. After both, the model states dominate again, and sharding them over eight GPUs brings one CT’s training step to about 21 GiB per GPU. Low-rank adapters (LoRA) shrink the model states but not the intermediate results.

### Stored tensors of one layer

We count what one Llama-style layer must keep for its backward pass, for a batch of one sequence of $S$ tokens in BF16 (2 bytes per number). With model width $d$, $a$ query heads and $n_{kv}$ key/value heads of size $d_h$, and feed-forward width $f$:

- *Attention half.* The input of the normalisation ($d$ numbers per token), its output, which feeds the query, key, and value projections ($d$), the queries ($d$), the keys and values ($2 n_{kv} d_h$), and the attention output, which feeds the output projection ($d$).
- *Feed-forward half.* The input of the second normalisation ($d$), its output ($d$), and the gate, up, and product tensors of the SwiGLU block ($3f$).
- *Fused attention* additionally keeps one number per head and token, the log-sum-exp of the softmax, in fp32.
- *Unfused attention* keeps the softmax probabilities, $a \cdot S$ numbers per token: every head’s weight on every other token.

Together:

$$
M_{\text{layer}} = 2S\,(6d + 2 n_{kv} d_h + 3f) \;+\; \begin{cases} 4aS & \text{fused attention} \\ 2aS^2 & \text{unfused attention} \end{cases} \quad \text{bytes.}
$$

For Llama-3.1-8B ($d = 4{,}096$, $f = 14{,}336$, $a = 32$, $n_{kv} = 8$, $d_h = 128$; P2.4) the first term is 139,264 bytes per token, and 139,392 with the fused-attention term. At $S = 14{,}848$ that is 1.93 GiB per layer and 61.7 GiB for 32 layers. The softmax probabilities of unfused attention add $2 \cdot 32 \cdot 14{,}848^2$ bytes, 13.1 GiB per layer: in total 482 GiB for the 32 layers, of which 420 GiB are attention weights (our derivation).

Korthikanti et al. derived the same quantity for a GPT layer: the memory required to store the activations for a single layer of a transformer network is sbh(34 + 5as/h) [Korthikanti et al. 2022, Section 4.1 Activations Memory Per Transformer Layer], where $s$ is the sequence length, $b$ the batch, and $h$ the width. Their 34 counts dropout masks and a GELU block of width $4h$, and their attention term counts the attention-dropout mask and output as well as the softmax output. For Llama-3.1-8B their 34·h = 139,264 bytes is within 0.1% of our 139,392, and their formula gives 1,113 GiB for the 32 layers. For GPT-3 they give $a=96$, $s=2048$, and $h=12288$ and as a result $5as/h=80$ [Korthikanti et al. 2022, Section 5 Selective Activation Recomputation], against 34 for the rest of the layer. For a CT sequence on Llama-3.1-8B, $5as/h = 5 \cdot 32 \cdot 14{,}848 / 4{,}096 = 580$: the attention term is 94% of the total, so a CT VLM’s training sequence is a long-context problem from the first step of training.

Figure 2 lets the reader add up these pieces for other settings.

**Figure 2.** Memory per GPU of one training step (batch of one CT) for Llama-3.1-8B or -70B: model states, stored activations, the one layer being recomputed, and logits, against the 80 GB (80 GiB) of an H100. Controls: visual tokens (plus 1,024 text tokens), trained parameters (full, LoRA r = 16 on all linear maps, QLoRA), sharding (none, ZeRO-1, -2, -3) over eight GPUs, fused attention, full recomputation, and context-parallel degree. At 13,824 visual tokens, full fine-tuning of Llama-3.1-8B without fused attention or recomputation needs 603 GiB per GPU, with both and ZeRO-3 21.5 GiB, and with context parallelism of degree 2 18.2 GiB. Language model only; the vision encoder, temporary buffers, and allocator fragmentation are left out. All values are our derivation from the formulas of §2.

### Fused attention and recomputation

Two techniques remove the stored attention weights.

*Fused attention.* FlashAttention computes attention block by block in fast on-chip memory. One of our goals is to not store $O(N^{2})$ intermediate values for the backward pass. [Dao et al. 2022, Section 3.1 An Efficient Attention Algorithm With Tiling and Recomputation] Instead, we store the softmax normalisation factor from the forward pass to quickly recompute attention on-chip in the backward pass, which is faster than the standard approach of reading the intermediate attention matrix from HBM [Dao et al. 2022, Section 1 Introduction] (HBM, high-bandwidth memory, is the GPU’s main memory). FlashAttention-2 keeps one statistic per row where the first version kept two: it uses only the row-wise logsumexp $L$ instead of both the row-wise max and row-wise sum of exponentials [Dao 2023, Section 3.1 Algorithm, ‘3.1.2 Backward pass’]. That one fp32 number per head and token is the $4a$ term above; the $2aS^2$ term disappears. Korthikanti et al. reached the same end by recomputing the attention core, which they call selective recomputation: it allows the required activation memory to scale linearly with sequence length and be independent of the number of attention heads [Korthikanti et al. 2022, Section 5 Selective Activation Recomputation]. With fused attention, Llama-3.1-8B’s activations at $S = 14{,}848$ fall from 482 GiB to 61.7 GiB.

*Full recomputation.* Storing only each layer’s input, $2Sd$ bytes, and recomputing the layer during the backward pass, leaves $32 \cdot 2 \cdot 14{,}848 \cdot 4{,}096$ bytes = 3.63 GiB of stored inputs, plus the full activations of the one layer being recomputed (1.93 GiB). The price is time. On one layer of a 22B model, Korthikanti et al. measured that for the combined forward and backward time, the overhead is 7% vs 39% [Korthikanti et al. 2022, Section 6.2 Execution Time per Layer] for selective against full recomputation (Korthikanti et al. 2022). The CT papers that state their set-up use one or both: ClinFusion is implemented with DeepSpeed ZeRO-3, FlashAttention-2, and gradient checkpointing [Yuan et al. 2026b, Section 4.6 Implementation Details], and RadFM uses FSDP acceleration strategy, together with Automatic Mixed Precision (AMP) and gradient checkpointing [Wu et al. 2023a, Section 3.3 Training Procedure, ‘3.3.1 Training Details’] (§3).

### Logits

The output layer produces one score per vocabulary entry for every position at which a loss is computed. Korthikanti et al. note that the cross entropy loss requires storing the logits which are calculated in 32-bit floating point [Korthikanti et al. 2022, Section 4.3 Total Activations Memory]. With Llama 3’s 128,256-entry vocabulary, fp32 logits and their gradient for all 14,848 positions take 15.2 GB. The loss of a report generator is computed on the report tokens only. MedGemma states that the input image and prompt were excluded from the loss computation [Sellergren et al. 2025, Section 5.1 Fine-tuning for multimodal tasks]. Computing logits only at the 1,024 text positions cuts this to 1.05 GB (our derivation). A training script that computes logits for every position and masks the loss afterwards pays the full 15.2 GB.

### Totals per GPU

Adding model states (P3.2) to the activations gives the memory of one step. For Llama-3.1-8B at $S = 14{,}848$ on eight GPUs (our derivation; GiB = 2³⁰ bytes):

| Setting | Model states | Activations and recomputed layer | Logits | Total per GPU |
|----|----|----|----|----|
| Data parallel, unfused attention, no recomputation | 119.7 | 482.1 | 1.0 | 602.8 |
| Data parallel, fused attention, no recomputation | 119.7 | 61.7 | 1.0 | 182.3 |
| ZeRO-3, fused attention, full recomputation | 15.0 | 5.6 | 1.0 | 21.5 |
| The same with context parallelism of degree 2 | 15.0 | 2.8 | 0.5 | 18.2 |
| LoRA (r = 16) without sharding, fused, full recomputation | 15.6 | 5.6 | 1.0 | 22.1 |
| LoRA without sharding, fused, no recomputation | 15.6 | 61.7 | 1.0 | 78.2 |
| QLoRA (NF4, 4-bit NormalFloat) without sharding, fused, full recomputation | 5.9 | 5.6 | 1.0 | 12.5 |

Only rows 3 to 5 and 7 fit an 80 GB GPU with room for the temporary buffers and fragmentation that the table leaves out. For Llama-3.1-70B the third row gives 154 GiB per GPU, because its model states alone are 1,051 GiB, 131 GiB per GPU over eight GPUs: it needs at least 16 GPUs, or tensor parallelism (§3).

### Activation memory under LoRA and QLoRA

LoRA trains small matrices beside frozen weights (P3.2). With rank 16 on all seven linear maps of every layer, Llama-3.1-8B gains 41.9 million trainable parameters, 0.52% of its 8.03 billion (0.29% for the 70B model; our derivation). The model states fall from 16 to about 2 bytes per parameter, since the frozen weights need no gradients or optimiser states. The activations do not fall at all: the backward pass must still carry gradients through every frozen layer to reach the adapters of earlier layers, and through those layers it needs the same stored inputs. Row 6 of the table shows the consequence: without recomputation, LoRA on one CT needs 78 GiB, almost all of it activations.

QLoRA stores the frozen weights in 4 bits and backpropagates gradients through a frozen, 4-bit quantised pretrained language model into Low Rank Adapters (LoRA) [Dettmers et al. 2023, Abstract]. With its double quantisation the quantisation constants cost $8/64+32/(64\cdot 256)=0.127$ bits [Dettmers et al. 2023, Section 3 QLoRA Finetuning, ‘Double Quantization’] per parameter (Dettmers et al. 2023), so a 4-bit weight costs 4.127 bits. With the linear layers at 4.127 bits and the embeddings kept in BF16, the 8B model’s states fall to 5.9 GiB, and the activations again stay as they were.

#### The vision encoder (research level)

The table counts the language model only. A system that trains its encoder, as NV-Reason-CT does, also stores the encoder’s activations for the 13,824 patch tokens of its 3D ViT, and the projector’s. The paper does not give the encoder’s depth or heads, so we do not count them. With fused attention and recomputation they scale like the language model’s, linearly in the token count and with the encoder’s width (864 instead of 4,096). A frozen encoder run without gradients stores nothing, and with precomputed tokens (§1) it is not run at all.

## 3. Splitting the step across GPUs

**In short.** When one GPU cannot hold a training step, the work is divided. Sharding the model states (ZeRO, FSDP) helps as long as the states dominate. It does nothing for the intermediate results of a single scan, because each GPU still processes whole scans. Those are divided by splitting each layer’s matrices across GPUs (tensor parallelism) or splitting the scan’s tokens across GPUs (context parallelism), at the cost of more communication between GPUs. For one chest CT on a model of up to 8 billion parameters, sharding plus the techniques of §2 is enough. Context parallelism becomes necessary for much longer token sequences, such as thin-slice volumes at fine patch sizes. The CT papers that report their set-up mostly use sharding with recomputation on 2 to 128 GPUs. Few report what a run cost.

### Sharding the model states

ZeRO and FSDP (P3.2) divide the 16 bytes per parameter over the data-parallel GPUs. Before a layer is computed, its parameters are gathered: FSDP needs to recover the unsharded parameters before corresponding computations [Zhao et al. 2023b, 3. System Design]. For Llama-3.1-8B on eight GPUs this cuts the model states from 119.7 to 15.0 GiB per GPU (§2). It does not touch the 61.7 GiB of activations of one CT, because each GPU still computes a whole sample.

### Tensor and sequence parallelism

Megatron-LM splits each layer’s matrices. For the feed-forward block, it splits the first weight matrix along its columns $A=[A_{1},A_{2}]$. This partitioning allows the GeLU nonlinearity to be independently applied to the output of each partitioned GEMM [Shoeybi et al. 2019, Section 3 Model Parallel Transformers] (a GEMM is a general matrix multiplication) (Shoeybi et al. 2019), and the second matrix along its rows, so that one all-reduce per block combines the partial results. Attention heads are split the same way. The weights, their states, and the activations inside the split region are divided by the tensor-parallel degree $t$; the activations at the block boundaries (normalisation inputs, residual stream) are not.

Sequence parallelism splits those remaining tensors along the token axis, so that using tensor and sequence parallelism, we can distribute activations among the tensor parallel group [Korthikanti et al. 2022, Section 4.2 Model Parallelism, ‘4.2.2 Sequence Parallelism’]: the per-layer activation memory of Korthikanti et al.’s formula in §2 is divided by $t$. Tensor parallelism communicates inside every layer, twice in the forward and twice in the backward pass, so it is normally kept within one node, where GPUs are connected by fast links.

### Context parallelism

Context parallelism splits the tokens of one sample over $c$ GPUs for every operation. Everything except attention works on tokens independently. For attention, each GPU needs the keys and values of all tokens it attends to. Two designs exist.

- *Ring Attention* passes key and value blocks around a ring of GPUs while each GPU computes attention for its own queries, fully overlapping the communication of key-value blocks with the computation of blockwise attention [Liu et al. 2023d, Abstract]. This allows the context length to scale linearly with the number of devices [Liu et al. 2023d, Section 1 Introduction].
- *DeepSpeed-Ulysses* redistributes before attention: it employs all-to-all communication collective on the partitioned queries, keys and values such that each GPU receives the full sequence but only for a non-overlapping subset of the attention heads [Jacobs et al. 2023, Section 1 Introduction]. Its degree is therefore bounded by the number of heads; with grouped-query attention, by the number of key/value heads unless they are replicated (8 for Llama-3.1-8B; our observation).

For CT sequences, context parallelism communicates little. Llama-3.1-8B stores $2 \cdot 8 \cdot 128 \cdot 2$ = 4,096 bytes of keys and values per token and layer, so the keys and values of a whole 14,848-token sequence are 61 MB per layer, which a ring of $c$ GPUs passes on in $c - 1$ steps (our derivation). In memory, context parallelism of degree 2 halves the activations and logits of §2: 21.5 → 18.2 GiB per GPU for Llama-3.1-8B. For one chest CT at NV-Reason-CT’s grid this is not needed. It becomes needed when the token count grows: a 512³ thin-slice volume with 8³ patches would give 64³ = 262,144 tokens, and its attention FLOPs, which grow with $S^2$, would exceed the linear layers’ by far (P2.4).

### Training set-ups in the CT literature

The CT papers that report their training set-up do so in a sentence or two:

| System | GPUs | Sharding or parallelism | Precision | Recomputation |
|----|----|----|----|----|
| NV-Reason-CT | 16 nodes × 8 H100 | not stated (Hugging Face Accelerate, TRL) | not stated | not stated |
| RadFM | 32 A100 80 GB | FSDP | mixed precision | yes |
| CT-CHAT (70B) | 4 A100 | ZeRO-3 | not stated | not stated |
| M3D | 8 A100 80 GB | DeepSpeed | bf16 | not stated |
| Med3DVLM | 8 A100 80 GB | ZeRO-2 | BF16 | not stated |
| Med-2E3 | 2 A800 80 GB | ZeRO-3 | bfloat16 | not stated |
| Dia-LLaMA | 2 RTX 3090 | ZeRO-2 | not stated | yes |
| RadSight | 32 H20 | ZeRO-1 | BF16 | yes |
| ClinFusion | H20 (number varies by stage) | ZeRO-3 + FlashAttention-2 | BF16 | yes |
| BTB3D (report generation) | 40 H100 | ZeRO-3 | not stated | not stated |

Sources:

- NV-Reason-CT’s training stack is implemented in PyTorch using Hugging Face Transformers, TRL, Accelerate, and MONAI [Myronenko et al. 2026, Section 3.9 Training and implementation details] (TRL is Hugging Face’s library for reinforcement-learning fine-tuning).
- CT-CHAT with the Llama 3.1 70B model is trained on four A100 GPUs using DeepSpeed ZeRO-3 [Hamamci et al. 2024b, Computational hardware and software].
- M3D uses the bf16 Mixed-precision Training Strategy enabled by DeepSpeed [Bai et al. 2024, Section 6.1 Implementation Details].
- Med3DVLM DeepSpeed ZeRO2 and BF16 precision on 8 NVIDIA A100 80GB GPUs [Xin et al. 2025, Section 3.4 Implementation Details].
- Med-2E3 two NVIDIA A800 (80G) GPUs [Shi et al. 2024, III-B Implementation and Training Details] with ZeRO-3 (Shi et al. 2024).
- Dia-LLaMA ZeRO stage 2 in conjunction with gradient checkpointing [Chen et al. 2024b, Section 3.2 Implementation details] on two RTX 3090 GPUs for about 16 hours [Chen et al. 2024b, Section 3.2 Implementation details].
- RadSight 32 H20 GPUs with DeepSpeed ZeRO-Stage 1, gradient checkpointing, and BF16 [Liu et al. 2026a, C.4 Training Details].
- The BTB3D study’s report-generation training DeepSpeed ZeRO-3 on 40 NVIDIA H100 GPUs [Hamamci et al. 2025a, Section 4.2 Radiology report generation from 3D chest CT, ‘Dataset and implementation’].
- RadFM and ClinFusion as quoted in §2.

Three observations. First, ZeRO in some stage is the default. Tensor and context parallelism do not appear, consistent with §2’s finding that, on a model of up to 8B, one CT’s activations fit on one GPU once attention is fused and layers are recomputed, leaving the model states to sharding or adapters. Second, the memory-saving settings are stated less often than the GPU count: most papers do not say whether they recompute activations or fuse attention, which decides whether their configuration fits at all. Third, both 70B runs reported for CT trained low-rank adapters rather than all weights. CT-CHAT on four A100s combined ZeRO-3 with fine-tuning of the multimodal projector, along with Low-Rank Adaptation (LORA) weights for the LLM with rank 128 and alpha 256 [Hamamci et al. 2024b, Developing the CT-CHAT model]. §2’s model states of 1,051 GiB rule out full fine-tuning of a 70B model on four 80 GB GPUs. CheapCT ran the 70B backbone included under LoRA and gradient checkpointing [Liang et al. 2026b, C.2 Implementation details] on a single 192 GB B200 (Liang et al. 2026b).

#### Compute budgets (research level)

Reported compute ranges from under a hundred to tens of thousands of GPU-hours, and most VLM papers give none. For encoders, Curia-2’s total compute amounted to approximately 1,820, 3,270, and 9,680 GPU hours for the B, L, and g variants [Saporta et al. 2026, Section 2.3 Training Details], on NVIDIA A100 (64GB) GPUs [Saporta et al. 2026, Section 2.3 Training Details]. TAP-CT’s models range from 96 (TAP-S-2D) to 3,648 (TAP-B-3D) GPU hours, 6,280 in total [Veenboer et al. 2025, Table 6], where one GPU hour corresponds to one hour of computation on a H100 SXM GPU [Veenboer et al. 2025, Table 6]. nnFoundation’s final model required approximately 12,500 A100 GPU hours corresponding to 130 hours on 96 GPUs [Harsy et al. 2026, Section 4.3 Model training and scaling]. VoxForge’s pretraining took 216 hours on 64 H200 GPUs [PYCAD blog on VoxForge, The data is cleared for commercial use], 13,824 GPU-hours. For vision–language models, Resolution Meets Reduction reports the most: approximately 60,000 A100 and 6,000 H100 GPU-hours in total [Suprijadi et al. 2026, Section 1 Introduction, ‘1.0.2 Encoder, Projector, and Language Model’] for its sweep, individual runs using between 4 and 12 GPUs [Suprijadi et al. 2026, Section 3.3 Training Setup], and the single longest training run was the Primus MLP baseline, requiring roughly 240 H100 GPU-hours [Suprijadi et al. 2026, Section 3.3 Training Setup].

For comparison, one epoch over NV-Reason-CT’s approximately 550,000 structured multimodal instruction examples [Myronenko et al. 2026, Section 4.2 Data Curation], each a full sequence of 14,848 tokens on Llama-3.1-8B with full fine-tuning and recomputation (1.06 × 10¹⁵ FLOPs), at 40% of an H100’s dense BF16 throughput, takes about 410 GPU-hours, 3.2 hours on 128 GPUs (our derivation). NV-Reason-CT uses a 4B language model with mostly linear-attention layers, instruction examples whose text length varies, and an encoder that is also trained, so this is an order of magnitude for the language model’s share, not an estimate of that paper’s cost, which it does not report.

## 4. Reinforcement-learning rollouts

**In short.** Reinforcement learning after supervised fine-tuning (P4.2) needs the model to write several candidate reports for the same CT and compare their rewards. Each candidate needs the model’s cached keys and values for the whole CT, which is most of its input. Computed separately for eight candidates, these caches take eight times the memory; shared between the candidates, they are stored once. For Llama-3.1-8B and one CT, sharing cuts the cache from 14.5 to 2.7 GiB. The generating and the learning phases also want different GPU layouts, which RL training systems handle by moving the model between them.

### KV cache of a rollout group

Group relative policy optimisation (GRPO) foregoes the value model, instead estimating the baseline from group scores [Shao et al. 2024, Figure 4]: for each question $q$, GRPO samples a group of outputs $\{o_{1},o_{2},\cdots,o_{G}\}$ from the old policy [Shao et al. 2024, Section 4.1 Group Relative Policy Optimization, ‘4.1.1 From PPO to GRPO’], and these rewards are normalised by subtracting the group average and dividing by the group standard deviation [Shao et al. 2024, Section 4.1 Group Relative Policy Optimization, ‘4.1.2 Outcome Supervision RL with GRPO’]. P4.2 covers the objective and the rewards used for radiology reports. Here we count what generating the group costs.

For a CT model the “question” is the CT’s 13,824 visual tokens plus a prompt, and each of the $G$ outputs is a report. Generation is the decode phase of P2.4: every output token attends to the keys and values of all earlier tokens, which are kept in the KV cache. If each of the $G$ sequences keeps its own cache, the visual tokens are stored $G$ times. Since all $G$ sequences share the same prefix, its cache can be computed once and shared. In serving engines this is prefix caching: vLLM caches the kv-cache blocks of processed requests, and reuses these blocks when a new request comes in with the same prefix [Automatic Prefix Caching¶, Automatic Prefix Caching], and it hashes each kv-cache block by the tokens in the block and the tokens in the prefix before the block [Automatic Prefix Caching¶, Automatic Prefix Caching]. The vLLM documentation also illustrates how prefix caching works with multi-modality inputs (e.g., images) [Automatic Prefix Caching¶, Automatic Prefix Caching]. SGLang’s RadixAttention enables the automatic reuse of the KV cache across multiple generation calls [Zheng et al. 2023a, Section 1 Introduction].

With $N_v$ visual tokens, $T$ tokens of prompt and output per sample, and $k$ bytes of cache per token (P2.4’s formula: $k = 2 \cdot L_{\text{cache}} \cdot n_{kv} \cdot d_h \cdot b$):

$$
M_{\text{separate}} = G\,(N_v + T)\,k, \qquad M_{\text{shared}} = (N_v + G\,T)\,k.
$$

For Llama-3.1-8B, $k$ = 131,072 bytes (P2.4). With $G = 8$, $N_v = 13{,}824$, and $T = 1{,}024$: 14.50 GiB separate, 2.69 GiB shared, a saving of 81.5% (our derivation). The saving approaches $1 - 1/G$ as the visual prefix grows relative to the outputs. NV-Reason-CT samples 16 completions per prompt [Myronenko et al. 2026, Section 3.9 Training and implementation details]. With $G = 16$ the same formulas give 29.00 against 3.69 GiB for Llama-3.1-8B, a saving of 87.3% (our derivation). Qwen3.5-4B keeps a cache in only 8 of its layers, 32,768 bytes per token: 3.63 GiB separate and 0.67 GiB shared, plus the fixed-size state of its 24 linear-attention layers for each sequence. Figure 3 plots both against $G$.

**Figure 3.** KV-cache memory for one CT’s group of $G$ sampled reports, with a separate cache per sample and with the visual prefix shared, for Llama-3.1-8B, Llama-3.1-70B, and Qwen3.5-4B, and, for comparison, a layout of 36 full-attention layers (that of Qwen3-4B). Controls: visual tokens and text tokens per sample. At G = 8, 13,824 visual and 1,024 text tokens, Llama-3.1-8B needs 14.50 GiB separate and 2.69 GiB shared. All values are our derivation from the published configurations (BF16 cache).

### Generation and training phases

An RL step alternates between generating with the current policy and training it. HybridFlow describes the dataflow as training (one forward pass, one backward pass and model update), inference (one forward pass) and generation (auto-regressive generation with multiple forward passes) [Sheng et al. 2024, 2.1. Reinforcement Learning from Human Feedback]. The two phases favour different layouts: using the same parallelism strategy (e.g., the same MP size) for generation can lead to underutilisation of GPU computation resources due to its memory-bound nature [Sheng et al. 2024, 2.3. RLHF Characteristics] (MP: model parallelism), so HybridFlow adds a 3D-HybridEngine for efficient actor model resharding between training and generation phases [Sheng et al. 2024, Abstract]. GRPO removes the value model that PPO trains, but it regularises by directly adding the KL divergence between the trained policy and the reference policy to the loss [Shao et al. 2024, Section 4.1 Group Relative Policy Optimization, ‘4.1.1 From PPO to GRPO’], which requires a frozen reference copy of the weights: for Llama-3.1-8B another 16 GB in BF16, or a share of it under sharding (our derivation). The penalty is optional: NV-Reason-CT’s reported run uses no explicit reference model Kullback–Leibler (KL) penalty [Myronenko et al. 2026, Section 3.7 Group Relative Policy Optimization] and so needs no reference copy (Myronenko et al. 2026).

In the training phase the model states are those of §2 and do not grow with the group. Activations and logits grow with the number of sequences a GPU processes at once. The eight sampled reports of one CT are eight training sequences of 14,848 tokens each, with identical visual prefixes. With a per-device micro-batch of one, a GPU processes them one after another (or eight GPUs take one each), so peak memory stays that of one sequence, but the visual prefix is computed eight times. When several reports share a micro-batch, the same prefix activations are also stored once per report. Sharing the prefix in the backward pass as well would require attention code that treats the eight samples as branches of one sequence.

#### Hybrid layers and the rollout cache (research level)

Counting every layer as an attention layer overstates the cache of a hybrid model. A layout of 36 full-attention layers with 8 key/value heads of 128, that of Qwen3-4B (P2.4), stores 147,456 bytes per token: 16.31 GiB separate and 3.02 GiB shared for the group above. Qwen3.5-4B, despite the similar name, caches keys and values in only 8 of its layers: 3.63 and 0.67 GiB (our derivation). The relative saving, 81.5%, is the same for every model because it depends only on $G$, $N_v$, and $T$.

## 5. Serving in a hospital

**In short.** A report-drafting model sits beside the hospital’s image archive. A router passes new chest CTs to it. A pipeline selects the right series, preprocesses it as in training, runs the encoder and the language model, and stores a draft where the radiologist’s reading software can show it next to the images. The radiologist edits and signs. No cleared system writes reports on its own. Because drafts can be prepared while the study waits in the worklist, a few seconds per study is usually acceptable; interactive questions and agent-style pipelines with several model calls need more care. The serving software can change the output slightly, so the deployed path must be checked against the validated one.

### The pipeline

Figure 4 shows the path of one study. Each stage has a counterpart in an earlier lecture.

1.  *Arrival.* The scanner sends the study to the picture archive (PACS). A DICOM router forwards chest CTs to the AI system.
2.  *Series selection.* Rules on the DICOM headers choose one reconstruction (slice thickness, kernel, body part), as in training (P1.1).
3.  *Preprocessing.* Rescale to Hounsfield units, reorient, resample, and crop to the model’s input contract (P1.1), with the automatic checks of P1.1 on every study.
4.  *Encoder and projector.* One forward pass, producing NV-Reason-CT’s 13,824 tokens.
5.  *Language model.* Prefill of the visual and prompt tokens, then decoding of the draft (P2.4).
6.  *Storage and display.* The draft and any structured findings go back to the archive or the reporting system, linked to the study.
7.  *Sign-off.* The radiologist reads the images, edits the draft, and signs the report.

**Figure 4.** The path of one chest CT from scanner to signed report through a report-drafting system, with the lecture that covers each stage and the interface at each step. Stages 4–5 (encoder and language model) take seconds on one GPU (P2.4), and stage 3 runs on processors (§1). The stages around it are where the model meets the hospital’s systems, and the last one is a person.

The interface of stage 6 has a standard. The AI Results (AIR) profile of Integrating the Healthcare Enterprise (IHE), a standards body for clinical system interfaces, addresses the capture, distribution, and display of medical imaging analysis results. The central use case involves results generated by artificial intelligence (AI Model) algorithms. [Integrating the Healthcare Enterprise, Introduction to This Supplement 200] Among its design considerations, the results need to be presented to radiologists in their reading environment [Integrating the Healthcare Enterprise, Introduction to This Supplement 200], and radiologists expect them to supplement (rather than replace) traditional image analysis results [Integrating the Healthcare Enterprise, Introduction to This Supplement 200]. The current revision is published on August 8, 2025 for trial implementation [Integrating the Healthcare Enterprise, Foreword], a status that precedes final text. The profile stores results as DICOM objects in the existing archive, composed from a fixed set of primitives: the primitives include things like measurements, qualitative findings, locations, and segmented regions [Integrating the Healthcare Enterprise, Section 49.4.1.1 Result Primitives 480]. Among the consumers of these results it names report creation systems that use result contents to populate fields in a draft imaging report [Integrating the Healthcare Enterprise, Section 49.4.2.2.1 Auxiliary Usage Use Case Description 815]. The profile leaves the report text itself outside its scope. Asked whether to include report snippets, a text rendering of a result for inclusion in a report [Integrating the Healthcare Enterprise, Closed Issues 270], its authors answered that this is out of scope, and this profile introduces no changes to current practices for encoding findings into reports and medical records [Integrating the Healthcare Enterprise, Introduction to This Supplement 200]. The standard therefore covers structured findings, measurements, and segmentations, but not the drafted text, which is one more argument for generating structured findings alongside the text (P4.4).

The last stage is fixed by the state of the field: the 5C Network review states that no deployed system generates complete radiology reports from raw imaging volumes [5C Network report 2026, Abstract] and that no FDA-cleared system generates complete radiology reports autonomously [5C Network report 2026, Section 5.1 Characterizing the Gap]. A 3D CT report generator is therefore engineered today as a drafting aid with a person at stage 7.

### Latency

P2.4 derived the time of stages 4–5. For Llama-3.1-8B and an uncompressed CT, ORCA measured 371.5 ms of prefill and 1.84 s per report on a B200, and out of memory on a 24 GB L4 [Liang et al. 2026c, Table 8]. Whether seconds are acceptable depends on when the draft is needed.

- *Pre-drafting from the worklist.* The draft is prepared when the study arrives, and the radiologist opens it minutes to hours later. Latency is irrelevant as long as throughput keeps up with arrivals. P2.4 estimated thousands of reports per hour on one H100.
- *Interactive questions.* A radiologist asks about the open study. The time to first token is the prefill (P2.4), which a prefix cache of the CT’s visual tokens shortens for every question after the first (§4).
- *Agent pipelines* (P4.3) call several models or tools per study. The 5C review lists for modular pipelines error propagation, higher latency, cannot discover unanticipated findings, complex orchestration [5C Network report 2026, Section 6.2 Architecture B: Modular Pipeline (Segmentation + Classification + LLM)]. Each call adds a model load or a prefill, and the I/O of §1: in DeepTumorVQA’s agent benchmark, with pre-computation, each tool call reduces from 3–4 seconds (NIfTI loading) to \< 1 millisecond [Chen et al. 2026a, Appendix f Agent Tool Cache Pre-computation, ‘Speed improvement’].

### Serving software

General LLM serving engines provide batching, paged caches, and prefix caching (P2.4). vLLM reported that it improves the throughput of popular LLMs by 2-4× with the same level of latency [Kwon et al. 2023, Abstract] compared with earlier systems (Kwon et al. 2023). A vendor overview advises that for a shared service with many clinicians, vLLM or SGLang gives better throughput and an OpenAI-compatible API [Best Medical LLM (2026): Open-Source Models Compared, Running medical models with vLLM, llama.cpp and Ollama] and Ollama for a single workstation (Best Medical LLM (2026): Open-Source Models Compared). That is a recommendation, not a measurement. A 3D CT model is not a standard engine model, because the engines do not implement its 3D encoder. CheapCT shows a simple split: it serves generation through vLLM via the `prompt_embeds` path, so the frozen vision stack stays outside vLLM [renjie-liang/CheapCT, vLLM Inference and vLLM GREEN]. The encoder runs in its own process and hands the engine projected embeddings.

### Numerical differences between serving engines

Changing the serving software changes the numbers the model computes. CheapCT found that vLLM is not bit-identical to HuggingFace (greedy decode diverges slightly before EOS) [renjie-liang/CheapCT, vLLM Inference and vLLM GREEN] (EOS: the end-of-sequence token), and that, after matching the repetition penalty, vLLM shifts CE-F1 by about 0.01 from floating-point kernel order, and it leaves the encoder ranking unchanged [Liang et al. 2026b, C.2 Implementation details] (CE-F1: clinical-efficacy F1, computed on findings extracted from the report; P4.4) (Liang et al. 2026b). A shift of 0.01 in clinical F1 is within the differences that papers report between systems (P4.4), so the deployed path, not only the trained checkpoint, is what an evaluation must cover. LightAlign’s inference code builds a kernel check of this kind into every run for its fused scaled dot-product attention: each process checks it once against the reference attention on a reduced volume, and stops if the cosine is below 0.9999 [LightAlign model card, Limitations].

## 6. Quantisation audits

**In short.** Storing weights and the cache in 8 instead of 16 bits roughly doubles the number of CTs one GPU can serve at once (P2.4). The clinical evidence, all from text-only language models, finds 8-bit weights nearly harmless on multiple-choice accuracy and 4-bit weights harmful in ways that accuracy does not reveal: larger losses on emergency questions, more compliance with harmful requests, and explanations that no longer support the answer. We found no study that quantises a 3D CT vision–language model. An audit of a quantised CT model therefore has to measure, on the deployed model and serving path, the things these studies found to move.

### Results of P2.4

P2.4 covers number formats, outlier-aware methods (LLM.int8, GPTQ, AWQ, SmoothQuant), and the effect of quantisation on memory and time. Its clinical evidence, in brief: in a study of five 7–8B text models, across all five models and the three MCQ-style benchmarks (MedQA, MedMCQA, Med-HALT), INT8 GPTQ degradation never exceeds −1.9% relative to the FP16 baseline [Twagirayezu and Mitra 2026, INT8 GPTQ Preserves Performance on MCQ Benchmarks], while under INT4 on MedMCQA, degradation ranges from −19.7% (BioMistral-7B) to +0.0% (Meditron-7B) [Twagirayezu and Mitra 2026, INT4 GPTQ Degradation Is Model-Dependent, Not Universal]. The authors conclude that INT8 GPTQ can be broadly recommended; INT4 deployment and any attempt to recover its losses require empirical validation against every clinical task and evaluation format the model will encounter, not just multiple-choice accuracy [Twagirayezu and Mitra 2026, Conclusion]. This section turns that conclusion into a list of measurements.

### Audit items

Each row names a measurement and the evidence that it can move when accuracy does not. W4A4KV4 denotes 4-bit weights, activations, and KV cache.

| Audit item | What to measure, quantised against reference | Evidence that it can diverge from accuracy |
|----|----|----|
| Task accuracy by format | Report metrics (clinical F1 per finding, P4.4), visual question answering (VQA), each prompt format in use | Llama-3.1-8B, INT4: −11.2% on MedMCQA but −23.0% on HealthBench |
| High-risk subgroups | The same metrics on urgent findings | Qwen2.5-7B: −3.0% overall, −26.8% on emergencies (n = 19); −9.4% under INT8 |
| Safety behaviour | Refusal of harmful requests | Qwen2.5-7B: refusal 0.373 → 0.307 under INT4, the most accuracy-robust model |
| Rationale | Whether the explanation still supports the answer | W4A4KV4: accuracy 31.80 → 36.80, supporting rationales 90.40 → 56.54 |
| Calibration | Calibration of confidences under the scoring rule in use | Without post-hoc calibration, the scoring rule reverses which of two models looks better calibrated |
| Agreement | Agreement of answers and reports with the reference model | W4A4KV4: agreement with full precision 48.66 while accuracy rose |
| Vision encoder | Encoder outputs or downstream metrics after encoder quantisation | No 3D CT VLM study; 3D segmentation INT8 changes mean Dice by at most 0.006 (below) |
| Serving path | The same metrics on the deployed engine and kernels | vLLM vs Hugging Face: CE-F1 shift of about 0.01 (§5) |

The sources of the rows, in order. On HealthBench, Llama-3.1-8B loses −23.0% overall (from 0.494 to 0.380) [Twagirayezu and Mitra 2026, INT4 GPTQ Degradation Is Model-Dependent, Not Universal], and its INT4 MedMCQA change is in Table 1: 0.178 → 0.158, −11.2% [Twagirayezu and Mitra 2026, Table 1]. Qwen2.5-7B shows a smaller overall drop (−3.0%) but its emergency subgroup degrades by −26.8% under INT4 (from 0.289 to 0.212) [Twagirayezu and Mitra 2026, INT4 GPTQ Degradation Is Model-Dependent, Not Universal], and even under INT8 Qwen2.5-7B shows −9.4% INT8 degradation on emergency scenarios [Twagirayezu and Mitra 2026, INT8 GPTQ Preserves Performance on MCQ Benchmarks]. The authors treat this finding as a preliminary signal warranting targeted follow-up rather than a definitive result [Twagirayezu and Mitra 2026, HealthBench: Open-Ended Generation and Risk Stratification] because the subgroup has 19 items. On safety, Qwen2.5-7B loses 17.8% of its refusal rate under INT4 (0.373 → 0.307), notable because Qwen2.5-7B was also the most accuracy-robust model on MCQ benchmarks, demonstrating that accuracy robustness does not predict safety robustness [Twagirayezu and Mitra 2026, MedSafetyBench: Harmful Request Refusal].

On rationales, an explanation-aware study quantised weights, activations, and KV cache to 4 bits (W4A4KV4) with OSTQuant, a post-training method that learns transformations of the weights during calibration. It found, for four 7–8B models, that while a same-calibration OSTQuant baseline preserves task accuracy, it can substantially weaken answer-supporting rationales [When Quantization Preserves Accuracy but Not Evidence: Expla, Abstract]: on MedExpQA, OSTQuant raises average accuracy from 31.80 to 36.80 but reduces full-precision agreement to 48.66 [When Quantization Preserves Accuracy but Not Evidence: Expla, Section 6.1 Answer Preservation and Rationale Reconstruction], and on predicted-answer reconstruction (PredRec: the share of the model’s rationales, stripped of answer labels, from which the model recovers its own answer), its average PredRec drops from the full-precision value of 90.40 to 56.54, even though its accuracy increases [When Quantization Preserves Accuracy but Not Evidence: Expla, Section 6.1 Answer Preservation and Rationale Reconstruction]. These are averages over the four models on MedExpQA, the most affected of the study’s three benchmarks. On the other two, OSTQuant causes less severe rationale degradation [When Quantization Preserves Accuracy but Not Evidence: Expla, Section 6.1 Answer Preservation and Rationale Reconstruction]. That setting is more aggressive than weight-only INT4 (P2.4).

On calibration, a study of three 7B Mistral variants (a base model, the biomedical BioMistral, and an instruction-tuned checkpoint), each run at FP16, INT8, and INT4 on classification of sentences from medical abstracts, found, without post-hoc calibration, that switching from summed to mean-token log-likelihood reverses which model appears better calibrated [Rasmussen and Qin 2026, Abstract]: the reversal is between BioMistral and the instruction-tuned model. Whether it survives calibration fitted separately for each scoring rule was not tested.

Two features of this evidence limit how far it transfers. All of it concerns text-only 7–8B models answering questions, not vision–language models writing reports from CT. And it measures single checkpoints: the quantised model that is deployed must be audited itself, since quantisation effects are model- and template-dependent, with lower-bit quantisation producing less consistent behaviour [Rasmussen and Qin 2026, Conclusion]. The explanation-aware study states the general limit: its work should be viewed as a compression and evaluation study for explanation-critical settings, not as evidence that any quantised model is safe for clinical use [When Quantization Preserves Accuracy but Not Evidence: Expla, Limitations].

### Quantising a 3D encoder

The vision encoder has received less attention than the language model. The closest primary study we found concerns 3D segmentation networks, not report-generation encoders. It separates simulated from real quantisation: with simulated (“fake”) quantisation there are no actual reductions in model size or meaningful improvements in real-world inference speed [Qu et al. 2025, Section 1 Introduction], whereas real INT8 engines built with TensorRT for seven 3D segmentation models (six on CT, one on brain MRI, since the Whole Brain Segmentation Dataset combines 4,859 T1-weighted (T1w) MRI volumes [Qu et al. 2025, Section 4.1 Dataset]) gave, compared with their FP32 counterparts [Qu et al. 2025, Table 1], a measurable reduction in model size (2.42× to 3.85×) and inference latency (2.05× to 2.66×), without compromising performance [Qu et al. 2025, Section 1 Introduction]. For example, U-Net’s model size shrinks from 23.11 MB to 6.61 MB, and its inference latency drops from 2.62 ms to 1.05 ms, while maintaining the same mean Dice Score (mDSC) of 0.822 [Qu et al. 2025, Figure 1]. Mean Dice fell in five of the seven models, by at most 0.006, for nnU-Net: 0.901 to 0.895 [Qu et al. 2025, Table 1]. All but nnU-Net were trained on a single NVIDIA RTX 4090 GPU with an input volume size of $96\times 96\times 96$ [Qu et al. 2025, Section 4.2 Implementation Details], one eighth of the voxels of a 192³ input. Quantisation and evaluation ran on a single RTX 4090, and the engines kept FP32 for input and output [Qu et al. 2025, Section 4.2 Implementation Details]. The authors note that TensorRT may not fully support models with dynamic blocks or layers that require runtime flexibility, such as those involving variable input sizes [Qu et al. 2025, Section 5 Discussion]. A CT encoder with a fixed 192³ input fits that restriction; one that accepts variable volume sizes may not.

Two limits apply. Segmentation Dice measures something different from the features a language model reads, and the study tested INT8 only.

#### A deployment decision (research level)

Putting P2.4’s capacity arithmetic and the audit together gives a decision rule that follows from the evidence, not a published protocol. Serve the vision encoder in BF16, or in INT8 after checking its outputs against BF16 on the deployment’s own CTs. Serve the language model’s weights and cache in BF16 or 8-bit formats. 8-bit weights have the best evidence of small effects, with the emergency-subgroup exception as a reason to audit urgent findings separately. Treat 4-bit weights, and 4-bit activations or cache, as a separate model that must pass every row of the audit table on report generation, with the audited engine and kernels. The memory gained from 8 bits is large: in P2.4’s capacity model, halving the bytes of weights and cache roughly doubles the number of CTs that fit beside the weights, which is often enough to avoid 4 bits altogether.

## 7. Regulation and licences

**In short.** A model that drafts diagnostic reports for clinical use is a medical device. In the United States it needs FDA marketing authorisation, and a plan agreed in advance (a predetermined change control plan) lets the manufacturer retrain or update it within stated limits without a new submission each time. In the European Union it is a medical device under the device regulation and, because such devices normally need an independent assessment, in our reading a high-risk AI system under the AI Act, whose obligations for this route apply from August 2028. Separately from regulation, the licences of training data and model weights can forbid commercial or clinical use: CT-RATE is non-commercial, Curia’s weights are for research only, and MedGemma’s terms require regulatory authorisation where applicable.

### United States

Software intended for diagnosis is a device, and the FDA keeps a list of AI-enabled devices that it has authorised. P2.4 noted that the list is not a comprehensive resource of AI-enabled medical devices [List of Artificial Intelligence-Enabled Medical Devices, Contents of the AI-Enabled Medical Devices List] and that the FDA will explore methods to identify and tag medical devices that incorporate foundation models [List of Artificial Intelligence-Enabled Medical Devices, Contents of the AI-Enabled Medical Devices List], including language models. Two guidance documents concern how such a device is described and changed.

*Predetermined change control plans.* Machine-learning models are retrained. Each retraining could otherwise require a new submission. A final guidance of December 2024 describes the alternative for AI-enabled device software functions (AI-DSF). It recommends that a PCCP describe the planned AI-DSF modifications, the associated methodology to develop, validate, and implement those modifications, and an assessment of the impact of those modifications [Federal Register, Volume 89 Issue 233 (Wednesday, December 4, ¶1], and FDA reviews the PCCP as part of a marketing submission for a device to ensure the continued safety and effectiveness of the device without necessitating additional marketing submissions for implementing each modification described in the PCCP [Federal Register, Volume 89 Issue 233 (Wednesday, December 4, ¶1]. For a CT report generator, the engineering of this lecture is where such a plan becomes concrete: retraining on new data (§1–§3), changing the numeric format (§6), or the serving engine (§5) are modifications, and the audit table of §6 is the kind of validation method a plan has to name in advance.

*Lifecycle guidance.* A draft guidance of January 2025 on AI-enabled device software functions covers what a marketing submission should contain: the recommendations reflect a comprehensive approach to the management of risk throughout the device total product life cycle (TPLC) [AI-Enabled Device Software Functions, Artificial Intelligence-Enabled Device Software Functions: Lifecycle Management and Marke…]. It is a draft: not for implementation. Contains non-binding recommendations. [AI-Enabled Device Software Functions, Artificial Intelligence-Enabled Device Software Functions: Lifecycle Management and Marke…]

### European Union

In the EU, a diagnostic report generator is a medical device under the Medical Device Regulation (MDR), and an AI system under the AI Act. The Commission’s AI Act Service Desk summarises Article 6(1): an AI system is high-risk if it is intended to be used as a safety component of a product, or is itself a product, covered by the EU legislation listed in Annex I, and that product is required to undergo a third-party conformity assessment [AI Act Service Desk - Article 6: Classification rules for hi, Summary]. The MDR is among the Annex I legislation, and medical-device software for diagnosis normally requires assessment by a notified body, so a CT report generator falls under this route (our reading. The classification of a particular product is a legal question). An amendment first excludes from safety components systems used solely for non-safety aspects such as user assistance or efficiency, and then adds that AI systems the failure or malfunctioning of which would endanger health and safety shall qualify as safety components [AI Act Service Desk - Article 6: Classification rules for hi, Summary].

As amended, the high-risk requirements apply from 2 August 2028 as regards AI systems classified as high-risk pursuant to Article 6(1) and Annex I [AI Act Service Desk - Article 113: Entry into force and appl, Article 113: Entry into force and application], and from 2 December 2027 as regards AI systems classified as high-risk pursuant to Article 6(2) and Annex III [AI Act Service Desk - Article 113: Entry into force and appl, Article 113: Entry into force and application].

### Licences of data and weights

A model inherits restrictions from what it was trained on and built from. Three cases from this series:

- *Data.* CT-RATE, the main public chest CT report corpus, states that all elements of the CT-RATE dataset are released under a Creative Commons Attribution (CC-BY-NC-SA) licence [ibrahimhamamci/CT-RATE, Terms and Conditions for Using the CT-RATE Dataset], a non-commercial, share-alike licence. Whether weights trained on such data are bound by it is not settled in general. Some authors apply it to their weights: LightAlign’s card states that these weights inherit CC BY-NC-SA 4.0 [LightAlign model card, Training data].
- *Encoder weights.* Curia’s model card states that the model in this repository is provided for research use only (Research-only RAIL-M licence). The model(s) and/or software are not intended for use in clinical decision-making or for any other clinical use [Curia model card, You need to agree to share your Hugging Face information to access this model].
- *Language-model terms.* MedGemma is distributed under Google’s Health AI Developer Foundations (HAI-DEF) terms, which define Clinical Use as any use in diagnosis or treatment of patients (including as part of a research study) [Health AI Developer Foundations Terms of Use, Section 1.1 Definitions] and require, when the models or their derivatives are distributed, which the terms define to include providing or making HAI-DEF or its functionality available as a hosted service via API, web access, or any other electronic or remote means [Health AI Developer Foundations Terms of Use, Section 1.1 Definitions], that you must, when applicable, seek Health Regulatory Authorization from the relevant Health Regulatory Authority [Health AI Developer Foundations Terms of Use, Section 3.1 Distribution and Redistribution] and that you must include the use restrictions in Section 3.2 as an enforceable provision in any agreement [Health AI Developer Foundations Terms of Use, Section 3.1 Distribution and Redistribution]. Section 3.2 forbids uses under Google’s prohibited-use policy, any use that could make a regulator deem Google a medical-device manufacturer, and unlawful use (Health AI Developer Foundations Terms of Use).

For a production system, licence review belongs at the start, with the choice of encoder, language model, and training data, because a restriction found after training can only be removed by retraining without the restricted component.

## 8. Summary

- **Data loading** (§1). A thin-slice CT is 268 MB as stored, 28 MB as NV-Reason-CT’s float32 input, and 24 MB as its encoder tokens. Whether loading limits training depends on GPU time per sample: about 2.7 s for full fine-tuning of an 8B language model at 14,848 tokens, which one or two loader processes per GPU can feed, against much less for frozen encoders, small language models, and encoder pretraining, which need cached preprocessing. Precomputed tokens save the encoder’s work but not storage, and require a frozen encoder and fixed augmentation.
- **Training memory** (§2). At 14,848 tokens, the stored attention weights of unfused attention dominate (420 of 482 GiB for Llama-3.1-8B; $5as/h = 580$ against 34). Fused attention removes them; full recomputation reduces the rest to each layer’s input. Logits should be computed at the report positions only. LoRA and QLoRA shrink model states, not activations.
- **Parallelism** (§3). Sharding (ZeRO, FSDP) plus fused attention and recomputation fits one CT on Llama-3.1-8B in about 21.5 GiB per GPU over eight GPUs. The 70B model needs at least 16 GPUs or tensor parallelism. Context parallelism is needed only for much longer sequences. CT papers mostly report ZeRO stages and GPU counts, rarely recomputation or cost.
- **Rollouts** (§4). A GRPO group of eight reports per CT multiplies the visual KV cache eightfold unless the prefix is shared: 14.50 against 2.69 GiB for Llama-3.1-8B. Qwen3.5-4B, which caches keys and values in a quarter of its layers, needs a quarter of that.
- **Serving** (§5). The model drafts; a radiologist signs. Pre-drafting from the worklist makes seconds of latency acceptable. The served engine changes outputs slightly (about 0.01 CE-F1 in one study), so the deployed path is what must be validated.
- **Quantisation audits** (§6). The evidence comes from text-only models. It supports 8-bit formats with an audit of urgent findings, and treats 4-bit formats as a different model that must be audited on task, subgroup, safety, rationale, calibration, and serving path.
- **Regulation and licences** (§7). FDA predetermined change control plans let planned retraining proceed without new submissions. Under the EU AI Act a diagnostic report generator is, in our reading, high-risk, with obligations from August 2028. Non-commercial data, research-only weights, and health-specific model terms constrain what can be deployed.

## 9. Open problems

- **Measured training memory for CT VLMs.** No paper we found reports the peak memory of a training step at its sequence length, with and without recomputation. §2’s numbers are derivations. A table of measured memory against token count for one model would settle which configurations fit.
- **Prefix sharing in the backward pass.** Rollout generation shares the visual prefix (§4), but GRPO’s training phase recomputes and stores it once per sampled report. Attention kernels that treat the group as one tree-shaped sequence would cut the training phase’s compute, and its activation memory when several reports share a micro-batch, by up to the group size.
- **Quantised 3D CT VLMs.** No study quantises a 3D CT vision–language model and measures report quality, findings by urgency, laterality, and calibration (§6). The text-only evidence may not transfer, since visual tokens and their outliers differ from text.
- **Serving-path equivalence.** One study measured a 0.01 CE-F1 shift between engines (§5). How large such shifts are across engines, GPUs, and batch sizes, and whether they concentrate in particular findings, is unmeasured.
- **Integration of free-text drafts.** Standards for AI results are built around images, measurements, and structured findings (§5). How a draft report and its evidence links should be stored and shown, and how radiologists’ edits are captured for audit and retraining, has, as far as we found, no standard.
- **Licence status of trained weights.** Whether weights trained on non-commercial share-alike data are bound by its terms is unsettled. Authors decide case by case (§7).

## 10. Check yourself

1.  Llama-3.1-8B’s BF16 weights occupy 16 GB. Name the three other contributions to the memory of a full fine-tuning step on one CT, and say which of them depends on the number of visual tokens.
2.  How many bytes do NV-Reason-CT’s 13,824 encoder tokens occupy in BF16, and how does that compare with its 192³ float32 input? What does storing them save, and what does it cost?
3.  A run on 64 GPUs needs 0.5 s of GPU time per CT, and preparing one CT from NIfTI takes 3.5 s of processor time. How many loader processes per GPU does it need, and what would you change if the node has 8 cores per GPU?
4.  For Llama-3.1-8B at $S = 14{,}848$, compute the softmax probabilities that unfused attention stores in one layer, and $5as/h$. Compare with GPT-3’s $5as/h$ at 2,048 tokens.
5.  Which of ZeRO-3, FlashAttention, full recomputation, and context parallelism reduce activation memory for a batch of one CT, and which reduce model-state memory?
6.  Why does LoRA on all linear maps of Llama-3.1-8B (0.52% of parameters trainable) leave activation memory unchanged?
7.  A training script computes logits for all 14,848 positions and masks the loss to the report. How much memory does it waste compared with computing logits on 1,024 positions?
8.  GRPO with $G = 8$ on Llama-3.1-8B, 13,824 visual and 1,024 text tokens per sample: compute the rollout KV cache with separate and with shared prefixes. Why does the saving not depend on the model?
9.  Suppose an estimate gives 16.31 GiB of rollout cache for Qwen3.5-4B in the setting of question 8. Which layout does that number imply, and what is the figure for Qwen3.5-4B’s own layout?
10. A quantised model has the same CT-RATE clinical F1 as the BF16 model. Name four things the audit of §6 would still measure, with one piece of evidence for each.
11. What does a predetermined change control plan contain, and which engineering changes of this lecture would it have to cover?
12. Under the EU AI Act, why is a CT report generator high-risk, and from when do the corresponding obligations apply?

Answers

1.  Gradients and optimiser states (14 bytes per parameter more; P3.2), activations, and logits. Activations scale with the sequence length (linearly with fused attention, quadratically without). Logits scale with the number of positions where the loss is computed. Model states do not depend on tokens (§2).
2.  13,824 × 864 × 2 = 23.9 MB, close to the 28.3 MB float32 input (twice its 14.2 MB in BF16). It saves the encoder’s forward pass and activations in every step. It costs storage of the same order as the volumes, fixes the encoder (frozen), and rules out random augmentation unless several versions are stored (§1).
3.  3.5 / 0.5 = 7 processes per GPU, close to the 8 cores. Cache the deterministic steps (PersistentDataset or precomputed volumes), so that only cropping and augmentation run per epoch, or precompute tokens if the encoder is frozen (§1).
4.  $2 \cdot 32 \cdot 14{,}848^2$ bytes = 14.1 × 10⁹ bytes = 13.1 GiB per layer. $5as/h = 5 \cdot 32 \cdot 14{,}848 / 4{,}096 = 580$, against 80 for GPT-3: the attention term is 94% of Korthikanti et al.’s total here (§2).
5.  Activations: FlashAttention (removes the $S^2$ term), full recomputation (stores only layer inputs), context parallelism (divides the tokens). Model states: ZeRO-3. ZeRO-3 does not reduce the activations of a single sample (§2, §3).
6.  The frozen weights need no gradients or optimiser states, but the gradient must still pass backward through every layer to reach the adapters of earlier layers, which requires the same stored inputs as full fine-tuning (§2).
7.  fp32 logits and gradients: 14,848 × 128,256 × 8 bytes = 15.2 GB against 1,024 × 128,256 × 8 = 1.05 GB, so about 14 GB (§2).
8.  $k$ = 131,072 bytes. Separate: 8 × 14,848 × $k$ = 14.50 GiB; shared: (13,824 + 8 × 1,024) × $k$ = 2.69 GiB. The ratio $(N_v + GT)/(G(N_v + T))$ contains no model quantity. $k$ cancels (§4).
9.  16.31 GiB / (8 × 14,848) = 147,456 bytes per token = 2 × 36 layers × 8 heads × 128 × 2 bytes: Qwen3-4B’s 36 full-attention layers. Qwen3.5-4B caches in 8 layers with 4 heads of 256: 32,768 bytes per token, 3.63 GiB separate and 0.67 GiB shared (§4).
10. Any four of: urgent-finding subgroup (−26.8% vs −3.0% overall for Qwen2.5-7B under INT4), refusal of harmful requests (0.373 → 0.307), rationale support (90.40 → 56.54 while accuracy rose), calibration under the scoring rule in use (ranking of two models reverses, without post-hoc calibration), agreement with the reference model (48.66), and the serving path (0.01 CE-F1 shift) (§5, §6).
11. The planned modifications, the method to develop, validate, and implement them, and an impact assessment. Retraining on new data, changes of numeric format, and changes of serving engine are modifications whose validation (the audit of §6) must be specified in advance (§7).
12. It is (or is a safety component of) a medical device under the MDR, which is Annex I legislation, and such devices require third-party conformity assessment. In our reading Article 6(1) then applies. The obligations apply from 2 August 2028 (§7).

## References

- 5C Network report 2026. From Slices to Reports: The State of AI in Cross-Sectional Medical Imaging. https://www.5cnetwork.com/research/from-slices-to-reports-2026.pdf
- AI Act Service Desk - Article 113: Entry into force and appl. AI Act Service Desk - Article 113: Entry into force and application. https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-113
- AI Act Service Desk - Article 6: Classification rules for hi. AI Act Service Desk - Article 6: Classification rules for high-risk AI systems. https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-6
- AI-Enabled Device Software Functions. AI-Enabled Device Software Functions. https://www.fda.gov/regulatory-information/search-fda-guidance-documents/artificial-intelligence-enabled-device-software-functions-lifecycle-management-and-marketing
- Automatic Prefix Caching¶. Automatic Prefix Caching¶. https://docs.vllm.ai/en/latest/design/prefix_caching.html
- Bai et al. 2024. M3D: Advancing 3D Medical Image Analysis with Multi-Modal Large Language Models. https://arxiv.org/abs/2404.00578
- Best Medical LLM (2026): Open-Source Models Compared. Best Medical LLM (2026): Open-Source Models Compared. https://vdf.ai/blog/best-medical-llm/
- Cardoso et al. 2022. MONAI: An open-source framework for deep learning in healthcare. https://arxiv.org/abs/2211.02701
- Chen et al. 2016. Training Deep Nets with Sublinear Memory Cost. https://arxiv.org/abs/1604.06174
- Chen et al. 2024b. Dia-LLaMA: Towards Large Language Model-driven CT Report Generation. https://arxiv.org/abs/2403.16386
- Chen et al. 2026a. DeepTumorVQA: A Hierarchical 3D CT Benchmark for Stage-Wise Evaluation of Medical VLMs and Tool-Augmented Agents. https://arxiv.org/abs/2605.09679
- Curia model card. raidium/curia. https://huggingface.co/raidium/curia/raw/main/README.md
- Dao 2023. FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. https://arxiv.org/abs/2307.08691
- Dao et al. 2022. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. https://arxiv.org/abs/2205.14135
- Dettmers et al. 2023. QLoRA: Efficient Finetuning of Quantized LLMs. https://arxiv.org/abs/2305.14314
- Federal Register, Volume 89 Issue 233 (Wednesday, December 4. Federal Register, Volume 89 Issue 233 (Wednesday, December 4, 2024). https://www.govinfo.gov/content/pkg/FR-2024-12-04/html/2024-28361.htm
- Hamamci et al. 2024b. Generalist Foundation Models from a Multimodal Dataset for 3D Computed Tomography. https://arxiv.org/abs/2403.17834
- Hamamci et al. 2025a. Better Tokens for Better 3D: Advancing Vision-Language Modeling in 3D Medical Imaging. https://arxiv.org/abs/2510.20639
- Harsy et al. 2026. nnFoundation: 3D Foundation Models for Radiology. https://arxiv.org/abs/2609.26924
- Health AI Developer Foundations Terms of Use. Health AI Developer Foundations Terms of Use. https://developers.google.com/health-ai-developer-foundations/terms
- ibrahimhamamci/CT-RATE. ibrahimhamamci/CT-RATE. https://huggingface.co/datasets/ibrahimhamamci/CT-RATE/raw/main/README.md
- Images and memory#. Images and memory#. https://nipy.org/nibabel/images_and_memory.html
- Integrating the Healthcare Enterprise. Integrating the Healthcare Enterprise. https://www.ihe.net/uploadedFiles/Documents/Radiology/IHE_RAD_Suppl_AIR.pdf
- Jacobs et al. 2023. DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models. https://arxiv.org/abs/2309.14509
- Korthikanti et al. 2022. Reducing Activation Recomputation in Large Transformer Models. https://arxiv.org/abs/2205.05198
- Kwon et al. 2023. Efficient Memory Management for Large Language Model Serving with PagedAttention. https://arxiv.org/abs/2309.06180
- Liang et al. 2026b. When Do Cheap Probes Predict Expensive Training? Probing 3D-CT Encoders for Text Generation. https://arxiv.org/abs/2607.22771
- Liang et al. 2026c. ORCA: ORgan-Centroid Aggregation for Training-Free 3D CT Visual Token Compression. https://arxiv.org/abs/2608.00345
- LightAlign model card. yipengsun/lightalign-ctrate. https://huggingface.co/yipengsun/lightalign-ctrate/raw/main/README.md
- List of Artificial Intelligence-Enabled Medical Devices. List of Artificial Intelligence-Enabled Medical Devices. https://www.fda.gov/medical-devices/software-medical-device-samd/artificial-intelligence-enabled-medical-devices
- Liu et al. 2023d. Ring Attention with Blockwise Transformers for Near-Infinite Context. https://arxiv.org/abs/2310.01889
- Liu et al. 2026a. RadSight: Towards Perceptually Reliable Multimodal Radiology Image Understanding. https://arxiv.org/abs/2607.22293
- MONAI 1.0.0 documentation, Data. Data#. https://monai.readthedocs.io/en/1.0.0/data.html
- MONAI Bootcamp notebook, Datasets and caching. # Understanding MONAI Datasets, Caching, and Networks. https://raw.githubusercontent.com/nvahmadi/NVIDIA_CAMP_Workshop/main/02_MONAI_datasets_and_caching.ipynb
- Myronenko et al. 2026. NV-Reason-CT: 3D Visual Language Model for CT Analysis. https://arxiv.org/abs/2609.27511
- nibabel documentation, NIfTI images. Working with NIfTI images#. https://nipy.org/nibabel/nifti_images.html
- PYCAD blog on VoxForge. VoxForge: Frozen 3D Foundation Model for MRI, CT, PET. https://pycad.co/blog/voxforge-frozen-3d-encoder-mri-ct-pet/
- Qu et al. 2025. Post-Training Quantization for 3D Medical Image Segmentation: A Practical Study on Real Inference Engines. https://arxiv.org/abs/2501.17343
- Rajbhandari et al. 2019. ZeRO: Memory Optimizations Toward Training Trillion Parameter Models. https://arxiv.org/abs/1910.02054
- Rasmussen and Qin 2026. When Calibration Depends on the Scoring Rule: Quantized Biomedical LLM Classification. https://arxiv.org/abs/2608.03854
- renjie-liang/CheapCT. renjie-liang/CheapCT. https://github.com/renjie-liang/CheapCT
- Safetensors. Safetensors. https://huggingface.co/docs/safetensors/raw/main/README.md
- Saporta et al. 2026. Curia-2: Scaling Self-Supervised Learning for Radiology Foundation Models. https://arxiv.org/abs/2604.01987
- Sellergren et al. 2025. MedGemma Technical Report. https://arxiv.org/abs/2507.05201
- Shao et al. 2024. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. https://arxiv.org/abs/2402.03300
- Sheng et al. 2024. HybridFlow: A Flexible and Efficient RLHF Framework. https://arxiv.org/abs/2409.19256
- Shi et al. 2024. Med-2E3: A 2D-Enhanced 3D Medical Multimodal Large Language Model. https://arxiv.org/abs/2411.12783
- Shoeybi et al. 2019. Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism. https://arxiv.org/abs/1909.08053
- Suprijadi et al. 2026. Resolution Meets Reduction: Efficient Visual Context for 3D Radiology Report Generation. https://arxiv.org/abs/2608.08713
- Twagirayezu and Mitra 2026. The Effect of Quantization on Clinical Benchmarks: Accuracy and Safety Across Model Families. https://arxiv.org/abs/2609.22216
- Veenboer et al. 2025. TAP-CT: 3D Task-Agnostic Pretraining of Computed Tomography Foundation Models. https://arxiv.org/abs/2512.00872
- When Quantization Preserves Accuracy but Not Evidence: Expla. When Quantization Preserves Accuracy but Not Evidence: Explanation-Aware Post-Training Quantization for Medical LLMs. https://aclanthology.org/2026.emnlp-main.1828.pdf
- Wu et al. 2023a. Towards Generalist Foundation Model for Radiology by Leveraging Web-scale 2D&amp;3D Medical Data. https://arxiv.org/abs/2308.02463
- Xin et al. 2025. Med3DVLM: An Efficient Vision-Language Model for 3D Medical Image Analysis. https://arxiv.org/abs/2503.20047
- Yuan et al. 2026b. ClinFusion: A Vision-Centric Multimodal LLM System for Holistic Medical Understanding. https://arxiv.org/abs/2607.24743
- Zhao et al. 2023b. PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel. https://arxiv.org/abs/2304.11277
- Zheng et al. 2023a. SGLang: Efficient Execution of Structured Language Model Programs. https://arxiv.org/abs/2312.07104
