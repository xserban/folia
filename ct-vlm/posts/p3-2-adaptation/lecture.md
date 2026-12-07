# Adapting the language model of a 3D CT vision–language model: frozen, LoRA, QLoRA, DoRA and full fine-tuning across dataset scales

Source: https://xserban.github.io/folia/ct-vlm/posts/p3-2-adaptation/ · Version 0.7 (2026-12-07) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Suprijadi et al. 2026, Section 3.3 Training Setup], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Reading time about 60 minutes at the default depth. This lecture belongs to Phase 3 of the series, beside P3.1 (language backbones and tokenization) and P3.3 (clinical failure modes on the language side), and reuses quantities from P2.1 (projectors) and P2.4 (memory and quantization at inference).*

## Introduction

A 3D CT vision–language model (VLM) built in the common way has three parts: a vision encoder that turns the volume into tokens, a projector that maps those tokens into the input space of a language model, and the language model that writes the report or answers the question (P2.1). The language model arrives pretrained on text, often with billions of parameters, and usually has never seen a CT token. Before it can describe a scan, some part of the model has to be trained. This lecture asks how much of the language model to train, and how.

The options form a ladder, ordered by how much of the language model changes.

1.  *Frozen.* The language model is not updated at all; only the projector (and sometimes the encoder) learns to produce inputs the fixed language model can use.
2.  *Low-rank adapters (LoRA).* Every adapted weight matrix keeps its pretrained values and receives a small trainable correction of low rank. DoRA adds a trainable length for each column of the matrix. QLoRA stores the frozen weights in 4 bits to save memory.
3.  *Full fine-tuning.* Every weight of the language model is updated, possibly together with the encoder.

Each rung changes three things at once: what the model can learn, how much GPU memory training needs, and how much of the language model’s earlier abilities survive. The Phase 3 briefing of this series claims that the published CT choices, which look contradictory, “resolve cleanly once stratified by dataset scale and task diversity”: frozen language models on small cohorts, LoRA on mid-sized ones, full fine-tuning only on corpora of several hundred thousand examples. This lecture explains each regime precisely enough to implement it (§1), computes what it costs (§2), summarises what is known about what low-rank updates learn and forget (§3), and then reads the CT papers tier by tier (§4–§7) to see which parts of the briefing’s claim were measured and which are inferred from systems that differ in many ways at once (§8).

**Running example.** CT-CHAT’s language model, Llama 3.1 8B, which its authors adapt with LoRA of rank 128, and its 70B sibling, trained on four GPUs. For the small-data end, the AMOS-MM study, which compares a frozen language model, LoRA, DoRA, and full fine-tuning on 1,287 training cases.

**Related lectures.** Which language model to choose and how it tokenises radiology text is P3.1. The failure modes that adaptation can cause or fail to fix (hallucinated findings, template collapse) are P3.3. Projector design is P2.1, and quantisation for inference and serving memory are P2.4. Staged curricula and reinforcement learning after fine-tuning belong to Phase 4.

## Background: what a training step stores

**In short.** Training a network means repeatedly nudging its weights to make the correct next word more likely. Each nudge needs more memory than the model itself: besides the weights, the computer keeps a gradient for every trained weight and, with the usual optimiser, two running averages plus a high-precision copy. For a model trained in full this comes to about eight times the memory of the weights alone. Weights that are not trained need none of this extra memory, which is the main reason adapters exist. Two risks grow with the number of trained weights: memorising a small training set (overfitting) and losing abilities the model had before (forgetting).

This section collects what the rest of the lecture assumes about training a language model. Readers who know mixed-precision training and ZeRO (the Zero Redundancy Optimizer) can skip to §1.

### The training objective

A report-generating VLM is trained by teacher forcing: the reference report is fed in, and at every position the model predicts the next token given the image tokens, the prompt, and the true preceding tokens. The loss is the cross-entropy of the true next token, averaged over the report. Resolution Meets Reduction states this setup for all its runs: all models are trained using a next-token prediction objective with teacher forcing over the report text, conditioned on the vision tokens produced by the frozen vision encoder and trainable projector [Suprijadi et al. 2026, Section 3.3 Training Setup]. Nothing in this objective rewards a correct finding more than a correct article. P3.3 returns to what that does to clinical content.

### Memory for model states

A gradient step with the Adam optimiser needs, for every trained parameter, the parameter, its gradient, and two optimizer states: Adam requires storing two optimiser states, i) the time averaged momentum and ii) variance of the gradients [Rajbhandari et al. 2019, Section 3.1 Model States: Optimizer States, Gradients and Parameters]. In mixed-precision training the forward and backward passes run in 16-bit numbers, but the mixed-precision optimiser keeps an fp32 copy of the parameters as well as an fp32 copy of all the other optimiser states [Rajbhandari et al. 2019, Section 3.1 Model States: Optimizer States, Gradients and Parameters]. The ZeRO paper adds this up: 2 bytes each for the 16-bit parameter and gradient, and 4 bytes each for the 32-bit parameter copy, momentum, and variance, so that mixed-precision Adam has K = 12; in total, this results in 16Ψ bytes of memory requirement [Rajbhandari et al. 2019, Section 3.1 Model States: Optimizer States, Gradients and Parameters] for a model of Ψ parameters (Rajbhandari et al. 2019):

$$
M_{\text{states}} = \underbrace{2\Psi}_{\text{bf16 weights}} + \underbrace{2\Psi}_{\text{bf16 gradients}} + \underbrace{(4+4+4)\Psi}_{\text{fp32 copy, momentum, variance}} = 16\,\Psi \ \text{bytes}.
$$

Their example: a model such as GPT-2 with 1.5 billion parameters needs at least 24 GB, against 3 GB for the fp16 parameters alone [Rajbhandari et al. 2019, Section 3.1 Model States: Optimizer States, Gradients and Parameters]. For our 8B running example, $16 \times 8.03\times10^{9}$ bytes is 128 GB, more than one 80 GB GPU holds before a single activation is stored (§2).

The rest of the memory is activation storage and overhead: the remaining memory is consumed by activation, temporary buffers and unusable fragmented memory [Rajbhandari et al. 2019, Section 1 Extended Introduction]. Activations grow with batch size and sequence length. For a CT VLM the sequence includes all visual tokens (P2.4). Gradient checkpointing stores only some of them and recomputes the rest during the backward pass, which costs O(√n) memory to train an n-layer network, with only the computational cost of an extra forward pass per mini-batch [Chen et al. 2016, Abstract].

### Sharding across GPUs

In plain data parallelism every GPU holds a full copy of all model states. ZeRO removes this redundancy in three cumulative stages (Rajbhandari et al. 2019): stage 1 partitions the optimiser states (4x memory reduction, same communication volume as DP [Rajbhandari et al. 2019, Section 1 Extended Introduction]), stage 2 also the gradients (8x [Rajbhandari et al. 2019, Section 1 Extended Introduction]), and stage 3 also the parameters, for which memory reduction is linear with the DP degree [Rajbhandari et al. 2019, Section 1 Extended Introduction]. The “4x” and “8x” hold when many GPUs share the states (ZeRO’s example uses 64). With four GPUs the reductions are smaller (§2). Several CT papers name the stage they used: Dia-LLaMA stage 2, Med3DVLM ZeRO2, CT-CHAT’s 70B model ZeRO-3 (§2, §5).

### Overfitting and forgetting

Two different failures grow with the number of trained parameters. Overfitting is a gap between training and test performance: the model fits the particular training reports, including their phrasing, rather than what generalises. It is a function of the training set’s size and diversity, the number of passes over it (epochs), and the model’s capacity to memorise. Catastrophic forgetting is the loss of abilities the pretrained model had and the new data do not exercise, such as general medical knowledge or following instructions outside the report template. A model can overfit without forgetting (it memorises a small set but keeps its general abilities) or forget without overfitting (it fits a large new corpus well and loses old skills). Freezing parameters limits both, at the price of limiting what can be learned.

### Learning-rate schedules

The step size of each update follows a schedule. A linear warm-up raises it from near zero over the first steps, so that large early gradients, for example from a randomly initialised projector, do not push pretrained weights far from where they started. A cosine schedule then lowers it smoothly towards zero. When several parts of the model train together, they can receive different learning rates. NV-Reason-CT gives its encoder a tenth of the base rate and its projector five times the base rate (§6).

## 1. The adaptation regimes

**In short.** Picture one weight matrix of the language model, a table of millions of numbers. *Frozen*: the table never changes; only the projector learns to speak the language model’s input language. *LoRA*: the table stays as it was, and next to it sits a correction built from two thin tables whose product has the full size. Only the thin tables are trained, so the correction is restricted to a few directions. *DoRA*: like LoRA, but the length of each column of the table is also trained separately. *QLoRA*: like LoRA, but the frozen table is stored in 4 bits to save memory. *Full fine-tuning*: every number in the table is trained. The figure shows how small the thin tables are compared with the full one.

Every regime can be written in one form. A linear layer of the language model computes $\mathbf y = W\mathbf x$ with a pretrained matrix $W_0 \in \mathbb R^{d\times k}$ (output width $d$, input width $k$, in LoRA’s notation). Adaptation replaces $W_0$ by an effective matrix $W'$ used in the forward pass, and trains a set of parameters $\Theta$. A decoder layer of Llama 3.1 8B has seven such matrices: the query, key, value, and output projections of attention, and the gate, up, and down projections of the feed-forward block (MLP).

### Frozen language model

$$
W' = W_0, \qquad \Theta = \{\text{projector}\}\ (\text{and possibly the encoder}).
$$

The language model receives gradients only to pass them back to its inputs. None of its weights change. LLaVA’s first stage is the template: in training, we keep both the visual encoder and LLM weights frozen, and maximise the likelihood with trainable parameters θ = W (the projection matrix) only [Liu et al. 2023a, Section 4.2 Training, ‘Stage 1: Pre-training for Feature Alignment’], which the authors describe as training a compatible visual tokeniser for the frozen LLM [Liu et al. 2023a, Section 4.2 Training, ‘Stage 1: Pre-training for Feature Alignment’]. Almost every CT system in this lecture starts with such a stage (§5); AMOS-MM’s best configuration (§4) never leaves it. CLarGen (§7) also keeps its language model frozen, but differently: it passes no visual tokens to the language model at all, only predicted labels and retrieved reports as text, at inference time.

### LoRA

Low-rank adaptation (LoRA) freezes the pre-trained model weights and injects trainable rank decomposition matrices into each layer of the Transformer architecture [Hu et al. 2021, Abstract]:

$$
W' = W_0 + \tfrac{\alpha}{r}\,BA, \qquad B\in\mathbb R^{d\times r},\ A\in\mathbb R^{r\times k},\ r \ll \min(d,k), \qquad \Theta = \{A, B\}\ \text{per adapted matrix}.
$$

The product $BA$ is a $d\times k$ matrix of rank at most $r$: it can change $W_0$ only within an $r$-dimensional subspace of outputs. The motivation is a hypothesis about fine-tuning itself: we hypothesise that the change in weights during model adaptation also has a low “intrinsic rank” [Hu et al. 2021, Section 1 Introduction] (§3 examines it). Three details matter in practice.

- *Initialisation.* A random Gaussian initialisation for A and zero for B, so ΔW = BA is zero at the beginning of training [Hu et al. 2021, Section 4.1 Low-Rank-Parametrized Update Matrices]: training starts exactly from the pretrained model.
- *Scaling.* The update is multiplied by $\alpha/r$. The LoRA authors note that when optimising with Adam, tuning α is roughly the same as tuning the learning rate [Hu et al. 2021, Section 4.1 Low-Rank-Parametrized Update Matrices]. CT papers report $\alpha = 2r$ (Resolution Meets Reduction, CT-CHAT, M3D, Med3DVLM) or $\alpha = 4r$ (Dia-LLaMA: rank 8, alpha 32).
- *Merging.* After training, we can explicitly compute and store W = W0 + BA and perform inference as usual [Hu et al. 2021, Section 4.1 Low-Rank-Parametrized Update Matrices], so a merged LoRA model costs nothing extra at inference.

Which matrices receive adapters (the *target modules*) is a separate choice. The original study adapted only the attention weights and froze the MLP modules [Hu et al. 2021, Section 4.2 Applying LoRA to Transformer]. Later work found that this is too little for harder tasks (§3).

**Worked example: one matrix.** Take the down projection of a Llama 3.1 8B layer, $d = 4{,}096$ outputs and $k = 14{,}336$ inputs, 58.7 million weights. LoRA of rank 16 adds $16 \times (4{,}096 + 14{,}336) = 294{,}912$ trainable parameters, 0.50% of the matrix. Rank 128, CT-CHAT’s setting, adds 2.36 million, 4.0%.

**Figure 1.** One weight matrix of Llama 3.1 8B under four regimes, drawn to scale. Slate: frozen weights, teal: trained parameters. LoRA trains the thin factors $B$ ($d\times r$) and $A$ ($r\times k$) beside the frozen $W_0$. DoRA adds one trained magnitude per column, and full fine-tuning trains the whole matrix. The readout gives the trained parameters of this matrix and of all 224 matrices of the model (32 layers of 7, and under full fine-tuning, the embeddings as well). For the default, the down projection at rank 16, LoRA trains 294,912 of 58.7 million weights (0.50%). *Try:* raise the rank to 128 (CT-CHAT) and switch to the key projection, whose output is only 1,024 wide because of grouped-query attention.

### DoRA

DoRA starts from the observation, discussed in §3, that LoRA and full fine-tuning change the lengths and the directions of weight columns in different patterns. It initially decomposes the pre-trained weight into its magnitude and directional components and finetunes both of them; because the directional component is large in terms of parameter numbers, it further decomposes it with LoRA [Liu et al. 2024b, Section 4.1 Weight- D ecomposed L o w- R ank A daptation]:

$$
W' = \mathbf m \,\frac{W_0 + \tfrac{\alpha}{r}BA}{\big\|W_0 + \tfrac{\alpha}{r}BA\big\|_c}, \qquad \mathbf m\in\mathbb R^{1\times k}\ \text{initialised to}\ \|W_0\|_c, \qquad \Theta = \{A, B, \mathbf m\}.
$$

Here $\|\cdot\|_c$ is the norm of each column, so the fraction has unit-length columns (the direction) and $\mathbf m$ rescales each column (the magnitude). The authors keep V frozen and m a trainable vector [Liu et al. 2024b, Section 4.1 Weight- D ecomposed L o w- R ank A daptation] ($V$ is their symbol for the directional matrix, initialised to $W_0$; the update $BA$ is added to it), and the result can be merged with the pre-trained weight before inference, thereby not introducing any additional latency [Liu et al. 2024b, Section 4.1 Weight- D ecomposed L o w- R ank A daptation]. The magnitudes add one number per column: for the 224 matrices of Llama 3.1 8B, 1.25 million parameters with the $k = d_{\text{in}}$ columns of the equation (1.38 million if the norms are taken over the $d_{\text{out}}$ rows instead), against 41.9 million LoRA parameters at rank 16 (§2). The cost is in training: the normalisation necessitates extra memory during backpropagation [Liu et al. 2024b, Section 4.3 Reduction of Training Overhead], which DoRA reduces by treating the column norm as a constant in the backward pass.

### QLoRA

QLoRA keeps LoRA’s trainable part and compresses the frozen part. It backpropagates gradients through a frozen, 4-bit quantised pretrained language model into Low Rank Adapters [Dettmers et al. 2023, Abstract]:

$$
W' = \operatorname{dequant}_{\text{bf16}}\!\big(W_0^{\text{NF4}}\big) + \tfrac{\alpha}{r}\,BA, \qquad \Theta = \{A, B\}.
$$

It has three components. *4-bit NormalFloat* (NF4) is a quantization format whose sixteen levels are placed at quantiles of a normal distribution, a scheme that ensures each quantisation bin has an equal number of values assigned from the input tensor [Dettmers et al. 2023, Section 3 QLoRA Finetuning, ‘4-bit NormalFloat Quantization’]; pretrained weights are roughly normal, so the levels are used evenly. *Double quantisation* stores the per-block scaling constants themselves in 8 bits, which reduces the memory footprint per parameter from 0.5 bits to 0.127 bits [Dettmers et al. 2023, Section 3 QLoRA Finetuning, ‘Double Quantization’], so a weight costs about 4.13 bits. *Paged optimisers* move optimiser states to CPU memory when a long sequence causes a spike. Computation is not done in 4 bits: whenever a QLoRA weight tensor is used, we dequantise the tensor to BFloat16, and then perform a matrix multiplication in 16-bit [Dettmers et al. 2023, Section 3 QLoRA Finetuning]. QLoRA therefore saves memory and costs some time. It changes nothing about which parameters learn. None of the CT papers read for this lecture reports training with QLoRA (§8).

### Full fine-tuning

$$
W' = W_0 + \Delta W, \qquad \Delta W\in\mathbb R^{d\times k}\ \text{unconstrained}, \qquad \Theta = \{\text{all weights of the language model}\}\ (\text{often also projector and encoder}).
$$

Every weight receives a gradient and optimiser states (16 bytes per parameter, Background). In the CT literature this is called supervised fine-tuning (SFT) or continued pretraining. MedGemma 1.5 calls its stage Continued Pretraining (supervised finetuning of LLM) [Sellergren et al. 2026, Section 2 Methods], and NV-Reason-CT fine-tunes encoder, projector, and language model together (§6).

#### Earlier parameter-efficient methods (research level)

LoRA belongs to a family of parameter-efficient fine-tuning (PEFT) methods that train a small set of parameters and freeze the rest. Three earlier methods mark out the alternatives.

- *Adapters* insert small bottleneck networks between the layers. On GLUE they attain within 0.4% of the performance of full fine-tuning, adding only 3.6% parameters per task [Houlsby et al. 2019, Abstract]. Unlike LoRA’s, their weights cannot be folded into the existing matrices: our learned weights can be merged with the main weights during inference, thus not introducing any latency, which is not the case for the adapter layers [Hu et al. 2021, Section 6 Related Works].
- *Prefix tuning* keeps language model parameters frozen, but optimises a small continuous task-specific vector (called the prefix) [Li and Liang 2021, Abstract], which later tokens attend to as if it were extra input. By learning only 0.1% of the parameters, prefix-tuning obtains comparable performance in the full data setting, outperforms fine-tuning in low-data settings [Li and Liang 2021, Abstract]. A projector that maps visual features into the language model’s input space is related: it, too, writes vectors that a frozen model reads as tokens.
- *BitFit* trains only the bias-terms of the model (or a subset of them) [Ben-Zaken et al. 2021, Abstract] and with small-to-medium training data is competitive with (and sometimes better than) fine-tuning the entire model [Ben-Zaken et al. 2021, Abstract] on BERT. Its authors read this as support for the view that finetuning is mainly about exposing knowledge induced by language-modelling training, rather than learning new task-specific linguistic knowledge [Ben-Zaken et al. 2021, Abstract].

The low-data results of prefix tuning and BitFit come from text classification and generation with models of a few hundred million parameters. They are context for the AMOS-MM result of §4, not evidence about CT.

## 2. Memory and compute

**In short.** For an 8-billion-parameter language model, training every weight needs about 128 GB just for the weights, gradients, and optimiser bookkeeping, more than the largest common GPU. With LoRA the weights still have to be in memory (about 16 GB in 16-bit numbers), but the bookkeeping is needed only for the small adapters, so the total falls to about 17 to 21 GB. QLoRA shrinks the frozen weights to about a quarter, to roughly 6 GB plus adapters. These savings are reliably in memory, not in computing time: LoRA still runs the whole model forwards and backwards. In one measurement on a 7B model it trained about 15% slower than full fine-tuning at the same batch size, while the original LoRA paper measured a speedup on a 175B model. This saving makes LoRA the practical choice for a group with a few GPUs.

### Parameters of the running example

From the configuration that CT-CHAT reports for the 8B Meta Llama 3.1, which includes 32 transformer layers, 32 attention heads, an embedding dimension of 4,096, an FFN dimension of 14,336 [Hamamci et al. 2024b, Developing the CT-CHAT model] (FFN: the feed-forward network inside each layer) (Hamamci et al. 2024b), and the grouped-query attention with 8 key-value heads [Grattafiori et al. 2024, Section 3.2 Model Architecture] and vocabulary size of 128,000 [Grattafiori et al. 2024, Table 3] of the Llama 3 paper (Grattafiori et al. 2024), we can count the parameters. Each head has $4{,}096/32 = 128$ dimensions, so the key and value projections map 4,096 to $8\times128 = 1{,}024$. Per layer:

| Matrix          | Shape ($d_{\text{in}}\to d_{\text{out}}$)        | Weights     | LoRA, rank $r$ |
|-----------------|------------------------|-------------|--------------------|
| query, output   | 4,096 → 4,096 (two)    | 2 × 16.8 M  | $2\times 8{,}192\,r$            |
| key, value      | 4,096 → 1,024 (two)    | 2 × 4.2 M   | $2\times 5{,}120\,r$            |
| gate, up, down  | 4,096 ↔︎ 14,336 (three) | 3 × 58.7 M  | $3\times 18{,}432\,r$            |
| **layer total** |                        | **218.1 M** | $81{,}920\,r$            |

Over 32 layers the linear maps hold 6.98 billion weights. The input and output embeddings, $2\times128{,}000\times4{,}096$, add 1.05 billion (assuming, as for this model size, that they are separate matrices), for 8.03 billion in total. LoRA on all seven matrices adds $32\times81{,}920\,r = 2.62\,r$ million parameters:

| Rank $r$ | All linear      | Attention only  | Query and value only |
|--------------|-----------------|-----------------|----------------------|
| 8            | 21.0 M (0.26%)  | 6.8 M (0.08%)   | 3.4 M (0.04%)        |
| 16           | 41.9 M (0.52%)  | 13.6 M (0.17%)  | 6.8 M (0.08%)        |
| 32           | 83.9 M (1.04%)  | 27.3 M (0.34%)  | 13.6 M (0.17%)       |
| 128          | 335.5 M (4.18%) | 109.1 M (1.36%) | 54.5 M (0.68%)       |

The same count for the 70B model, with 80 transformer layers, 64 attention heads, an embedding dimension of 8,192, an FFN dimension of 28,672 [Hamamci et al. 2024b, Developing the CT-CHAT model], gives 70.5 billion parameters and, at rank 128 on all linear maps, 1.66 billion LoRA parameters (2.35%). Of the CT papers read, two state their target modules: Ker-VLJEPA (all attention layers, rank 16) and DeepTumorVQA (all seven linear maps, rank 16, on 4B models). The other 3D report-generation systems that give a rank do not state targets, and the AMOS-MM study states neither, so these percentages are what the ranks would give on all linear maps, not what the papers trained.

### Model-state memory per regime

With the 16-bytes-per-trained-parameter rule of the Background and 2 bytes per frozen 16-bit weight:

| Regime (8B) | Frozen weights | Trained: weights + grads + Adam | Total model states |
|----|----|----|----|
| Frozen language model | 16.1 GB | 0 (projector only) | 16.1 GB |
| LoRA, $r = 16$ | 16.1 GB | 41.9 M × 16 B = 0.67 GB | 16.7 GB |
| LoRA, $r = 128$ | 16.1 GB | 335.5 M × 16 B = 5.4 GB | 21.4 GB |
| QLoRA, $r = 16$ | 3.6 GB (NF4) + 2.1 GB (embeddings, 16-bit) | 0.67 GB | 6.4 GB |
| Full fine-tuning | — | 8.03 B × 16 B = 128.4 GB | 128.4 GB |

Activations come on top and depend on sequence length. A CT VLM’s sequence includes hundreds to thousands of visual tokens (P2.4). The LoRA rows show why LoRA saves memory: the frozen weights are a fixed cost, and the trained part is small. The LoRA paper puts it the same way: we reduce that VRAM usage by up to 2/3 if r ≪ d_model as we do not need to store the optimiser states for the frozen parameters; on GPT-3 175B, we reduce the VRAM consumption during training from 1.2TB to 350GB [Hu et al. 2021, Section 4.2 Applying LoRA to Transformer]. QLoRA reports the effect at 65B: regular 16-bit finetuning of a LLaMA 65B parameter model requires more than 780 GB of GPU memory [Dettmers et al. 2023, Section 1 Introduction], whereas QLoRA can finetune a 65B parameter model on a single 48GB GPU while preserving full 16-bit finetuning task performance [Dettmers et al. 2023, Abstract]. Once adapters are cheap, activations dominate: QLoRA’s authors found that most of the memory footprint for LLM finetuning comes from activation gradients and not from the learned LoRA parameters [Dettmers et al. 2023, Section 2 Background, ‘Memory Requirement of Parameter-Efficient Finetuning’].

The briefing states that analytical modelling gives “~1.5% trainable parameters at rank r = 16” for LoRA on all linear projections, and that NF4 with double quantisation cuts a 7B model’s base weights “from ~14 GB to ~4 GB”. The second figure agrees with our arithmetic ($7\times10^9\times 4.13/8$ bytes = 3.6 GB). The first does not: rank 16 on all linear maps gives 0.52% for Llama 3.1 8B (and about 0.6% for a 7B model without grouped-query attention). 1.5% would need a rank of about 46.

**Figure 2.** Model-state memory per GPU for adapting Llama 3.1 8B or 70B under each regime, for a chosen rank, target set, number of GPUs, and ZeRO stage, against the 80 GB of one A100 or H100 (magenta line). Bars stack weights (slate, 16-bit or NF4 for QLoRA’s linear layers), gradients (teal), and Adam’s states with the fp32 copy (ochre). Activations are not included. Default: 8B, rank 128 on all linear maps, one GPU: LoRA needs 21.4 GB, of which 16.1 GB are frozen weights; full fine-tuning 128.4 GB. *Try:* switch to 70B on four GPUs and compare ZeRO-2 with ZeRO-3, the setting CT-CHAT used.

### Worked example: CT-CHAT’s 70B model on four GPUs

CT-CHAT reports that CT-CHAT with the Llama 3.1 70B model is trained on four A100 GPUs using DeepSpeed ZeRO-3, while other CT-CHAT models use two GPUs [Hamamci et al. 2024b, Computational hardware and software], with four 80GB A100 GPUs [Hamamci et al. 2024b, Computational hardware and software]. The 16-bit weights of 70.5 billion parameters take 141 GB, more than one GPU holds, so the frozen weights themselves must be split: ZeRO-3 partitions parameters across the four GPUs, about 35 GB each. LoRA of rank 128 on all linear maps adds 1.66 billion trained parameters, 26.5 GB of states, which ZeRO-3 also splits. The total is about 42 GB per GPU before activations. Under ZeRO-2 the frozen weights would be replicated, 141 GB per GPU, which does not fit. Full fine-tuning would need 1.13 TB of model states, 282 GB per GPU even under ZeRO-3. The arithmetic is consistent with the paper’s choice of LoRA with sharded parameters, and shows that the 70B model fits in 320 GB of GPU memory without quantisation. The briefing’s table lists CT-CHAT under “LoRA / QLoRA”. The paper describes LoRA with ZeRO-3 and does not mention quantised training.

#### Compute and time (research level)

LoRA does not make the forward or backward pass much cheaper. The frozen weights still multiply every activation in the forward pass, and the backward pass must still propagate gradients through them to reach the adapters and the projector. Only the weight gradients of frozen matrices are skipped. Measured on GPUs, the saving can be negative: in Biderman et al.’s benchmark, LoRA leads to an approximately 15% reduction in throughput for a given batch size [Biderman et al. 2024, Appendix I LoRA Throughput and Memory Measurements], and for standard implementations and a fixed batch size, LoRA tends to train slower than full finetuning [Biderman et al. 2024, Section 4.7 Hyperparameter sensitivity analyses for LoRA]. The original LoRA paper measured the opposite at a much larger scale, a 25% speedup during training on GPT-3 175B compared to full fine-tuning [Hu et al. 2021, Section 4.2 Applying LoRA to Transformer] (43.1 against 32.5 tokens per second per V100 GPU, in a footnote, with the same model-parallel layout). Whether LoRA is faster depends on the model, the hardware, and the implementation. Biderman et al. also note that sharded data parallelism is actually competitive with the memory savings offered by LoRA in certain settings [Biderman et al. 2024, H.2 Training on Multiple GPUs with Fully Sharded Data Parallelism]. LoRA’s practical advantage is that it fits on fewer GPUs and that its checkpoints are small. QLoRA adds a dequantisation step to every matrix product and is slower again. GPU-hours reported in the CT papers are therefore dominated by the number of visual tokens and training steps (P2.4), not by the adaptation regime.

## 3. What low-rank updates learn and forget

**In short.** A correction restricted to a few directions can be enough for some tasks: early studies found that fine-tuning a pretrained language model for a classification task needs surprisingly few degrees of freedom. Later and harder tests (code and mathematics, billions of training tokens) found that full fine-tuning changes the weights in many more directions than LoRA allows, and learns more, but also forgets more of what the model knew before. LoRA sits between freezing and full training on both counts. Its results depend strongly on settings that CT papers rarely report or tune: the learning rate, the rank, the scaling factor, and which matrices receive adapters.

### Intrinsic dimension and the low-rank hypothesis

The LoRA hypothesis builds on measurements of *intrinsic dimension*: how many free parameters, mapped into the full weight space by a fixed random projection, are needed to reach most of the fine-tuning performance. For RoBERTa, by optimising only 200 trainable parameters randomly projected back into the full space, we can tune a RoBERTa model to achieve 90% of the full parameter performance levels on MRPC [Aghajanyan et al. 2020, Abstract], and larger models tend to have lower intrinsic dimension after a fixed number of pre-training updates [Aghajanyan et al. 2020, Abstract]. MRPC is a paraphrase-detection task with a few thousand examples. The LoRA paper itself warns that the hypothesis need not hold for every task: if the downstream task were in a different language than the one used for pre-training, retraining the entire model could certainly outperform LoRA with a small r [Hu et al. 2021, Section 7.2 What is the Optimal Rank r r for LoRA?].

Writing CT reports from visual tokens resembles the new-language case in one respect and not in another: the language model must learn to read inputs it has never seen (the projected CT tokens), but its output language, radiology English, is already well represented in pretraining. Whether a low rank suffices for CT is an empirical question, and §8 shows that it has not been tested directly.

### Learning and forgetting under LoRA and full fine-tuning

Biderman et al. compared LoRA with full fine-tuning of Llama-2-7B on code and mathematics, in both the instruction finetuning (≈100K prompt-response pairs) and continued pretraining (≈20B unstructured tokens) data regimes [Biderman et al. 2024, Abstract]. Their main results show that, in the standard low-rank settings, LoRA substantially underperforms full finetuning; nevertheless, LoRA better maintains the base model’s performance on tasks outside the target domain [Biderman et al. 2024, Abstract]. The gap depends on the amount of data: in continued pretraining, the performance gap between full finetuning and LoRA is not closed even with high ranks; in instruction finetuning, on the other hand, high ranks can match full finetuning performance [Biderman et al. 2024, Section 1 Introduction]. A spectral analysis suggests a reason: full finetuning learns perturbations with a rank that is 10-100× greater than typical LoRA configurations [Biderman et al. 2024, Abstract].

Two points carry over to CT with care. First, the order of magnitude of the data: the instruction-tuning regime of this study (about 100,000 pairs) is between AMOS-MM’s 1,287 cases and CT-CHAT’s 2.7 million question–answer pairs (§8). Second, the direction of the trade-off: more trainable capacity learns more of the target domain and keeps less of the rest. A CT study that measures only report quality sees only the first half.

#### Intruder dimensions and the geometry of updates (research level)

Two analyses describe *how* LoRA’s solutions differ from full fine-tuning’s, beyond the amount learned.

- Shuttleworth et al. compare singular value decompositions of fine-tuned weight matrices and find that weight matrices trained with LoRA have new, high-ranking singular vectors, which we call intruder dimensions, while those trained with full fine-tuning do not [Shuttleworth et al. 2024, Abstract]. Intervening on them shows that LoRA’s forgetting is vastly localised to the intruder dimension [Shuttleworth et al. 2024, Abstract].
- DoRA’s analysis decomposes the change of each weight column into a change of length and a change of direction. LoRA exhibits a consistent positive slope trend across all the intermediate steps, signifying a proportional relationship between the changes in direction and magnitude; in contrast, the FT displays a more varied learning pattern with a relatively negative slope [Liu et al. 2024b, Section 3.2 Weight Decomposition Analysis]. DoRA trains a separate magnitude vector in response. The analysis is a case study: we select the VL-BART model fine-tuned on four image-text tasks [Liu et al. 2024b, Section 3.2 Weight Decomposition Analysis]. Its authors report that DoRA consistently surpasses LoRA on various tasks, from NLP to Vision-Language benchmarks and across various backbones [Liu et al. 2024b, Section 1 Introduction]; on AMOS-MM it scored below LoRA (§4).

### Forgetting in language-model fine-tuning

Catastrophic forgetting in instruction-tuned language models is common: Luo et al. report that catastrophic forgetting is generally observed in LLMs ranging from 1b to 7b parameters; surprisingly, as the model scale increases, the severity of forgetting intensifies in such a model scale range [Luo et al. 2023, Abstract]. The CT papers offer two instances, both without a regime comparison.

- *MedGemma 1.5*, whose language model was further pretrained on medical data (§6), lost general knowledge: its MMLU Pro accuracy is 39.1 for MedGemma 1 4B, 33.8 for MedGemma 1.5 4B and 43.6 for Gemma 3 4B [Sellergren et al. 2026, Table 6], and the authors write that the intensive fine-tuning required to specialise the model for imaging may have resulted a diminished capacity for out-of-domain, general-purpose tasks [Sellergren et al. 2026, Appendix A CT-RATE Evaluation].
- *Ker-VLJEPA*, a curriculum-trained report generator with LoRA on a frozen Llama 3.2 3B, lost pathology detection in a final phase on narrative reports: when Phase 4 trains on raw narrative text (90% normal anatomy), the language modelling gradient corrupts cross-attention attention patterns, destroying pathology detection [Bumgardner et al. 2026, III-C Four-Phase Curriculum Learning, ‘III-C 4 Phase 4: Raw Narrative Fine-Tuning’]. The configuration that worked froze the cross-attention adapters and constrained the LoRA weights with elastic weight consolidation (EWC, in its standard form a quadratic penalty that pulls each weight towards its earlier value, weighted by an estimate of its importance. Ker-VLJEPA’s loss uses an unweighted sum of squared differences to the previous phase’s LoRA weights with a single coefficient). The best F1 rose from 0.297 without freezing to 0.418 with frozen cross-attention and EWC [Bumgardner et al. 2026, Table in III-C Four-Phase Curriculum Learning, ‘III-C 4 Phase 4: Raw Narrative Fine-Tunin…]. Forgetting here is of a skill learned in an earlier phase of the same project, not of pretraining knowledge. LoRA alone did not prevent it.

### Hyperparameters: rank, scaling, targets, and learning rate

The same study that found LoRA learns less also found that LoRA is very sensitive to hyperparameters, including learning rates, choice of target modules, ranks, and scaling factors [Biderman et al. 2024, Section 1 Introduction]. Its findings, all for Llama-2-7B on code and mathematics:

- *Scaling.* The choice α = 2r is crucial for high ranks [Biderman et al. 2024, Section 4.7 Hyperparameter sensitivity analyses for LoRA]. Because common libraries scale the update by $\alpha/r$, a fixed $\alpha$ shrinks the update as the rank grows.
- *Targets.* Targeting just “Attention” underperforms both “MLP” and “All” [Biderman et al. 2024, Section 4.7 Hyperparameter sensitivity analyses for LoRA]. QLoRA’s authors reached the same conclusion on instruction data: LoRA on all linear transformer block layers are required to match full finetuning performance; other LoRA hyperparameters, such as the projection dimension r, do not affect performance [Dettmers et al. 2023, Section 4 QLoRA vs. Standard Finetuning, ‘Default LoRA hyperparameters do not match 16-bi…].
- *Learning rate.* LoRA’s best learning rates should be set one order of magnitude higher than that of full finetuning, often ranging between 5e-5 and 5e-4 [Biderman et al. 2024, Section 4.7 Hyperparameter sensitivity analyses for LoRA].

The CT papers’ LoRA learning rates lie inside that range or below it: Med3DVLM uses 5e-5 (§5) and Dia-LLaMA an initial learning rate of 5e-5 [Chen et al. 2025 (Dia-LLaMA), Section 3.2 Implementation details], the Resolution Meets Reduction grid spans 1e-4 to 3e-4 for the language model (§5), M3D-LaMed’s second stage uses 2e-5 for all trained parts (§5), DeepTumorVQA AdamW with learning rate 2e-5 [Chen et al. 2026a, e.3 2D LoRA Finetuning Details, ‘Training configuration and convergence’], and the multi-study VLM of MLMI 2026 a LoRA learning rate of 1e-6 and a projector learning rate of 5e-5 [Shukla et al. 2026 (MLMI), Section 3 Experimental Setup].

#### Learning-rate transfer across models (research level)

Two lines of work explain why a learning rate tuned for one model need not suit another. LoRA+ shows that LoRA leads to suboptimal finetuning of models with large width (embedding dimension), because adapter matrices A and B in LoRA are updated with the same learning rate [Hayou et al. 2024, Abstract], and corrects it by setting different learning rates for the LoRA adapter matrices A and B with a well-chosen fixed ratio [Hayou et al. 2024, Abstract]. More generally, μP (the maximal update parametrisation) is a parametrisation in which many optimal hyperparameters remain stable even as model size changes [Yang et al. 2022a, Abstract], so that one can tune the hyperparameters indirectly on a smaller model and zero-shot transfer them to the full-sized model [Yang et al. 2022a, Abstract]. Pretrained language models from different families are not parametrised this way, and differ in width, normalisation, and pretraining recipe. There is no reason to expect their best fine-tuning learning rates to coincide. §5 shows a CT case where they did not.

## 4. Small data: the AMOS-MM comparison

**In short.** The one CT study that trains the same model four ways, with only the language-model regime changed, used about 1,300 training scans, each seen 150 times. The frozen language model gave the best reports, LoRA and DoRA were somewhat worse, and full fine-tuning clearly worse. The authors suggest overfitting. The result is a single run on one dataset with one learning rate for all four regimes, and the gap between frozen and LoRA is about as large as the gap between different frozen language models.

### Setup

Baharoon et al. systematically investigate the design space of 3D MLLMs, including visual input representation, projectors, Large Language Models (LLMs), and fine-tuning techniques for 3D CT report generation [Baharoon et al. 2025, ¶3] on the MICCAI 2024 AMOS-MM challenge data (Baharoon et al. 2025). The data are small: 1287 and 400 cases for training and validation; we used the validation set as our test set because the test set reports were not released [Baharoon et al. 2025, ¶21]. Reports cover three regions unevenly: chest findings are available in 30.3% of cases, abdomen for 99.8%, and pelvis for 86.9%; we follow the challenge setting and only use the findings as model output [Baharoon et al. 2025, ¶21]. The encoder is a 3D ViT pre-trained on Radiopaedia, from M3D [Baharoon et al. 2025, ¶22], and all MLLMs were trained for 150 epochs using a batch size of 4, with a final learning rate of 5e-5 and a cosine scheduler [Baharoon et al. 2025, ¶22].

At a batch size of 4, one epoch over 1,287 cases is 322 optimiser steps, and 150 epochs are about 48,300 steps in which every training case is seen 150 times. The primary metric is GREEN, which counts clinically significant errors with a language-model judge. RaTEScore compares medical entities.

### Regimes compared

In addition to freezing the LLMs, we evaluated different fine-tuning techniques: parameter-efficient fine-tuning (PEFT) techniques like LoRA and DoRA, and full fine-tuning [Baharoon et al. 2025, ¶14]. With Phi-3 mini (about 4B parameters) and the M3D projector fixed:

| Language model   | GREEN | RaTEScore | BLEU  | ROUGE | METEOR |
|------------------|-------|-----------|-------|-------|--------|
| Frozen           | 0.366 | 0.573     | 0.272 | 0.384 | 0.357  |
| LoRA             | 0.336 | 0.549     | 0.253 | 0.361 | 0.343  |
| DoRA             | 0.321 | 0.546     | 0.251 | 0.360 | 0.343  |
| Full fine-tuning | 0.271 | 0.528     | 0.232 | 0.341 | 0.323  |

In GREEN, the frozen model scores 0.366 [Baharoon et al. 2025, t1], LoRA 0.336 [Baharoon et al. 2025, t1], DoRA 0.321 [Baharoon et al. 2025, t1], and full fine-tuning 0.271 [Baharoon et al. 2025, t1]. All five metrics fall in the same order. Relative to the frozen model, GREEN falls by 0.030 with LoRA (8%), 0.045 with DoRA (12%), and 0.095 with full fine-tuning (26%). The authors conclude that increasing the number of tunable parameters in the LLM correlates negatively with performance, with a frozen LLM performing the best [Baharoon et al. 2025, ¶29], and offer two explanations: this could be due to the task’s sensitivity to overfitting or the relatively small scale of our dataset [Baharoon et al. 2025, ¶29].

**Figure 3.** Report quality on AMOS-MM for one model (Phi-3 mini, M3D projector) with the language model frozen, adapted with LoRA or DoRA, or fully fine-tuned. Values from Baharoon et al., Table 1. The grey band spans the frozen language models of the same table (GREEN 0.341 to 0.370, Qwen 2.5 3B to Phi-3 medium 14B), a rough scale for differences that do not come from the regime. The bars are single runs. The paper reports no seeds or intervals. *Try:* switch the metric. The order is the same on all five.

### Controls and limits of the comparison

The comparison is the cleanest of its kind in the CT literature we read: one encoder, one projector, one language model, one dataset, one schedule, and only the regime changed. Four limits restrict how far it generalises.

- *One run per cell.* The paper reports no seeds, standard deviations, or confidence intervals. The same table gives frozen language models from Qwen 2.5 3B at 0.341 [Baharoon et al. 2025, t1] to Phi-3 medium 14B at 0.370 [Baharoon et al. 2025, t1], a spread of 0.029, about as large as the frozen-to-LoRA difference (0.030). The full fine-tuning drop (0.095) is about three times that spread.
- *One learning rate for all regimes.* The stated schedule is shared, and no rank, scaling factor, or target modules are reported for LoRA and DoRA. Biderman et al. found the best LoRA learning rate to be about ten times the best full fine-tuning rate (§3). A shared rate is therefore likely to favour one regime over another, and which one is not known.
- *Many passes over little data.* With 150 epochs over 1,287 cases, a language model with enough trainable capacity can memorise the training reports. The comparison shows that, under this schedule, the more plastic the language model the worse the result. It does not show what the regimes would do with early stopping on validation GREEN, which the paper does not describe.
- *The metric.* GREEN rewards complete, normal-sounding reports: the same paper’s knowledge-based augmentation, which appends findings from a separate yes/no model and standard normal sentences for organs the report does not mention, raised GREEN from 0.366 to 0.470 [Baharoon et al. 2025, ¶9], and the authors observe that GREEN does not always correlate with the other metrics [Baharoon et al. 2025, ¶34]. A frozen language model that writes generic, well-formed findings may score well on such a metric for reasons P3.3 discusses under template collapse.

### Other findings of the same study

Two further results bear on adaptation. The language model mattered little: the task is LLM-independent, for the LLMs we tried, and using a slightly larger LLM or better LLM does not significantly increase performance [Baharoon et al. 2025, ¶27], from Gemma 2B to Phi-3 medium 14B. Adding the impression to the training target lowered the clinical metrics slightly, and the authors write that predicting impressions slightly degrades performance [Baharoon et al. 2025, ¶32]: GREEN 0.356, RaTEScore 0.571 and METEOR 0.366 with impressions [Baharoon et al. 2025, t3] against 0.366, 0.573, and 0.357 without (evaluated on findings only). The language metrics moved the other way (METEOR rose by 0.009), and all differences are within 0.01 in single runs. The briefing reads this as high-level synthesis competing with anatomical description under sparse data; the paper states the result without that explanation.

#### Dia-LLaMA: LoRA at a similar scale (research level)

Dia-LLaMA trains on a dataset of similar size: CTRG-Chest-548K, which comprises 1,804 CT-report pairs, with 80% of the data used for training and 20% for testing [Chen et al. 2025 (Dia-LLaMA), Section 3.1 Datasets and Metrics], about 1,443 training pairs. It adapts LLaMA2-7B with LoRA applied with a rank of 8, a scaling factor (lora_alpha) of 32, and a dropout rate of 0.1 [Chen et al. 2025 (Dia-LLaMA), Section 3.2 Implementation details], trained for 20 epochs, with an effective batch size of 16 [Chen et al. 2025 (Dia-LLaMA), Section 3.2 Implementation details], with the ZeRO stage 2 training strategy in conjunction with gradient checkpointing [Chen et al. 2025 (Dia-LLaMA), Section 3.2 Implementation details]. The paper compares its full method with other report generators, not LoRA with a frozen or fully trained language model, so it neither supports nor contradicts AMOS-MM’s ordering. It shows that LoRA on a 7B model is trainable on two 24 GB consumer GPUs at this scale, with fewer epochs (20) than AMOS-MM’s 150.

## 5. Mid scale: projector first, then low-rank adapters

**In short.** With tens of thousands of scans or hundreds of thousands of question–answer pairs, nearly every CT system follows the same recipe: first train only the projector with the language model frozen, so that the image tokens start to make sense to it, then add LoRA adapters and train them together with the projector. The largest study at this scale tuned its learning rates on one language model and reused them for others; one of the others failed badly. The language model’s choice changed results less than the vision encoder’s.

### The two-stage recipe

LLaVA’s two stages, projector alone and then projector with language model (§1), reappear in most CT systems with LoRA in place of full training in the second stage:

| System | Stage 1 | Stage 2 | LoRA rank / α | Data |
|----|----|----|----|----|
| CT-CHAT | projector, LLM frozen | projector + LoRA | 128 / 256 | 2.7 M QA pairs from CT-RATE |
| M3D-LaMed | 3D perceiver only | encoder + perceiver + LoRA + segmentation | 16 / 32 | 120 K pairs, 662 K instructions |
| Med3DVLM | projector only | projector + LoRA | 16 / 32 | M3D-Cap and M3D-VQA |
| DCP-PD | projector, LLM frozen | projector + LoRA | 128 / 256 | CT-RATE |
| Multi-study VLM (MLMI) | projectors, LLM frozen | projectors + LoRA, contrastive term kept | 16 / 32 | 6,568 training patients (CT and MRI) |
| Resolution Meets Reduction | projector warm-up | projector + LoRA, second warm-up | 32 / 64 | 22,590 CT-RATE; 19,361 Merlin |

The sources state each stage:

- CT-CHAT finetunes the multimodal projector and LoRA weights for the LLM; prior to this, a medical concept alignment step trains the projector with the LLM frozen [Hamamci et al. 2024b, CT-CHAT: Developing a multimodal AI assistant with CT-RATE and CT-CLIP], with LoRA weights for the LLM with rank 128 and alpha 256 [Hamamci et al. 2024b, Developing the CT-CHAT model].
- M3D-LaMed initially freezes the vision encoder and LLM and solely fine-tunes the 3D perceiver [Bai et al. 2024, Section 6.1 Implementation Details], then fine-tunes the vision encoder, 3D perceiver, LLM, and segmentation modules [Bai et al. 2024, Section 6.1 Implementation Details], with the LLM through LoRA parameters set to r=16, α=32, and a dropout rate of 0.1 [Bai et al. 2024, Section 6.1 Implementation Details].
- Med3DVLM’s pretraining stage freezes all model weights except for those in the projector [Xin et al. 2025, Section 3.2 Med3DVLM, ‘3.2.2 Multi-modal Projector Pretraining’], and fine-tuning uses LoRA with a rank of 16, scaling factor α=32, and dropout of 0.05, updating only the LoRA modules and the projector [Xin et al. 2025, Section 3.4 Implementation Details, ‘3.4.3 VLM Fine-tuning’].
- DCP-PD trains only the vision projector with the LLM frozen [Wang et al. 2026a, Section 3.5 Training and Evaluation] and then 5 epochs of supervised fine-tuning with LoRA applied to the LLM (rank 128, scaling factor 256) [Wang et al. 2026a, Appendix 0.B Training and Implementation Details, ‘0.B.2 Training and Implementation Deta…].
- The multi-study VLM applies LoRA fine-tuning to the language model, continues training the projectors and sets the contrastive weight to λ2 to avoid clinical drift [Shukla et al. 2026 (MLMI), Section 2 Method], and evaluates MMed-Llama-3-8B, pretrained on biomedical corpora, against Vicuna-7B, both fine-tuned under identical LoRA [Shukla et al. 2026 (MLMI), Section 2 Method] settings (rank-16 LoRA (α = 32) applied to the LLM for 3 epochs [Shukla et al. 2026 (MLMI), Section 3 Experimental Setup]), trained on 6,568 training samples (patients); the volumes number 20,873 CT and 8,650 MRI [Shukla et al. 2026 (MLMI), Section 3 Experimental Setup] over all splits (Shukla et al. 2026 (MLMI)).

The first stage exists because the projector starts from random weights and produces tokens that mean nothing to the language model. The first gradients through it are large and uninformative. If the language model were trainable from step one, those gradients would reach its weights too. CT-CHAT’s authors measured the value of the first stage: this step slightly enhances performance by aligning the multimodal projector with biomedical concepts [Hamamci et al. 2024b, CT-CHAT: Developing a multimodal AI assistant with CT-RATE and CT-CLIP]. Med3DVLM gives the reason for LoRA in the second: it enables efficient adaptation while preserving the LLM’s general knowledge [Xin et al. 2025, Section 3.2 Med3DVLM, ‘3.2.3 VLM Fine-tuning’], a reason the paper states but does not test.

### Resolution Meets Reduction: schedule and learning rates

Suprijadi et al. ran the largest set of controlled experiments among the CT papers read for this lecture, using three seeds per configuration [Suprijadi et al. 2026, Section 1 Introduction, ‘1.0.2 Encoder, Projector, and Language Model’] and about 60,000 A100 and 6,000 H100 GPU-hours in total (Suprijadi et al. 2026). Their adaptation is fixed throughout: the projector is fully fine-tuned, while the Large-Language Model is adapted using LoRA with r=32, α=64, and dropout=0.1 [Suprijadi et al. 2026, Section 3.3 Training Setup], with AdamW with β1=0.9, β2=0.999, and no weight decay [Suprijadi et al. 2026, Section 3.3 Training Setup], a batch size of 24 for 16 epochs on CT-RATE and 32 epochs on Merlin [Suprijadi et al. 2026, Section 3.3 Training Setup]. The training sets have 22,590 reports [Suprijadi et al. 2026, Section 3.1 Datasets] (CT-RATE) and 19,361 cases [Suprijadi et al. 2026, Section 3.1 Datasets] (Merlin).

**The warm-up schedule.** We adopt a two-stage linear warm-up schedule inspired by Wald et al.: in the first phase, only the projector is optimised to establish initial vision–language alignment; in the second phase, the LoRA parameters are unfrozen and jointly optimised with the projector using a separate linear warm-up [Suprijadi et al. 2026, Section 3.3 Training Setup]. Each warm-up phase spans 6.25% (1/16) of the total optimisation steps; for the PerceiverResampler, the initial projector-only warm-up is extended to 25% (4/16) [Suprijadi et al. 2026, Section 3.3 Training Setup], after which the learning rate follows a cosine decay. In epochs, each warm-up phase is 1/16 of training: one epoch on CT-RATE (16 epochs) and two on Merlin (32 epochs), whatever an epoch contains. In optimiser steps the length depends on what one training sample is, which the paper does not state. If each report is one sample, CT-RATE gives $\lceil 22{,}590/24\rceil = 942$ steps per epoch and 15,072 in all, and Merlin 807 steps per epoch and 1,614 warm-up steps. But the paper sets 32 Merlin epochs reflecting Merlin’s approximately twofold smaller training set [Suprijadi et al. 2026, Section 3.3 Training Setup], and 19,361 cases are not half of 22,590 reports. CT-RATE has 50,188 volumes from 25,692 CT-report pairs, with multiple volumes per study reconstructed using different kernels [Suprijadi et al. 2026, Section 3.1 Datasets], so if each reconstructed volume is a sample, CT-RATE has about twice as many steps per epoch (about 1,840 if the 22,590 reports carry the dataset’s average of 1.95 volumes each; our estimate) and the “twofold” holds. The schedule is written as

$$
\eta_{\text{proj}}(t) = \eta_{\text{proj}}\,\min\!\Big(1, \tfrac{t}{T_w}\Big)\,c(t), \qquad
\eta_{\text{LoRA}}(t) = \begin{cases} 0, & t < T_w,\\ \eta_{\text{LoRA}}\,\min\!\Big(1, \tfrac{t-T_w}{T_w}\Big)\,c(t), & t \ge T_w,\end{cases}
$$

with $T_w = T/16$, $c(t) = 1$ for $t < 2T_w$, and $c(t)$ a cosine decay over the remaining steps $[2T_w, T]$ (our notation for the paper’s description, which does not state the final value). The briefing calls this schedule one of “two optimization rules” that are “empirically decisive”. The paper adopts it and does not compare it with a single warm-up. Its one related experiment found that, for a projector that degraded at high compression, an extended projector-only warm-up did not improve performance [Suprijadi et al. 2026, Section 4.2 Impact of Token Compression].

**The learning-rate grid.** For each projector, we evaluate the projector/LLM learning-rate pairs (3e-3, 3e-4), (1e-3, 3e-4), (3e-4, 3e-4), (3e-4, 1e-4), and (1e-4, 1e-4) [Suprijadi et al. 2026, Section 3.4 Hyperparameter Selection]. The projector rate is equal to or up to ten times the LoRA rate. The search was done once: we perform the full hyperparameter search on the CT-RATE validation set using Primus-1B at an 8× token-compression ratio [Suprijadi et al. 2026, Section 3.4 Hyperparameter Selection], and no additional hyperparameter tuning is performed for other Vision Encoders or on Merlin [Suprijadi et al. 2026, Section 3.4 Hyperparameter Selection].

### Language models with transferred settings

The study then evaluates five instruction-tuned language models spanning 1.7B–4B parameters [Suprijadi et al. 2026, Section 2.5 Language Models], with the vision path fixed and the learning rates tuned for Qwen3-VL-2B. Validation macro F1 (%), mean ± standard deviation over three seeds, Merlin with the Primus encoder:

| Qwen3-1.7B | Qwen3-VL-2B | Phi-4-mini | Gemma-3-4B     | Qwen3-VL-4B |
|------------|-------------|------------|----------------|-------------|
| 44.2 ± 4.1 | 48.3 ± 1.8  | 45.8 ± 1.8 | **20.5 ± 0.8** | 49.5 ± 0.3  |

The Gemma result is a failure: Gemma-3-4B with Primus on Merlin reproducibly collapses to 20.5 F1 despite performing strongly elsewhere, highlighting the need to retune the language-side optimisation when exchanging the Large-Language Model [Suprijadi et al. 2026, Section 4.3 Impact of Large-Language Model Choice]. The authors are explicit that these comparisons remain subject to transferred hyperparameters; repeating the learning-rate search for every backbone was computationally infeasible [Suprijadi et al. 2026, Section 4.3 Impact of Large-Language Model Choice], and they conclude that language-side hyperparameters must be retuned whenever it is exchanged [Suprijadi et al. 2026, Section 5 Discussion, Limitations & Conclusion]. The paper does not diagnose the collapse (for example, whether training diverged or the model fell into a template). On CT-RATE the same Gemma model gave the best test F1 of the study, 49.5 with Curia-64S and the PerceiverResampler [Suprijadi et al. 2026, Table 7]. The failure is specific to one combination of encoder, dataset, and transferred learning rate.

Apart from this run, the language model mattered less than the encoder: excluding one failed run, performance varies by only 2.2–5.3 F1 across LLMs for a fixed dataset and vision encoder, substantially less than the more than 10-point gap between the vision transformer- and CNN-based encoders [Suprijadi et al. 2026, Section 4.3 Impact of Large-Language Model Choice], and parameter count alone is not predictive [Suprijadi et al. 2026, Section 4.3 Impact of Large-Language Model Choice]. One comparison isolates pretraining: Qwen3-1.7B and Qwen3-VL-2B share a parameter-identical language backbone, and the vision–language-pretrained one performs better in all four settings, by 0.6–0.8 on CT-RATE and 2.5–4.1 on Merlin [Suprijadi et al. 2026, Section 4.3 Impact of Large-Language Model Choice], although the learning rates were tuned on Qwen3-VL-2B, which favours it.

#### CT-CHAT and other systems at this scale (research level)

- *CT-CHAT* uses the largest question–answer set, over 2.7 million question-answer pairs derived from CT-RATE [Hamamci et al. 2024b, CT-CHAT: Developing a multimodal AI assistant with CT-RATE and CT-CLIP], and compares four language models, choosing 70B Llama 3.1, outperforming others in key metrics [Hamamci et al. 2024b, CT-CHAT: Developing a multimodal AI assistant with CT-RATE and CT-CLIP]. The briefing says CT-CHAT’s 8B and 70B models “saturate identically”. The paper does not say this. It selects the 70B model as best in key metrics, and its discussion reports that the choice of LLM and the use of concept alignment pretraining have minimal impact on CT-CHAT’s accuracy [Hamamci et al. 2024b, Discussion], with the numbers in a supplementary table we could not read. “Minimal impact” across four language models is close to the briefing’s reading, but it does not establish that the two sizes level off at the same value. All four models were trained with LoRA. The paper does not compare LoRA with full fine-tuning or a frozen model.
- *DeepTumorVQA* fine-tuned 2D VLMs with LoRA on the full 428K training QA pairs [Chen et al. 2026a, e.3 2D LoRA Finetuning Details, ‘Training data’] of its own benchmark, using rank r=16 and scaling factor α=32 [Chen et al. 2026a, e.3 2D LoRA Finetuning Details, ‘LoRA configuration details’] on 7 linear projection layers in each transformer block (q, k, v, o, gate, up and down) of Qwen3-VL-4B and Meissa-4B [Chen et al. 2026a, e.3 2D LoRA Finetuning Details, ‘LoRA configuration details’]. A small sweep gave 63.1% at r=8, 66.3% at r=16 and 65.8% at r=32 [Chen et al. 2026a, e.3 2D LoRA Finetuning Details, ‘Hyperparameter sensitivity’] on a validation split. Without fine-tuning, 3D models hover near random (M3D-Phi3: 18.9%) [Chen et al. 2026a, Section 4.1 Direct Inference: The VLM Landscape]. After it, the best 3D specialist, M3D-Phi3, jumps to 59.8%, but Meissa reaches 66.3% with only 2D input [Chen et al. 2026a, Section 4.1 Direct Inference: The VLM Landscape]. Both were fine-tuned on the same training pairs, and the authors conclude that 2D LoRA (66.3%) beats the best 3D specialist (59.8%) because it aligns the model with the benchmark’s evidence primitives and answer space [Chen et al. 2026a, Section 5 Discussion, ‘Why 2D Finetuning Surpasses 3D Specialists’]. Two cautions follow for comparisons across systems. Adapting to a benchmark moves accuracy far more than the choice between a 2D and a 3D model (from 18.9% to 59.8% for the same 3D model), so comparing a fine-tuned system with one used zero-shot says little about either architecture. And when both are fine-tuned, a stronger pretrained 2D model can outscore a 3D specialist. Both used LoRA, so the difference lies in the pretrained model and its input, not in the adaptation regime.

## 6. Large scale: full fine-tuning

**In short.** The two CT systems with the largest training sets train the whole language model. MedGemma 1.5 keeps its image encoder fixed and continues training its 4B language model on hundreds of thousands of CT and MRI studies among many other data. It gained on 3D tasks and lost some general knowledge. NV-Reason-CT trains encoder, projector, and language model together on about 550,000 examples from about 70,000 CT images, giving each part its own learning rate. Neither paper compares its choice with LoRA, so neither shows that full fine-tuning was needed.

### MedGemma 1.5: continued pretraining of the language model

For MedGemma 1.5, the vision encoder of MedGemma 1 (MedSigLIP) was frozen, and the language decoder underwent additional pretraining (supervised finetuning of the LLM) [Sellergren et al. 2026, Section 2.1 Pretraining] (reported in the technical report, not independently replicated). The CT data are one of several new sources: CT Dataset 1, with 282,963 training examples, used in PT, Distill and RL [Sellergren et al. 2026, Table 1]. After this stage, the knowledge acquired from pretraining was refined in the post-training stage through a combination of distillation and reinforcement learning (RL), using the same recipes as Gemma 3 with additional medical data [Sellergren et al. 2026, Section 2.2 Post-training]. Visual tokens are computed by a frozen encoder, which is what makes the briefing’s “precomputed visual tokens” possible: a frozen encoder’s outputs can be cached once and reused in every epoch.

The gains on 3D tasks over MedGemma 1 are modest for CT and large for MRI: the abstract reports 3D MRI condition classification accuracy improved by 11% and 3D CT condition classification by 3% (absolute) [Sellergren et al. 2026, Abstract], while its Table 4 gives 58.2 to 61.1 on CT Dataset 1 and 51.3 to 64.7 on MRI Dataset 1 [Sellergren et al. 2026, Table 4], that is +2.9 and +13.4 points. The MRI gain in the table is larger than the abstract’s 11%. Medical text knowledge also rose, MedQA from 64.4 to 69.1 [Sellergren et al. 2026, Table 3]. General knowledge fell (§3): MMLU Pro from 39.1 to 33.8, against 43.6 for the base Gemma 3 4B. The authors also noted minor regressions in specific legacy benchmarks, such as SLAKE and VQA-RAD [Sellergren et al. 2026, Section 4 Discussion, ‘Limitations’], and advise that developers seeking maximum performance on narrower tasks can bridge these gaps through targeted fine-tuning [Sellergren et al. 2026, Section 4 Discussion, ‘Limitations’].

MedGemma 1.5 is evidence that full training of a 4B language model on a large, varied medical mixture can add 3D capabilities. It is not evidence about the regime as such: the change from MedGemma 1 includes new data, new modalities, new teachers for distillation, and new RL, and no LoRA or frozen variant was trained.

### NV-Reason-CT: end-to-end supervised fine-tuning

NV-Reason-CT builds a curated training corpus of approximately 550,000 multimodal instruction examples from 70,111 unique CT image inputs [Myronenko et al. 2026, Section 1 Introduction] and states that because one CT can support multiple tasks, the number of examples is not a count of independent examinations [Myronenko et al. 2026, Section 4.2 Data Curation]. Training proceeds in two stages; end-to-end supervised fine-tuning (SFT) jointly adapts the pretrained 3D encoder, learned projector, and language model to the curated tasks [Myronenko et al. 2026, Section 1 Introduction], followed by reinforcement learning with GRPO (group relative policy optimisation, Phase 4). The language model is Qwen3.5-4B, and the Primus visual encoder is initialised from COLIPRI pretrained weights [Myronenko et al. 2026, Section 2.3 Generative CT vision–language models].

The learning rates differ by component: SFT uses a base learning rate of 2e-5, a cosine schedule with 3% warm-up, and gradient-norm clipping at 0.3; component-specific learning rates are 0.1× the base rate for the 3D visual encoder, 5× for the projector, and 1× for the language model [Myronenko et al. 2026, Section 3.9 Training and implementation details]. That is $2\times10^{-6}$ for the encoder, $1\times10^{-4}$ for the projector, and $2\times10^{-5}$ for the language model: the newly initialised projector moves fastest, the pretrained encoder slowest. This plays the role that the projector-first warm-up plays in the two-stage recipes of §5, within a single stage. The resulting model reports macro-F1 0.6140 using generated binary answers and macro-AUROC 0.8710 [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’] on CT-RATE abnormality classification.

As with MedGemma 1.5, the paper does not train a LoRA or frozen-language-model variant, and its model differs from the mid-scale systems in encoder, token count (13,824 visual tokens, P2.2), data, reasoning supervision, and RL at once. The briefing places it in a “large-scale reasoning” tier where “full end-to-end SFT only pays off”. That full SFT *pays off* at this scale is an inference from the system’s results, not a measured comparison.

#### Unfreezing the encoder (research level)

M3D-LaMed is the one system that reports an ablation of encoder freezing. Its second stage trains the encoder together with the perceiver and LoRA, and the unlocked vision encoder significantly improved the REG task; the accuracy increased by 29.25%, which requires generating box output from the 3D image [Bai et al. 2024, Section 6.5 Results on Positioning]. The authors conclude that unlocking the visual encoder in fine-tuning is a better training solution [Bai et al. 2024, Section 6.7 Ablation Study]. (REG, referring expression generation, is the task with a box as output in this ablation, the reverse of the paper’s own earlier definition of REG as describing a given box.) The ablation concerns the encoder, not the language model, which was adapted with LoRA in both arms. Resolution Meets Reduction kept its encoders frozen and notes that the hyperparameter search was conducted only for Primus-1B on CT-RATE, so other configurations are lower bounds [Suprijadi et al. 2026, Section 5 Discussion, Limitations & Conclusion], and that the vision encoder is frozen, so our findings concern adaptation rather than representation learning [Suprijadi et al. 2026, Section 5 Discussion, Limitations & Conclusion]. Which parts to unfreeze on the vision side is a separate axis from the language-model regime, and the two have not been varied jointly in a CT study we read.

## 7. CLarGen: a language model frozen by design

**In short.** One response to the difficulties above is to stop asking the language model to find the findings at all. CLarGen trains a small classifier to detect abnormalities and a retriever to find similar reports, then gives both to a large medical language model that is never trained. Its reports detect far more abnormalities than those of fine-tuned VLMs on the same benchmark. The language model’s job shrinks to writing, which it can already do.

CLarGen explicitly disentangles report generation into three stages: clinical perception, knowledge retrieval, and report synthesis [Maye-Lasserre et al. 2026, Section 1 Introduction]. Its authors set this against the end-to-end LLM fine-tuning, where pathology recognition and report generation are jointly optimised within a single model [Maye-Lasserre et al. 2026, Section 1 Introduction], which its authors see as the prevailing approach (Maye-Lasserre et al. 2026). The final report is synthesised by a frozen medical LLM (MedGemma-27B), pretrained on large-scale medical corpora including radiology reports [Maye-Lasserre et al. 2026, Section 3 Method, ‘Stage 3: Frozen LLM synthesis’], and the medical LLM is kept frozen and used only at inference time [Maye-Lasserre et al. 2026, Section 4 Experiments, ‘Models and Hyperparameters’]. Learning happens in a query-transformer classifier over frozen encoder features and in a retrieval projector.

On CT-RATE the result is large: macro-F1 0.487 vs. 0.189; CRG 0.472 vs. 0.368 [Maye-Lasserre et al. 2026, Abstract] in the abstract (CRG is the clinical report generation score of CT-CHAT’s authors), where 0.189 is CT-CHAT’s macro-F1 in the paper’s main table. The results section reports a macro-F1 of 0.486 and a CRG of 0.472 [Maye-Lasserre et al. 2026, Section 5.3 CLarGen Mitigates Collapse and Improves Clinical Accuracy]. The paper’s encoder ablation is the more informative result for this lecture. With three encoders of increasing quality, a linear classifier on frozen features improves, but a CT-CHAT-style LLaVA VLM fine-tuned end-to-end [Maye-Lasserre et al. 2026, Section 5.4 Impact of Visual Encoder Quality] does not follow: the classifier-only upper bound improves substantially from 0.385 to 0.512 as encoder quality increases; the end-to-end VLM, however, fails to exploit this: its F1 remains nearly flat (0.184-0.193), indicating that the generation objective itself becomes the bottleneck [Maye-Lasserre et al. 2026, Section 5.4 Impact of Visual Encoder Quality]. CLarGen, by contrast, scales faithfully with encoder quality, rising from 0.342 to 0.486 and recovering 89%-95% of the raw detection potential [Maye-Lasserre et al. 2026, Section 5.4 Impact of Visual Encoder Quality], that is, of the classifier’s F1 for each encoder (0.342 of 0.385, 0.431 of 0.464, and 0.486 of 0.512).

Two readings of this result matter here. First, a fine-tuned VLM at CT-RATE scale (the conventional VLM in the ablation. CT-CHAT itself uses LoRA, §5) did not convert better visual features into better reports. Adapting the language model was not where the information was lost or gained. Second, CLarGen does not compare regimes for the same architecture: it changes the task the language model is given. Its frozen model is 27B and medically pretrained, while the VLM baselines’ language models are smaller and trained on report text. The paper’s own ablation suggests that size and medical pretraining account for little of the gain: with a general-domain model in its place, it reports macro-F1 0.472 for LLaMA 3.1 8B against 0.486 for MedGemma 27B [Maye-Lasserre et al. 2026, Table 5]. P3.3 treats CLarGen as a remedy for template collapse; for this lecture it is the far end of the ladder, where the language model is not adapted at all because it is no longer asked to see.

## 8. The evidence by data scale

**In short.** Plotting the CT systems by training-set size and regime does show the pattern the briefing describes: frozen at about a thousand cases, LoRA from thousands to millions of question–answer pairs, full fine-tuning at hundreds of thousands of examples. But only one study compares regimes directly, at the smallest scale, in single runs. Everywhere else the regime was chosen, not tested, together with a different encoder, dataset, and objective. The pattern describes what groups did; it is not yet evidence of what works best at each scale.

### Adaptation regimes of the CT systems

| Training data (as reported) | System | Language model | Regime | Regimes compared? |
|----|----|----|----|----|
| 1,287 cases | AMOS-MM study | Phi-3 mini (and six others, frozen) | frozen, LoRA, DoRA, full | yes: frozen best (single runs) |
| about 1,443 pairs | Dia-LLaMA | LLaMA2-7B | LoRA r = 8 | no |
| 22,590 / 19,361 reports | Resolution Meets Reduction | five models, 1.7B–4B | LoRA r = 32 | no (language model varied) |
| CT-RATE | DCP-PD | LLaMA-3 Instruct 8B | LoRA r = 128 | no |
| 120 K pairs, 662 K instructions | M3D-LaMed | LLaMA-2-7B | LoRA r = 16, encoder unfrozen | encoder only |
| M3D-Cap (115 K training pairs) and M3D-VQA | Med3DVLM | Qwen2.5-7B | LoRA r = 16 | no |
| 2.7 M QA pairs (CT-RATE) | CT-CHAT | Llama 3.1 8B/70B and two others | LoRA r = 128 | no (language model varied) |
| 6,568 patients (CT and MRI) | Multi-study VLM (MLMI) | MMed-Llama-3-8B, Vicuna-7B | LoRA r = 16 | no (language model varied) |
| about 46,400 volumes (CT-RATE) | Ker-VLJEPA | Llama 3.2 3B | LoRA r = 16, attention | freezing and EWC in one phase |
| 428 K QA pairs | DeepTumorVQA (2D models) | Qwen3-VL-4B, Meissa-4B | LoRA r = 16, all linear maps | rank only (8, 16, 32) |
| 282,963 CT examples (plus other modalities) | MedGemma 1.5 | 4B (Gemma 3) | full, then distillation and RL | no |
| 550 K examples, 70,111 image inputs | NV-Reason-CT | Qwen3.5-4B | full end-to-end, then GRPO | no |
| CT-RATE | CLarGen | MedGemma-27B | frozen by design | no (architecture changed) |

The units differ by two orders of magnitude for the same scans: CT-CHAT’s 2.7 million question–answer pairs and Resolution Meets Reduction’s 22,590 reports come from the same CT-RATE training volumes, and NV-Reason-CT counts about eight examples per CT image input. “Dataset scale” in the briefing’s sense mixes the number of distinct scans, the number of supervised targets per scan, and the diversity of tasks. These could have different effects on overfitting and forgetting, and none has been varied alone. Two of the counts in the table come from dataset descriptions: Med3DVLM divides its data into training (115k samples), validation (3k samples), and test (2k samples) sets [Xin et al. 2025, Section 3.1 Dataset], which add up to the 120 K image–text pairs of M3D-Cap. Its fine-tuning also uses M3D-VQA, whose training split is not given, so it is not placed in the figure. Ker-VLJEPA uses CT-RATE comprising ~46,400 training and ~3,000 validation thoracic CT volumes [Bumgardner et al. 2026, IV-A Dataset and Evaluation Protocol]. These are reconstructed volumes, about two per scan, and NV-Reason-CT’s 70,111 are image inputs, which the paper does not equate with distinct scans. Neither is plotted as a scan count.

**Figure 4.** CT systems placed by reported training-set size (logarithmic axis) and by the regime of their language model. Filled marks: the count as reported (cases, reports, question–answer pairs, or instruction examples). Hollow marks (second setting): distinct scans, where the paper states them (reconstructed volumes, examples, and patients are not counted as scans). Only the AMOS-MM study (outlined) compares regimes on the same model. Its four regimes are stacked at 1,287 cases with their GREEN scores. CLarGen, DCP-PD, and Med3DVLM state no training-set count in the passages we read (CLarGen gives only the size of all of CT-RATE, Med3DVLM only the M3D-Cap split) and are not placed. *Try:* switch between the reported count and distinct scans. CT-CHAT, adapted with LoRA, has more training examples (2.7 million) than either fully fine-tuned system.

### The briefing’s three statements

The briefing summarises §3.3 in three statements. Against the papers:

1.  *“On small single-cohort datasets, opening LLM weights causes rapid overfitting.”* AMOS-MM shows the ordering frozen \> LoRA \> DoRA \> full on 1,287 cases under a 150-epoch schedule with one learning rate (§4). It does not measure overfitting (no training curves or train–test gap are reported) and does not show that the ordering is caused by data size rather than by the schedule, and “rapid” is not in the paper. Dia-LLaMA trains LoRA at the same scale without a comparison.
2.  *“On mid-scale cohorts, decoupled projector warmup followed by LoRA hits peak efficiency but suffers cross-family learning-rate transfer failures.”* The recipe is standard (§5), and one transfer failure is documented (Gemma-3-4B on Merlin with Primus). “Peak efficiency” was not measured: no mid-scale CT study compares LoRA with full fine-tuning or with a frozen language model, and the two-stage warm-up was adopted, not ablated.
3.  *“Full end-to-end SFT only pays off on multi-hundred-thousand-example multi-task reasoning corpora.”* The two full-fine-tuning systems (MedGemma 1.5, NV-Reason-CT) are large and strong, but neither trained a LoRA variant, and both differ from the mid-scale systems in many other ways (§6). The statement may be true; the CT papers read here do not test it.

The general-domain evidence of §3 is consistent with the briefing’s direction (LoRA forgets less and, with enough data, learns less), but it comes from code and mathematics with 7B text models and has not been reproduced on CT report generation.

### Reporting of adaptation settings

The briefing names Dia-LLaMA and Resolution Meets Reduction as papers that “do not report exact rank/alpha or layer-target lists in their main text”. Both report rank and scaling factor: Resolution Meets Reduction r=32, α=64, and dropout=0.1 [Suprijadi et al. 2026, Section 3.3 Training Setup], and Dia-LLaMA’s MICCAI version a rank of 8, a scaling factor (lora_alpha) of 32, and a dropout rate of 0.1 [Chen et al. 2025 (Dia-LLaMA), Section 3.2 Implementation details], with ZeRO stage 2 and gradient checkpointing. What neither states is the list of target modules, and the same is true of CT-CHAT, M3D-LaMed, Med3DVLM, DCP-PD, and the multi-study VLM of MLMI 2026. The paper that omits rank, scaling, targets, and per-regime learning rate is the AMOS-MM study, whose regime comparison depends on them most. Since target modules change the trainable fraction by a factor of about six (§2) and change results in general-domain studies (§3), reports of CT VLMs should state them.

## 9. Summary and defaults

**In short.** Train the projector first with the language model frozen. On a small dataset, try keeping the language model frozen and compare with LoRA under early stopping. With more data, LoRA on all linear layers is the common and memory-efficient choice. Tune its learning rate for the specific language model. Full fine-tuning needs many GPUs and a large, varied training set, and can cost general knowledge (MedGemma 1.5). It has not been shown to beat LoRA on CT.

- **Trained parameters.** Frozen: projector (and possibly encoder) only. LoRA: low-rank factors $B$, $A$ beside frozen matrices, $2.62\,r$ million parameters on all linear maps of Llama 3.1 8B. DoRA: LoRA plus one magnitude per column. QLoRA: LoRA over 4-bit NF4 weights, computed in BF16. Full: every weight.
- **Memory cost.** Model states for the 8B example: 16.1 GB frozen, 16.7–21.4 GB LoRA (rank 16–128), 6.4 GB QLoRA (rank 16), 128 GB full. LoRA saves memory; whether it saves time depends on model size and implementation (about 15% slower at 7B in one benchmark).
- **Learning and forgetting.** In general-domain studies, LoRA learns less than full fine-tuning on large or distant data and forgets less. High ranks on all linear maps, $\alpha = 2r$, and a learning rate tuned per model narrow the gap.
- **CT evidence.** One controlled comparison (AMOS-MM, 1,287 cases, single runs): frozen 0.366 \> LoRA 0.336 \> DoRA 0.321 \> full 0.271 GREEN. One documented learning-rate transfer failure (Gemma-3-4B, 20.5 F1). Encoder choice matters more than language-model choice where both were varied. No CT comparison of LoRA with full fine-tuning at mid or large scale.

**Defaults and conditions for deviating.**

1.  *Start with a projector-only stage*, with the language model frozen (NV-Reason-CT instead gives the projector a higher learning rate within a single stage, §6). CT-CHAT measured a small gain from it, and most CT systems in this lecture use it. Its length (one epoch in Resolution Meets Reduction’s schedule) is a tuning choice.
2.  *Below a few thousand reports*, compare a frozen language model with LoRA, using validation-based early stopping rather than a fixed long schedule, and several seeds. AMOS-MM suggests frozen may win, but its evidence is a single run.
3.  *From thousands to millions of examples*, use LoRA on all linear maps of the language model with $\alpha = 2r$, and sweep the learning rate for each language model you try. A rate transferred from another model family can fail outright. Report rank, scaling factor, target modules, and learning rates.
4.  *Use QLoRA* when the frozen weights do not fit in 16 bits on the available GPUs (for a 70B model, on one or two 80 GB GPUs). Expect slower steps.
5.  *Consider full fine-tuning* when the training set is large and varied, many GPUs with sharded states are available, and losing general-domain ability is acceptable or will be measured. Use component-specific learning rates (NV-Reason-CT’s 0.1×/5×/1× is one published choice).
6.  *Measure forgetting*: evaluate on general and medical text benchmarks before and after adaptation, as MedGemma 1.5 did.

**Code sketch** (Hugging Face PEFT style, names illustrative):

``` python
# stage 1: projector only
for p in llm.parameters(): p.requires_grad = False
train(projector, lr=1e-3, warmup=1/16)
# stage 2: LoRA on all linear maps, alpha = 2r
cfg = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.1,
                 target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])
llm = get_peft_model(llm, cfg)          # use_dora=True for DoRA; load llm in 4-bit NF4 for QLoRA
train([projector, llm], lr={"projector": 3e-4, "lora": 1e-4}, warmup=1/16, schedule="cosine")
```

**Common pitfalls.** Comparing regimes with one shared learning rate, reporting rank without target modules, comparing systems whose regimes differ along with everything else, reading a lexical or template-friendly metric as clinical quality (P3.3), and assuming LoRA always trains faster.

## 10. Open questions

- **LoRA against full fine-tuning at CT-RATE scale.** No CT study compares them with the same encoder, data, and tuned learning rates. The smallest informative experiment: one encoder and projector, one 4B language model, CT-RATE, three seeds per arm, a learning-rate sweep per regime, clinical macro F1, and a forgetting benchmark.
- **Which kind of scale matters.** Distinct scans, targets per scan, and task diversity are confounded in every comparison across papers (§8). Subsampling one dataset (for example 1, 3, 10, and 22 thousand CT-RATE reports) under each regime would separate them.
- **Rank and targets for report generation.** General-domain work favours high ranks on all linear maps; CT papers use ranks from 8 to 128, and apart from Ker-VLJEPA the 3D report-generation systems among them do not state their targets. Whether report generation from visual tokens needs high-rank updates is untested.
- **Forgetting in CT VLMs.** Only MedGemma 1.5 reports general benchmarks before and after. Whether LoRA-adapted CT models keep their instruction-following and medical-text abilities is not measured.
- **QLoRA and DoRA for CT.** DoRA was tested once (AMOS-MM, below LoRA); QLoRA not at all in the papers we read.
- **Learning-rate transfer.** The Gemma-3-4B collapse is documented but not diagnosed. A per-model learning-rate sweep, or LoRA+-style separate rates, would show whether it is a learning-rate problem.

## 11. Check yourself

1.  In CT-CHAT’s second training step, which parameters receive gradient updates, and which only pass gradients through?
2.  Write the effective weight $W'$ of one linear layer under LoRA, DoRA, and QLoRA. Which parameters are trained in each, and which of the three can be merged into a single matrix for inference?
3.  Why does LoRA initialise $B$ to zero? What would happen at the first step if both $A$ and $B$ were random?
4.  How many trainable parameters does LoRA of rank 16 add to one down projection of Llama 3.1 8B ($14{,}336 \to 4{,}096$)? To all seven linear maps of all 32 layers?
5.  Full fine-tuning of an 8B model with mixed-precision Adam: how many bytes per parameter, and how many GB of model states? Where does each byte go?
6.  Why can CT-CHAT’s 70B model be adapted on four 80 GB GPUs with LoRA and ZeRO-3, but not with ZeRO-2? Would full fine-tuning fit?
7.  Does LoRA make each training step faster than full fine-tuning? What does it save?
8.  AMOS-MM found frozen \> LoRA \> DoRA \> full fine-tuning. Name two features of the experiment, other than the dataset size, that could produce this ordering.
9.  In Resolution Meets Reduction, how long does each warm-up phase last on CT-RATE in epochs, and why is its length in optimiser steps uncertain?
10. Gemma-3-4B scored 20.5 F1 on Merlin with Primus but the best test F1 on CT-RATE in another configuration. What does the paper attribute the failure to, and what experiment would test that?
11. Biderman et al. report that LoRA “learns less and forgets less”. What were the two data regimes, and in which did high-rank LoRA match full fine-tuning?
12. NV-Reason-CT and MedGemma 1.5 use full fine-tuning and perform well. What would you need to conclude that full fine-tuning, rather than LoRA, was necessary for their results?
13. Design the smallest experiment that would show whether LoRA or full fine-tuning is better for CT report generation at CT-RATE scale.

Answers

1.  The projector and the LoRA factors (rank 128, alpha 256) receive updates. The frozen CT-CLIP encoder and the pretrained weights of the language model do not. Gradients pass through the language model’s frozen matrices to reach the adapters in earlier layers and the projector.
2.  LoRA: $W' = W_0 + \frac{\alpha}{r}BA$, trains $A, B$. DoRA: $W' = \mathbf m\,(W_0 + \frac{\alpha}{r}BA)/\|W_0 + \frac{\alpha}{r}BA\|_c$, trains $A, B, \mathbf m$. QLoRA: $W' = \operatorname{dequant}(W_0^{\text{NF4}}) + \frac{\alpha}{r}BA$, trains $A, B$. LoRA and DoRA can be merged. A QLoRA model can be merged after dequantising $W_0$ to 16 bits (or the merged matrix can be re-quantised).
3.  So that $BA = 0$ and training starts exactly at the pretrained model. With both random, the first forward pass would add a random perturbation to every adapted matrix, changing the model’s outputs before any learning.
4.  $16\times(14{,}336+4{,}096) = 294{,}912$, 0.50% of the matrix’s 58.7 million weights. All linear maps: $32\times 81{,}920\times16 = 41.9$ million, 0.52% of 8.03 billion.
5.  16 bytes: 2 for the bf16 weight, 2 for the bf16 gradient, and 4 each for the fp32 master copy, Adam’s momentum, and Adam’s variance. $16\times 8.03\times10^{9} \approx 128$ GB, before activations.
6.  The 16-bit weights alone take 141 GB, so they must be split across GPUs. Only ZeRO-3 partitions parameters. With rank-128 LoRA on all linear maps the states total about 168 GB, 42 GB per GPU under ZeRO-3; under ZeRO-2 each GPU would hold all 141 GB of weights. Full fine-tuning needs about 1.13 TB, 282 GB per GPU even under ZeRO-3: it would not fit.
7.  Not in general. The forward and backward passes still run through every frozen matrix. In one benchmark on a 7B model LoRA’s throughput was about 15% lower at a fixed batch size, while the original LoRA paper reported a 25% speedup on GPT-3 175B. It saves the gradients and optimiser states of frozen weights (memory), and it makes checkpoints small.
8.  Any two of: (i) one shared learning rate for all regimes (LoRA usually needs a higher one), (ii) 150 epochs without reported early stopping, (iii) single runs without seeds, with a frozen-to-LoRA difference about the size of the spread between frozen language models, and (iv) a metric (GREEN) that rewards complete, normal-sounding reports.
9.  One epoch: 6.25% of 16 epochs. In steps it is $\lceil 22{,}590/24\rceil = 942$ if each training report is one sample, but the paper calls Merlin’s 19,361 cases about half of CT-RATE’s training set, which fits counting each reconstructed volume (about two per report) as a sample. Then it would be roughly twice as many steps.
10. The authors attribute it to transferred hyperparameters (learning rates tuned on Qwen3-VL-2B) and conclude that language-side optimisation must be retuned. A learning-rate sweep for Gemma-3-4B on that configuration, with three seeds, would test it.
11. Instruction fine-tuning (about 100,000 prompt–response pairs) and continued pretraining (about 20 billion tokens), on code and mathematics. High ranks matched full fine-tuning in instruction fine-tuning; in continued pretraining the gap remained.
12. A LoRA (and a frozen) variant of the same system, trained on the same data with its own tuned learning rate and evaluated on the same benchmarks, ideally with several seeds, and a measure of what each variant forgets.
13. Fix the encoder, projector, 4B language model, CT-RATE training set, and evaluation. Train frozen, LoRA (all linear maps, $r \in \{16, 128\}$, $\alpha = 2r$), and full fine-tuning, each with its own learning-rate sweep and validation-based checkpoint selection, three seeds per arm. Report clinical macro F1 with intervals and a forgetting benchmark (for example MedQA and a general benchmark before and after). Repeat on a 10% subsample to see whether the ordering changes with data size.

## References

- Aghajanyan et al. 2020. Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning. https://arxiv.org/abs/2012.13255
- Baharoon et al. 2025. ReXGroundingCT: A 3D Chest CT Dataset for Segmentation of Findings from Free-Text Reports. https://arxiv.org/abs/2507.22030
- Bai et al. 2024. M3D: Advancing 3D Medical Image Analysis with Multi-Modal Large Language Models. https://arxiv.org/abs/2404.00578
- Ben-Zaken et al. 2021. BitFit: Simple Parameter-efficient Fine-tuning for Transformer-based Masked Language-models. https://arxiv.org/abs/2106.10199
- Biderman et al. 2024. LoRA Learns Less and Forgets Less. https://arxiv.org/abs/2405.09673
- Bumgardner et al. 2026. Curriculum-Driven 3D CT Report Generation via Language-Free Visual Grafting and Zone-Constrained Compression. https://arxiv.org/abs/2603.23308
- Chen et al. 2016. Training Deep Nets with Sublinear Memory Cost. https://arxiv.org/abs/1604.06174
- Chen et al. 2025 (Dia-LLaMA). Dia-LLaMA: Towards Large Language Model-driven CT Report Generation. https://papers.miccai.org/miccai-2025/paper/3319_paper.pdf
- Chen et al. 2026a. DeepTumorVQA: A Hierarchical 3D CT Benchmark for Stage-Wise Evaluation of Medical VLMs and Tool-Augmented Agents. https://arxiv.org/abs/2605.09679
- Dettmers et al. 2023. QLoRA: Efficient Finetuning of Quantized LLMs. https://arxiv.org/abs/2305.14314
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Hamamci et al. 2024b. Generalist Foundation Models from a Multimodal Dataset for 3D Computed Tomography. https://arxiv.org/abs/2403.17834
- Hayou et al. 2024. LoRA+: Efficient Low Rank Adaptation of Large Models. https://arxiv.org/abs/2402.12354
- Houlsby et al. 2019. Parameter-Efficient Transfer Learning for NLP. https://arxiv.org/abs/1902.00751
- Hu et al. 2021. LoRA: Low-Rank Adaptation of Large Language Models. https://arxiv.org/abs/2106.09685
- Li and Liang 2021. Prefix-Tuning: Optimizing Continuous Prompts for Generation. https://arxiv.org/abs/2101.00190
- Liu et al. 2023a. Visual Instruction Tuning. https://arxiv.org/abs/2304.08485
- Liu et al. 2024b. DoRA: Weight-Decomposed Low-Rank Adaptation. https://arxiv.org/abs/2402.09353
- Luo et al. 2023. An Empirical Study of Catastrophic Forgetting in Large Language Models During Continual Fine-tuning. https://arxiv.org/abs/2308.08747
- Maye-Lasserre et al. 2026. Generating Reports or Repeating Templates? Measuring and Mitigating Template Collapse in 3D CT Report Generation. https://arxiv.org/abs/2605.30984
- Myronenko et al. 2026. NV-Reason-CT: 3D Visual Language Model for CT Analysis. https://arxiv.org/abs/2609.27511
- Rajbhandari et al. 2019. ZeRO: Memory Optimizations Toward Training Trillion Parameter Models. https://arxiv.org/abs/1910.02054
- Sellergren et al. 2026. MedGemma 1.5 Technical Report. https://arxiv.org/abs/2604.05081
- Shukla et al. 2026 (MLMI). A Unified 3D Vision-Language Framework for Structured Multi-Study Volumetric Report Generation. https://papers.miccai.org/miccai-2026-sat/paper/MLMI_016.pdf
- Shuttleworth et al. 2024. LoRA vs Full Fine-tuning: An Illusion of Equivalence. https://arxiv.org/abs/2410.21228
- Suprijadi et al. 2026. Resolution Meets Reduction: Efficient Visual Context for 3D Radiology Report Generation. https://arxiv.org/abs/2608.08713
- Wang et al. 2026a. Enhancing Fine-Grained Spatial Grounding in 3D CT Report Generation via Discriminative Guidance. https://arxiv.org/abs/2604.10437
- Xin et al. 2025. Med3DVLM: An Efficient Vision-Language Model for 3D Medical Image Analysis. https://arxiv.org/abs/2503.20047
- Yang et al. 2022a. Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer. https://arxiv.org/abs/2203.03466
