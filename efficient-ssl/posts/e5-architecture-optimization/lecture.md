# Architectures, optimizers and number formats for cheaper pretraining

Source: https://xserban.github.io/folia/efficient-ssl/posts/e5-architecture-optimization/ · Version 0.9 (2026-12-07) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [He et al. 2021, Section 4 ImageNet Experiments, ‘Baseline: ViT-Large’], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Reading time about 90 minutes at the default depth; the lecture has two parts that can be read separately (Part 5a, architecture and growth; Part 5b, optimizers, precision and memory). This lecture builds on Lecture 1 (how pretraining cost is counted) and uses MAE, treated in Lecture 3, as its running example.*

## Introduction

Masked autoencoder (MAE) pretraining of a Vision Transformer (ViT), the ViT-B/16, on ImageNet-1K, is a well-measured run. The encoder has 86.6 million parameters (the MAE decoder, also trained, adds more). Each 224 × 224 image is cut into 196 patches of 16 × 16 pixels, and the encoder sees 49 of them, because 75% are masked. Each optimiser step processes 4,096 images. Fix the objective (reconstruct the masked pixels), the tokens, and the data. Three things that set the cost of the run are still open: the network that maps tokens to features, the rule that turns a gradient into a change of the weights, and the arithmetic in which the matrix products and the optimiser’s memory are held. This lecture asks how much of the cost of pretraining each of them can remove.

The three levers save in different units, and the units must not be mixed.

1.  *FLOPs per step.* A cheaper architecture or a smaller network at the start of training (FLOPs: floating-point operations) does less arithmetic for every image.
2.  *Steps to a target.* A better optimiser reaches a given loss in fewer steps. Each step may cost the same or more.
3.  *Throughput and bytes.* A lower-precision number format raises the FLOPs per second the hardware achieves on each matrix product, and a smaller optimiser state lets a larger model or batch fit on a device. Neither changes the number of steps or the FLOPs per step.

A lever that saves steps can cost time per step, and a lever that saves memory need not save time at all. The budget pays for wall-clock time on a given number of devices, which is the number of steps times the FLOPs per step, divided by the FLOPs per second actually achieved.

**Running example.** MAE on ViT-B/16 as above, the setting of the MAE experiments with the Jumbo token (Fuller et al. 2025) and, as we infer from its 110M parameters (ViT-B/16 encoder plus MAE decoder. The paper says only “ViT backbone”), of Cautious AdamW’s MAE run (Liang et al. 2024). MAE’s own speedup measurements, used in §4, were made with larger encoders: we use ViT-Large (ViT-L/16) as the backbone in our ablation study [He et al. 2021, Section 4 ImageNet Experiments, ‘Baseline: ViT-Large’], and its wall-clock table adds ViT-H (He et al. 2021). Three objects taken from it carry the worked numbers: (i) one transformer block, for counting FLOPs, (ii) one MLP weight matrix of shape 768 × 3,072, for optimiser state, gradient projection, and 8-bit formats, and (iii) a 2 × 2 matrix $G = \begin{pmatrix} 3 & 0 \\ 4 & 1 \end{pmatrix}$ standing in for a momentum update, on which the iteration behind the Muon optimiser can be followed by hand. A 6.7-billion-parameter ViT, the largest DINOv3 model, appears once to show what the memory arithmetic means at scale.

**Overview.** The lecture has two parts, each with its own summary and questions. Part 5a, architecture and growth: where a ViT block spends its FLOPs (§1), growing a network from a smaller one (§2), giving one global token more width (§3), convolutional, state-space, and structured backbones (§4), and generating weights with a generative model instead of training them (§5). Part 5b, optimisers, precision, and memory: what an optimiser stores (§6), orthogonalised updates with Muon (§7), preconditioned updates with Shampoo and SOAP (§8), two small changes to AdamW (§9), 8-bit number formats in the three matrix products of a linear layer (§10), and the memory of the optimiser state (§11). §12 reads the evidence for both parts. Most of the large-scale evidence for Part 5b comes from language models, and the lecture says so wherever it applies.

**Related lectures.** Lecture 1 defines how pretraining cost is counted and when a teacher’s cost can be written off (amortisation). Lecture 3 treats masking and token dropping as levers in their own right; here MAE’s masking is only the setting. Lecture 6 asks how the levers of this lecture combine with the others.

## Background: FLOPs, the transformer block, Adam, singular values, and floating-point numbers

**In short.** A matrix product costs about two operations per multiply-add, and training costs about three times the forward pass. A transformer block spends most of its arithmetic in a few large weight matrices, applied to every token. The Adam optimiser keeps two running averages for every weight, so its memory is twice that of the weights. Any matrix can be written as a rotation, a stretch along a few directions, and another rotation. The stretches are its singular values, and their ratio, the condition number, says how lopsided the matrix is. A floating-point number has a sign, an exponent, and a mantissa. Fewer bits mean a smaller range and coarser steps.

This section collects what the rest of the lecture assumes. Lecture 1 has the longer treatment of cost accounting.

### FLOPs of a matrix product

Multiplying an $N \times d_{\text{in}}$ matrix by a $d_{\text{in}} \times d_{\text{out}}$ matrix takes $N d_{\text{in}} d_{\text{out}}$ multiply-adds (MACs), counted as $2N d_{\text{in}} d_{\text{out}}$ FLOPs. A linear layer with weight $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ applied to $N$ tokens is such a product. The backward pass needs two products of the same size, one for the gradient with respect to the input and one for the gradient with respect to the weight, so a training step costs about three times the forward pass. Kaplan et al. state the same rule for language models: accounting for the backwards pass (approximately twice the compute as the forwards pass) [Kaplan et al. 2020, Section 2.1 Parameter and Compute Scaling of Transformers], training costs about $6$ FLOPs per parameter and token (Kaplan et al. 2020).

### The transformer block

A ViT block of width $d$ has four weight matrices: the query, key, and value projection ($d \times 3d$), the output projection ($d \times d$), and the two layers of the MLP ($d \times 4d$ and $4d \times d$). Together they hold $12d^2$ weights. Self-attention adds two products that have no weights: the scores $QK^\top$, an $N \times N$ matrix for $N$ tokens, and the weighted sum of the values. §1 counts their FLOPs.

### Three meanings of speedup

A reported speedup is one of three ratios: fewer steps to a target loss or accuracy, fewer FLOPs per step, or more FLOPs per second actually achieved on given hardware (higher utilisation, or a faster number format). Wall-clock time is

$$
\text{time} = \frac{\text{steps} \times \text{FLOPs per step}}{\text{achieved FLOPs per second}},
$$

and the budget pays for wall-clock time on stated hardware. A paper that reports steps per second, or images per second, has already combined the last two factors: a block with half the FLOPs runs more steps per second on the same hardware. A paper that reports “2× faster” without saying which ratio it measured cannot be compared with one that does.

### The Adam optimiser

Adam keeps, for every parameter, a running average of the gradient and one of its square. For a weight matrix with gradient $G_t$, these are $M_t = \beta_1 M_{t-1} + (1 - \beta_1) G_t$ (the first moment, or momentum) and $V_t = \beta_2 V_{t-1} + (1 - \beta_2)\, G_t \odot G_t$ (the second moment), with $\odot$ the elementwise product. After a correction for their start at zero, $\hat M_t$ and $\hat V_t$, the update divides one by the square root of the other, elementwise: $\hat M_t / (\sqrt{\hat V_t} + \epsilon)$. Each weight thus moves by roughly the same amount whatever the scale of its gradient. AdamW adds weight decay as a separate term. The cost is memory: two extra numbers per parameter, kept for the whole run.

### Singular values and condition number

Every real matrix $G$ can be written as $G = U S V^\top$, the singular value decomposition (SVD): $V^\top$ rotates the input, $S$ stretches it along each axis by a non-negative amount, a *singular value* $\sigma_i$, and $U$ rotates the result. The *condition number* is the largest singular value divided by the smallest. A large condition number means that the matrix acts strongly along a few directions and weakly along the others, that is, it is close to a matrix of lower rank.

**Worked example.** For $G = \begin{pmatrix} 3 & 0 \\ 4 & 1 \end{pmatrix}$, $GG^\top = \begin{pmatrix} 9 & 12 \\ 12 & 17 \end{pmatrix}$, whose eigenvalues are 25.65 and 0.35. Their square roots are the singular values, 5.064 and 0.592, and the condition number is 8.5: $G$ stretches one direction 8.5 times more than the other. The matrix $UV^\top$, which keeps the rotations and sets both stretches to 1, is $\frac{1}{\sqrt 2}\begin{pmatrix} 1 & -1 \\ 1 & 1 \end{pmatrix}$, a rotation by 45°. It is called the *polar factor* of $G$, and it is the orthogonal matrix closest to $G$. §7 computes it without an SVD.

### Floating-point numbers

A floating-point number is stored as a sign bit, $b_{\text{exp}}$ exponent bits, and $b_{\text{man}}$ mantissa bits, and a normal number represents $\pm (1.\text{mantissa})_2 \times 2^{E - \text{bias}}$, with $E$ the value of the exponent bits. The exponent sets the range, the mantissa the spacing of neighbouring values: with $b_{\text{man}}$ mantissa bits there are $2^{b_{\text{man}}}$ values between each power of two and the next. The usual 32-bit format (FP32) is 1-8-23. BF16 is 1-8-7: the range of FP32 with a much coarser spacing. The two 8-bit formats are E4M3 (1-4-3) and E5M2 (1-5-2). Values below the smallest normal number are represented with a fixed spacing (*subnormal* numbers), so their relative precision falls as they get smaller. §10 works with E4M3 in detail.

## Part 5a. Architecture and growth

The first part changes what the network computes for each image, keeping the optimiser and the number format fixed. Its savings are in FLOPs per step, and §1 shows where those FLOPs are.

## 1. The cost of a ViT block

**In short.** A ViT block does two kinds of work. The linear layers apply the same weight matrices to every token, so their cost grows in proportion to the number of tokens. Attention compares every token with every other, so its cost grows with the square of the number of tokens. At 224 × 224 with 16-pixel patches there are only 196 tokens, and attention is about 4% of a ViT-B block’s matrix arithmetic; with the 49 tokens an MAE encoder sees, about 1%. Attention catches up with the linear layers only at about 4,600 tokens. For ordinary image pretraining, the cost is therefore set by width, depth, and the number of tokens, not by the attention operator. Figure 1 shows the split as the number of tokens grows.

### FLOP count of one block

Take one block of width $d$ with $N$ tokens, and count only the matrix products, which dominate. The four weight matrices hold $12d^2$ weights (background section), and each weight is used once per token in a multiply-add, so the linear layers cost

$$
C_{\text{lin}} = 2 \cdot 12 d^2 \cdot N = 24 N d^2 \quad \text{FLOPs.}
$$

Attention computes the $N \times N$ score matrix $QK^\top$ ($N^2 d$ multiply-adds) and the weighted sum of the values ($N^2 d$ again), so

$$
C_{\text{att}} = 4 N^2 d, \qquad \frac{C_{\text{att}}}{C_{\text{lin}}} = \frac{N}{6d}.
$$

The ratio depends only on the number of tokens per unit of width. It equals 1 at $N = 6d$.

**Worked numbers.** For ViT-B, $d = 768$ and $N = 197$ (196 patches and one class token). The linear layers cost $24 \times 197 \times 768^2 = 2.79$ GFLOPs per block, attention $4 \times 197^2 \times 768 = 0.12$ GFLOPs: a ratio of 4.3%. Twelve blocks come to 34.9 GFLOPs, or 17.4 G multiply-adds, per image in the forward pass. The ratio is 1.1% at $N = 49$ (the visible tokens of the MAE encoder), 22% at $N = 1{,}024$ (a 512 × 512 image), and 89% at $N = 4{,}096$ (1,024 × 1,024). Attention overtakes the linear layers at $N = 6 \times 768 = 4{,}608$. For comparison, the ViT-Base of the Jumbo paper’s MAE table, with 86.6M parameters and 16.5 GFLOPs [Fuller et al. 2025, Section 4.4 Masked Autoencoding Experiments], is close to our count only if its GFLOPs count multiply-adds (16.5 G against our 17.4 G) (Fuller et al. 2025). The table does not state its counting convention, and its Jumbo rows cannot be reproduced from our count either (§3), so we do not use that column for cost arguments.

**Figure 1.** Each bar is the arithmetic of one ViT block for a given number of tokens: teal for the linear layers, whose cost grows in proportion to the number of tokens, ochre for attention, whose cost grows with its square. At image-pretraining sizes the ochre part is a sliver. The bars give the FLOPs of one ViT block’s forward pass, split into the linear layers ($24Nd^2$, teal) and attention ($4N^2d$, ochre), for six numbers of tokens from 49 (the MAE encoder) to 4,096 (a 1,024 × 1,024 image with 16-pixel patches), at width $d = 768$. The label above each bar is the ratio of attention to linear FLOPs, $N/(6d)$, not attention’s share of the bar. Notice that attention is a sliver at 49 and 197 tokens and still below the linear cost at 4,096 tokens. The two are equal only at $N = 6d = 4{,}608$, noted above the bars. *Try:* move the width slider to $d = 1{,}280$ (ViT-H): the crossing moves to 7,680 tokens and attention’s share at each $N$ shrinks, because the ratio is $N/(6d)$. Simplification: matrix products only. Softmax, normalisation, biases, and the patch embedding are left out.

### Consequences for Part 5a

At 224 × 224 resolution, a cheaper attention operator cannot save more than the 1–4% that attention costs. The levers that matter are the width $d$ (the cost grows as $d^2$), the depth (one block’s cost per layer), and the number of tokens $N$ (linear). §2 reduces width and depth for part of training, §3 adds width to one token only, and §4 replaces the token-wise computation of a ViT by convolutions or by a recurrence. Sub-quadratic backbones matter where $N$ is in the thousands: high-resolution images and video.

### Architecture changes for throughput and stability

At very large scale, the architecture is changed for the hardware rather than for accuracy. ViT-22B incorporates the following three main modifications to improve efficiency and training stability at scale: parallel layers, query/key (QK) normalisation, and omitted biases [Dehghani et al. 2023a, Section 2 Model Architecture]. Computing attention and the MLP in parallel from the same normalised input lets their input projections be fused into one product, and likewise the attention output projection with the MLP’s second layer. In PaLM, as ViT-22B reports, this technique sped up the largest model’s training by 15% without performance degradation [Dehghani et al. 2023a, Section 2 Model Architecture, ‘Parallel layers’]. Removing the biases of the QKV projections and the biases and centring of the layer norms improved accelerator utilisation (by 3%), without quality degradation [Dehghani et al. 2023a, Section 2 Model Architecture, ‘Omitting biases on QKV projections and LayerNorms’]. QK normalisation is a stability fix: training diverged for models with around 8B parameters [Dehghani et al. 2023a, Section 2 Model Architecture, ‘QK Normalization’], caused by very large attention logits. With these changes and its sharding scheme, ViT-22B reached a model flops utilisation (MFU) of 54.9% [Dehghani et al. 2023a, Section 3 Training Infrastructure and Efficiency, ‘Parameter sharding’] (MFU: the fraction of the hardware’s peak FLOPs that goes into the model’s own arithmetic). None of these changes reduces the FLOPs per image. They raise the fraction of the hardware that is used, which reduces time.

## 2. Progressive growth

**In short.** Early in training, the network’s updates are large and noisy, and a smaller network might learn the same coarse structure for less compute. Growth methods train a small network first and then map its weights into the large one, which continues training from that starting point instead of from random weights. Whether this saves compute depends on what is counted. LiGO, which learns the mapping, reports 55.4% fewer FLOPs for a supervised DeiT-Base (DeiT: data-efficient image Transformer, a ViT trained on ImageNet-1K alone) when the small DeiT-S is taken as already trained. A later paper (RBDC) that charges the cost of training the small network recomputes the same result as an 18.25% saving. Apollo grows a language model from a single layer and needs no pretrained small model. No growth method in the papers read here has been tested with a self-supervised objective. Figure 2 shows how the accounting changes the saving.

### The common form of growth methods

Every growth method has the same structure. A small network with parameters $\theta_{\text{small}}$ is trained, and a map $\Psi$ produces the large network’s starting point, $\theta_{\text{large}} = \Psi(\theta_{\text{small}})$. Its total cost is

$$
C_{\text{grow}} = C_{\text{small}} + C_\Psi + C_{\text{large, remaining}},
$$

and the saving is reported against the cost $C_{\text{large, scratch}}$ of training the large network from random initialisation to the same accuracy or loss. Methods differ in $\Psi$ (copying, stacking, learned), in whether $C_{\text{small}}$ is spent for this run or taken from an existing model, and in whether $C_{\text{small}}$ appears in the reported saving at all.

### LiGO: a learned linear growth operator

LiGO (Wang et al. 2023) learns $\Psi$ as a linear map of all the small model’s parameters. Such a map would be far too large to learn directly, so we factorise the linear transformation as a composition of (linear) width- and depth-growth operators, and further employ a Kronecker factorisation of these growth operators to encode architectural knowledge [Wang et al. 2023, Abstract] (a Kronecker factorisation writes a large matrix as the Kronecker product of two small ones, so only the small ones are learned): the width operator says how each new neuron is built from the old neurons of the same layer, the depth operator how each new layer is built from the old layers. The operator is trained briefly on the large model’s loss: we always use 100 gradient steps to learn the LiGO for all models [Wang et al. 2023, Section 4.1 Experimental Setup], after which the large model trains normally.

For language, LiGO saves 44.7% computational cost (FLOPs) of training BERT-Base [Wang et al. 2023, Section 4.2 Results and Analysis] from BERT-Small. For vision, supervised on ImageNet-1K, by growing from DeiT-S, LiGO can save 55.4% FLOPs and 52% GPU wall time to reach the same performance of 81% on ImageNet [Wang et al. 2023, Section 4.2 Results and Analysis], and from CaiT-XS to CaiT-S (CaiT: class-attention image Transformer, a deeper ViT variant) it saves FLOPs by 52.6% and wall time by 46.1% [Wang et al. 2023, Section 4.2 Results and Analysis]. The abstract summarises these as savings of up to 50% computational cost of training from scratch [Wang et al. 2023, Abstract] on both language and vision transformers [Wang et al. 2023, Abstract]. In each case the small model is trained beforehand, and its training cost is outside the reported saving.

### The small model’s cost

RBDC (Recursive Block-Diagonal Coupling) (Henry et al. 2026) objects that existing growth methods often assume the availability of narrower models, obscuring the true computational cost of the entire pipeline [Henry et al. 2026, Abstract]. Its comparison table gives LiGO on DeiT-Base an 18.25% FLOPs reduction at 81.71% accuracy [Henry et al. 2026, Section 4.3 Comparison with Network Growth Training Protocols, ‘Comparison on Vision Tran…], marked as a value that we have recomputed to account for the computation used for the narrower network [Henry et al. 2026, Table 2]. The paper does not show the calculation.

**Worked numbers.** A ViT-S block ($d = 384$) costs 0.26 of a ViT-B block ($d = 768$) at $N = 197$, by the formula of §1. If DeiT-S was trained for as many epochs as DeiT-B (LiGO’s paper trains all its vision transformers for 300 epochs [Wang et al. 2023, Section 4.1 Experimental Setup]), charging it adds about 0.26 of DeiT-B’s full scratch run. LiGO’s run then costs $(1 - 0.554) + 0.26 = 0.71$ of training DeiT-B from scratch, a saving of about 29%, not 55.4%. This 29% is an upper bound, because the two terms have different denominators. LiGO’s 55.4% is measured to 81% accuracy, a target that scratch DeiT-B reaches after some fraction $p$ of its schedule, at or before the end. LiGO’s own scratch DeiT-B ends at 81.10% [Wang et al. 2023, Table 2], so $p$ is probably close to 1 (the learning curve is not in the texts read). The small model then costs $0.26/p$ in LiGO’s units, and the charged saving is $1 - 0.446 - 0.26/p$, at most 29%. RBDC lists LiGO at 18.25% at 81.71% accuracy [Henry et al. 2026, Section 4.3 Comparison with Network Growth Training Protocols, ‘Comparison on Vision Tran…], recomputed to account for the narrower network [Henry et al. 2026, Table 2]. The formula gives 18.25% only at $p = 0.70$, that is, 81% after about 210 of 300 epochs, which is hard to reconcile with a scratch run that ends at 81.10% (our arithmetic and judgement). RBDC’s own baseline ends at 81.8%, a different run, and RBDC does not show its calculation, so it may charge the small model differently.

**Figure 2.** Cost of growing a large model from a small one, as a fraction of training the large model from scratch (the grey bar, 1.0). LiGO’s bar is split into the small model’s training (slate), the growth operator (too small to see for its 100 steps), and the large model’s remaining training (teal). The RBDC and Apollo bars are single totals, since both train their small models within the run. Notice that with the small model charged (caption state), LiGO’s DeiT-S → DeiT-B saving falls from 55.4% to at most about 29% by our arithmetic, below RBDC’s 37.7% for a method that trains its narrow models within the run. *Try:* switch to “small model already paid for” to see the savings as the papers report them. The bar for RBDC does not change, because its narrow models are always charged. Simplifications: the small model is charged at 0.26 of the scratch cost (ViT-S against ViT-B per block, same number of epochs), which is a lower bound on its charge, because LiGO’s saving is measured to 81% accuracy, which scratch DeiT-B reaches at or before its last epoch. RBDC’s own recomputation of LiGO (18.25%) is shown as a marker, and our arithmetic reproduces it only if scratch DeiT-B reaches 81% at 70% of its schedule, which is hard to reconcile with LiGO’s final 81.10%.

### Growth from scratch: Apollo and RBDC

Two methods avoid the pretrained small model. Apollo (Pan et al. 2024) grows depth during one run, starting from a single layer: Layer numbers of Apollo are \[1, 3, 6, 12\] and change at epoch \[2, 4, 10\] [Pan et al. 2024, Experiment, ‘Common setting’]. At each step it trains a randomly chosen depth, favouring shallow ones (low-value-prioritised sampling, LVPS), with weights shared across depths, and when it expands, the new layers are interpolated from the existing ones rather than stacked copies: our approach involves low-value-prioritised sampling (LVPS) to train different depths and weight sharing to facilitate efficient expansion [Pan et al. 2024, Abstract]. It reports the highest acceleration rate of 41.6% in FLOPs saving [Pan et al. 2024, Experiment on BERT] on BERT-Base (41.1% in wall time [Pan et al. 2024, Table 4]) and, in its own words, a remarkable 47.9% acceleration ratio [Pan et al. 2024, Experiment on GPT] on GPT-Base. All of its experiments are on language: we implement a series of experiments on BERT and GPT for validation [Pan et al. 2024, Experiment, ‘Common setting’].

RBDC is the vision counterpart. It builds wide models by coupling in a parameter-free block-diagonal way narrower, independently trained models in a recursive way [Henry et al. 2026, Abstract]: narrow DeiTs, trained independently, become the diagonal blocks of the weight matrices of a wider model, which then trains on, and the procedure recurses up to the target width. All narrow training is counted. On supervised DeiT-Base it reports a 37.7% FLOPs reduction on the same network with a slight accuracy increase (81.93% vs. the 81.8% baseline) [Henry et al. 2026, Section 4.3 Comparison with Network Growth Training Protocols, ‘Comparison on Vision Tran…] and a 21.8% reduction in normalised GPU training time [Henry et al. 2026, Section 4.3 Comparison with Network Growth Training Protocols, ‘Comparison on Vision Tran…].

#### Accounting differences between papers (research level)

The same method is reported with different savings by different papers. Apollo’s own table lists LiGO on BERT-Base at 33.5% FLOPs and 33.2% wall time [Pan et al. 2024, Table 4], against the 44.7% in LiGO’s paper. Apollo’s text does not say whether the difference is in accounting or in the accuracy target. For DeiT-Base, LiGO’s 55.4% and RBDC’s recomputed 18.25% are the same experiment under two accountings. Our 29% is a third, which ignores that LiGO’s saving is measured to a target reached before the end of the scratch schedule. In RBDC’s table, FLOPs savings are larger than time savings (37.7% against 21.8% for RBDC itself), which RBDC attributes mainly to the fact that our current implementation runs the networks sequentially rather than in parallel [Henry et al. 2026, Section 4.3 Comparison with Network Growth Training Protocols, ‘Comparison on Vision Tran…]. Narrow models also tend to use the hardware less fully than wide ones. A fair comparison states (i) whether the small model is charged, (ii) the accuracy or loss target, and (iii) FLOPs and wall time on the same hardware.

### In practice

Growth pays off when a smaller model of the same family already exists and its cost is legitimately sunk, for example when a series of model sizes is trained anyway. When the small model must be trained for the purpose, the saving shrinks by its cost. RBDC’s 37.7% on DeiT-Base, with everything charged, is the most directly comparable vision figure. Every vision result here is supervised ImageNet-1K classification. Whether a grown network keeps the benefits of masked or joint-embedding pretraining has not been tested in the papers read.

## 3. Allocating capacity across tokens: the Jumbo token

**In short.** A ViT gives every token the same width, so making the network wider makes every one of the 196 patch tokens more expensive. The Jumbo token makes only one token wide: the global token that summarises the image, which in a standard ViT is the \[CLS\] token. Because it is a single token, it can be three times as wide, with its own large MLP, at about 3% of the block’s cost with all 196 patch tokens. With the 49 tokens an MAE encoder sees, the share rises to about 12%. For attention it is cut into ordinary-width pieces that attend with the patches. Afterwards the pieces are joined again and pass through the wide MLP. In MAE pretraining of a ViT-Base, this raised linear-probe accuracy on ImageNet-1K from 68.1% to 73.0%, the same as a ViT-Large pretrained for half as many epochs (800 against 1,600), at the ViT-Base’s inference throughput. Fine-tuning accuracy is not reported for this experiment. Figure 3 draws the tokens to scale.

### Mechanism

A ViT block applies the same MLP (in a transformer usually called the feed-forward network, FFN) to every token. The Jumbo architecture (Fuller et al. 2025) replaces the class token by a Jumbo token that is J times wider than the patch width d [Fuller et al. 2025, Section 3.2 Design Specifics for Token-Width Asymmetry]. In each layer:

1.  *Split.* The Jumbo token of width $J d$ is cut into $J$ tokens of width $d$.
2.  *Attend.* The $J$ pieces and the $N$ patch tokens go through the layer’s ordinary self-attention together, so the Jumbo pieces read from the patches and the patches from them.
3.  *Merge and transform.* The $J$ pieces are concatenated back into one token of width $Jd$, which passes through its own FFN with hidden width $4Jd$. The patch tokens use the ordinary FFN.

In the authors’ words, for self-attention, the Jumbo token is split into $J\times$ as many tokens/heads, but the Jumbo FFN is only applied to the one (merged) token to reduce time and shared across layers to reduce memory [Fuller et al. 2025, Section 1 Introduction: Architecture, Accuracy, and Efficiency]. It does not share parameters with the patch FFN [Fuller et al. 2025, Section 3.2 Design Specifics for Token-Width Asymmetry].

### Cost of the Jumbo token

**Worked numbers.** An FFN of width $w$ with hidden width $4w$ holds $8w^2$ weights and costs $16w^2$ FLOPs per token. The patch FFN therefore costs $16Nd^2$ per layer, the Jumbo FFN $16(Jd)^2$, and

$$
\frac{C_{\text{Jumbo FFN}}}{C_{\text{patch FFN}}} = \frac{J^2}{N}.
$$

For $J = 3$ and $N = 196$ this is $9/196 = 4.6\%$. For the 49 visible tokens of an MAE encoder it is 18%, because the patch FFN shrinks with masking and the Jumbo FFN does not. The $J$ extra tokens in attention add little at $N = 196$. The shared FFN holds $8J^2d^2$ parameters, 42.5M for $J = 3$ and $d = 768$, close to the 44.1M difference between the ViT-Base+Jumbo and ViT-Base rows of the MAE table below. The paper states $J = 3$ for its Base models elsewhere (we use J = 3 for Base and J = 6 otherwise [Fuller et al. 2025, Section 4.1 ImageNet-1K Experiments with Compute-Efficient Baselines]). That the MAE runs also use $J = 3$ is our inference from the parameter counts. The authors’ summary of the cost argument is that the main drivers of computational cost (FLOPs per layer) are sequence length and patch width, D. The FLOP contribution from our Jumbo token is comparatively negligible [Fuller et al. 2025, Section 3.1 Design Motivation and Intuition] (their $D$ is our $d$).

**Figure 3.** One wide token next to 196 ordinary ones: because only one token is wide, its own large MLP costs little next to the MLP that every patch token passes through. The drawing shows one ViT layer with a Jumbo token to scale: each patch token is a cell of width $d$. The Jumbo token is one cell of width $J d$, cut into $J$ cells of width $d$ for attention and joined again for its own FFN. The counters give the FFN FLOPs of the patches and of the Jumbo token. Notice that at $J = 3$ and $N = 196$ the Jumbo FFN costs 4.6% of the patch FFN, although the Jumbo token is three times as wide. *Try:* set $N = 49$ (the visible tokens of MAE): the share rises to 18%. Set $J = 6$ and $N = 49$: the Jumbo FFN costs 73% of the patch FFN, and the token is no longer cheap. Simplifications: FFN FLOPs only, hidden width $4\times$. Attention and the class-token head are not counted.

### Results with MAE

The MAE experiment is the only self-supervised result in this lecture that changes a plain ViT and compares models of different cost at matched quality. The ConvNeXt V2 and Vision Mamba results of §4 change the backbone itself. The authors used MAE’s default settings and stated the limits: these experiments are expensive, so we leverage free TPU resources, perform no hyperparameter tuning, and compare against plain ViT results obtained with the same MAE implementation. After pre-training, we linear probe on ImageNet-1K to obtain accuracies [Fuller et al. 2025, Section 4.4 Masked Autoencoding Experiments].

| Model (MAE, ImageNet-1K) | Throughput (k img/s) | Parameters (M) | GFLOPs | Linear probe top-1 (%) |
|:---|---:|---:|---:|---:|
| ViT-Base | 3.1 | 86.6 | 16.5 | 68.1 [Fuller et al. 2025, Section 4.4 Masked Autoencoding Experiments] |
| ViT-Base+Jumbo | 3.1 | 130.7 | 16.9 | 73.0 [Fuller et al. 2025, Section 4.4 Masked Autoencoding Experiments] |
| ViT-Large | 1.0 | 304.4 | 59.7 | 73.0 [Fuller et al. 2025, Section 4.4 Masked Autoencoding Experiments] |
| ViT-Large+Jumbo | 1.0 | 382.2 | 59.9 | 74.0 [Fuller et al. 2025, Section 4.4 Masked Autoencoding Experiments] |

ViT-Base+Jumbo ties the ViT-Large MAE, while Jumbo is 3× faster with only 0.43× the parameters [Fuller et al. 2025, Section 4.4 Masked Autoencoding Experiments]. At Large scale the gain is smaller: ViT-Large+Jumbo reaches 74.0% against 73.0%, one point. Three qualifications apply. “3× faster” is inference throughput, measured for all experiments as follows: we measure throughput on an RTX 4090 GPU using PyTorch 2.6.0, torch.compile, and a 512 batch size [Fuller et al. 2025, Section 4 Experiments: Accuracy, Compute Efficiency, and Generality]. It is images per second through the full, unmasked network, not MAE training throughput and not time to a target accuracy. The table’s GFLOPs are likewise for all 196 tokens, but its Jumbo increments, +0.4 G at Base (16.5 → 16.9) and +0.2 G at Large (59.7 → 59.9), are smaller than the cost of the Jumbo FFN by our count: $8(Jd)^2$ multiply-adds per layer, about 0.51 G for 12 layers at $J = 3$, $d = 768$ and about 1.81 G for 24 layers at $J = 3$, $d = 1{,}024$ (our arithmetic). The paper does not say how it counts FLOPs, and its own ablation on ViT-Small reports 4.6 G with the shared FFN [Fuller et al. 2025, Section 4.8 Ablations], 4.6 G without layer sharing [Fuller et al. 2025, Section 4.8 Ablations], and 4.4 G without the Jumbo FFN [Fuller et al. 2025, Section 4.8 Ablations], so layer sharing cannot be why the column differs from our count. We rest the cost argument on the measured throughput and on our $J^2/N$, not on that column. In masked pretraining, by our count, the Jumbo FFN adds 18% to the encoder’s FFN compute (above). The schedules differ: 1600 epochs for ViT-Base, 800 epochs for ViT-Large [Fuller et al. 2025, Section 4.4 Masked Autoencoding Experiments]. And the gain is in linear probing, which reads the frozen global token and favours a representation that is linearly separable there. The table reports no fine-tuning, where MAE’s advantage is usually measured.

### Registers, an earlier use of extra tokens

Adding a few tokens to a ViT is not new. Registers are extra learnable tokens that are discarded at the output. They were introduced to remove artefacts, high-norm tokens appearing during inference primarily in low-informative background areas of images [Darcet et al. 2023, Abstract], and cost little: for four registers, the increase in FLOPs stays below 2% [Darcet et al. 2023, Appendix B Complexity analysis]. Registers have the patch width and fix a defect; the Jumbo token is wider and adds capacity.

### In practice

The Jumbo token keeps a plain ViT, so masking, sequence packing (several images’ tokens concatenated into one sequence), and standard attention kernels work unchanged. It is cheapest where $N$ is large relative to $J^2$: with MAE’s 49 visible tokens its FFN adds 18% to the encoder’s FFN compute at $J = 3$, against 4.6% with all 196 tokens. Its gains have been measured with MAE and linear probing only. How it behaves under fine-tuning and with joint-embedding objectives such as DINO is open.

## 4. Other backbones: convolutional, state-space, and structured

**In short.** Masked pretraining is cheap for a ViT because a masked patch can be left out: the encoder processes a quarter of the tokens and does a quarter of the work. A convolutional network slides its filters over a regular grid, and holes in the grid do not make dense convolution cheaper. ConvNeXt V2 makes masked pretraining work for convolutional networks with sparse convolution, which computes only at visible positions, but the measured gain is 1.3× in throughput at 60% masking, against 2.8× to 4.1× for MAE’s ViT at 75%, measured on other hardware and timed differently. Vision Mamba replaces attention by a recurrence whose cost grows linearly with the number of tokens, which is expected to pay off at high resolution (no measured high-resolution saving is in the texts read). Its best pretraining result uses a CLIP teacher. Structured weight matrices replace a dense matrix by a cheaper factorised one. Figure 4 compares the masked speedups with the ideal.

### ConvNeXt V2: masked autoencoding for a convolutional network

ConvNeXt V2 (Woo et al. 2023) proposes a fully convolutional masked autoencoder (FCMAE). It masks the image at random, with a masking ratio of 0.6 [Woo et al. 2023, Section 3 Fully Convolutional Masked Autoencoder, ‘Masking’]. A dense convolution applied to a masked image lets information cross from visible into masked regions as layers stack, so the encoder would see more than the visible pixels. The authors found that it is essential to prevent information leakage from the masked region in order to achieve good results [Woo et al. 2023, Section 3 Fully Convolutional Masked Autoencoder, ‘FCMAE’], and they convert the standard convolution layer in the encoder with the submanifold sparse convolution, which enables the model to operate only on the visible data [Woo et al. 2023, Section 3 Fully Convolutional Masked Autoencoder, ‘Encoder design’]. A submanifold sparse convolution computes outputs only at the positions that are active in its input, so the set of visible positions never grows. In the authors’ ablation on ConvNeXt-Base, ImageNet-1K fine-tuning accuracy rose from 79.3 without to 83.7 with sparse convolution [Woo et al. 2023, Section 3 Fully Convolutional Masked Autoencoder, ‘FCMAE’]. A second change, Global Response Normalization (GRN), addresses a potential issue of feature collapse at the MLP layer when training ConvNeXt directly on masked input [Woo et al. 2023, Section 1 Introduction].

### Ideal and measured speedups from masking

In a ViT, masking 75% of the patches removes 75% of the rows of every dense matrix product in the encoder, so the encoder’s ideal speedup is $1/0.25 = 4\times$. Dense matrix products of a quarter of the size run at nearly the same efficiency. Skipping the masked patches, MAE reduces the overall training FLOPs by 3.3×, which gives a 2.8× wall-clock speedup, and 3.5–4.1× [He et al. 2021, Section 4.1 Main Properties, ‘Mask token’] with a one-block decoder, a ViT-H encoder, or both (4.1× with both) (He et al. 2021). The ideal of 4× assumes a cost linear in the number of tokens. MAE notes that the speedup can be \> 4× for a masking ratio of 75%, partially because the self-attention complexity is quadratic [He et al. 2021, Section 4.1 Main Properties, ‘Mask token’], and its baseline encoder also processes the mask tokens. In a ConvNet with 60% masking, the ideal is $1/0.4 = 2.5\times$ (our arithmetic), but the visible 40% are processed by a sparse-convolution library, and sparse convolution libraries are not highly optimised for modern hardware [Woo et al. 2023, Appendix C Further Analyses, ‘Sparse encoding efficiency’]. ConvNeXt V2 measured on an NVIDIA RTX A6000 GPU … an average of 1.3× increase in throughput and a 2× decrease in max memory usage [Woo et al. 2023, Appendix C Further Analyses, ‘Sparse encoding efficiency’]. The Jumbo paper sets the two figures side by side: ConvNeXt V2 reports a 1.3× speedup using a 60% masking ratio … MAE report 2.8−4.1× speedups using a 75% masking ratio with plain ViTs [Fuller et al. 2025, Section 3.1 Design Motivation and Intuition].

**Figure 4.** Speedup from processing only the visible part of a masked image, against the visible fraction. The curve is the ideal encoder speedup $1/\text{visible}$ for a cost linear in the number of tokens, not an upper bound. MAE’s marks are whole-training figures (encoder and decoder), ConvNeXt V2’s a pretraining throughput. Marks: MAE’s measured speedups at 25% visible (3.3× fewer FLOPs, 2.8× wall-clock, up to 4.1× for a ViT-H encoder with a one-block decoder), and ConvNeXt V2’s 1.3× throughput at 40% visible. Notice that MAE’s wall-clock 2.8× is 70% of the linear-cost ideal of 4×, and its 4.1× (ViT-H with a one-block decoder) lies above that curve, partly because attention’s cost is quadratic in the number of tokens. ConvNeXt V2’s 1.3× is 52% of its ideal of 2.5×. The two measurements differ in hardware (TPU-v3 for MAE, an RTX A6000 GPU for ConvNeXt V2) and in what is timed (MAE: whole training against an encoder that processes mask tokens. ConvNeXt V2: sparse against dense convolution). The comparison shows the gap, not its exact size. *Try:* hover over a mark to read its source.

### Vision Mamba: a backbone linear in the number of tokens

State-space models such as Mamba process a sequence with a learned recurrence instead of attention: recent Vision Mamba (Vim) models exhibit nearly linear complexity in sequence length [Huang et al. 2024, Abstract]. By §1, this matters when $N$ is in the thousands. Huang et al. propose Stochastic Layer-Wise Shuffle (SLWS), a novel regularisation method that can effectively improve the Vim training [Huang et al. 2024, Abstract], which, in each layer and with a probability that grows with depth, shuffles the order of the input tokens and restores it at the output (Vim scans its tokens in order, so the shuffle changes what each layer sees). With masked feature distillation (MFD), in which the masked model predicts the features of a teacher, combined with SLWS, MambaMLP-L reaches 86.7%, surpassing ARM’s 1600-epoch result (84.5%) within just 300 epochs [Huang et al. 2024, Section 4.2 Main Results, ‘Vim Training Comparison’] (ImageNet-1K fine-tuning. ARM is autoregressive pretraining without a teacher, and for MFD, we observe a 0.3% improvement over MambaMLP-L (86.4% to 86.7%) [Huang et al. 2024, Section 4.2 Main Results, ‘Vim Training Comparison’] from SLWS). The two pretrainings also differ in resolution: ARM and MAE pre-train models with an input resolution of 192×192 and subsequently fine-tune with 224×224 [Huang et al. 2024, Section 4.2 Main Results, ‘Vim Training Comparison’], while we use image sizes of 192 and 224 for the MAE and MFD pipelines, respectively [Huang et al. 2024, A.2 Pre-training Settings]. The teacher is CLIP: for MFD pre-training, we use frozen CLIP vision encoders as tokenisers [Huang et al. 2024, Section 4.1 Implementation Settings]. The comparison is therefore between a distilled run and a teacher-free one. The cost of training CLIP, and of its forward pass at every step, is not part of the 300 against 1,600 epochs. Lecture 1 discusses when a teacher’s cost may be written off.

#### Structured weight matrices (research level)

Another way to cut the $24Nd^2$ of §1 is to replace each dense $d \times d$ matrix by a structured one with fewer parameters and FLOPs. For the cost $C$ of a matrix-vector multiplication (MVM), Qiu et al. note that $C$ of an MVM is $O(d^2)$ for a $d \times d$ dense matrix, but only $O(d^{3/2})$ for a block-diagonal matrix with $\sqrt{d}$ blocks [Qiu et al. 2024, Section 1 Introduction], and propose the Block Tensor-Train (BTT), a product of block-diagonal factors with permutations between them that can still mix all coordinates (Qiu et al. 2024). They report that BTT matches dense ViT-S/32 performance on ImageNet-1k with 3.8 times less compute [Qiu et al. 2024, Abstract], in supervised training, and that structured layers often require drastically different learning rates and initialisation scales compared to their dense counterparts [Qiu et al. 2024, Section 1 Introduction]. No self-supervised result with structured layers is in the papers read.

### In practice

For masked pretraining at 224 × 224, a plain ViT keeps the largest saving from masking, because dropped tokens are free. A ConvNet with sparse convolution trades much of that saving for its convolutional inductive bias and depends on the efficiency of the sparse library on the hardware at hand. State-space backbones are worth considering when the number of tokens is in the thousands. The strongest Vim pretraining result relies on a CLIP teacher and should be compared with other distilled runs, not with teacher-free ones.

## 5. Parameter generation

**In short.** If a generative model can produce images, perhaps it can produce the weights of a network. Parameter-generation methods collect many trained checkpoints, train a diffusion model on their weights, and then sample new weights in one pass, in minutes rather than the hours or days of training. The largest such method, RPG, generates networks of up to about 200 million parameters whose accuracy matches the checkpoints it was trained on. It is not a cheaper way to pretrain: its training data are checkpoints saved while fine-tuning a model that was already pretrained, and the generator is itself much larger than the networks it produces.

### The common pipeline

All methods here share three steps: (i) train or fine-tune target networks and save many checkpoints, (ii) train a generative model on the flattened weights of those checkpoints, and (iii) sample new weights and evaluate them. The cost of step (1) is the cost of conventional training, multiplied by the number of runs needed for enough checkpoints.

**p-diff** (Wang et al. 2024) is simple, utilising an autoencoder and a diffusion model [Wang et al. 2024, Abstract]: the autoencoder compresses a subset of the weights to a latent vector, and a latent diffusion model learns to generate such vectors. Its scale is small: by default it generates the parameters of the last two batch normalisation layers in ResNet-18 [Wang et al. 2024, Section 3.3 Ablation Analysis, ‘Where to apply p-diff’], and whole networks only for 5 small, hand-designed architectures (ranging from 24K to 81K parameters due to GPU memory constraints) [Wang et al. 2024, Section 3.2 Results, ‘Generalization to full parameter generation’].

**D2NWG** (diffusion-based neural network weights generation) conditions the weight diffusion model on the dataset, so that it can produce weights for a dataset it has not seen: we adopt a Set Transformer-based encoder (Lee et al., 2019a) T to encode the pretraining datasets [D2NWG (ICLR 2025), Section 3.3 DATASET ENCODING] ([D2NWG (ICLR 2025)](https://proceedings.iclr.cc/paper_files/paper/2025/file/f74d79573d71078848973009d0e99bdb-Paper-Conference.pdf "DIFFUSION-BASED NEURAL NETWORK WEIGHTS GENERATION")).

**RPG** (recurrent diffusion for large-scale parameter generation) ([RPG (NeurIPS 2025)](https://proceedings.neurips.cc/paper_files/paper/2025/file/85de6d4171114a24a083b5cdbc49091f-Paper-Conference.pdf "Scaling Up Parameter Generation: A Recurrent Diffusion Approach")) cuts the flattened weights into tokens. This processed sequence is fed into a recurrent model, which outputs per-token ‘prototypes’. Finally, a diffusion model uses these prototypes [RPG (NeurIPS 2025), Section 2.1 Overview] to generate each token’s weights. Because permuting the neurons of a layer gives a different weight vector for the same function, checkpoints from different runs can look unrelated. RPG handles this with a distinct permutation state S-encoded as a one-hot vector-for each checkpoint W [RPG (NeurIPS 2025), Section 2.2 Parameter Processing]. It reports being able to synthesise the parameters of models like ConvNeXt-L and LLaMA-LoRA, with up to about 200M weights, in a single pass [RPG (NeurIPS 2025), Section 1 Introduction], and for ConvNeXt-L (197.7 M parameters), we can synthesise the entire parameter within 1.3 minutes [RPG (NeurIPS 2025), Section 3.3 Ablation Studies, Analysis, and Comparison].

### Accuracy of the generated weights

In RPG’s comparison with earlier methods, the generated ViT-B scores 98.9 against 98.7 for the original models [RPG (NeurIPS 2025), Section 3.3 Ablation Studies, Analysis, and Comparison], where the second number is the average accuracy of corresponding original models [RPG (NeurIPS 2025), Section 3.3 Ablation Studies, Analysis, and Comparison]. p-diff runs out of memory for ResNet-18 and ViT-B [RPG (NeurIPS 2025), Section 3.3 Ablation Studies, Analysis, and Comparison] in the same comparison. The table’s caption does not name the dataset of each column; accuracies near 99% are not ImageNet-1K top-1 figures for a ViT-B, so the column probably refers to a smaller task. What the table shows is that the generated weights reproduce the accuracy of the checkpoints they were trained on. For tasks not seen in training, the authors use ViT-Tiny to train 1022 binary classifiers on CIFAR-10 with different binary embeddings and save 3 models for each classifier [RPG (NeurIPS 2025), Section 4.1 Experiment Designs]. On ten held-out binary tasks, the generated models reach 92.9% to 96.6% where the trained originals reach 96.7% to 98.9% (for example 96.7 against 92.9 [RPG (NeurIPS 2025), Section 4.2 Results for Unseen Tasks] and 98.9 against 96.6 [RPG (NeurIPS 2025), Section 4.2 Results for Unseen Tasks]).

### Costs and limits

| Method | Largest generated target | Where the training checkpoints come from | Generator size |
|:---|:---|:---|:---|
| p-diff | 24K–81K-parameter networks; two batch-normalisation (BN) layers of ResNet-18 | training runs of the small targets | not compared here |
| D2NWG | per-dataset weights, conditioned on a dataset encoder | trained models on the pretraining datasets | not compared here |
| RPG-L | about 200M parameters (ConvNeXt-L, 197.7M) | 50 checkpoints per model [RPG (NeurIPS 2025), Section 3.1 Setup], saved while fine-tuning pretrained timm models (timm: the PyTorch Image Models library) | 3,076M recurrent + 273M denoising = 3,349M |

The generator sizes come from RPG’s own table: the RPG-L column lists a generated model of ∼200 [RPG (NeurIPS 2025), Section 3.3 Ablation Studies, Analysis, and Comparison], a recurrent part of 3076 [RPG (NeurIPS 2025), Section 3.3 Ablation Studies, Analysis, and Comparison], and a denoising part of 273 [RPG (NeurIPS 2025), Section 3.3 Ablation Studies, Analysis, and Comparison], all values in millions [RPG (NeurIPS 2025), Section 3.3 Ablation Studies, Analysis, and Comparison]. The sum, 3.35 billion parameters to generate 0.2 billion, is our arithmetic. The training checkpoints come from fine-tuning: we finetune the full parameters of the models in timm and save 50 checkpoints as the training data [RPG (NeurIPS 2025), Section 3.1 Setup], so a pretrained model is a precondition of the method, not something it replaces. The authors name the open problems: it currently faces limitations in generating parameters for novel model architectures. Secondly, our approach is constrained by modelling parameter relationships within a single task [RPG (NeurIPS 2025), Section 6 Discussion and Conclusion].

### Relation to pretraining cost

Parameter generation amortises training, in the sense of Lecture 1: once a generator exists for an architecture and a family of tasks, new weights for that family are cheap. For pretraining a new encoder it offers nothing yet, because it needs trained checkpoints of that encoder to begin with and does not generalise to new architectures.

## Summary of Part 5a and check-yourself questions

**In short.** At 224 × 224, a ViT’s cost is in its linear layers. Attention is a few percent. Growth saves compute only if the small model is cheap or already paid for. One wide global token adds capacity at about 3% of a ViT-B block’s cost with all 196 tokens (about 12% with MAE’s 49 visible tokens) and, with MAE, matched a ViT-Large (pretrained for half as many epochs) in linear probing. Skipping masked input gives a ViT 70% or more of its linear-cost ideal speedup and a convolutional network about half of its own. Generating weights presupposes trained weights.

- *FLOPs of a block* (§1). $24Nd^2$ in the linear layers, $4N^2d$ in attention, ratio $N/(6d)$: 4.3% for ViT-B at 197 tokens, 1.1% at MAE’s 49 visible tokens, equal at $N = 4{,}608$. Architecture changes at scale, such as ViT-22B’s parallel layers and omitted biases, raise hardware utilisation rather than cut FLOPs.
- *Growth* (§2). LiGO reports 55.4% fewer FLOPs for DeiT-S → DeiT-B with the small model taken as given. Charged, the saving is at most about 29% by our arithmetic (an upper bound, since LiGO measures to 81% accuracy, which scratch DeiT-B reaches at or before the end of its schedule) and 18.25% by RBDC’s recomputation. RBDC reports 37.7% fewer FLOPs and 21.8% less time with all narrow training counted; Apollo, 41.6% on BERT-Base, language only. No growth method has been tested with a self-supervised objective.
- *Jumbo token* (§3). A global token $J$ times wider, split for attention and merged for its own shared FFN, costs $J^2/N$ of the patch FFN. With MAE, ViT-Base+Jumbo reached 73.0% linear-probe accuracy, as ViT-Large, at ViT-Base inference throughput. The ViT-Base runs had 1,600 epochs and the ViT-Large runs 800. Fine-tuning was not reported.
- *Other backbones* (§4). Masking gives a ViT 2.8–4.1× (MAE. 4× is the ideal for a cost linear in tokens, exceeded at 4.1× partly because attention is quadratic) and a ConvNet with sparse convolution 1.3× (ConvNeXt V2, ideal 2.5×), measured on different hardware. Vision Mamba is linear in $N$. Its best pretraining result distils a CLIP teacher.
- *Parameter generation* (§5). RPG generates up to about 200M parameters with a 3.35B-parameter generator trained on checkpoints from fine-tuning pretrained models: amortisation, not a substitute for pretraining.

**Check yourself (Part 5a)**

1.  For ViT-B ($d = 768$), what is the ratio of attention FLOPs to linear-layer FLOPs in a block at $N = 196$ and at $N = 4{,}096$, and what share of the block’s matrix FLOPs is attention at $N = 4{,}096$? At what $N$ are the two equal?
2.  LiGO reports a 55.4% FLOP saving for DeiT-S → DeiT-B. RBDC lists LiGO at 18.25% for the same target. How can both be correct? What would you need to know to reproduce the 18.25%?
3.  A Jumbo token of width $Jd$ passes through its own FFN once per layer. What is its FFN cost relative to the patch FFN for $J = 3$ and $N = 196$? For $J = 3$ and $N = 49$?
4.  MAE reports 2.8–4.1× wall-clock speedups at 75% masking. ConvNeXt V2 reports 1.3× throughput at 60% masking. What are the ideal encoder speedups, and why is the convolutional network further from its ideal?
5.  (Research level) RPG’s generated ViT-B matches the original models’ accuracy. Give two reasons why this is not a cheaper way to pretrain a ViT.

Answers

1.  The ratio is $N/(6d)$: $196/4{,}608 = 4.3\%$ and $4{,}096/4{,}608 = 89\%$. The share is $N/(6d + N)$: at $N = 4{,}096$, $4{,}096/8{,}704 = 47\%$ (at $N = 196$, 4.1%). Equal at $N = 6d = 4{,}608$, where the share is 50%.
2.  LiGO treats the DeiT-S checkpoint as already paid for. RBDC adds the cost of training the narrow network. Charging DeiT-S at 0.26 of DeiT-B’s full scratch run gives about 29% by our arithmetic, but that is an upper bound: LiGO’s 55.4% is measured to 81% accuracy, which scratch DeiT-B reaches after some fraction $p$ of its schedule, so in LiGO’s units the small model costs $0.26/p$. With $p = 0.70$ the charged saving equals RBDC’s 18.25%, but LiGO’s own scratch run ends at 81.10%, which makes such an early 81% hard to believe. RBDC may charge the small model differently, and its calculation is not shown.
3.  $J^2/N = 9/196 = 4.6\%$, and $9/49 = 18\%$.
4.  $1/0.25 = 4\times$ and $1/0.4 = 2.5\times$, for a cost linear in the number of tokens. Dropping tokens removes rows from dense matrix products, which stay efficient: MAE’s wall-clock 2.8× is 70% of its ideal, and its 4.1× exceeds it, partly because attention’s quadratic cost falls faster than linearly. Sparse convolution needs a separate library that is not well optimised for current GPUs, so ConvNeXt V2’s 1.3× is 52% of its ideal. The two numbers were also measured on different hardware and timed differently.
5.  Its training data are 50 checkpoints per model saved while fine-tuning an already pretrained model, so pretraining is a precondition, and the generator (3.35B parameters for RPG-L) is far larger than the ~200M-parameter networks it produces. It also does not yet generalise to new architectures.

## Part 5b. Optimisers, precision, and memory

The second part keeps the network fixed and changes how a gradient becomes an update (§6–9), the number format of the arithmetic (§10), and the memory held between steps (§11). §6–9 save steps, §10 saves time per step, and §11 saves memory.

## 6. Optimiser state and the update direction

**In short.** An optimiser turns the gradient of each step into a change of the weights, using a memory of past gradients. AdamW remembers two numbers per weight and rescales each weight’s step separately. The author of Muon reports, from inspecting transformer training, that for the weight matrices the accumulated gradient (the momentum) tends to point mostly along a few directions. A step that follows it would move the weights a lot in those directions and hardly at all in the others. The optimisers of §7 and §8 treat a weight matrix as a matrix, not as a list of numbers, and rebalance the step across directions. All of them can be written in one form, which the following sections fill in.

### A common form for optimiser updates

For a weight matrix $W$, every method in §6–9 and §11 is written as

$$
W_t = W_{t-1} - \eta_t\,\big(P_t + \lambda W_{t-1}\big),
$$

where $\eta_t$ is the learning rate at step $t$, $\lambda$ the weight decay, and $P_t$ a transformed momentum: the direction the method takes. Each method below is defined by its $P_t$ and by the state it must keep to compute it.

**AdamW.** With the moments of the background section,

$$
P_t^{\text{AdamW}} = \frac{\hat M_t}{\sqrt{\hat V_t} + \epsilon} \quad \text{(elementwise)},
$$

and the state is $M$ and $V$: two numbers per parameter. Each coordinate is normalised by its own history, independently of all others.

### The motivation for matrix-aware optimisers

The author of Muon reports that, based on manual inspection, the updates produced by both SGD-momentum and Adam for the 2D parameters in transformer-based neural networks typically have very high condition number. That is, they are almost low-rank matrices, with the updates for all neurons being dominated by just a few directions [Jordan 2024 (Muon blog post), Why is it good to orthogonalize the update?\[#\](https://kellerjordan.github.io/posts/muon/…] ([Jordan 2024 (Muon blog post)](https://kellerjordan.github.io/posts/muon/ "Muon: An optimizer for hidden layers in neural networks")). He speculates that orthogonalisation effectively increases the scale of other “rare directions” which have small magnitude in the update but are nevertheless important for learning [Jordan 2024 (Muon blog post), Why is it good to orthogonalize the update?\[#\](https://kellerjordan.github.io/posts/muon/…]. This is an observation by inspection and a conjecture, both from a blog post. The lecture uses it as the motivation the method’s author gives, not as an established fact about training.

**Worked numbers.** Take the stand-in momentum $G = \begin{pmatrix} 3 & 0 \\ 4 & 1 \end{pmatrix}$, with singular values 5.064 and 0.592 (background section). A step along $G$ moves the weights 8.5 times further along the first singular direction than along the second. An elementwise method like Adam rescales the four entries separately, which does not equalise the two directions, because they are not aligned with the coordinate axes. A method that replaces $G$ by its polar factor $UV^\top$ moves the same distance, 1, along both. §7 computes that factor.

## 7. Orthogonalised updates: Muon

**In short.** Muon keeps one momentum matrix per weight matrix, like SGD with momentum, but before applying it replaces it by the nearest matrix whose stretches in all directions are equal to one. Small directions of the momentum are enlarged and large ones shrunk, so the step is spread evenly. Computing this exactly would need a singular value decomposition, too slow to do at every step on a GPU. Muon instead applies five rounds of a cheap polynomial in the matrix, built only from matrix products, that pushes every stretch towards one. On language models, a carefully scaled version reached AdamW’s loss with about half the training FLOPs. The extra arithmetic is small when each step processes many tokens, and larger when it does not, as in masked pretraining with few visible tokens per image, or when every device repeats it. Figure 5 follows the iteration on the 2 × 2 example.

### The Muon update

Muon applies to the 2D parameters of neural network hidden layers [Jordan 2024 (Muon blog post), Definition\[#\](https://kellerjordan.github.io/posts/muon/#definition)] ([Jordan 2024 (Muon blog post)](https://kellerjordan.github.io/posts/muon/ "Muon: An optimizer for hidden layers in neural networks")). With momentum $M_t = \mu M_{t-1} + G_t$ (a running sum, not the average used for Adam’s first moment in the background section. The public implementation defaults to Nesterov-style momentum [Jordan 2024 (Muon blog post), Empirical considerations\[#\](https://kellerjordan.github.io/posts/muon/#empirical-consider…], which these formulas leave out) and $M_t = USV^\top$, its direction is

$$
P_t^{\text{Muon}} = \gamma \cdot \operatorname{NS}_5(M_t) \approx \gamma\, UV^\top,
$$

where $\operatorname{NS}_5$ is five steps of the Newton–Schulz iteration below and $\gamma$ a scale factor (not the coefficient $c$ of the iteration). Compared with AdamW, the state is one matrix instead of two, and the normalisation acts on the singular values of the whole matrix instead of on each entry.

### The Newton–Schulz iteration

One step of the quintic Newton–Schulz iteration is

$$
X \leftarrow aX + b\,(XX^\top)X + c\,(XX^\top)^2 X.
$$

If $X = USV^\top$, then $XX^\top = US^2U^\top$, and every term is $U(\cdot)V^\top$ with a power of $S$ in the middle: the step keeps $U$ and $V$ and maps each singular value $\sigma$ to

$$
\varphi(\sigma) = a \sigma + b \sigma^3 + c \sigma^5 .
$$

Writing $T$ for the number of steps, $T$ steps of the iteration with coefficients $(a, b, c)$ return $U\varphi^T(S)V^\top$ [Jordan 2024 (Muon blog post), Proving that NS iteration orthogonalizes the update\[#\](https://kellerjordan.github.io/pos…]. To reach $UV^\top$, every singular value must be driven to 1. The blog states the two conditions: to guarantee that the NS iteration converges to $\operatorname{Ortho}(G) = UV^\top$, all we need to do is (1) ensure that the initial entries of $S$ lie in the range $[0, 1]$ [Jordan 2024 (Muon blog post), Proving that NS iteration orthogonalizes the update\[#\](https://kellerjordan.github.io/pos…], and (2) choose $(a, b, c)$ so that $\varphi^T(\sigma) \to 1$ for every $\sigma$ in $[0, 1]$. The first is met by dividing by the Frobenius norm $\lVert G \rVert_F = \sqrt{\sum_{ij} G_{ij}^2}$, which is at least the largest singular value, before starting the NS iteration. This rescaling is benign because [Jordan 2024 (Muon blog post), Proving that NS iteration orthogonalizes the update\[#\](https://kellerjordan.github.io/pos…] the polar factor does not change when the matrix is scaled. For the second, the simple baseline (a, b, c) = (2, −1.5, 0.5) already works [Jordan 2024 (Muon blog post), Proving that NS iteration orthogonalizes the update\[#\](https://kellerjordan.github.io/pos…]. The slope at zero, $\varphi'(0) = a$, sets how fast small singular values grow: this coefficient is what controls the rate of convergence for small initial singular values [Jordan 2024 (Muon blog post), Tuning the coefficients\[#\](https://kellerjordan.github.io/posts/muon/#tuning-the-coeffici…].

**Worked numbers.** Start from $G = \begin{pmatrix} 3 & 0 \\ 4 & 1 \end{pmatrix}$, which stands in for the momentum $M_t$ (not for a gradient). Its Frobenius norm is $\sqrt{26} = 5.099$, and

$$
X_0 = G / \lVert G\rVert_F = \begin{pmatrix} 0.588 & 0 \\ 0.784 & 0.196 \end{pmatrix}, \qquad \sigma = (0.993,\ 0.116).
$$

With the baseline coefficients, $X_0X_0^\top = \begin{pmatrix} 0.346 & 0.462 \\ 0.462 & 0.654 \end{pmatrix}$, and one step gives

$$
X_1 = 2X_0 - 1.5\,(X_0X_0^\top)X_0 + 0.5\,(X_0X_0^\top)^2X_0 = \begin{pmatrix} 0.607 & -0.091 \\ 0.779 & 0.263 \end{pmatrix}, \qquad \sigma = (1.000,\ 0.230).
$$

The large singular value is already at 1. The small one has doubled. Over five steps the small one goes $0.116 \to 0.230 \to 0.442 \to 0.763 \to 0.989 \to 1.000$, and

$$
X_5 = \begin{pmatrix} 0.707 & -0.707 \\ 0.707 & 0.707 \end{pmatrix} = \tfrac{1}{\sqrt2}\begin{pmatrix} 1 & -1 \\ 1 & 1 \end{pmatrix} = UV^\top,
$$

the polar factor of the background section, computed with three matrix products per step ($A = XX^\top$, $A^2$, and $(bA + cA^2)X$) and no SVD.

### Tuned coefficients and the band \[0.7, 1.3\]

The baseline needs many steps for very small singular values: one of 0.01 takes 8 steps to come within 0.005 of 1. The blog’s author observed that exact convergence is unnecessary: the singular values may end up to about 0.3 away from 1 without harming the loss curve, so the goal becomes to maximise $a$ subject to $\lim \varphi^T(\sigma) \in [0.7, 1.3]$ [Jordan 2024 (Muon blog post), Tuning the coefficients\[#\](https://kellerjordan.github.io/posts/muon/#tuning-the-coeffici…], and found the coefficients (3.4445, −4.7750, 2.0315), which is what we use for the final design of Muon [Jordan 2024 (Muon blog post), Tuning the coefficients\[#\](https://kellerjordan.github.io/posts/muon/#tuning-the-coeffici…]. With them, it suffices to run the NS iteration for only 5 steps [Jordan 2024 (Muon blog post), Tuning the coefficients\[#\](https://kellerjordan.github.io/posts/muon/#tuning-the-coeffici…].

**Worked numbers.** With the tuned coefficients, the small singular value of $X_0$ goes $0.116 \to 0.393 \to 1.082 \to 0.691 \to 1.124 \to 0.736$ and the large one $0.993 \to 0.706 \to 1.108 \to 0.713 \to 1.099 \to 0.704$. After five steps,

$$
X_5 = \begin{pmatrix} 0.502 & -0.524 \\ 0.495 & 0.516 \end{pmatrix} \approx 0.72\; UV^\top, \qquad \sigma = (0.736,\ 0.704):
$$

not the polar factor, but a matrix with the same $U$ and $V$ and both singular values in the band. The tuned polynomial does not converge to 1. It oscillates, and after five steps it leaves every starting value between 0.05 and 1 somewhere in $[0.68, 1.13]$, almost entirely inside the band (only the lower end, 0.68, is just below 0.7). A singular value of 0.01 enters $[0.7, 1.3]$ after 4 tuned steps. The blog reports that training tolerates this, with its loss curves as the evidence.

**Figure 5.** A lopsided matrix turns a circle into a long, thin ellipse. Each step of the iteration pushes both axes towards the same length, and after five steps the ellipse is close to a circle, so the update moves about equally far in every direction. The figure follows the Newton–Schulz iteration on $G = \begin{pmatrix} 3 & 0 \\ 4 & 1\end{pmatrix}$. Left: the unit circle mapped by $X_k$, an ellipse whose semi-axes are the singular values of $X_k$ (teal: the initially small one, ochre: the initially large one. With the tuned coefficients the two cross at $k = 4$, so at $k = 5$ the teal axis is the longer). The dashed circle is the image under the polar factor $UV^\top$. Right: $\varphi(\sigma)$ on $[0, 1.2]$ and the path of the two singular values through $k$ steps, with the band $[0.7, 1.3]$ shaded. Notice that at $k = 5$ with the tuned coefficients (caption state) the ellipse is nearly a circle of radius about 0.72, inside the band but not on the unit circle, while the baseline coefficients reach the unit circle exactly. *Try:* step $k$ from 0 to 5 with the baseline coefficients and watch the small axis double at each early step. Then switch to the tuned coefficients and step again: both singular values overshoot past 1 and fall back. The iterates are exact for this matrix. A real momentum matrix is $768 \times 3{,}072$ and its smallest singular values are much closer to 0.

### Overhead in FLOPs

For an $m \times n$ weight with $m \le n$ (in this part of the lecture $m$ and $n$ are the shorter and longer sides of a weight matrix, not Lecture 3’s MLP width), each step of the NS iteration requires 2(2nm² + m³) matmul FLOPs [Jordan 2024 (Muon blog post), Runtime analysis\[#\](https://kellerjordan.github.io/posts/muon/#runtime-analysis)], at most $6nm^2$. The layer’s own forward and backward pass costs 6nmB, where B is the number of inputs passed through the layer during the step [Jordan 2024 (Muon blog post), Runtime analysis\[#\](https://kellerjordan.github.io/posts/muon/#runtime-analysis)]. Dividing, the FLOP overhead of Muon is at most Tm/B, where m is the model dimension, B is the batch size in tokens, and T is the number of NS iteration steps [Jordan 2024 (Muon blog post), Runtime analysis\[#\](https://kellerjordan.github.io/posts/muon/#runtime-analysis)]. For language-model training with half a million tokens per step, the blog concludes that Muon has a FLOP overhead below 1% [Jordan 2024 (Muon blog post), Runtime analysis\[#\](https://kellerjordan.github.io/posts/muon/#runtime-analysis)].

**Worked numbers.** With $T = 5$ and $m = 768$: the MAE encoder at 4,096 images and 49 visible tokens per image processes $B = 200{,}704$ tokens per step, and the overhead is $5 \times 768 / 200{,}704 = 1.9\%$. With all 196 tokens it would be 0.5%. With 256 images per step, as on a small cluster, $B = 12{,}544$ and the bound is 31%. Masked pretraining with modest batches is the setting in which Muon’s arithmetic is not negligible.

These figures assume that each matrix is orthogonalised once per step, by one device, with the matrices spread evenly over the devices. Dion3’s authors describe such schemes, with each device processing a different weight in parallel [Amsel et al. 2026, Section 2.3 Scalability of Muon]. If every data-parallel worker repeats the Newton–Schulz products on the full matrices, as early implementations of Muon [Amsel et al. 2026, Section 2.3 Scalability of Muon] did, the $B$ of the bound is the number of tokens per worker. With the 4,096 images spread over 64 workers, each processes $64 \times 49 = 3{,}136$ tokens, and the bound is $5 \times 768 / 3{,}136 = 122\%$ per device (our arithmetic). The bound counts FLOPs. The Newton–Schulz products run on the full matrix at once, and their time also depends on communication (below).

### Parameters covered by Muon

Muon does not replace AdamW everywhere: scalar and vector parameters of the network, as well as the input and output layers, should be optimised by a standard method such as AdamW. Muon can be used for 4D convolutional parameters by flattening their last three dimensions [Jordan 2024 (Muon blog post), Pytorch code]. In a ViT-B, the four matrices of each block hold $12 \times 768^2 \times 12 = 84.9$M of the 86.6M parameters (our arithmetic, encoder only, since the MAE decoder, which is also trained, is not counted). The patch embedding, position embeddings, class token, norms, biases, and the head stay on AdamW.

### Muon on large language models

The blog reports one comparison with AdamW at larger scale: Muon trained a 1.5B parameter transformer to GPT-2 XL level performance on HellaSwag in 10 8xH100-hours [Jordan 2024 (Muon blog post), Results\[#\](https://kellerjordan.github.io/posts/muon/#results)], while using AdamW to achieve the same result takes 13.3 hours [Jordan 2024 (Muon blog post), Results\[#\](https://kellerjordan.github.io/posts/muon/#results)], a ratio of 1.33 in time (our arithmetic. HellaSwag is a sentence-completion benchmark) ([Jordan 2024 (Muon blog post)](https://kellerjordan.github.io/posts/muon/ "Muon: An optimizer for hidden layers in neural networks")).

Moonlight (Liu et al. 2025) identified two crucial techniques for scaling up Muon: (1) adding weight decay and (2) carefully adjusting the per-parameter update scale [Liu et al. 2025, Abstract]. Without weight decay, while vanilla Muon initially converges faster, we observed that some model weights grew too large over time [Liu et al. 2025, Section 2.2 Scaling Up Muon, ‘Weight Decay’]. The update for an $m \times n$ matrix becomes

$$
W_t = W_{t-1} - \eta_t\big(0.2 \cdot O_t \cdot \sqrt{\max(m, n)} + \lambda W_{t-1}\big),
$$

with $O_t$ the orthogonalised momentum, which fills in the shared form with $P_t = 0.2\sqrt{\max(m,n)}\,O_t$, that is $\gamma = 0.2\sqrt{\max(m,n)}$. The factor is chosen to match the update RMS across all matrix parameters and also match it with that of AdamW [Liu et al. 2025, Section 3.1 Consistent Update RMS] (RMS: the root mean square of the update’s entries), so that AdamW’s learning rate and weight decay can be reused. In Moonlight’s scaling experiments, which use a series of dense models in Llama architecture [Liu et al. 2025, Section 3.2 Scaling Law of Muon], Muon only requires about 52% training FLOPs to match the performance of AdamW under compute-optimal setting [Liu et al. 2025, Section 3.2 Scaling Law of Muon], a factor of about 2 for language models. On memory, Muon uses only one momentum buffer, while AdamW uses two momentum buffers [Liu et al. 2025, Section 2.3 Distributed Muon, ‘Analysis’]. On time, the optimiser step in their distributed implementation takes usually 1% to 3% [Liu et al. 2025, Section 2.3 Distributed Muon, ‘Analysis’] of the forward-backward time.

#### Distributed implementations of Muon (research level)

The Newton–Schulz products need the whole matrix on one device, which conflicts with sharding the weights across devices. LazyMuon reports that from 0.5B to 7B, Muon’s per-step training time overhead grows by 18.7× [LazyMuon (Findings of EMNLP 2026), Section 1 Introduction] for Qwen2.5 models ([LazyMuon (Findings of EMNLP 2026)](https://aclanthology.org/2026.findings-emnlp.173.pdf "LazyMuon: Exploiting Angular Stability to Reduce Newton-Schulz Overhead in Muon for Efficient Large Model Training")). The overhead’s share of the step at either size is not given there. Dion replaces Newton–Schulz iteration with amortised power iteration on a momentum buffer [Ahn et al. 2025, Abstract], designed for sharded weights, and was evaluated on language models from 160M to 3B parameters [Ahn et al. 2025, Abstract]. Dion3 (Amsel et al. 2026) reduces the overhead in four ways, three of them computational and the fourth concerning communication. A Gram Newton–Schulz iteration works on the small square matrix $XX^\top$ instead of the rectangular $X$, and its output is mathematically identical to that of standard Newton–Schulz but significantly cheaper to compute [Amsel et al. 2026, Section 4 Gram Newton-Schulz]. Custom kernels exploit the symmetry of $XX^\top$, and a new update rule orthogonalises only part of the momentum: at each step, we select only a fraction of the rows from the momentum matrix and perform the Muon update (including the orthogonalisation) as if the other rows did not exist [Amsel et al. 2026, Section 6 The Dion3 Update Rule]. Unlike the other changes, this rule changes the optimisation trajectory [Amsel et al. 2026, Section 6 The Dion3 Update Rule]. The fourth change, megabatching, groups all matrices of one shape into a single batch and so reduces the number of rounds of communication per optimiser step to a small constant [Amsel et al. 2026, Section 1 Introduction]. For a 7B-parameter language model trained on four GH200 GPUs [Amsel et al. 2026, Figure 1], the optimiser step of Muon, excluding the forward and backward passes, took 26 times as long as AdamW’s, and with all of Dion3’s changes 4 times [Amsel et al. 2026, Figure 1]. The abstract summarises this as matching or improving on Muon’s loss while reducing optimiser step time by up to 6× [Amsel et al. 2026, Abstract], and the authors add that Dion3 is still slower than AdamW [Amsel et al. 2026, Section 8.2 Dion3 Accelerates the Optimizer]. On quality, with a quarter of the rows selected, Dion3 reached a lower validation loss than NorMuon (a Muon variant that rescales each row of the update by a running second moment) for language models between 3B and 14B parameters trained on 10B tokens [Amsel et al. 2026, Section 8.1 Model Quality Is Preserved, ‘Dion3 improves the loss’]: in validation loss, Dion3 outperforms NorMuon at every scale [Amsel et al. 2026, Section 8.1 Model Quality Is Preserved, ‘Dion3 improves the loss’], although further work is needed to determine how widely this improvement generalises [Amsel et al. 2026, Section 9 Conclusion]. For language models trained with Muon, the same paper estimates that the optimiser step accounts for between 1% and 17% of total training time [Amsel et al. 2026, Section 9 Conclusion]. The 17% comes from a supervised fine-tuning case [Amsel et al. 2026, Case Study 2: Standard Newton-Schulz takes 17% of Llama3-70B SFT time] of Llama3-70B with 131,072 tokens per batch (our reading of the paper’s Appendix E). The Dion and Dion3 evidence is from language models, and no vision run is reported for either. LazyMuon also trains vision transformers on ImageNet-1K, where the speedup over Muon increases from 1.17× on ViT-L to 1.27× on ViT-G [LazyMuon (Findings of EMNLP 2026), Section 5.4 Scaling Behavior Across Model Sizes]. The text read does not name that objective, and no self-supervised vision run is reported for any of the three. Several further distributed variants have been proposed. Their claimed speedups could not be checked against their texts and are listed in §16.

### In practice

Use Muon for the hidden weight matrices only, with AdamW for embeddings, norms, biases, and the head. Add weight decay and Moonlight’s update scale so that AdamW’s hyperparameters transfer. Before adopting it for masked pretraining, compute $Tm/B$ for the actual number of visible tokens per step, and per device if the implementation repeats the Newton–Schulz products on every data-parallel worker: at 49 tokens per image and a few hundred images per step, or a few thousand images spread over many workers that each repeat them, the Newton–Schulz arithmetic is a large fraction of the step. The 2× of Moonlight is a language-model figure at compute-optimal budgets. §8 shows how such figures change with scale and training length.

## 8. Preconditioned updates: Shampoo and SOAP

**In short.** Shampoo keeps, for every weight matrix, two running summaries of the gradients: one of how the rows vary together and one of how the columns do. It uses them to stretch and shrink the gradient so that frequently large directions are damped and rare ones amplified. Without the running summaries, it becomes the orthogonalised gradient that Muon approximates. SOAP finds the main directions of Shampoo’s summaries, rotates the gradient into them, runs ordinary Adam there, and rotates back. On language models trained with large batches it needed over 40% fewer steps than AdamW. Both keep several extra matrices per weight matrix. How much such optimisers save depends strongly on how well the AdamW baseline is tuned, on the model size, and on the length of training: in a careful benchmark (Wen et al.) the saving fell from 1.4× at 0.1 billion parameters to 1.1× at 1.2 billion. Figure 6 collects the reported speedups by setting.

### Shampoo

A *preconditioner* is a matrix that is used to transform (i.e., premultiply) the gradient vector [Gupta et al. 2018, Section 1 Introduction] before the step is taken (Gupta et al. 2018). A full preconditioner for an $m \times n$ weight would be $mn \times mn$. Shampoo instead maintains two different matrices, an $m \times m$ matrix for the rows of $G_t$ and an $n \times n$ matrix for its columns [Gupta et al. 2018, Section 1.1 Shampoo for matrices], built from $L_t = \sum_{\tau \le t} G_\tau G_\tau^\top$ and $R_t = \sum_{\tau \le t} G_\tau^\top G_\tau$, and applies their inverse fourth roots. Its direction is

$$
P_t^{\text{Shampoo}} = L_t^{-1/4}\, G_t\, R_t^{-1/4}.
$$

**Relation to Muon.** If the sums are dropped, $L = GG^\top = US^2U^\top$ and $R = G^\top G = VS^2V^\top$ (for $m < n$, $R$ is singular, so $R^{-1/4}$ is taken on its non-zero eigenvalues, a pseudo-inverse root. Shampoo itself adds a small multiple of the identity), and $L^{-1/4} G R^{-1/4} = (US^{-1/2}U^\top)(USV^\top)(VS^{-1/2}V^\top) = US^{-1/2}SS^{-1/2}V^\top = UV^\top$: the polar factor. The Muon blog notes that if preconditioner accumulation is removed, then Bernstein & Newhouse (2024) observed that the update becomes the following [Jordan 2024 (Muon blog post), Shampoo\[#\](https://kellerjordan.github.io/posts/muon/#shampoo)] orthogonalised gradient ([Jordan 2024 (Muon blog post)](https://kellerjordan.github.io/posts/muon/ "Muon: An optimizer for hidden layers in neural networks")). Muon is Shampoo without memory of past gradients, with momentum added and with the inverse fourth roots replaced by Newton–Schulz products.

### SOAP: Adam in Shampoo’s eigenbasis

SOAP (Vyas et al. 2024) starts from a reinterpretation: Shampoo is equivalent to running Adafactor in the eigenbasis of Shampoo’s preconditioner [Vyas et al. 2024, Abstract] (for Shampoo with exponent 1/2. Adafactor is a memory-saving approximation of Adam). SOAP is an algorithm that runs AdamW in the eigenbasis provided by Shampoo [Vyas et al. 2024, Section 1 Introduction]: with $Q_L$ and $Q_R$ the eigenvectors of $L$ and $R$,

$$
G' = Q_L^\top G\, Q_R, \qquad P_t^{\text{SOAP}} = Q_L \left(\frac{\hat M'_t}{\sqrt{\hat V'_t} + \epsilon}\right) Q_R^\top,
$$

where $V'$ is Adam’s second moment accumulated on the rotated gradient $G'$, and $M'_t = Q_L^\top M_t Q_R$ is the first moment, accumulated in the original space and rotated at each step: the authors retain momentum in the original space and project it onto the preconditioned space [Vyas et al. 2024, Section 3 Related Work], unlike GaLore (§11). The eigenvectors are recomputed only every $f$ steps, and it introduces only one additional hyperparameter (the preconditioning frequency) compared to Adam [Vyas et al. 2024, Abstract]. Its evidence is on language models: we evaluate SOAP on language model pre-training, with experiments on 360m and 660m sized models [Vyas et al. 2024, Abstract], where in the large batch regime, SOAP reduces the number of iterations by over 40% and wall clock time by over 35% compared to AdamW, with approximately 20% improvements in both metrics compared to Shampoo [Vyas et al. 2024, Abstract].

**Memory.** SOAP keeps $L$, $R$, $Q_L$, $Q_R$, and Adam’s two moments. Per $m \times n$ matrix the paper counts $2m^2$ (for $L, Q_L$) $+ 2n^2$ (for $R, Q_R$) $+ 3mn$ (for gradient, $M, V$) [Vyas et al. 2024, Section 7.2 Space usage of SOAP], adding that AdamW uses 3mn [Vyas et al. 2024, Section 7.2 Space usage of SOAP]. §11 works this out for the 768 × 3,072 MLP matrix: 5.25 times AdamW’s state. One-sided variants rotate only the smaller side, at a cost: the one-sided projection results in slightly reduced performance [Vyas et al. 2024, Section 7.1 One Sided Eigenbasis].

### Size of the reported speedups

Wen et al. (Wen et al. 2025) note numerous claims that alternative optimisers offer 1.4 to 2× speedup [Wen et al. 2025, Abstract] and attribute them partly to (i) unequal hyperparameter tuning and (ii) limited or misleading evaluation setups. They conduct a systematic study of ten deep learning optimisers across four model scales (0.1B–1.2B parameters) and data-to-model ratios (1–8× the Chinchilla optimum) [Wen et al. 2025, Abstract], tuning each optimiser separately. Their findings: (i) many reported speedups of 2× simply reflect a weak baseline [Wen et al. 2025, Section 1 Introduction], (ii) the speedup of matrix-based optimisers falls from 1.4× over AdamW for 0.1B parameter models to merely 1.1× for 1.2B parameter models [Wen et al. 2025, Abstract], and (iii) the ranking depends on training length: Muon performs the best at 1-4× Chinchilla ratio but is overtaken by Soap and Kron when the Chinchilla ratio increases [Wen et al. 2025, Section 3.3 Phase II: Coordinate Descent on Scaling-Sensitive Hyperparameters, ‘Result of…] (Kron is PSGD Kron, from preconditioned stochastic gradient descent, a preconditioner built from Kronecker factors. The Chinchilla ratio is the number of training tokens relative to the compute-optimal number for the model size).

A theoretical analysis offers a mechanism for the last point. In a simplified matrix-sensing model, the same normalised update magnitude makes Muon prone to overshooting near the solution, so its admissible step size shrinks with the residual scale. This links Muon’s early advantage and late-stage limitations to a common mechanism [Shen et al. 2026, Abstract]: an update whose singular values are all about 1 is large when the remaining error is small.

**Figure 6.** Reported speedups of matrix optimisers over AdamW, one marker per study and setting, on a logarithmic axis. The unit of each speedup (steps, FLOPs, or wall-clock time to a target loss, or Wen et al.’s speedup measure against a tuned AdamW) is in its label. Filled markers come from the method’s own text, hollow markers from the independent benchmark of Wen et al., which tunes every optimiser separately. Notice that every marker is a language model of at most a few billion parameters, and that the independent benchmark’s speedup falls from 1.4× at 0.1B to 1.1× at 1.2B parameters, the lowest value in the figure. No self-supervised vision speedup against AdamW is reported in the texts read, and the supervised vision comparisons that exist (in the text below) are not in the figure’s units. The Muon blog’s CIFAR-10 speed record is not a comparison with AdamW. The vision rows are therefore empty. *Try:* hover over a marker for its setting and source. The markers differ in unit, baseline tuning, and training length and are not directly comparable. The figure shows where evidence exists, not a ranking.

#### Optimiser benchmarks in vision (research level)

For vision, the benchmarks reported in the texts read are few and small. The results paper of AlgoPerf (a benchmark that times training algorithms to a target on a fixed set of workloads) cites a study benchmarking 23 optimisers across vision (ResNet-50, ViT-S) and language (Llama-60M) [Kasimbeg et al. 2026, Section 2 Background], which we did not read. AlgoPerf’s own tables include a supervised ImageNet ViT workload. On it, Muon (JAX) reached the target at 0.80 of the time budget [Kasimbeg et al. 2026, Table 5], against 0.75 for NAdamW (JAX) [Kasimbeg et al. 2026, Table 5], so Muon was slower there (the table lists no ResNet-50 time for either, and Muon (PyTorch) did not reach the ViT target). With targets relaxed by 10%, Muon (JAX) needed, on ResNet-50 and the ViT respectively, 0.40 and 0.48 [Kasimbeg et al. 2026, Table 10], against 0.45 and 0.51 for NAdamW (JAX) [Kasimbeg et al. 2026, Table 10]. These are submitted packages under one self-tuning configuration, not optimisers compared one against one. The other supervised result is SF-NorMuon’s (§9): on a ViT-B/16 trained on ImageNet-1K for 30,000 steps, 73.84% top-1 against 73.44% for SF-AdamW and 73.32% for AdamW [Apte et al. 2026, Appendix F Training Vision Transformers], a gap of half a point. No study in the texts read compares Muon, Shampoo, or SOAP with AdamW for a self-supervised ViT at any scale.

### In practice

Matrix optimisers have shown consistent but modest gains over a well-tuned AdamW in language-model pretraining up to about a billion parameters, with the gain shrinking as models grow. For masked or joint-embedding pretraining of a ViT, the relevant measurements do not exist yet: a run should compare against AdamW tuned with the same effort, at the intended model size and training length, and report steps, FLOPs, and wall-clock time separately.

## 9. Two modifications of AdamW: the cautious mask and schedule-free averaging

**In short.** Two changes keep AdamW’s state and add almost no arithmetic. The cautious mask skips, at each step, the coordinates where the momentum points one way and the current gradient the other, and scales up the rest so the step keeps its size. It is one line of code. Its authors show an MAE loss curve on ImageNet-1K for 50 epochs, but no speedup figure for MAE in the versions read. Schedule-free methods replace the learning rate that decays towards a planned end of training by an average of the iterates, so a run can be stopped or extended at any point without restarting its schedule. Schedule-Free AdamW won a benchmark in which each method had to use one setting for all tasks. Another paper finds it behind a well-tuned AdamW on language models.

### The cautious mask

Cautious optimisers (Liang et al. 2024) start from a simple rule: do not update unless the proposed update direction and the current gradients are aligned [Liang et al. 2024, Section 1 Introduction]. With $u_t$ the update an optimiser proposes (for AdamW, $\hat M_t/(\sqrt{\hat V_t}+\epsilon)$, written as a vector) and $g_t$ the current gradient, the cautious direction is

$$
P_t^{\text{C-AdamW}} = \alpha_t \left(\frac{\hat M_t}{\sqrt{\hat V_t}+\epsilon}\right) \odot \mathbb{1}[u_t \odot g_t > 0], \qquad \alpha_t = \frac{\dim(u_t)}{\operatorname{nnz}(u_t \odot g_t > 0) + \xi},
$$

so that the update is zeroed out for coordinates on which the sign of [Liang et al. 2024, Section 1 Introduction] $u$ and $g$ disagree, and $\alpha_t$ is a positive scaling factor, introduced to compensate the decrease of update magnitude due to masking [Liang et al. 2024, Section 1 Introduction]: the number of coordinates divided by the number kept, plus a constant $\xi$ that the authors set to $\xi = 1$ by default [Liang et al. 2024, Section 1 Introduction]. For a weight matrix with millions of entries it is negligible. The change is implemented with just a single line of code [Liang et al. 2024, Section 1 Introduction], and the authors prove that this modification preserves Adam’s Hamiltonian function and it does not break the convergence guarantee under the Lyapunov analysis [Liang et al. 2024, Abstract].

**Worked numbers.** Let $u = (0.3, -0.2, 0.1, -0.4)$ and $g = (0.5, 0.1, -0.2, -0.3)$. The products $u \odot g$ are $(0.15, -0.02, -0.02, 0.12)$, so the mask is $(1, 0, 0, 1)$ and the masked update $(0.3, 0, 0, -0.4)$. Two of four coordinates are kept, $\alpha = 4/2 = 2$ (ignoring $\xi$), and the cautious update is $(0.6, 0, 0, -0.8)$. With $\xi = 1$, this four-coordinate example would give $\alpha = 4/3$. $\xi$ matters only for tiny tensors.

**Evidence for vision.** The abstract reports consistent speed-up on LLM pretraining, but also image classification [Liang et al. 2024, Abstract]. The self-supervised experiment is a figure of evaluation loss of pretrained MAEs on ImageNet1K on ViT backbone for 50 epochs, using AdamW and C-AdamW [Liang et al. 2024, E.5 Pretraining Masked Autoencoders (MAEs)]: a loss curve over 50 epochs, against MAE’s usual 800–1,600, with no speedup factor and no downstream accuracy in the arXiv v4 or the ICLR 2026 text of the paper.

### Schedule-free averaging

Most training runs decay the learning rate towards a planned last step (a cosine schedule, for example), so the horizon must be fixed in advance, and extending a finished run means warming up and decaying again. Defazio et al. (Defazio et al. 2024) propose an approach that avoids the need for this stopping time by eschewing the use of schedules entirely [Defazio et al. 2024, Abstract]. The method keeps a fast sequence $z_t$, updated with a constant learning rate, and returns a running average $x_t$ of it. Gradients are evaluated at an interpolation between the two. It introduces no additional hyper-parameters over standard optimisers with momentum. Our method is a direct consequence of a new theory we develop that unifies scheduling and iterate averaging [Defazio et al. 2024, Abstract]. The interpolation takes the place of the first moment: Schedule-Free AdamW keeps no $M_t$ but stores $z$ in its place, so it holds three numbers per parameter, the weights ($x$ or $y$), $z$, and $V$, as AdamW holds $W$, $M$, and $V$. The third sequence is computed from the other two when needed. In the authors’ words, our efficient PyTorch implementation actually uses one buffer to always store z and the primary parameter buffer to store either x or y [Defazio et al. 2024, Section 4.4 Implementation Concerns], and this low memory usage is the case for AdamW also [Defazio et al. 2024, Section 4.4 Implementation Concerns]. With $y_t = (1 - \beta) z_t + \beta x_t$ the interpolated point ($\beta$ is the method’s momentum parameter, for which values of β similar to standard momentum values β≈0.9 appear to work well in practice [Defazio et al. 2024, Section 2 Method]) and $G_t = \nabla \mathcal{L}(y_t)$ the gradient there, the shared form of §6 is applied to $z$ rather than to the evaluated weights:

$$
P_t^{\text{SF-AdamW}} = \frac{G_t}{\sqrt{V_t} + \epsilon}, \qquad z_{t+1} = z_t - \eta_t\big(P_t^{\text{SF-AdamW}} + \lambda\, y_t\big), \qquad x_{t+1} = \tfrac{t}{t+1}\, x_t + \tfrac{1}{t+1}\, z_{t+1}.
$$

Here $G_t$ is the gradient evaluated at $y_t$ and $V_t$ is Adam’s second moment of those gradients. Two details differ from AdamW. The weight decay is computed at the interpolated point $y_t$, not at the weights being updated: we used decay at y for our experiments, as this matches the interpretation of weight-decay as the use of an additional L2-regulariser term in the loss [Defazio et al. 2024, Section 4.4 Implementation Concerns]. And $V_t$ carries no bias correction of its own. The authors fuse the Adam bias-correction term into the learning rate for simplicity [Defazio et al. 2024, Section 4.4 Implementation Concerns], so that $\eta_t = \eta\sqrt{1 - \beta_2^t}\,\min(1, t/t_{\text{warmup}})$, with a linear warmup. The plain average $x$ with weights $1/(t+1)$ is the version without warmup. With warmup, the paper weights each $z_{t+1}$ by the square of its learning rate. The weights used for evaluation are the average $x$.

The evidence is mixed. In the self-tuning ruleset of AlgoPerf (a benchmark that times training algorithms to a target on a fixed set of workloads), which requires submissions to use a single configuration across all workloads [Kasimbeg et al. 2026, Abstract], out of the 13 submissions in PyTorch and JAX, Schedule-Free AdamW ranked first [Kasimbeg et al. 2026, Abstract]. In language-model pretraining with tuned baselines, Apte et al. find that SF-AdamW, the current state-of-the-art anytime optimiser, consistently underperforms well-tuned AdamW baselines [Apte et al. 2026, Abstract], and propose SF-NorMuon, which combines schedule-free averaging with a Muon-like normalised update and matches or exceeds tuned AdamW on 125M and 772M parameter language models [Apte et al. 2026, Abstract]. The two findings are compatible: one rewards robustness without tuning, the other compares against a tuned baseline.

### In practice

For pretraining budgets, the value of schedule-free methods is the horizon: a self-supervised run that may be extended, or whose checkpoints are evaluated along the way, need not commit to a final step. The cautious mask is cheap to try on any momentum optimiser. For masked image pretraining its effect beyond a 50-epoch loss curve has not been reported in the texts read.

## 10. Number formats and the three matrix products of a linear layer

**In short.** Recent GPUs multiply 8-bit numbers about twice as fast as 16-bit ones. Training in 8 bits means storing the inputs of every large matrix product in an 8-bit format, multiplying them, and adding up the results in a wider format. An 8-bit number covers a small range, so each tensor is first multiplied by a scale that brings its largest value to the top of the range. If one scale serves a whole tensor whose values span many orders of magnitude, the small values fall to the bottom of the range and lose most of their precision. A separate scale per small block of values fixes this. Reported speedups over 16-bit training are 1.2× to 1.75× on language models, depending on the implementation it is compared with and on whether the saved memory is spent on a larger batch. DINOv3 trains with 8-bit matrix products, but no measured speedup for self-supervised ViTs is in the texts read. Figure 8 shows the effect of the scale on eight numbers, Figure 7 the three products of a linear layer.

### The three products of a linear layer

A linear layer computes $Y = XW^\top$ for an input $X \in \mathbb{R}^{B \times d_{\text{in}}}$, with $B$ the tokens per step as in §7, and a weight $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$. With $G_Y = \partial \mathcal{L}/\partial Y$ the gradient of the loss $\mathcal{L}$ with respect to the layer’s output, backpropagation needs two more products:

$$
Y = XW^\top, \qquad \frac{\partial \mathcal{L}}{\partial X} = G_Y\,W, \qquad \frac{\partial \mathcal{L}}{\partial W} = G_Y^\top X.
$$

These three general matrix multiplications (GEMMs) are almost all of a transformer’s FLOPs (§1). FP8 training casts their operands $X$, $W$, and $G_Y$ to FP8, each with its own scale, multiplies them on FP8 tensor cores, accumulates the sums in FP32, and rescales the result. The recommended split of formats is E4M3 for weight and activation tensors, and E5M2 for gradient tensors [Micikevicius et al. 2022, Section 3 FP8 Binary Interchange Format]: gradients need range more than precision. Everything else stays in higher precision: the softmax and normalisation layers, the master copy of the weights, and the optimiser update. In the original Transformer Engine recipe, as FP8-LM describes it, it applies FP8 solely for GEMM computation and still retains master weights and gradients using high precision, e.g., FP16 or FP32 [Peng et al. 2023, Introduction].

**Worked numbers.** In the running example, the first MLP layer (fc1, $768 \to 3{,}072$) of the MAE encoder sees $4{,}096 \times 49 = 200{,}704$ tokens per step. Its input $X$ is $200{,}704 \times 768$: 308 MB in BF16 and 154 MB in FP8. Its weight $W$ is $3{,}072 \times 768$. The forward product costs $2 \times 200{,}704 \times 768 \times 3{,}072 = 0.95$ TFLOPs, and the backward pass twice that.

**Figure 7.** A linear layer needs three matrix products in each training step, one in the forward pass and two in the backward pass. Each block is drawn with the 8-bit format its inputs are stored in. Here they are the three matrix products of fc1 in one MAE training step, drawn as blocks with their shapes ($B = 200{,}704$ tokens, $d_{\text{in}} = 768$, $d_{\text{out}} = 3{,}072$. The long token dimension is drawn compressed). Operands are coloured by format in the usual recipe: E4M3 for the input $X$ and the weight $W$, E5M2 for the output gradient $G_Y$. Every product accumulates in FP32. Notice that each tensor enters two products and that $G_Y$, the only operand in E5M2, appears in both backward products. *Try:* switch to “BF16” to compare the memory of the operands with the FP8 recipe. Simplification: one layer. Scales, transposes, and the BF16 copies kept for the backward pass are not drawn.

### FP8 formats and scaling

The two formats trade range against precision. For E4M3 the largest normal value is 1.75 × 2⁸ = 448 [Micikevicius et al. 2022, Table 1] and the smallest normal value $2^{-6} = 1.56 \times 10^{-2}$; for E5M2, 57,344 and $2^{-14} = 6.10 \times 10^{-5}$ (Micikevicius et al. 2022). E4M3 reaches 448 rather than 240 because infinities are not represented [Micikevicius et al. 2022, Section 3.1 Special value representations]: the top exponent, used for special values in other formats, holds normal values, and only $S.1111.111_2$ is kept for NaN. Subnormals extend the range downwards, to $1.95\mathrm{E}{-3}$ for E4M3 and $1.53\mathrm{E}{-5}$ for E5M2 [Peng et al. 2023, A.2 FP8 Tensor Scaling], with fewer significant bits. Because no tensor’s values fit these ranges by themselves, higher precision values need to be multiplied with a scaling factor prior to their casting to FP8 [Micikevicius et al. 2022, Section 2 Aspects of FP8 Usage in Deep Learning], and some networks require per-tensor scaling factors as FP8 dynamic range is not sufficient [Micikevicius et al. 2022, Section 2 Aspects of FP8 Usage in Deep Learning] to cover all tensors with one. A common choice is the scale factor $\kappa = 448/\operatorname{amax}$, which maps the tensor’s largest absolute value to the top of E4M3. *Just-in-time* scaling computes amax from the tensor itself, which needs an extra pass over the data. *Delayed* scaling takes it from the amax values of previous steps, based on the maximum absolute values observed in a certain number [Peng et al. 2023, A.2 FP8 Tensor Scaling] of iterations (Peng et al. 2023).

**Worked numbers.** Cast the eight values $(0.004, 0.02, 0.3, 0.05, 2.7, 600, -1.3, 0.8)$ to E4M3 (our arithmetic, rounding to nearest even).

- *Unscaled.* 600 exceeds 448 and saturates to 448 (25% error). 0.3 lies between the representable values 0.28125 and 0.3125 and rounds to 0.3125.
- *One scale for the tensor.* $\kappa = 448/600 = 0.747$. The value 0.004 becomes 0.00299, which is below the smallest normal number and rounds to the subnormal 0.0039. After dividing by $\kappa$ it reads 0.0052, an error of 31%. The other small values lose 2–5%.
- *One scale per block of four.* The first block, $(0.004, 0.02, 0.3, 0.05)$, gets $\kappa = 448/0.3 = 1{,}493$. Its values land in the normal range, and the errors fall to 0.4%, 0.4%, 0%, and 3.6%. The second block keeps the tensor’s scale.

**Figure 8.** Eight numbers stored in an 8-bit format: when one scale must fit the largest value, a much smaller value falls to the coarse bottom of the range and comes back with a large error. A separate scale for its own small group of values avoids this. The figure places the eight example values on a logarithmic number line of E4M3, before and after scaling. Tick marks are the representable values. The band left of $2^{-6}$ is the subnormal range, where representable values are evenly spaced and relative precision falls. Under each value, its relative error after the round trip (scale, round to E4M3, unscale). Notice that with one scale for the whole tensor (caption state) the value 0.004 lands in the subnormal range and returns with a 31% error, while with one scale per block of four its error is 0.4%. *Try:* switch between “no scale”, “per tensor”, and “per block of 4”, and, at the Mechanism and Research depths, drag the largest value from 600 down to 1: the smaller the outlier, the less the small values suffer from sharing its scale. The values are synthetic. Real activations of large transformers have a few outlier features of this kind.

### Block formats

Finer scaling is now in hardware. The MX (microscaling) formats use a shared power-of-two scale per block (E8M0: an 8-bit exponent with no mantissa): MXFP8 uses blocks of 32 with an E8M0 scale [fp4-training repository (vuiseng9), 1D Block Quantization, MX Format and NVFP4], and MXFP4 the same block size with 4-bit values. NVFP4 uses 16-element blocks instead of 32 and employs an FP8 scale instead of an 8-bit exponent [fp4-training repository (vuiseng9), 1D Block Quantization, MX Format and NVFP4] ([fp4-training repository (vuiseng9)](https://github.com/vuiseng9/fp4-training "vuiseng9/fp4-training")). These descriptions come from a practitioner’s repository, not a peer-reviewed text.

### Reported FP8 and FP4 speedups

| Setting | Comparison | Reported result | Source type |
|:---|:---|:---|:---|
| GPT-175B, H100 (FP8-LM) | against BF16 Megatron-LM; against Transformer Engine (the speedups with micro-batch 4 against 1) | 39% less memory, 75% faster; 37% faster than Transformer Engine [Peng et al. 2023, Abstract] | preprint |
| Language models, 8 × H100 (NeMo AutoModel) | against BF16, tensorwise scaling | over 1.2× [NVIDIA NeMo AutoModel documentation, FP8 training, Speed and Convergence], 1.24× in its figure [NVIDIA NeMo AutoModel documentation, FP8 training, Speed and Convergence], loss parity | vendor documentation |
| NVILA vision-language model (COAT’s FP8) | BF16 batch 4 against FP8 batch 16 | 2.0× throughput [Liu et al. 2024, Table 5]; MMMU (a multimodal reasoning benchmark) 47.9 → 47.0 | preprint |
| same, with gradient checkpointing | BF16 batch 30 against FP8 batch 36 | 1.18× (our arithmetic) from 579.9 [Liu et al. 2024, Table 5] against 491.7 [Liu et al. 2024, Table 5]; 2.9× against the BF16 batch-4 run without checkpointing | preprint |
| COAT, language and vision-language models | against BF16 | 1.54× less memory [Xi et al. 2024, Abstract], 1.43× faster [Xi et al. 2024, Abstract] | preprint |
| DINOv3 (self-supervised ViT) | none reported | trained with bf16 and fp8 matrix multiplications [DINOv3 model card, You need to agree to share your Hugging Face information to access this model] | model card |
| Llama3-8B, 8 × B200 (Transformer Engine) | NVFP4 against MXFP8 and BF16 | ~1.25× and ~1.65× [fp4-training repository (vuiseng9), (2) Transformer Engine (TE)] | GitHub repository |

FP8-LM also states the ceiling: theoretically, FP8 can achieve 2× speed-up [Peng et al. 2023, Introduction] over 16-bit formats (Peng et al. 2023). Its 75% is measured against a BF16 framework, its 37% against an FP8 framework that keeps more in high precision. The gap shows how much the baseline matters. Both also use the memory saving to raise the micro-batch size from 1 to 4. At the same micro-batch size of 1, FP8-LM’s GPT-175B run used 40.3 GB (-39%) at 27.1 samples/s (+21%) [Peng et al. 2023, Table 5], below the 28.7 samples/s of Transformer Engine’s FP8. The 75% comes from the run at micro-batch 4, 57.7 GB at 39.3 samples/s (+75%) [Peng et al. 2023, Table 5], which saves 13% of memory, not 39%. The 39% memory saving and the 75% speedup are therefore two different runs. The NeMo figure is over 1.2× training speedup on 8xH100 with tensorwise scaling [NVIDIA NeMo AutoModel documentation, FP8 training, Speed and Convergence] with loss parity with BF16 training [NVIDIA NeMo AutoModel documentation, FP8 training, Speed and Convergence] ([NVIDIA NeMo AutoModel documentation, FP8 training](https://docs.nvidia.com/nemo/automodel/development/fp8-training "FP8 Training in NeMo AutoModel")). NVILA adopts the FP8 implementation from COAT to accelerate its training [Liu et al. 2024, Section 2.2 Efficient Training, ‘2.2.2 FP8 Training’], and COAT itself reports its savings against BF16 [Xi et al. 2024, Abstract]. In NVILA’s table the 2.0× comes with a fourfold larger batch, so it is partly a memory effect. With gradient checkpointing in both runs, FP8 at batch 36 against BF16 at batch 30 gives 579.9 [Liu et al. 2024, Table 5] against 491.7 [Liu et al. 2024, Table 5], a throughput gain of 1.18× (our arithmetic) with a 20% larger batch for FP8. The table’s 2.5× and 2.9× are both relative to the BF16 run at batch 4 without checkpointing. DINOv3 is the only self-supervised vision model in the texts read that trains with FP8 matrix products ([DINOv3 model card](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m "facebook/dinov3-vitb16-pretrain-lvd1689m")), and no speedup is reported for it.

#### Stability with per-tensor scaling (research level)

The evidence that per-tensor FP8 is unsafe for large ViTs comes from one study of CLIP training (Wortsman et al. 2023): for float8 (fp8) training, a baseline which uses tensor-wise quantisation diverges for large models while SwitchBack matches the baseline [Wortsman et al. 2023, Figure 1]. SwitchBack uses 8 bit precision for the first two matrix multiplies but switches back to higher precision for the weight gradient [Wortsman et al. 2023, Section 2.2 SwitchBack, ‘2.2.1 Method’], with row-wise quantisation for the inputs and gradients and ii) tensor-wise quantisation for the weights [Wortsman et al. 2023, Section 2.2 SwitchBack, ‘2.2.1 Method’]: finer than per tensor for two of the three operands. The same study also found that the tensor-wise baselines can achieve high accuracy if the network is trained while keeping feature magnitudes small, which we accomplish via layer-scale initialised with zeros [Wortsman et al. 2023, Section 1 Introduction]. The FP8 results were obtained in simulation: our main focus is int8 as GPU support for float8 is rare, though we also analyse float8 training through simulation [Wortsman et al. 2023, Abstract]. It is a warning from simulation, not a measurement on FP8 hardware, and it concerns contrastive language-image pretraining, not masked or joint-embedding SSL.

#### Four-bit formats (research level)

For language models, Quartet reports that fully FP4-based training is a competitive alternative to FP16 half-precision and to FP8 training [Castro et al. 2025, Abstract], pre-training Llama-family models on the C4 dataset [Castro et al. 2025, Section 1 Introduction, ‘Contributions’]. For vision, the only FP4 training in the texts read is a demonstration in which both scripts train a tiny ViT (single Transformer block) on MNIST [fp4-training repository (vuiseng9), Varying Axis of Quantization], and training speedup is not reported, as our current implementation is slower [fp4-training repository (vuiseng9), (2) Transformer Engine (TE)] ([fp4-training repository (vuiseng9)](https://github.com/vuiseng9/fp4-training "vuiseng9/fp4-training")). The 1.65× of the table above is from the same repository, a Transformer Engine benchmark whose details are not in the text.

### In practice

FP8 GEMMs with BF16 everywhere else are available in NVIDIA’s Transformer Engine and NeMo, and DINOv3 was trained with them. For large ViTs, the safer recipe scales per row or per block (MXFP8) rather than per tensor, or keeps feature magnitudes small with zero-initialised layer scale, given the divergence reported for tensor-wise FP8 in large CLIP models. Expected speedups should be taken from measurements on the same hardware and against a comparable BF16 baseline. 2× is the ceiling for the GEMMs alone, and the rest of the step does not speed up.

## 11. Memory: optimiser state and gradient projection

**In short.** Training a model with Adam in the usual mixed-precision setup takes 16 bytes per parameter before any activations: a full-precision copy of the weights, the gradient, and Adam’s two running averages. For a ViT-B encoder that is 1.4 GB, which fits on any current GPU. For a 6.7-billion-parameter ViT it is 107 GB, more than one 80 GB GPU holds. Storing some of these in 8 or 16 bits cuts the 16 bytes to 6. Muon stores one running average instead of two. SOAP stores several extra matrices and needs more. GaLore keeps Adam’s state only for a low-dimensional projection of each gradient, which cuts the optimiser’s memory by up to two thirds while still training all the weights. None of this makes a step faster: the forward and backward passes are unchanged, and GaLore adds a periodic decomposition. The gain is that a larger model or batch fits on the same device. Figure 9 compares the methods per parameter and at the two model sizes.

### Bytes per parameter

FP8-LM counts mixed-precision Adam’s memory: the Adam optimiser consumes 16 bytes of memory per parameter during training [Peng et al. 2023, Section 2.2 FP8 Optimizer], 4 for the FP32 master weights, 4 for the gradients, and 4 + 4 for the two moments (Peng et al. 2023). Its own scheme keeps FP16 with tensor scaling for storing master weights [Peng et al. 2023, Section 2.2 FP8 Optimizer], FP8 gradients, an FP8 first moment, and an FP16 second moment: our FP8 mixed-precision optimiser consumes 6 bytes of memory per parameter during training [Peng et al. 2023, Section 2.2 FP8 Optimizer], 2 + 1 + 1 + 2. The master weights stay above 8 bits because it is crucial to keep the master weights using high precision [Peng et al. 2023, Section 2.2 FP8 Optimizer].

**Worked numbers.** For ViT-B with 86.6M parameters (the encoder only. The MAE decoder, also trained, adds its own), 16 bytes per parameter come to 1.39 GB. Adam’s moments alone, in FP32, are 693 MB. Under Muon on the blocks’ 84.9M matrix parameters (one buffer) and AdamW on the remaining 1.7M (two), the moments take 353 MB. For DINOv3’s ViT-7B, with 6.7B [Siméoni et al. 2025, Table 2] parameters (Siméoni et al. 2025), 16 bytes per parameter are 107 GB and 6 bytes 40 GB, before any activations.

### State per weight matrix

**Worked numbers.** For the $768 \times 3{,}072$ MLP matrix ($m = 768$, $n = 3{,}072$), counting optimiser state only, without the gradient, in FP32:

| Optimiser        | State (entries) |        For this matrix | Relative to AdamW |
|:-----------------|:----------------|-----------------------:|------------------:|
| AdamW            | $2mn$        | 4.72M entries, 18.9 MB |                 1 |
| Muon             | $mn$        |  2.36M entries, 9.4 MB |               0.5 |
| SOAP             | $2m^2 + 2n^2 + 2mn$        | 24.8M entries, 99.1 MB |              5.25 |
| GaLore, $r = 128$ | $mr + 2nr$        |  0.88M entries, 3.5 MB |              0.19 |

SOAP’s count follows its paper’s formula with the gradient removed (§8). Its $2n^2$ term, for the larger side, dominates. Muon’s halving is the one momentum buffer. GaLore’s row is explained next.

**Figure 9.** Training a network needs memory for more than its weights: a master copy of the weights, a gradient, and the optimiser’s running averages. The figure shows how many bytes per parameter five training setups need, and what that comes to for two model sizes. In detail: memory per parameter of the $768 \times 3{,}072$ MLP matrix for five schemes, split into master weights, gradient, and optimiser state, in bytes (following FP8-LM’s count, a separate 16-bit working copy of the weights is not counted), and, in the second panel, the total for all parameters of a ViT-B encoder (86.6M) and a 6.7B ViT, against the memory of one 80 GB device (dashed). Notice that with 16 bytes per parameter the 6.7B model needs 107 GB before activations, more than one such device, while with FP8-LM’s 6 bytes it needs 40 GB. *Try:* move GaLore’s rank $r$ from 32 to 768: at $r = m = 768$ its state equals AdamW’s plus the projection matrix. Simplifications: the matrix’s per-parameter bytes are applied to every parameter in the second panel. Muon, SOAP, and GaLore keep FP32 weights and gradients. Activations, which usually dominate for vision models at large batch, are left out. The ViT-B bars (0.5 to 4.3 GB) are too short to see on the 0 to 360 GB axis, so their values are printed.

### GaLore: Adam on a projected gradient

Low-rank adapters such as LoRA (low-rank adaptation) save memory by restricting the weights to a low-rank change, and such approaches typically underperform training with full-rank weights in both pre-training and fine-tuning stages since they limit the parameter search to a low-rank subspace [Zhao et al. 2024, Abstract]. GaLore (gradient low-rank projection) keeps the weights full rank and compresses the gradient instead. For a weight $W \in \mathbb{R}^{m \times n}$ with $m \le n$ and its gradient $G_t$:

1.  Every $T_{\text{proj}}$ steps, compute the SVD of the current gradient and take its top $r$ left singular vectors as the projection matrix $U_r \in \mathbb{R}^{m \times r}$ (the rank $r$ is GaLore’s, not Lecture 3’s count of merged tokens): GaLore re-initialises the projector by performing an SVD on the current gradient [Zhao et al. 2024, Section 4.1 Composition of Low-Rank Subspaces], every 200 steps [Zhao et al. 2024, Section 5.1 Comparison with Existing Low-Rank Methods, ‘ReLoRA’] (the paper’s $T$ is our $T_{\text{proj}}$, not the Newton–Schulz steps of §7) in its experiments.
2.  Project: $\tilde G_t = U_r^\top G_t \in \mathbb{R}^{r \times n}$, projecting from the shorter side, with a single projection matrix [Zhao et al. 2024, Section 4.2 Memory-Efficient Optimization, ‘Reducing memory usage of projection matrices’].
3.  Run Adam on $\tilde G_t$, with moments of shape $r \times n$.
4.  Project back: $P_t^{\text{GaLore}} = \alpha\, U_r \cdot \text{Adam}(\tilde G_t)$, an $m \times n$ update applied to the full weight, where $\alpha$ is a scale factor, set to 0.25 across the paper’s model sizes [Zhao et al. 2024, Section 5.1 Comparison with Existing Low-Rank Methods, ‘ReLoRA’] (not the $\alpha_t$ of §9).

The state is $U_r$ ($mr$) and two moments ($2nr$): mr+2nr against 2mr+2nr for LoRA [Zhao et al. 2024, Table 1]. Because $U_r$ changes every $T_{\text{proj}}$ steps, the weights move in different subspaces over training and are not confined to rank $r$.

The paper reports that GaLore reduces memory usage by up to 65.5% in optimiser states [Zhao et al. 2024, Abstract], and that 8-bit GaLore further reduces optimiser memory by up to 82.5% and total training memory by 63.3%, compared to a BF16 baseline [Zhao et al. 2024, Abstract], on LLaMA models pretrained on C4. It shows the feasibility of pre-training a 7B model on consumer GPUs with 24GB memory, without model parallelism, checkpointing or offloading [Zhao et al. 2024, Abstract]. That figure uses 8-bit optimisers and per-layer weight updates [Zhao et al. 2024, Section 4.3 Combining with Existing Techniques] and a small per-GPU token batch size (up to 500 tokens) [Zhao et al. 2024, Section 5.5 Measurement of Memory and Throughput]. The SVD is the bottleneck at scale: for Llama 7B the SVD computation takes up to 20 minutes per subspace update [Su et al. 2025, Section 4.1 Subspace Update, ‘4.1.2 Fast Randomized SVD’], and GaLore 2 replaces it by a randomised SVD that can be 15X faster than the original SVD operation with no loss in accuracy [Su et al. 2025, Section 4.1 Subspace Update, ‘4.1.2 Fast Randomized SVD’], integrates with fully sharded data parallelism, and was tested by pre-training Llama 7B from scratch using up to 500 billion training tokens [Su et al. 2025, Abstract].

#### Low-bit Muon state (research level)

Muon’s single momentum buffer can itself be stored in fewer bits, but less easily than Adam’s moments. MuonQ (Su et al. 2026) argues that Muon’s optimiser state is more sensitive to quantisation errors: because the orthogonalisation discards the magnitudes of singular values and retains only directional information, even small quantisation errors in singular vector directions are amplified in the update [Su et al. 2026, Abstract]. It normalises both the gradient and the momentum before quantising (rescaling both the gradient and the momentum at each step [Su et al. 2026, Section 4.2 Ablation Study, ‘Normalization without quantization’]), quantises its dominant singular components separately, and uses a non-uniform 4-bit grid that is finer where most values lie, and together, these techniques enable stable 4-bit quantisation of Muon’s optimiser states [Su et al. 2026, Abstract]. On LLaMA-1.1B trained on FineWeb, the validation perplexity was 11.47 with 4.50 GB of optimiser state for full-precision Muon [Su et al. 2026, Table 3], 12.42 with 1.13 GB for tensor-wise 8-bit state [Su et al. 2026, Table 3], 23.18 for tensor-wise 4-bit state [Su et al. 2026, Table 3], and 12.67 with 0.62 GB for MuonQ’s 4-bit state, at 10.72% more time per step [Su et al. 2026, Table 3]. The authors attribute the extra time to their large-batch setup, where the optimiser occupies an unusually large share of per-step time [Su et al. 2026, Section 4.1 Main Results, ‘Comparison with GRASP and training efficiency’]. These two baselines apply tensor-wise quantisation to the full momentum matrix [Su et al. 2026, Section 4 Experiments], and the paper cites earlier work showing that 8-bit blockwise quantisation preserves performance [Su et al. 2026, Section 5 Related Works, ‘Quantization of Optimizer States’], so the loss of 8-bit state here is not a property of 8-bit state in general. Tensor-wise 8-bit state cost about one point of perplexity there. MuonQ’s 4-bit state cost 1.2 points and is about 7.3 times smaller than full precision. All experiments are on language models up to 1.1B parameters [Su et al. 2026, Section 6 Conclusion, ‘Limitations and future work’].

### Memory savings and step time

GaLore leaves the forward and backward passes unchanged and adds an SVD every $T_{\text{proj}}$ steps. FP8 optimiser states save bytes, not FLOPs. Memory savings buy capacity: a model or batch that would otherwise need sharding, offloading, or activation checkpointing fits on the device, and that can save time indirectly. For a ViT-B the optimiser state is small next to the activations of a 4,096-image batch. By a rough count of our own, each block keeps about 16 values of width $d$ per token for the backward pass, assuming fused attention that does not store the $N \times N$ attention matrices (the inputs of its normalisations and matrix products, the queries, keys, and values, and the MLP’s four-times-wider hidden layer before and after its activation function). For the 200,704 visible tokens of the running example in BF16, that is $16 \times 308$ MB, about 4.9 GB per block and 59 GB for the encoder’s 12 blocks, spread over the devices, against 1.39 GB for weights, gradients, and Adam’s state at 16 bytes per parameter. The memory levers matter for multi-billion-parameter ViTs.

## Summary of Part 5b and check-yourself questions

**In short.** Matrix-aware optimisers rebalance the step across directions of a weight matrix. On language models they save steps, by a factor that shrinks as models grow and depends on how well the baseline is tuned. Eight-bit matrix products are at most twice as fast as 16-bit ones. Keeping them accurate needs a scale per block or row, rather than one per tensor, for tensors with outliers. Smaller optimiser states let bigger models fit but do not make steps faster.

- *Shared form* (§6). $W_t = W_{t-1} - \eta_t(P_t + \lambda W_{t-1})$. AdamW: $P = \hat M/(\sqrt{\hat V}+\epsilon)$, two numbers of state per parameter.
- *Muon* (§7). $P = \gamma \cdot \operatorname{NS}_5(M) \approx \gamma\,UV^\top$. Newton–Schulz maps singular values through $\varphi(\sigma) = a\sigma + b\sigma^3 + c\sigma^5$, and the tuned coefficients leave them in $[0.68, 1.13]$ after five steps. FLOP overhead at most $Tm/B$: 1.9% for MAE ViT-B at 4,096 images, 31% at 256, if each matrix is orthogonalised once per step. If every data-parallel worker repeats the products, $B$ is the tokens per worker (122% for 4,096 images on 64 workers). Dion3 cuts Muon’s optimiser-step time by up to 6× on language models, though it remains slower than AdamW’s. About 52% of AdamW’s FLOPs in Moonlight’s language-model scaling runs. Hidden matrices only.
- *Shampoo and SOAP* (§8). Shampoo’s $L^{-1/4}GR^{-1/4}$, with its accumulation removed, is the orthogonalised gradient that Muon approximates. SOAP runs AdamW in Shampoo’s eigenbasis, over 40% fewer iterations than AdamW on 360M and 660M language models in the large-batch regime, at 5.25 times AdamW’s state for a 768 × 3,072 matrix. Independent tuning shrinks matrix-optimiser speedups to 1.1× at 1.2B parameters, and rankings change with training length.
- *Cautious mask and schedule-free* (§9). One-line sign mask with rescaling. An MAE loss curve over 50 epochs, no speedup figure. Schedule-free averaging removes the fixed horizon. First in AlgoPerf’s self-tuning ruleset, behind tuned AdamW in another language-model study.
- *FP8* (§10). Three GEMMs with FP8 operands, FP32 accumulation, E4M3 for activations and weights, E5M2 for gradients. Per-tensor scaling sends small values into the subnormal range (31% error in the example). Per-block scaling fixes it (0.4%). Reported 1.2–1.75× on language models depending on the baseline and the batch size. Tensor-wise FP8 diverged for large CLIP ViTs in simulation.
- *Memory* (§11). 16 bytes per parameter for mixed-precision Adam, 6 for FP8-LM. GaLore up to 65.5% less optimiser state. Muon’s state in 4 bits (MuonQ), at a perplexity of 12.67 against 11.47 with full-precision state on a 1.1B language model. These savings let a larger model or batch fit. They do not make a step faster.

**Check yourself (Part 5b)**

6.  Normalise $G = \begin{pmatrix} 3 & 0 \\ 4 & 1 \end{pmatrix}$ by its Frobenius norm and apply one Newton–Schulz step with $(a, b, c) = (2, -1.5, 0.5)$. What happens to the singular values 0.993 and 0.116, and to which matrix does the iteration converge?
7.  Compute Muon’s FLOP overhead bound $Tm/B$ for a ViT-B ($m = 768$, $T = 5$) pretrained with MAE at 1,024 images per step and 49 visible tokens per image. Is it negligible?
8.  For a $768 \times 3{,}072$ weight in FP32, how much optimiser state do AdamW, Muon, SOAP, and GaLore with $r = 128$ keep?
9.  A tensor with values from 0.004 to 600 is cast to E4M3 with the scale factor $\kappa = 448/600$. What does 0.004 become, and what is its relative error after unscaling? What changes with one scale per block of four?
10. (Research level) Wen et al. report matrix-optimiser speedups of 1.4× at 0.1B parameters. Give three reasons why this need not predict the speedup for MAE pretraining of a ViT-L.

Answers

6.  0.993 → 1.000 and 0.116 → 0.230 (the step keeps $U$ and $V$ and applies $\varphi$ to each singular value). The iteration converges to the polar factor $UV^\top = \frac{1}{\sqrt 2}\begin{pmatrix} 1 & -1 \\ 1 & 1\end{pmatrix}$, reached to three decimals after five steps.
7.  $B = 1{,}024 \times 49 = 50{,}176$, and $5 \times 768 / 50{,}176 = 7.7\%$. Not negligible, against below 1% for typical language-model batches. This assumes the Newton–Schulz products are computed once per step. If each data-parallel worker repeats them, $B$ is the tokens per worker and the bound is larger by the number of workers.
8.  AdamW $2mn$ = 4.72M entries, 18.9 MB. Muon $mn$, 9.4 MB. SOAP $2m^2 + 2n^2 + 2mn$ = 24.8M entries, 99.1 MB. GaLore $mr + 2nr$ = 0.88M entries, 3.5 MB.
9.  $0.004 \times 0.747 = 0.00299$, below the smallest normal E4M3 value ($2^{-6}$). It rounds to the subnormal 0.0039, which unscales to 0.0052, a 31% error. With its own block scale ($448/0.3$), it maps to about 6.0, a normal value, and the error is 0.4%.
10. 1.  The speedup shrinks with model size (1.1× at 1.2B) and depends on how well AdamW is tuned and on the training length (rankings change with the Chinchilla ratio), (ii) Muon’s overhead $Tm/B$ is larger with MAE’s 49 visible tokens per image, and (iii) no study in the texts read measures these optimisers on a self-supervised ViT, and the MAE experiment of Cautious AdamW is a 50-epoch loss curve.

## 12. Reported results

**In short.** Only four results in this lecture come from self-supervised vision pretraining: the Jumbo token with MAE (linear probing), ConvNeXt V2’s masked autoencoder, Vision Mamba distilled from a CLIP teacher, and a 50-epoch MAE loss curve for Cautious AdamW. The large optimiser and low-precision results come from language models, with one vision-language model. Savings are reported in different units (FLOPs, steps, time, memory) and against baselines tuned with different care, so they cannot be ranked against each other or multiplied together without new measurements.

### Levers by unit and setting

Source types of the texts read: P = a peer-reviewed version (conference proceedings or its public record), R = arXiv preprint, B = blog, V = vendor documentation, G = code repository. Several preprints have since appeared at conferences; the column records what was read. Each number is from the section named in the first column.

| Lever (section) | Reported saving | Unit | Setting | Vision SSL? | Source |
|:---|:---|:---|:---|:---|:---|
| Parallel layers, no biases (§1) | 15% (measured in PaLM, cited by ViT-22B), 3% utilisation | time | ViT-22B, supervised (the 15%: PaLM, language) | no | R |
| LiGO (§2) | 55.4% (18.25% with the small model charged, by RBDC) | FLOPs | DeiT-S → DeiT-B, ImageNet-1K | no | R |
| Apollo (§2) | 41.6% | FLOPs | BERT-Base | no (language) | R |
| RBDC (§2) | 37.7% FLOPs, 21.8% time | FLOPs, time | DeiT-Base | no | R |
| Jumbo token (§3) | +4.9 points at equal inference throughput; ties ViT-L | accuracy, throughput | MAE ViT-B, ImageNet-1K, linear probe | yes | P, R |
| FCMAE sparse convolution (§4) | 1.3× throughput, 2× less memory | throughput | ConvNeXt V2, RTX A6000 | yes | R |
| SLWS with MFD (§4) | 86.7% in 300 epochs against 84.5% in 1,600 | epochs | MambaMLP-L, CLIP teacher | distilled | R |
| BTT layers (§4) | 3.8× less compute to match | FLOPs | ViT-S/32, ImageNet-1K | no | R |
| Muon (§7) | about 2× (52% of FLOPs) | FLOPs | language models | no | R |
| Dion3 (§7) | up to 6× less optimiser-step time than Muon; still slower than AdamW | optimiser-step time | language models, 7B on four GH200s | no | R |
| SOAP (§8) | over 40% fewer iterations, over 35% less time | steps, time | 360M and 660M language models, large batch | no | R |
| Matrix optimisers, tuned baselines (§8) | 1.4× (0.1B) to 1.1× (1.2B) | speedup vs tuned AdamW | language models | no | R |
| Cautious AdamW (§9) | loss curve only | loss | MAE ViT, 50 epochs | yes | P, R |
| Schedule-Free AdamW (§9) | first of 13 | time to target | AlgoPerf self-tuning workloads | no | R |
| FP8 (§10) | 1.75× vs BF16 Megatron-LM, 1.37× vs Transformer Engine (micro-batch 4 against 1); 1.21× at equal micro-batch | throughput | GPT-175B, H100 | no | R |
| FP8 (§10) | over 1.2× | time | language models, 8 × H100 | no | V |
| FP8 via COAT (§10) | 2.0× (batch 4 → 16); 1.18× with checkpointing in both runs (batch 30 → 36) | throughput | NVILA, vision-language | no | R |
| NVFP4 (§10) | ~1.65× vs BF16 | time | Llama3-8B, 8 × B200 | no | G |
| GaLore (§11) | up to 65.5% optimiser memory | memory | LLaMA on C4 | no | R |
| MuonQ (§11) | 7.3× less Muon state (4.50 → 0.62 GB), perplexity 11.47 → 12.67 | memory | LLaMA-1.1B on FineWeb | no | R |

### Main points

*Self-supervised vision evidence.* Of the twenty rows, four involve self-supervised pretraining of a vision model, and of these one (SLWS with MFD) depends on a CLIP teacher and one (Cautious AdamW) reports a loss curve without a speedup. The Jumbo result is the only one that compares models of different cost at matched quality, and its quality measure is linear probing.

*Units of the savings.* A FLOP saving (growth, BTT) becomes a smaller time saving when small or structured models use the hardware less well or, as in RBDC, are run one after another: RBDC saves 37.7% of FLOPs but 21.8% of time, mainly because its implementation trains the narrow networks sequentially (§2). A step saving (Muon, SOAP) becomes a smaller time saving when the optimiser’s own arithmetic is not negligible, which §7 showed for masked pretraining with modest batches. A throughput gain (FP8 in NVILA) may come from a larger batch rather than faster arithmetic: NVILA’s 2.0× comes with a fourfold batch, and with gradient checkpointing in both runs the FP8 gain is 1.18×. An optimiser-step saving (Dion3) shrinks the whole step only by the optimiser’s share of it. Memory savings (GaLore, FP8 states) are not time savings at all.

*Baselines.* LiGO’s saving falls from 55.4% to 18.25% when the small model is charged. FP8-LM’s speedup is 75% against a BF16 framework and 37% against an FP8 one, both with a four times larger micro-batch, and 21% against BF16 at the same micro-batch. Matrix-optimiser speedups of 2× elsewhere become 1.1–1.4× against a tuned AdamW.

*Missing experiments.* (i) Growth with a masked or joint-embedding objective, (ii) Muon or SOAP for MAE, DINO, or JEPA (joint-embedding predictive architecture) pretraining of a ViT-L or larger, with tuned baselines and stated training lengths, (iii) FP8 for self-supervised ViTs measured on hardware, with a stated scaling granularity, and (iv) any FP4 training of a ViT beyond a single-block model on MNIST. Lecture 6 asks how the levers that are measured combine.

## 13. Summary and defaults

**In short.** For self-supervised ViT pretraining at ordinary resolution, keep the plain ViT and spend capacity where it is cheap, count every model trained when comparing growth methods, treat optimiser speedups from language models as hypotheses to re-measure, treat 8-bit matrix products as an option to measure rather than a known saving for self-supervised ViTs (with fine-grained scales if used), and use memory-saving optimisers when memory, not time, is the constraint.

The defaults below follow from the evidence of §1–12. Each is stated with the setting in which it has been supported.

- *Architecture.* Keep a plain ViT, whose cost at 224 × 224 is in its linear layers (§1), and change how capacity is allocated before changing the backbone. A Jumbo token is the one such change measured with MAE (§3). Consider sub-quadratic backbones when the number of tokens reaches the thousands.
- *Growth.* Count the small model’s training when comparing growth methods with training from scratch (§2). Use growth when a smaller model of the same family is already paid for. When it is not, expect FLOP savings between about 18% (LiGO with DeiT-S charged, by RBDC’s recomputation. Our own charge gives at most 29%) and 38% (RBDC), and less in time.
- *Optimisers.* Treat 1.1–1.4× over a tuned AdamW as a language-model figure that shrinks with scale and depends on training length (§8), and re-measure on the self-supervised objective. Under Muon, keep AdamW for embeddings, norms, biases, and the head, add weight decay and the RMS-matching scale, and compute $Tm/B$ for the actual number of visible tokens per step, per device if the Newton–Schulz products are repeated on every worker (§7).
- *Precision.* FP8 matrix products are available and were used for DINOv3, but no speedup has been measured for a self-supervised ViT in the texts read (§10). If they are adopted, prefer row-wise or block-wise scales, or zero-initialised layer scale, given the simulated divergence of tensor-wise FP8 in large CLIP models, and measure against BF16 on the same hardware. Expect at most 2× on the matrix products and less on the whole step.
- *Memory.* Use GaLore or 8-bit optimiser states when the model or batch does not fit (§11). They do not shorten a step.

## 14. Open questions

**In short.** Most of the levers in this lecture have not been tested with self-supervised objectives on ViTs. The most useful experiments would measure growth, matrix optimisers, and FP8 on MAE, DINO, or JEPA pretraining at ViT-L scale or above, against equally tuned baselines, and report FLOPs, steps, and time separately.

- **Growth with self-supervised objectives.** Do LiGO, Apollo, or RBDC work with masked or joint-embedding objectives, where the target network’s features, not only its loss, must carry over from the small model?
- **Muon in masked pretraining.** Does Muon’s advantage survive masked self-supervised pretraining, where the number of tokens per step is small (raising $Tm/B$) and the training horizon long? Wen et al. found Muon overtaken at high Chinchilla ratios in language models. Reading a long SSL schedule in epochs as a high Chinchilla ratio is an analogy, not a measured correspondence.
- **Jumbo beyond linear probing.** How does the Jumbo token’s gain behave under fine-tuning and with DINO-style objectives, which also train a global token?
- **FP8 and outlier tokens.** What does FP8 do to the high-norm tokens that registers remove? Such outliers are exactly the values that set a per-tensor scale (§10).
- **The 18.25% recomputation.** At which epoch does DeiT-B trained from scratch reach 81%, LiGO’s target? Our arithmetic reproduces RBDC’s 18.25% only if it is at about 70% of the 300-epoch schedule, although LiGO’s own scratch run ends at 81.10%. RBDC does not show its calculation and may charge the small model differently.

## 15. Check yourself

The ten questions of the two parts form the check for the whole lecture: questions 1–5 at the end of Part 5a and 6–10 at the end of Part 5b, each block with its answers. Questions 5 and 10 are at the research level.

## References

- Ahn et al. 2025. Dion: Distributed Orthonormalized Updates. https://arxiv.org/abs/2504.05295
- Amsel et al. 2026. Dion3: Full-Stack Orthogonal Updates. https://arxiv.org/abs/2608.11612
- Apte et al. 2026. Anytime Training with Schedule-Free Spectral Optimization. https://arxiv.org/abs/2605.23061
- Castro et al. 2025. Quartet: Native FP4 Training Can Be Optimal for Large Language Models. https://arxiv.org/abs/2505.14669
- D2NWG (ICLR 2025). DIFFUSION-BASED NEURAL NETWORK WEIGHTS GENERATION. https://proceedings.iclr.cc/paper_files/paper/2025/file/f74d79573d71078848973009d0e99bdb-Paper-Conference.pdf
- Darcet et al. 2023. Vision Transformers Need Registers. https://arxiv.org/abs/2309.16588
- Defazio et al. 2024. The Road Less Scheduled. https://arxiv.org/abs/2405.15682
- Dehghani et al. 2023a. Scaling Vision Transformers to 22 Billion Parameters. https://arxiv.org/abs/2302.05442
- DINOv3 model card. facebook/dinov3-vitb16-pretrain-lvd1689m. https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m/raw/main/README.md
- fp4-training repository (vuiseng9). vuiseng9/fp4-training. https://github.com/vuiseng9/fp4-training
- Fuller et al. 2025. Thicker and Quicker: A Jumbo Token for Fast Plain Vision Transformers. https://arxiv.org/abs/2502.15021
- Gupta et al. 2018. Shampoo: Preconditioned Stochastic Tensor Optimization. https://arxiv.org/abs/1802.09568
- He et al. 2021. Masked Autoencoders Are Scalable Vision Learners. https://arxiv.org/abs/2111.06377
- Henry et al. 2026. Recursive Block-Diagonal Coupling for Resource-Efficient Training of Vision Models. https://arxiv.org/abs/2605.23656
- Huang et al. 2024. Stochastic Layer-Wise Shuffle for Improving Vision Mamba Training. https://arxiv.org/abs/2408.17081
- Jordan 2024 (Muon blog post). Muon: An optimizer for hidden layers in neural networks. https://kellerjordan.github.io/posts/muon/
- Kaplan et al. 2020. Scaling Laws for Neural Language Models. https://arxiv.org/abs/2001.08361
- Kasimbeg et al. 2026. Towards Easier-to-Tune Training Algorithms: New Results from AlgoPerf. https://arxiv.org/abs/2610.13036
- LazyMuon (Findings of EMNLP 2026). LazyMuon: Exploiting Angular Stability to Reduce Newton-Schulz Overhead in Muon for Efficient Large Model Training. https://aclanthology.org/2026.findings-emnlp.173.pdf
- Liang et al. 2024. Cautious Optimizers: Improving Training with One Line of Code. https://arxiv.org/abs/2411.16085
- Liu et al. 2024. NVILA: Efficient Frontier Visual Language Models. https://arxiv.org/abs/2412.04468
- Liu et al. 2025. Muon is Scalable for LLM Training. https://arxiv.org/abs/2502.16982
- Micikevicius et al. 2022. FP8 Formats for Deep Learning. https://arxiv.org/abs/2209.05433
- NVIDIA NeMo AutoModel documentation, FP8 training. FP8 Training in NeMo AutoModel. https://docs.nvidia.com/nemo/automodel/development/fp8-training
- Pan et al. 2024. Preparing Lessons for Progressive Training on Language Models. https://arxiv.org/abs/2401.09192
- Peng et al. 2023. FP8-LM: Training FP8 Large Language Models. https://arxiv.org/abs/2310.18313
- Qiu et al. 2024. Compute Better Spent: Replacing Dense Layers with Structured Matrices. https://arxiv.org/abs/2406.06248
- RPG (NeurIPS 2025). Scaling Up Parameter Generation: A Recurrent Diffusion Approach. https://proceedings.neurips.cc/paper_files/paper/2025/file/85de6d4171114a24a083b5cdbc49091f-Paper-Conference.pdf
- Shen et al. 2026. Towards Understanding the Power and Limits of the Muon Optimizer: A River-Valley Perspective. https://arxiv.org/abs/2606.21514
- Siméoni et al. 2025. DINOv3. https://arxiv.org/abs/2508.10104
- Su et al. 2025. GaLore 2: Large-Scale LLM Pre-Training by Gradient Low-Rank Projection. https://arxiv.org/abs/2504.20437
- Su et al. 2026. MuonQ: Enhancing Low-Bit Muon Quantization via Directional Fidelity Optimization. https://arxiv.org/abs/2605.11396
- Vyas et al. 2024. SOAP: Improving and Stabilizing Shampoo using Adam. https://arxiv.org/abs/2409.11321
- Wang et al. 2023. Learning to Grow Pretrained Models for Efficient Transformer Training. https://arxiv.org/abs/2303.00980
- Wang et al. 2024. Neural Network Diffusion. https://arxiv.org/abs/2402.13144
- Wen et al. 2025. Fantastic Pretraining Optimizers and Where to Find Them. https://arxiv.org/abs/2509.02046
- Woo et al. 2023. ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders. https://arxiv.org/abs/2301.00808
- Wortsman et al. 2023. Stable and low-precision training for large-scale vision-language models. https://arxiv.org/abs/2304.13013
- Xi et al. 2024. COAT: Compressing Optimizer states and Activation for Memory-Efficient FP8 Training. https://arxiv.org/abs/2410.19313
- Zhao et al. 2024. GaLore: Memory-Efficient LLM Training by Gradient Low-Rank Projection. https://arxiv.org/abs/2403.03507
