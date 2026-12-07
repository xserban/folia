# Fewer tokens per image: token reduction in the pretraining of vision transformers

Source: https://xserban.github.io/folia/efficient-ssl/posts/e3-tokens/ · version v0.8 (2026-12-07) · preview: not approved · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Han et al. 2024, §5, ¶3], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Reading time about 60 minutes at the default depth. This lecture builds on Lecture 1 (where the compute of visual pretraining goes) and assumes transformers at the level of queries, keys, values and a softmax.*

## Introduction

A Vision Transformer (ViT) processes an image as a sequence of tokens, one for each small square of the image. A 224 × 224 picture cut into 16 × 16 squares becomes 196 tokens, a 1024 × 1024 document page 4,096, and a 64-frame video clip at 384 × 384 pixels 18,432. Every layer of the network does a fixed amount of work for each token and a further amount for each pair of tokens. The token count is therefore the main dial that sets the cost of pretraining, and many of the methods that make self-supervised pretraining cheaper act on it: they drop tokens, shrink the image, pack images of different sizes together, merge similar tokens, or spend tokens where the image has detail.

This lecture asks how much of the cost of pretraining a ViT is set by the number of tokens per image, and which ways of reducing that number during pretraining save compute without costing accuracy at test time. The answer has two parts. The first is arithmetic: how the cost of a layer depends on the token count, and why halving the tokens of an ordinary image roughly halves the cost instead of quartering it. The second is evidence: what each method saves, measured how, against which baseline, and what it costs in accuracy, including the gap that opens when a model trained on partial or small images is tested on whole, full-size ones.

**Running example.** A ViT-L/16 image encoder at 224 × 224 pixels: 196 patch tokens of width 1024, 24 layers. This is the encoder of FLIP’s ablations, and it is followed through masking (98 and 49 tokens kept) and merging. The sections on lower resolution and packing use the models and image sizes of their papers: a ViT-H/14 at 25, 36 and 256 tokens in §4, images of 64 and 100 tokens in the worked row of §6. Once, in §5, the example is extended to video: V-JEPA 2’s ViT-g encoder at 16 frames of 256 × 256 pixels (2,048 tokens) and at 64 frames of 384 × 384 (18,432 tokens). The figures use a synthetic 224 × 224 picture with sky, ground and one small striped object, cut into the same 14 × 14 grid of patches, so that redundancy, dropping and merging can be seen.

**Plan.** The background section recalls patches, tokens and the transformer block. §1 derives the cost of a layer as a function of the token count. §2 treats random token dropping during training (MAE, FLIP, PatchDropout), §3 the train–test gap it creates and the remedies. §4 covers lower resolution and CLIPA’s inverse scaling law, §5 progressive resolution in video pretraining. §6 covers sequence packing (NaViT), §7 token merging (ToMe, AdaMerge), §8 methods that allocate tokens by content. §9 reads the evidence: what each headline number measures. §10 summarises, §11 lists open questions.

**Related lectures.** Lecture 1 converts FLOPs into GPU-hours and treats the compute budgets of large pretraining runs; this lecture uses its conversion. Lecture 2 covers LeVJEPA’s objective, in which dropping 95% of the tokens raises ImageNet accuracy; here only its dropping rule and its cost appear. Lecture 5 treats architectures that change the cost per token. Lecture 6 combines token reduction with the other levers and uses the progressive-resolution arithmetic of §5 as one stage of a stacked recipe.

## Background: patches, tokens and the transformer block

**In short.** A ViT cuts the image into squares called patches and turns each into a vector, a token. A transformer layer then does two kinds of work. Some work is done once per token: each token is multiplied by the same weight matrices, so this part grows in proportion to the number of tokens. The rest is done once per pair of tokens: every token compares itself with every other to decide what to attend to, so this part grows with the square of the number of tokens. Masking, central to this lecture, hides a fraction of the patches from the encoder during training.

### Patches and tokens

A ViT (Dosovitskiy et al. 2020) reshapes an image of $H \times W$ pixels into square patches of side $p$, flattens each patch and projects it linearly to a vector of width $d$, a token. The number of tokens is $N=HW/p^{2}$ (the paper writes the patch side as $P$), the resulting number of patches, which also serves as the effective input sequence length [Dosovitskiy et al. 2020, §3.1, ¶1]. Worked counts used below:

| Input                  | Patch               |                Tokens |
|:-----------------------|:--------------------|----------------------:|
| 224 × 224 image        | 16 × 16             |         14 × 14 = 196 |
| 224 × 224 image        | 14 × 14             |         16 × 16 = 256 |
| 1024 × 1024 document   | 16 × 16             |       64 × 64 = 4,096 |
| 16 frames of 224 × 224 | tubelet 2 × 16 × 16 |   8 × 14 × 14 = 1,568 |
| 16 frames of 256 × 256 | tubelet 2 × 16 × 16 |   8 × 16 × 16 = 2,048 |
| 64 frames of 384 × 384 | tubelet 2 × 16 × 16 | 32 × 24 × 24 = 18,432 |

For video, a tubelet of $t$ frames × $p$ × $p$ pixels becomes one token, so a clip of $T$ frames gives $(T/t)(H/p)(W/p)$ tokens; V-JEPA 2 patchifies the video as a sequence of tubelets of size $2\times 16\times 16$ [Assran et al. 2025, §2.1 (paragraph heading 2), ¶1]. Many ViTs prepend a learned \[CLS\] token whose output summarises the image; the counts in this lecture leave it out unless stated, which changes the costs below by less than 1% at 196 tokens or more, by about 1% at 98 and by 2–4% at the shortest sequences used (25 to 49 tokens).

A token carries no information about where its patch lay. A position embedding adds it: a learned vector per grid position (which must be interpolated when the grid changes size), separate embeddings for the $x$ and $y$ coordinates (NaViT, §6), or a rotation of queries and keys by the position (RoPE, extended to three axes in V-JEPA 2, §5). The position embedding is the part of a ViT that ties it to a grid size, which matters whenever training and test use different resolutions (§3).

### One transformer block

A block takes the $N \times d$ matrix of tokens $X$ and applies, after a normalisation:

1.  **Projections.** $Q = XW_Q$, $K = XW_K$, $V = XW_V$, each $N \times d$.
2.  **Scores.** $S = QK^\top/\sqrt{d_h}$ per head, an $N \times N$ matrix: one number for every pair of tokens. With $h$ heads, the queries and keys are split into $h$ slices of width $d_h = d/h$, the head width.
3.  **Softmax.** Each row of $S$ becomes weights that sum to one (softmax); call the resulting $N \times N$ matrix $A$.
4.  **Weighted sum.** $A V$, again $N \times d$, then an output projection $W_O$.
5.  **MLP.** Two linear layers, $d \to m \to d$ with $m = 4d$ in ViT-B, L and H, applied to each token separately (MLP).

Steps 1, 4 (the projection) and 5 multiply each token by the same matrices: their cost is proportional to $N$. Steps 2 and 4 (the weighted sum) involve every pair of tokens: their cost is proportional to $N^2$. Steps 1–4 together are self-attention. §1 counts both parts.

### FLOPs, MACs and the cost of training

Cost is counted in FLOPs, floating-point operations. Multiplying an $a \times b$ by a $b \times c$ matrix takes $abc$ multiply–accumulates (MACs), which this lecture counts as $2abc$ FLOPs, as do Kaplan et al., who note that the factor of two comes from the multiply-accumulate operation used in matrix multiplication [Kaplan et al. 2020, §2.1, ¶3]. Several papers quoted below (PatchDropout, AdaMerge, and ToMe in its appendix tables) report MACs under the name “GFLOPs”; the lecture says so where it quotes their numbers. A training step costs about three forward passes (the backward pass about twice the forward). Lecture 1 converts FLOPs into GPU-hours; FLOPs do not always predict wall-clock time, a point §1 and §8 return to.

### Masking and MAE

Several methods hide part of the input during training. The masking ratio $\rho$ is the fraction of patch tokens removed; the keep rate is $1 - \rho$; the remaining tokens are *visible*. A mask token, written \[M\], is a learned vector that can stand in for a removed patch.

The masked autoencoder (MAE) (He et al. 2021) is the reference point. Its encoder operates only on the visible subset of patches (without mask tokens), and our decoder is lightweight and reconstructs the input from the latent representation along with mask tokens [He et al. 2021, §1, ¶7]. With 75% of the patches masked, the encoder of a 224 × 224 ViT/16 processes 49 tokens instead of 196, and a small decoder processes all 196 positions. The learning objective, reconstructing the hidden pixels, belongs to Lecture 2; this lecture is about what the 49 tokens save.

## 1. Token count and the cost of a ViT layer

**In short.** Most of the work in a ViT layer is done once per token: every token passes through the same weight matrices. Only the attention scores and the weighted sum are done once per pair of tokens. For a 224 × 224 image with 196 tokens, the pairwise part is about 3% of the cost of ViT-L, so halving the tokens roughly halves the cost; it does not quarter it. The pairwise part catches up with the rest only for long sequences, around 6,000 tokens for ViT-L: high-resolution images and video. Figure 1 draws the two parts to scale; Figure 2 shows where the crossover lies; Figure 3 shows why many patches of an ordinary picture repeat their neighbours.

### FLOP count of one layer

Take one layer of an encoder with $L$ layers, with $N$ tokens of width $d$ and an MLP of hidden size $m$. Counting each multiply–add as two FLOPs, the forward pass costs:

- QKV projection: three $N \times d$ by $d \times d$ products, $3 \times 2Nd^2 = 6Nd^2$;
- output projection: $2Nd^2$;
- MLP: $N \times d$ by $d \times m$ and back, $2 \times 2Ndm = 4Ndm$;
- scores $QK^\top$: $N \times d$ by $d \times N$ (summed over heads), $2N^2d$;
- weighted sum $AV$: $N \times N$ by $N \times d$, $2N^2d$.

Softmax, the normalisation layers, the nonlinearity, the patch embedding and the head cost $O(Nd)$ or $O(hN^2)$ for $h$ heads and are left out. Adding up,

$$
C_{\text{layer}}(N) = \underbrace{8Nd^2 + 4Ndm}_{\text{once per token}} + \underbrace{4N^2d}_{\text{once per pair}} \;=\; 24Nd^2 + 4N^2d \quad (m = 4d).
$$

The share of the pairwise part is

$$
\frac{4N^2d}{C_{\text{layer}}(N)} = \frac{N}{N + 2d + m} = \frac{N}{N + 6d} \quad (m = 4d),
$$

so the two parts cost the same at $N = 6d$: 4,608 tokens for ViT-B ($d = 768$), 6,144 for ViT-L ($d = 1024$), 7,680 for ViT-H ($d = 1280$), and $2d + m = 8{,}960$ for V-JEPA 2’s ViT-g, whose MLP is 6144 wide at $d = 1408$. At patch size 16, 6,144 tokens are a grid of about 78 × 78 patches, an image of roughly 1,250 × 1,250 pixels.

The linear coefficient agrees with the standard count for language models: Kaplan et al. give the forward cost per token as $C_{\mathrm{forward}}=2N+2n_{{\rm layer}}n_{{\rm ctx}}d_{{\rm attn}}$ [Kaplan et al. 2020, Table 1 (§2)], where their $N$ is the parameter count, $12 d^2$ per layer with $m = 4d$, so $2N$ is $24d^2$ per token per layer, as above (Kaplan et al. 2020). Their attention term per token and layer, $2 n_{\text{ctx}} d$ (with context length $n_{\text{ctx}}$ and $d_{\text{attn}} = d$), is half of ours, $4Nd$. Their table gives it as a single “Attention: Mask” row and does not derive it; it fits either a count of the scores $QK^\top$ alone, without the weighted sum, or a causal language model, in which each token attends on average to half the context. A ViT’s tokens all attend to all, and both products are counted here.

### Worked numbers

All numbers here are ours, computed with the formula above (forward pass, whole encoder, \[CLS\] left out):

| Encoder and input | Tokens $N$ | Forward GFLOPs | Pairwise share |
|:---|---:|---:|---:|
| ViT-B/16, 224 × 224 | 196 | 34.7 (17.4 GMACs) | 4.1% |
| ViT-L/16, 224 × 224 | 196 | 122.2 | 3.1% |
| ViT-L/16, 50% of tokens kept | 98 | 60.1 (0.49×) | 1.6% |
| ViT-L/16, 25% of tokens kept | 49 | 29.8 (0.24×) | 0.8% |
| ViT-H/14, 224 × 224 | 256 | 332.9 | 3.2% |
| ViT-B/16, 1024 × 1024 document | 4,096 | 1,314 | 47% |
| ViT-g, 16 frames of 256 × 256 | 2,048 | 5,079 | 19% |
| ViT-g, 64 frames of 384 × 384 | 18,432 | 113,700 | 67% |

At 224 × 224, keeping half the tokens leaves 0.49 of the cost, a quarter leaves 0.24: the cost is nearly proportional to the token count. For the long video clip, two thirds of the cost is in the pairwise part, and a reduction in tokens pays back closer to its square. Figure 1 computes these numbers for any setting.

**Figure 1.** Forward cost of a ViT encoder as a function of its token count, drawn to scale. Left: the per-token work of one layer as a strip $N$ wide and $2d + m$ high (area $\propto 8Nd^2 + 4Ndm$; $6d$ high and $24Nd^2$ when $m = 4d$, teal) and the pairwise work as a square $N \times N$ (area $\propto 4N^2d$, ochre); both share one scale, so the areas compare the two terms. At the caption state, ViT-L/16 at 224 × 224 with all tokens kept, the square is a small corner next to a tall strip: 196 tokens, 122.2 GFLOPs forward, about 366.5 GFLOPs for a training step, pairwise share 3.1%. *Try:* move the image size to 1024 (4,096 tokens): the square is now 40% of the total for ViT-L. At the mechanism level, switch the encoder to ViT-B at 1024 (47%), or lower the keep rate to 0.25 at 224: the cost falls to 0.24×, almost exactly the keep rate. At the research level, switch to video and raise frames and resolution. Simplifications: patch embedding, normalisation, softmax and head left out; a training step taken as three forward passes; \[CLS\] left out.

### Checks against reported numbers

**PatchDropout’s table.** PatchDropout fine-tunes DeiT-B (a ViT-B/16 trained with the DeiT recipe, so with the same $d = 768$, 12 layers and $m = 3072$), and its table lists 17.58 “GFLOPs” at 224 × 224, and 449.98, 180.64 and 79.96 at 896 × 896 with keep rates 1, 0.50 and 0.25 [Liu et al. 2022a, Table 1 (§5)]. Its “GFLOPs” are MACs: our count for DeiT-B with the \[CLS\] token gives 17.45 GMACs at 224 × 224 (197 tokens) against 17.58 reported, and at 896 × 896 (3,137 tokens) 447.8, 178.6 and 78.0 GMACs at keep rates 1, 0.5 and 0.25 against 449.98, 180.64 and 79.96 reported. The small remainder is the parts our formula leaves out.

**FLIP’s FLOP ratios.** FLIP reports 0.52× and 0.28× FLOPs [Li et al. 2022, Table 1 (§3)] for masking 50% and 75% of a ViT-L/16’s image tokens (Li et al. 2022). Our encoder count gives 0.49× and 0.24×. Most of the difference is the text encoder, which is not masked: the text encoder costs merely 4.4% computation vs. the image encoder (without masking) [Li et al. 2022, §4.1 (paragraph heading 3), ¶3]. Adding it to both sides, $(0.492 + 0.044)/1.044 = 0.51$ and $(0.244 + 0.044)/1.044 = 0.28$.

### Savings at short and long sequences

At ordinary image sizes the cost falls nearly in proportion to the tokens kept; the quadratic term pays off only for long sequences. PatchDropout’s measurements show the same: the drop in computation is similar to the keep rate for small $N$, but gradually converges to a quadratic savings with increasing $N$ [Liu et al. 2022a, §3.2 (paragraph heading 2), ¶2]. NaViT makes the same point about width: as the transformer hidden dimension is scaled, the attention becomes an increasingly smaller proportion of the overall cost [Dehghani et al. 2023b, §2.3 (paragraph heading 1), ¶1], which in our formula is the $6d$ in the denominator of the share. Figure 2 plots the share for four widths.

**Figure 2.** Share of the pairwise attention products in the forward FLOPs of a layer, $N/(N + 2d + m)$, against the token count $N$ on a logarithmic axis, for ViT-B, ViT-L, ViT-H and ViT-g. Marked: 196 (224² image), 1,568 and 2,048 (16-frame clips), 4,096 (1024² document) and 18,432 (64-frame clip at 384²) tokens. The pairwise part is a few percent at 196 tokens for every width and passes one half only to the right of $N = 2d + m$ (6,144 for ViT-L, vertical tick). *Try:* hover a marker to read the share for each model. Simplification: forward FLOPs only; a fused attention kernel changes memory, not this count.

**Memory.** The activations a layer keeps for the backward pass grow with $N$; the $N \times N$ score matrix of each head adds a quadratic term unless a fused attention kernel computes the softmax tile by tile without storing it. Dropping tokens therefore cuts memory at least in proportion, which is why FLIP spends the saving on larger batches (§2).

**FLOPs and wall-clock time.** With dense kernels, FLOP savings become time savings: FLIP’s 0.52× FLOPs at 50% masking take 0.50× [Li et al. 2022, Table 1 (§3)] the training time (Li et al. 2022). At 75% masking the same table gives 0.28× FLOPs and 0.33× time [Li et al. 2022, Table 1 (§3)]: at short sequences the time saving already falls a little behind the FLOP saving. With irregular token sets, a FLOP saving may bring no time saving at all. In AFFMAE’s pretraining table at 512 × 512, ViT-MAE needs 274.5 GFLOPs at 76 images/s, GreenMIM 71.3 GFLOPs also at 76 images/s, and AFFMAE 58.7 GFLOPs at 151 images/s [Smerkous et al. 2026, Table 3 (§4)]: 3.8× fewer FLOPs buy no speed for GreenMIM (a hierarchical masked-pretraining method), 4.7× fewer buy 2× for AFFMAE (§8).

### Redundancy between neighbouring patches

MAE explains why so many tokens can be removed: images, on the contrary, are natural signals with heavy spatial redundancy—e.g., a missing patch can be recovered from neighboring patches [He et al. 2021, §1, ¶5]. PatchDropout projects the patches of a mammogram with UMAP: the patches are clustered into 2 distinct groups: the air and the breast regions [Liu et al. 2022a, Figure 2 (§3)]. Darcet et al. measure the cosine similarity between high-norm tokens and their 4 neighbors right after the patch embedding layer [Darcet et al. 2023, §2.1 (paragraph heading 3), ¶1] and find that high-norm tokens appear on patches that are very similar to their neighbors [Darcet et al. 2023, §2.1 (paragraph heading 3), ¶1]. A quantitative claim that neighbouring patch embeddings of smooth backgrounds exceed a cosine similarity of 0.95 in early layers circulates in summaries of token merging; no paper read for this lecture measures it. Figure 3 shows the idea in pixel space on the running picture.

**Figure 3.** The running picture (left) cut into its 14 × 14 grid of 16-pixel patches, and (right) the mean cosine similarity of each patch to its four neighbours, computed on the pixels after subtracting the picture’s mean colour, shaded by dissimilarity (one minus the similarity): patches like their neighbours fade into the page, the others stand out. Sky and ground patches are close to their neighbours (means 0.94 and 0.95); the patches on the horizon (about 0.48) and those of the small object (about 0.29) are not. *Try:* hover a patch to read its similarity; click “show object” to outline the object’s four patches. This is pixel similarity on a synthetic picture, not the similarity of learned embeddings, which the papers read here do not measure layer by layer.

#### The constants in PatchDropout’s formula (research level)

PatchDropout writes the cost of $L$ blocks as $2LN^{2}d+4LNd^{2}$ [Liu et al. 2022a, §3.2 (paragraph heading 1), ¶1]. In MACs, our count per layer is $12Nd^2 + 2N^2d$ with $m = 4d$: the quadratic coefficient agrees, the linear one is three times larger. With the paper’s constants the two terms would be equal at $N = 2d$ (1,536 tokens for DeiT-B) instead of $6d$ (4,608). The paper’s table of measured “GFLOPs”, which our count reproduces within 2.5%, follows the larger coefficient. By our count, the quadratic regime of a ViT-B therefore starts only beyond about 4,600 tokens.

## 2. Random token dropping during training

**In short.** If neighbouring patches repeat each other, a random subset of them keeps most of what the image shows, at a fraction of the cost. MAE and FLIP give the encoder only 25–50% of the patches during pretraining; PatchDropout does the same during supervised fine-tuning. The saving is spent on larger batches, more images per hour, larger images or larger models. At 50% the methods lose little or nothing, and FLIP gains slightly when the saving is spent on a doubled batch; random dropping also acts as a regulariser. A small object can lose all its patches in one draw, but different draws keep different patches, and Figure 4 lets you count how often that happens.

### Mechanism

Random dropping needs no special kernels. MAE’s implementation is the reference: after embedding every patch, we randomly shuffle the list of tokens and remove the last portion of the list, based on the masking ratio. This process produces a small subset of tokens for the encoder and is equivalent to sampling patches without replacement [He et al. 2021, §3 (paragraph heading 5), ¶1]. The encoder is an ordinary ViT applied to a shorter sequence. With masking ratio $\rho$, every method in this section processes

$$
N_{\text{enc}} = (1 - \rho)\,N
$$

tokens per image in the encoder, and its forward cost per image is $L\,C_{\text{layer}}(N_{\text{enc}})$ from §1. For the running example, $\rho = 0.5$ gives 98 tokens and 0.49× the encoder cost; $\rho = 0.75$ gives 49 tokens and 0.24×.

What the saving buys depends on the paper. FLIP doubles the batch with each halving of the tokens, so as to roughly maintain the memory footprint [Li et al. 2022, §4.1 (paragraph heading 1), ¶1] (16k images per batch at 0%, 32k at 50%, 64k at 75%), and so sees more images per hour (Li et al. 2022). PatchDropout spends it on larger images or deeper models at an equal budget (Liu et al. 2022a).

### Methods

Each method below is described by the tokens its encoder processes, $N_{\text{enc}} = (1-\rho)N$, the setting, and the reported effect.

**MAE** (He et al. 2021). $N_{\text{enc}} = 0.25 \times 196 = 49$ for ViT/16 at 224, self-supervised reconstruction on ImageNet-1K; the ratio of 75% is good for both linear probing and fine-tuning [He et al. 2021, §4.1 (paragraph heading 1), ¶1]. For a ViT-L/16 with an eight-block decoder, keeping the mask tokens out of the encoder reduces the overall training FLOPs by 3.3×. This leads to a 2.8× wall-clock speedup in our implementation [He et al. 2021, §4.1 (paragraph heading 3), ¶3], and 3.5–4.1× [He et al. 2021, §4.1 (paragraph heading 3), ¶3] for a one-block decoder, a ViT-H encoder or both. These speedups are measured against an MAE whose encoder processes all patch positions with mask tokens (196 for a ViT/16 at 224 × 224, 256 for the ViT-H/14), not against a model trained without masking: the speedup is relative to the entry whose encoder has mask tokens [He et al. 2021, Table 2 (§4)]. That reference entry has an eight-block decoder, so the one-block figures (3.7× for ViT-L [He et al. 2021, Table 2 (§4)], 4.1× for ViT-H [He et al. 2021, Table 2 (§4)]) include the smaller decoder, and the ViT-H reference time is estimated by training ten epochs [He et al. 2021, Table 2 (§4)].

**FLIP** (Li et al. 2022). $N_{\text{enc}} = 98$ or 49 for the ViT-L/16 image encoder of a CLIP model; we randomly mask out a large portion (e.g., 50% or 75%) of patches; the ViT encoder is only applied to the visible patches [Li et al. 2022, §3 (paragraph heading 1), ¶1], and, unlike MAE, we do not use a reconstruction loss [Li et al. 2022, §3 (paragraph heading 3), ¶2]. The setting is contrastive image–text pretraining: the image encoder is ViT-L/16, and the text encoder has a smaller size, trained on LAION-400M [Li et al. 2022, §4.1, ¶1] (LAION-400M is a public collection of web image–caption pairs), evaluated by zero-shot accuracy on ImageNet-1K. In the 6.4-epoch ablation (Table 1 of the paper; (Li et al. 2022)):

| Mask | Batch | FLOPs | Time  | Zero-shot top-1                     |
|:-----|:------|:------|:------|:------------------------------------|
| 0%   | 16k   | 1.00× | 1.00× | 68.6 [Li et al. 2022, Table 1 (§3)] |
| 50%  | 32k   | 0.52× | 0.50× | 69.6 [Li et al. 2022, Table 1 (§3)] |
| 75%  | 64k   | 0.28× | 0.33× | 68.2 [Li et al. 2022, Table 1 (§3)] |

Over a longer schedule (Li et al. 2022), with the same 32-epoch schedule, our method is ~1% more accurate than the CLIP counterpart and 2× faster (masking 50%) [Li et al. 2022, §4.1 (paragraph heading 7), ¶2]. The headline speedup compares time to similar accuracy across schedules: as the CLIP baseline takes ~2,500 TPU-days training, a speedup of 3.7× can save ~1,800 TPU-days [Li et al. 2022, Figure 1 (§1)]; the text states the same more cautiously, FLIP trains \>3× faster in wall-clock time for reaching similar accuracy [Li et al. 2022, §1, ¶4]. In linear probing on ImageNet-1K (ViT-L/16, 32 epochs on LAION-400M; the FLIP models of its main results use a 64k batch, 50% masking ratio, and unmasked tuning [Li et al. 2022, §4.2 (paragraph heading 1), ¶3], and the 64k entry requires 2× memory [Li et al. 2022, §4.1 (paragraph heading 2), ¶3] relative to the other entries of the ablation), FLIP has 83.6% accuracy, 1.0% higher than our CLIP counterpart [Li et al. 2022, §4.2 (paragraph heading 2), ¶1]. Masking the text as well saves little, because the text encoder is only 4.4% of the compute (§1).

**PatchDropout** (Liu et al. 2022a). $N_{\text{enc}} = (1-\rho)N$ with keep rates from 0.05 to 1, applied during supervised fine-tuning, not pretraining: all models are initialized from ImageNet-21k pre-trained weights and subsequently fine-tuned on the target task [Liu et al. 2022a, Appendix 2, ¶1]. Uniformly sample a subset of them and use them to train the model. (Right) At test time, all patches are retained [Liu et al. 2022a, Figure 3 (§3)]. At 224 × 224 with half the tokens, the performance drop is contained to only 0.17% on ImageNet, 0.07% on CIFAR100 and 0.38% on Places365 [Liu et al. 2022a, §5 (paragraph heading 1), ¶2]. On CSAW, a mammography dataset at 896 × 896 (3,136 patches), keeping 25% of the patches gave 79.96 against 449.98 GFLOPs (MACs) with AUC 66.63% against 66.47% [Liu et al. 2022a, Table 1 (§5)], a 5.6× saving with no loss in AUC; the abstract rounds this to a $5\times$ savings in computation and memory [Liu et al. 2022a, abstract]. Spent on resolution, the saving helps a great deal: comparing ImageNet for images of size $128\times 128$ with keep rate of 0.25 with the $64\times 64$ images with all tokens retained … results in a nearly $10\%$ absolute increase in accuracy for similar cost [Liu et al. 2022a, S5.SS0.SSS0.Px2.SPx1.p2].

**LeVJEPA** (Kuhn et al. 2026). $N_{\text{enc}} = 0.05N$ in every view of a video joint-embedding method (Lecture 2). Its encoder embeds each frame separately, giving $3{,}136$ tokens for a $224^{2}$ global view, $576$ for a $96^{2}$ local view [Kuhn et al. 2026, §3.2, ¶1]; with $95\%$ of the patch tokens dropped uniformly at random [Kuhn et al. 2026, Figure 1], about 157 and 29 tokens remain (our arithmetic; the paper gives approximately $29$ processed tokens [Kuhn et al. 2026, §4.2, ¶1] per local view). Dropping reduces the cost of each forward pass by up to a factor of $(1-\rho)^{-1}$ in the feed-forward layers [Kuhn et al. 2026, §4.1, ¶1], 20× at $\rho = 0.95$. Dropping the same positions in every frame instead is worse in this objective: tube dropping reduces accuracy substantially, from $50.7\%$ to $39.6\%$ on ImageNet [Kuhn et al. 2026, §4.1, ¶3], and the same ordering holds on Something-Something-v2 (28.8% against 26.4%) [Kuhn et al. 2026, §4.1, ¶3], a smaller gap, though measured in a different training configuration from the ImageNet numbers. The gain from aggressive dropping is measured on ImageNet; on the motion benchmark Something-Something-v2, accuracy declines for dropping ratios beyond $0.3$, in contrast to the monotonic improvement observed on ImageNet [Kuhn et al. 2026, §4.1, ¶2], and a longer schedule recovers it.

**OpenVision 2** (Liu et al. 2026). Here the dropping happens after the encoder: roughly two-thirds of the visual tokens are randomly masked before they are fed to the text decoder [Liu et al. 2026, ¶21 of the extracted text]. This cuts the cost of the captioning decoder; the encoder still processes all $N$ tokens, so $N_{\text{enc}} = N$. OpenVision 2 reduces the encoder’s tokens separately, through the low-resolution curriculum of CLIPA (§4); in its ablation, the training time reduces from 217h (CapPa baseline) to 190h with masked tokens only, to 67h with CLIPA optimization only, and further to 55h when both strategies are combined [Liu et al. 2026, ¶46 of the extracted text] (ViT-L/14 at 224).

### Dropping as regularisation

Removing tokens also changes what is learned. PatchDropout, sampling a keep rate between 0.5 and 1 at every step, reports that it provides regularization in the sense that generalization is improved across all the datasets [Liu et al. 2022a, §5 (paragraph heading 3), ¶2]. In FLIP, at the same batch size of 16k, the 50% masking entry reaches 68.5% against the baseline’s 68.6%, and the authors suggest that the regularization introduced by masking can reduce overfitting [Li et al. 2022, §4.1 (paragraph heading 2), ¶2]. LeVJEPA reads dropping the same way: it simultaneously acts as a stochastic augmentation [Kuhn et al. 2026, §4.1, ¶1]. These are three different settings (supervised fine-tuning, contrastive pretraining, a video joint-embedding objective), and only FLIP’s comparison holds the batch fixed.

### Small objects under random dropping

A random subset keeps most of a large uniform region but can miss a small object entirely. On the running picture the object covers 4 of the 196 patches. If each patch were dropped independently with probability $\rho$, the object would lose all four with probability $\rho^4$: $0.75^4 \approx 0.32$ at $\rho = 0.75$ (keep rate 0.25) and $0.95^4 \approx 0.81$ at $\rho = 0.95$ (keep rate 0.05). Sampling exactly 49 of 196 without replacement, as MAE does, gives 0.31 (our arithmetic). In roughly one draw in three at MAE’s ratio, then, the encoder sees no part of the object in that step. Over many epochs every patch is seen many times, so this does not show that random dropping erases small details from what the model learns, and PatchDropout found the opposite in its setting: by simply sampling uniformly, the information needed for accurate classification is retained [Liu et al. 2022a, Figure 2 (§3)]. §8 returns to dense and high-resolution targets, where the question is open.

**Figure 4.** The running picture under random token dropping. Kept patches are shown; dropped ones are greyed out (magenta outline). The readout gives the tokens kept and the encoder’s forward cost from §1 for a ViT-L/16. At the caption state, keep rate 0.25: 49 of 196 tokens, 29.8 GFLOPs (0.24× the full image). *Try:* before pressing “draw 20 masks”, guess how many of 20 draws drop all four patches of the object (outlined in ochre); the independent-patch estimate is about 6 of 20 at keep rate 0.25, the figure counts actual draws. At the mechanism level, switch to block or contiguous masking: the same number of tokens, but whole regions disappear together. Over 1,000 draws at keep rate 0.25 the object loses all its patches in 31% of random masks, 83% of block masks and 60% of contiguous masks; contiguous masks also keep it whole in 14% of draws, random and block masks in under 1%. Simplification: masks act on the 14 × 14 grid of a synthetic picture; the contiguous mode uses smooth value noise as a stand-in for Perlin noise (smooth, spatially correlated random noise, used by AFFMAE in §8).

## 3. The train–test gap of masking

**In short.** A model trained on a quarter of each image is tested on whole images. The test sequence is four times longer, each token attends to a different mix of neighbours, and, if mask tokens were used, the test images contain none of them. This is a distribution shift between training and test. The papers handle it in a few ways: keep mask tokens out of the encoder so that it only ever sees real patches (MAE); evaluate on whole images anyway, which works well (FLIP); add a short phase of training on whole images (FLIP’s unmasked tuning); vary the drop rate so that some images are seen whole (NaViT); and, when the resolution changes, finish training at the test resolution (CLIPA-v2, V-JEPA 2). Figure 5 collects the numbers.

### Kinds of gap and their remedies

**Mask tokens in the encoder (MAE).** If the encoder receives a mask token for every hidden patch, its training inputs are three quarters \[M\] and its test inputs none. MAE measured this: if the encoder uses mask tokens, it performs worse: its accuracy drops by 14% in linear probing. In this case, there is a gap between pre-training and deploying [He et al. 2021, §4.1 (paragraph heading 3), ¶2]. In its ablation table, the encoder with \[M\] reaches 84.2 fine-tuned and 59.6 linear-probe accuracy at 3.3× the FLOPs, against 84.9 and 73.5 without [He et al. 2021, Table 1 (§4)]. The remedy is to drop masked tokens instead of replacing them: by removing the mask token from the encoder, we constrain the encoder to always see real patches and thus improve accuracy [He et al. 2021, §4.1 (paragraph heading 3), ¶2]. Fine-tuning closes most of the gap (84.2 against 84.9); a frozen encoder does not. MixMAE reaches the same conclusion for hierarchical encoders, where the \[MASK\] symbol greatly slows down the training and causes pretraining-finetuning inconsistency [Liu et al. 2022b, abstract] (§8).

**Missing tokens at test time (FLIP).** FLIP’s encoder never sees a whole image during pretraining, yet simply ignoring this shift works surprisingly well, even under the zero-shot setting where no training is ever done on full images [Li et al. 2022, §4.1 (paragraph heading 4), ¶1]. Evaluating with the same masking as in training is worse, and an ensemble over complementary masked views does not catch up: masked inference gives 66.4 and 60.9, the ensemble 68.1 and 65.1, whole images 69.6 and 68.2 [Li et al. 2022, Table 1 (§3)] at 50% and 75% masking. A short phase of training on whole images helps further: unmasked tuning for extra 0.32 epoch on the pre-training dataset … increases accuracy by 1.3% at the high masking ratio of 75% [Li et al. 2022, §4.1 (paragraph heading 5), ¶1], from 69.6 to 70.1 at 50% and from 68.2 to 69.5 at 75% [Li et al. 2022, Table 1 (§3)].

**A constant drop rate (NaViT).** When every image loses the same fraction, no training image is ever seen whole. Packing (§6) lets the rate vary per image: packing enables continuous token dropping, whereby the token dropping rate can be varied per-image [Dehghani et al. 2023b, §2.2 (paragraph heading 1), ¶1], so that training keeps the speed of dropping while still seeing some complete images [Dehghani et al. 2023b, §2.2 (paragraph heading 1), ¶1]. Variable drop rates sampled from a Beta distribution [Dehghani et al. 2023b, §3.3 (paragraph heading 1), ¶2] (Beta distribution) improved over a constant rate, and a rate that falls during training improved further: further improvements are possible by reducing the token dropping rate during JFT pretraining of NaViT-B/16 [Dehghani et al. 2023b, §3.3 (paragraph heading 2), ¶1].

**Robustness to missing patches (PatchDropout).** The gap can also be read the other way: a model trained with dropping tolerates missing patches at test time. Models that have been trained with PatchDropout exhibit increased robustness against information removal [Liu et al. 2022a, §5 (paragraph heading 3), ¶3].

**Merged tokens (ToMe).** Token merging (§7) changes the softmax because one token can stand for several patches; ToMe corrects this with proportional attention. Surprisingly, proportional attention is necessary for supervised models (e.g., AugReg, SWAG, DeiT), but not for MAE models … this is likely because MAE already removes tokens during pretraining [Bolya et al. 2022, §4.1 (paragraph heading 3), ¶1]. A model fine-tuned with merging and evaluated without it loses nothing: a ViT-L fine-tuned without merging reaches 85.7%; the model fine-tuned with $r=5$ and re-evaluated with $r=0$ reaches 85.8% [Bolya et al. 2022, §4.2 (paragraph heading 3), ¶1].

**Resolution change (CLIPA-v2, V-JEPA 2, NaViT).** Training at low resolution (§4, §5) changes the grid as well as the token count. The papers finish at the target resolution: CLIPA-v2 fine-tunes at 224 and then 336 pixels, V-JEPA 2 cools down at 384. The position embedding must carry over to the larger grid; V-JEPA 2 uses a 3D extension of traditional 1D-RoPE [Assran et al. 2025, §2.1 (paragraph heading 2), ¶1], and NaViT found that factorized embeddings extrapolate better than learned 2D ones, which in particular struggle to generalize to higher resolution [Dehghani et al. 2023b, §3.4, ¶2]. A related, older observation is FixRes: existing augmentations induce a significant discrepancy between the size of the objects seen by the classifier at train and test time: in fact, a lower train resolution improves the classification at test time [Touvron et al. 2019, abstract], which V-JEPA 2 cites for its progressive schedule.

**Figure 5.** The train–test gap in two papers (each panel has its own axis). Left (FLIP, ViT-L/16, zero-shot ImageNet-1K top-1, 6.4-epoch ablation): for 50% and 75% masking, evaluation with masks (66.4, 60.9), an ensemble of complementary masked views (68.1, 65.1), whole images (69.6, 68.2) and whole images after 0.32 epoch of unmasked tuning (70.1, 69.5); the dashed line is the unmasked CLIP baseline (68.6). Right (MAE, ViT-L/16, ImageNet-1K): linear probing and fine-tuning with and without mask tokens in the encoder (59.6 against 73.5; 84.2 against 84.9). Every bar is a number from the papers. Notice that ignoring the gap already beats masked evaluation, and that at 75% a short unmasked phase adds 1.3 points, above the unmasked baseline (69.5 against 68.6). *Try:* switch the left panel to show the difference from the baseline. Simplification: numbers from two papers with different objectives; compare within a panel, not across.

## 4. Lower resolution and the inverse scaling law

**In short.** A smaller image is a shorter sequence. CLIPA trains a CLIP model on images of 70 × 70 or 84 × 84 pixels, which a ViT-H/14 cuts into only 25 or 36 tokens, 10.5 or 7.3 times cheaper per image than at 224 × 224, and then fine-tunes briefly at full resolution. This works because of what CLIPA calls an inverse scaling law: the larger the model, the less it loses when given fewer tokens. CLIPA-v2’s cheapest H/14 model reaches 81.1% zero-shot ImageNet accuracy for an estimated \$9,324 of cloud compute, and its best 81.8% for \$13,613. The often-quoted “39× cheaper” compares it with a different, larger model trained on other data, not with the same model at full resolution. Against the same H/14 model trained by OpenCLIP on the same data, the paper reports 1.1 points more accuracy at about 18 times lower estimated cost, with fewer samples seen. Figure 6 shows the law and the per-image saving.

### Mechanism

The token count falls with the square of the image side. For a ViT-H/14, 224 × 224 gives 256 tokens, 84 × 84 gives $6 \times 6 = 36$, and 70 × 70 gives $5 \times 5 = 25$. The CLIPA-v2 paper first scales up CLIPA-v1, and there the H/14 model is pretrained with 36 image tokens ($84\times 84$) and 8 text tokens, and fine-tuned with 256 ($224\times 224$) image tokens and 32 text tokens [Li et al. 2023a, Table 1 (§1)]. CLIPA-v2 itself keeps the low-resolution pretraining (84 × 84 or 70 × 70 in the table below), but its fine-tuning drops tokens: for the first 512 million samples, we finetune the model using a $224\times 224$ input size with a masking ratio of 30%; subsequently, for the remaining 128 million samples, we adopt a larger $336\times 336$ input size with a masking ratio of 40% [Li et al. 2023a, §3 (paragraph heading 3), ¶3].

Per image, the forward cost of the ViT-H/14 image encoder is (ours, §1 formula):

$$
\frac{L\,C_{\text{layer}}(256)}{L\,C_{\text{layer}}(25)} = \frac{332.9\ \text{GFLOPs}}{31.6\ \text{GFLOPs}} = 10.5, \qquad \frac{332.9}{45.5} = 7.3 \ \ (36 \text{ tokens}).
$$

At 25 tokens the pairwise term is negligible, so the ratio is close to the token ratio $256/25 = 10.2$.

### The inverse scaling law

The law, from CLIPA (Li et al. 2023b) and restated in CLIPA-v2, is that the larger the image/text encoders used, the shorter the sequence length of image/text tokens that can be applied in training [Li et al. 2023a, abstract]. CLIPA-v2 checks it in the fine-tuning stage, where token reduction is random masking: retaining 50% of the input tokens merely results in a performance drop of 0.4% for the H/14 model, compared to much higher drops of 0.8% for L/16, 1.1% for B/16, and 1.8% for S/16 [Li et al. 2023a, §3 (paragraph heading 1), ¶1]. The inverse-scaling ablation uses four sizes: we choose four different scales of models: S/16, B/16, L/16, and H/14 [Li et al. 2023a, §3 (paragraph heading 1), ¶1]. CLIPA (v1) extended the recipe to a G/14 that reaches 83.0% … with ~33× less computation compared with previous OpenCLIP-G/14 model [Li et al. 2023b, §6 (paragraph heading 1), ¶2], the figure OpenVision 2 cites when it describes the two-stage curriculum that OpenVision adopts [Liu et al. 2026, ¶14 of the extracted text].

How the tokens are removed in fine-tuning matters little until the ratio is high (Li et al. 2023a). In CLIPA-v2’s comparison on LAION-2B with H/14, random masking at 75% gives 76.2, block masking 74.3 and grid masking 76.2 [Li et al. 2023a, Table 3 (§1)]. CLIPA describes the two alternatives as grid masking, which preserves one patch in each $2\times 2$ grid window, and block masking, which removes large blocks from the input [Li et al. 2023b, §3.2, ¶2].

**Figure 6.** The inverse scaling law and what it buys. Left: drop in zero-shot ImageNet accuracy when fine-tuning with 50% of the image tokens, against model size (S/16 1.8, B/16 1.1, L/16 0.8, H/14 0.4 points; CLIPA-v2). The larger the model, the smaller the loss. Right: per-image forward cost of the ViT-H/14 image encoder at 25, 36 and 256 tokens (31.6, 45.5 and 332.9 GFLOPs, ours); the readout gives the saving relative to 256 tokens (10.5× and 7.3×). *Try:* compare the right panel with the token counts: 25 and 36 tokens are 10.2 and 7.1 times fewer than 256 and cost 10.5 and 7.3 times less, slightly more than in proportion, because the pairwise term shrinks with the square of the token count. Simplification: the left panel’s points come from one fine-tuning experiment per model; the right panel counts image-encoder FLOPs only, not the text encoder or the loss.

### CLIPA-v2’s reported costs

CLIPA-v2 trains on two public collections of web image–text pairs, LAION-2B and DataComp-1B (filtered from a web crawl), and reports cost as estimated cloud dollars: Our CLIPA-v2’s GPU hour is estimated using an 8-A100 80GB GPU machine on Google Cloud [Li et al. 2023a, Table 4 (§2)], priced at \$1.575 per A100-hour for its own rows and the OpenCLIP G/14 row (the OpenCLIP H/14 row implies about \$1.14 per hour) (Li et al. 2023a). The rows of its comparison table that matter here (from (Li et al. 2023a)):

| Model | Data | Samples seen | A100-hours | Cost | Zero-shot ImageNet-1K top-1 |
|:---|:---|:---|---:|---:|---:|
| CLIPA-v2 H/14 | DataComp-1B | 12.8B at 70² + 512M at 224² | 5,920 [Li et al. 2023a, Table 4 (§2)] | \$9,324 | 81.1 |
| CLIPA-v2 H/14 | DataComp-1B | 12.8B at 84² + 512M at 224² | 7,776 [Li et al. 2023a, Table 4 (§2)] | \$12,247 | 81.5 |
| … + 336² stage |  | \+ 128M at 336² | +864 [Li et al. 2023a, Table 4 (§2)] | +\$1,366 | 81.8 |
| OpenCLIP G/14 | LAION-2B | 32.0B + 6.7B at 224² | 232,448 [Li et al. 2023a, Table 4 (§2)] | \$366,105 | 80.1 |
| CLIPA-v2 H/14 | LAION-2B | 12.8B at 84² + 512M at 224² + 128M at 336² | 8,640 [Li et al. 2023a, Table 4 (§2)] | \$13,613 | 79.1 |
| OpenCLIP H/14 | LAION-2B | 32.0B at 224² | 216,712 [Li et al. 2023a, Table 4 (§2)] | \$247,864 | 78.0 |

In CLIPA-v2 (Li et al. 2023a), the 81.8% model therefore cost \$12,247 + \$1,366 = \$13,613 (8,640 A100-hours). The abstract’s comparison is with the OpenCLIP G/14 row: surpassing the prior best CLIP model (from OpenCLIP, 80.1%) by 1.0% and meanwhile reducing the computational cost by ~39× [Li et al. 2023a, abstract]; $366{,}105 / 9{,}324 = 39.3$, and so is the ratio of A100-hours. That baseline is a larger model (G/14 against H/14), trained on other data, with 2.9 times as many samples seen, and it was itself trained with token dropping: \* denotes this model is trained with FLIP at a masking ratio of 50% [Li et al. 2023a, Table 4 (§2)]. The 39× is thus a ratio of total training cost between two recipes, not the saving from fewer tokens per image, which for the same model is the 7–10× of the mechanism above. A separate statement, that a CLIPA H/14 readily outperforms its counterpart in FLIP by 0.3% while requiring only $1/3$ of the training budget [Li et al. 2023a, §3 (paragraph heading 2), ¶2], refers to the earlier CLIPA H/14 on LAION-2B (77.9%), not to the 81.1% model.

The closest controlled comparison in the paper is in the last two rows: the same H/14 architecture on the same LAION-2B data. There, our CLIPA-v2 H/14 model outperforms OpenCLIP’s version by 1.1% (79.1% vs. 78.0%) [Li et al. 2023a, §3 (paragraph heading 4), ¶1], at $247{,}864 / 13{,}613 = 18.2$ times lower estimated cost, the paper’s “~18×”. In A100-hours the ratio is $216{,}712 / 8{,}640 = 25.1$; the two rows are priced at different rates per hour. CLIPA-v2 also sees $32.0 / 13.44 = 2.4$ times fewer samples. This is still a comparison of two whole recipes (number of samples, resolution schedule, masking in fine-tuning), not of the per-image saving alone, but it holds the model and the data fixed, which the 39× does not.

**Comparability.** The inverse scaling law is shown for CLIP training, with a text encoder whose tokens are also cut (32 to 8). Whether it holds for self-supervised objectives without text is not tested in these papers (§11).

## 5. Progressive resolution in video pretraining

**In short.** V-JEPA 2 spends most of its training steps on short, low-resolution clips (16 frames of 256 × 256 pixels, 2,048 tokens) and only the last 12,000 steps on long, high-resolution ones (64 frames of 384 × 384, 18,432 tokens). A long clip has 9 times the tokens but costs about 22 times as much, because at that length the pairwise attention term dominates. Doing only the last 5% of steps at full size therefore saves about 11× in encoder FLOPs by our count; the paper reports 8.4× in GPU time against a projected full-resolution run, which was not trained. Figure 7 draws the schedule and its cost.

### Mechanism

V-JEPA 2 trains an encoder and a predictor, which predicts the representation of masked video parts [Assran et al. 2025, §2.1 (paragraph heading 1), ¶1] from a clip with dropped patches; the targets come from a target encoder, a copy of the encoder kept as an EMA teacher. The counts below are for the encoder alone. V-JEPA 2’s ViT-g encoder (Assran et al. 2025) has width 1408, 40 layers and an MLP of 6144: ViT-g \| 1B \| 1408 \| 40 \| 22 \| 6144 [Assran et al. 2025, Table 12 (Appendix 1)]. The schedule in the text: Our training process begins with a warmup phase where we train on 16-frame, $256\times 256$ -resolution videos with linear learning rate warmup over 12K iterations, followed by a main training phase with a constant learning rate for 228K iterations. Then, during the cooldown phase, we increase video duration and resolution while linearly decaying the learning rate over 12K iterations [Assran et al. 2025, §2.4 (paragraph heading 3), ¶1]. The batch is 3,072 [Assran et al. 2025, Table 9 (Appendix 1)] clips in both phases, so the cost per step scales with the cost per clip. The cooldown is the only phase at the target size; the 3D-RoPE position code carries the model from the 8 × 16 × 16 token grid to 32 × 24 × 24.

With tubelets of 2 × 16 × 16, a 16-frame 256² clip has $8 \times 16 \times 16 = 2{,}048$ tokens and a 64-frame 384² clip $32 \times 24 \times 24 = 18{,}432$, 9 times as many. By the §1 formula (ours, encoder forward):

$$
\frac{L\,C_{\text{layer}}(18{,}432)}{L\,C_{\text{layer}}(2{,}048)} = \frac{113.7\ \text{TFLOPs}}{5.08\ \text{TFLOPs}} = 22.4,
$$

because the pairwise share rises from 19% to 67% ($N/(N + 8{,}960)$). Over the whole schedule, 240K low-resolution and 12K full-resolution steps against 252K full-resolution steps,

$$
\frac{252\text{K} \times 113.7}{240\text{K} \times 5.08 + 12\text{K} \times 113.7} = \frac{28{,}650}{1{,}219 + 1{,}364} \approx 11.1 .
$$

### Reported savings and results

The paper (Assran et al. 2025) reports a smaller saving, measured differently: we achieve an $8.4\times$ reduction in GPU time for a model that can ingest 64-frame, $384\times 384$ resolution inputs, compared to directly training such a model from scratch at full resolution throughout all phases of training [Assran et al. 2025, §2.4 (paragraph heading 3), ¶1]. The full-resolution run was not trained; it is the projected time for full-resolution training [Assran et al. 2025, Figure 5 (§2)], and the same caption says progressive training provides up to 8× speedup [Assran et al. 2025, Figure 5 (§2)]. By the paper’s projection, training our ViT-g model on $64\times 384\times 384$ inputs would require roughly $60$ GPU-years [Assran et al. 2025, §2.4 (paragraph heading 3), ¶1], on A100 GPUs according to the figure caption.

Our 11× and the paper’s 8.4× differ for reasons we can name but not quantify: the paper measures GPU time of the whole training step, which includes the predictor, the target encoder’s forward pass and the work outside matrix products, and our count includes none of them; masking in V-JEPA’s objective shortens the context encoder’s sequence, which reduces the pairwise term and with it the advantage of the short clips; and measured time is not proportional to FLOPs (§1).

The iteration counts are given two ways in V-JEPA 2 (Assran et al. 2025). The text gives 12K + 228K = 240K steps at low resolution followed by 12K at full; the caption of the paper’s Fig. 5 gives 252K iterations at 16 frames / $256\times 256$ resolution, followed by 12K cooldown iterations [Assran et al. 2025, Figure 5 (§2)]. Read the caption’s way, 252K + 12K steps against 264K at full size, our ratio becomes 11.4 instead of 11.1; the difference does not matter for the argument.

What the cooldown buys (Assran et al. 2025): on ImageNet-1K (IN-1K) with the ViT-g, the cooldown at 64 frames of 256² raises accuracy from 83.8 without cooldown to 84.6 [Assran et al. 2025, Table 14 (Appendix 1)], and raising the cooldown crop adds half a point: IN-1K … goes from 84.6 at a 256 crop to 85.1 at a 384 crop [Assran et al. 2025, Appendix 1.1, ¶3], and the higher-resolution, longer-duration V-JEPA 2 ViT-g384 shows further improvement across all tasks, reaching $88.2$ average performance [Assran et al. 2025, §5 (paragraph heading 3), ¶1] over six tasks, against 87.5 [Assran et al. 2025, Table 4 (§5)] for the ViT-g cooled down at 256² (the 384 model is also evaluated at 384², at 512 × 512 for ImageNet [Assran et al. 2025, Appendix 3.1 (paragraph heading 2), ¶1] according to the appendix (Table 4 says 384² for all six tasks), and, on Something-Something v2, with 64-frame clips). The abstract reports 77.3 top-1 accuracy on Something-Something v2 … (39.7 recall-at-5 on Epic-Kitchens-100) [Assran et al. 2025, abstract]. None of these is compared with a model trained at full resolution throughout, since that model was not trained.

The 60 GPU-years divided by 8.4 is 7.1 A100-years (about 62,600 GPU-hours), an estimate that circulates in secondary sources; one summary gives 7 GPU-years instead of 60 [V-JEPA 2: Self-Supervised Video Models Enable Understanding,, ¶91 of the extracted text]. It is arithmetic on the paper’s numbers, not a measured cost; Lecture 1 discusses the conversion. How progressive resolution combines with the other levers is the subject of Lecture 6.

**Figure 7.** Progressive resolution for V-JEPA 2’s ViT-g as the forward cost per clip (TFLOPs, from §1) against training iteration. Slate: 240K iterations at 2,048 tokens; ochre: the cooldown at 18,432 tokens; dashed outline: a run at full size throughout. The area under each curve is the encoder compute of the schedule. At the caption state (the paper’s schedule: 12K cooldown iterations at 64 frames of 384²), a long clip costs 22.4× a short one and the schedule as a whole 11.1× less than full size throughout (ours, encoder forward only; the paper reports 8.4× in GPU time against a projected full-resolution run). *Try:* lengthen the cooldown to 48K of the 252K iterations: the saving falls to 4.4×. At the mechanism level, raise the cooldown crop to 512 (32,768 tokens): a long clip now costs 60.7× a short one and the saving rises to 15.8×, because the full-size run becomes even more expensive. Simplifications: total fixed at 252K iterations; encoder forward FLOPs only; same batch in all phases; no predictor, target encoder or masking.

## 6. Sequence packing

**In short.** The usual way to batch images is to resize every one to the same square, which distorts some and wastes tokens on others. NaViT instead cuts each image at its own size and shape and packs the token sequences of several images into one fixed-length row, like words of several sentences packed into one line. A mask stops tokens from attending across images. Packing makes it easy to vary resolution and drop rate per image, and NaViT matches the best ViT of its comparison with four times less compute, mostly because it sees more images. The price is some padding at the end of each row and attention computed over pairs that the mask then discards. Figure 8 packs a stream of images.

### Mechanism

NaViT’s starting point is that a practice of either resizing or padding images to a fixed size. Both of these have been shown to be flawed: the former harms performance and the latter is inefficient [Dehghani et al. 2023b, §2, ¶1]. In Patch n’ Pack, multiple patches from different images are packed in a single sequence—termed Patch n’ Pack—which enables variable resolution while preserving the aspect ratio [Dehghani et al. 2023b, §1, ¶3]. The pieces (Dehghani et al. 2023b):

- **Greedy packing.** A simple greedy approach is used which adds examples to the first sequence with enough remaining space [Dehghani et al. 2023b, Appendix 1.3, ¶1]; the rest of each sequence is filled with padding tokens (Dehghani et al. 2023b).
- **Masks.** To prevent examples attending to each other, additional self-attention masks are introduced. Similarly, masked pooling on top of encoder aims to pool the token representations within each example [Dehghani et al. 2023b, §2.1 (paragraph heading 1), ¶1]. The attention mask of a row is block-diagonal: one square block per image.
- **A fixed number of examples per row.** Pooled outputs need a fixed shape, so a row holds at most $E_{\max}$ images: if a sequence contains more than $E_{\texttt{max}}$ images, the extra images will be dropped, wasting computation [Dehghani et al. 2023b, §2.3 (paragraph heading 3), ¶1].
- **A contrastive loss over many examples.** For image–text training NaViT used the chunked contrastive loss (Mustafa et al., 2023) [Dehghani et al. 2023b, §2.3 (paragraph heading 3), ¶2], because a contrastive loss over $n$ examples costs $O(n^2)$ and packing raises $n$.
- **Position embeddings.** Factorized $x$ and $y$ embeddings, to support variable aspect ratios and readily extrapolate to unseen resolutions [Dehghani et al. 2023b, §2.1 (paragraph heading 2), ¶3] (§3).
- **Resolution and drop rate per image.** In pretraining, NaViT models uniformly sampled a value, denoted as $r$, between 64 and 256 and resized the image to have a total of $r^{2}$ pixels while preserving the aspect ratio [Dehghani et al. 2023b, Appendix 1.1, ¶2] (this $r$, the side of a square of equal area, is NaViT’s notation and is used only here; it is not ToMe’s $r$ of §7); drop rates can be constant, Beta-distributed, tied to resolution or scheduled (§3).

**Worked row (ours).** Three images of 64, 100 and 64 tokens fill $228$ of a 256-token row: 28 padding tokens, 10.9% of the row. The block-diagonal mask allows $64^2 + 100^2 + 64^2 = 18{,}192$ of the $256^2 = 65{,}536$ attention entries, 27.8%. A dense kernel computes all 65,536 and masks the rest, so 72% of the pairwise work of this row is wasted. By §1 the pairwise work is only a few percent of a layer’s cost at 256 tokens, so the waste is a few percent of the total; this is NaViT’s own argument, and it weakens for long rows of many small images.

**Figure 8.** Sequence packing on a stream of 200 synthetic images whose sizes are sampled as in NaViT (the side of a square of equal area drawn uniformly from 64 to 256 pixels, at one of five aspect ratios, patch 16). Each image becomes a run of tokens (consecutive images in alternating shades), the runs are packed greedily into rows, and padding is magenta. Beside the selected row, its block-diagonal attention mask: teal blocks are the entries used, grey the entries a dense kernel computes and discards. At the caption state (rows of 256 tokens, no dropping), 2.6 images share a row on average, 3.9% of the tokens are padding and 52.6% of each attention matrix is used, averaged over the full rows. *Try:* raise the row length to 1,024: padding falls to 0.6%, but only 13.7% of the attention entries are used, because about 11 images share a row. At the mechanism level, switch the drop rate to Beta-distributed at 256 (rates drawn from a Beta(2, 2) distribution, mean 0.5): images shrink by different amounts and pack more tightly (0.5% padding, 31.9% used). Simplifications: synthetic image sizes; no limit $E_{\max}$; one stream in one order; the last, partly filled row is left out of the averages.

### Reported results

NaViT was pretrained in two setups: classification training on JFT-4B (Zhai et al., 2022) and contrastive language-image training (Radford et al., 2021) on WebLI [Dehghani et al. 2023b, §3, ¶2], neither of them self-supervised (JFT-4B is a Google-internal collection of labelled images, WebLI a Google-internal collection of web images with their alt-texts). On JFT, the performance of the top-performing ViT can be matched by a NaViT with four times less compute. Conversely, the computationally lightest NaViT is five times more cost-effective than its equivalent ViT counterpart [Dehghani et al. 2023b, §3.1, ¶1], and at a fixed computational budget NaViT consistently outperforms ViT [Dehghani et al. 2023b, §1, ¶5]. The main reason the authors give is the number of examples: packing and dropping enable NaViT-L/16 to process five times more images during training [Dehghani et al. 2023b, §1, ¶5]. That is a count of images within the same compute, not a throughput measurement. Padding is small in practice: we find typically less 2% of tokens are padding tokens [Dehghani et al. 2023b, §2.3 (paragraph heading 2), ¶1].

Out of distribution the picture is mixed (Dehghani et al. 2023b): NaViT performs much better on ImageNet-A, but ViT catches up on ObjectNet, even though both these datasets contain images that have extreme aspect ratios. We believe this is due to the aspect-preserving center crop [Dehghani et al. 2023b, §3.5 (paragraph heading 1), ¶2]. As a detection backbone, NaViT-L/14 reaches 28.3% LVIS AP against 23.3% for ViT-L/14 [Dehghani et al. 2023b, Table 1 (§3)] (LVIS is an object-detection benchmark with a large vocabulary of categories, many of them rare; AP, average precision of a detector).

SigLIP 2’s NaFlex variant takes part of NaViT’s design: NaFlex combines ideas from FlexiViT, i.e. supporting multiple, predefined sequence lengths with a single ViT model, and NaViT, namely processing images at their native aspect ratio [Tschannen et al. 2025, §2.4.2, ¶1]. Each image is resized to a target sequence length and padded: when the sequence length after resizing is smaller than the target sequence length, the attention layers (including the MAP head) are masked to ignore the extra padding tokens [Tschannen et al. 2025, §2.4.2, ¶3] (MAP: multihead attention pooling, the head that pools the tokens into one vector). The text describes no packing of several images into one sequence. FlexiViT, the other ingredient, randomizes the patch size during training [Beyer et al. 2022, §1, ¶3], a different way of changing the token count of one model.

## 7. Token merging inside the network

**In short.** Instead of throwing a token away, token merging averages it with its most similar neighbour, so its information is kept while the sequence shrinks a little in every layer. ToMe removes a fixed number of tokens per layer this way; for a ViT-L at 224 × 224, removing 8 per layer leaves 7 tokens after the last layer and halves the cost. Merging is used mostly when fine-tuning and running a model, not in pretraining: off the shelf, ToMe doubles the throughput of large ViTs at high resolution (ViT-L at 512, ViT-H at 518 pixels) for a 0.2–0.3% accuracy drop, while at 224 pixels ViT-L loses 2%. In Figure 4b the sky and ground merge into a few large groups while the object stays separate.

### Mechanism

ToMe (Bolya et al. 2022) works inside each block, after attention: in each block of a transformer, we merge tokens to reduce by $r$ per layer. Note that $r$ is a quantity of tokens, not a ratio. Over the $L$ blocks in the network, we gradually merge $rL$ tokens [Bolya et al. 2022, §3 (paragraph heading 1), ¶1]. Similarity is measured on the attention keys, because the keys (K) already summarize the information contained in each token for use in dot product similarity [Bolya et al. 2022, §3 (paragraph heading 2), ¶2]; cosine similarity is best to measure token distance … we average K over the attention heads [Bolya et al. 2022, §4.1 (paragraph heading 1), ¶1]. *Bipartite soft matching* then (Bolya et al. 2022):

1.  Partitions the tokens into two sets $\mathbb{A}$ and $\mathbb{B}$ of roughly equal size [Bolya et al. 2022, §3 (paragraph heading 3), ¶2], alternating (Bolya et al. 2022);
2.  links each token in $\mathbb{A}$ to its most similar token in $\mathbb{B}$;
3.  keeps the $r$ most similar links and merges each pair by a size-weighted average of their features;
4.  concatenates the two sets again.

A merged token stands for $s$ patches (Bolya et al. 2022). If its key appeared once in the softmax, merging two tokens with the same key would halve that key’s weight: if we merge two tokens with the same key, that key has less effect in the softmax term. We can fix this with a simple change, denoted proportional attention [Bolya et al. 2022, §3 (paragraph heading 4), ¶1]:

$$
A = \operatorname{softmax}\!\Big(\frac{QK^\top}{\sqrt{d_h}} + \log s\Big),
$$

per head of width $d_h$, with $\log s$ added to each column. A token of size $s$ then receives the attention weight of $s$ identical keys, since $e^{x + \log s} = s\,e^x$.

With $r$ tokens removed per layer, layer $l$ processes $N - rl$ tokens, and the encoder’s cost is $\sum_{l=0}^{L-1} C_{\text{layer}}(N - rl)$. Bipartite matching can merge at most one token fewer than the size of $\mathbb{A}$, about half the sequence, because ToMe never merges \[CLS\]; this limit binds only in the last layers of the largest $r$. ToMe merges after the attention of each block, so this sum, which charges the whole of layer $l$ at $N - rl$ tokens, slightly overstates the cost of the MLPs. For ViT-L/16 at 224 × 224 with \[CLS\] (197 tokens, ours):

| $r$ | Tokens after the last layer | Encoder FLOPs |
|:---------|----------------------------:|--------------:|
| 4        |                         101 |         0.76× |
| 6        |                          53 |         0.64× |
| 8        |                           7 |         0.53× |

At $r = 8$ the nominal count $rL = 192$ is 98% of the 196 patch tokens (97.5% of the 197 with \[CLS\]), ToMe’s ablation setting. The last layer receives 13 tokens and can merge only 6 of them, so 7 remain (190 merged); the FLOP ratio, set by the tokens each layer processes, is unchanged and consistent with ToMe’s “2×” throughput.

**Figure 4b.** The running picture after bipartite soft matching with $r$ merges per layer over 24 layers, computed on the patches’ pixel vectors. Each group of merged patches is filled with its average colour and outlined. At the caption state, $r = 4$, 100 groups remain; the four object patches form one group of their own, while sky and ground patches form groups of up to 14. The readout gives the encoder FLOPs from the schedule above (0.76×). *Try:* raise $r$ to 8: only 6 groups remain and the object is finally absorbed into a large group. (The schedule above leaves 7 tokens: its last layer receives 13, and bipartite matching, which never merges \[CLS\], can merge at most 6. The picture has no \[CLS\] token; its last layer receives 12 and can merge 6, leaving 6.) Simplification: ToMe compares attention keys inside a trained network; here pixel vectors with the mean colour removed stand in for the keys.

### Reported results

ToMe was evaluated off the shelf (no training), in fine-tuning and in supervised DeiT training from scratch, where ToMe at $r=13$ trains 1.5× faster than the baseline DeiT-S [Bolya et al. 2022, Table 4 (§4)]; it was not evaluated in self-supervised pretraining. Off-the-shelf, ToMe can 2× the throughput of state-of-the-art ViT-L @ 512 and ViT-H @ 518 models on images and 2.2× the throughput of ViT-L on video with only a 0.2-0.3% accuracy drop in each case [Bolya et al. 2022, abstract]. Smaller models lose more: ViT-B, S, and Ti all have around 4-5% accuracy drop at 2× speed, ViT-L only suffers a 2% drop on 224px images [Bolya et al. 2022, §4.2 (paragraph heading 1), ¶2], the same direction as CLIPA’s inverse scaling law (§4). Fine-tuning MAE models with merging allows for roughly ~2× faster epochs at negligible accuracy drops for large models [Bolya et al. 2022, §4.2 (paragraph heading 2), ¶2], and with training we can bring the error down to 0.4% for ViT-H, 0.6% for ViT-L, and 1.7% for ViT-B at 2× throughput [Bolya et al. 2022, §4.2 (paragraph heading 2), ¶2], where “error” is the accuracy drop against the model without merging. On video MAE fine-tuning, this setting cuts training time in half [Bolya et al. 2022, §5 (paragraph heading 2), ¶1]. Merging differs from pruning in what it loses: pruning is fast, but with 98% of the tokens removed overall, important information is lost [Bolya et al. 2022, §4.1 (paragraph heading 4), ¶1].

AdaMerge (Lee et al. 2026) changes two things for training-free use on ViT-B/16. It weights the matching by salience (we modulate the matching score using a feature-affinity-based salience proxy [Lee et al. 2026, §1, ¶4]) and sets $r$ per layer (we dynamically modulate the per-layer reduction count $r_{l}$ based on pre-computed layer-wise similarity statistics and input-specific redundancy [Lee et al. 2026, §1, ¶5]). On ImageNet-1k, at 23% FLOPs reduction, ToMe’s accuracy floor is 82.46%, while AdaMerge sustains 84.13%—a gap of 1.67%p [Lee et al. 2026, §5.2 (paragraph heading 1), ¶1], a gap that widens with compression. It is also slower than ToMe: at every speedup level achievable by ToMe, AdaMerge offers a higher-accuracy alternative at slightly reduced throughput (5–9%) [Lee et al. 2026, §5.2 (paragraph heading 2), ¶1], from computing the salience and choosing $r$ per layer. The speedups in this comparison are smaller than ToMe’s on large models: on ViT-B/16, ToMe achieves up to $1.31\times$ speedup at the cost of substantially lower accuracy [Lee et al. 2026, §5.2 (paragraph heading 2), ¶1]. The authors note that their behaviour on larger backbones (ViT-L), self-supervised checkpoints (DINOv2, MAE), and dense prediction tasks (segmentation, detection) remains to be empirically verified [Lee et al. 2026, §7, ¶4]. Its FLOPs are MACs, as in ToMe.

Merging has also been applied to the transformer inside Stable Diffusion; that paper reports that it can speed up image generation by up to $2\times$ and reduce memory consumption by up to $5.6\times$ [Bolya and Hoffman 2023, abstract]. In this lecture’s sense, ToMe and AdaMerge are fine-tuning and inference methods: the pretraining they act on is done without them. Merging appears in pretraining in AFFMAE (§8).

## 8. Content-based token allocation

**In short.** Uniform dropping treats sky and object alike. Content-aware methods spend tokens where the image has information: more and smaller patches on a face or an edge, fewer and larger ones on a smooth background, or masks shaped like the structures in the image. The examples come from different settings (human recognition, image generation, microscopy), and only one of them, AFFMAE, allocates tokens by content during self-supervised pretraining. Their savings in FLOPs do not always become savings in time, because irregular sets of tokens are slow to gather from memory. Figure 4c allocates the running picture’s tokens by content.

### Methods

Each method is described by what decides its token budget, the setting, and what it costs.

**MixMAE** (Liu et al. 2022b). *Budget:* every position is filled, but with patches from two images, so a hierarchical ViT (Swin-type, whose stages merge neighbouring tokens) needs no mask tokens. The authors’ motivation is that the \[MASK\] symbol of earlier methods slows training and that MAE does not introduce $\mathrm{[MASK]}$ tokens at its encoder at all but is not applicable for hierarchical Vision Transformers [Liu et al. 2022b, abstract]; MixMAE therefore replaces the masked tokens of one image with visible tokens of another image [Liu et al. 2022b, abstract], and it can be widely applied to pretrain different hierarchical ViTs, such as Swin Transformer, Twins and PVT [Liu et al. 2022b, §1, ¶5]. *Setting:* self-supervised pretraining. MixMAE allocates nothing by content; it is here because it is the hierarchical baseline that AFFMAE compares with.

**SapiensID’s Retina Patch** (Kim et al. 2025). *Budget:* while maintaining the same or lower computational budget (number of tokens), Retina Patch dynamically allocates more patches to critical regions (e.g., face and upper torso) in an image [Kim et al. 2025, ¶25 of the extracted text]. The regions come from a keypoint detector. *Setting:* supervised human recognition, not self-supervised. *Cost:* the speed-up comes from the companion Masked Recognition Model, which reduces the number of tokens, achieving an 8× speed-up in ViT during training [Kim et al. 2025, ¶12 of the extracted text]. Unlike MAE, which discards the masked tokens, we replace them with a learnable mask token [Kim et al. 2025, ¶39 of the extracted text], and an attention-scaling trick lets a single mask token stand for many: we can achieve the same effect with a single mask token by adjusting its attention scores to reflect the total number of masked tokens [Kim et al. 2025, ¶40 of the extracted text], as ToMe’s $\log s$ lets one token stand for many patches (§7).

**PPFlow** (Li et al. 2026). *Budget:* the patch size of a diffusion transformer depends on the noise level: 4 × 4 patches for the first half of the time range ($t < 0.5$, high noise; here $t \in [0, 1]$ is the diffusion time) and 2 × 2 patches after, with an extra 4 × 2 stage for $0.5 \le t \le 0.75$ in the three-level variant [Li et al. 2026, ¶38 of the extracted text], so the number of tokens at the high-noise stage is smaller [Li et al. 2026, ¶29 of the extracted text]. A 4 × 4 patch carries four times the area of a 2 × 2 one, so the high-noise steps process a quarter of the tokens. Because the token count changes with the stage, PPFlow batches its sequences with NaViT’s packing (§6): it uses Patch n’ Pack (Dehghani et al., 2023) to pack variable-length token sequences into batches [Li et al. 2026, ¶38 of the extracted text]. *Setting:* class-conditional image generation, not representation learning. *Cost:* the two-level and three-level PPFlow reduce the FLOPs by 37.8% and 50.6% for 256 × 256 image generation [Li et al. 2026, ¶29 of the extracted text]; trained from scratch, two- and three-stage PPFlow achieve comparable or better quality than SiT-B/2, with FID 3.83 and 4.43 versus 4.46, while yielding 1.61× and 2.04× denoising speedups [Li et al. 2026, ¶9 of the extracted text] (FID, lower is better; SiT-B/2 is a base-size diffusion transformer with 2 × 2 patches throughout). The FLOP reductions are those of generation. The two FID values come from longer runs, 11M training steps against SiT-B/2’s 7M, which spend 98.2% [Li et al. 2026, t1] and 78.5% [Li et al. 2026, t1] of SiT-B/2’s training FLOPs. At an equal 7M steps, the two-level variant spends 62.5% of the training FLOPs and reaches FID 4.12 [Li et al. 2026, t1], better than SiT-B/2’s 4.46, and the three-level variant spends 50.0% and reaches FID 4.71 [Li et al. 2026, t1], slightly worse. Here the budget follows the time step, not the image content; the method appears in this section because it, too, varies the patch size within one model.

**AFFMAE** (Smerkous et al. 2026). *Budget:* an MAE whose encoder is an AutoFocusFormer, which downsamples adaptively off the grid: the key idea is to perform token merging and attention only over the visible tokens [Smerkous et al. 2026, §1, ¶4], and tokens are retained and concentrated in regions of high information content [Smerkous et al. 2026, §5 (paragraph heading 1), ¶1]. Masks are contiguous: Perlin noise is used to generate the masks [Smerkous et al. 2026, §3.5, ¶1] (Perlin noise is smooth, spatially correlated random noise, so the masked regions form blobs rather than scattered patches). *Setting:* self-supervised pretraining for electron-microscopy segmentation, pre-trained for 400 epochs on a single NVIDIA RTX 5090 at $512\times 512$ resolution [Smerkous et al. 2026, §4.1, ¶2]; fine-tuning runs at 512, 768 and 1024. *Results* (Smerkous et al. 2026):

- Masking: Perlin masks reach 0.6009 mIoU against 0.5947 for random masks [Smerkous et al. 2026, Table 1 (§4)] (mIoU) (Smerkous et al. 2026), and the best masking ratio among those tried is 0.5: 0.5853, 0.5908 and 0.5739 at 0.35, 0.50 and 0.75 [Smerkous et al. 2026, Table 1 (§4)], lower than MAE’s 75%.
- Cost of pretraining at 512²: 274.5 GFLOPs, 29.7 GB and 76 images/s for ViT-MAE against 58.7, 14.5 and 151 for AFFMAE [Smerkous et al. 2026, Table 3 (§4)]: 4.7× fewer FLOPs, half the memory, twice the throughput.
- Accuracy: on par with ViT-MAE at all three fine-tuning resolutions. At 512, ViT-MAE 0.606 [Smerkous et al. 2026, Table 2 (§4)] against AFFMAE 0.608 [Smerkous et al. 2026, Table 2 (§4)] mIoU; at 768, ViT-MAE is ahead, 0.627 [Smerkous et al. 2026, Table 2 (§4)] against 0.622 [Smerkous et al. 2026, Table 2 (§4)]; at 1024, AFFMAE reaches 0.633 mIoU, closely matching MAE’s 0.630 mIoU [Smerkous et al. 2026, §4.3, ¶5]. The differences, −0.005 to +0.003, are of the size of the standard deviations the table reports over 4 random seeds [Smerkous et al. 2026, Table 2 (§4)] (0.001 to 0.005), and the authors’ own summary is that AFFMAE achieves segmentation mIoU on par with the dense MAE baseline at all resolutions [Smerkous et al. 2026, §4.3, ¶5]. On the small filtration-slit class, hierarchical models like MixMAE, SimMiM, HiViT, and GreenMiM … yield only .399–.415 IoU compared to MAE (.447 IoU) and AFFMAE (.459 IoU) at 512 px [Smerkous et al. 2026, §4.3, ¶6].

### FLOPs against wall-clock time

In the same table, GreenMIM uses 3.8× fewer FLOPs than ViT-MAE at the same 76 images/s; AFFMAE 4.7× fewer for 2×; HiViT, a grid-based hierarchical model, 96.7 GFLOPs at 318 images/s. The authors state the cause: although AFF substantially reduces FLOPs, these reductions do not always translate into proportional wall-clock speedups. Grid-based models benefit from simple addressing and neighborhood lookups, whereas AFF relies on neighborhood queries, KNN operations, and gather/scatter patterns that can become bandwidth-limited [Smerkous et al. 2026, §5 (paragraph heading 3), ¶1] (KNN: $k$-nearest-neighbour search). Irregular tokens move more data per FLOP, and then memory bandwidth, not arithmetic, sets the speed. Random dropping (§2) keeps a dense sequence and has no such overhead.

### Random dropping and fine detail

AFFMAE’s case against random masking is not that it erases detail but that it makes the task too easy at high resolution: as the relative patch size decreases, the model can interpolate missing information from immediate neighbors without capturing the global structure of biological features [Smerkous et al. 2026, §3.5, ¶1]. This is MAE’s argument for a high masking ratio carried to large images: random sampling with a high masking ratio … largely eliminates redundancy, thus creating a task that cannot be easily solved by extrapolation from visible neighboring patches [He et al. 2021, §3 (paragraph heading 1), ¶2]. In supervised fine-tuning, PatchDropout found the sampling strategy unimportant: on CIFAR-100 at keep rate 0.25, the effectiveness of the proposed method is not heavily dependent on the choice of sampling strategy [Liu et al. 2022a, S5.SS0.SSS0.Px5.SPx1.p1]. Our arithmetic in §2 bounds what one draw can miss (a 4-patch object vanishes from about one draw in three at keep rate 0.25); whether this matters for dense, small targets in self-supervised pretraining at scale has not been measured in the papers read.

**Figure 4c.** Content-aware allocation on the running picture at an equal token count. A quadtree starts from 4 × 4 cells of 56 pixels and repeatedly splits the cell with the most pixel variation into four, until the budget is reached. At the caption state, 49 tokens, the same number as random dropping at keep rate 0.25: 10 cells of 56 pixels on the uniform sky and ground, 19 of 28 and 20 of 14 pixels along the horizon and on the object. Every part of the picture is covered, at a resolution that follows its content. *Try:* raise the budget to 97: all but one of the 56-pixel cells are split, and 48 cells of 14 pixels cover the horizon and the object. Simplification: a quadtree on the summed squared deviation of pixel values (so that large mixed cells split first) with cells of 56, 28 and 14 pixels stands in for the learned or keypoint-driven allocation of the papers; the readout’s FLOPs count tokens only and ignore the cost of building irregular sets.

## 9. Reported speedups and their baselines

**In short.** Speedups between 2× and about 39× are often listed side by side for these methods, but they measure different things: a ratio of FLOPs, wall-clock time to a given accuracy, GPU time against a run that was never trained, or dollars against a different model trained on other data. Some of the methods are not used in pretraining at all. Only a few comparisons hold the model and the schedule fixed and change the tokens alone. They show that dropping half of the tokens of an ordinary image saves roughly in proportion and costs the largest models tested a few tenths of a point or less (0.1 points for FLIP’s ViT-L in pretraining at a fixed batch, 0.4 for CLIPA-v2’s H/14 in fine-tuning); smaller models lose more. Dropping three quarters costs more: at a fixed batch, FLIP loses 2.8 points, and it comes within 0.4 points of its unmasked model only when the saving is spent on a four times larger batch.

### Measures and baselines of the headline numbers

In the table, SSL is self-supervised learning, IN-1K ImageNet-1K and EM electron microscopy.

| Method | Setting | Tokens reduced in | Headline number | What it measures | Baseline | Accuracy effect |
|:---|:---|:---|:---|:---|:---|:---|
| MAE (§2) | SSL pretraining, ViT-L, IN-1K | training | 3.3× FLOPs, 2.8× time | ratio to the same MAE with mask tokens in the encoder | same model, mask tokens | +14 points linear probe |
| FLIP (§2) | CLIP pretraining, ViT-L/16, LAION-400M | training | 0.52× FLOPs, 0.50× time; 3.7× | FLOP and time ratio at 6.4 epochs; time to similar accuracy | same model and data; batch 16k against 32k (50%) and 64k (75%) | +1.0 (50%), −0.4 (75%) zero-shot |
| PatchDropout (§2) | supervised fine-tuning, DeiT-B | training | 5.6× (5× in abstract) | ratio of MACs at 896² | same model, all tokens | +0.16 AUC on CSAW; −0.17 on IN-1K at 224, keep 0.5 |
| LeVJEPA (§2) | video SSL (Lecture 2) | training | up to $(1-\rho)^{-1}$ | bound on feed-forward cost per forward pass | same model, all tokens | ImageNet accuracy rises with $\rho$; Something-Something-v2 falls beyond $\rho = 0.3$ at a fixed schedule (Lecture 2) |
| CLIPA-v2 (§4) | CLIP pretraining, H/14, DataComp-1B | training | ~39× | cloud dollars of the whole recipe | OpenCLIP G/14, LAION-2B, 50% FLIP masking | +1.0 zero-shot |
| CLIPA-v2 (§4) | CLIP pretraining, H/14, LAION-2B | training | ~18× | cloud dollars of the whole recipe (25× in A100-hours) | OpenCLIP H/14, same data, 2.4× more samples | +1.1 zero-shot |
| V-JEPA 2 (§5) | video SSL, ViT-g | training (cooldown at full size) | 8.4× | GPU time against a projected full-resolution run | not trained | not measurable |
| NaViT (§6) | supervised JFT and contrastive WebLI | training | 4× compute | compute to match the best ViT | compute-matched ViTs | better at equal compute |
| ToMe (§7) | inference; MAE fine-tuning | inference and fine-tuning | 2× throughput | images per second | same model, no merging | −0.2 to −0.3 off the shelf (L at 512, H at 518 px); about −2% for ViT-L at 224 and −4 to −5% for smaller models at 2× speed |
| AdaMerge (§7) | inference, ViT-B/16 | inference | +1.67 points at 23% fewer FLOPs | accuracy at equal MACs; throughput 5–9% below ToMe’s (ToMe up to 1.31× on ViT-B/16) | ToMe | — |
| AFFMAE (§8) | SSL pretraining, EM at 512² | training | 4.7× FLOPs, 2× throughput | GFLOPs and images per second | ViT-MAE | on par (−0.005 to +0.003 mIoU at 512–1024) |
| SapiensID (§8) | supervised human recognition | training | 8× | training speed | not stated in the text read | — |
| PPFlow (§8) | image generation | training and sampling | 37.8% / 50.6% fewer FLOPs; 1.61× / 2.04× | generation FLOPs; denoising speed | SiT-B/2 | FID 3.83 / 4.43 against 4.46 after 11M against 7M steps; at 7M steps 4.12 (62.5% of training FLOPs) / 4.71 (50.0%) |

All numbers in the table appear, with their sources, in the sections named. Four entries are differences we computed from the papers’ numbers: FLIP’s +1.0 and −0.4 points at 50% and 75% (69.6 and 68.2 against 68.6), PatchDropout’s +0.16 AUC (66.63% against 66.47%) and AFFMAE’s range from −0.005 to +0.003 mIoU (0.608, 0.622 and 0.633 against 0.606, 0.627 and 0.630 at 512, 768 and 1024, all within about the seed spread). CLIPA-v2’s ~18× is the paper’s own figure; the 25× in A100-hours and the 2.4× in samples are ours.

### Comparability

**Comparisons at a fixed model.** FLIP’s masking ablation, MAE’s mask-token ablation, PatchDropout’s keep-rate sweeps, LeVJEPA’s dropping ratios and CLIPA-v2’s fine-tuning ablations hold the model fixed and change the token count. They support the arithmetic of §1: at ordinary image sizes the saving is close to the fraction of tokens removed, and removing half of the tokens costs large models at most a few tenths of a point, sometimes a gain. Smaller models lose more: in CLIPA-v2’s fine-tuning ablation, 0.4 points for H/14 but 0.8, 1.1 and 1.8 for L/16, B/16 and S/16 (§4). FLIP’s main ablation also doubles the batch with each halving of the tokens; at a fixed batch of 16k, masking 50% reaches 68.5 and masking 75% 65.8 [Li et al. 2022, Table 1 (§3)] against the unmasked 68.6, a loss of 0.1 and 2.8 points (Li et al. 2022). That ablation runs 6.4 epochs; FLIP’s comparison over the full 32-epoch schedule (50% masking, about 1% more accurate and 2× faster, §2) is the only one of these in which the memory saving is spent (on a larger batch) and the effect measured at the end of a full pretraining run; it is still 2× faster, so the time saving is not spent.

**Comparisons with other or projected baselines.** CLIPA-v2’s 39× compares two recipes that differ in model, data, number of samples and masking. Its closest controlled comparison holds the model (H/14) and the data (LAION-2B) fixed: +1.1 points at about 18× lower estimated cost, with 2.4× fewer samples seen (§4), still a whole recipe rather than the per-image saving alone. V-JEPA 2’s 8.4× compares with a run that exists only as a projection. Both papers state what they compare, but the 39× and the 8.4× are often quoted as per-image savings. The per-image saving of CLIPA-v2’s low-resolution phase is 7–10× (§4), and that of V-JEPA 2’s short clips 22× (§5), before the full-resolution phase is added back.

**Methods outside self-supervised image pretraining.** FLIP and CLIPA-v2 are contrastive image–text pretraining, supervised by captions. PatchDropout acts on supervised fine-tuning, ToMe and AdaMerge on fine-tuning and inference, NaViT on supervised and contrastive pretraining, SapiensID on supervised recognition, PPFlow on generation. Their mechanisms can be applied in self-supervised pretraining, but their measured savings and accuracies come from other settings.

**FLOPs, time and money.** FLOP ratios translate into time with dense kernels (FLIP, MAE) and not with irregular token sets (GreenMIM, AFFMAE; §8). Dollar figures depend on a price per GPU-hour; Lecture 1 converts between them.

### Missing experiments

- Dropping, lower resolution and packing compared at equal compute in one self-supervised setting.
- The size of the train–test gap for self-supervised objectives other than MAE’s reconstruction, and how much unmasked tuning or cooldown it needs.
- Content-aware dropping in self-supervised pretraining at scale, with wall-clock time reported.
- Wall-clock measurements of all of the above with current fused attention kernels, which change the memory cost of the pairwise term though not its FLOPs.

## 10. Summary and defaults

**In short.** At ordinary image sizes a ViT’s cost is nearly proportional to its token count, so dropping tokens saves almost in proportion. Dropping half of the patches during pretraining (three quarters at a larger cost in accuracy, largely recovered by a larger batch, §9), and evaluating on whole images, is the standard way to use this; for large models, low resolution for most of training followed by a short phase at full size saves more. Packing helps with images of mixed shapes; merging is a tool for fine-tuning and inference; content-aware allocation is promising for high-resolution and dense tasks but must be judged by measured time, not FLOPs.

- **Cost.** Per layer, $C_{\text{layer}}(N) = 24Nd^2 + 4N^2d$ for $m = 4d$; the pairwise share is $N/(N + 6d)$, about 3–4% at 224 × 224 and above one half only beyond $N = 6d$ (§1).
- **Image and image–text pretraining at 224 × 224.** Drop 50–75% of the tokens at random, remove them from the encoder rather than replacing them with mask tokens, and evaluate on whole images (MAE, FLIP). At high mask ratios, a short phase on whole images recovers about a point (FLIP: +1.3 at 75%) (§2, §3).
- **Large models.** Train most steps at low resolution or with short clips and finish at the target size (CLIPA-v2, V-JEPA 2). Large models lose less from fewer tokens than small ones (§4, §5).
- **Mixed aspect ratios and resolutions.** Pack images into fixed-length rows with block-diagonal masks and vary the drop rate per image (NaViT) (§6).
- **High-resolution or dense targets.** Consider content-aware allocation or contiguous masks (AFFMAE’s Perlin masks), and measure wall-clock time (§8).
- **Fine-tuning and inference.** Token merging (ToMe) roughly doubles throughput for large models at a small accuracy cost; AdaMerge, tested only on ViT-B/16, gives up 5–9% of ToMe’s throughput for higher accuracy (§7).
- **When to deviate.** Small models lose more from fewer tokens (CLIPA-v2, ToMe). For video, the pattern and the rate of dropping matter: in LeVJEPA’s objective, dropping the same positions in every frame is worse than dropping independently (11 points on ImageNet; 2.4 on Something-Something-v2, measured in a different configuration), and on the motion-sensitive Something-Something-v2 dropping more than 30% of the tokens lowers accuracy unless training is lengthened (§2, Lecture 2).

## 11. Open questions

- Does the inverse scaling law hold for self-supervised objectives without text, where there is no caption to supply the missing information?
- How long must a cooldown at the target resolution be, and why does a short one suffice? Neither CLIPA-v2 nor V-JEPA 2 varies its length systematically.
- Do token dropping and lower resolution remove the same redundancy, so that their savings do not multiply? Lecture 6 takes this up.
- Can content-aware dropping keep the dense memory layout of random dropping, so that its FLOP savings become time savings?
- How similar are neighbouring patch embeddings across the layers of a trained ViT? The figure often quoted is not measured in the papers read here.

## 12. Check yourself

1.  A ViT-B/16 at 224 × 224 has 196 patch tokens. What share of its forward FLOPs is in the attention scores and weighted sums?
2.  At what token count does the pairwise part overtake the linear layers for ViT-B/16, and what square image size is that?
3.  FLIP drops half the patches of a ViT-L/16 at 224 × 224. By roughly what factor do the image-encoder FLOPs fall, and why not by four? Why does FLIP report 0.52× rather than our 0.49×?
4.  Which of PatchDropout, FLIP, CLIPA-v2, ToMe and PPFlow make the trained model cheaper to run at test time?
5.  What happens to linear-probe accuracy and to FLOPs when MAE’s encoder receives mask tokens, and why?
6.  A FLIP model trained with 75% of patches removed is evaluated on whole images. What differs between training and test, and what do the authors do about it?
7.  Three images of 64, 100 and 64 tokens fill a 256-token row. What is the padding share, what share of the attention matrix does the mask use, and why is the waste tolerable?
8.  Why does ToMe add $\log s$ to the attention logits?
9.  V-JEPA 2’s ViT-g sees 2,048 tokens per clip in the main phase and 18,432 in the cooldown. By how much does the forward cost per clip grow, and why does our encoder-FLOP estimate of the saving (about 11×) differ from the paper’s 8.4×?
10. CLIPA-v2’s 81.1% model cost \$9,324 and OpenCLIP G/14 \$366,105. Name two reasons why 39× is not the saving from fewer tokens alone.
11. AFFMAE needs 4.7× fewer pretraining GFLOPs than ViT-MAE and is 2× faster; GreenMIM needs 3.8× fewer and is no faster. What explains the gap?
12. AFFMAE’s Perlin masking beats random masking on electron microscopy. What property of high-resolution images does the paper give as the reason?

Answers

1.  $N/(N + 6d) = 196/(196 + 4{,}608) \approx 4\%$.
2.  $N = 6d = 4{,}608$ tokens, about 68 × 68 patches, roughly 1,090 × 1,090 pixels.
3.  To about 0.49×, because 97% of the cost is linear in $N$; only the 3% pairwise part would fall by four. The text encoder, which is not masked, costs 4.4% of the image encoder: $(0.49 + 0.044)/1.044 \approx 0.51$.
4.  ToMe, if merging is kept at inference, and PPFlow, which samples with fewer tokens at high noise. PatchDropout and FLIP restore all tokens at test time; CLIPA-v2 is evaluated at full resolution.
5.  Linear probing drops by about 14 points (59.6 against 73.5) and training FLOPs rise 3.3×: the encoder learns on inputs that are three quarters mask tokens, which never occur in real images, and it processes all 196 positions instead of 49.
6.  Sequence length (49 against 196 tokens) and the context each token attends to. Evaluating on whole images without change already works (68.2%); 0.32 epoch of unmasked tuning adds 1.3 points (69.5%).
7.  28 padding tokens, 10.9%; $64^2 + 100^2 + 64^2 = 18{,}192$ of 65,536 entries, 27.8%. A dense kernel computes all entries, but at 256 tokens the pairwise work is a few percent of a layer’s FLOPs.
8.  A merged token stands for $s$ patches; adding $\log s$ multiplies its softmax weight by $s$, as if its key appeared $s$ times. Without it, merging changes the attention distribution.
9.  About 22×, because the pairwise share rises from 19% to 67%. The paper measures GPU time of the whole training step (predictor, target encoder, non-matrix work, masking) against a projected full-resolution run; our count covers the encoder’s forward FLOPs only.
10. Different model (H/14 against G/14) and data (DataComp-1B against LAION-2B); 13.3B against 38.7B samples seen; the G/14 baseline was itself trained with 50% FLIP masking. The paper’s closest controlled comparison, the same H/14 on the same LAION-2B data, gives +1.1 points (79.1 against 78.0) at about 18× lower estimated cost, with 2.4× fewer samples seen.
11. Irregular token sets need neighbourhood queries, k-nearest-neighbour (KNN) searches and gather/scatter operations that are limited by memory bandwidth, not by arithmetic; how well an implementation handles them decides the speed.
12. At small relative patch size, random masking lets the model fill in missing patches from their neighbours, which makes reconstruction too easy; the paper does not argue that random masking erases small structures.

## References

- Assran et al. 2025. V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning. https://arxiv.org/abs/2506.09985
- Beyer et al. 2022. FlexiViT: One Model for All Patch Sizes. https://arxiv.org/abs/2212.08013
- Bolya and Hoffman 2023. Token Merging for Fast Stable Diffusion. https://arxiv.org/abs/2303.17604
- Bolya et al. 2022. Token Merging: Your ViT But Faster. https://arxiv.org/abs/2210.09461
- Darcet et al. 2023. Vision Transformers Need Registers. https://arxiv.org/abs/2309.16588
- Dehghani et al. 2023b. Patch n' Pack: NaViT, a Vision Transformer for any Aspect Ratio and Resolution. https://arxiv.org/abs/2307.06304
- Dosovitskiy et al. 2020. An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. https://arxiv.org/abs/2010.11929
- He et al. 2021. Masked Autoencoders Are Scalable Vision Learners. https://arxiv.org/abs/2111.06377
- Kaplan et al. 2020. Scaling Laws for Neural Language Models. https://arxiv.org/abs/2001.08361
- Kim et al. 2025. SapiensID: Foundation for Human Recognition. http://openaccess.thecvf.com/content/CVPR2025/papers/Kim_SapiensID_Foundation_for_Human_Recognition_CVPR_2025_paper.pdf
- Kuhn et al. 2026. LeVJEPA: Efficient &amp; Scalable Video Pretraining without the Heuristics. https://arxiv.org/abs/2608.27395
- Lee et al. 2026. AdaMerge: Salience-Aware Adaptive Token Merging for Training-Free Acceleration of Vision Transformers. https://arxiv.org/abs/2605.27465
- Li et al. 2022. Scaling Language-Image Pre-training via Masking. https://arxiv.org/abs/2212.00794
- Li et al. 2023a. CLIPA-v2: Scaling CLIP Training with 81.1% Zero-shot ImageNet Accuracy within a $10,000 Budget; An Extra $4,000 Unlocks 81.8% Accuracy. https://arxiv.org/abs/2306.15658
- Li et al. 2023b. An Inverse Scaling Law for CLIP Training. https://arxiv.org/abs/2305.07017
- Li et al. 2026. Foreground-Aware Dataset Distillation via Dual-Path Patch Selection. https://arxiv.org/abs/2601.02727
- Liu et al. 2022a. PatchDropout: Economizing Vision Transformers Using Patch Dropout. https://arxiv.org/abs/2208.07220
- Liu et al. 2022b. MixMAE: Mixed and Masked Autoencoder for Efficient Pretraining of Hierarchical Vision Transformers. https://arxiv.org/abs/2205.13137
- Liu et al. 2026. OpenVision 2 : A Family of Generative Pretrained Visual Encoders for Multimodal Learning. https://openaccess.thecvf.com/content/CVPR2026/papers/Liu_OpenVision_2_A_Family_of_Generative_Pretrained_Visual_Encoders_for_CVPR_2026_paper.pdf
- Smerkous et al. 2026. AFFMAE: Scalable Vision Pre-Training for High-Resolution Microscopy Segmentation on Desktop Hardware. https://arxiv.org/abs/2602.16249
- Touvron et al. 2019. Fixing the train-test resolution discrepancy. https://arxiv.org/abs/1906.06423
- Tschannen et al. 2025. SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features. https://arxiv.org/abs/2502.14786
- V-JEPA 2: Self-Supervised Video Models Enable Understanding,. V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning. https://www.abhik.ai/papers/vjepa2
