# Projectors and token compression: from 3D encoder features to language-model tokens

Source: https://xserban.github.io/folia/ct-vlm/posts/p2-1-projectors/ · Version 0.7 (2026-12-07) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Suprijadi et al. 2026, Abstract], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Reading time about 60 minutes at the default depth. Numbers marked “our derivation” or “our arithmetic” are computed for this lecture, in the text or in the figure code, not taken from a paper.*

## Introduction

Phase 1 of this series ended with an encoder: a network that turns a preprocessed CT volume into a grid of feature vectors, one per patch. P1.1 counted those vectors. A Primus encoder given a 192³ crop with 8³-voxel patches returns a 24 × 24 × 24 grid, that is 13,824 tokens. CT-CLIP’s encoder returns a grid of the same size. Merlin’s convolutional encoder returns 7 × 7 × 10 = 490 feature vectors. This lecture covers the step after the encoder. A vision–language model (VLM) for report generation has a second large component, a pretrained language model (LLM), which reads a sequence of vectors and writes text. Between the two sits a small module, the *projector*, that decides what the language model gets to see.

The projector has two jobs. The first is unavoidable and cheap: the encoder’s feature vectors live in one vector space (864 dimensions for the Primus encoder of NV-Reason-CT) and the language model’s word embeddings in another (2,560 dimensions for Qwen3.5-4B), so something must map one to the other. The second job is optional and is where the design decisions lie: the projector may also shorten the sequence. Encoders can produce tens of thousands of vision tokens per scan, which makes the visual sequence a primary computational bottleneck [Suprijadi et al. 2026, Abstract]. A projector that passes 13,824 tokens makes every forward pass of the language model process a prefix far longer than the report it writes. One that compresses them 8× passes 1,728, and at 64×, 216. Compression saves compute, but an average over a block can dilute a 6 mm nodule below what the language model detects.

Published systems span the whole range. NV-Reason-CT passes all 13,824 visual tokens to its language model without spatial merging [Myronenko et al. 2026, Section 3.2 Model architecture and volumetric interface]. M3D pools 2,048 tokens to 256 [Bai et al. 2024, Section 6.1 Implementation Details]. RadFM gives every image 32 learned tokens [Wu et al. 2023a, Section 3.3 Training Procedure, ‘3.3.1 Training Details’]. These systems differ in everything else too (encoder, data, language model, training), so their results say little about the projector. The question this lecture answers is narrower: *what does each kind of projector do to the encoder’s output, and what does the controlled evidence say about how far the sequence can be shortened, and how?*

**Outline.** The background section explains what a language model consumes, the LLaVA recipe that almost every CT VLM follows, and cross-attention with learned queries. §1 counts tokens: where they come from, how a reduction factor maps to a physical size, and what a token budget buys. §2–§5 take the four projector families in turn: token-preserving maps (§2), grid-based compression (§3), query-based compression (§4), and content-aware merging (§5). §6 presents the evidence, built around one controlled study, Resolution Meets Reduction, which compares six projectors on four frozen encoders at up to 64× compression. §7 asks how a fixed token budget is best spent: on more anatomy, on finer resolution, or on a lighter compression. §8 checks the briefing’s 17-system specification matrix against the papers. §9–§12 summarise, list open problems, test understanding, and record the trail.

**Running example.** We follow the CT-RATE chest scans of P1.1 (512 × 512 × 400 voxels at 0.703 × 0.703 × 0.625 mm, a field of view of about 360 × 360 × 250 mm) through two encoders that Resolution Meets Reduction uses: Primus, a 3D transformer, and Curia, a 2D transformer applied slice by slice. A synthetic 6 mm nodule serves as the small finding whose fate we track through each projector. Numbers about it are our derivation.

**In short.** A vision–language model for CT has three parts: an image encoder that turns the scan into many feature vectors (often more than 10,000), a language model that writes the report, and between them a small “projector” that translates the image features into the language model’s input format. The projector can also shorten the list of image vectors, for instance by averaging groups of neighbours or by letting a few learned “query” vectors summarise the whole scan. Shorter lists are cheaper, but averaging can wash out a small finding. This lecture explains the main kinds of projector and what the experiments say about how much shortening is safe.

## Background: image input to a language model

### Input to a language model

A language model does not read words. It reads a sequence of vectors. A tokeniser cuts the text into pieces (tokens), and an embedding table replaces each token by a learned vector of fixed width, the model’s *hidden dimension* $d_\ell$. For the 2-billion-parameter language models used in this lecture, $d_\ell$ is a few thousand. The transformer then processes the whole sequence with self-attention and per-token MLPs, and predicts the next token. Generation is autoregressive: the predicted token is appended, and the model runs again.

Nothing in this machinery requires the vectors to come from the embedding table. Any vector of width $d_\ell$ placed in the sequence is processed in the same way. This is how images enter: if the encoder’s features can be turned into vectors of width $d_\ell$ that the language model learns to interpret, they can be placed in front of the text, and the model can be trained to write a report *conditioned* on them.

### The LLaVA recipe

Almost every CT vision–language model in this series follows a recipe popularised by LLaVA for natural images. LLaVA itself used a simple linear layer to connect image features into the word embedding space [Liu et al. 2023a, Section 4.1 Architecture]. LLaVA-1.5 found that a two-layer MLP improves on the original linear projection [Liu et al. 2023b, Section 3.3 Scaling the Data and Model, ‘MLP vision-language connector’]. CT-CHAT, for example, is adapted from the LLaVA framework and combines the frozen CT-CLIP encoder, a multimodal projector and a language model [Hamamci et al. 2024b, Developing the CT-CHAT model]. COLIPRI’s report experiments follow the LLaVA framework with a two-layer MLP into Qwen2.5-1B [Wald et al. 2025b, Section 4.1 Classification and report generation]. In the notation of Resolution Meets Reduction (RmR), the study this lecture is built around, the encoder emits $N$ vision tokens, the projector turns them into $M$ projected tokens, with $M = N$ for token-preserving projectors and $M < N$ when compression is applied [Suprijadi et al. 2026, Section 2.1 Overall Architecture], and the projected tokens are prepended to the embeddings of a textual instruction and condition the generation of the report [Suprijadi et al. 2026, Section 2.1 Overall Architecture]:

$$
\underbrace{V \in \mathbb{R}^{D\times H\times W}}_{\text{volume}}
\;\xrightarrow{\;\text{encoder } E\;}\;
\underbrace{X \in \mathbb{R}^{N\times d_v}}_{\text{vision tokens}}
\;\xrightarrow{\;\text{projector } P\;}\;
\underbrace{Z \in \mathbb{R}^{M\times d_\ell}}_{\text{projected tokens}}
\;\longrightarrow\;
\big[\,Z;\ \text{instruction};\ \text{report}\,\big] \;\to\; \text{LLM}.
$$

Training uses the ordinary next-token loss over the report text. Which parts are trained varies. In RmR the encoder stays frozen while the projector and the language model are trained jointly [Suprijadi et al. 2026, Section 2.1 Overall Architecture], the projector fully and the language model through LoRA [Suprijadi et al. 2026, Section 3.3 Training Setup]. LoRA learns small low-rank weight updates instead of changing all weights. A common two-stage schedule first trains the projector alone, so that its outputs land somewhere the frozen language model can use, and only then opens the language model: CT-CHAT’s first stage freezes the language model and trains the projector [Hamamci et al. 2024b, Developing the CT-CHAT model], and RmR’s warm-up first optimises only the projector and then unfreezes the LoRA parameters [Suprijadi et al. 2026, Section 3.3 Training Setup]. NV-Reason-CT departs from the recipe in one respect that matters for comparisons: it fine-tunes encoder, projector and language model jointly [Myronenko et al. 2026, Section 3.6 Supervised fine-tuning].

### Cross-attention and learned queries

Two of the projector families below use cross-attention. In self-attention, every token of a sequence computes a weighted average of all tokens of the same sequence. In cross-attention the averaging tokens and the averaged tokens come from two different sets. Write the set that reads as $L$ query vectors $Q \in \mathbb{R}^{L\times d}$ and the set that is read as the $N$ vision tokens $X$. Each query $q$ scores every vision token with a dot product, turns the scores into weights with a softmax, and returns the weighted average of (linearly transformed) vision tokens:

$$
\alpha_{j} = \frac{\exp\!\big((W_q q)^\top W_k x_j/\sqrt{d}\big)}{\sum_{i=1}^{N}\exp\!\big((W_q q)^\top W_k x_i/\sqrt{d}\big)},
\qquad
\text{output}(q) = \sum_{j=1}^{N} \alpha_j\, W_v x_j .
$$

The output has one vector per query, whatever $N$ is. If the queries are learned queries, trainable parameters that do not depend on the input, then $L$ is a design choice, and cross-attention becomes a compressor: $N$ tokens in, $L$ out. The Perceiver introduced this idea as a small set of latent units that forms an attention bottleneck through which the inputs must pass [Jaegle et al. 2021, Section 1 Introduction]. Flamingo’s Perceiver resampler turns a variable number of image features into a fixed 64 visual outputs [Alayrac et al. 2022, Section 2.1 Visual processing and the Perceiver Resampler], and BLIP-2’s Q-Former uses 32 queries of width 768 [Li et al. 2023a, Section 3.1 Model Architecture].

As a worked example of what the softmax adds, let a query score 64 tokens. 63 of them give the same score, one (a lesion token) scores $\Delta$ higher. The weight on the lesion is $e^\Delta / (e^\Delta + 63)$: $1/64 \approx 0.016$ at $\Delta = 0$ (exactly an average), $0.24$ at $\Delta = 3$, and $0.70$ at $\Delta = 5$ (our arithmetic). A query can therefore concentrate on a few tokens, which an average cannot, but only if training has given it a large enough score margin for what matters. The margin needed for half the weight grows with the number of tokens read, as $\ln(N-1)$: about 4.1 for 64 tokens, 9.5 for 13,824 (our arithmetic).

### Position after the projector

A language model knows the order of its tokens through a positional scheme, today usually rotary position embedding (RoPE), which encodes each token’s index in the sequence. A 3D grid of vision tokens has three indices, not one. Qwen-VL models extend RoPE with separate index components (M-RoPE). RmR maps the axial dimension to the temporal axis of M-RoPE for grid-based projectors, while query outputs, which have no spatial order, fall back to one-dimensional RoPE [Suprijadi et al. 2026, Section 2.5 Language Models]. Positional encoding is the subject of P2.2. Here it matters only because the projector decides whether a spatial position still exists to be encoded.

**In short.** A language model reads a list of number-vectors, one per word piece. An image can be fed to it by turning the image features into vectors of the same size and putting them in front of the text; this is the “LLaVA recipe” that almost every CT model uses. The small module that does the conversion is the projector. Some projectors use “learned queries”: a fixed number of trainable vectors that each look over all image features and take a weighted average, giving more weight to features that match what the query has learned to look for. This lets a long list of image features be summarised into a short one.

## 1. Vision-token counts

**In short.** How many image vectors reach the language model depends on the encoder and on the input size: a few hundred for Merlin, 13,824 for a 3D transformer on a 192³ crop, 65,536 for a slice-wise encoder that keeps 64 slices. A projector can merge neighbouring vectors, for example every 2 × 2 × 2 block into one, which divides the count by 8 but makes each remaining vector stand for a region 8 times larger. The language model’s work grows at least in proportion to the number of vectors, and its attention grows with the square.

### Token grids of the encoders

An encoder’s output is a grid. A 3D vision transformer (ViT) that cuts a $D\times H\times W$ input into $p^3$-voxel patches emits $N = (D/p)(H/p)(W/p)$ tokens. A convolutional encoder emits its last feature map, whose size is the input divided by the network’s total stride. A 2D encoder applied slice by slice emits one in-plane grid per slice. The encoders of this series, in the settings RmR uses, span two orders of magnitude:

| Encoder setting | Input per pass | Output grid | $N$ | Source |
|----|----|----|----|----|
| Primus-1B (3D ViT) | 192³ voxels | 24³ | 13,824 [Suprijadi et al. 2026, Table 1] | RmR Table 1 |
| Primus-4B (four 192³ blocks; 1 mm on CT-RATE, resized on Merlin) | 192³ voxels (four passes) | 4 × 24³ | 55,296 [Suprijadi et al. 2026, Table 1] | RmR Table 1 |
| Curia-8S (2D ViT, 192 slices pooled to 8) | 512² pixels per slice | 8 × 32² | 8,192 [Suprijadi et al. 2026, Table 1] | RmR Table 1 |
| Curia-64S (192 slices pooled to 64) | 512² pixels per slice | 64 × 32² | 65,536 [Suprijadi et al. 2026, Table 1] | RmR Table 1 |
| CT-FM (SegResNet) | 192³ at 1 × 1 × 3 mm | 12³ | 1,728 [Suprijadi et al. 2026, Table 1] | RmR Table 1 |
| Merlin (ResNet152) | 256² × 160 at 1.5 × 1.5 × 3 mm | 8² × 10 | 640 [Suprijadi et al. 2026, Table 1] | RmR Table 1 |
| M3D 3D ViT | 32 × 256 × 256, patch 4 × 16 × 16 | 8 × 16 × 16 | 2,048 [Bai et al. 2024, Section 6.1 Implementation Details] | M3D §6.1 |
| Merlin as released | 224 × 224 × 160 [Blankemeier et al. 2024, Section 4.2 Vision-Language-EHR Model] at 1.5 × 1.5 × 3 mm [Blankemeier et al. 2024, Section 4.2 Vision-Language-EHR Model] | 7 × 7 × 10 | 490 [Blankemeier et al. 2024, Section 4.5 Adapted Tasks] | Merlin §4.5 |

Curia is a 2D encoder: RmR encodes 192 axial slices separately and then applies axial mean pooling to eight axial feature slices [Suprijadi et al. 2026, Section 2.3 Vision Encoders and Input Preprocessing, ‘2.3.2 Vision Encoders’], or to 64 instead of 8 [Suprijadi et al. 2026, Section 2.4 Higher-Resolution Visual Representations, ‘2.4.2 Curia-64S: Denser Axial Feat…] in the Curia-64S setting. That axial mean pooling is already a compression, done before any projector, by a factor of 24 or 3. It is part of the encoder setting, not of the projector, and it is one reason the encoder comparisons in §6 are hard to read.

### Reduction vectors and compression ratios

RmR describes grid compression by a *reduction vector* $\mathbf r = (r_x, r_y, r_z)$: the grid is cut into non-overlapping blocks of $r_x\times r_y\times r_z$ tokens and each block becomes one output token, so the token count falls from $N$ to $M = N/(r_x r_y r_z)$ while the spatial organisation of the grid is kept [Suprijadi et al. 2026, Section 2.2 Vision-Language Projectors, ‘2.2.1 Grid-Based Projectors’], and the compression ratio is $N/M = r_x r_y r_z$ [Suprijadi et al. 2026, Section 2.2 Vision-Language Projectors, ‘2.2.4 Token-Budget Matching’]. For Primus-1B, $\mathbf r = (2,2,2)$ gives $13{,}824/8 = 1{,}728$ tokens, $(3,3,3)$ gives 512 (27×), and $(4,4,4)$ gives 216 (64×). For Curia-64S, $\mathbf r = (2,2,8)$ gives $65{,}536/32 = 2{,}048$. These numbers are exactly RmR’s budgets: 1,728 tokens for every Primus setting [Suprijadi et al. 2026, Table 3] and 2,048 for every Curia setting [Suprijadi et al. 2026, Table 3] of its resolution study. Query-based projectors are compared at the same budget: they use $L = M$ learned queries [Suprijadi et al. 2026, Section 2.2 Vision-Language Projectors, ‘2.2.4 Token-Budget Matching’].

A reduction vector also fixes the physical size an output token stands for. On the running example (a chest scan with a field of view of about 360 × 360 × 250 mm), Primus-1B on the whole volume resized to 192³ gives tokens of $360/24 = 15$ mm in-plane and $250/24 \approx 10.4$ mm axially. After $\mathbf r = (2,2,2)$ each output token summarises a 30 × 30 × 21 mm box. On a lung crop of 192 mm per side, the size RmR names (RmR notes that the lung region of interest fits within a single 192³ block at close to the scan’s original resolution [Suprijadi et al. 2026, Section 4.1 Impact of Resolution and ROI Cropping]), the encoder token is 8 mm and the pooled token 16 mm (our arithmetic). RmR’s Table 1 gives the Primus-4B setting on CT-RATE a field of view of 384 × 192 × 384 mm [Suprijadi et al. 2026, Table 1], so a lung box can exceed 192 mm on two axes, with correspondingly larger tokens in the region-of-interest (ROI) regime. The 8 mm figure is for the stated crop size. A 6 mm nodule occupies $\tfrac{\pi}{6}6^3 / 8^3 \approx 22\%$ of one 8 mm encoder token and 2.8% of one 16 mm pooled token (our arithmetic, treating the nodule as a sphere inside one token). Figure 1 computes these quantities for each setting.

**Figure 1.** Token arithmetic for the encoder settings of this lecture. Choose an encoder setting and a reduction factor per axis. The table gives the encoder grid, the emitted tokens $M$, the compression ratio, the box one emitted token stands for, the input width a ConcatAdapter would need, and the cost of the visual prefix relative to RmR’s 1,728-token budget. The drawing shows the axial plane: encoder tokens as a light grid, the projector’s blocks in blue, and a 6 mm nodule to scale. Fields of view marked “assumed” use the running example. *Try:* Curia-64S with $\mathbf r = (2,2,8)$ and then $(4,4,2)$: both give exactly 2,048 tokens, but one means 22.5 × 22.5 × 31.3 mm boxes and the other 45 × 45 × 7.8 mm (on the assumed field of view). Then compare Primus-1B on the lung crop with $(2,2,2)$ (1,728 tokens of 16 mm) and $(4,4,4)$ (216 tokens of 32 mm).

### Cost of a token

The language model processes the visual prefix and the text together. To first order, in a forward pass over the whole sequence (training, or the prefill that reads the prompt before generation), the work of the per-token layers (projections and MLPs) grows linearly with the sequence length $T$, and the attention scores grow with $T^2$. During generation, each new token attends to the cached prefix at a cost linear in $T$. For a report of a few hundred tokens, the visual prefix dominates both. With 300 text tokens, passing all 13,824 Primus tokens instead of 1,728 makes the sequence $14{,}124/2{,}028 \approx 7.0$ times longer and the attention-score computation about 49 times larger ($6.96^2 \approx 48.5$). At 64× (216 tokens) the sequence is 516 tokens long (our arithmetic). The memory of the KV cache during generation grows linearly with the prefix as well. P2.4 treats these costs exactly. Training cost follows: in RmR, the single longest training run was the uncompressed Primus MLP, at roughly 240 H100 GPU-hours [Suprijadi et al. 2026, Section 3.3 Training Setup].

Compression is therefore useful in two ways. It makes the model cheaper at a given input, and, at a fixed token budget, it lets a larger or finer input be used: effective compression can accommodate higher-resolution inputs while keeping the downstream token count fixed [Suprijadi et al. 2026, Abstract]. §7 examines the second use.

#### Token counts beyond the RmR settings (research level)

The briefing opens Phase 2 with a range of “512–74,088” volumetric tokens. The upper bound traces to the briefing’s own Phase 1 row for Pillar-0, “6×6×6 fine patches (74,088 at 256³)”. 74,088 is $42^3$, but 256/6 is not an integer. Pillar-0’s paper uses 6³ patches on 384³ abdomen–pelvis volumes (256k tokens) and 8 × 8 × 4 patches on 256³ chest volumes (64k) [Agrawal et al. 2025b, Table 7]: the briefing combined the patch size of one setting with the resolution of the other. Pillar-0’s abdomen–pelvis setting thus reaches $64^3 = 262{,}144$ tokens per volume. Among the settings used with a language model in this lecture’s reading set, the largest grid is Curia-64S at 65,536 tokens. BTB3D’s tokeniser, run on 512 × 512 × 241 volumes [Hamamci et al. 2025a, Section 4.2 Radiology report generation from 3D chest CT, ‘Dataset and implementation’] with 16× in-plane and 8× axial compression [Hamamci et al. 2025a, Section 3.1 Model architecture, ‘Encoder with causal 3D convolutions’], gives $32\times32\times31 = 31{,}744$ tokens (our arithmetic. 31 axial positions follow from the windowing, one per 8 slices plus the first), each only 18-dimensional.

## 2. Token-preserving projectors

**In short.** The simplest projector keeps every image vector and only changes its size, with one linear layer or a small two-layer network applied to each vector separately. Nothing is lost and every vector keeps its place in the grid, but the language model must read all of them. In the controlled comparison of §6, this simple projector was never beaten for the 3D encoder Primus.

The four families of projector differ in what they do to the token grid. Figure 2 shows them side by side on one slice of a token grid that contains a single lesion token. The rest of this section and the next three take them in turn.

**Figure 2.** The four projector families on a 16 × 16 slice of encoder tokens (a synthetic scalar per token; real tokens are vectors). The lesion token (pink outline) has value 1.0, the background about 0.2. *MLP* keeps all 256 tokens. *Average pool* replaces each block (blue lines) by its mean, so the lesion’s block becomes a faint grey. *Concatenate* keeps every value but stacks each block into one wider token. *Learned queries* return a short list without spatial order. The amber overlay shows where one query puts its attention, which concentrates on the lesion only when its score margin is large. *Try:* switch between average pool and concatenate at block edge 4, then set the query margin to 0 and to 6.

### Linear and MLP projectors

A token-preserving projector maps each vision token independently. The linear version is

$$
z_i = W x_i + b, \qquad W \in \mathbb{R}^{d_\ell \times d_v}, \quad i = 1,\dots,N,
$$

and the MLP version, RmR’s baseline, inserts a hidden layer and a non-linearity $\sigma$:

$$
z_i = W_2\,\sigma(W_1 x_i + b_1) + b_2, \qquad M = N.
$$

In RmR’s words, an MLP independently maps each of the $N$ vision tokens into the language model’s embedding space [Suprijadi et al. 2026, Section 2.2 Vision-Language Projectors, ‘2.2.3 Token-Preserving Baseline’]. The parameter count does not depend on $N$: for Primus features ($d_v = 864$, as in NV-Reason-CT) and a language model of width 2,560, a single linear layer has $864 \times 2{,}560 + 2{,}560 \approx 2.2$ million parameters, and a two-layer MLP with hidden width 2,560 about 8.8 million (our arithmetic. RmR does not report its MLP’s hidden width).

Three systems of the reading set use this family:

- **Merlin** extracts a 7 × 7 × 10 grid of 2,048-dimensional features and maps them with a single linear adapter layer to width 4,096 [Blankemeier et al. 2024, Section 4.5 Adapted Tasks], then generates text with RadLlama-7B [Blankemeier et al. 2024, Section 4.5 Adapted Tasks]. 490 tokens is short enough that compression is unnecessary.
- **COLIPRI** passes image tokens through a two-layer MLP into Qwen2.5-1B [Wald et al. 2025b, Section 4.1 Classification and report generation].
- **NV-Reason-CT** applies the same idea to a 13,824-token grid: 8 × 8 × 8-voxel patches give a 24 × 24 × 24 grid of 864-dimensional features, which the projector maps to the language model’s 2,560-dimensional space without spatial merging, preserving all 13,824 visual tokens [Myronenko et al. 2026, Section 3.2 Model architecture and volumetric interface]. Each token keeps its grid coordinates, and the language model’s multimodal rotary encoding assigns each visual token explicit depth, height and width indices [Myronenko et al. 2026, Section 3.2 Model architecture and volumetric interface]. The projector gets a learning rate five times the base rate, the encoder one tenth [Myronenko et al. 2026, Section 3.9 Training and implementation details].

BTB3D also connects its discrete tokeniser to the language model with a linear layer into LLaMA 3.1-8B, following the CT-CHAT setup [Hamamci et al. 2025a, Section 4.2 Radiology report generation from 3D chest CT]. Its compression happens inside the tokeniser (§5), not in the projector. The 2026 survey of volumetric models describes Merlin’s design as the conventional route of a single linear adapter with LoRA tuning [Ye et al. 2026, Section 3.3 Multimodal Large Language Models, ‘3.3.2 Vision-Language Interfaces: Projecti…] and reports that MedM-VL found even a simple linear connector can remain competitive when the encoder and training data are well chosen [Ye et al. 2026, Section 3.3 Multimodal Large Language Models, ‘3.3.2 Vision-Language Interfaces: Projecti…].

### The sequence the language model reads

A token-preserving projector does not choose what to keep. Every token reaches the language model with its own position, so a 6 mm nodule that the encoder represents in one 8 mm token is still there, at full strength, in the language model’s input. The selection is left to the language model’s attention, which is trained on the report loss. RmR recommends the token-preserving MLP as the reference when evaluating projectors [Suprijadi et al. 2026, Section 5 Discussion, Limitations & Conclusion]. Its stated reason is empirical, that most reducing projectors do not match it.

The cost is the sequence length of §1. NV-Reason-CT’s language model reads 13,824 visual tokens per volume. With Primus-4B’s four blocks the same projector would pass 55,296. The other three families shorten it.

## 3. Grid-based compression

**In short.** Grid-based projectors cut the grid of image vectors into small blocks, for example 2 × 2 × 2, and turn each block into one vector. Averaging the block is the simplest way, but a small finding that occupies one vector of eight is diluted to an eighth of its strength. Stacking the block’s vectors side by side keeps everything but makes the vectors wider, so the next layer needs many more parameters. A third way, TokenPacker, starts from the average and lets it look back at the original vectors to recover detail. All three keep the grid’s spatial layout.

Write the encoder grid as $X \in \mathbb{R}^{n_x\times n_y\times n_z \times d_v}$ and let $B_b$ be the set of $r = r_x r_y r_z$ tokens in block $b$. Grid-based projectors compute one output per block and then, as RmR implements them, map the result to the language model’s width with an MLP [Suprijadi et al. 2026, Section 2.2 Vision-Language Projectors, ‘2.2.1 Grid-Based Projectors’]. Because the blocks tile the grid, the outputs form a smaller grid with the same layout, and grid positions can still be passed to the language model.

### Average pooling

AveragePool averages the tokens within each block [Suprijadi et al. 2026, Section 2.2 Vision-Language Projectors, ‘2.2.1 Grid-Based Projectors’]:

$$
z_b = \mathrm{MLP}\Big(\tfrac{1}{r}\textstyle\sum_{i\in B_b} x_i\Big), \qquad M = N/r .
$$

It has no parameters of its own. M3D’s “3D spatial pooling perceiver” is this projector, despite its name: the encoder’s output tokens are reshaped into 3D space for pooling, which reduces the token count while retaining the spatial layout, and a series of MLPs then adjusts the embedding dimension [Bai et al. 2024, Section 4.1 Model Architecture, ‘4.1.2 3D Perceiver’]. In M3D, 2,048 tokens of width 768 become 256 [Bai et al. 2024, Section 6.1 Implementation Details] (8×), with 3.1 million parameters in the linear variant and 19.9 million in the MLP variant [Bai et al. 2024, Table 1]. It has no learned queries and no cross-attention, so it is not a Perceiver.

Averaging is linear, and that determines what happens to a feature present in few tokens. If one of the $r$ tokens in a block carries a lesion direction $u$ on top of a shared background $\bar x$, the average is $\bar x + u/r$: the lesion’s contribution is divided by the block size. For $\mathbf r = (2,2,2)$ the factor is 8; for $(4,4,4)$ it is 64. The following MLP can amplify a weak direction only if it can tell it apart from the variation of the background, which a factor of 64 makes hard. Figure 3 plots the factor. ORCA states the clinical version of the argument: a small nodule or a calcified plaque occupies only a few tokens, and a grid cell that averages it into surrounding lung or muscle erases the finding [Liang et al. 2026c, Introduction], and RmR attributes the decline of AveragePool at high compression to the same cause: averaging over large token groups removes fine-grained spatial information that the subsequent projection cannot recover [Suprijadi et al. 2026, Section 4.2 Impact of Token Compression].

**Figure 3.** The weight a few lesion tokens receive in one output token, as the number of tokens merged into it grows from a 2³ block (8) to the whole 24³ Primus grid (13,824), on a log scale. Blue: an average, whose weight is $n_l/n$. Amber: a softmax query whose score for the lesion tokens exceeds that of the others by a margin $\Delta$, weight $n_l e^\Delta/(n_l e^\Delta + n - n_l)$. Our derivation. Real features are vectors and encoder outputs are not linear in content. *Try:* set $\Delta = 0$ (the query becomes an average), then raise it until the amber curve stays above 0.5 at 64 tokens, and see how far it falls at 13,824.

### Concatenation

The ConcatAdapter avoids averaging. Following Qwen3-VL, it concatenates the tokens within each block along the feature dimension, which multiplies the input dimension of the subsequent projection by the block size [Suprijadi et al. 2026, Section 2.2 Vision-Language Projectors, ‘2.2.1 Grid-Based Projectors’]:

$$
z_b = \mathrm{MLP}\big([\,x_{b,1};\,x_{b,2};\,\dots;\,x_{b,r}\,]\big), \qquad [\cdot\,;\cdot] \in \mathbb{R}^{r d_v} .
$$

This is the 3D analogue of the merging used in several 2D VLMs: Qwen2-VL employs a simple MLP after the vision transformer (ViT) to compress adjacent 2 × 2 tokens into one [Wang et al. 2024, Section 2.1 Model Architecture, ‘Naive Dynamic Resolution’], and InternVL 1.5 uses a pixel shuffle to reduce the number of visual tokens to a quarter [Chen et al. 2024f, Section 3.1 Overall Architecture], a space-to-channel reshape usually called pixel *un*shuffle. No information is discarded. The grid becomes coarser and the vectors wider. In 2D the block holds 4 tokens. In 3D a block of the same edge holds 8, and the width grows accordingly. The cost moves into the MLP’s first layer, whose input width is $r\,d_v$: for Primus ($d_v = 864$, the width NV-Reason-CT reports for its Primus encoder, which we assume RmR’s Primus-M shares. ORCA lists 768 dimensions for COLIPRI features [Liang et al. 2026c, Table 1], and RmR does not state the width) that is 6,912 at 8×, 23,328 at 27×, and 55,296 at 64× (our arithmetic). RmR reports that the ConcatAdapter grows from 39.4 million parameters at 8× to 369.2 million at 64×, a 9.4-fold increase despite capping the first hidden dimension [Suprijadi et al. 2026, Section 4.2 Impact of Token Compression]. At 64× the projector has as many parameters as a small language model and is trained from scratch on about 20,000 reports. RmR finds that on Merlin its F1 drops by more than 10 points, for both Primus and Curia [Suprijadi et al. 2026, Section 4.2 Impact of Token Compression] (from 8× to 64× for Primus and from 4× to 64× for Curia), and explains the poor High Res. results the same way: the input dimension and parameter count of the projection scale with the compression ratio [Suprijadi et al. 2026, Section 4.1 Impact of Resolution and ROI Cropping].

OmniCT uses the same operation in 2D: a token-level unshuffle that clusters spatially adjacent $m\times m$ tokens while preserving their spatial relationships [Lin et al. 2026a, Section 2.1 Spatial Consistency Enhancement], to mitigate token explosion for native volume input [Lin et al. 2026a, Section 2.1 Spatial Consistency Enhancement].

### TokenPacker

TokenPacker sits between the two. It constructs a low-resolution query grid by interpolating the encoder grid and uses the original high-resolution features as keys and values [Suprijadi et al. 2026, Section 2.2 Vision-Language Projectors, ‘2.2.1 Grid-Based Projectors’]:

$$
q_b = \mathrm{downsample}(X)_b, \qquad z_b = \mathrm{MLP}\big(q_b + \mathrm{Attn}(q_b,\, X_{B_b},\, X_{B_b})\big).
$$

The downsampled grid provides a coarse summary in the right place. Cross-attention lets each coarse token pull back detail from the fine tokens of its block, with softmax weights instead of the fixed $1/r$: in RmR’s words, each output token aggregates fine-grained information from its corresponding spatial region [Suprijadi et al. 2026, Section 2.2 Vision-Language Projectors, ‘2.2.1 Grid-Based Projectors’]. The output keeps the grid layout. In the original TokenPacker for natural images, the low-resolution point query is updated with high-resolution region details within a local context region [Li et al. 2024a, Section 1 Introduction]: each coarse token attends only to the fine tokens of its own region. RmR’s version differs from the original in one respect: it uses only the final-layer encoder features rather than the multi-layer features of the original implementation [Suprijadi et al. 2026, Section 2.2 Vision-Language Projectors, ‘2.2.1 Grid-Based Projectors’]. The AMOS-MM study (Baharoon and colleagues) extended TokenPacker to 3D by expanding the depth dimension [Baharoon et al. 2025, ¶13].

### Properties of grid compression

In the 2D literature, plain pooling has been proposed as a deliberate choice: DeCo uses 2D adaptive average pooling as a downsampler at the patch level [Yao et al. 2024, Section 4 DeCo: Decoupling Vision Token Compression], on the argument, examined in §4, that queries lose locality.

All three grid projectors keep the topology of the grid: output token $b$ is the region $B_b$, and the language model can receive its 3D coordinates. RmR exploits this with Qwen3-VL’s multimodal rotary position embedding (M-RoPE, a RoPE with separate axes), mapping the axial dimension to its temporal axis for grid-based projectors [Suprijadi et al. 2026, Section 2.5 Language Models]. What they lose differs. Average pooling loses within-block detail by construction. Concatenation loses nothing but needs a projection whose size grows with $r$, and therefore more data. TokenPacker can recover detail where its attention learns to look, at the price of a cross-attention layer.

#### Block alignment and anisotropy (research level)

A grid block has fixed boundaries. A 6 mm nodule centred on a block corner is split across up to eight blocks, each of which contains only part of it. The dilution is then worse than $1/r$ for every block. Pooling with overlapping windows or a learned stride would soften this. None of the studies of the reading set tests it. The reduction vector need not be isotropic, and the settings RmR uses are not: Curia-64S is reduced with $\mathbf r = (2,2,8)$, and Primus-4B with $(4,2,4)$ on CT-RATE and $(4,4,2)$ on Merlin [Suprijadi et al. 2026, Table 3]. The physical token size after pooling is what matters for a lesion of given size, and it depends on the field of view as much as on $\mathbf r$ (Figure 1).

## 4. Query-based compression

**In short.** Query-based projectors replace the grid by a fixed number of learned “query” vectors. Each query looks over all image vectors and takes a weighted average, with weights it computes itself, so it can focus on a small finding anywhere in the scan. The output is a short list whose length does not depend on the scan size. The price is that the list has no spatial layout: no output vector “is” the left lower lobe. A single such layer (attention pooling) is weaker than a stack of several (a Perceiver resampler).

Query-based projectors introduce a fixed set of $L$ learnable tokens that aggregate information from all $N$ vision tokens through cross-attention, decoupling the output length from the spatial resolution of the encoder [Suprijadi et al. 2026, Section 2.2 Vision-Language Projectors, ‘2.2.2 Query-Based Projectors’]. The mechanism is the one of the background section. What varies is the depth and what the queries may attend to.

### Attention pooling

AttentionPool implements the aggregation with a single multi-head cross-attention layer [Suprijadi et al. 2026, Section 2.2 Vision-Language Projectors, ‘2.2.2 Query-Based Projectors’]:

$$
Z = \mathrm{MLP}\Big(\mathrm{softmax}\big(Q W_q (X W_k)^\top/\sqrt{d}\big)\, X W_v\Big), \qquad Q \in \mathbb{R}^{L\times d}\ \text{learned}, \quad M = L .
$$

Each of the $L$ queries reads the whole grid once. RmR cites CT-CHAT for this projector (reference 7 of its paper), and the 2026 survey says that CT-CHAT uses attention pooling [Ye et al. 2026, Section 3.3 Multimodal Large Language Models, ‘3.3.1 Vision Encoders’]. The CT-RATE paper describes it: an attention-pooling layer followed by a two-layer MLP [Hamamci et al. 2024b, Developing the CT-CHAT model], where 256 learned latent queries with multi-head cross-attention compress the encoder’s final-layer features into a fixed-length sequence of image tokens [Hamamci et al. 2024b, Developing the CT-CHAT model]. NV-Reason-CT, describing CT-CHAT, adds that the language model receives this 1D sequence without a depth–height–width grid [Myronenko et al. 2026, Section 2.1 Contrastive and representation-learning methods]. From CT-CLIP’s 13,824 tokens that is a 54-fold compression (our arithmetic).

### The Perceiver resampler

The Perceiver resampler, introduced for Flamingo, stacks several Perceiver layers, each a cross-attention step followed by a two-layer MLP with residual connections, and includes the queries in the key–value sequence, so that queries exchange information [Suprijadi et al. 2026, Section 2.2 Vision-Language Projectors, ‘2.2.2 Query-Based Projectors’]. Layer $\ell$ updates the queries as

$$
\begin{aligned}
Q^{(\ell)\prime} &= Q^{(\ell)} + \mathrm{Attn}\big(Q^{(\ell)},\ [X;\,Q^{(\ell)}],\ [X;\,Q^{(\ell)}]\big),\\
Q^{(\ell+1)} &= Q^{(\ell)\prime} + \mathrm{MLP}\big(Q^{(\ell)\prime}\big),
\end{aligned}
\qquad Z = \mathrm{MLP}\big(Q^{(L_{\text{layers}})}\big).
$$

Compared with attention pooling, the queries are refined in several rounds, so a query can first find a region and then read it more precisely, and they attend to each other, so two queries need not both encode the same dominant structure. RmR evaluates depths of three and six Perceiver layers [Suprijadi et al. 2026, Section 3.4 Hyperparameter Selection], and needed a longer projector-only warm-up for the Perceiver resampler, 25% of the steps instead of 6.25% [Suprijadi et al. 2026, Section 3.3 Training Setup], because preliminary experiments indicated that the standard duration was insufficient [Suprijadi et al. 2026, Section 3.3 Training Setup].

Two CT systems of the reading set use a Perceiver:

- **RadFM** uses a Perceiver module that aggregates a sequence of scans into a fixed number of tokens [Wu et al. 2023a, Section 3.2 Architecture Detail], with a fixed number of learnable queries as the latent array and the visual embedding as the byte array [Wu et al. 2023a, Section 3.2 Architecture Detail]. In the implementation, the Perceiver is a 6-layer transformer decoder with a learnable latent array of size 32 × 5,120, so every image is embedded as 32 tokens of width 5,120 [Wu et al. 2023a, Section 3.3 Training Procedure, ‘3.3.1 Training Details’]. The visual embeddings are then interleaved with the text at image placeholder tokens [Wu et al. 2023a, Section 3.2 Architecture Detail]. A chest CT therefore reaches RadFM’s language model as 32 tokens, not the 64 of the briefing’s matrix.
- **MS-VLM** encodes each slice with a 2D vision transformer (ViT), keeps the \[CLS\] embedding of each slice [Lee et al. 2024, Section 3.1 Model Architecture], mixes the slice sequence with a transformer encoder with Big Bird sparse attention (the Z-former) [Lee et al. 2024, Section 3.1 Model Architecture], and then uses a perceiver resampler and an MLP with ReLU activation [Lee et al. 2024, Section 3.2 Model Training, ‘3.2.3 Training the Bridger Module’] as the bridge (Lee et al. 2024). Its 32 learnable queries, each of width 4,096 [Lee et al. 2024, Section 3.3 Implementation Details, ‘3.3.2 Training Details’], read one vector per slice, not a 3D grid.

### Properties of query compression

Unlike the grid family, the query family has an output length free of the input size: the same $L$ works for 1,728 or 65,536 input tokens, which is what lets a Perceiver absorb a higher-resolution input at a fixed budget (§7). Its weights are also adaptive: as the background section computed and Figure 3 shows, a query whose score margin for a lesion is large enough can give it most of its weight wherever it is. RmR observes the expected consequence: AttentionPool varies comparatively little as compression increases, and so does the Perceiver resampler [Suprijadi et al. 2026, Section 4.2 Impact of Token Compression], which it attributes to the fact that learned queries aggregate information adaptively from the full encoder feature set rather than summarising increasingly large fixed blocks [Suprijadi et al. 2026, Section 4.2 Impact of Token Compression].

The cost is the loss of spatial structure. RmR states it directly: query-based projectors sacrifice the structured spatial topology maintained by grid-based projectors [Suprijadi et al. 2026, Section 2.2 Vision-Language Projectors, ‘2.2.2 Query-Based Projectors’]. Output token 7 is not the left lower lobe. It is whatever the seventh query has learned to collect, and the 3D coordinates of what it collected are not passed on. RmR’s language model accordingly gives query outputs one-dimensional rotary position embedding (RoPE), because they are spatially unstructured [Suprijadi et al. 2026, Section 2.5 Language Models]. A report needs location (“in the right upper lobe”). With queries, location must be encoded inside the query vectors themselves, if it is encoded at all. ORCA’s probes in §5 show that a linear readout cannot recover location from tokens without explicit position, compressed or not.

A query is also not automatically sensitive to small findings. The softmax can concentrate, but it needs a margin of about $\ln(N/n_l)$ to give the lesion half its weight: about 9.5 for one token among 13,824 (our arithmetic). Whether training on reports produces such margins for rare small findings is an empirical question, and the evidence of §6 is mixed: AttentionPool underperforms the other token-reducing projectors, suggesting that a single cross-attention layer may be insufficient [Suprijadi et al. 2026, Section 4.2 Impact of Token Compression].

#### Evidence from natural images (research level)

The projector question was studied for natural-image VLMs before CT, and the results disagree. Flamingo reported that its resampler outperforms a plain Transformer and an MLP [Alayrac et al. 2022, Section 2.1 Visual processing and the Perceiver Resampler], and Idefics2 that Perceiver pooling increases performance by 8.5 points on average while reducing the visual tokens per image from 729 to 64 [Laurençon et al. 2024, Section 3.3 Where are the efficiency gains?, ‘Number of visual tokens’]. On the other side, Honeybee found that abstractors such as the resampler have more difficulty learning spatial understanding tasks than linear projectors [Cha et al. 2023, Section 1 Introduction] and argued that a projector needs both a flexible token count and preserved local context [Cha et al. 2023, Abstract]. DeCo traced how query tokens abstract semantic-level concepts and lose fine-grained attributes and spatial locality [Yao et al. 2024, Section 1 Introduction]. MM1’s large ablation concluded that the image encoder, image resolution and image token count matter substantially, while the connector design is of comparatively negligible importance [McKinzie et al. 2024, MM1: Methods, Analysis \&amp; Insights from Multimodal LLM Pre-training]. RmR’s CT results (§6) resemble MM1’s ranking of factors: on average the encoder matters several times more than the projector. They resemble Honeybee’s warning in that the uncompressed, fully local MLP is the projector hardest to beat.

BLIP-2’s Q-Former is a query projector of another kind: it extracts a fixed number of output features independent of input resolution [Li et al. 2023a, Section 3.1 Model Architecture], and its queries are pretrained on image–text objectives before the language model is attached (Li et al. 2023a). No CT paper of the reading set uses a pretrained Q-Former.

## 5. Content-aware merging and learned tokenisers

**In short.** Content-aware merging and learned tokenisers do not fit the grid-versus-query split. The first merges image vectors by content, for example grouping vectors that belong to the same organ, so that the groups follow anatomy instead of a fixed block pattern, and attaches each group’s position. The second changes the encoder output itself, either with a learned “mixer” network or with a tokeniser that produces a short code sequence designed to reconstruct the scan. These ideas are tested on fewer, less controlled experiments than the projectors of §3–§4.

### Organ-guided merging: ORCA

ORCA is a training-free compressor that is applied to the encoder output before any projector. It starts from one region per token and repeatedly merges neighbouring regions using visual similarity and soft organ-mask guidance [Liang et al. 2026c, ORCA: ORgan-Centroid Aggregation], and represents each merged region by its features while appending a sinusoidal encoding of the region’s 3D centroid [Liang et al. 2026c, ORCA: ORgan-Centroid Aggregation]. The regions follow organ boundaries rather than a block grid, and the position that a query projector discards is reattached explicitly.

ORCA’s evaluation is useful beyond ORCA because it measures what different compressors keep, with probes on the compressed tokens of a frozen encoder. On COLIPRI features, a probe for disease reaches AUROC 0.848 on all 13,824 tokens and 0.850 on a grid average of 27 tokens [Liang et al. 2026c, Table 3]: a 512-fold compression costs nothing on that probe. ORCA explains why: for encoders whose pretraining already read radiology reports, the abnormality signal is redundantly encoded and the disease column is saturated [Liang et al. 2026c, Ablation study, ‘Disease saturation’]. Location is different. Without explicit position, both the grid average and the aggregated tokens sit at the location floor, about 0.25 on COLIPRI; the sinusoidal centroid lifts them to about 0.66 [Liang et al. 2026c, Ablation study, ‘Position access’]. ORCA’s rows reach location R² 0.622 at 27 tokens and 0.677 at 216 [Liang et al. 2026c, Table 3]. The location floor is not caused by compression: the uncompressed tokens sit at it too (0.252 in the row quoted above). ORCA’s reading is that the gap is not missing information but unreadable information [Liang et al. 2026c, Ablation study, ‘Position access’]. The loss from compression shows in other columns of the same table: from 13,824 tokens to a 27-token grid average, size falls from 0.727 to 0.676, density from 0.915 to 0.806, and texture from 0.811 to 0.683, while disease stays at 0.85 (Table 3). For projectors this means that a coarse disease metric cannot detect compression loss, because it is saturated, and that position has to be made readable by an explicit encoding whether or not the tokens are compressed.

ORCA’s report-generation experiment, run on CT-RATE with a single seed [Liang et al. 2026c, Table 6], shows the weakness of the usual metrics, the text-overlap score BLEU and the clinical-efficacy F1 (CE-F1, F1 of findings extracted from the generated report): noise tokens still score BLEU-1 near 0.44, indistinguishable from real compressors [Liang et al. 2026c, Text generation results], and the clinical CE-F1 barely separates compressors, within 0.02 across methods and budgets [Liang et al. 2026c, Text generation results]. Noise tokens reach a CE-F1 of 0.306 [Liang et al. 2026c, Table 6] against 0.470 for a 27-token grid average [Liang et al. 2026c, Table 6].

### The MLP-Mixer projector: Med3DVLM

Med3DVLM replaces the plain MLP by an MLP-Mixer, which alternates a token-mixing MLP across tokens with a channel-mixing MLP within each token [Xin et al. 2025, Section 3.2 Med3DVLM, ‘3.2.2 Multi-modal Projector Pretraining’]. Its encoder (DCFormer) provides 32 semantically rich tokens of width 768 from its final layer and 256 spatially detailed tokens of width 384 from its penultimate layer [Xin et al. 2025, Section 3.2 Med3DVLM, ‘3.2.2 Multi-modal Projector Pretraining’]. Each stream passes through Mixer layers, and the results are concatenated into one sequence of image tokens [Xin et al. 2025, Section 3.2 Med3DVLM, ‘3.2.2 Multi-modal Projector Pretraining’]. If the Mixer layers preserve sequence length, as standard Mixer layers do, the language model receives $32 + 256 = 288$ tokens (our inference. The paper does not state the count). The design choice is explicit: excessively long image token sequences can crowd out text tokens, truncating questions or reports [Xin et al. 2025, Section 3.2 Med3DVLM, ‘3.2.2 Multi-modal Projector Pretraining’].

Med3DVLM’s captioning result on M3D-Cap is large: METEOR 36.42 against 14.38 for M3D-LaMed [Xin et al. 2025, Table 2], but that comparison changes encoder, language model (Qwen2.5-7B against LLaMA-2-7B), and projector together, so the 36.42 is not a projector effect. The paper’s controlled projector ablation holds the encoder (DCFormer-small) and the language model (Qwen2.5-7B-Instruct) fixed [Xin et al. 2025, Table 9]: two MLPs on the two feature streams reach METEOR 15.68 with 16.98 million parameters [Xin et al. 2025, Table 9], two stacked Mixer blocks 36.42 with 47.22 million [Xin et al. 2025, Table 9]. That is a large effect for a projector change, measured once, on a text-overlap metric, with parameter count changing alongside the architecture. The paper is also internally inconsistent: its component-ablation table gives 13.48 without the Mixer [Xin et al. 2025, Table 5], while its text says removing the Mixer gives 23.78 and removing the SigLIP loss 13.48 [Xin et al. 2025, Section 4.4 Ablation Study, ‘4.4.1 Effect of Core Components’]. METEOR is a text-overlap metric. ORCA’s noise-token result shows such metrics (BLEU in its case) can be insensitive to the image. The briefing’s “61.00% R@1” (recall at 1: the share of queries whose correct match ranks first) for Med3DVLM is the image–text retrieval score of the contrastive encoder at 2,000 candidates [Xin et al. 2025, Table 1], not a property of the projector or the VLM.

### Learned tokenisers: BTB3D

BTB3D moves compression into a tokeniser trained to reconstruct the volume. A 3D Haar wavelet first halves the resolution along each axis while retaining the frequency information in sub-bands [Hamamci et al. 2025a, Section 3.1 Model architecture, ‘3D Haar wavelet compression’]. A causal convolutional encoder then brings the total, wavelet included, to 16× in-plane and 8× axially in the 16 × 16 × 8 variant [Hamamci et al. 2025a, Section 3.1 Model architecture, ‘Encoder with causal 3D convolutions’], and the codes are quantised without a codebook: lookup-free quantisation [Hamamci et al. 2025a, Section 3.1 Model architecture, ‘Lookup-free quantization and decoder’] binarises each dimension by its sign [Hamamci et al. 2025a, Section 3.1 Model architecture, ‘Lookup-free quantization and decoder’]. Long volumes are handled with overlapping windows: in each 9-slice window the first token is discarded and the second kept [Hamamci et al. 2025a, Section 3.2 Three-stage training, ‘Stage 2: Overlapping temporal tiling’]. The report generator receives 18-dimensional tokens [Hamamci et al. 2025a, Section 4.2 Radiology report generation from 3D chest CT] through a linear layer into LLaMA 3.1-8B (Hamamci et al. 2025a).

On CT-RATE its 16 × 16 × 8 variant reaches F1 0.258 [Hamamci et al. 2025a, Table 3] against CT-CHAT’s 0.184 [Hamamci et al. 2025a, Table 3], which the paper calls a 40% relative improvement over CT-CHAT [Hamamci et al. 2025a, Section 4.2 Radiology report generation from 3D chest CT, ‘Experimental results’]. The tokeniser’s generation result (Fréchet inception distance, FID, 2.236 for the 8 × 8 × 8 variant [Hamamci et al. 2025a, Table 4] against 9.512 for GenerateCT [Hamamci et al. 2025a, Table 4]) belongs to the other variant and to text-to-CT synthesis, not to report generation. RmR lists BTB3D at 25.8 F1 [Suprijadi et al. 2026, Table 7], but RmR reports published metrics for its CT-RATE baselines [Suprijadi et al. 2026, Table 7]: the 25.8 is BTB3D’s own 0.258, not a re-evaluation under RmR’s protocol, and the briefing’s reading of it as a standardised comparison is not supported.

### Slice composition and expert projection: OmniCT

OmniCT handles 2D slices and 3D volumes in one model. Its volumetric slice composition concatenates adjacent slices along the z axis into locally consistent volumetric units [Lin et al. 2026a, Section 2.1 Spatial Consistency Enhancement]: three consecutive slices become one unit of size 3 × H × W [Lin et al. 2026a, Section 2.1 Spatial Consistency Enhancement], tokenised with patches of 3 × K × K [Lin et al. 2026a, Section 2.1 Spatial Consistency Enhancement], so the encoder sees three slices as three channels. Sinusoidal encodings of depth, height and width [Lin et al. 2026a, Section 2.1 Spatial Consistency Enhancement] are concatenated to every token along the feature dimension [Lin et al. 2026a, Section 2.1 Spatial Consistency Enhancement]. A token unshuffle then merges $m\times m$ neighbouring tokens [Lin et al. 2026a, Section 2.1 Spatial Consistency Enhancement], with $m = 1$ for single slices [Lin et al. 2026a, Section 2.1 Spatial Consistency Enhancement], and the “mixture-of-experts” projection uses one input matrix for slice inputs and one for volume inputs, selected by binary indicators of the input type [Lin et al. 2026a, Section 2.1 Spatial Consistency Enhancement], not by a learned router. The unshuffle is the ConcatAdapter of §3 in two dimensions, applied after position has been attached to every token. OmniCT’s reported scores are on its own benchmark and do not isolate the projector.

## 6. Evidence on projector choice

**In short.** One large study, Resolution Meets Reduction, compares six projectors on four image encoders, two datasets, and up to 64-fold compression, with three repetitions each. For the 3D encoder Primus, no shortening projector matched the simple keep-everything projector. For the slice-wise encoder Curia, one query-based projector (the Perceiver resampler) matched or beat it even at 64-fold compression on one dataset. Averaging was as good as keeping everything at 8-fold compression only for the two weaker convolutional encoders. On average, the choice of encoder mattered about four to six times more than the choice of projector. Smaller studies point the same way but are too small to settle much.

### The controlled study: Resolution Meets Reduction

RmR (Suprijadi and colleagues, 2026) changes one component at a time. It evaluates four encoders, five token-reducing projectors at up to 64× compression alongside a non-reducing MLP baseline, and five instruction-tuned language models of 1.7–4 billion parameters on CT-RATE and Merlin [Suprijadi et al. 2026, Abstract], with three seeds per configuration and about 60,000 A100 and 6,000 H100 GPU-hours in total [Suprijadi et al. 2026, Section 1 Introduction, ‘1.0.2 Encoder, Projector, and Language Model’]. Its design choices determine what the results can mean:

- **Encoders.** (i) Primus-M, a 150-million-parameter 3D transformer pretrained as a masked autoencoder on 2.2 million volumes [Suprijadi et al. 2026, Table 2], (ii) Curia, an 86-million-parameter 2D vision transformer (ViT-B) pretrained with DINOv2 on 200 million slices [Suprijadi et al. 2026, Table 2], (iii) Merlin, a 3D ResNet152 trained contrastively on 25,000 CTs [Suprijadi et al. 2026, Table 2], and (iv) CT-FM, a SegResNet trained with SimCLR on 148,000 CTs [Suprijadi et al. 2026, Table 2]. All are frozen.
- **Data.** CT-RATE with 22,590, 1,530 and 1,564 reports for training, validation and test [Suprijadi et al. 2026, Section 3.1 Datasets], and the Merlin dataset with 19,361, 1,000 and 5,125 cases [Suprijadi et al. 2026, Section 3.1 Datasets].
- **Metric.** Clinical macro F1 of findings extracted from the generated report by a labeler: on CT-RATE, a classifier for 18 pulmonary and cardiovascular abnormalities [Suprijadi et al. 2026, Section 3.2 Evaluation Metrics, ‘3.2.1 Clinical Evaluation’]. On Merlin, a ModernBERT labeller that reaches macro F1 0.957 against GPT-OSS labels [Suprijadi et al. 2026, Section 3.2 Evaluation Metrics, ‘3.2.1 Clinical Evaluation’]. P1.3 discusses what such a metric measures.
- **Training.** Qwen3-VL-2B as the shared language model [Suprijadi et al. 2026, Section 3.3 Training Setup], and the checkpoint with the highest validation F1 is selected [Suprijadi et al. 2026, Section 3.3 Training Setup]. The full hyperparameter search was done on the CT-RATE validation set with Primus-1B at 8× compression [Suprijadi et al. 2026, Section 3.4 Hyperparameter Selection], and no additional tuning was done for other encoders or on Merlin [Suprijadi et al. 2026, Section 3.4 Hyperparameter Selection].

The design limits what any number below can show. The projector comparison is a *validation-set* comparison: Tables 4–6 report validation F1, and the checkpoint was chosen on the same validation F1, which favours every configuration by a similar small amount but adds selection noise to each. The comparison is also tuned for one cell: the authors state that other configurations are lower bounds and comparisons against the development model are confounded with tuning effort [Suprijadi et al. 2026, Section 5 Discussion, Limitations & Conclusion].

### Compression against the uncompressed MLP

Figure 4 plots RmR’s Table 5. Each panel fixes a dataset and an encoder and shows macro F1 against the compression ratio for the five reducing projectors, with the uncompressed MLP as a horizontal band.

**Figure 4.** Clinical macro F1 (validation set, mean ± standard deviation over three seeds) against compression ratio for the five token-reducing projectors of Resolution Meets Reduction, on the lung or body region of interest. Grid-based projectors solid, query-based dashed. The grey band is the uncompressed MLP (mean ± sd). Ratios differ by encoder because grid sizes differ. Primus: 8, 27, 64. Curia: 4, 16, 64. CT-FM: 8, 27. Merlin: 8 only. *Try:* Merlin dataset with Primus, where every compressed point lies below the band, then CT-RATE with Curia, where the Perceiver resampler lies above the MLP mean at all three ratios but inside the band.

The table below condenses the figure: for each encoder and dataset, the uncompressed MLP and the best compressed result at any ratio.

| Dataset | Encoder | MLP (no compression) | Best compressed | Difference |
|----|----|----|----|----|
| CT-RATE | Primus | 48.9 ± 1.1 | 47.3, AveragePool or ConcatAdapter at 8× | −1.6 |
| CT-RATE | Curia | 48.5 ± 0.8 | 49.2, PerceiverResampler at 64× | +0.7 |
| CT-RATE | CT-FM | 35.6 ± 0.6 | 35.6, AveragePool at 8× | 0.0 |
| CT-RATE | Merlin | 32.0 ± 0.9 | 33.0, ConcatAdapter at 8× | +1.0 |
| Merlin | Primus | 49.2 ± 1.0 | 46.4, TokenPacker at 27× | −2.8 |
| Merlin | Curia | 46.3 ± 1.0 | 45.1, PerceiverResampler at 16× | −1.2 |
| Merlin | CT-FM | 28.2 ± 1.5 | 28.7, AveragePool at 8× | +0.5 |
| Merlin | Merlin | 33.2 ± 0.9 | 33.4, AveragePool at 8× | +0.2 |

Values from RmR’s Table 5 [Suprijadi et al. 2026, Table 5], rows as in Figure 4. Differences are our arithmetic. The table shows four patterns.

**Primus.** For Primus the MLP achieves the best overall result on both datasets, 48.9 on CT-RATE and 49.2 on Merlin, and no token-reducing projector matches it [Suprijadi et al. 2026, Section 4.2 Impact of Token Compression]. The loss is small on CT-RATE (1.6 points at 8×) and larger on Merlin, a dataset of 25,494 abdominal CT–report pairs [Suprijadi et al. 2026, Section 3.1 Datasets] whose findings span many organs.

**Curia and the Perceiver resampler.** The Perceiver resampler is the strongest projector for Curia at higher compression and surpasses the uncompressed MLP on CT-RATE at 64×, 49.2 against 48.5 [Suprijadi et al. 2026, Section 4.2 Impact of Token Compression]. On Merlin it is again the best token-reducing projector at 16× and 64× (45.1 and 42.9) but stays below the MLP’s 46.3 [Suprijadi et al. 2026, Section 4.2 Impact of Token Compression]. At 64×, Curia-8S’s 8,192 tokens become 128 (our arithmetic). The 0.7-point gain is within one standard deviation of the MLP’s seed spread.

**Average pooling at 8× and the convolutional encoders.** The briefing states that at 8× AveragePool “matches or exceeds a full-token MLP baseline in 3/4 encoder–dataset configurations”. RmR’s sentence is about the two convolutional encoders only: at 8×, AveragePool is strongest in three of the four encoder–dataset combinations and matches the uncompressed MLP in all four [Suprijadi et al. 2026, Section 4.2 Impact of Token Compression], where the four combinations are CT-FM and Merlin on the two datasets, encoders that yield substantially lower absolute scores than Primus and Curia [Suprijadi et al. 2026, Section 4.2 Impact of Token Compression]. For Primus, the 8× AveragePool loses 1.6 points on CT-RATE and 3.4 on Merlin. Either the convolutional encoders emit few tokens with large receptive fields, so little is lost by averaging them (Merlin’s 640 tokens at 8× become 80), or the weaker encoders leave little detail to lose. The data fit both, and RmR does not separate them.

**Concatenation and attention pooling.** The ConcatAdapter falls fastest as compression increases (Primus on Merlin: 42.6, 35.3, 31.4 at 8×, 27×, 64×), consistent with its parameter growth in §3. AttentionPool is stable across ratios but low: it is the weakest reducing projector at the lowest ratio in 6 of 8 encoder–dataset pairs (for Primus on Merlin, 37.1 at 8× [Suprijadi et al. 2026, Table 5]), and in 9 of the 18 cells of Table 5. At 16× and above the ConcatAdapter is usually lower (our count).

### Effects of encoder, projector, and language model

RmR summarises the size of each factor. (i) Averaged over all projectors and compression ratios, the spread between the best and the weakest encoder is 15.0 F1 on CT-RATE and 16.1 on Merlin [Suprijadi et al. 2026, Section 5 Discussion, Limitations & Conclusion], (ii) averaged over encoders and compression ratios, the difference between the most and least effective projector is 2.35 F1 on CT-RATE and 4.47 on Merlin [Suprijadi et al. 2026, Section 5 Discussion, Limitations & Conclusion], and (iii) excluding one failed run, the language model changes F1 by 2.2–5.3 points for a fixed dataset and encoder [Suprijadi et al. 2026, Section 4.3 Impact of Large-Language Model Choice]. On average the projector matters less than the encoder by a factor of about four to six (3.6 on Merlin, 6.4 on CT-RATE, our arithmetic). Within a single cell the projector can matter much more: for Primus on Merlin at 64×, TokenPacker (43.0) and ConcatAdapter (31.4) differ by 11.6 points.

The language-model comparison also bears on the projector. Qwen3-VL-2B outperforms Qwen3-1.7B in all four settings [Suprijadi et al. 2026, Section 4.3 Impact of Large-Language Model Choice], although the two share a parameter-identical language backbone and the original vision tower is discarded: vision–language pretraining appears to make a language model better at reading projected vision tokens, even from a different encoder. And Gemma-3-4B with Primus on Merlin reproducibly collapses to 20.5 F1 despite performing strongly elsewhere [Suprijadi et al. 2026, Section 4.3 Impact of Large-Language Model Choice]. That cell used TokenPacker at High Res. [Suprijadi et al. 2026, Table 6]. A drop of 28–29 points (20.5 against 48.3 for Qwen3-VL-2B and 49.5 for Qwen3-VL-4B, our arithmetic) from a learning rate carried over from another language model is larger than any projector effect in the study, so one untransferred hyperparameter can outweigh the projector choice.

### Smaller CT studies

**AMOS-MM design-space study.** Baharoon and colleagues trained report generators on 1,287 training cases and used the 400 validation cases as the test set [Baharoon et al. 2025, ¶21], with M3D’s 3D ViT at 32 × 256² [Baharoon et al. 2025, ¶22]. With Phi-3 mini and a frozen language model, M3D’s pooling projector reached GREEN 0.366 [Baharoon et al. 2025, t1] against 0.346 for an MLP [Baharoon et al. 2025, t1] and 0.343 for 3D TokenPacker [Baharoon et al. 2025, t1]. The authors attribute the gain to the projector’s ability to preserve 3D spatial information [Baharoon et al. 2025, ¶28]. (GREEN and RaTEScore are report metrics that compare findings rather than words.) The comparison has one run per configuration, 400 test cases, a projector native to the encoder it was pretrained with, and no stated token count for the MLP and TokenPacker variants. RmR names these limits: the study is constrained to 1,287 training cases and three projectors, one native to the evaluated encoder and thus plausibly favoured [Suprijadi et al. 2026, Section 1 Introduction]. Its other findings fit a small-data regime: a frozen language model performed best, and more tunable parameters were worse [Baharoon et al. 2025, ¶29], and increasing the image resolution decreased every metric [Baharoon et al. 2025, ¶30] for a ViT pretrained at lower resolution. AMOS-MM covers the chest in 30.3% of cases, the abdomen in 99.8% and the pelvis in 86.9% [Baharoon et al. 2025, ¶21], so it is not a chest benchmark.

**M3D’s ablation.** On M3D’s closed-ended visual question answering (VQA), removing spatial pooling (pooling the token sequence in 1D instead) [Bai et al. 2024, Section 6.7 Ablation Study] gives 72.87 [Bai et al. 2024, Table 7] against 74.96 with spatial pooling and an MLP, and 73.50 with a linear layer instead of the MLP [Bai et al. 2024, Table 7]: pooling in 3D, which respects the grid, is about two points better than pooling the flattened sequence, which merges tokens that are neighbours only in raster order. These are single runs without intervals.

#### Test-set comparison with published systems (research level)

RmR’s test-set table reports two of its configurations against published systems. On CT-RATE, Curia-64S with the Perceiver resampler and Gemma-3-4B reaches 49.5 [Suprijadi et al. 2026, Table 7] and Primus-1B with the MLP and Qwen3-VL-2B 49.0 [Suprijadi et al. 2026, Table 7], against 48.0 for AdaRAG-CT [Suprijadi et al. 2026, Table 7]. The 0.5-point difference between the two RmR configurations confounds projector, encoder, resolution, and language model, and the language model was the best one for each dataset [Suprijadi et al. 2026, Table 7], chosen on validation. The briefing’s reading that the compressed configuration “edges out” the uncompressed one is not a projector comparison. On Merlin the order is reversed: the uncompressed Primus MLP reaches 49.0 on the Findings section [Suprijadi et al. 2026, Table 7] and 50.0 on the full report [Suprijadi et al. 2026, Table 7], against 46.8 [Suprijadi et al. 2026, Table 7] and 48.3 [Suprijadi et al. 2026, Table 7] for the Curia Perceiver. The CT-RATE baselines are published values [Suprijadi et al. 2026, Table 7], computed by their authors with their own labellers and protocols. The Merlin and Jolia baselines were re-scored by RmR from their official test-set reports [Suprijadi et al. 2026, Table 7], which makes them comparable. The authors’ own caveat applies to all these numbers: at around 50% precision and recall these systems compare design choices and are not deployable report generators [Suprijadi et al. 2026, Section 5 Discussion, Limitations & Conclusion].

NV-Reason-CT reports a CT-RATE macro-F1 of 0.614 and AUROC 0.871, and a report-derived macro-F1 of 0.592 [Myronenko et al. 2026, Abstract] with all 13,824 tokens. The first two are not report scores: 0.614 comes from generated answers to binary questions and 0.871 from a separate token-probability evaluation [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’], a softmax over the Yes and No logits at the first generated position [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’]. Its report evaluation covers all 3,002 reconstructions [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘5.1.2 CT-RATE report generation’], not RmR’s 1,564 reports. It fine-tunes the encoder, and it trains on about 550,000 instruction examples from 70,111 CT inputs [Myronenko et al. 2026, Abstract]. Its numbers cannot be placed on RmR’s scale, and they say nothing about compression, since it does not compress.

## 7. Allocation of a fixed token budget

**In short.** If the language model may only receive about 2,000 image vectors, there are three ways to spend them: on the whole scan at low detail, on a crop of the relevant organ at higher detail, or on a much finer scan that the projector then compresses harder. In the controlled study, cropping to the lungs (or the body) helped almost always. Feeding a finer scan and compressing it four to eight times harder helped only with the two projectors that can choose what to keep, and on average it hurt. Small findings such as gallstones and kidney cysts gained the most when it worked.

### Three regimes at one budget

RmR’s resolution study holds the number of tokens that reach the language model fixed (1,728 for Primus, 2,048 for Curia) and varies what those tokens cover: the whole volume (Whole), a crop to the region of interest (ROI), or a finer input compressed harder (High Res.):

| Regime | Primus | Curia | Compression |
|----|----|----|----|
| Whole | whole volume resized to 192³, $\mathbf r = (2,2,2)$ | 192 slices pooled to 8, $\mathbf r = (2,2,1)$ | 8× / 4× |
| ROI | anatomy crop resized to 192³, $\mathbf r = (2,2,2)$ | crop, 8 pooled slices, $\mathbf r = (2,2,1)$ | 8× / 4× |
| High Res. | crop on four 192³ blocks (Primus-4B), $\mathbf r = (4,2,4)$ or $(4,4,2)$ | crop, 64 pooled slices (Curia-64S), $\mathbf r = (2,2,8)$ | 32× / 32× |

Settings from RmR’s Table 3 [Suprijadi et al. 2026, Table 3], and all High Res. configurations run at 32× [Suprijadi et al. 2026, Section 4.1 Impact of Resolution and ROI Cropping]. On CT-RATE the region of interest is the bounding box of the five lung-lobe masks from TotalSegmentator, expanded by 4% per axis [Suprijadi et al. 2026, Section 3.1 Datasets]. The idea of the ROI regime is stated in the paper: cropping removes background and irrelevant regions, so the target anatomy is represented at a higher effective resolution within the same input and token budget [Suprijadi et al. 2026, Section 2.3 Vision Encoders and Input Preprocessing, ‘2.3.1 Region-of-Interest Cropping’].

### Cropping

Cropping to the region of interest improves F1 over the Whole baseline in 19 of 20 configurations [Suprijadi et al. 2026, Section 4.1 Impact of Resolution and ROI Cropping], by +3.72 on average for Primus and +1.14 for Curia [Suprijadi et al. 2026, Section 4.1 Impact of Resolution and ROI Cropping]. The authors suggest the difference arises because Curia already operates near native in-plane resolution [Suprijadi et al. 2026, Section 4.1 Impact of Resolution and ROI Cropping]: a 2D encoder applied to 512² slices sees each slice at full resolution anyway, while Primus’s whole-volume input is resized to 192³, about 1.9 mm per voxel in-plane for the running example (our arithmetic), so a crop roughly doubles its effective resolution. For Primus, the gain is larger on Merlin than on CT-RATE, +4.63 against +2.82 [Suprijadi et al. 2026, Section 4.1 Impact of Resolution and ROI Cropping].

The crop has a cost that the metric partly hides. RmR notes that a lung crop suits the closed-set clinical question evaluated, but it also removes anatomy the reference reports describe, which can encourage statements about structures the input no longer contains [Suprijadi et al. 2026, Section 5 Discussion, Limitations & Conclusion]. CT-RATE’s 18 labels are pulmonary and cardiovascular. A finding in the upper abdomen or the thyroid can be in the report and out of the crop, and the labeller will not miss it.

### Higher resolution at higher compression

The High Res. regime gives the projector more input tokens and asks it to compress correspondingly harder: four times more for Primus (8× to 32×) and, since Curia-64S has eight times as many tokens as Curia-8S [Suprijadi et al. 2026, Section 2.4 Higher-Resolution Visual Representations, ‘2.4.2 Curia-64S: Denser Axial Feat…], eight times more for Curia (4× to 32×). On CT-RATE, it does not help Primus [Suprijadi et al. 2026, Section 4.1 Impact of Resolution and ROI Cropping]. The authors interpret this as a ceiling, since a lung crop of about 192 mm already fits one Primus block near the scan’s original resolution [Suprijadi et al. 2026, Section 4.1 Impact of Resolution and ROI Cropping]. For Curia High Res. gives the best CT-RATE result, 49.8 with the Perceiver resampler [Suprijadi et al. 2026, Section 4.1 Impact of Resolution and ROI Cropping], but TokenPacker stays flat (48.3 to 48.5), while ConcatAdapter (48.0 to 46.9) and AttentionPool (46.8 to 44.7) degrade [Suprijadi et al. 2026, Section 4.1 Impact of Resolution and ROI Cropping]. On Merlin, only TokenPacker improves for Primus (46.0 to 48.3) [Suprijadi et al. 2026, Section 4.1 Impact of Resolution and ROI Cropping], and for Curia the Perceiver resampler rises from 44.4 to 49.0 [Suprijadi et al. 2026, Section 4.1 Impact of Resolution and ROI Cropping] and TokenPacker from 44.5 to 46.9 [Suprijadi et al. 2026, Section 4.1 Impact of Resolution and ROI Cropping], while AveragePool, ConcatAdapter and AttentionPool do not benefit [Suprijadi et al. 2026, Section 4.1 Impact of Resolution and ROI Cropping]. Averaged over projectors, a larger input compensated by a higher compression ratio lowers F1 by 1.2 on CT-RATE and 1.1 on Merlin [Suprijadi et al. 2026, Section 5 Discussion, Limitations & Conclusion].

The pattern fits the mechanisms of §3–§4. More input detail is worth something only if the projector can keep it under four to eight times stronger compression. Average pooling cannot: for Primus each output token averages 32 encoder tokens instead of 8. For Curia, average pooling with $(2,2,8)$ simply undoes the finer axial pooling, and RmR notes that for AveragePool, Curia-64S High Res. is equivalent to Curia-8S ROI [Suprijadi et al. 2026, Section 3.5 Experiment Design, ‘3.5.1 Resolution and ROI Cropping’]: both average $2\times2\times24 = 96$ slice patches per output token (our arithmetic), which is why Table 4 marks that cell “= ROI”. Concatenation could, but its projection grows to match. The Perceiver resampler and TokenPacker select with softmax weights (TokenPacker within each block), and they are the only projectors that gain, though not for every encoder: the Perceiver gains for Curia but not for Primus. RmR concludes that exploiting additional input resolution depends on the projector’s ability to aggregate a larger set of encoder tokens under stronger compression [Suprijadi et al. 2026, Section 4.1 Impact of Resolution and ROI Cropping].

### Small findings

The per-finding analysis shows where the High Res. gains come from: the benefits are especially evident for spatially small pathologies [Suprijadi et al. 2026, Section 4.1 Impact of Resolution and ROI Cropping], and renal cysts and gallstones on Merlin benefit significantly [Suprijadi et al. 2026, Section 4.1 Impact of Resolution and ROI Cropping]. This is the case the dilution argument of §3 predicts. On the Merlin dataset, the High Res. setting for Primus resizes the body crop onto 2 × 2 × 1 blocks [Suprijadi et al. 2026, Table 1], a 48 × 48 × 24 token grid instead of 24³: the in-plane token edge halves and the axial edge is unchanged. For an assumed body crop of 400 mm per side, an encoder token is about 16.7 mm in the ROI regime and about 8.3 mm in-plane at High Res. (our arithmetic). After compression to the same 1,728 tokens (8× against 32×) the output tokens have the same physical size. What differs is that each output token is built from finer encoder features, in which a 10 mm gallstone occupies a larger share of a token.

The per-class analysis is reported for High Res. against ROI, not for each compression ratio. No study in the reading set measures, finding by finding, how sensitivity to nodules of a given size falls as $\mathbf r$ grows. ORCA’s location probe (§5) and the dilution arithmetic say what to expect. The experiment that would establish it has not been reported.

#### A budget rule (research level)

Read together, the evidence suggests an order of decisions, each with the caveats above. First choose the encoder, since on average it moves F1 four to six times more than the projector. Then crop to the anatomy the reports describe. This helped in 19 of 20 settings and costs nothing at a fixed budget, but the crop must contain everything the reports mention. Then, if the token budget is binding, prefer moderate compression (4–8×) with average pooling or concatenation over a finer input compressed 32×, unless the projector is a Perceiver resampler or TokenPacker and the target findings are small. Measure the result with an uncompressed MLP as the reference, as RmR recommends, and, following ORCA, with a metric that is not saturated: a location or small-finding measure rather than macro F1 alone.

## 8. Check of the briefing’s specification matrix

**In short.** The research briefing behind this series lists 17 systems with their projectors and token counts. Checked against the papers, most rows are right in outline, but several numbers are wrong or taken from a different setting: (i) RadFM gives 32 image tokens, not 64, (ii) M3D’s “perceiver” is pooling, (iii) one result attributed to M3D comes from another group’s study, and (iv) BTB3D’s score in the controlled study is its own published number, not a re-test.

The table lists, for each system of the briefing’s §2.1 matrix that this lecture covers, the projector and the number of visual tokens the language model receives, as stated in its paper, and what the briefing says where the two differ. Token counts marked “derived” are our arithmetic from stated shapes.

| System | Projector (from the paper) | Tokens to the language model | Briefing, where it differs |
|----|----|----|----|
| Resolution Meets Reduction | MLP; AveragePool, ConcatAdapter, TokenPacker; AttentionPool, PerceiverResampler | 640–13,824 uncompressed (MLP, baseline settings); 64–2,048 compressed; encoder grids up to 65,536 before compression (derived from Tables 1, 3, 5) | “64× (Perceiver)”: every reducing projector runs at 64× where the grid allows; “8× AvgPool” and the 3/4 claim apply to the CNN encoders only (§6) |
| NV-Reason-CT | learned projector, architecture not stated; no merging; encoder fine-tuned | 13,824 | Correct; the 0.614 / 0.871 are binary-question scores (generated answers and first-token probabilities) on 3,002 reconstructions, not report scores, and not comparable to RmR (§6) |
| M3D-LaMed | 3D spatial pooling + MLP (no queries) | 256 | “Spatial Pooling Perceiver” is pooling; the AMOS-MM GREEN values are from Baharoon et al.’s study with Phi-3 mini, not from M3D, which uses LLaMA-2-7B; “19.10% R@1” (recall at 1: the share of queries whose correct match ranks first) is the encoder’s retrieval score |
| Med3DVLM | MLP-Mixer on two encoder streams (32 × 768 and 256 × 384) | 288 if the Mixer preserves length (derived; not stated) | “61.00% R@1” is the contrastive encoder’s retrieval, not the VLM |
| CT-CHAT | attention pooling (256 learned queries) + 2-layer MLP | 256; encoder grid 24³ = 13,824 (derived from the 480 × 480 × 240 input [Hamamci et al. 2024b, Creating the CT-RATE dataset] and 20 × 20 × 10 patches [Hamamci et al. 2024b, Developing the CT-CLIP model]) | “8B ≈ 70B” is half right: the paper selects 70B as outperforming the others in key metrics [Hamamci et al. 2024b, CT-CHAT: Developing a multimodal AI assistant with CT-RATE and CT-CLIP] but also finds that the choice of language model has minimal impact on accuracy [Hamamci et al. 2024b, Discussion] |
| BTB3D | discrete wavelet tokeniser + linear layer | 31,744 (32 × 32 × 31) 18-dimensional codes (derived) | “25.8 in RmR’s standardized evaluation” is BTB3D’s own published 0.258, copied by RmR; FID 9.51 → 2.24 belongs to the 8× variant and to synthesis |
| OmniCT | 3-slice units, 2D token unshuffle, slice/volume projection with fixed routing | not stated | “MoE” routing is a fixed slice/volume indicator, not a learned router |
| MS-VLM | Z-former over slice \[CLS\] tokens, perceiver resampler + MLP | 32 | “Z-Former bridge”: the bridge is the resampler; the Z-former is part of the encoder |
| RadFM | 6-layer Perceiver, 32 latents of width 5,120 | 32 per image | “64 visual tokens”: 32 |
| Merlin (report generation) | single linear layer | 490 (7 × 7 × 10, derived) | not in the briefing’s matrix as a VLM row |
| CheapCT | not a VLM; encoder probes as forecasts | – | “Spearman ρ N/S”: the paper reports ρ = 0.90 on CE-F1 [Liang et al. 2026b, Section 5.1 Forecast agreement] (P1.3) |

Sources for the rows are the claim spans of §2–§6. Seven systems of the briefing’s matrix are not checked here because their interface belongs to a later lecture or their text was not in the reading set for this lecture: MedPruner and Med-2E3 (pruning and slice selection, P2.2), Reg2RG and MedRegion-CT (region tokens, P2.3), and ClinFusion, RadSight, and U-VLM. For U-VLM, RmR lists 41.4 macro F1 on CT-RATE [Suprijadi et al. 2026, Table 7], a published value (Suprijadi et al. 2026).

#### The briefing’s four “operational laws” (research level)

The briefing’s §2.2 condenses the evidence into four laws. Checked against the sources:

1.  *“Moderate compression (8×) is nearly lossless under local spatial pooling.”* True for the two convolutional (CNN) encoders in RmR; false for Primus (−1.6 and −3.4 F1 at 8×) and for Curia on Merlin (−1.3 at 4×, its lowest ratio). The AMOS-MM support is a single-run comparison of a projector native to its encoder.
2.  *“Grid-based projectors degrade sharply under aggressive compression; ConcatAdapter loses more than 10 F1 on Primus and Curia.”* The 10-point loss is on the Merlin dataset, from 8× to 64× for Primus and from 4× to 64× for Curia. On CT-RATE the losses are 4.3 and 5.8 points (our arithmetic from Table 5). TokenPacker’s 35.4 at 27× on CT-FM is correct and is a CT-RATE result.
3.  *“PerceiverResampler resolves the small-lesion dilemma at 32–64×.”* Overstated. The Perceiver is the best reducing projector for Curia at higher compression. On CT-RATE it exceeds the MLP mean at all three ratios (48.7, 48.8, and 49.2 against 48.5, each within one standard deviation of the MLP), and so does AveragePool at 4× (49.0). On Merlin none does. For Primus on Merlin, TokenPacker is better at High Res. No study measures small-lesion sensitivity directly. The gallstone and renal-cyst gains are per-class F1 changes between two input regimes.
4.  *“Fine-tuning depth and hyperparameter transfer depend on dataset scale.”* The AMOS-MM result (frozen language model best) is from 1,287 training cases. The Gemma collapse in RmR is a learning rate carried over from Qwen3-VL-2B, which the authors present as a tuning failure, not as a property of data scale, so the two observations do not support one law.

## 9. Summary

**In short.** Keep all image vectors with a small per-vector network (an MLP) if you can afford it. It is the projector to beat. If you must shorten the sequence, first crop to the anatomy the reports describe, and prefer mild compression. For strong compression, use a projector that can choose what to keep (a multi-layer Perceiver resampler or TokenPacker), and check small findings and locations separately, because the usual scores do not show what compression loses.

**Roles of the projector.** Every CT vision–language model maps encoder features to the language model’s width. Some also shorten the sequence. The four families differ in how they shorten it: not at all (linear or MLP), by fixed blocks (average pooling, concatenation, TokenPacker), by learned queries (attention pooling, Perceiver resampler), or by content (ORCA’s organ-guided merging, learned tokenisers).

**Effect of each family on a small finding.** Averaging divides a feature present in one token of a block by the block size, 8 for 2³ and 64 for 4³. Concatenation keeps it but multiplies the projection’s input width by the same factor, and RmR’s ConcatAdapter grows from 39.4 to 369.2 million parameters. Cross-attention can keep it with a large enough score margin, about $\ln(N/n_l)$, but returns tokens without spatial order unless position is reattached.

**Controlled evidence.** In RmR, on two datasets, four frozen encoders, and three seeds:

- No token-reducing projector matches the uncompressed MLP for Primus.
- For Curia on CT-RATE, the Perceiver resampler matches or slightly exceeds it at every ratio up to 64× (within seed noise), but not on Merlin.
- 8× average pooling is free only for the two convolutional encoders.
- Concatenation degrades fastest, and attention pooling is stable but weak.
- Averaged over the other choices, the encoder matters about four to six times more than the projector, although within one encoder and ratio projectors can differ by more than 10 points.
- At a fixed budget, cropping helped in 19 of 20 settings, while a finer input compressed 32× helped only with the Perceiver resampler and TokenPacker, mainly for small findings.

**Limits of the evidence.** All of this is validation-set macro F1, tuned for one configuration, with labellers whose own errors set a ceiling, and with metrics that ORCA shows can be blind to location and even to the image. There is no direct measurement of how detection of small findings falls with compression.

**In practice.** A defensible default for a new CT report generator: (i) an uncompressed MLP when the encoder emits a few thousand tokens or fewer, (ii) otherwise 4–8× grid compression on an anatomy crop, and (iii) when the budget forces 32× or more, a Perceiver resampler (best for the slice-wise Curia, three or more layers, with a long projector-only warm-up) or TokenPacker (best for Primus on Merlin), since in RmR the choice is Vision Encoder-dependent [Suprijadi et al. 2026, Section 5 Discussion, Limitations & Conclusion]. Compare against the uncompressed MLP, report seeds, and add a location or small-finding test.

## 10. Open problems

- **Small-finding sensitivity against compression.** No study reports, finding by finding and size by size, how detection falls as $\mathbf r$ grows. A synthetic-lesion test (insert nodules of 3–15 mm into normal scans, measure mention rate in the generated report at each ratio) would settle what the dilution arithmetic only predicts.
- **Position after query compression.** RmR’s query outputs receive one-dimensional rotary position embedding (RoPE). ORCA shows that attaching a centroid encoding restores location information in probes. Whether giving Perceiver queries an explicit 3D position (for example the attention-weighted centroid of what each query reads) improves reports has not been tested.
- **Tuning per configuration.** Every RmR configuration other than Primus-1B at 8× on CT-RATE is a lower bound. A study with per-projector tuning, even at reduced scale, would tell whether the MLP’s lead is real or partly a tuning artefact.
- **Encoder factors.** Architecture, objective, pretraining scale, and token count covary across the four encoders. A controlled encoder sweep (one architecture, several token counts) would separate the token count from the rest.
- **Content-adaptive budgets.** All compared projectors use a fixed $M$ per scan. A normal scan and one with ten findings get the same budget. Nested-token approaches from natural images and ORCA-style merging suggest adaptive budgets. None has been evaluated for CT report generation against an uncompressed baseline.
- **Metrics sensitive to compression loss.** Macro F1 over 18 labels and BLEU are nearly blind to location and partly to the image. Laterality, location, and size-aware metrics are needed before projector differences of one or two points can be read.

## 11. Check yourself

1.  Primus emits 13,824 tokens for a 192³ crop. Name a published system that passes all of them to its language model, and the first-order cost relative to passing 1,728.
2.  After a Perceiver resampler, which output token corresponds to the left lower lobe?
3.  A 6 mm nodule fills about 22% of one 8 mm token. What weight does it get after average pooling with $\mathbf r = (2,2,2)$? With $(4,4,4)$?
4.  Curia-64S emits 64 × 32² tokens. With $\mathbf r = (2,2,8)$, how many reach the language model, and at what ratio?
5.  Why does the ConcatAdapter grow from 39.4 to 369.2 million parameters between 8× and 64×?
6.  Does any token-reducing projector beat the uncompressed MLP for Primus in RmR?
7.  How many visual tokens does RadFM give its language model per image?
8.  Gemma-3-4B collapses to 20.5 F1 on one cell of RmR. What does that say about the projector used in that cell?
9.  At a budget of 1,728 tokens, why can a lung crop beat the whole volume while a higher-resolution input does not?
10. ORCA finds disease AUROC 0.848 on 13,824 tokens and 0.850 on 27. Does that show that 512× compression is harmless?
11. What would you need to show that 8× pooling is lossless for small nodules?

Answers

1.  NV-Reason-CT, which maps all 13,824 tokens through a learned projector without merging. With 300 text tokens the sequence is about 7 times longer and the attention scores about 49 times larger than with 1,728 (our arithmetic). RmR’s longest run was its uncompressed Primus MLP, about 240 H100 GPU-hours.
2.  None. Query outputs have no spatial order. Each query collects whatever it has learned to collect from anywhere in the grid, and RmR gives them one-dimensional positions.
3.  As a share of the block’s average, $1/8$ of the token’s lesion signal for $2^3$ and $1/64$ for $4^3$. Measured in volume, 2.8% and 0.35% of the block (our arithmetic, sphere in one token).
4.  $65{,}536/32 = 2{,}048$ tokens, ratio 32× (the High Res. setting of RmR).
5.  It concatenates the $r_x r_y r_z$ tokens of each block, so the first layer’s input width is $r\,d_v$ and grows with the ratio. The input width $r\,d_v$ grows 8-fold from 8× to 64×. RmR reports 39.4 and 369.2 million parameters (9.4-fold). More than 8-fold growth means something besides the input width also grows (the first hidden width up to its cap, or the selected depth). RmR does not say which.
6.  No. For Primus the MLP is best on both datasets (48.9 and 49.2). The best compressed results are 47.3 and 46.4.
7.  32 (a 32 × 5,120 latent array), not the 64 in the briefing.
8.  Nothing. The cell used TokenPacker at High Res. Other language models reach 44–50 there. The collapse is a learning rate carried over from Qwen3-VL-2B, larger than any projector effect in the study.
9.  The crop spends the same tokens on the relevant anatomy at about twice the effective resolution for Primus. The higher-resolution input must be compressed 32× instead of 8×, which only selective projectors survive. For Primus on CT-RATE the lung crop already fits one block at near-native resolution.
10. No. The disease probe is saturated for report-supervised encoders: the signal is redundantly encoded. Location is at the floor (R² about 0.25) without explicit position, with or without compression. The loss from compression shows in size, density, and texture, which the saturated disease metric does not reveal.
11. A per-finding, per-size measurement (for example synthetic nodules of known size inserted into normal scans), at each compression ratio, with the uncompressed MLP as reference, several seeds, and a metric that checks presence, size, and location.

## References

- Agrawal et al. 2025b. Pillar-0: A New Frontier for Radiology Foundation Models. https://arxiv.org/abs/2511.17803
- Alayrac et al. 2022. Flamingo: a Visual Language Model for Few-Shot Learning. https://arxiv.org/abs/2204.14198
- Baharoon et al. 2025. ReXGroundingCT: A 3D Chest CT Dataset for Segmentation of Findings from Free-Text Reports. https://arxiv.org/abs/2507.22030
- Bai et al. 2024. M3D: Advancing 3D Medical Image Analysis with Multi-Modal Large Language Models. https://arxiv.org/abs/2404.00578
- Blankemeier et al. 2024. Merlin: A Computed Tomography Vision-Language Foundation Model and Dataset. https://arxiv.org/abs/2406.06512
- Cha et al. 2023. Honeybee: Locality-enhanced Projector for Multimodal LLM. https://arxiv.org/abs/2312.06742
- Chen et al. 2024f. How Far Are We to GPT-4V? Closing the Gap to Commercial Multimodal Models with Open-Source Suites. https://arxiv.org/abs/2404.16821
- Hamamci et al. 2024b. Generalist Foundation Models from a Multimodal Dataset for 3D Computed Tomography. https://arxiv.org/abs/2403.17834
- Hamamci et al. 2025a. Better Tokens for Better 3D: Advancing Vision-Language Modeling in 3D Medical Imaging. https://arxiv.org/abs/2510.20639
- Jaegle et al. 2021. Perceiver: General Perception with Iterative Attention. https://arxiv.org/abs/2103.03206
- Laurençon et al. 2024. What matters when building vision-language models?. https://arxiv.org/abs/2405.02246
- Lee et al. 2024. Read Like a Radiologist: Efficient Vision-Language Model for 3D Medical Imaging Interpretation. https://arxiv.org/abs/2412.13558
- Li et al. 2023a. BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models. https://arxiv.org/abs/2301.12597
- Li et al. 2024a. TokenPacker: Efficient Visual Projector for Multimodal LLM. https://arxiv.org/abs/2407.02392
- Liang et al. 2026b. When Do Cheap Probes Predict Expensive Training? Probing 3D-CT Encoders for Text Generation. https://arxiv.org/abs/2607.22771
- Liang et al. 2026c. ORCA: ORgan-Centroid Aggregation for Training-Free 3D CT Visual Token Compression. https://arxiv.org/abs/2608.00345
- Lin et al. 2026a. OmniCT: Towards a Unified Slice-Volume LVLM for Comprehensive CT Analysis. https://arxiv.org/abs/2602.16110
- Liu et al. 2023a. Visual Instruction Tuning. https://arxiv.org/abs/2304.08485
- Liu et al. 2023b. Improved Baselines with Visual Instruction Tuning. https://arxiv.org/abs/2310.03744
- McKinzie et al. 2024. MM1: Methods, Analysis &amp; Insights from Multimodal LLM Pre-training. https://arxiv.org/abs/2403.09611
- Myronenko et al. 2026. NV-Reason-CT: 3D Visual Language Model for CT Analysis. https://arxiv.org/abs/2609.27511
- Suprijadi et al. 2026. Resolution Meets Reduction: Efficient Visual Context for 3D Radiology Report Generation. https://arxiv.org/abs/2608.08713
- Wald et al. 2025b. Comprehensive language-image pre-training for 3D medical image understanding. https://arxiv.org/abs/2510.15042
- Wang et al. 2024. Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution. https://arxiv.org/abs/2409.12191
- Wu et al. 2023a. Towards Generalist Foundation Model for Radiology by Leveraging Web-scale 2D&amp;3D Medical Data. https://arxiv.org/abs/2308.02463
- Xin et al. 2025. Med3DVLM: An Efficient Vision-Language Model for 3D Medical Image Analysis. https://arxiv.org/abs/2503.20047
- Yao et al. 2024. DeCo: Decoupling Token Compression from Semantic Abstraction in Multimodal Large Language Models. https://arxiv.org/abs/2405.20985
- Ye et al. 2026. Volumetric Radiology AI in the Era of Multimodal Large Language Models. https://arxiv.org/abs/2608.20549
