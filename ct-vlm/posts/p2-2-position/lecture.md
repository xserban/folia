# Position across the vision–language boundary: 3D positional encoding, 2D/3D fusion and token pruning for CT

Source: https://xserban.github.io/folia/ct-vlm/posts/p2-2-position/ · Version 0.6 (2026-12-07) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Vaswani et al. 2017, Section 3.5 Positional Encoding], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Reading time about 60 minutes at the default depth. This lecture follows Phase 1 (P1.1–P1.3), whose shapes it reuses, and sits beside P2.1 (projectors and compression), P2.3 (region tokens and faithfulness) and P2.4 (inference cost).*

## Introduction

A CT report says where things are. “A 6 mm nodule in the right lower lobe”, “left pleural effusion”, “the mass extends from the hilum to the diaphragm”: side, lobe, and extent are as much a part of the finding as its nature, and a wrong side is a serious error. A vision–language model (VLM) for CT must therefore not only recognise findings but keep track of where in the volume each piece of evidence came from, all the way to the words it writes.

A 3D encoder produces a grid of tokens. NV-Reason-CT’s, which this lecture uses throughout, produces a $24\times24\times24$ grid of 13,824 (P1.1, P1.3). A language model reads a sequence. Somewhere between the two, the grid has to be written out as a line, and a transformer has no built-in notion of where any token sits: it knows only what its positional scheme tells it. This lecture asks what each published design tells it.

**Three families of designs.**

1.  *Give the language model three coordinates.* The grid is kept, and the language model’s own positional encoding receives a depth, height, and width index for every visual token. NV-Reason-CT does this with multimodal rotary position embedding (§2).
2.  *Keep position on the vision side.* The encoder knows the 3D layout, and the language model receives a 1D sequence, from a full grid to a few dozen learned queries. Slice-based models (MedGemma 1.5, MS-VLM, OmniCT) and 2D/3D fusion models (Med-2E3, ClinFusion) belong here (§3, §4).
3.  *Decide which tokens get in.* Pruning removes most visual tokens before or inside the language model, guided by redundancy or by the question. What remains, and which positions it keeps, changes what the model can say about location (§6).

Between them sits a question of where visual information enters the language model at all: only at its input, or at several of its layers (§5). The lecture closes with what has been measured (§7). The papers argue for their architectural choices, but none of those read here reports the controlled comparison that would show whether 3D positions in the language model improve left–right accuracy in CT.

**Running example.** NV-Reason-CT’s grid: a $192^3$ volume at 2 mm spacing, $8^3$-voxel patches, 13,824 tokens of width 864 projected to the language model’s width of 2,560. For drawing, a $6\times 6\times 6$ grid. For rotary embeddings, a head of dimension 128 with RoFormer’s base of 10,000. Real models use other bases and splits, stated where they matter. For slice-based models, MedGemma 1.5’s 85 slices of 256 tokens.

**Related lectures.** How projectors and resamplers compress tokens is the subject of P2.1. Organ- and region-level tokens and tests of whether a model uses its visual tokens at all are P2.3. The memory and compute cost of long visual sequences is P2.4. This lecture uses their quantities where it needs them.

## Background: positional encoding in transformers

**In short.** Self-attention compares every token with every other token, but by itself it ignores their order: shuffle the inputs and each output is shuffled the same way. Position has to be added. The first transformers added a fixed pattern of sine waves to each token. Others learn one vector per position. Most current language models instead rotate parts of each query and key by an angle proportional to the position, so that the comparison between two tokens depends on how far apart they are. For images, the same idea is applied separately along each axis.

This section collects what the rest of the lecture assumes about positional encoding. Readers who know rotary embeddings can skip to §1.

### Self-attention and token order

In self-attention, token $m$ forms a query $\mathbf q_m$ and every token $n$ a key $\mathbf k_n$ and a value $\mathbf v_n$. The output for $m$ is a softmax-weighted average of the values, with weights from the scores $\mathbf q_m^{\top}\mathbf k_n/\sqrt{d}$. Nothing in this computation refers to $m$ or $n$ as numbers. If the input tokens are permuted, the outputs are permuted in the same way, a property called permutation equivariance. A model that should treat “left lung” differently from “lung left”, or a token in the right lung differently from one in the left, needs a positional encoding: some way of making the scores depend on where the tokens are.

### Absolute encodings: sinusoidal and learned

The original transformer adds a vector $\mathbf p_m$ to the embedding of the token at position $m$, built from sines and cosines of geometrically spaced frequencies (Vaswani et al. 2017):

$$
p_{m,2i} = \sin\!\big(m\,\theta_i\big),\qquad p_{m,2i+1} = \cos\!\big(m\,\theta_i\big),\qquad \theta_i = 10000^{-2i/d}.
$$

The fastest pair ($i=0$) completes a cycle every $2\pi \approx 6.3$ positions; the slowest every $2\pi\cdot 10000^{(d-2)/d}$, close to $2\pi \cdot 10{,}000$. Each position thus gets a distinct pattern, and nearby positions get similar ones. A learned positional embedding replaces the formula by a trainable table with one vector per position, which fixes the maximum length at training time. The transformer’s authors found that the two versions produced nearly identical results [Vaswani et al. 2017, Section 3.5 Positional Encoding] and kept sinusoids because they may allow the model to extrapolate to longer sequences [Vaswani et al. 2017, Section 3.5 Positional Encoding]. Vision transformers usually learn one vector per patch of a fixed grid. Brain3D’s depth embedding (§3) is one such table, and OmniCT’s tri-axial embedding (§3) is a sinusoidal one applied along three axes.

Both are *absolute*: they tell the model where each token is, and the model must learn to compare positions itself.

### Rotary position embedding

Rotary position embedding (RoPE) puts position into the score directly: it encodes the absolute position with a rotation matrix and meanwhile incorporates the explicit relative position dependency in self-attention [Su et al. 2021, Section 1 Introduction]. Split the query and key vectors of dimension $d$ into $d/2$ pairs of coordinates and treat each pair as a point in the plane. At position $m$, rotate pair $i$ by the angle $m\theta_i$, with the same frequencies $\theta_i$ as above. For one pair, with $R(\alpha)$ the $2\times 2$ rotation by $\alpha$,

$$
\big(R(m\theta_i)\,\mathbf q^{(i)}\big)^{\top}\big(R(n\theta_i)\,\mathbf k^{(i)}\big) = \mathbf q^{(i)\top} R\big((n-m)\theta_i\big)\,\mathbf k^{(i)} ,
$$

because rotations compose and $R(\alpha)^{\top}=R(-\alpha)$. The score depends on the two positions only through the offset $n-m$. The rest of the lecture relies on this property: under RoPE, what the model can learn about position is what it can learn about *offsets*.

**A decay proxy.** How much does an offset change the score? Take a query and key that are the same vector $\mathbf u$ with all pairs of equal length. Then the rotated score, divided by its value at offset 0, is

$$
\rho(\Delta) = \frac{2}{d}\sum_{i=0}^{d/2-1} \cos(\Delta\,\theta_i).
$$

It is 1 at $\Delta = 0$ and falls, not monotonically, as the fast pairs turn out of phase while the slow pairs still agree. For $d = 128$ and base 10,000 it is 0.97 at $\Delta = 1$, 0.59 at $\Delta = 24$, 0.23 at $\Delta = 576$, and about zero at $\Delta = 13{,}824$, where it oscillates within roughly $\pm 0.2$ (computed in `js/math/position.js`). This proxy is not the attention a trained model produces: learned queries and keys can put their weight on any frequency pair and attend at any offset. It shows what an offset does to an *unlearned* comparison, which is the sense in which RoPE is said to favour nearby tokens. The RoFormer paper proves a related property for its frequencies, a long-term decay, which means the inner-product will decay when the relative position increase [Su et al. 2021, Section 3.3 Properties of RoPE, ‘Long-term decay’].

**Figure 1.** Rotary embedding for a head of dimension 128 and base 10,000. Top: the angle turned by each of the 64 frequency pairs at the chosen offset, wrapped to $[-\pi, \pi]$. Pairs that have turned less than a quarter turn are marked in teal, the others in grey. Bottom: the decay proxy $\rho(\Delta)$ against offset on a log axis, with the offsets of NV-Reason-CT’s grid under raster order (1, 24, 576) and the full block (13,824) marked. At the default offset 576, 22 of the 64 pairs have turned less than a quarter turn and $\rho = 0.23$. *Try:* set the offset to 1, then 24, then 576: the slow pairs barely move while the fast ones wrap round many times.

#### RoPE on images: one axis per group of pairs (research level)

For a 2D or 3D grid, RoPE is usually applied *axially*: the $d/2$ pairs are split into groups, and each group rotates by the token’s coordinate along one axis. With three axes and 64 pairs, roughly a third of the pairs encode $d$, a third $h$, and a third $w$. The score then depends on the three offsets $(\Delta d, \Delta h, \Delta w)$ separately, each through its own group of frequencies. Two consequences follow. Each axis has fewer frequencies, so each axis has less resolution than a 1D sequence of the same head dimension. And which frequencies go to which axis is a design choice: if one axis gets only the fastest pairs, the model can tell small offsets apart on that axis but loses long-range distinctions, and the reverse. The three-axis rotary encoding of NV-Reason-CT’s encoder and the multimodal RoPE variants of §2 are such splits. Heo et al. studied axial and mixed-frequency RoPE for 2D vision transformers and found that RoPE demonstrates impressive extrapolation performance, maintaining precision while increasing image resolution at inference [Heo et al. 2024, Abstract].

#### Extending the context (research level)

A language model trained on sequences up to length $L$ has seen offsets up to $L$ only. Two common methods let it handle longer inputs. *Position interpolation* linearly down-scales the input position indices to match the original context window size [Chen et al. 2023, Abstract]: positions are multiplied by $L/L'$ so that a sequence of length $L' > L$ maps into the trained range. Offsets become fractional, and neighbouring tokens crowd closer together in angle than the model saw in training. *YaRN* rescales the frequencies unevenly: if the wavelength is much smaller than the context size, it does not interpolate; if the wavelength is equal to or bigger than the context size, it only interpolates [Peng et al. 2023, Section 3.2 Loss of Relative Local Distances - "NTK-by-parts" interpolation]. Slow pairs are interpolated, while fast pairs, which encode local order, are left alone. Both matter for long visual inputs: a $24^3$ block alone occupies 13,824 positions under 1D numbering, and MedGemma 1.5’s 85 slices 21,760 (§3).

## 1. Flattening a volume into a sequence

**In short.** A language model reads one token after another. To pass it a CT volume, the grid of visual tokens has to be written out as a line, usually slice by slice and row by row. Neighbours along a row stay neighbours in the line, but a token’s neighbour in the next row lands 24 places further on, and its neighbour in the next slice 576 places further on, in NV-Reason-CT’s 24 × 24 × 24 grid. A language model that only knows each token’s place in the line therefore sees one direction in the body as close and the other two as far apart; which anatomical direction is the close one depends on how the volume is stored. Some models keep three coordinates for every token inside the language model; most keep the 3D layout only inside the vision encoder.

### Raster order

An encoder like NV-Reason-CT’s turns a $192^3$ volume into a $24\times 24\times 24$ grid of 864-dimensional features [Myronenko et al. 2026, Section 3.2 Model architecture and volumetric interface], one per $8^3$-voxel patch. At 2 mm spacing each token covers a 16 mm cube (P1.1). The language model, however, reads a sequence. The usual way to write a $D\times H\times W$ grid as a sequence is raster order: all tokens of the first slice row by row, then the second slice, and so on. Token $(d, h, w)$ gets the sequence index

$$
n(d,h,w) = d\,HW + h\,W + w ,
$$

so $w$ varies fastest. In an axial stack reoriented to a standard frame, which NV-Reason-CT does by reorienting to left–posterior–superior (LPS) orientation and resampling to 2 mm [Myronenko et al. 2026, Section 3.3 Volumetric preprocessing], the three grid axes are the patient’s left–right, anterior–posterior, and craniocaudal directions. Which of them varies fastest depends on how the array is stored, and none of the papers below states it. For illustration we use the layout of an axial stack stored as (slice, row, column): $d$ craniocaudal, $h$ anterior–posterior, $w$ left–right and fastest. A tensor stored in the order of its LPS axes, as medical-imaging libraries commonly do, would instead put left–right first and craniocaudal last, swapping the roles of $d$ and $w$ below. The arithmetic is the same.

**Worked example.** For $H = W = 24$, and with the illustrative layout above, the neighbour one step along each axis sits at sequence offset

| Step in the volume | Physical step | Offset in the sequence |
|:---|:---|---:|
| one token to the side ($w \pm 1$) | 16 mm left or right | 1 |
| one token forward or back ($h \pm 1$) | 16 mm anterior or posterior | 24 |
| one token up or down ($d \pm 1$) | 16 mm cranial or caudal | 576 |

Conversely, the last token of a row ($w = 23$) and the first token of the next row ($w = 0$) are consecutive in the sequence but 23 tokens, 368 mm, apart in the patient. Across a slice boundary, sequence neighbours are a whole slice apart. Raster order keeps one axis local and scatters the other two.

**Figure 2.** A $6\times 6\times 6$ token grid written out in raster order. Pick a token: its six face neighbours are marked in the grid and on the sequence below it. Along $w$ they sit at offset 1, along $h$ at offset 6, along $d$ at offset 36. For NV-Reason-CT’s $24^3$ grid (readout) the offsets are 1, 24, and 576, and the whole volume spans 13,824 positions. *Try:* pick a token at the end of a row and note that its sequence neighbour is on the far side of the patient.

### Raster offsets under a 1D position scheme

A language model sees only what its positional scheme tells it (Background). With one integer position per token and a rotary embedding, the attention between two tokens can depend on their offset $m-n$ through the rotation angles $(m-n)\theta_i$. For RoFormer’s frequencies with head dimension 128 and base 10,000 (Background), the fastest pair turns by one radian per position and the slowest has a wavelength of about 54,400 positions. One way to see what the offsets of the table mean is the decay proxy of Background: the attention logit between two copies of the same vector, rotated to positions $m$ and $m+\Delta$, divided by its value at $\Delta = 0$. It is 0.97 at offset 1, 0.59 at offset 24, and 0.23 at offset 576. At offset 1, all 64 frequency pairs have turned by less than a quarter turn; at offset 576 only 22 have. In the illustrative layout, a 1D model sees a left–right neighbour as the next word, and a craniocaudal neighbour like a word several paragraphs back.

This does not stop a model from learning 3D relations. Attention is computed from learned queries and keys, and a fixed offset such as 576 is a pattern it can learn, just as it learns to look back to the start of a sentence. Two things make it awkward. First, the offset that means “one slice up” is $HW$, so it changes with the grid: 576 for $24^2$ tokens per slice, 1,024 for $32^2$. A relation learned at one input size does not transfer to another. Second, “one slice up” ($\Delta = 576$) and “one slice up and one to the left” ($\Delta = 575$) differ only in the fastest frequencies, while “one slice up” and “one row forward” (24) differ in most of them; nearness in the patient and nearness in the code no longer agree. Both points are arguments. §7 shows that no CT paper we read has compared 1D and 3D positions inside the language model.

### Position in the encoder and position in the language model

A 3D vision transformer has its own positional scheme. NV-Reason-CT’s 3D vision transformer uses three-axis rotary encoding, so inside the encoder every token knows its $(d,h,w)$. NV-Reason-CT’s authors separate this from what happens after the encoder: a common design across language-connected CT systems is to project or resample visual features into a 1D sequence that the language model then consumes alongside text [Myronenko et al. 2026, Section 2.3 Generative CT vision–language models], and some of these models encode 3D geometry inside the vision tower; this should not be confused with carrying the original 3D token coordinates through the language model itself [Myronenko et al. 2026, Section 2.3 Generative CT vision–language models].

The designs in this lecture fall into three groups by where 3D position lives.

1.  **In the encoder and in the language model.** The tokens keep a grid, and the language model’s own positional scheme receives three coordinates per token. NV-Reason-CT does this with multimodal RoPE (§2).
2.  **In the encoder only.** The language model receives a 1D sequence, with or without a grid behind it. If the tokens still correspond to places (a full or pooled grid passed through an MLP), the encoder may have written position into the token contents, and the 1D order carries the rest. If the tokens are learned queries, as with a perceiver resampler or Q-Former (P2.1), no token corresponds to a place. Position survives only as whatever the queries extracted. MS-VLM is an example: its language model receives 32 query tokens (§3).
3.  **On the slice axis only.** 2D encoders see one slice at a time. In-plane position is handled by the 2D encoder, and the depth order of slices is passed by sequence order, slice-index text, or an added depth embedding (§3).

#### Position after spatial merging (research level)

Many interfaces merge neighbouring tokens before the language model (P2.1). Merging $2\times 2\times 2$ blocks of the $24^3$ grid gives a $12^3$ grid of 1,728 tokens with offsets 1, 12, and 144. The geometry is unchanged, only coarser. Pooling to a fixed number of learned queries removes the grid altogether. Merging along one axis only, as OmniCT does by stacking three slices into the channels of one image (§3), changes the depth resolution of the grid but not its in-plane layout. For the positional question what matters is whether the merged tokens still form a grid whose coordinates the language model can be given.

## 2. Multimodal RoPE: three coordinates in the language model

**In short.** Instead of numbering visual tokens one after another, a language model can give each of them several coordinates: a slice (or frame) number, a row, and a column. Multimodal rotary embedding does this by splitting each attention head into groups, one per axis. Text tokens get the same number on all axes, so for text nothing changes. Two side effects matter for CT: a whole volume uses only as many positions as its longest side (24 instead of 13,824), and how the frequencies are shared out between the axes changes what the model can tell apart. NV-Reason-CT passes its 24 × 24 × 24 grid to such a scheme. No paper we read has measured what that gains over plain numbering.

### M-RoPE in Qwen2-VL

Qwen2-VL introduced multimodal rotary position embedding (M-RoPE; later papers write MRoPE) by deconstructing the original rotary embedding into three components: temporal, height, and width [Wang et al. 2024, Section 2.1 Model Architecture, ‘Multimodal Rotary Position Embedding (M-RoPE)’]. The rotary pairs of each head are divided into three sections, and each section rotates by the token’s index along its own axis (Background, axial RoPE). For text inputs, these components utilise identical position IDs, making M-RoPE functionally equivalent to 1D-RoPE [Wang et al. 2024, Section 2.1 Model Architecture, ‘Multimodal Rotary Position Embedding (M-RoPE)’]. For images, the temporal IDs of each visual token remain constant, while distinct IDs are assigned to the height and width components [Wang et al. 2024, Section 2.1 Model Architecture, ‘Multimodal Rotary Position Embedding (M-RoPE)’]; for videos the temporal ID increments for each frame [Wang et al. 2024, Section 2.1 Model Architecture, ‘Multimodal Rotary Position Embedding (M-RoPE)’]. When one modality follows another, position numbering for each modality is initialised by incrementing the maximum position ID of the preceding modality by one [Wang et al. 2024, Section 2.1 Model Architecture, ‘Multimodal Rotary Position Embedding (M-RoPE)’]. The authors note that M-RoPE reduces the value of position IDs for images and videos, enabling the model to extrapolate to longer sequences [Wang et al. 2024, Section 2.1 Model Architecture, ‘Multimodal Rotary Position Embedding (M-RoPE)’]. Qwen2.5-VL kept the scheme and aligned the temporal MRoPE IDs with timestamps [Bai et al. 2025a, Section 2.1 Model Architecture, ‘2.1.2 Native Dynamic Resolution and Frame Rate’] for video (Bai et al. 2025a).

For a CT volume, the natural mapping is depth to the temporal axis and the in-plane axes to height and width, which is what NV-Reason-CT does (below).

**Worked example: the position budget.** Suppose a prompt of 20 text tokens, then NV-Reason-CT’s $24\times24\times24$ block, then the question.

- Under 1D numbering, the text takes positions 0–19, the visual tokens 20 to 13,843, and the first question token is at 13,844.
- Under M-RoPE, the visual block starts at 20 on every axis, its tokens take indices $(20+d, 20+h, 20+w)$ with $d, h, w \in 0..23$, the largest index is 43, and the first question token is at 44 on all three axes.

The volume uses 13,824 positions in the first case and 24 in the second. Two consequences follow. The question sits close to the image in position space, at offset 1 to 24 from every visual token instead of up to 13,824. Under the decay proxy of Background, this is the difference between $\rho \approx 0.6$ and $\rho$ about zero at the far end (at offsets above ten thousand it oscillates within roughly $\pm 0.2$). And the context-length budget of the language model, measured in positions, hardly grows with the image, although its memory cost, measured in tokens, does not shrink at all (P2.4).

**Figure 3.** Positions occupied by a prompt of 4 text tokens, a visual block, and 4 question tokens, under three schemes, on one shared position axis. Grey: text. Slate: the visual block. Ochre: the question. 1D numbering spreads the block over $D\cdot H\cdot W$ positions. M-RoPE gives each token three coordinates (one bar per axis, t, h, and w) and the block spans $\max(D,H,W)$ positions on each. A V2PE-style scheme advances the 1D position by $\delta = 1/16$ per visual token. For the default $6\times6\times6$ block the spans are 216, 6, and 13.5. For NV-Reason-CT’s $24^3$ block they are 13,824, 24, and 864. The number of tokens, and so the memory cost, is the same in all three. *Try:* switch to the CT grid and compare where the question starts.

#### Frequency allocation between axes (research level)

The assignment of pairs to axes is a design choice (Background). With contiguous sections, each axis receives one band of frequencies. In RoPE’s ordering, lower dimensions have higher frequency and tend to capture relative distances and local semantics, while higher dimensions have lower frequency and capture longer-range dependencies [Wei et al. 2025, Section 4 VideoRoPE], and M-RoPE uses different dimensions to model temporal, horizontal, and vertical dimensions sequentially [Wei et al. 2025, Section 4 VideoRoPE]. Since the temporal section comes first, MRoPE places temporal information entirely in high-frequency channels [Qiao et al. 2026, rm2.4 Position Encoder], as the Mr3D-VL authors put it (Qiao et al. 2026). For a CT volume whose depth is mapped to the temporal axis, depth would then be resolved finely over a few slices but wrap around over longer distances, while the last section (width, in Qwen2-VL’s order) gets the slowest pairs.

- *VideoRoPE* reverses the allocation, allocating higher dimensions (lower frequencies) to the temporal axis [Wei et al. 2025, Section 1 Introduction], and interleaves the dimensions responsible for the spatial features [Wei et al. 2025, Section 4 VideoRoPE] to avoid a gap between horizontal and vertical positions (Wei et al. 2025).
- *Qwen3-VL* observed that the original partition results in an imbalanced frequency spectrum [Bai et al. 2025b, Section 2.1 Interleaved MRoPE] and interleaves the t, h, and w components so that each axis is uniformly represented across both low- and high-frequency bands [Bai et al. 2025b, Section 2.1 Interleaved MRoPE].
- *Mr3D-VL*, a brain MRI model, argues that repurposing MRoPE by treating 3D volumes as sequences of 2D slices disrupts the spatial integrity of volumetric data [Qiao et al. 2026, rm2.4 Position Encoder] and proposes a 4D rotary encoding over (time, depth, width, height) [Qiao et al. 2026, rm2.4 Position Encoder]. Its statement that 1D designs cause significant performance drops in tasks requiring visual localisation [Qiao et al. 2026, rm2.4 Position Encoder] is made without a measurement in that paragraph.

For CT none of these choices has been compared: we found no ablation of the frequency split on a volumetric task.

#### Variable increments: V2PE (research level)

A third option keeps one coordinate but makes visual tokens cheap in position space. V2PE uses smaller positional increments for visual tokens than for text tokens [Ge et al. 2024, Section 1 Introduction]: a fraction $\delta < 1$ per visual token and 1 per text token, and during training it employs variable increments [Ge et al. 2024, Section 1 Introduction]. With $\delta = 1/16$, NV-Reason-CT’s block would take $13{,}824/16 = 864$ positions; MedGemma 1.5’s 21,760 tokens, 1,360. The survey reports that Fleming-VL combines pixel unshuffle, a two-layer MLP, and variable visual position encoding so long multi-image sequences occupy less positional space [Ye et al. 2026, Section 3.3 Multimodal Large Language Models, ‘3.3.2 Vision-Language Interfaces: Projecti…]. Unlike M-RoPE, V2PE keeps the raster order and so keeps the offsets of §1 in proportion. It shrinks them uniformly.

### NV-Reason-CT: stated purpose and reported evidence

NV-Reason-CT is the CT model we found that states most explicitly that it passes 3D token coordinates into the language model. (Photon, §6, feeds a native 3D grid to a Qwen2.5-VL decoder with positional indices following Qwen2.5-VL [Fang et al. 2026, Section 3.1 Input Processing and 3D Vision Encoder], which suggests M-RoPE coordinates, but it does not say how the grid axes are mapped.) The projected tokens are serialised for language-model input, accompanied by their original grid dimensions [Myronenko et al. 2026, Section 3.2 Model architecture and volumetric interface], and the language model’s MRoPE uses these dimensions to assign each visual token explicit depth, height, and width indices [Myronenko et al. 2026, Section 3.2 Model architecture and volumetric interface]. Volumetric position is therefore represented both within the visual encoder and during language-decoder self-attention [Myronenko et al. 2026, Section 3.2 Model architecture and volumetric interface]. The language model is Qwen3.5-4B. The paper does not state the frequency split or which grid axis is mapped to the temporal section.

The authors state a purpose for it: this design is intended to support spatially specific interpretation, such as distinguishing left- from right-sided renal lesions, describing craniocaudal extent [Myronenko et al. 2026, Section 2.3 Generative CT vision–language models]. The training data contain the matching supervision, a question family that comprises left/right/bilateral questions, fine anatomical-location questions, and contrastive location yes/no questions [Myronenko et al. 2026, Section 4.2 Data Curation]. The reported measurements are of overall classification: macro-F1 0.6140 using generated binary answers and macro-AUROC 0.8710 [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’] on CT-RATE. The paper reports no comparison with 1D positions and no laterality test, so the effect of MRoPE on left–right accuracy is not known. Since the training data teach laterality directly, a model with 1D positions might also learn it. Separating the two would need the ablation sketched in §9, and the authors agree that controlled ablations are needed to isolate the contributions of the spatial interface [Myronenko et al. 2026, Section 6 Limitations].

## 3. Slice sequences and position on the vision side

**In short.** Many CT language models never build a 3D grid. They read the scan as a stack of 2D images, as a radiologist scrolls through slices, using an image encoder trained on very large collections of 2D pictures. Within each slice the 2D encoder knows left from right; between slices, the order comes from the order of the images in the prompt, from a slice number written as text, or from an extra code added to each slice. Some models compress the whole stack into a few dozen summary tokens, after which no token stands for a place in the body.

### MedGemma 1.5: slices as images in a long prompt

MedGemma 1.5 extends a 2D medical model to volumes. Because the image encoder can only process 2D RGB images, 3D CT and MR volumes were preprocessed to sequences of individual 2D axial images [Sellergren et al. 2026, Section 2.3 Preprocessing, ‘2.3.1 Preprocessing of Volumetric Images’], each rescaled to 896 × 896 pixels and windowed into three channels (P1.1). The number of slices is capped: a maximum of 85 axial slices per query, which amounts to 21,760 vision tokens, to stay below a total of 32K tokens [Sellergren et al. 2026, Section 2.3 Preprocessing, ‘2.3.1 Preprocessing of Volumetric Images’] with the indication and the findings, that is 256 tokens per slice. The vision encoder was frozen, and the language decoder underwent additional pretraining [Sellergren et al. 2026, Section 2.1 Pretraining]. Slice order reaches the language model by the order of the images in the prompt and, at least in the binary evaluation prompts, as text: prompts consisted of the sequence of selected image slices interleaved with slice indices (e.g., SLICE {index}) [Sellergren et al. 2026, Section 3.2 New Multi-Modal Evaluations, ‘3.2.1 Condition Classification from 3D CT and M…].

**Worked example.** With 85 slices at 256 tokens each, the visual part of the prompt is 21,760 tokens, 1.57 times NV-Reason-CT’s 13,824. Under a 1D position scheme, two tokens at the same place in neighbouring slices are 256 positions apart, plus the few tokens of the slice-index text. The tokens of one slice form a contiguous block. A CT-RATE volume resampled to 240 slices, which is how MedGemma 1.5’s CT-RATE evaluation starts, from volumes resampled to 480 × 480 × 240 [Sellergren et al. 2026, Section 3.2 New Multi-Modal Evaluations, ‘3.2.1 Condition Classification from 3D CT and M…], cannot be passed whole: at most 85 of its 240 slices fit.

The survey of volumetric multimodal large language models (MLLMs) groups this design with others that reuse a 2D or video pathway: Med-Gemini reuses Gemini’s video pathway by interpreting CT depth as a temporal dimension [Ye et al. 2026, Section 3.3 Multimodal Large Language Models, ‘3.3.1 Vision Encoders’], and Hulu-Med and Fleming-VL exploit strong 2D encoders, adding token-reduction and positional strategies so long medical image sequences remain manageable [Ye et al. 2026, Section 3.3 Multimodal Large Language Models, ‘3.3.1 Vision Encoders’]. In all of them depth is handled like time in a video.

MedGemma 1.5 is built on Gemma 3, whose 4B model was pre-trained with 32K sequences and scaled up to 128K tokens at the end of pre-training while rescaling RoPE, with a scaling factor of 8 [Team et al. 2025, Section 5.3 Enabling long context], a form of position interpolation (Background). Gemma 3 alternates five local sliding-window attention layers with one global layer [Team et al. 2025, Section 2 Model Architecture], so in most layers a token cannot attend across many slices at all. It also increased the RoPE base frequency from 10k to 1M on global self-attention layers, keeping 10k on the local layers [Team et al. 2025, Section 2 Model Architecture]. A base of 1M leaves the fastest pair ($i = 0$, $\theta_0 = 1$) unchanged and slows all the others, the slow pairs most, so offsets of thousands of positions, such as those between slices 80 apart, rotate the slow pairs less than they would at base 10,000. MedGemma 1.5’s 32K cap equals Gemma 3’s pretraining length, but its report gives a different reason: to keep the memory requirements during training manageable [Sellergren et al. 2026, Section 2.3 Preprocessing, ‘2.3.1 Preprocessing of Volumetric Images’].

### OmniCT: positional codes concatenated to the features

OmniCT unifies slices and volumes in one model built on a SigLIP encoder and Qwen2.5 (Lin et al. 2026a). Three steps prepare a volume.

1.  *Volumetric slice composition.* VSC concatenates adjacent slices along the z axis to construct locally consistent volumetric units [Lin et al. 2026a, Section 2.1 Spatial Consistency Enhancement]: slices $3i-2$, $3i-1$, $3i$ become the three colour channels of one image, so a volume of $D$ slices becomes $\lfloor D/3\rfloor$ images. The 2D encoder, trained on RGB photographs, sees three neighbouring slices as one picture. A single 2D slice is replicated along the channel axis [Lin et al. 2026a, Section 2.1 Spatial Consistency Enhancement], so slices and volumes share a format.
2.  *Tri-axial positional embedding (TPE).* Sinusoidal encodings (Background) are built along the depth, height and width dimensions of the reassembled units [Lin et al. 2026a, Section 2.1 Spatial Consistency Enhancement], and they are concatenated to the features, not added: $\oplus$ denotes concatenating tokens with positional encodings along the feature dimension [Lin et al. 2026a, Section 2.1 Spatial Consistency Enhancement]. Each token thus carries its $(d,h,w)$ as extra channels.
3.  *MoE hybrid projection.* A token-level unshuffle clusters spatially adjacent $m\times m$ tokens [Lin et al. 2026a, Section 2.1 Spatial Consistency Enhancement], and a mixture-of-experts (MoE) hybrid projection (MHP) with slice-specific, volume-specific, and shared matrices, routed by binary indicators for slice and volume inputs [Lin et al. 2026a, Section 2.1 Spatial Consistency Enhancement], maps the tokens into the language model.

Concatenating the position makes it part of each token’s content. The language model then sees tokens in 1D order, and its own positional scheme is the 1D one of Qwen2.5. The 3D coordinate is available only to the extent that the projection keeps it in the token vector. This is the opposite design to NV-Reason-CT’s (§2), where the coordinates enter the attention computation itself.

**Evidence.** OmniCT’s ablation toggles spatial consistency enhancement (SCE: VSC, TPE, and the projection together) and organ-level semantic enhancement (OSE), but keeps VSC and MHP fixed throughout all experiments [Lin et al. 2026a, Section 4.2 Ablation Analysis], so the SCE switch effectively adds or removes TPE. On 3D benchmarks, the baseline starts at 62.17, adding SCE gives 63.68, adding OSE alone 65.37, and both 66.15 [Lin et al. 2026a, Section 4.2 Ablation Analysis]: the positional embedding adds 1.51 points alone and 0.78 on top of OSE, in single runs. The 2D baseline is given as 79.38 in the text [Lin et al. 2026a, Section 4.2 Ablation Analysis] and as 78.68 in Table 1 [Lin et al. 2026a, Table 1]. One of the two is a typo (Lin et al. 2026a).

### MS-VLM: slice summaries and learned queries

MS-VLM reduces each slice further. Each slice passes through a 2D DINO ViT, whose \[CLS\] token is an extra learned token that summarises the whole image, and the \[CLS\] token embeddings from the last layer are concatenated to form a volumetric representation as a sequence of slice-specific features [Lee et al. 2024, Section 3.1 Model Architecture]: one vector per slice. A Z-former, a conventional transformer encoder with BigBird sparse attention [Lee et al. 2024, Section 3.1 Model Architecture], mixes neighbouring slices, with a sliding window of 16 and three random blocks, without global blocks [Lee et al. 2024, Section 3.3 Implementation Details, ‘3.3.2 Training Details’]. It is pretrained by masked embedding modelling, which regresses masked \[CLS\] token embeddings [Lee et al. 2024, Section 3.2 Model Training, ‘3.2.2 Training the Z-former’]. A perceiver resampler with 32 learnable queries of dimension 4096 [Lee et al. 2024, Section 3.3 Implementation Details, ‘3.3.2 Training Details’] then reads the Z-former output and hands 32 tokens to the language model (Vicuna-7B) (Lee et al. 2024).

Position thus lives in two places, and not in the language model: in-plane position inside each slice’s \[CLS\] vector (the 2D ViT had its own positional embedding, and the \[CLS\] token summarises the slice), and depth position inside the Z-former. The language model’s 32 visual tokens are learned queries. The gain is flexibility: the perceiver resampler allows the model to handle 3D medical images of varying slice lengths [Lee et al. 2024, Section 3.1 Model Architecture]. The cost is that a statement such as “right lower lobe” must be read out of 32 summary vectors, each of which may mix any part of the volume. MS-VLM reports on CT-RATE BLEU-4 0.232, ROUGE-L 0.438, METEOR 0.396 and F1 0.261 [Lee et al. 2024, Table 1].

#### Brain3D: an added depth embedding (research level)

A 2D-pretrained encoder can also be given a depth coordinate directly. Brain3D inflates a 2D ViT to 3D (brain MRI) and uses $P_{3D}(z,y,x) = P_{\text{depth}}(z) + P_{\text{spatial}}(y,x)$, where $P_{\text{depth}}$ is learnable and $P_{\text{spatial}}$ reuses pretrained 2D embeddings broadcast along depth [Barone et al. 2026, III-C Model Architecture, ‘III-C 1 3D Vision Encoder via Inflation’]. Its error analysis is the only count of laterality errors in generated reports we found: the most frequent failure mode is laterality inversion (≈ 15% of pathological cases), where morphology is correct but hemispheric positioning is flipped [Barone et al. 2026, IV-F Qualitative Analysis and Interpretability], and the authors conclude that errors stem from positional ambiguity rather than random hallucination [Barone et al. 2026, IV-F Qualitative Analysis and Interpretability]. That is brain MRI, not CT, and there is no comparison with another positional scheme.

## 4. Fusion of 2D and 3D features

**In short.** Some models encode the same scan twice: once as a volume, to see how structures continue from slice to slice, and once as separate slices, with a 2D encoder trained on far more images. The two sets of features are then combined before the language model. How they are combined decides what spatial information survives. One design scores the slices by how relevant they are to the question and keeps a weighted average; another lets each location in a few chosen slices look at the 3D features at the same place above and below it. In both, the ablations show the 3D path adds a few points, measured on reduced data and single runs.

The slice-sequence models of §3 rely on a 2D encoder, pretrained on many more images than any 3D encoder, and lose most of the continuity between slices. Native 3D encoders keep the continuity but were pretrained on far fewer images (P1.2). Fusion designs run both and combine them. Where and how they are combined determines which positions survive.

### Med-2E3: slice scores guided by the question

Med-2E3 encodes the volume twice: the 3D and 2D feature extraction branches independently process these forms, producing complementary features [Shi et al. 2024, II-A Image and Text Feature Extraction]. It uses M3D-CLIP as the 3D vision encoder, SigLIP-256 as the 2D vision encoder, and Phi-3-mini as the LLM, with all volumes resized to 32×256×256 [Shi et al. 2024, III-B Implementation and Training Details], and both connectors are MLPs that modify only the hidden dimensionality without altering the tensor shape [Shi et al. 2024, II-A Image and Text Feature Extraction].

The fusion module, text-guided inter-slice scoring (TG-IS), works slice by slice:

1.  The serialised 1D features of the 3D branch are reshaped into a 3D form, and the features corresponding to slice $j$ are selected [Shi et al. 2024, II-B Text-Guided Inter-Slice Scoring]. This step needs the grid back: the 1D sequence must be reshaped with the right $D\times H\times W$ to know which tokens belong to slice $j$.
2.  The features of each slice from the 3D and 2D representations are concatenated and averaged [Shi et al. 2024, II-B Text-Guided Inter-Slice Scoring] into one vector $\mathbf z^j$.
3.  The relevance of slice $j$ is the dot product between the slice’s features and the textual features [Shi et al. 2024, II-B Text-Guided Inter-Slice Scoring], $s_r^j = \mathrm{MLP}(\mathbf z_T)\cdot \mathbf z^j$, and a softmax over slices turns these into scores $s^j$.
4.  The 2D features are aggregated based on the attention scores [Shi et al. 2024, II-C 2D-Enhanced 3D Features], $\mathbf z_{2D} = \sum_j s^j \mathbf z_{2D}^j$, and the aggregated 2D features are concatenated with the 3D features [Shi et al. 2024, Figure 2] before the language model.

For position, step 4 matters. Each $\mathbf z_{2D}^j$ is the token map of one slice, so the weighted sum keeps the in-plane layout of the 2D tokens but adds the slices together: the depth of what it contains is gone. What reaches the language model from the 2D branch says *what* the relevant slices show and *where in the slice*, not *which slice*. The 3D branch, a sequence of M3D-CLIP tokens in 1D order, still carries the full layout. TG-IS is in effect a question-dependent pooling over depth (the evidence below compares it with plain pooling).

**Evidence.** Two ablations on CT-RATE, on a sampled subset of the training data with the official test splits intact [Shi et al. 2024, III-A Datasets and Evaluation Metrics]. Against single encoders, report-generation BLEU is 26.44 with the 3D branch only, 24.06 with the 2D branch only and 29.96 with both [Shi et al. 2024, Table in III-C State-of-the-art Performance on Public Benchmarks]. Against other ways of weighting slices, max pooling gives 27.36, average pooling 28.56, a Gaussian weighting 27.09 and random weights 27.93 [Shi et al. 2024, Table in III-C State-of-the-art Performance on Public Benchmarks], against 29.96 for TG-IS (Shi et al. 2024). The scores also differ by question type: phase-related questions exhibit more extreme attention scores than organ-related questions [Shi et al. 2024, III-F Case Study]. Each comparison is a single run. On CT-RATE’s multiple-choice visual question answering (VQA) all variants lie between 83.12 and 85.36% accuracy.

### ClinFusion: local cross-attention anchored on a few slices

ClinFusion builds on Qwen3-VL and adds specialist encoders to its vision transformer. Its fusion operator, CaSL (cascade spatial-aware locality), is local cross-attention: each token $j$ of the base (Qwen ViT) feature map is a query, and the keys and values are extracted from the local neighbourhood centred at the same spatial location $j$ within the second feature map [Yuan et al. 2026b, Section 4.1 Architecture, ‘4.1.1 Perception with Compositional Vision Encoders’]:

$$
\mathbf o_j = \mathrm{softmax}\!\left(\frac{\mathbf q_j \mathbf K_j^{\top}}{\sqrt{D}}\right)\mathbf V_j,\qquad \mathbf K_j, \mathbf V_j \in \mathbb R^{k^2\times D}.
$$

Because each query sees only its $k\times k$ neighbourhood, the local extraction enforces a strong spatial inductive bias and reduces the cost from quadratic in $N$ to linear [Yuan et al. 2026b, Section 4.1 Architecture, ‘4.1.1 Perception with Compositional Vision Encoders’]. The operator uses position without encoding it: it pairs features *at the same place*, which requires all feature maps to be resized to the base grid. The base representation always supplies the queries: the operator is asymmetric and left-associative, and the left operand always serves as the query [Yuan et al. 2026b, Section 4.1 Architecture, ‘4.1.1 Perception with Compositional Vision Encoders’].

For volumes, ClinFusion runs a native 3D encoder and a 2D path in parallel. $S = 4$ anchor slices are used, identically at training and inference [Yuan et al. 2026b, Section 4.1 Architecture, ‘4.1.2 2D-Anchored Native 3D Volumetric Understanding’], sampled at random from the volume. The 3D encoder (PE-3D) processes volumes at $32\times 256\times 256$ with a patch size of $8^3$ [Yuan et al. 2026b, Section 4.6 Implementation Details], giving a 3D feature map 4 tokens deep. The depth-aware variant of CaSL lets each anchor token attend to a patch spanning a $k\times k$ spatial area across the full depth [Yuan et al. 2026b, Section 4.1 Architecture, ‘4.1.2 2D-Anchored Native 3D Volumetric Understanding’] of that map, with $k = 3$ for DINOv2 and the native 3D encoder, and $k = 5$ for ConvNeXt [Yuan et al. 2026b, Section 4.6 Implementation Details]. The language model therefore receives four 2D token maps, each enriched with what lies above and below it. In-plane position is kept by construction, depth only through the four anchors and the four-deep 3D map.

**Evidence.** Switching the 3D encoder off at inference, so that the model sees only the sparse slices, lowers the average 3D VQA score by 3.0 points (65.8 to 62.8) and the average 3D report F1 by 4.0 points (15.7 to 11.7) [Yuan et al. 2026b, Section 2.4 Design Analysis, ‘2.4.2 Ablation Studies on Architectural Design’], most on CT-RATE open VQA (63.6 to 56.4) and CT-RATE report F1 (20.3 to 15.5) [Yuan et al. 2026b, Section 2.4 Design Analysis, ‘2.4.2 Ablation Studies on Architectural Design’]. The ablation removes a path the model was trained with, so it measures how much the trained model relies on it, not what training with it gains, and it uses a subset of the training data and of the 3D evaluation data [Yuan et al. 2026b, Section 2.4 Design Analysis, ‘2.4.2 Ablation Studies on Architectural Design’].

### RadSight and Med3DVLM: designs grouped with fusion

**RadSight** is sometimes described as a 2D/3D fusion model. It uses two encoders, but for different inputs: 2D inputs such as chest X-rays go through SigLIP-NaViT with a two-layer MLP [Liu et al. 2026a, C.2 Model Architecture Details], while for CT the deepest stage of a PlainConvUNet encoder is projected, flattened into a 1D token sequence, and mapped into the LLM space through a two-layer MLP [Liu et al. 2026a, C.2 Model Architecture Details], and visual tokens from either encoder are substituted into placeholder positions in the input sequence [Liu et al. 2026a, C.2 Model Architecture Details]. A CT volume passes through the 3D encoder only. The paper does not say which position IDs the flattened 3D tokens receive in Qwen3-VL.

**Med3DVLM** fuses two depths of one 3D encoder. DCFormer, its encoder, is built from decomposed 3D convolutions. It outputs semantically rich features (32 tokens) from its final layer and spatially detailed features (256 tokens) from its penultimate layer [Xin et al. 2025, Section 3.2 Med3DVLM, ‘3.2.2 Multi-modal Projector Pretraining’], combined by an MLP-Mixer, which alternates a token-mixing MLP and a channel-mixing MLP [Xin et al. 2025, Section 3.2 Med3DVLM, ‘3.2.2 Multi-modal Projector Pretraining’]. A token-mixing MLP has one weight per token index, so it fixes the token order and, in effect, learns what each position means. The price is that the number of tokens cannot change. The projector ablation, with DCFormer-small and Qwen-2.5-7B fixed, is large: with the same low–high hybrid inputs, two MLP layers give METEOR 15.68 and two MLP-Mixer layers 36.42 [Xin et al. 2025, Table 9], with about three times the projector parameters (17 M against 47 M), on M3D-Cap report generation (P2.1 discusses projectors).

#### Fusion and position compared (research level)

| Design | What reaches the language model | In-plane position | Depth position |
|:---|:---|:---|:---|
| Med-2E3 | 3D tokens (1D order) + one slice-weighted 2D token map | 3D tokens and the 2D map | 3D tokens only; averaged out of the 2D map |
| ClinFusion | 4 anchor slices of fused 2D tokens | kept (fusion pairs features at the same place); position IDs not stated, Qwen3-VL’s default MRoPE would give in-plane and frame indices | 4 anchors plus a 4-deep 3D map seen by each anchor |
| RadSight (CT) | flattened 3D tokens | in the encoder; position IDs in Qwen3-VL not stated | in the encoder; not stated |
| Med3DVLM | 32 + 256 mixed tokens | token-mixing weights fix the order | as in-plane |

None of the four describes passing the volume’s depth coordinate to the language model. The 1D statement is safe for Med-2E3 (Phi-3-mini) and Med3DVLM (Qwen2.5-7B). RadSight and ClinFusion run on Qwen3-VL, whose native scheme is MRoPE, and neither says which indices the fused or flattened tokens receive.

## 5. Entry points of visual tokens into the language model

**In short.** The simplest design puts the visual tokens in front of the text, as if they were words of a prompt, and lets every layer of the language model look at them. Other designs keep them out of the sequence and let the language model consult them through extra attention layers, or add visual features directly into the hidden states of several layers. Where the image enters decides whether the visual tokens get positions in the language model at all, and how much of the image’s fine detail reaches the deeper layers.

### Prefix input: visual tokens in the prompt

In the prefix design, used by LLaVA, the projected visual tokens are placed in the input sequence, before or between text tokens, and the language model treats them like any other tokens. LLaVA applies a trainable projection matrix to convert the visual features into language embedding tokens [Liu et al. 2023a, Section 4.1 Architecture]. Every layer can attend to the visual tokens, and their positions come from the language model’s own scheme (§1–§2). All designs in §3 and §4 enter the language model as a prefix, and so does NV-Reason-CT. ClinFusion in addition uses Qwen3-VL’s multi-layer injection (below). The cost is length: every visual token occupies a place in every layer’s attention and in the key–value cache, the stored keys and values reused at each generation step (P2.4).

### Gated cross-attention: visual tokens outside the sequence

Flamingo kept visual features out of the sequence. Its authors freeze the pretrained LM blocks, and insert gated cross-attention dense blocks between the original layers, trained from scratch [Alayrac et al. 2022, Section 2.2 Conditioning frozen language models on visual representations]. Text tokens attend to a fixed number of visual tokens produced by a Perceiver Resampler [Alayrac et al. 2022, Section 2 Approach]. The gate multiplies the output of a newly added layer by $\tanh(\alpha)$, where $\alpha$ is a layer-specific learnable scalar initialised to 0 [Alayrac et al. 2022, Section 2.2 Conditioning frozen language models on visual representations], so at the start of training the model is the unchanged language model (Alayrac et al. 2022). Position then lives entirely on the vision side: the language model’s positional scheme never sees the visual tokens.

Brain3D is a prefix design that borrows the gate: its visual tokens are concatenated before the prompt and report tokens [Barone et al. 2026, III-D Staged Vision-Language Alignment, ‘III-D 2 Phase 2A: Projector Warmup (Supervised G…], scaled by a learnable scalar gate that modulates the strength of visual conditioning [Barone et al. 2026, III-C Model Architecture, ‘III-C 3 Vision-Language Projection’].

### Multi-layer injection

A third family adds visual features to the hidden states of several layers. DeepStack observed that large multimodal models normally feed all visual tokens into the first layer and instead stacks the visual tokens into $N$ groups and feeds each group to its aligned transformer layer from bottom to top [Meng et al. 2024, Abstract], infusing them into the first and middle layers [Meng et al. 2024, Figure 1] through a residual connection (Meng et al. 2024). The groups are added to the hidden states of a smaller set of visual tokens that sit in the sequence, so the sequence stays short while more visual detail reaches the model. Qwen3-VL uses a variant: it selects features from three levels of the vision encoder and adds them to the hidden states of the first three LLM layers [Bai et al. 2025b, Section 2.2 DeepStack]. In both, the injected features land on tokens that already have positions, so the positional scheme is unchanged. ClinFusion runs its fusion on these injected features as well: CaSL Fusion is fully compatible with and designed to leverage this deep fusion paradigm [Yuan et al. 2026b, Section 4.1 Architecture, ‘4.1.1 Perception with Compositional Vision Encoders’].

### U-VLM: injection in a CT report generator

U-VLM applies the idea to CT report generation. Following U-Net skip connections and DeepStack, it injects features from each encoder stage into specific language model layers [Shi et al. 2026, Section 2.2 Multi-Layer Visual Injection], with deep encoder stages going to early language layers and shallow stages to later ones [Shi et al. 2026, Figure 1]. The injected features enrich the hidden states at the vision token positions [Shi et al. 2026, Section 2.1 Progressive Training]. The ablation separates injection from the training curriculum. Injection raises BLEU-mean from 0.303 to 0.349 on CT-RATE while F1 stays at 0.415 → 0.414 [Shi et al. 2026, Section 3.2 Results]. The curriculum moves F1, which falls to 0.292 without segmentation pretraining and 0.238 without classification pretraining [Shi et al. 2026, Section 3.2 Results]. Injection thus improved the wording of reports more than their findings, in one run. The decoder is a 0.1B model trained from scratch, so the result says little about injection into a large pretrained language model.

#### Injection depth and position (research level)

For position, the three designs differ as follows. With a prefix, visual tokens pass through every layer of the language model and their positions enter every attention computation. A laterality relation can be built up over many layers. With cross-attention, the language model never assigns positions to visual tokens, so laterality must already be in the visual features. With multi-layer injection, features from several encoder stages, including early ones that keep more spatial detail, reach the language model directly, on tokens whose positions are those of the prefix.

## 6. Token pruning

**In short.** A CT volume yields many more visual tokens than a language model needs, and neighbouring slices repeat much of the same anatomy. Pruning keeps only some tokens, chosen by how much attention they receive, by how similar they are to their neighbours, or by how relevant they look to the question. Keeping 5% of NV-Reason-CT’s 13,824 tokens leaves 691. The kept tokens can keep their original positions, so the language model still knows where they came from, or be renumbered, in which case the gaps disappear and with them part of the layout.

### Cost and redundancy

The cost of a layer has a part proportional to the number of tokens $n$ (projections, MLP) and a part proportional to $n^2$ (attention scores). Keeping a fraction $f$ of the visual tokens cuts the first part to $f$ and the second to $f^2$ for the visual block: at $f = 0.05$, to 5% and 0.25%. For 13,824 tokens this leaves 691; for MedGemma 1.5’s 21,760, 1,088. The key–value cache (the stored keys and values of earlier tokens, reused at every generation step) shrinks in proportion (P2.4).

Redundancy is the other reason: MedPruner’s authors note that current architectures suffer from massive anatomical redundancy due to the direct concatenation of consecutive 2D slices [Liu et al. 2026c, Abstract].

### General pruning methods

- *FastV* starts from the observation that, on image captioning, within the deep layers (after layer 2) of LLaVA 1.5, image tokens garner an average attention score that amounts to only 0.21% of the score attributed to system prompts [Chen et al. 2024d, Section 1 Introduction]. It prunes $R\%$ image tokens after layer $K$ [Chen et al. 2024d, Figure 5], ranked by the attention they receive. On LLaVA-1.5-13B 50% of image tokens can be filtered out after layer 2 [Chen et al. 2024d, Section 1 Introduction] without a loss in average performance (Chen et al. 2024d).
- *ToMe* (token merging) merges similar tokens inside a vision transformer instead of dropping them, and focuses on matching rather than clustering, since matching leaves most of the tokens unmerged [Bolya et al. 2022, Section 3 Token Merging, ‘Bipartite Soft Matching’].
- *SparseVLM* is a text-guided, training-free [Zhang et al. 2024b, Abstract] method that selects relevant text tokens as raters of visual tokens and prunes redundant visual tokens with a recycling mechanism [Zhang et al. 2024b, Section 1 Introduction], so the kept set depends on the question (Zhang et al. 2024b).

### Pruning for CT

**MedPruner** is designed for slice-based models such as MedGemma 1.5 and works at two levels: an inter-slice anchor-based filtering module to eliminate slice-level redundancy, followed by a dynamic information nucleus selection that compresses tokens by cumulative attention weights [Liu et al. 2026c, Abstract]. The slice filter starts by setting the first slice of the volume as the starting anchor [Liu et al. 2026c, Section 2.2 Inter-slice Anchor-based Filtering] and keeps a later slice when it differs enough from the current anchor. Within each kept slice, it selects the minimal set of top-ranked tokens whose cumulative attention mass reaches a threshold $\tau$ [Liu et al. 2026c, Section 2.3 Dynamic Information Nucleus Selection], so busy slices keep more tokens than empty ones. The remaining tokens of the slice are not simply dropped but clustered by bipartite matching and concatenated with the primary tokens [Liu et al. 2026c, Section 2.3 Dynamic Information Nucleus Selection]. The authors report that MedGemma-1.5 maintains or even exceeds its original performance while retaining fewer than 5% of visual tokens [Liu et al. 2026c, Abstract]. With Hulu-Med the same procedure keeps far more, a retention rate of approximately 52% [Liu et al. 2026c, Section 3.2 Comparison Results]. The fraction kept depends on how concentrated the model’s attention is. The paper does not say what happens to the position IDs of the kept tokens.

**Photon** works on a native 3D grid, in which spatial merging is applied only along $(H,W)$, while the depth $D$ remains unchanged [Fang et al. 2026, Section 3.1 Input Processing and 3D Vision Encoder]. Its token scheduling reduces visual tokens by estimating instruction-aware saliency and predicting instance-specific thresholds [Fang et al. 2026, Section 1 Introduction], and surrogate gradients (a stand-in gradient for the non-differentiable keep-or-drop decision) make the selection trainable. The retained tokens therefore vary with the question. It is the one method we read that says anything about position: Photon removes unimportant tokens together with their caches and positional encodings [Fang et al. 2026, Section 1 Introduction], which implies that the kept tokens retain their original indices (Fang et al. 2026).

**MedARC** also merges rather than discards. It scores tokens with three cues: self-attention from the VLM vision encoder, similarity between projected visual tokens and text embeddings, and deviations of local foundation-model features from the volume-level centre [Zhu et al. 2026a, Abstract], and rather than discarding the remaining tokens, assigns them to contextual anchors and merges their representations [Zhu et al. 2026a, Introduction]. A merged token stands for several places at once. Which position it should carry is a further choice.

### Pruning and position

When tokens are dropped, the survivors can keep their original position IDs, leaving gaps, or be renumbered consecutively. Keeping the IDs preserves the geometry: a kept token on the patient’s left still carries its column index. Renumbering under 1D positions compresses the offsets unevenly, so the distance between two kept tokens no longer reflects their distance in the volume. Under M-RoPE, keeping the three indices of each survivor costs nothing extra. Which choice a pruning method makes is often not stated.

**Worked example.** Take one row of 24 tokens across the chest, $w = 0..23$, and keep the six on the right lung ($w = 2..7$) and the six on the left lung ($w = 16..21$). With original IDs the nearest tokens of the two groups ($w = 7$ and $w = 16$) are 9 positions apart; renumbered, they are adjacent (positions 0–5 and 6–11), and the gap of mediastinum between them has vanished from the position code.

**Figure 4.** Pruning one axial slice of a $24\times24$ token grid. Tokens are scored by a synthetic saliency (higher in the lungs) and the top fraction is kept (teal). On the right, the kept tokens on one row with original position IDs and after renumbering. At the default 5% of 13,824 tokens, 691 remain, the visual attention-score cost falls to 0.25%, and the token-wise cost to 5%. *Try:* change the fraction and compare the mediastinal gap in the original IDs with its absence after renumbering.

## 7. Published evidence

**In short.** The papers in this lecture argue that their designs help a model know where things are; few measure it. The ablations that exist change a positional or fusion component and report gains from under one point to about six on overall scores, on reduced data and single runs, plus one much larger projector effect (Med3DVLM) that does not isolate position. None of the papers read for this lecture measures left–right accuracy of a generated report or answer, and none compares 3D positions inside the language model with ordinary numbering.

### Ablations of positional and fusion components

| Paper | What is varied | Setting | Effect |
|:---|:---|:---|:---|
| OmniCT | SCE switched on and off with VSC and MHP fixed (in effect the tri-axial positional embedding) | 3D benchmarks, single run | 62.17 → 63.68 alone; 65.37 → 66.15 with OSE |
| Med-2E3 | 2D branch, 3D branch, both | CT-RATE report BLEU, sampled training subset | 3D 26.44, 2D 24.06, both 29.96 |
| Med-2E3 | slice weighting rule | as above | max 27.36, mean 28.56, Gaussian 27.09, random 27.93, TG-IS 29.96 |
| ClinFusion | 3D encoder removed at inference | 3D VQA and report F1, data subset | VQA 65.8 → 62.8; F1 15.7 → 11.7 |
| Med3DVLM | projector (MLP vs MLP-Mixer, hybrid inputs fixed) | M3D-Cap METEOR | 15.68 → 36.42 |

Each row is a single comparison in a single paper. None reports variation across seeds. The Med3DVLM row changes the projector, not the positional scheme, but its token-mixing layer is the only component in the table whose weights are tied to token positions (§4).

### Location as a question category

In the two papers read here that split visual question answering (VQA) by question type, location is among the weakest categories. In OmniCT’s encoder comparison, location is the lowest category for every encoder [Lin et al. 2026a, Table 4]. In Med3DVLM’s closed-ended VQA, location scores 62.67 to 64.70 across projector variants [Xin et al. 2025, Table 11], below every other category. These are accuracies on location questions, which mix laterality with organ and lobe. They do not isolate left–right errors.

## 8. Summary

**In short.** A CT language model must carry each finding’s place in the body from the scan to the text. Writing a 3D grid as a line keeps neighbours along one axis close and pushes neighbours along the other two far apart. Which anatomical axis is which depends on how the array is stored. Designs differ in where they keep 3D position: in the language model’s own position code, only in the visual encoder, or only along the slice axis. Fusion and pruning change which positions survive. The papers argue for their designs but measure little. None of the papers read here tests whether these choices make a CT model better at telling left from right.

- Raster order maps the three neighbour directions of NV-Reason-CT’s $24^3$ grid to sequence offsets 1, 24, and 576. Which anatomical axis gets which offset depends on the storage order, which no paper states (§1). Under 1D RoPE with base 10,000, the decay proxy at these offsets is 0.97, 0.59, and 0.23.
- Multimodal RoPE gives each visual token three indices. A $24^3$ block then spans 24 positions instead of 13,824, but costs the same 13,824 tokens of memory (§2). How the rotary frequencies are shared between axes is a design choice that has changed between Qwen2-VL and Qwen3-VL and has not been studied for CT.
- NV-Reason-CT states most explicitly that it passes 3D token coordinates into the language model. Photon’s native 3D grid with Qwen2.5-VL indices may do the same. NV-Reason-CT’s authors state an intended benefit for left–right and craniocaudal descriptions. Neither paper measures it (§2, §6).
- Slice-based models keep in-plane position inside a 2D encoder and pass depth by prompt order and slice-index text (MedGemma 1.5) or by concatenated sinusoidal codes (OmniCT). A 2D encoder inflated to 3D can instead add a learned depth embedding to its 2D ones (Brain3D). Learned-query resamplers (MS-VLM) leave no token tied to a place (§3).
- Fusion designs combine a 2D and a 3D path. Med-2E3’s question-guided slice weighting keeps in-plane layout but averages out depth in the 2D path. ClinFusion’s local cross-attention pairs features at the same place. Their 3D paths add about 3 to 6 points in single-run ablations on reduced data (§4).
- Visual tokens can enter as a prefix, through gated cross-attention, or by injection into several layers. Only cross-attention keeps them out of the language model’s positional scheme. Prefix and DeepStack-style injection both give them positions (§5).
- Pruning to 5% keeps 691 of 13,824 tokens. Whether survivors keep their original position IDs decides whether the gaps between them, and with them part of the geometry, survive (§6).
- None of the CT VLM papers read for this lecture reports a laterality test. The one encoder-level test finds public encoders between chance and about 66% on CT-RATE, including COLIPRI, from which NV-Reason-CT’s encoder is initialised, at chance (§7).

## 9. Open problems

**In short.** The most useful missing experiment is simple to state: train the same CT model twice, once with 3D positions in the language model and once with ordinary numbering, and test both on questions whose answer is a side or a level, with the scan mirrored as a control.

**A controlled positional ablation.** Fix the encoder, projector, language model, data, and training schedule of a model like NV-Reason-CT, and vary only the positional scheme of the visual tokens: 1D numbering, M-RoPE with contiguous sections, interleaved MRoPE, V2PE. Evaluate on (a) left/right/bilateral questions, (b) craniocaudal-level questions (“which vertebral level”), (c) overall findings, with several seeds. A *mirror test* is a cheap control: flip the volume left–right and check that the model’s stated side flips with it. A model that keeps its answer is not reading the side from token coordinates. It may be using anatomical landmarks (heart, liver), which mirror with the scan, or a prior about where a finding usually is. A mirrored scan also looks like situs inversus and is out of distribution. Restricting the test to findings in symmetric structures (kidneys, pleural spaces) and adding a text-only baseline help separate the two.

**A laterality test for generated text.** ORGANIC-3D’s side-swap test scores sentences with an encoder. The generative counterpart would compare the probability a VLM assigns to the correct-side and the side-swapped report sentence for the same scan, which needs no extra annotation beyond what ORGANIC-3D used.

**Frequency allocation for volumes.** Video work moved from contiguous to interleaved frequency sections. CT differs from video: the depth axis is spatial, often anisotropic before resampling, and comparable in length to the in-plane axes. Which axis should receive which frequencies, and whether the answer depends on spacing, is open.

**Position after pruning.** Pruning papers report accuracy and speed, rarely what happens to position IDs. A comparison of keeping and renumbering IDs on location questions would show whether the gaps matter.

**Depth in fusion.** Fusion designs that average or sample slices lose depth position in the 2D path. Whether passing the anchor slice’s index (for example as M-RoPE’s temporal index) to the language model helps is untested.

## 10. Check yourself

1.  Why does a transformer need a positional encoding at all? What happens to its outputs if the input tokens are shuffled?
2.  In NV-Reason-CT’s $24^3$ grid written in raster order, at what sequence offsets are a token’s neighbours one step to the left, one step forward, and one slice up, with the illustrative layout of §1? Which two consecutive tokens in the sequence are furthest apart in the patient?
3.  Under RoPE, why does the attention score between two tokens depend only on their offset? Show it for one pair of coordinates.
4.  A prompt has 20 text tokens, a $24^3$ visual block, and then a question. At what position does the first question token sit under 1D numbering, and under M-RoPE? Under V2PE with $\delta = 1/16$?
5.  M-RoPE reduces the position span of the block from 13,824 to 24. Does it reduce the memory needed to process the block? Why not?
6.  In Qwen2-VL, the rotary pairs are split into contiguous temporal, height, and width sections. Qwen3-VL interleaves them. What problem does interleaving address?
7.  NV-Reason-CT says its MRoPE supports distinguishing left- from right-sided renal lesions. What evidence would you need to accept this, and which part of it does the paper provide?
8.  Med-2E3 aggregates 2D slice features with question-dependent weights. Which positional information survives in the aggregated 2D features, and which is lost?
9.  In MS-VLM, where is the depth position of a finding represented, and where is its in-plane position? Is either visible to the language model’s positional encoding?
10. How many of NV-Reason-CT’s 13,824 tokens remain after pruning to 5%, and by what factors fall the token-wise and the attention-score costs of the visual block?
11. After pruning, kept tokens on the right and the left lung of one row are renumbered consecutively. What happens to the gap between them in position space? What would M-RoPE with original indices keep?
12. Design the smallest experiment that would show whether 3D positions in the language model improve laterality in a CT VLM.

Answers

1.  Self-attention computes weighted averages from dot products of queries and keys, none of which depends on where a token is. Shuffling the inputs shuffles the outputs the same way (permutation equivariance). Without a positional encoding the model cannot tell “left of” from “right of”.
2.  Left or right: 1, forward or back: 24, one slice up or down: 576. The last token of a slice and the first of the next slice are consecutive but at opposite corners of the slice, 23 rows and 23 columns apart. Within a slice, the end of one row and the start of the next are 23 tokens (368 mm at 16 mm per token) apart across the patient.
3.  Query and key pair $i$ are rotated by $m\theta_i$ and $n\theta_i$. For rotations, $R(a)^{\top}R(b) = R(b-a)$, so the dot product equals $\mathbf q^{(i)\top}R((n-m)\theta_i)\mathbf k^{(i)}$, which depends on $n - m$ only.
4.  1D: 20 + 13,824 = 13,844. M-RoPE: the block uses indices 20 to 43 on each axis, so the question starts at 44. V2PE: $20 + 13{,}824/16 = 884$.
5.  No. Every one of the 13,824 tokens is still in the sequence, attends and is attended to, and has keys and values in the cache. M-RoPE changes the position labels, not the number of tokens (P2.4 treats memory).
6.  With contiguous sections, each axis gets only part of the frequency range (for example, the temporal axis only low or only high frequencies), so one axis may resolve small offsets poorly or alias large ones. Interleaving gives every axis frequencies spread over the full range.
7.  An ablation that changes only the positional scheme (MRoPE against 1D) with everything else fixed, evaluated on laterality questions, ideally with several seeds and a mirror test. The paper provides the design, training data with left/right questions, and overall CT-RATE scores. It provides no ablation and no laterality evaluation.
8.  Each slice’s 2D features are a token map, so the weighted sum keeps the in-plane layout, but it adds slices together, so which slice a feature came from (depth) is lost. The 3D branch still carries full layout in 1D order.
9.  In-plane position is inside each slice’s \[CLS\] vector, from the 2D ViT. Depth position is in the Z-former over the slice sequence. The language model receives 32 learned query tokens, so neither is visible to its positional encoding. Only what the queries extracted remains.
10. 691 tokens. Token-wise cost to 5%, attention-score cost to $0.05^2 = 0.25\%$.
11. The gap disappears: the two groups become adjacent and the mediastinum between them is no longer represented in the position code. Keeping the original indices (under 1D or M-RoPE) keeps the nearest tokens 9 positions apart.
12. Train the same model twice, changing only the positional scheme of the visual tokens (1D vs M-RoPE), with the same data, schedule, and seeds. Test on left/right and level questions and on mirrored scans. Report the difference with confidence intervals over seeds.

## References

- Alayrac et al. 2022. Flamingo: a Visual Language Model for Few-Shot Learning. https://arxiv.org/abs/2204.14198
- Bai et al. 2025a. Qwen2.5-VL Technical Report. https://arxiv.org/abs/2502.13923
- Bai et al. 2025b. Qwen3-VL Technical Report. https://arxiv.org/abs/2511.21631
- Barone et al. 2026. Brain3D: Brain Report Automation via Inflated Vision Transformers in 3D. https://arxiv.org/abs/2602.22098
- Bolya et al. 2022. Token Merging: Your ViT But Faster. https://arxiv.org/abs/2210.09461
- Chen et al. 2023. Extending Context Window of Large Language Models via Positional Interpolation. https://arxiv.org/abs/2306.15595
- Chen et al. 2024d. An Image is Worth 1/2 Tokens After Layer 2: Plug-and-Play Inference Acceleration for Large Vision-Language Models. https://arxiv.org/abs/2403.06764
- Fang et al. 2026. Photon: Speedup Volume Understanding with Efficient Multimodal Large Language Models. https://arxiv.org/abs/2603.25155
- Ge et al. 2024. V2PE: Improving Multimodal Long-Context Capability of Vision-Language Models with Variable Visual Position Encoding. https://arxiv.org/abs/2412.09616
- Heo et al. 2024. Rotary Position Embedding for Vision Transformer. https://arxiv.org/abs/2403.13298
- Lee et al. 2024. Read Like a Radiologist: Efficient Vision-Language Model for 3D Medical Imaging Interpretation. https://arxiv.org/abs/2412.13558
- Lin et al. 2026a. OmniCT: Towards a Unified Slice-Volume LVLM for Comprehensive CT Analysis. https://arxiv.org/abs/2602.16110
- Liu et al. 2023a. Visual Instruction Tuning. https://arxiv.org/abs/2304.08485
- Liu et al. 2026a. RadSight: Towards Perceptually Reliable Multimodal Radiology Image Understanding. https://arxiv.org/abs/2607.22293
- Liu et al. 2026b. ORGANIC3D: Grounding 3D CT Vision Language Models in Organ Level Image Text Coupling. https://arxiv.org/abs/2611.23529
- Liu et al. 2026c. MedPruner: Training-Free Hierarchical Token Pruning for Efficient 3D Medical Image Understanding in Vision-Language Models. https://arxiv.org/abs/2603.11625
- Meng et al. 2024. DeepStack: Deeply Stacking Visual Tokens is Surprisingly Simple and Effective for LMMs. https://arxiv.org/abs/2406.04334
- Myronenko et al. 2026. NV-Reason-CT: 3D Visual Language Model for CT Analysis. https://arxiv.org/abs/2609.27511
- Peng et al. 2023. YaRN: Efficient Context Window Extension of Large Language Models. https://arxiv.org/abs/2309.00071
- Qiao et al. 2026. Mr3D-VL: A generalist vision language foundation model for Multiparametric 3D Magnetic Resonance Imaging. https://arxiv.org/abs/2608.12689
- Sellergren et al. 2026. MedGemma 1.5 Technical Report. https://arxiv.org/abs/2604.05081
- Shi et al. 2024. Med-2E3: A 2D-Enhanced 3D Medical Multimodal Large Language Model. https://arxiv.org/abs/2411.12783
- Shi et al. 2026. U-VLM: Hierarchical Vision Language Modeling for Report Generation. https://arxiv.org/abs/2603.00479
- Su et al. 2021. RoFormer: Enhanced Transformer with Rotary Position Embedding. https://arxiv.org/abs/2104.09864
- Team et al. 2025. Gemma 3 Technical Report. https://arxiv.org/abs/2503.19786
- Vaswani et al. 2017. Attention Is All You Need. https://arxiv.org/abs/1706.03762
- Wang et al. 2024. Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution. https://arxiv.org/abs/2409.12191
- Wei et al. 2025. VideoRoPE: What Makes for Good Video Rotary Position Embedding?. https://arxiv.org/abs/2502.05173
- Xin et al. 2025. Med3DVLM: An Efficient Vision-Language Model for 3D Medical Image Analysis. https://arxiv.org/abs/2503.20047
- Ye et al. 2026. Volumetric Radiology AI in the Era of Multimodal Large Language Models. https://arxiv.org/abs/2608.20549
- Yuan et al. 2026b. ClinFusion: A Vision-Centric Multimodal LLM System for Holistic Medical Understanding. https://arxiv.org/abs/2607.24743
- Zhang et al. 2024b. SparseVLM: Visual Token Sparsification for Efficient Vision-Language Model Inference. https://arxiv.org/abs/2410.04417
- Zhu et al. 2026a. MedARC: Training-Free Adaptive Redundancy Compression of Visual Tokens for 3D Medical Vision-Language Models. https://arxiv.org/abs/2607.26554
