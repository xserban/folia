# Pretraining compute and distillation

Source: https://xserban.github.io/folia/efficient-ssl/posts/e1-compute-and-distillation/ · Version 0.9 (2026-12-07) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Siméoni et al. 2025, Table 2], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Reading time about 70 minutes at the default depth. This is the first lecture of the series on faster and cheaper self-supervised pretraining of vision models; it assumes supervised deep learning and the Vision Transformer, and no self-supervised learning.*

## Introduction

A group that needs a vision backbone, the network that turns an image into features for later tasks, has two routes. It can pretrain one from scratch with self-supervised learning (SSL), which learns from unlabelled images by solving a task built from the images themselves. Or it can take a large model that someone else has already pretrained and *distil* it: train a smaller network to reproduce the large model’s outputs. The two routes differ in cost by orders of magnitude, and a simple comparison of their bills is misleading, because the second route needs the first to have been taken by someone.

This lecture asks two questions. Where does the compute of a self-supervised pretraining run go? And when does distilling a pretrained model into a smaller one save compute, rather than move the cost to whoever trained the large model? We measure cost in GPU-hours, as papers report it, and in floating-point operations (FLOP), which allow runs on different hardware to be compared. We then place the cost of a run on four drivers: the extra views and the teacher network of self-distillation, prediction targets defined on pixels, the quadratic cost of attention over long token sequences, and redundant web data. Distillation is then treated as an accounting problem with one formula, and the recent distillation recipes are read against it.

**Running example.** DINOv3 trains one teacher, a Vision Transformer with 6.7 billion parameters [Siméoni et al. 2025, Table 2] (ViT-7B), and distils it into nine smaller students on web data. Training the ViT-7B used 61,440 H100 GPU-hours [DINOv3 model card, You need to agree to share your Hugging Face information to access this model], and the authors estimate about 9M GPU-hours for the whole project [Siméoni et al. 2025, Section 9 Environmental Impact, ‘Carbon Footprint of the Whole Project’]. We follow DINOv3 at two scales. At the scale of one image, we send a 256 × 256 image through its training recipe and count the tokens each network processes (§2). At the scale of the family, we ask how many students the teacher must serve before distillation is cheaper than training each student from scratch (§6). The other recipes are measured against it.

**Overview.** The background section introduces three self-supervised recipes, MAE, I-JEPA, and DINOv2, on one image. §1 converts reported costs into a common unit and separates reported, projected, derived, and marginal numbers and readings of a ratio. §2–§5 treat the four cost drivers in turn. §6 states the break-even formula for distillation. §7–§9 read three families of distillation: from one teacher on a small dataset (Proteus), from several teachers through separate heads (AM-RADIO, RADIOv2.5, Theia), and through the choice of training data (SigLIP 2). §10 collects the evidence, §11 gives defaults, §12 open questions.

**Related lectures.** The stages of a from-scratch pretraining run, and the lecture of this series that treats each, are:

| Stage | What can be made cheaper | Lecture |
|:---|:---|:---|
| Data | duplicates, curation, online batch selection | Lecture 4 |
| Tokens | fewer or cheaper tokens, lower resolution | Lecture 3 |
| Backbone | architecture, progressive growth | Lecture 5 |
| Objective | targets and losses without a teacher network | Lecture 2 |
| Optimiser | update rules and schedules | Lecture 5 |
| Hardware | numerical precision, memory | Lecture 5 |
| Teacher-dependent route | distillation from pretrained models | this lecture |

How the savings of several stages combine is the subject of Lecture 6.

## Background: three self-supervised recipes

**In short.** A self-supervised recipe hides or changes part of an image and trains a network to predict something about the hidden part from the rest. MAE hides three quarters of the image and predicts the missing pixels. I-JEPA hides blocks of the image and predicts what a second network makes of them, not their pixels. DINOv2 shows a network several crops of the same image and trains it to agree with a slowly updated copy of itself, the *teacher*. Each choice decides which tokens are processed, by which network, and how often: the cost drivers of the rest of the lecture are read off Figure 1.

This section introduces the three recipes that the cost examples use. Readers who know them can skip to §1.

### Tokens and encoders

A Vision Transformer (ViT) cuts an image into square patches. In the authors’ words, we split an image into fixed-size patches, linearly embed each of them, add position embeddings [Dosovitskiy et al. 2020, Figure 1], and feed the sequence to a transformer (Dosovitskiy et al. 2020). Each embedded patch is a patch token. For an image of $H \times W$ pixels and patch side $p$ (the ViT paper writes $P$), $N = HW/p^2$ is the resulting number of patches, which also serves as the effective input sequence length [Dosovitskiy et al. 2020, Section 3.1 Vision Transformer (ViT)]. Our running numbers: a 224 × 224 image at patch 16 gives 14 × 14 = 196 tokens; a 256 × 256 image at patch 16 gives 16 × 16 = 256. A learnable class token, \[CLS\], is usually added: we prepend a learnable embedding to the sequence of embedded patches [Dosovitskiy et al. 2020, Section 3.1 Vision Transformer (ViT)], and its output summarises the image. DINOv3 also adds four *register* tokens, extra learnable tokens that are discarded, and the \[CLS\] token and patch tokens are used as image representations [Darcet et al. 2023, Section 2.2 Hypothesis and remediation]. For a 224 px image this gives 1 class token + 4 register tokens + 196 patch tokens = 201 tokens [DINOv3 model card, You need to agree to share your Hugging Face information to access this model].

The network that maps tokens to features is the encoder. A self-supervised loss compares something the encoder computes with a *target*, a quantity derived from the same image. After pretraining, the encoder is judged by a linear probe (a linear classifier or segmentation head trained on frozen features) or by fine-tuning (training all weights on the task). Segmentation is scored by mIoU, the mean over classes of the intersection over union of predicted and true masks.

### MAE: masked pixels

The masked autoencoder (MAE) (He et al. 2021) works as follows: we mask random patches of the input image and reconstruct the missing pixels [He et al. 2021, Abstract]. It masks a large fraction: masking a high proportion of the input image, e.g., 75%, yields a nontrivial and meaningful self-supervisory task [He et al. 2021, Abstract]. Its encoder operates only on the visible subset of patches (without mask tokens) [He et al. 2021, Abstract], and a small decoder fills in the rest. The default decoder has 8 blocks and a width of 512-d [He et al. 2021, Section 4.1 Main Properties, ‘Decoder design’] and is only used during pre-training [He et al. 2021, Section 3 Approach, ‘MAE decoder’]. The loss computes the mean squared error (MSE) between the reconstructed and original images in the pixel space [He et al. 2021, Section 3 Approach, ‘Reconstruction target’], on the masked patches only.

On one 224 × 224 image at patch 16: 196 tokens, 25% visible, so the encoder sees 49 tokens and the decoder predicts the pixels of the other 147. Each 16 × 16 RGB patch has 16 × 16 × 3 = 768 values, so the target is a 147 × 768 array. Skipping the masked tokens in the encoder is the main saving: the two design choices accelerate training (by 3× or more) [He et al. 2021, Abstract]. MAE’s Table 2 measures it in wall-clock hours on 128 TPU-v3 cores, for ViT-H over 800 epochs: 34.5 hours with an 8-block decoder, a 3.5× speedup [He et al. 2021, Table 2] over an encoder that processes the mask tokens (whose time the authors estimated from ten epochs), and 29.3 hours, 4.1×, with a 1-block decoder [He et al. 2021, Table 2].

### I-JEPA: masked representations

I-JEPA (Assran et al. 2023) keeps the masking but changes the target. Its idea is, from a single context block, predict the representations of various target blocks in the same image [Assran et al. 2023, Abstract]. Three networks take part. A *context encoder* encodes the visible block. A *target encoder* encodes the whole image; its outputs at the target blocks are the targets. A narrow *predictor* maps the context tokens, plus a positional query for each target position, to predicted target features; we apply our predictor $M$ times [Assran et al. 2023, Section 3 Method, ‘Prediction’], once per target block ($M$ is the number of target blocks). The loss is the average $L_{2}$ distance between the predicted patch-level representations [Assran et al. 2023, Section 3 Method, ‘Loss’] and the target ones. The target encoder is not trained by gradients: the parameters of the target encoder $\bar{\theta}$ are updated via an exponential moving average of the context-encoder parameters [Assran et al. 2023, Section 3 Method, ‘Loss’]. This makes it an EMA teacher, and the gradient stops at its output (stop-gradient). The method needs no hand-crafted data-augmentations [Assran et al. 2023, Abstract], and the authors’ hypothesis for why representation targets help is that they are abstract prediction targets for which unnecessary pixel-level details are potentially eliminated [Assran et al. 2023, Section 1 Introduction].

### DINOv2: self-distillation across crops

DINO (Caron et al. 2021) trains a student to match a teacher that is a moving average of the student; the authors interpret as a form of self-distillation with no labels [Caron et al. 2021, Abstract]. Both networks end in a head that outputs one score for each of many prototypes (learned vectors the image’s feature is compared with; 65,536 by default in DINO [Caron et al. 2021, C Projection Head, ‘Output dimension’], and 128k in DINOv2’s teacher and 256k in DINOv3’s [Siméoni et al. 2025, Table 2]), turned into a distribution by a softmax. The student is trained by cross-entropy to match the teacher’s distribution, and we apply a stop-gradient (sg) operator on the teacher to propagate gradients only through the student [Caron et al. 2021, Figure 2]. Each image is cut into several crops, a scheme called multi-crop: All crops are passed through the student while only the global views are passed through the teacher [Caron et al. 2021, Section 3.1 SSL with Knowledge Distillation]. DINO’s standard setting uses 2 global views at resolution $224^{2}$ [Caron et al. 2021, Section 3.1 SSL with Knowledge Distillation] and several local views at 96². iBOT (Zhou et al. 2021) adds a patch-level loss: the student sees an image with some patches masked, and the teacher network outputs for the non-masked view [Zhou et al. 2021, Section 3.1 Framework] at those positions are its targets.

DINOv2 (Oquab et al. 2023) combines these: a combination of DINO and iBOT losses with the centring of SwAV [Oquab et al. 2023, Section 4 Discriminative Self-supervised Pre-training] (the centring normalises the teacher’s scores across the batch, with SwAV’s Sinkhorn-Knopp procedure, so that the teacher cannot output the same distribution for every image, a failure called collapse), where the image-level loss compares features that are coming from the class token of a ViT, obtained from different crops of the same image [Oquab et al. 2023, Section 4 Discriminative Self-supervised Pre-training], and a KoLeo regulariser encourages a uniform span of the features within a batch [Oquab et al. 2023, Section 4 Discriminative Self-supervised Pre-training]. Its crops have two lengths: The DINO algorithm requires forwarding both large crops (at resolution 224) and small crops (resolution 98) [Oquab et al. 2023, Section 5 Efficient implementation, ‘Sequence packing’], and sequence packing runs crops of different lengths in one pass, with a block-diagonal mask [Oquab et al. 2023, Section 5 Efficient implementation, ‘Sequence packing’] that keeps them apart. Finally, DINOv2 does not train its small models from scratch: For smaller models, we distil them from our largest model, the ViT-g, instead of training them from scratch [Oquab et al. 2023, Section 5 Efficient implementation, ‘Model distillation’]. This is knowledge distillation: training a student network to reproduce a trained teacher’s outputs. DINOv3 (Siméoni et al. 2025) keeps the recipe at larger scale: an image-level objective [Siméoni et al. 2025, Section 3.2 Large-Scale Training with Self-Supervision, ‘Learning Objective’] (DINO) balanced with a patch-level one (iBOT), with Sinkhorn-Knopp normalisation in place of DINO’s centring.

### A common form for the three recipes

Each recipe can be written as encoder input → target → loss, with shapes for one 224 px image at patch 16 and encoder width $d$:

$$
\begin{aligned}
\text{MAE:}\quad & \underbrace{49 \times d}_{\text{visible tokens}} \to \text{decoder} \to \underbrace{147 \times 768}_{\text{masked pixels}}, && \mathcal{L} = \text{MSE on masked patches},\\
\text{I-JEPA:}\quad & \text{context tokens} \to \text{predictor} \to \underbrace{\text{target-block embeddings}}_{\text{EMA target encoder, sg}}, && \mathcal{L} = \text{average } L_2,\\
\text{DINO:}\quad & \text{[CLS] of any crop} \to \underbrace{\text{prototype scores}}_{\text{student}} \leftarrow \underbrace{\text{prototype scores of a global crop}}_{\text{EMA teacher, sg}}, && \mathcal{L} = \text{cross-entropy}.
\end{aligned}
$$

**Figure 1.** MAE, I-JEPA, and DINO on one 224 × 224 image at patch 16 (196 tokens). Teal: tokens the student encodes, through which gradients flow. Slate: the teacher or target encoder, which receives no gradient. Ochre: the target. Magenta: masked tokens. *Try:* switch to “what the target is” and “where the gradient stops”: MAE’s target is pixels and it has no teacher. I-JEPA’s target encoder sees all 196 tokens. DINO’s teacher sees only the two global crops, while the small local crops reach the student alone. Simplifications: block and crop positions are illustrative, four of DINO’s local crops are drawn, and all three use patch 16 (DINOv2 uses 14).

## 1. Measuring pretraining compute

**In short.** Papers report training cost as GPU-hours on a named GPU, or as wall-clock time on a stated number of chips, or not at all. To compare runs on different hardware we convert hours into floating-point operations, which needs the chip’s peak speed and an assumed utilisation. The published numbers then span about three orders of magnitude, from roughly 150 GPU-hours for a distilled student to a projected 60 GPU-years for a video model. They are not all the same kind of number: some were measured, some projected for runs that never happened, some derived by arithmetic, and the smallest are the costs of students that need an expensive teacher first (Figure 2).

### From GPU-hours to FLOP

A GPU-hour is one GPU busy for one hour. It is the unit most papers report, but an hour on an H100 does more arithmetic than an hour on an A100. The common unit is the number of floating-point operations, FLOP. The conversion needs two numbers per run: the peak throughput $P_{\text{peak}}$ of the chip, and the fraction of it the training code achieves, the model FLOPs utilisation (MFU): the FLOP the model’s arithmetic requires, divided by the time and the peak. Then

$$
F = h \times 3600 \times P_{\text{peak}} \times \text{MFU},
$$

with $h$ the GPU-hours. We use the vendors’ peak dense BF16 throughputs (BF16 is a 16-bit floating-point format. Dense means without the speed-up claimed for structured sparsity), 312 TFLOP/s for the A100 and 989 TFLOP/s for the H100 (datasheet values; no paper read for this lecture states them). Using the BF16 peak for every run is a simplification: DINOv3 trains using bfloat16 and 8-bit floating-point matrix multiplications [Siméoni et al. 2025, Appendix C Implementation Details], and an H100’s dense FP8 peak is about twice its BF16 peak (datasheet), so a utilisation measured against one peak is not comparable with one measured against the other. MFU is an assumption, not a property of the chip. For reference, ViT-22B’s model flops utilisation (MFU) [Dehghani et al. 2023a, Section 3 Training Infrastructure and Efficiency, ‘Parameter sharding’] on TPUv4 is 54.9% (Dehghani et al. 2023a), and FP8-LM reports that the model FLOPS utilisation (MFU) of FP8 mixed-precision training is 34.2% on H100 GPUs [Peng et al. 2023, Section 3.2 Main Results, ‘3.2.2 System Performance’] for a language model trained in FP8 (Peng et al. 2023). Its system table lists 677 TFLOPS at 34.2% MFU [Peng et al. 2023, Table 5] for that run, which implies a peak of about 1,979 TFLOP/s, the H100’s FP8 peak, and 445 TFLOPS at 45.0% [Peng et al. 2023, Table 5] for a BF16 run of the 7B model, which implies about 989 TFLOP/s, the BF16 peak (our divisions). The 34.2% therefore refers to the FP8 peak; against the BF16 peak the same run is 677 / 989 = 68%. We take 35% against the BF16 peak as the default, a round figure in the range of these reports and not a measurement of any run in the table and let Figure 2 vary it from 20% to 60%.

Worked numbers at 35% MFU (our arithmetic):

| Run | GPU-hours | Kind | FLOP at 35% MFU |
|:---|---:|:---|---:|
| V-JEPA 2 ViT-g at 64 × 384² from the start | 525,600 A100 | projected | 2.07 × 10²³ |
| DINOv3 ViT-7B teacher | 61,440 H100 | reported | 7.66 × 10²² |
| V-JEPA 2 ViT-g, progressive resolution | 62,571 A100 | derived | 2.46 × 10²² |
| DINOv2 ViT-g/14 | 22,016 A100 | reported | 8.65 × 10²¹ |
| MAE ViT-H/14 | about 12,000 A100 | reading of a ratio | 4.72 × 10²¹ |
| I-JEPA ViT-H/14 | at most 1,152 A100 | reported bound | 4.53 × 10²⁰ |
| Theia (student; size not stated) | 152 H100 | marginal | 1.89 × 10²⁰ |
| Proteus ViT-S/14 (student) | 240 A100 | marginal | 9.43 × 10¹⁹ |

The largest over the smallest FLOP value (V-JEPA 2’s projection over Proteus, both on A100s, so 525,600 / 240) is 2,190, more than three orders of magnitude. In GPU-hours the smallest row is Theia’s 152 H100-hours, but an H100-hour carries about 3.2 times the peak throughput of an A100-hour, so in FLOP Theia’s run is larger than Proteus’s. Changing the MFU scales every row by the same factor, so it changes neither the order nor the ratios. Changing the assumed peak of one GPU type shifts all its rows together.

### Reported, projected, and derived numbers

The rows differ in kind. DINOv2’s and DINOv3’s hours are reported in their papers’ carbon tables: 22,016 A100-40GB GPU-hours for DINOv2-g [Oquab et al. 2023, Table 14] and, for DINOv3, 61,440 H100 GPU-hours for the ViT-7B over 1,000k steps [Siméoni et al. 2025, Table 20]. I-JEPA reports a bound in hours and a GPU count: we train a ViT-Huge/14 on ImageNet using 16 A100 GPUs in under 72 hours [Assran et al. 2023, Abstract], that is, at most 16 × 72 = 1,152 A100-hours, consistent with its less than 1200 GPU hours [Assran et al. 2023, Section 1 Introduction].

V-JEPA 2’s large number is a projection: training our ViT-g model on $64\times 384\times 384$ inputs would require roughly $60$ GPU-years [Assran et al. 2025, Section 2.4 Pretraining Recipe, ‘Efficient Progressive-Resolution Training’], on A100 GPUs according to Training times (GPU-days) for ViT-g on A100 GPUs [Assran et al. 2025, Figure 5]. That run was never performed. The paper’s progressive schedule gives an $8.4\times$ reduction in GPU time [Assran et al. 2025, Section 2.4 Pretraining Recipe, ‘Efficient Progressive-Resolution Training’]. It reports no absolute hours for it. The row’s 62,571 A100-hours is our division of the projection: 60 × 8,760 = 525,600 hours, divided by 8.4. MAE reports wall-clock time on TPU cores, not GPU-hours: 34.5 hours on 128 TPU-v3 cores for ViT-H over 800 epochs (Background), that is 4,416 TPU-v3 core-hours, or about 8,832 for the 1,600 epochs of its reported models if time grows in proportion to epochs (our arithmetic). Converting TPU core-hours into A100-hours would need a TPU peak throughput, which no text read here states, and an assumed utilisation for each chip, so the table does not use MAE’s own timing. Its 12,000 A100-hours are instead ten times I-JEPA’s 1,200, a reading of I-JEPA’s comparison (§3), and they are neither a measurement nor a bound. I-JEPA gives an upper bound on its own hours (“less than 1200”) and a lower bound on the ratio (“over 10×”). Together these say only that MAE took more than ten times I-JEPA’s actual hours, which are unknown below 1,200. With the row’s 1,152 hours for I-JEPA, the same reading gives 11,520. We keep the row as an order of magnitude and draw it in outline in Figure 2.

### Marginal and total cost

A paper’s headline cost is usually that of one final run. DINOv3’s 61,440 hours are the flagship ViT-7B run. For the whole project, all runs together (the paper does not break the total down), the authors use a rough estimate of a total 9M GPU hours [Siméoni et al. 2025, Section 9 Environmental Impact, ‘Carbon Footprint of the Whole Project’], 146 times the flagship run, which is therefore about 0.7% of the project. The emissions show the same ratio: 18t CO2eq [DINOv3 model card, You need to agree to share your Hugging Face information to access this model] for the flagship run (DINOv3 model card) against roughly 2600 tCO2eq [Siméoni et al. 2025, Section 9 Environmental Impact, ‘Carbon Footprint of the Whole Project’] for the project, computed with the same grid parameters. The GPU types of the 9M hours are not stated. The students’ rows are marginal costs of a different kind: Theia’s 152 H100-hours (§8) and Proteus’s 240 A100-hours (§7) exclude the pretraining of the teachers they distil.

**Figure 2.** Training costs of the runs in the table, on a log scale. Dark bars are reported, the dashed bar is projected and was never run, the grey bar is derived by arithmetic, the dotted grey outline (MAE) is an order-of-magnitude reading of I-JEPA’s “over 10×”, neither measured nor a bound, and teal bars are marginal costs of distilled students, each linked to the teacher family it needs (both students have a DINOv2 model among their teachers. Theia’s CLIP and ViT teachers are not on the chart). The dotted line marks the whole DINOv3 project, about 9M GPU-hours. The bars span more than three orders of magnitude, and the two cheapest depend on a DINOv2 teacher whose own run is about 90 times Proteus’s (22,016 against 240 A100-hours). *Try:* switch to FLOP and move the MFU slider from 20% to 60%: all bars move together and the ordering does not change. Simplifications: peak throughputs are datasheet values (A100 312, H100 989 TFLOP/s, dense BF16), MFU is an assumption, and Proteus’s hours are 30 training hours on the paper’s 8-A100 platform, multiplied by 8.

#### Comparability of reported costs (research level)

Four differences limit any comparison of the rows. *GPU type*: an A100-hour and an H100-hour differ by about 3.2× in peak BF16 throughput (989 / 312), and achieved utilisation differs by code base, model shape, and number format (DINOv3 mixes BF16 and FP8 matrix multiplications). *Run versus projection*: V-JEPA 2’s 60 GPU-years was read from a plot of training time against resolution for a run that was not done. *Final run versus project*: DINOv3’s project total is 146 times its flagship run; most papers report only the flagship. *Scope of the run*: DINOv3’s Table 20 ties 61,440 hours to 1,000k steps. Whether the later Gram-anchoring and high-resolution phases (§2) are included is not stated. A number of FLOP derived from hours carries all four uncertainties. The FLOP column above is an order-of-magnitude guide, not a measurement.

## 2. Multi-view and teacher overhead

**In short.** Self-distillation processes each image several times. DINOv3 cuts each image into two large crops and eight small ones. The student network processes all ten, forward and backward, and the teacher network processes the two large ones a second time, forward only. Counting tokens, one training image in the main phase of training costs about four times what one forward and backward pass over one large view would. The eight small crops add 392 tokens to the 512 of the two large ones, just over a third (36%) of the token-passes. The teacher is a fixed share of about one sixth. Figure 3 draws the count.

### Crops and tokens of one image

DINOv3 (Siméoni et al. 2025) specifies its crops: multi-crop \[Caron et al., 2020\] with $2$ global crops ( $256\times 256$ px) and $8$ local crops ( $112\times 112$ px) seen by the student model [Siméoni et al. 2025, Appendix C Implementation Details], while the teacher EMA (exponential moving average of the student) processes the global crops only [Siméoni et al. 2025, Appendix C Implementation Details]. At patch 16, step by step:

1.  Each global crop has (256/16)² = 16 × 16 = 256 patch tokens; each local crop (112/16)² = 7 × 7 = 49. We count patch tokens only. The class token and the four register tokens of each crop (Background) would add 5 per crop, 50 per image for the student, 954 instead of 904.
2.  The student processes 2 × 256 + 8 × 49 = 904 tokens, forward and backward.
3.  The teacher processes the 2 × 256 = 512 tokens of the global crops, forward only.

The same counts hold for DINOv2’s crops at 224 and 98 px with patch 14 (16 × 16 and 7 × 7), as DINOv3 notes: this setup leads to the same input sequence length as DINOv2 [Siméoni et al. 2025, Section 5.1 Resolution Scaling]. A check against the paper: with the total batch size to $4096$ images split across $256$ GPUs [Siméoni et al. 2025, Section 3.2 Large-Scale Training with Self-Supervision, ‘Optimization’], 4,096 × 904 = 3,702,784 student patch tokens per step, the 3.7M tokens the paper reports, so the paper’s figure also counts patch tokens only.

### Cost per image

To turn tokens into cost we make two simplifications, both ours: the cost of a network pass is proportional to the number of tokens (this ignores the attention term of §4), and a backward pass costs twice a forward pass, so a training pass costs three forward-pass units per token. Kaplan et al. use the same accounting for language models: Accounting for the backwards pass (approximately twice the compute as the forwards pass) [Kaplan et al. 2020, Section 2.1 Parameter and Compute Scaling of Transformers]. Then, per image:

$$
\underbrace{3 \times 904}_{\text{student}} + \underbrace{512}_{\text{teacher}} = 2{,}712 + 512 = 3{,}224 \text{ token-passes}.
$$

This count is for the main training phase. The later phases differ: the Gram-anchoring phase adds a forward pass of a Gram teacher, and for the high-resolution phase the authors sample from the following pairs of global/local/Gram teacher crop resolutions [Siméoni et al. 2025, Appendix C Implementation Details], from (512, 112, 768) px up to (768, 336, 1,152) px, so the factor below should not be applied to the whole run.

The teacher’s share is 512 / 3,224 = 15.9%. A single 256 px view through one network, forward and backward, costs 3 × 256 = 768, so the recipe costs 3,224 / 768 = 4.2 times that. The teacher receives no gradient and is never updated by backpropagation, yet it costs a sixth of the compute, because its forward passes are needed to produce the targets. The eight local crops add 392 student tokens, 1,176 token-passes. Without them the image would cost 2,048 token-passes, and the teacher’s share would rise to 25%.

**Figure 3.** One image through DINOv3’s multi-crop recipe. Left: the two 256 px global crops (slate, seen by student and teacher) and the eight 112 px local crops (teal, dashed, student only) on a 512 px source image. Middle: the token grids of every crop, one cell per token. Bottom: token-passes per image, student (teal, three units per token for forward and backward) and teacher (slate, forward only), with one 256 px view outlined. The local crops are many but small; the teacher is a fixed block of about one sixth. *Try:* set the local crops to 0 (2,048 token-passes, teacher share 25%), then raise the global crop to 512 px (each global crop now 1,024 tokens). Simplifications: patch tokens only (class and register tokens left out), cost linear in tokens, backward = 2 × forward, crop positions illustrative.

### The scale of the run

The per-image cost is multiplied by a long schedule. DINOv3 trains with constant hyperparameter schedules for 1M iterations [Siméoni et al. 2025, Section 1 Introduction, ‘Overview of Contributions’] on $256$ GPUs [Siméoni et al. 2025, Section 3.2 Large-Scale Training with Self-Supervision, ‘Optimization’]. At 61,440 GPU-hours this is 61,440 / 256 = 240 hours, ten days of wall-clock time (our arithmetic). The global self-distillation degrades the patch features over long training, so a second phase adds a *Gram anchoring* loss, which pushes the Gram matrix of the student towards that of an earlier model [Siméoni et al. 2025, Section 4.2 Gram Anchoring Objective], the matrix of pairwise dot products of patch features in an image. The authors note that for efficiency, we start only after $1$ M iterations [Siméoni et al. 2025, Section 4.2 Gram Anchoring Objective], and that the late application of $\mathcal{L}_{\text{Gram}}$ still manages to “repair” very degraded local features [Siméoni et al. 2025, Section 4.2 Gram Anchoring Objective]. They update the Gram teacher every 10k steps for a maximum of three updates [Siméoni et al. 2025, Appendix C Implementation Details], and a final high-resolution phase trains for 10k additional iterations [Siméoni et al. 2025, Section 5.1 Resolution Scaling]. The total length of the Gram phase is not stated.

#### Teacher and view overhead in other recipes (research level)

In DINO’s ablation (ViT-S/16 on two 8-GPU machines, ImageNet linear-probe top-1), ten local 96² crops reach a higher accuracy in fewer hours than two global crops alone, at a higher memory cost: $72.5\%$ after $46$ hours of training without multi-crop [Caron et al. 2021, Section 5.4 Compute requirements] (300 epochs) against 74.6% in 24 hours with them (100 epochs), using 15.4 GB of memory per GPU against 9.3 GB without them (Caron et al. 2021). Extra views can therefore pay for themselves in fewer iterations. The accounting above counts cost per image, not cost to a given accuracy. In I-JEPA, the target encoder runs a forward pass over the full image at every step, the analogue of DINO’s teacher pass. In MAE there is no teacher at all, and the decoder’s cost is small, 9% FLOPs per token vs. ViT-L [He et al. 2021, Section 4.1 Main Properties, ‘Decoder design’] for the default decoder (He et al. 2021).

## 3. Pixel targets and latent targets

**In short.** MAE makes each training step cheap by encoding only a quarter of the image, but it trains for many steps: its reported models see each image 1,600 times. I-JEPA’s steps are slightly more expensive, because a second network computes the targets, but its authors report that it needs about five times fewer of them. Combining the two (5 divided by 1.07), I-JEPA should need about 4.7 times less compute than MAE; the paper reports more than ten times. The saving comes from fewer iterations, not cheaper ones. The paper does not state what an iteration counts. MAE trains with twice I-JEPA’s batch size, so the two schedules differ by 5.3 times in images seen but by 2.7 times in optimiser steps. Part of the reported factor is not explained (Figure 4).

### Compute as iterations times cost per iteration

For any recipe,

$$
C = \text{iterations} \times \text{cost per iteration}.
$$

MAE lowers the second factor: the encoder sees 49 of 196 tokens. It does not lower the first. The reported MAE models are trained for 1,600 epochs (an epoch is one pass over the dataset). MAE’s own timing for ViT-L is that our MAE’s training time is 31 hours for 1600 epochs [He et al. 2021, Section 4.2 Comparisons with Previous Results, ‘Comparisons with self-supervised methods’] on 128 TPU-v3 cores (He et al. 2021). The target is the pixel values of the masked patches, which must be predicted in full detail, including the parts of the image that matter little for recognition. I-JEPA’s authors argue that representation targets avoid this. Their wording is a hypothesis, that pixel-level details are “potentially eliminated” (background section).

I-JEPA (Assran et al. 2023) changes both factors. Its targets cost an extra forward pass of the target encoder: I-JEPA introduces extra overhead by computing targets in representation space (about 7% slower time per iteration) [Assran et al. 2023, Section 7 Scalability, ‘Model Efficiency’]. But since I-JEPA converges in roughly $5\times$ fewer iterations, we still see significant compute savings in practice [Assran et al. 2023, Section 7 Scalability, ‘Model Efficiency’]. Its ViT-H/14 is trained for 300 epochs on IN1k [Assran et al. 2023, Table 5] (IN1k is ImageNet-1K), against MAE’s 1,600. 1,600 / 300 = 5.3 is a ratio of images seen. The batch sizes differ: MAE pretrains with a batch size of 4,096 [He et al. 2021, Table 8] and I-JEPA with a default batch size of 2,048 [Assran et al. 2023, A.1 Pretraining, ‘Optimization’], so the ratio of optimiser steps is (1,600 / 4,096) / (300 / 2,048) = 2.7 (our arithmetic). The epoch counts agree with “roughly 5× fewer iterations” only if an iteration means a fixed number of images. The paper does not say, and it does not say whether the 7% is per step or per image.

Written for both methods, with MAE’s cost per iteration as the unit, under three readings of “iteration” (our arithmetic):

$$
\frac{C_{\text{MAE}}}{C_{\text{I-JEPA}}} = \underbrace{\frac{5}{1.07} = 4.7}_{\text{the paper's two factors}}, \qquad \underbrace{\frac{5.33}{1.07} = 5.0}_{\text{images seen, 7\% per image}}, \qquad \underbrace{\frac{2.67}{1.07} = 2.5}_{\text{optimizer steps, 7\% per step}} .
$$

The step reading is the same as charging I-JEPA’s 7% to steps of half MAE’s batch: per image, I-JEPA then costs 2 × 1.07 = 2.14 times what MAE does, and 5.33 / 2.14 = 2.5.

The paper’s own summary is larger. Pretraining a ViT-H/14 takes less than 1,200 GPU-hours, which is over $2.5\times$ faster than a ViT-S/16 pretrained with iBOT\[79\] and over $10\times$ more efficient than a ViT-H/14 pretrained with MAE [Assran et al. 2023, Section 1 Introduction]. The factor of 10 is read from the paper’s plot of GPU-hours against accuracy. The text does not decompose it into iterations and cost per iteration. Taking the paper’s two factors at face value accounts for 4.7 of it; reading the schedules in optimiser steps accounts for only 2.5. Possible sources of the remainder (the unstated unit of an iteration, hardware or implementations of the two runs, or the accuracy level at which the curves are compared) are not stated. MAE’s own timing is on TPU-v3 cores (§1) and cannot be placed on I-JEPA’s GPU-hour axis with the texts read here.

**Figure 4.** Compute as iterations × cost per iteration, MAE against I-JEPA (ViT-H), drawn as rectangles to scale: width is the number of iterations relative to I-JEPA’s, height the cost per iteration relative to MAE’s. I-JEPA’s rectangle is slightly taller and much narrower: its saving comes from fewer iterations. The decomposition gives 4.7× with the paper’s two factors (5.0× in images seen, 2.5× in optimiser steps). The reported “over 10×”, read from GPU-hour curves and not decomposed in the text, is marked beyond it. *Try:* switch between the text’s “5× fewer iterations”, images seen (1,600 against 300 epochs), and optimiser steps (the same epochs at batch 4,096 against 2,048). Simplifications: relative units. The 7% slowdown is applied in whichever unit is chosen. Hardware and the accuracy at which the methods are compared are ignored.

#### Cost of the pixel target (research level)

The direct evidence on cost is one comparison: on ImageNet-1K with ViT-H, a latent-target method converged in fewer epochs than MAE. That comparison does not isolate the target: I-JEPA also differs in masking (blocks rather than random patches), in having a predictor and an EMA target encoder, and in its schedule. I-JEPA’s own ablation does change only the target, on ViT-L/16: the semantic level of the I-JEPA representations degrades significantly when the loss is applied in pixel space [Assran et al. 2023, Table 7], from 66.9% top-1 with representation targets after 500 epochs to 40.7% with pixel targets after 800 [Assran et al. 2023, Table 7] (linear probe trained on 1% of the ImageNet-1K labels). That ablation reports accuracy, not compute. No run in either paper compares the cost of the two targets at equal accuracy. MAE’s steps are cheap: we reduce the overall training FLOPs by 3.3 $\times$ [He et al. 2021, Section 4.1 Main Properties, ‘Mask token’] by removing mask tokens from the encoder (He et al. 2021). The cost of a pixel target shows up as the number of epochs, not the cost of each. Lecture 2 treats objectives that remove the teacher network altogether.

## 4. Sequence length and the quadratic term

**In short.** A transformer layer does two kinds of work: work for each token on its own (projections and the feed-forward network), which grows in proportion to the number of tokens, and attention, which compares every token with every other and so grows with its square. For one 224 px image the second kind is about 3% of a ViT-L layer’s arithmetic. For a 16-frame video clip it is about 20%, for a 1,024 px page 40%, and for the 64-frame, 384 px clips of V-JEPA 2’s speed comparison 75%. Lower resolution early in training, as V-JEPA 2 does, avoids most of this cost (Figure 5).

### Token counts

The number of tokens is set by the input and the patch size:

- one 224 × 224 image at patch 16: 14 × 14 = 196 tokens,
- a 16-frame 224 × 224 clip, cut into tubelets of size $2\times 16\times 16$ [Assran et al. 2025, Section 2.1 Methodology, ‘Architecture’] (two frames by 16 × 16 pixels) as in V-JEPA 2 (Assran et al. 2025): 8 × 14 × 14 = 1,568 tokens,
- a 1,024 × 1,024 document page at patch 16: 64 × 64 = 4,096 tokens,
- V-JEPA 2’s main training phase, 16-frame clips at 256 × 256: 8 × 16 × 16 = 2,048 tokens, and
- the 64-frame, 384 × 384 clips at the end of the schedule behind its 8.4× figure: 32 × 24 × 24 = 18,432 tokens.

V-JEPA 2’s settings table lists 16 frames for the main phase and 64 for the cooldown [Assran et al. 2025, Table 9], with the main phase at 16-frame, $256\times 256$ -resolution videos [Assran et al. 2025, Section 2.4 Pretraining Recipe, ‘Efficient Progressive-Resolution Training’]. For the cooldown the same table lists crop sizes of 256, 384 and 512 px [Assran et al. 2025, Table 9]. The comparison behind the 8.4× cools down at $384\times 384$ [Assran et al. 2025, Figure 5], while the model-scaling runs cool down using 64 frames at $256\times 256$ [Assran et al. 2025, Figure 5]. The 384 px setting is the one used below.

### FLOPs of one layer

For a layer of width $d$ with $N$ tokens and a feed-forward network four times as wide, the forward pass costs, counting a multiply-add as two FLOP (our derivation):

$$
F_{\text{layer}} = \underbrace{24\,N d^2}_{\text{per-token work}} + \underbrace{4\,N^2 d}_{\text{attention}}, \qquad \text{attention share} = \frac{4N}{4N + 24d}.
$$

The first term counts the query, key, value, and output projections ($4 \times 2Nd^2$) and the two feed-forward matrices ($2 \times 2 \cdot 4Nd^2$); the second the scores $QK^\top$ and the weighted sum of values ($2 \times 2N^2 d$). Kaplan et al. count the same two kinds of work per token, $C_{\rm forward}\approx 2N+2n_{{\rm layer}}n_{{\rm ctx}}d_{{\rm model}}$ [Kaplan et al. 2020, Section 2.1 Parameter and Compute Scaling of Transformers] where their $N \approx 12 n_{\text{layer}} d^2$ is the number of parameters (not our token count $N$) and $n_{\text{ctx}}$ the number of tokens, and note that for contexts and models with $d_{{\rm model}}>n_{\rm ctx}/12$, the context-dependent computational cost per token is a relatively small fraction [Kaplan et al. 2020, Section 2.1 Parameter and Compute Scaling of Transformers] of the total (Kaplan et al. 2020). Their parameter term, $2N = 24 n_{\text{layer}} d^2$ per token, is ours; their attention term, $2 n_{\text{ctx}} d$ per token and layer, is half of our $4Nd$. Causal masking, where each token attends only to the tokens before it, would account for the factor of two, but their text does not give a reason (our reading). The factor moves the crossover: their criterion corresponds to the two terms being equal at $n_{\text{ctx}} = 12d$, ours at $N = 6d$.

Worked numbers for ViT-L, $d = 1{,}024$ (our arithmetic):

| Input | Tokens $N$ | Attention pairs relative to 196 | Attention share of layer FLOPs |
|:---|---:|---:|---:|
| 224 px image | 196 | 1× | 3.1% |
| 16-frame 224 px clip | 1,568 | 64× | 20.3% |
| 16-frame 256 px clip | 2,048 | 109.2× | 25.0% |
| 1,024 px page | 4,096 | 436.7× | 40.0% |
| 64-frame 384 px clip | 18,432 | 8,844× | 75.0% |

The attention term equals the per-token work at $N = 6d$, 6,144 tokens for ViT-L. Below that, cost grows almost linearly in tokens. Above it, it grows almost quadratically.

**Figure 5.** The two terms of one layer’s forward FLOPs, drawn as areas to scale: an $N \times 6d$ strip for the per-token work ($24Nd^2$) and an $N \times N$ square for attention ($4N^2d$), both multiplied by the same $4d$. At 1,568 tokens (a 16-frame clip) the square is a fifth of the total. It overtakes the strip at $N = 6d$. *Try:* step through 196, 1,568, 2,048, 4,096, and 18,432 tokens and watch the square grow from a sliver to three quarters of the layer. At the research level, switch the width to ViT-g’s 1,408 (still with a four-times feed-forward network. ViT-g’s own is 6,144 wide). Simplification: FLOPs of a standard layer with a four-times feed-forward network, not wall-clock time. Masking, predictors, and fused attention kernels are ignored.

### Progressive resolution in V-JEPA 2

V-JEPA 2 (Assran et al. 2025) avoids most of the long-sequence cost by training at low resolution first. A ViT-g trained on 64 × 384 × 384 inputs from the start would have required roughly 60 GPU-years (§1). With low resolution first, the authors achieve an $8.4\times$ reduction in GPU time [Assran et al. 2025, Section 2.4 Pretraining Recipe, ‘Efficient Progressive-Resolution Training’], while the caption of the corresponding figure says that Progressive training provides up to 8 $\times$ speedup [Assran et al. 2025, Figure 5]. How the progressive schedule works, and the other ways of reducing tokens, are the subject of Lecture 3.

#### A plausibility check of the 8.4× (research level)

The size of the saving can be estimated from the token counts (our arithmetic). The text describes a 12K-iteration warmup and 228K constant iterations at 16 frames and 256 px, then 12K cooldown iterations at 64 frames and 384 px. The figure caption instead gives 252K iterations at 16 frames / $256\times 256$ resolution, followed by 12K cooldown iterations [Assran et al. 2025, Figure 5]. Take the text’s schedule (240K + 12K) against 252K iterations at full length, with the cooldown at the comparison’s 384 px. With cost linear in tokens, where a cooldown clip has 9 times the tokens of a main-phase clip (18,432 / 2,048),

$$
\frac{252 \times 9}{240 + 12 \times 9} = \frac{2{,}268}{348} = 6.5 .
$$

With the per-layer FLOP count at ViT-g’s size (width 1408 and MLP size 6144 for the 1B-parameter ViT-g [Assran et al. 2025, Table 12]), whose MLP is wider than $4d$, the formula above takes its general form $8Nd^2 + 4Ndm + 4N^2d$ with MLP size $m = 6{,}144$ (it reduces to $24Nd^2 + 4N^2d$ when $m = 4d$). A cooldown clip then costs about 22 times a main-phase clip, and the ratio rises to 11.1. The reported 8.4× lies between the two estimates. Neither is a bound: the exact value depends on masking (the encoder of a JEPA sees only the context tokens), the predictor, and the implementation, which act in different directions and are not in the simple count.

## 5. Redundancy in web data

**In short.** Large web image collections contain many near-copies of the same content, and much of the data a model sees late in training teaches it little: it has learnt those examples already, or they are too noisy to learn. Every such example still costs a full training step. How to find and drop them is the subject of Lecture 4; here we only state the size of the problem.

The fourth driver is the data itself. SemDeDup (Abbas et al. 2023) searches for *semantic duplicates*, data pairs which are semantically similar, but not exactly identical [Abbas et al. 2023, Abstract], by comparing the embeddings of a pretrained model. On LAION, a web collection of image–text pairs, it finds 50% of examples containing at least one semantic duplicate [Abbas et al. 2023, Section 1 Introduction] at its similarity threshold. This is not the same as half of the data being redundant: a pair of duplicates counts twice among those examples, and only one of them needs to go. The same paragraph reports how much could be removed: we reduced the size of our LAION training set by 50% with minimal performance loss [Abbas et al. 2023, Section 1 Introduction], for the CLIP models of that study.

Redundancy also arises during training, as examples are learnt. RHO-LOSS (Mindermann et al. 2022) describes the problem: most computation and time is wasted on redundant and noisy points that are already learnt or not learnable [Mindermann et al. 2022, Abstract]. Its remedy, selecting the examples whose loss could still be reduced, and the later batch-level methods are treated in Lecture 4, together with the curation that DINOv3 applies to its web data.

## 6. Distillation as amortisation and the break-even point

**In short.** Distilling a student from a teacher is cheap, but the teacher had to be trained first. If one team trains the teacher and the students, the teacher’s cost is shared among the students, and it pays for itself only after a certain number of them: a few, if each distilled student saves a lot compared with training it from scratch; hundreds, if the whole project that produced the teacher is charged to it. For a team that downloads a published teacher, the teacher costs nothing extra, and distillation pays from the first student. Figure 6 lets the reader move the three costs.

### Three costs and one inequality

Let (i) $C_T$ be the cost of training the teacher, once, (ii) $C_S$ the cost of distilling one student from it, and (iii) $C_F$ the cost of training a student of the same quality from scratch. With $K$ students sharing one teacher, the cost per student is

$$
\bar C(K) = \frac{C_T}{K} + C_S .
$$

Distillation is cheaper than training from scratch when $\bar C(K) < C_F$, that is when $C_T/K < C_F - C_S$, or

$$
K > K^* = \frac{C_T}{C_F - C_S} \qquad (\text{provided } C_F > C_S).
$$

This takes all students to cost the same. A family of different sizes has a from-scratch cost $C_{F,k}$ and a distillation cost $C_{S,k}$ for each student $k$, and distillation pays when

$$
\sum_{k=1}^{K} \left(C_{F,k} - C_{S,k}\right) > C_T .
$$

$K^*$ is then the number of students needed when those with the largest margins are counted first. With equal students the sum is $K(C_F - C_S)$ and the condition is the one above.

The total saved over $K$ students is $S(K) = K(C_F - C_S) - C_T$, positive exactly when $K > K^*$. At $K = K^*$ the two routes cost the same. Savings start with the next whole student. $K^*$ is inversely proportional to the margin $C_F - C_S$, so a small error in the from-scratch cost $C_F$ moves it a great deal when the margin is small.

### Worked numbers

No student cost is reported for DINOv3, so the following values of $C_F$ and $C_S$ are hypothetical. Take the flagship run as $C_T$ = 61,440 H100-hours, a from-scratch student at $C_F$ = 15,000 and a distilled one at $C_S$ = 1,500 (our arithmetic):

- $K^* = 61{,}440 / (15{,}000 - 1{,}500) = 61{,}440 / 13{,}500 = 4.55$: distillation is cheaper from the fifth student on.
- At $K = 9$: $61{,}440/9 + 1{,}500 = 8{,}326.7$ H100-hours per student against 15,000, and $S(9) = 9 \times 13{,}500 - 61{,}440 = 60{,}060$ H100-hours saved in total.
- With the whole project’s 9M GPU-hours as $C_T$ (the paper does not name the GPU types. We count them as H100-hours, like the flagship run): $K^* = 9{,}000{,}000 / 13{,}500 = 666.7$, so 667 students. The paper’s emissions are consistent with the H100 reading: with its stated thermal design powers of 400 W for an A100 and 700 W for an H100 [Siméoni et al. 2025, Section 9 Environmental Impact], its PUE of 1.1, and 0.385 kg CO₂eq per kWh, 9M H100-hours give 9,000,000 × 0.7 kW × 1.1 × 0.385 kg = 2,668 t, close to the reported 2,600 t, and 9M A100-hours would give 1,525 t (our arithmetic).

DINOv3 has nine students on web data: 5 ViT-S/S+/B/L/H+ models distilled from the ViT-7B [DINOv3 model card, You need to agree to share your Hugging Face information to access this model] and 4 ConvNeXt models (T, S, B, L) distilled from the ViT-7B [DINOv3 model card, You need to agree to share your Hugging Face information to access this model]. With the hypothetical costs, nine students are past the break-even if only the flagship run is charged to the teacher, and far short of it if the whole project is. Which charge is right depends on what the project’s other runs were for: ablations that shaped the recipe are part of what it cost to obtain the teacher; evaluations of the students are not.

**Figure 6.** Cost per student, $C_T/K + C_S$ (teal curve), against the number of students $K$, with the from-scratch cost $C_F$ (dashed). They cross at $K^*$ (ochre). The shaded rectangle has width $K$ and height $C_F - \bar C(K)$. Its area is the total saving $S(K)$. At the caption state ($C_T$ = 61,440, $C_F$ = 15,000, $C_S$ = 1,500 H100-hours, $K$ = 9), $K^*$ = 4.55 and the saving is 60,060. All students are taken to cost the same. *Try:* the preset “whole-project GPU-hours” ($K^*$ = 666.7), the preset “open-weight teacher” ($K^*$ = 0), and then lower $C_F$ towards $C_S$ and watch $K^*$ run away. The student costs in all presets are hypothetical: none is reported for DINOv3. At the research level, a further slider adds a per-student cost for teacher inference or data scoring.

#### Three corrections to the formula (research level)

*Teacher inference.* Distillation needs the teacher’s outputs on every training image, so $C_S$ includes teacher forward passes. For a large teacher these dominate: the inference cost for a large teacher can be orders of magnitude higher than for students [Siméoni et al. 2025, Section 5.2 Model Distillation, ‘Efficient Multi-Student Distillation’], which is why DINOv3 distils its students in parallel and shares the teacher’s forward passes among them (Siméoni et al. 2025). Counted per student, teacher inference raises $C_S$ and so $K^*$. Shared among the students trained together, it is divided by their number. Theia avoids it during training by precomputing teacher features once (§8). The cost of that extraction is not reported.

*A teacher wanted for its own sake.* If the teacher is itself a product, as DINOv3’s ViT-7B is, its cost would have been paid without any students: the marginal $C_T$ is zero, $K^* = 0$, and distillation pays from the first student. The same holds for every team that downloads open weights: for them $C_T$ is sunk.

*No from-scratch student of equal quality.* The formula assumes that a student of the same quality could be trained from scratch at cost $C_F$. DINOv2’s ablation suggests that may not exist: a ViT-L/14 distilled from ViT-g/14 against one trained from scratch, and the distilled model outperforms the one trained from scratch on all 12 benchmarks [Oquab et al. 2023, Section 6.5 Impact of Knowledge Distillation]. If no from-scratch run reaches the distilled quality, $C_F$ is undefined at equal quality, and the comparison becomes one of quality per unit of compute, which the papers read here do not report at equal budgets.

## 7. Distillation from one teacher on a small dataset: Proteus

**In short.** The data used to pretrain the large public vision models is often not released. Proteus distils such a model into a smaller, randomly initialised one using only ImageNet-1K, 1.2 million images, about 0.06% of the two billion of a large CLIP training set. It drops the parts of classical distillation that tie the student to ImageNet’s thousand classes, and matches the teacher’s features at three levels: the summary token, the patch tokens, and the final feature. A large student distilled this way matches DINOv2’s own model of the same size on classification. A small one trains in about 240 A100-hours on eight A100 GPUs, not counting the teacher’s training.

### Motivation and set-up

Proteus (Zhang et al. 2024) starts from a practical problem with foundation models: they demand tremendous training resources, and the training data is often inaccessible, e.g., CLIP, DINOv2 [Zhang et al. 2024, Abstract]. Its proposal is to distil foundation models into smaller equivalents on ImageNet-1K without access to the original training data [Zhang et al. 2024, Abstract], transferring knowledge to a randomly initialised student network [Zhang et al. 2024, Section 1 Introduction]. The proxy set is the ImageNet-1K training split, approximately 1.2 million images distributed across 1,000 categories [Zhang et al. 2024, Section 3.1 Experimental Setup]. Against the two billion training pairs of OpenCLIP (an open reproduction of CLIP) this is 1.2M / 2B = 0.06%, and the authors report that Proteus-L/14 outperforms OpenCLIP-L/14\* (2B) using 0.06 $\%$ of its training data [Zhang et al. 2024, Section 1 Introduction], on average accuracy over 12 fine-grained classification datasets.

### Differences from classical distillation

Classical knowledge distillation trains a student on the teacher’s class probabilities and on the true labels. Proteus finds both choices harmful when the goal is a general-purpose backbone and the data is a small proxy set: We first combat dataset bias and find the introduction of one-hot labels and the projection head in the conventional knowledge distillation setting [Zhang et al. 2024, Section 1 Introduction] is the cause of the bias. Two reasons are given. First, the Cross-Entropy (CE) loss, which leverages the information of one-hot labels, can lead to dataset bias as the model tends to memorise the training images and classes [Zhang et al. 2024, Section 2.1 Proxy Dataset]. Second, class logits project the features onto ImageNet’s 1,000 dimensions, which are discarded downstream: the generation of class logits $p$ implicitly introduces dataset bias because the intermediate features are projected onto a pre-defined dimension [Zhang et al. 2024, Section 2.1 Proxy Dataset]. Proteus therefore distils features, not logits, and uses no labels.

### Three losses in one form

Proteus conducts distillation across three different levels of training objectives, i.e., token-level, patch-level, and feature-level [Zhang et al. 2024, Section 2.2 Proxy Task]. Each level uses a light projection head $g$ on the student (for the tokens, the combination of Layer Normalization (Ba et al., 2016) and a linear layer [Zhang et al. 2024, Section 2.2 Proxy Task]) and a squared $L_2$ distance to the teacher’s output of the same kind. With $s$ the student, $t$ the teacher, $x$ the image, $x_{\text{mask}}$ a second view with masked patches, and $s_{\text{feat}}$, $t_{\text{feat}}$ the last-layer feature maps (all tokens) on the unmasked image:

$$
\begin{aligned}
\mathcal{L}_{\text{token}} &= \lVert g_{\text{tok}}(s_{\text{[CLS]}}(x)) - t_{\text{[CLS]}}(x)\rVert_2^2, \\
\mathcal{L}_{\text{patch}} &= \lVert g_{\text{pat}}(s_{\text{patch}}(x_{\text{mask}})) - t_{\text{patch}}(x)\rVert_2^2 \quad \text{(on masked positions)}, \\
\mathcal{L}_{\text{feat}} &= \lVert g_{\text{feat}}(s_{\text{feat}}(x)) - t_{\text{feat}}(x)\rVert_2^2, \\
\mathcal{L} &= \mathcal{L}_{\text{token}} + \mathcal{L}_{\text{patch}} + \mathcal{L}_{\text{feat}} .
\end{aligned}
$$

The feature level, on the last-layer feature [Zhang et al. 2024, Section 2.1 Proxy Dataset], is there for dense tasks, since the token level alone cannot guarantee decent performance on dense prediction tasks like semantic segmentation or depth estimation [Zhang et al. 2024, Section 2.2 Proxy Task]. For the patch level, an additional view $x_{mask}$ will be generated where the patches are randomly masked [Zhang et al. 2024, Section 2.2 Proxy Task], and the student must recover the teacher’s patch tokens computed on the unmasked image, as in iBOT (background section). The three weights are 1: the authors simply set them to 1 in our implementations without additional fine-tuning [Zhang et al. 2024, Section 2.2 Proxy Task].

### Evidence

In the main result, when leveraging DINOv2-g/14 as the teacher, Proteus-L/14 matches the performance of the Oracle method DINOv2-L/14 (142M training data) across 19 benchmarks [Zhang et al. 2024, Abstract], where the “oracle” is DINOv2’s own distilled ViT-L trained on its 142M-image dataset. On classification the match is close. ImageNet linear-probe accuracy is 86.2 for Proteus-L/14 on 1.2M images [Zhang et al. 2024, Table 7] against 86.3 for DINOv2-L/14 on 142M [Zhang et al. 2024, Table 7], and the average over twelve fine-grained datasets is 91.0 for both (CLIP-L 89.1, OpenCLIP-L trained on 2B pairs 89.3, and SynCLR-L, trained on 600M synthetic images, 90.5, in the same table). The paper states the gap: When scaling up to ViT-L, DINOv2-L outperforms Proteus-L by 0.1 $\%$ with a much larger training set [Zhang et al. 2024, Section 3.3 Compressing DINOv2, ‘3.3.2 Scaling Up’]. On dense tasks the match depends on size. At ViT-S, for depth estimation, Proteus clearly outperforms other baseline methods but lags behind the Oracle method DINOv2 [Zhang et al. 2024, Section 3.3 Compressing DINOv2, ‘3.3.1 Target Model: ViT-S’]. With fine-tuned heads at larger sizes, the discrepancy between Proteus and the Oracle model DINOv2 decreases with the expanding model size [Zhang et al. 2024, Section 3.3 Compressing DINOv2, ‘3.3.2 Scaling Up’], and Proteus-L even outperforms DINOv2-L in depth estimation task on the NYU-Depth V2 dataset [Zhang et al. 2024, Section 3.3 Compressing DINOv2, ‘3.3.2 Scaling Up’]. The proxy set can be smaller still: in ablations where all ViT-S/14 models are distilled from DINOv2-B/14 [Zhang et al. 2024, Section 3.5 Analysis on Proxy Dataset], the ImageNet linear probing accuracy only decreases by 1.8 $\%$ when we sample 200 classes [Zhang et al. 2024, Section 3.5 Analysis on Proxy Dataset] of the 1,000.

On ADE20K segmentation with a fine-tuned UperNet head (a standard segmentation decoder), Proteus-B reaches 52.5 mIoU against SynCLR-B’s 53.4: SynCLR ViT-B/16, trained on 600M synthetic images, reaches 53.4, and Proteus ViT-B/14 on 1.2M real images 52.5 [Zhang et al. 2024, Table 16], where †Proteus is distilled from SynCLR ViT-L/14 [Zhang et al. 2024, Table 16]. The comparison is a ViT-B distilled on 1.2M real images against a ViT-B trained on the teacher’s 600M synthetic images. It shows a 0.9-point gap to an equal-size model trained on the teacher’s data, not a loss of a small student below its teacher.

### Cost

Proteus follows the training recipe of DeiT (Touvron et al., 2021) for 300-epoch training and conduct the experiments on 8 A100 GPUs [Zhang et al. 2024, Section 3.1 Experimental Setup]. Its appendix table lists 30 training hours for Proteus ViT-S/14 from DINOv2-B/14 [Zhang et al. 2024, Table 19], and the accompanying text says that we measure the time on the same platform, i.e., 8 A100 GPUs [Zhang et al. 2024, A.8 Training Efficiency]. Read as wall-clock hours on that platform, this is 30 × 8 = 240 A100-hours (our multiplication). Its teacher, DINOv2-B/14, was itself distilled from DINOv2-g (background section), so the teacher’s cost is DINOv2-g’s 22,016 A100-hours plus an unreported distillation run. Against the 22,016 alone, the student’s 240 hours are 1.1%. In the terms of §6 this is a marginal cost $C_S$, with $C_T$ paid by DINOv2’s authors.

## 8. Distillation from several teachers: agglomerative models

**In short.** Different pretrained models are good at different things: CLIP at matching images to text, DINOv2 at general visual features, SAM (the Segment Anything Model) at segmentation. Agglomerative distillation trains one student to reproduce all of them at once, through a small separate head per teacher on top of a shared backbone. The first such model, AM-RADIO, behaved like DINOv2 at low input resolution and like SAM at high resolution. Its authors attribute this to the partitioned training, in which only SAM supervised it at high resolution. RADIOv2.5 fixed this by letting every teacher supervise the student at every resolution (Figure 7). Theia applies the idea to robot learning, with three teachers, in about 150 H100-hours, not counting the teachers’ training. In Earth observation, students distilled from published geospatial models on one GPU score higher than the released models of the same size, on average over nine segmentation tasks.

### Shared backbone and per-teacher heads

An agglomerative student has one backbone $\phi$ and a light adaptor head $a_i$ per teacher $i$. With $t_i(x)$ the teacher’s features of image $x$ and weights $\lambda_i$, the loss is

$$
\mathcal{L}(x) = \sum_i \lambda_i\, \delta\big(a_i(\phi(x)),\, t_i(x)\big),
$$

where $\delta$ is a distance whose form depends on the output matched. AM-RADIO matches the summary vector with a cosine distance, $L_{\text{summary}} = \sum_i \lambda_i L_{\text{cos}}$ [Ranzinger et al. 2023, Section 3.4 Loss Formulation], with weights of 1 for CLIP and DINOv2 and 0 for SAM [Ranzinger et al. 2023, Section 3.4 Loss Formulation, ‘3.4.1 Loss Balancing’], and the spatial features with cosine plus smooth L1 (below). AM-RADIO (Ranzinger et al. 2023) uses a simple 2-layer MLP, with a LayerNorm and GELU in between [Ranzinger et al. 2023, Section 3.2 Adaptor Heads] as head, and for each teacher, we employ two heads, one for the summary vector, and one for the spatial features [Ranzinger et al. 2023, Section 3.2 Adaptor Heads]. For the spatial features it uses a combination of cosine similarity and smooth L1 [Ranzinger et al. 2023, Section 3.4 Loss Formulation], weighted, with $\alpha$ for the cosine term and $\beta$ for the smooth L1 term, by $\alpha=0.9$ and $\beta=0.1$ [Ranzinger et al. 2023, Section 3.4 Loss Formulation]. Its teachers are 3 seminal teacher model families: CLIP \[51\], DINOv2 \[48\], and SAM \[35\] [Ranzinger et al. 2023, Section 3.1 Overview], and no labels are used.

### Mode switching in AM-RADIO

AM-RADIO was trained in two stages: first with CLIP+DINOv2 for 300k steps at 256px, and second with CLIP+DINOv2 at 432px plus SAM at 1024px for 300k steps [Ranzinger et al. 2023, Section 4 Implementation Details]. In the second stage the GPUs were split: 64 GPUs, half of which get the CLIP+DINOv2 group with batch size 32 per GPU and input resolution 432, and the other half get SAM [Ranzinger et al. 2023, Section 4 Implementation Details] at 1024 px. So at high resolution, only SAM ever supervised the student. RADIOv2.5 (Heinrich et al. 2025 (RADIOv2.5)) describes the consequence: at resolutions up to 512², the features most closely resemble those of DINOv2 [Heinrich et al. 2025 (RADIOv2.5), 3.1. Achieving Multi-Resolution Robustness], and above that the model behaves like SAM, which is intuitive given the fact that in the high-resolution regime the student only sees SAM features [Heinrich et al. 2025 (RADIOv2.5), 3.1. Achieving Multi-Resolution Robustness]. The SAM-like features even inherit SAM’s windowed attention: As resolution increases, RADIOv2.1 features resemble SAM’s, even showing VitDet windowing artefacts [Heinrich et al. 2025 (RADIOv2.5), 4.1. Scale Equivariance] (RADIOv2.1 is another name for AM-RADIO [Heinrich et al. 2025 (RADIOv2.5), 4.1. Scale Equivariance]. ViTDet is the ViT variant with windowed attention on which SAM’s image encoder is built). AM-RADIO’s own measurement places the jump elsewhere for its DINOv2 head: At 720px, there is a sudden jump in the error [Ranzinger et al. 2023, Figure 5]. AM-RADIO also names the partitioned training as the likely cause.

### Changes in RADIOv2.5

RADIOv2.5 introduces a multi-resolution training strategy that fixes mode switching [Heinrich et al. 2025 (RADIOv2.5), 1. Introduction]: every teacher supervises the student at every training resolution. Two mechanisms make this possible. DINOv2 needs no special treatment, since DINOv2 can infer images at any resolution [Heinrich et al. 2025 (RADIOv2.5), 4.2. Multi-Resolution Training]. For a CLIP teacher, whose features have a lower resolution than the student’s, we interpolate student features down to the resolution of the teacher’s features before applying the loss function [Heinrich et al. 2025 (RADIOv2.5), 4.2. Multi-Resolution Training]. SAM works at 1024 px, and interpolating SAM features significantly deteriorates their quality [Heinrich et al. 2025 (RADIOv2.5), 4.2. Multi-Resolution Training], so for a student at a lower resolution the authors pad smaller images to 1024², then crop SAM features to the effective size of the unpadded image [Heinrich et al. 2025 (RADIOv2.5), 4.2. Multi-Resolution Training]. For a student at 512 px or below, a mosaic is more efficient: we can instead create a mosaic of k × k images, with k = ⌊ 1024 x ⌋ and x being the student resolution [Heinrich et al. 2025 (RADIOv2.5), 4.3. Mosaic Augmentation] ($k = \lfloor 1024/x \rfloor$), so that one SAM pass gives $k^2$ feature maps. For example, a student at 432² is trained with a 2×2 mosaic with 80-pixel padding around each image [Heinrich et al. 2025 (RADIOv2.5), 4.3. Mosaic Augmentation]. A third change balances the teachers: SAM’s activations are much larger than the others’, and the authors adopt the PCA-Hadamard Isotropic Standardization (PHI-S) method, achieving improved balance among teacher losses [Heinrich et al. 2025 (RADIOv2.5), 4.4. Teacher Loss Balancing]. PHI-S rotates teacher activations to evenly distribute variance across all channels and then uniformly scales them to obtain unit variance [Heinrich et al. 2025 (RADIOv2.5), 4.4. Teacher Loss Balancing]. The PHI-S paper (Ranzinger et al. 2024) shows why balancing is needed: under a plain mean squared error, SAM has much larger activation variance than any other model, which results in the Baseline model spending most of its energy trying to match SAM [Ranzinger et al. 2024, Section 4 Results]. Of the normalisations it compares (global and per-channel standardisation, three kinds of whitening, and PHI-S), PHI-S has the lowest average benchmark rank for both ViT-B/16 and ViT-L/16 students [Ranzinger et al. 2024, Section 4 Results]. The mapping is invertible, because we require the student to still estimate the true teacher distribution [Ranzinger et al. 2024, Section 2.2 Normalization], and after training it is folded into the adaptor: we can modify this layer after training to produce outputs in the original teacher space [Ranzinger et al. 2024, A.6 Normalization without runtime penalty], so it costs nothing at inference. For its ablations, the paper halves the schedule: Train for 300k steps instead of the 600k steps originally proposed [Ranzinger et al. 2024, Section 3 Implementation Details], at 256 px.

**Figure 7.** Which teacher supervises the student at which training resolution, in AM-RADIO (left) and RADIOv2.5 (right). In AM-RADIO, CLIP and DINOv2 supervise only at 256 and 432 px and SAM only at 1,024 px. Above 432 px the only teacher is SAM, and at high inference resolution the student’s features resemble SAM’s. RADIOv2.5 fills every cell: light cells are supervised through downsampled student features (CLIP) or through mosaics or padding (SAM). DINOv2 supervises at the student’s resolution throughout. AM-RADIO’s authors attribute the mode switch to the partitioned training that leaves these cells empty, and RADIOv2.5 fills them. *Try:* move the inference resolution past 512 px and read what each student’s features resemble. The columns are the training resolutions of both models, 256, 432, and 1,024 px. The slider is the inference resolution, which is why the student’s behaviour can change between columns. Simplifications: dark cells mean no resampling is drawn (CLIP teachers run at their own native input size, which is not drawn). AM-RADIO’s own figure puts the switch of its DINOv2 head at 720 px.

### Evidence

RADIOv2.5’s base model reaches 48.94 ADE20K mIoU with 98M parameters [Heinrich et al. 2025 (RADIOv2.5), 6. Related Work] under a linear probe. For DINOv2-g, three papers give linear-probe figures: (i) DINOv2’s own table, 49.0 mIoU for ViT-g/14 with a linear classifier (53.0 multiscale) [Oquab et al. 2023, Table 10], (ii) DINOv3’s table, at 1,024 patch tokens, 49.5 for DINOv2 g/14 [Siméoni et al. 2025, Table 3], and (iii) AM-RADIO’s table, DINOv2-g/14-reg with 1,137M parameters and 48.68 ADE20K mIoU [Ranzinger et al. 2023, Table 1]. The base student is thus close to a model 11.6 times its size (1,137 / 98): below the first two figures and above the third. Whether it matches or surpasses DINOv2-g cannot be read from these numbers: none was measured with RADIOv2.5’s protocol, and RADIOv2.5 trains the probe at three resolutions and reports the best result [Heinrich et al. 2025 (RADIOv2.5), 5.1. Evaluation Benchmarks] (512², 768², and 1,024²), while AM-RADIO evaluates DINOv2 with a training and evaluation crop size of 512 for RADIO, 518 for DINOv2 [Ranzinger et al. 2023, Section 5.3 Semantic Segmentation Linear Probing] and sliding-window inference. Within one paper and one protocol, agglomerative students come within half a point of DINOv2-g or exceed it. AM-RADIO’s table gives E-RADIO-L, with 391M parameters, 48.22 mIoU [Ranzinger et al. 2023, Table 1] and RADIO-ViT-H/16, with 653M, 51.34 [Ranzinger et al. 2023, Table 1], against 48.68 for DINOv2-g/14-reg: students of 0.34 and 0.57 times its size, the first 0.46 points below it and the second 2.66 above (our arithmetic). DINOv3’s table, at 1,024 patch tokens, gives 53.0 for AM-RADIOv2.5 g/14 [Siméoni et al. 2025, Table 3] against 49.5 for DINOv2 g/14, a student of the same size class. Neither table includes a student as small as RADIOv2.5-B. The same RADIOv2.5 table lists Theia (86M) at 35.55 [Heinrich et al. 2025 (RADIOv2.5), 6. Related Work], a much lower segmentation score for a student of similar size tuned for robotics.

Later releases change the teachers and the licence. According to a technical blog, C-RADIOv3 updates the teacher models with SigLIP2 [Voxel51 blog on C-RADIOv3, CVPR 2024 Might Spark Interest in Agglomerative Vision Models] and is released under the NVIDIA Open Model License, while the RADIOv2.5 checkpoints are for non-commercial use only [Voxel51 blog on C-RADIOv3, CVPR 2024 Might Spark Interest in Agglomerative Vision Models]. No model card or paper for C-RADIO was read for this lecture.

### Theia: three teachers for robot learning

Theia (Shang et al. 2024) distils for robot policies. It keeps only spatial features: we aim to distil all spatial tokens and leave the \[CLS\] token untouched [Shang et al. 2024, Section 3.1 Rich Spatial Representation]. Its heads are shallow CNNs to ensure that knowledge is distilled primarily into Theia’s visual encoder [Shang et al. 2024, Section 3.1 Rich Spatial Representation, ‘Feature Translators’], and its loss is a combination of cosine and smooth-L1 losses [Shang et al. 2024, Section 3.2 Training, ‘Distillation Objective’] per teacher, with loss weights set so that each teacher counts equally [Shang et al. 2024, Section 3.2 Training, ‘Distillation Objective’]. It chose its teachers by ablation: from five candidate vision foundation models (VFMs) [Shang et al. 2024, Section 4.4 Ablation Studies, ‘Selection of Teacher Models’] (CLIP, Depth-Anything, DINOv2, SAM, ViT), removing SAM and Depth-Anything was best, and we distil the rest of the three models (CDiV), which results in the best performance [Shang et al. 2024, Section 4.4 Ablation Studies, ‘Selection of Teacher Models’]: CLIP, DINOv2, and ViT. RADIO’s set of teachers does not outperform CDiV [Shang et al. 2024, Section 4.4 Ablation Studies, ‘Selection of Teacher Models’] for this purpose.

Theia trains on 1.2M images in ImageNet with a training time of about 150 GPU hours on NVIDIA H100 GPUs [Shang et al. 2024, Section 4.2 Simulation Results, ‘Theia Performance’], or exactly 50 epochs / 152 GPU hours on H100s [Shang et al. 2024, Table 7], on 8 NVIDIA H100 GPUs [Shang et al. 2024, Appendix B Training]. The teachers do not run during training: we pre-compute the features from all teacher models instead of doing inference on the fly [Shang et al. 2024, Appendix B Training]. Whether the extraction is in the 152 hours is not stated. Against DINOv3’s 61,440 H100-hours, 152 is 0.25% (our arithmetic), but the ratio compares a marginal student cost with a teacher that is not among Theia’s teachers. The costs that matter for Theia’s break-even are those of CLIP, DINOv2, and the supervised ViT. On four real-robot tasks, Theia-B with 86M parameters [Shang et al. 2024, Table 2] is compared with E-RADIO at 390M [Shang et al. 2024, Table 2] (4.5 times larger) and DINOv2-L at 303M [Shang et al. 2024, Table 2] (3.5 times), and Theia-B achieves the highest success rate across all tasks except Toy-Microwave Cooking [Shang et al. 2024, Section 4.3 Real World Robot Learning].

### Distillation for Earth-observation models

Earth observation, the imaging of the Earth’s surface by satellites with many spectral bands and several sensors, is a non-natural domain with published teachers. A study of geospatial foundation models (Hamon et al. 2026) notes that, unlike the DINO families, GeoFM families commonly follow the opposite practice [Hamon et al. 2026, Section 1 Introduction]: each size is pretrained separately. It distils instead: it distils frozen CROMA and TerraMind teachers into smaller Vision Transformers through patch-level feature matching [Hamon et al. 2026, Abstract], with the mean patch-level cosine distance [Hamon et al. 2026, Section 3 GeoFM Reuse through Feature Distillation] as loss and a two-layer GELU MLP as projection head [Hamon et al. 2026, Section 3 GeoFM Reuse through Feature Distillation], and all models are trained in mixed precision on a single GPU [Hamon et al. 2026, Section 4.1 Distillation protocol]. TerraMind (Jakubik et al. 2025) is an any-to-any generative, multimodal model for Earth observation [Jakubik et al. 2025, Abstract], pretrained from scratch.

*Cost.* Distilling TerraMind-Base required only 43 A6000 GPU-hours, approximately 0.5% of the reported cost of independent pretraining [Hamon et al. 2026, Abstract]. The reference cost is TerraMind’s: the study cites 9,216 A100 GPU-hours to pretrain TerraMind-Base [Hamon et al. 2026, Section 4.5 System cost], which matches TerraMind’s appendix, 12 days on 32 A100 GPUs [Jakubik et al. 2025, Section 9.2 TerraMind] (12 × 24 × 32 = 9,216), and 43 / 9,216 = 0.47% (our arithmetic). TerraMind’s main text gives a shorter run, 6 days on 32 NVIDIA A100 GPUs [Jakubik et al. 2025, Section 4.2 Pre-training], which would halve the reference to 4,608 hours and double the share to 0.93%. Either way the ratio sets A6000-hours against A100-hours, and the authors call their own comparison of this kind a marginal-cost comparison against reusing existing teachers, not a hardware-normalised training-efficiency experiment [Hamon et al. 2026, Section 4.5 System cost]. In the terms of §6, the 43 hours are a $C_S$; the $C_T$ of the TerraMind-Large teacher was paid by its authors.

*Results.* On nine segmentation tasks of the PANGAEA benchmark, distilled TerraMind Tiny, Small, and Base outperform their scale-matched released counterparts by 2.76, 3.02, and 1.87 mean IoU points [Hamon et al. 2026, Abstract]. The controlled case is CROMA: CROMA-KD-Base uses the released Base architecture and SSL4EO-S12 corpus [Hamon et al. 2026, Section 4.3 Efficient model-family derivation], and it improves over the released CROMA-Base by 2.05 points after 15 distillation epoch-equivalents rather than the released Base model’s 300 pretraining epochs [Hamon et al. 2026, Section 4.3 Efficient model-family derivation]. For TerraMind, the gains could also reflect its different student design [Hamon et al. 2026, Section 4.3 Efficient model-family derivation]. The CROMA pair is the nearest the papers read here come to a distilled student and a model trained from scratch with the same architecture on the same data, although not at equal compute and without the teacher’s cost.

*A natural-image teacher in this domain.* The same study evaluates DINOv3’s ViT-L on the same nine tasks: 58.71 mean mIoU [Hamon et al. 2026, Table 1] against 60.22 for TerraMind-Large [Hamon et al. 2026, Table 1], and TerraMind-Large is stronger on the multispectral mean, DINOv3-Large on the high-resolution mean [Hamon et al. 2026, Section 4.4 Unpaired multi-expert aggregation]. Distilling DINOv3 again on high-resolution satellite images gives no gain: the distilled DINOv3-KD family matches rather than improves the original DINOv3 family, which was already distilled from its largest checkpoint [Hamon et al. 2026, Section 4.3 Efficient model-family derivation]. A two-teacher student, TEDI, encodes multispectral and high-resolution RGB images with two patch embeddings feeding one shared Transformer, and two projection heads that map student features into the two teachers’ spaces [Hamon et al. 2026, Section 3.2 Unpaired multi-expert distillation], the frozen teachers being TerraMind-Large and DINOv3-Large. The authors note that TEDI also inherits its teachers’ biases [Hamon et al. 2026, Section 6 Discussion and Limitations]. Whether a teacher trained on natural images transfers to other non-natural domains, such as medical images, is one of the open questions of §12.

## 9. Distillation through data selection: SigLIP 2

**In short.** A teacher can transfer knowledge without its outputs ever appearing in the student’s loss. In the last stage of SigLIP 2’s training, the small models are trained on batches that a stronger teacher helped to choose: at every step, teacher and student score twice as many image–text pairs as will be used, and the half most worth learning is kept. The student’s loss is its ordinary one. The teacher’s knowledge reaches the student through the data it selects. The paper that proposed the method argues that this selection amounts to a form of distillation. The scoring, and the fine-tuning of the teacher for this stage, are costs that the break-even formula of §6 must include.

### Learnability

The selection rule comes from work on online data selection (RHO-LOSS, §5, and JEST (Evans et al. 2024)). For a batch $\mathcal{B}$, a learner with parameters $\theta$, and a reference (teacher) model with parameters $\theta^*$, the *learnability* score is the learner’s loss minus the reference model’s loss [Evans et al. 2024, Section 3.1 Model-based batch-selection criteria],

$$
s^{\text{learn}}(\mathcal{B}) = \ell(\mathcal{B} \mid \theta) - \ell(\mathcal{B} \mid \theta^*),
$$

high for data the learner has not learnt yet but the reference model has, so that it is learnable. In JEST’s words, it has the advantage of up-sampling data that is both unlearned and learnable [Evans et al. 2024, Section 3.1 Model-based batch-selection criteria]. JEST defines the filtering ratio $f=1-b/B$ , i.e. the proportion of data discarded at each iteration [Evans et al. 2024, Section 3.1 Model-based batch-selection criteria], for a kept batch $b$ drawn from a super-batch $B$. How the scores are computed and how whole batches are selected jointly is treated in Lecture 4.

### Selection as implicit distillation

ACID (Udandarao et al. 2024) proposes active data curation as effective distillation for contrastive multimodal pretraining [Udandarao et al. 2024, Abstract]. Its argument is that training on batches chosen by a reference model’s loss minimises a distillation objective: by curating data according to the reference model $\theta_{\text{ref}}$, we implicitly distil its knowledge via a novel data-driven objective, using a combination of model predictions and real labels as targets [Udandarao et al. 2024, Section 3.2 ACID : A ctive C uration as I mplicit D istillation]. Two consequences separate it from data selection for efficiency (Lecture 4). First, the reference model should be larger than the student, the reverse of earlier selection methods: ACID should instead benefit from pretrained reference models that are larger than the student model for scoring [Udandarao et al. 2024, Section 3.2 ACID : A ctive C uration as I mplicit D istillation], and in the paper’s sweep over ViT sizes from Ti to g, the B reference is best for the Ti student, L reference for S student, and g reference for B student [Udandarao et al. 2024, Section 4.2 ACID is an effective distillation method, ‘4.2.1 Scaling behaviour’]. Second, it competes with explicit distillation: ACID, without any additional complexity, still comprehensively outperforms all of the other distillation objectives [Udandarao et al. 2024, Section 4.2 ACID is an effective distillation method, ‘4.2.2 ACID outperforms standard di…] it was compared with, including feature matching, and is more effective for smaller students (Ti, S) than the larger B student, whereas this is the opposite for the Softmax-KD baseline [Udandarao et al. 2024, Section 4.2 ACID is an effective distillation method, ‘4.2.2 ACID outperforms standard di…]. Its best variant, ACED, combines ACID with a softmax contrastive distillation loss [Udandarao et al. 2024, Section 3.3 ACED : A ctive C uration & E xplicit D istillation]. The authors limit the claim: our results are limited in scope to contrastive training of VLMs [Udandarao et al. 2024, K.1 Limitations] (vision-language models), so whether selection distils a self-supervised image encoder is not tested.

### ACID in SigLIP 2

SigLIP 2 (Tschannen et al. 2025), an image–text encoder trained like CLIP but with a sigmoid loss on each image–text pair instead of a softmax over the batch, uses this for its smallest models: to maximise performance of the smallest fixed-resolution models (ViT-B/16 and ViT-B/32), we distil knowledge from a teacher (reference) model during a short fine-tuning stage [Tschannen et al. 2025, Section 2.5 Distillation via active data curation]. The distillation is implicit “distillation through data” using the ACID method [Tschannen et al. 2025, Section 2.5 Distillation via active data curation]: at every training step, the teacher model and the current learner model are used to score examples by their “learnability” [Tschannen et al. 2025, Section 2.5 Distillation via active data curation], and the scores are then used to jointly select an optimal batch of size 32k from a larger super-batch [Tschannen et al. 2025, Section 2.5 Distillation via active data curation], with a filtering ratio of 0.5 (i.e. super-batch size of 64k) [Tschannen et al. 2025, Section 2.5 Distillation via active data curation]. The student’s loss does not change: the models continue training these models for an additional 4B examples using just the sigmoid image-text loss [Tschannen et al. 2025, Section 2.5 Distillation via active data curation]. The teacher is a single strong teacher trained on the diverse data, the SigLIP 2 So400m model [Tschannen et al. 2025, Section 2.5 Distillation via active data curation], fine-tuned on a curated set, in place of the two teachers of ACED, which adds explicit distillation from a second teacher. The paper credits this stage with the B-sized models’ results, SigLIP 2’s improvements over the baselines are particularly significant for the B-sized models owing to distillation [Tschannen et al. 2025, Section 3.1 Zero-shot classification and retrieval], but reports no run of the same models without it.

### Cost of the selection

With a filtering ratio of 0.5, every trained example was chosen from two candidates, and each candidate was scored by two models, the learner and the teacher. Each trained example therefore costs four scoring forward passes, two of them through the larger teacher, on top of its own training pass (our arithmetic. The scoring may reuse the learner’s forward pass on the kept examples, which would lower the count by one). ACID’s own accounting is lower. It leaves the teacher out, because we can cache their embeddings [Udandarao et al. 2024, Appendix J Discussion on training cost vs baselines]: the reference model embeds each example once, outside the training loop. It reuses the learner’s forward pass on the kept examples. With $F_I$ and $F_T$ the forward costs of the student’s image and text encoders, an ordinary step costs $3(F_I + F_T)$, and at a filtering ratio of 0.8 scoring the super-batch with the student adds 4($F_I$ + $F_T$) [Udandarao et al. 2024, Appendix J Discussion on training cost vs baselines], 7/3x overhead compared to IID training [Udandarao et al. 2024, Appendix J Discussion on training cost vs baselines]. At SigLIP 2’s ratio of 0.5 the same accounting gives one extra student forward pass per trained example, $4/3$ of the cost of a step on a random batch, plus, unless the teacher’s embeddings are cached, one teacher pass over each candidate (our arithmetic). SigLIP 2 does not say whether it caches the teacher’s embeddings. ACID’s authors find the overhead worth paying: the ACID method trained for 3B examples outperforms Softmax-KD training at 13B examples [Udandarao et al. 2024, Appendix J Discussion on training cost vs baselines].

The teacher itself has a cost specific to these students: SigLIP 2’s authors take a single strong teacher trained on the diverse data (in this case, the SigLIP 2 So400m model) and fine-tune it for 1B examples on the high-quality curated dataset [Tschannen et al. 2025, Section 2.5 Distillation via active data curation]. That fine-tuning run is paid for the two B-sized students: in §6 it adds to $C_T$, or, since no other model uses the fine-tuned teacher, to the students’ shared $C_S$.

In the break-even of §6, the scoring belongs to $C_S$: a student trained by data selection is not cheaper per example than one trained on random batches; it is meant to need fewer examples. For the B/32 model the authors find leveraging a filtering ratio of 0.75 is worth the extra cost [Tschannen et al. 2025, Section 2.5 Distillation via active data curation], that is, four candidates per kept example. The research level of Figure 6 has a slider for such a per-student scoring cost.

## 10. Reported results

**In short.** Distilled students are cheap to train and, at the sizes reported, close to models that are larger or were trained on far more data: Proteus-L matches DINOv2-L on classification, RADIOv2.5-B comes close to DINOv2-g on segmentation, Theia-B beats larger encoders on three of four real-robot tasks, and geospatial students distilled on one GPU beat the released models of their size. But no paper compares distillation and from-scratch training of the same student at equal total compute, the reported student costs leave out the teachers and usually the teacher’s inference, and most comparisons cross papers with different evaluation protocols.

### Results by recipe

| Recipe | Teacher(s) | Data | Student | Reported cost | Headline result | Compared with | Comparability limit |
|:---|:---|:---|:---|:---|:---|:---|:---|
| DINOv3 students | ViT-7B (61,440 H100-h) | LVD-1689M | ViT-S to H+, ConvNeXt-T to L | not reported | family of 9 web students | from-scratch training (DINOv2 ablation, ViT-L only) | student costs unknown; teacher inference shared |
| Proteus | DINOv2-g/14 (and others) | ImageNet-1K, 1.2M | ViT-S/B/L | ViT-S (distilled from DINOv2-B/14): 30 h on 8 A100 | ImageNet linear 86.2 vs 86.3 (L) | DINOv2-L, 142M images | dense tasks lag at small scale; marginal cost only |
| AM-RADIO | CLIP, DINOv2, SAM | DataComp-1B, no labels | ViT-H/16, E-RADIO | not reported | one backbone for three teachers | each teacher | mode switch above 512 px |
| RADIOv2.5 | DFN CLIP, SigLIP, DINOv2-g, SAM-H | DataComp-1B | ViT-B (98M) to larger | not reported | ADE20K 48.94 mIoU (B) | DINOv2-g: 48.68 to 49.5 in three other papers | best of three probe resolutions; different papers |
| Theia | CLIP, DINOv2, ViT | ImageNet-1K | ViT-B (86M) | 152 H100-h, 8 GPUs (student size not stated) | best on 3 of 4 robot tasks | E-RADIO (390M), DINOv2-L (303M) | teacher features precomputed; extraction cost not stated |
| SigLIP 2 ACID | SigLIP 2 So400m (fine-tuned) | image–text pairs selected by teacher and learner | ViT-B/16, B/32 | 4B examples of fine-tuning, plus 1B examples of fine-tuning the teacher | larger gains over the baselines for the B-sized models, attributed by the authors to this stage | SigLIP and other open-weight image–text encoders | no run without the stage; scoring cost not reported |
| Geospatial students | TerraMind-L; CROMA-L | SSL4EO-S12 satellite images | ViT-T/S/B (CROMA: Base only) | TerraMind-B student: 43 A6000-h, one GPU | +1.87 to +3.02 mean mIoU over released models of the same size (PANGAEA, nine tasks); CROMA-B +2.05 | released models pretrained from scratch (TerraMind-B: 9,216 A100-h in its appendix, 4,608 by its main text) | A6000 against A100 hours; TerraMind students differ in design; only CROMA’s comparison matches architecture and data |

The table compares within rows, not across them. Costs are on different GPUs or unreported, teachers differ, and the results are measured with different protocols.

### Numbers and their basis in the papers

Several numbers of this lecture are easy to misread; each is stated here with what the papers support.

*The FLOP budgets.* No paper read here reports a FLOP count for these runs. Converted at 35% MFU from the reported hours with datasheet peaks, DINOv3’s run is 7.66 × 10²² FLOP, and every value in §1’s table is a conversion of this kind. Ratios between runs do not depend on the MFU.

*DINOv3’s Gram phase.* The paper starts Gram anchoring after 1M iterations and updates the Gram teacher at most three times at 10k-step intervals. It gives no total length of the phase.

*MAE’s cost.* MAE reports TPU-v3 wall-clock time. The 12,000 A100-hours of §1 are ten times I-JEPA’s 1,200, an order-of-magnitude reading of I-JEPA’s “over 10×”, and neither a measurement nor a bound.

*Duplicates in LAION.* Half of LAION’s examples have at least one semantic duplicate at SemDeDup’s threshold, which is not the same as half the data being duplicates. That random batches waste steps on learnt or unlearnable examples is RHO-LOSS’s observation; SemDeDup measures duplicates.

*Proteus on ADE20K.* The 53.4 against 52.5 mIoU compares a Proteus-B distilled from SynCLR-L with SynCLR-B trained on 600M synthetic images. It does not compare a student with its teacher.

*RADIOv2.5 against DINOv2-g.* The papers give 49.0 (DINOv2’s own linear probe), 49.5 (DINOv3’s table), and 48.68 (AM-RADIO’s table, for DINOv2-g/14-reg), for a model 11.6 times the size of RADIOv2.5-B, each under a protocol different from RADIOv2.5’s. RADIOv2.5-B’s 48.94 is close to all three, below two and above one. The technical blog cited in §8 gives 48.79 for DINOv2-g [Voxel51 blog on C-RADIOv3, Practical Performance Advantages], a figure that none of the papers contains.

*Theia’s teachers.* Theia distils three teachers (CLIP, DINOv2, ViT), chosen from five candidates in an ablation.

*Distillation at family scale.* That distilling DINOv3’s family saves compute rests on hypothetical student costs. It holds with the hypothetical costs of §6 if only the flagship run is charged to the teacher ($K^*$ = 4.55, nine students), fails if the project’s 9M GPU-hours are ($K^*$ = 667), and is not defined if no from-scratch student reaches the distilled quality.

### Conditions for distillation

For a group that wants a general-purpose backbone for natural images, has access to suitable pretrained teachers, and has a handful of GPUs, the papers support distillation with a Proteus-style recipe, trained on 8 A100 GPUs. Theia also trained on 8 GPUs, in 152 H100-hours, but its authors chose the teachers on robot-policy tasks, evaluating the learned representation on the MuJoCo subset of tasks [Shang et al. 2024, Section 4.4 Ablation Studies, ‘Selection of Teacher Models’], and RADIOv2.5’s table gives it 35.55 ADE20K mIoU against 48.94 for RADIOv2.5-B. Its recipe is evidence for robot-policy features only. The RADIO models are agglomerative too, but AM-RADIO trained on 64 GPUs. In Earth observation, the geospatial students of §8 were distilled on one GPU each. The risks are inherited: a student learns what its teachers know, so a teacher’s gaps on a new domain carry over. Proteus tests this on two datasets whose concepts are outside DINOv2’s and SynCLR’s training lists [Zhang et al. 2024, A.6 Generalization to out-of-domain Concepts]: on GTSRB, ViT-B students reach 76.4 from a DINOv2-L teacher [Zhang et al. 2024, Table 17] and 87.6 from a CLIP-L teacher [Zhang et al. 2024, Table 17], and the authors conclude that Proteus achieves very similar results with its counterparts on both datasets by mimicking the teacher’s pattern [Zhang et al. 2024, A.6 Generalization to out-of-domain Concepts] (classification only, ViT-B students). The geospatial study states the same of its two-teacher student (§8). The teachers’ licences also constrain the student. RADIOv2.5’s checkpoints are for non-commercial use, according to the blog cited in §8. The other decisions of this kind, for groups without suitable teachers, are made in Lectures 2 to 6.

### Missing experiments

- Distillation against from-scratch training of the *same* student at equal total compute, with the teacher’s cost and inference counted. The closest case read here, CROMA-Base distilled against CROMA-Base pretrained on the same data (§8), compares training lengths, not total compute.
- Reported $C_S$ that includes teacher inference, feature extraction, or data scoring.
- Distillation from natural-image teachers into non-natural domains (medical, remote sensing), with from-scratch baselines in the domain. For remote sensing, the geospatial study of §8 evaluates a DINOv3 teacher and its students on satellite tasks, but its from-scratch baselines are the released geospatial models, not students trained from scratch on the same data as the DINOv3 students.
- Segmentation comparisons between small students, such as RADIOv2.5-B, and their teachers under one probe protocol, in one paper. AM-RADIO’s and DINOv3’s tables make this comparison for students of 391M parameters and more (§8).

## 11. Summary and defaults

**In short.** Count a run’s cost at the level at which it is reported, and say whether it is a final run, a project, or a student’s marginal cost. Expect the cost of self-supervised pretraining to come from repeated views and teacher passes, long schedules for pixel targets, attention over long inputs, and redundant data. Distil when a published teacher fits the domain and its licence; pretrain from scratch when none does.

- *Measurement.* Report GPU-hours with the GPU type. Convert to FLOP with a stated peak and MFU only for comparison. Separate reported, projected, and derived numbers and readings of a ratio, and final runs from whole projects (DINOv3: 61,440 hours against about 9M) (§1).
- *Multi-view overhead.* DINOv3’s recipe in its main phase costs about 4.2 times one forward and backward pass over a single view per image, under a linear token cost. The forward-only teacher is about 16% of it (§2).
- *Targets.* I-JEPA converged in about five times fewer epochs than MAE (ViT-H, ImageNet-1K), a comparison that changes the masking, the predictor, and the target encoder as well as the target. In optimiser steps the factor is about 2.7, because MAE’s batch is twice I-JEPA’s, and the reported “over 10×” is not decomposed (§3).
- *Sequence length.* Attention is 3% of a ViT-L layer at 196 tokens and 75% at 18,432. Resolution and token count are the lever (§4, Lecture 3).
- *Data.* Duplicates and already-learnt examples waste steps. Remedies in Lecture 4 (§5).
- *Break-even.* $K^* = C_T/(C_F - C_S)$, very sensitive to the margin $C_F - C_S$, zero for an open-weight or product teacher, and undefined when no from-scratch student matches (§6).
- *Recipes.* (i) One teacher on ImageNet-1K (Proteus), (ii) several teachers with per-teacher heads, balanced teacher losses, and every teacher at every resolution (RADIOv2.5, Theia), (iii) single-GPU students of geospatial teachers (§8), and (iv) a teacher that selects the data (SigLIP 2, ACID) (§7–§9).
- *Default.* With a suitable open teacher and few GPUs, distil; without one, pretrain from scratch with the levers of Lectures 2 to 5.

## 12. Open questions

**In short.** The main missing pieces are complete student costs (with teacher inference and data scoring), a test of whether a from-scratch student can ever match a distilled one, and evidence for domains far from natural images.

**Reporting $C_S$.** How should a distillation paper report its student cost so that teacher inference, feature extraction, and data scoring are included and shared costs are divided fairly among students trained together?

**Equal-quality from-scratch students.** Does a from-scratch student of the distilled quality exist at each size, and at what cost? DINOv2’s single ablation at ViT-L says the distilled model was better on all twelve benchmarks. A curve of quality against compute for both routes would settle what $C_F$ means.

**Proxy datasets for other domains.** Proteus shows that ImageNet-1K suffices to transfer a natural-image teacher, on the 19 benchmarks it reports. How far does that carry to medical or remote-sensing images, where the teacher and the proxy set are both off-domain? For satellite images, one study distils in-domain geospatial teachers into smaller students that beat the released models of their size, and finds a DINOv3 teacher weaker on multispectral tasks (§8). Medical images are untested in the papers read here.

**I-JEPA’s “over 10×”.** The paper’s two factors, iterations and step time, account for about 4.7× of it, and only 2.5× if iterations are optimiser steps (MAE’s batch is twice I-JEPA’s). What accounts for the rest: the unit of an iteration, hardware, implementation, or the accuracy level at which the curves are compared? MAE’s own timing is on TPU-v3 cores and does not settle it without a TPU peak throughput.

**DINOv3’s later phases.** How long is the Gram-anchoring phase, and do the 61,440 reported hours include it and the high-resolution phase?

## 13. Check yourself

1.  A 1,024 × 1,024 page at patch 16: how many tokens, and what share of a ViT-L layer’s forward FLOPs is attention?
2.  DINOv3’s EMA teacher receives no gradient and is never updated by backpropagation. Why does it still cost compute, and how many tokens does it process per image? Which cost driver is this?
3.  A lab can distil a ViT-B in 800 GPU-hours or pretrain it from scratch in 6,000. Its teacher cost 40,000. How many ViT-B-sized students before distillation pays? What if the teacher is an open-weight download?
4.  Convert DINOv3’s 61,440 H100-hours to FLOP at 35% MFU and the H100’s dense BF16 peak of 989 TFLOP/s. What MFU would a value ten times larger require?
5.  Theia distils CLIP, DINOv2, and ViT on ImageNet in 152 H100-hours, 0.25% of DINOv3-7B’s 61,440. Why is “400 times cheaper” the wrong reading? Name two costs that the 152 hours leave out.
6.  What does a SigLIP 2 ViT-B/16 match during its distillation stage: the teacher’s features, its logits, or neither?
7.  How many tokens does a 16-frame 224 × 224 clip give with 2 × 16 × 16 tubelets, by what factor do attention pairs grow over one 224 × 224 image, and what share of a ViT-L layer’s FLOPs is attention at that length?
8.  Derive $K^*$ from $C_T/K + C_S < C_F$. Compute it for $C_T$ = 61,440, $C_F$ = 15,000, $C_S$ = 1,500 H100-hours, and again with $C_T$ = 9M GPU-hours.
9.  Why did AM-RADIO’s features resemble SAM’s above about 512 px, and what change in RADIOv2.5 removes the effect?
10. RADIOv2.5-B reaches 48.94 mIoU on ADE20K. What does the literature report for DINOv2-g, and what must match before we may say the student surpasses it?
11. How does $K^*$ change if (a) teacher inference is counted per student, (b) the teacher would have been trained anyway as a product, (c) no from-scratch student reaches the distilled quality?
12. I-JEPA is about 7% slower per iteration than MAE and converges in about 5× fewer iterations. What compute ratio does that give, and how does it compare with the “over 10×” the paper reports? MAE trains 1,600 epochs at batch 4,096, I-JEPA 300 at batch 2,048: what is the ratio of optimiser steps?

Answers

1.  64 × 64 = 4,096 tokens. $4N/(4N + 24d) = 16{,}384/40{,}960 = 40\%$.
2.  Its forward passes produce the targets on every step. It processes the two global crops, 2 × 256 = 512 tokens, against the student’s 904 forward and backward, about 16% of the token-passes under a linear token cost. Multi-view and teacher overhead.
3.  $40{,}000/(6{,}000 - 800) = 7.7$, so from the eighth student. With an open-weight teacher, $C_T$ is sunk for the lab and distillation pays from the first student.
4.  $61{,}440 \times 3{,}600 \times 989 \times 10^{12} \times 0.35 = 7.66 \times 10^{22}$. A value ten times larger would need an MFU of 350%, which is impossible.
5.  The 152 hours are a marginal cost: Theia needs pretrained CLIP, DINOv2, and ViT teachers whose training is not counted, and DINOv3 is not one of its teachers. Left out: (i) the teachers’ pretraining, (ii) the extraction and storage of their features, if not included, and (iii) the evaluation runs.
6.  Neither. Teacher and learner score the learnability of candidate examples to select each batch. The student trains on the ordinary sigmoid image–text loss.
7.  8 × 14 × 14 = 1,568, $(1{,}568/196)^2 = 64$, and $6{,}272/30{,}848 = 20.3\%$.
8.  $C_T/K < C_F - C_S \iff K > C_T/(C_F - C_S)$ when $C_F > C_S$. $61{,}440/13{,}500 = 4.55$, so 5 students; $9{,}000{,}000/13{,}500 = 666.7$, so 667.
9.  In AM-RADIO’s second stage, CLIP and DINOv2 supervised at 432 px and SAM at 1,024 px on separate GPUs, so at high resolution only SAM supervised the student. RADIOv2.5 trains at several resolutions with every teacher at every resolution: downsampled student features for CLIP, padding or mosaics for SAM, while DINOv2 runs at the student’s resolution.
10. Linear-probe figures of 49.0 (DINOv2’s own paper), 49.5 (DINOv3’s table), and 48.68 (AM-RADIO’s table, DINOv2-g/14-reg, 1,137M parameters, 11.6 times the size): the student is below two of them and above one. The 48.79 of a technical blog is in none of the papers. Probe type, input resolution, and evaluation mode must match. RADIOv2.5 reports the best of three probe resolutions.
11. 1.  $C_S$ grows, so $K^*$ grows, unless teacher inference is shared among students trained together, as in DINOv3. (b) Marginal $C_T = 0$, so $K^* = 0$ and distillation pays from the first student. (c) $C_F$ is undefined at equal quality. The comparison becomes one of quality per unit of compute.
12. $5/1.07 = 4.7$. The epoch counts give 1,600 / 300 = 5.3 in images seen (5.0 after the 7%), but the step ratio is (1,600/4,096) / (300/2,048) = 2.7 (2.5 after the 7%), so the epoch counts match “5× fewer iterations” only if an iteration counts images. The 10× is read from GPU-hour curves and is not decomposed in the text. The remainder is unexplained.

## References

- Abbas et al. 2023. SemDeDup: Data-efficient learning at web-scale through semantic deduplication. https://arxiv.org/abs/2303.09540
- Assran et al. 2023. Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture. https://arxiv.org/abs/2301.08243
- Assran et al. 2025. V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning. https://arxiv.org/abs/2506.09985
- Caron et al. 2021. Emerging Properties in Self-Supervised Vision Transformers. https://arxiv.org/abs/2104.14294
- Darcet et al. 2023. Vision Transformers Need Registers. https://arxiv.org/abs/2309.16588
- Dehghani et al. 2023a. Scaling Vision Transformers to 22 Billion Parameters. https://arxiv.org/abs/2302.05442
- DINOv3 model card. facebook/dinov3-vitb16-pretrain-lvd1689m. https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m/raw/main/README.md
- Dosovitskiy et al. 2020. An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. https://arxiv.org/abs/2010.11929
- Evans et al. 2024. Data curation via joint example selection further accelerates multimodal learning. https://arxiv.org/abs/2406.17711
- Hamon et al. 2026. Reuse, Don't Retrain: Efficient, Modality-Versatile Geospatial Foundation Models through Feature Distillation. https://arxiv.org/abs/2610.32566
- He et al. 2021. Masked Autoencoders Are Scalable Vision Learners. https://arxiv.org/abs/2111.06377
- Heinrich et al. 2025 (RADIOv2.5). RADIOv2.5: Improved Baselines for Agglomerative Vision Foundation Models. https://openaccess.thecvf.com/content/CVPR2025/papers/Heinrich_RADIOv2.5_Improved_Baselines_for_Agglomerative_Vision_Foundation_Models_CVPR_2025_paper.pdf
- Jakubik et al. 2025. TerraMind: Large-Scale Generative Multimodality for Earth Observation. https://arxiv.org/abs/2504.11171
- Kaplan et al. 2020. Scaling Laws for Neural Language Models. https://arxiv.org/abs/2001.08361
- Mindermann et al. 2022. Prioritized Training on Points that are Learnable, Worth Learning, and Not Yet Learnt. https://arxiv.org/abs/2206.07137
- Oquab et al. 2023. DINOv2: Learning Robust Visual Features without Supervision. https://arxiv.org/abs/2304.07193
- Peng et al. 2023. FP8-LM: Training FP8 Large Language Models. https://arxiv.org/abs/2310.18313
- Ranzinger et al. 2023. AM-RADIO: Agglomerative Vision Foundation Model -- Reduce All Domains Into One. https://arxiv.org/abs/2312.06709
- Ranzinger et al. 2024. PHI-S: Distribution Balancing for Label-Free Multi-Teacher Distillation. https://arxiv.org/abs/2410.01680
- Shang et al. 2024. Theia: Distilling Diverse Vision Foundation Models for Robot Learning. https://arxiv.org/abs/2407.20179
- Siméoni et al. 2025. DINOv3. https://arxiv.org/abs/2508.10104
- Tschannen et al. 2025. SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features. https://arxiv.org/abs/2502.14786
- Udandarao et al. 2024. Active Data Curation Effectively Distills Large-Scale Multimodal Models. https://arxiv.org/abs/2411.18674
- Voxel51 blog on C-RADIOv3. NVIDIA’s C-RADIOv3 is the Vision Encoder You Should Be Using. https://voxel51.com/blog/nvidia-c-radiov3-is-the-vision-encoder-you-should-be-using
- Zhang et al. 2024. Accessing Vision Foundation Models via ImageNet-1K. https://arxiv.org/abs/2407.10366
- Zhou et al. 2021. iBOT: Image BERT Pre-Training with Online Tokenizer. https://arxiv.org/abs/2111.07832
