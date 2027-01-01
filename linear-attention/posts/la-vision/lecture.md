# Linear attention on images and volumes

Source: https://xserban.github.io/folia/linear-attention/posts/la-vision/ · Version 0.10 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Zhu et al. 2024, Section 3.3 Vim Block], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains what happens when linear attention, which was developed largely for text, is applied to images and volumes: how a reading order separates neighbouring patches, why the attention maps are diffuse, what repairs each problem, and what has been measured. It assumes Lecture 1, in particular the state as a memory and the decay. Vectors are columns, and all formulas are for one attention head.*

## Introduction

Linear attention writes all tokens into a memory of fixed size, the *state*, and lets each token read from it (see Lecture 1 §4). The update rules that make this memory forget or correct itself are recurrences. They read tokens one after another, and what was written long ago has faded.

For a sentence this is natural, because words come in an order and recent words are often the relevant ones. An image has no such order. If its patches are nevertheless read row by row, two patches that touch can be a whole row of steps apart, and the memory treats them as distant. One remedy is to change the order, or to read in several orders. Another is to give up the order and let every patch read one summary of the entire image. Then a second problem appears: all patches consult the same small table, and what they receive from it is nearly the same.

These two problems, and what has been done about them, are the subject of this lecture. The proposals come from vision models such as Vision Mamba, VMamba, Mamba2D, MILA, and MHLA. Several of them were tested in experiments that change one part of a model at a time, so it is possible to say what each remedy contributed, at least in the hands of its authors.

**Running example.** The two inputs of Lecture 1 are used again. *The house picture* is a synthetic image of 64 × 64 pixels with 8 × 8 = 64 patches, and it shows how each mechanism works. *The large image* has 1024 × 1024 pixels and one token for every 4 × 4 pixels, which gives a grid of 256 × 256 = 65,536 tokens. It is used for distances and costs, always for a head of size 64.

**Outline.** The background section explains how vision models are built and tested. §1 to §5 are about the reading order: the distances it creates, several scans, a recurrence on the grid, reading without an order, and volumes. §6 and §7 explain why the attention of linear models is diffuse, and how summaries for blocks of patches make it more specific. §8 adds a few layers of softmax attention. §9 and §10 show how to read the published comparisons and how to choose a token mixer. The Research level adds two derivations and two larger figures.

**To remember.** On images, a memory with a reading order separates neighbouring patches, and a memory without one gives all patches nearly the same view.

## Background: vision models and their tests

**In short.** Vision models are compared on two kinds of tasks. Classification asks for one label for the whole image. Detection and segmentation ask for an output at every place, from larger images with more tokens. A token mixer can do well at the first and less well at the second.

A plain Vision Transformer keeps the same tokens from the first layer to the last. With patches of 16 × 16 pixels, a photograph of 224 × 224 pixels has 196 of them. Many newer models work in *stages* instead. They start with small patches, often 4 × 4 pixels, and merge neighbouring tokens between stages, so that each later stage has a quarter of the tokens. The early stages see fine detail and are expensive to mix, and the late stages are small.

The token mixer rarely works alone in these models. Most contain a depthwise convolution, a small filter that lets each token see its direct neighbours, for example in a window of 3 × 3. It is cheap, and it matters for this lecture, because it can supply the local information that is lost when an image is read row by row.

Three tests recur in the following sections.

- **Classification** on ImageNet measures how often the most likely label is correct, the *top-1 accuracy*. Images are small.
- **Detection** on COCO measures how well objects are framed by boxes, reported as box AP.
- **Segmentation** on ADE20K assigns a class to every pixel. The score is the *mean intersection over union*, mIoU: the area shared by the predicted and the true region divided by the area covered by either, averaged over the classes.

Detection and segmentation are called *dense* tasks here, since they need an output at each place. All three scores are percentages, and higher is better.

**To remember.** If a paper reports only classification, its token mixer has passed the easier test. Look for results on detection or segmentation before you use it for dense outputs.

## 1. Distance in a scan

**In short.** A memory that reads an image row by row meets the patch to the left one step earlier, but the patch above a whole row earlier. If the memory fades, little is left of the patch above, although it is just as close in the image. The patches further on have not been read at all.

Every update rule with decay or correction reads its tokens in an order. The simplest order for an image is row by row from the top left, as in reading a page. It is called a *raster scan*.

Consider an image with 32 × 32 patches and a memory that keeps the share 0.9 of its content at each step. The patch to the left was read one step ago, so 0.9 of it remains. The patch directly above was read 32 steps ago, and 0.9³², about 0.034, remains. Both patches touch the current one, but the first has 26 times the weight of the second. The patch below has not been read yet, and its weight is zero.

> **Calculation.** Left and above in a grid of 32 columns, decay 0.9: Left: 1 step, weight 0.9; Above: 32 steps, weight 0.9³² = 0.034; 0.9 ÷ 0.034 = 26

In general, with a constant decay $\alpha$ the rule of Lecture 1 §7 unrolls to a sum over all earlier tokens,

$$
\mathbf{S}_t = \alpha\,\mathbf{S}_{t-1} + \bm{v}_t\bm{k}_t^\top = \sum_{s \le t} \alpha^{\,t-s}\, \bm{v}_s\bm{k}_s^\top ,
$$

and in a grid with $h$ rows and $w$ columns the left neighbour has the weight $\alpha$ and the upper neighbour $\alpha^{w}$. Figure 1 shows this on the house picture.

**Running example.** In the large image a row has 256 tokens. At a decay of 0.9, the weight of the patch above is about 2 × 10⁻¹², which is nothing in practice. For half of it to remain, the decay would have to be 0.9973. But then more than half also remains of each of the 255 patches read in between, and they all share the same state of 64 × 64 numbers.

> **Calculation.** One row of the large image: Above: 256 steps, weight 0.9²⁵⁶ = 1.9×10⁻¹²; Decay with a half-life of 256 steps: 0.5 to the power 1 ÷ 256 = 0.9973

This is the difficulty with a scan. A fast decay forgets the row above, and a slow decay keeps everything in between as well. A separate decay for each channel, as in GLA and Kimi Delta Attention (see Lecture 1 §7 and §9), allows a compromise in which some channels fade slowly and carry the vertical context. The distance itself remains.

A second effect does not depend on the decay. In a single scan each patch sees only what came before it. The first patch sees nothing but itself, the last one sees the entire image, and on average a patch reaches half of the tokens. In a language model this is intended, because the next words are to be predicted. In an image it is an accident of the reading order.

**To remember.** Count the steps between two patches in the scan before you judge a decay. At 0.9 and 32 columns, one step to the left leaves a weight of 0.9, and one row up leaves 0.034. What comes later in the scan has no weight at any decay.

## 2. Several scans

**In short.** The image can be read several times in different directions, and the results combined. Reading forwards and backwards lets every patch see the whole image. Reading along the columns as well also brings the patches above and below close. In the published tests, a second direction improved classification in most cases. In two papers it improved a dense task although classification did not gain. In VMamba, the gain was smaller when the model already contained a small convolution.

The first vision models of this kind kept the one-dimensional recurrence and ran it more than once. Vision Mamba processes the tokens forwards and backwards and adds the two results [Zhu et al. 2024, Section 3.3 Vim Block]. VMamba uses four paths [Liu et al. 2024, Section 4.2 2D-Selective-Scan for Vision Data (SS2D)], along the rows and along the columns, each in both directions.

The two designs repair different things. In the grid with 32 columns, the backward scan makes the patch to the right a direct neighbour, with a weight of 0.9. The patches above and below are both reached now, but each remains 32 steps away in the scan that reaches it. Only the scans along the columns bring them to one step.

| Scans                             | Left | Right | Above | Below | Tokens reached |
|:----------------------------------|-----:|------:|------:|------:|:---------------|
| Rows, forwards                    |  0.9 |     0 | 0.034 |     0 | those before   |
| Rows, both directions             |  0.9 |   0.9 | 0.034 | 0.034 | all            |
| Rows and columns, both directions |  0.9 |   0.9 |   0.9 |   0.9 | all            |

The table gives the weight in the scan that reaches the neighbour best, for a decay of 0.9. A diagonal neighbour is still about a row away in each of the four scans. Each scan also costs a pass over all tokens, unless the channels are divided among the scans.

### What a second direction contributed

The table collects four papers that trained the same model with one scan and with two. VMamba did so with and without a convolution, and Vision Mamba tried two forms of the second scan. The versions of Vision Mamba were compared without the class token [Zhu et al. 2024, Table 4], an additional token from which the finished model reads the label. This is one reason why their accuracy lies below the 76.1% [Zhu et al. 2024, Table 5] of the finished model in Lecture 1 §10. Further tests, by the authors of Mamba2D and of VSSD, follow in §3 and §4. In each case the authors tested their own design. Vision-TTT has a delta rule in its published equations, from which its implementation departs in part (see Lecture 1 §10).

| Model                                | Change                                   | Classification, top-1                                                  | Dense tasks                            |
|:-------------------------------------|:-----------------------------------------|:-----------------------------------------------------------------------|:---------------------------------------|
| VMamba, with a depthwise convolution | one direction to two                     | 82.26 [Liu et al. 2024, Table 10] to 82.49 [Liu et al. 2024, Table 10] | not reported                           |
| VMamba, without it                   | one direction to two                     | 80.88 [Liu et al. 2024, Table 10] to 81.80 [Liu et al. 2024, Table 10] | not reported                           |
| ViG, gated linear attention          | one direction to two                     | 73.8 [Liao et al. 2024, Table 3] to 75.2 [Liao et al. 2024, Table 3]   | not reported                           |
| Vision-TTT, delta rule               | one direction to two                     | 75.6 [Kong et al. 2026, Table 3] to 77.5 [Kong et al. 2026, Table 3]   | mIoU 42.6 to 44.1, box AP 41.6 to 42.7 |
| Vision Mamba                         | a backward scan                          | 73.2 [Zhu et al. 2024, Table 4] to 72.8 [Zhu et al. 2024, Table 4]     | mIoU 32.3 to 33.2                      |
| Vision Mamba                         | a backward scan with its own convolution | 73.2 to 73.9 [Zhu et al. 2024, Table 4]                                | mIoU 32.3 to 35.9                      |

In the classification tests of the table, the second direction changed the accuracy by between −0.4 and +1.9 points. Segmentation improved each time it was measured here, even in the version of Vision Mamba whose classification became slightly worse. Mamba2D is an exception: with two directions in every block, its segmentation was no better than with one (§3).

> **Calculation.** Gain from a second direction, in points of accuracy: VMamba with convolution: 82.49 − 82.26 = 0.23; VMamba without convolution: 81.80 − 80.88 = 0.92; ViG: 75.2 − 73.8 = 1.4; Vision-TTT: 77.5 − 75.6 = 1.9; Vision Mamba, scan only: 72.8 − 73.2 = −0.4

A difference between the two kinds of task would be plausible. A label can be read from patches that have seen most of the image, whereas in a dense task the first patches also need an answer. The tests do not establish it, because the scores have different units and in Vision-TTT classification improved as well.

Two further influences have to be considered. A convolution in the model can supply part of what a second direction adds, as the two pairs of VMamba in the table show. A second direction can also cost much of the speed, depending on the implementation and on how the channels are divided among the scans.

The control experiment of VMamba, and the loss of speed

VMamba’s test is the most controlled of those in the table, because its four versions were given nearly the same number of parameters and operations. It shows how much a convolution can hide. Four directions instead of one were worth 0.3 points with the convolution in place and 1.4 points without it. The remaining rows are less clean. In Vision-TTT the second direction also added parameters and operations.

> **Calculation.** Four directions against one in VMamba: With convolution: 82.60 − 82.26 = 0.34; Without convolution: 82.25 − 80.88 = 1.37

The price differs as well. VMamba, whose channels were adjusted, kept its speed, which its authors explain by writing these scans in the same language for GPU code, Triton [Liu et al. 2024, H.1 Influence of the Scanning Pattern]. ViG lost about a third of its throughput, the number of images processed per second. A later implementation, which computes both directions together, raised the finished ViG again from 3,812 to 4,645 images per second [Liao et al. 2024, Table 3]. Vision-TTT reports a loss of 38.2% [Kong et al. 2026, Section 5.4 Ablation Study].

> **Calculation.** Throughput of ViG with a second direction: 4,564 ÷ 6,634 = 0.69, which is 31% lower

**To remember.** Before comparing the gain from a further scan, check whether the model contains a convolution, and what the scan costs in measured speed.

**To remember.** If the output is dense, read in at least two directions, and connect the rows by scans along the columns or by a small convolution, because two directions along the rows leave the patches above and below a row away. For classification, the change in these four papers was between −0.4 and 1.9 points.

## 3. A recurrence on the grid

**In short.** Instead of reading the image along a line, the memory can move across the grid. Each patch then receives the state of the patch above and the state of the patch to the left, so both are one step away. Mamba2D computes this quickly by working along diagonals. It still reads from one corner, so its blocks alternate between two opposite corners.

Several scans approximate a two-dimensional neighbourhood with one-dimensional paths. Mamba2D changes the recurrence instead (Mamba2D). Each patch of the grid has its own state, and this state is computed from the states above and to the left [Mamba2D, Section 3.3 CUDA 2D Wavefront Scan].

### Two neighbours, one step

The two incoming states are combined with a fixed factor of one half [Mamba2D, Section 3.2 Methodology]. With a decay of 0.9, the left and the upper neighbour both arrive with a weight of 0.45. For the grid with 32 columns this compares with 0.9 and 0.034 in a raster scan. The preference for the left neighbour over the upper one is gone.

In our notation, the rule for the patch in row $r$ and column $s$, with a constant decay $\alpha$, has the two steps of Lecture 1 §6. The first gives $\tilde{\mathbf{S}}_{r,s}$, the state before the patch writes, and the second adds the patch:

$$
\begin{aligned}
\tilde{\mathbf{S}}_{r,s} &= \frac{\alpha}{2}\big(\mathbf{S}_{r-1,s} + \mathbf{S}_{r,s-1}\big) \\
\mathbf{S}_{r,s} &= \tilde{\mathbf{S}}_{r,s} + \bm{v}_{r,s}\bm{k}_{r,s}^\top .
\end{aligned}
$$

This is a simplified form. In the paper the decays are computed from the input, separately for the two axes [Mamba2D, Section 3.2 Methodology].

A recurrence with two predecessors looks slower than a scan, but it allows more parallel work. All patches on one diagonal, from the lower left to the upper right, depend only on the diagonal before it and can be computed at the same time [Mamba2D, Section 3.3 CUDA 2D Wavefront Scan]. The computation passes over the image like a wave from one corner. A grid with $h$ rows and $w$ columns has $h + w - 1$ diagonals, which is 63 consecutive steps for 32 × 32 patches instead of 1,024. The number of operations is not reduced. The gain is in time, and only if the GPU can process a whole diagonal at once.

> **Calculation.** Steps that have to follow one another: Grid of 32 × 32: 32 + 32 − 1 = 63, against 1,024; Large image: 256 + 256 − 1 = 511, against 65,536

In a benchmark by the authors on a grid of 1024 × 1024 tokens, the operator was about 50 times faster than softmax attention computed with FlashAttention, and 2.5 times faster than the four scans of VMamba [Mamba2D, Section 4.2 Computational Efficiency and Scalability]. This grid has about a million tokens, sixteen times as many as our large image. For small grids they report a higher fixed cost than that of one-dimensional scans [Mamba2D, Section 6 Conclusion].

**To remember.** To judge the speed of a recurrence, count the steps that have to follow one another, and not only the operations. On the grid there are 63 for 32 × 32 patches instead of 1,024. On small grids, fixed costs can still outweigh this gain.

### Alternating corners

The wave starts in one corner, so a patch sees only the rectangle above it and to its left. The patches below and to the right are as invisible as in a single raster scan. Mamba2D therefore lets consecutive blocks start from opposite corners [Mamba2D, Section 3.2 Methodology]. No block does more work, and after two blocks information has travelled both ways. The patches to the upper right and to the lower left lie in neither rectangle, so they are reached only through a patch in between.

The authors compared this with a single corner. With one corner only, accuracy on ImageNet was 79.8%, against 79.6% with alternating corners [Mamba2D, Table 8]. Detection, however, was one point of box AP worse, 41.8 against 42.8. Segmentation differed by only 0.2 points of mIoU. A model tested on classification alone would have looked complete. All these versions keep softmax attention in the last two stages [Mamba2D, Section 5.1 Stage-wise Token Mixer Selection] (§8). It sees all tokens and may hide part of the effect.

Two directions within every block brought no clear further gain and reduced the throughput to 0.65 of the baseline [Mamba2D, Table 8]. Four directions within every block gave the highest scores in classification and segmentation, 80.0 and 43.9, at 0.38 of the throughput [Mamba2D, Table 8].

Vision Mamba tested the alternation with its one-dimensional scan, and the result was mixed. When the layers alternated between forwards and backwards, classification fell from 73.2% to 70.9%, whereas segmentation rose from 32.3 to 33.6 [Zhu et al. 2024, Table 4]. These values come from the paper’s table, whereas its text speaks of 7 points [Zhu et al. 2024, Section 4.4 Ablation Study] in classification, which no two rows of the table give.

> **Calculation.** Vision Mamba with alternating layers, against one direction: Classification: 70.9 − 73.2 = −2.3; Segmentation: 33.6 − 32.3 = 1.3

**To remember.** Alternating the direction from block to block needs no additional computation. It improved detection in Mamba2D, but it cost Vision Mamba 2.3 points in classification. Test it on classification and on a dense task, because one of them alone may not show the effect.

#### Weight over many paths (research level)

The authors write that the influence between two points is determined solely by their Manhattan distance [Mamba2D, Section 3.2 Methodology], the number of row and column steps between them. With constant decays, unrolling the recurrence gives a slightly different result. Information can take every path that goes only down and to the right, and the number of paths depends on the direction.

The diagonal neighbour and the patch two columns to the left are both two steps away. At a decay of 0.9, the first has a weight of 0.405 and the second only 0.2025, because two paths lead from the first and one from the second. For a source $\Delta_r$ rows above and $\Delta_s$ columns to the left, the weight is

> **Calculation.** Weights in the recurrence on the grid, decay 0.9: One row up or one column left: 0.9 ÷ 2 = 0.45; One up and one left, two paths: 2 × 0.45² = 0.405; Two columns left, one path: 0.45² = 0.2025

$$
\binom{\Delta_r+\Delta_s}{\Delta_r}\left(\frac{\alpha}{2}\right)^{\Delta_r+\Delta_s} .
$$

All sources at the same distance $m$ together have the weight $\alpha^m$, as much as one token $m$ steps back in a raster scan. This weight is now divided among them, and most of it goes to those near the diagonal. Along a row or a column little is left. Ten columns to the left, the weight is about 3 × 10⁻⁴, against 0.35 in a raster scan. The trained model computes its decays from the input, so it can deviate from this pattern. Figure 1b compares the scans on a larger grid.

> **Calculation.** Ten columns to the left, decay 0.9: Recurrence on the grid: 0.45¹⁰ = 3.4×10⁻⁴; Raster scan: 0.9¹⁰ = 0.35

**Figure 1b (research level).** The reading order decides which patches a memory can use, on an image and in a volume. The map shows the weight with which each token reaches the outlined one, and the table compares its direct neighbours for all scans. The colours are logarithmic at first, so that small weights remain visible. *Try:* choose the recurrence on the grid and compare the diagonal with the row. Then switch to the volume and look at the previous slice under a raster scan (§5). *Simplified:* the decay is constant, and with several scans each token is shown with its weight in the scan that reaches it best. The six scans and the recurrence in three dimensions are our extensions, and no test of them is reviewed here.

**To remember.** In a two-dimensional recurrence the weight depends on distance and on the number of paths. Diagonal sources receive more than sources along a row at equal distance.

## 4. Reading without an order

**In short.** Linear attention can also sum over all patches at once. Every patch then reads the same complete summary, no patch is early or late, and the computation is fast. What is lost is the sense of place, and it has to be supplied separately, for example by small convolutions. In two studies of image classification, this was at least as accurate as a memory with a reading order once a positional encoding or a weight for each token had replaced the decay. For a memory that corrects itself, the one paper read here that tested this points the other way.

The order was introduced for the update rules. Plain linear attention does not need it, because its sum can be taken over the whole image at once,

$$
\mathbf{S} = \sum_{s=1}^{N} \bm{v}_s\,\phi(\bm{k}_s)^\top, \qquad \bm{n} = \sum_{s=1}^{N} \phi(\bm{k}_s), \qquad
\bm{o}_t = \frac{\mathbf{S}\,\phi(\bm{q}_t)}{\bm{n}^\top\phi(\bm{q}_t)} .
$$

All tokens read the same summary $\mathbf{S}$. The vector $\bm{n}$ gives the normaliser, the sum of the weights by which the output is divided (see Lecture 1 §5). A model in which every token has access to all others is called *non-causal* here. The formula contains no positions: if the patches of the image were exchanged, each would still receive the same output as before. A scan with decay, in contrast, favours what was read recently. The question is whether this preference is needed on images or whether something else can replace it.

### Positional encodings in place of decay

The study behind MILA examined this in a Swin model whose softmax attention had been replaced with plain linear attention (Han et al. 2024). The authors added the parts of Mamba one at a time. One of these is the *forget gate*, their name for the decay together with the scan it requires. They then tried positional encodings in its place. APE adds a vector for the position to each token, and RoPE rotates queries and keys by an angle that depends on it. LePE and CPE are computed by small depthwise convolutions, so they also bring in the direct neighbours.

| Version                                  |               Top-1 on ImageNet | Images per second |
|:-----------------------------------------|--------------------------------:|------------------:|
| Linear attention, all tokens at once     | 77.6 [Han et al. 2024, Table 2] |             1,152 |
| with decay, in a scan                    | 78.4 [Han et al. 2024, Table 2] |               743 |
| with an absolute position encoding (APE) | 80.0 [Han et al. 2024, Table 2] |             1,132 |
| with a rotary position encoding (RoPE)   | 80.0 [Han et al. 2024, Table 2] |             1,113 |
| with LePE                                | 81.6 [Han et al. 2024, Table 2] |             1,074 |
| with CPE                                 | 81.7 [Han et al. 2024, Table 2] |             1,099 |

The decay helped a little and made the model much slower, by about a third. The encodings helped more and were almost free. The learned decays give a hint as to why. In the first layers they were about 0.2, so a token took in little beyond its two predecessors [Han et al. 2024, Section 5.2 Empirical Analysis of the Differences]. In these layers the scan served as a very local filter, and a convolution can do the same in both dimensions of the image. In the deeper layers the decays were about 0.6 to 0.8 [Han et al. 2024, Section 5.2 Empirical Analysis of the Differences], which the authors read as a wide view.

> **Calculation.** Throughput of MILA’s baseline with a forget gate: 743 ÷ 1,152 = 0.645, which is 36% lower

The authors explain the gain by the wider view of each token [Han et al. 2024, Section 5.2 Empirical Analysis of the Differences], since without the gate no patch is limited to its predecessors. The experiment does not separate this from the local filter. The first two rows differ in decay and in order together, and the best encodings add a convolution.

**To remember.** In MILA’s experiment on classification, positional encodings did better than decay in a scan, at almost the full speed. Decay and reading order were changed together, so it does not show which of them was the obstacle.

### The same layer with and without an order

VSSD goes a step further and changes the layer of Mamba-2 itself, called a state-space layer, which is a linear memory with one decay for the whole state (see Lecture 1 §7) (Shi et al. 2024). The decay between tokens is replaced with a weight for each token, computed from that token alone. A token’s contribution then no longer depends on how long ago it was read. The forward and the backward sum can be merged, and all tokens share one state [Shi et al. 2024, Section 3.2 Non-Causal State Space Duality]. The authors note that the result is a form of linear attention [Shi et al. 2024, Section 3.2 Non-Causal State Space Duality]. What remains of the decay is this one weight for each token. It decides how strongly a patch enters the state, whatever the distance to the patch that reads.

The paper compares the three versions in one small model.

| Layer                                |               Top-1 on ImageNet | Images per second | in training |
|:-------------------------------------|--------------------------------:|------------------:|------------:|
| One scan                             | 81.0 [Shi et al. 2024, Table 5] |             1,818 |         523 |
| Two scans, half of the channels each | 81.4 [Shi et al. 2024, Table 5] |             1,741 |         399 |
| No order                             | 81.6 [Shi et al. 2024, Table 5] |             1,843 |         606 |

The version without an order was the most accurate and the fastest. The differences in accuracy are small, 0.6 points against one scan and 0.2 against two, and the paper gives no variation between training runs. The difference in training speed is larger. The comparison is also not only about order, because without a scan the decay became a weight that no longer depends on distance. Dense tasks were not part of this comparison, and for them the authors describe the advantage of their final model over other state-space models as marginal [Shi et al. 2024, Section 5 Limitations].

The finished MILA models have no scan either. On dense tasks they were ahead of VMamba in the largest size and, in detection, level with it in the smallest, but whole models differ in more than the order.

Dense tasks: the finished MILA models against VMamba

In the largest size, the MILA models were ahead of VMamba, with a box AP of 50.5 against 49.2 [Han et al. 2024, Table 4] after the short training schedule and a mIoU of 51.9 against 51.0 [Han et al. 2024, Table 5]. In the smallest size, after the longer schedule, they were level in box AP, 48.8 against 48.9 [Han et al. 2024, Table 4]. These are comparisons of whole models, which differ in more than the order.

**To remember.** Do not attribute the difference between two finished models to one of their parts. To learn what a part contributes, look for a test that changes only this part.

**To remember.** Keep apart what was tested. The step-by-step tests show the advantage of a layer without an order for classification. On dense tasks only complete models were compared, and their results do not show what the order contributed.

### Rules that correct the memory

Two groups thus found the same tendency on classification, each with its own model. It cannot be transferred directly to the correcting rules of Lecture 1 §8 and §9. The delta rule computes each error from the state at that moment, so it needs an order by construction. With a constant decay, a forward and a backward scan can be added to give each other token the weight $\alpha^{|t-s|}$. The token itself is then counted twice. For the delta rule, two scans do not combine into one such fixed weight. Vision-TTT, whose equations describe a delta rule (for the limits of this reading, see Lecture 1 §10), runs it in both directions and uses both results, which keeps the order but makes the view complete.

The one paper read here that compares the two favours the ordered steps. The model ViT3 makes a single step for the whole image [Kong et al. 2026, Section 5.1 Image Classification]: all errors are computed from the initial state, so no token corrects another and the order has no effect. In the smallest size, the authors of Vision-TTT report 42.9 against 42.0 in box AP [Kong et al. 2026, Table 2] and 44.3 against 43.6 in mIoU [Kong et al. 2026, Table 2] in favour of their own model. It was also ahead in the two larger sizes and in classification, there by only 0.1 points in the largest [Kong et al. 2026, Table 1]. The authors attribute the difference on dense tasks to the number of steps [Kong et al. 2026, Section 5.2 Downstream Tasks]. The two models differ in size and in other parts as well, so the comparison does not isolate this cause. A second test in the same paper is closer to it. The authors varied the size of the groups in which their own model processes the tokens (see Lecture 1 §10), from 4 tokens to all 196 in a single group. The accuracy on ImageNet fell sharply at first and then rose a little [Kong et al. 2026, Section 5.4 Ablation Study], with the lowest value at 64 tokens. Many ordered steps were thus better than a single one here as well, but more steps were not better throughout. This test covers classification only.

**To remember.** If the update rule only adds, try reading without an order first, with a small convolution or a learned weight for each token in place of the decay. If it corrects what it has stored, keep an order and use two directions. The second advice rests on a single paper.

## 5. Volumes

**In short.** In a volume that is read slice by slice, the same place in the previous slice is an entire slice of steps away. The distances of §1 thus become larger. All remedies can be extended to three dimensions, but the one study on volumes read here, which concerns medical scans only, does not compare them.

A volume is a stack of slices. Its tokens are small cubes, and its grid has $n_d$ slices of $h$ rows and $w$ columns. A raster scan reads one slice after another, so the previous slice is $h \cdot w$ steps back.

A volume of 128 × 128 × 128 voxels, cut into cubes of 8 voxels a side, has 16 × 16 × 16 = 4,096 tokens. At a decay of 0.9, the left neighbour has a weight of 0.9, the upper neighbour, 16 steps back, one of 0.19, and the same place in the previous slice one of 2 × 10⁻¹². The scan effectively treats the volume as a set of separate slices. This small volume has the same problem as the large image, whose rows are also 256 tokens long.

> **Calculation.** The volume of 128 × 128 × 128 voxels: Patches of 8 × 8 × 8 voxels: 16 × 16 × 16 = 4,096 tokens; Previous slice: 16 × 16 = 256 steps back; Weight at decay 0.9: 0.9²⁵⁶ = 1.9×10⁻¹²

The remedies extend as follows. These are our derivations from the two-dimensional forms.

- **Several scans.** A token has six direct neighbours. Six scans are needed to bring all of them to one step, one along each axis in each direction.
- **A recurrence on the grid.** Each state has three predecessors, and the wave passes through $n_d + h + w - 2$ diagonal layers, 46 for this volume instead of 4,096 steps. The authors of Mamba2D suggest the extension [Mamba2D, Section 6 Conclusion] but did not test it.
- **No order.** The sum over all tokens does not change. The positional encoding has to cover the third axis, for example with a convolution over cubes.
- **Blocks.** The summaries of §7 can belong to blocks in space and time. MHLA used such blocks for video [MHLA, 2026, Section 4.1 Overview] (§7).

One study with results on volumes was read for this lecture, and it concerns medical imaging only. The authors of nnU-Net Revisited, who also introduce new configurations of nnU-Net [Isensee et al. 2024, Section 3.1 Compared Methods], compare networks for the segmentation of 3D medical scans on six data sets, in a benchmark of their own. One of these networks, U-Mamba, contains Mamba layers, which are linear mixers with decay (see Lecture 1 §7). For it they added a control: the same setting with the Mamba layers switched off [Isensee et al. 2024, Section 3.1 Compared Methods].

The score is the Dice coefficient, the overlap with the reference segmentation in per cent. When the Mamba layers stood only at the narrowest point of the network, it differed from the control by at most 0.24 points [Isensee et al. 2024, Table 1]. With Mamba layers in the encoder, it was lower on five of the six data sets, by up to 1.28 points [Isensee et al. 2024, Table 1]. The authors conclude that the layers had no effect on performance [Isensee et al. 2024, Section 4 Results and Discussion].

> **Calculation.** Dice score of U-Mamba minus the control, in points: Layers at the narrowest point: −0.18, −0.10, −0.17, 0.00, 0.24, 0.09; Layers in the encoder: −1.28, −0.67, −0.30, −0.35, 0.36, −0.66

The scores also vary with the division of the cases into training and test data. Our own comparison shows that on several data sets this variation is as large as the losses or larger. The scores therefore do not decide whether the losses are due to chance.

Variation of the scores in nnU-Net Revisited

The scores are means over the five folds of a cross-validation, in which each fifth of the cases is held out once. All networks used the same folds [Isensee et al. 2024, Section 3.2 Utilized Datasets]. For the control, the scores varied between the folds by a standard deviation of 0.3 to 2.9 points [Isensee et al. 2024, Table 3], depending on the data set. Three of the five losses, among them the largest, 1.28 points, are smaller than this spread on their data sets. The other two, of about 0.7 points on ACDC and AMOS, are larger. This comparison is ours and only a rough measure. The spread also contains differences between the cases, which affect all networks, and the paper does not report how much the losses themselves vary between the folds. The comparison therefore does not decide whether a loss is due to chance.

**To remember.** Compare a small difference between two networks with the variation between folds before interpreting it, and remember that this variation is only a rough measure.

The result of the study holds for one network design, trained from scratch on medical scans. The authors themselves regard three of the six data sets as less suitable [Isensee et al. 2024, Section 4 Results and Discussion] for comparing methods. The study does not compare reading orders, and it says nothing about other linear mixers or about video.

**To remember.** For a volume, begin with a reading without an order or with scans along all three axes, because a scan along the rows alone separates the slices by $h \cdot w$ steps. Test the choice against a control in which the mixer is switched off, because this advice follows from the distances and not from results on volumes.

## 6. Rank and entropy

**In short.** If all patches read the same small summary, their views of the image cannot differ much. There are two separate findings. The number of independent views is limited by the head size, which follows from the mathematics. And each view is spread over much of the image, which was measured in trained models.

Reading without an order removes the problem of distance and leaves the other one. Softmax attention can place nearly all the weight of a query on a few patches, and on different patches for each query. Linear attention does this much less. Figure 2 shows the difference on the house picture.

**Figure 2.** The map of linear attention hardly depends on the query. Each picture is shaded by the weights that the outlined patch gives to all patches. *Try:* click on the sky, the roof, and the grass. The softmax map follows the query. The linear map stays almost the same: for no query does more than 11% of its weight lie differently from the average map, and on average it is 7%. With a summary for each block of 2 × 2 patches (§7), part of the difference returns. *Simplified:* all three maps use the same queries and keys, made from colour and position and not learned. They show the structure of each mechanism, not the attention of a trained model.

### A limit on the number of different views

Write the attention weights as a table with one row for each query and one column for each key. For plain linear attention this table is

$$
\mathbf{A} = \mathrm{diag}\big(\phi(\mathbf{Q})\,\bm{n}\big)^{-1}\, \phi(\mathbf{Q})\, \phi(\mathbf{K})^\top .
$$

It is the product of a matrix with $N$ rows and $d$ columns and one with $d$ rows and $N$ columns, scaled row by row. Its rank, the number of independent rows, is therefore at most $d$. With a head of size 1, all rows would be identical after the normalisation. With a head of size 64, every row is a combination of the same 64 patterns, whether the image has 196 patches or 65,536. The limit has the same origin as that of the state (see Lecture 1 §5), the number of entries of a key. A larger head raises both, but the operations of linear attention grow with the head size as well (see Lecture 1 §3). In softmax attention the exponential is applied to each score separately, and this bound does not hold.

The bound concerns the weights, not the output. The output of a head has $d_v$ entries for each token, so its rank is at most $d_v$ for softmax attention as well. What linear attention loses is the freedom to choose, for each query, which patches to average.

The authors of MHLA measured the rank in trained models with linear attention. It was capped by the head size [MHLA, 2026, Section 3.2 Global Context Collapse, ‘Rank limitation’], which is at most about 72 in such models.

**To remember.** A larger head raises the limit on the number of patterns, and more tokens do not. To compare two mechanisms, look at the rank of the attention weights and not of the outputs, whose rank is limited in both.

### How widely the weight is spread

Entropy measures how widely one row spreads its weight. A row that gives 0.97 to one of four patches and 0.01 to each of the others has an entropy of 0.17. A row with 0.25 for each patch has 1.39, the largest possible value for four patches. The authors of MHLA averaged the entropy over 500 random samples [MHLA, 2026, Section 3.2 Global Context Collapse, ‘Loss of sparsity’] and found it to be much higher for linear than for softmax attention. They call the two findings together *global context collapse* [MHLA, 2026, Section 3.2 Global Context Collapse, ‘Loss of sparsity’].

> **Calculation.** Entropy of two rows with four weights: 0.97, 0.01, 0.01, 0.01: 0.17; 0.25, 0.25, 0.25, 0.25: ln 4 = 1.39

The two should not be confused. A low rank says that the rows are similar to each other, and a high entropy says that each row is diffuse. If all rows placed their entire weight on the same single patch, the rank would be one and the entropy zero. The high entropy therefore does not follow from the low rank. It was observed in the models that were trained.

The authors also measured both for softmax attention, for other linear variants, and for the blocks of §7. The parts of the paper read here do not name the models or the kind of data used for these measurements. A scan with decay is itself a local reading, so its map may look different. We found no measurement of rank or entropy for maps with decay or correction in the papers read.

**To remember.** Low rank means that all queries see alike, and high entropy means that each sees everything a little. The first is a mathematical limit, the second a measurement.

## 7. Summaries for blocks

**In short.** Instead of one summary for the whole image, each block of patches can have its own. A patch then reads a mixture of these summaries and can give more weight to some blocks than to others. This allows many more different views at almost no extra cost. In the published tests of this method, MHLA, it was more accurate than plain linear attention, and often than softmax attention.

If a single summary is the cause, several summaries are an obvious remedy. MHLA, multi-head linear attention, divides the image into $M$ blocks of neighbouring tokens and writes a separate summary for each [MHLA, 2026, Section 4.1 Overview]. Despite the name, this is different from the usual heads, which divide the channels of all tokens. Here the tokens themselves are divided.

### A mixture of summaries

A query does not read only from its own block. It reads from a mixture of all summaries, and the shares are learned for each pair of blocks. For a token $t$ in block $i$,

$$
\bm{o}_t = \frac{\big(\sum_{b} m_{ib}\, \mathbf{S}_b\big)\, \phi(\bm{q}_t)}{\big(\sum_b m_{ib}\, \bm{n}_b\big)^\top \phi(\bm{q}_t)} ,
$$

where $\mathbf{S}_b$ and $\bm{n}_b$ are the summary and the normaliser of block $b$, and $m_{ib} \ge 0$ is the share of block $b$ for the readers in block $i$. The shares are the same for all tokens of a block. In training they start from values that decrease with the distance between the blocks [MHLA, 2026, Section 4.2 Multi-Head Mixing] and are then learned. If all shares are equal, the result is plain linear attention again.

Consider an image of 64 × 64 = 4,096 tokens and a head of size 64. With one summary, the rank of the attention map is at most 64. Now divide the image into 16 blocks of 256 tokens. Each block can contribute up to 64 independent patterns, and the bound rises to 16 × 64 = 1,024. The paper gives the general form for blocks of $N_b$ tokens, a bound of $\min\big(N, \sum_{b=1}^{M}\min(N_b, d)\big)$ [MHLA, 2026, Section 4.3 Analysis of Multi-Head Linear Attention, ‘Rank analysis’].

> **Calculation.** Bound on the rank for an image of 64 × 64 tokens: One summary: head size 64; 16 blocks of 16 × 16 = 256 tokens, each contributes at most min(256, 64) = 64; 16 × 64 = 1,024

The additional cost is small. Mixing the summaries takes about $M^2 d^2$ operations, which for 16 blocks and 4,096 tokens is about 6% of the work of building them. As long as $M^2$ does not exceed $N$ [MHLA, 2026, Section 4.3 Analysis of Multi-Head Linear Attention, ‘Efficiency analysis’], the total remains proportional to the number of tokens.

> **Calculation.** Cost of mixing 16 block summaries, against building them: Mixing: 16² × 64² multiplications; Building: 4,096 × 64² multiplications; 16² ÷ 4,096 = 6%

**To remember.** A summary for each block raises the bound on the rank, from 64 to 1,024 with 16 blocks and a head of size 64. The learned shares let each part of the image choose which blocks to consult.

### Results

The authors exchanged the token mixer in two sizes of DeiT, a plain Vision Transformer, and measured top-1 accuracy on ImageNet.

| Token mixer       |                  DeiT-Tiny |                 DeiT-Small |
|:------------------|---------------------------:|---------------------------:|
| Linear attention  | 69.8 [MHLA, 2026, Table 2] | 77.6 [MHLA, 2026, Table 2] |
| Softmax attention | 72.2 [MHLA, 2026, Table 2] | 79.8 [MHLA, 2026, Table 2] |
| MHLA              | 75.8 [MHLA, 2026, Table 2] | 81.0 [MHLA, 2026, Table 2] |

MHLA was ahead of softmax attention at the same number of parameters and operations. Blocks are not the only way to achieve this. In the same table, other linear variants were also ahead of softmax attention, with somewhat more parameters: three in the smaller size, at 74.1 to 75.1% [MHLA, 2026, Table 2], and two in the larger, at 80.4 and 80.3% [MHLA, 2026, Table 2]. MHLA was the most accurate in both.

It would be wrong to credit the blocks with the whole gain, however, because these models also contain a positional encoding by convolution. §9 returns to this.

The authors also examined the attention maps, which is a direct test of the argument above. They report a higher rank than for the other linear variants [MHLA, 2026, Section 4.3 Analysis of Multi-Head Linear Attention, ‘Rank analysis’] and an entropy below even that of softmax attention [MHLA, 2026, Section 4.3 Analysis of Multi-Head Linear Attention, ‘Sparsity analysis’].

A further experiment used much longer inputs. In a video generator with 31,500 tokens, the authors replaced the attention layers of a trained model and trained it further [MHLA, 2026, Section 5.3 Video Generation]. On VBench, a score for generated videos, the original with softmax attention reached 83.3 [MHLA, 2026, Section 5.3 Video Generation], plain linear attention 58.2 [MHLA, 2026, Section 5.3 Video Generation], and MHLA 82.6 [MHLA, 2026, Section 5.3 Video Generation], in half the time of the original. The two linear models started from the weights of the softmax model, so this shows how well a trained model can be converted, not how the mixers compare when trained from the beginning.

**To remember.** In its authors’ tests, MHLA recovered most or all of what plain linear attention loses against softmax attention. In the video generator with 31,500 tokens, the plain form lost far more than MHLA. Before you choose blocks, compare them with other linear variants, some of which were also ahead of softmax attention.

#### Rank of the mixing (research level)

The bound of 1,024 is not reached automatically. Collect the shares $m_{ib}$ in a matrix $\mathbf{M}$ with one row and one column for each block. If all shares are equal, all rows of $\mathbf{M}$ are the same, its rank is one, and the attention map again has a rank of at most 64, although there are 16 summaries.

In general, let $\mathbf{M}$ have rank $r$, so that $\mathbf{M} = \sum_{l=1}^{r}\bm{x}_l\bm{y}_l^\top$. Before normalisation, the weight of a token $s$ in block $b$ for a token $t$ in block $i$ is

$$
m_{ib}\,\phi(\bm{q}_t)^\top\phi(\bm{k}_s) = \sum_{l=1}^{r}\big(x_{l,i}\,\phi(\bm{q}_t)\big)^\top\big(y_{l,b}\,\phi(\bm{k}_s)\big) .
$$

This is a dot product of two vectors with $rd$ entries, so the rank of the map is at most $rd$. To reach the bound of the 16 blocks, the shares have to form a matrix of full rank. The initial values, which depend on the distance between blocks, differ from row to row. The bound is therefore not a prediction, and the rank of a trained model has to be measured, as the authors did. Figure 2b computes the full map for a small image and shows its singular values.

**Figure 2b (research level).** Blocks give the attention map more independent patterns than the feature size allows for a single summary. The maps show the weights of one query in a synthetic image or volume. The curves below show the singular values of the whole map for an image of 12 × 12 tokens, in which the blocks have half the side set above. The effective rank beside each curve estimates how many of these values matter, since small ones hardly count. *Try:* enlarge the blocks and see the third curve fall towards the second, which ends at the number of features. Then change the feature map or the temperature of the softmax. *Simplified:* queries and keys are equal and made by hand from brightness and position. The shares of the blocks have their initial values and are not trained.

**To remember.** The rank of the map is at most the rank of the mixing matrix times the head size. Equal shares bring back the limit of a single summary.

## 8. Hybrid models

**In short.** A model can use a linear mixer in most layers and softmax attention in a few. In vision models with stages, softmax attention is affordable in the late stages, where few tokens remain. Such hybrids were often better than the pure models they were compared with, but not with every division of the layers. If the softmax layers see only a short window, they give no direct access to what lies outside it.

A linear mixer need not be used in every layer. The state is a summary, and a few layers of softmax attention can look up single tokens exactly. A model that contains both is called a hybrid.

### Where softmax attention is affordable

In a model with stages, the number of tokens falls by a factor of four from stage to stage, and the number of scores of softmax attention by a factor of sixteen.

**Running example.** The large image has 65,536 tokens in the first stage of such a model, then 16,384, 4,096, and 1,024. If all stages used softmax attention with one head in one layer each, the last two would compute only 0.4% of all scores. A linear mixer in the first two stages removes nearly the entire quadratic cost. Whether the model also becomes faster has to be measured.

> **Calculation.** Scores of softmax attention in four stages of the large image: 256 × 256 = 65,536 tokens: 4.3×10⁹ scores; 128 × 128 = 16,384 tokens: 2.7×10⁸ scores; 64 × 64 = 4,096 tokens: 1.7×10⁷ scores; 32 × 32 = 1,024 tokens: 1.0×10⁶ scores; Last two stages: 0.4% of the sum

The authors of Mamba2D tested all divisions of the four stages (Mamba2D). The table gives the accuracy on ImageNet and the images per second for inputs of three sizes.

| Mamba2D stages, then attention stages |                   Top-1 | 512 × 512 | 1024 × 1024 | 2048 × 2048 |
|:--------------------------------------|------------------------:|----------:|------------:|------------:|
| 4 and 0                               | 78.6 [Mamba2D, Table 6] |      92.2 |        49.7 |        20.3 |
| 3 and 1                               | 78.9 [Mamba2D, Table 6] |      86.2 |        51.0 |        20.7 |
| 2 and 2                               | 79.6 [Mamba2D, Table 6] |      95.5 |        62.9 |        22.5 |
| 1 and 3                               | 79.7 [Mamba2D, Table 6] |     102.8 |        70.8 |        18.6 |
| 0 and 4                               | 79.4 [Mamba2D, Table 6] |     123.0 |        56.9 |         6.0 |

The hybrids with two or three attention stages were slightly more accurate than either pure model. The one with a single attention stage was less accurate than softmax attention throughout. The speed depends strongly on the size of the image. At 512 × 512 pixels softmax attention in all stages was the fastest choice. At 1024 × 1024 pixels, with 65,536 tokens in the first stage, a hybrid was the fastest, but softmax attention throughout was still faster than no softmax attention at all. At 2048 × 2048 pixels it was the slowest by far. The quadratic cost in operations thus became visible in the time only for large images.

In VSSD, softmax attention in the last stage gained 0.2 points [Shi et al. 2024, Table 5] on ImageNet with fewer parameters.

**To remember.** In a model with stages, place the linear mixer in the early stages, which contain nearly all of the quadratic cost, and softmax attention in the late ones. Measure the speed at your own image size, because at 512 × 512 pixels softmax attention throughout was faster.

### How many layers

Models without stages mix the two kinds of layers in a fixed proportion. The table shows the best proportion found in three studies, two of them on text.

| Study                        | Data  | Best share of softmax layers                                        | Compared with                          |
|:-----------------------------|:------|:--------------------------------------------------------------------|:---------------------------------------|
| Mamba-2 (Dao and Gu 2024)    | text  | about 10%, perplexity 8.26 [Dao and Gu 2024, Table 2]               | none: 8.60, a transformer: 8.68        |
| Kimi Linear (Kimi Team 2025) | text  | 25%, validation perplexity 5.65 [Kimi Team 2025, Table 1]           | all: 5.77, no model without            |
| MHLA (MHLA, 2026)            | video | 33%, score 83.8 in 103 s [MHLA, 2026, Section 5.3 Video Generation] | none: 82.6 in 81 s, all: 83.3 in 166 s |

Perplexity is lower for better models, the video score is higher. In all three a mixture was best, but the best proportion differs, and near the optimum the results differ little. Too few softmax layers can be worse than softmax attention alone: in Kimi Linear, one layer in sixteen gave a validation perplexity of 5.82 [Kimi Team 2025, Table 1]. On the training data, however, the same model was slightly better than softmax attention alone, with 9.34 against 9.45 [Kimi Team 2025, Table 1]. The two kinds of data differ clearly in their distribution [Kimi Team 2025, Section 5.2 Ablation on Key Components of Kimi Linear], so the order of these two models depends on the data on which they are measured. The authors of MHLA tested only this one mixture, in which layers of a trained softmax model were replaced (§7).

**To remember.** Begin with a share of softmax layers between a tenth and a third, the range of the best results in three studies, and test one lower and one higher share. Only one of these studies used visual data.

### A window is not a view of everything

Some hybrids limit their softmax layers to a sliding window of recent tokens, which keeps the cost linear. This changes what they can do. The authors of Gated DeltaNet-2 trained language models with and without such layers, with a window of 2,000 tokens [Gated DeltaNet-2, 2026, Section 4 Experiments, ‘Setup’]. For a passkey hidden in 8,000 tokens of filler text, the test S-NIAH-1 of Lecture 1 §10, the model with windows found 27% [Gated DeltaNet-2, 2026, Table 3] and the model with the memory alone 98% [Gated DeltaNet-2, 2026, Table 3]. At 4,000 tokens the hybrid was behind in two tests and ahead in two others, those with a long identifier and with several facts.

On the six tasks with real documents of Lecture 1 §10, the order was the reverse of that for the passkey. The model with windows reached an average accuracy of 42.3% [Gated DeltaNet-2, 2026, Table 4], against 29.9% [Gated DeltaNet-2, 2026, Table 4] for the memory alone and 38.1% [Gated DeltaNet-2, 2026, Table 4] for a transformer. These texts, however, were cut to 2,000 tokens [Gated DeltaNet-2, 2026, Table 4], the length of the window, so the window reached nearly everything.

The test with the passkey does not show that the window is the cause of the loss. The models were trained on 4,000 tokens [Gated DeltaNet-2, 2026, Section 4 Experiments, ‘Setup’], so 8,000 is beyond their training length. In the same table a transformer, whose softmax layers see all tokens, found the passkey in 51% of the cases at 4,000 tokens and never at 8,000 [Gated DeltaNet-2, 2026, Table 3]. Access to all tokens was therefore not sufficient either. A second possible cause is that the hybrid gives part of its layers to the window, so that fewer layers carry the memory.

The vision papers read here contain no such test, although attention in local windows is common on images. What can be said follows from the definition. A window gives exact access to what is near. What is far away still has to pass through the memory or through many layers.

**To remember.** Do not rely on a short window to recall something distant, because it gives direct access to nearby tokens only. A few layers with a view of all tokens can provide this access but do not guarantee the recall. Train and test at the full length of your input.

## 9. Reading the comparisons

**In short.** A table of results compares entire models, and models differ in more than their token mixer. A better way to cut the image into patches, or a small added convolution, can be worth more than the mixer itself. Operations, throughput, and latency measure different things. Compare numbers only within one paper, and check what else was changed.

The sections so far have quoted many scores. This one uses three of the sources to show what can make a comparison misleading.

**Parts that only one side has.** ViG publishes the steps that led to its model (Liao et al. 2024). It starts from gated linear attention in place of softmax attention in DeiT, at 66.1% on ImageNet. The first change was a better patch embedding [Liao et al. 2024, Table 3], the layer that turns pixels into tokens. It has nothing to do with attention, and it gained 7.7 points. All later steps together, including the second direction, gained 3.4. The finished model is compared with DeiT at 72.2% [Liao et al. 2024, Table 3], which as published does not have the new embedding. The difference of 5 points between the two therefore says little about the mixers.

> **Calculation.** What ViG gained before its own steps: New patch embedding: 73.8 − 66.1 = 7.7 points; All later steps: 77.2 − 73.8 = 3.4 points

**Added convolutions.** MHLA adds a positional encoding by a convolution over 3 × 3 tokens [MHLA, 2026, Appendix E Extra Implementation Details, ‘Image Classification’] to its classification models. The paper says that all baselines were trained in the same way [MHLA, 2026, Appendix E Extra Implementation Details, ‘Image Classification’]. The two scores for softmax attention, however, are identical to those that other papers list for DeiT, 72.2 [Yu and Wang 2024, Table 1] and 79.8 [Yu and Wang 2024, Table 1], so it is not clear that these models had the encoding too. How much it can matter is shown by the authors’ own test on small models that generate images. The score, FID, compares generated with real images, and lower is better.

| Small image generator                        |                         FID |
|:---------------------------------------------|----------------------------:|
| Linear attention                             | 89.7 [MHLA, 2026, Table 12] |
| MHLA alone                                   | 76.4 [MHLA, 2026, Table 12] |
| Softmax attention                            |  68.4 [MHLA, 2026, Table 3] |
| MHLA with the convolution                    | 64.0 [MHLA, 2026, Table 12] |
| MHLA with the convolution and an output gate | 59.8 [MHLA, 2026, Table 12] |

The blocks account for less than half of the improvement over linear attention. Without the added parts, MHLA was behind softmax attention here. In the largest generator the picture was different: MHLA alone came close to softmax attention, and the convolution alone made it worse [MHLA, 2026, Table 3]. With the convolution and the gate together, it was slightly ahead [MHLA, 2026, Table 3].

**Different measures of cost.** In MILA’s experiment, decay in a scan raised the number of operations only from 4.5 to 4.8 billion for each image, but lowered the throughput by about a third (§4). Operations that must follow one another cannot use the whole GPU (see Lecture 1 §11). Throughput in turn is not latency, the time for a single input, which Mamba2D’s benchmark reports (§3). State which of the three is meant.

**Small differences.** For almost all comparisons in this lecture, the papers report one value and no variation between repeated runs. The authors of MHLA are an exception. They report the FID of their finished image generators over three runs, without saying whether the training was repeated as well. It varied by a standard deviation of 0.1 or less [MHLA, 2026, Table 11]. This spread is small beside the differences in the table above, but it holds only for these models and this score. nnU-Net Revisited, which concerns medical imaging only, gives a variation between folds, that is, between divisions of the data and not between repeated runs (§5). The authors of VMamba say that they did not analyse the statistical significance [Liu et al. 2024, NeurIPS Paper Checklist] because training is too expensive, and that they expect the pattern to hold in repeated runs [Liu et al. 2024, NeurIPS Paper Checklist]. A difference of 0.2 points in one paper should not decide anything. It gains weight when several groups find the same direction.

**To remember.** Before crediting the token mixer, check four things: the same paper, the same added parts, the same measure of cost, and a difference larger than chance.

## 10. Choosing a mixer

**In short.** First count the tokens. With a few hundred, softmax attention is affordable, and in the comparisons with DeiT the finished linear models, which read in two directions, saved no time. With many thousands it can be several times faster, but the number at which this begins depends on the model. Then ask what the task needs. In the tests of MambaOut and Mamba2D, classification did not need the recurrence, whereas dense tasks gained from it and from local detail.

The choice depends on two questions: whether the input is large enough for a linear mixer to pay, and what the output requires.

### Number of tokens and measured speed

The operations of softmax and linear attention differ by about $N/d$, the number of tokens divided by the head size (see Lecture 1 §3). The gain in a complete model is smaller. Three papers measured their models against DeiT, with patches of 16 pixels and without stages. The factors are those of the smallest models. Speed is measured in images per second, except for ViG at 1024 × 1024 pixels, where the paper refers to latency [Liao et al. 2024, Section 5.4 Ablation Study].

| Image, pixels | Tokens | N/d for a head of size 64 | Measured speed against DeiT                                                                                                                  |
|:--------------|-------:|--------------------------:|:---------------------------------------------------------------------------------------------------------------------------------------------|
| 224 × 224     |    196 |                         3 | ViG somewhat slower [Liao et al. 2024, Section 6 Conclusion], Vision-TTT slightly slower [Kong et al. 2026, Section 5.3 Efficiency Analysis] |
| 512 × 512     |  1,024 |                        16 | Vision Mamba about equal [Zhu et al. 2024, Section 4.1 Image Classification]                                                                 |
| 1024 × 1024   |  4,096 |                        64 | ViG 4.8 times as fast [Liao et al. 2024, Section 5.4 Ablation Study]                                                                         |
| 1248 × 1248   |  6,084 |                        95 | Vision Mamba 2.8 times as fast [Zhu et al. 2024, Section 4.1 Image Classification]                                                           |
| 1280 × 1280   |  6,400 |                       100 | Vision-TTT 4.7 times as fast [Kong et al. 2026, Section 5.3 Efficiency Analysis]                                                             |

Ratios of 64 to 100 became factors of 2.8 to 4.8. The layers that process each token on its own cost the same in both models, and softmax attention uses the GPU more fully than a scan does. The second direction is part of the price: with one direction, the starting point of ViG still processed 6,662 images per second at 196 tokens, against 5,761 for DeiT [Liao et al. 2024, Table 3], although its accuracy was then only 66.1%, against 72.2% [Liao et al. 2024, Table 3]. In these measurements the linear models began to pay between about 1,000 and 4,000 tokens.

> **Calculation.** Tokens divided by a head size of 64: 224 × 224 pixels: 14 × 14 = 196 tokens, 3 times; 512 × 512 pixels: 32 × 32 = 1,024 tokens, 16 times; 1024 × 1024 pixels: 64 × 64 = 4,096 tokens, 64 times; 1248 × 1248 pixels: 78 × 78 = 6,084 tokens, 95 times; 1280 × 1280 pixels: 80 × 80 = 6,400 tokens, 100 times

This range does not hold for every architecture. In Mamba2D, which has stages, softmax attention throughout was still faster than no softmax attention at 1024 × 1024 pixels, with 65,536 tokens in the first stage (§8). At 1536 × 1536 pixels [Mamba2D, Table 6] the order had changed, with 17.7 against 30.8 images per second. Memory follows a similar course, in the plain models, with savings of about 90% [Liao et al. 2024, Section 5.4 Ablation Study] for ViG at 4,096 tokens. The exact point also depends on the hardware and the implementation.

**To remember.** In a model without stages, do not expect a linear mixer that reads in two directions to be faster below about 1,000 tokens. From about 4,000 it was several times faster in three studies, although far less than $N/d$ suggests. In one model with stages the change came much later, so measure your own.

### What the task needs

MambaOut examines a more basic matter, whether vision needs a recurrence at all (Yu and Wang 2024). Its authors removed the state-space part from a Mamba block, so that only a convolution over 7 × 7 tokens mixes them, and compared the result with published Mamba models of similar size.

| Task                  |                    MambaOut-Tiny |          VMamba-T, later version |                    LocalVMamba-T |
|:----------------------|---------------------------------:|---------------------------------:|---------------------------------:|
| Classification, top-1 | 82.7 [Yu and Wang 2024, Table 1] | 82.5 [Yu and Wang 2024, Table 1] | 82.7 [Yu and Wang 2024, Table 1] |
| Detection, box AP     | 45.1 [Yu and Wang 2024, Table 2] | 47.4 [Yu and Wang 2024, Table 2] | 46.7 [Yu and Wang 2024, Table 2] |
| Segmentation, mIoU    | 47.4 [Yu and Wang 2024, Table 3] | 48.3 [Yu and Wang 2024, Table 3] | 47.9 [Yu and Wang 2024, Table 3] |

In this comparison, classification did not need the recurrence. In the dense tasks the model without it fell behind, by 0.5 to 2.3 points against these two models, which have the highest box AP among the Mamba models of this size in the paper’s table. Some weaker ones it surpassed [Yu and Wang 2024, Section 4.3 Object detection & instance segmentation on COCO]. The authors conclude that a state-space layer is not necessary for classification on ImageNet [Yu and Wang 2024, Section 3.4 Hypotheses regarding the necessity of Mamba for vision] but still worth exploring for detection and segmentation [Yu and Wang 2024, Section 3.4 Hypotheses regarding the necessity of Mamba for vision].

This does not mean that a convolution alone gives the highest accuracy on classification. The authors of VSSD list their own model of about the same size beside MambaOut-Tiny, with 83.7 for VSSD-T [Shi et al. 2024, Section 4.1 Classification] against 82.7 [Shi et al. 2024, Section 4.1 Classification]. The lead does not hold in every size. In the next larger one, VSSD-S [Shi et al. 2024, Section 4.1 Classification] and MambaOut-S [Shi et al. 2024, Section 4.1 Classification] are level at 84.1, and in the largest VSSD has 84.7 [Shi et al. 2024, Section 4.1 Classification] against 84.2 [Shi et al. 2024, Section 4.1 Classification]. The differences are no evidence for a recurrence, because the state-space layer of VSSD reads without an order (§4). They cannot be credited to this layer alone either, because the models also have softmax attention in the last stage [Shi et al. 2024, Section 3.3 Vision State Space Duality Model] and other additions.

Mamba2D’s ablation tests the scan within a single model. Without it, classification was unchanged, and detection fell from 42.8 to 41.1 [Mamba2D, Table 7]. Segmentation hardly depended on the scan, with 42.8 instead of 43.1, and lost more when the convolution was removed, with 41.8. The model has softmax attention in its last two stages, with or without the scan.

Why the dense tasks gain is open. The authors of MambaOut refer to the larger number of tokens. Dense tasks also need an answer at each place, and the data do not separate the two explanations. The large MILA model, which has a view of all tokens but no recurrence, was ahead of VMamba in both dense tasks (§4), so the wide view may matter more than the recurrence. In MambaOut’s own tables, the best models that combine convolution with softmax attention were ahead of all Mamba models [Yu and Wang 2024, Section 4.3 Object detection & instance segmentation on COCO].

**To remember.** Ask of a result on dense tasks which part produced it: the scan, the convolution, or softmax attention in the late stages. In Mamba2D, detection depended more on the scan and segmentation more on the convolution.

### Starting points

The following table is our own inference from the findings of the lecture. No study read here has tested it as a whole. It suggests what to try first and not what will be best.

| Situation                                                         | Starting point                                                                                     | Reason                                                                                                                                                                    |
|:------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| A few hundred tokens                                              | softmax attention, or convolution alone for classification                                         | the ratio $N/d$ is small, and with 196 tokens ViG and Vision-TTT were not faster than DeiT                                                                              |
| Many tokens, one label for each image                             | linear attention without an order, with a positional encoding by convolution                       | as accurate as a scan and faster in two studies, both with small images (§4)                                                                                              |
| Many tokens, dense output                                         | a mixer that reads in all directions, with a convolution, and softmax attention in the late stages | a second direction helped in most tests, and late stages are cheap (§2, §3, §8)                                                                                           |
| The map is diffuse, or accuracy is lost against softmax attention | a summary for each block, compared with another linear variant                                     | a higher bound on the rank, and higher accuracy in the authors’ tests (§7)                                                                                                |
| Something distant must be recalled exactly                        | some softmax layers that see all tokens, trained at the full length                                | a window has no direct access, and a memory of fixed size can lose it (§8, see Lecture 1 §5). In the passkey test, on text, a view of all tokens alone was not sufficient |
| A volume                                                          | as for dense output, with all three axes covered                                                   | our extension, not compared in the one study on volumes read here, which concerns medical scans only (§5)                                                                 |

The table has three limits. Most of its support comes from small models, tested by their own authors. Each row joins results from different papers, whose models differ in more than the mixer. The rows were also studied separately, so nothing is known here about their combination.

The first and the last step are the same in all cases. Count the tokens at the start, and measure time and memory on your own hardware at the end. If an existing model is to be converted, begin with the layers that have the most tokens.

**To remember.** Let the task decide after the count. For classification, include a model that has only convolutions in the comparison. For dense tasks, begin with a view in all directions, local detail, and softmax attention where tokens are few. Treat this as a first experiment and not as a result.

## 11. Summary

**In short.** An image can be read by a linear memory in an order or all at once. An order separates neighbours, and no order gives all patches nearly the same view. Several scans, a recurrence on the grid, positional encodings, blocks, and a few softmax layers repair different parts of this. Which one is worthwhile depends on the number of tokens and on whether the output is dense.

- **Distance.** In a raster scan the patch above is a whole row of steps away. At a decay of 0.9 and 32 columns it has a weight of 0.034, against 0.9 for the left neighbour. In a volume the previous slice is a whole slice of steps away.
- **Direction.** A single scan shows each patch only what came before it. A second direction helped in most tests, on classification and on dense tasks, but not in all.
- **Two dimensions.** Scans along the columns or a recurrence on the grid bring the patch above to one step. The recurrence on the grid needs one step for each diagonal.
- **No order.** In two studies of classification, reading all patches at once was at least as accurate as a scan and faster, once a positional encoding or a weight for each token replaced the decay. The delta rule needs an order, and in the one paper read here that tested this, the ordered steps did better.
- **Diffuse attention.** The rank of a linear attention map is at most the head size. Its entropy was also high in trained models, which is a separate finding. For maps with decay or correction we found no measurement.
- **Blocks.** A summary for each of 16 blocks raises the bound from 64 to 1,024. MHLA’s maps had a higher rank and a lower entropy, and it was more accurate than plain linear attention. Part of the gain comes from an added convolution.
- **Hybrids.** Softmax attention costs little in the late stages of a model. In three studies, a minority of softmax layers gave the best result. A short window gives no direct access to distant tokens.
- **Choice.** In models without stages, linear mixers that read in two directions became faster than softmax attention between about 1,000 and 4,000 tokens, and much later in one model with stages. In MambaOut’s comparison a convolution alone was as good as the Mamba models for classification, but not as good as the best of them for dense tasks.

The reading order and the update rule are separate choices, and they limit each other. A rule that corrects what it has stored needs an order, and an image does not provide one.

## 12. Open questions

- **Which update rule suits images?** Decay (ViG) and correction (Vision-TTT) have both been used in image models. No paper read here compares addition, decay, and correction in the same image model. MILA compares the first two, and the rules that combine decay and correction have no results on images in the papers read here.
- **Does the advantage of reading without an order hold for dense tasks?** MILA and VSSD tested it step by step on classification only. Their finished models did well on dense tasks, but whole models differ in more than the order. For a correcting rule, Vision-TTT with its ordered steps was ahead of a model with a single step.
- **Is there a delta rule for a grid?** Mamba2D gives the state two predecessors, but its rule is additive. A correction would have to combine two states that may hold different values for the same key.
- **How diffuse are maps with decay or correction?** Rank and entropy were measured for softmax attention, for plain linear attention, and for some variants, but we found no values for these maps in the papers read.
- **What changes in volumes?** The distances and the token counts are known, but the one study on volumes read here concerns the segmentation of medical scans and does not compare reading orders (§5). The advice of §5 follows from the distances alone.

## 13. Check yourself

**Explain**

1.  Vision Mamba reads the rows in both directions, VMamba also the columns. Which neighbours does each of them bring to one step?
2.  An attention map has rank 1. Must its rows have a high entropy?

**Estimate**

3.  An image has 24 columns of patches and is read by a raster scan with a constant decay of 0.95. What are the weights of the left and the upper neighbour?
4.  An image has 1,024 tokens and the head size is 32. What is the bound on the rank of the attention map with one summary, and with 4 blocks of 256 tokens?
5.  An image of 1536 × 1536 pixels has patches of 16 pixels, and the head size is 64. By how much do the operations of softmax and linear attention differ? What speed-up of the whole model would you expect?

**Diagnose**

6.  A segmentation model with a linear mixer finds the lower edges of objects well and the upper edges poorly. Classification with the same backbone is good. What would you examine first?
7.  A paper reports that its linear mixer is 3 points better than softmax attention. Its model has a new patch embedding and a depthwise convolution in every block, and the softmax result is taken from an older paper. What is wrong, and which experiment would settle it?

**Decide**

8.  You classify photographs of 224 × 224 pixels and consider replacing softmax attention with a scan in four directions, to save time. What do you advise?
9.  You segment images of 2048 × 2048 pixels. Your model has four stages, and the first one has a token for every 4 × 4 pixels. Choose a mixer for each stage and a reading order. Would you decide in the same way for images of 512 × 512 pixels?
10. A video model has to recognise that an object in the last second is the same as one in the first second. A colleague proposes a linear memory with softmax attention in a window of one second. What is the risk?

**Estimate, at the Research level**

11. In a recurrence on the grid with a decay of 0.8, one patch lies one row above and two columns to the left, and another lies three columns to the left. What are their weights? What weight would the second have in a raster scan?
12. An attention map has 16 blocks and a head size of 64. The matrix of shares has rank 4. What is the bound on the rank of the map?

Answers

1.  Vision Mamba brings the left and the right neighbour to one step. The patches above and below remain a whole row away. VMamba brings all four to one step (§2).
2.  No. If all rows place their whole weight on the same patch, the rank is 1 and the entropy is zero. High entropy is a separate, measured property (§6).
3.  The left neighbour has 0.95. The upper one is 24 steps back and has 0.95²⁴, about 0.29 (§1).
4.  With one summary the bound is 32. With 4 blocks it is 4 × 32 = 128, provided that the shares of the blocks form a matrix of full rank (§7).
5.  There are 96 × 96 = 9,216 tokens, so the ratio is 144. The model as a whole gains much less. In the measurements of §10, ratios of 64 to 100 gave factors of 2.8 to 4.8. The factor has to be measured (§10).
6.  The reading order. An error with a direction suggests a scan from one corner. Near an upper edge, the patches of the object below it have not been read yet. Read in two directions, or alternate them between blocks. That classification is good does not exclude this fault (§1 to §3).
7.  The comparison mixes the mixer with two other changes, and each of them can be worth several points. Train the softmax model with the same embedding, convolution, and recipe (§9).
8.  Keep softmax attention. With 196 tokens the ratio is about 3, and ViG was slightly slower than DeiT at this size. If time matters, a convolutional model is another candidate, since MambaOut was at least as accurate as the Mamba models in its comparison on classification (§10).
9.  The first stage has 512 × 512 = 262,144 tokens, and the last two have 16,384 and 4,096. Use a linear mixer in the first two stages and softmax attention in the last two, the fastest division of Mamba2D at this size. Read in at least two directions or without an order, and include a depthwise convolution. Measure the segmentation, not only the classification. At 512 × 512 pixels softmax attention in all stages was the fastest and almost as accurate on ImageNet, so it should be tested first (§2, §4, §8).
10. The window cannot reach the first second, so the object has to survive in the memory of fixed size. In a test on text, such a hybrid found a distant passkey much less often than the memory alone. This does not prove that the window is the cause, because a transformer with a view of all tokens did even worse. Give some layers direct access to all tokens, train at the full length, and test the recall over it (§8).
11. The first is three steps away, and three paths lead from it: 3 × 0.4³ = 0.192. For the second there is one path, 0.4³ = 0.064. In a raster scan it would have 0.8³ = 0.512 (§3).
12. At most 4 × 64 = 256, although there are 16 summaries (§7).

## 14. Limits of the evidence

**In short.** The distances, the bounds, and the costs of this lecture can be checked by hand. What helps a trained model comes from experiments by the authors of each method, mostly reported from one run, mostly with small models, and mostly on classification.

The weights in a scan, the number of steps, and the bounds on the rank follow from the equations, for a decay that is constant. Trained models compute the decay from each token and contain other layers that carry information. The calculations therefore explain a tendency and do not predict a score.

The empirical results have five limitations.

- **The authors tested their own methods.** This holds for almost all ablations in the lecture. MambaOut compares published models of others with a model of its own. nnU-Net Revisited tests a network of others in the framework nnU-Net, for which its authors also introduce new configurations (§5).
- **Most results are single values, and differences are often below one point.** Of the results used here, we found variation between repeated runs only for MHLA’s finished image generators (§9). nnU-Net Revisited, on medical scans only, reports the variation between folds, which is not the same (§5).
- **Several things change together.** Examples are decay and order in MILA, order and the form of the decay in VSSD, and direction and size in Vision-TTT.
- **Classification dominates.** Most step-by-step tests report ImageNet only, although some differences between mixers appeared only in dense tasks.
- **The models are small.** Most have 6 to 30 million parameters and are trained on ImageNet alone.

For volumes, the lecture rests on one study, which concerns medical scans only.

Statements without a numbered note are general knowledge or our own derivations. The path weights in §3, the extensions to volumes in §5, the bound by the rank of the mixing in §7, and the starting points in §10 are ours. The hybrids on text in §8 are included because the vision papers read here have no equivalent test.

**To remember.** Use the calculations to find candidates and the published ablations to order them. Decide by a test on your own task, with everything except the mixer held fixed and with more than one training run.

Table of evidence

The table lists each group of results with its source, the task, and the size of the models.

| Result                                                        | Source                                       | Data and task                                                              | Models                                                                                                                        |
|:--------------------------------------------------------------|:---------------------------------------------|:---------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------|
| One, two, and four directions, §2                             | VMamba, 2024                                 | ImageNet                                                                   | 30 million parameters                                                                                                         |
| Second direction, §2                                          | ViG, 2024                                    | ImageNet                                                                   | 6 million                                                                                                                     |
| Second direction, §2, and alternating layers, §3              | Vision Mamba, 2024                           | ImageNet, ADE20K                                                           | 7 million                                                                                                                     |
| Second direction with a delta rule, §2                        | Vision-TTT, 2026                             | ImageNet, COCO, ADE20K                                                     | 6 to 7 million                                                                                                                |
| Alternating corners, removal of the scan, stages, §3, §8, §10 | Mamba2D                                      | ImageNet, COCO, ADE20K                                                     | the small model M2D-N                                                                                                         |
| Decay against positional encodings, §4                        | MILA, 2024                                   | ImageNet                                                                   | 28 to 30 million                                                                                                              |
| Whole models without an order, §4                             | MILA, 2024                                   | COCO, ADE20K                                                               | 44 to 128 million, with the parts for the task                                                                                |
| One, two, and no order, §4                                    | VSSD, 2024                                   | ImageNet                                                                   | 15 million                                                                                                                    |
| Ordered steps against a single step, §4                       | Vision-TTT, 2026                             | ImageNet, COCO, ADE20K                                                     | 6 to 115 million                                                                                                              |
| Mamba layers switched on and off, §5                          | nnU-Net Revisited, 2024                      | segmentation of 3D medical scans, six data sets                            | one network, U-Mamba, in two forms                                                                                            |
| Rank and entropy, §6                                          | MHLA, 2026                                   | attention maps of trained models, kind of data not named in the parts read | head size up to 72                                                                                                            |
| Blocks, and share of softmax layers in video, §7 to §9        | MHLA, 2026                                   | ImageNet, image and video generation                                       | classification 6 and 22 million, image generation DiT-S/2 and DiT-XL/2 (sizes not given in the parts read), video 1.3 billion |
| Share of softmax layers, §8                                   | Mamba-2, 2024                                | text                                                                       | 350 million                                                                                                                   |
| Share of softmax layers, §8                                   | Kimi Linear, 2025                            | text                                                                       | 16 layers                                                                                                                     |
| Window against memory, §8                                     | Gated DeltaNet-2, 2026                       | synthetic retrieval in text, and retrieval from real documents             | 1.3 billion                                                                                                                   |
| Speed against DeiT, §10                                       | ViG and Vision Mamba, 2024, Vision-TTT, 2026 | images of 224 to 1280 pixels                                               | 6 to 7 million                                                                                                                |
| Model without a recurrence, §10                               | MambaOut, 2024                               | ImageNet, COCO, ADE20K                                                     | 27 million                                                                                                                    |
| VSSD against MambaOut in three sizes, §10                     | VSSD, 2024                                   | ImageNet                                                                   | 24 to 89 million                                                                                                              |

## Further reading

- Han et al., *Demystify Mamba in Vision* (2024), §4 and §5: Mamba and linear attention in one form, and the experiment that exchanges one part at a time (Han et al. 2024).
- Yu and Wang, *MambaOut* (2024), §3: a short argument about which vision tasks need a recurrence, with a test of it (Yu and Wang 2024).
- Liu et al., *VMamba* (2024), §4 and the appendix on scanning patterns: the most controlled comparison of directions in this lecture (Liu et al. 2024).
- *Mamba2D* (2024), §3 and §5: the recurrence on the grid and careful ablations on three tasks (Mamba2D).
- *MHLA* (2026), §3 and §4: rank, entropy, and the summaries for blocks (MHLA, 2026).
- Shi et al., *VSSD* (2024), §3: how a state-space layer loses its order step by step (Shi et al. 2024).

Papers read and notes

The lecture rests on thirteen papers. They are listed here with the sections that use them.

| Paper                                                         | Used for          |
|:--------------------------------------------------------------|:------------------|
| Vision Mamba (Zhu et al. 2024)                                | §2, §3, §10       |
| VMamba (Liu et al. 2024)                                      | §2, §9            |
| ViG (Liao et al. 2024)                                        | §2, §9, §10       |
| Vision-TTT (Kong et al. 2026)                                 | §2, §4, §10       |
| Mamba2D (Mamba2D)                                             | §3, §5, §8 to §10 |
| MILA (Han et al. 2024)                                        | §4, §9, §10       |
| VSSD (Shi et al. 2024)                                        | §4, §8, §10       |
| MHLA (MHLA, 2026)                                             | §5 to §9          |
| MambaOut (Yu and Wang 2024)                                   | §10               |
| Mamba-2 (Dao and Gu 2024)                                     | §8                |
| Kimi Linear (Kimi Team 2025)                                  | §8                |
| Gated DeltaNet-2 (Gated DeltaNet-2, 2026)                     | §8                |
| nnU-Net Revisited (Isensee et al. 2024), medical imaging only | §5                |

DeiT, the Swin Transformer, and the data sets are known to us through these papers. The papers name the causal layers of Mamba and Mamba-2 state-space layers. We treat them as linear attention with decay, as in Lecture 1 §7.

## References

- Dao and Gu 2024. Transformers are SSMs. https://arxiv.org/abs/2405.21060
- Gated DeltaNet-2, 2026. Gated DeltaNet-2. https://arxiv.org/abs/2605.22791
- Han et al. 2024. Demystify Mamba in Vision. https://arxiv.org/abs/2405.16605
- Isensee et al. 2024. nnU-Net Revisited: A Call for Rigorous Validation in 3D Medical Image Segmentation. https://arxiv.org/abs/2404.09556
- Kimi Team 2025. Kimi Linear. https://arxiv.org/abs/2510.26692
- Kong et al. 2026. Vision-TTT: Efficient and Expressive Visual Representation Learning with Test-Time Training. https://arxiv.org/abs/2603.00518
- Liao et al. 2024. ViG: Linear-complexity Visual Sequence Learning with Gated Linear Attention. https://arxiv.org/abs/2405.18425
- Liu et al. 2024. VMamba: Visual State Space Model. https://arxiv.org/abs/2401.10166
- Mamba2D. Mamba2D. https://arxiv.org/abs/2412.16146
- MHLA, 2026. MHLA. https://arxiv.org/abs/2601.07832
- Shi et al. 2024. VSSD: Vision Mamba with Non-Causal State Space Duality. https://arxiv.org/abs/2407.18559
- Yu and Wang 2024. MambaOut: Do We Really Need Mamba for Vision?. https://arxiv.org/abs/2405.07992
- Zhu et al. 2024. Vision Mamba: Efficient Visual Representation Learning with Bidirectional State Space Model. https://arxiv.org/abs/2401.09417
