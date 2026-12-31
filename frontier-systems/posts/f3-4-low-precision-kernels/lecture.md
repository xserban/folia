# Low-precision training

Source: https://xserban.github.io/folia/frontier-systems/posts/f3-4-low-precision-kernels/ · Version 0.30 (2026-12-30) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [NVIDIA et al. 2025b, Section 2 NVFP4 Format], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture asks how a language model is trained with its matrix products in 8 or 4 bits and how close it comes to the quality of a run in 16 bits. This lecture builds on 1.1 (operations and the 32-bit copy of the weights), 1.2 §2 (number formats), 1.3 §3 and §4 (fused kernels and how they are written), and 1.5 §3 (tests with a tolerance).*

## Introduction

By the stated peak rates, a matrix product in 8 bits runs two to four times as fast as one in 16 bits on most current accelerators, and one in 4 bits at least four times as fast (see Lecture 1.2 §2). Nearly all the arithmetic of a language model consists of such products. The difficulty lies in training: a run consists of a great many steps, each built from sums over thousands of rounded numbers, and an error that is harmless in one product can accumulate over a run of several weeks. This lecture asks how a model is trained with its products in 8 or 4 bits, and how close it comes to the quality of a run in 16 bits. The answer to the second question differs between the two. In 8 bits, models of up to 230B parameters came within 0.25% of the loss of complete runs in 16 bits. In 4 bits, the complete comparisons with the better of two formats, NVFP4, still show gaps of about 0.8 to 1.5%, and for the largest models no complete comparison exists (§3).

The rules of such a training form its *recipe*. They state which products use the narrow format, how values are scaled to fit it, how they are rounded and added, and which parts of the model keep more bits. Each rule answers one particular kind of error. Most rules serve to avoid errors that point in the same direction each time, since these accumulate, whereas random errors largely average out.

When the products become cheaper, the parts that stay in 16 bits take a larger share of the step, and attention, which also consists of matrix products, is one of them. Attention kernels are therefore treated here, both for their speed and for their own rounding errors.

**Running example.** The lecture follows one weight matrix of the 70B model of Lecture 1.1, with 8,192 × 8,192 weights, in one training step with 4,096 tokens on an H100. Its three products take 1.7 ms in 16 bits and 0.8 ms in 8 bits, if the products reach the peak rate. The effect of scales is shown on one row of 64 activations that contains a single large value. The recipes come from three teams that published their training runs: DeepSeek in 8 bits, NVIDIA and Thinking Machines in 4 bits.

> **Calculation.** Operations and time of the three products: One product: 2 × 4,096 × 8,192 × 8,192 = 0.55 trillion operations; All three: 1.65 trillion; H100 in 16 bits: 1.65 TFLOP ÷ 989 TFLOP/s = 1.7 ms; In 8 bits at twice the rate: 0.8 ms

**Outline.** The background explains the three products of a weight matrix and the difference between a random and a biased error. §1 shows how values are scaled to fit a narrow format, and §2 how the products are added. §3 combines these measures into recipes, compares them with training in 16 bits, and estimates the gain in time. §4 turns to the attention kernels, and §5 to the rounding errors inside them. §6 describes the checks before a large run. The formats themselves are described in Lecture 1.2 §2, and quantisation of a finished model for serving in Lecture 7.5.

**To remember.** Ask of every rounding in a recipe whether its error averages out over many values or accumulates.

## Background

**In short.** Each weight matrix takes part in three matrix products in a training step, and each sums over a different dimension. Rounding errors differ in size and in bias: a random error grows with the square root of the number of terms, a biased one in proportion to it.

Two ideas are used throughout the lecture.

### Three products for each weight matrix

Lecture 1.1 §1 shows that the backward pass of a weight matrix requires two products of the same size as the forward one. For a low-precision recipe one further property matters: the three products add their terms along different dimensions of the same matrices.

Let $X$ hold the activations of the tokens, one row for each, and let $W$ be the weight matrix. In the conventions of the literature the three products are called *Fprop*, *Dgrad*, and *Wgrad*.

| Product | Computes                                     | Each output is a sum over                | In the running example |
|:--------|:---------------------------------------------|:-----------------------------------------|-----------------------:|
| Fprop   | the output $Y = XW$                            | the input width, down a column of $W$ |            8,192 terms |
| Dgrad   | the gradient for the preceding layer, $\bar X = \bar Y W^{\top}$ | the output width, along a row of $W$  |            8,192 terms |
| Wgrad   | the gradient of the weights, $\bar W = X^{\top}\bar Y$          | the tokens of the batch                  |            4,096 terms |

$\bar Y$ is the gradient of the loss with respect to the output, which the backward pass receives from the next layer. The dimension along which a product sums is its *inner dimension*.

In the running example each product requires 0.55 trillion operations. Two of them sum over 8,192 terms and the third over 4,096.

> **Calculation.** Operations and time of the three products: One product: 2 × 4,096 × 8,192 × 8,192 = 0.55 trillion operations; All three: 1.65 trillion; H100 in 16 bits: 1.65 TFLOP ÷ 989 TFLOP/s = 1.7 ms; In 8 bits at twice the rate: 0.8 ms

**To remember.** One weight matrix takes part in three products, and each sums in a different direction.

### Size and bias of a rounding error

A narrow format cannot represent most real numbers, so each value is rounded to one of the numbers it can represent. Two methods are common. Round-to-nearest chooses the closest number, so its error is as small as possible. Stochastic rounding chooses one of the two neighbours at random, the nearer one with the higher probability, in such a way that the expected result equals the original value.

For a single value round-to-nearest is better. For a sum of many values it can be much worse. Suppose that the value 0.3 occurs 10,000 times and is rounded to whole numbers. Round-to-nearest turns every copy into 0, so the sum is 0 instead of 3,000. Stochastic rounding turns about 30% of the copies into 1 and the rest into 0, and the sum is 3,000 on average, with a typical deviation of about 46.

> **Calculation.** 10,000 copies of 0.3 rounded to whole numbers: Exact sum: 10,000 × 0.3 = 3,000; Nearest number: every copy becomes 0, so the sum is 0 and the error 3,000; At random: 1 with probability 0.3, variance of one copy 0.3 × 0.7 = 0.21, so the sum is 3,000 with a typical error of √(10,000 × 0.21) = 46

The two errors grow differently. Random errors of both signs partly cancel, and their sum grows only with the square root of the number of terms. Errors that share a sign, which together form a *bias*, add up in proportion to the number of terms. A bias therefore dominates in long sums, and a training run consists of long sums: a gradient sums the contributions of thousands of tokens, and the weights sum the updates of many steps.

**To remember.** A biased error grows with the number of terms, a random one with its square root. Avoid bias where many values are summed.

## 1. Scales for blocks of values

**In short.** A 4-bit format holds only the values 0, 0.5, 1, 1.5, 2, 3, 4, and 6 with a sign, so every group of values is divided by a scale before it is rounded. The largest value of the group sets the scale, and values far below it become zero. Small groups and precise scales reduce this loss, and a rotation that spreads large values makes it less systematic. Because the backward pass sums in the other direction, weights receive square blocks.

Lecture 1.2 §2 describes the narrow formats: FP8 has the variants E4M3, with more precision, and E5M2, with more range, and the 4-bit format E2M1 has eight magnitudes up to 6. A tensor in such a format is stored together with *scales*, numbers by which its values were divided so that they fit the range of the format. This section asks how large the group that shares one scale should be, in which format its scale is stored, and in which direction the group runs.

### One scale and one outlier

The scale of a group is chosen so that its largest magnitude, the *amax*, is mapped to the largest number of the format. Every other value of the group is then rounded to one of the numbers available below it. In E2M1 the smallest number above zero is 0.5, so any value that falls below a quarter of the scale is rounded to zero. Beside an outlier of 20 the scale is 20 ÷ 6, and every value smaller than about 0.83 disappears.

> **Calculation.** The smallest value that survives beside an outlier of 20: Scale: 20 ÷ 6 = 3.33; Smallest number above zero: 0.5 × 3.33 = 1.67; Values below half of it become zero: 0.83, or 20 ÷ 24

Activations of language models contain such outliers: a few channels hold values far larger than the rest. Lecture 3.1 §1 explains why the values grow during training. Figure 1 shows a row of 64 activations with typical values around 1 and one outlier of 20. With a single scale for the row, 35 of the 64 values are rounded to zero, and the typical error of the 63 ordinary values is 48% of their typical size. With one scale for every 16 values, the outlier affects only its own block, and 8 values are lost, 7 of them in that block.

**Figure 1.** One row of 64 activations stored in 4 bits, with one scale for the whole row (top) and with one scale for every 16 values (bottom). Hollow bars are values rounded to zero. The outlier at position 6 is cut off at the top of the panel. *Try:* make the outlier smaller and watch the lost values return, first in the top panel. *Simplified:* the values are drawn from a normal distribution with a fixed seed, and the scales are exact numbers, not rounded to a format.

The formats therefore attach scales to small blocks along the direction of the sum: MXFP4 one scale for every 32 values and NVFP4 one for every 16 [NVIDIA et al. 2025b, Section 2 NVFP4 Format]. A scale costs storage, so the block size is a compromise. With 8-bit scales, NVFP4 needs 4.5 bits per value and MXFP4 4.25.

> **Calculation.** Storage for each value: NVFP4: (16 × 4 bits + 8 bits for the scale) ÷ 16 = 4.5 bits; MXFP4: (32 × 4 + 8) ÷ 32 = 4.25 bits

**To remember.** The largest value of a block sets its scale. Keep the blocks small enough that one outlier spoils few values.

### The precision of the scale

The two 4-bit formats also differ in the format of the scale. MXFP4 stores it as a power of two, whereas NVFP4 stores it in E4M3, which has three bits for the mantissa, and adds a second scale for the whole tensor. A power of two cannot always map the amax onto 6. The scale is rounded up to the next power of two so that no value exceeds the range [NVIDIA et al. 2025b, B.4 Remarks on MXFP4 and NVFP4 scale factor], and a block whose largest value is slightly above 3 then uses only the numbers up to 3. The numbers of such a block are less precise than the format allows, by up to a factor of two.

> **Calculation.** A block whose largest value is 3.1: Exact scale: 3.1 ÷ 6 = 0.52; Next power of two above it: 1; 3.1 ÷ 1 = 3.1, which is rounded to 3. The numbers 4 and 6 are never used

The two scales of NVFP4 in a formula

An E4M3 scale has a limited range of its own, from about 0.002 to 448. NVFP4 therefore adds a second scale for the whole tensor, in 32 bits, which maps the values of the tensor into the range that the block scales can represent [NVIDIA et al. 2025b, Section 2 NVFP4 Format].

Let $a_T$ be the amax of the whole tensor and $a_b$ that of one block of 16 values. The tensor scale is chosen so that the largest block scale lands on the largest E4M3 number, $$
s_T = \frac{a_T}{6 \cdot 448}.
$$ The block scale, measured in units of $s_T$, is $a_b / (6\,s_T)$, rounded to E4M3. Each value $x$ of the block is stored as the E2M1 number nearest to $x / (s_b\, s_T)$, where $s_b$ is the rounded block scale. The matrix unit multiplies the 4-bit values of two blocks, adds the 16 products, and multiplies the result by both block scales. The tensor scales are applied once to the finished product. The block scales are expressed in units of the tensor scale before they are rounded to E4M3 [NVIDIA et al. 2025b, B.2 Local block-level scaling], so the rounding of a block scale has a relative error of at most one part in 16, except in blocks whose values are all extremely small.

**To remember.** A 32-bit scale for the tensor places the values, an 8-bit scale for each block adapts to its amax.

**To remember.** A power-of-two scale can leave almost half of the range unused. NVFP4 stores its block scales with three mantissa bits and adds one scale for the tensor.

### The direction of the blocks

A block scale can be taken out of a sum only if the block lies along that sum. The 16 products of one block share the scale of each factor, so the matrix unit adds them and multiplies once. In the backward pass, however, the same weight matrix is read in the other direction: Fprop sums down the columns of $W$ and Dgrad along its rows (Background). A block of 16 weights down one column is therefore crossed by the Dgrad sum, and each of its 8,192 terms has a scale of its own.

> **Calculation.** Scales met by one sum over 8,192 weights: Forward, along the blocks: 8,192 ÷ 16 = 512 scales; Backward, across the blocks: 8,192 scales, one for each weight; Square blocks of 16 × 16: 512 scales in both directions

There are two remedies, shown in Figure 2. The first stores the weights a second time, rounded in blocks along the rows. Its cost is that the two passes use two different 4-bit versions of the same weights, so that the backward pass no longer differentiates the function that the forward pass computed [NVIDIA et al. 2025b, Section 4.3 2D scaling]. The second uses square blocks of 16 × 16 weights, which lie along both sums. NVFP4 uses square blocks for the weights, whose scales are replicated for each row of 16 when passed to the matrix units [NVIDIA et al. 2025b, Section 4.3 2D scaling]. Activations and gradients keep blocks of 16 in one direction. Each of them enters two products with different directions of the sum and is rounded separately for each. The two versions of an activation then differ as well, but training is less sensitive to this than to differences between versions of the weights [NVIDIA et al. 2025b, Section 4.3 2D scaling].

**Figure 2.** A weight matrix with blocks along one direction (first) and with square blocks (second), drawn at 12 × 12 with blocks of 4 in place of 16. The forward sum runs down one column (teal), the backward sum along one row (ochre). *Try:* count the blocks that each line crosses. With blocks along the columns, the backward sum meets a new scale at every weight. *Simplified:* real blocks hold 16 or 32 values, and real matrices thousands of rows.

Square blocks have a price of their own. A square block shares one scale among 256 weights instead of 16, so an outlier spoils more of them. Teams disagree on which price is higher (§3).

**To remember.** A block scale must lie along the sum. Weights are summed in both directions, so they get square blocks or a second copy.

### Spreading an outlier

A third measure changes the values instead of the blocks. A *rotation* multiplies a block of values by an orthogonal matrix, so that each new value is a weighted sum of all old ones. After the rounding, the inverse rotation restores the old values, except for the rounding errors. The usual choice is the Hadamard transform, whose entries for 16 values are all $\pm 1/4$, often with the signs of whole rows or columns flipped at random, which keeps the matrix orthogonal. In the example, the outlier of 20 contributes 5, with one sign or the other, to each of the 16 new values.

It is tempting to conclude that small values now survive, because the largest value of the block has decreased. A simulation of the example shows that this is not what happens. The largest new value is nearly 7, since the ordinary values are added to the 5, and the rounding errors made on the new values are spread over all old ones by the inverse rotation. The typical error of an ordinary value even increases slightly, from 0.48 to 0.55. What changes is the kind of error. Without the rotation, every value below 0.83 becomes zero each time, which is a systematic loss. With it, a small value is sometimes too large and sometimes too small, but on average it is approximately retained. This is the exchange of a bias for a random error from the Background, and it is useful where many values are summed.

> **Calculation.** One outlier of 20 among 16 values: Share of the outlier in each new value: 20 ÷ √16 = 5; Our simulation of 20,000 blocks, with 15 ordinary values of typical size 1:; Largest new value: 6.8 on average; Typical error of an ordinary value: 0.48 without and 0.55 with the rotation; Part of the values between 0.2 and 0.8 that is retained on average: 0% without and 108% with the rotation

The simulation is simplified: it has one outlier, normally distributed ordinary values, and exact scales. With an outlier of 100 in place of 20, the small values are largely lost even with the rotation.

A rotation does not change the result of a product, because it can be applied to both factors and cancels inside the dot product [NVIDIA et al. 2025b, Appendix C Hadamard Transform Mechanics]. The NVFP4 recipe applies it only to Wgrad, whose sum runs over the tokens. For Fprop and Dgrad it showed no measurable benefit at smaller scales [NVIDIA et al. 2025b, Section 4.2 Random Hadamard Transforms], and in a 1.2B model it reduced the quality [NVIDIA et al. 2025b, E.4 Random Hadamard transforms, ‘E.4.1 GEMMs to apply RHT’]. The authors suppose that there the additional rounding error outweighs the benefit [NVIDIA et al. 2025b, E.4 Random Hadamard transforms, ‘E.4.1 GEMMs to apply RHT’], which agrees with the simulation.

Why the rotation cancels

Let $H$ be an orthogonal matrix, so that $HH^{\top} = I$. The product $XW$ equals $(XH)(H^{\top}W)$, because the two rotations meet inside the sum and multiply to the identity. A recipe therefore rounds $XH$ and $H^{\top}W$ to 4 bits and multiplies them as usual. The rounding errors are made on the rotated values, in which no outlier dominates a block. Since $H$ acts on the inner dimension, it must be applied in blocks along the sum, and the blocks of the rotation and of the scales should coincide. NVFP4 uses $16 \times 16$ matrices on blocks of 16. Transforming $m \times k$ values in blocks of $d$ requires $mkd$ multiply-adds [NVIDIA et al. 2025b, Appendix C Hadamard Transform Mechanics], which for $d = 16$ is about 0.2% of the operations of a product with 8,192 outputs per row. It needs an extra pass through memory, unless it is fused into the kernel that converts the values.

**To remember.** A rotation on the inner dimension cancels in the product and moves the rounding to values without a dominant outlier.

**To remember.** A rotation turns the systematic loss of small values beside an outlier into a mostly random error, unless the outlier is extreme, but does not reduce the error in blocks of 16 values. (Over thousands of values with one common scale it does, see Lecture 7.5 §4.) Whether this pays has to be measured for each of the three products.

## 2. The accumulator

**In short.** The matrix units add the products of a dot product in a register of limited width, the accumulator. On Hopper GPUs it keeps 13 bits after the leading one for FP8 inputs, so in a long sum small terms are lost. DeepSeek-V3 added partial sums of 128 products in 32 bits. Blackwell keeps 25 bits, and other chips differ again, so the name of an input format does not determine the result.

A second source of error lies in the addition of the products. A matrix unit multiplies the narrow inputs exactly and adds the products in a register called the *accumulator*. Its makers rarely document its width. This section explains how a narrow accumulator loses terms, how a kernel avoids the loss, and why the same format gives different sums on different chips.

### Small terms in a long sum

A floating-point number stores a fixed number of bits after its leading one. With 13 such bits, the neighbouring numbers near 16,384 are 2 apart, so adding 1 to 16,384 leaves 16,384. In a long sum the running total grows, and the terms that are added later are small beside it. Each is cut to the precision of the total, and in a sum of terms with one sign the cut parts are all lost in the same direction. The error is biased, in the sense of the Background, and grows with the length of the sum.

> **Calculation.** Adding 1 in a sum with 13 bits after the leading one: At 2¹⁴ = 16,384, neighbouring numbers are 2¹⁴ ÷ 2¹³ = 2 apart; 16,384 + 1 lies between 16,384 and 16,386. The extra bits are cut off, so the sum stays at 16,384; With 23 bits, as in FP32, this happens only at 2²⁴ = 16,777,216

On H800 GPUs, the accumulation of FP8 products keeps around 14 bits [DeepSeek-AI et al. 2024b, Section 3.3 FP8 Training, ‘Increasing Accumulation Precision’], DeepSeek reported, and a product of two random matrices with an inner dimension of 4,096 had a maximum relative error of nearly 2% [DeepSeek-AI et al. 2024b, Section 3.3 FP8 Training, ‘Increasing Accumulation Precision’]. A later model of the matrix units, built bit by bit from measurements, found the reason: Hopper aligns the products and the running sum to the largest exponent and truncates them to a fixed number of bits after the binary point [Xie et al. 2025b, IV-A Models by Elementary Operations, ‘Truncated FDPA (T-FDPA)’], with 13 for FP8 inputs and 25 for the others [Xie et al. 2025b, IV-C Instruction-to-Model Mapping, ‘IV-C 1 NVIDIA Tensor Core Instructions’]. Truncation always rounds towards zero, so its error is biased.

**To remember.** A sum that keeps few bits loses the terms that are small beside it, and the loss grows with the length of the sum.

### Partial sums in 32 bits

The remedy of DeepSeek-V3 keeps the sums in the accumulator short. After every 128 products, the partial result is copied to FP32 registers on the general-purpose cores [DeepSeek-AI et al. 2024b, Section 3.3 FP8 Training, ‘Increasing Accumulation Precision’], where it is multiplied by the block scales and added to the total. An inner dimension of 4,096 is thus split into 32 short sums, whose results are added in 32 bits. According to DeepSeek, moving these data between the units still limits the efficiency [DeepSeek-AI et al. 2024b, Section 3.5 Suggestions on Hardware Design, ‘Support for Tile- and Block-Wise Quantizatio…].

> **Calculation.** Length of the sums: 4,096 products ÷ 128 = 32 partial sums; 8,192 products ÷ 128 = 64 partial sums

Figure 3 shows the effect in a model of the accumulator. With 13 bits the error grows with the length of the sum, slowly when the terms have both signs and quickly when they have one sign, as when many tokens push a gradient in the same direction. With partial sums after every 128 products the error stays at the level of the first 128 terms, and with 25 bits it lies below 0.001% at every length shown.

**Figure 3.** Relative error of an FP8 matrix product against the number of products in each sum, for an accumulator with 13 bits after the binary point (magenta), the same with partial sums added in 32 bits after every 128 products (teal), and an accumulator with 25 bits (slate). *Try:* switch to terms of one sign and see the error of the 13-bit sum rise to over 10%, while the partial sums stay flat. *Simplified:* random inputs of 12 × 12 outputs, rounded to E4M3, a model of the truncation that is not exact to the bit, and errors measured against a sum in 64 bits.

Blackwell widens the accumulator: for FP8 inputs the sum keeps 25 bits [Xie et al. 2025b, IV-C Instruction-to-Model Mapping, ‘IV-C 1 NVIDIA Tensor Core Instructions’], and for MXFP4 or NVFP4 inputs 35 [Xie et al. 2025b, IV-C Instruction-to-Model Mapping, ‘IV-C 1 NVIDIA Tensor Core Instructions’]. On these chips the partial sums of DeepSeek are no longer needed for accuracy. DeepSeek itself had asked chip designers for a wider accumulator [DeepSeek-AI et al. 2024b, Section 3.5 Suggestions on Hardware Design, ‘Higher FP8 GEMM Accumulation Precision in Te…].

**To remember.** Keep the sums in a narrow accumulator short, and add their results in 32 bits.

### One format, different results

The width of the accumulator is part of the arithmetic, but it is not part of the name of the format. Two chips that both compute “FP8” may therefore give different results for the same inputs. One study ran the same 8B model in FP8 on two generations of NVIDIA GPUs, and the answers to benchmark questions changed in 1.6% (PIQA) to 5.2% (WinoGrande) of the cases, in both directions [Kim et al. 2026h, IV-B MMA Error to Inference Divergence]. When its emulation used the accumulation of the other chip, the results agreed bit for bit [Kim et al. 2026h, IV-C Cross-Architecture Correctness Validation]. The study concerns inference, not training, but it locates the difference in the accumulator.

Accelerators of other vendors differ as well (box below), so a recipe that works on one chip has to be tested again on another. Lecture 1.6 §3 discusses what this means for results on two platforms.

The accumulators of five generations of chips

| Chip                | Inputs       | Bits kept in the sum                                                                                                                      | Source      |
|:--------------------|:-------------|:------------------------------------------------------------------------------------------------------------------------------------------|:------------|
| Hopper (H100, H800) | FP8          | 13 after the binary point, truncated                                                                                                      | Xie et al.  |
| Hopper              | BF16, FP16   | 25                                                                                                                                        | Xie et al.  |
| Blackwell (B200)    | FP8          | 25                                                                                                                                        | Xie et al.  |
| Blackwell           | MXFP4, NVFP4 | 35                                                                                                                                        | Xie et al.  |
| CDNA3 (AMD)         | FP8          | 24 [Xie et al. 2025b, IV-C Instruction-to-Model Mapping, ‘IV-C 2 AMD Matrix Core Instructions’], even and odd products in separate groups | Xie et al.  |
| TPU v7              | FP8          | 9 significant bits, up to eight products at once                                                                                          | Wang et al. |
| Trainium3           | FP8          | 24 significant bits, two products at once                                                                                                 | Wang et al. |

According to a measurement of the matrix units of Google and AWS, a processing element of the TPU v7 adds up to eight FP8 “products to a running sum of only nine significant bits”, and one of Trainium3 adds two products to a sum of 24 bits [Wang et al. 2026q, Abstract].

The numbers were measured from outside, with inputs chosen to reveal each rounding, and they hold for the chips and modes that the studies tested. A count after the binary point and a count of significant bits differ by about one.

**To remember.** The width of the sum is a property of the chip and the mode, not of the format.

**To remember.** The name of an input format does not fix the result of a product. Check the accumulator of the chip.

## 3. Training recipes

**In short.** A recipe fixes four things: which products use the narrow format, how values are scaled, how they are rounded, and which parts keep more bits. In 8 bits, models of up to 230B parameters came within 0.25% of the loss of complete runs in 16 bits. In 4 bits, recipes add square blocks for weights, a rotation for Wgrad, stochastic rounding for gradients, and more bits for about 15% of the layers, and complete comparisons in the format NVFP4 still leave gaps of about 0.8 to 1.5%. The gain in time depends on the share of the step spent in the faster products.

A recipe combines the measures of §1 and §2 for a whole model. The reference for its quality is a complete run in 16 bits on the same data, which is expensive and therefore often missing.

### Four decisions of a recipe

| Decision         | Choices                                                               | Reason                                                  |
|:-----------------|:----------------------------------------------------------------------|:--------------------------------------------------------|
| Which products   | Fprop only, or all three products                                     | Fprop needs small errors, Dgrad and Wgrad unbiased ones |
| Which scales     | block size, direction, format of the scale, rotation                  | §1                                                      |
| Which rounding   | to nearest for weights and activations, at random for gradients       | Background                                              |
| Which exceptions | first and last layers, attention, normalisation, embeddings, the loss | parts with few operations or high sensitivity           |

The 32-bit copy of the weights and the optimiser stay outside the recipe, since they cost memory but few operations (see Lecture 1.1 §3).

**To remember.** Read a recipe by four questions: which products, which scales, which rounding, and which exceptions.

### 8 bits: DeepSeek-V3

DeepSeek-V3 was, by its own account, the first very large model trained with its matrix products in FP8 [DeepSeek-AI et al. 2024b, Section 1 Introduction], on 14.8 trillion tokens [DeepSeek-AI et al. 2024b, Section 1 Introduction]. All three products of a linear layer run in FP8 [DeepSeek-AI et al. 2024b, Section 3.3 FP8 Training, ‘3.3.1 Mixed Precision Framework’]. Its recipe answers each of the four questions.

*Scales.* Activations are scaled in tiles of 1 × 128, that is, per token and per 128 channels, and weights in blocks of 128 × 128 [DeepSeek-AI et al. 2024b, Section 3.3 FP8 Training, ‘Fine-Grained Quantization’], so the weights have square blocks for the reason of §1. With such small blocks, DeepSeek could use E4M3, the format with more precision, for all tensors [DeepSeek-AI et al. 2024b, Section 3.3 FP8 Training, ‘Mantissa over Exponents’], including the gradients, for which E5M2 with its wider range had been the usual choice.

*Sums.* The partial sums of §2 are moved to 32 bits after every 128 products.

*Exceptions.* The embedding, the output layer, the gating of the experts, the normalisation layers, and attention keep BF16 or FP32 [DeepSeek-AI et al. 2024b, Section 3.3 FP8 Training, ‘3.3.1 Mixed Precision Framework’].

The recipe was tested against BF16 on models of about 16B parameters with 1.33T tokens and about 230B with 0.9T tokens [DeepSeek-AI et al. 2024b, B.1 FP8 v.s. BF16 Training], and the relative loss error stayed below 0.25% [DeepSeek-AI et al. 2024b, Section 3.3 FP8 Training]. One variant failed: square blocks for the gradients of the activations led to divergence [DeepSeek-AI et al. 2024b, B.2 Discussion About Block-Wise Quantization] in a 16B model trained for about 300B tokens. DeepSeek suspects outliers that belong to single tokens [DeepSeek-AI et al. 2024b, B.2 Discussion About Block-Wise Quantization], which a square block shares with 127 other tokens. These comparisons concern the two test models. DeepSeek-V3 itself was not compared with a run in 16 bits, and no such comparison is named in the report of MiMo-V2-Flash, a later model trained in FP8 over 27T tokens [Xiaomi LLM-Core Team 2026 (MiMo-V2-Flash), Section 1 Introduction].

**To remember.** In 8 bits, fine scales, short sums, and a few sensitive parts in 16 or 32 bits kept the loss within 0.25% of BF16 in complete runs of up to 230B parameters.

### 4 bits: the recipe of NVIDIA

In 4 bits the measures that suffice in 8 bits are not enough. The recipe that NVIDIA published with its 4-bit format has four parts [NVIDIA et al. 2025b, Section 4 Training Methodology], each of which answers one error.

1.  *Square blocks of 16 × 16 for the weights* and blocks of 16 along the sum for activations and gradients, so that both passes use the same weights (§1).
2.  *A random Hadamard transform of size 16 on the inputs of Wgrad*, which spreads the large values of single tokens over the sum (§1).
3.  *Stochastic rounding for the gradients*, round-to-nearest for everything else. The gradients enter long sums over tokens, so a bias there accumulates. In the 12B model stochastic rounding of the gradients was essential for convergence [NVIDIA et al. 2025b, Section 4.4 Stochastic rounding]. In a 1.2B model, rounding the activations or the weights at random caused divergence [NVIDIA et al. 2025b, E.3 Stochastic rounding on tensors]: in the forward pass the single value counts, and random rounding increases its error.
4.  *About 15% of the linear layers in higher precision*, mostly at the end of the network. In the 12B model the first two and the last eight blocks stayed in BF16, 16% of the linear layers [NVIDIA et al. 2025b, A.1 12B hybrid Mamba-Transformer].

The test model is a 12B hybrid of recurrent and attention layers trained on 10T tokens [NVIDIA et al. 2025b, Section 3 Training with NVFP4], compared with the same model trained in FP8. The relative loss error stays below 1% for most of the run and widens to slightly above 1.5% while the learning rate decays [NVIDIA et al. 2025b, Section 3 Training with NVFP4]. Most of the remaining gap comes from the forward pass: switching only Fprop to higher precision for the last 18% of the run reduced the relative error from 1.5% to 0.5% [NVIDIA et al. 2025b, Appendix D Switching to Higher Precision]. The accuracies on downstream tasks remained largely unaffected [NVIDIA et al. 2025b, Section 3 Training with NVFP4], except for programming, where the 4-bit model was slightly worse [NVIDIA et al. 2025b, Section 3 Training with NVFP4].

**To remember.** Keep the error of each value small in the forward pass, avoid bias in the backward pass, and keep more bits where both are not sufficient.

### Very large runs

Three published models with more than 100 billion parameters have since been reported as trained with products in 4 bits.

| Model            | Parameters (active)                          | Tokens                                                   | What uses 4 bits                                                        | What keeps more                                                                                                                                                                                                   |
|:-----------------|:---------------------------------------------|:---------------------------------------------------------|:------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Nemotron 3 Super | 120B (12B) [NVIDIA et al. 2026a, Abstract]   | 25T [NVIDIA et al. 2026a, Section 2.2 NVFP4 Pretraining] | all three products of the linear layers                                 | the last 15% of the network [NVIDIA et al. 2026a, Table 3], the attention projections, and the embeddings, among others, in BF16, the output projection of the Mamba layers in FP8 [NVIDIA et al. 2026a, Table 3] |
| Nemotron 3 Ultra | 550B (55B) [NVIDIA et al. 2026b, Abstract]   | 20T [NVIDIA et al. 2026b, Abstract]                      | all three products [NVIDIA et al. 2026b, Section 2.2 NVFP4 Pretraining] | the last 15% of the network, the attention projections, and the embeddings, among others [NVIDIA et al. 2026b, Section 2.2 NVFP4 Pretraining]                                                                     |
| Inkling 2 Small  | 594B (17B) [Introducing Inkling 2 Small, ¶2] | about 12.6T                                              | the forward pass of the expert layers [End‑to‑End 4‑Bit Training, ¶9]   | the backward pass in FP8 [End‑to‑End 4‑Bit Training, ¶9] and the last 16.6% of the layers [End‑to‑End 4‑Bit Training, Recipe details]                                                                             |

In all three, about the last sixth of the network keeps more bits. They differ in the backward pass. NVIDIA computes all three products in 4 bits, whereas Thinking Machines keeps the backward pass in FP8 after its first attempts with all products in 4 bits raised the loss beyond what it was willing to accept [End‑to‑End 4‑Bit Training, Choosing a target for quantization].

**To remember.** Models with hundreds of billions of parameters have been trained with 4-bit products. This shows that such runs can be completed, and not that they equal a run in 16 bits.

### Distance from 16 bits

How much quality a recipe costs can be stated only if the same model was also trained in 16 bits from the start. The table collects the comparisons for the runs of this section. The gap is the difference in training loss, relative to the reference, and in one marked row that in validation loss.

| Model                                 | Compared with                        | Gap at the end                                                                                        |
|:--------------------------------------|:-------------------------------------|:------------------------------------------------------------------------------------------------------|
| *8 bits*                              |                                      |                                                                                                       |
| Test models of DeepSeek, 16B and 230B | complete runs in BF16                | below 0.25%                                                                                           |
| DeepSeek-V3                           | no comparison                        | unknown                                                                                               |
| *4 bits*                              |                                      |                                                                                                       |
| NVIDIA, 8B, NVFP4                     | complete run in BF16, 1T tokens      | about 1.5% [NVIDIA et al. 2025b, Section 5 NVFP4 and MXFP4]                                           |
| Mosaic recipe, 8B, NVFP4              | complete run in BF16, 1T tokens      | below 1.2% [Agrusa et al. 2026, Section 4.4 The Best Stacked Recipe]                                  |
| Mosaic recipe, 30B, NVFP4             | complete run in BF16, 1T tokens      | below 0.81% [Agrusa et al. 2026, Section 4.4 The Best Stacked Recipe]                                 |
| UFP4 recipe, 7.9B                     | run in BF16, length not stated       | about 1.8% [Zhao et al. 2026a, Section 5.3 Q2: Does UFP4 reduce the BF16-relative training loss gap?] |
| UFP4 recipe, 124B                     | run in BF16, length not stated       | about 1.4% [Zhao et al. 2026a, Section 5.3 Q2: Does UFP4 reduce the BF16-relative training loss gap?] |
| Nemotron 3 Ultra                      | three branches in BF16 of 74B tokens | below 0.4% [NVIDIA et al. 2026b, Section 2.2 NVFP4 Pretraining], full gap unknown                     |
| NVIDIA, 12B                           | complete run in FP8                  | slightly above 1.5% (validation loss)                                                                 |
| Nemotron 3 Super                      | one branch in FP8                    | FP8 lowered the loss, but did not improve the accuracy                                                |
| Inkling 2 Small                       | FP8, method not stated               | 2% more compute for the same loss                                                                     |

Mosaic (Agrusa et al. 2026) and UFP4 (Zhao et al. 2026a) are later 4-bit recipes by other teams (Research part below).

The complete comparisons lead to one conclusion: 4-bit training approached the loss of 16 bits, but did not reach it in any of these runs. In NVFP4 the gap was about 0.8 to 1.5% after 1T tokens, a twentieth of the length of the largest runs. The size of the gap can be judged from another experiment on the 8B model, in which a format with a gap of 2.5% needed 36% more tokens to reach the loss of NVFP4 [NVIDIA et al. 2025b, Section 5 NVFP4 and MXFP4]. One percentage point of loss there corresponded to about a third more training.

For the largest models no complete comparison exists, since it would double the cost. NVIDIA instead continued Ultra from checkpoints at 5T, 10T, and 16T tokens with all tensors in BF16 [NVIDIA et al. 2026b, Section 2.2 NVFP4 Pretraining], and uses these branches as a proxy [NVIDIA et al. 2026b, Section 2.2 NVFP4 Pretraining]. They start from weights that were trained in 4 bits, and in two of the three the gap was still increasing [NVIDIA et al. 2026b, Section 2.2 NVFP4 Pretraining], so the full gap may be larger.

**To remember.** Ask with which run a recipe was compared. In 8 bits complete comparisons left a gap below 0.25%, in NVFP4 gaps of about 0.8 to 1.5%, and for the largest models there is none.

### Gain in time

The faster products are only part of the step, which also contains attention in 16 bits, normalisation, communication, and the conversion of the values. If a share $p$ of the step’s time becomes $f$ times faster, the step becomes $1 / (1 - p + p/f)$ times faster. This is Amdahl’s law, and it is the main estimate of this section.

One measurement on a server with eight B200 GPUs trained Llama 3.1 8B in BF16, in FP8, and in NVFP4. The step became 1.38 and 1.69 times faster, against arithmetic ratios of 2 and 4 [Li et al. 2026n, I.2 Imported operational case study: training at scale]. The share $p$ was not measured. The following value is our inference, under the assumption that the whole gain in 8 bits is due to products that run exactly twice as fast: $p$ is then 55% of the step. With the same assumption, 4 bits would give 1.70, close to the measured 1.69, and infinitely fast products 2.2. The agreement makes the estimate plausible, but it does not prove it. The source names a second possible cause, the fraction of the peak that the 4-bit products reach [Li et al. 2026n, I.2 Imported operational case study: training at scale], and took the data from the reports of a deployment, not from its own experiments [Li et al. 2026n, I.2 Imported operational case study: training at scale].

> **Calculation.** Speed with 8 and with 4 bits: Share of the products in a 16-bit step, from the gain of 1.38 in 8 bits: (1 − 1 ÷ 1.38) ÷ (1 − 1 ÷ 2) = 55%; Predicted gain in 4 bits: 1 ÷ (0.45 + 0.55 ÷ 4) = 1.70; Upper bound with infinitely fast products: 1 ÷ 0.45 = 2.2

A gain measured against FP8: Inkling 2 Small

For Inkling 2 Small, only the total gain is known. Here the forward products of the experts run in 4 bits instead of 8, and the whole step became 8% faster in pretraining [End‑to‑End 4‑Bit Training, ¶10]. This gain is measured against FP8, and not against 16 bits as for the 8B model. No share of the products can be derived from it, because the recipe changed more than the products: after they became faster, the communication between the experts became the bottleneck [End‑to‑End 4‑Bit Training, Quantized communications] (see Lecture 4.4), and the exchanged data were compressed as well [End‑to‑End 4‑Bit Training, ¶9]. The recipe also costs about 2% in compute efficiency [End‑to‑End 4‑Bit Training, Recipe details], that is, a run in FP8 would reach the same loss with about 2% fewer operations. The two figures combined give a net gain of about 6%.

> **Calculation.** Gain after the loss of efficiency: 1.08 × 0.98 = 1.06

**To remember.** A total gain does not state which change produced it. Ask what else was changed, and what the reference was.

The time to convert

Before a product in 8 bits, each value of the activations must be read in BF16, scaled, rounded, and written in FP8 with its scale. If this is a separate kernel, it moves about 3 bytes per value. For the activations of the running example this is 101 MB, which takes 0.03 ms on an H100, 11% of the product it prepares. Fused with the operation that produces the activations, it costs about one byte per value, or 4%. In 4 bits nearly as many bytes are moved, while the product itself becomes faster, so the conversion takes a larger share. A rotation adds its own pass unless it is fused as well. DeepSeek therefore asked for conversion to FP8 to be combined with the transfers from memory in future chips [DeepSeek-AI et al. 2024b, Section 3.5 Suggestions on Hardware Design, ‘Support for Online Quantization’].

> **Calculation.** Time to convert the activations of the running example: 4,096 × 8,192 values × 3 bytes = 101 MB; 101 MB ÷ 3.35 TB/s = 0.03 ms; One product in 8 bits: 0.55 TFLOP ÷ 1,978 TFLOP/s = 0.28 ms, so the conversion adds 11%; With one extra byte in place of three: 4%

**To remember.** Convert values inside the kernel that produces them. As a separate kernel, the conversion adds about a tenth to the time of an 8-bit product.

Optimiser states and activations in 8 bits

The recipes above round only the inputs of the products. The optimiser states and the stored activations take memory, not time, and can be kept in fewer bits as well. DeepSeek-V3 keeps the two moments of AdamW in BF16 instead of FP32 [DeepSeek-AI et al. 2024b, Section 3.3 FP8 Training, ‘Low-Precision Optimizer States’]. COAT, which computes the linear layers in FP8 as well [Xi et al. 2024, Section 5.2 Mixed granularity FP8 precision flow], stores both the moments and the activations in FP8, with a function that widens the range of the moments before rounding, and reduces the memory of training by 1.54 times against BF16 [Xi et al. 2024, Abstract], while it speeds training by 1.43 times [Xi et al. 2024, Abstract], no less than a framework that uses FP8 only in the products [Xi et al. 2024, Abstract].

**To remember.** Fewer bits for stored states save memory. The gain in time comes from the products.

#### Square blocks or rows (research level)

The question of §1, how weights are read in the backward pass, is the most contested part of the recipes. NVIDIA uses square blocks. In its report, different weights in the two passes raised the loss of a 1.2B model, and square blocks did better [NVIDIA et al. 2025b, E.5 Consistent representations between tensors], and the 12B model confirmed the advantage of identical weights [NVIDIA et al. 2025b, Section 4.3 2D scaling]. Thinking Machines found instead scales over 16 × 16 tiles too coarse, hurting the loss beyond what it was willing to accept [End‑to‑End 4‑Bit Training, Block-scaled backward passes]. It keeps blocks of 16 in one direction and argues that the two versions of the weights need not be identical, only equal in expectation [End‑to‑End 4‑Bit Training, Re-quantization with stochastic rounding], which stochastic rounding provides. Its example assumes NVFP4 in the backward pass, although the recipe itself uses MXFP8 there. A value of 4.5 that lands in a block with scale 2 then becomes 2.25. It is rounded to 2 in three cases of four and to 3 in the fourth, so its expected value is 2 × (0.75 × 2 + 0.25 × 3) = 4.5 [End‑to‑End 4‑Bit Training, Re-quantization with stochastic rounding], whereas round-to-nearest would give 4 every time.

Two further studies take the side of rows. Quartet II points out that a square block leaves effectively one FP8 scale for 256 values of 4 bits in the forward pass [Panferov et al. 2026a, Section 4.1 A Representation-Requantization Trade-Off], and the Mosaic recipe replaces square blocks with rows that are re-quantised in the backward pass [Agrusa et al. 2026, Section 4.1 Ablation Studies on Recipe Modifications], which lowered the loss [Agrusa et al. 2026, Section 4.1 Ablation Studies on Recipe Modifications] of a 30B model in runs of 400B tokens [Agrusa et al. 2026, Figure 1]. In Nemotron 3 Super, 7% of the elements of the weight gradients were exactly zero at the end of pretraining [NVIDIA et al. 2026a, Section 2.2 NVFP4 Pretraining], and in a smaller model of the family the authors attributed such zeros primarily to square blocks that span channels of high and low magnitude [NVIDIA et al. 2026a, Section 2.2 NVFP4 Pretraining]. The same smaller model in BF16 reached a similar number of zeros, but only after ten times as many tokens [NVIDIA et al. 2026a, Section 2.2 NVFP4 Pretraining]. The evidence for each side comes from different models and lengths of training, so the question is open.

#### Other 4-bit formats and recipes (research level)

MXFP4 has larger blocks and power-of-two scales. In the 8B comparison above it was the format with the gap of 2.5%, against 1.5% for NVFP4. For Nemotron 3 Super, a switch of all tensors to FP8 shortly before the final decay of the learning rate improved the loss, but not the accuracy on downstream tasks [NVIDIA et al. 2026a, Section 2.2 NVFP4 Pretraining], so the model was trained in 4 bits to the end.

Several groups have proposed changes since. The Mosaic recipe stacks four changes, among them rotations for Dgrad and a rounding that is unbiased with a smaller error than stochastic rounding, and narrows the gap to BF16 by 0.36 percentage points [Agrusa et al. 2026, Section 4.1 Ablation Studies on Recipe Modifications] against NVIDIA’s recipe in a 30B mixture of experts, yet it diverges on an 8B model after 300B tokens when all layers use 4 bits [Agrusa et al. 2026, Section 4.2 Selective High-Precision Layers are Required]. Its authors conclude that at scale these recipes still need layers in higher precision [Agrusa et al. 2026, Section 5 Discussion]. UFP4 replaces the uneven grid of E2M1 by a uniform one, applies the rotation to all three products, and reduces the gap to BF16 in a 124B mixture of experts from 1.73% to 1.39% [Zhao et al. 2026a, Section 5.3 Q2: Does UFP4 reduce the BF16-relative training loss gap?]. A study on Huawei’s Ascend accelerators compared HiFloat4 with MXFP4 and NVFP4 under one recipe, then varied its measures of stabilisation, and found that a stabilisation recipe belongs to its format [Taghian et al. 2026, Section 1 Introduction]: stochastic rounding was necessary for MXFP4, harmful for HiFloat4, and not sufficient for NVFP4, which diverged without its scale for the tensor [Taghian et al. 2026, Figure 4]. Its 4-bit arithmetic was emulated, and its runs stopped at 50B tokens [Taghian et al. 2026, Section 6 Conclusion and Future Directions]. Most of this work uses NVIDIA’s chips. Only UFP4 was tested above 100 billion parameters, and the length of that run is not stated in the text read.

## 4. Attention kernels

**In short.** The recipes of DeepSeek and NVIDIA keep attention in 16 bits or more, so its share of the step grows when the other products become faster. Attention is computed in blocks with a running maximum and a correction of the partial sums. On a B200 the matrix units of one tile need as many cycles as the exponentials of the softmax, and in the backward pass the fast memory needs more. FlashAttention-4 overlaps the units, computes part of the exponentials with ordinary arithmetic, and omits corrections that the result does not need.

DeepSeek-V3 and the NVFP4 recipes keep attention in BF16 or FP32 (§3), including the two products of attention and the softmax [NVIDIA et al. 2025b, Section 4.1 Mixed precision]. They therefore do not become faster when the linear layers move to 8 or 4 bits. By Amdahl’s law their share of the step then grows. This is a conclusion from the formula of §3, and none of the sources measured it. How much it matters depends on the length of the sequences: at 4,096 tokens attention requires only 4 to 8% of the operations of the running example, but its operations per token grow in proportion to the length, and its share rises with them (see Lecture 1.1 §1). Lecture 3.2 explains attention itself, and Lecture 1.3 §3 the idea of computing it in blocks.

### Softmax in blocks

Attention computes, for each query, a weighted mean of the values $v_j$ with weights $e^{s_j} / \sum_k e^{s_k}$, where $s_j$ is the score of key $j$. A kernel that does not store the table of scores reads the keys in blocks. It cannot divide by the sum of all exponentials before it has seen all keys, so it keeps two running sums: $\ell$, the sum of the exponentials, and $o$, the sum of the exponentials times the values. The result is $o / \ell$ at the end.

The exponentials of large scores exceed the range of the format, so each is computed as $e^{s_j - m}$, with a shift $m$ that is the largest score seen so far. Any shift gives the same result, because it multiplies numerator and denominator by the same factor $e^{-m}$. When a new block contains a larger score $m'$, the sums computed with the old shift are multiplied by $e^{m - m'}$, which is the correction. With the running maximum and the running sum, softmax can be computed one block at a time [Dao et al. 2022, Section 3.1 An Efficient Attention Algorithm With Tiling and Recomputation]. For the scores 1 and 3 in the first block and 2 and 5 in the second, with the values 1, 2, 3, and 4, the correction multiplies the first sums by $e^{-2}$, and the result, 3.69, equals that of one pass over all four. Lecture 1.3 §3 divides the sums by $\ell$ after each block, so its correction has another form with the same result.

> **Calculation.** Softmax in two blocks, for the scores 1, 3 and 2, 5 with the values 1, 2, 3, 4: First block, shift 3: sum of weights 0.135 + 1 = 1.135, weighted values 0.135 × 1 + 1 × 2 = 2.135; New shift 5: both are multiplied by e⁻² = 0.135, which gives 0.154 and 0.289; Second block: weights 0.050 and 1, so the sums become 1.203 and 4.438; Result: 4.438 ÷ 1.203 = 3.69, the same as in one pass

The recurrence for one query

For block $j$ with scores $s$ and values $v$, let $m_j = \max(m_{j-1}, \max s)$. Then $$
\ell_j = e^{m_{j-1} - m_j}\, \ell_{j-1} + \textstyle\sum e^{s - m_j},
$$ $$
o_j = e^{m_{j-1} - m_j}\, o_{j-1} + \textstyle\sum e^{s - m_j}\, v .
$$ After the last block the output is $o / \ell$. The kernel stores $m$ and $\ell$ for each query, so that the backward pass can recompute the attention weights from the scores without the table. In the backward pass the gradient of each score is the attention weight times a difference: the change of the loss when that value receives more weight, minus the mean of these changes over the row, weighted by attention. This difference is where §5 begins.

**To remember.** Two running sums and a running maximum are all that a block of keys needs from the blocks before it.

**To remember.** Any shift of the scores is allowed, as long as all sums use the same one. A new maximum corrects the earlier sums by one factor.

### Exponentials as the bottleneck

A tile of attention combines 128 queries with 128 keys of head size 128 inside one compute unit. Three units of the compute unit work on it: the matrix units compute the two products, the fast on-chip memory supplies their operands, and a separate unit computes the exponentials. Each has a fixed rate per clock cycle, and the tile takes at least as long as the slowest of the three. FlashAttention-4 counts these cycles for the B200 (Zadouri et al. 2026). The matrix units perform 8,192 operations per cycle [Zadouri et al. 2026, Section 3.1 Attention forward pass, ‘3.1.1 Feeds and Speeds’], and the exponential unit 16 [Zadouri et al. 2026, Section 3.1 Attention forward pass, ‘3.1.1 Feeds and Speeds’]. The H100 has the same exponential unit, 16 operations per cycle in each of its 132 compute units [Shah et al. 2024, Section 3.1 Producer-Consumer asynchrony through warp-specialization and pingpong schedul…], but half the rate of the matrix units.

For one tile of the running example’s head size, the two products require 4 × 128 × 128 × 128 operations, and the softmax 128 × 128 exponentials. The matrix units of the H100 need 2,048 cycles and the exponentials 1,024. On the B200 the matrix units need 1,024, and the exponentials still 1,024.

> **Calculation.** Clock cycles of one tile: Two products: 2 × 2 × 128 × 128 × 128 = 8,388,608 operations; Matrix units of the H100: 8,388,608 ÷ 4,096 = 2,048 cycles; Matrix units of the B200: 8,388,608 ÷ 8,192 = 1,024 cycles; Exponentials on both: 128 × 128 = 16,384, and 16,384 ÷ 16 = 1,024 cycles

On the H100 the matrix units were the bound. The B200 doubles the rate of the matrix units, whereas the fast memory, the exponential unit, and the other arithmetic units grow more slowly or not at all [Zadouri et al. 2026, Section 1 Introduction], so on the B200 the three are nearly balanced in the forward pass, with 768 cycles for the fast memory and 1,024 for the other two [Zadouri et al. 2026, Section 3.1 Attention forward pass, ‘3.1.1 Feeds and Speeds’]. In the backward pass, which performs five products instead of two, the fast memory needs 3,328 cycles against 2,560 for the matrix units [Zadouri et al. 2026, Section 3.2 Attention backward pass, ‘3.2.1 Feeds and Speeds’]. Figure 4 compares the three units on three GPUs. The B300 doubles the exponential unit to 32 operations per cycle [Zadouri et al. 2026, Section 2.2 GPU Hardware Characteristics and Execution Model, ‘Shifting bottlenecks’], which halves the time of the exponentials.

**Figure 4.** Clock cycles that one tile of 128 queries, 128 keys, and head size 128 needs in each unit of one compute unit, in BF16. The longest bar of each GPU bounds the time of the tile. *Try:* switch to the backward pass, where the fast memory becomes the longest bar on the B200. *Simplified:* counts of FlashAttention-4 for an ideal schedule. The H100 and the backward pass of the B300 are computed with the same formulas, and the source gives no cycles of the fast memory for a tile on the H100.

**To remember.** Count the cycles of each unit for one tile. The slowest unit bounds the kernel, and which unit this is depends on the GPU and on the pass (forward or backward).

### Measures of FlashAttention-4

FlashAttention-4 combines three measures in the forward pass (Zadouri et al. 2026).

*Overlap.* Separate thread groups compute the products, the softmax, and the correction, so that the units work at the same time. The correction of the output is moved to its own thread group and out of the critical path [Zadouri et al. 2026, Section 3.1 Attention forward pass, ‘3.1.2 New pipeline to overlap matmul and softmax’].

*Exponentials on other units.* An exponential can also be computed with ordinary multiply-adds, through a polynomial of degree 3 that matches the hardware to within one BF16 unit in the last place on 99% of inputs [Zadouri et al. 2026, Section 3.1 Attention forward pass, ‘3.1.3 Emulation of the exponential function’]. It is used for 10–25% of the entries of each row [Zadouri et al. 2026, Section 3.1 Attention forward pass, ‘3.1.3 Emulation of the exponential function’]. With a quarter of the exponentials moved, the exponential unit needs 768 cycles, below the matrix units.

> **Calculation.** A quarter of the exponentials moved to other units: 0.75 × 1,024 = 768 cycles, below the 1,024 of the matrix units

*Fewer corrections.* The correction is needed only to keep the exponentials in range, and the result is exact with any shift. FlashAttention-4 therefore corrects only when the maximum of the exponents, in base 2, grows by more than 8, which is a factor of 256 [Zadouri et al. 2026, Section 3.1 Attention forward pass, ‘3.1.4 Skipping online softmax rescaling’], and otherwise keeps the old maximum [Zadouri et al. 2026, Section 3.1 Attention forward pass, ‘3.1.4 Skipping online softmax rescaling’].

The backward pass: a larger tile, and a deterministic mode

The backward pass is bounded by the fast memory (Figure 4). FlashAttention-4 therefore lets two compute units act as one larger tile [Zadouri et al. 2026, Section 3.2 Attention backward pass, ‘3.2.3 2-CTA backward pass: Reducing shared memory t…], each holding half of one operand, which reduces the cycles of the fast memory from 3,328 to 2,688 [Zadouri et al. 2026, Table 3].

The gradient of the queries is summed over many tiles by *atomic additions*, in which several compute units add to the same number in memory, one after the other but in no fixed order. The order varies from run to run, and with it the last bits of the result. A deterministic mode fixes the order with a lock [Zadouri et al. 2026, Section 3.2 Attention backward pass, ‘3.2.4 Deterministic backward pass’] and reaches up to 75% of the speed of the backward pass with one compute unit for each tile [Zadouri et al. 2026, Section 5.2 Backward pass]. Lecture 1.4 §6 explains when a run needs such a mode.

**To remember.** Identical results in every run require a fixed order of additions, which costs speed.

Measured speed of FlashAttention-4

On the B200, the forward pass of FlashAttention-4 is 1.1 to 1.3 times as fast as cuDNN 9.13 and 2.1 to 2.7 times as fast as Triton [Zadouri et al. 2026, Section 5.1 Forward pass]. The comparisons were made by the authors, at a head size of 128. They add that newer versions of cuDNN have adopted many of the techniques and are about as fast [Zadouri et al. 2026, Figure 4].

**To remember.** State the version of the library with every comparison of kernels. An advantage can disappear with the next version.

Attention in 8 bits

Attention can itself use FP8, with the same tools as the linear layers. FlashAttention-3 quantises queries, keys, and values in blocks of rows, each with one scale [Shah et al. 2024, Section 3.3 Low-precision with FP8], and rotates queries and keys before rounding. On test inputs with outliers in 0.1% of the entries, it was 2.6 times as accurate as FP8 with one scale per tensor [Shah et al. 2024, Section 4.3 Numerical Error Validation]. A faster product makes the exponentials an even tighter bound: in FP8 the rate of the products doubles and that of the exponential does not [Shah et al. 2024, Section 3.1 Producer-Consumer asynchrony through warp-specialization and pingpong schedul…]. None of the training recipes of §3 is reported to compute the products of attention in 8 bits.

**To remember.** Attention in 8 bits is possible with the tools of §1, but DeepSeek and NVIDIA keep it in 16 bits or more in their large runs.

#### A fixed shift (research level)

The shift need not be the running maximum at all. Any constant shift per row works [Stashuk et al. 2026, Section 3.1 Fixed-shift streaming softmax], as long as the exponentials stay in range, and with a fixed shift the correction disappears entirely. The price is that the kernel no longer adapts to the range of the scores [Stashuk et al. 2026, Section 3.1 Fixed-shift streaming softmax]. One implementation in Triton uses such a shift for attention without a mask. With a causal mask, the case of a language model, it takes the largest score in the first block of each row as the shift [Stashuk et al. 2026, Section 3.2 Guarded causal normalization] and checks the range after each tile, and if it fails, a second launch recomputes the tile with the usual correction [Stashuk et al. 2026, Section 3.2 Guarded causal normalization]. On a B200 the kernel, which contains several other changes, improved the geometric mean of the throughput by 7.3% over the cases of FlashAttention-4 [Stashuk et al. 2026, Abstract]. With a causal mask, the forward pass was 1.5% slower [Stashuk et al. 2026, Abstract] and the backward pass 8% faster [Stashuk et al. 2026, Abstract]. The fallback is needed because later scores can exceed the range of a shift chosen earlier, unless the model limits them (see Lecture 3.1 §2).

## 5. Rounding inside attention

**In short.** A fused attention kernel adds in a different order from a plain one, so its output differs in the last digits, which is no fault in itself. In FlashAttention-3, however, two roundings disturbed the gradients of the scores, whose sum over the keys must be zero. The remainder was multiplied by a large part that all keys share. Repairing the first rounding made a failing run stable, although its gradients were still wrong. Restoring the sum after the second made them accurate, for about 5% more time per step.

Attention stays in 16 bits, but its kernel still rounds the scores, the exponentials, and the gradients to BF16 at several points. This section asks whether these roundings can harm training, first through the output and then through the gradients.

### Differences in the output

A kernel that computes attention in blocks adds the same terms in a different order than one that builds the whole table of scores, and in floating point the order changes the result (see Lecture 1.5, Background). Two studies measured the difference and came to opposite results (box below). A difference in the output is therefore no evidence of an error. It becomes one only when it exceeds the tolerance derived for the operation, as described in Lecture 1.5 §3.

Two measurements of the output with opposite results

One study compared FlashAttention and plain attention against attention in 64 bits and found that FlashAttention deviates roughly ten times as much as plain attention in BF16, in an isolated forward pass [Golden et al. 2024, Abstract]. Over a training run, however, the effect on the weights was two to five times smaller than that of training in low precision [Golden et al. 2024, Abstract], in a model that generates images from text, with FP16 against FP32 as the comparison. The authors of FlashAttention-3 found the opposite for the output in FP16: the fused kernels had 1.7 times less error than a standard implementation, because they keep intermediate results in 32 bits [Shah et al. 2024, Section 4.3 Numerical Error Validation]. The two studies differ in the implementation, the inputs, and the measure of the error.

**To remember.** The error of a kernel depends on where it keeps 32 bits and on how the error is measured.

**To remember.** A different order of additions gives different digits. Judge it against a tolerance, not against zero.

### A gradient that was wrong

When FlashAttention-3 was used to pretrain a 450M transformer on 50B tokens, “training was healthy for 25B tokens, then the gradient norm grew a thousandfold” [Chen et al. 2026d, Abstract]. The loss ended 0.2 nats above that of an identical run with attention in 32 bits, although no value overflowed (Chen et al. 2026d). When the backward pass of the two most affected layers was recomputed in 32 bits, with every value of the forward pass unchanged, the excess gradient almost disappeared [Chen et al. 2026d, Section 1 Introduction]. The fault therefore lay in the backward pass of attention.

**Why the sum is zero.** For one query, let $p_j$ be the attention weight of key $j$, and $a_j$ the change of the loss when the value of this key receives more weight. The gradient of the score of key $j$ is $g_j = p_j (a_j - \mu)$, where $\mu = \sum_j p_j a_j$ is the weighted mean of the $a_j$. Since the weights add up to one, the entries of $g$ add up to $\mu - \mu = 0$. The same follows from the softmax itself, which does not change when a constant is added to all scores. The gradient of the query is the sum of the keys, each multiplied by its $g_j$ and by the scale of the scores. If all keys contain a common part, this part is multiplied by the sum of the $g_j$, and it cancels because the sum is zero.

**Two roundings.** FlashAttention-3 disturbs this sum in two places.

1.  *Before $g$ is formed.* The kernel does not recompute $\mu$ in the backward pass, but derives it from the output that the forward pass stored in BF16. This output was slightly inaccurate, because scaling the scores and subtracting their maximum were combined in one rounded operation [Chen et al. 2026d, Section 3.3 Channel one: the saved output]. An error in $\mu$ shifts all entries of $g$ in the same direction.
2.  *After $g$ is formed.* The kernel rounds $g$ to BF16 before multiplying it with the keys [Chen et al. 2026d, Section 1 Introduction]. Each entry is rounded separately, so the rounded entries need not add up to zero, even if the forward pass was exact.

In both cases a small sum $\rho$ remains, and the common part of the keys no longer cancels but enters the gradient of the query with the factor $\rho$. The authors call the error of the second rounding the *leak*, and this lecture uses the word for both. It grows with the distance of the keys from the origin relative to their spread [Chen et al. 2026d, Section 1 Introduction], which becomes large late in training.

**A calculation by hand** shows the second rounding alone (Chen et al. 2026d). Four keys share a first coordinate of 65,536, attention is uniform, and $g = (1 + 3/1024,\ -1,\ -3/1024,\ 0)$ [Chen et al. 2026d, Section 3.4 Channel two: the cast breaks the conservation law, ‘A four-key example’]. These entries add up to zero, so the first coordinate of the gradient of the query is exactly 0. BF16 keeps 7 bits after the leading one, and its next number above 1 is $1 + 8/1024$. The first entry is therefore rounded to 1, whereas the others are represented exactly. The sum is now $-3/1024$. Multiplied by 65,536 and by the scale of the scores, $1/8$ (one over the square root of the head size, 64), it gives a gradient of $-24$ instead of 0.

> **Calculation.** The wrong gradient in the example: Exact sum of the row: (1 + 3/1,024) − 1 − 3/1,024 + 0 = 0; Neighbours of 1 in BF16 are 1/128 apart, so 1 + 3/1,024 is rounded to 1; Sum after rounding: 1 − 1 − 3/1,024 = −3/1,024; Gradient: 1/8 × (−3/1,024) × 65,536 = −24

**What each repair achieves.** The first repair subtracts the maximum before the scaling, so that the stored output is accurate. With it, the thousandfold growth disappeared and training remained stable [Chen et al. 2026d, Section 1 Introduction]. It does not affect the second rounding, however, and the gradients of the queries were still wrong by more than their own size [Chen et al. 2026d, Section 1 Introduction]. The run was stable, but its loss ended 0.01 to 0.02 nats too high [Chen et al. 2026d, Figure 3].

The second repair, GProj, restores the sum of zero after the rounding [Chen et al. 2026d, Section 4 GProj]. It subtracts from the rounded entries a multiple of the attention weights, chosen so that the new sum is zero. In the example each weight is 1/4, so $-3/4096$ is subtracted from each of the four entries. Their sum is zero again, the common coordinate cancels, and the gradient is 0 as it should be. In training, the loss ended equal to that of attention in 32 bits [Chen et al. 2026d, Section 5.3 From-scratch training and cost]. The table shows the median error of the gradients for eight attention inputs, all taken from the two most affected layers of the failed run. On inputs from the runs with accurate gradients, every kernel showed only the ordinary rounding error of BF16 [Chen et al. 2026d, Section 5.1 Accuracy with an identical forward].

> **Calculation.** The sum restored by GProj: Subtracted from each entry: 1/4 × (−3/1,024) = −3/4,096; New sum: −3/1,024 + 4 × 3/4,096 = 0; First coordinate: 1/8 × 65,536 × 0 = 0; Second coordinate of the keys (0, 1, 2, 3): exactly −0.1257, after the repair −0.1252. The ordinary rounding error remains

| Backward pass                                     |                             Queries |   Keys | Values |
|:--------------------------------------------------|------------------------------------:|-------:|-------:|
| FlashAttention-3                                  |   773% [Chen et al. 2026d, Table 1] |  85.6% | 0.369% |
| first repair: accurate output of the forward pass |   219% [Chen et al. 2026d, Table 1] |  13.3% | 0.334% |
| both repairs: sum restored as well (GProj)        | 0.342% [Chen et al. 2026d, Table 1] | 0.371% | 0.334% |

Both repairs together add 4.73% to the step time [Chen et al. 2026d, Table 4], whereas fused attention in 32 bits adds 33.43% [Chen et al. 2026d, Table 4]. The evidence comes from BF16 FlashAttention-3 on Hopper, a head size of 64, and one 450M model [Chen et al. 2026d, Section 6 Limitations]. Whether larger models with limits on the scores (see Lecture 3.1 §2) are affected is not known. The run with only the first repair shows, however, what the authors conclude: “stable training, it turns out, is not evidence of correct gradients” [Chen et al. 2026d, Section 1 Introduction]. Lecture 1.5 §7 describes a second case of an attention kernel in BF16 that impaired training.

The error in a formula, and a remedy that is not sufficient

Write each key as $k_j = \mu_k + d_j$, where $\mu_k = \sum_j p_j k_j$ is the mean of the keys, weighted by attention. With the rounded entries $t_j$, the scale $\alpha$, and $\rho = \sum_j t_j$, the computed gradient is $$
\alpha \textstyle\sum_j t_j k_j = \alpha \sum_j t_j d_j + \alpha \rho\, \mu_k .
$$ The first term contains an ordinary rounding error, relative to the small differences $d_j$. The second is the leak. If nearly all attention falls on one key, the correct gradient is close to zero and $\mu_k$ is nearly that key, so even a small $\rho$ outweighs the correct part.

GProj replaces $t_j$ by $t_j - \lambda r_j$, where $r_j$ are the attention weights in BF16 and $\lambda = \rho / \sum_j r_j$. The new entries add up to zero, so the second term vanishes whatever the common part of the keys is.

An earlier remedy, key smoothing, subtracts the ordinary mean of the keys before the kernel. It reduces the common part, but leaves $\rho$ as it is, and with concentrated attention the ordinary mean differs strongly from $\mu_k$. In the same experiment it delayed the failure by about 3B tokens but did not prevent it [Chen et al. 2026d, Section 1 Introduction].

**To remember.** If a quantity must sum to zero, restore the sum after it has been rounded, before it is multiplied by large numbers.

**To remember.** A rounding error becomes large when it is multiplied by a large shared factor. A stable loss does not certify the gradients.

## 6. Checks before a large run

**In short.** A recipe or a kernel is checked in steps of rising cost: one operation against a reference, then its gradients on difficult inputs, then short runs, and finally branches of the large run in higher precision. Short runs find failures but cannot rank recipes, because rankings changed until well past 150B tokens. When the loss of a run moves away, one part at a time is raised to more bits, starting with the cheapest suspects.

Some failures in §3 and §5 were visible, such as a divergence, and others were not. Lecture 1.5 §3 describes how a new component is tested against a reference with a tolerance. This section adds what is particular to number formats and kernels: which inputs reveal their errors, and how long a test must run.

### From one operation to a long run

| Step                             | What is compared                                                                                         | Finds                                                 | Cost                                 |
|:---------------------------------|:---------------------------------------------------------------------------------------------------------|:------------------------------------------------------|:-------------------------------------|
| 1\. One operation                | the product or kernel against a reference in 32 or 64 bits, on random inputs and on inputs with outliers | wrong scales, a narrow accumulator, saturation        | seconds                              |
| 2\. Its gradients                | the backward pass against a reference, on inputs with large shared offsets and with sharp attention      | errors that cancel only in exact arithmetic, as in §5 | seconds                              |
| 3\. Short runs                   | loss against a run in 16 bits, a few billion tokens                                                      | divergence, gross errors of a recipe                  | GPU-days                             |
| 4\. Long runs of a smaller model | loss and evaluations over hundreds of billions of tokens                                                 | the ranking of recipes                                | hundreds of GPU-days for each recipe |
| 5\. Branches of the final run    | the run against copies switched to 16 bits at several checkpoints                                        | the remaining gap at full size                        | about 1% of the run                  |

The costs are our estimates of the order of magnitude. For the last step we count three branches of 74 billion tokens each. The first two steps need inputs that resemble the difficult cases of training, not only random numbers. Random inputs have no outliers, no keys far from the origin, and no rows in which attention falls on a single key. FlashAttention-3 measured its FP8 kernel on inputs with an outlier term added to 0.1% of the entries [Shah et al. 2024, Section 4.3 Numerical Error Validation], and the leak of §5 appears only when the keys share a large offset.

> **Calculation.** Length of the comparison: 3 × 74 billion = 222 billion tokens, or 1.1% of 20 trillion

The third step identifies large failures at low cost, but it does not decide between recipes. A comparison of 4-bit recipes over runs of up to 1T tokens found that the ranking of recipes did not stabilise until well past 150B tokens, and weaker recipes often appeared better at first [Agrusa et al. 2026, Section 5 Discussion]. In the authors’ judgement, short runs detect catastrophic instability but cannot decide whether a recipe preserves accuracy at scale [Agrusa et al. 2026, Section 5 Discussion]. Lecture 3.0 §6 discusses why results on small models are not proof for large ones.

**To remember.** Test a kernel and its gradients on difficult inputs, not only on random ones. Do not choose between recipes by short runs.

### From a symptom to its cause

When the loss of a large run moves away from what was expected, the first question is whether the precision is at fault at all. The usual test raises one part to more bits, from a recent checkpoint, and observes whether the symptom disappears (see Lecture 1.5 §7).

| Symptom                                    | First suspects                                             | Test                                           |
|:-------------------------------------------|:-----------------------------------------------------------|:-----------------------------------------------|
| The gap to 16 bits grows slowly            | the forward pass, the last layers                          | switch Fprop or the last layers to more bits   |
| A loss spike or divergence                 | gradients rounded without randomness, sums kept in 16 bits | raise the rounding or the sum of one part      |
| A growing gradient norm with a stable loss | the backward pass of a kernel                              | recompute one layer’s backward pass in 32 bits |
| Many gradients exactly zero                | blocks that are too large, scales that are too coarse      | compare with smaller blocks on one layer       |

The run of Nemotron 3 Ultra, which diverged twice (see Lecture 3.1 §5), shows both possible results of such a test (NVIDIA et al. 2026b). The first divergence, after about 8T tokens, was attributed to the accumulation of the gradients of the output layer, which had been reduced from FP32 to BF16 [NVIDIA et al. 2026b, Section 2.7 Model Stability, ‘Divergence 1: Local Gradient Accumulation Precision for Out…]. The small contributions of the extra prediction heads were lost in that sum, an instance of §2 outside the matrix units, and with FP32 the run was stable again. After the second, at about 16T tokens, a branch with all tensors in BF16 diverged as well [NVIDIA et al. 2026b, Figure 3]. The 4-bit products were therefore probably not its cause, and none was found [NVIDIA et al. 2026b, Section 2.7 Model Stability, ‘Divergence 2: Undetermined’]. In the attention of §5, recomputing two layers in 32 bits located the error.

**To remember.** Raise one part at a time to more bits, starting with the cheapest suspects, and include sums that lie outside the products.

Checking that a rewritten kernel computes the same function

Tests compare outputs on some inputs. A system that generates or rewrites kernels automatically needs a stronger check, because it may produce thousands of candidates. Mirage, which searches for fused kernels, compares each candidate with the original program on random inputs in modular arithmetic instead of floating point. This avoids floating-point error and bounds the probability of accepting a wrong program [Wu et al. 2024a, Section 5 Probabilistic Equivalence Verifier]. The implementation uses the moduli 227 and 113, the largest whose product fits in 16-bit integers [Wu et al. 2024a, Section 7 Implementation], and two fields instead of one, because of the exponentials [Wu et al. 2024a, Section 5.1 Theoretical Foundations]. Repeated with large moduli, such a check shows, with a probability of error that can be made arbitrarily small, that two programs compute the same function in exact arithmetic. During its search, Mirage runs it only once [Wu et al. 2024a, Section 7 Implementation], without this guarantee, and the check does not cover operators such as ReLU [Wu et al. 2024a, Section 7 Implementation, ‘Equivalence verification for non- Lax programs’]. It says nothing about their rounding, which is why a kernel that passes still needs the tests of steps 1 and 2.

**To remember.** An equivalence check tests the algebra of a kernel, a comparison with a tolerance tests its rounding. A new kernel needs both.

## 7. Summary

**In short.** Training in 8 or 4 bits requires a measure against each source of error: scales for small blocks along the sum, short sums in 32 bits, stochastic rounding of gradients, and higher precision for the sensitive parts. Attention stays in 16 bits or more in the recipes of DeepSeek and NVIDIA and needs kernels that keep its units busy and its gradients correct. In 8 bits the loss came within 0.25% of 16 bits, in the 4-bit format NVFP4 complete comparisons leave gaps of about 0.8 to 1.5%.

The answer to the question of the lecture consists of measures against separate errors.

1.  **Scales.** The largest value of a block sets its scale, so blocks are small: 128 values in DeepSeek’s FP8, 16 in NVFP4. A rotation makes the error beside an outlier more random, but not smaller (§1).
2.  **Direction.** A block scale must lie along the sum, and the backward pass sums the weights in the other direction. Weights get square blocks or a second copy, and teams disagree on which is better (§1, §3).
3.  **Sums.** A narrow accumulator loses small terms. Partial sums in 32 bits repair this on Hopper, and chips differ in how they add (§2).
4.  **Rounding.** The forward pass needs a small error, the backward pass an unbiased one, so gradients are rounded at random (Background, §3).
5.  **Exceptions.** Attention, embeddings, and about the last sixth of the network keep more bits in all three large runs in 4 bits (§3).
6.  **Quality.** In 8 bits, two test models came within 0.25% of the loss of complete runs in BF16, whereas DeepSeek-V3 itself was not compared. In NVFP4, complete comparisons left gaps of about 0.8 to 1.5%, and for the three large published models there is none (§3).
7.  **Gain.** It depends on the share of the step in the faster products. An 8B model became 1.38 times faster in 8 bits and 1.69 times in 4 bits, compared with 16 bits (§3).
8.  **Attention.** It stays in 16 bits or more in the recipes of DeepSeek and NVIDIA, and on a B200 its exponentials and fast memory limit it as much as the matrix units (§4).
9.  **Correctness.** Two roundings in an attention kernel made gradients wrong, and repairing one of them removed only the visible part of the failure (§5). Kernels need tests of their gradients on difficult inputs, and recipes need long runs (§6).

**To remember.** For every rounding, ask whether its error averages out or accumulates, and test the answer on the inputs and run lengths where it would show.

## 8. Open questions

**In short.** Whether 4 bits match 16 bits over a whole large run, which form of blocks is best, how much the accumulator matters for training, and why the last layers are sensitive.

- **The full comparison.** In the texts read, no run of several hundred billion parameters in 4 bits has been compared with a complete run in 16 bits. A comparison with 124B parameters exists for one proposed format.
- **Square blocks or rows.** NVIDIA and Thinking Machines decided differently, on different models. Comparisons on one model disagree as well: square blocks were better in NVIDIA’s models of 1.2B and 12B parameters, and re-quantised rows in the 30B model of the Mosaic study (§3). A comparison at the size and length of the published large runs is missing.
- **The accumulator in training.** The measured widths differ widely between chips (§2), but the texts read here name an effect on training only for Hopper. How many bits a sum needs for 4-bit inputs is not established.
- **The last layers.** All three large runs in 4 bits keep about the last sixth of the network in more bits, and Mosaic’s authors suspect a failure of representation that their measures cannot address [Agrusa et al. 2026, Section 5 Discussion]. Why the last layers are sensitive is not explained in these texts.

**To remember.** The comparison over a whole run is missing where it matters most: none of the three large published models was compared with a second model trained in 16 bits from the start.

## 9. Check yourself

**Explain**

1.  Why does an outlier of 20 in a block of 4-bit values make the small values of the same block disappear, but not those of the neighbouring blocks?
2.  Why are the gradients rounded at random in the 4-bit recipes, but the activations and weights of the forward pass to the nearest number?

**Estimate**

3.  In a training step in 16 bits, the linear layers take 60% of the time. Estimate the gain of the whole step if they run twice as fast in 8 bits, and four times as fast in 4 bits. How much does the step to 4 bits add beyond 8 bits?
4.  A model uses a head size of 64 in place of 128. Count the operations of the two products and the exponentials for a tile of 128 queries and 128 keys, and then the cycles of both units on a B200 and on a B300. Which unit is the bound on each?

**Diagnose**

5.  A new attention kernel passes all tests of its forward output against a reference. After 30B tokens of a run, the gradient norm of two layers rises steadily, while the loss looks normal. What do you suspect, and which test do you run?
6.  A run in FP8 on an older GPU generation shows a loss gap to BF16 that grows with the width of the model. The scales are fine-grained. Which part of the arithmetic do you check?

**Decide**

7.  A team has to choose between square blocks and rows for the weights of a 4-bit recipe. It has results from runs of 50B tokens on a 1B model. What do you advise?
8.  A mixture of experts is trained in FP8. Its step spends half of the time in the matrix products, equally divided between Fprop, Dgrad, and Wgrad, and a third in communication. On the GPUs used, products in 4 bits are three times as fast. Should all three products move to 4 bits, or only the forward pass?

Answers

1.  The outlier sets the scale of its own block: values below 20 ÷ 24 ≈ 0.83 are rounded to zero. Each neighbouring block has its own scale, set by its own amax (§1).
2.  The forward pass needs each value as exact as possible, and round-to-nearest has the smallest error. The gradients enter long sums over tokens and steps, where a bias accumulates and a random error largely cancels (Background, §3).
3.  With $p = 0.6$, 8 bits give 1 ÷ (0.4 + 0.3) = 1.43 and 4 bits 1 ÷ (0.4 + 0.15) = 1.82, so 4 bits add 27% beyond 8 bits. The other 40% of the step bounds the gain at 2.5 (§3). [Calculation: Exercise 3: 8 bits: 1 ÷ (0.4 + 0.6 ÷ 2) = 1.43; 4 bits: 1 ÷ (0.4 + 0.6 ÷ 4) = 1.82; Difference: 1.82 ÷ 1.43 = 1.27]
4.  The two products need 4 × 128 × 128 × 64 operations, half as many as before, which take 512 cycles on both GPUs. The number of exponentials does not depend on the head size. They take 1,024 cycles on the B200, where they are the bound, and 512 on the B300, where the two units are balanced (§4). [Calculation: Exercise 4: Matrix units: 4 × 128 × 128 × 64 ÷ 8,192 = 512 cycles; Exponentials, B200: 128 × 128 ÷ 16 = 1,024 cycles; Exponentials, B300: 128 × 128 ÷ 32 = 512 cycles]
5.  An error in the backward pass of the kernel, such as a sum of score gradients that is not zero (§5), possibly in layers with large keys. Recompute the backward pass of the two layers in 32 bits from the same checkpoint, with identical forward values, and compare the gradients. Then test the kernel’s gradients on inputs with keys far from the origin (§5, §6).
6.  The accumulator. On Hopper, FP8 products are summed with 13 bits after the binary point, and wider models have longer sums. Check whether the kernel moves partial sums to 32 bits, and test one product against a reference at the model’s inner dimension (§2).
7.  Results of 50B tokens on a 1B model cannot rank recipes: rankings changed until well past 150B tokens. Advise a longer comparison on one model, or a choice by the evidence of runs of the target size, and branches in higher precision during the final run (§3, §6).
8.  Estimate both gains first. With all three products, the step becomes at most 1.5 times faster, and with the forward pass alone, whose share is one sixth, at most 1.13 times. [Calculation: Exercise 8: All three: 1 ÷ (0.5 + 0.5 ÷ 3) = 1.50; Forward pass only, share 0.5 ÷ 3 = 1/6: 1 ÷ (5/6 + 1/6 ÷ 3) = 1.125] The larger gain has a larger risk. Dgrad and Wgrad are sensitive to bias, and of the teams in §3 one used 4 bits for them in two large runs, whereas another decided against it after its first attempts. The forward pass alone is the more cautious choice. All three products are worth a comparison with FP8 that is long enough to rank recipes. Since a third of the step is communication, it should be examined as well (§3, §6).

## 10. Limits of the evidence

**In short.** Most results come from the teams that built the recipes and the chips, from a few runs each, and nearly all from NVIDIA’s GPUs. None of the three large published models in 4 bits was compared with a complete run in 16 bits. The gains in time come from single setups.

Two limitations matter most for the conclusions. Small models (§6) and the dominance of NVIDIA’s chips are further ones: the study on Huawei’s accelerators emulated its arithmetic [Taghian et al. 2026, Section 5 Experimental Analysis].

- **Few runs, mostly by the authors of the recipes.** The large runs are reported by NVIDIA and Thinking Machines about their own recipes, without repeated runs. Only Nemotron 3 Ultra was compared with 16 bits, through branches from 4-bit checkpoints. The other two were compared with FP8 (§3).
- **Single measurements of speed.** The gains of 1.38 and 1.69 times come from one model on one server, and the gain of 8% from one company’s large run, where it includes faster communication. The share of 55% is our inference from the first of these numbers. The cycle counts of §4 are for an ideal schedule.

**To remember.** The results come from few runs, mostly on NVIDIA’s GPUs and by the authors of the recipes. Read them as evidence that a recipe can work, not as proof that it always does.

Table of evidence

| Result                                                                                       | Source                  | Kind of source             | Year       |
|:---------------------------------------------------------------------------------------------|:------------------------|:---------------------------|:-----------|
| Block scales, square blocks, rotation, stochastic rounding, the 12B run, MXFP4 against NVFP4 | NVIDIA, NVFP4 report    | technical report           | 2025       |
| Recipe in FP8, partial sums, the 14-bit accumulator                                          | DeepSeek-V3             | technical report           | 2024       |
| Widths of the accumulators                                                                   | Xie et al., Wang et al. | papers with measurements   | 2025, 2026 |
| Changed answers on two GPU generations                                                       | Kim et al.              | paper                      | 2026       |
| Nemotron 3 Super and Ultra, branches, divergence                                             | NVIDIA                  | technical reports          | 2026       |
| Inkling 2 Small, gain of 8%, rows for the weights                                            | Thinking Machines       | company post               | 2026       |
| Gains of 1.38 and 1.69 times                                                                 | Li et al.               | paper, one measurement     | 2026       |
| Rankings before 150B tokens, Mosaic                                                          | Agrusa et al.           | paper                      | 2026       |
| Square blocks and 256 values, Quartet II                                                     | Panferov et al.         | paper                      | 2026       |
| Recipes belong to formats                                                                    | Taghian et al.          | paper, emulated arithmetic | 2026       |
| Cycle counts and measures of FlashAttention-4                                                | Zadouri et al.          | paper                      | 2026       |
| Deviation of FlashAttention’s output                                                         | Golden et al.           | paper                      | 2024       |
| Two roundings in FlashAttention-3 and their repairs                                          | Chen et al.             | paper, one model of 450M   | 2026       |
| Equivalence in finite fields                                                                 | Wu et al., Mirage       | paper                      | 2024       |

## Further reading

- NVIDIA, *Pretraining Large Language Models with NVFP4* (2025): the 4-bit recipe with its ablations and the appendix on scales (NVIDIA et al. 2025b).
- DeepSeek-AI, *DeepSeek-V3 Technical Report* (2024), §3.3 and appendix B: the FP8 recipe and its tests (DeepSeek-AI et al. 2024b).
- Thinking Machines, *End-to-End 4-Bit Training* (2026): a large run with a different choice for the backward pass, with worked examples (End‑to‑End 4‑Bit Training).
- Zadouri et al., *FlashAttention-4* (2026), §3: cycle counts and the measures against each bottleneck (Zadouri et al. 2026).
- Chen et al., *Broken Symmetry in BF16 Attention* (2026): how roundings inside an attention kernel spoiled a run (Chen et al. 2026d).
- Agrusa et al., *What Matters for NVFP4 Training?* (2026): why short runs cannot rank recipes (Agrusa et al. 2026).

## References

- Agrusa et al. 2026. What Matters for NVFP4 Training? A Comparative Study of Low-Precision Pretraining Recipes. https://arxiv.org/abs/2610.24343
- Chen et al. 2026d. Broken Symmetry in BF16 Attention: Why FlashAttention Gradients Blow Up Late in Training. https://arxiv.org/abs/2609.34272
- Dao et al. 2022. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. https://arxiv.org/abs/2205.14135
- DeepSeek-AI et al. 2024b. DeepSeek-V3 Technical Report. https://arxiv.org/abs/2412.19437
- End‑to‑End 4‑Bit Training. End‑to‑End 4‑Bit Training. https://thinkingmachines.ai/blog/end-to-end-4-bit-training/
- Golden et al. 2024. Is Flash Attention Stable?. https://arxiv.org/abs/2405.02803
- Introducing Inkling 2 Small. Introducing Inkling 2 Small. https://thinkingmachines.ai/news/inkling-2-small/
- Kim et al. 2026h. Not All Dot Products Are Equal: The Hidden MMA Arithmetic Design Space Drives Cross-Architecture LLM Inference Gaps. https://arxiv.org/abs/2612.26952
- Li et al. 2026n. Dissecting NVIDIA Blackwell: Tensor Memory And The Limits Of Isolated Kernel Benchmarks. https://arxiv.org/abs/2612.19167
- NVIDIA et al. 2025b. Pretraining Large Language Models with NVFP4. https://arxiv.org/abs/2509.25149
- NVIDIA et al. 2026a. Nemotron 3 Super: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning. https://arxiv.org/abs/2604.12374
- NVIDIA et al. 2026b. Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning. https://arxiv.org/abs/2606.15007
- Panferov et al. 2026a. Quartet II: Accurate LLM Pre-Training in NVFP4 by Improved Unbiased Gradient Estimation. https://arxiv.org/abs/2601.22813
- Shah et al. 2024. FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision. https://arxiv.org/abs/2407.08608
- Stashuk et al. 2026. Efficient FlashAttention on Blackwell via Fixed-Shift Softmax and Persistent Scheduling. https://arxiv.org/abs/2610.02229
- Taghian et al. 2026. HiFloat4 Format for Language Model Pre-training on Ascend NPUs. https://arxiv.org/abs/2604.08826
- Wang et al. 2026q. Bit-Level Characterization of Matrix Arithmetic in Google TPUs and AWS Trainium3. https://arxiv.org/abs/2612.33741
- Wu et al. 2024a. Mirage: A Multi-Level Superoptimizer for Tensor Programs. https://arxiv.org/abs/2405.05751
- Xi et al. 2024. COAT: Compressing Optimizer states and Activation for Memory-Efficient FP8 Training. https://arxiv.org/abs/2410.19313
- Xiaomi LLM-Core Team 2026 (MiMo-V2-Flash). MiMo-V2-Flash Technical Report. https://arxiv.org/abs/2601.02780
- Xie et al. 2025b. Bit-Accurate Modeling of GPU Matrix Multiply-Accumulate Units: Demystifying Numerical Discrepancy and Accuracy. https://arxiv.org/abs/2511.10909
- Zadouri et al. 2026. FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling. https://arxiv.org/abs/2603.05451
- Zhao et al. 2026a. Rethinking Shrinkage Bias in LLM FP4 Pretraining: Geometric Origin, Systemic Impact, and UFP4 Recipe. https://arxiv.org/abs/2606.20381
