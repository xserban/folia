# Quantisation for inference

Source: https://xserban.github.io/folia/frontier-systems/posts/f7-5-inference-quantization/ · Version 0.21 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Xiao et al. 2022, Section 3 Review of Quantization Difficulty], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains what is gained and lost when a finished model is served with 8 or 4 bits for each number, and how the loss can be reduced and measured. This lecture builds on 1.2, which introduces the number formats, and on 7.1, which estimates the time of a step. Lecture 7.2 treats the cache in fewer bits, and 3.4 training in few bits.*

## Introduction

A model with 70 billion parameters occupies 140 GB when each parameter is stored in 16 bits. In 8 bits it occupies 70 GB, and in 4 bits about 36 GB. Each step of an answer reads all of these bytes, so a smaller model can answer faster, or on fewer accelerators. For this reason many large models are now served in 8 or 4 bits, although most of them were trained in 16.

The saving has a price. A 4-bit number distinguishes at most 16 values, and nearly every parameter has to be changed to fit one of them. If this is done without further measures, a model can lose most of its ability to solve difficult problems, while a simple test shows only a moderate loss. *Quantisation for inference* therefore consists of three tasks: reducing the bits, repairing the damage, and measuring what remains of it.

Lecture 7.1 estimated the time of a step, and Lecture 1.2 §2 introduced the number formats. Training in few bits is the subject of Lecture 3.4, and the cache in few bits that of Lecture 7.2. This lecture treats the finished model: its weights, and the activations that they multiply.

**Running example.** The model is the dense one of the previous lectures, with 70 billion parameters, 80 layers, and a width of 8,192. A replica now has eight H100s. Each request has a prompt of 3,840 tokens and an answer of 512, and we count 1.34 GB of cache for it. In addition, we follow one row of four weights and one of four activations through all steps of rounding and repair. These numbers are invented and chosen so that the effects are clearly visible.

**Outline.** §1 calculates how much time and memory fewer bits save, for one user and for a full batch. §2 rounds the example row to four bits and shows why one large value spoils the others. §3 repairs the row by scaling and by careful rounding, and §4 by a rotation. §5 turns to real hardware, where a smaller weight is faster only if a kernel can use it. §6 examines how the quality of a quantised model is measured, and what an average hides. §7 brings gain and loss together in a choice of format.

**To remember.** Fewer bits save memory and time, and they change nearly every number in the model. Both the saving and the damage depend on how the model is used, so both have to be measured for one’s own use.

## Background: what is given, and how formats are named

**In short.** A quantised model stores small whole numbers and a few scales. A label such as W4A16 states the number of bits of the weights and of the activations. If only the weights are small, fewer bytes are read. If both are small, the arithmetic can also become faster.

### Levels, steps, and scales

To *quantise* a group of numbers means to replace each one by the nearest of a small set of values, the *levels*. With integers, the levels are evenly spaced. The distance between two of them is the *step*, and the same number, stored beside the integers so that they can be converted back, is called the *scale*. We use symmetric integers: 4 bits give the levels from −7 to 7 times the step, and 8 bits those from −127 to 127. Floating-point formats with 8 and 4 bits, among them FP8 and NVFP4, have unevenly spaced levels (see Lecture 1.2 §2). The same methods are applied to them, but integers are easier to calculate by hand. §4 shows one case in which the two kinds behave differently.

*Weights* are the parameters of the model. They are known before the first request arrives, so they can be quantised once, with as much computation as necessary. *Activations* are the values that flow through the layers. They are different for each token and have to be quantised while the model runs.

### Names of formats

A label W$x$A$y$ gives the bits of the weights and of the activations when they are multiplied. Three cases matter here:

- **W8A8.** Weights and activations have 8 bits. The bytes of the weights are halved, and on many chips the arithmetic is twice as fast.
- **W4A16.** Only the weights have 4 bits. They are converted back to 16 bits before each multiplication, so fewer bytes are read, but the arithmetic stays the same.
- **W4A4.** Weights and activations have 4 bits. The arithmetic is faster only if the chip can multiply 4-bit numbers.

An added KV4 means that the cache has 4 bits as well. The reference is a 16-bit format, BF16 in the newer papers and FP16 in the older ones. We write “16 bits” for both.

All methods of §3 and §4 are applied to a finished model. This is called post-training quantisation (PTQ). Many of them need a calibration set, some hundred texts that are run through the model to observe its activations. The alternative, quantisation-aware training (QAT), continues the training with rounded numbers, so that the model adapts to them.

**To remember.** W4A16 saves bytes but no arithmetic. W8A8 and W4A4 can save both, if the chip supports the format.

## 1. What fewer bits gain

**In short.** By our calculation, 4-bit weights make a decode step 3.8 times as fast for a single user. The gain decreases with every further request, and it ends early if the same steps also compute prompts. Eight-bit weights and activations halve the arithmetic too. In a full batch they keep a gain of 1.6 if the steps also compute prompts, and of 1.15 if not. Real steps take longer than calculated. If each one took 25 ms more, the factors of 3.8 and 1.6 would be 1.15 and 1.4. The order of the formats would remain, but not the size of the gain. A second use of 4-bit weights is a smaller replica: the example model fits on one H100 instead of two.

A step reads all weights, multiplies them by the activations, and reads the caches. Fewer bits act on the first part, sometimes on the second, and not on the third, unless the cache is quantised as well. The gain therefore depends on which part determines the step.

### One step in three formats

We estimate a step as in Lecture 7.1. The layers take the larger of two times, for reading the weights and for the arithmetic, and the time to read the caches is added. The results are lower bounds and not forecasts.

**One user.** Eight H100s read the weights in at least 5.22 ms in 16 bits, 2.61 ms in 8 bits, and 1.35 ms in 4 bits. In 4 bits, the weights have 36.1 GB and not 35, because one scale is stored for every 128 of them. The arithmetic for one token is negligible, and the cache adds 0.05 ms. The calculated step with 4-bit weights is 3.8 times as fast.

> **Calculation.** Weights of the example model: 16 bits: 70 billion × 2 bytes = 140 GB; 8 bits: 70 GB; 4 bits with a 16-bit scale for every 128 weights: 4 + 16 ÷ 128 = 4.125 bits, so 70 billion × 4.125 ÷ 8 = 36.1 GB

> **Calculation.** One user on eight H100s: Weights in 16 bits: 140 GB ÷ 26.8 TB/s = 5.22 ms, in 8 bits 2.61 ms, in 4 bits 1.35 ms; Cache of one request: 1.34 GB ÷ 26.8 TB/s = 0.05 ms; Steps: 5.27 ms, 2.66 ms, and 1.40 ms

**A full batch.** With 372 requests in decode, the memory is full in 16 bits. The arithmetic now takes 6.58 ms, longer than reading the weights. Weights with 4 bits do not change this, because they are multiplied in 16 bits. FP8 halves it. The caches add 18.6 ms in each case. The step takes 25.2 ms in 16 bits, 21.9 ms in 8 bits, and again 25.2 ms with 4-bit weights.

> **Calculation.** A batch of 372 on eight H100s: Computing in 16 bits: 372 × 140 GFLOP ÷ 7,912 TFLOP/s = 6.58 ms, in 8 bits 3.29 ms; Weights: 5.22, 2.61, and 1.35 ms, all shorter than the computing; Caches: 372 × 1.342 GB ÷ 26.8 TB/s = 18.63 ms; Steps: 25.2 ms, 21.9 ms, and 25.2 ms

The table gives lower bounds for decode alone.

| Requests | 16 bits |             8 bits (W8A8) | 4-bit weights (W4A16) |
|---------:|--------:|--------------------------:|----------------------:|
|        1 |  5.3 ms | 2.7 ms, 2.0 times as fast |     1.4 ms, 3.8 times |
|        8 |  5.6 ms |         3.0 ms, 1.9 times |     1.7 ms, 3.2 times |
|       32 |  6.8 ms |         4.2 ms, 1.6 times |     2.9 ms, 2.3 times |
|      128 | 11.6 ms |         9.0 ms, 1.3 times |     8.7 ms, 1.3 times |
|      372 | 25.2 ms |       21.9 ms, 1.15 times |      25.2 ms, no gain |

The gain of 4-bit weights decreases for two reasons. First, each request brings a cache that is not smaller than before. Second, small weights are read sooner, so the arithmetic determines the step earlier. In 16 bits this happens at 295 tokens in one step. If the weights have 8 bits and are multiplied in 16, it happens at 148, and with 4-bit weights at 76. For W8A8 the number remains 295, because bytes and arithmetic are both halved.

> **Calculation.** Tokens in a step until arithmetic takes longer than reading the weights: Weights and arithmetic in 16 bits: 989 TFLOP/s ÷ 3.35 TB/s = 295 operations a byte, and 2 operations for the 2 bytes of a weight, so 295 tokens; Weights and arithmetic in 8 bits: half the bytes and twice the rate, so again 295; Weights in 8 bits, arithmetic in 16: 295 ÷ 2 = 148; Weights in 4 bits, arithmetic in 16: 295 × 4.125 ÷ 16 = 76

Real gains are smaller still. With models of this size, steps for few requests took about five times as long as the bound in two engines, or roughly 25 ms longer, and 1.6 times in a third, or 6 ms longer (see Lecture 7.1 §12). The causes were not separated. We assume that this additional time does not depend on the format, which no source has tested. The factor of 3.8 for one user then shrinks to 1.15 with 25 ms, and to 1.5 with 6 ms. The measured factors for one request in §5 lie between 1.4 and 2.9. For a 70B model on eight older GPUs, it was 1.4.

> **Calculation.** One user, with 25 ms or 6 ms added to each step: 16 bits: 5.27 + 25 = 30.3 ms; 4-bit weights: 1.40 + 25 = 26.4 ms; 30.3 ÷ 26.4 = 1.15; With 6 ms: 11.27 ÷ 7.40 = 1.5

**To remember.** Fewer bits help most in small batches, at most by the ratio of the bytes of the weights. The calculation shows which format gains in which batch, and only a measurement shows how much.

### Prompts use the same arithmetic

The table contains no prompts. In continuous operation, the prompt of a new request has to be computed for each one that ends. Decode steps of 16-bit weights have idle arithmetic, and an engine can use it for pieces of these prompts (see Lecture 7.1 §4). Weights with 4 bits are read sooner, and hence leave less of it: 76 tokens a step and not 295.

With 32 running requests, each step has to compute 240 prompt tokens on average in addition to the 32 of the answers. In 16 bits, all 272 fit into the time in which the weights are read, and the step still takes 6.8 ms. With 4-bit weights the arithmetic takes 4.8 ms, much longer than the reading, and the step takes 6.4 ms. Of the factor of 2.3, only 1.06 remains. FP8 keeps its factor of 1.6.

> **Calculation.** A step with 32 requests and the prompts of their successors: Prompt tokens in each step: 32 ÷ 511 × 3,840 = 240, together with the answers 272; 16 bits: 272 is less than 295, so 5.22 ms for the weights + 1.60 ms for the caches = 6.83 ms; 4-bit weights: arithmetic 272 × 140 GFLOP ÷ 7,912 TFLOP/s = 4.82 ms, + 1.60 ms = 6.42 ms; 8 bits: 2.61 + 1.60 ms = 4.21 ms

Figure 1 shows the steps with and without prompts. With the prompts of our example, the calculated gain of 4-bit weights begins to collapse at about nine requests. With shorter prompts, or if most of a prompt is already in the cache, it lasts longer.

**Figure 1.** Calculated speed of a step relative to 16 bits, against the number of requests in the batch. As calculated, every curve begins near the ratio of the bytes of the weights. Weights with 4 bits lose their advantage, because they save no arithmetic, and they lose it much earlier when the steps also compute prompts. *Try:* add 25 ms to each step, roughly the difference in two measured engines, and see that the curves become much flatter while their order remains. Then choose the Blackwell GPU, which can multiply 4-bit numbers. *Simplified:* ratios of lower bounds for eight GPUs, with 4,096 tokens of 16-bit cache for each request, and without communication or the cost of converting numbers. The additional time is assumed to be equal for all formats. The curves end where the memory is full in 16 bits.

In a full batch, the arithmetic of the prompts determines the step. FP8 then gives a factor of 1.6 in our calculation. On a chip that also multiplies 4-bit numbers, W4A4 extends the gain. With the peak rates of NVIDIA’s GB200, which are in the ratio 1 : 2 : 4 for 16, 8, and 4 bits, the factor for our requests is 2.2.

> **Calculation.** 372 requests with prompts, on eight GPUs of the GB200, whose memory would hold more: Tokens in each step: 372 + 2,795 = 3,167; 16 bits: 22.2 ms of arithmetic + 7.8 ms for the caches = 30.0 ms; NVFP4: 5.5 ms + 7.8 ms = 13.3 ms; 30.0 ÷ 13.3 = 2.2

An additional time in each step reduces these gains too. The table shows how many times as fast as in 16 bits a step is, for eight H100s and steps with prompts, first as calculated and then with 25 ms more for each step.

| Requests | 8 bits, calculated | 8 bits, 25 ms more | 4-bit weights, calculated | 4-bit weights, 25 ms more |
|---------:|-------------------:|-------------------:|--------------------------:|--------------------------:|
|        1 |                2.0 |               1.09 |                       3.8 |                      1.15 |
|       32 |                1.6 |               1.09 |                      1.06 |                      1.01 |
|      372 |                1.6 |               1.39 |                       1.0 |                       1.0 |

In the full batch the steps are long, so the additional time matters less. On the GB200, the factor of 2.2 for W4A4 becomes 1.4 for 372 requests, and 1.7 for the 1,004 that fill its memory. In both cases 4-bit weights are ahead for one request, and faster arithmetic is ahead in large batches.

> **Calculation.** Steps with prompts on eight H100s, and 25 ms added to each: 32 requests: 31.8 ms in 16 bits, 29.2 ms in FP8, and 31.4 ms with 4-bit weights, so FP8 is 1.09 times as fast; 372 requests: 74.7 + 25 = 99.7 ms and 46.7 + 25 = 71.7 ms, so 1.39 times; 372 requests on the GB200: 55.0 ÷ 38.3 = 1.4 for W4A4

**To remember.** Weights with 4 bits leave less idle arithmetic for prompts, unless the activations are small too. With long prompts and many requests, a step becomes shorter only in a format that the chip multiplies faster, and by less than calculated.

### A smaller replica

If 4-bit weights save so little in large batches, why are they widely used? One reason is the memory. A replica has to hold the weights before it can serve the first request. In 16 bits the example model requires two H100s, which leave room for 14 requests (see Lecture 7.1 §2). In 4 bits it occupies 36 of the 80 GB of a single one.

Let eight requests run at the same time. With 4-bit weights on one H100, a step takes at least 14.0 ms, and in 16 bits on two H100s at least 22.5 ms. The smaller replica is faster for each user, and a token costs 1.75 and not 5.6 GPU-milliseconds. The prompts still fit into the idle arithmetic in both cases. If every step took 25 ms longer, the small replica would be only slightly faster, but it would still need half the GPUs.

> **Calculation.** Eight requests on the smallest replica for each format: 16 bits, two H100s: 140 GB ÷ 6.7 TB/s = 20.9 ms, + 8 × 0.20 ms for the caches = 22.5 ms, or 44 tokens a second for each user; 2 GPUs × 22.5 ms ÷ 8 = 5.6 GPU-milliseconds for a token; 4-bit weights, one H100: 36.1 GB ÷ 3.35 TB/s = 10.8 ms, + 8 × 0.40 ms = 14.0 ms, or 72 tokens a second; 14.0 ms ÷ 8 = 1.75 GPU-milliseconds; Prompts: 60 tokens in each step and 8 for the answers, fewer than 76; With 25 ms added to each step: 2 × 47.5 ÷ 8 = 11.9 and 39.0 ÷ 8 = 4.9 GPU-milliseconds

By our calculation, this advantage disappears with a larger load. With 32 requests and their prompts, the cost of a token on one H100 is about the same as on four H100s in 16 bits, 1.6 against 1.7 GPU-milliseconds, and each user waits almost four times as long. This result depends on the engine. With 25 ms more for each step, the small replica would cost half as much, and each user would wait twice as long.

> **Calculation.** 32 requests with prompts, on the same two kinds of replica: 4-bit weights, one H100: 272 tokens need 38.6 ms of arithmetic, + 12.8 ms for the caches = 51.4 ms; ÷ 32 = 1.6 GPU-milliseconds; 16 bits, four H100s: 4 × 13.7 ms ÷ 32 = 1.7 GPU-milliseconds; With 25 ms added to each step: 76.4 ÷ 32 = 2.4 and 4 × 38.7 ÷ 32 = 4.8 GPU-milliseconds

**To remember.** Weights with 4 bits reduce the smallest possible replica. This is most useful for a small load that would not fill a larger one.

## 2. One row in four bits

**In short.** Rounding to four bits moves every number to one of 15 levels. The largest number of a group determines how far the levels are apart. If one activation is much larger than the others, the others fall between zero and the first level and disappear. The weights suffer less from this, but the error of a weight counts most where it meets a large activation.

A layer computes each of its outputs from one row of activations and one set of weights: it multiplies them in pairs and adds the products. Real rows have thousands of numbers. The effects of rounding are already visible with four.

|             |    1 |    2 |     3 |    4 |
|:------------|-----:|-----:|------:|-----:|
| Activations |    8 |  0.5 |  −0.4 |  0.3 |
| Weights     | 0.14 | 0.52 | −0.36 | 0.70 |

The output is the sum of the four products, 1.73. The first activation is 16 times as large as the second.

### Four weights

The largest weight, 0.70, is assigned to the largest level, 7. The step is therefore 0.10. Each weight is divided by the step and rounded to a whole number, which gives 1, 5, −4, and 7. These numbers and the step are all that is stored. When the model runs, it uses 0.10, 0.50, −0.40, and 0.70.

> **Calculation.** Four weights in four bits: Step: 0.70 ÷ 7 = 0.10; 0.14 ÷ 0.10 = 1.4 → 1, 0.52 ÷ 0.10 = 5.2 → 5, −0.36 ÷ 0.10 = −3.6 → −4, 0.70 ÷ 0.10 = 7; Values used by the model: 0.10, 0.50, −0.40, 0.70

The errors lie between 0 and 0.04. No error can exceed half a step, here 0.05, whether the weight is large or small. For the weight of 0.52 this is a change of 4%, and for the weight of 0.14 one of 29%. A small number thus loses a larger share of its value, and a number below half a step is lost completely.

In 8 bits, the step would be 18 times as small, and so would the largest error. Rounding every number separately to its nearest level is called round-to-nearest. It is the baseline with which other methods are compared.

**To remember.** The step is the largest value of the group divided by 7 in four bits, or by 127 in eight. Every number of the group can be wrong by up to half a step.

### Four activations, one of them large

For the activations, the largest value is 8, so the step is 1.14. The other three, 0.5, −0.4, and 0.3, are all smaller than half a step and become zero. In 8 bits the step is 0.063, and the value 0.5 becomes 0.504.

> **Calculation.** Four activations in four bits: Step: 8 ÷ 7 = 1.14, half a step: 0.57; 8 → 7 steps. 0.5, −0.4, and 0.3 are below half a step → 0; In 8 bits: step 8 ÷ 127 = 0.063, so 0.5 → 8 steps = 0.504

Nothing is unusual about the three small values. They are lost only because a large one is in the same group. This is the central difficulty of quantisation in few bits, because language models do contain such *outliers*. The authors of SmoothQuant found activations about 100 times as large as most others [Xiao et al. 2022, Section 3 Review of Quantization Difficulty] in the models that they examined, and always in the same few channels [Xiao et al. 2022, Section 3 Review of Quantization Difficulty]. A *channel* is one position of the row, the same for all tokens. The weights, in contrast, were rather evenly distributed [Xiao et al. 2022, Section 3 Review of Quantization Difficulty]. Lecture 3.1 §2 describes a pattern of attention that often accompanies them.

**To remember.** The largest value of a group sets the step for all others. One outlier can therefore erase values that would have been represented well without it.

### Which errors reach the output

With both rows rounded, the output is 0.80 and not 1.73, less than half of the exact value. The two errors have different origins. The lost activations remove the products 0.26, 0.14, and 0.21. The weight that changed from 0.14 to 0.10 meets the activation of 8, so its small error of 0.04 becomes one of 0.32 in the output.

> **Calculation.** The output of the row: Exact: 8 × 0.14 + 0.5 × 0.52 + 0.4 × 0.36 + 0.3 × 0.70 = 1.12 + 0.26 + 0.144 + 0.21 = 1.73; Rounded: 8 × 0.10 + 0 + 0 + 0 = 0.80; Only the weights rounded: 1.42, only the activations: 1.12; Both in 8 bits: 1.72

An error of a weight is multiplied by its activation, and an error of an activation by its weight. A method can therefore reduce the damage in two ways. It can make the errors smaller, or it can place them where they are multiplied by little. In 8 bits, the output of the same row is 1.72, so simple rounding would suffice here. With an outlier 100 times as large as the others it would not. The step would be about 0.4 even in 8 bits, and 0.5, −0.4, and 0.3 would all be rounded to a single step.

One output says little, because errors of different sign can cancel by chance. Methods are judged by the error of all outputs over many inputs, and finally by the answers of the model (§6).

**To remember.** Judge a rounding error by its effect on the output: the error of the weight times the activation that it meets.

### Why not one scale for each value

If every channel of the activations had its own scale, the outlier would harm no other channel. The authors of SmoothQuant tested this with OPT-175B. On the average of four short tasks, the model solved 71.6% in 16 bits. With activations in 8 bits it solved 71.4% with one scale for each channel, 31.7% with one for each token, and 32.3% with one for the whole matrix [Xiao et al. 2022, Table 1]. A scale for each token does not help, because every token contains the outlier channels.

Hardware does not permit this directly. A matrix unit adds the products of a row in whole numbers and multiplies the sum by one scale at the end. If each product had its own scale, the products could not be added before they are converted, and the advantage of small numbers would be lost. A group must therefore lie along the sum. One scale for each token and one for each output of the weights are possible, one for each channel is not. Newer chips apply a scale to every 16 or 32 values in the matrix unit itself (see Lecture 3.4 §1). This limits the damage of an outlier to its block.

Groups of weights, and what their scales cost

Weights are usually divided into groups of 128 neighbours with one scale each. One outlier then affects at most 127 other weights and not the whole row. In W4A16 several scales within one sum are no obstacle, because each weight is multiplied by its scale before the products are added. A 16-bit scale adds 16 ÷ 128 = 0.125 bits to each weight. Smaller groups follow the values better and cost more: NVFP4 has groups of 16 with an 8-bit scale, or 4.5 bits for each value.

If the values of a group are mostly positive or mostly negative, symmetric levels leave one side unused. An asymmetric quantiser also stores a zero point, the whole number that represents zero, and so shifts the levels to the range that occurs.

Scales of activations can be fixed before use, from the calibration set, or calculated for each token while the model runs. The second way adapts to unusual inputs and costs a pass over the values.

**To remember.** Smaller groups reduce the influence of an outlier. They cost storage, and the kernel has to apply more scales.

**To remember.** A scale for each channel would solve the problem of outliers, but the matrix unit cannot apply it within the sum. The methods of §3 and §4 obtain a similar effect without it.

## 3. Scaling and careful rounding

**In short.** Scaling divides a large activation by a factor and multiplies its weight by the same factor. The exact result does not change, but the rounded one becomes much better. Careful rounding chooses the levels of the weights together, so that the errors of neighbours cancel in the output. In the tests of §3, such methods bring 8-bit models and models with 4-bit weights close to the original, with one exception.

Both methods work on the finished model before it is served, and neither needs a new kind of kernel.

### Moving size from one factor to the other

A product does not change if one factor is divided by a number and the other is multiplied by it. For the first pair of the row, 8 × 0.14 equals 2 × 0.56.

We divide the first activation by 4 and multiply the first weight by 4. The activations are now 2, 0.5, −0.4, and 0.3, and the exact output is still 1.73. The largest activation is only 2, so the step falls from 1.14 to 0.29. The small values survive as 0.57, −0.29, and 0.29. The weights become 0.56, 0.52, −0.36, and 0.70. Their largest value is the same as before, so their step remains 0.10. The rounded output is 1.80. Without scaling it was 0.80.

> **Calculation.** The row, scaled by 4: Activations 2, 0.5, −0.4, 0.3: step 2 ÷ 7 = 0.286, rounded to 7, 2, −1, 1 steps, or 2, 0.57, −0.29, 0.29; Weights 0.56, 0.52, −0.36, 0.70: step 0.10, rounded to 0.60, 0.50, −0.40, 0.70; Exact: 2 × 0.56 + 0.614 = 1.73, as before; Rounded: 1.20 + 0.286 + 0.114 + 0.20 = 1.80

The example contains two repairs. The first concerns the activations: the outlier has become smaller, and the others are no longer erased. The second concerns the weight that meets the outlier. It was changed from 0.14 to 0.10. Now 0.56 is rounded to 0.60, which corresponds to 0.15 in the original size. An enlarged weight has a smaller relative error, as long as it does not raise the maximum of its group.

If the factor were 8, the first weight would become 1.12 and determine the step of the weights, and all other weights would become less precise. The factor thus moves the difficulty from the activations to the weights, and the best value lies in between.

Two well-known methods use this principle for different purposes:

- **SmoothQuant** quantises weights and activations. It chooses one factor for each channel so that the activations become more even (Xiao et al. 2022).
- **AWQ** quantises only the weights. Its authors observed that about 1% of the weights are particularly important, and that one recognises them by the activations that they meet [Lin et al. 2023a, Abstract]. AWQ enlarges the weights of these channels before rounding (Lin et al. 2023a).

In most places, the factors cost nothing at run time, because the division of the activations can be included in the weights of the preceding operation [Xiao et al. 2022, Section 4 SmoothQuant].

How the factors are chosen

Let channel $j$ have the largest activation $x_j$ over the calibration set and the largest weight $w_j$. SmoothQuant sets the factor to

$$
s_j = \frac{x_j^{\,\alpha}}{w_j^{\,1-\alpha}} .
$$

With $\alpha = 1$, all channels of the activations receive the same maximum, and the whole difficulty is moved to the weights [Xiao et al. 2022, Section 4 SmoothQuant, ‘Migrate the quantization difficulty from activations to wei…’]. With $\alpha = 0$ it is moved to the activations. At $\alpha = 0.5$ both maxima become equal, $\sqrt{x_j w_j}$. This value was well balanced for the OPT and BLOOM models [Xiao et al. 2022, Section 4 SmoothQuant, ‘Migrate the quantization difficulty from activations to wei…’], while Llama 2 with 70 billion parameters used 0.9. For the first channel of our example, with $x_j = 8$ and $w_j = 0.14$, the factor at 0.5 is √(8 ÷ 0.14) = 7.6.

AWQ uses the mean size of the activations of a channel in place of the maximum, raised to a power that is found by trying several values and comparing the outputs [Lin et al. 2023a, Section 3.2 Protecting Salient Weights by Activation-aware Scaling].

**To remember.** A power between 0 and 1 divides the difficulty between weights and activations. The best value differs between models.

**To remember.** Scaling a pair in opposite directions leaves the product unchanged. It protects small activations beside a large one, and the weight that meets the large one.

### Rounding with a view to the output

Round-to-nearest decides about every weight alone. The output is a sum, however, and in a sum one error can compensate another.

Let two further weights of our matrix be 0.44 and 0.34, with the same step of 0.10, and let their channels have almost equal activations for every token. Only the sum of the two weights matters then, and it is 0.78. Rounded separately, they become 0.40 and 0.30, with a sum of 0.70. If the first is rounded to 0.40 and its error of 0.04 is added to the second before that is rounded, the second becomes 0.40. The sum is 0.80, and the error has fallen from 0.08 to 0.02. The second weight alone is now less accurate than before.

> **Calculation.** Two weights that meet equal activations: Rounded separately: 0.44 → 0.40 and 0.34 → 0.30, error of the sum −0.08; With compensation: 0.44 → 0.40, error −0.04; 0.34 + 0.04 = 0.38 → 0.40, error of the sum +0.02

GPTQ applies this principle to whole matrices. It observes on a calibration set which channels vary together. It then rounds the weights one column after another and adjusts all weights that are not yet rounded, so that they compensate for the error just made [Frantar et al. 2022, Section 3 Background, ‘Optimal Brain Quantization’]. For a model of 175 billion parameters this took about four hours on one GPU [Frantar et al. 2022, Abstract].

The compensation is only as good as the calibration set. If other channels vary together in service, the errors no longer cancel. For a small reasoning model with 3-bit weights, GPTQ gained 9.8 points when it was calibrated on mathematical texts and not on an encyclopaedia [Liu et al. 2025h, Section 4.2 Choice of Calibration Data, ‘The domain of calibration data affects GPTQ, but…].

The compensation in symbols

Let $w$ be the weights that lead to one output, and let the calibration inputs form the matrix $X$, with one row for each channel and one column for each token. GPTQ looks for rounded weights $\hat w$ that minimise the squared error of the output, $\lVert wX - \hat w X\rVert^2$. This error is a quadratic function of the weights. Its curvature is the Hessian $H = 2XX^{\top}$, which depends only on the inputs and is the same for every output.

Suppose that weight $q$ is rounded and thereby changed by $e = \hat w_q - w_q$. The best response of the weights that are still free is

$$
\delta = \frac{e}{[H^{-1}]_{qq}}\,[H^{-1}]_{:,q} ,
$$

with $H$ restricted to the free weights and $q$ itself. For two channels with nearly equal activations, the formula gives nearly $-e$ for the other weight, as in the example. Because $H$ is the same for all outputs, the inverse has to be updated only once for each column [Frantar et al. 2022, Section 4 The GPTQ Algorithm, ‘Step 1: Arbitrary Order Insight’] and not once for each weight. This makes the method fast enough for large models.

**To remember.** The inputs determine which weights can compensate each other. The calculation is shared by all outputs of a layer.

**To remember.** The nearest level is best for a single weight, but not for the sum. Careful rounding accepts a larger error in one weight to obtain a smaller one in the output.

### What the methods reach

The three groups tested their own methods. A common measure is perplexity, which states how well a model predicts a given text. Lower values are better.

| Model and format                        | Test                             |                          16 bits |                                                                         Round-to-nearest | With the method                                       |
|:----------------------------------------|:---------------------------------|---------------------------------:|-----------------------------------------------------------------------------------------:|:------------------------------------------------------|
| OPT-175B, W8A8                          | seven short tasks, % correct     |                             66.9 | near chance [Xiao et al. 2022, Section 5.2 Accurate Quantization, ‘Results of OPT-175B’] | 66.5, SmoothQuant [Xiao et al. 2022, Table 3]         |
| OPT-175B, W4A16, one scale for each row | perplexity, loss against 16 bits |                                0 |      2.2 [Frantar et al. 2022, Section 5 Experimental Validation, ‘Language Generation’] | 0.03, GPTQ                                            |
| Llama 2 70B, W4A16 in groups of 128     | perplexity                       | 3.32 [Lin et al. 2023a, Table 4] |                                                         3.46 [Lin et al. 2023a, Table 4] | 3.42, GPTQ, and 3.41, AWQ [Lin et al. 2023a, Table 4] |
| Llama 2 70B, W4A16 in groups of 128     | GSM8K, % correct                 |                             56.4 |                                                                                     54.0 | 56.0, GPTQ, and 56.4, AWQ [Lin et al. 2023a, Table 8] |

The first two rows are from the papers on SmoothQuant and GPTQ (Xiao et al. 2022) (Frantar et al. 2022), and the last two from the authors of AWQ, who also ran GPTQ (Lin et al. 2023a). Three things can be read from the table. Eight bits for weights and activations need a repair in some models. Weights with 4 bits come close to the original in these tests. And small groups already do a large part of the work, since simple rounding in groups of 128 loses much less than in the second row, although the models differ.

Careful rounding does not help in every case. In the same tests by the AWQ authors, a model with 7 billion parameters solved 38.5% of the programming tasks of MBPP in 16 bits, 37.5% after round-to-nearest, and only 32.0% after GPTQ [Lin et al. 2023a, Table 8].

Which method is better cannot be concluded. A later study found for Qwen3.5-9B that AWQ was 5.1 points more accurate than GPTQ with 4-bit weights and 12.3 points less accurate with 3-bit weights [Li et al. 2026e, Section 3.1 The Best Recipe Differs per Model and Precision].

**To remember.** In the tests of the table, these methods bring 8-bit formats and 4-bit weights within about one point of the original. Other models lost more (§6). The better method depends on the model and the format, so compare them on your own model.

## 4. Rotations

**In short.** A rotation replaces the activations of a row by sums and differences of all of them. A large value is thereby divided among many places, and no single one determines the step. If the weights are rotated in the same way, the exact result of the layer does not change. Most of these rotations can be included in the stored weights. They reduce the loss of models with 4-bit weights and activations, but how much remains differs strongly between models.

Scaling keeps the outlier in its channel and only makes it smaller. For W8A8 this is often sufficient. For W4A4, for which SmoothQuant was not developed, it was not. On Llama 2 with 7 billion parameters, it raised the perplexity from 5.47 to 83.12 [Ashkboos et al. 2024, Table 1], which makes the model useless in practice. With 15 levels, a method is required that removes the outlier.

### The same row, rotated

A *rotation* turns a list of numbers as one turns an arrow: its length stays the same, and its components change. For four numbers $a$, $b$, $c$, and $d$, a simple one forms these new values:

- half of $a+b+c+d$
- half of $a-b+c-d$
- half of $a+b-c-d$
- half of $a-b-c+d$

It needs only additions, subtractions, and one division, and is called the Hadamard transform. Applied twice, it returns the original numbers.

**The exact result.** The activations 8, 0.5, −0.4, and 0.3 become 4.2, 3.4, 4.3, and 4.1. The outlier contributes 4 to each of them, and the small values appear in the differences. We rotate the weights in the same way, and they become 0.50, −0.72, 0.16, and 0.34. The sum of the products is again 1.73, exactly as before.

> **Calculation.** The row, rotated: Activations: half of 8.4, 6.8, 8.6, and 8.2 = 4.2, 3.4, 4.3, 4.1; Weights: half of 1.00, −1.44, 0.32, and 0.68 = 0.50, −0.72, 0.16, 0.34; Exact product: 2.10 − 2.448 + 0.688 + 1.394 = 1.73

**The rounded result.** The largest activation is now 4.3, and the others are almost as large. The step is 0.61, and no value becomes zero. With the rotated weights in four bits as well, the output is 1.77. Without the rotation it was 0.80.

> **Calculation.** The rotated row in four bits: Activations: step 4.3 ÷ 7 = 0.614, rounded to 7, 6, 7, 7 steps, or 4.30, 3.69, 4.30, 4.30; Weights: step 0.72 ÷ 7 = 0.103, rounded to 5, −7, 2, 3 steps, or 0.51, −0.72, 0.21, 0.31; Product: 2.21 − 2.65 + 0.88 + 1.33 = 1.77; Activations turned back: 8.29, 0.31, −0.31, 0.31

We chose the weights of this example. With the same activations and random weights, the typical error of the output is 0.33 without treatment, 0.08 after scaling, and 0.25 after the rotation, which is better than no treatment in only about 60% of the cases. That 1.77 is so close to 1.73 is thus partly chance.

> **Calculation.** The same activations with other weights, our simulation: 20,000 sets of four random weights between −0.7 and 0.7, activations and weights in four bits; Root mean square error of the output: 0.33 as it is, 0.08 scaled by 4, 0.25 rotated; Share of the sets in which the rotation has the smaller error: 59%

If the rounded activations are rotated back, they are 8.29, 0.31, −0.31, and 0.31. The small values have returned, though not precisely, and the large one has now received a small error. The rotation has distributed the rounding error over all channels. Figure 2 compares the three cases.

**Figure 2.** The four activations of the example, rounded to four bits in three ways. As they are, three of the four become zero in this chosen row. After scaling or rotation they survive, although with errors. The bars show the three small ones, pale for the exact values and dark for those after rounding, with the treatment undone. *Try:* reduce the outlier until the small values also survive without treatment, or increase it until the rotation fails too. *Simplified:* only the activations are rounded, and four values are far fewer than in a real row.

Why does the exact result not change? Each new activation contains every old one, and so does each new weight. When the products are added, every mixed term, for example the first activation times the second weight, occurs twice with a plus and twice with a minus and cancels. What remains is the old sum. In symbols, a rotation is an orthogonal matrix $Q$, for which $QQ^{\top} = I$, so that

$$
XW = (XQ)\,(Q^{\top}W) .
$$

**To remember.** Rotating activations and weights alike leaves the exact output unchanged. It often helps the rounded one if an outlier would otherwise determine the step, but not for every row.

### Why a rotation has to be wide

The outlier does not disappear. It is divided among the values that take part. Among $n$ values, each receives the outlier divided by $\sqrt{n}$. With an outlier of 100 and only four values, each new value contains 50, and nothing is gained.

The table shows our simulation of rows with one outlier. The other values are random with a typical size of 1. The entries are the typical errors of these ordinary values after rounding to four-bit integers, with and without a rotation. An error of 1 means that nothing is left of them.

| Values that share rotation and scale | Outlier 20, as it is | Outlier 20, rotated | Outlier 100, as it is | Outlier 100, rotated |
|-------------------------------------:|---------------------:|--------------------:|----------------------:|---------------------:|
|                                    4 |                 0.78 |                0.39 |                   1.0 |                  1.1 |
|                                   16 |                 0.78 |                0.27 |                   1.0 |                  1.2 |
|                                  256 |                 0.78 |                0.17 |                   1.0 |                 0.37 |
|                                4,096 |                 0.78 |                0.16 |                   1.0 |                 0.21 |

A rotation over thousands of values can thus absorb even an extreme outlier. This also explains a difference to Lecture 3.4 §1, where a rotation did not reduce the error. There it covered only 16 values, and the numbers were in the 4-bit floating-point format, whose levels are dense near zero and sparse near the maximum. After a narrow rotation, most values lie where this format is coarse. In the same simulation with this format, the error increases from 0.48 to 0.55 with 16 values, but falls to 0.12 with 4,096, if all of them share one scale. If every 16 values have their own scale, as in NVFP4, an outlier damages only its block. The wide rotation then lowers the error in this block from about 0.5 to 0.1, but not the average over the row, which is 0.1 in both cases.

**To remember.** The share of an outlier in each rotated value falls with the square root of their number. Where many values share one scale, a rotation over the full width of the model helps much more than one over a small block.

### Rotations in a transformer

Rotating the activations at every layer would cost time. Nearly all of these rotations can be avoided, because the layers communicate through the residual stream (see Lecture 3.1 §1). Every matrix that writes into the stream is rotated in advance, and every matrix that reads from it is rotated to match. The stream is then always in its rotated form, and no additional operation is needed while the model runs. The normalisation between the layers does not interfere once its learned factors for the channels are included in the next matrix, because a rotation does not change the length of a vector [Ashkboos et al. 2024, Section 3.4 Computational Invariance]. QuaRot does this with a random Hadamard matrix of the full width of the model [Ashkboos et al. 2024, Section 4 Method, ‘Stage 1a: Weight Modification’].

Some places inside a layer have no matrix that could absorb the rotation, for example the input of the last matrix of the feed-forward network. There the rotation is computed at run time. The authors of a competing method measured on a consumer GPU, the RTX 3090, that the three rotations of QuaRot in each layer cost 0.26 [Sun et al. 2024e, Section 4.3 Inference Latency, ‘Overhead of Each Online Transformation’] of the speed-up over 16 bits. The factor is thus lower by 0.26 than with 4-bit integers without any rotation [Sun et al. 2024e, C.8 Additional Analysis of Inference Latency, ‘End-to-end Speedup’].

Figure 3 applies scaling and rotation to a whole layer.

**Figure 3.** A simulated layer with 128 channels, two of them with values 20 times as large as the others, in four bits. The bars show the largest activation and the largest weight of each channel as the quantiser receives them. Without treatment, the two outliers determine the step, and three quarters of the ordinary activations become zero. Scaling lowers them and raises their weights. The rotation removes them, and the weights stay even. Both reduce the error of the output from 33% to about 15%. *Try:* change to eight bits, where the error is small even without treatment. *Simplified:* random numbers from a fixed seed, integers, and one scale for each token. The errors of a real model are different.

**To remember.** A rotation of the residual stream is stored in the weights and costs nothing at run time. A few rotations inside the layers remain, and they cost time.

### Results

QuaRot reports for Llama 2 with 70 billion parameters, with weights, activations, and cache in 4 bits, that 99% of the performance on short tasks was retained [Ashkboos et al. 2024, Abstract]. For Llama 3 of the same size, the average on such tasks fell from 79.9% to 69.2% [Ashkboos et al. 2024, Table 12]. The authors conclude that Llama 3 is more sensitive [Ashkboos et al. 2024, A.8 Llama- 3 Results] and give no cause in this passage.

If every rotation preserves the exact result, one can search for a good one. SpinQuant learns the rotation by minimising the loss of the rounded model [Liu et al. 2025, SpinQuant (ICLR), Section 1 INTRODUCTION]. FlatQuant learns a more general transform for each layer and applies it at run time (Sun et al. 2024e). The table shows perplexities with 4-bit weights and activations, from Table 1 of the FlatQuant paper [Sun et al. 2024e, Table 1].

| Method                                      | Llama 2 70B | Llama 3 70B |
|:--------------------------------------------|------------:|------------:|
| 16 bits                                     |        3.32 |        2.86 |
| SmoothQuant, simple rounding of the weights |       26.01 |        9.60 |
| QuaRot, simple rounding                     |        4.14 |       55.44 |
| QuaRot with GPTQ                            |        3.79 |        6.60 |
| SpinQuant with GPTQ                         |        3.70 |        6.21 |
| FlatQuant with GPTQ                         |        3.54 |        3.77 |

A random rotation limited the damage in one model far better than in its successor. On the newer one, QuaRot with simple rounding was even worse than SmoothQuant. The comparison was made by the authors of the last method in the table, and perplexity is a weak test (§6).

A learned transform that is cheap to apply

A general matrix for a layer of width 4,096 would have 16.8 million entries, and applying it would cost as much as another matrix of the model. FlatQuant therefore composes it from two small matrices [Sun et al. 2024e, Abstract] (a *Kronecker product*). The 4,096 values are arranged as a table of 64 × 64. One small matrix acts on the rows and the other on the columns. This requires 2 × 64 × 4,096 multiplications for each token, or 3% of those of the general matrix. For five such transforms in each layer, the authors measured on an RTX 3090 that the speed-up factor fell by 0.07 [Sun et al. 2024e, Section 4.3 Inference Latency, ‘Overhead of Each Online Transformation’], against 0.26 for QuaRot. With a batch of 64, 2.30 in prefill and 1.76 in decode [Sun et al. 2024e, C.8 Additional Analysis of Inference Latency, ‘End-to-end Speedup’] remained. With fewer than 16 requests, however, decode was slower than in 16 bits [Sun et al. 2024e, C.8 Additional Analysis of Inference Latency, ‘End-to-end Speedup’], with and without the transforms.

**To remember.** The structure of a transform determines its cost. Two small matrices can act on thousands of channels for a few percent of the operations.

**To remember.** Rotations and learned transforms kept some models usable with 4-bit weights and activations. A result for one model does not transfer to its successor, so test each model again.

## 5. Speed on real hardware

**In short.** A smaller number saves time only if a kernel can use it. Weights with 4 bits have to be converted inside the multiplication. Activations with 4 bits speed up the arithmetic only on chips that multiply such numbers, for example NVIDIA’s Blackwell and Rubin or AMD’s MI355X. Measured gains depend on the batch as expected and are mostly smaller than the ratio of the bytes or of the peak rates.

The calculations of §1 assume that converting numbers costs nothing and that every chip reaches its peak, so measured gains are mostly smaller.

### What a chip can multiply

Lecture 1.2 lists the peak rates of the chips (§3) and how much they increase in smaller formats (§2). For the choice of a format, three groups can be distinguished:

- **NVIDIA’s Ampere (A100, A10)** multiplies 8-bit integers faster than 16-bit numbers, but not FP8. The engine vLLM serves an FP8 model there as a model with quantised weights only [Kadvani et al. 2026, 2. Recipes and engine support]. This saves bytes and no arithmetic.
- **Hopper (H100, H200)** multiplies FP8 at twice the 16-bit rate, but has no units for 4-bit floating-point numbers [Spheron 2026, NVFP4 vs MXFP4 guide, Hardware Support Matrix]. Here W4A16 is the usual way to use 4 bits.
- **Blackwell and Rubin**, and AMD’s MI355X, multiply 4-bit floating-point numbers two to three times as fast as 8-bit ones. Blackwell accepts the formats MXFP4 and NVFP4. The MI355X accepts only the first [Spheron 2026, NVFP4 vs MXFP4 guide, Frequently Asked Questions], according to a provider of cloud computing.

A format that the chip cannot multiply is converted first, and the arithmetic then has the speed of the wider format.

**To remember.** Before choosing a format, look up whether your chip multiplies it. Otherwise it saves memory and reading time, but no arithmetic.

### Unpacking inside the multiplication

In a W4A16 kernel, every weight has to be unpacked, converted to 16 bits, and multiplied by the scale of its group before the matrix unit can use it. If the whole matrix were converted in advance, the 16-bit weights would have to be written to memory and read again, and the advantage would be lost. The conversion therefore takes place inside the main loop of the multiplication [Lin et al. 2023a, Section 4 TinyChat: Mapping AWQ onto Edge Platforms], on small pieces that remain on the chip.

MARLIN, a kernel for such weights, arranges the weights in advance so that this is cheap, and converts one piece while the matrix unit works on another. For a single large layer on an A10, it is about 3.9 times as fast as 16 bits up to a batch of 16 to 32, and 1.5 times at 128 [Frantar et al. 2024, Section 1 Introduction, ‘Contribution’]. The bytes permit a factor of 16 ÷ 4.125 = 3.88, so up to this batch the conversion is hidden behind the reading.

**To remember.** A kernel for 4-bit weights has to convert them in small pieces while others are multiplied. If the two do not overlap, much of the gain is lost.

### Measured gains

The following cases state the gain over 16 bits on the same hardware.

| Model, chip, and engine                     | Load                                                                                   | Format      |                                                             Gain | Measured by                                     |
|:--------------------------------------------|:---------------------------------------------------------------------------------------|:------------|-----------------------------------------------------------------:|:------------------------------------------------|
| Llama 2 7B, one A10, vLLM                   | batch 1                                                                                | W4A16       |                               2.9 [Frantar et al. 2024, Table 2] | developers of the kernel (Frantar et al. 2024)  |
| the same                                    | batch 128                                                                              | W4A16       |                                                              1.2 | the same                                        |
| Llama 2 70B, two A100, vLLM                 | batch 1                                                                                | W4A16       |                               2.6 [Frantar et al. 2024, Table 2] | the same                                        |
| Llama 2 70B, eight A100, vLLM               | batch 1                                                                                | W4A16       |                               1.4 [Frantar et al. 2024, Table 2] | the same                                        |
| the same                                    | batch 128                                                                              | W4A16       |                                                             1.07 | the same                                        |
| Gemma 3 12B, one H100, vLLM                 | batch 1                                                                                | W4A16       |                               1.4 [Kadvani et al. 2026, Table 1] | PyTorch team, in a survey (Kadvani et al. 2026) |
| the same                                    | batch 256                                                                              | W4A16       |                                                             1.02 | the same                                        |
| Qwen3-14B, one H20, SGLang                  | batch 1, prompt of one token                                                           | W8A8, W4A16 |                          2.1, 2.1 [Kadvani et al. 2026, Table 1] | Qwen team, in the same survey                   |
| the same                                    | batch 1, prompt of 30,720 tokens                                                       | W8A8, W4A16 |                                                         1.7, 1.4 | the same                                        |
| Beam 1.0, eight B300, SGLang                | batch at which each user receives 50 tokens a second                                   | W8A8        |                                1.5 [Team et al. 2026c, Table 15] | developers of the model (Team et al. 2026c)     |
| the same                                    | the same                                                                               | W4A4        |                                4.2 [Team et al. 2026c, Table 15] | the same                                        |
| R1-Distill-Qwen-14B, one B200, TensorRT-LLM | up to 256 requests, prompts of 512 and answers of about 2,000 tokens, both formats fit | W4A4KV4     | 1.8 to 1.9 [Lee et al. 2026c, Section 5.3 Throughput Evaluation] | authors of a training method (Lee et al. 2026c) |

The rows on Llama 2 and Gemma 3 confirm the dependence on the batch: 4-bit weights help a single user and bring little in a large batch. The model with 70 billion parameters gained less on eight GPUs than on two. The authors explain that overheads weigh more when the operations themselves are short [Frantar et al. 2024, Section 5.2 End-to-End Experiments, ‘GPU and Model Types’], which agrees with the additional time in §1. The rows on Qwen3 show the influence of the prompt, whose tokens the rate includes. With 30,720 tokens of input, the 8-bit format is ahead. The survey attributes this to the faster 8-bit arithmetic of the chip.

In the last two cases, the activations have 4 bits as well, and the gain persists in batches. The B300 multiplies 4-bit numbers six times as fast as 16-bit ones, and the B200 four times, so neither gain reaches the ratio of the rates. The gain of Beam is also of another kind than the factors in §1. It compares the output at a fixed speed for each user, and a shorter step then permits a larger batch as well. It can therefore exceed the gain of a single step. Beam is a mixture of experts with 501 billion parameters, of which only the experts have 4 bits, and its load had prompts of 8,192 and answers of 1,024 tokens. On four B300, which suffice for the smaller format, each GPU delivered 6.0 times [Team et al. 2026c, Section 4.5 Quantization, ‘Throughput Gains’] as much as in 16 bits on eight. A part of this factor is due to the smaller replica and not to the arithmetic.

For a dense model in FP8 with a stated large batch, we found no measured factor in our sources. The survey refers to a study by Kurtic and co-authors with timings of Llama 3.1 in FP8 [Kadvani et al. 2026, 1. Introduction], which is not available to us. Meta reports for Llama 3 with 405 billion parameters up to 50% more throughput in prefill [Grattafiori et al. 2024, Section 6.2 FP8 Quantization], compared with 16 bits on two servers. In this version, the attention layers had remained in 16 bits [Grattafiori et al. 2024, Section 6.2 FP8 Quantization], as had the first and the last layer.

What four developers quantise

| Model                            | In 4 bits                                                                                                                                   | Obtained by                                                                                                          | Loss, stated by the developer                         |
|:---------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------|
| gpt-oss, August 2025             | weights of the experts, MXFP4                                                                                                               | post-training with quantised weights [OpenAI et al. 2025, Section 2.1 Quantization]                                  | none in the passage that we read (OpenAI et al. 2025) |
| Kimi K3, July 2026               | weights of the experts, MXFP4, with activations in 8 bits [Team et al. 2026b, Section 4.1 Method, ‘MXFP4 Quantization-Aware Post-Training’] | QAT during the whole post-training [Team et al. 2026b, Section 4.1 Method, ‘MXFP4 Quantization-Aware Post-Training’] | none in the passage that we read (Team et al. 2026b)  |
| Nemotron 3.5 Super, October 2026 | experts, NVFP4                                                                                                                              | PTQ, then a short training against the original                                                                      | see §6 (NVIDIA et al. 2026c)                          |
| Beam 1.0, November 2026          | experts, NVFP4                                                                                                                              | PTQ                                                                                                                  | see §6 (Team et al. 2026c)                            |

All four are mixtures of experts and quantise the experts most strongly. The experts contain most of the parameters, so this saves most of the memory. Attention, routers, and embeddings keep more bits. In Beam, the few dense layers would have saved only another 0.5% of the size, while the deviation from the original would have increased [Team et al. 2026c, Section 4.5 Quantization, ‘Quantization Method’].

**To remember.** Quantise first where most of the bytes are. Leave small and sensitive parts in more bits.

A quantised model belongs to its kernel

The kernel also determines in which format the scales are stored, and according to the authors of an automatic search for recipes, the program that prepares the weights has to use exactly this format [Li et al. 2026e, Section 2.1 Quantized LLM Serving]. They describe a mismatch between two common programs. The W4A8 kernel of vLLM rounds each scale to FP8, whereas the program that prepared the weights had chosen them for scales in 16 bits [Li et al. 2026e, Section 5.1 Composable Library]. When the weights were chosen for the scales of the kernel, the accuracy rose by 5.3 points for one model and fell for the three others [Li et al. 2026e, Section 3.1 The Best Recipe Differs per Model and Precision]. Even agreement does not guarantee a better model.

**To remember.** Evaluate the model with the engine and kernel that will serve it. A test with another program examines another model.

**To remember.** A stated gain needs its chip, engine, batch, lengths, and baseline. Without the batch, a factor for 4-bit weights has no meaning.

## 6. What remains of the quality

**In short.** Whether a quantised model is good enough depends on the test. Easy questions show only a moderate loss even when a model has lost most of its ability to solve hard problems. An average over many benchmarks can hide a loss in one task, in some languages, in long answers, or in rare failures. Judge the model by tests that resemble its use, and compare differences with the noise of the measurement.

### The same models on easy and hard problems

A study of 2025 compared several methods on DeepSeek-R1-Distill-Llama-70B, a model that writes a long solution before it answers. The table shows the percentage of correct answers on GSM8K, with school problems, on 120 competition problems from AIME, and the average over five tests. The values are from Table 4 of the paper [Liu et al. 2025h, Table 4], each a mean of three runs [Liu et al. 2025h, Section 3.1 Setup, ‘Evaluation Benchmarks’].

| Format  | Method                 | GSM8K | AIME | Average of five |
|:--------|:-----------------------|------:|-----:|----------------:|
| 16 bits |                        |  94.1 | 58.3 |            74.3 |
| W8A8KV8 | SmoothQuant            |  94.3 | 58.1 |            74.2 |
| W4A16   | AWQ                    |  93.7 | 58.3 |            73.6 |
| W3A16   | AWQ                    |  93.5 | 42.8 |            68.1 |
| W4A4KV4 | MXFP4, simple rounding |  88.8 |  6.1 |            42.9 |
| W4A4KV4 | QuaRot                 |  86.5 |  9.4 |            44.3 |
| W4A4KV4 | FlatQuant              |  94.1 | 54.2 |            71.9 |

For this model, no difference with W8A8 and W4A16 exceeds the variation between runs by much. Other models lost more with 4-bit weights. The version with 8 billion parameters lost 3.9 points on average with AWQ [Liu et al. 2025h, Table 4]. Another study tested Qwen3.5-9B with GPTQ. Its score on mathematics fell from 77.0 [Li et al. 2026e, Table 2] to 62.5 [Li et al. 2026e, Table 2]. With AWQ it lost 4.2 points. A model with 27 billion parameters lost about 1 and 2 points in the same test (Li et al. 2026e).

With weights in 3 bits and AWQ, GSM8K shows a loss of 0.6 points and AIME one of 15.5. With GPTQ, AIME lost about 7 [Liu et al. 2025h, Table 4]. With all parts in 4 bits, simple rounding and a random rotation leave the model able to solve most school problems and almost no competition problem. Someone who had tested only GSM8K would have underestimated the damage. A learned transform preserved most of the ability on this model. The code of this study [Liu et al. 2025h, Abstract] and of FlatQuant [Sun et al. 2024e, Abstract] is published in the same GitHub account. In the 8B version of the same family, the same transform lost 11 points on AIME [Liu et al. 2025h, Table 4], from 33.3 to 21.9.

**To remember.** A test in which nearly every answer is correct cannot show a loss. Include tasks that the original model solves only about half of the time.

### What an average hides

Two developers published results for mixtures of experts in NVFP4 with sensitive parts in 8 or 16 bits, and both summarise them favourably. For Beam 1.0, the mean difference over 22 benchmarks is +0.03 points with FP8 and −0.45 with NVFP4 [Team et al. 2026c, Figure 36]. For Nemotron 3.5 Super, the quantised model retains 99.62% of the original score in the median of 36 benchmarks [NVIDIA et al. 2026c, Section 1 Introduction].

For Beam, the 4-bit model was lower on 16 of the 22 benchmarks, which the report shows one by one in a figure. Its authors do not claim statistical significance. Our copy lacks the values of the figure, so the following details come from the second report, which prints them in a table. A median does not react to the few largest losses at all. In addition, the original of this comparison had weights in 16 bits but a cache in 8 bits [NVIDIA et al. 2026c, Section 4.1 Recipe Design], so a loss that is due to the cache does not appear.

**Languages.** On MMLU-ProX, a test of knowledge in several languages, the released model fell from 76.91 to 73.76, by 3.15 points [NVIDIA et al. 2026c, Table 23]. The loss is not confined to one variant. An earlier table, with a cache in 4 bits, compares three recipes, each before a short additional training and at two points of it. All nine variants scored between 73.3 and 75.1, against 76.9 for the original [NVIDIA et al. 2026c, Table 16], a loss of 1.8 to 3.7 points. Over the 13 benchmarks of this table, however, the medians of the same nine lay between 98.6% and 100.1% [NVIDIA et al. 2026c, Table 16]. The first variant has a median of exactly 100% and lost 3.1 points on MMLU-ProX. The value is itself an average over ten languages [NVIDIA et al. 2026c, Section 3.8 Post-trained Model Evaluations, ‘Multilingual’], and the report does not state how the loss is distributed. If it fell on two of the ten alone, each would have lost about 16 points by our calculation.

**Long contexts.** In variants of the same model, three of four tests with long inputs showed no clear change. In the fourth, MRCR, the model has to find one of several similar passages in up to 128,000 tokens. There all variants lost between 2.7 and 3.6 points, several times the standard error [NVIDIA et al. 2026c, Table 19]. The variants differ only in the format of some attention matrices, and all have a cache in 8 bits. The authors suspect that attention scores in few levels no longer separate similar passages [NVIDIA et al. 2026c, Section 4.6 Attention and Projection Precision]. This explains only a part, since the loss was 2.8 points even with these matrices in 16 bits.

**To remember.** Ask for the single results behind a mean or a median. Look for losses that recur across variants, and for groups of users whose task or language is only a small part of the average.

A benchmark in which the 4-bit model was better

On one agent benchmark, GDPVal, the quantised model scored 5.8 points higher [NVIDIA et al. 2026c, Table 23]. The report does not explain it. A variant with a 4-bit cache scored almost the same, 55.6 [NVIDIA et al. 2026c, Table 18], so chance in a single quantised run is not a sufficient explanation. The common 16-bit result may have been low by chance, or the additional training may have helped. We consider it unlikely that the rounding itself made the model more capable.

**To remember.** A higher score after rounding needs an explanation as much as a lower one. Repeat the run in 16 bits before you interpret it.

### Long answers

An answer is written token by token, and each token depends on all earlier ones. A wrong digit at the beginning of a calculation can therefore spoil the rest. The authors of ReQAT, a training method, observed for two reasoning models that quantisation errors do the most damage at digits and operators, where the original model is almost certain [Lee et al. 2026c, Section 1 Introduction].

A small probability of error for each token adds up. If a fatal error occurred once in 100,000 tokens, it would affect 0.5% of answers with 512 tokens and 15% of those with 16,384. This assumes independent errors that are never corrected. Models do sometimes correct themselves, so real values can be lower.

> **Calculation.** Chance of at least one wrong token, if each token fails with a probability of 1 in 100,000: 512 tokens: 1 − 0.99999^512 = 0.5%; 16,384 tokens: 1 − 0.99999^16,384 = 15%

Measurements agree in direction. For a 14B model with W4A4KV4 and post-training quantisation, the same authors sorted the answers to AIME problems by length:

| Tokens in the answer                      |                         up to 8K | 8K to 16K | 16K to 24K | 24K to 32K |
|:------------------------------------------|---------------------------------:|----------:|-----------:|-----------:|
| 16 bits, % correct                        | 92.1 [Lee et al. 2026c, Table 6] |      55.1 |       21.9 |       12.9 |
| W4A4KV4, % correct                        | 84.6 [Lee et al. 2026c, Table 6] |      48.5 |       14.7 |        6.3 |
| Share of the correct answers that remains |                              92% |       88% |        67% |        49% |

Over all lengths, the score fell from 56.8% to 50.1% [Lee et al. 2026c, Table 1]. In points, the loss is similar in all groups, about 7. Relative to what the model could solve, it grows with the length. The two groups with the longest answers contain only about 100 to 200 answers each, so the standard error of their differences is about 4 points, and the shares of 67% and 49% are imprecise. The groups contain different problems for the two models, because each is sorted by its own answers, and hard problems have long answers. The table therefore does not separate length from difficulty.

> **Calculation.** Standard error of the differences: 16K to 24K: √(0.219 × 0.781 ÷ 178 + 0.147 × 0.853 ÷ 204) = 4.0 points; 24K to 32K: √(0.129 × 0.871 ÷ 124 + 0.063 × 0.937 ÷ 96) = 3.9 points; Several answers belong to the same problem, so the real error is larger

**To remember.** Test with answers as long as those in service. A test with a single word as the answer does not contain the errors that accumulate.

### Noise and rare failures

A score from a few questions is imprecise. With 120 problems and 58% correct answers, the standard error of one run is 4.5 points. A difference of two points on AIME therefore says nothing by itself. Repeated runs and paired comparisons of the same questions make it more precise. A survey of published results for models with 9 to 20 billion parameters found no source that reports a standard error [Kadvani et al. 2026, 4. Accuracy: most deltas are within noise], and only one that measured speed and accuracy on the same model file [Kadvani et al. 2026, 6. A reporting checklist].

> **Calculation.** Standard error of a score: 120 problems, 58% correct: √(0.58 × 0.42 ÷ 120) = 4.5 points; The same with 12,000 questions: 0.45 points

Other failures are rare, and no score shows them. Meta found that Llama 3 in FP8 sometimes produced corrupted answers although the benchmarks were good [Grattafiori et al. 2024, Section 6.2 FP8 Quantization]. The cause was large activations at unusual tokens such as dates, and Meta introduced an upper limit for the scales against it (Grattafiori et al. 2024). In the development of Nemotron 3.5 Super, 4-bit experts made endless repetition more frequent in one agent test [NVIDIA et al. 2026c, B.2 FP4 weight quantization swings the stop-versus-continue margin]: a rate of 28.2%, compared with 19.7% in 16 bits. This was before the last stage of training. After it, the authors found no such increase [NVIDIA et al. 2026c, B.2 FP4 weight quantization swings the stop-versus-continue margin].

Before a quantised model is released, one can therefore check in this order:

1.  Compare its output probabilities with those of the original on texts from one’s own service. This takes minutes and reveals many bad recipes.
2.  Run hard tasks with long answers, the languages of the users, and long contexts, each reported separately and with its standard error.
3.  Search a large number of answers for repetition, broken formats, and answers that do not end.
4.  Use the model file, engine, and kernel that will serve the requests.
5.  Release it to a small share of the traffic first (see Lecture 7.6 §7).

**To remember.** A difference smaller than the noise is no result, neither a loss nor a proof of equality. Rare failures have to be searched for, because an average score does not contain them.

Training with rounded numbers

If post-training methods are not sufficient, the model can continue its training with rounded numbers. For R1-Distill-Qwen-14B in W4A4, the authors of ReQAT report on AIME 43.96% after simple post-training quantisation, compared with 56.83% for the original [Lee et al. 2026c, Table 1]. Training with 350 million tokens raised this to 58.03% with ordinary QAT [Lee et al. 2026c, Table 1] and to 65.94% with their method [Lee et al. 2026c, Table 1]. The original also improves with the same amount of training, to 64.79% in 16 bits [Lee et al. 2026c, Table 1]. A fair comparison is therefore between two models with the same additional training. By this measure, ordinary QAT lost about 7 points, and the authors’ method none. With less training, their method was behind as well, by 4 points at 140 million tokens and by 1 at 280 million (Lee et al. 2026c).

**To remember.** Compare a model after QAT with a 16-bit model that received the same training. Otherwise the gain from training hides the loss from rounding.

Recipes do not transfer, and tests are expensive

A *recipe* is the combination of method, scales, and calibration set. The authors of QDA, an automatic search for recipes, found that none was best for all models and formats [Li et al. 2026e, Abstract]. AWQ and GPTQ even changed their order on the same model between 4 and 3 bits (§3). A search needs many tests, and a complete evaluation of one quantised reasoning model took 23 to 86 GPU-hours [Li et al. 2026e, Section 3.2 Evaluating a Recipe Is Expensive], since every answer is long. QDA therefore compares output probabilities first and runs long tests only for promising candidates (Li et al. 2026e).

The calibration set should resemble the use of the model. It must not contain questions of the test. The survey mentioned above names a published 4-bit model that had been calibrated on the subject on which it was tested [Kadvani et al. 2026, 4. Accuracy: most deltas are within noise].

**To remember.** Treat a recipe from another model as a first candidate and not as a result. Keep the texts for calibration and testing separate.

## 7. Choosing a format

**In short.** The chip decides which formats can be fast, the load decides which gain is useful, and the task decides which loss is acceptable. FP8 is a cautious choice on chips that support it. W4A16 suits small loads and scarce memory. W4A4 offers the largest gain on recent chips and requires the most careful test.

The table summarises this lecture. It is our reading of the evidence and no rule, and most of the evidence comes from developers. A model can also be replaced by a smaller one that was trained with its help (see Lecture 7.7 §6).

| Situation                                        | First candidate                              | Reason                                                                                                                                   | What to test in particular          |
|:-------------------------------------------------|:---------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------|
| H100 or H200, many requests, long prompts        | W8A8 in FP8                                  | halves bytes and arithmetic, 1.6 times as fast in a full batch by calculation, or 1.4 with 25 ms more                                    | rare corrupted answers              |
| Any GPU, few requests, or the model does not fit | W4A16, groups of 128                         | smallest replica, fast reading                                                                                                           | hard tasks, own languages           |
| Blackwell or later, mixture of experts           | W4A4 for the experts, more bits elsewhere    | largest measured gain                                                                                                                    | long answers, languages, repetition |
| Blackwell or later, dense model                  | FP8, or W4A4 with a learned transform or QAT | with simple rounding, the 70B model of §6 lost most hard tasks, and the 14B model about an eighth in NVFP4 and nearly a quarter in MXFP4 | everything in §6                    |
| A100 or A10                                      | W4A16, or W8A8 with integers                 | no FP8 arithmetic                                                                                                                        | as above                            |

**The example model.** For a team with eight requests at a time, W4A16 on a single H100 halves the number of GPUs, and by calculation the step is even shorter, with and without the 25 ms. For a service that fills eight H100s and computes long prompts, W4A16 gains nothing in our calculation, and FP8 up to a factor of 1.6, or 1.4 with 25 ms more for each step. Both statements concern speed only. Whether the answers are good enough is decided by the tests of §6.

The cache is a separate decision. In a full batch, its reading is the largest part of a decode step, and no format of the weights shortens it. Lecture 7.2 §5 describes caches with fewer bits.

**To remember.** Decide in the order chip, load, task. Begin with the format that changes least and still reaches the goal, and go to fewer bits only if a measurement shows a gain that you need.

## 8. Summary

**In short.** Fewer bits shorten the reading of the weights and, on suitable chips, the arithmetic. The damage comes from the common step of a group, which one large value determines. Scaling, careful rounding, and rotations reduce it without changing the exact result. What remains has to be measured on tasks like one’s own.

- **Gain.** By our calculation, 4-bit weights are 3.8 times as fast for a single user and gain nothing in a full batch, and prompts end the gain earlier. FP8 also halves the arithmetic and gains a factor of 1.6 in a full batch with prompts. With 25 ms more for each step, the two factors are 1.15 and 1.4. The order of the formats is more certain than the sizes.
- **Replica.** Weights with 4 bits need less memory, so a small load can be served by fewer GPUs.
- **Rounding.** Every value of a group may be wrong by half a step. One outlier enlarges the step and erases small activations.
- **Scaling and careful rounding.** Scaling divides the outlier and enlarges its weight. GPTQ lets the errors of several weights compensate each other. Both were tested mainly by their authors.
- **Rotation.** It distributes an outlier over all channels. The exact output is unchanged. It has to be wide if many values share one scale, and its success differs between models.
- **Hardware.** A format is fast only if the chip multiplies it or the kernel hides the conversion.
- **Quality.** Averages can hide losses in hard tasks, languages, long answers, and long contexts, and they do not contain rare failures.

## 9. Open questions

- **Which activations need more bits?** Developers leave attention, routers, and some layers in 8 or 16 bits after trying variants. NVIDIA estimates the sensitivity of each part from gradients (NVIDIA et al. 2026c). No theory that we know predicts it for a new model.
- **Is the loss uneven across languages?** The one report in our sources with a clear multilingual loss does not divide it by language. Such a table would be easy to publish.
- **Can dense models be served in W4A4 without further training?** The large favourable cases are mixtures of experts with 4 bits in the experts only. For dense models, our sources contain only a few tests. Without further training, Qwen3-14B in NVFP4 lost 1.6 points on MMLU and 0.5 on GSM8K [Kadvani et al. 2026, Table 2], but the model of the same size in §6 lost about 7 on hard mathematics with a cache in 4 bits as well, and 13 in MXFP4.
- **Will models be trained for few bits from the beginning?** Some developers already include rounding in the whole post-training. If this becomes usual, much of §3 and §4 will be needed only for older models.

## 10. Check yourself

Use the values of the example: 140 GB of weights in 16 bits, 70 GB in 8, 36.1 GB in 4, and 1.34 GB of cache for each request. An H100 has 3.35 TB/s and 989 TFLOP/s in 16 bits. All times are lower bounds.

**Explain**

1.  Why does an outlier among the activations damage the other channels, although their own values are ordinary?
2.  Why does W4A16 lose its advantage in large batches, while W8A8 on an H100 retains a part of it?

**Estimate**

3.  Eight H100s serve 16 requests in decode, without prompts. Calculate the step in 16 bits, FP8, and W4A16. How many times as fast are the two smaller formats, first as calculated and then with 25 ms more for each step?
4.  A row of activations is 6, 0.4, −0.4, and 0.2, and its weights are 0.20, 0.50, −0.50, and 0.10. Round only the activations to four bits, first as they are and then after the rotation of §4. Compare the two outputs with the exact one. Which channels does the rotation not help?

**Diagnose**

5.  A model in W4A16 is 2.5 times as fast as in 16 bits in a test with one user. In service, no gain is visible. Name two possible reasons.
6.  After a change to W4A4, all benchmark averages are within half a point. Users in one country complain about worse answers. What do you examine?

**Decide**

7.  A vendor offers a 4-bit version of your model with “99.6% of the accuracy”. Which information do you request?
8.  You serve a dense 70B model on H100s, with full batches and long prompts, and want to reduce the cost. Which format do you try first, and why not W4A4?

Answers

1.  All values of a group share one step, and the largest value determines it. With 8 as the largest value, the step in four bits is 1.14, and values below 0.57 become zero (§2).
2.  In large batches and with prompts, arithmetic and the caches determine the step. W4A16 multiplies in 16 bits and therefore saves neither. FP8 is multiplied twice as fast, so the arithmetic is halved as well (§1).
3.  The caches take 16 × 1.34 GB ÷ 26.8 TB/s = 0.80 ms. The weights take 5.22, 2.61, and 1.35 ms. The arithmetic is smaller in each case. The steps are 6.02, 3.41, and 2.15 ms, so FP8 is 1.8 times as fast and W4A16 2.8 times. With 25 ms more they are 31.0, 28.4, and 27.2 ms, and the factors only 1.09 and 1.14. The order is the same.
4.  The exact output is 1.62. As they are, the step is 0.86, and the activations become 6, 0, 0, and 0, with an output of 1.20. Rotated, they are 3.1, 2.5, 3.3, and 3.1, with a step of 0.47, and after rounding and turning back 6.13, 0.47, −0.47, and 0.47. The output is 1.74, so the error falls from 0.42 to 0.12. Two channels do not benefit. The first had no error and now has one of 0.13. In the last, 0.2 becomes 0.47 and not 0, an error of 0.27 and not 0.20.
5.  The batch in service is larger, or the steps also compute prompts, so that arithmetic determines them. The engine may also use a kernel that does not hide the conversion, or an additional time in each step, equal for all formats by our assumption, may be large (§1, §5).
6.  Results for this language alone, with hard tasks and long answers, on the model file and engine in service, compared with the 16-bit model. The average over languages can hide the loss (§6).
7.  Which score is meant, mean or median, and of which benchmarks. The single results with standard errors, by language and length of the answer. The reference, the format of each part including the cache, the engine and kernel, and the calibration set (§6).
8.  FP8, because arithmetic limits this service and the H100 multiplies FP8 twice as fast. By our calculation the gain is 1.6, or 1.4 with 25 ms more for each step. It has no units for 4-bit floating-point numbers, so W4A4 would save no arithmetic there and would lose quality (§5, §7).

## 11. Limits of the evidence

**Our calculations are lower bounds.** They omit communication, the arithmetic of attention, conversion, and all work between the steps. Steps for few requests took about five times as long in two engines and 1.6 times in a third (see Lecture 7.1 §12). If the additional time does not depend on the format, the order of the formats remains, but the factors shrink, for one user from 3.8 to 1.15 with 25 ms. The example assumes requests of one length.

**Most results come from interested parties.** The authors of SmoothQuant, GPTQ, AWQ, QuaRot, and FlatQuant tested their own methods, and the developers of Beam and Nemotron their own models. The code of the comparison on reasoning models in §6 is published in the same GitHub account as that of FlatQuant. What this means for its independence, we do not know. The authors of the survey in §5 propose seven items that a complete report has to state, among them the model file, the engine, the load, and the standard error. None of their sources states all seven.

**The basic tests are old and easy.** Perplexity and short questions on OPT and Llama 2 say little about models that write long solutions. We use them to explain the methods and not to recommend one.

**The small examples are chosen.** The rows of four numbers show the mechanisms clearly. In one output, errors can also cancel by chance. The simulated rows and the layer of Figure 3 contain random numbers, and real activations are distributed differently.

Evidence for the main statements

| Statement                                  | Source                   | Kind of source                                         | Year |
|:-------------------------------------------|:-------------------------|:-------------------------------------------------------|:-----|
| Outliers and scaling                       | Xiao et al., SmoothQuant | paper of the developers                                | 2022 |
| Compensating errors                        | Frantar et al., GPTQ     | paper of the developers                                | 2022 |
| Scaling for 4-bit weights                  | Lin et al., AWQ          | paper of the developers                                | 2023 |
| Rotations                                  | Ashkboos et al., QuaRot  | paper of the developers                                | 2024 |
| Learned transforms, comparison with QuaRot | Sun et al., FlatQuant    | paper of the developers                                | 2024 |
| Kernel for 4-bit weights                   | Frantar et al., MARLIN   | paper of the developers                                | 2024 |
| Published gains by batch                   | Kadvani et al.           | preprint, survey of others’ values                     | 2026 |
| Gain and loss with experts in NVFP4        | Beam team, NVIDIA        | technical reports of the developers                    | 2026 |
| Reasoning models in few bits               | Liu et al.               | preprint, code in the same GitHub account as FlatQuant | 2025 |
| Length of answers, training                | Lee et al., ReQAT        | preprint of the developers                             | 2026 |
| Recipes do not transfer                    | Li et al., QDA           | preprint of the developers of a search                 | 2026 |
| Corrupted answers in FP8                   | Llama team, Meta         | technical report of the developers                     | 2024 |

## Further reading

- Xiao et al., *SmoothQuant* (2022), sections 3 and 4: outliers, and why a scale for each channel would help (Xiao et al. 2022).
- Ashkboos et al., *QuaRot* (2024), sections 3 and 4: how a rotation passes through a whole transformer (Ashkboos et al. 2024).
- Frantar et al., *MARLIN* (2024), section 3: how a kernel hides the conversion of 4-bit weights (Frantar et al. 2024).
- Liu et al., *Quantization hurts reasoning?* (2025), sections 3 and 4: many methods on the same reasoning models (Liu et al. 2025h).

## References

- Ashkboos et al. 2024. QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs. https://arxiv.org/abs/2404.00456
- Frantar et al. 2022. GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. https://arxiv.org/abs/2210.17323
- Frantar et al. 2024. MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models. https://arxiv.org/abs/2408.11743
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Kadvani et al. 2026. Twice as Fast, Until It Isn't: Quantized Serving of Mid-Size Open LLMs. https://arxiv.org/abs/2611.04380
- Lee et al. 2026c. ReQAT: Achieving Full-Precision Reasoning Accuracy with 4-bit Floating-Point Quantization-Aware Training. https://arxiv.org/abs/2606.15682
- Li et al. 2026e. QDA: Closed-Loop LLM Quantization Design with Agents. https://arxiv.org/abs/2611.23388
- Lin et al. 2023a. AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration. https://arxiv.org/abs/2306.00978
- Liu et al. 2025, SpinQuant (ICLR). SPINQUANT: LLM QUANTIZATION WITH LEARNED ROTATIONS. https://proceedings.iclr.cc/paper_files/paper/2025/file/e5b1c0d4866f72393c522c8a00eed4eb-Paper-Conference.pdf
- Liu et al. 2025h. Quantization Hurts Reasoning? An Empirical Study on Quantized Reasoning Models. https://arxiv.org/abs/2504.04823
- NVIDIA et al. 2026c. Nemotron 3.5 Super and Lightning: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Models for Agentic AI. https://arxiv.org/abs/2610.38095
- OpenAI et al. 2025. gpt-oss-120b &amp; gpt-oss-20b Model Card. https://arxiv.org/abs/2508.10925
- Spheron 2026, NVFP4 vs MXFP4 guide. nvFP4: NVIDIA's 4-Bit Quantization Format vs MXFP4 on GPU Cloud (2026). https://www.spheron.network/blog/nvfp4-vs-mxfp4-gpu-cloud-4bit-quantization-guide/
- Sun et al. 2024e. FlatQuant: Flatness Matters for LLM Quantization. https://arxiv.org/abs/2410.09426
- Team et al. 2026b. Kimi K3: Open Frontier Intelligence. https://arxiv.org/abs/2607.24653
- Team et al. 2026c. Beam Model Technical Report. https://arxiv.org/abs/2611.26358
- Xiao et al. 2022. SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models. https://arxiv.org/abs/2211.10438
