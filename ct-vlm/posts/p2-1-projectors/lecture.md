# Projectors and Token Compression

Source: https://xserban.github.io/folia/ct-vlm/posts/p2-1-projectors/ · Version 0.27 (2026-12-28) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Hamamci et al. 2024b, Developing the CT-CHAT model], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains the module that connects the encoder of a CT scan with a language model, and what is lost when it passes on fewer tokens than it receives. The lecture assumes Lecture 1.1 on the scan and its tokens, and experience with transformers.*

## Introduction

A model that writes a report from a chest CT joins two networks that were trained apart. The encoder turns the scan into several thousand vectors, the *visual tokens*. The language model expects a sequence of vectors as well, but of another width and usually a much shorter one. Between them stands a small module, the *projector*. It gives the visual tokens the width of the language model, and it decides how many of them arrive.

The module is small in comparison with its neighbours, and its effect is easily overlooked. If it passes on every token, the language model has to read a sequence of perhaps 13,824 visual tokens before it writes the first word. If it passes on fewer, something has to be merged or discarded, and the language model never sees what was lost. Whether this matters depends on the finding. A large collection of fluid survives almost any form of compression. A nodule of a few millimetres may not.

This lecture addresses three questions. What does each kind of projector do to a small finding? What do controlled experiments say about the choice? And if the number of tokens is limited, is it better to show the model a smaller part of the scan, to compress the whole scan, or to find the memory for all tokens?

The lecture builds on Lecture 1.1, which followed a scan to its tokens, and on Lecture 1.2, which described the training of the encoder. The measures F1 and AUROC were explained in Lecture 1.3.

**Running example.** The constructed scan of the series becomes 24 × 24 × 24 = 13,824 tokens, and each of them covers a cube of 16 mm. A nodule of 6 mm in the lower part of the right lung lies entirely inside one of them and fills 2.8% of its volume (see Lecture 1.1 §6). The small pleural effusion on the left, a layer of fluid between lung and chest wall, is at most 12 mm thick but extends over many tokens. The two findings go through the same projectors, and they do not fare equally well.

Two real systems show the choice in practice. CT-CHAT summarises the output of its encoder in 256 vectors [Hamamci et al. 2024b, Developing the CT-CHAT model]. NV-Reason-CT passes all 13,824 tokens to the language model [Myronenko et al. 2026, Section 3.2 Model architecture and volumetric interface].

**Outline.** The background describes what both sides of the projector expect, and how projectors are compared. §1 explains where the number of tokens comes from. §2 and §3 contain the main calculation. It shows what is left of the nodule after averaging, and what a trained query needs in order to find it. §4 treats methods that look at the content of the scan before they merge or discard. §5 examines the largest controlled comparison on 3D CT, and §6 puts the results together into an order of decisions.

**To remember.** What the projector removes, the language model cannot describe. Judge a projector by the smallest finding that the reports have to contain.

## Background

**In short.** The projector stands between an encoder and a language model, and it is trained by the error of the generated reports. Its input is a grid of tokens, each of which belongs to a place in the body. Projectors can be compared only within one study that keeps the encoder, the data, and the language model equal. Many comparisons also cut the scan to the lungs, which needs a second program that outlines them.

### Both sides of the projector

An encoder of the kind described in Lecture 1.1 returns one vector for each patch of the scan. We write $N_v$ for their number. The vectors keep the order of the grid, so each belongs to a known place in the body. Self-attention inside the encoder has mixed them to some degree, and a token also carries information on its surroundings.

The language model reads a sequence of vectors of its own width $d_{\text{model}}$, one for each token of text. A projector has to produce vectors of this width. NV-Reason-CT, for example, maps 864 numbers per token to 2,560 [Myronenko et al. 2026, Section 3.2 Model architecture and volumetric interface]. The results stand in front of the text of the question, and the language model continues the sequence with the report. This arrangement was made popular for photographs by LLaVA (Liu et al. 2023a).

The projector is trained together with the rest, or at least with a part of it. The model predicts each word of the reference report, and the error flows back through the language model into the projector. No other signal tells the projector which tokens matter. If the reports of the training data rarely mention a small nodule, there is little reason for it to preserve one.

**To remember.** A projector learns to keep what helps to predict the words of the training reports.

### Comparisons of projectors

Three habits of the literature are needed to read the results below.

- **The encoder is often fixed.** A frozen encoder is not changed while projector and language model are trained. The comparison then shows how much of the given features a projector can use. It does not show what the encoder would learn if it were trained together with the projector.
- **Reports are scored by findings.** A program reads 18 findings from the generated and from the reference report, and an F1 is calculated for each and averaged (macro F1, see Lecture 1.3 §3). GREEN is a second measure, in which a language model counts the matching statements and the errors of a report. Lecture 4.4 discusses both.
- **Small differences need repetition.** Two trainings of the same model with different random seeds do not reach the same score. A difference between two projectors has to be compared with this variation.

Selection adds one more condition. During training a model is scored repeatedly on the *validation set*, and the best state is kept. Scores on this set are therefore a little too high. This affects all projectors of a study in a similar way, and a comparison between them remains useful, but the numbers are not estimates for new patients.

**To remember.** A comparison of projectors holds for the encoder, the data, and the language model with which it was made.

### Crops and outlines of organs

Some systems cut the scan before the encoder sees it, for example to a box around the lungs. We call this a *crop*. The literature also speaks of a region of interest. To place the box, a program has to find the lungs. A widely used one is TotalSegmentator. On the test set of its developers, its outlines reached a mean Dice score of 0.943 [Wasserthal et al. 2022, Results], taken over 104 structures of the whole body [Wasserthal et al. 2022, 2.2. Data Annotation] and not for the lungs alone. The Dice score measures the overlap of two outlines and is 1 when they are identical. Such an average does not exclude failures in single patients (see §6 and Lecture 2.3, background).

**To remember.** A crop depends on the program that places the box. Ask how often this program fails, because what lies outside the box never reaches the encoder.

## 1. Tokens and their number

**In short.** The number of visual tokens follows from the size of the input and of the patch, before any projector is chosen. A projector can divide this number by a factor r. Fewer tokens mainly shorten the time before the first word of a report and reduce the memory. They hardly shorten the writing itself.

### From the grid to the number

An encoder with cubic patches turns a volume into as many tokens as patches fit into it. The constructed scan gives 13,824. Three quantities decide this number: the part of the body that is shown, the distance between the voxels, and the width of the patch (see Lecture 1.1 §7). A volume twice as large in each direction contains eight times as many tokens, and so does a volume sampled at half the distance.

Encoders that reduce their grid internally return fewer. The Merlin model, a convolutional network for the abdomen, ends with a grid of 7 × 7 × 10 [Wang et al. 2026b, Section 4.2 Astra model development, ‘4.2.2 Model architecture’], which is 490 tokens. A short sequence is not a sign of an efficient connection in such a case. The reduction has only taken place earlier, inside the encoder.

A projector receives $N_v$ tokens and returns

$$
M = \frac{N_v}{r},
$$

where $r$ is the *compression factor*. With $r = 1$ all tokens are kept.

**Three factors.** If 2 × 2 × 2 neighbouring tokens become one, 1,728 of the 13,824 tokens remain, and each covers a cube of 32 mm. With $r = 27$ there are 512 tokens of 48 mm, and with $r = 64$ there are 216 tokens of 64 mm . A cube of 64 mm contains a good part of a lobe of the lung.

> **Calculation.** Output tokens and their width: r = 8: 13,824 ÷ 8 = 1,728 tokens of 2 × 16 = 32 mm; r = 27: 13,824 ÷ 27 = 512 tokens of 48 mm; r = 64: 13,824 ÷ 64 = 216 tokens of 64 mm

**To remember.** Before you choose a projector, calculate the number of tokens from extent, spacing, and patch. Then calculate how wide a cube each remaining token covers after compression.

### The gain from fewer tokens

A long sequence costs memory and time. In one measurement with a language model of 8 billion parameters, 216 tokens in place of 13,824 reduced the time to read the input from 371.5 to 11.8 ms [Liang et al. 2026c, Table 8], by 97%, but the time for a whole report only from 1.84 to 1.43 s [Liang et al. 2026c, Table 8], by 22% , and Lecture 2.4 explains why.

> **Calculation.** Savings with 216 in place of 13,824 tokens: Reading the input: 1 − 11.8 ÷ 371.5 = 97%; Whole report: 1 − 1.43 ÷ 1.84 = 22%

On a small GPU with 24 GB, the full sequence did not fit at all [Liang et al. 2026c, Efficiency]. Whether compression is necessary is therefore first a question of the available machine. It is worth asking what is lost only after it is clear what is gained.

Visual tokens in published systems

The first number is the output of the encoder, and the second is what the language model receives.

| System                                | From the encoder                                                                         | To the language model                                                                                                             | Way                                            |
|:--------------------------------------|:-----------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------|
| NV-Reason-CT (Myronenko et al. 2026)  | 13,824                                                                                   | 13,824 [Myronenko et al. 2026, Section 3.2 Model architecture and volumetric interface]                                           | each token mapped by itself                    |
| ULTRA-VLM (Yu et al. 2026)            | 27,000 [Yu et al. 2026, Section 3.3 Report Generation]                                   | 3,375 [Yu et al. 2026, Section 3.3 Report Generation], and one for the whole scan [Yu et al. 2026, Section 3.3 Report Generation] | 2 × 2 × 2 tokens joined                        |
| M3D (Bai et al. 2024)                 | 2,048 [Bai et al. 2024, Section 6.1 Implementation Details]                              | 256 [Bai et al. 2024, Section 6.1 Implementation Details]                                                                         | averages over the grid                         |
| CT-CHAT (Hamamci et al. 2024b)        | 13,824 (from its patches, see Lecture 1.1 §7)                                            | 256 [Hamamci et al. 2024b, Developing the CT-CHAT model]                                                                          | learned queries                                |
| Astra (Wang et al. 2026b)             | 490 [Wang et al. 2026b, Section 4.2 Astra model development, ‘4.2.2 Model architecture’] | 32 [Wang et al. 2026b, Section 4.2 Astra model development, ‘4.2.2 Model architecture’]                                           | learned queries                                |
| MS-VLM (Lee et al. 2024)              | features of single slices                                                                | 32 [Lee et al. 2024, Section 3.3 Implementation Details, ‘3.3.2 Training Details’]                                                | learned queries                                |
| RadFM (Wu et al. 2023a)               | depends on the image                                                                     | 32 [Wu et al. 2023a, Section 3.3 Training Procedure, ‘3.3.1 Training Details’]                                                    | learned queries                                |
| MedGemma 1.5 (Sellergren et al. 2026) | up to 85 slices                                                                          | 21,760 [Sellergren et al. 2026, Section 2.3 Preprocessing, ‘2.3.1 Preprocessing of Volumetric Images’]                            | tokens of each slice, no merging across slices |

The numbers range from 32 to more than 20,000. The systems also differ in data, encoder, and language model, so the table does not show which number is better.

**To remember.** Do not take the number of visual tokens from another system as a target. Published systems for 3D CT differ by a factor of several hundred, and the table does not show which number is better.

**To remember.** Compression saves memory and the time before the first word. Find out whether you need this saving before you accept a loss.

## 2. Projectors that keep the grid

**In short.** The simplest projector maps every token by itself and keeps them all. The simplest compression replaces each block of neighbours by its average. A finding that fills one token of eight is then left with one eighth of its strength, while a finding that extends through the whole block is left almost unchanged. Joining the neighbours into one long vector loses nothing at first, but the following layer grows with the size of the block.

### A map for each token

The projector of LLaVA-1.5 is a network of two layers [Liu et al. 2023b, Section 3.3 Scaling the Data and Model, ‘MLP vision-language connector’] that is applied to each token separately. We call it the *uncompressed projector*. It changes the width of the vectors and nothing else. The number of tokens, their order, and the content of each remain separate, and a nodule in one token is still a nodule in one token. All other projectors are best compared with this one, because the difference shows what compression costs.

**To remember.** The uncompressed projector changes only the width of the tokens. If all else is equal, what another projector loses in comparison with it is the cost of compression.

### Averages over neighbours

Compression can use the fact that neighbouring tokens often show the same tissue. The grid is divided into blocks of $r = r_x r_y r_z$ tokens, and each block becomes one output token. If the output token is the mean of the block, this is mean pooling, or average pooling. It has no parameters of its own, and the output still forms a grid, so that the place of each token remains known. Figure 1 shows what happens to a single marked token in this and in three other kinds of projector.

**Figure 1.** One layer of 16 × 16 visual tokens with a single marked token, and the output of four kinds of projector. The average weakens the token, joining keeps it in a longer vector, and a query finds it only if it has learned to score it far above the others. *Try:* choose the projector, then change the size of the block or the score of the marked token. *Simplified:* each token is a single number, chosen by us, and blocks are flat, so that a block of 2 × 2 tokens stands for 2 × 2 × 2 in a scan.

**To remember.** Mean pooling has no parameters of its own, and its output is still a grid. Look for its cost in findings that occupy a single token.

### The nodule and the effusion in an average

Suppose that the encoder has recognised the nodule. It has written the value 1 into some direction of the one token that contains it, and 0 into the same direction of all other tokens. The language model would have to read this value.

**The nodule.** After an average over 8 tokens the value is 1/8, and after an average over 64 tokens it is 1/64 . The volumes tell the same story. The nodule fills 2.8% of a token of 16 mm, 0.35% of a block of 32 mm, and 0.043% of a block of 64 mm .

> **Calculation.** One marked token in an average: 8 tokens: (1 + 7 × 0) ÷ 8 = 1/8; 64 tokens: 1/64, or 1.6%

> **Calculation.** Share of the volume that the nodule fills: 16 mm: 113 ÷ 4,096 = 2.8%; 32 mm: 113 ÷ 32,768 = 0.35%; 64 mm: 113 ÷ 262,144 = 0.043%

**The effusion.** The layer of fluid is about one token thick, and it extends over many centimetres in the two other directions. A block of 2 × 2 × 2 tokens at the back of the left lung contains four marked tokens, and its average is 1/2. In a block of 4 × 4 × 4 tokens it is 1/4 . In addition, many neighbouring blocks show the same.

> **Calculation.** A layer of marked tokens in an average: The layer is one token thick and fills the block in the two other directions; Block of 2 × 2 × 2: 4 of 8 tokens = 1/2; Block of 4 × 4 × 4: 16 of 64 tokens = 1/4

An average thus divides a finding by the number of tokens in the block, and multiplies it by the number of tokens that the finding occupies. A nodule has only one. For a finding that fills the whole block, such as a lung filled with fluid, nothing is lost.

A small value is not necessarily an unreadable one. If all other tokens carried exactly 0, the language model could multiply 1/64 by 64. The limit is set by the variation of the other tokens, which we call *noise* here. It includes vessels, small scars, and everything else that moves the same direction a little. An average reduces independent noise as well, by the factor $1/\sqrt{r}$. The ratio of signal to noise therefore falls by $\sqrt{r}$ and not by $r$: to 1/2.8 for 8 tokens, and to 1/8 for 64 . For a block of 8, the value of the finding thus falls to 1/8 and its ratio to the noise only to 1/2.8, because the noise falls as well. The first number matters if the network behind the projector cannot amplify a small value, and the second if noise is the only limit.

> **Calculation.** Nodule against noise in an average: Signal: 1/r. Noise of r independent values: 1/√r. Ratio: 1/√r of the original ratio; r = 8: 1/2.8. r = 64: 1/8

**To remember.** An average over $r$ tokens leaves $1/r$ of a finding that occupies one of them. It is safe for findings that fill whole blocks. For all others, calculate what remains.

### Neighbours joined into one vector

The values of a block need not be mixed. ULTRA-VLM joins 2 × 2 × 2 tokens into one vector that is eight times as long [Yu et al. 2026, Section 3.3 Report Generation], and a small network then maps it to the width of the language model. The nodule keeps its own place in the long vector. Whether it survives is now decided by the network, which has to compress the long vector and learns from the reports what to keep.

A third variant, TokenPacker, starts from a coarse grid and lets each coarse token collect details from the fine tokens of its own region by attention [Suprijadi et al. 2026, Section 2.2 Vision-Language Projectors, ‘2.2.1 Grid-Based Projectors’] (Li et al. 2024a). The output is again a grid, but the weights inside a block can differ. It stands between the average and the queries of §3.

The parameters of joined tokens

The first layer after joining has an input that is $r$ times as long as a token. In the comparison of §5, this projector had, with the encoder Primus, 39.4 million parameters at $r = 8$ and 369.2 million at $r = 64$ [Suprijadi et al. 2026, Section 4.2 Impact of Token Compression], 9.4 times as many , and its results fell more than those of the others. The authors suspected the size. They also tried to train the projector alone for a longer time at the beginning, and this did not help [Suprijadi et al. 2026, Section 4.2 Impact of Token Compression]. That the reports are too few for so many parameters is a plausible explanation, but it was not tested.

> **Calculation.** Growth of the parameters: 369.2 ÷ 39.4 = 9.4

**To remember.** If you join tokens, keep the blocks small, because the first layer grows with the size of the block. In the one study described here, joining also lost more than the other projectors.

**To remember.** A projector that keeps the grid keeps the place of every output token. To judge what it does to a small finding, ask whether the tokens of a block are averaged, joined, or weighted.

#### Signal and noise in an average (research level)

The factor $\sqrt{r}$ holds for noise that is independent from token to token. Let each of the $r$ values have variance $\sigma^2$ and each pair the correlation $\rho$. The variance of the mean is

$$
\operatorname{Var} = \sigma^2\,\frac{1 + (r-1)\rho}{r}.
$$

Neighbouring tokens of a scan are correlated, because they show the same tissue and because self-attention has mixed them. With $r = 8$ and $\rho = 0.5$, the noise falls only to 0.75 of its value, and the ratio of signal to noise to 1/6 . In this model the ratio falls to a value between $1/\sqrt{r}$ and $1/r$ of the original one. The correlation of 0.5 is our choice, and we know of no published value for an encoder of CT.

> **Calculation.** Correlated noise: Variance of the mean of r values with correlation ρ: (1 + (r − 1)ρ) ÷ r; r = 8, ρ = 0.5: 4.5 ÷ 8 = 0.56, so the noise falls to 0.75; Ratio of signal to noise: (1/8) ÷ 0.75 = 1/6

Two effects are missing from the calculation. First, the encoder may have spread the information on the nodule to its neighbours, so that more than one token of the block carries it. This makes the average less harmful. Second, a token has many directions, and the network after the average can suppress those that carry mainly noise. A test with a real encoder would be simple, and §8 describes it.

**To remember.** For correlated tokens the loss is larger than $1/\sqrt{r}$. Take $1/r$ as the careful estimate.

## 3. Projectors with queries

**In short.** Learned queries collect information from all tokens by attention, and their number is free. A query can therefore pick out a single token, which an average cannot. But it has to give this token a much higher score than the others. With 13,824 tokens the difference in the exponent must reach 9.5 before the nodule receives half of the weight. The output of the queries has no spatial order, so the place of a finding has to be carried in the vectors themselves.

### Learned queries

A learned query is a vector that is trained like a weight and is the same for every scan. A projector with $L$ queries computes one attention layer in which the queries ask and the visual tokens answer. Each query returns a weighted sum of all tokens, so that $L$ vectors leave the projector, whatever the size of the scan. A single layer of this kind is an attention pool. The Perceiver resampler, used in Flamingo for photographs (Alayrac et al. 2022), repeats the step several times and also lets the queries exchange information [Suprijadi et al. 2026, Section 2.2 Vision-Language Projectors, ‘2.2.2 Query-Based Projectors’].

The number of output tokens is now independent of the grid. Where the average has weights fixed in advance, the query has weights that depend on the content of the scan.

**To remember.** The weights of an average are fixed in advance, and those of a query depend on the content of the scan. Ask of every projector with queries what its attention has learned to select.

### The margin for one token

The question of §2 returns: how much of the nodule arrives? Let one query have the score $s_j$ for token $j$. Its weights are the softmax of the scores. We assume that the token of the nodule scores higher than all others by the same amount $\Delta$, the *margin*, and that all others score equally. The weight of the nodule among $n$ tokens is then

$$
a = \frac{e^{\Delta}}{e^{\Delta} + n - 1}.
$$

With $\Delta = 0$ the query is an average, and $a = 1/n$. To reach half of the weight, $e^{\Delta}$ has to equal the number of the other tokens.

**The nodule among all tokens.** Half of the weight needs a margin of 4.1 among 64 tokens, of 7.1 among the 1,221 tokens that lungs of 5 litres fill (see Lecture 1.2 §3), and of 9.5 among all 13,824 . A margin of 5 looks large and gives the nodule 70% of the weight among 64 tokens. Among all tokens it gives 1.1% . This is still 150 times the share of 0.007% in an average over the whole scan. As in §2, the ratio to independent noise falls less than the value. At a margin of 5, the query keeps 78% of it over the whole grid, more than an average over 8 tokens . Half of the weight is thus a strict condition.

> **Calculation.** Margin for half of the weight: exp(Δ) = number of the other tokens, so Δ = ln(n − 1); 64 tokens: ln 63 = 4.1; 1,221 tokens: ln 1,220 = 7.1; 13,824 tokens: ln 13,823 = 9.5

> **Calculation.** Weight at a margin of 5: exp(5) = 148; 64 tokens: 148 ÷ (148 + 63) = 70%; 13,824 tokens: 148 ÷ (148 + 13,823) = 1.1%

> **Calculation.** Nodule against noise for a query: Weight a on the nodule, the rest spread evenly over n − 1 tokens. Ratio: a ÷ √(a² + (1 − a)² ÷ (n − 1)) of the original; 13,824 tokens, margin 5, a = 0.0106: 0.78. Average over 8 tokens: 1/√8 = 0.35; Margin with the same ratio as this average: ln √(13,823 ÷ 7) = 3.8

The margin grows only with the logarithm of the number of tokens. A tenfold sequence costs 2.3 more, which a trained network can provide . The difficulty is rather that it has to *learn* the margin. A query that is to find nodules needs many reports in which a nodule changes the words, and it learns nothing about a rare finding that hardly occurs. An average needs no learning, and it treats a finding that nobody mentioned like any other.

> **Calculation.** What the margins mean: Tenfold number of tokens: ln 10 = 2.3 more; Margin 9.5: exp(9.5) = 13,400, about the number of tokens

Figure 2 shows both kinds of projector for any number of tokens.

**Figure 2.** What is left of one marked token, for blocks of 8 tokens up to the whole grid of 13,824. The average loses it in proportion to the number of tokens. The query keeps it up to a number that depends on its margin, and then loses it as well. The thin line shows the ratio of signal to noise after an average, which falls more slowly. *Try:* raise the margin until the query keeps half of the token over the whole grid, or let the finding occupy more tokens. *Simplified:* all other tokens have the same score, the noise is independent, and no information has been spread between tokens.

**To remember.** A query can find one token among many, if training has given it a sufficient margin. An average cannot, but it does not depend on what the training reports mentioned.

### The place of a finding after the queries

The $L$ output vectors come in the order of the queries and not of the body. Query 17 may have looked at the right lung in one patient and at the heart in another. Whether “right” can still be read depends on what the tokens carried. If the encoder wrote the position into the token of the nodule, the query passes it on with the same weight as the rest. If the position was only implied by the place in the sequence, it is gone. Lecture 2.2 treats this in detail, and also what the language model can do with a grid that keeps its order.

**To remember.** Queries give up the order of the grid. The place of a finding survives only if the token itself contains it.

### Two systems with opposite answers

CT-CHAT and NV-Reason-CT read chest CT with encoders that return the same number of tokens, and they made opposite choices.

CT-CHAT has 256 learned queries in one attention layer, followed by a network of two layers [Hamamci et al. 2024b, Developing the CT-CHAT model]. It reduces 13,824 tokens by a factor of 54 . Its authors give two reasons. The sequence stays within what the language model can read [Hamamci et al. 2024b, Developing the CT-CHAT model], and attention directs the model to the important features [Hamamci et al. 2024b, Developing the CT-CHAT model]. The first is a property of the design. The second is an expectation, and the calculation above states its condition.

> **Calculation.** Reduction in CT-CHAT: 13,824 ÷ 256 = 54

NV-Reason-CT maps every token by itself and keeps the whole grid [Myronenko et al. 2026, Section 3.2 Model architecture and volumetric interface]. Its authors argue that pooling can reduce the spatial detail [Myronenko et al. 2026, Section 1 Introduction], and they give the language model the three coordinates of each token. The price is a long sequence in every training step.

NV-Reason-CT reaches the higher scores for its reports (see Lecture 4.4 §3), but this does not decide the question. The two systems have different encoders. CT-CHAT keeps its encoder fixed [Hamamci et al. 2024b, Developing the CT-CHAT model], while NV-Reason-CT trains encoder, projector, and language model together [Myronenko et al. 2026, Section 3.6 Supervised fine-tuning]. Training data and language model differ as well. The authors of NV-Reason-CT say themselves that separate experiments are needed to isolate the contribution of the spatial interface [Myronenko et al. 2026, Section 6 Limitations]. §5 looks at a study that changed the projector alone.

**To remember.** Queries make the number of tokens independent of the size of the scan and rely on trained attention, as in CT-CHAT. Keeping all tokens, as in NV-Reason-CT, costs a long sequence. The published comparison of the two systems does not tell which decision was better.

#### Margins for scattered scores and larger findings (research level)

Two assumptions of the calculation can be relaxed. First, the scores of the other tokens scatter. If they are normally distributed with standard deviation $\sigma$, the mean of $e^{s}$ is larger by the factor $e^{\sigma^2/2}$, and the necessary margin, measured from the mean score, rises by $\sigma^2/2$. For $\sigma = 2$ it is 11.5 over the whole grid . Vessels, scars, and other structures that resemble a nodule are what makes the scores scatter.

> **Calculation.** Margin with scattered scores: Mean of exp(s) for normally distributed s with standard deviation σ: exp(σ²/2); σ = 2: the margin rises by 2² ÷ 2 = 2.0, from 9.5 to 11.5

Second, a finding can occupy $k$ tokens. It then receives half of the weight at

$$
\Delta = \ln\frac{n-k}{k}.
$$

With 8 tokens the margin over the whole grid is 7.5, and with 100 tokens, as for a small effusion, it is 4.9 . The number of 100 is our choice. Large findings are thus easier for queries as well as for averages.

> **Calculation.** Several marked tokens: Δ = ln((n − k) ÷ k); k = 8 of 13,824: ln 1,727 = 7.5; k = 100 of 13,824: ln 137 = 4.9

The calculation describes one query with one attention head. A projector with 256 queries and several heads has many attempts, and one successful query is enough. It also contains value matrices that can enlarge the direction of the nodule after the attention. The margin is therefore a condition for a *selective* query, and not a limit for what a projector can achieve.

**To remember.** The margin grows with the scatter of the other scores and shrinks with the size of the finding. It is an estimate of the difficulty, not a proof of failure.

## 4. Merging and pruning by content

**In short.** Blocks of a grid cut through organs. The method ORCA merges only similar neighbours and also writes the position of each merged region into its token. In its authors’ own experiments, the merging kept more contrast than an average with most encoders, but not with CT-CLIP. With two of three chest encoders, the written position made the location readable after a plain average as well, as long as 216 tokens were kept. With 27 tokens it helped the average much less. In reports and questions with 216 tokens, neither ORCA nor a plain average was better throughout. Pruning keeps some tokens and discards the others. It has been tested mostly on questions and with measures that count words, so its effect on small findings is unknown.

### Merging within organs

A block of the grid at the border of the lung contains lung, chest wall, and perhaps fluid. Its average describes none of them. ORCA replaces the fixed blocks by regions that follow the content (Liang et al. 2026c). It starts with every token as its own region and repeatedly merges two neighbours. It chooses those whose features and whose organs are most similar [Liang et al. 2026c, ORCA: ORgan-Centroid Aggregation, ‘Organ guidance’], until the wanted number is reached. The organs come from TotalSegmentator, but a region may still cross the border of an organ [Liang et al. 2026c, ORCA: ORgan-Centroid Aggregation, ‘Organ guidance’]. Each region then becomes the mean of its tokens. Nothing is trained.

The regions no longer form a grid, and their order says little about the place. ORCA therefore calculates the centre of each region and appends its coordinates to the token [Liang et al. 2026c, ORCA: ORgan-Centroid Aggregation, ‘Centroid position encoding’]. This second step is independent of the first, and it could be added to any other method. The two should therefore be judged separately. The first also needs an outline of the organs, which can be wrong for the patient at hand (see §6).

**To remember.** When a method merges by content and also writes a coordinate, ask which of the two steps brings its gain. Ask also what happens if the outline of the organs is wrong.

### What the features still contain

The authors trained small networks to read quantities from the compressed tokens (probes, see Lecture 1.3 §2). The quantities were measured from outlines of organs. Density stands, for example, for the calcium in the wall of the aorta, and location for the position of the heart. The table shows $R^2$, the share of the variation that is explained. It is 1 for a perfect reading and 0 for none. All rows use CT-RATE, and the compressed ones 216 tokens, a compression by 64. The small network was trained three times. The two encoders are COLIPRI and CT-CLIP.

| Tokens                                                | COLIPRI: density                    | COLIPRI: location | CT-CLIP: density                    | CT-CLIP: location |
|:------------------------------------------------------|:------------------------------------|:------------------|:------------------------------------|:------------------|
| Average over the grid                                 | 0.865 [Liang et al. 2026c, Table 7] | 0.247             | 0.570 [Liang et al. 2026c, Table 7] | 0.529             |
| Average over the grid, with coordinate                | 0.876 [Liang et al. 2026c, Table 7] | 0.668             | 0.601 [Liang et al. 2026c, Table 7] | 0.663             |
| ORCA, with coordinate                                 | 0.913 [Liang et al. 2026c, Table 7] | 0.677             | 0.586 [Liang et al. 2026c, Table 7] | 0.645             |
| All 13,824, with coordinate, read by a larger network | 0.930 [Liang et al. 2026c, Table 7] | 0.773             | 0.611 [Liang et al. 2026c, Table 7] | 0.661             |

The table separates the two steps of ORCA.

**Merging and density.** With COLIPRI, ORCA keeps the density better than an average that has the same coordinate, 0.913 against 0.876. With CT-CLIP it does not. The average is ahead by 0.015, which is within the variation between trainings. The study contains three more encoders, one for the chest (BTB3D) and two for the abdomen. With each of them ORCA kept more density than the average with a coordinate, for example 0.436 [Liang et al. 2026c, Table 7] against 0.369 [Liang et al. 2026c, Table 7] with BTB3D and 512 tokens. Merging by content is thus often better for contrast, and one of the five encoders shows that it need not be.

**The coordinate and location.** With both encoders of the table the coordinate makes the difference. With COLIPRI it raises $R^2$ by 0.42, and the merging adds 0.01 . This holds for 216 tokens. With only 27 tokens of COLIPRI, the coordinate alone is not sufficient, and ORCA reached 0.622, against 0.489 for the average with a coordinate [Liang et al. 2026c, Table 10]. Each block of the average is then so large that its centre says little about the organs in it. This reason is ours. With the weak encoder BTB3D, the average with a coordinate stayed behind ORCA at every number of tokens tested, and most clearly at 27. There it reached about 0.18, and ORCA 0.564 [Liang et al. 2026c, B.2 Centroid encoding].

> **Calculation.** Location with COLIPRI, R² with 216 tokens: Average 0.247, with coordinate 0.668: gain 0.42; ORCA 0.677: further gain 0.01

The low value of 0.247 is not caused by compression, because all 13,824 tokens without a coordinate give only 0.252 [Liang et al. 2026c, Table 3]. The small network does not know the order of the tokens, and COLIPRI does not write the place clearly into them, whereas CT-CLIP does so to a larger degree. The last row of the table shows what all tokens give with a coordinate. For COLIPRI the location is then read with 0.773, better than after any compression. This row alone was read by a larger network, but that probably explains little of the lead, because the authors describe COLIPRI as insensitive to the size of this network [Liang et al. 2026c, B.2 Centroid encoding].

For the 18 findings of CT-RATE the probes show no difference with COLIPRI. The AUROC was 0.848 with all tokens [Liang et al. 2026c, Table 3] and 0.850 to 0.852 with 27 or 216, whether averaged or merged. Whether a finding is present somewhere can be read from few tokens. This includes the label for lung nodules, but it does not say how large the nodules were. With BTB3D, in contrast, ORCA raised the AUROC by 0.097 over the plain average [Liang et al. 2026c, Ablation study, ‘Disease saturation’] with 512 tokens. The authors explain this by the training of BTB3D, which used no reports.

**To remember.** Writing the coordinate into a plain average is simple, and with 216 tokens it brought almost all of the gain in location with two of three chest encoders. Test regions that follow the content if you keep only a few dozen tokens or if your encoder is weak. Whether they also keep more contrast depends on the encoder.

### The effect on reports

The same study trained the language model Llama-3.1-8B on the compressed tokens of COLIPRI, once for each setting. It scored the reports by GREEN and by the F1 of the 18 findings. It also let the model choose between answers to questions on the position of organs.

A second study by the same group repeated the comparison with 216 tokens, three encoders, and up to four language models (Liang et al. 2026b). Its averages apparently carry no coordinate, like those of the first study in the table below. The paper does not say so, and we infer it from the length of the tokens. The tokens of ORCA are 24 numbers longer than those of the average [Liang et al. 2026b, Table 7], which is the length of the coordinate [Liang et al. 2026c, ORCA: ORgan-Centroid Aggregation, ‘Centroid position encoding’] in the first study. The averages are exactly as long as the tokens of the encoder itself [Liang et al. 2026c, Table 1], 768 numbers with COLIPRI. In every row of the table, ORCA is thus compared with an average that lacks both of its ideas. The table puts the two studies side by side. In each pair of numbers, the average stands first and ORCA second. Location is the share of right answers to the questions on the position of organs. The last column names the better method, first by GREEN and then on location.

| Encoder                      | Language model | GREEN                                                      | Location                                    | Ahead            |
|:-----------------------------|:---------------|:-----------------------------------------------------------|:--------------------------------------------|:-----------------|
| **First study, 27 tokens**   |                |                                                            |                                             |                  |
| COLIPRI                      | Llama-3.1-8B   | 0.259, 0.313 [Liang et al. 2026c, Text generation results] | 60.1%, 67.5% [Liang et al. 2026c, Table 11] | ORCA, ORCA       |
| **First study, 216 tokens**  |                |                                                            |                                             |                  |
| COLIPRI                      | Llama-3.1-8B   | 0.319, 0.329 [Liang et al. 2026c, Table 6]                 | 64.9%, 72.1% [Liang et al. 2026c, Table 6]  | ORCA, ORCA       |
| **Second study, 216 tokens** |                |                                                            |                                             |                  |
| COLIPRI                      | Llama-3.1-8B   | 0.33, 0.35 [Liang et al. 2026b, Table 10]                  | 67%, 72% [Liang et al. 2026b, Table 11]     | ORCA, ORCA       |
| COLIPRI                      | MedGemma-27B   | 0.23, 0.27                                                 | 72%, 65%                                    | ORCA, average    |
| CT-CLIP                      | Llama-3.1-8B   | 0.31, 0.30 [Liang et al. 2026b, Table 10]                  | 68%, 67% [Liang et al. 2026b, Table 11]     | average, average |
| CT-CLIP                      | MedGemma-27B   | 0.16, 0.19                                                 | 67%, 61%                                    | ORCA, average    |
| BTB3D                        | Llama-3.1-8B   | 0.25, 0.30 [Liang et al. 2026b, Table 10]                  | 55%, 61% [Liang et al. 2026b, Table 11]     | ORCA, ORCA       |
| BTB3D                        | MedGemma-27B   | 0.14, 0.14                                                 | 53%, 67%                                    | equal, ORCA      |

**Location.** In the second study, each method led in three of the six comparisons, although apparently only ORCA had a coordinate. The result varied with the encoder. With CT-CLIP, whose tokens contain the place already to some degree, the average was ahead with both language models. With the weakest encoder, BTB3D, ORCA was ahead with both. With COLIPRI the order reversed with the language model. The order of the tokens may explain why averages can do well here. The authors note that a language model can read the location because it receives the tokens in order [Liang et al. 2026b, Section 5.3 Robustness to the readout], whereas a small network that ignores the order cannot. That this helps the averages in particular, because their order is that of a regular grid, is our inference.

The first study also tested an average *with* a coordinate. With 216 tokens the coordinate raised it from 64.9% to 70.1% [Liang et al. 2026c, Table 11], close to the 72.1% of ORCA. With 27 tokens it raised it only from 60.1% to 61.5% [Liang et al. 2026c, Table 11], against 67.5% for ORCA. This agrees with the probes.

**GREEN.** In the first study, the clearest difference is the one at 27 tokens, 0.054. Random numbers in place of the tokens gave 0.226 [Liang et al. 2026c, Text generation results] in the same study. The differences at 216 tokens are at most 0.05 in the table, and they need a scale. When the language model received the scan of another patient, GREEN fell only to 0.29 [Liang et al. 2026b, Table 2], from 0.31 with the right scan . In this study, GREEN thus depended only a little on whose scan the model received. Because each setting was trained only once, a difference of 0.01 or 0.02 cannot be told apart from the variation between trainings. The study used two more language models for reports. With Llama-3.3-70B, ORCA was ahead by up to 0.03. With Gemma-3-27B the difference ran from −0.06 with CT-CLIP to +0.06 with COLIPRI [Liang et al. 2026b, Table 10], but the authors state that GREEN scores the reports of this model unstably [Liang et al. 2026b, D.3 Downstream scores per backbone]. These values already come from reports that were generated again with an instruction on style [Liang et al. 2026b, D.3 Downstream scores per backbone], and the authors rely on the F1 for this model.

> **Calculation.** GREEN with the right scan, second study, Llama-3.1-8B: Mean of nine variants: (0.25 + 0.30 + 0.33 + 0.35 + 0.31 + 0.30 + 0.32 + 0.31 + 0.32) ÷ 9 = 0.31

**F1.** The F1 of the findings hardly separates the methods. In the first study all lay within 0.02, and at times in another order [Liang et al. 2026c, Text generation results]. With 216 tokens the average had 0.475 and ORCA 0.470. In the second study the difference was at most 0.03.

All of these results come from the authors of the method, on CT-RATE, with one training for each setting, and in both studies the best state of each training was chosen on the data on which it was scored, in the first [Liang et al. 2026c, A.3 Implementation details, ‘Text generation’] as in the second [Liang et al. 2026b, C.2 Implementation details]. No row shows reports written from all 13,824 tokens. The questions asked for the position of whole organs. Whether a written report names the right place of a *finding* was not measured in either study.

**To remember.** In its authors’ tests, ORCA had its clearest lead in GREEN with only 27 tokens, and in the questions on location with the weakest encoder. With 216 tokens, the better method changed with the encoder, the language model, and the measure.

### Pruning

Pruning in its pure form selects tokens and discards the rest. The selected ones remain unchanged, so nothing is diluted. The loss is concentrated in the discarded ones, and it is final: what was visible only in a removed region is gone for all later steps [Liang et al. 2026c, Introduction]. Everything depends on the rule of selection. Most rules use attention. FastV, developed for photographs, found that attention to visual tokens is very inefficient in the deep layers [Chen et al. 2024d, Abstract] of a language model and discards many of them there.

MedPruner adapts the idea to volumes (Liu et al. 2026c). It first removes slices that resemble the last kept one, and then keeps in each slice the tokens to which the encoder pays most attention. The other tokens of a kept slice are merged into further tokens, which are passed on as well [Liu et al. 2026c, Section 2.3 Dynamic Information Nucleus Selection], so that only the removed slices are lost completely. In its authors’ own tests with the model MedGemma 1.5, it kept fewer than 5% of the tokens without a loss [Liu et al. 2026c, Abstract] on its three benchmarks. The authors explain that the attention of this model is concentrated on very few tokens [Liu et al. 2026c, Section 3.2 Comparison Results]. With another model it kept about 52% [Liu et al. 2026c, Section 3.2 Comparison Results].

There are two reasons for caution. The first is what was tested. The benchmarks were questions with short answers and the reports of AMOS-MM, mostly on abdomen and pelvis, scored by exact answers and by the overlap of words [Liu et al. 2026c, Section 3.1 Experiment Setting]. A similar study with chest reports from CT-RATE, MedARC, also scored them by overlap of words and similarity of text [Zhu et al. 2026a, Table 1]. Such measures barely notice a missing nodule. If a model answers equally well after 95% of the image was removed, the test may also have been answerable without much of the image.

ORCA’s authors tested the second step of MedPruner on CT-RATE, without the filter of slices, and with the other tokens folded into the kept ones [Liang et al. 2026c, A.4 Baseline adaptations, ‘MedPruner-DINS’]. The result has two sides. With 216 tokens, its reports scored as well as those of the average, 0.317 in GREEN and 0.483 in F1 [Liang et al. 2026c, Table 6] against 0.319 and 0.475, and with 27 tokens its GREEN was higher, 0.288 against 0.259. In the questions on location, however, it was right in 52.7% of the cases with 216 tokens [Liang et al. 2026c, Table 6], against 64.9% for the average. None of the three measures shows whether small findings were lost.

The second reason follows from the rule itself.

**The nodule and the slice filter.** MedPruner removes a slice if its mean absolute difference from the last kept slice [Liu et al. 2026c, Section 2.2 Inter-slice Anchor-based Filtering] is below a limit, set to 0.05 [Liu et al. 2026c, Section 3.1 Experiment Setting]. In the constructed scan the nodule covers at most 28 mm² of a slice of 384 × 384 mm, 0.02% of its area. With a window from −1,000 to 1,000 HU, its contrast to the lung of 890 HU is 0.445 of the range. Its appearance then changes the mean difference by less than 0.0001 on a scale from 0 to 1 . The filter cannot react to it. The slices with the nodule are kept only if something larger changes at the same level. The window and the scale from 0 to 1 are our assumptions, because the paper does not state them. The conclusion does not depend on the scale. Even from 0 to 255 the change would be 0.02 and stay below the limit.

> **Calculation.** The nodule in the slice filter: Area: π × 3² = 28 mm² of 384 × 384 = 147,456 mm², or 0.019%; Contrast: 890 of 2,000 HU = 0.445; Change of the mean difference: 0.00019 × 0.445 = 0.00009; On a scale from 0 to 255: 0.00009 × 255 = 0.02

Rules that look at the question can do better for questions. Photon selects tokens according to the instruction [Fang et al. 2026, Section 1 Introduction]. A report has no such question. Every region of the scan is asked for, and a rule cannot know in advance which one contains the surprise. What happens to the positions of the tokens that remain is a subject of Lecture 2.2.

**To remember.** Pruning keeps the selected tokens separate and removes or merges the others, by a rule that can be wrong for the patient at hand. Before using it for reports, test it on small findings and not on the overlap of words.

## 5. A controlled comparison

**In short.** One study changed encoder, projector, compression, and language model one at a time, with three trainings for each setting. Good and weak encoders differed by 0.15 to 0.16 in F1, and projectors by much less. For the good 3D transformer, every compressed projector stayed below the uncompressed one. For the good 2D encoder this was not so on chest CT. The encoders were never trained together with the projectors, so the results show how fixed features are used.

### The design of the study

The study by Suprijadi and colleagues, titled *Resolution Meets Reduction*, is the largest one on this question among the held papers, which are the publications collected for this series (Suprijadi et al. 2026). It generates reports for CT-RATE and for the data set of the Merlin model, which contains abdominal scans. It compares four encoders, the uncompressed projector and five compressing ones, compression factors up to 64, and five language models. The score is the macro F1 of 18 findings for CT-RATE and of 30 for the abdomen, both read from the reports by a program.

The conditions decide how the numbers may be used.

- The encoder is fixed [Suprijadi et al. 2026, Section 2.1 Overall Architecture], and the projector is trained together with the language model.
- All comparisons with the uncompressed projector used cropped scans [Suprijadi et al. 2026, Section 3.5 Experiment Design, ‘3.5.2 Token Compression’], cut to the lungs for CT-RATE and to the body for the abdominal data. Whole scans were tested only with the five compressing projectors at the smallest factor (§6). All these comparisons used one language model, a small one of 2 billion parameters [Suprijadi et al. 2026, Section 3.3 Training Setup]. The other language models were tested only with one projector and input for each pair of encoder and data set.
- The comparisons use the *validation set*, for CT-RATE 1,530 reports [Suprijadi et al. 2026, Section 3.1 Datasets], on which the best state of each training was also chosen.
- Each value is the mean of three trainings with different seeds [Suprijadi et al. 2026, Section 3.5 Experiment Design].
- The settings of the training were tuned for one encoder on one data set only [Suprijadi et al. 2026, Section 5 Discussion, Limitations & Conclusion]. The authors call all other results lower bounds.

The compressing projectors are those of §2 and §3: the average, joining, TokenPacker, a single layer of queries (attention pool), and the Perceiver resampler with several layers.

**To remember.** The scores of this study hold for fixed encoders, mostly cropped scans, and mostly one small language model, on validation data. Use them to compare projectors with each other, and not as estimates for new patients.

### Encoder, projector, and language model

The main message of the study is that the encoder matters most. Averaged over projectors and compression factors, the best and the weakest encoder differ by 0.150 on CT-RATE and 0.161 on the abdominal data [Suprijadi et al. 2026, Section 5 Discussion, Limitations & Conclusion]. The most and the least effective projector differ by 0.024 and 0.045 [Suprijadi et al. 2026, Section 5 Discussion, Limitations & Conclusion], and the language models by 0.022 to 0.053 [Suprijadi et al. 2026, Section 4.3 Impact of Large-Language Model Choice], not counting one setting that failed repeatedly.

This comparison has a second side. The large difference lies between two groups. Primus, a transformer for volumes, and Curia, a transformer for slices, are good, and the two convolutional networks are weak. Between Primus and Curia the difference on CT-RATE is 0.012 on average over the compressing projectors, and 0.004 without compression . The average favours Curia slightly, because its factors were 4, 16, and 64, and those of Primus 8, 27, and 64. At the common factor of 64 the difference is 0.004. On the abdominal data the uncompressed values differ by 0.029. With the usual input of the study and similar compression, these two good encoders thus differ no more than two language models or two projectors may. The large effect belongs to the step from a weak encoder to a good one.

> **Calculation.** Mean of the compressed projectors for each encoder: CT-RATE: Primus 0.453, Curia 0.465, CT-FM 0.345, Merlin model 0.314; Best against weakest: 0.15. Curia against Primus: 0.012; At r = 64 alone: Primus 0.445, Curia 0.449; Without compression: Primus 0.489, Curia 0.485

A larger difference appears if each encoder is taken with the compressing projector and input that suited it best. On CT-RATE, Curia was then ahead of Primus with each of five language models [Suprijadi et al. 2026, Table 6], by 0.025 to 0.051 . This does not compare the encoders alone. On CT-RATE, Curia had the finer input and the Perceiver resampler, with 65,536 tokens reduced by 32, and Primus had the usual input and an average, with 13,824 tokens reduced by 8. On the abdominal data the lead was not consistent. With three of the language models Curia was ahead by 0.007 to 0.023, with one Primus was ahead by 0.014, and with another one the training of Primus failed . Primus without compression was not part of this comparison. On CT-RATE it reached 0.489 with the small language model of 2 billion parameters, with which Curia had 0.498.

> **Calculation.** Curia against Primus with each of five language models, CT-RATE: 0.492 − 0.465 = 0.027; 0.498 − 0.473 = 0.025; 0.479 − 0.438 = 0.041; 0.501 − 0.451 = 0.050; 0.492 − 0.441 = 0.051

> **Calculation.** Curia against Primus, abdominal data: 0.465 − 0.442 = 0.023; 0.490 − 0.483 = 0.007; 0.466 − 0.458 = 0.008; 0.481 − 0.495 = −0.014; Failed training of Primus: 0.205

It is also open why the weak encoders are weak. Architecture, training objective, amount of training data, and number of tokens all differ at once [Suprijadi et al. 2026, Section 5 Discussion, Limitations & Conclusion]. The convolutional networks return at most 1,728 tokens, and the transformers at least 8,192.

**To remember.** On the evidence of this study, replace a weak encoder before working on the projector. With the usual input and similar compression, the difference between the two good encoders of this study was no larger than that between projectors or between language models.

### The price of compression

Figure 3 shows the F1 for all compressing projectors against the uncompressed one.

**Figure 3.** Macro F1 of generated reports against the compression factor, on the validation sets, as the mean of three trainings. All scans were cropped, to the lungs or to the body, and all reports were written by the same language model of 2 billion parameters. The dashed line is the projector without compression, and the shaded band and the vertical lines show one standard deviation of the three trainings. For Primus, every compressed value lies below the dashed line. *Try:* change to Curia, for which some values on CT-RATE lie above it, and to the abdominal data, on which joining and averaging lose most. *Simplified:* the vertical axis does not start at 0, and three trainings give only a rough estimate of the variation.

For Primus on CT-RATE the uncompressed projector reaches 0.489 [Suprijadi et al. 2026, Section 4.2 Impact of Token Compression]. The best compressed ones, the average and joining at $r = 8$, reach 0.473. The mean of the five falls slowly, from 0.461 at $r = 8$ to 0.445 at $r = 64$ . The single difference of 0.016 is not much larger than the variation between trainings, which is 0.011 for the uncompressed projector. The evidence lies in the repetition. All 15 compressed settings stay below the uncompressed one, and on the abdominal data all 15 do so again. They share the same reference value, however, and are not 15 independent tests.

> **Calculation.** Primus on CT-RATE, mean of five projectors: 0.489 without compression; r = 8: 0.461, r = 27: 0.453, r = 64: 0.445

For Curia the picture differs. On CT-RATE, 4 of 15 compressed settings lie slightly above the uncompressed projector, among them the Perceiver resampler at $r = 64$ with 0.492 against 0.485 [Suprijadi et al. 2026, Section 4.2 Impact of Token Compression]. These differences are within the variation. On the abdominal data all 15 lie below. Why the two encoders differ was not examined. Their references are not alike, however. The features of the 192 slices that Curia reads were averaged to 8 layers before any projector [Suprijadi et al. 2026, Section 2.3 Vision Encoders and Input Preprocessing, ‘2.3.2 Vision Encoders’], and the projectors compressed only within these layers. “Uncompressed” thus means 13,824 separate tokens for Primus. For Curia it means 8,192 tokens, each of them an average over 24 slices .

> **Calculation.** Tokens of Curia before the projector: 8 layers × 32 × 32 = 8,192; 192 slices ÷ 8 layers = 24 slices for each token

For the two weak encoders, compression by 8 made little difference with most projectors, and three single values lay above the uncompressed projector by 0.01 or less. The clearest exception is the single layer of queries, with which one of them, CT-FM, fell from 0.282 to 0.212 on the abdominal data. A short sequence of weak features seems to leave little to lose. The authors point in the same direction and suggest that the network has already reduced the detail [Suprijadi et al. 2026, Section 4.2 Impact of Token Compression].

The projectors also fail in different ways. On CT-RATE, the average and joining are among the best at the smallest factor, and they lose most at $r = 64$. On the abdominal data, joining fell by more than 0.10 for both encoders [Suprijadi et al. 2026, Section 4.2 Impact of Token Compression]. The best projector at strong compression was mostly the Perceiver resampler. At $r = 64$ it led for both encoders on CT-RATE and for Curia on the abdominal data. For Primus on the abdominal data, TokenPacker was the best at every factor [Suprijadi et al. 2026, Section 4.2 Impact of Token Compression], with 0.464 against 0.431 at $r = 27$ and 0.430 against 0.425 at $r = 64$. The last difference is within the variation between trainings.

The projectors with queries change little with the factor [Suprijadi et al. 2026, Section 4.2 Impact of Token Compression]. This agrees with §2 and §3, where an average weakens a finding in proportion to the block and a query need not. The single layer of queries, the kind that CT-CHAT uses, is stable but low, and the Perceiver resampler with several layers is better [Suprijadi et al. 2026, Section 4.2 Impact of Token Compression].

**To remember.** Behind Primus, every compression lowered the F1. Plan for such a loss with a good 3D transformer, and use the uncompressed projector as the reference. At factors around 8 a plain average is hard to beat. At 64, start with the Perceiver resampler, and compare it with TokenPacker, which led in one of four settings.

### Other comparisons on CT

Other studies are smaller, and they do not all agree.

- **More tokens without gain.** The authors of U-VLM increased the visual tokens of their own model from 384 to 3,072 [Shi et al. 2026, Section 3.2 Results]. The F1 on CT-RATE changed from 0.415 to 0.413 [Shi et al. 2026, Table 5], with a fixed encoder, a very small language model of 0.1 billion parameters, and no repeated training reported.
- **An average ahead of the uncompressed projector.** On the AMOS-MM data, averaging over the grid reached a GREEN of 0.366 [Baharoon et al. 2025, t1], the uncompressed projector 0.346, and TokenPacker 0.343. The first value is the mean over chest, abdomen, and pelvis. We infer the same for the other two, because they stand in the same table. For the average over the grid, the chest alone had 0.243 [Baharoon et al. 2025, t4], and the paper does not give the other projectors by region. These are 400 cases, mostly of abdomen and pelvis, from the validation set, which served as the test set [Baharoon et al. 2025, ¶21], with chest findings in 30.3% [Baharoon et al. 2025, ¶21], and 1,287 cases for training [Baharoon et al. 2025, ¶21]. The language model was fixed. The authors suppose that averaging over the grid preserves the spatial information better [Baharoon et al. 2025, ¶28]. This does not explain the lead over a projector that keeps every token in its place. With so little data a shorter sequence may simply be easier to learn, which is our reading.
- **The grid matters for an average.** The authors of M3D compared averages over neighbours in the grid with averages over the plain sequence in their own model. It answered 75.0% instead of 72.9% of the questions [Bai et al. 2024, Table 7] correctly, with four possible answers for each [Bai et al. 2024, Section 5.3 Evaluation on VQA]. The scans came from many body regions, and no repeated training is reported.

**To remember.** More tokens are not better under all conditions. With little training data or a very small language model, the additional tokens may remain unused.

Projectors for photographs

Most projectors were developed for photographs, and there the results contradict each other as well. Idefics2 found that a Perceiver resampler improved the average score by 8.5 points while it reduced 729 tokens to 64 [Laurençon et al. 2024, Section 3.3 Where are the efficiency gains?, ‘Number of visual tokens’]. Its authors note that two other studies found more tokens to be better [Laurençon et al. 2024, Section 3.3 Where are the efficiency gains?, ‘Number of visual tokens’]. DeCo argues against queries, because they lose fine detail [Yao et al. 2024, Figure 3], and recommends plain averages.

These results should not be transferred to CT without a test. A photograph with a question usually has one large subject. A chest CT has thousands of tokens of normal tissue, and the finding may be in one of them.

**To remember.** Results on photographs suggest candidates for a projector, and they do not decide between them for CT.

#### Limits of the comparison (research level)

Four points deserve attention when these results are used for a decision.

**Tuning.** The settings were searched for Primus on CT-RATE. The search began at a compression of 8 [Suprijadi et al. 2026, Section 3.4 Hyperparameter Selection], and the three best learning rates of each projector were then tried again at 27 and 64 [Suprijadi et al. 2026, Section 3.4 Hyperparameter Selection]. The strong compressions were thus tuned as well, though with fewer candidates. The paper does not say how the uncompressed projector was tuned. For the other encoders and for all abdominal data, the settings were taken over without a new search [Suprijadi et al. 2026, Section 3.4 Hyperparameter Selection]. The result for Primus on CT-RATE is therefore the best tuned one. A low value of another encoder may partly show settings that do not suit it, so the difference between encoders is less certain than the difference between projectors behind Primus.

**The score.** The labels come from a program, and the authors note that the F1 measures agreement with an imperfect teacher and not the clinical truth [Suprijadi et al. 2026, Section 5 Discussion, Limitations & Conclusion]. They still consider it more meaningful than the overlap of words. For the question of this lecture, a further point matters. The F1 counts whether a nodule is mentioned, and not whether it is the right one. If half of the scans have a nodule, a model that writes “nodule” in every second report by habit reaches an F1 of 0.50 for it, so the loss of the nodule may not show.

**The level.** At about 50% precision and recall [Suprijadi et al. 2026, Section 5 Discussion, Limitations & Conclusion], no system of the study could be used in a hospital, as its authors say. An order among projectors may change when the systems become better.

**The test set.** Only two selected systems were scored on the 1,564 reports of the test set. Curia with a Perceiver resampler and $r = 32$ reached 0.495 [Suprijadi et al. 2026, Table 7], and Primus without compression 0.490 [Suprijadi et al. 2026, Table 7]. The two differ in encoder, input, projector, and language model, so this comparison does not isolate the projector.

**To remember.** The comparison ranks projectors by how well the mentioned findings agree with the reference. It does not measure what happens to the smallest ones.

## 6. How to spend a token budget

**In short.** If the language model can read only a certain number of tokens, there are three ways to use them: show less of the body, merge more, or find the means for all tokens. A crop, to the lungs in chest scans and to the body in abdominal ones, was the most reliable gain in the study of §5. Finer input at the same number of tokens did not help on average. A crop has a price, however. A program must find the organ in every scan, it can fail, and everything outside the box is lost.

### Three ways for the constructed scan

**The nodule in five settings.** The table compares ways to spend tokens on the constructed scan . The last column assumes that compression averages over blocks and that the nodule lies inside one block.

> **Calculation.** Five ways to spend tokens: Whole scan: tokens of 16 mm, 24³ = 13,824. At 1 mm: tokens of 8 mm, 48³ = 110,592; Lung crop of 192 mm at 1 mm: tokens of 8 mm, 24³ = 13,824; The nodule fills 22% of 8 mm, 2.8% of 16 mm, and 0.35% of 32 mm

| Input            | Compression | Tokens for the language model | One of them covers | Share of the nodule |
|:-----------------|:------------|:------------------------------|:-------------------|:--------------------|
| Whole scan, 2 mm | none        | 13,824                        | 16 mm              | 2.8%                |
| Whole scan, 2 mm | 8           | 1,728                         | 32 mm              | 0.35%               |
| Whole scan, 1 mm | 64          | 1,728                         | 32 mm              | 0.35%               |
| Lung crop, 1 mm  | none        | 13,824                        | 8 mm               | 22%                 |
| Lung crop, 1 mm  | 8           | 1,728                         | 16 mm              | 2.8%                |

The crop in this table is a cube of 192 mm, half as wide as the whole scan. It holds the larger part of one lung, and the last part of this section returns to this simplification.

Two comparisons explain most of the following results. The third row starts from a finer scan than the second and ends at the same place. If the number of output tokens and the region are fixed, each output token covers the same volume, however fine the input was. Finer input can then help only through a projector that selects the detail inside the block. The last row, in contrast, reaches the share of the first with one eighth of the tokens, because it spends none on the rest of the chest and on the air around the patient.

Figure 4 shows the same settings as grids.

**Figure 4.** A layer of the constructed scan with the area that one token of the language model covers, and the nodule drawn to scale. A crop makes the squares smaller, and compression makes them larger. *Try:* choose the input and the compression, and look for two settings with squares of the same size and a different number of tokens. *Simplified:* the crop is a cube of 192 mm around the nodule. It holds the larger part of one lung and not both.

**To remember.** At a fixed number of output tokens, a smaller region makes each token more specific. A finer input alone does not.

### Evidence for the crop

The study of §5 compared whole scans with scans that were cut to a box around the lobes of the lungs, for CT-RATE, and to the body, for the abdominal data. The number of tokens stayed the same. For Primus this means that the smaller region was enlarged to fill the input. The F1 rose in 19 of 20 combinations of encoder, projector, and data set [Suprijadi et al. 2026, Section 5 Discussion, Limitations & Conclusion], again on the validation sets and with three trainings each. The twentieth was a tie. For lungs alone it is 9 of 10. The mean gain on CT-RATE was 0.028 for Primus and 0.009 for Curia, and on the abdominal data 0.046 [Suprijadi et al. 2026, Section 4.1 Impact of Resolution and ROI Cropping] and 0.013 . The authors suppose that Curia gains less because it already sees each slice at nearly its original resolution [Suprijadi et al. 2026, Section 4.1 Impact of Resolution and ROI Cropping].

> **Calculation.** Mean change of F1 by the crop: CT-RATE: Primus 0.028, Curia 0.009; Merlin data: Primus 0.047 from the rounded table, 0.046 in the text of the paper, Curia 0.013

For the abdominal data, the box contained the whole body [Suprijadi et al. 2026, Section 3.1 Datasets], and so the crop probably removed little more than the air and the table. Primus nevertheless gained more there than from the crop to the lungs. The gain therefore does not depend on a small organ as the target.

A budget often requires fewer tokens, however. The authors compared the crop with the whole scan only at the same number of tokens, but their tables allow one more comparison, which is ours. For Primus on CT-RATE, a crop compressed by 27 gave a higher F1 than the whole scan compressed by 8, 0.453 against 0.433 on average over the five projectors, although it left only 512 tokens instead of 1,728. For Curia the order was reversed, though by only 0.01, with 0.463 for the crop compressed by 16 and 0.472 for the whole scan compressed by 4 . Region, spacing, and number of tokens change together in this comparison. A crop with finer spacing can thus be worth more than additional tokens, depending on the encoder.

> **Calculation.** Crop with fewer tokens against the whole scan, mean of five projectors, CT-RATE: Primus: crop at r = 27 0.453, whole scan at r = 8 0.433; Curia: crop at r = 16 0.463, whole scan at r = 4 0.472

The crop does two things at once. It raises the resolution, and it removes tissue that could distract the model. The study does not separate them. A crop at an unchanged voxel spacing would show the second effect alone, and it would save tokens instead of refining them.

**To remember.** With the number of tokens held equal, a crop was the most reliable improvement in this study, measured by findings that lie mostly inside the box. The gain was small for an encoder that already saw fine detail.

### Finer input at a fixed number of tokens

The authors then passed finer features to the projector and compressed them more strongly, by a factor of 32, so that the language model still received the same number of tokens. For Primus the input was enlarged to four blocks. For Curia the input remained the same, and fewer slices were averaged before the projector [Suprijadi et al. 2026, Section 2.4 Higher-Resolution Visual Representations, ‘2.4.2 Curia-64S: Denser Axial Feat…]. On average the F1 fell by 0.012 on CT-RATE and by 0.011 on the abdominal data [Suprijadi et al. 2026, Section 5 Discussion, Limitations & Conclusion]. The means hide a pattern. For Primus the change was −0.020 and −0.033, and for Curia −0.004 and +0.010 . Two of the five projectors gained, TokenPacker and the Perceiver resampler [Suprijadi et al. 2026, Section 5 Discussion, Limitations & Conclusion], though not in every setting. On CT-RATE no projector gained with Primus. With Curia, the Perceiver resampler reached the best value of this comparison on CT-RATE, 0.498 [Suprijadi et al. 2026, Section 4.1 Impact of Resolution and ROI Cropping].

> **Calculation.** Mean change of F1 by finer input: CT-RATE: Primus −0.020, Curia −0.004, mean −0.012; Merlin data: Primus −0.033, Curia +0.010, mean −0.011

This fits the table above. The two projectors that gained can weight the tokens inside a block. The average cannot, and for it the finer input is averaged away again. The ability to select is not sufficient, however. The single layer of queries can weight tokens too, and its F1 fell in all four settings. On the abdominal data the gain appeared for some small findings, such as cysts of the kidney and gallstones [Suprijadi et al. 2026, Section 4.1 Impact of Resolution and ROI Cropping]. The first are sacs filled with fluid, which have to be told apart from tumours, and the second are solid deposits in the gallbladder, which can block the flow of bile. In the figure that shows this, the projector was changed together with the input, so the gain cannot be assigned to one of them.

**To remember.** At a fixed number of tokens, consider finer input only with the Perceiver resampler or TokenPacker, and test it, because even these did not gain with every encoder. With an average or with joining, it is better to keep the input.

### The price of a crop

A crop is not free. Its costs are of three kinds.

- **A second model for every scan.** The box of the study comes from TotalSegmentator, one run for each volume [Suprijadi et al. 2026, Section 1 Introduction, ‘1.0.1 Input Field of View and Resolution’]. On the computer of its developers, the fast version took 34 seconds for a small examination [Wasserthal et al. 2022, Runtime] of the abdomen and 53 seconds for one of chest and abdomen. The report in §1 took less than two seconds, though on a much faster computer.
- **Failures.** The outline can be wrong, above all when the disease changes the organ. A lung filled with fluid no longer looks like lung. The study excluded 829 scans in which the program had found less than one litre of lung [Suprijadi et al. 2026, Section 3.1 Datasets]. It does not say how many were failures of the program. In practice such a scan cannot be excluded, because the patient needs a report. In another study with TotalSegmentator, the program missed the nodule in 110 of 160 cases with very small nodules [Kyung et al. 2025b, Section 5 Performance Analysis by Lesion Size]. A box around the lung does not depend on finding the nodule, but a method that builds tokens from outlined lesions does. Lecture 2.3 treats such methods.
- **Findings outside the box.** Reports also mention the thyroid, the liver, the spine, and the ribs. The authors warn that the lung crop removes anatomy that the reports describe, and that this can encourage statements about structures that the input no longer contains [Suprijadi et al. 2026, Section 5 Discussion, Limitations & Conclusion]. Their score cannot show it, because the 18 findings lie mostly in the lungs, the heart, and the large vessels.

NV-Reason-CT avoids the outline. It finds the upper and lower ends of the lungs by simple rules [Myronenko et al. 2026, Section 3.4 Anatomy-aware cropping: chest and abdomen], because a second model would need to be integrated, computed, and validated [Myronenko et al. 2026, Section 3.4 Anatomy-aware cropping: chest and abdomen]. If the rules fail, a fallback [Myronenko et al. 2026, Section 3.4 Anatomy-aware cropping: chest and abdomen] places the box at the edge of the scan. The authors state that the rules may choose an unsuitable region [Myronenko et al. 2026, Section 6 Limitations]. The box of 384 mm is large, however, and contains most of the chest.

**The crop for four findings.** A box around the lungs contains the nodule and most probably the effusion, although the outline of the lung itself leaves the fluid out. The heart lies between the lungs, so that the calcium in the coronary artery and the fluid around the heart are inside as well. A nodule in the lower part of the thyroid or a fracture at the edge of the spine might not be. A box around both lungs of an adult is larger than the cube of 192 mm in the table. If it measured 320 mm in each direction, a round value that we chose, tokens of 8 mm would number 64,000, almost five times the budget of the whole scan at 2 mm . In practice the crop therefore raises the resolution by less than the factor of two in the table.

> **Calculation.** Tokens of a larger crop at 1 mm: 320 ÷ 8 = 40, so 40³ = 64,000; 64,000 ÷ 13,824 = 4.6

**To remember.** A crop needs a program that finds the organ, a rule for scans in which it fails, and reports that are limited to what the box contains.

### An order of decisions

We propose the following order. It is our own and rests mainly on one study. The study did not test it as an order, and each step should be tested on the data at hand.

1.  **Ask whether compression is needed.** If the language model can read all tokens within the available memory and time, keep them and use the uncompressed projector. With NV-Reason-CT there is a working example for chest CT.
2.  **Name the smallest finding that matters.** Calculate its share of an output token with §2. For large effusions a strong compression may be harmless. For nodules of a few millimetres it is a risk.
3.  **Try a crop before stronger compression**, to the region that the reports describe. This may be one organ or, as in the abdominal data, the whole body. Plan for failures of the crop, and remove from the training reports the statements on what lies outside.
4.  **Compress moderately and simply.** At a factor around 8, an average is a strong and inexpensive candidate. Add the coordinate of each token (see §4) if the order of the grid is lost.
5.  **For strong compression, use a projector that selects**, from a factor of about 30. Start with the Perceiver resampler, and compare it with TokenPacker, which was better for Primus on the abdominal data. Use the uncompressed projector on the same encoder as the reference.
6.  **Measure the small findings separately.** A mean over 18 findings can remain unchanged while the nodules disappear.

CT-CHAT and NV-Reason-CT stand at the two ends of this list. CT-CHAT compresses by 54 with a single layer of queries. In the study of §5, this type stayed behind the Perceiver resampler with several layers in every setting with a transformer as the encoder. NV-Reason-CT stops at the first step. Both also changed much else, and for a new system the comparison has to be made again.

**To remember.** Keep all tokens if you can. If not, we suggest a crop to the region of the reports first, moderate compression second, and strong compression with a projector that selects last. The best order may differ for your encoder.

## 7. Summary

- **The number of tokens is set before the projector.** Extent, spacing, and patch decide it. Compression by 64 reduced the time to read the input by 97%, and the time for a report by 22% (§1).
- **An average divides small findings.** An average over 8 tokens leaves 1/8 of a finding that occupies one token, and 1/2.8 of its ratio to independent noise. Findings that fill the whole block lose nothing (§2).
- **A query can find one token, if it has learned to.** If all other tokens score equally, half of the weight among 13,824 tokens needs a margin of 9.5. Against independent noise, a smaller margin can suffice. The order of the output says nothing about the place (§3).
- **Merging by content and a written coordinate do different things.** The first kept more contrast with four of five encoders, and not with CT-CLIP. The second made location readable. With 216 tokens and two of three chest encoders it did so for a plain average almost as well, and with 27 tokens much less so. In reports and questions with 216 tokens, neither ORCA nor a plain average was better throughout. What pruning removes is lost, and its effect on small findings in reports is not known (§4).
- **In the largest controlled comparison, no compressed projector reached the uncompressed one for a 3D transformer.** The scans were cropped, and one small language model wrote the reports. For a 2D encoder on chest CT some did, within the variation between trainings. Good and weak encoders differed by 0.15, and two good ones, with the usual input and similar compression, by 0.004 to 0.029 (§5).
- **A crop was the most reliable gain at a fixed number of tokens, and it is not free.** It needs a program that finds the organ in every scan, and it removes everything else. Finer input helped only the Perceiver resampler and TokenPacker, and not with every encoder (§6).

**To remember.** Before you compress, calculate what remains of the smallest finding that the reports must contain. Then compare with the uncompressed projector on the same encoder.

## 8. Open questions

We searched the held papers for studies on projectors, compression, and pruning. The following questions remained open. Other publications may have answered them.

- **How does the detection of nodules depend on compression, by size?** One study reports the detection of nodules by size for several systems [Kyung et al. 2025b, Table S3], but the systems differ in everything. We found none that changed only the compression and reported the result by size. The necessary experiment is small: one fixed encoder, scans with outlined nodules, averages with $r$ = 1, 8, 27, and 64, and a probe for each size.
- **Do reports name the right place after compression?** ORCA was tested with questions on the position of organs. We found no study that measured the place of findings in written reports as a function of compression.
- **What does a crop gain without the higher resolution?** The available comparison changes both together. A crop at the same spacing would separate them.
- **Would the encoder adapt?** In the study of §5 the encoders were fixed. An encoder that is trained together with a strong compression could learn to spread the information on a small finding over the block.
- **Do the results hold in other hospitals?** The comparisons of projectors were scored on data from the same source as the training data.

**To remember.** The effect of compression on small findings follows from calculation and has not been measured directly. If you develop such a system, this is the first experiment to make.

## 9. Check yourself

**Explain**

1.  Why does an average over 64 tokens hardly change a lung that is filled with fluid, but nearly remove a nodule of 6 mm?
2.  Why does the order of the output tokens carry a meaning after an average, and none after learned queries?

**Estimate**

3.  A nodule of 4 mm lies in a token of 8 mm. How much of the token does it fill, and how much of the output token after an average over 2 × 2 × 2 tokens?
4.  A crop leaves 1,728 tokens. Which margin does a query need to give half of its weight to one of them? Compare this with the whole grid of 13,824.
5.  An encoder marks one token of a block of 27. By which factor does an average reduce its value, and by which the ratio to independent noise?
6.  (Research) A finding occupies 27 of the 13,824 tokens. Which margin does a query need to give half of its weight to these tokens together?

**Diagnose**

7.  A paper reports that its new projector with 256 queries improves the F1 from 0.40 to 0.46 over the uncompressed projector. The new system also uses a crop to the lungs. What can you conclude?
8.  A model that sees only a box around the lungs writes “The liver is unremarkable” in most reports. What is the cause, and which measure would not reveal it?
9.  A pruning method keeps 5% of the tokens and loses nothing on questions about chest CT. Which two explanations do you test first?
10. (Research) A study tunes the learning rate of a new projector for encoder A. It then uses the same settings for encoder B and finds that the projector is better than an average with A and worse with B. What may the authors conclude about B?

**Decide**

11. Your language model can read 2,000 visual tokens. The reports concern nodules for a screening programme. The encoder gives 13,824 tokens of 16 mm for the whole scan. Do you compress by 8, crop, or prune?
12. The reports concern large pleural effusions and enlarged hearts in an emergency department, and the computer is small. What do you choose?
13. (Research) You want to know whether compression by 8 makes your system lose small nodules. You have one encoder and scans with outlined nodules. Which experiment do you make, what do you hold equal, and which result would show the loss?

Answers

1.  All 64 tokens show fluid, so their mean is the same as each of them. The nodule occupies one token, and the mean contains 1/64 of its signal (§2).
2.  Each output token of an average belongs to a fixed block of the scan. A query is not tied to a place, and it may read a different region in each patient (§3).
3.  The nodule has 33.5 mm³ and fills 6.5% of 512 mm³. The output token covers 16 mm, or 4,096 mm³, of which the nodule fills 0.8% (§2, §6).
4.  The margin is ln 1,727 = 7.5, against 9.5. A crop makes the search somewhat easier, but the gain is only logarithmic. The larger gain is that each token can be finer (§3, §6).
5.  The value falls to 1/27, or 3.7%, and the ratio to 1/√27, or 1/5.2, of the original (§2).
6.  The margin is $\ln\frac{13{,}824-27}{27} = \ln 511 = 6.2$, against 9.5 for a single token (§3).
7.  Two things changed. In the study of §5, a crop alone raised the F1 by 0.01 to 0.05 on average. The uncompressed projector has to be tested with the same crop, with several trainings (§5, §6).
8.  The training reports describe the liver, although the crop has removed it. The model was rewarded for a guess. The F1 of the 18 chest findings does not include the liver and would not show it. A comparison of the statements with the content of the box would (§6).
9.  The questions may be answerable without the image, which a test with exchanged or removed scans would show (see Lecture 1.3 §7). And the score may not contain small findings, so that their loss is not noticed. Test the method on nodules by size (§4).
10. Little. The projector may be worse with B, or only its settings may not suit B, and the average may be less sensitive to them. In the study of §5 the settings were searched for Primus on CT-RATE alone, and its authors call the other results lower bounds. Before a conclusion on B, both projectors have to be tuned with B, with equal effort (§5).
11. Compression by 8 leaves the nodule 0.35% of an output token, and a pruning rule may discard its token. A crop to the lungs is the better start, but it is not enough. If the box measures 320 mm, each of 2,000 tokens covers a cube of about 25 mm, and the nodule fills 0.69% of it. With tokens of 8 mm this is a compression by 32, so use a projector that selects, and ask whether the budget can be raised. Plan for scans in which the lungs are not found, and check nodules by size (§6).
12. The findings fill whole blocks for the most part, so a plain average with a strong factor is reasonable. No crop is needed, and the failure of a lung outline with a large effusion is avoided. Compare with the uncompressed projector once, on a larger computer (§2, §6).
13. Keep the encoder and the scans fixed. Train the same probe for nodules on the uncompressed tokens and on their averages over 8, several times each. Report the detection separately for classes of size, on scans of patients who were not used for training. A loss through compression would show as a larger fall for nodules that are small compared with the block than for large ones. The probe shows what the tokens still contain. For the whole system, train the language model on both inputs as well and count the nodules in its reports by size. If the probe falls and the mean F1 of the reports does not, the F1 may have hidden the loss. If the probe does not fall, the encoder has probably spread the nodule over its neighbours, or the probe can read a weak signal, or the scans contain too few small nodules to show a loss (§2, §8).

## 10. Limits of the evidence

The conclusions rest on evidence of different strength.

- **Calculated.** The factors 1/r and 1/√r and the margin of a query follow from the definitions. They hold for a finding that lies in one token, for independent noise, and for equal scores of the other tokens. How far a real encoder spreads a nodule over its neighbours is not contained in them.
- **Measured in one large study.** The statements of §5 and most of §6 come from one preprint. It used fixed encoders, validation sets, and three trainings for each setting, and its settings were tuned for one encoder. All its comparisons with the uncompressed projector used cropped scans, and all comparisons of projectors one language model of 2 billion parameters. Its authors did not propose a projector of their own.
- **Measured by the authors of a method.** This holds for ORCA and for all pruning methods in §4. In the studies on ORCA, the language model was trained once for each setting. MedPruner and MedARC are applied without training, whereas Photon learns its selection [Fang et al. 2026, Section 1 Introduction].
- **Not measured.** The detection of small nodules as a function of compression, the place of findings in reports after compression, and any of these comparisons at a second hospital.

The macro F1 used throughout counts whether a finding is mentioned. It says nothing on size, side, or place.

Table of evidence

| Result                                                                               | Source                  | Kind of evidence                                    | Cases and validation                                                                                                                                                                                                                                                                                                                        |
|:-------------------------------------------------------------------------------------|:------------------------|:----------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| One token of 8, 64, or 13,824 in an average and for a query                          | our calculation         | constructed scan, assumptions in §2 and §3          | none                                                                                                                                                                                                                                                                                                                                        |
| 216 in place of 13,824 tokens: input 97% faster, report 22%                          | (Liang et al. 2026c)    | measured on one GPU, median of three runs           | language model of 8 billion parameters                                                                                                                                                                                                                                                                                                      |
| Density and location with and without a coordinate                                   | (Liang et al. 2026c)    | preprint, own method, probes with three seeds       | CT-RATE, validation set, encoders COLIPRI, CT-CLIP, and BTB3D, and two encoders on abdominal Merlin data. The order of the methods without added coordinates was confirmed for COLIPRI on 2,000 further scans of CT-RATE [Liang et al. 2026c, B.5 Held-out test generalization]                                                             |
| GREEN 0.313 against 0.259 with 27 tokens, F1 within 0.02                             | (Liang et al. 2026c)    | preprint, own method, one training                  | CT-RATE, validation set, encoder COLIPRI. Labels from RadBERT [Liang et al. 2026c, A.1 Datasets and encoders], averaging of the F1 not stated                                                                                                                                                                                               |
| ORCA and average with three encoders and up to four language models                  | (Liang et al. 2026b)    | preprint, same group, one training each             | CT-RATE, validation set                                                                                                                                                                                                                                                                                                                     |
| Pruning to less than 5% without loss                                                 | (Liu et al. 2026c)      | preprint, own method                                | questions from M3D and 3D-RAD, reports from AMOS-MM, mostly abdomen and pelvis                                                                                                                                                                                                                                                              |
| Pruning on chest reports, scored by words                                            | (Zhu et al. 2026a)      | preprint, own method                                | CT-RATE, validation set                                                                                                                                                                                                                                                                                                                     |
| Encoders 0.150 and 0.161, projectors 0.024 and 0.045, language models 0.022 to 0.053 | (Suprijadi et al. 2026) | preprint, three seeds, fixed encoders               | CT-RATE (1,530 reports) and abdominal Merlin data (1,000), validation sets. Macro F1, labels from RadBERT [Suprijadi et al. 2026, Section 3.2 Evaluation Metrics, ‘3.2.1 Clinical Evaluation’] and, for the Merlin data, from a program of the authors [Suprijadi et al. 2026, Section 3.2 Evaluation Metrics, ‘3.2.1 Clinical Evaluation’] |
| No compressed projector above the uncompressed one for Primus                        | (Suprijadi et al. 2026) | the same                                            | the same, cropped scans, one language model, 15 settings on each data set                                                                                                                                                                                                                                                                   |
| Crop better in 19 of 20, finer input −0.012 and −0.011                               | (Suprijadi et al. 2026) | the same                                            | the same data, one language model, smallest factor for whole and cropped scans                                                                                                                                                                                                                                                              |
| 384 to 3,072 tokens without gain                                                     | (Shi et al. 2026)       | preprint, own system, no repeated training reported | CT-RATE and AbdomenAtlas. Macro F1, labels from RadBERT for CT-RATE [Shi et al. 2026, Section 3.1 Datasets and Setup]                                                                                                                                                                                                                       |
| Average ahead of the uncompressed projector                                          | (Baharoon et al. 2025)  | conference paper, no repeated training reported     | AMOS-MM, 400 cases, 30.3% with chest                                                                                                                                                                                                                                                                                                        |
| Average over the grid ahead of an average over the sequence                          | (Bai et al. 2024)       | preprint, own system, no repeated training reported | questions on scans of many body regions                                                                                                                                                                                                                                                                                                     |

**To remember.** The arguments on small findings are calculations, and the measurements concern averages over findings. Do not cite one as proof of the other.

**To remember.** One study with fixed encoders carries most of the comparison. Repeat its uncompressed reference on your own encoder before you rely on its order.

## Further reading

- Suprijadi et al. (2026): *Resolution Meets Reduction*, the controlled comparison of §5, with all settings and a careful discussion of its limits (Suprijadi et al. 2026).
- Liang et al. (2026): ORCA, on merging by content. Read the experiments in the appendix that add the coordinate to the other methods (Liang et al. 2026c).
- Liu et al. (2023): LLaVA-1.5, for the strength of the uncompressed projector on photographs (Liu et al. 2023b).
- Alayrac et al. (2022): Flamingo, the origin of the Perceiver resampler in vision-language models (Alayrac et al. 2022).
- Li et al. (2024): TokenPacker, on collecting details for a coarse grid (Li et al. 2024a).
- Bolya et al. (2023): ToMe, the merging of similar tokens inside a vision transformer (Bolya et al. 2022).
- Hamamci et al. (2024): CT-CLIP and CT-CHAT, with the projector of 256 queries in the methods section (Hamamci et al. 2024b).
- Myronenko et al. (2026): NV-Reason-CT, on keeping all tokens with their coordinates (Myronenko et al. 2026).

## References

- Alayrac et al. 2022. Flamingo: a Visual Language Model for Few-Shot Learning. https://arxiv.org/abs/2204.14198
- Baharoon et al. 2025. ReXGroundingCT: A 3D Chest CT Dataset for Segmentation of Findings from Free-Text Reports. https://arxiv.org/abs/2507.22030
- Bai et al. 2024. M3D: Advancing 3D Medical Image Analysis with Multi-Modal Large Language Models. https://arxiv.org/abs/2404.00578
- Bolya et al. 2022. Token Merging: Your ViT But Faster. https://arxiv.org/abs/2210.09461
- Chen et al. 2024d. An Image is Worth 1/2 Tokens After Layer 2: Plug-and-Play Inference Acceleration for Large Vision-Language Models. https://arxiv.org/abs/2403.06764
- Fang et al. 2026. Photon: Speedup Volume Understanding with Efficient Multimodal Large Language Models. https://arxiv.org/abs/2603.25155
- Hamamci et al. 2024b. Generalist Foundation Models from a Multimodal Dataset for 3D Computed Tomography. https://arxiv.org/abs/2403.17834
- Kyung et al. 2025b. Region-Aware Multimodal Large Language Model via SlowFast Tokenization and Pseudo-Mask Guidance for 3D CT Report Generation. https://arxiv.org/abs/2506.23102
- Laurençon et al. 2024. What matters when building vision-language models?. https://arxiv.org/abs/2405.02246
- Lee et al. 2024. Read Like a Radiologist: Efficient Vision-Language Model for 3D Medical Imaging Interpretation. https://arxiv.org/abs/2412.13558
- Li et al. 2024a. TokenPacker: Efficient Visual Projector for Multimodal LLM. https://arxiv.org/abs/2407.02392
- Liang et al. 2026b. When Do Cheap Probes Predict Expensive Training? Probing 3D-CT Encoders for Text Generation. https://arxiv.org/abs/2607.22771
- Liang et al. 2026c. ORCA: ORgan-Centroid Aggregation for Training-Free 3D CT Visual Token Compression. https://arxiv.org/abs/2608.00345
- Liu et al. 2023a. Visual Instruction Tuning. https://arxiv.org/abs/2304.08485
- Liu et al. 2023b. Improved Baselines with Visual Instruction Tuning. https://arxiv.org/abs/2310.03744
- Liu et al. 2026c. MedPruner: Training-Free Hierarchical Token Pruning for Efficient 3D Medical Image Understanding in Vision-Language Models. https://arxiv.org/abs/2603.11625
- Myronenko et al. 2026. NV-Reason-CT: 3D Visual Language Model for CT Analysis. https://arxiv.org/abs/2609.27511
- Sellergren et al. 2026. MedGemma 1.5 Technical Report. https://arxiv.org/abs/2604.05081
- Shi et al. 2026. U-VLM: Hierarchical Vision Language Modeling for Report Generation. https://arxiv.org/abs/2603.00479
- Suprijadi et al. 2026. Resolution Meets Reduction: Efficient Visual Context for 3D Radiology Report Generation. https://arxiv.org/abs/2608.08713
- Wang et al. 2026b. Astra: a generalizable report generation foundation model for 3D computed tomography. https://arxiv.org/abs/2605.31437
- Wasserthal et al. 2022. TotalSegmentator: robust segmentation of 104 anatomical structures in CT images. https://arxiv.org/abs/2208.05868
- Wu et al. 2023a. Towards Generalist Foundation Model for Radiology by Leveraging Web-scale 2D&amp;3D Medical Data. https://arxiv.org/abs/2308.02463
- Yao et al. 2024. DeCo: Decoupling Token Compression from Semantic Abstraction in Multimodal Large Language Models. https://arxiv.org/abs/2405.20985
- Yu et al. 2026. ULTRA: A Unified Lifted Transformer for 3D CT Vision-Language Pretraining with 2D X-rays. https://arxiv.org/abs/2612.00288
- Zhu et al. 2026a. MedARC: Training-Free Adaptive Redundancy Compression of Visual Tokens for 3D Medical Vision-Language Models. https://arxiv.org/abs/2607.26554
