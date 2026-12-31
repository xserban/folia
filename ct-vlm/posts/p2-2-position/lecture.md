# Position of Visual Tokens

Source: https://xserban.github.io/folia/ct-vlm/posts/p2-2-position/ · Version 0.23 (2026-12-28) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Myronenko et al. 2026, Section 3.2 Model architecture and volumetric interface], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how a language model learns where a visual token lies in the body, and what has been measured about the side and the place that models name. The lecture assumes Lecture 1.1 on the scan and its tokens, Lecture 1.3 on scores, and experience with transformers.*

## Introduction

A radiology report does not only say that something was found. It says where. “A nodule in the right lower lobe” points every later reader to one place in the body. If the model writes “left” instead, the sentence is false, even though the nodule exists.

A language model reads a sequence. The encoder, in contrast, produces a grid with three directions, because the body has three. Somewhere between the two, the grid is written out as a line of tokens, and each token receives one or several numbers that state its position. This lecture asks what these numbers can tell the language model about the body, and what has been measured about the places that models name.

The two questions are easily confused. A numbering scheme with three coordinates makes “to the right of” simple to express. Whether a trained model uses it is a matter of experiment, and for chest CT there are few experiments. Most of this lecture’s care goes into separating what a scheme offers from what was shown.

**Running example.** The constructed scan of the series becomes a grid of 24 × 24 × 24 tokens, each a cube of 16 mm (see Lecture 1.1 §1). The nodule of 6 mm in the right lower lobe lies in token (8, 14, 6). The three numbers count from zero: from the feet upwards, from the front to the back, and from the patient’s right to the left. The nodule is therefore in the ninth layer from below, somewhat behind the middle, and on the right. The lecture asks what is left of these three statements when the token stands in a sequence of 13,824.

Two real systems mark the range. NV-Reason-CT gives every visual token three indices, for depth, height, and width [Myronenko et al. 2026, Section 3.2 Model architecture and volumetric interface]. CT-CHAT reads the scan with 256 learned queries [Hamamci et al. 2024b, Developing the CT-CHAT model], whose outputs form no grid at all.

**Outline.** The background recalls the directions in the body, positions in attention, and the scores used for side. §1 and §2 contain the main calculation. It finds the nodule in the sequence and compares one numbering with three. §3 describes other ways to state a position, and §4 what compression does to it. §5 is the centre of the lecture. It collects what has been measured on side and place, explains which of these numbers are easily misread, and describes a test that would show whether a model uses the position.

**To remember.** A position scheme says what a model could know about the place of a token. Only a test of side and place says what it does know.

## Background

**In short.** Left and right in a report are the patient’s. Attention by itself does not know the order of its input, so transformers receive the position of each token in addition. In most current language models the position enters as a rotation, and the attention between two tokens then depends on the difference of their positions. The side of a finding can be scored in an encoder or in a written report, and the two scores do not mean the same.

### Directions in the body

Three directions describe a place in the chest: from the feet to the head, from the front to the back, and from the patient’s right to the patient’s left. Left and right are always those of the patient. A CT scan is stored as a stack of axial slices, cross-sections at right angles to the long axis of the body. Moving within a slice changes the last two directions, and moving from slice to slice changes the first.

Reports use coarser words. The right lung has three *lobes*, the large divisions of the lung, called upper, middle, and lower. The left lung has two, upper and lower. The word for the side is called the laterality of a finding. A side is one of two possibilities and a lobe one of five, so the same share of correct answers means different things for the two.

Which end of an array is the right side does not follow from the order of the numbers. It is recorded in the affine, and a scan can be mirrored by mistake. Lecture 1.1 §4 explains both. This lecture assumes that all scans have been brought to the same orientation.

**To remember.** Before you judge a side, check that all scans have the same orientation and that “left” and “right” are those of the patient. The order of the array does not show it, and the position of the heart and the liver has to confirm it.

### Order and rotary positions

Attention compares every token with every other one and forms a weighted average. Without further information, the result does not depend on where the other tokens stand. Transformers therefore receive a positional encoding. The first version added a vector to each token [Vaswani et al. 2017, Section 3.5 Positional Encoding].

Most current language models use *rotary* positions, abbreviated RoPE. Before the comparison, the query and the key of each token are divided into pairs of numbers, and each pair is rotated by an angle proportional to the position. The comparison of two tokens at the positions $m$ and $n$ then contains the position only as the difference [Su et al. 2021, Section 3.2 Rotary position embedding, ‘3.2.1 A 2D case’] $m - n$. Some pairs rotate fast and tell neighbours apart. Others rotate slowly and separate distant tokens. In this lecture the *offset* between two tokens is this difference.

An offset is what a trained head can respond to most directly. A head that has learned to look one step back can do so anywhere in the sequence. If the token of interest lies at an offset that varies, or at one that coincides with something else, a single rule is not enough.

**To remember.** With rotary positions, ask for the offset between two tokens and not for the number of each. The position enters their comparison only as this difference.

### Scores for side and place

Three kinds of scores appear below, and Lecture 1.3 explains their general form.

- **For an encoder with text.** The encoder scores a sentence with the correct side against the same sentence with the side exchanged. Guessing gives 50%.
- **For a report, as F1.** A program reads the side from the generated and from the reference report, and each side counts as a finding of its own. The F1 is the harmonic mean of precision and sensitivity (see Lecture 1.3 §3). It falls with every missed and every false finding. A wrong side counts twice, as missed on one side and as false on the other, and guessing does not give 0.5.
- **For a question.** The model answers “On which side is the effusion?” A second model, or an exact comparison, decides whether the answer is right.

The reference is nearly always the written report, so an error in the report counts as an error of the model.

**To remember.** Before you read a score for the side, ask three things: what was compared, what guessing would give, and whether a finding that was not mentioned counts as a wrong side.

## 1. Raster order

**In short.** To pass a grid to a language model, its tokens are written one after another, row by row and layer by layer. In the constructed scan, the two neighbours of a token across the body are 1 place away in this sequence, its neighbours in front and behind 24 places, and its neighbours above and below 576 places. All of them are 16 mm away in the body. The right and the left half of the chest alternate 576 times along the sequence. A single number per token therefore contains the place, but in a form that is awkward to use.

### From the grid to a sequence

The usual way to write a grid as a sequence is raster order. The first row of the first layer comes first, then its second row, and after the last row the next layer. For a grid of $D' \times H' \times W'$ tokens, the token with the indices $(a, b, c)$ receives the number

$$
n(a, b, c) = a\,H'W' + b\,W' + c .
$$

The last index runs fastest. In this lecture $a$ counts the layers from the feet, $b$ the rows from the front, and $c$ the columns from the patient’s right, as in Lecture 1.1. This is our choice, and it is not universal. An array that is stored in another order gives another sequence, and the paper of a model does not always say which one it used.

In the constructed scan each row has 24 tokens, and each layer has 24 × 24 = 576. The nodule in token (8, 14, 6) therefore stands at number 4,950 among the visual tokens, where the first has number 0 .

> **Calculation.** Number of the nodule’s token: a = 8 layers below it: 8 × 576 = 4,608; b = 14 rows in front of it: 14 × 24 = 336; c = 6 tokens to its right: 6; 4,608 + 336 + 6 = 4,950

Every token in the interior has six direct neighbours in the grid, and all of them are one step of 16 mm away. In the sequence their distances differ.

| Neighbour of the nodule’s token     | Indices                   |          Number | Offset |
|:------------------------------------|:--------------------------|----------------:|-------:|
| towards the patient’s right or left | (8, 14, 5) and (8, 14, 7) | 4,949 and 4,951 |      1 |
| in front or behind                  | (8, 13, 6) and (8, 15, 6) | 4,926 and 4,974 |     24 |
| below or above                      | (7, 14, 6) and (9, 14, 6) | 4,374 and 5,526 |    576 |

The reverse holds as well: neighbours in the sequence need not be neighbours in the body. After the last token of a row comes the first token of the next. Their offset is 1, but one lies at the patient’s left edge and the other at the right edge, 368 mm apart . The offset 1 thus means “one step to the left” in 23 of 24 cases and “on the other side of the body” in the remaining one.

> **Calculation.** Distance from the end of a row to the start of the next: 23 steps across the body: 23 × 16 = 368 mm; one step to the back: 16 mm; together √(368² + 16²) = 368 mm

With another storage order the numbers change places. If the layers run fastest, two neighbours across the body are 576 places apart, and the neighbours above and below are adjacent. No order brings all three directions close together.

**Figure 1.** Equal steps in the body, unequal steps in the sequence. Above: the axial layer of the constructed scan that contains the selected token, seen from the feet, so that the patient’s right is on the left of the picture. The nodule’s token is selected at first, with its neighbours across the body, in front and behind, and in the layers below and above. Below: the offsets of these neighbours in the sequence, on a logarithmic scale. *Try:* select a token at the left edge of the patient, and then change the axis that runs fastest. *Simplified:* only the numbering is drawn, not the content of the tokens.

Figure 1 shows the layer of the nodule and the offsets of its neighbours.

**To remember.** One step in the body is 1, 24, or 576 steps in the sequence. Find out which axis of a model runs fastest before you explain any of its errors by distance.

### The other side of the chest

For the side, the numbering has a further consequence. The place that mirrors the nodule’s token in the left half of the chest is (8, 14, 17), number 4,961. It is only 11 places away, closer than the next row . In a sequence of 13,824 tokens, right and left are almost at the same position.

> **Calculation.** Mirror image of the nodule’s token: c = 23 − 6 = 17; 4,608 + 336 + 17 = 4,961; 4,961 − 4,950 = 11

The right half of the body is not one stretch of the sequence. It consists of 576 stretches of 12 tokens, one in each row, and they alternate with the stretches of the left half . To read the side from the number, a model has to calculate the remainder of a division by 24 and compare it with 12. A neural network can learn such a rule, in particular if the grid is always the same. The rotation of the positions does not give it the rule for free, unless one of its fixed frequencies happens to fit.

> **Calculation.** The two halves in the sequence: 24 layers × 24 rows = 576 rows; 12 tokens of the right half, then 12 of the left, in each row

The layer is easier to read. Most tokens of the lower lobes come before those of the upper lobes, although the border runs obliquely through the lung. A model with one number per token may thus find “lower” easier than “right”. This is an expectation from the numbering, and the held papers, those collected for this series, contain no experiment that tests it.

**To remember.** In raster order, the side of a token is hidden in the remainder of its number, while its height corresponds to its place in the sequence.

### Position from the encoder

The number in the sequence is not the only source of position. The encoder has already processed the grid. If it knows the position of each patch, it can write traces of it into the vectors of the tokens, and these survive any renumbering. The encoder of NV-Reason-CT has positions along three axes of its own [Myronenko et al. 2026, Section 3.2 Model architecture and volumetric interface].

How clearly the place is written differs from encoder to encoder. Small networks that see the tokens without their order found the position of the heart much better in the averaged tokens of CT-CLIP than in those of COLIPRI (see Lecture 2.1 §4). A language model is in a better situation than such a network, because it receives the tokens in order. The authors of the comparison CheapCT explain in this way why the fine-tuned model can read the location [Liang et al. 2026b, Section 5.3 Robustness to the readout]. One number per token is therefore not a proof that a model cannot tell the sides apart. A wrong side has several possible causes, and the numbering is only one of them.

**To remember.** The language model can learn the place from the number of a token and from its content. A weak numbering alone does not explain a wrong side.

## 2. One axis or three

**In short.** Instead of one number, a token can receive three: its layer, its row, and its column. Neighbours in the body then differ by 1 in exactly one of the three numbers, and the right half of the chest becomes a single interval of the column. The positions also grow much more slowly. With 20 words before the scan, the question after it starts at position 13,844 with one number and at position 44 with three. The number of tokens, and with it the memory, is the same in both cases.

### Three coordinates for each token

Qwen2-VL, a model for photographs and videos, introduced this scheme under the name M-RoPE, multimodal rotary position embedding. The pairs of numbers that are rotated are divided into three groups, for time, height, and width [Wang et al. 2024, Section 2.1 Model Architecture, ‘Multimodal Rotary Position Embedding (M-RoPE)’]. Each group is rotated by its own coordinate. In a CT scan the layer takes the place of time. A word has no height or width, so its three coordinates are equal [Wang et al. 2024, Section 2.1 Model Architecture, ‘Multimodal Rotary Position Embedding (M-RoPE)’], and for text alone the scheme is the same as one number.

Two tokens that are neighbours across the body now differ by 1 in the column and by 0 in the layer and the row. Neighbours in the next layer differ by 1 in the layer alone. The three offsets of §1, 1, 24, and 576, have become three separate offsets of 1. “Further to the patient’s right” is a smaller column, in every row and in every layer.

**To remember.** Three coordinates turn a direction in the body into a direction of its own in the numbering. This makes a spatial relation simple to express, and nothing more.

### The first word of the question

A prompt rarely begins with the scan. Usually some text stands before it, for example an instruction. We assume 20 text tokens, at the positions 0 to 19, then the 13,824 visual tokens, and then the question.

With one number per token, the scan occupies the positions 20 to 13,843, and the first word of the question stands at 13,844. With three coordinates, the text before the scan ends at 19 on every axis. The coordinates of the visual tokens start at 20 and reach 43 on each axis. The next text begins one after the largest coordinate so far [Wang et al. 2024, Section 2.1 Model Architecture, ‘Multimodal Rotary Position Embedding (M-RoPE)’], which is 44 .

> **Calculation.** First word of the question: One axis: 20 + 13,824 = 13,844; Three axes: 20 + 24 = 44 on each axis; The largest side of the grid decides, not the number of tokens

The table follows the nodule and its mirror image in the left lung. The offset to the question is the difference that the rotation uses when the question looks back at the token.

|                                              | One axis | Three axes (layer, row, column) |
|:---------------------------------------------|---------:|:--------------------------------|
| Nodule, token (8, 14, 6)                     |    4,970 | (28, 34, 26)                    |
| Mirror image, token (8, 14, 17)              |    4,981 | (28, 34, 37)                    |
| First word of the question                   |   13,844 | (44, 44, 44)                    |
| Offset from the nodule to the question       |    8,874 | (16, 10, 18)                    |
| Offset from the mirror image to the question |    8,863 | (16, 10, 7)                     |

With one axis, the two sides differ by 11 in almost 9,000. With three, the layer and the row agree and the column differs by 11 in 18. Seen from the first word of the question, all tokens of the right half have a column offset of 13 to 24, and all of the left half one of 1 to 12 . For later words both intervals shift by the same amount. Twelve words later, at position 56, the left half has the offsets 13 to 24 that the right half had before. The offset to a word thus gives the side only together with the position of this word, whereas the offset between two visual tokens does not shift.

> **Calculation.** Column offsets of the two halves: Right half: columns 0 to 11, positions 20 to 31, offsets 44 − 31 = 13 to 44 − 20 = 24; Left half: columns 12 to 23, positions 32 to 43, offsets 1 to 12

**Figure 2.** Where the question starts. Positions of a prompt with 20 text tokens before the scan, on a logarithmic axis. With one number per token the visual tokens fill the positions up to 13,843. With three coordinates they fill 20 to 43 on each axis. Marked are the nodule, its mirror image on the left, and the first word of the question. *Try:* change to the grid of 12 × 12 × 12 tokens, which remains after averaging blocks of eight. *Simplified:* one scan, one question, and no answer.

Figure 2 shows both numberings. The shorter range has a second benefit. A language model has learned from texts of a certain length, and positions far beyond that length are unfamiliar to it. The authors of Qwen2-VL name the smaller numbers as an advantage for longer inputs [Wang et al. 2024, Section 2.1 Model Architecture, ‘Multimodal Rotary Position Embedding (M-RoPE)’]. The language model of NV-Reason-CT accepts up to 262,144 tokens [Qwen/Qwen3.5-4B, Processing Ultra-Long Texts], so for this model one scan is not long in either numbering. The memory does not change, because all 13,824 tokens are still there.

**To remember.** The question starts at 13,844 or at 44. The short range saves positions and no memory, and the separate coordinate for the column is what keeps the sides apart.

### A coordinate reaches only some layers

The coordinates act where rotary attention acts. NV-Reason-CT uses the language model Qwen3.5-4B, whose 32 layers repeat a group of three layers without and one layer with full attention [Qwen/Qwen3.5-4B, Model Overview]. The three others are recurrent: they read the tokens one after another and update a state of fixed size. The description of the model lists a rotary part only for the attention layers, which are 8 of the 32. We conclude that the three coordinates enter in these layers, and that the others know the place of a token only from the raster order and from its content. The report on NV-Reason-CT does not discuss this.

There is a similar limit in most language models that generate text. Their attention looks only backwards, so an earlier token does not see the later ones. In such a model, the nodule’s token cannot collect information from its neighbour in the layer above, 576 places further on. The words of the question and of the report see both and have to combine them.

**To remember.** A position scheme changes only the layers that read it. In a hybrid language model these can be a minority.

Two variants: smaller steps, and frequencies in turn

**Smaller steps.** V2PE keeps one number per token but lets it grow by less than 1 for each visual token [Ge et al. 2024, Section 3.2 Variable Visual Position Encoding, ‘Variable Position Index Derivation’]. With steps of 1/16, one of the values used in its training, the question in our example would start at 884 . The range becomes short, but the three directions stay mixed, at offsets of 1/16, 1.5, and 36. The two effects of three coordinates, a shorter range and separate directions, can thus be separated in an experiment.

> **Calculation.** Question with smaller steps: 13,824 ÷ 16 = 864; 20 + 864 = 884

**Frequencies in turn.** In Qwen2-VL the three coordinates received neighbouring blocks of pairs, so one coordinate rotated fast and another slowly. The later Qwen3-VL assigns the pairs in turn, because the blocks gave an uneven spectrum [Bai et al. 2025b, Section 2.1 Interleaved MRoPE]. The evidence for this comes from long videos. For a scan, the question would be which direction receives the fast pairs, and the held papers contain no comparison on CT.

**To remember.** A scheme has two parts, the range of the numbers and the separation of the directions. A comparison that changes both cannot say which one helped.

#### Rotation with three coordinates (research level)

Take one pair of numbers of a query at position $m$ and the corresponding pair of a key at position $n$, written as complex numbers $u$ and $v$. The rotation multiplies them by $e^{im\theta}$ and $e^{in\theta}$, where $\theta$ is the frequency of the pair. Their contribution to the attention score is

$$
\operatorname{Re}\left[u\,\bar{v}\,e^{i(m-n)\theta}\right],
$$

so only $m - n$ enters. With one axis and raster order, the difference for a step $(\Delta a, \Delta b, \Delta c)$ in the grid of the constructed scan is $576\,\Delta a + 24\,\Delta b + \Delta c$, and each pair responds to this sum. A pair with $\theta = 2\pi/24$ would respond to the column alone, because 24 and 576 are whole turns. The usual frequencies fall in a geometric series and do not contain this value, although one of them may lie near it.

With three axes, a pair of the column group contributes $\operatorname{Re}[u\,\bar{v}\,e^{i\Delta c\,\theta}]$, whatever the other two steps are. This is the precise sense in which the relation is easier to express. The scheme has a price as well. Each direction has only a third of the pairs, so the resolution of each is described by fewer frequencies. And a score is a sum over the groups, so a head that wants “the same row *and* one column to the right” still has to combine them.

The coordinate counts tokens and not millimetres. If one scan has tokens of 16 mm and another of 24 mm, the same offset means different distances. In the constructed scan and in NV-Reason-CT the spacing is always the same, and the problem does not arise. FORA, a model for CT scans of many body regions, encodes the position in millimetres [Er et al. 2026, Section 4.3 Image encoder] in its encoder instead.

**To remember.** Three axes let one group of pairs respond to one direction alone, at the price of fewer frequencies for each direction. If your scans differ in spacing, check whether the coordinate counts tokens or millimetres.

## 3. Position given in other ways

**In short.** The position can also be stated without changing the attention of the language model. One can write the number of each slice as text between the slices, or attach a code for the place to the vector of each token. These ways are simple and work with any language model. Each has a trap. A slice number says nothing in millimetres unless the distance of the slices is known, and a code for the place may be ignored in training.

### Slice numbers as text

Many models receive a CT scan as a series of images. MedGemma 1.5 encodes each axial slice separately, and the prompts of its evaluation contain the number of the slice as words between the images [Sellergren et al. 2026, Section 3.2 New Multi-Modal Evaluations, ‘3.2.1 Condition Classification from 3D CT and M…]. The direction from the feet to the head is thus given in text, which every language model can read, and which it can repeat in a report (“slice 37”). The other two directions are left to the order of the tokens within a slice and to the encoder, which sees each slice as a single image.

The number of slices is limited. The model takes at most 85 slices, or 21,760 tokens [Sellergren et al. 2026, Section 2.3 Preprocessing, ‘2.3.1 Preprocessing of Volumetric Images’], and from a longer scan it takes slices at equal distances [Sellergren et al. 2026, Section 2.3 Preprocessing, ‘2.3.1 Preprocessing of Volumetric Images’]. Each slice has 256 tokens, so the same place in the next slice lies at least 256 places further on in the sequence . If a scan of 240 slices of 1.5 mm is reduced to 85, one step of the number stands for 2.8 slices, or 4.2 mm. In a scan of 85 slices of 5 mm it stands for 5 mm . Whether the prompt gives the number in the original scan or the number among the selected slices is not stated in the passage that we read. The prompts that the paper shows do not mention the distance of the slices.

> **Calculation.** Tokens per slice: 21,760 ÷ 85 = 256

> **Calculation.** Meaning of one step of the slice number: 240 ÷ 85 = 2.8 slices, 2.8 × 1.5 mm = 4.2 mm; 85 slices of 5 mm: 5 mm

**To remember.** A slice number is a simple and readable position. State what it counts, and give the distance of the slices as well if sizes or distances matter.

### Codes and coordinates in the vector

The second way writes the place into the vector of the token before the language model sees it. The code can be added, as in the first transformer, or attached as additional entries. Two studies on CT attached it. ORCA appends the centre of each merged region (see Lecture 2.1 §4). OmniCT appends three codes, for depth, height, and width [Lin et al. 2026a, Section 2.1 Spatial Consistency Enhancement], and the projector then maps the longer vector to the width of the language model.

Such a code travels with the token. It survives another order, the removal of other tokens, and a language model with one axis. But it is an input like any other. The projector has to learn to pass it on, and the language model to use it. If the training contains few sentences that depend on the place, nothing forces it to.

A learned code can also be added in the encoder, which is how Brain3D extends an encoder for single images to volumes: a learned code for the depth is added to the known one for the plane [Barone et al. 2026, III-C Model Architecture, ‘III-C 1 3D Vision Encoder via Inflation’]. §5 returns to the sides in its reports.

**To remember.** A code in the vector survives changes of the order. Whether it is used depends on the training.

### OmniCT: three slices in one image

OmniCT shows a further point, the size of the step that a coordinate counts. Its encoder is made for photographs with three colour channels. The model places three neighbouring slices in the three channels [Lin et al. 2026a, Section 2.1 Spatial Consistency Enhancement] and calls the result a unit. A single slice is copied three times, so the same encoder serves both. The code for the depth is attached to the units, and one step of it therefore stands for three slices. In which of the three slices a small nodule lies, the coordinate cannot say. It can only be read from the content of the token, if the encoder has kept it.

The authors compared the model with and without a module that contains the composition of slices, the attached codes, and the projector, while the composition of slices and the projector were the same [Lin et al. 2026a, Section 4.2 Ablation Analysis]. We conclude that only the codes changed. On questions, descriptions, and reports [Lin et al. 2026a, Table 3] for 3D scans from three public collections the mean score rose from 62.17 to 63.68 [Lin et al. 2026a, Table 1]. With their module for organs in place, it rose from 65.37 to 66.15 [Lin et al. 2026a, Table 1] . The scale runs from 0 to 100 and mixes exact answers with the overlap of words. No intervals or repeated trainings are reported, and the starting value for single slices appears as 79.38 in the text [Lin et al. 2026a, Section 4.2 Ablation Analysis] and as 78.68 in the table. On questions about single slices, for which a depth has no meaning, the score rose by about as much, from 78.68 to 80.14 [Lin et al. 2026a, Table 1] by the table, and by half as much from the value in the text. With the module for organs, where text and table agree, it rose from 80.74 to 81.45 [Lin et al. 2026a, Table 1], by 0.71 against 0.78 on scans. The gain on scans is therefore no clear sign that the model used the depth better. It was not reported separately for questions about the place, so the study does not say whether the codes helped with the place.

> **Calculation.** Gain with the attached codes: Without the organ module: 63.68 − 62.17 = 1.51; With it: 66.15 − 65.37 = 0.78; Single slices, without it: 80.14 − 78.68 = 1.46, or 80.14 − 79.38 = 0.76 from the value in the text; Single slices, with it: 81.45 − 80.74 = 0.71

**To remember.** A coordinate is only as fine as the step that it counts. A gain in a mean score that appears on single slices as well does not show that the depth was used.

## 4. Position after compression

**In short.** Few models pass on every token. If blocks of neighbours are averaged, the result is a coarser grid with the same directions. If tokens are removed, the rest can keep their original coordinates, or they can be numbered again from the beginning. In the second case the grid is lost: tokens from different rows and from both lungs move together. Learned queries give up the grid altogether, and what remains of the place must be in their vectors.

### A coarser grid

Averaging blocks of 2 × 2 × 2 tokens turns the grid of the constructed scan into one of 12 × 12 × 12, or 1,728 tokens. Neighbours now lie 1, 12, and 144 places apart, and each step is 32 mm. With three coordinates and 20 words before the scan, the question starts at position 32 . The nodule lies in the token (4, 7, 3). Its side is as clear as before, and its height is known only to 32 mm. ULTRA, a model that joins blocks of this size, lets its tokens keep their places in three coordinates [Yu et al. 2026, Section 3.3 Report Generation].

> **Calculation.** Coarser grid: 12 × 12 = 144 tokens per layer; Question with one axis: 20 + 1,728 = 1,748; With three axes: 20 + 12 = 32

**To remember.** A regular reduction keeps the directions of the grid and makes its steps longer.

### Removed tokens

Pruning keeps some tokens and discards the others (see Lecture 2.1 §4). The kept tokens no longer fill a grid. There are two ways to number them. They can keep the numbers or coordinates that they had, with gaps between them. Or they can be numbered again, 0, 1, 2, and so on, as happens if a program treats them as an ordinary shorter sequence.

Take the row of the nodule, with the columns 0 to 23, and suppose that a rule keeps the columns 2 to 7 in the right lung and 16 to 21 in the left. The last kept token on the right and the first on the left are nine columns apart, or 144 mm, with the heart and the large vessels between them. After renumbering they are neighbours .

> **Calculation.** Gap between the lungs in one row: Original columns: 16 − 7 = 9, or 9 × 16 = 144 mm; Renumbered: 6 − 5 = 1

The rows change as well. If each row keeps a different number of tokens, a step to the next row no longer has a fixed offset. With all rows full, the column was the remainder of a division by 24. Now no such rule exists, because the length of each row depends on what the rule of selection kept in this patient.

Three coordinates per token make the first way natural. The nodule’s token keeps (28, 34, 26), whatever was removed around it. They do not protect against the second way. If the kept tokens are treated as a new small grid, their coordinates are as wrong as a new single number.

**Figure 3.** The grid after pruning and renumbering. First grid: one axial layer of 24 × 24 tokens, in which a constructed rule keeps the most lung-like tokens. The colours mark the right and the left half of the chest. Second grid: the same kept tokens in the places that their new numbers suggest, if they are read as rows of 24. *Try:* keep more tokens. The halves return to their places only when nothing is removed. *Simplified:* the rule of selection is ours and knows only the outline of two lungs.

In Figure 3 the two lungs are mixed in every row after renumbering. The content of the tokens is unchanged, so a model can still recognise a token of the right lung if the encoder has marked it as such.

Papers on pruning rarely say which numbering they use. Photon, which removes tokens according to the question, states that they are removed together with their positional encodings [Fang et al. 2026, Section 1 Introduction]. We read this as saying that the kept ones retain theirs, but the paper does not state it.

**To remember.** If tokens are removed, keep the original coordinates of the rest. In a system that you did not build, look in the code, because the paper may not say it.

### Queries

Learned queries return a fixed number of vectors in the order of the queries (see Lecture 2.1 §3). The number of a query says nothing about the body, and no scheme in the language model can repair this. Only what the query took from the tokens can carry the place.

This affects comparisons of projectors. In the largest controlled comparison on 3D CT among the held papers, the authors gave the language models of the Qwen3-VL family three coordinates for projectors that keep the grid, and one axis for projectors with queries [Suprijadi et al. 2026, Section 2.5 Language Models]. This is a sensible choice for each projector. The study used one of these models, Qwen3-VL-2B, wherever it does not say otherwise [Suprijadi et al. 2026, Section 3.3 Training Setup]. Its comparison of grid and queries is therefore also a comparison of two position schemes, and the shares of the two cannot be separated.

Queries can be given fixed places. Ker-VLJEPA divides the scan into 32 zones along the body, and each query reads only the slices of its zone [Bumgardner et al. 2026, III-B Architecture Overview, ‘III-B 1 Visual Encoder: Zone-Constrained Cross-Attention’]. The number of an output then states the height again, from the top of the lungs to the bottom. The side is not part of this order.

**To remember.** With free queries, the order of the outputs says nothing about the body. If such a model names a side correctly, it read the side from the content.

## 5. Measured side and place

**In short.** Eleven public CT encoders were asked which of two sentences names the correct side. They were right in 49.5% to 65.7% of the cases, where guessing gives 50%. One of them, COLIPRI, has positions along three axes and still reached only 51.0%. Its training may have contained mirrored scans, which is a second possible cause. For this encoder, three axes were thus not enough to pass the test, in which an encoder compares a scan with sentences and writes no report. For the side in written reports there are a few measurements on chest CT and one on the brain, each by the authors of a model. A report that names both sides whenever it finds something can score well on some of these measures without knowing the side. One model with three axes named the other side of an effusion in all 55 mirrored scans that were counted, so it reads this side from the image. No experiment in the held papers trains the same CT model with one and with three axes and then tests the side. Whether three coordinates improve the side in CT reports is therefore open.

### Purpose and evidence

The report on NV-Reason-CT explains its three coordinates by their use: they are meant to support statements about the place, such as the side of a finding in the kidney [Myronenko et al. 2026, Section 2.3 Generative CT vision–language models]. The training also contains questions on the side, balanced between left and right [Myronenko et al. 2026, Section 4.2 Data Curation]. What this report does not contain is a score for the side, or a comparison with a second model that has only one axis. Its authors say themselves that the contributions of the parts still have to be separated [Myronenko et al. 2026, Section 6 Limitations].

This is not a fault of the design. The reasons for it are good. But a reader who remembers “uses three coordinates, therefore knows the side” has turned a purpose into a result. The strong scores of the model on the 18 findings of CT-RATE do not help either, because their labels do not state a side.

**To remember.** Three separate statements need three separate proofs: the model receives the position, the model uses it, and its reports name the correct side.

### Side in the encoder

The study on ORGANIC-3D tested eleven public encoders (Liu et al. 2026b). For a report sentence that names the side of a finding [Liu et al. 2026b, Section 3.1 Image-text alignment tasks, ‘Laterality’], the encoder compares the scan with this sentence and with a copy in which left and right are exchanged. The score is the share of sentences for which the correct version wins, averaged over sentences with “left” and with “right” [Liu et al. 2026b, Section 3.4 Alignment metrics]. Because of this average, an encoder that always prefers “right” gets 50%, like one that guesses.

On the test part of CT-RATE, with 3,002 chest scans [Liu et al. 2026b, Section 4.1 Datasets], the public encoders reached between 49.5%, by CT-VocabFine [Liu et al. 2026b, Table 1], and 65.7%, by ItemizedCLIP [Liu et al. 2026b, Table 1]. Eight of the eleven stayed below 56%. On 5,109 abdominal scans of the Merlin data set, the range was 49.1% [Liu et al. 2026b, Table 1] to 57.8%. The paper does not say how many sentences named a side, and it gives no intervals. We cannot say, therefore, whether 52% differs from chance.

**Figure 4.** Encoders and the side of a finding. Share of report sentences for which an encoder prefers the correct side to the exchanged one. The line at 50% is chance. Filled points are public encoders, tested by the authors of ORGANIC-3D. Open points are their own models. *Try:* change to the abdominal scans of the Merlin data set. *Simplified:* the paper gives no intervals and no number of sentences, so small differences between the points may be chance.

Figure 4 shows all values. The authors’ own encoder reached 76.9% on CT-RATE [Liu et al. 2026b, Table 1] and 63.8% on the Merlin data.

This shows that the side can be taught, and the paper lets us see at which step. All steps start from the encoder COLIPRI and use the same public data. The table gives the side score after each addition.

| Step                                                                    |                           CT-RATE | Merlin data |
|:------------------------------------------------------------------------|----------------------------------:|------------:|
| Further training alone                                                  | 52.7% [Liu et al. 2026b, Table 4] |       52.0% |
| Separate queries for the organs, among them the right and the left lung | 68.7% [Liu et al. 2026b, Table 4] |       66.2% |
| Each sentence compared with the query of its organ                      | 74.9% [Liu et al. 2026b, Table 4] |       63.8% |
| Four additional losses together                                         | 76.9% [Liu et al. 2026b, Table 4] |       63.8% |

One of the four losses in the last step concerns the side directly: for a mirrored scan, the sentence with the exchanged side must win [Liu et al. 2026b, Section 3.2 ORGANIC-3D encoder, ‘Encoder training losses’]. The step added 2.0 points on CT-RATE and nothing on the Merlin data, and the authors themselves describe the side score as similar before and after it [Liu et al. 2026b, Section 4.5 Ablation studies, ‘The ORGANIC losses train alignment at no cost in accuracy’]. The mirror loss was not tested alone, so its own share is unknown. Nearly all of the gain had come before, from the division into organs, and no step changed the position scheme. Each step is one training, tested by the authors (see also Lecture 1.2 §3).

Two limits belong to this result. First, it concerns the match between a whole scan and a sentence. The two sentences differ in a single word, and nothing in the usual training rewards the encoder for noticing it. The visual tokens may contain the side even if this match does not show it. Second, a language model that is trained on these tokens may learn to use what the match ignores. The paper lists no side score for the language models that it tested.

A second study looked at the tokens themselves. STAT trains a small network on the frozen encoder and lets it mark the token that fits a finding best. It was tested on 542 scans whose outlines and reports were not used in training. The encoder had, however, seen the images of 200 of them in its pretraining [Durugöl et al. 2026, Appendix G Training and evaluation details]. For the side and the lobe, the paper gives only values for all scans together, and a program supplied the outlines of lobes and lungs [Durugöl et al. 2026, Appendix G Training and evaluation details]. The best token lay on the side that the text names with a balanced accuracy of 81%, the mean over the sides, where chance is 50%, and in the named lobe in 61%, where chance is 20% [Durugöl et al. 2026, Table 3]. These are the authors’ figures for their own method. The place of a finding can thus be found in the grid of an encoder far better than chance. This is a score for tokens, not for written sentences.

**To remember.** Most public encoders hardly prefer the sentence with the correct side. This shows a weakness of the match between scan and text, and it does not prove that the tokens lack the side.

Side scores of the tested encoders, for looking up

| Encoder                                   | CT-RATE, 3,002 chest scans | Merlin data, 5,109 abdominal scans |
|:------------------------------------------|---------------------------:|-----------------------------------:|
| CT-VocabFine                              |                      49.5% |                              50.6% |
| SPECTRE                                   |                      50.4% |                              50.9% |
| RADAR+, trained on the Merlin data only   |                      50.7% |                              50.4% |
| COLIPRI                                   |                      51.0% |                              49.5% |
| Merlin model                              |                      51.3% |                              53.2% |
| ViSD-Boost                                |                      51.8% |                              49.1% |
| fVLM                                      |                      52.4% |                              50.7% |
| RADAR+, as published                      |                      52.9% |                              57.8% |
| CT-CLIP                                   |                      55.2% |                              50.9% |
| HLIP                                      |                      60.2% |                              52.1% |
| Jolia                                     |                      61.4% |                              57.8% |
| ItemizedCLIP                              |                      65.7% |                              50.9% |
| *COLIPRI, trained further by the authors* |                      52.7% |                              52.0% |
| *ORGANIC-3D, the authors’ model*          |                      76.9% |                              63.8% |

All values stand in one table of the paper [Liu et al. 2026b, Table 1]. RADAR+ appears with two versions, so the twelve public rows belong to eleven encoders. The sentences come from the reports of each data set.

**To remember.** Look at both columns before you choose an encoder by its side score. The public encoder with the highest score on the chest scans is close to chance on the abdominal ones.

### An encoder with three axes that misses the side

One of the eleven encoders comes close to the question of this lecture. The network of COLIPRI is a Primus-M [Wald et al. 2025b, Table 0.B.10], a transformer with rotary positions along three axes and no other position code [Wald et al. 2025b, Table 0.B.10]. Its layers thus receive the column of every token as a number of its own. In the test above it nevertheless preferred the correct side in only 51.0% of the cases on CT-RATE and 49.5% on the Merlin data [Liu et al. 2026b, Table 4], which is what guessing gives.

The training may be a second cause. The variant COLIPRI-C was trained with the default augmentation of nnU-Net [Wald et al. 2025b, Table 0.B.10], which in its original description mirrors scans at random along all axes [Isensee et al. 2019, Appendix D Details on nnU-Net’s Data Augmentation], and the paper does not say whether mirroring was switched off. We infer that, if it was kept and the reports were not changed, the training itself taught the encoder to ignore the side (see Lecture 1.1 §4), and the score then says little about the three axes. The paper with the test of the side also does not say which released variant of COLIPRI it used.

The steps of ORGANIC-3D complete the picture. They start from the same network with the same three axes. Further training alone left the side score at 52.7%, and with separate queries for the organs it rose to 68.7%. The position was available in both versions. What this step changed was how the tokens were collected.

For this encoder, with its training, the position scheme alone was therefore not enough. This is the most direct evidence that we found in the held papers, and it concerns one encoder. COLIPRI was tested by comparing a whole scan with two sentences. It is not a report generator, and three axes in a language model were not tested here. The result also does not show that the three axes are useless, because no version of COLIPRI without them was tested on the side.

**To remember.** Do not infer from three axes that an encoder separates the sides, and test it. One encoder with three axes chose the correct side hardly more often than guessing would.

### Side in generated reports

Four studies scored the side in written reports. They do not measure the same thing.

| Study              | What was scored                                                                                           | Cases                             |
|:-------------------|:----------------------------------------------------------------------------------------------------------|:----------------------------------|
| Brain3D            | side of the lesion in the report, read by rules                                                           | brain MRI, about 94 test subjects |
| DCP-PD             | yes or no for each side and lobe, for four findings, read by a language model                             | 3,039 chest scans                 |
| MedScribe          | side of pleural effusion                                                                                  | 302 chest scans                   |
| Lee and colleagues | share described on both sides, among findings that the report states and the reference places on one side | 901 pairs of finding and scan     |

**In the brain.** Brain3D writes short reports on brain scans made by magnetic resonance imaging (MRI), and its authors measured the side directly (Barone et al. 2026). Rules read left, right, or both sides [Barone et al. 2026, IV-D Evaluation Metrics] from the generated and the reference text. The F1 was 0.689 for the full model [Barone et al. 2026, Table in IV-D Evaluation Metrics], with a 95% interval from 0.61 to 0.76, and 0.658 when only the projector was trained [Barone et al. 2026, Table in IV-D Evaluation Metrics], with an interval from 0.58 to 0.74. MedGemma 1.5, which reads slices, had 0.526 [Barone et al. 2026, Table in IV-D Evaluation Metrics], and Med3DVLM 0.300. The authors do not say that these two were trained further on the training part of this data set, so the difference may come from the training as well as from the reading of volumes. It does not show an effect of the position scheme.

The most frequent error of the full model was an exchanged side, in about 15% of the scans with a tumour, although the form of the lesion was described correctly [Barone et al. 2026, IV-F Qualitative Analysis and Interpretability]. The authors suspect an ambiguous position and plan other position codes [Barone et al. 2026, V Conclusion and Future Work]. This is a plan and not a result. There is a second possible cause, which is our inference. The model averages all its tokens along the sequence to 32 vectors [Barone et al. 2026, III-C Model Architecture, ‘III-C 2 Visual Token Compression’] before the language model reads them. If the tokens stand in raster order, such an average can join tokens from both sides (§1). The paper states neither their order nor their number. The study has 468 subjects, of whom 20% form the test [Barone et al. 2026, IV-B Datasets and Preprocessing], so 15% are about 11 cases .

> **Calculation.** Cases with an exchanged side: Test: 20% of 468 = 94, with 20% of 369 = 74 tumours; 15% of 74 = 11

**In the chest.** DCP-PD and MedScribe measure the side for a part of the findings. Two of these need a word of explanation: consolidation is lung tissue whose air spaces are filled, for example with fluid and cells in pneumonia, so that this part no longer takes up oxygen. Ground-glass opacity is a milder haze through which the vessels remain visible, and it can be a sign of inflammation, of fluid, or of a tumour.

- **DCP-PD** gives a language model the output of a classifier as text, together with 256 visual tokens (Wang et al. 2026a). A second language model reads the generated and the reference reports of the 3,039 validation scans of CT-RATE and answers yes or no to questions such as “effusion on the right?” [Wang et al. 2026a, Section 3.3 Discriminative Modules]. Precision, sensitivity, and F1 are calculated for eight questions on the side (nodule, consolidation, ground-glass opacity, and pleural effusion, each right and left) and for fifteen on the lobe. The text states that the cues raised the F1 on both sets [Wang et al. 2026a, Section 4.2 Main Results], with one exception, consolidation in the right middle lobe. The values for the reports appear only as bars in figures. The cues themselves named the side and the lobe, so a gain can come from repeating a stated place. A second comparison left out the visual tokens. Its cues were different: they stated only whether each of the 18 findings is present [Wang et al. 2026a, Section 4.3 Ablation Studies], and no place. The macro F1 over the 18 findings stayed the same, 0.600 against 0.603 [Wang et al. 2026a, Table 8], but the answers on the lobe became worse [Wang et al. 2026a, Section 4.3 Ablation Studies]. This was to be expected, because the model without visual tokens received no information about the place. It shows that the visual tokens, here outputs of queries, carried some, and that the F1 over findings did not notice their absence. Neither comparison tests a position scheme.
- **MedScribe** measures the side of pleural effusion alone, on 302 scans of the CT-RATE validation set whose reference report states the side [Orlando et al. 2026, Section 3 Experimental Setup]. The authors call them clear cases. The F1 was 0.59 for the full system [Orlando et al. 2026, Table 1] and 0.70 for a variant that receives the results of all tools at once [Orlando et al. 2026, Table 1]. How left, right, and both sides enter this F1 is not explained. The four models tested beside it, among them MedGemma and CT-CHAT [Orlando et al. 2026, Section 3 Experimental Setup], did worse on the side [Orlando et al. 2026, Section 4 Results], with values only in a figure. The language model of MedScribe reads no visual tokens [Orlando et al. 2026, S6 Inference cost and latency analysis]. Programs outline the effusion, and the outline is divided at the middle of the body [Orlando et al. 2026, Section 2.2 Diagnostic Tool Invocation Pipeline]. The score thus says nothing about the position of visual tokens.

Lee and colleagues counted descriptions on both sides. In the reports of their model, on CT-RATE, they selected the cases in which the report states one of the labelled findings and the reference places it on one side only. In 51% of 901 such cases the report described the finding as present on both sides [Lee et al. 2026, Appendix C Paired Report Examples, ‘Finding presence and spatial description’].

**Place in general.** Two further studies of chest reports scored the place of findings, without separating the side. The authors of MS-VLM let a language model decide for each of the 3,039 validation scans of CT-RATE, which they use as their test set [Lee et al. 2024, Section 3.3 Implementation Details, ‘3.3.1 Datasets’], whether the place was right for all abnormal findings of the reference report [Lee et al. 2024, Section 3.4 Evaluation Metrics for Chest CT]. This held for 22.5% of the reports of their model [Lee et al. 2024, Table 2] and for 19.7% of those of CT2Rep [Lee et al. 2024, Table 2]. A study on the revision of reports asked questions about the reports of NV-Reason-CT, a model with three axes that others had built. The answers on location reached 43.3 of 100 points [Liang et al. 2026e, Table 10] before the revision. The score covers at most 393 reports, those that the method changed later and for which the benchmark has questions. In this benchmark, CT-FineBench, a place that the report does not mention counts as zero [Yuan et al. 2026a, Section 3.3 Evaluation Procedure, ‘Answer Comparison’]. A missing finding thus lowers this score as well. Neither number shows how often a side was wrong, and neither has a counterpart with one axis. Lecture 4.4 treats the scores for reports.

**To remember.** The side in reports has been measured for a few findings, in each case by the authors of one of the models compared. Before you compare two such numbers, look at which findings were counted and what happened to those that the report left out.

### What an F1 for each side misses

A calculation shows what an F1 for each side can and cannot tell. Suppose a report generator finds every effusion and never reports one that is absent, but does not know the sides, and always writes “on both sides”. What F1 does it reach on the questions “effusion on the right?” and “effusion on the left?”

The reference answers of DCP-PD [Wang et al. 2026a, Table 11] give the numbers. Of the 3,039 scans, 367 have an effusion [Wang et al. 2026a, Table 10], 303 on the right and 296 on the left. We make two assumptions: each scan with a side also counts among the 367, and the generator reports an effusion in these 367 scans and in no other. Then at least 232 have fluid on both sides, and at most 135, or 37%, on one side only. The generator is right for 303 of its 367 statements on the right side and misses none. Its F1 is 0.90 on the right and 0.89 on the left . For nodules the same rule gives 0.91 and 0.83 .

> **Calculation.** F1 of a report that always says “both sides”: At least 303 + 296 − 367 = 232 on both sides, at most 367 − 232 = 135 on one; Right: 2 × 303 ÷ (367 + 303) = 0.90; Left: 2 × 296 ÷ (367 + 296) = 0.89

> **Calculation.** The same for nodules, 1,372 scans, 1,144 right and 979 left: Right: 2 × 1,144 ÷ (1,372 + 1,144) = 0.91; Left: 2 × 979 ÷ (1,372 + 979) = 0.83

No real model detects without errors, so real values are lower. The linear classifier of DCP-PD, for example, reached 0.786 for an effusion on the right [Wang et al. 2026a, Table 15]. The calculation shows something else: an F1 of 0.8 for the right side is compatible with perfect and with absent knowledge of the side. Where many findings lie on both sides, as here, it measures mostly whether the finding was detected. If every finding lay on one side, half of them on each, the same generator would reach only 0.67. The calculation is no yardstick for the F1 of MedScribe, whose definition is not given and whose 302 scans are a selection.

A better score uses only the findings that the reference places on one side and that the report mentions. It counts four answers: the correct side, the wrong side, both, and none. For the generator above, “both” would then stand at 100%, and the correct side at 0%. For findings on both sides, count separately how often one side is missing.

**To remember.** Count the side only among findings on one side, and count “both” separately. An F1 for each side mixes detection with laterality.

### The usual place

There is a second way to be right without looking. Some places are more common than others, and a language model knows them from text. A study of questions about chest CT measured this (Kilicarslan 2026). A general model, Claude Opus 5.5 by Anthropic, answered questions from the collection CT-SpatialVQA once without the scan and once with a program in which it could open the slices. Three language models, two of them from the family of the tested model [Kilicarslan 2026, Section 2 Methods, ‘Jury’], judged the answers as a whole. The table does not show these verdicts. It shows the share of answers that name the correct side [Kilicarslan 2026, Figure 4], for findings whose side no question on the scan gives away. Among 256 findings on one side, 57% were on the right [Kilicarslan 2026, Section 3.3 Viewer access helps most for findings in unusual locations].

| Correct side named |                                                                           Findings on the left | Findings on the right |
|:-------------------|-----------------------------------------------------------------------------------------------:|----------------------:|
| Without the scan   | 33% [Kilicarslan 2026, Section 3.3 Viewer access helps most for findings in unusual locations] |                   61% |
| With the scan      |                                                                                            62% |                   61% |

Without the scan, the model tended to say “right”, which is the more frequent answer. With the scan, only the share for findings on the left rose. The equal share on the right does not show that the scan was of no use there, because different findings may have been named correctly. A test that reports a single number would hide this, and a test with findings mostly on the right would show almost no gain. The mean over the two sides, 47% without and 62% with the scan, shows it .

> **Calculation.** Mean over the sides: Without the scan: (33 + 61) ÷ 2 = 47%; With the scan: (62 + 61) ÷ 2 = 62%

The verdicts of the judges point the same way: they accepted 34.8% of the 256 answers without the scan and 53.1% with it [Kilicarslan 2026, Section 3.3 Viewer access helps most for findings in unusual locations]. The judge from another family gave a similar gain on its own [Kilicarslan 2026, Section 2 Methods, ‘Jury’], which the paper reports for the test as a whole.

CT-CHAT, tested by the same author, hardly gained from the scan: for findings on the left it went from 34% to 36% [Kilicarslan 2026, Section 3.4 CT-CHAT with and without the image]. With its learned queries it gives its language model no grid (§4), but its encoder, its training, and its language model differ from the other model as well. The comparison does not show that the queries are the cause.

For the general model there is a further limit. The program for viewing marks the patient’s left and right and asks for a check of the side [Kilicarslan 2026, Section 4 Discussion, ‘Limitations’]. A part of the gain may come from this aid. The study is a preprint by one author, each condition ran once, and no radiologist checked the answers. Lecture 4.4 describes it in full.

**To remember.** Report the side separately for findings on the left and on the right, beside a run without the scan. A model that knows only the usual place looks good on the usual side.

### Mirrored scans

A mirrored scan separates the image from the usual place. If a model takes the side from the image, its answer has to change when the scan is mirrored. If it repeats what is common, the answer stays.

A study of programs that generate artificial CT scans made this test with NV-Reason-CT, which it uses as a reader of findings (Panaccione et al. 2026). Among 71 real chest scans with an effusion on one side, the model read the effusion on the other side after mirroring in 55 of 55 scans [Panaccione et al. 2026, Appendix B Evaluators]. The authors conclude that it takes the side from the image, and for these scans the result is clear.

Three limits have to be added. The model served as a reader of single findings, and no written report was tested. The passage does not explain why 55 of the 71 scans were counted, or how the side was read from the model. The other 16 may be scans in which the model saw no effusion, but this is our guess. And the result for effusions need not hold for small findings such as a nodule of 6 mm.

The test does not show either that the three coordinates are the reason. When a scan is mirrored, the content of the tokens moves to other coordinates and changes with them. A model that reads the side from the content alone would pass as well.

**To remember.** NV-Reason-CT followed the image when it read the side of an effusion. Whether it used the coordinate or the content of the tokens, a mirrored scan cannot tell.

### Comparisons of position schemes

Which experiments changed the position scheme and little else? The held papers contain a few, and none of them tests the side in CT reports.

- **In an encoder, for outlines.** The authors of Primus added rotary positions along three axes to a transformer that outlines organs and tumours, in the abdomen and in the heart. The mean Dice over four data sets rose from 0.794 to 0.873 [Wald et al. 2025a, Table 3]. Dice measures the overlap of two outlines, from 0 to 1. The effect was uneven. For the heart, in MRI scans [Wald et al. 2025a, Section 3.1 Iterative Development Framework] and not CT, Dice went only from 0.917 to 0.924, and for the kidney with its tumours from 0.707 [Wald et al. 2025a, Table 3] to 0.869. Both versions also had learned positions, and two of the four runs without the rotary ones, those on the kidney and the liver, were unstable and repeated with other settings. The task depends on the place of each token. This is the strongest effect of a scheme on medical volumes in the held papers, and it concerns an encoder.
- **In a language model, for photographs and videos.** The authors of Qwen2-VL trained the same small model with one axis and with three. On three video tests the scores rose by 0.8 to 2.4 points, and on eight image tests the changes ran from −0.8 to +4.2 [Wang et al. 2024, Table 8] [Calculation: Three axes against one, in points: Videos: 47.4 − 46.6 = 0.8, 46.0 − 43.9 = 2.1, 57.9 − 55.5 = 2.4; Images: from 53.7 − 54.5 = −0.8 to 43.4 − 39.2 = 4.2].
- **As a feature of a region, for CT reports.** Reg2RG describes each organ by its appearance and, in a second version, also by its position and size [Chen et al. 2024g, VI Conclusion]. The F1 of the 18 findings, read from the reports by the program RadBERT [Chen et al. 2024g, IV-A Datasets and Evaluation Metrics] and with an averaging that the paper does not state, was 0.195 with the whole scan alone [Chen et al. 2024g, Table in IV-D Ablation Study, ‘IV-D 1 Local Feature Decoupling Strategy’]. With the organs cut out of the scan, which removes their position and size, it was lower, and the added position and size raised it from 0.141 [Chen et al. 2024g, Table in IV-D Ablation Study, ‘IV-D 1 Local Feature Decoupling Strategy’] to 0.210 [Chen et al. 2024g, Table in IV-D Ablation Study, ‘IV-D 1 Local Feature Decoupling Strategy’]. The gain thus mostly makes up for the loss against the whole scan. Position and size were added together, and the side was not scored.
- **As attached codes, for CT questions.** OmniCT gained 1.5 and 0.8 points in a mean score (§3), and about as much on single slices. In the study on ORCA, a coordinate that was attached to the averages of a regular grid raised the share of correct answers on the place of organs from 64.9% to 70.1% (see Lecture 2.1 §4). This is the closest result to our question. It concerns whole organs in a test by one group, and in a later study of the same group the order of the methods depended on the language model.

A comparison of two published models does not belong in this list. Models with three axes also differ from others in their encoder, their data, the size of their language model, and the number of their tokens. A better score of one of them is no evidence for its position scheme.

**To remember.** Position schemes made a clear difference where the task is the place itself. For the side of a finding in a CT report, the held papers contain no measurement of the effect.

### A test for the use of position

The missing experiment can be described. This design is ours and has not been carried out.

1.  **Two models, one difference.** Train the same encoder, projector, and language model twice, once with one number per token and once with three coordinates, on the same data and with several repetitions. A third version with one number and small steps separates the range of the numbers from the directions (§2).
2.  **Findings on one side.** Test findings that the reference places on one side, with left and right equally frequent or scored apart. Count correct, wrong, both, and none.
3.  **An exchange of the coordinates.** Give each visual token the mirrored column, $23 - c$ instead of $c$, and leave its vector unchanged. If the named side changes, the model reads the coordinate. If it does not, the side comes from the content of the token, from its place in the sequence, which the exchange leaves unchanged and which recurrent layers read (§2), or from the usual place. A mirrored scan and a run without the scan separate the usual place from the other two (see Lecture 2.3 §4).

The third step needs no training and can be applied to any model with three coordinates whose code is open. It has a weakness: the content and the coordinate now contradict each other, which never happened in training, and the answer may simply become worse. Only a change to the opposite side is informative, and guessing alone would give it in half of the cases. As a control, mirror the rows from front to back in the same way. This contradicts the content too, but should leave the side unchanged. The model reads the column if the side changes clearly more often than in this control.

The number of findings limits the result. With 256 findings on one side, the 95% interval of a share near one half is ±6 points, and with 100 it is ±10 . Two versions tested on the same findings can be compared more precisely (see Lecture 1.3 §4), but a gain of 2 points, the size of some gains in Qwen2-VL, still needs many. If the two versions disagree on a fifth of the findings, the interval excludes zero from about 1,900 findings on . With this number, however, a real gain of 2 points would be missed in about half of such tests. To find it in 80% of them, about 3,900 findings are needed .

> **Calculation.** Half width of a 95% interval: 1.96 × √(0.5 × 0.5 ÷ 256) = 0.061; 1.96 × √(0.5 × 0.5 ÷ 100) = 0.098

> **Calculation.** Findings for a gain of 2 points: Standard error of a paired difference: √(share of disagreement ÷ number); 1.96 × √(0.2 ÷ n) = 0.02; n = 0.2 × (1.96 ÷ 0.02)² = 1,921

> **Calculation.** Findings for a chance of 80% to find the gain: For 80%, 0.84 standard errors are added: 1.96 + 0.84 = 2.80; n = 0.2 × (2.80 ÷ 0.02)² = 3,920

**To remember.** To show that a model uses position, change the position and nothing else, and look at the side that it names.

## 6. Summary

- **Neighbours are separated.** In raster order, the neighbours of a token in the constructed scan lie 1, 24, and 576 places away, although all of them are 16 mm away. The right and the left half of the chest alternate in 576 pairs of short stretches.
- **Three coordinates separate the directions.** The question after the scan then starts at position 44 and not at 13,844, and each side is one interval of the column. The number of tokens and the memory stay the same.
- **Position can be stated in other ways.** Slice numbers in the text and codes in the vectors work with any language model. A number means only what it counts, which may be a slice, a group of three slices, or a token.
- **Compression can destroy the grid.** Averages make it coarser, renumbering after pruning mixes its rows, and free queries give it up.
- **Most public encoders hardly prefer the sentence with the correct side.** Eleven of them reached 49.5% to 65.7% on 3,002 chest scans of CT-RATE, where chance is 50%. The match between scan and text was tested, and not the content of the tokens.
- **Three axes were not enough in one encoder.** COLIPRI, an encoder with positions along three axes, reached 51.0% in this test. Its training may have contained mirrored scans, which is a second possible cause. This concerns one encoder that compares scans with sentences, and not a model that writes reports.
- **The side in reports has been measured for a few findings.** Brain3D measured it for the brain, and DCP-PD and MedScribe for some findings in the chest. In the reports of the model by Lee and colleagues, 51% of 901 findings that the reports stated and the reference placed on one side were described on both.
- **An F1 for each side can mostly measure detection.** In CT-RATE, where many effusions lie on both sides, a report that finds every effusion, invents none, and always names both sides reaches about 0.90.
- **The side can be learned from the image.** Separate queries for the organs raised the side score of one encoder from 52.7% to 68.7%, and all steps together to 76.9%. NV-Reason-CT read an effusion on the other side in 55 of 55 mirrored scans.
- **No test in the held papers isolates the position scheme for the side in CT reports.** What a scheme makes easy and what a model does remain two statements.

**To remember.** A numbering that keeps the directions of the body apart needs no more memory, but none of the held papers shows that it improves the side in CT reports. If you choose it, test the side all the same.

## 7. Open questions

- **Does a third axis improve the side in CT reports?** The experiment of §5 would answer it. It needs trainings that differ only in the numbering, several for each version, because two trainings differ by chance as well. It also needs about 3,900 findings on one side for a chance of 80% to find a gain of 2 points, if the two versions disagree on a fifth of the findings.
- **Do language models read the coordinate or the content?** The exchange of the column index would show it for any open model with three coordinates. A mirrored scan cannot, because it changes both. The held papers contain no such test.
- **What does a loss on mirrored scans add?** ORGANIC-3D was trained with one, but only together with three other losses. A training with this loss alone would show its share.
- **How much of the side do the visual tokens contain?** The scores of encoders come from the match with a sentence. A small network trained to name the side of a finding from the tokens of an organ would test the content itself.
- **Is “lower” easier than “right” for a model with one axis?** The numbering suggests it. A comparison of errors in height and in side on the same scans would test it, provided that the scores are compared with their different chance levels.
- **What do coordinates in millimetres add?** They matter only if the spacing varies. A test would mix scans of several spacings and ask for sizes and distances.
- **What does pruning do to the side?** The studies of pruning on CT that Lecture 2.1 describes were scored mostly by words and by answers to questions. In questions on the location of organs, asked by the authors of a rival method, one rule of pruning did worse than an average over the grid, 52.7% against 64.9% right answers with 216 tokens [Liang et al. 2026c, Text generation results]. None of the studies reports whether kept tokens were renumbered and what this did to the side.

**To remember.** If you have an open model with three coordinates, begin with the exchange of the column index. It needs no training, whereas the comparison of one axis with three needs several trainings of each version.

## 8. Check yourself

**Explain**

1.  Why can a language model with one number per token still learn to tell right from left?
2.  A paper writes: “Our model uses three-dimensional positions and therefore knows where a lesion lies.” What does the scheme give, and what is missing?

**Estimate**

3.  After averaging, a scan has 20 × 20 × 20 tokens. How far apart are the neighbours in the three directions? Which number has the token (5, 3, 16), and which has its mirror image?
4.  The prompt has 30 text tokens before this scan. Where does the question start with one axis and with three?
5.  A scan of 64 slices is encoded slice by slice, with 16 × 16 tokens each. Which grid side decides where the question starts with three axes?
6.  A test set has 200 scans with an effusion, 150 on the right and 100 on the left, and some on both. A generator finds all of them, reports no effusion that is absent, and always writes “on both sides”. Calculate its F1 for the right and for the left.

**Diagnose**

7.  A model reports a nodule in the left lower lobe. The scan shows it in the right lower lobe. Name four possible causes, and one check for each.
8.  After pruning, a model names the wrong side more often, although the tokens of the findings were kept. What do you look for first?
9.  Model A with three axes names the side correctly in 72% of the cases, and model B with one axis in 64%. A has a different encoder and twice as many tokens. What can you conclude?

**Decide**

10. You have an open model with three coordinates and no money for training. Which test do you run to find out whether it uses the column?
11. Findings in your test set are on the right in 70% of the cases. How do you report the result for the side?

Answers

1.  The number contains the column as the remainder of a division by the length of a row, and a network can learn this if the grid is always the same. The encoder may also have written the side into the content of the token (§1).
2.  The scheme gives three separate directions, so a relation such as “to the right of” is simple to express. Missing is a test that the model uses them, and one that its reports name the correct place. If another model is compared, only the scheme may differ. COLIPRI is an example in which the scheme was not enough: this encoder has three axes and chose the correct side in only 51.0% of the cases, and it is not known whether mirrored scans in its training contributed (§5).
3.  The neighbours are 1, 20, and 400 places apart. The token has the number 5 × 400 + 3 × 20 + 16 = 2,076. The mirrored column is 19 − 16 = 3, so its mirror image has the number 2,063, only 13 places away (§1).
4.  The grid has 8,000 tokens. With one axis the question starts at 30 + 8,000 = 8,030, and with three at 30 + 20 = 50 (§2).
5.  The number of slices, 64, because it is the largest side. With 30 text tokens before the scan, the question would start at 94 (§2).
6.  For the right, it makes 200 statements, of which 150 are correct, and it misses none: 2 × 150 ÷ (200 + 150) = 0.86. For the left, 2 × 100 ÷ (200 + 100) = 0.67. At least 50 scans have fluid on both sides, and at most 150 on one. The generator knows none of the sides (§5).
7.  The scan was mirrored: check the affine and the position of the heart (see Lecture 1.1 §4). The encoder does not separate the sides: test it with exchanged sentences. The language model does not use the position: exchange the coordinates. The model gave the usual answer: run it without the scan. If the answer without the scan is also “left”, the scan may have played no part (§5).
8.  How the kept tokens are numbered. If they are numbered from the beginning again, tokens of both lungs move together, and the rows lose their fixed length (§4).
9.  That A is better as a whole on this test. The scheme, the encoder, and the number of tokens changed together, so the difference cannot be assigned to one of them. An interval for the difference is missing as well (§5).
10. Give each visual token the mirrored column index and leave its vector unchanged. Mirror the row index as a control, which should not change the side. If the named side changes to the opposite one clearly more often with the mirrored column than in the control, the model reads the index. If it does not, the side may come from the content, from the place in the sequence, or from the usual place. Add a run with the mirrored scan, which should change the side in any model that looks at the scan, and a run without the scan (§5).
11. Separately for findings on the right and on the left, with the number of cases and an interval for each, and with “both” and “none” counted apart. Add the run without the scan. An answer that is always “right” reaches 70% overall, but 100% and 0% on the two sides (§5).

## 9. Limits of the evidence

The conclusions of this lecture rest on three kinds of evidence.

- **Calculated.** The offsets, the starting positions, and the effect of renumbering follow from the numbering and hold for the stated grid and order. The F1 of a report that always names both sides uses real counts from CT-RATE and two assumptions: every side belongs to a finding that is counted, and the generator detects without errors.
- **Measured, mostly by the authors of a model.** The side in encoders, tokens, and reports. Most of the papers are preprints of 2026, and of the scores for the side only those of Brain3D and of the study of the general model come with intervals.
- **Not measured.** The effect of a position scheme on the side in CT reports. We searched the held papers by words such as laterality, side, lobe, location, and rotary position. A study outside this collection would not have been found.

The reference is the written report in nearly all tests. A wrong side in a reference report counts as an error of the model, and we know of no figure for how often this occurs in CT-RATE.

**To remember.** Rely on the calculations for the stated grid and order, and repeat the measurements on your own model. Most of them come from authors who tested their own work.

Table of evidence

| Result                                                                                    | Source                                 | What was scored                                                                                                    | Cases and validation                                                                                   |
|:------------------------------------------------------------------------------------------|:---------------------------------------|:-------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------|
| Side, 49.5% to 65.7% for public encoders, 76.9% for the authors’ own                      | ORGANIC-3D’s authors                   | encoder, sentence against exchanged sentence                                                                       | CT-RATE test part, 3,002 chest volumes. Number of sentences and intervals not given                    |
| Side, 49.1% to 57.8% for public encoders                                                  | the same                               | the same                                                                                                           | Merlin data, 5,109 abdominal studies                                                                   |
| Side, 51.0% for COLIPRI, an encoder with three axes                                       | the same, others’ model                | the same                                                                                                           | the same scans, no version without the three axes, mirroring in training not stated                    |
| Side of one encoder, 52.7% to 76.9% in four steps                                         | the same, own model                    | the same                                                                                                           | the same scans, one training for each step                                                             |
| Side exchanged in 55 of 55 mirrored scans                                                 | Panaccione and colleagues              | NV-Reason-CT as a reader of findings, not of reports                                                               | 71 real chest scans with an effusion on one side, of which 55 were counted                             |
| Side 81%, lobe 61%                                                                        | STAT’s authors, own method             | place of the best token, balanced accuracy for the side                                                            | 542 scans of ReXGroundingCT, chest, of which the encoder had seen 200 without reports                  |
| F1 for the side, 0.689                                                                    | Brain3D’s authors, own model           | reports, by rules                                                                                                  | brain MRI, 468 subjects, internal test of 20%, 95% intervals, averaging of the F1 not stated           |
| F1 for side and lobe                                                                      | DCP-PD’s authors, own model            | reports, by a language model                                                                                       | CT-RATE validation set, 3,039 volumes, values only in figures                                          |
| F1 for the side of effusion, 0.59 to 0.70                                                 | MedScribe’s authors, own system        | reports                                                                                                            | 302 clear cases of CT-RATE, calculation of F1 not explained                                            |
| 51% described on both sides                                                               | Lee and colleagues, own model          | labelled findings that the report states and the reference places on one side                                      | 901 pairs of finding and scan, CT-RATE validation set                                                  |
| Correct side without and with the scan                                                    | Kilicarslan, others’ models            | answers that name the correct side                                                                                 | 256 findings on one side, CT-RATE validation set, one run                                              |
| Place right for all abnormal findings of the reference, in 22.5% and 19.7% of the reports | MS-VLM’s authors, own model and CT2Rep | reports, by a language model                                                                                       | 3,039 chest scans of CT-RATE                                                                           |
| Location 43.3 of 100 for NV-Reason-CT                                                     | Liang and colleagues, others’ model    | questions about the report, by a language model                                                                    | at most 393 reports, those that their method changed later                                             |
| Attached codes, +1.5 and +0.8 points                                                      | OmniCT’s authors, own model            | mean over questions, descriptions, and reports on 3D scans, with about the same gain on single slices by the table | M3D, CT-RATE, and 3D-RAD [Lin et al. 2026a, Section 4.1 Main Experiments], single runs                 |
| Three axes in an encoder, Dice 0.794 to 0.873                                             | Primus’ authors, own model             | outlines of organs and tumours                                                                                     | four data sets, abdomen (CT, one with some MRI) and heart (MRI), one split, two unstable runs repeated |
| Three axes in a language model                                                            | Qwen2-VL’s authors, own model          | questions on photographs and videos                                                                                | eleven tests, single runs                                                                              |

**To remember.** Read the third column first. Scores for sentences, for tokens, for reports, and for answers are different measurements, even if all of them concern the side.

## Further reading

- Su et al. (2021): rotary positions, with the derivation of the relative offset (Su et al. 2021).
- Wang et al. (2024): Qwen2-VL, three coordinates in a language model, and one of the few direct comparisons with one axis (Wang et al. 2024).
- Ge et al. (2024): smaller steps for visual tokens, and what happens beyond the trained range (Ge et al. 2024).
- Liu et al. (2026): ORGANIC-3D, tests of side and organ for eleven public CT encoders (Liu et al. 2026b).
- Barone et al. (2026): Brain3D, the side measured in reports, with intervals and an analysis of errors (Barone et al. 2026).
- Kilicarslan (2026): how much of a score for place comes from the scan (Kilicarslan 2026).

## References

- Bai et al. 2025b. Qwen3-VL Technical Report. https://arxiv.org/abs/2511.21631
- Barone et al. 2026. Brain3D: Brain Report Automation via Inflated Vision Transformers in 3D. https://arxiv.org/abs/2602.22098
- Bumgardner et al. 2026. Curriculum-Driven 3D CT Report Generation via Language-Free Visual Grafting and Zone-Constrained Compression. https://arxiv.org/abs/2603.23308
- Chen et al. 2024g. Large Language Model with Region-guided Referring and Grounding for CT Report Generation. https://arxiv.org/abs/2411.15539
- Durugöl et al. 2026. Clinical Reports Are Not Image Captions. https://arxiv.org/abs/2611.36039
- Er et al. 2026. Reliable and grounded reporting of any computed tomography scan with FORA. https://arxiv.org/abs/2611.32823
- Fang et al. 2026. Photon: Speedup Volume Understanding with Efficient Multimodal Large Language Models. https://arxiv.org/abs/2603.25155
- Ge et al. 2024. V2PE: Improving Multimodal Long-Context Capability of Vision-Language Models with Variable Visual Position Encoding. https://arxiv.org/abs/2412.09616
- Hamamci et al. 2024b. Generalist Foundation Models from a Multimodal Dataset for 3D Computed Tomography. https://arxiv.org/abs/2403.17834
- Isensee et al. 2019. Automated Design of Deep Learning Methods for Biomedical Image Segmentation. https://arxiv.org/abs/1904.08128
- Kilicarslan 2026. The Value of the CT in the Scores: A Text-Only Baseline and a Multimodal LLM CT Reader on CT-SpatialVQA. https://arxiv.org/abs/2612.03972
- Lee et al. 2024. Read Like a Radiologist: Efficient Vision-Language Model for 3D Medical Imaging Interpretation. https://arxiv.org/abs/2412.13558
- Lee et al. 2026. Closing the Perception-Report Gap in Chest CT Reporting through Autoregressive Finding Decisions. https://arxiv.org/abs/2611.36668
- Liang et al. 2026b. When Do Cheap Probes Predict Expensive Training? Probing 3D-CT Encoders for Text Generation. https://arxiv.org/abs/2607.22771
- Liang et al. 2026c. ORCA: ORgan-Centroid Aggregation for Training-Free 3D CT Visual Token Compression. https://arxiv.org/abs/2608.00345
- Liang et al. 2026e. Learning a Rule Bank to Revise 3D CT Reports with Independent Evidence. https://arxiv.org/abs/2611.28281
- Lin et al. 2026a. OmniCT: Towards a Unified Slice-Volume LVLM for Comprehensive CT Analysis. https://arxiv.org/abs/2602.16110
- Liu et al. 2026b. ORGANIC3D: Grounding 3D CT Vision Language Models in Organ Level Image Text Coupling. https://arxiv.org/abs/2611.23529
- Myronenko et al. 2026. NV-Reason-CT: 3D Visual Language Model for CT Analysis. https://arxiv.org/abs/2609.27511
- Orlando et al. 2026. MedScribe: Clinically Grounded CT Reporting through Agentic Workflows. https://arxiv.org/abs/2605.01779
- Panaccione et al. 2026. One, No One and One Hundred Thousand CTs: Testing Anatomical Control in Text-to-CT Generation. https://arxiv.org/abs/2611.33003
- Qwen/Qwen3.5-4B. Qwen/Qwen3.5-4B. https://huggingface.co/Qwen/Qwen3.5-4B/raw/main/README.md
- Sellergren et al. 2026. MedGemma 1.5 Technical Report. https://arxiv.org/abs/2604.05081
- Su et al. 2021. RoFormer: Enhanced Transformer with Rotary Position Embedding. https://arxiv.org/abs/2104.09864
- Suprijadi et al. 2026. Resolution Meets Reduction: Efficient Visual Context for 3D Radiology Report Generation. https://arxiv.org/abs/2608.08713
- Vaswani et al. 2017. Attention Is All You Need. https://arxiv.org/abs/1706.03762
- Wald et al. 2025a. Primus: Enforcing Attention Usage for 3D Medical Image Segmentation. https://arxiv.org/abs/2503.01835
- Wald et al. 2025b. Comprehensive language-image pre-training for 3D medical image understanding. https://arxiv.org/abs/2510.15042
- Wang et al. 2024. Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution. https://arxiv.org/abs/2409.12191
- Wang et al. 2026a. Enhancing Fine-Grained Spatial Grounding in 3D CT Report Generation via Discriminative Guidance. https://arxiv.org/abs/2604.10437
- Yu et al. 2026. ULTRA: A Unified Lifted Transformer for 3D CT Vision-Language Pretraining with 2D X-rays. https://arxiv.org/abs/2612.00288
- Yuan et al. 2026a. CT-FineBench: A Diagnostic Fidelity Benchmark for Fine-Grained Evaluation of CT Report Generation. https://arxiv.org/abs/2604.24001
