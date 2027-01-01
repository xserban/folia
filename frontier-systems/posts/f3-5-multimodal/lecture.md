# Multimodal models

Source: https://xserban.github.io/folia/frontier-systems/posts/f3-5-multimodal/ · Version 0.14 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Grattafiori et al. 2024, Section 7.3 Model Scaling], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture follows an image from its pixels into a language model, calculates what it costs, and shows what images, video, and sound change in training and serving at scale. This lecture builds on the count of operations in 1.1 and on the layers of a language model in 3.1 and 3.2, and §4 uses the idea of a pipeline from 4.3.*

## Introduction

The previous lectures of Part 3 describe a model that reads text. Many recent models also accept images, and some accept video and sound. Such models are called *multimodal*, and each kind of input is a *modality*. The language model inside them is largely the one that the previous lectures describe. This lecture explains what is added in front of it, and what the new inputs change in the cost, the training, and the serving of the whole.

Two properties of such inputs matter most at scale. The first is their length. A single image can occupy as many positions in the model’s context as several pages of text. In the image–text data of the vision experiments for Llama 3, a model that keeps its images outside the context (§1), an image has 2,308 tokens on average, whereas the text that belongs to it has 192 [Grattafiori et al. 2024, Section 7.3 Model Scaling]. The second is their uneven work. An image is usually processed by a separate network, the *encoder*, before the language model reads it, and the time that this takes depends on the image and not on the text. In training runs on 512 accelerators, parts of a batch with few or no images spent about 200 to 300 ms in the encoder, whereas parts with many images could take more than 1 s [Li et al. 2026g, Section 2 From LLM to MLLM Training]. In a synchronous training step, all other accelerators then have to wait.

**Running example.** The lecture follows one screenshot of 1,920 × 1,080 pixels into Qwen2.5-VL, a family of open models published by Alibaba in February 2025. Its report states nearly all the sizes that are needed to calculate every step. The language model is taken in two sizes, called 7B and 72B, behind the same encoder.

**Outline.** After the background, §1 follows the screenshot from its pixels to the language model and compares the ways of connecting the two. §2 shows how many tokens images, video, and sound produce in different models. §3 calculates the cost in operations, time, and memory, and describes how such models are trained. §4 explains how the uneven work of the encoder is distributed over many accelerators, and §5 what changes in serving. Three neighbouring subjects belong to other lectures: reading and decoding image files (see Lecture 2.5 §4), the share of image data in training (see Lecture 2.3 §3), and the comparison of two programs that process the same image (see Lecture 1.5 §3).

**To remember.** For any new kind of input, ask two questions first: how many positions of the context does it occupy, and how unevenly is its additional work distributed?

## Background

**In short.** The layers of a language model process lists of numbers, not words. An image can therefore enter the model once another network has turned it into lists of the same length. The lecture follows one screenshot into a model whose sizes are published.

### Vectors as input

A language model does not process words directly. The tokeniser divides a text into tokens, and each token is an entry of a fixed vocabulary (see Lecture 2.4 §2). The first step of the model replaces every token by a *vector*, a list of a few thousand numbers that is stored for this entry and learned in training. The length of the list is the *width* of the model. From this point on, all layers operate on a sequence of vectors.

Nothing in the layers requires that a vector comes from the vocabulary. If another network turns a part of an image into a vector of the same width, the vector can be placed in the sequence between those of the words, and attention relates the two in the same way as it relates two words. What has to be learned is the meaning: the network that produces the vectors, or the language model, must be trained until a vector for a part of an image represents its content in a form that the layers can use.

A position in the sequence that is filled by an image is called a visual token or image token. Inside the language model it costs what a text token costs, because it passes through the same layers and occupies the same memory. The work of the network that produced it is added (§3).

**To remember.** A language model can process any input that is converted into vectors of its own width. Each such vector occupies one position of the context and costs the language model as much as a text token.

### The running example

The screenshot has 1,920 × 1,080 pixels, a common screen size, and each pixel has three values, for red, green, and blue. It is sent to Qwen2.5-VL with a short question. The encoder of this family is a network with 32 layers of width 1,280 and about 0.63 billion parameters. The language model of the 7B version has 28 layers of width 3,584, with 6.5 billion parameters in its layers, and that of the 72B version has 80 layers of width 8,192, with 70.2 billion (Bai et al. 2025a). The parameter counts are ours, from the published widths [Bai et al. 2025a, Table 1] and numbers of layers [Bai et al. 2025a, Table 1]. They leave out the vocabulary, which image tokens do not use.

The two versions represent two common situations. In the first, the encoder is about a tenth of the language model. In the second, it is less than a hundredth.

Counting operations, and the symbols of this lecture

Operations are counted as in Lecture 1.1 §1. A forward pass through a network costs about 2 operations for each parameter and each token, and a training step about 6. In a mixture of experts, only the active parameters count (see Lecture 3.3). Attention adds a cost that grows with the length of the sequence. For a sequence of $q$ elements it is $4Lhq$ operations for each element, with $L$ layers and width $h$. A language model attends only to earlier positions, which halves this cost, and current kernels calculate only about half of the entries [Zadouri et al. 2026, Section 5 Empirical Evaluation, ‘Benchmark settings’]. For simplicity, the tables of this lecture count it in full, which overstates the reading of the screenshot by 2 to 4%.

| Symbol         | Meaning                                                                            |
|:---------------|:-----------------------------------------------------------------------------------|
| $k$         | number of patches that are merged into one token                                   |
| $N_{\mathrm E}$, $N$ | parameters of the encoder and of the language model that an element passes through |
| $m$, $T$ | image tokens and text tokens of a request                                          |
| $s_{\mathrm E}$         | the encoder’s share of the operations                                              |

**To remember.** Count 2 operations for each parameter and token in a forward pass, 6 in training, and only active parameters in a mixture of experts.

**To remember.** Always state the size of the language model beside a statement about the encoder, since the same encoder is a large part of one system and a negligible part of another.

## 1. From an image to the language model

**In short.** An image is resized, cut into small squares called patches, and processed by an encoder, which relates the patches to each other. A small projector merges neighbouring patches and gives each result the width of the language model. The results are inserted between the words of the question. Three other designs exist: layers that consult the image from outside the sequence, images as entries of the vocabulary, and models without an encoder.

An image file contains a grid of colour values, and a language model expects a sequence of vectors. This section first follows the screenshot through the most common design, an encoder with a projector. It then explains what the encoder contributes, and describes three designs that depart from this one.

### One screenshot, step by step

Figure 1 shows the five steps by which Qwen2.5-VL converts the screenshot into a part of its input.

**1. Resize.** The program resizes height and width to multiples of 28 pixels [Bai et al. 2025a, Section 2.1 Model Architecture], because this is the side of the square that will become one token. The nearest multiples are 1,932 and 1,092, so the screenshot is stretched very slightly.

**2. Cut into patches.** The image is divided into squares of 14 × 14 pixels [Bai et al. 2025a, Section 2.1 Model Architecture], called image patches. There are 138 in each row and 78 in each column, or 10,764 in total. A patch contains 14 × 14 × 3 = 588 colour values, and one matrix multiplication turns them into a vector of 1,280 numbers, the width of the encoder.

**3. Encode.** The sequence of 10,764 vectors passes through the 32 layers of the encoder. The number of vectors does not change. What changes is their content: each now describes its patch in relation to other parts of the image.

**4. Merge and project.** The projector combines the vectors of four neighbouring patches [Bai et al. 2025a, Section 2.1 Model Architecture], a square of 2 × 2, into one long vector, and two matrices [Bai et al. 2025a, Section 2.1 Model Architecture] convert this vector to the width of the language model, which is 3,584 for the 7B version. One vector now stands for 28 × 28 pixels, and 2,691 remain.

**5. Insert.** The 2,691 vectors are placed in the sequence of the language model, at the position where the image stands in the conversation, before or between the vectors of the words (Bai et al. 2025a).

The number of tokens can be calculated in advance from the size of the image: 69 × 39 = 2,691. A text of the same length has about 2,100 words. We assume rounding to the nearest multiple of 28 and no limit on the size.

> **Calculation.** From pixels to tokens: Width: 1,920 ÷ 28 = 68.6, rounded to 69 tokens; Height: 1,080 ÷ 28 = 38.6, rounded to 39 tokens; Resized image: 69 × 28 = 1,932 by 39 × 28 = 1,092 pixels; Patches: 138 × 78 = 10,764; Tokens: 69 × 39 = 2,691

> **Calculation.** The screenshot in words: 2,691 tokens ÷ 1.3 tokens for each word = about 2,100 words

**Figure 1.** The path of one screenshot from pixels to positions in the context of Qwen2.5-VL 7B. Cutting the image into patches produces 10,764 elements, and merging four neighbours into one leaves 2,691 tokens for the language model. *Try:* choose the larger image, which has four times as many pixels, and compare the number of tokens. *Simplified:* the grids are drawn schematically, and markers for the beginning and the end of the image are left out.

Three counts have to be distinguished, because reports use the word “token” for each of them. The first is the number of *patches*, which determines the work of the encoder. The second is the number of *tokens after the projector*, a quarter of the first in this family. The third is the number of *positions in the context*, which is the second plus any separators that a model inserts, for example between the rows of an image or between the frames of a video.

**To remember.** An image becomes tokens in five steps: resize, cut, encode, merge, and insert. Its number of tokens is the area of the image divided by the area of one token. Without a limit on the size, doubling both sides gives four times as many.

### What the encoder contributes

A patch of 14 × 14 pixels contains very little: a piece of a letter, an edge, or a uniform area. Its meaning depends on its surroundings. The encoder provides this context. The usual one is a vision transformer (ViT), a network of the same type of layers as the language model, in which patches take the place of words. Attention lets each patch read others, so that after some layers a vector can represent a part of a letter in a heading, and not only a dark curve.

It differs from a language model in one important respect. A language model may read only earlier positions, because it is trained to predict the next one. An image has no such order, and all its patches are available from the start. Each patch may therefore read patches on every side.

The encoder is often trained before it is connected to a language model. A common method is *contrastive* training on pairs of an image and its caption. The encoder and a small text network are adjusted so that the vectors of an image and of its own caption become similar, and those of an image and of another caption dissimilar. The encoder thereby learns to represent the content that captions mention. Details that captions seldom mention, such as small print, are learned less well.

The place of a patch in the image must also be stated, because attention alone does not know the order of its inputs. Lecture 3.1 §4 explains how positions are encoded for text, images, and video.

**To remember.** The encoder relates the patches of an image to each other before the language model reads them. It may read in all directions, because it does not predict what comes next.

### Cross-attention

The second design keeps the image out of the sequence. Additional layers are inserted into the language model, and in these layers the text consults the image. This is cross-attention: the *queries*, which express what is sought, come from the text, whereas the *keys* and *values*, which are searched and read, come from the encoder’s output (Lecture 3.2 explains the three terms). The sequence of the language model remains as short as the text.

The vision models of Llama 3 use this design, with an additional layer after every fourth layer of the language model [Grattafiori et al. 2024, Section 7.2 Model Architecture]. Its report names as an advantage that images do not have to pass through the feed-forward networks of the language model [Grattafiori et al. 2024, Section 7 Vision Experiments]. The price is the size of the additional layers: about 100 billion parameters for Llama 3 405B [Grattafiori et al. 2024, Section 7.2 Model Architecture], one for every four of the original model. Every text token passes through them whenever an image is present.

A small calculation shows when this pays. Let the additional layers have a quarter of the parameters of the language model, and take the averages of Llama 3’s data, 2,308 image tokens and 192 text tokens. With a projector, 2,500 tokens pass through the model. With cross-attention, 192 tokens pass through a model that is a quarter larger, which costs as much as 240 tokens in the original one, or about a tenth. The two designs cost the same if there is one image token for every four text tokens. If there are fewer, cross-attention is more expensive.

> **Calculation.** Prefill with 2,308 image vectors and 192 text tokens: Projector: 2N × (192 + 2,308) = 2N × 2,500; Cross-attention: 2 × 1.25N × 192 = 2N × 240; 240 ÷ 2,500 = 0.10; Left out: attention scores, the encoder, and the keys and values of the image vectors, which cost less than a hundredth of 2N for each vector in the shapes of §3

The calculation covers only the prompt, but each token of the answer passes through the additional layers as well. A folded box at the end of this section compares six open models.

**To remember.** Cross-attention saves compute when images are large and texts are short. It adds layers that every text token has to pass when an image is present.

### Images as entries of the vocabulary

Models with a projector can read images but not produce them, because their output is a choice among the entries of a vocabulary, and image vectors are not entries. The third design removes this difference. An image tokeniser replaces each part of the image by the most similar entry of a fixed *codebook*, a list of several thousand learned image fragments. The codebook is added to the vocabulary of the text, and one model is trained from the start on mixed sequences. This approach is called early fusion. In Chameleon, from Meta, an image of 512 × 512 pixels becomes 1,024 tokens from a codebook of 8,192 entries [Chameleon Team 2024, Section 2.1 Tokenization, ‘Image Tokenization’].

Such a model can produce an image in the same way as a text, by predicting one token after another. This is slow. In Emu3.5, a model of 2025, an image of 1,024 × 1,024 pixels requires about 4,000 tokens [Cui et al. 2025d, Section 4.3 Discrete Diffusion Adaptation, ‘4.3.1 Training Approach’], hence about 4,000 successive steps. Its authors added a procedure that generates the tokens of an image in parallel, about 20 times faster by their measurement [Cui et al. 2025d, Abstract].

The training can also become unstable, because the same weights have to serve two kinds of data with different statistics. Chameleon’s authors traced divergence of the loss to the softmax, which occurs in attention and at the output [Chameleon Team 2024, Section 2.3 Stability, ‘Architecture’]: each kind of data slowly increases the size of its inputs in competition with the other. They found no divergence in runs without the generation of images [Chameleon Team 2024, Section 2.3 Stability, ‘Architecture’]. They stabilised training by normalising queries and keys, among other measures, as Lecture 3.1 describes.

**To remember.** If a model has to generate images as well as read them, image tokens can become entries of its vocabulary. Plan for slow generation, and record the size of the outputs of the last layer, whose growth preceded the divergence in Chameleon.

### Models without an encoder

The encoder is itself a transformer, so the language model might do its work. In the fourth design, one matrix converts patches directly into vectors of the language model’s width, and nothing else stands in front of it. Gemma 4 12B, from Google, replaces the encoder of 550 million parameters used in the larger models of its family by one matrix with 35 million [Gemma Team 2026, Section 2.3 Encoder-free architecture]. The largest example we know of is Microsoft’s MAI-Base-2, with 80 billion active parameters [Frontier Pre-training at Microsoft AI, t1], which was pretrained on text and images without an encoder [Frontier Pre-training at Microsoft AI, ¶57]. Its report states no results on images.

Whether the encoder can be omitted without loss has been studied on small models. Two studies of 2026 compare both designs at equal compute. On text, both find little difference. On images, models without an encoder needed more compute for the same loss at every size measured [Chen et al. 2026j, Section 3.2 Can Encoder-Free Models Catch Up at Scale?, ‘3.2.1 Efficiency Gain Under Comp…] in the first study, and about three times the compute for the same scores [Brown et al. 2026, §5.4, ¶1] in the second. They disagree about the trend. The first finds that the gap narrows as models grow and would close, on average over all kinds of images, at a compute well below that of the largest runs, but considerably later for text in images, whereas the second finds a roughly constant factor. The second study also reports an earlier one, which we have not read, in which models without an encoder did as well or slightly better, mainly at smaller sizes [Brown et al. 2026, §4 (paragraph heading 2), ¶1]. Neither of the two studies of 2026 tested models of the size of MAI-Base-2. The Research part below compares their conditions.

**To remember.** In both controlled studies of 2026, on models of at most a few billion active parameters, an encoder reduced the compute that is needed to understand images. Whether this holds for the largest models has not been shown.

### Choosing a design

The table summarises the four designs. The second column counts the operations for reading a prompt with $m$ image tokens and $T$ text tokens in a language model of $N$ parameters, without attention scores and without the encoder itself, which costs the same in the first two.

| Design                      | Work of the language model                           | In the cache                             | Produces images |
|:----------------------------|:-----------------------------------------------------|:-----------------------------------------|:----------------|
| Encoder and projector       | $2N(T + m)$                                              | $m$ entries in every layer           | no              |
| Encoder and cross-attention | $2.5\,NT$, if the added layers have $N/4$ parameters | $m$ entries in the added layers only | no              |
| Entries of the vocabulary   | $2N(T + m)$                                              | $m$ entries in every layer           | yes             |
| No encoder                  | $2N(T + m)$                                              | $m$ entries in every layer           | no              |

The first design is the most common among the open models read for this lecture, and it is a reasonable default. It needs few changes to the software of the language model, and an existing encoder can be reused. Very large images with short texts favour cross-attention, and the generation of images requires either a vocabulary with image tokens or a separate generator. The rest of the lecture treats the first design unless another is named.

**To remember.** Start with an encoder and a projector. Change the design only if the lengths of images and texts, or the need to generate images, give a calculated reason.

Cross-attention measured, and three variants of the designs

**Cross-attention and projector compared.** Measurements on six open models agree in direction: the models with cross-attention needed up to ten times less time to read the prompt (prefill) [Qiu et al. 2025a, 3.1. Characterization on Open-Source LMM s], which excludes the encoding of the image, but scored about five points lower on a leaderboard for questions about images [Qiu et al. 2025a, 3.1. Characterization on Open-Source LMM s] than models with a projector and a language model of similar size. These models also differ in their data and training, so the difference in quality cannot be attributed to the design alone.

Three recent designs modify the basic forms described above, each to solve one particular problem.

**Features from several depths.** The last layer of an encoder may have lost fine detail that earlier layers still represent. Llama 3 therefore also passes on the output of five earlier layers, so that each patch has 7,680 numbers [Grattafiori et al. 2024, Section 7.2 Model Architecture]. Qwen3-VL selects three levels of the encoder [Bai et al. 2025b, Section 2.2 DeepStack] and adds them to the first three layers of the language model [Bai et al. 2025b, Section 2.2 DeepStack]. Adding uses no further positions in the context.

**Cross-attention for a video stream.** MOSS-VL, of August 2026, uses cross-attention so that new frames can be read while the model writes. Its visual tokens stay outside the sequence [Wang et al. 2026 (MOSS-VL), Abstract]. Compared with a model that has the same language model and a projector, and at equal output of the encoders, its time to the first token was 2.8 times shorter, and 5.1 times with a longer visual input [Wang et al. 2026 (MOSS-VL), Section 6.3 Inference Efficiency], in the authors’ own test. For the same video it has about twice as many visual tokens [Wang et al. 2026 (MOSS-VL), Section 6.3 Inference Efficiency], because it does not merge frames, and was still never slower.

**One pool of experts.** In a mixture of experts, separate experts could be reserved for each kind of input. ERNIE 5.0, from Baidu, instead lets text, images, video, and sound share one pool [Wang et al. 2026 (ERNIE 5.0), Section 6.4 Discussion, ‘6.4.1 Modality-Agnostic Expert Routing’]. The router separates them in part by itself: some experts are active for all kinds, and others mainly for one [Wang et al. 2026 (ERNIE 5.0), Section 6.4 Discussion, ‘Perspective of Expert Utilization and Specialization’]. The report shows no comparison with separate experts. Lecture 3.3 §3 explains how their load is balanced.

**To remember.** Variants of the basic designs address one problem each: lost detail, a continuous stream, or the division of experts. Ask for the comparison that shows the gain, which some reports do not give.

#### Studies of the encoder’s contribution (research level)

Two studies on small models are compared here in detail. They differ in several conditions, which may explain why they disagree. An earlier study is reported at second hand, and a further one shows why the loss alone can mislead.

**The first study.** Chen et al. compare eleven pairs of models with 71 million to 2.4 billion active parameters [Chen et al. 2026j, Section 2.3 Model Ladder], trained on the same data. At their largest budget, and with the best division of the compute between size and data, the design with an encoder needs 0.62 of the compute of the other for the same loss [Chen et al. 2026j, Section 3.2 Can Encoder-Free Models Catch Up at Scale?, ‘3.2.2 Efficiency Gain Under Over…], counted in the language model alone. The fitted curves cross at 6.1 × 10²¹ operations, with an 80% interval from 4.2 × 10²¹ to 1.0 × 10²² [Chen et al. 2026j, Section 3.2 Can Encoder-Free Models Catch Up at Scale?, ‘3.2.1 Efficiency Gain Under Comp…]. For models trained on five times as much data as this optimum, the crossing moves to 1.2 × 10²² [Chen et al. 2026j, Section 3.2 Can Encoder-Free Models Catch Up at Scale?, ‘3.2.2 Efficiency Gain Under Over…]. It is an extrapolation beyond the measured range and an average over kinds of images. The authors expect it first for scientific figures and charts, and considerably later for screens of programs, text in images, and captions [Chen et al. 2026j, Section 3.2 Can Encoder-Free Models Catch Up at Scale?, ‘3.2.3 Analysis by Topic’]. The running example, a screenshot with text, belongs to the later group. MAI-Base-2 used about 4 × 10²⁴ operations on its data with images, far beyond it.

> **Calculation.** Compute of MAI-Base-2 on its data with images: 18% of 50T tokens = 9T tokens; 6 × 80 billion × 9T = 4.3 × 10²⁴ FLOPs

**The second study.** Brown et al. train language models of 0.6 to 6.4 billion parameters and count every stage of training. From 1.7 to 6.4 billion, the design without an encoder needs 2.6 to 3.1 times the compute for the same score on questions about images, and 2.4 to 3.8 times for the same loss on captions [Brown et al. 2026, Appendix 7 (paragraph heading 2), ¶1]. The factor does not fall clearly in either measure, so the choice of measure is not what separates the two studies.

**Conditions that differ between them.** The authors of the second study give a reason of their own. In comparisons such as the first, a pretrained encoder is set against a model without one [Brown et al. 2026, §7 (paragraph heading 2), ¶1], so that the earlier training, the additional parameters, and their place before the language model are removed all at once. In their own study, the encoder begins from random weights, and its size grows with that of the language model. In the first study, the encoder is trained beforehand and keeps one size [Chen et al. 2026j, Section 2.3 Model Ladder], and it is trained further together with the language model.

An encoder of fixed size is a shrinking part of a growing system, which by itself could let the gap narrow. This is our own reading, and we know of no study that has varied this condition alone. The way of counting, in contrast, does not explain the disagreement. The main count of the first study leaves out the operations of the encoder, but its authors show that including them would move the crossing to a smaller compute, if at all [Chen et al. 2026j, C.3 Summary], and thus further from the second study.

**An earlier study with the opposite result.** Shukor et al., whom we know only through the second study, had trained both designs from random weights and found that models without an encoder match or slightly surpass those with one, mainly at smaller sizes [Brown et al. 2026, §4 (paragraph heading 2), ¶1]. Brown et al. examined two choices in that setup. The encoder’s learning rate was low, and in their own runs a lower rate reduced the encoder’s lead [Brown et al. 2026, Appendix 4.4 (paragraph heading 1), ¶1]. The loss was also averaged over text and images, which hides a difference that concerns images only.

**What replaces the encoder.** In the study of Brown et al., the advantage does not depend on a separate network. They gave the first eight layers of the language model parameters that only image tokens use, and the result matched the encoder [Brown et al. 2026, §5.2 (paragraph heading 1), ¶1]. The same parameters in the last eight layers did not help, nor did a language model that was wider for all tokens.

| Design, language model of 1.7B, equal compute |                    Score on images (%) | Score on text (%) |
|:----------------------------------------------|---------------------------------------:|------------------:|
| Encoder                                       | 44.4 [Brown et al. 2026, Table 2 (§4)] |              49.7 |
| No encoder                                    | 39.0 [Brown et al. 2026, Table 2 (§4)] |              50.7 |
| No encoder, wider for all tokens              | 38.6 [Brown et al. 2026, Table 2 (§4)] |              51.3 |
| Own parameters for images, layers 1 to 8      | 45.0 [Brown et al. 2026, Table 3 (§5)] |              50.4 |
| Own parameters for images, layers 21 to 28    | 35.1 [Brown et al. 2026, Table 3 (§5)] |              49.8 |

**A loss that falls without the image.** A model can lower its loss on the text after an image without using the image, because much of the text is predictable from the words before it. Ge et al. therefore evaluate every checkpoint three times: with the image, with its patches in random order, and with a grey area in its place. In their models the image reduces the loss by between 3% and 46%, according to its type [Ge et al. 2026, Abstract]. With the patches in random order, models with and without an encoder had almost the same loss on five of six types [Ge et al. 2026, Abstract]. In these models, which have at most 1.04 billion parameters, the frozen encoder therefore adds mainly the arrangement of the parts, which matters most for reading text in images. Larger published models without an encoder, among them Gemma 4 12B, do acquire this information [Ge et al. 2026, Abstract].

**To remember.** Before trusting a trend between two designs, ask whether the encoder was trained beforehand, whether it grew with the model, and which kinds of images were tested. Test with a blank image whether a model uses the image at all.

## 2. Tokens of images, video, and sound

**In short.** The same screenshot occupies 2,040 positions in one open model, 2,691 in another, and about 1,030 in a third (by our reading of its limit), because the models differ in the size of a patch, in the number of patches they merge, and in the limit they set for large images. Fewer tokens cost less but lose fine detail. Video multiplies the count by the number of frames that are kept. Sound has a fixed number of tokens for each second.

The number of tokens is the quantity on which all costs in the following sections depend, and it is chosen by the designer of the model, not given by the image.

### Rules for images

Each rule consists of three decisions. The first is the size of a patch, usually 14 or 16 pixels a side. The second is the number of patches that are merged into one token, which is four or nine in the models below. Together they determine the area that one token covers. The third is a limit for large images: some models accept any size up to a high limit, some shrink large images, and some cut them into rectangular crops that are encoded separately.

| Model                                                          | Pixels a side for one token                                                                                                                                                                                               | Treatment of large images                                                                                              |                                     Tokens for the screenshot |
|:---------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------:|
| Qwen2.5-VL, February 2025 (Bai et al. 2025a)                   | 14 × 2 = 28                                                                                                                                                                                                               | full size                                                                                                              |                                                         2,691 |
| Qwen3-VL-8B, 2025 (Qwen3-VL-8B preprocessor configuration)     | 16 [Qwen3-VL-8B preprocessor configuration, Run this model with HF Jobs, ‘Quantize for lower memory use’] × 2 [Qwen3-VL-8B preprocessor configuration, Run this model with HF Jobs, ‘Quantize for lower memory use’] = 32 | full size, up to 16.8 million pixels                                                                                   |                                                         2,040 |
| DeepSeek-V4.1-Flash, September 2026 (DeepSeek-AI et al. 2026b) | 14 [DeepSeek-AI et al. 2026b, Section 4.2 Pre-Training Setups, ‘4.2.1 Model Setups’] × 3 [DeepSeek-AI et al. 2026b, Section 2.1 Overview, ‘DeepSeek-ViT’] = 42                                                            | shrunk to at most 1,344 × 1,344 [DeepSeek-AI et al. 2026b, Section 4.2 Pre-Training Setups, ‘Vision Encoder Training’] | about 1,030 if the limit is read as an area, 576 if as a side |
| Gemma 4, July 2026 (Gemma Team 2026)                           | 16 × 3 [Gemma Team 2026, Figure 2] = 48                                                                                                                                                                                   | shrunk to a budget of 70 to 1,120 tokens [Gemma Team 2026, Section 2.1 Vision modality]                                |                                            at most the budget |

The counts follow from the published rules, and we have not run the programs of the models. For DeepSeek’s model we assume that the limit applies to the area of the image. The other reading, a limit for each side, changes the cost by almost a factor of two.

> **Calculation.** The screenshot in two other models: Qwen3-VL-8B: 1,920 ÷ 32 = 60 and 1,080 ÷ 32 = 33.8, rounded to 34, so 60 × 34 = 2,040 tokens; DeepSeek-V4.1-Flash: shrunk to the area of 1,344 × 1,344 pixels, which gives 1,792 × 1,008 pixels; One token covers 3 × 14 = 42 pixels a side: 43 × 24 = 1,032 tokens; If the limit holds for each side: 1,344 × 756 pixels, or 32 × 18 = 576 tokens

Figure 2 compares the rules for three sizes of image. As images become larger, the rules diverge: in a model that keeps the full size, the count grows with the area, whereas a model with a limit has about the same count for every large image.

**Figure 2.** Tokens of one image, of one minute of video, and of one minute of sound under the rules of named open models. The same screenshot occupies between about 1,030 and 2,691 positions. *Try:* choose the image of 3,840 × 2,160 pixels and see which counts stop growing. *Simplified:* the counts follow from published rules. For DeepSeek-V4.1-Flash the limit is applied to the area, Gemma 4 is shown at its largest budget, and video is counted at two frames a second, without sound and without separators.

**To remember.** State the model, its version, the size of the image, and any limit or budget together with every token count. Without them, the number cannot be compared or used in an estimate.

Image tokens billed by three commercial services

Providers of closed models publish how many tokens they bill for an image. These numbers need not be positions in the model, and the pages do not describe an encoder, so no cost can be derived from them. The table gives the rules for the newest model to which each provider’s page ties one, at the default setting, as read on 24 December 2026.

|                              | Anthropic, Claude Opus 5.6 (Anthropic, vision (page))                                                                                                                                                                                                 | Google, Gemini 4 Helium (Google, Gemini API media resolution (page))                                      | OpenAI, GPT-6 Astra (OpenAI, images and vision (page))                                                                                                                         |
|:-----------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Rule                         | one token for each 28 × 28 pixels [Anthropic, vision (page), Resolution and token cost]                                                                                                                                                               | a maximum [Google, Gemini API media resolution (page), ¶1] set by the resolution setting, no rule by size | 32 × 32 pixels [OpenAI, images and vision (page), Patch-based image tokenization] for each patch, times 1.2 [OpenAI, images and vision (page), Patch-based image tokenization] |
| Limit at the default setting | 2,576 pixels a side and 4,784 tokens [Anthropic, vision (page), Resolution and token cost]                                                                                                                                                            | about 1,120 [Google, Gemini API media resolution (page), ¶1] tokens                                       | 65,535 pixels a side [OpenAI, images and vision (page), Model sizing behavior], otherwise the image’s own size [OpenAI, images and vision (page), Model sizing behavior]       |
| Above the limit              | made smaller                                                                                                                                                                                                                                          | not stated on the page                                                                                    | made smaller                                                                                                                                                                   |
| Rejected                     | a screenshot above the limit that is returned to the tools for operating a computer or a browser [Anthropic, vision (page), Resolution and token cost]; for any image, the maximum is 8,000 × 8,000 pixels [Anthropic, vision (page), Request limits] | not stated on the page                                                                                    | an image of more than 30,000 patches [OpenAI, images and vision (page), Image input requirements]                                                                              |
| 1,920 × 1,080 pixels         | 2,691 [Anthropic, vision (page), Resolution and token cost]                                                                                                                                                                                           | up to about 1,120                                                                                         | 2,448                                                                                                                                                                          |
| 3,840 × 2,160 pixels         | 4,784 [Anthropic, vision (page), Resolution and token cost]                                                                                                                                                                                           | up to about 1,120                                                                                         | 9,792                                                                                                                                                                          |

The two numbers for GPT-6 Astra are our calculation, 60 × 34 × 1.2 and 120 × 68 × 1.2. A second page of Google, which ties its rule to no model but uses Gemini 4 Helium in its examples, gives another one: tiles of 768 × 768 pixels at 258 tokens each [Google, Gemini API token counting (page), ¶1]. A larger count does not mean a higher price, because prices for each token differ.

**To remember.** Billed tokens describe a price and not a model. Read the provider’s current page before estimating a bill, since these rules change without notice.

### Detail and the token budget

A smaller count reduces the cost of everything that follows, so the question is what it loses. When an image is shrunk, or when more patches are merged, each token has to represent a larger area. Large objects remain recognisable, but small print does not.

Gemma 4 allows a direct comparison, because the same model can be run with different budgets. On InfographicVQA, a benchmark of questions about dense graphics with small text, the 31B model scores 92.0 with 1,120 tokens for an image [Gemma Team 2026, Table 6] and 82.8 with 280 [Gemma Team 2026, Table 12]. On MMMU Pro, a benchmark of questions from university subjects with figures, the scores are 76.9 [Gemma Team 2026, Table 6] and 75.8 [Gemma Team 2026, Table 12]. Four times as many tokens thus gain nine points where small text matters, and one point where it matters less. The size of the gain depends on the model: on the first benchmark, the four smaller models of the family gain between about 12 and 30 points.

For the screenshot, the budget therefore depends on the task. If the task is to recognise which program is open, a few hundred tokens are likely to suffice. If the task is to read a number in a table, a letter of, for example, 10 pixels in height must remain readable after resizing.

**To remember.** Choose the budget by the smallest detail that the task requires, and measure the quality at two budgets before paying for the larger one.

### Video

A video is a sequence of images, 24 or more in each second. If each were processed at full size, a minute would fill the context of most models. The designs read for this lecture therefore reduce the number of frames, the tokens of each frame, or both. The count is the number of frames kept, multiplied by the number of tokens for each frame.

Qwen2.5-VL illustrates the calculation. It merges two consecutive frames [Bai et al. 2025a, Section 2.1 Model Architecture, ‘2.1.1 Fast and Efficient Vision Encoder’] into one, in addition to four neighbouring patches. At two frames a second and 640 × 360 pixels, a minute has 17,940 tokens, as many as about 14,000 words. At twice the width and height the count is four times as large, 71,760, and the authors limited their tests to 24,576 tokens for a video [Bai et al. 2025a, Section 3.3 Quantitative Results, ‘3.3.4 Video Understanding and Grounding’].

> **Calculation.** One minute of video in Qwen2.5-VL: 640 ÷ 28 and 360 ÷ 28, rounded: 23 × 13 = 299 tokens for each pair of frames; 2 frames a second × 60 s ÷ 2 = 60 pairs, or 60 × 299 = 17,940 tokens; At 1,280 × 720 pixels: 46 × 26 = 1,196 for each pair, or 71,760 a minute

A limit on the number of frames has a consequence that users may not expect. A video of one hour sampled at 128 frames has one frame for every 28 seconds, so an event that lasts ten seconds may be missed entirely.

**To remember.** Estimate a video as frames kept times tokens for each frame, and check the interval between the frames against the shortest event that matters.

A second rule for video, and the removal of repetition

**The same frame size for every video.** Molmo2, from the Allen Institute for AI, takes two frames a second [Clark et al. 2026, Section 3.1 Architecture], like Qwen2.5-VL in the example, but merges nine patches in a video, against four in an image [Clark et al. 2026, Section 3.1 Architecture], and resizes every frame to the same square. A minute then has 9,720 tokens at any original size, with a maximum of 128 frames, or 384 when it is trained on long contexts [Clark et al. 2026, Section 3.1 Architecture].

> **Calculation.** One minute of video in Molmo2: 378 ÷ 14 = 27 patches a side, merged 3 × 3: 9 × 9 = 81 tokens for each frame; 2 frames a second × 60 s × 81 = 9,720 tokens

Consecutive frames repeat most of their content, so much of a video can be omitted without loss of information. Two reports of 2026 remove the repetition at different places. Both results are the developers’ own.

**In the encoder.** NVIDIA’s Nemotron 3 Nano Omni merges neighbouring frames in the encoder and then removes image tokens that change little from one frame to the next. A video of 512 frames shrinks from about 141,000 tokens to 75,000 with the first step and to 42,000 with both [NVIDIA 2026 (Nano Omni), Section 4.6 Conv3D and Efficient Video Sampling (EVS)], “at a cost of about half a point of average accuracy” [NVIDIA 2026 (Nano Omni), Section 4.6 Conv3D and Efficient Video Sampling (EVS)].

**In the file.** A compressed video already records what changes between frames. LLaVA-OneVision-2.5 uses this information to select its tokens. Its 9B model matches the best result of a comparable model that samples frames evenly, with 2.3 to 24.1 times fewer tokens [Xie et al. 2026 (LLaVA-OneVision-2.5), Section 1 Introduction]. The two models also differ in training, so not all of the factor results from the selection.

**To remember.** In the two reports, removing the repetition between frames reduced the tokens of a video by factors between about 2 and 24. Compare methods at equal accuracy, and on the same model where possible.

### Sound

Sound varies in time only. It is divided into short segments of constant length, an encoder processes them, and a fixed number of tokens results for each second, whatever is said. In Qwen2.5-Omni, one token covers about 40 ms [Xu et al. 2025b, Section 2.2 Perceivation, ‘Text, Audio, Image and Video (w/o Audio)’], which gives 1,500 tokens a minute. Its successor Qwen3-Omni uses 12.5 tokens a second [Xu et al. 2025c, Section 2.2 Audio Transformer (AuT)], or 750 a minute. A minute of speech corresponds to about 150 words, or 200 tokens of text, so sound occupies about four to eight times as many positions as its transcript.

> **Calculation.** A minute of speech: As sound: 60 s ÷ 0.04 s = 1,500 tokens, or 60 s × 12.5 = 750; As text: 150 words × 1.3 = about 200 tokens; 750 ÷ 195 = 4 times, and 1,500 ÷ 195 = 8 times

In return, the model receives what a transcript omits, such as the tone of a voice, the number of speakers, or music.

**To remember.** Sound has a fixed rate of tokens, several times that of its transcript. Use it directly when more than the words matters, and a transcript otherwise.

## 3. Cost

**In short.** The screenshot costs about 54 trillion operations with the 7B model, of which 30% belong to the encoder, and about 413 trillion with the 72B model, of which 4% do. The encoder is a large part only if each token passes through few parameters of the language model. During a conversation, every image stays in the memory of the language model. In training, most positions of an image cost compute without giving a training signal, and a frozen encoder costs a third of a trained one.

With the number of tokens known, the cost of an image can be calculated on paper, by the method of Lecture 1.1. The question is where the cost arises: in the encoder, which is a new component, or in the language model, which has to read a longer sequence. The answer determines what is worth improving.

### The screenshot in operations and time

The encoder processes 10,764 patches, and the language model reads 2,691 tokens. For each, the rule of Lecture 1.1 §1 applies: a forward pass costs two operations for each parameter and each element. Attention adds a smaller part.

In the encoder, the weights cost 2 × 0.634 billion × 10,764 = 13.7 trillion operations (TFLOPs), and the attention scores add 2.5. For the 2,691 tokens, the weights of the 7B model cost 2 × 6.53 billion × 2,691 = 35.1 TFLOPs, and those of the 72B model 2 × 70.2 billion × 2,691 = 378 TFLOPs. With the attention scores, reading the tokens costs 38 and 397 TFLOPs.

> **Calculation.** Operations for the screenshot: Encoder, weights: 2 × 634 million × 10,764 patches = 13.7 TFLOPs; Encoder, attention scores: 2.5 TFLOPs, nearly all in the four layers with full attention; Projector: 0.2 TFLOPs; 7B, weights: 2 × 6.53 billion × 2,691 tokens = 35.1 TFLOPs, and attention scores 2.9; 72B, weights: 2 × 70.2 billion × 2,691 = 377.9 TFLOPs, and attention scores 19.0

| Screenshot of 1,920 × 1,080 pixels | with the 7B model | with the 72B model |
|:-----------------------------------|------------------:|-------------------:|
| Encoder and projector              |       16.4 TFLOPs |        16.5 TFLOPs |
| Reading the tokens (prefill)       |       38.0 TFLOPs |       396.9 TFLOPs |
| Part of the encoder                |               30% |                 4% |
| Keys and values kept in memory     |            154 MB |             882 MB |

An H100 accelerator has a peak rate of 989 TFLOP/s in 16-bit numbers. We assume that it sustains half of this, 495 TFLOP/s. The encoder then needs 16.4 ÷ 495 = 33 ms, and the 7B model reads the tokens in 38.0 ÷ 495 = 77 ms. The 72B model needs 397 ÷ (8 × 495) = 100 ms on eight accelerators, if it scales without loss. A question of 100 words takes the 7B model about 3 ms.

> **Calculation.** Time at 495 TFLOP/s for each GPU: Encoder and projector: 16.4 ÷ 495 = 33 ms; 7B on one GPU: 38.0 ÷ 495 = 77 ms; 72B on eight GPUs: 396.9 ÷ (8 × 495) = 100 ms; A question of 100 words: 130 tokens × 2 × 6.53 billion = 1.7 TFLOPs, or 3 ms with the 7B model

The image thus dominates the processing of the prompt. In both versions, the larger part of its cost arises in the language model. With the 72B model, an improvement of the encoder alone could save at most 4% of the operations, and halving the number of tokens almost half.

**To remember.** An image costs the encoder’s work on its patches and the language model’s work on its tokens. In the example, the second is the larger part, and with a large model nearly everything.

### The share of the encoder

The example can be generalised. Behind each token stand $k$ patches, and each patch passes through the encoder with its $N_{\mathrm E}$ parameters. The token itself passes through the $N$ parameters of the language model. For an image alone, without attention scores, the encoder’s share of the operations is therefore

$$
s_{\mathrm E} = \frac{k N_{\mathrm E}}{k N_{\mathrm E} + N} .
$$

The size of the image does not appear, since a larger image increases both parts equally. In the example, $k N_{\mathrm E}$ is 2.54 billion, so the share is 28% with the 7B model and 3.5% with the 72B model, close to the full calculation above. Text in the prompt reduces the share further. The formula leaves out attention, which is justified only if the encoder compares most patches with near ones instead of with all others. The encoder of Qwen2.5-VL does this in most of its layers, as a folded box below explains.

> **Calculation.** The encoder’s share: k × N_E = 4 × 0.634 billion = 2.54 billion; 7B: 2.54 ÷ (2.54 + 6.53) = 28%; 72B: 2.54 ÷ (2.54 + 70.2) = 3.5%

In a mixture of experts, $N$ counts only the active parameters, and the total size of the model is misleading. Gemma 4 26B-A4B has 2.8 billion active parameters in its layers, without the vocabulary, and an encoder of 0.55 billion [Gemma Team 2026, Table 1]. Because nine patches form a token, the encoder accounts for 64% of the operations by this formula.

> **Calculation.** The share in a mixture of experts: 9 × 0.55 = 4.95 billion, and 4.95 ÷ (4.95 + 2.8) = 64%

Merging more patches into one token changes the two parts differently. The language model reads fewer tokens, whereas the work of the encoder remains the same. The total falls, and the encoder’s share rises.

**To remember.** Compare $k$ times the encoder’s parameters with the active parameters of the language model. If the first is much smaller, save tokens. If the two are similar, improve the encoder as well.

Attention inside the encoder for large images

In full attention, every patch is compared with every other, so the cost grows with the square of the number of patches. Doubling both sides of an image gives four times as many patches and sixteen times as many comparisons.

For the screenshot, full attention in all 32 layers would cost 19 TFLOPs, more than the weights of the encoder. For an image of 3,840 × 2,160 pixels it would cost 292 TFLOPs, against 54 for the weights. Qwen2.5-VL therefore uses full attention in only four layers [Bai et al. 2025a, Section 2.1 Model Architecture, ‘2.1.1 Fast and Efficient Vision Encoder’]. In the others, a patch is compared only with those in its own window of at most 8 × 8 patches. This is called windowed attention, and its cost grows in proportion to the number of patches. Models that cut a large image into crops achieve the same effect, because patches in different crops are not compared.

> **Calculation.** Attention inside the encoder: Screenshot, all 32 layers with full attention: 4 × 32 × 1,280 × 10,764² = 19 TFLOPs, against 14 for the weights; 3,840 × 2,160 pixels: 137 × 77 = 10,549 tokens, or 42,196 patches; Full attention in all layers 292 TFLOPs, in four layers 37, and weights 54

Both methods lose the view of the whole image. The four layers with full attention restore it in one case, and a small copy of the entire image, encoded beside the crops, in the other.

**To remember.** Without windows or crops, attention would dominate the cost of an encoder for large images. Check how a model limits it before raising the resolution.

### Memory during a conversation

Operations are spent once for each image, but memory remains occupied. The language model stores keys and values for every position of its context, so that later tokens can refer to them (see Lecture 1.1 §3). An image token has the same entry as a text token.

For each token, the 7B model stores 2 × 28 layers × 4 heads × 128 = 28,672 numbers of 2 bytes, or 57,344 bytes. The screenshot therefore occupies 154 MB in its cache. The 72B model stores 327,680 bytes for each token, and the screenshot occupies 882 MB. An assistant that operates a computer takes a new screenshot after every action. After 20 actions, the cache of the 72B model holds 17.6 GB for a single user.

> **Calculation.** Keys and values of the screenshot: 7B: 2 × 28 layers × 4 heads × 128 = 28,672 numbers for each token, at 2 bytes; 2,691 tokens × 57,344 bytes = 154 MB; 72B: 2 × 80 layers × 8 heads × 128 = 163,840 numbers, and 882 MB; Twenty screenshots with the 72B model: 53,820 tokens and 17.6 GB; Weights of the 72B model with its vocabulary: 72.7 billion × 2 bytes = 145 GB; Conversations on eight GPUs: (640 − 145) ÷ 17.6 = 28

The eight accelerators of the example have 640 GB in total, of which the weights of the model occupy about 145 GB at 2 bytes each. The rest holds at most 28 such conversations at the same time. Conversations in which many images are kept thus reach the limit of memory much earlier than those with text alone. Three remedies exist. The oldest images can be removed from the context, fewer tokens can be used for each image, or the design of the language model can reduce the size of each entry (see Lecture 3.2 §1).

**To remember.** Every image that remains in the context keeps its memory. For assistants that see many images, decide how long an image is kept before choosing the hardware.

### Training with images

Two facts distinguish a training step with images from one with text alone. The first concerns the training signal. A language model learns from the error of its prediction at each position. In a model with a projector, image vectors are inputs and not entries of the vocabulary, so there is nothing to predict at their positions, and the loss is calculated only at the positions of the text. The image positions nevertheless pass through all layers, forward and backward. With the averages of Llama 3’s data, 92% of the positions of a sample would cost compute without a prediction of their own. They still contribute to learning, since using them can improve the prediction of the text that follows.

> **Calculation.** Positions without a training signal: 2,308 ÷ (2,308 + 192) = 92%

The second fact concerns the parts that are trained. Training costs three times as much as a forward pass, because the backward pass computes two further products for each weight matrix (see Lecture 1.1 §1). If the encoder is *frozen*, that is, its weights are not changed, and stands at the front, it needs no backward pass at all. Its cost falls from $6 k N_{\mathrm E}$ to $2 k N_{\mathrm E}$ for each token.

> **Calculation.** Operations in training, for each token of the context: 7B: encoder 2.54 billion weights, language model 6.53 billion; Everything trained: 6 × 2.54 ÷ (6 × 2.54 + 6 × 6.53) = 28%; Encoder frozen: 2 × 2.54 ÷ (2 × 2.54 + 6 × 6.53) = 11%; Projector only: 2 × 2.54 ÷ (2 × 2.54 + 4 × 6.53) = 16%

| What is trained                              | Encoder’s share, 7B model | 72B model |
|:---------------------------------------------|--------------------------:|----------:|
| Encoder, projector, and language model       |                       28% |      3.5% |
| Projector and language model, encoder frozen |                       11% |      1.2% |
| Projector only                               |                       16% |      1.8% |

In the last row, the language model is frozen as well but still needs part of its backward pass, because the error must travel through it to reach the projector. Freezing thus saves two thirds of the work at the front of the model but only one third behind it.

**To remember.** Report how many training positions are predicted, and not only how many are processed. A frozen encoder costs a third of a trained one, which matters beside a small language model and hardly beside a large one.

Storing the encoder’s outputs

If the encoder is frozen, its output for an image is always the same, so it can be calculated once and stored. Gemma 3 was trained in this way: the team computed the vectors of every image in advance and trained on them directly [Gemma Team 2025, Section 2.4 Compute Infrastructure], which added no cost to the training of the language model.

The saving has two prices. The first is storage. With 256 vectors for each image [Gemma Team 2025, Section 5.5 Vision encoder], about 590 kB are stored for each image, or 590 TB for a billion images. This can be more than the compressed images themselves. The second is flexibility. The size of the images, the crops, and any random changes to the images must be decided before the vectors are calculated. A frozen encoder can also run during training. For Mistral Large 4, the encoder’s outputs are calculated several batches ahead and kept only for a short time, which removes the need to store them on disk [Mistral Large 4, Section 2.2 Data].

> **Calculation.** Stored encoder outputs: 256 vectors × 1,152 numbers (assumed) × 2 bytes = 590 kB for each image; One billion images: 590 TB

**To remember.** Store the encoder’s outputs only when the encoder, the resolution, and the crops are final, and calculate the storage first.

### How recent models train the encoder

Whether to train the encoder is first a question of cost, and the table shows that the cost depends on the size of the language model. Beside a very large one it is low: in Kimi K3, with an encoder of about 0.4 billion parameters [Team et al. 2026b, Section 2.4 Native Vision, ‘Architecture’] and 104 billion active parameters, it accounts for about 1.5% of the operations. The choice then depends on quality and stability, and the reports of 2026 describe three practices. They differ in the time at which the weights of the encoder begin to change.

> **Calculation.** The encoder’s share in Kimi K3: 4 × 0.4 billion = 1.6 billion, against 104 billion active; 1.6 ÷ (1.6 + 104) = 1.5%

- **Trained from the start.** In Kimi K3, language and vision are optimised together from the beginning of pretraining [Team et al. 2026b, Section 3.3 Training Recipe].
- **Frozen first, then trained.** DeepSeek keeps the encoder of V4.1-Flash frozen, except for its last normalisation layer, until the learning rate begins to fall [DeepSeek-AI et al. 2026b, Section 2.5 Optimization, ‘Basic Configurations’], and then trains it with the language model at a smaller learning rate [DeepSeek-AI et al. 2026b, Section 2.5 Optimization, ‘Basic Configurations’].
- **Frozen throughout pretraining.** Gemma 4 keeps the weights of its encoders fixed [Gemma Team 2026, Section 2.2 Audio modality], as does Mistral Large 4, which trains the encoder further only in supervised fine-tuning [Mistral Large 4, Section 2.2 Data].

Stability is a practical concern: the team of Kimi K3 observed irregular gradients in an encoder that had been trained beforehand (Research part below). Otherwise the reports state what was done and compare little. One controlled study, on small models at equal compute, tested two of the questions. The first is whether an encoder should be trained separately before it is connected to the language model. Four encoders prepared in this way, three with captions and one with images alone, were about as good as one trained from random weights with the language model [Brown et al. 2026, §3 (paragraph heading 2), ¶1], when the preparation took 7.4% or 15% of the compute. Larger shares made the results worse [Brown et al. 2026, §3 (paragraph heading 2), ¶1], and with a language model of 4 billion parameters the encoder from random weights was ahead of all three prepared ones tested [Brown et al. 2026, Appendix 3.2 (paragraph heading 1), ¶1]. The second is whether a prepared encoder should be frozen. A frozen one gave slightly better results on text and clearly worse ones on images [Brown et al. 2026, Appendix 3.2, ¶1] than the same encoder when it was trained further. The study used encoders of 0.4 billion parameters and images of 224 pixels a side, so it does not settle the question for large models or fine detail.

**To remember.** Beside a very large language model, training the encoder is inexpensive, so decide by quality and stability. If it is trained, choose its learning rate separately and monitor its gradients.

#### The start of the encoder, measured (research level)

Two questions are treated here with numbers: in which state the encoder should begin, and when images should enter the training.

**Reports on large models disagree about the first.** Kimi’s team found that an encoder that had been trained on images and captions beforehand showed large and irregular gradients when it was trained further with the language model [Team et al. 2026b, Section 2.4 Native Vision, ‘MoonViT-V2’], whereas an encoder trained from random weights was stable and equally good on evaluations with images [Team et al. 2026b, Section 2.4 Native Vision, ‘MoonViT-V2’]. DeepSeek does train its encoder beforehand, in two stages, the second of them together with a small language model [DeepSeek-AI et al. 2026b, Section 4.2 Pre-Training Setups, ‘Vision Encoder Training’], which is discarded afterwards.

**The controlled study.** Brown et al. use a language model of 1.7 billion parameters and an encoder of 0.4 billion (Brown et al. 2026). All rows of the first two columns have the same compute, 1.04 × 10²² operations [Brown et al. 2026, Table 16 (Appendix 3)], including the encoder’s own training. The third column starts from a language model already trained on text, uses 1.56 × 10²² operations in total, and treats the encoder’s earlier training as free. Its values should therefore be compared only with each other.

| Encoder                                                      |             Images (%), all from random weights | Text (%), same runs |   Images (%), added to a trained language model |
|:-------------------------------------------------------------|------------------------------------------------:|--------------------:|------------------------------------------------:|
| From random weights, trained                                 | 49.0 [Brown et al. 2026, Table 16 (Appendix 3)] |                54.3 | 48.6 [Brown et al. 2026, Table 33 (Appendix 8)] |
| MetaCLIP (contrastive, with captions) first, trained further | 47.5 [Brown et al. 2026, Table 16 (Appendix 3)] |                54.7 | 43.5 [Brown et al. 2026, Table 33 (Appendix 8)] |
| MetaCLIP first, frozen                                       | 45.5 [Brown et al. 2026, Table 16 (Appendix 3)] |                55.1 |                                    not reported |

MetaCLIP is the reference of the authors. In the first column, an encoder prepared on images alone reached 49.3 [Brown et al. 2026, Table 16 (Appendix 3)], and two prepared by writing captions 48.3 [Brown et al. 2026, Table 16 (Appendix 3)] and 47.2 [Brown et al. 2026, Table 16 (Appendix 3)]. The value of 43.5 in the last column depends on the learning rate. With a rate three times as high for the encoder, it rises to 46.1 [Brown et al. 2026, Table 34 (Appendix 8)], which is still below the encoder that began from random weights.

The time at which images enter can matter too, but two experiments of the study differ on how much. In the longer one, the model that was first trained on text alone reached the 48.6 of the table, almost as much as the 49.3 of the same design with images from the first step [Brown et al. 2026, Table 33 (Appendix 8)]. A model without an encoder lost more, 39.8 against 45.4 [Brown et al. 2026, Table 33 (Appendix 8)]. In the shorter experiment, with a sixth of the compute and 10% image data instead of 30%, the loss was larger. A model with an encoder that saw images from the first update scored 42.5 [Brown et al. 2026, Table 11 (Appendix 1)], and one that saw the same number of images only after a quarter of the training 35.0 [Brown et al. 2026, Table 11 (Appendix 1)]. In both experiments, the encoder of the late model also began from random weights at that point. In the shorter one, for example, the late runs add a randomly initialised encoder and projector [Brown et al. 2026, Appendix 1.4 (paragraph heading 4), ¶1]. The effect of the timing of the data therefore cannot be separated from that of a late start of the encoder. For text, in contrast, data read late appear to have a strong influence, although no study read for Lecture 2.3 §5 places the same data once early and once late. The results for images should therefore not be transferred to other data.

A second study, by Liew et al., places a trained encoder before language models of up to 3.5 billion parameters [Liew et al. 2026, Section 3 Preliminaries, ‘Experimental Setup’]. It finds that an early start gives the lower loss on text, and a late one the lower loss on captions, an advantage that shrinks as models grow [Liew et al. 2026, Section 7 Conclusion]. The lower loss on captions did not lead to better scores on questions about images [Liew et al. 2026, Section 6.2 Optimizing Fusion Timing, ‘Empirical Evidence’]. For questions about images, both studies therefore favour an early start, at the sizes they tested. For text, Brown et al. found no clear effect: later starts gave 52.0 [Brown et al. 2026, Table 11 (Appendix 1)], 51.0, and 50.8, against 50.8 from the first update, which they call comparable [Brown et al. 2026, Appendix 1.4 (paragraph heading 4), ¶1].

**To remember.** In small models, an early start of the images is the safer choice for questions about images, but the size of the effect varied from almost nothing to eight points. Judge the result by questions about images and not by the loss on captions.

## 4. The encoder in parallel training

**In short.** Large models are trained by dividing the work into equal parts that run in step. Images disturb this equality, because two parts with the same number of tokens can contain very different numbers of images. The accelerators that finish first have to wait. Three placements of the encoder are in use: on accelerators of its own, as the first part of the language model, or as a copy on every accelerator that runs before and after the language model. In a comparison by NVIDIA beside a language model of 120 billion parameters, encoders of up to 3 billion parameters ran better on shared accelerators, and encoders of 6 billion or more on separate ones.

A large training run is efficient only if all accelerators finish their part of a step at nearly the same time. For text this is achieved by packing documents into sequences of equal length (see Lecture 2.5 §2). With images, equal length no longer means equal work.

### Uneven work

Consider two sequences of 8,192 tokens, one with ten images and the other with one. The language model processes both in the same time. The encoder, however, has ten times as much to do for the first [Xue et al. 2025, 2.2. Sources of Dynamic Imbalance]. Packing by length has balanced the language model and not the encoder.

The consequence depends on how the model is divided. In *pipeline parallelism*, consecutive layers are placed on different groups of accelerators, and a batch is divided into smaller parts, called *micro-batches*, which pass through the groups one after another (see Lecture 4.3). The encoder produces the input of the language model, so its natural place is the first group. If this group takes longer than the others for one micro-batch, all later groups run out of work.

Figure 3 shows this for four groups. The encoder has the first group to itself, and the language model is divided over the other three. The encoder’s work is on average 0.2 of the language model’s, about the ratio of the 7B version when half of the positions are image tokens. With equal numbers of images in all micro-batches, the encoder is the fastest group, and eight micro-batches take 3.53 units of time, where one unit is the time that a single group would need for the language model’s work on one micro-batch. If the same images are concentrated in one of every four micro-batches, the encoder needs 0.8 units for such a micro-batch, more than twice as long as each of the other groups. The step then takes 4.27 units, 21% more, for the same amount of work.

> **Calculation.** Eight micro-batches on four groups: Equal numbers of images: 0.2 + 10 × 1/3 = 3.53 units; All images of four micro-batches in the second of them, at most four in flight: 4.27 units, 21% more; A copy on every group: 8 × 0.2 ÷ 4 = 0.4 for the images, then 11 × 1/4 for the language model, together 3.15 units

**Figure 3.** Four groups of GPUs work on eight micro-batches, and hatching marks waiting. When all images of four micro-batches fall into one of them, the groups with the language model wait for the encoder, and the step takes 4.27 units instead of 3.53. *Try:* change the placement to a copy of the encoder on every group. *Simplified:* the figure is our own model of the forward pass, without communication and without the backward pass. At most four micro-batches are in progress at a time, and copies are assumed to divide the images of the step evenly.

**To remember.** Sequences of equal length can differ in their encoder work by a factor of ten. If GPUs wait in a multimodal run, measure the encoder’s time for each micro-batch before examining the language model.

When the encoder becomes the slowest group, and the backward pass

Three questions extend the example: from which number of groups the encoder limits a pipeline even if all micro-batches are equal, whether the loss recurs within a step, and how the backward pass changes the result.

**The slowest group.** Let $\rho$ be the encoder’s work divided by the language model’s, and let $G$ equal groups hold the encoder in one group and the language model in the other $G - 1$. Each group with the language model needs $1/(G-1)$ units for a micro-batch, and the encoder’s group needs $\rho$. The encoder is the slowest as soon as

$$
G > 1 + \frac{1}{\rho} .
$$

If all tokens come from images, this happens in the running example from four groups with the 7B model and from 29 with the 72B model. The parts of the language model shrink with every added group, whereas the encoder’s part does not. A layout that was balanced on a small number of accelerators can therefore become unbalanced on a larger one. A remedy is to size the encoder’s group separately, as in DistTrain, which gives each component its own number of GPUs [Zhang et al. 2024c, 3. DistTrain Overview].

> **Calculation.** When the encoder becomes the slowest stage: 7B: ratio 0.39, so from G = 1 + 1 ÷ 0.39 = 3.6, or four groups; 72B: ratio 0.036, so from G = 1 + 1 ÷ 0.036 = 28.7, or 29 groups

**Repetition within a step.** The loss recurs with every heavy micro-batch, because the number of micro-batches in progress is limited to bound the memory. If the encoder could work far ahead, it would use the light micro-batches to prepare the heavy ones, and the delay would occur only once in a step.

**The backward pass.** We also simulated a common schedule for forward and backward passes, with the encoder on its own group and the ratio 0.2. With the images concentrated as in the figure, 32 micro-batches take 43.8 units if the encoder is trained, against 34.6 with equal images. If the encoder is frozen, the same concentration costs nothing, because its group has no backward work and can prepare the heavy micro-batches while the other groups run backward. Only if the very first micro-batch is a heavy one does the step take longer, by 0.6 units, once and not with every heavy micro-batch. The simulation assumes that a backward pass takes twice as long as a forward pass.

**To remember.** Repeat the check of the encoder’s group whenever the number of groups changes or a component is frozen, because both change which group is the slowest.

### Three placements of the encoder

The three placements in use differ in what is shared.

**On accelerators of its own.** The encoder receives as many accelerators as its average work requires, and its division is independent of the language model’s. Its accelerators may be idle when few images arrive, and those of the language model wait when many do.

**At the beginning of the language model.** The encoder shares the first group with the first layers of the language model, so that all groups have equal work on average. In the example the step then takes 3.30 units with equal images and 4.30 with concentrated ones. The placement is efficient on average and sensitive to every deviation.

**A copy on every accelerator.** Because the encoder is small, each accelerator can hold all of it. DeepSeek keeps the encoder outside the language model’s division [DeepSeek-AI et al. 2026b, Section 3.1 Training Infrastructure, ‘End-to-End Parallelism’] and divides each training step into three phases [DeepSeek-AI et al. 2026b, Section 3.1 Training Infrastructure, ‘End-to-End Parallelism’]. First, all accelerators encode the images of the step, divided equally. Second, the language model runs forward and backward as if on text alone. Third, the encoder runs backward. In the example this takes 3.15 units, whichever micro-batches contain the images, provided that they can be divided evenly.

The third placement separates the uneven work from the even work. Its price is memory, since the vectors of all images of a step and the intermediate results of the encoder, which its backward pass needs, must be held between the phases. A folded box below shows how one team avoids storing the intermediate results.

A copy on every accelerator requires that the encoder is small. NVIDIA compared shared and separate accelerators beside a language model of 120 billion parameters, on about 256 GPUs. Encoders of 1 and 3 billion parameters ran better on shared accelerators, whereas from 6 billion on separate ones were better [Karnati et al. 2026, Section 4 Experimental results], because a large encoder takes memory that the language model needs. The gain from separation was small, about 3 to 4% for each GPU in the main comparison [Karnati et al. 2026, A.3 Operating ranges for different modes], and at most 9.6% [Karnati et al. 2026, Abstract].

**To remember.** Replicate a small encoder on every accelerator and run it before and after the language model. Compare this with separate accelerators when the encoder has about 6 billion parameters or more, or when its memory prevents a good layout of the language model.

Saving the memory of a replicated encoder

The report on Kimi K2.5, which describes the same scheme with a copy on all GPUs [Kimi Team 2026 (Kimi K2.5), Section 4.5 Training Infrastructure, ‘4.5.1 Decoupled Encoder Process (DEP)’], discards the encoder’s intermediate results after the first phase and calculates them again [Kimi Team 2026 (Kimi K2.5), Section 4.5 Training Infrastructure, ‘4.5.1 Decoupled Encoder Process (DEP)’] before the third. This saves memory and costs one additional forward pass. The team states that training with images reached 90% of the efficiency of training on text alone [Kimi Team 2026 (Kimi K2.5), Section 4.5 Training Infrastructure, ‘4.5.1 Decoupled Encoder Process (DEP)’].

**To remember.** If the encoder’s intermediate results do not fit into memory between the phases, they can be discarded and calculated again, at the cost of one additional forward pass of the encoder.

### Dividing samples over GPUs

In *data parallelism*, copies of the whole model process different samples, and all wait for the slowest before the weights are updated (see Lecture 1.1 §4). The question is then which copy receives which sample. If no single sample dominates, a simple rule suffices: sort the samples by their work and give each in turn to the copy that has the least so far. The remaining difference between two copies is at most the work of a single sample.

The rule fails when one sample is very large, such as a long video, because it cannot be compensated by others. Such a sample has to be divided. In the training of Kimi K3, the patches of one large image are distributed over several accelerators [Team et al. 2026b, Section 5.2 Infra for 3T-class Pre-Training, ‘Dynamic CP in multimodal encoder’], which exchange the keys and values that attention requires.

A sample has two costs, one for the encoder and one for the language model, and a division that balances one may unbalance the other. They can be balanced separately, because the encoder’s output can be sent to another accelerator. The authors of OrchMLLM rearrange the samples between the components, and note that this does not change the gradients of a step [Zheng et al. 2025c, 3.3. Opportunity].

**To remember.** Balance the encoder by the number of patches and the language model by the number of tokens, each separately, and divide any single sample that exceeds the fair share of one accelerator.

A bound on the wait for the slowest group

How much waiting is to be expected if samples are assigned at random? Let each of $D$ groups process $b$ samples whose cost has the mean $\mu$ and the standard deviation $\sigma$. If the cost of a group were normally distributed, the expected cost of the slowest group, divided by the mean, would be at most

$$
1 + \frac{\sigma}{\mu} \sqrt{\frac{2 \ln D}{b}} .
$$

The bound grows slowly with the number of groups and falls with the number of samples in each. We have found no published value of $\sigma/\mu$. With an assumed value of 1, eight samples for each group, and 512 groups, the bound is 2.25. If only the encoder’s part varies, because the text has been packed to equal length, it is at most 1.35 with the 7B model and 1.04 with the 72B model. These values use the shares of §3, which hold if nearly all positions come from images. If half of them do, the bound is 1.20 and 1.02. For small batches and very uneven samples, the normal distribution is a poor description, and the wait can be longer.

> **Calculation.** The slowest of 512 groups: Whole cost varies: 1 + 1 × √(2 × ln 512 ÷ 8) = 2.25; Only the encoder varies, 7B: 1 + 0.28 × 1.25 = 1.35; 72B: 1 + 0.035 × 1.25 = 1.04; Half of the positions from images: shares of 16% and 1.8%, so 1.20 and 1.02

**To remember.** Uneven images are costly mainly where the encoder has a large share of the work and each group processes few samples.

Measured gains of training systems

The gains that published systems report range from about 7% to several times. Each number is a ratio to a baseline that the authors chose and ran themselves, so the numbers cannot be compared with each other. The table lists cases that show how much depends on the baseline.

| System                                                                                                     | Compared with                                               | Result                                                                                                                                                                                   |
|:-----------------------------------------------------------------------------------------------------------|:------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| OrchMLLM, 2,560 H100 GPUs [Zheng et al. 2025c, 8.1. Overall Results]                                       | an adapted version of Megatron-LM                           | 3.1 to 4.2 times the throughput [Zheng et al. 2025c, 8.1. Overall Results]                                                                                                               |
| The same                                                                                                   | its own program without balancing, and with smaller batches | 1.4 to 1.9 times [Zheng et al. 2025c, 8.1. Overall Results]                                                                                                                              |
| Mpipe, 512 accelerators (Li et al. 2026g)                                                                  | the authors’ version of an encoder on its own accelerators  | 1.21 times [Li et al. 2026g, Table 3]                                                                                                                                                    |
| Maestro, Qwen3.5-400B-A17B (with Qwen3-Next-80B-A3B: 1.07 times for each GPU) (Yuan et al. 2026 (Maestro)) | Megatron-LM                                                 | 1.24 times for each GPU, and in total the speed of training on text alone, with 12.5% more GPUs for the encoder [Yuan et al. 2026 (Maestro), Section 4.1 Vision-Language Model Training] |
| DistTrain, about 1,200 GPUs, 72B model (Zhang et al. 2024c)                                                | Megatron-LM                                                 | 1.3 times [Zhang et al. 2024c, 7.1. Overall Performance]                                                                                                                                 |

The two rows of OrchMLLM belong to the same system. The second is closer to the value of balancing alone, but it still includes the effect of larger batches.

**To remember.** Look for the comparison of a system with its own program without the new feature. It is the one that shows what the feature contributes.

## 5. Serving

**In short.** A request with an image has to be decoded, encoded, and read before the first word of the answer can be produced. The encoder delays not only this request but also others, because it occupies the accelerator while it runs. Some services therefore place encoders on separate accelerators, which pays if their requests contain enough images. Storing the encoder’s outputs shortens the wait for images that return, but beside a large language model it saves few accelerators.

A service is judged by the time a user waits and by the number of requests that each accelerator can handle. Images affect both. The encoder is added to the two phases of serving, reading the prompt and generating the answer (see Lecture 1.1 §2).

### The time to the first token

Between the arrival of a request with an image and the first token of its answer, four parts add up: waiting in a queue, preparing the image on the CPU, encoding, and reading the prompt, called *prefill*.

At the rate assumed in §3, half of the peak of an H100, one accelerator encodes the screenshot in 33 ms, and the 72B model reads it on eight accelerators in 100 ms. The encoder thus accounts for a quarter of the 134 ms, although it has only 4% of the operations. The reason is the division of the work: the language model is spread over eight accelerators, whereas the small encoder runs on one.

> **Calculation.** The time to the first token with the 72B model: Encoder 33.3 ms + prefill 100.2 ms = 134 ms; 33.3 ÷ 134 = 25% of the time, for 4% of the operations; Encoder spread over the eight GPUs without loss: 33 ÷ 8 = 4 ms

The share of the operations is therefore a poor guide to the share of the time if the two components run on different numbers of accelerators. Measured shares of the time vary widely between models. In a study of open models on A100 GPUs, image encoding accounted for 25% and 54% of the time to the first token in two models with a projector and a large encoder of 6 billion parameters [Qiu et al. 2025a, 3.1. Characterization on Open-Source LMM s], and for 79% and 65% in two models with cross-attention [Qiu et al. 2025a, 3.1. Characterization on Open-Source LMM s], in which the language model has little to read. In real traffic, the image also has to be downloaded, and requests wait for each other. In a trace of Alibaba’s cloud service, half of the requests with images spent 75% of their time to the first token before prefill began [Xiang et al. 2025, Section 4.2 Request Heterogeneity].

**To remember.** Measure the preparation, the encoding, and the prefill of a request separately. The encoder can take a large part of the wait even when it performs a small part of the operations.

### Separate encoders

A serving program processes many requests at once and generates one token for each of them in every step. While the encoder runs on the same accelerators, no such step can run. All other users wait, including those whose requests contain no image. In the trace mentioned above, a request with few image tokens can be held up at the encoding stage by earlier requests with many images [Xiang et al. 2025, Section 4.2 Request Heterogeneity]. A long text can be divided into pieces, with generation steps between them (see Lecture 7.1). An image encoder can be interrupted only between images, crops, or frames, because within one image every patch may read every other.

The more thorough solution runs encoding, prefill, and generation, called *decode*, each on accelerators of its own. This is called encode–prefill–decode disaggregation. DeepSeek describes the deployment of V4.1-Flash in this way [DeepSeek-AI et al. 2026b, Section 3.2 Inference System], without reporting a measured gain. The separation has three benefits. Requests without images are no longer delayed by encoders. The accelerators for encoding need not hold the language model. And the number of accelerators can be chosen separately for each stage.

The price is a transfer and the risk of idle accelerators. The transfer is small: the vectors of the screenshot for the 72B model have 44 MB and take about 2 ms on a common network link, whereas the keys and values that prefill sends to decode have 882 MB. The idle time is the more serious cost, because the demand for encoding varies. In the same trace, the rate of image tokens rose abruptly at one time of the day while the rate of text tokens remained constant [Xiang et al. 2025, Section 4.1 Modality Load Variance]. Encoders sized for such a peak are idle for the rest of the day.

> **Calculation.** Moving the encoder’s output: 72B: 2,691 tokens × 8,192 numbers × 2 bytes = 44 MB; 200 Gb/s = 25 GB/s, so 44 MB take 1.8 ms; Keys and values of the same tokens: 882 MB, or 20 times as much

Whether the separation pays therefore depends on the traffic and on the limits that the service has to meet. One test found the benefit under high load, and another under a tight limit on the time to the first token. A folded box below gives their conditions.

**To remember.** Separate encoders protect other requests from delay and allow each stage to be sized for its load. They pay only if the traffic contains enough images to keep them busy.

### Reusing encoder outputs

The same image is often processed more than once: a user asks a second question about it, or many users send the same one. Two stores can avoid repeated work. The cache of keys and values can be reused if the entire beginning of the prompt is identical (see Lecture 7.2). This saves encoding and prefill. An encoder cache keeps the output of the encoder, under a code calculated from the file and its size settings. It works wherever the image stands in the prompt, but saves only the encoding.

The outputs are small. For the 72B model they occupy a twentieth of the memory of the keys and values for the same image, so many can be kept. The saving, however, is limited by the encoder’s part of the work. In the example, a hit saves up to 33 of the 134 ms that the user waits. The number of accelerators hardly changes: if the encoder’s work is spread evenly over them, it is about 4% of the total, and even a hit rate of 90% raises the throughput of these two stages by only 4%. With the 7B model on a single accelerator, where the encoder has 30% of the work, the same hit rate would raise it by 37%.

> **Calculation.** Throughput with a hit rate of 0.9: 72B, encoder spread over all GPUs: 1 ÷ (1 − 0.9 × 0.04) = 1.04; 72B, one GPU encodes and seven wait: 1 ÷ (1 − 0.9 × 0.25) = 1.29; 7B on one GPU: 1 ÷ (1 − 0.9 × 0.30) = 1.37

If, with the 72B model, one accelerator encodes while seven wait, the gain appears to be 29%. Most of it results from ending the wait, which could also be achieved without a cache, by spreading the encoder’s work or by moving it to accelerators of its own. We have found no published rate at which images return in a commercial service. A replay of public chat requests gave a hit rate of about 28% for exactly repeated images [Gao et al. 2026 (VisMemo), 4.4. Performance Evaluation], but this measures one public website and a different kind of store.

**To remember.** Store encoder outputs to shorten the wait for images that return. Do not expect the store to save accelerators where the encoder is a small part of the work.

When an encoder cache saves accelerators, how many encoders a service needs, and how one encoder is divided

The first two questions can be answered from the encoder’s share of the time that accelerators are occupied. Let $\tau$ be this share for encoding and prefill together, counting accelerators that wait, and let $\eta$ be the hit rate, weighted by the work of the encoder. A hit removes the encoder’s part, so the throughput of the two stages rises by the factor

$$
\frac{1}{1 - \eta \tau} .
$$

| Hit rate | 7B on one GPU, $\tau = 0.30$ | 72B, encoder spread, $\tau = 0.04$ | 72B, one GPU encodes and seven wait, $\tau = 0.25$ |
|---------:|-----------------------:|-----------------------------:|---------------------------------------------:|
|      0.5 |                   1.18 |                         1.02 |                                         1.14 |
|      0.9 |                   1.37 |                         1.04 |                                         1.29 |
|        1 |                   1.43 |                         1.04 |                                         1.33 |

With a small language model on one GPU, the cache is worth more, because the encoder is a larger part of the work. The hit rate depends on where the outputs are kept. A cache inside one worker of the service helps only the requests that reach this worker, whereas a store shared by all workers [vLLM documentation, disaggregated encoder, 3. Cross-process reuse and caching] avoids this limit.

**The number of encoders.** If encoders and prefill use their accelerators equally well, the number of accelerators for encoding follows from the operations: 0.43 for each prefill accelerator with the 7B model, and 0.04 with the 72B model, if all positions come from images. Text in the prompts lowers these numbers, and an encoder cache reduces them by the hit rate.

> **Calculation.** GPUs for encoding: If all positions come from images, 7B: 16.4 ÷ 38.0 = 0.43 encoder GPUs for each prefill GPU; 72B: 16.5 ÷ 396.9 = 0.04

**Dividing the work of one request.** Two measures shorten the encoding of a single request. Several images, crops, or frames can be encoded at the same time on different accelerators, since they do not depend on each other. The encoder itself can also be divided, but only to a limited degree. An encoder of 630 million parameters was fastest on four accelerators [Qiu et al. 2025a, 3.1. Characterization on Open-Source LMM s] and slower again on eight [Qiu et al. 2025a, 3.1. Characterization on Open-Source LMM s], because the exchange of partial results then takes longer than the saved computation.

**To remember.** First remove the time in which accelerators wait for the encoder. Then estimate the value of a cache from the share that remains.

Tests of separate encoders, and measured gains of serving systems

The gains reported for separate encoders depend strongly on the requests of the test, as several studies show.

**When the separation helps.** A test on NVIDIA’s Dynamo found that separate encoders hardly shorten the time to the first token under light load, but delay the point at which queues begin to grow [Socek et al. 2026, Abstract]. Another study, with one model of 7 billion parameters, found the full separation best when the limit on the time to the first token is tight [Dong et al. 2025, Section 3.3 Difficulty in Disaggregation Method Selection], and combinations of the encoder with prefill or with decode better in other cases [Dong et al. 2025, Section 3.3 Difficulty in Disaggregation Method Selection]. How the encoder is run matters as much as where. In a comparison by the authors of a competing system, a program with separate encoders processed one request at a time, and its encoding accelerator was used at less than 10% [Zhu et al. 2026a, 4.2. End-to-End Comparison].

| System                                                                                 | Requests                                                                                     | Compared with                                                           | Result                                                                                                                                                      |
|:---------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------|:------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------|
| EPD (Singh et al. 2024)                                                                | 8 or 64 video frames, one request a second [Singh et al. 2024, Table 1], 8 A100              | vLLM, 0.42 and 3.11 s [Singh et al. 2024, Table 1] to the first token   | 0.24 and 1.00 s [Singh et al. 2024, Table 1]                                                                                                                |
| ModServe (Qiu et al. 2025a)                                                            | arrivals from a production trace [Qiu et al. 2025a, 5.1. Experimental Setup], up to 128 A100 | vLLM                                                                    | 3.3 and 5.5 times the throughput within the time limits for two models [Qiu et al. 2025a, 5.2. End-to-end Performance], all measures of the system together |
| HydraInfer with LLaVA-1.5-7B (with LLaVA-NeXT-7B: 1.2 to 2.1 times) (Dong et al. 2025) | five datasets, 32 H20                                                                        | vLLM                                                                    | 1.3 to 3.7 times the requests within the time limits [Dong et al. 2025, Section 5.2 SLO Attainment Evaluation]                                              |
| EAServe (Zhu et al. 2026a)                                                             | synthetic video, 8 RTX 6000                                                                  | vLLM and Dynamo, 1.32 and 0.95 requests a second within the time limits | 1.90 requests a second within the time limits [Zhu et al. 2026a, 4.2. End-to-End Comparison]                                                                |

All results in the table come from the authors of the respective system. The EPD study also uses, in its main comparison, images of 4,032 × 3,024 pixels and answers of only ten tokens [Singh et al. 2024, Section 4.1 SLO Attainment for End-to-End Generation], which places nearly all work in the stages that the system improves.

**To remember.** Before applying a published gain to a service, compare the size and number of the images and the length of the answers with those of its own requests.

## 6. Summary

**In short.** An image becomes tokens by cutting, encoding, merging, and inserting. Its number of tokens determines most of its cost, and the encoder’s uneven work determines how well many accelerators can be used. Calculate both before choosing a model, a layout for training, or a layout for serving.

- **Path.** An image is resized, cut into patches, encoded, merged, and inserted between the words. Patches determine the encoder’s work, and tokens the language model’s (§1).
- **Design.** An encoder with a projector is a reasonable default. Cross-attention suits large images with short texts, and image tokens in the vocabulary suit models that also generate images. Whether the largest models still need an encoder is open (§1).
- **Tokens.** The count is the area of the image divided by the area of one token, up to the limit of the model. Choose the budget by the smallest detail that the task needs (§2).
- **Video and sound.** A video has frames kept times tokens for each frame. Sound has a fixed number for each second (§2).
- **Compute.** Compare $k N_{\mathrm E}$ with the active parameters $N$. If the first is much smaller, save tokens, and otherwise consider the encoder too (§3).
- **Memory.** Every image in the context keeps its keys and values, so conversations with many images reach the limit of memory early (§3).
- **Training.** A frozen encoder costs a third of a trained one, but beside a very large model the saving is small (§3).
- **Placement.** Packing by length does not balance the encoder. Replicate a small encoder on all accelerators and run it before and after the language model, and compare this with separate accelerators for an encoder of about 6 billion parameters or more (§4).
- **Serving.** Measure encoding and prefill separately. Separate encoders protect other requests if the traffic has enough images. Storing encoder outputs shortens the wait for returning images, and saves many accelerators only beside a small language model (§5).

## 7. Open questions

**In short.** It is not known whether the largest models need an encoder, how much an even distribution planned in advance would gain, or what the operations of an encoder cost in time in a real service.

- **The need for an encoder.** Two studies of small models disagree on whether the advantage of an encoder disappears with scale. We have found no comparison at the size of the largest models.
- **Planning the balance in advance.** The size of every image is known before the encoder runs, so the work of a whole step could be planned by the data loader. We have found no comparison of such a plan with balancing after the samples have been drawn.
- **Operations and time.** We have found no published measurement that gives the operations and the time of the same encoder and language model at the batch sizes of a real service. The times in this lecture therefore rest on an assumed rate.

## 8. Check yourself

**Explain**

1.  Why can a language model that was trained on text accept the vectors of an image, and what has to be trained before it can use them?
2.  Why may an image encoder read patches in all directions, whereas a language model may read only earlier positions?
3.  Two training sequences have the same number of tokens. Why can one of them delay a whole training step?

**Estimate**

4.  A screenshot of 1,280 × 720 pixels is sent to Qwen2.5-VL 7B. Calculate the number of tokens and patches, the operations of the encoder and of the prefill (weights only), and the memory of its keys and values.
5.  An encoder with 0.4 billion parameters merges 16 patches into one token, and the language model has 6.4 billion parameters. What is the encoder’s share of the operations? What happens to the share and to the total for the same image if only 4 patches are merged?
6.  A model with cross-attention has additional layers with a quarter of the parameters of the language model. A request has 1,000 image tokens and 2,000 text tokens. Compare the cost of the prompt with that of a model with a projector.

**Diagnose**

7.  In a training run with images, the accelerators of the language model are often idle, although all sequences are packed to the same length. The loader delivers its batches in time. What do you measure first, and what are two remedies?
8.  A model answers questions about large objects in a scanned form correctly, but often misreads the numbers in it. Which two settings do you check before replacing the model?

**Decide**

9.  A service runs the 72B model of the running example. A colleague proposes to store encoder outputs in order to reduce the number of accelerators, and expects a hit rate of 90%. What do you answer?
10. You train a language model with 100 billion active parameters and an encoder of 0.4 billion that merges 4 patches. Would you freeze the encoder to save compute?

Answers

1.  The layers process vectors and do not depend on their origin. The encoder and the projector, or the language model itself, must be trained so that the vectors represent the content of the image in a form that the layers can use (Background).
2.  The language model is trained to predict the next position, so it must not see it. The encoder predicts no next patch, and the whole image is available from the start (§1).
3.  The sequences can contain different numbers of images. The encoder’s work follows the number of patches, and all other accelerators wait until the slowest has finished (§4).
4.  $1{,}280 / 28 = 45.7 \to 46$ and $720 / 28 = 25.7 \to 26$, so 1,196 tokens and $4 \times 1{,}196 = 4{,}784$ patches. Encoder: $2 \times 0.634 \times 10^9 \times 4{,}784 = 6.1$ TFLOPs. Prefill: $2 \times 6.53 \times 10^9 \times 1{,}196 = 15.6$ TFLOPs. Memory: $1{,}196 \times 57{,}344$ bytes, or about 69 MB (§1, §3).
5.  $k N_{\mathrm E} = 16 \times 0.4 = 6.4$ billion equals $N$, so the share is one half. With 4 patches for each token, the image has four times as many tokens. The encoder’s work stays the same, and the language model’s is four times as large. The share falls to $1.6 / (1.6 + 6.4) = 20\%$, but the total rises from 2 to 5 times the encoder’s work (§3).
6.  Projector: 3,000 tokens pass through the model. Cross-attention: $1.25 \times 2{,}000 = 2{,}500$, or 83% of it, without the keys and values of the image. The saving is small, because the text is long (§1).
7.  The time of the encoder for each micro-batch, compared with the number of patches in it. Remedies are to divide the images of a step evenly over copies of the encoder on all accelerators, or to give the encoder accelerators of its own and balance their samples by patches (§4).
8.  The limit or budget to which the image is reduced before encoding, and the number of patches that are merged into one token, or the use of crops, if the program allows a choice. Repeat the test with a larger budget, or with crops of the form (§2).
9.  The encoder has about 4% of the work of encoding and prefill, so if it is spread evenly, throughput rises by about 4% in these two stages, and less if decoding is counted. If one accelerator encodes while seven wait, first remove the wait. The store is still useful, because it saves up to 33 of 134 ms for a returning image (§5).
10. Not for this reason. $k N_{\mathrm E} = 1.6$ billion, or about 1.6% of the operations, of which freezing saves two thirds. The decision depends on quality and on the stability of the encoder’s gradients (§3).

## 9. Limits of the evidence

**In short.** The rules for counting tokens are well documented. The costs are our calculations from published sizes. The gains of training and serving systems come from their own authors, and the comparisons of designs from small models.

- **Rules for tokens.** They come from technical reports, one configuration file, and the pages of providers. The pages can change without notice.
- **Costs of the example.** The operations and the memory follow from published sizes. The times assume that every accelerator sustains half of its peak rate and that the work divides without loss. Real times will differ.
- **Comparisons of designs.** The controlled studies of encoders use language models of at most a few billion parameters. Reports on large models state what was done, mostly without a comparison.
- **Gains of systems.** Each number comes from the authors of the system, with a baseline and requests of their choice.

The description of encoders, projectors, cross-attention, and contrastive training, where no source is marked, is common knowledge of the field.

**To remember.** Trust the calculations for the order of magnitude and for comparisons between designs, and measure before deciding about a real system.

## Further reading

- Bai et al., *Qwen2.5-VL Technical Report* (2025): the encoder and the rule for tokens of the running example, with all sizes (Bai et al. 2025a).
- Llama Team, *The Llama 3 Herd of Models* (2024), §7: a design with cross-attention, and one page on its training at scale (Grattafiori et al. 2024).
- Chameleon Team, *Chameleon* (2024): image tokens in the vocabulary, and the instabilities that follow (Chameleon Team 2024).
- Brown et al. (2026): a controlled study of what an encoder contributes, with every stage of training counted (Brown et al. 2026).
- Gemma Team, *Gemma 4 Technical Report* (2026): budgets of tokens, and a model without an encoder beside models with one (Gemma Team 2026).
- Qiu et al., *ModServe* (2025): measured times of each stage for six models, and requests from production (Qiu et al. 2025a).

## References

- Anthropic, vision (page). Vision. https://platform.claude.com/docs/en/build-with-claude/vision
- Bai et al. 2025a. Qwen2.5-VL Technical Report. https://arxiv.org/abs/2502.13923
- Bai et al. 2025b. Qwen3-VL Technical Report. https://arxiv.org/abs/2511.21631
- Brown et al. 2026. Aggressive Compression Enables LLM Weight Theft. https://arxiv.org/abs/2601.01296
- Chameleon Team 2024. Chameleon: Mixed-Modal Early-Fusion Foundation Models. https://arxiv.org/abs/2405.09818
- Chen et al. 2026j. How Far Are We from Removing the Visual Encoder? Scaling Laws for Encoder-Free Multimodal Pretraining. https://arxiv.org/abs/2609.35457
- Clark et al. 2026. Molmo2: Open Weights and Data for Vision-Language Models with Video Understanding and Grounding. https://arxiv.org/abs/2601.10611
- Cui et al. 2025d. Emu3.5: Native Multimodal Models are World Learners. https://arxiv.org/abs/2510.26583
- DeepSeek-AI et al. 2026b. DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression. https://arxiv.org/abs/2609.19969
- Dong et al. 2025. HydraInfer: Hybrid Disaggregated Scheduling for Multimodal Large Language Model Serving. https://arxiv.org/abs/2505.12658
- Frontier Pre-training at Microsoft AI. Frontier Pre-training at Microsoft AI. https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/
- Gao et al. 2026 (VisMemo). Visual Cache Reuse for Efficient Multimodal Inference. https://arxiv.org/abs/2610.25136
- Ge et al. 2026. What Does the Visual Encoder Buy? Visual Information Gain in Encoder-Free Multimodal Pretraining. https://arxiv.org/abs/2611.26917
- Gemma Team 2025. Gemma 3 Technical Report. https://arxiv.org/abs/2503.19786
- Gemma Team 2026. Gemma 4 Technical Report. https://arxiv.org/abs/2607.02770
- Google, Gemini API media resolution (page). Google AI Studio. https://aistudio.google.com/docs/media-resolution
- Google, Gemini API token counting (page). Google AI Studio. https://ai.google.dev/gemini-api/docs/tokens
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Karnati et al. 2026. Heterogeneous Parallelism for Multimodal Large Language Model Training. https://arxiv.org/abs/2605.27678
- Kimi Team 2026 (Kimi K2.5). Kimi K2.5: Visual Agentic Intelligence. https://arxiv.org/abs/2602.02276
- Li et al. 2026g. HyperParallel-Mpipe: A Composable Algebra System for Optimizing MLLM Training over Supernode Clusters. https://arxiv.org/abs/2607.03229
- Liew et al. 2026. Scaling Laws for Vision-Language Fusion. https://arxiv.org/abs/2611.22351
- Mistral Large 4. Mistral Large 4. https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/main/assets/technical_report.pdf
- NVIDIA 2026 (Nano Omni). Nemotron 3 Nano Omni: Efficient and Open Multimodal Intelligence. https://arxiv.org/abs/2604.24954
- OpenAI, images and vision (page). Images and vision. https://developers.openai.com/api/docs/guides/images-vision
- Qiu et al. 2025a. ModServe: Modality- and Stage-Aware Resource Disaggregation for Scalable Multimodal Model Serving. https://arxiv.org/abs/2502.00937
- Qwen3-VL-8B preprocessor configuration. preprocessor_config.json · Qwen/Qwen3-VL-8B-Instruct at main. https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/blob/main/preprocessor_config.json
- Singh et al. 2024. Efficiently Serving Large Multimodal Models Using EPD Disaggregation. https://arxiv.org/abs/2501.05460
- Socek et al. 2026. Workload-Dependent Latency Benefits of Heterogeneous E/PD Disaggregation in Dynamo for Multimodal Inference. https://arxiv.org/abs/2612.15515
- Team et al. 2026b. Kimi K3: Open Frontier Intelligence. https://arxiv.org/abs/2607.24653
- vLLM documentation, disaggregated encoder. Disaggregated Encoder¶. https://docs.vllm.ai/en/latest/features/disagg_encoder/
- Wang et al. 2026 (ERNIE 5.0). ERNIE 5.0 Technical Report. https://arxiv.org/abs/2602.04705
- Wang et al. 2026 (MOSS-VL). MOSS-VL Technical Report. https://arxiv.org/abs/2608.15045
- Xiang et al. 2025. ServeGen: Workload Characterization and Generation of Large Language Model Serving in Production. https://arxiv.org/abs/2505.09999
- Xie et al. 2026 (LLaVA-OneVision-2.5). LLaVA-OneVision-2.5: Towards Codec-Native Full-Frame-Rate Streaming Intelligence. https://arxiv.org/abs/2612.38897
- Xu et al. 2025b. Qwen2.5-Omni Technical Report. https://arxiv.org/abs/2503.20215
- Xu et al. 2025c. Qwen3-Omni Technical Report. https://arxiv.org/abs/2509.17765
- Xue et al. 2025. DIP: Efficient Large Multimodal Model Training with Dynamic Interleaved Pipeline. https://arxiv.org/abs/2504.14145
- Yuan et al. 2026 (Maestro). Accelerating Compound LLM Training Workloads with Maestro. https://arxiv.org/abs/2605.10501
- Zadouri et al. 2026. FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling. https://arxiv.org/abs/2603.05451
- Zhang et al. 2024c. DistTrain: Addressing Model and Data Heterogeneity with Disaggregated Training for Multimodal Large Language Models. https://arxiv.org/abs/2408.04275
- Zheng et al. 2025c. OrchMLLM: Orchestrate Multimodal Data with Batch Post-Balancing to Accelerate Multimodal Large Language Model Training. https://arxiv.org/abs/2503.23830
- Zhu et al. 2026a. EAServe: Encode-Aware Disaggregated Serving for Multimodal Large Language Models. https://arxiv.org/abs/2609.31551
