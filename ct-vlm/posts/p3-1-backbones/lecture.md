# Language Models for CT Reports

Source: https://xserban.github.io/folia/ct-vlm/posts/p3-1-backbones/ · Version 0.25 (2026-12-28) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Hamamci et al. 2024b, Developing the CT-CHAT model], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture asks which properties of the language model matter for a report on a chest CT: its size, what it was trained on before, the layout of its attention, and the way it reasons and cuts words. The lecture assumes Lecture 1.3 on the scores and Lecture 2.1 on the number of visual tokens. The list of models dates from December 2026.*

## Introduction

A research group has trained an encoder for chest CT. It now needs a language model that turns the visual tokens of the encoder into a report. The open models on offer range from less than one billion to several hundred billion parameters. The large ones do better in most tests with text. They also need a very large graphics processor or several, and they answer more slowly. The group has to choose before the main training begins, because the projector is trained for one language model and does not fit another.

The choice seems easy to those who know language models from other uses: take the largest one that the hardware can run. The studies on chest CT do not settle whether this rule holds. The comparisons in the held papers, which are the publications collected for this series, point in both directions: with a larger model of the same family, the F1 of reports on chest CT fell in some and rose in others (§2). This lecture sets the studies side by side and asks what distinguishes them, as far as they allow an answer.

**Running example.** The constructed scan of the series shows a nodule of 6 mm in the right lower lobe, a small effusion on the left, calcified coronary arteries, and some fluid around the heart. We give it to CT-CHAT, the first system of this series (see Lecture 1.1). Its projector always passes 256 visual tokens [Hamamci et al. 2024b, Developing the CT-CHAT model] to the language model, and the language model is available with 70 and with 8 billion parameters [Hamamci et al. 2024b, Developing the CT-CHAT model]. The weights of the larger one need 141 GB in 16 bits, those of the smaller one 16 GB . Both read the same 256 vectors. Whether a trace of the nodule is left in them is decided before the first word of the report (see Lecture 2.1 §3).

> **Calculation.** Weights of Llama 3.1 with 70 billion parameters: One layer: 855.6 million. 80 layers and two tables of 128,256 × 8,192: 70.55 billion; × 2 bytes = 141 GB, against 16.06 GB with 8 billion: 8.8 times as much

**Outline.** The background describes the parts of a language model and the scores of this lecture. §1 lists the models in use and five questions to ask of each. §2 contains the main argument: it sets the held comparisons of size side by side. §3 turns to what a model has seen before its training on CT. §4 describes how the image enters the model, and calculates how many slices a word can read directly. §5 deals with models that write down their reasoning, and §6 with rare medical words. §7 applies the results to a hospital with one graphics processor.

**To remember.** A language model can describe only what the visual tokens still contain. Ask first what reaches it, and then how large it should be.

## Background

**In short.** A language model cuts text into tokens, turns each token into a vector, and predicts the next token. Visual tokens enter as vectors and skip the first two steps. Published models exist in several stages, from a plain predictor of text to a model that follows instructions and may write down its reasoning. This lecture reads their reports with two kinds of scores, one for listed findings and one for the whole report.

### Parts of a language model

A language model receives a sequence of tokens and predicts the next one. Four parts take part in this.

- **The tokeniser** cuts a text into pieces from a fixed list, the *vocabulary*. A piece is a word or a part of a word (§6).
- **The input table** contains one vector for each entry of the vocabulary.
- **The layers** follow each other. In each, attention lets a token read from earlier ones, and a small network then changes each token by itself (see Lecture 2.4).
- **The output layer** gives every entry of the vocabulary a score. The next token is chosen from these scores and appended to the sequence, and the calculation starts again.

Visual tokens have no entry in the vocabulary. The projector produces vectors of the right length, and these are put in the places where the input table would have delivered words. From the first layer on, the model treats them like any other token.

The number of *parameters* is the number of weights in the input table, the layers, and the output layer. The tokeniser has none. It decides how much memory the model needs and how long each token of the report takes. It also limits how much the model can store from its training: grammar, the usual form of a report, and facts, such as which findings occur together. It does not limit or extend what is visible in the present scan.

**To remember.** From the first layer on, visual tokens count like words. They take up the same places in the sequence, the same memory, and the same reach of attention.

### Stages of a published model

Makers publish a model at several stages of its training. A base model has only learned to continue text. An *instruct* model was then trained to carry out requests, by instruction tuning. A *reasoning* model writes intermediate steps before the answer, and some models can do either. Systems for CT usually begin with an instruct model and train it further on scans and reports.

Models also differ in what they have read. Some have seen text only. Others are vision-language models in their own right, trained on photographs and drawings with text. If such a model is used for CT, its own encoder is usually removed, and only the part that reads visual tokens is kept.

**To remember.** Two models with the same name may differ in their stage and version. Note both before you compare their results.

### Scores of the reports

Two kinds of scores appear in this lecture. All are written from 0 to 1, except the ratings of one judge in §2, which have a scale of their own.

The first counts *findings*. A program reads the finished report and notes for each of 18 findings whether the report states it. The same is done for the report of the radiologist. *Precision* is the share of the stated findings that are correct. *Recall* is the share of the findings of the radiologist that the report states. The *F1* combines both (see Lecture 1.3). For several findings it is averaged. The macro F1 gives each finding the same weight. The support-weighted F1 counts frequent findings more. The micro F1 counts all decisions on all findings together. The three must not be compared with each other. In two evaluations of §2, a language model takes the place of the program and compares the findings of the two reports.

The second kind judges the *whole report*. GREEN is the score of a language model that reads both reports and counts agreements and errors. It covers findings that no list contains. It also has a high *floor*, the score that a system reaches without the patient’s scan (see Lecture 4.4 §6). In one study of this lecture, reports written for the scan of another patient [Liang et al. 2026b, Table 2] still received 0.29.

**To remember.** When two systems differ in F1, look at precision and recall separately. A model that says less and one that invents more can lose the same amount of F1.

## 1. The models in use

**In short.** Most systems for chest CT in our table use general open language models with 2 to 8 billion parameters. The names change every few months. Five questions stay the same: the size, the training before CT, the layout of attention, the licence, and the memory.

### Five questions that last

A list of models is out of date soon after it is written. The questions that one asks of a model last longer.

1.  **Size.** How many parameters does it have? This sets the memory and the time for each word. Whether it improves the report is the subject of §2.
2.  **Starting point.** Has it seen images before, or medical text, or neither (§3)?
3.  **Layout.** Does every layer of attention see the whole scan (§4)?
4.  **Licence.** May the weights be used for the purpose, changed, and passed on? The answer can differ between two sizes of one family. Qwen2.5 with 3 billion parameters has a licence for research [Qwen et al. 2024, Table 1], while the version with 7 billion has Apache 2.0 [Qwen et al. 2024, Table 1] (§7, and Lecture 5.1).
5.  **Memory.** Do the weights fit into the available graphics processor, together with the visual tokens (see Lecture 2.4 §1)?

A sixth point concerns the report itself. The language of the report must be one that the model writes well. The makers of Llama 3 name eight languages [Grattafiori et al. 2024, Section 5.2 Post-trained Language Model, ‘5.2.4 Multilingual Benchmarks’] that it supports, and those of Qwen3 119 languages and dialects [Yang et al. 2025, Abstract]. For CT reports this has hardly been tested. The reports of CT-RATE were translated from Turkish into English [Hamamci et al. 2024b, Creating the CT-RATE dataset], and almost all results of this lecture concern this English text.

**To remember.** Describe a language model by size, starting point, layout, licence, and memory. A new model can then be compared with the old ones on the day it appears.

### The list of December 2026

The table shows the language models of systems for reports or questions on CT among the held papers, as they stood in December 2026. Tests with other language models are in brackets.

| System                                                      | Language model                                                                                                            | Parameters in billions |
|:------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------|:-----------------------|
| NV-Reason-CT (Myronenko et al. 2026)                        | Qwen3.5 [Myronenko et al. 2026, Section 3.2 Model architecture and volumetric interface]                                  | 4                      |
| MedGemma 1.5 (Sellergren et al. 2026)                       | Gemma 3, trained further on medical data                                                                                  | 4                      |
| CT-CHAT (Hamamci et al. 2024b)                              | Llama 3.1 (Vicuna, Mistral)                                                                                               | 8 and 70 (13, 7)       |
| AdaRAG-CT (Liang et al. 2026a)                              | Llama 3.1 and 3.3 [Liang et al. 2026a, Section 4.1 Base Model]                                                            | 8 and 70               |
| M3D-LaMed (Bai et al. 2024)                                 | LLaMA 2 [Bai et al. 2024, Section 4.1 Model Architecture, ‘4.1.3 LLM’]                                                    | 7                      |
| Reg2RG (Chen et al. 2024g)                                  | LLaMA 2 (GPT-2)                                                                                                           | 7                      |
| BTB3D (Hamamci et al. 2025a)                                | Llama 3.1 [Hamamci et al. 2025a, Section 4.2 Radiology report generation from 3D chest CT]                                | 8                      |
| ORCA (Liang et al. 2026c)                                   | Llama 3.1 [Liang et al. 2026c, A.3 Implementation details, ‘Text generation’]                                             | 8                      |
| SelfCue (Liang et al. 2026d)                                | Llama 3.1 and MedGemma [Liang et al. 2026d, Section 5.1 Setup]                                                            | 8 and 27               |
| OmniCT (Lin et al. 2026a)                                   | Qwen2.5 (Phi-4-mini) [Lin et al. 2026a, Table 7]                                                                          | 3 and 7 (3.8)          |
| RadSight (Liu et al. 2026a)                                 | Qwen3-VL [Liu et al. 2026a, Section 5.1 Experimental Settings]                                                            | 4 and 8                |
| ClinFusion (Yuan et al. 2026b)                              | Qwen3-VL [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’]                           | 8 and 32               |
| Hulu-Med (Jiang et al. 2025)                                | Qwen2.5 and Qwen3 [Jiang et al. 2025, Overview of Hulu-Med, ‘Model Architecture and Training’]                            | 7, 14, and 32          |
| Report writer of the Merlin model (Blankemeier et al. 2024) | RadLlama, from Llama 2 [Blankemeier et al. 2024, Section 4.5 Adapted Tasks]                                               | 7                      |
| Photon (Fang et al. 2026)                                   | Qwen2.5-VL [Fang et al. 2026, B.6 Zero-shot and out-of-domain evaluation, ‘Training-free zero-shot setting on MedFrameQ…] | 3                      |
| MedScribe (Orlando et al. 2026)                             | Llama 3.1 (Llama 3.3) [Orlando et al. 2026, Table 10]                                                                     | 8 (70)                 |
| CLarGen (Maye-Lasserre et al. 2026)                         | MedGemma, not trained further (Llama 3.1) [Maye-Lasserre et al. 2026, Section 3 Method, ‘Stage 3: Frozen LLM synthesis’]  | 27 (8)                 |
| Report test of COLIPRI (Wald et al. 2025b)                  | Qwen2.5 [Wald et al. 2025b, Section 4.1 Classification and report generation]                                             | 1                      |
| U-VLM (Shi et al. 2026)                                     | own small model, trained from the start (Qwen3) [Shi et al. 2026, Section 3.1 Datasets and Setup]                         | 0.1 (4)                |

Of the 19 systems, 16 use a language model between 2 and 8 billion parameters . This is a count over our own table and not over the field. The table contains what we collected for this series, and a system that was not published with these details is missing. Models that are switched together from several parts, called mixtures of experts, do not occur in the table, although several makers offer them.

> **Calculation.** Systems by the size of the language model: 19 systems in the table; With at least one model of 2 to 8 billion parameters: 16; Below: U-VLM (0.1) and the test of COLIPRI (1). Above: CLarGen (27); With a further model of 14 billion or more: 5 of the 16, without tests in brackets

The size in use is mainly a matter of cost, as we read it. A model of 8 billion parameters fits on one graphics processor for training with a few additional weights. For CT-CHAT, the version with 70 billion was trained on four large processors, the smaller ones on two [Hamamci et al. 2024b, Computational hardware and software].

Properties of the model families

| Model                                                 |                                  Vocabulary, entries | Attention                         |                                                                                                                          Longest input, tokens | Licence                                                                                         |
|:------------------------------------------------------|-----------------------------------------------------:|:----------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------:|:------------------------------------------------------------------------------------------------|
| Llama 3.1, 8 and 70 billion (Grattafiori et al. 2024) |           128,000 [Grattafiori et al. 2024, Table 3] | every layer sees everything       |                                                                                                                                        128,000 | own licence of the maker [Grattafiori et al. 2024, Section 1 Introduction]                      |
| Qwen3, 0.6 to 235 billion (Yang et al. 2025)          |   151,669 [Yang et al. 2025, Section 2 Architecture] | every layer sees everything       | 32,768 in training [Yang et al. 2025, Section 3.2 Pre-training Stage], 128,000 stated from 4 billion parameters on [Yang et al. 2025, Table 1] | Apache 2.0 [Yang et al. 2025, Abstract]                                                         |
| Qwen3.5, 4 billion (Qwen/Qwen3.5-4B)                  |            248,320 [Qwen/Qwen3.5-4B, Model Overview] | one layer in four sees everything |                                                                                                     262,144 [Qwen/Qwen3.5-4B, Serving Qwen3.5] | not stated in the held text                                                                     |
| Gemma 3, 1 to 27 billion (Team et al. 2025)           | 262,000 [Team et al. 2025, Section 2.2 Pre-training] | one layer in six sees everything  |                                                                  128,000 [Team et al. 2025, Section 2 Model Architecture], the smallest 32,000 | not stated in the held text                                                                     |
| MedGemma 1.5, 4 billion (MedGemma 1.5 model card)     |                                           as Gemma 3 | as Gemma 3                        |                                                                                                                                     as Gemma 3 | terms of the maker for health models [MedGemma 1.5 model card, Access MedGemma on Hugging Face] |
| Mistral, 7 billion (Jiang et al. 2023b)               |                                      not stated here | windows of 4,096 tokens           |                                                                                                                                not stated here | Apache 2.0 [Jiang et al. 2023b, Abstract]                                                       |

The table was read in December 2026. Before a decision, read the current page of the model, because a maker can change the terms from one version to the next.

**To remember.** Models of the same size can differ in what a layer sees and in what their licence permits. The number of parameters does not show either.

**To remember.** Do not choose a size because others use it. The usual size shows what groups could afford, and it was seldom compared with another.

## 2. Size

**In short.** The held comparisons point in both directions: between two sizes of one family, the F1 of reports on chest CT fell by up to 0.06 where the language model of a system for radiology was exchanged, and mostly rose, by up to 0.12, where published models for many kinds of images were compared. The losses lie between 0.005 and 0.063, and the smallest of them show no direction. The published models of two sizes were trained separately by their makers. Judges of the whole report disagreed as well. In AdaRAG-CT and CT-CHAT the loss was almost entirely a loss of recall. The difference between a weak and a good encoder was much larger than most of these effects. Among good encoders, the encoder and the language model mattered about equally, but most of the language models had not been tuned.

### The expectation from text

For text, the expectation of a gain is well founded. A larger model predicts text better, provided that the amount of training text grows with it. If only one of the two grows, the gains become smaller and smaller [Kaplan et al. 2020, Section 1.1 Summary, ‘Universality of overfitting’]. This law was measured on models trained from the start on text. It says nothing directly about a finished model that is adapted to CT.

It does suggest what to look at. When a system for CT receives a larger language model, two things usually remain as they were. One is the training set of a few ten thousand scans with reports. The other is the set of visual tokens for each scan. The larger model knows more about language and medicine, and it receives no more about the patient. Whether its reports improve has to be measured.

**To remember.** The laws of growth for text assume that the data grow as well. In a system for CT, the scans and the visual tokens usually stay the same.

### Held comparisons side by side

The table lists the comparisons that we found in the held papers. In each pair, two sizes of one family wrote reports on chest CT, and the F1 of the findings was measured on CT-RATE. The upper part contains systems for radiology whose language model was exchanged within one study. In each pair, one team trained both sizes, and both started from the same encoder. The lower part contains models for many kinds of images that were published in two sizes. Here whole models are compared, which may differ in training, version, and input as well as in size. Rows under one heading come from one evaluation and are not independent of each other. MedScribe, whose language model reads text only, follows further below.

| Language model                                                                  | Billions of parameters | F1, smaller and larger model                                                                                                         | Kind of F1, and judge of the whole report                                                                                                                              | Input                                                                                                          | Other differences, trainings                                      |
|:--------------------------------------------------------------------------------|:-----------------------|:-------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------|
| **Systems for radiology: CheapCT** (Liang et al. 2026b)                         |                        |                                                                                                                                      |                                                                                                                                                                        |                                                                                                                |                                                                   |
| Llama                                                                           | 8, 70                  | 0.416 and 0.403 (−0.013), mean of nine encoder variants                                                                              | average not stated. GREEN 0.310 and 0.349                                                                                                                              | 216 tokens or fewer                                                                                            | version 3.1 and 3.3, rank of the adaptation, one training         |
| **Systems for radiology: evaluation of AdaRAG-CT** (Liang et al. 2026a)         |                        |                                                                                                                                      |                                                                                                                                                                        |                                                                                                                |                                                                   |
| AdaRAG-CT without retrieval, Llama                                              | 8, 70                  | 0.455 and 0.405 (−0.050)                                                                                                             | support-weighted. Judge 7.30 and 7.10                                                                                                                                  | 5 tokens                                                                                                       | version 3.1 and 3.3, one training                                 |
| AdaRAG-CT with retrieval, Llama                                                 | 8, 70                  | 0.480 and 0.426 (−0.054)                                                                                                             | support-weighted. Judge 7.75 and 7.53                                                                                                                                  | 5 tokens                                                                                                       | the same, and reports for each step                               |
| CT-CHAT, Llama 3.1 (Hamamci et al. 2024b)                                       | 8, 70                  | 0.224 and 0.161 (−0.063)                                                                                                             | support-weighted. Judge 6.73 and 6.02                                                                                                                                  | 256 tokens                                                                                                     | number of processors, one training                                |
| **Systems for radiology: *Resolution Meets Reduction*** (Suprijadi et al. 2026) |                        |                                                                                                                                      |                                                                                                                                                                        |                                                                                                                |                                                                   |
| Qwen3-VL with Primus                                                            | 2, 4                   | 0.473 and 0.441 [Suprijadi et al. 2026, Table 6] (−0.032)                                                                            | macro                                                                                                                                                                  | 1,728 [Suprijadi et al. 2026, Table 3] tokens                                                                  | settings searched for the smaller model, three trainings          |
| Qwen3-VL with Curia                                                             | 2, 4                   | 0.498 and 0.492 [Suprijadi et al. 2026, Table 6] (−0.006)                                                                            | macro                                                                                                                                                                  | 2,048 [Suprijadi et al. 2026, Table 3] tokens                                                                  | the same                                                          |
| **Systems for radiology: RadSight** (Liu et al. 2026a)                          |                        |                                                                                                                                      |                                                                                                                                                                        |                                                                                                                |                                                                   |
| Qwen3-VL                                                                        | 4, 8                   | 0.365 [Liu et al. 2026a, Table 1] and 0.360 [Liu et al. 2026a, Table 1] (−0.005)                                                     | average not stated                                                                                                                                                     | number of tokens not stated                                                                                    | examples for each step [Liu et al. 2026a, Table 9], one training  |
| **Published models: evaluation of ClinFusion** (Yuan et al. 2026b)              |                        |                                                                                                                                      |                                                                                                                                                                        |                                                                                                                |                                                                   |
| Hulu-Med                                                                        | 7, 32                  | 0.183 [Yuan et al. 2026b, Table in S5 Supplementary Tables] and 0.234 [Yuan et al. 2026b, Table in S5 Supplementary Tables] (+0.051) | average not stated, findings compared by a language model                                                                                                              | all slices                                                                                                     | version of the language model the same, each trained by the maker |
| ClinFusion                                                                      | 8, 32                  | 0.216 [Yuan et al. 2026b, Table in S5 Supplementary Tables] and 0.239 [Yuan et al. 2026b, Table in S5 Supplementary Tables] (+0.023) | the same                                                                                                                                                               | number not stated                                                                                              | each version trained by its maker                                 |
| Lingshu                                                                         | 7, 32                  | 0.099 [Yuan et al. 2026b, Table in S5 Supplementary Tables] and 0.122 [Yuan et al. 2026b, Table in S5 Supplementary Tables] (+0.023) | the same                                                                                                                                                               | 32 slices by default                                                                                           | each version trained by its maker                                 |
| Qwen2.5-VL                                                                      | 7, 32                  | 0.096 [Yuan et al. 2026b, Table in S5 Supplementary Tables] and 0.142 [Yuan et al. 2026b, Table in S5 Supplementary Tables] (+0.046) | the same                                                                                                                                                               | 32 slices by default                                                                                           | each version trained by its maker                                 |
| Qwen3-VL                                                                        | 8, 32                  | 0.173 [Yuan et al. 2026b, Table in S5 Supplementary Tables] and 0.205 [Yuan et al. 2026b, Table in S5 Supplementary Tables] (+0.032) | the same                                                                                                                                                               | 32 slices by default                                                                                           | each version trained by its maker                                 |
| MedGemma                                                                        | 4, 27                  | 0.110 [Yuan et al. 2026b, Table in S5 Supplementary Tables] and 0.107 [Yuan et al. 2026b, Table in S5 Supplementary Tables] (−0.003) | the same                                                                                                                                                               | 32 slices by default                                                                                           | version 1.5 and the one before, each trained by the maker         |
| **Published models: evaluation of Astra** (Wang et al. 2026b)                   |                        |                                                                                                                                      |                                                                                                                                                                        |                                                                                                                |                                                                   |
| Hulu-Med                                                                        | 7, 32                  | 0.327 [Wang et al. 2026b, Table 17] and 0.381 [Wang et al. 2026b, Table 17] (+0.054)                                                 | micro                                                                                                                                                                  | 12 slices [Wang et al. 2026b, Section 4.2 Astra model development, ‘4.2.4 Evaluation protocol’] by our reading | version of the language model the same, each trained by the maker |
| Lingshu                                                                         | 7, 32                  | 0.076 [Wang et al. 2026b, Table 17] and 0.090 [Wang et al. 2026b, Table 17] (+0.014)                                                 | micro                                                                                                                                                                  | 12 slices                                                                                                      | each version trained by its maker                                 |
| MedGemma                                                                        | 4, 27                  | 0.020 [Wang et al. 2026b, Table 17] and 0.010 [Wang et al. 2026b, Table 17] (−0.010)                                                 | micro                                                                                                                                                                  | 12 slices                                                                                                      | each version trained by its maker                                 |
| **Published models: evaluation of Rad-VL-JEPA** (Wang et al. 2026d)             |                        |                                                                                                                                      |                                                                                                                                                                        |                                                                                                                |                                                                   |
| Hulu-Med                                                                        | 7, 32                  | 0.236 [Wang et al. 2026d, Table 2] and 0.311 [Wang et al. 2026d, Table 2] (+0.075)                                                   | macro. Judge of the attributes 0.165 and 0.252                                                                                                                         | not stated                                                                                                     | each version trained by its maker                                 |
| **Published models: evaluation of AtomiMed** (Wang et al. 2026c)                |                        |                                                                                                                                      |                                                                                                                                                                        |                                                                                                                |                                                                   |
| Hulu-Med                                                                        | 7, 32                  | 0.092 [Wang et al. 2026c, Table 1] and 0.145 [Wang et al. 2026c, Table 1] (+0.053)                                                   | named “clinical accuracy”, by our reading the F1 of the paper, over presence and attributes of findings. Average over reports not stated. Compared by a language model | not stated                                                                                                     | each version trained by its maker                                 |
| Lingshu                                                                         | 7, 32                  | 0.077 [Wang et al. 2026c, Table 1] and 0.198 [Wang et al. 2026c, Table 1] (+0.121)                                                   | the same                                                                                                                                                               | not stated                                                                                                     | each version trained by its maker                                 |

The two parts of the table point in different directions . In the upper part, the larger model is behind in every row. These rows come from four evaluations, and two of the four, CheapCT and AdaRAG-CT, come from one group, whose code stands under the same [Liang et al. 2026b, Abstract] account [Liang et al. 2026a, Abstract]. The losses of 0.005 and 0.006 are too small to show a direction. In the lower part, the larger model is ahead in all rows but the two of MedGemma. They too come from four evaluations, of largely the same models. The larger Hulu-Med led in each of the four, by 0.051 to 0.075. The largest gain, 0.121 for Lingshu, comes from AtomiMed, whose score also counts attributes of the findings. In the other three evaluations no gain exceeds 0.075. The rows must not be counted as votes, because several of them share a model, a test set, or a group of authors.

> **Calculation.** Changes of F1 with the larger model, by evaluation: CheapCT: Llama −0.013; AdaRAG-CT: without retrieval −0.050, with retrieval −0.054, CT-CHAT −0.063; Resolution Meets Reduction: Primus −0.032, Curia −0.006; RadSight: Qwen3-VL −0.005; ClinFusion: Hulu-Med +0.051, ClinFusion +0.023, Lingshu +0.023, Qwen2.5-VL +0.046, Qwen3-VL +0.032, MedGemma −0.003; Astra: Hulu-Med +0.054, Lingshu +0.014, MedGemma −0.010; Rad-VL-JEPA: Hulu-Med +0.075; AtomiMed: Hulu-Med +0.053, Lingshu +0.121; Systems for radiology: 7 pairs, 7 lower, by 0.005 to 0.063; Published models for many kinds of images: 12 pairs, 10 higher, by 0.014 to 0.121, and 2 lower

Why the two parts differ is not known. Each of the following differences could contribute. The list is ours, and the studies in the table do not separate its entries.

- **Training.** In the upper part, a finished language model was adapted to radiology, mostly with one setting for both sizes. The encoder was the same at the start, and RadSight trained it further [Liu et al. 2026a, Table 9] with each size. In the lower part, the makers trained each size on large collections of images and text. Encoder and data need not be equal within a pair. One team and one set of encoders do not settle the direction, however. The makers of ClinFusion trained both of its sizes and describe one set of added encoders [Yuan et al. 2026b, Section 4.6 Implementation Details], and the larger version was ahead by 0.023.
- **Score.** This difference is not sufficient as an explanation. In the upper part, a program looks for 18 findings in each report. The evaluations of Astra [Wang et al. 2026b, Section 4.2 Astra model development, ‘4.2.4 Evaluation protocol’] and Rad-VL-JEPA [Wang et al. 2026d, B.4 Report Generation] do the same, and there too the larger Hulu-Med is ahead. In the evaluation of ClinFusion, a language model compares the abnormalities named in the two reports [Yuan et al. 2026b, Section 4.2 Vision-Grounded Evaluation System, ‘4.2.3 RoI-Grounded Report Generation’]. The reports had been written with some context taken from the correct report [Yuan et al. 2026b, Section 4.2 Vision-Grounded Evaluation System, ‘4.2.3 RoI-Grounded Report Generation’]. Without it, the F1 of ClinFusion with 8 billion parameters was 0.047 [Yuan et al. 2026b, Table in S5 Supplementary Tables] in place of 0.216. Values from different evaluations must not be compared with each other.
- **Input.** In the upper part, the language model received the output of an encoder for CT, in five to 2,048 tokens as far as the number is given. In the lower part, the models were given slices or whole volumes. The authors of ClinFusion gave them 32 slices by default, and Hulu-Med all slices [Yuan et al. 2026b, Section 2.1 Overview, ‘2.1.2 Evaluation Settings’], and those of Astra gave 12 to all models that read single images. By our reading, this includes Hulu-Med. The number of visual tokens is not given.

More parameters were no guarantee among published models either. Hulu-Med also exists with 14 billion parameters. In the evaluation of AtomiMed this version reached 0.066 [Wang et al. 2026c, Table 1], less than the one with 7 billion. It was made from another version of the language model, Qwen3 in place of Qwen2.5 [Jiang et al. 2025, Overview of Hulu-Med, ‘Model Architecture and Training’]. In that of Astra it lay between the two others. Qwen3-VL with 235 billion reached 0.169 [Yuan et al. 2026b, Table in S5 Supplementary Tables] in the evaluation of ClinFusion, less than its version with 8 billion. This largest version is a mixture of experts [Bai et al. 2025b, Abstract], so that only a part of its parameters works on each token. In both cases more than the size differs.

Results on other data sets vary more. The authors of Astra tested the same three families on four further collections of chest CT, with changes from −0.077 to +0.218 . Both extremes come from the smallest collection, with 324 cases [Wang et al. 2026b, Table 28]. There the larger Hulu-Med gained most, and the larger Lingshu lost most. On abdominal CT, *Resolution Meets Reduction* found a gain of 0.012 with 4 instead of 2 billion parameters for one encoder and a loss of 0.009 for the other.

> **Calculation.** Changes of micro F1 on the other chest data sets of Astra: INSPECT: Hulu-Med +0.030, Lingshu +0.080, MedGemma +0.009; BIMCV: Hulu-Med −0.001, Lingshu +0.042, MedGemma +0.002; CTRG-Chest: Hulu-Med +0.218, Lingshu −0.077, MedGemma +0.012; chest CT of one hospital: Hulu-Med +0.089, Lingshu −0.001, MedGemma −0.006; Higher in 8 of 12

**To remember.** Do not count studies that rose and fell. Ask of each whether the encoder, the training, and the score were the same for both sizes, and measure the change in your own system.

### Nine encoder variants with four language models

The most complete comparison on chest CT comes from the authors of CheapCT (Liang et al. 2026b). They had set out to forecast the quality of reports from a cheap test of the encoder (see Lecture 1.3 §7). For this they trained every encoder with every language model [Liang et al. 2026b, Section 4.2 The testbed]. There were nine variants of six encoders and four language models, together 36 trained systems. All were trained and scored on CT-RATE. The scans were compressed to 216 tokens [Liang et al. 2026b, C.1 Encoders and representations], or to the few tokens for organs that some encoders deliver. The table gives the mean over the nine variants .

> **Calculation.** Means over the nine variants, F1 and GREEN: Llama 3.1, 8 billion: 0.416 and 0.310; Llama 3.3, 70 billion: 0.403 and 0.349; Gemma 3, 27 billion: 0.354 and 0.191; MedGemma, 27 billion: 0.368 and 0.182

| Language model | Parameters in billions | F1 of the findings | GREEN |
|:---------------|-----------------------:|-------------------:|------:|
| Llama 3.1      |                      8 |              0.416 | 0.310 |
| Llama 3.3      |                     70 |              0.403 | 0.349 |
| Gemma 3        |                     27 |              0.354 | 0.191 |
| MedGemma       |                     27 |              0.368 | 0.182 |

Figure 1 shows the single values.

**Figure 1.** F1 and GREEN of nine encoder variants with four language models. Each row is one variant of an encoder, ordered by its F1 with Llama 3.1 from the weakest at the top to the best at the bottom, and each sign is one trained system. The diamond is the model with 70 billion parameters. By F1, it lies to the right of the one with 8 billion in only one of nine rows. The signs move to the right from top to bottom, which is the effect of the encoder. *Try:* change to GREEN, where 70 billion parameters lead in every row. *Simplified:* one training for each sign, and rounded values. The axis does not start at 0, and the height of a sign within its row has no meaning.

**From 8 to 70 billion parameters.** The larger Llama reached a higher F1 with one of the nine variants, the same with two, and a lower one with six. All differences were small, at most 0.03. Its GREEN was higher with all nine variants, by 0.02 to 0.06. The authors read this as a sign of ability beyond the listed findings [Liang et al. 2026b, Section 5.2 Across backbones]. This is possible. It is not shown, because the study gives the GREEN for a wrong patient’s scan only with the small model. If the large one writes smoother reports, its floor may be higher as well. Even the small model gains only 0.02 on average over the scan of a wrong patient, which is less than the 0.04 between the two sizes. A third score of the study, RadGraph F1, compares the findings and places named in two reports. It does not confirm the gain: the larger model was ahead with two variants, equal with two, and behind with five.

**The models with 27 billion parameters.** Size does not explain the order of the four models. The two models with 27 billion parameters stand below the one with 8 billion. All four were trained with the same learning rates [Liang et al. 2026b, C.2 Implementation details], and one setting need not suit them all. In a later study of the same group, a search for MedGemma chose a learning rate four times lower [Liang et al. 2026d, Section 5.1 Setup]. The GREEN of both models is low as well. The reports of Gemma 3 contained phrases of conversation [Liang et al. 2026b, D.3 Downstream scores per backbone]. They were therefore written again with an instruction to give the report alone [Liang et al. 2026b, D.3 Downstream scores per backbone], and the values in the table come from these second reports. The authors suspect that the judge is not used to the style of this model [Liang et al. 2026b, D.3 Downstream scores per backbone]. For MedGemma, whose GREEN is no higher, they name no cause.

**Limits.** Each system was trained once. Each score was read at the training step with the best result on the validation set [Liang et al. 2026b, C.2 Implementation details]. The paper does not state how the F1 is averaged over the findings. The two sizes of Llama belong to different versions, 3.1 and 3.3, and the adaptation of the larger one had a smaller rank [Liang et al. 2026b, C.2 Implementation details] (see Lecture 3.2). A difference of 0.01 between two signs is therefore not evidence. That six variants were lower and only one was higher carries a little more weight, although all share the same two language models and the same test set.

**To remember.** If a judge and a count of findings disagree about a larger model, measure the judge’s floor for both sizes. Without it, better style and better content cannot be told apart.

### Encoder and language model

In CheapCT, the mean F1 of the nine variants ranges from 0.30 to 0.46, and that of the four language models from 0.35 to 0.42 . This agrees with the advice of the authors to work on the encoder first [Liang et al. 2026b, Section 6 Discussion]. The advice has a condition, however. The large difference lies between weak and good encoders. Among the five better variants, the encoders differ by 0.05 with Llama 3.1, whereas for one and the same variant the language models differ by 0.04 to 0.15 . With the two models of 27 billion parameters, the same encoders differ by 0.11. The two effects are thus about equal among good encoders. Most of the difference between the language models comes from these two models, for which the learning rate had not been searched. The two sizes of Llama never differ by more than 0.03.

> **Calculation.** Differences in F1 between encoders and between language models: Encoders, mean over the four language models: 0.30 to 0.46, a difference of 0.16; Language models, mean over the nine variants: 0.354 to 0.416, a difference of 0.06

> **Calculation.** Differences in F1 among the five better variants: Encoders, with Llama 3.1 8B: 0.44 to 0.49, a difference of 0.05; Language models, for each variant: 0.04 to 0.15, with a mean of 0.09

The study *Resolution Meets Reduction*, which Lecture 2.1 §5 describes, compared five language models with 1.7 to 4 billion parameters (Suprijadi et al. 2026). Its macro F1 values are means of three trainings. If one failed training is left out (§3), the best and the worst language model for a fixed encoder and data set differ by 0.022 to 0.053 [Suprijadi et al. 2026, Section 4.3 Impact of Large-Language Model Choice]. The best and the weakest encoder differ by 0.150 on chest CT and 0.161 on abdominal CT [Suprijadi et al. 2026, Section 5 Discussion, Limitations & Conclusion]. The larger models were not better as a rule. Phi-4-mini with 3.8 billion parameters never exceeded Qwen3-VL with 2 billion [Suprijadi et al. 2026, Section 4.3 Impact of Large-Language Model Choice].

The comparison of good encoders gives the same picture as in CheapCT. On average over the ways of compression, the two good encoders of this study differed by no more than its language models (see Lecture 2.1 §5). With the best way of compression for each, Curia was ahead of Primus on chest CT with all five language models, by 0.025 with one of them (0.473 [Suprijadi et al. 2026, Table 6] against 0.498 [Suprijadi et al. 2026, Table 6]) and by up to 0.051 with another. This is about as much as the language models differ. The language models had unequal chances, however. The learning rates were searched with Qwen3-VL-2B alone [Suprijadi et al. 2026, Section 4.3 Impact of Large-Language Model Choice], and the other models had to work with them. The authors say themselves that the other results may be too low [Suprijadi et al. 2026, Section 4.3 Impact of Large-Language Model Choice]. The encoders were fixed, the scans were cropped, and the values come from the validation sets. The step from 2 to 4 billion parameters is also a small one.

**To remember.** Replace a weak encoder first. Once the encoder is good, compare encoders and language models with the same care, because both choices then moved the F1 by about the same amount in two studies. Most of the language models there had not been tuned.

### Eight against seventy billion parameters

Two systems were trained by their own authors with 8 and with 70 billion parameters, and both were scored by the authors of AdaRAG-CT in the same way: with the support-weighted F1 of 18 findings on the validation set of CT-RATE [Liang et al. 2026a, Table 11].

| System                                | Parameters in billions | Precision | Recall |                                   F1 |
|:--------------------------------------|-----------------------:|----------:|-------:|-------------------------------------:|
| AdaRAG-CT without retrieved sentences |                      8 |     0.474 |  0.469 | 0.455 [Liang et al. 2026a, Table 11] |
|                                       |                     70 |     0.468 |  0.373 | 0.405 [Liang et al. 2026a, Table 11] |
| AdaRAG-CT with retrieved sentences    |                      8 |     0.502 |  0.520 | 0.480 [Liang et al. 2026a, Table 11] |
|                                       |                     70 |     0.483 |  0.413 | 0.426 [Liang et al. 2026a, Table 11] |
| CT-CHAT                               |                      8 |     0.331 |  0.366 | 0.224 [Liang et al. 2026a, Table 11] |
|                                       |                     70 |     0.334 |  0.131 | 0.161 [Liang et al. 2026a, Table 11] |

The F1 fell in all three pairs. A judge that rated the whole reports, Llama 3.1 with 70 billion parameters, also preferred the smaller model in all three, for example with 7.30 [Liang et al. 2026a, Table 11] against 7.10 [Liang et al. 2026a, Table 11] for AdaRAG-CT without retrieved sentences. The scale of this judge is its own, and the values cannot be set beside GREEN. The direction is the opposite of that in CheapCT. The overlap in wording by ROUGE-L was higher with the larger model in all three pairs. The columns for precision and recall show where the F1 was lost. Precision hardly changed, and recall fell by 0.10 to 0.24 . The larger models stated fewer of the findings that were present, and the findings that they stated were no more often correct. A stricter threshold alone does not explain this, because it normally raises the precision.

> **Calculation.** Change from 8 to 70 billion parameters: AdaRAG-CT: precision −0.006, recall −0.096; AdaRAG-CT with retrieved sentences: precision −0.019, recall −0.107; CT-CHAT: precision +0.003, recall −0.235

The authors conclude that both models read the same poor image information [Liang et al. 2026a, Section 5.2 Main Results]. AdaRAG-CT passes five visual tokens for a whole scan [Liang et al. 2026a, Section 4.1 Base Model]. This may explain why the larger model gained nothing. It does not explain why it lost. If the information is the same, a larger model could at least write the same report.

One explanation comes from the training. The paper says that the two models differ only in size [Liang et al. 2026a, B.2 Training, evaluation, and checkpoint selection]. They are also of two versions, Llama 3.1 and Llama 3.3 [Liang et al. 2026a, Section 4.1 Base Model]. The state to be scored was chosen for each by hand, for the best F1 on the validation set [Liang et al. 2026a, B.2 Training, evaluation, and checkpoint selection], the same set on which the table rests. In the training with retrieval, the number of steps was the same, but the larger model saw twice as many reports in each step [Liang et al. 2026a, B.3 RAG token supervision and oracle-mixed training]. Each was trained once, as far as the paper says. For CT-CHAT the version cannot be the cause, since both sizes are of Llama 3.1. The training of the larger one can.

A second study makes another part visible. SelfCue compared Llama 3.1 with 8 billion and MedGemma with 27 billion parameters on the same encoder, with 1,564 scans (Liang et al. 2026d). As written, the reports of the larger model had a lower macro F1, 0.348 against 0.395 [Liang et al. 2026d, Table 1]. The authors also asked how well the reports *rank* the patients for each finding, whatever threshold is used. By this measure the two were equal, with an AUROC of 0.740 and 0.739 . The reports of both models thus ranked the patients about equally well. We read this as a shift of the line between stating a finding and leaving it out, which might be repaired without another language model. Lecture 3.3 describes such a method.

> **Calculation.** Difference between the two language models: F1 of the reports as written: 0.395 − 0.348 = 0.047; F1 with the best threshold for each finding: 0.482 − 0.471 = 0.011; AUROC: 0.739 − 0.740 = −0.001

The reading has limits. The ranking comes from the program that extracts the findings from a report, and not from the language model itself. The larger model stated fewer findings, 2.26 for each scan, with a recall of 0.302 [Liang et al. 2026d, Table 7], against 2.37 and 0.338 [Liang et al. 2026d, Table 7], which is a small difference. When the smaller model was trained three more times on a part of the scans [Liang et al. 2026d, Section 5.4 Selection on held-out data], its mean F1 was 0.424 in place of 0.395 [Liang et al. 2026d, Table 5], with a standard deviation of only 0.008, and its GREEN fell from 0.466 to 0.431 [Liang et al. 2026d, Table 5]. The authors judge that these models perform at the level of the first one, except for GREEN [Liang et al. 2026d, Section 5.4 Selection on held-out data]. Even so, a small change in the conditions of the training can move the F1 by more than half of the gap. The two models also belong to different families. The pair says nothing about 70 billion parameters.

**CT-CHAT in two sizes.** Its authors chose the version with 70 billion parameters [Hamamci et al. 2024b, CT-CHAT: Developing a multimodal AI assistant with CT-RATE and CT-CLIP] and wrote in the discussion that the choice of the language model had little influence [Hamamci et al. 2024b, Discussion]. The published scores of word overlap agree with the second statement: 0.584 for 8 billion [Liang et al. 2026a, Table 4] and 0.581 for 70 billion in ROUGE-L. In the later test with findings, the larger one stated 13% of those that were present, and the smaller one 37%. For the constructed patient this would mean that the larger version leaves out the effusion or the calcified arteries more often. This is a statement about averages. We do not know what either version would write about a real scan of this kind.

**To remember.** In AdaRAG-CT and CT-CHAT, the reports of the larger model stated fewer findings and were no more precise. Read recall and precision, and compare the ranking of the patients, before you attribute a change to the size of the model.

### Published families

In the evaluation of ClinFusion, precision and recall rose together in all five families that gained. For Hulu-Med, precision went from 0.274 to 0.344 and recall from 0.160 to 0.214. In the evaluation of Astra, the precision of Hulu-Med was almost the same, with 0.468 and 0.469, and its recall rose from 0.252 [Wang et al. 2026b, Table 17] to 0.321 [Wang et al. 2026b, Table 17]. This is the opposite of AdaRAG-CT and CT-CHAT, where recall fell at nearly equal precision.

All these models read images. For the evaluation of ClinFusion, the request also contained text from the correct report, so that the larger versions may have used this text better and not the scan. The other three evaluations mention no such text, and the larger Hulu-Med led there as well. For this family, a better reading of the scan is therefore possible.

It does not follow that the parameters of the language model were the cause. The two versions of a family were trained separately, and the comparison does not report whether their data, encoders, and numbers of steps were the same. The scores are also low. The best of them, 0.381, still means that most findings were missed: of those present, the reports stated about a third.

**To remember.** A gain between two published versions holds for the test in which it was found. It does not tell you that your own system would gain from more parameters.

### Work on text, and very small models

Three further studies found the larger model ahead, and one a very small model.

- **MedScribe** gives its language model no visual tokens. Other programs examine the scan, and the language model writes a report from their findings in words and from similar reports. With Llama 3.3 of 70 billion instead of Llama 3.1 of 8 billion parameters, the macro F1 rose from 0.323 to 0.353 [Orlando et al. 2026, S7 Sensitivity to the LLM backbone], with gains in precision and in recall. The scores of word overlap did not change. A report took 48 instead of 18 seconds [Orlando et al. 2026, S7 Sensitivity to the LLM backbone]. In 16 bits, 70 billion parameters do not fit into the 80 GB that this processor usually has. The weights must have been rounded or kept elsewhere in part, and the paper does not say how.
- **Reg2RG** compared LLaMA 2 with 7 billion parameters with GPT-2 [Chen et al. 2024g, IV-D Ablation Study, ‘IV-D 4 LLM as the Language Decoder’], a much older and smaller model. The F1 rose from 0.229 [Chen et al. 2024g, Table in IV-D Ablation Study, ‘IV-D 4 LLM as the Language Decoder’] to 0.253 [Chen et al. 2024g, Table in IV-D Ablation Study, ‘IV-D 4 LLM as the Language Decoder’], and the overlap in wording rose strongly.
- **Hulu-Med** grew from 7 to 32 billion parameters and gained most in tasks that require reasoning over medical text [Jiang et al. 2025, Evaluation on Medical Text-Only Benchmarks]. For reports on chest radiographs, its authors found that the larger size guaranteed no gain [Jiang et al. 2025, Evaluation on 2D Medical Vision–Language Understanding].

In MedScribe, and in the texts of Hulu-Med, the language model receives its information in words, or already has it. There a larger model has something to work with. For Reg2RG, the authors explain that GPT-2 has difficulty in relating a sentence to the features of its region [Chen et al. 2024g, IV-D Ablation Study, ‘IV-D 4 LLM as the Language Decoder’].

The opposite also occurs. U-VLM uses a language model of 0.1 billion parameters that was trained from the start on reports. With the same fixed encoder, it reached a macro F1 of 0.415 [Shi et al. 2026, Table 5], and Qwen3 with 4 billion parameters only 0.167 [Shi et al. 2026, Table 5] with LoRA and 0.156 [Shi et al. 2026, Table 5] with full training. With another version of the encoder, the larger model reached 0.268 [Shi et al. 2026, Table 5] and 0.275 [Shi et al. 2026, Table 5], and the small one 0.409 [Shi et al. 2026, Table 5]. On abdominal CT the two were much closer, with 0.525 to 0.596 for the larger and 0.560 and 0.620 for the small model. A difference as large as on chest CT points to a problem in the training of the larger model. The paper does not say whether its settings were searched. The result shows that a tiny model can write such reports, and not that 4 billion parameters are too many.

**To remember.** A larger language model is most promising where it has to combine facts that are given in words. Fluent reports in the style of a data set need surprisingly few parameters.

### Reasons why size may not help

Three reasons may explain why the F1 did not rise in CheapCT, AdaRAG-CT, and CT-CHAT. The explanation is ours, and none of the held studies has separated them.

1.  **The information is missing.** A finding that the encoder or the projector has lost cannot be written on the evidence of the scan. This limits every language model in the same way, and it would explain why the differences are smallest with the weakest encoders.
2.  **The score does not ask for what the larger model adds.** Eighteen findings, stated or not, can be expressed in short standard sentences. A better explanation or a more careful comparison with an earlier report earns no F1.
3.  **The adaptation is not equally good.** The number of reports stays the same, and the settings are often those of another model. A larger model may need different ones, and searching for them costs more, so that it is often omitted.

The order of these reasons gives an order for the search when a system disappoints. A test of the visual tokens without a language model can show that the finding is still there (see Lecture 1.3 §7). If it fails, the test may be too weak, for example because it reads only the mean of all tokens. If the finding is still there, the threshold and the training come next. The size comes last.

**To remember.** Before you train a larger model, find out whether the missing findings are absent from the visual tokens or only absent from the report.

Further comparisons of size

| Study                                                                     | What was compared                                               | Result                                                                                                                     | Conditions                                                                                                                                          |
|:--------------------------------------------------------------------------|:----------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------|
| AMOS-MM study (Baharoon et al. 2025)                                      | six models from 2 to 14 billion parameters, not trained further | GREEN 0.341 to 0.370, and 0.370 for the largest [Baharoon et al. 2025, t1]                                                 | 400 cases of the validation set, used as a test [Baharoon et al. 2025, ¶21], chest findings in 30.3% [Baharoon et al. 2025, ¶21], one training each |
| OmniCT (Lin et al. 2026a)                                                 | two versions with 3 and 7 billion                               | mean of its tasks 0.635 and 0.662 [Lin et al. 2026a, Section 4.1 Main Experiments]                                         | questions and descriptions on three data sets                                                                                                       |
| RadSight (Liu et al. 2026a)                                               | 4 and 8 billion                                                 | 44.3% [Liu et al. 2026a, Table 3] and 44.1% [Liu et al. 2026a, Table 3] right answers on spatial questions                 | several body regions                                                                                                                                |
| ClinFusion, tested by the authors of NV-Reason-CT (Myronenko et al. 2026) | ClinFusion with 8 and 32 billion                                | macro F1 of answers 0.442 and 0.374 [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’] | 18 questions on each of 3,002 scans, authors of a competing model                                                                                   |

For ClinFusion the protocol decides. In the reports scored by its own authors the larger version leads, and with these questions the smaller one. The authors of the second test add that another wording of the questions may give other results [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’].

In the AMOS-MM study the largest model led by 0.004 over one of 4 billion parameters. Its authors conclude that a slightly larger model does not help significantly [Baharoon et al. 2025, ¶27]. They did not calculate a test of significance, and most cases show no chest findings. For the chest it is weak evidence.

**To remember.** Compare two sizes only within one protocol. The same two versions of ClinFusion change places when the test changes.

#### A test that would decide (research level)

We found no study that keeps the encoder fixed and tests size with a dense image. CheapCT and AdaRAG-CT used 216 tokens or fewer, CT-CHAT 256, and the study with up to 2,048 tokens stopped at 4 billion parameters. RadSight does not state its number of tokens. NV-Reason-CT passes 13,824 tokens and exists in one size only. Hulu-Med read all slices, and its larger version gained 0.051. Qwen2.5-VL gained almost as much, 0.046, with 32 slices by default. In the evaluation of Astra, by our reading with 12 slices, Hulu-Med gained 0.054. The published families thus do not show that size pays when more of the scan arrives. Their versions were also trained separately, and the number of tokens is not given.

A test that decides would need five properties.

- One family and one version of language model in three sizes, for example 4, 8, and 30 billion parameters.
- One good encoder, with few and with all visual tokens. If information is the limit, the gain from size should be larger with all tokens.
- A search of the learning rate for each size, with the same number of attempts.
- At least three trainings for each combination, and a test set that was not used for any choice.
- Precision, recall, and the ranking of the patients for each finding, and a judge with its floor measured for every size.

Such a test has at least 18 trained systems for a single encoder, three sizes with two numbers of tokens and three trainings each. The search of the learning rates comes in addition, and the largest models are the most expensive. This is probably why it is missing.

**To remember.** A result on size counts only for the number of visual tokens with which it was obtained.

## 3. Starting point

**In short.** A language model that has already learned to read photographs was ahead of its sibling for text in every setting of one study. The lead was small on chest CT, and the settings of the training had been tuned for the winner. Earlier training on medicine brought little in the comparisons at equal size. A model that is exchanged without a new search for the learning rate can fail completely.

### Images before CT

Suppose that a language model has learned to answer questions on photographs. Its encoder is then removed, and one for CT is attached. It is not obvious that the old training still helps. The study *Resolution Meets Reduction* contains a pair that tests this (Suprijadi et al. 2026). Qwen3 with 1.7 billion parameters has read only text. The language part of Qwen3-VL-2B has the same structure and size [Suprijadi et al. 2026, Section 4.3 Impact of Large-Language Model Choice] and was trained on images as well.

The model with images was better in all four settings, by 0.006 to 0.008 on chest CT and by 0.025 to 0.041 on abdominal CT [Suprijadi et al. 2026, Section 4.3 Impact of Large-Language Model Choice]. The authors conclude that the training on images improves the ability to use visual vectors [Suprijadi et al. 2026, Section 4.3 Impact of Large-Language Model Choice], even if these come from another encoder.

Three reservations apply. The differences on chest CT are about as large as the variation between trainings. The learning rates had been searched for the winner, Qwen3-VL-2B, so that the test was tuned in its favour. Finally, it is not known whether the images made the difference or the additional training as such. The paper does not describe how the two models came about.

**To remember.** Prefer a language model that has already read images, if two are otherwise equal. The advantage on chest CT is unproven, and we found no disadvantage in the one study that compared such a pair.

### Medicine before CT

MedGemma is Gemma 3 with further training on medical texts and images. The comparison of nine encoder variants in §2 contains both with 27 billion parameters. The F1 was equal for three variants and higher with MedGemma for six, by 0.013 on average . GREEN was no better. In the AMOS-MM study, a Phi-3 that had already been trained on CT reached a GREEN of 0.365 [Baharoon et al. 2025, t1], against 0.366 without this training.

> **Calculation.** Effect of the medical start at equal size: Differences in F1 for the nine variants: 0.00, 0.01, 0.01, 0.00, 0.01, 0.03, 0.00, 0.01, 0.05; Higher for 6, equal for 3. Mean 0.013

Medical training can also have a price. For MedGemma 1.5 with 4 billion parameters, the authors report a loss in general knowledge [Sellergren et al. 2026, Appendix A CT-RATE Evaluation] compared with the model from which it was made. They consider this acceptable for its purpose.

A likely reason for the small effect on reports, in our view, is that all these models are trained further on tens of thousands of CT reports. The style and the usual terms are learned there in any case. Where no such training follows, medical knowledge may matter more. CLarGen uses its language model without further training [Maye-Lasserre et al. 2026, Section 4 Experiments, ‘Models and Hyperparameters’] on predicted findings and similar reports. There, in the authors’ own test on CT-RATE, MedGemma with 27 billion parameters reached a macro F1 [Maye-Lasserre et al. 2026, Section 4 Experiments, ‘Evaluation Metrics’] of 0.486 [Maye-Lasserre et al. 2026, Table 5] and Llama 3.1 with 8 billion 0.472 [Maye-Lasserre et al. 2026, Table 5]. The two differ in size as well as in medicine, so that the cause remains open.

**To remember.** Earlier medical training is a weak argument for a model that you will train further on many CT reports. It may be a stronger one if you use the model as it is.

### The learning rate after an exchange

One of the trainings in *Resolution Meets Reduction* failed. With settings that had been searched for another language model, Gemma 3 with 4 billion parameters, attached to the encoder Primus, fell to an F1 of 0.205 [Suprijadi et al. 2026, Section 4.3 Impact of Large-Language Model Choice] on abdominal CT, while the other four language models reached 0.442 to 0.495 (see Lecture 3.2 §5). The authors attribute the failure to the settings taken over from another model, and they demand a new search whenever the language model is exchanged [Suprijadi et al. 2026, Section 5 Discussion, Limitations & Conclusion].

This changes how a table of language models should be read. If one model was tuned and the others were not, the table measures partly how well the settings of the first suit the others. The tuned model is favoured, and models from its own family are too, since they resemble it.

A reader can check for this fault with three questions. For which model were the settings searched? Did every other model receive a search of the same extent? Is the winner the model with which the group had worked before? If the last answer is yes and the second is no, the order in the table is uncertain, while the values remain valid as what these settings achieve.

**To remember.** A comparison under settings that were tuned for one model favours this model. Ask for which one the learning rate was searched.

#### Differences and their errors (research level)

The four differences between Qwen3-VL-2B and Qwen3-1.7B can be set against the variation of the trainings. With three trainings for each model, the standard error of a difference follows from the two standard deviations . The ratio of difference and standard error lies between 0.9 and 1.9. With so few trainings, a ratio of about 3 would be needed for one setting alone to be convincing.

> **Calculation.** Differences and their standard errors: chest, Primus: 0.008, standard error √((0.002² + 0.007²) ÷ 3) = 0.004; chest, Curia: 0.006, standard error √((0.005² + 0.010²) ÷ 3) = 0.006; abdomen, Primus: 0.041, standard error √((0.041² + 0.018²) ÷ 3) = 0.026; abdomen, Curia: 0.025, standard error √((0.019² + 0.017²) ÷ 3) = 0.015

The four settings agree in direction. If the two models were equal, all four would point the same way in one of eight cases, by chance alone. They are not four independent tests either, because each data set was used twice. The result is therefore an indication. A study with a search for both models and with more trainings could decide the question at small expense, since both models are small.

**To remember.** Divide a difference by its standard error before you rely on it. With three trainings for each model, a ratio below about 3 is an indication only.

## 4. Attention and entry of the image

**In short.** In most systems the visual tokens stand in the sequence before the question, like words. How much of them a word of the report can read directly depends on the layout of attention. In some models every layer sees the whole scan. In Gemma 3, five of six layers see only the last 1,024 tokens, which are at most four slices of MedGemma 1.5. In Qwen3.5, three of four layers keep only a summary of fixed size. We found no study that measured the effect of these layouts on reports of CT.

### Ways into the language model

The image can enter the language model in three ways.

**As a part of the sequence.** The visual tokens are placed before or between the tokens of the text. LLaVA made this design common. It turns the features of the image into vectors of the same length as those of words [Liu et al. 2023a, Section 4.1 Architecture], and the language model reads them in all its layers. Of the systems in the table of §1 that read an image, all but U-VLM pass their visual tokens in this way. Each visual token takes a place in the sequence, with the cost that Lecture 2.4 describes, and it receives a position (see Lecture 2.2).

**Through layers of their own.** Flamingo keeps the image out of the sequence. Between the finished layers of the language model, new layers are inserted [Alayrac et al. 2022, Section 2.2 Conditioning frozen language models on visual representations] in which the words read from a small, fixed number of visual tokens. This is called cross-attention. Each new layer has a gate that is closed at the start of the training [Alayrac et al. 2022, Section 2.2 Conditioning frozen language models on visual representations]. At first the model behaves exactly as it did without images, and it opens the gate as far as the images help (Alayrac et al. 2022). The sequence stays short. The visual tokens have no position in it, so that their place in the body must be written into their content.

**At several depths.** An encoder has many layers too. The early ones keep fine detail, and the late ones contain more meaning. A plain projector passes on only the last. DeepStack divides the visual tokens among several layers of the language model [Meng et al. 2024, Abstract] instead of giving all of them to the first. Qwen3-VL has adopted a variant. It takes features from three depths of the encoder and adds them to the visual tokens in the first three layers of the language model [Bai et al. 2025b, Section 2.2 DeepStack]. The sequence does not become longer.

For chest CT, we found one test of the last way against entry at the first layer. U-VLM passes features from every stage of its encoder to selected layers of its language model [Shi et al. 2026, Section 2.2 Multi-Layer Visual Injection]. Compared with entry at the first layer alone, the overlap in wording rose from 0.303 to 0.349 [Shi et al. 2026, Section 3.2 Results], and the F1 of the findings stayed at 0.415 and 0.414 [Shi et al. 2026, Section 3.2 Results]. The wording came closer to that of the radiologists, and the listed findings did not become more accurate. This was one training each with a very small language model.

**To remember.** The entry of the image is a part of the language model that you choose. With Qwen3-VL, a new encoder has to deliver features for three layers, or this ability remains unused.

### Layouts of attention

In the plain layout, every layer compares each token with all earlier ones. A word of the report can then read any slice in any layer. Llama 3.1 and Qwen3 work in this way. The cost is memory, since the keys and values of all tokens are kept in every layer (see Lecture 2.4 §1).

Two other layouts save this memory.

- **A window.** With sliding-window attention, a layer sees only the most recent tokens. Gemma 3 has a window of 1,024 tokens in five of six layers [Team et al. 2025, Section 1 Introduction], beginning with the first [Team et al. 2025, Section 2 Model Architecture]. These layers are called *local*. Every sixth layer is *global* and sees everything (Team et al. 2025).
- **A state of fixed size.** With linear attention, a layer keeps no single tokens. It adds each token to a table of numbers whose size never changes, and reads from this table. In Qwen3.5-4B, three layers of this kind are followed by one with full attention [Qwen/Qwen3.5-4B, Model Overview]. Of its 32 layers, 8 can read a single visual token directly.

**To remember.** Ask of every language model how many of its layers can read any slice directly: all in Llama 3.1, one in six in Gemma 3, and one in four in Qwen3.5.

### Slices within one window

MedGemma 1.5 is made from Gemma 3 with 4 billion parameters and has the same architecture [Sellergren et al. 2026, Section 2 Methods]. It reads a CT as a series of axial slices, at most 85 of them with 21,760 visual tokens [Sellergren et al. 2026, Section 2.3 Preprocessing, ‘2.3.1 Preprocessing of Volumetric Images’]. Each slice thus has 256 tokens .

> **Calculation.** Visual tokens for each slice: 21,760 ÷ 85 = 256

A window of 1,024 tokens contains four such slices . This holds for the last token of a slice. The first word of the answer comes later. The window of a local layer contains this token, the question, and what is left of the scan, which is at most three whole slices and a part of a fourth. The prompt also contains the number of each slice as text [Sellergren et al. 2026, Section 3.2 New Multi-Modal Evaluations, ‘3.2.1 Condition Classification from 3D CT and M…], which takes a few more places. Four is therefore an upper limit, and in practice even the last token of the scan sees three whole slices and most of a fourth. The other 81 slices are invisible to this layer.

> **Calculation.** Slices within one window: 1,024 ÷ 256 = 4; The last token of the last slice sees 4 whole slices; A token after the scan sees 3 whole slices and a part of a fourth, because it and the text before it take places in the window

Layers follow each other, and information can travel. In the first layer, a token near the end reads a token 1,023 places earlier. In the second layer, it can read the token that has just read this one. After five local layers, information may have come from up to five windows away [Jiang et al. 2023b, Section 2 Architectural details], which is 19 whole slices and nearly all of a 20th . It has then been passed on from token to token, and each step keeps only what the training has made worth keeping. The sixth layer is global and reads all 85 slices directly. From there on, a token may contain something from every slice before it.

> **Calculation.** Reach through five local layers: Each layer: 1,024 − 1 = 1,023 places back. Five layers: 5,115; From the last visual token: (5,115 + 1) ÷ 256 = 19.98, 19 whole slices and nearly all of a 20th

**Figure 2.** Most layers of Gemma 3 read only the end of the scan directly. Each row is a layer, with the first at the bottom, and each column is a slice of MedGemma 1.5. Coloured cells are read directly by the last token of the scan. Pale cells reach it only through the layers below. *Try:* change to the constructed scan, where less than two layers of the token grid fit into the window, or place a question after the scan. *Simplified:* only the first 12 layers are drawn, and the numbers of the slices in the prompt are left out. The pale cells show the greatest possible reach and not what the model really uses.

A report often has to connect distant slices. An enlarged lymph node (a possible sign of infection or cancer) at the top of the chest and a nodule at the base belong to one sentence of the impression. For a model with this layout, the two can meet directly only in one layer of six. In the other five they meet through what earlier layers have written into nearer tokens. Whether this harms the report cannot be calculated. It has to be tested.

**To remember.** Divide the window by the tokens for each slice. For MedGemma 1.5 this gives at most four slices, so that a sentence about the whole chest depends on the global layers.

### The window and the constructed scan

**The nodule outside the window.** Suppose that a language model with the layout of Gemma 3 reads the constructed scan with all 13,824 visual tokens, followed by a question of 44 tokens. One layer of the token grid has 576 tokens and a thickness of 16 mm. The window of the last token of the question contains 980 visual tokens, which are 1.7 layers or 27 mm of the chest . These are the uppermost ones, because the numbering begins at the feet (see Lecture 2.2 §1).

> **Calculation.** Layers of the token grid within the window: 1,024 − 44 tokens of the question = 980 visual tokens; 980 ÷ 576 = 1.7 layers of the grid, × 16 mm = 27 mm

The nodule’s token has the number 4,950. It lies 8,917 places before the end of the question . No local layer reads it from there, and even five local layers in a row do not reach it. It is read directly only in the global layers. The other layers can learn of it only from tokens into which earlier layers have written something about it.

> **Calculation.** Distance from the end of the question to the nodule: Visual tokens after the nodule’s token: 13,824 − 1 − 4,950 = 8,873; With the 44 tokens of the question: 8,917 places; Five local layers reach 5,115 places

**After compression the difference disappears.** With 216 tokens, or with the 256 of CT-CHAT, scan and question fit into one window . Every layer then sees everything that the projector has left over, until question and written text together exceed the rest of the window. With 256 visual tokens and this question, this happens after 724 written tokens.

> **Calculation.** The compressed scan and the question: 216 + 44 = 260 tokens, less than 1,024; 256 + 44 = 300 tokens, less than 1,024

This shows a connection between two decisions that are usually made apart. A strong compression loses detail, and it brings the whole scan within reach of every layer. A long sequence keeps the detail and leaves most of it to a few layers. NV-Reason-CT has chosen the second way, with 13,824 tokens and a language model in which eight layers read them directly.

**To remember.** With a few hundred visual tokens and a short text, a window of 1,024 tokens hardly matters. Layers with a fixed state still keep only a summary. With thousands of visual tokens, the layout decides how many layers can read a small finding.

### What has been measured

The makers of Gemma 3 tested their layout on text. The model predicted the next word almost equally well [Team et al. 2025, Section 5.2 Local:Global attention layers] whether half of the layers or only a small part of them were global, and a much smaller window did little harm [Team et al. 2025, Section 5.2 Local:Global attention layers]. Both tests used models that read text alone, and those of the second had 2 billion parameters and at most three local layers for each global one. Text is favourable to such a layout. Most words depend on the sentence in which they stand. In a scan, a token in the lower lobe is related to its neighbour in the next slice, which is hundreds of tokens away.

For layers with a fixed state, a weakness is known from text. They are behind full attention when a detail has to be found again in a long input [Yang et al. 2024, Section 1 Introduction]. A small nodule in 13,824 tokens is a detail of this kind. This was said of earlier layers of the kind. The version with gates that Qwen3.5 uses was better than two of them in this task as well [Yang et al. 2024, Section 1 Introduction]. The layers with full attention between them can make up for the rest of the weakness. How well they do so for visual tokens has not been measured in the held papers.

We searched the held papers for a comparison of layouts in a language model that reports on CT, and found none. In *Resolution Meets Reduction*, Gemma 3 with windows and Qwen3-VL without them stand side by side. They differ in family, training, and positions as well, and the scans had been compressed. A poor result of MedGemma 1.5 on CT cannot be blamed on its windows either, because it reads slices one by one and at most 85 of them. The calculation of this section shows what a layer can see. It does not show what is lost.

**To remember.** The effect of windows and fixed states on CT reports is unknown. Test it with findings that lie far apart, and not with the mean F1 alone.

#### Capacity of a fixed state (research level)

In a layer with linear attention, each token adds the product of its value and its key to a matrix. A query is multiplied with this matrix and receives a mixture of all stored values. If the keys are perpendicular to each other, each value is returned exactly. The number of perpendicular keys cannot be larger than their length [Yang et al. 2024, Section 1 Introduction]. Beyond this number, the stored pairs disturb each other.

In Qwen3.5-4B, the keys of these layers have 128 numbers for each head [Qwen/Qwen3.5-4B, Model Overview]. A CT has 13,824 visual tokens. A head can thus keep only a small part of them apart, and it must overwrite or merge the rest. The rule for the update is learned. It removes an old value when a similar key arrives and can fade out what is no longer needed. For the large areas of normal tissue in a scan, merging is no loss. For a token that differs from its surroundings, everything depends on whether the rule keeps it. This is an expectation from the structure, and we know of no measurement with visual tokens.

**To remember.** A layer with a fixed state is a learned compression inside the language model. It should be tested like a projector, by the size of the findings that survive.

## 5. Written reasoning

**In short.** Some language models write intermediate steps before they answer. In one study on chest radiographs, such models were not better at reports than those that answer directly, and mostly a little worse. For CT we found two comparisons. In one, on questions about images, reasoning in words lowered the share of right answers to closed questions by 3 points and hardly changed the open answers. In the other, a model that rewrote reports from text had a higher F1 with a request for reasoning, but the intervals overlap. The written steps take time, and they are no record of how the answer came about.

### A choice of the model and of its mode

Many recent language models can write a chain of thought before the answer. In tests with calculations and logic this helps considerably. Whoever chooses a language model for CT therefore has to decide whether to take a version that does so. How such behaviour is trained is the subject of Lecture 4.2. Here we ask only whether it is worth choosing.

The mode can be hidden in the settings. Qwen3 can be switched by a sign in the request [Yang et al. 2025, Section 4.3 Thinking Mode Fusion, ‘Chat Template Design’]. Qwen3.5 reasons unless it is told otherwise [Qwen/Qwen3.5-4B, Quickstart], and the signs of Qwen3 no longer work officially [Qwen/Qwen3.5-4B, Configured by environment variables, ‘Instruct (or Non-Thinking) Mode’]. It has to be switched off in the settings of the program (Qwen/Qwen3.5-4B). Two groups that use the same model may thus test different things without noticing it.

**Time for the reasoning.** For the constructed scan, Llama 3.1 8B needs about 0.62 seconds before the first word and 10 milliseconds for each token (see Lecture 2.4 §3). A report of 300 tokens takes 3.6 seconds. If the model first writes 500 tokens of reasoning, it takes 8.6 seconds . Both lengths are assumed. For one report this is of little importance. For questions that are answered with one word, the reasoning becomes almost the whole cost.

> **Calculation.** Time of a report with written reasoning: Without: 0.62 s + 300 × 10 ms = 3.6 s; With 500 tokens of reasoning: 0.62 s + 800 × 10 ms = 8.6 s; 2.4 times as long

**To remember.** State the mode in every test and every publication: with or without reasoning, and with which limit of length.

### Chest radiographs

The most careful comparison concerns chest radiographs and not CT. RadVLM-GRPO compared pairs of models, one that reasons and one that answers directly, all with 8 billion parameters (Gundersen et al. 2025). The first pair was used as published, and the other two were trained by the authors. The table gives the GREEN of their reports.

| Model                                                     |                                                                                                      Direct answer |                                                                                                     With reasoning |
|:----------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------:|-------------------------------------------------------------------------------------------------------------------:|
| Qwen3-VL as published                                     | 0.219 [Gundersen et al. 2025, Section 4.4 Results, ‘4.4.1 GRPO Consistently improves RadVLM and Qwen3-VL Perfor…’] | 0.185 [Gundersen et al. 2025, Section 4.4 Results, ‘4.4.1 GRPO Consistently improves RadVLM and Qwen3-VL Perfor…’] |
| Qwen3-VL after training by rewards                        | 0.258 [Gundersen et al. 2025, Section 4.4 Results, ‘4.4.1 GRPO Consistently improves RadVLM and Qwen3-VL Perfor…’] | 0.247 [Gundersen et al. 2025, Section 4.4 Results, ‘4.4.1 GRPO Consistently improves RadVLM and Qwen3-VL Perfor…’] |
| RadVLM, trained on radiographs, after training by rewards | 0.327 [Gundersen et al. 2025, Section 4.4 Results, ‘4.4.1 GRPO Consistently improves RadVLM and Qwen3-VL Perfor…’] | 0.329 [Gundersen et al. 2025, Section 4.4 Results, ‘4.4.1 GRPO Consistently improves RadVLM and Qwen3-VL Perfor…’] |

Reasoning lost by 0.034 and 0.011 in the general model, and the two were equal in the specialised one. Other scores vary: before the training by rewards, the version with reasoning was slightly ahead in the overlap of wording. When the models had to mark a place in the image, direct answers were ahead in the general model [Gundersen et al. 2025, Section 4.4 Results, ‘4.4.1 GRPO Consistently improves RadVLM and Qwen3-VL Perfor…’], and reasoning gave no advantage in the specialised one [Gundersen et al. 2025, Section 4.4 Results, ‘4.4.1 GRPO Consistently improves RadVLM and Qwen3-VL Perfor…’]. Intervals are not given. The authors conclude that direct answers were as good or better and cheaper [Gundersen et al. 2025, Section 5 Conclusion, Discussion, Future Work].

An objection suggests itself. The examples of reasoning for RadVLM had been written by a larger model that was shown the correct report [Gundersen et al. 2025, Section 5 Conclusion, Discussion, Future Work]. A reasoning that is made to fit a known answer may teach nothing useful. The authors tested this. They also had reasoning written without the correct report and kept the examples whose answers turned out well. The models trained in this way again did worse than those without reasoning [Gundersen et al. 2025, Section 5 Conclusion, Discussion, Future Work], and they reached lower rewards [Gundersen et al. 2025, J.1 Report Generation] than the model whose examples had been written with the correct report in view. They call these results preliminary [Gundersen et al. 2025, Appendix J Distilling Cold-Start from Qwen3-VL-32B-Thinking]. The knowledge of the answer is therefore not a sufficient explanation for the poor result.

Among the possible causes that the authors name, one is of special interest for CT: no image enters during the reasoning [Gundersen et al. 2025, Section 5 Conclusion, Discussion, Future Work]. The written steps can combine what has been read. They cannot look at the scan more closely than the visual tokens allow.

**To remember.** In one study on chest radiographs, reasoning did not improve the reports, whether its examples were written with or without the correct report. For CT this is an indication and no proof.

### Evidence on CT

We searched the held papers for a CT system tested with and without reasoning, and found two. The first concerns questions on chest CT. The authors of ACTOR gave one model the images that matter for a question and let it answer directly or after reasoning in words (Qian et al. 2026 (ACTOR)). Of the closed questions, 4,214 in the whole test [Qian et al. 2026 (ACTOR), Section 5.1 Setup], it answered 44.7% directly [Qian et al. 2026 (ACTOR), Section 5.4 Ablation Study] and 41.5% with reasoning [Qian et al. 2026 (ACTOR), Section 5.4 Ablation Study]. The score of open answers hardly differed, with 17.7 and 18.2 of 100. When the same model could call tools that change the view or measure, it reached 68.6% and 41.0. Most of the gain in closed questions came from measurements, with 97.3% against 35.1% [Qian et al. 2026 (ACTOR), Section 5.4 Ablation Study]. The authors conclude that, for the open answers, the access to tools was the main cause of the gain, and not the form of the reasoning alone [Qian et al. 2026 (ACTOR), Section 5.4 Ablation Study]. They add that the gains are not explained by the tools alone [Qian et al. 2026 (ACTOR), Section 5.4 Ablation Study], since other models with the same tools stayed far behind. The model had been trained to use the tools, which may put both ways without them at a disadvantage.

The second comparison is of another kind. MonteRET lets a language model rewrite a first report with the help of similar ones (Lin et al. 2026b). If the request asked for intermediate steps, the F1 of the findings was 0.587 [Lin et al. 2026b, Table in Supplementary Materials]. Without this sentence it was 0.533 [Lin et al. 2026b, Table in Supplementary Materials]. The two intervals overlap, and the test had 100 scans [Lin et al. 2026b, Section 2.7 Ablation study, ‘2.7.3 Impact of prompt engineering on report refinement’]. Here the model works on texts, which is the case in which larger models helped as well (§2).

A study on questions about single medical images, among them CT slices, found that a model trained without reasoning transferred better to other kinds of images [Lai et al. 2025, IV-D Analysis of No-Think]. NV-Reason-CT was trained to reason before its reports, and its authors demand separate tests of this part [Myronenko et al. 2026, Section 6 Limitations]. Until they exist, one cannot say what the reasoning contributes to its results.

**To remember.** Ask what the reasoning works on. In the held tests on CT, it may have helped a model that rewrote texts, and one that read images answered closed questions somewhat worse with it.

### Reasoning and computation

A written chain has a second use. A radiologist can check it more easily than a bare statement. In a small study with NV-Reason-CT, two radiologists read 10 cases [Myronenko et al. 2026, Section 5.5 Subjective Evaluation with Expert Radiologists, ‘Participants and Materials’], five of the chest and five of the abdomen. On a scale from 1 to 5, they gave 4.75 [Myronenko et al. 2026, Section 5.5 Subjective Evaluation with Expert Radiologists, ‘Accuracy and Reasoning Quali…] for correct statements and 2.60 [Myronenko et al. 2026, Section 5.5 Subjective Evaluation with Expert Radiologists, ‘Accuracy and Reasoning Quali…] for the help in finding something that they had missed. The radiologists explained the low rating by having missed nothing in their own careful reading [Myronenko et al. 2026, Section 5.5 Subjective Evaluation with Expert Radiologists, ‘Accuracy and Reasoning Quali…]. The study therefore does not show whether the help would matter in daily work.

This does not make the chain a record of the calculation. The words of the chain are predicted like those of the report. A model can reach its answer by another way and then write a chain that fits. For text this has been shown. If the examples in a request were arranged so that the first option was always right, models followed the arrangement, and their explanations did not mention it [Turpin et al. 2023, Abstract]. The authors of NV-Reason-CT say the same of their own model. Its reasoning is an explanation for review and is not assumed to show the internal calculation [Myronenko et al. 2026, Section 3.1 Overview]. Lecture 4.2 describes how to test whether a chain has any influence on the answer.

**To remember.** Read written reasoning as a text that can be checked against the scan. It does not tell you why the model gave its answer.

## 6. Medical words

**In short.** A tokeniser made from general text cuts rare medical words into several pieces. For a report on CT this means more steps of writing and hardly a longer sequence if all visual tokens are kept, because the scan then has far more tokens than the report. Own vocabularies for radiology helped small models that were trained from the start. For a finished language model, the exchange of the tokeniser needs far more text than all reports of CT-RATE.

### Pieces of words

The vocabulary of a tokeniser is learned from a collection of text. Frequent words become a single piece, and rare ones are cut. The tokeniser of GPT-2, which was made from general text, cuts “bronchovasculature” into seven pieces [Warr et al. 2025, Table 4] and “consolidation” into three [Warr et al. 2025, Table 4]. A tokeniser made from radiology reports keeps both whole [Warr et al. 2025, Table 4]. The number of pieces for each word is called fertility. The authors give an average of 2.7 for the general tokeniser [Warr et al. 2025, Section 3.2 Results]. They do not say whether frequent words such as “the” were counted as often as they occur. If each word was counted once, the value for a running report is lower.

We found no such count for the language models of §1. Their vocabularies have 128,000 to 262,000 entries, against 50,000 for GPT-2, so that they probably cut fewer words. It can be found out in minutes with the tokeniser and a few hundred reports.

How a vocabulary is learned

Byte-pair encoding starts with single characters. It counts all pairs of neighbouring pieces [Sennrich et al. 2015, Section 3.2 Byte Pair Encoding (BPE)] in a collection of text and joins the most frequent pair into a new piece. This step is repeated until the vocabulary has the desired size. In a collection of radiology reports, “e” and “f” and “f” would soon be joined, because “effusion” is frequent there. In general text other pairs come first. The finished tokeniser applies the same joins to every new text. A word that was never seen is not lost. It remains in smaller pieces.

**To remember.** A tokeniser never fails on a rare word. It only needs more tokens for it.

**To remember.** The number of pieces depends on the text from which the tokeniser was made. Count it on your own reports before you worry about it.

### The cost in a system for CT

A findings section of CT-RATE has 196 words on average [Warr et al. 2025, Table 1], if we read the unit correctly, which the table does not name. With 2.7 tokens for each word this gives 529 tokens. In a sequence with the 13,824 visual tokens of the constructed scan, the report would be only 3.7%. The longer text matters for the time of writing. Compared with one token for each word, 333 further tokens need 3.3 seconds at 10 milliseconds each . This is an upper estimate, since 2.7 is probably too high for running text and for a newer tokeniser.

> **Calculation.** Tokens of one findings section with 2.7 tokens for each word: 196 × 2.7 = 529; Share of the sequence: 529 ÷ (13,824 + 529) = 3.7%; Additional tokens against one for each word: 333, × 10 ms = 3.3 s

Another tokeniser, made for texts on chest radiographs, needed 243 tokens for the same section [Wald et al. 2025b, Appendix 0.B Extended methods and ablations, ‘Report length’], about 1.2 for each word.

**To remember.** On a large GPU, rare words lengthen the writing of a report by a few seconds at most. They do not make the input of a CT system noticeably longer.

### A vocabulary for radiology

A word in pieces might also be harder to understand. One study tested this with small language models that turn the findings of a report into its conclusion (Warr et al. 2025). Trained from the start on CT-RATE, the model with a radiology tokeniser reached a macro F1 of 0.477 [Warr et al. 2025, Table 2], and the one with the general tokeniser 0.402 [Warr et al. 2025, Table 2]. When both had first been trained on medical abstracts, the difference on CT disappeared, with 0.564 [Warr et al. 2025, Table 3] and 0.568 [Warr et al. 2025, Table 3]. For chest radiographs a gap of 0.104 remained. The authors suppose that a model learns to connect the pieces [Warr et al. 2025, Section 3.2 Results] if it reads enough text. They still recommend a vocabulary of one’s own when a model is built for one purpose from the start.

A finished language model is another case. All that it has learned is tied to the entries of its vocabulary. A new tokeniser would make much of this useless, and in practice the old one is kept [Dagan et al. 2024, Abstract]. In a study on program code, the exchange paid from about 50 billion tokens of further training [Dagan et al. 2024, Abstract]. All reports of CT-RATE together have about 14 million tokens, some 3,500 times fewer . The threshold was found for code, and it need not be the same for reports. A distance of this size leaves little doubt, however.

> **Calculation.** Text in CT-RATE against the amount in the test on program code: 22,999 reports × (196 + 34) words × 2.7 = 14 million tokens; 50 billion ÷ 14 million = about 3,500

**To remember.** Keep the tokeniser of a finished language model. A vocabulary of your own in its place is an option only for a small model that you train from the start.

## 7. A choice under limits

**In short.** Licence and memory exclude models before any test. Among those that remain, the evidence of this lecture favours a multimodal start and does not settle the size. We therefore advise a comparison of two candidates that are tuned with equal effort. In our judgement, more memory is better spent first on visual tokens than on parameters. No held study has tested this.

### What the licence decides

“Open” can mean different things. The model families in this lecture are offered under different conditions, given here as in the texts that we held in December 2026. Read the present terms before you decide. Qwen3 has Apache 2.0 [Yang et al. 2025, Abstract], a general licence for software. Llama 3 has a licence of its maker [Grattafiori et al. 2024, Section 1 Introduction], and whoever trains it further for languages beyond the eight supported ones must also follow a policy on permitted uses [Grattafiori et al. 2024, Section 5.2 Post-trained Language Model, ‘5.2.4 Multilingual Benchmarks’]. For MedGemma, one has to accept separate terms for health models [MedGemma 1.5 model card, Access MedGemma on Hugging Face].

The licence of the language model is only one of several. For a system that was trained on CT-RATE, the terms of these data have to be read as well. The data are free for research without commercial purpose [ibrahimhamamci/CT-RATE, Terms and Conditions for Using the CT-RATE Dataset]. Works derived from the data must be shared under similar terms [ibrahimhamamci/CT-RATE, Terms and Conditions for Using the CT-RATE Dataset]. Whether a trained model is such a work is a legal question that this lecture cannot answer. An encoder from another group brings its own conditions. As a matter of caution, plan with the strictest of them, and ask a lawyer before a sale (see Lecture 5.1).

**To remember.** Read the licences of language model, encoder, and data together, and do it before the training. A condition that is found afterwards can make the training worthless.

### What the memory decides

The weights in 16 bits need two bytes for each parameter . To this come the cache of the visual tokens and temporary values (see Lecture 2.4 §1).

> **Calculation.** Weights in 16 bits: Gemma 3, 4 billion: (0.675 + 3.209) billion × 2 bytes = 7.8 GB; Gemma 3, 27 billion: (1.416 + 25.6) billion × 2 bytes = 54 GB

| Language model                  | Weights, 16 bits | Weights, 4 bits | Fits into 48 GB with one CT of 13,824 tokens?                      |
|:--------------------------------|-----------------:|----------------:|:-------------------------------------------------------------------|
| Gemma 3 or MedGemma, 4 billion  |           7.8 GB |          1.9 GB | probably, about 19 GB by our estimate                              |
| Llama 3.1, 8 billion            |          16.1 GB |          4.0 GB | yes, with a measured peak of 27.1 GB [Liang et al. 2026c, Table 8] |
| Gemma 3 or MedGemma, 27 billion |            54 GB |           14 GB | not in 16 bits, probably with rounded weights                      |
| Llama 3.1, 70 billion           |           141 GB |           35 GB | not in 16 bits, doubtful with rounded weights                      |

The table leaves out the encoder. For 4 billion parameters, the estimate adds to the weights the cache of 1.8 GB and the 9.2 GB by which the measured peak of Llama 3.1 with 8 billion exceeded its weights and cache, probably temporary values . For 70 billion, the cache of one CT is larger, because there are 80 layers in place of 32. With weights in 4 bits, about 8 GB remain for temporary values, less than the smaller model needed. None of these estimates was measured.

> **Calculation.** Memory with one CT of 13,824 visual tokens: Gemma 3, 4 billion: 7.8 + 1.8 + 9.2 = 18.8 GB; Cache of Llama with 70 billion: 80 layers × 2 × 8 heads × 128 numbers × 2 bytes × 13,824 = 4.5 GB; With weights in 4 bits: 48 − 35.3 − 4.5 = 8.2 GB for temporary values

Rounding to 4 bits makes larger models possible, and it changes them. Its effect on reports of CT is untested (see Lecture 5.2 §3).

A model with 70 billion parameters is also slower. If two large processors share the work evenly, each token takes about 41 milliseconds in place of 9 . MedScribe measured a factor of 2.7 for its whole report (§2).

> **Calculation.** Time of one token of the report with 70 billion parameters: Weights read for each token: 139 GB; Two H100 that share the work evenly, each at half its peak: 2 × 1.675 TB per second. 139 GB ÷ 3.35 TB per second = 41 ms; With 8 billion on one H100: 15.0 GB ÷ 1.675 TB per second = 9 ms. Both without the cache

**To remember.** Two bytes for each parameter give the weights in 16 bits. Add the cache and the temporary values of a whole scan, which for a small model can exceed the weights.

### The decision for one hospital

**One graphics processor with 48 GB.** The constructed hospital of Lecture 2.4 wants drafts of reports for its chest CTs. It has a good encoder that delivers 13,824 visual tokens, about 3,000 scans of its own, and one graphics processor with 48 GB. For the training it may rent a larger one. It plans to sell the system to other hospitals later.

1.  **Licence.** The later sale excludes every part that is meant for research only. This concerns the training data and the encoder as much as the language model. The hospital removes them from the list first.
2.  **Memory.** With 27 or 70 billion parameters, the weights in 16 bits do not fit. Rounded weights are untested on reports of CT. With 8 billion, the language model and all visual tokens fit, and about 21 GB remain for the encoder. With 4 billion, more remains.
3.  **Candidates.** Two remain: models of 4 and of 8 billion parameters, both with all visual tokens, so that no small finding is lost by compression (see Lecture 2.1). By §2 it cannot be foretold which of them writes the better reports. The smaller one leaves more memory and answers faster. The hospital therefore starts with it and lets the larger one compete. This order is our judgement.
4.  **Test.** Both receive the same search for the learning rate and at least three trainings. They are compared by precision and recall for each finding, by the ranking of the patients, and by nodules of different sizes. A model without reasoning is tested first (§5).
5.  **Layout.** If the smaller model has windows or fixed states, the test contains reports in which findings from distant slices belong together (§4).

With another aim the decision changes. If the system is to answer questions of physicians, compare the scan with earlier letters, or combine the results of other programs, much of the work is done on text. Then a larger model has a better case (§2), and it can run on a server, separate from the processor that reads the scan.

**To remember.** Exclude by licence and memory, then compare two candidates with equal effort. Take the larger one only if it wins on the findings that matter to you, and by more than the trainings of one model differ.

## 8. Summary

- **Five questions describe a language model:** size, starting point, layout of attention, licence, and memory. Of 19 systems in our table of December 2026, 16 use 2 to 8 billion parameters (§1).
- **The held comparisons point in both directions:** between two sizes of one family, the F1 of reports on chest CT fell by up to 0.06 where the language model of a system for radiology was exchanged, and mostly rose, by up to 0.12, where published models for many kinds of images were compared. With nine encoder variants on chest CT, the F1 with 70 billion parameters was higher only once than with 8 billion. The score of a judge for whole reports was higher every time, by 0.02 to 0.06. In a second study, another judge preferred the smaller model (§2).
- **The encoder comes first while it is weak.** Weak and good encoders differ by about 0.15 in F1. Among good encoders the difference is about as large as among language models, most of which had not been tuned (§2).
- **In AdaRAG-CT and CT-CHAT, the loss with 70 billion parameters was a loss of recall.** The larger models stated fewer findings at nearly equal precision. In one study, two models with different F1 ranked the patients equally well (§2).
- **Larger models helped where they worked on text,** as in MedScribe, which writes from the results of other programs. On scans, the larger Hulu-Med led in four evaluations, by 0.051 to 0.075, but its versions were trained separately (§2).
- **A multimodal start was ahead in four of four settings.** The difference on chest CT was small, and the training had been tuned for the winner. After each exchange the learning rate has to be searched again (§3).
- **A window of 1,024 tokens contains at most four slices of MedGemma 1.5,** and less than two of the 24 layers of the constructed scan. After strong compression the whole scan fits. No held study measured the effect on reports (§4).
- **Written reasoning did not improve reports on chest radiographs in one study,** with or without the correct report in view when the examples were made. It takes time, and it is no record of the calculation (§5).
- **Rare words cost steps of writing and hardly any input.** The tokeniser of a finished model should be kept (§6).

**To remember.** Choose a language model that the licence permits and the memory holds, tune it with care, and look for missing findings in the visual tokens before you look for them in the number of parameters.

## 9. Open questions

We searched the held papers. Other publications may have answered these questions.

- **Does size pay when the visual tokens are dense?** We found no study that compares language models of clearly different sizes on several thousand visual tokens of the same good encoder.
- **Is the loss of recall a matter of size or of training?** The studies with 70 billion parameters changed the version or the settings of the training as well. A search of the learning rate and of the threshold for each size would separate the causes.
- **Why do the judges disagree?** The judge of AdaRAG-CT preferred the smaller model in all three pairs. The GREEN of CheapCT rose with 70 billion parameters for every encoder variant. The value for a wrong patient’s scan was measured only with the small model, so that better content and better style cannot be told apart.
- **What do windows and fixed states cost on CT?** We found no comparison of layouts in a language model for CT reports. It would need findings at known distances.
- **Does reasoning help on CT, when the model reads visual tokens?** We found one comparison with images, on questions about CT, and reasoning in words lowered the share of right closed answers by 3 points, with hardly any change in the open ones. For reports from visual tokens we found none.
- **How many tokens do current tokenisers need for a CT report?** We found no count. It would take an afternoon.
- **How do these models write in other languages?** Almost all results concern English texts, and those of CT-RATE were translated.

**To remember.** The count of tokens would take an afternoon. The question on size needs language models of clearly different sizes on the same dense visual tokens, with a search of the learning rate for each.

## 10. Check yourself

**Explain**

1.  A system with a weak encoder receives a language model with ten times as many parameters. Why can the F1 stay the same although the new model knows more about medicine?
2.  Why may the same exchange raise the score of a judge that reads the whole report?
3.  A colleague points to Hulu-Med, whose F1 on chest CT rose from 0.183 to 0.234 with a larger language model, and concludes that your system needs more parameters. What does the lecture say about this?

**Estimate**

4.  A slice-based model gives each slice 196 tokens, and its local layers have a window of 2,048 tokens. How many whole slices does the last token of the scan read directly in a local layer?
5.  The constructed scan is compressed by a factor of 8 to 1,728 tokens, 144 for each of 12 layers. The question has 44 tokens, and the window 1,024. How many layers of the grid does the end of the question see?
6.  A model writes 1,000 tokens of reasoning before a report of 250 tokens. How much longer does the report on the constructed scan take, with 0.62 seconds before the first token and 10 milliseconds for each?
7.  How many gigabytes do the weights of a model with 14 billion parameters need in 16 bits, and in 4 bits?

**Diagnose**

8.  A paper compares five language models. The learning rate was searched with model A. Model A wins by 0.01, and model D reaches less than half the F1 of all others. What do you conclude about A and about D?
9.  A larger language model lowers the F1 from 0.46 to 0.41. Precision remains the same. Which two measurements do you request before you give up the larger model?
10. Two groups test the same version of Qwen3.5 on the same questions. One reports short answers in one second, the other answers after ten seconds with other scores. What do you ask first?
11. (Research) A model for text is ahead of its sibling by 0.012, with three trainings each and standard deviations of 0.010 and 0.012. How secure is the lead?

**Decide**

12. A group has a good encoder with 13,824 tokens, one processor with 24 GB, and plans a commercial product. Which language models do you exclude first, and on what grounds?
13. A clinic wants a program that combines the findings of five existing CT programs with earlier letters into a draft. Would you take 8 or 70 billion parameters?
14. A company offers a language model with an own vocabulary for radiology. It is to replace the tokeniser in your finished model. What do you answer?

Answers

1.  Both models read the same visual tokens. A finding that the weak encoder has not recorded cannot be written by either on the evidence of the scan. Knowledge of medicine does not tell which patient has the finding (§2).
2.  The judge also rewards what a list of findings does not contain, such as details, order, and usual wording. The larger model may write these better. Whether its content is better is seen only if the floor for a wrong patient’s scan is known as well (§2).
3.  With a larger model of the same family, the F1 of reports on chest CT fell where the language model of a system for radiology was exchanged, and mostly rose where published models for many kinds of images were compared. The gain of Hulu-Med belongs to the second kind. It was found in four evaluations, so that it is no accident of one score. The versions were trained separately by their maker, however, and in the systems for radiology whose language model was exchanged, the F1 did not rise. No held study shows why the two kinds of comparison differ. The result is a reason to test a larger model, and not a reason to expect a gain (§2).
4.  2,048 ÷ 196 = 10.4, so 10 whole slices (§4).
5.  The window has 1,024 − 44 = 980 places for visual tokens. 980 ÷ 144 = 6.8, so six whole layers and most of a seventh, of 12 (§4).
6.  Without reasoning 0.62 + 2.5 = 3.1 seconds, with it 0.62 + 12.5 = 13.1 seconds. It takes about four times as long (§5).
7.  28 GB and 7 GB, without the cache and without temporary values (§7).
8.  Nothing certain about either. A was tuned and the others were not, so that a lead of 0.01 is no proof. D probably failed because of the settings. Search the learning rate for both and train them again (§3).
9.  First the ranking of the patients for each finding, for example the AUROC. A stricter threshold alone would normally raise the precision, so its equal value suggests a poorer ranking. If the ranking is unchanged nevertheless, another threshold may recover the recall. Second, several trainings with a search of the learning rate for the larger model (§2, §3).
10. Whether the model was allowed to reason. This version reasons unless it is switched off, and the sign that worked with the earlier version is not officially supported (§5).
11. The standard error is √((0.010² + 0.012²) ÷ 3) = 0.009. The lead is 1.3 standard errors and not secure (§3).
12. First everything whose licence forbids commercial use, including encoder and data. Then those with 27 billion parameters or more, because their weights do not fit in 16 bits. With eight billion and all tokens, the measured peak of 27.1 GB is too high. Test whether reading the input in pieces lowers it enough before you compress the scan (see Lecture 2.4 §1). Four billion probably fit with all tokens (§7).
13. Here the larger model has a good case, because the work is done on text. MedScribe gained 0.030 in F1 and needed 2.7 times as long. Test both on your own cases, and include the time and the cost of the server (§2).
14. Refuse, unless it can show results on CT. The knowledge of the finished model is tied to its old vocabulary, and the reports of a clinic are far too few to build it anew. On a large GPU, rare words cost only a few seconds of writing (§6).

## 11. Limits of the evidence

- **One data set.** Most results on chest CT come from the validation set of CT-RATE, with 18 findings that a program reads from the reports. Often the best state of the training was chosen on the same set.
- **One training.** Among the comparisons of language models, only *Resolution Meets Reduction* reports several trainings of each. All other differences between language models have no measure of variation from the training.
- **Size is mixed with other things.** In CheapCT, AdaRAG-CT, and MedScribe, the models of 8 and 70 billion parameters also differ in version. In CheapCT, the settings of the adaptation differed too. We therefore do not say that size *lowers* recall.
- **Compressed scans.** We found no study that compared sizes on several thousand visual tokens of one fixed encoder. For RadSight and for the published families, the number of visual tokens is not given.
- **Not CT.** The careful tests of reasoning were made on chest radiographs, those of windows and fixed states on text, and those of vocabularies on small language models for text.
- **Calculated.** The numbers of slices and layers follow from the window and the tokens for each slice. They describe what can be read directly, and not what the model uses.

The list of models dates from December 2026. The lecture does not treat how much of a language model should be trained (see Lecture 3.2), nor how reasoning is trained (see Lecture 4.2).

Table of evidence

| Result                                                                                                                        | Source                                                                                    | Kind of evidence                                  | Cases and conditions                                                                                                                                                           |
|:------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------|:--------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| F1 0.416 and 0.403, GREEN 0.310 and 0.349 with 8 and 70 billion parameters                                                    | our means from CheapCT (Liang et al. 2026b)                                               | preprint, authors compared the encoders of others | CT-RATE validation set, average of the F1 not stated, nine encoder variants, one training each, best state chosen on the same set                                              |
| Language models differ by 0.022 to 0.053, encoders by 0.150 and 0.161                                                         | *Resolution Meets Reduction* (Suprijadi et al. 2026)                                      | preprint, authors of the comparison               | CT-RATE (1,530 reports for validation) and abdominal CT, three trainings, tuned on one model, one failed training left out                                                     |
| F1 0.455 and 0.405, recall 0.469 and 0.373                                                                                    | AdaRAG-CT (Liang et al. 2026a)                                                            | preprint, own system                              | support-weighted F1 of 18 findings, CT-RATE validation set, one state chosen by hand                                                                                           |
| CT-CHAT: F1 0.224 and 0.161                                                                                                   | AdaRAG-CT (Liang et al. 2026a)                                                            | preprint, system of another group                 | the same set, score, and protocol                                                                                                                                              |
| Macro F1 0.395 and 0.348, AUROC 0.739 and 0.740                                                                               | SelfCue (Liang et al. 2026d)                                                              | preprint, two starting models of the authors      | 1,564 scans of CT-RATE, models of different family and size                                                                                                                    |
| MedScribe: macro F1 0.323 and 0.353                                                                                           | MedScribe (Orlando et al. 2026)                                                           | preprint, own system                              | CT-RATE, language model reads text only                                                                                                                                        |
| Reg2RG: F1 0.229 and 0.253                                                                                                    | Reg2RG (Chen et al. 2024g)                                                                | preprint, own system                              | reports for regions of the chest, average of the F1 not stated, one training each                                                                                              |
| U-VLM: F1 0.415 and 0.167                                                                                                     | U-VLM (Shi et al. 2026)                                                                   | preprint, own system                              | CT-RATE, macro F1, one training for each setting. The larger model reached 0.156 to 0.275 in four settings: two versions of the encoder, each with LoRA and with full training |
| Six published families in two sizes: F1 higher by 0.023 to 0.051 in five, lower by 0.003 in one                               | ClinFusion (Yuan et al. 2026b)                                                            | preprint, one of the families is their own        | reports of CT-RATE, findings compared by a language model, training of the versions not controlled                                                                             |
| Hulu-Med: micro F1 0.327 and 0.381. Lingshu: 0.076 and 0.090. MedGemma: 0.020 and 0.010                                       | Astra (Wang et al. 2026b)                                                                 | preprint, models of other groups                  | 1,564 cases of CT-RATE, 18 findings, 12 slices (for Hulu-Med by our reading). The intervals overlap for Lingshu only                                                           |
| Hulu-Med: macro F1 0.236 and 0.311                                                                                            | Rad-VL-JEPA (Wang et al. 2026d)                                                           | preprint, model of another group                  | validation set of CT-RATE, 18 findings                                                                                                                                         |
| Hulu-Med: 0.092 and 0.145. Lingshu: 0.077 and 0.198. The table of the paper says “clinical accuracy”, which we read as its F1 | AtomiMed (Wang et al. 2026c)                                                              | preprint, models of other groups                  | 3,039 reports of CT-RATE, findings and attributes compared by a language model                                                                                                 |
| RadSight: F1 0.365 and 0.360 with 4 and 8 billion parameters                                                                  | RadSight (Liu et al. 2026a)                                                               | preprint, own system                              | reports of CT-RATE in the authors’ own collection of tests, one training each                                                                                                  |
| Closed questions on chest CT: 44.7% directly and 41.5% with reasoning                                                         | ACTOR (Qian et al. 2026 (ACTOR))                                                          | conference paper, own system                      | selected images given, model trained for the use of tools                                                                                                                      |
| GREEN 0.341 to 0.370 for six models                                                                                           | AMOS-MM study (Baharoon et al. 2025)                                                      | conference paper                                  | 400 cases of the validation set, chest findings in 30.3%, one training each                                                                                                    |
| Multimodal start better by 0.006 to 0.041                                                                                     | *Resolution Meets Reduction* (Suprijadi et al. 2026)                                      | as above                                          | tuned in favour of the winner                                                                                                                                                  |
| Four slices, 1.7 layers in one window                                                                                         | our calculation from Gemma 3 (Team et al. 2025) and MedGemma 1.5 (Sellergren et al. 2026) | calculated                                        | window of 1,024 tokens, 256 tokens for each slice, 576 for each layer                                                                                                          |
| Reasoning: GREEN 0.219 and 0.185, 0.258 and 0.247, 0.327 and 0.329                                                            | RadVLM-GRPO (Gundersen et al. 2025)                                                       | preprint, own systems                             | chest radiographs, no intervals                                                                                                                                                |
| Request for steps: F1 0.587 and 0.533                                                                                         | MonteRET (Lin et al. 2026b)                                                               | preprint, own system                              | 100 chest CTs, F1 averaged as micro F1 in the main tests [Lin et al. 2026b, Figure 2], rewriting of texts, overlapping intervals                                               |
| Ratings of written reasoning, 4.75 and 2.60 of 5                                                                              | NV-Reason-CT (Myronenko et al. 2026)                                                      | preprint, own system                              | two radiologists, 10 cases, five of the chest                                                                                                                                  |
| Radiology vocabulary: macro F1 0.477 and 0.402, then 0.564 and 0.568                                                          | Warr et al. (Warr et al. 2025)                                                            | preprint, own comparison                          | conclusions from findings, CT-RATE, 1,564 reports, small models                                                                                                                |

**To remember.** Before you use a number from this lecture, look up its data set, its score, and its number of trainings in the table. Most rest on one training.

## Further reading

- Liang et al. (2026): the study behind CheapCT, with nine encoder variants and four language models. Table 10 contains the values of the first figure (Liang et al. 2026b).
- Suprijadi et al. (2026): *Resolution Meets Reduction*, for the comparison of small language models and an open discussion of the tuning (Suprijadi et al. 2026).
- Liang et al. (2026): AdaRAG-CT, on the limit set by the image part (Liang et al. 2026a).
- Liang et al. (2026): SelfCue, on findings that a model knows and does not write (Liang et al. 2026d).
- Baharoon et al. (2025): the comparison of design choices on AMOS-MM (Baharoon et al. 2025).
- Gemma Team (2025): the report on Gemma 3, for the tests of window and global layers (Team et al. 2025).
- Yang et al. (2024): Gated DeltaNet, on layers with a fixed state (Yang et al. 2024).
- Meng et al. (2024): DeepStack, on the entry of the image at several depths (Meng et al. 2024).
- Gundersen et al. (2025): RadVLM-GRPO, with direct answers and reasoning side by side (Gundersen et al. 2025).
- Turpin et al. (2023): on explanations that do not name the real reason (Turpin et al. 2023).
- Warr et al. (2025): on vocabularies for radiology reports (Warr et al. 2025).

## References

- Alayrac et al. 2022. Flamingo: a Visual Language Model for Few-Shot Learning. https://arxiv.org/abs/2204.14198
- Baharoon et al. 2025. ReXGroundingCT: A 3D Chest CT Dataset for Segmentation of Findings from Free-Text Reports. https://arxiv.org/abs/2507.22030
- Bai et al. 2024. M3D: Advancing 3D Medical Image Analysis with Multi-Modal Large Language Models. https://arxiv.org/abs/2404.00578
- Bai et al. 2025b. Qwen3-VL Technical Report. https://arxiv.org/abs/2511.21631
- Blankemeier et al. 2024. Merlin: A Computed Tomography Vision-Language Foundation Model and Dataset. https://arxiv.org/abs/2406.06512
- Chen et al. 2024g. Large Language Model with Region-guided Referring and Grounding for CT Report Generation. https://arxiv.org/abs/2411.15539
- Dagan et al. 2024. Getting the most out of your tokenizer for pre-training and domain adaptation. https://arxiv.org/abs/2402.01035
- Fang et al. 2026. Photon: Speedup Volume Understanding with Efficient Multimodal Large Language Models. https://arxiv.org/abs/2603.25155
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Gundersen et al. 2025. Enhancing Radiology Report Generation and Visual Grounding using Reinforcement Learning. https://arxiv.org/abs/2512.10691
- Hamamci et al. 2024b. Generalist Foundation Models from a Multimodal Dataset for 3D Computed Tomography. https://arxiv.org/abs/2403.17834
- Hamamci et al. 2025a. Better Tokens for Better 3D: Advancing Vision-Language Modeling in 3D Medical Imaging. https://arxiv.org/abs/2510.20639
- ibrahimhamamci/CT-RATE. ibrahimhamamci/CT-RATE. https://huggingface.co/datasets/ibrahimhamamci/CT-RATE/raw/main/README.md
- Jiang et al. 2023b. Mistral 7B. https://arxiv.org/abs/2310.06825
- Jiang et al. 2025. Hulu-Med: A Transparent Generalist Model towards Holistic Medical Vision-Language Understanding. https://arxiv.org/abs/2510.08668
- Kaplan et al. 2020. Scaling Laws for Neural Language Models. https://arxiv.org/abs/2001.08361
- Lai et al. 2025. Med-R1: Reinforcement Learning for Generalizable Medical Reasoning in Vision-Language Models. https://arxiv.org/abs/2503.13939
- Liang et al. 2026a. Beyond the Embedding Bottleneck: Adaptive Retrieval-Augmented 3D CT Report Generation. https://arxiv.org/abs/2603.15822
- Liang et al. 2026b. When Do Cheap Probes Predict Expensive Training? Probing 3D-CT Encoders for Text Generation. https://arxiv.org/abs/2607.22771
- Liang et al. 2026c. ORCA: ORgan-Centroid Aggregation for Training-Free 3D CT Visual Token Compression. https://arxiv.org/abs/2608.00345
- Liang et al. 2026d. SelfCue: Making a 3D CT Report Generator Say What It Already Knows. https://arxiv.org/abs/2609.31788
- Lin et al. 2026a. OmniCT: Towards a Unified Slice-Volume LVLM for Comprehensive CT Analysis. https://arxiv.org/abs/2602.16110
- Lin et al. 2026b. MonteRET: AI Agent Enhancing Multimodal LLMs with Multi-granularity Knowledge Retrieval for Chest CT Report Generation. https://arxiv.org/abs/2607.14264
- Liu et al. 2023a. Visual Instruction Tuning. https://arxiv.org/abs/2304.08485
- Liu et al. 2026a. RadSight: Towards Perceptually Reliable Multimodal Radiology Image Understanding. https://arxiv.org/abs/2607.22293
- Maye-Lasserre et al. 2026. Generating Reports or Repeating Templates? Measuring and Mitigating Template Collapse in 3D CT Report Generation. https://arxiv.org/abs/2605.30984
- MedGemma 1.5 model card. google/medgemma-1.5-4b-it. https://huggingface.co/google/medgemma-1.5-4b-it/raw/main/README.md
- Meng et al. 2024. DeepStack: Deeply Stacking Visual Tokens is Surprisingly Simple and Effective for LMMs. https://arxiv.org/abs/2406.04334
- Myronenko et al. 2026. NV-Reason-CT: 3D Visual Language Model for CT Analysis. https://arxiv.org/abs/2609.27511
- Orlando et al. 2026. MedScribe: Clinically Grounded CT Reporting through Agentic Workflows. https://arxiv.org/abs/2605.01779
- Qian et al. 2026 (ACTOR). ACTOR: Agentic CT Reasoning with Radiologist-Aligned Actions. https://aclanthology.org/2026.emnlp-main.2402.pdf
- Qwen et al. 2024. Qwen2.5 Technical Report. https://arxiv.org/abs/2412.15115
- Qwen/Qwen3.5-4B. Qwen/Qwen3.5-4B. https://huggingface.co/Qwen/Qwen3.5-4B/raw/main/README.md
- Sellergren et al. 2026. MedGemma 1.5 Technical Report. https://arxiv.org/abs/2604.05081
- Sennrich et al. 2015. Neural Machine Translation of Rare Words with Subword Units. https://arxiv.org/abs/1508.07909
- Shi et al. 2026. U-VLM: Hierarchical Vision Language Modeling for Report Generation. https://arxiv.org/abs/2603.00479
- Suprijadi et al. 2026. Resolution Meets Reduction: Efficient Visual Context for 3D Radiology Report Generation. https://arxiv.org/abs/2608.08713
- Team et al. 2025. Gemma 3 Technical Report. https://arxiv.org/abs/2503.19786
- Turpin et al. 2023. Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting. https://arxiv.org/abs/2305.04388
- Wald et al. 2025b. Comprehensive language-image pre-training for 3D medical image understanding. https://arxiv.org/abs/2510.15042
- Wang et al. 2026b. Astra: a generalizable report generation foundation model for 3D computed tomography. https://arxiv.org/abs/2605.31437
- Wang et al. 2026c. AtomiMed: Hierarchical Atomic Fact-Checking for Universal Clinical-Aware Medical Report Evaluation. https://arxiv.org/abs/2606.31292
- Wang et al. 2026d. Decoupling Perception from Generation for Agentic 3D CT Report Generation. https://arxiv.org/abs/2611.29167
- Warr et al. 2025. Specialised or Generic? Tokenization Choices for Radiology Language Models. https://arxiv.org/abs/2508.09952
- Yang et al. 2024. Gated Delta Networks: Improving Mamba2 with Delta Rule. https://arxiv.org/abs/2412.06464
- Yang et al. 2025. Qwen3 Technical Report. https://arxiv.org/abs/2505.09388
- Yuan et al. 2026b. ClinFusion: A Vision-Centric Multimodal LLM System for Holistic Medical Understanding. https://arxiv.org/abs/2607.24743
