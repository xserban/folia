# Fine-Tuning of the Language Model

Source: https://xserban.github.io/folia/ct-vlm/posts/p3-2-adaptation/ · Version 0.30 (2026-12-28) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Liang et al. 2026c, Table 8], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how much of a language model to train for CT reports: nothing, a small addition, or all of it. The lecture assumes Lecture 1.3 on the scores and Lecture 2.4 on the memory of a language model in use. Lecture 3.1 treats the choice of the language model.*

## Introduction

A language model can be downloaded with all its weights. It writes fluent English, and it has read about effusions and nodules. It has never received a visual token, and it does not know how the radiologists of one hospital phrase a report. Between the published model and a system for chest CT therefore lies a training on scans with their reports. This lecture asks how much of the language model should change in it.

The choice looks like one of effort. Nothing of the language model may be trained, so that only the projector in front of it learns. A small addition of about 0.5% may be trained beside the fixed weights. Or all 8 billion weights may be trained. One might expect that more training gives better reports and that only the cost speaks against it. One comparison on CT found the opposite: with 1,287 training cases, most of them of the abdomen, the reports became worse the more of the model was trained. Two studies on many more scans found almost no difference between the small addition and full training.

Three questions have to be kept apart. Does the training fit into the memory? Are there enough reports to learn from? And what does the model lose of its former abilities? A regime can fail on each of them separately.

**Running example.** The constructed hospital of this series wants to adapt a system to its own reports. It has about 3,000 chest CTs with reports and one graphics processor (GPU) with 48 GB. Its language model is Llama 3.1 with 8 billion parameters, and a scan reaches it as 13,824 visual tokens (see Lecture 1.1 §7). In use, such a model reached a peak of 27.1 GB, without the encoder, [Liang et al. 2026c, Table 8] for one scan, so the hospital can run it. Whether it can also train it is calculated in §2, and whether it should is discussed in §6.

**Outline.** The background describes what a computer stores during one step of training and how a training can fail. §1 presents the regimes. §2 contains the main calculation, the memory of each regime. §3 asks what a model forgets. §4 collects the studies on CT, which are few, and separates comparisons of regimes from trainings that were scored after each stage. §5 turns to the order of the training and to the learning rate, with a training that failed under settings taken over from another model. §6 brings the results together in a decision for the hospital.

**To remember.** Begin with the memory. It can be calculated before any training, and it may already exclude a regime. The other two questions need experiments.

## Background

**In short.** Training changes weights in many small steps. For each weight that may change, a computer stores several further numbers, and for each scan it stores the intermediate results of all layers. A training can fail by learning the examples by heart, or by overwriting what the model could do before. The reports are scored by the findings that they state and by a judge that reads the whole text.

### One step of training

In one step, the model reads a scan and a request and predicts the words of the report. It is given the true words up to each position and has to predict the next one. The *loss* is large where it gave the true word a low probability. The backward pass then calculates a *gradient* for each trained weight. This number says in which direction, and how strongly, a change of the weight would lower the loss. An *optimiser* changes the weights a little in this direction. The size of the change is set by the *learning rate*.

A weight that is only used takes 2 bytes in the usual format bfloat16. A weight that is trained takes more. The common optimiser Adam keeps two running averages for each weight [Rajbhandari et al. 2019, Section 3.1 Model States: Optimizer States, Gradients and Parameters], one of its gradients and one of their squares. The changes in one step are tiny and would often vanish in 16 bits. A precise copy in 32 bits [Rajbhandari et al. 2019, Section 3.1 Model States: Optimizer States, Gradients and Parameters] is therefore kept as well. Together with the gradient, 16 bytes [Rajbhandari et al. 2019, Section 3.1 Model States: Optimizer States, Gradients and Parameters] are needed for each trained weight, eight times as many as for a fixed one .

> **Calculation.** Memory of one weight: Fixed: 2 bytes; Trained: 2 (weight) + 2 (gradient) + 4 (precise copy) + 4 + 4 (two averages) = 16 bytes; 16 ÷ 2 = 8 times as much

The backward pass also needs the intermediate results of the forward pass, the activations. Their size grows with the length of the input. It is the same whether all weights are trained or every matrix receives a small trained addition, and smaller if matrices stay fixed (§2). In inference most of them are discarded at once. In training they have to be kept, or calculated a second time.

**To remember.** A fixed weight takes 2 bytes and a trained one 16. A long input adds its own memory, even if the language model is frozen.

### Two ways to lose

A model with billions of weights can store its training examples. If it sees the same reports many times, it begins to repeat their wording, and it gets worse on new patients. This is overfitting. One finds it by scoring the model during the training on patients who are not used for training, the *validation set*.

The second loss concerns the past. The weights already carry what the model learned before: grammar, medical facts, the ability to follow a request. Training on reports changes the same weights, and nothing in the loss asks for the old abilities. If they fade, one speaks of catastrophic forgetting. The score on CT reports cannot show it. It has to be tested with the old tasks (§3).

**To remember.** Overfitting shows on new patients, and forgetting shows on old tasks. A single score on reports reveals at most the first.

### Scores and repetitions

The scores are written from 0 to 1, and some shares of right answers in per cent. The macro F1 is the mean over a list of findings: a program reads from the generated and from the original report which findings are stated, and the F1 is calculated for each finding (see Lecture 1.3 §3). GREEN is given by a language model that compares the two reports. It is the share of matching statements among the matching statements and the serious errors. A correct sentence on a normal organ counts as a match, so that a report full of normal sentences can score well.

Two trainings with the same data and settings do not end with the same score, because the order of the examples and some first values are drawn at random. A seed fixes this draw. In one comparison of five language models for CT reports, with three seeds for each setting, the standard deviation of the macro F1 lay between 0.002 [Suprijadi et al. 2026, Table 6] and 0.041 [Suprijadi et al. 2026, Table 6]. The largest value belongs to abdominal scans. On chest CT the largest was 0.015 [Suprijadi et al. 2026, Table 6]. Most comparisons in this lecture have one training for each regime.

**To remember.** With one training for each regime, a difference of 0.01 cannot be told from chance. Differences of 0.1 are far beyond chance on chest CT. On abdominal scans, with the largest spread, even they can arise by chance.

## 1. The regimes

**In short.** The language model can stay as it is, receive small trained matrices beside its fixed weights, or be trained as a whole. The small matrices, called LoRA, restrict the form of the change. They can be added to the weights after the training, so that the finished model is no larger. LoRA is the most frequent choice in our table of systems. A frequent choice is not a tested one.

### Frozen or fully trained

The two extremes come first. In the first, the *frozen* regime, the language model does not change at all. Only the projector is trained. Since the model expects vectors that resemble those of words, the projector has to learn vectors that lead the model to the right report. The authors of LLaVA described this as training a compatible visual tokeniser for the frozen language model [Liu et al. 2023a, Section 4.2 Training, ‘Stage 1: Pre-training for Feature Alignment’].

“Frozen” does not mean that the language model is skipped during the training. The gradient has to pass through all its layers to reach the projector. This has a consequence for the memory (§2).

The language model itself forgets nothing in this regime, because none of its weights changes. The system can still lose an ability, because the vectors that the model receives change (§5). The model can only do what it could do before. If the style of the reports or a rare term is foreign to it, the projector alone has to bring it about.

At the other end, in *full training*, every weight may change. The change can have any form, including the storage of much new knowledge. In the same way it can overwrite old knowledge. Often the encoder is trained as well. NV-Reason-CT took a published encoder as a starting point and not as a fixed part [Myronenko et al. 2026, Section 2.1 Contrastive and representation-learning methods] and trained encoder, projector, and language model together. For this it used 16 computers with eight large GPUs each [Myronenko et al. 2026, Section 3.9 Training and implementation details] and about 550,000 examples from 70,111 scans [Myronenko et al. 2026, Section 1 Introduction].

**To remember.** “Frozen” and “full” describe one stage of a training. Ask of every paper what was trained in the stages before, and whether the encoder was trained along.

### Low rank

The third regime lies between them. Low-rank adaptation, or LoRA, leaves every weight matrix $W_0$ of the model as it is and adds a trained matrix to it (Hu et al. 2021). The addition is written as the product of two thin matrices,

$$
W = W_0 + \frac{\alpha}{r_{\text{LoRA}}}\, B A.
$$

If $W_0$ has 4,096 rows and 4,096 columns, then $B$ has 4,096 rows and only $r_{\text{LoRA}}$ columns, and $A$ has $r_{\text{LoRA}}$ rows and 4,096 columns. The number $r_{\text{LoRA}}$ is the rank of the addition, often 16. The fixed number $\alpha$ scales its strength. Only $A$ and $B$ are trained. At the start $B$ is zero [Hu et al. 2021, Section 4.1 Low-Rank-Parametrized Update Matrices], so that the training begins with the published model.

For this matrix, rank 16 means 131,072 trained numbers beside 16.8 million fixed ones . If all seven matrices in each layer of Llama 3.1 8B receive such an addition, 41.9 million numbers are trained, or 0.5% of the model .

> **Calculation.** Numbers in one matrix and in its addition: Matrix: 4,096 × 4,096 = 16.8 million; Addition at rank 16: 4,096 × 16 + 16 × 4,096 = 131,072; 131,072 ÷ 16.8 million = 0.8%

> **Calculation.** Trained numbers of LoRA at rank 16: Heights and widths of the seven matrices of a layer: 81,920 together; 81,920 × 16 × 32 layers = 41.9 million; 41.9 million ÷ 8.03 billion = 0.5%

**Figure 1.** Two thin matrices are trained in place of a large one. The matrix for the queries in one layer of Llama 3.1 8B, drawn in true proportion with its addition. *Try:* change the rank, or change to full training. *Simplified:* one of 224 matrices is shown, and very thin strips are drawn at least two pixels wide.

Figure 1 shows why the restriction matters. Every number of the large matrix may change, but not independently. All changes together are combinations of 16 patterns. This is enough if the new task asks for a few general shifts, such as another style. It may not be enough if much new knowledge has to be stored. The authors of LoRA supposed that the change needed for a new task has a low rank [Hu et al. 2021, Section 1 Introduction], and §3 tests this.

After the training, the product $BA$ can be calculated once and added to the weights [Hu et al. 2021, Section 4.1 Low-Rank-Parametrized Update Matrices]. The finished model then has the size and speed of the original one. The two matrices can also be kept apart, for example one pair for each hospital. We found no study of CT reports that did this.

Two settings are often left unclear in papers. The first is the choice of the matrices. The original study adapted only those of attention [Hu et al. 2021, Section 4.2 Applying LoRA to Transformer]. A later one on text needed all matrices to equal full training [Dettmers et al. 2023, Section 4 QLoRA vs. Standard Finetuning, ‘Default LoRA hyperparameters do not match 16-bi…]. The second is $\alpha$, which acts almost like a learning rate [Hu et al. 2021, Section 4.1 Low-Rank-Parametrized Update Matrices]. A rank without these two does not describe the training.

DoRA, a variant

DoRA splits each weight matrix into a size and a direction [Liu et al. 2024b, Section 4.1 Weight- D ecomposed L o w- R ank A daptation]. The size, one number for each column, is trained directly, and the direction receives an addition as in LoRA (Liu et al. 2024b). The number of trained values is hardly larger. The training needs more memory for intermediate results [Liu et al. 2024b, Section 4.3 Reduction of Training Overhead], which the authors reduce by a simplification. In their own tests on text and on images, DoRA was better than LoRA throughout [Liu et al. 2024b, Section 1 Introduction]. In the one comparison on CT that we know, it was not (§4).

**To remember.** Leave DoRA out of a first comparison. Its advantage was measured by its authors on text and photographs, and every further variant needs a search of its own for the learning rate.

**To remember.** When you search the settings of LoRA, hold $\alpha$ fixed and vary the learning rate. Both act in almost the same way, so a search over both would try the same change twice.

### The choice in published systems

The box lists the regimes of 21 systems among the held papers, which are the publications collected for this series. Thirteen of them use LoRA alone , with ranks from 8 to 128. This is a count over our own table and not over the field. It shows a habit. Three of the 21 compared LoRA with full training (§4), and one tested several ranks (§5).

> **Calculation.** Regimes of the 21 systems in the table: LoRA alone: 13. Full alone: 4. Frozen: 2. Both LoRA and full: 2; 13 ÷ 21 = 62%

The regimes of 21 systems

| System                                                      | Language model, billions of parameters | Regime                                                                                                                         |
|:------------------------------------------------------------|:---------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------|
| CT-CHAT (Hamamci et al. 2024b)                              | Llama 3.1, 8 and 70                    | LoRA, rank 128 [Hamamci et al. 2024b, Developing the CT-CHAT model]                                                            |
| CheapCT (Liang et al. 2026b)                                | four models, 8 to 70                   | LoRA, rank 128, and 64 for the largest [Liang et al. 2026b, C.2 Implementation details]                                        |
| DCP-PD (Wang et al. 2026a)                                  | LLaMA 3, 8                             | LoRA, rank 128 [Wang et al. 2026a, Appendix 0.B Training and Implementation Details, ‘0.B.2 Training and Implementation Deta…] |
| Resolution Meets Reduction (Suprijadi et al. 2026)          | five models, 1.7 to 4                  | LoRA, rank 32 [Suprijadi et al. 2026, Section 3.3 Training Setup]                                                              |
| M3D-LaMed (Bai et al. 2024)                                 | LLaMA 2, 7                             | LoRA, rank 16 [Bai et al. 2024, Section 6.1 Implementation Details]                                                            |
| Med3DVLM (Xin et al. 2025)                                  | Qwen2.5, 7                             | LoRA, rank 16 [Xin et al. 2025, Section 3.4 Implementation Details, ‘3.4.3 VLM Fine-tuning’]                                   |
| Ker-VLJEPA (Bumgardner et al. 2026)                         | Llama 3.2, 3                           | LoRA, rank 16, attention only [Bumgardner et al. 2026, IV-B Implementation Details]                                            |
| Multi-study system (Shukla et al. 2026 (MLMI))              | MMed-Llama 3, 8                        | LoRA, rank 16 [Shukla et al. 2026 (MLMI), Section 3 Experimental Setup]                                                        |
| DeepTumorVQA (Chen et al. 2026a)                            | Qwen3-VL and Meissa, 4                 | LoRA, rank 16 [Chen et al. 2026a, e.3 2D LoRA Finetuning Details, ‘LoRA configuration details’]                                |
| Jolia (Khlaut et al. 2026a)                                 | Qwen3.5, 9                             | LoRA, rank 8, queries and values [Khlaut et al. 2026a, Appendix H Radiology Report Generation, ‘Stage 2 — LoRA fine-tuning’]   |
| Dia-LLaMA (Chen et al. 2025 (Dia-LLaMA))                    | LLaMA 2, 7                             | LoRA, rank 8 [Chen et al. 2025 (Dia-LLaMA), Section 3.2 Implementation details]                                                |
| Report writer of the Merlin model (Blankemeier et al. 2024) | RadLlama, 7                            | LoRA, 5% of the numbers [Blankemeier et al. 2024, Section 4.5 Adapted Tasks]                                                   |
| ORCA (Liang et al. 2026c)                                   | Llama 3.1, 8                           | LoRA, rank not found [Liang et al. 2026c, A.3 Implementation details, ‘Text generation’]                                       |
| U-VLM (Shi et al. 2026)                                     | Qwen3, 4, as a comparison              | LoRA of rank 64, and full [Shi et al. 2026, Section 3.1 Datasets and Setup]                                                    |
| ULTRA-VLM (Yu et al. 2026)                                  | Qwen3.5, 9                             | LoRA of rank 16 [Yu et al. 2026, Table S2], and full                                                                           |
| NV-Reason-CT (Myronenko et al. 2026)                        | Qwen3.5, 4                             | full, with the encoder [Myronenko et al. 2026, Section 1 Introduction]                                                         |
| MedGemma 1.5 (Sellergren et al. 2026)                       | Gemma 3, 4                             | the whole language model, as we read it, with a frozen encoder [Sellergren et al. 2026, Section 2.1 Pretraining]               |
| Photon (Fang et al. 2026)                                   | Qwen2.5-VL, 3                          | full, with the encoder [Fang et al. 2026, A.1 Training Process]                                                                |
| Decompose and Describe (Wang et al. 2026h)                  | Qwen3, 4                               | full, with a frozen encoder [Wang et al. 2026h, Appendix A Experimental Setup, ‘Our standard VLM’]                             |
| Study on AMOS-MM (Baharoon et al. 2025)                     | Phi-3 mini, 4                          | frozen, after a comparison [Baharoon et al. 2025, ¶36]                                                                         |
| CLarGen (Maye-Lasserre et al. 2026)                         | MedGemma, 27                           | frozen, reads text only [Maye-Lasserre et al. 2026, Section 4 Experiments, ‘Models and Hyperparameters’]                       |

For Llama 3.1 8B, rank 16 can mean 0.1% or 0.5% of the model, depending on which matrices receive an addition .

> **Calculation.** Trained share at rank 16: Queries and values only: (8,192 + 5,120) × 16 × 32 = 6.8 million, 0.1%; All seven matrices: 41.9 million, 0.5%

**To remember.** Two rows with the same rank are comparable only if the same matrices receive an addition. Look for this before you take over a rank from the table.

**To remember.** LoRA is the usual choice in our table, and only three of the 21 studies compared it with full training. Take the habit as a starting point and not as evidence.

## 2. Memory

**In short.** The weights of a language model with 8 billion parameters occupy 16 GB. With LoRA the training values add less than 1 GB, whereas full training needs 128 GB. This count leaves out the intermediate results of the scan. For 13,824 visual tokens they take about 63 GB if all are kept and 6 GB if most are calculated twice, with LoRA on all matrices as in full training. A frozen language model needs about 39 and 5 GB. LoRA thus removes one part of the memory and not the other.

### Weights and training values

The count needs only the number of fixed and of trained weights. A fixed weight takes 2 bytes and a trained one 16.

**The three regimes for Llama 3.1 8B.** The model has 32 layers with vectors of 4,096 numbers and a feed-forward part of 14,336 [Grattafiori et al. 2024, Table 3], which gives 8.03 billion weights (see Lecture 2.4 §1). Frozen, they need 16.1 GB. With LoRA of rank 16 on all seven matrices of each layer, 16.7 GB are needed. Full training needs 128.5 GB .

> **Calculation.** Weights and training values of Llama 3.1 8B: Frozen: 8.03 billion × 2 bytes = 16.06 GB; LoRA, rank 16: 16.06 + 41.9 million × 16 bytes = 16.06 + 0.67 = 16.73 GB; Full: 8.03 billion × 16 bytes = 128.5 GB

| Regime         |     Trained weights | Weights and training values |
|:---------------|--------------------:|----------------------------:|
| Frozen         |                none |                     16.1 GB |
| LoRA, rank 16  |  41.9 million, 0.5% |                     16.7 GB |
| LoRA, rank 128 | 335.5 million, 4.2% |                     21.4 GB |
| Full           |        8.03 billion |                    128.5 GB |

The step from rank 16 to rank 128 adds 5 GB . Full training needs eight times the memory of the frozen model, because each weight now carries its gradient, a precise copy, and two averages. On a single GPU with 80 GB it is impossible in this form.

> **Calculation.** The same with rank 128: 81,920 × 128 × 32 = 335.5 million, 4.2% of all weights; 16.06 + 335.5 million × 16 bytes = 21.4 GB

**Figure 2.** A trained weight costs eight times as much as a fixed one. Memory for training Llama 3.1 8B on one GPU, calculated. LoRA has rank 16 and is added to all matrices. The dashed lines mark GPUs with 48 and 80 GB. *Try:* add the intermediate results of one scan with 13,824 visual tokens. LoRA does not reduce them, and only a frozen model needs fewer. If all are kept, they are larger than the weights. *Simplified:* the encoder, the projector, and temporary values are left out.

**To remember.** Choose the rank by the scores and not by the memory. For 8 billion parameters, even rank 128 adds only about 5 GB to the frozen model.

### The intermediate results of one scan

Figure 2 shows by default only the weights and the training values. The scan comes in addition. For each token, every layer produces the queries, keys, and values of attention, its result, and the numbers of the feed-forward part. If the weights of a layer are trained, the backward pass needs them.

**One scan of the hospital.** With the request and a report of 250 tokens, one example has 14,138 tokens . If all intermediate results are kept, they take 63 GB with LoRA or in full training . This is almost four times the memory of the weights.

> **Calculation.** Tokens of one training example: 13,824 visual + 64 of the request + 250 of the report = 14,138

> **Calculation.** Values kept for one scan: For each token and layer: 69,632 numbers × 2 bytes = 139,264 bytes; These are the inputs and outputs of the four matrices of attention and of the feed-forward part, without the attention weights; × 14,138 tokens × 32 layers = 63 GB

This is our estimate from the structure of the model. A published count for a similar network gives 34 bytes for each token, layer, and unit of width [Korthikanti et al. 2022, Section 4.1 Activations Memory Per Transformer Layer]. For a width of 4,096 this is the same number of bytes as ours. The exact agreement is partly chance, because the feed-forward part of that network has another form and some further values are stored. The formula supports the size of our estimate and not its last digit. The formula has a second term, the weights of attention between all pairs of tokens. It would be several hundred GB here. Common programs avoid it by calculating these weights again in small blocks [Dao et al. 2022, Section 3.1 An Efficient Attention Algorithm With Tiling and Recomputation].

The 63 GB can be avoided as well. With gradient checkpointing, only the input of each layer is kept. When the backward pass arrives at a layer, its intermediate results are calculated once more (Chen et al. 2016). This leaves 5.7 GB . The price is time. A study with a 4-billion model on slices of CT states that recomputation roughly halves the peak memory of the GPU, which also holds the weights, and makes the training about 30% longer [Chen et al. 2026a, e.3 2D LoRA Finetuning Details, ‘Gradient checkpointing and flash attention’]. The authors do not say how they found these values.

> **Calculation.** The same with recomputation: Input of every layer: 4,096 × 2 bytes × 14,138 × 32 = 3.7 GB; One layer in full: 139,264 bytes × 14,138 = 2.0 GB; Together 5.7 GB

The output layer adds a small amount. It gives a score to each entry of the vocabulary, but only the 250 positions of the report enter the loss, which requires 0.3 GB . A program that calculates the scores for the visual tokens too would need more than 50 times as much.

> **Calculation.** Scores of the output layer for the report: 250 positions × 128,256 entries × 8 bytes = 0.26 GB; 4 bytes for the score and 4 for its gradient

A frozen language model needs fewer intermediate results, because the input of a matrix serves only to calculate the gradient of this matrix, and a fixed matrix has none. The gradient still has to pass through every layer to the projector, so that 39 of the 63 GB remain, or 4.9 of the 5.7 GB with recomputation . This is the least that the calculation needs. The calculation in blocks described above also stores the result of attention [Dao et al. 2022, Section 3.1 An Efficient Attention Algorithm With Tiling and Recomputation], which gives 43 and 5.0 GB. A program may store more, in every regime.

> **Calculation.** Values kept for one scan by a frozen model: Not needed: the inputs of the fixed matrices; For each token and layer: 43,008 numbers × 2 bytes = 86,016 bytes; × 14,138 tokens × 32 layers = 39 GB; With recomputation: 3.7 + 1.2 = 4.9 GB; With the result of attention, 4,096 numbers more: 43 GB, or 5.0 GB with recomputation

Now the regimes can be compared for a real training step with one scan. A frozen model needs at least 55 GB if all values are kept and 21 GB with recomputation. LoRA needs 80 and 23 GB. Full training needs 134 GB even with recomputation .

> **Calculation.** One scan on one GPU, without the encoder: Frozen, all values kept: 16.1 + 38.9 + 0.3 = 55 GB; Frozen with recomputation: 16.1 + 4.9 + 0.3 = 21 GB; LoRA, all values kept: 16.7 + 63.0 + 0.3 = 80 GB; LoRA with recomputation: 16.7 + 5.7 + 0.3 = 23 GB; Full with recomputation: 128.5 + 5.7 + 0.3 = 134 GB

These values shift the comparison in two ways. First, LoRA on all matrices does not reduce the intermediate results, because each of its small matrices needs the input of the matrix beside it. Second, the length of the input decides which part is larger. CT-CHAT gives its language model 256 visual tokens [Hamamci et al. 2024b, Developing the CT-CHAT model]. For such an input all intermediate results of LoRA together take 2.5 GB , and the training values dominate. With 13,824 tokens the opposite holds for LoRA. The measures against this part of the memory are the subject of Lecture 4.5.

> **Calculation.** The same with 256 visual tokens: 256 + 64 + 250 = 570 tokens; 139,264 bytes × 570 × 32 = 2.5 GB

**To remember.** If LoRA does not fit with a whole CT, switch on recomputation first. The fixed weights are then the largest part, 16 of about 23 GB. Storing them in 4 bits saves about 10 GB, and halving the visual tokens about 3 GB. Both can cost quality, so score the finished model. Freezing the language model would save only about 1.4 GB.

### Several GPUs and measured savings

A model that does not fit on one GPU can be divided among several. The method ZeRO lets each GPU hold an equal part of the weights and training values [Rajbhandari et al. 2019, Section 1 Extended Introduction], and the parts are exchanged when they are needed (see Lecture 4.5).

CT-CHAT with 70 billion parameters shows what this makes possible. It was trained with LoRA of rank 128 on four GPUs in this way [Hamamci et al. 2024b, Computational hardware and software], each with 80 GB [Hamamci et al. 2024b, Computational hardware and software]. The paper does not say which matrices received an addition. If all did, each GPU holds 42 GB of weights and training values by our count, and 38 GB remain for everything else. Full training would need 282 GB on each . As long as everything stays on the GPUs, LoRA made the difference between possible and impossible for this model.

> **Calculation.** Training of Llama 3.1 70B: Frozen: 70.55 billion × 2 bytes = 141 GB; LoRA, rank 128: 1.66 billion × 16 bytes = 26.5 GB. Together 168 GB, on four GPUs 42 GB each; Full: 70.55 billion × 16 bytes = 1,129 GB, on four GPUs 282 GB each

For the smaller model the argument is weaker. Divided among eight GPUs, full training of 8 billion parameters needs 16 GB on each , no more than the frozen model on one. The authors of a careful comparison on text judge in the same way that with eight GPUs the advantage of LoRA disappears [Biderman et al. 2024, H.2 Training on Multiple GPUs with Fully Sharded Data Parallelism]. Divided in the same way, LoRA would of course need still less [Biderman et al. 2024, Table S14], but this no longer decides whether the training is possible.

> **Calculation.** Full training of 8 billion parameters on eight GPUs: 128.5 GB ÷ 8 = 16.1 GB each

By the count above, LoRA saves 87% of the memory for weights and training values. Measurements show less. In the comparison just mentioned, a model with 7 billion parameters was trained on text with eight GPUs (Biderman et al. 2024). LoRA lowered the largest amount of memory in use by about 40% with small batches [Biderman et al. 2024, Appendix I LoRA Throughput and Memory Measurements], that is, with few texts processed at once. With large batches the saving was about 15% [Biderman et al. 2024, Appendix I LoRA Throughput and Memory Measurements]. The authors name the reason: the intermediate results grow with the batch and dominate [Biderman et al. 2024, Appendix I LoRA Throughput and Memory Measurements]. One scan with 13,824 tokens acts like a large batch of short texts. We found no such measurement for a CT system.

LoRA is not faster either, as one might expect from the small number of trained weights. The same authors measured about 15% fewer tokens per second [Biderman et al. 2024, Appendix I LoRA Throughput and Memory Measurements] than in full training, because the additions are calculated on top of the original matrices. They add that the program was not optimised. The authors of LoRA had found the opposite for a much larger model, 25% more speed [Hu et al. 2021, Section 4.2 Applying LoRA to Transformer].

Weights in 4 bits during the training

QLoRA goes one step further. The fixed weights are stored with 4 bits [Dettmers et al. 2023, Abstract] each and are turned back into 16 bits [Dettmers et al. 2023, Section 3 QLoRA Finetuning] when they are used. The small trained matrices stay in 16 bits. For Llama 3.1 8B with rank 16 this needs 6.4 GB instead of 16.7 . The authors could train a model with 65 billion parameters on a single GPU with 48 GB [Dettmers et al. 2023, Abstract]. In their test of general knowledge, the result was equal to LoRA in 16 bits [Dettmers et al. 2023, Section 4 QLoRA vs. Standard Finetuning, ‘k-bit QLoRA matches 16-bit full finetuning and…]. A later study gives a mixed picture. It trained five language models of 7 to 8 billion parameters in a similar way on 1,000 medical examination questions. Their weights had been rounded with another method [Twagirayezu and Mitra 2026, Table 4], and only the matrices of attention [Twagirayezu and Mitra 2026, Appendix B: QLoRA Fine-Tuning Recovery] received an addition. Compared with the same models in 4 bits before this training, the accuracy rose on another collection of questions and fell on the collection used for the training, in four of five models each [Twagirayezu and Mitra 2026, Appendix B: QLoRA Fine-Tuning Recovery]. A training in 16 bits, which would show what the rounding contributed, was not reported.

> **Calculation.** Llama 3.1 8B in 4 bits with LoRA of rank 16: Layers: 6.98 billion × 4.127 bits ÷ 8 = 3.6 GB; Input and output table in 16 bits: 2.1 GB; LoRA: 0.7 GB; Together 6.4 GB

The intermediate results of the scan stay as they are. The method thus helps most where the model is large and the input is short. In the held papers we found no CT report model that was trained with QLoRA and compared with LoRA in 16 bits. How rounded weights affect medical answers is discussed in Lecture 5.2 §3.

**To remember.** Consider weights in 4 bits if the weights fill the GPU and not the scan. Score the finished model against a training in 16 bits on a smaller model first, since the results on medical questions were mixed.

**To remember.** Before you plan a training, measure the largest amount of memory in one step with a whole CT on your own computer. If full training fits there, decide between it and LoRA by the scores.

## 3. Forgetting

**In short.** Experiments on text found that LoRA at usual ranks learned programming less thoroughly than full training and forgot less of the old. On mathematical tasks with answers the two were closer. Which of the two offers the better exchange depended on the subject. A medical model lost more than a fifth of its score in general knowledge after its training on images. Another test found that two medical models often missed a prescribed form of the answer. For models trained mainly to report on CT, we found no such tests.

### Learning and forgetting on text

A careful comparison was made with a model of 7 billion parameters, Llama 2, on two subjects: writing computer programs and solving mathematical tasks (Biderman et al. 2024). After each training, the authors tested both the new subject and old abilities, such as completing sentences about everyday life.

On programming, LoRA at usual ranks stayed behind. After training on about 100,000 pairs of tasks and answers on programming, full training solved 0.497 of the test tasks [Biderman et al. 2024, Section 4.1 Target-domain performance: LoRA at low ranks underperforms full finetuning]. LoRA solved 0.358 with rank 16 and 0.417 with rank 64 [Biderman et al. 2024, Section 4.1 Target-domain performance: LoRA at low ranks underperforms full finetuning], and with rank 256 as many as full training. When the training consisted of 20 billion tokens of program code without tasks, even rank 256 did not close the gap [Biderman et al. 2024, Section 4.1 Target-domain performance: LoRA at low ranks underperforms full finetuning]. On mathematical tasks with answers the distance was small, with 0.624 for rank 64 [Biderman et al. 2024, Section 4.1 Target-domain performance: LoRA at low ranks underperforms full finetuning] against 0.642 for full training [Biderman et al. 2024, Section 4.1 Target-domain performance: LoRA at low ranks underperforms full finetuning]. The authors suppose that such tasks lie closer to what the model had read before. After training on mathematical text without tasks, the distance was large again, with 0.203 for rank 256 against 0.293 for full training [Biderman et al. 2024, Section 4.1 Target-domain performance: LoRA at low ranks underperforms full finetuning].

On the old abilities the order was reversed. After the training on programming tasks, the mean of the three old tests was 0.414 for full training and 0.509 for LoRA with rank 64 [Biderman et al. 2024, Section 4.2 LoRA forgets less than full finetuning]. In mathematics, LoRA with rank 256 forgot nearly as much as full training [Biderman et al. 2024, Section 4.2 LoRA forgets less than full finetuning].

It is no surprise [Biderman et al. 2024, Section 4.3 The Learning-Forgetting Tradeoff] that a model that changes less also forgets less. The better question is what one pays in old abilities for the same gain on the new subject. Here the answer was split. With reservations, the authors found that LoRA seemed to offer the better exchange for programming, and full training for mathematics [Biderman et al. 2024, Section 4.3 The Learning-Forgetting Tradeoff].

What does this say about CT reports? Two features of the task point in different directions. The language of reports is narrow and close to what the model has read, which speaks for a low rank. The visual tokens are something entirely new, but the projector is trained for them in any case. Which of the two dominates cannot be read from experiments on text.

**To remember.** In these tests on text, a low rank protected old abilities and limited new ones, and the rank moved the model between the two. Which exchange is better depends on the subject and was not measured for CT reports.

### General knowledge in a medical model

MedGemma 1.5 was made from Gemma 3 by extended training of its language part on medical images and texts, while the encoder, taken over from the first MedGemma, stayed frozen [Sellergren et al. 2026, Section 2.1 Pretraining]. General training data were mixed in [Sellergren et al. 2026, Section 2.1 Pretraining]. The authors tested the result with MMLU Pro, a collection of difficult multiple-choice questions from many subjects. Gemma 3 with 4 billion parameters answers 43.6% correctly, the first MedGemma 39.1%, and MedGemma 1.5 33.8% [Sellergren et al. 2026, Table 6]. More than a fifth of the score was lost . The authors suspect that this comes from the intensive training for images [Sellergren et al. 2026, Appendix A CT-RATE Evaluation] and consider the exchange worthwhile.

> **Calculation.** Share of the score that was lost: MMLU Pro: (43.6 − 33.8) ÷ 43.6 = 22%

For a program that only drafts reports, a loss in such questions may be harmless. For one that also answers a physician’s questions or reads earlier letters, it may not be. The example also shows that mixing in general data does not prevent the loss with certainty.

**To remember.** Intensive medical training can cost general knowledge, also if general data are mixed in. Decide beforehand which old abilities your system needs.

### Tests for a CT system

Two papers on CT state that LoRA preserved the abilities of the language model. The authors of M3D-LaMed name it as the reason [Bai et al. 2024, Section 6.8 Case Study on OOD Questions] why their model answered unusual questions. They show examples and no model with full training beside it. The authors of Med3DVLM give the same reason for their choice [Xin et al. 2025, Section 3.2 Med3DVLM, ‘3.2.3 VLM Fine-tuning’] and do not test it.

Whether a model still keeps a prescribed form was tested by the makers of ClinFusion, a competing medical model (Yuan et al. 2026b). They asked for answers in given formats, for example with a marked option or as a report with fixed parts, and measured the share of answers that kept the format [Yuan et al. 2026b, Section 2.1 Overview, ‘2.1.2 Evaluation Settings’], whether or not the content was right. The general model Qwen2.5-VL with 7 billion parameters reached 99.8% [Yuan et al. 2026b, Table in S5 Supplementary Tables]. Lingshu, a medical model made from it, reached 80.4% [Yuan et al. 2026b, Table in S5 Supplementary Tables]. With 32 billion parameters the table shows no such loss in the total, since the general model itself reached only 79.3% [Yuan et al. 2026b, Table in S5 Supplementary Tables] and Lingshu 82.6% [Yuan et al. 2026b, Table in S5 Supplementary Tables]. On requests with an image, however, Lingshu of this size kept the format less often, in 61.7% [Yuan et al. 2026b, Table in S5 Supplementary Tables] against 87.3% [Yuan et al. 2026b, Table in S5 Supplementary Tables], and the authors speak of a substantial loss [Yuan et al. 2026b, Section 2.2 Benchmark Evaluation, ‘2.2.3 Evaluation on MedIF-Bench’] for both sizes. Such a loss is not inevitable, since the medical model Hulu-Med with 7 billion parameters reached 95.1% [Yuan et al. 2026b, Table in S5 Supplementary Tables]. MedGemma 1.5 reached 27.4% [Yuan et al. 2026b, Section 2.2 Benchmark Evaluation, ‘2.2.3 Evaluation on MedIF-Bench’]. Gemma 3 was not tested, so it remains open whether this ability was lost in the medical training. The authors add that such a model also scores too low in other tests [Yuan et al. 2026b, Section 2.2 Benchmark Evaluation, ‘2.2.3 Evaluation on MedIF-Bench’], because its answers cannot be read by the program that scores them.

A test need not be expensive. We suggest four parts, each answered by the model before and after the training.

- Some hundred questions of general and of medical knowledge without an image.
- Requests that prescribe a form, such as “answer with one word” or “list the findings by organ”.
- Questions that should be refused or answered with “not visible”.
- Any task of an earlier stage of training, such as questions on scans, if the last stage contained only reports.

An extreme case shows why the last part belongs to the list. RadFM, a model for several kinds of medical images, was trained further only on descriptions of findings. Afterwards it scored zero on all question tasks [Zhu et al. 2026b, Section 2.3 Results on CT-Bench QA Benchmark for all models] of the same collection. The authors of the collection suspect forgetting. A model that answers every request with a description would produce the same score. Forgetting between stages is the subject of Lecture 4.1.

**To remember.** Test the old abilities before and after the training with the same questions, and count separately how many answers keep the requested form. A wrong form can hide knowledge that is still there.

#### The rank of the change (research level)

Can one measure how much of a change a low rank can express? Biderman and colleagues examined the difference between the weights before and after full training. To describe it to a large part, ranks were needed that are 10 to 100 times higher than those usual for LoRA [Biderman et al. 2024, Abstract]. The change of full training is therefore not of low rank by itself. This does not prove that a high rank is needed. Full training may move the weights in many directions that are of no use for the task.

A second study looked at the directions. The strongest patterns of a weight matrix, its largest *singular vectors*, stay nearly the same in full training. After LoRA, new strong patterns appear [Shuttleworth et al. 2024, Abstract] that have little in common with the old ones. The authors found that the forgetting caused by LoRA is mostly located there [Shuttleworth et al. 2024, Abstract]. Two models with the same score on the new task can thus differ inside, and they may differ on tasks that nobody tested. Both studies concern text.

**To remember.** The rank of the change in full training is no guide for the rank of LoRA. Compare a few ranks by their scores, on the new task and on old ones.

## 4. Comparisons on CT

**In short.** Among the held papers, three compare regimes on CT, each with one training for a setting. In a small and mostly abdominal data set, the frozen language model wrote the best reports, and full training the worst. In two studies on CT-RATE with tens of thousands of scans, LoRA and full training differed by about 0.01 in F1, without a constant direction. Three further studies, one of them on brain scans, scored a single training before and after a stage with LoRA. The results ranged from a slight loss to a large gain. Such a pair shows what further training changes and not which regime is better.

### The study with 1,287 cases

The only direct comparison of a frozen, a partly trained, and a fully trained language model comes from a study on the data set AMOS-MM (Baharoon et al. 2025). The language model was Phi-3 mini with 4 billion parameters. The encoder and the projector had the same design in all four trainings. The table gives two of the five scores.

| Regime |                            GREEN | RaTEScore |
|:-------|---------------------------------:|----------:|
| Frozen | 0.366 [Baharoon et al. 2025, t1] |     0.573 |
| LoRA   | 0.336 [Baharoon et al. 2025, t1] |     0.549 |
| DoRA   | 0.321 [Baharoon et al. 2025, t1] |     0.546 |
| Full   | 0.271 [Baharoon et al. 2025, t1] |     0.528 |

The order is the same in all five scores, except that LoRA and DoRA are equal in one. In the words of the authors, the scores fall as more parameters are trained [Baharoon et al. 2025, ¶29]. RaTEScore, the second column, compares the medical terms of two reports.

**Figure 3.** On 1,287 cases, the reports became worse the more of the language model was trained. One training for each point. The band covers seven frozen language models of 2 to 14 billion parameters from the same study. *Try:* change to another score. *Simplified:* the axis does not start at 0. The study gives no measure of chance, so none can be drawn.

How large are these losses? The same study trained the projector for seven different frozen language models. Their GREEN values lie within 0.029. LoRA lost 0.030 against the frozen model, about as much as an exchange of the language model may cost. Full training lost 0.095, three times this range . The failure of full training is therefore more convincing than the difference between frozen and LoRA.

> **Calculation.** Losses against the frozen model, GREEN: LoRA: 0.366 − 0.336 = 0.030; DoRA: 0.366 − 0.321 = 0.045; Full: 0.366 − 0.271 = 0.095; Seven frozen language models: 0.370 − 0.341 = 0.029 between the best and the weakest

The conditions restrict what follows for the chest.

- **Body region.** Chest findings are available for 30.3% of the cases, abdominal ones for 99.8%, and pelvic ones for 86.9% [Baharoon et al. 2025, ¶21]. If this holds for the training part, about 390 of its cases describe the chest [Calculation: Cases with chest findings: 30.3% of 1,287 = 390; The share is stated for the cases of the data set, and we apply it to the training part]. The scores are not given for each regime and region.
- **Length of the training.** Every model saw the cases 150 times [Baharoon et al. 2025, ¶22], in 48,300 steps [Calculation: Length of the training on AMOS-MM: 1,287 cases ÷ 4 = 322 steps for one pass; 322 × 150 = 48,300 steps]. This favours learning by heart. The paper does not say whether the best state or the last one was scored.
- **Learning rate.** One value is given for all models, a “final” rate of 0.00005 with a falling schedule [Baharoon et al. 2025, ¶22]. Full training usually needs a lower rate than LoRA (§5).
- **Settings of LoRA.** Rank, $\alpha$, and the adapted matrices are not given.
- **Repetition and test.** We found no statement on repeated trainings. The 400 test cases are the validation set of a public competition [Baharoon et al. 2025, ¶21].

The authors are careful. They write that the result could come from a tendency to overfit or from the small data set [Baharoon et al. 2025, ¶29]. We add a third possibility, the common learning rate. A test would need scores on the training cases, which the paper does not show. If they rise while those on the test cases fall, it is overfitting.

There is also a reason for caution with GREEN. In the same study, a simple rule added normal sentences for organs that the report had not mentioned. This raised the mean GREEN by 8% [Baharoon et al. 2025, ¶34], which by their table means 0.08, from 0.39 to 0.47 as a mean of chest, abdomen, and pelvis (see Lecture 4.4 §4). It left RaTEScore unchanged. For the order of the regimes, it helps that both scores agree.

**To remember.** Before you apply this order to chest reports, repeat it with a rate of its own for each regime and with far fewer passes. The loss of LoRA was only about as large as the distance between two frozen language models.

### Few cases with the opposite result

A study outside CT warns against a simple rule on few cases. **Brain3D** writes reports on magnetic resonance images of the brain (Barone et al. 2026). It had 468 persons [Barone et al. 2026, IV-B Datasets and Preprocessing], of whom 70% were used for training, fewer than in AMOS-MM. Only the projector was trained at first, and then the projector together with LoRA [Barone et al. 2026, III-D Staged Vision-Language Alignment, ‘III-D 3 Phase 2B: Linguistic Fine-Tuning with Lo…] in the attention of MedGemma 1.5. The F1 of the pathological findings rose from 0.711 [Barone et al. 2026, Table in IV-D Evaluation Metrics] to 0.951 [Barone et al. 2026, Table in IV-D Evaluation Metrics]. The intervals of the two values, 0.66 to 0.76 [Barone et al. 2026, Table in IV-D Evaluation Metrics] and 0.91 to 0.98 [Barone et al. 2026, Table in IV-D Evaluation Metrics], do not overlap. They describe the choice of the test cases and not the chance of the training, as we read them. Most scores of wording hardly changed, and one, CIDEr, fell from 0.504 to 0.293.

AMOS-MM and Brain3D thus point in opposite directions, and several differences could explain this. The second model of Brain3D continued the training of the first and had been trained for longer, whereas the four models of AMOS-MM were trained separately and equally long. The reports of Brain3D follow a fixed pattern of location, oedema, and necrosis [Barone et al. 2026, IV-B Datasets and Preprocessing], that is, of place, swelling by fluid, and dead tissue, and those of AMOS-MM describe all organs of a region. The longer training explains less if the first stage had already stopped improving. The authors ended a training after 15 passes without progress [Barone et al. 2026, IV-A Experimental Setup], but they do not say in which stage. The numbers of cases cannot decide between the two studies.

**To remember.** When you read a result on few cases, ask how varied the reports are. A fixed pattern with a few terms may be learned from some hundred examples, free reports on many organs perhaps not.

### LoRA against full training on CT-RATE

CT-RATE has 20,000 patients for training [Hamamci et al. 2024b, Creating the CT-RATE dataset]. Two studies on it trained the same language model with LoRA and in full. Both kept these comparisons as side results.

The first is **U-VLM** (Shi et al. 2026). Its own language model is tiny, and Qwen3 with 4 billion parameters served as a comparison. The encoder was frozen. Two versions of the encoder and two data sets, CT-RATE and an abdominal one with 9,262 scans [Shi et al. 2026, Section 3.1 Datasets and Setup], give four pairs. The table shows the macro F1 [Shi et al. 2026, Section 3.1 Datasets and Setup] of the findings.

| Data    | Encoder version |                    LoRA, rank 64 |                             Full |
|:--------|:----------------|---------------------------------:|---------------------------------:|
| CT-RATE | 1               | 0.268 [Shi et al. 2026, Table 5] | 0.275 [Shi et al. 2026, Table 5] |
| CT-RATE | 2               | 0.167 [Shi et al. 2026, Table 5] | 0.156 [Shi et al. 2026, Table 5] |
| Abdomen | 1               |                            0.596 |                            0.588 |
| Abdomen | 2               |                            0.525 |                            0.537 |

Each regime wins twice, and no difference exceeds 0.012 . The overlap of wording was higher with full training in all four pairs. One result weakens the comparison: the tiny model of the authors, trained from the start, reached 0.415 [Shi et al. 2026, Section 3.2 Results] with the same input as the second version. On the chest, both regimes of the large model thus fell far short of what the visual tokens allowed. On the abdomen, they came closer to the tiny model, which reached 0.620 [Shi et al. 2026, Table 5] with the first version and 0.560 [Shi et al. 2026, Table 5] with the second. The paper gives one base learning rate for all report trainings [Shi et al. 2026, Section 3.1 Datasets and Setup] and does not mention a search.

> **Calculation.** Full training minus LoRA, F1: Chest: 0.275 − 0.268 = +0.007 and 0.156 − 0.167 = −0.011; Abdomen: 0.588 − 0.596 = −0.008 and 0.537 − 0.525 = +0.012

The second is **ULTRA-VLM** with a language model of 9 billion parameters (Yu et al. 2026). It passes 3,376 visual tokens [Yu et al. 2026, F.1 Setup, ‘Training and Decoding’] to the language model and was trained on 80,590 volumes [Yu et al. 2026, F.1 Setup, ‘Data and Targets’] from CT-RATE and two other collections. In two otherwise equal trainings, in which the encoder was trained too, the macro F1 was 0.591 with LoRA [Yu et al. 2026, Table 8] and 0.602 with full training [Yu et al. 2026, Table 8] of the layers. The overlap of wording was slightly lower with full training. Here each regime had a rate of its own, 0.0001 for LoRA [Yu et al. 2026, Table S2] and a tenth of it for full training [Yu et al. 2026, F.1 Setup, ‘Training and Decoding’]. The same difference appears if each scan is counted once , but this uses the same two models and is no second proof.

> **Calculation.** Full training minus LoRA, macro F1: 3,039 volumes: 0.602 − 0.591 = 0.011; 1,564 volumes: 0.603 − 0.593 = 0.010

In both studies, other decisions moved the score far more. In ULTRA-VLM, a list of abnormalities before the report raised the F1 from 0.535 [Yu et al. 2026, Table 8] to 0.591 [Yu et al. 2026, Table 8], five times the gain from full training. Neither study contains a frozen language model. Neither states a repetition, and both were tested on collections from which the training data came as well.

**To remember.** If a colleague asks for full training because of a gain of 0.01, ask first how much the score varies between several trainings of each regime. A single further seed would confirm the gain in half of all cases even if the regimes were equal. With one scan and recomputation, full training needs almost six times the memory of LoRA.

### Two stages of one training

Two further studies on CT score the same model twice, as Brain3D did: after the projector has been trained alone, and after a second stage with LoRA. This does not compare two regimes, because the second state has also been trained for longer.

**Jolia** did this with abdominal scans (Khlaut et al. 2026a). The language model received a single vector for the whole scan [Khlaut et al. 2026a, Appendix H Radiology Report Generation, ‘Architecture’]. After the second stage, RadGraph F1, the agreement in findings and their places, rose from 0.244 [Khlaut et al. 2026a, Table 18] to 0.317 [Khlaut et al. 2026a, Table 18]. All scores of wording rose as well. CRIMSON, however, a score in which serious errors count heavily, fell from −0.010 to −0.194 . On this scale 0 stands for a normal report [Khlaut et al. 2026a, Appendix H Radiology Report Generation, ‘LLM-as-judge configuration’]. The two results need not contradict each other. A report that states more can agree with the original in more findings and also contain more serious errors. This explanation is ours. The stages differ in length too, with 10 times 500 steps [Khlaut et al. 2026a, Appendix H Radiology Report Generation, ‘Stage 2 — LoRA fine-tuning’] in the second after 3 times 500 [Khlaut et al. 2026a, Appendix H Radiology Report Generation, ‘Stage 1 — projector alignment’] in the first, and the second used whole findings sections [Khlaut et al. 2026a, Appendix H Radiology Report Generation, ‘Stage 2 — LoRA fine-tuning’] instead of mostly single organs.

> **Calculation.** LoRA after the projector minus projector alone: RadGraph F1: 0.317 − 0.244 = +0.073; CRIMSON: −0.194 − (−0.010) = −0.184

**ORCA** answered questions on CT-RATE scans (Liang et al. 2026c). The accuracy had reached its level at the end of the frozen stage. LoRA did not improve it, and it often fell slightly [Liang et al. 2026c, B.6 Training curves]. Short answers ask little of the style of a language model, so this result need not hold for reports.

**To remember.** Score wording, findings, and serious errors separately after each stage. A further stage can move them in different directions, and a single score hides this.

### What the six studies show together

The table lists what was compared and what else differed. Each setting was trained once in all six studies, as far as the papers say, and none describes a separate search for the learning rate of each regime.

| Study and data                               | Compared                                                                 | Start and steps                                                                       | Learning rates                                                                                                                       | Score and result                                                                               |
|:---------------------------------------------|:-------------------------------------------------------------------------|:--------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------|
| AMOS-MM, 1,287 cases, mostly abdomen         | four regimes                                                             | separate trainings, 150 passes each                                                   | one stated for all                                                                                                                   | GREEN: frozen 0.030 above LoRA and 0.095 above full. The four other scores agree, with one tie |
| U-VLM, CT-RATE and 9,262 abdominal scans     | LoRA and full, four pairs                                                | the same encoder for each pair, passes not stated                                     | one base rate for all                                                                                                                | F1: differences up to 0.012 in both directions                                                 |
| ULTRA-VLM, 80,590 volumes, tested on CT-RATE | LoRA and full, with the word tables and the output layer fixed in “full” | the same start, 3,150 steps each [Yu et al. 2026, F.1 Setup, ‘Training and Decoding’] | full a tenth of LoRA                                                                                                                 | macro F1: full 0.011 above LoRA                                                                |
| Jolia, abdominal scans                       | projector alone, then with LoRA                                          | the second continues the first, 5,000 steps after 1,500                               | projector lower than before, LoRA 0.0002 [Khlaut et al. 2026a, Appendix H Radiology Report Generation, ‘Stage 2 — LoRA fine-tuning’] | RadGraph F1 better by 0.073, CRIMSON worse by 0.184                                            |
| ORCA, questions on CT-RATE                   | projector alone, then LoRA                                               | the second continues the first, steps not found                                       | not found                                                                                                                            | accuracy: no gain, often a slight loss                                                         |
| Brain3D, 468 persons, brain MRI              | projector alone, then with LoRA                                          | the second continues the first, steps not found                                       | not found                                                                                                                            | F1 of pathological findings better by 0.240                                                    |

The three comparisons of regimes in the upper half would fit a simple idea: with few reports a large change does harm, and with many it does not. The studies do not prove it, and Brain3D had the fewest cases and gained from LoRA. In the lower half, a further stage gave a gain, a mixed result, and none. We therefore draw no rule from the number of reports. No held study took one system and varied this number for each regime. That is the experiment which a hospital with 3,000 scans would need.

**To remember.** If you compare regimes yourself, give each the same start, the same number of steps, and a learning rate searched for it. By our reading, none of the six studies reports all three.

## 5. Schedules and learning rates

**In short.** Many CT systems train the projector first and the language model afterwards. Whether this first stage helps is hardly tested, and the authors of CT-CHAT describe its effect in two ways. Settings that do not suit a model can make its training fail. In a study that trained five language models with the same settings, one of them failed in all three repetitions, with one of two encoders and only on abdominal scans. With the other encoder, which had another projector as well, it worked on the same scans. The authors blame the settings, and no repaired training is shown. Parts that are trained from the start and parts that are already good need different rates.

### The projector first

At the beginning, the projector knows nothing, and its vectors are noise to the language model. If both are trained at once, the first gradients ask the language model to adapt to this noise. The usual recipe avoids this. In a first stage only the projector is trained, with the language model frozen. In a second stage, the projector is trained further together with LoRA or with the whole model (Liu et al. 2023a).

The reason is plausible, but the evidence is thin. CT-CHAT used such a stage. Its authors write in the results that it slightly improves the performance [Hamamci et al. 2024b, CT-CHAT: Developing a multimodal AI assistant with CT-RATE and CT-CLIP], and in the discussion that it had minimal influence on the accuracy [Hamamci et al. 2024b, Discussion]. Both sentences refer to the same supplementary table, which we do not hold. A small effect would be compatible with both. In *Resolution Meets Reduction*, the projector is trained alone during the first sixteenth of the training [Suprijadi et al. 2026, Section 3.3 Training Setup], and for one projector with learned queries during a quarter [Suprijadi et al. 2026, Section 3.3 Training Setup]. For another projector, which failed under strong compression, a longer first stage did not help [Suprijadi et al. 2026, Section 4.2 Impact of Token Compression]. A training without this stage is not reported.

The stage has a practical use that does not depend on this question. It delivers a system with a frozen language model, from which a comparison can start. A score at this point does not yet show what training the language model adds, because every later state has also been trained for longer (§4).

**To remember.** Train the projector first, score the system, and save it. For a comparison with LoRA, continue the training of this frozen system for the same number of steps (§6).

### A rate for each part

The learning rate sets how far each step moves the weights. If it is too low, the training ends before the model has learned the task. If it is too high, the steps overshoot, and useful weights are destroyed. Between the two lies a range that differs for each part of the system.

- **The projector** starts from nothing and can take large steps. Once it has been trained alone, its rate is usually lowered. In the second stage of ULTRA-VLM it was half that of LoRA [Yu et al. 2026, Table S2].
- **The matrices of LoRA** are new as well and begin at zero. In the comparison on text, the best rates for them were about ten times as high as for full training [Biderman et al. 2024, Section 4.7 Hyperparameter sensitivity analyses for LoRA], for that model and those data.
- **The weights of the language model and of the encoder** are already good and need small steps.

NV-Reason-CT, which trains all three together, shows the order (Myronenko et al. 2026). The language model has a rate of 0.00002 [Myronenko et al. 2026, Section 3.9 Training and implementation details], the projector five times as much and the encoder a tenth [Myronenko et al. 2026, Section 3.9 Training and implementation details] . ULTRA-VLM used a rate for LoRA ten times as high as for full training (§4). We found no ablation of these factors in either paper.

> **Calculation.** Learning rates of the parts of NV-Reason-CT: Language model: 0.00002; Encoder: 0.1 × 0.00002 = 0.000002; Projector: 5 × 0.00002 = 0.0001

This order bears on the comparisons of §4. If all regimes receive the same rate, probably not all of them receive their best. In U-VLM and, as far as stated, in the study on AMOS-MM, the rate was common to all. Part of the loss of full training on the 1,287 cases may be a loss by a rate that was too high for it.

**To remember.** If you move from LoRA to full training, begin the search near a tenth of the rate. The factor comes from text and from one CT system, so test values on both sides of it.

### A model that failed with borrowed settings

*Resolution Meets Reduction* searched the learning rates carefully, but for one combination. Five pairs of rates for projector and LoRA were tried with one encoder on CT-RATE [Suprijadi et al. 2026, Section 3.4 Hyperparameter Selection]. The language model was Qwen3-VL-2B [Suprijadi et al. 2026, Section 4.3 Impact of Large-Language Model Choice]. The best values were then used for four other language models and for abdominal scans, all with LoRA of rank 32 (Suprijadi et al. 2026).

Most of these transfers worked. On chest CT, all five language models lay within 0.035 of each other for the encoder Primus. On abdominal CT with the same encoder, four models reached a macro F1 of 0.442 to 0.495 on the validation set. The fifth, Gemma 3 with 4 billion parameters, reached 0.205 with a standard deviation of 0.008 [Suprijadi et al. 2026, Table 6]. All three trainings had failed in the same way. The model itself can do the task. With the other encoder, which also had another projector [Suprijadi et al. 2026, Table 6], it reached 0.463 [Suprijadi et al. 2026, Table 6] on the same abdominal scans, and on chest CT it had with 0.501 the highest mean of the five [Suprijadi et al. 2026, Table 6].

The authors conclude that the settings of the language side have to be searched again whenever the language model is exchanged [Suprijadi et al. 2026, Section 5 Discussion, Limitations & Conclusion]. This is their diagnosis. No run with another rate is shown that repaired the model. What the case shows is that one combination of encoder, projector, language model, and data can fail under settings that work for its neighbours, and that repetition does not reveal the cause. Three equal failures look like a property of the model. Lecture 3.1 §3 describes what this means for tables that compare language models.

How would one recognise such a case? The signs below are partly from this study and partly general experience with training.

| Observation                                                        | Probable cause                                        | Next step                                                                |
|:-------------------------------------------------------------------|:------------------------------------------------------|:-------------------------------------------------------------------------|
| A score far below that of similar models, equal in all repetitions | rate or another setting taken over from another model | lower the rate three and ten times and repeat briefly                    |
| The loss jumps or becomes invalid within the first steps           | rate too high, or no slow start                       | raise the rate gradually from zero, limit the size of the gradients      |
| Loss falls on training cases and rises on the validation set       | overfitting                                           | keep the earlier state, fewer passes, lower rank                         |
| Loss hardly falls on either                                        | rate too low, or a part is frozen by mistake          | count the trained weights, raise the rate                                |
| Fluent reports that are the same for every scan                    | the scan is not used                                  | exchange the scans between patients and score again (see Lecture 1.3 §7) |

**To remember.** If a model fails equally in every repetition, try it with another encoder or another rate before you reject it. Equal repetitions exclude chance and not an unsuitable setting.

Whether to train the encoder too

The lecture concerns the language model, but its gradient can also reach the encoder. The held papers do not agree on whether this helps.

- **M3D-LaMed.** Training the encoder raised the accuracy by 29.25% [Bai et al. 2024, Section 6.5 Results on Positioning], in a task in which the model has to give a position as a box. Whether percentage points are meant is not stated. In the reverse task, with a given box, there was no consistent gain [Bai et al. 2024, Section 6.5 Results on Positioning]. On questions with fixed answers, the accuracy rose from 0.750 [Bai et al. 2024, Table 7] to 0.758 [Bai et al. 2024, Table 7].
- **U-VLM.** The F1 of the reports fell from 0.415 to 0.362 [Shi et al. 2026, Section 3.2 Results] when the encoder was trained further, on CT-RATE and with the tiny language model [Shi et al. 2026, Table 5] of the authors. The authors suspect that it forgot what an earlier stage had taught it (Shi et al. 2026).
- **ULTRA-VLM.** The macro F1 did not change, with 0.591 [Yu et al. 2026, Table 8] in both cases. The overlap of wording rose slightly (Yu et al. 2026). The two trainings were not equally long. With the encoder, the second stage had 3,150 steps [Yu et al. 2026, F.1 Setup, ‘Training and Decoding’], and with the fixed encoder 6,300 [Yu et al. 2026, Table S2].
- **Photon.** Its authors report that full training of the encoder in an early stage led to overfitting [Fang et al. 2026, A.1 Training Process]. The language model was frozen in this stage. On questions about the presence of findings on chest CT, the accuracy was 28.1% before [Fang et al. 2026, Table 4] the encoder and the projector were trained in full, and 0% afterwards [Fang et al. 2026, Table 4], even with a low learning rate [Fang et al. 2026, Section 4.3 Ablation Study]. Both values were measured before any training on these questions [Fang et al. 2026, Table 4]. The authors report that the model no longer followed instructions [Fang et al. 2026, Section 4.3 Ablation Study]. A value of zero may therefore reflect the form of the answers as much as their content. In a later stage they trained all parts (Fang et al. 2026).
- **NV-Reason-CT** trained the encoder at a tenth of the base rate and gives no comparison with a fixed one (Myronenko et al. 2026).

The encoders differ in quality and earlier training. A plausible reading is that an encoder which already separates the findings has more to lose, whereas a new task such as positions may need a change.

**To remember.** Start with a fixed encoder and keep this system. If you train the encoder as well, count also the answers that do not fit the question, since a changed encoder can disturb even a fixed language model.

#### A small search, step by step (research level)

A search over all settings is too expensive for CT. DeepTumorVQA shows a modest one, with a model of 4 billion parameters, LoRA, and questions on tumours in single slices of CT (Chen et al. 2026a). The score was the accuracy on 5% of the training data that had been set aside.

| Setting              | Values and accuracy                                                                                                              | Best    |
|:---------------------|:---------------------------------------------------------------------------------------------------------------------------------|:--------|
| Rank                 | 8: 0.631, 16: 0.663, 32: 0.658 [Chen et al. 2026a, e.3 2D LoRA Finetuning Details, ‘Hyperparameter sensitivity’]                 | 16      |
| Learning rate        | 0.00001: 0.647, 0.00002: 0.663, 0.00005: 0.639 [Chen et al. 2026a, e.3 2D LoRA Finetuning Details, ‘Hyperparameter sensitivity’] | 0.00002 |
| Passes over the data | 1: 0.612, 2: 0.648, 3: 0.663, 4: 0.659 [Chen et al. 2026a, e.3 2D LoRA Finetuning Details, ‘Hyperparameter sensitivity’]         | 3       |

One setting was changed at a time, and each training took 48 GPU-hours [Chen et al. 2026a, e.3 2D LoRA Finetuning Details, ‘Hyperparameter sensitivity’]. Three points can be learned from the table. Over the values tried, the number of passes changed the accuracy most, by 0.051, then the rank by 0.032, and the learning rate by 0.024 . For each setting the best value lies between two worse ones, so the ranges were probably wide enough. And a rank above 16 gained nothing here, whereas the programming tasks of §3 needed 256. The values themselves belong to this task. The differences between neighbouring values are partly as small as 0.004, which a single training cannot settle.

> **Calculation.** Best minus worst accuracy in the search: Passes: 0.663 − 0.612 = 0.051; Rank: 0.663 − 0.631 = 0.032; Learning rate: 0.663 − 0.639 = 0.024

**To remember.** Choose at least three values for each setting. If the best one lies at the edge of the range, continue in that direction, and repeat the training where two neighbours differ by less than 0.01.

## 6. Choosing a regime

**In short.** The decision has to be made with little evidence, so its parts should be kept apart: what was measured on CT, what can be calculated, and what is only advice. For a hospital with 3,000 scans and one GPU, we recommend the frozen language model as the first system. The reason is not that few reports speak for it, since the studies disagree on this. It arises in any case when the projector is trained first, and it is the comparison that LoRA has to beat. Full training is excluded there by the memory, as long as all its training values stay on the GPU.

### Measured, calculated, and recommended

| Statement                                                                                                                | Basis                                                                                            |
|:-------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------|
| With 1,287 cases, a frozen model was better than LoRA, and LoRA better than full training                                | measured once, mostly abdomen (§4)                                                               |
| On CT-RATE, LoRA and full training differ by about 0.01                                                                  | measured in two studies, single trainings (§4)                                                   |
| With 468 persons, a further stage with LoRA raised the F1 from 0.711 to 0.951                                            | measured once, brain MRI, longer training (§4)                                                   |
| After a further stage with LoRA, wording and RadGraph F1 were better and serious errors worse                            | measured once, abdomen, longer training (§4)                                                     |
| The settings of one language model failed for another, with one of two pairs of encoder and projector on abdominal scans | failure measured in three trainings, that the settings caused it is the view of the authors (§5) |
| LoRA needs 17 GB of weights and training values for 8 billion parameters, full training 128 GB                           | calculated (§2)                                                                                  |
| A scan with 13,824 visual tokens adds 6 GB with recomputation, or 5 GB to a frozen model                                 | estimated (§2)                                                                                   |
| Low rank forgets less                                                                                                    | measured on text, not on CT (§3)                                                                 |
| Frozen first, then LoRA, then full training                                                                              | our recommendation                                                                               |
| A rank of 16 on all matrices as the first attempt                                                                        | our recommendation, from habit and one small search                                              |

The first five rows were measured in one or two studies each. The row on 17 and 128 GB follows from the number of weights and holds for every model of that size. The memory of the scan is an estimate and changes with the number of tokens. That a low rank forgets less was measured on text, and for CT reports it is open. The last two rows are advice. They would change with one good experiment.

**To remember.** Write beside each setting of your plan whether it was measured, calculated, or taken over from habit. Spend your first trials on those from habit.

### The constructed hospital

**3,000 scans and one GPU with 48 GB.** The hospital first asks what is possible. Full training of 8 billion weights is not, as long as everything stays on the GPU. With 16 bytes for each weight, even a model of 3 billion would fill the GPU by itself . LoRA needs about 23 GB with recomputation and one scan at a time . This leaves room for the encoder.

> **Calculation.** Largest language model for full training on 48 GB: 48 GB ÷ 16 bytes = 3 billion parameters, before anything else is stored; 4 billion (Gemma 3): 3.88 × 16 = 62 GB

> **Calculation.** LoRA on the hospital’s GPU: States at rank 16: 16.7 GB. One scan with recomputation: 5.7 GB. Scores: 0.3 GB; Together 23 of 48 GB. The rest is for the encoder, the projector, and temporary values

The hospital then divides its patients. Of the 3,000 scans, 400 are kept as a validation set for all choices and 400 for one final test. No patient appears in two parts. The remaining 2,200 are used for training. This is more than the 1,287 cases on which freezing was best, and more than the 328 persons on whom a further stage with LoRA helped . Neither number tells the hospital which regime will win.

> **Calculation.** Persons for training in Brain3D: 70% of 468 = 328

It proceeds in four steps, which are our advice.

1.  **Start from a system that has already been trained on CT**, if the licence permits it (see Lecture 5.1). The own scans then only have to teach the differences. With a language model that has never received a CT, 2,200 reports have to teach everything.
2.  **Train the projector alone** and score the system. This is the first candidate.
3.  **Add LoRA** with rank 16 on all matrices, at three learning rates. Score after every pass over the data and keep the best state on the validation set. Train the system of step 2 further for the same number of steps, with the language model still frozen and with three learning rates as well, so that a gain by longer training is not taken for a gain by LoRA. Repeat both with three seeds.
4.  **Compare** both on the final test set. Before the test, the hospital states how much more LoRA has to find and how many additional serious errors it would tolerate. LoRA is accepted if the differences on the same patients, with their intervals, meet these limits (see Lecture 1.3 §4), and if it does not lose the old abilities that the hospital needs (§3).

What would change the advice? With 20,000 or more own reports, we would plan the time for LoRA from the beginning. U-VLM and ULTRA-VLM found it close to full training on data of this size, and we found no reports by a frozen model that reads visual tokens on so many scans. CLarGen, whose frozen model reads predicted findings as text, is a different design (see Lecture 3.3). If the aim is mainly the style of the hospital, LoRA has a good case even with few reports, because a frozen model can take on a style only through the projector. If a large computer is available and many tasks have to be learned at once, as in NV-Reason-CT, full training is reasonable. All three statements are our judgement.

The regimes also differ in what they do to the data of patients. A model that has seen the same report many times may later repeat it. For general models this has been tested. The makers of Gemma 3 state that language models can produce near copies of their training text [Team et al. 2025, Section 6 Memorization and Privacy]. For models trained on hospital reports we found no such test. A frozen language model cannot store reports in its weights, although the projector is still trained on them. The hospital should remove names and dates from the reports before the training and check the finished model for copied passages before anyone outside receives it.

**To remember.** Let each addition prove itself against the simpler system, trained for the same number of steps. Otherwise you measure the additional training as well.

### Statements that a paper should contain

The comparisons of §4 were hard to read because settings were missing. A paper or an internal report on fine-tuning should state at least the following.

- The trained parts, the rank, $\alpha$, the matrices with an addition, and the number of trained weights.
- The learning rate of each part, its course, and for which model and data it was searched.
- The number of patients, scans, passes over the data, and scans in each step.
- How the final state was chosen, and on which patients.
- The number of repetitions and the spread of the scores.
- The same system with a frozen language model, and the score with exchanged scans.
- A test of old abilities before and after the training.

**To remember.** Without its learning rates, a result on fine-tuning cannot be repeated. Without a frozen comparison, it does not show what training the language model added.

## 7. Summary

The published weights of a language model can be used in three ways. They can stay frozen behind a trained projector, receive small trained matrices (LoRA), or be trained as a whole. The three regimes differ in memory, in what they can learn, and in what they forget.

The memory can be calculated. A fixed weight takes 2 bytes and a trained one 16. For 8 billion parameters this gives 16 GB frozen, 17 GB with LoRA of rank 16, and 128 GB in full training. The intermediate results of a scan with 13,824 visual tokens come in addition, about 63 GB if they are kept and 6 GB if most are calculated twice. They are the same with LoRA on all matrices and in full training. A frozen model needs about 39 or 5 GB. LoRA therefore saves less than the published formula suggests as soon as the input is long.

On text, LoRA at usual ranks learned programming less well than full training and forgot less, and on mathematical tasks with answers the two were closer. On CT, three studies compare regimes, all with single trainings. With 1,287 mostly abdominal cases, the frozen model was best and full training worst. On CT-RATE, LoRA and full training were nearly equal. Three further studies scored one training before and after a stage with LoRA. On 468 persons with brain MRI the findings became much better. On abdominal CT the wording and the agreement in findings became better and a score of serious errors worse. Questions on CT-RATE gained nothing. From how many reports on LoRA is worth its training cannot be read from this.

Unsuitable settings may matter more than the regime. With settings searched for one language model, another failed equally in three trainings, with one pair of encoder and projector on abdominal scans, and the authors blame the settings. New parts, such as the matrices of LoRA, tolerate larger steps than pretrained weights.

For a hospital with a few thousand reports, we recommend an order that makes each gain visible: first the projector alone, then LoRA with a search for the rate against a frozen model trained for as long, and full training only with much more data and a large computer.

**To remember.** Decide before the training which score, which patients, and which old abilities will count. If the score is chosen afterwards, the choice of the score can decide which regime wins.

## 8. Open questions

We searched the held papers. The following questions remained open. Other publications may have answered them.

- **From how many reports on does LoRA beat the frozen model?** The two held results on few cases point in opposite directions (§4). No held study trained the same CT system with increasing numbers of reports in each regime. Studies with parts of the data exist for encoders only. For this lecture it is the most important missing experiment, and it needs no new data: CT-RATE could be cut to 1,000, 3,000, and 10,000 patients.
- **Is the result on AMOS-MM due to overfitting or to the learning rate?** Scores on the training cases and a separate search for full training would answer this.
- **What do CT report models forget?** For MedGemma 1.5 there are numbers on general knowledge, and for Lingshu on prescribed forms (§3). Both are general medical models. For a model trained mainly to report on CT we found none.
- **Do trained report models repeat the reports of patients?** We searched for tests of copied training text in models for reports and found none. The makers of general models have published such tests.
- **Can one model serve several hospitals with a pair of small matrices for each?** The method allows it. We found no study on CT reports.
- **Does training on weights in 4 bits harm the reports?** On text, the authors of the method found no loss, and a study on medical questions found mixed results (§2). We found no comparison on CT.

**To remember.** A hospital can approach the first question for its own system. Train both regimes on a quarter, on half, and on all of the reports, each with several seeds, and see whether the distance between them changes. With single trainings and the largest spread on chest CT, 0.015, a change below about 0.06 could be chance by our calculation.

## 9. Check yourself

**Explain**

1.  Why does a trained weight take eight times the memory of a fixed one?
2.  What do the matrices $A$ and $B$ of LoRA change in a model, and why is the finished model no larger?
3.  Why does LoRA on all matrices hardly help against the memory that a long input needs?

**Estimate**

4.  Gemma 3 with 4 billion parameters has 3.88 billion weights. How much memory do weights and training values take if it is frozen, and in full training?
5.  A matrix has 2,560 rows and 10,240 columns. How many numbers does LoRA train for it at rank 32, and which share of the matrix is this?
6.  Llama 3.1 8B is trained with LoRA of rank 64 on all matrices. How large are weights and training values?
7.  The hospital of §6 wants to process two scans of 13,824 tokens at once, with rank 16 and recomputation. How much memory is needed without the encoder?
8.  (Research) How much memory would the weights of attention between all pairs of tokens take for one layer with 32 heads and 14,138 tokens, in 16 bits? What follows for the program?

**Diagnose**

9.  Four language models reach an F1 of about 0.45 with the same settings. The fifth reaches 0.20 in three trainings. The settings had been searched with the first model. What do you suspect, and what do you do?
10. After the fine-tuning, the scores of wording have risen strongly, and the F1 of the findings has not changed. What has the model probably learned?
11. A report model answers the request “answer with yes or no” with a complete report. Before the fine-tuning it obeyed. What happened, and how could it have been noticed earlier?
12. (Research) A paper trains a frozen, a LoRA, and a full model, all with a learning rate of 0.0002. LoRA wins. What do you conclude?

**Decide**

13. A clinic has 800 chest CTs with reports and one GPU with 48 GB. Which regime do you try first, and what would convince you to go on to the next?
14. A group owns eight GPUs with 80 GB each and has 60,000 scans with reports. It wants to adapt a language model with 8 billion parameters. A colleague proposes LoRA “because full training does not fit”. Do you agree?

Answers

1.  Beside the weight itself in 16 bits (2 bytes), the training stores its gradient (2), a precise copy in 32 bits (4), and two running averages of the optimiser (4 and 4). This gives 16 bytes against 2 (§2 and the background).
2.  Their product is added to the fixed weight matrix. All changes are combinations of a few patterns, as many as the rank. After the training the product is calculated once and added to the weights, which keep their number (§1).
3.  The backward pass needs the intermediate results of every layer. Their size depends on the length of the input. Each small matrix needs the input of the matrix beside it, so they have to be kept or calculated again as in full training. Only a fixed matrix without an addition can do without its input (§2).
4.  Frozen: 3.88 × 2 = 7.8 GB. Full: 3.88 × 16 = 62 GB (§2).
5.  32 × (2,560 + 10,240) = 409,600 numbers. The matrix has 26.2 million, so the share is 1.6% (§1).
6.  81,920 × 64 × 32 layers = 168 million trained numbers. × 16 bytes = 2.7 GB. With the fixed weights 16.1 + 2.7 = 18.7 GB, calculated with unrounded values (§2).
7.  Weights and training values stay at 16.7 GB. The intermediate results double to 11.4 GB and the scores to 0.5 GB. Together about 29 GB. This fits into 48 GB if the encoder needs less than the rest (§2).
8.  32 × 14,138² × 2 bytes = 12.8 GB for one layer, and 409 GB for all 32. The program must not store them. It has to calculate them in blocks and again in the backward pass (§2).
9.  A setting that does not suit the fifth model, most likely the learning rate, or a fault in the way it is connected, such as its request format. Equal failure in three repetitions speaks against neither. Check the format and the course of the loss. Then search the rate for this model, for example three and ten times lower and, if the loss hardly falls, also higher, and compare again (§5).
10. Mostly the way of writing of the reports. Look at the F1 of each finding as well, since gains and losses can cancel in the mean. Whether it reads the scan better can be tested with exchanged scans and with a count of serious errors, as in the study on Jolia (§4).
11. It has forgotten how to follow a form, probably because the training contained only one kind of request. Some requests with a prescribed form, answered before and after the training, would have shown it. Lecture 4.1 discusses mixed training data (§3).
12. That LoRA wins at this rate. Full training often needs a lower one, about a tenth in the comparison on text. Without a search for each regime, the order remains open (§5).
13. The frozen language model with a trained projector, if possible from a system that already knows CT. The reason is not the small number of cases, on which the studies disagree. This system arises first in any case, and it is needed for the comparison. LoRA would have to find more on patients who were not used, in several repetitions, without more additional serious errors than the clinic has set as its limit, and against a frozen system trained for as many steps. With 800 scans, overfitting is likely, so the state has to be chosen on a validation set (§6).
14. Not with this reason. Divided among eight GPUs, full training of 8 billion weights needs 16 GB on each for weights and training values, and the scan adds 6 GB with recomputation. Both regimes fit. On CT-RATE neither was clearly better. LoRA may still be chosen because it needs less memory and forgot less in tests on text, or both can be compared (§2, §4).

## 10. Limits of the evidence

- **Calculated.** The memory of weights and training values follows from the structure of the model and is certain up to the choice of the program. The intermediate results are an estimate. They have the size that a published formula gives, and they were not measured by us. A program may store more than this, in every regime. The encoder, the projector, and temporary values are missing.
- **Measured once on CT.** Every comparison of regimes on CT rests on one training for each setting, as far as the papers say. None gives an interval for the difference. The stages of Jolia, ORCA, and Brain3D also differ in the length of the training. A difference of 0.01 must not be interpreted.
- **Mixed conditions.** In the study on AMOS-MM, most cases show the abdomen, and neither the settings of LoRA nor the choice of the final state are described. In U-VLM both regimes of the large language model worked poorly on the chest. Brain3D concerns magnetic resonance images of the brain with reports of a fixed pattern.
- **Same collections.** All tests used patients from the collections of the training data. Whether one regime transfers better to another hospital is unknown.
- **Transferred from text.** The statements on forgetting, on the rank, and on rates that differ tenfold come from experiments with programs and mathematics.

The lecture leaves out penalties that hold weights near their old values and the mixing of old and new data, which belong to Lecture 4.1. Training by rewards is the subject of Lecture 4.2.

Table of evidence

| Result                                                                         | Source                                                                       | Kind of evidence                                  | Cases and conditions                                                                                                                                                                 |
|:-------------------------------------------------------------------------------|:-----------------------------------------------------------------------------|:--------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 16.1, 16.7, and 128.5 GB                                                       | our calculation from (Grattafiori et al. 2024) and (Rajbhandari et al. 2019) | calculated                                        | Llama 3.1 8B, LoRA of rank 16 on all matrices, without the scan                                                                                                                      |
| 63 and 5.7 GB for one scan, frozen 39 and 4.9 GB                               | our calculation, first value of the size given by (Korthikanti et al. 2022)  | estimated                                         | 14,138 tokens, LoRA on all matrices or full training, attention calculated in blocks                                                                                                 |
| Memory 40 and 15% lower, speed 15% lower with LoRA                             | (Biderman et al. 2024)                                                       | measured, published study                         | text, 7 billion parameters, eight GPUs, small and large batches                                                                                                                      |
| GREEN 0.366, 0.336, 0.321, and 0.271                                           | (Baharoon et al. 2025)                                                       | conference article, single trainings              | 1,287 training and 400 test cases, chest findings in 30.3%, 150 passes                                                                                                               |
| Macro F1, differences of 0.007 to 0.012 between LoRA and full, both directions | (Shi et al. 2026)                                                            | preprint, single trainings, side result           | CT-RATE and 9,262 abdominal scans, 384 visual tokens, findings read by RadBERT on the chest and by a language model on the abdomen [Shi et al. 2026, Section 3.1 Datasets and Setup] |
| Macro F1 0.591 and 0.602                                                       | (Yu et al. 2026)                                                             | preprint, single trainings, side result           | trained on 80,590 volumes, tested on the 3,039 volumes of the CT-RATE validation set, findings read by RadBERT [Yu et al. 2026, Section 4.2 Metrics]                                 |
| RadGraph F1 0.244 to 0.317, CRIMSON −0.010 to −0.194                           | (Khlaut et al. 2026a)                                                        | preprint, stages of unequal length and data       | abdominal scans of the Merlin data set                                                                                                                                               |
| F1 of pathological findings 0.711 to 0.951, CIDEr 0.504 to 0.293               | (Barone et al. 2026)                                                         | preprint, authors’ own model, consecutive stages  | brain MRI, 468 persons, 20% of them for the test, findings read by fixed rules [Barone et al. 2026, IV-D Evaluation Metrics], average of the F1 not stated                           |
| No gain by LoRA in the second stage                                            | (Liang et al. 2026c)                                                         | preprint, statement and a curve                   | questions on CT-RATE                                                                                                                                                                 |
| Macro F1 0.205 against 0.442 to 0.495                                          | (Suprijadi et al. 2026)                                                      | preprint, three trainings each                    | abdominal scans, validation set of 1,000 cases                                                                                                                                       |
| MMLU Pro: 43.6, 39.1, and 33.8% right                                          | (Sellergren et al. 2026)                                                     | report of the maker                               | 4 billion parameters, general questions as text                                                                                                                                      |
| Prescribed forms kept: 99.8 and 80.4%, 79.3 and 82.6%, 27.4% in total          | (Yuan et al. 2026b)                                                          | preprint, test by the makers of a competing model | 900 requests, Qwen2.5-VL and Lingshu with 7 and 32 billion parameters, MedGemma 1.5                                                                                                  |
| Accuracy 28.1% before and 0% after training the encoder and projector          | (Fang et al. 2026)                                                           | preprint, single trainings                        | presence of findings, chest CT, language model frozen, before training on the questions                                                                                              |
| Rank 16 better than 8 and 32                                                   | (Chen et al. 2026a)                                                          | preprint, single trainings                        | questions on CT slices with tumours, 5% of the training data                                                                                                                         |

**To remember.** If you cite a number of this lecture, cite three conditions with it: the part of the body, the number of trainings, and whether the compared models were trained for equally long.

## Further reading

- Hu et al. (2021): *LoRA*, the original method, with the reasons for a low rank (Hu et al. 2021).
- Biderman et al. (2024): *LoRA Learns Less and Forgets Less*, the most careful comparison with full training, and measurements of memory and speed (Biderman et al. 2024).
- Dettmers et al. (2023): *QLoRA*, training beside weights in 4 bits (Dettmers et al. 2023).
- Baharoon et al. (2025): *Exploring the Design Space of 3D MLLMs for CT Report Generation*, with the comparison on 1,287 cases (Baharoon et al. 2025).
- Yu et al. (2026): *ULTRA*. Its Table 8 compares LoRA and full training on CT-RATE (Yu et al. 2026).
- Barone et al. (2026): *Brain3D*, a gain after a stage with LoRA on few cases outside CT (Barone et al. 2026).
- Shi et al. (2026): *U-VLM*, with four pairs of LoRA and full training (Shi et al. 2026).
- Suprijadi et al. (2026): *Resolution Meets Reduction*, on settings that fail after a transfer (Suprijadi et al. 2026).
- Rajbhandari et al. (2019): *ZeRO*, for the count of 16 bytes and the division among GPUs (Rajbhandari et al. 2019).
- Shuttleworth et al. (2024): on the different changes made by LoRA and full training (Shuttleworth et al. 2024).

## References

- Baharoon et al. 2025. ReXGroundingCT: A 3D Chest CT Dataset for Segmentation of Findings from Free-Text Reports. https://arxiv.org/abs/2507.22030
- Bai et al. 2024. M3D: Advancing 3D Medical Image Analysis with Multi-Modal Large Language Models. https://arxiv.org/abs/2404.00578
- Barone et al. 2026. Brain3D: Brain Report Automation via Inflated Vision Transformers in 3D. https://arxiv.org/abs/2602.22098
- Biderman et al. 2024. LoRA Learns Less and Forgets Less. https://arxiv.org/abs/2405.09673
- Blankemeier et al. 2024. Merlin: A Computed Tomography Vision-Language Foundation Model and Dataset. https://arxiv.org/abs/2406.06512
- Bumgardner et al. 2026. Curriculum-Driven 3D CT Report Generation via Language-Free Visual Grafting and Zone-Constrained Compression. https://arxiv.org/abs/2603.23308
- Chen et al. 2016. Training Deep Nets with Sublinear Memory Cost. https://arxiv.org/abs/1604.06174
- Chen et al. 2025 (Dia-LLaMA). Dia-LLaMA: Towards Large Language Model-driven CT Report Generation. https://papers.miccai.org/miccai-2025/paper/3319_paper.pdf
- Chen et al. 2026a. DeepTumorVQA: A Hierarchical 3D CT Benchmark for Stage-Wise Evaluation of Medical VLMs and Tool-Augmented Agents. https://arxiv.org/abs/2605.09679
- Dao et al. 2022. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. https://arxiv.org/abs/2205.14135
- Dettmers et al. 2023. QLoRA: Efficient Finetuning of Quantized LLMs. https://arxiv.org/abs/2305.14314
- Fang et al. 2026. Photon: Speedup Volume Understanding with Efficient Multimodal Large Language Models. https://arxiv.org/abs/2603.25155
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Hamamci et al. 2024b. Generalist Foundation Models from a Multimodal Dataset for 3D Computed Tomography. https://arxiv.org/abs/2403.17834
- Hu et al. 2021. LoRA: Low-Rank Adaptation of Large Language Models. https://arxiv.org/abs/2106.09685
- Khlaut et al. 2026a. Jolia: Concept-Level Vision-Language Alignment for 3D CT Contrastive Learning. https://arxiv.org/abs/2606.24570
- Korthikanti et al. 2022. Reducing Activation Recomputation in Large Transformer Models. https://arxiv.org/abs/2205.05198
- Liang et al. 2026b. When Do Cheap Probes Predict Expensive Training? Probing 3D-CT Encoders for Text Generation. https://arxiv.org/abs/2607.22771
- Liang et al. 2026c. ORCA: ORgan-Centroid Aggregation for Training-Free 3D CT Visual Token Compression. https://arxiv.org/abs/2608.00345
- Liu et al. 2023a. Visual Instruction Tuning. https://arxiv.org/abs/2304.08485
- Liu et al. 2024b. DoRA: Weight-Decomposed Low-Rank Adaptation. https://arxiv.org/abs/2402.09353
- Maye-Lasserre et al. 2026. Generating Reports or Repeating Templates? Measuring and Mitigating Template Collapse in 3D CT Report Generation. https://arxiv.org/abs/2605.30984
- Myronenko et al. 2026. NV-Reason-CT: 3D Visual Language Model for CT Analysis. https://arxiv.org/abs/2609.27511
- Rajbhandari et al. 2019. ZeRO: Memory Optimizations Toward Training Trillion Parameter Models. https://arxiv.org/abs/1910.02054
- Sellergren et al. 2026. MedGemma 1.5 Technical Report. https://arxiv.org/abs/2604.05081
- Shi et al. 2026. U-VLM: Hierarchical Vision Language Modeling for Report Generation. https://arxiv.org/abs/2603.00479
- Shukla et al. 2026 (MLMI). A Unified 3D Vision-Language Framework for Structured Multi-Study Volumetric Report Generation. https://papers.miccai.org/miccai-2026-sat/paper/MLMI_016.pdf
- Shuttleworth et al. 2024. LoRA vs Full Fine-tuning: An Illusion of Equivalence. https://arxiv.org/abs/2410.21228
- Suprijadi et al. 2026. Resolution Meets Reduction: Efficient Visual Context for 3D Radiology Report Generation. https://arxiv.org/abs/2608.08713
- Team et al. 2025. Gemma 3 Technical Report. https://arxiv.org/abs/2503.19786
- Twagirayezu and Mitra 2026. The Effect of Quantization on Clinical Benchmarks: Accuracy and Safety Across Model Families. https://arxiv.org/abs/2609.22216
- Wang et al. 2026a. Enhancing Fine-Grained Spatial Grounding in 3D CT Report Generation via Discriminative Guidance. https://arxiv.org/abs/2604.10437
- Wang et al. 2026h. Decompose and Describe: Narrowing the Diagnosis-to-Report Gap in 3D CT Report Generation. https://arxiv.org/abs/2611.30458
- Xin et al. 2025. Med3DVLM: An Efficient Vision-Language Model for 3D Medical Image Analysis. https://arxiv.org/abs/2503.20047
- Yu et al. 2026. ULTRA: A Unified Lifted Transformer for 3D CT Vision-Language Pretraining with 2D X-rays. https://arxiv.org/abs/2612.00288
- Yuan et al. 2026b. ClinFusion: A Vision-Centric Multimodal LLM System for Holistic Medical Understanding. https://arxiv.org/abs/2607.24743
- Zhu et al. 2026b. CT-Bench: A Benchmark for Multimodal Lesion Understanding in Computed Tomography. https://arxiv.org/abs/2602.14879
