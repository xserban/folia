# Training on Several GPUs

Source: https://xserban.github.io/folia/ct-vlm/posts/p4-5-production/ · Version 0.28 (2026-12-28) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Myronenko et al. 2026, Section 3.9 Training and implementation details], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains what a training step on whole CT scans needs in memory and time, and when a second graphics processor (GPU) helps. The lecture assumes Lecture 2.4 on the memory of a language model in use and Lecture 3.2 on the choice between a frozen model, LoRA, and full training. The use of a finished system in a hospital is the subject of Lecture 5.2.*

## Introduction

Without compression, one chest CT gives the language model of our example 13,824 visual tokens. A report has about 250 words or parts of words. Training on this pair is therefore almost entirely the processing of the scan, and the first attempt often ends with the message that the memory of the graphics processor (GPU) is full. The usual advice is to take more GPUs. This lecture asks when that advice is right.

Memory is only one of the limits. A GPU can also stand idle because the next scan has not been read and prepared in time. Or everything fits and runs, and the training simply takes too many days. More GPUs help against the third limit, sometimes against the first, and not against the second as long as the same processors prepare the scans.

The order of the lecture follows from this. It begins with trainings that fit on one GPU, because a small group should know them before it buys or borrows more. It then follows a scan from the disk through one step of training, and adds further GPUs only where one is not enough.

**Running example.** The constructed hospital of this series has about 3,000 chest CTs with reports, of which 2,200 are used for training, and one GPU with 48 GB. Its language model is Llama 3.1 with 8 billion parameters. Lecture 3.2 recommended a frozen language model with a trained projector first, then LoRA, a small trained addition beside the frozen weights. Lecture 4.1 §6 estimated that one training takes about 12 hours and the whole plan of 11 trainings about 6 days. Here the hospital asks whether a second GPU would be worth its price. Beside it stands a second constructed case, a group that wants to train all 8 billion weights and has eight GPUs.

**Outline.** The background describes one step of training and the way in which several GPUs work together. §1 presents set-ups for one GPU. §2 compares the time to load a scan with the time of a step. §3 contains the main calculation, the memory of one step, from everything stored down to what is really needed. §4 divides the work among GPUs and says for each method what is divided and what is sent. §5 treats the sampling of reports during reinforcement learning. §6 brings the results together in a decision about the second GPU.

**To remember.** Before asking for more GPUs, find out which limit the training has reached: the memory, the loading of the scans, or the days that remain. Each has a different remedy.

## Background

**In short.** A training step computes a prediction, compares it with the report, and works backwards to find how each trained weight should change. The way back needs numbers from the way forward, so they must be kept. With several GPUs, each usually works on its own scans, and they exchange what they have learned after each step.

### One step of training

A step has three parts. In the *forward pass*, the scan and the text run through all layers, and the model predicts each word of the report. The error of this prediction is the loss. In the *backward pass*, the calculation runs through the layers in reverse and finds the *gradient*, one number for each trained weight that says how the loss reacts to it. In the *update*, an optimiser changes the weights a little. The usual one, Adam, keeps two running averages for each trained weight.

The backward pass needs values that the forward pass has produced, for example the input of each trained matrix. These values are called intermediate results here. Papers call them activations. Their number grows with the length of the input, whereas the number of weights does not. For a sentence they hardly matter. For a whole CT they can exceed the weights.

The memory of a training step thus has two parts that behave differently.

- **Weights and training values.** A fixed weight takes 2 bytes. A trained weight takes 16, because its gradient, a precise copy, and the two averages are stored with it (see Lecture 3.2, background).
- **Intermediate results.** They are created anew for each scan and grow with the number of tokens, layers, and scans.

Several scans that lead to one common update form a batch. They need not be in memory at the same time. With gradient accumulation, a GPU processes one scan after the other, adds up the gradients, and updates the weights only at the end. NV-Reason-CT, whose language model receives all 13,824 visual tokens, was trained with one scan at a time on each GPU and two accumulated steps [Myronenko et al. 2026, Section 3.9 Training and implementation details]. The size of the batch is therefore no reason for a larger memory in the training of a language model. For the contrastive training of an encoder this is different, because there the scans of a batch are compared with each other (see Lecture 1.2).

**To remember.** The backward pass is the reason why training a model needs more memory than using the same model. It can work only with values that were kept or that are calculated again.

### Several GPUs

Each GPU has its own memory. It cannot use a value in the memory of another GPU until this value has been sent. Dividing a training therefore always raises two questions: what does each GPU hold, and what must be sent in each step?

The simplest division gives each GPU a full copy of the model and a different scan. After the backward pass, the gradients are summed over all GPUs, and each receives the sum. This operation is called all-reduce. All copies then make the same update and stay equal. Between the GPUs of one server such sums run over special connections. For the H100 SXM, the version for such servers, the data sheet of the maker gives 900 GB per second over these and 128 GB per second over the general bus of the computer [NVIDIA H100 GPU, Product Specifications]. These are largest possible values, and they count both directions together.

**To remember.** For every way of dividing a training, name what each GPU holds and what it has to send.

### How this lecture counts

Memory is given in GB, that is, in billions of bytes. Some papers and programs use GiB, which are 7% larger. For every number the text says whether we calculated it or somebody measured it. *A calculated memory is a lower limit.* It contains the values that the method needs. A real program adds temporary values, copies for sending, and reserved space that it does not use at the moment. §3 shows with three measured cases how far apart both can lie.

**To remember.** Weights and training values have a fixed size. Intermediate results grow with the length of the input. Always ask first which of the two fills the memory, because the remedies differ.

## 1. Training on one GPU

**In short.** Much can be trained on a single GPU. If the vision encoder stays frozen, its output can be calculated once and stored, and small models on top of it train in minutes or hours. A frozen language model with a trained projector and a language model with LoRA both fit on one GPU with 48 GB by our calculation, if most intermediate results are calculated twice. Full training of 8 billion weights does not fit if all its training values, 16 bytes for each weight, stay on the GPU.

### Stored features

A frozen encoder gives the same output for the same input. If the scan is always prepared in the same way, the encoder needs to run only once for each scan. Its output, the features, is written to disk, and every later training reads the features instead of the scan. The encoder then occupies no memory during the training, and neither its calculation nor the preparation of the scan is repeated.

One study shows how far this goes. CLarGen writes a report by first finding similar earlier reports and then giving them to a frozen language model. It works on image features calculated in advance [Maye-Lasserre et al. 2026, A.7 Computational Cost], and only about 10,000 parameters are trained [Maye-Lasserre et al. 2026, A.7 Computational Cost]. The training needs no large computer. In use, the frozen language model decides about the memory. The authors report a peak of about 90 GB on one H100 for the unreduced language model with 27 billion parameters, and about 15 GB for the same model in 4 bits [Maye-Lasserre et al. 2026, A.7 Computational Cost]. They call the 90 GB a property of their set-up and not a requirement, and their repository gives about 55 GB in 16 bits [ai-med/CLarGen, 1. Generate reports]. Whether the reports stay as good in 4 bits is not stated there. With the image features ready, a report took 1.5 seconds on average on one H100 [Maye-Lasserre et al. 2026, A.7 Computational Cost]. A system that is small to train can need far more memory in use than in training.

Another study trained only a linear head with 0.65 million parameters, on chest and on abdominal CT [Durugöl et al. 2026, Section 1 Introduction], on tokens of a frozen encoder. Storing the tokens took about 7 GPU hours, once for all variants, and each training about one hour on one H200 [Durugöl et al. 2026, Section 4 Experiments]. A language model can be added to stored features too. In one study, the features of a frozen encoder were calculated in advance [Shukla et al. 2026 (MLMI), Section 3 Experimental Setup], and two A40 trained the projectors and LoRA [Shukla et al. 2026 (MLMI), Section 3 Experimental Setup] for language models with 7 and 8 billion parameters. The scans were CT and MRI of several body regions. The paper states neither the hours nor the memory. The makers of MedGemma, which reads single images of 896 × 896 pixels [Sellergren et al. 2025, Section 2.2 Modeling Methodology, ‘2.2.1 Modeling Architecture and Training Infrastructur…], also stored visual tokens in advance to save memory [Sellergren et al. 2025, Section 2.2 Modeling Methodology, ‘2.2.1 Modeling Architecture and Training Infrastructur…].

**The hospital’s features.** An encoder of the kind used by NV-Reason-CT gives 13,824 tokens with 864 numbers each. Stored in 16 bits, one scan takes 24 MB, and the 2,200 training scans take 53 GB on disk . This fits on any current disk. For another encoder, 2.6 seconds per volume on an A100 [Sun et al. 2026, Appendix H Implementation and reproducibility, ‘Hardware and runtime’] were measured. At this speed all scans would be encoded in about one and a half hours , if the preparation of the scans keeps up (§2). The old examples that Lecture 4.1 §6 adds need further space and time.

> **Calculation.** Stored features of the hospital: One scan: 13,824 tokens × 864 numbers × 2 bytes = 23.9 MB; 2,200 scans × 23.9 MB = 53 GB

> **Calculation.** Time to encode all scans once: 2,200 scans × 2.6 seconds = 95 minutes

Stored features have a price. The encoder can no longer learn. Random changes of the image, such as small shifts and rotations, are lost, unless several versions of each scan are stored. And if the preparation of the scans is changed, all features have to be calculated again. NV-Reason-CT trained its encoder together with the language model (see Lecture 3.2 §1), so this shortcut was closed to it.

**To remember.** If the encoder stays frozen and the scans are always prepared in the same way, calculate its output once and store it.

### Frozen language model, LoRA, and full training

The next larger set-ups contain a language model. The gradient has to pass through it to reach the projector, even if none of its weights is trained. The language model must therefore be in memory with its intermediate results. The table repeats the values of Lecture 3.2 §2 for one scan at a time.

| What is trained                  | Weights and training values | With one scan, results kept | With one scan, results calculated twice |
|:---------------------------------|----------------------------:|----------------------------:|----------------------------------------:|
| Small model on stored features   |              far below 1 GB |        depends on the model |                              not needed |
| Projector, language model frozen |                     16.1 GB |                       55 GB |                                   21 GB |
| LoRA, rank 16, on all matrices   |                     16.7 GB |                       80 GB |                                   23 GB |
| All 8 billion weights            |                    128.5 GB |                      192 GB |                                  134 GB |

All values are calculated by us for Llama 3.1 8B, without the encoder, the projector, and temporary values. Both columns with a scan assume attention in blocks. Without it, 409 GB more would be stored in the first of the two. The last column also assumes recomputation. §3 explains both. With it, the GPU of the hospital can hold the frozen model and LoRA, and about half of its memory remains for the rest. With all training values on the GPU, full training needs a single GPU with far more than 134 GB, such as the B200, for which one paper gives 180 GB [Liang et al. 2026c, A.3 Implementation details, ‘Hardware’] and another 192 [Liang et al. 2026b, C.2 Implementation details], or several GPUs.

Two more changes make the training smaller. Fewer visual tokens shorten the input (see Lecture 2.1), and storing the fixed weights in 4 bits reduces the 16 GB to about 6 (see Lecture 3.2 §2). Both may affect the reports and need a comparison.

What groups with one to four GPUs have trained

The list shows what was possible. It is no ranking. The systems differ in the number of visual tokens, the size of the language model, the passes over the data, and the type of GPU, and the reported hours sometimes include the evaluation. From these numbers no speed can be derived for another system. All values are statements of the authors about chest CT, if nothing else is noted.

- **CT2Rep**, an early transformer without a pretrained language model: one A100, one week, 20 passes [Hamamci et al. 2024a, Section 3.3 Implementation Details] over 49,138 volumes.
- **Dia-LLaMA**, a language model with 7 billion parameters and LoRA: two RTX 3090, about 16 hours for 2,000 steps [Chen et al. 2024b, Section 3.2 Implementation details], with recomputation and with the training values divided. The later conference version gives 20 passes and the same hours [Chen et al. 2025 (Dia-LLaMA), Section 3.2 Implementation details].
- **Reg2RG**, 7 billion parameters with LoRA and 32 visual tokens for the whole scan and 32 for each region [Chen et al. 2024g, IV-B Implementation Details and Baselines]: two RTX 4090, 48 hours for 6 passes [Chen et al. 2024g, IV-B Implementation Details and Baselines].
- **MonteRET**, LoRA of rank 8: one A100 with 80 GB, about 40 hours [Lin et al. 2026b, S2 Training Configuration and Hyperparameters] for the part that writes the report. Another part, which aligns images and text, took about 24 hours [Lin et al. 2026b, S2 Training Configuration and Hyperparameters] in addition.
- **U-VLM**, on chest and abdominal CT [Shi et al. 2026, Section 3.1 Datasets and Setup], which also trained a language model with 4 billion parameters in full: one A100 with 80 GB, two scans at a time [Shi et al. 2026, Section 3.1 Datasets and Setup]. The hours are not stated (Shi et al. 2026).
- **The study of Liang and others on encoders**: language models with up to 70 billion parameters, LoRA, and recomputation on one B200 [Liang et al. 2026b, C.2 Implementation details]. With one encoder, report generation took 10.7 GPU hours including the evaluation [Liang et al. 2026b, Section 5.7 Cost].
- **ORGANIC-3D**, 144 visual tokens and LoRA of rank 32 on 4 billion parameters: four B200, 10,000 steps with 4 scans on each, 4.4 hours [Liu et al. 2026b, Section 4.2 Implementation details and baselines, ‘Training’], for scans of chest and abdomen. These hours are those of the language model. The training of the encoder took 22 hours on four H100 [Liu et al. 2026b, Section 4.2 Implementation details and baselines, ‘Training’] in addition.
- **DCP-PD**, LoRA of rank 128 on 8 billion parameters: four H200, about 1 hour for the projector and 7 hours for LoRA [Wang et al. 2026a, Appendix 0.B Training and Implementation Details, ‘0.B.2 Training and Implementation Deta…].
- **The system with stored features** named above: LoRA of rank 16, 3 passes [Shukla et al. 2026 (MLMI), Section 3 Experimental Setup] on two A40, after one pass for the projectors.
- **DeepTumorVQA**, questions on slices of mostly abdominal scans, 4 billion parameters with LoRA of rank 16: four A5000, about 12 hours for 3 passes [Chen et al. 2026a, e.3 2D LoRA Finetuning Details, ‘Hardware requirements and compute time’].

**To remember.** Do not conclude from small published trainings that a whole CT fits at full length. Where the list gives the number of visual tokens, it is far below the 13,824 of our example. Compare the number of tokens before the number of GPUs.

**To remember.** Begin with stored features and a frozen language model. A step to a larger set-up has to show a gain against this one, on patients who were not used for training.

## 2. Loading the scans

**In short.** Before a scan reaches the GPU, the processor of the computer has to read, unpack, and resample it. In one hospital this took 7.6 seconds for a chest CT. A step of training with a language model takes about 5 seconds on the hospital’s GPU by our estimate. This estimate assumes 40% of the nominal speed. With one loading process, the GPU would then wait almost a third of the time. Two processes, or scans prepared in advance, remove the waiting. On a slower GPU one process can be enough.

### Loading time against step time

Several things happen before the first layer sees a scan. The file is read from the disk and unpacked. Its values are converted and limited, the volume is resampled to the common grid, cut or padded, and sent to the GPU. Lecture 1.1 explains these steps. Almost all of them run on the ordinary processor of the computer and not on the GPU.

This work can overlap with the training. While the GPU works on one scan, a separate process prepares the next. Whether the GPU ever waits depends on two times. Let $t_{\text{load}}$ be the time that one process needs to prepare a scan, and $t_{\text{step}}$ the time that the GPU needs for a step with this scan. With $n$ processes, the GPU does not wait if

$$
n \ge \frac{t_{\text{load}}}{t_{\text{step}}}.
$$

Otherwise a new scan arrives only every $t_{\text{load}}/n$ seconds, and the GPU works for the share $n\,t_{\text{step}}/t_{\text{load}}$ of the time. A faster GPU makes $t_{\text{step}}$ smaller and does not shorten the training at all if the loading was the limit already.

For $t_{\text{load}}$ the held papers, which are the publications collected for this series, give two measurements that cover the whole handling of a file. Neither comes from a training.

- **7.6 seconds.** At one hospital, the preparation of a chest CT for a model in use took 7.60 seconds (median) [Zhuang et al. 2026, Table 42]. This includes reading the file, resampling to 3 × 1 × 1 mm, limiting the values, cutting or padding, and the transfer to the GPU [Zhuang et al. 2026, Table 42]. The files were compressed, with 310 slices in the median [Zhuang et al. 2026, Table 41].
- **3 to 4 seconds.** This number is from the evaluation of programs that call tools to answer questions about mostly abdominal scans. It holds for reading and processing one file at its original resolution from a fast disk [Chen et al. 2026a, Appendix f Agent Tool Cache Pre-computation, ‘Why pre-computation is needed’]. The file may be a scan or an outline of an organ. It is not the time to prepare a scan for training.

We calculate with 7.6 seconds, because this value covers the whole preparation of a chest CT. On another computer, with other files or another grid, it will be different. A group should measure its own.

For $t_{\text{step}}$ we take the estimate of Lecture 4.1 §6. A step with one scan needs 784 trillion operations for a frozen language model or LoRA with recomputation. How fast a GPU calculates in practice is not known for this case. As in Lecture 2.4, we *assume* 40% of the speed in the data sheet. The held values for text models lie on both sides of it. In the training of Llama 3 with 405 billion parameters, 38 to 43% [Grattafiori et al. 2024, Table 4] were reached on thousands of H100. A text model with 1.2 billion parameters reached 30% on a single older GPU [Shoeybi et al. 2019, Section 1 Introduction]. Lecture 2.4 derives 24% for a small GPU in use. For a small group the share may therefore be lower than 40%. At 40%, the L40S with 48 GB reaches 147 trillion operations per second and needs 5.3 seconds for a step. At 24%, the share that Lecture 2.4 derives from a measurement, it would need 8.9 seconds.

**The hospital’s loader.** With one process, a scan arrives every 7.6 seconds, but a step takes only 5.3. The GPU waits 2.3 seconds for each scan, 30% of the time, and the 12-hour training becomes 5 hours longer . A second process removes the waiting. If the L40S reached only 24% of its nominal speed, a step would take 8.9 seconds, and one process would be enough. On an H100 SXM the same step takes about 2 seconds, and four processes are needed. For eight such GPUs, with LoRA on each, it is 32 .

> **Calculation.** Waiting time with one process: Step: 784 trillion operations ÷ 147 trillion per second = 5.3 seconds; 7.6 − 5.3 = 2.3 seconds for each scan, and 2.3 ÷ 7.6 = 30%; 8,250 draws × 2.3 seconds = 5 hours

> **Calculation.** Processes for each GPU: L40S: 7.6 ÷ 5.3 = 1.4, so 2; H100: 40% of 989 = 396 trillion operations per second, 784 ÷ 396 = 2.0 seconds, and 7.6 ÷ 2.0 = 3.8, so 4; Eight H100, LoRA: 8 × 4 = 32; Encoder alone, 0.18 seconds: 7.6 ÷ 0.18 = 42

Figure 1 shows the gaps that arise when too few processes run.

**Figure 1.** A GPU waits when too few processes prepare the scans. Each blue block is the preparation of one scan by one process (7.6 seconds, measured at one hospital). Each green block is one step on the GPU with a scan that is ready. The step time is our estimate at 40% of the nominal speed. *Try:* add a second process, then change to the faster GPU. Its steps are shorter, and the gaps return until four processes run. *Simplified:* all times are equal from scan to scan, and the processes do not hinder each other.

The ratio is much worse where the calculation on the GPU is short. The encoder in the first measurement needed only 0.18 seconds for a volume [Zhuang et al. 2026, Table 42] on an RTX 3090 Ti [Zhuang et al. 2026, Table 41], so preparation took 42 times as long. Whoever trains a small model on a frozen encoder without storing its output pays mostly for loading.

**To remember.** The slower of the two, loading or calculating, sets the speed of the training. By our estimate the hospital needs two loading processes, or only one if its GPU is clearly slower than assumed. A faster GPU needs more.

### Recognising and removing the waiting

A GPU that waits for data shows no error. The training is only slow. Two tests make the cause visible. The first is to train for some steps on one scan that is already in memory. If the steps become much shorter, the loading is the limit. The second is to double the number of loading processes. If the training becomes faster, there were too few.

The number of processes has a limit of its own, the main memory of the computer. A study on chest X-rays with outlines of organs gives an example. The outlines filled so much main memory that the authors call the number of processes the limit of their running time [Jonske et al. 2025, Compute overhead and training times]. Their computer had 800 GB [Jonske et al. 2025, Implementation Details], and they trained with two processes when outlines were used. They state that slightly more than 1 TB would allow four, with a running time comparable to that of the model without outlines [Jonske et al. 2025, Compute overhead and training times].

A company report describes a similar limit at a larger scale. When the developers of the X-ray model Harrison.Rad 1.5 changed to faster GPUs, this moved the bottleneck from calculation to data and memory [Mall et al. 2026, Section 1.1 Training Methodology, ‘1.1.1 Scaling Training to B200-Class Hardware’]. They give no numbers.

Three remedies are open to a small group. They are ordered by effort.

1.  **More processes.** This costs only processor cores and main memory.
2.  **Scans prepared in advance.** All steps that give the same result each time are done once, and the result is stored. Random changes of the image come afterwards, in every pass. The library MONAI offers this with storage on disk, which it recommends for 3D data [Cardoso et al. 2022, Section 2.7 Datasets and IO, ‘2.7.2 Extended dataset functionality’].
3.  **Stored features** (§1). Then the encoder drops out as well.

**Prepared scans of the hospital.** The scan as it comes from the scanner takes 168 MB. On the common grid of 192 × 192 × 192 voxels, in 16 bits, it takes 14 MB. The output of the encoder is larger again, 24 MB . All prepared training scans need 31 GB . Many computers can hold this even in main memory. One process prepares them all in 4.6 hours , about as long as the GPU would wait in a single training. After that, the loading should no longer limit the training.

> **Calculation.** Size of one scan in three forms: As it comes from the scanner: 512 × 512 × 320 numbers × 2 bytes = 168 MB; On the common grid: 192³ numbers × 2 bytes = 14.2 MB; After the encoder: 23.9 MB

> **Calculation.** Space for the prepared scans: 2,200 × 14.2 MB = 31 GB

> **Calculation.** Time to prepare all scans once with one process: 2,200 × 7.6 seconds = 4.6 hours

Stored files keep the state of the preparation at the time when they were written. If the preparation is changed later, they have to be written again. Lecture 1.1 §8 discusses checks for this.

**To remember.** Measure the time to prepare one scan and the time of one step. Their ratio is the smallest number of loading processes that each GPU needs, if the processes do not hinder each other. If the scans are the limit, a second GPU in the same computer only waits as well.

## 3. The memory of a training step

**In short.** If everything were stored, full training of a language model with 8 billion weights on one whole CT would need about 600 GB. Two thirds of this are attention weights, one number for every pair of tokens. Programs avoid storing them. Calculating most intermediate results twice removes most of what remains of the scan. What is left, 134 GB, consists almost only of weights and training values, and these can be divided among GPUs. On eight GPUs, each holds about 22 GB. Real programs need more than these calculated values.

### What is counted

The calculation follows one training step of Llama 3.1 8B with one whole CT. It begins with everything that the method could store and removes one part after the other. The assumptions are these.

- **The model.** 32 layers, vectors of 4,096 numbers, and a feed-forward part of 14,336 [Grattafiori et al. 2024, Table 3], and 8.03 billion weights in all.
- **The input.** One scan at a time on each GPU, with 14,138 tokens [Calculation: Tokens of one training example: 13,824 visual + 64 of the request + 250 of the report = 14,138]. The visual tokens are not compressed.
- **The number format.** 16 bits for weights, gradients, and intermediate results. 32 bits for the precise copy of each trained weight and the two averages of Adam, as in the usual mixed training [Rajbhandari et al. 2019, Section 3.1 Model States: Optimizer States, Gradients and Parameters].
- **The loss.** Only the 250 positions of the report receive scores.
- **Left out.** The vision encoder, the projector, temporary values, copies for sending, and space that a program reserves without using it.

**To remember.** A value for the memory means something only together with the number of tokens, the number format, and the parts that were left out.

### Four stages for full training

**Everything stored.** The weights with their training values take 128.5 GB . In the attention of each layer, every token is compared with every other, once in each of the 32 heads. If all these attention weights are stored for the backward pass, one layer needs 12.8 GB, and all layers need 409 GB . The other intermediate results, such as the queries, keys, and values and the numbers of the feed-forward part, take 63 GB . Lecture 3.2 §2 derives this value. The scores of the output layer add 0.3 GB . The sum is about 600 GB .

> **Calculation.** Weights and training values: Full: 8.03 billion × 16 bytes = 128.5 GB; LoRA, rank 16: 8.03 billion × 2 bytes + 41.9 million × 16 bytes = 16.7 GB

> **Calculation.** Weights of attention for one scan: One layer: 32 heads × 14,138 × 14,138 tokens × 2 bytes = 12.8 GB; 32 layers: 409 GB

> **Calculation.** Other intermediate results, all kept: 139,264 bytes for each token and layer × 14,138 tokens × 32 layers = 63 GB

> **Calculation.** Scores of the output layer: 250 positions × 128,256 entries × 8 bytes = 0.3 GB

> **Calculation.** Everything stored, full training: 128.5 + 409 + 63 + 0.3 = 601 GB

**Attention in blocks.** The attention weights are needed only to combine the values of the tokens. The method FlashAttention computes them block by block, uses them at once, and drops them. In the backward pass it calculates them again instead of storing them [Dao et al. 2022, Section 3.1 An Efficient Attention Algorithm With Tiling and Recomputation]. Apart from rounding, the result is the same attention. The authors found that this is even faster on a GPU, because less has to be read from its main memory. It leaves 192 GB . It should therefore be the first choice. Whether it is also faster on another GPU is shown by the time of a step. Without it, the attention weights of at least one layer, 12.8 GB, have to be present at a time, even with the recomputation described next. LoRA would then need about 35 in place of 23 GB . That could still run on 48 GB, but with little left for the encoder. It holds only if the program keeps the attention weights in 16 bits, as we count here. In 32 bits the step would need 48 GB, and nothing would be left for the encoder and the temporary values. Without recomputation, all 409 GB would be needed, and twice as much in 32 bits. The part grows with the square of the number of tokens, so it does not matter for short texts and is the largest of all for a CT.

> **Calculation.** Without the weights of attention: 128.5 + 63 + 0.3 = 192 GB

> **Calculation.** LoRA with stored attention weights of one layer: In 16 bits: 16.73 + 5.68 + 0.26 + 12.79 = 35.5 GB, in place of 22.7 GB; In 32 bits: 16.73 + 5.68 + 0.26 + 25.59 = 48.2 GB

**Recomputation.** The 63 GB can be reduced in the same spirit. With gradient checkpointing, only the input of each layer is kept in the forward pass. When the backward pass reaches a layer, the inside of this layer is calculated once more from the stored input [Chen et al. 2016, Section 4.1 General Methodology]. At any moment, only one layer is present in full. This leaves 5.7 GB . The whole step now needs 134 GB in full training and 23 GB with LoRA .

> **Calculation.** Intermediate results with recomputation: Input of every layer: 4,096 × 2 bytes × 14,138 × 32 = 3.7 GB; One layer in full: 139,264 bytes × 14,138 = 2.0 GB; Together 5.7 GB

> **Calculation.** With recomputation: Full: 128.5 + 5.7 + 0.3 = 134 GB; LoRA: 16.7 + 5.7 + 0.3 = 23 GB

**Division among GPUs.** Of the 134 GB, 128.5 are weights and training values. They do not depend on the scan. If eight GPUs each hold an eighth of them and each works on its own scan, every GPU needs 22 GB . To calculate a layer, a GPU must still collect the weights of this layer from the others for a moment. The memory is therefore the divided model plus the largest unit that is present in full [Zhao et al. 2023b, 3. System Design]. For this model the unit has 0.4 to 1.1 GB , with its gradient up to twice as much, which we do not add. §4 explains how the division works.

> **Calculation.** Divided among eight GPUs, on each: Weights and training values: 128.5 ÷ 8 = 16.1 GB; Own scan: 5.68 + 0.26 = 5.9 GB; Together 22 GB

> **Calculation.** Weights collected at one time: One layer: 218 million × 2 bytes = 0.4 GB; The input or the output table: 525 million × 2 bytes = 1.1 GB

Figure 2 compares the four stages.

**Figure 2.** Each measure removes a different part of the memory. One training step of Llama 3.1 8B with one whole CT, calculated. From top to bottom, each bar adds one measure to those above it. The dashed lines mark GPUs with 48 and 80 GB. *Try:* change from full training to LoRA, here on all matrices. The training values almost disappear, and the parts of the scan stay as they are. With recomputation, LoRA fits on one GPU. *Simplified:* the encoder, the projector, and temporary values are left out, and the scores of the output layer (0.3 GB) are not visible at this size.

**To remember.** For a whole CT, and if the number of GPUs is still open, the order of the measures follows from their price. Switch on attention in blocks first, because it calculates the same attention and was even faster in the tests of its authors. Recomputation costs time on the same GPU. Division costs more GPUs and helps only against the weights and training values. Whoever already has enough GPUs with enough memory can divide first and save the time of recomputation.

### The price of recomputation

Recomputation runs the forward pass twice. By our count of operations, a step becomes a third longer in full training and 45% longer with LoRA, where the backward pass is shorter . The authors of DeepTumorVQA give about 30% more training time for about half the memory [Chen et al. 2026a, e.3 2D LoRA Finetuning Details, ‘Gradient checkpointing and flash attention’]. They do not say how they found this value, and their own set-up did not fit without recomputation. For a large text model that recalculated whole layers, 39% [Korthikanti et al. 2022, Section 6.2 Execution Time per Layer] were measured. The same study kept the results that are expensive to calculate and recalculated only the others, and then lost 7% (Korthikanti et al. 2022). That selection removed mainly the attention weights, which attention in blocks avoids already.

> **Calculation.** Operations of a step with and without recomputation: LoRA: 784 against 2 × 193.9 + 3 × 50.6 = 540 trillion, +45%; Full: 4 × 193.9 + 4 × 50.6 = 978 against 3 × 193.9 + 3 × 50.6 = 734 trillion, +33%

The step time of 5.3 seconds in §2 includes the recomputation.

**To remember.** Plan for steps that are 33 to 45% longer with recomputation. For a whole CT, accept this on a GPU with 48 GB, and for LoRA also on one with 80 GB. Without it, a frozen language model needs 55 GB and LoRA 80 GB by our calculation.

### Calculated and measured memory

Three held studies show to a limited extent how far a real program is from such a calculation.

**The same language model in use.** The nearest case is not a training. The authors of ORCA ran Llama 3.1 8B in 16 bits with all 13,824 visual tokens, and the peak of the memory was 27.1 GB [Liang et al. 2026c, Table 8]. Weights and cache explain 17.9 GB of this (see Lecture 2.4 §1), or 66% . The paper does not say what the rest is. Temporary values and reserved space are likely. If a training step with LoRA needed the same 9 GB in addition, it would take about 32 GB in place of 23. Whether it does was not measured.

> **Calculation.** Calculated share of the measured memory in use: Weights and cache: 16.06 + 1.82 = 17.9 GB; 17.9 ÷ 27.1 = 66%

**A model on CT slices.** DeepTumorVQA reports the only measured training memory that we found in the held papers for a language model on CT. A model with 4 billion parameters was trained with LoRA of rank 16 on four GPUs with 24 GB each. With recomputation and attention in blocks, the peak was about 21 GB, and without recomputation the memory did not suffice [Chen et al. 2026a, e.3 2D LoRA Finetuning Details, ‘Hardware requirements and compute time’]. This cannot be placed beside our 23 GB. The model is half as large, and the input is not a volume but five axial slices side by side in one image of at most 512 × 512 pixels [Chen et al. 2026a, e.3 2D LoRA Finetuning Details, ‘Image preprocessing during training’], two such samples at a time [Chen et al. 2026a, e.3 2D LoRA Finetuning Details, ‘Training configuration and convergence’]. The scans show mostly organs of the abdomen.

The comparison is still useful in one direction. The weights and training values of this model take only about 8.4 GB . About 13 GB therefore went to everything else, for an input that is much shorter than a whole CT. The paper does not say to what. The vision encoder, scores calculated for all positions, and reserved space are possible causes. The passage also contains two statements that do not agree with its own numbers. It speaks of 3% free memory, although 21 of 24 GB leave 12.5%. And it says that more than 36 GB, for a single sample without both measures, make training impossible even with 48 GB [Chen et al. 2026a, e.3 2D LoRA Finetuning Details, ‘Gradient checkpointing and flash attention’]. For the memory we use only the measured peak.

> **Calculation.** Weights of the model in DeepTumorVQA: About 4 billion × 2 bytes = 8 GB; 26 million trained numbers × 16 bytes = 0.4 GB; Measured 21 − 8.4 = 13 GB for everything else

**Large text models.** The authors of ZeRO compared the largest model that should fit by their calculation with the largest that ran. On 64 GPUs with 32 GB each, 2 billion parameters should have fitted and 1.3 billion did. With the averages and the precise copies divided, it was 7.6 against 6.2 billion [Rajbhandari et al. 2019, Table 2]. That is 65 and 82% . Their calculation counted only the weights and training values, so a part of the difference is probably intermediate results. The authors themselves judge that the second pair matches [Rajbhandari et al. 2019, Table 2].

> **Calculation.** Measured against calculated size of the model: 1.3 ÷ 2 = 65%, and 6.2 ÷ 7.6 = 82%

**What follows for planning.** The calculation gives a lower limit. How much a real program needs in addition cannot be derived from these cases, because none of them is a training on a whole CT. For the frozen model (21 GB) and LoRA (23 GB), about half of the 48 GB remains for the encoder and the temporary values. The closer a calculated value comes to the size of the GPU, the more a test is needed before anything is bought.

**The vision encoder of the hospital.** If the encoder is frozen and its output is stored, it takes no memory during the training. If it is trained too, it can need as much as the language model. For one encoder on volumes of 480 × 480 × 240 voxels, a peak of 54.5 to 57.5 GiB was measured without recomputation [Yu et al. 2026, Table S6] for one volume, which is 59 to 62 GB . It was trained with LoRA in 32 bits. In that form it would not fit on the hospital’s GPU, even without a language model.

> **Calculation.** The same in GB: 54.5 GiB × 1.074 = 59 GB, and 57.5 GiB × 1.074 = 62 GB

**To remember.** A calculation shows which set-ups are impossible and which part is the largest. Whether a set-up runs is shown only by a test with the longest input of the training set. Measure the peak of the memory in this test.

## 4. Dividing the work

**In short.** Four things can be divided among GPUs: the scans, the weights with their training values, the calculation of each layer, and the tokens of one scan. Each method sends something different between the GPUs. For a chest CT and a language model with 8 billion weights, the first two are enough. Giving each GPU its own scan saves time. Dividing the weights and training values as well saves memory.

The methods are easier to compare if each is described by the same two points, what is divided and what is sent. The numbers below are for full training of Llama 3.1 8B with one scan at a time on each GPU, in 16 bits. They count what one GPU sends in one step.

### A scan for each GPU

**Divided: the scans of a batch.** Each GPU holds the whole model and calculates a different scan. This is data parallelism.

**Sent: the gradients of the trained weights,** once in each step. The sum over all GPUs moves twice the amount of the gradients [Rajbhandari et al. 2019, Section 7.1 Data Parallel Communication Volume]. With LoRA this is 0.17 GB, and in full training 32 GB . At the speeds of the data sheet, of which half counts for each direction, 32 GB take 0.07 seconds over the special connections of the H100 and 0.50 seconds over the general bus . Real connections are slower, but a step takes seconds. For this model, the sending is not the limit inside one computer.

> **Calculation.** Data sent by each GPU in one step: The sum of the gradients moves each of them about twice (2 bytes per number); LoRA: 41.9 million × 2 bytes × 2 = 0.17 GB; Full: 8.03 billion × 2 bytes × 2 = 32 GB

> **Calculation.** Time to send, at the speed of the data sheet: 32 GB ÷ 450 GB per second = 0.07 seconds; 32 GB ÷ 64 GB per second = 0.50 seconds

The number of scans per hour grows almost with the number of GPUs, provided that the loading keeps up. The memory on each GPU does not fall at all. This method therefore helps only when one scan already fits.

It is also not the only way to a larger batch. Apart from random choices such as dropout, two GPUs with one scan each make the same update as one GPU that accumulates the gradients of two scans. At the same batch, the second GPU thus buys time and not a different result. If each further GPU adds a scan to the batch, the same scans give fewer updates, and the result can differ.

**To remember.** More GPUs with a scan each shorten the training if the total number of scans stays the same. If the batch as a whole stays the same too, the result does not change, apart from random choices such as dropout. They do not help a model that does not fit.

### Weights and training values

**Divided: in addition, everything that belongs to the weights.** The plain method stores the same model, gradients, and averages on every GPU. ZeRO removes these copies. Each GPU keeps only its part of them, and the memory falls with the number of GPUs [Rajbhandari et al. 2019, Section 5.3 P p : Parameter Partitioning]. PyTorch contains the same idea under the name fully sharded data parallel, in which each of $W$ GPUs holds the fraction $1/W$ of the model [Zhao et al. 2023b, 3.2. Sharding Strategies].

**Sent: the gradients and the weights.** Before a layer is calculated, its weights are collected from all GPUs, and they are dropped afterwards. This happens in the forward and in the backward pass. Together with the gradients, one and a half times as much is sent as in the plain method [Rajbhandari et al. 2019, Section 7.2 ZeRO -DP Communication Volume, ‘7.2.2 Communication Volume with P o ​ s + g +…], about 48 GB .

> **Calculation.** Data sent with all parts divided: Three times 8.03 billion × 2 bytes = 48 GB

Papers name three stages of ZeRO. Stage 1 divides the averages and the precise copies, stage 2 also the gradients, and stage 3 also the weights. The numbers above are for stage 3. With LoRA, stages 1 and 2 save almost nothing by our count, because the trained part is small and the fixed weights stay on every GPU in full.

Each GPU still calculates its own scan from beginning to end, so the intermediate results stay where they are. This fits our case well. After recomputation, the weights and training values are 128.5 of the 134 GB.

**The group with eight GPUs.** Full training of the 8 billion weights needs 22 GB on each of its eight GPUs (§3). With GPUs of 48 GB, two are too few, because each would need 70 GB, and so are three with 49 GB each. Four are the first number that fits, with 38 GB . Only about 10 GB then remain, and the layer that is collected for a moment takes 1 to 2 of them, so the encoder and the temporary values may still make it fail. A count by other authors confirms the order of size. For 7 billion parameters on eight GPUs they calculate about 14 GB on each, without intermediate results [Biderman et al. 2024, H.2 Training on Multiple GPUs with Fully Sharded Data Parallelism].

> **Calculation.** Full training of 8 billion parameters on GPUs with 48 GB: 2 GPUs: 128.5 ÷ 2 + 5.9 = 70 GB on each; 3 GPUs: 128.5 ÷ 3 + 5.9 = 49 GB on each; 4 GPUs: 128.5 ÷ 4 + 5.9 = 38 GB on each

The method also makes LoRA possible for models whose fixed weights are too large for one GPU. CT-CHAT with 70 billion parameters was trained in this way on four GPUs [Hamamci et al. 2024b, Computational hardware and software]. Lecture 3.2 §2 gives its memory. The fixed weights have no gradients, but they too have to be collected for every layer in every step.

The three stages of ZeRO

Papers often name a stage of ZeRO, such as “ZeRO-2”. The stages differ in what is divided. For full training of 8 billion weights on eight GPUs, each GPU holds the following amounts of weights and training values .

> **Calculation.** Weights and training values on each of eight GPUs: Stage 1: 2 + 2 + 12 ÷ 8 = 5.5 bytes per weight, 44 GB; Stage 2: 2 + 14 ÷ 8 = 3.75 bytes, 30 GB; Stage 3: 16 ÷ 8 = 2 bytes, 16 GB

| Stage | Divided                     | On each GPU | Sent, against the plain method                                                   |
|:------|:----------------------------|------------:|:---------------------------------------------------------------------------------|
| none  | nothing                     |    128.5 GB |                                                                                  |
| 1     | averages and precise copies |       44 GB | the same [Rajbhandari et al. 2019, Section 7 Communication Analysis of ZeRO -DP] |
| 2     | and the gradients           |       30 GB | the same                                                                         |
| 3     | and the weights             |       16 GB | 1.5 times                                                                        |

The trained part of LoRA is below 1 GB at rank 16, and only stage 3 divides the fixed weights. Dia-LLaMA and Reg2RG used stage 2 [Chen et al. 2024b, Section 3.2 Implementation details] together with recomputation [Chen et al. 2024g, IV-B Implementation Details and Baselines] and LoRA. In Dia-LLaMA, 0.06% of the numbers were trained [Chen et al. 2024b, Section 3.2 Implementation details]. We infer that recomputation saved memory and the stage hardly any. Neither paper reports the effect of each part.

**To remember.** For full training choose stage 3, or stage 2 if the weights fit on each GPU. With LoRA on a model that fits, the stage hardly matters.

**To remember.** Dividing the weights and training values makes full training of 8 billion weights possible, on at least four GPUs with 48 GB by our calculation, which is a lower limit and assumes the usual 16 bytes for each weight.

### Matrices and layers

**Divided: the calculation inside each layer.** In tensor parallelism, every GPU holds a part of each matrix, and all of them work on the same scan at the same time.

**Sent: intermediate results, in every layer.** Each layer needs two sums in the forward and two in the backward pass [Shoeybi et al. 2019, Section 3 Model Parallel Transformers] over all GPUs, and each sum covers the vectors of all tokens. Recomputation adds two more for the second forward pass [Rajbhandari et al. 2019, Section 8 Communication Analysis of ZeRO -R]. For one scan, these are about 44 GB in 192 separate exchanges . Because the GPUs wait for each other every time, this method needs very fast connections. It becomes necessary when a model is so large that even one scan is too slow on one GPU, or when the weights do not fit in any other way.

> **Calculation.** Data sent with divided matrices: Vectors of all tokens: 14,138 × 4,096 × 2 bytes = 116 MB; 6 sums per layer × 32 layers × 2 × 116 MB = 44 GB

**Divided: the layers.** In pipeline parallelism, the first GPU holds the first half of the layers and the second GPU the rest. Each GPU then also keeps only the intermediate results of its own layers.

**Sent: the vectors between the two halves,** only 0.12 GB per scan from each of the two GPUs . But the second GPU cannot begin before the first has finished. With a single scan in a step, each of two GPUs is idle for half of the time. The idle share falls only if many scans follow each other in one step [Narayanan et al. 2021, 2.2. Pipeline Model Parallelism, ‘2.2.1. Default Schedule’], and then their intermediate results have to be kept at the same time.

> **Calculation.** Data sent between two groups of layers: 116 MB forward from the first GPU, 116 MB back from the second = 0.12 GB from each

For 8 billion weights neither is needed. Developers of models with hundreds of billions of weights combine them. Llama 3 with 405 billion parameters was trained with 8 parts of each matrix and 16 groups of layers [Grattafiori et al. 2024, Table 4] at the same time.

**To remember.** Dividing matrices or layers makes the GPUs wait for each other within one scan. For a model of 8 billion weights this can be avoided.

### The tokens of one scan

**Divided: the sequence.** Each GPU holds a part of the tokens of the same scan, with their intermediate results. The literature calls this sequence or context parallelism.

**Sent: what attention needs from the other parts.** In attention, every token looks at others, which may lie on another GPU. All other calculations concern single tokens and need no exchange.

This method is directed at the intermediate results of one scan. With recomputation they take 5.7 GB in our example, so there is little to gain. That changes with finer grids. If the constructed scan were divided at 1 mm in place of 2 mm, it would have 110,592 tokens (see Lecture 1.1 §7). Its intermediate results would then take 45 GB with recomputation , about eight times as much. Before anyone divides such a sequence, the tokens would normally be compressed (see Lecture 2.1).

> **Calculation.** One scan at 1 mm, with recomputation: 110,592 + 64 + 250 = 110,906 tokens; Input of every layer: 29.1 GB. One layer in full: 15.4 GB. Together 44.5 GB; On four GPUs: 11 GB on each

**To remember.** Dividing the tokens becomes useful when a single scan is too long for one GPU. With 13,824 visual tokens and recomputation it is not.

#### Two ways to divide attention (research level)

Two published methods divide the tokens in different ways. In Ring Attention, each GPU keeps its queries, and the blocks of keys and values are passed from GPU to GPU while the attention is calculated [Liu et al. 2023d, Abstract]. The length of the input can then grow with the number of GPUs. In DeepSpeed-Ulysses, all GPUs exchange their parts once before the attention, so that each receives all tokens but only some of the heads [Jacobs et al. 2023, Section 1 Introduction]. A second exchange restores the division by tokens. The number of heads then limits the number of GPUs.

The term sequence parallelism also has a narrower meaning. Korthikanti and others use it for a supplement to divided matrices. Some intermediate results that every GPU would otherwise hold in full are divided along the tokens, and the amount sent does not grow [Korthikanti et al. 2022, Section 4.2 Model Parallelism, ‘4.2.2 Sequence Parallelism’]. When a paper uses the term, its text has to show which meaning is intended.

We found no CT report model in the held papers that was trained with a divided sequence.

**To remember.** Before choosing DeepSpeed-Ulysses, count the heads of the model, because each GPU needs at least one. Ring Attention does not have this limit.

### Comparison

| Divided                          | Sent in one step                           |                   Amount | Helps when                                        |
|:---------------------------------|:-------------------------------------------|-------------------------:|:--------------------------------------------------|
| Scans                            | gradients                                  | 32 GB, with LoRA 0.17 GB | one scan fits, and the training is too slow       |
| Also weights and training values | gradients and weights                      |                    48 GB | the weights with their training values do not fit |
| Matrices of each layer           | vectors of all tokens, six times per layer |   44 GB in 192 exchanges | the model has far more than 8 billion weights     |
| Layers, two groups               | vectors between the groups                 |                  0.12 GB | the same, with many scans in one step             |
| Tokens of one scan               | keys and values, or queries too            |    depends on the method | one scan is too long even with recomputation      |

All amounts are calculated by us, with recomputation. They say little about time, because the number of exchanges and the waiting count as well.

**To remember.** For whole chest CTs and about 8 billion weights, give each GPU its own scan. Divide the weights and training values in addition only if they do not fit. The other methods are for models or inputs of another size.

## 5. Sampling reports during training

**In short.** In reinforcement learning, the model writes several reports for each scan, and these are scored. All of them begin with the same scan. If they share its stored keys and values, eight reports need 2 GB in place of 15, and the scan is read once and not eight times.

Lecture 4.2 describes a training in which the model writes several reports for the same scan and learns from their rewards. The hospital of that lecture samples eight reports for each scan. The report model Astra used the same number [Wang et al. 2026b, Section 4.5 Implementation details, ‘4.5.1 Training settings’], and NV-Reason-CT 16 answers for each request [Myronenko et al. 2026, Section 3.9 Training and implementation details].

The step then has a new part, the writing. A model writes word by word and stores the keys and values of all earlier tokens, its cache, so that they need not be calculated again (see Lecture 2.4 §1). For Llama 3.1 8B, one token takes 131,072 bytes in the cache.

**Eight reports for one scan.** Written independently, the eight reports need eight caches with 14,138 tokens each, 14.8 GB together. But the first 13,888 tokens, the scan and the request, are the same in all of them. Stored once, with only the eight reports separate, the cache takes 2.1 GB . With 16 reports it is 2.3 in place of 29.6 GB . The time to read the scan falls in the same way, from 13 to 1.7 seconds on the hospital’s GPU by our estimate .

> **Calculation.** Cache of eight reports for one scan: 131,072 bytes for each token; Separate: 8 × 14,138 tokens = 14.8 GB; Shared: 13,888 + 8 × 250 = 15,888 tokens = 2.1 GB

> **Calculation.** The same with sixteen reports: Separate: 16 × 14,138 tokens = 29.6 GB; Shared: 13,888 + 16 × 250 = 17,888 tokens = 2.3 GB

> **Calculation.** Time to read the scan: 244 trillion operations ÷ 147 trillion per second = 1.7 seconds; Eight times: 13 seconds

Current programs for running language models can do this. They recognise a common beginning and use its stored blocks again [Automatic Prefix Caching¶, Automatic Prefix Caching], a method called prefix caching. According to its documentation, the output does not change. Two conditions matter here. The scan has to come before everything that differs between the reports. And after each update of the weights the stored values are wrong and must be calculated again.

The training on the finished reports is a separate matter. Lecture 4.2 §6 counts each report as one step with a whole scan and arrives at 78 hours for its example. If the program let the eight reports share the scan in this step too, the time could fall to a fraction. This needs a mask of attention that keeps the reports apart, and we found no CT study in the held papers that describes it.

For several GPUs there is one additional question, where the reports are written. Writing and training alternate, and they load a GPU in different ways. A study on the organisation of such trainings notes that passing the changed weights of a model with 70 billion parameters from one group of GPUs to another moves 140 GB each time [Sheng et al. 2024, 2.3. RLHF Characteristics]. A small group avoids this if the same GPU writes and trains in turn. With LoRA only the small matrices change.

The number of reports in a group can also be limited by the memory. In a training on chest X-rays with a model of 7 billion parameters, GPUs with 32 GB allowed no more than four [Guo et al. 2026a, Appendix 0.E Impact of Group Size on Stability].

**To remember.** When several reports are sampled for one scan, check that the program reads the scan only once. Otherwise the same scan is read again for every report, in our example for 13 seconds in place of 1.7.

## 6. Deciding on a second GPU

**In short.** A second GPU helps mainly in two cases. If the training fits but takes too long, each GPU gets its own scans or its own training. If the weights with their training values do not fit, they are divided. It does not help if the scans arrive too slowly, and for full training of 8 billion weights, with the usual 16 bytes for each, two GPUs with 48 GB are not enough.

The question of the introduction can now be answered from a few measurements. They are taken in the order in which they exclude something.

1.  **Is the GPU waiting?** Compare the time for one step with a scan from the disk and with a scan that is already in memory. If they differ clearly, improve the loading first (§2).
2.  **Does one step fit?** Test the longest input with one scan at a time, with attention in blocks and recomputation. If it does not fit, look at which part is the largest (§3).
3.  **How many hours does the whole plan take?** Count all trainings, including the search for the learning rate and the repetitions with other seeds. One training alone is too optimistic.

| Situation                                  | What a second GPU does                                      | What to try before                                      |
|:-------------------------------------------|:------------------------------------------------------------|:--------------------------------------------------------|
| The GPU waits for scans                    | nothing                                                     | more loading processes, prepared scans, stored features |
| Everything fits, the plan takes too long   | almost half the time                                        | fewer visual tokens, fewer variants                     |
| The intermediate results do not fit        | nothing, unless the calculation of one scan is divided (§4) | recomputation, one scan at a time, fewer tokens         |
| The weights and training values do not fit | halves this part                                            | LoRA in place of full training, 4 bits, a smaller model |

In the second row, the simplest use of two GPUs needs no connection between them. Most trainings of a plan do not depend on each other, for example those with different learning rates, and each GPU runs its own. Nothing is sent, no program has to be changed, and a failure stops only one training. Only a single long training has to be divided by scans.

**The hospital’s decision.** Its set-ups are the frozen language model and LoRA. Both fit on the GPU with 48 GB with recomputation, at 21 and 23 GB by our calculation. At the assumed 40% of the nominal speed, the GPU does not wait with two loading processes, and the plan of 11 trainings takes about 6 days on one GPU. The projector has to be trained first, then the six trainings of the search follow, and then the four repetitions. With a second GPU of the same type, this takes six rounds, with six trainings on one GPU and five on the other, and the plan takes about 3 days . The second GPU is thus a matter of time and not of possibility. *We recommend that the hospital begins with one.* It should measure the memory and the step time with its own scans in the first week, and rent or buy a second GPU if the measured plan takes longer than it can wait. These training times rest on the assumed 40% of the nominal speed. At 30% the plan would take 7.5 days and at 24% over 9 . The second GPU would then become more attractive.

> **Calculation.** The plan on two GPUs: 11 trainings on two GPUs: 6 on one and 5 on the other; 6 × 12.3 hours = 74 hours, or 3.1 days

> **Calculation.** The plan at lower speeds, on one GPU: At 30%: 5.64 days × 40 ÷ 30 = 7.5 days; At 24%: 5.64 days × 40 ÷ 24 = 9.4 days

For full training of the 8 billion weights, a second GPU with 48 GB would not help, because with 16 bytes for each weight each GPU would need 70 GB. Four would be the least by the calculation. On two GPUs, a model with 4 billion weights could be trained in full by the calculation, but with little to spare. The weights and training values alone take 31 GB on each, and the scan, the encoder, and the temporary values come in addition . Lecture 3.2 found no clear gain of full training over LoRA on CT, so this is no reason to buy one either.

> **Calculation.** Full training of a smaller model on two GPUs: 4 billion (Gemma 3): 3.88 billion × 16 bytes = 62 GB, on each of two GPUs 31 GB

More memory in one GPU is an alternative to a second GPU. It holds a longer input or a larger model without any division, and nothing has to be sent. For the hospital’s trainings, which fit already, it brings only speed. A newer type calculates faster, and with clearly more than 80 GB, LoRA can do without recomputation, which saves about a third of the operations.

**To remember.** A second GPU shortens a training that already runs. It makes a larger training possible if half of the weights and training values, together with one scan, fits on each GPU. If the intermediate results are too large, try recomputation and fewer tokens before you divide the calculation of one scan.

## 7. Summary

Three limits can stop or slow down a training on whole CT scans: the memory of the GPU, the preparation of the scans, and the number of hours. They have different remedies, and more GPUs are only one of them.

Much fits on one GPU. With a frozen encoder, its output can be stored once, and a small model on top needs little memory and time. A frozen language model with 8 billion weights needs about 21 GB for a step with one whole CT, and LoRA about 23 GB, both with recomputation and without the encoder. These are our calculated values.

The preparation of a chest CT took 7.6 seconds at one hospital, and a training step with a language model takes about 5 seconds on the hospital’s GPU by our estimate. At this speed, which assumes 40% of the nominal value, two loading processes for each such GPU are enough. Faster GPUs and small models need more, or scans prepared in advance.

The memory of a step can be calculated part by part. If full training stored everything, it would need about 600 GB. Attention in blocks removes 409 GB and calculates the same attention. In the tests of its authors it was also faster. Recomputation removes 57 of the remaining 63 GB of intermediate results and makes the step 33 to 45% longer. The 134 GB that are left consist almost only of weights and training values. Divided among eight GPUs, they leave 22 GB on each. Real programs need more. In the three cases with measurements, a clear part of the memory was not explained by the values that had been counted.

Work can be divided by scans, by weights, by matrices or layers, and by tokens. Each method sends something different. For whole chest CTs and about 8 billion weights, dividing the scans and, if necessary, the weights with their training values is enough.

When several reports are sampled for one scan, they can share its cache. Eight reports then need 2.1 in place of 14.8 GB.

For the hospital with one GPU of 48 GB, a second GPU would halve the time of its plan, from about 6 to 3 days at the assumed speed. It would not make full training of 8 billion weights possible with the usual 16 bytes for each.

**To remember.** If the number of GPUs is still open, switch on attention in blocks first, then trade time for memory on the same GPU, and only then add GPUs. Measure the loading time, the peak of the memory, and the time of one step before any of these decisions.

## 8. Open questions

We searched the held papers. The following questions remained open. Other publications may have answered them.

- **How much memory does training on a whole CT really need?** We found no measured value for a language model that receives several thousand visual tokens of one volume in training. The one measurement for a language model on CT concerns five slices (§3). Papers name the type of GPU, and from this only an upper limit can be read.
- **Which share of its nominal speed does a GPU reach in this training?** All training hours that we calculate in this lecture rest on the assumption of 40%. A paper that gave the time of one step together with the number of tokens and the type of GPU would answer this.
- **How long does the loading take during the training of a CT report model?** Both times in §2 come from other uses.
- **What is lost by stored features?** They exclude random changes of the image. We found no study that trained the same CT report model with stored features and with an encoder that sees changed images.
- **How much time does sampling from a shared cache save for whole CTs?** The saving in memory follows from the calculation. We found no measurement for CT.

**To remember.** Every group that trains such a model can contribute here with little work. A paper that states the number of tokens, the peak of the memory, the time of a step, and the loading time allows others to plan.

## 9. Check yourself

**Explain**

1.  Which two parts fill the memory of a training step, and what does each depend on?
2.  Why does attention in blocks give the same result, apart from rounding, as attention with stored weights, and why does it matter much more for a CT than for a sentence?
3.  Two GPUs each calculate a different scan with a full copy of the model. Why does the memory on each not fall?

**Estimate**

4.  The visual tokens of a scan are compressed from 13,824 to 3,456. Request and report stay at 314 tokens. How large are the intermediate results of Llama 3.1 8B if all are kept, and with recomputation? Use 139,264 bytes for each token and layer, 8,192 bytes for the input of a layer, and 32 layers.
5.  Does LoRA with this input fit on 48 GB without recomputation?
6.  Preparing a scan takes 12 seconds, and a step takes 2 seconds. How many processes does each GPU need? Which share of the time does it work if only three are running?
7.  Full training of a model with 3 billion weights is divided between two GPUs. One scan needs at most 5.9 GB on each. How much memory does each GPU need by the calculation?
8.  (Research) How large would the stored attention weights of all layers be for the input of question 4?

**Diagnose**

9.  A group adds a second GPU and gives each its own scans. The training is not faster than before. What do you suspect, and how do you test it?
10. A group trains with LoRA on whole CTs, as in §3, and expects 23 GB by the calculation. The program measures a peak of 85 GB. Which measure is probably not switched on, and how do the numbers show it?
11. A calculation gives 44 GB for a set-up on a GPU with 48 GB. The program stops with full memory. Is the calculation wrong?
12. A paper reports that it used ZeRO-2 to make LoRA on a model with 7 billion weights fit on two GPUs. What did the stage contribute?

**Decide**

13. A clinic with one GPU of 48 GB wants to test three learning rates with three seeds each. Each training takes 10 hours. A colleague proposes to buy a second GPU and to divide every training between both. What do you advise?
14. A group wants to train all 8 billion weights on whole CTs. It can rent two GPUs with 80 GB or four with 48 GB. Which do you choose, and what do you check first?

Answers

1.  The weights with their training values, which depend on the number of fixed and trained weights, and the intermediate results, which depend on the number of tokens, layers, and scans (background).
2.  The same numbers are calculated, only in portions and a second time in the backward pass, in place of being stored. The attention weights grow with the square of the number of tokens. With 14,138 tokens they take 409 GB, and with a sentence almost nothing (§3).
3.  Each GPU still holds all weights, training values, and the intermediate results of a whole scan. Only the number of scans per step has doubled (§4).
4.  The input has 3,770 tokens. All kept: 139,264 × 3,770 × 32 = 16.8 GB. With recomputation: 8,192 × 3,770 × 32 + 139,264 × 3,770 = 1.0 + 0.5 = 1.5 GB (§3).
5.  By the calculation yes: 16.7 + 16.8 + 0.3 = 34 GB. This is a lower limit, and about 14 GB stay free for the encoder and the temporary values, so a test is needed (§3).
6.  12 ÷ 2 = 6 processes. With three, a scan arrives every 4 seconds, and the GPU works half of the time (§2).
7.  3 billion × 16 bytes = 48 GB, half of it is 24 GB, and with the scan about 30 GB (§4).
8.  32 heads × 3,770² × 2 bytes × 32 layers = 29 GB. A quarter of the visual tokens gives about a fourteenth of the 409 GB, because the text tokens stay (§3).
9.  The loading. Both GPUs now wait for the same processes. Train for some steps on scans that are already in memory, or double the number of processes. If the steps become shorter, the loading was the limit (§2). If they do not, check whether the plan now processes twice as many scans. The training becomes shorter only if the total number of scans stays the same (§4).
10. Recomputation. If all intermediate results are kept, LoRA needs 16.7 + 63 + 0.3 = 80 GB by the calculation, close to the measured value. Stored attention weights do not fit the number. Of one layer they would add only 12.8 GB to the 23, and of all layers 409 GB (§3).
11. Not necessarily. It is a lower limit. The encoder, temporary values, and reserved space come in addition. For the same language model in use, 27.1 GB were measured where 17.9 had been calculated (§3).
12. Very little. Stage 2 divides the gradients, the precise copies, and the averages, which are small with LoRA. The fixed weights stay on each GPU in full. If recomputation was switched on as well, it probably made the difference (§4).
13. The nine trainings are independent, so two GPUs can run them side by side without dividing any. This takes about 50 hours in place of 90. Whether this is worth the price depends on what follows. First check that the GPU is not waiting for scans (§6).
14. By the calculation, two GPUs with 80 GB need 64.2 + 5.9 = 70 GB on each, and four with 48 GB need 38 GB. Both leave only about 10 GB, so neither is certain to run. The four GPUs process four scans at a time and are preferable if their speed is similar, but the encoder has to fit into the rest of each. Check first whether the output of the encoder can be stored, and whether LoRA would not be enough (§4, §6).

## 10. Limits of the evidence

The main results of this lecture are calculations. The structure of the language model, the bytes for each weight, and the methods are taken from publications. The sums are ours. Three limits concern all of them.

- **Calculated memory is a lower limit.** The lecture contains three comparisons with measured memory, one for the same language model in use, one for a small model on slices, and one for text models of 2019. None shows how far our values for a whole CT are from a real program.
- **The speed is assumed.** The 40% of the nominal speed was reached with very large text models on well-tuned clusters. For CT it was not measured in the held papers. A smaller text model reached 30% on one GPU (§2). If a lower share is reached, the steps are longer, fewer loading processes are needed, and a second GPU becomes more attractive.
- **The loading time comes from one hospital.** It was measured for a model in use, with another target grid and compressed files. It includes the transfer to the GPU.

The studies on dividing models worked with text and mostly with models of other sizes. Their formulas for what is sent do not depend on the content of the tokens, but their measured speeds do not transfer to CT.

What each main statement rests on

| Statement                                                | Kind                    | Source                                                                                       | Limit                                                           |
|:---------------------------------------------------------|:------------------------|:---------------------------------------------------------------------------------------------|:----------------------------------------------------------------|
| 601, 192, 134, and 22 GB for one step                    | calculated by us        | structure of Llama 3.1 (Grattafiori et al. 2024), bytes per weight (Rajbhandari et al. 2019) | without encoder and temporary values                            |
| About 21 GB for a model with 4 billion weights on slices | measured by the authors | DeepTumorVQA (Chen et al. 2026a), preprint                                                   | cause of the difference not stated                              |
| Peak of 27.1 GB for Llama 3.1 8B with a whole CT, in use | measured by the authors | ORCA (Liang et al. 2026c), preprint                                                          | not a training                                                  |
| Largest model 1.3 in place of 2 billion                  | measured by the authors | ZeRO (Rajbhandari et al. 2019)                                                               | text, 64 GPUs with 32 GB                                        |
| Encoder with 54.5 to 57.5 GiB                            | measured by the authors | ULTRA (Yu et al. 2026), preprint                                                             | 32 bits, no recomputation                                       |
| 7.6 seconds to prepare a chest CT                        | measured by the authors | Table 42 of a study on scans of several body regions (Zhuang et al. 2026), preprint          | one hospital, not a training                                    |
| 5.3 seconds for a step                                   | estimated by us         | Lecture 4.1 §6                                                                               | 40% of the speed is assumed                                     |
| About 30% longer with recomputation                      | stated by the authors   | DeepTumorVQA (Chen et al. 2026a)                                                             | not said how it was found, the own model did not fit without it |
| 1.5 times the traffic with divided weights               | derived by the authors  | ZeRO (Rajbhandari et al. 2019)                                                               | amount, not time                                                |
| 2.1 in place of 14.8 GB for eight reports                | calculated by us        | structure of Llama 3.1                                                                       | reports of 250 tokens                                           |

**To remember.** The amounts of memory follow from the structure of the model and are fairly certain as lower limits. The hours are rough, because they depend on an assumed speed.

The use of a trained system in a hospital, its regulation, and the quality of models that were compressed after the training are not part of this lecture (see Lecture 5.2).

**To remember.** Use the memory values of this lecture to exclude set-ups and to find the largest part. Do not use its hours as a schedule before the time of a step has been measured.

## Further reading

- Rajbhandari et al. (2019): *ZeRO*, the division of weights and training values, with a clear count of the memory of a training (Rajbhandari et al. 2019).
- Zhao et al. (2023): *PyTorch FSDP*, the same idea as a part of PyTorch, with practical experience (Zhao et al. 2023b).
- Korthikanti et al. (2022): *Reducing Activation Recomputation in Large Transformer Models*, the count of the intermediate results and a selection of what to calculate twice (Korthikanti et al. 2022).
- Dao et al. (2022): *FlashAttention*, attention in blocks (Dao et al. 2022).
- Chen et al. (2016): *Training Deep Nets with Sublinear Memory Cost*, the origin of recomputation (Chen et al. 2016).
- Shoeybi et al. (2019): *Megatron-LM*, the division of matrices (Shoeybi et al. 2019).
- Liu et al. (2023): *Ring Attention*, and Jacobs et al. (2023): *DeepSpeed-Ulysses*, two ways to divide a long input (Liu et al. 2023d) (Jacobs et al. 2023).
- Chen et al. (2026): *DeepTumorVQA*. Its appendix reports memory and hours of a training on CT slices (Chen et al. 2026a).
- Maye-Lasserre et al. (2026): *CLarGen*, a report system with very few trained parameters (Maye-Lasserre et al. 2026).
- Cardoso et al. (2022): *MONAI*, with tools for storing prepared scans (Cardoso et al. 2022).

## References

- ai-med/CLarGen. ai-med/CLarGen. https://github.com/ai-med/CLarGen
- Automatic Prefix Caching¶. Automatic Prefix Caching¶. https://docs.vllm.ai/en/latest/design/prefix_caching.html
- Biderman et al. 2024. LoRA Learns Less and Forgets Less. https://arxiv.org/abs/2405.09673
- Cardoso et al. 2022. MONAI: An open-source framework for deep learning in healthcare. https://arxiv.org/abs/2211.02701
- Chen et al. 2016. Training Deep Nets with Sublinear Memory Cost. https://arxiv.org/abs/1604.06174
- Chen et al. 2024b. Dia-LLaMA: Towards Large Language Model-driven CT Report Generation. https://arxiv.org/abs/2403.16386
- Chen et al. 2024g. Large Language Model with Region-guided Referring and Grounding for CT Report Generation. https://arxiv.org/abs/2411.15539
- Chen et al. 2025 (Dia-LLaMA). Dia-LLaMA: Towards Large Language Model-driven CT Report Generation. https://papers.miccai.org/miccai-2025/paper/3319_paper.pdf
- Chen et al. 2026a. DeepTumorVQA: A Hierarchical 3D CT Benchmark for Stage-Wise Evaluation of Medical VLMs and Tool-Augmented Agents. https://arxiv.org/abs/2605.09679
- Dao et al. 2022. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. https://arxiv.org/abs/2205.14135
- Durugöl et al. 2026. Clinical Reports Are Not Image Captions. https://arxiv.org/abs/2611.36039
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Guo et al. 2026a. REVA-PO: Stabilizing Reinforcement Learning for Chest X-ray Report Generation. https://arxiv.org/abs/2607.10147
- Hamamci et al. 2024a. CT2Rep: Automated Radiology Report Generation for 3D Medical Imaging. https://arxiv.org/abs/2403.06801
- Hamamci et al. 2024b. Generalist Foundation Models from a Multimodal Dataset for 3D Computed Tomography. https://arxiv.org/abs/2403.17834
- Jacobs et al. 2023. DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models. https://arxiv.org/abs/2309.14509
- Jonske et al. 2025. Automatic Fine-grained Segmentation-assisted Report Generation. https://arxiv.org/abs/2507.16623
- Korthikanti et al. 2022. Reducing Activation Recomputation in Large Transformer Models. https://arxiv.org/abs/2205.05198
- Liang et al. 2026b. When Do Cheap Probes Predict Expensive Training? Probing 3D-CT Encoders for Text Generation. https://arxiv.org/abs/2607.22771
- Liang et al. 2026c. ORCA: ORgan-Centroid Aggregation for Training-Free 3D CT Visual Token Compression. https://arxiv.org/abs/2608.00345
- Lin et al. 2026b. MonteRET: AI Agent Enhancing Multimodal LLMs with Multi-granularity Knowledge Retrieval for Chest CT Report Generation. https://arxiv.org/abs/2607.14264
- Liu et al. 2023d. Ring Attention with Blockwise Transformers for Near-Infinite Context. https://arxiv.org/abs/2310.01889
- Liu et al. 2026b. ORGANIC3D: Grounding 3D CT Vision Language Models in Organ Level Image Text Coupling. https://arxiv.org/abs/2611.23529
- Mall et al. 2026. Harrison.Rad 1.5 Technical Report: A radiology foundation model that can draft reports from images, priors and clinical context. https://arxiv.org/abs/2607.05880
- Maye-Lasserre et al. 2026. Generating Reports or Repeating Templates? Measuring and Mitigating Template Collapse in 3D CT Report Generation. https://arxiv.org/abs/2605.30984
- Myronenko et al. 2026. NV-Reason-CT: 3D Visual Language Model for CT Analysis. https://arxiv.org/abs/2609.27511
- Narayanan et al. 2021. Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM. https://arxiv.org/abs/2104.04473
- NVIDIA H100 GPU. NVIDIA H100 GPU. https://www.nvidia.com/en-us/data-center/h100/
- Rajbhandari et al. 2019. ZeRO: Memory Optimizations Toward Training Trillion Parameter Models. https://arxiv.org/abs/1910.02054
- Sellergren et al. 2025. MedGemma Technical Report. https://arxiv.org/abs/2507.05201
- Sheng et al. 2024. HybridFlow: A Flexible and Efficient RLHF Framework. https://arxiv.org/abs/2409.19256
- Shi et al. 2026. U-VLM: Hierarchical Vision Language Modeling for Report Generation. https://arxiv.org/abs/2603.00479
- Shoeybi et al. 2019. Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism. https://arxiv.org/abs/1909.08053
- Shukla et al. 2026 (MLMI). A Unified 3D Vision-Language Framework for Structured Multi-Study Volumetric Report Generation. https://papers.miccai.org/miccai-2026-sat/paper/MLMI_016.pdf
- Sun et al. 2026. What Matters for Cross-Modal Alignment. https://arxiv.org/abs/2611.20000
- Wang et al. 2026a. Enhancing Fine-Grained Spatial Grounding in 3D CT Report Generation via Discriminative Guidance. https://arxiv.org/abs/2604.10437
- Wang et al. 2026b. Astra: a generalizable report generation foundation model for 3D computed tomography. https://arxiv.org/abs/2605.31437
- Yu et al. 2026. ULTRA: A Unified Lifted Transformer for 3D CT Vision-Language Pretraining with 2D X-rays. https://arxiv.org/abs/2612.00288
- Zhao et al. 2023b. PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel. https://arxiv.org/abs/2304.11277
- Zhuang et al. 2026. A generalizable vision-language CT foundation model for real-world clinical utility. https://arxiv.org/abs/2612.02207
