# Planning a training run

Source: https://xserban.github.io/folia/frontier-systems/posts/f5-6-planning-a-run/ · Version 0.13 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Grattafiori et al. 2024, Section 2 General Overview], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture follows one plan of a large training run, from the parameters and tokens to GPU-hours, days, power, contract, and cost, and states how uncertain each of them is. This lecture builds on 1.1, 1.4, and 5.1 to 5.3. It is optional, and it is not financial advice.*

## Introduction

A large training run occupies thousands of accelerators for weeks or months. They usually have to be reserved before the run begins, as a fixed number for a fixed period. A plan therefore has to state in advance how much computation the run requires, how long it will take on a given number of accelerators, how much power it draws, and what it costs. This lecture explains how such a plan is calculated, and how reliable its results are.

Two errors are possible, and both are expensive. If the plan is too short, the run reaches the end of the reserved period unfinished. If it is too long, or if the run starts late, servers stand idle and still have to be paid for. At an assumed price of \$2 for a GPU-hour, an idle server with eight GPUs costs \$384 a day, and 16,384 idle GPUs cost about \$0.8 million a day.

The calculation itself is a short sequence of multiplications and divisions. The difficulty lies in the inputs, because some of them are not known when the plan is made: the speed that the software will reach, the time lost to failures, the extent of the later training stages, and the price. Each of these assumptions is therefore named before a result is calculated from it, and each result is given with a range.

**Running example.** The lecture plans one run from beginning to end: Llama 3 405B, a dense model with 405 billion parameters, on 16,384 H100 GPUs. It is planned as if its servers had to be procured today. Meta trained this model in 2024 and published its size, its number of tokens, its hardware, and its total GPU-hours, but no cost (Grattafiori et al. 2024) (Meta, Llama 3.1 model card). The run is over and its result is known. The plan can therefore be compared with the real hours, but not with a real price. This comparison is no independent test of the method (§1).

**Outline.** The background explains what a reserved hour contains. §1 calculates the GPU-hours, §2 the days, and §3 the power. §4 treats the procurement of the servers and its cost, and §5 compares renting with owning. §6 combines all steps in one plan with its range. §7 examines published costs. The lecture does not explain how a single step is estimated (see Lecture 1.1 §5), how the size of the model is chosen (see Lecture 3.0), or how failures arise (see Lecture 5.1).

**To remember.** A plan is a sequence of simple calculations. Its reliability depends on the assumptions, so state each of them with a value, a source, and a range.

## Background: reserved hours and useful work

**In short.** Hardware is paid for by the hour for which it is reserved. The work that a run accomplishes in such an hour is only a part of what the hardware could perform at its peak rate. This part, the delivered share, connects the operations of a model with the hours that have to be paid for.

An *accelerator-hour* is one accelerator held for one hour, and a GPU-hour is the same for a GPU. The unit measures a reservation. An hour in which the GPU waits for a restart costs as much as an hour of training.

The work of a training run is counted in floating-point operations, and the peak rate of a chip states how many of them it can perform in a second at most. No run attains this rate, for two reasons (see Lecture 1.4 §3). While the run makes progress, each step also contains communication and waiting. The share of the peak rate that remains is the utilisation. In addition, a part of the time passes without progress, because the job is restarted, repeats lost work, or writes a checkpoint. The share of the time that remains is the effective training time. The product of the two is the *delivered share*:

$$
\text{delivered share} \;=\; \text{utilisation} \times \text{effective training time} .
$$

**A small example.** A GPU has a peak rate of 1,000 TFLOP/s. During training it reaches 400, a utilisation of 40%. The job makes progress in 90 of 100 hours. Over the 100 paid hours, the GPU therefore delivers 36% of its peak, or 360 TFLOP/s on average. A plan has to calculate with this value, and not with 1,000 or 400.

**To remember.** Every reserved hour is paid for, whether or not it is used. A plan therefore divides the work by the delivered rate, and not by the peak rate.

## 1. From tokens to GPU-hours

**In short.** The operations of a training run follow from the parameters and the tokens. Divided by the rate that a GPU delivers over the whole run, they give the GPU-hours. The delivered share of the peak rate is the most uncertain input that is of a technical nature. In finished runs it lay between about 0.13 and 0.38. For a large dense model on H100-class GPUs, this lecture plans with 0.30 and a range from 0.20 to 0.40. The running example then requires 39.0M GPU-hours, against the 30.84M that Meta published and that we take to cover all stages. A short post-training adds about a tenth, whereas extensive reinforcement learning can require more than the pretraining and is planned as a second run.

The first quantity of a plan is the number of GPU-hours, because duration, energy, and cost all follow from it. It depends on the model, the amount of data, and the chip, which are known when a plan is made, and on how well the software uses the chip, which has to be assumed or measured.

### Inputs and assumptions

A plan begins with a list of its inputs, in which facts are kept apart from assumptions. The table contains the list for the running example.

| Input                                   | Value                                                                                                                  | Kind                            |
|:----------------------------------------|:-----------------------------------------------------------------------------------------------------------------------|:--------------------------------|
| Parameters                              | 405 billion [Grattafiori et al. 2024, Section 2 General Overview]                                                      | published                       |
| Tokens                                  | 15.6 trillion                                                                                                          | published                       |
| Peak rate of an H100, 16 bits           | 989 TFLOP/s                                                                                                            | data sheet (see Lecture 1.1 §5) |
| Number of GPUs                          | 16,384 [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.1 Training Infrastructure’] | published as a maximum          |
| Delivered share                         | 0.30, range 0.20 to 0.40                                                                                               | assumed, from finished runs     |
| Factor for the stages after pretraining | 1.1, range 1.05 to 1.25                                                                                                | assumed, from two runs          |

The model, the data, and the number of GPUs are taken from Meta’s report (Grattafiori et al. 2024). The last two rows are assumptions and are justified below.

**To remember.** List all inputs before the calculation, and mark which of them are assumed. The assumed ones determine the range of the result.

### The calculation in three steps

**1. Operations.** The training of a dense model requires about 6 operations for each parameter and token (see Lecture 1.1 §1). For the running example this is 3.79 × 10²⁵ operations.

> **Calculation.** Operations of the pretraining: 6 × 405 billion × 15.6 trillion = 3.79 × 10²⁵

**2. GPU-hours of the pretraining.** At a delivered share of 0.30, each GPU performs 297 of its 989 TFLOP/s on average over the whole run. In one hour this is about 1.07 × 10¹⁸ operations. The pretraining therefore requires 35.5M GPU-hours.

> **Calculation.** GPU-hours of the pretraining: Delivered rate: 989 TFLOP/s × 0.30 = 297 TFLOP/s; In one hour: × 3,600 s = 1.07 × 10¹⁸ operations; 3.79 × 10²⁵ ÷ 1.07 × 10¹⁸ = 35.5M GPU-hours; At the full peak rate: 10.6M GPU-hours

**3. GPU-hours of the final run.** The fine-tuning and the other later stages follow the pretraining. With the factor 1.1, the final run requires 39.0M GPU-hours.

> **Calculation.** GPU-hours of the final run: 35.5M × 1.1 = 39.0M GPU-hours; Published: 30.84M, so the plan is 27% higher

The result can be compared with the real run. Meta’s model card gives 30.84M GPU-hours [Meta, Llama 3.1 model card, Hardware and Software] as “the total GPU time required for training each model” [Meta, Llama 3.1 model card, Hardware and Software]. The card does not name the stages, and we take the number as the hours of all of them. The plan is then 27% higher. If the card counted only the pretraining, the plan for this stage would be 15% higher.

In both cases the difference results from the delivered share. The assumed 0.30 corresponds to a utilisation of 33% and an effective training time of 90%, whereas Meta reports a utilisation of 41% on 16,384 GPUs [Grattafiori et al. 2024, Table 4] and more than 90% [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…] effective training time (see Lecture 1.4 §3). With 41% and 90% the same calculation gives 31.7M GPU-hours, 3% above the published number.

> **Calculation.** The plan with Meta’s utilisation: Delivered share: 41% × 90% = 0.369; Pretraining: 10.6M ÷ 0.369 = 28.9M, × 1.1 = 31.7M GPU-hours; 31.7M ÷ 30.84M = 1.03; If the card counts only the pretraining: 35.5M ÷ 30.84M = 1.15; From unrounded values

This agreement has a limited meaning. If the card covers all stages, it shows that the three steps can reproduce a finished run from its own measured values and our factor of 1.1. It does not show that a plan made beforehand would be equally accurate, because Meta’s 41% was measured on this software and these GPUs. The 0.30 is no blind prediction either. We chose it with knowledge of the result, as the rounded average of seven finished runs of which this is one. A team should therefore measure its own utilisation.

For a mixture of experts, the same calculation uses only the *active* parameters, those that take part in the computation of one token.

**To remember.** GPU-hours are 6 × parameters × tokens, divided by the delivered rate of one GPU in an hour. For a mixture of experts, count only the active parameters.

The calculation as a formula

The three steps can be written as one formula, which later sections refer to. Let $N$ be the active parameters, $D$ the tokens, $P$ the peak rate in operations per second, $\eta_{\mathrm d}$ the delivered share, and $m_{\mathrm{late}}$ the factor for the later stages. The accelerator-hours are

$$
A_{\mathrm h} \;=\; \frac{6\,N\,D}{3600\,P\,\eta_{\mathrm d}}\; m_{\mathrm{late}} .
$$

At $\eta_{\mathrm d}=1$ the formula gives a lower bound at this number format. For the pretraining of the running example it is 10.6M GPU-hours, which no real run attains. The hours are inversely proportional to the share, so an error of the share has a larger effect at small values. From 0.30 to 0.20 the hours increase by half, whereas from 0.30 to 0.40 they decrease by a quarter.

The factor 6 leaves out the attention scores and counts only products with the weights. This is consistent as long as the share was calculated with the same factor, as in this section.

**To remember.** A share has to be used with the count of operations, and with the peak rate, from which it was calculated.

### Choosing the delivered share

The best basis for the delivered share is a measurement of the team’s own software on the intended servers. If no such measurement exists, the published hours of finished runs provide an estimate. The calculation is then reversed: the operations of the run, divided by its hours and by the peak rate, give the share that it delivered. For Llama 3 405B this is 0.38.

> **Calculation.** Delivered share of a finished run: Llama 3 405B: 30.84M ÷ 1.1 = 28.0M GPU-hours of pretraining, by our factor for the later stages; At the full peak rate: 10.6M; 10.6M ÷ 28.0M = 0.38

| Run                                    | Kind of model and chip    |                                                            Pretraining, GPU-hours | Delivered share |
|:---------------------------------------|:--------------------------|----------------------------------------------------------------------------------:|----------------:|
| Llama 3 405B                           | dense, H100               |                                                            28.0M, by our estimate |            0.38 |
| Olmo 3 32B                             | dense, H100               |                                0.98M [Olmo Team 2025 (Olmo 3), Section 2.4 Costs] |            0.30 |
| Apertus 1.5 70B, continued pretraining | dense, GH200              |                       1.50M [Apertus et al. 2026, Section 6.3 Energy Consumption] |    at most 0.16 |
| DeepSeek-V3                            | mixture of experts, H800  |                          2.66M [DeepSeek-AI et al. 2024b, Section 1 Introduction] |            0.35 |
| A.X K1 (SK Telecom)                    | mixture of experts, H200  | at most 2.69M [Cheon et al. 2026 (A.X K1), Section 3.4 Parallelism Configuration] |            0.21 |
| A.X K2 (SK Telecom)                    | mixture of experts, B200  |         0.86M [Baek et al. 2026, Section 3.7 Parallelism and Training Efficiency] |            0.23 |
| MAI-Base-2 (Microsoft)                 | mixture of experts, GB200 |                                14.6M [Frontier Pre-training at Microsoft AI, ¶10] |            0.18 |
| Beam (Reflection AI)                   | mixture of experts, GB300 |                                               3.23M [Team et al. 2026c, Table 26] |            0.13 |

The hours come from the developers (Olmo Team 2025 (Olmo 3)) (Apertus et al. 2026) (DeepSeek-AI et al. 2024b) (Cheon et al. 2026 (A.X K1)) (Baek et al. 2026) (Frontier Pre-training at Microsoft AI) (Team et al. 2026c), and the shares are our calculation. Where a report gives only days, all GPUs are counted for all days.

Three observations follow from the table and from ten further runs in the box below.

- **Large dense models on older chips** mostly delivered about 0.3. The seven runs that we found have an average of 0.29.
- **Mixtures of experts** delivered less in most cases. One known reason is that the exchange between the experts adds communication [DeepSeek-AI et al. 2024a, Section 3.2 Evaluations, ‘Training Costs’], although DeepSeek states that its optimisations nevertheless led to a relatively high utilisation [DeepSeek-AI et al. 2024a, Section 3.2 Evaluations, ‘Training Costs’]. DeepSeek-V3 is an exception. Its software was designed for one particular cluster, and its hours probably exclude lost time. Most of its matrix products used 8-bit numbers [DeepSeek-AI et al. 2024b, Section 3.3 FP8 Training, ‘3.3.1 Mixed Precision Framework’], but three others in the table also used such numbers and delivered less.
- **Newer chips** (B200, GB200, and GB300) show no clear difference. All our runs on them are mixtures of experts, and the five whose share we calculated delivered 0.18 on average, against 0.22 on the older chips. These few values differ too much among themselves for a conclusion. A lower share would be plausible, because the peak rate increased by a factor of 2.5 from the H100 to the GB200, and the same share requires 2.5 times as much work from each GPU.

From these runs we derive the planning values of this lecture. They refer to at most about 16,000 GPUs and to the 16-bit peak rate, which is 312 TFLOP/s for the A100, 989 for the H-type chips, 2,250 for the B200 and Beam’s GB300, and 2,500 for the GB200.

| Chips                         | Models                                  | Delivered share |        Range | Finished runs behind it |
|:------------------------------|:----------------------------------------|----------------:|-------------:|------------------------:|
| A100, H100, H800, H200, GH200 | dense, from about 30 billion parameters |            0.30 | 0.20 to 0.40 |                       7 |
| the same                      | mixture of experts                      |            0.20 | 0.15 to 0.35 |                       4 |
| B200, GB200, GB300            | mixture of experts                      |            0.20 | 0.12 to 0.35 |                       6 |

These values summarise a few published runs and carry no probability. One dense run in the table, a continued pretraining in many short segments, lies below its range. For small dense models no value is given, because two published runs with 3 and 8 billion parameters reached only 0.20 and 0.15. In such cases, and for new chips or new software, a short measurement is required (see Lecture 1.6 §5).

**To remember.** Use the measured share of your own software if you have one. Otherwise plan with the share of finished runs of the same kind, and never with the peak rate or with the best published run.

Ten further runs, and what the published hours contain

The planning values rest on eighteen runs whose share can be calculated from hours, and on one that states only utilisation and time. Ten of the eighteen are listed here with what their hours contain.

| Run                       | Chip  | Tokens                                                                           | GPU-hours                                                                                                                                                             |        Share |
|:--------------------------|:------|:---------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------:|
| Llama 3.1 70B             | H100  | about 15T [Meta, Llama 3.1 model card, Training Data]                            | 7.0M [Meta, Llama 3.1 model card, Hardware and Software], all stages by our reading                                                                                   |         0.28 |
| Llama 3.1 8B              | H100  | about 15T                                                                        | 1.46M [Meta, Llama 3.1 model card, Hardware and Software], all stages by our reading                                                                                  |         0.15 |
| BLOOM 176B                | A100  | 366B [Workshop et al. 2022, Table 3]                                             | 1.08M [Workshop et al. 2022, Section 3.4 Engineering, ‘3.4.1 Hardware’]                                                                                               |         0.32 |
| Apertus 70B               | GH200 | 15T [Apertus team 2025, Table 2]                                                 | about 6M [Apertus team 2025, Section 6.2 Full Training Run Performance], without failures and downtime [Apertus team 2025, Section 6.2 Full Training Run Performance] | at most 0.29 |
| SmolLM3 3B                | H100  | 11T [Hugging Face, Smol Training Playbook, The Training Marathon]                | 0.28M [Hugging Face, Smol Training Playbook, Batch size, sequence length and total training for 30B tokens, ‘Estimating Ablation Cost’]                               |         0.20 |
| DeepSeek 67B              | H800  | rate only                                                                        | 0.30M for each trillion tokens [DeepSeek-AI et al. 2024a, Section 3.2 Evaluations, ‘Training Costs’]                                                                  |         0.38 |
| DeepSeek-V2, 21B active   | H800  | 8.1T [DeepSeek-AI et al. 2024a, Section 1 Introduction]                          | 0.17M for each trillion tokens                                                                                                                                        |         0.20 |
| MinervaE, 3.4B active     | A100  | 8.25T [Moroni et al. 2026 (MinervaE), Section 3.3 Pretraining]                   | 0.96M [Moroni et al. 2026 (MinervaE), Appendix D Pre-training Details]                                                                                                |         0.16 |
| Soofi S, 3.2B active      | B200  | 27T [Soofi-Team et al. 2026, ¶15]                                                | 0.25M [Soofi-Team et al. 2026, Section 2.4 Compute Infrastructure]                                                                                                    |         0.25 |
| LLaDA MoE v2, 3.4B active | B200  | 23.5T [Zhu et al. 2026 (LLaDA MoE v2), Section 4 Training Large-Scale MoE dLLMs] | about 0.46M [Zhu et al. 2026 (LLaDA MoE v2), B.2 Pretraining]                                                                                                         |         0.13 |

The sources are Meta’s model card and the reports on the other models (Meta, Llama 3.1 model card) (Workshop et al. 2022) (Apertus team 2025) (Hugging Face, Smol Training Playbook) (DeepSeek-AI et al. 2024a) (Moroni et al. 2026 (MinervaE)) (Soofi-Team et al. 2026) (Zhu et al. 2026 (LLaDA MoE v2)).

**Inputs of the first table.** The shares there can be calculated again from the active parameters and the tokens. Olmo 3 32B processed 5.5 trillion tokens by its report. The list of its checkpoints leads to 5.70 trillion and a share of 0.31 (see Lecture 10.1 §3). Apertus 1.5 70B read 2 trillion [Apertus et al. 2026, Section 1 Introduction]. DeepSeek-V3 has 37 billion active parameters and 14.8 trillion tokens (§4). For A.X K1 the values are 33 billion [Cheon et al. 2026 (A.X K1), Section 2.2 Model Configuration] and 10 trillion [Cheon et al. 2026 (A.X K1), Abstract], and for A.X K2 33 billion [Baek et al. 2026, Section 1 Introduction] and 8.2 trillion [Baek et al. 2026, Section 3.1 Pre-Training Dataset]. MAI-Base-2 has 80 billion [Frontier Pre-training at Microsoft AI, ¶1] and 50 trillion [Frontier Pre-training at Microsoft AI, ¶57], and Beam 23.4 billion [Team et al. 2026c, Abstract] and 23.8 trillion [Team et al. 2026c, Abstract] on 6,144 GPUs [Team et al. 2026c, Table 24] (Apertus et al. 2026) (Cheon et al. 2026 (A.X K1)) (Baek et al. 2026).

**What the hours contain.** We read Meta’s hours as those of all stages, so they are divided by our factor of 1.1 before the share is calculated. If they covered only the pretraining, the three shares would be 0.35, 0.25, and 0.14 in place of 0.38, 0.28, and 0.15. For the models of DeepSeek, the total is a rate multiplied by the tokens. It therefore probably leaves out lost time, and their shares are probably upper values. The hours of Apertus 1.5 70B are those of the logged jobs, without idle reserved time [Apertus et al. 2026, Section 6.3 Energy Consumption], so its share is an upper value as well. For A.X K1 and A.X K2, all GPUs are counted for the whole duration, so their shares can be higher than stated. The same holds for Beam, whose 21.9 days contain 1.7 days in which the cluster had other uses [Team et al. 2026c, Section 6.6 Goodput, ‘Tracking Interruptions and Retained Progress’]. Without them its share would be 0.14. The H200 and the GPU in the GH200 are given the peak rate of the H100, which is our assumption.

**The range for Blackwell chips.** The upper end of 0.35 comes from Mistral Large 4. Its report states no number of tokens, but a utilisation of 36% and an effective training time of 94.1% [Mistral Large 4, Section 2.3 Training], and the product is 0.34. This share is somewhat too high for our purpose, because the report counts the operations of the attention as well [Mistral Large 4, Section 2.3 Training], which our factor of 6 leaves out. The other five have an average of 0.18. We plan with 0.20, which is thus somewhat optimistic for thousands of GPUs, since the two largest runs with calculated shares, MAI-Base-2 and Beam, both lie below it.

**Number format.** All shares here refer to the 16-bit peak, but five of the mixtures of experts used 8-bit numbers for a part of their products: DeepSeek-V3, A.X K1 [Cheon et al. 2026 (A.X K1), Section 3.5 Memory Management and Training Efficiency], A.X K2 [Baek et al. 2026, Section 3.7 Parallelism and Training Efficiency], MAI-Base-2 [Frontier Pre-training at Microsoft AI, t2], and Mistral Large 4 [Mistral Large 4, Section 2.3 Training] (DeepSeek-AI et al. 2024b). In theory such products are twice as fast [DeepSeek-AI et al. 2024b, Section 3.3 FP8 Training, ‘3.3.1 Mixed Precision Framework’]. The two runs behind the upper end of 0.35, DeepSeek-V3 and Mistral Large 4, both belong to the five, so a plan with 16-bit numbers should not count on this value. The format is not the only reason for their high shares. MAI-Base-2 delivered 0.18 with it, and A.X K1 gained only about a tenth [Cheon et al. 2026 (A.X K1), Section 3.5 Memory Management and Training Efficiency].

**The value for mixtures of experts on older chips.** The four runs have an average of 0.22. It is rounded down, because two of them probably leave out lost time.

> **Calculation.** The four mixtures of experts on older chips: Shares: 0.35, 0.20, 0.21, 0.16; Geometric mean: 0.22

All averages are geometric means. The runs were not selected at random, and teams are more likely to publish a successful run.

**To remember.** Two published numbers of GPU-hours are comparable only if both include lost time and cover the same stages.

### Stages after pretraining

The pretraining is followed by further stages (see Lecture 0.1 §1), whose compute depends on the kind of model.

**Limited reinforcement learning.** In DeepSeek-V3 the later stages added 5% to the GPU-hours of the pretraining, almost all of it for the extension of the context, and in Olmo 3 Think 32B 16% (see Lecture 0.1 §2). For such models we multiply by 1.1, with a range from 1.05 to 1.25. The upper end is assumed.

> **Calculation.** Hours after pretraining: DeepSeek-V3: 2.788M ÷ 2.664M = 1.05; Olmo 3 Think 32B: 1.217M ÷ 1.050M = 1.16

**Extensive reinforcement learning.** A model that is trained to solve long tasks in many steps can require a second run of its own size. Beam used up to 2.2 times as many GPU-hours for reinforcement learning as for pretraining. Its authors believe this to be one of the largest such runs by any open laboratory [Team et al. 2026c, Section 1 Introduction]. The number is therefore a high case and not a typical value.

> **Calculation.** GPU time of Beam: Pretraining: 6,144 GPUs × 21.9 days × 24 h = 3.2M GPU-hours; Reinforcement learning, at most: 10,500 GPUs × 28 days × 24 h = 7.1M; 7.1M ÷ 3.2M = 2.2

A percentage is not a suitable estimate for the second kind. The hours follow from the number of responses, their length, and the measured speed of generation (see Lecture 6.5), and this run receives a line of its own in the plan. For Llama 3, Meta chose direct preference optimisation, which required less compute than an established method of reinforcement learning [Grattafiori et al. 2024, Section 4.1 Modeling, ‘4.1.4 Direct Preference Optimization’], so the running example keeps the factor 1.1.

**To remember.** Add about a tenth for a short post-training. Calculate extensive reinforcement learning as a second run, because it can exceed the pretraining.

#### Images in the budget (research level)

Three items change if the model is to accept images. Visual tokens are a part of the token budget and pass through the language model like text, so they are already contained in the hours if they are counted as tokens. The encoder, which converts images into vectors, adds work of its own. This work is small beside a large model, but the servers that are set aside for it may be more. The system Maestro gave the encoder 12.5% more GPUs [Yuan et al. 2026 (Maestro), Section 4.1 Vision-Language Model Training] to reach the speed of text-only training. Finally, the encoder is often trained first, in a run that a plan can easily omit. For Mistral Large 4 this was a model of 1.6 billion parameters, trained over 8 trillion tokens [Mistral Large 4, Section 2.3.2 Vision encoder]. By the rule of 6 operations its cost is of the order of one per cent of the main run, but it has its own data, schedule, and failures (see Lecture 3.5 §3).

**To remember.** Include the encoder’s own training run in the schedule, even if its compute is small.

## 2. From GPU-hours to days

**In short.** The duration is the GPU-hours divided by the number of GPUs. The running example takes 99 days on 16,384 GPUs, with a range from 74 to 149 days. More GPUs shorten the run by less than in proportion, because a larger job is interrupted more often. With the same recovery from failures, eight times the GPUs would make it only about five times as fast. A slow restart, with the times assumed in Lecture 5.3, would lengthen it to 112 days. Spare servers, tests, and the preparation of the run are additional.

The same number of GPU-hours can be spent on many GPUs in a short time or on few in a long time (see Lecture 0.1 §3). The number of GPUs is therefore the second decision of the plan, and it changes the hours as well.

### Number of GPUs and duration

On 16,384 GPUs, one day contains about 393,000 GPU-hours. The final run with its 39.0M GPU-hours therefore takes 99 days. Over the range of the delivered share, from 0.40 to 0.20, it takes 74 to 149 days. The hours that Meta published correspond to 78 days on as many GPUs. The real run probably took longer, because the report gives 16,000 GPUs only as a maximum.

> **Calculation.** Duration of the final run: 16,384 GPUs × 24 h = 393,216 GPU-hours a day; 39.0M ÷ 393,216 = 99 days; With a share of 0.40: 74 days, and with 0.20: 149 days

If the run has to finish earlier, more GPUs can be used, up to a limit. In a larger job, failures are more frequent, so the effective training time decreases (see Lecture 1.4 §3). The table repeats the calculation for three sizes. It uses the rate of interruptions of Llama 3, a checkpoint every 15 minutes that stalls the job for half a minute, and a restart of 5 minutes (see Lecture 5.3 §1).

|    GPUs | Effective training time | GPU-hours | Days |   Cost at \$2 |
|--------:|------------------------:|----------:|-----:|--------------:|
|   4,096 |                     95% |     37.1M |  377 |  \$74 million |
|  16,384 |                     90% |     39.0M |   99 |  \$78 million |
| 131,072 |                     55% |     64.3M |   20 | \$129 million |

With eight times the GPUs, the run is only 4.9 times as fast, and it costs two thirds more. The table assumes that the utilisation within a step remains the same, whereas a larger job usually communicates more, and the global batch size also cannot increase without limit. On the other hand, better recovery reduces the loss at large size (see Lecture 5.3 §5).

> **Calculation.** The same work on fewer and on more GPUs: Effective training time by the exact form of Lecture 1.4: 95%, 90%, and 55%; 4,096 GPUs: 39.0M × 90% ÷ 95% = 37.1M GPU-hours, or 377 days; 131,072 GPUs: 39.0M × 90% ÷ 55% = 64.3M, or 20 days; 99 ÷ 20.4 = 4.9 times as fast; From unrounded values

**To remember.** More GPUs save time and cost additional GPU-hours. Calculate the hours again for each number of GPUs, because the delivered share changes with the size of the job.

### The effect of a slow restart

The delivered share of 0.30 corresponds to a utilisation of 33% and an effective training time of 90%. The 90% presuppose a fast restart of 5 minutes. Lecture 5.3 §1 also calculates a slow one of 27 minutes, which leaves 80%. Both times are assumed. The slow one describes default settings and manual work, and not Meta’s run. With it, the plan changes as follows: the final run requires 44.0M GPU-hours in place of 39.0M, it takes 112 days in place of 99, and it costs about \$10 million more.

> **Calculation.** The plan with a slow restart: 39.0M × 90% ÷ 80% = 44.0M GPU-hours; ÷ 393,216 a day = 112 days; 4.9M more GPU-hours at \$2 = \$9.8 million; From unrounded values

**To remember.** Every per cent of the time that is lost to failures is added to the duration and to the cost. Take this share from a tested restart, and not from an assumption.

### The schedule around the run

Three additions to the days of the run and to its servers are usually necessary.

- **Spare servers.** Failed servers have to be replaced at once. For the running example, Lecture 5.3 §4 derives ten spare servers, or 0.5% of the 2,048, under the assumption that a failed server is replaced within a day. Over 99 days they cost about \$0.4 million. [Calculation: Cost of ten spare servers: 80 GPUs × 24 h × 99 days × \$2 = \$0.38 million; 80 ÷ 16,384 = 0.5%]
- **Tests before the run.** A new cluster has to be tested and repaired before the run. In two published installations, about one new server in ten was faulty (see Lecture 5.5 §6).
- **Work between and after the stages.** Evaluation, decisions, and safety work take time in which the large block may not be needed (see Lecture 0.1 §3).

The plan should therefore contain two dates: the day on which the servers are available, and the day on which the run can really start. §4 uses the difference between them.

**To remember.** Reserve more servers than the job uses and more days than the run takes, and state the reason for each addition.

### From a fixed block to a model

In many projects the servers are fixed and the model is not. The calculation can then be reversed. Suppose that a team has 2,048 H100 GPUs for 90 days, or 4.42M GPU-hours. About 4.0M of them remain for the pretraining. At a delivered share of 0.30 they perform 4.3 × 10²⁴ operations. If the team wants to train on 15 trillion tokens, the largest dense model has about 48 billion parameters.

> **Calculation.** The largest model for a given block: 2,048 GPUs × 90 days × 24 h = 4.42M GPU-hours, ÷ 1.1 = 4.02M for the pretraining; × 3,600 s × 989 TFLOP/s × 0.30 = 4.3 × 10²⁴ operations; ÷ (6 × 15 trillion tokens) = 48 billion parameters

**To remember.** A fixed block and the tokens determine the largest possible model. Plan with less, to allow for a lower delivered share.

A published plan and its outcome

The open project Marin described both the plan and the end of a run on a fixed block. It had 768 GB200 GPUs [Architecture Decisions for Marin 535B-A23B, Background] from 15 July 2026 and a deadline in December. It divided the time into about 25 days of preparation, 80 of training, and 15 of reserve [Architecture Decisions for Marin 535B-A23B, Sizing the model]. The model was chosen to fit this schedule. A test indicated 85 days for 20 trillion tokens [Architecture Decisions for Marin 535B-A23B, Sizing the model].

Counted from 15 July, the training would have ended on 28 October, and with the reserve on 12 November. It ended on 5 November, after 18 trillion tokens [Architecture Decisions for Marin 535B-A23B, ¶1]. The run therefore finished within its reserve, but with 10% fewer tokens than in the test. The texts that we read do not state the first day of the run or the time lost.

**To remember.** A fixed block should also contain time for the preparation and a reserve. In this case the end of the run fell into the reserve.

## 3. Power and energy

**In short.** Power is stated for the chips, for all IT equipment, or for the whole facility, and each of these is larger than the one before. The chips of the running example are rated at 11.5 MW and the IT equipment at about 24 MW. The facility needs about 33 MW at peak and, by our estimate, about 22 MW on average. The final run consumes about 53 GWh, which costs about 6% of the assumed rent. Energy is thus a small part of the cost, but the power connection can decide where and when a large cluster can be operated.

Accelerators can be used only where sufficient electricity and cooling are available. A team that rents its servers pays for both within the rent in most cases. A team that builds its own site has to arrange them years in advance.

### From the chip to the facility

*Power* is a rate and is measured in kilowatts or megawatts (MW). *Energy* is power multiplied by time and is measured in kilowatt-hours (kWh). A value in megawatts can refer to three different quantities.

- **Chip power** is what the accelerators draw. Its limit is the thermal design power of the data sheet, 700 W for an H100.
- **IT power** includes the CPUs, the memory, the network, and the storage.
- **Facility power** also includes the cooling and the losses in the supply. The ratio of facility power to IT power is the power usage effectiveness (PUE).

The calculation begins with the server. A report of the Lawrence Berkeley National Laboratory gives 10.2 kW [LBNL 2024, US data center energy report, AI Servers] as the rated power of a server with eight H100 GPUs. This is 1.82 times the rated power of its GPUs. For the two further steps we use factors of the research group Epoch AI for peak operation: all IT equipment draws 1.14 times the power of the servers, and the facility 1.4 times [Epoch AI, power by component, Learn more about this graph] the power of the IT equipment. The first was derived from a GB200 system, and the second from values for several kinds of large data centres, so their use for an H100 cluster is our assumption.

| Quantity for 16,384 H100 GPUs          | Calculation                           |   Power |
|:---------------------------------------|:--------------------------------------|--------:|
| Chips, rated                           | 16,384 × 700 W                        | 11.5 MW |
| Servers, rated                         | 2,048 × 10.2 kW                       |   21 MW |
| IT equipment, rated                    | × 1.14                                |   24 MW |
| Facility at peak                       | × 1.4                                 |   33 MW |
| Facility on average during pretraining | estimated from another run, see below |   22 MW |

The site has to be designed for the peak of 33 MW, although the average is lower.

> **Calculation.** Power of the running example: Chips: 16,384 × 700 W = 11.5 MW; Servers: 2,048 × 10.2 kW = 20.9 MW, where 10.2 kW ÷ (8 × 700 W) = 1.82; IT equipment: × 1.14 = 23.8 MW; Facility at peak: × 1.4 = 33 MW, or 2.9 times the chips

**To remember.** At peak, a facility with H100 servers needs almost three times the rated power of its chips, by partly assumed factors. Before two values in megawatts are compared, establish whether they refer to chips, IT equipment, or the facility.

### Energy of the run and its cost

The energy follows from the average power, and this has to be measured. The cost study of Olmo 3 reports 1.42 million kWh at the data centre for 1.05 million GPU-hours of pretraining [Morrison et al. 2026, Table 4] on H100 GPUs. This is 1.35 kWh for each GPU-hour. Only the power of the GPUs was measured, about 650 W. The factors for the other IT equipment, 1.74, and for the building, 1.2, are estimates.

For 16,384 GPUs this rate gives the 22 MW of the table. An independent source supports the part of the servers. From measurements, the Lawrence Berkeley report estimates an average of 7.9 kW for a server with eight H100 GPUs in training at full computational load [LBNL 2024, US data center energy report, Accelerated Server Operational Parameters], which leads to 22 MW as well if the same assumptions are made for the network and the building.

> **Calculation.** Two estimates of the average power: Olmo 3: 1.35 kW for each GPU × 16,384 = 22 MW; Lawrence Berkeley: 2,048 × 7.9 kW × 1.14 × 1.2 = 22 MW

At the same rate, the final run of the running example consumes 53 GWh. With 8.34 cents for each kWh [Epoch AI, data centre cost, Learn more about this graph], an average of industrial prices in the United States in 2024, this energy costs \$4.4 million. This is about 6% of the rent assumed in §4, or 11 cents of each \$2.

> **Calculation.** Energy of the final run: Measured: 1,422,705 kWh ÷ 1,050,287 GPU-hours = 1.35 kWh for each GPU-hour; Average power: 1.35 kW × 16,384 = 22 MW; 39.0M GPU-hours × 1.35 kWh = 53 GWh; × 8.34 cents = \$4.4 million, or 5.6% of \$78 million; For one GPU-hour: 11 cents

**To remember.** Energy is a small part of the cost of a run on current accelerators. The hardware is the larger part, so idle servers are expensive even when they draw little power.

### Sites and lead times

The largest known site in December 2026 has an estimated IT power of 1,246 MW [Epoch AI, data centre database, ¶7], about 50 times that of the running example. For the time until a site is available, Epoch AI gives rough estimates by a laboratory’s investment in compute (Epoch AI, lead times).

> **Calculation.** The run and the largest site: 1,246 MW ÷ 24 MW = 52

| What has to be done                             | Investment in compute                                                                                                                          |         Lead time |
|:------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------|------------------:|
| Rent GPUs                                       | below \$30 million [Epoch AI, lead times, Lead times are getting longer, causing investments (and hence compute scaling) to slow do…]          |           about 0 |
| Buy GPUs                                        | \$30 million to \$1 billion [Epoch AI, lead times, Lead times are getting longer, causing investments (and hence compute scaling) to slow do…] | about half a year |
| Build a data centre                             | \$3 billion [Epoch AI, lead times, Lead times are getting longer, causing investments (and hence compute scaling) to slow do…]                 |      1 to 2 years |
| Build a very large data centre or a power plant | \$10 to 30 billion [Epoch AI, lead times, Lead times are getting longer, causing investments (and hence compute scaling) to slow do…]          |      2 to 3 years |

With 16,384 GPUs and a rent of \$78 million, the running example belongs to the second row, but one run alone rarely justifies a purchase (§5). The lead time of about zero for renting presupposes a market with free capacity, which was not the case in early 2026 (§4).

The connection to the electricity grid can take even longer. According to the International Energy Agency, the waiting time is “as long as five to ten years in many jurisdictions” [IEA 2026, Energy and AI, Section 1.3 Physical bottlenecks].

The operator of the site needs three values from the plan: the peak power, the energy, and the speed at which the load can change (see Lecture 5.1 §5).

**To remember.** The larger the cluster, the earlier it has to be arranged. For the largest ones, the power connection and the building determine the schedule, and not the purchase of the chips.

Average and peak values of the PUE

Two kinds of PUE appear in the sources of this section, and they should not be compared. The usual one is an average over a year. The 1.4 of Epoch AI is a *peak* value, calculated at maximum utilisation [Epoch AI, power by component, Learn more about this graph]. In its model of the cost of a data centre, the same group uses 1.14, from estimates of the energy use [Epoch AI, data centre cost, Learn more about this graph]. The cost study of Olmo 3 uses 1.2 for its own site [Morrison et al. 2026, Table 1].

This study measured the power of the GPUs in pretraining, 620 to 649 W on average [Morrison et al. 2026, Appendix B RLVR engineering details, ‘Power profiles across stages’], and multiplied it by 1.74 for the rest of the IT equipment, a factor from Epoch AI [Morrison et al. 2026, Section 3.1 Operational impacts], and by the PUE. Its factor and those of Epoch AI in the table are therefore not independent. The peak of 33 MW exceeds the average of 22 MW for two reasons: the servers draw about 78% of their rated power on average, and the PUE is 1.2 in place of 1.4.

For GB200 systems, Epoch AI estimates that a server draws 1.53 times the power of its GPUs, so the whole factor from the chips to the facility is 2.44. For servers with the H100 it is 2.9 by our calculation. The larger factor results from the rated power of the server.

The sudden change of the load has been observed directly. The International Energy Agency cites a block used for training whose load increased from 6 to 30 MW in 0.25 seconds [IEA 2026, Energy and AI, AI is changing data centre load profiles and making electricity storage an essential tool].

**To remember.** Use a peak value for the design of a site, and an average value for its energy.

## 4. Procurement of compute

**In short.** Reserved servers are paid for whether or not they are used. The buyer therefore weighs two risks, paying for idle servers and running out of time. The largest public block of H100s that we found is large enough for a run like DeepSeek-V3, but not for one like Llama 3 405B. A larger run requires a private contract or servers of its own. According to one market analyst, such contracts usually last at least half a year, which can be longer than the run, so other work has to be planned for the remaining time. At an assumed price of \$2 for a GPU-hour, the running example costs \$78 million. Where the length of the reservation can be chosen, it should exceed the central estimate of the run, and by more if late servers are expensive or uncertain.

The previous sections determined how many accelerators the run requires, for how long, and with how much power. A team now has to obtain them, and at this point the uncertainty of the plan becomes a financial risk. A reservation has a fixed beginning and a fixed end, whereas the duration of the run is known only as a range. The team therefore commits itself to a quantity and a period before it knows how much of them it will use.

The running example needs 39.0M GPU-hours, or 99 days on 16,384 H100 GPUs. This is the central estimate, and the range is 74 to 149 days (§2).

### Forms of capacity

Accelerators can be rented by the hour, reserved for a period, or owned. These forms differ in what the provider promises and in the risk that remains with the buyer.

| Form                   | What the provider promises                                         | What the buyer risks                             |
|:-----------------------|:-------------------------------------------------------------------|:-------------------------------------------------|
| On demand              | servers by the hour, if any are free                               | none are free when needed                        |
| Reservation of a block | a fixed number of servers between two dates                        | the run starts late, or is unfinished at the end |
| Commitment             | a quantity for a long term, often a year or more, at a lower price | the need ends before the term does               |
| Ownership (§5)         | nothing, since the buyer operates the servers                      | the servers stand idle or lose value             |

In a synchronous training job all servers wait for one another at every step, so the job needs all of them at the same time. On-demand capacity cannot be relied on for this. SemiAnalysis, a firm that analyses the market and also arranges rentals, reported that in early 2026 on-demand capacity was sold out for all types of GPU [The Great GPU Shortage – Rental Capacity – Launching our H10, ¶5].

**To remember.** A run on thousands of accelerators requires servers that are reserved, committed, or owned.

### Size and terms of public blocks

Some providers sell blocks from a public price list. A planner first establishes whether the run fits into such a block. The table shows the terms of the two products whose documentation we read in December 2026. The sizes for Amazon refer to its servers with eight GPUs. Google offers servers with GPUs as well as its own accelerators, the TPUs, in a product called *calendar mode*. The pages that we read state a largest size only for the TPUs, so the table contains these.

|               | Amazon EC2 Capacity Blocks                                                                                                                                                                                                                                                                                                          | Google Cloud TPUs in calendar mode                                                                                                                                                                                           |
|:--------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Longest block | 182 days [Amazon, how Capacity Blocks work, How Amazon EC2 Capacity Blocks work]                                                                                                                                                                                                                                                    | 90 days [Google Cloud, calendar mode, Request a future reservation for up to 90 days (in calendar mode)]                                                                                                                     |
| Largest size  | 64 servers in a block and 256 in all [Amazon, Capacity Blocks guide, Capacity Blocks for ML], or 512 and 2,048 GPUs, but not for every type and region [Amazon, Capacity Blocks guide, Supported instance types and Regions]                                                                                                        | 4,096 chips in a request [Google Cloud, calendar mode, Limitations]                                                                                                                                                          |
| Booking       | up to eight weeks ahead [Amazon, Capacity Blocks guide, Capacity Blocks for ML]                                                                                                                                                                                                                                                     | availability shown up to 120 days ahead [Google Cloud, calendar mode, View future availability of TPUs]                                                                                                                      |
| Cancellation  | not allowed [Amazon, Capacity Blocks guide, Considerations]                                                                                                                                                                                                                                                                         | allowed while the start is more than 30 days away [Google Cloud, future reservations, Request lifecycle], and in some cases later                                                                                            |
| At the end    | the servers are terminated 30 or 60 minutes before the end [Amazon, how Capacity Blocks work, How Amazon EC2 Capacity Blocks work]. An extension is possible to 182 days in total [Amazon, extending Capacity Blocks, Extend Capacity Blocks], if capacity is available [Amazon, extending Capacity Blocks, Extend Capacity Blocks] | the reservation and the TPUs in it are deleted [Google Cloud, calendar mode, Request a future reservation for up to 90 days (in calendar mode)], and a request cannot be modified [Google Cloud, calendar mode, Limitations] |

The terms are taken from the documentation of the two providers (Amazon, how Capacity Blocks work) (Amazon, Capacity Blocks guide) (Amazon, extending Capacity Blocks) (Google Cloud, calendar mode) (Google Cloud, future reservations). In both products the buyer bears the risk of a delay. The block does not wait for a late run, and a slow run may not receive an extension.

In Amazon’s offer, 2,048 GPUs for 182 days are 8.9M GPU-hours.

> **Calculation.** Largest public block of H100s: 2,048 GPUs × 182 days × 24 h = 8.9M GPU-hours

**A run that is small enough.** DeepSeek-V3 has 37 billion active parameters and was trained on 14.8 trillion tokens [DeepSeek-AI et al. 2024b, Section 6 Conclusion, Limitations, and Future Directions]. With the planning value of 0.20 for a mixture of experts, the final run requires 5.08M GPU-hours, or 103 days on 2,048 GPUs. The real run used 2.788M GPU-hours [DeepSeek-AI et al. 2024b, Section 1 Introduction], or 57 days on as many GPUs. The plan is longer mainly because the share of 0.20 is cautious.

> **Calculation.** Hours and days of DeepSeek-V3: 6 × 37 billion active parameters × 14.8 trillion tokens = 3.29 × 10²⁴ operations; ÷ (989 TFLOP/s × 0.20 × 3,600 s) = 4.61M GPU-hours; × 1.1 for later stages = 5.08M; ÷ (2,048 GPUs × 24 h) = 103 days; Real run: 2.788M ÷ (2,048 × 24 h) = 57 days

The run would need all four blocks on the same dates, in a region that offers this size, and one fast network between them. Amazon promises that servers stand close together [Amazon, Capacity Blocks guide, Capacity Blocks for ML] within a block, and its page does not state whether this holds between blocks.

**A run that is too large.** The 39.0M GPU-hours of the running example are more than four times what the offer allows. This run requires a private contract or owned servers. According to SemiAnalysis, most of the rental market runs on contracts of six months or longer [The Great GPU Shortage – Rental Capacity – Launching our H10, Introducing the SemiAnalysis 1Y H100 contract price index], and in 2026 most large specialised GPU clouds prefer at least a year [The Great GPU Shortage – Rental Capacity – Launching our H10, Introducing the SemiAnalysis 1Y H100 contract price index]. Contracts from three months upward [The Great GPU Shortage – Rental Capacity – Launching our H10, GPU Rental Market Structure Today] also exist, but a block of 16,384 GPUs for so short a time may be hard to obtain.

**To remember.** Compare the hours of the run with the largest public block. A run that exceeds it requires a private contract, which will probably last longer than the run.

### Price of an accelerator-hour

The cost of a run is its hours multiplied by a price. **This lecture assumes \$2 for an hour of an H100-class GPU.** The value stands for a contract of about a year. It is supported by a survey of SemiAnalysis, in which such a contract cost \$1.70 per hour at the low point in October 2025 and \$2.35 in March 2026 [The Great GPU Shortage – Rental Capacity – Launching our H10, ¶4]. The firm is not a neutral source here, because it takes part in such deals [The Great GPU Shortage – Rental Capacity – Launching our H10, ¶8]. We found no survey after March 2026, and the price was rising at that time, so \$2 may be too low for a contract signed today. At \$2.35 the running example would cost \$92 million. As a range we take the one that Epoch AI assumes for a similar chip in 2024 and 2025, \$1.50 to \$3.00 [Epoch AI, R&D and training compute, Breaking down MiniMax and Z.ai’s compute spending].

> **Calculation.** The plan at the last surveyed price: 39.0M GPU-hours × \$2.35 = \$92 million

Public list prices can be much higher. Amazon listed the H100 in its blocks at \$5.970 per hour [Amazon, Capacity Blocks prices, P5 Pricing] on 23 December 2026, the same in every region of the list. Two reasons are likely: the price applies to short periods, and large customers negotiate. Cottier et al., in a study of the cost of training, asked cloud providers for a few offers and found that actual prices can be substantially lower than the listed ones [Cottier et al. 2024, A.5 Cloud price selection].

We have no source for what a rent usually includes. To our knowledge, it covers the server, its network, the electricity, and the operation of the building. Storage for the data and the checkpoints, the transfer of data, and support can be charged separately. An offer has to state this, because two prices are comparable only if they include the same items.

At \$2, the 39.0M GPU-hours of the running example cost \$78 million.

> **Calculation.** Cost at the assumed price: 39.0M GPU-hours × \$2 = \$78 million

**To remember.** Use \$2, with a range from \$1.50 to \$3.00, for a first estimate of a long contract for H100-class GPUs. Replace it by a written offer with a date and a list of what is included before you decide.

Public prices in December 2026

The table lists the public prices that we hold with a date. All of them change, and Amazon states that its prices are updated monthly [Amazon, Capacity Blocks prices, Announcement: Capacity Blocks Pricing Update]. They show how much the form of the contract matters, and they do not rank the providers.

| Offer                                         | Accelerator  |                                                       Price for one hour | Date and what is known about its scope                                                                                                                      |
|:----------------------------------------------|:-------------|-------------------------------------------------------------------------:|:------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Amazon, Capacity Block                        | H100         |                                                                  \$5.970 | 23 December 2026, reservation fee only, the operating system is charged separately [Amazon, Capacity Blocks prices, Why Amazon EC2 Capacity Blocks for ML?] |
| Amazon, Capacity Block                        | GB200        |                   \$10.582 [Amazon, Capacity Blocks prices, P6e Pricing] | the same, Dallas only                                                                                                                                       |
| Google, calendar mode                         | TPU Ironwood |                                                                   \$8.40 | 23 December 2026, Iowa region                                                                                                                               |
| Google, on demand                             | TPU Ironwood |                                                                  \$12.00 | the same                                                                                                                                                    |
| Spheron, a marketplace, on demand             | H100         | \$2.86 [torch.compile and CUDA Graphs for LLM Inference: Production, ¶2] | 6 December 2026, from a post of the company                                                                                                                 |
| Contracts of one year, survey by SemiAnalysis | H100         |                                                         \$1.70 to \$2.35 | October 2025 and March 2026, negotiated prices                                                                                                              |

The sources are the price lists of Amazon and Google, the post, and the survey (Amazon, Capacity Blocks prices) (Google Cloud, TPU prices) (torch.compile and CUDA Graphs for LLM Inference: Production) (The Great GPU Shortage – Rental Capacity – Launching our H10). The lowest on-demand price in the table is about a fifth above the highest contract price, and it says nothing about whether thousands of GPUs with a common network could be had at this price.

**To remember.** Read a price together with its date, the duration of the contract, the number of servers on offer, and the items that it includes.

Comparison of two chips by the price of the same work

A newer chip costs more for each hour and performs more work in it, so hourly prices of different chips cannot be compared directly. The price of the same work can. It is proportional to the hourly price divided by the delivered rate, that is, by the peak rate multiplied by the delivered share.

As an example, take the two list prices of one provider in the box above, \$5.970 for the H100 and \$10.582 for the GB200. The peak rates are 989 and 2,500 TFLOP/s, and for a mixture of experts §1 plans with a share of 0.20 on either chip. One delivered TFLOP/s for an hour then costs \$0.030 on the H100 and \$0.021 on the GB200, about 30% less.

> **Calculation.** Price of the same work: H100: \$5.970 ÷ (989 × 0.20) = \$0.0302; GB200: \$10.582 ÷ (2,500 × 0.20) = \$0.0212; 0.0212 ÷ 0.0302 = 0.70, so 30% less; Equal at a GB200 share of 10.582 ÷ (2,500 × 0.0302) = 0.14

The result depends on the two shares. If the H100 keeps its 0.20, the advantage disappears when the GB200 delivers only 0.14. In §1, two runs on chips of the GB200’s generation, Beam and LLaDA MoE v2, delivered 0.13. It also depends on the offer. In the same list the B200, a chip of the same generation with a peak of 2,250 TFLOP/s, costs \$14.208 [Amazon, Capacity Blocks prices, P6-B200 Pricing]. At a share of 0.20, its work is about 5% more expensive than that of the H100. Lecture 1.6 §6 treats the same comparison with the cost of a port.

> **Calculation.** The B200 in the same comparison: \$14.208 ÷ (2,250 × 0.20) = \$0.0316; 0.0316 ÷ 0.0302 = 1.05

**To remember.** Compare chips by the price of the same work, and measure the delivered share of the team’s own model first.

### Commitment for a year or longer

A long contract has a lower price for each hour, but it can cover far more hours than one run needs. Whether it is the cheaper choice depends on the share of the term that will be used, and on the cost of the alternative. The commitment is cheaper if this share is larger than the ratio of the two prices:

$$
\text{share of the term that is used} \;>\; \frac{\text{price of the commitment}}{\text{price of the alternative}} .
$$

If the 16,384 GPUs can be obtained only for a full year, the contract costs \$287 million at \$2 for an hour. The run uses 99 of the 365 days, or 27%. Without other work, each used hour would cost \$7.35 in place of \$2.

> **Calculation.** A full year for one run: 16,384 GPUs × 365 days × 24 h × \$2 = \$287 million; 99 ÷ 365 days = 27%; \$287 million ÷ 39.0M used GPU-hours = \$7.35

**To remember.** Compare a commitment with the alternative that the team could really obtain. For a run of a few months, a contract of a year is reasonable only if further runs, experiments, or serving fill much of the remaining time.

An example from a price list

In December 2026, Google listed one of its TPUs, called Ironwood, in its Iowa region at \$12.00 per chip-hour on demand, \$8.40 in calendar mode, \$8.40 with a one-year commitment, and \$5.40 with a three-year commitment [Google Cloud, TPU prices, t1]. Against on-demand use, the one-year commitment requires a share of 0.70, and the three-year one 0.45. But on-demand servers may not be available for a large run. A series of blocks at \$8.40 is the more realistic alternative. Against these the one-year commitment saves nothing, and the three-year one requires 0.64 of its term, or about 23 of 36 months.

> **Calculation.** Share of the term that must be used: One year against on demand: 8.40 ÷ 12.00 = 0.70; Three years against on demand: 5.40 ÷ 12.00 = 0.45; Three years against blocks: 5.40 ÷ 8.40 = 0.64, × 36 months = 23 months

**To remember.** The same commitment can look cheap or expensive, depending on the alternative with which it is compared.

### Late start and length of the block

Where the dates can be chosen, as in a public block or a negotiated contract, two problems remain possible. The run may start late, or it may not be finished when the block ends.

**Late start.** Servers that wait for the run cost their full price. The direct loss is the number of GPUs × 24 hours × the price × the days of the delay.

For the running example, one idle day costs \$0.79 million. The loss is smaller if other work that was needed anyway can use the waiting servers (see Lecture 5.5 §4).

> **Calculation.** One idle day: 16,384 GPUs × 24 h × \$2 = \$0.79 million

**Length.** If the block ends too early, the remaining days have to be bought at the last moment, usually at a higher price. A longer block reduces this risk but costs more in any case. The best length follows from the question whether one more day should be added. The additional day always costs the reserved price. If the run is still going on that day, it saves the late price. Adding days is therefore worthwhile until the probability that the run is still going has fallen to the ratio of the two prices:

$$
\text{probability that the run is still going} \;=\; \frac{\text{reserved price}}{\text{late price}} .
$$

This is known as the *newsvendor rule*. The probability refers to the time from the start of the block to the end of the run. It already includes a late start, so no further days are added for it.

**Example.** Suppose that the 16,384 GPUs could be booked for any number of weeks at \$2 for an hour. We found no published probabilities for such runs, so we assume them. The run is equally likely to last anything from 74 to 149 days, so in two of three cases it takes longer than the central estimate of 99 days. It starts late by anything from 0 to 30 days, also equally likely and independent of the duration. The longest case is thus 179 days. The table contains the probability that each block is too short, and the average cost of the block and the late days together.

|    Block | Run not finished | Average cost if late days cost double | Average cost if they cost five times as much |
|---------:|-----------------:|--------------------------------------:|---------------------------------------------:|
|  98 days |              88% |                              \$123.7M |                                     \$193.7M |
| 126 days |              51% |                          **\$115.1M** |                                     \$139.0M |
| 147 days |              23% |                              \$119.4M |                                 **\$125.1M** |
| 182 days |               0% |                              \$143.1M |                                     \$143.1M |

If late days cost double, the ratio of the prices is 0.5, and the best block is the one whose probability is nearest to 50%, 126 days. If they cost five times as much, the ratio is 0.2, and the best block has 147 days. A block of 98 days, about the central estimate, is too short in both cases, because it leaves no time for a late start or for a run that is slower than planned.

> **Calculation.** One row of the table: Block: 126 days × \$0.786 million = \$99.1 million; Days beyond the block, on average: 10.2; At double price: 10.2 × 2 × \$0.786 million = \$16.0 million; Together: \$115.1 million; The other rows follow in the same way, for whole weeks and from unrounded durations

**Figure 1.** The probability that the run is still going, for each day after the start of the block. It falls from 100% to zero between day 74 and day 179. If late days cost twice the reserved price, the best block ends where the probability has fallen to one half, after about 127 days, and not after the 99 days of the central estimate. *Try:* raise the price of late days to five times the reserved price, and the best length grows to about 149 days. *Simplified:* the durations are assumed, single days can be booked, and late servers are always available at the stated price.

Figure 1 shows the rule for single days. The last row of the table stands for a contract of six months. If this is the shortest on offer, it covers even the longest case, and the rule is not needed. On average it costs \$28 million more than the block of 126 days. The servers are then free for about 55 days after the run, and other work in this time can recover the difference. The same length is right if late servers cannot be obtained at any price.

> **Calculation.** Six months against 126 days: \$143.1 − 115.1 million = \$28 million; Average end of the run: day 127, from 112 days of work and 15 of delay; 182 − 127 = 55 days

**To remember.** Where the length can be chosen, reserve more than the central estimate, and more if late capacity is expensive or uncertain.

Derivation of the rule, and its form when idle servers have other work

The rule is named after a seller who has to order newspapers before the demand is known. It follows from the average cost of a block of $B$ days. Let $G$ be the number of accelerators, $p_{\mathrm h}$ the reserved price for an hour, $p_{\mathrm e}$ the late price, and $X$ the day on which the run ends. The cost has two parts, the price of the block and the price of the average number of days beyond it. A run that finishes in time counts as zero days beyond:

$$
24\,G\left[\,p_{\mathrm h}\,B + p_{\mathrm e}\,\mathbb E\big[\max(X - B,\,0)\big]\right].
$$

For the block of 126 days in the example, the first part is \$99.1 million, and the average of 10.2 late days at double price adds \$16.0 million. One more day in the block increases the first part by $p_{\mathrm h}$. It removes one late day, but only in the cases in which the run is still going, so on average it saves $p_{\mathrm e}\Pr(X>B)$. At the lowest cost the two are equal, which is the rule. It assumes that $p_{\mathrm e}$ is larger than $p_{\mathrm h}$.

Now let an idle hour be worth $s$ to other work, with $s < p_{\mathrm h}$. A day that the run does not need then returns $s$. The balance changes, and the best length satisfies

$$
\Pr\big(X > B^\star\big) = \frac{p_{\mathrm h}-s}{p_{\mathrm e}-s} .
$$

This probability is lower than before, so the block is longer. With a reserved price of \$2, a late price of \$4, and a value of \$1 for an idle hour, the best length in the example increases from 127 to 139 days. In whole weeks, the first is the 126 of the table.

> **Calculation.** Best length when idle hours have a value: Without other work: chance 2 ÷ 4 = 0.50, reached at 127 days; With other work: (2 − 1) ÷ (4 − 1) = 0.33, reached at 139 days

**To remember.** Useful work for idle servers justifies a longer block.

### Terms to settle in a contract

A private contract can distribute the risks differently from the public terms above. We found no public contract for a training cluster, so the following list of questions is our own advice.

- **Acceptance.** Which tests must the cluster pass before payment begins (see Lecture 5.5 §6)? Otherwise the buyer pays for servers that do not work yet.
- **Late delivery.** If the supplier is late, do the payments and the end of the contract move by as many days?
- **Failed servers.** How fast are they replaced, and are spare servers included (see Lecture 5.3 §4)?
- **Extension.** Is there a right to extend, and at what price? An agreed price replaces the assumed late price in the rule above.

Before signing, the team should also measure the speed of its own software on a few servers of the same kind. This narrows the range of days, and with it the length that has to be paid for.

**To remember.** Negotiate these terms together with the price, because each of them can change what the used hours really cost.

## 5. Owned hardware

**In short.** An owned server costs almost the same whether it works or not. The cost of a useful hour therefore depends on how much of the time the servers are used, and on how many years they remain useful. An external model of a large American data centre leads to about \$1.8 to \$2.0 for each hour of one installed GB200. Compared with a high list price, owning is cheaper even at low use. Compared with a good negotiated price, it is cheaper only if the servers are busy most of the time for years. For the H100, a rough estimate gives about \$1.80, against the assumed rent of \$2.

A team that trains many models can buy its servers and spread their price over all runs. One run alone hardly ever justifies this, because servers are used for several years and a run lasts a few months.

### The cost of an installed hour

The total cost of ownership includes the purchase price, the electricity, the building, the network, the maintenance, and the interest on the money that is tied up. Divided by all hours in which the server is installed, it gives a cost that can be compared with a rent.

Epoch AI modelled this cost for a data centre with an IT power of 1 GW, which is filled with GB200 systems and owned by a large American cloud company. The result is \$8.5 million for each MW and year [Epoch AI, data centre cost, Learn more about this graph]. The authors describe it as a simplified model that does not give the cost of a particular data centre [Epoch AI, data centre cost, Learn more about this graph].

This value can be converted with the power of one GPU. A rack with 72 of them has a nominal power of 120 kW and is reported to draw 130 to 132 kW under full load [Spheron, GB200 NVL72 guide, GB200 NVL72 Power Consumption and Infrastructure Requirements], according to a marketplace for GPUs. With the other IT equipment this is between 1.9 and 2.1 kW for each GPU. One installed hour then costs between \$1.8 and \$2.0.

> **Calculation.** Cost of an installed hour: 120 kW × 1.14 ÷ 72 GPUs = 1.90 kW, × \$8,500 for each kW and year ÷ 8,760 h = \$1.84; 132 kW × 1.14 ÷ 72 GPUs = 2.09 kW, × \$8,500 ÷ 8,760 h = \$2.03

The lifetime of the servers has a large influence on this result. The same model gives \$13 billion a year for the whole site if the IT equipment is used for three years, and \$7 billion if it is used for seven [Epoch AI, data centre cost, Learn more about this graph]. For one GPU-hour this is about \$3.10 and \$1.70.

> **Calculation.** Three and seven years of life, at the higher power: \$13 billion for each GW and year: \$3.10 an hour; \$7 billion for each GW and year: \$1.67 an hour

**To remember.** The cost of ownership depends mostly on the purchase price and the assumed lifetime. Ask for the lifetime first when you read such a cost.

### When owning is cheaper

An idle server saves only a little electricity. If the owner uses only half of the installed hours, each useful hour therefore costs about twice as much. A rented server, in contrast, is paid for only while it is reserved. Owning is cheaper if

$$
\text{share of the hours that are used} \;>\; \frac{\text{cost of an installed hour}}{\text{rent for an hour}} .
$$

This is the same rule as for a commitment (§4), since a purchase is a commitment for the whole life of the server.

With a cost of \$2.00, the threshold depends on the rent with which it is compared. Against Amazon’s list price of \$10.582 for a GB200 in December 2026, it is 19%. Against an assumed negotiated price of \$2.50, it is 80%. We found no negotiated price for a GB200, so the second threshold is only an illustration.

> **Calculation.** Share of hours above which owning is cheaper: \$2.00 ÷ \$10.582 = 19%; \$2.00 ÷ \$2.50 = 80%

For the H100 there is a rough estimate. The page of Epoch AI, read on 23 December 2026, compares its result with that of an earlier model, which assumed servers with H100 GPUs [Epoch AI, data centre cost, Learn more about this graph] in a site of 100 MW, and in part older costs. It gave \$10.8 million for each MW and year. With the IT power of §3, an installed hour of one H100 then costs about \$1.80, or 90% of the assumed rent of \$2. By this estimate, ownership is cheaper only if the GPUs are used for more than nine tenths of the time, or for about three quarters at the last surveyed rent of \$2.35.

> **Calculation.** Cost of an installed hour of an H100: 10.2 kW ÷ 8 GPUs × 1.14 = 1.45 kW; × \$10,800 for each kW and year ÷ 8,760 h = \$1.79; ÷ \$2.00 = 90%

Three further considerations favour renting. The modelled owner is a very large company, and a small buyer probably pays more. An owner needs a site with sufficient power (§3), and bears the risk that the servers lose their value faster than expected. In favour of owning, the servers are available even in a period of shortage.

**To remember.** Owning is reasonable for an organisation whose servers are busy most of the time for several years. Compare its cost with a rent that you could really obtain, and not with a list price.

From a purchase price to a yearly cost

A purchase is paid once, but its cost has to be spread over the years of use. If the money costs $r$ a year, as interest or as the return that the owner requires, and the server is used for $L$ years, the equal yearly payment is the price multiplied by the capital recovery factor

$$
\frac{r}{1-(1+r)^{-L}} .
$$

At 8%, an interest chosen as an example, the factor is 0.39 for three years, 0.25 for five, and 0.19 for seven. Without interest it would be one divided by the years. The model of Epoch AI uses 0.24 for servers and network and 0.13 for the building [Epoch AI, data centre cost, Learn more about this graph], so interest must not be added to its result again. A factor of 0.24 corresponds to about five years at 7%.

> **Calculation.** Yearly payment for each dollar of the price, at 8% interest: Three years: 0.39; Five years: 0.25; Seven years: 0.19; Five years at 7%: 0.24

Some published costs leave the interest out. The study by Cottier et al. states that it does not account for financing [Cottier et al. 2024, A.1 Hardware acquisition cost].

SemiAnalysis used \$2.21 for a GPU-hour of the same system [SemiAnalysis 2026, InferenceX GB200 NVL72 vs B200, The Numbers] in May 2026. This is only a weak confirmation, because Epoch AI takes its costs of servers and network from SemiAnalysis [Epoch AI, data centre cost, Learn more about this graph].

**To remember.** Check whether a cost of ownership contains the interest and which lifetime it assumes.

## 6. The whole plan and its range

**In short.** The final run of the running example is planned with 39.0M GPU-hours, 99 days, a facility of 33 MW at peak, and \$78 million. If the errors of the inputs are independent, they combine to a range from about \$52 million to \$141 million. If all of them are unfavourable at once, the cost is \$200 million, and if all are favourable, \$42 million. The scope can change the total more than any single input: a contract for a full year, extensive reinforcement learning, or the development of the model each multiply it by about three to six. During the run, the number of tokens is compared with the plan every week, and a deviation is traced either to slow steps or to lost time.

The steps of the previous sections are now combined into a plan that also states which of its numbers are uncertain, and by how much.

### The plan on one page

| Step                               |             Central value |                  Range | Assumption that decides the range       |
|:-----------------------------------|--------------------------:|-----------------------:|:----------------------------------------|
| Operations of the pretraining (§1) |               3.79 × 10²⁵ |                   none | parameters and tokens are fixed         |
| GPU-hours of the pretraining (§1)  |                     35.5M |         26.6M to 53.2M | delivered share, 0.40 to 0.20           |
| GPU-hours of the final run (§1)    |                     39.0M |         29.3M to 58.6M | the same, with 10% for later stages     |
| Days on 16,384 GPUs (§2)           |                        99 |              74 to 149 | the same                                |
| Facility power (§3)                | 22 MW average, 33 MW peak |          not estimated | factors for network and building        |
| Energy (§3)                        |                    53 GWh |           40 to 79 GWh | GPU-hours                               |
| Cost of the final run at \$2 (§4)  |              \$78 million |    \$52 to 141 million | share, price, and later stages together |
| Cost of one idle day (§4)          |            \$0.79 million | \$0.59 to 1.18 million | price, \$1.50 to \$3.00                 |

Most of the rows depend on the delivered share, which should therefore be measured before a contract is signed.

**To remember.** Write the plan as one table with a central value, a range, and the assumption behind each range.

### The range of the cost

If the price is 50% higher than assumed, the cost is 50% higher as well. The question is what happens if several inputs deviate at the same time.

**All inputs at one end.** With a delivered share of 0.20, a price of \$3.00, and a factor of 1.25 for the later stages, the cost is 2.6 times the central value, or \$200 million. With all three at their favourable ends, it is \$42 million.

> **Calculation.** All inputs at one end: Expensive: 1.5 × 1.5 × 1.14 = 2.6 times \$78 million = \$200 million; Cheap: 0.75 × 0.75 × 0.95 = 0.54 times \$78 million = \$42 million

**Independent errors.** If the errors have nothing to do with one another, they partly cancel. A usual rule then applies: write each deviation as a factor, here 1.5, 1.5, and 1.14, add the squares of their logarithms, and take the root. The result corresponds to a factor of 1.8, larger than each single one but smaller than their product of 2.6. In this way the range extends from \$52 million to \$141 million.

> **Calculation.** Range of the cost: Upper end, independent: √(2 × ln² 1.5 + ln² 1.14) = 0.59, and e^0.59 = 1.8; Lower end, independent: e^−0.41 = 0.66; \$78 million × 0.66 = \$52 million, and × 1.80 = \$141 million

This lecture states the second range, but it rests on an optimistic assumption, and a cost outside it is possible. A shortage of GPUs, for example, can raise the price and at the same time force a team to use hardware that it does not know, which lowers the delivered share. The ranges also carry no probability, since they are derived from a few runs and from assumptions of others.

**Figure 2.** The cost of a planned run and its range. Each of the upper bars shows the cost when one input moves over its range and the others remain at their central values. The lower bar moves all of them, with independent deviations. The first view shows the final run of Llama 3 405B, \$78 million with a range from \$52 million to \$141 million. *Try:* choose DeepSeek-V3 and compare the central estimate with the \$5.576 million of its report. *Simplified:* the delivered share does not change with the number of GPUs, the price of \$2 is used for every chip, and the ranges carry no probability. Staff, data, storage, and unused time are not included.

Figure 2 allows the same comparison for other runs. For DeepSeek-V3 the plan gives \$10.2 million, almost twice the \$5.576 million of its report. The published value lies within the range from \$5.4 to \$17.0 million. This is no independent test, because the run itself determines the upper end of the assumed share, and both calculations use the same assumed price.

**To remember.** State the cost as a range. For the running example, the upper end is almost three times the lower one even if the errors are independent.

### What comes on top of the final run

The range above concerns only one final run. Decisions about the scope can change the total more.

| Scope of the plan                                              |   Cost at \$2 | Basis                                                      |
|:---------------------------------------------------------------|--------------:|:-----------------------------------------------------------|
| Final run                                                      |  \$78 million | the plan above                                             |
| A contract of a full year for the same GPUs                    | \$287 million | §4                                                         |
| Pretraining with reinforcement learning as extensive as Beam’s | \$227 million | up to 2.2 times the pretraining, one case (§1)             |
| All development, at the ratio of Olmo 3                        | \$438 million | 5.6 times the final runs, one project (see Lecture 0.1 §2) |

The three lower rows are not forecasts. Each transfers a single case to the running example.

> **Calculation.** Extensive reinforcement learning: 35.5M GPU-hours × (1 + 2.2) = 113.6M; × \$2 = \$227 million

> **Calculation.** Development at the ratio of Olmo 3: 8.34M ÷ 1.49M GPU-hours = 5.6; \$78 million × 5.6 = \$438 million; Size of the final runs: 30.84M ÷ 1.217M GPU-hours = 25

The last ratio in particular is doubtful at this size, because Olmo 3 32B required about 25 times fewer GPU-hours than Llama 3 405B. For the smaller model SmolLM3 the ratio was only 1.6 (see Lecture 0.1 §2). A budget for experiments is better derived from a list of the planned runs, with a reserve for failures and repetitions (see Lecture 3.0 §7). Salaries, data, and serving are further items, which this lecture does not estimate.

**To remember.** State what a plan includes. The scope can change the total by more than the delivered share or the price.

### Following the plan during the run

A plan is also the reference with which the run is compared. The GPU-hours pass in any case, whereas the number of trained tokens shows the progress.

After four weeks, the 16,384 GPUs have used 11.0M GPU-hours, or 31% of the planned pretraining. At the planned share, the run would have processed 4.8 trillion tokens. Suppose that it has processed only 3.9 trillion. It has then delivered a share of 0.24 in place of 0.30, and at this rate the pretraining takes 112 days in place of 90. With the later stages, the run then takes about 123 days, which almost exhausts a block of 126 days.

> **Calculation.** The plan after four weeks: 16,384 GPUs × 28 days × 24 h = 11.0M GPU-hours; 11.0M ÷ 35.5M = 31% of the pretraining; 31% × 15.6 trillion = 4.8 trillion tokens; Observed: 0.30 × 3.9 ÷ 4.84 = 0.24; Pretraining: 90 days × 0.30 ÷ 0.242 = 112 days

The next question is which of the two factors is too low (Background).

- **The steps are slow.** The effective training time is 90% as planned, but the utilisation is 27% in place of 33%. The cause lies within the step, and a profile shows where (see Lecture 1.4 §4).
- **Time is lost between the steps.** The utilisation is as planned, but the effective training time is only 73%. The interruptions and the restarts then have to be examined (see Lecture 5.3 §6).

Both cases yield the same number of tokens, so the token count alone cannot separate them. If the cause cannot be removed, four options remain: extend the reservation early, add GPUs, train on fewer tokens, with a learning-rate schedule that is adjusted in time, or shorten the later stages. Each of them is easier to arrange early, so the first comparison should take place after a few days.

> **Calculation.** Two explanations of the same share: Slow steps: 0.242 ÷ 0.90 = 27% utilisation, where 0.30 ÷ 0.90 = 33% was planned; Lost time: 0.242 ÷ 0.333 = 73% effective training time

**To remember.** Compare the trained tokens with the plan every week. If the run is late, separate slow steps from lost time before you decide on a remedy.

## 7. Published costs and their scope

**In short.** Published costs of large models and of their developers range from under a million dollars to several billion. Much of this spread results from what is counted: the rent of one final run, a share of the purchase price of the servers, all experiments behind a model, or everything that a company owns. The often quoted \$5.6 million of DeepSeek-V3 are the final run at an assumed rent, as its report states. For Olmo 3, the same assumed price gives \$2.4 million, \$2.75 million, or \$16.7 million, depending on the scope.

Published costs are frequently compared with one another, although they often answer different questions.

### Four meanings of the cost of training

The word “cost” can refer to at least four quantities.

- **Rent of the final run.** The GPU-hours of the run that produced the model, multiplied by a price for an hour. The price is often assumed. This is the cost that §6 calculated.
- **Amortised hardware cost.** The share of the purchase price that the run used up, usually with the energy. The servers are used for several years, and the run is charged only for its part.
- **Cost of the programme.** All runs that led to the model, with experiments and failures, and sometimes also the data and the staff.
- **Capital expenditure.** The money for buying the servers and the site. They are used for many purposes, so this amount cannot be attributed to one model.

Cottier et al. estimated for GPT-4 that its hardware cost \$800 million to acquire, whereas the final run used up \$40 million of hardware and energy [Cottier et al. 2024, Section 3.3 Hardware acquisition costs are one to two orders of magnitude higher than amo…]. The two differ by a factor of 20, and both describe the same training.

**To remember.** Ask of every published cost: what is counted, at which price for an hour, was this price paid or assumed, and who made the estimate?

### Statements and estimates compared

The table contains seven statements with their scope. “Developer” means that the organisation that trained the model gave the number, and “external” that somebody else estimated it.

| System                |                                                                                                                         Amount | What it counts                                           | Given by                 |
|:----------------------|-------------------------------------------------------------------------------------------------------------------------------:|:---------------------------------------------------------|:-------------------------|
| BLOOM 176B            |                                                          \$0.8 million [Cottier et al. 2024, A.8 Ground truth cost comparison] | final run, amortised hardware and energy                 | external, Cottier et al. |
| BLOOM 176B            |                                                            \$3 million [Cottier et al. 2024, A.8 Ground truth cost comparison] | final run and experiments                                | developer                |
| DeepSeek-V3           |                                                             \$5.576 million [DeepSeek-AI et al. 2024b, Section 1 Introduction] | final run with later stages, at an assumed rent of \$2   | developer                |
| Olmo 3 Think 32B      |                                                                    \$2.75 million [Olmo Team 2025 (Olmo 3), Section 2.4 Costs] | 56 days of a reserved cluster, at an assumed rent of \$2 | developer                |
| GPT-4                 | \$90 million [Cottier et al. 2024, Section 3.5 R&D staff are a significant fraction of costs over the whole model developmen…] | whole development, amortised hardware                    | external, Cottier et al. |
| OpenAI, year 2024     |                                                                     about \$5 billion [Epoch AI, R&D and training compute, ¶3] | compute for all research, about 10% of it for final runs | external, Epoch AI       |
| DeepSeek, all servers |                                                           about \$1.6 billion [SemiAnalysis 2025, DeepSeek, The GPU Situation] | purchase of an estimated number of servers               | external, SemiAnalysis   |

The amounts come from the study by Cottier et al., the reports on the two models, Epoch AI, and SemiAnalysis (Cottier et al. 2024) (DeepSeek-AI et al. 2024b) (Olmo Team 2025 (Olmo 3)) (Epoch AI, R&D and training compute) (SemiAnalysis 2025, DeepSeek). The developer’s amount for BLOOM goes back to a public grant. All others are calculated with an assumed or estimated price. For the servers of DeepSeek, the open part of the article does not show how their number was found.

**To remember.** Compare only amounts with the same scope and the same kind of price. Otherwise compare the GPU-hours, if they are published.

### Two statements by developers

**DeepSeek-V3.** The report multiplies 2.788M GPU-hours by an assumed rent of \$2. These hours include the pretraining, the context extension, and the post-training. The next sentence of the report states that the amount excludes the costs of prior research and ablation experiments [DeepSeek-AI et al. 2024b, Section 1 Introduction]. The report does not say what the company paid for its servers, and it mentions neither staff nor the preparation of the data in this statement. The \$1.6 billion of SemiAnalysis do not contradict it, because they refer to all servers of the company.

> **Calculation.** DeepSeek’s cost statement: 2.788M GPU-hours × \$2 = \$5.576 million; At \$1.50 and \$3.00: \$4.2 and \$8.4 million

**Olmo 3.** The report gives the duration of a reserved cluster in place of the sum of its runs. It thus includes the time in which a part of the cluster was not needed, the evaluations, and the interruptions between the stages. The report adds that the recipe was developed on smaller models before [Olmo Team 2025 (Olmo 3), Section 2.4 Costs], and this development is not included. A later cost study of the same project contains the GPU-hours of all runs (Morrison et al. 2026). At the same price, three amounts result.

| Scope                                          |                                                  GPU-hours |         At \$2 |
|:-----------------------------------------------|-----------------------------------------------------------:|---------------:|
| Final runs of Olmo 3 Think 32B                 |                                                       1.2M |  \$2.4 million |
| 56 days of 1,024 reserved GPUs                 |                                                       1.4M | \$2.75 million |
| All runs of the Olmo 3 family, two model sizes | 8.3M [Morrison et al. 2026, Section 4.3 Development costs] | \$16.7 million |

Even the last amount leaves out about 4.9M GPU-hours on another type of GPU [Morrison et al. 2026, Section 4.1 Building our models, ‘Data generation’] for synthetic data, which cannot be compared directly with H100 hours [Morrison et al. 2026, Section 4.1 Building our models, ‘Data generation’], and all salaries.

> **Calculation.** Three amounts for Olmo 3 at \$2: Final runs of Olmo 3 Think 32B: 1.217M GPU-hours × \$2 = \$2.4 million; Reserved cluster: 1,024 GPUs × 56 days × 24 h × \$2 = \$2.75 million; All runs of the family: 8.34M × \$2 = \$16.7 million

**To remember.** Quote a developer’s amount together with its scope, the price for an hour, and what is left out.

Further estimates, staff, and the spending of companies

Further amounts show the same differences in scope.

| System                                  |                                                                                                               Amount | What it counts                                                                             | Given by                                     |
|:----------------------------------------|---------------------------------------------------------------------------------------------------------------------:|:-------------------------------------------------------------------------------------------|:---------------------------------------------|
| OPT-175B                                |                                               \$1.98 million [Cottier et al. 2024, A.8 Ground truth cost comparison] | final run, 793.5 hours at \$2,500                                                          | developer’s logbook, cited by Cottier et al. |
| Gemini Ultra                            |                                                           \$30 million [Cottier et al. 2024, Section 1 Introduction] | final run, amortised hardware and energy                                                   | external, Cottier et al.                     |
| MiniMax, October 2024 to September 2025 | \$141 million [Epoch AI, R&D and training compute, Final training runs are a small fraction of R&D compute spending] | compute for all research                                                                   | documents of the listing, cited by Epoch AI  |
| Z.ai, July 2024 to June 2025            |                                                                                                        \$216 million | the same, only fees paid to third parties [Epoch AI, R&D and training compute, Appendices] | the same                                     |

The sources are the study by Cottier et al. and Epoch AI (Cottier et al. 2024) (Epoch AI, R&D and training compute). Lecture 0.1 §2 discusses the shares of final runs in the spending of three companies.

> **Calculation.** Figures behind two rows: OPT-175B: 793.5 h × \$2,500 = \$1.98 million; GPT-4: \$800 million ÷ \$40 million = 20

**Rent and amortised cost.** Over all models in the study by Cottier et al., the cost at cloud prices was twice as large on average [Cottier et al. 2024, Section 4.2 How to estimate training costs] as the amortised cost.

**Staff.** The same study is the only source here that adds staff. For four models up to 2023, staff accounted for 29% to 49% of the development cost [Cottier et al. 2024, Section 3.5 R&D staff are a significant fraction of costs over the whole model developmen…], including equity. The authors caution against extrapolating this share [Cottier et al. 2024, Section 3.5 R&D staff are a significant fraction of costs over the whole model developmen…] to later models.

**Experiments.** The study multiplies the final run by a factor between 1.2 and 4 [Cottier et al. 2024, Section 2.5 Total amortized model development cost] for the whole development. This is a distribution that the authors chose from evidence on a few models up to 2022, and not a measured range. The ratio of 5.6 in Olmo 3 lies above it. In the project Apertus 1.5, 9 million GPU-hours were allocated [Apertus et al. 2026, Section 6.3 Energy Consumption] and about 2 million appear in the logged runs [Apertus et al. 2026, Section 6.3 Energy Consumption], a ratio of about 4.5. This is not the ratio of all development to the final run, because the logged runs leave out post-training and some other phases [Apertus et al. 2026, Section 6.3 Energy Consumption]. By the wording of the report, idle time and related projects are not contained in the 9 million.

**To remember.** The spending of a company over a year and the cost of a run are different quantities. Neither can be derived from the other without knowing the share of the run.

#### An external estimate tested (research level)

An external method can be tested on a model whose cost is known at least approximately. Cottier et al. did this for two models. For BLOOM, the cost that they derived from the grant lay between their two estimates [Cottier et al. 2024, A.8 Ground truth cost comparison]. For OPT-175B the deviation was larger. Their estimate of the rent was 25% off, and that of the amortised cost 65% [Cottier et al. 2024, A.8 Ground truth cost comparison], both too low. The authors state a 90% interval from 0.3 to 4 times the estimate [Cottier et al. 2024, Table 5] for the amortised cost of a model trained on GPUs. For the \$40 million of GPT-4, this means between about \$12 million and \$160 million.

**To remember.** External estimates of a single run can be wrong by a factor of three or four. Use them for orders of magnitude.

## 8. Summary

**In short.** Calculate the GPU-hours from the parameters, the tokens, and the delivered rate. Derive days, power, and cost from them, each with a range. Ask of every published cost what it includes.

- **GPU-hours.** They are 6 × parameters × tokens, divided by the delivered rate. Without a measurement of the delivered share, plan with 0.30 for a large dense model on H100-class GPUs, and with 0.20 for a mixture of experts. Add about a tenth for a short post-training, and plan extensive reinforcement learning as a second run (§1).
- **Days.** Divide by the GPUs and 24 hours. A larger job loses a larger share to failures, so eight times the GPUs made the example only about five times as fast. Add spare servers and time for tests (§2).
- **Power.** At peak, a facility with H100 servers draws almost three times the rated power of its GPUs, by partly assumed factors. Energy accounted for about 6% of the assumed rent, but the power connection can take longer than any other part of the preparation (§3).
- **Procurement.** All reserved hours are paid for. A run that exceeds the largest public block requires a private contract, which often lasts longer than the run. Where the length can be chosen, reserve until the probability of a run that is still going equals the reserved price divided by the late price (§4).
- **Owning.** It is cheaper if the share of used hours exceeds the cost of an installed hour divided by a rent that could really be obtained (§5).
- **Range.** For a large dense model on H100-class GPUs, the upper end of the cost is almost three times the lower one if the errors are independent, and almost five times if all of them coincide. The scope can change the total by more (§6).
- **During the run.** If the tokens fall behind the plan, separate slow steps from lost time (§6).
- **Published costs.** Rent of a run, amortised hardware, cost of a programme, and purchase of the servers are four different quantities (§7).

Two estimates can be made without a computer. An idle day costs about \$50 for each reserved GPU at \$2 an hour. A run on H100-class GPUs with a share of 0.30 delivers about 10¹⁸ operations in each GPU-hour, so the operations divided by 10¹⁸ give the GPU-hours.

The planning values and the prices are those of December 2026 and have to be replaced as new runs and offers become known.

## 9. Open questions

- **How large is the delivered share beyond 16,384 GPUs?** We found no complete run on more GPUs with its hours and tokens. Meta tested its software on 98,000 H100 GPUs [Salpekar et al. 2026, Section 6.1 Stall Time and Training Efficiency] at about 450 TFLOP/s for each GPU [Salpekar et al. 2026, Section 6.1 Stall Time and Training Efficiency], and calculated an effective training time of 80% [Salpekar et al. 2026, Section 6.1 Stall Time and Training Efficiency]. The product is 0.36 of the peak, but it comes from a short experiment and a calculation.
- **How accurate are plans?** Teams rarely publish a plan together with its outcome. One example is described in §2. A.X K1 was planned with about 75 days on 1,024 GPUs [Cheon et al. 2026 (A.X K1), Section 2.2 Model Configuration] and took about 73 days in total, all but the first few on 1,536. It thus used up to 46% more GPU-hours. The plan had assumed 384 TFLOP/s for each GPU, estimated from the efficiency of another published model [Cheon et al. 2026 (A.X K1), Section 2.2 Model Configuration], or 0.39 of the peak. By our calculation the run delivered about 0.21 (§1).

## 10. Check yourself

**Explain**

1.  A colleague plans the GPU-hours of a run with its utilisation of 40%. Which loss is missing, and in which direction is the plan wrong?
2.  Why does a run on eight times the GPUs take more than an eighth of the time, and why does it cost more?

**Estimate**

3.  A dense model with 70 billion parameters is to be trained on 15 trillion tokens with 8,192 H100 GPUs. Plan the GPU-hours, the days, and the cost of the final run with the values of this lecture. How many days does it take at a delivered share of 0.20?
4.  How much power do these 8,192 GPUs require at the chips, for all IT equipment, and for the facility at peak? What does an idle day cost?

**Diagnose**

5.  After ten days, the run of question 3 has processed 4.0 trillion tokens. Is it on schedule? The utilisation is 33% as planned. Where is the cause to be sought?
6.  An article states that one model cost \$6 million and that another company spent \$1.6 billion on its model. Which questions do you ask before you compare the two?

**Decide**

7.  A provider offers a GPU for \$6.00 an hour on demand and for \$3.60 with a commitment of one year. A team plans a single run of four months. What do you recommend, and what do you ask first?
8.  Late days cost three times the reserved price. How long should the reserved block be? A manager proposes to add two more weeks because the delivered share could be low. Do you agree?

Answers

1.  The time lost between the steps is missing: restarts, repeated work, and checkpoints. The delivered share is the utilisation multiplied by the effective training time, so it is lower than 40%, and the run requires more GPU-hours than planned (Background).
2.  A larger job is interrupted more often, so its effective training time is lower. The same tokens then require more GPU-hours, and these determine the cost. In the example, the time falls to about a fifth and the cost increases by two thirds (§2).
3.  The final run requires 6.5M GPU-hours, 33 days, and \$13 million. At a share of 0.20 it takes 49 days (§1, §2, §4). [Calculation: The run of question 3: 6 × 70 billion × 15 trillion = 6.3 × 10²⁴ operations; ÷ (989 TFLOP/s × 0.30 × 3,600 s) = 5.9M, and × 1.1 = 6.5M GPU-hours; ÷ (8,192 GPUs × 24 h) = 33 days, and × 0.30 ÷ 0.20 = 49 days; × \$2 = \$13 million] For comparison, Meta’s card gives 7.0M GPU-hours for Llama 3.1 70B with about as many tokens.
4.  The chips are rated at 8,192 × 700 W = 5.7 MW. The 1,024 servers are rated at 10.2 kW each, or 10.4 MW, and all IT equipment at 1.14 times that, or 12 MW. The facility at peak needs 1.4 times as much again, or 17 MW (§3). An idle day costs 8,192 × 24 × \$2, or about \$0.4 million (§4).
5.  No. One third of the planned pretraining has passed, so 5.0 trillion tokens were expected. The delivered share is 0.24 in place of 0.30. With the planned utilisation, the effective training time is only 72%, so the interruptions and restarts have to be examined (§6). [Calculation: Ten days of the run: 8,192 GPUs × 240 h = 1.97M GPU-hours, or 33% of 5.9M; One third of 15 trillion = 5.0 trillion tokens; 0.30 × 4.0 ÷ 5.0 = 0.24; ÷ 0.333 = 72% effective training time]
6.  What is counted: the rent of a final run, amortised hardware, all experiments, or the purchase of servers? Which price for an hour was used, and was it paid or assumed? Who made the estimate, and for which stages (§7)?
7.  The commitment is cheaper if more than 3.60 ÷ 6.00 = 60% of the year is used, or 7.2 months. For four months alone it is not. But first ask whether enough servers are available on demand at the same time, whether a block of four months is offered, and whether other work could fill the remaining months (§4).
8.  The block should end where the probability that the run is still going has fallen to one third. The two weeks should not be added if the assumed durations already include a low share, since this would count the same risk twice. If they do not, the durations have to be corrected, and the rule applied again (§4).

## 11. Limits of the evidence

**In short.** The GPU-hours of finished runs are reported by their developers and are the best evidence of this lecture. Prices come from a few public lists and from one survey, and no price that was really paid for a large run is known to us. Costs of closed models are external estimates with wide ranges.

Four limitations are most relevant to the conclusions.

- **Few runs.** The planning values of §1 rest on seven, four, and six runs. All of them were used to choose the values, so none is left for an independent test.
- **Prices.** They change within months. The \$2 of this lecture is an assumption that lies within one survey, whose author takes part in the market. DeepSeek and the developers of Olmo 3 also only assume this price.
- **Dependent sources.** Epoch AI’s cost of an owned site uses costs from SemiAnalysis, and the cost study of Olmo 3 uses a power factor from Epoch AI. Agreement between them is weak confirmation.
- **Assumed probabilities.** The best length of a block in §4 depends on probabilities that we chose.

Statements without a coloured underline are common engineering knowledge or our own summary. This applies in particular to the contents of a rent, the terms of a contract, and the remedies for a late run.

**To remember.** Trust the method more than the planning values, and the planning values more than the prices.

Table of evidence

The table lists each main result with its source.

| Result                                                                      | Source                                    | Kind of source                                           | Year                  |
|:----------------------------------------------------------------------------|:------------------------------------------|:---------------------------------------------------------|:----------------------|
| Parameters, tokens, GPUs, and GPU-hours of Llama 3 405B                     | Meta                                      | technical report and model card                          | 2024                  |
| Hours and tokens of seventeen further runs, and the utilisation of one more | reports named in §1                       | technical reports of the developers                      | 2022 to 2026          |
| Effective training time at three sizes                                      | Lectures 1.4 and 5.3                      | our calculation with partly assumed values               | 2026                  |
| Rated and average power of an H100 server                                   | Lawrence Berkeley National Laboratory     | report, average estimated from measurements              | 2024                  |
| Energy for each GPU-hour                                                    | Morrison et al., the cost study of Olmo 3 | preprint of the same project, power of the GPUs measured | 2026                  |
| Power factors, lead times, largest site, cost of a data centre              | Epoch AI                                  | external estimates                                       | 2025, 2026            |
| Waiting time for grid connections                                           | International Energy Agency               | report                                                   | 2026                  |
| Terms and list prices                                                       | Amazon, Google                            | documentation and price lists                            | read in December 2026 |
| Contract prices and terms                                                   | SemiAnalysis                              | survey by a firm that takes part in the market           | 2026                  |
| Costs of GPT-4, BLOOM, OPT-175B, and Gemini Ultra                           | Cottier et al.                            | study with a published method                            | 2024                  |
| Costs of DeepSeek-V3 and Olmo 3                                             | their developers                          | technical reports, price assumed                         | 2024, 2025            |
| Spending of companies                                                       | Epoch AI, SemiAnalysis                    | external estimates                                       | 2025, 2026            |

## Further reading

- Cottier et al., *The rising costs of training frontier AI models* (2024): an external method with rent and amortised cost side by side, and a test on known costs (Cottier et al. 2024).
- Morrison et al., *The Hidden Cost of Thinking* (2026): GPU-hours, energy, and water of a whole family of models, with the development (Morrison et al. 2026).
- Epoch AI, on the cost of a data centre (2026): a model of ownership whose assumptions are listed (Epoch AI, data centre cost).

## References

- Amazon, Capacity Blocks guide. Capacity Blocks for ML. https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-capacity-blocks.html
- Amazon, Capacity Blocks prices. Pricing. https://aws.amazon.com/ec2/capacityblocks/pricing/
- Amazon, extending Capacity Blocks. Extend Capacity Blocks. https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/capacity-blocks-extend.html
- Amazon, how Capacity Blocks work. How Amazon EC2 Capacity Blocks work. https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/capacity-blocks-how.html
- Apertus et al. 2026. Apertus 1.5: From Open Text Models to Open Multimodal Reasoners. https://arxiv.org/abs/2610.15542
- Apertus team 2025. Apertus: Democratizing Open and Compliant LLMs for Global Language Environments. https://arxiv.org/abs/2509.14233
- Architecture Decisions for Marin 535B-A23B. Architecture Decisions for Marin 535B-A23B. https://openathena.ai/blog/marin-535b-architecture/
- Baek et al. 2026. A.X K2 Technical Report. https://arxiv.org/abs/2608.30181
- Cheon et al. 2026 (A.X K1). A.X K1 Technical Report. https://arxiv.org/abs/2601.09200
- Cottier et al. 2024. The rising costs of training frontier AI models. https://arxiv.org/abs/2405.21015
- DeepSeek-AI et al. 2024a. DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model. https://arxiv.org/abs/2405.04434
- DeepSeek-AI et al. 2024b. DeepSeek-V3 Technical Report. https://arxiv.org/abs/2412.19437
- Epoch AI, data centre cost. Total cost of ownership of a one-gigawatt AI data center. https://epoch.ai/data-insights/ai-datacenter-cost-breakdown
- Epoch AI, data centre database. Data on AI data centers. https://epoch.ai/data/ai-data-centers
- Epoch AI, lead times. Compute scaling will slow down due to increasing lead times. https://epoch.ai/gradient-updates/compute-scaling-will-slow-down-due-to-increasing-lead-times
- Epoch AI, power by component. GPUs account for about 40% of power usage in AI data centers. https://epoch.ai/data-insights/gpus-power-usage-in-ai-data-centers
- Epoch AI, R&D and training compute. Final training runs account for a minority of R&D compute spending. https://epoch.ai/gradient-updates/r-and-d-vs-training-compute
- Frontier Pre-training at Microsoft AI. Frontier Pre-training at Microsoft AI. https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/
- Google Cloud, calendar mode. Request a future reservation for up to 90 days (in calendar mode). https://docs.cloud.google.com/tpu/docs/calendar-mode-reservation
- Google Cloud, future reservations. About future reservation requests in calendar mode | Compute Engine. https://docs.cloud.google.com/compute/docs/instances/future-reservations-calendar-mode-overview
- Google Cloud, TPU prices. TPU Pricing. https://cloud.google.com/tpu/pricing
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Hugging Face, Smol Training Playbook. The Smol Training Playbook: The Secrets to Building World-Class LLMs. https://huggingfacetb-smol-training-playbook.hf.space/
- IEA 2026, Energy and AI. Key Questions on Energy and AI. https://iea.blob.core.windows.net/assets/3179f7f8-01f6-4dd6-bffa-c9f7b73f1dc9/KeyQuestionsonEnergyandAI.pdf
- LBNL 2024, US data center energy report. 2024 United States Data Center Energy Usage Report. https://eta-publications.lbl.gov/sites/default/files/2024-12/lbnl-2024-united-states-data-center-energy-usage-report_1.pdf
- Meta, Llama 3.1 model card. meta-llama/llama-models: models/llama3_1/MODEL_CARD.md. https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/MODEL_CARD.md
- Mistral Large 4. Mistral Large 4. https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/main/assets/technical_report.pdf
- Moroni et al. 2026 (MinervaE). MinervaE: Training an Open-Source Multilingual MoE with Two Pivot Languages. https://arxiv.org/abs/2612.27322
- Morrison et al. 2026. The Hidden Cost of Thinking: Energy Use and Environmental Impact of LMs Beyond Pretraining. https://arxiv.org/abs/2605.01158
- Olmo Team 2025 (Olmo 3). Olmo 3. https://arxiv.org/abs/2512.13961
- Salpekar et al. 2026. Training LLMs with Fault Tolerant HSDP on 100,000 GPUs. https://arxiv.org/abs/2602.00277
- SemiAnalysis 2025, DeepSeek. DeepSeek Debates: Chinese Leadership On Cost, True Training Cost, Closed Model Margin Impacts. https://newsletter.semianalysis.com/p/deepseek-debates
- SemiAnalysis 2026, InferenceX GB200 NVL72 vs B200. GB200 NVL72 vs B200 on DeepSeek R1 670B: Up to 4.4x Throughput per GPU at 125 tok/s/user. https://inferencex.semianalysis.com/blog/gb200-nvl72-vs-b200-disagg-deepseek-r1-fp4-dynamo-trt
- Soofi-Team et al. 2026. A Sovereign, Open-Source Foundation Model for German and English. https://arxiv.org/abs/2607.09424
- Spheron, GB200 NVL72 guide. GB200 NVL72: Rack Specs, 120 kW Power and Cloud Pricing. https://www.spheron.network/blog/nvidia-gb200-nvl72-guide/
- Team et al. 2026c. Beam Model Technical Report. https://arxiv.org/abs/2611.26358
- The Great GPU Shortage – Rental Capacity – Launching our H10. The Great GPU Shortage – Rental Capacity – Launching our H100 1 Year Rental Price Index. https://newsletter.semianalysis.com/p/the-great-gpu-shortage-rental-capacity
- Workshop et al. 2022. BLOOM: A 176B-Parameter Open-Access Multilingual Language Model. https://arxiv.org/abs/2211.05100
- Yuan et al. 2026 (Maestro). Accelerating Compound LLM Training Workloads with Maestro. https://arxiv.org/abs/2605.10501
- Zhu et al. 2026 (LLaDA MoE v2). LLaDA MoE v2: Scaling Mixture-of-Experts Diffusion Language Models. https://arxiv.org/abs/2608.03457
