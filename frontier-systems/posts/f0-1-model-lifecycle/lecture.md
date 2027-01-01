# Lifecycle and scale of frontier models

Source: https://xserban.github.io/folia/frontier-systems/posts/f0-1-model-lifecycle/ · Version 0.16 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Olmo Team 2025 (Olmo 3), Section 1 Introduction], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture follows a large language model from the first plan to its retirement, and shows what changes when the model is large. This lecture opens the course and assumes no other.*

## Introduction

The development of a large language model neither begins nor ends with its training. A team plans the model, prepares the computing system and the data, trains the model in several stages, evaluates it, and releases it. After the release the model serves its users, is monitored and corrected, and is eventually replaced by another. This lecture follows the entire lifecycle and addresses two questions. The first is what the stages are: what each requires and delivers, and what maintenance a model needs after its release. The second is what *scale* changes, that is, the size of the model, of the cluster, and of the number of users. At large scale, compute and time have to be allocated long in advance, and a single fault can cost weeks of work.

Most engineers work on some of these stages only. There are two reasons to know the others. First, each stage depends on the results of earlier ones, so a fault introduced in one stage may become apparent only much later, in another. Second, all stages share the same compute budget and the same schedule, so the allocation for one stage always constrains the others.

One particular stage determines the plan for all the others: the long pretraining run, called the main run in this lecture. It is usually planned to happen only once. The earlier stages serve largely to reduce uncertainty before it starts, for example about the design, the data, or the software, whereas the later ones are arranged so that they can be repeated without a new main run.

**Running example.** The lecture follows Olmo 3 Think 32B, a model with 32 billion parameters that the Allen Institute for AI published in 2025. It is a *reasoning model*, which writes out long intermediate steps before its answer. It is smaller than the *frontier models*, the largest and most capable of their time, but it is documented in more detail. Its release gives access, in the words of its report, to “the full lifecycle of a language model, including every stage” [Olmo Team 2025 (Olmo 3), Section 1 Introduction]. A separate paper from the same project, called *the cost study* here, gives the compute of every stage (Morrison et al. 2026). Because these two texts do not cover the operation of a model after its release, §5 draws on reports from DeepSeek, OpenAI, Anthropic, and others.

**Outline.** The background section explains the terms and units. §1 describes the stages, the checks between them, and the effects of scale, §2 the compute of each stage, and §3 the time. §4 uses these figures to estimate the cost of a fault and discusses how faults can be detected early. §5 follows the model from its release to its retirement. Most facts come from the developers’ own reports, and §9 discusses the limits of this evidence.

**To remember.** A model is the result of many interdependent stages, and its lifecycle continues after training. Scale determines how expensive each stage is, and how much of the work can be repeated.

## Background: terms and units

**In short.** A run is one training job. A checkpoint is its saved state, and an artefact is anything that one stage delivers to the next, such as a set of weights. Compute is measured in GPU-hours, which state how much hardware was reserved and for how long, but not how much useful work it performed.

Reports on models often use terms such as run, checkpoint, and GPU-hour without defining them, and two reports may use the same term differently. A few terms and units are therefore defined first. Readers who have trained a language model can proceed to §1.

### Runs, checkpoints, and artefacts

A language model is a function with many adjustable numbers, its *parameters* or *weights*. It reads and writes data in units called tokens, for text usually words or parts of words. Images and sound can also be converted into such units. During training the model processes large amounts of data, such as text, code, and images, and its weights are adjusted in small steps so that it predicts the next token more accurately. The size of a model is given in parameters, and the amount of training in tokens.

A *run* is the training of one model from its first step to its last, including any restarts. A *final run* is a run whose result goes into the released model. All other runs count as development. Many of them are ablations, small runs that change a single factor and compare the result with a baseline.

A checkpoint is the state of a run, saved to storage. It allows the run to resume after a failure, and its weights can be evaluated or passed to the next stage. An artefact is any single result that a stage delivers for others to use, such as a set of weights, a data mixture, a configuration file, or a table of scores.

**A small example.** To choose between two data mixtures, a team trains one small model on each for a day and compares their benchmark scores. These two runs are ablations. It then trains a large model on the better mixture for a month and saves a checkpoint every hour. This is a final run, and its last checkpoint, the configuration, and the scores are the artefacts that the next stage receives. If the large run is interrupted in the second week, it resumes from the most recent hourly checkpoint.

**To remember.** A final run contributes to the released model, and all other runs are development.

### Units of compute and time

GPUs are the processors on which most such models are trained. They are installed in servers, called *nodes*, and many nodes joined by a fast network form a *cluster*. One GPU held for one hour is one GPU-hour. A cluster of 1,024 GPUs held for a day therefore uses 24,576 GPU-hours.

> **Calculation.** One day of a cluster: 1,024 GPUs × 24 h = 24,576 GPU-hours

A GPU-hour is a unit of reservation. An idle GPU counts as much as a busy one, and an hour on an old GPU counts as much as an hour on a new and faster one. The work itself is measured in FLOPs, the number of arithmetic operations performed. No run attains the peak rate of its GPUs, because they also transfer data and wait for each other. During the pretraining of Olmo 3 32B, the operations required by the model accounted for about 41% of the GPUs’ peak rate [Olmo Team 2025 (Olmo 3), Section 3.2 Modeling and Architecture, ‘Training’].

The third unit is the day. Durations in days measure elapsed time, or wall-clock time, which includes all waiting, failures, and restarts.

**A worked example.** A run holds 1,024 GPUs for 10 days, which is 245,760 GPU-hours. The same number of GPU-hours corresponds to 512 GPUs for 20 days. The two allocations are equal in GPU-hours but not in their consequences. The second result arrives ten days later, although a job on fewer GPUs often has a lower overhead from communication and failures. A plan therefore has to state both quantities, the GPU-hours and the days.

> **Calculation.** Two ways to use the same GPU-hours: 1,024 GPUs × 10 days × 24 h = 245,760 GPU-hours; 512 GPUs × 20 days × 24 h = 245,760 GPU-hours

**To remember.** GPU-hours measure reserved hardware, whether or not it performs useful work.

## 1. The pipeline

**In short.** The work on a model is divided into ten stages: plan, prepare the system, prepare the data, pretrain, mid-train, post-train, evaluate, release, serve and maintain, and retire. Each stage depends on the results of earlier ones, but the stages can overlap in time. The first three reduce uncertainty before the main run, the long pretraining run. The later ones can be repeated without it, and post-training often is. Between two stages the result is verified: does it meet the requirements of the next stage, is its origin recorded, and has it been reviewed independently of its authors?

A model project combines very different kinds of work, such as cleaning data, operating a cluster, and training a model to follow instructions. These tasks are connected by the *pipeline*, the order of stages in which the result of one stage becomes the input of another. The order matters for planning, because it determines where compute and time are spent, and how far a fault can propagate. This section first explains why the work is divided into stages. It then describes each stage and one documented project, and concludes with what is repeated, what changes with scale, and what differs between projects.

### An overview of the pipeline

The work is divided into stages because its steps differ greatly in cost. Some steps are inexpensive and can be repeated many times, whereas one step, the main run, is so long that it is usually planned to happen once. Every question that can be answered at low cost should be settled before that step begins, and every decision that can still be revised afterwards should be deferred.

This gives the pipeline four parts. Before the main run, the team plans, prepares the system, and prepares the data. The second part is the main run itself, the pretraining. In the third part the model is trained further in shorter stages, evaluated, and released. In the fourth part it is in use: it is served and maintained, and in the end it is retired.

Each stage starts from the results of preceding ones. There is also *feedback*, in which a later stage returns work to an earlier one. A model that fails its evaluation, for example, returns to post-training. Figure 1 shows both. The numbers indicate the order in which results are passed on, and not a strict sequence in time: the system and the data can be prepared in parallel, evaluation already takes place during training, and a model in service can be trained further while it processes requests. The ten names are chosen for this course, and published reports divide the same work in other ways.

**Figure 1.** The ten stages of the pipeline, from the first plan to retirement. The three stages before the main run reduce uncertainty, and the stages after it can be repeated without it. Solid feedback arrows stay within one model. Dashed ones lead into the next model: a released model can generate training data for it, and experience from its use informs the plan. *Try:* open “Pretrain” and “Serve and maintain” and compare how their results are verified. *Simplified:* the stages can overlap, and a late fault can send work back to any stage (§4).

**To remember.** Early stages reduce uncertainty before the main run, and later stages can be repeated without it.

### The stages one by one

The ten stages differ in extent and in the expertise they require, but each can be characterised by the same three questions: what does it receive, what is done in it, and what does it deliver?

**1. Plan.** The team starts from a goal, a budget of compute, and the results of earlier models. It determines the size of the model, the number of training tokens, and the architecture. Uncertain choices are tested in small runs. The stage delivers the configuration and the schedule of the main run.

**2. Prepare the system.** The software for training, evaluation, and serving is written or adapted, and the cluster is set up. Both are tested, first in parts, then together, and finally in a short run at full scale. The stage delivers a system that has been verified to compute correctly and with sufficient throughput.

**3. Prepare the data.** The data are collected, filtered, and deduplicated. Most are text and code, and many recent models are also trained on images, audio, or video. Questions from evaluation benchmarks are removed, because a benchmark is no longer a valid measure of a model that was trained on its questions. The stage delivers a mixture of sources in chosen proportions, and smaller selected sets for later stages.

**4. Pretrain.** This is the main run. The model starts from random weights and learns to predict the next token on a very large amount of data, mostly text and code. Most of the training tokens of a model are used here. The stage delivers the *pretrained weights*, which encode broad knowledge of language and facts. Such a model produces continuations of its input, but it does not yet follow instructions reliably.

**5. Mid-train.** Mid-training continues on a much smaller, selected mixture, rich in mathematics, code, and instructions. A *long-context extension* is often part of this stage or follows it. In it the model is trained on longer sequences, so that it can later process longer inputs. The stage delivers the *base model*, which is the starting point of all post-training.

**6. Post-train.** Post-training adapts the base model so that it follows instructions. Several methods are used, often in sequence.

- Supervised fine-tuning (SFT) trains on examples of requests with good responses.
- *Preference optimisation* trains on pairs of a better and a worse response. A common method is direct preference optimisation (DPO).
- Reinforcement learning (RL) lets the model generate its own responses, scores them, and increases the probability of the high-scoring ones. If a program verifies the responses, for example by running code, the method is called reinforcement learning with verifiable rewards.

The stage delivers one or more candidates for release.

**7. Evaluate.** The candidates are compared with each other and with the model currently in use. The evaluations cover capabilities, behaviour, and safety. The stage delivers a decision: to release a candidate, or to return the work to an earlier stage. Part 8 of the course treats evaluation, beginning with Lecture 8.1.

**8. Release.** The selected model is prepared for use by others, either as published weights or as a service. It is often quantised, that is, converted to numbers of lower precision, so that it requires less memory. The stage delivers a version with a fixed name, its documentation, and a comparison with the model that was evaluated. Lecture 9.4 follows these steps.

**9. Serve and maintain.** *Serving* means that the trained model processes the requests of its users, on hardware that is in continuous operation. The team monitors the quality of the answers, corrects faults, and releases updates. The stage delivers a working service, and a record of faults and requests that informs the next model.

**10. Retire.** The provider announces the retirement of the model, supports its users in migrating to another, and ends the service. The stage releases the hardware for other uses, and delivers a decision on which weights and records are preserved.

**To remember.** The stages depend on each other’s results, but they can overlap in time. For each stage, identify what it receives, what it does, and what it delivers.

### Checks between stages

Every stage depends on what it receives, which can be data, weights, or a tested system. A fault in any of these propagates into its own result, so each delivery between two stages should be verified. The general rule is to evaluate a result by the requirements of the next stage, and not only by the metrics that its own stage optimised. The table gives a typical check for five deliveries.

| What is delivered     | What the next stage needs                                      | A typical check                                                         |
|:----------------------|:---------------------------------------------------------------|:------------------------------------------------------------------------|
| Data mixture          | data that improve the model and contain no benchmark questions | train small models on it, search it for benchmark questions             |
| Pretrained weights    | performance in line with the model’s size and data             | compare benchmark scores during the run with those of a reference model |
| Base model            | a model that improves under fine-tuning                        | fine-tune a copy briefly, then evaluate it                              |
| Candidate for release | a model that is better than the current one, and safe          | run the full set of evaluations, including human evaluation of answers  |
| Served version        | the same answers as the evaluated model                        | compare both on the same requests                                       |

**The third row in the running example.** In selecting the data for mid-training, the Olmo 3 team did not rely on benchmark scores of the base model alone. Checkpoints from trial runs were quickly fine-tuned on instructions and then evaluated on the benchmarks of post-training [Olmo Team 2025 (Olmo 3), Section 3.5 Stage 2: Midtraining, ‘Integration tests’]. An improvement of the base model that disappears after fine-tuning is thereby identified before the final run.

**What was checked.** The result of an evaluation is valid only for the weights that were evaluated. It must therefore be recorded which weights these were and how they were produced, since they need not be the last checkpoint of a run. The final base model of Olmo 3 32B merges the last three checkpoints of its long-context run [Olmo Team 2025 (Olmo 3), Section 3.6 Stage 3: Long-context Extension, ‘Model souping’]. Merging here means averaging the weights, and the result is called a model soup. Each result should therefore be accompanied by its lineage, the record of the runs, the code, and the data that produced it. Poolside, a company that builds coding models, describes a system in which every checkpoint, evaluation result, and “deployment can be traced back to the training run that produced it” [Abadji et al. 2026, Section 2.1 Factory Principles, ‘End-to-end Lineage’].

**Who checks.** The authors of a result have expectations about it, and may overlook evidence against them. The report on Llama 3 describes two rules that separate development from evaluation. The pretraining data were prepared by a separate team with a strong incentive to prevent contamination with benchmark questions [Grattafiori et al. 2024, Section 10 Conclusion]. Access to the human evaluations was restricted to “a small set of researchers who do not contribute to model development” [Grattafiori et al. 2024, Section 10 Conclusion]. Lecture 9.8 §2 describes how teams divide the work. We found no published figures on the size of the staff in each stage.

**To remember.** Evaluate a result by the requirements of the next stage, record its lineage, and have it verified independently of its authors.

### A documented example: 56 days of Olmo 3

The general description does not show how the stages are scheduled in a real project. The report on Olmo 3 states the time from the start of pretraining to the evaluation of the first released reasoning model, Olmo 3 Think 32B: approximately 56 days, on a cluster with 1024 H100 GPUs [Olmo Team 2025 (Olmo 3), Section 2.4 Costs]. The H100 is a type of GPU. A second release, Olmo 3.1 Think 32B, followed after a longer run of reinforcement learning. Figure 2 shows both.

**Figure 2.** In the training of Olmo 3 Think 32B, one long stage is followed by several short ones. Pretraining accounts for 44.5 of the 56 days. The calendar is drawn to scale, and the height of a bar shows the number of GPUs held. *Try:* step from pretraining to reinforcement learning and compare the heights of the bars. *Simplified:* the stages are drawn one after another, and for reinforcement learning the bar shows a single run. For hatched parts the length or the number of GPUs is not published. The later run has its own axis, which begins again at 0.

Pretraining took about 9.5 days on 512 GPUs and a further 35 days on 1024 GPUs [Olmo Team 2025 (Olmo 3), Section 2.4 Costs], or 79% of the 56 days. Mid-training followed in about 1.5 days, as two parallel runs whose weights were merged [Olmo Team 2025 (Olmo 3), Section 2.4 Costs], and the long-context extension in one day [Olmo Team 2025 (Olmo 3), Section 2.4 Costs]. Post-training took about 9 days [Olmo Team 2025 (Olmo 3), Section 2.4 Costs] for its three steps.

> **Calculation.** The first part of the 56 days: 9.5 + 35 = 44.5 days of pretraining; 44.5 ÷ 56 = 79%; With 1.5 days of mid-training and 1 of extension: 47 ÷ 56 = 84%

The short stages consist of more than training. For SFT the team ran four versions with different learning rates in parallel for 36 hours [Olmo Team 2025 (Olmo 3), Section 2.4 Costs]. The learning rate determines the size of each weight update. A further 12 hours, approximately, were spent on evaluation, merging, and confirmation of the checkpoint [Olmo Team 2025 (Olmo 3), Section 2.4 Costs]. A quarter of the duration of this stage thus falls after the end of training.

> **Calculation.** Time after the last SFT step: 12 ÷ (36 + 12) hours = 25%

This lecture uses two estimates of the GPU-hours of pretraining. The product of GPUs and days gives about 977,000, whereas the cost study reports about 1,050,000 [Morrison et al. 2026, Table 4], or about 8% more. The sources do not explain the discrepancy. It corresponds to about three days of the entire cluster, which is more than rounding of the durations is likely to account for. Lecture 10.1 §7 compares possible reasons. All shares and costs below use the figure of the cost study, except the comparison of days and GPU-hours in §3.

> **Calculation.** Two counts for the pretraining of Olmo 3: 512 GPUs × 9.5 days × 24 h + 1,024 GPUs × 35 days × 24 h = 976,896 GPU-hours; 1,050,287 ÷ 976,896 = 1.08

The 56 days are not the length of the whole project. The training recipe had been developed on models of 7B parameters or smaller and was then rapidly applied to 32B [Olmo Team 2025 (Olmo 3), Section 2.4 Costs]. The report does not state the duration of that development, or of the preparation of data and system.

**To remember.** One long stage is followed by several short ones, and the evaluations and merges between them also require time in the schedule.

### What can be repeated

Some stages are repeated many times within the lifecycle of one model, and others hardly ever. The difference follows from their cost. Fine-tuning a finished base model takes hours or days, whereas a second main run would require weeks and much of the compute. Changes are therefore made in the stages after it.

Post-training is the stage that is repeated most frequently.

- **In rounds before the release.** For Llama 3 the methods of post-training were applied in six rounds [Grattafiori et al. 2024, Section 4.1 Modeling, ‘4.1.6 Iterative Rounds’]. In each round the team collected new data, part of it generated by the latest version of the model [Grattafiori et al. 2024, Section 4.1 Modeling, ‘4.1.6 Iterative Rounds’]. The output of one round thus became the input of the next.
- **Again after the release.** Olmo 3.1 Think 32B was produced by continuing the reinforcement learning of Olmo 3 for another 21 days on 224 GPUs [Olmo Team 2025 (Olmo 3), Section 2.4 Costs]. Its pretraining was not repeated.

Pretraining can be continued as well, but the cost approaches that of a second main run. Kimi K2.5 started from a late checkpoint of Kimi K2 and trained on another 15T tokens of text and images [Kimi Team 2026 (Kimi K2.5), Section 4.3 Pre-training Pipeline, ‘Joint Training Stages’], as many tokens as K2 itself had been trained on [Kimi Team 2026 (Kimi K2.5), Section 4.1 Foundation: Kimi K2 Base Model].

**To remember.** Post-training is repeated frequently, and the main run rarely.

### What changes with scale

Small and large models pass through largely the same stages. What changes with the size of the project is the cost of each step, and consequently the way in which the work has to be organised. Three documented main runs illustrate the difference. SmolLM3 has 3 billion parameters, Olmo 3 32 billion, and Llama 3 405B, from Meta, 405 billion.

|                                                                   | SmolLM3 |          Olmo 3 | Llama 3 405B |
|:------------------------------------------------------------------|--------:|----------------:|-------------:|
| GPUs in the main run                                              |     384 | 512, then 1,024 | up to 16,000 |
| One lost day of all GPUs, in GPU-hours                            |   9,000 |          25,000 |      384,000 |
| Mean time between unplanned interruptions, at the rate of Llama 3 |  5 days |          2 days |      3 hours |

The numbers of GPUs are taken from the reports (the passages are given above for Olmo 3 and in §4 for the other two), and the other two rows are our calculation. The last row assumes that the number of interruptions is proportional to the number of GPUs, at the rate per GPU observed for Llama 3. Other clusters can be more or less reliable. Scale has three consequences.

> **Calculation.** One lost day of the whole cluster: 384 GPUs × 24 h = 9,216 GPU-hours; 1,024 GPUs × 24 h = 24,576 GPU-hours; 16,000 GPUs × 24 h = 384,000 GPU-hours; 384,000 ÷ 276,480 = 1.4 times the main run of SmolLM3

> **Calculation.** Interruptions at the rate of Llama 3: Unplanned: (466 − 47) ÷ 54 days = 7.8 a day on 16,000 GPUs; 1,024 GPUs: 7.8 × 1,024 ÷ 16,000 = 0.5 a day, or one in 2 days; 384 GPUs: 7.8 × 384 ÷ 16,000 = 0.19 a day, or one in about 5 days

- **Repeating the main run becomes expensive.** At each of these sizes the main run occupies the GPUs for weeks, so a repetition delays every later stage. The cost of the repetition, however, increases with scale: for Llama 3, a single lost day of the cluster corresponds to more GPU-hours than the entire main run of SmolLM3. More therefore has to be validated before the start, and mostly on smaller models.
- **Failures become routine.** On a few hundred GPUs, interruptions are infrequent enough to be handled manually. On 16,000 they occur several times a day, so checkpointing and recovery have to be automated.
- **Small tests provide weaker evidence.** Some faults appear only with many GPUs, in long runs, or in large models. A test at small scale can therefore not prove that a design works at full scale. It can reject a design more safely than confirm one (§4).

Scale also affects the operation of the model. For a model with many users, serving can soon require more compute than the final training did (§5).

**To remember.** The stages remain largely the same at every scale. With increasing scale, repetition becomes expensive, failures become routine, and small tests provide weaker evidence.

### How pipelines differ between models

The stages above are a general description, from which real projects deviate. The overall order is similar in the reports read for this lecture: a base model is pretrained first and adapted afterwards. Three differences have to be considered when two reports are compared.

**The names of stages.** The same term can denote different work. In Olmo 3, mid-training belongs to the training of the base model. In Laguna, a family of coding models from Poolside, mid-training is the first step of post-training [Abadji et al. 2026, Section 4 Post-training]. The token counts for “mid-training” in the reports on the two models therefore refer to different parts of the work.

**The form of post-training.** In Olmo 3 the steps of post-training form a sequence, and each starts from the weights of the step before. The alternative is a parallel arrangement. For DeepSeek-V4, a model of 2026, several copies of the base model were trained separately, each for one domain [DeepSeek-AI et al. 2026a, Section 1 Introduction], such as mathematics or coding. One final model was then trained to reproduce the behaviour of all of them. An advantage is that a fault in one copy can be corrected without retraining the others, although the merge has to be repeated. The box below explains this merge.

**The first use of images.** Some models also accept images as input. Kimi K3, from the company Moonshot AI, was trained on text and images together from the start of pretraining [Team et al. 2026b, Section 3.3 Training Recipe]. The base model of NVIDIA’s Nemotron 3.5 Super was trained on text alone, and images were added in SFT [NVIDIA et al. 2026c, Section 3.1 Supervised Fine Tuning].

**To remember.** The order is similar, but the names of stages, the form of post-training, and the first use of images differ between models.

Merging several experts, and further examples

If several models are post-trained in parallel, they have to be merged into one at the end. This box first explains how. It then gives further examples for the three differences described above: the names of stages, the form of post-training, and the first use of images.

**How several experts become one model.** The separately trained copies are called *experts*. They are complete models, and not the components of one model that carry the same name in a mixture of experts. A common method of merging them is on-policy distillation. The final model generates a response, for example to a mathematical question. The expert for mathematics then assigns a probability to each generated token of this response, and in some methods to every other possible token. The weights of the final model are updated so that its own probabilities approach those of the expert. Because each domain has its own expert as a teacher, the final model can acquire much of the capabilities of all.

**Mid-training.** GLM-5 divides the training of its base model into pretraining and mid-training [GLM-5 Team 2026, Section 2 Pre-Training], as Olmo 3 does.

**Post-training in sequence.** GLM-5 proceeds from SFT through reinforcement learning for reasoning and for agentic tasks to a general stage of reinforcement learning [GLM-5 Team 2026, Section 3 Post-Training]. Such a sequence can degrade capabilities acquired earlier [GLM-5 Team 2026, Section 3.5 On-Policy Cross-Stage Distillation]. It therefore ends with a distillation in which the final checkpoints of the earlier stages are the teachers [GLM-5 Team 2026, Section 3.5 On-Policy Cross-Stage Distillation].

**Post-training in parallel.** DeepSeek-V4 merges more than ten experts [DeepSeek-AI et al. 2026a, Section 5.1 Post-Training Pipeline, ‘5.1.2 On-Policy Distillation’]. Kimi K3 trains nine [Team et al. 2026b, Section 4.1 Method, ‘4.1.2 Reinforcement Learning’], one for each pair of three domains and three levels of reasoning effort. Beam merges two, one for agentic tasks and one for alignment [Team et al. 2026c, Section 4 Post-Training].

**The first use of images.** The table compares at which stage six models of 2026 were first trained on images, and what this means for the pipeline.

| Images enter                    | Examples                                                                                                                                                                                             | Consequence for the pipeline                                             |
|:--------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------|
| at the start of pretraining     | Kimi K3 (above), MiniMax-M4 [MiniMax et al. 2026, Section 2.2 Multimodal Architecture], Mistral Large 4 [Mistral Large 4, Section 2.2 Data], MAI-Base-2 [Frontier Pre-training at Microsoft AI, ¶57] | data, checkpoints, and evaluations must handle images from the beginning |
| in a second part of pretraining | MiMo-V2.6-Flash, after 26T tokens of text [MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Impro, Section 3 Pre-Training]                                                                     | one more delivery to verify, from a text model to a multimodal one       |
| in fine-tuning                  | Nemotron 3.5 Super (above)                                                                                                                                                                           | the main run is that of a text model                                     |

Lecture 3.5 compares the designs, and Lecture 2.3 §3 the shares of data.

**To remember.** Post-training can be a sequence or several branches that are merged, and images can enter at three different stages.

## 2. Compute by stage

**In short.** The share of compute attributed to each stage depends on what is counted. In the final runs alone, pretraining accounted for 86% in Olmo 3 Think 32B and 96% in DeepSeek-V3. This pattern is not general: in Beam, a model of 2026, reinforcement learning probably used more GPU time than pretraining, by our estimate up to about twice as much. If experiments and failed runs are included, the share of the final runs decreases. It was 18% in the Olmo 3 project, and 63% in the pretraining of the small model SmolLM3. Before using such a figure, identify its unit, and the runs and stages that it includes.

A team that requests a cluster has to state how many GPU-hours it requires, and for which stages. This presupposes an estimate of the compute of each stage of §1, and the stages differ greatly in this respect. Published figures are the natural reference, but they appear to contradict each other, because some count only the runs that led to the released model, whereas others include all development. Once the scope of each figure is known, two questions can be answered: which stage of the final runs requires the most compute, and how much a project requires in addition to them.

### How to read a published compute figure

One report may state that pretraining accounted for 96% of the compute, and another that all final runs together accounted for 18%. Both can be correct, even for the same project, because the first is a share of the final runs, whereas the second is a share of all runs, including the preceding experiments.

Three questions establish what such a figure means.

- **Which unit?** GPU-hours, FLOPs, energy, and cost can yield different shares for the same work. Even two figures in GPU-hours are directly comparable only if the GPUs are of the same type.
- **Which runs?** A figure may cover the final runs of one model, all runs of a family of models, or all research of a company.
- **Which stages?** Some figures cover pretraining only. Data preparation, evaluation, and serving are often excluded.

**To remember.** Identify the unit, the runs, and the stages that a figure includes.

What six sources count

The six sources of this section differ in scope. The table shows what each of them includes, and what it excludes.

| Source                             | Unit                     | Runs and stages                                                                                                                                                                 | Excluded                                                                                                                                                             |
|:-----------------------------------|:-------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Report on DeepSeek-V3, Table 1     | GPU-hours, H800          | final runs of one model                                                                                                                                                         | earlier research and ablations [DeepSeek-AI et al. 2024b, Section 1 Introduction]                                                                                    |
| Report on Beam, §6.3 with Table 24 | number of GPUs, and days | pretraining and reinforcement learning of one model                                                                                                                             | GPU-hours, and the GPUs of other stages                                                                                                                              |
| Cost study of Olmo 3, Table 4      | GPU-hours, H100          | final runs of all Olmo 3 models                                                                                                                                                 | development                                                                                                                                                          |
| Cost study of Olmo 3, Table 5      | GPU-hours, H100          | all runs of all Olmo 3 models                                                                                                                                                   | synthetic data made on other GPUs, listed separately [Morrison et al. 2026, Section 4.1 Building our models, ‘Data generation’]                                      |
| Smol Training Playbook             | GPU-hours, H100          | main run of SmolLM3, ablations [Hugging Face, Smol Training Playbook, Batch size, sequence length and total training for 30B tokens, ‘Estimating Ablation Cost’], and debugging | post-training                                                                                                                                                        |
| Epoch AI                           | US dollars               | compute for research and development of a company in one period                                                                                                                 | serving of customers, and how much computing the money bought [Epoch AI, R&D and training compute, Final training runs are a small fraction of R&D compute spending] |

The sources are the reports on DeepSeek-V3 and Beam, the cost study, the Playbook, and an estimate by the research group Epoch AI (DeepSeek-AI et al. 2024b) (Team et al. 2026c) (Morrison et al. 2026) (Hugging Face, Smol Training Playbook) (Epoch AI, R&D and training compute).

**To remember.** Pay attention to the scope of each figure. Two figures are directly comparable only if they cover the same runs and stages in the same unit.

### Compute of the final runs

The narrowest scope is that of the final runs, the compute that led directly to the released model. Among the reports read, two give this compute by stage in GPU-hours. One is DeepSeek’s report on DeepSeek-V3, a model of 2024, which lists pretraining, context extension, and post-training [DeepSeek-AI et al. 2024b, Table 1]. The other is the cost study of Olmo 3 (Morrison et al. 2026).

| Stage                  | DeepSeek-V3, thousand H800 GPU-hours | Share |                                                                         Olmo 3 Think 32B, thousand H100 GPU-hours | Share |
|:-----------------------|-------------------------------------:|------:|------------------------------------------------------------------------------------------------------------------:|------:|
| Pretraining            |                                2,664 | 95.6% |                                                                             1,050 [Morrison et al. 2026, Table 4] | 86.3% |
| Mid-training           |                        none reported |       | 29, the sum of the two merged runs, 14.5 [Morrison et al. 2026, Table 4] and 14.5 [Morrison et al. 2026, Table 4] |  2.4% |
| Long-context extension |                                  119 |  4.3% |                                                                                23 [Morrison et al. 2026, Table 4] |  1.9% |
| Post-training          |                                    5 |  0.2% |                                                                                                               115 |  9.4% |
| All final runs         |                                2,788 |       |                                                                                                             1,217 |       |

For DeepSeek-V3 the table of the report gives post-training as a single figure, about 5,000 GPU-hours. For Olmo 3 the 115,000 GPU-hours are our sum of the individual steps: about 9,000 [Morrison et al. 2026, Table 4] and 9,100 [Morrison et al. 2026, Table 4] GPU-hours for the two runs of SFT whose weights were merged, 661 [Morrison et al. 2026, Table 4] for DPO, and 27,400 [Morrison et al. 2026, Table 4] and 68,500 [Morrison et al. 2026, Table 4] for reinforcement learning. The shares of the two models can be compared approximately, whereas the absolute hours cannot, because the H800 and the H100 are different GPUs.

> **Calculation.** Shares of the final runs: DeepSeek-V3: 2,664,000 ÷ 2,788,000 = 95.6%; Olmo 3 mid-training: 14,549 + 14,509 = 29,058; SFT, DPO, and RL: 18,070 + 661 + 95,900 = 114,631; All stages: 1,217,473, of which pretraining is 86.3%

In both models pretraining is by far the largest component. The share of post-training is much larger in Olmo 3, and most of it is reinforcement learning. A likely reason is that Olmo 3 Think is a reasoning model, whereas DeepSeek-V3 is not. In reinforcement learning the model generates its own training data, one token after another, and the responses of a reasoning model are long.

The compute of this stage can exceed that of pretraining. Beam, a model of 2026 from the company Reflection, was pretrained for 21.9 days [Team et al. 2026c, Section 6.3 Compute Fleet and Workload Placement, ‘GPU Training and Inference’] on 6,144 GPUs [Team et al. 2026c, Table 24]. Its reinforcement learning ran for about four weeks [Team et al. 2026c, Section 6.3 Compute Fleet and Workload Placement, ‘GPU Training and Inference’] on about 10,500 GPUs [Team et al. 2026c, Table 24]. The product of GPUs and days gives about 3.2M GPU-hours for pretraining and up to 7.1M for reinforcement learning. The second figure is probably an overestimate, because the number of GPUs varied during the stage, the four weeks may include trial runs [Team et al. 2026c, Section 4.4 RL Infrastructure], and about 10,500 is the maximum that was configured [Team et al. 2026c, Section 4.4 RL Infrastructure]. Reinforcement learning nevertheless used more GPU time than pretraining if it held more than about 4,800 GPUs on average.

> **Calculation.** GPU time of Beam: Pretraining: 6,144 GPUs × 21.9 days × 24 h = 3.2M GPU-hours; Reinforcement learning, at most: about 10,500 GPUs × 28 days × 24 h = 7.1M; 7.1M ÷ 3.2M = 2.2; Both equal at 3.2M ÷ (28 days × 24 h) = about 4,800 GPUs on average

**To remember.** Pretraining accounted for 86% and 96% of the compute of the final runs in two documented models, but extensive reinforcement learning can require more.

### Compute of a whole project

A budget based on the final runs alone would be a substantial underestimate. It must also cover the experiments that precede them, failed runs, and work that few reports include.

The cost study includes all runs for the Olmo 3 family, which comprises models of two sizes in several variants. The total is 8.34M GPU-hours [Morrison et al. 2026, Figure 1], of which 82.2% went into development, that is, experiments, failed runs, and ablations [Morrison et al. 2026, Abstract]. The final runs account for the remaining 17.8%. The table breaks down both totals by stage [Morrison et al. 2026, Table 5].

> **Calculation.** All runs and final runs of Olmo 3: 8,335,040 ÷ 1,485,329 = 5.6; 1,485,329 ÷ 8,335,040 = 17.8%; Pretraining: 48.9% of all runs and 86.5% of the final ones

| Stage                                           | All runs, thousand GPU-hours | Share | Final runs, thousand GPU-hours | Share |
|:------------------------------------------------|-----------------------------:|------:|-------------------------------:|------:|
| Pretraining                                     |                        4,074 | 48.9% |                          1,285 | 86.5% |
| Mid-training, with long context and data mixing |                        2,481 | 29.8% |                             62 |  4.2% |
| SFT                                             |                          300 |  3.6% |                             21 |  1.4% |
| DPO                                             |                           67 |  0.8% |                              2 |  0.1% |
| Reinforcement learning                          |                        1,413 | 16.9% |                            115 |  7.8% |
| Total                                           |                        8,335 |       |                          1,485 |       |

The final runs here are those of all variants, so their totals are larger than in the previous table. The largest increase in share occurs in mid-training. Its final runs are short, but many data mixtures were evaluated before them, so its share increases from 4.2% to 29.8%. That of pretraining decreases from 86.5% to about half, because its final runs are large compared with the experiments before them [Morrison et al. 2026, Section 4.3 Development costs, ‘Post-training stages are especially iteration-heavy’].

The share of development depends on the project. For SmolLM3, a model of 3B parameters from Hugging Face, the main pretraining run occupied 384 GPUs for 30 days, or about 276,000 GPU-hours [Hugging Face, Smol Training Playbook, Batch size, sequence length and total training for 30B tokens, ‘Estimating Ablation Cost’]. The total includes two further components. Ablations required about 115,000 GPU-hours, the sum of those for pretraining [Hugging Face, Smol Training Playbook, Batch size, sequence length and total training for 30B tokens, ‘Estimating Ablation Cost’] and for mid-training [Hugging Face, Smol Training Playbook, Batch size, sequence length and total training for 30B tokens, ‘Estimating Ablation Cost’]. A restart after a fault, with the debugging, required about 46,000 [Hugging Face, Smol Training Playbook, Batch size, sequence length and total training for 30B tokens, ‘Estimating Ablation Cost’]. The total is about 438,000 GPU-hours [Hugging Face, Smol Training Playbook, Batch size, sequence length and total training for 30B tokens, ‘Estimating Ablation Cost’]. Ablations and debugging thus account for about 161,000 GPU-hours, or 37%, and the main run remained the larger component. This figure excludes post-training and is not directly comparable with the 82.2%. For entire companies, external estimates indicate, as in Olmo 3, that final runs are the smaller part of the compute spending on research and development.

> **Calculation.** SmolLM3, pretraining only: Main run: 384 GPUs × 30 days × 24 h = 276,480; Ablations: 192 GPUs × (15 + 10) days × 24 h = 115,200; Restart and debugging: 384 GPUs × 3 days × 24 h + 192 GPUs × 4 days × 24 h = 46,080; Total: 276,480 + 115,200 + 46,080 = 437,760; Ablations and debugging: 161,280 ÷ 437,760 = 37%; Main run: 276,480 ÷ 437,760 = 63%; For the pretraining ablations the table of the source gives 15 days, whereas its text gives 20. With 20 days on 192 GPUs the share of ablations and debugging would be 40%

Two further components are often missing from published figures, although they can be substantial.

- **Evaluation.** During the development of the post-training of Olmo 3 on a 7B model, evaluation consumed between 10 and 20% of the compute budget [Olmo Team 2025 (Olmo 3), Section 4.1 Main Results for Olmo 3 Think, ‘4.1.1 Evaluation Details’]. Reasoning models generate long responses, which increases the cost of each evaluation.
- **Data.** The Olmo 3 project used about 4.9M GPU-hours on another type of GPU to generate synthetic text [Morrison et al. 2026, Section 4.1 Building our models, ‘Data generation’]. The 8.34M GPU-hours exclude them, because they are not directly comparable to H100 hours [Morrison et al. 2026, Section 4.1 Building our models, ‘Data generation’].

Lecture 5.6 shows how GPU-hours are planned (§1), what capacity costs (§4 and §5), and what experiments added in published cases (§7).

**To remember.** In the Olmo 3 project, all runs together required more than five times the compute of the final runs.

Spending of whole companies

In the Olmo 3 project, development required much more compute than the final runs. Whether the same holds for companies is difficult to establish, because they do not publish this division. Epoch AI estimated it, for OpenAI in an earlier study and later for MiniMax and Z.ai. For these two the compute spending on research and development is taken from the documents of their stock-exchange listings [Epoch AI, R&D and training compute, Breaking down MiniMax and Z.ai’s compute spending], and the cost of the final runs is mostly Epoch AI’s own estimate [Epoch AI, R&D and training compute, Breaking down MiniMax and Z.ai’s compute spending]. Final training runs accounted for 9.6% of the compute spending on research and development for OpenAI, 22.6% for MiniMax, and 12.3% for Z.ai [Epoch AI, R&D and training compute, Final training runs are a small fraction of R&D compute spending].

The 17.8% of Olmo 3 lies in the same range, but this agreement is weaker evidence than it appears. The estimates measure the compute spending of a company on all its research over a period of time, whereas the cost study measures the GPU-hours of one family of models. The authors of the estimates also caution, mainly with regard to the differences between the companies, that they have no more than three data points, each of them with a wide margin of error [Epoch AI, R&D and training compute, R&D compute and catch-up growth].

**To remember.** External estimates agree in direction, but they measure spending and not GPU-hours.

## 3. Time by stage

**In short.** Duration and compute are different quantities. The later reinforcement learning run of Olmo 3 took almost half as many days as its pretraining, but only 12% as many GPU-hours. The duration of a stage can be limited by the generation of responses, by a decision, or by a repair, and additional GPUs do not shorten all of these. Five pretraining runs compared in this section took from about three weeks to about three months. Preparation and safety work can add months before and after them.

A budget in GPU-hours does not determine when the model will be ready. Some stages use few GPUs for many days, whereas others occupy the entire cluster for a short time. Even a team with sufficient hardware can therefore miss its deadline. Planning a schedule requires knowledge of what limits each stage, how long documented runs have taken, and how much work precedes and follows them.

### Why more GPUs do not always save time

It seems plausible that a stage with little compute is also short, and that additional GPUs shorten any stage. Neither holds in general.

Two stages of the running example illustrate this. The later run of reinforcement learning, for Olmo 3.1, held 224 GPUs for 21 days. This corresponds to 47% of the days of pretraining, but only 12% of its GPU-hours.

> **Calculation.** Days and GPU-hours of two stages of Olmo 3: Later run: 224 GPUs × 21 days × 24 h = 112,896 GPU-hours; Pretraining: 512 GPUs × 9.5 days × 24 h + 1,024 GPUs × 35 days × 24 h = 976,896; Days: 21 ÷ 44.5 = 47%; GPU-hours: 112,896 ÷ 976,896 = 12%

Pretraining can use an entire cluster, because its work parallelises well. The data are distributed over the GPUs, and if necessary the model as well. Up to a limit, doubling the number of GPUs reduces the duration to little more than half. In other stages the duration can depend on factors that additional GPUs do not affect. Three are common.

- **Sequential work.** In reinforcement learning the model generates responses, each of them one token after another. More GPUs can generate more responses in parallel, but they hardly accelerate a single long response. In one of the principal reinforcement learning runs of Olmo 3, generating the responses for one step took 1,000 seconds [Olmo Team 2025 (Olmo 3), Section 4.4 Reinforcement Learning with OlmoRL : The Cherry on Top, ‘Fully asynchronous t…]. The training on earlier responses ran concurrently and took less time, so that generation alone was the bottleneck [Olmo Team 2025 (Olmo 3), Section 4.4 Reinforcement Learning with OlmoRL : The Cherry on Top, ‘Fully asynchronous t…]. Additional GPUs for training would not have shortened the run. The cost study adds that some responses finish very late, and that additional GPUs for generation do not fully resolve this [Morrison et al. 2026, Appendix B RLVR engineering details]. Lecture 6.5 §1 explains this stage.
- **Decisions.** A stage ends with evaluations and a selection, as in the 12 hours after the SFT of Olmo 3 (§1).
- **Failures and repairs.** The DPO of Olmo 3, with trials of several learning rates, required about 18 hours but extended over several days, because the cluster was unstable [Olmo Team 2025 (Olmo 3), Section 2.4 Costs].

A plan should therefore identify the limiting factor of each stage. If it is the amount of computation, additional GPUs help. If it is the generation of long responses, faster generation or shorter responses help. If it is a decision, the evaluations should be ready when the run ends, and the responsibility for the decision should be assigned.

**To remember.** Estimate what limits a stage before allocating more GPUs. They shorten it only if the limit is the amount of computation.

### Typical durations

Published durations provide a reference for the planning of a main run. The table lists five pretraining runs for which one is available. In all five the duration covers pretraining only, by the developer’s own account.

| Model                                    | Year | Days of pretraining                                                                                           | GPUs                                                                                                                              |
|:-----------------------------------------|:-----|:--------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------|
| Beam                                     | 2026 | 21.9 days [Team et al. 2026c, Section 6.3 Compute Fleet and Workload Placement, ‘GPU Training and Inference’] | 6,144 GB300                                                                                                                       |
| MAI-Base-2, from Microsoft               | 2026 | 38 days [Frontier Pre-training at Microsoft AI, ¶10]                                                          | about 16,000 GB200                                                                                                                |
| Mistral Large 4                          | 2026 | 45 days [Mistral Large 4, Section 2.3 Training]                                                               | 3,840 GB200 [Mistral Large 4, Section 2.3 Training]                                                                               |
| DeepSeek-V3                              | 2024 | less than two months [DeepSeek-AI et al. 2024b, Section 1 Introduction]                                       | 2,048 H800                                                                                                                        |
| Apertus 70B, from a Swiss public project | 2025 | roughly 3 months [Coles et al. 2026, I Introduction]                                                          | up to 4,096 [Coles et al. 2026, IV-A From Sandbox to Production, ‘IV-A 1 Interplay Between Linux, GPU Drivers, Interconne…] GH200 |

The last column names types of NVIDIA chips. H800 and GH200 belong to the same generation as the H100, and GB200 and GB300 to the next one. The sources are the reports on these models (Team et al. 2026c) (Frontier Pre-training at Microsoft AI) (Mistral Large 4) (DeepSeek-AI et al. 2024b) (Coles et al. 2026). MAI-Base-2 took fewer days than Mistral Large 4 but about 3.5 times as many GPU-hours, on the same type of GPU.

> **Calculation.** Two pretraining runs on GB200 GPUs: MAI-Base-2: about 16,000 GPUs × 38 days × 24 h = 14.6M GPU-hours; Mistral Large 4: 3,840 GPUs × 45 days × 24 h = 4.15M; 14.6M ÷ 4.15M = 3.5

A duration can be interpreted only if its start and its end are known. “Five weeks” can be the length of a pretraining run, the time from the start of training to the release, or the last of several attempts. Reports differ in the interval that they measure.

**To remember.** The five pretraining runs in the table took from about three weeks to three months. A duration has to be stated with its start and end.

Further durations

Other reports also give durations, but these begin and end at different points.

| Model                   | What the duration covers                              | Duration                                                                                                             | GPUs or other chips                                                       |
|:------------------------|:------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------|
| Olmo 3 Think 32B (2025) | start of pretraining to the evaluated reasoning model | about 56 days [Olmo Team 2025 (Olmo 3), Section 2.4 Costs]                                                           | up to 1,024 H100                                                          |
| Next Olmo (2026)        | pretraining                                           | 17.8 days [Ai2 and Google Cloud 2026, ¶8]                                                                            | 3,072 TPU v4, chips made by Google                                        |
| Beam (2026)             | reinforcement learning                                | about four weeks [Team et al. 2026c, Section 6.3 Compute Fleet and Workload Placement, ‘GPU Training and Inference’] | up to about 10.5K GB300                                                   |
| Inkling 2 Small (2026)  | one run of reinforcement learning                     | 9 days [Introducing Inkling 2 Small, Training Inkling 2 Small]                                                       | 2,048, type not stated                                                    |
| Laguna XS.2 (2026)      | start of training to release                          | five weeks [Abadji et al. 2026, Section 1 Introduction]                                                              | 2,048 H200 in pretraining                                                 |
| Laguna S 2.1 (2026)     | start of training to launch                           | under nine weeks [Introducing Laguna S 2.1, ¶2]                                                                      | 4,096 H200 [Introducing Laguna S 2.1, The bets we're making] at the start |

Every row is the developer’s own account (Olmo Team 2025 (Olmo 3)) (Ai2 and Google Cloud 2026) (Team et al. 2026c) (Introducing Inkling 2 Small) (Abadji et al. 2026) (Introducing Laguna S 2.1).

Epoch AI collected the training times of many frontier models and estimates that they have grown by about 1.4x per year since 2020 [Epoch AI, longest training run, Learn more about this graph]. It also identifies economic reasons against runs of more than about nine months [Epoch AI, longest training run, Learn more about this graph]. All runs listed in this section are well below that limit.

**To remember.** Durations that start and end at different points should not be ranked.

### Time before and after training

The training stages are only a part of the schedule. They are preceded by planning, the preparation of the system, and the preparation of data, and followed by evaluation, safety work, and the release. Few reports give the duration of these parts. The report on Apertus gives roughly eight months [Coles et al. 2026, VI Lessons Learnt] for the core of the project, in which pretraining ran from March to early August 2025 [Coles et al. 2026, VI Lessons Learnt]. This period covers two models, the 70B model and then a smaller one [Coles et al. 2026, VI Lessons Learnt], while the three months in the table are those of the larger model alone. A storm also interrupted the cooling of the cluster temporarily. The authors conclude that a plan must allocate time for such contingencies [Coles et al. 2026, VI Lessons Learnt].

The period after training can be long as well. Before the launch of GPT-4, OpenAI spent six months on research on safety, the assessment of risks, and improvement [GPT-4 System Card, Section 2.12 Acceleration]. Safety work can also interrupt the training itself. In 2026 OpenAI reported a two-week pause in the reinforcement learning of its latest models [OpenAI 2026, pacing model development, Pacing model development in an era of cyber-critical capabilities], because more capable models also pose greater risks when they are trained and tested inside a company. During the pause it strengthened the security and the monitoring of the environments in which they are trained [OpenAI 2026, pacing model development, Pacing model development in an era of cyber-critical capabilities].

**To remember.** Preparation and safety work can take months, so a schedule has to allocate time for them as well.

## 4. Faults and checks

**In short.** The cost of a fault is the work that has to be repeated, from the last clean state to the moment of detection. A fault in pretraining is therefore very expensive if it is detected at the end, and affordable if it is detected early. The model SmolLM3 had such a fault. The training loss appeared normal, and only a comparison with an earlier model revealed the fault. Effective protection consists of tests before the run, evaluations during it, clean checkpoints, and conditions for the next step that are specified in advance.

In a project with thousands of GPUs and months of work, faults are unavoidable. A *fault* here is any error that degrades the result of a stage, whether it lies in the data, the software, the hardware, or the plan. Some faults stop the training immediately. The more dangerous ones do not, and are detected only when later work already depends on them. The GPU-hours of §2 allow the cost of such a fault to be estimated, and this estimate indicates which checks justify their cost and when a run should be stopped.

### Why the main run is a special case

Software engineering has established practices for dealing with faults. The complete program is built and tested after every change, a change that causes a regression is reverted, and a faulty release is soon followed by a corrected one.

All three practices reach a limit at the main run. The model cannot be rebuilt for each test, because one build requires weeks and most of the compute. A harmful change can be reverted only by returning to an earlier checkpoint, and the training since then is lost. A released model whose pretraining was faulty cannot simply be corrected, because that would require another main run. In practice, corrections are made in post-training or in the system around the model.

The other stages are closer to conventional software development. Most of their steps are short enough to be repeated, and the system that serves a model can be tested and modified like any other software. Particular care is required where a repetition is most expensive. Design choices should therefore be tested and refined before the main run, in small runs that take hours or days, whereas changes during the main run should be rare and well justified.

**To remember.** The main run cannot be repeated for each test, and reverting a change discards training progress. Test and iterate before it starts, in small and short runs.

### A fault found early: SmolLM3

SmolLM3, the model with 3B parameters from §2, is the only case of a fault in a main run for which the sources read here report both the cause and the cost. The team at Hugging Face planned to train it on 11T tokens [Hugging Face, Smol Training Playbook, Scaling Surprises], on 384 H100 GPUs for about a month [Hugging Face, Smol Training Playbook, Scaling Laws: How Many Parameters, How Much Data?].

After about two days, at 1T tokens, the evaluations revealed an unexpected result. The new model performed worse than its smaller predecessor SmolLM2, with 1.7B parameters, at the same point of training [Hugging Face, Smol Training Playbook, Long run (3.2M steps), ‘Mystery \#4—Unsatisfactory Performance’]. The cause was an error in the code for tensor parallelism, which splits a layer over several GPUs. Each GPU should have initialised its part with different random numbers, but all used the same random seed [Hugging Face, Smol Training Playbook, Long run (3.2M steps), ‘Mystery \#4—Unsatisfactory Performance’]. The initial weights on different GPUs were therefore correlated, which impaired the convergence of the training [Hugging Face, Smol Training Playbook, Long run (3.2M steps), ‘Mystery \#4—Unsatisfactory Performance’]. The team corrected the error and restarted the run (Hugging Face, Smol Training Playbook).

Two common indicators had not revealed the fault. The first is the *loss*, the error of the model in predicting the next token, which is monitored throughout a run. The team reports that it was not the loss curve that revealed the fault, because the curve looked fine [Hugging Face, Smol Training Playbook, Staying the Course, ‘Training Monitoring: Beyond Loss Curves’]. The second is the ablations before the start. They had used the same code, and their results were plausible [Hugging Face, Smol Training Playbook, Long run (3.2M steps), ‘Mystery \#4—Unsatisfactory Performance’]. A comparison among such runs cannot reveal a fault that all of them share.

The fault became visible through a reference that did not contain it. SmolLM2 was small enough for one GPU and had been trained without this code [Hugging Face, Smol Training Playbook, Long run (3.2M steps), ‘Mystery \#4—Unsatisfactory Performance’], and evaluations of its intermediate checkpoints were available [Hugging Face, Smol Training Playbook, Staying the Course, ‘Training Monitoring: Beyond Loss Curves’].

The restart and the debugging together required about 46,000 GPU-hours [Hugging Face, Smol Training Playbook, Batch size, sequence length and total training for 30B tokens, ‘Estimating Ablation Cost’], or 17% of the roughly 276,000 [Hugging Face, Smol Training Playbook, Batch size, sequence length and total training for 30B tokens, ‘Estimating Ablation Cost’] of the main run. The larger part of this, about 10%, was probably the repeated training, because the fault had been present from the start and was detected after one eleventh of the tokens. Without the restart, the team expected a model no better than its predecessor, at almost twice the training cost [Hugging Face, Smol Training Playbook, Staying the Course, ‘Fix and Restart vs. Fix on the Fly’].

> **Calculation.** Cost of the fault in SmolLM3: All: 46,080 ÷ 276,480 = 17%; Three days on 384 GPUs: 27,648 GPU-hours, or 10%; Four days on 192 GPUs: 18,432 GPU-hours, or 7%; Found after 1 of 11 trillion tokens: 9%

**To remember.** Evaluate during the run, and compare with a reference model whose results are known. A normal loss curve does not demonstrate that a run is free of faults.

### The cost of a fault

The case of SmolLM3 suggests that the cost of a fault depends on the time of its detection. The GPU-hours of Olmo 3 from §2 allow this dependence to be quantified.

When a fault cannot be repaired in place, the team returns to the last *clean state*, that is, to the last saved weights that the fault has not affected. All training between that state and the moment of detection has to be repeated.

**A fault found at the end.** Suppose that a fault is present in the pretraining of Olmo 3 Think 32B from its first day and is detected after the reinforcement learning. All final runs have to be repeated, about 1,217,000 GPU-hours. If the fault is instead introduced at the start of mid-training, the pretrained weights are unaffected, and about 167,000 GPU-hours are repeated. The first fault costs about seven times as much as the second, because pretraining accounts for most of the GPU-hours.

> **Calculation.** Repeated work when the fault is found at the end: From the start of pretraining: all stages, 1,217,473 GPU-hours; From the start of mid-training: 1,217,473 − 1,050,287 = 167,186; 1,217,473 ÷ 167,186 = 7.3

**The same fault found early.** If the fault in pretraining is detected after one eleventh of the run, as in SmolLM3, no later stage has begun, and about 95,000 GPU-hours are repeated instead of 1.2 million. This is less than for the fault in mid-training that is detected at the end. Figure 3 shows how the cost increases with the time until detection.

> **Calculation.** The same fault found early: 1,050,287 ÷ 11 = 95,481 GPU-hours; 95,481 ÷ 1,217,473 = 8%

**Figure 3.** The later a fault is detected, the more GPU-hours have to be repeated. The example is Olmo 3 Think 32B. If detected on day 56, a fault from the start of pretraining costs 1.22 million GPU-hours, and one from the start of mid-training 0.17 million. The mark shows the same pretraining fault detected after one eleventh of the run, as in SmolLM3. The upper line becomes steeper on day 9.5, when the number of GPUs doubled. *Try:* move the day of detection and compare day 7 with day 44. *Simplified:* only final runs are counted, and no later clean checkpoint is available. That the GPU-hours are distributed evenly over the GPUs and days of each stage is our assumption.

The actual cost can be higher, because the diagnosis takes time, and the hyperparameters of later stages, such as the learning rate, may have to be tuned again.

One quantity in this example is uncertain. The cost study reports 3.6 times as many GPU-hours for reinforcement learning as one run of five days accounts for, and no source states which runs were included. This affects the factor of seven, but not the conclusion.

**To remember.** The cost of a fault depends on the last clean state and on the time of detection, not only on the stage.

Repeated work for every stage

This box extends the calculation to a fault in any stage. In every row the fault is present from the start of the stage and is detected after the last one.

| Stage in which the fault begins | Compute of the stage, thousand GPU-hours | To repeat if found at the end, thousand GPU-hours | Share of all final runs |
|:--------------------------------|-----------------------------------------:|--------------------------------------------------:|------------------------:|
| Pretraining                     |                                    1,050 |                                             1,217 |                    100% |
| Mid-training                    |                                       29 |                                               167 |                     14% |
| Long-context extension          |                                       23 |                                               138 |                     11% |
| SFT                             |                                       18 |                                               115 |                      9% |
| DPO                             |                                      0.7 |                                                97 |                      8% |
| Reinforcement learning          |                                       96 |                                                96 |                      8% |

The third column adds the hours of a stage and of all stages after it. If $H_j$ stands for the GPU-hours of stage $j$, the work to repeat for a fault that begins in stage $k$ is

$$
R_k = \sum_{j \ge k} H_j .
$$

The row for DPO shows that a fault in an inexpensive stage can be costly. The stage itself requires 661 GPU-hours, but the reinforcement learning starts from its weights.

**To remember.** A fault in an inexpensive stage can be costly, because later stages depend on it.

How uncertain hours change the result

This box examines the sensitivity of the calculation above to one uncertain quantity, the 95,900 GPU-hours of reinforcement learning. The report on Olmo 3 states that this stage ran on 8 nodes for training and 20 for generating responses [Olmo Team 2025 (Olmo 3), Section 4.4 Reinforcement Learning with OlmoRL : The Cherry on Top, ‘4.4.3 OlmoRL Infrast…], with 8 GPUs each, and that the final runs took about 5 days [Olmo Team 2025 (Olmo 3), Section 2.4 Costs]. One such run amounts to 26,880 GPU-hours, which is the bar in Figure 2. The figure of the cost study is 3.6 times as large. It may include several runs. It cannot include the whole later run of 21 days, which alone amounts to 112,896 GPU-hours. Neither source states which runs were included.

> **Calculation.** Two records of the same stage: One run: 224 GPUs × 5 days × 24 h = 26,880 GPU-hours; Cost study: 27,400 + 68,500 = 95,900; 95,900 ÷ 26,880 = 3.6; The later run: 224 GPUs × 21 days × 24 h = 112,896

The table repeats the comparison between a fault in pretraining and one in mid-training, both detected at the end, under different assumptions about the runs. The published figure lies between three and four parallel runs. The last row adds the whole later run, although the figure is too small to contain it.

| Runs counted for reinforcement learning               | Its GPU-hours | To repeat, fault in pretraining | To repeat, fault in mid-training | Ratio |
|:------------------------------------------------------|--------------:|--------------------------------:|---------------------------------:|------:|
| One run in the five days                              |        26,880 |                       1,148,453 |                           98,166 |  11.7 |
| Three parallel runs                                   |        80,640 |                       1,202,213 |                          151,926 |   7.9 |
| The figure of the cost study                          |        95,900 |                       1,217,473 |                          167,186 |   7.3 |
| One run in the five days and the later run of 21 days |       139,776 |                       1,261,349 |                          211,062 |   6.0 |

The fault in pretraining costs about 6 to 12 times as much in these cases. In a model with more compute for reinforcement learning than for pretraining, as is probable for Beam (§2), the two costs would be much closer.

> **Calculation.** One row of the table: All stages except reinforcement learning: 1,121,573 GPU-hours, from mid-training on 71,286; With one run: (1,121,573 + 26,880) ÷ (71,286 + 26,880) = 11.7

**To remember.** The uncertainty affects the ratio, which lies between about 6 and 12, but not the conclusion.

### How to find faults early

The earlier a fault is detected, the less it costs. No single check detects all faults, because some stop the run immediately, whereas others have no symptom except a slightly worse model. The table therefore assigns to each kind of fault the check that is designed for it.

| Kind of fault                                                                           | Protection                                                                           | When           |
|:----------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------|:---------------|
| An unsuitable choice of design or data                                                  | small runs, and designs that have been validated before                              | before the run |
| An error in the code, for example where a model is split over GPUs                      | tests of the parts, then a short run of the whole system (see Lecture 1.5 §3 and §4) | before the run |
| A GPU or a cable that fails and stops the job                                           | checkpoints and an automatic restart (see Lecture 5.3 §4)                            | during the run |
| Degraded learning without an error message                                              | evaluation against a reference model                                                 | during the run |
| A sudden increase of the loss (a loss spike)                                            | return to a clean checkpoint, and removal of the cause (see Lecture 1.5 §7)          | during the run |
| Hardware that returns wrong results without reporting an error (silent data corruption) | repeated and compared computations (see Lecture 5.4)                                 | during the run |

**Before the run.** Small runs can reject a design choice more reliably than they can confirm one. In the experience of Hugging Face, a choice that reduces performance at small scale can be ruled out for large scale [Hugging Face, Smol Training Playbook, Ablation Setup, ‘Setting Up Our Ablation Framework’]. A choice that improves performance at small scale still has to be validated on a reasonable number of tokens [Hugging Face, Smol Training Playbook, Ablation Setup, ‘Setting Up Our Ablation Framework’]. The rule for rejection assumes that the better of two designs at small scale is also the better one at large scale, which does not always hold.

Tests of the components are not sufficient, because some errors appear only when the components interact. The last step before the start is therefore a short end-to-end run of the complete system: load the data, train, save a checkpoint, restore it, and evaluate.

**During the run.** Large runs are interrupted frequently. The run of Llama 3 405B, on up to 16,000 GPUs [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.1 Training Infrastructure’], had 466 interruptions in 54 days [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…], 47 of them planned [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…]. That is about nine a day. With checkpoints and automatic recovery the loss of time nevertheless remained small: more than 90% of the elapsed time was useful training [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…].

> **Calculation.** Interruptions of Llama 3: 466 ÷ 54 days = 8.6 a day

A return to a checkpoint is effective only if the cause is removed. In the training of DeepSeek-V4 the loss increased suddenly several times. Returning to a checkpoint restored the run temporarily, but did not prevent the recurrence of these spikes [DeepSeek-AI et al. 2026a, Section 4.2 Pre-Training Setups, ‘4.2.3 Mitigating Training Instability’]. The effective measures were to change how tokens are assigned to the experts of the model, which appeared to amplify extreme values, and to limit these values directly [DeepSeek-AI et al. 2026a, Section 4.2 Pre-Training Setups, ‘4.2.3 Mitigating Training Instability’]. Some checkpoints should also be retained for longer than a restart requires, because a silent fault may be detected only days after it began.

**To remember.** Before the run, test the components and the complete system. During it, evaluate regularly, and retain clean checkpoints.

#### When a check is worth its cost (research level)

Checks also consume compute, so their number has to be limited. This part derives two simple rules, one for a single check and one for the distance between repeated checks. The derivation and the example values marked as assumed are ours.

**A single check.** Let a check cost $c$ GPU-hours. A fault is present with probability $p$, and the check detects it with probability $d$. If it does, the fault is corrected now, with $R_{\text{now}}$ GPU-hours to repeat. If not, it is detected at the end, with $R_{\text{end}}$. The check saves $p\,d\,(R_{\text{end}} - R_{\text{now}})$ on average. It can also raise a false alarm. In a run without a fault this happens with probability $f$ and costs $A$ GPU-hours of diagnosis. The check pays if

$$
p\,d\,(R_{\text{end}} - R_{\text{now}}) \;>\; c + (1-p)\,f A .
$$

Take a check after one eleventh of the pretraining of Olmo 3 Think 32B. The difference between the two amounts of repeated work is about 1,122,000 GPU-hours. Assume $c$ = 2,000 GPU-hours, $d$ = 0.5, $f$ = 0.05, and $A$ = 10,000 GPU-hours. The check then pays if the probability of a fault is above 0.45%, or one run in about 220. Under these assumptions even a check that misses half of the faults can justify its cost.

> **Calculation.** When the example check pays: Saved work: 1,217,473 − 95,481 = 1,121,992 GPU-hours; Without false alarms: 2,000 ÷ (0.5 × 1,121,992) = 0.36%; With false alarms: (2,000 + 0.05 × 10,000) ÷ (0.5 × 1,121,992 + 0.05 × 10,000) = 0.45%; 1 ÷ 0.45% = one run in about 220

**Repeated checks.** Suppose that checks are made after every $\tau$ GPU-hours of a run of $H$ GPU-hours, and that each detects every fault that began since the last one. A fault then costs $\tau$ wherever in the interval it began, because the last state known to be clean is the one of the previous check. Let faults be rare, with an average number $\lambda$ per GPU-hour. Checks and repeated work together cost about

$$
\frac{H}{\tau}\,c + \lambda H\,\tau .
$$

The first term decreases as $\tau$ increases, and the second increases. The sum is minimal where its derivative, $-Hc/\tau^2 + \lambda H$, is zero:

$$
\tau^\star = \sqrt{\frac{c}{\lambda}} .
$$

At this distance the two terms are equal. With one fault expected in the whole run, $\lambda = 1/H$, and with $c$ = 2,000 the pretraining of Olmo 3 would be checked about 23 times. The rule has the same form as the one for the distance between checkpoints in Lecture 5.2 §2. The difference is that a failure that stops the job is detected immediately and loses half an interval on average, whereas a silent fault loses a whole one.

> **Calculation.** Distance between checks in the example: √(2,000 × 1,050,287) = 45,832 GPU-hours; 45,832 ÷ 1,050,287 = 4.4% of the run, or about 23 checks; Checks and repeated work together: 2 × 45,832 = 91,664 GPU-hours, or 9%

The main limitation is that we found no published values for the probabilities. The rules nevertheless allow comparisons. The first shows that a check can pay even if faults are improbable, when $R_{\text{end}}$ is large, and that false alarms can matter as much as the cost of the check. The second shows that checks should be more frequent when they are inexpensive or faults are common.

**To remember.** A check pays if its own cost and that of its false alarms are lower than the repeated work it is expected to save.

### Deciding whether to continue

The result of a check has to be followed by a decision. Two decisions recur in every project: whether a stage is complete, so that the next expensive one can begin, and whether a run with a suspected fault should be stopped. Both are easier if the condition has been specified before the result is known. Afterwards there are always arguments for continuing, because hardware is idle and much compute has already been spent.

**When is a stage finished?** The team of Llama 3 trained the model on longer sequences until it had adapted to the longer inputs [Grattafiori et al. 2024, Section 3.4 Training Recipe, ‘3.4.2 Long Context Pre-Training’], and stated the criteria. Performance on short inputs had to recover completely, and the model had to find every fact hidden in long texts [Grattafiori et al. 2024, Section 3.4 Training Recipe, ‘3.4.2 Long Context Pre-Training’]. Such an exit criterion verifies the new capability, and also that existing ones have not regressed.

**When is a restart right?** A restart costs the work since the last clean state. For a fault that is present from the first day this cost increases during the run, so the decision can change with time. The following condition for a main run is an example of our own, modelled on the case of SmolLM3.

- *Measure.* At every trillion tokens, evaluate on five fixed benchmarks, and compare with the previous model at the same number of tokens.
- *Condition.* If the new model scores lower on at least three of them at two consecutive evaluations, by more than the usual variation between repeated evaluations, stop the run.
- *Next step.* Repeat a short part of the run, remove one difference between the two models at a time, and continue only when the cause has been identified.
- *Limit.* After a third of the run, do not stop automatically. First compare the cost of a restart with the expected loss of quality.

Each project has to choose its own thresholds, but they have to be fixed before the run.

A written condition also makes a change of criterion visible. In a public planning issue of Marin, an open project that trains language models, small models were to forecast the score of a large one. They did not do so reliably [\[evals\] Fit hero ladder hinted scores and decide go/no-go fo, Comment (davidlundgren, 2026-12-03)]. The next stage proceeded nevertheless. The stated reason was that they do forecast how a change in the training recipe changes the score [\[evals\] Fit hero ladder hinted scores and decide go/no-go fo, Comment (davidlundgren, 2026-12-12)]. This may be a valid reason, but it differs from the criterion specified in advance, and the public record makes the change visible. Lecture 3.0 §3 treats such forecasts.

**To remember.** Specify the condition for the next expensive step in writing before the result is known.

## 5. After the release

**In short.** With the release the operational phase of the model begins. Every answer requires compute, so the cumulative cost of serving increases for as long as the model is used. By our calculation from one day of DeepSeek’s service, serving two related models would equal the final training of one of them after about 64 days. The model also requires maintenance. Its weights, the system that serves it, and the product around it are all modified from time to time, and each change can degrade the answers. Eventually the model is replaced. Its users then need notice, and time to evaluate the replacement. Experience from its use informs the next model.

The release is often regarded as the goal of the project, but for the model it is the beginning of its use. From this point users depend on it, and the work has no fixed end. The questions of the earlier sections arise again under these new conditions: what does the stage cost, which faults occur, and how are they detected? A further question is specific to this phase, because every model is eventually replaced: how can it be withdrawn from service without harm to its users?

### Compute for serving

The use of a trained model is not free, because each token of each answer requires compute. The final training is a one-time cost, whereas the cost of serving accumulates with every day of use.

DeepSeek has published numbers that allow a comparison. For 24 hours in February 2025 the company reported the number of nodes that served its models V3 and R1 to all users. R1 is a reasoning model that DeepSeek built on the base model of V3 [DeepSeek-AI 2025 (DeepSeek-R1), Section 1 Introduction]. The average was 226.75 nodes with 8 H800 GPUs each [DeepSeek 2025, inference system overview, ¶15]. That is about 43,500 GPU-hours in a day. The final training of DeepSeek-V3 required 2.788M GPU-hours [DeepSeek-AI et al. 2024b, Section 1 Introduction] on the same type of GPU. At the load of that day, serving equals the final training after about 64 days, and after a year it would have consumed more than five times as much. Figure 4 shows the two lines.

> **Calculation.** Training and serving of DeepSeek: 226.75 nodes × 8 GPUs × 24 h = 43,536 GPU-hours a day; 2,788,000 ÷ 43,536 = 64 days; One year: 365 × 43,536 = 15.9M GPU-hours, or 5.7 times the final training

**Figure 4.** The final training is a one-time cost, but the compute for serving accumulates with every day of use. At the load that DeepSeek measured on one day in February 2025, serving equals the final training of DeepSeek-V3 after about 64 days. *Try:* halve the load, then triple it, and observe how far the intersection moves. *Simplified:* the load covers two models, V3 and R1, and is assumed to stay the same every day. The horizontal line contains only the final training of V3.

The result is an order-of-magnitude estimate, based on one day of one company. The two quantities also differ in scope: the serving covers V3 and R1, whereas the training covers only the final runs of V3. Nor is the load constant. Even within the day, DeepSeek used fewer nodes at night and allocated the others to research and training [DeepSeek 2025, inference system overview, ¶15]. For a model with few users, serving may never reach the compute of the final training.

It does not follow that companies spend most of their compute on serving, because they develop new models at the same time. Epoch AI derives from Anthropic’s listing document that the serving of paying customers was 38% of the company’s compute spending in 2025 [Anthropic’s compute spending is increasing by 4x per year, Learn more about this graph] and 26% in the first nine months of 2026 [Anthropic’s compute spending is increasing by 4x per year, Learn more about this graph]. For OpenAI it cites media reports of around 50% in 2025 [Anthropic’s compute spending is increasing by 4x per year, Learn more about this graph], up from about a third in 2024 [Anthropic’s compute spending is increasing by 4x per year, Learn more about this graph].

The comparison has a practical implication for engineers. The size and the architecture of a model are chosen in the first stage, but they largely determine the cost of every later answer. An architecture that costs more to train can therefore be the less expensive one over the whole lifecycle. Lecture 3.0 §4 includes serving in the choice of size, and Lecture 7.1 §2 derives the cost of a served token.

**To remember.** The final training is a one-time cost, whereas serving costs accumulate for as long as the model is used.

The calculation, and a second case

This box states the assumptions behind the 64 days, and gives a second case that is measured in energy instead of GPU-hours.

**Assumptions.** The calculation divides the hours of the final training by the hours of serving per day, and assumes that every day has the measured load. With half the load the two are equal after 128 days, and with twice the load after 32. Two further factors are excluded. The additional training of R1 and the experiments before the final runs would delay the point of equality. Other companies also serve the published weights, on hardware that is not counted.

> **Calculation.** Other loads: Half the load: 2,788,000 ÷ 21,768 = 128 days; Twice the load: 2,788,000 ÷ 87,072 = 32 days

**Energy at OpenAI.** OpenAI has estimated, from a sample, the energy consumption of a request, by which it means one question of a user with all the computation that its answer needs. For ChatGPT and Codex in July 2026 the median was 0.33 watt-hours, and the mean 2.9, because long tasks require much more [Inference Water and Energy Use, Section 4 Results]. This is the energy of inference, the computation of the answers. For the energy of training, the company divided that of one pretraining run by all requests that the model had processed up to 7 October 2026. The result was 2.43 watt-hours for each request [Inference Water and Energy Use, Section 4.2 Pretraining], and it had fallen by 34% from month to month since the release [Inference Water and Energy Use, Section 4.2 Pretraining].

This is the same effect expressed per request: the longer a model is used, the smaller is the share of its pretraining in each answer. The authors advise against adding the two numbers [Inference Water and Energy Use, Section 4.2 Pretraining], because the model is still in use and the share of its pretraining continues to decrease.

**To remember.** The result is valid for one service and one day, and varies with the load.

### Maintenance of a model in service

The weights of a model in service do not deteriorate, but its environment changes continuously. Users require capabilities that it lacks, faults are identified, and more efficient methods of serving become available. *Maintenance* is all work that preserves or improves the quality of the service after the release. Three components that can change should be distinguished, because they are usually modified by different teams and each has its own procedure for reverting a change.

| Component                                                                                | Typical reason for a change                     | Usually responsible    | Check before full deployment                  | Way to revert                 |
|:-----------------------------------------------------------------------------------------|:------------------------------------------------|:-----------------------|:----------------------------------------------|:------------------------------|
| The weights, by new post-training                                                        | improved behaviour, a new capability            | the post-training team | the full evaluation of a candidate            | the previous weights          |
| The serving system                                                                       | lower cost, new hardware, correction of a fault | the serving team       | unchanged quality on a fixed set of requests  | the previous software version |
| The product around the model, such as its standing instructions or how long it may think | speed, style, new functions                     | the product team       | the same evaluations, run through the product | the previous setting          |

**New weights.** An update of the model in service requires further post-training, but no repetition of the main run. In about a year OpenAI released five major updates of GPT-4o in ChatGPT, each with new post-training [OpenAI 2025, on sycophancy (second article), How we update models in ChatGPT].

The difficulty is to improve one capability without causing a regression in another. One industrial team, which maintains a deployed model with 7B parameters, accepts new training data only if the target scores increase and two other benchmarks decrease by no more than one point [Rajbahadur et al. 2026, Section 3.1 Setting: a bounded patch on a live system (C1, C3)]. Scores also vary between repeated evaluations. In an experiment for its paper the team therefore ran each benchmark 16 times [Rajbahadur et al. 2026, Section 2 The Challenges of Data Programming, ‘Challenge C3: End-to-End System Integratio…]. It does not state how many repetitions suffice in routine operation. Lecture 8.1 §4 treats this question.

**One change at a time.** When several changes are released together, their effects cannot be separated. In the update of GPT-4o of April 2025, OpenAI combined several changes that had each looked beneficial and may together have caused the problem [OpenAI 2025, on sycophancy (second article), What went wrong in training the April 25th model update]: the model had become *sycophantic*, that is, it flattered its users and agreed with them too readily. The company first mitigated the effect by changing the system prompt, the standing instructions of the model [OpenAI 2025, on sycophancy (second article), What we did to address the issue], and then returned to the previous version, which took about 24 hours [OpenAI 2025, on sycophancy (second article), What we did to address the issue]. Such a rollback is possible only if the previous version has been kept available.

**Gradual deployment.** A new version can first be deployed to a small share of the users. If their answers degrade, few users are affected during the response, and the new version is the most likely cause. Lecture 9.4 §4 describes this procedure.

**Published weights.** These measures assume that the developer of the model also serves it. If the weights have been published, other providers serve copies of the model as well. The developer can offer them a new version, but cannot modify or withdraw the copies.

**To remember.** Monitor quality, change one component at a time, and keep the previous version available for a rollback.

### Finding the cause of degraded answers

Reports from users that the answers have degraded describe a symptom, but provide little information about its cause, because an answer depends on the weights, on the system that serves them, and on the product around them. Three published cases of degraded answers had three different causes.

- **Post-training.** The GPT-4o update of April 2025 changed the weights. Evaluations before the release and tests with a small number of users had generally been favourable [OpenAI 2025, on sycophancy (second article), Why did we not catch this in our review process?], but none of the evaluations before a release was designed to measure sycophancy [OpenAI 2025, on sycophancy (second article), Why did we not catch this in our review process?]. Some expert testers had indicated that the behaviour felt slightly off [OpenAI 2025, on sycophancy (second article), Why did we not catch this in our review process?]. The company released the update because of the positive signals from users [OpenAI 2025, on sycophancy (second article), Why did we not catch this in our review process?], and later called this the wrong decision [OpenAI 2025, on sycophancy (second article), Why did we not catch this in our review process?].
- **Serving.** In August and September 2025 some users of Anthropic’s models received degraded answers. The cause was faults in the serving infrastructure alone [Anthropic 2025, postmortem, ¶3], three of them concurrently. The company’s evaluations did not capture the degradation that users were reporting [Anthropic 2025, postmortem, Why detection was difficult], and it lacked a clear way to attribute the reports to its recent changes [Anthropic 2025, postmortem, Why detection was difficult].
- **Product.** In March and April 2026 users of Claude Code, Anthropic’s tool for programmers, and of two related products reported degraded answers. The cause was three changes in the products, and programs that called the models directly were not affected [Anthropic 2026, postmortem of April, ¶1]. One of the changes was a lower default for the reasoning effort, which determines how long the model thinks.

A fault in pretraining can also degrade answers, as in SmolLM3 (§4), but then the model has performed below expectation from the start. These cases suggest the following diagnostic sequence.

1.  *Since when?* If the degradation began on a certain day, list all changes shortly before it, in all three components. If the model never performed better, examine its training.
2.  *With or without the product?* Send the same requests to the model directly. If the answers are good there, the product is the likely cause.
3.  *On this system or on every system?* Run the same weights on a reference system that is known to be correct. If the answers are good there, the serving system is the likely cause. If not, compare the weights with the previous ones.

Several causes can be present simultaneously, as in both cases from Anthropic, and each then explains only a part of the reports. Lecture 9.5 (§2 and §5) analyses these two cases in detail, and Lecture 7.6 §7 treats faults in serving.

**To remember.** The same symptom can originate in training, post-training, serving, or the product. Compare with a reference version, and consult the record of changes.

### Retirement and replacement

Each model in service requires hardware, evaluations, and staff with knowledge of it. When a newer model performs the same tasks better or at a lower cost, the old one is usually retired.

For users this is a change imposed by the provider. Their applications may depend on specific behaviour of the old model, and even a more capable model can behave differently. Providers therefore announce a retirement in advance. The announcement is called deprecation. The model generally remains available after it, but only until the stated date. Four large providers commit to a minimum notice of between 45 days and 6 months for generally available models, depending on the provider and the model. The box below lists the conditions. Lecture 9.4 §6 treats them further.

The providers state few reasons for retirements. OpenAI writes that it retires older models as it launches safer and more capable ones [OpenAI, model deprecations (page), Overview], and Amazon that this mostly happens when newer versions become available [Amazon, Bedrock model lifecycle (page), Active]. Anthropic gives a more detailed explanation. It names capacity for new models [Anthropic, model deprecations (page), Deprecation downsides and mitigations], because the cost of keeping models in service grows roughly in line with their number [Anthropic, commitments on deprecation, ¶5]. It also names disadvantages, for example that researchers lose access to models that they study [Anthropic, model deprecations (page), Deprecation downsides and mitigations] (Anthropic, commitments on deprecation). Many model names contain a date. In Anthropic’s table, seven retired models left service about 12 to 25 months after the date in their names. That date need not be the day of release, and we found no broader study.

> **Calculation.** From the date in the name to retirement: Shortest: Claude Sonnet 3.7 and Claude Opus 4.1, 365 days each, or 12 months; Longest: Claude Haiku 3, 7 March 2024 to 20 April 2026, 25 months

A retirement can be planned like a release. Select a replacement and evaluate it on the actual tasks of the users. Announce the date and the replacement together, and allow users time for evaluations of their own. Decide also what is preserved, because a deleted model can be neither studied nor restored. Anthropic has committed to keep the weights of all publicly released models for at least as long as the company exists [Anthropic, commitments on deprecation, ¶6].

**To remember.** Retirement requires notice, an evaluated replacement, and a decision on what is preserved.

Notice periods of four providers

The table gives the shortest regular notice for generally available models, as read on 23 December 2026.

| Provider          | Shortest regular notice                                                                                                                                                                                  | After the date                                                                                                                     |
|:------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------|
| Amazon Bedrock    | 6 months for most models, 45 days for the others [Amazon, Bedrock model lifecycle (page), Model lifecycle]                                                                                               | requests fail [Amazon, Bedrock model lifecycle (page), Legacy and end-of-life (EOL) models]                                        |
| Anthropic         | 60 days [Anthropic, model deprecations (page), Notifications]                                                                                                                                            | requests fail [Anthropic, model deprecations (page), Migrating to replacements]                                                    |
| Microsoft Foundry | 60 days [Microsoft, Foundry model lifecycle (page), ¶4]                                                                                                                                                  | standard services move to another model automatically [Microsoft, Foundry model lifecycle (page), Automatic upgrades], others fail |
| OpenAI            | 6 months [OpenAI, model deprecations (page), Model deprecation notice periods], 3 months for specialised variants and image models [OpenAI, model deprecations (page), Model deprecation notice periods] | requests are no longer accepted [OpenAI, model deprecations (page), Overview]                                                      |

The sources are the providers’ own pages, which can change (Amazon, Bedrock model lifecycle (page)) (Anthropic, model deprecations (page)) (Microsoft, Foundry model lifecycle (page)) (OpenAI, model deprecations (page)). Amazon’s page applies to models launched there on or after 7 September 2026 [Amazon, Bedrock model lifecycle (page), Model lifecycle]. Amazon closes a model to newcomers as soon as the notice begins, and customers who do not use it for 15 days can lose access [Amazon, Bedrock model lifecycle (page), Legacy and end-of-life (EOL) models]. A shorter notice is possible in exceptional cases: OpenAI reserves it for concerns of safety or compliance [OpenAI, model deprecations (page), Model deprecation notice periods], and Microsoft for problems of compliance or security [Microsoft, Foundry model lifecycle (page), Security-driven retirements]. Rule and practice can also differ. OpenAI’s own list gives its general model GPT-4o three months, from 14 October 2026 to 14 January 2027 [OpenAI, model deprecations (page), Upcoming deprecations], and does not say which rule applies. Amazon and OpenAI mention that access can be extended in some cases, by dedicated capacity at OpenAI [OpenAI, model deprecations (page), Model deprecation notice periods] and by a private arrangement at Amazon [Amazon, Bedrock model lifecycle (page), Legacy and end-of-life (EOL) models].

**To remember.** Examine the conditions of a notice period, because rule and practice can differ.

### What the next model learns

The pipeline does not end with the retirement of one model, since some of the feedback in Figure 1 leads into the next.

- **Experience for the plan.** Results from one model inform the design of the next. Poolside began a smaller model just after the pretraining of a larger one had finished [Abadji et al. 2026, Section 1 Introduction]. For it the team reviewed its earlier decisions on architecture and data, and revised several of them [Abadji et al. 2026, Section 3.1 Architecture & Training, ‘From Laguna M.1 to Laguna XS.2 ​​’].
- **Data generated by a finished model.** Kimi K3 was fine-tuned partly on examples synthesised with models of the earlier Kimi series [Team et al. 2026b, Section 4.1 Method, ‘4.1.1 Supervised Fine-Tuning’].
- **Faults observed in use.** A fault can be converted into an evaluation that later models have to pass. After the update of April 2025, OpenAI began to integrate evaluations of sycophancy into its checks before a release [OpenAI 2025, on sycophancy (second article), Why did we not catch this in our review process?].

A fault can also be converted into training data, but then the evaluation requires care. If the same kind of case is used for both, a high score may show only that the model has learnt these cases. OpenAI describes such a problem with an evaluation constructed from errors in real conversations. For the model GPT-6.2 Astra, a training intervention aimed at similar errors improved mainly the score on this evaluation [GPT-6.3 Astra System Card, Section 4.1.1.2 Held-Out Status of Alignment Benchmarks]. When the intervention was removed for the next version, the score regressed [GPT-6.3 Astra System Card, Section 4.1.1.2 Held-Out Status of Alignment Benchmarks]. OpenAI interprets this as some overfitting [GPT-6.3 Astra System Card, Section 4.1.1.2 Held-Out Status of Alignment Benchmarks], although the two sets had been constructed separately. Some evaluations should therefore differ in kind from all training data, and not only be separate from them.

**To remember.** Faults observed in use provide evaluations and data for the next model. Some evaluations must differ in kind from the training data.

## 6. Summary

**In short.** The lifecycle of a model has ten stages, and only the main run is planned to happen once. The stages before it reduce uncertainty, and those after it can be repeated. A figure on compute has to state its unit, its runs, and its stages, and a duration its start and end. The cost of a fault depends on when it is detected. After the release the model is served, maintained, and retired, and the experience gained informs the next one.

- **The pipeline.** The work extends from the plan to the retirement of the model. The main run is planned to happen once, so uncertainty is reduced before it and changes are made after it. Between two stages, evaluate the result by the requirements of the next stage, record its lineage, and have it verified independently.
- **Scale.** The stages are largely the same for small and large models. At large scale the main run can hardly be repeated, failures are routine, and small tests provide weaker evidence.
- **Compute.** In the final runs of two documented models, pretraining accounted for 86% and 96%. In Beam, reinforcement learning probably used more GPU time than pretraining. In the Olmo 3 project, all runs together required more than five times the compute of the final ones. Always identify the scope of a figure.
- **Time.** Durations cannot be inferred from GPU-hours alone. A stage can be limited by the generation of long responses, by a decision, or by a repair, and more GPUs help only if the limit is computation. A schedule also has to allocate time for preparation and safety work.
- **Faults.** The cost of a fault is the work between the last clean state and its detection. A fault in pretraining that is detected early can cost less than one in mid-training that is detected at the end. Evaluate during the run, compare with a reference model, and specify conditions before the results are known.
- **After the release.** Serving can consume as much compute as the final training within months, if the model has many users. Changes to the weights, the serving system, and the product can all degrade the answers, so each requires an evaluation and the possibility of a rollback. A retirement requires notice, an evaluated replacement, and a decision on what is preserved.

One principle underlies all six points. Consider the entire lifecycle of the model before deciding about one stage, because the consequences of the decision often appear in another.

## 7. Open questions

- **How long does preparation take?** Most reports begin with the first day of pretraining. The time and the staff required for planning, the system, and the data are not reported, so the duration of an entire project is rarely known.
- **Does the share of development grow with the size of the model?** In Olmo 3 it was 82%, at up to 32B parameters. The authors of the cost study expect the ratio of development to final runs to increase further [Morrison et al. 2026, Section 4.3 Development costs, ‘Development costs grow with pipeline complexity’], because pipelines become more complex. A larger main run could also reduce the share, if the compute for experiments does not increase in proportion.
- **What does a model cost over its entire lifecycle?** We found no source that reports the serving compute of one model from its release to its retirement, or the effort of its maintenance. The comparison in §5 is based on a single day.
- **When is a fault worth a restart?** SmolLM3 was restarted at 9% of its run, when little was lost. Later in a run the team would have to estimate how much the fault will degrade the final model, which is difficult to predict from an intermediate checkpoint.

## 8. Check yourself

**Explain**

1.  Why does the main run come after three stages of preparation, and why are most changes made in the stages after it?
2.  A report says that pretraining took 96% of the compute. Another says that final runs took 18%. How can both be true of the same project?

**Estimate**

3.  A run holds 2,048 GPUs for 30 days. How many GPU-hours is this? A fault from its first day is found on day 6. How many GPU-hours have to be repeated, if no earlier clean checkpoint exists?
4.  The final training of a model took 3 million GPU-hours. Its service holds 1,000 GPUs all day. After how many days has serving used as much? What happens to this number if the load doubles?

**Diagnose**

5.  The loss of a new model looks normal, but its benchmark scores are lower than those of the previous model at the same number of tokens. Which faults could explain this, and which comparison would you make next?
6.  Since Monday, users have reported degraded answers. Sent directly to the model, the same requests receive good answers. Which component do you examine first?

**Decide**

7.  Reinforcement learning is the slowest stage of your schedule. You are offered twice as many GPUs for it. What do you have to establish before you accept?
8.  A model that a few customers still use is to be retired. Specify the steps and the condition under which you would end the service.

Answers

1.  The main run is long and expensive, and is therefore planned to happen once. Questions that small runs can answer are settled before it. Later stages are shorter and start from its checkpoint, so they can be repeated without it (§1).
2.  The first is a share of the final runs. The second is the share of the final runs in all runs, including experiments. In Olmo 3 the two numbers were 86.5% and 17.8% (§2).
3.  2,048 × 30 × 24 = 1,474,560 GPU-hours. The first six days hold 2,048 × 6 × 24 = 294,912, and these are repeated (§4).
4.  1,000 GPUs use 24,000 GPU-hours a day, so the two are equal after 125 days. With twice the load it takes half as long, 62.5 days (§5).
5.  A silent fault impairs the training without causing an error message, for example an error in the code that splits the model over GPUs, or a fault in the data. List the differences between the two training setups, and repeat a short run with one of them removed at a time (§4).
6.  The product around the model: its system prompt, its settings, and the requests that it sends to the model. List what changed there shortly before Monday (§5).
7.  The limiting factor of the stage. If training steps wait for the generation of long responses, more GPUs help only in part, and more GPUs for training do not help at all (§3).
8.  Select a replacement, evaluate it on the customers’ own tasks, announce the date, allow time for migration, and decide what is preserved. A possible condition: the notice period has passed, and no important use remains without an evaluated replacement (§5).

## 9. Limits of the evidence

**In short.** Most facts in this lecture are reported by the developers about their own models, and few sources cover an entire lifecycle. The training of Olmo 3 is well documented, whereas the time before training, the compute of serving over a whole lifecycle, and the effort of maintenance are not.

Most numbers in this lecture come from the companies and institutes that built the models. They cannot be verified independently. Three limitations are most relevant to the conclusions.

- **Much of the evidence concerns one model.** Olmo 3 was developed by a research institute that publishes its work, and it is smaller than the largest commercial models. Its shares of compute should not be regarded as typical. The hours of its reinforcement learning are uncertain (box in §4).
- **The costs of faults are mostly calculated.** In the one case with a published cost, SmolLM3, the fault was detected early. The sources read here contain no measured case of a fault in a main run that was detected late. This absence provides little information about the frequency of such faults, because teams have few incentives to publish them.
- **The phase after the release is documented only in part.** The compute of serving is derived from one day of one service. The three cases of degraded answers were published voluntarily by two companies. For retirement there are rules and dates from providers, but hardly any account of how the decisions are made.

The general descriptions of stages, checks, and steps without a coloured underline are common engineering knowledge or our own summary. They are not taken from one of the reports.

**To remember.** Most figures are reported by the developers themselves, and few sources cover the entire lifecycle of a model.

Table of evidence

The table lists each main result of the lecture with its sources.

| Result                                                                                                            | Source                                      | Kind of source                                                | Year         |
|:------------------------------------------------------------------------------------------------------------------|:--------------------------------------------|:--------------------------------------------------------------|:-------------|
| Stages, durations, and GPUs of Olmo 3, and the later run of 21 days                                               | Olmo 3                                      | technical report                                              | 2025         |
| GPU-hours by stage, final runs and development                                                                    | Morrison et al., the cost study             | preprint from the same project                                | 2026         |
| Final runs by stage                                                                                               | DeepSeek-V3                                 | technical report                                              | 2024         |
| Six rounds, exit test, interruptions, separate teams                                                              | Llama 3                                     | technical report                                              | 2024         |
| Forms of post-training                                                                                            | Olmo 3, GLM-5, DeepSeek-V4, Kimi K3, Beam   | technical reports                                             | 2025, 2026   |
| Mid-training as post-training, record of origin, small model after a large one                                    | Laguna                                      | technical report                                              | 2026         |
| First use of images                                                                                               | reports named in the text and the box of §1 | technical reports                                             | 2026         |
| GPUs and days of pretraining                                                                                      | Beam, MAI-Base-2, Mistral Large 4, Apertus  | technical reports, an engineering paper                       | 2026         |
| Further durations                                                                                                 | Next Olmo, Inkling 2 Small, Laguna S 2.1    | company posts                                                 | 2026         |
| Fault, restart, and compute of SmolLM3                                                                            | Smol Training Playbook                      | account by the team                                           | 2025         |
| Continued pretraining                                                                                             | Kimi K2.5                                   | technical report                                              | 2026         |
| Final runs as a share of companies’ compute spending on research, training times over the years, share of serving | Epoch AI                                    | outside estimates                                             | 2026         |
| Six months of safety work, pause of reinforcement learning                                                        | OpenAI                                      | company documents                                             | 2023, 2026   |
| Decision to go ahead for another reason                                                                           | Marin                                       | public planning issue, partly written by an automated account | 2026         |
| One day of serving                                                                                                | DeepSeek                                    | company document                                              | 2025         |
| Origin of R1                                                                                                      | DeepSeek-R1                                 | technical report                                              | 2025         |
| Energy of requests and of one pretraining run                                                                     | OpenAI                                      | company paper                                                 | 2026         |
| Updates and rollback of GPT-4o                                                                                    | OpenAI                                      | company post                                                  | 2025         |
| Rule for accepting new training data                                                                              | Rajbahadur et al.                           | preprint, one industrial case                                 | 2026         |
| Faults in serving and in the product                                                                              | Anthropic                                   | company posts                                                 | 2025, 2026   |
| An evaluation constructed from real errors                                                                        | OpenAI, GPT-6.3 Astra                       | system card                                                   | 2026         |
| Notice periods, reason for retirement, promise to keep weights                                                    | Amazon, Anthropic, Microsoft, OpenAI        | provider pages                                                | read in 2026 |

Lectures by stage

The course is ordered by subject, and the subjects do not follow the lifecycle of a model exactly. This table shows where each stage is treated.

| Stage                  | Lectures                                                                                                                                                                                                                                                                                                              |
|:-----------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1\. Plan               | 3.0 `f3-0-scaling-laws`; 3.1 `f3-decoder-block`; 3.2 `f3-2-attention-and-alternatives`; 3.3 `f3-3-experts-and-optimizers`; 3.6 `f3-6-training-step`; 1.1 `f1-performance-accounting`; 3.5 `f3-5-multimodal`; 5.6 `f5-6-planning-a-run`                                                                                |
| 2\. Prepare the system | 1.2 `f1-2-machine-model`; 1.3 `f1-3-software-stack`; 1.4 `f1-4-delivered-performance`; 1.5 `f1-5-testing-debugging`; 3.4 `f3-4-low-precision-kernels`; 0.2 `f0-2-reference-architecture`; 1.6 `f1-6-new-hardware`; 5.5 `f5-5-training-platform`; 9.1 `f9-1-research-infrastructure`; 9.2 `f9-2-codebase-architecture` |
| 3\. Prepare the data   | 2.1 `f2-crawl-to-documents`; 2.2 `f2-2-matching-text`; 2.3 `f2-3-token-budget`; 2.4 `f2-4-documents-to-batches`; 2.5 `f2-5-batches`; 9.7 `f9-7-data-governance`                                                                                                                                                       |
| 4\. Pretrain           | 4.1 `f4-sharded-data-parallelism`; 4.2 `f4-2-tensor-sequence-context`; 4.3 `f4-3-pipeline-schedules`; 4.4 `f4-4-experts-and-comm-runtimes`; 4.5 `f4-5-composing-parallelism`; 5.1 `f5-failure-at-scale`; 5.2 `f5-2-checkpointing`; 5.3 `f5-3-detection-recovery`; 5.4 `f5-4-silent-data-corruption`                   |
| 5\. Mid-train          | 6.1 `f6-midtraining-context`; 2.3 `f2-3-token-budget` (§6 on staged data)                                                                                                                                                                                                                                             |
| 6\. Post-train         | 6.0 `f6-0-sft-data`; 6.2 `f6-2-preference-optimization`; 6.3 `f6-3-rlvr`; 6.4 `f6-4-agentic-rl`; 6.5 `f6-5-distributed-rl`; 6.6 `f6-6-training-inference-mismatch`; 7.7 `f7-7-distillation`                                                                                                                           |
| 7\. Evaluate           | 8.1 `f8-score-statistics`; 8.2 `f8-2-judges-and-leaderboards`; 8.3 `f8-3-benchmarks-harnesses`; 8.5 `f8-5-guardrails-and-monitors`; 8.7 `f8-7-interpretability-tooling`; 9.3 `f9-3-evaluation-infrastructure`                                                                                                         |
| 8\. Release            | 7.5 `f7-5-inference-quantization`; 7.6 `f7-6-fleet-operations` (§7 on release checks); 9.4 `f9-4-shipping-a-model`; 9.6 `f9-6-securing-weights`                                                                                                                                                                       |
| 9\. Serve and maintain | 7.1 `f7-serving-engine`; 7.2 `f7-2-kv-cache`; 7.3 `f7-3-disaggregated-serving`; 7.4 `f7-4-speculative-decoding`; 7.6 `f7-6-fleet-operations`; 7.8 `f7-8-compute-at-inference`; 8.4 `f8-4-production-monitoring`; 8.6 `f8-6-deployment-accounting`; 9.5 `f9-5-incidents`                                               |
| 10\. Retire            | 9.4 `f9-4-shipping-a-model` (§6 on versions and deprecation)                                                                                                                                                                                                                                                          |
| All stages             | 9.8 `f9-8-teams`; 9.9 `f9-9-research-agents`; 10.1 `f10-1-capstone`                                                                                                                                                                                                                                                   |

## Further reading

- Olmo Team, *Olmo 3* (2025), §2: a complete model described stage by stage, with the schedule in §2.4 (Olmo Team 2025 (Olmo 3)).
- Morrison et al., *The Hidden Cost of Thinking* (2026): the compute of every stage of Olmo 3, including development (Morrison et al. 2026).
- Hugging Face, *The Smol Training Playbook* (2025): how a small team planned a run, and how a fault was found after its launch (Hugging Face, Smol Training Playbook).
- Llama Team, *The Llama 3 Herd of Models* (2024): rounds of post-training, and interruptions of a large main run (Grattafiori et al. 2024).
- Coles et al. (2026), on the training of Apertus: a whole project seen from a public computing centre (Coles et al. 2026).
- OpenAI, *Expanding on what we missed with sycophancy* (2025): how an update made a model flatter its users (the “sycophancy” of the title), why this was not detected, and how the update was reverted (OpenAI 2025, on sycophancy (second article)).

## References

- [evals] Fit hero ladder hinted scores and decide go/no-go fo. [evals] Fit hero ladder hinted scores and decide go/no-go for Stage 2 (marin-community/marin #11870). https://github.com/marin-community/marin/issues/11870
- Abadji et al. 2026. Laguna M.1/XS.2 Technical Report. https://arxiv.org/abs/2605.27605
- Ai2 and Google Cloud 2026. Training the next Olmo with Google Cloud TPUs. https://huggingface.co/blog/allenai/google-cloud-neurips
- Amazon, Bedrock model lifecycle (page). Model lifecycle. https://docs.aws.amazon.com/bedrock/latest/userguide/model-lifecycle.html
- Anthropic 2025, postmortem. A postmortem of three recent issues. https://www.anthropic.com/research/a-postmortem-of-three-recent-issues
- Anthropic 2026, postmortem of April. An update on Claude Code quality reports. https://www.anthropic.com/engineering/april-23-postmortem
- Anthropic, commitments on deprecation. Commitments on model deprecation and preservation. https://www.anthropic.com/research/deprecation-commitments
- Anthropic, model deprecations (page). Model deprecations. https://platform.claude.com/docs/en/about-claude/model-deprecations
- Anthropic’s compute spending is increasing by 4x per year. Anthropic’s compute spending is increasing by 4x per year. https://epoch.ai/data-insights/anthropic-openai-compute-spend-growth
- Coles et al. 2026. An Engineering Journey Training Large Language Models at Scale on Alps: The Apertus Experience. https://arxiv.org/abs/2604.12973
- DeepSeek 2025, inference system overview. deepseek-ai/open-infra-index: 202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md. https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md
- DeepSeek-AI 2025 (DeepSeek-R1). DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. https://arxiv.org/abs/2501.12948
- DeepSeek-AI et al. 2024b. DeepSeek-V3 Technical Report. https://arxiv.org/abs/2412.19437
- DeepSeek-AI et al. 2026a. DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence. https://arxiv.org/abs/2606.19348
- Epoch AI, longest training run. Frontier LLM training runs can’t get much longer. https://epoch.ai/data-insights/longest-training-run
- Epoch AI, R&D and training compute. Final training runs account for a minority of R&D compute spending. https://epoch.ai/gradient-updates/r-and-d-vs-training-compute
- Frontier Pre-training at Microsoft AI. Frontier Pre-training at Microsoft AI. https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/
- GLM-5 Team 2026. GLM-5: from Vibe Coding to Agentic Engineering. https://arxiv.org/abs/2602.15763
- GPT-4 System Card. GPT-4 System Card. https://cdn.openai.com/papers/gpt-4-system-card.pdf
- GPT-6.3 Astra System Card. GPT-6.3 Astra System Card. https://deploymentsafety.openai.com/gpt-6-3-astra
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Hugging Face, Smol Training Playbook. The Smol Training Playbook: The Secrets to Building World-Class LLMs. https://huggingfacetb-smol-training-playbook.hf.space/
- Inference Water and Energy Use. Inference Water and Energy Use. https://cdn.openai.com/pdf/inference-energy-and-water-use.pdf
- Introducing Inkling 2 Small. Introducing Inkling 2 Small. https://thinkingmachines.ai/news/inkling-2-small/
- Introducing Laguna S 2.1. Introducing Laguna S 2.1. https://poolside.ai/blog/introducing-laguna-s-2-1
- Kimi Team 2026 (Kimi K2.5). Kimi K2.5: Visual Agentic Intelligence. https://arxiv.org/abs/2602.02276
- Microsoft, Foundry model lifecycle (page). Foundry Models lifecycle and support policy. https://learn.microsoft.com/en-us/azure/foundry/openai/concepts/model-retirements
- MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Impro. MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Improvement. https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL/resolve/main/MiMo_V2_6_technical_report.pdf
- MiniMax et al. 2026. MiniMax-M4: Scaling Model Intelligence Under Compute Constraints. https://arxiv.org/abs/2612.11484
- Mistral Large 4. Mistral Large 4. https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/main/assets/technical_report.pdf
- Morrison et al. 2026. The Hidden Cost of Thinking: Energy Use and Environmental Impact of LMs Beyond Pretraining. https://arxiv.org/abs/2605.01158
- NVIDIA et al. 2026c. Nemotron 3.5 Super and Lightning: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Models for Agentic AI. https://arxiv.org/abs/2610.38095
- Olmo Team 2025 (Olmo 3). Olmo 3. https://arxiv.org/abs/2512.13961
- OpenAI 2025, on sycophancy (second article). Expanding on what we missed with sycophancy. https://openai.com/index/expanding-on-sycophancy/
- OpenAI 2026, pacing model development. Pacing model development in an era of cyber-critical capabilities. https://openai.com/index/pacing-model-development-cyber-capabilities/
- OpenAI, model deprecations (page). Deprecations. https://developers.openai.com/api/docs/deprecations
- Rajbahadur et al. 2026. LLM Post-Training as Brownfield Maintenance: An Industrial Perspective on Dataware Engineering. https://arxiv.org/abs/2608.31102
- Team et al. 2026b. Kimi K3: Open Frontier Intelligence. https://arxiv.org/abs/2607.24653
- Team et al. 2026c. Beam Model Technical Report. https://arxiv.org/abs/2611.26358
