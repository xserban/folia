# Capstone: one model run from plan to release

Source: https://xserban.github.io/folia/frontier-systems/posts/f10-1-capstone/ · Version 0.13 (2026-12-27) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Olmo Team 2025 (Olmo 3), Section 1 Introduction], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This last lecture follows one published run from the plan to the release and tests its numbers against one another. The lecture assumes the rest of the course and names the lecture that explains each step.*

## Introduction

The earlier lectures of this course each treated one part of the work on a large model. This last one follows a single published run from the plan to the release and asks how the parts combine. For each stage it states what was decided, with which numbers, which artefact went on to the next stage, and what went wrong. It names the lecture that explains the mechanism and does not explain it again.

The running example is Olmo 3 Think 32B, a reasoning model with 32 billion parameters from the Allen Institute for AI (Ai2), released in November 2025. We chose it because of what was published with it. Its report describes the release as containing “every stage, checkpoint, datapoint, and dependency required to create it” [Olmo Team 2025 (Olmo 3), Section 1 Introduction], and a second paper of the project counts the GPU-hours of each stage, final and experimental [Morrison et al. 2026, Table 5]. The run is not typical of the largest laboratories: the model is dense, of moderate size, and was trained on at most 1,024 GPUs.

One calculation connects all stages. The number of tokens, the measured throughput, and the calendar are three statements about one run. If the number of GPUs is known, each of the three follows from the other two. Published values can therefore be tested against each other, and a disagreement shows that something is missing from the record. §1 carries out this calculation for the pretraining, and every later stage returns to it.

**Three kinds of number.** They are kept apart in one form throughout the lecture. A *reported* number stands in a source, and in the text a small number leads to a note with the passage. A *computed* number is ours. The sign beside it opens the calculation, and values from the times of the checkpoints can be recalculated with the table of launches in §9. An *assumed* number is our choice, and the word “assume” or “assumed” always stands with it. In tables, a column or row named “Kind” states which of the three applies. Where a source is silent, we write “not in the documents we read”. The information may still exist elsewhere.

**Outline.** The background describes the run and its published files. §1 introduces the calculation. §2 to §5 follow the stages: plan and data, pretraining, the two short stages that complete the base model, and post-training with the release. §6 traces one early decision through all later stages. §7 compares all stages in one account, and §8 applies the calculation to larger runs. §9 contains exercises with the released files, and §10 closes the course with a list of questions for reading a new technical report.

**To remember.** Read the published numbers of a run as statements that can test one another. Three of them, together with the number of GPUs, contain one more than is needed, and this extra one is the test.

## Background: the run and its record

**In short.** The run consists of ten stages, of which pretraining takes most of the computing and most of the days. Three groups of files describe it: files written by the run itself, files made for the release, and texts about the run. They differ in places, and the files written by the run are the closest evidence.

### Ten stages

A model passes through stages, each of which turns one artefact into the next (see Lecture 0.1 §1). For Olmo 3 Think 32B we distinguish ten, which differ from the ten of that lecture. Post-training is divided into its three methods, the context extension stands apart from mid-training, evaluation and release are one stage, and the later continuation is added, whereas the preparation of the system, the service to users, and the end of the model are left out. The report counts 56 days on a cluster of 1,024 H100 GPUs [Olmo Team 2025 (Olmo 3), Section 2.4 Costs] from the start of pretraining to the evaluated model. Figure 1 shows how unequally the stages share these days and the GPU-hours.

**Figure 1.** One of ten stages takes most of the computing and most of the time. The upper bar divides the 1.22 million GPU-hours of the final runs, the lower one the 56 days. The selected stage has the same colour in both. At first this is pretraining, with 86% of the GPU-hours and 79% of the days. *Try:* select reinforcement learning, with 8% of the GPU-hours and 9% of the days, and then preference optimisation, whose GPU-hours are too few to be visible. *Simplified:* the stages are drawn one after another. The two days of preference optimisation are what remains of nine days of post-training (computed). GPU-hours come from the cost study and days from the report, and for reinforcement learning the two may describe different runs (§5). Stages 1, 2, and 9, for which no hours and days are published, and the later Olmo 3.1 are outside both bars.

The ten stages, their decisions, and the lectures

| Stage                       | Artefact handed on                           | Decision that shaped it                                 | Main lectures                                  |
|:----------------------------|:---------------------------------------------|:--------------------------------------------------------|:-----------------------------------------------|
| 1\. Plan                    | recipe, token budget, schedule               | developed on models of 7B parameters or fewer           | Lecture 3.0 §6, Lecture 3.6 §3, Lecture 5.6 §1 |
| 2\. Data                    | 950 files of tokens                          | code, mathematics, and papers read more than once       | Lecture 2.1 §1, Lecture 2.2 §4, Lecture 2.3 §2 |
| 3\. Pretraining             | checkpoint of step 656,000 (inferred, §3)    | schedule cut at 5.5 of 5.93 trillion tokens             | Lecture 4.1 §3, Lecture 5.2 §2, Lecture 9.1 §6 |
| 4\. Mid-training            | average of two runs                          | questions and answers in the data, without chat markers | Lecture 6.1 §1, Lecture 2.3 §5                 |
| 5\. Context extension       | average of three checkpoints, the base model | one third long documents                                | Lecture 6.1 §2, Lecture 4.2 §3                 |
| 6\. Supervised fine-tuning  | average of two runs                          | moved to the pretraining code                           | Lecture 6.0 §6                                 |
| 7\. Preference optimisation | one checkpoint                               | answers of a stronger and a weaker model                | Lecture 6.2 §1, Lecture 6.2 §3                 |
| 8\. Reinforcement learning  | checkpoint of step 750                       | 20 servers generate and 8 train                         | Lecture 6.3 §1, Lecture 6.5 §1                 |
| 9\. Evaluation and release  | weights, data, code, model cards             | separate suites for separate purposes                   | Lecture 8.3 §5, Lecture 9.3 §4, Lecture 9.4    |
| 10\. Olmo 3.1               | checkpoint of step 2,300                     | the last stage continued after the release              | Lecture 0.1 §1, Lecture 0.1 §3                 |

**To remember.** For each stage of a run, name the artefact that leaves it. A stage whose output cannot be named cannot be checked.

**To remember.** Find the largest stage first. For this model, an error of a tenth in the pretraining changes the total more than the whole of mid-training does.

### Three groups of files

**Written by the run.** A checkpoint and the configuration stored beside it come from the training job itself. In the main stage a checkpoint was kept every 1,000 steps, and 680 of them are listed, up to step 679,000 [Ai2, Olmo 3 32B checkpoint list, ¶12]. The job was not one uninterrupted program. Each start of the training program is a *launch*, and Lecture 9.1 §6 counts them from these files.

**Made for the release.** The published mixtures are reconstructions of the data sampled during the actual training runs [Olmo Team 2025 (Olmo 3), Section 3.4 Stage 1: Pretraining]. The published scripts show how each stage would be configured. For preference optimisation and reinforcement learning, the documentation says that running them is not a reproduction procedure [allenai/open-instruct: scripts/train/olmo3/README.md, Overview], because the scripts were published later.

**Written about the run.** Report, model card, and cost study differ in details. According to the model card, the base model is an average of four final checkpoints [allenai/Olmo-3-1125-32B, Model Details]. The report names three, at steps 10,000, 11,000, and 11,921 [Olmo Team 2025 (Olmo 3), Section 3.6 Stage 3: Long-context Extension, ‘Model souping’], and the list of checkpoints agrees with the report.

What can be read, repeated, or obtained identically

The table is our assessment from the public files. We did not run any of the scripts.

| Part              | Published                             | Needed to run it again                                                                                               | Needed in addition for identical weights                                                                                                     |
|:------------------|:--------------------------------------|:---------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------|
| Pretraining       | token files, script, configurations   | a cluster and another launch program                                                                                 | the files as read, the same code, GPUs, and libraries in each launch, and a fixed order of additions (see Lecture 1.4 §6 and Lecture 2.5 §3) |
| Mid-training      | two scripts, the weights of both runs | the same                                                                                                             | the configurations of the runs, not in the documents we read                                                                                 |
| Context extension | script and weights                    | a changed starting point: the script loads a pretraining checkpoint, and the averaged model stands only in a comment | the original configuration                                                                                                                   |
| SFT               | data, weights, script                 | the pretraining code                                                                                                 | the original configurations                                                                                                                  |
| DPO and RL        | data, weights, later scripts          | adaptation of the scripts                                                                                            | the original job files, and for RL the order in which answers arrived                                                                        |

The averages can be checked without any training, because the weights before and after averaging are public.

**To remember.** Ask of every released file whether the run wrote it or whether it was prepared afterwards. Only the first kind shows what happened.

**To remember.** When two texts disagree about a run, look for a file that the run wrote. In this case the list of checkpoints settles what report and model card state differently.

## 1. Three statements about one run

**In short.** At the published throughput, 5.5 trillion tokens take 31.7 days on 1,024 GPUs. The published calendar corresponds to 39.75 days on the same number. The stated rate therefore explains 80% of the calendar. We call this value the explained share. Such a difference is not an error in either number. It is also not the effective training time, which was about 90% in this run. A rate is usually measured while the job is training, and a calendar contains further hours and further work.

### The calculation

The report of Olmo 3 makes three statements about the pretraining of the 32B model. The run read 5.5 trillion tokens. It took about 9.5 days on 512 GPUs and a further 35 days on 1,024 GPUs [Olmo Team 2025 (Olmo 3), Section 2.4 Costs]. Each GPU processed 1,960 tokens per second [Olmo Team 2025 (Olmo 3), Section 3.2 Modeling and Architecture, ‘Training’].

We first use tokens and rate, and calculate the time. On 1,024 GPUs the run processes about 173 billion tokens a day. The 5.5 trillion tokens then take 31.7 days.

> **Calculation.** Tokens in one day: 1,024 GPUs × 1,960 tokens/s = 2.007 million tokens/s; × 86,400 s = 173.4 billion tokens a day

> **Calculation.** Days for the pretraining: 5.5 trillion ÷ 173.4 billion a day = 31.7 days

The calendar gives more. Its two periods contain 976,896 GPU-hours, as many as 1,024 GPUs provide in 39.75 days. About 8 days are missing from the first result. In GPU-hours, the tokens at the stated rate account for 80% of the calendar. This is the *explained share*: the time that follows from tokens and rate, divided by the calendar.

> **Calculation.** GPU-hours in the calendar: 512 GPUs × 9.5 days × 24 h = 116,736; 1,024 GPUs × 35 days × 24 h = 860,160; Sum: 976,896 GPU-hours, ÷ (1,024 × 24 h) = 39.75 days on 1,024 GPUs

> **Calculation.** Explained share with the tokens of the report: 5.5 trillion ÷ 1,960 tokens/s ÷ 3,600 s = 779,478 GPU-hours; ÷ 976,896 = 80%

The same comparison can be made in the other two directions. From tokens and calendar follows the average rate over all hours, 1,564 tokens per second and GPU. From rate and calendar follow the tokens that the run could have read without any pause, 6.89 trillion.

> **Calculation.** The average rate from tokens and calendar: 5.5 trillion ÷ (976,896 × 3,600 s) = 1,564 tokens/s per GPU

> **Calculation.** The tokens from rate and calendar: 976,896 GPU-hours × 3,600 s × 1,960 tokens/s = 6.89 trillion tokens

| Statement                     | Value in the report | Value from the other two | Kind                          |
|:------------------------------|--------------------:|-------------------------:|:------------------------------|
| Tokens                        |        5.5 trillion |            6.89 trillion | reported, then computed       |
| Tokens per second and GPU     |               1,960 |                    1,564 | reported, then computed       |
| Days, as if all on 1,024 GPUs |               39.75 |                     31.7 | computed from reported values |

The three rows show one discrepancy in three units and not three discrepancies. The ratio is the same in each, the explained share of 80%. It must be distinguished from the effective training time of Lecture 1.4 §3, the share of the time in which the job makes progress. The two would be equal if the job had trained at the stated rate throughout, all tokens had been counted, and all GPUs had been in use. In this run none of the three conditions holds exactly, and §3 obtains an effective training time of about 90% from the files. Multiplied by the utilisation, the effective training time gives the delivered share, with which Lecture 5.6 §1 plans a run.

**To remember.** Tokens ÷ (rate × GPUs) gives the time. Compare it with the calendar before you use any of the three numbers, and state the result as the explained share. Do not call it the effective training time unless the pauses were measured.

### What a difference can mean

An explained share below 100% has several possible causes, and the three numbers alone do not distinguish them.

- **The calendar contains pauses.** The report states that its durations “include all crash resumptions and other engineering concerns” [Olmo Team 2025 (Olmo 3), Section 2.4 Costs]. Such time belongs to the calendar and not to the rate.
- **The rate belongs to another moment.** The report’s table of throughputs reflects the end of each phase, because in some cases improvements were made during the runs [Olmo Team 2025 (Olmo 3), Table 34].
- **The tokens are counted to another point.** A run can continue beyond the checkpoint that is used later.
- **Not all GPUs worked.** The calendar states a number of GPUs for a period, but the job may have used fewer for some of it.

A share clearly above 100% would be a stronger sign. Pauses cannot explain it, because they only lower the share. Either the rate was measured at a slower moment than most of the run, or one of the numbers is wrong or belongs to another run.

For most published runs the search ends here. For this one it can continue, because the checkpoints carry the times at which they were written. §3 shows that all four causes contributed.

**To remember.** Treat a difference as a question about definitions: when was the rate measured, what does the calendar include, up to which step were the tokens counted, and how many GPUs were working?

## 2. The plan and the data

**In short.** Before the first step, the recipe was developed on models of 7 billion parameters or fewer, and 5.93 trillion tokens were prepared. Of the web documents collected, 3.8% remained after filtering and deduplication, and scarce kinds of text were repeated. The number of tokens can be confirmed from the sizes of the files. How long planning and data work took is not in the documents we read.

### The plan

*Decided.* The goal was a fully open reasoning model. The recipe “was developed on 7B or smaller and applied to 32B rapidly” [Olmo Team 2025 (Olmo 3), Section 2.4 Costs]. Lecture 3.0 §6 explains when small experiments predict a large run, and Lecture 3.6 §3 how settings are transferred between sizes. The model is a dense decoder with 64 layers. In three of four layers, attention is limited to the last 4,096 tokens [Olmo Team 2025 (Olmo 3), Section 3.2 Modeling and Architecture, ‘Architecture’], a decision that §6 follows through the later stages.

*Numbers.* The learning rate follows a cosine planned for 5.93 trillion tokens and cut at 5.5 [Olmo Team 2025 (Olmo 3), Table 35]. Lecture 3.6 §4 treats such schedules.

With the calculation of §1, a token budget becomes a duration before the run starts. At the stated rate on 1,024 GPUs, 5.93 trillion tokens require 34.2 days, and the part that was cut 2.5 days. A plan would have to allow for pauses as well. Lecture 5.6 §2 shows how.

> **Calculation.** The schedule as a duration: 5.93 trillion ÷ (1,960 × 1,024 × 86,400 s) = 34.2 days; The last 0.43 trillion: 2.5 days

*What it cost.* Neither the duration nor the number of people is in the documents we read. The cost study counts 2.79 million GPU-hours of development [Morrison et al. 2026, Table 5] under pretraining, for both model sizes of the family together. This is 2.7 times the final pretraining of the 32B model.

*Handed on:* a configuration, a schedule, and a token budget.

**To remember.** Convert a token budget into days as soon as it is proposed. The result shows whether the plan fits the machines, and later it is the value with which the real run is compared.

### The data

*Decided.* The web part began with 252.6 billion documents [Olmo Team 2025 (Olmo 3), Section 3.4 Stage 1: Pretraining, ‘Heuristic filtering’]. Rules and a language filter left 38.7 billion [Olmo Team 2025 (Olmo 3), A.2 Base Model Additional Data Details: Pretraining, ‘A.2.1 CommonCrawl’], and deduplication left 9.7 billion [Olmo Team 2025 (Olmo 3), Section 3.4 Stage 1: Pretraining, ‘Deduplication’], or 3.8%. Lecture 2.1 §4 describes such rules, and Lecture 2.2 §4 deduplication at this size. The mixture of the sources was chosen with models of 30 million parameters, trained on 3 billion tokens each [Olmo Team 2025 (Olmo 3), Section 3.4 Stage 1: Pretraining, ‘Constrained data mixing’] (see Lecture 2.3 §3).

> **Calculation.** Web documents kept: 9.7 ÷ 252.6 billion = 3.8%

*Numbers.* The mixture repeats the scarce sources and reads the common ones only in part.

> **Calculation.** Mean number of passes: Web pages: 4.51 ÷ 8.14 trillion = 0.55; Mathematical pages: 152 ÷ 34.1 billion = 4.46; All: 5.93 ÷ 9.31 trillion = 0.64

| Source                              |     Available | In the mixture | Mean number of passes |
|:------------------------------------|--------------:|---------------:|----------------------:|
| Kind                                |      reported |       reported |              computed |
| Web pages                           | 8.14 trillion |  4.51 trillion |                  0.55 |
| Scientific documents from PDF files |   972 billion |    805 billion |                  0.83 |
| Code                                |   137 billion |    409 billion |                  2.99 |
| Mathematical web pages              |  34.1 billion |    152 billion |                  4.46 |
| Papers with LaTeX                   |  21.4 billion |   50.8 billion |                  2.37 |
| Encyclopaedia                       |  3.69 billion |   2.51 billion |                  0.68 |
| All                                 | 9.31 trillion |  5.93 trillion |                  0.64 |

The two reported columns are from the report’s table [Olmo Team 2025 (Olmo 3), Table 4]. Lecture 2.3 §2 discusses how often data can be repeated usefully.

The number of tokens can be confirmed independently of the report. The public list names 950 files of token numbers (allenai/Olmo-core: src/olmo_core/data/mixes/OLMo-mix-0925-of), and the files occupied 23.7 terabytes when we read their sizes. At 4 bytes for each token this is 5.93 trillion tokens, the budget of the plan.

> **Calculation.** Tokens from the size of the files: 23.7 terabytes ÷ 4 bytes = 5.93 trillion tokens

*What went wrong.* The scientific documents were completed substantially later than the other sources [Olmo Team 2025 (Olmo 3), Section 3.4 Stage 1: Pretraining, ‘Constrained data mixing’]. A mixture found with all sources would have had to be searched again. The team kept the earlier result and searched only the share of the new part [Olmo Team 2025 (Olmo 3), Section 3.4 Stage 1: Pretraining, ‘Constrained data mixing’].

*What it cost.* One step has a price. Rules and language filter took 1,030 hours of a large cloud server, about 11,300 dollars [Olmo Team 2025 (Olmo 3), A.2 Base Model Additional Data Details: Pretraining, ‘A.2.1 CommonCrawl’]. The remaining costs and the calendar are not in the documents we read.

*Handed on:* 950 files of tokens in a fixed mixture.

What a model that reads images would add

Olmo 3 reads only text. Many large models of 2026 also read images, and three parts of the record would then be longer. The plan would state whether an image encoder is trained, taken over, or omitted. The data would contain images with their own filters and deduplication. The account of §7 would list the visual tokens and the work of the encoder separately. The questions about each stage would remain the same. Lecture 3.5 §3 calculates these costs.

**To remember.** For a model with image input, ask for the visual tokens separately. A total that contains both kinds cannot be compared with a run on text.

**To remember.** Count tokens from the bytes of the token files whenever they are available. This count does not depend on the text of a report, and it needs only a list of file sizes.

## 3. Pretraining

**In short.** The pretraining ran for 44.5 days and was started at least 39 times, on 256, 512, or 1,024 GPUs. The times of the checkpoints show that the GPUs worked close to the published rate while the job was training, and that about a tenth of the time passed between launches. The calendar also covers 23,000 steps after the checkpoint from which the released model probably descends. Together with a slightly slower pace and with GPUs that were not in use, these parts explain the difference found in §1, by our own division of the calendar.

### What was decided

*Decided.* The weights and the state of the optimiser were divided among 64 GPUs, and on 1,024 GPUs 16 such groups each held a full copy [Olmo Team 2025 (Olmo 3), Table 34] (see Lecture 4.1 §3). Neither tensor nor pipeline parallelism was used. With 387 GB in all, the state takes about 6 GB on each GPU. One step reads 8,388,608 tokens, which is 1,024 sequences [Olmo Team 2025 (Olmo 3), Table 35], or one for each GPU.

*Judging the run on the way.* A model in the middle of a run is difficult to evaluate, because its learning rate is still high. Lowering the rate on a copy was prohibitively expensive at this size, so the team averaged the weights of four checkpoints [Olmo Team 2025 (Olmo 3), Section 3.4 Stage 1: Pretraining, ‘Evaluation during pretraining’] instead. Lecture 9.3 §6 describes how such evaluations are scheduled.

**To remember.** Before a long run starts, decide how its quality will be judged halfway. The method costs GPU-hours and has to be in the plan.

### The run as its checkpoints show it

Each checkpoint states the step it belongs to and, in the times of its files, when it was written. Two checkpoints of one launch therefore give a rate, and the interval between two launches gives the time that was lost. We read these values for the first and last checkpoint of every launch.

The longest launch wrote checkpoints from step 136,000 to step 332,000 between 5 and 14 October 2025. This gives 1,903 tokens per second and GPU, 97% of the published rate, although evaluations and the writing of checkpoints are included. The other launches with at least two listed checkpoints lie between 92% and 101%.

> **Calculation.** Speed of the longest launch: From step 136,000 to step 332,000: 196,000 × 8,388,608 = 1.644 trillion tokens; In 843,548 s on 1,024 GPUs: 1,903 tokens/s per GPU

| Quantity                              |                          Value | Kind                                     |
|:--------------------------------------|-------------------------------:|:-----------------------------------------|
| Launches                              |                    at least 39 | computed (our count, see Lecture 9.1 §6) |
| First launch                          |              22 September 2025 | computed (time in the file)              |
| Change from 512 to 1,024 GPUs         |                 after 9.6 days | computed                                 |
| Later period on 256 and 512 GPUs      | 2.8 days at the end of October | computed                                 |
| Checkpoint of step 656,000            |    4 November, after 43.3 days | computed (time of the file)              |
| Last listed checkpoint, step 679,000  |    5 November, after 44.5 days | computed (time of the file)              |
| Duration in the report                |           9.5 + 35 = 44.5 days | reported (sum computed)                  |
| Rate on 512 GPUs, between checkpoints |         1,953 tokens/s per GPU | computed                                 |
| Rate on 1,024 GPUs, until 23 October  |         1,903 tokens/s per GPU | computed                                 |
| Rate on 1,024 GPUs, afterwards        |         1,818 tokens/s per GPU | computed                                 |

The duration of the report and the times of the files agree. Between launches, 4.6 days passed without progress, a tenth of the whole time. If evaluations and the writing of checkpoints within a launch are counted as training, the effective training time was thus about 90% of the calendar. Half of the 38 intervals were shorter than about 2.1 hours, and one of 22 hours accounts for a fifth of the sum. The lower rate after 23 October is visible in the files, but its cause is not. It does not fit the note in the report that the published rates describe the end of each phase, in some cases after improvements (§1). The 1,960 tokens per second probably describe training without evaluations and checkpoints (our reading).

> **Calculation.** Time without progress: 38 intervals, sum 111 hours = 4.6 days; ÷ 44.5 days = 10%; Median 2.1 hours, mean 2.9, longest 22.2

*What went wrong.* The report does not count the interruptions. The public history of the training code documents one recurring problem. A [note of 21 October 2025](https://github.com/allenai/OLMo-core/commit/b0816ea6b6d1b3bdffa65518ee07ef42d0b86fb3) describes consistent failures while checkpoints were written, often at a point where all processes wait for one another. It does not say which run or launches were affected. Lecture 5.2 §1 describes the writing of a checkpoint, and Lecture 1.5 §6 how processes come to wait for one another without end.

Orderly stops and possible faults

The files do not state why a launch ended, but they contain an indication. The training code writes a last checkpoint when training ends [OLMo-core, checkpointer callback, ¶54], and by our reading of the code an error leaves the program before this point. In ten of the 38 intervals, the earlier launch ended with a checkpoint outside the regular series of 1,000 steps. We read these as orderly stops. All six changes in the number of GPUs are among them.

In the other 28 cases, a deliberate stop and a fault look the same. Up to 1,000 steps may have been repeated each time, which takes 72 to 75 minutes on 1,024 GPUs. A new launch was training again after about 11 minutes (median).

**To remember.** Let a program write the reason for its end into the run record. Afterwards the reason can only be guessed from side effects.

**To remember.** If a project publishes checkpoints with their times, calculate the rate within launches and the time between them. These two values divide a slow run into slow training and lost time, which need different remedies.

### Where the time went

The report assigns its 44.5 days to 5.5 trillion tokens. By the times of the files, these days end with step 679,000, which is 5.70 trillion tokens. With this count, the explained share is 83% and not 80%, and the delivered share of Lecture 5.6 §1 is 0.31 in place of 0.30. The launches explain the remaining 17%, where we *assume* that each kept its GPUs until the next one started.

> **Calculation.** Two steps in tokens: 656,000 × 8,388,608 = 5.503 trillion; 679,000 × 8,388,608 = 5.696 trillion; Difference: 23,000 steps, 193 billion tokens, 3.4% of all steps; Delivered share: 6 × 32 billion × 5.696 trillion ÷ (976,896 × 3,600 s × 989 TFLOP/s) = 0.31

> **Calculation.** Division of the calendar: At the stated rate: 5.696 trillion ÷ 1,960 ÷ 3,600 = 807,237; Slower pace: 838,156 − 807,237 = 30,919; Between launches: 937,554 requested − 838,156 = 99,398; Not requested: 976,896 − 937,554 = 39,342

| Part of the 976,896 GPU-hours                                | GPU-hours | Share | Kind                                                                       |
|:-------------------------------------------------------------|----------:|------:|:---------------------------------------------------------------------------|
| 5.70 trillion tokens at the stated rate                      |   807,237 | 82.6% | computed                                                                   |
| Slower pace while training, with evaluations and checkpoints |    30,919 |  3.2% | computed                                                                   |
| Between launches: repeated steps, repair, waiting, loading   |    99,398 | 10.2% | computed, *assumed* that a launch kept its GPUs until the next one started |
| GPUs that the launches did not request                       |    39,342 |  4.0% | computed                                                                   |

The four causes named in §1 are all present: pauses, a rate that was not constant, tokens counted to an earlier step, and fewer GPUs than the periods state. The largest is the time between launches. If the GPUs were released earlier than assumed, a part of its 10.2% would belong to the last row, and the sum of the two, 14.2%, would not change. Lecture 5.3 §6 explains which stage of a restart to improve first.

**To remember.** When a run is slower than its rate suggests, separate four parts: slower training, time between launches, GPUs that were not used, and tokens that were not counted.

### The checkpoint that went on

*Handed on:* the checkpoint of step 656,000, with 64.5 GB of weights and the state of the optimiser. According to the checkpoint list, the main run continued to step 679,000 [Ai2, Olmo 3 32B checkpoint list, ¶12], whereas the published scripts for mid-training load step 656,000, the first listed checkpoint after 5.5 trillion tokens (our reading of the scripts). The report also states 5.5 trillion tokens for this stage. We conclude that the released model does not descend from the last 23,000 steps, which took 29 hours and about 29,700 GPU-hours. One observation speaks against this conclusion: the checkpoint list counts the tokens of the later stages from step 679,000 on [Ai2, Olmo 3 32B checkpoint list, ¶12]. The reason for the further steps is not in the documents we read.

> **Calculation.** The steps after the checkpoint that went on: 4 November 13:11 to 5 November 18:10: 29 hours; × 1,024 GPUs = about 29,700 GPU-hours

The question matters for everyone who uses the checkpoints. If our conclusion is right, a reader who takes the last checkpoint of the main stage as the parent of the base model studies a sibling of its parent. Lecture 9.1 §3 explains how a record of parents prevents this error.

**To remember.** Identify a parent checkpoint by its step and its file, not by the words “the end of pretraining”.

## 4. Mid-training and context extension

**In short.** Two short stages complete the base model. Mid-training reads 100 billion tokens of selected data in each of two parallel runs, whose weights are averaged. The context extension reads a further 100 billion tokens in sequences eight times as long. Together they take two and a half days. Scores in mathematics rise by about 21 points in the first stage and fall by 8 in the second.

### Mid-training

*Decided.* The mixture was developed on earlier checkpoints while the pretraining was running, with five major rounds of integration tests [Olmo Team 2025 (Olmo 3), Section 3.5 Stage 2: Midtraining, ‘Integration tests’]. Lecture 6.1 §1 describes how the data for this stage are chosen.

*Numbers.* The stage consisted of two parallel runs on 512 GPUs, with 100 billion tokens each [Olmo Team 2025 (Olmo 3), Section 2.4 Costs], at 2,000 tokens per second and GPU [Olmo Team 2025 (Olmo 3), Table 34]. The calculation of §1 gives 27.1 hours for each run. The report states about 1.5 days, including averaging and evaluation. The remaining nine hours are the price of the decision which weights go on.

> **Calculation.** Mid-training at the stated rate: 100 billion ÷ (2,000 tokens/s × 512 GPUs) = 27.1 hours; Two runs: 2 × 512 × 27.1 h = 27,778 GPU-hours

*What went wrong.* In trials with data that contained the special markers of a chat, the models wrote these markers in their answers [Olmo Team 2025 (Olmo 3), Section 3.5 Stage 2: Midtraining, ‘Leave special tokens for SFT stage’], and scores collapsed. The team removed them and used simple line breaks [Olmo Team 2025 (Olmo 3), Section 3.5 Stage 2: Midtraining, ‘Leave special tokens for SFT stage’] (see Lecture 6.1 §1).

*Handed on:* the average of the two final checkpoints. In the group of mathematics tests it scores 69.7, against 66.8 [Olmo Team 2025 (Olmo 3), Table 13] and 65.4 [Olmo Team 2025 (Olmo 3), Table 13] for the two runs alone. These values from the table of the report give gains of 2.9 and 4.3 points, whereas its text states 2.9 and 1.6 [Olmo Team 2025 (Olmo 3), Section 3.5 Stage 2: Midtraining, ‘Model souping can improve midtraining performance’]. The second run cost 14,509 GPU-hours, 1.2% of the final runs.

**To remember.** In a short stage, add the time for evaluation and for the decision to the training time. Here they add a third.

### Context extension

*Decided.* The averaged model was trained on a mixture with 34% long documents [Olmo Team 2025 (Olmo 3), Section 3.6 Stage 3: Long-context Extension, ‘Olmo 3 long-context recipe’], in sequences of 65,536 tokens. Eight GPUs shared each sequence (see Lecture 4.2 §3). The positions were rescaled for the longer context (see Lecture 3.1 §4), but only in a quarter of the layers, for a reason that §6 explains.

*Numbers.* One run on 1,024 GPUs read 100 billion tokens at 1,300 tokens per second and GPU [Olmo Team 2025 (Olmo 3), Table 34]. This gives 20.9 hours, in agreement with the report’s approximately one additional day [Olmo Team 2025 (Olmo 3), Section 2.4 Costs]. A token took 54% longer than in the stage before. The longer attention explains only 5 to 27% more operations. The upper value counts all scores of a sequence, and the lower one only those that are used, since a token attends only within its own document [Olmo Team 2025 (Olmo 3), Section 3.6 Stage 3: Long-context Extension, ‘Intra-document masking’] and most tokens came from short documents. The rest may come from the exchange among the eight GPUs, but the report gives no cause.

> **Calculation.** Context extension at the stated rate: 100 billion ÷ (1,300 tokens/s × 1,024 GPUs) = 20.9 hours; Time per token: 2,000 ÷ 1,300 = 1.54 times as long

> **Calculation.** Operations per token in longer sequences: All scores of a sequence: 16 layers with full attention, 8,192 → 65,536 positions, 12 operations × width 5,120 for each: + 27%; Only scores that are used, in a document of 65,536 tokens: 16 layers, 4,096 → 32,768 on average, and 48 layers, 3,072 → 3,968: + 15%; 34% of the tokens in such documents, the rest as in the pretraining: 0.34 × 15% = + 5%

*What went wrong.* The cost study labels this run with 50 billion tokens [Morrison et al. 2026, Table 4]. Report, script, and checkpoint list all state 100 billion. The calculation supports them: with 50 billion tokens in these hours, the run would have reached less than half of its stated rate.

*Handed on:* the average of the last three checkpoints, released as the base model.

**To remember.** When two sources disagree about the tokens, calculate the rate that each of them implies. The implausible rate identifies the wrong number.

### What the two stages changed

| Checkpoint                   | Mathematics |     Code | Science questions | General knowledge (MMLU) |
|:-----------------------------|------------:|---------:|------------------:|-------------------------:|
| Kind                         |    reported | reported |          reported |                 reported |
| After pretraining            |        48.4 |     29.8 |              72.3 |                     71.7 |
| After mid-training, averaged |        69.7 |     39.7 |              75.6 |                     76.9 |
| After context extension      |        61.4 |     39.7 |              74.3 |                     76.2 |

The first three columns are averages over groups of tests. The rows are from [Olmo Team 2025 (Olmo 3), Table 13] the report’s [Olmo Team 2025 (Olmo 3), Table 13] table [Olmo Team 2025 (Olmo 3), Table 13]. Mid-training adds 21 points in mathematics, although each run read only 1.8% as many tokens as the pretraining. The extension costs 8.3 points in mathematics and changes the other columns by at most 1.3 points. The model that enters post-training is therefore not the best one in any column but code, where it equals the earlier one. It was needed because it can use long documents, an ability that these four columns do not measure.

How many tokens has the base model seen?

Five counts can be found or calculated, and they answer different questions. The first two assume the descent from step 656,000, which §3 infers.

> **Calculation.** Three counts of tokens: One line of parents: 5.503 + 0.1 + 0.1 = 5.70 trillion; Both mid-training runs: 5.80 trillion; All tokens processed: 5.696 + 0.3 = 6.00 trillion

| Count                                                  |        Tokens | Kind     | What it contains                                                                     |
|:-------------------------------------------------------|--------------:|:---------|:-------------------------------------------------------------------------------------|
| One line of parents                                    | 5.70 trillion | computed | pretraining to step 656,000 and one run of each later stage                          |
| All weights averaged into the model                    | 5.80 trillion | computed | the same with both runs of mid-training                                              |
| Checkpoint list [Ai2, Olmo 3 32B checkpoint list, ¶13] | 5.98 trillion | reported | counts from step 679,000, whereas the published scripts start from step 656,000 (§3) |
| All tokens processed                                   | 6.00 trillion | computed | the whole main run and all three later runs                                          |
| Table of scores in the report                          |  6.2 trillion | reported | fits the planned 5.93 trillion and not the 5.5 that were read (our reading)          |

If the model descends from step 656,000, as we infer, use 5.80 trillion for questions about the data that influenced it. If it descends from step 679,000, the 5.98 trillion of the checkpoint list apply. Use 6.00 trillion for questions about the computing (Ai2, Olmo 3 32B checkpoint list) (Olmo Team 2025 (Olmo 3)).

**To remember.** A count of tokens needs a second statement: along which line of parents it was made.

**To remember.** Compare the scores before and after every stage, including those that were not its aim. A stage can remove part of what the previous one gained.

## 5. Post-training, evaluation, and release

**In short.** In about nine days, three methods turned the base model into a reasoning model. Fine-tuning still follows the calculation of §1. In reinforcement learning, steps and the seconds for each step take the place of tokens and rate, because the time is determined by the generation of long answers. Here the published numbers do not fit together: the cost study reports 3.6 times the GPU-hours of one run of five days. After the release, the last stage was continued for 21 days.

### Fine-tuning and preference optimisation

*Decided.* For supervised fine-tuning (SFT), the team moved from its post-training code to its pretraining code and reports eight times the throughput [Olmo Team 2025 (Olmo 3), Section 4.2 Supervised Finetuning with Dolci Think SFT, ‘4.2.2 Training’]. Lecture 6.0 §6 describes such a job.

*Numbers.* Four learning rates were tried in parallel, each on 256 GPUs for 36 hours, followed by about 12 hours of evaluation and averaging [Olmo Team 2025 (Olmo 3), Section 2.4 Costs]. One run contains 9,216 GPU-hours. The cost study reports 9,015 and 9,055 [Morrison et al. 2026, Table 4] for the two runs that were averaged. The two sources agree within 2%.

> **Calculation.** GPU-hours of fine-tuning: One run: 256 GPUs × 36 h = 9,216; All four: 4 × 9,216 = 36,864

*Handed on:* a weighted average of two of the four runs [Olmo Team 2025 (Olmo 3), Section 4.2 Supervised Finetuning with Dolci Think SFT, ‘4.2.2 Training’].

Preference optimisation with DPO followed (see Lecture 6.2 §3). *What went wrong:* a sweep that needed about 18 hours extended over multiple days because the cluster was unstable [Olmo Team 2025 (Olmo 3), Section 2.4 Costs]. The final run took only 661 GPU-hours [Morrison et al. 2026, Table 4], or 5 to 10 hours on the 64 to 128 GPUs [Olmo 3 report, edition on Ai2’s site, t49] of the report. *Handed on:* one checkpoint.

> **Calculation.** Length of the final run: 661 GPU-hours ÷ 128 GPUs = 5 hours, ÷ 64 GPUs = 10 hours

Two sources, two sets of settings for fine-tuning

The report’s table of settings gives 45.2 billion tokens [Olmo 3 report, edition on Ai2’s site, t48] and averages the runs with learning rates of $10^{-4}$ and $5\times10^{-5}$ [Olmo 3 report, edition on Ai2’s site, t48]. The cost study gives about 22.1 billion tokens, and learning rates of $5\times10^{-5}$ and $8\times10^{-5}$ (Morrison et al. 2026). The tokens probably differ because the study counts one of two epochs (our reading). For the 7B model, twice the study’s 22.7 billion [Morrison et al. 2026, Table 4] equals the report’s 45.4 billion. Which second learning rate is right remains open.

**To remember.** If two counts of tokens differ by a factor of two, ask first whether one of them counts a single epoch.

**To remember.** In a sweep, distinguish the runs that were used from the runs that were made. Here all four together held 36,864 GPU-hours, twice what the cost study counts as final.

### Reinforcement learning

*Decided.* Twenty servers generated answers and eight trained [Olmo Team 2025 (Olmo 3), Section 4.4 Reinforcement Learning with OlmoRL : The Cherry on Top, ‘4.4.3 OlmoRL Infrast…], or 160 and 64 GPUs. Generation and training ran at the same time (see Lecture 6.5 §1 and §2).

*Numbers.* The rate of the training GPUs says little about the duration of this stage, because they waited for data during 75% of the time [Olmo Team 2025 (Olmo 3), Section 4.4 Reinforcement Learning with OlmoRL : The Cherry on Top, ‘4.4.3 OlmoRL Infrast…]. A step can be completed only when enough answers have been written, and these contained more than 10,000 tokens on average [Olmo Team 2025 (Olmo 3), Section 4.4 Reinforcement Learning with OlmoRL : The Cherry on Top, ‘4.4.3 OlmoRL Infrast…]. The three statements therefore become steps, seconds for each step, and calendar.

The model was released after 750 steps [Olmo 3 report, edition on Ai2’s site, t50]. For one of the main runs, the report gives an average of 1,000 seconds for each step [Olmo Team 2025 (Olmo 3), Section 4.4 Reinforcement Learning with OlmoRL : The Cherry on Top, ‘Fully asynchronous t…]. This gives 8.7 days, whereas the calendar states approximately 5 days, with at least a day lost to instability [Olmo Team 2025 (Olmo 3), Section 2.4 Costs]. The report calls this run broadly representative [Olmo Team 2025 (Olmo 3), Section 4.4 Reinforcement Learning with OlmoRL : The Cherry on Top, ‘Fully asynchronous t…] of all its runs, so an exceptional run does not explain the difference. If the later continuation to step 2,300 is included, the average over the calendar is close to 1,000 seconds. However, neither part has this value by itself. The first has 576 seconds, or at most 461 without the lost day, and the later one 1,171. Which run the 1,000 seconds describe is not in the documents we read.

> **Calculation.** Days from steps: 750 steps × 1,000 s ÷ 86,400 s = 8.7 days; Backwards: 5 days ÷ 750 steps = 576 s per step; Without the lost day: 4 days ÷ 750 steps = 461 s per step at most

> **Calculation.** The first and the later part together: (5 + 21) days × 86,400 s ÷ 2,300 steps = 977 s per step; The later part alone: 21 days × 86,400 s ÷ 1,550 steps = 1,171 s per step

The GPU-hours show a larger difference. One run on 224 GPUs for five days contains 26,880, but the cost study counts 27,400 for training and 68,500 for generation [Morrison et al. 2026, Table 4], together 3.6 times as many. No source states which runs were counted. The box compares the possible explanations.

> **Calculation.** GPU-hours of reinforcement learning: One run: 28 servers × 8 GPUs × 5 days × 24 h = 26,880; Cost study: 27,400 + 68,500 = 95,900, ÷ 26,880 = 3.6; On 160 generating GPUs: 68,500 ÷ 160 ÷ 24 = 17.8 days

*Handed on:* the checkpoint of step 750, released as Olmo 3 Think 32B.

Which runs can the 95,900 GPU-hours contain?

The ratio of 68,500 to 27,400 is that of 20 to 8 servers, so the study probably counts reserved GPUs. On these servers the hours correspond to 17.8 days.

- *Several runs of the first release.* The report writes of final runs in the plural. The study also describes a gain in following instructions of 8 to 13 points [Morrison et al. 2026, Section 4.2 The cost of thinking]. At 32B this fits the first release, with 8.4 and 13.2 points, and not Olmo 3.1, with 13.2 and 33.7. The gain in reasoning in the same sentence of the study, 5 to 6 points on two tests, does not decide between them: at 32B it was 5.4 and 1.5 points in the first release, and 8.2 and 5.6 in Olmo 3.1. The hours lie between those of three and four runs of five days (see Lecture 0.1 §4).
- *The later run for Olmo 3.1.* It held 112,896 GPU-hours, more than the study reports. It fits only if some of its hours were not counted.

Neither explanation is confirmed. If the second were correct, the reinforcement learning of the first release would be missing from the account of §7.

**To remember.** A number without a statement of the runs it contains can be used as an upper or lower bound at most, and not for a price per run.

**To remember.** In reinforcement learning, ask for the steps, the seconds for each step, and the length of the answers. Tokens per second of the training GPUs do not determine the duration.

### Evaluation, release, and Olmo 3.1

*Decided.* The report uses separate collections of tests for early experiments, for the base model, and for the chat models. It keeps four benchmarks aside, so that the choice is not adapted to them [Olmo Team 2025 (Olmo 3), Section 3.3 Experimental Design and Evaluation, ‘3.3.4 OlmoBaseEval’] (see Lecture 8.3 §5). *Numbers.* While the recipe was developed at 7B, evaluation took 10 to 20% of the compute budget [Olmo Team 2025 (Olmo 3), Section 4.1 Main Results for Olmo 3 Think, ‘4.1.1 Evaluation Details’]. The value for 32B is not in the documents we read. *Handed on:* weights, intermediate checkpoints, data, code, and model cards (see Lecture 9.4).

After the release, the team continued its best run for another 21 days on 224 GPUs [Olmo Team 2025 (Olmo 3), Section 2.4 Costs] to step 2,300, where it stopped for lack of compute [Olmo Team 2025 (Olmo 3), Section 4.1 Main Results for Olmo 3 Think, ‘4.1.2 Main Results’], although the scores had not yet fully saturated [Olmo Team 2025 (Olmo 3), Section 4.1 Main Results for Olmo 3 Think, ‘4.1.2 Main Results’]. This took 112,896 GPU-hours.

> **Calculation.** GPU-hours of the later run: 224 GPUs × 21 days × 24 h = 112,896

| Test                                | After SFT | After DPO | Olmo 3 Think, step 750 | Olmo 3.1 Think, step 2,300 |
|:------------------------------------|----------:|----------:|-----------------------:|---------------------------:|
| Kind                                |  reported |  reported |               reported |                   reported |
| AIME 2025 (mathematics)             |      66.2 |      70.7 |                   72.5 |                       78.1 |
| IFBench (instructions)              |      37.0 |      34.4 |                   47.6 |                       68.1 |
| Safety                              |      64.8 |      65.3 |                   68.8 |                       83.6 |
| GPQA (science questions)            |      55.7 |      57.6 |                   58.1 |                       56.7 |
| AlpacaEval (preferences of a judge) |      69.1 |      78.6 |                   74.2 |                       69.1 |

These are five of the 17 rows of the report, chosen by us to show gains and losses, among them IFBench [Olmo 3 report, edition on Ai2’s site, t15] and AlpacaEval [Olmo 3 report, edition on Ai2’s site, t15]. From step 750 to 2,300, 12 of the 17 rows rise and five fall. Lecture 8.1 §2 explains which differences exceed chance.

**To remember.** A release is a point on a curve that may still be rising. Record the reason for stopping, because a limit of compute and a limit of the method lead to different next steps.

## 6. One decision through the later stages

**In short.** Attention in three of four layers was limited to the last 4,096 tokens, in order to make training and serving cheaper. The decision has this effect. It also creates an exception that every later program has to reproduce: the rescaling of positions applies only to the remaining layers. The checkpoint stores the weights but does not enforce the exception, and one public fine-tuning program treated all layers alike.

### The decision and its consequences

*Plan.* The report gives two reasons for the windows: scalable pretraining at longer sequence lengths, and manageable inference costs [Olmo Team 2025 (Olmo 3), Section 3.2 Modeling and Architecture, ‘Architecture’]. Lecture 3.2 §3 explains the mechanism.

*Pretraining.* With sequences of 8,192 tokens, a window of 4,096 changes little, because on average only 1,024 earlier tokens lie outside it. The decision has its main effect later.

*Context extension.* The sequences become eight times as long. The windowed layers read no further back than before, so nearly all of the additional cost falls on the other 16 of the 64 layers. For the same reason, only these 16 encounter positions that did not occur in pretraining. The team therefore rescaled the positions in the layers with full attention and left the others unchanged [Olmo Team 2025 (Olmo 3), Section 3.6 Stage 3: Long-context Extension, ‘Olmo 3 long-context recipe’]. From this stage on, the model has two rules for positions.

*Serving.* For one sequence of 65,536 tokens, the cache holds 30% of the entries that it would hold with full attention in every layer. This is the intended saving.

> **Calculation.** Cache for one sequence of 65,536 tokens: 16 layers × 65,536 + 48 layers × 4,096 = 1,245,184 entries; 64 layers × 65,536 = 4,194,304 entries; 1,245,184 ÷ 4,194,304 = 30%

*Fine-tuning.* In October 2026 a user reported a difference between two programs. The project’s post-training code, with the library version that it prescribes, rescales the positions in every layer [OLMo 3 SFT under transformers 5.4.0 applies YaRN to sliding-, Summary]. The pretraining code and two serving programs rescale them in the full-attention layers only [OLMo 3 SFT under transformers 5.4.0 applies YaRN to sliding-, Summary]. A model fine-tuned with the first program is thus served with other positions than it was trained with. The supervised fine-tuning of the released 32B model used the pretraining code, which by this account applies the exception correctly. Its preference optimisation and reinforcement learning used the post-training code [allenai/open-instruct: scripts/train/olmo3/README.md, Overview]. Which rule the library applied in 2025 is not in the documents we read.

The report of the user was open and without an answer when we read it on 23 December 2026, and it states that the effect on quality had not been measured yet [OLMo 3 SFT under transformers 5.4.0 applies YaRN to sliding-, Summary]. We therefore do not know whether the difference matters. For the method it is instructive, because no program stops and no score is obviously wrong. Lecture 6.6 §3 describes how a disagreement between two programs is traced to its cause, and Lecture 9.2 §3 explains why a model often has two definitions.

A test would detect the difference. If the producer passes on a short and a long input together with the expected output probabilities, every receiving program can be compared with them. In this case the short input would probably suffice, because by the user’s calculation the rescaling also enlarges the attention scores in the windowed layers [OLMo 3 SFT under transformers 5.4.0 applies YaRN to sliding-, Repro (CPU, transformers 5.4.0, torch 2.10.0)], whatever the position. The long input tests the windows. Such a test is the fourth item of the handoff in Lecture 9.8 §4, a test in the receiver’s environment.

**To remember.** An exception inside a model must be passed on with a test. The weights load without a message in a program that does not know the exception.

Five further decisions with later consequences

| Earlier decision                                                                                                                                                                                        | Later consequence                                                                                                                                                                                                                                                                          | Kind                                           |
|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------|
| Recipe developed at 7B                                                                                                                                                                                  | the reinforcement learning of the 32B model selected its prompts during the training, but started from those filtered for the 7B model, for lack of compute and time [Olmo Team 2025 (Olmo 3), Section 4.4 Reinforcement Learning with OlmoRL : The Cherry on Top, ‘Step 2: offline diff…] | reported                                       |
| Mid-training developed while pretraining ran                                                                                                                                                            | mixtures were compared on earlier checkpoints and not on the one to which they were applied                                                                                                                                                                                                | reported                                       |
| Chat markers removed from mid-training                                                                                                                                                                  | reinforcement learning directly on the mid-trained model works much better with simple prompts [Olmo Team 2025 (Olmo 3), Section 6.1 Reinforcement Learning From Base with Dolci RL-Zero, ‘Prompt and eval templat…]                                                                       | reported                                       |
| Long documents only in a last, short stage                                                                                                                                                              | the base model loses 8.3 points in mathematics                                                                                                                                                                                                                                             | computed from reported scores                  |
| Trainer for reinforcement learning laid out to fit into memory, and not for speed [Olmo Team 2025 (Olmo 3), Section 4.4 Reinforcement Learning with OlmoRL : The Cherry on Top, ‘4.4.3 OlmoRL Infrast…] | no effect while generation is slower, but the next limit if generation becomes faster                                                                                                                                                                                                      | first half reported, second half our inference |

All quotations are from the report (Olmo Team 2025 (Olmo 3)). Several of the decisions reuse something that was made for the smaller model. This saves time, and it means that the reused part was not chosen for the model in which it is used.

**To remember.** When a part is reused from a smaller model, note it as an untested assumption of the larger one.

## 7. All stages in one account

**In short.** Two records state the GPU-hours of this model: the calendar of the report, multiplied by the GPUs, and the cost study. For pretraining, mid-training, context extension, and fine-tuning they agree within about a fifth, and the published rates explain most of the time. For pretraining, the study is 7.5% above the calendar and 12% above the GPU-hours that the launches requested. For reinforcement learning they differ by a factor of 3.6. If all hours that the study lists for reinforcement learning belong to this model, pretraining accounts for 86% of the final runs behind it, and these runs for 15% of the H100 hours of the whole model family.

### The two records side by side

| Stage                      | Tokens, and rate per GPU       | Hours at this rate |        Hours by the calendar | Hours in the cost study |
|:---------------------------|:-------------------------------|-------------------:|-----------------------------:|------------------------:|
| Kind                       | reported, except 5.70 trillion |           computed |                     computed | reported, sums computed |
| Pretraining, all steps     | 5.70 trillion at 1,960         |            807,237 |                      976,896 |               1,050,287 |
| Mid-training, both runs    | 200 billion at 2,000           |             27,778 |                       36,864 |                  29,058 |
| Context extension          | 100 billion at 1,300           |             21,368 |                       24,576 |                  23,497 |
| SFT, the two averaged runs | no rate stated                 |                  – |                       18,432 |                  18,070 |
| DPO, final run             | no rate stated                 |                  – | not in the documents we read |                     661 |
| RL, to step 750            | no tokens for one run stated   |                  – |                       26,880 |                  95,900 |

Figure 2 shows the same comparison relative to the calendar.

**Figure 2.** The two records of one model agree for four stages and disagree for the fifth. The dashed line is the calendar, multiplied by the GPUs, and is set to 100% for each stage. The upper bar shows the hours at the published rate, where one is stated, and thus the explained share of §1 (83% for the pretraining, with all 5.70 trillion tokens), and the lower bar the hours of the cost study. For four stages the study lies between 79 and 108% of the calendar. For reinforcement learning it lies at 357%. *Simplified:* the periods of the report are rounded, and those of mid-training and context extension include averaging and evaluation. Preference optimisation is missing, because its GPU-hours by the calendar are not in the documents we read. All bars are computed.

In mid-training and context extension the study lies between the pure training time and the calendar, as expected if it counts the runs without all of the evaluation. In pretraining it lies 7.5% above the calendar. The 23,000 further steps of §3 do not explain this, because the calendar already contains them. Compared with the 937,554 GPU-hours that the launches requested (§3), the study is even 12% higher. The sources permit two explanations, and neither is confirmed.

> **Calculation.** The cost study against the calendar: Pretraining: 1,050,287 ÷ 976,896 = 1.075; Mid-training: 29,058 ÷ 36,864 = 0.79; Extension: 23,497 ÷ 24,576 = 0.96; SFT, two runs: 18,070 ÷ 18,432 = 0.98; Pretraining against the GPU-hours requested: 1,050,287 ÷ 937,554 = 1.12

- *Scaling.* The study labels the row with 6 trillion tokens [Morrison et al. 2026, Table 4]. If its hours had been scaled to this number, or to the 5.93 trillion of the schedule, from the 5.70 that were read, more than half of the difference from the calendar would disappear.
- *Attribution.* The study places all training in Texas [Morrison et al. 2026, Section 3.3 Hardware and data centers], whereas the configurations of the pretraining name a different cluster (our reading). The hours may have been collected in different systems.

We use the calendar for statements about time, and the study for the shares of the stages, because it covers all of them in one way.

**To remember.** Two records that were made for different purposes are a stronger test than one record read twice. State which of them you use for time and which for cost.

### Shares, and the price

Of the 1,217,473 GPU-hours of the final runs, 86% belong to pretraining, 4% to the two short stages, and 9% to post-training. This counts all 95,900 hours of reinforcement learning, although no source states which runs they contain (§5). With the 26,880 hours of the calendar instead, pretraining would have 91%. In days, post-training takes a larger part, 9 of 56 or 16%. Lecture 0.1 §2 and §3 explain why the two measures differ.

> **Calculation.** Shares of the final runs: Sum of the column: 1,217,473 GPU-hours; Pretraining: 1,050,287 ÷ 1,217,473 = 86%; Mid-training and extension: 52,555 ÷ 1,217,473 = 4%; Post-training: 114,631 ÷ 1,217,473 = 9%; Of the whole family: 1,217,473 ÷ 8,335,040 = 15%; With one run of reinforcement learning: 1,217,473 − 95,900 + 26,880 = 1,148,453, and 1,050,287 ÷ 1,148,453 = 91%

The final runs of this model are 15% of the 8.3 million GPU-hours [Morrison et al. 2026, Table 5] of the whole family. Final runs of the other models take 3%, and development 82%. This total covers H100 GPUs only. A further 4.9 million GPU-hours [Morrison et al. 2026, Section 4.1 Building our models, ‘Data generation’] for synthetic data were used on another type of GPU, and the study reports them separately [Morrison et al. 2026, Section 4.1 Building our models, ‘Data generation’] (see Lecture 0.1 §2).

What the published price contains

The report states 2.75 million dollars, at 2 dollars for a GPU-hour [Olmo Team 2025 (Olmo 3), Section 2.4 Costs]. This is the rent of 1,024 GPUs for 56 days, and not the sum of the runs. The stages with stated GPUs and days fill 80% of the reserved hours. A further 8% belong to the half of the cluster that the pretraining did not use in its first 9.5 days. The remaining 11% lie in the nine days of post-training and are not assigned to a stage. Development is not included. Lecture 5.6 §7 compares this price with others.

> **Calculation.** The price as a product: 1,024 GPUs × 56 days × 24 h = 1,376,256 GPU-hours, × \$2 = \$2.75 million; Runs with stated GPUs and days: 1,102,080 = 80%; Second half of the cluster in the first 9.5 days: 116,736 = 8%

**To remember.** Before comparing prices, establish whether a price covers a rented cluster, the final runs, or the whole project.

What is missing from the record

| Stage                  | Not in the documents we read                                                                       |
|:-----------------------|:---------------------------------------------------------------------------------------------------|
| Plan                   | start, duration, people, number of experiments                                                     |
| Data                   | calendar, processor time of most steps, storage                                                    |
| Pretraining            | the cause of each relaunch, launches without a checkpoint, the reason for the 23,000 further steps |
| Mid-training           | number and size of the trial runs                                                                  |
| SFT                    | results of the two learning rates that were not used                                               |
| Reinforcement learning | which runs the 95,900 GPU-hours contain, steps lost, speed over time                               |
| Evaluation and release | GPU-hours of evaluation at 32B, criteria for the release                                           |

Curves of the training are linked from the documentation, where the logs are marked “coming soon” [OLMo-core, Olmo 3 README, Olmo 3 Model Training]. We did not open the linked pages.

**To remember.** Write down what a record does not contain. The list protects against filling a gap with a plausible number.

**To remember.** Report the share of the final runs together with the total. For this family, whoever knows only the final runs of one model knows a seventh of its H100 hours.

## 8. Larger published runs

**In short.** The calculation of §1 applies to any run for which tokens, GPUs, and days are published. For two larger runs it gives the average rate over the whole calendar, and for a third probably the rate without pauses. For a fourth, the number of GPUs is missing and the calculation is not possible. With more GPUs, stops usually become more frequent, and the time that each of them costs becomes increasingly important.

### The same calculation for other runs

All reported values in this table are the developers’ own statements about their systems. The order follows the date of the report. The report on MAI-Base-2 bears no date in our copy and stands last. The average rate is computed.

> **Calculation.** Average rates of the larger runs: DeepSeek-V3: 14.8 trillion ÷ (2.664 million × 3,600 s) = 1,543; Beam: 23.8 trillion ÷ (3.23 million × 3,600 s) = 2,047; MAI-Base-2: 50 trillion ÷ (14.6 million × 3,600 s) = 952

| Run                                           | Parameters used for each token |        Tokens | GPUs and time                                               |                    Average rate per GPU |
|:----------------------------------------------|-------------------------------:|--------------:|:------------------------------------------------------------|----------------------------------------:|
| Kind                                          |                       reported |      reported | reported                                                    |                                computed |
| DeepSeek-V3 (December 2024)                   |              37 billion of 671 | 14.8 trillion | 2,048 H800, 2.664 million GPU-hours                         | 1,543 tokens/s, probably without pauses |
| Olmo 3 32B (November 2025)                    |               32 billion of 32 |  5.5 trillion | 512 and 1,024 H100, 44.5 days                               |                          1,564 tokens/s |
| K2-Horizon 375B (November 2026)               |              23 billion of 375 | 15.1 trillion | H200, number not in the text we read, days only in a figure |                            not possible |
| Beam (November 2026)                          |          23.4 billion of 501.3 | 23.8 trillion | 6,144 GB300, 21.9 days                                      |                          2,047 tokens/s |
| MAI-Base-2 (run of August and September 2026) |            80 billion of 2,800 |   50 trillion | about 16,000 GB200, 38 days                                 |                      about 950 tokens/s |

The average rates do not rank the runs. The models need different numbers of operations for each token, and the GPUs differ in peak rate. Lecture 5.6 §1 removes both effects with the delivered share. For MAI-Base-2 the tokens differ as well. Of its 50 trillion, 18% belong to data that combine images and text [Frontier Pre-training at Microsoft AI, ¶57], which the model reads without an image encoder [Frontier Pre-training at Microsoft AI, ¶57]. By the rule of §2, its total and its rate cannot be compared directly with those of a run on text.

The reports also differ in what their numbers contain. DeepSeek states 180,000 GPU-hours, or 3.7 days on its cluster, for each trillion tokens [DeepSeek-AI et al. 2024b, Section 1 Introduction], and its total is 14.8 times this number. The 1,543 tokens per second are therefore probably a rate without pauses, and not an average over the calendar (our reading). For the calendar, the report states only less than two months [DeepSeek-AI et al. 2024b, Section 1 Introduction]. Without pauses, the GPU-hours correspond to 54 days on all 2,048 GPUs. For Beam, 1.7 of the 21.9 days were given to other uses of the cluster [Team et al. 2026c, Section 6.6 Goodput, ‘Tracking Interruptions and Retained Progress’]. Whether these days are counted changes the average rate by 8%.

> **Calculation.** Days of DeepSeek-V3: 2.664 million GPU-hours ÷ 2,048 GPUs ÷ 24 h = 54 days

Sources of the table

- **DeepSeek-V3:** parameters [DeepSeek-AI et al. 2024b, Abstract], tokens [DeepSeek-AI et al. 2024b, Section 1 Introduction], GPUs [DeepSeek-AI et al. 2024b, Section 3.1 Compute Clusters], and GPU-hours [DeepSeek-AI et al. 2024b, Table 1].
- **K2-Horizon:** parameters [Team et al. 2026g, Section 1 Introduction], tokens [Team et al. 2026g, Section 3.3 The Training Runs, ‘3.3.1 The Phase Transition’], and type of GPU [Team et al. 2026g, Section 3.2 Infrastructure, ‘Compute environment’]. The project also releases checkpoints and training logs [Team et al. 2026g, Section 1 Introduction], which we did not open. They may contain the missing number of GPUs. The duration is drawn in a figure of the report [Team et al. 2026g, Figure 1], but the text does not state its value.
- **Beam:** parameters [Team et al. 2026c, Abstract], tokens [Team et al. 2026c, Abstract], and GPUs and days [Team et al. 2026c, Figure 44].
- **MAI-Base-2:** parameters [Frontier Pre-training at Microsoft AI, ¶1], tokens [Frontier Pre-training at Microsoft AI, ¶57], and GPUs and days [Frontier Pre-training at Microsoft AI, ¶10].

**To remember.** For each number in a comparison, keep the sentence that states it. Two reports rarely mean the same by “training time”.

**To remember.** If tokens, GPUs, and either days or GPU-hours are published, the average rate follows. If one of them is missing, state this and do not replace it by a guess. Check also whether the GPU-hours were counted or calculated from a rate, and whether the tokens are text alone.

### What changes with the size

Ten times the tokens would take 433 days on the cluster of this run. Larger runs therefore use more GPUs, and two properties change.

> **Calculation.** Ten times the tokens on the same cluster: 10 × 43.3 days = 433 days

*Division of the model.* In this run each GPU processed one sequence per step, and the state fitted into groups of 64 GPUs. With many more GPUs at the same batch, the sequences or the model itself have to be divided (see Lecture 4.2 §1 and Lecture 4.5 §1).

*Stops.* This run was relaunched less than once a day. For a run on up to 16,000 GPUs [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.1 Training Infrastructure’], Meta counted 466 interruptions in 54 days [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…], or more than eight a day, 47 of them planned [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…], and nevertheless reports more than 90% effective training time [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…]. At this frequency, a stop may cost only minutes. Lecture 5.3 §1 and §4 explain how such times are reached.

This run’s stops on 16,384 GPUs

*Assume* that a larger job is relaunched as often for each GPU-hour of progress as this one, and that each stop costs the same 2.9 hours, the mean of §3. On 16,384 GPUs, 1.35 hours would then pass between two stops, and the effective training time would be 31%.

> **Calculation.** Effective training time on 16,384 GPUs: Progress of the run: 838,156 GPU-hours ÷ 38 relaunches = 22,057 GPU-hours for each; ÷ 16,384 GPUs = 1.35 hours between two stops; 1.35 ÷ (1.35 + 2.93) = 31%; With 47 minutes for a stop: 1.35 ÷ (1.35 + 0.78) = 63%

Beam provides a comparison. Its developer reports 103 recoveries [Team et al. 2026c, Section 6.6 Goodput, ‘Tracking Interruptions and Retained Progress’] and progress during 77.0% of the time [Team et al. 2026c, Table 26], from which we compute a loss of 47 minutes for each. With this value, the share in our example rises to 63%. The report itself states that a typical restart cost roughly an hour [Team et al. 2026c, Section 6.6 Goodput, ‘Tracking Interruptions and Retained Progress’]. This is another count. It contains the phase after a restart in which Beam trained more slowly, but not the steps that had to be repeated. Our 47 minutes contain the repeated steps, but not the slower phase, in which the steps were kept (see Lecture 5.3 §1).

> **Calculation.** Lost time for each recovery of Beam: 21.9 days × (1 − 0.770) − 1.7 days of other uses = 3.34 days; ÷ 103 recoveries = 47 minutes

The first assumption is uncertain. On 512 GPUs, this run was relaunched 0.4 times a day, and in the four weeks after the change to 1,024 GPUs 0.8 times, about as the assumption requires. In the 2.8 days on 256 and 512 GPUs at the end of October, however, it was relaunched nearly three times a day. These numbers are too small for a conclusion, and some of the relaunches were deliberate.

> **Calculation.** Relaunches for each day: First 9.6 days, on 512 GPUs: 4 ÷ 9.6 = 0.4; 1 to 29 October, on 1,024 GPUs except for two hours: 21 ÷ 27.2 = 0.8; 29 to 31 October, on 256 and 512 GPUs: 8 ÷ 2.8 = 2.8

**To remember.** Expect more stops on more GPUs, and state which times the cost of a stop contains: start-up, repeated steps, or the slower phase afterwards.

Parts of the course that this run did not need

| Part                                   | Why it was not needed                                                        | Where it is treated                           |
|:---------------------------------------|:-----------------------------------------------------------------------------|:----------------------------------------------|
| Tensor and pipeline parallelism        | the state fits into 64 GPUs, and each GPU has its own sequence (our reading) | Lecture 4.2, Lecture 4.3                      |
| Mixtures of experts                    | the model is dense                                                           | Lecture 3.3 §1, Lecture 4.4                   |
| Automatic recovery several times a day | less than one relaunch a day                                                 | Lecture 5.3 §4                                |
| Agents in environments                 | the rewards concern single answers                                           | Lecture 6.4                                   |
| Operation of a product                 | the release consists of files                                                | Lectures 7.1 to 7.8, Lecture 8.4, Lecture 8.5 |

**To remember.** Ask of every technique whether the run at hand needs it. Many techniques of this course become useful only above a certain size.

**To remember.** At a larger scale, estimate what one stop costs before the run begins. The number of stops grows with the job, whereas their cost depends mainly on the software and can be reduced beforehand.

## 9. Exercises with the released files

**In short.** Much of this run can be checked on an ordinary computer, because lists and configurations are small even when the model is not. The five exercises below need a browser and a spreadsheet or a short script. We carried them out in December 2026, and the expected results are stated.

### Five exercises on an ordinary computer

**1. Tokens at a step.** Open the [list of checkpoints](https://github.com/allenai/OLMo-core/blob/main/src/scripts/official/OLMo3/OLMo-3-1025-32B.csv). Multiply step 656,000 and the last step of pretraining by 8,388,608 tokens. *Expected:* 5.503 and 5.696 trillion. The list states the same totals. Then add the stages of one line of parents, and compare the result with the total in the last row. *Expected:* 5.70 against 5.98 trillion (see the box in §4).

**2. Rate and lost time.** Download our [table of the 39 launches](data:text/csv;charset=utf-8,launch,gpus,start_utc,first_step,first_time_utc,last_step,last_time_utc,extra_step,extra_time_utc%0A1,512,2025-09-22%2005:11,0,2025-09-22%2005:15:20,0,2025-09-22%2005:15:20,,%0A2,512,2025-09-22%2005:28,1000,2025-09-22%2007:56:13,8000,2025-09-23%2000:16:35,,%0A3,512,2025-09-23%2000:49,9000,2025-09-23%2003:16:20,19000,2025-09-24%2002:35:30,19640,2025-09-24%2004:05:47%0A4,512,2025-09-24%2004:10,20000,2025-09-24%2005:08:18,20000,2025-09-24%2005:08:18,,%0A5,512,2025-09-24%2008:03,21000,2025-09-24%2010:29:30,96000,2025-10-01%2017:03:53,96320,2025-10-01%2017:50:01%0A6,1024,2025-10-01%2018:32,97000,2025-10-01%2019:34:14,98000,2025-10-01%2020:46:04,,%0A7,1024,2025-10-02%2018:48,99000,2025-10-02%2020:10:15,99000,2025-10-02%2020:10:15,,%0A8,1024,2025-10-03%2001:05,100000,2025-10-03%2002:27:42,100000,2025-10-03%2002:27:42,,%0A9,1024,2025-10-03%2003:41,101000,2025-10-03%2005:03:10,135000,2025-10-04%2021:49:59,,%0A10,1024,2025-10-05%2000:28,136000,2025-10-05%2001:48:33,332000,2025-10-14%2020:07:41,,%0A11,1024,2025-10-14%2023:39,333000,2025-10-15%2001:05:57,333000,2025-10-15%2001:05:57,,%0A12,1024,2025-10-15%2002:51,334000,2025-10-15%2004:14:21,335000,2025-10-15%2005:26:05,,%0A13,1024,2025-10-15%2008:51,336000,2025-10-15%2010:14:19,365000,2025-10-16%2020:53:57,,%0A14,1024,2025-10-16%2022:19,,,,,365440,2025-10-16%2023:03:33%0A15,512,2025-10-16%2023:46,,,,,365690,2025-10-17%2000:30:01%0A16,1024,2025-10-17%2001:25,366000,2025-10-17%2001:59:38,368000,2025-10-17%2004:23:02,,%0A17,1024,2025-10-17%2006:43,369000,2025-10-17%2008:07:15,393000,2025-10-18%2012:46:38,,%0A18,1024,2025-10-18%2016:38,394000,2025-10-18%2018:02:26,430000,2025-10-20%2013:01:52,,%0A19,1024,2025-10-20%2014:03,431000,2025-10-20%2015:26:22,440000,2025-10-21%2002:12:46,,%0A20,1024,2025-10-21%2004:40,441000,2025-10-21%2006:03:08,481000,2025-10-23%2005:53:21,,%0A21,1024,2025-10-23%2007:30,482000,2025-10-23%2008:57:16,482000,2025-10-23%2008:57:16,,%0A22,1024,2025-10-23%2015:09,483000,2025-10-23%2016:34:34,485000,2025-10-23%2019:03:56,,%0A23,1024,2025-10-23%2023:58,486000,2025-10-24%2001:25:38,511000,2025-10-25%2008:44:14,,%0A24,1024,2025-10-25%2009:59,512000,2025-10-25%2011:27:27,524000,2025-10-26%2002:25:40,,%0A25,1024,2025-10-26%2004:36,525000,2025-10-26%2006:01:11,531000,2025-10-26%2013:27:40,,%0A26,1024,2025-10-26%2015:29,532000,2025-10-26%2016:54:31,556000,2025-10-27%2022:50:30,,%0A27,1024,2025-10-28%2000:17,557000,2025-10-28%2001:44:25,573000,2025-10-28%2021:40:00,573360,2025-10-28%2022:10:07%0A28,256,2025-10-29%2000:17,574000,2025-10-29%2003:23:09,575000,2025-10-29%2007:59:29,,%0A29,256,2025-10-29%2009:56,576000,2025-10-29%2014:40:49,576000,2025-10-29%2014:40:49,576250,2025-10-29%2015:52:40%0A30,512,2025-10-29%2016:18,577000,2025-10-29%2018:12:04,578000,2025-10-29%2020:33:18,578830,2025-10-29%2022:30:29%0A31,512,2025-10-29%2022:47,579000,2025-10-29%2023:22:23,579000,2025-10-29%2023:22:23,579120,2025-10-29%2023:42:08%0A32,512,2025-10-30%2002:13,580000,2025-10-30%2004:24:56,580000,2025-10-30%2004:24:56,,%0A33,512,2025-10-30%2007:08,581000,2025-10-30%2009:36:51,589000,2025-10-31%2004:21:31,,%0A34,512,2025-10-31%2011:00,590000,2025-10-31%2014:41:26,590000,2025-10-31%2014:41:26,,%0A35,512,2025-10-31%2019:30,,,,,590120,2025-10-31%2020:00:04%0A36,1024,2025-10-31%2020:06,591000,2025-10-31%2021:25:43,591000,2025-10-31%2021:25:43,591350,2025-10-31%2021:54:58%0A37,1024,2025-10-31%2022:02,592000,2025-10-31%2023:03:02,598000,2025-11-01%2006:30:48,,%0A38,1024,2025-11-01%2010:27,599000,2025-11-01%2011:52:33,607000,2025-11-01%2021:50:52,,%0A39,1024,2025-11-01%2023:27,608000,2025-11-02%2000:53:10,679000,2025-11-05%2018:10:34,,), which gives the GPUs, steps, and times of each. Calculate the rate of every launch with two listed checkpoints. Then estimate the time without progress between launches. *Expected:* 1,953 tokens per second and GPU on 512 GPUs, 1,887 over all launches, 4.6 days without progress, and a median of 2.1 hours. The box describes the rules.

**3. Parameters.** Open [`config.json`](https://huggingface.co/allenai/Olmo-3-1125-32B/blob/main/config.json) of the base model and calculate the number of parameters from the layer sizes. *Expected:* 32,233,522,176. If your result is 393,216 too small, the normalisation of queries and keys is missing (see Lecture 3.1 §2).

**4. Utilisation.** From the same file, calculate the operations for each token, and with 1,960 tokens per second the utilisation at a peak of 989 TFLOP/s (see Lecture 1.4 §2). *Expected:* 41.7% if all attention scores inside the windows are counted, and 40.3% if only those that are used are counted. The report states 41% [Olmo Team 2025 (Olmo 3), Section 3.2 Modeling and Architecture, ‘Training’].

**5. Steps of reinforcement learning.** Open the lists of branches of [Olmo 3 Think](https://huggingface.co/allenai/Olmo-3-32B-Think/tree/main) and [Olmo 3.1 Think](https://huggingface.co/allenai/Olmo-3.1-32B-Think/tree/main), and count the stored steps. *Expected:* 15 up to step 750, and 46 up to step 2,300, one every 50 steps.

Rules and formulas for exercises 2 to 4

**Exercise 2.** The rate of a launch is the number of steps between its first and last listed checkpoint, times 8,388,608, divided by the seconds between them and by its GPUs. For the rate over several launches, first add the tokens and the GPU-seconds. The time without progress lies between the last checkpoint of one launch and the first of the next. Subtract the time that the steps between them need at the rate of the next launch. The columns named “extra” contain checkpoints outside the regular series, and if one exists it is the last of its launch. A launch without a rate of its own receives that of the nearest launch on the same number of GPUs.

**Exercise 3.** Let $h=5120$ be the width, $L=64$ the number of layers, $k=8$ the number of heads for keys and values, $d=128$ the size of a head, $f=27648$ the width of the feed-forward network, and $V=100278$ the vocabulary.

$$
\begin{aligned}
P \;=\;& L\,\bigl(2h^2+2hkd+3hf+3h+kd\bigr) \\
&+\, h + 2Vh
\end{aligned}
$$

In the bracket, the first two terms belong to the attention and the third to the feed-forward network. The rest are the normalisations. Outside it stand the last normalisation and the two tables of the vocabulary.

**Exercise 4.** The matrices need $6(P-Vh)$ operations for each token, because the input table is only read. Attention adds $12hw$ in each layer, where $w$ is the number of positions read: 8,192 in 16 layers and 4,096 in 48. If only the used scores are counted, the averages are 4,096 and 3,072.

**To remember.** Calculate the parameters of a model once from its configuration. Agreement to the last digit shows that you have understood every part of the block.

Two exercises that need more

We describe these without having carried them out.

- **The average of two runs.** Download the smallest weight file (number 14, about 1 GB) from the branches `stage2-ingredient1-step23842`, `stage2-ingredient2-step23842`, and `stage2-ingredient1+2-step23842` of the [base model](https://huggingface.co/allenai/Olmo-3-1125-32B/tree/main). Compare the mean of the first two with the third. *Expected:* equality up to rounding to 16 bits, if the average was formed from these files.
- **Scores by stage.** With one accelerator, evaluate the [7B model](https://huggingface.co/allenai/Olmo-3-1025-7B/tree/main) before and after mid-training on the mathematics tests of the project’s evaluation code [Ai2, OLMES README, Open Language Model Evaluation System (OLMES)]. *Expected:* a large rise, in the report from 23.5 to 59.8 [Olmo Team 2025 (Olmo 3), Table 13]. Lecture 8.3 §3 explains why your values will differ from the published ones.

**To remember.** A published average can be checked by any reader who has its ingredients. Choose the smallest file for a first test.

**To remember.** Repeat one number of a report before you rely on the others. The attempt shows which definitions the report uses.

## 10. Reading a new technical report

**In short.** A new technical report can be read with ten questions. The first four test whether its numbers fit together, the next three follow the artefacts, and the last three examine the claims. The list is ours. Each question names the lectures that provide the means to answer it.

The reports of the coming years will describe other models on other machines. The questions with which this lecture examined one run do not depend on either. We propose the following list. We have not tested it as a method. It collects what was useful here.

**Do the numbers fit together?**

1.  *Do tokens, rate, GPUs, and calendar agree, and what explains the ratio?* Lecture 1.4 §3, Lecture 5.6 §1, and §1 of this lecture.
2.  *Does the stated utilisation follow from the architecture, and which operations are counted?* Lecture 1.1 §1 and Lecture 1.4 §2.
3.  *What does a stated cost include: final runs, a reserved cluster, or development?* Lecture 0.1 §2 and Lecture 5.6 §7.
4.  *How often did the run stop, and how much time did a stop cost?* Lecture 5.1 §2 and Lecture 5.3 §1.

**What was handed on?**

5.  *From which checkpoints does the released model descend, and which weights were averaged?* Lecture 9.1 §3.
6.  *Which data were read, how often, and in which order?* Lecture 2.3 §2 and §5, and Lecture 9.7 §6.
7.  *Which exceptions must a program for training or serving reproduce?* Lecture 9.2 §3, Lecture 9.8 §4, and for finding a difference Lecture 6.6 §3.

**What do the claims rest on?**

8.  *Were the design decisions tested at the final size or at a smaller one?* Lecture 3.0 §6.
9.  *Are the differences between scores larger than chance, and was the same harness used?* Lecture 8.1 §2, Lecture 8.3 §3, and for contaminated questions Lecture 2.2 §8.
10. *Which statements come only from the developer, and what does the report leave out?* The section “Limits of the evidence” of every lecture.

For Olmo 3 Think 32B, the public record answers question 1 almost completely. For question 2, the stated utilisation can be confirmed to about one percentage point, but which operations the report counts is not in the documents we read. The record answers questions 3 to 8 in part, and question 10 with the table of §7. Question 9 can be examined, because scores for every stage and the evaluation code are public, but we did not do so.

Not every question has the same weight for every reader. Who plans a run begins with 1, 3, and 4. Who wants to use the model begins with 7 and 9, and who studies its behaviour with 5 and 6.

**To remember.** Begin with the first question. It takes a few minutes, needs four numbers, and shows how carefully the rest of the report has to be read.

## 11. Summary

**In short.** One published run connects the parts of this course. Its numbers can be tested against one another with a single calculation. For the pretraining, the stated rate explains about four fifths of the calendar, and the times of the checkpoints account for the rest by our own division. For reinforcement learning, an unresolved difference remains. The record is unusually complete, and it still leaves open what ended each launch and what planning, data work, and evaluation cost.

- **The calculation.** Tokens, rate, and calendar determine one another if the number of GPUs is known. For the pretraining, the explained share of the calendar is 80% with the tokens of the report, and 83% with those of the files. The effective training time was higher, about 90% (§1, §3).
- **Plan and data.** The recipe came from models of 7B or fewer parameters. The budget of 5.93 trillion tokens can be confirmed from file sizes (§2).
- **Pretraining.** At least 39 launches in 44.5 days, with a tenth of the time between them. By our inference, the model descends from step 656,000, a day before the end of the run, although the checkpoint list counts on from the end (§3).
- **The base model.** Mid-training added 21 points in mathematics, and the context extension removed 8 of them (§4).
- **Post-training.** In reinforcement learning, the generation of answers determines the time. The hours of the cost study are 3.6 times those of one run of five days (§5).
- **An early decision.** Attention windows reduced costs and left an exception that every later program must reproduce (§6).
- **The account.** Pretraining is 86% of the final runs, or 91% if only one run of reinforcement learning is counted, and the final runs of this model are 15% of the family’s H100 hours (§7).

| Symptom in a report                               | First suspicion                                               | Check                                                        |
|:--------------------------------------------------|:--------------------------------------------------------------|:-------------------------------------------------------------|
| The explained share is clearly below 100%         | pauses, or a rate from the end of the run                     | times of the checkpoints                                     |
| The explained share is clearly above 100%         | a rate from a slower moment, or tokens or GPUs of another run | date of the rate, and total of tokens in the checkpoint list |
| Two totals of tokens differ slightly              | different lines of parents                                    | step at which the next stage starts                          |
| Two totals differ by a factor of two              | one of two epochs, or one of two runs                         | the same comparison for a smaller model                      |
| GPU-hours of reinforcement learning seem too high | several runs were counted                                     | GPUs × days for one run                                      |

**To remember.** Keep reported, computed, and assumed numbers apart in your own notes as well. A computed number that is later quoted as a reported one can no longer be tested.

## 12. Open questions

- **Which runs do the 95,900 GPU-hours of reinforcement learning contain?** A list of jobs with GPUs and times would settle it.
- **What ended each launch?** For 28 of the 38 intervals, the files do not distinguish a stop from a fault.
- **Why did the main run continue after step 656,000?** The published files show that it did, but not the reason. A configuration of the mid-training runs would also show whether the released model really descends from step 656,000.
- **Does the difference in positions affect quality?** Two copies of one model, fine-tuned with the two programs and compared question by question, would show it.
- **Would another group obtain the same model?** The material for an attempt is public. In the documents we read, no outside group reports one.

## 13. Check yourself

**Explain**

1.  A report states a rate that explains only 80% of the calendar. Why is this not a contradiction?
2.  Why does the number of tokens lose its use as a measure of time in reinforcement learning?

**Estimate**

3.  A run reads 2 trillion tokens on 512 GPUs at a stated 1,500 tokens per second and GPU, and the calendar states 40 days. What is the explained share, and what is the average rate?
4.  A team wants to read the 5.93 trillion tokens of the full schedule on 2,048 GPUs instead of 1,024. How long does this take if the explained share is again 80%, and why is the result a lower bound?

**Diagnose**

5.  A model answers short questions as well as before, but after fine-tuning in another program its answers to questions on long documents are worse. No program reported an error. What do you check first?
6.  The cost study of a project reports 7% more GPU-hours for a stage than GPUs times days. Name two possible causes and the file that would decide between them.

**Decide**

7.  You have to choose the parent for a new mid-training experiment: the last checkpoint of the main stage or that of step 656,000. Which do you take if you want to compare your result with the released model?
8.  A colleague wants to state in a table: “Olmo 3 Think 32B cost \$2.75 million.” What do you change?

Answers

1.  A rate is usually measured while the job is training. The calendar also contains relaunches, repeated steps, and periods with fewer GPUs, and the tokens may have been counted to an earlier step. The two numbers have different definitions.
2.  The training GPUs wait for the answers. The time of a step depends on how long the generation takes, and thus on the length of the answers and the number of generating GPUs.
3.  The tokens take 2 trillion ÷ (512 × 1,500 × 86,400) = 30.1 days, so the explained share is 75% of the 40 days. The average rate is 2 trillion ÷ (512 × 40 × 86,400) = 1,130 tokens per second.
4.  At 1,960 tokens per second, 34.2 days on 1,024 GPUs become 17.1 on 2,048. Divided by 0.80 this gives 21.4 days. The rate for each GPU usually falls with more GPUs, and stops become more frequent.
5.  The rules for positions and for the attention windows, and the layers to which each of them applies. Compare the output probabilities of both programs on the same inputs, a short and a long one. The scores on short questions do not exclude a difference between the programs.
6.  Hours scaled to another number of tokens, or jobs that were attributed to the stage without belonging to it. A list of jobs with their GPUs, times, and steps would decide.
7.  Step 656,000 with the state of its optimiser, because the published scripts load it and the report states 5.5 trillion tokens. The checkpoint list counts from the last step, so the descent is inferred and should be stated as such. With the other checkpoint, the starting point would differ as well as your change.
8.  State what the number contains: the rent of 1,024 GPUs for 56 days at the 2 dollars per GPU-hour that the report uses, without development. It is a price for a period and not a sum over runs.

## 14. Limits of the evidence

Nearly everything in this lecture was reported by one institute about its own work. The files written by the run are a second kind of evidence, and they come from the same institute. We take the time of a file as the time at which the run wrote it. Three observations support this: the times increase with the steps, they lie before the date of the upload, and the rates that follow agree with the report. We read the published scripts and did not run them. One run also does not show what is usual. That its parts can be added up is due to an unusually open record, and other projects may divide their work differently.

Table of evidence

| Statement                                            | Support                                                         | Weakness                                                            |
|:-----------------------------------------------------|:----------------------------------------------------------------|:--------------------------------------------------------------------|
| Stages, settings, durations, and scores (§2 to §5)   | technical report, 2025                                          | the developer’s own account                                         |
| GPU-hours by stage (§5, §7)                          | cost study from the same project, 2026                          | the runs behind some rows are not stated                            |
| Launches, rates, and lost time (§3)                  | our reading of public files, December 2026                      | launches without a checkpoint stay hidden, causes are not recorded  |
| Descent of the released model from step 656,000 (§3) | the published scripts and the 5.5 trillion tokens of the report | an inference, against which the count in the checkpoint list speaks |
| Division of the calendar (§3)                        | computed from these files                                       | assumes that GPUs were kept between launches                        |
| Different positions in two programs (§6)             | one user’s report with references to the code, October 2026     | not confirmed by the project, effect not measured                   |
| Failures while checkpoints were written (§3)         | a note in the public code, October 2025                         | names no launch                                                     |
| Larger runs (§8)                                     | reports of their developers, 2024 to 2026                       | definitions of time and stops differ                                |

**To remember.** Agreement between two records of one institute shows that its account is consistent. Only a repetition by others would show that the result can be reproduced.

## Further reading

- For the durations and settings of all stages: the Olmo 3 report, section 2.4 and appendix A.2 (Olmo Team 2025 (Olmo 3)).
- For the GPU-hours and energy of a whole model family: Morrison and colleagues, Tables 3 to 5 (Morrison et al. 2026).
- For the scripts of the base model: the page of the training code (OLMo-core, Olmo 3 README).
- For a larger run with released logs: the report on K2-Horizon (Team et al. 2026g).

## References

- Ai2, OLMES README. allenai/olmes. https://github.com/allenai/olmes
- Ai2, Olmo 3 32B checkpoint list. allenai/Olmo-core: src/scripts/official/OLMo3/OLMo-3-1025-32B.csv. https://github.com/allenai/Olmo-core/blob/main/src/scripts/official/OLMo3/OLMo-3-1025-32B.csv
- allenai/Olmo-3-1125-32B. allenai/Olmo-3-1125-32B. https://huggingface.co/allenai/Olmo-3-1125-32B/raw/main/README.md
- allenai/Olmo-core: src/olmo_core/data/mixes/OLMo-mix-0925-of. allenai/Olmo-core: src/olmo_core/data/mixes/OLMo-mix-0925-official.txt. https://github.com/allenai/Olmo-core/blob/main/src/olmo_core/data/mixes/OLMo-mix-0925-official.txt
- allenai/open-instruct: scripts/train/olmo3/README.md. allenai/open-instruct: scripts/train/olmo3/README.md. https://github.com/allenai/open-instruct/blob/main/scripts/train/olmo3/README.md
- DeepSeek-AI et al. 2024b. DeepSeek-V3 Technical Report. https://arxiv.org/abs/2412.19437
- Frontier Pre-training at Microsoft AI. Frontier Pre-training at Microsoft AI. https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Morrison et al. 2026. The Hidden Cost of Thinking: Energy Use and Environmental Impact of LMs Beyond Pretraining. https://arxiv.org/abs/2605.01158
- OLMo 3 SFT under transformers 5.4.0 applies YaRN to sliding-. OLMo 3 SFT under transformers 5.4.0 applies YaRN to sliding-window layers, unlike vLLM and OLMo-core (allenai/open-instruct #2097). https://github.com/allenai/open-instruct/issues/2097
- Olmo Team 2025 (Olmo 3). Olmo 3. https://arxiv.org/abs/2512.13961
- OLMo-core, checkpointer callback. allenai/OLMo-core: src/olmo_core/train/callbacks/checkpointer.py. https://github.com/allenai/OLMo-core/blob/main/src/olmo_core/train/callbacks/checkpointer.py
- OLMo-core, Olmo 3 README. allenai/OLMo-core: src/scripts/official/OLMo3/README.md. https://github.com/allenai/OLMo-core/blob/main/src/scripts/official/OLMo3/README.md
- Team et al. 2026c. Beam Model Technical Report. https://arxiv.org/abs/2611.26358
- Team et al. 2026g. K2-Horizon: A Frontier Fleet of Open Source Language Models. https://arxiv.org/abs/2611.21003
