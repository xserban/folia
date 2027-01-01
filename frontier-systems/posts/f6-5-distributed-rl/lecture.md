# Distributed reinforcement learning

Source: https://xserban.github.io/folia/frontier-systems/posts/f6-5-distributed-rl/ · Version 0.23 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Lambert et al. 2024a, Section 6.3 RLVR Infrastructure], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*Reinforcement learning joins two programs in one job, one that generates answers and one that trains on them. This lecture shows why they wait for each other, what it costs to avoid the waiting, and how weights and faults are handled between them. The lecture builds on Lectures 6.3 (how the model learns from its answers), 7.1 (the serving engine), and 4.1 (which bandwidth counts).*

## Introduction

In pretraining, one program runs on all accelerators, and all of them do the same work at the same moment. In reinforcement learning, the model first has to write the answers from which it learns. A job therefore contains two programs. The first generates answers with the current weights, one token after another, like a service that answers its users. The second trains on these answers and changes the weights, like a pretraining job. Each needs the result of the other in every round.

The two programs have opposite needs. Generation is limited by the rate at which weights are read from memory, and it works best with many small copies of the model. Training is limited by arithmetic, and it needs one large job with the full training state. In addition, the answers differ greatly in length. One answer ends after a few hundred tokens and another after thirty thousand, and nobody knows in advance which one will be long.

If the two programs simply take turns, most accelerators spend a large part of the time waiting for the last answers. The systems of recent years differ mainly in how they avoid this waiting and in what they accept in return. This lecture develops these choices from one small example and then examines what the published systems report.

**Two running examples.** The *small* one is the question “What is 12 × 7?” from Lecture 6.0. A reasoning model answers it four times on four accelerators, and the four answers have very different lengths. Its times are invented, so that they can be followed by hand. The *large* one is the 70B model of Lecture 1.1, post-trained as Tülu 3 70B was, whose final reinforcement learning took 60 hours on 48 GPUs [Lambert et al. 2024a, Section 6.3 RLVR Infrastructure]. The report gives the times of a single round only for the 405B model of the same family, which therefore supplies some of the numbers.

**Outline.** The background explains the two programs, a round, and the version of the weights. §1 follows one round in three schedules and calculates the effect of a few long answers. §2 asks whether both programs should share the accelerators or receive their own. §3 examines the *lag*, the distance between the weights that wrote an answer and those that are trained on it. §4 calculates the transfer of new weights to the generating program. §5 treats faults and recovery, and §6 the comparison of published speedups.

**To remember.** A reinforcement-learning job generates its own training data. It has to coordinate two programs that need each other’s results but use the hardware in opposite ways.

## Background: two programs and the versions of the weights

**In short.** The generating program writes several answers to each question, a checker scores them, and the training program updates the weights. This is one round. Each update creates a new version of the weights, and each token belongs to the version that wrote it.

Lecture 6.3 §1 explains how a model learns from answers that a program has checked, and Lecture 7.1 how a serving engine works. Only a few terms are needed here.

**The two programs.** The *generating program* is a serving engine, for example vLLM or SGLang. The literature on reinforcement learning calls it the *inference engine*. It keeps the weights and, for each unfinished answer, a key-value cache. It adds one token to every answer of its batch in each step, and as soon as one answer ends, another can take its place. The *training program*, also called the *trainer* or *learner*, is a framework for distributed training as in Part 4. It holds the weights, the gradients, and the state of the optimiser.

**A round.** In one round, the generating program writes a set of answers, usually several to each question. A program or another model scores them. The training program then updates the weights with the scored answers, and the generating program receives the new weights. An answer with its score is called a rollout in Lecture 6.3 and in most sources.

**Versions.** Each update produces a new *policy version*. The word policy denotes the model as a rule for choosing the next token. Version 0 is the model at the start, and version 5 the model after five updates. The *lag* of a token is the number of updates between the version that wrote it and the version that is being trained on it. A token with a lag of zero was written by exactly the weights that now learn from it. Many sources call the lag *staleness*.

**A small example.** Version 7 begins to write an answer. Before the answer is complete, version 8 arrives and writes the rest. When the training program uses the answer, it holds version 9 and is about to create version 10. The first part of the answer has a lag of 2 and the second a lag of 1.

> **Calculation.** Lag of the two parts: First part: 9 − 7 = 2; Second part: 9 − 8 = 1

Lag matters because the update rule assumes that the answers come from the present model. If they do not, a correction by the ratio of the two probabilities is required (see Lecture 6.3 §2), and it becomes less reliable as the versions drift apart.

**To remember.** Record for each token which version wrote it. The lag is the distance from this version to the one that is being trained.

## 1. One round

**In short.** Generation is limited by memory bandwidth and training by arithmetic, so each needs its own arrangement. In a small example with four accelerators, a round takes 14 s if both programs take turns, because three accelerators wait for one long answer. It takes 10 s if the programs run side by side and 8 s if neither waits for the other. In exchange, the lag rises from 0 to 1 and then to at most 2. With 64 answers and a long tail of lengths, only a fifth of the places are used while a round is generated.

A round consists of generation and training. How long it takes depends on the hardware, but also on the order in which the two programs run. The needs of the two programs explain why they cannot share one arrangement, and the time line of a round shows who waits for whom.

### Two programs with opposite needs

Both programs run the same model, but they process its tokens differently. The generating program can compute the second token of an answer only when the first is known. Each step therefore reads all weights to add a single token to each answer (see Lecture 7.1 §1). The training program receives the complete answer and processes all of its tokens at once. Training is limited by computation, generation by memory [Sheng et al. 2024, 2.3. RLHF Characteristics], as the authors of HybridFlow put it.

For the 70B model, the two programs differ as follows. The first three rows are taken from Lectures 1.1 and 7.1.

|                            | Generating program                         | Training program                    |
|:---------------------------|:-------------------------------------------|:------------------------------------|
| Operations for each token  | 140 billion                                | 420 billion                         |
| Limited by                 | reading the weights                        | arithmetic                          |
| Smallest number of H100s   | 4, for 140 GB of weights and the caches    | 16, for a training state of 1.12 TB |
| Preferred arrangement      | many small copies, each with a large batch | one large job on whole servers      |
| Time for one piece of work | unknown until the answer ends              | known from the number of tokens     |

By our calculation, a token costs at least 1.7 GPU-milliseconds to generate in a batch of 32 answers, and about 0.85 to train on if half of the peak rate is reached. An answer of 2,048 tokens therefore needs at least 3.5 GPU-seconds in the first program and about 1.7 in the second. Real times are longer. In two published cases, steps of a serving engine with few requests took about five times as long as the lower bound (see Lecture 7.1 §2). This factor cannot be applied to full batches, in which more answers share the additional time of a step.

> **Calculation.** One answer of 2,048 tokens: Generation, lower bound from Lecture 7.1 §2: 4 GPUs × 13.65 ms ÷ 32 answers = 1.7 GPU-ms for each token; Training at half the peak rate: 6 × 70 billion ÷ 494.5 TFLOP/s = 0.85 GPU-ms; × 2,048 tokens: 3.5 and 1.7 GPU-seconds

Although training requires three times as many operations, generation takes longer in this estimate, because it uses only a small part of the arithmetic. The ratio is not fixed. With 134 answers, the most that fit in Lecture 7.1 §2, the lower bound for generation falls to 0.7 GPU-milliseconds for each token, which is less than for training. Longer contexts make generation more expensive. In measurements with a model of 8 billion parameters, generation took over 70% of the time once the longest answers exceeded 8,000 tokens [Xi et al. 2026 (Jet-RL), Section 3.1 Rollout is the Bottleneck in RL Training].

> **Calculation.** Generation in a full batch: 4 GPUs × 23.9 ms ÷ 134 answers = 0.71 GPU-ms for each token

**To remember.** The generating program needs many small copies of the model with large batches, and the training program one large job. An arrangement that suits one of them slows the other.

### In turns

In the simplest schedule, all accelerators generate, and then all of them train. This schedule is called *synchronous*.

Four accelerators, A to D, each hold a copy of a small model and write one answer to “What is 12 × 7?” at 100 tokens a second. Accelerator A receives the long one. In it, the model finds the result early, doubts it, and checks it in several ways. It has 1,000 tokens and takes 10 s. The other three have 100, 200, and 300 tokens and take 1, 2, and 3 s. Training on 100 tokens occupies one accelerator for one second, so the 1,600 tokens take four accelerators 4 s.

The round lasts 14 s (Figure 1, top). After 3 s, three of the four accelerators have nothing to do until A has finished. They wait for 9, 8, and 7 s. Together this is 24 of the 56 accelerator-seconds of the round, or 43%.

> **Calculation.** The round in turns: Generation: the longest answer, 1,000 ÷ 100 = 10 s; Training: 1,600 tokens ÷ (4 × 100 tokens/s) = 4 s; Work: 16 s of generation + 16 s of training = 32 accelerator-seconds; Available: 4 × 14 = 56, so 24 are spent waiting, 43%

**Figure 1.** The same four accelerators in three schedules. A light bar is an answer, marked with the version of the weights that writes it. A dark bar is training, marked with the version that it produces. Hatched areas are waiting. In turns, three accelerators wait for the longest answer. Side by side, the training is hidden behind the next generation. Asynchronously, nobody waits after the start, but a long answer is written by two versions. *Try:* shorten the longest answer to 300 tokens. The differences between the schedules almost disappear. *Simplified:* invented times, equal work for both programs, one answer at a time on each accelerator, and no time for scoring, for the change of role, or for the transfer of the weights.

Twice as many accelerators would hardly help. The training would take 2 s instead of 4, but the longest answer would still take 10 s, because its tokens depend on one another. The round would last 12 s on twice the hardware.

**To remember.** In a synchronous round, generation lasts as long as the longest answer. Additional accelerators shorten the training but not this answer.

### Side by side

The programs can also receive separate accelerators, called *pools*. If they still take turns, this makes matters worse, because one pool is always idle. In the example, a round would take 18 s. The benefit comes from overlap: while one pool trains on the answers of this round, the other already generates those of the next.

> **Calculation.** Two pools in turns: Generation on two accelerators: 10 s; Training on two accelerators: 1,600 ÷ (2 × 100) = 8 s; Together 18 s

A and B generate, C and D train. A writes the long answer in 10 s and B the three short ones in 6 s. Training takes two accelerators 8 s and runs while the next answers are written. A new round therefore starts every 10 s. Of 40 accelerator-seconds, 8 are spent waiting, or 20%.

> **Calculation.** The round side by side: Generation: A 10 s, B 1 + 2 + 3 = 6 s, so 10 s; Training: 8 s, during the next generation; Waiting: B 4 s, C and D 2 s each, together 8 of 4 × 10 = 40 accelerator-seconds

The overlap has a consequence. When the second round of answers begins, the training on the first has only just started. The generating program must therefore use the old weights. Its answers come from version 0, but they are used to train version 1. Every token has a lag of 1.

The generation of each round still ends with its longest answer. Only the training has been hidden.

**To remember.** Overlapping the two programs hides the shorter of the two phases. Its price is a lag of one version.

### Asynchronously

The remaining waiting has one cause: the generating program does not start new answers until all of the current round are complete. An *asynchronous* system removes this rule. An accelerator that has finished an answer takes the next question at once. Whenever enough scored answers are available, the training program performs an update. The new weights are given to the generating program in the middle of its work, and unfinished answers are continued with them.

A works on the long answer of the first question while B finishes the three short ones after 6 s. B then starts the next question and receives its long answer. The accelerators exchange these roles from question to question, and neither of them waits. Over many rounds, each round requires 16 s of generation on two accelerators, or 8 s, the same time as the training. All four accelerators are busy, and a round takes 8 s, compared with 14 s in turns.

> **Calculation.** Asynchronous rounds: Generation: 16 accelerator-seconds ÷ 2 = 8 s; Training: 16 ÷ 2 = 8 s; 14 ÷ 8 = 1.75 times as many rounds in the same time

The answers to the third question show the lag. The long one is written from second 16 to second 26. Version 1 arrives at second 18, so its first 200 tokens come from version 0 and the other 800 from version 1. At second 26 it is complete, and version 2 is trained on it. The two parts have a lag of 2 and 1. Together with the short answers, 400 of the 1,600 tokens have a lag of 2 and the others a lag of 1.

> **Calculation.** The third question: Version 1 is ready at 10 + 8 = 18 s, version 2 at 26 s; Long answer, 16 to 26 s: 200 tokens from version 0, 800 from version 1; Short answers, 16 to 22 s: 200 tokens from version 0, 400 from version 1; Trained by version 2 from second 26: 400 tokens with lag 2, and 1,200 with lag 1; Mean: (400 × 2 + 1,200 × 1) ÷ 1,600 = 1.25

The table summarises the three schedules.

| Schedule     | Time of a round | Accelerator time spent waiting | Lag of the tokens |
|:-------------|----------------:|-------------------------------:|:------------------|
| In turns     |            14 s |                            43% | 0                 |
| Side by side |            10 s |                            20% | 1                 |
| Asynchronous |             8 s |                             0% | 1 or 2            |

The value of 0% depends on the example. Both programs have the same amount of work in each round and the same number of accelerators. With unequal pools, the faster one still has to wait (§2). In addition, the example omits the time in which a generating accelerator loads new weights or processes a question.

A shorter round is not automatically faster learning. The asynchronous schedule performs 1.75 times as many updates in the same time, but each update learns from older answers. The speed of learning is the product of two factors, the improvement for each answer and the number of answers for each hour [Piché et al. 2025, Section 3 The learning speed ceiling of Conventional RL]. Asynchrony raises the second and can lower the first, which §3 examines.

**To remember.** If neither program waits for the other, all accelerators are busy. Answers are then written by several versions, and tokens with different lags enter the same update.

### The long tail in a larger batch

Four answers are a very small batch. A real accelerator writes many answers at the same time, each in one *place* of its batch. If every place receives one answer and is not refilled, the calculation remains the same. The share of the places that is used is the mean length divided by the longest length. In the small example it is 400 ÷ 1,000 = 40%.

Larger batches are worse. The mean length does not depend on the number of answers, but the chance of a very long one grows with it. We assume a log-normal distribution, in which the logarithm of the length is normally distributed. Half of the answers have fewer than 4,000 tokens, about two thirds have between 1,800 and 8,900, and a few are very long. (The standard deviation of the natural logarithm is 0.8.) Answers are cut at 32,768 tokens. The table gives one representative batch for each size, with lengths spread evenly over the distribution. Its mean rises slightly, because a small batch contains none of the longest answers. In random batches of 64 answers, the share of used places varies and is about 23% on average. The distribution is our assumption, since the reports describe long tails but rarely publish the lengths.

| Answers in the batch | Mean length | Longest answer | Places used |
|---------------------:|------------:|---------------:|------------:|
|                    4 |       4,974 |         10,040 |         50% |
|                   16 |       5,333 |         17,752 |         30% |
|                   64 |       5,453 |         27,670 |         20% |
|                  256 |       5,462 |         32,768 |         17% |

With 64 answers, 59 have ended after 12,000 tokens. The remaining five hold the round open for more than half of its duration (Figure 2). The loss in time is somewhat smaller than these numbers suggest, because a step with few answers is a little faster than one with many (see Lecture 7.1 §2).

> **Calculation.** The last answers of 64: Longer than 12,000 tokens: 5 answers, so 59 have ended; From 12,000 to 27,670 of 27,670 steps: 57% of the generation; Places used: 5,453 ÷ 27,670 = 20%

**Figure 2.** Sixty-four places of a batch over time. Each row is a place, colours are versions of the weights, and pale areas are unused. In turns, one very long answer keeps 63 places waiting at the end of each round. *Try:* cut the answers after 8,192 tokens in each round and continue them in the next, or refill each place at once. Both use more places and mix versions. *Simplified:* our simulation with assumed lengths, in which every step takes the same time and an update takes none. Real updates take time and increase the lag.

The waiting has the same cause in every batch, so there are three remedies. Long answers can be distributed over several rounds, the places can be refilled, or the last answers can be generated faster. §3 returns to all three. Adding accelerators is not among them. More copies of the model produce more answers but do not accelerate a single one, so that the learning speed improves less and less [Piché et al. 2025, Section 1 Introduction] with more accelerators.

How long answers take in production

Agents need more time than reasoning models, because their tools also take time (see Lecture 6.4 §6). Two developers have published durations of single rollouts.

- **Beam**, 501 billion parameters. The median was about 12 minutes, and roughly 2% took longer than an hour. In about one training step of five, at least one rollout had taken more than six hours [Team et al. 2026c, Section 4.1 Agentic Expert, ‘Asynchronous rollouts’].
- **Microsoft**, 1.13 million rollouts from one day [RL infrastructure at Microsoft AI, ¶71]. The median was 2 minutes for following instructions [RL infrastructure at Microsoft AI, ¶57] and 93 minutes for software engineering [RL infrastructure at Microsoft AI, ¶64].

If rollouts of both kinds of task belong to one synchronous round, the round lasts as long as the slowest kind.

**To remember.** Compare the longest duration with the median before choosing a schedule. In both reports they differ by a large factor, within one kind of task or between several.

Published shares of generation, and what they mean

Statements about the share of generation often travel without their conditions. Four of them show the range.

| Source                                   | Share of the time                                                                                                  | Condition                                                                         |
|:-----------------------------------------|:-------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------|
| Jet-RL (Xi et al. 2026 (Jet-RL))         | over 70% [Xi et al. 2026 (Jet-RL), Section 3.1 Rollout is the Bottleneck in RL Training]                           | measured, 8B model, longest answers above 8,000 tokens                            |
| OpenRLHF (Hu et al. 2024c)               | often over 90% [Hu et al. 2024c, Section 1 Introduction]                                                           | stated without a measurement                                                      |
| ERNIE 5.0 (Wang et al. 2026 (ERNIE 5.0)) | more than 90% [Wang et al. 2026 (ERNIE 5.0), Section 4.1 Enhancing Rollout Efficiency with Unbiased Replay Buffer] | stated without a measurement or the lengths                                       |
| HybridFlow (Sheng et al. 2024)           | 58.9% [Sheng et al. 2024, 2.3. RLHF Characteristics]                                                               | generation and training of the model together, the rest belongs to further models |

All of them count elapsed time, which contains the waiting for the longest answer. A share of 70% therefore does not mean that 70% of the computing work is generation. In our example, generation takes 10 of 14 s in turns, or 71%, although both programs have the same amount of work.

**To remember.** A share of the elapsed time includes the waiting. For the division of accelerators in §2, the share of the work is needed.

**To remember.** The share of used places is the mean length divided by the longest. Measure the lengths of the answers before buying hardware or changing the schedule.

## 2. Sharing or dividing the accelerators

**In short.** If both programs share the accelerators, the weights have to be rearranged and the memory cleared at each change of role, but no pool can have the wrong size. If each has its own pool, both can run at once, and the sizes of the pools have to correspond to the work. In the round reported for Tülu 3 405B, training needed about forty times as much GPU time as generation, by our estimate because the training was unusually slow. Most other runs give the larger part of their accelerators to generation. The right division depends on the lengths of the answers and has to be measured.

The schedules of §1 used two arrangements of the hardware: one set of accelerators for both programs, and two separate pools. Each arrangement has a cost of its own.

### One set of accelerators for both

If the same accelerators generate and train, they have to change their role twice in every round. Two things have to happen at each change.

**The weights have to be rearranged.** For training, one copy of a large model is divided over many accelerators, whereas generation prefers several copies on a few accelerators each. HybridFlow, the design behind the library veRL, performs this change in place. Its groups are chosen so that each accelerator already holds a part of what it needs. For 70B models this reduced the time of the change by up to 89.1%, or 78.2 s [Sheng et al. 2024, 8.4. 3D-HybridEngine], compared with OpenRLHF, which transfers the weights to a second copy on other GPUs.

**The memory has to be cleared.** The training state and the caches of the answers rarely fit into the memory at the same time. Before the generation, the training state is therefore moved to the memory of the host. Before the training, the generating program has to release its memory. Kimi k1.5 stops this program and starts it again [Kimi Team 2025 (Kimi k1.5), Section 2.6 RL Infrastructure, ‘Checkpoint Engine’]. There, the change from training to generation took less than a minute, and the way back about ten seconds [Kimi Team 2025 (Kimi k1.5), Section 2.6 RL Infrastructure, ‘2.6.3 Hybrid Deployment of Training and Inference’].

Sharing does not exclude asynchrony. DeepSeek trained V4.1-Flash with asynchronous reinforcement learning on shared accelerators [DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compress, 5.2.1. Overall Workflow]. MiniMax uses a mixed form for MiniMax-M4. When the training begins, most nodes change to it, while a small part continues to generate and completes the last answers [MiniMax 2026, Forge V2.0, Eliminating the Rollout Long Tail with Semi-Async + Fast MegaEngine].

**To remember.** Shared accelerators have no pool of the wrong size. In exchange, every round contains two changes of role, which have to be short compared with the round.

### Two pools and their sizes

With separate pools, each program keeps its arrangement and its memory. The new question is how many accelerators each receives. If the pools overlap, a round lasts as long as the slower of them needs. The best division therefore gives each pool a share in proportion to its work.

In the small example, both programs have 16 accelerator-seconds of work in each round. Two accelerators for each are the best division, with a round of 8 s if no answer has to be waited for. With three for generation and one for training, the training takes 16 s. This is longer than the 14 s in turns (Figure 3).

> **Calculation.** Three accelerators generate and one trains: Generation: 16 ÷ 3 = 5.3 s; Training: 16 ÷ 1 = 16 s; The round lasts as long as the slower pool: 16 s

**Figure 3.** Time of an asynchronous round against the share of the accelerators that generate, for the four accelerators of §1. The curve has its lowest point where both pools need the same time. A division that is far from it takes longer than a round in turns (dashed line). *Try:* raise the share of generation in the work to 75%. The lowest point moves to the same share of the accelerators. *Simplified:* any division is possible, the work divides evenly within a pool, and no time is needed for the transfer of the weights. The time in turns uses 40% of the places during generation, as in §1.

The report on Tülu 3 405B allows the same calculation for a real job. The model that generated occupied 16 GPUs, and the other 240 trained [Lambert et al. 2024a, Section 8.1 Scaling Tülu 3 Recipe to Llama 3.1 405B]. In each round, generation took about 550 s, the transfer of the weights 25 s, and training 1,500 s [Lambert et al. 2024a, Section 8.1 Scaling Tülu 3 Recipe to Llama 3.1 405B].

In turns, the round would last 2,075 s, and each pool would wait while the other works. The GPUs would be used for 69% of the time. With complete overlap, as the asynchronous design of Tülu 3 [Lambert et al. 2024a, Section 6.3 RLVR Infrastructure] intends, a round would last about 1,525 s. The 16 generating GPUs would then wait for almost two thirds of the time, but they are few. Of all 256 GPUs, 94% of the time would be used. The report does not show whether the run reached this. It performed 75 updates [Lambert et al. 2024a, Section 8.1 Scaling Tülu 3 Recipe to Llama 3.1 405B] in 46 hours [Lambert et al. 2024a, Section 6.3 RLVR Infrastructure], or about 2,200 s for each if the 46 hours contain nothing else. This is roughly as long as a round in turns. With complete overlap, the updates would take only 32 of the 46 hours. The report mentions timeouts, problems of synchronisation, and restarts [Lambert et al. 2024a, Section 8.1 Scaling Tülu 3 Recipe to Llama 3.1 405B], but it does not say how much time they took. The rest may therefore be lost time or missing overlap.

> **Calculation.** Time of an update in Tülu 3 405B: 46 h × 3,600 s ÷ 75 = 2,208 s; With complete overlap: 75 × 1,525 s ÷ 3,600 = 32 h

> **Calculation.** A round of Tülu 3 405B: Work: 16 × 550 + 240 × 1,500 = 368,800 GPU-seconds; In turns: 550 + 25 + 1,500 = 2,075 s × 256 GPUs = 531,200, of which 69% is used; Overlapped: 1,525 s × 256 = 390,400, of which 94% is used; The generating GPUs work 550 of 1,525 s, 36%

By the rule of proportion, generation would need only 6 of the 256 GPUs. This is not possible, because one copy of the model with 405 billion parameters occupies 810 GB and thus more than ten H100s.

> **Calculation.** The division in proportion to the work: 8,800 ÷ 368,800 = 2.4% of 256 GPUs = 6 GPUs; One copy: 405 billion × 2 bytes = 810 GB ÷ 80 GB = 10.1 H100s, without caches

Two lessons follow. First, a small pool may wait without much loss, whereas a waiting large pool is expensive. Second, pools can grow only by whole copies of the model, or by whole servers.

The large share of training in Tülu 3 405B is surprising, since a token cost more to generate than to train on in the estimate of §1. The report does not explain it, but its numbers indicate the main cause (our inference). Each update used 1,856 answers [Lambert et al. 2024a, Table 34] of at most 1,024 tokens [Lambert et al. 2024a, Table 34] to questions of at most 2,048 [Lambert et al. 2024a, Table 34]. Training therefore cost at least 63 GPU-milliseconds for each token. The estimate of §1 gives 4.9 for a model of this size. The method also needs a fixed reference model [Lambert et al. 2024a, Section 6.3 RLVR Infrastructure], which processes every token once more, and the old probabilities may require another forward pass. If both run on the training GPUs, the estimate rises to 8.2. The training took about eight times as long and used at most 7% of the peak rate, not half of it. Generation cost at least 4.6 GPU-milliseconds for each token, which is within the range of the estimate. The training was thus unusually slow, and the generation was not unusually cheap. The report itself describes the training as the longest part of a round, and it used a small value model of 8B parameters to reduce the cost.

> **Calculation.** Cost of a token in Tülu 3 405B: Estimate of §1 for 405 billion parameters: 0.85 × 405 ÷ 70 = 4.9 GPU-ms for training, 1.71 × 405 ÷ 70 = 9.9 for generation in a batch of 32, and 0.71 × 405 ÷ 70 = 4.1 in a batch of 134; With two more forward passes, 10 operations for each parameter and not 6: 4.9 × 10 ÷ 6 = 8.2 GPU-ms; Training: 360,000 GPU-seconds ÷ (1,856 × 3,072 tokens) = 63 GPU-ms, or 8 times 8.2; Share of the peak rate: 10 × 405 billion ÷ (63 ms × 989 TFLOP/s) = 6.5%; Generation: 8,800 GPU-seconds ÷ (1,856 × 1,024 tokens) = 4.6 GPU-ms

In a run of Olmo 3 with much longer answers, a step took 1,000 s, as long as the generation, while the training beside it took only 125 s [Olmo Team 2025 (Olmo 3), Section 4.4 Reinforcement Learning with OlmoRL : The Cherry on Top, ‘Fully asynchronous t…], so the training GPUs waited for most of the time. The published runs of 2026 whose division is known give the larger part of their accelerators to generation, between about 58 and 84% (box below). Since the answers become longer or shorter during a run, the division has to be adjusted from time to time.

Published divisions between generation and training

The shares are calculated from the numbers in the reports. They cannot be compared as a measure of quality, since the models, the tasks, and the accelerators differ.

| Run                                            | Share that generates | Numbers in the report                                                                                                                                                                                                                                                                                                                                    |
|:-----------------------------------------------|---------------------:|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Tülu 3 405B (2024)                             |                   6% | 16 of 256 GPUs                                                                                                                                                                                                                                                                                                                                           |
| PipelineRL, 7B (2025)                          |                  38% | 48 of 128 [Piché et al. 2025, Section 5 Experiments, ‘Experimental setup’]                                                                                                                                                                                                                                                                               |
| INTELLECT-4 (2026)                             |                  58% | 264 and 192 [Intellect et al. 2026, Section 2.1 Training and Evaluation ( prime-rl ), ‘2.1.1 The Asynchronous RL Loop’]                                                                                                                                                                                                                                  |
| Olmo 3 Think 32B (2025) (Morrison et al. 2026) |                  71% | 68,500 [Morrison et al. 2026, Table 4] of 95,900 GPU-hours. For Instruct 32B, both programs received equal GPU-hours [Morrison et al. 2026, Section 4.2 The cost of thinking, ‘The RLVR generator dominates’], but the generating one used 4.7 times the energy [Morrison et al. 2026, Section 4.2 The cost of thinking, ‘The RLVR generator dominates’] |
| Mistral Large 4 (2026)                         |                  71% | 1 to 2.5 [Mistral Large 4, Section 4.3.1 Async rollout infrastructure], training to generation                                                                                                                                                                                                                                                           |
| AReaL (2025)                                   |                  75% | three quarters [Fu et al. 2025a, Section 7.1 Experiment Setup]                                                                                                                                                                                                                                                                                           |
| Beam (2026)                                    |            80 to 84% | 3.9 to 1 up to 5.4 to 1 [Team et al. 2026c, Section 6.3 Compute Fleet and Workload Placement, ‘GPU Training and Inference’], generation to training                                                                                                                                                                                                      |
| MAI-Thinking-1 (2026)                          |                  84% | 4,096 of 4,864 [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 3.6.4 Router and Inference]                                                                                                                                                                                                                                                    |

The sources are the reports on these systems (Lambert et al. 2024a) (Piché et al. 2025) (Intellect et al. 2026) (Mistral Large 4) (Fu et al. 2025a) (Team et al. 2026c) (MAI-Thinking-1: Building a Hill-Climbing Machine).

A share is not always meant to balance the pools. Microsoft gives the training program more GPUs than it needs [RL infrastructure at Microsoft AI, ¶143], so that complete answers do not wait and increase their lag (§3). It accepts that these GPUs are partly idle [RL infrastructure at Microsoft AI, ¶143].

**To remember.** Do not copy a division from another run. Measure the time of both programs on your own questions and calculate it.

The division as a formula

Let $W_{\mathrm{gen}}$ and $W_{\mathrm{tr}}$ be the work of the two programs in one round, in accelerator-seconds with all places used, $G$ the number of accelerators, and $f$ the share that generates. An asynchronous round takes

$$
T_{\mathrm{async}} = \max\Big(\frac{W_{\mathrm{gen}}}{f\,G},\ \frac{W_{\mathrm{tr}}}{(1-f)\,G}\Big).
$$

It is shortest when both terms are equal, at $f = W_{\mathrm{gen}} / (W_{\mathrm{gen}} + W_{\mathrm{tr}})$. If the programs take turns on all accelerators and only a share $u$ of the places is used during generation, the round takes

$$
T_{\mathrm{turns}} = \frac{W_{\mathrm{gen}}}{u\,G} + \frac{W_{\mathrm{tr}}}{G}.
$$

With $W_{\mathrm{gen}} = W_{\mathrm{tr}} = 16$, $G = 4$, and $u = 0.4$, the two formulas give 8 s and 14 s, as in §1. If all answers are equally long, $u = 1$ and both give 8 s. The second pool is then of no use, except if it allows cheaper hardware or avoids the change of role.

**To remember.** The gain from two pools comes almost entirely from the places that would otherwise be unused, and not from the division itself.

**To remember.** Give each pool a share of the accelerators in proportion to its share of the work, in whole copies of the model. If the pools cannot be balanced, let the smaller one wait.

### Choosing between them

The developers of StreamRL compared both arrangements with the same model of 72B parameters, the same questions, and a long tail of lengths up to 20,000 tokens. The base is their own system on shared accelerators. A better distribution of the long answers alone gave 1.08 times [Zhong et al. 2025, Table 3] its throughput. With this distribution, separate pools whose work partly overlaps reached 1.23 times [Zhong et al. 2025, Table 3], and separate pools with a lag of one 1.48 times [Zhong et al. 2025, Table 3]. The lengths were prescribed, so the test measured throughput and not learning. Whether the model reaches the same accuracy in each arrangement after equal time remains open.

The authors of HybridFlow examined another division. The trained model generated and trained on the same GPUs in every case, and only the further models of the loop, such as the reward model, were placed elsewhere. They worked with all answers forced to 1,024 tokens [Sheng et al. 2024, 8.1. Experimental Setup], so without a long tail and without asynchrony. Up to 64 GPUs, sharing was fastest. With 96 to 128 GPUs and 34B models, a division into two sets of models was better [Sheng et al. 2024, 8.3. Model Placement]. The reason is that a batch of fixed size no longer fills so many accelerators.

From these results and the calculations above, we derive a rule of thumb. Sharing is suitable for a few servers and for answers of similar length, because it is simple and has no pool that waits. Separate pools are suitable if a few answers are much longer than the others, if the change of role takes a large part of the round, or if generation can use other hardware than training.

#### Searching for a plan automatically (research level)

ReaL extends the change of role to every model in the loop. Methods with a reward model and a value model perform six different computations in each round, and ReaL gives each its own set of accelerators and its own arrangement. A search over a cost model selects the plan. Its authors report at most 3.58 times the throughput of the compared systems [Mei et al. 2024, Section 8.1 Comparison with Baselines], for models of 7B to 70B on up to 128 H100s. All answers had the maximum length [Mei et al. 2024, Appendix A Experiment Details]. The authors state that the method requires predictable computations [Mei et al. 2024, Section 7 Discussions], which long tails and tools do not offer.

**To remember.** A searched plan is only as good as its prediction of the durations. Answers of unknown length are the case that is most difficult to predict.

## 3. Lag

**In short.** The lag of a token grows while its answer is completed, while the answer waits for the others to the same question, and while the group waits for the training program. A scheduler can limit it by starting fewer answers, by discarding old ones, or by finishing the last ones faster, and each limit has a price. In controlled comparisons with small models, a lag of up to about eight versions cost little accuracy with a suitable correction, whereas unlimited lag or a less suitable correction cost more. For the large runs of 2026, the cost is not known, because none was compared with a run without lag.

Overlapping the two programs shortened the round in §1 and raised the lag. A team that runs such a job has to know which waits increase the lag, which of them it can influence, and how much lag the training tolerates.

### Where the lag comes from

A token starts to age at the moment it is written. Until it is used, the training program continues to produce new versions. Four periods contribute.

1.  *The generating program already works with old weights.* If new weights arrive only after every fourth update, a token can have a lag of up to three versions when it is written.
2.  *The answer is completed.* The first tokens of a long answer wait for its last ones.
3.  *The group is completed.* In methods that compare the answers to the same question with each other (see Lecture 6.3 §1), an answer can be used only when all others of its group have ended.
4.  *The group waits for the training program.*

Microsoft’s report on its system Rocket expresses this as an estimate. If the updates follow one another at a constant pace, the lag is approximately the lag of the generating program plus the waiting time divided by the time between two updates [RL infrastructure at Microsoft AI, ¶137]. In the group of rollouts that the report shows, the fastest one waited 7.6 hours for the slowest [RL infrastructure at Microsoft AI, ¶143], but the complete group waited only 12 seconds for the training program [RL infrastructure at Microsoft AI, ¶143]. Reflection also found for Beam that differences between rollouts of the same group were the largest part of the lag [Team et al. 2026c, Section 4.4 RL Infrastructure, ‘Understanding Policy Staleness’]. In both reports, the long tail thus returns in another form. It no longer keeps accelerators waiting, but it makes finished answers old.

Microsoft derives a consequence that is easily overlooked. In a job limited by generation, more generating accelerators can *increase* the lag [RL infrastructure at Microsoft AI, ¶143] if the batch remains the same. If the training program was waiting for answers, it now performs its updates more often, while a long answer takes as long as before. If the time between two updates is halved, the second part of the lag doubles.

**To remember.** Lag ≈ versions missing at the time of writing + waiting time ÷ time between two updates. Long answers and incomplete groups usually contribute more than the transfer of the weights.

### Limiting the lag

Three kinds of rules are in use. A system can *start* fewer answers, *discard* old ones, or *finish* the last ones sooner.

**Starting fewer answers.** In AReaL, a parameter sets the largest lag that is permitted [Fu et al. 2025a, Section 5.1 Staleness-Aware Training]. A new answer may start only if generation is at most this number of rounds ahead of training (Fu et al. 2025a).

With a limit of one round in the small example, the third question may start only when version 1 exists, at second 18. Both generating accelerators therefore wait from second 16 to second 18, and similar gaps follow later. The average round takes 9 s instead of 8, and no token has a lag above 1. In larger batches, a single very long answer can still exceed the limit if the training continues without it. With a limit of zero, the two pools take turns, and the round takes 18 s.

> **Calculation.** The asynchronous schedule with a limit of one round: Training starts at 18, 28, 36, 46, 54, and 64 s; Two rounds take 18 s, so one takes 9 s on average; Limit 0: the third question waits for version 2, 10 + 8 = 18 s for each round

**Discarding old answers.** INTELLECT-4 drops every rollout that was started more than 64 updates earlier [Intellect et al. 2026, Section 2.1 Training and Evaluation ( prime-rl ), ‘2.1.1 The Asynchronous RL Loop’]. The accelerator time spent on it is lost. Moreover, long answers are discarded more often than short ones, so a narrow limit changes what the model learns from (our inference).

**Finishing sooner.** A system can give running answers priority over new ones, as Rocket does, or generate the last ones faster. In MiniMax’s system, the last answers move to an engine for a few requests at high speed. The company reports that, for long tasks of agents, the generation of a round became 1.2 to 1.3 times faster [MiniMax 2026, Forge V2.0, Eliminating the Rollout Long Tail with Semi-Async + Fast MegaEngine]. Alternatively, a round ends after a fixed number of tokens, and unfinished answers are stored and continued in the next round [Kimi Team 2025 (Kimi k1.5), Section 2.6 RL Infrastructure, ‘2.6.2 Partial Rollouts for Long CoT RL’]. Kimi k1.5 introduced this for a schedule in turns, under the name *partial rollouts* (Kimi Team 2025 (Kimi k1.5)). In the simulation of Figure 2, a limit of 8,192 tokens raises the used places from 20 to 54%, with a largest lag of 3.

**To remember.** A strict limit on the lag brings back the waiting of §1. Choose it together with the lengths of the answers, and count the discarded ones.

Rules of published systems

The numbers count different things. An update of the weights, a transfer to the generating program, and a round are the same only if the weights are sent after every update.

| System                                                                             | Rule                                                                                                                                                                                                                                                                                                                                                      |
|:-----------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| INTELLECT-4 (Intellect et al. 2026)                                                | discarded if started more than 64 updates earlier [Intellect et al. 2026, Section 2.1 Training and Evaluation ( prime-rl ), ‘2.1.1 The Asynchronous RL Loop’]                                                                                                                                                                                             |
| MAI-Thinking-1 (MAI-Thinking-1: Building a Hill-Climbing Machine)                  | discarded beyond 8 transfers, which are 40 updates [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 3.1.5 Hyperparameters]                                                                                                                                                                                                                      |
| Beam (Team et al. 2026c)                                                           | no fixed limit for a token [Team et al. 2026c, Section 4.4 RL Infrastructure, ‘Control Service’], a deadline for each kind of task, five versions on average                                                                                                                                                                                              |
| DeepSeek-V4.1-Flash (DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compress) | limit on the share of old data [DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compress, 5.2.2. Mitigating Length Bias and Off-Policy Effects], value not stated. In addition, tokens that are too old do not count in the loss [DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compress, 5.2.2. Mitigating Length Bias and Off-Policy Effects] |
| MiniMax-M4 (MiniMax et al. 2026)                                                   | new questions only within a window after the oldest unfinished group [MiniMax et al. 2026, Section 6.4 Forge: Robust and High-Efficiency Post-Training Infrastructure, ‘Fast-Lane Se…]                                                                                                                                                                    |
| Mistral Large 4 (Mistral Large 4)                                                  | no fixed limit stated, but the number of running rollouts adapts to the load [Mistral Large 4, Section 4.3.1 Async rollout infrastructure], six updates on average [Mistral Large 4, Section 4.4.2 Train-inference mismatch]. The longest rollout lasted about 37 hours and 136 updates [Mistral Large 4, Section 4.3.1 Async rollout infrastructure]     |

None of these reports compares its rule with another one.

**To remember.** Before comparing two limits, convert both into updates of the weights.

Answers that fail, and the mean of the group

A rollout can fail without a result, for example because its environment has crashed (see Lecture 6.4 §4). A repetition may end long after the other members of the group. Rocket therefore drops the failed rollout and does not hold back the group [RL infrastructure at Microsoft AI, ¶143]. Its authors add that this can add noise or a bias to the comparison within the group [RL infrastructure at Microsoft AI, ¶143].

An example shows the bias. Of eight answers, four are right (score 1) and four wrong (score 0), so the mean is 0.50. If two of the wrong ones crash and are dropped, the mean of the remaining six is 0.67. A right answer now lies only 0.33 above the mean and not 0.50. If the model itself caused the crashes, it never learns from them.

> **Calculation.** Two dropped answers: Before: 4 ÷ 8 = 0.50, distance of a right answer 1 − 0.50 = 0.50; After: 4 ÷ 6 = 0.67, distance 1 − 0.67 = 0.33

**To remember.** Count the dropped answers by cause. If the model can cause a failure, dropping it hides a mistake from the training.

The cache of an unfinished answer after an update

When new weights arrive in the middle of an answer, its key-value cache still contains results of the old ones. A system can keep the cache or compute it again. For the 70B model on four H100s, a new computation for a context of 3,840 tokens takes at least 136 ms (see Lecture 7.1 §1), and it is needed for every unfinished answer.

AReaL computes the cache again, and PipelineRL keeps it. The authors of PipelineRL found only slightly higher divergence [Piché et al. 2025, Section 5.1 Impact of in-flight weight updates on on-policyness] with the old cache, in a test with a 7B model and short sequences. The large systems of 2026 also differ. MiniMax-M4 computes it again [MiniMax et al. 2026, Section 6.4 Forge: Robust and High-Efficiency Post-Training Infrastructure, ‘Execution Ti…] at the start of each round. Mistral Large 4 keeps it [Mistral Large 4, Section 4.4.1 RL algorithm]. INTELLECT-4 keeps it but limits its age to 64 updates [Intellect et al. 2026, Section 3.4 Reinforcement Learning, ‘Router replay and high-staleness stability’]. These reports do not measure the effect of the choice on learning.

**To remember.** If the cache is kept, the version number alone no longer describes how a token was produced. Record its probability at the time of writing.

### What lag costs

The correction for old answers belongs to Lecture 6.3 (its §2 explains the ratio of the probabilities). For the scheduler, the question is how much lag the training tolerates. Three comparisons with a run without lag give a first answer.

| Model and setting                                                     | Lag                                                                                     | Result, compared with no lag                                                                             |
|:----------------------------------------------------------------------|:----------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------|
| 32B, one internal dataset (Zhong et al. 2025)                         | 1                                                                                       | the curves of the reward closely match [Zhong et al. 2025, 7.4. Algorithmic Behavior of Asynchronous RL] |
| 1.5B, mathematics, with correction (Fu et al. 2025a)                  | limit of 8                                                                              | 41.0 instead of 42.0% on AIME24 [Fu et al. 2025a, Table 2]                                               |
| the same, with the usual clipped update (Fu et al. 2025a)             | limit of 4                                                                              | 23.3 instead of 42.0% [Fu et al. 2025a, Table 2]                                                         |
| 1.5B, mathematics, exact correction (REINFORCE Zero (Hu et al. 2026)) | set to 8, measured about 10.5 [REINFORCE Zero (Hu et al. 2026), 6.1. Reasoning quality] | mean of five tests 48.5 instead of 48.9% [REINFORCE Zero (Hu et al. 2026), 6.1. Reasoning quality]       |

The second and third rows belong to the same study. They indicate that up to a limit of 8 the correction matters more than the lag itself. With a larger limit, the corrected update lost accuracy on AIME24 as well: it reached 38.7% [Fu et al. 2025a, Table 2] with a limit of 16, although three other tests hardly changed, and only 36.9% [Fu et al. 2025a, Table 2] without any limit, where all four tests fell. In the study of the last row, four other methods that also correct for lag reached 44.6 to 47.5% [REINFORCE Zero (Hu et al. 2026), 6.1. Reasoning quality] at a lag of only 2. The authors of the best method carried out this comparison themselves. The kind of correction therefore matters as well. AReaL’s study used one run for each setting [Fu et al. 2025a, NeurIPS Paper Checklist], and its results with the usual update do not fall steadily, since a limit of 8 gave 35.7%. The size of the damage is therefore uncertain.

How much lag is tolerable also depends on the size of each update. In a study with models of 1B and 3B parameters and no correction beyond the usual clipped update, the largest stable learning rate was approximately inversely proportional to the interval between two transfers of the weights [Song et al. 2026, Abstract]. In that setting, twice the interval requires about half the learning rate. A team that adds accelerators, and thus changes the lag, may have to change the learning rate as well.

The large runs of 2026 show that models with hundreds of billions of parameters can be trained with an average lag of five [Team et al. 2026c, Section 4.1 Agentic Expert, ‘Training stability’] or six versions. They do not show what the lag cost, because no run without it was reported. A second difference between the two programs remains even at a lag of zero. They compute slightly different probabilities from the same weights, which is the subject of Lecture 6.6.

**To remember.** Moderate lag cost little in small models with a suitable correction, but not with every correction. Measure the lag of each token, and change the limit and the learning rate together.

#### AReaL’s objective for old answers (research level)

A clipped update (see Lecture 6.3 §2) restrains the new policy from moving far from the one that wrote the answer. If the answer is old, this restraint pulls the model back towards an old version. AReaL separates two roles. The *behaviour policy* $\pi_{\mathrm{behav}}$ wrote the token, and the *proximal policy* $\pi_{\mathrm{prox}}$, the weights before the present update [Fu et al. 2025a, Section 5.2 Decoupled PPO Objective], is the centre of the limit. For a token $o_t$ with advantage $\hat A_t$, the term of the objective is

$$
\frac{\pi_{\mathrm{prox}}(o_t)}{\pi_{\mathrm{behav}}(o_t)}\,
\min\big(r_t \hat A_t,\ \mathrm{clip}(r_t, 1-\varepsilon, 1+\varepsilon)\,\hat A_t\big),
$$

with $r_t = \pi_\theta(o_t)/\pi_{\mathrm{prox}}(o_t)$, all probabilities conditional on the preceding tokens (Fu et al. 2025a). The first factor corrects for the old version, and the limit applies only to the present step. It requires the recorded probability $\pi_{\mathrm{behav}}(o_t)$ and one additional forward pass for $\pi_{\mathrm{prox}}(o_t)$. The table above contains the results with and without this change.

**To remember.** Two reference policies are needed when answers are old: the one that wrote them, for the correction, and a recent one, for the limit on the step.

## 4. Transfer of the weights

**In short.** After an update, the generating program needs two bytes for each parameter, 140 GB for the 70B model. How long the transfer takes depends on the network cards that the bytes pass. Through a single card it takes at least 2.8 s. Through all eight cards of each server it takes at least 0.35 s, provided that the receiving servers pass the parts on to each other. Measured transfers take longer, mostly because one GPU collects the weights or because the generating program has to be stopped first. Each server must use a version only when it is complete.

Separate pools avoid the change of role, but the new weights have to travel from one pool to the other. In the reports used in this lecture, this takes between a few seconds and about a minute and a half within one cluster, while a round takes several minutes or longer. Between two regions, a complete transfer through storage took 750 s (box below). The transfer becomes relevant if the weights are sent after each of many short updates, or if the generating program has to stand still meanwhile. An estimate shows which case applies.

### Size and frequency

Only the weights are sent. The gradients and the state of the optimiser remain with the training program. In a format of 16 bits, the 70B model occupies 140 GB, one eighth of its training state. In 8 bits it would be half of this.

The weights are sent once for each round, or after every few updates. A transfer that is made less often costs less but adds to the lag, as §3 showed.

For Tülu 3 70B, the report gives 400,000 answers in total and 640 for each update [Lambert et al. 2024a, Section 6.4 Final Experimental Results]. If the 60 hours cover all of them, there are 625 updates of 346 s each.

> **Calculation.** Time of an update in Tülu 3 70B: 400,000 ÷ 640 = 625 updates; 60 h × 3,600 s ÷ 625 = 346 s

**To remember.** A transfer carries the weights and nothing else. Compare its duration with the time between two transfers.

### Path and time

Lecture 4.1 distinguishes two cases, which differ by a factor of eight on H100 servers. If all GPUs of a server take part in an exchange, its eight network cards together carry about 400 GB/s. If only one GPU of each server takes part, it has only its own card with 50 GB/s (see Lecture 4.1, section “Which bandwidth counts”). For the transfer of weights, the first question is therefore how many cards the bytes can use.

Let the 48 GPUs of the example be six servers with eight H100s each. Two servers train, which is enough for the training state of 1.12 TB. Four generate, each with two copies of the model on four GPUs. The report does not state the division, so this one is ours. All times are lower bounds at the rated bandwidth. They also assume that every receiver can obtain exactly the bytes it needs, although the training program divides the weights over 16 GPUs and each copy over four. The conversion between the two layouts is not counted.

**One card for everything (broadcast).** One training GPU collects the weights and sends them once, and the receivers forward them to each other (a broadcast). All 140 GB pass its card, which takes 2.8 s. If it sent a separate copy to each of the eight receivers, it would need eight times as long.

**Each copy fetches its own weights.** Each of the 32 generating GPUs needs a quarter of the weights, 35 GB, and reads it through its own card in 0.7 s. Eight copies need 1,120 GB together, however, and the two training servers can send only 800 GB/s. The transfer takes 1.4 s, and its limit is the sender.

**One copy for each server.** The two copies in a server need the same bytes. If the cards share one copy and the GPUs exchange the parts inside the server, only 140 GB enter each server. This takes 0.35 s on the receiving side. The training servers have to send four copies, 560 GB, in 0.7 s.

**One copy for each server, passed on (forwarding).** The training servers send the weights only once, and the generating servers forward the parts to each other while they receive them. Now no server receives more than 140 GB. The sending side is no longer the limit, because each generating server forwards only about 105 GB. The time approaches 0.35 s.

> **Calculation.** Four paths for 140 GB: One card: 140 ÷ 50 = 2.8 s; Own copies: 35 ÷ 50 = 0.7 s to receive, 8 × 140 = 1,120 GB ÷ (2 × 400) = 1.4 s to send; One copy for each server: 140 ÷ 400 = 0.35 s to receive, 4 × 140 = 560 GB ÷ 800 = 0.7 s to send; Passed on: 140 ÷ 400 = 0.35 s

| Path                                | Bytes that enter a generating server | Limit                         | Time, lower bound |
|:------------------------------------|-------------------------------------:|:------------------------------|------------------:|
| One card for everything, broadcast  |                               140 GB | the card of one GPU           |             2.8 s |
| Each copy fetches its own weights   |                               280 GB | cards of the training servers |             1.4 s |
| One copy for each server            |                               140 GB | cards of the training servers |             0.7 s |
| One copy for each server, passed on |                               140 GB | cards of the receiving server |            0.35 s |

The same bytes take between 0.35 and 2.8 s. With 40 generating servers instead of four, the second and the third path would take ten times as long, because the training servers still send every copy. The last path would hardly change. For this reason, Rocket sends the weights in two stages, first to selected copies and from these to the others [RL infrastructure at Microsoft AI, ¶139].

In the example, even 2.8 s are less than 1% of an update. A faster path is worth its effort only if the model is larger, the updates are shorter, or the generation stands still during the transfer.

**To remember.** Time of a transfer = bytes ÷ bandwidth of the narrowest part of the path. Check three parts: the sending servers, the cards of a receiving server, and any single GPU through which all bytes pass.

### Why measured transfers take longer

| Transfer                                                              |  Weights |                                                             Measured | One card of 50 GB/s | All cards of the receiving servers |
|:----------------------------------------------------------------------|---------:|---------------------------------------------------------------------:|--------------------:|-----------------------------------:|
| Tülu 3 405B, to 2 servers (Lambert et al. 2024a)                      |   810 GB |                                                                 25 s |                16 s |                              1.0 s |
| GLM-5.2, collected on one GPU (Prime Intellect 2026, weight transfer) | 1,600 GB |     86 s [Prime Intellect 2026, weight transfer, End-to-end results] |                32 s |                              1.0 s |
| GLM-5.2, each GPU reads its own part                                  | 1,600 GB | 3.9 s [Prime Intellect 2026, weight transfer, Let’s sync every step] |        not the path |                              1.0 s |

The last two columns are our lower bounds. They assume 16-bit weights and, for Tülu 3, the network of the example. The measurements for GLM-5.2 come from the developers of the library prime-rl, on servers with eight cards of 50 GB/s [Prime Intellect 2026, weight transfer, End-to-end results].

> **Calculation.** Lower bounds for the measured transfers: Tülu 3 405B: 405 billion × 2 bytes = 810 GB, assumed. One card: 810 ÷ 50 = 16 s; Its 16 generating GPUs are two servers, and each needs half: 405 ÷ 400 = 1.0 s; GLM-5.2: 1,600 ÷ 50 = 32 s. Four receiving servers, each needs a quarter: 400 ÷ 400 = 1.0 s

Three causes separate the measurements from the bounds.

- **One GPU on the path.** In the first two rows, the times lie above the bound for a single card and far above the one for all cards. For GLM-5.2, the report confirms that one GPU collected each layer and sent it to the others [Prime Intellect 2026, weight transfer, End-to-end results]. When every receiving GPU read its own part instead, the bandwidth of all cards was available. For Tülu 3, the cause is our inference.
- **Another arrangement of the weights.** The two programs store the weights in different shapes and number formats. The conversion takes time, unless it overlaps with the transfer. The parts also do not match exactly, so that some GPUs receive more than they need. In the test, each GPU received about 2.2 times the ideal amount [Prime Intellect 2026, weight transfer, End-to-end results], which raises the bound from 1.0 to 2.2 s.
- **The pause.** The generating program has to stop at a point at which all its GPUs agree. In the test, this agreement was sought at first only every 32 steps and cost 3 to 6 s [Prime Intellect 2026, weight transfer, End-to-end results] of 9.3 s in total [Prime Intellect 2026, weight transfer, End-to-end results]. When it was sought at every step, the total fell to the 3.9 s of the table.

Such differences rarely decide the length of a round. In INTELLECT-4, a transfer took about 43 s [Intellect et al. 2026, Section 2.1 Training and Evaluation ( prime-rl ), ‘Pausing without dropping sessions’], but with 1,130 updates in about 9.5 days [Intellect et al. 2026, Section 3.4 Reinforcement Learning], an update took about 726 s, so the transfer accounted for 6%.

> **Calculation.** INTELLECT-4: 9.5 days × 86,400 s ÷ 1,130 updates = 726 s; 43 ÷ 726 = 6%

**To remember.** If a transfer takes about as long as one card needs for all weights, look for the GPU through which everything passes. If it is much shorter than a round, optimise something else.

Sending only the weights that have changed

In 16 bits, most weights do not change in a single update. The usual format BF16 has fewer than three significant decimal digits. An update that changes a weight in the fifth digit is kept in the 32-bit copy of the training program but does not appear in the 16-bit one. In reinforcement learning with models of 0.5B to 7B parameters, about 99% of the changes in one update were invisible in BF16 [Miahi and Belilovsky 2026, Abstract]. A training program can therefore send the changed values with their positions, and the receiver still obtains the exact weights.

This is useful if the connection is slow. NVIDIA tested it between two regions of a cloud, for a model of 120B parameters. The authors set the share of changed values to 3%. In their own measurements of real updates with models of 30B and 235B parameters, it was about 2% [Jiang et al. 2026e, Section 8.2 Speedups of 7.0–99.5 × times over three systems]. An update took 24.5 s for 5.9 GB [Jiang et al. 2026e, Table 3], compared with 750 s for the full 247 GB [Jiang et al. 2026e, Table 3] over the same storage service. Inside a cluster, the full transfer already takes seconds, and less can be gained.

**To remember.** Across a slow connection, send only what has changed. The smaller the learning rate and the fewer bits a weight has, the less this is.

Other paths: storage, a relay, and slow connections

- **Shared storage.** The training program writes a file, and the generating program reads it. AReaL is described in this way [Fu et al. 2025a, Section 4.1 System Overview]. The two programs need no common group of processes, but every version passes the storage system.
- **A relay.** In the training of INTELLECT-3, a process on a CPU passed the weights on [Prime Intellect 2025 (INTELLECT-3), Section 2.1 prime-rl: A Framework for Asynchronous Reinforcement Learning at Scale, ‘2.1.…] from the training to the generating program.
- **Between data centres.** StreamRL sends one copy over the slow connection and distributes it on the other side. For a model of 72B parameters and a link of 80 Gb/s, the authors report less than 10 s [Zhong et al. 2025, 7.3. Cross-Datacenter and Heterogeneity]. Weights in 16 bits would need at least 14.4 s. The paper does not explain the difference. Weights in 8 bits would need 7.2 s and agree with the statement, but no format is given, and the test between the data centres used a model of 7B parameters. [Calculation: A slow connection: 72 billion × 2 bytes = 144 GB; 80 Gb/s = 10 GB/s, so 14.4 s]

**To remember.** The path through storage is the simplest and often the slowest. It also keeps a copy of each version, which helps after a fault (§5).

### A complete version

A transfer consists of many parts, and the generating program must not compute with some old and some new ones. In INTELLECT-4, the transfer starts only when every engine has confirmed that it has stopped [Intellect et al. 2026, Section 2.1 Training and Evaluation ( prime-rl ), ‘Pausing without dropping sessions’]. Another solution is to receive the new weights in a second place in memory while the generation continues, and to switch when they are complete. This shortens the pause but requires memory for both.

A complete answer may still contain parts from several versions, as §1 showed. For each token, the system therefore records the version and the probability that the generating program assigned to it. The training program needs this probability for the correction. If the version is known but the probability was not recorded, it would have to be computed again with the old weights.

**To remember.** Switch to new weights only when all parts have arrived, and store the version and the probability with every token.

## 5. Faults and recovery

**In short.** A restart of the whole job discards all unfinished answers and biases the first batches after it. The published systems therefore restart only the program that has failed. The two programs differ in what they need. A generating program has to return to the *newest* weights, and a training program to its last checkpoint, which is *older* than the weights already in use. After a fault of the training program, both have to agree on the version, and the generating program either pauses or accepts more lag.

A pretraining job stops as a whole if one of its accelerators fails, and it resumes from a checkpoint (see Lecture 5.3). For reinforcement learning, this procedure is unnecessarily expensive, because part of the state exists only in unfinished answers and because one program can often continue without the other.

### What a restart of everything loses

MiniMax, which ran dozens of such jobs every day on a cluster of 10,000 accelerators [MiniMax 2026, Forge V2.0, Fault Tolerance and Stability], gives two reasons why faults are harder to handle here than in pretraining. The two programs need different treatment, and the rollouts of agents have often been running for a long time [MiniMax 2026, Forge V2.0, Fault Tolerance and Stability].

A checkpoint of the training program does not contain the unfinished answers. After a restart, all places begin with new questions. According to Reflection, whose model Beam works on long tasks, the first new batch can take more than an hour [Reflection 2026, RL infrastructure with Ray, Making components independently recoverable]. In addition, short answers finish first. The first batches therefore contain mostly short ones, the reward rises, and the policy has not improved [Reflection 2026, RL infrastructure with Ray, Making components independently recoverable].

**To remember.** Treat unfinished answers as part of the state of the job. After a full restart, do not interpret the reward until the long answers have returned.

### Detecting a fault

In pretraining, all accelerators do the same work, so one without activity is suspicious. In reinforcement learning, a generating accelerator can be idle because its answers wait for tools [Chen et al. 2026 (RobustRL), Section 1 Introduction]. A monitor that compares accelerators would report a fault that does not exist. A monitor that reacts only when the whole job stands still has the opposite weakness. The generating program can hide a dead training program for hours [Chen et al. 2026 (RobustRL), Section 1 Introduction], as the authors of the system RobustRL point out.

Each program therefore needs its own signal. For the training program, this is the time since its last update. For the generating program, it is whether each engine answers a test request and whether tokens arrive for the answers that do not wait for a tool.

**To remember.** Judge each program by its own progress. An idle accelerator is a fault in the training program but may be normal in the generating one.

### Recovering each program by itself

**A generating engine fails.** The checkpoint on disk is of no use here, since it holds older weights than those in use [MiniMax 2026, Forge V2.0, Fault Tolerance and Stability]. The engine needs the newest version, which its healthy neighbours have. In MiniMax’s system, a second small process on the same machine keeps the weights in the memory of the accelerator when the engine crashes. A new engine takes them over and serves again after about 7 s, or in less than a minute including the detection [MiniMax 2026, Forge V2.0, Fault Tolerance and Stability]. Its answers continue on other engines from the tokens already written. This helps after a crash of the program. If the accelerator itself is broken, another server has to take over. In MiniMax’s system it loads the weights from a shared store in memory [MiniMax 2026, Forge V2.0, Fault Tolerance and Stability], and in RobustRL from any engine that has the newest version [Chen et al. 2026 (RobustRL), Section 5.2.1 UCX-basedWeight Update].

**The training program fails.** It returns to its last checkpoint and is then older than the engines.

In the example of 70B, let the last checkpoint be version 100 and the version in use 105. The training program loads version 100, while the engines continue to write with 105. If it published version 101 next, the engines would go back by four versions. Two solutions are in use.

1.  *Repeat without publishing.* Reflection stores all completed answers permanently. The training program receives the lost batches again and repeats the updates [Reflection 2026, RL infrastructure with Ray, Making components independently recoverable, ‘Recover the trainer while retaining the res…]. Meanwhile, older versions are not published [Reflection 2026, RL infrastructure with Ray, Making components independently recoverable, ‘Recover the trainer while retaining the res…]. In the example, it publishes again from version 106.
2.  *Save after every update.* RobustRL and MiniMax write a checkpoint in the background in each round, so at most one round is lost [MiniMax 2026, Forge V2.0, Fault Tolerance and Stability]. In pretraining, this would be too expensive (see Lecture 5.2 §2). Here an update takes minutes, and the training stands still for less than 5 s [Chen et al. 2026 (RobustRL), Section 2.3 Opportunity and Challenge] in RobustRL.

**Pause or continue?** While the training program recovers, the generating program can continue. Its answers then become older. At Microsoft, the recovery takes about five minutes [RL infrastructure at Microsoft AI, ¶231], and Rocket starts no new questions in this time. The answers already begun continue, at the cost of possible lag [RL infrastructure at Microsoft AI, ¶231]. Reflection decided differently and pauses the generation, but keeps the state of the answers [Reflection 2026, RL infrastructure with Ray, Making components independently recoverable, ‘Recover the trainer while retaining the res…]. A pause wastes the generating accelerators for some minutes. A continuation uses them, but the answers completed meanwhile have to wait in a queue, and several updates pass before the last of them are used. Neither company reports a comparison.

**Spare servers** are needed in both cases. MiniMax lets them generate answers with low priority until they are needed [MiniMax 2026, Forge V2.0, Fault Tolerance and Stability]. This is a possibility that pretraining does not offer, because a generating engine can join or leave at any time.

**To remember.** Restart only the program that has failed. A generating engine takes the newest weights from its neighbours or from a store in memory. A training program repeats its lost updates and publishes nothing until it has passed the version in use.

How much a separate recovery saves

**An estimate by Microsoft.** In 2,490 hours of training, the company counted 88 recoveries of the training program [RL infrastructure at Microsoft AI, ¶209], or one in 28 hours. It estimates that each saved 2 hours [RL infrastructure at Microsoft AI, ¶210] compared with a restart of the job, together 7% of the time [RL infrastructure at Microsoft AI, ¶212]. This is an estimate of the developer and not a comparison of two runs.

> **Calculation.** Savings by the estimate: 2,490 h ÷ 88 = 28 h between two recoveries; 88 × 2 h = 176 h, ÷ 2,490 = 7.1%

**A test with artificial faults.** The authors of RobustRL trained a model of 8B parameters on H20 GPUs and stopped the training program at a random moment in every tenth of the run [Chen et al. 2026 (RobustRL), Section 7.1 Setup]. Compared with a system that restarts the whole job, the training took 8.4 to 17.4% less time [Chen et al. 2026 (RobustRL), Abstract]. The authors call this a stress test with more faults than in production. With few faults, they found no substantial gain [Chen et al. 2026 (RobustRL), Section 8 Discussion and Limitation].

**To remember.** The saving grows with the number of faults and with the length of the answers. A small job with short answers can simply be restarted.

Cases that still require a full restart

- **The coordinator.** One program distributes the questions and collects the results. In Reflection’s system, its failure can still require a restart of the whole job [Reflection 2026, RL infrastructure with Ray, Making components independently recoverable]. Microsoft runs such programs on servers without GPUs, which have been more stable [RL infrastructure at Microsoft AI, ¶236].
- **Too few engines.** If too many generating engines have failed, Rocket restarts the job to obtain new servers [RL infrastructure at Microsoft AI, ¶231].
- **An interrupted agent.** If the program that conducts a rollout fails, the rollout starts again from its first prompt [Reflection 2026, RL infrastructure with Ray, Making components independently recoverable, ‘Recover rollout actors and inference instan…] at Reflection, although the job continues.

**To remember.** List the programs whose failure stops the whole job, and run them on the most reliable servers.

## 6. Reading published speedups

**In short.** The speedups of the published systems were measured by their own developers, against baselines, models, and lengths of answers that they chose. Each number describes one setting. None of them can be used to rank the systems. Before applying one, ask what the baseline did, how the lengths of the answers were distributed, and whether speed or learning was measured.

Almost every system described in this lecture was published with a speedup. A reader who has to choose a design will want to compare these numbers. The following table shows why this is not possible. All rows are the developers’ own results.

| System and gain                                                                                                                           | Compared with                                                                                                                                                   | Model and hardware                                                           | Held equal                                          |
|:------------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------|:----------------------------------------------------|
| AReaL: 2.77 times shorter training [Fu et al. 2025a, Section 7.2 End-to-End Comparison]                                                   | its own synchronous variant. Against veRL, whose hours were estimated from its throughput [Fu et al. 2025a, Section 7.2 End-to-End Comparison], it is 2.3 times | 1.5B, 16 servers with 8 H800s                                                | number of updates, longest answer. Accuracy similar |
| PipelineRL: about 2 times faster learning [Piché et al. 2025, Section 5 Experiments, ‘PipelineRL learns faster due to higher throughput’] | synchronous training with 32 updates for each round, whose speed was partly estimated [Piché et al. 2025, Section 5 Experiments, ‘Experimental setup’]          | 7B, 128 H100s                                                                | reward that is reached                              |
| StreamRL: 1.30 to 2.66 times the throughput [Zhong et al. 2025, 7.1. End-to-end Experiments], with a lag of 1                             | veRL and its own system on shared accelerators, baseline of the range not stated. Against the latter 1.48 times [Zhong et al. 2025, Table 3] for 72B            | 7B to 72B, 128 H800s                                                         | questions and lengths, up to 20,000 tokens          |
| INTELLECT-3: an update takes less than half the time [Prime Intellect 2025 (INTELLECT-3), Section 3.3 Reinforcement Learning]             | the same system without updates during generation                                                                                                               | a mixture of experts with more than 100B parameters, 60 servers with 8 H200s | model, tasks, and division                          |
| HybridFlow: 1.53 to 20.57 times the throughput [Sheng et al. 2024, Abstract]                                                              | three other systems of 2024                                                                                                                                     | 7B to 70B, up to 128 A100s                                                   | all answers 1,024 tokens long                       |

The rows differ in every column, and three questions help to read them.

**What did the baseline do?** The gain of AReaL falls from 2.77 to 2.3 if veRL is the baseline. The highest value of HybridFlow was measured against a system whose generation did not use a key-value cache [Sheng et al. 2024, 8.2. End-to-End performance], a weakness that has nothing to do with placement. A comparison of a system with itself, as in the row of INTELLECT-3, isolates one change best.

> **Calculation.** AReaL, 1.5B, hours from its table: Own synchronous variant: 41.0 ÷ 14.8 = 2.77; veRL: 33.6 ÷ 14.8 = 2.27

**How long were the answers?** By §1, the gain of asynchrony is determined by the long tail. If all answers are equally long, it almost disappears. The authors of PipelineRL expect only a limited gain in this case [Piché et al. 2025, Section 7 Conclusion and Discussion, ‘Limitations’]. A gain that was measured with one distribution of lengths does not apply to another.

**Was speed or learning measured?** Throughput counts answers or tokens for each second. Because the lag can reduce the value of each answer, the useful measure is the reward or the accuracy after a certain time. In the table, only AReaL and PipelineRL report it beside the speed for the asynchronous schedule.

The comparison that is missing would run several schedules on the same model, the same questions, and the same cluster, and report the accuracy over time for several runs of each.

**To remember.** Reduce a published speedup to its reason, and calculate whether this reason applies to your own job. For asynchrony, it is the ratio of the mean length to the longest.

The systems and libraries in this lecture

The table orders the systems by the choices of §2 to §4, for readers who meet their names elsewhere. The state is that of the texts read, and libraries change quickly.

| System                                                                     | Accelerators                                   | Schedule                                                                                                    | Path of the weights                                                                                                                                 |
|:---------------------------------------------------------------------------|:-----------------------------------------------|:------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------|
| HybridFlow, veRL (Sheng et al. 2024) (Release v0.10.0 · verl-project/verl) | shared in the paper, now also divided          | in turns in the paper, also asynchronous since then [Release v0.10.0 · verl-project/verl, Breaking Changes] | rearranged in place if shared, written to the generating program if divided [Release v0.10.0 · verl-project/verl, Rollout & Weight Synchronization] |
| Kimi k1.5 (Kimi Team 2025 (Kimi k1.5))                                     | shared                                         | in turns, long answers continued                                                                            | memory of the host and network                                                                                                                      |
| Tülu 3 (Lambert et al. 2024a)                                              | divided                                        | overlapped by design (§2)                                                                                   | sent by the training GPUs                                                                                                                           |
| StreamRL (Zhong et al. 2025)                                               | divided                                        | partly overlapped without lag, or lag of one                                                                | tree of senders                                                                                                                                     |
| AReaL (Fu et al. 2025a)                                                    | divided                                        | asynchronous, limit on the lag                                                                              | shared storage                                                                                                                                      |
| PipelineRL (Piché et al. 2025)                                             | divided                                        | asynchronous, new weights after each update                                                                 | sent by the training GPUs                                                                                                                           |
| prime-rl, for INTELLECT-4 (Intellect et al. 2026)                          | divided                                        | asynchronous, old answers discarded                                                                         | sent by one training GPU [Intellect et al. 2026, Section 2.1 Training and Evaluation ( prime-rl ), ‘Layer-by-layer streaming’]                      |
| Rocket, Microsoft (RL infrastructure at Microsoft AI)                      | divided                                        | asynchronous                                                                                                | in two stages                                                                                                                                       |
| Forge, MiniMax (MiniMax 2026, Forge V2.0)                                  | shared, a small part generates during training | long answers continued                                                                                      | service in the memory of the hosts                                                                                                                  |

**To remember.** Three questions place a new system: shared or divided accelerators, what limits the lag, and which path the weights take.

## 7. Summary

**In short.** A reinforcement-learning job joins a program limited by memory bandwidth with one limited by arithmetic. Long answers decide how long a round takes. Overlap and asynchrony remove the waiting and create a lag, which has to be measured, limited, and corrected.

- **Two programs.** Generation needs many small copies of the model with large batches, and training one large job. A round in turns lasts as long as its longest answer plus the training.
- **The long tail.** The share of used places is the mean length divided by the longest. In the example of 64 answers it is 20%. More accelerators do not shorten the longest answer.
- **Placement.** Shared accelerators have to change their role twice in each round. Separate pools should correspond to the work of the two programs, in whole copies of the model. In StreamRL’s own test, they increased the throughput. In Tülu 3 405B, the updates took about as long as in turns if the reported 46 hours contain nothing else, although the design allows an overlap.
- **Lag.** It consists of the versions missing at the time of writing and of the waiting time divided by the time between two updates. In small models, a lag of up to about eight versions cost little with a suitable correction. Without a limit, and with other corrections, accuracy was lower. For large models, the cost is unknown.
- **Weights.** The time of a transfer follows from the narrowest part of its path. For 140 GB, the lower bound is 2.8 s for a broadcast through one card and 0.35 s if all cards are used and the servers pass the parts on. A measured time near the bound for one card points to a single GPU on the path.
- **Faults.** Restart only the program that has failed, and settle which version is in use before anything is published.

**A procedure for a new job.** (1) Measure the lengths of the answers and the time of both programs for your own questions. (2) Calculate the share of used places. If it is high, begin with a schedule in turns, which has no lag. (3) If it is low, refill the places, divide the accelerators in proportion to the work, and record version and probability of each token. (4) Set a limit on the lag together with the learning rate. (5) Compare with a short run in turns on the same accelerators, by accuracy after equal time. The procedure is our recommendation. It follows from the calculations of this lecture and has not been tested as a whole.

## 8. Open questions

- **How much lag do large models tolerate?** The comparisons with a run without lag used models of 1.5B and 32B parameters, the latter only for a lag of 1. For large mixtures of experts with long tasks, no such comparison was found in the texts read here.
- **Which schedule learns fastest?** Most designs were compared only with a baseline of their authors’ choice. StreamRL compared three arrangements under equal conditions, but only by throughput (§2). A comparison by the accuracy after equal time is missing.
- **How should the pools change during a run?** The answers usually become longer, or shorter after a penalty on length. Beam’s training program was resized to five arrangements [Team et al. 2026c, Section 6.3 Compute Fleet and Workload Placement, ‘GPU Training and Inference’] during its run. When such a change pays is not reported.
- **Pause or continue during a recovery?** Microsoft and Reflection decided differently, and neither has published a measurement.

## 9. Check yourself

**Explain**

1.  Why does a round in turns hardly become shorter if the number of accelerators is doubled?
2.  Why does every token have a lag of 1 if generation and training run side by side?

**Estimate**

3.  Four accelerators write answers of 600, 200, 300, and 100 tokens at 100 tokens a second. Training on 100 tokens takes one accelerator one second. How long is a round in turns, and what share of the accelerator time is spent waiting? How long is an asynchronous round with two accelerators for each program?
4.  A model of 235 billion parameters is sent in 16 bits from four training servers to eight generating servers. Each server has eight cards of 50 GB/s, and each generating server holds one complete copy. Calculate the lower bound for a broadcast through one card, for separate copies to every server, and for a copy that is passed on.
5.  Updates take 6 minutes each. An answer runs for 40 minutes, and its group waits another 20 minutes for the slowest member. What is the approximate lag of its first token, if the generating program always has the newest weights? What does it become if updates take 3 minutes?

**Diagnose**

6.  The generating accelerators are busy for 35% of the time, and complete groups are used within seconds. After each round, new questions begin together. What is the likely cause, and what is not?
7.  After a restart of the whole job, the reward rises and the answers become shorter. The team reports progress. What do you check?

**Decide**

8.  You train on short answers of nearly equal length on four servers. A colleague proposes an asynchronous system because it was 2.8 times faster in a paper. What do you answer?

Answers

1.  The longest answer is written by one copy of the model, one token after another. Additional copies do not accelerate it. Only the training becomes shorter (§1).
2.  The answers of the next round are begun while the training on the present ones is still running, so with the weights before this update. When they are used, one update has been completed (§1).
3.  Generation takes 6 s and training 1,200 ÷ 400 = 3 s, so the round takes 9 s. The work is 12 + 12 = 24 of 36 accelerator-seconds, and 33% is spent waiting. Asynchronously, each program needs 12 ÷ 2 = 6 s (§1).
4.  The weights have 470 GB. One card: 470 ÷ 50 = 9.4 s. Eight copies: 3,760 GB from four servers with 1,600 GB/s take 2.35 s, limited by the senders. Passed on: 470 ÷ 400 = 1.2 s (§4).
5.  The first token waits for 60 minutes, which is about 10 updates. With updates of 3 minutes the lag is about 20, although the answers have not become slower (§3).
6.  The long tail in a schedule with rounds: the places are not refilled, and all wait for the last answer. The training program is not the cause, since it uses complete groups at once. More generating accelerators would not help (§1, §2).
7.  The composition of the batches. After a restart, short answers finish first, and they often have higher rewards. Wait until the long ones have returned, or compare only questions of the same kind (§5).
8.  With equal lengths, almost all places are used, and the main reason for the gain does not apply. The number was measured with long tails and against the authors’ own baseline. A schedule in turns is simpler and has no lag. Measure the lengths and the time of the change of role first (§2, §6).

## 10. Limits of the evidence

**In short.** The small example is invented, the bounds are calculated, and the measured speeds come from the developers. Comparisons with a run without lag exist only for small models or for a lag of one.

- **The examples are calculated.** The times of the small example are invented, and the distribution of lengths in the batch of 64 answers is assumed. They show which quantities matter. The division of the 48 GPUs in §4 is ours as well.
- **The large systems are described by their developers.** This applies to every production run of 2026 in this lecture. None of them was compared with another design at the same size.
- **Several numbers are estimates or tests.** Microsoft’s saving by separate recovery is an estimate, and RobustRL was tested with artificial faults. MiniMax gives times for its recovery without the conditions under which they were measured.
- **The results on lag are few.** AReaL’s comparison has one run for each setting, and for the comparison with exact correction the number of runs is not stated.

Statements without a coloured underline are common engineering knowledge, our own calculations, or conclusions from them.

**To remember.** The mechanisms can be recalculated and are reliable. How much a certain design gains, and what its lag costs, has to be measured for each job.

## Further reading

- Piché et al., *PipelineRL* (2025), §3 to §5: speed of learning as a product, and new weights during generation (Piché et al. 2025).
- Fu et al., *AReaL* (2025), §4, §5, and §7: a limit on the lag, the corrected objective, and a comparison with and without it (Fu et al. 2025a).
- Sheng et al., *HybridFlow* (2024), §2 and §8: the needs of the two programs, and placements compared (Sheng et al. 2024).
- Microsoft AI, *RL infrastructure at Microsoft AI* (2026): the lag of one group of rollouts, step by step (RL infrastructure at Microsoft AI).
- MiniMax, *Forge V2.0* (2026): four mechanisms against faults, and an engine for the last answers (MiniMax 2026, Forge V2.0).
- Prime Intellect, on the transfer of weights (2026): one transfer taken apart from 86 to 3.9 s (Prime Intellect 2026, weight transfer).

## References

- Chen et al. 2026 (RobustRL). RobustRL: Role-based Fault Tolerance System for RL Post-Training. https://www.usenix.org/system/files/osdi26-chen-zhenqian.pdf
- DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compress. DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression. https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/main/DeepSeek_V41_Tech_Report.pdf
- Fu et al. 2025a. AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning. https://arxiv.org/abs/2505.24298
- Hu et al. 2024c. OpenRLHF: An Easy-to-use, Scalable and High-performance RLHF Framework. https://arxiv.org/abs/2405.11143
- Intellect et al. 2026. INTELLECT-4: Technical Report. https://arxiv.org/abs/2612.35428
- Jiang et al. 2026e. NeMo-DCR: Bit-Exact Delta-Compressed Refit for Scalable Agentic RL at Trillion-Parameter Scale. https://arxiv.org/abs/2610.08430
- Kimi Team 2025 (Kimi k1.5). Kimi k1.5: Scaling Reinforcement Learning with LLMs. https://arxiv.org/abs/2501.12599
- Lambert et al. 2024a. Tulu 3: Pushing Frontiers in Open Language Model Post-Training. https://arxiv.org/abs/2411.15124
- MAI-Thinking-1: Building a Hill-Climbing Machine. MAI-Thinking-1: Building a Hill-Climbing Machine. https://microsoft.ai/wp-content/uploads/2026/06/main_20260602_2.pdf
- Mei et al. 2024. ReaL: Efficient RLHF Training of Large Language Models with Parameter Reallocation. https://arxiv.org/abs/2406.14088
- Miahi and Belilovsky 2026. Understanding and Exploiting Weight Update Sparsity for Communication-Efficient Distributed RL. https://arxiv.org/abs/2602.03839
- MiniMax 2026, Forge V2.0. Forge V2.0: Cluster-Scale Agentic RL Systems and Algorithms Behind MiniMax M4. https://www.minimax.io/blog/forge-v2
- MiniMax et al. 2026. MiniMax-M4: Scaling Model Intelligence Under Compute Constraints. https://arxiv.org/abs/2612.11484
- Mistral Large 4. Mistral Large 4. https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/main/assets/technical_report.pdf
- Morrison et al. 2026. The Hidden Cost of Thinking: Energy Use and Environmental Impact of LMs Beyond Pretraining. https://arxiv.org/abs/2605.01158
- Olmo Team 2025 (Olmo 3). Olmo 3. https://arxiv.org/abs/2512.13961
- Piché et al. 2025. PipelineRL: Faster On-policy Reinforcement Learning for Long Sequence Generation. https://arxiv.org/abs/2509.19128
- Prime Intellect 2025 (INTELLECT-3). INTELLECT-3: Technical Report. https://arxiv.org/abs/2512.16144
- Prime Intellect 2026, weight transfer. GLM-5.2 RL weight transfer in 4 seconds using NIXL and ModelExpress. https://www.primeintellect.ai/blog/nixl-modelexpress-weight-transfer
- Reflection 2026, RL infrastructure with Ray. Building and scaling Beam 1.0's RL infrastructure with Ray. https://reflection.ai/blog/scaling-beam-RL-infra-ray
- REINFORCE Zero (Hu et al. 2026). REINFORCE Zero: Kernel Alignment Unlocks Stable Asynchronous RL with Importance Sampling. https://github.com/hijkzzz/REINFORCE-Zero/blob/main/REINFORCE-Zero.pdf
- Release v0.10.0 · verl-project/verl. Release v0.10.0 · verl-project/verl. https://github.com/verl-project/verl/releases/tag/v0.10.0
- RL infrastructure at Microsoft AI. RL infrastructure at Microsoft AI. https://microsoft.ai/news/rl-infrastructure-at-microsoft-ai/
- Sheng et al. 2024. HybridFlow: A Flexible and Efficient RLHF Framework. https://arxiv.org/abs/2409.19256
- Song et al. 2026. Scaling Laws for Collapse in Asynchronous GRPO. https://arxiv.org/abs/2607.01083
- Team et al. 2026c. Beam Model Technical Report. https://arxiv.org/abs/2611.26358
- Wang et al. 2026 (ERNIE 5.0). ERNIE 5.0 Technical Report. https://arxiv.org/abs/2602.04705
- Xi et al. 2026 (Jet-RL). Jet-RL: Enabling On-Policy FP8 Reinforcement Learning with Unified Training and Rollout Precision Flow. https://arxiv.org/abs/2601.14243
- Zhong et al. 2025. StreamRL: Scalable, Heterogeneous, and Elastic RL for LLMs with Disaggregated Stream Generation. https://arxiv.org/abs/2504.15930
