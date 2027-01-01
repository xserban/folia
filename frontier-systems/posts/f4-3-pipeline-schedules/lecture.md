# Pipeline schedules

Source: https://xserban.github.io/folia/frontier-systems/posts/f4-3-pipeline-schedules/ · Version 0.24 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Grattafiori et al. 2024, Table 4], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture follows the training step of a model whose layers are divided over several servers, and shows how the order of the passes determines waiting time and memory. This lecture builds on Lecture 1.1 and on Lectures 4.1 and 4.2.*

## Introduction

A model that is too large for one server has to be divided over several. Lecture 1.1 §4 introduced four ways of doing this. The one treated here is pipeline parallelism, which divides the stack of layers: the first server holds the first group of layers, the second server the next group, and so on. Lecture 1.2 §7 gave the reason for its place between servers. A split inside every layer requires the fastest links, whereas between two groups of layers only the activations at the boundary have to be sent.

This small amount of traffic has two costs of another kind. The first is waiting. A server cannot start before the preceding one has produced its input, so that at the beginning and at the end of every training step some servers are idle. The second is memory. Each server has to store the activations of the data that it has already processed forward, until the backward pass returns to it.

Both costs depend on the order in which each server performs its forward and backward passes. Such an order is called a *pipeline schedule*. By our calculation for the training run used as the example here, the simplest schedules would leave every GPU idle for about a third of each step, and a better one for less than a tenth. The lecture explains where the idle time and the stored activations come from, how three ideas reduce them, and what each idea costs in return.

**Outline.** The background section explains stages and micro-batches and introduces the running example. §1 follows one step of a small pipeline tick by tick, counts the idle time, and derives the formula from the count. §2 to §4 present the three ideas: several thin groups of layers on each server, a backward pass divided into two parts, and a placement that balances the memory. §5 turns to mixtures of experts, in which a second kind of waiting is added. §6 treats stages and micro-batches that take unequal times, a frequent cause of idle time in real runs. §7 arranges the decisions in an order.

**To remember.** A pipeline needs little communication, and pays for this with waiting and with stored activations. The schedule determines how much of each.

## Background

**In short.** A pipeline divides the stack of layers into stages, and a batch into micro-batches, so that several stages can work at the same time on different micro-batches. The weights change only when all micro-batches of a step have been processed. The running example is Llama 3 405B, with 16 stages of eight GPUs each.

The lecture uses two terms throughout, the stage and the micro-batch, and one published training run.

### Stages and micro-batches

A pipeline stage is a group of consecutive layers that is placed together. The unit that holds a stage is called a *device* in this lecture. It may be a single accelerator, or a group of accelerators that divide every layer among themselves by tensor parallelism (see Lecture 4.2 §1). In the first configuration of Llama 3, each stage was one server with eight GPUs [Grattafiori et al. 2024, Table 4].

If a whole batch passed through the stages at once, only one stage would work at any time, and all others would wait. The batch is therefore cut into micro-batches, which follow one another through the stages. While the second stage processes the first micro-batch, the first stage can already process the second one.

The gradients of all micro-batches are summed before the weights are updated, as in the accumulation of gradients over several passes (see Lecture 4.1 §2). The result is therefore the same as for the undivided batch, apart from rounding. This requires that the weights do not change while a micro-batch is under way. Otherwise its backward pass would use other weights than its forward pass [Narayanan et al. 2021, 2.2. Pipeline Model Parallelism]. The usual pipelines therefore complete all micro-batches of a step before the update, which is called a flush. The pipeline is empty at the end of every step and has to be filled again at the beginning of the next.

**To remember.** Micro-batches allow the stages to work at the same time. Before each update of the weights, the pipeline has to be emptied.

### The running example

Llama 3 405B has 405 billion parameters in 126 layers of width 16,384 [Grattafiori et al. 2024, Table 3]. In its first configuration it was trained on 8,192 H100 GPUs, with 16 stages of eight GPUs, and 64 pipelines that processed different data. In each step a pipeline received 32 sequences of 8,192 tokens [Grattafiori et al. 2024, Table 4]. Lecture 4.1 §3 calculated the exchange between the 64 pipelines. Here we consider one of them, with its 128 GPUs. Later the run was continued on 16,384 GPUs with 128 pipelines, each of which received only 16 sequences [Grattafiori et al. 2024, Table 4].

The report does not state how the sequences were grouped. We assume one sequence in each micro-batch, so a step has 32 micro-batches, and later 16. As in the other lectures of this part, we calculate with 494.5 TFLOP/s for each GPU, half of the peak rate, and with 50 GB/s for each GPU between servers.

**To remember.** The example has 16 stages, one server each, and 32 micro-batches of one sequence with 8,192 tokens.

## 1. One step of a pipeline

**In short.** In a pipeline with four stages and eight micro-batches, every stage is idle for 9 of 33 ticks. The idle time is that of three micro-batches, one fewer than there are stages, and does not depend on the number of micro-batches. More micro-batches reduce its share, but the batch is limited. If each stage alternates forward and backward passes, the idle time stays the same and fewer activations have to be stored. The first stage still stores as many as the whole model produces for one micro-batch.

The costs of a pipeline can be determined by following a small case from the first to the last pass. The formulas then only summarise the count.

### Four stages and eight micro-batches

Consider a model with four stages on four accelerators, and a step with eight micro-batches. The forward pass of one micro-batch on one stage takes one unit of time, called a *tick*. The backward pass takes two ticks, because it requires about twice as many operations (see Lecture 1.1 §1). The time of the messages is ignored for now.

**Filling the pipeline.** In tick 1, stage 1 processes micro-batch 1. In tick 2, micro-batch 1 is on stage 2, and stage 1 processes micro-batch 2. Stage 4 receives micro-batch 1 only in tick 4, so it has been idle for three ticks.

**The first backward pass.** Stage 4 computes the loss of micro-batch 1 and can start its backward pass at once, in ticks 5 and 6. Stage 3 follows in ticks 7 and 8, stage 2 in 9 and 10, and stage 1 in 11 and 12. Stage 1 has completed the forward passes of micro-batches 1 to 4 by then. In the schedule shown in Figure 1 it starts no further ones before this backward pass, for a reason given below, so it is idle in ticks 5 to 10.

**The middle of the step.** From now on each stage alternates one forward and one backward pass. As long as new micro-batches arrive, no stage waits.

**Emptying the pipeline.** Stage 4 completes its last backward pass in tick 27. The gradient of micro-batch 8 still has to pass through stages 3, 2, and 1, which takes three times two ticks. The step ends after tick 33.

**Figure 1.** One training step with four stages and eight micro-batches. Each row is a stage, and the numbers are those of the micro-batches. Every stage works for 24 of the 33 ticks and is idle for 9, at different times. The first stage has up to four micro-batches in memory, the last one only one. *Try:* perform all forward passes first. The step takes just as long, but every stage has to store all eight micro-batches. *Simplified:* our simulation, in which all stages are equally fast and messages take no time.

Each stage performs eight forward and eight backward passes, which take 24 ticks. The step takes 33 ticks, so each stage is idle for 9 of them, or 27% of the step. Stage 4 waits for 3 ticks at the beginning and 6 at the end. Stage 1 waits in the middle, and for single ticks near the end while it has no forward passes left. The moments differ, but the sum is the same for every stage. This idle time is called the pipeline bubble.

> **Calculation.** Ticks of one stage: Work: 8 micro-batches × (1 + 2) ticks = 24; Step: 33 ticks; Idle: 33 − 24 = 9 ticks, or 9 ÷ 33 = 27%

**To remember.** At the beginning a stage waits for data from the stages before it, and later for gradients from the stages after it. In the small example this takes 9 of 33 ticks on every stage.

### The idle share

The count leads directly to a formula. The last stage waits until the first micro-batch has passed the three stages before it, which takes three forward passes. After its own last backward pass, the gradient passes the same three stages backward, which takes three backward passes. Together this is the time of three micro-batches, one fewer than the number of stages, and the authors of Megatron-LM derive it in the same way [Narayanan et al. 2021, 2.2. Pipeline Model Parallelism, ‘2.2.1. Default Schedule’].

With $p_{\mathrm{pp}}$ stages and $n_{\mathrm{mb}}$ micro-batches, a stage works for the time of $n_{\mathrm{mb}}$ micro-batches and waits for that of $p_{\mathrm{pp}}-1$. The share of the step in which it is idle is therefore

$$
\text{idle share} = \frac{p_{\mathrm{pp}}-1}{n_{\mathrm{mb}}+p_{\mathrm{pp}}-1} .
$$

In the example this is 3 ÷ 11, or 27%, as counted. The formula shows two properties. The duration of the passes has cancelled, so faster accelerators do not reduce the share. The idle time itself does not depend on the number of micro-batches. With 16 of them the stages still wait for 9 ticks, but the step takes 57 ticks, and the share decreases to 16%. With only 4 it increases to 43%.

> **Calculation.** Other numbers of micro-batches: 4 micro-batches: 9 ÷ (12 + 9) = 43%; 16 micro-batches: 9 ÷ (48 + 9) = 16%

**To remember.** In the schedules of this section, and with stages and micro-batches that take equal times, a pipeline waits for the time of (stages − 1) micro-batches in every step. The share of the step is (stages − 1) ÷ (micro-batches + stages − 1).

Two definitions of the idle share

Papers divide the idle time by two different quantities, so their percentages cannot be compared directly.

The formula in the text divides by the duration of the whole step. The authors of the Zero Bubble schedules (§3) do the same and call the result the bubble rate [Qi et al. 2023, Section 5.3 Efficiency of automatic scheduling]. The authors of Megatron-LM divide by the working time alone, which gives $(p_{\mathrm{pp}}-1)/n_{\mathrm{mb}}$ [Narayanan et al. 2021, 2.2. Pipeline Model Parallelism, ‘2.2.1. Default Schedule’], and Llama 3 follows them. In the small example the first definition gives 3 ÷ 11 = 27% and the second 3 ÷ 8 = 38%.

The first is more useful for estimates, since a step with an idle share of 27% delivers 73% of the throughput of a step without idle time. The second can exceed 100%, namely when there are fewer micro-batches than stages − 1.

**To remember.** Before comparing two idle shares, check whether they refer to the whole step or to the working time.

### The number of micro-batches

According to the formula, enough micro-batches make the idle share as small as desired. In a real run the number is limited, because the batch of a step is determined by the optimisation (see Lecture 3.6 §2) and is shared by all copies of the model.

**The running example.** A forward pass of one sequence on one stage takes 105 ms at the assumed rate, and the forward and backward passes together 314 ms. Each stage works for 32 × 314 ms = 10.1 s. It waits for the time of 15 sequences, which is 4.7 s. The step takes 14.8 s, and every GPU is idle for 32% of it.

> **Calculation.** One step of the running example: Forward pass of one sequence on one stage: 2 × 405 billion ÷ 16 × 8,192 ÷ (8 × 494.5 TFLOP/s) = 105 ms; Forward and backward: 3 × 105 ms = 314 ms; Work of a stage: 32 × 314 ms = 10.1 s; Idle: 15 × 314 ms = 4.7 s; Step: 14.8 s, of which idle 32%

**The same batch on twice as many GPUs.** With 128 pipelines each one receives 16 sequences. The working time is halved to 5.0 s, but the idle time remains 4.7 s. The step takes 9.75 s, and the GPUs are idle for 48% of it. Twice as many GPUs make training only 1.5 times as fast.

> **Calculation.** The same batch on twice as many GPUs: Work of a stage: 16 × 314 ms = 5.0 s; Idle: 15 × 314 ms = 4.7 s; Step: 9.75 s, of which idle 48%; 14.78 ÷ 9.75 = 1.5 times as fast

These durations are calculated, not reported. Lectures 4.1 and 4.2 gave 11.6 s for the same step. That value follows from the reported throughput of the run and therefore contains all its losses. The 14.8 s follow from an assumed rate of half the peak while a GPU computes, and from the simplest schedule. The real step was shorter, so the run waited less than this schedule would, or computed faster than we assume.

Smaller micro-batches would increase their number. In the example this is not possible, because a micro-batch already contains a single sequence. In smaller models it is, but the matrix products then become smaller and use the accelerator less efficiently (see Lecture 1.1 §2). Fewer stages also reduce the idle time, but each stage then has to hold more layers.

Llama 3 lost much less than this calculation predicts when it was enlarged. Its throughput for each GPU decreased from 430 [Grattafiori et al. 2024, Table 4] to 400 TFLOP/s [Grattafiori et al. 2024, Table 4] when the number of GPUs was doubled, and the authors attribute the decrease to the smaller batch for each pipeline [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.2 Parallelism for Model Scaling’]. The run therefore used a better schedule, which is the subject of §2.

**To remember.** At a fixed batch, more copies of the model leave fewer micro-batches for each pipeline, and the idle share increases. Calculate it before adding GPUs.

### The order of the passes and the stored activations

The idle time is the same for several orders of the passes, but the memory is not. After the forward pass of a micro-batch, a stage has to keep its activations until the corresponding backward pass (see Lecture 1.1 §3). The number of micro-batches that are in this state at the same time determines the memory.

In the schedule of GPipe, an early system, all forward passes are performed first, and all backward passes follow [Narayanan et al. 2021, 2.2. Pipeline Model Parallelism, ‘2.2.1. Default Schedule’]. Each stage then stores the activations of all eight micro-batches. In the schedule of Figure 1, a stage starts a new forward pass only when a backward pass has released memory. Since one forward pass alternates with one backward pass, it is called 1F1B. The forward passes before the first backward pass are its warm-up. The time spent waiting is the same as in GPipe, and at most as many micro-batches are stored as there are stages [Narayanan et al. 2021, 2.2. Pipeline Model Parallelism, ‘2.2.1. Default Schedule’].

| Schedule                         | Ticks | Idle | Micro-batches stored by stages 1, 2, 3, 4 |
|:---------------------------------|------:|-----:|:------------------------------------------|
| All forward passes first (GPipe) |    33 |    9 | 8, 8, 8, 8                                |
| Alternating (1F1B)               |    33 |    9 | 4, 3, 2, 1                                |

The first stage stores the most, because the backward pass reaches it last. This has a consequence that is easily overlooked. With $p_{\mathrm{pp}}$ stages, the first one holds the activations of $p_{\mathrm{pp}}$ micro-batches, but only for its own layers, a fraction $1/p_{\mathrm{pp}}$ of the model. Together these are the activations of all layers for one micro-batch, whatever the number of stages [Korthikanti et al. 2022, Section 4.2 Model Parallelism, ‘4.2.3 Pipeline Parallelism’]. More stages divide the weights, but they do not reduce the activations on the first stage.

**The running example.** By the estimate of Lecture 1.1 §3, one layer produces 570 MB of activations for one sequence on each of the eight GPUs of a stage, if sequence parallelism divides them completely. A stage has about eight layers. With alternating passes the first stage holds 16 micro-batches, or 73 GB on each GPU. With all forward passes first it would hold 146 GB. The activations of the last stage occupy less than 5 GB. Together with the weights and the sum of the gradients, the first stage would need 92 GB on each GPU, more than the 80 GB of an H100. The optimiser state is divided over the 64 pipelines and adds less than 1 GB.

> **Calculation.** Activations of the first stage: One layer, one sequence, on each GPU: 34 × 8,192 × 16,384 ÷ 8 = 570 MB; One stage of 8 layers: 8 × 570 MB = 4.6 GB; First stage, alternating passes: 16 × 4.56 GB = 73 GB; All forward passes first: 32 × 4.56 GB = 146 GB

> **Calculation.** Memory of a GPU in the first stage: Weights: 405 billion ÷ 128 × 2 bytes = 6.3 GB; Sum of the gradients, 4 bytes: 12.7 GB; Activations: 73 GB; Together: 92 GB

By this estimate, even alternating passes do not fit. Llama 3 was nevertheless trained without recomputation of activations [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.2 Parallelism for Model Scaling’], so at least one assumption of the estimate does not hold for this run. We cannot determine which one, because the report does not state how much memory the activations occupied. It mentions that tensors were released as early as possible, and the 34 bytes were counted for an older design of the layer. The first server may also have stored fewer micro-batches than the usual schedule. If there were considerably fewer, it would have been idle for longer. Another assumption makes the estimate rather too low: the division by eight presupposes sequence parallelism, which the report does not mention. Without it, the activations would be about three times as large (see Lecture 4.2 §2), and the first stage would need 242 GB.

> **Calculation.** The first stage without sequence parallelism: Bytes for each token and number of the width: 24 ÷ 8 + 10 = 13, in place of 34 ÷ 8 = 4.25; Activations: 13 × 8,192 × 16,384 × 8 layers × 16 micro-batches = 223 GB; With weights and gradients: 242 GB

Three kinds of numbers should therefore be kept apart in this example. The configuration, the throughput, and the training without recomputation are published. The number of micro-batches and the compute rate are our assumptions, and the durations and idle shares are calculated from them. The number of chunks in §2 is inferred. The memory of 92 GB is doubtful, because it contradicts the published run. It shows only which quantity to examine: on the first stage, activations can need many times the memory of the weights.

**To remember.** Alternate forward and backward passes: the idle time stays the same, and fewer activations are stored. The first stage still needs memory for the activations of the whole model for one micro-batch, however many stages there are.

Pipelines that do not wait for the update

The idle time exists only because the pipeline is emptied before every update of the weights. Asynchronous pipelines omit this flush and accept that the weights may change while a micro-batch is under way [Narayanan et al. 2021, 2.2. Pipeline Model Parallelism]. Gradients are then computed with weights that are slightly out of date. The large runs described in this lecture do not use this method.

A preprint of 2026 reports that the consequences depend on the optimiser. With gradients that are late by one step, AdamW degraded severely, whereas Muon tolerated the delay [Zmushko et al. 2026, Abstract] (on Muon, see Lecture 3.6 §5). The comparison used models with 135 and 360 million parameters [Zmushko et al. 2026, Table 1], and larger mixtures of experts with 2 and 10 billion [Zmushko et al. 2026, Section 5 Large Scale Experiments] were trained with Muon only. Whether the result holds for a frontier model is open.

**To remember.** Without a flush there is no idle time at the ends of a step, but the optimisation is no longer the same.

## 2. Several chunks on each device

**In short.** If each device holds several thin groups of layers in place of one thick group, the pipeline is filled and emptied in smaller steps. With eight such chunks, the idle time decreases to an eighth. In return, eight times as many messages are sent. The first device also stores somewhat more activations, most of all if there are only two chunks. For Llama 3 we infer eight chunks on every server, nearly all of them with a single layer. The report does not state the number.

The first idea leaves the batch and the number of devices unchanged. It changes which layers each device holds.

### Shorter waiting with thinner chunks

The idle time at the beginning of a step arises because the last device waits until a micro-batch has passed all layers of the devices before it. If each device first processed only a part of its layers, the data would arrive earlier.

In interleaved schedules the model is divided into more groups of layers, called *chunks*, than there are devices, and the chunks are assigned in turn. The authors of Megatron-LM give an example with 16 layers on four devices. In place of layers 1 to 4, the first device holds layers 1, 2, 9, and 10, the second one layers 3, 4, 11, and 12, and so on [Narayanan et al. 2021, 2.2. Pipeline Model Parallelism, ‘2.2.2. Schedule with Interleaved Stages’]. Each micro-batch now visits every device twice in the forward pass. Programs call the chunks *virtual stages*.

In the small example, two chunks on each accelerator halve the duration of each pass. Accelerator 4 receives its first data after 1.5 ticks in place of 3, and at the end it waits for 3 ticks in place of 6. The idle time is 4.5 ticks, and the step takes 28.5 ticks in place of 33. In general, with $v$ chunks the idle time is divided by $v$ [Narayanan et al. 2021, 2.2. Pipeline Model Parallelism, ‘2.2.2. Schedule with Interleaved Stages’], so that

$$
\text{idle share} = \frac{p_{\mathrm{pp}}-1}{v\,n_{\mathrm{mb}}+p_{\mathrm{pp}}-1} .
$$

A device thus waits as if there were $v$ times as many micro-batches, although the batch has not changed.

With eight chunks, the idle time of the running example decreases from 4.7 s to 0.6 s, and the step from 14.8 to 10.7 s. The idle share is 5.5%.

> **Calculation.** Eight chunks in the running example: Idle: 4.72 s ÷ 8 = 0.59 s; Step: 10.06 + 0.59 = 10.65 s, of which idle 5.5%

**To remember.** With *v* chunks on each device, the idle time is divided by *v*, at the same batch and the same number of devices.

### The price in messages and memory

**Messages.** Each boundary between two chunks requires a message to another device, so the amount of communication also increases by a factor of $v$ [Narayanan et al. 2021, 2.2. Pipeline Model Parallelism, ‘2.2.2. Schedule with Interleaved Stages’]. Whether this matters depends on the time of one message, compared with the time in which a device computes one chunk.

A message contains one vector for each token, or tokens × width [Narayanan et al. 2021, 3.2. Tensor and Pipeline Model Parallelism] numbers. In a stage of eight GPUs that divide every layer, all eight hold the same vectors at the boundary. If each GPU sent all of them, the same data would cross the network eight times. In Megatron-LM each GPU therefore sends only an eighth [Narayanan et al. 2021, 4.1. Communication Optimizations], and the receiving server reassembles the parts over its fast internal links.

**The running example.** A message for one sequence contains 268 MB, or 34 MB for each GPU, which take 0.67 ms at 50 GB/s. The forward pass of a stage with eight layers takes 105 ms, and the message adds 0.6% to it. The forward pass of a chunk with one layer takes 13 ms, and the message adds 5%. If every GPU sent all the data, it would be 41%.

> **Calculation.** One message between two stages: 8,192 × 16,384 × 2 bytes = 268 MB; Divided among 8 GPUs: 33.6 MB, ÷ 50 GB/s = 0.67 ms; Forward pass of a stage: 105 ms, so 0.6%; Forward pass of a chunk: 105 ÷ 8 = 13 ms, so 5%; Without the division: 5.4 ms, or 41% of a chunk

If a message is sent while the device computes another micro-batch, it costs no additional time. Llama 3 used such asynchronous messages, which considerably accelerated training [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.2 Parallelism for Model Scaling’]. A small remainder cannot be hidden: while the pipeline fills and empties, the next device is waiting for exactly this message.

**Memory.** Before the first backward pass arrives, the first device has started forward passes on all its chunks. It therefore stores more than with one chunk, by the factor $1 + (p_{\mathrm{pp}}-1)/(p_{\mathrm{pp}}\,v)$ [Korthikanti et al. 2022, Section 4.2 Model Parallelism, ‘4.2.3 Pipeline Parallelism’]. In the small example the factor is 1 + 3 ÷ (4 × 2) = 1.375, so the device stores the equivalent of 5.5 micro-batches in place of 4. The factor is largest for two chunks and decreases with every further one, because the additional activations belong to thinner chunks. With 16 stages it is 1.47 for two chunks and 1.12 for eight. For the running example this would be 82 GB on each GPU of the first server, and 101 GB with weights and gradients, again more than the GPU has. The idle share of 5.5% presupposes the usual interleaved schedule, and with it these 82 GB. Whether the run had both cannot be determined from the report. With the same placement and an undivided backward pass, an order that stores considerably less would wait longer. The reported throughput, discussed below, is compatible with a small idle share.

> **Calculation.** Activations with several chunks: 2 chunks: 1 + 15 ÷ (16 × 2) = 1.47 times; 8 chunks: 1 + 15 ÷ (16 × 8) = 1.12 times, or 82 GB; With weights and gradients: 101 GB

Beyond two chunks, each further one reduces the memory. Their number is therefore limited by the number of layers and by the messages. A recent guide to Megatron-Core recommends a value in the middle of the possible range [Yan et al. 2026a, 9.1. A Systematic Optimization Workflow, ‘Guideline 3: Use Pipeline Parallelism (PP) for…].

**To remember.** More chunks multiply the messages. Compare the time of one message with the time of one chunk, and send while other work is computed.

Buffers for received data

A program can also lose memory through the way it receives messages. Each message needs a buffer on the receiving accelerator. Until version 2.15, PyTorch allocated the buffers for all micro-batches at the beginning of the step. It now allocates each one shortly before its message arrives [PyTorch 2.15 Release Blog, FSDP2 and Pipeline Parallelism: Memory and Communication Control].

The developers calculated the difference for four devices with four chunks each and 64 micro-batches. The buffers of one device required 28 GiB [Closing the Gaps in PyTorch Pipeline Parallelism: CUDA Graph, 2A. Receive buffers: allocate when needed, not up front] before the change and 1.04 GiB [Closing the Gaps in PyTorch Pipeline Parallelism: CUDA Graph, 2A. Receive buffers: allocate when needed, not up front] after it. These values follow from an analysis of the schedule and were not measured.

**To remember.** Include the receive buffers in the memory estimate, and check when the program allocates them.

### The schedule of Llama 3

The report on Llama 3 states that an interleaved schedule with $V$ chunks was used [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.2 Parallelism for Model Scaling’], but not the value of $V$. Two statements in it allow an inference.

**From the layers.** To balance the stages, one layer was removed from the first and one from the last stage, after which the first chunk held only the embedding, and the last one only the output layer and the loss [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.2 Parallelism for Model Scaling’]. A normal chunk therefore consisted of a single layer. With 126 layers and these two special chunks there are 128 chunks, which is eight for each of the 16 servers.

> **Calculation.** Chunks in the report on Llama 3: Layers: 126; Chunks without a layer: 1 (embedding) + 1 (output layer); (126 + 2) ÷ 16 servers = 8 chunks on each

**From the throughput.** On twice as many GPUs, training became 1.86 times as fast by the reported rates. The formula predicts 1.52 times for one chunk, 1.81 for four, and 1.90 for eight. One chunk can be excluded, whereas four and eight are both close to the report. The remaining difference may have other causes, such as the exchange between more pipelines.

> **Calculation.** Reported and calculated speed-up from 8,192 to 16,384 GPUs: Reported: 2 × 400 ÷ 430 = 1.86 times; One chunk: (32 + 15) ÷ (16 + 15) = 1.52 times; Four chunks: (128 + 15) ÷ (64 + 15) = 1.81 times; Eight chunks: (256 + 15) ÷ (128 + 15) = 1.90 times; Rate while working, one chunk: 430 ÷ 0.68 = 632 and 400 ÷ 0.52 = 775 TFLOP/s; Eight chunks: 430 ÷ 0.945 = 455 and 400 ÷ 0.895 = 447

The first argument leads to eight chunks, and the second is compatible with this number. Both remain inferences. The second depends on our assumption of one sequence in each micro-batch, and the schedule of Llama 3 also differs in a detail. The usual interleaved schedule requires that the number of micro-batches is a multiple of the number of stages [Narayanan et al. 2021, 2.2. Pipeline Model Parallelism, ‘2.2.2. Schedule with Interleaved Stages’]. Llama 3 made it adjustable how many micro-batches a server processes in succession on one chunk. A step can then have fewer micro-batches than stages, or a chunk can process more in succession to hide the messages [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.2 Parallelism for Model Scaling’].

The second argument can be applied to other reports. A single measured throughput contains many unknown losses. Two configurations of the same run share most of them, and the ratio shows the loss that changed.

**To remember.** Two configurations of the same run reveal more than one. Their ratio removes the losses that they share.

Measured gains of interleaving

The gain depends on the size of the batch and on the way in which messages are sent. Two teams compared the interleaved with the simple alternating schedule on the same model.

*Megatron-LM, 2021.* On GPT-3 with 175 billion parameters and 96 GPUs, interleaving was faster for small batches. With larger batches the difference became smaller, because the idle share decreases anyway and the number of messages increases [Narayanan et al. 2021, 5.3. Pipeline Parallelism, ‘5.3.2. Interleaved versus Non-Interleaved Schedule’]. Without the division of the messages among the GPUs, the simple schedule was even faster for large batches [Narayanan et al. 2021, 5.3. Pipeline Parallelism, ‘5.3.2. Interleaved versus Non-Interleaved Schedule’].

*TorchTitan, 2024.* On Llama 3.1 405B and 512 GPUs with 16 stages [Liang et al. 2024, Table 4], interleaving increased the throughput by 30%, and the memory for each GPU from 78.0 to 80.3 GiB [Liang et al. 2024, Table 4]. The number of chunks is not stated. Activations were recomputed, so the memory is not comparable with the factor in the text.

**To remember.** Interleaving pays when there are few micro-batches for each stage. With many, the messages can cost more than the waiting.

## 3. Dividing the backward pass

**In short.** The backward pass computes two gradients. The one that the preceding stage needs is urgent, whereas the gradient of the weights is needed only at the end of the step. If the second is computed separately, it can fill the moments in which a stage would otherwise wait. At equal memory the idle time of the small example decreases to a third, and with nearly twice the memory to zero. This holds only for equal pass times, and only if the stages do not wait for one another before the update of the weights.

Interleaving shortens the waiting. The second idea fills it with work that has to be done in any case.

### Two gradients

The backward pass of a layer consists of two computations [Qi et al. 2023, Section 1 Introduction].

- The input gradient is the gradient with respect to the input of the layer. The preceding layer needs it to continue the backward pass.
- The weight gradient is the gradient with respect to the weights of the layer. It is needed only when the weights are updated.

Programs normally compute both together. In a pipeline the preceding stage then waits for the weight gradients of its successor, although it does not need them [Qi et al. 2023, Section 1 Introduction]. The authors of the Zero Bubble schedules separated the two. The passes of the input gradients still have to follow one another from stage to stage, but the weight gradients can be computed at any later moment on the same stage, and thus fill its idle time [Qi et al. 2023, Section 2 Handcrafted pipeline schedules].

**To remember.** Only the input gradient is urgent. The weight gradient can wait until the end of the step.

### Filling the gaps

We return to the small example and divide the backward pass of two ticks into one tick for the input gradient and one for the weight gradient. Two schedules use this freedom.

**The same memory: ZB-H1.** Stage 4 computes the input gradient of micro-batch 1 in tick 5, and stage 3 can continue in tick 6, one tick earlier than before. The first gradient reaches stage 1 after tick 7 and not after tick 10, so stage 1 waits for three ticks in place of six. Near the end of the step, the postponed weight gradients occupy the ticks in which the stages would otherwise wait. The step ends after 27 ticks in place of 33. Stage 1 is idle for 3 ticks, a third of the previous idle time [Qi et al. 2023, Section 2.1 Memory efficient schedule], and still stores at most four micro-batches.

> **Calculation.** Idle time with a divided backward pass, in ticks: First stage, same memory (ZB-H1): 27 − 24 = 3, or 3 ÷ 27 = 11%; Alternating passes: 33 − 24 = 9; 3 ÷ 9 = one third

**More memory: ZB-H2.** The remaining gap of stage 1 lies between its fourth forward pass and the first gradient. It can be filled with three more forward passes. Stage 1 then works without interruption for 24 ticks, but it stores seven micro-batches in place of four. In general, a schedule without idle time requires more memory than 1F1B and a sufficient number of micro-batches [Qi et al. 2023, Section 2.2 Zero bubble schedule]. The number of stored micro-batches increases from $p_{\mathrm{pp}}$ to $2p_{\mathrm{pp}}-1$ [Qi et al. 2023, Section 2.3 Quantitative analyses].

Figure 2 compares the schedules described so far for the same work.

**Figure 2.** The same work under four schedules: four accelerators, eight micro-batches, and a common time axis in ticks. The first accelerator is occupied for 33 ticks with alternating passes, for 28.5 with two chunks, for 27 with a divided backward pass, and for 24, without any waiting, if it may store seven micro-batches. *Try:* let the first micro-batch take five times as long as the others. All four schedules then wait much longer (§6). *Simplified:* our simulation. Forward pass, input gradient, and weight gradient take one tick each, and messages take no time.

**To remember.** A divided backward pass reduces the idle time to a third at equal memory, and to zero with nearly twice the memory, if all three passes take equally long.

### Two conditions

The name Zero Bubble describes the schedule under two assumptions, which a real run does not fulfil by itself.

**Equal pass times.** The small example assumes one tick for each of the three passes, as the authors do when they introduce the schedules [Qi et al. 2023, Section 2 Handcrafted pipeline schedules]. A gap can be filled completely only if the weight gradients take long enough. For a model with 1.5 billion parameters the authors measured 18.5 ms for the forward pass, 18.1 ms for the input gradient, and only 9.3 ms for the weight gradient [Qi et al. 2023, Table 9]. From these times, and 0.6 ms for a message, they calculated the idle shares. ZB-H2 still leaves gaps, and the share decreases from 24.3% to 10.8% and not to zero [Qi et al. 2023, Table 5]. The authors therefore let a program search for the order, given the measured times and a memory limit. With twice the memory of 1F1B the resulting schedule would, by the same calculation, be idle for 4.3% [Qi et al. 2023, Table 5] of the step in this case, and for less than 1% in most of the others [Qi et al. 2023, Section 5.3 Efficiency of automatic scheduling].

**No common wait before the update.** In the lowest schedule of Figure 2, accelerator 4 starts three ticks after accelerator 1 and also finishes three ticks later. The time is lost again if accelerator 1 has to wait for it. In most programs this is the case, because all stages exchange a result before the update: the norm of all gradients, which limits the size of the update, and a check for invalid numbers [Qi et al. 2023, Section 4 Bypassing optimizer synchronizations]. The authors observe that such an exchange makes a schedule without idle time impossible [Qi et al. 2023, Section 4 Bypassing optimizer synchronizations].

Their solution is to update first and to check afterwards [Qi et al. 2023, Section 4 Bypassing optimizer synchronizations]. Each stage updates its weights with the information that has arrived so far. The complete result follows during the next step, and if it shows that the update was wrong, the update is reversed and repeated. This validation after the update assumes that such corrections are rare [Qi et al. 2023, Section 4 Bypassing optimizer synchronizations]. Without it, the schedule with twice the memory was about 8% slower [Qi et al. 2023, Appendix E Ablation study on optimizer post-validation strategy].

**To remember.** “Zero” idle time requires pass times that fit together and an update without a common wait. Ask for both when a schedule claims it.

Work and memory of the three passes

Equal pass times are a simplification, and the number of operations shows why. For a standard layer of width $h$, the authors count for each token of a sequence with $s$ tokens (Qi et al. 2023):

| Pass            | Operations                        | Activations needed                               |
|:----------------|:----------------------------------|:-------------------------------------------------|
| Forward         | $24h^2+4hs$ [Qi et al. 2023, Table 1] |                                                  |
| Input gradient  | $24h^2+8hs$                           | $34h$, and more if attention scores are stored |
| Weight gradient | $24h^2$                           | $32h$                                          |

The weight gradient therefore requires the fewest operations, the input gradient the most, and both together twice as many as the forward pass [Qi et al. 2023, Section 2.3 Quantitative analyses]. In the measurement above the difference is larger than in this count: the weight gradient took half as long as the forward pass. Time is thus not proportional to the number of operations. A possible reason is that the weight gradients consist only of large matrix products, which use the accelerator well.

With $p_{\mathrm{pp}}$ stages, and times $T_F$, $T_B$, and $T_W$ for the forward pass, the input gradient, and the weight gradient, the idle times are (Qi et al. 2023):

| Schedule | Idle time [Qi et al. 2023, Table 2] | Micro-batches stored |
|:---------|:------------------------------------|:---------------------|
| 1F1B     | $(p_{\mathrm{pp}}-1)(T_F+T_B+T_W)$                             | $p_{\mathrm{pp}}$              |
| ZB-H1    | $(p_{\mathrm{pp}}-1)(T_F+T_B-T_W)$                             | $p_{\mathrm{pp}}$              |
| ZB-H2    | $(p_{\mathrm{pp}}-1)(T_F+T_B-2T_W)$                             | $2p_{\mathrm{pp}}-1$              |

ZB-H2 is free of idle time only if $2T_W \ge T_F+T_B$. With the measured times, eight stages wait for 322, 191, and 126 ms in each step.

> **Calculation.** Gaps with measured pass times, 8 stages: Alternating passes: 7 × (18.5 + 18.1 + 9.3) = 322 ms; ZB-H1: 7 × (18.5 + 18.1 − 9.3) = 191 ms; ZB-H2: 7 × (18.5 + 18.1 − 2 × 9.3) = 126 ms, and not 0

After the input gradient has been computed, a part of the activations can be released [Qi et al. 2023, Section 2.3 Quantitative analyses]. By the count above it is small, because the weight gradient needs nearly as much as the input gradient, apart from the attention scores.

**To remember.** Measure the three pass times before choosing one of these schedules. Short weight gradients fill only a part of the gaps.

Measured gains of Zero Bubble schedules

The authors tested their schedules on up to 32 A100 GPUs in four servers [Qi et al. 2023, Section 5.1 Setup], with models of 1.5 to 28.3 billion parameters. The schedules change only the order of the computations, and the losses were identical bit by bit [Qi et al. 2023, Section 5.1 Setup]. Lecture 1.5 §3 shows how a split program is compared with an unsplit one.

- Throughput was up to 23% higher than with 1F1B at similar memory, and up to 31% higher if more memory was allowed [Qi et al. 2023, Abstract]. These are the largest gains and not averages.
- Compared with an interleaved schedule, the variant with equal memory was about as fast on 8 GPUs and clearly faster over several servers [Qi et al. 2023, Section 5.2 Main results], where the additional messages of interleaving cost more.
- With no more micro-batches than stages, the gains were 20 to 30% at similar memory [Qi et al. 2023, Section 5.2 Main results].

**To remember.** The gain is largest where micro-batches are few or links slow. It was measured on small clusters by the authors of the method.

#### Schedules found by search (research level)

The two schedules above were designed by hand. They ignore that messages take time [Qi et al. 2023, Section 3 Automatic pipeline scheduling] and that the three passes differ in length. The authors therefore construct schedules by a program that receives the number of stages, the number of micro-batches, the measured times, and a memory limit (Qi et al. 2023).

The program follows a simple rule. It inserts a weight gradient whenever a gap is longer than the time this takes [Qi et al. 2023, Section 3.1 The heuristic algorithm], and also when the memory limit is reached, because a weight gradient releases memory. By the authors’ account the result is optimal or nearly optimal if there are enough micro-batches [Qi et al. 2023, Section 3 Automatic pipeline scheduling]. For the model with 1.5 billion parameters, 8 stages, and 24 micro-batches, the idle shares calculated from the measured times are as follows [Qi et al. 2023, Table 5].

| Schedule                             | Memory, relative to 1F1B | Calculated idle share |
|:-------------------------------------|-------------------------:|----------------------:|
| 1F1B                                 |                        1 |                 24.3% |
| Interleaved, one layer in each chunk |                  above 1 |                 10.6% |
| ZB-H1                                |                        1 |                 15.9% |
| ZB-H2                                |                      1.9 |                 10.8% |
| Found by search, same memory         |                        1 |                 15.9% |
| Found by search, twice the memory    |                        2 |                  4.3% |

At equal memory, the search found nothing better than the manual schedule in this case. With twice the memory it was much better than ZB-H2. The authors regard twice the memory of 1F1B as a good limit if the forward pass and the input gradient take about equally long and messages are fast [Qi et al. 2023, Section 5.4 Memory limit], and state that beyond it the cost exceeds the gain [Qi et al. 2023, Section 5.4 Memory limit].

**To remember.** A search helps when the memory allows more micro-batches than 1F1B stores. At equal memory, the simple rule can already be as good.

## 4. Schedules for a memory limit

**In short.** The number of micro-batches that a stage stores follows from the time for which their activations are kept, divided by the time between two micro-batches. In 1F1B this time is long on the first stage and short on the last one. If each device holds an early and a late group of layers, long and short times are combined, and all devices store about the same amount. With equal pass times, such V-shaped schedules need no idle time at the memory of 1F1B, or need half of this memory at some idle time. Activations can also be recomputed or moved elsewhere.

The first stage often limits a pipeline, because its memory is full while the later stages have space left. The third idea is a different placement of the layers, which balances the memory.

### How long activations are kept

The memory of a stage can be read from a timeline. Consider micro-batch 5 in the small example with alternating passes (Figure 1). On stage 1 its forward pass takes place in tick 13, and its backward pass ends with tick 24, so its activations are kept for 12 ticks. A new micro-batch starts every 3 ticks. At any moment, 12 ÷ 3 = 4 micro-batches are therefore in memory.

| Stage | Micro-batch 5 is in memory | Ticks | Micro-batches stored |
|------:|:---------------------------|------:|---------------------:|
|     1 | from tick 13 to 24         |    12 |                    4 |
|     2 | from tick 14 to 22         |     9 |                    3 |
|     3 | from tick 15 to 20         |     6 |                    2 |
|     4 | from tick 16 to 18         |     3 |                    1 |

A study of 2024 states this as a general rule. For schedules that repeat the same pattern for every micro-batch, the time between the forward pass and the end of the backward pass determines the peak memory [Qi et al. 2024, Abstract]: it is at most this time, divided by the interval between two micro-batches and rounded up [Qi et al. 2024, Section 2.2 Calculating the Peak Memory], multiplied by the activations of one micro-batch.

**To remember.** Micro-batches in memory = time for which activations are kept ÷ time between two micro-batches. A stage that waits longer for its gradients stores more.

### Early and late layers on one device

In 1F1B the times differ greatly between the stages, so that the memory of the first device is exhausted and that of the others is not used [Qi et al. 2024, Section 3 Memory Efficient Building Blocks]. The remedy follows from the rule: a group of layers with a long time should share a device with one that has a short time [Qi et al. 2024, Section 3 Memory Efficient Building Blocks].

For this purpose the model is cut into twice as many chunks as there are devices. They are placed in the usual order for the first half, and in reverse order for the second [Qi et al. 2024, Section 3 Memory Efficient Building Blocks]. In a pipeline with four devices, the first one holds chunks 1 and 8, the second one 2 and 7, and the last one 4 and 5. A micro-batch travels down the devices and back again, so this is called a V-shaped schedule.

Chunk 1 waits longest for its gradient, and chunk 8 not at all. The pair on the second device has two intermediate times with about the same sum. All devices therefore store about the same amount. The first device also has the loss and the first gradient on its own chunk 8, so it can begin its backward pass without waiting for the other devices [Qi et al. 2023, Section 6 Memory efficient zero bubble schedule].

Combined with a divided backward pass, this placement needs no idle time at the peak memory of 1F1B, if all passes take equally long [Qi et al. 2023, Section 6 Memory efficient zero bubble schedule], and the memory is the same on all devices [Qi et al. 2023, Section 6 Memory efficient zero bubble schedule]. The price is twice as many messages as in 1F1B, which the authors of the second study consider negligible [Qi et al. 2024, Section 1 Introduction].

**To remember.** Place an early and a late group of layers on the same device. The memory is then balanced, and the freed space can be used to remove idle time.

### Idle time against memory

The ideas can now be compared. Figure 3 shows six schedules, their idle share, calculated from the measured pass times of §3, on one axis and the stored activations on the other.

**Figure 3.** Calculated idle share and stored activations of six schedules, for 8 stages and 24 micro-batches. Schedules further down wait less, and those further to the left store less. At the memory of 1F1B, a divided backward pass (ZB-H1) and a V-shaped schedule reduce the idle share from 24% to 16% and 12%. Interleaving with two chunks and ZB-H2 need more memory. *Try:* assume equal pass times. ZB-H2 then has no idle time, and the V-shaped schedule almost none. *Simplified:* our simulation with the pass and message times that Qi et al. measured for a model with 1.5 billion parameters. The V-shaped point is our approximation. With equal pass times it still waits a little, whereas the published order does not. For the measured times of this model, no published value is available for comparison. For this point we also assume that half of the activations are released after the input gradient. If nearly all are kept, it waits longer. Weights and the number of messages are not shown.

For larger models, the authors of Zero Bubble calculated for their V-shaped schedule an idle share that is comparable to that of ZB-H2, with only half the memory [Qi et al. 2023, Section 6.2 Schedule efficiency]. Even so, the schedule that waits least may not fit, so the available memory decides. The authors of the V-shaped schedules demonstrated this with a model of 98.5 billion parameters on 40 GPUs. For each schedule they searched for the best combination of stages, tensor parallelism, and size of the micro-batches. With short sequences, and therefore enough memory, the schedule without idle time was the fastest. With longer sequences a schedule that needs only half the memory was faster, although it has some idle time [Qi et al. 2024, Section 4.4 Combining with Existing Techniques]. The saved memory allowed a better configuration.

**To remember.** Compare schedules at the same memory. If memory is scarce, a schedule with more idle time can be the faster one.

Three V-shaped schedules

Within the V shape, the distance between the passes can be chosen, which gives schedules for different memory limits. The study of 2024 describes three (Qi et al. 2024). The table is valid for equal pass times and many devices.

| Schedule | Peak memory, relative to 1F1B [Qi et al. 2024, Table 1] | Idle time, relative to 1F1B [Qi et al. 2024, Section 3.2 V-Shape Pipeline Schedules] |
|:---------|--------------------------------------------------------:|-------------------------------------------------------------------------------------:|
| 1F1B     |                                                       1 |                                                                                    1 |
| V-Min    |                                               about 1/3 |                                                                            about 2/3 |
| V-Half   |                                               about 1/2 |                                                                            about 1/2 |
| V-ZB     |                                                       1 |                                                                                    0 |

For few devices the savings are smaller. With $d$ devices the exact peaks of V-Min and V-Half are $\lceil (d+2)/3 \rceil$ and $\lceil (d+1)/2 \rceil$ micro-batches [Qi et al. 2024, Section 3.2 V-Shape Pipeline Schedules], where 1F1B stores $d$. With 8 devices these are 4 and 5 of 8, and with 16 devices 6 and 9 of 16.

**To remember.** Half the memory of 1F1B costs about half its idle time in this family. The savings are smaller in short pipelines.

Measured gains of V-shaped schedules

The study compared the schedules on up to 40 A100 GPUs. In pure pipelines the gain in throughput over 1F1B was between 7 and 55%, and 16% when all other settings were also optimised [Qi et al. 2024, Abstract]. The table shows the best configurations found for the model with 98.5 billion parameters, as a share of the peak rate.

| Sequence length | Best 1F1B                                                              | Best V-shaped schedule                  |
|----------------:|:-----------------------------------------------------------------------|:----------------------------------------|
|           1,024 | 54.8% [Qi et al. 2024, Table 3]                                        | V-ZB, 63.3% [Qi et al. 2024, Table 3]   |
|           3,072 | 63.0% [Qi et al. 2024, Table 3]                                        | V-Half, 66.3% [Qi et al. 2024, Table 3] |
|          16,384 | out of memory, with full recomputation 42.1% [Qi et al. 2024, Table 3] | V-Half, 57.9% [Qi et al. 2024, Table 3] |

The configurations in a row differ in the number of stages and in the tensor parallelism, so the table compares complete configurations and not only schedules.

**To remember.** The gain is largest where 1F1B runs out of memory and has to recompute.

### Other ways to save activations

If no order of the passes is sufficient, the activations themselves can be reduced or moved.

- **Recomputation.** A stage can discard activations and compute them again before the backward pass (see Lecture 4.1 §6). Since the first stages need the most memory, they can recompute more than the others. They then take longer, so the system AdaPipe also assigns fewer layers to them [Sun et al. 2024b (AdaPipe), Section 1 Introduction].
- **Offloading.** Activations can be moved to the memory of the host (see Lecture 4.1 §7). Kimi K3, a model with experts, uses the imbalance of the pipeline itself: activations are moved to the memory of other stages, which have space left [Team et al. 2026b, Section 5.2 Infra for 3T-class Pre-Training, ‘Balancing activations across PP ranks’].
- **Shorter pieces.** With very long sequences, even a single micro-batch can exceed the memory [Sun et al. 2024a, Section 1 Introduction]. Seq1F1B cuts each sequence into parts that pass through the pipeline one after another (Sun et al. 2024a). Context parallelism, which divides a sequence over several GPUs, is the more common solution (see Lecture 4.2 §3).

These methods can be combined with every schedule. They cost computation, transfers, or complexity, whereas a different order of the passes costs mainly messages.

**To remember.** First choose an order that balances the memory, then recompute or move only what still does not fit, beginning with the first stages.

#### Schedules under unequal pass times (research level)

The three V-shaped schedules behave differently when the forward pass, the input gradient, and the weight gradient take unequal times. In V-Min an idle gap then repeats with every micro-batch [Qi et al. 2024, Section 3.3 Repeating Bubbles in V-Min], so its idle time increases with the length of the step. In V-Half the throughput is robust, and in V-ZB the idle time does not grow with the number of micro-batches [Qi et al. 2024, Section 3.3 Repeating Bubbles in V-Min].

For V-Half the authors give the condition under which no gap repeats: $T_W+2T_B \ge 2T_F$ and $T_W+2T_F \ge 2T_B$ [Qi et al. 2024, E.1 Existence of Repeating Bubbles, ‘For most real cases, V-Half is enough to guarantee t…]. The measured times of §3 satisfy it, since 9.3 + 2 × 18.1 = 45.5 exceeds 37.0, and 9.3 + 2 × 18.5 = 46.3 exceeds 36.2. They consider it satisfied in most real cases. They also show that a schedule whose idle time stays bounded for arbitrary pass times needs at least the peak memory of 1F1B on the first device [Qi et al. 2024, E.1 Existence of Repeating Bubbles, ‘If there are no repeating bubbles in a schedule for…]. A schedule with less memory therefore relies on an assumption about the pass times, although in practice it is usually a safe one.

**To remember.** Below the memory of 1F1B, every schedule depends on the ratio of the pass times. Test the condition with measured values.

## 5. Pipelines for mixtures of experts

**In short.** In a mixture of experts, tokens are sent to experts on other accelerators in every layer, and this exchange can take as long as the computation. A pipeline schedule can hide it, because it always has another micro-batch that can be computed in the meantime. DeepSeek-V3 used a schedule that feeds the pipeline from both ends and needs a second copy of the weights. Kimi K2 avoided the copy and achieved the overlap with interleaved stages. Published runs differ mainly in the resource that was scarce.

The preceding sections reduced the time in which a stage waits for its neighbours. In a mixture of experts (see Lecture 3.3 §1) a second kind of waiting is added, and it can be longer than the first.

### A second kind of waiting

The experts of a layer are usually distributed over several accelerators. Each token is sent to its experts and back in every such layer, which requires two all-to-all exchanges (Lecture 4.4 calculates them). If the group of accelerators spans several servers, the exchange uses the slow network. For DeepSeek-V3, with experts distributed over 64 GPUs in eight servers, computation and communication took about equally long [DeepSeek-AI et al. 2024b, Section 3.2 Training Framework, ‘3.2.1 DualPipe and Computation-Communication Overlap’].

In such a case, a schedule without any idle time in the sense of §1 could still leave the accelerators waiting for a large part of each step. How large it is depends on what this ratio contains, which the report does not state. The remedy is the same as in Lecture 1.3 §5: other work is computed during the exchange. A single micro-batch offers little such work, because each layer needs the result of the preceding exchange. A pipeline has more, since several micro-batches are under way at the same time. While the tokens of one micro-batch are exchanged, the device can compute attention or experts for another.

**To remember.** For models with experts, estimate the exchange between experts before the idle time of the pipeline. The schedule has to hide the larger of the two.

### Two solutions

**DeepSeek-V3: a pipeline fed from both ends.** The schedule *DualPipe* always combines the forward pass of one micro-batch with the backward pass of another. Both are divided into attention, exchange, experts, and return exchange, and these parts are arranged so that the exchange of one runs beside the computation of the other [DeepSeek-AI et al. 2024b, Section 3.2 Training Framework, ‘3.2.1 DualPipe and Computation-Communication Overlap’]. To have a forward and a backward pass available on every device at any time, the pipeline receives micro-batches at both ends simultaneously [DeepSeek-AI et al. 2024b, Section 3.2 Training Framework, ‘3.2.1 DualPipe and Computation-Communication Overlap’]. In the bidirectional pipeline, each device therefore holds a stage for each direction.

This doubles the weights and gradients on every GPU. For DeepSeek the cost was acceptable, because the experts were distributed over many GPUs [DeepSeek-AI et al. 2024b, Section 3.2 Training Framework, ‘3.2.1 DualPipe and Computation-Communication Overlap’], so that each held only a small part of them. The stored activations increase by only one micro-batch.

**Kimi K2: interleaved stages with one copy.** The developers of Kimi K2, a model with more than a trillion parameters, rejected DualPipe. The second copy of weights and gradients would have required more stages, and thus more idle time, or a distribution of the experts over more GPUs, and thus more communication [Kimi Team 2025 (Kimi K2), Section 2.4 Training Infrastructure, ‘EP communication overlap with interleaved 1F1B’]. They used the interleaved schedule of §2 with a small change: additional micro-batches in the warm-up [Kimi Team 2025 (Kimi K2), Section 2.4 Training Infrastructure, ‘EP communication overlap with interleaved 1F1B’]. When a device alternates forward and backward passes, these then belong to different micro-batches, and one can hide the exchange of the other.

The many messages of the interleaved schedule are hidden with the idea of §3. The weight gradients are computed separately, while the messages of the pipeline are sent [Kimi Team 2025 (Kimi K2), Section 2.4 Training Infrastructure, ‘EP communication overlap with interleaved 1F1B’]. Memory remained scarce, above all on the first stages [Kimi Team 2025 (Kimi K2), Section 2.4 Training Infrastructure, ‘2.4.3 Activation Reduction’]. Kimi K2 therefore recomputed inexpensive activations [Kimi Team 2025 (Kimi K2), Section 2.4 Training Infrastructure, ‘Selective recomputation’], stored some in 8 bits [Kimi Team 2025 (Kimi K2), Section 2.4 Training Infrastructure, ‘FP8 storage for insensitive activations’], and moved all remaining ones to the host [Kimi Team 2025 (Kimi K2), Section 2.4 Training Infrastructure, ‘Activation CPU offload’].

The two solutions pay with different resources. DualPipe needs memory for weights, and interleaving needs memory for activations and more messages. Megatron-Core contains an interleaved schedule with overlap. Its authors compared it with DualPipeV, a variant of DualPipe that needs no second copy of the weights, and report that the interleaved one is faster with many chunks, and that the difference decreases with many stages and micro-batches [Yan et al. 2026a, 4.2. Breaking the Communication Wall, ‘4.2.3. EP Communication Overlapping: Hiding EP Com…]. They do not publish the measured times, and DualPipe itself was not part of the comparison.

**To remember.** Both solutions compute one micro-batch while another one communicates. The choice depends on whether memory for a second copy of the weights is available.

The idle time of DualPipe

The report on DeepSeek-V3 also compares the idle time and the memory of three schedules. Translated into the symbols of §3, with $T_{F\&B}$ for the duration of a combined forward and backward pass, its table [DeepSeek-AI et al. 2024b, Table 2] reads as follows.

| Schedule                  | Idle time | Weights | Micro-batches stored |
|:--------------------------|:----------|--------:|---------------------:|
| 1F1B                      | $(p_{\mathrm{pp}}-1)(T_F+T_B+T_W)$   |       1 |              $p_{\mathrm{pp}}$ |
| Zero Bubble, equal memory | $(p_{\mathrm{pp}}-1)(T_F+T_B-T_W)$   |       1 |              $p_{\mathrm{pp}}$ |
| DualPipe                  | $(p_{\mathrm{pp}}/2-1)(T_{F\&B}+T_B-2T_W)$   |       2 |              $p_{\mathrm{pp}}+1$ |

With 16 stages, equal pass times of 1, and a pair that takes as long as its parts, the idle times are 45, 15, and 14. The authors state that DualPipe reduces the idle time significantly compared with both [DeepSeek-AI et al. 2024b, Section 3.2 Training Framework, ‘3.2.1 DualPipe and Computation-Communication Overlap’]. By this calculation that is true for 1F1B, but hardly for the simpler Zero Bubble schedule. DualPipe has a clear advantage over the latter if the combined pass is shorter than its two parts, which is the purpose of the overlap, or if the weight gradients are short. With the pass times of §3 it would wait 22% less, even without a shorter combined pass. The report contains no measured comparison.

> **Calculation.** Bubbles for 16 stages, with equal pass times of 1: Alternating passes: 15 × 3 = 45; ZB-H1: 15 × (1 + 1 − 1) = 15; DualPipe, if a pair takes 3: (8 − 1) × (3 + 1 − 2) = 14; With the pass times of §3, ZB-H1: 15 × (18.5 + 18.1 − 9.3) = 409 ms; DualPipe, if a pair takes 45.9 ms: 7 × (45.9 + 18.1 − 2 × 9.3) = 317 ms

**Predecessors and a variant.** The idea of two directions is older. In Chimera the two pipelines fill each other’s idle time [Liu et al. 2023a, 2.2. Synchronous Pipeline Parallelism], also at the price of a second copy of the weights [Liu et al. 2023a, 2.2. Synchronous Pipeline Parallelism]. Hanayo avoids the copy by letting one pipeline change its direction [Liu et al. 2023a, 3.2. Transforming into Wave-like Pipelines]. DualPipe has a variant without the copy as well, DualPipeV, a V-shaped schedule derived from it [DeepSeek-AI 2025, DualPipe repository, DualPipeV]. Its devices hold two different stages, as in §4.

**To remember.** The main purpose of DualPipe is to hide the exchange between experts. Its idle time is similar to that of ZB-H1 if all passes take equally long and the overlap saves nothing, and smaller if the overlap saves time or the weight gradients are short.

The overlap in Megatron-Core

The developers of Megatron-Core measured how much the overlap can save. For DeepSeek-V3 with experts distributed over 64 GPUs, the exchange took 30 to 40% of a step [Yan et al. 2026a, 4.2. Breaking the Communication Wall, ‘4.2.3. EP Communication Overlapping: Hiding EP Com…]. In their schedule, the backward exchange of one micro-batch runs beside the forward computation of another [Yan et al. 2026a, 4.2. Breaking the Communication Wall, ‘4.2.3. EP Communication Overlapping: Hiding EP Com…], in the usual order of 1F1B.

Two further measures are needed. The weight gradients are separated, so that they can fill the time if the forward computation alone is too short [Yan et al. 2026a, 4.2. Breaking the Communication Wall, ‘4.2.3. EP Communication Overlapping: Hiding EP Com…]. With several chunks on a device, one more micro-batch is processed in the warm-up [Yan et al. 2026a, 4.2. Breaking the Communication Wall, ‘4.2.3. EP Communication Overlapping: Hiding EP Com…], as in Kimi K2, because a forward and a backward pass of the same micro-batch could not overlap.

Together with faster programs for the exchange, 93% of it was hidden, and its exposed share of the step decreased to less than 5% [Yan et al. 2026a, 4.2. Breaking the Communication Wall, ‘4.2.3. EP Communication Overlapping: Hiding EP Com…]. The overlap also has a cost. The programs that send the tokens occupy a part of the compute units, which reduced the efficiency of the matrix products by roughly 20% [Yan et al. 2026a, 4.2. Breaking the Communication Wall, ‘4.2.3. EP Communication Overlapping: Hiding EP Com…] in their benchmark.

**To remember.** Overlap can hide nearly the whole exchange, but it slows the computation beside it. Compare whole steps.

### Published choices

Four groups that trained large mixtures of experts have described their schedules. All of them compute one micro-batch while another communicates, or balance the memory, but their reasons differ.

| Model                | Schedule                                                                                                                                                                       | Reason given                                                                                                                                                                                                    |
|:---------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| DeepSeek-V3          | DualPipe, 16 stages                                                                                                                                                            | the exchange between experts takes as long as the computation [DeepSeek-AI et al. 2024b, Section 3.2 Training Framework, ‘3.2.1 DualPipe and Computation-Communication Overlap’]                                |
| Kimi K2              | interleaved 1F1B, 16 stages [Kimi Team 2025 (Kimi K2), Section 2.4 Training Infrastructure, ‘2.4.2 Parallelism for Model Scaling’]                                             | a second copy of weights and gradients would require more stages or more GPUs for the experts [Kimi Team 2025 (Kimi K2), Section 2.4 Training Infrastructure, ‘EP communication overlap with interleaved 1F1B’] |
| LongCat-Flash        | V-shaped (V-ZB)                                                                                                                                                                | balanced memory on all stages, with a peak below 60 GB [Team et al. 2025f, Section 5.3 Distributed Strategy for Large-scale Training]                                                                           |
| Qwen3 and Qwen3-Next | interleaved 1F1B, with boundaries between the stages chosen together with the overlap [Tessera: A Holistic Pipeline Parallelism Framework for Trill, Section 3 Tessera Design] | uneven stages (§6) (Tessera: A Holistic Pipeline Parallelism Framework for Trill)                                                                                                                               |

LongCat-Flash also updates the weights before the final check (§3), and its report states no idle time in theory [Team et al. 2025f, Section 5.3 Distributed Strategy for Large-scale Training]. None of the reports compares its schedule with another one on the same run. The table shows what has been used successfully, and does not show which schedule is the fastest.

**To remember.** When you read about a schedule in a report, look for the resource that was scarce. Your own run may lack a different one.

#### A pipeline over a slow link (research level)

If a run extends over two buildings, the link between them is slower than the network inside each. One possibility is to divide a pipeline at this link. The schedules then differ in how often they cross it.

Meta compared two of its own schedules for this case. DoraPP is an interleaved schedule with a divided backward pass [Li et al. 2026j, Section 2.1 Cross-Building Training Configurations]. In every interleaved schedule the last device sends its result back to the first one. With two chunks on each device and half of the devices in each building, a micro-batch then crosses the link three times in the forward pass. In a V-shaped schedule the message from the last to the first device is absent [Li et al. 2026j, Section 2.2 Complex Scale-Across Design Space], and the micro-batch crosses the link only twice, once on the way down the devices and once on the way back. With *v* chunks the numbers are 2*v* − 1 and *v*. In turn, its backward pass is divided more finely, which costs computation time [Li et al. 2026j, Section 2.2 Complex Scale-Across Design Space].

The test used a dense model with 17 billion parameters on 64 GPUs and two stages, one on each side of a link whose bandwidth could be reduced. DoraPP was faster while the link was fast [Li et al. 2026j, Section 4.2 Pipeline Schedules]. When the link had less than about an eighth of the full bandwidth, the V-shaped schedule was faster [Li et al. 2026j, Section 4.2 Pipeline Schedules]. The study also compared the pipeline with data parallelism across the slow link. For this dense model and a large batch, data parallelism was faster by 28% on the slowest link [Li et al. 2026j, Section 3.1 Dense Models], because it crosses the link only twice in a step. With small batches the pipeline was faster [Li et al. 2026j, Section 3.1 Dense Models], and in a second model also with many experts [Li et al. 2026j, Section 3.2 MoE Models]. Lecture 4.5 §5 treats this decision.

**To remember.** The faster schedule depends on the link. Count how often each schedule crosses the slowest one.

## 6. Uneven stages and micro-batches

**In short.** The formulas assume that all stages and all micro-batches take equal time. In real models the output layer makes the last stage slower, and the whole pipeline then runs at its pace. Micro-batches with long documents take several times as long as others, and every stage repeats the delay. In one published run such differences caused nearly as much idle time as the schedule itself, and in another more than three times as much. If the measured idle share is much higher than the formula predicts, another schedule is not the first remedy.

All schedules above were designed for passes of equal duration. A pipeline is sensitive to deviations, because each stage depends on its neighbours. Two kinds of difference are common, between the stages and between the micro-batches.

### The output layer and other uneven stages

If one stage needs more time than the others, every micro-batch is delayed there, and all other stages wait. After the pipeline has been filled, it completes micro-batches at the rate of its slowest stage.

The last stage is the usual candidate. After the last layer it multiplies the result by the output layer, which contains one vector for each entry of the vocabulary (see Lecture 2.4 §5), and computes the loss. The first stage has the embedding, but looking up a vector requires hardly any computation. The report on Llama 3 states that the output and the loss made the last stage the bottleneck [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.2 Parallelism for Model Scaling’].

**The running example.** With a vocabulary of 128,000 tokens [Grattafiori et al. 2024, Table 3] and a width of 16,384, the output layer has 2.1 billion weights. A normal layer has 3.2 billion. The matrix product of the output layer thus takes about as long as 0.65 layers. If every server held eight layers, the last one would have the work of 8.65 layers, and the whole pipeline would be about 8% slower. Without one layer it has the work of 7.65, less than the others.

> **Calculation.** Weights of the output layer: 16,384 × 128,000 = 2.1 billion; One layer: 405 ÷ 126 = 3.2 billion; 2.1 ÷ 3.2 = 0.65 layers; 8 layers and the output layer: 8.65 ÷ 8 = 8% longer; 7 layers and the output layer: 7.65

This explains why Llama 3 removed one layer from the last stage (§2). One layer was also removed from the first stage, which needs more memory for the embedding and the stored micro-batches [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.2 Parallelism for Model Scaling’]. With eight chunks on each server, the 126 layers thus result from 128 places. Teams that design a model and its training together can choose the number of layers so that it suits the pipeline.

In mixtures of experts the layers themselves differ, for example dense layers at the beginning and layers with experts after them. Equal numbers of layers are then a poor division. With overlap even equal work is not sufficient, because a chunk with little communication gains less from it than another. In an experiment with 128 GPUs at Alibaba, stages with equal calculated work had a bottleneck 1.14 times as slow as stages that were divided by the times measured with overlap [Tessera: A Holistic Pipeline Parallelism Framework for Trill, Section 2.3.2 Variable Overlap Efficiency].

**To remember.** The slowest stage sets the pace. Divide the layers by times measured with all overlap switched on, and count the output layer as part of a layer.

### Uneven micro-batches

Micro-batches with the same number of tokens can still differ in their work. When documents are packed into sequences and a mask restricts attention to each document (see Lecture 2.5 §2), the work of attention increases with the square of the document’s length. A micro-batch with one long document can therefore take longer than one with many short documents.

The effect can be seen in the small example with alternating passes. Let the first micro-batch take five times as long as each of the others. The work of a stage increases from 24 to 36 ticks, but the step from 33 to 81. Each stage is idle for 56% of the step. If the same work were divided equally, the step would take only 49.5 ticks. The reason is the dependence between the stages. The slow micro-batch occupies one stage after another, and while it is on one of them, the following stages have nothing to do. Figure 2 shows that the other schedules suffer in the same way.

> **Calculation.** Ticks with one micro-batch five times as long: Work of a stage: (5 + 7) × 3 = 36 ticks; Step: 81 ticks; Idle: 81 − 36 = 45, or 45 ÷ 81 = 56%; The same work in equal parts: 36 + 3 × 4.5 = 49.5 ticks, of which 27% idle

A published measurement shows the same effect. In a run with the model Hy4-preview on more than 11,000 GPUs, Tencent traced one step with micro-batches whose durations differed by more than a factor of five [Fan et al. 2026b, 3.2. Inter-MB Imbalance]. The pipeline was idle for 46% of the step [Fan et al. 2026b, 3.2. Inter-MB Imbalance], whereas a balanced schedule would have been idle for about 10% [Fan et al. 2026b, 3.2. Inter-MB Imbalance]. The software had balanced the number of tokens, but not the work of attention [Fan et al. 2026b, 3.2. Inter-MB Imbalance].

The remedy concerns the data and not the schedule. Documents can be distributed so that the work of attention is similar in all micro-batches, or a long document can be divided over more GPUs (see Lecture 4.2 §3). With such a method, the same team reduced the idle share of another run, on 2,048 GPUs, from 36% to 14% [Fan et al. 2026b, 6.3. Production Speedup].

**To remember.** One slow micro-batch delays every stage. Balance micro-batches by their work, including attention, and not by their number of tokens.

### From a measured step to the cause

A profile of a training step shows how long each stage was idle, but not why. The comparison with the formula is a first test. If both agree, the schedule is the limit, and the methods of §2 to §4 can help. If the measured share is much higher, the cause lies elsewhere.

| Observation                                                     | Probable cause                            | First step                                                              |
|:----------------------------------------------------------------|:------------------------------------------|:------------------------------------------------------------------------|
| Idle share as calculated                                        | filling and emptying the pipeline         | more micro-batches or chunks, divided backward pass                     |
| One stage is always busy, all others wait regularly             | uneven stages                             | measure the time of each stage, and move a layer                        |
| Waiting begins at one micro-batch and moves from stage to stage | uneven micro-batches                      | compare the durations of the micro-batches with their longest documents |
| A gap of similar length after every pass                        | messages between the stages               | check that they are sent asynchronously and divided among the GPUs      |
| All stages compute without a gap, but the step is long          | exchange between experts, or slow kernels | see §5, and Lecture 1.4 §4                                              |

The assignment in the table is our own summary of the mechanisms described in this lecture.

**To remember.** Calculate the idle share first, and compare it with the measured one. A large difference indicates uneven stages or micro-batches, which a different schedule does not remove.

Idle time in two large runs

Two companies have published how the idle time of large runs was composed. Both describe their own system. Alibaba used interleaved 1F1B. For the run described here, Tencent does not name the schedule.

**Alibaba, Qwen3-Next on 8,192 GPUs.** The authors analysed two runs, and this was the more favourable one. With the improved division of the stages, the pipeline was still idle for 835 ms, or 8.5% of a step [Tessera: A Holistic Pipeline Parallelism Framework for Trill, Section 6.2 End-to-End Production Performance]. Of this, 469 ms were due to filling and emptying the pipeline, and 366 ms to stages that remained uneven [Tessera: A Holistic Pipeline Parallelism Framework for Trill, Section 6.2 End-to-End Production Performance]. These are 4.8% and 3.7% of the step. The part of the exchange between experts that the overlap did not hide took a further 8.3% [Tessera: A Holistic Pipeline Parallelism Framework for Trill, Section 6.2 End-to-End Production Performance], and in the less favourable run 38.9% [Tessera: A Holistic Pipeline Parallelism Framework for Trill, Section 6.2 End-to-End Production Performance]. In a third run with a trillion parameters, the better division and overlap increased the throughput by about 13% [Tessera: A Holistic Pipeline Parallelism Framework for Trill, Section 6.2 End-to-End Production Performance], of which about 9 points were attributed to the balance of the stages [Tessera: A Holistic Pipeline Parallelism Framework for Trill, Section 6.2 End-to-End Production Performance].

> **Calculation.** Idle time of one run at Alibaba: 835 ms are 8.5%, so the step takes 0.835 ÷ 0.085 = 9.8 s; Filling and draining: 469 ms, or 4.8%; Uneven stages: 366 ms, or 3.7%

**Tencent, 2,048 GPUs.** The method that balances attention reduced the idle share as described above. Throughput increased 1.25 times on average [Fan et al. 2026b, 6.3. Production Speedup] compared with the scheduler of Megatron-Core.

The two results cannot be added or ranked, because the models, the data, and the clusters differ.

**To remember.** In both cases the gain came mainly from better balance, and neither company reports a change of the schedule.

## 7. Choosing a schedule

**In short.** First ask whether the model needs a pipeline at all. Then calculate the idle share and the activations of the first stage for the simplest schedule. More chunks are the first remedy for idle time, and a divided backward pass or a V-shaped placement follow if memory or messages limit the number of chunks. Uneven stages and micro-batches are corrected before a more complicated schedule is adopted.

The following order begins with the decisions that have the largest effect and need the least information, so that most possibilities are excluded early.

**1. Is a pipeline needed?** The training state can also be divided over many servers without a pipeline (see Lecture 4.1). A pipeline is useful if this would leave too few tokens for each GPU, or if the gathers of this division cannot be hidden (see Lecture 4.1 §2). If other ways are sufficient, there is no pipeline and no idle time of this kind. A slow link, for example between two buildings, is not by itself a reason for a pipeline: in tests at Meta, data parallelism across the link was faster for a dense model with a large batch [Li et al. 2026j, Section 3.1 Dense Models], whereas the pipeline was faster for a model with many experts [Li et al. 2026j, Section 3.2 MoE Models] (see Lecture 4.5 §5). A model with 952 billion parameters was trained without a pipeline [EUROPA 2026, 1T MoE on JUPITER, The machine and its constraints], on servers whose GPUs have fast access to a large host memory. Larger memories also shorten pipelines. For one model, the developers of Megatron-Core use 4 stages on GPUs with 192 GB, where 8 are needed with 80 GB [Yan et al. 2026a, 9.2. Case Study: Tuning DeepSeek-V3 on GB200 and H100, ‘Why This Parallelism Layout?’].

**2. How many micro-batches does each pipeline receive?** Divide the batch by the number of pipelines and by the size of a micro-batch, and calculate the idle share. If it is only a few per cent, the simple alternating schedule is sufficient.

**3. How many chunks?** Increase the number of chunks until the idle share is acceptable, or until the time of a message is no longer small compared with that of a chunk. This changes only the placement of the layers and is available in the common frameworks.

**4. Does the first stage have enough memory?** Estimate the activations of all layers for one micro-batch, multiplied by the factor of §2. If they do not fit, recompute the inexpensive ones first. A V-shaped schedule balances the memory of all stages.

**5. Is a divided backward pass worthwhile?** It is, if the idle share is still large, for example because there are few layers for each device or few micro-batches. The update without a common wait has to be implemented as well, which changes the end of every step.

**6. Does the measured step agree with the calculation?** If not, balance the stages and micro-batches (§6) before changing the schedule.

**The running example.** The step has 2,048 sequences for 8,192 GPUs. A division of the training state alone would leave a quarter of a sequence for each GPU, so a pipeline is useful. The batch is divided among 64 pipelines, and each receives 32 micro-batches. By our calculation, the simple schedule is idle for 32% of the step. Eight chunks would reduce this to 5.5%, and each message takes 5% of the forward pass of a chunk, during which other work can proceed. The first stage has to hold the activations of 126 layers and slightly more. By our estimate they do not fit, so this is the most critical point of the plan and has to be measured before the schedule is adopted (§1). On 16,384 GPUs the calculated idle share increases to 10%. A divided backward pass could reduce it further, but the batch would be the more important question.

For mixtures of experts, the exchange between experts comes before step 3. It determines whether a schedule with overlap is required, and this limits the further choice (§5). Lecture 4.5 combines the number of stages with all other decisions.

**To remember.** Begin with the simplest schedule and its calculated idle share. Add a more complicated one only for a limit that you have identified.

## 8. Summary

**In short.** In the usual schedule, with one chunk on each device and with stages and micro-batches that take equal times, a pipeline waits for the time of (stages − 1) micro-batches in every step. Its first stage stores the activations of the whole model for one micro-batch. Three ideas reduce this: thinner chunks, a divided backward pass, and a balanced placement. In two published runs, uneven stages or micro-batches caused a large part of the idle time.

- **Idle time.** It arises because the pipeline is filled and emptied in every step. With equal pass times and an undivided backward pass, its share is (stages − 1) ÷ (chunks × micro-batches + stages − 1).
- **Batch.** At a fixed batch, more copies of the model leave fewer micro-batches for each pipeline and increase the idle share.
- **Memory.** Alternate forward and backward passes. The first stage stores the most, and additional stages do not change this amount.
- **Conditions.** “Zero” idle time assumes equal pass times and an update without a common wait.
- **Experts.** The exchange between experts can cost more than the idle time. A schedule hides it with the computation of another micro-batch.
- **Balance.** The slowest stage sets the pace, and one slow micro-batch delays all stages.

| Schedule                                   | Idle time, relative to 1F1B | Activations of the fullest device                                   | Messages, relative to 1F1B | Condition                        |
|:-------------------------------------------|:----------------------------|:--------------------------------------------------------------------|---------------------------:|:---------------------------------|
| All forward passes first (GPipe)           | 1                           | all micro-batches                                                   |                          1 |                                  |
| Alternating (1F1B)                         | 1                           | as many micro-batches as stages                                     |                          1 |                                  |
| Interleaved 1F1B, *v* chunks               | 1/*v*                       | more than 1F1B: about 1.5 times for two chunks, 1.1 times for eight |                        *v* | enough layers and fast messages  |
| Divided backward pass, same memory (ZB-H1) | 1/3                         | as 1F1B                                                             |                          1 | equal pass times                 |
| Divided backward pass, more memory (ZB-H2) | 0                           | nearly twice 1F1B                                                   |                          1 | equal pass times, no common wait |
| V-shaped (ZB-V, V-ZB)                      | 0                           | as 1F1B, balanced                                                   |                          2 | equal pass times, no common wait |

The table assumes enough micro-batches: at least as many as stages, and nearly twice as many for the values of ZB-H2 and of interleaving. With fewer, these two store less, and ZB-H2 also waits.

## 9. Open questions

- **Which schedule is the fastest in a large run?** No text we found compares DualPipe, a V-shaped, and an interleaved schedule on the same model and thousands of GPUs. The largest direct comparison of two schedules used 512 GPUs (§2).
- **How do the finer schedules behave with uneven micro-batches?** Both production studies of §6 traced runs with interleaved chunks. In our simulation the other schedules lose much time as well, but no measurement is known to us.
- **How large are the activations of a production run?** Our estimate for the first stage of Llama 3 exceeds the memory of the GPU, although the run needed no recomputation. A published memory budget for each stage would show whether a layer stores less than the formula predicts, or the first stage stored fewer micro-batches.
- **Can large models be trained without a flush?** If the tolerance of some optimisers to delayed gradients holds for frontier models, most of the idle time treated here would disappear.

## 10. Check yourself

**Explain**

1.  Why does the first stage of a pipeline with alternating passes store the most activations, and why do more stages not reduce this amount?
2.  Why can the weight gradient of a layer be computed later, but not its input gradient? What does a schedule gain from this?

**Estimate**

3.  A pipeline has 12 stages and receives 24 micro-batches in a step. What share of the step is each stage idle with alternating passes, and with four chunks on each device?
4.  The model of Lecture 1.1 has 80 layers of width 8,192. It is trained with 8 stages of eight GPUs, which divide all activations of a layer equally. A step has 16 micro-batches of one sequence with 4,096 tokens. How large are the activations on each GPU of the first stage with alternating passes, if a layer stores 34 bytes × tokens × width? How large are they on the last stage?

**Diagnose**

5.  A run with 9 stages, 3 chunks on each device, and 30 micro-batches is idle for 40% of the step. What does the formula predict? What do you examine first, and why not the schedule?
6.  A team divides the 64 layers of a model equally among 8 stages. In the profile the last stage is always busy, and all others wait for a short time after every micro-batch. What is the cause, and what would you change?

**Decide**

7.  A pipeline has 6 stages and receives 6 micro-batches, and the first stage has hardly any free memory. The batch cannot be increased. Compare two chunks on each device with a divided backward pass at equal memory.
8.  A mixture of experts is distributed so that the exchange between experts takes 35% of the step. The idle share of the pipeline is 6%. A colleague proposes ZB-H2. What do you recommend?

Answers

1.  The backward pass reaches the first stage last, so its activations are kept longest, and it holds as many micro-batches as there are stages. With twice as many stages it holds twice as many micro-batches, but only half as many layers. The product stays the same (§1).
2.  The preceding stage needs the input gradient to continue the backward pass. Nothing needs the weight gradient before the update. It can therefore be moved into gaps in which the stage would otherwise wait (§3).
3.  11 ÷ (24 + 11) = 31%, and 11 ÷ (96 + 11) = 10% (§1, §2).
4.  The first stage stores the activations of all 80 layers for one micro-batch: 34 × 4,096 × 8,192 × 80 ÷ 8 = 11.4 GB. The last stage stores one micro-batch for its 10 layers, which is 1.4 GB (§1).
5.  8 ÷ (3 × 30 + 8) = 8%. The measured share is five times as high, so filling and emptying the pipeline explains only a small part. Compare the durations of the micro-batches first, above all if the data contain long documents, and then those of the stages. Another schedule would mainly reduce the 8% (§6).
6.  The last stage also computes the output layer and the loss, so it sets the pace. Measure how long these two take. If they need more time than one layer, move a layer to another stage. If they need less, as in the running example (0.65 layers), the stage that receives the layer would have nine and become the new bottleneck. The model is then better designed with 63 layers (§6).
7.  With alternating passes the idle share is 5 ÷ 11 = 45%. Two chunks halve the idle time, which gives 5 ÷ 17 = 29%. They need no more memory here, because the first stage already stores all 6 micro-batches, but they double the messages. The divided backward pass reduces the idle time to a third if the passes take equally long. In ticks, the work is 6 × 3 = 18 and the idle time 5 in place of 15, so the share is 5 ÷ 23 = 22%, at the same memory and without additional messages. With shorter weight gradients the gain is smaller. Measured pass times and the speed of the messages decide (§2, §3).
8.  ZB-H2 could remove at most the 6% and needs nearly twice the memory for activations. The exchange between experts is the larger loss, so choose a schedule that hides it: interleaved 1F1B with overlap, or DualPipe if there is memory for a second copy of the weights (§5).

## 11. Limits of the evidence

**In short.** The formulas for idle time follow from counting, for stages and micro-batches of equal duration. The measured gains come mostly from the authors of each schedule, on at most a few dozen GPUs. Reports on large runs describe one schedule each. Several conclusions about the running example are our own estimates.

- **Small comparisons by the authors of the methods.** The gains of the Zero Bubble and V-shaped schedules were measured on up to 32 and 40 A100 GPUs, against the implementation of 1F1B in Megatron-LM at that time. We found no independent repetition.
- **One schedule for each large run.** DeepSeek-V3, Kimi K2, LongCat-Flash, and Llama 3 give reasons for their choice, but no measured comparison with another schedule. The gains reported by Alibaba and Tencent are measured by the operators of the systems.
- **Simulated and calculated values.** The small example and the three figures are simulations with fixed pass times. They reproduce the formulas and three idle shares published by the authors of Zero Bubble, but they contain no variation between runs. The V-shaped schedule in Figure 3 is our approximation. With equal pass times it waits longer than the published one, and its position depends on an assumption about the activations that are released early.
- **The running example.** The report on Llama 3 states neither the number of chunks nor the size of a micro-batch. The eight chunks are inferred, one sequence in each micro-batch is assumed, the compute rate is half of the peak, and the activations are assumed to be divided completely by sequence parallelism. The estimated memory of the first stage contradicts the report, so the example shows a method and does not reconstruct the run.
- **Older systems.** GPipe, PipeDream, and Chimera are described as later papers present them, because we do not hold the original texts.

General statements without a coloured underline are common knowledge in the field or our own conclusions.

**To remember.** The formula for the idle time holds for even stages and micro-batches. For the gain of a schedule, ask who measured it, on how many GPUs, and at which memory.

## Further reading

- Narayanan et al., *Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM* (2021): the idle time of a pipeline, alternating and interleaved schedules, and the division of messages, all in §2 and §4 of the paper (Narayanan et al. 2021).
- Qi et al., *Zero Bubble Pipeline Parallelism* (2023): the divided backward pass, with timelines of all schedules (Qi et al. 2023).
- Qi et al., *Pipeline Parallelism with Controllable Memory* (2024): the rule for the memory of a schedule, and the V-shaped family (Qi et al. 2024).
- DeepSeek-AI, *DeepSeek-V3 Technical Report* (2024), §3.2: DualPipe (DeepSeek-AI et al. 2024b).
- Fan et al., *HyDra* (2026), §3: a traced step of a large run, and the effect of one slow micro-batch (Fan et al. 2026b).

## References

- Closing the Gaps in PyTorch Pipeline Parallelism: CUDA Graph. Closing the Gaps in PyTorch Pipeline Parallelism: CUDA Graphs, Memory and Overlap. https://docs.pytorch.org/devlogs/distributed/2026-12-16-closing-the-gaps-in-pytorch-pipeline-parallelism/
- DeepSeek-AI 2025, DualPipe repository. deepseek-ai/DualPipe. https://github.com/deepseek-ai/DualPipe
- DeepSeek-AI et al. 2024b. DeepSeek-V3 Technical Report. https://arxiv.org/abs/2412.19437
- EUROPA 2026, 1T MoE on JUPITER. Training a 1T-Parameter MoE on EU public infrastructure with PyTorch and TorchTitan. https://pytorch.org/blog/training-a-1t-parameter-moe-on-eu-public-infrastructure-with-pytorch-and-torchtitan/
- Fan et al. 2026b. HyDra: Demystifying and Taming Dynamic Context Parallelism at Production Scale. https://arxiv.org/abs/2609.34318
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Kimi Team 2025 (Kimi K2). Kimi K2: Open Agentic Intelligence. https://arxiv.org/abs/2507.20534
- Korthikanti et al. 2022. Reducing Activation Recomputation in Large Transformer Models. https://arxiv.org/abs/2205.05198
- Li et al. 2026j. ScaleAcross Explorer: Exploring Communication Optimization for Scale-Across AI Model Training. https://arxiv.org/abs/2605.24326
- Liang et al. 2024. TorchTitan: One-stop PyTorch native solution for production ready LLM pre-training. https://arxiv.org/abs/2410.06511
- Liu et al. 2023a. Hanayo: Harnessing Wave-like Pipeline Parallelism for Enhanced Large Model Training Efficiency. https://arxiv.org/abs/2308.15762
- Narayanan et al. 2021. Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM. https://arxiv.org/abs/2104.04473
- PyTorch 2.15 Release Blog. PyTorch 2.15 Release Blog. https://pytorch.org/blog/pytorch-2-15-release-blog/
- Qi et al. 2023. Zero Bubble Pipeline Parallelism. https://arxiv.org/abs/2401.10241
- Qi et al. 2024. Pipeline Parallelism with Controllable Memory. https://arxiv.org/abs/2405.15362
- Sea AI Lab 2025, Zero Bubble blog post. Zero Bubble Pipeline Parallelism. https://sail.sea.com/blog/articles/56
- Sun et al. 2024a. Seq1F1B: Efficient Sequence-Level Pipeline Parallelism for Large Language Model Training. https://arxiv.org/abs/2406.03488
- Sun et al. 2024b (AdaPipe). AdaPipe: Optimizing Pipeline Parallelism with Adaptive Recomputation and Partitioning. https://pacman.cs.tsinghua.edu.cn/~cwg/publication/10-1145-3620666-3651359/10-1145-3620666-3651359.pdf
- Team et al. 2025f. LongCat-Flash Technical Report. https://arxiv.org/abs/2509.01322
- Team et al. 2026b. Kimi K3: Open Frontier Intelligence. https://arxiv.org/abs/2607.24653
- Tessera: A Holistic Pipeline Parallelism Framework for Trill. Tessera: A Holistic Pipeline Parallelism Framework for Trillion-Parameter Heterogeneous MoE Training (Operational Systems). https://www.usenix.org/system/files/osdi26-hu-weifang.pdf
- Yan et al. 2026a. Scalable Training of Mixture-of-Experts Models with Megatron Core. https://arxiv.org/abs/2603.07685
- Zmushko et al. 2026. One-Step Gradient Delay is Not a Barrier for Large-Scale Asynchronous Pipeline Parallel LLM Pretraining. https://arxiv.org/abs/2606.30634
