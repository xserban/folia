# Sharded data parallelism

Source: https://xserban.github.io/folia/frontier-systems/posts/f4-sharded-data-parallelism/ · Version 0.30 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Grattafiori et al. 2024, Table 4], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how accelerators that process different data can share one copy of the training state, what they have to exchange for it, and when this costs time. This lecture builds on 1.1, which counts the memory and the traffic of a step, and on 1.2 for the links. Lecture 4.2 continues with the split of single layers.*

## Introduction

Data parallelism is the simplest way to train a model on many accelerators. Every accelerator holds the whole model and processes its own part of the data, and all of them average their gradients before the weights are updated. Its limit is memory. Training requires about 16 bytes for each parameter (see Lecture 1.1 §3), so a model with 70 billion parameters would occupy 1.12 TB on every accelerator, whereas an H100 has 80 GB.

Most of this state is replicated without need. The optimiser state is used only at the end of a step, and the weights of a layer only while that layer computes. *Sharded data parallelism* therefore divides the state over the accelerators. Each one keeps one part of every tensor, called a *shard*, and receives the rest from the others shortly before it is needed. The memory for each accelerator falls almost in proportion to their number, and the price is additional communication.

Lecture 0.2 §2 described the trainer as one system of a larger stack, and the five parts of its step. Part 4 examines how this step is divided over many accelerators, and this lecture follows each tensor through it. It asks which tensors can be divided, when they have to be exchanged, what this costs, and when it can proceed while the accelerator computes. The last answer depends on two quantities: the bandwidth that a group of accelerators reaches, which differs by a factor of up to eight with the placement of the group, and the number of tokens that an accelerator processes at once. The intermediate results of these tokens, the activations, occupy memory as well, so the lecture also treats the methods that reduce them.

**Outline.** The background section recalls two operations, defines the running example, and explains which bandwidth a group reaches. §1 follows the training state through one step, and §2 derives when the gathers of the weights are hidden behind computation. §3 explains why large runs also divide the model, and §4 treats slower networks. §5 is about optimisers that need whole matrices. §6 and §7 reduce the activations and the state further. §8 orders the decisions and compares full division with split layers. How much they differ depends on the rate of the exchanges inside a server.

**To remember.** Copies of the training state are needed only for a moment. Dividing it saves memory, and each saving has to be compared with the exchange that it causes.

## Background: shards and the running example

**In short.** A tensor that is distributed over a group can be present as copies, as partial sums, or as shards. A reduce-scatter turns partial sums into finished shards, and a gather turns shards into copies. If all GPUs of each server belong to the group, one copy for each server crosses the network, and all network cards of the server share the work. If the group has only one GPU in each server, each GPU has to receive everything through its own card.

### Copies, sums, and shards

Consider a group of accelerators that process different data. Each accelerator is a *member* of the group. Programs call it a rank. Lecture 1.5 §2 distinguished three states of a tensor in such a group: every member holds the full tensor (*replicated*), one term of a sum (*partial*), or one piece (*sharded*). The gradients after a backward pass are partial, because each member has computed them from its own data only.

Two collectives change the state. A reduce-scatter adds up the partial values and leaves each member with one finished shard of the sum. An all-gather, called *gather* in this lecture, collects the shards, so that every member holds the full tensor. In a ring, each of them is one trip, on which a member sends slightly less than the whole tensor: three quarters of it in a group of four, and 63/64 in a group of 64. An all-reduce is a reduce-scatter followed by a gather, and takes two trips.

**To remember.** A reduce-scatter turns partial sums into shards, and a gather turns shards into copies. Each sends the tensor almost once.

### The running example

We train the model of Lecture 1.1, with 70 billion parameters in 80 layers of width 8,192. Weights and gradients are stored in 16 bits, and the optimiser is Adam. The machine consists of eight servers with eight H100s each. The 64 GPUs form one data-parallel group, so each GPU is a member of its own and no layer is split. In one step, each GPU processes 16,384 tokens, for example four sequences of 4,096. It can process them together, in a single forward and backward pass. We call this *one pass*. It can also process them in several passes, one part of the tokens after the other, and add up the gradients (§2). Unless stated otherwise, a step has one pass.

An H100 has a peak rate of 989 TFLOP/s. For expected times we calculate with half of it, 494.5 TFLOP/s. This is an assumption, and Lecture 1.1 calculated with the full peak rate, so that its steps are shorter. Llama 3 reports 41 to 43% for its largest model with sequences of 8,192 tokens [Grattafiori et al. 2024, Table 4]. Each server has eight network cards of 50 GB/s, one for each GPU, and links of 450 GB/s between its GPUs (see Lecture 1.2 §4). In §3 the group grows to the 512 GPUs of Lecture 1.1.

**To remember.** The example has 70 billion parameters in 80 layers, 64 GPUs in eight whole servers, 16,384 tokens for each GPU in a step, and 494.5 TFLOP/s.

### Which bandwidth counts

A gather over several servers has to cross the network. How long this takes depends on how the group is distributed over the servers.

**A small example.** Two servers have two GPUs each: A1 and A2 in the first, B1 and B2 in the second. Each GPU holds one of four pieces of a tensor of 8 GB, or 2 GB. At the end all four GPUs need the whole tensor. The first server lacks the two pieces of B1 and B2, 4 GB together.

- *Each GPU receives its own copy.* A1 receives both pieces through its network card, and so does A2. Each card receives 4 GB, which takes 80 ms at 50 GB/s. The same bytes have entered the server twice.
- *One copy for each server.* A1 receives only the piece of B1, and A2 only that of B2. Each then passes its piece on inside the server, where the links are nine times as fast. Each card receives 2 GB, which takes 40 ms. [Calculation: Two servers with two GPUs each: The server lacks half of the tensor: 4 GB; Own copies: 4 GB for each card ÷ 50 GB/s = 80 ms; One copy: 2 GB for each card ÷ 50 GB/s = 40 ms, with four GPUs 1 GB and 20 ms; Inside the server each GPU passes on its own piece and the received one, 4 GB at 450 GB/s: 8.9 ms, at the same time]

Each GPU still receives the 6 GB that it lacks, but 4 GB of them inside the server. With four GPUs in each server the second way takes 20 ms, and the first still 80 (Figure 1).

A reduce-scatter takes the same route in the opposite direction. The GPUs of a server first add up their values, so that only one sum for each number leaves the server, and the cards share these sums. An exchange in which every GPU needs different data (an *all-to-all*, §5) has no such saving: between servers, each GPU has only the 50 GB/s of its own card [How to Scale Your Model, Ch. 12, ¶102].

**Figure 1.** What enters one of two servers when a tensor of 8 GB is gathered. If each GPU receives its own copy, every network card has to carry all 4 GB that the server lacks. If one copy enters the server, the cards share it, and the GPUs exchange the pieces over the fast links. *Try:* choose one GPU in each server. Nothing can be shared, and the two ways take the same time. *Simplified:* our calculation with 50 GB/s for each card.

We use two names for the extreme cases.

- A **whole-server group** is a group of whole servers: it contains all GPUs of each of its servers. On H100 servers, the rated speed of the eight cards together allows about 400 GB/s for a gather or a reduce-scatter [How to Scale Your Model, Ch. 12, ¶94].
- A **rail group** has one GPU in each server. The GPUs at the same position in all servers are called a rail [He et al. 2026d, III-D Zero-SM Collectives, ‘III-D 2 Hierarchical AllGather’]. Each GPU has only its own card, with 50 GB/s.

**What the libraries reach.** The rate of a gather is the number of bytes that each GPU receives, over the network and inside the server, divided by the time. It can therefore exceed the 50 GB/s of a card. On H100 servers with eight such cards, gathers of 2 GiB over 4 to 32 servers reached 262 to 327 GB/s [Shteingart et al. 2026, Table 28] for each GPU. Another team measured 320 to 350 GB/s [Hugging Face, Smol Training Playbook, We can see 4 such EFA devices per each PCIe switch, ‘GPU-to-GPU Internode Communication’] for all-reduces over 3 to 16 servers. Small buffers are slower: with 128 MiB and 32 servers, a gather reached at most 120 GB/s [Shteingart et al. 2026, Table 28].

The 64 GPUs of the example form a whole-server group. We calculate with 300 GB/s, a rounded value from the measurements on eight servers with buffers of 1 to 2 GiB, the size of one layer. For rail groups we use the 50 GB/s of the card, of which 42 to 43 [Hugging Face, Smol Training Playbook, We can see 4 such EFA devices per each PCIe switch, ‘GPU-to-GPU Internode Communication’] were measured between two GPUs, each with four cards of 12.5 GB/s, on two to four servers. With five or more, the default setting of the library reached only half of this [Hugging Face, Smol Training Playbook, We can see 4 such EFA devices per each PCIe switch, ‘GPU-to-GPU Internode Communication’], and another setting restored the rate [Hugging Face, Smol Training Playbook, We can see 4 such EFA devices per each PCIe switch, ‘GPU-to-GPU Internode Communication’].

**To remember.** Count the GPUs of each server that belong to the group. Their network cards share the bytes that enter the server, so a whole-server group on H100s is about six to eight times as fast as a rail group.

Measured gathers, and what the rates mean

The rates follow the convention of NVIDIA’s test programs. For a gather it is the bytes that one GPU receives, divided by the time. If each GPU received its own copy, nearly all of these bytes would pass through its own card, and over 32 servers the rate could not exceed about 51 GB/s. The measured rates are far higher for large buffers, so one copy serves several GPUs. The table lists the measurements for a gather on H100 servers with eight cards of 50 GB/s (Shteingart et al. 2026). The first value belongs to one protocol of the library NCCL, the second to another.

> **Calculation.** Own copies over 32 servers: Received by each GPU: 255/256 of the tensor, of which 248/256 come from other servers; Limit: 50 GB/s × 255 ÷ 248 = 51.4 GB/s

| Buffer  | 4 servers | 8 servers | 16 servers | 32 servers |
|:--------|----------:|----------:|-----------:|-----------:|
| 128 MiB |  207, 267 |   90, 250 |    51, 209 |    32, 120 |
| 512 MiB |  314, 288 |  258, 296 |   126, 292 |    92, 271 |
| 1 GiB   |  321, 300 |  309, 293 |   217, 303 |   166, 296 |
| 2 GiB   |  322, 307 |  327, 303 |   284, 297 |   262, 305 |

With the wrong protocol, a gather of 128 MiB over 32 servers is thus almost four times slower. The values for the reduce-scatter are nearly the same.

The rated values explain the upper end. In a gather over eight servers, each server lacks 7/8 of the tensor. If one copy of it enters through the eight cards, this takes about 2.2 ms for each GB of the tensor. The exchange inside the server takes less, so the cards set the upper bound, which is 450 GB/s in the convention of the tests. The measurements in the table used a ring over all GPUs. With eight servers, 63/64 of the tensor then passes from server to server, and the bound is 400 GB/s.

> **Calculation.** A gather over eight whole servers at rated speed: Network: 7/8 ÷ (8 × 50 GB/s) = 2.19 ms for each GB of the tensor; Inside: each GPU receives 63/64 − 7/64 = 7/8 from its neighbours, ÷ 450 GB/s = 1.94 ms, at the same time; In the convention of the tests: 63/64 ÷ 2.19 ms = 450 GB/s; In a ring over all GPUs: 63/64 ÷ (8 × 50 GB/s) = 2.46 ms, or 400 GB/s

**To remember.** Use a rate that was measured with buffers of the same size and with a similar number of servers.

Symbols used in formulas

The open text explains each quantity in words. The few formulas use the symbols of Lecture 1.1 and some new ones.

| Symbol          | Meaning                                                              | In the example            |
|:----------------|:---------------------------------------------------------------------|:--------------------------|
| $N$, $N_u$  | parameters of the model, and of the unit that is gathered at once    | 70 billion, 0.875 billion |
| $p$          | members of the group                                                 | 64                        |
| $p_{\mathrm{sh}}$, $p_{\mathrm{rep}}$  | members that share one state, and number of copies of the state (§3) |                           |
| $e$          | bytes for each number that is sent                                   | 2                         |
| $n_{\mathrm{rk}}$          | tokens that a member processes in one pass                           | 16,384                    |
| $P_{\mathrm{eff}}$          | compute rate that is reached                                         | 494.5 TFLOP/s             |
| $B$          | bandwidth that the group reaches for each member                     | 300 GB/s                  |
| $L$, $h$ | layers, width                                                        | 80, 8,192                 |

Papers write $\Psi$ or $W$ for the number of parameters, and $N_d$, $G$, or $F$ for the number of members.

**To remember.** Compare the symbols before combining formulas from two papers.

## 1. One step with a divided state

**In short.** Weights, gradients, and optimiser state are needed at different moments of a step. Dividing the optimiser state and the gradients saves most of the memory and sends no additional bytes, because the exchange of the gradients is only replaced by an exchange of the updated weights. Dividing the weights as well makes the memory proportional to the share of each member, but every layer then has to be gathered twice, which increases the bytes by half.

Dividing a tensor is possible only if a member can do without most of it for some time.

### When each tensor is needed

A training step consists of a forward pass, a backward pass, and the update by the optimiser.

- **Weights.** Every layer needs its weights twice, once in the forward pass and once in the backward pass. Between these two moments, and while other layers compute, they are not used.
- **Gradients.** The gradient of a layer is created in the backward pass, starting with the last layer. It is needed again only for the update.
- **Optimiser state.** The master copy of the weights and the two moments of Adam are used only in the update. This is 12 of the 16 bytes for each parameter.

Adam treats each number by itself: the new value of a weight depends only on its own gradient and its own state. A member can therefore update one part of the weights without knowing the rest.

Plain data parallelism does not use this freedom. PyTorch’s implementation, DDP, keeps a full copy of the model on each device [Zhao et al. 2023, 2.1. Model Replication] and therefore requires that a single GPU can hold all parameters, gradients, and optimiser states [Zhao et al. 2023, 2.1. Model Replication]. All copies perform the same update with the same averaged gradient, so 64 members calculate the same result 64 times. The method that removes this repetition is ZeRO, short for Zero Redundancy Optimizer (Rajbhandari et al. 2019).

**To remember.** The optimiser state is used once in a step, and the weights of a layer twice for a short time. All other copies of them are redundant.

### A small example

Four accelerators, A to D, train a model with 1 billion parameters in four equal layers. Weights and gradients occupy 2 GB each, and the optimiser state 12 GB. The state is 16 GB in total, or 4 GB for each layer.

> **Calculation.** State of the small model: Weights: 1 billion × 2 bytes = 2 GB, gradients the same; Optimiser state: 1 billion × 12 bytes = 12 GB; Sum: 2 + 2 + 12 = 16 GB, and for each of the four layers 0.5 + 0.5 + 3 = 4 GB

**Full copies.** Each accelerator holds all 16 GB. In the backward pass each obtains a gradient from its own data. Take one single weight, for which the four gradients are 2, 4, 1, and 1. An all-reduce gives everyone the average, 2, and all four apply the same update. For the 2 GB of gradients the two trips of the ring send 3 GB from each accelerator.

**Stage 1: the optimiser state is divided.** Accelerator A keeps the optimiser state for the first quarter of the parameters, B for the second, and so on. A needs the averaged gradient only for its own quarter, which is what a reduce-scatter delivers. It updates this part of the weights, and at the end of the step a gather gives everyone all updated weights [Rajbhandari et al. 2019, Section 5.1 P os : Optimizer State Partitioning]. The first trip of the ring thus carries gradients, and the second carries weights in their place. The traffic remains 3 GB.

**Stage 2: the gradients are divided too.** As soon as the backward pass has finished a layer, its gradient is sent and added up, and each accelerator keeps only its own quarter and releases the memory of the rest [Rajbhandari et al. 2019, Section 5.2 P g : Gradient Partitioning]. The traffic is again 3 GB.

**Stage 3: the weights are divided too.** Each accelerator now holds a quarter of every tensor, 4 GB in total. It therefore lacks three quarters of the weights of each layer, and cannot compute any layer without the other accelerators. The step therefore proceeds as follows.

1.  *Forward pass, layer 1.* The accelerators gather the weights of layer 1. A holds 0.125 GB of them, receives 0.375 GB, computes, and discards what it has received [Rajbhandari et al. 2019, Section 7.2 ZeRO -DP Communication Volume, ‘7.2.2 Communication Volume with P o ​ s + g +…].
2.  *Layers 2 to 4* follow in the same way.
3.  *Backward pass, layer 4.* The weights of layer 4 are gathered once more [Rajbhandari et al. 2019, Section 7.2 ZeRO -DP Communication Volume, ‘7.2.2 Communication Volume with P o ​ s + g +…], because they were discarded. The backward pass produces the gradient of the layer, a reduce-scatter distributes it, and A keeps a quarter.
4.  *Layers 3 to 1* follow in this order.
5.  *Update.* Each accelerator updates its quarter of the weights. No further exchange is needed, because the next forward pass gathers the new weights.

All weights are now sent twice and the gradients once, so there are three trips of 1.5 GB in place of two, or 4.5 GB. The authors of ZeRO reach the same result in general: stages 1 and 2 send exactly as much as plain data parallelism [Rajbhandari et al. 2019, Section 7.2 ZeRO -DP Communication Volume, ‘7.2.1 Communication Volume with P o ​ s + g P…], and stage 3 sends 1.5 times as much [Rajbhandari et al. 2019, Section 7.2 ZeRO -DP Communication Volume, ‘7.2.2 Communication Volume with P o ​ s + g +…].

> **Calculation.** Bytes sent by one of four members: One trip around the ring sends 3/4 of the buffer: 3/4 × 2 GB = 1.5 GB; Full copies: two trips with the gradients = 3 GB; Stages 1 and 2: one trip with the gradients and one with the new weights = 3 GB; Stage 3: weights for the forward pass, weights for the backward pass, and gradients = 3 × 1.5 = 4.5 GB

| Arrangement                      | Weights | Gradients | Optimiser state | Held by each | Sent by each in a step |
|:---------------------------------|--------:|----------:|----------------:|-------------:|-----------------------:|
| Full copies                      |    2 GB |      2 GB |           12 GB |        16 GB |                   3 GB |
| Stage 1: optimiser state divided |    2 GB |      2 GB |            3 GB |         7 GB |                   3 GB |
| Stage 2: gradients divided too   |    2 GB |    0.5 GB |            3 GB |       5.5 GB |                   3 GB |
| Stage 3: weights divided too     |  0.5 GB |    0.5 GB |            3 GB |         4 GB |                 4.5 GB |

The column “held by each” gives the memory between two steps. During the step, stage 2 also holds the whole gradient of the layer that is being computed, and stage 3 its whole weights as well. Figure 2 shows both.

> **Calculation.** Bytes held by one of four members: Stage 1: 2 + 2 + 12 ÷ 4 = 7 GB; Stage 2: 2 + 2 ÷ 4 + 12 ÷ 4 = 5.5 GB; Stage 3: (2 + 2 + 12) ÷ 4 = 4 GB

**Figure 2.** What one of four accelerators holds in the small example, tensor by tensor and layer by layer. Between two steps, dividing the optimiser state saves the most, 9 of 16 GB, and full division leaves 4 GB. *Try:* move to the backward pass of layer 3 and see which arrangements hold borrowed pieces at that moment. *Simplified:* our calculation for a model with 1 billion parameters. Activations are not shown, and one layer is gathered at a time.

**To remember.** Dividing the optimiser state and the gradients saves memory and sends no additional bytes, if a step has one pass. Dividing the weights increases the bytes by half and places an exchange before every layer.

### The large model

With $p$ members, a member keeps $16/p$ bytes for each parameter under full division. The bytes that it sends hardly depend on $p$, because each trip carries $(p-1)/p$ of the tensor, which is close to all of it for any large group.

**The running example.** Divided over 64 GPUs, the state of 1,120 GB leaves 17.5 GB on each, against the 80 GB of an H100. With full copies or with stage 1, a GPU would exchange 276 GB in a step, but the weights and gradients alone would not fit. Full division exchanges 413 GB, which takes 1.4 s at 300 GB/s. At half of the peak rate, the computation of the step takes 13.9 s.

> **Calculation.** The large model on 64 members: State: 16 bytes × 70 billion = 1,120 GB, ÷ 64 = 17.5 GB; One exchange of all weights or gradients: 63/64 × 140 GB = 137.8 GB, at 300 GB/s 0.46 s; Two exchanges: 276 GB, 0.9 s; Three exchanges: 413 GB, 1.4 s, and in a rail group at 50 GB/s 8.3 s; Computation: 6 × 70 billion × 16,384 ÷ 494.5 TFLOP/s = 13.9 s

If the GPU waited for the whole exchange, the step would be 10% longer. If the 64 GPUs stood in 64 different servers, the exchange would take six times as long. Whether the GPU has to wait depends on where the bytes occur in the step. With full copies, the gradient of a layer can be exchanged while the backward pass continues with the earlier layers [Zhao et al. 2023, 2.1. Model Replication], and no layer waits for it. Under full division, the exchange stands before every layer, whose computation cannot begin without the weights.

**To remember.** More members reduce the memory on each, but not the bytes that each one sends. What matters for the duration is whether a layer has to wait for the exchange.

Why the copies stay equal

In plain data parallelism no weights are ever exchanged, and yet all copies stay identical. This follows from two properties of the average.

The loss of a batch is the mean of the losses of its examples, and the gradient of a mean is the mean of the gradients. Let $n$ examples be distributed evenly over $p$ members, and let $g_r$ be the mean gradient of member $r$. Then

$$
\frac{1}{p}\sum_{r=1}^{p} g_r = \frac{1}{n}\sum_{i=1}^{n} \nabla\ell_i ,
$$

which is the gradient that a single device would have computed for the whole batch. Data parallelism is therefore no approximation. It computes the gradient of the large batch in parts.

Every member receives the same average and starts from the same weights. If the optimiser is deterministic, all members end the step with the same weights. The rounding of a sum depends on the order of the additions, but a ring computes each sum once and copies the result, so that the copies agree in every bit.

The argument requires equal shares. If the members have different numbers of examples, or of tokens that count in the loss, each mean has to be weighted by its number (see Lecture 1.5 §2).

**To remember.** The average of the gradients equals the gradient of the whole batch only if the members have equal shares, or if the shares are weighted.

What the ZeRO paper measured

The formulas of the paper cover all three stages, but its experiments do not. The authors implemented stages 1 and 2, together with methods for the remaining memory [Rajbhandari et al. 2019, Section 10 Implementation and Evaluation].

- *Memory, calculated.* For a model with 7.5 billion parameters on 64 members, the three stages leave 31.4, 16.6, and 1.88 GB [Rajbhandari et al. 2019, Table 1] on each, against 120 GB with full copies [Rajbhandari et al. 2019, Section 5.1 P os : Optimizer State Partitioning].
- *Speed, measured.* The system trained models of up to 170 billion parameters on 400 GPUs [Rajbhandari et al. 2019, Section 10.2 Speed and Model Size], in combination with a split of the layers.
- *A trillion parameters.* The claim that this is possible on 1,024 GPUs is a division of 16 TB of state by 1,024 [Rajbhandari et al. 2019, Section 1 Extended Introduction], and was not a training run.

Stage 3 was measured by later systems. PaLM was trained on TPUs with each weight tensor divided over 3,072 chips, 12 ways by splitting the layers and 256 ways by full division [Chowdhery et al. 2022, Section 4 Training Infrastructure]. §2 gives the measurements of PyTorch’s implementation.

**To remember.** A paper can introduce a method and measure only a part of it, so look for the configuration behind each result.

## 2. Gathering the weights layer by layer

**In short.** Under full division, the weights of each layer are gathered shortly before the layer computes. If the gather for the next layer starts while the current one is computing, the accelerator does not wait, provided that the computation takes longer than the gather. In the example this requires about 1,600 tokens in a pass at half of the peak rate, and about 3,200 at the full rate. The number does not depend on the size of the model, but it rises in proportion if the network is slower. If a pass has enough tokens, a step can have several passes without waiting.

The program determines whether the GPU waits for the weights. PyTorch’s implementation is called fully sharded data parallelism (FSDP), and the paper on it is the main source of this section.

### The unit of a gather

A program has to decide how much it gathers at once. FSDP breaks the model into units and gathers, uses, and discards the weights unit by unit [Zhao et al. 2023, 1. Introduction]. At any moment, only one unit is present as a whole, and the optimiser state remains divided throughout [Zhao et al. 2023, 3. System Design]. If the program requests the next unit early, as described below, the weights of that unit are present as well. In this lecture a unit is one layer.

A large unit occupies much memory, and small ones require many small exchanges, which use the network inefficiently. In FSDP’s test, the time of the communication began to increase rapidly when a gather contained fewer than 33 million numbers of 32 bits, or 132 MB [Zhao et al. 2023, 3.2. Sharding Strategies, ‘3.2.1. Full Sharding’].

A layer of the running example has 875 million parameters, far above this limit. Its weights occupy 1.75 GB, which is small compared with 80 GB.

**To remember.** Gather one layer at a time, unless the layers are so small that the exchanges become inefficient.

### Gathering ahead of time

At 300 GB/s the gather of one layer takes 5.7 ms. Suppose that a pass contains one sequence of 4,096 tokens. The forward pass of the layer then takes 14.5 ms. If the program requests the weights only when the layer needs them, the GPU waits before every layer, and the first four layers take 81 ms.

> **Calculation.** One layer of the large model: Weights: 70 billion ÷ 80 × 2 bytes = 1.75 GB; Gather: 63/64 × 1.75 GB ÷ 300 GB/s = 5.7 ms; Forward pass: 2 × 0.875 billion × 4,096 ÷ 494.5 TFLOP/s = 14.5 ms; Four layers with gathers when needed: 4 × (5.7 ms + 14.5 ms) = 81 ms

The weights of the next layer are known to be needed, so the program can request them earlier. While layer 1 computes, the weights of layer 2 are already on their way, and they have arrived when layer 1 has finished. This is called *prefetching*. The gather is then *hidden* behind the computation, and only the first one, which has no computation before it, makes the GPU wait. The four layers take 64 ms (Figure 3).

> **Calculation.** The first four layers: One gather and four forward passes: 5.7 ms + 4 × 14.5 ms = 64 ms

**Figure 3.** The first four layers of the forward pass on one of 64 GPUs, for a pass with 4,096 tokens. If each gather starts when its layer needs it, the GPU waits before every layer, and the four layers take 81 ms. If it starts one layer earlier, the GPU waits only once, and they take 64 ms. *Try:* reduce the pass to 1,024 tokens, or choose a network with 100 GB/s. The gathers no longer fit under the computation, and the GPU waits even if they start early. *Simplified:* our model of the schedule and not a measurement, with half of the peak rate and one exchange at a time.

In a step with four such passes, 13.9 s of computation become 19.4 s without prefetching, because the GPU waits for each of the 239 exchanges of a pass (80 gathers forward, 79 backward, since the last layer can be kept, and 80 sums), and 14.0 s with it. The *exposed* part of the communication, during which the GPU waits because no computation hides it, is reduced to the first gather and the last exchange of gradients in each pass.

> **Calculation.** A step with four passes: Without prefetching: 13.9 s + 4 × 239 × 5.7 ms = 19.4 s; With prefetching: 13.9 s + 4 × 2 × 5.7 ms = 14.0 s

In the backward pass there are two exchanges for each layer, the gather of the weights and the reduce-scatter of the gradients, and their order matters. FSDP runs them one after the other. If the gradients of a layer were sent first, they would delay the next gather and thereby the next computation [Zhao et al. 2023, 3.3. Communication Optimizations, ‘3.3.2. Backward Prefetching’]. FSDP therefore requests the next weights before it sends the current gradients [Zhao et al. 2023, 3.3. Communication Optimizations, ‘3.3.2. Backward Prefetching’]. For a model with 175 billion parameters this order made training about 18% faster [Zhao et al. 2023, 5.2. Model Scale].

**To remember.** Request the weights of the next layer while the current one computes. If a profile shows a gap before every layer, check whether the gathers start too late.

### How many tokens hide a gather

Prefetching works only if the computation of a layer lasts at least as long as a gather. The gather depends on the bytes of the layer and the bandwidth, and is the same for one token as for 16,384. The computation grows with the number of tokens. There is therefore a smallest number of tokens at which the gather is hidden.

It follows from two rates. In the forward pass, each parameter causes 2 operations for each token, and it is sent with 2 bytes. The computation lasts at least as long as the gather if

$$
\text{tokens} \;\ge\; \frac{\text{bytes for each number} \times \text{compute rate}}{2 \times \text{bandwidth}} .
$$

For a group of $p$ members the right side is multiplied by $(p-1)/p$, which is close to 1 for a large group. The bandwidth is the one that the group reaches, about 300 GB/s for whole H100 servers. The number of parameters does not occur, because a larger layer takes proportionally longer to gather and to compute.

**The running example.** At half of the peak rate and 300 GB/s the condition gives about 1,600 tokens for each GPU and pass, and at the full peak rate 3,200. A single sequence of 4,096 tokens is sufficient in both cases. The authors of *How to Scale Your Model* obtain about 2,475 tokens [How to Scale Your Model, Ch. 12, ¶142], with the full peak rate and the rated 400 GB/s.

> **Calculation.** Tokens that hide a gather: 63/64 × 2 bytes × 494.5 TFLOP/s ÷ (2 × 300 GB/s) = 1,623 tokens; At the full peak rate: twice as many, 3,245

The backward pass has the same threshold as the forward pass, because it performs twice the computation and has two exchanges.

Crossing the threshold has a gradual effect. Below it, only the part of an exchange that exceeds the computation is exposed, and the duration of the step is about its computation multiplied by the threshold and divided by the tokens. This holds as long as no layers are recomputed (§6 treats the other case). With 1,024 tokens in each pass, for example, a gather of the example takes 5.7 ms and the forward pass of a layer only 3.6 ms, so that the step takes about 1.6 times as long as its computation.

> **Calculation.** Passes with 1,024 tokens: Forward pass of a layer: 2 × 0.875 billion × 1,024 ÷ 494.5 TFLOP/s = 3.6 ms, gather 5.7 ms; Both passes: the exchanges decide, and 1,623 ÷ 1,024 = 1.6

**To remember.** The threshold is the bytes for each number times the compute rate, divided by twice the bandwidth of the group. On whole H100 servers it is about 1,600 tokens at half of the peak rate. It rises with the compute rate and falls with the bandwidth. With half as many tokens, the step takes about twice as long as its computation.

Derivation, and gradients in 32 bits

The condition compares the time of one exchange with the time of the computation that it overlaps. A unit with $N_u$ parameters takes $2N_u n_{\mathrm{rk}}/P_{\mathrm{eff}}$ in the forward pass, and its gather takes $\frac{p-1}{p}\,eN_u/B$. The first is at least as long as the second if

$$
n_{\mathrm{rk}} \ge \frac{p-1}{p}\,\frac{e\,P_{\mathrm{eff}}}{2B} .
$$

In the backward pass the computation is $4N_u n_{\mathrm{rk}}/P_{\mathrm{eff}}$, and the bytes are those of the weights and of the gradients. If both have 2 bytes, the ratio is the same as in the forward pass. Many programs send the gradients in 32 bits, which is the default in TorchTitan [Liang et al. 2024, Appendix A Composable 4D parallelism walkthrough], PyTorch’s reference system for training. The threshold of the backward pass is then 1.5 times as high, or about 2,400 tokens at half of the peak rate. The bytes of the whole step increase by a third.

> **Calculation.** Gradients sent in 32 bits: Backward pass of a layer: (2 + 4) bytes ÷ 4 operations, against 2 ÷ 2 in the forward pass; Threshold: 1.5 × 1,623 = 2,434 tokens; Bytes of a step: 63/64 × 70 billion × (2 + 2 + 4) = 551 GB instead of 413 GB

If the layers are recomputed in the backward pass (§6), its computation grows to $6N_u n_{\mathrm{rk}}/P_{\mathrm{eff}}$. Gradients in 32 bits then have the threshold of the forward pass.

The derivation ignores the latency, the operations of the attention scores, which make long sequences easier to hide, and the first and the last unit of the step.

**To remember.** With gradients in 32 bits the backward pass is the first to become limited by the exchange.

What remains visible in spite of enough tokens

Four effects add time even above the threshold.

**The ends of the step.** The first gather has no computation before it, and the last exchange of gradients has none after it.

**Requests that run too far ahead.** Every requested layer occupies memory, so FSDP permits at most two gathers at the same time [Zhao et al. 2023, 3.4. Memory Management, ‘3.4.2. Rate Limiter’], which is the smallest number that still allows overlap. The effect of this limit depends on the model: one became up to five times faster, and another 5% slower [Zhao et al. 2023, 5.3. Throttle Communications].

**The latency of large groups.** The rounds of a ring increase with the number of members. The authors of TorchTitan consider full division often sufficient as the first way of dividing a model when communication is faster than computation, for example up to about 512 GPUs, and point to the latency beyond that [Liang et al. 2024, Section 3.3 Scaling with TorchTitan 4D Parallelism, ‘3.3.1 Scaling with FSDP’]. Measured on H100 servers, the latency of an all-reduce rose from 55.5 µs over 2 servers to 235 µs over 16 [Hugging Face, Smol Training Playbook, We can see 4 such EFA devices per each PCIe switch, ‘GPU-to-GPU Internode Communication’]. This is little beside the 5.7 ms of a gather in the example, but a large part of the time for a small layer. FSDP’s authors measured a loss of 7% in the rate of each GPU from 8 to 512 GPUs [Zhao et al. 2023, 5.4. Efficient Training for Large Models] for a model with 11 billion parameters.

**Slower computation.** An exchange also uses parts of the GPU, so the computation beside it becomes slower. Lecture 1.3 §5 gives measurements. For complete steps with FSDP, a version that leaves the transfer to copy engines gained at most 3.5% [He et al. 2026d, Abstract] over an older method, in 12 configurations on 32 or 64 GPUs [He et al. 2026d, IV-D End-to-End Training]. Against the newer standard method the results were mixed [He et al. 2026d, IV-D End-to-End Training, ‘IV-D 1 FSDP Results’].

**To remember.** Hidden communication is not free. In these tests, a transfer method that disturbs the computation less shortened the whole step by at most 3.5%. The total cost of the disturbance was not measured.

### Peak memory

The shares are not the only memory that full division requires. In the backward pass, three whole tensors can be present at the same time: the weights of the current layer, the weights of the next one, which have been requested ahead, and the gradient of the current layer. While the gradient of the previously computed layer is still being sent, it is a fourth. We calculate with three.

In the example each of them occupies 1.75 GB. Together with the state of 17.5 GB the peak is 22.8 GB, or 24.5 GB with a fourth, before any activations.

> **Calculation.** Peak memory without activations: State: 17.5 GB; Three whole layers in 16 bits: 3 × 1.75 GB = 5.25 GB; Sum: 22.75 GB

**To remember.** Add three to four whole layers to the share of the state, and then the activations.

### Several passes in one step

A GPU rarely processes all tokens of a step at once, because their activations do not fit.

The activations of the four sequences occupy 360 GB, and those of a single sequence 90 GB. (Lecture 1.1 §3 estimates 91 GB with a factor derived for an older layer.) The program therefore processes one sequence after another and adds up the gradients (gradient accumulation, see Lecture 1.1 §3). The step has four passes with 4,096 tokens each. (Even one sequence does not fit without the methods of §6.)

> **Calculation.** Activations of the four sequences: 33.5 bytes × 16,384 tokens × 8,192 × 80 layers = 360 GB; One sequence: 90 GB

Since the weights are discarded each time, every pass repeats all three exchanges. They take 5.5 s in place of 1.4 s. This does not lengthen the step, because 4,096 tokens hide the exchanges of their own pass.

If the tokens of a pass are too few, the repetition becomes expensive. It can be avoided if whole tensors stay in memory between the passes. If the weights stay whole, they are gathered once for all $k$ passes of a step. If the sums of the gradients stay whole, they are exchanged once, after the last pass. The table counts the exchanges in the four combinations. An exchange is one trip with all weights or all gradients.

| Between the passes                         | Exchanges for $k$ passes | For $k$ = 4 | In the example | Additional memory          |
|:-------------------------------------------|:-----------------------------|----------------:|---------------:|:---------------------------|
| nothing stays whole                        | 3$k$                     |              12 |          5.5 s | none                       |
| the gradients stay whole and are sent once | 2$k$ + 1                 |               9 |          4.1 s | 2 bytes for each parameter |
| the weights stay whole                     | $k$ + 1                  |               5 |          2.3 s | 2 bytes for each parameter |
| both stay whole                            | 2                            |               2 |          0.9 s | 4 bytes for each parameter |

The times are those of the exchanges alone. The last row has the memory of stage 1, and the third that of stage 2. In the example, even 2 bytes for each parameter are 140 GB on every GPU, so only the first row is possible as long as the layers are not split. It is also sufficient there.

> **Calculation.** Time of the exchanges for four passes: One exchange: 137.8 GB ÷ 300 GB/s = 0.46 s; 12, 9, 5, and 2 exchanges: 5.5, 4.1, 2.3, and 0.9 s; Two more bytes for each parameter: 2 × 70 billion = 140 GB on each GPU

**To remember.** Several passes in a step cost no time under full division if each has enough tokens to hide its own exchanges. If not, use larger passes, or keep the weights whole between them, which requires a model that is also split in another way.

Measured results of FSDP and its successors

The measurements of FSDP show that full division can reach a high share of the peak rate for large models, and that two implementations of the same schedule can differ by several per cent.

- *Large model.* With 175 billion parameters on 128 to 512 A100s, and with the exception of 128 GPUs at a batch size of 2, where fragmented memory reduced the rate considerably, FSDP reached 173 and 186 TFLOP/s on each GPU with batch sizes of 1 and 2, or 55 and 60% of the peak rate [Zhao et al. 2023, 5.4. Efficient Training for Large Models].
- *Small models.* With 0.6 and 2.3 billion parameters, FSDP and plain copies performed similarly [Zhao et al. 2023, 5.2. Model Scale]. Larger models did not fit with copies (Zhao et al. 2023).
- *FSDP2.* The present version no longer packs a unit into one buffer. It divides each parameter by itself along its first dimension [Liang et al. 2024, B.1 Fully Sharded Data Parallel], which also makes smaller number formats for single tensors possible [Liang et al. 2024, B.1 Fully Sharded Data Parallel]. Against the first version, the memory was 7% lower [Liang et al. 2024, B.1 Fully Sharded Data Parallel] and the throughput 1.5% higher [Liang et al. 2024, B.1 Fully Sharded Data Parallel] for a model with 7 billion parameters. The number of GPUs is not stated (Liang et al. 2024).
- *Several passes.* TorchTitan gathers the weights once for all passes whenever a pipeline causes several passes in a step [Liang et al. 2024, B.10 Extended Experiments Analysis: Performance and Loss Converging, ‘B.10.1 Performance’], the third row of the table above. Llama 3 divided the optimiser state and the gradients but kept the weights after the forward pass, to avoid a second gather [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.2 Parallelism for Model Scaling’].
- *Megatron-FSDP.* NVIDIA’s release notes report that its version 2 was 10% faster than PyTorch’s on 576 GB300 GPUs [Release NVIDIA Megatron Core 0.21.0 · NVIDIA/Megatron-LM, ‘Parallelism’]. PyTorch’s version was used there through an integration that, by the same notes, had not been actively maintained [Release NVIDIA Megatron Core 0.21.0 · NVIDIA/Megatron-LM, ‘Parallelism’].

**To remember.** The schedule sets the bound, and the implementation decides about the last few per cent.

## 3. Groups of limited size and split layers

**In short.** Dividing one state over whole servers is simple and sufficient as long as each GPU has enough tokens. A run such as Llama 3 405B distributes a batch of limited size over so many GPUs that each would receive less than one sequence. It therefore also divides the model, for example by splitting the layers inside a server. Each data-parallel group is then a rail group, with the bandwidth of a single card for each GPU, but each GPU also holds only an eighth of the weights.

### Groups of limited size

The state need not be divided over all members. In *hybrid sharding*, the accelerators are partitioned into groups. Each group holds one complete state, divided over its members, and the groups are copies of one another [Zhao et al. 2023, 3.2. Sharding Strategies, ‘3.2.2. Hybrid Sharding’]. The two arrangements known from §1 are the extreme cases: one group with all accelerators is full division, and groups of one accelerator are full copies [Zhao et al. 2023, 3.2. Sharding Strategies]. The gradients are then exchanged in two parts. Within each group, a reduce-scatter produces the shards, and corresponding members of all groups then add up their shards [Zhao et al. 2023, 3.2. Sharding Strategies, ‘3.2.2. Hybrid Sharding’].

**The running example on 512 GPUs.** Let each GPU still process 16,384 tokens. If groups of eight servers share one state, each GPU holds 17.5 GB, as before, and the traffic takes about 1.5 s. If all 64 servers share one state, each GPU holds only 2.2 GB, and the traffic takes 1.4 s, if the 300 GB/s, measured on up to 32 servers, also hold for 64. A single server is too small for a group, because 140 GB would remain on each GPU.

> **Calculation.** Two sizes of the group on 512 GPUs: Eight servers: 1,120 GB ÷ 64 = 17.5 GB, three exchanges in the group 1.38 s, and the sums of the shards over eight groups 2 × 7/8 × 2.19 GB ÷ 50 GB/s = 0.08 s; All 64 servers: 1,120 GB ÷ 512 = 2.2 GB, 3 × 511/512 × 140 GB ÷ 300 GB/s = 1.40 s; One server: 1,120 GB ÷ 8 = 140 GB

The size of a group thus determines the memory and hardly changes the traffic. Smaller groups are useful if one server can hold a complete state, because the gathers then need no network, and only the two trips of the gradients remain on it (box below). They are also useful if the network has less bandwidth between distant servers than between neighbours (see Lecture 1.2 §5).

**To remember.** Divide the state over as many whole servers as the memory requires. A smaller group is faster only if it avoids the network or a slow part of it.

The saving of groups inside a server

FSDP’s authors calculate a larger saving, by the number of GPUs in a server compared with full copies [Zhao et al. 2023, 3.2. Sharding Strategies, ‘3.2.2. Hybrid Sharding’]. Their formulas count the traffic of a ring for each GPU, and not one copy for each server. If one copy enters each server, full copies and groups inside a server both have two trips over the network, and full division has three. The saving is then a third against full division, and nothing against full copies.

**To remember.** Check whether a formula for the traffic counts the bytes of each GPU or of each server.

### Why large runs also divide the model

In the example, 64 GPUs process one million tokens in a step, 256 sequences of 4,096. If the same batch were distributed over 512 GPUs, each would receive 2,048 tokens, half a sequence. Data parallelism distributes whole sequences and cannot divide one.

Llama 3 405B is such a case. It was trained with 16 million tokens in a step [Grattafiori et al. 2024, Table 4], up to 16,384 GPUs, and sequences of 8,192 tokens. That is about 1,000 tokens for each GPU, or one sequence for eight GPUs. The authors of *How to Scale Your Model* point out that data parallelism alone would require at least 40 million tokens in a step [How to Scale Your Model, Ch. 12, ¶143] for this number of GPUs, if the gathers are to be hidden at the full peak rate.

> **Calculation.** Tokens for each GPU of Llama 3 405B: 64 × 32 × 8,192 = 16.8 million tokens in a step; ÷ 16,384 GPUs = 1,024, or 1/8 of a sequence of 8,192

Such a run has to divide the model itself, so that several GPUs process the same sequence. A pipeline does this by dividing the stack of layers (see Lecture 4.3). Here we follow the split of single layers. The eight GPUs of a server divide every layer among themselves (tensor parallelism, see Lecture 1.1 §4), and each server is one member of the data-parallel group. For each position in the server there is one such group with one GPU in every server, a rail group. This changes the calculation in three ways.

- *Bandwidth.* Each GPU exchanges its data over its own card, with 50 GB/s.
- *Bytes.* Each GPU holds an eighth of every layer, 17.5 GB of weights in place of 140 GB in the example. The network of a server therefore carries about as many bytes as before.
- *Tokens.* The eight GPUs together need about 10,000 tokens in a pass to hide a gather, or 1,200 for each, as in a whole-server group at 400 GB/s. All eight work on the same tokens, so the 10,000 are the number that they have to process together in one pass, and the 1,200 are only the share of one GPU. [Calculation: Threshold in a rail group: A layer split over eight GPUs: an eighth of the bytes and an eighth of the computation for each token; 63/64 × 2 bytes × 494.5 TFLOP/s ÷ (2 × 50 GB/s) = 9,735 tokens for the eight GPUs, ÷ 8 = 1,217] A single sequence of 8,192 tokens is slightly too short for this at half of the peak rate. The weights can instead stay whole between the passes, which now costs only 17.5 GB in the example.

The split has a price. It causes exchanges inside every layer, which are difficult to hide and take several seconds in this example (see Lecture 1.1 §5). Lecture 4.2 §1 treats the split in detail.

**To remember.** If a GPU receives less than one sequence in a step, the model has to be divided as well, by splitting the layers or by a pipeline. If the GPUs of a server split the layers, the weights are exchanged in rail groups, with an eighth of the bytes for each GPU and a sixth to an eighth of the bandwidth.

### Published layouts

**A dense model: Llama 3 405B.** The later lectures of Part 4 use this run as their example. Each layer is split over 8 GPUs, and the stack of layers is divided into 16 stages, each on another server, a method called pipeline parallelism (see Lecture 4.3). One copy of the model thus occupies 128 GPUs. In the first configuration, 64 such copies process different data, on 8,192 GPUs together [Grattafiori et al. 2024, Table 4].

Each GPU holds 405 billion ÷ 128, or 3.2 billion parameters. A step contains several passes. We assume that the weights, once gathered, stay whole until the last of them, which the report does not state. Only two exchanges then remain: one gather of the weights, and one reduce-scatter of the gradients, which Llama 3 sends in 32 bits [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.2 Parallelism for Model Scaling’]. Together they are 19 GB for each GPU, which takes 0.4 s at 50 GB/s, because the 64 members stand in different servers and form a rail group. The whole step takes about 11.6 s at the reported compute rate. By this estimate, the data-parallel exchange amounts to 3% of the step, even if nothing hides it.

> **Calculation.** The data-parallel part of Llama 3 405B: Parameters on each GPU: 405 billion ÷ (8 × 16) = 3.16 billion; One gather in 16 bits and one exchange of gradients in 32 bits: 63/64 × 3.16 billion × (2 + 4) bytes = 18.7 GB, ÷ 50 GB/s = 0.37 s; Tokens of a step: 64 × 32 × 8,192 = 16.8 million; Step at 430 TFLOP/s: 6 × 405 billion × 16.8 million ÷ (8,192 × 430 TFLOP/s) = 11.6 s

The authors place data parallelism on the outermost level, where the network is slowest (Grattafiori et al. 2024). Lecture 4.5 §5 treats this choice.

**Mixtures of experts.** In a mixture of experts the experts are distributed over the accelerators (see Lecture 4.4), so each GPU already holds only a small fraction of the weights. Dividing the weights further saves less than in a dense model, and the published runs mostly choose stage 1 or 2 (box below).

**To remember.** Data parallelism tolerates slow links well, particularly in dense models with several passes in a step. With few passes or many experts, an outermost pipeline can be faster. Whether to divide the gradients and the weights depends on the number of passes and on the memory that is left.

When an outermost pipeline is better

The authors of Llama 3 place data parallelism on the outermost level, because prefetching the weights and reducing the gradients can tolerate a longer latency [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.2 Parallelism for Model Scaling’]. Meta applied the same reasoning to training on 100,000 GPUs in several buildings [Li et al. 2026j, Section 2.1 Cross-Building Training Configurations]. With data parallelism as the outermost level, traffic between the buildings occurs only twice in each step [Li et al. 2026j, Section 3.1 Dense Models].

The same authors describe two cases in which an outermost pipeline is better. For a dense model with 17 billion parameters, an outermost pipeline was slower with large batches, but became the faster arrangement [Li et al. 2026j, Section 3.1 Dense Models] when the batches, and with them the number of passes, were small. For mixtures of experts they consider it the better choice as the number of experts grows, because the weights cause more traffic [Li et al. 2026j, Section 1 Introduction].

**To remember.** Few passes in a step and many experts speak against data parallelism as the outermost level.

Stages chosen in six runs with experts

The choice between the stages can be stated in bytes. Let the weights have 16 bits, and let the gradients be stored only in 32 bits. The state is then 18 bytes for each parameter, against 20 in Lecture 1.1 §3, where a 16-bit gradient is kept as well. With 64 members, stage 1 leaves 6.19 bytes for each parameter and stage 2 leaves 2.25. Against this saving stands the traffic: with $k$ passes, stage 2 has $k+1$ exchanges if the gradients are to stay divided between the passes, and stage 1 has two.

> **Calculation.** Bytes for each parameter with 64 members: Stage 1: 2 + 4 + 12 ÷ 64 = 6.19; Stage 2: 2 + (4 + 12) ÷ 64 = 2.25

| Run                                                             | Choice                                                                                                                                                                                                                                                                                                        | Reason given                                                      |
|:----------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------|
| DeepSeek-V3 (DeepSeek-AI et al. 2024b)                          | stage 1, with a pipeline of 16 stages and experts over 64 GPUs [DeepSeek-AI et al. 2024b, Section 3.2 Training Framework]                                                                                                                                                                                     | none                                                              |
| MAI-Base-1 (MAI-Thinking-1: Building a Hill-Climbing Machine)   | stage 2 for pretraining, and stage 3 only in the last phase of mid-training [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.6.1 Training Phases]                                                                                                                                                 | memory, with one pass in a step (for its second version)          |
| Mistral Large 4 (Mistral Large 4)                               | stage 2 [Mistral Large 4, Section 2.3 Training]                                                                                                                                                                                                                                                               | none                                                              |
| Kimi K3 (Team et al. 2026b)                                     | gradients divided inside a pipeline [Team et al. 2026b, Section 5.2 Infra for 3T-class Pre-Training, ‘Pipeline ZeRO-2 gradient sharding and offlo…], with the shards in the memory of the CPU [Team et al. 2026b, Section 5.2 Infra for 3T-class Pre-Training, ‘Pipeline ZeRO-2 gradient sharding and offlo…] | peak memory on the GPU                                            |
| Olmo-core (Tao et al. 2026)                                     | weights kept in place between the passes [Tao et al. 2026, Section 4 Distributed Data Parallel], and only the master copy and the optimiser state divided, or 6 + 12/$D$ bytes for $D$ members [Tao et al. 2026, Figure 9]                                                                            | repeated passes                                                   |
| EUROPA, 952 billion parameters (EUROPA 2026, 1T MoE on JUPITER) | stage 3 over 384 GPUs, without a pipeline [EUROPA 2026, 1T MoE on JUPITER, The machine and its constraints]                                                                                                                                                                                                   | gathers are easier to hide than the exchange between experts (§7) |

With a single pass in each step, stage 2 reduced the memory of the gradients of Microsoft’s MAI-Base-1 without additional communication [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.8.4 Co-optimizing Performance with Model Architecture]. For a later and larger version, stage 3 was tried. A profile showed that the additional gathers made the backward pass limited by communication [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.8.4 Co-optimizing Performance with Model Architecture], and after activations had been moved to the host, the team returned to stage 2. The developers of Olmo-core keep full or hybrid division for dense models [Tao et al. 2026, Section 4.5 DDP and FSDP Optimize Different Bottlenecks]. The runs differ in size and network, and no report compares its choice with the others at full size.

**To remember.** Count the passes of a step before copying the stage of another run.

## 4. Slower networks

**In short.** On servers with eight fast cards, a gather over the network takes little longer than an exchange inside the server, so there is little to save. Many clusters have slower networks. The threshold can then rise to tens of thousands of tokens, and methods that reduce the traffic between servers become worthwhile: a second copy of the weights in each server, and weights in fewer bits.

The number of tokens that hide a gather is proportional to the compute rate and inversely proportional to the bandwidth.

| Network of a server with eight H100s | Tokens to hide a gather, for each GPU |
|:-------------------------------------|--------------------------------------:|
| eight cards of 50 GB/s, rated        |                                 1,200 |
| the same, at the measured 300 GB/s   |                                 1,600 |
| four cards of 50 GB/s, rated         |                                 2,400 |
| one card of 12.5 GB/s, rated         |                                39,000 |

The values hold for a whole-server group at half of the peak rate. With one slow card, no pass of the example hides its gathers.

> **Calculation.** Thresholds on four networks: 63/64 × 494.5 TFLOP/s ÷ bandwidth: at 400 GB/s 1,217, at 300 1,623, at 200 2,434, at 12.5 38,942 tokens; One pass at 12.5 GB/s: 413 GB ÷ 12.5 GB/s = 33 s

**A second copy inside the server.** The weights do not change between the forward and the backward pass. When a layer has been gathered for the forward pass, each of the eight GPUs of a server can keep an eighth of it, and the second gather then takes place inside the server. This is one part of a system called ZeRO++: the weights are divided into a second copy, which each server holds completely [Dai et al. 2024b, Section 3 Algorithm]. The traffic between servers falls by a third [Park et al. 2026a, VI-B Communication Volume Analysis], because one of three exchanges disappears.

In the example, the second copy occupies 17.5 GB on each GPU. With one card of 12.5 GB/s for each server, the exchanges of a pass between servers take 22 s in place of 33 s. With eight cards little is gained: the exchange inside the server takes about 4 ms for a layer, the gather over the network 5.7 ms, and a pass with 4,096 tokens hides either.

> **Calculation.** A second copy in each server: 140 GB ÷ 8 GPUs = 17.5 GB on each GPU; At 12.5 GB/s: three exchanges 33 s, two exchanges 22 s; Exchange of a layer inside the server: 7/8 × 1.75 GB = 1.53 GB, 4.1 ms at 370 GB/s; Gather over eight cards: 5.7 ms

**Fewer bits for each weight.** The weights can also be sent in 8 bits in place of 16, which halves the bytes of a gather. Whether this is possible without a loss depends on the number format of the computation (box below).

**To remember.** First calculate the threshold with the bandwidth of your own network. Methods that save traffic between servers help if the gathers over this network are exposed.

The second copy in the host memory

The copy can also be kept on the host, which has more memory. The system FCDP does this: in the backward pass each GPU loads its part from the host, and the GPUs of the server exchange the parts among themselves [Park et al. 2026a, IV-C FCDP-Sched : Parameter Scheduling]. On the test cluster of the authors, loading 16 GB from the host took 0.61 s, against 0.95 s for a gather over the network [Park et al. 2026a, III-C Host Memory as Underutilized Resource].

The method depends on a slow network. On that cluster, one card of 100 Gb/s served eight GPUs. The 0.95 s fit a single copy for each server, because eight own copies would take more than 5 s. On an H100 server with eight cards of 50 GB/s, a layer of the example would take 4 ms from the host at 53 GB/s and another 4 ms for the exchange inside the server, against 5.7 ms for a gather over the network. The copy on the host would then have no advantage.

> **Calculation.** A gather of 16 GB over two servers with one card: Each server lacks 8 GB. One copy: 8 GB ÷ 12.5 GB/s = 0.64 s; Eight own copies: 64 GB ÷ 12.5 GB/s = 5.1 s; Measured: 0.95 s

> **Calculation.** A layer from the host memory: Host link: 1.75 GB ÷ 8 ÷ 53 GB/s = 4.1 ms; Exchange inside the server: 7/8 × 1.75 GB = 1.53 GB, 4.1 ms at 370 GB/s; Gather over whole servers: 5.7 ms

**To remember.** A copy on the host saves time only if the network is much slower than the links inside the server and the path to the host.

Measured gains, and the networks behind them

Four systems reduce or rearrange the traffic of full division. Each was measured by its authors, on one cluster, against a baseline of their choice.

| System                                                             | Result                                                                                                                                                     | Setting                                                                   | To consider                                                                                                                                                                           |
|:-------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| ZeRO++ with a second copy, repaired (Dai et al. 2024b)             | 20 to 98% faster than without the copy [Dai et al. 2024b, Table 2]                                                                                         | fine-tuning of four models, with gradients sent in fewer bits in all runs | one network card of 12.5 Gb/s for a whole server [Dai et al. 2024b, Section 4.1 Experimentation setup], about 1.6 GB/s                                                                |
| FCDP (Park et al. 2026a)                                           | up to 41% faster than stage 3 [Park et al. 2026a, V-C Maximum Batch Size Performance]                                                                      | 10 billion parameters, 32 A40 GPUs                                        | four servers [Park et al. 2026a, V-A Methodology] with a network of 100 Gb/s                                                                                                          |
| Lins (Lins: Reducing Communication Overhead of ZeRO for Efficient) | 51% of the peak rate, against 36% with stage 1 and about 4% with stage 3 [Lins: Reducing Communication Overhead of ZeRO for Efficient, ¶81]                | 7 billion parameters on 1,024 GPUs                                        | such a model fits with stage 1, so full division over 1,024 GPUs is the wrong baseline                                                                                                |
| HyperParallel-FSDP (Sun et al. 2026a)                              | steps 30% shorter than with PyTorch’s FSDP2 [Sun et al. 2026a, 7.3. Topology-Aware FSDP/HSDP Comparison, ‘Experiment B: 16-Die Comparison against PyTorc…] | 30 billion parameters on 16 Ascend chips                                  | prefetching was on for one side only, and the memory settings differed [Sun et al. 2026a, 7.3. Topology-Aware FSDP/HSDP Comparison, ‘Experiment B: 16-Die Comparison against PyTorc…] |

Lins chooses separately for weights, gradients, and optimiser state whether each is copied, fully divided, or divided within a group [Lins: Reducing Communication Overhead of ZeRO for Efficient, ¶11]. In the larger test of HyperParallel-FSDP, with 505 billion parameters and experts, the data-parallel exchange was only 2.9% of the step, against 19.5% for the exchange between experts [Sun et al. 2026a, 7.3. Topology-Aware FSDP/HSDP Comparison, ‘Experiment D: 505B-Parameter Scale Demonstrati…].

**To remember.** Before transferring a reported gain, compare the bandwidth of the test cluster with that of your own.

Weights in 8 bits

The gathered copy only has to be precise enough for the computation. If the model computes in 8 bits, the weights can in many cases be sent in 8 bits as well, which halves the bytes of each gather [Yan et al. 2026a, 5.2. The Impact from Reduced-Precision Training on All Three Walls, ‘5.2.2. Breaking the…] compared with 16 bits. Computation in 8 bits is usually faster, however. An H100 has twice the peak rate in this format, and if a program gains this factor, the threshold does not fall. If a model computes in 16 bits, weights sent in 8 bits lose precision. ZeRO++ offers this, and other authors who tested it disabled this option to keep the quality of the models comparable [Lins: Reducing Communication Overhead of ZeRO for Efficient, ¶29].

The scaled format MXFP8 (see Lecture 3.4 §1) requires different versions of the weights for the forward and the backward pass, and sending both eliminates the advantage [Yan et al. 2026a, 5.2. The Impact from Reduced-Precision Training on All Three Walls, ‘5.2.2. Breaking the…]. Megatron Core therefore sends the weights in 16 bits when the model computes in this format, and the threshold for hiding a gather rises with the higher compute rate.

**To remember.** Check which form of the weights the computation needs before calculating the bytes of a gather.

A fault caused by early gathers

The second copy of ZeRO++ led to a fault that shows a general risk of prefetching. The program copied the weights into the second copy in the background. With prefetching, the gather for the backward pass could be started while this copy was still being written, and then collected uninitialised values [Dai et al. 2024b, Section 3 Algorithm]. The losses became invalid numbers.

The repair was a synchronisation between the copy and the gather [Dai et al. 2024b, Section 3 Algorithm]. The authors note that the failures depended on the hardware and the network [Dai et al. 2024b, Section 1 Introduction], so a test on another cluster can pass.

**To remember.** Every exchange that starts early must still wait until its input has been written.

## 5. Optimisers that need whole matrices

**In short.** Full division cuts every weight matrix into strips. Adam updates each number by itself and is not affected, whereas the optimiser Muon needs each matrix as a whole. Either each matrix is assigned to one owner, which keeps it whole, or the strips are exchanged inside the step of the optimiser. Large runs of 2026 use both solutions. Number formats with a scale for each block of numbers require a similar adjustment.

§1 used the property that Adam can update one part of the weights without the rest. FSDP’s authors point out that full division is no longer equivalent to training on one device if the optimiser depends on the whole tensor or its structure [Zhao et al. 2023, 7.2. Limitations, ‘7.2.1. Mathematical Equivalence’].

### Why a strip is not enough

FSDP divides a matrix along its first dimension, so that each member holds some of its rows. Muon computes its update from the whole matrix. It applies a few matrix products that bring all directions of the update to a similar strength (see Lecture 3.6 §5), and requires each complete matrix as its input [Gao et al. 2026a, Abstract]. The rows of one member do not contain this information.

The simplest remedy is to gather every matrix on every member before the update. This has two disadvantages. The exchange is not hidden, because no other computation takes place at the end of the step, and all members perform the same matrix products, so the work is repeated once for each member of the group [Sun et al. 2026a, 6.1. Challenges: Matrix Semantics vs. Sharded Layouts].

**To remember.** Check whether an optimiser treats each number by itself. If not, the way in which tensors are divided has to respect the matrices.

### Two solutions

**Owners of whole matrices.** The state is still divided, but along the boundaries between matrices. One member stores a matrix completely, and the others store nothing of it [Gao et al. 2026a, Section 3 Approach: Owner-Shaped ZeRO-3]. The reduce-scatter delivers the whole gradient of the matrix to its owner, which updates it without any exchange. The gather sends it to all others as before. The difficulty is balance. A layer contains only a few large matrices, and if they are assigned to many members, most of them own nothing while one sends a large matrix to all.

**An exchange inside the optimiser.** The tensors stay divided into strips. At the end of the step, the members exchange strips, so that each receives some complete matrices, computes their updates, and returns the results. The exchange is additional, but each matrix is processed only once.

Reports on large runs describe both. DeepSeek-V4 limits the number of members among which the state is divided, and assigns whole matrices to them so that the load is balanced [DeepSeek-AI et al. 2026a, Section 3.4 Training Framework, ‘3.4.1 Efficient Implementation of Muon’]. Microsoft exchanges the strips of MAI-Base-2 and returns the updates in a second exchange [Frontier Pre-training at Microsoft AI, ¶42]. On 16,000 GPUs the whole step of Muon took 2.1% of the time of a training step, or 165 ms [Frontier Pre-training at Microsoft AI, ¶46]. In small tests, whose steps are far shorter than these 8 s, its share can be much larger.

> **Calculation.** Length of a step: 165 ms ÷ 2.1% = 7.9 s

**To remember.** Assign whole matrices to owners if there are enough matrices for a balanced load. Otherwise exchange them inside the optimiser, and compare the time with that of a whole step.

The balance of owners in the running example

A layer of the shape of Llama 3 70B has seven matrices: four in attention and three in the feed-forward network. If a unit is one layer and the group has 64 members, seven members own a matrix and 57 own nothing.

The largest matrix has 235 million numbers, 18 times the even share of 13.4 million. Its owner has to send all of it to the others, so the gather of the layer is far slower than with strips. The authors of MatrixFSDP, a system with owners, describe the same effect in general: a unit with one large owner uses the bandwidth badly, and a balanced one matches ordinary division [Gao et al. 2026a, Section 4.2 Owner-segment communication collectives, ‘Bandwidth model’].

> **Calculation.** Owners of the matrices of one layer: Largest matrix: 8,192 × 28,672 = 235 million numbers; All seven matrices: 856 million, ÷ 64 = 13.4 million for an even share; 235 ÷ 13.4 = 18 times

Three remedies follow. A unit can contain more layers, the group can be smaller, as in DeepSeek-V4, or the matrices can be experts, of which a layer has hundreds. The EUROPA consortium uses the last property, so that every GPU updates its own experts without any communication [EUROPA 2026, 1T MoE on JUPITER, FlexShard: Muon without the communication].

**To remember.** Compare the largest matrix of a unit with the even share of a member.

Measurements and two further runs

**MatrixFSDP** was tested on up to 64 A100 GPUs [Gao et al. 2026a, Section 5.1 Setup]. On one server, the step of the optimiser took 87 ms, against 367 ms with PyTorch’s standard version [Gao et al. 2026a, Section 5.2 Optimizer-step and end-to-end speedup]. From one to eight servers, the advantage of the optimiser step grew from 4.2 to 54.6 times, and that of the whole step from 1.37 to at most 2.15 times [Gao et al. 2026a, Section 5.5 Scaling]. The model grew with the number of GPUs. In a second test, on 64 GPUs with models of 1.7 to 32 billion parameters, the whole step was 1.85 to 3.3 times as fast [Gao et al. 2026a, Section 5.6 Model-size scaling], with the highest value for the smallest model. For a model with 4.3 billion parameters, MatrixFSDP needed at its peak 0.6 GB more on each GPU than PyTorch’s version, or 29% [Gao et al. 2026a, Section 5.4 Memory], and the authors expect a smaller gain on a single server, with many passes in a step, or with too many members for the matrices of a unit [Gao et al. 2026a, Section 7 Conclusion].

**HyperParallel-FSDP** keeps the strips and assigns the computation of each matrix to one member [Sun et al. 2026a, 6.4. Shard-Domain Deduplication]. In three comparisons on 16 chips, its combined time was 5 to 16% shorter, for example 16% against MatrixFSDP [Sun et al. 2026a, Table 7]. In two of the three, the step of the optimiser itself took longer than in the other system, so the gain came from the rest of the step. Each comparison used another model and a single measured step (Sun et al. 2026a).

**Kimi K3** also divides into strips. Each member fetches only the parts of the matrices that it owns [Team et al. 2026b, Section 5.2 Infra for 3T-class Pre-Training, ‘P2P-based Muon orthogonalization’]. The report gives no time.

**DeepSeek-V4** fills the shares of its members to equal size, which costs typically less than 10% of additional memory with at most five matrices for each member [DeepSeek-AI et al. 2026a, Section 3.4 Training Framework, ‘3.4.1 Efficient Implementation of Muon’]. For its experts no limit was needed [DeepSeek-AI et al. 2026a, Section 3.4 Training Framework, ‘3.4.1 Efficient Implementation of Muon’].

**To remember.** The gain of owners is large for the step of the optimiser and much smaller for the whole training step.

Number formats with a scale for each block

Formats with 8 or 4 bits often store one common scale for a small block of numbers (see Lecture 3.4 §1). If the boundary between two shards passes through a block, its scale belongs to two members. The developers of TorchTitan report that they were forced to gather the weights in 16 bits, or to send the scales in separate exchanges [PyTorch 2026, TorchTitan and TitanRL post, FlexShard].

Their extension FlexShard therefore permits shards along the boundaries of blocks, and also whole matrices with one owner [PyTorch 2026, TorchTitan and TitanRL post, FlexShard]. By their own measurements on 256 H100s, aligned shards in 8 bits shortened the step of Llama 3 405B by up to 20% [PyTorch 2026, TorchTitan and TitanRL post, FlexShard], and owners, combined with aligned shards, shortened the step of the optimiser for DeepSeek-V3 by up to 79% [PyTorch 2026, TorchTitan and TitanRL post, FlexShard].

**To remember.** The boundaries of the shards should follow the structure of what is stored, whether matrices or blocks of a number format.

## 6. Activations and recomputation

**In short.** The members of a data-parallel group divide the state, but not the activations: each has to store those of its own tokens. A single sequence of 4,096 tokens needs 90 GB in the example, more than an H100 has. Recomputing cheap operations reduces this to 60 GB at almost no cost, and storing only the input of each layer reduces it to 6.5 GB, at the price of about a third more computation. If short passes hide the gathers, recompute only as much as the memory requires.

Even one sequence of the example does not fit into the memory (§2).

### What remains undivided

In the backward pass, a layer needs intermediate results of its forward pass. An example is a matrix product with the weights: the gradient of the weights is calculated from the *input* of the product, which cannot be recovered from anything else. The program therefore stores it (see Lecture 1.1 §3).

Dividing the state does not change this. Each member sends its own tokens through all layers, and nobody else has their activations. A split of the layers would divide them (§3), but the 64 GPUs of the example have no such split.

A layer of the example stores 33.5 bytes for each token and each number of the width, by our count and without the attention scores (box below), which agrees closely with the factor 34 of Lecture 1.1. A single sequence of 4,096 tokens requires 90 GB.

**To remember.** Dividing the state over more members does not reduce the activations. They depend on the tokens that one accelerator processes in a pass.

### What to compute again

Activations can be discarded after the forward pass and computed again when the backward pass needs them (activation recomputation).

**Cheap operations first.** A normalisation or an activation function requires few operations but produces a large result. Recomputing it costs almost nothing. In a layer of our example, the results of the two normalisations and of the product in the feed-forward network amount to 11 of the 33.5 bytes. Without them, 60 GB of the 90 GB remain for a sequence. Megatron Core states an additional computation of less than 5% [Yan et al. 2026a, 4.1. Breaking the Memory Wall, ‘4.1.4. Recomputation: Trading Compute for Memory’] for such a selection.

> **Calculation.** Recomputing the cheap operations: 11 of 33.5 bytes for each token and number of the width; One sequence: 90 GB × 22.5 ÷ 33.5 = 60.4 GB

**Whole layers.** If more memory is needed, the program stores only the input of each layer. In the backward pass it computes the layer forward once more and then backward. At any moment, the activations of only one layer exist in full.

In the example, the inputs of the 80 layers occupy 5.4 GB for a sequence, and the one layer that has been rebuilt 1.1 GB, together 6.5 GB.

> **Calculation.** One sequence with all layers recomputed: Inputs of 80 layers: 2 bytes × 4,096 × 8,192 × 80 = 5.4 GB; One layer rebuilt: 33.5 × 4,096 × 8,192 = 1.1 GB; Sum: 6.5 GB, and for four sequences 26 GB

The price is one additional forward pass. Training costs 2 operations for each parameter and token in the forward pass and 4 in the backward pass, so 2 more are a third. Korthikanti and co-authors measured one layer of a model with 22 billion parameters [Korthikanti et al. 2022, Section 6.2 Execution Time per Layer], and found 39%.

**A part of the layers.** A program can recompute some layers completely and store the others.

The state and the gathered layers leave 57 GB of an H100 free. The 60 GB that remain after the cheap operations are slightly too much. If a quarter of the layers is recomputed completely, 48 GB remain, which fits (Figure 4). The additional computation is a quarter of a third, or 8%, so the step takes 15.1 s in place of 13.9 s. The GPU is occupied with 71 of its 80 GB.

> **Calculation.** A quarter of the layers recomputed: 60 layers without the cheap results: 60 × 0.75 GB = 45.3 GB; Inputs of 20 layers: 1.3 GB, one layer rebuilt: 1.1 GB; Sum: 47.8 GB, and with the 22.8 GB of state and gathered layers 71 GB; Computation: 13.9 s × (1 + 1/4 × 1/3) = 15.1 s

**Figure 4.** Activations of one pass with a single sequence on a GPU of the running example, against the 57 GB that the state and the gathered layers leave free. Recomputing the cheap operations is almost sufficient. If a quarter of the layers is recomputed as well, the sequence fits. *Try:* process four sequences in one pass. They fit only if whole layers are recomputed everywhere. *Simplified:* our count for a layer of the shape of Llama 3 70B in 16 bits, without the attention scores. The buffers of the software are not included.

**When larger passes are worth the recomputation.** In the example, recomputing everything would permit all four sequences in one pass, but the step would take 18.6 s. Small passes already hide the gathers, so nothing is gained. On a slow network the result is the opposite. With one card of 12.5 GB/s for each server, the exchanges of four passes take 132 s, and those of one large pass 33 s. A third more computation then costs little, because most of it runs while the GPU would otherwise wait. The EUROPA consortium observed this on a network with 25 GB/s for each GPU. With longer sequences and stored layer inputs only, the throughput rose from 90 to 370 tokens per second on each GPU [EUROPA 2026, 1T MoE on JUPITER, Activation offloading to Grace]. §7 returns to this run (EUROPA 2026, 1T MoE on JUPITER).

> **Calculation.** One pass with four sequences and all layers recomputed: Computation: 8 instead of 6 operations for each parameter and token = 18.6 s; Memory: 26.0 + 22.8 = 49 GB

> **Calculation.** Passes on a slow network: Four passes: 12 × 137.8 GB ÷ 12.5 GB/s = 132 s; One pass: 3 × 137.8 GB ÷ 12.5 GB/s = 33 s, against 18.6 s of computation with all layers recomputed

**To remember.** Recompute the cheap operations first, and then as many whole layers as the memory requires. Larger passes with more recomputation pay only if the gathers are exposed.

The tensors stored by one layer, and a measured cost

The count of 33.5 bytes adds up the inputs of all matrix products and of the non-linear operations. It holds for a layer with normalised inputs, attention with 8 heads for keys and values, and a gated feed-forward network of 3.5 times the width, in 16 bits and without dropout.

| Stored tensor                                     | Bytes for each token and number of the width | Cheap to recompute                |
|:--------------------------------------------------|---------------------------------------------:|:----------------------------------|
| Inputs of the two normalisations                  |                                            4 | no, one is the input of the layer |
| Outputs of the two normalisations                 |                                            4 | yes                               |
| Queries, keys, and values                         |                                          2.5 | no                                |
| Output of the attention                           |                                            2 | no                                |
| Two inner projections of the feed-forward network |                                           14 | no                                |
| Their product                                     |                                            7 | yes                               |
| Sum                                               |                                         33.5 | 11                                |

This count assumes that the attention scores are not stored. Methods such as FlashAttention recompute them block by block in the backward pass [Dao et al. 2022, Section 3.1 An Efficient Attention Algorithm With Tiling and Recomputation]. Otherwise they would add another 172 GB for each sequence, at 2 bytes for each score.

> **Calculation.** Attention scores: 64 heads × 4,096 × 4,096 × 2 bytes × 80 layers = 172 GB; The formula in Lecture 1.1 §3 counts 5 bytes for each score, because it includes dropout

The factor 34 in Lecture 1.1 was derived for another layer, with dropout and a simpler feed-forward network, so the agreement is partly a coincidence.

The savings that Megatron Core reports for DeepSeek-V3 on 256 GPUs show which operations matter there: 30.4 GB on each GPU for the projection in its attention, 3.8 GB for the activation function, and 8.2 GB for the normalisations [Yan et al. 2026a, Table 4]. Recomputing the attention itself is a poor choice for long texts. With 64,000 tokens it added 18% of computation and saved 9 GB [Yan et al. 2026a, 6.2. Managing Activation Memory Growth].

**The 39% of Korthikanti and co-authors.** The excess over a third arises because the backward pass is shorter than its operations suggest, which they attribute to an overlap of its communication with computation [Korthikanti et al. 2022, Section 6.2 Execution Time per Layer].

**To remember.** Compare the bytes that an operation stores with the operations that it requires.

Checkpoints at every second layer

The stored inputs of layers are also called *checkpoints*, which has nothing to do with the checkpoints of a model on disk. They need not be stored for every layer. If only every second one is kept, half of the memory for the inputs is saved, but two layers have to be rebuilt at the same time.

In general, let $A$ be the activations of one layer and $I$ its input. With $L$ layers and segments of $m$ layers, the memory is $I L/m + m A$. It is smallest at

$$
m = \sqrt{\frac{I L}{A}} ,
$$

which grows with the square root of the depth. If all layers of the example are recomputed, $m$ is about 2, and the memory falls by about a quarter. The computation stays the same, because every layer is recomputed once in both cases. The rule goes back to a paper of 2016 that we did not read. The ZeRO paper summarises it as a reduction to about the square root of the activations for a third more computation [Rajbhandari et al. 2019, Section 3.2 Residual Memory Consumption].

> **Calculation.** Keeping the input of every second layer: In units of tokens × width: every layer 2 × 80 + 33.5 = 193.5; Every second layer: 2 × 40 + 2 × 33.5 = 147, every fourth: 2 × 20 + 4 × 33.5 = 174

**To remember.** Segments of two layers save about a quarter of the remaining activations in the example.

#### Recomputation in layers with experts (research level)

In a layer with experts, tokens are sent to other accelerators and back (see Lecture 4.4). If the recomputed region contains this exchange, it is performed again, with the same bytes [Tao et al. 2026, Section 13.2 Recomputing a Routed Block Repeats Its Communication]. The cost of full recomputation then consists of repeated computation and repeated transport.

The developers of Olmo-core measured this for a small model with one dense layer and seven layers with experts, on four B300 GPUs [Tao et al. 2026, Table 29]. Recomputing every layer reduced the peak memory from 103 to 77 GiB and the throughput from 54.7 to 43.2 thousand tokens per second on each GPU, or by 21% [Tao et al. 2026, Figure 62]. The same tokens thus took about 27% longer. This is less than a third in spite of the repeated exchange, so the third should be read as an estimate from operations alone. The measurement does not separate the repeated computation from the repeated exchange. On more than four GPUs, or across servers, the share of the exchange can be different.

Their advice is to begin with the smallest region that meets the memory limit, if possible one without the exchange [Tao et al. 2026, Section 13.5 Choosing a Recompute Policy]. The attention of the layer, or the computation inside the experts, can be recomputed without sending a token again.

**To remember.** Place the boundaries of a recomputed region so that the exchange between experts lies outside.

## 7. Host memory and fewer bits

**In short.** The host has more memory than the accelerators, but the link to it is slow. The optimiser state is needed once in a step, so it can be moved there at little cost. The activations of a layer are produced faster than the link can carry them, except for the inputs of the layers, which are small. A second possibility is to store numbers in fewer bits. The moments of Adam and stored activations tolerate this, whereas the master copy of the weights usually stays in 32 bits.

### Optimiser state on the host

The host is connected to a GPU by PCIe (see Lecture 1.2 §4). The measured bandwidth for one GPU is 53 GB/s, where the specification allows 63 [Tao et al. 2026, Table 32]. We calculate with 53 GB/s, but a server can provide less. In the one described in Lecture 1.2 §4, a slower link next to the CPU limits the rate to about 16 GB/s, and the transfers below would take three times as long. Every byte that is moved out has to cross the link a second time in the same step [Tao et al. 2026, Section 15.1 CPU Activation Offload Was Limited by PCIe].

Moving a tensor is useful if it is not needed for longer than the transfer takes. The optimiser state meets this condition best, because it is used only in the update.

On each of the 64 GPUs it occupies 13.1 GB. Moving it to the host and back takes 0.5 s, against about 15 s for the step. If the transfer runs while the next step computes, the cost can be hidden. The 13 GB are more than the recomputation of a quarter of the layers saves. It could then be omitted, and even with the full 0.5 s the step would take 14.5 s in place of 15.1 s.

> **Calculation.** Optimiser state to the host and back: 12 bytes × 70 billion ÷ 64 = 13.1 GB; 2 × 13.1 GB ÷ 53 GB/s = 0.50 s; Without recomputed layers: 60.4 + 22.8 − 13.1 = 70 GB, and 14.0 s + 0.5 s = 14.5 s

NVIDIA’s developers measured a similar case. For DeepSeek-V3 on 256 H100s with long sequences, moving the optimiser state cost about 2% of the throughput in the worst case [Yan et al. 2026a, 6.2. Managing Activation Memory Growth].

**To remember.** Move first what is used once in a step. Compare the time of the transfer, there and back, with the duration of the step.

### Activations on the host

Activations are needed again within the same step, those of the last layer almost at once. To hide their transfer, the link has to carry the activations of a layer in the time in which the layer computes.

A layer of the example produces 4.5 GB in 58 ms, or 78 GB/s. The link carries 53 GB/s, so at the assumed half of the peak rate at most two thirds of the activations could be moved without delay, and at the full rate one third. The input of the layer alone is different. It has 0.27 GB, which requires only 4.6 GB/s.

> **Calculation.** Activations to the host: One layer: 4.5 GB in 58 ms = 78 GB/s; Its input alone: 0.27 GB in 58 ms = 4.6 GB/s

In practice the link is slower, because transfers in both directions at the same time slow each other down by 15 to 25% [Tao et al. 2026, Section 15.1 CPU Activation Offload Was Limited by PCIe].

Large runs move a selection. Megatron Core reports 10 to 18% less memory for 1.6 to 2% of the throughput [Yan et al. 2026a, 4.1. Breaking the Memory Wall, ‘Performance’].

**To remember.** Divide the bytes of a layer by its computing time and compare the result with the bandwidth of the link. Usually only a selected part can be moved without delay, such as the inputs of recomputed layers.

### Fewer bits

The training state consists of 12 bytes in 32-bit numbers and 4 in 16-bit numbers. The 32-bit master copy is required so that small updates are not lost (see Lecture 1.1 §3). The other two 32-bit numbers, the moments of Adam, are running averages, and tolerate more rounding. DeepSeek-V3 stores them in 16 bits, without an observable loss of quality [DeepSeek-AI et al. 2024b, Section 3.3 FP8 Training, ‘Low-Precision Optimizer States’], while the master copy and the accumulated gradients remain in 32 bits [DeepSeek-AI et al. 2024b, Section 3.3 FP8 Training, ‘Low-Precision Optimizer States’]. This saves 4 of the 12 bytes.

**To remember.** Store the moments and selected activations in fewer bits before touching the master copy, and test the effect on the quality.

Layers with experts, and large runs that use the host

**Activations of a layer with experts.** The developers of Olmo-core calculated the case of a layer with experts on the faster B300. It produced activations at 384 GB/s, six times the rate of the link [Tao et al. 2026, Section 15.1 CPU Activation Offload Was Limited by PCIe]. They take 63 GB/s for this link, for which NVIDIA states 64 (see Lecture 1.2 §4). Only about a sixth could have been hidden [Tao et al. 2026, Section 15.1 CPU Activation Offload Was Limited by PCIe], and they decided against this method. They add that this is a calculation for their case, and no general verdict [Tao et al. 2026, Section 24.1 Reducing Costs That Repeat Across the Step].

**Activations and state on the host.** Kimi K2 recomputes and compresses first, and then moves the remaining activations to the host while the GPU computes [Kimi Team 2025 (Kimi K2), Section 2.4 Training Infrastructure, ‘Activation CPU offload’]. Kimi K2 keeps the optimiser state on the GPU when it is divided over many servers, and moves a part of it to the host when there are only about 32 [Kimi Team 2025 (Kimi K2), Section 2.4 Training Infrastructure, ‘2.4.2 Parallelism for Model Scaling’]. DeepSeek-V3 keeps an average of its weights, which is not needed for training itself, in the memory of the CPU [DeepSeek-AI et al. 2024b, Section 3.2 Training Framework, ‘Exponential Moving Average in CPU’]. The authors of ZeRO kept the training state off the host in 2019, because in earlier work up to half of the training time was spent on such transfers [Rajbhandari et al. 2019, Section 2.2 Non-parallelism based approach to reduce memory, ‘2.2.2 CPU Offload’]. The results differ because of what is moved, how often, and whether the transfer overlaps with computation.

**Activations in 8 bits.** Kimi K2 stores the inputs of several large products in 8 bits [Kimi Team 2025 (Kimi K2), Section 2.4 Training Infrastructure, ‘FP8 storage for insensitive activations’] but does not compute in 8 bits, because preliminary tests suggested a risk for the quality [Kimi Team 2025 (Kimi K2), Section 2.4 Training Infrastructure, ‘FP8 storage for insensitive activations’].

**To remember.** The same link can be sufficient for one tensor and far too slow for another.

All methods together: a trillion parameters on JUPITER

The EUROPA consortium described how it prepared the training of a mixture of experts with 952 billion parameters, of which 33 billion are active for each token [EUROPA 2026, 1T MoE on JUPITER, Featured projects], on the European supercomputer JUPITER. Each module joins a GPU with 96 GB to a CPU with 120 GB. The link between them carries 900 GB/s, 36 times as much as the network there [EUROPA 2026, 1T MoE on JUPITER, The machine and its constraints]. The network offers about 25 GB/s for each GPU [EUROPA 2026, 1T MoE on JUPITER, The machine and its constraints], half of the rate of a card in our example. We infer that each GPU gathers its experts in a rail group, because the experts differ between the four GPUs of a server.

**Layout.** The state is divided over 384 GPUs. The experts are distributed over the four GPUs of a server, and there is no pipeline [EUROPA 2026, 1T MoE on JUPITER, The machine and its constraints]. The exchange between experts is difficult to hide and stays on the fast links, whereas the gathers of the weights can be hidden and use the network.

**Steps.** The team reports the gains one by one. They do not form one sequence, because the length of the sequences changed as well. The first result was obtained at 32,768 tokens, and the length then grew to 49,152 and, after the change to Muon, to 65,536 [EUROPA 2026, 1T MoE on JUPITER, Activation offloading to Grace].

| Measure                                                            | Reason                                                                                                                               | Tokens per second and GPU                                                                   |
|:-------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------|
| Store only the inputs of the layers (§6)                           | longer sequences, which hide the gathers (§2)                                                                                        | 90 to 370 [EUROPA 2026, 1T MoE on JUPITER, Activation offloading to Grace]                  |
| Move these inputs to the CPU                                       | at 65,536 tokens, 55 GiB on each GPU [EUROPA 2026, 1T MoE on JUPITER, Activation offloading to Grace] did not fit beside the weights | 370 to 508 [EUROPA 2026, 1T MoE on JUPITER, Activation offloading to Grace]                 |
| Compute the step of Muon on the GPU instead of the CPU             | it fell from 41.7 to 2.2 s                                                                                                           | 441 to 597 [EUROPA 2026, 1T MoE on JUPITER, FlexShard: Muon without the communication]      |
| Allocate the buffers of the gathers in the pool of the computation | peak memory from 88.1 to 74.6 GiB                                                                                                    | 996 to 1,210 [EUROPA 2026, 1T MoE on JUPITER, De-fragging FSDPs Streams]                    |
| All together, with further measures                                |                                                                                                                                      | about 1,300 [EUROPA 2026, 1T MoE on JUPITER, Upstreaming contributions and closing remarks] |

In the first row, the repeated computation did not lengthen the step, because the GPU was waiting anyway: it had been idle for most of the step [EUROPA 2026, 1T MoE on JUPITER, Activation offloading to Grace].

The third row is consistent in itself: at 65,536 tokens, the two rates correspond to steps of 149 and 110 s, and the difference is the time saved in the optimiser.

> **Calculation.** Duration of a step before and after: 65,536 tokens ÷ 441 tokens per second = 149 s; 65,536 ÷ 597 = 110 s, or 39 s less

**Memory that nobody can use.** The fourth measure repaired a loss that appeared after an upgrade of the software [EUROPA 2026, 1T MoE on JUPITER, De-fragging FSDPs Streams]. PyTorch keeps a separate pool of memory for each queue of the GPU, and memory freed in one pool can be used only by the same queue [EUROPA 2026, 1T MoE on JUPITER, De-fragging FSDPs Streams]. The queues for communication held 27.3 GiB, of which 6.4 were in use [EUROPA 2026, 1T MoE on JUPITER, De-fragging FSDPs Streams], while the computation found no free block of 4 GiB.

**Strength of the evidence.** These are the consortium’s own measurements on one machine. At 1,300 tokens per second a GPU performs 256 TFLOP/s, about 26% of the peak rate of an H100, if the GPU in these modules has the same. The report describes the preparation and contains no result of a complete run (EUROPA 2026, 1T MoE on JUPITER).

> **Calculation.** Rate of computation on JUPITER: 6 × 32.8 billion × 1,300 tokens per second = 256 TFLOP/s; ÷ 989 TFLOP/s = 26%

**To remember.** The sequence of measures followed one question each time: does the GPU wait for the network, for memory, or for the CPU?

#### Moving single pages instead of whole tensors (research level)

Frameworks usually move whole classes of state, such as the complete optimiser state, even if only a small part does not fit. The system TRANSIT moves only the overflow. It places all tensors in a memory that CPU and GPU share, and lets the GPU read pages on the host in place, without copying them first [Kim et al. 2026b, 4.2. Implementation and Deployment].

For Llama 3 70B on 16 H100s, TRANSIT left 26 GB for each GPU on the host, whereas three other methods moved 80, 108, and 125 GB [Kim et al. 2026b, 5.2. Memory Oversubscription Performance]. It reached 433 TFLOP/s on each GPU [Kim et al. 2026b, 5.2. Memory Oversubscription Performance], against 258, 272, and 305 [Kim et al. 2026b, 5.2. Memory Oversubscription Performance] with these methods, and 418 on 24 GPUs without any transfer. All runs used full recomputation. Part of the difference is the amount that is moved, and not only the way of moving it. In a separate test, each GPU kept more than 90% of its rate without transfers when up to half of the GPUs were removed [Kim et al. 2026b, 5.3. Scale-In Efficiency]. With larger reductions, of 60 and 75%, it fell by 18 and 25% [Kim et al. 2026b, 5.3. Scale-In Efficiency] for two models with experts.

This answers another question than the rest of the lecture: how few accelerators are enough. A run on fewer GPUs takes longer, even if each of them works as fast as before.

**To remember.** Move only what does not fit. Judge a reduction in GPUs by the time to the result as well as by the rate of each GPU.

## 8. Choosing an arrangement

**In short.** The choice follows from a few calculations in a fixed order: the state on each accelerator, the activations of a sequence, and the tokens that hide a gather at the bandwidth of the group. For the example, full division over whole servers is simple. By our calculation it is faster than a split of the layers if the exchanges inside the layers are slow, and about equal if they are fast. It reaches its limits when each GPU receives fewer tokens than a sequence, when sequences are long, or when the network is slow.

### The order of the decisions

1.  **Does the state fit?** Calculate 16 bytes for each parameter, or 18 to 20 with gradients in 32 bits, depending on whether a 16-bit gradient is kept as well. Divide by the number of GPUs that share the state, and add three to four whole layers.
2.  **Do the activations of one sequence fit?** Add 34 bytes for each token, number of the width, and layer. If they do not fit, recompute the cheap operations first, and then a part of the layers.
3.  **Which bandwidth does the group reach?** Count the GPUs of each server that belong to it, and use a measured rate.
4.  **Are the gathers hidden?** Compare the tokens of a pass with the threshold of §2. If they are too few, use larger passes, keep the weights whole between passes, or divide the model as well.
5.  **Is the calculation right?** Measure a step on a few servers, and identify in the profile where the GPU waits.

**To remember.** Decide in the order state, activations, bandwidth, and threshold, and then measure.

### Two arrangements for the same 64 GPUs

**Full division.** All 64 GPUs share one state. Each processes its four sequences one after another, recomputes the cheap operations and a quarter of the layers, and uses 71 GB. A step takes 15.1 s (§6).

**Split layers.** The eight GPUs of a server share every layer, as in Lecture 1.1, and the eight servers are copies of each other, with the optimiser state divided among them (stage 1). Nothing is recomputed, and a GPU requires 59 GB. The step takes 17.5 to 24.3 s, depending on the rate that the exchanges inside the layers reach.

| Share of the peak rate | Full division | Split layers   |
|-----------------------:|--------------:|:---------------|
|                    40% |        18.9 s | 21.0 to 27.7 s |
|                    50% |        15.1 s | 17.5 to 24.3 s |
|                    70% |        10.8 s | 13.6 to 20.4 s |

In the table, full division is faster at every compute rate. Three assumptions favour it. Hidden communication is counted as free. If the computation became 6 to 33% slower during the 5.5 s of transfer, as in the test described in Lecture 1.1 §5, the step would take 0.3 to 1.4 s longer. The recomputation of the cheap operations is counted as free as well, and could add up to 0.7 s (§6). With both costs, full division takes up to 17.2 s. Finally, the split layers are assumed to hide none of the exchanges inside a layer, although programs can overlap a part of them (see Lecture 1.3 §5).

> **Calculation.** Steps at other compute rates: 40% of the peak: full division 18.9 s, split layers 21.0 s at 370 GB/s to 25.7 s at 150 GB/s, and up to 27.7 s with exposed sequence parallelism; 50% of the peak: full division 15.1 s, split layers 17.5 s at 370 GB/s to 22.3 s at 150 GB/s, and up to 24.3 s with exposed sequence parallelism; 70% of the peak: full division 10.8 s, split layers 13.6 s at 370 GB/s to 18.4 s at 150 GB/s, and up to 20.4 s with exposed sequence parallelism

> **Calculation.** Slower computation beside the exchanges: Transfer in a step: 4 passes × 239 × 5.7 ms = 5.5 s; 6% slower: 5.5 s × (1 − 1 ÷ 1.06) = 0.3 s of computation lost; 33% slower: 5.5 s × (1 − 1 ÷ 1.33) = 1.4 s

> **Calculation.** Full division with its costs included: Step of §6: 15.1 s; Computation slowed by 33% during the exchanges: 1.4 s; Cheap operations at 5% of the computation: 0.7 s; Sum: 17.2 s

Full division thus keeps a clear advantage if these exchanges run at 150 GB/s, the rate measured for buffers of similar size (22.3 s). At 370 GB/s (17.5 s) the two arrangements are about equal, and only a measurement can decide.

A published configuration agrees with the limit given by the sequence. In a test of Megatron-LM with sequences of 4,096 tokens, a model with 70 billion parameters had 2,048 tokens for each GPU [How to Scale Your Model, Ch. 12, ¶190], half a sequence, and was divided over 16 GPUs [How to Scale Your Model, Ch. 12, ¶191].

The calculation for split layers

Each server processes its 32 sequences one after another. The computation takes 13.9 s, and the exposed part of the exchange of gradients and updated weights, in rail groups, 0.3 s. The exchanges inside the layers are added. With the 370 GB/s that were measured for very large buffers they take 3.3 s, and the step 17.5 s. With the 150 GB/s measured for buffers of similar size they take 8.0 s, and the step 22.3 s. The 59 GB presuppose sequence parallelism. If its further exchanges are not hidden, the step takes 18.3 to 24.3 s.

> **Calculation.** The step with split layers on 64 GPUs: State with stage 1: (4 + 12 ÷ 8) × 70 billion ÷ 8 = 48.1 GB, and activations of one sequence 11.2 GB, together 59.4 GB; Computation: 13.9 s; Exchange inside the layers: 8.0 s at 150 GB/s, 3.3 s at 370 GB/s; Gradients and updated weights: 2 × 7/8 × 17.5 GB ÷ 50 GB/s = 0.61 s. The last backward pass hides 0.29 of the 0.31 s for the gradients; Sum: 22.3 or 17.5 s; With the further quarter of sequence parallelism, if none of it is hidden: 24.3 or 18.3 s

Lecture 1.1 §5 obtained 15.5 s for the same split of the layers at 150 GB/s, on 512 GPUs. It calculated with the full peak rate, at which the computation takes 7.0 s, whereas we assume half of it and therefore 13.9 s.

**To remember.** The exchanges inside the layers decide the result, so measure their rate first.

### Where full division alone reaches its limits

The example suits full division, because each GPU has several whole sequences and a fast network. Four changes end this.

> **Calculation.** Limits in the example: One million tokens ÷ 512 GPUs = 2,048; Longest sequence: 57.2 GB ÷ 6.49 GB × 4,096 = 36,116 tokens

| Change                         | Consequence in the example                                                             |
|:-------------------------------|:---------------------------------------------------------------------------------------|
| more GPUs for the same batch   | on 512 GPUs, half a sequence for each                                                  |
| longer sequences               | above about 36,000 tokens, a sequence no longer fits even if all layers are recomputed |
| a slower network               | with one card of 12.5 GB/s for each server, 39,000 tokens are needed in a pass         |
| smaller layers on many servers | gathers of 128 MiB over 32 servers reached at most 120 GB/s                            |

The first is the case of Llama 3 (§3). Lecture 4.5 §1 shows how several methods are combined.

**To remember.** If each GPU receives at least one whole sequence that fits into its memory, begin with full division over whole servers. Otherwise divide the model as well, by splitting the layers or by a pipeline. If only the gathers are exposed, first compare the remedies of step 4.

## 9. Summary

**In short.** Sharded data parallelism removes copies of the training state and replaces them with exchanges. It loses little time if each pass contains enough tokens to hide most of the exchange, and recomputation makes room for their activations.

Dividing the optimiser state and the gradients causes no additional traffic if a step has one pass. Dividing the weights as well increases the bytes by half. They are hidden only if the next layer is gathered while the current one computes, and if a pass has enough tokens.

The bandwidth depends on the placement of the group. In a whole-server group, one copy enters each server and all its network cards share the work. In a rail group, each GPU has only its own card. On H100 servers with eight cards, full division over whole servers is simple, and by our calculation a single sequence of 4,096 tokens hides its exchanges. Compared with split layers it is clearly faster only if the exchanges inside the layers are slow, and otherwise about equal. If a GPU receives less than one sequence, the model is divided as well. If the layers are split inside a server, the weights are exchanged in rail groups. The activations are not divided, and are reduced mainly by recomputation.

| Observation                                                 | Likely cause                                                      | First check                                                             |
|:------------------------------------------------------------|:------------------------------------------------------------------|:------------------------------------------------------------------------|
| The GPU is idle before every layer, by about the same time  | gathers start when they are needed                                | is prefetching on, and in which order do the exchanges run?             |
| Gaps in spite of prefetching                                | too few tokens in a pass, or a gather far below the expected rate | tokens against the threshold of §2, and the measured rate of the gather |
| Out of memory in the backward pass, although the state fits | activations, or units that are too large                          | the sum of state, three units, and activations                          |
| The step of the optimiser grows with the number of servers  | matrices are gathered in the optimiser                            | which optimiser, and how its matrices are divided                       |

**Numbers worth remembering.** Full division leaves 16 bytes for each parameter, divided by the number of members. A gather of 1 GB or more over whole H100 servers reaches about 300 GB/s for each GPU, and over a rail group at most 50. At 300 GB/s it is hidden from about 1,600 tokens in a pass at half of the peak rate, and from 3,200 at the full rate. Recomputing whole layers costs about a third more computation.

**To remember.** First calculate what each accelerator has to hold, then what it has to send, and last whether it has enough computation to hide the sending.

## 10. Open questions

**In short.** We found no comparison of the arrangements under equal conditions. It is also open how matrices should be divided for new optimisers.

- **A comparison under equal conditions.** We found no study that compares all these arrangements on one model and cluster with equal batches. The closest one ran Llama 3 70B with full division, with full division and split layers, and with split layers and a pipeline [Kim et al. 2026b, 5.3. Scale-In Efficiency], but with global batches of 240, 48, and 30 sequences [Kim et al. 2026b, Table 1]. It shows the rates only in a figure (Kim et al. 2026b).
- **The best way to divide matrices.** Owners of whole matrices and an exchange inside the optimiser are both in use in large runs. Which one is preferable depends on the size of the units, the group, and the optimiser, which our sources do not vary together.

**To remember.** Memory and bytes can be calculated. The best choice for a given cluster still has to be measured.

## 11. Check yourself

**In short.** Seven questions apply the main ideas to other cases.

1.  **Explain.** Why does dividing the optimiser state cause no additional traffic, whereas dividing the weights does?
2.  **Estimate.** Four servers with four GPUs each gather a tensor of 16 GB. Each GPU has a network card of 50 GB/s, and the links inside a server are much faster. How long does the gather take if every GPU receives its own copy, and how long if one copy enters each server? What changes if the group contains only one GPU of each server?
3.  **Estimate.** New accelerators reach 2.5 times the compute rate, but the network and the links stay the same. How many tokens in a pass are now required to hide the gathers of the running example, if the programs again reach half of the peak rate? Is one sequence still sufficient?
4.  **Diagnose.** A team trains the model of the example with full division on eight servers whose eight GPUs share one network card of 12.5 GB/s. A step has four passes of 4,096 tokens. Prefetching is on, but the GPUs are idle for most of the time. Name the cause and two remedies.
5.  **Diagnose.** Training with Adam runs well. After a change to Muon, the step becomes much longer, and the additional time grows with the number of servers. What do you examine?
6.  **Decide.** A run with experts changes from eight passes in a step to one. Why does stage 2 become more attractive, and what does it save for each parameter with weights in 16 bits, gradients in 32 bits, and 64 members?
7.  **Decide.** A paper reports that a second copy of the weights in each server makes training 98% faster. The authors measured it on servers whose eight GPUs share one network card of 12.5 Gb/s, that is, 1.6 GB/s for the whole server. What do you check before adopting it on H100 servers with eight cards of 50 GB/s?

Answers

1.  With full copies, the ring takes two trips with the gradients. In stage 1, the first trip still carries gradients, and the second carries updated weights instead. If the weights are divided, they are discarded after use, so they have to be gathered in the forward and in the backward pass, which makes three trips.
2.  Each server lacks 3/4 of the tensor, or 12 GB. If every GPU receives its own copy, each card carries 12 GB, which takes 240 ms. If one copy enters the server, the four cards share the 12 GB, and the gather takes 60 ms. With one GPU in each server nothing can be shared, so it takes 240 ms.
3.  The threshold is proportional to the compute rate, so it rises from about 1,600 to about 4,100 tokens. A sequence of 4,096 tokens is just at the threshold and leaves no margin.
4.  The threshold is proportional to the bytes and inversely proportional to the bandwidth. At 12.5 GB/s for each server it is about 39,000 tokens, ten times as many as a pass contains, and every pass repeats all three exchanges. Remedies are fewer and larger passes with recomputed layers, a second copy of the weights in each server, or a split of the layers inside each server, after which the weights can stay whole between the passes.
5.  Muon needs whole matrices. Examine whether every member gathers every matrix at the end of the step, whether the same matrix is processed several times, and whether owners or an exchange inside the optimiser are available.
6.  With eight passes, stage 2 has nine exchanges if the gradients stay divided, and stage 1 has two. With one pass both have two. Stage 1 holds 2 + 4 + 12 ÷ 64 = 6.19 bytes for each parameter and stage 2 holds 2 + 16 ÷ 64 = 2.25, so stage 2 saves 3.94 bytes.
7.  The bandwidth of the test cluster: a server had 1.6 GB/s there and has 400 GB/s here. At this rate a gather over the network is about as fast as the exchange inside the server, so little can be gained. Also the baseline, whether your gathers are hidden already, and whether the memory for the second copy, 2 bytes for each parameter divided by eight, is available.

## 12. Limits of the evidence

**In short.** The bytes that each arrangement holds and sends follow from its definition. The times are our own estimates with an assumed compute rate, and the reported gains of systems come from their developers.

- **Calculated times.** All step times of the 70B model are our calculations. They assume half of the peak rate, equal layers, and one exchange at a time, and have not been compared with a measured step. They omit the attention scores, data loading, and waiting for slow members.
- **The rate of a gather.** The 300 GB/s were measured in tests that did nothing else, with a protocol set by hand [Shteingart et al. 2026, Section 5 Evaluation protocol, ‘Data and replay’], with eight cards of 400 Gb/s for each server, and at most 32 servers. During training the exchange shares the GPU and the network with other work. For rail groups we use the rated 50 GB/s, although a test between two GPUs reached less than half of it with the default setting on five or more servers (Background).
- **Slower computation beside an exchange.** The estimates treat hidden communication as free. Its total cost is not known from our sources.
- **Interested authors.** Almost every measurement of a system was published by its developers, with a baseline of their choice.

Statements without a source, such as those on averages and on the order of decisions, are general knowledge or our own summary.

**To remember.** Transfer the accounting to other models without change, and measure the times again.

Table of evidence

The main measured results are listed with their setting and source. “Developers” means that the authors measured their own system.

| Result                                                                                | Setting                                     | Kind of evidence                                          |
|:--------------------------------------------------------------------------------------|:--------------------------------------------|:----------------------------------------------------------|
| 173 and 186 TFLOP/s on each GPU with full division                                    | 175 billion parameters, 128 to 512 A100s    | developers (Zhao et al. 2023)                             |
| Prefetching in the backward pass: about 18% faster                                    | 175 billion parameters                      | developers (Zhao et al. 2023)                             |
| 7% less for each GPU from 8 to 512 GPUs                                               | 11 billion parameters                       | developers (Zhao et al. 2023)                             |
| Second copy in each server: 20 to 98% faster                                          | fine-tuning, 12.5 Gb/s for a server         | one study, another group (Dai et al. 2024b)               |
| Copy on the host: up to 41% faster                                                    | 10 billion parameters, 32 A40 GPUs          | developers (Park et al. 2026a)                            |
| Muon: 2.1% of the step                                                                | 16,000 GPUs                                 | operator’s report (Frontier Pre-training at Microsoft AI) |
| Recomputing a whole layer: 39% longer                                                 | one layer, 22 billion parameters            | authors of the method (Korthikanti et al. 2022)           |
| Recomputing all layers with experts: 21% less throughput                              | small model, four B300 GPUs                 | developers (Tao et al. 2026)                              |
| Optimiser state on the host: about 2% in the worst case                               | DeepSeek-V3, 256 H100s                      | developers (Yan et al. 2026a)                             |
| Part of the activations on the host: 10 to 18% less memory, 1.6 to 2% less throughput | models with experts                         | developers (Yan et al. 2026a)                             |
| All measures together: 90 to about 1,300 tokens per second                            | 952 billion parameters, 384 GPUs for a copy | operator’s report (EUROPA 2026, 1T MoE on JUPITER)        |

**To remember.** None of these results compares two arrangements on the same model and cluster under equal conditions by an independent group.

## Further reading

- Rajbhandari et al., *ZeRO* (2019): the three stages and the calculation of their traffic (Rajbhandari et al. 2019).
- Zhao et al., *PyTorch FSDP* (2023): the most detailed description of a program that gathers layer by layer (Zhao et al. 2023).
- Korthikanti et al., *Reducing Activation Recomputation in Large Transformer Models* (2022): what a layer stores, and what can be computed again (Korthikanti et al. 2022).
- Tao et al., *Olmo-core* (2026): a worked calculation for moving activations to the host, and measurements of recomputation with experts (Tao et al. 2026).
- EUROPA consortium, *Training a 1T-Parameter MoE* (2026): one team’s sequence of measures on a slow network (EUROPA 2026, 1T MoE on JUPITER).

## References

- Chowdhery et al. 2022. PaLM: Scaling Language Modeling with Pathways. https://arxiv.org/abs/2204.02311
- Dai et al. 2024b. Enhancing Stability for Large Language Models Training in Constrained Bandwidth Networks. https://arxiv.org/abs/2407.01614
- Dao et al. 2022. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. https://arxiv.org/abs/2205.14135
- DeepSeek-AI et al. 2024b. DeepSeek-V3 Technical Report. https://arxiv.org/abs/2412.19437
- DeepSeek-AI et al. 2026a. DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence. https://arxiv.org/abs/2606.19348
- EUROPA 2026, 1T MoE on JUPITER. Training a 1T-Parameter MoE on EU public infrastructure with PyTorch and TorchTitan. https://pytorch.org/blog/training-a-1t-parameter-moe-on-eu-public-infrastructure-with-pytorch-and-torchtitan/
- Frontier Pre-training at Microsoft AI. Frontier Pre-training at Microsoft AI. https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/
- Gao et al. 2026a. MatrixFSDP: communication-free matrix optimizers under ZeRO-3 parameter sharding. https://arxiv.org/abs/2607.05895
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- He et al. 2026d. Zero-SM NCCL: A Systematic Guide to Designing and Deploying SM-Free GPU Communication. https://arxiv.org/abs/2611.18075
- How to Scale Your Model, Ch. 12. How to Scale Your Model: How to Think About GPUs. https://jax-ml.github.io/scaling-book/gpus
- Hugging Face, Smol Training Playbook. The Smol Training Playbook: The Secrets to Building World-Class LLMs. https://huggingfacetb-smol-training-playbook.hf.space/
- Kim et al. 2026b. TRANSIT: Transparent Scale-in for Multi-Node LLM Training. https://arxiv.org/abs/2610.07593
- Kimi Team 2025 (Kimi K2). Kimi K2: Open Agentic Intelligence. https://arxiv.org/abs/2507.20534
- Korthikanti et al. 2022. Reducing Activation Recomputation in Large Transformer Models. https://arxiv.org/abs/2205.05198
- Li et al. 2026j. ScaleAcross Explorer: Exploring Communication Optimization for Scale-Across AI Model Training. https://arxiv.org/abs/2605.24326
- Liang et al. 2024. TorchTitan: One-stop PyTorch native solution for production ready LLM pre-training. https://arxiv.org/abs/2410.06511
- MAI-Thinking-1: Building a Hill-Climbing Machine. MAI-Thinking-1: Building a Hill-Climbing Machine. https://microsoft.ai/wp-content/uploads/2026/06/main_20260602_2.pdf
- Mistral Large 4. Mistral Large 4. https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/main/assets/technical_report.pdf
- Park et al. 2026a. FCDP: Fully Cached Data Parallel for Communication-Avoiding Large-Scale Training. https://arxiv.org/abs/2602.06499
- PyTorch 2026, TorchTitan and TitanRL post. TorchTitan Update: New SOTA Models, Performance at Scale, TitanRL. https://pytorch.org/blog/torchtitan-update-new-sota-models-performance-at-scale-titanrl/
- Rajbhandari et al. 2019. ZeRO: Memory Optimizations Toward Training Trillion Parameter Models. https://arxiv.org/abs/1910.02054
- Release NVIDIA Megatron Core 0.21.0 · NVIDIA/Megatron-LM. Release NVIDIA Megatron Core 0.21.0 · NVIDIA/Megatron-LM. https://github.com/NVIDIA/Megatron-LM/releases/tag/core_v0.21.0
- Shteingart et al. 2026. NCCL-BOT: Closing the Loop on NCCL's Cost Model with Online Bandits. https://arxiv.org/abs/2611.11303
- Sun et al. 2026a. HyperParallel-FSDP: Topology-Aware Fully Sharded Training with Layout-Driven Muon on Ascend SuperPods. https://arxiv.org/abs/2609.21594
- Tao et al. 2026. Supercharging Olmo-core for Efficient and Scalable MoE Training. https://arxiv.org/abs/2611.18956
- Team et al. 2026b. Kimi K3: Open Frontier Intelligence. https://arxiv.org/abs/2607.24653
- Yan et al. 2026a. Scalable Training of Mixture-of-Experts Models with Megatron Core. https://arxiv.org/abs/2603.07685
- Zhao et al. 2023. PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel. https://arxiv.org/abs/2304.11277
