# The key-value cache

Source: https://xserban.github.io/folia/frontier-systems/posts/f7-2-kv-cache/ · Version 0.22 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Liu et al. 2026l, Section 4.1 LLM Call Basics], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how much memory one conversation occupies, and how an engine decides whether to keep its cache, move it to a slower store, or compute it again. This lecture builds on 1.1 and 7.1. Lecture 7.3 continues with separate machines for prompts and answers, and 7.6 with many replicas.*

## Introduction

A language model keeps the keys and values of every token that it has read or written, so that it does not have to compute them again for each new token. Lecture 1.1 introduced this store, the key-value cache, and calculated its size. Lecture 7.1 showed its consequence for a service: the memory for the caches limits how many requests a replica can process together. Memory on the accelerator is therefore a scarce good, and the serving engine has to decide who receives it.

The decision is difficult because most conversations are idle most of the time. An agent waits for the result of a program. A user reads an answer and thinks about the next question. During such a pause, the cache of the conversation is not read, but it still occupies memory that other requests need. If the engine discards it, the complete conversation has to be computed again when the next message arrives. If the engine keeps it, others have to wait. Between these two options lies a third: the cache can be copied to a larger and slower store.

**Running example.** The replica is the one of Lecture 7.1: the dense model with 70 billion parameters in two bytes each, on four H100s. The weights occupy 140 GB of the 320 GB, and 180 GB remain for caches. One conversation, which began with the request of Lecture 7.1, has grown to 32,768 tokens after several further questions. We determine what its cache costs, and what the engine should do with it during a pause. The lengths are assumptions. The resulting times are calculated from peak rates and not measured. In the cases of Lecture 7.1 §2, measured times were about five times as long.

**Outline.** The background lists the stores in which a cache can be placed. §1 calculates the memory of one conversation. §2 compares the three options for a pause and derives a rule for the choice. §3 extends the rule to many requests: how stored caches are found, how often they are reused, and who may share them. §4 examines slower stores in published services. §5 and §6 treat two ways to make caches smaller, fewer bits for each number and fewer tokens. Both can change the answers of the model. §7 combines the measures into a plan for one service.

**To remember.** A cache occupies memory whether or not it is used. The engine therefore needs a rule that states for every pause whether the cache stays, moves, or is computed again.

## Background: the stores for a cache

**In short.** An engine divides the memory for caches into small blocks and assigns them to requests. Caches that do not fit into the memory of the GPUs can be placed in the memory of the host or on disks, which are larger and slower.

Four facts from earlier lectures are needed. In the example, each token leaves 327,680 bytes in the cache (see Lecture 1.1 §2). A decode step reads the weights once, and the complete cache of every request in the batch (see Lecture 7.1 §2). The engine allocates memory in blocks, each for a fixed number of tokens, for instance 16, and a table records which block belongs to which request (see Lecture 7.1 §6). Finally, the keys and values of a token depend only on the tokens before it, so two requests with the same beginning can share its blocks.

### Four places

The memory of the GPU is called HBM in most papers. It is the only place from which the GPU can read a cache at full speed. The other places are reached through slower links, and Lecture 1.2 §4 describes them. The following table gives the values with which this lecture calculates.

| Store                      | Bandwidth for each GPU            | Capacity                                                | Who can read it         |
|:---------------------------|:----------------------------------|:--------------------------------------------------------|:------------------------|
| Memory of the GPU          | 3.35 TB/s                         | 80 GB for each GPU, minus the weights                   | this GPU                |
| Memory of the host         | 64 GB/s, the peak of the link     | hundreds of gigabytes to some terabytes for each server | the GPUs of this server |
| Disks (SSDs) in the server | about 3.6 GB/s, one measured case | tens of terabytes                                       | this server             |
| Storage of the cluster     | depends on the network            | almost any                                              | all servers             |

The first two bandwidths are peak rates, so times calculated from them are lower bounds. The link between host and GPU can be much slower in a given server. In one that Lecture 1.2 describes, it reached 14.2 GB/s and not 64. The capacities are typical orders of magnitude and not taken from a single system.

The literature numbers these places as *tiers*, beginning with the memory of the GPU. We call them stores and name each one.

**To remember.** Each store is larger and slower than the one before. Only the memory of the GPU is fast enough for a cache that is read at every step.

## 1. What one conversation occupies

**In short.** The example conversation of 32,768 tokens occupies 10.7 GB. Only 16 such conversations fit into the replica, compared with 134 short ones, and a token costs about eight times as much. How many bytes a token needs is decided when the model is designed. Published models differ by a factor of several hundred.

Before the engine can decide about a cache, it has to know how large it is. The size is the product of two numbers: the tokens in the conversation, which grow with every message, and the bytes for each token, which the model determines.

### A conversation grows

The request of Lecture 7.1 occupied 1.34 GB, for 4,096 tokens on average. After several further questions, with documents attached, the same conversation has 32,768 tokens. Its cache now has 10.7 GB. The free memory of the replica holds 16 such conversations and not 134.

> **Calculation.** The conversation after 32,768 tokens: 32,768 × 327,680 bytes = 10.7 GB; Free memory of the replica: 180 GB, ÷ 10.7 = 16 conversations; With 4,096 tokens each: 134

A decode step of the full replica reads 172 GB of caches and 140 GB of weights and takes at least 23.3 ms. With 134 short conversations it took 23.9 ms, almost the same, because the memory is equally full. But only 16 users receive a token from it. A token therefore costs 5.8 GPU-milliseconds and not 0.71.

> **Calculation.** The step of the full replica: 16 × 10.74 GB = 172 GB of caches, + 140 GB of weights = 312 GB; ÷ 13.4 TB/s = 23.3 ms; Cost of a token: 4 × 23.3 ms ÷ 16 = 5.8 GPU-milliseconds, and 0.71 with 134 short ones

Figure 1 shows this relation for other lengths. When memory is full, the duration of a step hardly depends on how long the conversations are, or on the format in which the caches are stored. It is roughly the time to read the memory once. What changes is the number of conversations that share the step, and with it the cost of each token.

**Figure 1.** Memory of the four H100s when all conversations have the same length. Beside the weights, each segment is the cache of one conversation. Longer conversations leave room for fewer users, while a step of the full replica takes almost the same time. *Try:* change the length from 32,768 to 4,096 tokens, and then store the caches in 8 bits. *Simplified:* no memory is reserved for intermediate results or for the engine, so real numbers are lower. The step is a lower bound.

Such long contexts are common in the traffic of agents. In a sample of calls to GitHub Copilot from June and July 2026, the median prompt had 61,000 tokens, and the median answer 179 [Liu et al. 2026l, Section 4.1 LLM Call Basics]. Our replica could hold nine conversations of this length.

**To remember.** The cache grows in proportion to the conversation. Eight times the length means eight times fewer users in a full replica, and a token that is eight times as expensive.

### The design of the model

The bytes for each token follow from the shape of the model. They are the product of the number of layers, the numbers that each layer stores for a token, and the bytes for each number. Lecture 3.2 §1 and §2 explain the designs that reduce the first two factors. The engine cannot change these afterwards, because the model was trained with them. The third factor can be reduced later, with a possible loss of quality (§5).

| Model                                                                     |                     Bytes for each token | Cache of 32,768 tokens |
|:--------------------------------------------------------------------------|-----------------------------------------:|-----------------------:|
| Llama 3.1 405B, shared keys and values                                    |     516,096 [Zhao et al. 2025a, Table 1] |                16.9 GB |
| The example, shared keys and values                                       |                                  327,680 |                10.7 GB |
| DeepSeek-V3, latent attention                                             |      70,272 [Zhao et al. 2025a, Table 1] |                 2.3 GB |
| DeepSeek-V4.1-Flash, latents shared by layers and pairs of tokens, 4 bits | 890 [DeepSeek-AI et al. 2026b, Abstract] |                0.03 GB |

The first and third values come from a comparison by DeepSeek with 16-bit numbers (Zhao et al. 2025a), the last one from the report on the model (DeepSeek-AI et al. 2026b). DeepSeek-V4.1-Flash also stores a short window of recent tokens in each layer, whose size does not grow with the conversation.

The models differ in size, age, and quality, so the table is not a ranking. It shows how much of the problem of this lecture is settled before a service starts. A team that plans many long conversations should compare the bytes for each token before it chooses a model, just as it compares the scores.

**To remember.** The largest differences in the size of a cache come from the design of the model. Estimate the bytes for each token before you choose a model for long conversations.

Blocks, or addresses that appear contiguous

Allocation in blocks has a price, because the attention kernel has to follow a table (see Lecture 7.1 §6). vAttention, a system of 2024, avoids the table. It uses the virtual memory of the GPU: the cache is contiguous in virtual addresses, and physical memory is attached only when it is needed [Prabhu et al. 2024, 1. Introduction]. An ordinary kernel can then read it.

The method has limits of its own. The driver attaches memory only in pieces that are multiples of 2 MB [Prabhu et al. 2024, 1. Introduction], and each allocation takes time [Prabhu et al. 2024, 1. Introduction]. The authors changed the driver to use smaller pieces. They measured a gain in prefill, whereas in decode it was only as good as the best kernel with blocks [Prabhu et al. 2024, 7.2. Decode Evaluation]. In decode, the time is spent on reading, and the additional work for the table is hidden behind it.

Blocks have a further advantage that counts in this lecture. A block is a convenient unit for sharing, copying, and discarding a part of a cache.

**To remember.** Contiguous addresses make kernels simpler and prefill faster. Blocks make it easier to share and move parts of a cache.

Different kinds of cache in one pool of memory

In hybrid models, some layers keep a cache that grows and others a state of fixed size (see Lecture 3.2 §6). If each kind had a separate region of memory, one of them could be full while the other had space. Engines therefore use one pool for both. For Qwen3-Next, vLLM chooses the number of tokens in a block so that the blocks of both kinds of layer have the same size in bytes [vLLM 2025, Qwen3-Next blog post, Hybrid Attention: Efficient Context Modeling]. Moonshot does the same for Kimi K3, where states and latents are packed into one pool of pages of equal size [Team et al. 2026b, Section 5.4 Inference and Online Serving, ‘Unified cache layout for hybrid KDA–MLA attent…].

**To remember.** One pool with blocks of equal size lets every kind of layer use the memory that is free.

## 2. Keep, copy, or compute again

**In short.** During a pause, a cache can stay in the memory of the GPU, be copied to a slower store, or be discarded and computed again. Two conclusions hold in the example under all conditions that we examine. At the median pause of a tool, keeping costs less than computing again, and copying would save little and load the link. At the pauses of users, copying to the host costs least, as long as the host has space and the link is not overloaded. How long keeping is cheaper than computing again is much less certain. A simple estimate gives about 19 seconds, and the conditions of a real service can change it to one or two seconds or to three minutes and more.

The conversation has received its answer, and the next message has not arrived. The replica is full, and other requests wait for memory. We compare the options in GPU-seconds, as in Lecture 7.1, since the operator pays for the time of the GPUs, whether they compute or only store.

### Three options and their costs

**Keep.** The cache stays where it is. When the next message arrives, the answer can start at once. During the pause nobody reads this cache, so it may seem to cost nothing. But its place could be used by another conversation, whose tokens would share the reading of the weights in every step. This lost output is the cost of keeping. We call it the *rent* of the cache.

The conversation occupies 6.0% of the memory for caches. If the cost of the replica is divided in proportion to this memory, the conversation pays for 6.0% of the four GPUs, or 0.24 GPU-seconds for each second of the pause. This is an upper estimate. Because the paused cache is not read, the steps of the other 15 conversations are shorter, and by our calculation the replica loses only 2.9% of its output. The rent is then 0.12.

> **Calculation.** Keeping the conversation in GPU memory: Share of the memory for caches: 10.7 ÷ 180 = 6.0%; The same share of four GPUs: 4 × 0.0597 = 0.24 GPU-seconds for each second

> **Calculation.** The output that is lost: 16 conversations: 16 ÷ 23.27 ms = 688 tokens a second; 15 conversations: 301 GB in 22.47 ms, 668 tokens a second; Loss: 2.9%, or 4 × 0.029 = 0.116 GPU-seconds for each second

**Compute again.** The engine discards the cache. When the next message arrives, the complete conversation is processed as one prompt. The cost does not depend on the pause, but on how the engine computes the prompt.

In a step of its own and at the peak rate, the prefill of 32,768 tokens takes 1.16 s on the four GPUs and costs 4.6 GPU-seconds. Attention would add about a third. Two conditions change this value much more:

> **Calculation.** Computing the conversation again: 32,768 tokens × 140 GFLOP = 4,588 TFLOP; ÷ 3,956 TFLOP/s = 1.16 s; × 4 GPUs = 4.6 GPU-seconds

- *A slower engine.* In one measured case of Lecture 7.1 §2, prompts of about 1,000 tokens took 4.7 times as long as the lower bound. If this factor also holds for our long prompt, the cost is 22 GPU-seconds. [Calculation: Computing again at the measured speed: 4.7 × 4.64 = 22 GPU-seconds; Wait of the user: 4.7 × 1.16 s = 5.5 s]
- *Idle arithmetic.* By the calculation of Lecture 7.1 §4, decode steps can compute pieces of a prompt almost for free. With 16 running requests, about 279 tokens fit into each step. If no other prompt needs this reserve, only the memory costs something. It is allocated as the prompt advances, on average half of the final size, which costs about 0.3 GPU-seconds. The user, however, waits at least 2.7 s. [Calculation: Computing again in idle arithmetic: Balance point: about 295 tokens in a step, − 16 = 279; 32,768 ÷ 279 = 118 steps, × 23.3 ms = 2.7 s; Memory during this time, on average half of the final size: 2.75 × 0.239 ÷ 2 = 0.33 GPU-seconds] In a replica that constantly receives long new prompts, the reserve is already in use, and the full price applies.

**Copy.** The engine writes the cache to the memory of the host, releases the memory of the GPU, and loads the cache when the next message arrives.

At the peak rate of the link, 10.7 GB take 42 ms in each direction. During this time the cache still occupies its place in the GPU, which costs 0.02 GPU-seconds in total. The user waits 42 ms longer. At the 14.2 GB/s that were measured in one server (see the background), it is 0.19 s in each direction and 0.09 GPU-seconds.

> **Calculation.** Copying the conversation to the host: 10.7 GB ÷ (4 × 64 GB/s) = 42 ms in each direction; The place in GPU memory is occupied for 2 × 42 ms: 0.084 s × 0.24 = 0.02 GPU-seconds

> **Calculation.** Copying at 14.2 GB/s: 10.7 GB ÷ (4 × 14.2 GB/s) = 0.19 s in each direction; 2 × 0.19 s × 0.24 = 0.09 GPU-seconds

The copy is so much cheaper than the computation because each byte of the cache is the result of many operations. In the example there are about 427,000 of them. While one byte arrives from the host, an H100 could perform about 15,500 operations. Loading is therefore about 28 times faster than computing, if both run at their peak rates.

> **Calculation.** Operations stored in one byte of cache: The example: 140 GFLOP ÷ 327,680 bytes = 427,246; DeepSeek-V3: 74 GFLOP ÷ 70,272 bytes = 1.05 million; DeepSeek-V4.1-Flash: 16 GFLOP ÷ 890 bytes = 18 million; One H100 while a byte arrives from the host: 989 TFLOP/s ÷ 64 GB/s = 15,453

**To remember.** Keeping has a price for each second, computing again a price for each return. Copying is cheap, because loading a byte takes far less time than the operations that produced it.

### Pauses in practice

How long real pauses are was measured in the traffic of GitHub Copilot in June and July 2026. The authors distinguish two kinds. Within a turn, the agent works by itself, and the cache waits for the result of a tool. Between two turns, it waits for the user. Within a turn, half of the pauses were shorter than 1.2 s, and 95% shorter than 38 s. Between turns, these values were 160 s and 4,431 s [Liu et al. 2026l, Table 8]. The table applies the costs of the example to these four values.

> **Calculation.** The rows of the table: Keep, smaller rent: 1.2, 38, 160, and 4,431 s × 0.116 = 0.1, 4, 19, and 515 GPU-seconds; Keep, larger rent: × 0.239 = 0.3, 9, 38, and 1,057

| Pause                             |         Keep | Copy to the host |  Compute again |
|:----------------------------------|-------------:|-----------------:|---------------:|
| Tool, median: 1.2 s               |   0.1 to 0.3 |     0.02 to 0.09 |      0.3 to 22 |
| Tool, 95th percentile: 38 s       |       4 to 9 |     0.02 to 0.09 |      0.3 to 22 |
| User, median: 160 s               |     19 to 38 |     0.02 to 0.09 |      0.3 to 22 |
| User, 95th percentile: 74 minutes | 515 to 1,057 |     0.02 to 0.09 |      0.3 to 22 |
| *Longer wait of the user*         |       *none* | *0.04 to 0.19 s* | *1.2 to 5.5 s* |

Cost of a pause in GPU-seconds for the example conversation in a full replica (calculated, with the ranges derived above). Copying and the 0.3 for computing again are given at the larger rent. With the smaller one, they are halved like the cost of keeping.

Two conclusions hold over the complete ranges. At the median pause of a tool, keeping costs less than computing again, but only slightly less if the whole prompt fits into idle arithmetic (0.29 against 0.33 at the larger rent). At the pauses of users, copying costs less than both alternatives, by a factor of more than three. A third question remains open: at the median pause of a user, the ranges for keeping and for computing again overlap. A service without a slower store has to decide it by measurement.

By its cost alone, copying would be best at every pause. Three conditions speak against this for tools:

- **The link is shared.** If all 16 conversations were copied at every call of a tool, with answers of 179 tokens between the calls, this would use up to 16% of the link at its peak rate. At 14.2 GB/s it would use up to 73%, and caches could wait for each other. Slower steps lower these shares. [Calculation: The load of the link: One answer: 179 steps × 23.3 ms = 4.2 s; 16 × 10.74 GB ÷ 4.2 s = 41 GB/s in each direction; 41 ÷ 256 = 16%, and 41 ÷ (4 × 14.2) = 73%]
- **The place may be lost.** After the pause, the conversation needs memory on the GPU again. If the replica is full, it has to wait until another request finishes. The authors of Continuum, a system for agents, observed that this wait occurs again at every turn, even if the cache can be loaded from the host [Li et al. 2025d, 1. Introduction].
- **The host has a limited capacity too.** If 1 TB of its memory is reserved for caches, it holds 93 conversations like ours. §4 calculates how long a cache survives there.

Continuum therefore keeps the cache of an agent on the GPU for a limited time. The time-to-live is calculated from the cost of loading or computing again and from the expected wait in the queue [Li et al. 2025d, Abstract]. If the tool has not answered by then, the memory is released.

The authors of the study at GitHub Copilot reach a similar conclusion from the lengths alone. Pauses within a turn are typically too short to justify the removal of a cache [Liu et al. 2026l, Section 7.1 Idle Time Distributions], whereas those between turns are long enough to move it [Liu et al. 2026l, Section 7.1 Idle Time Distributions].

**To remember.** Keep a cache on the GPU during a typical tool call. Copy it to a slower store when the conversation waits for a user, provided that the store has space and the link has capacity.

### The break-even pause

For tools that run longer, an engine needs a limit: how long is keeping cheaper than computing again? The rent grows with every second and at some moment reaches the price of a new computation.

With the simple values of 0.24 GPU-seconds for each second and 4.6 GPU-seconds, this moment comes after about 19 seconds. The ranges above shift it in both directions, from about 1.4 seconds with idle arithmetic to about 3 minutes with a slow engine and the smaller rent. Attention would extend it further.

> **Calculation.** The break-even pause: 4.64 GPU-seconds ÷ 0.239 for each second = 19 s; Check: 180 GB hold 549,316 tokens, and 549,316 × 140 GFLOP ÷ 3,956 TFLOP/s = 19 s

> **Calculation.** The range of the break-even pause: Shortest: 0.33 GPU-seconds in idle arithmetic ÷ 0.239 = 1.4 s; With the smaller rent: 4.64 ÷ 0.116 = 40 s; Longest: also a prompt that takes 4.7 times as long: 4.7 × 40 = 188 s

The 19 seconds are therefore an order of magnitude and not a setting. The free memory of the replica holds the caches of about 549,000 tokens, and the replica needs 19 seconds to compute this many tokens. The break-even pause is the time in which the replica could fill its cache memory again. The length of the conversation does not appear in it, because a longer conversation occupies more memory and takes longer to compute again in the same proportion.

This independence holds only as long as attention adds little arithmetic. For the whole prompt, this part grows with the square of the length (see Lecture 1.1 §1). With it, the 19 seconds become 20 at 4,096 tokens, 25 at 32,768, and 43 at 131,072. Figure 2 shows the three options with their ranges.

> **Calculation.** The break-even pause with attention: Attention for each token of a prompt of s tokens: 4 × 8,192 × 80 × s ÷ 2 operations, on average; Divided by 140 GFLOP: 3.8% at 4,096, 31% at 32,768, and 123% at 131,072 tokens; 19.4 s × 1.038 = 20 s, × 1.31 = 25 s, × 2.23 = 43 s

**Figure 2.** Cost of the three options for the example conversation, against the length of the pause, on logarithmic scales. Copying is far below the other two at the pauses of users, and keeping is below computing again at the median pause of a tool. Where keeping and computing again are equal is uncertain, because their bands overlap for pauses between about 1.4 seconds and 3 minutes. Within the bands, the lines show the simple estimate: the larger rent, and a prompt computed at the peak rate in a step of its own. *Try:* store the cache in 8 bits, and observe how the overlap moves. *Simplified:* the replica is full and others wait, every conversation returns, the link and the host have capacity, and the arithmetic of attention is omitted.

**To remember.** The break-even pause is roughly the time in which the replica could compute the contents of its cache memory again. Measure the speed of the prefill and the idle arithmetic of your service before you derive a limit from it.

### When the answer changes

Three further assumptions can fail in practice.

**Memory without demand has no rent.** We charged the conversation for its memory because other requests waited for it. At night, when the replica is half empty, nobody waits, and keeping costs nothing. Engines use this. They leave a cache where it is after the end of a request, and overwrite it only when the memory is needed.

**Not every conversation continues.** If only half of the conversations return, computing again is needed only half as often, and the break-even pause is halved. Keeping, in contrast, is paid for every conversation. A copy is written for every conversation, but read back only for those that return.

**Smaller caches are worth keeping longer.** If the cache is stored in 8 bits, twice as many tokens fit into the same memory, and the break-even pause doubles. The effect is stronger for designs with few bytes for each token. A byte of the cache of DeepSeek-V4.1-Flash results from about 18 million operations, compared with 427,000 in the example. Discarding such a cache is wasteful, and §4 shows that DeepSeek keeps it for days.

**To remember.** Keep while nobody needs the memory. When others wait, the value of a cache depends on the length of the pause, the chance of a return, and the operations stored in each byte.

The comparison in symbols

Two quotients describe the decision for any model and machine. Let $c$ be the bytes of cache for each token and $f$ the operations for each token of a prompt, about twice the number of active parameters. Let $P$ be the peak rate of one GPU, $B$ the bandwidth of its link to the store, $G$ the number of GPUs, and $M$ their free memory for caches. For a conversation of $s$ tokens, the times are

$$
T_{\text{again}} = \frac{f\,s}{G\,P}, \qquad T_{\text{load}} = \frac{c\,s}{G\,B}.
$$

The larger rent is $G\,c s / M$ for each second, and computing again costs $G\,T_{\text{again}}$. They are equal after the pause

$$
T^{*} = \frac{f\,M}{c\,G\,P}, \qquad \text{and} \qquad \frac{T_{\text{load}}}{T_{\text{again}}} = \frac{c\,P}{f\,B}.
$$

Neither quotient contains $s$. In the example, $T^{*}$ is 19 s and the ratio 1/28, with the larger rent and peak rates. For DeepSeek-V3 with 37 billion active parameters, $f/c$ is 2.5 times as large, so the ratio falls to 1/68. This requires that the work and the cache are divided evenly among the GPUs. If a latent cache is stored on all GPUs because it cannot be divided by heads, each of them has to receive the whole, and loading loses the factor $G$.

With attention, $T_{\text{again}}$ has an additional part that grows with $s^2$. Long conversations are then worth keeping longer than short ones. In the example, $T^{*}$ is doubled at about 107,000 tokens.

The bandwidth from which loading is faster depends on the speed of the prefill. A study by the Indian Institute of Science and Microsoft states for the cache of Llama 2 70B that the link has to provide at least about 1 GB/s [Arya et al. 2026, Section 5.7 Open Problems and Limitations]. The passage does not say which speed of the prefill it assumes. In our example, the limit is 64 ÷ 28 = 2.3 GB/s for each GPU at peak rates, and lower if the prefill is slower.

**To remember.** Two properties of the model decide, the operations and the bytes for each token. The more operations a byte contains, the longer it should be kept.

## 3. Reuse across requests

**In short.** Requests that begin with the same tokens can share the cache of this beginning. Engines find it with a tree or with a hash for each block, and they remove first what was not used for the longest time. In published services of 2025 and 2026, between about a quarter and more than nine tenths of the input came from such a cache. The first token that differs ends the reuse, so small changes at the beginning of a prompt are expensive. A cache that is shared among customers can reveal by its speed what others have sent.

To the engine, the next message of a conversation is a new request, whose prompt contains everything said before. Whether the kept cache helps depends on whether the engine recognises this beginning. The same mechanism also finds beginnings that different users share, such as the instructions that a service places before each conversation. Lecture 7.1 §6 showed the saving for one request.

The user sends 500 new tokens after the pause. If the cache is found, their prefill takes at least 18 ms. If not, all 33,268 tokens have to be computed, which takes 1.18 s, 67 times as long.

> **Calculation.** The next question in the conversation: With the cache: 500 tokens × 140 GFLOP ÷ 3,956 TFLOP/s = 18 ms; Without it: 33,268 tokens, 1.18 s; 1.177 ÷ 0.0177 = 67 times as long

### Finding and removing stored blocks

An engine has to answer two questions quickly: which part of a new prompt is stored, and what can be removed when space is needed.

SGLang keeps a radix tree. Each path from the root spells out a sequence of tokens, and the tree maps such sequences to the corresponding parts of the cache [Zheng et al. 2023, Section 3 Efficient KV Cache Reuse with RadixAttention]. A new prompt is followed along the tree until the first token that is not there. vLLM instead calculates a hash for each block, a short number that identifies its contents, from the tokens in the block and the hash of the block before it [vLLM documentation, prefix caching, Automatic Prefix Caching]. Equal hashes therefore mean, with practical certainty, that everything up to this point is equal.

For the second question, both use least recently used as their basic rule: the part that was not used for the longest time is removed first. SGLang removes the ends of the branches first, so that a beginning shared by several conversations survives as long as one of them [Zheng et al. 2023, Section 3 Efficient KV Cache Reuse with RadixAttention], and parts that a running request uses are never removed [Zheng et al. 2023, Section 3 Efficient KV Cache Reuse with RadixAttention]. Stored caches and running requests use the same memory. If many requests wait, the stored caches give way.

The rule removes caches after long pauses, as §2 suggests. But it does not distinguish between an agent whose tool will answer in a second and a user who has left. A limited time of guaranteed retention, as in Continuum, adds this information.

**To remember.** Engines find a stored beginning by its tokens and remove what was unused for the longest time. This rule does not know who will return.

The order of requests also changes the hit rate

If requests with different beginnings alternate, each one can remove what the next one needs. SGLang therefore sorts waiting requests by the length of the beginning that is already stored [Zheng et al. 2023, Section 3 Efficient KV Cache Reuse with RadixAttention], and processes the longest match first. The authors note that this can lead to starvation [Zheng et al. 2023, Section 3 Efficient KV Cache Reuse with RadixAttention]: a request without a stored beginning may wait very long. A limit on the waiting time prevents this, at the price of some hits.

If stored caches lie in a slower store, the order matters in a second way. A request whose cache is still being loaded should not block the GPU. For a model with 14 billion parameters and questions about long documents, the authors of Strata measured a case in which 74% of the time for prefill was spent waiting for caches [Strata: Hierarchical Context Caching for Long Context Langua, Section 1 Introduction]. One cause was that caches in blocks are transferred in many small pieces, which do not use the full bandwidth of the link. The other was the order of the requests, so their scheduler computes other requests during the loading.

**To remember.** Process requests with the same beginning close together, but limit how long others can be postponed.

### Hit rates

The hit rate is the share of prompt tokens that come from the cache [Zheng et al. 2023, Section 3 Efficient KV Cache Reuse with RadixAttention]. It differs widely between services.

| Traffic                            |                                                                                              Share from the cache | Period                  |
|:-----------------------------------|------------------------------------------------------------------------------------------------------------------:|:------------------------|
| DeepSeek, as described by Huawei   | 56% [Zuo et al. 2025, 3.5. Suitability Analysis for DeepSeek Models, ‘3.5.1. DeepSeek Models and Their Deployme…] | early 2025              |
| Microsoft M365, chat               |                                                       27% [Arya et al. 2026, Section 2.3 Measurement Methodology] | 2026                    |
| Microsoft M365, agent for code     |                                                                                                               50% | 2026                    |
| Microsoft M365, agent for research |                                                                                                               80% | 2026                    |
| GitHub Copilot, mean turn          |                                                                                   93% [Liu et al. 2026l, Table 4] | June and July 2026      |
| Internal pilot at IBM and Red Hat  |              96% [Day 2 with llm-d: Measurements from Production, Day 2 with llm-d: Measurements from Production] | one week, December 2026 |

Share of the input that was found in a cache, as reported by the operators, with different definitions.

The values come from Huawei (Zuo et al. 2025), Microsoft (Arya et al. 2026), a study of Copilot (Liu et al. 2026l), and the operators of the pilot (Day 2 with llm-d: Measurements from Production). The 93% for Copilot are our quotient of two published means.

> **Calculation.** Hit rate of the mean turn: 1.07 million cached tokens ÷ 1.15 million input tokens = 93%

Agents reach high rates because they send the same growing conversation with every call. But the two studies of agents for code give 50% and 93%, so the kind of application alone does not determine the rate. The rows count differently, for example over a session or over a turn, and should not be used as a ranking.

A high rate can hide a large change. What the replica has to compute are the misses. In the pilot at IBM and Red Hat, a replacement of the engines lowered the rate from 95.9% to 90.8% [Day 2 with llm-d: Measurements from Production, The deployment changes while it serves], because each engine took its cache with it. The rate fell by 5 points, and the share of tokens to compute rose from 4.1% to 9.2%, to more than twice the work.

> **Calculation.** What a lower hit rate costs: Hit rate of 95.9%: 4.1% of the prompt tokens are computed; Hit rate of 90.8%: 9.2%; 9.2 ÷ 4.1 = 2.2 times the work

**To remember.** Observe the share of input that is not found. If the hit rate falls from 96% to 91%, the prefill has more than twice as much to compute.

### What destroys a hit

A stored beginning is valid only up to the first token that differs. All tokens after it were computed with knowledge of the earlier ones and have to be computed again. Four causes are frequent:

- **A changing beginning.** A date or a user’s name in the first line makes each prompt different from the start. Variable parts belong at the end.
- **Truncation.** If the oldest messages are removed to fit into the context, everything after them moves, and nothing matches. In the trace of one company, such truncation reduced the hit rate from about 85% to 45% [Liu et al. 2025i, Section 9 Real-World Lessons and Experience]. If the context has to be shortened, one large cut is better than a small one at each message.
- **Another model.** A cache belongs to the weights that produced it. After a change of the model within a session, the hit rate at GitHub Copilot was 6% [Liu et al. 2026l, Section 4.4 Model Switches].
- **A pause that is too long.** For pauses of less than two minutes, the median hit rate at Copilot was at least 95%. Beyond ten minutes it was below 5% [Liu et al. 2026l, Section 4.3 KV Cache Lifecyles]. The authors read this decline as removal after a fixed time.

A fifth cause lies in the service and not in the prompt: the next message can reach another replica, which does not have the cache. Lecture 7.6 treats this problem.

**To remember.** Put what never changes at the beginning of a prompt and what changes at the end. Do not cut the beginning of a conversation at each message.

Pictures in the prompt

The cache of a picture can be reused like that of text, with one precaution. All positions of a picture carry the same placeholder in the list of tokens, so two different pictures of the same size would look equal. vLLM therefore adds a hash of the picture to the hash of each block that contains a part of it [vLLM documentation, prefix caching, Automatic Prefix Caching]. Lecture 3.5 §5 compares this store with one for the output of the image encoder.

Agents that look at a screen after each action fill the cache quickly. A screenshot of 1920 × 1080 pixels has 2,691 tokens in the model of Lecture 3.5 §1. In our example, they would occupy 0.88 GB. If only the last few screenshots are kept in the context, the removal of an old one has the effect of truncation.

**To remember.** The key of a stored picture has to contain the picture itself, and not only its place in the prompt.

Shared text that is not at the beginning

A system that searches documents places several passages into the prompt, in changing order. This is called retrieval-augmented generation. The cache of a passage could be computed once and stored, but only the first passage is a common beginning. The others were computed without knowledge of the text that now precedes them.

CacheBlend uses the stored caches nevertheless and computes a small part of the tokens again to correct them [Yao et al. 2024a, Abstract]. According to the authors, less than 15% is typically enough for answers of the same quality [Yao et al. 2024a, 1. Introduction]. They tested three open models in 2024, with four data sets, two for questions and two for summaries [Yao et al. 2024a, 7.1. Setup]. In contrast to the reuse of a beginning, this is an approximation, and its quality has to be tested for each application.

**To remember.** The reuse of a beginning does not change the result, apart from rounding. The reuse of a passage in another place is an approximation.

Models with a recurrent state

In a hybrid model, some layers summarise the past in a state of fixed size (see Lecture 3.2 §6). A cache of keys and values can be cut at any token, whereas a state is valid only for the position at which it was saved. A stored beginning is therefore usable only where a copy of the state exists.

How often copies are saved is a compromise. In a test by the vLLM project and AMD with Kimi K3, an additional copy after every 7,168 tokens raised the hit rate from 91.4% to 95.6% and the throughput by 33% [vLLM and AMD 2026, KV cache on NVMe, What it took: three lessons], at eight sessions. But copies also occupy space: even without this addition they were more than half of the data written to the disks [vLLM and AMD 2026, KV cache on NVMe, What it took: three lessons].

**To remember.** A state can be reused only at saved positions. More copies mean more hits and more memory.

### The price of cached tokens

A provider that finds a beginning in its cache saves the prefill, and many pass a part of this on. We did not read the providers’ own price lists. According to a study published in December 2026, which states no date for its prices, an input token from the cache cost at five providers between a fifth and a fiftieth of another input token, mostly about a tenth [Reischl and Feurer 2026, Section 3.2 Models, providers and cache regimes]. The discount applies only if the cache is still there, and writing to the cache or longer storage can have a price of its own. How long it is kept is also reported second-hand, and the two papers that we used differ. Lecture 8.6 calculates the cost of a complete session.

Prices and periods of retention at five providers, second-hand and without a date of reading

| Provider and model            | Input, not cached | Input from the cache | Ratio | Use of the cache in the study  |
|:------------------------------|------------------:|---------------------:|------:|:-------------------------------|
| Alibaba Cloud, Qwen3.8-Flash  |              0.15 |                0.016 |   9.4 | position marked in the request |
| Anthropic, Claude Haiku 4.5   |              1.00 |                 0.10 |    10 | position marked in the request |
| Anthropic, Claude Sonnet 5.5  |              2.00 |                 0.20 |    10 | position marked in the request |
| DeepSeek, DeepSeek V4.1 Flash |              0.15 |                0.003 |    50 | automatic                      |
| OpenAI, gpt-6-luna            |              0.10 |                 0.01 |    10 | automatic                      |
| Z.ai, GLM-5.3-Flash           |              0.15 |                 0.03 |     5 | automatic                      |

US dollars for a million tokens, as printed in a study of December 2026. The study gives no date for the prices.

All six rows come from one study that compared agents (Reischl and Feurer 2026). For none of the providers did we read its own page, so every price has to be verified before it is used. Charges for writing to the cache are not contained in the table.

How long a cache is kept is also part of the offer. Two papers of 2026 state periods, the study of GitHub Copilot (Liu et al. 2026l) and the survey that is used below for the scope of sharing (Pennas et al. 2026). Of the providers in the table, both contain Anthropic and OpenAI, and for these the periods differ. For OpenAI, the survey cites a document of 2024 and the study one of 2026. For Amazon Bedrock, which has no price in the table above, both give 5 minutes [Pennas et al. 2026, Table 3].

| Provider      | Study of GitHub Copilot                                                                                                                                                   | Survey on sharing                              |
|:--------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------|
| Alibaba Cloud | 5 minutes, guaranteed [Liu et al. 2026l, Appendix B Keep-Alive Evaluation Details]                                                                                        | not contained                                  |
| Anthropic     | 5 minutes by default, or 1 hour at a higher price for writing [Liu et al. 2026l, Appendix B Keep-Alive Evaluation Details]                                                | the session only [Pennas et al. 2026, Table 3] |
| DeepSeek      | not contained                                                                                                                                                             | not contained                                  |
| OpenAI        | 30 minutes, guaranteed [Liu et al. 2026l, Appendix B Keep-Alive Evaluation Details], up to 24 hours possible [Liu et al. 2026l, Appendix B Keep-Alive Evaluation Details] | 5 to 60 minutes [Pennas et al. 2026, Table 3]  |
| Z.ai          | not contained                                                                                                                                                             | not contained                                  |

Periods for which a cache is kept, as given in two papers. We did not read the pages of any of the five providers.

DeepSeek describes periods of days for its own service (§4), which are not a commitment to customers.

The tables do not rank the offers. The models differ in quality and in their basic price, and a ratio says nothing about how often the cache is found.

**To remember.** Compare providers by the cost of your own traffic. It depends on the hit rate, on the pauses between requests, and on charges for writing, and not only on the price of a cached token.

**To remember.** The discount for cached input depends on the provider, the date, and the pause since the last request. Check the conditions before you calculate with it.

### Who may share a cache

A request whose beginning is stored receives its first token sooner. This difference can be observed from outside. If customers share a cache, the time of an answer can reveal that somebody else has recently sent the same text, for instance a confidential instruction or a part of a contract (see Lecture 7.1 §6).

The defence is a decision about scope: which requests may use the same stored blocks. Three levels can be distinguished. Sharing within one conversation carries no risk between customers and preserves the reuse of its own growing beginning, which is large for agents. Sharing within one organisation adds its common instructions and documents. Its members then have to be trusted with the knowledge that a text was used. Sharing among all customers mainly adds texts that everybody uses, such as the general instructions of the service, and carries the risk just described. According to a survey of 2026, the five commercial services that it examined share caches only within an organisation or a smaller unit (Pennas et al. 2026).

Technically, the scope can be made a part of the key. In vLLM, a request can carry a secret value that is included in the hash of the first block, so that only requests with the same value find it [vLLM documentation, prefix caching, Automatic Prefix Caching]. The operator has to activate this, because vLLM does not separate users by default [Pennas et al. 2026, Table 3]. The service itself should assign this value, and the same scope has to apply to copies in slower stores. DeepSeek, for example, reuses a stored cache only if the weights and the group of users [deepseek-ai/DeepInfer: doc/inference_deployment_qa.md, Block KV cache] agree.

Scope of sharing at commercial providers, and the cost of separation

A survey in a paper of 2026 gives the scope at five providers and in vLLM (Pennas et al. 2026). The entries were not compared with the providers’ own documents.

| Service        | Requests that can share a cache                                |
|:---------------|:---------------------------------------------------------------|
| Amazon Bedrock | the same account or organisation [Pennas et al. 2026, Table 3] |
| Anthropic      | the same workspace [Pennas et al. 2026, Table 3]               |
| Azure OpenAI   | the same subscription [Pennas et al. 2026, Table 3]            |
| Google Vertex  | the same project [Pennas et al. 2026, Table 3]                 |
| OpenAI         | the same organisation [Pennas et al. 2026, Table 3]            |

Separation costs reuse. The authors propose to separate only beginnings whose use by several customers looks suspicious. They report up to 70% more reuse and up to 30% lower latency than with full separation of users [Pennas et al. 2026, Abstract]. These are the best cases of the developers. The method also has to recognise a suspicious use, whereas full separation does not depend on such a judgement.

**To remember.** Full separation is simple and costs some reuse. Finer rules regain a part of it and need their own review of security.

**To remember.** Decide who may share a cache before you activate reuse. Separate customers by default, and let an organisation share only what its members may know of each other.

## 4. Slower stores

**In short.** Services keep caches outside the GPUs, in the memory of the hosts or on disks. A store keeps a cache for its capacity divided by the rate at which new data are written. Disks offer much more capacity for the same money and are slower, which matters little when a request waits in a queue anyway. A slow store is suitable for loading a cache once, at the start of a turn. Reading it at every step is too slow with ordinary attention.

§2 found that copying is the cheapest option as long as the store has space. Published services show how such stores are used.

### One service in detail

DeepSeek has described how it stores the caches of its model V4.1-Flash. The cache of this model has two parts. The first grows with the conversation, by 890 bytes for each token. The second contains the last tokens in each layer and has a fixed size. They are useful for different periods, so they are placed in different stores.

| Part of the cache                          | Store                                                                                                                | Kept for                                                                                                 | If it is missing                                                                                                                               |
|:-------------------------------------------|:---------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------|
| All conversations, growing part            | disks of a separate storage cluster [deepseek-ai/DeepInfer: doc/inference_deployment_qa.md, Block KV cache]          | days                                                                                                     | the missing tokens are computed again                                                                                                          |
| Conversations that are active, last tokens | memory of the hosts [DeepSeek-AI et al. 2026b, Section 3.2 Inference System, ‘3.2.1 Persistent KV Cache Management’] | minutes [DeepSeek-AI et al. 2026b, Section 3.2 Inference System, ‘3.2.1 Persistent KV Cache Management’] | the last 128 tokens are computed again, approximately [deepseek-ai/DeepInfer: doc/inference_deployment_qa.md, KV cache hits and recomputation] |
| Running requests                           | memory of the GPUs                                                                                                   | the request                                                                                              |                                                                                                                                                |

The growing part is kept for three days in the case of agents and seven days for chat [deepseek-ai/DeepInfer: doc/inference_deployment_qa.md, Block KV cache]. DeepSeek chose these periods from the intervals after which its users returned, and states that they capture almost all entries that can be reused [deepseek-ai/DeepInfer: doc/inference_deployment_qa.md, Block KV cache]. Three days also span a weekend. The store has about 14.4 TB for each GPU [deepseek-ai/DeepInfer: doc/inference_deployment_qa.md, Cluster & storage], 180 times the 80 GB of an H100.

A separate storage cluster has a further advantage. Every machine can read every stored beginning [deepseek-ai/DeepInfer: doc/inference_deployment_qa.md, Block KV cache], so the next message does not have to return to the same replica, and the growing part of a cache survives the failure of a machine that computes.

These choices fit the rule of §2. The cache of this model is small and contains many operations in each byte, so it is worth keeping for a long time and is loaded quickly. DeepSeek-V3 has 79 times as many bytes for each token, and our example 368 times. Such models would need a store that is larger in the same proportion. All statements are those of the operator.

**To remember.** Place each part of a cache by the period for which it remains useful. A store that all machines can read also survives the failure of a single one.

### Host memory or disks

How large must a store be? It receives new caches continuously, and when it is full, the oldest are removed. The time that a cache survives is therefore the capacity divided by the rate of writing.

The vLLM project and AMD measured both quantities in November 2026, for Kimi K3 on 16 GPUs with recorded sessions of an agent for code. At the highest load, the store received 3.5 TB an hour [vLLM and AMD 2026, KV cache on NVMe, What it costs: DRAM per TB held, NVMe per TB written]. A store of 1.8 TB thus kept a cache for about 31 minutes (vLLM and AMD 2026, KV cache on NVMe). This is enough for a tool and for most users who read an answer. A larger store finds more, but in one analysis the gain decreased. For a sample from the service Kimi, a capacity 50 times as large raised the hit rate from 34% to 55%, and still more capacity brought little [Qin et al. 2024, Section 4.2 Statistical Features]. The authors warn that this does not show that larger stores are unnecessary [Qin et al. 2024, Section 4.2 Statistical Features], because the sample contains only a part of the traffic.

> **Calculation.** How long a store keeps a cache: 1.8 TB ÷ 3.5 TB an hour = 31 minutes

The vLLM project and AMD also compared a store of 1.8 TB in the memory of the hosts with one of equal size on disks. On these sessions, the throughput differed by less than 1% [vLLM and AMD 2026, KV cache on NVMe, At the same size, NVMe matched DRAM]. This holds for the settings that the authors chose in the end. With the default size of the files on disk, the variant with disks had been 13% behind [vLLM and AMD 2026, KV cache on NVMe, What it took: three lessons]. Two reasons explain why the slower medium did not matter. The hit rate depends on the capacity and on what is removed, not on the medium [vLLM and AMD 2026, KV cache on NVMe, Why NVMe keeps up]. And under load, a cache was loaded while its request waited for the prefill anyway.

Without a queue, the difference is visible. In a test with single requests, another model, and a beginning of 128K tokens, the first token came after 0.45 s from the host, 0.84 s from disks, and 7.7 s when everything was computed again [vLLM and AMD 2026, KV cache on NVMe, Why NVMe keeps up]. Both stores were far better than none.

The comparison has a limit that its authors state. The memory of the GPUs held most of the reused tokens, so the store supplied only 1% to 16% of the input [vLLM and AMD 2026, KV cache on NVMe, At the same size, NVMe matched DRAM]. A load in which the store supplies most of the input was not compared [vLLM and AMD 2026, KV cache on NVMe, Limits]. Kimi K3 also has a small cache, about 14 KB for each token [vLLM and AMD 2026, KV cache on NVMe, Limits] in 8 bits, without the saved recurrent states. In our example, with 23 times as many bytes in 16 bits, loading from disks takes 0.75 s at the rates of the background table, not much less than the lower bound of 1.16 s for computing again. It still leaves the arithmetic of the GPUs to others.

> **Calculation.** Loading the conversation from disks: Four GPUs with 3.6 GB/s each: 14.4 GB/s; 10.7 GB ÷ 14.4 GB/s = 0.75 s, compared with 1.16 s for computing it again

The decision therefore depends on the period for which caches should survive. The memory of the host is suitable for minutes, disks for hours and days.

**To remember.** Divide the capacity of a store by its rate of writing. The result has to be longer than the pauses after which conversations continue.

Prices of the two stores, November 2026

Memory is paid for by capacity. Disks wear out, so they are paid for by capacity or by the data written, whichever is more. The authors of the test used list prices of 13 November 2026, about \$42 for each GB of host memory and \$666 for each TB of disks [vLLM and AMD 2026, KV cache on NVMe, What it costs: DRAM per TB held, NVMe per TB written]. For their rate of writing over five years, they calculated:

- \$76,000 for 1.8 TB in host memory, which keeps a cache for 31 minutes [vLLM and AMD 2026, KV cache on NVMe, What it costs: DRAM per TB held, NVMe per TB written]
- \$59,000 for disks that keep a cache for a day [vLLM and AMD 2026, KV cache on NVMe, What it costs: DRAM per TB held, NVMe per TB written]

Below about 24 minutes, host memory was the cheaper store [vLLM and AMD 2026, KV cache on NVMe, What it costs: DRAM per TB held, NVMe per TB written]. This is a calculation for one load. It omits power, space, and the servers that hold the disks [vLLM and AMD 2026, KV cache on NVMe, What it costs: DRAM per TB held, NVMe per TB written], and a store that keeps a day was not tested. Host memory can hold weights as well as caches, and Lecture 7.3 §7 uses the same price for the weights of a large model.

**To remember.** Choose disks by the data that they have to accept, and not only by capacity. A small number of disks under a high rate of writing is worn out within months.

### Loading once or at every step

Up to now, a slow store held caches of conversations that paused. Could it also hold those of running requests, so that more of them fit into the replica?

A decode step reads the complete cache of each running request. From the memory of the GPUs, this takes 0.80 ms for our conversation. From the host it takes 42 ms, longer than the complete step of a full replica.

> **Calculation.** Reading the cache at every step: From GPU memory: 10.7 GB ÷ 13.4 TB/s = 0.80 ms; From the host: 10.7 GB ÷ 256 GB/s = 42 ms; 3.35 TB/s ÷ 64 GB/s = 52 times as long

Loading once at the start of a turn costs 42 ms for the whole answer, whereas reading from the host would cost 42 ms for every token. With ordinary attention, the cache of a running request therefore has to be in the memory of the GPU.

The situation is different if the model reads only a part of the cache at each step, as in the sparse designs of Lecture 3.2 §3. The selected entries are moved to the GPU, and the others remain on the host. In a system called ECHO, eight GPUs performed the decode of DeepSeek-V3.2 in this way, with weights in 4 bits. With all requests sent at once and answers of 256 tokens, the authors measured up to 2.15 times the throughput of SGLang [ECHO: Efficient KV Cache Offloading with Lossless Prefetchin, Section 6.2 Token Generation Throughput], because more requests were running together. Without the limit on the length of the answers, the difference on single tasks lay between a gain of 27% and a loss of 2% [ECHO: Efficient KV Cache Offloading with Lossless Prefetchin, Section 6.2 Token Generation Throughput]. In a separate test with short texts, the time between tokens increased by 3% to 28% [ECHO: Efficient KV Cache Offloading with Lossless Prefetchin, Section 6.3 Inference Latency], most at a light load.

**To remember.** Load a cache from a slow store once, before the first step of an answer. Reading it at every step is practical only for models that read a small part.

#### Decode with the cache on disks (research level)

MiniMax and two universities went one store further and kept the caches of running requests on disks. Their system, MFlashKV, serves MiniMax-M4, a model with sparse attention (MFlashKV (Xu et al. 2026)). A disk is too slow for the usual order, in which a layer first selects its entries and then waits for them. The model was therefore trained further, so that each selection is made two layers earlier [MFlashKV (Xu et al. 2026), 1. Introduction] and the reading overlaps with computation (see Lecture 3.2 §3).

In a replay of recorded coding sessions, a system with all caches in the memory of the GPUs reached at most 38.8 thousand tokens a second [MFlashKV (Xu et al. 2026), 8.2. End-to-End Serving Performance] at a median of at most 25 ms for each token. With the caches on disks it was 53.8 thousand [MFlashKV (Xu et al. 2026), 8.2. End-to-End Serving Performance], because more sessions could run. A variant with the caches in host memory reached 42.9 thousand. As long as the caches still fitted into the GPUs, the disks reached 99.3% of the throughput [MFlashKV (Xu et al. 2026), 8.2. End-to-End Serving Performance] and brought no gain.

The additional training is essential, both for the early selection and for a more compact index by which the entries are chosen. When both were switched on without training, the score in a search for several keys in 32K tokens fell from 81.8% to 32.8% [MFlashKV (Xu et al. 2026), 8.4. Model Quality and Adaptation]. The earlier selection alone lowered it to 70.2% [MFlashKV (Xu et al. 2026), 8.4. Model Quality and Adaptation], the value in Lecture 3.2 §3, and the compact index alone to 53.2% [MFlashKV (Xu et al. 2026), 8.4. Model Quality and Adaptation]. This was an early checkpoint. For a later one, after training, the average on another test, RULER at 512K tokens, was 78.2, compared with 78.5 before the compact index was introduced [MFlashKV (Xu et al. 2026), 8.4. Model Quality and Adaptation]. The authors developed both the system and the model, and we know no independent test.

## 5. Fewer bits for each number

**In short.** If the cache is stored in 8 bits, twice as many conversations fit. In most published tests, this cost little accuracy, once a kernel had been corrected. Four bits are available in some engines, with small losses on average and larger ones in single tasks. Methods with two bits lost much on tests of retrieval in long texts. Almost all of these results come from the developers of the methods or of the engines, so a test on one’s own tasks is necessary.

The measures described so far leave the cache as it is. The remaining two change it, and with it possibly the answers. The first stores each key and value with fewer bits. Lecture 3.4 explains the formats, and how a scale is shared by a group of numbers. Here the question is what a service gains and what it risks.

### The gain

In FP8, the cache of our conversation has 5.4 GB. The replica holds 33 such conversations instead of 16. A step takes about as long as before, 23.7 ms, because the memory is full again.

> **Calculation.** The example with an 8-bit cache: One conversation: 5.37 GB, and 180 ÷ 5.37 = 33 conversations; Step: (140 + 33 × 5.37) GB ÷ 13.4 TB/s = 23.7 ms; Break-even pause: 2 × 19.4 = 39 s

The engine thus serves twice as many users at the same speed for each. If the number of users stayed the same, each step would be shorter instead, since less has to be read. All other quantities of this lecture improve as well: copies are twice as fast, a store holds twice as many conversations, and the break-even pause doubles.

With four bits, the gain is a little less than a factor of four over 16 bits. The NVFP4 format needs one scale of 8 bits for each group of 16 numbers, 0.5625 bytes for each number in total [Accelerating Long-Context and Agentic Inference with NVFP4 K, NVFP4 KV Decode Attention Kernel Implementation].

> **Calculation.** Bytes for a 4-bit cache: 16 values: 8 bytes, and 1 byte for their scale; 9 ÷ 16 = 0.56 bytes for each value, and 2 ÷ 0.5625 = 3.6 times less than 16 bits

The kernel must use the format well. In a test by the vLLM project with Llama 3.1 8B on one H100, the time that each cached token adds to a step fell to 54% [The State of FP8 KV-Cache and Attention Quantization in vLLM, Single Request Benchmarking] with FP8, close to the ideal half. With TurboQuant, which stores values in 3 or 4 bits and keys in 3, 4, or 8, every variant had a lower throughput than 16 bits [A First Comprehensive Study of TurboQuant: Accuracy and Perf, Throughput], because the kernel first converts the cache back to 16 bits. The advantage appeared when memory was short. In a burst of requests to a 70B model on four H100s, the slowest first tokens came after less than 3.5 s [A First Comprehensive Study of TurboQuant: Accuracy and Perf, Serving Speed] and not after about 17 s, because fewer requests had to wait. FP8 was better in both respects. A smaller cache is not automatically a faster one.

**To remember.** Half the bits allow twice as many conversations in the same memory. Whether the steps also become faster depends on the kernel.

### Tests of accuracy

The weights of a model are converted once and can be tested before release. The cache is produced while the service runs, from texts that nobody has tested. Small errors in the keys can shift the attention to another token, and the risk grows with the number of tokens among which attention has to choose. A test on short texts therefore says little about long ones.

| Cache                   | Model and test                                        | Length                                          | Result                                                                                                                                                                                                                             |
|:------------------------|:------------------------------------------------------|:------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| FP8                     | Llama 3.3 70B, repeated retrieval                     | up to 128K                                      | 97% to 98% of the score with 16 bits [The State of FP8 KV-Cache and Attention Quantization in vLLM, Long-Context Evaluations]                                                                                                      |
| FP8                     | Qwen3-30B-A3B-Thinking, reasoning                     | long answers, up to tens of thousands of tokens | at most 1 to 2 points lower [The State of FP8 KV-Cache and Attention Quantization in vLLM, Reasoning Evaluations]                                                                                                                  |
| TurboQuant, 4 bits      | Qwen3-30B-A3B-Instruct, repeated retrieval            | up to 256K                                      | 42.3% [A First Comprehensive Study of TurboQuant: Accuracy and Perf, Long-context Retrieval], against 45.8% with 16 bits and 43.1% with FP8 [A First Comprehensive Study of TurboQuant: Accuracy and Perf, Long-context Retrieval] |
| TurboQuant, 3 bits      | the same                                              | up to 256K                                      | 31.2%                                                                                                                                                                                                                              |
| NVFP4                   | Qwen3.8-27B, repairs of software (SWE-bench Verified) | sessions of an agent                            | 381 of 500 tasks solved, against 389 with FP8 [Accelerating Long-Context and Agentic Inference with NVFP4 K, Accuracy]                                                                                                             |
| NVFP4, attention layers | Nemotron 3.5, median of 35 tests                      | mixed                                           | 99.36% of the reference, against 99.52% with FP8 [NVIDIA et al. 2026c, Section 4.5 KV Cache Quantization Evaluations, ‘Evaluation details’]                                                                                        |

Tests published in 2026. In each case, the developers tested their own engine or model.

The rows come from the vLLM project (The State of FP8 KV-Cache and Attention Quantization in vLLM) (A First Comprehensive Study of TurboQuant: Accuracy and Perf), the SGLang project (Accelerating Long-Context and Agentic Inference with NVFP4 K), and NVIDIA (NVIDIA et al. 2026c). In the last row, the weights are in NVFP4 as well, the model was adapted to a cache in NVFP4 by further training [NVIDIA et al. 2026c, Section 4.5 KV Cache Quantization Evaluations, ‘Evaluation details’], and the reference has weights in 16 bits but a cache in FP8. The row therefore shows neither the loss against a cache in 16 bits nor the loss of a model without this preparation. In the rows on repeated retrieval, the text contains many similar passages, and the model has to return a particular one.

They use different models and tests, so they do not rank the formats. Three observations are possible. With 8 bits, the published losses are small. With 4 bits, the averages remain close to those of 8 bits, but a difference of eight tasks in 500 may be chance or a real loss, and a single comparison does not decide it. With a larger model, the same authors found very small differences [Accelerating Long-Context and Agentic Inference with NVFP4 K, Accuracy] on three other tests, and they do not derive a general rule from two models. With 3 bits, the retrieval in long texts became clearly worse.

**The kernel can be at fault.** In the first version of FP8 in vLLM, the share of facts found in a text of 128K tokens fell from 91% to 13% [The State of FP8 KV-Cache and Attention Quantization in vLLM, The Problems We Found]. The reason was not the format but imprecise addition in the matrix units [The State of FP8 KV-Cache and Attention Quantization in vLLM, The Problems We Found] of the GPU, which Lecture 3.4 §2 explains. With shorter partial sums, the share returned to 89% [The State of FP8 KV-Cache and Attention Quantization in vLLM, Kernel and vLLM Improvements]. A short test would not have found the fault.

**Parts of a model differ.** Layers with a short window seem to be more sensitive than those that read the whole text. DeepSeek stores the main cache of V4.1-Flash in 4 bits but keeps the windows in FP8, because of their sensitivity [DeepSeek-AI et al. 2026b, Section 2.4 Efficient Architectural Extensions, ‘2.4.4 FP4 Main KV Cache’]. Microsoft measured another quantity, the deviation between the probabilities of the serving and the training program in reinforcement learning. With 8 bits it was substantially larger if the windows were included, so the team keeps the windows of its model in 16 bits [RL infrastructure at Microsoft AI, ¶173].

**A model can be prepared for few bits.** DeepSeek did not convert the cache of a finished model. It introduced the 4-bit format during post-training [DeepSeek-AI et al. 2026b, Section 2.4 Efficient Architectural Extensions, ‘2.4.4 FP4 Main KV Cache’], so that the weights could adapt to the coarse numbers. The result does not show how models without such preparation tolerate the format.

**To remember.** Test a smaller format at the longest context of the service and on its own tasks. An average over short tests can hide the loss of single facts.

Why keys and values are grouped differently

With few bits, all numbers in a group share one scale, and the largest number determines how coarse the steps are. It is therefore important which numbers form a group. The table of cached keys has a row for each token and a column for each component of the vector, called a *channel*.

The authors of KIVI looked at both tables. In the keys, a few fixed channels contain very large numbers [Liu et al. 2024a, Section 1 Introduction]. If a group contains neighbouring channels of one token, every token has groups with such a large number, and their steps become coarse for the other channels. If a group contains one channel over several tokens, the large numbers stay among themselves. The values have no such channels, and here grouping by token gave smaller errors. The rule is therefore keys by channel, values by token [Liu et al. 2024a, Abstract].

The effect was large with two bits. In a test with questions in a dialogue, Llama 2 13B reached 66.4 points with 16 bits [Liu et al. 2024a, Table 1], 52.9 with both tables grouped by token [Liu et al. 2024a, Table 1], and 63.5 with the rule [Liu et al. 2024a, Table 1].

A group of one channel can be closed only when several tokens have arrived. KIVI therefore keeps up to 128 recent tokens in full precision [Liu et al. 2024a, Section 4.1 Settings, ‘Models’]. This also helped in difficult calculations [Liu et al. 2024a, Section 3.3 KIVI : Algorithm and System Support, ‘Analysis’].

**To remember.** Numbers that share a scale should have a similar size. In keys, these are the numbers of one channel, in values those of one token.

#### Two and three bits in long texts (research level)

KVQuant, a method of 2024, extends the rule for keys in three ways. It stores them before the rotation that encodes their positions, because the large channels are less consistent after it [Hooper et al. 2024, Section 1 Introduction]. It places the levels unevenly [Hooper et al. 2024, Abstract], closer together where many numbers lie and where errors affect the result most, as determined in advance on sample data. And it stores about 1% of the numbers, the extreme ones, separately in 16 bits (Hooper et al. 2024).

Its authors compared both methods on a model of 7 billion parameters at 32K tokens. The test RULER contains several artificial tasks, such as finding several facts or following a variable. The average was 56.4 with 16 bits [Hooper et al. 2024, Table 4] and 53.7 for KVQuant with 3.33 bits [Hooper et al. 2024, Table 4], scales and separate numbers included. KIVI with 3.05 bits reached 39.8 [Hooper et al. 2024, Table 4], and KVQuant with 2.33 bits 36.5 [Hooper et al. 2024, Table 4].

An easier test on this model showed nothing of the loss. The last configuration found a hidden password in a text of 32K tokens every time [Hooper et al. 2024, Table 2]. In the prediction of ordinary text (perplexity), the same method was less than 0.5 worse than 16 bits [Hooper et al. 2024, Section 4.1 Main Evaluation] on other LLaMA models. On a model with 70 billion parameters, however, the same 2-bit method found the password in only 74% of the cases [Hooper et al. 2024, Table 2] at this length, compared with 100% in 16 bits. We conclude that neither the password on a small model nor the perplexity is sufficient to accept a compressed cache. The comparison was made by the authors of one of the methods, with models of 2023. We know no such test with two bits on a large current model at 128K tokens.

**To remember.** Finding one fact in a long text is an easy test. Methods that pass it can still lose a third of the score in tasks with several facts.

## 6. Dropping tokens

**In short.** Attention concentrates on a small part of the earlier tokens, so many methods remove the keys and values of the others. The methods differ in how they recognise the tokens that matter. All of them decide before the next question is known, and a dropped token cannot be recovered. In an engine with blocks, memory becomes free only when a whole block is empty. If nine of ten tokens are dropped at random positions, fewer than a fifth of blocks with 16 tokens become free.

The last way to a smaller cache is to store fewer tokens. If a model hardly attends to most of the 32,768 tokens of our conversation, their keys and values could be removed. This is often called *eviction* in papers, a word that also means the removal of a whole cache (§3). We speak of dropping tokens. The saving can be larger than with fewer bits.

### Which tokens to keep

**A window and the first tokens.** The simplest rule keeps the most recent tokens. For models that were trained without a window, the quality collapses when the first tokens of the text are removed [Xiao et al. 2023, Figure 3], because attention places much weight on them regardless of their meaning (see Lecture 3.2 §3). StreamingLLM therefore keeps the first four tokens and a window [Xiao et al. 2023, Section 3.2 Rolling KV Cache with Attention Sinks]. The model then continues to write fluent text over millions of tokens, but it has not kept the middle. The authors say that the method is not suitable for tasks that need a long memory, such as questions about long documents [Xiao et al. 2023, Appendix A Discussions]. They consider it suitable where the recent context is sufficient, as in daily conversations [Xiao et al. 2023, Appendix A Discussions].

**Scores from attention.** Other methods keep the tokens that received much attention. H2O adds up the attention that each token has received so far [Zhang et al. 2023b, Section 1 Introduction]. SnapKV decides at the end of the prompt and keeps what its last tokens attend to [Li et al. 2024c, Abstract]. The last tokens usually contain the question, so this choice is well suited to one question about one document.

**Some heads only.** DuoAttention removes no token completely. Its authors found that only a part of the attention heads looks far back [Xiao et al. 2024, Abstract]. These heads keep everything, and the others keep the first tokens and a window (Xiao et al. 2024).

Reported savings are high, for example 88% of the cache on the test LongBench with full performance [Cai et al. 2024b, Abstract] for the method PyramidKV. They hold for the tested models of 2023 and 2024, for the lengths of the tests, and usually for one question after each text.

**To remember.** Methods for dropping tokens guess the importance of a token from the attention that it has received so far. The guess is best for one known question.

### The next question

The user has asked about the second chapter of an attached report, and the engine has kept only the tokens that were important for the answer. The next question concerns the fifth chapter. Its tokens received little attention before and are gone. The model does not report an error. It answers from what is left.

The authors of Quest measured a related effect within single texts. They observed that the importance of a token depends strongly on the query of attention [Tang et al. 2024, Abstract], which changes with every token that the model processes, and that methods with scores from the past lose tokens that become important later [Tang et al. 2024, Section 3.3 Critical Tokens Depend on the Query]. We know no measurement over many turns of a conversation in the studies that we read. That dropping harms later turns is therefore an inference from this result.

Quest itself keeps all tokens and reads only the blocks that appear important for the current step [Tang et al. 2024, Abstract]. This makes steps shorter but saves no memory.

A dropped token has a second disadvantage. A cache from which one request has removed tokens is no longer the cache of the text. Other requests with the same beginning cannot use it without inheriting the loss, so dropping competes with the reuse of §3.

**To remember.** The next question decides which tokens matter, and it is not yet known. Drop tokens only in tasks with one question, or where the original text can be read again.

### Blocks that stay occupied

Even a perfect choice of tokens does not guarantee that memory becomes free. The engine allocates and releases blocks, and a block can be released only when it is completely empty [NVIDIA Efficient AI lab, KV cache compression blog, 2. The Existing Methods — and Two Infrastructure Problems].

Our conversation occupies 2,048 blocks of 16 tokens. We drop 90% of its tokens, at random positions. A block becomes empty only if all of its 16 tokens are among the dropped ones. The probability is 0.9 multiplied by itself 16 times, or 18.5%. So 379 blocks become free, and 1,669 stay occupied, most of them by one or two tokens.

> **Calculation.** Blocks that become free: Every token of a block must be dropped: 0.9 to the power of 16 = 0.185; 18.5% of 2,048 blocks are about 379; Blocks of 64 tokens: 0.9 to the power of 64 = 0.1%

The random positions are an assumption. Real methods keep tokens in groups, which leaves more blocks empty, and many choose different tokens in each head, which leaves fewer.

**Figure 3.** The 2,048 blocks of the example conversation after 90% of its tokens were dropped. The first colour marks blocks that still contain at least one token, the second free ones. Dropping 90% of the tokens frees only 18.5% of the memory. *Try:* drop the tokens in runs of 16, and then set the block to 64 tokens. *Simplified:* positions are random, runs begin at the start of a block, and the first and the most recent tokens are not protected. The numbers are expected values, and the picture shows one random example.

There are two remedies. Tokens can be dropped in runs that fill whole blocks, and in our model this frees the full 90%. Or the remaining tokens are moved together from time to time, which is called *compaction*. It costs copies. If the gaps are filled with the newest tokens, fewer data are moved than if the order is kept, but the engine has to track the new order [NVIDIA Efficient AI lab, KV cache compression blog, Solution to Problem 2: Forward-Packing Compaction]. NVIDIA’s group proposes such a method and repeats it about every 128 tokens [NVIDIA Efficient AI lab, KV cache compression blog, Solution to Problem 2: Forward-Packing Compaction].

The same group points out that a published saving of 90% had been measured with contiguous arrays outside a serving engine [NVIDIA Efficient AI lab, KV cache compression blog, 2. The Existing Methods — and Two Infrastructure Problems; NVIDIA Efficient AI lab, KV cache compression blog, 2. The Existing Methods — and Two Infrastructure Problems]. The measurements of SnapKV, DuoAttention, and H2O that we read were not made in an engine with blocks either. The group has an interest in this argument, since it proposes a remedy. The rule about blocks can be verified without its data.

**To remember.** Memory is released in blocks. Ask of every method that drops tokens how many blocks became free in a serving engine.

Positions after tokens were dropped

Models with rotary positions rotate each key by an angle that depends on its position, and attention sees the difference between two angles. If the tokens in the middle are removed, the engine can treat the remaining ones in two ways. They can keep their original positions, so that a gap remains. Or they are numbered anew.

StreamingLLM numbers them anew, because the text is much longer than any that the model has seen in training. A window of eight tokens always has the positions 0 to 7 [Xiao et al. 2023, Section 3.2 Rolling KV Cache with Attention Sinks], however far the text has advanced. For this purpose, the method stores the keys before the rotation and rotates them at each step [Xiao et al. 2023, Section 3.2 Rolling KV Cache with Attention Sinks]. An engine that stores rotated keys cannot do this without an additional rotation.

For the same reason, a cache cannot simply be moved to another place in a prompt, even if the text is the same (§3).

**To remember.** A rotated key belongs to one position. An engine that wants to move tokens has to store the keys before rotation or rotate them again.

## 7. A plan for one service

**In short.** Begin with the size of a conversation and the length of its pauses. Then use the measures that leave the answers unchanged: reuse, limited retention, and a slower store. Store the cache in fewer bits after a test on your own tasks. Drop tokens only if the task allows it.

The measures of the previous sections can be combined, but it is sensible to introduce them in an order. This order is our own recommendation. It follows from one consideration: reuse, moving, and computing again return the same cache apart from rounding, whereas fewer bits and fewer tokens change what the model reads. The second group needs tests of quality, and the first does not.

| Step | Measure                                      | Changes the answers? | Check before the decision                                           |
|-----:|:---------------------------------------------|:---------------------|:--------------------------------------------------------------------|
|    1 | Choose a model with few bytes for each token | It is another model  | quality on your tasks, and bytes for each token                     |
|    2 | Reuse common beginnings                      | No                   | hit rate, and who may share                                         |
|    3 | Keep during short pauses, with a limit       | No                   | distribution of the pauses, load of the replica                     |
|    4 | Copy to host memory or disks                 | No                   | capacity ÷ rate of writing, measured bandwidth and load of the link |
|    5 | Store in 8 bits, perhaps in 4                | Slightly             | long inputs, own tasks, version of the kernel                       |
|    6 | Drop tokens                                  | Yes                  | later questions, and blocks that become free                        |

**The example replica.** Assume that its users are programmers with agents and that conversations reach 32,768 tokens. The model is given. Reuse is active for each customer separately. Caches stay on the GPU while a tool runs, up to a limit. After each answer to the user, and when a tool exceeds the limit, the cache is copied to the host. Its memory of 1 TB, an assumption, holds 93 conversations. If more users return after long pauses, disks are added. The cache is then stored in 8 bits, after a test with long sessions, and the capacities double: 33 conversations on the GPUs, 186 on the host. Tokens are not dropped, since programmers ask about earlier parts of their code.

Two parts of this plan follow from §2: caches stay during a typical tool call, which spares the link, and they are copied while the conversation waits for the user, if the link and the host have capacity. The limit for slow tools is less certain. About 20 seconds are a reasonable first value, which measurements may change to one or two seconds or some minutes. If the link reaches only a part of its peak rate, copying at short pauses should be avoided, because it can occupy much of the link. The first weeks of operation supply the pauses, the speed of the prefill, and the load of the link with which the limit is adjusted.

The order can change. A service that summarises single documents has no later turns. Reuse then brings little, and dropping tokens after the prompt carries less risk.

**To remember.** First use the measures that return the same cache. Then test the ones that change it, with the longest inputs that the service allows.

## 8. Summary

**In short.** The memory of the GPUs is too small for all conversations that will continue. The engine keeps caches during short pauses, moves them during long ones, and shares common beginnings. Fewer bits and fewer tokens save more memory but have to be tested, because they can change the answers.

- **Size.** One conversation of 32,768 tokens occupies 10.7 GB in the example, and 16 of them fill the replica. The design of the model decides the bytes for each token.
- **Pauses.** In the example, keeping costs less than computing again at the median pause of a tool, and copying to the host costs least at the pauses of users, if the link and the store have capacity. A simple estimate makes keeping and computing again equal after about 19 seconds. Idle arithmetic can shorten this to one or two seconds, and a slow prefill can extend it to three minutes and more.
- **Reuse.** Requests with the same beginning share its cache up to the first token that differs. Watch the misses, keep the beginning of prompts constant, and decide who may share.
- **Stores.** A store keeps a cache for its capacity divided by its rate of writing. Slow stores are suitable for loading once, not for reading at every step.
- **Fewer bits.** Eight bits double the number of conversations, with small losses in the published tests. With four bits and fewer, losses in single tasks become visible, above all in long texts.
- **Fewer tokens.** The choice is made before the next question is known. Dropped tokens release memory only when whole blocks are empty.

## 9. Open questions

- **Few bits on large models.** We know no test of 2-bit caches on a current large model at 128K tokens.
- **Dropped tokens over many turns.** How much quality a conversation or an agent loses when later questions need tokens that were dropped earlier has not been measured in the studies that we read.
- **The best time to keep a cache.** Pauses are now measured, and Continuum proposes a limit that depends on the cost of loading and on the queue. How such a limit should follow the load of a replica from minute to minute is open.
- **Stores for models with large caches.** The published examples with disks, one service and one experiment, use models with small caches. Whether the same arrangement suits a model with 20 or 300 times as many bytes for each token is not known.

## 10. Check yourself

Use Llama 3.1 405B with weights in one byte for each parameter, 405 GB, and a cache of 516,096 bytes for each token. A token of the prompt needs 810 GFLOP. The replica has eight H100s with 640 GB in total, 989 TFLOP/s each, and a link of 64 GB/s for each GPU to the host.

**Explain**

1.  Why does the simple estimate of the break-even pause not contain the length of the conversation? When does this no longer hold?
2.  Why can removing the oldest messages at every turn make a service slower, although the prompts become shorter?

**Estimate**

3.  How large is the cache of a conversation with 16,384 tokens, and how many fit into the replica? How many in 8 bits?
4.  By the simple estimate of §2, after which pause is it cheaper to compute this conversation again than to keep it on the GPUs, if the replica is full? How long do computing and loading from the host take? Which conditions of a real service would shorten or extend the pause?
5.  A method drops 75% of the tokens at random positions, and a block holds 16 tokens. Which share of the blocks becomes free? What if the tokens are dropped in runs of 8 that begin at the start or in the middle of a block?

**Diagnose**

6.  After a new version of a service, the hit rate falls from 96% to 90%. The operator considers this unimportant. What do you answer, and what do you examine first?

**Decide**

7.  A store of 6 TB on disks receives 2 TB of new caches each hour. Users of the service return after a median of 20 minutes, and many on the next day. For whom is the store sufficient?
8.  A vendor offers a method that “reduces the cache by 90% without loss”. Which questions do you ask before you test it?

Answers

1.  A longer conversation occupies more memory for each second, and it takes more time to compute again. Both grow in the same proportion, so their quotient remains the same (§2). The estimate omits the arithmetic of attention, which grows with the square of the length. At 131,072 tokens it more than doubles the break-even pause in the example.
2.  The stored cache is valid only up to the first token that differs. If the beginning is cut, no block after the cut can be found, and nearly the whole prompt is computed again at each turn (§3).
3.  16,384 × 516,096 bytes = 8.46 GB. The free memory is 640 − 405 = 235 GB, so 27 conversations fit, and 55 in 8 bits. In practice there are fewer, because the engine and intermediate results need memory too (§1).
4.  Computing again takes 16,384 × 810 GFLOP ÷ 7,912 TFLOP/s = 1.68 s, or 13.4 GPU-seconds. The rent is 8 × 8.46 ÷ 235 = 0.288 GPU-seconds for each second. By this estimate, the break-even pause is about 47 s. Loading takes 8.46 GB ÷ 512 GB/s = 17 ms. Idle arithmetic in the decode steps would shorten the pause. A slower engine, attention, and the shorter steps of the other conversations would extend it, so 47 s are an order of magnitude (§2).
5.  0.75 to the power of 16 is 1.0%. In runs of 8, a block contains two of them, and 0.75 × 0.75 = 56% of the blocks become free (§6).
6.  The share of tokens that has to be computed rises from 4% to 10%, so the prefill has 2.5 times as much work. First examine whether the beginning of the prompts has changed, for instance by a date or a new order of the tools. Then check whether the engines were replaced and lost their caches, and whether requests still reach the replica that holds their cache (§3).
7.  The store keeps a cache for 6 ÷ 2 = 3 hours. This is sufficient for a pause of 20 minutes, but not for users who return on the next day. For them, about 48 TB would be needed at the same rate for 24 hours, or their conversations are computed again (§4).
8.  On which model, with which lengths and tasks, and by whom was it tested? Was there a second question after the first? Was the memory measured in an engine with blocks, and how many blocks became free? Can caches still be shared between requests? What does the method cost in each step (§5, §6)?

## 11. Limits of the evidence

**Our calculations use peak rates.** Real prefills are slower, and so are real transfers. This extends the break-even pause beyond 19 seconds, and so does the arithmetic of attention, which adds about a third to the prefill at 32,768 tokens. Prompts that are computed in idle arithmetic shorten it. The comparison between keeping and copying for the pauses of users does not depend on these conditions as long as the link and the store have capacity, because the difference is large.

**Rent is a model.** We charge a cache for its share of the memory. This is the average cost of the memory in a full replica. The output that one paused cache really displaces is smaller, about half of it in the example during decode, because the remaining steps become shorter. If the prefill of new prompts limits the replica, as in Lecture 7.1 §2, more memory helps still less, and the break-even pause can exceed three minutes. We know no measurement of the lost output or of the idle arithmetic.

**Operators describe their own services.** The figures on hit rates, pauses, and stores come from the companies that run the services or sell the parts, and the definitions differ. No outsider could verify them.

**Tests of quality come from the developers.** In §5, the developers of a method or of the engine tested it. In the case of TurboQuant, the vLLM project tested a method of others. The methods in §6 were tested by their authors. The research methods were tested mostly in 2023 and 2024, on models that are no longer current.

Evidence for the main statements

| Statement                                                               | Source                                             | Kind of source                                       | Year       |
|:------------------------------------------------------------------------|:---------------------------------------------------|:-----------------------------------------------------|:-----------|
| Pauses, hit rates, and effects of a change of the model                 | Liu et al., traces of GitHub Copilot               | preprint, traffic of a commercial service            | 2026       |
| Hit rates in office software                                            | Arya et al., Microsoft                             | preprint of the operator                             | 2026       |
| Hit rate of an internal service, and its loss when engines are replaced | IBM Research and Red Hat                           | post of the operators                                | 2026       |
| Tree, order of requests, starvation                                     | Zheng et al., SGLang                               | conference paper of the developers                   | 2023       |
| Truncation                                                              | Liu et al., LMCache                                | preprint of the developers, trace of one company     | 2025       |
| Limited retention for agents                                            | Li et al., Continuum                               | preprint of the developers                           | 2025       |
| Separation of customers                                                 | Pennas et al.                                      | preprint of the developers of a defence              | 2026       |
| Prices of cached tokens                                                 | Reischl et al.                                     | preprint, prices without a date, not verified by us  | 2026       |
| Stores of DeepSeek                                                      | DeepSeek                                           | questions and answers of the operator                | 2026       |
| Disks against host memory                                               | vLLM project and AMD                               | post of the developers and a vendor                  | 2026       |
| Caches in host memory or on disks during decode                         | ECHO, MFlashKV                                     | papers of the developers                             | 2026       |
| FP8, TurboQuant, NVFP4                                                  | vLLM project, SGLang project, NVIDIA               | posts and a report of the developers                 | 2026       |
| Two and three bits                                                      | KIVI, KVQuant                                      | conference papers of the developers                  | 2024       |
| Dropping tokens                                                         | StreamingLLM, H2O, SnapKV, PyramidKV, DuoAttention | papers of the developers                             | 2023, 2024 |
| Importance changes with each token that is processed                    | Tang et al., Quest                                 | conference paper of the developers of another method | 2024       |
| Occupied blocks                                                         | NVIDIA research group                              | post of the developers of a remedy                   | 2026       |

## Further reading

- Liu et al., *Agents in the wild* (2026), sections 4 and 7: hit rates and pauses in the traffic of a real service (Liu et al. 2026l).
- Zheng et al., *SGLang* (2023), section 3: the tree of stored beginnings, and why the order of requests matters (Zheng et al. 2023).
- DeepSeek, questions and answers on its deployment (2026): how one operator divides a cache among stores, with reasons for each choice (deepseek-ai/DeepInfer: doc/inference_deployment_qa.md).
- vLLM project and AMD, *Skip the DRAM tier* (November 2026): a comparison of host memory and disks that states its own limits (vLLM and AMD 2026, KV cache on NVMe).
- vLLM project, *The state of FP8 KV-cache* (April 2026): how a fault of the kernel was found and repaired (The State of FP8 KV-Cache and Attention Quantization in vLLM).
- Liu et al., *KIVI* (2024), section 3: the distribution of keys and values, and what follows for groups (Liu et al. 2024a).
- Tang et al., *Quest* (2024), sections 2 and 3: why the importance of a token depends on the current query of attention (Tang et al. 2024).

## References

- A First Comprehensive Study of TurboQuant: Accuracy and Perf. A First Comprehensive Study of TurboQuant: Accuracy and Performance. https://vllm.ai/blog/2026-05-11-turboquant
- Accelerating Long-Context and Agentic Inference with NVFP4 K. Accelerating Long-Context and Agentic Inference with NVFP4 KV Cache. https://www.lmsys.org/blog/2026-09-16-nvfp4-kv-cache
- Arya et al. 2026. Understanding KV Residency in Production-Scale Agentic LLM Workloads. https://arxiv.org/abs/2610.22863
- Cai et al. 2024b. PyramidKV: Dynamic KV Cache Compression based on Pyramidal Information Funneling. https://arxiv.org/abs/2406.02069
- Day 2 with llm-d: Measurements from Production. Day 2 with llm-d: Measurements from Production. https://llm-d.ai/blog/running-llm-d-in-production
- DeepSeek-AI et al. 2026b. DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression. https://arxiv.org/abs/2609.19969
- deepseek-ai/DeepInfer: doc/inference_deployment_qa.md. deepseek-ai/DeepInfer: doc/inference_deployment_qa.md. https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md
- ECHO: Efficient KV Cache Offloading with Lossless Prefetchin. ECHO: Efficient KV Cache Offloading with Lossless Prefetching for Serving Native Sparse Attention LLMs. https://www.usenix.org/system/files/osdi26-liu-guangda.pdf
- Hooper et al. 2024. KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization. https://arxiv.org/abs/2401.18079
- Li et al. 2024c. SnapKV: LLM Knows What You are Looking for Before Generation. https://arxiv.org/abs/2404.14469
- Li et al. 2025d. Continuum: Efficient and Robust Multi-Turn LLM Agent Scheduling with KV Cache Time-to-Live. https://arxiv.org/abs/2511.02230
- Liu et al. 2024a. KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache. https://arxiv.org/abs/2402.02750
- Liu et al. 2025i. LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference. https://arxiv.org/abs/2510.09665
- Liu et al. 2026l. Agentic Coding in the Wild: Characterizing GitHub Copilot Traces at Production Scale. https://arxiv.org/abs/2608.00101
- MFlashKV (Xu et al. 2026). MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving. https://github.com/MiniMax-AI/MFlashKV/blob/main/docs/MFlashKV-MiniMax.pdf
- NVIDIA Efficient AI lab, KV cache compression blog. KV Cache Compression and Its Infra Problems. https://research.nvidia.com/labs/eai/blogs/kv-cache-compression-and-its-infra-problems/
- NVIDIA et al. 2026c. Nemotron 3.5 Super and Lightning: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Models for Agentic AI. https://arxiv.org/abs/2610.38095
- Pennas et al. 2026. CacheSolidarity: Preventing Prefix Caching Side Channels in Multi-Tenant LLM Serving Systems. https://arxiv.org/abs/2603.10726
- Prabhu et al. 2024. vAttention: Dynamic Memory Management for Serving LLMs without PagedAttention. https://arxiv.org/abs/2405.04437
- Qin et al. 2024. Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving. https://arxiv.org/abs/2407.00079
- Reischl and Feurer 2026. Six Pitfalls in Measuring the Cost of Coding Agents: Evidence from a Cross-provider Study of Code Mode. https://arxiv.org/abs/2612.15434
- RL infrastructure at Microsoft AI. RL infrastructure at Microsoft AI. https://microsoft.ai/news/rl-infrastructure-at-microsoft-ai/
- Strata: Hierarchical Context Caching for Long Context Langua. Strata: Hierarchical Context Caching for Long Context Language Model Serving. https://www.usenix.org/system/files/osdi26-xie-zhiqiang.pdf
- Tang et al. 2024. Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference. https://arxiv.org/abs/2406.10774
- Team et al. 2026b. Kimi K3: Open Frontier Intelligence. https://arxiv.org/abs/2607.24653
- The State of FP8 KV-Cache and Attention Quantization in vLLM. The State of FP8 KV-Cache and Attention Quantization in vLLM. https://vllm.ai/blog/2026-04-22-fp8-kvcache
- vLLM 2025, Qwen3-Next blog post. vLLM Now Supports Qwen3-Next: Hybrid Architecture with Extreme Efficiency. https://vllm.ai/blog/2025-09-11-qwen3-next
- vLLM and AMD 2026, KV cache on NVMe. Skip the DRAM Tier: MoRI UMBP Runs the Agentic KV Cache on NVMe. https://vllm.ai/blog/2026-11-23-skip-the-dram-tier
- vLLM documentation, prefix caching. Automatic Prefix Caching¶. https://docs.vllm.ai/en/latest/design/prefix_caching.html
- Xiao et al. 2023. Efficient Streaming Language Models with Attention Sinks. https://arxiv.org/abs/2309.17453
- Xiao et al. 2024. DuoAttention: Efficient Long-Context LLM Inference with Retrieval and Streaming Heads. https://arxiv.org/abs/2410.10819
- Yao et al. 2024a. CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion. https://arxiv.org/abs/2405.16444
- Zhang et al. 2023b. H$_2$O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models. https://arxiv.org/abs/2306.14048
- Zhao et al. 2025a. Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures. https://arxiv.org/abs/2505.09343
- Zheng et al. 2023. SGLang: Efficient Execution of Structured Language Model Programs. https://arxiv.org/abs/2312.07104
- Zuo et al. 2025. Serving Large Language Models on Huawei CloudMatrix384. https://arxiv.org/abs/2506.12708
