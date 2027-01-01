# Disaggregated serving

Source: https://xserban.github.io/folia/frontier-systems/posts/f7-3-disaggregated-serving/ · Version 0.28 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Zhong et al. 2024, Section 2.3 Problems and Opportunities], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains when it pays to compute prompts and answers on separate GPUs, how large the two groups should be, how a model with many experts is spread over a group, how a configuration is found, and how one server with few requests can run a model whose experts do not fit into its GPU. This lecture builds on 7.1, which introduces the engine and the running example, and on 4.4, which explains the exchange between experts. Lecture 7.6 continues with routing and scaling.*

## Introduction

In the lectures so far, one group of GPUs computed both the prompt and the answer of a request. Several large services divide this work. One group of GPUs computes only prompts, a second group produces only answers, and the cache of each request is sent from the first to the second. The separation is called prefill-decode disaggregation. Its cost is the transfer, and its purpose is that the two phases no longer disturb each other.

Published results on it seem to contradict each other. One comparison reports up to 4.6 times as many requests for each GPU, and in another, two groups lose. Both can be right, because the result depends on the design with which the separation is compared, on the latency limits, and on the number of GPUs. This lecture calculates one request in the different designs. The calculation shows on what the choice depends, and it does not name a better design. We therefore place the measured comparisons beside it.

The second subject is the distribution of a model with many experts. For such a model, a group that produces answers may contain more than a hundred GPUs, and every token crosses the network in nearly every layer. We calculate the parts of one step of such a group and compare the sum with a published service.

**Running example.** We continue with the request of Lecture 7.1. The dense model has 70 billion parameters in two bytes each and runs on four H100s. The prompt has 3,840 tokens and the answer 512. For the wide groups in §5 and the single server in §7, the example changes to DeepSeek-V3, a model with 671 billion parameters. All times are calculated, unless a source is named.

**Outline.** §1 follows the request through one group of GPUs that serves both phases. §2 follows it through two groups and calculates the transfer of its cache. §3 derives when the separation pays and compares the result with measurements. §4 determines the sizes of the two groups and examines what happens when the mix of requests changes. §5 distributes the experts of a large model over many GPUs. §6 describes how a configuration is found among hundreds. §7 leaves the large services and treats one server with few requests, whose GPU cannot hold all experts.

**To remember.** Separating the phases exchanges one cost for another. Before you compare numbers, ask what the separated system was compared with, and under which latency limit.

## Background: replicas, pools, and limits

**In short.** Prefill computes the prompt and is limited by arithmetic. Decode produces the answer token by token and is limited by reading memory. A pool is a set of replicas that do the same work.

### The two phases and their times

Prefill and decode were calculated in Lecture 7.1 §1 and §2. We need four of its numbers, all for four H100s:

- **Computing.** The layers need 35.4 µs for each token, so the prompt of 3,840 tokens takes 136 ms.
- **Reading the weights.** Each step reads 140 GB once, which takes 10.45 ms.
- **Reading the caches.** One request with an average context of 4,096 tokens adds 0.100 ms to each step.
- **Memory.** After the weights, 180 GB remain, enough for the caches of 134 such requests.

The time of a step is the larger of computing and reading the weights, plus the reading of the caches, which follows the matrix products and does not overlap with them. The cache has 327,680 bytes for each token.

These times are bounds at peak rates, without the communication inside the replica and the work of the CPU. In two published cases with few requests, measured steps were about five times as long (see Lecture 7.1 §2). We therefore use the times to explain which effects compete, and not to predict what an engine reaches. §3 shows that even the order of two designs can change with the additional time of a real step.

### Pools

A *replica* holds one copy of the weights on one or more GPUs. A *pool* is a set of replicas with the same task. If every replica computes prompts and answers, there is *one pool*. In a separated service there are two, a *prefill pool* and a *decode pool*, and the numbers and kinds of their replicas may differ. Papers also call one pool aggregated or colocated serving, and two pools P/D disaggregation.

### Limits

We use three quantities of Lecture 7.1 §3: the time to first token (TTFT) from the arrival, the time per output token (TPOT) as a mean over one request, and each single interval between two tokens. A design is judged by the GPU-seconds that it spends on a request while the limits are met. This is the inverse of the goodput for each GPU. In §1 to §4, our limit is a TPOT of 20 ms, or 50 tokens a second for each user.

**To remember.** Count the GPUs of all pools when you compare designs. A decode pool that looks twice as fast is no gain if the prefill pool needs as many GPUs again.

## 1. One pool for both phases

**In short.** In one pool, arriving prompts and running answers share the GPUs. If prompts are computed whole, they stop all answers. If they are computed in pieces, they use arithmetic that would otherwise be idle, but the first token comes later, and one configuration has to serve both phases.

A replica that is in balance starts as many requests as it finishes. If 26 answers are running and each needs 511 further steps, one of them ends about every 20 steps, and a new prompt takes its place. The prompts of other users are therefore a permanent part of the load.

### Whole prompts between the steps

Our request runs with 25 others in one replica. A step for the 26 answers takes 13.05 ms. About every 390 ms, a new prompt arrives, and its prefill of 136 ms is placed between two steps. During this time, no answer advances. The interval that contains the prefill lasts 149 ms, while the others last 13 ms.

Averaged over all steps, the prompts add 6.9 ms, so the mean interval is 20 ms, the limit. More than 26 requests cannot be admitted, although the memory has room for 134. During its answer, our request is interrupted about 26 times.

> **Calculation.** One pool that computes whole prompts, 26 requests: Step for the answers: 10.45 + 26 × 0.100 = 13.05 ms; New prompts in each step: 26 ÷ 511 = 0.051, each 136 ms, so 6.91 ms on average; Mean interval: 13.05 ms + 6.91 ms = 19.97 ms; A prompt arrives every 511 ÷ 26 = 19.7 steps, or 392 ms; Interval with a prompt in it: 136 + 13 = 149 ms

The disturbance acts in both directions. An answer waits for the prompts of others, and a prompt that arrives has to wait until the current step or an earlier prompt is finished. The authors of DistServe describe the effect as a slowdown of both [Zhong et al. 2024, Section 2.3 Problems and Opportunities]. A fixed priority does not solve this, because whichever phase goes first, the other waits.

**To remember.** If prompts are computed whole, more than a third of the mean interval in this example belongs to the prompts of other users. A mean of 20 ms can hide pauses of 149 ms, so ask for the longest interval as well.

### Prompts in pieces

Lecture 7.1 §4 introduced the better schedule. A prompt is divided into pieces, and each step computes one piece together with one token for each running answer (chunked prefill). This works because a decode step leaves arithmetic unused while it reads the weights. The replica could compute 295 tokens in this time and needs only one for each answer.

With pieces, 49 requests fit into the limit of 20 ms. For the prompts to keep up with the answers that end, each step has to take 368 prompt tokens. The layers then need 14.8 ms and the caches 4.9 ms. No interval is longer than the others. The first token, however, arrives after 216 ms rather than 136 ms, because the prompt passes through eleven steps that also serve the answers.

> **Calculation.** One pool that computes prompts in pieces, 49 requests: Prompt tokens in each step: 49 ÷ 511 × 3,840 = 368; Layers: (49 + 368) × 140 GFLOP ÷ 3,956 TFLOP/s = 14.77 ms; Caches: 49 × 0.100 = 4.91 ms; Step: 19.7 ms; First token: 3,840 ÷ 368 = 10.4, so 11 steps, or 216 ms

Of the 368 prompt tokens, 246 use arithmetic that would be idle in a step for answers alone. Two thirds of the work for the prompts thus costs no additional time. With 34 or fewer requests, all of it is free in this sense.

> **Calculation.** Prompt tokens that find idle arithmetic: Computed while the weights are read: 10.45 ms ÷ 35.4 µs = 295 tokens; 49 requests: 295 − 49 = 246 free, 368 needed, so 67%; 34 requests: 295 − 34 = 261 free, 255 needed, so all

This is the ideal case. It assumes that prompts arrive evenly, that every step is filled exactly, and that pieces cause no additional work. In practice they do, since each piece reads the cache of all earlier pieces and more steps have to be started. The authors of Sarathi-Serve, who proposed the method, measured the overhead on the prefill of a model with 34 billion parameters. It was at most about 25% with pieces of 512 tokens and almost negligible with 2,048 [Agrawal et al. 2024b, Section 5.4 Ablation Study, ‘5.4.1 Overhead of chunked-prefills’].

**To remember.** Pieces let the prompts use arithmetic that decode leaves idle, and they remove the long pauses. The price is a later first token and some overhead, which grows as the pieces become smaller.

### One configuration for two kinds of work

One pool has one kind of GPU, one number of GPUs for each replica, and one way of dividing the model. The phases would choose differently. A prompt gains from more arithmetic and, under a strict limit for the first token, from more GPUs. An answer gains from memory bandwidth and from a large batch. In one pool, the configuration has to follow the stricter of the two limits, which often leads to more hardware than needed [Zhong et al. 2024, Section 2.3 Problems and Opportunities]. For models with many experts, §5 shows that the difference is large: prefill works well in a small group and decode in a wide one.

**To remember.** Pieces solve the conflict in time, but not the conflict over the configuration. If your two phases need clearly different hardware or group sizes, this is the stronger reason for two pools.

## 2. Two pools, and the transfer of the cache

**In short.** With two pools, no prompt interrupts an answer. Each request has to send its cache once from the prefill replica to the decode replica. On a fast network this takes a few per cent of the prefill time. On a slow network, or if most of the prompt was already cached, it becomes a large part.

### The request in two pools

Our request arrives at a prefill replica that is free. After 136 ms its prompt is computed, and the first token is sent to the user. The same replica now holds 1.26 GB of keys and values, which the decode pool needs. Each of its four GPUs has a network card with 50 GB/s and sends its quarter. The transfer takes 6.3 ms.

> **Calculation.** Transfer of the example cache: 3,840 × 327,680 bytes = 1.26 GB; Four links: 4 × 50 = 200 GB/s; 1.26 ÷ 200 = 6.3 ms, or 4.6% of the 136 ms of the prefill

The decode replica then admits the request at its next step. It runs 95 requests, and every step takes 20 ms, whatever prompts arrive elsewhere. The second token appears 26 to 46 ms after the first, depending on how the arrival of the cache falls between two steps. All later intervals last 20 ms.

The transfer thus delays the *second* token, and not the first, as long as the prefill replica produces the first token itself. A user hardly notices one interval of 46 ms. Figure 1 compares the three designs.

**Figure 1.** The first second of the example request in three designs, each at a mean interval of at most 20 ms. Whole prompts of other users stop the answer again and again. Pieces remove the pauses and delay the first token, and the first bar of this row stands for eleven steps that serve our prompt and other answers together. Two pools give an early first token and equal intervals, and the transfer appears between the first and the second token. *Try:* reduce the bandwidth until the pause after the first token is longer than the prefill. *Simplified:* prompts of others arrive at equal distances, no request waits in a queue, and all rates are peak rates.

**To remember.** In a service with two pools, a slow transfer appears as a long interval between the first and the second token. Measure this interval separately, since neither TTFT nor TPOT shows it clearly.

### Size of the transfer

Both the transfer and the computing of the layers grow in proportion to the prompt. Their ratio therefore depends only on the model and the machine. For each prompt token, the example has to send 327,680 bytes and to compute 140 billion operations. On one GPU with one link, this takes 6.6 µs and 142 µs, a ratio of 4.6%. The number of GPUs cancels, as long as each has its own link.

> **Calculation.** Transfer and prefill for each token: Bytes: 327,680 ÷ 50 GB/s = 6.55 µs on one link; Operations: 140 GFLOP ÷ 989 TFLOP/s = 141.6 µs on one GPU; 6.55 ÷ 141.6 = 4.6%

The ratio is a comparison of two ideal times. In one measurement, 42 to 43 of the 50 GB/s of a card were reached (see the background of Lecture 4.1). At this rate, the transfer would take about 7.4 ms. If the prefill reaches half of the peak rate and the network its full rate, the ratio falls to 2.3%, and in the opposite case it doubles. The network also has to keep up with the rate of requests. A decode replica that receives nine of our requests a second takes in about 12 GB/s, 6% of its 200 GB/s.

The ratio as a formula

$$
\frac{t_{\text{transfer}}}{t_{\text{prefill}}} = \frac{\kappa\,P}{2N\,B_{\text{link}}}
$$

Here $\kappa$ is the size of the cache for each token in bytes, $P$ the peak rate of one GPU in operations per second, $N$ the number of parameters that a token passes through, and $B_{\text{link}}$ the bandwidth of one link in bytes per second.

For the dense example, $\kappa$ = 327,680 bytes, and $N$ = 70 billion. DeepSeek-V3 needs only 70,272 bytes for each token, and a token passes through 37 billion parameters. With matrix products in one byte (1,978 TFLOP/s), its ratio is 70,272 × 1,978 × 10¹² ÷ (2 × 37 × 10⁹ × 50 × 10⁹) = 3.8%.

The arithmetic of attention is omitted. It grows with the square of the prompt and makes the ratio smaller. For the prompt of 3,840 tokens it adds less than 4% to the prefill. For 61,000 tokens it adds more than half, and the ratio of the dense example falls to 3%.

**To remember.** Estimate the transfer as tokens × bytes per token ÷ bandwidth of all links of the replica, and compare it with the prefill. Compact caches (see Lecture 3.2 §1) help here as much as in memory.

### When the transfer becomes expensive

Two situations change the ratio by a factor of ten or more.

**A slow network.** The servers in the evaluation of DistServe were connected at 25 Gb/s [Zhong et al. 2024, Section 6.1 Experiments Setup]. If two replicas of our example shared such a link, the transfer of one cache would take 0.8 s, six times the prefill, and one replica could send only one cache a second. The authors therefore placed the two phases so that the cache moves only over the links inside a server [Zhong et al. 2024, Section 4.2 Placement for Low Node-Affinity Cluster].

> **Calculation.** The same transfer over a slow network: 25 Gb/s = 3.125 GB/s for eight GPUs, half of it for four; 1.26 GB ÷ 1.56 GB/s = 805 ms, or 5.9 times the prefill; At most 1 ÷ 0.81 s = 1.2 caches a second, compared with 7.4 prompts

**A prompt that is mostly cached.** If the beginning of a prompt has been computed before, its keys and values are reused (see Lecture 7.1 §6, and Lecture 7.2 §3). The prefill becomes much shorter. The decode replica nevertheless needs the whole cache, including the reused part, unless it still holds this part itself.

Take the example model with a request from a coding agent. In traces of GitHub Copilot, the median prompt has 61,000 tokens, and the median of the cached tokens is 49,500 [Liu et al. 2026l, Section 4.1 LLM Call Basics]. A request with these two values has to compute 11,500 tokens. This takes 0.83 s, half of it for the attention of the new tokens to the whole prompt. The transfer of the whole cache takes 0.1 s, or 12% of the prefill. If 96% of the prompt were cached, it would be 55%.

> **Calculation.** Agent prompt of 61,000 tokens, 49,500 of them cached: Layers: 11,500 × 140 GFLOP ÷ 3,956 TFLOP/s = 407 ms; Attention of the new tokens to the whole prompt: 1.31 million × (61,000² − 49,500²) operations ÷ 3,956 TFLOP/s = 421 ms; Transfer of the whole cache: 20.0 GB ÷ 200 GB/s = 100 ms; 100 ÷ (407 + 421) = 12%

| Case, dense example on four H100s     |  Prefill | Transfer | Ratio |
|:--------------------------------------|---------:|---------:|------:|
| 3,840 tokens, 50 GB/s for each GPU    |   136 ms |   6.3 ms |    5% |
| 3,840 tokens, 25 Gb/s for each server |   136 ms |   805 ms |  590% |
| 61,000 tokens, nothing cached         | 3,392 ms |   100 ms |    3% |
| 61,000 tokens, 81% cached             |   828 ms |   100 ms |   12% |
| 61,000 tokens, 96% cached             |   183 ms |   100 ms |   55% |

Transfer and prefill at peak rates. The last three rows use 50 GB/s for each GPU and include the arithmetic of attention.

Figure 2 shows the second effect for all shares and for two models. Three measures reduce it. The decode replica can keep the cache of earlier turns and receive only the new part, which in the case above needs 2% of the prefill time. Both replicas can read reused parts from a common store. Or the short remaining prefill is computed directly in the decode pool (§3).

**Figure 2.** Time of the transfer as a share of the prefill, for a prompt of 61,000 tokens, against the share of the prompt that is found in the cache. The more is reused, the more the transfer matters, because it still moves the whole cache. *Try:* choose the link of 25 Gb/s for a server, and then the links inside a server. *Simplified:* peak rates, no overlap of prefill and transfer, and a decode replica that holds nothing of the prompt.

Peak bandwidth is not always reached. If the two pools arrange the keys and values of the heads differently, the cache of one request consists of thousands of small pieces, and each needs an entry in the list of transfers. SemiAnalysis reports such a case for the model MiniMax-M3 on NVIDIA’s engine TensorRT-LLM. After the pieces were joined to larger ones, the 99th percentile of the time for moving the caches fell from 26.7 s to 0.125 s with five concurrent clients [AgentX - InferenceXv3: Does the CUDA Moat Hold Up in Agentic, TensorRT-LLM Agentic Optimizations], while the number of bytes remained the same [AgentX - InferenceXv3: Does the CUDA Moat Hold Up in Agentic, TensorRT-LLM Agentic Optimizations].

Sending layer by layer, and who starts the transfer

**Layer by layer.** The keys and values of a layer are complete as soon as the layer has been computed. Splitwise sends each layer while the next ones are still being computed [Patel et al. 2023, IV-C KV-cache transfer], so most of the transfer is hidden behind the prefill. In a test without batching, for large prompts, a transfer after the prefill took up to 3% of the whole duration, and the overlapped one 0.8% [Patel et al. 2023, VI-A Experimental results]. The latency of the second token rose by 64% and by 16.5% [Patel et al. 2023, VI-A Experimental results]. Overlapping cannot hide a transfer that takes longer than the prefill.

**Push or pull.** In Splitwise, the prefill replica writes into the memory of the decode replica, which therefore has to be chosen, and to have free memory, before the prefill ends. In DistServe, the decode replica fetches the cache when it is ready, and the memory of the prefill replica serves as a queue [Zhong et al. 2024, Section 4.3 Online scheduling]. The first method overlaps better, and the second protects the decode pool from bursts.

**From a store.** If reused parts lie in a storage system, the prefill pool usually loads them, and its network cards can become the bottleneck. DeepSeek’s DualPath also loads through the decode pool and raised the throughput of offline work with agents to up to 1.87 times, in tests with three models on the developers’ own system [Wu et al. 2026c, Abstract].

Pools in two buildings

The bandwidth between buildings is usually far lower than inside one. DeepSeek nevertheless reports that its servers for inference stand in different but adjacent data centres, which it considers feasible for V4.1-Flash at some cost in reliability [deepseek-ai/DeepInfer: doc/inference_deployment_qa.md, Cluster & storage]. It recommends planning about 400 Gb/s for eight GPUs [deepseek-ai/DeepInfer: doc/inference_deployment_qa.md, Cluster & storage]. The small caches of its models help here.

The study “Prefill-as-a-Service” measured the rate at which a prefill server with eight H200 GPUs produces cache. For prompts of 32,000 tokens it is 3.87 Gb/s for the hybrid model Kimi Linear [Qin et al. 2026c, Table 3] and 33.35 Gb/s for Qwen3-235B [Qin et al. 2026c, Table 3]. For an internal model of the first kind with a trillion parameters, the authors examine an additional cluster of 32 H200 GPUs for long prompts beside two pools with 64 H20 GPUs. They estimate 54% more throughput than with two pools on H20 GPUs alone (96 of them), but only about 15% at equal cost [Qin et al. 2026c, Abstract]. The estimate feeds measured rates into a model of the throughput, and is not a measured service.

**To remember.** The transfer is small for prompts that are computed in full over a fast network. Check two cases before you separate the pools: links of 25 Gb/s, and prompts of which more than about four fifths are cached.

## 3. When separation pays

**In short.** In a calculation at peak rates, two pools need fewer GPU-seconds than one pool that computes whole prompts, and more than an ideal pool that computes them in pieces. Other limits change the distance between the two, and an additional time in every real step can reverse the order. Measured comparisons also point in both directions.

### Three designs for the same load

We fill each design with copies of our request until the mean interval reaches 20 ms, and divide the time of the GPUs by the number of requests.

> **Calculation.** GPU-seconds of the example request at a mean interval of 20 ms: Whole prompts: 4 × 511 × 19.97 ms ÷ 26 = 1.57; Pieces: 4 × 511 × 19.67 ms ÷ 49 = 0.82; Two pools: 4 × 0.136 s = 0.54 for the prompt, and 4 × 511 × 19.96 ms ÷ 95 = 0.43 for the answer, together 0.97

|                                                    | One pool, whole prompts | One pool, pieces | Two pools |
|:---------------------------------------------------|------------------------:|-----------------:|----------:|
| Answers in a batch                                 |                      26 |               49 |        95 |
| First token, without queue                         |                  136 ms |           216 ms |    136 ms |
| Longest interval                                   |                  149 ms |            20 ms |     20 ms |
| GPU-seconds for each request                       |                    1.57 |             0.82 |      0.97 |
| Output tokens a second, for each GPU of the design |                     326 |              624 |       526 |

The example request in three designs at a mean interval of at most 20 ms, at peak rates. Two pools are assumed to be in the right proportion. Their longest interval omits the one after the first token.

Under these conditions, two pools save 38% compared with whole prompts. Compared with ideal pieces, they cost 19% more. The reason is the idle arithmetic of §1. In the decode pool, the GPUs read weights and caches for 20 ms, and the matrix products occupy them for only 3.4 ms of it. In one pool with pieces, prompts fill this time. Separation renounces this possibility and computes every prompt with separate GPU time. The disadvantage grows as the batch becomes smaller. With 32 requests, the prompts are free in one pool, and a request costs 0.87 GPU-seconds there but 1.42 in two pools.

The 19% belongs to these conditions and is not a property of the two designs. Two things can change them.

**The overhead of pieces.** If the prefill in pieces takes 25% longer, the upper value measured for small pieces in §1, one pool needs 0.96 GPU-seconds, and the two designs are about equal. Requests that arrive in bursts, steps that cannot be filled exactly, and a safety margin for the longest interval add to the loss.

> **Calculation.** How much may mixing lose?: 0.973 ÷ 0.821 = 1.19; With 25% more time for the prompts: 0.82 + 0.25 × 0.54 = 0.96 GPU-seconds

**The limit, and time that is added to every step.** Real steps take longer than the bound. In the two measured cases of Lecture 7.1 §2, the difference was 23 and 28 ms. If a part of it is the same for every step, whatever the step contains, the size of the batch becomes important, because all requests of a batch share this time. The decode pool has the larger batches. The table repeats the calculation for other limits and with such an additional time.

> **Calculation.** A fixed additional time for each step: 5 ms more, limit 20 ms, pieces: 37 requests, 4 × 511 × 19.86 ms ÷ 37 = 1.10; Two pools: 4 × 0.141 s + 4 × 511 × 19.96 ms ÷ 45 = 0.56 + 0.91 = 1.47; 25 ms more, limit 45 ms, pieces: 49 requests, 4 × 511 × 44.67 ms ÷ 49 = 1.86; Two pools: 4 × 0.161 s + 4 × 511 × 44.96 ms ÷ 95 = 0.64 + 0.97 = 1.61

| Limit | Added to every step | One pool, pieces | Two pools | Two pools compared with one |
|------:|--------------------:|-----------------:|----------:|----------------------------:|
| 15 ms |                   0 |             0.82 |      1.22 |                    49% more |
| 20 ms |                   0 |             0.82 |      0.97 |                    19% more |
| 30 ms |                   0 |             0.82 |      0.91 |                    11% more |
| 20 ms |                5 ms |             1.10 |      1.47 |                    34% more |
| 45 ms |               25 ms |             1.86 |      1.61 |                    14% less |

GPU-seconds for each example request, calculated. The added time is an assumption, since no source read here says which part of a real step is fixed.

In the last row, 95 requests share the additional time in the decode pool and only 49 in the mixed one, and two pools win. In the row above it, the limit leaves so little time that the batches shrink and more arithmetic is idle, and two pools lose more than before. The calculation thus explains which effects compete. It does not decide which design is cheaper on a real engine.

**To remember.** Look for the schedule of the baseline first, then for the latency limits. A gain against an engine that computes whole prompts says little about a comparison with pieces. In that comparison, the overhead of the engine can change even the sign, and the limit determines how much it matters, so both designs have to be measured.

### Cases in which it does not pay

Six conditions speak for one pool. The last column names the section or the source that supports each of them. None of them is a rule, since the limit and the overhead of the engine can outweigh it.

| Condition                                                         | Why one pool is better                                                            | Support                                                                                                                                 |
|:------------------------------------------------------------------|:----------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------|
| Few answers run together                                          | By our calculation, the idle arithmetic is enough for all prompts                 | §1                                                                                                                                      |
| No strict limit for single intervals, for example in offline work | Large steps can be filled with prompts, and pauses do not matter                  | DistServe names this case itself [Zhong et al. 2024, Section 7 Discussion]                                                              |
| Few GPUs                                                          | The pools cannot have the right proportion (§4), and the weights are stored twice | DistServe [Zhong et al. 2024, Section 7 Discussion], AIConfigurator [Xu et al. 2026b, Section 2.2 Aggregated vs. Disaggregated Serving] |
| Short remaining prompts, because most of each is cached           | The transfer can take half as long as the prefill that it moves away, or longer   | §2                                                                                                                                      |
| Slow network between the pools                                    | The transfer exceeds the prefill                                                  | §2                                                                                                                                      |
| Queues form in the prefill pool, while decode has reserve         | In one pool, every replica could help with the prompts                            | next subsection                                                                                                                         |

Cases for one pool.

The opposite conditions favour two pools: strict limits for every interval, long prompts with little reuse, many GPUs, a fast network, and phases that need different hardware or groups of different sizes.

**To remember.** A small service can start with one pool and prompts in pieces, because this is the simpler system. Test two pools when measurements show that prompts still cause long intervals, or when the decode group has to be much wider than the prefill group.

### What has been measured

| Study and year                                    | Setting                                                                             | Compared with                                           | Limit                        | Result                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
|:--------------------------------------------------|:------------------------------------------------------------------------------------|:--------------------------------------------------------|:-----------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| DistServe, 2024, developers                       | OPT models with 13 to 175 billion parameters, 32 A100s, chat requests               | vLLM of that time, without pieces                       | TTFT and TPOT met by 90%     | 2.0 to 4.6 times the request rate [Zhong et al. 2024, Section 6.2 End-to-end Experiments]                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| Mooncake, 2024, developers                        | Model like LLaMA2-70B, 20 replicas on A800s, recorded requests of Kimi              | vLLM with 20 replicas                                   | TTFT 30 s, interval 0.1 s    | About 75% more requests [Qin et al. 2024, Section 8.1 End-to-end Performance, ‘8.1.3 Real Workload’]                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| TaiChi, simulated, quoted by DolphinRouting, 2026 | Summaries of papers, 12 requests a second                                           | One pool                                                | Three pairs of TTFT and TPOT | 16% of requests within 6 s and 100 ms with one pool, 50% with two [Yuan et al. 2026a, Section 1 Introduction]                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| PD Next, 2026, developers of a third design       | GLM-5.3, eight GPUs, SGLang, agent requests                                         | One pool over eight GPUs, two pools with four GPUs each | P90 of TTFT 10 s, TPOT 20 ms | Two pools with requests sent to the GPU that holds their cache, set to 1.00 [Yin et al. 2026c, Figure 5], plain variant with two pools 0.57 [Yin et al. 2026c, 4.2. Production Trace Replay: AgentX 900 s (8 Architectures)], one pool 0.50 or 0.48 [Yin et al. 2026c, 4.2. Production Trace Replay: AgentX 900 s (8 Architectures)]. The developers’ own design 1.73 [Yin et al. 2026c, Figure 5]                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| AgentX, 2026, analysts                            | Agent requests, DeepSeek V4 Pro, AMD MI355X, one group of eight GPUs for each phase | One pool                                                | None fixed, whole curve      | Slightly better at high throughput, worse at low latency [AgentX - InferenceXv3: Does the CUDA Moat Hold Up in Agentic, DeepSeek V4 Pro 0813], with a much higher P90 of the TTFT at medium to high speeds for each user [AgentX - InferenceXv3: Does the CUDA Moat Hold Up in Agentic, DeepSeek V4 Pro 0813]. They attribute this in part to a setting used with more than 64 requests at once, by which the engine SGLang delays prompts to fill larger batches [AgentX - InferenceXv3: Does the CUDA Moat Hold Up in Agentic, DeepSeek V4 Pro 0813]. The analysts see great progress of AMD’s software for two pools with single requests of fixed length [AgentX - InferenceXv3: Does the CUDA Moat Hold Up in Agentic, DeepSeek V4 Pro 0813], but consider it not yet ready for real loads [AgentX - InferenceXv3: Does the CUDA Moat Hold Up in Agentic, DeepSeek V4 Pro 0813] |

Published comparisons of one pool and two pools. The factors must not be compared between rows, since model, hardware, load, limit, and baseline all differ.

The proportion of the pools matters as well. In a smaller test of Mooncake with four replicas, three for prefill and one for decode had 20% more throughput than one pool on the dataset ArXiv Summarization and 40% on L-Eval [Qin et al. 2024, Section 8.1 End-to-end Performance, ‘8.1.1 Public Datasets’]. The reuse of cached prefixes contributed to the second value. Two replicas for each phase gave shorter intervals, but had a worse TTFT than one pool [Qin et al. 2024, Section 8.1 End-to-end Performance, ‘8.1.1 Public Datasets’].

The influence of the baseline is visible inside one study. For a model with 66 billion parameters, DistServe also compared itself with DeepSpeed-MII, an engine that computes prompts in pieces. For the completion of code, its request rate was 5.7 times that of vLLM and 1.6 times that of DeepSpeed-MII [Zhong et al. 2024, Section 6.2 End-to-end Experiments]. For summaries, the factors were 4.3 and 1.8 [Zhong et al. 2024, Section 6.2 End-to-end Experiments]. In these two tasks, pieces thus removed most of the difference. For chat requests, this did not hold for every model. With 13 and 66 billion parameters, two pools sustained 1.6 to 7.4 times the rate of DeepSpeed-MII [Zhong et al. 2024, Section 6.2 End-to-end Experiments], and the upper value exceeds the 4.6 against vLLM. According to the authors, pieces help more with the larger models, but prefill in pieces is slower, so that the limit for the first token is hard to meet [Zhong et al. 2024, Section 6.2 End-to-end Experiments].

These measurements point in the opposite direction to our calculation, in which ideal pieces cost less than two pools. They were made by the developers of the separated system with an early engine, whereas our calculation omits every overhead. Neither settles the question for a current engine.

The study in the third row shows the influence of the limit. With a strict limit for the TTFT and a loose one for the TPOT (5 s and 250 ms), one pool met the limits for 97% of the requests and two pools for 42%. With 16 s and 60 ms, the shares were 7% and 98% [Yuan et al. 2026a, Section 1 Introduction]. The same two designs exchange their order.

Our calculation reproduces only a part of this. Compared with whole prompts, two pools gain under a strict limit for the interval, whereas under a loose one both designs cost equally much. The paper names what is missing: in one pool every replica can compute prompts, in two pools only a part of them [Yuan et al. 2026a, Section 1 Introduction]. This matters when the limit for the first token is strict. Our ideal pieces, by contrast, gain most under strict limits for the interval, because they always fill each step exactly. Our interpretation is that a real engine has to choose small pieces for a strict limit, and that their overhead grows.

The PD Next result at first seems to contradict the expectation for few GPUs, but the separation alone explains only a small part of it. In the first test, all designs named here had a store of 1,000 GiB in the host memory [Yin et al. 2026c, 4.2. Production Trace Replay: AgentX 900 s (8 Architectures)]. The plain variant with two pools was 14 to 19% better than one pool. A second variant with two pools reached 0.86 [Yin et al. 2026c, 4.2. Production Trace Replay: AgentX 900 s (8 Architectures)]. According to the description of the second test, it differs from the plain one in the attention kernel and in a store that is divided among the GPUs [Yin et al. 2026c, Table 6] and not copied for each [Yin et al. 2026c, Table 6]. The strongest variant with two pools, set to 1.00, sends each request to the GPU that holds its cache. According to the same description, it also differs from the plain one in other points, among them the attention kernel and the division of the prefill among the GPUs [Yin et al. 2026c, Table 6]. In a second test, with constructed requests, one pool [Yin et al. 2026c, Table 6] and the developers’ own design had no store in the host memory, whereas the variants with two pools named here had 600 GB [Yin et al. 2026c, Table 6]. One pool was nevertheless better than the plain variant, with and without additional long new prompts. With them, the values were 0.71 [Yin et al. 2026c, 4.3. Controlled Pure-HBM PD Next vs. Host-Cached Baselines] against 0.44 [Yin et al. 2026c, 4.3. Controlled Pure-HBM PD Next vs. Host-Cached Baselines], while the strongest variant with two pools reached 0.94 [Yin et al. 2026c, 4.3. Controlled Pure-HBM PD Next vs. Host-Cached Baselines] and the developers’ own design 1.70 [Yin et al. 2026c, 4.3. Controlled Pure-HBM PD Next vs. Host-Cached Baselines]. The order thus changed between two tests of one study, on servers with eight GPUs. The study does not separate the influence of the requests from that of the store.

A decision for each request

A service with two pools can still compute some prompts directly in the decode pool. NVIDIA’s Dynamo can decide by the length of the uncached part of the prompt, by the load of the prefill, or by both [Yuan et al. 2026a, Section 2.1 Prefill-Decode Disaggregation]. By its rule for the length, a prompt stays in the decode pool if the part that is not cached is short, both in tokens and as a share [Yuan et al. 2026a, Section 4.4 Baselines]. DolphinRouting replaces the fixed thresholds by groups of similar requests. With Qwen3.8-72B on servers with four H20 GPUs each, the better of its two variants reduced the P90 of the TTFT by 5.7 to 7.9% and that of the TPOT by 2.6 to 10.1% compared with this rule, for a mixed load and for recorded requests [Yuan et al. 2026a, Abstract]. On two other loads, which consist mainly of one type of request, the gain was not consistent [Yuan et al. 2026a, Section 4.6 Main Results], and in no setting were both values better than Dynamo’s. For short programming tasks, both were worse [Yuan et al. 2026a, Table 2]. Dynamo’s rules for the load were not tested [Yuan et al. 2026a, Section 4.4 Baselines].

The rule agrees with §1 and §2. A short remaining prompt finds idle arithmetic in the decode pool, and its transfer would be expensive.

**To remember.** Neither design is better in general. Compare both at your own two limits and with equal tuning, because a change of the limits alone can reverse the order.

## 4. Sizes of the two pools

**In short.** The pools should finish equally many requests in the same time. Their proportion follows from the GPU-seconds of the two phases, so it changes with the lengths of prompts and answers. One pool adapts to such changes without intervention, while two pools have to be resized.

### Equal rates

A prefill replica of our example finishes a prompt every 136 ms, or 7.4 requests a second. A decode replica finishes 9.3 requests a second, because 95 answers run together and each lasts 10.2 s. For equal rates, 1.27 prefill replicas are needed for each decode replica.

> **Calculation.** Rates of one replica of each kind: Prefill: 1 ÷ 0.1359 s = 7.36 requests a second; Decode: 95 requests ÷ (511 × 19.96 ms) = 9.31 requests a second; 9.31 ÷ 7.36 = 1.27 prefill replicas for each decode replica, close to 5 for 4

Replicas are whole numbers, and the slower pool determines the rate of the service:

| Prefill + decode replicas | GPUs | Requests a second | GPU-seconds for each | Prefill busy | Decode busy |
|:--------------------------|-----:|------------------:|---------------------:|-------------:|------------:|
| 1 + 1                     |    8 |               7.4 |                 1.09 |         100% |         79% |
| 3 + 2                     |   20 |              18.6 |                 1.07 |          84% |        100% |
| 5 + 4                     |   36 |              36.8 |                 0.98 |         100% |         99% |

Small services lose part of their GPUs to rounding. All rates are upper bounds without queues.

With eight GPUs, a request costs 12% more than with pools in the right proportion. This is one reason why a small service is often better served by one pool.

**To remember.** The proportion of the pools is the ratio of the GPU-seconds that prefill and decode need for one request. Calculate it with the tokens that really have to be computed, since the prefill of cached tokens is saved.

### A changing mix

The proportion fits one mix of requests. Suppose that the service has 36 GPUs, divided into 5 prefill and 4 decode replicas, and that the prompts remain equal while the answers change.

| Answer       | 5 + 4 replicas | Prefill busy | Decode busy | Best division | One pool, ideal pieces |
|:-------------|---------------:|-------------:|------------:|:--------------|-----------------------:|
| 256 tokens   |           36.8 |         100% |         48% | 6 + 3: 44.2   |                   53.0 |
| 512 tokens   |           36.8 |         100% |         99% | 5 + 4: 36.8   |                   43.9 |
| 1,024 tokens |           17.5 |          47% |        100% | 3 + 6: 22.1   |                   32.0 |

Requests a second of 36 GPUs at a mean interval of at most 20 ms, for prompts of 3,840 tokens.

If answers become twice as long, the decode pool is full at half the rate, and half of the prefill pool stands idle. Users then wait although GPUs are free. In one pool, every replica can take the work that is there.

Services react in three ways:

- **Changing the task of a replica.** If both pools use the same division of the weights, a replica can change its pool without loading them. TetriInfer measured about 5 to 7 ms for the change itself, without the time to finish the running requests [Hu et al. 2024d, Section 3.5 Instance Flip]. This additional time can be long, because answers run for seconds.
- **A mixed pool.** Splitwise lets a third set of machines grow and shrink with the load [Patel et al. 2023, IV Splitwise] and compute both phases. At high load, all machines end up in it, and the system behaves like one pool [Patel et al. 2023, VI-E Cluster design for batch job].
- **Scaling each pool by its own signal.** DeepSeek scales prefill by the number of tokens that are not cached, and decode by the number of running requests [deepseek-ai/DeepInfer: doc/inference_deployment_qa.md, Autoscaling & fault tolerance]. Lecture 7.6 treats scaling.

Different mixes occur in practice. In a design study with requests from two services at Microsoft, one variant of Splitwise received 35 prefill and 5 decode machines for coding, and 25 and 15 for conversation [Patel et al. 2023, VI-B Iso-power throughput-optimized clusters].

**To remember.** If one pool is idle while the other has a queue, the mix has changed. Observe how busy each pool is, and not only the mean over all GPUs.

### Waiting for a prefill

A prefill replica should not be busy all the time. Requests arrive irregularly, and one that finds the replica busy has to wait. If requests arrive independently of each other and every prefill takes equally long, the mean waiting time has a closed formula (M/D/1 queue).

For our prefill of 136 ms, the mean wait is 0.27 s if the replica is busy 80% of the time, 0.61 s at 90%, and 1.3 s at 95%. The transfer of 6 ms, which appears as the cost of separation, is small against this waiting time.

> **Calculation.** Mean wait at one prefill replica: Wait = share of time busy × duration ÷ (2 × share of time idle); 80% busy: 0.8 × 136 ÷ 0.4 = 272 ms; 90% busy: 0.9 × 136 ÷ 0.2 = 612 ms; 95% busy: 0.95 × 136 ÷ 0.1 = 1,291 ms

Several replicas behind a good dispatcher wait less, because a request can go to a free one. The steep rise near full load remains.

**To remember.** Plan the prefill pool from the limit for the first token. In a pool with one replica, the wait at 90% load is already more than four times as long as the prefill itself.

### One day of a published service

DeepSeek published totals of its service with the models V3 and R1 for one day, 27 to 28 February 2025. On average, 226.75 servers with eight H800s each [DeepSeek 2025, inference system overview, ¶15] processed 608 billion input tokens, 342 billion of them from the cache, and 168 billion output tokens [DeepSeek 2025, inference system overview, ¶17]. A server delivered about 73,700 input tokens a second during prefill, including those from the cache, or about 14,800 output tokens during decode [DeepSeek 2025, inference system overview, ¶17].

The sizes of the pools are not stated, but they can be inferred. The input would occupy 95 servers and the output 131, and the sum, 227, agrees with the published average. DeepSeek does not say so, but we conclude that each of the two rates counts only the servers of its own pool, and that on average there were about seven prefill servers for ten decode servers. For each GPU of the whole service, the output was about 1,070 tokens a second, and not the 1,850 that follow from the decode rate alone.

> **Calculation.** The two pools of one day: Input: 608 billion tokens ÷ 86,400 s = 7.04 million a second, ÷ 73,700 = 95 servers; Output: 168 billion ÷ 86,400 s = 1.94 million a second, ÷ 14,800 = 131 servers; Together 227, and 226.75 are reported; Output for each GPU of both pools: 168 billion ÷ (226.75 × 8 × 86,400 s) = 1,072 tokens a second

What the theoretical income counts

The same text calculates a daily income of \$562,027 and a margin of 545% over cost, if all tokens were billed at the prices of DeepSeek-R1 [DeepSeek 2025, inference system overview, ¶18]. The numbers can be reproduced.

> **Calculation.** Theoretical income of the day: 342 billion cached input tokens × \$0.14 per million = \$47,880; 266 billion other input tokens × \$0.55 = \$146,300; 168 billion output tokens × \$2.19 = \$367,920; Together about \$562,100; Cost: 226.75 servers × 8 GPUs × 24 h × \$2 = \$87,072; (562,027 − 87,072) ÷ 87,072 = 545%

**The income is hypothetical.** All requests are counted, also the free ones from the web page and the application. DeepSeek states that the actual income was substantially lower, because V3 is cheaper than R1, only some services are paid, and prices fall at night [DeepSeek 2025, inference system overview, ¶20].

**The cost is only the rent of the servers in use**, at an assumed \$2 for each GPU and hour [DeepSeek 2025, inference system overview, ¶15]. Servers that were used for research at night are not counted. The text names no cost for staff, storage, or the training of the model (DeepSeek 2025, inference system overview).

Two GPUs for one prefill, or one for each

If two GPUs are available for prefill, they can work together on each prompt, or each can take half of the layers and work on a different prompt. Together they finish one prompt faster, but by a factor below two. In a row, they keep the duration and almost double the rate.

DistServe derives from the formula for the queue that working together is better at low rates and the row at higher rates [Zhong et al. 2024, Section 3.1 Analysis for Prefill Instance]. At low rates the prefill itself dominates the TTFT, and at high rates the queue does. A strict limit for the first token also favours working together.

Different hardware for the pools

Prefill needs arithmetic and decode needs memory bandwidth, so each pool can have its own chip. The authors of Splitwise simulated clusters with unlike machines for the two phases. If such a cluster is designed for one mix and receives another, the variants with unlike machines lose 7% of their throughput, while those with equal machines adapt [Patel et al. 2023, VI-D Impact of workload changes]. Specialisation is thus paid for with flexibility. This includes the variant in which the chips are equal and only the power limit of the decode pool is lower (see Lecture 1.4 §8). All separated designs remained better than those with one pool in this study. The chips may even come from two vendors. In a submission of Cisco to the benchmark MLPerf, prompts were computed on eight H200 GPUs of NVIDIA and answers on eight MI350X GPUs of AMD [Jiang et al. 2026d, Section 1 Introduction]. Both chips then have to agree on the format of the cache.

A third pool can hold the encoder for images (see Lecture 3.5 §5).

Overload

When too many requests arrive, some have to be rejected. With two pools, it is wasteful to compute a prompt whose answer then finds no place. Mooncake therefore checks both pools when a request arrives [Qin et al. 2024, Section 7.2 Early Rejection]. This caused a new problem. The load of the decode pool becomes visible only after the prefill, so the loads of the two pools fluctuated in opposite directions [Qin et al. 2024, Section 7.3 Load Fluctuation Caused by Early Rejection]. A prediction of the decode load reduced this. In one test, the number of rejected requests fell from 4,183 without the early check to 3,771 with it and 3,589 with the prediction [Qin et al. 2024, Section 8.2 Performance in Overload Scenarios].

**To remember.** A published rate for a “node” may count one pool only. Divide the total output by all GPUs, those for prefill included, before you compare it with another service.

## 5. Wide expert parallelism

**In short.** If the experts of a model are spread over many GPUs, each GPU has to read fewer weights in every step, but nearly every token crosses the network. Four parts of a step can be calculated: the weights that each GPU holds itself, the caches, the experts, and the exchange. More width shortens the part of the experts. How much this helps depends on whether the exchange can be hidden behind other work.

A model with experts sends each token to a few of its many feed-forward blocks (see Lecture 3.3 §1). Under expert parallelism, the experts lie on different GPUs, and two exchanges in each layer carry the tokens to their experts and back (see Lecture 4.4 §1). The *width* is the number of GPUs in such a group. Papers write EP144 for a group of 144.

### Why the experts are spread

DeepSeek-V3 has 256 routed experts in each of 58 layers, and a token uses eight of them. It might seem that little has to be read for a token. In a batch, however, different tokens choose different experts. If the choices were even and independent, 100 tokens would need 245 of the 256 experts of a layer. A single server would therefore read almost all of its weights in every step, as a dense model does, although each token uses only one eighteenth of them. The 671 GB of weights in one byte each also exceed the 640 GB of a server with eight H800s. A single server with few requests can nevertheless run the model with its experts in the host memory (§7).

> **Calculation.** Experts that a batch of 100 tokens needs: Not chosen by one token: 1 − 8 ÷ 256 = 0.969; Not chosen by any of 100: 0.969¹⁰⁰ = 0.042; Needed: 0.958 × 256 = 245 experts

In a wide group, each GPU reads only its own few experts. These serve the tokens of *all* GPUs, so each expert receives a large batch. With weights of one byte, the H800 computes 1,978 TFLOP/s, twice the rate for two bytes. Reading an expert then takes as long as computing 295 tokens with it. In a group with 144 GPUs and 88 requests on each, an expert receives about 350 tokens in a step, just enough to use the arithmetic if they arrive together.

> **Calculation.** Tokens at which computing takes as long as reading an expert: Reading: 44 MB ÷ 3.35 TB/s = 13.1 µs; Computing: 2 × 44 million operations ÷ 1,978 TFLOP/s = 44.5 ns for each token; 13.1 µs ÷ 44.5 ns = 295 tokens

> **Calculation.** Tokens for each copy of an expert in one step: 144 GPUs × 88 requests × 8 experts = 101,376 copies; ÷ (256 + 32) copies of experts = 352 tokens

Attention is divided differently. Each GPU keeps complete requests with their caches and computes attention for them alone, so no cache has to be exchanged. For this, every GPU needs a copy of the attention weights and of the other parts that every token uses.

**To remember.** Spreading the experts gives each of them more tokens for one reading of its weights. The gain ends when every expert already has enough tokens to be limited by arithmetic.

### Four parts of a step

We calculate one decode step for the service in §4. DeepSeek states that a decode group has 144 GPUs, of which each holds two routed experts and one shared expert [DeepSeek 2025, inference system overview, ¶6]. The mean context was 4,989 tokens, and users received 20 to 22 tokens a second [DeepSeek 2025, inference system overview, ¶17]. The 288 places are more than the 256 experts, because 32 places hold additional copies of experts. At 1,850 tokens a second for each GPU, about 88 requests must have run on each.

> **Calculation.** Requests for each GPU: 14,800 ÷ 8 = 1,850 tokens a second for each GPU; ÷ 21 tokens a second for each user = 88 requests; At 20 to 22 tokens a second: 92 to 84

1.  **Own weights.** Every GPU holds the attention layers, the shared experts, the first three layers, which have no routed experts, and the output layer. These are 16.2 GB in one byte for each parameter. [Calculation: Weights that every GPU holds itself: Attention: 187 million in each of 61 layers = 11.4 billion; Shared experts: 58 × 44 million = 2.6 billion; Three dense layers, output layer, and routers: 1.2 + 0.9 + 0.1 billion; Together 16.2 billion, at one byte 16.2 GB; Check: with all 14,848 experts and the input table 671 billion, with eight experts in each layer 37 billion, as published]
2.  **Caches.** Each of the 88 requests has 4,989 tokens of 70,272 bytes, together 31 GB.
3.  **Experts.** Two routed experts in each of 58 layers are 5.1 GB. On average, 88 × 8 tokens arrive in each layer.
4.  **Exchange.** Each token is sent to eight experts with one byte for each of its 7,168 numbers and returns with two bytes. The shared expert is on the GPU itself. The 88 tokens of one GPU go through the network card if the expert is on another server, as is the case for 136 of 144 GPUs. We count 50 GB/s, the rate of this one card, and a separate copy for each expert. In training, DeepSeek sends a token only once to each server and at most to four of them (see Lecture 4.4 §1), which would about halve this part. By our calculation, the times and rates measured with DeepSeek’s library, which are given below, correspond to about eight copies for each token (192 µs at 39 GB/s are 7.5 MB for 128 tokens), so we do not assume this saving.

| Part of the step    | Reading | Computing |    We count |
|:--------------------|--------:|----------:|------------:|
| Own weights         |  4.8 ms |    1.4 ms |      4.8 ms |
| Caches              |  9.2 ms |    7.5 ms |      9.2 ms |
| Experts             |  1.5 ms |    1.8 ms |      1.8 ms |
| Exchange at 50 GB/s |         |           |     16.6 ms |
| **Sum**             |         |           | **32.4 ms** |

One decode step of DeepSeek-V3 with 88 requests on each H800, at peak rates and with even loads. For each part of the GPU’s work, the larger of the two times counts. [Calculation: One decode step of a GPU with 88 requests: Own weights: 16.2 GB ÷ 3.35 TB/s = 4.8 ms. Computing: 88 × 2 × 16.2 GFLOP ÷ 1,978 TFLOP/s = 1.4 ms; Caches: 88 × 4,989 × 70,272 bytes = 30.9 GB ÷ 3.35 TB/s = 9.2 ms. Computing the attention: 7.5 ms; Two experts in 58 layers: 5.1 GB ÷ 3.35 TB/s = 1.5 ms. Computing 88 × 8 tokens in 58 layers: 1.8 ms; Exchange: 88 × 8 × 136/144 copies × 7,168 × 3 bytes × 58 layers = 829 MB ÷ 50 GB/s = 16.6 ms; Sum: 32.4 ms]

The exchange is the largest part. While data are on the way, the GPU could compute, and DeepSeek uses this. It divides the batch into two halves, so that one computes while the other communicates [DeepSeek 2025, inference system overview, ¶7] (see Lecture 4.4 §4). In the prefill, the halves take turns. For decode, whose parts have unequal lengths, it divides attention into two parts and uses a pipeline of five stages [DeepSeek 2025, inference system overview, ¶9]. We calculate only an ideal case with two halves. If the exchange were hidden completely, the GPU’s own work would remain. Each half has to read the weights again, so this work grows from 15.9 to 21.9 ms.

> **Calculation.** The step in two halves: Own weights, read twice: 2 × 4.83 = 9.7 ms; Caches: 9.2 ms; Experts, read twice: 2 × 1.52 = 3.0 ms; Work of the GPU: 21.9 ms, and the exchange of 16.6 ms is hidden behind it

**To remember.** Calculate the four parts before you optimise one of them. In this example, caches and exchange take four fifths of the step, so a faster kernel for the experts would hardly be noticed.

### The width of the group

Figure 3 shows the same calculation for other widths. We neglect here that some experts have several copies.

**Figure 3.** Parts of a decode step of DeepSeek-V3 on H800 GPUs for groups of 16 to 256 GPUs. A wider group shortens only the part of the experts, while more of the exchange leaves the server. From 64 GPUs on, the sum hardly changes for 88 requests, as long as no exchange is hidden. *Try:* reduce the requests on each GPU to 8 and observe which width is still useful, then join all GPUs by one fast network. *Simplified:* even loads, peak rates, contexts of 4,989 tokens, no overlap of computing and exchange, and the same GPU in both networks.

Four observations follow.

- **Small groups do not fit.** With 88 requests, 16 GPUs would need 89 GB each and have 80.
- **Without overlap, the gain ends early at a large batch.** From 32 to 128 GPUs, the experts’ part falls from 6.1 to 1.8 ms, while the exchange grows from 13.2 to 16.5 ms. The sum changes by only one millisecond.
- **With overlap, the gain continues.** If the exchange is hidden perfectly behind two halves, its growth does not matter as long as the GPU has other work. The step then falls from 31 ms with 32 GPUs to 22 ms with 128. DeepSeek gives a general reason for wide groups, namely a sufficient batch for each expert, which raises throughput and lowers latency [DeepSeek 2025, inference system overview, ¶5]. It does not say why it chose 144 GPUs and not another number.
- **Small batches need more width.** With 8 requests on each GPU, a step takes 13.0 ms with 32 GPUs and 8.7 ms with 128. The service then becomes faster for each user, but much more expensive.

In a measurement with a newer model, the experts’ part also shrank with the width. For DeepSeek-V4.1-Flash with 64 requests on each GPU and contexts of 128,000 tokens, developers of vLLM went from 4 to 32 GPUs of a GB200 system, whose fast links make the exchange short. The time of the experts fell from 13.4 to 6.0 ms, while the rest stayed at about 10 ms [Serving DeepSeek-V4.1-Flash at Scale: vLLM Matches DeepInfer, Decode: scaling Wide-EP and balancing experts with EPLB, ‘The scaling of Wide-EP’]. In the same work, a group of 32 was at first slower than one of 16, although its GPUs needed less time [Serving DeepSeek-V4.1-Flash at Scale: vLLM Matches DeepInfer, Overcome CPU overhead in fast large-scale decode]. The causes that the report lists lie in the work of the CPU and in the coordination, for example an exchange between the processes whose time grows with their number [Serving DeepSeek-V4.1-Flash at Scale: vLLM Matches DeepInfer, Show the causes, fixes and their effects]. Such delays weigh more in a wide group, because all GPUs wait for the slowest in every layer [Serving DeepSeek-V4.1-Flash at Scale: vLLM Matches DeepInfer, Overcome CPU overhead in fast large-scale decode] and one of many falls behind more often.

Width has a second cost, a larger reach of faults (see Lecture 5.1 §5). According to the documentation of DeepInfer, DeepSeek’s engine, one failed GPU makes the whole group unusable [deepseek-ai/DeepInfer: doc/inference_deployment_qa.md, Autoscaling & fault tolerance] until it is restarted with the remaining ones.

The limit that the network alone sets

DeepSeek calculated how fast an answer can become if only the exchange took time. The conditions are 32 tokens on each device in each of two halves, one expert on each device, nine copies of each token including the one for the shared expert, 50 GB/s, and no latency. The result is 14.76 ms for each token, or 67 tokens a second [Zhao et al. 2025a, 2.3. Increasing Inference Speed, ‘2.3.2. Inference Speed Limits’]. The paper counts all 61 layers, although three have no experts.

> **Calculation.** DeepSeek’s limit from the network: 3 bytes × 32 tokens × 9 copies × 7,000 numbers = 6.05 MB; ÷ 50 GB/s = 121 µs, twice for the two halves = 242 µs in each layer; × 61 layers = 14.76 ms, or × 58 layers = 14.0 ms

With 900 GB/s, the same formula gives 0.82 ms, or about 1,200 tokens a second. The authors call this purely theoretical [Zhao et al. 2025a, 2.3. Increasing Inference Speed, ‘2.3.2. Inference Speed Limits’], and they note that in practice attention usually takes most of the time [Zhao et al. 2025a, 2.3. Increasing Inference Speed, ‘2.3.2. Inference Speed Limits’].

The limit belongs to this batch of 64 tokens on each device, 32 in each half, and not to the model. With fewer requests on each device, the exchange becomes shorter in proportion, until the latency of the messages decides.

One rack with a fast network, compared with servers of eight GPUs

In a rack with 72 GPUs on one fast network, each GPU has 900 GB/s in each direction [SemiAnalysis 2026, InferenceX GB200 NVL72 vs B200, ¶2], and between servers 50 GB/s. In our calculation with 64 GPUs, the exchange would fall from 15.4 to 1.0 ms and the step from 32.5 to 18.1 ms, for GPUs with the memory and the arithmetic of an H800.

SemiAnalysis measured a real pair in May 2026, for DeepSeek-R1 in four bits, prompts and answers of 1,024 tokens, two pools, and multi-token prediction. The curves are interpolated between measured points.

| Speed for each user |                                                           GB200 NVL72, tokens a second for each GPU | B200 servers | Ratio |
|:--------------------|----------------------------------------------------------------------------------------------------:|-------------:|------:|
| 25 tokens a second  | 14,125 [SemiAnalysis 2026, InferenceX GB200 NVL72 vs B200, Iso-Interactivity Throughput Comparison] |       12,292 |  1.15 |
| 125 tokens a second |                                       4,130 [SemiAnalysis 2026, InferenceX GB200 NVL72 vs B200, ¶1] |          941 |  4.39 |
| 250 tokens a second |    186 [SemiAnalysis 2026, InferenceX GB200 NVL72 vs B200, Iso-Interactivity Throughput Comparison] |          193 |  0.97 |

The factor of 4.39 is the highest point of the curve. The two systems also used different widths, since the servers were run with at most eight GPUs in a group. The table therefore compares two complete configurations, and not only two networks.

**To remember.** Find out first whether the exchange is hidden behind other work. If it is not, stop at the width where the experts’ part has become small. If it is, more width can still help, until waiting for the slowest GPU and the loss after a fault outweigh the gain.

### Calculation and published service

The published speed of 20 to 22 tokens a second corresponds to a step of 45 to 50 ms, if each step produces one token for a request. Our calculation gives 32 ms without overlap and 22 ms with perfect overlap, so the service needed between 1.4 and 2.3 times as long. This is one comparison and not two, because the 88 requests were derived from the same published rates. For the dense model in Lecture 7.1 §2, the factor was about five. There, few requests shared a step.

Several differences are known:

- **The day has quiet hours.** The published values are means over 24 hours, and our step has a constant load.
- **The network is not at its peak.** In a benchmark with 128 requests on each of 128 H800s, the two exchanges of a layer took 192 µs [Zuo et al. 2025, Table 6] and 369 µs [Zuo et al. 2025, Table 6]. Over 58 layers this is 33 ms, compared with 24 ms at 50 GB/s.
- **The loads of the experts are uneven.** In DeepInfer, with the later model DeepSeek-V4.1-Flash, the busiest GPU of a decode group had 9% more expert work than the mean [deepseek-ai/DeepInfer: doc/inference_deployment_qa.md, Expert-parallel load balancing], after popular experts had received copies. Lecture 4.4 §2 treats such loads.
- **The model may produce more than one token in a step.** DeepSeek’s text does not say whether it used multi-token prediction (see Lecture 3.3 §4). If it did, its steps took longer than 50 ms.

A second case is a benchmark that DeepSeek published for 128 requests on each H800 with contexts of 4,096 tokens. It reached about 50.2 ms and 2,325 tokens a second for each GPU [Zuo et al. 2025, Table 3]. If the group had 128 GPUs, which the table does not state, our sum without overlap would be 42 ms.

> **Calculation.** The step for 128 requests with 4,096 tokens in a group of 128 GPUs: Own weights 4.8 ms, caches 11.0 ms, experts 2.6 ms, exchange 23.9 ms; Sum: 42.4 ms

**To remember.** When a calculation explains only half to two thirds of a measured time, list what it omits before you trust its advice. Here the order of the parts is more reliable than the sum.

### Small groups for prefill, wide ones for decode

In prefill, each GPU processes thousands of prompt tokens at once. If each of 16 GPUs has 16,384 tokens, every expert receives about 8,000 of them, far more than the 295 that it needs to be limited by arithmetic. More width would only add exchange. The group can be as small as the memory permits, for V3 on H800s two servers.

> **Calculation.** Tokens for each expert in a prefill step: 16,384 tokens on each GPU × 8 experts = 131,072 copies; On 16 GPUs: 16 × 131,072 ÷ 256 = 8,192 for each expert; On 32 GPUs: 32 × 131,072 ÷ 256 = 16,384

> **Calculation.** Smallest group for prefill of DeepSeek-V3: All routed experts: 14,848 × 44 MB = 654 GB; Free on each GPU: 80 − 17 = 63 GB, before any cache; 654 ÷ 63 = 10.4 GPUs, so two servers

DeepSeek’s service used 32 GPUs for a prefill group and 144 for a decode group [DeepSeek 2025, inference system overview, ¶6]. For DeepSeek-V4.1-Flash, the documentation of DeepInfer recommends 2 to 8 GPUs for prefill, as few as the memory allows [deepseek-ai/DeepInfer: doc/inference_deployment_qa.md, Inference system overview], and 64 to 128 for decode [deepseek-ai/DeepInfer: doc/inference_deployment_qa.md, Inference system overview]. Since it finds a ratio of about 1 to 1 between the pools, it names 64 GPUs for prefill and 64 for decode [deepseek-ai/DeepInfer: doc/inference_deployment_qa.md, Inference system overview] as the smallest efficient unit. Measurements for V4.1-Flash agree on the side of prefill, although the authors attribute much of the loss to uneven work between the GPUs and not to the exchange. A group of four reached only 83% of the throughput for each GPU of a group of two [Serving DeepSeek-V4.1-Flash at Scale: vLLM Matches DeepInfer, Prefill: DEP2 works best].

The two widths cannot be combined in one pool. For large models with experts, this argument for separation is independent of the disturbance in §1.

**To remember.** Choose the width of each pool on its own. Prefill needs the smallest group that holds the model, and decode a group wide enough to give each expert a few hundred tokens.

#### Attention and experts on different devices (research level)

One can also divide the decode step itself. Attention reads caches and needs much memory, whereas the feed-forward layers read only weights. NVIDIA describes a system in which one kind of device computes attention and holds the caches, and another, with fast but small memory on the chip, computes the feed-forward layers [How NVIDIA Groq 3 LPX Unlocks Ultrafast Interactivity at Lon, How does NVIDIA Groq 3 LPX accelerate long context agentic AI workloads alongside Vera Ru…]. Every token then crosses the network once in each direction in every layer with full attention, by our count, similar to the exchange between experts.

With equal devices, the gain is rarely large enough. A study called AFD-Ledger calculated the best configuration for 36 cases. The division was chosen in seven of them, and in none of the 18 with DeepSeek models [Qiu et al. 2026b, 5.3. What Deployment Decisions Does AFD-Ledger Reveal?, ‘5.3.1. Homogeneous AFD Provides…]. An earlier study, FastAFD, had measured 1.41 times the throughput for each GPU [Qiu et al. 2026b, 2.1. A Homogeneous Example] for the division, with Qwen3-235B on 32 GPUs of a GB200 system, compared with groups of four GPUs. When AFD-Ledger chose the best configuration for both designs, with the same model on 72 GPUs, it calculated a ratio of 0.99 [Qiu et al. 2026b, 2.1. A Homogeneous Example]. With equal devices, the answer thus depends on the model, since all seven cases were among the 18 with Qwen models. Unlike devices were not part of this comparison.

## 6. The search for a configuration

**In short.** Schedules, sizes, widths, and numbers of replicas give hundreds of configurations. Calculation removes the impossible ones, simulation compares the rest, and measurement decides among the last few. All predictions become unreliable near full load.

### Choices, and why they cannot be tested one by one

An operator has to choose one pool or two, the hardware and the number of GPUs for each replica, the width of the groups, the size of the batch or the token budget, and the number of replicas. The choices influence each other. A strict limit for single intervals changes the best size of the batch, which changes the number of decode replicas and then the proportion of the pools.

The authors of the simulator Vidur estimated the cost of a complete test for LLaMA2-70B. It would need 42,000 GPU-hours, or about \$218,000, while their search took an hour on a machine without GPUs [Agrawal et al. 2024a, Section 1 Introduction]. The result also becomes outdated. In their study, the best size of the batch and even the best GPU changed with the kind of requests [Agrawal et al. 2024a, Section 7.3 What-if Analysis], so they advise repeating the search when the requests change [Agrawal et al. 2024a, Section 6 Vidur-Search].

**To remember.** Keep the search as a procedure that can be repeated, with a recorded sample of your own requests. The best configuration of last quarter may belong to requests that no longer arrive.

### Three ways to predict

- **Calculation.** The four numbers of the Background give a bound in seconds of work. They are sufficient to exclude configurations: caches that do not fit, a transfer longer than the prefill, or a step that is above the limit even at peak rates.
- **Tables of measured operations.** Tools such as AIConfigurator measure single operations once on each GPU and add their times for a given configuration. For two pools, the rate of the service is the smaller of the two rates [Xu et al. 2026b, Section 4.2 Performance Modeling, ‘4.2.3 Disaggregated Mode’], as in §4.
- **Simulation of a load.** A discrete-event simulator replays arriving requests step by step and includes the schedule and the queues. Only this kind predicts percentiles.

Three published tools and their stated errors

| Tool                 | Method                                                                         | Error stated by the developers                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Not covered, or weak                                                                                                                                            |
|:---------------------|:-------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Vidur, 2024          | Measured operations and simulation                                             | Below 5% at 85% of the capacity in almost all cases [Agrawal et al. 2024a, Section 7.2 Simulator Fidelity], up to 12.65% at 95%, the maximum, for the smallest model [Agrawal et al. 2024a, A.1 Impact of Request Arrival Rate on Fidelity for Dynamic Workloads]                                                                                                                                                                                                                               | Two pools and experts were not part of the test                                                                                                                 |
| AIConfigurator, 2026 | Measured operations and formulas for the mean request                          | With Qwen3-32B and Qwen3-235B on one server 7.8% for the TPOT [Xu et al. 2026b, Section 5.1 Aggregated Serving Fidelity], 16.9 to 22.1% for the TTFT in three cases [Xu et al. 2026b, Section 5.1 Aggregated Serving Fidelity]. With two pools, for DeepSeek-V3 on two servers, 25.5% for the throughput [Xu et al. 2026b, Section 5.2 Disaggregated Serving Fidelity], but 13.2% between 25 and 50 tokens a second for each user [Xu et al. 2026b, Section 5.2 Disaggregated Serving Fidelity] | Values with a TTFT above 1 s were excluded [Xu et al. 2026b, Section 5.1 Aggregated Serving Fidelity]                                                           |
| BLIS, 2026           | Formulas from data sheets, corrected by a few measured factors, and simulation | 6.7% in the median for the whole duration, over 36 experiments [Guhathakurta et al. 2026, Abstract]                                                                                                                                                                                                                                                                                                                                                                                             | Two pools [Guhathakurta et al. 2026, 7. Discussion and Limitations], and the exchange between experts [Guhathakurta et al. 2026, 7. Discussion and Limitations] |

The authors of BLIS also tested other tools and found median errors of 17 to 619% [Guhathakurta et al. 2026, 1. Introduction], highest outside the conditions for which each had been calibrated. In one case, with Llama-2-70B on H100 GPUs, the configuration with four GPUs that AIConfigurator recommended had a mean TTFT of 732 ms [Guhathakurta et al. 2026, 5. Configuration Search], and the limit was 300 ms. Its recommendation with six GPUs met the limit (Guhathakurta et al. 2026). These are tests by the developers of a competing tool. AIConfigurator can evaluate far more configurations in a short time, and it covers two pools.

**To remember.** Use each method for the question it can answer: calculation for “impossible”, tables for “roughly how fast”, simulation for “with which percentiles”. None of them replaces a measurement of the final candidates.

### Errors grow near full load

Suppose that a tool predicts the duration of our prefill 5% too long. If the replica is busy half of the time, the predicted wait in the queue is 16% too high. At 90%, it is twice the true value.

> **Calculation.** An error of 5% in the duration of a prefill: True: 90% busy, 136 ms, mean wait 612 ms; Predicted: 94.5% busy, 143 ms, mean wait 1,226 ms; 1,226 ÷ 612 = 2.0 times; At 50% the error of the wait would be 16%

The model of the time is equally good in both cases. The queue amplifies its error, because the wait depends on the small remaining idle time. The authors of Vidur describe the same effect: close to the capacity, small differences lead to a sharp increase in latency [Agrawal et al. 2024a, Section 7.2 Simulator Fidelity].

**To remember.** Ask at which load a tool was tested. An error of a few per cent at half load says little about the TTFT at 90%.

### What the tools do not cover

For the systems of this lecture, the predictions are weakest where the choice is most expensive. The largest error in the tests of AIConfigurator, 25.5%, occurred with two pools, and BLIS does not model them. We found no published test of a planner on a group with a hundred or more GPUs and experts. For such groups, the exchange, uneven loads, and waiting for the slowest GPU have to be measured.

A procedure that respects these limits has five steps:

1.  Record a sample of requests with their lengths, reused parts, and arrival times.
2.  Calculate the GPU-seconds of prefill and decode, the transfer, and the memory. Exclude what cannot work.
3.  Predict the remaining configurations with a tool that was tested for this model and this kind of configuration, one pool with pieces included.
4.  Measure the best three to five with an open loop at the planned load and slightly above it (see Lecture 7.1 §3).
5.  Choose with a reserve, and repeat the search when the mix of requests changes.

**To remember.** Always let one well-tuned pool take part in the measurement. Neither a calculation nor a published factor can replace this comparison on your own requests.

## 7. Experts outside the GPU memory

**In short.** A model with experts can run on one server although its weights do not fit into the GPU, because a token needs only a small part of them. If an expert is missing on the GPU, it can be copied there or computed on the CPU. In our example, calculated at peak rates, the CPU is faster for a few tokens and the copy for more than a few hundred. The limit depends on the link, on the arithmetic of the CPU, and on the engine, and for another model in four bits it was measured on one server at about 11 tokens. Experts that are kept on the GPU and used again avoid both paths. This way suits few users and not a service for many.

The services in §5 hold all experts in the memory of many GPUs, and they pay for these GPUs with thousands of simultaneous requests. A research group with confidential data, or a single developer, has a different situation: one server, one or two GPUs, and one or a few requests at a time. The weights of DeepSeek-V3, 671 GB at one byte each, then lie in the memory of the host. It is much larger than that of a GPU. Only this situation is treated here. One decision returns in every layer. When an expert is needed that is not on the GPU, its weights can be copied to the GPU, or the tokens can be sent to the CPU and computed there.

### Why experts can stay outside

A dense model uses every weight for every token. If its weights lay in the host memory, all of them would have to be read for each new token. DeepSeek-V3 uses only 37 of its 671 billion parameters for a token, and 20 of these 37 billion belong to the eight routed experts in each of 58 layers. From a host memory with 440 GB/s, a dense model of the same size would need 1.5 s for each token, whereas the routed experts of one token can be read in 46 ms.

> **Calculation.** Weights that one token reads from host memory: Dense model of the same size: 671 GB ÷ 440 GB/s = 1.5 s; Routed experts of DeepSeek-V3: 58 layers × 8 × 44 MB = 20.4 GB; 20.4 GB ÷ 440 GB/s = 46 ms

The parts that every token uses stay on the GPU: attention, the shared experts, the first layers without routed experts, the router, and the input and output tables. For DeepSeek-V3 they are about 17 GB in one byte for each parameter, the 16.2 GB of §5 and the input table, and the caches of the requests come in addition. The developers of KTransformers divide the model in the same way, with 17 billion parameters on the GPU and 654 billion on the CPU [Chen et al. 2025 (KTransformers), Section 6.1 Experimental Setup].

**To remember.** Divide the weights by how often they are used. What every token needs belongs on the GPU, and only the routed experts are candidates for the host memory. For a dense model this division does not exist.

### Copying an expert or computing it on the CPU

The two paths have different costs. A copy takes the same time for any number of tokens, because the whole expert crosses the link between host and GPU (PCIe). On the CPU, the weights are read from the host memory, which is faster than the link, but each token adds computing. Few tokens therefore favour the CPU, and many favour the copy.

We take one expert of DeepSeek-V3, 44 million parameters in one byte each. The link carries 64 GB/s, the value of the interface of an H100 (see Lecture 1.2 §4). For the CPU, we use the server with two Xeon processors on which KTransformers was tested. Its developers measured 220 GB/s of memory bandwidth for each processor [Chen et al. 2025 (KTransformers), Section 6.1 Experimental Setup] and up to 21.3 TFLOP/s on one processor [Chen et al. 2025 (KTransformers), Section 3.2 Unleashing the Full Potential of the CPU] with special matrix instructions. We count both processors, 440 GB/s and 42.6 TFLOP/s, and assume that the rates add up fully and hold for weights of one byte.

The copy takes 0.69 ms. The CPU reads the expert in 0.10 ms and computes 2.07 µs for each token. Since it reads and computes at the same time, the larger of the two counts. Up to 48 tokens, the reading decides, and the CPU needs 0.10 ms. Beyond that, its time grows with each token, and at 333 tokens it reaches that of the copy. The computing on the GPU after the copy is neglected. It adds 2% at this point.

> **Calculation.** One expert of DeepSeek-V3 on two paths: Copy to the GPU: 44 MB ÷ 64 GB/s = 0.69 ms; Reading on the CPU: 44 MB ÷ 440 GB/s = 0.10 ms; Computing on the CPU: 2 × 44 million operations ÷ 42.6 TFLOP/s = 2.07 µs for each token; Reading decides up to 0.10 ms ÷ 2.07 µs = 48 tokens; Both paths are equal at 0.69 ms ÷ 2.07 µs = 333 tokens

**Figure 4.** Time for one expert of DeepSeek-V3 that is not on the GPU, against the number of tokens that need it. The copy takes equally long for any number of tokens. The CPU is faster for few tokens, and its time rises as soon as computing takes longer than reading. In the example, the two lines cross at 333 tokens. *Try:* choose the slower link, and then the CPU without matrix instructions. *Simplified:* peak rates, one byte for each parameter, one expert at a time, a prompt computed in one pass, and no time for the computing on the GPU, the transfer of the tokens, and the coordination.

Figure 4 shows both times. The number of tokens for each expert differs widely between decode and prefill.

**One token in decode.** With a single request, each of the eight experts in a layer receives one token. The CPU is about seven times as fast, which is simply the ratio of the two bandwidths. Over 58 layers, the CPU needs 46 ms for the experts of one token, and copying all of them would take 319 ms.

**A prompt.** If the choices of the router are even, an expert receives one 32nd of the tokens of a prompt. The prompt of 3,840 tokens from §1 gives each expert 120 tokens. The CPU still wins, with 3.7 s for all layers compared with 10.2 s for copying all experts once. The agent prompt of 61,000 tokens from §2, computed without a cache, gives each expert about 1,900 tokens. The CPU then needs 59 s, while the copies still take 10.2 s. The two are equal for a prompt of about 10,700 tokens. This holds if the whole prompt passes through the layers once. If it is computed in pieces, the experts are copied again for each piece. The engines based on llama.cpp in the test of Ostinato, for example, used pieces of 2,048 tokens [Zhu and Guo 2026, Appendix H Experimental Configurations]. In our example, an expert would then receive only 64 tokens in each pass, far below the 333 at which both paths are equal, and the copies for 61,000 tokens would take about 306 s, five times as long as the CPU.

> **Calculation.** From one token to a long prompt: One token, copying: 20.4 GB ÷ 64 GB/s = 319 ms; All experts once: 654 GB ÷ 64 GB/s = 10.2 s; 3,840 tokens: 3,840 × 8 ÷ 256 = 120 for each expert, and on the CPU 3,840 × 464 × 88 million operations ÷ 42.6 TFLOP/s = 3.7 s; 61,000 tokens: 1,906 for each expert, and on the CPU 58.5 s; Equal at 333 × 256 ÷ 8 = 10,650 tokens

> **Calculation.** The same prompt in pieces: 61,000 ÷ 2,048 = 30 passes; 30 × 10.2 s = 306 s

The size of the expert cancels in this comparison, because both paths grow with it. At the crossing, the number of tokens is the arithmetic of the CPU times the bytes for each parameter, divided by twice the bandwidth of the link. This shows how the result turns with other hardware:

| Change in the example                                | Tokens at which both paths are equal |
|:-----------------------------------------------------|-------------------------------------:|
| None                                                 |                                  333 |
| Link with 32 GB/s, as in the server of KTransformers |                                  666 |
| CPU with 3.6 TFLOP/s, without matrix instructions    |                                   28 |
| Weights in four bits, equal arithmetic               |                                  166 |

Calculated crossing for one expert. The value of 3.6 TFLOP/s is twice the 1.8 TFLOP/s that KTransformers’ developers measured for PyTorch on one processor with ordinary vector instructions [Chen et al. 2025 (KTransformers), Section 2.2 Advanced CPU Instructions]. [Calculation: The crossing with other hardware: Example: 42.6 TFLOP/s × 1 byte ÷ (2 × 64 GB/s) = 333 tokens; Slower link: 42.6 ÷ (2 × 32) = 666; Slower CPU: 3.6 ÷ (2 × 64) = 28; Four bits: 42.6 × 0.5 ÷ (2 × 64) = 166]

**To remember.** Estimate three numbers of your own server: the bandwidth of the link, the bandwidth of the host memory, and the arithmetic that the CPU reaches with your engine. The second divided by the first gives the advantage of the CPU for one token. The third divided by the first decides from how many tokens the copy is better. The arithmetic needs most care, because it depends strongly on the processor and the engine.

### Comparison with measurements

**Decode.** Wang et al. ran DeepSeek-R1, which has the structure of V3, in its original format of one byte on two EPYC processors and consumer GPUs. Their program for the experts read weights at up to 947 GB/s [Wang et al. 2026u, Section 3.4 AVX-512 FP8 GEMV Kernel, ‘3.4.2 Tiling and Scale-Block Optimizations’]. At this rate, the eight experts of a layer take 372 µs. The authors measured about 450 µs for the experts on the CPU and 350 µs for the attention on the GPU [Wang et al. 2026u, Section 3.3 Concurrency-Targeted Optimizations, ‘3.3.1 Dual-Batch Attention-MoE Overlap’]. The two follow one another, and together they explain the 21.5 tokens a second [Wang et al. 2026u, Section 4.3 Full-Precision Decode Performance] that one request with a short prompt received. The calculation thus covers four fifths of the time for the experts, but less than half of the whole step, because it omits the attention.

> **Calculation.** One layer in decode on the server of Wang et al: 8 × 44 MB ÷ 947 GB/s = 372 µs, and about 450 µs were measured; With attention: 58 × 450 µs + 61 × 350 µs = 47.4 ms, or 21.1 tokens a second

**Prefill.** At 42.6 TFLOP/s, the CPU would process 1,042 prompt tokens a second. According to Wang et al., KTransformers reaches over 500 at a prompt of 2,048 tokens [Wang et al. 2026u, Section 2.2 Motivations, ‘2.2.2 Prefill’], for weights in four bits. This is the rate of the whole prefill, including the work of the GPU, so the following estimate is low. If we count it as the arithmetic of the CPU, and if the CPU reached the same with weights of one byte, which is about half of our peak, the crossing would fall to about 160 tokens for each expert, or a prompt of 5,100 tokens. Wang et al. compute prompts of up to 4,000 tokens on the CPU and copy the weights for longer ones [Wang et al. 2026u, Section 4.2 Prefill Performance]. The order of magnitude agrees, although their CPU is a different one.

> **Calculation.** The crossing with a measured rate: One token: 464 experts × 88 million operations = 40.9 GFLOP; 42.6 TFLOP/s ÷ 40.9 GFLOP = 1,042 tokens a second; 500 tokens a second × 40.9 GFLOP = 20.4 TFLOP/s; 20.4 TFLOP/s ÷ (2 × 64 GB/s) = 160 tokens for each expert, × 32 = 5,110 tokens of a prompt

**One expert.** The developers of Ostinato measured the crossing itself, for DeepSeek-V4-Flash with weights in four bits on a server with older processors. Copying an expert took 0.535 ms, and the CPU needed 0.154 ms for reading it once and 0.046 ms for each token [Zhu and Guo 2026, Section 2.1 Three Paths for a Route]. From these times, our rule gives 12 tokens, or 8 if reading and computing do not overlap. In the measurement, the copy paid off from about 11 tokens [Zhu and Guo 2026, Section 2.1 Three Paths for a Route]. This confirms the form of the rule and not its prediction, because the times come from the same server. It also shows how far the crossing can move, from hundreds of tokens to about ten.

> **Calculation.** The crossing on the server of Ostinato: Reading and computing at the same time: 0.535 ÷ 0.046 = 11.6 tokens; One after the other: (0.535 − 0.154) ÷ 0.046 = 8.3 tokens

The calculation also omits the coordination of CPU and GPU. This time depends little on the size of the expert, so we expect it to matter more for small experts. With Qwen3-30B-A3B, whose 30 billion parameters are divided among 128 experts in every layer, the developers of Ferry compared their engine, which copies compressed weights, with KTransformers, which computes missing experts on the CPU. Both used weights in 16 bits and kept 32 of 128 experts of each layer on the GPU. Even with one request, the copying engine was faster, with 33.6 tokens a second compared with 9.5 and 8.5 for KTransformers on two different servers [Tang et al. 2026c, Table A1]. This compares two complete engines and not only the two paths. For the copying engine, most experts needed no copy: in a replay with one request, about 83% of the experts needed [Tang et al. 2026c, A.4 Sensitivity to LADL Hyperparameters] were already on the GPU. One of the two servers also gave KTransformers only 10 processor cores [Tang et al. 2026c, Section 7.2 Experimental Setup], although with one request it was the faster of the two. Experts that stayed on the GPU and were used again thus spared the copying engine most copies. The result does not show that a single copy is faster than the CPU. The paper gives no such share for KTransformers, which also kept experts on the GPU, so the causes of the difference cannot be separated. The result need not hold for DeepSeek-V3, of whose experts a GPU can keep only a small part.

**To remember.** Use the calculation to find out which path is worth testing for your lengths of input, and measure the crossing on your own server. Peak arithmetic of the CPU puts it at too many tokens. If most of the experts that are needed are already on the GPU, an engine that copies and keeps experts can be faster even for a single request.

### Four methods

**Keep useful experts on the GPU.** A free part of the GPU memory can hold experts that are used often or were used recently. An expert that is already there needs neither path. A copy that is too expensive for one token can also pay if the expert stays and is used again. In our example, this takes about seven uses of one token each. Eliseev and Mazur kept the most recently used experts of each layer, in an early study with Mixtral 8x7B. This model is much smaller than DeepSeek-V3, with 47 billion parameters [Eliseev and Mazur 2023, Section 4.2 Mixed MoE Quantization] and eight large experts in each layer.

**Guess the next experts.** The experts of a layer are known only when its router has seen the result of the previous layer. Until then the link is idle. Eliseev and Mazur therefore apply the router of the next layer early, to the state that the present layer received [Eliseev and Mazur 2023, Section 3.2 Speculative Expert Loading], and copy the one or two most likely experts in advance. A wrong guess costs time but does not change the output [Eliseev and Mazur 2023, Section 3.2 Speculative Expert Loading]. On a desktop GPU with 12 GB and experts in two bits, the speed for one request rose from 1.5 tokens a second without both measures [Eliseev and Mazur 2023, Table 2] to 2.1 with the kept experts [Eliseev and Mazur 2023, Table 2] and 2.3 with the guesses as well [Eliseev and Mazur 2023, Table 2].

**Compute on the CPU.** Fiddler, another early system tested on Mixtral, added the second path. It keeps popular experts on the GPU, measures the times of both paths in advance [Kamahori et al. 2024, Section 3.3 Algorithm], and decides for each missing expert by the number of its tokens [Kamahori et al. 2024, Section 3.2 Execution Strategies]. KTransformers applied the path to DeepSeek-V3. It computes all routed experts on the CPU, with one program for many tokens and another for few. Because CPU and GPU would otherwise hardly work at the same time, it can also deliver the results of some experts one layer late, so that the work of CPU and GPU overlaps. For V3 this gave 33% more tokens a second [Chen et al. 2025 (KTransformers), Section 1 Introduction]. It changes what the model computes, and the developers report a mean loss of accuracy of at most 0.5% [Chen et al. 2025 (KTransformers), Section 1 Introduction] in their tests. DeepSeek itself cites the system as an example of its model running on a server of about \$10,000 with a consumer GPU, at nearly 20 tokens a second [Zhao et al. 2025a, 2.2. Cost-Effectiveness of MoE Models, ‘2.2.2. Advantages for Personal Use and On-Premise…]. It does not state the number format or the length of the prompt. The price is from 2025. At the listings of November 2026, about \$42 for each GB (see Lecture 7.2 §4), host memory for 671 GB alone would cost about \$28,000.

> **Calculation.** Price of the host memory: 671 GB × \$42 = \$28,182

**Use both paths, by the length of the input.** The systems of 2026 no longer choose one path for everything, but they divide the work differently:

- *By phase.* Wang et al. compute the experts for answers on the CPU. For long prompts, they stream the experts of one layer after another to the GPU while it computes, and reach up to 1,200 prompt tokens a second [Wang et al. 2026u, Abstract] with one RTX 5090 and weights in one byte.
- *By the tokens of a turn.* Ostinato is made for agents, whose turns often add only a few hundred new tokens to a cached context. The popular experts on the GPU are always used there. Below 512 new tokens, the missing ones are computed on the CPU and no weights are copied [Zhu and Guo 2026, Section 3.3 Split Execution]. For more tokens, each missing expert is copied at most once [Zhu and Guo 2026, Section 3.3 Split Execution], and for one of the models a part of them still runs on the CPU.
- *By expert, in every layer.* HeteroMoE is made for offline work with 30 to 600 requests at once. It copies the experts with the most tokens and computes the others on the CPU at the same time. The number of copies is chosen so that the slower of the two sides finishes as early as possible [Xu et al. 2026g, 4.1. Design Requirements and Overview].

The last method corrects our calculation in one point. We compared two paths for one expert. If both paths work at the same time, a copy can pay below the crossing when many requests keep the CPU busy. This need not hold for short turns of one request.

Results with their conditions

All rows are measurements of the developers on their own systems. The factors cannot be compared between rows, since model, format, hardware, and baseline differ.

| System                  | Model and format                                                                              | Hardware                                               | Requests at once | Result and baseline                                                                                                                                                                                                                                                                                               |
|:------------------------|:----------------------------------------------------------------------------------------------|:-------------------------------------------------------|:-----------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Eliseev and Mazur, 2023 | Mixtral 8x7B, experts in 2 bits, attention in 4                                               | RTX 3060, 12 GB                                        | 1                | 2.3 tokens a second, compared with 0.9 if whole layers are loaded [Eliseev and Mazur 2023, Table 2]                                                                                                                                                                                                               |
| Fiddler, 2024           | Mixtral 8x7B, 16 bits                                                                         | GPUs with 24 and 48 GB                                 | 1                | 1.26 times the speed of llama.cpp [Kamahori et al. 2024, Section 4.2 Results]. For long prompts 1.07 times DeepSpeed-MII and 1.65 times the system of Eliseev and Mazur [Kamahori et al. 2024, Section 4.2 Results]                                                                                               |
| KTransformers, 2025     | DeepSeek-V3 and two smaller models, 16 bits                                                   | A100 with 40 GB, two Xeons with matrix instructions    | 1                | Decode without late results 2.42 to 4.09 times Fiddler and 1.25 to 1.76 times llama.cpp [Chen et al. 2025 (KTransformers), Section 6.2 End-to-end Performance]                                                                                                                                                    |
| Wang et al., 2026       | DeepSeek-R1, one byte                                                                         | One or two RTX 5090, two EPYC 9355                     | 1 and 2          | 21.5 tokens a second for one request and 33.6 for two together [Wang et al. 2026u, Section 4.3 Full-Precision Decode Performance]. KTransformers, with weights in four bits, reached 22.7 for one and 13.6 for each of two [Wang et al. 2026u, Section 4.3 Full-Precision Decode Performance] in their comparison |
| Ostinato, 2026          | DeepSeek-V4-Flash, 4 bits. The last result also includes GLM-5.3-Flash and Qwen3.8-Flash-Next | Up to four RTX 4090D, two Xeons of an older generation | 1                | Whole sessions of agents 1.36 to 2.83 times as fast as five baselines with default settings [Zhu and Guo 2026, Section 4.2 End-to-End Session Speed]. With the baselines adapted, 1.30 to 1.94 times for three models [Zhu and Guo 2026, Section 4.2 End-to-End Session Speed]                                    |
| HeteroMoE, 2026         | DeepSeek-R1, 4 bits                                                                           | One H100, EPYC 9654                                    | 30 to 600        | Throughput 1.45 to 4.40 times that of the best of five engines [Xu et al. 2026g, 6.2. End-to-End Performance, ‘6.2.1. H100 Platform with DeepSeek-R1’]                                                                                                                                                            |

**To remember.** Look at the baseline before the factor. Fiddler is 1.07 or 1.65 times as fast for the same long prompts, depending on the system beside it.

**To remember.** For a model as large as DeepSeek-V3, choose the method by the length of your inputs: the CPU for answers and short turns, copies for long prompts that are computed in one pass, or in pieces that give each expert more tokens than the crossing, and both together for large offline batches. An expert that is already on the GPU needs neither path, so test whether the memory that the caches leave free is better used for popular experts.

### Limits of the usual remedies

**Guessing saves little if the copy dominates.** A guess can hide only as much of the copy as there is computing to hide it behind. Madan et al. ran Qwen3-30B-A3B in 16 bits for one request, without experts kept on the GPU. On an A6000, copies took 84 to 88% of the time [Madan et al. 2026, Section 5.1 Decode Phase Prefetching, ‘5.1.2 On-Demand Loading Performance Breakdown’], so the guesses shortened the time for each token by only 9 to 14% [Madan et al. 2026, Section 5.1 Decode Phase Prefetching, ‘5.1.3 Comparing On-Demand Loading Vs. Prefetching’], and on two stronger GPUs, with one other and larger model on each, by at most 5 to 8% [Madan et al. 2026, Section 5.1 Decode Phase Prefetching, ‘5.1.3 Comparing On-Demand Loading Vs. Prefetching’]. Their method also computes the guessed experts even when the guess is wrong. For Qwen3-30B-A3B, the mean accuracy over six tests fell with the simplest guesses from 0.82 [Madan et al. 2026, Table 1] to 0.64 [Madan et al. 2026, Table 1], and with the best of their three methods to 0.77 [Madan et al. 2026, Table 1]. In contrast, the two GPT-OSS models kept their accuracy on most tasks [Madan et al. 2026, Section 4.1 Prefetched Experts on Task Accuracy].

**Guessing and keeping compete.** The experts that are easy to guess are often those that are already on the GPU. Yu et al. replayed eight simultaneous requests to Qwen3.6-35B-A3B. A store with 30% of all experts already held 54% of those needed next [Yu et al. 2026e, Section 2.4 Caching Reduces Prefetch Precision], and the guesses for the remaining ones became less precise as the store grew. In a measurement with Gemma4-26B-A4B, where missing experts came from a disk, 51 to 64% of the experts copied in advance were not used [Yu et al. 2026e, Section 5.3 Where the Speedup Comes From]. Guessing was still not useless there. The engines with guesses were faster than llama.cpp without them in almost all settings [Yu et al. 2026e, Section 5.2 End-to-End Performance, ‘5.2.1 Number of Concurrent Requests’], but slower than the authors’ own system, which lets one request compute while another waits for its experts.

**A larger batch needs more experts.** In a large service, more requests share the reading of an expert. With few requests, they mostly choose different ones. If the choices were even, eight requests to DeepSeek-V3 would need 57 experts in a layer, seven times as many as one request, so the CPU would produce only about 1.1 times as many tokens in the same time if reading were its only cost. Engines can gain more, probably because requests also share the attention, the coordination, and popular experts. In the test of Ferry’s developers with Qwen3-30B-A3B, KTransformers rose on a server with Xeon processors from 8.5 tokens a second for one request to 25.1 for eight [Tang et al. 2026c, Table A1], and on one with EPYC processors only from 9.5 to 14.3. Ferry’s developers explain the difference by wider vector instructions for 16-bit numbers and a faster host memory [Tang et al. 2026c, A.1 CPU–GPU Hybrid Execution]. For experts that are kept on the GPU, a larger batch can even be harmful. In a replay with the same model, with room for 32 experts in each layer and the rule of keeping the most recently used, the share of experts found on the GPU fell from 51% at four requests to almost zero at eight [Tang et al. 2026c, Section 2.2 Motivation, ‘2.2.1 Cache Thrashing and Frozen Residency’], because the experts displaced each other. Whether this happens depends on the number of experts and on the room for them. On a GPU with room for 64 experts in each layer, Ferry’s throughput for Qwen3 rose with the batch [Tang et al. 2026c, Section 7.3 End-to-End Performance]. Mixtral has only eight in each layer, and there the same engine gained a factor of 7.8 from 1 to 32 requests, compared with 1.2 for Qwen3 [Tang et al. 2026c, Section 7.3 End-to-End Performance]. Batches become useful again when they are large enough for every expert to receive many tokens, as in the offline work of HeteroMoE, or when the attention of one request is computed during the experts of another.

> **Calculation.** Eight requests in one step: Needed: (1 − 0.969⁸) × 256 = 57 experts, compared with 8 for one request; 57 ÷ 8 = 7.2 times the reading for 8 times the tokens; 8 ÷ 7.2 = 1.1 times the rate

**Popularity depends on the model and the requests.** Keeping popular experts helps only if the choices are uneven. In Mixtral they were nearly even. The most popular 56 of 256 experts covered 25.2% of the choices, and a random selection 21.9% [Kamahori et al. 2024, Appendix C Expert Popularity]. In short turns of coding agents, half of the experts of DeepSeek-V4-Flash, measured in bytes, covered 85% of the choices [Zhu and Guo 2026, Section 2.2 Agent Turns: Two Phases and Three Facts], while 39% of GLM-5.3-Flash covered only 50% [Zhu and Guo 2026, Section 2.2 Agent Turns: Two Phases and Three Facts]. With GLM-5.3-Flash, an engine that places whole layers on the GPU, with adapted settings, answered all 290 short turns sooner than Ostinato [Zhu and Guo 2026, Section 4.4 When Residency Governs and Decode Graph Enablement]. The medians differed by 0.1 to 0.3 seconds. Over whole sessions, Ostinato was still faster than this engine [Zhu and Guo 2026, Section 4.4 When Residency Governs and Decode Graph Enablement]. The popular experts can also change with the task. In the most unequal of the compared pairs of data sets, the ten most used experts of DeepSeek-R1 for mathematical problems and for general prompts had only about 13% in common [Xu et al. 2026g, 3.1. Activation Varies with Workload and Input].

**To remember.** Test one remedy at a time and then together, with your own requests. Guesses, kept experts, and batches compete for the same link and the same memory, so their separate gains need not add up.

Experts on disks, and memory shared by CPU and GPU

Two other machines change the question of this section, because one has a further and slower level of memory and the other has no link.

**Disks.** If the host memory is too small as well, experts are read from fast disks. SSD-LLaMA was tested with one disk of up to 9 GiB/s [Liang et al. 2026, 5.1. Methodology]. At this rate, one expert of DeepSeek-V3 takes 4.6 ms, more than six times as long as over our link. The reading then decides the speed, and the question of CPU or GPU becomes secondary. With an RTX 5090 and 32 GB of host memory, Kimi-K2.7-Code, a model with a trillion parameters in four bits, produced 1.03 tokens a second [Liang et al. 2026, 5.4. Micro Benchmark]. On this consumer CPU, no share of experts computed there was better than computing all on the GPU [Liang et al. 2026, 4.3. Balancing CPU and GPU Expert Computation], as the developers found with DeepSeek-V4-Flash.

> **Calculation.** One expert from a disk: 9 GiB/s = 9.66 GB/s; 44 MB ÷ 9.66 GB/s = 4.6 ms

**Shared memory.** In a DGX Spark, CPU and GPU use the same 128 GB of memory. Nishiuchi and Ohta measured that both together read 223 to 229 GB/s, as much as the GPU alone [Nishiuchi and Ohta 2026, IV The GB10’s Memory Paths, ‘CPU and GPU do not add up’]. An expert on the CPU therefore takes bandwidth away from the GPU, and a copy would only waste memory. They compute all experts on the GPU, in place, and read the missing ones from a disk. Qwen3.8-Flash-Next, 188 GB in eight bits, produced 17.6 tokens a second with 60% of the experts in memory, and 30.0 with multi-token prediction [Nishiuchi and Ohta 2026, Abstract], for one request. The engine on which the work is based reached 10.2 and 11.6 in its fastest exact setting [Nishiuchi and Ohta 2026, Abstract] with similar memory.

**To remember.** Find the slowest path that an expert has to take. Only if it is the link between host and GPU does the choice between copying and the CPU matter.

### When this way is sensible

The comparison with the service of §4 and §5 shows the price. Each H800 of DeepSeek’s decode pool produced about 1,850 tokens a second, divided among some 88 users. The server of Wang et al. produced 33.6 tokens a second for two requests. One GPU of this pool thus delivered about 55 times as many tokens as the whole server, or about 32 times if the GPUs for prefill are counted as well (§4). Each user of the service still received about 21 tokens a second, compared with 17 for each of the two on the single server. The two cases use different hardware.

> **Calculation.** Output of a GPU in a service and of one server: Decode pool alone: 1,850 ÷ 33.6 = 55; Both pools: 1,072 ÷ 33.6 = 32

| Situation                                                    | Experts in host memory                                                                                         | Reason                                                                                                                                                                              |
|:-------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| One user or a few, and data that must not leave the building | Sensible                                                                                                       | The speed for one user reached about 20 tokens a second with weights in one byte and a host memory of about 950 GB/s, and is lower with a slower memory. No second server is needed |
| Little money, and a model that fits into the host memory     | Sensible if the host memory is there or affordable                                                             | For DeepSeek-V3 in one byte, the GPU holds only about 17 GB and the caches, but the host memory has its price                                                                       |
| Long new prompts in most requests                            | Only with copies for the prompts, in one pass or in pieces that give each expert more tokens than the crossing | On the CPU alone, 61,000 tokens take about a minute even at peak rates                                                                                                              |
| Large offline batches on one existing server                 | Possible, to be measured                                                                                       | CPU and GPU can share the experts, and no user waits for the next token                                                                                                             |
| Many users at once, with limits for the latency              | Not sensible                                                                                                   | More requests need more experts in each step, and the host memory is already the limit. Spread the experts over GPUs (§5)                                                           |

Our conclusions from the calculation and the measurements above. Speeds refer to servers with two processors and many memory channels.

If a smaller model that fits completely into the GPU solves the task equally well, it is the simpler choice, and no expert has to be moved.

**To remember.** If most experts stay outside the GPU, buy memory bandwidth of the host first for answers, and a fast link and GPU for long prompts. If a little more GPU memory would hold most of the experts that are used, compare this purchase first. If you expect more than a few users at the same time, plan for enough GPU memory from the beginning.

## 8. Summary

**In short.** Two pools remove the disturbance between prompts and answers and allow each phase its own configuration. They give up idle arithmetic, need a transfer, and have to be kept in proportion. Whether they pay depends on the limits, the requests, and the overhead of the engine, and has to be measured.

- **One pool.** Whole prompts stop all answers. Pieces use idle arithmetic and avoid the pauses, but the first token comes later. With few running answers, the prompts are almost free.
- **The transfer.** For the example it takes 6 ms, or 5% of the prefill, and delays the second token. It becomes important on slow networks and for prompts that are mostly cached.
- **When it pays.** At peak rates and 20 ms for each token, a request costs 1.57 GPU-seconds with whole prompts, 0.82 with ideal pieces, and 0.97 with two pools. Other limits change the distance, and a fixed additional time for each step can reverse the order of the last two. DistServe measured an advantage of two pools over an early engine with pieces, and in the study on PD Next the order of one pool and plain two pools changed between two tests. The calculation shows on what the choice depends, and a measurement has to decide.
- **The pools.** Their proportion is the ratio of the GPU-seconds of the phases. If the mix changes, one pool can be full while the other is idle.
- **Wide groups.** Width reduces the reading of experts and increases the exchange. It helps much more if the exchange is hidden behind other work. In the example of DeepSeek-V3, caches and exchange take most of the step.
- **Two widths.** Prefill works best in the smallest group that holds the model, decode in a wide one. For large models with experts, this is a separate reason for two pools.
- **The search.** Calculate, simulate, and measure in this order, and distrust predictions near full load.
- **Experts outside the GPU.** One server with few requests can keep the experts in the host memory. In the example, computing a missing expert on the CPU is faster up to about 330 tokens at peak rates, and copying it beyond. With measured rates and other servers the limit was much lower, about 11 tokens in one case. For long prompts, copying pays only if each expert receives more tokens in one pass than the limit of the server in use, so a prompt must not be computed in pieces that are too small. In one test with a small model, two engines kept equally many experts on the GPU, and the one that copied the missing experts was faster than the one that computed them on the CPU, even for one request.

## 9. Open questions

- **How good is one pool today?** Pieces of prompts have improved since the first comparisons. We know no independent comparison with equal tuning, one current model, and more than a few servers.
- **Can both advantages be combined?** Mixed pools, decisions for each request, and systems that share caches between the phases try to use idle arithmetic without disturbing answers. The results so far come from their developers.
- **Does prefill remain large?** If agents reuse more than nine tenths of their prompts, little computing is left to separate, and moving and storing caches becomes the main task (see Lecture 7.2).
- **How should a wide group survive a fault?** Groups that continue with fewer GPUs exist as prototypes. How often this is needed in service has not been published.

## 10. Check yourself

Use the values of the Background, and for DeepSeek-V3 those of §5 and §7.

**Explain**

1.  Why can one pool with pieces need fewer GPU-seconds than two pools, although two pools never interrupt an answer? What can reverse the order?
2.  Why does a wide group help decode more than prefill?

**Estimate**

3.  The prompts of the example become half as long (1,920 tokens), and the answers keep 512 tokens. The mean context is then 2,176 tokens, and 179 answers fit into a step of 20 ms. How many GPU-seconds does a request need in two pools? What is the proportion of the pools?
4.  A group of 64 H800s serves DeepSeek-V3 with 32 requests on each GPU and contexts of 4,989 tokens. Estimate the four parts of a step, without overlap and with servers of eight GPUs.

**Diagnose**

5.  In a service with two pools, the first token arrives after 200 ms and the second 900 ms later. All further intervals last 20 ms. Name two possible causes, and a measurement that separates them.
6.  After an update of the application, users wait longer for the first token. The decode pool is busy only 45% of the time. What has probably changed, and what do you do?

**Decide**

7.  A company serves the example model on eight GPUs to 20 users at a time. Its engine computes prompts in pieces. A colleague proposes two pools, because a paper reports 4.6 times as many requests. What do you answer?
8.  A planner proposes a configuration for a load at which the prefill replicas are busy 95% of the time. It predicts that the limit for the first token is just met. What do you request before you accept it?
9.  A laboratory wants to run DeepSeek-V3 in one byte for one user on a server with 800 GB of host memory. The host memory has 200 GB/s, the CPU reaches 10 TFLOP/s, and the link has 32 GB/s. For how many tokens is it better to compute a missing expert on the CPU? Which path do you choose for the answers, and which for documents of 20,000 tokens that are computed in one pass?

Answers

1.  In a decode step, the GPUs read weights and caches, and most of their arithmetic is idle. Pieces of prompts use it. In two pools it stays idle, and every prompt needs separate GPU time. A fixed additional time in every step can reverse the order, because the larger batches of a decode pool share it among more requests (§1, §3).
2.  In decode, each GPU contributes one token for each request, so an expert receives few tokens unless many GPUs send theirs. In prefill, thousands of tokens arrive from each GPU, and the experts are limited by arithmetic in any group (§5).
3.  Prefill: 1,920 × 35.4 µs = 68 ms on four GPUs, or 0.27 GPU-seconds. Decode: 4 × 511 × 20 ms ÷ 179 = 0.23 GPU-seconds. Together 0.50. The proportion is 0.27 ÷ 0.23, or about 1.2 to 1, for example 6 prefill and 5 decode replicas.
4.  Own weights 4.8 ms, as before. Caches: 32 × 4,989 × 70,272 bytes ÷ 3.35 TB/s = 3.3 ms. Experts: 256 ÷ 64 = 4 for each GPU, twice as many as in the example, so 3.0 ms for the reading, which exceeds the computing. Exchange: 32 × 8 × 56/64 × 7,168 × 3 bytes × 58 ÷ 50 GB/s = 5.6 ms. The sum is 16.8 ms.
5.  The transfer is slow, or the request waits for a place in the decode pool. Compare the time of the transfer itself with the time between its end and the first decode step. A slow transfer may have many small blocks or a slow link (§2).
6.  The prompts have become longer, or less of them is found in the cache, so the prefill pool has a queue. Compare the number of tokens that are not cached with that before the update. Then move replicas to the prefill pool, or restore the common beginning of the prompts (§4).
7.  The factor was measured against an engine of 2023 that computed whole prompts, with other models and 32 GPUs. For chat requests, the paper also reports 1.6 to 7.4 times against an early engine with pieces, measured by the developers of the separated system, so the proposal cannot be dismissed. Our calculation speaks for one pool, since 10 answers in each of two replicas leave enough idle arithmetic for the prompts, but it omits the overhead of the engine. Measure the longest interval and the first token of the present service. If they miss the limits, compare both designs on the eight GPUs with the company’s own requests (§3).
8.  At 95%, a small error in the duration of the prefill changes the wait by a multiple. Request the load at which the tool was tested, and its error there for the TTFT. Then measure with an open loop, or add prefill replicas until the pool is busy at most about 80% of the time (§4, §6).
9.  Copying takes 44 MB ÷ 32 GB/s = 1.38 ms. The CPU reads the expert in 0.22 ms and computes 8.8 µs for each token, so both paths are equal at 156 tokens, or a prompt of about 5,000 tokens. For answers, choose the CPU. Its reading takes 102 ms for each token, so at most about ten tokens a second are possible. In a document of 20,000 tokens, each expert receives 625 on average. The CPU would need 82 s, and copying all experts once takes 20 s, so copy them. In pieces of 2,048 tokens, the experts would be copied ten times, and the CPU would be faster. The 82 s and the 20 s are lower bounds, so measure the crossing with the chosen engine (§7).

## 11. Limits of the evidence

**The calculations are bounds.** They contain peak rates, equal requests, and even arrivals, and they omit the communication inside a replica. Measured steps can be several times as long. The comparison of designs in §3 depends on how real steps differ from the bound. A common factor preserves the order if the limits are relaxed by the same factor. A fixed additional time for each step can reverse it. No source read here says which of the two is closer to a real engine.

**The advantage of ideal pieces is probably too large.** Their overhead, bursts, and safety margins all act against one pool. The break-even point of 19% holds only at 20 ms and at peak rates.

**Most comparisons come from developers.** They chose the baseline and its settings. The oldest compare with engines that did not divide prompts.

**DeepSeek’s numbers describe one day of one operator.** They cannot be checked from outside. The sizes of the pools are our inference, which rests on the agreement of two sums.

**The crossing in §7 is an estimate for one example, and not a bound.** A slower CPU than assumed moves it down, and a slower link moves it up. The estimate combines the measured peak rates of one server with the link of another, assumes even choices of the router, and compares the two paths for one expert alone. The measurements come from the developers of each system, and many of them from preprints of 2026. Results on Mixtral and on models with about 30 billion parameters need not hold for models with hundreds of billions.

**Our model of a wide group was compared with one service only.** It assumes even loads and no latency, and several of its conditions, such as multi-token prediction, are not stated in the source.

Evidence for the main statements

| Statement                                     | Source                                                   | Kind of source                                                     | Year       |
|:----------------------------------------------|:---------------------------------------------------------|:-------------------------------------------------------------------|:-----------|
| Disturbance, and the first gains of two pools | Zhong et al., DistServe                                  | conference paper of the developers                                 | 2024       |
| Overhead of pieces                            | Agrawal et al., Sarathi-Serve                            | conference paper of the developers of pieces                       | 2024       |
| Overlapped transfer, proportions of pools     | Patel et al., Splitwise                                  | conference paper, measurements and simulation                      | 2023       |
| Service with recorded requests, overload      | Qin et al., Mooncake                                     | paper of an operator                                               | 2024       |
| Exchange of the order with the limits         | Yuan et al., quoting TaiChi                              | preprint, simulation                                               | 2026       |
| Totals of one day, widths                     | DeepSeek                                                 | statement of an operator                                           | 2025       |
| Recommendations for widths and scaling        | DeepSeek, DeepInfer                                      | documentation of the developers                                    | 2026       |
| Limit of the network alone                    | Zhao et al., DeepSeek                                    | conference paper, calculation                                      | 2025       |
| Rates of the exchange, benchmark table        | Zuo et al., CloudMatrix384                               | preprint of a vendor of other hardware                             | 2025       |
| Steps for widths of 4 to 32                   | vLLM project                                             | report of the developers                                           | 2026       |
| Rack against servers, agent requests          | SemiAnalysis                                             | analysts                                                           | 2026       |
| Keeping and guessing experts                  | Eliseev and Mazur; Madan et al.; Yu et al.               | preprints, measurements of the developers, in part replayed traces | 2023, 2026 |
| Experts on the CPU                            | Kamahori et al., Fiddler; Chen et al., KTransformers     | paper on arXiv and conference paper of the developers              | 2024, 2025 |
| Both paths by length or by expert             | Wang et al.; Zhu and Guo, Ostinato; Xu et al., HeteroMoE | conference paper and preprints of the developers                   | 2026       |
| Batches and kept experts                      | Tang et al., Ferry                                       | preprint of the developers                                         | 2026       |
| Disks and shared memory                       | Liang et al.; Nishiuchi and Ohta                         | preprints of the developers                                        | 2026       |
| Errors of planners                            | Vidur, AIConfigurator, BLIS                              | papers of the developers                                           | 2024, 2026 |

## Further reading

- Zhong et al., *DistServe* (2024), sections 2 and 3: the reasons for two pools, and the choice of the parallelism for each (Zhong et al. 2024).
- Patel et al., *Splitwise* (2023), sections 3 to 6: measured requests of two services, the overlapped transfer, and the design of clusters (Patel et al. 2023).
- Agrawal et al., *Sarathi-Serve* (2024), sections 3 to 5: the strongest case for one pool (Agrawal et al. 2024b).
- DeepSeek, *DeepSeek-V3/R1 Inference System Overview* (2025): two pages with widths, overlap, and the totals of a day (DeepSeek 2025, inference system overview).
- Zhao et al., *Insights into DeepSeek-V3* (2025), section 2.3: the limit that the network sets to the speed of answers (Zhao et al. 2025a).
- vLLM project, *DeepSeek-V4.1-Flash with P/D and Wide-EP* (October 2026): what had to be repaired before a wide group was faster (Serving DeepSeek-V4.1-Flash at Scale: vLLM Matches DeepInfer).
- Agrawal et al., *Vidur* (2024), sections 4 and 7: how a serving system is simulated, and where the prediction fails (Agrawal et al. 2024a).
- Kamahori et al., *Fiddler* (2024), section 3: the choice between copying an expert and computing it on the CPU, in its simplest form (Kamahori et al. 2024).
- Wang et al., *Achieving Cloud-Grade SLOs for Local Mixture-of-Experts Inference* (2026), sections 2 and 3: why prompts and answers need different paths on one server (Wang et al. 2026u).

## References

- AgentX - InferenceXv3: Does the CUDA Moat Hold Up in Agentic. AgentX - InferenceXv3: Does the CUDA Moat Hold Up in Agentic Inferencing?. https://inferencex.semianalysis.com/blog/agentx-inferencexv3-does-cuda-moat
- Agrawal et al. 2024a. Vidur: A Large-Scale Simulation Framework For LLM Inference. https://arxiv.org/abs/2405.05465
- Agrawal et al. 2024b. Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve. https://arxiv.org/abs/2403.02310
- Chen et al. 2025 (KTransformers). KTransformers: Unleashing the Full Potential of CPU/GPU Hybrid Inference for MoE Models. https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf
- DeepSeek 2025, inference system overview. deepseek-ai/open-infra-index: 202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md. https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md
- deepseek-ai/DeepInfer: doc/inference_deployment_qa.md. deepseek-ai/DeepInfer: doc/inference_deployment_qa.md. https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md
- Eliseev and Mazur 2023. Fast Inference of Mixture-of-Experts Language Models with Offloading. https://arxiv.org/abs/2312.17238
- Guhathakurta et al. 2026. Simulate Before You Scale: High-Fidelity LLM Inference Planning Without GPUs. https://arxiv.org/abs/2610.14255
- How NVIDIA Groq 3 LPX Unlocks Ultrafast Interactivity at Lon. How NVIDIA Groq 3 LPX Unlocks Ultrafast Interactivity at Long Context on NVIDIA Vera Rubin. https://developer.nvidia.com/blog/how-nvidia-groq-3-lpx-unlocks-ultrafast-interactivity-at-long-context-on-nvidia-vera-rubin
- Hu et al. 2024d. Inference without Interference: Disaggregate LLM Inference for Mixed Downstream Workloads. https://arxiv.org/abs/2401.11181
- Jiang et al. 2026d. Refit: Model- and Workload-Driven Reconfiguration of Cross-Vendor Clusters for Cost-Efficient LLM Serving. https://arxiv.org/abs/2612.15982
- Kamahori et al. 2024. Fiddler: CPU-GPU Orchestration for Fast Inference of Mixture-of-Experts Models. https://arxiv.org/abs/2402.07033
- Liang et al. 2026. SSD-LLaMA: SSD-Native Inference for Trillion-Parameter MoE at 1+ Token/s on a Consumer PC. https://arxiv.org/abs/2609.18110
- Liu et al. 2026l. Agentic Coding in the Wild: Characterizing GitHub Copilot Traces at Production Scale. https://arxiv.org/abs/2608.00101
- Madan et al. 2026. Speculating Experts Accelerates Inference for Mixture-of-Experts. https://arxiv.org/abs/2603.19289
- Nishiuchi and Ohta 2026. Expert Tiering on Unified Memory: Running a 188 GB Mixture-of-Experts Model on a 128 GB GPU Workstation. https://arxiv.org/abs/2612.15161
- Patel et al. 2023. Splitwise: Efficient generative LLM inference using phase splitting. https://arxiv.org/abs/2311.18677
- Qin et al. 2024. Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving. https://arxiv.org/abs/2407.00079
- Qin et al. 2026c. Prefill-as-a-Service: KVCache of Next-Generation Models Could Go Cross-Datacenter. https://arxiv.org/abs/2604.15039
- Qiu et al. 2026b. AFD-Ledger: Deployment Provisioning for Attention--FFN Disaggregation. https://arxiv.org/abs/2608.04502
- SemiAnalysis 2026, InferenceX GB200 NVL72 vs B200. GB200 NVL72 vs B200 on DeepSeek R1 670B: Up to 4.4x Throughput per GPU at 125 tok/s/user. https://inferencex.semianalysis.com/blog/gb200-nvl72-vs-b200-disagg-deepseek-r1-fp4-dynamo-trt
- Serving DeepSeek-V4.1-Flash at Scale: vLLM Matches DeepInfer. Serving DeepSeek-V4.1-Flash at Scale: vLLM Matches DeepInfer and Scales to GB300 NVL72. https://vllm.ai/blog/2026-10-23-deepseek-v41-flash-pd-wide-ep
- Tang et al. 2026c. Ferry: Coordinated Expert Movement in Lossless Batched MoE Offloading. https://arxiv.org/abs/2612.14885
- Wang et al. 2026u. Achieving Cloud-Grade SLOs for Local Mixture-of-Experts Inference through CPU-GPU Hybrid Design. https://arxiv.org/abs/2606.10493
- Wu et al. 2026c. DualPath: Breaking the Storage Bandwidth Bottleneck in Agentic LLM Inference. https://arxiv.org/abs/2602.21548
- Xu et al. 2026b. AIConfigurator: Lightning-Fast Configuration Optimization for Multi-Framework LLM Serving. https://arxiv.org/abs/2601.06288
- Xu et al. 2026g. Activation-Aware Balancing of Fused CPU and GPU Expert Execution for Offline MoE Inference. https://arxiv.org/abs/2611.40668
- Yin et al. 2026c. PD Next: Reconciling Prefill and Decode for High-Goodput Sparse-Attention MoE Serving. https://arxiv.org/abs/2612.26609
- Yu et al. 2026e. Accelerating Offloading-Based MoE Inference by Interleaving Concurrent Requests. https://arxiv.org/abs/2611.04794
- Yuan et al. 2026a. DolphinRouting: Cluster-Level Binary Routing for Disaggregated LLM Inference Serving. https://arxiv.org/abs/2610.40292
- Zhao et al. 2025a. Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures. https://arxiv.org/abs/2505.09343
- Zhong et al. 2024. DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving. https://arxiv.org/abs/2401.09670
- Zhu and Guo 2026. Ostinato: Low-Latency CPU-GPU MoE Inference for Local Agents. https://arxiv.org/abs/2611.11533
- Zuo et al. 2025. Serving Large Language Models on Huawei CloudMatrix384. https://arxiv.org/abs/2506.12708
