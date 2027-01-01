# The serving engine

Source: https://xserban.github.io/folia/frontier-systems/posts/f7-serving-engine/ · Version 0.26 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Patel et al. 2023, III Characterization], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains what happens to a request from its arrival to the last token of its answer, and how a serving engine processes many requests together. This lecture builds on 1.1, which introduces the key-value cache and the time of a step. Lecture 7.2 continues with the memory for the caches, and 7.3 with separate machines for the two phases.*

## Introduction

A chat model with 70 billion parameters runs on four H100 GPUs. A single user sends a prompt, and the answer appears word by word, faster than anyone can read it. While the model writes, the four GPUs use less than one percent of their arithmetic. If 133 other users are served at the same time, the answer arrives more slowly, but by our calculation the operator pays only about one twenty-fourth as much for it. Every service that offers a large model depends on this exchange between the cost of a token and the speed at which a user receives it.

The program that manages the exchange is the *serving engine*. It accepts requests, decides at every moment which of them the model works on, allocates the memory for their intermediate results, and returns the tokens. Lecture 0.2 §2 described the serving fleet, in which every replica of a model has such an engine, and Lecture 1.3 §6 placed the engine among the other programs that run a model. This lecture examines what happens inside it.

**Running example.** The model is the dense one of Lecture 1.1, with 70 billion parameters in two bytes each, or 140 GB. It is distributed over four H100s. One user sends a prompt of 3,840 tokens, for instance a question about a report of several pages, and receives an answer of 512 tokens. We follow this request through the whole lecture, first alone and then together with others. The model, the lengths, and the number of GPUs are assumptions. The resulting times are calculated and not measured, and in two published cases, measured steps were about five times as long with only a few requests (§2).

**Outline.** The background describes the example and the work of an engine. §1 follows the request from its arrival to its last token while the GPUs have nothing else to do. §2 places the same request in a batch with others and calculates what the operator gains and the user loses. §3 defines the latency objectives of a service and explains how they are measured. §4 treats scheduling, in particular what happens to all other answers when a long prompt arrives. §5 describes the work of the CPU between two steps, §6 the allocation of memory, and §7 answers in a fixed format. §8 shows how published comparisons of engines can be read.

**To remember.** A serving engine lets many requests share one copy of a model. Sharing makes each token cheaper for the operator and slower for the user, and the engine has to keep both within limits.

## Background: the example and the engine

**In short.** A request is answered in two phases. The prompt is processed at once, and then the answer is produced token by token. An engine repeats one step of the model again and again and decides before each step which requests take part in it.

Lecture 1.1 introduced tokens, the two phases of an answer, and the key-value cache. The following paragraphs repeat only what the calculations need, and add the words for the parts of a service.

### What is given

In prefill, the model processes all tokens of the prompt in one pass and produces the first token of the answer. In decode, it produces the remaining tokens one after another, with one pass for each. The keys and values of all earlier tokens are kept in the key-value cache, so that they need not be computed again. Three quantities determine the time of a pass:

- **Operations.** Each token that passes through the layers needs about 140 billion operations, two for each parameter.
- **Weights.** Each pass reads the 140 GB of weights once, regardless of the number of tokens in it.
- **Cache.** In the example, each earlier token has left 327,680 bytes in the cache, and a decode step reads all of them.

One H100 (SXM5, as in Lecture 1.1) delivers at most 989 trillion operations a second (989 TFLOP/s) on 16-bit numbers and reads at most 3.35 TB a second from its memory of 80 GB. The four GPUs divide the weights and the caches evenly among them, as in Lecture 4.2 §1.

We estimate the time of a step in the same way as Lecture 1.1 §2. The layers take the larger of two times, for the operations and for reading the weights. The time to read the caches is added, because the attention operation follows the matrix products and does not overlap with them. The result is a *lower bound* for a program that executes the operations in this order. It omits the communication between the GPUs, the work of the CPU, and all pauses, and it assumes that the hardware reaches its peak rates. It also omits the arithmetic of attention, which adds less than a tenth for a complete prompt of this lecture. §2 compares such bounds with two measurements.

### What an engine does

A *replica* is one copy of the model with the accelerators on which it runs and one engine. The engine keeps a list of waiting requests and a list of running ones. It repeats a loop. It selects the requests for the next step, passes their tokens to the GPUs, receives one new token for each request whose prompt is complete, and returns these tokens to the users. One pass of this loop is a *step*. The literature also calls it an iteration. All requests that advance in the same step form the *batch*.

A large service has many replicas. The program that chooses a replica for each request is the control plane, and Lecture 7.6 treats it. Here there is only one replica.

**To remember.** Each step reads all weights once, whether it produces one token or a hundred. The engine decides at every step which requests share this reading.

## 1. One request alone

**In short.** Alone on four GPUs, the example request can receive its first token after 136 ms and then one token every 10.5 ms, about 5.5 seconds in all. These are calculated lower bounds, and a real engine is slower (§2). The first token is limited by arithmetic and the others by the bandwidth of the memory. The GPUs are reserved the whole time, but almost none of their arithmetic is used.

The replica is idle when the request arrives, so nothing delays it. This case gives the shortest times that a user can expect, and the highest cost that an operator can incur.

### From the text to the first token

The request arrives as text. The engine applies the template of the chat, converts the text into tokens on the CPU, and enters the request in the list of waiting requests. As no other request is running, it allocates memory for the cache of the prompt and starts the prefill at once.

The prompt has 3,840 tokens, and all of them can be processed in the same pass because all are known. The pass needs 538 trillion operations, which take four H100s at least 136 ms. This is a lower bound, like all calculated times that follow (§2). Reading the weights takes only 10.45 ms and happens during this time. The arithmetic is therefore the limit.

> **Calculation.** The prompt: 3,840 tokens × 140 GFLOP = 538 TFLOP; Four H100s: 4 × 989 = 3,956 TFLOP/s; 538 ÷ 3,956 = 136 ms

At the end of the pass, the model has a probability for each token of its vocabulary at the last position of the prompt. The engine selects one according to the settings of the request. This is the first token of the answer. It is converted back into text and sent to the user, who has seen nothing until now.

**To remember.** The first token requires the computation of the complete prompt. On an idle replica, its delay grows in proportion to the length of the prompt.

### One token after another

The second token cannot be computed together with the first, since the first is part of its input. Each further token therefore needs a pass of its own.

A pass for a single token needs very few operations. But it has to read all 140 GB of weights, which takes four GPUs 10.45 ms. The cache grows from 3,840 to 4,352 tokens while the answer is written, with an average of 4,096. Reading it adds 0.10 ms. One token takes at least 10.55 ms, so the user receives at most 95 tokens a second. The remaining 511 tokens take 5.4 s, and the whole request 5.5 s.

> **Calculation.** One token of the answer, alone: Weights: 140 GB ÷ (4 × 3.35 TB/s) = 10.45 ms; Cache: 4,096 × 327,680 bytes = 1.34 GB, ÷ 13.4 TB/s = 0.10 ms; Together 10.55 ms, or 95 tokens a second

> **Calculation.** The whole request, alone: 511 further tokens × 10.55 ms = 5.39 s; With the prompt: 0.14 + 5.39 = 5.53 s; × 4 GPUs = 22 GPU-seconds

Figure 1 shows the course of this request and compares it with one that shares the replica. The prompt has more than seven times as many tokens as the answer, but it accounts for only 2% of the time. The model stops when it produces a special token for the end of the answer, or when the limit set in the request is reached. The engine then releases the memory of the request.

**Figure 1.** The example request on four H100s, alone and with others. The upper part shows the first 400 ms, with one mark for each token of the answer. The lower part shows the whole duration. The first token is equally late in both cases, but the later ones are further apart in the batch. *Try:* raise the number of other requests and compare the duration with the cost of the request. *Simplified:* all requests of the batch are of equal length and have already finished their prompts, no request arrives later, and all times are lower bounds. In two published cases, measured steps for few requests were about five times as long (§2).

**To remember.** In decode, each token requires that all weights are read once. A single answer is therefore limited by the bandwidth of the memory and not by arithmetic.

### What the request costs

The request occupies four GPUs for 5.5 seconds, or 22 GPU-seconds. During decode it uses only 0.34% of the arithmetic that is available.

> **Calculation.** Use of the arithmetic in decode: Available in one step: 3,956 TFLOP/s × 10.55 ms = 41.7 TFLOP; Used: 0.14 TFLOP, or 0.34%

The operator pays for the GPUs by the hour, regardless of how much they compute. More GPUs for the same request would not lower its cost. With eight of them the weights are read in half the time, but twice as many GPUs are occupied. The unused arithmetic can only be used by the tokens of other requests, which need the same weights at the same moment.

**To remember.** A request that has a replica to itself is fast and expensive. It pays for reading all weights at each token and uses less than one percent of the arithmetic.

## 2. Many requests in one batch

**In short.** All requests of a batch share the reading of the weights. By our calculation, a token costs one twenty-fifth as much with 32 requests as with one, and takes 1.3 times as long. In decode, the gain in our example ends when the memory is full. Long prompts do not become cheaper by being computed together, and in a full replica they can require more time than the answers. In two published cases, steps for few requests took about five times as long.

The request is now one of several. First, all of them are in decode, so that only one thing changes. The prompts are added later in the section.

### The same request with 31 others

Our request has received its first token and now runs together with 31 others of the same length. A step reads the weights once, computes one token for each of the 32 requests, and reads the caches of all 32. It takes 13.65 ms, compared with 10.55 ms for a single request.

> **Calculation.** One step for 32 requests: Weights, read once: 10.45 ms; Caches: 32 × 1.342 GB = 42.9 GB, ÷ 13.4 TB/s = 3.21 ms; Together 13.65 ms, or 73 tokens a second for each user; Computing 32 tokens takes only 1.13 ms and is hidden by the reading of the weights

The three parts of the work behave differently:

- **The weights** take the same time as before, and 32 requests now share it.
- **The caches** add 0.1 ms for each request, because each one brings its own.
- **The arithmetic** grows with the number of requests, but it takes place while the weights are read and does not extend the step. By the balance point of Lecture 1.1 §2, this would change only at about 295 tokens in one step.

Users notice the step time, and it has increased by 29%. The operator divides the step among 32 tokens. A token now costs 1.7 GPU-milliseconds, and it cost 42 before.

> **Calculation.** Cost of one token: Alone: 4 GPUs × 10.55 ms = 42 GPU-milliseconds; With 32: 4 × 13.65 ms ÷ 32 = 1.7 GPU-milliseconds; 42.2 ÷ 1.71 = 25 times cheaper, and 1.3 times slower

**To remember.** A batch divides the reading of the weights among its requests. Each further request extends the step only by the time to read its own cache.

### Cost against speed

The table repeats the calculation for other sizes of the batch. All values are lower bounds of the time for four H100s and a context of 4,096 tokens, in decode only.

| Requests in the batch | Time of a step | Tokens a second for each user | Tokens a second for each GPU | Cost of a token, GPU-ms |
|----------------------:|---------------:|------------------------------:|-----------------------------:|------------------------:|
|                     1 |        10.5 ms |                            95 |                           24 |                    42.2 |
|                     8 |        11.2 ms |                            89 |                          178 |                     5.6 |
|                    32 |        13.7 ms |                            73 |                          586 |                     1.7 |
|                    95 |        20.0 ms |                            50 |                        1,190 |                    0.84 |
|                   134 |        23.9 ms |                            42 |                        1,403 |                    0.71 |

The first few requests are almost free for the user. From 1 to 8 requests, the cost falls to less than one seventh, and the speed decreases by 6%. From 95 to 134 requests, the cost falls by a further 15%, and the speed also decreases by about 16%. The reason is that the reading of the weights has by then been divided among many, and the reading of the caches makes up about half of the step. At 104 requests the caches are as large as the weights (see Lecture 1.1 §2). Beyond this point, further requests reduce the speed more than the cost.

No size of the batch is therefore best for everyone. Figure 2 shows the curve for replicas with two, four, and eight GPUs. A service whose users wait for each answer may choose a point with high speed, and one that summarises documents overnight the end with the lowest cost.

**Figure 2.** Cost of a token against speed for each user. Every point of a curve is one size of the batch, from a single request at the top to a full memory at the lower left. Each horizontal line is twice the cost of the line below it. At first the cost falls almost vertically, at little loss of speed. Later each further saving costs more speed. *Try:* move the batch from 1 to 8 and then from 95 to 134. *Simplified:* decode only, all contexts of 4,096 tokens, no reserve of memory, and no communication or CPU time. Real steps are longer (§2, last part).

**To remember.** At small batches, additional requests lower the cost much more than the speed. At large ones, both change in similar proportion, so the choice depends on what the users need.

### How many requests fit

The curve ends where the memory is full. The weights occupy 140 GB of the 320 GB of the four GPUs, and each context of 4,096 tokens needs 1.34 GB. At most 134 requests fit, if they are at different points of their answers. A real engine admits fewer, because it also needs memory for intermediate results and for its recorded steps (§5). Lecture 8.6 continues from the cost of a token to the cost of a solved task.

> **Calculation.** Requests that fit: Free memory: 4 × 80 − 140 = 180 GB; 180 ÷ 1.342 = 134 requests

The number depends strongly on the length of the context. With 1,024 tokens, 536 requests would fit, and with 16,384 only 33. Smaller caches therefore raise the number of requests directly (see Lectures 3.2 §1 and 7.2).

More GPUs for one replica

The weights are stored once in each replica, so every added GPU increases the memory for caches by its full 80 GB. The table gives the number of requests that fit, by the same calculation as above.

| GPUs in the replica | Memory for caches | 1,024 tokens | 4,096 tokens | 16,384 tokens | Output for each GPU, full, 4,096 tokens |
|--------------------:|------------------:|-------------:|-------------:|--------------:|----------------------------------------:|
|                   2 |             20 GB |           59 |           14 |             3 |                            295 tokens/s |
|                   4 |            180 GB |          536 |          134 |            33 |                          1,403 tokens/s |
|                   8 |            500 GB |        1,490 |          372 |            93 |                          1,844 tokens/s |

Two GPUs hold the weights and hardly anything else. A replica that is only just large enough for the model is therefore expensive to operate. The gain from four to eight is smaller, and the communication between the GPUs, which this calculation omits, increases. With eight GPUs and 372 requests, the arithmetic of the layers already takes longer than the reading of the weights. The requests beyond about 295 slow all answers and no longer lower the cost of a token.

**To remember.** A replica needs clearly more memory than the weights occupy. Otherwise only a few requests share the cost of the GPUs.

**To remember.** Requests that fit = (memory of all GPUs − weights) ÷ (length of the context × cache bytes for each token). In decode alone, each further request lowers the cost of a token until the memory is full, but only up to about 295 requests, where the arithmetic becomes the limit.

### The cost of the prompts

The table above assumes that all requests are in decode. In operation, however, a new request arrives for each one that ends, and its prompt has to be processed.

Suppose first that prompts are computed in steps of their own. A prompt then gains nothing from company. Its 3,840 tokens already share the reading of the weights with each other, and its time is determined by arithmetic. Two prompts together need twice the operations of one, so they take twice as long. This holds for prompts above the balance point of about 295 tokens, which lies higher in practice (§12). Shorter prompts do become cheaper together.

Each request like ours brings 136 ms of prefill. In a full batch, its share of the decode steps is 91 ms. The four GPUs therefore work longer on the prompts than on the answers, although each token of a prompt costs very little. If prompts and decode steps take turns, one request is completed every 227 ms. In a full replica, a new request enters only when another one leaves, so each request stays while 134 requests are completed. This takes 134 × 0.227 s, or 30 s. In this time it receives 512 tokens, or one every 59 ms on average, and not every 24 ms, because the replica spends more than half of the time on prompts.

> **Calculation.** The full replica in continuous operation: Prompt: 136 ms for each request; Answer: 511 × 23.87 ms ÷ 134 = 91 ms for each request; One request finished every 136 + 91 = 227 ms, or 4.4 a second; Each one stays 134 × 0.227 s = 30.4 s, so its tokens come every 59 ms on average; Output: 512 × 4.41 ÷ 4 = 564 tokens a second for each GPU

The whole request costs 0.9 GPU-seconds in this case, compared with 22 when it was alone. Of the 0.9 GPU-seconds, 60% are due to the prompt. With a longer answer this share would decrease, and with a short answer to a long document almost all of the cost would come from the prompt.

These numbers are estimates for one schedule. The engine can also compute a few tokens of a prompt in the same step as the answers, where they use arithmetic that decode leaves idle. By the balance point, about 295 − 32 = 263 such tokens fit into each step with 32 running requests, but only 161 with 134. §4 calculates how far this helps.

**To remember.** Long prompts do not become cheaper by being computed together. Only the arithmetic that decode steps leave idle can absorb a part of them (§4). An output rate that was measured or calculated for decode alone therefore overstates what a full replica delivers with real requests.

### Estimate and measurement

How far is such a lower bound from the time that is measured? The authors of Splitwise measured a model of the same size, Llama-70B, with vLLM on a machine with 8 H100 GPUs [Patel et al. 2023, III Characterization]. Without batching, on requests from a chat service with a median prompt of 1,020 tokens [Patel et al. 2023, III-A Number of prompt and generated tokens], the median time for one further token was 28 ms, and the first token took 84 ms [Patel et al. 2023, Table in III-F Power utilization]. Our lower bounds for this case are 5.2 ms and 18 ms, if the weights have two bytes each, which the paper does not state for this table. The measured times are about five times as long.

> **Calculation.** Lower bounds for the measured case: One token: 140 GB ÷ (8 × 3.35 TB/s) = 5.2 ms, and 28 ÷ 5.2 = 5.4; Prompt of 1,020 tokens: 142.8 TFLOP ÷ (8 × 989 TFLOP/s) = 18 ms, and 84 ÷ 18 = 4.7

The gap is not limited to the engines of 2023. The authors of Refit measured Llama-3.3-70B with vLLM v0.33.0 on four H200 GPUs in 2026. A decode step took about 35 ms for up to 64 requests, and 100 ms for 1,024 [Jiang et al. 2026d, Section 6.4 Search Performance and Accuracy (RQ3)]. The lower bound for few requests is 7.3 ms, again for weights of two bytes, which this paper does not state either.

> **Calculation.** A newer case, four H200s: Weights: 140 GB ÷ (4 × 4.8 TB/s) = 7.3 ms, and 35 ÷ 7.3 = 4.8; Difference: 35 − 7.3 = 28 ms, and 28 − 5.2 = 23 ms in the first case

Neither paper divides the difference into its causes, so what explains it remains open.

If a similar 23 to 28 ms were added in our example, a single request would receive a token about every 35 ms, and not every 10.5 ms. The advantage of the batch would remain, because its requests also share this additional time. How much a batch slows the step is less certain. At 64 requests, the step was unchanged in the newer study, whereas in the older one the time between tokens doubled [Patel et al. 2023, III-C Latency]. Our calculation gives an increase of 17% for contexts of 1,150 tokens.

> **Calculation.** 64 requests on eight H100s: 64 × 1,150 × 327,680 bytes = 24.1 GB, ÷ 26.8 TB/s = 0.90 ms; 0.90 ÷ 5.2 = 17%

What may explain the difference

We consider three causes plausible. The memory does not reach its peak rate. The GPUs have to add up their partial results twice in each of the 80 layers. On eight A100s, replacing NVIDIA’s library NCCL by a faster one for this exchange shortened the decode step of a 70B model by a factor of 1.11 on average [Hwang et al. 2025a, 7.3. LLM Inference]. Compared with vLLM’s own kernel for one server, the factor was only 1.04 [Hwang et al. 2025a, 7.3. LLM Inference]. The step thus depends on the library, so the exchange takes a noticeable part of the step. Its full share is not stated. Finally, the CPU has to start the operations and to prepare each step (§5). The last two do not become shorter when more GPUs share the weights.

**To remember.** The causes have not been separated. Exchange and CPU work do not shrink when more GPUs share the weights, so they would weigh most when many GPUs divide a small batch.

**To remember.** The calculation shows which resource limits a step and why a batch lowers the cost. It is not a forecast, since real steps for few requests took up to five times as long. Measure before you promise a latency.

## 3. Latency objectives

**In short.** Users notice how long the first token takes, how fast the answer grows, and whether it pauses. A service sets an objective for each of these and counts the requests that meet all of them. Means and even high percentiles can hide rare pauses, and a test that sends each request only after the previous answer hides the queue.

§2 showed that the size of the batch determines speed and cost together. To choose it, an operator has to state how slow is still acceptable. This requires quantities that describe what a user experiences, and a way to measure them that does not flatter the system.

### Three times that a user notices

- The **time to first token** (TTFT) is the time “from the moment a request arrives in the system” [Agrawal et al. 2024b, Section 2.4 Performance Metrics] until its first output token. It contains the waiting time in the queue and the prefill.
- The time per output token (TPOT) is a mean over one request. It is the time from the first to the last token, divided by the number of tokens after the first (Zhong et al. 2024). Its inverse is the speed for each user in §2.
- The **time between tokens** (TBT, also called inter-token latency, ITL) is each single interval between two consecutive tokens. A request with 512 tokens has one TTFT, one TPOT, and 511 values of the TBT.

The duration of a request follows from the first two: TTFT + TPOT × (number of output tokens − 1).

Which of them matters depends on the use. In a conversation, the user reads along. The first token should come soon, and beyond the reading speed a faster answer brings little. A program that waits for the complete answer, such as an agent that calls a tool, is concerned with the whole duration, and for long answers the TPOT determines it. The same applies to a reasoning model as long as its reasoning is not displayed.

**To remember.** TTFT describes the wait for the start, TPOT the average speed of one answer, and TBT each single pause. State which one a number refers to.

### Percentiles, and what they hide

Latencies vary from request to request, so services report percentiles. The 99th percentile (P99) is the value that 99% of the measurements do not exceed. It matters over which measurements it is taken: one value for each request (TTFT, TPOT), or one for each token (TBT).

Suppose that the example request runs with 31 others, and that once during its answer a long prompt of another user extends one interval to 304 ms. (§4 explains why this happens.) All other intervals are 13.65 ms. The TPOT of the request is then 14.2 ms, which looks normal. The P99 of its TBT also remains 13.65 ms, because only one interval in 511 is long. The user has nevertheless seen the text stop for almost a third of a second. Frequent stalls do become visible. If the engine computed every new prompt as a whole, the 32 requests that arrive during one answer would interrupt 6% of its intervals, and the P99 would show it.

> **Calculation.** A stall in one answer: 510 intervals of 13.65 ms and one of 304 ms; (510 × 13.65 + 304) ÷ 511 = 14.2 ms; 1 ÷ 511 = 0.2% of the intervals, less than the 1% above the 99th percentile

A measurement by engineers of AMD shows how far the tail can lie from the typical value. In one run with 64 clients, the 99.9th percentile of the intervals was 1,392 ms, and the median 21.7 ms [Raina et al. 2026a, Section 3.4 Discrete-event simulator (DES)]. The authors name the same cause, newly admitted prompts, but do not state the P99 (Raina et al. 2026a). For long answers, it is therefore useful to report the longest interval of each request, and then a percentile of this value over the requests.

**To remember.** A mean over a request hides a rare pause. So does the P99 over all tokens if pauses are rarer than one token in a hundred. Ask which values were counted before you trust a percentile.

### Objectives and goodput

A service-level objective (SLO) is a limit for such a quantity together with the share of requests that has to meet it, for instance “TTFT below 2 s and TPOT below 50 ms for 90% of the requests”. The *attainment* is the share of requests that meet all limits.

**An example with assumed numbers.** Of 100 requests, 95 have their first token within 2 s, and 93 have a TPOT below 50 ms. If 90 requests meet both limits, the attainment is 90%, and the objective is just met. If the violations hit different requests, it can be only 88%. The two shares alone do not determine the attainment, so it has to be counted for each request.

The throughput of a service is useful only as far as the objectives are met. Goodput for each GPU is therefore defined as the highest request rate at which the required share of requests still meets the objectives, for each GPU [Zhong et al. 2024, Section 1 Introduction]. Other authors call the corresponding rate of the whole system its capacity [Agrawal et al. 2024b, Section 2.4 Performance Metrics].

In our calculation for decode alone, a limit of 20 ms for each step permits a batch of 95 requests, although the memory could hold 134. The stricter objective raises the cost of a token from 0.71 to 0.84 GPU-milliseconds. This is the price of the speed. The calculation is a lower bound, however. The systems measured in §2 would not meet this limit even with one request.

> **Calculation.** Largest batch for 20 ms: 95 requests: 10.45 + 95 × 0.100 = 19.96 ms; 96 requests: 20.06 ms

**To remember.** An objective needs a quantity, a limit, and a share of requests. Goodput is the load that a system sustains while it meets the objective. Its value for each GPU determines the cost of the service.

### How the load is produced

The same engine can appear fast or slow depending on how requests are sent to it. Four conditions have to be known.

**From where the time is counted.** An engine often starts its clock when it admits a request, but the user’s wait begins with the arrival. For this reason, one simulator of AMD reports the TTFT in both ways [Raina et al. 2026a, Section 3.4 Discrete-event simulator (DES)]. If our request waits 2 s in the queue, its TTFT is 0.14 s from admission and 2.14 s from arrival. The network between user and service adds more.

**Closed or open loop.** In a *closed loop*, a fixed number of clients each send a new request when the previous one is finished. If the engine becomes slower, the clients also send fewer requests, so the queue cannot grow without limit. In an *open loop*, requests arrive at a given rate regardless of the state of the engine, as they do from independent users. Here the waiting time increases steeply as the rate approaches what the engine can process. An engineering team at eBay uses both. A closed loop rejects configurations that are too slow even without a queue, and an open loop then measures the sustainable rate [MEETING SLOS, SLASHING HOURS: AUTOMATED ENTERPRISE LLM OPTIM, Section 4.3 Benchmarker: Performance Testing Tool]. The arrivals of an open loop are often modelled as a Poisson process [Agrawal et al. 2024b, Section 5 Evaluation], which assumes independent arrivals at a constant rate. Real traffic also has bursts and daily cycles.

**Lengths and repetition.** The lengths of prompts and answers determine the share of prefill (§2). If the same prompts are sent repeatedly, their caches are reused, and the prefill almost disappears (§6). The report has to state both.

**Steady state.** The first requests find an empty engine, and some preparations, such as the recording of steps (§5), may still be going on [MEETING SLOS, SLASHING HOURS: AUTOMATED ENTERPRISE LLM OPTIM, Section 4.3 Benchmarker: Performance Testing Tool]. A measurement therefore begins after a warm-up and has to be long enough to show whether the queue grows.

**To remember.** Measure from the arrival, under an open load with realistic lengths, and after a warm-up. A closed loop shows the speed at a fixed number of users, but not how long a queue becomes.

A measure of what a reader notices

The authors of Andes argue that tokens which arrive faster than a user reads have no value for this user, and that means and percentiles can miss outliers that the user perceives as pauses [Liu et al. 2024d, Section 3.1 Quality-of-Experience in Text Streaming]. Their measure compares two time lines. In the ideal one, the first token comes at a desired time and the others at the user’s reading speed. In the actual one, each token is read as soon as it has arrived and the previous one has been read. The *quality of experience* is 1 minus the sum of all delays, divided by the sum that would result if every token were read only at the end.

For a reader with 4.8 tokens a second and a desired first token after 1 s, an answer of 100 tokens receives the following values by our calculation:

- 1.00 if it starts on time and delivers 20 tokens a second
- 0.84 if it starts 2 s late and then keeps pace with the reader
- 0.68 if it starts on time and delivers only 2.5 tokens a second.

An engine that knows the reading speed can interrupt an answer that is far ahead of its reader and serve another one. For their setting, the authors estimate that 2.3 times as many requests could be served in the ideal case, without any cost of the interruptions [Liu et al. 2024d, Section 2.3 Opportunities for Improving User Experience]. In their test of this setting, 1.4 times as many were reached [Liu et al. 2024d, Section 6.3 Performance Under Controlled Burstiness, ‘How Much Potential Gain was Realize…]. If a program reads the answer, this reserve does not exist.

**To remember.** For a reader, a late start and a pace below the reading speed count. Tokens that arrive earlier than they can be read do not.

## 4. Scheduling

**In short.** An engine renews its batch at every step, so that new requests enter as soon as others leave. If the whole prompt of a new request is computed at once, all running answers pause for that time. Engines avoid this by dividing prompts into pieces and limiting the number of tokens in each step. The limit is chosen from the latency objective and must still be large enough for the prompts that arrive.

The *scheduler* is the part of the engine that chooses the requests for the next step. In §2 all requests were in decode. Now a new one arrives, and its prompt competes with the running answers for the same GPUs.

### Batches that are renewed at every step

The simplest engine collects some requests, processes them as one batch to the end, and then takes the next group. This is *request-level batching*. A short answer has to wait for the longest one in its group before its place becomes free, and a new request waits until the whole group is finished.

The Orca system introduced a finer schedule, in which requests can enter and leave the batch after each step [Agrawal et al. 2024b, Section 2.5 Scheduling Policies for LLM Inference]. It is called continuous batching, and the serving engines named in this lecture use it. It keeps the batch full and removes the wait for the longest answer.

When a new request enters, its prompt has to be computed. Engines at the time of the Sarathi-Serve paper (2024) admitted new requests at the first opportunity, whenever memory was available [Agrawal et al. 2024b, Section 2.5 Scheduling Policies for LLM Inference]. This makes the batch large early, but it interrupts the others.

**To remember.** Continuous batching decides again at every step who takes part. Finished requests leave at once, and waiting ones enter without delay by the slowest member of a group.

### A long prompt arrives

Our request runs together with 31 others, and each user receives a token every 13.7 ms. Now another user sends a prompt of 8,192 tokens. Its prefill takes 290 ms. If the engine processes it immediately and as a whole, the 32 running answers receive no token during this time. The interval between two of their tokens is 304 ms, 22 times the usual one.

> **Calculation.** A prompt of 8,192 tokens arrives: Prompt: 8,192 × 140 GFLOP ÷ 3,956 TFLOP/s = 290 ms; Next step, now with the cache of the new request: 13.9 ms; Interval for the others: 304 ms, or 22 times the usual 13.7 ms

The authors of Sarathi-Serve call such a pause a *generation stall*. In their measurements with vLLM, stalls could last several seconds [Agrawal et al. 2024b, Section 1 Introduction]. It does not help to put the prompt and the 32 decode tokens into the same step, since the step then lasts as long as the prompt.

The opposite rule, to finish the running answers first, protects them completely. But then the new user waits for all of them. If the running answers have 200 steps left, the first token of the new request comes after 3 s, although its prefill takes only 0.29 s.

**To remember.** A long prompt that is computed in one step stops every other answer for as long as the prefill takes. This is the most important conflict between requests that share a replica.

### Prompts in pieces

The solution uses the balance point. A decode step of 32 requests is limited by the reading of the weights, and its arithmetic is almost unused. Some tokens of a prompt can therefore be computed in the same step at little additional time. As long as the step contains no more than about 295 tokens in total, the layers take no longer in our calculation. With 32 running answers, 263 prompt tokens are free in this sense (§2).

Sarathi-Serve divides a prompt into pieces and computes them in successive steps, together with the running answers [Agrawal et al. 2024b, Section 1 Introduction]. This is chunked prefill. A token budget limits the number of tokens in each step. It is filled first with one token for each running answer, then with pieces of prompts that have already been started, and then with new prompts [Agrawal et al. 2024b, Section 4.2 Stall-free batching].

With a budget of 512 tokens, each step carries the 32 tokens of the running answers and up to 480 tokens of the new prompt. The prompt needs 18 steps. By our calculation, the longest of them takes 21.5 ms, and the first token of the new request comes after 378 ms.

> **Calculation.** The prompt in pieces, budget of 512: Each step: 32 tokens of answers and 480 of the prompt, so 17 full pieces and one of 32; Layers: 512 × 140 GFLOP ÷ 3,956 TFLOP/s = 18.1 ms; Caches: 3.2 ms for the 32 answers and up to 0.2 ms for the earlier pieces; Longest step 21.5 ms, and all 18 steps 378 ms

Figure 3 and the following table compare the four schedules. All times are lower bounds without communication, CPU time, and the arithmetic of attention. The latter would extend the longest step with pieces to about 24 ms, because the last pieces are compared with all earlier tokens.

| Schedule                                             | First token of the new request | Longest interval for the 32 others |
|:-----------------------------------------------------|-------------------------------:|-----------------------------------:|
| The running batch is finished first (200 steps left) |                       3,021 ms |                            13.7 ms |
| The whole prompt at once, answers wait               |                         290 ms |                             304 ms |
| The whole prompt and the answers in one step         |                         294 ms |                             294 ms |
| Pieces, with a budget of 512 tokens                  |                         378 ms |                            21.5 ms |

With pieces, the new user waits 88 ms longer than in the fastest case. In exchange, the other answers are not stopped, but only slowed by about a half for a third of a second.

**Figure 3.** Four schedules for the same event. While 32 answers are being written, a prompt of 8,192 tokens arrives at time zero. Each block is one step. The line below the blocks marks the longest interval between two tokens of a running answer. Only the last schedule keeps both this interval and the wait of the new user short. *Try:* raise the budget to 2,048 tokens and observe that the interval grows much more than the wait shrinks. *Simplified:* one arriving prompt, all running contexts of 4,096 tokens, and lower bounds of the time, which real engines exceed (§2).

**To remember.** Chunked prefill uses the arithmetic that decode steps leave idle, and beyond this reserve it extends the steps. The token budget limits the duration of each step, whatever the length of the prompts.

### Choosing the budget

A smaller budget shortens the steps, and a larger one lets the prompt finish sooner:

| Budget | Steps for the prompt | First token of the new request | Longest interval for the others |
|-------:|---------------------:|-------------------------------:|--------------------------------:|
|    256 |                   37 |                         509 ms |                         13.9 ms |
|    512 |                   18 |                         378 ms |                         21.5 ms |
|  1,024 |                    9 |                         330 ms |                         39.6 ms |
|  2,048 |                    5 |                         317 ms |                         75.8 ms |

Below the balance point, the additional tokens cost almost nothing (first row). From 256 to 512 tokens, the first token comes 131 ms earlier, and the interval grows by 8 ms. Above the balance point, each doubling of the budget almost doubles the interval, and the first token gains less and less, because the arithmetic of the prompt has to be done in any case.

The objective for the time between tokens therefore determines the largest permissible budget. The authors of Sarathi-Serve recommend to measure steps with different numbers of tokens once and to take the largest number that still meets the objective [Agrawal et al. 2024b, Section 4.3 Determining Token Budget].

The traffic determines the smallest useful one. If requests like ours arrive continuously, prompts have to be computed as fast as answers end.

A replica with 32 running requests has to compute 240 prompt tokens in each step on average, so a budget of 512 is sufficient. Together with the 32 tokens of the answers this is less than the balance point, so in our calculation the idle arithmetic absorbs the prompts almost completely. A full replica with 134 requests would need 1,007 of them, and only about 160 fit into the idle arithmetic. Its steps would last at least 54 ms, more than twice the 24 ms of decode alone.

> **Calculation.** Prompt tokens that have to be computed in each step: 32 requests: each is replaced after 511 steps, so 32 ÷ 511 × 3,840 = 240 tokens; 134 requests: 134 ÷ 511 × 3,840 = 1,007 tokens; Step with 1,007 + 134 tokens: 40.4 ms for the layers + 13.4 ms for the caches = 54 ms

This also changes the cost. With 32 requests, one request takes 218 ms of the replica, prompt included. With 134 it takes 205 ms, only 6% less, although each user waits four times as long for a token. In this calculation, the idle arithmetic is used up at about 35 requests, and larger batches then save nothing. A real engine also divides its additional time among the requests (§2). With 25 ms more for each step, 134 requests would still halve the time.

> **Calculation.** Time of the replica for one request, with mixed steps: 32 requests: 511 × 13.65 ms ÷ 32 = 218 ms; 134 requests: 511 × 53.8 ms ÷ 134 = 205 ms; Taking turns, for comparison: 354 ms and 227 ms; With 25 ms more for each step (§2): 617 ms and 300 ms

If the budget that the objective permits is smaller than the traffic requires, the queue grows. No schedule solves this. The service then needs smaller batches and more replicas, a reuse of prompts, or separate GPUs for prefill (see Lecture 7.3).

**To remember.** Choose the largest token budget that keeps a step within the objective. Then check that it is sufficient for the prompts that arrive. If it is not, the replica is overloaded.

A limit in time and not in tokens

A token budget limits the duration of a step only if all tokens cost about the same. After a very long context in the cache this is not true, because each new token attends to the whole context. For DeepSeek-V4.1-Flash on two GB300 GPUs, the vLLM project measured 87.9 ms for a prompt of 8K tokens without earlier context, and 189.4 ms after 512K tokens from the cache [Serving DeepSeek-V4.1-Flash at Scale: vLLM Matches DeepInfer, Prefill: DEP2 works best, ‘Optimizations hidden behind the trace’].

Engines have therefore begun to estimate the duration itself. In DeepSeek’s engine, each prefill step has a time budget [deepseek-ai/DeepInfer: doc/inference_deployment_qa.md, Data-parallel load balancing]. For Kimi K3.1 Pro, vLLM limits the step by its estimated time and schedules long prompts last [Optimizing Kimi K3.1 Pro on NVIDIA Vera Rubin: Up to 8× the, ¶18]. Both limits apply to GPUs that compute only prompts and therefore do not protect running answers. For Kimi, the limit balances the work, because all GPUs of a group wait for the slowest one in each step [Optimizing Kimi K3.1 Pro on NVIDIA Vera Rubin: Up to 8× the, ¶16].

**To remember.** After a long context, a token is more expensive, so a limit on the number of tokens no longer bounds the duration of a step. A limit on the estimated time does, as far as the estimate is accurate. We expect the same advantage where prompts and answers share a step.

### What has been measured

The authors of Sarathi-Serve compared it with Orca’s schedule and with the vLLM of that time. They determined the capacity, the highest load at which the P99 of the time between tokens stayed within an objective. For Yi-34B on two A100s with chat requests, Sarathi-Serve sustained 3.7 times the load of vLLM under the strict objective [Agrawal et al. 2024b, Section 5.1 Capacity Evaluation]. The strict objective was five times the duration of an undisturbed decode step [Agrawal et al. 2024b, Section 5.1 Capacity Evaluation]. These are the authors’ results for their own system, and another objective would give another gain.

vLLM has since adopted the method. In its current version, “chunked prefill is enabled by default whenever possible” [vLLM documentation, V1 user guide, Chunked Prefill].

The two parts of the method measured apart

The method combines pieces of prompts with mixed steps, which contain prompt and answer tokens together. The authors also tested each part alone, with Yi-34B on two A100s and a budget of 1,024 tokens. Times are in seconds, from Table 4 of the paper [Agrawal et al. 2024b, Table 4].

| Schedule                        | Chat: median TTFT | Chat: P99 TBT | Summaries: median TTFT | Summaries: P99 TBT |
|:--------------------------------|------------------:|--------------:|-----------------------:|-------------------:|
| only mixed steps, whole prompts |              0.53 |          0.68 |                   3.78 |               1.38 |
| only pieces, no mixed steps     |              1.04 |          0.17 |                   5.38 |               0.20 |
| both                            |              0.76 |          0.14 |                   3.90 |               0.17 |

Whole prompts give the shortest wait for the first token and the longest pauses. Pieces alone remove the pauses and lengthen the wait. The combination keeps the short pauses and recovers a large part of the wait. Division into pieces has a cost of its own, at most about 25% of the prefill time with pieces of 512 tokens [Agrawal et al. 2024b, Section 5.4 Ablation Study, ‘5.4.1 Overhead of chunked-prefills’] in their tests.

**To remember.** Pieces shorten the pauses, and mixed steps recover most of the lost time. The method needs both.

#### Pipelines, and the case for separate machines (research level)

If the layers of a model are divided into stages of a pipeline (see Lecture 4.3 §1), steps of unequal duration leave stages idle. For Falcon-180B, the authors of Sarathi-Serve give about 1,150 ms for a prompt of 4K tokens and 200 ms for a decode step, which can leave a gap of 950 ms [Agrawal et al. 2024b, Section 3.3 Pipeline Bubbles waste GPU Cycles]. Pieces of equal size make the steps equally long. With two stages, the capacity compared with vLLM rose by a factor of 3.6 under the strict objective, but only 1.48 under the relaxed one [Agrawal et al. 2024b, Section 5.3 Making Pipeline Parallel Viable].

The authors of DistServe object that pieces improve TPOT at the expense of TTFT, and that some interference remains [Zhong et al. 2024, Section 2.2 LLM Serving Optimization] between the two phases. Our table agrees with this for budgets above the balance point. The prompt needs the same arithmetic in every schedule, and the budget only determines how it is distributed over time. Below the balance point, the table shows almost no interference (13.9 ms and not 13.7 ms), but such a small budget is sufficient only for light traffic. DistServe therefore gives each phase its own GPUs and transfers the cache between them. Lecture 7.3 examines when this is worth its cost.

**To remember.** Pieces of prompts distribute the interference between the phases more evenly. They avoid it only while the prompts fit into the idle arithmetic of the decode steps. Separate GPUs remove it at any load, at the price of moving the cache and of giving up this idle arithmetic.

## 5. The engine between the steps

**In short.** Between two steps, the CPU has to choose the next batch, prepare its inputs, and process the new tokens. This fixed time weighs most when the steps are short. Engines move the work into other processes and record the sequence of GPU operations in advance. Recorded steps have fixed sizes, so batches are padded.

The calculations so far contain only the GPUs. A step also requires work on the CPU, and if the GPUs have to wait for it, the time is lost for every request in the batch.

### Work on the CPU

Before a step, the scheduler selects the requests, allocates memory, and prepares the inputs. After it, the new tokens are converted into text, checked for the end of the answer, and sent to the users. The time for this hardly depends on the size of the model, but a small model has short steps. The developers of vLLM observed the problem with Llama-8B on an H100, where a step takes only about 5 ms on the GPU [vLLM team 2025, V1 announcement, 1. Optimized Execution Loop & API Server].

Assume that 2 ms of CPU work lie between two steps of our replica and that the GPUs are idle during this time. For the single request, this lengthens each token by 19%. For the full batch it is 8%.

> **Calculation.** Two milliseconds between the steps: Alone: 2 ÷ 10.55 ms = 19%; Full: 2 ÷ 23.87 ms = 8%

Two measures reduce the loss. The first is to do the work at the same time as the GPU step. In vLLM since version V1, one process contains only the scheduler and the execution of the model, while the conversion between text and tokens and the communication with the users run beside it [vLLM team 2025, V1 announcement, 1. Optimized Execution Loop & API Server]. The second is to do less of it. V1 keeps the inputs of the previous step and changes only what is different [vLLM team 2025, V1 announcement, 5. Efficient Input Preparation].

**To remember.** Work of the CPU between two steps delays every request of the batch. It matters most for small models, small batches, and models divided among many GPUs, since their steps are short.

### Recorded steps

A step consists of many operations on the GPU, and the CPU normally starts each of them. A CUDA graph records the whole sequence once and then starts it with a single call (see Lecture 1.3 §2). The recording removes the overhead of starting operations, but it does not reduce the arithmetic or accelerate the operations themselves [LMSYS 2026, CUDA graphs in SGLang, BCG in Diffusion]. It therefore helps in the same cases as the measures above.

A recorded graph has fixed sizes and memory addresses, but the batch changes at every step. For decode, engines record graphs for several sizes, for instance for 1, 2, 4, 8, 16, 24, and 32 requests. A batch of 9 uses the graph for 16, and the seven unused rows are filled with padding. These are 44% of the rows. This wastes arithmetic but little time, because a decode step is limited by the reading of the weights, and unused rows have no cache to read. In prefill, where arithmetic is the limit, padding costs real time [LMSYS 2026, CUDA graphs in SGLang, What does the padding cost?].

> **Calculation.** Unused rows: 9 requests in 16 rows: 7 ÷ 16 = 44%; 100 requests in 104 rows: 4 ÷ 104 = 4%

The graphs are usually recorded before the engine accepts its first request. They lengthen the start of a replica (see Lecture 1.3 §6), and they occupy memory that is then not available for caches.

**To remember.** A recorded step saves the time to start operations. It requires fixed sizes, so engines record several and pad each batch to the next one. More sizes mean less padding, a longer start, and less memory for requests.

Complete and divided graphs

Attention is difficult to record, because it depends on the length of each request. Many implementations of it can be recorded only for steps that contain nothing but decode [vLLM documentation, CUDA graphs, Motivation]. By default, vLLM therefore records the complete step for pure decode, and for all other steps only the parts between the attention operations [vLLM documentation, CUDA graphs, CudagraphModes]. This is generally the fastest setting, but it needs the most memory and the longest preparation (vLLM documentation, CUDA graphs).

For prefill, the developers of SGLang compared several ways in August 2026, with gpt-oss-120b on four GB300 GPUs, one request at a time and one output token. A completely recorded prefill was 1.93 times as fast as an unrecorded one, and two divided forms 1.70 and 1.45 times [LMSYS 2026, CUDA graphs in SGLang, Prefill benchmark]. A single request with fixed length shows the overhead at its largest. In a loaded engine, we expect a smaller gain.

**To remember.** Pure decode steps can usually be recorded completely, steps with prompts often only in part. The gain is largest when a step contains little arithmetic.

## 6. Memory for the running requests

**In short.** Nobody knows in advance how long an answer will be. An engine that reserves memory for the longest possible one admits only a fraction of the requests. Engines therefore divide the memory into small blocks and allocate them as the answers grow. If the blocks run out, a request has to be interrupted. Requests with the same beginning can share its blocks.

§2 showed that the memory for caches limits the batch. How many requests an engine can admit in practice depends on how it allocates this memory. The bytes that each token requires, and storage outside the GPU, are treated in Lecture 7.2.

### Reservation or growth

The cache of a request grows by one token at each step, and its final length is unknown. Early engines avoided the problem and reserved memory for the maximum length of a request, regardless of its actual one [Kwon et al. 2023, 3.1. Memory Management in Existing Systems].

If the replica permits contexts of 16,384 tokens and reserves this length for everyone, 33 requests fit instead of 134. Since the average length is 4,096 tokens, three quarters of the reserved memory remain empty.

> **Calculation.** Reserving the longest length: 16,384 × 327,680 bytes = 5.37 GB for each request; 180 ÷ 5.37 = 33 requests; Used on average: 4,096 ÷ 16,384 = 25%

The authors of vLLM measured this waste in 2023. In the systems that they examined, only 20.4% to 38.2% of the memory for caches held the state of actual tokens [Kwon et al. 2023, 1. Introduction]. Even a perfect prediction of the final length would leave a part of it, because the space for the last token is needed only at the end.

**To remember.** Memory that is reserved for a possible length cannot serve another request. A reservation for the longest case can reduce the batch to a fraction of what would fit.

### Allocation in blocks

The solution of vLLM, called PagedAttention, is taken from operating systems. The memory for caches is divided into blocks of equal size, each for a fixed number of tokens. A request receives a new block only when its last one is full. The blocks of a request can lie anywhere in the memory. A *block table* records for each request which block contains which part of its context, as a page table does for a program (Kwon et al. 2023). The attention operation uses the table to find the keys and values.

vLLM’s first version used 16 tokens for each block [Kwon et al. 2023, 7.2. Impact of Block Size]. In the example, such a block has 5.2 MB. The prompt of our request occupies 240 blocks, and 32 more are added while the answer is written. At any time, at most 15 places are unused, or 4.9 MB of more than 1.2 GB.

> **Calculation.** Blocks of the example request: 16 × 327,680 bytes = 5.2 MB; Prompt: 3,840 ÷ 16 = 240 blocks, and at the end 4,352 ÷ 16 = 272; Unused: at most 15 tokens, or 4.9 MB

With this and its other mechanisms, the authors report 2 to 4 times the throughput of FasterTransformer and Orca at the same latency [Kwon et al. 2023, Abstract]. The measurement used A100 GPUs and models of 2022 and 2023. Allocation in blocks later became the usual method in engines for language models [Prabhu et al. 2024, 1. Introduction].

What blocks cost

The table has to be prepared by the CPU and followed by the GPU at every step. The authors of vAttention list measurements of this overhead:

- vLLM’s own paper reported attention 20 to 26% slower than a version without blocks [Prabhu et al. 2024, 3.3. Performance Overhead, ‘3.3.1. Runtime overhead on the GPU’].
- In prefill, the block versions of two libraries were up to 37% and 42% slower than their versions without blocks [Prabhu et al. 2024, 3.3. Performance Overhead, ‘3.3.1. Runtime overhead on the GPU’].
- In an earlier version of vLLM, the preparation of the table took 30% of the time of a decode step, and after a correction up to 10% [Prabhu et al. 2024, 3.3. Performance Overhead, ‘3.3.2. Runtime overhead on the CPU’].

These numbers concern single operations and versions of 2023 and 2024. vAttention itself avoids the table. It uses the virtual memory of the GPU, so that a cache appears contiguous although its memory is allocated in parts. Lecture 7.2 compares such methods.

**To remember.** The table makes single operations slower. The larger batch usually outweighs this, but the two effects have to be measured together.

**To remember.** Allocation in blocks gives each request only the memory that it uses, apart from less than one block. The attention operation then has to follow a table, which costs some time.

### When the blocks run out

Growth without reservation has a consequence. An engine can admit more requests than it can finish, because all of them grow. If no block is free, at least one request has to be interrupted, which is called preemption. In vLLM’s original design, the requests that arrived last are interrupted first [Kwon et al. 2023, 4.5. Scheduling and Preemption]. Its blocks are released, and there are two ways to continue it later:

- **Copying.** The blocks are copied to the memory of the CPU and back again.
- **Computing again.** The cache is discarded. Later, the prompt and all tokens produced so far are processed as one new prompt.

The second way requires additional work. Interrupted after half of its answer, the example request has 4,096 tokens. Computing them again occupies the whole replica for 145 ms, compared with about 180 ms the first time in a full batch. The user, however, waits for a shorter time, since computing again can be much faster than the original computation [Kwon et al. 2023, 4.5. Scheduling and Preemption] when all tokens are known. The 256 answer tokens alone first took at least 6.1 s.

> **Calculation.** Computing a cache again: 4,096 tokens as one prompt: 145 ms; 256 tokens in steps of 23.9 ms: 6.1 s; First computation, time of the replica: 135.9 ms + 256 × 23.87 ms ÷ 134 = 181.5 ms

For the user, a preemption is a long pause in the answer. If it occurs regularly, the engine admits too many requests.

**To remember.** Without reservation, the memory can run out in the middle of an answer. An interrupted request loses its place, not its text, and its cache is copied back or computed again.

### Sharing a common beginning

The cache of a token depends only on this token and those before it. Two requests that begin with the same text therefore have the same cache for this part, and it can be used twice. This is prefix caching. It applies to the instructions that a service places before each conversation, to a document about which several questions are asked, and to a conversation that is sent again with each new message. Several answers to one prompt can share its cache in the same way (see Lecture 7.8 §5).

If the first 3,072 tokens of our prompt are already in the cache, only 768 remain. The prefill takes 27 ms and not 136 ms. The shared blocks occupy 1.0 GB, once for all requests that use them.

> **Calculation.** A shared beginning of 3,072 tokens: Left to compute: 768 tokens, 27 ms and not 136 ms; Memory: 3,072 × 327,680 bytes = 1.0 GB, once for all

This avoids work that a batch does not make cheaper (§2). But blocks that are kept for possible reuse compete with the running requests for the same memory. SGLang, for example, removes the least recently used parts when space is needed [Zheng et al. 2023, Section 3 Efficient KV Cache Reuse with RadixAttention]. For agents that send a growing conversation with each call, most of the input can come from the cache. In one week of an internal pilot at IBM and Red Hat in 2026, it was 96% [Day 2 with llm-d: Measurements from Production, Day 2 with llm-d: Measurements from Production]. Lecture 7.2 examines reuse, and Lecture 7.6 what happens if the caches of all open sessions no longer fit.

Response times can reveal a shared cache

A request whose beginning is in the cache receives its first token sooner. If the cache is shared among users, someone can send a guess and learn from the response time whether another user has sent the same text. The authors of CacheSolidarity measured the difference in vLLM. At a low load, hits and misses could be distinguished clearly. As the load increases, the difference disappears in the waiting time [Pennas et al. 2026, 2.2. Timing Differences due to APC], but a service cannot rely on this.

The simplest protection is a separate cache for each customer, which loses the reuse between customers. According to the survey in the same paper, commercial services share caches only within an organisation or a smaller unit, whereas vLLM has no such separation by default [Pennas et al. 2026, Table 3].

**To remember.** A cache that is shared among customers can reveal through its speed what others have sent. Decide the scope of sharing before you activate it.

**To remember.** Requests with the same beginning can share its cache and skip its prefill. The saving is large for conversations and agents, but the stored blocks reduce the space for running requests.

## 7. Output in a fixed format

**In short.** An engine can force an answer into a given format by excluding, at each step, all tokens that would violate it. The model itself is not changed. The list of permitted tokens has to be computed for each request and each step, usually on the CPU, and this can become slower than the step on the GPU.

Programs that call a model often need an answer in a fixed form, for instance JSON with given fields. A model that has only been asked for this form does not always follow it. In one test of 2025 with Qwen3 models and a single fixed schema, at most 72% of the answers were valid without enforcement, and 100% with it [SqueezeBits 2025, guided-decoding benchmark, Efficiency Benchmark, ‘Performance on Repetitive Schemas’].

### A mask over the vocabulary

At the end of each step, the model has a score for every token of the vocabulary. The engine sets the scores of all tokens that the format forbids to minus infinity [Dong et al. 2024b, Section 2.1 LLM Constrained Generation], so that they have a probability of zero. The selection then takes place among the remaining ones. This is called *structured* or *guided decoding*, and the list of permitted tokens is the *mask*.

The difficulty lies in the time to compute the mask. A vocabulary can contain 128,000 tokens. In nested formats such as JSON, the permitted tokens also depend on all brackets that are still open. The authors of XGrammar found that the validity of most tokens does not depend on them. They compute this part in advance and check only the remaining tokens at each step [Dong et al. 2024b, Section 1 Introduction]. On their test machine, a mask for JSON took less than 40 µs [Dong et al. 2024b, Section 4.1 Mask generation efficiency].

Each request needs its own mask, so the time grows with the batch. If one processor core computes the masks one after another at 40 µs each, this takes 1.3 ms for 32 requests and 5.4 ms for 134, or 9% and 22% of the step. A method that is ten times slower would take almost as long as the step for 32 requests, and more than twice as long for 134.

> **Calculation.** The mask against the step: 32 × 0.04 ms = 1.3 ms, or 9% of 13.7 ms; 134 × 0.04 ms = 5.4 ms, or 22% of 23.9 ms

The same remedy as in §5 applies. The mask can be computed while the GPU works on the step, or on several cores at once. A mask ensures a valid form at every step, but not a correct content. The answer also remains incomplete if it reaches its maximum length before the format is closed.

**To remember.** A mask makes an invalid format impossible as long as the answer is completed. Its computation belongs to the work of the CPU and has to be finished before each token is selected.

Two libraries in two engines

The company SqueezeBits compared XGrammar and LLGuidance in September 2025, in vLLM v0.10.0 and SGLang 0.5.0rc0, on H100 GPUs with Qwen3-8B and Qwen3-32B (SqueezeBits 2025, guided-decoding benchmark). Which library was faster depended on the requests:

- If all requests used the same schema, XGrammar was faster [SqueezeBits 2025, guided-decoding benchmark, Efficiency Benchmark, ‘Performance on Repetitive Schemas’], because its preparation is done once and reused.
- If each request had a new schema, LLGuidance was faster [SqueezeBits 2025, guided-decoding benchmark, Efficiency Benchmark, ‘Performance on Dynamic Schemas’]. It prepares little and computes each mask when it is needed.

At that time, SGLang computed the masks during the GPU step and vLLM did not, and vLLM slowed down noticeably from a batch of 8 [SqueezeBits 2025, guided-decoding benchmark, Efficiency Benchmark, ‘Performance on Repetitive Schemas’]. Both programs have been changed since.

**To remember.** The best library depends on how often the schema changes, so test it with your own mixture of schemas.

## 8. Comparing engines

**In short.** Published results for engines come mostly from their developers and become outdated within months. A result has a meaning only together with the version, the date, the model, the hardware, the load, and the objective. Results from different settings cannot be placed in one ranking.

The previous sections explain why published comparisons of engines differ so much.

### What a result has to state

Six conditions influence the result as strongly as the engine itself:

1.  **Version and date.** Engines adopt each other’s methods. Chunked prefill was an advantage over vLLM in one paper and is now its default (§4).
2.  **Model.** Its size, its number format, and its cache for each token determine the step (§2).
3.  **Hardware.** The type and number of accelerators, and how the model is divided among them.
4.  **Load.** The lengths of prompts and answers, the share found in the cache, and an open or a closed loop (§3).
5.  **Objective.** The highest throughput, or the throughput at a given latency. The two can lead to opposite results.
6.  **Settings.** The size of the batch, the token budget, and the memory for caches. A developer usually tunes its own engine better than the others.

**To remember.** Before you compare two results, check version, model, hardware, load, objective, and settings. If one of them differs, the difference may come from it and not from the engine.

### Examples with their conditions

The table lists results from this lecture and from public benchmarks. Its rows answer different questions, so their factors must not be compared with one another.

| Result                                                                                                                                                                                                                                         | Version and date            | Model and hardware                                     | Load and objective                                 | Measured by                                                                          |
|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------------|:-------------------------------------------------------|:---------------------------------------------------|:-------------------------------------------------------------------------------------|
| Sarathi-Serve sustains 3.7 times the load of vLLM [Agrawal et al. 2024b, Section 5.1 Capacity Evaluation]                                                                                                                                      | research version, 2024      | Yi-34B, two A100s                                      | chat requests, open loop, P99 TBT within 0.2 s     | its authors                                                                          |
| vLLM V1 has, compared with V0, up to 1.7 times the throughput, with the multi-step scheduling of V0 switched off [vLLM team 2025, V1 announcement, Performance]                                                                                | alpha version, January 2025 | Llama 3.1 8B and 3.3 70B, hardware not stated          | chat requests (ShareGPT)                           | the vLLM project                                                                     |
| vLLM on a newer generation of GPUs has up to 4.3 times the throughput [SemiAnalysis InferenceMAX: vLLM and NVIDIA Accelerate Blackw, Delivering Performance Across the Pareto Frontier]                                                        | vLLM, October 2025          | gpt-oss-120b, NVIDIA Blackwell against Hopper          | 1,000 tokens in and out, equal speed for each user | SemiAnalysis, reported by the vLLM project, which had optimised the code with NVIDIA |
| After a change of the schedule, SGLang had 141% more output, 97.3% lower P99 of the time between tokens, and a median TTFT of 59 s and not 36.5 s [AgentX - InferenceXv3: Does the CUDA Moat Hold Up in Agentic, SGLang Agentic Optimizations] | SGLang, 2026                | DeepSeek V4 Pro, hardware not stated beside the result | recorded sessions of coding agents                 | reported by SemiAnalysis, which does not say who measured it                         |

The last row shows why one number is not sufficient. The change makes two quantities much better and the third worse. Whether a median wait of a minute is acceptable depends on the service.

The table also shows how fast such results age. In the same benchmark, AMD’s MI355X with SGLang had matched NVIDIA’s B200 with vLLM in performance for each dollar [AgentX - InferenceXv3: Does the CUDA Moat Hold Up in Agentic, DeepSeek V4 Pro 0813], while the B200 with SGLang and the B300 with vLLM were ahead of it [AgentX - InferenceXv3: Does the CUDA Moat Hold Up in Agentic, DeepSeek V4 Pro 0813]. After 21 August 2026 the B200 with vLLM was ahead as well, because Inferact and NVIDIA had optimised vLLM [AgentX - InferenceXv3: Does the CUDA Moat Hold Up in Agentic, DeepSeek V4 Pro 0813].

### Benchmarks with common rules

Some of the conditions can be fixed by rules. In the closed division of MLPerf Inference, all participants have to use a mathematically equivalent model [Where the Industry Is Investing: A Look at MLPerf Inference, ¶7]. The newer MLPerf Endpoints varies the number of simultaneous requests and records throughput, speed for each user, and TTFT together [Standardizing Generative AI Service Evaluation: An API-Centr, Pareto Curves and Step Functions: New Visualisation for New Metrics and Easy Comparison]. It draws only measured points, since values between them may never have been reached [Standardizing Generative AI Service Evaluation: An API-Centr, Pareto Curves and Step Functions: New Visualisation for New Metrics and Easy Comparison].

Common rules make the results comparable, but not necessarily relevant to one’s own service. The participants are mostly vendors, who tune for the given load. For a decision, use such results to select two or three candidates. Then measure these with a sample of your own requests, at your own objective, and with equal effort for the settings of each.

**To remember.** Public results help to select candidates. The decision requires a measurement with your own load and objective, and it should be repeated when the versions change.

## 9. Summary

**In short.** A request consists of one large computation for its prompt and many short steps for its answer. A batch divides the cost of the steps. Long prompts keep their cost, except for the part that fits into the idle arithmetic of decode steps. Scheduling, memory, and the work of the CPU determine how much of this gain a service can use within its latency objectives.

- **One request.** The prompt is limited by arithmetic and each further token by the reading of the weights. Alone, the example request takes at least 5.5 s and uses less than 1% of the arithmetic in decode.
- **The batch.** All requests share the reading of the weights, and each adds the reading of its own cache. By our calculation, a token becomes 25 times cheaper and 1.3 times slower with 32 requests, and in decode, memory ends the gain at 134. Measured steps for few requests were about five times as long as calculated, and how much a batch slows them differs between the two studies.
- **Prompts.** Long prompts do not become cheaper by being computed together. In the full example replica, they need more time than the answers. The idle arithmetic of decode steps can absorb a part of this work. It is sufficient for our requests with 32 running at once, but not with 134, so by calculation larger batches save little more. Reuse of a common beginning avoids it.
- **Latency.** TTFT is the wait for the start, TPOT the mean interval of one answer, and TBT each single interval. A rare stall is hidden by the mean and by the P99 over all tokens.
- **Scheduling.** Continuous batching renews the batch at every step. Chunked prefill with a token budget prevents long prompts from stopping the other answers. The budget follows from the objective and has to be sufficient for the traffic.
- **The engine itself.** Work of the CPU between the steps matters most when steps are short, and masks for fixed formats when batches are large.
- **Memory.** Allocation in blocks can admit several times as many requests as reservation. If the blocks run out, a request is interrupted and later continued.
- **Comparisons.** A result needs its version, date, model, hardware, load, objective, and settings. The decision needs a measurement with one’s own load.

## 10. Open questions

- **How long will the answer be?** An engine that knew the length could plan its memory and choose a better order. Predictions exist, but every one is sometimes wrong, and the user then pays with a pause.
- **Which objective matches what users notice?** The usual limits for TTFT and TPOT are set by convention. For agents, the duration of a whole task counts, which consists of many requests with tool calls between them.
- **One pool of GPUs or two?** Pieces of prompts and separate machines solve the same conflict in different ways. The answer changes with the lengths of the prompts, the share found in the cache, and the network (see Lecture 7.3).
- **How should engines be compared?** Results become outdated within months, and the effort for tuning is hardly ever reported. We know no comparison of current engines by an independent group with equal effort for each.

## 11. Check yourself

Use the values of the example: 140 GB of weights, 140 GFLOP for each token, and 327,680 bytes of cache for each token. An H100 has 989 TFLOP/s, 3.35 TB/s, and 80 GB. All times are lower bounds.

**Explain**

1.  Why does a second request in decode hardly slow the first one, while a second long prompt of equal length doubles the time of the prefill?
2.  Why does chunked prefill protect the running answers without reducing the arithmetic for the prompt?

**Estimate**

3.  The same model runs on two H100s and serves 10 requests with contexts of 4,096 tokens in decode. How long is a step, how many tokens a second does each user receive, and how much cheaper is a token than for a single request on these two GPUs?
4.  The replica with four H100s now serves contexts of 8,192 tokens. How many requests fit, and how long is a step of the full batch? Compare it with the 23.9 ms for 134 requests of 4,096 tokens.

**Diagnose**

5.  Users complain that answers stop for moments in the middle of the text. The mean TPOT and the P99 of the TBT over all tokens are normal. What do you suspect, and which measurement do you request?
6.  A test reports a TTFT of 200 ms with 64 clients in a closed loop. In service, users wait several seconds. Name two possible reasons.

**Decide**

7.  The time between tokens must not exceed 30 ms while 32 answers with 4,096 tokens each are running. How large may the token budget be if prompts have up to 8,192 tokens? Is it sufficient if each request has a prompt of 3,840 tokens and an answer of 512?
8.  A vendor states that its engine is 1.7 times as fast as another one. Which information do you request before you consider a change?

Answers

1.  In decode, the step is determined by the reading of the weights, which both requests share. The second one adds only the reading of its cache. A prefill is determined by arithmetic, and the operations of two prompts add up (§1, §2). A few prompt tokens could still be computed in idle arithmetic (§4).
2.  It distributes the same operations over many steps and limits the number in each. The arithmetic was idle in the decode steps before. The prompt itself is not finished sooner (§4).
3.  Weights: 140 GB ÷ 6.7 TB/s = 20.9 ms. Caches: 10 × 1.342 GB ÷ 6.7 TB/s = 2.0 ms. The step takes 22.9 ms, and each user receives 44 tokens a second. A token costs 2 × 22.9 ÷ 10 = 4.6 GPU-milliseconds, compared with 42.2 for a single request, so it is about nine times cheaper.
4.  One context has 2.68 GB, so 180 ÷ 2.68 = 67 requests fit. The step takes 10.45 ms + 67 × 2.68 GB ÷ 13.4 TB/s = 23.9 ms, the same as before, because the memory is equally full. A token costs twice as much, since only half as many requests share the step.
5.  Rare stalls, for instance because long prompts of other users are computed in one piece, or because requests are interrupted when the blocks run out. Request the longest interval for each request and compare its time with the arrival of long prompts and with preemptions (§3, §4, §6).
6.  In a closed loop, clients wait for their answers, so the queue remains short. The test may also count from admission and not from arrival, use shorter prompts, or repeat prompts that are already in the cache (§3).
7.  The caches of the 32 answers take 3.2 ms, and the prompt adds at most 0.2 ms. This leaves 26.6 ms for the layers, or 26.6 ms × 3,956 TFLOP/s ÷ 140 GFLOP = about 750 tokens. The traffic requires 240 prompt tokens and 32 others in each step, so this is sufficient. Since the calculation is a lower bound, the budget has to be confirmed by a measurement and will probably be smaller.
8.  Version and date of both engines, model and number format, hardware, lengths of prompts and answers, the share found in the cache, open or closed loop, the latency objective, and who chose the settings of the other engine (§8).

## 12. Limits of the evidence

**Our calculations are lower bounds.** They contain the peak rates of the hardware and omit the communication, the CPU, and the arithmetic of attention. In two published cases with a similar model, steps for few requests took about five times as long (§2). Neither paper states the number format or the causes. In a third, with 72 billion parameters on four H800s, the factor was only 1.6 if the weights have two bytes (see Lecture 7.4 §11). The direction of each effect is more reliable than its size. The balance point lies higher in practice. For LLaMA2-70B on A100s, the authors of Sarathi-Serve calculated about 200 tokens and measured 500 to 600 when the model was divided among more GPUs, which they attribute to fixed overheads [Agrawal et al. 2024b, Section 3.1 Cost Analysis of Prefill and Decode].

**Most measurements come from the developers of the measured system.** They chose the model, the load, and the settings of the other systems. Some authors measured vLLM without developing it (§2, §6). But apart from the benchmarks in §8, we have an independent comparison only for the masks of §7, and it covers two versions of 2025.

**The basic papers are old.** Continuous batching, blocks, and chunked prefill were measured in 2022 to 2024 on A100 GPUs, with older models. The mechanisms are still in use, but the factors have to be measured again. We describe Orca through later papers and did not read it.

**The example is simple.** All requests have the same length and arrive evenly. Real lengths vary, and requests arrive in bursts. Both make scheduling more difficult.

Evidence for the main statements

| Statement                                                         | Source                                 | Kind of source                                       | Year       |
|:------------------------------------------------------------------|:---------------------------------------|:-----------------------------------------------------|:-----------|
| Steps for a 70B model on eight H100s, and the effect of the batch | Patel et al., Splitwise                | conference paper, own measurement                    | 2023       |
| Steps for a 70B model on four H200s                               | Jiang et al., Refit                    | preprint, own measurement of vLLM                    | 2026       |
| Stalls, pieces of prompts, token budget                           | Agrawal et al., Sarathi-Serve          | conference paper of the developers                   | 2024       |
| Pauses that the median does not show                              | Raina et al., AMD                      | preprint of a vendor                                 | 2026       |
| Goodput, and the objection to pieces                              | Zhong et al., DistServe                | conference paper of the developers of another method | 2024       |
| Quality of experience                                             | Liu et al., Andes                      | preprint of the developers                           | 2024       |
| Unused reserved memory, blocks, preemption                        | Kwon et al., vLLM                      | conference paper of the developers                   | 2023       |
| Cost of blocks                                                    | Prabhu et al., vAttention              | conference paper of the developers of another method | 2024       |
| Work of the CPU, separate process                                 | vLLM project                           | announcement of the developers                       | 2025       |
| Recorded steps                                                    | LMSYS, vLLM project                    | reports and documentation of the developers          | 2026       |
| Masks                                                             | Dong et al., XGrammar, and SqueezeBits | paper of the developers, and an independent test     | 2024, 2025 |
| Conditions of measurement                                         | eBay team at MLSys, MLCommons          | operator, and a consortium of the industry           | 2026       |
| Change of a schedule for agents                                   | SemiAnalysis                           | analysts, with contributions of vendors              | 2026       |

## Further reading

- Agrawal et al., *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve* (2024), sections 2 to 4: the clearest description of stalls and of the token budget (Agrawal et al. 2024b).
- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (2023), sections 3 and 4: why memory limits the batch, and how blocks, block tables, and preemption work (Kwon et al. 2023).
- Patel et al., *Splitwise* (2023), section 3: measurements of the two phases on real traffic (Patel et al. 2023).
- Dong et al., *XGrammar* (2024), sections 1 to 3: why masks are expensive, and which part can be computed in advance (Dong et al. 2024b).

## References

- AgentX - InferenceXv3: Does the CUDA Moat Hold Up in Agentic. AgentX - InferenceXv3: Does the CUDA Moat Hold Up in Agentic Inferencing?. https://inferencex.semianalysis.com/blog/agentx-inferencexv3-does-cuda-moat
- Agrawal et al. 2024b. Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve. https://arxiv.org/abs/2403.02310
- Day 2 with llm-d: Measurements from Production. Day 2 with llm-d: Measurements from Production. https://llm-d.ai/blog/running-llm-d-in-production
- deepseek-ai/DeepInfer: doc/inference_deployment_qa.md. deepseek-ai/DeepInfer: doc/inference_deployment_qa.md. https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md
- Dong et al. 2024b. XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models. https://arxiv.org/abs/2411.15100
- Hwang et al. 2025a. MSCCL++: Rethinking GPU Communication Abstractions for AI Inference. https://arxiv.org/abs/2504.09014
- Jiang et al. 2026d. Refit: Model- and Workload-Driven Reconfiguration of Cross-Vendor Clusters for Cost-Efficient LLM Serving. https://arxiv.org/abs/2612.15982
- Kwon et al. 2023. Efficient Memory Management for Large Language Model Serving with PagedAttention. https://arxiv.org/abs/2309.06180
- Liu et al. 2024d. Andes: Defining and Enhancing Quality-of-Experience in LLM-Based Text Streaming Services. https://arxiv.org/abs/2404.16283
- LMSYS 2026, CUDA graphs in SGLang. Advanced CUDA Graph Techniques in SGLang. https://www.lmsys.org/blog/2026-08-17-advanced-cuda-graph/
- MEETING SLOS, SLASHING HOURS: AUTOMATED ENTERPRISE LLM OPTIM. MEETING SLOS, SLASHING HOURS: AUTOMATED ENTERPRISE LLM OPTIMIZATION WITH OPTIKIT. https://proceedings.mlsys.org/paper_files/paper/2026/file/4904fad153f6434a7bcf04465d4be2cc-Paper-Conference.pdf
- Patel et al. 2023. Splitwise: Efficient generative LLM inference using phase splitting. https://arxiv.org/abs/2311.18677
- Pennas et al. 2026. CacheSolidarity: Preventing Prefix Caching Side Channels in Multi-Tenant LLM Serving Systems. https://arxiv.org/abs/2603.10726
- Prabhu et al. 2024. vAttention: Dynamic Memory Management for Serving LLMs without PagedAttention. https://arxiv.org/abs/2405.04437
- Raina et al. 2026a. ROCm InferaSim: Cut LLM Serving Trial Costs and Deploy the Best Configuration. https://arxiv.org/abs/2611.04032
- SemiAnalysis InferenceMAX: vLLM and NVIDIA Accelerate Blackw. SemiAnalysis InferenceMAX: vLLM and NVIDIA Accelerate Blackwell Inference. https://vllm.ai/blog/2025-10-09-blackwell-inferencemax
- Serving DeepSeek-V4.1-Flash at Scale: vLLM Matches DeepInfer. Serving DeepSeek-V4.1-Flash at Scale: vLLM Matches DeepInfer and Scales to GB300 NVL72. https://vllm.ai/blog/2026-10-23-deepseek-v41-flash-pd-wide-ep
- SqueezeBits 2025, guided-decoding benchmark. Guided Decoding Performance on vLLM and SGLang. https://blog.squeezebits.com/guided-decoding-performance-vllm-sglang
- Standardizing Generative AI Service Evaluation: An API-Centr. Standardizing Generative AI Service Evaluation: An API-Centric Benchmarking Approach. https://mlcommons.org/2026/03/mlperf-endpoints-gen-ai-benchmarking/
- vLLM documentation, CUDA graphs. CUDA Graphs¶. https://docs.vllm.ai/en/stable/design/cuda_graphs/
- vLLM documentation, V1 user guide. vLLM V1¶. https://docs.vllm.ai/en/stable/usage/v1_guide/
- vLLM team 2025, V1 announcement. vLLM V1: A Major Upgrade to vLLM's Core Architecture. https://vllm.ai/blog/2025-01-27-v1-alpha-release
- Zheng et al. 2023. SGLang: Efficient Execution of Structured Language Model Programs. https://arxiv.org/abs/2312.07104
- Zhong et al. 2024. DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving. https://arxiv.org/abs/2401.09670
