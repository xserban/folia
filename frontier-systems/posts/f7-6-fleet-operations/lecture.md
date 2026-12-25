# Operating a serving fleet

Source: https://xserban.github.io/folia/frontier-systems/posts/f7-6-fleet-operations/ · Version 0.20 (2026-12-25) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Liu et al. 2026l, Section 2.4 Temporal Patterns], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*This lecture explains how many copies of a model a service needs, how requests are distributed among them, and how the service survives failures, overload, and faulty releases. Reading time about 45 minutes at the default depth, without the folded boxes. Choose a depth at the top of the page: Intuition (a short summary before each section, and no equations), Mechanism (the default, with worked numbers), or Research (all details). Closed boxes contain systems and formulas, and the text can be understood without them. Terms with a dotted underline have a short definition on hover. A small number after a statement leads to a note that names the source and the place in it. This lecture builds on 1.3 §6, which introduces the engine and the control plane, and on 7.1 to 7.3, which treat the engine, its caches, and separate machines for prefill and decode. Lecture 9.4 continues with the release of a model, and 9.5 with the response to incidents.*

## Introduction

A service receives 22 requests a second on average, and one copy of its model answers two a second. Eleven copies could therefore do the work of the whole day. If the operator runs exactly eleven, some users wait for more than six hours. The average contains the quiet night, and the capacity that is unused at night cannot answer the requests of the following afternoon.

Lectures 7.1 to 7.5 made one copy of a model fast. A service consists of many copies, and a second layer of software decides how many there are, which one receives a request, and what happens when one of them fails or when more requests arrive than all of them can process. The decisions of this layer determine both the cost of the service and its behaviour on a bad day.

**Running example.** A chat service uses the model of Lecture 7.1 with 70 billion parameters. Each copy runs on one server with eight H100s, twice as many as in Lecture 7.1. A request has a prompt of 3,840 tokens and an answer of 512. Between 8 requests a second arrive at night and 40 in the busiest hours. This demand, the capacity of a copy, and all times of the example are assumptions with round numbers, chosen so that every step can be followed by hand.

**Outline.** §1 determines the number of copies for one day, with a reserve for fluctuations, failures, and slow starts. §2 treats the choice of a copy for each request. §3 describes how a copy is started and removed. §4 explains how several customers share the same copies without affecting each other. §5 follows a small overload until the service collapses, and shows how this is prevented. §6 states what a fleet can promise about equal answers to equal requests. §7 treats faults that raise no alarm, and the gradual release of a new version.

marks what to remember. opens one of our own calculations. A blue line in the margin marks the running example.

A fleet is sized for its busiest hours, for the copies that are absent, and for the time that a new copy needs to start. The average load determines only the smallest possible cost.

## Background: engine, replica, and control plane

**In short.** One copy of the model with its accelerators and its engine is a replica. The control plane directs many replicas. It chooses one for each request, starts and removes replicas, and reacts to failures. Its decisions rest on signals that the engines report.

Lecture 1.3 §6 introduced the two programs that handle a request. The engine advances the requests inside one replica, and the control plane directs the replicas. Three of its parts occur throughout this lecture:

- The **router** chooses a replica for each request.
- The **autoscaler** changes the number of replicas.
- **Admission control** decides whether a request is accepted now, waits, or is refused.

Many open control planes run on Kubernetes, a system that starts programs on the machines of a cluster and restarts them after a failure.

### What one replica can do

The weights occupy 140 GB of the 640 GB in one server. The rest holds the caches of 372 requests, each counted with its average length of 4,096 tokens. By the model of Lecture 7.1 §2, such a replica would complete almost ten requests a second at the peak rates of the hardware.One replica at peak rates \| Requests that fit: (640 − 140) GB ÷ 1.342 GB = 372 \| Step of the full replica: 6.6 ms for the layers + 18.6 ms for the caches = 25.2 ms \| Time of the replica for one request: 68 ms for the prompt + 511 × 25.2 ms ÷ 372 = 103 ms \| 1 ÷ 0.103 s = 9.7 requests a second In two published tests with few requests, measured steps took about five times as long as calculated ones (see Lecture 7.1 §2), and for full batches the difference is uncertain. A full replica may also violate the latency objective. We therefore assume that a load test of our service has given **2 requests a second** as the highest rate at which the objectives are met. This assumption lies well below the calculated rate, but it does not follow from it.

This number, the *capacity* of a replica, is the basis of every calculation in §1. It has to be measured with the lengths of one’s own requests, with arrivals that do not wait for earlier answers, and against the latency objectives of the service (see Lecture 7.1 §3). It changes with the model, the engine, and the traffic.

Measure the capacity of one replica with your own traffic and within your latency objectives. A calculated rate is not sufficient for planning a fleet.

## 1. How many replicas a service needs

**In short.** Requests that arrive faster than they can be answered wait, and the queue grows for as long as this lasts. A fleet sized for the average load therefore builds up a queue during the whole day. The number of replicas follows from the busiest hours. To this the operator adds a reserve for fluctuations, for replicas that are absent, and for the growth of demand while a new replica starts.

Demand for a service follows the working day. In the traces of GitHub Copilot from June and July 2026, activity in the daytime reached four to five times the baseline level [Liu et al. 2026l, Section 2.4 Temporal Patterns]. The example has the same ratio, a factor of five between the night and the busiest hours.

### Average and peak

The day of the example has five periods:

| Hours       | Requests a second | Replicas needed without reserve |
|:------------|------------------:|--------------------------------:|
| 0 to 8      |                 8 |                               4 |
| 8 to 10     |                24 |                              12 |
| 10 to 16    |                40 |                              20 |
| 16 to 20    |                28 |                              14 |
| 20 to 24    |                16 |                               8 |
| **Average** |            **22** |                          **11** |

On average, 22 requests arrive in a second, and eleven replicas can answer them.Requests of the day \| Each hour contains 3,600 s \| 8 h × 8 + 2 h × 24 + 6 h × 40 + 4 h × 28 + 4 h × 16 = 64 + 48 + 240 + 112 + 64 = 528 \| 528 ÷ 24 h = 22 requests a second on average \| 22 × 86,400 s = 1.9 million requests \| 22 ÷ 2 = 11 replicas We follow a day with exactly eleven. On the first day, no request waits until 8 o’clock. Between 8 and 10, two requests a second remain unanswered, which seems harmless. From 10 to 16 it is 18 a second. At 20 o’clock 489,600 requests are waiting, and one that arrives at this moment is answered after 6.2 hours.The queue with 11 replicas \| Capacity: 11 × 2 = 22 requests a second \| 8 to 10 h: 2 a second too many, for 7,200 s: 14,400 \| 10 to 16 h: 18 a second for 21,600 s: 388,800 \| 16 to 20 h: 6 a second for 14,400 s: 86,400 \| Together 489,600 requests, ÷ 22 a second = 22,255 s, or 6.2 hours Only then does demand fall below the capacity. The queue shrinks during the whole night and is empty at 8 o’clock, when the next day begins.Until the queue is empty \| 20 to 24 h: 6 a second to spare for 14,400 s: 86,400 fewer \| 489,600 − 86,400 = 403,200 at midnight \| 0 to 8 h: 14 a second to spare: 403,200 ÷ 14 = 28,800 s, or 8 hours

From the second day on, all eleven replicas work without a pause, and all requests are answered at some time. The utilisation is 100%, and yet users wait for hours in the afternoon.

The average answers the question of how much work there is. The question of how long users wait depends on the order of events: capacity that was not used at 3 o’clock is lost, whereas a request that is not answered at 15 o’clock remains. A queue therefore grows for as long as arrivals exceed the capacity. With 18 replicas, the longest wait is still 40 minutes. Only 20 replicas remove the queue in this calculation (Figure 1).

**Figure 1.** One day of the example service. The number of replicas that is sufficient for the average load produces a queue of more than six hours, because demand exceeds the capacity from 8 to 20 o’clock. *Try:* add replicas until nobody waits. *Simplified:* demand is constant within each period, every day is the same, and every user waits however long it takes. Demand and capacity are assumed.

Size a fleet for the busiest hours. The average load only tells how many replica-hours of work the day contains.

### Reserves

Twenty replicas are sufficient only if demand is perfectly even, no replica is ever absent, and demand never rises faster than expected. Each of these conditions fails in practice.

**Fluctuation.** Within the busiest hours, some minutes bring more requests than others, and the router does not distribute them perfectly. A replica that is occupied close to its capacity has no room for this, and the waiting time increases steeply (see Lecture 7.3 §4). Operators therefore plan with a share of the capacity. In 24 simulated runs with random arrivals, equal requests, and one common queue, the longest wait in the busiest hours was between 12 and 53 s with 20 replicas, about 2 s with 21, and 0.5 s with 25. Real requests differ in length and wait in separate queues, so we keep a larger reserve and plan with 80%. DeepSeek works with the same number in a related rule: it removes no replicas while more than 80% of the quota is in use [deepseek-ai/DeepInfer: doc/inference_deployment_qa.md, Autoscaling & fault tolerance]. The appropriate share depends on the fluctuations of one’s own traffic and on the objective.

**Absent replicas.** A replica may be absent because it has failed, or because its engine is being updated. The remaining ones have to carry its load.

At 80%, the 40 requests a second require 25 replicas. With one more for a replica that is absent, the fleet has **26**.Replicas for the busiest hours \| 40 ÷ 2 = 20 replicas without any reserve \| At 80% of the capacity: 40 ÷ (2 × 0.8) = 25 \| One that may be absent: 25 + 1 = 26

Is one sufficient? At the rate of interruptions in the training of Llama 3, one in about 50,000 GPU-hours (see Lecture 5.1 §1), a fleet with 208 GPUs would lose a replica about every ten days.Failures in a fleet of 26 replicas \| 26 × 8 = 208 GPUs \| 50,000 h ÷ 208 = 240 h, or 10 days between two failures \| Absent for one day each time: 1 ÷ 10 = 10% of the days If a repair takes a day, one replica is absent on a tenth of the days, and two at the same time are rare. Whether servers for inference fail at this rate is not known to us.

Planned replacements may be more frequent than failures. In a pilot at IBM and Red Hat, one deployment changed 46 times within 30 days [Day 2 with llm-d: Measurements from Production, Day 2 with llm-d: Measurements from Production] while it was in service.

**Growth during a start.** A new replica does not help at the moment at which it is requested. The time until it is ready consists of the time in which the autoscaler reacts and the time of the start (§3). During this time the reserve has to absorb the growth of demand.

We assume one minute for the reaction and five for the start. The 26 replicas can answer 52 requests a second, 12 more than usual at this time of day. This is the reserve for fluctuations and for an absent replica, used a second time. Only if neither occurs does it cover a rise of up to 2 requests a second in each minute.Growth that the reserve covers \| 26 × 2 = 52 requests a second, 12 more than the 40 of the busiest hours \| 12 ÷ 6 minutes = 2 requests a second more in each minute If demand jumps to 60 at once, 2,880 requests are waiting when the new replicas are ready, and the next one to be answered has waited 48 s.A sudden rise to 60 requests a second \| 60 − 52 = 8 a second too many \| 8 × 360 s = 2,880 requests in the queue when the new replicas are ready \| Answered by then: 52 × 360 = 18,720, the requests of the first 18,720 ÷ 60 = 312 s \| The next one has waited 360 − 312 = 48 s No autoscaler can prevent this unless replicas start faster or some are kept ready.

| Step                  | Example                                  |                                                           Replicas |
|:----------------------|:-----------------------------------------|-------------------------------------------------------------------:|
| Work of the day       | 22 a second on average                   |                                                                 11 |
| Busiest hours         | 40 a second                              |                                                                 20 |
| Fluctuation           | plan with 80% of the capacity            |                                                                 25 |
| Absence of one        | failure or update                        |                                                                 26 |
| Growth during a start | 2 a second in each minute, for 6 minutes | covered by the 26, if none is absent and demand does not fluctuate |

From the average to the size of the fleet. All values are those of the example.

Replicas = busiest load ÷ capacity ÷ 0.8, plus those that may be absent. Then check whether the reserve covers the growth of demand during the time that a new replica needs.

### A fleet that follows the day

At night the example needs only six replicas, including the reserve. If the number follows the demand, the day costs 356 replica-hours in place of 624, or 57%.Replica-hours of one day \| Always 26: 26 × 24 = 624 \| Following the demand: 8 × 6 + 2 × 16 + 6 × 26 + 4 × 19 + 4 × 11 = 356 \| 356 ÷ 624 = 57% The daily rise is known in advance, so the replicas can be started by the clock, some minutes before they are needed. Signals are required for everything that the clock does not know.

The operator saves only if the released servers are used for something else or need not be paid for. DeepSeek described this for one day in February 2025. Its inference service ran on all nodes in the daytime, and at night nodes were given to research and training [DeepSeek 2025, inference system overview, ¶15]. The service occupied 278 nodes with eight GPUs at the peak and 226.75 on average [DeepSeek 2025, inference system overview, ¶15]. The average was thus 82% of the peak.Average and peak at DeepSeek \| 226.75 ÷ 278 = 82%

Start replicas for the known daily rise by the clock, and keep signals for the unexpected. Removing replicas at night saves money only if the servers have another use.

### The signal for a new replica

An ordinary web service starts more servers when their processors are busy. For a language model this signal is poor. A GPU appears busy whenever any kernel is running, also with a single request (see Lecture 1.4 §1). The memory for caches is no better indicator, since an engine that keeps old caches for reuse fills it on purpose.

Useful signals describe work that waits: the age of the oldest waiting request, the number of prompt tokens that are not in a cache, the number of running requests, and the measured latencies against their objectives. DeepSeek uses two of them. In its service with separate pools (see Lecture 7.3), the number of prefill machines follows from the tokens that were not found in the cache, and the number of decode machines from the running requests [deepseek-ai/DeepInfer: doc/inference_deployment_qa.md, Autoscaling & fault tolerance].

More replicas help only if they receive requests. Alibaba reports a burst in which the autoscaler enlarged a cluster to 4.9 times its size, and the time to the first token rose nevertheless [Wang et al. 2026o, Diverse and Changing Policies for LLM Scheduling in the Wild]. The new replicas had empty caches, and the router kept sending requests to the old ones, which held the caches, even after they had become overloaded [Wang et al. 2026o, Diverse and Changing Policies for LLM Scheduling in the Wild]. The engineers then excluded overloaded replicas before the choice [Wang et al. 2026o, Diverse and Changing Policies for LLM Scheduling in the Wild], and a later, larger burst was distributed evenly. Scaling and routing therefore have to be designed together, and the next section treats the second of them.

Scale on work that waits, and not on how busy the GPUs appear. After scaling, check that the new replicas actually receive requests.

## 2. Choosing a replica

**In short.** A router can send a request to the replica with the least work, or to the one that already holds the cache of its beginning. The second choice saves computing, until the queue of this replica takes longer than the saving. A router therefore has to know the waiting work, the stored beginnings, and which replicas can serve the request at all. Published measurements show large gains, but the best rule depends on the traffic and on the size of the cluster.

With 26 replicas, somebody has to decide which of them receives a request. If all requests were equal and nothing were stored, it would suffice to choose the replica with the least work. Requests to a language model are not equal: their lengths differ by factors of a hundred, and the same request can cost four times as much on one replica as on another, because the other already holds a part of it in its cache (see Lecture 7.2 §3).

### Load or cache

The example request is too short to show the conflict. Agents for programming send much longer ones. In the traces of GitHub Copilot, a median call has 61,000 prompt tokens, of which 49,500 are in the cache, and 179 tokens of output [Liu et al. 2026l, Section 4.1 LLM Call Basics]. These are separate medians, so the combination is an illustration.

Such a call can go to replica A, which holds the 49,500 tokens, or to replica B, which is idle and holds nothing. A has to compute 11,500 tokens and B all 61,000. At peak rates this takes 0.41 s on A and 1.70 s on B.The same call on two replicas \| Matrix products: 140 GFLOP for each token. Attention at position p: 4 × 8,192 × 80 × p operations, or 160 GFLOP at 61,000 \| With the cache: 11,500 new tokens, 1.61 + 1.67 = 3.28 PFLOP \| Without it: 61,000 tokens, 8.54 + 4.88 = 13.4 PFLOP \| ÷ 7.91 PFLOP/s = 0.41 s and 1.70 s \| Difference 1.28 s, or 3.1 calls of the first kind (At this length the arithmetic of attention exceeds that of the matrix products and is included.)

If A is free, it is clearly better. If other prompts are waiting there, the call has to wait for them first. The advantage of A is used up when 1.28 s of prefill are waiting in its queue. This is the work of about three calls of the same kind. From then on, the first token comes sooner from B, although B computes four times as much for it.

Both times are lower bounds, and a real engine needs longer. If it is slower by the same factor on both replicas, the limit remains at about three calls. A router that ignores the cache computes the same text again and again. A router that always follows the cache sends popular beginnings to a few replicas and lets the others idle, as in the burst at Alibaba (§1).

Prefer the replica with the cache as long as its waiting work exceeds that of the others by less than the prefill that the cache saves.

### What a router has to know

The comparison above required four facts. A router learns them from the engines, which report them regularly.

| Fact                                                        | Question it answers                              | If it is missing or wrong             |
|:------------------------------------------------------------|:-------------------------------------------------|:--------------------------------------|
| Model, version, context length, and adapter of each replica | Which replicas can serve this request correctly? | wrong answers without an error (§7)   |
| Prompt tokens that wait and are not in the cache            | How long until the prefill begins?               | long prompts pile up on one replica   |
| Running requests and free memory                            | How fast will the answer be written?             | slow answers, or interrupted requests |
| Stored beginnings                                           | How much of the prompt is already computed?      | the same text is computed repeatedly  |

The number of requests alone is a poor measure of load, since one prompt can contain a hundred times as many tokens as another.

All of this information is slightly out of date when it is used. If many routers see the same idle replica, they may all choose it at once. A common remedy is the power of two choices: each request compares two replicas drawn at random and takes the less loaded one. A router that has just started must first learn the stored beginnings. In the pilot at IBM and Red Hat, a new router loads the list of stored blocks from every engine, which takes about ten seconds [Day 2 with llm-d: Measurements from Production, A new router starts with the cache already indexed\[\](https://llm-d.ai/blog/running-llm-d-…].

A router first excludes the replicas that cannot serve the request, and then compares waiting tokens, memory, and stored beginnings.

### Rules in use, and their measurement

Three ways of combining load and cache are in use.

**A threshold or a weight.** The router prefers the replica with the cache until its load exceeds that of the others by a set amount, or it adds both values with weights. These numbers have to be tuned. At Alibaba, 454 clusters used 44 different settings [Wang et al. 2026o, Diverse and Changing Policies for LLM Scheduling in the Wild]. On 32 replicas, weights tuned for 32 carried 43% more load than weights tuned for 4 [Wang et al. 2026o, Introduction]. A rule tested on a small cluster can therefore fail on a large one.

**A product.** The rule LMETRIC, by authors from Shanghai Jiao Tong University and Alibaba, multiplies the prompt tokens that a replica would have to compute, including those already waiting there, by the number of its requests, and chooses the smallest result. A weight would change all products by the same factor, so there is nothing to tune [Simple is Better: Multiplication May Be All You Need for LLM, Section 1 Introduction]. On one day in May 2026, Alibaba sent a third of the traffic of one cluster to this rule [Simple is Better: Multiplication May Be All You Need for LLM, Section 6.3 In-production Evaluation]. Compared with the previous one, the mean time to the first token was 39% lower, and the mean time per output token 51% lower [Simple is Better: Multiplication May Be All You Need for LLM, Section 6.3 In-production Evaluation]. This is one day of one model, measured by the operator. The authors also name a case in which the product fails, extreme concentration on a few stored beginnings [Simple is Better: Multiplication May Be All You Need for LLM, Section 1 Introduction]. Their router detects it and then considers only the load.

**A cache for all.** If every replica can read every stored cache, the router needs to consider only the load. DeepSeek keeps the caches on a storage cluster, so that any engine can use any beginning, and no request is tied to a replica [deepseek-ai/DeepInfer: doc/inference_deployment_qa.md, Data-parallel load balancing]. The difficulty moves to the storage and its network (see Lecture 7.2 §4). An intermediate form is used in the pilot at IBM and Red Hat: if the replica with the cache is busy, another one receives the request and copies the blocks from it, in a median of 25 ms [Day 2 with llm-d: Measurements from Production, The stack starts from five measured features and adds six\[\](https://llm-d.ai/blog/running…].

Test a routing rule at the size of the real cluster and with its own traffic, and repeat the test when either changes.

Three open routers, by documentation of version 0.7 and a code review

Dynamo, llm-d, and the router of SGLang are open programs that consider both the load and the cache. The first two are described here by their own documentation, the third by a practitioner who read its code.

- **Dynamo (NVIDIA)** sends a request to the replica with the highest hit rate while it keeps the load balanced [NVIDIA, Dynamo v0.7 architecture docs, Key benefits].
- **llm-d** scores the replicas by current measurements, stored caches, and configured policies [llm-d v0.7 architecture docs, Core Components\[\](https://llm-d.ai/docs/0.7/architecture#core-components)].
- **SGLang’s router**, in one of its two modes, leaves the replica with the cache only if its load is larger than that of the others both by a factor and by an absolute amount [Lu 2026, SGLang router post, 5. How cached prefixes change the decision].

LMETRIC’s authors programmed the rules of vLLM, Dynamo, and llm-d again in one framework and found their own ahead in most of their tests. This compares rules, and not the products. An independent comparison of the products is not known to us.

The three combine the same two signals. Their thresholds and weights are the part that has to fit your traffic.

## 3. Starting and removing replicas

**In short.** A new replica has to load the weights and prepare its engine before it can answer. The weights of the example can be transferred in less than a second or in half a minute, depending on where they are stored. The preparation of the engine can take longer than either. Removing a replica also takes minutes, because its running answers have to be completed. Models that occupy several servers can start only when all their parts have a place.

The size of the reserve in §1 depended on six minutes that we assumed. If a replica were ready after one minute, the same reserve would cover a rise six times as steep.

### The parts of a start

A start has four parts:

1.  **A server.** The control plane finds free accelerators and downloads the program, if it is not yet there.
2.  **The weights.** They are transferred from a store into the memory of the accelerators.
3.  **The engine.** It compiles kernels, records its steps (see Lecture 7.1 §5), opens connections, and allocates the memory for caches.
4.  **The first requests.** The caches are empty, so prompts that would be mostly cached elsewhere are computed completely.

The second part can be estimated as the bytes divided by the bandwidth of the slowest connection on the way.Loading 140 GB \| Remote storage: 140 ÷ 5 GB/s = 28 s \| Local disks: 140 ÷ 12 GB/s = 12 s, or 140 ÷ 60 GB/s = 2.3 s \| Host memory: 140 ÷ 512 GB/s = 0.27 s

| Place of the 140 GB                        |                                                                     Bandwidth | Shortest time |
|:-------------------------------------------|------------------------------------------------------------------------------:|--------------:|
| Remote storage                             | 5 GB/s [Fu et al. 2024, Section 2.3 Challenges with Serverless LLM Inference] |          28 s |
| Disks in the server, as in one test system |        12 GB/s [Fu et al. 2024, Section 7.2 ServerlessLLM Checkpoint Loading] |          12 s |
| Disks in a server with PCIe 5.0            |                       60 GB/s [Fu et al. 2024, Section 3.1 Design Intuitions] |         2.3 s |
| Memory of the host                         |                      512 GB/s [Fu et al. 2024, Section 3.1 Design Intuitions] |         0.3 s |

Lower bounds for loading the weights into one server with eight GPUs. The bandwidths are from the authors of ServerlessLLM (Fu et al. 2024).

Programs reach these times only if they read large contiguous pieces. With PyTorch, the same authors measured 84 s for a model with 70 billion parameters [Fu et al. 2024, Section 2.3 Challenges with Serverless LLM Inference] from disks in the server.

The third part is easily overlooked. A practitioner timed the start of a small model of 13 GiB on one H200. The weights took 5 s, the recording of the steps 47 s, and the start of the program 27 s [Shivank, Dynamo Snapshot measurement, Results].

We have no such measurement for the example model, and use these 74 s as an illustration. The start then takes 102 s with weights from remote storage and 74 s with weights from the memory of the host.A faster load, and the whole start \| From remote storage: 28 + 74 = 102 s \| From host memory: 0.3 + 74 = 74 s \| 74 ÷ 102 = 73% Loading has become a hundred times faster, and the whole start only 27% shorter. The five minutes assumed in §1 contain, in addition, the time to find a server and to download the program.

Lecture 1.3 §6 has a measured case with the same lesson.

Measure the parts of a start separately and shorten the largest one. Faster storage does not help if the preparation of the engine takes most of the time.

### Shortening a start

Three measures correspond to the parts:

- **Bring the weights close.** They are stored in the server before they are needed, or copied from a replica that is already running [NVIDIA, ModelExpress documentation, ModelExpress].
- **Prepare the engine once.** Compiled kernels are stored and reused, fewer sizes of steps are recorded, or the state of a complete engine is saved and restored.
- **Keep some replicas ready.** This is the simplest measure and the most expensive one. DeepSeek keeps free machines in reserve and more replicas online than calculated [deepseek-ai/DeepInfer: doc/inference_deployment_qa.md, Autoscaling & fault tolerance].

Restoring a complete engine from a saved state

NVIDIA’s Dynamo can save the process of an engine that has finished its preparation, including the state of the GPU, and restore it on another server. The practitioner’s small model then answered its first request after 13.3 s and not after 106.1 s [Shivank, Dynamo Snapshot measurement, TL;DR]. The saved state was already on a disk in the server, and repeated attempts probably read it from the memory of the host [Shivank, Dynamo Snapshot measurement, Limits / where it doesn’t apply], so a first one on another server would take longer.

The method had three limits in 2026. First, the state contains the weights, so its size matters again. For larger models, restoring could take longer than an ordinary start [NVIDIA, Dynamo Snapshot post, Optimization \#2: Speeding up CRIU]. NVIDIA reported improvements that reduce one such case from 119 s to 15 s [NVIDIA, Dynamo Snapshot post, Results], but they were not yet part of the product [NVIDIA, Dynamo Snapshot post, Optimization \#2: Speeding up CRIU]. Second, replicas with several GPUs, as in our example, were supported only as an experiment [Shivank, Dynamo Snapshot measurement, Limits / where it doesn’t apply]. Third, connections of the fast network cannot be saved [Shivank, Dynamo Snapshot measurement, Limits / where it doesn’t apply], which excludes replicas that depend on them.

A saved engine avoids the preparation. Check how large the saved state is and whether your replica uses connections that cannot be restored.

Weights in the server, stored kernels, and a few replicas kept ready shorten the time until help arrives. The first two are cheaper.

### Removing a replica

A replica that is no longer needed still has running answers. The router stops sending requests to it, and the replica completes what it has begun. In the pilot at IBM and Red Hat, this took 98 s for a group for prefill and 169 s for one for decode, as medians [Day 2 with llm-d: Measurements from Production, The deployment changes while it serves\[\](https://llm-d.ai/blog/running-llm-d-in-productio…]. A single very long answer can delay it much further. DeepSeek therefore waits for one minute and then transfers the unfinished requests, with their caches, to other engines [deepseek-ai/DeepInfer: doc/inference_deployment_qa.md, Autoscaling & fault tolerance].

The replica takes its stored caches with it. The next messages of its conversations have to be computed from the beginning elsewhere, unless the caches lie in a common store.

Let a replica finish its answers before it is removed, and set a limit after which the rest is moved. Expect more prefill on the others afterwards.

Moving a running request without a pause

A cache of several gigabytes cannot be copied between two steps. Llumnix, a research system of 2024, uses the fact that a cache only grows at its end [Sun et al. 2024d, Section 4.2 Live Migration of LLM Requests]. It copies the finished part while the answer continues, then the part that was written during this copy, and so on, until only the last step remains. In a test with models of 7 and 30 billion parameters, the pause was about 20 to 30 ms and hardly depended on the length [Sun et al. 2024d, Section 6.2 Migration Efficiency], for lengths of up to 8,000 tokens. Such a system can also move requests away from a crowded replica. The method does not apply directly to models with a recurrent state (see Lecture 3.2 §4), since this state is overwritten at every step. This is our inference.

A cache that only grows can be copied while it is used, so that the user hardly notices the change of the replica.

### Replicas that need several servers

Models with wide expert parallelism occupy many servers (see Lecture 7.3 §5), and with separate pools for prefill and decode neither pool is of use without the other. DeepSeek states 64 GPUs for prefill and 64 for decode as the smallest efficient unit for V4.1 Flash [deepseek-ai/DeepInfer: doc/inference_deployment_qa.md, Inference system overview]. If a scheduler places the parts one after another, two such units can each hold half of the free servers and wait for the other half forever. Gang scheduling, the placement of all parts or none, avoids this. It was known from training (see Lecture 5.5 §2). Large units also make every step in §1 coarser: the fleet grows by 128 GPUs or not at all, and a reserve of one unit is a larger share of the whole.

Place all parts of a replica together or none of them. The larger the unit, the more expensive its reserve.

## 4. Tenants on shared replicas

**In short.** Customers who use the same model can share its replicas, also if each of them has adapted the model with a small set of additional weights. Sharing avoids many fleets that are idle for most of the day. It creates three duties: no tenant may take the capacity of the others, no cache or setting may reach a request to which it does not belong, and memory may be given to a new request only after every transfer into it has ended.

A *tenant* is a customer, a team, or an application whose requests are served together with those of others. The example service has 26 replicas for its peak. If each of a hundred customers had a fleet of their own, each of these fleets would need its own reserve, and most would be idle for most of the day. Sharing reduces the reserves, since the fluctuations of different customers partly cancel. The common daily rhythm (§1) remains.

### One model with many adapters

Customers often want a model that is adapted to their own data. A complete copy of the weights for each of them would again require separate replicas. A *low-rank adapter* (LoRA) avoids this: the common weights stay unchanged, and each adapted matrix receives two narrow matrices beside it, whose product is added to its result.

An adapter of rank 16 on the attention matrices of the example model has 131 MB, about a thousandth of the 140 GB of the model.Size of an adapter of rank 16 \| Queries and outputs: 2 × (8,192 + 8,192). Keys and values: 2 × (8,192 + 1,024). Together 51,200 numbers for each layer and unit of rank \| 51,200 × 16 × 80 layers × 2 bytes = 131 MB \| 100 adapters: 13.1 GB, the cache of 10 requests with 4,096 tokens A hundred of them occupy as much memory as the caches of ten requests, whereas a hundred adapted copies of the whole model would have 14 TB.

Memory is therefore not the difficulty. The engine is fast because all requests of a batch use the same matrices, and requests with different adapters do not. The common part, almost all of the work, can still be computed together. The small part requires its own kernel, or the engine would have to process the customers one after another.

Kernels and memory for many adapters

Two research systems of 2023 solved the problem in similar ways. The kernel of Punica computes the small products of different adapters in one operation. Its authors observed negligible differences between a batch with one adapter and a batch with many [Chen et al. 2023c, Section 1 Introduction]. Without such a kernel, an engine of that time fell from 457 tokens a second for the common model to 21 to 25 with several adapters [Chen et al. 2023c, Section 7.2 Text generation, ‘Serving 70B models with tensor parallelism’] (70 billion parameters on eight A100s).

S-LoRA keeps all adapters in the memory of the host, and only those of the running requests on the GPU. It served 2,000 adapters at once [Sheng et al. 2023, Section 7.2 End-to-End Results on Synthetic Workloads] with a model of 7 billion parameters on one GPU. An adapter that has to be fetched first delays its request, which affects customers with few requests most. Their latency should be measured separately.

Mixed batches need a kernel for many adapters. Adapters that are used rarely can wait in the memory of the host.

Adapters let many customers share one copy of the model. Each adds a thousandth of its size and a small amount of arithmetic.

### Shares of the capacity

If one tenant suddenly sends a hundred times as many requests, a common queue passes the delay on to everyone. Two measures are common practice and limit this. The queue is divided by tenant and serves them in turn, so that a tenant waits mainly behind its own requests. And requests receive a priority: a person who waits for an answer comes before a nightly evaluation of documents.

In the pilot at IBM and Red Hat, requests wait separately for each tenant within each priority, and those without urgency are held back as the capacity fills [Day 2 with llm-d: Measurements from Production, Flow control decides who waits when the pool fills\[\](https://llm-d.ai/blog/running-llm-d-…]. When one tenant with batch work went from 9 to 950 requests a minute for five hours, the 90th percentile of the time to the first token for interactive requests rose from 3.7 s to a median of 4.7 s [Day 2 with llm-d: Measurements from Production, Flow control decides who waits when the pool fills\[\](https://llm-d.ai/blog/running-llm-d-…].

Queue by tenant and by priority. A burst of one customer then delays mainly this customer.

### Separation of data

Whatever a replica stores or shares between requests can reach the wrong one. The operator has to answer the same question for each of these places: how is it ensured that only the right request uses this?

| Shared thing                        | What could go wrong                                                                                                                         | Protection                                                                                      |
|:------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------|
| Stored caches                       | A cache looked up only by its tokens reaches a tenant with another adapter [Ecitis, serving many LoRA adapters, Correctness across tenants] | tenant, adapter, and version belong to the key                                                  |
| Response times                      | they reveal that a beginning is stored                                                                                                      | separate caches for each tenant (see Lecture 7.2 §3)                                            |
| Settings of a request               | One temperature is applied to the whole batch [Ecitis, serving many LoRA adapters, Correctness across tenants]                              | settings stay with the request, tests with mixed batches                                        |
| Memory that is filled by a transfer | a request reads memory that was not filled for it, or a late write reaches the cache of another request                                     | stop rejected requests before the transfer, and free memory only after the last write has ended |

Places in which requests of different tenants meet, after a practitioner’s guide (Ecitis, serving many LoRA adapters) and the case below.

The first fault of the last row occurred in a public service. Our only source is the SGLang project, whose engine Cloudflare used. It refers to Cloudflare’s own report, which we have not read.

- **When and what.** Between 27 August and 9 September 2026 [LMSYS 2026, SGLang request isolation, Impact and affected deployments], requests to one model that were too long for the memory of the prefill pool could return content from the session of another user [LMSYS 2026, SGLang request isolation, Impact and affected deployments].
- **Cause.** The permitted context was longer than the memory for it. A request that had been marked for rejection still continued to the decode pool, which could then read memory that had not been filled for it [LMSYS 2026, SGLang request isolation, What happened].
- **Response.** An external researcher reported the fault. Cloudflare closed public access on 9 September, enlarged the memory, changed the engine to return an error, and reopened the model that evening after tests [LMSYS 2026, SGLang request isolation, Immediate remediation and upstream fix]. The project also corrected the engine, which protects operators who install the newer version.

During the work on it, the project closed a related gap. If a client disconnects during a transfer between the pools, the last write may still be on its way. Earlier versions returned the memory at once, so that the write could arrive in the cache of another request, without any error message [LMSYS 2026, SGLang request isolation, Background]. According to the project, this was rare in typical loads and far more likely with long contexts [LMSYS 2026, SGLang request isolation, Background]. The memory is now held until the sender has confirmed the end or a time limit has passed (LMSYS 2026, SGLang request isolation). The project adds that any engine with such transfers has to solve this problem [LMSYS 2026, SGLang request isolation, The Problem: When Is a KVCache Slot Actually Free?].

An operator can check three points without knowledge of any particular fault. The permitted context must not exceed the memory of either pool, and the service should refuse to start otherwise. A rejected request must end with an error on every path, including the one between the pools. And test requests that contain a unique mark can be sent under different tenants, with interruptions, while a program searches all other answers for these marks.

Make the tenant part of the key of everything that is stored, reject requests before they enter the pools, and free memory only after the last write has ended.

## 5. Failures and overload

**In short.** When a replica fails, its running requests lose their caches, but they can continue elsewhere if the written tokens were kept outside the engine. A small lack of capacity can be more dangerous than the loss itself. Users give up and send their requests again, the engine keeps computing answers that nobody awaits, and the overload can continue after its cause has been repaired. The protection is a limited queue that refuses some requests early.

Every replica fails at some time, and demand sometimes exceeds the plan.

### What a failure loses

In training, one failure stops the whole computation (see Lecture 5.1). Replicas in a fleet are independent, and only the requests on the failed one are affected. They lose their caches. Four ways of continuing differ in what was saved before:

| Method                      | Saved before the failure              | Cost after it    | For the user           |
|:----------------------------|:--------------------------------------|:-----------------|:-----------------------|
| Send the request again      | the prompt                            | the whole answer | the answer starts anew |
| Compute the cache again     | prompt and written tokens             | one prefill      | a short pause          |
| Move the cache              | nothing, works only for planned stops | a transfer       | hardly noticeable      |
| Restore a copy of the cache | a continuous copy in another memory   | a transfer       | a short pause          |

A failed replica had 40 running answers. If their tokens were kept, 25 other replicas can compute the caches again in little more than a tenth of a second each.Continuing 40 answers elsewhere \| One context: 4,096 tokens × 140 GFLOP ÷ 7,912 TFLOP/s = 72 ms \| 40 × 72 ms = 2.9 s of one replica \| Distributed over 25 replicas: 0.12 s The difficulty is therefore not this work. It is the load of the following minutes, which one replica fewer has to carry.

The second method needs no additional memory for caches. Whether the continued answer is the same as the one that would have been written is treated in §6. DeepSeek’s engines with many experts stop completely when one GPU fails [deepseek-ai/DeepInfer: doc/inference_deployment_qa.md, Autoscaling & fault tolerance], and the service relies on spare engines and on sending requests elsewhere, and not on a faster restart [deepseek-ai/DeepInfer: doc/inference_deployment_qa.md, Autoscaling & fault tolerance].

Faster return of a failed replica

Four systems shorten the time in which a replica is absent. All results are the authors’ own, and they measure different events, so they do not rank the systems.

- **The program fails and the GPU does not.** In a preview of NVIDIA’s Dynamo, a second engine waits beside the first one and uses the same weights in memory. After an injected failure, the replica answered again after 7.3 s and not after 283 s [NVIDIA 2026, shadow engine recovery, Results]. Failures of the hardware are not covered.
- **One GPU of a replica fails.** RaidServe continues on the other seven and fetches the lost part of the cache from a copy in the host. In addition, the seven reload only those weights that they do not yet hold. Restoring the state took 120 ms with both measures and 530 ms with the copy alone, against 22 s if the cache is computed again and the weights are reloaded [RaidServe, MLSys, Section 4.3.2 Memory and Compute Balancing].
- **GPUs of a wide expert group fail.** The prototype EEP continues without them after 6 to 11 s [Sun et al. 2026d, 6.3. Failure Recovery Performance, ‘Recovery is fast and bounded’], in tests with one to sixteen failed GPUs, where a restart took 348 s. When the repaired ones return, the service pauses again, for 4 to 15 s [Sun et al. 2026d, Figure 11]. For a planned change of size, the developers of vLLM report 0.82 s of interruption when 16 GPUs became 20, and 1.96 s on the way back [Achieving near-zero-downtime scaling in Elastic Expert Paral, Achieving near-zero-downtime scaling in Elastic Expert Parallelism].
- **The cloud takes a server back.** Spare capacity is cheaper and is withdrawn after a notice, for example of 30 seconds [Miao et al. 2023b, 1. Introduction]. SpotServe uses this time to rearrange the model on the remaining servers. In a test, costs fell by up to 54%, and the 99th percentile of latency rose by up to 90% [Miao et al. 2023b, 6.2. Comparison on Stable Workload, ‘Monetary cost comparison’].

The absence can be reduced from minutes to seconds if weights, a prepared engine, or a copy of the cache survive the failure.

Keep the prompt and the written tokens outside the engine. Then a failure costs one prefill for each request, and spare replicas carry the load.

### From a small overload to a collapse

A lack of 4% of the capacity seems harmless. The following time line shows how it can stop a service completely, although 24 of 26 replicas work without interruption.

On an unusually busy day, 50 requests a second arrive. The 26 replicas can answer 52. At minute 0, two replicas fail, and the others can answer 48. The replacements need 20 minutes this time.

We make two assumptions. A user, or the program that acts for the user, gives up after 30 s without a first token and sends the request again, at most twice. The service does not notice that somebody has given up and computes the old request as well. An answer is in time if it begins within these 30 s.

| Time                   | Arrivals a second |             Waiting requests | Answered in time |
|:-----------------------|------------------:|-----------------------------:|-----------------:|
| before                 |                50 |                            0 |              all |
| minute 0               |                50 |          grows by 2 a second |              all |
| minute 12              |                50 |        1,440, a wait of 30 s |     just in time |
| 12.5                   |               100 |                        1,500 |    the last ones |
| 13                     |               150 |                        3,060 |             none |
| 20, replacements ready |               150 | 45,900, a wait of 15 minutes |             none |
| 40                     |               150 |                      163,500 |             none |

For twelve minutes the queue grows, and nobody complains.When clients give up \| 48 requests a second × 30 s = 1,440 in the queue \| 1,440 ÷ 2 a second = 720 s, or 12 minutes Then the wait reaches 30 s, and the first requests are sent again. Each user now causes two arrivals, and later three. The queue grows fifty times as fast as before.The queue after 20 minutes \| After 12.5 minutes: 750 s × 2 = 1,500 \| Half a minute with 100 arrivals a second: + 30 × 52 = 1,560, together 3,060 \| Seven minutes with 150: + 420 × 102 = 42,840, together 45,900 \| 45,900 ÷ 52 = 883 s, or 15 minutes The replacements arrive at minute 20 and change nothing: 150 requests a second arrive, and 52 can be answered.

From minute 12.5 on, every replica works at its full capacity, and all of its work is useless, because each answer is completed for somebody who has already left. After minute 20, the cause has been repaired, the capacity is again larger than the original demand, and the service remains down. Such a state, which outlasts its cause, is called *metastable*. In this calculation the queue begins to shrink only when fewer than 17 users a second arrive.Demand at which the collapse ends \| Each request arrives three times \| 52 ÷ 3 = 17 requests a second

The queue itself is responsible. It delays every request until it is worthless. If the service accepts only as many requests as it can begin within 5 s and refuses the others immediately, it refuses 4% of the requests for 20 minutes and answers all others in time (Figure 2).With a limited queue \| Queue of at most 5 s × 48 = 240 requests \| Refused: 50 − 48 = 2 a second, or 4%

This result depends on the assumptions. No collapse occurs if the replacements are ready within 12 minutes, if users wait for 60 s, or if the service deletes requests that have been given up. On an ordinary day with 40 requests a second, 24 replicas are sufficient. If nobody repeats, the service recovers 7.5 minutes after the repair. If users give up after 10 s, however, the collapse begins after about four minutes. The limited queue keeps its advantage if refused users return.

**Figure 2.** Requests answered in time while two of 26 replicas are absent, with and without a limit on the queue. If they are absent for 20 minutes and users send again twice, the service without a limit stops answering in time after 12 to 13 minutes and does not recover. *Try:* let the replacements arrive after 12 minutes and then after 13, or let nobody send again. *Simplified:* arrivals are even, all requests are equal, refused requests do not return, and the service computes every request that it has accepted. All numbers are assumed.

If the wait exceeds the patience of the users before the repair, repeated requests can turn a lack of 4% into a complete outage. The queue and the repetitions then keep each other alive.

### When caches are lost

Agents add a second loop, which needs no repeated requests. A session of an agent consists of many calls, and each call finds the context of the previous one in the cache. If too many sessions are open, their caches no longer fit, and the engine deletes some of them. The next call of such a session has to compute its whole context. It occupies the replica for longer, the session stays open for longer, and the memory remains crowded.

A preprint of December 2026 examined this with traces of real agents, in simulation and in one test on a real server [Chung et al. 2026b, Section 6 Preventing Metastability with RampMeter]. After a burst of 20 minutes, the share of tokens found in the cache fell from about 90% to almost zero and did not recover [Chung et al. 2026b, Section 5.2 Metastability after Bursts], and each call needed three to four times the GPU time [Chung et al. 2026b, Section 5.2 Metastability after Bursts]. The rate of calls answered within the objectives dropped to zero and stayed there [Chung et al. 2026b, Section 5.2 Metastability after Bursts].

These results are medians over several runs. In one of the two traces, no burst of 5 minutes caused a collapse [Chung et al. 2026b, Section 5.2 Metastability after Bursts], and after 20 minutes 6 of 14 runs recovered [Chung et al. 2026b, Section 6 Preventing Metastability with RampMeter]. Chat requests that shared no caches recovered within 13 to 30 minutes [Chung et al. 2026b, Section 5.1 What Changes with Agentic Traces].

Two results of the preprint matter for the operator. The occupancy of the memory gave no warning, since stored caches fill it to more than 99% also in normal operation [Chung et al. 2026b, Section 5.3 Estimating the Collapse with KV Pressure Model]. And a limit on single requests is not sufficient, because every call of an open session that is refused leaves its session open. The authors admit whole sessions: a new one begins only if the memory expected for all open ones allows it. The collapse then persisted in only one of 160 runs [Chung et al. 2026b, Section 6 Preventing Metastability with RampMeter], but new sessions during the burst waited for 22 to 35 minutes [Chung et al. 2026b, Section 6 Preventing Metastability with RampMeter] at the median. We know of no operator who has reported such a collapse from its own service.

For agents, limit the number of open sessions. A replica that has lost its caches needs several times the work for the same calls.

### Measures against a collapse

The time line shows where each measure acts:

1.  **Limit the queue by the waiting time.** A request that cannot begin in time is refused at once.
2.  **Stop work that nobody awaits.** If a client disconnects or the time limit passes, the request leaves the queue or the batch. Its memory is freed by the rule of §4.
3.  **Restrict repetition.** It is common practice that clients repeat rarely, wait longer before each attempt, and add a random part to the wait, so that they do not all return together. OpenAI, writing about its databases, warns of short intervals between attempts, which can trigger storms of repeated requests [OpenAI, scaling PostgreSQL, Rate limit].
4.  **Decide beforehand who is refused.** Requests without urgency wait first. In the pilot at IBM and Red Hat, interactive demand rose from 360 to 860 requests a minute within an afternoon. The 90th percentile of their time to the first token was 3.8 s before and 4.0 s in the four busiest hours [Day 2 with llm-d: Measurements from Production, Flow control decides who waits when the pool fills\[\](https://llm-d.ai/blog/running-llm-d-…], while requests without urgency were held back for 130 of the 240 minutes [Day 2 with llm-d: Measurements from Production, Flow control decides who waits when the pool fills\[\](https://llm-d.ai/blog/running-llm-d-…] and 51 of about 4,400 timed out [Day 2 with llm-d: Measurements from Production, Flow control decides who waits when the pool fills\[\](https://llm-d.ai/blog/running-llm-d-…].

If a service has nevertheless collapsed, we conclude from the time line that more replicas may not suffice. The queue has to be emptied, and requests have to be admitted again gradually.

Refuse early, stop abandoned work, and let clients repeat rarely. These measures have to be in place before the overload.

### Three published outages

The table compares three outages, each by the operator’s own account (OpenAI incident report, December 2024) (Google incident report, June 2026) (OpenAI incident report, September 2026). We have read no accounts of outages by other operators, which says nothing about their reliability.

|                   | OpenAI, 11 December 2024                                                                                                                                                                | Google, 10 June 2026                                                                                                                                                                                                                                                                                      | OpenAI, 29 September 2026                                                                            |
|:------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------|
| Affected          | all services [OpenAI incident report, December 2024, ¶9]                                                                                                                                | Gemini on all surfaces [Google incident report, June 2026, Google Workspace Status Dashboard]                                                                                                                                                                                                             | some users of ChatGPT, Codex, and the API [OpenAI incident report, September 2026, ¶4]               |
| Trigger           | a new service for telemetry [OpenAI incident report, December 2024, ¶7], which made every node send expensive queries to the control plane [OpenAI incident report, December 2024, ¶14] | a rise in requests near the limit of a database [Google incident report, June 2026, Google Workspace Status Dashboard], whose index concentrated the load [Google incident report, June 2026, Google Workspace Status Dashboard]                                                                          | the introduction of a feature [OpenAI incident report, September 2026, ¶9]                           |
| What amplified it | expired caches of the name service multiplied its load and added to that of the control plane [OpenAI incident report, December 2024, ¶21]                                              | lost caches, with more than ten times as many database calls [Google incident report, June 2026, Google Workspace Status Dashboard]                                                                                                                                                                       | failed checks caused further attempts [OpenAI incident report, September 2026, ¶9]                   |
| Duration          | 3:16 to 7:38 pm [OpenAI incident report, December 2024, ¶9]                                                                                                                             | about 7 hours of increased errors [Google incident report, June 2026, Google Workspace Status Dashboard], fully restored after 14 hours and 49 minutes [Google incident report, June 2026, Google Workspace Status Dashboard]                                                                             | mostly 30 minutes, remainder until 4:07 pm [OpenAI incident report, September 2026, ¶4]              |
| What ended it     | less load on the control plane, then removal of the service [OpenAI incident report, December 2024, ¶26]                                                                                | requests to the database limited [Google incident report, June 2026, Google Workspace Status Dashboard], load spread over its parts [Google incident report, June 2026, Google Workspace Status Dashboard], caches kept for longer [Google incident report, June 2026, Google Workspace Status Dashboard] | feature switched off, fewer repetitions, larger caches [OpenAI incident report, September 2026, ¶11] |

Three outages by the operators’ own accounts. Local times on the Pacific coast.

The overloaded part was the control plane, a database, or the internal network, and in each case the load increased itself. In the first case, the faulty service had to be removed through the same control plane that it had overloaded, so the repair was not possible at first [OpenAI incident report, December 2024, ¶23]. Lecture 9.5 treats how a team responds to an incident.

Apply the same limits to the parts beside the model, and keep a way to reach the control plane when it is overloaded.

## 6. Equal answers to equal requests

**In short.** Two equal requests can receive different answers, also without randomness, because the result of an addition on a GPU depends slightly on the size of the batch. Modes that prevent this exist, but most hold only for one configuration of the engine and hardware. A fleet rarely has only one configuration. Such modes are therefore used for comparisons, for the search for errors, and for training, and seldom for all traffic.

Lecture 1.4 §6 explains why equal requests can differ and what a deterministic mode costs on one replica. A fleet adds further differences. Its replicas may have different generations of GPUs, versions of the engine, or numbers of GPUs, and nobody knows in advance which of them will answer.

Equal results would be useful in three situations. An answer that continues on another replica after a failure (§5) would continue exactly as it would have on the first. A new version could be compared with the old one word by word (§7). And a faulty answer that a user reports could be reproduced.

### What a mode guarantees

The property that a result does not depend on the other requests of the batch is called batch invariance. The published methods differ in what else may change:

| May change without effect             | Method                           | Published cost                                                                                                                                        | Limit                                                                                                             |
|:--------------------------------------|:---------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------|
| The batch                             | Detent (Xin et al. 2026)         | 4 to 17% longer time per output token [Xin et al. 2026, Abstract]                                                                                     | one deployment, model, and set of fixed choices [Xin et al. 2026, Section 10 Conclusion, ‘Limits and next steps’] |
| The batch, only for requests that ask | LLM-42 (Gond et al. 2026)        | 1 to 8% of the throughput [Gond et al. 2026, Section 5.1 Offline Inference], if 5 to 50% of the requests ask                                          | no reuse of caches between requests [Gond et al. 2026, Discussion]                                                |
| The number of GPUs (1, 2, 4, 8)       | TBIK (Zhang et al. 2025b)        | 22 to 63% longer for a whole request, batch invariance included [Zhang et al. 2025b, Section 5.4 Performance Evaluation]                              | tested without reuse of caches                                                                                    |
| The hardware                          | DetLLM (Barry 2026, DetLLM post) | prefill at about 0.13 of the 16-bit speed, neither fully optimised [Barry 2026, DetLLM post, Citation\[#\](https://nathan.rs/posts/detllm/#citation)] | one small model, integer arithmetic, one author                                                                   |

Scope of methods for equal results, all measured by their authors, with different models and hardware. The costs are not comparable with each other.

Only the last row covers different GPUs, and it is a demonstration. For two generations of NVIDIA GPUs, a post on the vLLM blog reports equal results at 240 positions [vLLM 2026, zero mismatch across GPUs, Route A: Symmetric Unified Protocol (Full 552B 0 bit diff Achieved)] with a model of 552 billion parameters, at 51 to 148% more time per output token [vLLM 2026, zero mismatch across GPUs, Route A: Symmetric Unified Protocol (Full 552B 0 bit diff Achieved)]. Lecture 6.6 §6 lists the costs in reinforcement learning. DeepSeek’s engine offers a mode for equal results in every batch [deepseek-ai/DeepInfer, DeepInfer] without stating what it costs.

### What follows for a fleet

An operator should promise users neither equal answers nor a particular replica. For its own purposes it can keep a few replicas with one fixed configuration and a deterministic mode. Reported errors are reproduced on them, and versions are compared.

Most deterministic modes hold for one configuration and not for a mixed fleet. Use them on selected replicas for comparisons and for the search for errors.

## 7. Silent faults and gradual release

**In short.** Some faults produce wrong text and no error message. Latency and error rates remain normal, and average scores hardly change. Such faults are found by comparing the engine’s probabilities with a reference and by checks that recognise a single broken answer. A new version therefore first receives a small part of the traffic. How many requests this part needs depends on the check: a check of single answers can need about a thousand, and a comparison of average scores more than fifty thousand for the same fault.

The failures of §5 are visible. A replica stops, or users wait. A *silent* fault leaves all these measurements unchanged. The engine answers in time, and some of the answers are wrong. Lecture 5.4 treats silent faults of the hardware. Here the cause is in the software or in the configuration, usually in a part that has just been changed.

### Four published faults

Each case follows the account of the team that found the fault in its own service or training (OpenAI status page, February 2024) (Anthropic 2025, postmortem) (AI21, vLLM integer overflow post) (AI21, vLLM Mamba debugging post).

|                     | OpenAI, 20 February 2024                                               | Anthropic, 5 August to September 2025                                                                       | AI21, small model in training, first fault (undated)                                                 | AI21, small model in training, second fault (undated)                                                                               |
|:--------------------|:-----------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------|
| Trigger             | an optimisation [OpenAI status page, February 2024, ¶6]                | requests sent to servers for a longer context [Anthropic 2025, postmortem, 1. Context window routing error] | with many stored states, a number too large for its type [AI21, vLLM integer overflow post, The bug] | with scarce memory, a new prompt treated as a running answer [AI21, vLLM Mamba debugging post, vllm/v1/attention/backends/utils.py] |
| Condition or extent | certain configurations of GPUs [OpenAI status page, February 2024, ¶8] | certain replicas                                                                                            | 31% of the places for states [AI21, vLLM integer overflow post, The bug]                             | about one prompt in a thousand [AI21, vLLM Mamba debugging post, One token to corrupt them all: a vLLM debugging tale]              |
| Symptom             | text without sense [OpenAI status page, February 2024, ¶8]             | weaker answers for a part of the users [Anthropic 2025, postmortem, 1. Context window routing error]        | probabilities differ from the reference                                                              | nonsense with high confidence                                                                                                       |
| Found by            | reports of unexpected answers [OpenAI status page, February 2024, ¶20] | reports of users [Anthropic 2025, postmortem, What we're changing]                                          | comparison of probabilities [AI21, vLLM integer overflow post, TL;DR]                                | monitoring of the confidence [AI21, vLLM Mamba debugging post, The problem: gibberish in the haystack]                              |

Four silent faults, by the operators’ and developers’ own accounts. Both faults at AI21 were in the engine vLLM and have been corrected.

They have a common pattern. Each fault appears only under a condition, such as a type of GPU, a pool of replicas, or scarce memory, and corrupts only some of the answers. A test with a few requests on an idle replica finds none of them.

The second case concerns this lecture most directly, since the fault lay in the routing. At first 0.8% of the requests [Anthropic 2025, postmortem, 1. Context window routing error] to one model reached replicas that were configured for a longer context. A routine change of the load balancing raised this to 16% in the worst hour [Anthropic 2025, postmortem, 1. Context window routing error]. Because conversations tended to stay on the same server [Anthropic 2025, postmortem, 1. Context window routing error], some users were affected repeatedly and others never. The usual checks existed, including a gradual release, but the evaluations did not show what users reported [Anthropic 2025, postmortem, Why detection was difficult], and Anthropic states that it had relied too heavily on noisy evaluations [Anthropic 2025, postmortem, Why detection was difficult]. Two further faults occurred in the same weeks. Lecture 1.4 §6 describes one of them.

Silent faults appear under particular conditions and in some answers only. Test under scarce memory, at full load, and on every type of replica.

### Four kinds of checks

A new version of the engine, a kernel, a setting, or a routing rule can be checked in four ways, from the most direct to the least:

1.  **Equal words.** Both versions answer the same prompts in a deterministic mode (§6), and every difference is examined. This needs no statistics, but it also reports intended numerical changes.
2.  **Equal probabilities.** A reference computes the probabilities for the same tokens, and large differences raise an alarm. This is the comparison that Lecture 6.6 §7 recommends for training. It found one of the faults above.
3.  **Checks of single answers.** A program looks for signs of a broken answer, such as characters of another script, endless repetition, or nonsense to which the engine assigns a high probability. Anthropic added such a test to its release process [Anthropic 2025, postmortem, 2. Output corruption].
4.  **Comparison of scores.** Both versions work on the same evaluation, and the mean scores are compared (see Lecture 8.1). This finds any fault that lowers the mean sufficiently.

The first two are done before the release, and the other two can also examine real requests.

Compare probabilities before a release, and check single answers during it. A mean score is the least sensitive check for a rare fault.

### How many requests a canary needs

A canary is a small part of the fleet that receives the new version first, while the rest keeps the old one. After an alarm, only few users are affected further (see Lecture 9.4 §4). The question is how many requests the canary must answer before silence means anything.

One replica of 26 receives the new version. It has a fault that corrupts 0.8% of the answers, the first value in the case above. We assume a check that recognises one corrupted answer in five and never raises an alarm for a correct one.

Of a thousand answers, eight are then corrupted, and one or two are recognised. For a probability of 80% that at least one alarm occurs, the canary needs 1,006 requests. In the busiest hours this takes 11 minutes, and about eight answers are corrupted.Requests until a check sees the fault \| Flagged: 0.8% × 1 in 5 = 0.16% of the requests \| Chance of no flag in 1,006 requests: 0.9984 multiplied 1,006 times by itself = 20% \| One of 26 replicas receives 40 ÷ 26 = 1.54 requests a second: 1,006 ÷ 1.54 = 11 minutes \| Faulty answers in this time: 1,006 × 0.8% = 8

With a probability of one in five, the canary still misses the fault. For one in twenty, as in Lecture 1.6 §3, about 1,900 requests are needed. An alarm shows that a fault exists. How frequent it is cannot be estimated from one or two events (see Lecture 5.1 §2).

Now the mean score is used, on a scale from 0 to 1. Both versions answer the same questions, and a corrupted answer loses 0.5. We assume that the scores of two correct answers differ with a standard deviation of one third. The mean falls by only 0.004, much less than the scatter between correct answers. To distinguish this from chance, about 55,000 answers of each version are necessary, 54 times as many.Requests until the mean score shows the fault \| The mean falls by 0.8% × 0.5 = 0.004 \| Scatter of one difference between two correct answers: one third of the scale \| (2.80 × 0.333 ÷ 0.004)² = about 55,000 (exactly 54,507) \| 54,507 ÷ 1,006 = 54 times as many

The two numbers also behave differently when the fault is rarer (Figure 3). For a tenth of the share, the check of single answers needs ten times as many requests and the mean score a hundred times. For a frequent fault, with 16% of the answers corrupted, 50 and 137 suffice, and the difference hardly matters. In our view, this helps to explain how a rare fault can pass evaluations. If the two versions answer different requests, as in a real canary, the mean score needs even more (see Lecture 9.4 §4).

**Figure 3.** Requests that are needed to notice a fault, against the share of corrupted answers. Both axes are logarithmic. The two lines approach each other for frequent faults and separate for rare ones. *Try:* move the share to one answer in a thousand and read both numbers. *Simplified:* independent requests, no false alarms, and an unchanged scatter of the scores. The probability of recognising a corrupted answer, the lost score, and the scatter are assumed.

The check must recognise this kind of fault, and it must be silent for correct answers. If it also flags one correct answer in a thousand, the operator has to distinguish 0.26% of alarms from 0.10%, and this takes about 11,000 requests of each version.

The two formulas

Let $f$ be the share of corrupted answers and $p$ the probability that the check recognises one. The chance that $n$ requests cause no alarm is $(1 - f p)^n$. If it may be at most 20%, then

$$
n \;=\; \frac{\ln 0.2}{\ln(1 - f p)} \;\approx\; \frac{1.6}{f p}.
$$

For at most 5%, the factor is 3 in place of 1.6, as in Lecture 1.6 §3. The formula assumes independent requests and no false alarm, and an alarm does not show how large $f$ is.

For the mean score, let $d$ be the loss of a corrupted answer and $s$ the standard deviation of the difference between two answers to the same item without the fault. The mean falls by $f d$. With a false alarm in 5% of the cases and a detection in 80%,

$$
n \;=\; \left(\frac{2.80\; s}{f\, d}\right)^{2}.
$$

The number 2.80 is the sum of the two quantiles of the normal distribution, 1.96 and 0.84. The formula is that of Lecture 8.1 for paired comparisons (Miller 2024). We used $p = 0.2$, $d = 0.5$, and $s = 1/3$. The share $f$ enters the first formula once and the second one squared, which causes the different slopes in the figure. If both versions are deterministic and the new one is meant to calculate exactly like the old one, correct answers do not differ at all, $s$ is zero, and the comparison becomes the first check of the list.

Requests for a check of single answers grow as one over the share of the fault, and for a mean score as one over its square.

A canary without an alarm is evidence only if it has answered enough requests for the check that is used. Calculate this number before the release.

### A release over the whole fleet

After the canary, the new version replaces the old one step by step. Each step uses what §3 described: the router stops sending requests to a replica, its answers are completed, and a replica with the new version starts.

If each replacement takes 8 minutes and the replicas are replaced one after another, the release takes three and a half hours.Replacing 26 replicas one after another \| 3 minutes until the last answers are complete + 5 minutes for the start = 8 minutes \| 26 × 8 = 208 minutes, or 3.5 hours During this time one of 26 replicas is always absent, which is what the reserve of §1 was for. A larger reserve permits several replacements at once.

Two versions now serve side by side, which has three consequences.

- **A conversation stays on one version.** Caches of different versions may not be compatible, and a cache computed by one engine should not be continued by another. In the pilot at IBM and Red Hat, the router therefore chooses the version by conversation [Day 2 with llm-d: Measurements from Production, The deployment changes while it serves\[\](https://llm-d.ai/blog/running-llm-d-in-productio…]. A fault then affects the same users repeatedly, so complaints of a few users deserve attention. If the version of a conversation has no room, the request goes to the other one [Day 2 with llm-d: Measurements from Production, The deployment changes while it serves\[\](https://llm-d.ai/blog/running-llm-d-in-productio…].
- **Caches are lost.** In one release of the pilot, the share of prompt tokens found in the cache fell from 95.9% to 90.8% [Day 2 with llm-d: Measurements from Production, The deployment changes while it serves\[\](https://llm-d.ai/blog/running-llm-d-in-productio…]. This seems little, but the tokens that have to be computed more than doubled.Tokens to compute during a replacement \| 100% − 95.9% = 4.1%, and 100% − 90.8% = 9.2% \| 9.2 ÷ 4.1 = 2.2 times as many
- **The new version appears slower at first,** because its caches are empty. A comparison of latencies has to allow for this.

The way back has to be prepared as well. Until the new version has served for some time at full load, the old one should remain ready to start. A fault such as the misrouting above can grow with a later change that has nothing to do with the release, so the checks continue after it.

Replace a few replicas at a time, keep each conversation on one version, and continue the checks after the release.

## 8. Summary

**In short.** The size of a fleet follows from its busiest hours, its absent replicas, and the time that a new replica needs. The control plane has to weigh caches against load, keep tenants apart, and refuse requests before the queue becomes too long. New versions are released gradually, with checks whose sensitivity has been calculated beforehand.

- **Number of replicas.** The average gives the work of the day and not the number of replicas. In the example, eleven are sufficient for the average, and the longest wait is six hours. The peak requires 20, and the reserves lead to 26.
- **Time until ready.** The reserve must cover the growth of demand while a replica starts. A start consists of finding a server, loading the weights, and preparing the engine. The largest part should be shortened first.
- **Routing.** The replica with the cache is preferable until its waiting work exceeds that of the others by more than the prefill saved. A good rule for one traffic and one size may be poor for another.
- **Tenants.** Adapters make it cheap to share a model. Everything that is stored carries the tenant in its key, queues are divided by tenant, and memory is freed only after the last write.
- **Failures.** One failed replica costs little work if the tokens were kept. The lost capacity is more dangerous.
- **Overload.** Repeated requests and lost caches can keep an overload alive after its cause has ended. A limited queue refuses a few requests and protects the others.
- **Equal answers.** Most deterministic modes hold for one configuration. They serve comparisons and the search for errors.
- **Release.** Silent faults appear in a small share of the answers. Checks of single answers find them with far fewer requests than mean scores.

## 9. Open questions

- **How should routing and scaling work together?** New replicas have empty caches, and a rule that follows the cache leaves them idle. One incident has been published, but no controlled study.
- **Where does the time go when a very large model starts?** Restarts of several minutes are reported without a division into their parts.
- **Do services for agents collapse in practice?** The loop of lost caches has been shown in simulation and on one server. In a fleet, sessions can move and caches can be stored elsewhere, which may prevent it.
- **How sensitive are real checks of single answers?** We assumed that one corrupted answer in five is recognised. No operator has published such a number.

## 10. Check yourself

Use the values of the example where nothing else is stated: 2 requests a second for each replica, and planning at 80%.

**Explain**

1.  A fleet can do the work of one day exactly, and all replicas are always busy. Why do some users wait for hours?
2.  After an overload, the failed replicas are back and demand is normal. Why can the service still be down?

**Estimate**

3.  Another service has 90 requests a second in its busiest hours, and one replica answers 5. One replica may be absent. How many are needed? How fast may demand rise if a new replica is ready after 10 minutes?
4.  A fault corrupts 0.5% of the answers, and a check recognises 40% of the corrupted ones. About how many requests does a canary need for a detection with 80% probability?

**Diagnose**

5.  The autoscaler has doubled the number of replicas, but the time to the first token remains high. What do you examine first?
6.  A few users complain repeatedly about poor answers. Latency, error rates, and evaluations are normal. Which fault do you suspect, and how do you look for it?

**Decide**

7.  The queue of your service is not limited. A colleague proposes a limit of 60 s, so that as few requests as possible are refused. Users leave after 30 s. What do you answer?
8.  A customer with confidential documents wants an adapter of its own on the shared replicas. Under which conditions do you agree?

Answers

1.  Requests arrive mainly in the daytime, and the unused capacity of the night cannot be stored for them. The queue grows for as long as arrivals exceed the capacity and is reduced only at night (§1).
2.  The queue is longer than the patience of the users. The replicas work on requests that have been given up, and the repeated ones keep the arrivals above the capacity (§5). With agents, lost caches can have the same effect.
3.  90 ÷ (5 × 0.8) = 22.5, so 23, and with the absent one 24. They answer 120 requests a second, 30 more than the peak. In 10 minutes this covers a rise of 3 a second in each minute, if the reserve is not needed for anything else (§1).
4.  The check raises an alarm for 0.5% × 40% = 0.2% of the requests. By the approximation, 1.6 ÷ 0.002 = 800 (§7).
5.  Whether the new replicas receive requests. A router that follows the caches may keep sending them to the old ones. The waiting tokens of each replica show this (§1, §2).
6.  A fault in one group of replicas, to which conversations stay attached. Separate all measurements by replica, version, and type of hardware, and compare the probabilities of each group with a reference (§7).
7.  A request that waits between 30 and 60 s is computed for somebody who has left, and its repetition arrives in addition. The limit has to be clearly below the patience of the users, for example 5 s. This refuses more requests at first and answers more in time (§5).
8.  Tenant, adapter, and version are part of the key of every stored cache. Caches are not shared with other tenants. Memory is freed only after the last write, and tests with marked requests confirm the separation. If the remaining risk is not acceptable, separate replicas are the alternative, with their own reserve (§4).

## 11. Limits of the evidence

**The example is assumed.** The demand, the capacity of a replica, the patience of the users, and the times are round numbers. The relations between them are what the calculations show. The queue is treated as an even flow. Only the simulation in §1 has random arrivals. It assumes one common queue for all replicas, and separate queues lead to longer waits.

**Operators report about themselves.** The largest numbers come from Alibaba, DeepSeek, GitHub, and from the pilot at IBM and Red Hat. The operators choose what they publish. The accounts of incidents describe the operator’s own view of the causes.

**Research systems are small.** Llumnix, ServerlessLLM, Punica, S-LoRA, and RaidServe were measured with models of up to 70 billion parameters, mostly on older GPUs, and against methods that their authors chose.

**The collapse of agents was shown mainly in simulation,** with one test on a real server, in a preprint of December 2026.

**Some rules rest on our reasoning.** This applies to the reserve for the time of a start, to the checks in §4, to the return from a collapse in §5, and to the recommendation to keep a few replicas with a fixed configuration in §6.

Evidence for the main statements

| Statement                                            | Source                                        | Kind of source                                                        | Year         |
|:-----------------------------------------------------|:----------------------------------------------|:----------------------------------------------------------------------|:-------------|
| Demand over the day, and lengths of agents’ requests | Liu et al., GitHub Copilot                    | preprint, the operator’s own traces                                   | 2026         |
| Average and peak, fewer nodes at night               | DeepSeek                                      | the operator’s own report                                             | 2025         |
| Rules for scaling and removal                        | DeepSeek                                      | documentation of the developer and operator                           | 2026         |
| Settings of routers, burst at 4.9 times the size     | Wang et al., Alibaba                          | preprint, partly the operator                                         | 2026         |
| Product as a routing rule                            | Zhang et al., LMETRIC                         | conference paper, partly the operator                                 | 2026         |
| Priorities, removal, gradual release                 | llm-d project                                 | report of the developers and operators                                | 2026         |
| Bandwidths and loading times                         | Fu et al., ServerlessLLM                      | conference paper of the developers                                    | 2024         |
| Parts of a start                                     | a practitioner’s post                         | one small model on one GPU                                            | 2026         |
| Adapters in mixed batches                            | Chen et al., Punica, and Sheng et al., S-LoRA | conference papers of the developers                                   | 2023         |
| Separation of requests                               | SGLang project                                | report of the developers, published in coordination with the operator | 2026         |
| Collapse through lost caches                         | Chung et al.                                  | preprint, simulation and one test on a server                         | 2026         |
| Equal answers                                        | four methods and a test with vLLM in §6       | preprints of the developers, and two posts                            | 2025, 2026   |
| Outages and silent faults                            | OpenAI, Google, Anthropic, AI21               | the operators’ and developers’ own accounts                           | 2024 to 2026 |

## Further reading

- Zhang et al., “Simple is Better” (Simple is Better: Multiplication May Be All You Need for LLM), explain the choice between load and cache and compare the rules of several routers.
- “Day 2 with llm-d” (Day 2 with llm-d: Measurements from Production) describes priorities, removal of replicas, and releases in a service that is in use.
- Chung et al. (Chung et al. 2026b) show how a service for agents can remain collapsed after a burst.
- Anthropic’s account of three faults (Anthropic 2025, postmortem) is the most detailed public description of silent faults in a large service that we know.
- The report of the SGLang project (LMSYS 2026, SGLang request isolation) explains when memory may be freed.

## References

- Achieving near-zero-downtime scaling in Elastic Expert Paral. Achieving near-zero-downtime scaling in Elastic Expert Parallelism. https://vllm.ai/blog/2026-10-19-elastic-ep-near-zero-downtime
- AI21, vLLM integer overflow post. Stride and Prejudice: How a 32-bit overflow corrupted a CUDA kernel (and stayed hidden for weeks). https://www.ai21.com/blog/vllm-cuda-integer-overflow/
- AI21, vLLM Mamba debugging post. One token to corrupt them all: a vLLM debugging tale. https://www.ai21.com/blog/vllm-debugging-mamba-bug/
- Anthropic 2025, postmortem. A postmortem of three recent issues. https://www.anthropic.com/research/a-postmortem-of-three-recent-issues
- Barry 2026, DetLLM post. Eliminating Nondeterminism in LLM Inference with Integer-Only Arithmetic. https://nathan.rs/posts/detllm/
- Chen et al. 2023c. Punica: Multi-Tenant LoRA Serving. https://arxiv.org/abs/2310.18547
- Chung et al. 2026b. Understanding and Preventing KV Capacity Driven Metastability in Agentic LLM Serving. https://arxiv.org/abs/2612.38927
- Day 2 with llm-d: Measurements from Production. Day 2 with llm-d: Measurements from Production. https://llm-d.ai/blog/running-llm-d-in-production
- DeepSeek 2025, inference system overview. deepseek-ai/open-infra-index: 202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md. https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md
- deepseek-ai/DeepInfer. deepseek-ai/DeepInfer. https://github.com/deepseek-ai/DeepInfer
- deepseek-ai/DeepInfer: doc/inference_deployment_qa.md. deepseek-ai/DeepInfer: doc/inference_deployment_qa.md. https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md
- Ecitis, serving many LoRA adapters. Serving Thousands of LoRA Adapters from One Base Model. https://blog.ecitis.org/serving-many-lora-adapters/
- Fu et al. 2024. ServerlessLLM: Low-Latency Serverless Inference for Large Language Models. https://arxiv.org/abs/2401.14351
- Gond et al. 2026. LLM-42: Enabling Determinism in LLM Inference with Verified Speculation. https://arxiv.org/abs/2601.17768
- Google incident report, June 2026. Google Workspace Status Dashboard. https://www.google.com/appsstatus/dashboard/incidents/CzZUn98mhTcEiCJo27Kv
- Liu et al. 2026l. Agentic Coding in the Wild: Characterizing GitHub Copilot Traces at Production Scale. https://arxiv.org/abs/2608.00101
- llm-d v0.7 architecture docs. Architecture. https://llm-d.ai/docs/0.7/architecture
- LMSYS 2026, SGLang request isolation. SGLang security update: improving request isolation. https://www.lmsys.org/blog/2026-10-26-cf-security/
- Lu 2026, SGLang router post. Tracing Request Placement in SGLang's Rust Router. https://alvislu.com/blog/sglang-rust-router-request-placement
- Miao et al. 2023b. SpotServe: Serving Generative Large Language Models on Preemptible Instances. https://arxiv.org/abs/2311.15566
- Miller 2024. Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations. https://arxiv.org/abs/2411.00640
- NVIDIA 2026, shadow engine recovery. Restore LLM Inference Capacity in Seconds with Shadow Engine Recovery in NVIDIA Dynamo. https://developer.nvidia.com/blog/restore-llm-inference-capacity-in-seconds-with-shadow-engine-recovery-in-nvidia-dynamo/
- NVIDIA, Dynamo Snapshot post. NVIDIA Dynamo Snapshot: Fast Startup for Inference Workloads on Kubernetes. https://developer.nvidia.com/blog/nvidia-dynamo-snapshot-fast-startup-for-inference-workloads-on-kubernetes/
- NVIDIA, Dynamo v0.7 architecture docs. High Level Architecture. https://docs.dynamo.nvidia.com/dynamo/v-0-7-0/design-docs/overall-architecture
- NVIDIA, ModelExpress documentation. ModelExpress. https://docs.nvidia.com/dynamo/v1.4.2/kubernetes/operations/cold-start-optimizations/model-express
- OpenAI incident report, December 2024. . https://status.openai.com/incidents/ctrsv3lwd797
- OpenAI incident report, September 2026. . https://status.openai.com/incidents/01M3Q4RK1SM4EMK445GGPG7C0N/write-up
- OpenAI status page, February 2024. . https://status.openai.com/incidents/ssg8fh7sfyz3
- OpenAI, scaling PostgreSQL. Scaling PostgreSQL to power 800 million ChatGPT users. https://openai.com/index/scaling-postgresql/
- RaidServe, MLSys. RAIDSERVE: HIGH-PERFORMANCE RESILIENT SERVING. https://proceedings.mlsys.org/paper_files/paper/2026/file/507b4aacefe5325908e24f042617b741-Paper-Conference.pdf
- Sheng et al. 2023. S-LoRA: Serving Thousands of Concurrent LoRA Adapters. https://arxiv.org/abs/2311.03285
- Shivank, Dynamo Snapshot measurement. 8x Faster LLM Cold Starts on Kubernetes With NVIDIA Dynamo Snapshot, your guide to scale to 0 and…. https://medium.com/@shivank1128/8x-faster-llm-cold-starts-on-kubernetes-with-nvidia-dynamo-snapshot-your-guide-to-scale-to-0-and-c55ee2b7bff7
- Simple is Better: Multiplication May Be All You Need for LLM. Simple is Better: Multiplication May Be All You Need for LLM Request Scheduling. https://www.usenix.org/system/files/osdi26-zhang-dingyan.pdf
- Sun et al. 2024d. Llumnix: Dynamic Scheduling for Large Language Model Serving. https://arxiv.org/abs/2406.03243
- Sun et al. 2026d. Surviving Partial Rank Failures in Wide Expert-Parallel MoE Inference. https://arxiv.org/abs/2605.10670
- vLLM 2026, zero mismatch across GPUs. Toward Zero-Mismatch RL on Any Mix of NVIDIA GPUs. https://vllm.ai/blog/2026-12-18-zero-mismatch-gb200-h200-deepseek-v41
- Wang et al. 2026o. ShadowSched: Optimizing LLM Scheduling Continually with In-Production Shadow Simulation. https://arxiv.org/abs/2612.14428
- Xin et al. 2026. Detent: Batch-Invariant LLM Serving and RL Rollouts at Near-Stock Speed. https://arxiv.org/abs/2611.10611
- Zhang et al. 2025b. Deterministic Inference across Tensor Parallel Sizes That Eliminates Training-Inference Mismatch. https://arxiv.org/abs/2511.17826
