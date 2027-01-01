# Expert parallelism and communication

Source: https://xserban.github.io/folia/frontier-systems/posts/f4-4-experts-and-comm-runtimes/ · Version 0.26 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Yan et al. 2026a, 4.2. Breaking the Communication Wall], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains what is exchanged when the experts of a layer are spread over several accelerators, why the exchange is uneven and expensive, and how the program that carries out communication has adapted to it. This lecture builds on 1.2 for the links and the all-to-all exchange, on 3.3 for models with experts, and on 4.1 for hidden and exposed communication. Lecture 4.5 combines the kinds of parallelism.*

## Introduction

A mixture-of-experts model stores many small networks in each layer, the experts, and uses only a few of them for each token. The experts of one layer usually occupy more memory than one accelerator can provide, so they are spread over a group of accelerators. A token that is processed on one accelerator then needs experts that are stored on others. In every such layer, the vector of the token is sent to its experts, and their results are sent back. The computation of an expert is small, whereas the vector that it needs has the full width of the model. The exchange can therefore take as long as the computation, or longer. NVIDIA’s Megatron-Core team reports that, before any optimisation, it takes 20 to 60% of the training time [Yan et al. 2026a, 4.2. Breaking the Communication Wall].

This lecture joins two subjects: the exchange between experts, and the *communication runtime*, the software that starts transfers and carries them out. They belong together for one reason. In the other forms of parallelism, the size of every message is known before the training starts. Here the *router*, the part of the layer that selects the experts, decides during the step which token goes where, and this decision is made on the accelerator. The usual communication library, however, is directed by the CPU, which has to state the size of each transfer when it starts it. An exchange between experts therefore forces the CPU to wait for a result of the accelerator, in every layer.

**Outline.** The background section explains expert parallelism, the two tasks in every transfer, and the running example. §1 follows one exchange completely, first with sixteen tokens and then for a large model. §2 treats uneven loads, §3 fewer messages and copies, and §4 the conditions for hiding the exchange behind computation. §5 explains how a communication runtime works, and §6 how it deals with sizes that the CPU does not know. §7 brings the decisions into an order and assigns causes to symptoms.

**To remember.** The router decides on the accelerator, and during the step, who sends what to whom. This makes the exchange between experts expensive, and difficult for a communication library that is directed by the CPU.

## Background: experts, transfers, and the running example

**In short.** In expert parallelism the experts of a layer are spread over a group of accelerators, and the tokens travel to them. Each layer has two exchanges in the forward pass, one to the experts and one back, and two more in the backward pass. Every transfer has two tasks: someone has to start it, and some unit has to move the bytes. Both can be assigned in different ways. The running example is DeepSeek-V3, in which 64 GPUs in eight servers share the 256 experts of a layer.

### Experts on several accelerators

In expert parallelism, each member of a group of accelerators holds some of the experts of a layer. The rest of the layer, such as attention, is usually computed where the token already is. This is the reverse of the sharded data parallelism of Lecture 4.1: there the weights travel to the tokens, and here the tokens travel to the weights. Because a token visits only a few experts, this normally moves less data than a gather of all experts would.

The forward pass of a layer contains two exchanges. The *dispatch* sends the tokens to their experts, and the *combine* returns the results to the accelerators from which the tokens came [Yan et al. 2026a, 4.2. Breaking the Communication Wall, ‘4.2.1. Communication Anatomy: The Expert Parallel…]. In both, every member may send something different to every other one, which is called an all-to-all (see Lecture 1.2 §5). In the backward pass the gradients take the same two routes in the opposite direction. The gradient of the dispatch is sent back like a combine [deepseek-ai/DeepEP, Example use in model training and inference], and that of the combine is sent out like a dispatch [deepseek-ai/DeepEP, Example use in model training and inference]. A training pass therefore has four exchanges for each layer with experts.

On arrival the tokens are grouped by expert, and each group is multiplied by the matrices of its own expert. Since the groups differ in size, this requires a grouped matrix product, one kernel that computes several products of different sizes.

**To remember.** Expert parallelism moves the tokens to the weights. It adds two exchanges to the forward pass of each layer with experts, and two to the backward pass.

### Starting a transfer and moving the data

A transfer between two accelerators has two tasks, which this lecture keeps apart throughout.

- **Starting it.** Something has to decide that a certain piece of memory is to be sent to a certain place, hand over this order, and later establish that the transfer is complete. This can be a thread on the CPU, or a kernel that is already running on the GPU.
- **Moving the data.** Some unit has to read the bytes and write them at the destination. Inside a server, the compute units of the GPU can write directly into the memory of another GPU, or a copy engine can do it, a separate unit that only copies. Between servers, the network card reads the memory of one GPU, and the card of the other server writes into the memory of the other.

The two choices have different consequences. The first determines how long a transfer waits before it begins, and whether the CPU must know its size. The second determines how much computation the transfer displaces, because compute units that copy data cannot multiply matrices at the same time.

**To remember.** Ask two questions about every communication library: who starts the transfer, and which unit moves the bytes?

### The running example

The lecture follows DeepSeek-V3, which Lectures 1.2 and 3.3 have introduced.

DeepSeek-V3 was trained on 2,048 H800 GPUs, eight in each server [DeepSeek-AI et al. 2024b, Section 3.1 Compute Clusters]. Its width is 7,168. All layers except the first three contain one shared expert and 256 routed ones with an inner width of 2,048, of which each token uses 8 [DeepSeek-AI et al. 2024b, Section 4.2 Hyper-Parameters, ‘Model Hyper-Parameters’], so 58 layers have experts. A group of 64 GPUs in 8 servers [DeepSeek-AI et al. 2024b, Section 3.2 Training Framework] shares the experts of a layer, which gives four to each GPU. The *shared* expert is used by every token, and we assume that each GPU has its own copy, so that it causes no exchange. The router is restricted: a token may use experts on at most four servers [DeepSeek-AI et al. 2024b, Section 3.2 Training Framework, ‘3.2.2 Efficient Implementation of Cross-Node All-to-All…] (see Lecture 1.2 §7).

The report does not state how many tokens a GPU processes in one pass. We assume 4,096, one sequence of the length used in pretraining. The rates are those of all lectures in Part 4: 989 TFLOP/s as the peak of the GPU in 16 bits, half of it for expected times, and 50 GB/s for each GPU between servers. DeepSeek-V3 multiplied the matrices of its experts in 8 bits, for which the peak of an H100 is twice as high [Tao et al. 2026, Table 21], so §1 states both. The model used here has 671 billion parameters, of which 37 billion are active for each token [DeepSeek-AI et al. 2024b, Section 4.2 Hyper-Parameters, ‘Model Hyper-Parameters’].

**To remember.** In the running example, 64 GPUs in 8 servers hold four routed experts each, and a token uses eight experts on at most four servers.

## 1. The exchange between the experts

**In short.** One exchange has seven steps: choose the experts, sort the copies by destination, announce their number, send, compute, return, and add. Every number in it depends on the router. In DeepSeek-V3, a token that is sent once to each of at most four servers causes 86 kB of network traffic in the forward pass of each layer. By our estimate, at half the 16-bit peak rate, this takes about as long as the computation of the experts. Smaller experts make the computation shorter, but not the exchange. If all experts of a layer fit into one rack with fast links, the exchange is several times shorter.

How much an exchange costs depends on how many copies of a token are sent, how many of them cross the slow network, and how much computation each one feeds. We count all three, first for a few tokens.

### A small example

Two servers contain two accelerators each: A and B in the first, C and D in the second. A layer has eight experts. A holds experts 1 and 2, B holds 3 and 4, C holds 5 and 6, and D holds 7 and 8. Each accelerator processes four tokens, and the router selects two experts for every token. A token is a vector of 1,000 numbers with 2 bytes each, so one copy of it occupies 2 kB. The exchange proceeds in seven steps, which we follow on accelerator A.

1.  **Choose.** The router of A selects the experts of its four tokens: 1 and 3 for the first, 5 and 6 for the second, 5 and 8 for the third, and 2 and 7 for the fourth.
2.  **Sort.** A program that sends whole blocks needs all copies for one destination next to each other in memory. A therefore copies its tokens into a buffer, sorted by destination. The buffer has eight rows, because every token appears once for each of its experts.
3.  **Announce.** The rows are 2 for A itself, 1 for B, 3 for C, and 2 for D. The other accelerators cannot know these numbers, so all members exchange them first. Only then does C know that it will receive 3 rows from A, 3 from B, and 2 from D, in addition to 4 of its own.
4.  **Dispatch.** Each accelerator sends its rows. From A, five copies or 10 kB cross the network to the other server. [Calculation: Copies that accelerator A sends: To A itself 2, to B 1, to C 3, to D 2, together 4 tokens × 2 experts = 8; Across the network: 3 + 2 = 5 copies × 2 kB = 10 kB]
5.  **Compute.** C now has 12 rows, 8 for expert 5 and 4 for expert 6, and computes the two experts. A has only 6 rows and finishes earlier.
6.  **Combine.** The results have the same size as the tokens, and return on the same routes.
7.  **Add.** A receives two results for each of its tokens, multiplies each by the weight that the router assigned to it, and adds the two.

The table contains the number of copies for all pairs. A row lists what one accelerator sends, and the last line what each receives. Experts 1 to 8 receive 3, 3, 4, 3, 8, 4, 3, and 4 tokens.

| From     | To A | To B | To C | To D |
|:---------|-----:|-----:|-----:|-----:|
| A        |    2 |    1 |    3 |    2 |
| B        |    1 |    2 |    3 |    2 |
| C        |    1 |    2 |    4 |    1 |
| D        |    2 |    2 |    2 |    2 |
| Received |    6 |    7 |   12 |    7 |

Three observations follow from these numbers.

*The network carries more copies than necessary.* Of the 32 copies, 17 cross from one server to the other. The second token of A needs experts 5 and 6, which are both on C, and yet it is sent twice. If every token were sent only once to the other server and distributed there, 12 copies would suffice. Figure 1 shows both ways, and §3 describes how it is done.

> **Calculation.** Copies in the whole exchange: 16 tokens × 2 experts = 32 copies; Kept on the same accelerator: 2 + 2 + 4 + 2 = 10; Across the network: 5 + 5 + 3 + 4 = 17; To the other accelerator of the same server: 32 − 10 − 17 = 5; Received: A 6, B 7, C 12, D 7

> **Calculation.** Copies if each server receives a token once: Tokens with an expert on the other server: 3 + 3 + 3 + 3 = 12; Instead of 17: 29% fewer

*The load is uneven.* C receives twice as many rows as A, because expert 5 is popular. All accelerators wait for C before the next layer can begin (§2).

*All numbers in the table come from the router.* With other tokens, the next step has another table. A buffer that is allocated before the step cannot have exactly the right size, and a CPU that is to start the transfers has to be told the numbers first (§6).

**Figure 1.** One dispatch in the small example. The width of a line shows how many copies one accelerator sends to another, and its colour whether they leave the server. With one copy for each expert, 17 copies cross the network. *Try:* change to one copy for each server. Now 12 copies cross, and the receiving accelerator passes them on inside its server. The rows that each accelerator has to compute remain the same, 12 on C against 6 on A. *Simplified:* copies that stay on their own accelerator are not drawn, and the combine takes the same routes in the opposite direction.

**To remember.** An exchange consists of choosing, sorting, announcing, sending, computing, returning, and adding. Its sizes are known only after the router has run, and they differ between the accelerators.

### Bytes of the large model

In DeepSeek-V3, how many copies of a token cross the network depends on the way of sending. Three ways are compared.

- *One copy for each expert.* A token uses eight experts in eight servers. If the choice were uniformly random, seven of the eight copies would leave the server.
- *One copy for each server.* Several of the eight experts are often on the same server, and one copy is then enough for them. On average 4.6 copies leave the server.
- *At most four servers.* With the restricted router, at most four copies are sent, and fewer if one of the servers is the token’s own. We calculate with four. [Calculation: Copies that cross the network, for one token: One for each expert: 8 × 7/8 = 7; One for each server: a given server holds none of the 8 experts with probability 0.34, so 7 × (1 − 0.338) = 4.6; With the limit: at most 4]

The size of a copy depends on the number format. DeepSeek-V3 converts the vectors to 8 bits before the dispatch [DeepSeek-AI et al. 2024b, Section 3.3 FP8 Training, ‘Low-Precision Communication’], and keeps the combine in 16 bits [DeepSeek-AI et al. 2024b, Section 3.3 FP8 Training, ‘Low-Precision Communication’], for the sake of precision. A copy to an expert therefore has 7.2 kB, and a result 14.3 kB. For four copies there and back, a token causes 86 kB of traffic in each layer, and 4,096 tokens cause 352 MB.

> **Calculation.** Bytes of one token in one layer, forward pass: One copy to an expert: 7,168 × 1 byte = 7.2 kB; One result: 7,168 × 2 bytes = 14.3 kB; Four copies there and back: 4 × 3 × 7,168 = 86,016 bytes = 86 kB; 4,096 tokens: 352 MB

Neither the number of experts in the model nor their size appears in this calculation.

**To remember.** Traffic of a token in one layer = copies that leave the server × width × bytes, once there and once back. One copy for each server is the first saving, and a limit on the number of servers the second.

### Time of the exchange

Whether 352 MB in a layer is much depends on the computation that these data feed. The report states neither the tokens in a pass nor the rates that were reached. We assume 4,096 tokens for each GPU, half of the 16-bit peak rate, the full 50 GB/s of the network card, and equal loads. The number of tokens cancels when the two times are compared, whereas the two rates do not.

In a gather, a whole server can reach about 400 GB/s, because one copy of the data for each server suffices, and its eight cards share the transfer (see Lecture 4.1). An all-to-all has no such saving in general. Every GPU sends different data, and each has only 50 GB/s for its own [How to Scale Your Model, Ch. 12, ¶102]. The copies that can be saved are already subtracted from the bytes above.

**Computation.** An expert consists of three matrices between the width of the model and its inner width of 2,048. The nine experts of a token, the shared one included, require 793 million operations. For 4,096 tokens this takes 6.6 ms at half the 16-bit peak, and 3.3 ms at half the 8-bit peak.

> **Calculation.** Computation of the experts for one token: Three matrices with 7,168 × 2,048 numbers, 2 operations for each: 6 × 7,168 × 2,048 = 88 million; Nine experts: 793 million operations; 4,096 tokens: 3.25 × 10¹² ÷ 495 TFLOP/s = 6.6 ms; At half of 1,979 TFLOP/s, the peak in 8 bits: 3.3 ms

**Exchange.** With at most four copies, dispatch and combine take 7.0 ms at 50 GB/s. With one copy for each server and no limit it would be 8.2 ms, and with one for each expert 12.3 ms. A program does not necessarily reach the second value. In a benchmark of DeepSeek’s library for inference, with 128 tokens on each of 128 H800s, the stated times and rates correspond to about eight copies for each token (our calculation, see Lecture 7.3 §5).

> **Calculation.** Time of the exchange for 4,096 tokens, forward pass: At most four copies: 352 MB ÷ 50 GB/s = 7.0 ms; One for each server: 8.2 ms; One for each expert: 12.3 ms

DeepSeek reports a ratio of similar size. The communication between servers leads to an inefficient ratio of computation to communication of about 1:1 [DeepSeek-AI et al. 2024b, Section 3.2 Training Framework, ‘3.2.1 DualPipe and Computation-Communication Overlap’]. The report states neither what it counts as computation nor whether the ratio was measured, so it does not confirm our estimate.

**Forward and backward pass.** The backward pass requires twice the computation of the forward pass, but only the same number of bytes. For both together, the experts of a layer compute for 19.7 ms at half the 16-bit peak and exchange data for 14.1 ms.

> **Calculation.** Forward and backward pass of one layer: Computation: 3 × 6.57 = 19.7 ms; Exchange: 2 × 7.05 = 14.1 ms

**The whole model.** The 58 layers with experts exchange data for 0.82 s in a pass. The products with the weights of the entire model, those of attention included, take 1.84 s. The products between the tokens are omitted (see Lecture 1.1 §1). Under these assumptions, and if none of the exchange is hidden, the exchange accounts for 31% of the sum. At the full 16-bit peak, which is also half the 8-bit peak, it would be 47%.

> **Calculation.** Share of the exchange in a pass: Exchange: 58 layers × 14.1 ms = 0.82 s; Computation: 6 × 37 billion × 4,096 ÷ 495 TFLOP/s = 1.84 s; 0.82 ÷ (0.82 + 1.84) = 31%; At the full 16-bit peak, or half the 8-bit peak, the computation takes 0.92 s: 0.82 ÷ 1.74 = 47%

This estimate can be compared with a measurement. For DeepSeek-V3 on H100 servers with 64 GPUs in a group, Megatron-Core reports that the exchange still takes 30 to 40% of the time of a step [Yan et al. 2026a, 4.2. Breaking the Communication Wall, ‘4.2.3. EP Communication Overlapping: Hiding EP Com…], although it already uses a library that saves redundant copies. Our 31% are of the same order, although this run may differ from our assumptions.

Figure 2 shows that smaller experts shorten only the computation. Many small experts for each token, which Lecture 3.3 §2 recommends up to a point for the quality of the model, therefore increase the share of the exchange.

**Figure 2.** Computation of the experts and exchange of one layer in the running example, for the 4,096 tokens of one GPU in the forward pass. At an inner width of 2,048, the computation takes 6.6 ms, and the exchange 12.3, 8.2, or 7.0 ms, depending on how the copies are sent. *Try:* reduce the inner width to 1,024. The computation falls to 3.3 ms, whereas the three bars of the exchange do not change. *Simplified:* our calculation with half the 16-bit peak rate, the full bandwidth of the network card, and equal loads. Attention, latency, and the time for sorting are omitted.

**To remember.** In the running example, the exchange takes about as long as the computation of the experts at half the 16-bit peak, and twice as long at half the 8-bit peak. Smaller experts would shorten the computation and not the exchange.

The ratio of computation and exchange as a formula

The comparison can be written with the quantities of Lecture 1.1. Let $h$ be the width of the model, $h_{\mathrm{ff}}$ the inner width of an expert, $r$ the number of experts that a token uses, the shared one included, and $\bar g$ the number of its copies that cross the network. A number occupies $e_{\mathrm{dispatch}}$ bytes on the way to the expert and $e_{\mathrm{combine}}$ on the way back. The operations and bytes of a token in the forward pass are

$$
\begin{aligned}
W &= 6\,h\,h_{\mathrm{ff}}\,r , \\
Q_{\mathrm{net}} &= (e_{\mathrm{dispatch}} + e_{\mathrm{combine}})\,h\,\bar g .
\end{aligned}
$$

Their quotient is the *network intensity*, the number of operations for each byte that crosses the network:

$$
I_{\mathrm{net}} = \frac{6\,h_{\mathrm{ff}}\,r}{(e_{\mathrm{dispatch}} + e_{\mathrm{combine}})\,\bar g} .
$$

The width $h$ cancels. The exchange is the longer of the two if $I_{\mathrm{net}}$ is smaller than the compute rate divided by the bandwidth. For the running example, $I_{\mathrm{net}} = 6 \times 2{,}048 \times 9 \div (3 \times 4) = 9{,}216$ operations for each byte, and the rate divided by the bandwidth is $495 \times 10^{12} \div (50 \times 10^{9}) = 9{,}900$.

**To remember.** The width of the model cancels. The inner width of the experts, the number of copies, the number format, and the hardware decide.

Servers that a token visits on average

The average of 4.6 copies follows from counting. The $E = 256$ experts are spread evenly over 8 servers, 32 on each, and a token chooses 8 different experts at random. A given server holds none of them with probability

$$
q = \binom{224}{8} \Big/ \binom{256}{8} = 0.338 .
$$

A token has seven servers other than its own, and each of them is needed with probability $1 - q$. The expected number of copies is therefore $7 \times 0.662 = 4.6$.

The same formula reproduces two measurements by the authors of X-MoE. They examined a conventional program with 256 experts, of which each token used 8, and counted the copies between servers that one copy for each server would have made unnecessary. For experts on two servers the formula gives 75.1%, equal to the maximum that the authors report [Yuan et al. 2025b, 3.3. Expensive All-to-All on HPC Platform with Heterogeneous and Hierarchical Network]. For four servers it gives 54.8%, which is the value that they measured for a group of 32 accelerators [Yuan et al. 2025b, 5.4. Analysis Results, ‘5.4.2. How does RBD reduce MoE dispatching latency?’], with eight on each server [Yuan et al. 2025b, 5.1. Evaluation Methodology]. That the 75.1% belong to two servers is our interpretation.

A trained router does not choose at random, so the average of a real model can differ in either direction.

**To remember.** The more servers hold the experts of a layer, the fewer copies are saved by sending one for each server.

### Experts inside one fast domain

If all members of the group are connected by fast links, no copy has to cross the network. For this reason NVIDIA recommends to choose the group so that it fits into the fast domain [Yan et al. 2026a, 9.1. A Systematic Optimization Workflow, ‘Guideline 2: Keep EP and TP Communication Withi…], together with tensor parallelism, if it is used. In a server with eight GPUs, this is possible only for models whose experts fit into eight memories. In a rack with 72 connected GPUs, the 64 members of the running example fit. For answering only a few requests at a time, one server can also keep experts in the memory of the host (see Lecture 7.3 §7).

The effect has been measured for a layer of the same width with 4,096 tokens and 256 experts. In a group of 64 GPUs on eight H100 servers, dispatch and combine took 9.0 ms with NVIDIA’s own library, and in a GB200 rack 1.4 ms, a factor of 6.4. §3 shows the table. In the rack, the exchange requires no overlap with computation [Yan et al. 2026a, 9.2. Case Study: Tuning DeepSeek-V3 on GB200 and H100, ‘Communication Wall’], according to the same paper. Its general advice is more careful: for very large models such as DeepSeek-V3, the volume may exceed what the fast links can hide [Yan et al. 2026a, 9.1. A Systematic Optimization Workflow, ‘Guideline 2: Keep EP and TP Communication Withi…], and overlap is then needed there as well.

> **Calculation.** Exchange across servers and inside a rack: H100 servers: 4,626 + 4,398 µs = 9.0 ms; GB200 rack: 675 + 744 µs = 1.4 ms; Ratio: 6.4

**To remember.** Choose the group of experts so that it fits into the fast domain, if the model allows it. The bytes then cost much less, and signals, sorting, and launches by the CPU gain weight (§3, §6).

#### Traffic in the network (research level)

The traffic between experts is a difficult load for a network. NVIDIA describes it as bursts in few large flows, which lose bandwidth if a fixed rule places several of them on the same link [NVIDIA 2026, MLPerf Training v6.0 post, Unprecedented scale and throughput across the scale-out fabric]. If an expert is popular, many senders transmit to the same receiver at once [NVIDIA 2026, MLPerf Training v6.0 post, Unprecedented scale and throughput across the scale-out fabric], a situation called incast. Both statements are from a product text without measurements.

Meta’s experience with its own network agrees on the pattern. When its engineers tuned the control of congestion, they used an all-to-all of 128 GPUs, because it showed the worst congestion of their training loads [Gangidi et al. 2024, Section 5.2 Congestion Control]. DeepSeek recommends, for the same reason, networks that distribute the packets of a flow over several routes, since this performs better for a large all-to-all [Zhao et al. 2025a, 5.2. Low Latency Networks, ‘5.2.2. Recommendations for RoCE Improvements’].

**To remember.** An uneven router also makes the network uneven: a popular expert concentrates the traffic of many senders on one receiver.

#### Recomputing a layer with experts (research level)

Lecture 4.1 §6 reduces the memory for activations by computing a layer a second time in the backward pass. For a layer with experts this can repeat the exchange as well. If the recomputed part contains the router, the dispatch, the experts, and the combine, then the communication is executed again during the backward pass [Tao et al. 2026, Section 13.2 Recomputing a Routed Block Repeats Its Communication]. The layer then has six exchanges in place of four.

A program can avoid this by keeping the tokens that have arrived and recomputing only the experts, at the price of the memory for these tokens.

**To remember.** Check whether the recomputed part of a layer contains the exchange. If it does, recomputation costs bytes as well as operations.

## 2. Uneven loads

**In short.** The router does not distribute the tokens equally. If each expert has a fixed number of places, tokens beyond it are dropped and other places remain empty. If there is no limit, nothing is lost, but all members of the group wait for the one with the most tokens, and memory has to be available for the worst case. Counting the places for each accelerator, and not for each expert, reduces the drops without additional memory. Copies of popular experts on other accelerators level the load itself, at the price of moving weights.

Lecture 3.3 describes why a router becomes uneven and how a bias corrects it. The correction works on average, and a single batch still deviates from the balance. This section treats what remains.

### A fixed number of places

The oldest solution gives every expert a buffer of fixed size, the expert capacity (see Lecture 3.3 §1). It is the average load of an expert times a *capacity factor*, which is somewhat larger than one. Tokens beyond the capacity are not processed by this expert, and an expert with fewer tokens has its buffer filled up with empty rows [Gale et al. 2022, Section 2.2 Permutation]. Such a skipped assignment is called a *drop*. The token itself is not lost. It keeps the results of its other experts and passes through the residual connection.

In the small example of §1, the average load of an expert is 4 tokens. With a capacity factor of 1.25, each expert has 5 places. Expert 5 was chosen by 8 tokens, so 3 are dropped. At the same time 11 of the 40 places are empty, and their rows are transferred and computed without a result.

> **Calculation.** A limit in the small example: Average load of an expert: 32 ÷ 8 = 4, times 1.25 = 5 places; Expert 5: 8 − 5 = 3 dropped, 9% of 32; Computed rows: 8 × 5 = 40, of which 29 are filled and 11 empty

The advantage is that all sizes are known in advance. The buffers can be allocated once, and the CPU can start every transfer without waiting (§6).

How much drops impair a model has been measured mainly in small experiments (see Lecture 3.3 §1). Microsoft states without numbers that they led to worse performance [Frontier Pre-training at Microsoft AI, ¶36]. In an experiment with 64 experts, of which each token used one, a capacity factor of 1 reduced the validation loss by 0.15 compared with a model without experts, and training without drops reduced it by 0.26 [Gale et al. 2022, Section 3 Motivation: Token Dropping in MoEs]. The model was trained on a single GPU.

**To remember.** A fixed capacity makes all sizes known in advance. The price is dropped tokens at popular experts and empty places at the others.

### No limit

The opposite solution abolishes the limit. DeepSeek-V3, for example, drops no tokens in training [DeepSeek-AI et al. 2024b, Section 2.1 Basic Architecture, ‘No Token-Dropping’], which its authors attribute to the balanced load. Each expert then computes exactly the tokens that it receives. The loss of quality disappears, and two other costs take its place.

**Waiting.** The next layer can begin only when the results of all experts have returned, so the member with the most tokens determines the time. In the small example C has 12 rows, whereas the average is 8, and the layer takes about 1.5 times as long as with equal loads. This ratio of the largest load to the average is called *imbalance* here. It is the MaxVio of Lecture 3.3 §3 plus one, for accelerators in place of experts. In a training run of DeepSeek-V4-Flash, a later and smaller model, Prime Intellect measured 1.3 to 1.6 in typical steps, and up to 1.9 in the most uneven layers [Prime Intellect 2026, load balancing in Mega MoE, The Straggler Problem].

**Memory.** A program without a limit has to provide for the worst case, or it has to allocate a buffer of a new size in every step. On average, a GPU of the running example receives 32,768 rows for a layer, or 0.23 GB. In the worst case, every token of the group chooses the four experts of the same GPU, which then receives 32 times as much, 7.5 GB.

> **Calculation.** Memory for the worst case: Average: 4,096 tokens × 8 copies = 32,768 rows for each GPU, × 7,168 bytes = 0.23 GB; Worst case: all 64 × 4,096 = 262,144 tokens choose the four experts of one GPU, 1.05 million rows, 7.5 GB; 1,048,576 ÷ 32,768 = 32 times

**To remember.** Without a limit no token is lost, but the busiest accelerator determines the time, and the worst case the memory.

### One limit for a whole accelerator

Between the two solutions lies a third, in which the places are counted for each accelerator, and not for each expert. If expert 5 receives more tokens than its share, it can use places that expert 6 on the same accelerator leaves empty. In the small example, C has 10 places for both experts together and receives 12 tokens. Two are dropped in place of three.

> **Calculation.** The same places, counted for each accelerator: 2 experts × 5 places = 10 places; C receives 12: 2 dropped, 6% of 32

With the same total number of places, such a common limit can never drop more tokens than separate ones [Tao et al. 2026, Section 10.4 A Shared Rank Budget Drops No More Routes than Matched Expert Budgets]. The effect increases with the number of experts that share the places, because their deviations partly cancel. Figure 3 shows it for a larger invented case.

**Figure 3.** Tokens for 32 experts on eight accelerators, for an invented uneven router. With a limit for each expert, all tokens above the dashed line are dropped, 13.2% in total. With the same places counted for each accelerator, only 4.1% are dropped, because a popular expert uses the empty places of its neighbours. *Try:* increase the capacity factor to 1.6. The common limit then drops nothing, whereas separate limits still drop 8.0%. *Simplified:* the loads are synthetic, 4,096 assignments distributed by a fixed rule, and the placement of the experts is arbitrary.

One pretraining run has published such numbers. The Marin project and Open Athena trained a model with 535 billion parameters, of which 23 billion are active [Marin 2026, Upgrading the Engine, Where we started], with 6 of its 384 experts on each of 64 GPUs [Marin 2026, Upgrading the Engine, Moving tokens between GPUs].

- The program used at the start counted the places for each pair of sending and receiving GPU, 4,096 groups [Marin 2026, Upgrading the Engine, Moving tokens between GPUs] in all. With a capacity factor of 1.15, 3.4% [Marin 2026, Upgrading the Engine, Moving tokens between GPUs] of the assignments were dropped.
- During the run it was replaced by an exchange with pieces of variable size and one buffer for each receiving GPU [Marin 2026, Upgrading the Engine, Moving tokens between GPUs], 64 groups. In a test on one rack, the drops fell from 2.7% to 0.022% [Marin 2026, Upgrading the Engine, Making it fast] at about the same speed.

The team reports that this was the only change during the run that affected how the model learned, and not just the speed [Marin 2026, Upgrading the Engine, Swapping the engine mid-flight]. The post does not state by how much (Marin 2026, Upgrading the Engine).

**To remember.** Count the places for each receiving accelerator, and not for each expert or sender. With the same number of places, this never drops more tokens, and in the Marin run it dropped far fewer.

### Copies of popular experts

The third approach levels the load itself: a popular expert is copied to an accelerator with few tokens, and the two copies share its work. In the small example, a copy of expert 5 on A could take 4 of its 8 tokens. A would then have 10 rows and C would have 8.

In inference this is inexpensive, because the weights do not change. In training, each copy costs two further transfers. Its weights have to be sent before the forward pass of the layer, and its share of the gradient has to be returned and added in the backward pass [Yan et al. 2026a, 4.3. Breaking the Compute Efficiency Wall, ‘ECHO: Elastic Cloning for Hot Experts’]. A copy is therefore worthwhile only if it removes more waiting time than these transfers cost, and the plan has to be made in every pass, after the router has run.

UltraEP, a system for racks with fast links, plans the copies for every layer and micro-batch. In the authors’ production training it reached over 92% of the throughput that equal loads would give, and 9.6% more on average than without balancing [Wei et al. 2026, 8.6. Production MoE Training].

**To remember.** Copies of popular experts shorten the wait for the busiest accelerator. In training they cost a transfer of weights and one of gradients, so they need fast links.

Capacity and drops as formulas

A batch of $n_{\mathrm{batch}}$ tokens in the group, of which each chooses $k_E$ of $E$ experts, gives an expert $k_E n_{\mathrm{batch}}/E$ tokens on average. With the capacity factor $c_{\mathrm{cap}}$, the capacity [Hwang et al. 2022, Section 2.1 Background & Related Work, ‘Dynamic Workload of MoE’] is

$$
n_{\mathrm{cap}} = c_{\mathrm{cap}}\,\frac{k_E\, n_{\mathrm{batch}}}{E} .
$$

If expert $j$ of an accelerator is chosen by $x_j$ tokens, separate limits drop $\sum_j \max(x_j - n_{\mathrm{cap}},\,0)$ of them. A common limit for the $m$ experts of the accelerator drops $\max(\sum_j x_j - m\,n_{\mathrm{cap}},\,0)$. The second number is never larger, because the positive part of a sum is at most the sum of the positive parts.

**An uneven load is not chance.** With 1,024 tokens, 8 experts, and 2 choices for each token, the average load is 256 and the capacity at a factor of 1.25 is 320. If the choices were random, the load would have a standard deviation of about 14, and the capacity would lie more than four standard deviations above the average. Drops would hardly ever occur. They occur in practice because a trained router prefers certain experts for certain data.

**To remember.** Random choices alone would almost never exceed a capacity factor of 1.25. Drops are a sign of preferences of the router.

Drops after the main run

The Marin team also reports what happened after the change to a common buffer, in later stages of training (Marin 2026, Upgrading the Engine).

- *Longer sequences.* A batch then contains fewer different texts, so that their preferences average out less and more tokens are dropped [Marin 2026, Upgrading the Engine, Where we started]. The team kept the drops below 0.2% by raising the capacity factor from 1.15 to 1.5 [Marin 2026, Upgrading the Engine, Robust MoE with routing imbalance] when the context grew to 65,000 tokens.
- *Fine-tuning.* The data changed suddenly, and the bias of the router was kept fixed. In the first steps, one expert received 35 times the average load [Marin 2026, Upgrading the Engine, Robust MoE with routing imbalance]. The team measured the loads for 25 steps and placed popular experts next to unpopular ones, which reduced the average drops in early steps from 5.0% to 0.8% [Marin 2026, Upgrading the Engine, Robust MoE with routing imbalance]. Later in the run the drops of single layers increased again, in the last one to about 16% [Marin 2026, Upgrading the Engine, Robust MoE with routing imbalance].
- *Copies.* The six most popular experts were then copied to every GPU, and chosen anew before each step. This cost 3 to 5% of the time of a step, and in the worst layer the drops still approached 2% [Marin 2026, Upgrading the Engine, Robust MoE with routing imbalance].

**To remember.** A limit that suffices in pretraining can fail when the data or the length of the sequences change. Record the drops for each layer, and not only the average.

Four systems that copy experts during training

All four plan after the router has run. They differ in the number of spare places and in the goal of the plan.

| System                 | Method                                                                                                                                                                                                                                                                 | Reported by its authors                                                                                                                                        |
|:-----------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------|
| ECHO, in Megatron-Core | copies experts to accelerators with few tokens and adds the gradients of the copies to the original [Yan et al. 2026a, 4.3. Breaking the Compute Efficiency Wall, ‘ECHO: Elastic Cloning for Hot Experts’]                                                             | no separate measurement found                                                                                                                                  |
| UltraEP                | searches the smallest maximum load that copies can achieve [Wei et al. 2026, 5.1. Replication], with one set of places for all layers, which reduces a place in Qwen3-235B from 3.3 GB to 36 MB of weights [Wei et al. 2026, 4.1. Expert Layout and Memory Management] | 94.6% of the throughput with equal loads [Wei et al. 2026, 1. Introduction] in tests of 20 steps                                                               |
| MoonEP, for Kimi K3    | gives every accelerator exactly the same number of tokens [Team et al. 2026b, Section 5.2 Infra for 3T-class Pre-Training, ‘Perfect balance with bounded redundant expe…]                                                                                              | no throughput with and without it found                                                                                                                        |
| Prime Mega MoE         | plans and copies inside the kernel that computes the experts (Prime Intellect 2026, load balancing in Mega MoE)                                                                                                                                                        | layers 1.20 times faster on average [Prime Intellect 2026, load balancing in Mega MoE, On Real DeepSeek-V4 Routing] with routing recorded in a fine-tuning run |

For the last system, one value can be recalculated. With 16 GPUs, the load of the busiest one fell from 1.56 to 1.10 times the average [Prime Intellect 2026, load balancing in Mega MoE, Across Nodes]. If the time followed this load alone, the layer would be 1.56 ÷ 1.10 = 1.42 times faster, and 1.41 [Prime Intellect 2026, load balancing in Mega MoE, To InfiniBand and Beyond] was measured. The plan and the copies thus cost almost nothing in this case.

How many spare places for copies does each accelerator need? The authors of Kimi K3 have proved that a perfectly equal distribution is always possible if every accelerator has as many spare places as experts of its own [Team et al. 2026b, Section 5.2 Infra for 3T-class Pre-Training, ‘Perfect balance with bounded redundant expe…]. In the running example this means four spare places for each GPU. An exactly equal load has a second advantage. The buffer for the received tokens needs only the average size, and not that of the worst case [Team et al. 2026b, Section 5.2 Infra for 3T-class Pre-Training, ‘Zero-copy communication’].

> **Calculation.** Spare experts that always suffice: 256 experts ÷ 64 GPUs = 4 of its own for each, and at most 4 spare ones

**To remember.** Compare such systems by the throughput with equal loads that they reach. The gain over no balancing depends mainly on how uneven the router was.

#### The balancing loss does not measure the load (research level)

Lecture 3.3 §3 describes an additional loss that encourages the router to balance. A low value of this loss is not evidence of an equal load. Olmo-core tested this with a model of 48 layers and 64 experts, of which each token used 4. In a run with a strong balancing loss, the loss term decreased between an early and a late period, whereas the largest imbalance, here between experts and not accelerators, rose from 2.7 to 6.3 [Tao et al. 2026, Table 20].

The authors limit their claim. The test shows that this can happen, and not how often, or from which strength of the loss on [Tao et al. 2026, Section 10.8 Gradient Dynamics and the Joint Objective, ‘10.8.1 Empirical Signature of Re…]. Their practical conclusion is that a lower balancing loss did not certify a more balanced load [Tao et al. 2026, Section 10.8 Gradient Dynamics and the Joint Objective, ‘10.8.1 Empirical Signature of Re…].

**To remember.** Record the number of tokens that each accelerator receives. The balancing loss is not a substitute for it.

#### Loads known from the generation of data (research level)

In reinforcement learning, the model is trained on responses that it has generated shortly before. The load of a training batch can then be known in advance. In MiniMax’s system, the servers that generate the responses record which experts each token used [MiniMax 2026, Forge V2.0, Rollout-Driven EPLB], and the trainer exchanges experts between its servers by these counts before a step [MiniMax 2026, Forge V2.0, Rollout-Driven EPLB]. During the step it also copies popular experts inside a server. For both measures together, the company reports about 15% more efficient training than without balancing [MiniMax 2026, Forge V2.0, Rollout-Driven EPLB]. The post concerns a model with 3 trillion parameters, and does not state the number of accelerators or how uneven the loads were (MiniMax 2026, Forge V2.0).

The forecast is exact only if the trainer selects the same experts as the server did. Lecture 6.6 explains why the two can differ.

**To remember.** If the training data were generated by the same model, the expert loads can be planned from the recorded choices.

## 3. Fewer messages and fewer copies

**In short.** Two different losses can be avoided in an exchange. If the messages are small, their latency determines the time, and it helps to collect the data of a whole server before they are sent. If they are large, only the bytes count, and it helps to send each token once to a server and to distribute it there. The results are added inside the server before they return. A kernel of NVIDIA that works in this way halved the time of the exchange across eight servers. In a rack with fast links the gain is small, and other costs decide.

Lecture 1.1 §4 describes the time of a message by a fixed latency and a transfer time for each byte. An exchange can lose time in either part, and the remedies differ.

### Many small messages

In the plain form of an all-to-all, every accelerator sends one message to every other one. The more members the group has, the more messages there are, and the smaller each of them becomes [Hwang et al. 2022, A.1 Motivation: Small Size of Message Transfer]. With 64 members and 1 MiB of data for each, a message has only 16 KiB. At the latency of 5 µs assumed in Lecture 1.1, such a message consists almost entirely of waiting.

The remedy is an exchange in two steps. First, the accelerators of a server exchange data among themselves, so that each of them collects what the whole server has to send to one partner in each other server [Hwang et al. 2022, A.2 Approach and Challenges]. Then these larger messages cross the network. In the example, each accelerator sends 7 messages inside its server and 7 to other servers, in place of 63. With a latency of 2 µs and 160 GB/s [DeepSeek-AI et al. 2024b, Section 3.2 Training Framework, ‘3.2.2 Efficient Implementation of Cross-Node All-to-All…] inside the server, as DeepSeek states for the H800, the estimated time falls from 298 to 73 µs.

> **Calculation.** Plain and two-level exchange of 1 MiB: Plain, 56 partners in other servers: 56 × 5 µs + 7/8 × 1 MiB ÷ 50 GB/s = 280 + 18 = 298 µs; Two-level: 7 × 2 µs + 7/8 × 1 MiB ÷ 160 GB/s + 7 × 5 µs + 7/8 × 1 MiB ÷ 50 GB/s = 14 + 6 + 35 + 18 = 73 µs

The bytes that cross the network remain the same, and the first step adds traffic inside the server. For large messages the detour therefore costs more than it saves, as our estimate for three sizes shows.

| Data of each accelerator | Plain exchange | Exchange in two steps |
|-------------------------:|---------------:|----------------------:|
|                    1 MiB |        0.30 ms |               0.07 ms |
|                   32 MiB |        0.87 ms |               0.82 ms |
|                  256 MiB |         5.0 ms |                6.2 ms |

In the running example, the plain exchange would send 3.7 MB to each partner. The transfer of such a message takes 73 µs, against a latency of about 5 µs. Latency is thus not the problem of this training run, and only fewer bytes make the exchange shorter. In inference, where a GPU processes few tokens at a time, the same exchange consists of small messages, and the latency becomes decisive (see Lecture 7.3).

> **Calculation.** Messages of the plain exchange in the running example: 4,096 tokens × 8 copies × 7,168 bytes = 235 MB for each GPU, ÷ 64 = 3.7 MB for each partner; Transfer: 3.7 MB ÷ 50 GB/s = 73 µs, against a latency of 5 µs

**To remember.** Compare the size of a message with latency × bandwidth, here 250 KB. Collect messages that are much smaller. For larger ones, reduce the bytes.

### One copy for each server

The number of bytes falls if a token crosses the network only once for each server that needs it. DeepSeek’s kernel for the dispatch works in this way. A token is sent to the GPU with the same position in the other server, which forwards it at once over the fast links to the GPUs with its experts [DeepSeek-AI et al. 2024b, Section 3.2 Training Framework, ‘3.2.2 Efficient Implementation of Cross-Node All-to-All…].

In the small example, A has the first position in its server, and C the first in the other. A sends its second, third, and fourth token once each to C. C keeps the second for its experts 5 and 6. It keeps the third for expert 5 and forwards it to D for expert 8, and it forwards the fourth to D for expert 7. Three copies have crossed the network in place of five.

The return path offers a further saving. The two results of A’s third token are computed on C and D. They do not have to return separately, because A would only add them. D therefore sends its result to C, which multiplies both by their weights, adds them, and returns one vector. In this way the combine adds the results while it forwards them [DeepSeek-AI et al. 2024b, Section 3.2 Training Framework, ‘3.2.2 Efficient Implementation of Cross-Node All-to-All…], and the return path has as few copies as the dispatch.

This method requires more than a library for copying. Forwarding needs the list of experts for every token, and the combine needs arithmetic. The work is done by a kernel on the GPU, in which groups of threads have different tasks: some send to the network, others forward, and others receive. DeepSeek reserves 20 compute units [DeepSeek-AI et al. 2024b, Section 3.2 Training Framework, ‘3.2.2 Efficient Implementation of Cross-Node All-to-All…] of each GPU for it, of the 132 of an H800. During this time they are not available for the experts, which §4 takes into account.

DeepSeek has published its kernels as the library DeepEP. NVIDIA’s HybridEP, a part of Megatron-Core, follows the same principle [Yan et al. 2026a, 4.2. Breaking the Communication Wall, ‘4.2.2. DeepEP and HybridEP: Maximizing EP Bandwidt…].

**To remember.** Send each token once to a server, distribute it there, and add the results before they return. This saves bytes on the slow network and costs compute units on the GPU.

### Measured exchanges

NVIDIA compared its HybridEP with a standard all-to-all, for a layer of width 7,168, sequences of 4,096 tokens, and 256 experts [Yan et al. 2026a, 4.2. Breaking the Communication Wall, ‘4.2.2. DeepEP and HybridEP: Maximizing EP Bandwidt…]. The table gives the time of one dispatch and one combine in milliseconds.

| Exchange | GPUs | H100 servers, plain |           H100 servers, HybridEP | GB200 rack, plain | GB200 rack, HybridEP |
|:---------|-----:|--------------------:|---------------------------------:|------------------:|---------------------:|
| Dispatch |    8 |                1.27 |                             0.66 |              0.74 |                 0.39 |
| Dispatch |   64 |                9.16 | 4.63 [Yan et al. 2026a, Table 7] |              0.93 |                 0.68 |
| Combine  |   64 |                8.73 | 4.40 [Yan et al. 2026a, Table 7] |              0.83 |                 0.74 |

Across eight H100 servers, HybridEP halves the time. The saved copies explain only a part of this. With random choices, 4.6 copies in place of 7 (§1) would give a factor of 1.5. In the rack, where no copy crosses a slow link, the gain for 64 GPUs is a factor of 1.4 in the dispatch and 1.1 in the combine. The table contains only the transfer [Yan et al. 2026a, 4.2. Breaking the Communication Wall, ‘4.2.2. DeepEP and HybridEP: Maximizing EP Bandwidt…]. The sorting that the plain exchange also requires is not included.

> **Calculation.** Gain of HybridEP over the plain exchange: H100, 64 GPUs: 9,164 ÷ 4,626 = 1.98 and 8,727 ÷ 4,398 = 1.98; GB200, 64 GPUs: 930 ÷ 675 = 1.38 and 827 ÷ 744 = 1.11

**To remember.** Across eight servers, NVIDIA’s kernel halved the exchange, partly by saving copies. Inside a rack its gain was small, so measure the plain all-to-all as well.

Both forms of the exchange as formulas

Let the group have $p$ members, $n_{\mathrm{node}}$ in each server, and let each send $M$ bytes in total. The latency is $\alpha_{\mathrm{in}}$ inside a server and $\alpha_{\mathrm{out}}$ between servers, and $\beta$ is the reciprocal of the bandwidth. We neglect the traffic inside the server in the plain form, because it is fast. With $m = p/n_{\mathrm{node}}$ servers,

$$
\begin{aligned}
T_{\mathrm{plain}} \approx {} & (p-n_{\mathrm{node}})\,\alpha_{\mathrm{out}} + \tfrac{m-1}{m}\,M\,\beta_{\mathrm{out}} , \\
T_{\mathrm{two}} \approx {} & (n_{\mathrm{node}}-1)\,\alpha_{\mathrm{in}} + \tfrac{n_{\mathrm{node}}-1}{n_{\mathrm{node}}}\,M\,\beta_{\mathrm{in}} \\
& + (m-1)\,\alpha_{\mathrm{out}} + \tfrac{m-1}{m}\,M\,\beta_{\mathrm{out}} .
\end{aligned}
$$

The last term is the same in both. The two-step form replaces $p-n_{\mathrm{node}}$ latencies by about $n_{\mathrm{node}} + m$, and adds the second term. The table in the text uses 5 and 2 µs, and 50 and 160 GB/s. It counts one message after another, whereas real programs start several at once, so the plain form is less affected by latency than calculated.

The authors of Tutel measured the same tendency. The exchange in two steps was faster at 1 MiB, and slower at 32 and 256 MiB, unless the number of GPUs was large [Hwang et al. 2022, A.5 Evaluation]. In their comparison on 2,048 GPUs, the two-step exchange alone made a layer with experts 4.25 times as fast [Hwang et al. 2022, Section 5.2 Single MoE Layer Scaling].

**To remember.** The two-step form saves latencies and adds bytes inside the server. It is worthwhile for small messages and many servers.

Kernels for one rack

In a rack the bytes are cheap, and the authors of Mixture-of-Kittens identified two other costs (Sul et al. 2026).

**Signals.** The computation of a tile can start only when its tokens have arrived. If the sender writes the tokens into the memory of the receiver, every sender has to announce every portion. In their measurements this took 39 to 135 µs, or 8 to 18% of the dispatch [Sul et al. 2026, Section 3.1 Choosing the Right Communication Direction]. If instead the receiver reads the tokens from the memory of the sender, it knows by itself when they have arrived. Inside a rack, reading is as fast as writing.

**Preparation.** Before the exchange, each accelerator has to determine which tokens go where. Earlier designs spent up to 13% of the time of the layer [Sul et al. 2026, Section 1 Introduction] on it.

The authors also timed a complete layer with three published programs and with a simple one built on a standard all-to-all. In nearly half of their configurations, the simple program was the fastest of the four [Sul et al. 2026, Section 1 Introduction], mostly with 1,024 or 2,048 tokens for each GPU. With 4,096 tokens, HybridEP was usually the fastest of them, in agreement with the table above.

The kernel combines the dispatch, the experts, and the combine. On 512 GPUs, it increased the training throughput of the authors’ company by 41% compared with its earlier program based on DeepEP [Sul et al. 2026, Section 4.2 End-to-End Benchmarks]. The Marin team, which had written neither, tried it on GB200 racks, the generation before the GB300 racks of the authors, and achieved no substantial gain [Marin 2026, Upgrading the Engine, A detour through Mixture-of-Kittens]. It gives reasons that concern its own model, for example that it does not use 8-bit numbers [Marin 2026, Upgrading the Engine, A detour through Mixture-of-Kittens].

**To remember.** Inside a rack, let the receiver fetch the tokens, and reduce the signals and the preparation. The gain depends on the model and on the program that is replaced.

#### Single rows or blocks (research level)

An exchange can move each row by itself, or collect all rows for one partner into a block. Olmo-core uses both, depending on the link (Tao et al. 2026).

Inside a server, a kernel writes every token directly into its place in the buffer of the expert. This saves the reordering before and after the transfer. In one recorded forward pass on eight GPUs, dispatch and combine took 4.7 ms in place of 5.9 ms [Tao et al. 2026, Table 7]. The authors call this evidence for the mechanism, and not a controlled comparison [Tao et al. 2026, Section 5.4 Rowwise EP Removes Block Packing].

Between servers the order is reversed. There, each transfer is a request that the network card has to process, and with one request for each row, the card can reach its limit of requests before it reaches its bandwidth [Tao et al. 2026, Section 5.8 DeepEP v2 Provides an Optional EP Backend]. Olmo-core therefore sends blocks for each partner [Tao et al. 2026, Section 5.8 DeepEP v2 Provides an Optional EP Backend] between servers. The authors add that they have not measured this cause [Tao et al. 2026, Section 5.8 DeepEP v2 Provides an Optional EP Backend]. §5 estimates the number of requests for the running example.

**To remember.** Inside a server only the bytes count, so single rows can be written directly. Between servers the number of requests counts as well, so rows are sent in blocks.

#### Experts in several data centres (research level)

If the network is still slower, for example between two data centres, it can be cheaper to move the experts than the tokens. The exchange then takes so long that hiding it behind computation has little benefit [Yang et al. 2025c, Abstract]. Yang et al. therefore change the placement of the experts dynamically [Yang et al. 2025c, Abstract], so that tokens and their experts meet more often in the same place. Their system has the same name as NVIDIA’s HybridEP, but is unrelated to it.

They report speed-ups of up to 5.68 over three earlier systems [Yang et al. 2025c, I Introduction], in their own environment. Lecture 4.5 treats training over several sites in general.

**To remember.** Compare the bytes of the tokens with the bytes of the experts. On a very slow link, moving an expert once can cost less than sending tokens to it many times.

## 4. Hiding the exchange

**In short.** An exchange costs no additional time if the accelerator computes something else in the meantime. This work usually comes from another micro-batch, because the experts of the same micro-batch have to wait for their tokens. The transfer slows the computation beside it, by about a fifth in several measurements, so overlap pays only if the exchange is longer than this delay. In three large models, between 26 and 93% of the exchange was hidden, and the size of the experts determined much of the difference.

Lecture 4.1 §2 showed how a gather is hidden: it is started early, while the accelerator computes the layer before. For the exchange between experts, this is more difficult, for two reasons. The tokens cannot be sent before they have been computed, and the experts cannot start before they have arrived.

### When overlap pays

One after the other, the exchange and the computation take the sum of their times. If they overlap perfectly, they take the longer of the two. In practice they disturb each other, because the kernels that copy the tokens occupy compute units and use the main memory. Both times can increase when they overlap [Tao et al. 2026, Section 5.9 Overlap Is Not Free: Resource Contention].

In Megatron-Core’s test with DeepSeek-V3, DeepEP occupied 20 compute units and reduced the efficiency of the matrix products by about 20% [Yan et al. 2026a, 4.2. Breaking the Communication Wall, ‘4.2.3. EP Communication Overlapping: Hiding EP Com…]. Other measurements lie between 10 and 27% (box below). We calculate with 20%.

In the running example, forward and backward pass of a layer take 19.7 ms for the experts and 14.1 ms for the exchange, 33.8 ms one after the other. If they overlap and the slowdown applies to the whole computation, it is prolonged to 23.6 ms, and at best the exchange disappears behind it. The layer is then 1.43 times as fast.

> **Calculation.** One layer, one after the other and at the same time: One after the other: 19.7 + 14.1 = 33.8 ms; At the same time: the larger of 1.2 × 19.7 = 23.6 and 14.1 ms; 33.8 ÷ 23.6 = 1.43; Limit: 0.2 × 19.7 = 3.9 ms

The result would be different if the exchange were short. If compute units are reserved for it throughout, overlap prolongs the computation by 3.9 ms in any case, and a shorter exchange is better left exposed. If the computation is slowed only while the exchange runs, the delay shrinks with the exchange, and even a short one can be hidden with a gain.

Figure 4 allows other values.

**Figure 4.** The exchange and the computation of the experts in one layer of the running example, forward and backward pass together. One after the other they take 33.8 ms. At the same time they take 23.6 ms, although the computation is slowed by 20%. *Try:* shorten the exchange. Below 3.9 ms, the overlapping version is the slower one. *Simplified:* our model. The overlapping version takes as long as the longer of the two parts, the slowdown applies to the whole computation, and independent work is always available.

**To remember.** Overlap pays if the exchange takes longer than the delay that it causes in the computation. If the whole computation is slowed by 20%, this is an exchange longer than a fifth of it.

### Independent work

The computation that hides an exchange must not depend on it. Inside one layer and one micro-batch there is little of this kind. The shared expert can be used, but it is short.

The usual solution is a second micro-batch. While the tokens of one are being exchanged, the accelerator computes the attention or the experts of the other. In training it is best taken from the opposite pass: the forward pass of one micro-batch is merged with the backward pass of another [Yan et al. 2026a, 4.2. Breaking the Communication Wall, ‘4.2.3. EP Communication Overlapping: Hiding EP Com…]. The reason is memory. Two forward passes at the same time would store the activations of both [Yan et al. 2026a, 4.2. Breaking the Communication Wall, ‘4.2.3. EP Communication Overlapping: Hiding EP Com…]. A backward pass releases activations while the forward pass stores new ones, so that no additional memory is needed [Yan et al. 2026a, 4.2. Breaking the Communication Wall, ‘4.2.3. EP Communication Overlapping: Hiding EP Com…].

DeepSeek-V3 uses a pipeline that is designed for this purpose, DualPipe. It divides each pass into attention, dispatch, experts, and combine [DeepSeek-AI et al. 2024b, Section 3.2 Training Framework, ‘3.2.1 DualPipe and Computation-Communication Overlap’] and interleaves the parts of two micro-batches. Lecture 4.3 §5 compares it with the schedules of other models.

**To remember.** The work that hides an exchange usually comes from another micro-batch. A forward pass beside a backward pass provides it without additional memory.

### Reported results

Three reports on four models show how much overlap has achieved.

| Run                                                                                                    | Exchange hidden                                                                                                                                                     | What it shows                               |
|:-------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------|
| DeepSeek-V3 on H100 servers, Megatron-Core (Yan et al. 2026a)                                          | 93%, share of a step reduced from 30–40% to under 5% [Yan et al. 2026a, 4.2. Breaking the Communication Wall, ‘4.2.3. EP Communication Overlapping: Hiding EP Com…] | long exchange across servers                |
| Qwen3-Next, large version, 8,192 GPUs (Tessera: A Holistic Pipeline Parallelism Framework for Trill)   | 73%, with 8.3% of a step still exposed [Tessera: A Holistic Pipeline Parallelism Framework for Trill, Section 6.2 End-to-End Production Performance]                | start and end of the pipeline included      |
| Qwen3-Next, smaller version, 5,120 GPUs (Tessera: A Holistic Pipeline Parallelism Framework for Trill) | 26%, with 38.9% of a step still exposed [Tessera: A Holistic Pipeline Parallelism Framework for Trill, Section 6.2 End-to-End Production Performance]               | small experts compute for too short a time  |
| Olmo-core, four GPUs in one server (Tao et al. 2026)                                                   | throughput 1% higher [Tao et al. 2026, Section 15.3 Two-Batch Overlap]                                                                                              | the exchange was only a seventh of the time |

The second and third row are from the same system. By its authors’ explanation, the smaller model has fewer parameters for each expert, so its matrix products are too short to hide the exchange [Tessera: A Holistic Pipeline Parallelism Framework for Trill, Section 6.2 End-to-End Production Performance].

The last row shows that a possible gain may not be realised. The exchange took a seventh of the time, so that perfect overlap would have raised the throughput by at most 17% [Tao et al. 2026, Section 15.3 Two-Batch Overlap]. The two half batches that ran side by side, however, competed for the GPU, and their smaller kernels were less efficient [Tao et al. 2026, Section 15.3 Two-Batch Overlap]. The matrix products together took 20% longer [Tao et al. 2026, Section 15.3 Two-Batch Overlap]. The authors do not use this schedule in their current training [Tao et al. 2026, Section 15.3 Two-Batch Overlap].

**To remember.** In these reports, overlap achieved most where the exchange was long and the experts were large enough to cover it. Measure the exposed share first, and the slowdown afterwards.

Dividing one batch into chunks

Independent work can also be obtained from one batch, if it is divided into chunks. While the experts compute the first chunk, the tokens of the second are sent. Tutel divides only the two exchanges and the computation between them [Hwang et al. 2022, Section 3.2 Adaptive Pipelining for Linear & 2DH All-to-All, ‘Token partition for multi-s…] in this way.

Consider one exchange of time $T_{\mathrm{comm}}$ followed by a computation of time $T_{\mathrm{gemm}}$, divided into $n_{\mathrm{ch}}$ chunks. Without disturbance and latency the time is about

$$
\max(T_{\mathrm{gemm}}, T_{\mathrm{comm}}) + \frac{\min(T_{\mathrm{gemm}}, T_{\mathrm{comm}})}{n_{\mathrm{ch}}} .
$$

If both take one unit of time, one chunk requires 2 units, two chunks 1.5, four 1.25, and eight 1.125. Each doubling gains only half as much as the one before, while the messages become smaller and the matrix products less efficient. Tutel therefore considers at most eight chunks [Hwang et al. 2022, Section 3.3 Dictionary of Optimal Parallelism & Pipelining].

The backward pass offers independent work of its own. The experts calculate the gradient of their inputs, which has to be sent, and the gradient of their weights, for which nobody waits. If the first is computed first, the second can hide the exchange [Yan et al. 2026a, 4.2. Breaking the Communication Wall, ‘4.2.3. EP Communication Overlapping: Hiding EP Com…].

Contrary results have been published. In a test of Olmo-core on 16 GPUs, four chunks remained slower than one at every setting [Tao et al. 2026, Section 5.9 Overlap Is Not Free: Resource Contention]. In a later test on 32 GPUs, they were faster only when few compute units served the transfer, and the best setting had no chunks [Tao et al. 2026, Section 5.9 Overlap Is Not Free: Resource Contention]. Alibaba evaluated the method for its production training and found it fragile at scale [Tessera: A Holistic Pipeline Parallelism Framework for Trill, Section 5 Engineering Experience and Discussion], because the smaller matrix products lost efficiency.

With a dispatch before the experts and a combine after them, the two exchanges also compete for the same links. If all three take one unit of time, the time cannot fall below 2, however many chunks are used.

**To remember.** Without disturbance, two to four chunks would achieve most of the possible gain. With a separate kernel for each chunk, two published evaluations found no lasting advantage. The two exchanges of a layer cannot hide each other.

Measured slowdowns

Three groups measured how much an exchange slows the matrix products beside it.

| Setting                                                                                                                  | Slowdown of the computation                                                                                               |
|:-------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------|
| DeepSeek-V3 with DeepEP, 20 compute units (Yan et al. 2026a)                                                             | about 20% [Yan et al. 2026a, 4.2. Breaking the Communication Wall, ‘4.2.3. EP Communication Overlapping: Hiding EP Com…]  |
| production training of Qwen3-Next, about 20 compute units (Tessera: A Holistic Pipeline Parallelism Framework for Trill) | 10 to 20% [Tessera: A Holistic Pipeline Parallelism Framework for Trill, Section 5 Engineering Experience and Discussion] |
| a test of Olmo-core on 16 GPUs, single rows between two servers (Tao et al. 2026)                                        | 22.9 to 27.0% [Tao et al. 2026, Table 9]                                                                                  |

In the last test, the overlap was still worthwhile: the pair took 5.8 ms in place of 7.8 [Tao et al. 2026, Table 9]. The authors also reduced the transfer to a single group of threads. This did not avoid the slowdown, and made the transfer about ten times slower [Tao et al. 2026, Section 5.9 Overlap Is Not Free: Resource Contention]. Occupied compute units are therefore not the only cause. The test does not contain the dependencies of a real layer [Tao et al. 2026, Table 9].

A transfer without compute units is the subject of §5.

**To remember.** Beside an exchange that uses compute units, matrix products were slowed by 10 to 27% in these tests. Fewer units for the transfer do not necessarily reduce it.

#### Overlap inside one kernel (research level)

Micro-batches and chunks are separate kernels. The overlap can also be placed inside one kernel, which computes a tile as soon as its tokens are there. The difficulty is that the two parts have different units: tokens arrive one at a time, whereas a tile of a matrix product may need 128 tokens from several GPUs [Zhang et al. 2025a, Section 2.2 Computation and Communication Overlapping, ‘2.2.1 Granularity mismatch betwee…].

COMET solves this by separate groups of threads for transfer and computation in the same kernel [Zhang et al. 2025a, Section 3.2 Adaptive Workload Assignment, ‘3.2.1 Thread block specialization’], and orders the tokens so that tiles are completed early. Its authors report layers with experts that are 1.96 times as fast, and complete programs 1.71 times, on average [Zhang et al. 2025a, Section 1 Introduction]. The measurements were made on one server with eight H800 [Zhang et al. 2025a, Section 5.1 Experimental Setup] and on a second machine with eight smaller GPUs. The paper also mentions a use on more than ten thousand GPUs, for which it gives no separate measurement (Zhang et al. 2025a). Mixture-of-Kittens (§3) belongs to the same class. Lecture 1.3 §5 describes such fused kernels for layers without experts.

**To remember.** A fused kernel can overlap transfer and computation within a single micro-batch. The published measurements are mostly from one server or one rack.

## 5. Communication runtimes

**In short.** A communication runtime takes an order for a transfer, hands it to the hardware, and reports its completion. In the usual design the CPU directs all of this. That works well for few large messages of known size, and poorly for many small ones whose sizes the GPU has just calculated. Newer runtimes let a running kernel start transfers itself. Others leave the start to the CPU, and move the data with copy engines, so that the compute units remain free. No single one is best for all exchanges.

Between the decision to send and the arrival of the bytes, a transfer passes through several units, and each can delay it.

### One transfer, step by step

Assume that a kernel on a GPU has sorted its tokens, and that one block has to go to a GPU in another server. In the usual design of NVIDIA’s library NCCL, network transfers are carried out by threads on the CPU, which receive their orders from kernels on the GPU through a queue [Hamidouche et al. 2025, II-D NCCL Architecture and Network Plugins]. Such a thread is called a proxy thread. The transfer proceeds as follows.

1.  The program on the CPU launches a communication kernel. For this it must know the size of the block.
2.  When the data are ready, the GPU notifies the proxy thread [Zhao et al. 2025a, 5.2. Low Latency Networks, ‘5.2.3. InfiniBand GPUDirect Async (IBGDA)’].
3.  The proxy thread writes a *request* into a queue in memory: the address of the data, their length, and the address at the destination.
4.  It writes to a register of the network card, the doorbell, which tells the card that a new request is waiting.
5.  The card fetches the request, reads the data, and sends them [Baydamirli et al. 2026, Section 2 Background]. It reads directly from the memory of the GPU, so the data do not pass through the memory of the CPU.
6.  The card of the other server writes the data into the memory of the receiving GPU.
7.  The sender’s card reports the completion, and the receiver is notified by a flag that arrives after the data.

For a block of several megabytes, the detour of the orders through the CPU is negligible. It becomes a limit if there are many requests, because one proxy thread has to write all of them. DeepSeek notes that with a large number of small packets this thread easily becomes the bottleneck [Zhao et al. 2025a, 5.2. Low Latency Networks, ‘5.2.3. InfiniBand GPUDirect Async (IBGDA)’].

**To remember.** In the usual design the data go directly from GPU to GPU, but every order passes through the CPU. This limits the number of transfers, and not their size.

### Transfers started by the GPU

The proxy thread can be avoided if a kernel on the GPU writes the request into the queue itself and rings the doorbell. This is called *GPU-initiated networking*. Many threads of the GPU share the work of writing requests [Zhao et al. 2025a, 5.2. Low Latency Networks, ‘5.2.3. InfiniBand GPUDirect Async (IBGDA)’]. The kernel can send a token as soon as it is ready, without ending first. And the size of a transfer can be a number that the same kernel has just calculated, so that the CPU does not need to know it.

In the running example, a GPU sends about 16,000 rows to other servers in one dispatch, and the transfer of the bytes takes 2.35 ms. If each row were a request of its own, 7 million requests would be needed in every second.

> **Calculation.** Requests of one dispatch in the running example: 4,096 tokens × 4 copies = 16,384 rows; 117 MB ÷ 50 GB/s = 2.35 ms; 16,384 ÷ 2.35 ms = 7 million requests per second

Writing one request takes at least 0.7 µs on a GPU, and up to 4.6 µs more in the libraries that were tested [Baydamirli et al. 2026, Section 1 Introduction]. A single thread that needs 0.7 µs for each could write only 1.4 million in a second, a fifth of what the example requires. Many threads in parallel, or several rows in one request, are therefore necessary.

DeepEP and HybridEP use this way of starting transfers. NCCL has offered it since version 2.28, in an interface for kernels that write to other GPUs, wait for signals, and check for completion without the CPU [Hamidouche et al. 2025, I Introduction]. The buffers must be registered in the same way on all members beforehand, which is called symmetric memory.

Where a GPU cannot write to the network card, a thread on the CPU forwards its orders (see the box on queues below).

**To remember.** If a kernel starts transfers itself, no kernel has to end for them, and the CPU need not know their sizes. This suits many small transfers with sizes that were just calculated.

### Copy engines

The second task, moving the data, is assigned to compute units in most of these designs, at least for transfers inside a server or rack. To use the full bandwidth of the links, more of them are needed, and they are then missing for computation [NVIDIA 2025, NCCL 2.28 device API post, Accelerating NCCL performance with copy engine offload]. This was the cause of the slowdown in §4.

A GPU also has copy engines, which only move data. NCCL can use them inside the fast domain [NVIDIA 2025, NCCL 2.28 device API post, Accelerating NCCL performance with copy engine offload] for exchanges that only move data. A research version, Zero-SM NCCL, works across servers as well, without a kernel for the transfer [He et al. 2026d, Abstract]. In a test of its authors with an all-gather inside one server, the median slowdown of the matrix products beside it fell from 33% to 4% [He et al. 2026d, Abstract], in exchange for a higher latency for each operation. The medians count only products slowed by more than 1% [He et al. 2026d, Figure 1]. The newer kernels of NCCL, which use few thread groups, slowed them by 6% [He et al. 2026d, IV-C Overlap Benchmark].

For the exchange between experts, copy engines have three limits.

- They cannot calculate. A combine that adds the results on the way [He et al. 2026d, III-A Overview and Scope] still needs compute units, as DeepEP states for its kernels [deepseek-ai/DeepEP, Notes].
- They suit few large blocks. The authors report that the method loses for small messages, and where the CPU is the bottleneck [He et al. 2026d, I Introduction].
- They have not been tested for this purpose. The authors expect that the all-to-all of experts can be replaced in the same way [He et al. 2026d, IV-D End-to-End Training], and report no measurement.

**To remember.** Copy engines leave the compute units free, and suit large blocks that are only moved. Forwarding single tokens and adding results still need compute units.

### Choosing a runtime

The table orders the approaches by the two questions of the background section.

| Approach                                       | Who starts the transfer   | What moves the data in a server | Suits                                                   |
|:-----------------------------------------------|:--------------------------|:--------------------------------|:--------------------------------------------------------|
| Usual NCCL                                     | CPU                       | compute units                   | large blocks of known size                              |
| NCCL with copy engines, Zero-SM NCCL           | CPU                       | copy engines                    | large blocks beside computation                         |
| DeepEP, HybridEP, NCCL’s interface for kernels | GPU                       | compute units                   | small pieces, and blocks whose sizes only the GPU knows |
| UEP, second mode of NCCL’s interface           | GPU, forwarded by the CPU | compute units                   | the same, on other network cards                        |

Between servers, the network card moves the data in all rows.

Among runtimes with the same principle, the size of the messages decides how much the product matters. When NCCL’s developers changed DeepEP from NVSHMEM to their own interface, the bandwidth of the dispatch with 4,096 tokens remained the same within 1 to 2% [Hamidouche et al. 2025, V-B High-Throughput Kernels]. The authors of the compiler Obaleth compared it with both libraries in an all-to-all. From 64 KiB for each partner, the network card was the limit [Baydamirli et al. 2026, Section 6.2 Comparison with NCCL and NVSHMEM], and the three converged, to within 4% from 1 MiB on. With 256 bytes on 256 H100 GPUs, theirs was 1.25 times as fast as NVSHMEM and 2.3 times as fast as NCCL’s interface [Baydamirli et al. 2026, Section 6.2 Comparison with NCCL and NVSHMEM]. The second value is due in part to the machine [Baydamirli et al. 2026, Section 6.2 Comparison with NCCL and NVSHMEM], on which the CPU forwards the doorbells. On 16 and 32 B200 GPUs, which ring them directly, the two leads were 1.24 to 1.52 and 1.11 to 1.16 [Baydamirli et al. 2026, Section 6.2 Comparison with NCCL and NVSHMEM].

**To remember.** Select first who starts the transfer and what moves the data, by the size and number of the messages. For large messages, the choice of a product with this principle matters little. For small ones, measure it.

Queues, order of writes, and signals

Direct access of a network card to the memory of another computer is called RDMA, remote direct memory access. Sender and card communicate through a queue pair, one queue for sending and one for receiving, and a completion queue, in which the card reports finished requests.

Most transfers are *one-sided*: the sender names an address at the destination, and the receiver takes no part. The receiver therefore has to learn in another way that the data are complete. Usually the sender writes a flag after the data, for which the receiver waits.

The order of writes needs care. If a kernel rings the doorbell before its request is visible in memory, the card may read an old request. The kernel must therefore enforce the order with an instruction that waits until earlier writes are visible to all devices. On one GPU this instruction took 3.7 times as long as the variant for the GPU alone [Baydamirli et al. 2026, Section 2 Background]. Writing one doorbell for several requests reduces this cost.

Not every machine permits a GPU to write to the network card. A compromise is then used: the kernel puts a short order into a queue, and a thread on the CPU forwards it to the card. NCCL offers this as a second mode that exchanges some speed for wider hardware support [Hamidouche et al. 2025, III-C Backend (GDAKI and Proxy) Implementations]. UEP, a library built on this principle, runs on network cards that GPUs cannot address [UEP: Portable Expert-Parallel Communication, Abstract].

An ordinary data transfer to a GPU is guaranteed to be consistent only at the boundaries of kernels [Hamidouche et al. 2025, II-A GPUDirect Technologies]. A kernel that receives data while it is running needs additional guarantees from the runtime.

**To remember.** A transfer started by the GPU needs three writes in the right order: request, doorbell, and after the data a flag for the receiver.

Measured latencies

The developers of NCCL’s interface for kernels measured the time for a small message and its answer between two H100 GPUs [Hamidouche et al. 2025, V-A Point-to-Point Microbenchmarks].

| Way                                           |                                                           Round trip |
|:----------------------------------------------|---------------------------------------------------------------------:|
| NCCL interface, GPU writes to the card        | 16.7 µs [Hamidouche et al. 2025, V-A Point-to-Point Microbenchmarks] |
| NCCL interface, forwarded by the CPU          | 18.0 µs [Hamidouche et al. 2025, V-A Point-to-Point Microbenchmarks] |
| NVSHMEM, IBRC transport                       |                                                              16.0 µs |
| NVSHMEM, transfers started by the GPU (IBGDA) |                                                              24.3 µs |

NVSHMEM is an older library of NVIDIA for the same purpose, and the paper does not describe its two transports further. The table shows that a detour through the CPU added little latency in this test, and that a start by the GPU did not guarantee a low one. A single message does not show the main advantage of the GPU, the large number of requests that many threads can write at the same time.

**To remember.** For a single small message, a start by the GPU was no sure advantage in this test: 1.3 µs faster than the way through the CPU in NCCL’s interface, and the slowest of all in NVSHMEM. Its advantage is expected where many requests are written at the same time.

#### Further runtimes (research level)

Two research systems change the division of tasks more deeply. MSCCL++ offers kernels three kinds of channels: one for copy engines and network cards, one for direct writes into the memory of another GPU, and one for switches [Hwang et al. 2025a, 4. MSCCL++ Primitive Abstractions]. A program can thus select the unit that moves the data for each link. For copy engines inside a server, the CPU still has to start the transfer [Hwang et al. 2025a, 4. MSCCL++ Primitive Abstractions]. The evaluation contains all-reduce and all-gather in inference, and no exchange between experts.

Obaleth is a compiler that treats a transfer as part of the program of a kernel [Baydamirli et al. 2026, Abstract], so that both can be optimised together. The advantage in its tests is in the small messages. In an all-to-all, it and the two libraries, which all write their requests on the GPU, were within 4% of each other from 1 MiB on [Baydamirli et al. 2026, Section 6.2 Comparison with NCCL and NVSHMEM].

DeepSeek requested another solution from the manufacturers of hardware. The tasks that its 20 compute units perform, from forwarding to the addition in the combine, should be taken over by a separate processor [DeepSeek-AI et al. 2024b, Section 3.5 Suggestions on Hardware Design, ‘3.5.1 Communication Hardware’].

**To remember.** A library, a compiler, and a separate processor are three proposals for the same problem: transfers should not displace computation, and should not require the CPU.

## 6. Sizes that the CPU does not know

**In short.** If the CPU needs the number of tokens in order to start a transfer, it has to wait for the GPU in every layer, and the GPU then waits for the next kernels. The stop can be avoided if the number remains on the GPU and buffers are allocated for an assumed maximum. A program then needs an answer for the case that more tokens arrive: a larger buffer, an equal load, dropped tokens, or a further round. With fixed sizes, the launches of a whole layer can also be recorded. One pretraining run shows how such measures were introduced in practice.

Lecture 1.3 §2 explained that the CPU launches kernels in advance, while the GPU still executes earlier ones, and that this lead is lost whenever the CPU needs a result. A model without experts can avoid such points almost entirely. With experts, the layer itself seems to contain one.

### A stop in every layer

The numbers of the third step in §1 are the cause. In the usual design, the members exchange the counts on the GPU, and then the counts are copied to the memory of the CPU, which waits for them and uses them to launch the exchange [Tao et al. 2026, Section 8.4 Device-to-Host Synchronization Drains the Queue]. The CPU can prepare nothing beyond this point. When the counts have arrived, the GPU has completed all its work and is idle until the next kernels have been launched. A layer has further points of the same kind. The grouped matrix product, for example, requires the number of tokens for each expert on the CPU [Yan et al. 2026a, 4.3. Breaking the Compute Efficiency Wall, ‘Device-Initiated GPU Kernels’] in its older form.

In addition, layers with experts consist of many small kernels besides the matrix products [Yan et al. 2026a, 4.3. Breaking the Compute Efficiency Wall, ‘4.3.6. CUDA Graphs: Eliminating Host Overhead’], for the router, the sorting, and the exchange, and each has to be launched. In racks with fast links, where the bytes cost little, Megatron-Core reports that, once the experts compute in 8 bits, the CPU often becomes the main bottleneck [Yan et al. 2026a, 9.1. A Systematic Optimization Workflow, ‘Computation Bottleneck (Compute Efficiency Wall…].

As the authors of Olmo-core write, the router itself does not require a synchronisation; the need for one comes from an interface in which the CPU has to read a result of the GPU [Tao et al. 2026, Section 8.4 Device-to-Host Synchronization Drains the Queue]. The counts are needed by the GPU, and they are already there. If transfers are started by a kernel (§5), and the matrix product reads the sizes from the memory of the GPU, the CPU can launch everything in advance.

The start by the GPU alone is not sufficient. For DeepEP, which starts transfers from kernels, the documentation describes a mode in which the CPU waits for the sizes as common in training [deepseek-ai/DeepEP, Example use in model training and inference]. Without this wait, the CPU must decide beforehand how much memory the received tokens may occupy.

**To remember.** The CPU waits because the interface asks it for sizes, and not because the router requires it. If the counts remain on the GPU, the launches can be made in advance.

### Four answers to a full buffer

A program that does not wait for the counts allocates each buffer for an assumed maximum. More tokens than that must either be made impossible or be dealt with. Four answers are in use.

| Answer                                                                                                                                                               | What it costs                                                                                                 | Example                                   |
|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------|:------------------------------------------|
| Buffer for the worst case or an estimated bound                                                                                                                      | memory, up to 32 times the average in the running example                                                     | Megatron-Core                             |
| Make the load exactly equal [Team et al. 2026b, Section 5.2 Infra for 3T-class Pre-Training, ‘Sync-free execution with static shapes’], so that the average suffices | copies of experts in every pass, and memory for as many spare experts as an accelerator holds of its own (§2) | MoonEP, for Kimi K3 (Team et al. 2026b)   |
| Drop the excess tokens                                                                                                                                               | possibly quality                                                                                              | Marin, with a buffer for each accelerator |
| Process them in further rounds                                                                                                                                       | time, only when it happens                                                                                    | Microsoft’s MAI-Base-2                    |

The memory of the first answer can be limited. Megatron-Core allocates the buffers by an estimated upper bound, and thus avoids all stops [Yan et al. 2026a, 4.3. Breaking the Compute Efficiency Wall, ‘Device-Initiated GPU Kernels’].

The fourth answer keeps the memory constant, however uneven the load is [Frontier Pre-training at Microsoft AI, ¶38]. If an expert receives more tokens than it can hold, the group processes the rest in additional rounds [Frontier Pre-training at Microsoft AI, ¶38]. All members have to take part in every round, because an exchange requires all of them.

**To remember.** Without waiting for the counts, the memory must be allocated by an assumption. Decide in advance how an overflow is avoided or handled: with more memory, an equal load, drops, or further rounds.

### Recorded steps

If the CPU launches the same kernels in every step, the sequence can be recorded once and then launched as a whole. NVIDIA calls such a recording a *CUDA graph* (see Lecture 1.3 §2). It reduces the work of the CPU, but all sizes must be fixed [Yan et al. 2026a, 4.3. Breaking the Compute Efficiency Wall, ‘4.3.6. CUDA Graphs: Eliminating Host Overhead’], which the router seems to prevent.

Two solutions are in use. The first records only the parts whose sizes are fixed, such as attention and the router, and leaves the dispatch, the experts, and the combine [Yan et al. 2026a, 4.3. Breaking the Compute Efficiency Wall, ‘Full CUDA Graphs vs Layer-wise CUDA Graphs’] outside. In a training of DeepSeek-V3 on GB200 this made the step 10% faster, for about 7 GB of additional memory [Yan et al. 2026a, 4.3. Breaking the Compute Efficiency Wall, ‘Memory Optimizations for CUDA Graphs’]. The second fixes the sizes of all buffers as described above, and lets the kernels read the actual counts from the memory of the GPU. The whole step can then be recorded (box below).

**To remember.** A recording reduces the launches to one, and requires fixed sizes and addresses. Record the fixed parts of a layer first.

### One run from beginning to end

The Marin run, whose drops §2 described, is the most detailed account of these measures that we found for one pretraining run (Marin 2026, Upgrading the Engine). The groups of 64 GPUs were each inside one rack with fast links, so bytes were not the main cost.

Before the launch, the team tested an exchange with pieces of variable size, which permits one buffer for each accelerator. The communication was directed by the CPU, and the model reached 15% of the peak rate [Marin 2026, Upgrading the Engine, Making it run]. The run therefore started with the fixed buffers of §2, at 21.5% [Marin 2026, Upgrading the Engine, Where we started].

During the run, the team returned to pieces of variable size. Developers at NVIDIA had contributed a version that is started by the GPU. It takes the sizes from the memory of the GPU and does not wait for the CPU [Marin 2026, Upgrading the Engine, How it works]. With it, and after two repairs in the software that removed obstacles to scaling, tests reached 20 to 21% [Marin 2026, Upgrading the Engine, Making it run]. The account does not separate the two contributions.

Three further changes concerned only the transfer. For example, the copying was limited to 32 of 152 compute units [Marin 2026, Upgrading the Engine, Making it fast], so that it could run beside matrix products. In a test on one rack, the new program then reached 22.9%, against 22.7% for the one in use [Marin 2026, Upgrading the Engine, Making it fast] and dropped far fewer tokens. It then replaced the old one. Later changes, mainly to other kernels, raised the run to 29.4% [Marin 2026, Upgrading the Engine, Making it fast].

**To remember.** Several changes together made one buffer for each accelerator usable in this run, with far fewer drops at about the same speed. The rise from 15% to 20 to 21% of the peak in the tests cannot be credited to the start by the GPU alone.

Memory of recorded steps

A recording stores the addresses of its buffers. If each micro-batch needs buffers of its own, each layer has to be recorded once for every micro-batch, and separately for the forward and the backward pass. This gives the number of layers times the number of micro-batches times two [Yan et al. 2026a, 4.3. Breaking the Compute Efficiency Wall, ‘Memory Optimizations for CUDA Graphs’] recordings. With 8 layers on a GPU and 4 micro-batches, there are 64. Megatron-Core reduces the memory by letting the recordings share their buffers. Fixed addresses are difficult in a pipeline, where several micro-batches are present at once. Olmo-core does without recordings for this reason [Tao et al. 2026, Section 8.5 How to Become Synchronization-Free, ‘Reducing remaining submission overhead’].

**To remember.** The number of recordings grows with the layers and the micro-batches. Their buffers have to be shared, or the memory exceeds the gain.

A step that is recorded completely

For the MLPerf benchmark, version 6.0, NVIDIA recorded the whole step of models with experts that drop no tokens, for the first time [NVIDIA 2026, MLPerf Training v6.0 post, 1. Full-iteration CUDA graphs for token-dropless MoEs]. For this, the kernels for the experts were changed so that they read their sizes from values on the GPU [NVIDIA 2026, MLPerf Training v6.0 post, 1. Full-iteration CUDA graphs for token-dropless MoEs]. Buffers have a fixed size.

The company reports a gain of more than 8% for DeepSeek-V3 and 93% for GPT-OSS [NVIDIA 2026, MLPerf Training v6.0 post, 2. CuTe DSL and kernel fusions], both together with fused kernels. The large difference is plausible if the smaller model was limited by the CPU, but the text does not separate the two measures.

**To remember.** A complete recording is possible if every kernel reads the sizes on the GPU. The gain depends on how far the CPU was the limit before.

## 7. Choosing and diagnosing

**In short.** Decide in the order in which the decisions depend on each other: placement, copies, load, overlap, and the start of the transfers. For a slow layer with experts, first find out what the accelerator is waiting for. The network, the busiest member, and the CPU leave different traces, and each has another remedy.

Each of the following decisions depends on those before it.

1.  **Placement.** Does the group of experts fit into one fast domain? If it does, the bytes are cheap, and steps 2 and 4 are less important (§1).
2.  **Copies.** If it does not, send each token once to a server, and check whether the router may be limited to a few servers (§1, §3).
3.  **Load.** Measure the ratio of the busiest accelerator to the average for each layer. Count the places for each accelerator, and copy popular experts if the links are fast enough (§2).
4.  **Overlap.** If the exposed exchange still takes longer than the slowdown that overlap would cause, provide independent work (§4).
5.  **Start of the transfers.** Keep the counts on the GPU, choose the answer to a full buffer, and record the parts with fixed sizes (§5, §6).

The following table, our own summary, assigns probable causes to what the trace of a slow step shows.

| Observation                                                          | Probable cause                                   | First test                                                   |
|:---------------------------------------------------------------------|:-------------------------------------------------|:-------------------------------------------------------------|
| All members wait during the exchange, and the network cards are busy | too many bytes                                   | count the copies of a token, and send one for each server    |
| One member arrives late, and it is another one in each layer or step | uneven loads                                     | record the received tokens for each member                   |
| It is always the same member, also in layers without experts         | a slow accelerator or link (see Lecture 1.4 §4)  | exchange the machine, or measure the link                    |
| The GPU is idle between short kernels, and the network is not busy   | the CPU waits for counts, or launches too slowly | look for copies to the CPU in the trace (see Lecture 1.3 §7) |
| Matrix products are slower beside the exchange than alone            | shared compute units and memory                  | run the exchange exposed, and compare the sum                |
| The loss is worse than in a small test, and the speed is good        | dropped tokens                                   | record the drops for each layer                              |

If all members wait without an error message, compare the counts that the sender and the receiver used (see Lecture 1.5 §6).

**To remember.** Placement comes first, because it determines whether bytes matter. For a slow layer, separate three kinds of waiting: for the network, for the busiest member, and for the CPU.

## 8. Summary

**In short.** The router decides during the step what is exchanged between the experts. The cost has three parts: the bytes on the network, the wait for the busiest member, and the wait of the CPU for the sizes. Each part has its own remedy.

In expert parallelism, tokens travel to the accelerators that store their experts, and the results travel back. The traffic depends on the width of the model and on the number of copies, and not on the size of the experts. With small experts, the exchange between servers can therefore take as long as their computation, as in our estimate for DeepSeek-V3. A group inside one fast domain avoids this. Otherwise each token is sent once to a server and distributed there.

The router loads the accelerators unequally. A fixed limit drops tokens, and no limit makes all members wait for the busiest one. Counting the places for each accelerator reduces the drops, and copies of popular experts reduce the wait.

What remains of the exchange can be hidden behind the computation of another micro-batch. This succeeds if the exchange is long enough to justify the slowdown, and the experts are large enough to cover it.

The usual communication runtime starts transfers from the CPU, which must know the sizes. If kernels start the transfers and all sizes are read on the GPU, the stop in every layer disappears.

**Numbers worth remembering.** In DeepSeek-V3 a token causes 86 kB of traffic in the forward pass of each layer with experts, if it is sent to four other servers. At 50 GB/s for each GPU, the exchange then takes about as long as the experts at half the 16-bit peak rate. In several measurements, overlap slowed the computation by 10 to 27%. Writing one request takes a GPU thread at least 0.7 µs.

**To remember.** For any exchange between experts, ask how many bytes cross the network, who is the busiest member, and whether the CPU has to know the sizes.

## 9. Open questions

**In short.** The effect of drops on large models, the comparison of the systems under equal conditions, and the use of copy engines for experts (§5) are not settled.

- **The effect of drops.** The comparisons that state numbers used small models or short runs (see Lecture 3.3 §1). The Marin run reports fewer drops together with better learning, but not how much quality a certain share of drops costs.
- **A comparison under equal conditions.** The specialised kernels, the runtimes, and the systems that copy experts were each measured by their authors, with different models and machines. The one independent attempt described here found no substantial gain where the authors had reported a large one.

**To remember.** The mechanisms are understood. Their ranking for a given model and machine still has to be measured.

## 10. Check yourself

**In short.** Eight questions apply the main ideas to other cases.

**Explain**

1.  The inner width of all experts is halved, and each token uses the same number of experts. What happens to the computation, to the traffic, and to their ratio? Why?
2.  Why does a usual exchange between experts force the CPU to wait, whereas the exchange of gradients does not?

**Estimate**

3.  A model has the same width as the running example, 7,168, but experts with an inner width of 1,024. Each token uses 16 of them and one shared expert. A GPU processes 4,096 tokens. How long do the experts compute in the forward pass at 495 TFLOP/s? How long does the exchange take with one copy for each expert in eight servers, and how long with at most four copies?
4.  In another machine, forward and backward pass of a layer take 20 ms for the experts and 3 ms for the exchange. Compute units are reserved for the exchange throughout, so that overlap slows the whole computation by 20%. Is it worthwhile?
5.  In the small example of §1, the router sends the fourth token of C to experts 3 and 5 in place of 4 and 5. Which entries of the table change, and does the load of the busiest accelerator change?

**Diagnose**

6.  A layer with experts takes 1.5 times as long as calculated. The trace shows that a different GPU finishes last in each layer, while all others wait. What do you measure, and what are two remedies?
7.  After a move from separate servers to a rack with fast links, the exchange has become much shorter, but the step is only slightly faster. The GPUs show short gaps between small kernels. What is the probable cause, and what do you change?

**Decide**

8.  A team can either count the places for each accelerator or raise the capacity factor for each expert from 1 to 1.25. Memory is scarce. What do you recommend, and what do you record during the run?

Answers

1.  The computation is halved, because it is proportional to the inner width. The traffic remains the same, because a copy of a token always has the width of the model. The exchange is therefore twice as long relative to the computation (§1).
2.  The gradients have the same size in every step, so their exchange can be launched in advance. The sizes between experts are results of the router on the GPU, and the usual interface requires them on the CPU (§6).
3.  The operations of a token are 6 × 7,168 × 1,024 × 17 = 749 million, and of 4,096 tokens 3.07 × 10¹². This takes 6.2 ms. With one copy for each expert, 16 × 7/8 = 14 copies leave the server, with 3 × 7,168 bytes each there and back: 1.23 GB, or 24.7 ms at 50 GB/s. With at most four copies it is 7.0 ms, as in the running example. The more experts a token uses, the more is saved by sending each token once to a server.
4.  No. One after the other the layer takes 23 ms, and with overlap 1.2 × 20 = 24 ms. The exchange is shorter than the 4 ms by which the computation is prolonged. If the computation were slowed only during the exchange, 2.5 of its 20 ms would be done in these 3 ms, and the layer would take 3 + 17.5 = 20.5 ms. Overlap would then be worthwhile (§4).
5.  None. Experts 3 and 4 are both on B, so C still sends one copy to B and keeps one. C remains the busiest with 12 rows. Only the load of the experts changes, from 4 to 5 tokens for expert 3 and from 3 to 2 for expert 4.
6.  Record the number of received tokens for each GPU and layer, and compare the largest with the average. If the ratio is about 1.5, the uneven load explains the time. Remedies are copies of popular experts, and a better balance by the router (see Lecture 3.3). A limit for each accelerator also reduces the wait, at the price of drops.
7.  The bytes are no longer the limit, and the CPU probably is. Look for copies of counts to the CPU in every layer. Keep the counts on the GPU, start the transfers from kernels, and record the parts with fixed sizes.
8.  Count the places for each accelerator. This requires no additional memory, whereas the higher factor requires a quarter more, and with equal places it never drops more tokens. Record the drops for each layer, because the average hides single layers, and repeat the check when the data or the length of the sequences change.

## 11. Limits of the evidence

**In short.** The bytes of an exchange follow from the design of the layer. The times are our own estimates, and the reported gains come almost always from the developers of the system. Some of them were measured with artificially equal loads.

- **Calculated times.** All times for DeepSeek-V3 are our calculations. They assume 4,096 tokens for each GPU, half the 16-bit peak rate, the full 50 GB/s, and equal loads. DeepSeek itself calculates with 40 GB/s that can be used [Zhao et al. 2025a, 4.3. Model Co-Design: Node-Limited Routing], which would make the exchange a quarter longer.
- **Equal loads in tests.** The throughput that Megatron-Core reports was measured with a router that is forced to distribute the tokens equally [Yan et al. 2026a, 8.2. Key Performance Results]. The uneven loads of §2 are then absent.
- **Interested authors.** Almost all comparisons of kernels and runtimes were published by the authors of one of them.

Where no source is given, the description of the steps of an exchange and of a transfer, the order of decisions, and the table of causes are general knowledge or our own summary.

**To remember.** Transfer the counting of copies and bytes to other models without change. Measure times, loads, and gains again.

Table of evidence

The main measured results are listed with their setting and source. “Developers” means that the authors measured their own system.

| Result                                                                                                                                                                 | Setting                                              | Kind of evidence                                                                         |
|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------|:-----------------------------------------------------------------------------------------|
| Exchange 20 to 60% of the training time before optimisation                                                                                                            | several models and machines                          | developers (Yan et al. 2026a)                                                            |
| Dispatch halved by HybridEP, which sends one copy to each server                                                                                                       | 64 H100, exchange alone                              | developers (Yan et al. 2026a)                                                            |
| 93% of the exchange hidden                                                                                                                                             | DeepSeek-V3, H100 servers                            | developers (Yan et al. 2026a)                                                            |
| 73 and 26% hidden                                                                                                                                                      | two versions of Qwen3-Next, 8,192 and 5,120 GPUs     | developers, in production (Tessera: A Holistic Pipeline Parallelism Framework for Trill) |
| Overlap: 1% more throughput                                                                                                                                            | small model, four B300 GPUs                          | developers (Tao et al. 2026)                                                             |
| Drops from 2.7% to 0.022% with a common buffer                                                                                                                         | 535 billion parameters, one GB200 rack               | operator’s report (Marin 2026, Upgrading the Engine)                                     |
| Over 92% of the throughput with equal loads                                                                                                                            | production training, racks                           | developers (Wei et al. 2026)                                                             |
| Layers 1.20 times faster with copies of experts                                                                                                                        | recorded routing of DeepSeek-V4-Flash                | developers (Prime Intellect 2026, load balancing in Mega MoE)                            |
| Slowdown beside a transfer from 33 to 4% with copy engines                                                                                                             | matrix products beside an all-gather                 | developers (He et al. 2026d)                                                             |
| Throughput 41% higher with a fused kernel                                                                                                                              | 512 GPUs in racks                                    | developers (Sul et al. 2026)                                                             |
| Throughput 12 to 24% higher than NCCL [UEP: Portable Expert-Parallel Communication, Section 5.2.2 Training onH200/EFAwithMegatron-LM] with orders forwarded by the CPU | 32 H200 GPUs, network of AWS, against the usual NCCL | developers (UEP: Portable Expert-Parallel Communication)                                 |

**To remember.** No result compares two of these systems by an independent group on the same model and machine, apart from the short report of the Marin team.

## Further reading

- DeepSeek-AI, *DeepSeek-V3 Technical Report* (2024): §3 describes the kernels, the limit on the number of servers, and the overlap of two micro-batches (DeepSeek-AI et al. 2024b).
- Yan et al., *Megatron-Core MoE* (2026): the most complete description of one program, with the exchange, the copies of experts, the stops by the CPU, and recorded steps (Yan et al. 2026a).
- Tao et al., *Olmo-core* (2026): careful measurements with their limits stated, especially on overlap and on the waiting of the CPU (Tao et al. 2026).
- Marin project and Open Athena, *Upgrading the engine in flight* (2026): the account of one pretraining run that §2 and §6 follow (Marin 2026, Upgrading the Engine).

## References

- Baydamirli et al. 2026. Obaleth: Build Your Own GPU Communication Stack. https://arxiv.org/abs/2611.18145
- DeepSeek-AI et al. 2024b. DeepSeek-V3 Technical Report. https://arxiv.org/abs/2412.19437
- deepseek-ai/DeepEP. deepseek-ai/DeepEP. https://github.com/deepseek-ai/DeepEP
- Frontier Pre-training at Microsoft AI. Frontier Pre-training at Microsoft AI. https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/
- Gale et al. 2022. MegaBlocks: Efficient Sparse Training with Mixture-of-Experts. https://arxiv.org/abs/2211.15841
- Gangidi et al. 2024. RDMA over Ethernet for Distributed AI Training at Meta Scale. https://cs.stanford.edu/~keithw/sigcomm2024/sigcomm24-final246-acmpaginated.pdf
- Hamidouche et al. 2025. GPU-Initiated Networking for NCCL. https://arxiv.org/abs/2511.15076
- He et al. 2026d. Zero-SM NCCL: A Systematic Guide to Designing and Deploying SM-Free GPU Communication. https://arxiv.org/abs/2611.18075
- How to Scale Your Model, Ch. 12. How to Scale Your Model: How to Think About GPUs. https://jax-ml.github.io/scaling-book/gpus
- Hwang et al. 2022. Tutel: Adaptive Mixture-of-Experts at Scale. https://arxiv.org/abs/2206.03382
- Hwang et al. 2025a. MSCCL++: Rethinking GPU Communication Abstractions for AI Inference. https://arxiv.org/abs/2504.09014
- Marin 2026, Upgrading the Engine. Upgrading the Engine in Flight: Improving Expert Parallelism during Marin 535B-A23B Pre-Training. https://openathena.ai/blog/upgrading-the-engine-in-flight/
- MiniMax 2026, Forge V2.0. Forge V2.0: Cluster-Scale Agentic RL Systems and Algorithms Behind MiniMax M4. https://www.minimax.io/blog/forge-v2
- NVIDIA 2025, NCCL 2.28 device API post. Fusing Communication and Compute with New Device API and Copy Engine Collectives in NVIDIA NCCL 2.28. https://developer.nvidia.com/blog/fusing-communication-and-compute-with-new-device-api-and-copy-engine-collectives-in-nvidia-nccl-2-28/
- NVIDIA 2026, MLPerf Training v6.0 post. NVIDIA Blackwell Tops MLPerf Training 6.0 with Industry-Leading Scale and Performance. https://developer.nvidia.com/blog/nvidia-blackwell-tops-mlperf-training-6-0-with-industry-leading-scale-and-performance/
- Prime Intellect 2026, load balancing in Mega MoE. Fusing Distributed Load Balancing Inside Mega MoE Kernel. https://www.primeintellect.ai/blog/fused-load-balancing-mega-moe
- SemiAnalysis 2026, InferenceX GB200 NVL72 vs B200. GB200 NVL72 vs B200 on DeepSeek R1 670B: Up to 4.4x Throughput per GPU at 125 tok/s/user. https://inferencex.semianalysis.com/blog/gb200-nvl72-vs-b200-disagg-deepseek-r1-fp4-dynamo-trt
- Sul et al. 2026. Mixture-of-Kittens: MoE Megakernel for NVL72s. https://arxiv.org/abs/2609.36070
- Tao et al. 2026. Supercharging Olmo-core for Efficient and Scalable MoE Training. https://arxiv.org/abs/2611.18956
- Team et al. 2026b. Kimi K3: Open Frontier Intelligence. https://arxiv.org/abs/2607.24653
- Tessera: A Holistic Pipeline Parallelism Framework for Trill. Tessera: A Holistic Pipeline Parallelism Framework for Trillion-Parameter Heterogeneous MoE Training (Operational Systems). https://www.usenix.org/system/files/osdi26-hu-weifang.pdf
- UEP: Portable Expert-Parallel Communication. UEP: Portable Expert-Parallel Communication. https://www.usenix.org/system/files/osdi26-mao-ziming-uep.pdf
- Wei et al. 2026. UltraEP: Unleash MoE Training and Inference on Rack-Scale Nodes with Near-Optimal Load Balancing. https://arxiv.org/abs/2606.04101
- Yan et al. 2026a. Scalable Training of Mixture-of-Experts Models with Megatron Core. https://arxiv.org/abs/2603.07685
- Yang et al. 2025c. HybridEP: Scaling Expert Parallelism to Cross-Datacenter Scenario via Hybrid Expert/Data Transmission. https://arxiv.org/abs/2510.19470
- Yuan et al. 2025b. X-MoE: Enabling Scalable Training for Emerging Mixture-of-Experts Architectures on HPC Platforms. https://arxiv.org/abs/2508.13337
- Zhang et al. 2025a. Comet: Fine-grained Computation-communication Overlapping for Mixture-of-Experts. https://arxiv.org/abs/2502.19811
- Zhao et al. 2025a. Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures. https://arxiv.org/abs/2505.09343
