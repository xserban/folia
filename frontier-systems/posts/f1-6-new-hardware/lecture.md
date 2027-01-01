# Moving to new hardware

Source: https://xserban.github.io/folia/frontier-systems/posts/f1-6-new-hardware/ · Version 0.16 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [MLPerf Training v6.1: Bigger Clusters, Broader Hardware, The complexity of Large Scale Training], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how a model is ported to a new kind of chip, how a team demonstrates that the results are still correct and the speed is sufficient, and how it decides whether the port justifies its cost. This is an optional lecture. It builds on Lectures 1.1 (estimates), 1.2 (the machine), and 1.5 (testing), and uses parts of 1.3 (software) and 1.4 (delivered performance).*

## Introduction

A model that runs well on one kind of chip cannot simply be started on another. Its weights and its data remain the same, but the software between the model and the chip changes, and so does the network. This lecture explains how such a transfer, called a *port*, is planned, validated, and evaluated.

There are three common reasons for a port. The new chip may perform the same work at a lower cost. The present chip may not be available in the required number. An organisation may also want to avoid dependence on a single supplier. Each reason holds only if the new chip delivers results of equal quality at a sufficient speed.

**Examples.** Two published measurements serve as separate examples, both with Llama 3.1 8B, a model with 8 billion parameters. §3 and §4 use a comparison of its outputs on two chips, and §5 uses a benchmark of training times on other chips. Their results cannot be combined, because the chips and the tasks differ.

A complete port is described in §6: the company Zyphra transferred its training program to AMD GPUs.

**Outline.** §1 gives the order of the work and the questions to answer before it starts. §2 describes which parts of the software have to be changed. §3 distinguishes faults from harmless rounding, and §4 calculates how much testing is required to demonstrate equal quality. §5 measures the speed, on one server and on many. §6 shows how to decide whether the port pays. Many of the figures were published by companies that sell or use the chips, and §10 assesses how reliable they are.

**To remember.** Validate the quality of the results as carefully as the speed. A cheaper chip justifies a port only if both are sufficient.

## Background: platforms, quality, and speed

**In short.** A platform is a chip together with its compiler, libraries, and network. The transfer of a program from one platform to another is called a port. A port has two aims, which should be specified as numbers before anything is measured: the largest acceptable loss of quality, and the required speed.

This section defines the term platform and introduces two numbers that determine when a port has succeeded.

### Platforms and ports

Several levels of software lie between a model written in Python and the arithmetic on the chip: a compiler, libraries of kernels (the programs that run on the chip), a library for communication between chips, and a driver, the program through which the CPU controls the chip (see Lecture 1.3 §1). A *platform* is a chip together with all of these and the network that connects it to others.

NVIDIA’s platform is built around CUDA, and AMD’s is called ROCm. Google’s TPUs are programmed through a compiler named XLA, and Amazon’s Trainium chips through software named Neuron.

**A small example.** A program multiplies two matrices. In PyTorch this is one line, which is identical on every platform. On the old chip it calls a kernel written for that chip, and on the new chip a different one. The two kernels partition the matrices into different tiles and accumulate the products in a different order.

The transfer of a program to another platform is called a *port*. The platform whose results are trusted is the *reference*, which is usually the old one.

**To remember.** Regard the compiler, the libraries, and the network as part of the new chip, because each of them can cause a difference after a port.

### Equally good results and sufficient speed

The first aim of a port is results of equal quality. Two correct platforms produce slightly different numbers (§3), so a requirement of identical numbers would reject every new chip. The aim therefore requires a *margin*: the largest loss of quality that the team would accept, for example an accuracy lower by half a percentage point on a chosen benchmark. This lecture calls a percentage point simply a point.

The second aim is sufficient speed. The new chip does not have to be as fast as the old one. If it costs half as much, the same work costs the same at half the speed, and less at any higher speed. The required speed therefore follows from the price. It has to be reached on as many accelerators as the production job will use.

Both numbers should be specified before the first measurement. When a report claims parity, determine which of the two aims it refers to, and within which margin.

**To remember.** Specify two numbers before measuring: the largest acceptable loss of quality, and the required speed.

How to read an MLPerf result

An MLPerf result measures a complete system under common rules, but two entries may still differ in software and number format. MLPerf is a family of public benchmarks for machine learning, run by the industry consortium MLCommons. Companies measure their own systems under these rules and submit the results in *rounds*. This lecture uses the benchmark for training. It measures the time to train a model to a fixed quality on fixed data [MLPerf Training v6.1: Bigger Clusters, Broader Hardware, The complexity of Large Scale Training].

In the closed division the model is held fixed. We have the wording of the rule only for the related benchmark on inference: entries use “a model that is mathematically equivalent to the reference” [Where the Industry Is Investing: A Look at MLPerf Inference, ¶7].

Two entries may still differ considerably: in the software, in the way the model is distributed over the chips, and in the batch size up to a limit set for each benchmark [MLPerf Training v6.1: Bigger Clusters, Broader Hardware, What limits scaling?]. The number format may differ too. In the round of November 2026, 116 of 250 results used a 4-bit format as the lowest precision in linear layers, 113 used FP8, and the rest a 6-bit format or BF16 [MLPerf Training v6.1: Bigger Clusters, Broader Hardware, Numerical precision].

**To remember.** Before comparing two entries, check their software and number formats. Only the model and the target quality are the same.

## 1. The work as a whole

**In short.** The work proceeds from cheap tests to expensive ones, in seven steps: a feasibility check, individual kernels, one complete training step or answer, several accelerators, one server, small training runs with the speed at scale, and a small share of production. Each failure is explained before the next step begins. Five questions can rule out a chip on paper, before any code is written.

If the largest job is started first and produces poor results or runs slowly, the cause may lie in any kernel, any library, the network, or the plan itself. An order that adds one source of error at a time makes each failure easier to diagnose.

### From the first look to production

A port can be divided into seven steps. The division is our own proposal. Steps 2 to 4 use the tests of Lecture 1.5 §3 and §4, here to compare two chips instead of two programs, whereas the feasibility check and the evaluation of speed and quality are new. The steps follow one another in time, and some are repeated after later changes (§7).

1.  **Feasibility check.** The team determines on paper whether the new chip can perform the job at all, and at what price.
2.  **Individual kernels.** Each important kernel receives the same input on both platforms, or its result is compared with the same computation in higher precision.
3.  **One complete training step or answer.** The whole model runs once from the same weights and the same input. This detects faults between the kernels, such as weights that were loaded incorrectly.
4.  **Several accelerators.** The same step is distributed over a few chips, at first inside one server, so that communication is tested as well.
5.  **One server.** The team measures the speed of the production workload on a full server, and evaluates the quality of many answers on both platforms.
6.  **Small training runs, and speed at scale.** These prepare a large job. Small models are trained several times on each platform, and the step time is measured on an increasing number of servers.
7.  **A small share of production.** A small part of the production requests, or a production training job, runs on the new platform, and the results are compared continuously with those of the old one.

Figure 1 shows why the order matters. A kernel that loses some values clearly fails its own test. In production the same fault may appear only as degraded answers, with no indication of the kernel.

**Figure 1.** A fault is easiest to diagnose at the first step that can detect it. The seven steps of a port proceed from cheap to expensive. Later steps reveal only the effect of a fault, as degraded results or a slow job. *Try:* choose “Fault at one batch size”, and see how it can pass most steps and still reach users. The other faults are explained in §2 to §5. *Simplified:* each fault occurs alone, and each step tests only what is written under its name. “Wrong sum across accelerators” is our own example, for which we have no source.

**To remember.** Proceed from cheap tests to expensive ones, and explain each failure before the next step.

### Questions before the work begins

A chip can sometimes be ruled out with a data sheet, a price, and a list of the kernels and libraries that the model requires. We propose five questions.

1.  **Does the model fit?** Add up the weights and what is stored with them: the optimiser state in training, or the KV cache in inference (see Lecture 1.1 §3). The weights of a model with 70 billion parameters alone occupy 140 GB in a 16-bit format. [Calculation: Weights of a model with 70 billion parameters: 70 billion × 2 bytes = 140 GB in a 16-bit format] They fit on one chip with 192 GB of memory, but not on one with 80 GB.
2.  **Is the software available?** List the kernels and libraries that the model uses today, and identify the equivalent of each on the new platform. A missing kernel has to be written.
3.  **What is the highest possible speed?** Compare the peak rate and the memory bandwidth of the chip with what the model requires (see Lecture 1.1 §2). This gives an upper bound on the speed.
4.  **What speed is required?** The price determines the answer (§6). A chip that costs half as much must perform more than half of the work. If the upper bound lies below the required speed, no software can compensate for it.
5.  **How fast is the network?** Ask for measured times of the collectives that the job uses, between servers and not only inside one. For a large job the network can determine the speed (§5).

**To remember.** Check memory, missing software, and the price first. They can rule out a chip before any code is written.

## 2. Changing the programs

**In short.** The model’s own code changes least. Most of the work concerns the programs that were written for one chip. Tools can translate the names of functions, but not the implicit assumptions of the old code, for example how many threads execute together. Even a new generation from the same vendor can change the numerical results, the formats, and the best kernels.

If the chip passes the feasibility check, the software is adapted to it. Some components can be transferred without modification, and others have to be rewritten. A third kind is the hardest to notice: it appears to transfer without modification, but then behaves differently.

### What changes at each level

The software between a model and a chip has several levels (see Lecture 1.3 §1), and the lower a level lies, the more it depends on the chip. The table shows this for a port away from NVIDIA GPUs, because this is the direction described by the guides we found.

| Level                    | What usually carries over    | What has to be checked or rewritten                                                |
|:-------------------------|:-----------------------------|:-----------------------------------------------------------------------------------|
| Model, in PyTorch or JAX | almost all of the code       | calls that only one platform supports                                              |
| Compiler                 | the list of operators        | assumptions about the chip, such as the size of its memory                         |
| Kernels                  | the algorithm                | everything that depends on threads, memory, and number format                      |
| Communication            | the names of the collectives | the algorithm behind each name, which may assume a certain topology of the network |

A translated kernel that produces correct results can still be too slow, because it was designed for the memory and the threads of another chip.

**To remember.** Allocate most of the effort to the kernels and the communication, because they were written for one chip. The model’s own code changes least.

### Implicit assumptions about the old chip

Translation tools replace the function names of one vendor by those of another. AMD’s guide recommends that developers port a program incrementally and test each part [Porting CUDA code to HIP, General tips]. A program also relies on assumptions that are not documented, because they always held on the old chip. No tool translates these reliably.

**An incorrect result: the size of a warp.** A kernel runs as thousands of *threads*, each of which processes a few numbers (see Lecture 1.3, Background). The hardware executes a fixed number of them in lockstep, that is, each instruction for all of them together. Such a set is called a warp. On NVIDIA GPUs a warp has 32 threads. On the AMD GPUs used in data centres it has 64 [Porting CUDA code to HIP, Lane masks bit-shift].

Many kernels record which threads of a warp are active, that is, have work to do. For 32 threads, one 32-bit integer is sufficient as a *mask*, with one bit for each thread: thread 5 sets bit 5. After the port there are 64 threads but still only 32 bits, so there is no bit for thread 40. To set its bit, the program shifts a 1 by 40 places to the left in an integer that has only 32. AMD’s guide warns that such a shift would clear the number [Porting CUDA code to HIP, Lane masks bit-shift].

The program still compiles and runs, but some of the work can be lost without an error message. A test in which only 20 threads of each warp are active does not detect this. The remedy is a 64-bit mask.

**A slow result: fixed shapes.** A program for a TPU is compiled as a whole for inputs of an exact shape. According to Google’s guide, a new shape requires a recompilation, during which the host waits [TPU Model Design Considerations and Optimization Guide, ¶13]. A server receives requests of many different lengths. If it passed them on unchanged, it would have to recompile repeatedly.

The remedy is *padding*: each request is extended to one of a few fixed lengths. The part of the program that ignores the padding then has to be tested as well.

**To remember.** List what the code assumes about the old chip, such as the number of threads, the shapes, the formats, the rounding, and the memory. A tool translates names, but not these assumptions.

### A new generation from the same vendor

A port need not lead to another vendor. The next generation of the same vendor keeps the name of the platform, and ordinary programs usually run on it without modification. Three things can still change.

- **The best kernels.** A kernel that was optimised for one generation may lose its advantage on the next, because the throughput of the components of a chip does not increase at the same rate (see Lecture 1.3 §4). For attention kernels designed for NVIDIA’s Hopper chips, the authors of FlashAttention-4 write that simply porting them to the next generation, Blackwell, sacrifices significant performance or is impossible [Zadouri et al. 2026, Section 1 Introduction].
- **The formats.** The new chip may support smaller number formats, or assign another value to the same byte. AMD’s MI300X stores 8-bit numbers in one variant of a format, and the generation after it in another [Matrix Core Programming on AMD CDNA™3 and CDNA™4 architectur, Low-Precision Floating-Point Types].
- **The numerical results.** The new matrix unit may round its sums differently, so that some answers change. When the same 8-bit version of one model ran on Hopper and on Blackwell, 1.6% to 5.2% of its predictions on four benchmarks changed [Kim et al. 2026h, IV-B MMA Error to Inference Divergence]. Some became correct and others incorrect, so this alone does not indicate which chip is better (§4).

**To remember.** Repeat the checks for a new generation from the same vendor as well, because numerical results, formats, and the best kernels can change.

Two encodings with one name

Two variants of one 8-bit format have the same name, and weights have to be converted between them. An 8-bit number has only 256 possible values, and a *format* defines which value each byte represents. The format E4M3 uses one bit for the sign, four for the exponent, and three for the fraction (see Lecture 1.2 §2). It exists in two variants. The standard one is called FN. The other, FNUZ, is used by the generation of AMD’s MI300X. The two use different exponent biases and differ in their special values [Matrix Core Programming on AMD CDNA™3 and CDNA™4 architectur, Low-Precision Floating-Point Types].

**An example.** An ordinary number in this format has the value

$$
(-1)^{S}\,(1+M/8)\,2^{E-\mathrm{bias}},
$$

with the sign bit $S$, the exponent bits $E$, and the fraction bits $M$. The offset of the exponent, called *bias*, is 7 in FN [Matrix Core Programming on AMD CDNA™3 and CDNA™4 architectur, Low-Precision Floating-Point Types] and 8 in FNUZ [Matrix Core Programming on AMD CDNA™3 and CDNA™4 architectur, Low-Precision Floating-Point Types]. The byte with the bits 0 1000 000 has $S=0$, $E=8$, and $M=0$. In FN it represents $2^{8-7}=2$, and in FNUZ $2^{8-8}=1$.

Every byte has exactly half the value in FNUZ, except for three special ones. A program that loads FN weights into a chip with FNUZ can therefore keep the bytes and double the scale factor that is stored with them. The exceptions require care. Two bytes that represent “not a number” in FN are ordinary numbers in FNUZ, and the byte for −0 in FN represents “not a number” in FNUZ. AMD’s serving software includes such a conversion step [ATOM model operations guide, Weight processing].

If the factor is omitted, every weight is wrong by a factor of two, which is usually apparent at once. If the byte for −0 is overlooked, only the weights that contain it are affected. Each becomes “not a number”, and this propagates to the output. A test should therefore include the special values, because random ones may not contain them.

**To remember.** Before loading 8-bit weights, check which variant of the format the chip uses.

Notes on four platforms

These notes, written in December 2026, summarise the particular properties of the platforms of AMD, Google, Amazon, and Meta. The tools change every few months.

**AMD.** AMD’s kernel language, HIP, is deliberately similar to CUDA. It changes over time as well. Version 7 can require programs to be recompiled and in some cases edited, and in the best case requires no change [HIP API 7.0 changes, HIP API 7.0 changes]. AMD’s library of optimised kernels, AITER, has to be evaluated for each model. In a study on MI325X GPUs it was required for a competitive throughput of models with multi-head latent attention [Georgiou 2026, Abstract], but had to be disabled for one such model, whose 4-bit format it supports only on newer chips [Georgiou 2026, Section 4.3 AITER Kernel Optimization, ‘Model-Specific AITER Behavior’].

PyTorch’s own compiler still contains assumptions about CUDA. A developer’s review of December 2026 acknowledges the progress in removing them [\[RFC\] Making torch.compile Truly Hardware-Agnostic: A Full-S, 🚀 The feature, motivation and pitch, ‘Motivation & Executive Summary’], and finds that many components still contain explicit or implicit ones [\[RFC\] Making torch.compile Truly Hardware-Agnostic: A Full-S, 🚀 The feature, motivation and pitch, ‘Motivation & Executive Summary’], among them the size of a warp [\[RFC\] Making torch.compile Truly Hardware-Agnostic: A Full-S, 🚀 The feature, motivation and pitch, ‘Empirical Audit on PyTorch main (9bf5be9)’]. It adds that new dependence on particular hardware is introduced faster than it is removed [\[RFC\] Making torch.compile Truly Hardware-Agnostic: A Full-S, 🚀 The feature, motivation and pitch, ‘Motivation & Executive Summary’].

**Google.** Kernels for TPUs are written in Pallas, an extension of JAX that supports GPUs and TPUs [Pallas Design, Introduction]. For programs in PyTorch, Google and Meta develop TorchTPU. Its authors state that it is used in production at some large customers of Google [Introducing TorchTPU, Introducing TorchTPU]. They also warn that changing the name of the device does not yield peak performance, because the shapes and operators of a model may have been chosen for a GPU [Introducing TorchTPU, Introducing TorchTPU].

**Amazon.** Trainium chips support two rounding modes: to the nearest value, or at random with probabilities that depend on the distance [Neuron Rounding Modes, Stochastic Rounding (SR)] (see Lecture 3.4 §3). The PyTorch version of the software does not set the mode, so Amazon recommends that users set it explicitly before the start [Neuron Rounding Modes, Select the rounding mode]. To reproduce a run with random rounding exactly, one also has to fix the seeds of the rounding and of PyTorch [Neuron Rounding Modes, Select the rounding mode].

**Meta.** Meta uses its own MTIA chips beside GPUs. It states that its production models run on both without being rewritten for its own chip [Four MTIA Chips in Two Years: Scaling AI Experiences for Bil, ¶47]. Its engineers also describe limitations. On the MTIA 300, new 4-bit formats often require a kind of scaling that the chip does not support, and fall back to slower general-purpose cores [MTIA 300: Meta’s First Training Chip Featuring Built-in NICs, ¶113]. The following chip, the MTIA 400, supports one of these formats directly [MTIA 300: Meta’s First Training Chip Featuring Built-in NICs, ¶113].

**To remember.** Each platform has its own tools and its own implicit assumptions, so compare the vendor’s current guide with your own code.

Sizes and settings that suit one chip

Layer sizes, request lengths, and library settings that suit one chip can make a model slow on another, even if every kernel is well optimised.

**Layer sizes.** The matrix unit of the TPU v7 operates on tiles of 256 × 256 numbers in BF16 [Jouppi et al. 2026, Improved Scale Over Time]. In attention, each *head* processes a slice of the data, often 64 or 128 numbers wide. Google’s guide states that such heads leave the matrix unit at least half idle in some attention products [TPU Model Design Considerations and Optimization Guide, ¶10], and recommends evaluating the sizes of experts anew rather than copying models designed for GPUs [TPU Model Design Considerations and Optimization Guide, ¶19]. This recommendation applies only to a new model, because existing weights have fixed shapes.

**Padded requests on a TPU.** One remedy is to pad each request to one of a few fixed lengths [TPU Model Design Considerations and Optimization Guide, ¶14]. An *attention mask* then indicates to the model which positions are only padding. This component requires a test of its own, because with an incorrect mask the padding influences the answer.

**Library settings.** Communication libraries contain constants that were tuned on certain systems. The authors of HetCCL, a library for clusters with GPUs from two vendors, write that those of NVIDIA and AMD contain several fixed settings, whose preset values are not the best ones for every system [Kim et al. 2026d, C.3 Implementation Details, ‘Tunable Parameters in CCLs’]. On their own cluster, AMD’s library was slower than theirs until two such constants were changed. Then the gap closed entirely [Kim et al. 2026d, C.3 Implementation Details, ‘Tunable Parameters in CCLs’].

**To remember.** Check layer sizes and library settings as well as the kernels, because both are often tuned for one chip.

## 3. Checking the results

**In short.** Two correct chips produce slightly different numbers, because they add in different orders and round at different places. Individual answers can therefore change while the average quality remains the same. A difference that persists when both sides compute in 32 bits indicates a fault. One that disappears is mostly rounding error, but the production format still has to be tested. Rare faults require targeted tests, because ordinary tests miss them.

Most long answers of a model can differ between the old chip and the new one, although both operate correctly.

### Differences without a fault

Computers store numbers with limited precision, so almost every addition introduces a small rounding error. The result of a long sum then depends on the order of its terms (see Lecture 1.5, Background). A matrix product consists of such sums, and every chip adds them in its own order and rounds at its own places. No order is wrong, but the last digits differ. A new chip is therefore the second of the three cases in Lecture 1.5 §3: the order of the operations has changed, so agreement within a small tolerance can be required, but not bitwise equality.

A comparison between two chips starts with the old one alone. A serving system can give different answers to the same request even on one chip, for example when other requests are processed in the same batch (see Lecture 1.4 §6).

One study ran the same trained model, Llama 3.1 8B Instruct, on an NVIDIA A100 and an AMD MI210, with identical weights in the 16-bit format BF16 [Fuadi et al. 2026, E.1 Two further models], and by the protocol of its main experiments with identical inputs and a batch size of one [Fuadi et al. 2026, B.1 Setup]. It compared the results at three levels (Fuadi et al. 2026).

| What was compared                                                                            | Result                                                                    |
|:---------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------|
| The model’s scores for the next token, before they are converted into probabilities (logits) | 9.52% [Fuadi et al. 2026, Table 13] were bitwise identical, on 32 answers |
| Complete answers, up to 1,024 tokens long                                                    | 21 of 128 were identical                                                  |
| Accuracy on MMLU, a benchmark of 14,042 questions                                            | 66.93% [Fuadi et al. 2026, Table 13] on NVIDIA, 67.04% on AMD             |

The three rows do not contradict one another. A very small difference in the logits rarely changes which token is the most probable one. In a long answer, however, there are many opportunities for this to happen, and after the first different token the rest of the answer usually diverges too. On the benchmark, the difference amounts to about 15 questions.

> **Calculation.** The difference as a number of questions: 67.04% − 66.93% = 0.11 points; 0.11% of 14,042 questions = about 15 questions

One cause is the way in which the matrix instructions of each chip accumulate a sum. In a matrix product of a small model, 95% of the results differed [Fuadi et al. 2026, Table 1] between the routines of the two vendors. A kernel that divided the product into the same tiles in the same order on both chips did not remove the difference, which arises inside a tile [Fuadi et al. 2026, Section 2.1 Mismatch Between Vendors]. When both chips added the products one after another, no result differed [Fuadi et al. 2026, Table 1].

> **Calculation.** Share of outputs that differed: 14,738 ÷ 15,552 = 95%

**To remember.** Compare the old chip with itself first. Between two chips bitwise equality is not to be expected, and individual answers can change while the average quality remains the same.

Three studies of such differences

Three sets of measurements extend the example of Llama, which covers one model on two older chips, to other models and chips.

**Other models on the same two chips.** The study evaluated three more. A *mixture of experts* is a model in which each token is processed by only a few of many parallel subnetworks, the experts.

| Model                       |            Bitwise identical logits | Identical answers |                                           MMLU on the AMD chip |
|:----------------------------|------------------------------------:|------------------:|---------------------------------------------------------------:|
| Qwen1.5, mixture of experts | 5.64% [Fuadi et al. 2026, Table 13] |          1 of 128 | 60.74%, against 60.48% [Fuadi et al. 2026, Table 13] on NVIDIA |
| OLMoE, mixture of experts   | 14.17% [Fuadi et al. 2026, Table 2] |         44 of 128 |                                                         47.37% |
| Jais 8B                     |  9.26% [Fuadi et al. 2026, Table 2] |        187 of 200 |                                                         60.86% |

Jais has so many identical answers because its prompts ask for a single letter [Fuadi et al. 2026, B.1 Setup]. The share thus depends on the length of the answers and on the model, and not only on the chips. For the last two models, the values on the NVIDIA chip are not repeated here.

**Two generations of one vendor.** While it accumulates 8-bit products, a chip stores the sum with limited precision. Hopper keeps 13 fraction bits [Xie et al. 2025b, IV-C Instruction-to-Model Mapping, ‘IV-C 1 NVIDIA Tensor Core Instructions’], and Blackwell 25 [Xie et al. 2025b, IV-C Instruction-to-Model Mapping, ‘IV-C 1 NVIDIA Tensor Core Instructions’] (see Lecture 3.4 §2). An 8-bit version of Llama 3.1 8B ran on both. Its accuracy changed by at most 1.42 points, in favour of Hopper on one benchmark and of Blackwell on another [Kim et al. 2026h, IV-B MMA Error to Inference Divergence]. When the accumulation of one chip was emulated on the other, the results were bitwise identical [Kim et al. 2026h, IV-C Cross-Architecture Correctness Validation]. In this case the cause has therefore been identified.

**Emulated chips.** A third study emulated the arithmetic of TPUs, Trainium3, and NVIDIA GPUs in software. It measured *perplexity*, which indicates how well a model predicts text (lower is better). In BF16 no chip changed it by more than 0.05% [Wang et al. 2026q, Abstract]. In 8 bits, the arithmetic of the TPU v7 increased the perplexity of GPT-2 by 2.2% [Wang et al. 2026q, IV-C Model-level effects], almost entirely through the output layer [Wang et al. 2026q, IV-C Model-level effects], and the arithmetic of Hopper by 0.6% [Wang et al. 2026q, IV-C Model-level effects]. For Blackwell and Trainium3 no change could be distinguished from zero [Wang et al. 2026q, Table in IV-C Model-level effects], and on a Qwen model no change could be distinguished from zero for any chip [Wang et al. 2026q, IV-C Model-level effects].

**To remember.** In 16 bits the average quality hardly changed. In 8 bits the way in which a chip accumulates can matter more.

### Rounding or a fault?

If differences are to be expected, a real fault can remain hidden among them. The first test examines a single step. Both platforms compute it from the same weights and input, and the results have to agree within a small tolerance. Lecture 1.5 §3 shows how to determine this tolerance: the input is perturbed very slightly on the old chip, the reference, and the resulting deviation is called the *rounding error* of the reference. Correct programs can differ by a few times this amount.

If the difference exceeds this, both platforms should repeat the computation in 32 bits. Rounding errors become much smaller in higher precision, whereas most faults, such as an incorrect setting or a lost value, do not depend on the precision. Lecture 1.5 tests in 32 bits for the same reason.

The study of the A100 and the MI210 applied this method to another model, OLMoE. In 16 bits, about a third of its answers were identical on the two chips. With 32 bits on both, the share was 98.4% [Fuadi et al. 2026, E.2 Matched precision on both vendors]. The difference had thus been caused by rounding.

It is important to change *both* sides. Higher precision on the new chip alone can increase the differences, because the old chip still rounds to 16 bits. For Llama, 21 of 128 answers had been identical, and with 32 bits on the new chip alone it was 11 [Fuadi et al. 2026, Table 13].

A difference that disappears is not always harmless. A platform often uses another kernel for 32 bits than for 16, so the test does not exercise a fault in the 16-bit kernel. A program can also use mixed precision, 16 and 32 bits, so that two of its parts round the same number differently and a value is lost between them. This too disappears in 32 bits, and is still a fault. Each important kernel is therefore compared individually with a computation in higher precision, and the quality is evaluated in the production format (§4).

**To remember.** Compute in 32 bits on both sides. If the difference persists, search for a fault. If it disappears, the limited precision was the cause. This is mostly harmless rounding, but it can also be a fault of the production format, so test the individual kernels and the quality in that format.

### From a symptom to its cause

The most useful first question is *when* the difference appears, because each kind of fault occurs under its own conditions. The table is our summary for a port. Lecture 1.5 §5 describes how to locate the fault.

| When does it appear?                | First hypothesis                                                                | First test                                                         |
|:------------------------------------|:--------------------------------------------------------------------------------|:-------------------------------------------------------------------|
| Always, and strongly                | weights read in the wrong format, or assigned to the wrong place                | compare the first layer of one answer, then the next               |
| Only for some inputs or batch sizes | a kernel with an implicit assumption, or an incorrect mask for padded positions | run individual kernels with all shapes and with all threads active |
| Only on several accelerators        | communication, or the way in which the model is partitioned                     | the same step on one accelerator and on several                    |
| Only after hours or days            | small errors that accumulate, or a kernel for a rare case                       | return to a checkpoint and repeat the steps on the old platform    |
| Only on one machine                 | a defective chip                                                                | the same step on another machine of the same kind                  |

The fourth row is the hardest to diagnose, because a single step appears correct. Meta’s engineers describe it for their own chip, the MTIA 300: differences in the arithmetic and in the kernels can cause convergence problems that appear only after hours or days of training [MTIA 300: Meta’s First Training Chip Featuring Built-in NICs, ¶114].

As the last row indicates, a new machine can simply be defective (see Lecture 5.4).

**To remember.** Determine first when the fault appears: always, only for some inputs, or only after a long time. The answer helps to locate the fault.

### Rare faults

A test of 1,000 requests will probably miss a fault that corrupts only one request in 10,000. To observe such a fault at least once with a probability of 95%, a test requires about three times as many requests as the fault is rare, here 30,000. The factor of three follows from the remaining 5%: after 3 × 10,000 requests the probability of not having encountered the fault has fallen to one in twenty (see Lecture 1.5 §4). The test also requires a check that recognises a corrupted answer.

> **Calculation.** Test requests for a rare fault: A test of n requests misses the fault with probability (1 − 1/10,000)ⁿ; This falls to 5% at n = ln(20) × 10,000 = 29,957, or about 30,000; With 1,000 requests it is 90%; In a service with 100 million requests a day: 100,000,000 ÷ 10,000 = 10,000 corrupted a day

A fault that occurs only under a special condition is easier to detect if the test creates this condition. In 2025 a fault in the compiler for Google’s TPUs sometimes gave Anthropic “completely wrong results, but only for certain batch sizes and model configurations” [Anthropic 2025, postmortem, A closer look at the XLA compiler bug]. In 2024 kernels at OpenAI produced incorrect results in certain GPU configurations [OpenAI status page, February 2024, ¶8]. Both faults reached users. Neither was caused by a port to new chips. As far as the reports state, they were regressions after a change of the software on platforms already in use.

A new chip introduces many new kernels at once, and each can have such a condition. A short test that covers all batch sizes, lengths, and special values can therefore detect what a million ordinary requests with one batch size would not exercise. It is no guarantee. Anthropic’s fault also depended on the operations before and after it [Anthropic 2025, postmortem, A closer look at the XLA compiler bug], so the test is repeated in the complete system.

**To remember.** A fault in one of 10,000 requests requires about 30,000 test requests, or a test that creates its condition.

The two faults at Anthropic and OpenAI

Both faults were introduced by a change of the software, and both companies have published an account of the events.

**Anthropic, August 2025.** The company serves its models on Trainium, GPUs, and TPUs [Anthropic 2025, postmortem, How we serve Claude at scale]. In December 2024 it had found that its implementation for TPUs occasionally dropped the most probable token when the temperature was zero [Anthropic 2025, postmortem, A closer look at the XLA compiler bug], that is, when the model should always select this token. The cause was mixed-precision arithmetic [Anthropic 2025, postmortem, A closer look at the XLA compiler bug], in 16 and 32 bits, and the company added a workaround. In August 2025 it rewrote this part of the program and removed the workaround [Anthropic 2025, postmortem, A closer look at the XLA compiler bug]. This exposed a second fault, in the compiler for TPUs [Anthropic 2025, postmortem, 3. Approximate top-k XLA:TPU miscompilation]. An operator that quickly finds the most probable tokens sometimes returned completely wrong results for certain batch sizes and model configurations. The workaround had masked this inadvertently [Anthropic 2025, postmortem, A closer look at the XLA compiler bug]. The fault changed with the operations before and after it, and with the debugging tools [Anthropic 2025, postmortem, A closer look at the XLA compiler bug]. Incorrect answers reached users. By the company’s account, its evaluations did not capture the degradation that users reported [Anthropic 2025, postmortem, Why detection was difficult] from this and two other faults at that time.

**OpenAI, February 2024.** An optimisation [OpenAI status page, February 2024, ¶6] introduced a fault. Kernels produced incorrect results in certain GPU configurations [OpenAI status page, February 2024, ¶8], and ChatGPT answered with word sequences that made no sense [OpenAI status page, February 2024, ¶8]. The report does not state which configurations these were, or how many requests were affected.

**To remember.** When a workaround is removed, repeat the tests that a new kernel has to pass.

Checked and unchecked kernels

Individual kernels can sometimes be *proved* correct with a tool, while tests can mislead for two reasons: too few cases, and an incorrect reference.

**A verification tool.** A tool named LePallas verifies kernels for TPUs. Its authors applied it to 242 kernels from six open-source projects. For 123 it could prove both that they run safely and that they agree with a reference [Liu et al. 2026h, Section 9 Conclusion], and in 51 it identified confirmed faults, which include edge cases and violated assumptions about the input [Liu et al. 2026h, Section 7.1 End-to-End Verification Coverage]. The others passed only one of the two proofs, or none. A proof covers only the kernel under the stated conditions, and not the way in which a model uses it.

**Too few test cases.** In a study of kernels written by AI agents, an attention kernel for NVIDIA GPUs had passed all 40 of its own test cases. In the complete test suite for the operator, only 52 of 58 were correct [Oliaro et al. 2026, Table 3]. An author’s own tests cover only the cases that the author anticipated.

**An incorrect reference.** The reference itself can be inaccurate. In one study of kernel tests, a reference value from PyTorch in 16 bits deviated by 24% from the exact one [Shi 2026, 2.3. Three Ways a Fixed Tolerance Fails, ‘The reference is less accurate than the kernel’], while the kernel under test was nearly exact. The usual tolerances also rejected 24.0% of the correct runs of one library [Shi 2026, 7.2. RQ1: False Alarms]. When two platforms disagree on a kernel, a computation in 64 bits on a CPU can decide which one is correct.

**To remember.** A proof covers one kernel under stated conditions, and not the whole model.

The price of bitwise equality

In two published cases, two chips were made to agree in every bit, at a cost in speed. Bitwise equality simplifies validation, because every difference then indicates a fault.

**Two generations of NVIDIA.** The team of vLLM, a serving engine, obtained agreement between an H200 (Hopper) and a GB200 (Blackwell) on a model with 552 billion parameters. Both chips add in fixed blocks of 32 products and combine the blocks in 32 bits. The outputs agreed at all 240 positions that were compared [vLLM 2026, zero mismatch across GPUs, Route A: Symmetric Unified Protocol (Full 552B 0 bit diff Achieved)]. The time per token increased by 50.7% to 147.9% [vLLM 2026, zero mismatch across GPUs, Route A: Symmetric Unified Protocol (Full 552B 0 bit diff Achieved)]. On the H200, most of the overhead is due to reproducible results on this kind of chip alone. In one test on eight H200 these took 61% longer, and agreement with the other kind another 11% on top, so 78% in all. The time per token was 30.55 ms without agreement, 49.23 ms with agreement on this chip, and 54.44 ms with agreement across both [vLLM 2026, zero mismatch across GPUs, B.4 Hopper Cross-SKU: 8× H20-3e and 8× H200 Three-Arm Serving Cost (Pure-Default DP8/EP8)].

**Two vendors.** CertiSum is a method for matrix products in 4 bits whose result does not depend on the order of the additions. In a training run of 200 steps, the losses on an AMD and an NVIDIA GPU were bitwise identical [Rhyner et al. 2026, Section 5.2 Cross-Platform Invariance]. For the larger inputs, the steps on the AMD GPU took 11.8% to 60.5% longer than with the ordinary 4-bit method [Rhyner et al. 2026, Section 5.5 Overhead], but no longer than in BF16 [Rhyner et al. 2026, Section 5.5 Overhead].

Both results were reported by the authors of the methods. Bitwise equality justifies its overhead where a difference itself is harmful, as between training and inference in reinforcement learning (see Lecture 6.6 §6).

**To remember.** Exact agreement between two chips was achieved in the cases tested, but usually at a high cost in speed.

## 4. Showing equal quality

**In short.** “We found no difference” provides little evidence if the test was small. A finished test determines how large a loss could still be hidden, and this is compared with the margin. A planned test requires more questions than that, because even two equal chips rarely obtain exactly the same score. For a model that was trained on the new chip, complete training runs have to be repeated, because two of them differ even on one chip.

When no known fault remains, the team has to establish that the model is as good on the new chip as on the old one. The statement must specify how much testing supports it.

### Judging a finished test

A test with ten questions finds no difference: both chips answer eight of them correctly. This does not show that the chips are equally good, because so small a test could easily miss a loss of several points. The relevant question is not whether a loss was found, but *how large a loss could still be hidden*, and this is compared with the margin. If the new chip is better, this is no reason to reject it, so only a loss counts.

The margin follows from the application of the model, and not from the test. An earlier decision can serve as a guide, for example a loss for which the team once rejected a new version. A margin of half a percentage point accepts five more incorrect answers in 1,000.

How large the hidden loss can be depends on the number of questions, and on how many of them change from correct to incorrect or back when the chip changes. Suppose that 1,000 questions were asked, that 30 of them (3%) changed, and that both chips have the same score. The assessment has four steps.

1.  **Standard error.** The standard error is the typical deviation of the measured difference that is due to chance. It is the square root of the share of changed results divided by the number of questions: √(0.03 ÷ 1,000) = 0.0055, or 0.55 points. The square root arises because changes in the two directions largely cancel. Of 30 random changes, about 15 go each way, and the typical surplus on one side is only √30, or 5.5 questions, which is 0.55% of 1,000. With four times as many questions, 120 change, and the surplus is about 11 questions, only 0.27% of 4,000.
2.  **Allowance for chance.** Multiply by 1.64, because chance produces a larger deviation in one given direction in only 5% of cases. This gives 0.9 points.
3.  **Largest hidden loss.** Add the measured loss, or subtract a measured gain. Here both chips have the same score, so a loss of 0.9 points could still be hidden. [Calculation: What a finished test with 1,000 questions shows, if 3% of the results changed: Standard error: √(0.03 ÷ 1,000) = 0.55 points; With a measured loss of zero: 1.64 × 0.55 = 0.9 points]
4.  **Decision.** Compare with the margin. A margin of 1 point is satisfied, whereas a margin of half a point is not demonstrated.

This rests on three assumptions. The questions are independent samples of the later use. Each chip always gives the same answer to the same question, without random sampling. And the changes are random, so that the chip does not degrade one particular kind of question.

For Llama on the A100 and the MI210 (§3) the test had 14,042 questions, and the AMD chip was 0.11 points *better*. The study does not report how many results changed. If it was 3%, the largest hidden loss is 0.13 points. A margin of half a point is then satisfied for questions of this kind. Long answers, other languages, and rare faults (§3) require tests of their own.

> **Calculation.** What the test of Llama shows, if 3% of the results changed: Standard error: √(0.03 ÷ 14,042) = 0.146 points; Largest hidden loss: 1.64 × 0.146 − 0.11 = 0.13 points

**To remember.** Add 1.64 times the standard error to the measured loss. If the sum is smaller than the margin, the test demonstrates equal quality within this margin.

### Planning a test

The measured difference is not known before the test. Even if the chips are equal, chance will make one of them appear slightly better. A test that is just large enough for a measured loss of exactly zero would therefore fail half of the time, so the plan requires a larger allowance.

**The share of changed results.** This share is estimated in a small pilot test. Both chips answer a few hundred questions, and one counts those that change from correct to incorrect or back. If 9 of 300 change, the share is about 3%. So few changes give only a rough estimate, and it is advisable to plan with a somewhat larger one. We use 3% as an example, because for an 8-bit version of Llama 3.1 8B on two generations of NVIDIA GPUs between 1.6% and 5.2% of the predictions changed [Kim et al. 2026h, IV-B MMA Error to Inference Divergence].

**The number of questions.** In place of 1.64 the plan uses 2.93 times the standard error. With this allowance, two equal chips pass in 90% of cases. For 1,000 questions this is 2.93 × 0.55 = 1.6 points. If a smaller margin is to be demonstrated, the relation is solved for the number of questions:

questions = 8.56 × share of changed results ÷ margin²

The factor 8.56 is 2.93 squared. For a share of 3% and a margin of 1 point, or 0.01, this yields about 2,570 questions. Half the margin requires four times as many, about 10,300.

> **Calculation.** Questions for a planned test, if 3% of the results change: Margin for 1,000 questions: 2.93 × 0.55 = 1.6 points; Margin of 1 point: 8.56 × 0.03 ÷ 0.01² = about 2,570 questions; Margin of 0.5 points: 8.56 × 0.03 ÷ 0.005² = about 10,300 questions

**An expected loss.** There may be a reason to expect that the new chip is really slightly worse, for example an earlier test with many questions. The small pilot test cannot show this, because with 300 questions its own standard error is about 1 point. An expected loss uses up a part of the margin, and only the remainder enters the formula. With a margin of 1 point and an expected loss of 0.5 points, half a point remains, and 10,300 questions are required instead of 2,570.

**Figure 2.** A small margin requires a large test. The curve shows the margin that two equal chips pass in 90% of cases. With 1,000 questions it is 1.6 points, and a margin of 1 point requires 2,570 questions. *Try:* move the slider for the questions until the mark reaches the dashed line. The switch to a model trained anew belongs to the next subsection: more questions help there only up to a point, and then only more runs do. *Simplified:* the share of changed results (3%, or 17% between two training runs) and the standard deviation between runs (0.5 points) are assumptions. The 3% applies to short answers. For long ones the share may be several times larger.

**To remember.** Estimate the share of changed results in a small pilot test, choose the margin, and calculate the number of questions. Half the margin requires four times as many.

Where the two factors come from

The factors 1.64 and 2.93, and with them the number of questions, follow from the distribution of the measured loss. Both chips answer the same $n_{\mathrm q}$ questions with the same weights. Let $d_{\mathrm q}$ be the share of questions whose result changes from correct to incorrect or back. A change from one incorrect answer to another does not count. If both chips are equally good, the standard error of the difference in accuracy is

$$
\mathrm{SE}=\sqrt{d_{\mathrm q}/n_{\mathrm q}} .
$$

Let $\hat\delta$ be the measured loss, negative for a gain, and $m$ the margin. The null hypothesis of the test is that the true loss is $m$ or more, and the data have to contradict it. The test is passed, with an error rate of 5%, if

$$
\hat\delta+1.64\,\mathrm{SE}<m .
$$

The measured loss is distributed around the true one, $\delta$. In 90% of cases it lies below $\delta+1.28\,\mathrm{SE}$. The test is passed this often if $\delta+(1.28+1.64)\,\mathrm{SE}=m$. The two unrounded factors add up to 2.93, whose square is 8.56. Solved for the number of questions, this is

$$
n_{\mathrm q}\;\ge\;8.56\,\frac{d_{\mathrm q}}{(m-\delta)^2}.
$$

| Share of changed results | Margin, if no loss is expected | Questions required |
|-------------------------:|-------------------------------:|-------------------:|
|                       3% |                        1 point |        about 2,570 |
|                       3% |                     0.5 points |       about 10,300 |
|                       3% |                     0.1 points |      about 257,000 |
|                     1.6% |                        1 point |        about 1,370 |
|                     5.2% |                        1 point |        about 4,450 |
|                      15% |                        1 point |       about 12,800 |

**Both directions.** Sometimes a gain is undesirable too, for example when an experiment on the new chip has to reproduce one on the old. Then the magnitude of the difference is compared with the margin, in either direction. This is called an *equivalence test*. With the same number of questions, equal chips pass it in 80% of cases instead of 90%.

Lecture 8.1 explains standard errors (its §1) and the comparison of two models (§2). Lecture 9.3 §4 applies the test for a loss at each release.

**To remember.** The factor 1.64 evaluates a finished test. The factor 2.93 plans one that equal chips pass in 90% of cases.

### A model trained on the new chip

That *training* on the new chip yields an equally good model is a stronger claim than the one about a trained model whose weights are only transferred. Two training runs on the *same* chip already produce different models, for example if the data are presented in another order. A single pair of runs therefore cannot show whether a difference is due to the chip or to this ordinary variation between runs.

Runs therefore have to be repeated on both chips. The rule for the number of questions becomes a rule for the number of runs, with one more source of random variation:

runs on each chip = 8.56 × (2 × standard deviation² + share of changed results ÷ questions) ÷ margin²

The *standard deviation* between runs is the typical distance of one run’s score from the average of all runs on one chip, if there were so many questions that chance in individual answers no longer mattered. Its square counts twice, because the variation occurs on both sides. Let it be 0.5 points, the margin 1 point, and the share of results that change between two training runs 17%. All three are assumed here, the last after a small experiment (box below). With points written as decimals, so that 0.5 points are 0.005, and with 1,000 questions, this yields 8.56 × (2 × 0.005² + 0.17 ÷ 1,000) ÷ 0.01² = 18.8, or 19 runs on each chip.

> **Calculation.** Runs on each chip, standard deviation 0.5 points, 17% changed results, margin 1 point: Variation between runs: 2 × 0.005² = 0.00005; Changed results with 1,000 questions: 0.17 ÷ 1,000 = 0.00017; 8.56 × 0.00022 ÷ 0.01² = 18.8, so 19 runs; With 14,042 questions: 8.56 × (0.00005 + 0.000012) ÷ 0.01² = 5.3, so 6 runs; With unlimited questions: 8.56 × 0.00005 ÷ 0.01² = 4.3, so 5 runs

| Questions for each model | Runs on each chip |
|-------------------------:|------------------:|
|                    1,000 |                19 |
|                    5,000 |                 8 |
| 14,042, the size of MMLU |                 6 |
|                unlimited |                 5 |

More questions replace most of the runs here, and they cost far less than a training run. However, they do not show how the next run would turn out, so they help only up to a point. Increase the number of questions first, and then add runs. If the margin is only as large as the standard deviation, even unlimited questions require 18 runs on each chip.

The training of a large model is too expensive to repeat so often. We therefore recommend less expensive evidence, in this order.

1.  **Single steps.** Both chips perform the same training step from the same state, and the losses and gradients are compared (see Lecture 1.5 §3). This detects faults, but does not measure quality.
2.  **Small models.** Models of increasing size are trained on both chips, several times each, and evaluated as above.
3.  **The large run itself.** Its loss is monitored for sudden increases, and compared with the value extrapolated from the losses of the smaller models.

That the large model is equally good remains an inference from single steps and small models. We found no published case of the same model trained repeatedly on two platforms.

**To remember.** Two training runs differ even on one chip. Use many questions first, then repeat the runs of small models until the variation between runs is small enough for the margin.

More on the number of runs

The number of runs follows from a formula for the standard error, which is compared here with a published practice and a small experiment. Let $K_{\mathrm{run}}$ be the number of independent runs on each platform, all scored on the same questions. Let $\sigma_{\mathrm{run}}$ be the standard deviation of the scores that would remain with unlimited questions. Then

$$
\mathrm{SE}=\sqrt{\frac{1}{K_{\mathrm{run}}}\left(2\,\sigma_{\mathrm{run}}^2+\frac{d_{\mathrm q}}{n_{\mathrm q}}\right)} .
$$

A standard deviation that was measured with the same $n_{\mathrm q}$ questions already contains the changed results. Twice its square then replaces the whole bracket.

The formula assumes that the chip does not favour particular questions. If it does, more runs do not remove this part.

**An unknown standard deviation.** The numbers in the text hold if the standard deviation is known from earlier work. If it has to be estimated from the runs themselves (see Lecture 1.4 §7), slightly more are required: 20 instead of 19 with 1,000 questions, and 7 instead of 6 with 14,042. With unlimited questions, a small number of runs can then demonstrate only large margins.

| Runs on each chip |    Smallest margin that equal chips pass in 90% of cases |
|------------------:|---------------------------------------------------------:|
|                 1 | none, because one run gives no estimate of the variation |
|                 3 |                                  2.9 standard deviations |
|                 5 |                                  2.0 standard deviations |
|                18 |                             about one standard deviation |

**A published practice.** The team of the model Beam validates every change of a kernel or a cluster in a partly similar way. It trains models of increasing size and verifies that the loss does not change materially [Team et al. 2026c, Section 6.8 Operations, ‘Numerical Checks’]. The report does not state that runs were repeated, and it describes no port to a chip of another vendor.

**The other rule, in Lecture 1.4 §7.** It requires about ten pairs of runs for a gain as large as the standard deviation of the difference within a pair, whereas here the standard deviation of single runs counts on both sides. If the two runs of a pair are independent, the square of the former is twice that of the latter. For a gain as large as the standard deviation of single runs, the rule of 1.4 then gives 8 × 2 + 2 = 18 pairs, as many as the 18 runs here.

**A small experiment.** Small *student* models were trained on the outputs of a larger teacher model. When the teacher ran on an AMD instead of an NVIDIA GPU, 3.1% of the student’s answers changed [Fuadi et al. 2026, Section 5.5 Impact on Downstream Learning]. When only the order of the data was changed, 17% changed [Fuadi et al. 2026, Section 5.5 Impact on Downstream Learning]. Both shares include changes from one wrong answer to another, so the share of changed results is smaller, and the 17% of the text is a cautious assumption. However, all students were trained on AMD hardware [Fuadi et al. 2026, Section 5.5 Impact on Downstream Learning], so this does not test training on two platforms. It is also a single pair of runs with a very weak model.

> **Calculation.** Changed answers of the student models: Other hardware for the teacher: 431 ÷ 14,042 = 3.1%; Other order of the data: 2,445 ÷ 14,042 = 17%

**To remember.** To demonstrate a margin as small as the standard deviation between runs requires about 18 runs on each platform.

Two published comparisons of losses

Two papers compare losses on GPUs of NVIDIA and AMD. Their numbers appear very different, and the method of measurement explains part of this.

**The final loss of a run.** The authors of HetCCL trained a model with 1 billion parameters for 1,000 steps, on NVIDIA GPUs, on AMD GPUs, and on both together. The runs had identical random seeds and initial weights [Kim et al. 2026d, D.2 LLM Training Convergence]. The final losses differed by less than 0.7%, which the paper calls “well within the numerical tolerance of BF16” [Kim et al. 2026d, Section 5.3 Training DL Models, ‘Model Accuracy’]. In our view this is not the appropriate criterion. The precision of BF16 concerns one stored number, and not a loss after 1,000 steps. The appropriate one would be the variation between runs on one platform, which the paper does not report.

**The loss of single batches.** In the paper on CertiSum, both chips used the ordinary 4-bit kernels, and each step processed one sequence of 4,096 tokens. The losses differed by a median of 0.75% and 1.19% for two data sets, and by up to 13.34% and 20.10% [Rhyner et al. 2026, Section 5.2 Cross-Platform Invariance]. The largest value provides little evidence by itself, because the loss of one short sequence varies strongly.

**To remember.** Before comparing two reported differences, check how each was measured. Single batches differ much more than averages.

## 5. Measuring the speed

**In short.** A chip often remains below the peak rate in its data sheet, and one cause is the clock frequency, which can fall under load. A comparison of two chips is always a comparison of two programs as well. A chip that is faster on one server could be slower in a large cluster, because the network matters more as the work is divided further. The speed is therefore predicted, and the prediction is tested at two or three sizes.

The new chip was chosen because it promises a certain speed at a certain price. Each step from one chip to many adds a reason why the actual speed can be lower.

### A slow clock or a slow program

A single chip can remain below its peak rate for two reasons. The clock frequency may be low, because the chip has reached its limit of temperature or power. Or the program may utilise the chip poorly. Better kernels remedy only the second, so the two causes have to be separated.

A study of AMD’s MI300X from 2025 shows how. Lecture 1.2 §6 gives the clock frequency in products of 8-bit numbers, 1,217 MHz. In the 16-bit format FP16, the chip ran at 1,083 MHz [Ambati and Diep 2025, 2.3. Software Efficiency], or 52% of its highest frequency. At this frequency, the program reached 85% of the attainable rate (Ambati and Diep 2025). Together this yields 44% of the peak rate.

> **Calculation.** Share of the peak rate of an MI300X in FP16: Clock frequency: 1,083 ÷ 2,100 MHz = 52%; Program at this frequency: 85%; Together: 52% × 85% = 44%; Check: 573 ÷ 1,307 TFLOP/s = 44%

The figure of 44% alone suggests an inefficient program. The two factors show that the program was fairly efficient, and that the clock frequency was low. In the same study, NVIDIA’s H100 and B200 reached more than 90% of their peak rate [Ambati and Diep 2025, 2.2. Results].

**To remember.** Determine the clock frequency under load first. At half the highest frequency, no kernel can bring a chip above half of its peak rate.

### Chip or software?

Public benchmarks compare complete systems, each consisting of a chip and its software. The second example of this lecture is taken from MLPerf Training, in which companies measure their own systems under common rules (box in the Background). Each result is the time to train Llama 3.1 8B to the same quality on eight chips. The results were submitted in two rounds of 2026, 6.0 and 6.1.

| Chip         | Submitter and software             | Round |                                                                                                                      Minutes |
|:-------------|:-----------------------------------|:------|-----------------------------------------------------------------------------------------------------------------------------:|
| AMD MI350X   | tinycorp, own software             | 6.0   |                                              187.48 [MLPerf Training v6.1: Bigger Clusters, Broader Hardware, Results cited] |
| AMD MI350X   | AMD                                | 6.0   | 109.76 [Technical Deep Dive into AMD MLPerf Training v6.1 Results, Generational Progress: v6.0 to v6.1 on the Same Hardware] |
| AMD MI355X   | AMD                                | 6.1   |                                               72.94 [MLPerf Training v6.1: Bigger Clusters, Broader Hardware, Results cited] |
| NVIDIA GB300 | Firmus, NVIDIA’s published program | 6.1   |                                               60.88 [MLPerf Training v6.1: Bigger Clusters, Broader Hardware, Results cited] |
| NVIDIA GB300 | Firmus, with its own kernels       | 6.1   |                                    52.40 [MLPerf Training v6.1: Bigger Clusters, Broader Hardware, AI-assisted optimization] |

In the first two rows the chip is the same, and yet one submission took 1.7 times as long as the other. In the last two rows better kernels accounted for a factor of about 1.2, as far as single results can show.

> **Calculation.** Two programs on the same chip: MI350X: 187.48 ÷ 109.76 = 1.71; GB300: 60.88 ÷ 52.40 = 1.16

The last three rows compare two chips. The GB300 is 1.2 times as fast as the MI355X with one program, and 1.4 times with the other. Neither number characterises the chips alone. A team should therefore compare each chip with the software that it would actually use, and optimise both sides equally.

> **Calculation.** Two chips, compared with two programs: 72.94 ÷ 60.88 = 1.20; 72.94 ÷ 52.40 = 1.39

The optimisation of the kernels can stop when the job reaches the speed at which the port pays (§6). If it does not, the upper bound from §1 indicates how much improvement is still possible.

**To remember.** Compare two chips with the software that will actually be used, optimised equally on both sides. On the same chip, one submission took 1.7 times as long as another.

All eleven results, and the variation between runs

The table lists all results for Llama 3.1 8B on eight chips that the reports of MLCommons and AMD, read for this lecture, state in minutes, and the text after it discusses the variation between runs. NVIDIA’s B200 and B300 are missing only for this reason.

| Chip         | Submitter                | Round |                                                                                                                     Minutes |
|:-------------|:-------------------------|:------|----------------------------------------------------------------------------------------------------------------------------:|
| AMD MI350X   | tinycorp                 | 6.0   |                                                                                                                      187.48 |
| AMD MI350X   | MiTAC                    | 6.0   |                                             108.97 [MLPerf Training v6.1: Bigger Clusters, Broader Hardware, Results cited] |
| AMD MI350X   | AMD                      | 6.0   |                                                                                                                      109.76 |
| AMD MI350X   | tinycorp                 | 6.1   |                                             101.28 [MLPerf Training v6.1: Bigger Clusters, Broader Hardware, Results cited] |
| AMD MI350X   | AMD                      | 6.1   |                                              92.08 [MLPerf Training v6.1: Bigger Clusters, Broader Hardware, Results cited] |
| AMD MI355X   | AMD                      | 6.0   |                                              86.84 [MLPerf Training v6.1: Bigger Clusters, Broader Hardware, Results cited] |
| AMD MI355X   | Crusoe, AMD’s software   | 6.1   | 78.34 [Technical Deep Dive into AMD MLPerf Training v6.1 Results, Partner and Ecosystem Submissions, ‘Scaling to 128 GPUs’] |
| AMD MI355X   | AMD                      | 6.1   |                                                                                                                       72.94 |
| NVIDIA GB300 | HPE                      | 6.0   |                                              63.52 [MLPerf Training v6.1: Bigger Clusters, Broader Hardware, Results cited] |
| NVIDIA GB300 | Firmus, NVIDIA’s program | 6.1   |                                                                                                                       60.88 |
| NVIDIA GB300 | Firmus, own kernels      | 6.1   |                                                                                                                       52.40 |

From one round to the next, AMD’s time decreased by a factor of 1.19 on each of its chips, and that of tinycorp by 1.85. The ratio between the two on the MI350X fell from 1.71 to 1.10. The best result on the GB300 improved by a factor of 1.21 [MLPerf Training v6.1: Bigger Clusters, Broader Hardware, Show exact chart data]. AMD’s own post reports that its MI355X is about 12% faster than NVIDIA’s B200, and 4.7% behind the faster B300 [Technical Deep Dive into AMD MLPerf Training v6.1 Results, Competitive Performance]. All ratios are our own or those of the reports, and not official results of MLPerf.

**A new chip and an optimised program.** Meta and NVIDIA report up to four times the throughput [Meta and NVIDIA Accelerate a Muse Spark Open Pretraining Wor, Benchmark Setup and Results] on a new generation, Vera Rubin, in an 8-bit format. However, better software had already doubled the throughput on the old GB300 [Meta and NVIDIA Accelerate a Muse Spark Open Pretraining Wor, Under the hood: What drives the performance]. A comparison with the first program on the old chip attributes to the new chip at least twice its actual contribution. The companies describe these results as early.

**Variation between runs.** The reports do not state how much repeated runs differ. On their own servers, AMD’s partners reached between 90.6% and 100.6% of AMD’s own results [Technical Deep Dive into AMD MLPerf Training v6.1 Results, Partner and Ecosystem Submissions] with the MI355X in four benchmarks. Another study ran the same inference workload five times on eight MI325X. The standard deviations for the four models were 0.2%, 0.4%, 4.0%, and 11.7% [Georgiou 2026, Table 24] of the average throughput, at the load with the highest throughput. With only ten concurrent requests, that of DeepSeek V3.2 was 50.8% [Georgiou 2026, Figure 4]. The authors suspect that AMD’s kernel library, AITER, contributes to the largest variation, that of DeepSeek V3.2, but have not tested this. For Llama 3.1 405B they did: without the library, the variation fell from between 0.6% and 4.7% to between 0.1% and 0.4% [Georgiou 2026, Section 6.5 Optimization Impact, ‘GQA Model Ablation’]. The rule for runs in §4 holds for speeds too, with the standard deviation alone. With five runs on each of two equally fast systems, it can exclude a loss of speed of about 0.4%, 0.8%, 8%, and 24% at the highest load.

**To remember.** Differences below about 10% require repeated measurements.

### Speed on many accelerators

A chip that is faster on one server is not necessarily faster on hundreds of accelerators. When more accelerators share the same batch, each has less to compute, but the communication of the results does not become shorter (see Lecture 1.1 §4). On a few accelerators the speed of the chip dominates, and on many the speed of the network.

This holds as long as the batch can be divided. A batch consists of sequences, and in *data parallelism*, the simplest method, each accelerator processes at least one. In the benchmark above, this method is used up to 64 to 72 accelerators [MLPerf Training v6.1: Bigger Clusters, Broader Hardware, What strategies have been used?]. The following example assumes a job whose batch is large enough for 512.

**An example with hypothetical values.** On 8 old accelerators, a step requires 100 ms for computation and 5 ms for communication. The new chip computes 1.1 times as fast, but its communication takes 1.25 times as long. On 64 old accelerators, for example, the computation takes 100 × 8 ÷ 64 = 12.5 ms, and with 5 ms of communication the step takes 17.5 ms.

| Accelerators | Step on the old chip | Step on the new chip | New compared with old |
|-------------:|---------------------:|---------------------:|----------------------:|
|            8 |             105.0 ms |              97.2 ms |          7.5% shorter |
|           64 |              17.5 ms |              17.6 ms |           about equal |
|          512 |               6.6 ms |               7.7 ms |            17% longer |

The new chip is faster on 8 accelerators and clearly slower on 512. Both are equally fast on 58 accelerators, as Figure 3 shows with the same values.

> **Calculation.** Step times of the example: 8 accelerators, old: 100 + 5 = 105.0 ms, new: 90.9 + 6.25 = 97.2 ms; 64 accelerators, old: 12.5 + 5 = 17.5 ms, new: 11.4 + 6.25 = 17.6 ms; 512 accelerators, old: 1.6 + 5 = 6.6 ms, new: 1.4 + 6.25 = 7.7 ms; New compared with old: −7.5%, +0.6%, and +17%

**Figure 3.** The faster chip can be slower in a large cluster. With a fixed batch, each accelerator computes less as more are added, while communication takes as long as before. Here the new chip is ahead on 8 accelerators, equal on 58, and behind on 512. *Try:* set the communication time to 1.00, and see that the new chip then remains ahead. *Simplified:* all values are hypothetical, and communication does not overlap with computation. Beyond 64 accelerators, in the shaded range, a batch of 64 sequences no longer provides each accelerator with one of its own, so the dashed part of the curve holds only for a job with a larger batch.

We found no published measurement in which the order of two chips is reversed in this way.

**To remember.** With a fixed amount of work, the influence of the network increases as chips are added. A chip that is faster on one server can then fall behind.

The formula and its range

The example can be written as a formula, which also gives the number of accelerators at which both platforms are equally fast.

On $G_0$ accelerators of the old platform, let $r_0$ be the ratio of communication time to compute time. The new chip computes $s_{\mathrm c}$ times as fast, and its communication takes $s_{\mathrm m}$ times as long. On $G$ accelerators with the same batch, the ratio of the step times is

$$
\frac{T_{\mathrm{new}}}{T_{\mathrm{old}}}=\frac{1/s_{\mathrm c}+s_{\mathrm m}\,x}{1+x},\qquad x=r_0\,\frac{G}{G_0}.
$$

For few accelerators $x$ is small, and the ratio is close to $1/s_{\mathrm c}$. For many it approaches $s_{\mathrm m}$. Both platforms take the same time at

$$
G^{*}=\frac{G_0}{r_0}\,\frac{1-1/s_{\mathrm c}}{s_{\mathrm m}-1}.
$$

With $G_0=8$, $r_0=0.05$, $s_{\mathrm c}=1.1$, and $s_{\mathrm m}=1.25$ this gives 58. A crossing exists only if each platform is better in one respect.

**A batch that grows.** If the batch grows in proportion to the cluster, the work of each accelerator remains constant. Then $x$ remains at $r_0$, and the comparison is the same as at the first size, even far above 512 accelerators. Many large training runs lie between this case and that of a fixed batch.

**Range.** Two assumptions affect the crossing. Beyond one server or rack the network is slower, with roughly a tenth of the bandwidth per accelerator [MLPerf Training v6.1: Bigger Clusters, Broader Hardware, What limits scaling?]. If communication took three times as long outside a server on both platforms, $r_0$ would be 0.15 there, and the crossing would lie at 19 accelerators. If communication overlapped completely with the computation, a step would take the longer of the two times, and the crossing would lie at 128. Beyond one sequence per accelerator each sequence has to be divided, which adds communication inside every layer [MLPerf Training v6.1: Bigger Clusters, Broader Hardware, What limits scaling?].

**To remember.** The formula holds only while each accelerator has at least one sequence of the batch.

Measured scaling, and links inside a server

Measured results at different sizes show how the speed scales with the number of accelerators, and the links inside a server determine the bandwidth of small groups. The results cannot be compared directly, because models, sizes, and networks differ.

| Model, chip, and submitter       | From                                                                                                                                    | To                                                                                             | Accelerators |                                                                                 Speed |
|:---------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------|-------------:|--------------------------------------------------------------------------------------:|
| Llama 3.1 8B, MI355X, Crusoe     | 8 GPUs, 78.34 min [Technical Deep Dive into AMD MLPerf Training v6.1 Results, Partner and Ecosystem Submissions, ‘Scaling to 128 GPUs’] | 128 GPUs, 14.07 min                                                                            |         × 16 |                                                                                 × 5.6 |
| Llama 3.1 8B, Vera Rubin, NVIDIA | 72 GPUs                                                                                                                                 | 512 GPUs                                                                                       |    about × 7 | × 1.9 [MLPerf Training v6.1: Bigger Clusters, Broader Hardware, What limits scaling?] |
| DeepSeek-V3, GB300, NVIDIA       | 256 GPUs, 31.40 min [MLPerf Training v6.1: Bigger Clusters, Broader Hardware, Results cited]                                            | 1,024 GPUs, 8.03 min [MLPerf Training v6.1: Bigger Clusters, Broader Hardware, Results cited]  |          × 4 | × 3.9 [MLPerf Training v6.1: Bigger Clusters, Broader Hardware, What limits scaling?] |
| DeepSeek-V3, GB300, NVIDIA       | 1,024 GPUs, 8.03 min                                                                                                                    | 10,240 GPUs, 1.38 min [MLPerf Training v6.1: Bigger Clusters, Broader Hardware, Results cited] |         × 10 | × 5.8 [MLPerf Training v6.1: Bigger Clusters, Broader Hardware, What limits scaling?] |

MLCommons calculated the ratios in the last three rows [MLPerf Training v6.1: Bigger Clusters, Broader Hardware, What limits scaling?], and the first ratio is ours. The small model scales poorly on the chips of both vendors, because it “runs out of batch at a few dozen accelerators” [MLPerf Training v6.1: Bigger Clusters, Broader Hardware, What limits scaling?]. In the first row a larger batch was used, which requires nearly twice as many samples to converge [Technical Deep Dive into AMD MLPerf Training v6.1 Results, Partner and Ecosystem Submissions, ‘Scaling to 128 GPUs’], and AMD states that the program was primarily optimised for one server [Technical Deep Dive into AMD MLPerf Training v6.1 Results, Partner and Ecosystem Submissions, ‘Scaling to 128 GPUs’].

**Links inside a server.** In a server with eight NVIDIA H100, a switch gives each GPU its full bandwidth to any partner. In a server with eight MI300X, every pair of GPUs has its own link. A GPU that communicates with one partner uses one link of seven. Its bandwidth is 64 GB/s in a pair, 192 in a group of four, and 448 with all eight [Ambati and Diep 2025, 4.2. Results]. Zyphra’s rule for this is given in §6. A partition of the model that was efficient on the old server can be inefficient on the new one.

**To remember.** Do not rank chips by results at different sizes, because the model and the network differ as well.

### Measurements before the first large run

A test on one server cannot show how the job will perform on 1,000 accelerators, and the full cluster is too expensive for a first attempt. The team therefore predicts the speed. It measures the computation on one server, and the communication on several servers with the message sizes of the production job. From both it estimates the step time (see Lecture 1.1 §5). It then runs the job for a short time at two or three sizes and compares the results with the prediction.

If the measured step is longer than predicted, the estimate omits something: a slow part of the network, a slow machine, or a waiting time that grows with the number of accelerators. This gap has to be explained before the next size is tested.

**To remember.** Predict the step time, test the prediction at two or three sizes, and explain any gap before proceeding.

## 6. Deciding and living with two platforms

**In short.** The price of a chip is meaningful only in relation to the work that it performs. A chip that costs 30% less and does 80% of the work saves 12.5%, and this saving must still cover the cost of the port. As long as both platforms are in use, every later change has to be validated on both. Published ports show that a port is possible, but rarely how equal quality was tested.

The decision depends on the quality of the results (§3 and §4), the speed at the size of the job (§5), and the cost.

### When a port pays

Suppose that a new chip costs 30% less per hour. It saves 30% only if it performs as much work in this hour. Here it performs 80% of the work. The same job then requires more hours, and costs 0.70 ÷ 0.80, or 87.5% of the old amount. The saving is 12.5%.

This saving has to cover the cost of the port itself, which includes the work of adapting and validating the programs, the new chips that are idle in the meantime, and the continuing effort of keeping two platforms equivalent. Let it be 10 million dollars in total. All amounts here are hypothetical. A saving of 12.5% recovers this cost only if a workload worth 80 million is transferred to the new chip. A team that spends 20 million on this job should not port it for the sake of the price.

> **Calculation.** Saving with a chip that is cheaper and slower: Price for the same work: 0.70 ÷ 0.80 = 0.875 of the old price; Saving: 1 − 0.875 = 12.5%; The port pays from 10 million ÷ 0.125 = 80 million

The result is sensitive to the useful work. If the chip performs only 72% of the work instead of 80%, the saving falls to 2.8%, and the port pays only from 360 million. An error of only a tenth in the measured speed can thus reverse the decision.

> **Calculation.** The same example with less useful work: 1 − 0.70 ÷ 0.72 = 2.8%; 10 million ÷ 0.0278 = 360 million

Figure 4 shows the same example for other amounts.

**Figure 4.** A cheaper chip saves money only if a sufficiently large workload is transferred to it. The line starts below zero, at the cost of the port, and rises with the spending on the transferred workload. Where it crosses zero, the port begins to pay. *Try:* lower the useful work from 0.80 to 0.72, and see how far the crossing moves. *Simplified:* all amounts are hypothetical. The old spending is assumed to end completely when the workload is transferred.

*Useful work* means the completed job at its actual size, and not the speed of a kernel. It includes all effects described in §5, and also the paid hours in which the chips are idle or under repair.

The example also assumes that the old spending ends. Chips that were bought or reserved continue to cost money until they are sold, returned, or used for other work. If only 87.5% of the old spending ends in this example, nothing is saved, and the port never pays.

Two considerations lie outside this calculation. A second supplier has a value of its own, above all when the first cannot deliver. In addition, a small loss of quality is a cost that no price reflects, so the margin of §4 is part of the decision.

**To remember.** Compare the price with the useful work. A chip that costs 30% less and does 80% of the work saves only 12.5%, before the cost of the port.

The formula, and old chips that still cost money

The saving follows from a general formula, which also covers old chips that still cost money. Let $W$ be what the transferred workload would cost at the price of the old platform. Let $\rho_{\mathrm p}$ be the price per paid hour, and $e_{\mathrm h}$ the useful work per paid hour, each as a ratio of new to old. Let $C_{\mathrm{port}}$ be the cost of the port and of maintaining two platforms. Let $a$ be the share of $W$ that actually ends. The port saves money if

$$
W\left(a-\frac{\rho_{\mathrm p}}{e_{\mathrm h}}\right)>C_{\mathrm{port}} .
$$

In the example, $\rho_{\mathrm p}=0.7$, $e_{\mathrm h}=0.8$, and $a=1$, which gives 80 million. If only 95% of the old spending ends, the threshold is 133 million. If 87.5% or less ends, the expression in brackets is not positive, and no workload is large enough to recover the cost.

For owned chips the price per hour is the full cost, including electricity, building, and repair (see Lecture 5.6 §5).

**To remember.** If the old chips have to be paid for in any case, the port may never pay.

### Keeping two platforms equal

After a port, many teams operate the old chips beside the new ones, while the model, the compiler, and the serving software continue to change. Each change can be harmless on one platform and introduce a fault on the other. Anthropic, which uses three kinds of chip, states that any change of its infrastructure requires careful validation on all platforms and configurations [Anthropic 2025, postmortem, How we serve Claude at scale].

Two practices reduce this risk. New versions are first deployed to a small share of the traffic, on each platform separately, and can be rolled back quickly (see Lecture 9.4 §4). In addition, identical requests are sent to both platforms at regular intervals, so that a fault on one of them becomes visible.

**To remember.** Every later change has to be validated on both platforms, and this work belongs in the cost.

### One port from beginning to end

The most detailed report that we found was published by the company Zyphra. In 2025 it trained the first version of its model ZAYA1, a mixture of experts with 8.3 billion parameters, on servers with AMD’s MI300X. Its report calls this the first large-scale study of such pretraining on AMD hardware alone [Anthony et al. 2025, Abstract].

- **Feasibility.** The chip has 192 GB of memory. This was sufficient to assign a complete replica of the weights to each GPU, and divide only the data and the state of the optimiser [Anthony et al. 2025, IV-B Training] in the first and longest phases. For the long sequences of a later phase, each sequence was divided over two GPUs [Anthony et al. 2025, IV-B Training].
- **Programs.** A reduced version of the training framework Megatron mostly worked without modification [Anthony et al. 2025, VII Discussion]. The rest required a small amount of manual work, especially on several kernels needed for high performance [Anthony et al. 2025, VII Discussion]. One of them computes the layer normalisation, which occurs many times in a model. A direct translation of NVIDIA’s kernel performed poorly [Anthony et al. 2025, V-B Kernels, ‘V-B 2 LayerNorm’], so the team wrote its own.
- **The network.** Inside these servers a pair of GPUs has only a part of the bandwidth. Where one replica of a model is partitioned over several GPUs, the team therefore began with the rule that the partition should span the whole server or not be used at all [Anthony et al. 2025, III-C InfinityFabric Bandwidth]. For its long sequences it deviated from this rule, and used groups of two.
- **The long run.** The loss occasionally showed sudden spikes, about once a week. The cause was not the new software, but a single defective GPU [Anthony et al. 2025, V-F Fault Tolerance].
- **Quality.** The trained model was compared with models of other companies [Anthony et al. 2025, VI Results]. This shows that a good model can be trained on the platform, and not that the same training elsewhere would yield an equal one.

The report states neither the duration nor the cost of the port. Its authors also write that it would not have been possible without AMD and IBM [Anthony et al. 2025, IX Acknowledgements]. AMD makes the chips, and IBM assembled the cluster [Anthony et al. 2025, IX Acknowledgements].

Other reports are shorter, and two of them state a duration. OpenAI brought three open models to its own chip in two months, with the help of AI agents [Jalapeño’s first results show industry-leading speed and eff, We used AI to design the chip, and designed the chip so AI could program it]. The authors of UEP, a communication library, required three person-months [UEP: Portable Expert-Parallel Communication, Section 4 Implementation] for AMD GPUs and Amazon’s network cards. The two cannot be compared: the first does not state the size of the team, and the second covers a single library.

All these reports were written by the teams that performed the work, and most of them have an interest in the chip. None states the cost of porting a whole model, with complete validation, to a chip of another vendor.

**To remember.** Read the reports as evidence that a port is possible, and not as an estimate of its cost. They seldom state how equal quality was tested or how much work was required.

Other reports by companies

The table summarises the reports that we found beside Zyphra’s first one, as of December 2026.

| Report                                                                               | What it states                                                                                                                                                                                                                                                                                    | What it leaves open                                            |
|:-------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------|
| Meta, inference on AMD GPUs                                                          | parity in overall performance with NVIDIA’s H100 [Scaling LLM Inference: Innovations in Tensor Parallelism, Co, Addressing Bottlenecks With Parallelism], with new communication algorithms                                                                                                       | the model, the workload, and any statement on quality          |
| OpenAI, bringing three open models to its own chip                                   | two months until high performance, with the help of AI agents [Jalapeño’s first results show industry-leading speed and eff, We used AI to design the chip, and designed the chip so AI could program it]                                                                                         | the size of the team, and an evaluation of quality             |
| The authors of UEP, a communication library, for AMD GPUs and Amazon’s network cards | three person-months [UEP: Portable Expert-Parallel Communication, Section 4 Implementation]                                                                                                                                                                                                       | the effort for the other levels of the software                |
| Zyphra, 2026, training on AMD’s MI300X                                               | Further scaling is required to validate the software for much larger models [Washbourne et al. 2026, VII-G Open Questions and Limitations]                                                                                                                                                        | a run on another platform for comparison                       |
| Anthropic and Amazon, 2026                                                           | More than one million Trainium2 chips train and serve Claude [Anthropic 2026, Amazon agreement, ¶2]                                                                                                                                                                                               | speed, and the shares of training and inference                |
| The GLM-5 team, 2026                                                                 | The model was optimised for seven Chinese chip platforms [GLM-5 Team 2026, Section 1 Introduction, ‘Methods’], and one Chinese server is comparable to clusters of two foreign GPUs [GLM-5 Team 2026, Section 5 Adapting GLM-5 to Chinese Chip Infrastructure, ‘Specialized inference engine op…] | which foreign GPU, which workload, and a test of equal quality |
| Huawei, 2026, openPangu 2.0 on its Ascend chips                                      | For one operator, the matrix unit spent only 5% of the time on computation [Huawei 2026 (openPangu-2.0), Section 3.3.5 System-Level Optimization for ModAttn], so the team assigned this operator to another unit of the chip                                                                     | any comparison with another platform                           |

Many authors have an interest in the platform. Amazon sells the chips that Anthropic uses, and invests in the company [Anthropic 2026, Amazon agreement, ¶7]. Huawei and OpenAI report on chips of their own. Meta develops its own chips as well, beside those it buys, and the GLM-5 team reports on its own model.

**The effort afterwards.** The maintenance effort depends on how much code the platforms share. A developer of the serving engine vLLM described the unfavourable case in August 2026: for each new kind of chip, a large part of the program was copied and then maintained independently [\[RFC\]: Model Runner V2 Pluggable Design (vllm-project/vllm \#, Motivation]. Every improvement then has to be ported manually [\[RFC\]: Model Runner V2 Pluggable Design (vllm-project/vllm \#, Motivation]. Shared code avoids this, but every change to it must then be tested on both sides.

**To remember.** A report by a party with an interest is evidence of use, and not of equal quality.

## 7. Summary and checklist

- **The programs change more than the model.** Tools translate names, but not the implicit assumptions of the old code, such as the number of threads that execute together.
- **Numerical differences are to be expected.** Correct chips round differently. A difference that persists with 32 bits on both sides indicates a fault. One that disappears is mostly harmless rounding, but only tests in the production format can show this.
- **Equal quality is demonstrated within a margin.** A finished test determines how large a loss could still be hidden, and the size of a planned test follows from the margin. For training, the variation between runs determines how many runs are required.
- **Speed is a property of a program and a size.** On one chip, one submission took 1.7 times as long as another. By our calculation, the order of two chips can also change as the cluster grows.
- **The price is compared per unit of useful work.** The saving must also cover the port and the maintenance of two platforms.

The seven steps from §1 are repeated here as a checklist, which has not been evaluated as a whole. The margin and the required speed are specified before the first step.

| Step                                        | What is compared                                                                                | Passed when                                                                                                             |
|:--------------------------------------------|:------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------|
| 1\. Feasibility check                       | memory, missing software, upper bound on the speed, price, network                              | none of the five questions rules the chip out                                                                           |
| 2\. Individual kernels                      | each kernel with a computation in higher precision, for all shapes, threads, and special values | the error remains within what rounding explains in this format                                                          |
| 3\. One complete training step or answer    | the same input and weights on both platforms, in the production format and in 32 bits           | the results differ by at most a few times the rounding error of the reference (see Lecture 1.5 §3), and less in 32 bits |
| 4\. Several accelerators                    | the same step on one accelerator and on several                                                 | the results agree within rounding                                                                                       |
| 5\. One server                              | speed with the production workload, and many answers to the same questions                      | the required speed is reached, and the largest hidden loss lies within the margin                                       |
| 6\. Small training runs, and speed at scale | several runs on each platform, and step times at two or three sizes                             | the largest hidden loss lies within the margin, and the prediction of the step time holds                               |
| 7\. A small share of production             | the same metrics on both platforms, continuously                                                | quality and speed remain within the specified limits                                                                    |

A team that only serves a trained model does not need the training runs in step 6, but still the speed at scale. After each change of the compiler, the driver, or a library, steps 2 to 5 are repeated.

The full checklist

This longer table is intended for a team that carries out a port. It adds what a passed step does *not* show.

| Step                                     | Compare                                                                                                                                | Accept if                                                                                                                 | A pass does not show                                |
|:-----------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------|
| 1\. Feasibility check                    | the five questions of §1                                                                                                               | the required speed lies below the upper bound                                                                             | that this speed will be reached                     |
| Preparation                              | versions, number formats, rounding mode, random seeds, initial weights, clock frequency under load                                     | all are documented for both platforms                                                                                     | anything about results                              |
| 2\. Individual kernels                   | each kernel against a reference in 64 or 32 bits, with special values, all threads active, and all shapes in use                       | the error lies within a tolerance derived from the format (see Lecture 1.5 §3)                                            | faults between kernels                              |
| 3\. One complete training step or answer | activations, loss, and gradients from the same state, in the production format and in 32 bits on both sides                            | the deviation is at most a few times the rounding error, measured with a slightly perturbed input, and smaller in 32 bits | faults that require many steps or many accelerators |
| 4\. Several accelerators                 | the same step in every partition of the model that will be used                                                                        | it agrees with one accelerator                                                                                            | faults that require the full size                   |
| 5a. Speed of one server                  | times of the kernels against the limits of the new chip, at the measured clock frequency                                               | the specified share is reached                                                                                            | speed at scale                                      |
| 5b. Quality of answers                   | scores of the same weights on the same questions                                                                                       | the test of §4 is passed                                                                                                  | rare faults                                         |
| 5c. Special cases                        | all batch sizes, lengths, and special values                                                                                           | no corrupted output, by a check that is known to recognise one                                                            | how often a fault occurs in use                     |
| 5d. Rare faults                          | three times as many production requests as the fault is rare                                                                           | no corrupted output, by the same check                                                                                    | faults that are rarer still                         |
| 6a. Small training runs                  | small models of increasing size, several runs on each platform                                                                         | the test of §4, with the measured standard deviation                                                                      | behaviour of the full model                         |
| 6b. Speed at scale                       | communication and step time at two or three sizes, then the job for some days, with a checkpoint saved and loaded (see Lecture 5.5 §6) | the prediction holds, and every loaded value is equal                                                                     | failures that are rarer than the test is long       |
| 7\. A small share of production          | a small share of the traffic, or a long run with checks                                                                                | the limits for a release are satisfied (see Lecture 9.4 §4)                                                               | the effect of the next change                       |

Beam’s team initialises the weights on the CPU, because random numbers in PyTorch can differ between generations of hardware although the seed is the same [Team et al. 2026c, Section 6.8 Operations, ‘Numerical Checks’].

**To remember.** Repeat the inexpensive steps after every change of compiler, driver, or library.

## 8. Open questions

- **From one step to a complete training run.** Is there a measurement on a single step that predicts whether two long training runs will reach the same quality? Without it, equal quality of a large model remains an inference from small ones.
- **Mixtures of experts.** In these models a very small difference can route a token to another expert, and all later layers then receive a different input. We found no accepted criterion for how much of this is harmless (for measurements, see Lecture 1.5 §3).
- **The effort of a port.** How long does a complete port take, and how much of this time is validation? The two published durations (§6) do not answer this.

## 9. Check yourself

**Explain**

1.  Two chips run the same model with the same weights. Most long answers differ, but the average score is the same. Why is this no contradiction?
2.  A new chip is 10% faster than the old one on a single server. Why can it still be slower on 500 accelerators?

**Estimate**

3.  A fault corrupts one of 2,000 requests. About how many test requests are required to observe it with a probability of 95%? What would a test with 1,000 requests probably show?
4.  A new chip costs 40% less per hour and performs 75% of the work. The port costs 6 million. How large is the saving, and from which spending does the port pay?

**Diagnose**

5.  A kernel was translated for an AMD GPU. It passes a test in which 20 threads of each warp are active, and produces incorrect results in use. Which cause do you suspect, and how do you test it?
6.  A new chip reaches 47% of its peak rate in a matrix product. Its highest clock frequency is 2,100 MHz, and under load it runs at 1,100 MHz. Should the team optimise the kernel?

**Decide**

7.  A team evaluates a model with 1,000 questions on both chips. The new one is 0.4 points worse, and 4% of the results changed. The margin was half a point. Apply the four steps of §4. May the team state that the new chip is as good as the old one? How many questions would demonstrate it, if the chips are in fact equal?
8.  A model is trained several times on each of two chips. The standard deviation between runs is 0.5 points, the margin is 1 point, and 10% of the results change between two training runs. How many runs on each chip are required with 2,000 questions, and how many with 10,000?
9.  A company reports “full parity” of its new chip with another one, for one model on eight accelerators. You plan to train a different model on 1,000. What do you ask before you rely on the report?

Answers

1.  Very small rounding differences occasionally change one token in a long answer, and everything after it. The new answer is different, but on average neither better nor worse.
2.  The computation is divided among more accelerators and becomes shorter, whereas the communication does not. On 500 accelerators the network can dominate, and it may be slower on the new platform.
3.  Three times 2,000, or about 6,000. A test with 1,000 requests misses the fault in 61% of cases, so it would probably show nothing.
4.  The same work costs 0.60 ÷ 0.75 = 0.80 of the old amount. The saving is 20%, and the port pays from 6 ÷ 0.20 = 30 million, if the old spending actually ends.
5.  The kernel probably still assumes warps of 32 threads, whereas these GPUs use 64. Test it with all 64 threads of a warp active.
6.  Hardly. The clock frequency alone limits the chip to 1,100 ÷ 2,100 = 52% of the peak rate. The kernel reaches 0.47 ÷ 0.52, or about 90% of the attainable rate at this frequency. Examine power, cooling, and clock settings first, or accept the speed and calculate again whether the port pays.
7.  No. The standard error is √(0.04 ÷ 1,000) = 0.63 points. The true loss could be as large as 0.4 + 1.64 × 0.63 = 1.4 points. The test demonstrates neither a loss nor equal quality. If the chips are in fact equal, about 8.56 × 0.04 ÷ 0.005² = 13,700 questions are required. If the new one is truly 0.4 points worse, only 0.1 points of the margin remain, and 25 times as many are required, about 340,000. The team may then prefer to decide whether the loss is acceptable.
8.  The variation between runs contributes 2 × 0.005² = 0.00005. With 2,000 questions, the changed results contribute 0.10 ÷ 2,000 = 0.00005. This yields 8.56 × 0.0001 ÷ 0.01² = 8.6, so 9 runs. With 10,000 questions it is 8.56 × 0.00006 ÷ 0.01² = 5.1, so 6 runs.
9.  What was compared, quality or speed, and within which margin? Which software ran on the other chip, and was it optimised equally? How fast is the communication between servers? Then evaluate your own model, and measure the step time at two or three sizes.

## 10. Limits of the evidence

**In short.** Differences between chips have been measured carefully, but mostly with small models on older chips. Speeds are reported mainly by the companies that sell or use the chips. We found no public evidence that a large model trained on one platform equals one trained on another.

The method of this lecture rests on elementary statistics and arithmetic. The facts about particular chips are less certain, for three reasons.

- **Small models.** The most careful comparison of results used models with a few billion parameters on two chips that are no longer new, without the KV cache that production services use [Fuadi et al. 2026, B.1 Setup]. Whether larger models or 4-bit formats behave in the same way has to be measured.
- **Interested sources.** In MLPerf the companies measure their own systems under common rules. The reports in §6 follow no such rules. The chips in the round used here were made by three vendors, NVIDIA, AMD, and Google [MLPerf Training v6.1: Bigger Clusters, Broader Hardware, System details, ‘Accelerators’], so Amazon’s Trainium was not among them, and we have no measured speed for it.
- **One direction.** All porting guides that we found describe the direction from NVIDIA to another vendor. The opposite direction may involve other difficulties.

**To remember.** Measure quality and speed with your own model. Results were compared carefully only on small models, and speeds are mostly reported by the companies.

## Further reading

- *Measuring and Reducing Cross-Vendor Mismatch in Language Models* (2026): the study behind §3, with differences in logits, answers, and scores (Fuadi et al. 2026).
- *Training Foundation Models on a Full-Stack AMD Platform* (2025): Zyphra’s report, the most detailed account of training on a new platform among our sources (Anthony et al. 2025).
- MLCommons, *MLPerf Training v6.1* (2026): results, with explanations of scaling and number formats (MLPerf Training v6.1: Bigger Clusters, Broader Hardware).
- Two practical guides by vendors: AMD on porting programs from CUDA (Porting CUDA code to HIP), and Google on models for TPUs (TPU Model Design Considerations and Optimization Guide).
- Anthropic, *A postmortem of three recent issues* (2025): faults on platforms in production, and why the evaluations missed them (Anthropic 2025, postmortem).

## References

- [RFC] Making torch.compile Truly Hardware-Agnostic: A Full-S. [RFC] Making torch.compile Truly Hardware-Agnostic: A Full-Stack Audit & Decoupling Roadmap for torch.accelerator and PrivateUse1 Backends (pytorch/pytorch #208566). https://github.com/pytorch/pytorch/issues/208566
- [RFC]: Model Runner V2 Pluggable Design (vllm-project/vllm #. [RFC]: Model Runner V2 Pluggable Design (vllm-project/vllm #51212). https://github.com/vllm-project/vllm/issues/51212
- Ambati and Diep 2025. AMD MI300X GPU Performance Analysis. https://arxiv.org/abs/2510.27583
- Anthony et al. 2025. Training Foundation Models on a Full-Stack AMD Platform: Compute, Networking, and System Design. https://arxiv.org/abs/2511.17127
- Anthropic 2025, postmortem. A postmortem of three recent issues. https://www.anthropic.com/research/a-postmortem-of-three-recent-issues
- Anthropic 2026, Amazon agreement. Anthropic and Amazon expand compute collaboration. https://www.anthropic.com/news/anthropic-amazon-compute
- ATOM model operations guide. ATOM model operations guide. https://rocm.docs.amd.com/projects/atom/en/latest/model_ops_guide.html
- Four MTIA Chips in Two Years: Scaling AI Experiences for Bil. Four MTIA Chips in Two Years: Scaling AI Experiences for Billions. https://ai.meta.com/blog/meta-mtia-scale-ai-chips-for-billions/
- Fuadi et al. 2026. Measuring and Reducing Cross-Vendor Mismatch in Language Models. https://arxiv.org/abs/2610.05458
- Georgiou 2026. Architecture-Aware LLM Inference Optimization on AMD Instinct GPUs: A Comprehensive Benchmark and Deployment Study. https://arxiv.org/abs/2603.10031
- GLM-5 Team 2026. GLM-5: from Vibe Coding to Agentic Engineering. https://arxiv.org/abs/2602.15763
- HIP API 7.0 changes. HIP API 7.0 changes. https://rocm.docs.amd.com/projects/HIP/en/latest/hip-7-changes.html
- Huawei 2026 (openPangu-2.0). openPangu-2.0: Towards Reliable and Efficient Agentic Reasoning. https://huggingface.co/openpangu/openPangu-2.0-Pro/blob/main/openPangu-2.0%20Tech%20Report.pdf
- Introducing TorchTPU. Introducing TorchTPU. https://pytorch.org/blog/introducing-torchtpu/
- Jalapeño’s first results show industry-leading speed and eff. Jalapeño’s first results show industry-leading speed and efficiency in AI inference. https://openai.com/index/jalapeno-first-results/
- Jouppi et al. 2026. Google's Training Supercomputers from TPU v2 to Ironwood: Architectural Stability, Scale, Resilience, Power Efficiency, and Sustainability Across Five Generations. https://arxiv.org/abs/2606.15870
- Kim et al. 2026d. HetCCL: Efficient LLM Training on Heterogeneous Vendor GPUs. https://arxiv.org/abs/2601.22585
- Kim et al. 2026h. Not All Dot Products Are Equal: The Hidden MMA Arithmetic Design Space Drives Cross-Architecture LLM Inference Gaps. https://arxiv.org/abs/2612.26952
- Liu et al. 2026h. LePallas: Lean-Assisted Formal Verification of TPU Pallas Kernels. https://arxiv.org/abs/2612.14168
- Matrix Core Programming on AMD CDNA™3 and CDNA™4 architectur. Matrix Core Programming on AMD CDNA™3 and CDNA™4 architecture. https://rocm.blogs.amd.com/software-tools-optimization/matrix-cores-cdna/README.html
- Meta and NVIDIA Accelerate a Muse Spark Open Pretraining Wor. Meta and NVIDIA Accelerate a Muse Spark Open Pretraining Workload 4× on Vera Rubin NVL72 with TorchTitan. https://pytorch.org/blog/meta-and-nvidia-accelerate-a-muse-spark-open-pretraining-workload-4x-on-vera-rubin-nvl72-with-torchtitan/
- MLPerf Training v6.1: Bigger Clusters, Broader Hardware. MLPerf Training v6.1: Bigger Clusters, Broader Hardware. https://mlcommons.org/2026/11/mlperf-training-v6-1-insights/
- Neuron Rounding Modes. Neuron Rounding Modes. https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-features/rounding-modes.html
- Oliaro et al. 2026. Ask, Don't Equip: Question-Driven Coding Agents for Deep Kernel Optimization. https://arxiv.org/abs/2611.03517
- OpenAI status page, February 2024. . https://status.openai.com/incidents/ssg8fh7sfyz3
- Pallas Design. Pallas Design. https://docs.jax.dev/en/latest/pallas/design/design.html
- Porting CUDA code to HIP. Porting CUDA code to HIP. https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_porting_guide.html
- Rhyner et al. 2026. CertiSum: Bitwise-Identical MXFP4 Training Across Platforms and Parallelism Layouts. https://arxiv.org/abs/2611.21584
- Scaling LLM Inference: Innovations in Tensor Parallelism, Co. Scaling LLM Inference: Innovations in Tensor Parallelism, Context Parallelism, and Expert Parallelism. https://engineering.fb.com/2025/10/17/ai-research/scaling-llm-inference-innovations-tensor-parallelism-context-parallelism-expert-parallelism/
- Shi 2026. Beyond atol and rtol: Sound Test Oracles for Low-Precision GPU Kernels. https://arxiv.org/abs/2610.38983
- Team et al. 2026c. Beam Model Technical Report. https://arxiv.org/abs/2611.26358
- Technical Deep Dive into AMD MLPerf Training v6.1 Results. Technical Deep Dive into AMD MLPerf Training v6.1 Results. https://rocm.blogs.amd.com/artificial-intelligence/mlperf-training-v6.1/README.html
- TPU Model Design Considerations and Optimization Guide. TPU Model Design Considerations and Optimization Guide. https://developers.googleblog.com/tpu-model-design-considerations-and-optimization-guide/
- UEP: Portable Expert-Parallel Communication. UEP: Portable Expert-Parallel Communication. https://www.usenix.org/system/files/osdi26-mao-ziming-uep.pdf
- vLLM 2026, zero mismatch across GPUs. Toward Zero-Mismatch RL on Any Mix of NVIDIA GPUs. https://vllm.ai/blog/2026-12-18-zero-mismatch-gb200-h200-deepseek-v41
- Wang et al. 2026q. Bit-Level Characterization of Matrix Arithmetic in Google TPUs and AWS Trainium3. https://arxiv.org/abs/2612.33741
- Washbourne et al. 2026. ZAYA1-8B Technical Report. https://arxiv.org/abs/2605.05365
- Xie et al. 2025b. Bit-Accurate Modeling of GPU Matrix Multiply-Accumulate Units: Demystifying Numerical Discrepancy and Accuracy. https://arxiv.org/abs/2511.10909
- Zadouri et al. 2026. FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling. https://arxiv.org/abs/2603.05451
