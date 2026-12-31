# The software stack

Source: https://xserban.github.io/folia/frontier-systems/posts/f1-3-software-stack/ · Version 0.28 (2026-12-27) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [NVIDIA 2022, Hopper architecture post, NVIDIA H100 GPU architecture in-depth], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture follows a line of Python through the levels of software that translate it for the chip. It shows where overhead arises on the way, and how to identify the level that limits performance. The lecture builds on Lectures 1.1 and 1.2.*

## Introduction

A language model can be written in a few hundred lines of Python, but an accelerator cannot execute Python. Several levels of software translate the program step by step into instructions that the chip can execute.

Lecture 1.1 estimates the minimum time of a step, and Lecture 1.2 describes the machine that executes it. Lecture 0.2 shows where these levels stand among the systems of a stack. This lecture explains the function of each level in between, where overhead arises, and how to identify the level that limits performance.

This matters for two reasons. First, the loss can be large although every component works correctly. In one measured case, the same model on the same machine generated its answers twice as fast after a change in the software alone (§2). Second, the remedy depends on the level. Faster kernels, the programs that run on the chip, do not help a chip that is idle because its next task has not arrived.

**Outline.** The background explains how the CPU and the accelerator divide the work, and which units of work pass between them. §1 follows one line of Python through all levels. §2 treats the launch of kernels on the GPU, and §3 the fusion of several operators into one kernel. §4 examines a single kernel, §5 models that are partitioned over many accelerators, and §6 the programs that operate a whole service or training loop. §7 combines these results into a method for identifying the limiting level and for deciding what to optimise first.

**To remember.** If a model runs slowly, identify the level of software at which the time is lost before optimising any of them.

## Background

**In short.** The CPU executes the Python program and launches the computations, and the accelerator performs them. The accelerator receives kernels, small programs that many threads execute in parallel. The running example is one part of a model with 70 billion parameters. Its tensors are large in training and very small in inference.

The background introduces the two kinds of processor in a server, the units of work that pass between them, and the running example.

### Two processors

A server for large models contains two kinds of processor. The first is the *CPU*, the general-purpose processor of every computer. It is suited to long sequences of different instructions, such as a Python program. It belongs to the *host*, the server around the accelerators that Lecture 1.2 describes. The second kind is the *accelerator*, which performs a very large number of similar computations in parallel. Most accelerators in this lecture are GPUs. Google’s TPUs are another type.

The two divide the work. The Python program runs on the CPU from its first line to its last. When it reaches a computation on large arrays of numbers, called *tensors*, the CPU passes this computation to the accelerator. The data already reside in the main memory of the accelerator, the HBM of Lecture 1.1.

**To remember.** The CPU launches the computations and the accelerator performs them, so a slow step can have its cause in either.

### Operators, kernels, and threads

An operator is one mathematical operation of the model, for example the product of two matrices. A kernel is a program for the accelerator that implements an operator. The same operator can have many kernels, written for different chips and sizes. The request of the CPU that the accelerator execute a kernel is called a *kernel launch*.

A kernel is written from the point of view of a single *thread*. A thread is one sequence of instructions, and a GPU executes many thousands of them in parallel. All execute the same kernel, but each has its own index, which determines its part of the work. The kernel below adds two arrays of numbers. It is written in CUDA C++, the language of NVIDIA’s GPUs, after an example in the slides of a Harvard course (Harvard CS2680 2026, lecture 10 slides).

``` sourceCode
__global__ void add(const float* a, const float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // my index among all threads
    if (i < n) out[i] = a[i] + b[i];                 // one thread adds one pair
}
```

The kernel contains no loop over the array. For one million pairs, the CPU launches it with one million threads. They are divided into thread groups, whose size the programmer chooses. With 256 threads in each there are 3,907 groups. The last one is not full, so the condition `if (i < n)` prevents its surplus threads from reading beyond the end of the arrays. The GPU distributes the groups over its *compute units*, the parts of the chip that work independently. An H100, here always in the SXM5 version, has 132 [NVIDIA 2022, Hopper architecture post, NVIDIA H100 GPU architecture in-depth] of these, so each processes about 30 thread groups. The threads of one group share a small and fast memory on the chip.

> **Calculation.** Thread groups for one million elements: 1,000,000 ÷ 256 = 3,906.25, so 3,907 groups

A typical kernel reads its inputs from the main memory, computes, and writes the result back. Here the computation is a single addition for each pair, so memory access accounts for almost all the time. A large matrix product is the opposite case, because each element is used many times.

**To remember.** An operator is a mathematical step of the model, and a kernel is a program that implements it with many threads in parallel.

### The running example

The lecture uses the model of Lecture 1.1, with 70 billion parameters in 80 identical layers. Its parameters are stored in 2 bytes each, and it runs on H100 GPUs. We follow the *feed-forward part* of one layer. It consists of two large matrix products with small operators between them. The first product expands the vector of each token from 8,192 elements to 28,672, and the second projects it back. (Many models of this kind have a third product, called a gate, which is omitted here.)

The same part is executed in training and in inference. In training it receives a sequence of 4,096 tokens at once. In inference, when the model generates text, it receives one new token from each of 8 conversations. The tensor between the two products then has 117 million elements in the first case and about 230,000 in the second.

> **Calculation.** Size of the tensor between the two products: Training: 4,096 tokens × 28,672 = 117,440,512 elements, × 2 bytes = 235 MB; Inference: 8 tokens × 28,672 = 229,376 elements, × 2 bytes = 459 kB; 4,096 ÷ 8 = 512

**To remember.** The same operator has large tensors in training and very small ones in inference, so estimate the two cases separately.

## 1. The levels of the stack

**In short.** A line of Python passes through several levels: the framework, often a compiler, a library of kernels, and the queue from which the GPU takes its work. Each level makes its own decisions, and each can waste the performance that the level below it achieves. The levels are tested together, so their versions have to be recorded and changed together.

A single line of Python that operates on tensors specifies neither a kernel nor a thread nor a location in memory. This section follows one line to the chip and identifies the component that makes each decision.

### From one line of Python to the chip

The feed-forward part of the running example can be written as `y = down(act(up(x)))`. The product `up` expands the tensor `x`, the *activation function* `act` is applied to every element, and the product `down` projects the result back. Figure 1 shows how this line is translated.

**Figure 1.** One line of Python becomes more detailed at each level, until many threads on the GPU execute it. In eager execution its seven operators become seven kernels, and each is launched separately. *Try:* choose “Compiled”. The compiler fuses the five elementwise operators, the two matrix products remain, and three kernels are left. *Simplified:* the activation function is assumed to consist of five elementwise operators, each operator requires one kernel, the feed-forward part has no gate, and the width of the pieces does not represent their duration.

**The framework** translates the line into operators. PyTorch and JAX are the two frameworks in this lecture. The two products are one operator each. For the activation function we assume five *elementwise* operators, each of which applies one simple operation to every element independently, such as adding one. (A framework may also offer the whole function as one operator.) In training the framework also generates the operators of the backward pass, which the programmer usually does not write.

**A compiler** may follow. It records the operators as a *graph*, which states which operator uses the result of which other, and can fuse some of them into one kernel. In PyTorch this level is optional. By default each operator is executed as soon as Python reaches it, which is called eager execution, and no graph is recorded.

**Kernels** implement the operators. For a matrix product the kernel usually comes from a library of the chip’s vendor, whereas for fused operators the compiler generates one. The example requires seven kernels in eager execution and three when compiled.

**The queue** receives one launch for each kernel. Two programs from the vendor stand between Python and the queue. The *runtime* is the library that a program calls to launch a kernel or to allocate memory. The *driver* is the part of the operating system that passes these requests to the chip. NVIDIA calls its runtime, together with the language and tools around it, *CUDA*.

**The threads** perform the computation. The GPU takes a kernel from the queue, distributes its thread groups over the compute units, and executes them. The threads read their inputs, compute, and write the results.

None of these levels changes the mathematics, apart from small differences in rounding. They differ in how efficiently they use the chip.

**To remember.** Each level translates a request into a more detailed one. The number of kernels that the CPU has to launch depends on whether a compiler is used.

### What each level decides

The levels differ in the information available to them. A compiler sees many operators but usually not how a single thread moves its data. The author of a kernel controls the threads but does not know which operators precede and follow. Each level can therefore make only certain decisions, and each leaves some to the programmer. The first four rows of the table are the levels between Python and the threads in Figure 1. The last two stand above them (§5 and §6).

| Level                           | What it decides                                                 | What is left to the programmer                                 |
|:--------------------------------|:----------------------------------------------------------------|:---------------------------------------------------------------|
| Framework (operators)           | which operators a line of Python becomes                        | how the model is written                                       |
| Compiler (graph)                | which operators are fused into one kernel                       | which parts are compiled                                       |
| Library or own kernel (kernels) | how data move on the chip, and which threads perform which task | which kernel is used                                           |
| Runtime (queue)                 | how a kernel is launched, and which memory is allocated to it   | how many kernels are launched, and how large they are          |
| Programs for many accelerators  | when accelerators communicate                                   | the plan by which the model is partitioned                     |
| Serving and training programs   | which requests or tasks run together                            | the objectives, for example the permitted latency of an answer |

A highly optimised kernel is of little use if the CPU cannot launch it in time. The converse also holds: if a kernel uses only half of the chip’s performance, no level above it can recover the other half.

**To remember.** A level can waste the performance that the level below it achieves, so a fast kernel alone does not make a step fast.

Names of tools at each level

The table names tools at each level for the chips of NVIDIA, AMD, and Google. It lists some that often appear in reports of 2025 and 2026 and is not complete.

| Level                              | NVIDIA                                                                                                        | AMD                                                                                                                                     | Google                                                                                                           |
|:-----------------------------------|:--------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------|
| Framework                          | PyTorch, JAX                                                                                                  | PyTorch [AI Chips Compared 2026: B200, H200, MI355X, Gaudi 3, TPU, Tr, Metric family 6: software stack], JAX                            | JAX, and PyTorch through TorchTPU [Introducing TorchTPU, TL;DR]                                                  |
| Compiler                           | torch.compile, XLA                                                                                            | torch.compile, XLA                                                                                                                      | XLA [Introducing TorchTPU, Introducing TorchTPU]                                                                 |
| Kernel libraries                   | cuBLAS, cuDNN [AI Chips Compared 2026: B200, H200, MI355X, Gaudi 3, TPU, Tr, Metric family 6: software stack] | rocBLAS, MIOpen [AI Chips Compared 2026: B200, H200, MI355X, Gaudi 3, TPU, Tr, Metric family 6: software stack]                         | generated by XLA [AI Chips Compared 2026: B200, H200, MI355X, Gaudi 3, TPU, Tr, Metric family 6: software stack] |
| Kernel programming                 | CUDA C++, and the tools in the box of §4                                                                      | HIP [Porting CUDA code to HIP, Porting CUDA code to HIP], which closely mirrors CUDA [Porting CUDA code to HIP, Porting a CUDA project] | Pallas [Pallas Design, Introduction]                                                                             |
| Communication between accelerators | NCCL                                                                                                          | RCCL, built as a fork of NCCL [Ambati and Diep 2025, 4.1. Benchmarking Methodology]                                                     | handled by XLA [AI Chips Compared 2026: B200, H200, MI355X, Gaudi 3, TPU, Tr, Metric family 6: software stack]   |

The entries with a coloured underline rest on documentation of AMD (Porting CUDA code to HIP), of the JAX project (Pallas Design), and of the developers of TorchTPU (Introducing TorchTPU), on a comparison of accelerators by a software company (AI Chips Compared 2026: B200, H200, MI355X, Gaudi 3, TPU, Tr), and on a study of AMD’s MI300X (Ambati and Diep 2025). The other entries are general knowledge. Lecture 1.6 §2 describes what changes when a program is ported from one column to another.

**To remember.** On another vendor’s chip the framework can often be retained, but the kernel libraries and the communication between accelerators are different.

### Versions that have to be compatible

The levels of the stack work only in certain combinations of versions. The framework was built for a particular version of the runtime, and the runtime requires a sufficiently recent driver. A program can therefore fail although its code has not changed. A study of 849 issues reported by users of three frameworks for distributed training [Ma et al. 2025c, Abstract], that is, training on many accelerators, found that 24.7% [Ma et al. 2025c, 3.1. Symptoms (RQ1)] arose when software was installed or loaded. Of these, 39.5% [Ma et al. 2025c, 3.2. Root Causes (RQ2), ‘3.2.1. Issues in Package Build & Import’] were caused by incompatible versions or incorrectly specified requirements.

A new version can also introduce a *regression*: it runs without an error but is slower, or requires more memory. The versions of all levels are therefore recorded with every run, and a new set is tested as a whole before it replaces the old one.

**To remember.** The levels are tested as a set, so record and change them as a set.

## 2. Launching kernels on the GPU

**In short.** The CPU places kernels in a queue, and the GPU executes them in order. Each launch costs the CPU a few microseconds. Long kernels hide this launch overhead, also for short kernels that follow them. If a layer has many launches and little to read, or if the program waits for a value, the queue runs empty and the GPU is idle. An estimate compares the two times, and a profile of a real step decides. The same software also allocates the memory of the GPU, and memory that is free cannot always be used.

Every kernel has to be launched by the CPU before the GPU can execute it. If the launches are too slow, the GPU is idle although its kernels are fast. The loss is difficult to see in the code, because every line is correct.

### A queue of kernels

If the CPU waited for each kernel to finish before launching the next, one of the two processors would always be idle. Launches are therefore *asynchronous*: the CPU does not wait for the kernel to finish [Harvard CS2680 2026, lecture 10 slides, Launch is asynchronously]. It places a kernel in a queue and proceeds at once to its next line, while the GPU executes the kernels in the same order. A GPU can have several such queues, which CUDA calls *streams*. Programs often use one for computation and others for communication with other GPUs.

The kernels that wait in the queue are the *lead* of the CPU. A long kernel builds up this lead, because the CPU can launch many others while it runs, whereas short kernels consume it. As the team behind the training software Olmo-core states, large matrix products build this lead, and many short launches consume it [Tao et al. 2026, Section 8.1 The CPU Must Stay Ahead of the GPU]. Figure 2 shows the same short kernels with and without a long one before them.

**Figure 2.** The GPU remains busy as long as the CPU is ahead. After a kernel of 25 µs, five kernels of 2 µs follow without a gap, because the CPU has launched them while the long one was running. With six kernels of 2 µs and no long one, the GPU is idle for 15 of 27 µs, counted from the start of the first. *Try:* increase the duration of the short kernels until the gaps disappear, at 5 µs. Then let the program wait for a value, and even the first case has a gap. *Simplified:* the times are an example. Each launch is assumed to take 5 µs, the value is returned without delay, and the GPU needs no time between two kernels.

**To remember.** The GPU remains busy as long as the CPU is ahead. Pay attention to long sequences of short kernels.

### When launching takes longer than the work

The lead built up during a long kernel also covers the short ones after it. Over many layers, the total time is therefore decisive. For one layer in a long sequence of equal layers, we estimate the time as the larger of two values, the time to launch all its kernels and the time that the GPU requires to execute them:

$$
T = \max\left( k\,t_0,\; \frac{Q}{B} + t_x \right).
$$

Here $k$ is the number of kernels and $t_0$ the launch overhead, the CPU time for one launch. $Q$ is the number of bytes that the layer reads, $B$ the memory bandwidth, and $t_x$ the time for communication with other GPUs. The time for arithmetic is omitted, because it is short in inference (see Lecture 1.1 §2). If the first term is larger, the layer is *CPU-bound*, that is, limited by the launches. If the second is larger, it is *GPU-bound*.

**The launch overhead.** The texts read for this lecture give only its order of magnitude. NVIDIA’s report on its training software Megatron Core states several microseconds [Yan et al. 2026a, 4.3. Breaking the Compute Efficiency Wall, ‘4.3.6. CUDA Graphs: Eliminating Host Overhead’], and adds that Python and the framework contribute further overhead. The slides of a Harvard course give a few microseconds [Harvard CS2680 2026, lecture 10 slides, Problem]. **All examples of this lecture assume 5 µs.** This value is not measured.

**First case: a small model.** A model with about 1 billion parameters in 16 layers generates text for one user on one H100.

1.  **Bytes.** One layer has 1 billion ÷ 16 parameters of 2 bytes, or 125 MB. The KV cache of one user is small and is neglected.
2.  **Memory bandwidth.** The peak is 3.35 TB/s [Shah et al. 2024, Table 1], but real programs remain below it. For such a model, a single kernel written for this purpose achieved 78% of it [Harvard CS2680 2026, lecture 10 slides, Problem], or 2.6 TB/s. We use this value.
3.  **GPU time.** Reading 125 MB takes 48 µs. There is no communication.
4.  **Launches.** In 48 µs the CPU can launch 9 kernels. [Calculation: One layer of the small model: 1 billion ÷ 16 layers × 2 bytes = 125 MB; 125 MB ÷ 2.6 TB/s = 48 µs; 48 µs ÷ 5 µs = 9.6, so 9 kernels]

The slides count about 7 kernels for each layer [Harvard CS2680 2026, lecture 10 slides, Problem] when such a model generates text. Launched one by one, they take 35 µs, so the layer is GPU-bound, with a small margin. In eager execution there are more kernels. We found no count for this case and assume 20. The launches then take 100 µs, and if nothing else is counted, the GPU is idle for about half of the time. Even with twice the memory bandwidth, the layer would still take 100 µs.

> **Calculation.** Launches in the small model: 7 kernels: 7 × 5 = 35 µs; 20 kernels: 20 × 5 = 100 µs, of which the GPU is busy for 48 and idle for 52

**Second case: the running example.** The model with 70 billion parameters is partitioned over 8 GPUs and generates text for 8 conversations, each with 4,096 earlier tokens.

1.  **Bytes.** Each GPU reads an eighth of the weights of a layer, 219 MB. Its share of the KV cache is 17 MB. This holds for conversations of this length in a model with 8 key-value heads.
2.  **Reading.** At 2.6 TB/s, the 236 MB take 91 µs.
3.  **Communication.** Each layer requires two all-reduces, operations that sum partial results over all GPUs (§5). On servers with newer GPUs, even an all-gather of 1 KiB, which collects data without summing them, took 12 to 18 µs [He et al. 2026d, IV-B Microbenchmarks, ‘IV-B 2 AllGather Bandwidth and Latency’]. We assume 15 µs for each, 30 µs in all.
4.  **Launches.** The GPU is busy for 121 µs, in which the CPU can launch 24 kernels. [Calculation: One layer of the running example on one of 8 GPUs: Weights: 70 billion ÷ 80 layers × 2 bytes ÷ 8 GPUs = 219 MB; KV cache: 8 conversations × 4,096 tokens × 4,096 bytes ÷ 8 GPUs = 17 MB; Reading: 236 MB ÷ 2.6 TB/s = 91 µs; With two all-reduces: 91 + 2 × 15 = 121 µs; 121 µs ÷ 5 µs = 24 kernels]

With 20 kernels, the large model is thus close to the limit but still GPU-bound. A launch overhead of slightly more than 6 µs would make it CPU-bound. The more work each kernel contains, the less its launch matters.

**What the estimate cannot decide.** With a launch overhead of 2 µs, 20 kernels would cause no loss even in the small model, whereas with 10 µs they would slow down both. The estimate also omits the short pause between two kernels on the GPU. The slides report that two serving programs achieved only about half of the memory bandwidth [Harvard CS2680 2026, lecture 10 slides, Problem] with the small model for this reason. At that rate, a layer takes 75 µs and not 48, which is about 4 µs more for each of the 7 kernels. With 20 kernels, such pauses could cost as much as the launches or more. Reducing the number of kernels lowers both costs.

> **Calculation.** The same limits for other launch overheads: 2 µs: 24 kernels in the small model, 60 in the large one; 10 µs: 4 and 12

**To remember.** Many launches with little work for each leave the GPU idle. Estimate both times, and profile a real step to determine which is longer (§7).

#### The execution time of a queue (research level)

The formula above adds up all kernels of a layer. For a short program their order matters too. The CPU has launched kernel $i$ after $i\,t_0$. Let $d_i$ be the time that the GPU requires to execute it. If the CPU never waits, $n$ kernels end at

$$
T = \max_{1 \le i \le n}\Bigl(i\,t_0 + \sum_{j \ge i} d_j\Bigr).
$$

To derive this, consider the last kernel before which the GPU was idle. It began when its launch was complete, after $i\,t_0$, and from then on the GPU executed this kernel and all later ones without a pause. No other kernel can yield a longer time, so the maximum is the correct value.

**Example.** Three kernels take 5 µs each to launch. One runs for 20 µs and two for 1 µs. If the long kernel comes first, the short ones are launched while it runs, and the program ends after 27 µs. If it comes last, the GPU is idle before every kernel, and the program takes 35 µs. For many identical layers in sequence this difference disappears, because each long kernel precedes the short ones of the next layer.

**To remember.** In a short program, a long kernel at the beginning hides the launches of those that follow.

### Synchronisation: results that the program waits for

The CPU can run ahead only while it does not need any result. Some lines of a program, however, request one:

``` sourceCode
if loss.item() > limit:      # Python waits here until the GPU has finished
    stop_training()
```

When Python reaches this line, the kernels that compute `loss` are still in the queue. Python cannot evaluate the condition without the value, so the CPU waits until the GPU has executed everything before it. Such a point is called a *synchronisation*. When the value arrives, the CPU has to rebuild its lead [Tao et al. 2026, Section 8.4 Device-to-Host Synchronization Drains the Queue].

Other operations synchronise less visibly: printing a value from the GPU, copying a tensor to the CPU and using it there, or determining which elements of a tensor are not zero. One such line in each layer of the running example stops the CPU 80 times in a step.

The remedy is to synchronise less often. The loss, for example, can be accumulated on the GPU and read every hundred steps.

**To remember.** Each time Python requires a value from the GPU, the lead is lost. Read such values rarely.

### CUDA graphs: recorded sequences of kernels

A training or serving program repeats the same step thousands of times. The sequence of its kernels can be recorded once and then replayed with a single launch. On NVIDIA GPUs such a recording is called a CUDA graph. It is distinct from the graph of the compiler in §1. The GPU still executes every kernel in turn, and only the launch overhead decreases.

A CUDA graph therefore helps where the program is CPU-bound. In one system for reinforcement learning, generating answers with a model of 7 billion parameters took 16.3 s with CUDA graphs and 34.5 s without [Mei et al. 2024, Table 6], a factor of 2.1. More than half of the time had thus been overhead that a recording avoids: Python, the framework, and the launches themselves. Where kernels are long, the speedup is smaller.

> **Calculation.** Speedup from CUDA graphs in one case: 34.5 s ÷ 16.3 s = 2.1

The recording contains the sizes and the memory addresses of all data, so all shapes must be fixed in advance [Yan et al. 2026a, 4.3. Breaking the Compute Efficiency Wall, ‘4.3.6. CUDA Graphs: Eliminating Host Overhead’], and the data must reside at the same addresses each time. A server, however, processes a varying number of conversations. One solution is to record several batch sizes and to pad each batch to the next larger one. Lecture 7.1 §5 describes how serving programs do this.

**To remember.** A CUDA graph removes most of the launch overhead, but it requires fixed shapes and addresses.

### Management of GPU memory

A kernel also requires memory for its results, which the runtime allocates. Each allocation takes time, so frameworks such as PyTorch use a *caching allocator*, which retains the memory it has obtained, splits it into blocks, and reuses them itself [Zhao et al. 2023, 3.4. Memory Management, ‘3.4.1. How Does PyTorch Caching Allocator Affect Memory’]. This is fast, but the free memory can become divided into many small blocks. If 10 GB are free in blocks of 1 GB, a tensor of 4 GB cannot be allocated. This is called fragmentation.

PyTorch also keeps a separate pool of memory for each stream. Memory in the pool of the communication stream cannot be used by the computation stream. An allocation can therefore fail although many gigabytes are free.

**To remember.** An allocation can fail although enough memory is free. Compare the allocated memory, which tensors use, with the reserved memory, which the framework retains.

A case of memory that could not be reused

In this case, free memory could not be used because it belonged to another stream. A European project prepared the training of a model with about a trillion parameters. After an upgrade of its software stack [EUROPA 2026, 1T MoE on JUPITER, De-fragging FSDPs Streams], memory allocations failed at first and had to be retried, although 25 to 30 GiB were free. The cause was the separate pool for each stream, since memory freed by one stream can be reused only by the same stream [EUROPA 2026, 1T MoE on JUPITER, De-fragging FSDPs Streams]. The communication streams held 20.9 GiB that the computation stream could not use. The team allocated these data from the pool of the main stream and modified its own communication code. The retries ceased, and throughput increased from 996 to 1,210 tokens per second for each GPU [EUROPA 2026, 1T MoE on JUPITER, De-fragging FSDPs Streams].

> **Calculation.** Throughput after the correction: 1,210 ÷ 996 = 1.21, or 21% more

**To remember.** If allocations fail although memory is free, determine which stream holds it.

## 3. Operator fusion

**In short.** Several elementwise operators can be fused into one kernel. For large tensors this reduces memory traffic, because the data pass through the main memory only once. For small tensors it reduces the number of launches, which matters only where the GPU is waiting for them. A compiler fuses what it can see together in one graph. Code that it cannot trace, or a change of shape, can cancel the speedup. Some fusions, such as the one for attention, require a different algorithm, which the usual rules of a compiler do not find.

Between the two matrix products of the running example stand elementwise operators, each with little to compute. In eager execution, each still reads and writes a whole tensor, and each has to be launched. One kernel can perform the work of all of them.

### Why fusion helps

If the first operator adds one to every element, its kernel reads the whole tensor from the main memory, adds, and writes the whole tensor back. If the second computes the exponential, its kernel reads the tensor again. A fused kernel reads each element once, applies all operations while it is on the chip, and writes only the final result. This is called operator fusion.

By §2, a layer is either GPU-bound or CPU-bound. Fusion helps in both cases, but by different mechanisms. We calculate with one GPU and its peak memory bandwidth.

**In training, it reduces memory traffic.** The tensor between the products occupies 235 MB. Each elementwise kernel reads and writes it once, 470 MB in 140 µs. Five kernels require about 700 µs, and the fused kernel 140. The factor of five is the best case. If the backward pass needs two of the intermediate results, the fused kernel has to write them as well, and the factor falls to 2.5. The matrix products remain unchanged, so the forward pass of the whole feed-forward part becomes about 12% shorter in the best case, and 9% if two results are kept.

> **Calculation.** Five elementwise operators in training: One kernel: 2 × 235 MB = 470 MB, or 140 µs at 3.35 TB/s; Separate: 5 × 140 = 701 µs; Fused: 140 µs

> **Calculation.** Keeping two intermediate results: One tensor read and three written: 4 × 235 MB = 940 MB, or 280 µs; 701 ÷ 280 = 2.5

> **Calculation.** The whole feed-forward part in training: One matrix product: 2 × 4,096 × 8,192 × 28,672 operations ÷ 989 TFLOP/s = 1,946 µs; Separate: 2 × 1,946 + 701 = 4,592 µs; Fused: 2 × 1,946 + 140 = 4,031 µs, or 12% less

**In inference with the running example, it saves almost nothing.** The tensor is very small, and the five kernels together require 1.4 µs. Their launches take 25 µs, but the GPU does not wait for them. The matrix product before them reads its weights for 140 µs, during which the CPU has launched them all. Fusion shortens the feed-forward part by about 1 of 290 µs.

> **Calculation.** The feed-forward part in inference, on one GPU: One elementwise kernel: 2 × 459 kB ÷ 3.35 TB/s = 0.27 µs, and five take 1.4 µs; One matrix product: 8,192 × 28,672 × 2 bytes = 470 MB, or 140 µs with its input and result; Launching two matrix products and five elementwise kernels: 7 × 5 = 35 µs, less than the first product takes; The whole part: 5 µs for the first launch + 2 × 140.4 + 1.4 = 287 µs; Saved: 1.4 − 0.3 = 1.1 µs of 287 µs

**Where the layer is CPU-bound, it saves launches.** The small model of §2, in eager execution with 20 kernels for each layer, required 100 µs. If five of them are fused into one, 16 remain, and the layer takes 80 µs.

> **Calculation.** Fusion in the small model, eager execution: 20 kernels: 20 × 5 = 100 µs; 20 − 5 + 1 = 16 kernels: 16 × 5 = 80 µs, still more than the 48 µs of GPU work

**Figure 3.** The time that five elementwise operators add to a layer, as five kernels and as one fused kernel. In training they add 701 µs of memory traffic as five kernels, and 140 as one. In inference with the running example they add almost nothing, because the long product before them hides their launches. A small model in eager execution is CPU-bound. There the five launches add 25 µs, and one launch 5. The first pair has its own scale. *Try:* change the launch overhead. Only the last pair changes. *Simplified:* the memory delivers its peak bandwidth of 3.35 TB/s, each launch is assumed to take 5 µs, and no intermediate result has to be kept.

**To remember.** Fusion reduces memory traffic for large tensors. For small ones it reduces launches, which matters only where the GPU is waiting for them.

A measured case: numbers in 8 bits

In this case, the speedup depended on whether elementwise operators were fused. The small training program nanochat was modified to multiply its matrices in 8 bits. This accelerates matrix products but adds elementwise operators that rescale the numbers. In 16 bits and with the compiler, the forward and backward pass of one feed-forward part took 4.79 ms [nanochat, experiment log, Results] on an H100. In 8 bits it took 4.55 ms with the compiler [nanochat, experiment log, Results] and 21.86 ms without it [nanochat, experiment log, Results]. The log of the project gives the reason: the rescaling operators were not fused [nanochat, experiment log, Results]. Without the compiler, the change would have made this part more than four times slower. The log does not give the time in 16 bits without the compiler, so part of this factor may have other causes. Even with it the speedup was small, and in full training this variant was slower than 16 bits [nanochat, experiment log, Results]. A simpler method of rescaling performed better.

> **Calculation.** The 8-bit feed-forward part without the compiler: 21.86 ms ÷ 4.79 ms = 4.6 times as long as in 16 bits with the compiler

**To remember.** If a change adds elementwise operators, verify that they are fused, and then measure the full training step.

### How a compiler captures the program

Python executes one line at a time and does not know the next one. To fuse operators, a compiler must see several of them before the first is executed. It therefore captures them in a computation graph. PyTorch and JAX do this in different ways.

**PyTorch** executes eagerly unless the programmer requests compilation. One line is sufficient:

``` sourceCode
layer = torch.compile(layer)   # captured and compiled when it is used for the first time
```

One component then extracts the operators from the Python program, and a second compiles the graph into fused kernels [Liang et al. 2024, Section 2.2 Optimizing training efficiencies, ‘2.2.2 Regional compilation to exploit torc…]. Code that cannot be captured is still executed eagerly. The training framework TorchTitan compiles each layer of the model separately [Liang et al. 2024, Section 2.2 Optimizing training efficiencies, ‘2.2.2 Regional compilation to exploit torc…]. Because all layers are identical in structure, the compilation is performed only once.

**JAX** usually compiles a larger part of the program at once. The programmer marks a function with `jax.jit`, often the whole training step. JAX traces the function, converts it into an intermediate representation, and passes this to the compiler XLA [MaxText documentation, architecture, Trusting the compiler]. During tracing the values are replaced by placeholders that have only a shape. XLA can then see all operators at once, and it also determines how data are laid out in memory and generates the kernels. This is the usual approach for Google’s TPUs. In return, an `if` that depends on a value has to be expressed with a function of JAX, since a placeholder has no value.

The speedup from a compiler depends on the rest of the step, and fusion is not its only source. In TorchTitan, compilation also reorders computation and communication [Liang et al. 2024, Section 2.2 Optimizing training efficiencies, ‘2.2.2 Regional compilation to exploit torc…]. In its authors’ tests, with the weights split over all GPUs, it increased the throughput of an 8B model by about 7% on 8 GPUs [Liang et al. 2024, Table 1] and by about 15% on 128 [Liang et al. 2024, Table 2].

**To remember.** A compiler can fuse only the operators that it sees together in one graph.

### Graph breaks and recompilation

A compiled program may be hardly faster than before, or take minutes for some of its steps. Two causes are common, and the log can reveal both.

**Graph breaks.** PyTorch’s compiler may encounter code that it cannot trace. It then compiles what it has captured so far, executes the unsupported code eagerly, and begins a new graph after it [PyTorch 2.16 torch.compile troubleshooting, Graph break]. This is a graph break. The result is correct, but operators on the two sides of the break cannot be fused. Typical causes are an `if` that depends on a value of the tensor, a call of `.item()`, or a printed message. The remedy is to move such code out of the compiled part.

**Recompilation.** The first graph is usually specialised to the shapes that the compiler observed [PyTorch 2.16 torch.compile troubleshooting, Dynamic Shapes]. If a tensor with another shape arrives, the compiler has to compile again. PyTorch then attempts by default to generate a program that accepts other sizes too, but this does not always succeed. A first compilation takes seconds to minutes for common models, and up to hours for large ones [PyTorch 2.16 torch.compile troubleshooting, Compile times], and later ones also cost time. JAX recompiles for each new shape. The remedy is to use few shapes, for example by padding all sequences to one of a few fixed lengths.

PyTorch can log each graph break and its reason [PyTorch 2.16 torch.compile troubleshooting, TORCHLOGS], and each recompilation with the assumption that failed [PyTorch 2.16 torch.compile troubleshooting, TORCHLOGS].

**To remember.** If a compiled program is slow, search the log for graph breaks and recompilations.

### Fusions that require a new algorithm

A compiler fuses operators by rules. It can determine, for example, that two elementwise operators may share one loop. For attention such rules were not sufficient.

Attention first computes a matrix with one score for each pair of tokens. A second operator, the softmax, normalises each row of this matrix into attention weights that sum to one. This requires the sum of the whole row, so it seems that the matrix must be completed first. For the running model and 4,096 tokens, the score matrix of one layer occupies 2.1 GB. Writing and reading it once costs 1.3 ms.

> **Calculation.** Table of scores for one layer: 64 heads × 4,096 × 4,096 × 2 bytes = 2.1 GB; Written once and read once: 4.3 GB ÷ 3.35 TB/s = 1.3 ms

Programs avoid storing this matrix (see Lecture 1.1 §3). FlashAttention, published in 2022, is one method. It processes a row block by block and maintains a running sum and the partial output, but not the attention weights. If the first block has the sum 2 and the second also 2, the output of the first block was normalised by 2 instead of 4. It is multiplied by the correction factor ½. (The example omits the shift by the largest score, which real programs also have to correct.) Rescaled in this way, the blocks add up to the correct result [Dao et al. 2022, Section 3.1 An Efficient Attention Algorithm With Tiling and Recomputation]. All steps then fit into one kernel [Dao et al. 2022, Section 3.1 An Efficient Attention Algorithm With Tiling and Recomputation], and the matrix is never written to the main memory. Lecture 3.4 §4 derives the correction.

The correction changes the algorithm and not only the order of its operations, so the usual fusion rules do not find it. Some compilers have since been extended with such transformations. The research compiler Neptune breaks a dependency on purpose and adds a correction term that restores the result [Neptune: Advanced ML Operator Fusion for Locality and Parall, Neptune: Advanced ML Operator Fusion for Locality and Parallelism on GPUs].

**To remember.** The usual rules cannot fuse an operator that requires the complete result of the preceding one. Attention required an algorithm that works block by block.

## 4. Inside a kernel

**In short.** Two kernels for the same operator can differ several-fold in performance. An efficient kernel divides its matrices into tiles and loads the next tile while it multiplies the current one. Which kernel is best depends on the shape of the matrices and on the chip. Libraries cover the common cases, tile languages make new kernels shorter to write, and existing kernels have to be tested and measured again on a new chip.

Fusion leaves the large matrix products unchanged, and in training they account for most of the work. If the GPU is busy all the time and the step is still slow, the cause may lie inside these kernels.

### Tiles and software pipelining

The matrix units are the parts of the chip that multiply matrices. The memory next to them is fast but small, and a matrix of the running example does not fit there. The kernel therefore divides it into *tiles*, square or rectangular submatrices of, say, 64 by 128 elements. It loads one tile of each input matrix, multiplies them, accumulates the result, and proceeds to the next pair. Lecture 1.2 §1 explains why this reuses each loaded element many times.

If the kernel loads a tile, then multiplies, then loads the next, the matrix units are idle during each load. This is the same loss as in §2, one level further down, and the remedy is similar. The kernel has several *buffers*, regions of the fast memory that hold tiles ready for use. The index of a thread determines its role: some threads load tiles into free buffers, while others keep the matrix units busy with a full one. In the words of the authors of the kernel library ThunderKittens, a second buffer can hide the latency of the memory [Spector et al. 2024, Section 3.2 Block parallelism with a generalized asynchronous template, ‘Programming abst…]. The method is known as software pipelining.

**Size of the effect.** The same authors measured one kernel for matrix products on an H100 and varied only the number of buffers. The matrices had 4,096 rows and columns. With one buffer it achieved 260 TFLOP/s, and with four 760 [Spector et al. 2024, Table 1], 2.9 times as much.

> **Calculation.** More buffers for tiles: 760 ÷ 260 = 2.9

**To remember.** An efficient kernel loads the next tile while it multiplies the current one.

The order of the tiles

The order in which tiles are multiplied determines how often they are read from the main memory. Many thread groups work concurrently on different tiles. Between them and the main memory lies a shared cache, the L2 cache. If concurrent thread groups need the same tiles, a tile is read from the main memory once and then served from this cache. If they need different tiles, each must be read again.

ThunderKittens’ authors multiplied two matrices of 16,384 by 16,384 elements on an H100 and varied only the order in which the thread groups were scheduled. In the better order the kernel achieved 805 TFLOP/s and read 982 GB/s from the main memory. In the other it achieved 392 and read 3,070 GB/s [Spector et al. 2024, Table 3]. The second value is close to the full memory bandwidth. The slower kernel was thus limited by memory traffic that the faster one avoided.

**To remember.** Thread groups that run concurrently should work on tiles that share data.

### One operator, two kernels

The best kernel for a matrix product depends on the shape of the matrices. By Lecture 1.1 §2, the product that expands the token vectors is compute-bound in training, with 4,096 tokens, and memory-bound in inference, with 8. The objective of the kernel changes accordingly. In training it has to keep the matrix units busy, with the methods described above. In inference the matrix units have little to do, and an efficient kernel reads the weights at the full memory bandwidth.

The same line of Python thus calls for two different kernels. A library may select between them by the shape of the matrices.

**To remember.** A kernel is efficient for a certain shape on a certain chip. Measure it with the shape and the chip that will be used.

### Libraries, tile languages, and hand-written kernels

The compiler generates kernels for fused elementwise operators (§3). For the large operators there are three sources, which differ in the effort they require.

**A library** is the first source. The vendor of a chip provides tested kernels for common operators. NVIDIA’s cuBLAS, for example, is a library for matrix products. It covers the common cases, but not a new operator.

**A tile language** is the second. The programmer specifies the operations on a tile: load, multiply, accumulate. A compiler then divides the work among the threads and arranges the overlap. TileLang is one example. Its authors compared their matrix product with the vendors’ libraries on four GPUs. It achieved between 0.97 and 1.10 times their performance [Wang et al. 2025a, 5.2. Experiments, ‘Matmul Performance’].

**A hand-written kernel** is the third. The programmer controls every thread group, usually in CUDA C++. ThunderKittens lies between the second and the third. It is a library of ready components for tiles inside CUDA C++, and with it a matrix product that can compete with cuBLAS required 40 lines [Spector et al. 2024, Section 4.1 TK enables simple and performant AI kernels, ‘Workhorse kernels for AI’].

A new kernel has to be tested, maintained, and often rewritten for the next chip. This effort is justified only if a measurement shows that the kernel accounts for a large fraction of the step and performs far below the limit of the hardware.

**To remember.** Use a library kernel first, and write one only where a measurement shows that the effort is justified.

Tools for writing kernels

The table orders some tools of 2024 to 2026 from more to less control. The last column describes what the authors report for their own tool, and in the first row what the authors of FlashAttention report as users of CUDA C++.

| Tool                                    | What the programmer specifies                                                                        | What the tool decides                              | Reported result                                                                                                                                                                                                         |
|:----------------------------------------|:-----------------------------------------------------------------------------------------------------|:---------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| CUDA C++, with the templates of CUTLASS | threads, memory locations, and synchronisation                                                       | little                                             | FlashAttention required a new kernel for each new variant of attention [Dao et al. 2022, Section 5 Limitations and Future Directions]                                                                                   |
| ThunderKittens                          | operations on tiles inside CUDA C++                                                                  | details of the threads that work on a tile         | matrix product in 40 lines, as above                                                                                                                                                                                    |
| TLX, an extension of Triton             | tiles, and the roles of smaller groups of threads [Guan et al. 2026, Abstract] inside a thread group | the work inside each smaller group                 | deployed in large training and serving systems [Guan et al. 2026, Abstract]                                                                                                                                             |
| TileLang                                | operations on a tile, in Python, with optional hints                                                 | overlap, synchronisation, and roles of the threads | up to 98% of the performance of a hand-written attention kernel, in about 70 lines [Wang et al. 2025a, 5.2. Experiments, ‘Multi-Head Latent Attention Performance’]                                                     |
| Pallas                                  | operations on a tile, in JAX                                                                         | the kernel for a GPU or a TPU                      | one programming model for both kinds of chip [Pallas Design, Introduction]                                                                                                                                              |
| Neptune                                 | the mathematics and a short schedule                                                                 | how the operators are fused, and the kernel        | 1.07 times the performance of the best library on average, and equal or better in 101 of 256 cases [Neptune: Advanced ML Operator Fusion for Locality and Parall, Section 8.2 Neptune vs. Manually Optimized Libraries] |

The conditions differ from row to row, so the last column does not rank the tools.

**To remember.** The more a tool decides, the less code is required, and the less control remains for adapting to a new chip.

### Why a new chip requires new kernels

From one generation of GPUs to the next, the components of a chip do not all become faster by the same factor. An existing kernel may still run correctly, but with its bottleneck in another component. Or it may not run at all: the B200, for example, does not support certain matrix instructions of the H100 [Zadouri et al. 2026, Section 1 Introduction].

The kernels for attention illustrate this over two generations. The kernel FlashAttention-2 achieved only 35% of the peak on the H100, where optimised matrix products achieved 80 to 90% [Shah et al. 2024, Section 1 Introduction]. The authors of its successor identify two causes. It did not use the new instructions of this chip. More fundamentally, it executed one step after the other where the chip could overlap them [Shah et al. 2024, Section 1 Introduction].

As Lecture 1.2 §1 describes, the next generation, NVIDIA’s B200, doubled the throughput of the matrix units, while other components of the chip improved by less or not at all [Zadouri et al. 2026, Section 1 Introduction]. By the analysis of the team behind FlashAttention-4, the exponential function in the softmax and the traffic to the small memory now took the most time, and the kernel was rewritten again.

**To remember.** A new chip moves the bottleneck to another component, so existing kernels have to be tested and measured again.

## 5. Programs for many accelerators

**In short.** When a matrix is partitioned over accelerators, the dimension along which it is split determines which communication is required. The programmer can write the communication, a compiler can insert it, or the programmer writes it and a program checks it. Time is saved if the communication overlaps with computation, provided that the two do not compete for the same parts of the chip.

A model with 70 billion parameters is usually trained on many GPUs, each of which holds only a part of its matrices. This gives the software a new task. Between the kernels that compute, it must insert operations in which the GPUs communicate. Lectures 4.1 to 4.5 treat the plans for partitioning a model. This section describes how such a plan is expressed in the program.

### Communication that follows from a split

We partition the running example over 8 GPUs. The first product maps the 8,192 elements of each token to 28,672. We split the matrix so that each GPU computes an eighth of these results. Each GPU has the complete input, so it requires nothing from the others. The activation function treats each element separately and also requires no communication.

The second product maps the 28,672 elements back to 8,192. Each result is a sum over all 28,672 inputs, but each GPU holds only an eighth of them, so it can compute only a partial sum of every result. The partial sums of all 8 GPUs then have to be added, and each GPU needs the total. This collective operation is an all-reduce. (The attention part of a layer requires a second one, which makes the two all-reduces of §2.) The authors of Megatron-LM used exactly this pair of splits, because it requires only one all-reduce in the forward pass [Shoeybi et al. 2019, Section 3 Model Parallel Transformers].

In general, if the split runs along the dimension that is summed over, the sums are partial and communication must follow. If it runs along the dimension of the results, each GPU has complete results, but only some of them. Lecture 4.2 §1 calculates the cost of this communication.

**To remember.** The dimension along which a matrix is split determines whether partial results have to be summed afterwards.

### Three ways to write a parallel program

The all-reduce has to be placed after the second product. There are three ways to do this.

**The programmer writes it.** In Megatron-LM the layers of the model contain the communication explicitly. This takes only a few lines in PyTorch [Shoeybi et al. 2019, Section 3 Model Parallel Transformers], and every communication step is visible. However, a new plan requires new code, and a missing all-reduce produces wrong results.

**The software inserts it.** The programmer writes the model as if for a single device and adds *annotations*, for example “split this matrix along its second dimension into 8 parts”. A compiler derives the rest. GSPMD, published in 2021 for XLA, propagates a few such annotations through the whole program [Xu et al. 2021, Abstract]. The plan can be changed without modifying the model. However, the communication is hidden in the compiled program, and identifying an unnecessary step takes effort.

**The programmer writes it, and a program checks it.** Each tensor carries a type that states how it is partitioned. In TorchTitan, the tool `spmd_types`, as of August 2026, does not insert communication by itself, but checks that the written communication is consistent with the types [SPMD types in TorchTitan, spmdtypes: erasure mode, explicit-only, coupled FWD-BWD, local+global SPMD]. In production runs the check is disabled and adds no overhead [SPMD types in TorchTitan, spmdtypes: erasure mode, explicit-only, coupled FWD-BWD, local+global SPMD].

The choice depends on the use. The second way suits a plan that changes often, whereas the first and the third suit a single large run that is tuned with care. Lecture 9.2 §2 compares frameworks that follow them.

**To remember.** If the plan changes often, let the software insert the communication. For a single large run, write it explicitly, and let a program check it if possible.

The overhead of decisions at run time

A framework can also derive the communication while the program runs, at the cost of CPU time. PyTorch does this with a type of tensor that records how it is partitioned, the DTensor. For each operator the CPU then determines how the inputs are partitioned and what must be communicated. This overhead arises on the CPU, so by §2 it matters most when the kernels are short.

Two measurements agree with this. The developers of TorchTitan compared `spmd_types` with their earlier method, which used DTensors, on small test models and 8 H100 GPUs. Without these decisions at run time the program was 42 to 46% faster in eager execution, and 5 to 9% faster when compiled. With CUDA graphs the difference almost disappeared [SPMD types in TorchTitan, Performance comparison]. HyperParallel-FSDP, a system for Huawei’s Ascend chips, has one mode that decides at run time and one that does not. On 16 devices, a step of a model with 30 billion parameters took 2.9% longer when it decided at run time, and 7.0% longer when the same batch was split into smaller micro-batches [Sun et al. 2026a, 7.2. Dual-Mode Distributed-Tensor Accuracy and Performance, ‘Production vs. Validation’].

**To remember.** The overhead was large for small models in eager execution, and small for compiled or larger ones.

### Overlapping communication with computation

The time of an all-reduce is lost if the GPU waits for it. Often other work can proceed in the meantime. During the backward pass, for example, the gradients of one layer can be transferred while those of the next are computed. The communication is then placed in a different stream from the matrix products (§2).

This works only if the two do not compete for the same parts of the chip. A transfer appears to occupy only the links. In many libraries, however, small kernels on the GPU copy the data to the links, and these kernels occupy compute units that the matrix product also needs.

The developers of the communication library Zero-SM NCCL measured this interference on a server with B200 GPUs. Among the matrix products that an all-gather of 144 MiB slowed by more than 1% [He et al. 2026d, Figure 1], the median slowdown was about 33% with an older method and 6% with a newer one. If copy engines, separate hardware units for copying, moved the data, it was 3.9% [He et al. 2026d, I Introduction].

The appropriate test therefore compares the duration of the whole step with and without the overlap.

**To remember.** Overlap reduces idle time only if communication and computation do not compete for the same units.

Two ways to overlap

Systems overlap communication and computation with one fused kernel or with copy engines.

**One fused kernel.** The communication is divided into tiles, and a tile is multiplied as soon as it arrives. Computation and communication are written as a single kernel.

**Copy engines.** The transfer is left to units of the chip that only copy data, so that the compute units remain free.

The table gives results of 2024 to 2026. All were measured by the authors of the system.

| System                        | Method                                                                         | Result                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
|:------------------------------|:-------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| FLUX                          | fused kernel for a partitioned matrix product                                  | training 1.04 to 1.05 times faster than with Megatron-LM [Chang et al. 2024a, Section 6 Discussion] where communication took 8 to 11% of the time. In training and in processing prompts over slow links, where it took 40 to 75%, the speedup was 1.16 to 1.46 [Chang et al. 2024a, Section 6 Discussion]                                                                                                                                                                     |
| TileLink                      | such kernels written in Python                                                 | a feed-forward part on 8 H800 GPUs as fast as with FLUX (101.4%) [Zheng et al. 2025a, Section 7.2 Single Layer Performance], with hundreds of lines instead of thousands [Zheng et al. 2025a, Section 7.2 Single Layer Performance]                                                                                                                                                                                                                                            |
| Mixture-of-Kittens, by Cursor | one kernel for the communication and the experts                               | training throughput on 512 GPUs 1.41 times higher [Sul et al. 2026, Abstract] than with the team’s earlier system                                                                                                                                                                                                                                                                                                                                                              |
| DeepSeek-V4                   | the same idea                                                                  | 1.50 to 1.73 times faster [DeepSeek-AI et al. 2026a, Section 3.1 Fine-Grained Communication-Computation Overlap in Expert Parallelism, ‘Perfor…] in inference                                                                                                                                                                                                                                                                                                                  |
| Zero-SM NCCL                  | copy engines inside a server or rack, and network transfers started by the CPU | training up to 3.5% faster with FSDP, and up to 15% with pipeline parallelism [He et al. 2026d, Abstract]. The 15% are due to transfers that only one side has to start, which make the stages less dependent on each other [He et al. 2026d, I Introduction]. (FSDP splits the weights of every layer over the GPUs, and pipeline parallelism partitions the model by layers.) It is slower for small messages and where the program is CPU-bound [He et al. 2026d, Abstract] |

The last remark follows from §2: each copy has to be launched, and for small messages the launch overhead dominates. Lecture 4.4 (§3 and §4) treats the kernels for models with experts.

**To remember.** Fused kernels suit many small transfers, and copy engines suit large ones.

## 6. Programs that run the model

**In short.** Above the single step stand the programs that decide which step is executed next. In serving, an engine forms the batches on one replica of the model, and a control plane distributes the requests among many replicas. In reinforcement learning, generation and training alternate. A delay that is observed here can have its cause at another level.

Programs above the framework decide which requests are processed together, start new servers, and transfer new weights to them. Part 7 of the course and Lecture 6.5 treat them in detail.

### Serving engine and control plane

Two programs handle each request to a service.

The serving engine runs one *replica*, a copy of the model on one GPU or on several that work together. Before each step it decides which requests form the batch. New requests join while others are still being answered, and completed ones leave. It also manages the KV cache of all conversations. vLLM is a widely used engine.

The control plane manages many replicas. It decides which replica receives a request, when a new replica is started, and how a failure is handled. It may, for example, route a request to the replica that already holds the beginning of the same conversation. A study of both kinds of program states the division as follows: the engine optimises execution, and the control plane optimises where, when, and under which policy execution occurs [Sisodia 2026, Abstract].

This separation supports diagnosis. If the tokens of a request are generated slowly on a replica with little load, the cause lies in the engine or below. If the first token is delayed while other replicas are idle, the cause lies in the control plane. The same study recommends that one should optimise the engine first, and then the fleet of servers [Sisodia 2026, Section 15 Practical Guidance for Platform Teams].

**To remember.** If tokens are generated slowly on a replica with little load, examine the engine or the levels below. If the first token is delayed while other replicas are idle, examine the control plane.

### A cost that appears at another level

When the load of a service increases, a new replica has to be started. This *cold start* can be slow because of the weights, hundreds of gigabytes that must be loaded from storage. But a new server must also prepare its kernels, which its compilers generate (§3). ModelExpress, a tool from NVIDIA’s Dynamo project, can transfer both, weights and compiled kernels, from a server that is already running. Its documentation reports a test with a large model on 8 GPUs, with an option enabled that tunes kernels during the start.

With weights from storage the cold start took 8 minutes and 1 second [ai-dynamo/modelexpress, Weight and kernel-artifact transfer], and with weights from the other server 7 minutes [ai-dynamo/modelexpress, Weight and kernel-artifact transfer]. When compiled kernels were transferred as well, it took 1 minute and 44 seconds [ai-dynamo/modelexpress, Weight and kernel-artifact transfer]. The faster transfer of the weights saved about one minute, and the compiled kernels more than five.

> **Calculation.** Time saved in the cold start: Faster transfer of weights: 8 min 1 s − 7 min = 61 s; Compiled kernels as well: 7 min − 1 min 44 s = 316 s

Most of the time had thus been spent on kernels that the running server already had. The delay is observed when a server starts, but its largest component originated several levels below.

The numbers were reported by the developers of the tool and hold for one model and one machine.

**To remember.** Measure the components of a slow process again after each improvement, and optimise the largest one that remains.

### Loops of generation and training

In reinforcement learning the model generates answers, the answers are scored, and the model is trained on them. The updated model then generates the next answers. A serving engine and a training framework perform this work, often on the same GPUs [Fu et al. 2025a, Section 3.1 Preliminaries about RL Training, ‘Distributed Systems for LRM Training’].

Each may wait for the other. In the simplest, *synchronous* form, training begins only when the longest answer of the batch is complete, and until then GPUs with short answers are idle [Fu et al. 2025a, Abstract]. A faster kernel does not remove this idle time, because it is caused by the schedule of the loop. Lecture 6.5 §1 describes *asynchronous* loops, in which generation and training run at the same time.

**To remember.** If generation and training wait for each other, change the schedule of the loop before optimising kernels.

## 7. Identifying and choosing the level to optimise

**In short.** The first question about a slow step is whether the GPU was idle or busy. If it was idle, the cause lies in launches, synchronisation, or compilation. If it was busy, the next questions are whether elementwise operators can be fused, and then whether a kernel is efficient enough. Changes that require no new code are tried first. A faster kernel shortens the step only in proportion to its fraction of the step.

Every section above identifies a reason why a step can take longer than the estimate of Lecture 1.1. A *profile*, a recording of when the CPU and the GPU were busy and when they were idle, distinguishes between these reasons.

### Which level is slow?

Such a profile is usually displayed as a *timeline*. It shows the kernels of the GPU as bars on a time axis, like the lower rows of Figure 2. The tools that record it, called profilers, are provided with the frameworks and by the vendors of chips, and Lecture 1.4 §4 explains how to interpret a timeline.

**If the GPU has gaps,** no kernel was ready to run. The cause lies above the kernels, in launches, synchronisation, or compilation.

**If the GPU is busy without gaps,** the time is spent in the kernels. The first question is then whether all of them are necessary. Many elementwise operators on large tensors are a task for the compiler (§3). Only then does the question arise whether a single large kernel is efficient enough (§4).

The table lists the causes treated in this lecture. Slow data loading, slow links, and faulty machines belong to Lecture 1.4.

| Symptom                                                                         | Likely cause                                        | First test                                                                               |
|:--------------------------------------------------------------------------------|:----------------------------------------------------|:-----------------------------------------------------------------------------------------|
| gaps between many short kernels                                                 | launch overhead (§2)                                | increase the work of each step. If its duration hardly increases, the step was CPU-bound |
| a gap at the same place in every step, while the CPU waits                      | synchronisation for a value (§2)                    | remove the line and measure again                                                        |
| some steps are much longer, often the first or those with a new sequence length | recompilation (§3)                                  | read the compiler’s log, then run with one fixed shape                                   |
| allocations fail or are retried although memory is free                         | memory that cannot be reused (§2)                   | compare the allocated memory with the reserved memory                                    |
| no gaps, and many kernels that compute little but move large tensors            | elementwise operators are not fused (§3)            | compile this part and measure again                                                      |
| no gaps, and a large matrix product far below the peak                          | the kernel does not suit the shape or the chip (§4) | benchmark this kernel alone, in the same shape, against a library kernel                 |

**A worked case.** The Allen Institute for AI reports on a matrix product in 8 bits for models with experts. For small inputs it was slower than the one in 16 bits. The authors repeated the test with a CUDA graph, so that the launch overhead was almost eliminated. The table shows the speedup of the 8-bit product relative to the one in 16 bits, so that values below 1 mean a slowdown (Tao et al. 2026).

| Rows of input | Eager execution                  | CUDA graph |
|:--------------|:---------------------------------|:-----------|
| 128           | 0.66 [Tao et al. 2026, Table 48] | 2.17       |
| 4,096         | 0.65 [Tao et al. 2026, Table 48] | 1.26       |
| 32,768        | 1.43 [Tao et al. 2026, Table 48] | 1.42       |

The slowdown disappeared when the launches were eliminated, and also when the work became large enough. This indicates launch overhead, as in the first row of the table of symptoms, and not the computation in the kernel. The authors add that the comparison does not measure the launch time exactly [Tao et al. 2026, B.6 Verifying the Sync-Free Path], since recording also changes other factors. The numbers were obtained on one GPU in one run, and they exclude the time to convert the input to 8 bits.

**To remember.** Profile a step before changing anything, and determine first whether the GPU was idle or busy.

Reported speedups by level

The table collects speedups reported between 2024 and 2026. Most were measured by the authors of the improvement.

| Level                    | What was changed                                                                       | Reported improvement                                                                                                                          | Setting                                                                                    | Baseline                                                                            |
|:-------------------------|:---------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------|
| Compiler                 | torch.compile in TorchTitan                                                            | 14.8% higher throughput [Liang et al. 2024, Table 2]                                                                                          | training with FSDP, 8B model, 128 GPUs. On 8 GPUs it was 6.6% [Liang et al. 2024, Table 1] | the same program in eager execution                                                 |
| Launches                 | CUDA graphs in ReaL                                                                    | 2.1 times faster generation [Mei et al. 2024, Table 6]                                                                                        | reinforcement learning, 7B model                                                           | no CUDA graphs                                                                      |
| Launches                 | CUDA graphs for parts of the step, in Megatron Core                                    | 10% faster, with about 7 GB more memory [Yan et al. 2026a, 4.3. Breaking the Compute Efficiency Wall, ‘Memory Optimizations for CUDA Graphs’] | training, DeepSeek-V3                                                                      | no CUDA graphs                                                                      |
| Memory                   | communication data allocated from the main pool, and the communication itself modified | 21% higher throughput [EUROPA 2026, 1T MoE on JUPITER, De-fragging FSDPs Streams]                                                             | training, about 1,000B parameters                                                          | the state before this change                                                        |
| Kernel                   | FlashAttention-4                                                                       | up to 1.3 times faster [Zadouri et al. 2026, Abstract]                                                                                        | attention alone, B200                                                                      | NVIDIA’s library cuDNN                                                              |
| Kernel                   | TileLang                                                                               | 0.97 to 1.10 times the performance [Wang et al. 2025a, 5.2. Experiments, ‘Matmul Performance’]                                                | matrix products alone, four GPUs                                                           | libraries of the vendors                                                            |
| Kernel                   | FlashInfer                                                                             | 29 to 69% lower latency between tokens [Ye et al. 2025a, Section 4 Evaluation]                                                                | serving, A100 and H100                                                                     | kernels written in Triton                                                           |
| Communication            | Zero-SM NCCL                                                                           | up to 3.5% faster [He et al. 2026d, Abstract]                                                                                                 | training with FSDP. With pipeline parallelism it was up to 15%                             | the earlier method in NCCL, and for pipeline parallelism its usual send and receive |
| Kernel and communication | Mixture-of-Kittens, by Cursor                                                          | 1.41 times higher throughput [Sul et al. 2026, Abstract]                                                                                      | training, 512 GPUs, model with experts                                                     | the team’s earlier system                                                           |
| Cold start               | ModelExpress, weights and kernels                                                      | 4.6 times shorter [ai-dynamo/modelexpress, Weight and kernel-artifact transfer]                                                               | DeepSeek-V4-Pro, 8 B200                                                                    | a start from storage                                                                |
| Loop                     | AReaL, asynchronous generation and training                                            | up to 2.57 times the training throughput [Fu et al. 2025a, Section 1 Introduction]                                                            | reinforcement learning                                                                     | synchronous systems                                                                 |

A speedup of a kernel alone is not a speedup of the step. Speedups from two rows cannot be multiplied either, because they were measured on different models and against different baselines. Lecture 1.4 §7 shows how to test a claimed speedup.

**To remember.** Before using a reported speedup in an estimate, check the model, the chip, and the baseline.

### What to optimise first

The order below is our own judgement. No text we read compares the levels by the effort that they require for the same speedup.

1.  **Remove what is unnecessary.** Synchronisation points, printed messages in the compiled part, and shapes that change without reason can be corrected in a few lines.
2.  **Use what exists.** This means the compiler, a recent version of the library kernels, and CUDA graphs where shapes are fixed.
3.  **Change the size of the work.** A larger batch increases the work for each launch. In a service, this can increase the latency of single answers, so it is a decision about the objective as well.
4.  **Write a new kernel.** This is the last option, because it requires the most effort and may have to be repeated for the next chip.

Before the last step, one calculation shows the possible speedup. A faster kernel shortens only its own part of the step. Suppose the matrix products take 60% of a training step, and a new kernel makes them 1.5 times faster. The step then becomes 1.25 times faster, by the rule in Lecture 1.1 §4. If they take only 10%, the same kernel yields 3%.

> **Calculation.** From the kernel to the step: 1 ÷ (0.4 + 0.6 ÷ 1.5) = 1.25; With a fraction of 10%: 1 ÷ (0.9 + 0.1 ÷ 1.5) = 1.03

**A decision.** Suppose that the GPU is idle for 25% of each step, at one place, and that matrix products take 60%. Two changes are possible: the new kernel from above, or the removal of a line that prints the loss in every step. If the gap disappears completely, the step becomes 1.33 times faster, for one changed line. The new kernel would yield a factor of 1.25, after weeks of work. The line is therefore changed first. The step is then profiled again, because the matrix products now account for 80% of a shorter step, which strengthens the case for the kernel.

> **Calculation.** A step without the idle time: 1 ÷ (1 − 0.25) = 1.33; Fraction of the matrix products afterwards: 60 ÷ 75 = 80%

**To remember.** Try changes that require no new code first. A faster kernel shortens only its own part of the step.

## 8. Summary

**In short.** The software between a program and the chip determines how much of the chip’s performance is used. Time is lost when the GPU waits for its next kernel, when data pass through the main memory more often than necessary, and when a kernel does not suit its shape or chip. A profile shows which of these is the case.

- **Levels (§1).** A line of Python is translated into operators, then kernels, then the work of many threads. Each level can waste the performance that the one below it achieves.
- **Launches (§2).** The CPU fills a queue, and the GPU empties it. The estimate compares the total launch overhead with the total GPU time. A small model with many kernels can be CPU-bound, and a faster GPU does not change this. A large model has more work for each launch.
- **Fusion (§3).** One kernel instead of several reduces memory traffic for large tensors. For small ones it reduces launches, if the GPU is waiting for them. A compiler can fuse what it sees in one graph. Graph breaks and recompilation cancel the speedup.
- **Kernels (§4).** An efficient kernel loads the next tile while it multiplies the current one. It is efficient for one shape and one chip, so the choice is reviewed when either changes.
- **Many accelerators (§5).** The split of a matrix determines which communication must follow. The programmer writes it, the software inserts it, or a program checks what was written.
- **Programs above the step (§6).** Engine, control plane, and training loop decide which step is executed next. A delay observed there can originate several levels below.
- **Choice (§7).** The first question is whether the GPU was idle or busy. Then changes that require no new code are tried. A new kernel is justified where it accounts for a large fraction of the step.

## 9. Open questions

**How large is the launch overhead?** The texts give a few microseconds, without a measurement for each chip, framework, and version. For a dense model we also found no count of the kernels in each layer. One report on a model with experts, trained on Huawei’s Ascend chips, gives 57,560 kernels without communication, and 105,288 if the same batch is split into smaller micro-batches, [Sun et al. 2026a, 7.2. Dual-Mode Distributed-Tensor Accuracy and Performance, ‘Cross-MBS Comparison’] for one training step on one device. With such numbers for common models, the estimate of §2 would rest on measured values.

**Can compilers replace hand-written kernels?** Neptune and other tools approach the performance of good libraries in many cases, but not in all. It remains open whether they will keep pace when each new chip introduces new kinds of units.

**Who should decide where data are transferred?** Annotations that a compiler follows, and communication that the programmer writes and a program checks, are both in use. We found no comparison on the same model that also accounts for the engineering time.

## 10. Check yourself

**Explain**

1.  A line of Python with five elementwise operators returns at once, although the GPU will need some time for the result. Why? What changes if the next line prints the result?
2.  Fusing five elementwise operators helps in training. In inference it sometimes helps and sometimes does not. What does it reduce in each case, and what decides in the second?

**Estimate**

3.  The small model of §2 is stored with 1 byte for each parameter instead of 2, and the program still launches 7 kernels for each layer. How many kernels may a layer have now before it becomes CPU-bound? Is it CPU-bound or GPU-bound, and for what fraction of the time is the GPU idle?
4.  Matrix products take 40% of a step. A new kernel is twice as fast. How much faster is the step? How much faster would it be if the matrix products took no time at all?

**Diagnose**

5.  A service moves to a GPU with twice the memory bandwidth, but the time for each token does not change. The timeline shows many short kernels with gaps between them. What is the cause, and which two remedies would you try?
6.  A compiled training program is fast in most steps, but some steps take two minutes. The slow steps always contain sequences of an unusual length. What happens, and how can it be avoided?

**Decide**

7.  A colleague wants to write a new attention kernel. The timeline shows that the GPU is idle for a third of the time. What do you suggest?
8.  A small team often changes the plan by which its model is partitioned. Another tunes one plan for a run of three months. Which way of writing the communication would you suggest to each?

Answers

1.  The CPU only places the kernels in a queue and proceeds. Printing requires the value, so the CPU waits until the GPU has finished, and its lead is lost (§2).
2.  In training the tensor is large, and fusion reduces repeated reading and writing. In inference the tensor is very small, and fusion can reduce only the launches. This matters if the layer is CPU-bound, and not if a long kernel before the elementwise ones hides their launches (§3).
3.  One layer has 62.5 MB, which take 24 µs at 2.6 TB/s. In this time fewer than 5 kernels can be launched. The 7 launches take 35 µs, so the layer is CPU-bound, and the GPU is idle for 11 of 35 µs, about a third. Smaller weights make the model faster, but less than twice (§2).
4.  The step becomes 1 ÷ (0.6 + 0.4 ÷ 2) = 1.25 times faster. If they took no time, the factor would be 1 ÷ 0.6 = 1.67 (§7).
5.  The launch overhead limits the throughput, so a higher memory bandwidth does not help. Fusing operators with a compiler and recording a CUDA graph both reduce the launches (§2, §3).
6.  The compiler recompiles when a shape does not match the programs that it already has. Padding all sequences to a few fixed lengths avoids it (§3).
7.  First determine why the GPU is idle, since a new kernel does not close the gaps. Look for many short kernels and for synchronisation points. Afterwards profile the step again and calculate the fraction of attention (§7).
8.  The first team benefits from annotations that a compiler follows, because the plan changes without new model code. The second benefits from explicit communication that it can tune, preferably with a program that checks it (§5). Other reasons can matter more, such as the framework that the team already knows.

## 11. Limits of the evidence

**In short.** The launch overhead is assumed, the course slides are a secondary source, and most speedups were measured by the developers of the tools. The causes explained here are better supported than the sizes of their effects.

**The launch overhead.** All examples in §2 and §3 use 5 µs. The report on Megatron Core and the Harvard slides support only the order of magnitude, a few microseconds. The true value can be smaller, and launches then matter less often. In eager execution it can also be larger, because the overhead of Python and the framework is added. The 20 kernels and the 15 µs for an all-reduce are assumptions too.

**Course slides.** The number of 7 kernels for each layer rests on these slides alone, as do the achieved fractions of the memory bandwidth, about half and 78%. The slides are not the primary source.

**Authors and baselines.** Most speedups were measured by the authors of a tool, who also configured the baselines.

**Vendors of chips.** Nearly all measurements were made on NVIDIA GPUs. For AMD and Huawei the lecture has only single results, and for Google’s TPUs none.

**Our examples.** They assume five identical elementwise operators and a constant memory bandwidth.

**To remember.** Use the causes as a guide, and measure the size of their effects on your own machine.

## Further reading

- The PyTorch documentation on problems with `torch.compile`: graph breaks, recompilation, and how to identify them (PyTorch 2.16 torch.compile troubleshooting).
- The report of the Olmo-core team (2026), section 8: how the lead of the CPU is built up and lost (Tao et al. 2026).
- Dao et al., *FlashAttention* (2022): a fusion that required a new algorithm (Dao et al. 2022).
- Spector et al., *ThunderKittens* (2024): tiles, software pipelining, and the order of tiles, with measurements (Spector et al. 2024).
- Shoeybi et al., *Megatron-LM* (2019): communication written into the model (Shoeybi et al. 2019).
- Xu et al., *GSPMD* (2021): communication inserted by a compiler (Xu et al. 2021).

## References

- AI Chips Compared 2026: B200, H200, MI355X, Gaudi 3, TPU, Tr. AI Chips Compared 2026: B200, H200, MI355X, Gaudi 3, TPU, Trainium. https://safeguard.sh/resources/blog/ai-chips-compared-2026-nvidia-b200-h200-amd-mi355x-intel-gaudi-3-google-tpu-aws-trainium-every-metric
- ai-dynamo/modelexpress. ai-dynamo/modelexpress. https://github.com/ai-dynamo/modelexpress
- Ambati and Diep 2025. AMD MI300X GPU Performance Analysis. https://arxiv.org/abs/2510.27583
- Chang et al. 2024a. FLUX: Fast Software-based Communication Overlap On GPUs Through Kernel Fusion. https://arxiv.org/abs/2406.06858
- Dao et al. 2022. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. https://arxiv.org/abs/2205.14135
- DeepSeek-AI et al. 2026a. DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence. https://arxiv.org/abs/2606.19348
- EUROPA 2026, 1T MoE on JUPITER. Training a 1T-Parameter MoE on EU public infrastructure with PyTorch and TorchTitan. https://pytorch.org/blog/training-a-1t-parameter-moe-on-eu-public-infrastructure-with-pytorch-and-torchtitan/
- Fu et al. 2025a. AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning. https://arxiv.org/abs/2505.24298
- Guan et al. 2026. TLX: Hardware-Native, Evolvable MIMW GPU Compiler for Large-scale Production Environments. https://arxiv.org/abs/2605.10905
- Harvard CS2680 2026, lecture 10 slides. Modern AI Systems: Agents and System Optimizations. https://cs2680.seas.harvard.edu/slides/10_llm_serving_basics_2b.pdf
- He et al. 2026d. Zero-SM NCCL: A Systematic Guide to Designing and Deploying SM-Free GPU Communication. https://arxiv.org/abs/2611.18075
- Introducing TorchTPU. Introducing TorchTPU. https://pytorch.org/blog/introducing-torchtpu/
- Liang et al. 2024. TorchTitan: One-stop PyTorch native solution for production ready LLM pre-training. https://arxiv.org/abs/2410.06511
- Liao et al. 2026. Testing Compiler-Library Hand-offs: Bias Fusion in TorchInductor with a Two-Sided Replay Guard. https://arxiv.org/abs/2612.27706
- Ma et al. 2025c. A Comprehensive Study of Bugs in Modern Distributed Deep Learning Systems. https://arxiv.org/abs/2512.20345
- MaxText documentation, architecture. Architecture overview. https://maxtext.readthedocs.io/en/latest/reference/architecture/architecture_overview.html
- Mei et al. 2024. ReaL: Efficient RLHF Training of Large Language Models with Parameter Reallocation. https://arxiv.org/abs/2406.14088
- nanochat, experiment log. karpathy/nanochat: dev/LOG.md. https://github.com/karpathy/nanochat/blob/master/dev/LOG.md
- Neptune: Advanced ML Operator Fusion for Locality and Parall. Neptune: Advanced ML Operator Fusion for Locality and Parallelism on GPUs. https://misailo.cs.illinois.edu/papers/neptune-pldi26.pdf
- NVIDIA 2022, Hopper architecture post. NVIDIA Hopper Architecture In-Depth. https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/
- Pallas Design. Pallas Design. https://docs.jax.dev/en/latest/pallas/design/design.html
- Porting CUDA code to HIP. Porting CUDA code to HIP. https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_porting_guide.html
- PyTorch 2.16 torch.compile troubleshooting. torch.compile Troubleshooting. https://docs.pytorch.org/docs/2.16/user_guide/torch_compiler/torch.compiler_troubleshooting.html
- Shah et al. 2024. FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision. https://arxiv.org/abs/2407.08608
- Shoeybi et al. 2019. Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism. https://arxiv.org/abs/1909.08053
- Sisodia 2026. From Inference Engine to Inference Control Plane: Connecting vLLM, llm-d, and the Evolution of Efficient Distributed LLM Serving. https://arxiv.org/abs/2609.23130
- Spector et al. 2024. ThunderKittens: Simple, Fast, and Adorable AI Kernels. https://arxiv.org/abs/2410.20399
- SPMD types in TorchTitan. SPMD types in TorchTitan. https://docs.pytorch.org/devlogs/distributed/2026-08-26-spmd-types-in-torchtitan/
- Sul et al. 2026. Mixture-of-Kittens: MoE Megakernel for NVL72s. https://arxiv.org/abs/2609.36070
- Sun et al. 2026a. HyperParallel-FSDP: Topology-Aware Fully Sharded Training with Layout-Driven Muon on Ascend SuperPods. https://arxiv.org/abs/2609.21594
- Tao et al. 2026. Supercharging Olmo-core for Efficient and Scalable MoE Training. https://arxiv.org/abs/2611.18956
- Wang et al. 2025a. TileLang: A Composable Tiled Programming Model for AI Systems. https://arxiv.org/abs/2504.17577
- Xu et al. 2021. GSPMD: General and Scalable Parallelization for ML Computation Graphs. https://arxiv.org/abs/2105.04663
- Yan et al. 2026a. Scalable Training of Mixture-of-Experts Models with Megatron Core. https://arxiv.org/abs/2603.07685
- Ye et al. 2025a. FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving. https://arxiv.org/abs/2501.01005
- Zadouri et al. 2026. FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling. https://arxiv.org/abs/2603.05451
- Zhao et al. 2023. PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel. https://arxiv.org/abs/2304.11277
- Zheng et al. 2025a. TileLink: Generating Efficient Compute-Communication Overlapping Kernels using Tile-Centric Primitives. https://arxiv.org/abs/2503.20313
