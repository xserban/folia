# Measuring delivered performance and correctness

Source: https://xserban.github.io/folia/frontier-systems/posts/f1-4-delivered-performance/ · Version 0.32 (2026-12-27) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Harvard CS2680 2026, lecture 10 slides, Launch is asynchronously], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture shows how to measure the delivered performance of a job, the share of the peak rate of its accelerators that becomes useful work. It identifies the causes of the loss, and shows how to prove a gain in performance and how to verify that a result is correct. This lecture builds on 1.1 (performance accounting) and 1.2 (accelerators and links), and uses the software described in 1.3.*

## Introduction

The throughput of a real training job is always lower than the estimate of Lecture 1.1, and often the job reaches less than half of the peak rate of its accelerators. This lecture shows how to measure the delivered performance, how to identify the causes of the loss, and how to reduce it.

Suppose that a job is allocated 16,384 accelerators and loses a tenth of its time. It then performs the work of about 14,700, and the capacity of about 1,600 is lost.

> **Calculation.** A tenth of the time lost: 16,384 × 0.9 = 14,746; 16,384 − 14,746 = 1,638, or about 1,600

Performance is lost in two places. *Within a step*, the accelerators compute below their peak rate, because they fetch data, wait for each other, or repeat work. *Between steps*, the job makes no progress, because a machine has failed or a checkpoint has to be loaded. The effects of the two losses multiply.

A fast job can also compute a wrong result, which no measure of throughput reveals. The correctness of the result therefore has to be verified separately.

**Outline.** The first three sections measure how busy the chip is (§1), how much of its peak rate becomes useful work (§2), and how much time is lost between steps (§3). §4 identifies the cause of a slow job, and §5 estimates which optimisation is worthwhile. §6 examines whether the result is still correct, and §7 whether a measured gain is real. §8 converts the delivered throughput into energy. A summary, open questions, and exercises follow (§9 to §11). Most numbers were published by the operators of the systems, and §12 discusses how reliable they are.

**To remember.** Measure the loss within steps and the loss between steps, because their effects multiply, and verify that the result is correct.

## Background

**In short.** The CPU of a server launches small programs, called kernels, on the accelerator and continues without waiting for them. A training step is a long sequence of such kernels. The running example is a real job, the training of Llama 3 405B on 16,384 GPUs.

This section explains how work reaches an accelerator, and introduces the training run used as an example.

### Work on an accelerator

The accelerators in this lecture are mostly GPUs. Each is installed in a server, the *host*, which has its own memory and its own processor, the *CPU*. The CPU executes the Python program.

When the program reaches a matrix product, the CPU does not compute it. Instead it launches a small program, called a kernel, which is placed in a queue of the GPU, and proceeds at once to the next line. It does not wait for the kernel to finish [Harvard CS2680 2026, lecture 10 slides, Launch is asynchronously]. If the CPU launches kernels too slowly, the queue becomes empty and the GPU is idle (see Lecture 1.3, §2).

On the GPU, the kernel is distributed over many independent processors. The H100, a GPU of 2022 and here always the SXM5 version, has 132 of them [NVIDIA 2022, Hopper architecture post, NVIDIA H100 GPU architecture in-depth]. This lecture calls them *compute units*, whereas NVIDIA’s term is streaming multiprocessors. Each contains matrix units, which multiply small matrices. They provide nearly all of the peak rate, so a chip whose matrix units are idle operates far below its peak. Large jobs also have kernels that exchange data with other GPUs. An exchange in which a whole group participates is a collective, and it completes only when every member has joined.

**To remember.** The CPU launches kernels on the accelerator without waiting for them, so a timer on the CPU does not measure the duration of a kernel.

### The running example

Lectures 1.1 and 1.3 plan the training of a model with 70 billion parameters. This lecture uses a larger one, for which measured values are published. Llama 3 405B is a language model with 405 billion parameters that Meta trained on up to 16,384 H100 GPUs [Grattafiori et al. 2024, Table 4]. Its report of 2024 states the throughput of each GPU during the steps, the number of interruptions in a period of 54 days, and the share of the time that was spent on training.

Many calculations below use the peak rate of this GPU. The H100 can perform at most 989 TFLOP/s [Reddi 2026, Section 4.1 Node (Single-Accelerator Resources)] on 16-bit numbers, that is, 989 trillion operations per second. This is its *16-bit peak*.

For inference the lecture uses smaller examples, and for newer chips three training runs of 2026.

**To remember.** Llama 3 405B on 16,384 H100 GPUs is one of the few runs with published values for both kinds of loss.

## 1. How busy the hardware is

**In short.** The GPU utilisation that most tools display is the share of time in which at least one kernel is running, however small. It can read 100% while nearly the whole chip is idle. More informative counters report how many compute units are active, how busy the matrix units are, and how busy the memory is. None of them indicates whether the work is useful.

Monitoring tools display a percentage for each GPU, called GPU utilisation. A value of 100% suggests that the GPU is fully used, but the quantity measured is much narrower than its name.

### The utilisation shown by default

The tool `nvidia-smi` is supplied with NVIDIA’s driver and displays a value called GPU utilisation. It is the share of time in which at least one kernel is running [Harvard CS2680 2026, lecture 10 slides, GPU utilization]. The size of the kernel has no influence on it.

**An example.** Consider a step of 100 ms on an H100. A single small kernel runs from beginning to end and occupies 2 of the 132 compute units. It might belong to a collective and wait for data from another GPU. The tool reports 100%, because a kernel was running at every moment. The share of active compute units, however, is 1.5%.

> **Calculation.** Share of active compute units: 2 ÷ 132 = 1.5%

Nor does a lower value necessarily indicate a problem of the GPU. If the GPU is idle for 30 ms of each step because the CPU delivers the batch late, the tool shows 70%.

**Figure 1.** What a dashboard shows. The default utilisation can read 100% while almost the whole chip is idle. Here one small kernel runs all the time on 2 of 132 compute units, which is 1.5% of them. *Try:* select the healthy step, for which the default value is the same, and then the step that waits for data. *Simplified:* the three steps are invented, and a compute unit counts as active as soon as a kernel occupies it.

**To remember.** Do not interpret a GPU utilisation of 100% as evidence of a busy chip. It means only that some kernel is running, however small.

### Counters inside the chip

The chip also has hardware counters for the activity of its parts, and monitoring software can log them for every GPU of a job. Four values are sufficient for a first diagnosis.

| Counter              | What it measures                                                                                                 | What a low value means                                         |
|:---------------------|:-----------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------|
| Default utilisation  | share of time with at least one kernel [Harvard CS2680 2026, lecture 10 slides, GPU utilization]                 | the GPU waits for the CPU or for data                          |
| Compute units active | share of clock cycles in which a compute unit has work [Harvard CS2680 2026, lecture 10 slides, GPU utilization] | the kernels occupy only a part of the chip                     |
| Matrix units active  | share of cycles in which the matrix units are busy [Harvard CS2680 2026, lecture 10 slides, GPU utilization]     | little of the peak rate is used                                |
| Memory active        | share of cycles in which the memory transfers data [Harvard CS2680 2026, lecture 10 slides, GPU utilization]     | no fault in itself: memory bandwidth does not limit the kernel |

The first two columns follow the slides of a university course (Harvard CS2680 2026, lecture 10 slides), and the third is our interpretation.

The last two rows should be interpreted together. If the matrix units are busy most of the time, the kernel is *compute-bound*, that is, limited by the rate of computation. If they are idle and the memory is busy, it is *memory-bound*, or limited by the memory bandwidth. If both are idle although a kernel runs, as in the example above, the kernel is too small or waits for an exchange. Memory-bound kernels can be entirely normal. Those that perform few operations on each number they fetch, such as normalisation, softmax, and the update of the weights, run at the speed of the memory [Harvard CS2680 2026, lecture 10 slides, Memory-bound kernels].

Even busy matrix units are weak evidence of progress. They may be recomputing a result that was discarded to save memory, or multiplying padding, the zeros with which short sequences are extended to the length of the longest.

**To remember.** Read the activity of the matrix units and of the memory. Even these counters do not indicate whether the work is useful.

## 2. Utilisation

**In short.** Utilisation is the share of the peak rate that becomes work the model requires. It is calculated from the throughput in tokens per second and the number of operations per token. Llama 3 405B reached 41% of the 16-bit peak of its GPUs. The same throughput is 20% of the 8-bit peak and about 54% of the rate that single matrix products reached in a benchmark. A percentage is therefore meaningful only together with its peak. When text is generated token by token, a low value is normal, because the memory bandwidth limits the throughput.

Hardware counters also include wasted work. The useful share has to be calculated from the output of the job, which is the number of tokens processed. It depends on two choices: which operations count as useful, and which peak rate serves as the reference.

### From tokens per second to utilisation

Utilisation here denotes what the literature calls *model FLOPs utilisation*, or MFU. Lecture 1.1 (§6) defines it as the operations per second that the model requires, divided by the peak rate of the accelerators. From here on, *utilisation* always has this meaning, and never that of the tool in §1.

Measuring it in a running job requires no special tool. The training program reports its throughput in tokens per second. The number of operations per token follows from the size of the model. For training it is about six for each parameter, by the count of Lecture 1.1 (§1).

**An example.** Llama 3 has 405 billion parameters and requires about 2.43 trillion operations for each token. Assume that each GPU processes 165 tokens per second. Meta’s report does not state this number, and we chose it to match the published result. The GPU then performs about 401 TFLOP/s of useful work. Divided by the peak of 989 TFLOP/s, this is 41%. Meta’s report gives 400 TFLOP/s for each GPU and 41% [Grattafiori et al. 2024, Table 4].

> **Calculation.** Utilisation of Llama 3 405B: 6 × 405 billion = 2.43 million million operations for each token, or 2.43 TFLOP; 2.43 TFLOP × 165 tokens a second = 401 TFLOP/s; 401 ÷ 989 = 40.5%, or about 41%

If a system repeats computations, its matrix units are busier, but its utilisation does not increase. The authors who introduced the measure intended this, because the goal of a training system is a high throughput in tokens per second, and not the use of as many operations as possible [Chowdhery et al. 2022, Section 4.1 Training Efficiency].

**To remember.** Count the operations that the model requires for the tokens processed, and divide by the peak rate.

What counts as the model’s work

Recomputation, attention, and padding change the reported percentage even for systems with the same throughput.

**Recomputation.** To save memory, training often discards activations and computes them again later (recomputation). Utilisation excludes this work [Hugging Face, Ultra-Scale Playbook, ¶72]. A second measure, *hardware FLOPs utilisation* or HFU, includes it. If the whole forward pass is recomputed, about eight operations are performed for each parameter instead of six, so HFU is a third higher. Google’s model PaLM reached 46.2% by the first measure and 57.8% by the second [Chowdhery et al. 2022, Appendix B Compute Usage and Environmental Impact].

> **Calculation.** With the forward pass recomputed: Forward 2, backward 4: together 6 operations for each parameter; With a second forward pass: 6 + 2 = 8; 8 ÷ 6 = 1.33

Less recomputation increases the utilisation, because the step becomes shorter. One team improved the training of a model with 530 billion parameters from 42.1% to 54.2% [Korthikanti et al. 2022, Abstract]. It also changed how the model was distributed over the GPUs, so the gain cannot be attributed to recomputation alone.

**Attention.** The count of six operations for each parameter excludes the products between the tokens of a sequence. For PaLM the effect is small: 45.7% without them, and 46.2% with them [Chowdhery et al. 2022, Appendix B Compute Usage and Environmental Impact]. For long sequences it is substantial. If all pairs of tokens are counted, attention in Llama 3 405B adds 8.4% at a sequence length of 8,192 tokens and 134% at 131,072. No token attends to later ones, however, so only half of these products are required, which add 4.2% and 67%. Meta’s report does not state whether attention is counted.

> **Calculation.** Attention in Llama 3 405B: Attention, all pairs of tokens: 12 × layers × width × sequence length; 12 × 126 × 16,384 × 8,192 = 203 billion operations for each token; ÷ (6 × 405 billion) = 8.4%; For 131,072 tokens: 16 × 8.4% = 134%; Only pairs with earlier tokens, about half: 4.2% and 67%

**Padding.** Short sequences are sometimes extended with empty tokens. If these are counted as processed, the utilisation is overestimated.

**To remember.** Recomputation is not counted. Check whether a report counts attention, above all at long contexts.

### The same speed against three peaks

A chip multiplies numbers of low precision faster than those of high precision, so each number format has its own peak rate. The H100 reaches 989 TFLOP/s in 16 bits and 1,979 in 8 bits [Tao et al. 2026, Table 21]. Both are data-sheet values that a real program does not attain.

A third reference is obtained by measurement. Before it trained the model SmolLM3, a team at Hugging Face benchmarked single matrix products on an H100, with shapes from the training of a model with 70 billion parameters. In 16 bits it reached 714 to 758 TFLOP/s, or about 72% to 77% of the peak [Hugging Face, Smol Training Playbook, Inside a GPU: Internal Architecture, ‘Compute Units and FLOPs’]. Other measurements of efficient matrix products on this chip reached more, about 80% to 90% (see Lecture 1.3, §4).

The 400 TFLOP/s of Llama 3 can be divided by each of these rates. This gives 20% for the 8-bit peak, 40% for the 16-bit peak (the report states 41%, probably from a less rounded rate), and 54% for about 740 TFLOP/s, the middle of the measured range. The throughput is the same in all three cases.

> **Calculation.** 400 TFLOP/s against three peaks: 400 ÷ 1,979 = 20%; 400 ÷ 989 = 40%; Middle of 714 and 758: 736, or about 740; 400 ÷ 736 = 54%

**Figure 2.** One speed, three peaks. During the training of Llama 3 405B, each H100 delivered 400 TFLOP/s. This is 20% of its 8-bit peak, 40% of its 16-bit peak, and about 54% of the rate that single 16-bit matrix products reached in a benchmark by another team. *Try:* select the serving example, whose source divides by 1,979 TFLOP/s and obtains 22%. *Simplified:* the measured rate is the middle of a range from 714 to 758 TFLOP/s.

All three percentages are correct, but each answers a different question. The 16-bit peak is appropriate for a run that multiplies in 16 bits, and most reports use it. The measured rate is closer to what is attainable. Even so, no whole step can be expected to reach it, because a step also fetches data and exchanges results. The 8-bit peak is appropriate only for a run that actually multiplies in 8 bits.

**To remember.** State the peak and the number format with every percentage. The same throughput can be 20%, 40%, or 54%.

Mixed formats, clocks, and sparsity

The applicable peak rate depends on the number formats, the clock frequency, and sparsity.

**A mixed peak.** Many runs of 2026 multiply partly in 8 bits, so neither peak is exactly appropriate. The fair reference is the rate at which the work would be completed if each part ran at its own peak. The times are added, and not the rates. If half of the operations are in each format, the mixed peak of the H100 is 1,319 TFLOP/s, and not the average of 1,484. Most reports do not state the shares. They divide by the 16-bit peak and say so, which is transparent but makes the percentage appear high.

> **Calculation.** Mixed peak, half of the operations in each format: Time for one operation, on average: 0.5 ÷ 989 + 0.5 ÷ 1,979; 1 ÷ that sum = 1,319 TFLOP/s; Average of the rates: (989 + 1,979) ÷ 2 = 1,484

**An unnamed format.** The university slides that explained the counters in §1 calculate 22% [Harvard CS2680 2026, lecture 10 slides, MFU] for a model that generates text on H100s. They divide by 1,979 and do not name the number format. If the model runs in 16 bits, the same throughput is 43%.

**Clocks.** A peak rate applies to a specific clock frequency. The 989 TFLOP/s of the H100 assume 1,830 MHz [Shah et al. 2024, C.1 System and libraries]. A GPU that lowers its clock frequency to limit its power cannot reach them.

**Sparsity.** Data sheets often state a second peak that is twice as high. It applies only if a fixed pattern of zeros is skipped [NVIDIA 2022, Hopper architecture post, H100 SM key feature summary], which ordinary training does not use. In its guide, the SmolLM3 team compared its 8-bit rates of 1,210 to 1,457 TFLOP/s with 3,960 and obtained 31% to 37% [Hugging Face, Smol Training Playbook, Inside a GPU: Internal Architecture, ‘Compute Units and FLOPs’]. The authors attribute the low share to the memory, which cannot deliver 8-bit numbers fast enough [Hugging Face, Smol Training Playbook, Inside a GPU: Internal Architecture, ‘Compute Units and FLOPs’]. Relative to the 1,979 without sparsity, however, the same rates are 61% to 74%. Most of the difference from the 16-bit value is therefore due to the choice of reference.

> **Calculation.** 8-bit rates against the peak without sparsity: 1,210 ÷ 1,979 = 61%; 1,457 ÷ 1,979 = 74%

**To remember.** Use a peak that weights both formats, or use the 16-bit peak and state this.

### Comparing published values

Lecture 1.1 (§6) lists published values from 18% to 59%. It shows that a newer chip can perform more work at a lower percentage, because its peak rate is higher. A percentage therefore has to be multiplied by its peak before two chips are compared.

The number formats matter as well. Mistral reports 36% of the 16-bit peak [Mistral Large 4, Section 2.3 Training] for its model Mistral Large 4, which was trained partly with 8-bit products [Mistral Large 4, Section 2.3 Training]. The 8-bit peak of its GPUs is twice as high, so a fair value lies between 18% and 36%.

The percentage thus describes how well one model, on one chip and at one scale, used its hardware. A decision between chips also has to consider the work per watt or per unit of cost, because a newer accelerator is often larger and draws more power (§8).

**To remember.** Multiply a percentage by its peak before comparing two chips, and check the number format of both.

Differences in how published values were counted

The table supplements the values in Lecture 1.1 (§6) with the counting conventions stated in the reports, and with three runs that are not listed there.

| Run                                       |                                                    Utilisation | What to know                                                                                                                                                         |
|:------------------------------------------|---------------------------------------------------------------:|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Mistral Large 4                           |                                                            36% | attention counted, partly 8-bit products                                                                                                                             |
| MAI-Base-2 (Microsoft)                    |                                                            21% | recomputation and the update of the weights excluded [Frontier Pre-training at Microsoft AI, ¶10], partly 8-bit products [Frontier Pre-training at Microsoft AI, t2] |
| Beam (Reflection AI)                      |                        21% in steady state, 18% over all steps | attention excluded, about 2% [Team et al. 2026c, Section 6.5 Performance]                                                                                            |
| Llama 3 405B, sequences of 131,072 tokens |                         38% [Grattafiori et al. 2024, Table 4] | unclear whether attention is counted                                                                                                                                 |
| MinervaE, 512 A100                        |       17.3% to 17.7% [Moroni et al. 2026 (MinervaE), Table 15] | three stages of one training run                                                                                                                                     |
| A.X K1, H200                              | 31%, from 301.72 TFLOP/s [Cheon et al. 2026 (A.X K1), Table 2] | a test and not the whole run, partly 8-bit products [Cheon et al. 2026 (A.X K1), Table 2]                                                                            |

The sources are the reports of the developers (Mistral Large 4) (Frontier Pre-training at Microsoft AI) (Team et al. 2026c) (Grattafiori et al. 2024) (Moroni et al. 2026 (MinervaE)) (Cheon et al. 2026 (A.X K1)). The 31% is our calculation.

> **Calculation.** A.X K1: 301.72 ÷ 989 = 31%; The H200 has the same 16-bit peak as the H100

**To remember.** Values are comparable only if the peak, the counting convention, and the period measured are the same.

Many jobs at once: a counter in place of the formula

In clusters with thousands of jobs, a hardware counter can replace the formula, which is error-prone when models change frequently. In a study by NVIDIA of 608 training jobs, a miscalculated number of operations was found in 82 of them [NVIDIA 2026, Tensor FLOP Utilization, Why MFU and HFU are difficult to measure].

NVIDIA therefore proposes a substitute based on the counter for the matrix units (§1). A GPU often runs below its highest clock frequency, which reduces its peak rate as well, so the counter is multiplied by the present clock divided by the clock of the published peak. The result approximates the utilisation, but it also includes repeated and wasted work.

In a sample of jobs from one large fleet, training runs for language models, weighted by their GPU-hours [NVIDIA 2026, Tensor FLOP Utilization, TFU by job type across a fleet], averaged 17.2% by this measure, experiments and tests included [NVIDIA 2026, Tensor FLOP Utilization, TFU by job type across a fleet]. The best-tuned large runs reached about 35% to 40% or more [NVIDIA 2026, Tensor FLOP Utilization, Tensor Flop Utilization in practice]. The values of the best published runs are therefore not representative of an average job.

**How it is measured.** NVIDIA calls the substitute *Tensor FLOP Utilization*, or TFU. For each GPU and each sample,

$$
\mathrm{TFU} = \text{share of cycles with busy matrix units} \times \frac{\text{present clock}}{\text{clock behind the published peak}} ,
$$

and the value of the job is the mean over its GPUs and its running time. The clock is required because the counter counts cycles, and not seconds. An H100 whose matrix units are busy in every cycle, but at 1,500 MHz instead of 1,830, reaches only about 82% of its peak [NVIDIA 2026, Tensor FLOP Utilization, Tensor Flop Utilization].

NVIDIA compared the two measures in the training of one mixture-of-experts model on 6,144 GPUs. They agreed within one percentage point on average [NVIDIA 2026, Tensor FLOP Utilization, Tensor Flop Utilization]. The averages of 174 single jobs were also closely correlated (0.98) [NVIDIA 2026, Tensor FLOP Utilization, Tensor Flop Utilization]. This is the vendor’s own evaluation, mainly of one run. In general TFU should be the higher of the two, because it includes recomputation [NVIDIA 2026, Tensor FLOP Utilization, Tensor Flop Utilization] and padding.

The pair is therefore a useful consistency check. If the calculated utilisation is clearly higher than TFU, the formula is probably wrong, or the peak is not the appropriate one [NVIDIA 2026, Tensor FLOP Utilization, Tensor Flop Utilization in practice]. If it is much lower, recomputation and padding should be examined first.

The number format can also explain a higher value. TFU does not depend on it [NVIDIA 2026, Tensor FLOP Utilization, Tensor Flop Utilization], because the matrix units are equally busy in 8 and in 16 bits. If a run multiplies partly in 8 bits and its utilisation refers to the 16-bit peak, the utilisation can exceed TFU without any error in the formula.

**To remember.** If the calculated value is clearly higher than the counted one, the formula is wrong or the peak does not match the number format.

### Serving

A model that answers users first processes the whole prompt in one pass (prefill) and then generates the answer one token at a time (decode). Lecture 1.1 (§2) shows that prefill is compute-bound, as training is, whereas decode is memory-bound. Each phase therefore requires its own measure.

**An example.** Llama 3 8B has 8 billion parameters of 2 bytes, or 16 GB. It serves one user on an H200 GPU at 200 tokens per second. For each token it reads all 16 GB, so the memory delivers 3.2 TB per second. Its bandwidth is 4.8 TB/s, so it operates at 67% of its limit [Harvard CS2680 2026, lecture 10 slides, Model bandwidth utilization]. The utilisation of the compute units is far lower. Two operations for each parameter amount to 3.2 TFLOP/s, or 0.3% of the 16-bit peak. The 0.3% does not indicate a fault, because the memory is already well used. For decode, the course slides therefore recommend *memory bandwidth utilisation* [Harvard CS2680 2026, lecture 10 slides, Model bandwidth utilization], the bytes read per second divided by the peak bandwidth of the memory (MBU).

> **Calculation.** One user of Llama 3 8B on an H200: Bytes: 8 billion × 2 = 16 GB for each token; 16 GB × 200 = 3.2 TB/s, ÷ 4.8 = 67%; Operations: 2 × 8 billion × 200 = 3.2 TFLOP/s; 3.2 ÷ 989 = 0.3%

With many users the weights are fetched once for all their sequences, so more operations are performed for each byte. This also increases the latency for each user (see Lecture 7.1).

**To remember.** Evaluate prefill by operations (MFU), and decode by memory bandwidth utilisation (MBU).

## 3. Time lost between steps

**In short.** A large job is interrupted every few hours, because one of its many components fails. It then restarts and repeats the work since the last checkpoint. The share of time that remains, the effective training time, multiplied by the utilisation gives the performance that the job really delivers. In four large runs this was between about 14% and about 37% of the peak. If the whole job restarts after each failure, a job on 100,000 GPUs or more may lose between a third and slightly more than half of its time, by calculations with partly assumed values. The loss depends on the failure rate, the duration of a restart, and the cost of a checkpoint, and these differ between clusters.

Utilisation describes only the steps that are executed. A job on thousands of machines is interrupted many times within a few weeks. A schedule based on the step time alone therefore underestimates the duration, and the hours without progress have to be included as well.

### Effective training time

The hours in which the job made progress are divided by all hours from start to end. Meta calls this share the effective training time, “the time spent on useful training over the elapsed time” [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…]. Steps whose results were lost in a failure do not count.

Utilisation is the share of the peak that is used while the job makes progress, and the effective training time is the share of the time in which it does so. Their product is the share of the peak that becomes lasting work.

$$
\text{delivered share} \;=\; \text{utilisation} \times \text{effective training time}
$$

**An example.** In the second of its three stages Llama 3 had a utilisation of 41%, and as a whole an effective training time of more than 90% [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…]. The job therefore delivered about 37% of its peak. This is an estimate, because the other two stages had a utilisation of 43% [Grattafiori et al. 2024, Table 4] and 38%.

> **Calculation.** Share that Llama 3 delivered: 41% × 90% = 37%

Consider two invented runs on the same machines. One has a utilisation of 50% and an effective training time of 80%, and delivers 40%. The other has 42% and 97%, and delivers 41%. The second run is slower in every step and nevertheless finishes first.

> **Calculation.** Two invented runs: 50% × 80% = 40%; 42% × 97% = 41%

**To remember.** Utilisation multiplied by effective training time gives the share of the peak that the job really delivers.

Names and conditions

The word *goodput* has several meanings, and the product is valid only under certain conditions.

**One word, several meanings.** Many reports call the effective training time *goodput*, among them those on MAI-Base-2 [Frontier Pre-training at Microsoft AI, ¶10] and Beam [Team et al. 2026c, Section 6.6 Goodput]. Others use goodput for work completed per unit of time, and in serving it denotes requests answered within a latency limit. If a report states a goodput of 90%, the utilisation is usually not yet included.

**Conditions of the product.** It is exact only if the utilisation is the mean over all productive time. A value from a favourable hour leads to an overestimate. After a restart the throughput often increases slowly, and this loss may be counted only once, in the utilisation or in the effective training time. The number of accelerators must also remain constant during the run.

**Different clocks.** Most teams count from the start of the job to its end. In Beam, 1.7 of the 21.9 days were other uses of the cluster [Team et al. 2026c, Section 6.6 Goodput, ‘Tracking Interruptions and Retained Progress’]. Without them, its useful rate in the table below would be about 340 TFLOP/s instead of 312, still less than that of Llama 3. In the last fifth of the run, after several repairs, the effective training time was 92.3% [Team et al. 2026c, Table 26]. Meta’s study of its research clusters also counts the time in which a job waits in the queue [Kokolis et al. 2024, II-D Metrics]. An average over months can also conceal a bad day. ByteDance therefore adds a value for each single hour [Wan et al. 2025, 8.1. Robustness in Real Production, ‘8.1.3. Guarantee Performance’].

> **Calculation.** Beam without the 1.7 days: Effective training time: 77.0% × 21.9 ÷ 20.2 = 83.5%; 18% × 83.5% × 2,250 = 338 TFLOP/s

**To remember.** Goodput often denotes only the share of time. Check the definition before multiplying.

### Interruptions and the size of a job

In most large training jobs all accelerators work synchronously. When one of them fails, the whole job may have to restart [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…]. A single GPU fails rarely, but among sixteen thousand of them failures are frequent.

Meta counted 419 unexpected interruptions in 54 days [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…]. This is one every 3.1 hours. If the failure rate per GPU remained the same, a job of eight times the size, with 131,072 GPUs, would be interrupted every 23 minutes. An interruption costs time in two ways. The job has to restart, and it has to repeat the steps since its last checkpoint, the saved state from which it resumes. More frequent checkpoints reduce the repeated work, but writing each of them can also stall the training.

> **Calculation.** Time between interruptions: 54 days × 24 h ÷ 419 = 3.1 h, or 186 minutes; 131,072 ÷ 16,384 = 8; 186 ÷ 8 = 23 minutes

**An example.** Assume that each checkpoint stalls the job for half a minute, that the job writes one every 15 minutes, and that a restart takes 5 minutes. Meta’s report states none of these times. The interruptions occur every 186 minutes, as in Llama 3.

- Checkpoints take 0.5 of every 15 minutes, or 3.3%.
- Restarts take 5 of every 186 minutes, or 2.7%.
- Repeated work takes 7.5 of every 186 minutes, or 4.0%, because a failure occurs on average midway between two checkpoints.

Together this is 10%, so the job trains for 90% of its time. With 131,072 GPUs an interruption occurs every 23 minutes, and the three shares can no longer simply be added, because failures now also occur during a restart, or before the first new checkpoint is reached. An exact calculation with the same assumptions includes this, and leaves 55% of the time for training.

> **Calculation.** Time lost with 16,384 GPUs: 0.5 ÷ 15 + 5 ÷ 186 + 7.5 ÷ 186 = 3.3% + 2.7% + 4.0% = 10%

> **Calculation.** Exact calculation for 131,072 GPUs: Between failures, the time follows an exponential distribution with mean 23.2 minutes; One interval of 15 minutes requires on average 23.2 × e^(5 ÷ 23.2) × (e^(15.5 ÷ 23.2) − 1) = 27.4 minutes; 15 ÷ 27.4 = 55%; For 16,384 GPUs the same formula gives 90%; The simple sum would leave 43%

**Figure 3.** Time lost to interruptions. More GPUs fail more often in total, so a larger job spends a smaller share of its time in training. With the interruption rate of Llama 3 on 16,384 GPUs, training takes about 90% of the time. *Try:* increase the number of GPUs to 131,072, where training falls to 55%, and then the duration of a restart to 10 minutes, where it falls to 44%. *Simplified:* failures occur at random, at the same rate for each GPU at every size, every interruption restarts the whole job, and the times for a checkpoint and a restart are assumed. Meta reports a much smaller loss at 32,000 GPUs than the figure shows.

**Reported values.** The assumed 5 minutes are optimistic. In the run Beam on 6,144 GPUs, half of the restarts took more than 9.7 minutes until the first new step [Team et al. 2026c, Section 6.6 Goodput, ‘Tracking Interruptions and Retained Progress’]. With 10 minutes, our large job retains only 44%.

> **Calculation.** With restarts of 10 minutes: 131,072 GPUs: 44% by the exact calculation; 16,384 GPUs: 88%

Meta’s own report contradicts our calculation at one size. With 32,000 GPUs, restarting the whole job cost about 3% to 5% of the time [Salpekar et al. 2026, Section 3 Challenge: Scaling to 100K GPUs]. We calculate 16% for this size, of which the restarts alone take 5%. One reason is known. Meta’s job had 2.3 interruptions per day for each 1,000 servers [Salpekar et al. 2026, Section 2.2 Hardware Reliability], whereas Llama 3 had 3.8. With the lower rate we still calculate a loss of 11%. The remaining difference is probably due to faster restarts, or to checkpoints that cost less time than we assume. The paper does not separate the two contributions.

> **Calculation.** Our calculation for 32,768 GPUs: An interruption every 93 minutes; Exact share of training: 84%, so 16% is lost; Restarts alone: 1 − e^(−5 ÷ 93) = 5%

> **Calculation.** Meta’s interruption rate: Llama 3: 419 ÷ 54 days ÷ 2,048 servers = 3.8 a day for each 1,000 servers; 32,768 GPUs, assumed 8 in a server: 4,096 servers × 2.3 ÷ 1,000 = 9.4 a day, or one every 153 minutes; Exact share of training: 89%, so 11% is lost

With about 100,000 GPUs, the same paper expects a failure every 18 minutes and a stop of 10 minutes for each [Salpekar et al. 2026, Section 1 Introduction]. This leaves 44%, before checkpoints and repeated work are counted. It is not the same as our 44%, which rests on other assumptions. If only the affected part of the job restarts, all of it stops for 3 minutes instead of 10, the rest then continues without this part, and the share increases to 80% [Salpekar et al. 2026, Section 6.1 Stall Time and Training Efficiency]. Both shares are calculated, and not measured in a run (see Lecture 5.3).

For jobs of 100,000 GPUs or more that restart as a whole, such calculations give a loss between about a third and slightly more than half of the time. The duration of a restart has the largest influence, and we found no measured value. For smaller jobs the losses differ too much between clusters for a general value.

**To remember.** More accelerators fail more often in total, and each failure costs the restart and the work since the last checkpoint. Measure the failure rate and the duration of a restart in your own cluster, because reported losses differ widely.

The calculation in symbols, and the best interval

The three losses can be written as a formula, from which the optimal checkpoint interval follows.

Let $\tau$ be the time from one checkpoint to the next, $T_{\mathrm{ckpt}}$ the time for which a checkpoint stalls the training, $T_{\mathrm{rs}}$ the duration of a restart, and $T_{\mathrm{int}}$ the mean time between interruptions. The three losses are added:

$$
\text{lost share} \;\approx\; \frac{T_{\mathrm{ckpt}}}{\tau} \;+\; \frac{T_{\mathrm{rs}}}{T_{\mathrm{int}}} \;+\; \frac{\tau/2}{T_{\mathrm{int}}} .
$$

The first term decreases with $\tau$, whereas the third increases. The sum is smallest where the two are equal, at $\tau=\sqrt{2\,T_{\mathrm{ckpt}}\,T_{\mathrm{int}}}$. For the smaller job this is 13.6 minutes.

The sum is valid only while $\tau$ and $T_{\mathrm{rs}}$ are short compared with $T_{\mathrm{int}}$. If failures occur at random with a constant rate, and may also occur during a restart or a checkpoint, the exact effective training time is

$$
\text{effective training time} \;=\; \frac{\tau}{T_{\mathrm{int}}\; e^{T_{\mathrm{rs}}/T_{\mathrm{int}}}\,\bigl(e^{(\tau+T_{\mathrm{ckpt}})/T_{\mathrm{int}}}-1\bigr)} .
$$

For 16,384 GPUs both formulas give 90%. For 131,072 GPUs the sum would leave only 43%, and the exact form 55%. At the optimal interval, about 4.5 minutes, it is 65%. The larger job then still loses 19% to restarts and 16% to checkpoints and repeated work together. Both costs have to be reduced, by faster restarts and by checkpoints that hardly stall the training.

> **Calculation.** Optimal checkpoint interval: 16,384 GPUs, from the sum: √(2 × 0.5 × 186) = 13.6 minutes; 131,072 GPUs, from the exact form, by trying all intervals: 4.5 minutes; Training 65%, checkpoints 7%, restarts 19%, repeated work 8%

**The failure rate.** It increases with the size of a job. In two research clusters of Meta, jobs on 8 GPUs ran 47.7 days between failures, and jobs on 1,024 GPUs 7.9 hours [Kokolis et al. 2024, III Understanding Lay of the Land of Large-Scale ML Training Clusters] on average. The rate per GPU also differs between clusters, and with what is counted. For the same number of GPUs, those jobs failed about six times as often as Llama 3. Their failures include those caused by the programs of the users [Kokolis et al. 2024, III Understanding Lay of the Land of Large-Scale ML Training Clusters], without a separate number. Counted over all jobs with more than 128 GPUs, the rate of the same clusters was much lower (see Lecture 5.1 §2), so a single interval does not characterise a cluster.

> **Calculation.** Two failure rates: Llama 3: 419 ÷ (16,384 × 54 × 24 h) = 20 for each million GPU-hours; Research clusters: 1 ÷ (1,024 × 7.9 h) = 124 for each million GPU-hours; 124 ÷ 20 = 6.3

**The full cost of a restart.** In Beam a typical restart cost about an hour until the full throughput had returned [Team et al. 2026c, Section 6.6 Goodput, ‘Tracking Interruptions and Retained Progress’]. During most of this hour the job trained, only more slowly (see Lecture 5.1 §8). The calculation contains only the time until the first new step. It also excludes planned interruptions. Llama 3 had 47 of them [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…], which at 5 minutes each would add 0.3%. Lecture 5.2 (§2) derives the sum and the optimal interval.

> **Calculation.** Planned stops: 47 × 5 minutes ÷ (54 × 1,440 minutes) = 0.3%

**To remember.** Checkpoints, restarts, and repeated work can be added only while failures are rare. For very large jobs the exact form is required.

### Four runs compared

Four of the reports read for this lecture state both measures. The table multiplies them. Its last column multiplies the delivered share by the 16-bit peak of the chip.

| Run                    | Accelerators and time                               |                         Utilisation, 16-bit peak |                          Effective training time | Delivered share | Useful TFLOP/s for each GPU |
|:-----------------------|:----------------------------------------------------|-------------------------------------------------:|-------------------------------------------------:|----------------:|----------------------------:|
| Llama 3 405B           | up to 16,384 H100, time not given with these values |           41% [Grattafiori et al. 2024, Table 4] |                                    more than 90% |       about 37% |                   about 365 |
| Mistral Large 4        | 3,840 GB200, 45 days                                |      36% [Mistral Large 4, Section 2.3 Training] |    94.1% [Mistral Large 4, Section 2.3 Training] |             34% |                         847 |
| MAI-Base-2 (Microsoft) | about 16,000 GB200, 38 days                         | 21% [Frontier Pre-training at Microsoft AI, ¶10] | 89% [Frontier Pre-training at Microsoft AI, ¶10] |             19% |                         467 |
| Beam (Reflection AI)   | 6,144 GB300, 21.9 days                              | 18% [Team et al. 2026c, Section 6.5 Performance] |              77.0% [Team et al. 2026c, Table 26] |             14% |                         312 |

The first four columns contain the developers’ own values (Grattafiori et al. 2024) (Mistral Large 4) (Frontier Pre-training at Microsoft AI) (Team et al. 2026c). The last two are our calculation, with 989 TFLOP/s for the H100, 2,500 for the GB200 [Frontier Pre-training at Microsoft AI, ¶10], and the 2,250 of its report [Team et al. 2026c, Section 6.5 Performance] for Beam.

> **Calculation.** Four runs: Llama 3: 41% × 90% = 37%, × 989 = 365 TFLOP/s; Mistral Large 4: 36% × 94.1% = 34%, × 2,500 = 847 TFLOP/s; MAI-Base-2: 21% × 89% = 19%, × 2,500 = 467 TFLOP/s; Beam: 18% × 77% = 14%, × 2,250 = 312 TFLOP/s; Peaks: H100 989, GB200 2,500, and for Beam the 2,250 of its report

The last column changes the order. Mistral’s GPUs delivered more than twice the throughput of Llama 3’s, although its share of 34% is not strictly comparable because of the 8-bit products (§2). Beam’s GPUs delivered less than those of Llama 3, although they are much newer. Its 18% is the average over all steps, including the slow ones after each of 103 restarts [Team et al. 2026c, Section 6.6 Goodput, ‘Tracking Interruptions and Retained Progress’].

**To remember.** In these four runs, between about 14% and about 37% of the peak became useful work. Compare different chips by the useful rate, because their peaks differ.

## 4. Finding the cause

**In short.** Examine the whole job first, then one step on all accelerators, and only then a single kernel. In a timeline of the step, search for exposed communication and for the accelerator on which the others wait. One slow machine can delay all others. The CPU launches kernels without waiting for them, so a simple timer in the program measures the wrong quantity. In a real case, time was lost in an exchange, but the cause lay in the computation before it.

A low utilisation can be caused by an inefficient kernel, a slow machine, late data, or a badly scheduled exchange, and each requires a different remedy. A fixed order of diagnosis narrows the question quickly.

### From the whole job to one kernel

Each of the three levels determines what to examine on the next.

1.  **The job over time.** Plot the step time over days. A sudden drop in throughput indicates an event, such as a new software version or a new machine. A slow decline indicates an effect that accumulates. If the steps are fast and the job is nevertheless behind schedule, the cause lies between the steps (§3).
2.  **One step on all accelerators.** Record the activity of each of them during a few representative steps. This shows whether time is spent on computation, on communication, or on waiting, and which accelerator waits for which.
3.  **One kernel.** If the step consists mostly of computation, identify the few kernels that take the most time and determine what limits them.

After a change, the whole job is measured again.

Whether the accelerator was idle or busy (see Lecture 1.3, §7) is the first question on the second level. Changing one factor and observing whether the time follows (see Lecture 1.1, §6) tests a hypothesis on any level.

A diagnosis should not begin with a kernel. Even a kernel that runs twice as fast does not shorten the step if the accelerator then only waits longer.

**To remember.** Examine the job over time, then one step on all accelerators, and only then a single kernel.

### Reading a timeline

A *profiler* is a tool that records when each kernel began and ended. The profiler of PyTorch and NVIDIA’s Nsight Systems are two examples. Drawn as bars from left to right, this record, or *trace*, is a timeline. For a job on many accelerators, their timelines are placed below each other, with one row for computation and one for communication on each.

In an efficient step the computation rows are almost full. Most communication overlaps with computation and therefore costs little time. It is called *hidden* communication. Three patterns show where time is lost.

- **Exposed communication.** An accelerator communicates and computes nothing meanwhile, so the whole duration of the exchange is lost (exposed communication). The computation may depend on the result, or the program may have started the exchange too late.
- **One slow accelerator.** Of four accelerators, three show a long exchange, and one shows a long computation followed by a short exchange. The communication of the three is not slow. They have joined the exchange and wait in it for the last one, the straggler.
- **Waiting for data.** All rows are empty at the same time, usually at the start of the step, because the CPU has not delivered the next batch.

**Figure 4.** Where accelerators wait. In this example, accelerator 3 computes for 25 ms longer. The other three wait for it in the last exchange, and the step takes 125 ms instead of 100 ms. The figure marks the waiting time. A real trace shows only one long exchange on these three. *Try:* select the healthy step, and then compare where the gaps lie when the communication is exposed and when the data arrive late. *Simplified:* all times are invented, and a real step has many more exchanges.

The second pattern is easily misinterpreted. The traces of the three waiting accelerators attribute the lost time to communication, which directs the diagnosis to the network, although the network has no fault. Only the comparison across accelerators identifies the straggler.

**To remember.** Search for exposed communication, and for the one accelerator on which the others wait.

### Slow machines

ByteDance observed the second pattern in MegaScale, its system for training on more than 10,000 GPUs. Identical runs differed in throughput, although a micro-benchmark on single GPUs had shown no difference [Jiang et al. 2024, Section 5.1 Performance Diagnosis with CUDA Event Monitor]. The team then recorded the duration of each part of the step on every machine. About 0.5% of the machines [Jiang et al. 2024, Section 5.1 Performance Diagnosis with CUDA Event Monitor] were substantially slower than the rest. Without them, all runs reached the same peak utilisation [Jiang et al. 2024, Section 5.1 Performance Diagnosis with CUDA Event Monitor].

In another passage the report states that some servers took about 10% more time for the same forward computation [Jiang et al. 2024, Section 6.3 Problems Discovered and Fixed]. Removing them improved the utilisation by about 0.7% [Jiang et al. 2024, Section 6.3 Problems Discovered and Fixed]. The forward pass is only about a third of the computation of a step (§2), so the delay was about 3% of it, if the rest ran at the usual speed.

> **Calculation.** A slower forward pass: 2 of 6 operations for each parameter: 2 ÷ 6 × 10% = 3.3% more computing time

Such a loss reduces the utilisation and does not affect the effective training time. The timings of each machine therefore have to be monitored for as long as the job runs. Lecture 5.1 describes the underlying faults.

**To remember.** In a synchronous job, the slowest machine can delay all others. Measure by how much.

### One slow kernel

If the timeline shows few gaps and one kernel that accounts for a third of the step, the next question is whether this kernel is as fast as it can be. The answer requires two numbers, its operations and the bytes it fetches. Lecture 1.1 (§2) converts them into a lower bound on the execution time. If the kernel is close to this bound, better code will not help, and the work itself has to change, for example by a number format of lower precision. If it is far above the bound, another factor limits it. It may occupy too few compute units, in which case more work per launch helps. Or it may require a function for which the chip has little hardware, such as the exponential. Such functions have to overlap with other work (see Lecture 1.3, §4).

**To remember.** Compare the time of a kernel with the lower bound set by computation and memory. Close to it, change the work. Far above it, change the code.

### Correct timing

A simple timer reads the clock before and after the call of a kernel. The difference is far too small, because the clock runs on the CPU, and the CPU does not wait. It measures only the launch of the kernel, and not its execution [Hugging Face, Ultra-Scale Playbook, ¶598]. The program can instead synchronise, that is, wait until the GPU has finished before it reads the clock. Alternatively it can place markers in the queue, and the GPU records the time when it reaches them. Markers are preferable inside a real job, because synchronising after every kernel would remove the overlap that is to be observed.

The first steps should be excluded. Memory is still being allocated and programs are still being compiled, so it is good practice to skip these steps [Kempner Institute handbook, GPU profiling, 20.3.3.3. System-Level Profiling Using Nsight System]. A profiler adds overhead as well, so final timings should be taken in a run without it.

**To remember.** A timer in the program measures only the launch of a kernel, unless the program waits for its completion.

A correct timer in PyTorch

This example times whole training steps with the markers described above. In CUDA, NVIDIA’s programming system, they are called events.

``` sourceCode
start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
for _ in range(warmup): step()          # the slow first steps
torch.cuda.synchronize()                # finish the warm-up in every queue
start.record()
for _ in range(n): step()
end.record(); torch.cuda.synchronize()  # wait for the GPU before reading the times
ms_per_step = start.elapsed_time(end) / n
```

The first call of `synchronize()` ensures that no work of the warm-up is left in any queue. The second follows the last marker. It makes the CPU wait until the times are available, and it changes nothing in the steps. Markers observe only the queue in which they were placed. If an exchange runs in another queue, `current_stream().wait_stream(other)` before `end.record()` makes the end marker wait for that queue too.

**To remember.** Exclude the warm-up steps, mark start and end on the accelerator, and synchronise before reading the times.

Tools, and traces of thousands of accelerators

Each question about a slow step has its own tool, and full traces of large jobs are too large to store for every step.

| Question                                                       | Tool                             | Remark                                                                                                                                |
|:---------------------------------------------------------------|:---------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------|
| Where are gaps in one step?                                    | Nsight Systems, PyTorch profiler | shows the CPU, kernels, and copies on one timeline [Harvard CS2680 2026, lecture 10 slides, Nsight Systems (nsys)]                    |
| How is the time divided, and how much communication is hidden? | Holistic Trace Analysis          | reads PyTorch traces, and divides idle time by its cause [Holistic Trace Analysis documentation, Features in Holistic Trace Analysis] |
| Why is one kernel slow?                                        | Nsight Compute                   | replays each kernel to read its counters [Harvard CS2680 2026, lecture 10 slides, Nsight Compute (ncu)], so it cannot show overlap    |
| Which machine is slow?                                         | own timers for parts of the step | overhead low enough for permanent use                                                                                                 |
| Which exchange hangs?                                          | PyTorch flight recorder          | see Lecture 1.5 (§6)                                                                                                                  |

The first three rows follow the course slides and the documentation of the tools (Harvard CS2680 2026, lecture 10 slides) (Holistic Trace Analysis documentation).

**Size.** The size of a full trace increases with the job. For a model with 70 billion parameters on 512 GPUs, the PyTorch profiler wrote a file of 5.5 GB for each training step, or 451 MB when compressed [Cui et al. 2025c, Section 4 Lightweight Selective Tracing]. For thousands of accelerators this cannot be stored for every step. The team of MegaScale recorded only the execution times of critical parts of the program on each machine [Jiang et al. 2024, Section 5.1 Performance Diagnosis with CUDA Event Monitor], with negligible overhead [Jiang et al. 2024, Section 5.1 Performance Diagnosis with CUDA Event Monitor]. Such timings indicate which accelerators to trace in full. We suggest the slowest accelerator, one of its neighbours, and a healthy one with the same task.

**To remember.** At large scale, store a few timings for every accelerator and full traces for a few.

### An example: a run that becomes slower

The team of MegaScale had a run whose utilisation gradually decreased as the training progressed [Jiang et al. 2024, Section 6.3 Problems Discovered and Fixed]. The diagnosis began on the second of the three levels, one step on all accelerators, and each of its steps excludes a possible cause.

1.  **Which part grows?** The step time increased, whereas the time for the forward pass, the backward pass, and the update of the weights remained stable [Jiang et al. 2024, Section 6.3 Problems Discovered and Fixed]. The additional time therefore had to be in communication.
2.  **Which exchange?** Working backwards from the end of the step, the team identified the last collective, in which the gradients are summed [Jiang et al. 2024, Section 6.3 Problems Discovered and Fixed].
3.  **Is the network slower?** Its bandwidth was largely stable, so this was ruled out [Jiang et al. 2024, Section 6.3 Problems Discovered and Fixed]. One explanation remained: some accelerators began the exchange later than others, and all waited for the last.
4.  **Which accelerator is late?** In a small test the team measured when each accelerator arrived. It was not consistently the same one [Jiang et al. 2024, Section 6.3 Problems Discovered and Fixed], and the delay between the first and the last increased with the number of steps [Jiang et al. 2024, Section 6.3 Problems Discovered and Fixed]. This pattern does not suggest a single defective machine.
5.  **Where does the delay begin?** The team located it in the forward pass. Parts of the code took an irregular time, among them garbage collection, the clearing of unused memory [Jiang et al. 2024, Section 6.3 Problems Discovered and Fixed]. After these parts were modified or removed, the decline was no longer significant [Jiang et al. 2024, Section 6.3 Problems Discovered and Fixed].

How can the forward pass be the origin, if its time remained stable? A likely reason, in our interpretation, is that the average is unchanged when each accelerator is sometimes early and sometimes late. The exchange waits for the latest, and not for the average. This alone does not explain why the delay grew over the steps. The report states only that the operations concerned can be disturbed in the course of the training [Jiang et al. 2024, Section 6.3 Problems Discovered and Fixed]. Lecture 1.5 (§5) follows another slow run, that of SmolLM3.

**To remember.** The part in which the time is lost is not necessarily the part that causes the loss.

Errors in reading a profile

Four errors in the interpretation of a profile are documented.

**A kernel is timed in isolation.** Tools for single kernels often run one kernel alone and repeatedly, and this can overestimate its performance. On a B200, a newer GPU, the matrix products of a model took 3.19 times as long in 16 bits as in 4 bits when each was repeated in isolation [Li et al. 2026n, Section 1 Introduction]. In a real serving program the factor was 2.21 [Li et al. 2026n, Section 1 Introduction]. The repeated kernel can find its weights in the fast memory on the chip [Li et al. 2026n, Section 1 Introduction], whereas in the real step they have to be loaded from the main memory.

**A counter that describes the problem and not the kernel.** One study collected 408 profiles of matrix products of 17 shapes [Chandran et al. 2026, 3.1. Profiling Analysis for Feature Construction, ‘3.1.1. Profiling setup’]. Over all of them, the share of active compute units was correlated with the speed. Among kernels for the same shape it did not indicate which was faster [Chandran et al. 2026, 3.1. Profiling Analysis for Feature Construction, ‘3.1.2. Global correlation is often a p…]. Large products keep the chip busy and are fast, whichever kernel is used. The activity of the matrix units and the memory [Chandran et al. 2026, 3.1. Profiling Analysis for Feature Construction, ‘3.1.2. Global correlation is often a p…] remained correlated with the speed to some extent. Versions of a kernel therefore have to be compared on the same problem.

**The delay is attributed to the wrong instruction.** A profiler shows at which instruction a kernel waits. According to NVIDIA’s guide this is the instruction that requires a result, and not the one that delivers it late [NVIDIA, Nsight Compute profiling guide, 2.4.7. Warp Stall Reasons].

**The profiler slows the job.** In PyTorch, at least until early 2025, it continued to slow the job after it had been switched off [PyTorch issue 144455, 🚀 The feature, motivation and pitch]. Final timings should therefore be taken in a run in which it was never started. One user reported a loss of 15% [PyTorch issue 144455, Comment (metatema, 2025-02-05)]. The report has since been closed as completed [PyTorch issue 144455, ¶1].

**To remember.** Compare versions of one kernel on the same problem and in the real step, and time them without the profiler.

## 5. Raising performance

**In short.** Each cause of lost performance has its own remedy, so the cause has to be identified first. The gain from a change is bounded by the share of the step that it saves. In one measured step, 31.4% was exposed communication, and without it the step would be at most 1.46 times as fast. The team of Marin increased the useful work of a running job by about 37%, with several changes to its software. A higher rate is a gain only if a good model is obtained sooner.

Once the cause has been identified, several changes are usually possible. This section shows how to estimate the maximum gain of a change, and under which conditions a higher throughput benefits the training.

### Causes and remedies

The table lists six frequent causes, selected by us. Lecture 1.3 (§7) subdivides the first and the fourth.

| Cause                                | Sign                                                    | Remedies                                                             | Where                |
|:-------------------------------------|:--------------------------------------------------------|:---------------------------------------------------------------------|:---------------------|
| Memory-bound kernels                 | matrix units idle, memory busy                          | fuse small operators, use number formats of lower precision          | Lectures 1.3 and 3.4 |
| Exposed communication                | accelerators communicate and compute nothing            | start exchanges earlier, send less, distribute the model differently | Lectures 1.3 and 4.5 |
| Waiting for a straggler              | long exchanges on all but one                           | remove the slow machine, or the irregular code                       | §4, Lecture 5.3      |
| Waiting for the CPU or for data      | no kernel is running                                    | prepare batches in advance, launch many kernels with one command     | Lecture 1.3          |
| Work that the model does not require | matrix units much busier than the utilisation indicates | store more activations, fill batches with real data                  | §2, Lecture 1.1      |
| Interruptions                        | gaps between steps                                      | restart faster, optimise the checkpoint interval                     | Lectures 5.2 and 5.3 |

Lower precision accelerates a kernel, but it does not help accelerators that wait for one delayed by its data or its program. If several remedies fit the cause, Lecture 1.3 (§7) gives an order for the software: first remove what is not required, then use existing solutions, and write a new kernel last. We know of no published evaluation of such an order.

Starting an exchange earlier hides it behind computation, but hidden communication is not free (see Lecture 1.3, §5). In one set of tests on a few GPUs, a way of distributing a model that hid more of its communication was even slower, because it had to transfer so much more data [Ding et al. 2026a, Section 4.1 Perspective of a framework and library developer].

**To remember.** Identify the cause before choosing a remedy. A remedy for one cause usually has no effect on another.

### An upper bound on the gain of a change

The estimate requires a breakdown of the step into parts. Lecture 1.1 (§5) gives one from a demonstration on 384 of Huawei’s Ascend cards with two dies each: 65.1% computation, 31.4% exposed communication, and 3.5% idle time [Sun et al. 2026a, 7.3. Topology-Aware FSDP/HSDP Comparison, ‘Experiment D: 505B-Parameter Scale Demonstrati…].

Without the exposed communication, the step would take 68.6% of its former time. It would be 1 / 0.686 = 1.46 times as fast. If the idle time were eliminated instead, the job would be only 1.04 times as fast. In general, if a change saves a share $s$ of the step, the speedup is at most $1/(1-s)$. If the part is not eliminated but only shortened, only the time saved counts. A part of 60% that runs 1.5 times as fast takes 40% afterwards, so $s$ is 20%, and the step becomes 1.25 times as fast.

> **Calculation.** Removing one part of the step: 100% − 31.4% = 68.6%, and 1 ÷ 0.686 = 1.46; 100% − 3.5% = 96.5%, and 1 ÷ 0.965 = 1.04

**Figure 5.** An upper bound on the gain of a change. Eliminating a part of the step saves at most that part. In a demonstration with a model of 505 billion parameters on 384 Ascend cards (768 dies), 31.4% of the step was exposed communication. Without it, the step would be at most 1.46 times as fast. *Try:* remove the idle time, and then half of the computation, and compare the gains. *Simplified:* the rest of the step is assumed to remain unchanged. The paper gives this breakdown for the configuration, without stating which steps it covers.

If a change shortens several parts, as a format of lower precision can, the shares saved are added first. A real change usually stays below this upper bound, for three reasons. A part is seldom eliminated completely. Its removal can lengthen another part, as with hidden communication. And another activity may have been waiting behind it.

**To remember.** The speedup from a change is at most $1/(1-s)$, where $s$ is the share of the step that it saves. Often it is smaller.

### An example: improving a run while it trains

The Marin project, an open effort to train large models, trained a model of 535 billion parameters on GB200 GPUs in 2026. The training began before the software was finished. At the launch each GPU reached a utilisation of 21.5%, and later 29.4% [Marin 2026, Upgrading the Engine, Summary]. This is about 37% more useful work on the same type of GPU.

> **Calculation.** More useful work: 29.4 ÷ 21.5 = 1.37

The box below lists the steps. One change also altered what the model learns. Because of limited capacity, the first program skipped 3.4% of the assignments of tokens to experts, and the last one 0.01% [Marin 2026, Upgrading the Engine, Summary]. The gain is therefore not one of throughput alone.

Changing the software of a running job is risky, because a small fault can invalidate weeks of training. The team therefore ran every important change for 200 steps beside the previous version, and accepted it only after it had passed tests planned beforehand [Marin 2026, Upgrading the Engine, Swapping the engine mid-flight]. It compared the loss, the utilisation, and the memory [Marin 2026, Upgrading the Engine, Swapping the engine mid-flight], among others. For riskier changes it also trained a small model from the beginning beside a control [Marin 2026, Upgrading the Engine, Swapping the engine mid-flight].

Such a check is a single pair of runs. It detects faults that are large enough to appear within 200 steps. It does not prove a small gain in throughput, or that the quality of the model is exactly the same (§7).

**To remember.** Run each change beside the previous version before adopting it. One team obtained about 37% more useful work in this way, on the same type of accelerator.

One change of Marin, and three other teams

One gain in Marin can be compared with its upper bound, and three other teams have published gains of several kinds.

**Upper bound and gain in Marin.** One kind of exchange took 1.7 seconds of exposed time, about 10% of a step [Marin 2026, Upgrading the Engine, Making it fast]. The team found that the kernel for sending occupied every compute unit of the chip. A GB200 has 152 of them. The team limited this kernel to 32, and the exposed time decreased to 0.8 seconds [Marin 2026, Upgrading the Engine, Making it fast]. About 5% of the step was saved, so by our rule the change can gain at most about 5.6%. The team lists a gain of 2.8% [Marin 2026, Upgrading the Engine, Making it fast]. The post does not state which of the three reasons named above explains the difference.

> **Calculation.** Upper bound for one change of Marin: Length of a step: 1.7 s ÷ 10% = 17 s; Saved: 1.7 − 0.8 = 0.9 s, or 5.3% of the step; 1 ÷ (1 − 0.053) = 1.056, or 5.6% faster

**The steps in Marin.** After a change to a new program for the exchange between the experts, the limited kernel described above increased the utilisation to 24.1% [Marin 2026, Upgrading the Engine, Swapping the engine mid-flight]. A faster kernel for attention, together with a smaller change, increased it to 26.8% [Marin 2026, Upgrading the Engine, Swapping the engine mid-flight], and more efficient kernels for the experts to 29.4% [Marin 2026, Upgrading the Engine, Swapping the engine mid-flight].

**MegaScale (ByteDance).** On 256 GPUs, the utilisation for a model of 175 billion parameters increased from 47.7% to 65.3% [Jiang et al. 2024, Table 3]. The first two changes altered the model, and the last one tripled the batch and used another optimiser. The changes to the system alone, from 53.3% to 62.3%, account for 9.0 of the 17.6 points.

> **Calculation.** Changes to the system alone in MegaScale: 62.3 − 53.3 = 9.0 points; 65.3 − 47.7 = 17.6 points

**A.X K1 (SK Telecom).** In tests on 64 nodes, the rate increased from 95 [Cheon et al. 2026 (A.X K1), Table 2] to 302 TFLOP/s for each GPU. Most of the gain was due to a different distribution of the model over the GPUs [Cheon et al. 2026 (A.X K1), Table 2]. The report calls the initial value a reference point for the optimisation [Cheon et al. 2026 (A.X K1), Section 3.4 Parallelism Configuration], measured under the limits of its network. A threefold gain over such a baseline says little about other systems.

**Solar Open (Upstage).** On B200 GPUs the throughput increased from 4,000 to 7,200 TPS [Park et al. 2026 (Solar Open), Section 3.3 Engineering Optimization], a unit that the report does not define. One step was the correction of a fault. A function switched to 32-bit numbers and did not restore the previous format, so that the following matrix products ran in 32 bits [Park et al. 2026 (Solar Open), Section 3.3 Engineering Optimization, ‘Router Dtype Restoration’]. The correction gained 13.7% [Park et al. 2026 (Solar Open), Section 3.3 Engineering Optimization, ‘Router Dtype Restoration’].

**To remember.** Changes to the model or the batch are not gains of the software, so report them separately.

### Speed and the goal of training

The goal of training is a good model in a short time. A faster step usually contributes to it, but there are three cases in which it does not.

**More tokens are required.** A larger batch increases the utilisation of the accelerators. Beyond a certain size the model hardly learns more from each step, so the training may take longer although the throughput increases (see Lecture 4.5).

**The quality of the model degrades.** A format of lower precision or a new data loader can impair the result. The team of SmolLM3 replaced its data loader, and the drops in throughput disappeared, but the loss became noisier [Hugging Face, Smol Training Playbook, Long run (3.2M steps), ‘Mystery \#3—The Noisy Loss’]. The new one read the sequences of each document one after the other [Hugging Face, Smol Training Playbook, Long run (3.2M steps), ‘Mystery \#3—The Noisy Loss’], so a single long document of poor quality could fill a whole batch.

**The measure itself changes.** If a team simplifies its model, each token requires fewer operations. The throughput in tokens per second can then increase while the utilisation decreases, because it counts only the operations that the model requires.

The benchmark MLPerf Training therefore measures the time until a model reaches a given quality (see Lecture 1.6, §5). For a very large model such a test cannot be repeated for each change, and only a comparison of short runs is feasible.

**To remember.** Judge a change by the time to a good model, and not by the operations per second. A faster step is no gain if it requires more tokens or degrades the model.

## 6. Correct and reproducible results

**In short.** A faulty chip can deliver a wrong number without any alarm, while its throughput appears normal. Such errors are detected by repeating a computation and comparing the results. Correct programs can also give different results, because rounding makes a sum depend on its order, and on a busy server the order can change with the number of other requests. Results can be made deterministic. In training this has cost at most about 4% after optimisation of the kernels, and in serving between 4% and several times the usual time.

None of the measures introduced so far detects a wrong result. The hardware may compute incorrectly, which is rare. Or two correct computations may differ in their last digits, which is common. Detecting the first requires an understanding of the second, since both appear as a small difference between two numbers.

### Wrong results without an alarm

Occasionally a chip returns a wrong product, and no error is reported. This is called silent data corruption: the hardware produces an incorrect result without triggering any alarm [Lei et al. 2026 (AEGIS), Section 1 Introduction]. The memory of a GPU is protected against changed bits, whereas the arithmetic units mostly are not.

Such an event is rare for one chip, but not for a large job. With checks in its production training, ByteDance identified 18 cases in 35 million GPU-hours [Lei et al. 2026 (AEGIS), Section 1 Introduction]. At this rate a job on 16,384 GPUs would encounter one about every five days. In Llama 3, 6 of the 419 unexpected interruptions [Grattafiori et al. 2024, Table 5] were attributed to it.

> **Calculation.** Time between cases in a large job: 35 million ÷ 18 = 1.9 million GPU-hours for one case; ÷ 16,384 GPUs = 119 hours, or about 5 days

No measure of throughput can reveal such a fault, because a wrong product takes as long as a correct one. The loss is not a reliable indicator either. Some faults cause a sudden increase, but its normal fluctuations can mask others [Lei et al. 2026 (AEGIS), Section 2.1 LLMTraining at Scale]. Such a fault is detected by repeating a computation and comparing the results. The second computation can be a repetition on another chip, or a cheaper check. For a matrix product, one sums the rows of the first matrix, multiplies this single row by the second matrix, and compares the product with the sum of the rows of the result. If the two disagree by more than rounding allows, one of them is wrong. Lecture 1.6 (§3) shows how large a difference due to rounding can be, and Lecture 5.4 describes the checks.

**To remember.** A chip can, though rarely, compute wrong results without an alarm, and the throughput does not reveal it. Silent data corruption is detected by repeating a computation and comparing the results.

### The same question, different answers

A computer stores only a fixed number of digits, and rounds after each operation. Two correct computations may disagree for this reason.

**A small example.** A computer stores three digits and has to add 1,000, 4, and −1,000. From left to right, 1,000 + 4 is 1,004, which is rounded to 1,000. Then 1,000 − 1,000 is 0. In another order, 1,000 − 1,000 is 0, and 0 + 4 is 4. The results are 0 and 4. Neither is a fault of the program. In practice the difference usually lies in the last digits.

> **Calculation.** Three digits, two orders: (1,000 + 4) − 1,000: 1,004 is rounded to 1,000, and the result is 0; (1,000 − 1,000) + 4 = 4

A matrix product consists of many long sums, and a kernel may distribute a sum over several compute units and add the partial sums at the end. The order of the additions then depends on how the sum was divided.

Nevertheless, the same matrix product on the same data gives the same bits [He 2025, Thinking Machines blog, Defeating Nondeterminism in LLM Inference], because the kernel divides it in the same way. This holds as long as the chip and the software remain the same. Training has exceptions. One is the backward pass of a common attention kernel [He 2025, Thinking Machines blog, When are atomic adds needed?], in which several threads add into the same memory location in the order in which they arrive, and this order changes from run to run.

A server combines the requests of many users into one batch, and the batch size depends on how many arrive. For a different size, the library may select another kernel or another way to divide the sums. The numbers of one user then change in the last digit because of the other requests. For a single token this usually has no effect. A long answer, however, has many tokens, and sooner or later two candidates are almost equally likely. The last digit then decides between them, and from that point on the answers diverge.

Thinking Machines Lab demonstrated this with a model of 235 billion parameters. The same prompt was submitted 1,000 times with greedy decoding, which always selects the most likely token. There were 80 different answers, and the most frequent one occurred only 78 times [He 2025, Thinking Machines blog, How nondeterministic are completions?]. All were identical for the first 102 tokens [He 2025, Thinking Machines blog, How nondeterministic are completions?]. With kernels that always add in the same order, whatever the batch, all 1,000 answers were identical [He 2025, Thinking Machines blog, How nondeterministic are completions?].

**To remember.** Do not expect identical answers from a busy server. Rounding makes a sum depend on its order, and the order can depend on the other requests.

How the batch changes the order

The batch size can change the order of additions, and a kernel can be designed to avoid this.

Each number in the result of a matrix product is a sum along one dimension, called $K$ by kernel authors. Normally each compute unit is assigned a tile, a rectangular piece of the result, and computes its sums alone, in a fixed order. The other dimensions, among them the batch, only determine the number of tiles.

If the batch is small, there are too few tiles for all compute units. An efficient kernel then divides the sums themselves. Several compute units each add a part of $K$, and the partial sums are added afterwards. This is a split-K product. The order of the additions now differs from that in a large batch, and so do the last digits. Attention during decode has the same problem, since its shapes often require such a split [He 2025, Thinking Machines blog, Batch-invariant attention].

A kernel has batch invariance if the result for one sequence does not depend on the other sequences in the batch. The authors obtain it for matrix products by using one kernel configuration for all shapes [He 2025, Thinking Machines blog, Batch-invariant matrix multiplication], and for attention by fixing the size of each part, so that a sequence is always divided at the same places [He 2025, Thinking Machines blog, Batch-invariant attention].

**To remember.** A result is independent of the batch only if each sum is always divided in the same way.

### The cost of deterministic results

A run is *deterministic*, or repeatable, if a second run with the same input gives the same bits. A faulty program can reproduce its fault exactly, so determinism does not imply that the result is correct. But if a run is known to be deterministic, any difference indicates a fault (see Lecture 1.5, §7).

The order of additions has to be fixed in every kernel, and also in the collectives in which accelerators sum their results. All random choices have to be identical too. Some fast kernels must be replaced for this purpose, which causes the overhead.

**In training.** NVIDIA measured the overhead for its training library. In one large model, deterministic steps initially took about 17% longer. After optimisation of the kernels it was 2% [NVIDIA 2026, deterministic pretraining, Optimization journey]. ByteDance reports no measurable loss of throughput [Zheng et al. 2026 (SDCs in the Wild), Section 1 Introduction] in its own production.

**In serving.** Here determinism is harder to obtain, because the batch changes continuously. In a test with a smaller model, the kernels of Thinking Machines Lab required 42 seconds, against 26 with the usual ones [He 2025, Thinking Machines blog, Performance], or 1.6 times as long. Without an improved attention kernel it was 55 seconds [He 2025, Thinking Machines blog, Performance], and the authors had not made much effort to optimise their kernels [He 2025, Thinking Machines blog, Performance]. In a later method with settings tuned to the load, the latency per token was 1.04 to 1.17 times the usual one, against 1.67 to 10.3 times with the deterministic modes that two serving programs offer [Xin et al. 2026, Abstract]. The authors measured this themselves.

> **Calculation.** Deterministic serving: 42 ÷ 26 = 1.6

Determinism justifies its cost in the diagnosis of faults, in a comparison of two chips, in audits, and in reinforcement learning, where the training program has to reproduce the numbers of the program that generated the answers (see Lecture 6.6). An ordinary chat service can usually operate without it. Its answers then vary slightly, mostly in wording and occasionally in substance.

**To remember.** In training, determinism cost at most about 4% after optimisation of the kernels, and often 2% or less. In serving it cost from 4% to several times the usual time. Use it where two runs must agree exactly.

The measurements behind this price

The measured overhead of determinism differs between the sources. NVIDIA compares deterministic training with the fastest nondeterministic version, with everything else equal [NVIDIA 2026, deterministic pretraining, Establish a controlled baseline].

| Model or test                                         | Initial overhead |                                                                           After optimisation of the kernels |
|:------------------------------------------------------|-----------------:|------------------------------------------------------------------------------------------------------------:|
| Nemotron 3 Ultra                                      |        about 17% |                   2%, and 1.5% on 3,072 GPUs [NVIDIA 2026, deterministic pretraining, Optimization journey] |
| Test model                                            |        about 60% |                                 37%, then 2% [NVIDIA 2026, deterministic pretraining, Optimization journey] |
| Large Nemotron model, 2,432 GPUs                      |        not given | about 2%, with identical bits over 800 steps [NVIDIA 2026, deterministic pretraining, Optimization journey] |
| One kernel for the gradients of the weights, 256 GPUs |        not given |                                   about 3.6% [NVIDIA 2026, deterministic pretraining, Optimization journey] |

ByteDance’s value is less than 0.01%, much lower than these. The baselines differ. NVIDIA uses its fastest software as the baseline. ByteDance does not describe the kernels of the two versions that it compares. If both use nearly the same kernels, a difference close to zero is to be expected. This explanation is ours.

In attention the overhead arises in the backward pass. A deterministic mode of the kernel FlashAttention-4 makes the additions to the shared gradient follow one another in a fixed order [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design, ¶41], and this kernel then reaches at most about 85% to 90% of its usual throughput [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design, ¶41].

Determinism was validated only within the same hardware and software [NVIDIA 2026, deterministic pretraining, Validate the fix], and a small overhead on a few GPUs may be larger at full scale [NVIDIA 2026, deterministic pretraining, Validate optimization at scale]. In serving, the settings have to be tuned. Without this, one model was served up to 233% more slowly [Xin et al. 2026, Section 8.3 Invariance and Serving, ‘Ablating the tuner’] than with tuning.

**To remember.** Before comparing two such overheads, check the baseline against which each was measured.

Faults in serving programs

Two companies have reported faults in serving programs that changed answers without an alarm.

**AI21** trained a model with answers that the serving program vLLM had generated. The team observed that its training program and vLLM gave different probabilities for the same answers [AI21, vLLM integer overflow post, TL;DR]. One kernel of vLLM computed wrong memory addresses, but only when a large number of cache slots were in use [AI21, vLLM integer overflow post, TL;DR]. There was no crash and no warning, only wrong numbers [AI21, vLLM integer overflow post, The bug].

**Anthropic.** In August and September 2025, three faults degraded some answers of Anthropic’s model Claude [Anthropic 2025, postmortem, ¶1]. One of them belongs to the subject of this section. A fast, approximate method to find the most likely tokens sometimes gave “completely wrong results, but only for certain batch sizes and” certain configurations of the model [Anthropic 2025, postmortem, A closer look at the XLA compiler bug]. The fault appeared and disappeared with unrelated circumstances, such as whether a debugging tool was enabled [Anthropic 2025, postmortem, A closer look at the XLA compiler bug]. Anthropic changed to the exact method and accepted a small loss of efficiency [Anthropic 2025, postmortem, A closer look at the XLA compiler bug].

The account does not name slower answers as a symptom, and the company’s own evaluations did not show the degradation that users were reporting [Anthropic 2025, postmortem, Why detection was difficult]. Lecture 7.6 treats these and other cases.

**To remember.** One fault was revealed by a comparison of two programs, and the others by the quality of the answers. Both checks have to run continuously, as the measurement of throughput does.

## 7. Comparing two versions

**In short.** Two runs of the same program do not take exactly the same time. Different machines are one reason, but runs on the same machines can differ too. One run of the baseline and one of the new version cannot prove a small gain. Run both on the same machines, repeat this pair on other machines, and analyse the differences within the pairs. About ten pairs are required if the gain equals the standard deviation of these differences, and about 34 if it is half as large. The new version is faster if the whole confidence interval of the mean difference lies above zero.

Most improvements of a large job are small, often a few per cent. Two runs without any change can differ by as much. This ordinary variation has to be known before a small gain can be interpreted.

### Variation between runs

The steps of one run usually take nearly the same time, but whole runs can differ. When ByteDance repeated the same training job, on more than 10,000 GPUs, the throughput differed although the configuration was identical [Jiang et al. 2024, Section 5.1 Performance Diagnosis with CUDA Event Monitor]. Each run had been allocated other machines, and a few of these were slow (§4).

For serving there are published values. One study repeated the same benchmark five times on a server with eight AMD MI325X GPUs. At the load with the highest throughput, the *run-to-run variation*, the standard deviation of single runs relative to their mean, was below 0.5% for two of four models, 4.0% for a third, and 11.7% for the fourth [Georgiou 2026, Table 24]. A gain of 2% would be clearly visible in the first two cases and undetectable in the last.

Two rules follow. **Count runs, and not steps.** A thousand steps of one run share the same machines. They determine very precisely how fast this run was, but contain little information about the next one. **Compare in pairs.** Within a pair, the baseline and the new version run one after the other on the same allocation of machines. A slow machine then delays both, and hardly affects the difference.

Pairs on the same machines provide no information about other machines. The next pair should therefore use another set, and begin with the other version, in case the second run of a pair is always slightly faster.

**To remember.** Count runs and not steps. Use the same machines within a pair, and other machines for the next pair.

### Planning the number of pairs

The number depends on two quantities. One is the gain $\delta$ that the comparison should be able to detect. The other is the *standard deviation of the differences* $\sigma$. Each pair gives one difference between the baseline and the new version. To calculate $\sigma$, take the distance of each difference from their mean, square the distances, add them up, divide by the number of pairs less one, and take the square root. It is not the run-to-run variation of single runs. The number of pairs is about

$$
n \;\approx\; 8 \times \left(\frac{\sigma}{\delta}\right)^{2} + 2 .
$$

The factor of 8 is a convention. With it, a real gain of size $\delta$ is detected in 80% of cases, which is called the power of the test. If there is no difference at all, one is reported by mistake in 5% of cases, half of them as a gain. Lecture 8.1 (§2) derives the formula. The two extra pairs are required because $\sigma$ itself is only estimated from a few runs.

> **Calculation.** Where the 8 comes from: At most 5% false positives, two-sided: 1.96; Power of 80%: 0.84; (1.96 + 0.84)² = 7.84, or about 8

> **Calculation.** Number of pairs with an estimated standard deviation, t distribution: Gain equal to the standard deviation: 10 pairs find it in 80% of cases, 9 pairs in 75%; Gain half the standard deviation: 34 pairs find it in 81% of cases; Five pairs, gain equal to the standard deviation: 40%

If the gain equals the standard deviation, this gives ten pairs. For a gain of half the standard deviation it gives 8 × 2² + 2 = 34. Reducing the standard deviation, for example with a fixed clock frequency, often costs less than additional runs.

**To remember.** About ten pairs are required if the gain equals the standard deviation of the differences, and about 34 if it is half as large.

### One comparison from beginning to end

A team has developed a new kernel and wants to determine whether it shortens the training step. All numbers in this example are invented.

1.  **Choose the relevant gain.** A change to the running job justifies its risk only from about 1%, so $\delta$ is 1%.
2.  **Estimate the standard deviation.** The *baseline* runs against itself in five pairs, each on other machines. The second run of the pairs saves 1.0, −1.2, 0.4, −0.8, and 0.8% of the step time. The mean is close to zero, as expected, and the standard deviation is 1.0%. [Calculation: Baseline against itself: Mean of the 5 differences: 0.04; Standard deviation: root of (sum of squared distances from the mean ÷ 4) = 0.98; Standard error: 0.98 ÷ √5 = 0.44; Critical value for 5 pairs: 2.78, and 2.78 × 0.44 = 1.22; 95% interval: −1.2% to 1.3%] Five pairs give only a rough estimate, and a careful team would plan with a larger value. For simplicity, this example retains 1.0%.
3.  **Fix the number of pairs.** The formula gives 8 × 1² + 2 = 10. The number is not changed later. Stopping as soon as the result appears favourable would report chance as a gain more often than planned.
4.  **Run the pairs.** The new version saves 1.9, 0.4, 1.6, −0.5, 2.3, 0.9, 1.4, 0.2, 1.8, and 1.0%.
5.  **Calculate.** The mean is 1.1%, and the standard deviation of the ten differences is 0.87%. Another ten pairs would give a slightly different mean. This uncertainty is measured by the standard error, the standard deviation divided by the square root of the number of pairs, 0.87 ÷ √10 = 0.28%. The *95% confidence interval*, a range that contains the true saving in 95% of such tests, extends 2.26 standard errors to each side, here 0.6%. The critical value 2.26 applies to ten pairs (box below). The interval is therefore 1.1 ± 0.6, from 0.5% to 1.7%. [Calculation: The ten pairs: Mean of the 10 differences: 1.10; Standard deviation: root of (sum of squared distances from the mean ÷ 9) = 0.87; Standard error: 0.87 ÷ √10 = 0.28; Critical value for 10 pairs: 2.26, and 2.26 × 0.28 = 0.62; 95% interval: 0.5% to 1.7%]
6.  **Decide.** If the whole interval lies above zero, the new version may be called faster, as is the case here. If the interval contained zero, nothing would be shown in either direction, and if it lay below, the new version would be slower.

The kernel is faster, and the best estimate of the saving is 1.1%. The test does not show that it saves the required 1%, because 0.5% is still possible. To show that as well, a new test would have to be planned, and it would require hundreds of pairs if the true saving is 1.1%, because this is so close to 1%.

The first five pairs alone had almost the same mean, 1.1%. Their interval, however, extends from −0.3% to 2.6%, with a critical value of 2.78 for five pairs, and contains zero. The same measured gain would have proved nothing.

> **Calculation.** The first five pairs: Mean of the 5 differences: 1.14; Standard deviation: root of (sum of squared distances from the mean ÷ 4) = 1.16; Standard error: 1.16 ÷ √5 = 0.52; Critical value for 5 pairs: 2.78, and 2.78 × 0.52 = 1.44; 95% interval: −0.3% to 2.6%

The formula applies to a planned test, and the interval to a completed one. Lecture 1.6 (§4) makes the same distinction for the opposite question, whether a change does *no* harm.

**To remember.** Calculate the mean of the differences, plus and minus the critical value times standard deviation ÷ √pairs. If this interval lies above zero, the new version is faster.

The critical value, single runs, and outliers

The critical value depends on the number of pairs, and the standard deviation depends on what the two runs share and on outliers.

**The critical value.** It is taken from the t distribution and depends on the number of pairs: 2.78 for 5, 2.26 for 10, 2.09 for 20, and 2.03 for 34. With only five pairs, a gain equal to the standard deviation would be detected in about 40% of cases.

**Single runs and differences.** If the two runs of a pair are independent, the standard deviation of their difference is 1.4 times that of a single run, and about twice as many pairs are required as the formula gives with the value for single runs. If a slow machine delays both in the same way, the difference varies less. The differences themselves should therefore be measured.

**Outliers.** Most run times are similar, and a few are much longer because of one slow machine. Such an outlier shifts the mean and inflates the standard deviation. One can remove the slow machine for both versions and report it. Alternatively one can compare medians, the values in the middle, for which the formula and the interval above are not valid. Excluding a run only because it does not fit is not permissible. Lecture 8.1 (§3) treats small samples.

**To remember.** Measure the differences within the pairs, and not the variation of single runs.

### Judging a published claim

Readers can seldom repeat the runs behind a published claim. Five questions indicate how reliable a claim of higher performance is.

1.  **Was the workload the same?** Model, batch size, sequence length, and number format should be equal. A larger batch or a changed model is a different experiment (§5).
2.  **Was the baseline well tuned?** The best comparison is with the fastest known version on the same hardware.
3.  **Which peak?** A percentage requires its number format and its counting convention (§2).
4.  **Which period?** A value from the best hour is not the average of a month, and the time between steps may be missing (§3).
5.  **Was the result verified?** A faster version must reach the same loss, or give answers of the same quality (§6).

**An example.** An invented page states: “Our software doubles the utilisation, from 20% to 40%.” If the first value refers to the 8-bit peak of an H100 and the second to the 16-bit peak, both correspond to the same throughput, and nothing was gained.

If a question has no answer, a short test on one’s own job is more informative than the published number.

**To remember.** Ask for the same workload, a well-tuned baseline, a stated peak, a stated period, and a verified result.

## 8. Energy

**In short.** The energy per token is the power divided by the throughput in tokens per second. A job that delivers a higher throughput at the same power therefore uses less energy for each token. Published figures often include more than the chip, and they are comparable only if they cover the same components. Decode is memory-bound, so a lower power limit hardly increases its latency.

A faster version usually also requires less energy for the same work, and the saving can be calculated from the measurements of the earlier sections. An accelerator draws power also while it waits, though less than when it computes, so lost time costs energy as well.

### Energy per token

Power is energy per second, measured in watts. If a chip draws a certain power and generates tokens at a certain rate, the energy for one token is the power divided by the tokens per second [Harvard CS2680 2026, lecture 10 slides, Energy per token].

**An example.** In the serving example from §2, whose source calculated 22%, each H100 generates 3,040 tokens per second [Harvard CS2680 2026, lecture 10 slides, Achieved per GPU] for many users of Llama 2 70B together. Its power limit is 700 watts [NVIDIA 2022, Hopper architecture post, H100 L2 cache]. If it draws all of this, one token costs 700 / 3,040 = 0.23 joules, and 500 tokens cost 0.032 watt-hours.

> **Calculation.** Energy of the chip alone: 700 W ÷ 3,040 tokens a second = 0.23 J for each token; × 500 tokens = 115 J; ÷ 3,600 = 0.032 Wh

**To remember.** Energy per token is power divided by throughput. A higher throughput at the same power means less energy for each token.

What a published figure includes

A figure for the chip alone is much lower than one for a whole service. The 0.032 watt-hours cover only the chip while it computes. The host also requires power, and so do idle machines that are held ready for peak load, and the cooling of the building.

Google measured all of these components for a median text prompt to its Gemini app in May 2025. The total was 0.24 watt-hours [Elsworth et al. 2025, Section 4.1 Gemini Energy Consumption]. For comparison with other studies, the same paper also applies a narrower boundary: only the active accelerators, and only the most energy-efficient tenth of the data centres [Elsworth et al. 2025, Section 3.2 Energy Measurement Methodology]. This gives 0.10 watt-hours [Elsworth et al. 2025, Section 4.1 Gemini Energy Consumption]. Lecture 8.6 (§5) compares more figures, with water and carbon.

**To remember.** Before comparing two figures, check which components and which sites they include. Google’s own two for one prompt are 0.10 and 0.24 watt-hours.

### Less power at the same speed

A chip can be configured to stay below a power limit. It then lowers its clock frequency, and the matrix units compute more slowly. This increases the time for prefill, which is compute-bound. Decode, in contrast, is memory-bound (§2), so the clock of the matrix units has little influence. The researchers behind Splitwise, a serving system that separates the two phases, measured both. The latency of prefill increased substantially under a power limit [Patel et al. 2023, III-F Power utilization]. Decode showed almost no increase in latency when the limit was reduced from 700 to 350 watts [Patel et al. 2023, III-F Power utilization].

The study measured latency and not energy. If a memory-bound chip already draws less than the limit, no energy is saved, but the building can be designed for less power. If the two phases run on separate machines, each can have its own limit (see Lecture 7.3).

**To remember.** For memory-bound work, a lower power limit costs little time. How much energy it saves has to be measured.

## 9. Summary

**In short.** Measure the utilisation and the effective training time, identify the largest loss, estimate the maximum gain of a remedy, make one change, and verify both the result and the gain. State with every number what it includes.

For a job that appears too slow, the lecture gives one procedure.

1.  **Measure the delivered performance.** Calculate the utilisation from the tokens per second, and multiply it by the effective training time. The percentage of `nvidia-smi` is no substitute. For decode, use the memory bandwidth instead of operations (§1 to §3).
2.  **Identify where the time is spent.** Examine the job over days, then one step on all accelerators, then one kernel. The cause may lie in an earlier part than the loss (§4).
3.  **Estimate the gain.** A change that saves a share $s$ of the step makes it at most $1/(1-s)$ times as fast. If this is little, choose another remedy (§5).
4.  **Change one factor and verify the result.** Run the new version beside the baseline, and compare the loss as well as the throughput. A chip can compute wrong results without an alarm, so a long run requires checks that repeat a computation (§5, §6, Lecture 5.4).
5.  **Prove the gain.** Measure the standard deviation of the differences with the baseline alone, and choose the number of pairs. Run both versions in pairs, and calculate the confidence interval of the mean difference. If it lies above zero, the new version is faster (§7).
6.  **Report it so that others can use it.** State the workload, the baseline, the peak, the period, and how the result was verified. For energy, state which components are included (§7, §8).

In the four runs of §3 the effective training time lay between 77% and 94%, without a clear relation to their size. For much larger jobs it is expected to decrease, unless restarts become faster.

**To remember.** Measure, identify the cause, estimate the gain, change one factor, verify the result, and state what the number includes.

## 10. Open questions

- **How much of the peak can a large job attain?** Single matrix products reached about three quarters of it on an H100 in one benchmark, and up to 80% to 90% in others. The large runs in this lecture remain well below. How much of the gap is unavoidable is not known, because few reports give a breakdown of their step time.
- **How should utilisation be reported?** There is no common convention for the peak, for attention, or for runs with several number formats. Until there is one, published values can be compared only with caution.
- **What is the effective training time of a complete run on 100,000 accelerators?** Meta’s 44% for restarting the whole job and 80% for restarting a part (§3) are calculated. We found no record of a whole run of this size.

## 11. Check yourself

**Explain**

1.  A dashboard shows 100% utilisation on all GPUs, but the training makes little progress. How is this possible?
2.  A user submits the same question twice to the same service and receives two different answers, although the service uses greedy decoding. No component is faulty. What is the explanation?

**Estimate**

3.  Each GPU of a job processes 100 tokens per second. The model has 300 billion parameters, and the 16-bit peak is 989 TFLOP/s. What is the utilisation? The job is interrupted every 200 minutes, a restart takes 10 minutes, and a checkpoint every 20 minutes stalls the job for 1 minute. What is the effective training time, and what share of the peak does the job deliver?
4.  In your step, 20% of the time is exposed communication. A colleague promises to halve it. What is the maximum speedup of the job?

**Diagnose**

5.  A timeline shows three accelerators with long exchanges and one with a short exchange. A colleague wants to replace the network cables. What do you answer, and what do you examine next?
6.  The step time is stable, but the training is a week behind schedule. Where do you search for the cause?

**Decide**

7.  A vendor offers software that increases the utilisation from 30% to 45%. Which questions do you ask before you buy it?
8.  A change should save 1% of the step time, and the differences within pairs of runs have a standard deviation of 2%. You can afford ten pairs. What do you do?
9.  In eight pairs, a new version saved 0.6, 2.4, −1.3, 1.5, 3.0, −0.4, 1.8, and 0.4% of the step time. Is it faster? The critical value for eight pairs is 2.36.

Answers

1.  The default value indicates only that some kernel is running. A small kernel that waits for data from another GPU is sufficient. Examine the counters for the matrix units and the memory, and the throughput in tokens per second (§1).
2.  The number of other requests was different, so the server used another batch size and added the numbers in another order. Two tokens were almost equally likely, and the last digit decided between them (§6).
3.  The model requires 6 × 300 billion = 1.8 TFLOP for each token, so 100 tokens per second are 180 TFLOP/s, or 18% of 989. Checkpoints cost 1/20 = 5%, restarts 10/200 = 5%, and repeated work 10/200 = 5%. The effective training time is 85%, and the job delivers about 15% of the peak. The simple sum is sufficiently accurate here, since the exact calculation gives 86% (§2, §3). [Calculation: Exact effective training time in question 3: 200 × e^(10 ÷ 200) × (e^(21 ÷ 200) − 1) = 23.3 minutes for each interval of 20 minutes; 20 ÷ 23.3 = 86%]
4.  Only the time saved counts. Half of 20% is 10% of the step, so the job becomes at most 1/(1 − 0.10) = 1.11 times as fast (§5).
5.  The three are probably waiting inside the exchange for the fourth, which joins late. The network is not necessarily slow. Compare the computation times on all four, and determine what takes longer on the fourth (§4).
6.  Between the steps. List the interruptions, the duration of each restart, and the work repeated after it, and calculate the effective training time. Then determine whether the checkpoint interval is too long or the restarts are too slow (§3).
7.  Was it the same model with the same batch size? To which peak, and to which number format, do both values refer? Was the baseline well tuned? Over which period? Was the loss compared? Then test it on your own job (§7).
8.  The formula requires 8 × 2² + 2 = 34 pairs, so ten will probably not be conclusive. Reduce the standard deviation first, by removing slow machines and fixing the clock frequency. If it decreases to 1%, ten pairs are sufficient. Otherwise do not claim the gain (§7).
9.  The mean is 1.0%, and the standard deviation is 1.4%. The standard error is 1.4 ÷ √8 = 0.5%, and 2.36 times this is 1.2%. The confidence interval extends from −0.2% to 2.2% and contains zero, so the gain is not shown. A conclusive answer requires a new test with more pairs. By the formula, a gain of 1% requires about 19 (§7). [Calculation: Exercise 9: Mean of the 8 differences: 1.00; Standard deviation: root of (sum of squared distances from the mean ÷ 7) = 1.45; Standard error: 1.45 ÷ √8 = 0.51; Critical value for 8 pairs: 2.36, and 2.36 × 0.51 = 1.21; 95% interval: −0.2% to 2.2%]

## 12. Limits of the evidence

**In short.** Most numbers were published by the operators or vendors of the systems, each with its own counting convention. They indicate the size of an effect more reliably than they rank systems. Some of the calculations are ours and rest on assumed values.

Almost all numbers in this lecture were reported by the companies that built or operated the systems, and they cannot be verified independently. Four limitations are the most important.

- **Counting conventions differ.** The utilisation and effective training time in §2 and §3 follow the conventions of each report. Some differences are not stated.
- **A single breakdown.** The breakdown of a step in §5 is from one demonstration, reported by the developers of its software. Its shares are not typical values.
- **Assumed losses.** The times for checkpoints and restarts in §3 are our assumptions, and the failure rate is that of one run. Meta’s reported loss at 32,000 GPUs is far smaller than the one we calculate.
- **Vendors evaluate their own methods.** This concerns the substitute for utilisation and the overhead of deterministic training (NVIDIA and ByteDance), and the overhead in serving (the authors of the methods).

Descriptions without a coloured underline are common engineering knowledge or our own summary.

**To remember.** Use these numbers for the size of an effect, and not to rank systems, because each operator applies its own counting convention.

Table of evidence

| Result                                                                    | Source                            | Kind of source                        | Year                |
|:--------------------------------------------------------------------------|:----------------------------------|:--------------------------------------|:--------------------|
| Counters, tools, and the serving example                                  | Harvard CS2680, slides            | course                                | 2026                |
| Utilisation, interruptions, and effective training time of Llama 3        | Llama 3                           | technical report                      | 2024                |
| Counting convention, and two measures of utilisation                      | PaLM                              | technical report                      | 2022                |
| Less recomputation                                                        | Korthikanti et al.                | paper                                 | 2022                |
| Measured rates of matrix products, and the noisier loss                   | Smol Training Playbook            | account by the team                   | 2025                |
| Three runs on newer chips                                                 | Mistral Large 4, MAI-Base-2, Beam | technical reports                     | 2026                |
| Substitute from counters, and values of a fleet                           | NVIDIA                            | company post                          | 2026                |
| Failures by size of job                                                   | Kokolis et al. (Meta)             | paper                                 | 2024                |
| Loss at 32,000 GPUs, and effective training time near 100,000, calculated | Salpekar et al. (Meta)            | paper                                 | 2026                |
| Slow machines, and the run that became slower                             | MegaScale (ByteDance)             | paper                                 | 2024                |
| Breakdown of a step                                                       | Sun et al.                        | preprint by the developers            | 2026                |
| Kernels in isolation and in a real step                                   | Li et al.                         | preprint                              | 2026                |
| Counters across kernels                                                   | Chandran et al.                   | preprint                              | 2026                |
| More overlap with slower steps                                            | CCL-Bench                         | preprint                              | 2026                |
| Improvements during a run                                                 | Marin                             | project post                          | 2026                |
| Silent data corruption                                                    | AEGIS (ByteDance)                 | paper                                 | 2026                |
| Different answers to one question, and the time for identical ones        | Thinking Machines Lab             | lab post                              | 2025                |
| Overhead of deterministic training                                        | NVIDIA, ByteDance                 | company post, paper                   | 2026                |
| Faults in serving programs                                                | AI21, Anthropic                   | company posts                         | no year given, 2025 |
| Overhead of deterministic serving                                         | Xin et al.                        | preprint by the authors of the method | 2026                |
| Variation between identical runs in serving                               | Georgiou et al.                   | preprint                              | 2026                |
| Energy of a prompt                                                        | Elsworth et al. (Google)          | company paper                         | 2025                |
| Power limits in prefill and decode                                        | Splitwise                         | paper                                 | 2023                |

## Further reading

- Jiang et al., *MegaScale* (2024), §5 and §6.3: how a team identifies slow machines and hidden causes in a job on more than 10,000 GPUs (Jiang et al. 2024).
- Hugging Face, *The Smol Training Playbook* (2025): measured throughput of an H100, and how a small team used it for its plan (Hugging Face, Smol Training Playbook).
- Open Athena, *Upgrading the Engine in Flight* (2026): the improvements of the Marin run, one by one, with their gains (Marin 2026, Upgrading the Engine).
- He and Thinking Machines Lab, *Defeating Nondeterminism in LLM Inference* (2025): why a server gives different answers, with small programs to try (He 2025, Thinking Machines blog).
- Chowdhery et al., *PaLM* (2022): the origin of utilisation as it is used here, with its counting convention (Chowdhery et al. 2022).

## References

- AI21, vLLM integer overflow post. Stride and Prejudice: How a 32-bit overflow corrupted a CUDA kernel (and stayed hidden for weeks). https://www.ai21.com/blog/vllm-cuda-integer-overflow/
- Anthropic 2025, postmortem. A postmortem of three recent issues. https://www.anthropic.com/research/a-postmortem-of-three-recent-issues
- Chandran et al. 2026. Hardware-Aware Features for CUTLASS Kernel Selection. https://arxiv.org/abs/2609.35587
- Cheon et al. 2026 (A.X K1). A.X K1 Technical Report. https://arxiv.org/abs/2601.09200
- Chowdhery et al. 2022. PaLM: Scaling Language Modeling with Pathways. https://arxiv.org/abs/2204.02311
- Cui et al. 2025c. Flare: Anomaly Diagnostics for Divergent LLM Training in GPU Clusters of Thousand-Plus Scale. https://arxiv.org/abs/2502.05413
- Ding et al. 2026a. CCL-Bench 1.0: A Trace-Based Benchmark for LLM Infrastructure. https://arxiv.org/abs/2605.06544
- Elsworth et al. 2025. Measuring the environmental impact of delivering AI at Google Scale. https://arxiv.org/abs/2508.15734
- Frontier Pre-training at Microsoft AI. Frontier Pre-training at Microsoft AI. https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/
- Georgiou 2026. Architecture-Aware LLM Inference Optimization on AMD Instinct GPUs: A Comprehensive Benchmark and Deployment Study. https://arxiv.org/abs/2603.10031
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Harvard CS2680 2026, lecture 10 slides. Modern AI Systems: Agents and System Optimizations. https://cs2680.seas.harvard.edu/slides/10_llm_serving_basics_2b.pdf
- He 2025, Thinking Machines blog. Defeating Nondeterminism in LLM Inference. https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/
- Holistic Trace Analysis documentation. Holistic Trace Analysis. https://hta.readthedocs.io/
- Hugging Face, Smol Training Playbook. The Smol Training Playbook: The Secrets to Building World-Class LLMs. https://huggingfacetb-smol-training-playbook.hf.space/
- Hugging Face, Ultra-Scale Playbook. The Ultra-Scale Playbook. https://nanotron-ultrascale-playbook.static.hf.space/
- Jiang et al. 2024. MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs. https://arxiv.org/abs/2402.15627
- Kempner Institute handbook, GPU profiling. 20.3. GPU Profiling. https://handbook.eng.kempnerinstitute.harvard.edu/s5_ai_scaling_and_engineering/scalability/gpu_profiling.html
- Kokolis et al. 2024. Revisiting Reliability in Large-Scale Machine Learning Research Clusters. https://arxiv.org/abs/2410.21680
- Korthikanti et al. 2022. Reducing Activation Recomputation in Large Transformer Models. https://arxiv.org/abs/2205.05198
- Lei et al. 2026 (AEGIS). Safeguarding LLM Training at Scale: Online SDC Detection and Insights from 35 Million GPU Hours. https://www.usenix.org/system/files/osdi26-lei.pdf
- Li et al. 2026n. Dissecting NVIDIA Blackwell: Tensor Memory And The Limits Of Isolated Kernel Benchmarks. https://arxiv.org/abs/2612.19167
- Marin 2026, Upgrading the Engine. Upgrading the Engine in Flight: Improving Expert Parallelism during Marin 535B-A23B Pre-Training. https://openathena.ai/blog/upgrading-the-engine-in-flight/
- Mistral Large 4. Mistral Large 4. https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/main/assets/technical_report.pdf
- Moroni et al. 2026 (MinervaE). MinervaE: Training an Open-Source Multilingual MoE with Two Pivot Languages. https://arxiv.org/abs/2612.27322
- NVIDIA 2022, Hopper architecture post. NVIDIA Hopper Architecture In-Depth. https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/
- NVIDIA 2026, deterministic pretraining. Scale Bitwise-Deterministic Pretraining with NVIDIA Megatron Core. https://developer.nvidia.com/blog/scale-bitwise-deterministic-pretraining-with-nvidia-megatron-core/
- NVIDIA 2026, Tensor FLOP Utilization. Measure GPU Compute Efficiency at Scale with NVIDIA Tensor Flop Utilization. https://developer.nvidia.com/blog/measure-gpu-compute-efficiency-at-scale-with-nvidia-tensor-flop-utilization/
- NVIDIA, Nsight Compute profiling guide. 2. Profiling Guide#. https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html
- Park et al. 2026 (Solar Open). Solar Open Technical Report. https://arxiv.org/abs/2601.07022
- Patel et al. 2023. Splitwise: Efficient generative LLM inference using phase splitting. https://arxiv.org/abs/2311.18677
- PyTorch issue 144455. [Profiler]Close CUPTI by default after pytorch profiling ends (pytorch/pytorch #144455). https://github.com/pytorch/pytorch/issues/144455
- Reddi 2026. MLSYSIM: First-Principles Infrastructure Modeling for Machine Learning Systems. https://arxiv.org/abs/2607.02558
- Salpekar et al. 2026. Training LLMs with Fault Tolerant HSDP on 100,000 GPUs. https://arxiv.org/abs/2602.00277
- Shah et al. 2024. FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision. https://arxiv.org/abs/2407.08608
- Sun et al. 2026a. HyperParallel-FSDP: Topology-Aware Fully Sharded Training with Layout-Driven Muon on Ascend SuperPods. https://arxiv.org/abs/2609.21594
- Tao et al. 2026. Supercharging Olmo-core for Efficient and Scalable MoE Training. https://arxiv.org/abs/2611.18956
- Team et al. 2026c. Beam Model Technical Report. https://arxiv.org/abs/2611.26358
- Wan et al. 2025. Robust LLM Training Infrastructure at ByteDance. https://arxiv.org/abs/2509.16293
- Xin et al. 2026. Detent: Batch-Invariant LLM Serving and RL Rollouts at Near-Stock Speed. https://arxiv.org/abs/2611.10611
- Zheng et al. 2026 (SDCs in the Wild). SDCs in the Wild: Characterizing and Diagnosing SDC-defective GPUs in Production LLM Training (Operational Systems). https://www.usenix.org/system/files/osdi26-zheng.pdf
