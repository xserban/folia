# Combining forms of parallelism

Source: https://xserban.github.io/folia/frontier-systems/posts/f4-5-composing-parallelism/ · Version 0.25 (2026-12-27) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Grattafiori et al. 2024, Table 3], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*This lecture explains how the ways of dividing a model are combined for one training job, and how a team chooses the combination: which layouts the memory and the batch allow, how their steps are estimated and placed on the links of a cluster, and how the estimate is compared with measurements. Choose a depth at the top of the page: Intuition (a short summary before each section, and no equations), Mechanism (the default, with worked numbers), or Research (adds the tests of planning programs and of training across sites). Closed boxes contain tables and details, and the text can be understood without them. Terms with a dotted underline have a short definition on hover. A small number after a statement leads to a note that names the source and the place in it. This lecture builds on 1.1 and 1.4, which estimate and measure a step, and on Lectures 4.1 to 4.4, one for each way of dividing.*

## Introduction

Lectures 4.1 to 4.4 each treat one way of dividing the training of a model over many accelerators. Data parallelism, sharded or not, gives each group of accelerators its own part of the batch. Tensor parallelism divides the matrices of every layer, a pipeline divides the stack of layers, and expert parallelism distributes the experts of a layer. Each of these ways reaches a limit when it is used alone. A frontier model is therefore trained with several ways at once, and the team that trains it has to decide how many accelerators each way receives.

This lecture explains how that decision is made. It does not derive the cost of each way again. Where a cost is needed, it is stated in one line, with a reference to the lecture that derives it. The new subject is the combination of the ways.

The decision is followed from beginning to end for one published run, the training of Llama 3 405B on 8,192 GPUs. The report on this run states the layout that was chosen, but not the alternatives that were rejected or the reasons. We therefore reconstruct the decision with the methods of Part 4 and compare the result with the published figures. Where our estimate and the report differ, at least one of our assumptions has to be replaced by a measurement.

**Outline.** After the background section, §1 lists the possible layouts and excludes those that exceed the memory. §2 estimates the step of the others, and §3 places their groups on the links of a cluster. §4 compares the estimate with the reported rates and describes how teams test their plans. §5 extends the layout to several buildings and to sites that exchange only after many steps, §6 treats the compression of these exchanges, and §7 reads published runs as whole systems.

marks what to remember. opens one of our own calculations. A blue line in the margin marks the running example.

A layout assigns a number of accelerators to each way of dividing a model. Memory excludes some layouts, and an estimate of the step chooses between the others, until a measurement confirms or corrects it.

## Background: four ways of dividing, and the running example

**In short.** Each way of dividing a model holds a different part of the training state on each accelerator and sends different data. Tensor parallelism exchanges in every layer and needs the fastest links. A pipeline sends small messages between stages but leaves the stages idle at the start and end of a step. Data parallelism sends the gradients once per step, and sharded weights before each use, and can hide both behind computation. The running example is Llama 3 405B on 8,192 H100 GPUs, with eight GPUs per layer, 16 stages, and 64 copies.

### What each way divides and sends

A training job is divided over a group of accelerators in several ways at once. The number of accelerators that one way divides among themselves is its *degree*. We write $t$ for tensor parallelism, $p$ for the number of pipeline stages, $c$ for context parallelism, and $d$ for data parallelism. Lectures 4.1 to 4.4 derive what each way costs. The table collects only what this lecture needs.

| Way                                           | What a member holds                        | What it sends, and when                                                                                   | Treated in            |
|:----------------------------------------------|:-------------------------------------------|:----------------------------------------------------------------------------------------------------------|:----------------------|
| Data parallelism, sharded or not              | the whole model, or its share of the state | gradients once per step, weights before use if sharded                                                    | Lecture 4.1           |
| Tensor parallelism, with sequence parallelism | a part of every matrix of a layer          | four sums of the activations for each layer and sequence, two in the forward and two in the backward pass | Lecture 4.2 §1 and §2 |
| Context parallelism                           | a part of the tokens of a sequence         | keys and values in every layer                                                                            | Lecture 4.2 §3        |
| Pipeline                                      | consecutive layers                         | one message per micro-batch and stage boundary, and idle time at the start and end of a step              | Lecture 4.3           |
| Expert parallelism                            | some of the experts of a layer             | tokens to their experts and back, in every layer with experts                                             | Lecture 4.4           |

The rows differ in two respects that decide the rest of this lecture. The first is how often a way sends. Tensor parallelism sends in every layer, and the next matrix product has to wait for the result. Data parallelism sends the gradients once per step, and if it is sharded, also the weights before each use. A program can start the exchange of one layer while another layer computes (see Lecture 4.1 §2). The second is what the way saves. Data parallelism divides the batch between the copies, but not the activations of one sequence, and it divides the weights only if it is sharded. Tensor parallelism and the pipeline divide the weights, and expert parallelism those of the experts. The activations of one sequence in a layer are divided only by tensor parallelism with sequence parallelism, and by context parallelism.

Ways whose next computation has to wait for an exchange in every layer need fast links. Data parallelism can use slower links, because its exchanges can be hidden behind computation.

### The running example

Llama 3 405B has 126 layers of width 16,384 [Grattafiori et al. 2024, Table 3]. It was trained on 8,192 H100 GPUs with tensor parallelism over 8, 16 pipeline stages, and data parallelism over 64, with 32 sequences of 8,192 tokens for each pipeline and 430 TFLOP/s on each GPU [Grattafiori et al. 2024, Table 4].Batch of the running example \| 64 pipelines × 32 sequences = 2,048 sequences \| 2,048 × 8,192 tokens = 16.8 million tokens Later the run was continued on 16,384 GPUs with 128 copies of the model. Each server has eight GPUs, connected by links that carry up to 450 GB/s for each GPU and direction, and each GPU has its own connection of 400 Gbit/s [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.1 Training Infrastructure’], or 50 GB/s, to the network between servers.

We use the rates that all lectures of Part 4 use. A GPU computes at 494.5 TFLOP/s, half of its peak rate of 989 TFLOP/s. Inside a server we calculate with 370 GB/s, which was measured for very large messages, and with 150 GB/s, measured for messages of 58 MB. The two give a range. Between servers we use 50 GB/s for each GPU. This value applies to a group with one GPU in each server (a rail group in Lecture 4.1), whose whole exchange crosses the network. In a group of whole servers (a whole-server group in Lecture 4.1), each server can first add up its own values, so that only the sums cross the network (see Lecture 4.2 §1). For every group we therefore state how many of its GPUs share a server.

The running example processes 2,048 sequences of 8,192 tokens in each step, on 8 × 16 × 64 GPUs.

## 1. Which layouts are possible

**In short.** The degrees of all ways multiply to the number of accelerators, and the batch has to be divided among the copies of the model. These two conditions leave a short list of layouts. Memory then excludes some of them. For the running example, four stages leave no room for activations, a pipeline without tensor parallelism stores the activations of whole layers and exceeds the memory, and our count makes eight stages a borderline case. Sixteen and 32 stages fit, as do tensor parallelism over two servers and a layout without a pipeline. Memory decides which layouts remain, but it does not choose between them.

This section lists the combinations of degrees that the hardware and the batch allow, and removes those whose training state does not fit. §2 estimates the step of the others.

### The degrees multiply

Each accelerator of a job belongs to exactly one group of each way. If eight GPUs divide every layer, sixteen such groups form a pipeline, and 64 pipelines process different data, then $8 \times 16 \times 64$ GPUs take part. In general

$$
t \times c \times p \times d = G ,
$$

where $G$ is the number of accelerators and $t$, $c$, $p$, and $d$ are the degrees of tensor, context, pipeline, and data parallelism from the background section.GPUs of the chosen layout \| 8 × 16 × 64 = 8,192 A layout is therefore a factorisation of $G$, and raising one degree lowers another. Doubling the stages of the running example from 16 to 32 halves the weights that each GPU holds, but it leaves only 32 copies of the model for the same 8,192 GPUs.

Expert parallelism does not appear in the product. It divides the experts within the GPUs that the other ways already use, so that a model with experts has two layouts, one for the layers with experts and one for the others. §7 shows this for DeepSeek-V3.

The degrees multiply to the number of accelerators. More of one way leaves fewer accelerators for the others.

### The batch limits the number of copies

Each copy of the model processes its own share of the batch. If the batch has $B$ sequences, each of the $d$ copies receives $B/d$ of them and, with one sequence in each micro-batch, has $B/d$ micro-batches to fill its pipeline. In the running example, $2{,}048/64 = 32$. This is the link between the degrees and the optimisation. More copies leave fewer micro-batches, and the idle share of a pipeline grows (see Lecture 4.3 §1). With $d = 2{,}048$ every copy would receive a single sequence. Data parallelism alone, with the state divided over whole servers, is the first choice of Lecture 4.1 §8 if each GPU receives at least one whole sequence. Here it would need 8,192 copies for 2,048 sequences and is therefore not possible. The GPUs of a copy have to divide its layers, its stack of layers, or both.

The batch itself cannot be raised freely to make room for more copies. Up to a certain size, a larger batch reaches the same loss in fewer steps with little additional computation, and beyond it the additional sequences are largely wasted. The size at which this happens is called the critical batch size. Kaplan and colleagues found that it grows as the loss falls: a loss lower by $13\%$ roughly doubles it [Kaplan et al. 2020, Figure 10]. This is one reason to increase the batch during training. Llama 3 began with 4M tokens in a batch, in sequences of 4,096 [Grattafiori et al. 2024, Section 3.4 Training Recipe, ‘3.4.1 Initial Pre-Training’], and reached 16M, or 16.8 million, tokens once 2.87T tokens had been processed [Grattafiori et al. 2024, Section 3.4 Training Recipe, ‘3.4.1 Initial Pre-Training’]. The report gives other reasons: stability at the beginning and efficiency later [Grattafiori et al. 2024, Section 3.4 Training Recipe, ‘3.4.1 Initial Pre-Training’]. The number of copies is therefore bounded by the batch that the optimisation allows at each stage of the run, and the layout of the running example is the one for the largest batch.

The batch is shared by all copies of the model. More copies leave fewer micro-batches for each pipeline, and the batch cannot grow beyond what the optimisation uses well.

The critical batch size as a formula

Kaplan and colleagues describe the trade between steps and sequences by one relation. If $S$ steps with batch $B$ reach a given loss, and $S_{\min}$ and $E_{\min}$ are the smallest number of steps and of training sequences that can reach it, then $S$ and $E = BS$ obey a simple relation [Kaplan et al. 2020, Section 5.1 Adjustment for Training at B crit ​ ( L ) Brm crit(L)]

$$
\left(\frac{S}{S_{\min}} - 1\right)\left(\frac{E}{E_{\min}} - 1\right) = 1 ,
$$

and the critical batch size is $B_{\mathrm{crit}} = E_{\min}/S_{\min}$ (Kaplan et al. 2020). Solving the relation for the two quantities gives

$$
S = S_{\min}\left(1 + \frac{B_{\mathrm{crit}}}{B}\right), \qquad E = E_{\min}\left(1 + \frac{B}{B_{\mathrm{crit}}}\right).
$$

At the critical batch size a run needs twice the minimum number of steps and twice the minimum data. At a quarter of it, the run needs five times the minimum steps but only 1.25 times the data. At four times the critical size it needs 1.25 times the steps and five times the data, so most of the additional accelerators would be spent on sequences that do not improve the model.

The values of the critical batch size in the paper were measured on models of up to about a billion parameters, and later work has measured other values. The relation shows the direction of the trade, and the batch of a frontier run is chosen by experiment (see Lecture 3.3 §5).

Below the critical batch size, more copies of the model shorten training at little cost. Above it, they mainly consume data.

### What a GPU has to hold

For each candidate layout, the memory of one GPU is estimated in three parts. We assume that each GPU keeps its share of the weights in 16 bits for the whole step and sums its gradients over the micro-batches in a buffer of 32 bits. The report supports this without stating it completely: the run keeps the gathered weights after the forward computation, so that they need not be gathered again for the backward pass [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.2 Parallelism for Model Scaling’] and sums the gradients of the micro-batches in FP32 [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.2 Parallelism for Model Scaling’]. These take 6 bytes for each parameter of the GPU’s share. The master copy and the two moments of the optimiser, 12 bytes for each parameter, are divided over the $d$ copies (see Lecture 4.1 §1). The third part is the activations, which the first stage of a pipeline holds for many micro-batches at once. Lecture 4.3 estimated them at 73 GB for the running example (§1 there), and at 82 GB with eight chunks of layers on each GPU (§2 there). We assume eight chunks for every pipeline of 16 stages, and in general $128/p$ chunks of one layer each. Recomputing the inexpensive operations removes about a third of them (see Lecture 4.1 §6). The count presupposes sequence parallelism, which the report does not mention. Without it, the activations would be about three times as large (see Lecture 4.3 §1).

**Four stages.** With $t = 8$ and $p = 4$, each GPU holds 12.7 billion parameters. The weights and gradients alone occupy 76 GB.Weights, gradients, and optimiser state with 4 stages \| 405 billion ÷ (8 × 4) = 12.7 billion parameters on each GPU \| Weights, 2 bytes: 25.3 GB \| Sum of the gradients, 4 bytes: 50.6 GB \| Master copy and moments, 12 bytes ÷ 256: 0.6 GB \| Together: 76.5 GB No room is left for activations, so this layout is excluded, and every layout with fewer stages as well.

**Sixteen stages.** Each GPU holds 3.16 billion parameters, and their state occupies 19.6 GB. The first stage holds 82 GB of activations, or 54 GB if the inexpensive operations are recomputed.Activations with 16 stages \| One layer, one sequence, on each GPU: 34 × 8,192 × 16,384 ÷ 8 = 570 MB \| First stage: 16 micro-batches × 8 layers × 570 MB = 73 GB \| Eight chunks: 73 GB × (1 + 15 ÷ 128) = 82 GB \| Without the inexpensive ones: two thirds, or 54 GB By our count, the layout fits only with this recomputation, at 74 GB.

The second result conflicts with the report. The run could process sequences of 8K tokens with no activation checkpointing [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.2 Parallelism for Model Scaling’], that is, without recomputation. At least one of our assumptions therefore does not hold for this run. The report names two differences: the first chunk of the first stage contains only the embedding [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.2 Parallelism for Model Scaling’], so that this stage has seven layers, and tensors that are no longer needed are released early [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.2 Parallelism for Model Scaling’]. The first does not resolve the conflict, because the second stage has eight layers and would still hold 80 GB of activations.Embedding in the first chunk \| First stage: 16 micro-batches × 7 layers × 570 MB = 64 GB \| Second stage, which starts one chunk later and receives gradients one chunk earlier: 8 × 16 + 15 − 2 = 141 activations of a layer \| 141 × 570 MB = 80 GB For the early release, the report gives no amount (see Lecture 4.3 §1). If the state is counted correctly, all activations took at most 60 GB in place of our 82.

How far do the verdicts depend on this? The exclusion of four stages does not, because the weights and gradients alone fill the memory. With activations smaller by the same factor, eight stages would fit if the inexpensive operations are recomputed, whereas a pipeline without tensor parallelism would still need 92 GB.Verdicts with a smaller count \| Room for the activations with 16 stages: 80 − 19.6 = 60.4 GB, or 74% of 82 GB \| Eight stages: 38.6 + 0.74 × 51.3 = 77 GB \| 128 stages without tensor parallelism: 19.6 + 0.74 × 97.4 = 92 GB With this smaller count, only the verdict on eight stages would therefore change. The report gives only an upper limit. The layout without tensor parallelism would also fit if the activations were less than 62% of our count.Limit without tensor parallelism \| Room for the activations: 80 − 19.6 = 60.4 GB \| 60.4 ÷ 97.4 = 62%

The same calculation applied to all candidates gives the following table. All of them use the 8,192 GPUs and the batch of 2,048 sequences.

| $t$ | $p$ | $d$ | Micro-batches |              Parameters on a GPU |                                  State | Activations, all / without inexpensive | Verdict                                    |
|--------:|--------:|--------:|--------------:|---------------------------------:|---------------------------------------:|:---------------------------------------|:-------------------------------------------|
|       8 |       4 |     256 |             8 |                     12.7 billion |                                  77 GB | 75 / 50 GB                             | excluded by memory                         |
|       8 |       8 |     128 |            16 |                      6.3 billion |                                  39 GB | 77 / 51 GB                             | 90 GB by our count: borderline             |
|       8 |      16 |      64 |            32 |                      3.2 billion |                                  20 GB | 82 / 54 GB                             | fits with recomputation; the chosen layout |
|       8 |      32 |      32 |            64 |                      1.6 billion |                                  10 GB | 91 / 60 GB                             | fits with recomputation                    |
|       1 |     128 |      64 |            32 |                      3.2 billion |                                  20 GB | 146 / 97 GB                            | excluded by memory                         |
|      16 |       8 |      64 |            32 |                      3.2 billion |                                  20 GB | 39 / 26 GB                             | fits                                       |
|       8 |       1 |   1,024 |   1 pass of 2 | 0.4 billion of a layer at a time | 0.8 GB, and 4 GB for the layers in use | whole layers recomputed: 10 GB         | fits                                       |

Two rows need a comment. Without tensor parallelism, each GPU stores the activations of whole layers for the 32 micro-batches in progress.Activations without tensor parallelism \| One layer, one sequence: 34 × 8,192 × 16,384 = 4.56 GB \| 32 micro-batches in progress × 4.56 GB = 146 GB \| Two thirds of it: 97 GB The layout fails even though its weights fit easily. The last row has no pipeline: every layer is divided over the eight GPUs of a server, and all weights and states are divided over 1,024 copies, each with two sequences (see Lecture 4.1 §3). Only the inputs of the layers are kept, and each layer is recomputed in the backward pass, so that the memory falls to 14 GB.Memory without a pipeline \| State, all of it divided: 405 billion ÷ 8 × 16 bytes ÷ 1,024 = 0.8 GB \| Weights of three layers in use: 3 × 0.4 billion × 2 bytes = 2.4 GB \| Gradients of one layer, 4 bytes: 1.6 GB \| Inputs of 126 layers for 2 sequences: 8.5 GB \| One recomputed layer: 1.1 GB \| Together: 14 GB The price is a third more computation, which §2 includes.

Memory therefore leaves five layouts, one of them uncertain. It does not say which of them is fastest.

Memory excludes layouts with too few stages, and layouts that store whole layers. It leaves several candidates whose speed has to be estimated.

Models with an image encoder

Most models that accept images contain two parts of very different size: an encoder of about a billion parameters, which processes single pictures, and the language model. One layout does not suit both, because matrices of the small encoder divided over eight GPUs would be so narrow that the exchange outweighs the saving. Recent systems therefore give the encoder a layout of its own.

In one arrangement both parts share all GPUs, one after the other. A step then has three phases: the forward pass of the encoder, both passes of the language model, and the backward pass of the encoder [DeepSeek-AI et al. 2026b, Section 3.1 Training Infrastructure, ‘End-to-End Parallelism’], and the encoder does not compute in the second phase, in which the language model keeps the layout that it has for training on text alone [DeepSeek-AI et al. 2026b, Section 3.1 Training Infrastructure, ‘End-to-End Parallelism’]. In the other arrangement the encoder receives GPUs of its own. In a comparison by NVIDIA with a language model of 120 billion parameters, sharing the GPUs was still the better choice [Karnati et al. 2026, Section 4 Experimental results] for encoders of 1 and 3 billion parameters, and separate GPUs were better from 6 billion on. Treating the encoder simply as the first layers of the language model was costly: ByteDance measured a throughput lower by $60.6\%$ and $52.9\%$ [Xue et al. 2026 (MegaScale-Omni), Section 7.3 Ablation Studies, ‘Performance Breakdown’] on two workloads. Lecture 3.5 §4 compares the two arrangements.

At the border between the two layouts, the gradients have to take exactly the reverse path of the activations. A wrong mapping may yield tensors whose shapes are correct [Karnati et al. 2026, Section 1 Introduction], and training then continues without an error. The test of Lecture 1.5 §3, a comparison with a run on a single GPU, detects this.

A part of the model that differs greatly in size receives a layout of its own. The border between the layouts has to be tested, because a wrong mapping causes no error.

## 2. Estimating the step

**In short.** The step of each remaining layout is estimated in the order of Lecture 1.1: computation, exchange inside the layers, idle time of the pipeline, and the part of the data-parallel exchange that is not hidden. For the chosen layout this gives 12.4 to 15.3 s, depending on the bandwidth inside a server. Tensor parallelism over two servers would take about a quarter to a third longer, and a layout without a pipeline about a quarter longer. The other candidates differ by less than the effects that the estimate omits, so only a measurement can rank them.

The time of a step is not measured for every candidate, because each test occupies thousands of GPUs. It is first estimated from the parts that Lectures 4.1 to 4.3 derive, and only the most promising layouts are measured. The estimate follows Lecture 1.1 §5 and is a range, because the bandwidth inside a server is uncertain.

### Adding up the parts

**Computation.** A training step of the running example processes 16.8 million tokens. At 6 operations for each parameter and token (see Lecture 1.1 §1) and half of the peak rate, the 8,192 GPUs need 10.1 s.Computation of one step \| 6 × 405 billion × 16.8 million tokens = 40.8 × 10¹⁸ operations \| ÷ (8,192 × 494.5 TFLOP/s) = 10.1 s This is the same for every layout that divides the work evenly and does not recompute whole layers. The recomputation of the inexpensive operations, which most of the layouts need by our count, adds less than 5% (see Lecture 4.1 §6) and is neglected.

**Exchange inside the layers.** Each GPU takes part in four sums for each layer it holds and each sequence that passes through it, and sequence parallelism adds a quarter (see Lecture 4.2 §1 and §2). With eight layers and 32 sequences, a GPU sends 601 GB inside its server, which takes 1.6 s at 370 GB/s and 4.0 s at 150 GB/s.Exchange inside the layers \| One sum in a ring of eight: 1.75 × 268 MB = 470 MB \| 4 sums × 8 layers × 32 sequences × 470 MB = 481 GB \| A quarter more for sequence parallelism: 601 GB \| ÷ 370 GB/s = 1.6 s, ÷ 150 GB/s = 4.0 s The next matrix product waits for each sum, so we count this time in full.

**Idle time of the pipeline.** With eight chunks on each GPU and 32 micro-batches, a stage is idle for 15 ÷ 256 of its working time, or 0.7 to 0.8 s (see Lecture 4.3 §2).Idle time of the pipeline \| 15 ÷ (8 chunks × 32 micro-batches) = 5.9% of the working time \| (10.1 + 1.6) × 0.059 = 0.7 s, (10.1 + 4.0) × 0.059 = 0.8 s The messages between the stages, 17 GB for each GPU in a step, are sent while other chunks compute.

**Data-parallel exchange.** Each GPU gathers its weights once and sums its gradients in 32 bits over the data-parallel group (see Lecture 4.1 §3). The group has one GPU in each server, so all 18.7 GB cross the network, which takes 0.37 s at 50 GB/s.Data-parallel exchange \| 405 billion ÷ 128 = 3.16 billion parameters on each GPU \| 63/64 × 3.16 billion × (2 + 4) bytes = 18.7 GB \| ÷ 50 GB/s = 0.37 s Most of it runs while the last micro-batches compute. At the lower end of the range we take it as hidden, at the upper end as exposed. The 50 GB/s are the rate of the data sheet, and tests between servers have reached less (see Lecture 4.1).

**Sum.** The step takes between 12.4 and 15.3 s.Estimated step \| Lower end: 10.1 + 1.6 + 0.7 = 12.4 s \| Upper end: 10.1 + 4.0 + 0.8 + 0.4 = 15.3 s

The range is wide, and its width comes almost entirely from the exchange inside the layers. The bandwidth inside a server is therefore the first quantity to measure, before any other part of the estimate is refined.

Estimate a step as computation, exchange inside the layers, idle time, and exposed data-parallel exchange. Give the result as a range, and find the input that makes the range wide.

### Comparing the candidates

The same calculation for the other layouts that fit gives Figure 1. Two of them are clearly slower. The first is tensor parallelism over 16 GPUs in two servers. Each group consists of two whole servers. If the communication library adds up inside each server first, only these sums cross the network (see Lecture 4.2 §1). Each GPU, however, now holds 16 layers in place of eight and takes part in twice as many sums. The exchange inside the layers takes 5.0 to 9.7 s, and the step 15.2 to 20.4 s, a quarter to a third longer than with the chosen layout.Tensor parallelism over 16 GPUs in two servers \| 4 sums × 16 layers × 32 sequences = 2,048 sums \| Inside each server, as with eight GPUs: 2,048 × 470 MB × 1.25 = 1,203 GB, or 3.3 to 8.0 s \| Between the servers: 2,048 × 268 MB ÷ 8 × 1.25 = 86 GB, ÷ 50 GB/s = 1.7 s \| Together: 5.0 to 9.7 s The second is the layout without a pipeline. Its whole layers have to be recomputed, and each GPU takes part in the sums of all 126 layers for its two sequences. The step takes 15.7 to 18.9 s, about a quarter longer.Step without a pipeline \| Computation with recomputed layers: 4/3 × 10.1 = 13.4 s \| Exchange inside the layers: 4 sums × 126 layers × 2 sequences × 470 MB = 474 GB \| With sequence parallelism and the recomputed forward pass, 14 trips in place of 8: 829 GB, or 2.2 to 5.5 s \| Together: 15.7 to 18.9 s \| Gathers and gradients: 50.6 billion × (2 + 2 + 4) bytes ÷ 50 GB/s = 8.1 s, less than the computation We take its gathers and the exchange of its gradients as hidden, because they need less time than the computation, in the forward pass (2.0 against 3.4 s) as well as in the backward pass (6.1 against 10.1 s). This presupposes that the network provides at least 30 GB/s for each GPU across the whole cluster.Hidden exchanges without a pipeline \| Forward pass: 50.6 billion × 2 bytes ÷ 50 GB/s = 2.0 s, against 10.1 ÷ 3 = 3.4 s \| Backward pass with recomputation: 50.6 billion × 6 bytes ÷ 50 GB/s = 6.1 s, against 10.1 s \| Smallest bandwidth: 50.6 billion × 8 bytes ÷ 13.4 s = 30 GB/s

The remaining three layouts differ mainly in their idle time and their data-parallel exchange. With 32 stages, the idle share doubles to 12%, and the step takes 13.1 to 16.0 s. With eight stages, the idle share falls to 3%, but the data-parallel exchange doubles. The estimate is 12.0 to 15.2 s, slightly below that of the chosen layout, if the activations fit.

**Figure 1.** Memory of the first stage and estimated step for the candidate layouts of the running example, on 8,192 GPUs with 2,048 sequences. Memory excludes three layouts by our count, among them the one with eight stages. Of the others, tensor parallelism over two servers and the layout without a pipeline are slower than the chosen one by about a quarter or more, if they are compared at the same bandwidth. *Try:* store all activations: by our count, only tensor parallelism over two servers then still fits, although the report states that the run used no recomputation. *Simplified:* without a pipeline, the first setting recomputes whole layers. Our estimate with half of the peak rate, 370 to 150 GB/s inside a server, 50 GB/s for each GPU between servers, 34 bytes of activations for each token and width in a layer, and eight chunks of layers for a pipeline of 16 stages.

The ranges of the remaining pipelines overlap, but their width does not decide the comparison. All layouts would run on the same links, so a slower link lengthens every step, and the layouts have to be compared at the same bandwidth. At either end of the range, 32 stages take 0.7 s longer than 16, and eight stages 0.1 to 0.4 s less. Differences this small depend on what the estimate assumes or omits, such as the number of chunks, the hidden part of the data-parallel exchange, and waiting for slow GPUs. Between these layouts a measurement decides. In particular, neither our memory estimate nor our step estimate explains why the team preferred 16 stages to eight, and the report gives no reason.

Compare layouts under the same assumptions. An estimate excludes those that are clearly slower. Where the difference is smaller than the omitted effects, only a measurement decides.

Why most of the traffic stays inside the server

The three ways of the running example send very different amounts. In each step, a GPU sends about 601 GB for tensor parallelism, 18.7 GB for data parallelism, and 17 GB for the pipeline.Traffic of the pipeline \| 2 directions × 8 chunks × 32 micro-batches = 512 messages \| 512 × 33.6 MB = 17 GB, ÷ 50 GB/s = 0.3 s The tensor-parallel exchange is about 17 times the other two together, and the computation waits for it. This is the reason why the fastest links are given to tensor parallelism, as §3 shows.

Megatron-LM reports what a poor combination costs: the throughput can be up to 2 $\times$ lower if tensor and pipeline parallelism are combined badly, even when the servers are joined by fast links [Narayanan et al. 2021, 1. Introduction].

Tensor parallelism sends by far the most data, and the computation waits for it.

## 3. Placement on fast and slow links

**In short.** A cluster has fast links inside a server, slower links inside a part of the network, and the slowest links between such parts. The way that sends most and cannot hide its exchange receives the fastest links. In the running example, tensor parallelism stays inside each server, the pipeline within one part of the network, and data parallelism spans the cluster. The order is set by the numbering of the GPUs. If it were reversed, the exchange inside the layers would cross the network and take 12 s in place of 1.6 to 4.0 s.

A layout fixes the degrees, but not which GPUs form a group. This matters, because the links of a cluster differ by an order of magnitude.

### The rule

The links of the running example form three tiers. Inside a server the GPUs are connected at 450 GB/s for each direction. Between servers each GPU has 50 GB/s. Larger units of the network add a third tier: in the Llama 3 cluster, switches join 192 racks, with 3,072 GPUs in all, into a pod with full bisection bandwidth [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.1 Training Infrastructure’], whereas the connection between pods is oversubscribed by 1:7 [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.1 Training Infrastructure’]. If all GPUs of a pod send to other pods at once, each receives about a seventh of its bandwidth.

The rule follows from the background section. A way that sends often and makes the computation wait receives the fastest links, and a way that sends rarely and can hide its exchange receives the slowest. The report on Llama 3 states it in the same terms: the innermost way needs the most bandwidth and the shortest delay, and therefore usually has to stay inside one server [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.2 Parallelism for Model Scaling’]. The pipeline lies in between. Its messages are small, but a late message delays the next stage.

Give the fastest links to the way that sends most and waits for its exchange. Data parallelism, which can hide its exchange, receives the slowest links.

### How the numbering forms the groups

A program does not choose a link for each exchange. It numbers the GPUs of the job and forms the groups from the numbers. The ways are arranged in an order, and the GPU with number $r$ receives one coordinate for each way, as if $r$ were written with one digit for each way. The first way in the order varies fastest. Its members are neighbours in the numbering and, since servers hold consecutive numbers, usually lie in one server. The distance in numbers between two members of a group is called the stride of the way: it is the product of the degrees that come before it in the order.

The report on Llama 3 illustrates this with 16 GPUs and two members for each of four ways [Grattafiori et al. 2024, Figure 5], in the order of tensor, context, pipeline, and data parallelism. Figure 2 shows the groups.

**Figure 2.** Sixteen GPUs in two servers, numbered in the order of Llama 3, with two members for each of tensor, context, pipeline, and data parallelism. The groups of one way are marked. In this order, only the data-parallel groups cross from one server to the other. *Try:* choose another way, or reverse the order: tensor parallelism then has a stride of 8, and each of its groups crosses the network. *Simplified:* the example of a figure in the report on Llama 3, with servers of eight consecutive numbers.

In the running example, tensor parallelism has stride 1 and occupies eight consecutive numbers, one server. The pipeline has stride 8: its 16 stages lie in 16 servers with 128 consecutive numbers. A pod of 3,072 GPUs holds 24 whole pipelines.Placement in the network \| One pipeline: 8 × 16 = 128 GPUs in 16 servers \| 3,072 ÷ 128 = 24 whole pipelines in a pod Data parallelism has stride 128, and its groups of 64 members span the whole cluster, across several pods. The groups of the pipeline and of data parallelism thus have one GPU in each server.

The traffic of each way can now be placed on its tier. Figure 3 shows the result for the order of the report and for two other orders. In the order of the report, the 601 GB of the tensor-parallel exchange use the links inside the server. The pipeline sends 17 GB and data parallelism 18.7 GB over the network, and both can be hidden. If the order were reversed, the tensor-parallel groups would consist of GPUs 1,024 numbers apart. Each group would then have one GPU in each server, no sum could be formed inside a server first, and the whole exchange would cross the network: 12 s in each step in place of 1.6 to 4.0 s.Reversed numbering \| 601 GB ÷ 50 GB/s = 12.0 s, instead of 1.6 to 4.0 s The step would take 1.5 to 1.9 times as long. The same happens if the pipeline comes first, since the members of a tensor-parallel group are then 16 numbers apart.

**Figure 3.** Bytes that one GPU sends in a step of the running example, for each way, and the time they take on the links where the order places them. The order of the report keeps the large exchange inside the server. *Try:* put the pipeline first, or reverse the order: the tensor-parallel exchange then takes 12 s on the network. *Simplified:* our estimate with 370 GB/s inside a server and 50 GB/s for each GPU on the network, without the oversubscription between pods. Groups with several GPUs in a server send only a part of their bytes over the network, so the exchange of data parallelism becomes shorter in the reversed order (0.1 s), and that of the pipeline if it comes first (0.2 s). The exchanges of the pipeline and of data parallelism are drawn in full, although most of their time is hidden.

The pipeline sends less than data parallelism in the running example, yet Llama 3 places data parallelism outermost, because it copes better with a high latency of the network [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.2 Parallelism for Model Scaling’]. A late message of the pipeline, in contrast, stops the next stage. Which GPUs a job actually received is not published, so the placement in this section is our assumption.

The numbering of the GPUs decides which links each way uses. The first way in the order varies fastest and stays inside the server if it has no more members than the server has GPUs.

## 4. Comparing the estimate with measurements

**In short.** The report on Llama 3 gives 430 TFLOP/s for each GPU. If it counts operations as we do, a step took 11.6 s, less than our range of 12.4 to 15.3 s. Faster links alone cannot explain the difference, so the GPUs probably computed at more than half of their peak rate. Only a timeline of a step can show by how much. Starting from the reported rate, the calculation reproduces that of the second configuration within about 2%. This agreement confirms little, because the number of chunks was already compared with the same two rates in Lecture 4.3. Teams test their candidates by short runs on the real cluster, which took one team about a week, and planning programs can shorten this search.

An estimate is only as good as its inputs. The two that affect ours most are the compute rate and the bandwidth inside a server, and neither is known for this run.

### Comparing with the reported speed

The report gives 430 TFLOP/s for each GPU in the first configuration (Grattafiori et al. 2024). The report does not state which operations are counted. If it counts 6 for each parameter and token, as we do, the rate corresponds to a step of 11.6 s.Step at the reported rate \| 40.8 × 10¹⁸ operations ÷ (8,192 × 430 TFLOP/s) = 11.6 s This is shorter than the lower end of our estimate, 12.4 s, so at least one of our inputs is too pessimistic. The conclusion would be the same if attention were counted, because the step and our computation would then both be longer by up to 8%.

Faster links alone cannot explain the difference. At our compute rate, only 0.87 s would remain for the 601 GB of the exchange inside the layers. This would require about 690 GB/s, more than the 450 GB/s of the data sheet. The compute rate was therefore probably higher than half of the peak rate, and the links determine how much higher. If they reach 370 GB/s, the measured step leaves 9.3 s for the computation, which corresponds to 535 TFLOP/s, or 54% of the peak rate. If they reach only 150 GB/s, the computation would have to run at 719 TFLOP/s, or 73%.Rates that agree with the measurement \| Without idle time: 11.57 ÷ 1.059 = 10.93 s for computation and exchange \| Links alone: 10.93 − 10.06 = 0.87 s for 601 GB, or about 690 GB/s \| 370 GB/s: 10.9 − 1.6 = 9.3 s of computation, or 535 TFLOP/s \| 150 GB/s: 10.9 − 4.0 = 6.9 s of computation, or 719 TFLOP/s

The assumed compute rate is thus the most likely fault of our estimate, as in Lecture 4.2 §1. This is our inference, since the report does not give the parts of a step. Of the two rates, 54% is more plausible than 73%, for two reasons. The 150 GB/s were measured with messages of 58 MB, whereas a sum in this run has 268 MB, and larger messages reach a higher bandwidth (see Lecture 1.2 §6). Moreover, 73% would have to be the average over the whole computation. Single matrix products reached 72 to 77% in one benchmark and 80 to 90% in others (see Lecture 1.4 §2), and a layer also contains operations that use the matrix units less efficiently. These arguments do not replace a measurement, because one equation contains two unknowns. Our estimate also omits an overlap of the sums with computation. If the program hides a part of the 601 GB, the step is shorter at the same compute rate, so a part of the difference may have this cause. Waiting for slow GPUs, which is omitted as well, has the opposite effect.

Does the choice of §2 depend on the wrong input? With each of the two pairs of rates, the chosen layout takes 11.6 s, tensor parallelism over two servers 14.5 or 16.9 s, and the layout without a pipeline 14.7 or 14.8 s. Both remain slower by a quarter or more, and the other pipelines still differ from the chosen one by less than a second.Slower layouts at the rates that agree with the report \| 535 TFLOP/s and 370 GB/s, two servers: (9.31 + 3.25 + 1.72) × 1.014 = 14.5 s \| The same without a pipeline: 4/3 × 9.31 + 2.24 = 14.7 s \| 719 TFLOP/s and 150 GB/s, two servers: (6.92 + 8.02 + 1.72) × 1.014 = 16.9 s \| The same without a pipeline: 4/3 × 6.92 + 5.52 = 14.8 s

The remedy is to measure the parts separately. A timeline of one step (see Lecture 1.4 §4) shows how long the GPUs compute, wait for the sums inside the layers, and are idle at both ends of the pipeline.

A measured step that disagrees with an estimate shows that an input is wrong, but it rarely determines which one or by how much. Measure computation, exchange, and idle time separately.

### A second configuration

The report also gives the rate for the same model and batch on 16,384 GPUs, with 16 sequences for each pipeline. If the time of computation and exchange is taken from the first configuration, and only the idle share is calculated again, the result is 407 TFLOP/s for each GPU, or 396 if the data-parallel exchange is exposed in both configurations. The report gives 400. This agreement does not confirm the estimate independently. The number of eight chunks was inferred in Lecture 4.3 §2 and compared there with the same two rates, and four chunks fit them almost as well. The comparison also shows nothing about the compute rate or the links, because both enter only through the first rate. It can show only that the smaller batch for each pipeline, the cause named in the report, is large enough to explain the loss.

Before an agreement counts as a test, check whether the calculation uses quantities that were fitted to, or compared with, the same data.

The calculation for 16,384 GPUs

The batch of 2,048 sequences is now shared by 128 copies of the model. We halve the time of computation and exchange in the first configuration, 10.9 s, since each GPU processes half as many sequences. The idle share grows from 15 ÷ 256 to 15 ÷ 128 of the working time. The calculated step takes 6.1 to 6.3 s.Calculation for 16,384 GPUs \| Computation and exchange: 10.93 ÷ 2 = 5.47 s \| Idle time: 15 ÷ (8 × 16) = 11.7% \| Step: 5.47 × 1.117 = 6.11 s, or 407 TFLOP/s for each GPU \| With an exposed data-parallel exchange: 6.28 s, or 396 TFLOP/s \| Reported: 400 TFLOP/s, or 6.22 s

The report attributes the lower rate to the smaller share of the batch that each data-parallel group receives [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.2 Parallelism for Model Scaling’]. Its third configuration, for sequences of 131,072 tokens, adds context parallelism and is therefore not comparable.

The calculation reproduces the loss caused by fewer micro-batches, but it cannot confirm the exact number of chunks.

### How teams test their plans

The report on Llama 3 describes the tools but not the search: the team built tools that estimate the memory and project the speed, which helped it to examine different layouts, predict the performance of the whole training, and find memory gaps [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.2 Parallelism for Model Scaling’]. The report on TeleChat3, a model with experts trained on Ascend accelerators by China Telecom, describes the work by hand in more detail. A candidate usually needs dry runs of 30 minutes to check its memory, and a promising one also a profile at full scale on thousands of accelerators, which takes 1 hour for each run [Liu et al. 2025m, Section 5 Systematic Parallelization framework for Large-Scale MoE Training], and the whole search by hand lasts about 7 days [Liu et al. 2025m, Section 5 Systematic Parallelization framework for Large-Scale MoE Training].

A dry run starts the job for a few steps and records the peak memory of each GPU. It decides borderline cases such as the eight stages of the running example.

Profiling can show large differences between layouts. For its model A.X K1, SK Telecom compared two layouts on 64 servers. With experts over 8 GPUs and 16 stages, the rate for each GPU was 261.27 TFLOP/s [Cheon et al. 2026 (A.X K1), Table 2], 2.7 times that with experts over 32 GPUs and 8 stages.Change of the layout of A.X K1 \| 261.27 ÷ 95.29 = 2.7 times The authors attribute this primarily to the network [Cheon et al. 2026 (A.X K1), Section 3.4 Parallelism Configuration] of their cloud. When profiling also showed that the throughput fell short of their initial estimates [Cheon et al. 2026 (A.X K1), Section 3.4 Parallelism Configuration], they increased the cluster from 1,024 to 1,536 GPUs [Cheon et al. 2026 (A.X K1), Section 3.4 Parallelism Configuration].

Test the memory with a short dry run and the step with a profiled run on the full cluster. Do both before the long run, because a wrong estimate changes the number of accelerators that the run needs.

### Planning programs

Programs that search for a layout follow the same steps automatically: they list the layouts, estimate memory and time, and select. The program of the TeleChat3 team found a layout about as fast as two by experts, on 4,096 accelerators, and reduced the tuning from 7 days to 0.5 [Liu et al. 2025m, Section 5 Systematic Parallelization framework for Large-Scale MoE Training]. This is the statement of its authors, with one step time for each layout. A folded box lists further programs.

A planning program applies the same steps as a team: enumerate, exclude by memory, estimate, and measure the best. In the one comparison on thousands of accelerators, the gain was in the time of the search.

Planning programs and their tests

The programs differ in how much the user specifies and in how the plan is found. The table lists the main published ones. The settings show how far each result can be transferred.

| Program        | What it chooses                                    | Result reported by its authors                                                                                                                                                                                                             | Largest test                                                |
|:---------------|:---------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------|
| TeleChat3 tool | degrees, stages, and recomputation                 | 39,969 ms per step against 40,076 and 40,147 ms for two plans by experts [Liu et al. 2025m, Table 5], 7 days of tuning reduced to 0.5 [Liu et al. 2025m, Section 5 Systematic Parallelization framework for Large-Scale MoE Training]      | 4,096 Ascend accelerators (Liu et al. 2025m)                |
| AutoParallel   | division of each operation on a given set of GPUs  | faster than the plan by experts in 9 of 14 configurations and at most 3.6% slower in the others [Wang et al. 2026n, Section 6.2 End-to-End Performance], by up to 18.3%, at 8 GPUs [Wang et al. 2026n, Section 6.2 End-to-End Performance] | 128 H100 (Wang et al. 2026n)                                |
| GSPMD          | division from a few annotations by the user        | a compute utilisation of 50% to 62% [Xu et al. 2021, Abstract]                                                                                                                                                                             | 2,048 TPU v3 cores (Xu et al. 2021)                         |
| Alpa           | stages, then the division within each stage        | 3.5 times faster on 2 servers and 9.7 times on 4 than DeepSpeed [Zheng et al. 2022, Section 8.1 End-to-End Performance]                                                                                                                    | 64 GPUs (Zheng et al. 2022)                                 |
| Mist           | degrees together with recomputation and offloading | 1.28 times on average over Megatron-LM [Zhu et al. 2025a, Abstract]                                                                                                                                                                        | 32 L4 and 32 A100 GPUs [Zhu et al. 2025a, 6.1. Methodology] |

Alpa states the rule of §3 as the basis of its search: the division of single operations (intra-operator parallelism) is placed on devices with fast links between them [Zheng et al. 2022, Section 1 Introduction]. The large factors of the older programs were measured against baselines of their authors’ choice on clusters with one or two tiers, and they cannot be compared with each other. Only the first two rows compare a program with plans by experts for the same model and cluster.

Compare a planning program with a plan by experts on the same model and cluster. Factors against other programs on small clusters say little about a frontier run.

### An order for the decisions

The steps of §1 to §4 can be summarised as one procedure for a dense model.

1.  **Fast domain.** If each GPU receives at least one whole sequence that fits into its memory, begin with data parallelism alone, with the state divided over whole servers (see Lecture 4.1 §8). The running example does not meet this condition, because 8,192 copies would share 2,048 sequences (§1). Otherwise divide each layer over the GPUs of a server, or fewer if its matrices are narrow (see Lecture 4.2 §6).
2.  **Memory.** Add pipeline stages, or divide the state further, until the state and the activations of the first stage fit (§1). Note the layouts near the limit.
3.  **Batch.** Divide the remaining GPUs into copies of the model, and check that each copy keeps enough micro-batches for its pipeline (§1, and see Lecture 4.3 §7).
4.  **Estimate.** Calculate the step of each remaining layout as a range, and exclude those that are clearly slower (§2).
5.  **Order.** Number the GPUs so that the way with the most traffic stays in the fast domain and data parallelism is outermost (§3).
6.  **Test.** Check the memory with dry runs and the step with a profiled run, and correct the input that the measurement contradicts (§4).

For models with experts, step 1 also decides the layout of the expert layers, because the exchange between experts and tensor parallelism compete for the same fast links (see Lecture 4.4 §1).

Fix the fast domain, exclude by memory, divide by the batch, estimate, place, and measure.

## 5. Training across buildings and sites

**In short.** When a run no longer fits into one building, the links between buildings form a further, slower tier. Meta places data parallelism on it. This was the better choice in its tests for a dense model with many micro-batches, but not with few micro-batches or many experts. Between distant sites, an exchange in every step is impractical: for the running example, it would take more than five times as long as the step itself. DiLoCo lets each site train its own copy for tens or hundreds of steps and only then averages how far the copies have moved. This divides the traffic by the number of steps between exchanges. Its effect on the quality of the model has been compared with ordinary training up to about 15 billion parameters, by the developers of the methods and mostly with an exchange every 24 to 30 steps.

The rule of §3 also applies to larger systems: each further tier of links receives the way that can best tolerate it. Between buildings, the links are slower by a further factor of a few, and between distant sites by a factor of a hundred or more.

### Several buildings

Meta trains on clusters that span several buildings. The network between buildings is oversubscribed by about 1:3 to 1:8 [Li et al. 2026j, Section 2.1 Cross-Building Training Configurations], so each GPU can count on only a third to an eighth of its bandwidth when all send at once. The layout adds one tier to that of Llama 3: data parallelism is outermost, between the buildings, and the pipeline runs between zones [Li et al. 2026j, Section 2.1 Cross-Building Training Configurations], while tensor, context, and expert parallelism, which need much bandwidth at a low latency, stay inside one AI Zone [Li et al. 2026j, Section 2.1 Cross-Building Training Configurations], a part of a building.

Data parallelism crosses this tier only twice per iteration [Li et al. 2026j, Section 3.1 Dense Models], whereas a pipeline does so twice for every micro-batch in each chunk of the model [Li et al. 2026j, Section 3.1 Dense Models]. Whether the exchange remains hidden depends on how much time the schedule leaves for it.

Meta’s schedule leaves such time, because it lets every GPU pass several micro-batches through one layer in turn, during which the weights of the next layer can already be fetched [Li et al. 2026j, Section 2.1 Cross-Building Training Configurations]. A folded box below calculates the effect for the running example. Meta’s tests show when data parallelism is the better outer way. For a dense model of 17 billion parameters with a large batch, the two arrangements differed little down to a quarter of the bandwidth. Below that, data parallelism outermost was faster, by 28.47% at 1:16 [Li et al. 2026j, Section 3.1 Dense Models]. When the batch was reduced, and with it the number of micro-batches, the pipeline outermost became faster [Li et al. 2026j, Section 3.1 Dense Models], because its traffic between the buildings decreases with the micro-batches, whereas that of data parallelism does not.

For a model with 128 experts, the pipeline outermost was also faster, by 49.4% at 1:16 [Li et al. 2026j, Section 3.2 MoE Models], because the traffic of data parallelism grows with the number of experts [Li et al. 2026j, Section 3.2 MoE Models]. These tests used 64 and 128 GPUs with reduced links, so the direction of the results transfers better than their size.

Between buildings, data parallelism is the better outer way for dense models with many micro-batches. With few micro-batches or many experts, compare it with the pipeline.

The running example across buildings

Assume that every transfer of the data-parallel exchange had only an eighth of the bandwidth. This is an upper bound, because a group that is ordered by buildings crosses between them only in a few of its transfers. Each group has one GPU in a server, so the starting point is 50 GB/s, and the 18.7 GB take 3.0 s in place of 0.37 s.

The time available to hide them depends on the schedule. If a GPU passes all micro-batches through one chunk of layers before it moves to the next, the weights of the next chunk can arrive while the current one computes. With eight chunks, about seven eighths of the step, 10.1 s, are available. The price is memory, since the activations of all 32 micro-batches are then held at once (see Lecture 4.3 §1). If each micro-batch instead passes through all layers of a GPU before the next one starts, the weights are needed at the beginning and the gradients are complete only at the end. Only the time of about one micro-batch, 0.36 s, is then available.Data-parallel exchange over slower links \| 8 times slower: 8 × 0.37 = 3.0 s \| 16 times slower: 6.0 s \| Available with eight chunks: 7/8 × 11.6 = 10.1 s \| Available in one micro-batch: 11.6 ÷ 32 = 0.36 s The same exchange is hidden in the first schedule and mostly exposed in the second.

Whether an exchange over a slow link can be hidden depends on the schedule as much as on the bandwidth.

### Distant sites

Between sites that are far apart, the bandwidth for the whole job may be a few hundred gigabits per second or less, and an exchange in every step becomes impractical.

Suppose that the running example were divided between two sites joined at 100 Gbit/s, each site holding complete copies of the model. In every step, each site would have to send the gradients of all 405 billion parameters, 810 GB in 16 bits, to the other. This takes 65 s, against 11.6 s for the step itself, so the GPUs would work on their steps for only 15% of the time. In this section, this share is called the share of computing, although a step also contains the exchanges inside the site.Exchange between two sites in every step \| 405 billion × 2 bytes = 810 GB in each direction \| 100 Gbit/s are 12.5 GB/s, so 64.8 s \| Share of computing: 11.6 ÷ (11.6 + 64.8) = 15%

A method called DiLoCo removes the exchange from most steps. It trains $M$ copies of the model side by side, ideally each on accelerators at one site with links of low latency, and synchronises them only every $H$ steps [Charles et al. 2025, Section 2.1 DiLoCo: Distributed Low-Communication]. Inside a site, a copy keeps its usual layout. At a synchronisation, each copy computes how far its parameters have moved since the last one. These differences are averaged over the copies and applied to the common model by a second optimiser, the *outer* optimiser. The averaged difference is called a pseudo-gradient, because it takes the place of a gradient without being one.

The traffic between the sites falls by the factor $H$. In the example, an exchange every 100 steps costs 0.65 s for each step on average, and the GPUs compute for about 95% of the time.One exchange in 100 steps \| 64.8 s ÷ 100 = 0.65 s for each step \| 11.6 ÷ (11.6 + 0.65) = 94.7% Figure 4 shows how the share grows with $H$ and with the bandwidth.

**Figure 4.** Share of the time in which the GPUs compute, against the number of steps between two synchronisations, for the running example divided between two sites. With an exchange in every step, the GPUs wait for most of the time. At 100 steps between synchronisations, the share reaches about 95%. *Try:* a slower link of 10 Gbit/s: even 100 steps then leave the GPUs idle for a third of the time. *Simplified:* our calculation with a step of 11.6 s, 16-bit values, and no overlap of exchange and computation. The step contains the exchanges inside the site.

The price is paid in optimisation and memory. Each copy uses only its share of the batch, a local batch of $B/M$ if the global batch is $B$ [Charles et al. 2025, Section 2.2 Data-Parallel versus DiLoCo]. The outer optimiser needs a copy of the parameters at the last synchronisation and its own momentum. Streaming DiLoCo, a later version, counts that the method needs $66\%$ more memory than data parallelism, that is 5/3 as much [Douillard et al. 2025, Section 2.5 Discussion on the memory overhead], of which the part for the outer optimiser can be kept in the memory of the host [Douillard et al. 2025, Section 2.5 Discussion on the memory overhead]. This count covers parameters and optimiser states, without activations. The outer optimiser also has further hyperparameters.

Between distant sites, synchronise once in many steps instead of in every step. The traffic falls by the number of steps, and the price is a change of the optimisation.

### What the quality evidence shows

The key question is whether a model trained with rare synchronisations is as good as one trained with an exchange in every step. Charles and colleagues compared both on models of up to 10 billion parameters, with an exchange every 30 steps [Charles et al. 2025, Section 3 Experimental Methodology, ‘Algorithms and optimizers’]. At 4 and 10 billion parameters, the evaluation loss was 2.224 and 2.090 for data parallelism, about the same or slightly lower with one or two copies, and 2.230 and 2.096 with four copies [Charles et al. 2025, Table 5]. With four copies the loss is thus slightly higher, and with one copy there is no exchange between sites that could be saved. In a test of DiLoCo with intervals of 1 to 300 steps, an exchange after every step, which still applies the outer optimiser, gave the worst result, and the longer intervals were somewhat comparable [Charles et al. 2025, Section 5.1 Synchronization Cadence]. Among these, the loss increases with the interval [Charles et al. 2025, Section 5.1 Synchronization Cadence], but less for larger models. With an exchange every 30 steps, the GPUs of the running example would compute for 84% of the time at 100 Gbit/s.One exchange in 30 steps \| 64.8 s ÷ 30 = 2.2 s for each step \| 11.6 ÷ (11.6 + 2.2) = 84%

Later studies by developers of variants extend the evidence. Decoupled DiLoCo, a version without a common wait, trained dense models of 2 to 9 billion parameters with eight copies and an exchange of each part of the parameters every 24 steps [Douillard et al. 2026, Section 5.1 Experimental Setup], and at each of these sizes it performed as well as data parallelism on one central system [Douillard et al. 2026, Section 5.5 Scalability]. With Muon as the inner optimiser, a model of 15 billion parameters trained with 16 copies matched data parallelism with AdamW [Thérien et al. 2025, Section 1 Introduction] on evaluation benchmarks. Data parallelism with the same optimiser, Muon, was marginally stronger [Thérien et al. 2025, Section 7.3 Scaling up to 15B], and the settings were extrapolated from smaller models. Google states that Streaming DiLoCo matched data parallelism for a model of 32 billion parameters [Distributed LLM Training Across Metros: Streaming DiLoCo in, ¶21], but publishes neither the loss nor the length of this run. None of the comparisons is independent, and none reaches the size of a frontier model.

With two copies and an exchange every 30 steps, DiLoCo matched ordinary training at 4 and 10 billion parameters. In the same study, more copies and longer intervals raised the loss slightly. We hold no comparison at the size of a frontier model.

The outer step as equations

At outer step $j$, copy $r$ of $n$ copies starts from the common parameters $\theta^{(j-1)}$ and runs $H$ steps of its inner optimiser, usually AdamW, on its own data. Its difference is

$$
\Delta_r^{(j)} = \theta^{(j-1)} - \theta_r^{(j)} .
$$

The differences are averaged, and the outer optimiser, stochastic gradient descent with Nesterov momentum, applies the average:

$$
\bar\Delta^{(j)} = \frac{1}{n}\sum_{r=1}^{n} \Delta_r^{(j)}, \qquad u^{(j)} = \mu\, u^{(j-1)} + \bar\Delta^{(j)}, \qquad \theta^{(j)} = \theta^{(j-1)} - \eta\,\bigl(\bar\Delta^{(j)} + \mu\, u^{(j)}\bigr) .
$$

Here $u$ is the outer momentum, $\mu$ its coefficient, and $\eta$ the outer learning rate. This is the form given by Sarfi and colleagues, $\bar{\Delta}^{(t)}\leftarrow\tfrac{1}{R}\sum_{r=1}^{R}\Delta_{r}^{(t)}$, $m^{(t)}\leftarrow\beta\,m^{(t-1)}+\bar{\Delta}^{(t)}$, … [Sarfi et al. 2025, Section 3.1 Background and Notation], with their symbols renamed to avoid those of earlier lectures. Charles and colleagues use an outer momentum of 0.9 and an outer learning rate that does not change [Charles et al. 2025, Section 3 Experimental Methodology, ‘Algorithms and optimizers’], and unlike earlier methods of federated training, each copy keeps the state of its inner optimiser from one round to the next [Charles et al. 2025, Section 2.1 DiLoCo: Distributed Low-Communication].

The outer optimiser treats the average movement of the copies as a gradient and applies it with momentum.

Streaming DiLoCo: lower peaks of traffic

DiLoCo reduces the total traffic, but at each synchronisation all parameters are still sent at once, so the link must carry the same peak as before. Streaming DiLoCo changes three things: it synchronises the parameters part by part, which lowers the peak bandwidth greatly, it lets the copies train on during a synchronisation, which shortens the time of the run, and it quantises the exchanged data [Douillard et al. 2025, Abstract]. On a model of one billion parameters with two copies, it reached the same or a slightly lower loss than data parallelism while sending $400\times$ fewer bits altogether and lowering the peak bandwidth by $8\times$ [Douillard et al. 2025, Table 1].

Sending one part of the model at a time lowers the peak of the traffic, which decides the bandwidth that a link must have.

## 6. Fewer bytes between sites

**In short.** Synchronising less often is one way to reduce the traffic between sites. Sending fewer bits at each synchronisation is the other. The values can be rounded to 8 bits or fewer, or only the largest entries can be sent, with the rest kept and added to the next exchange. INTELLECT-1 trained a model of 10 billion parameters across three continents in this way, and Covenant-72B one of 72 billion parameters over the internet. Neither has a matched comparison with training in one cluster.

Two methods reduce the bytes of each exchange. They can be combined with each other and with rare synchronisation.

**Rounding.** The exchanged differences can be sent in fewer bits. INTELLECT-1, a model of 10 billion parameters trained by Prime Intellect in 2024, sent 8-bit integers: int8 in place of fp32 makes the data of an exchange 4 times smaller [Jaghouar et al. 2024, Section 2.2 Int8 Ring-All-Reduce]. With an exchange after every 100 inner steps [Jaghouar et al. 2024, Section 3.1 Experimental Setup], the traffic was 400 times smaller than that of data parallelism with 32-bit values. The links were slow, at most 500 Mb to 4 Gb/s between nodes [Jaghouar et al. 2024, Section 2 Prime Framework: Enabling Scalable Decentralized Training], and each exchange took several minutes. With nodes on three continents, the median exchange took 469 s, and the GPUs computed for 83% of the time [Jaghouar et al. 2024, Table 2].INTELLECT-1 \| 4 (one byte in place of four) × 100 steps = 400 times less traffic \| Global: 38 minutes of steps, 2,280 s ÷ (2,280 + 469) s = 83%

**Selection with error feedback.** Instead of every entry, only the largest are sent, usually after a transformation that concentrates the information in few entries. The entries that are not sent are kept in a local buffer and added to the next exchange, so that no part of an update is lost, only delayed. This is called error feedback. SparseLoCo applies it to the pseudo-gradients of DiLoCo together with 2-bit values and reaches a sparsity as high as 97–99% [Sarfi et al. 2025, Abstract].

Rounding to fewer bits and sending only the largest entries both reduce each exchange. Error feedback keeps the entries that are not sent, so they arrive later.

### Large runs with rare exchanges

Two runs have used such methods at 72 and 100 billion parameters. In Covenant-72B, trained over the internet with an exchange every 30 steps, the GPUs computed for 94.5% of the time. In the other, which connected nine clusters, exchange and update took about 6% of it. Neither report contains a matched comparison with ordinary training at this size, so the cost in quality has been measured only on smaller models.

Two runs across sites in detail

Covenant-72B, a dense model of 72 billion parameters pretrained on about 1.1T tokens [Lidin et al. 2026, Abstract], was trained by participants who could join and leave freely, each with at least eight B200 GPUs. It used SparseLoCo with an exchange every 30 steps, and each exchange was more than $146\times$ smaller than one of dense gradients [Lidin et al. 2026, Section 4.1 Setup, ‘Optimization Hyperparameters & Pseudo-gradient Compression’]. Each round had 20 minutes set aside for computation [Lidin et al. 2026, Section 4.3 Communication Efficiency] and 70 seconds of communication on average [Lidin et al. 2026, Section 4.3 Communication Efficiency], so the GPUs computed for 94.5% of the time.Covenant-72B \| 1,200 s ÷ (1,200 + 70) s = 94.5% On quality, the authors find that Covenant-72B can broadly compete with models of similar size trained in one central cluster [Lidin et al. 2026, Section 4.2 Main Pre-Training Results, ‘LLaMA-2’], and add that not all conditions of these comparisons were controlled [Lidin et al. 2026, Section 4.2 Main Pre-Training Results, ‘LLaMA-2’].

A run described at NSDI 2026 works differently. It trained a dense model of 100 billion parameters on 2.3T tokens over 33 days [Di-PS: System-Algorithm Co-Design for Asynchronous and Heter, Section 5.4 Di-PS in Production Training] in 9 clusters, with 10,122 NPUs in all at the peak [Di-PS: System-Algorithm Co-Design for Asynchronous and Heter, Section 4.3 Resilience and Fault-tolerance Mechanism] (10,112 by the paper’s Table 1). Each cluster runs its inner steps at its own speed and exchanges its parameters with a central set of servers, which apply the outer step whenever a cluster reports. Exchange and update took about 6% [Di-PS: System-Algorithm Co-Design for Asynchronous and Heter, Section 5.4 Di-PS in Production Training] of the time. The comparison with data parallelism was made with small models, in which their method, Di-PS, performed about as well as data parallelism and DiLoCo [Di-PS: System-Algorithm Co-Design for Asynchronous and Heter, Section 5.1 End-to-end Performance Comparison].

These runs show that the methods can be operated at 72 and 100 billion parameters. They do not show what the methods cost in quality at that size, because neither report contains a matched comparison with ordinary training.

Compressed and infrequent exchanges have carried runs of 72 and 100 billion parameters. Their cost in quality has been measured only on smaller models.

Settings of the compression results

Each result comes from the authors of the method, against baselines they chose. The ratios refer to different baselines, so they cannot be ranked against each other.

| Method           | Reported reduction                                                                                                                                                      | Quality                                                                                                                             | Setting                                                                   |
|:-----------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------|
| Streaming DiLoCo | 400 times fewer bits, 8 times lower peak [Douillard et al. 2025, Table 1]                                                                                               | slightly better than data parallelism                                                                                               | 1 billion, 2 copies (Douillard et al. 2025)                               |
| INTELLECT-1      | 400 times, from 8 bits and 100 steps                                                                                                                                    | no matched comparison at 10 billion                                                                                                 | up to 14 nodes on 3 continents [Jaghouar et al. 2024, Abstract]           |
| DeMo             | 85 times at 300 million parameters [Peng et al. 2024a, Section 3.3 Downstream Evaluation], 44 times at 1 billion [Peng et al. 2024a, Section 3.3 Downstream Evaluation] | no loss at these settings, slightly lower accuracy if fewer entries are sent [Peng et al. 2024a, Section 3.3 Downstream Evaluation] | 300 million and 1 billion (Peng et al. 2024a)                             |
| SparseLoCo       | 17.21 MB per exchange at 3.12% density [Sarfi et al. 2025, Table 1] against 1.02 GB for data parallelism [Sarfi et al. 2025, Table 1]                                   | loss 2.70 against 2.69                                                                                                              | 512 million parameters, 8 copies, 15 steps [Sarfi et al. 2025, Table 1]   |
| Covenant-72B     | more than 146 times per exchange, every 30 steps                                                                                                                        | no matched comparison                                                                                                               | 72 billion, up to 20 participants (Lidin et al. 2026)                     |
| Di-PS            | no compression, about 6% of the time                                                                                                                                    | no matched comparison at 100 billion                                                                                                | 9 clusters (Di-PS: System-Algorithm Co-Design for Asynchronous and Heter) |

The INTELLECT-1 report gives a reduction of up to $2000\times$ [Jaghouar et al. 2024, Section 1 Introduction], which assumes 500 steps between exchanges. The run used 100, and so reduced the traffic by 400 times.

Compare reductions only against the same baseline, and note the size of the model on which the quality was measured.

## 7. Published runs as whole systems

**In short.** Published runs answer the questions of §1 to §3 differently, but they follow the same rule: the way with the most traffic receives the fastest links. The one dense model in our table with a completely published layout divides its layers inside the server. Models with experts on servers of eight GPUs mostly avoid tensor parallelism, and their largest exchange is that between the experts. On racks of 72 GPUs, the experts stay inside the rack. Several reports name the ways but not their degrees, so their layouts cannot be checked.

### A model with experts as a contrast

DeepSeek-V3 is a model with experts of a size similar to the running example. Its layout differs in every way except the pipeline.

DeepSeek-V3 was trained on 2048 NVIDIA H800 GPUs [DeepSeek-AI et al. 2024b, Section 3.1 Compute Clusters], with 16 pipeline stages, experts divided over 64 GPUs in 8 servers, and data parallelism with ZeRO-1 [DeepSeek-AI et al. 2024b, Section 3.2 Training Framework]. Its developers reduced the memory that training needs so far that they could do without tensor parallelism, which they call costly [DeepSeek-AI et al. 2024b, Section 3.2 Training Framework].

The layout has two parts, as §1 described. Each stage occupies 128 GPUs. Outside the experts, these 128 GPUs process different data, as members of a data-parallel group. In the layers with experts, groups of 64 of them share the experts of a layer, so that each expert exists twice.Two layouts in DeepSeek-V3 \| GPUs of one stage: 2,048 ÷ 16 = 128 \| Outside the experts: 128 members with different data \| Experts: 128 ÷ 64 = 2 copies of each

The comparison shows why the answers differ. Llama 3 gives the links inside the server to tensor parallelism, because its dense layers send most in every layer. DeepSeek-V3 has no tensor parallelism. Its H800 GPUs have less than half of the bandwidth of an H100 inside the server, and its developers name this limited bandwidth [Zhao et al. 2025a, 4.2. Hardware-Aware Parallelism] as the reason (see Lecture 1.2 §7). The largest exchange is then that between the experts, which spans eight servers. The developers limit each token to four of them (see Lecture 4.4 §1) and hide the exchange behind computation (see Lecture 4.4 §4).

The same rule gives different layouts, which depend on the model and on the machine. A dense model on H100 servers gives the fast links to tensor parallelism. In a model with experts, the exchange between the experts comes first.

### Patterns that recur

The reports of 2025 and 2026 fall into a few groups.

- **Dense models on servers of eight GPUs.** Tensor parallelism over the server, pipeline stages until the state fits, and data parallelism for the rest, bounded by the batch. Llama 3 is the documented case.
- **Models with experts on servers of eight GPUs.** Little or no tensor parallelism, a pipeline, and experts over a group whose traffic between servers is limited or kept small, as in DeepSeek-V3, Kimi K2, and A.X K1 (§4). ERNIE 5.0 by Baidu is an exception (table below).
- **Models with experts on racks of 72 GPUs.** The experts fill the rack, and data parallelism connects the racks. MAI-Base-1 uses expert parallelism 64 with ZeRO-2 [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.6.1 Training Phases] and only 64 of the 72 GPUs of a rack, with the others in reserve [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.8.4 Co-optimizing Performance with Model Architecture].
- **No pipeline on a slow network.** A model of 952 billion parameters by the EUROPA consortium, on nodes with four GPUs, uses sharded data parallelism (FSDP) over 384 members and expert parallelism over the 4 GPUs of a node, without a pipeline [EUROPA 2026, 1T MoE on JUPITER, The machine and its constraints]. This resembles the last row of the table in §1, with experts in place of tensor parallelism inside the server, and it requires long sequences in each pass to hide the gathers (see Lecture 4.1 §7).

Several reports, among them that of Kimi K3, name the ways but no degrees. Their layouts cannot be checked.

Llama 3, the documented dense model, divides its layers inside the server. In models with experts, the exchange between the experts fills the fast domain or is kept small between servers. Data parallelism is outermost in almost all layouts listed here.

### Reading a report on a run

Rates need care when runs are compared. MAI-Base-2, trained by Microsoft in 2026, reports an average MFU of 21% and a goodput of 89% [Frontier Pre-training at Microsoft AI, ¶10], normalised to 2.5 PFLOPS, the theoretical peak of a GB200 in BF16 [Frontier Pre-training at Microsoft AI, ¶10]. Beam, trained on another version of the same generation, also reports 21%, but uses 2,250 TFLOPs/s as the denominator [Team et al. 2026c, Section 6.5 Performance]. Moreover, its 21% is the value in steady operation, against 18% on average over all executed steps [Team et al. 2026c, Section 6.5 Performance]. The averages are thus 525 TFLOP/s for MAI-Base-2 and 405 for Beam, which reaches 473 in steady operation.Same percentage, different rates \| MAI-Base-2, average: 21% of 2,500 TFLOP/s = 525 \| Beam, steady operation: 21% of 2,250 TFLOP/s = 473 \| Beam, average: 18% of 2,250 TFLOP/s = 405 Reports also differ in whether they count attention (see Lecture 1.4 §2).

Before comparing two rates, check the peak rate behind them, the operations they count, and the time over which they are averaged.

Layouts of published runs

| Run                       | Hardware                                | Layout                                                                                                                                                          | Source                                             |
|:--------------------------|:----------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------|
| Llama 3 405B              | 8,192 and 16,384 H100, 8 in each server | tensor 8, pipeline 16, data 64 or 128; context 16 for long sequences                                                                                            | (Grattafiori et al. 2024)                          |
| DeepSeek-V3               | 2,048 H800, 8 in each server            | pipeline 16, experts 64 over 8 servers, ZeRO-1 data; no tensor parallelism                                                                                      | (DeepSeek-AI et al. 2024b)                         |
| Kimi K2                   | H800, multiples of 32 servers           | pipeline 16 with virtual stages, experts 16, ZeRO-1 data [Kimi Team 2025 (Kimi K2), Section 2.4 Training Infrastructure, ‘2.4.2 Parallelism for Model Scaling’] | (Kimi Team 2025 (Kimi K2))                         |
| A.X K1                    | 1,024, later 1,536 H200                 | experts 8, pipeline 16                                                                                                                                          | (Cheon et al. 2026 (A.X K1))                       |
| ERNIE 5.0                 | not stated                              | tensor 4, pipeline 12, experts 64 [Wang et al. 2026 (ERNIE 5.0), Section 5.1 Hybrid Parallelism for Training at Scale], ZeRO-1 data                             | (Wang et al. 2026 (ERNIE 5.0))                     |
| MAI-Base-1                | about 8,000 GB200                       | experts 64 inside the rack, ZeRO-2 data across racks                                                                                                            | (MAI-Thinking-1: Building a Hill-Climbing Machine) |
| EUROPA, 952 billion       | 1,536 GH200, 4 in each node             | experts 4 in the node, sharded data over 384, no pipeline                                                                                                       | (EUROPA 2026, 1T MoE on JUPITER)                   |
| Solar Open, 102.6 billion | 480 B200                                | sharded data within groups of 10 nodes, 6 copies [Park et al. 2026 (Solar Open), Section 3.3 Engineering Optimization, ‘3.3.2 Multi-Node Scaling Challenge’]    | (Park et al. 2026 (Solar Open))                    |
| Kimi K3                   | –                                       | pipeline, experts, ZeRO-1 data, and context parallelism, without degrees [Team et al. 2026b, Section 5.2 Infra for 3T-class Pre-Training]                       | (Team et al. 2026b)                                |
| openPangu 2.0             | supernodes of 384 Ascend accelerators   | tensor, context, and expert parallelism within the supernode, without degrees [Huawei 2026 (openPangu-2.0), Section 3.3 Training Infrastructure]                | (Huawei 2026 (openPangu-2.0))                      |

Most published layouts can be read as answers to the same questions. Those without degrees cannot be checked.

Benchmark results of MLPerf Training

MLPerf Training measures the time to train a fixed model to a target quality, so it measures a short segment of training with a fixed workload (see Lecture 1.4). In the round of June 2026, NVIDIA lists DeepSeek-V3 on 8,192 GB300 GPUs in 2.02 minutes and Llama 3.1 405B on 8,192 GB200 GPUs in 7.07 minutes [NVIDIA 2026, MLPerf Training v6.0 post, Unprecedented scale and throughput across the scale-out fabric]. CoreWeave, which submitted the first result, gives the series for smaller clusters: 3.09 minutes on 4,096 GPUs and 5.54 minutes on 2,048 [CoreWeave 2026, MLPerf Training v6.0 release, CoreWeave Sets New AI Training Records in MLPerf® Training v6.0, Training DeepSeek-V3 in…]. Each doubling of the GPUs therefore shortened the time by 1.79 and then 1.53 times, or 90 and 76% of the ideal.Scaling in the benchmark \| 2,048 to 4,096 GPUs: 5.54 ÷ 3.09 = 1.79 times, 90% of the ideal \| 4,096 to 8,192: 3.09 ÷ 2.02 = 1.53 times, 76% The layouts of these submissions are not given in the two sources.

Benchmark results show how a fixed task scales with more GPUs, but not the layout that achieved it.

## 8. Summary

**In short.** A layout is chosen by excluding and estimating. The degrees multiply to the number of accelerators, the batch limits the copies, memory excludes some layouts, an estimate of the step excludes clearly slower ones, and a measurement decides between the rest. The way with the most traffic receives the fastest links, and the slowest links carry the exchange that is rarest.

The procedure at the end of §4 states the order of the decisions. The decision for Llama 3 in this lecture is our reconstruction. It excludes layouts with four or fewer stages, and it finds tensor parallelism over two servers and a layout without a pipeline slower. It does not explain why the team chose 16 stages and not eight.

An estimate is tested by measuring its parts. A single measured step rarely shows which input is wrong, whereas a timeline separates them.

| Observation                                                       | Likely cause                                                      | First check                                                                                    |
|:------------------------------------------------------------------|:------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------|
| Out of memory on the first stage only                             | activations of the micro-batches in progress                      | activations against the count of §1, recomputation of inexpensive operations                   |
| Step longer than estimated, by about the same time in every layer | sums of tensor parallelism slower than assumed, or across servers | bandwidth inside the server, and the stride of the tensor-parallel groups                      |
| Rate for each GPU falls when GPUs are added at a fixed batch      | fewer micro-batches for each pipeline                             | the idle share with the new number of copies                                                   |
| Long gap at the end of every step                                 | data-parallel exchange exposed, often on a slow tier              | which tier the data-parallel groups cross, and how much of the step the schedule leaves for it |

**Numbers worth remembering.** In each step of the running example, a GPU sends about 600 GB for tensor parallelism, 19 GB for data parallelism, and 17 GB for the pipeline.

Exclude by memory, estimate the rest, place the heaviest exchange on the fastest links, and measure before the long run.

## 9. Open questions

**In short.** Rejected layouts and the measured parts of a step are rarely published, and we hold no comparison of rare synchronisation with ordinary training at the size of a frontier model.

- **The decisions behind published layouts.** No report that we hold lists the layouts that were rejected together with their estimates and measurements. The decision in §1 to §4 is our reconstruction, and the reasons of the team may have been different.
- **Rare synchronisation at large sizes.** The quality of DiLoCo and its variants has been compared with ordinary training up to about 15 billion parameters, mostly with 24 to 30 steps between exchanges. Whether more copies and longer intervals are acceptable at hundreds of billions of parameters is not known.

The steps of the choice are well described. What teams decided at each step, and with which measurements, is rarely published.

## 10. Check yourself

**In short.** Five questions apply the steps of this lecture to other cases.

1.  **Estimate.** For long sequences of 131,072 tokens, Llama 3 used context parallelism over 16 in addition to tensor parallelism over 8 and 16 stages, on 16,384 GPUs. How many copies of the model remain? If the batch stays at 16.8 million tokens, how many sequences does each pipeline receive, and what is the idle share with eight chunks on each GPU?
2.  **Estimate.** A dense model of 100 billion parameters is to be trained on 2,048 H100 with 512 sequences in each step, with tensor parallelism over the eight GPUs of a server. Leave the activations aside, and calculate the state on each GPU for 1, 2, 4, and 8 stages, with weights and gradients whole on each copy (6 bytes for each parameter) and the rest divided over the copies (12 bytes). Which stage counts remain, and what is the idle share of each with eight chunks on each GPU?
3.  **Diagnose.** A team measures a step 30% longer than its estimate. The timeline shows that the GPUs wait for about the same time in every layer. Which input of the estimate do you examine first, and what could the numbering of the GPUs have to do with it?
4.  **Decide.** Two layouts have estimated steps of 12.0 to 15.2 s and 12.4 to 15.3 s, where the lower values hold for fast and the upper ones for slow links inside the server. The first layout is close to the memory limit. How do you decide between them?
5.  **Decide.** The running example is to be divided between two sites joined at 10 Gbit/s. Use Figure 4 to estimate how many steps must pass between synchronisations to keep the GPUs computing for 90% of the time, and say what the quality evidence permits you to expect.

Answers

1.  $16{,}384 \div (8 \times 16 \times 16) = 8$ copies. The batch holds 128 sequences of 131,072 tokens, so each pipeline receives 16. With eight chunks the idle share is 15 ÷ 128 of the working time, or about 12%.
2.  Each GPU holds $100 \div (8p)$ billion parameters. With one stage, the state is 76 GB, so this layout is excluded even before activations are counted. With 2, 4, and 8 stages it is about 38, 19, and 10 GB. The copies are 128, 64, and 32, with 4, 8, and 16 sequences for each, and the idle shares with eight chunks are 1 ÷ 32, 3 ÷ 64, and 7 ÷ 128, or 3.1, 4.7, and 5.5% of the working time. More stages reduce the state and the data-parallel exchange but increase the idle share. The choice depends on the activations of the first stage, which still have to be added.
3.  The exchange inside the layers, since it is the only part that recurs in every layer. First measure the bandwidth of the sums inside a server. Then check the stride of the tensor-parallel groups: if the numbering places members in different servers, the sums cross the network at a fraction of the bandwidth (§3).
4.  At the same bandwidth, the first layout is faster by 0.4 or 0.1 s. This is less than the effects that the estimate omits, so it cannot decide. A dry run measures the peak memory of the first layout, and if it fits with a margin, a profiled run of both on the full cluster decides (§2 and §4).
5.  At 10 Gbit/s one exchange takes ten times as long as at 100 Gbit/s, about 650 s. For 90% the exchange may take at most a ninth of the step, 11.6 s ÷ 9 ≈ 1.3 s for each step, so about 500 steps are needed. The quality of DiLoCo has been compared with ordinary training only up to about 15 billion parameters, mostly with 24 to 30 steps between exchanges, and the loss increases with the interval. The effect of 500 steps on a model of this size is therefore unknown (§5).

## 11. Limits of the evidence

**In short.** The traffic of each way follows from its definition. The estimates of memory and time are ours, with assumed rates, and the reconstruction of the decision for Llama 3 is not the team’s own. Gains of planning programs and of methods for training across sites were measured by their developers.

- **The reconstructed decision.** The candidates and verdicts in §1 to §4 are ours. The report gives only the chosen layout and the tools.
- **The memory estimate.** Our count of activations contradicts the report, which trained without recomputation. Layouts near the memory limit, such as the one with eight stages, are therefore uncertain in both directions.
- **The step estimate.** It assumes half of the peak rate, 370 to 150 GB/s inside a server, eight chunks on each GPU, sequence parallelism, and equal stages, and it omits waiting for slow GPUs, data loading, and any overlap of tensor-parallel sums. The agreement with the rate on 16,384 GPUs in §4 is no independent confirmation, because the number of chunks was compared with the same rates.
- **Training across sites.** The comparisons of quality reach about 15 billion parameters, mostly with 24 to 30 steps between exchanges. They were made by the developers of the methods, usually inside one cluster.

Where no source is given, the statements on the multiplication of degrees, on numbering, and on the order of the decisions are general knowledge or our own summary.

Transfer the method of this lecture to other runs, and measure its inputs again for each.

Table of evidence

| Result                                                                                                                 | Setting                                            | Kind of evidence                               |
|:-----------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------|:-----------------------------------------------|
| Layout and rates of Llama 3 405B                                                                                       | 8,192 and 16,384 H100                              | operator’s report (Grattafiori et al. 2024)    |
| Planning program equal to plans by experts, 7 days of tuning reduced to 0.5                                            | 4,096 Ascend accelerators                          | developers (Liu et al. 2025m)                  |
| A.X K1: 2.7 times the rate after a change of layout                                                                    | 64 servers of H200                                 | operator’s report (Cheon et al. 2026 (A.X K1)) |
| Data parallelism outermost 28% faster for a dense model with a large batch, pipeline outermost 49% faster with experts | 64 and 128 GPUs, slow links emulated               | developers (Li et al. 2026j)                   |
| DiLoCo equal to data parallelism with two copies                                                                       | 4 and 10 billion parameters, 30 steps, TPU         | developers (Charles et al. 2025)               |
| Decoupled DiLoCo equal to data parallelism with eight copies                                                           | 2 to 9 billion parameters                          | developers (Douillard et al. 2026)             |
| MuLoCo with 16 copies equal to data parallelism with AdamW on benchmarks                                               | 15 billion parameters                              | developers (Thérien et al. 2025)               |
| Covenant-72B broadly competitive                                                                                       | 72 billion, over the internet, no matched baseline | developers (Lidin et al. 2026)                 |

We hold no independent study that compares layouts, planning programs, or methods across sites on the same frontier model.

## Further reading

- Grattafiori et al., *The Llama 3 Herd of Models* (2024), §3.3: the cluster, the four ways and their order, and the changes to the pipeline. The most complete public description of a dense frontier layout (Grattafiori et al. 2024).
- Liu et al., *Training Report of TeleChat3-MoE* (2025), §5: how a team searched for a layout by hand, and with a program (Liu et al. 2025m).
- Li et al., *ScaleAcross Explorer* (2026): layouts across buildings, with measurements of data and pipeline parallelism as the outermost way (Li et al. 2026j).
- Charles et al., *Communication-Efficient Language Model Training Scales Reliably and Robustly: Scaling Laws for DiLoCo* (2025): the most systematic comparison of DiLoCo with data parallelism (Charles et al. 2025).

## References

- Charles et al. 2025. Communication-Efficient Language Model Training Scales Reliably and Robustly: Scaling Laws for DiLoCo. https://arxiv.org/abs/2503.09799
- Cheon et al. 2026 (A.X K1). A.X K1 Technical Report. https://arxiv.org/abs/2601.09200
- CoreWeave 2026, MLPerf Training v6.0 release. CoreWeave Sets New AI Training Records in MLPerf® Training v6.0, Training DeepSeek-V3 in Approximately Two Minutes. https://investors.coreweave.com/news/news-details/2026/CoreWeave-Sets-New-AI-Training-Records-in-MLPerf-Training-v6-0-Training-DeepSeek-V3-in-Approximately-Two-Minutes/default.aspx
- DeepSeek-AI et al. 2024b. DeepSeek-V3 Technical Report. https://arxiv.org/abs/2412.19437
- DeepSeek-AI et al. 2026b. DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression. https://arxiv.org/abs/2609.19969
- Di-PS: System-Algorithm Co-Design for Asynchronous and Heter. Di-PS: System-Algorithm Co-Design for Asynchronous and Heterogeneous Cross-cluster LLM Training at Scale. https://www.usenix.org/system/files/nsdi26-li-shengwei.pdf
- Douillard et al. 2025. Streaming DiLoCo with overlapping communication: Towards a Distributed Free Lunch. https://arxiv.org/abs/2501.18512
- Douillard et al. 2026. Decoupled DiLoCo for Resilient Distributed Pre-training. https://arxiv.org/abs/2604.21428
- EUROPA 2026, 1T MoE on JUPITER. Training a 1T-Parameter MoE on EU public infrastructure with PyTorch and TorchTitan. https://pytorch.org/blog/training-a-1t-parameter-moe-on-eu-public-infrastructure-with-pytorch-and-torchtitan/
- Frontier Pre-training at Microsoft AI. Frontier Pre-training at Microsoft AI. https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Huawei 2026 (openPangu-2.0). openPangu-2.0: Towards Reliable and Efficient Agentic Reasoning. https://huggingface.co/openpangu/openPangu-2.0-Pro/blob/main/openPangu-2.0%20Tech%20Report.pdf
- Jaghouar et al. 2024. INTELLECT-1 Technical Report. https://arxiv.org/abs/2412.01152
- Kaplan et al. 2020. Scaling Laws for Neural Language Models. https://arxiv.org/abs/2001.08361
- Karnati et al. 2026. Heterogeneous Parallelism for Multimodal Large Language Model Training. https://arxiv.org/abs/2605.27678
- Kimi Team 2025 (Kimi K2). Kimi K2: Open Agentic Intelligence. https://arxiv.org/abs/2507.20534
- Li et al. 2026j. ScaleAcross Explorer: Exploring Communication Optimization for Scale-Across AI Model Training. https://arxiv.org/abs/2605.24326
- Lidin et al. 2026. Covenant-72B: Pre-Training a 72B LLM with Trustless Peers Over-the-Internet. https://arxiv.org/abs/2603.08163
- Liu et al. 2025m. Training Report of TeleChat3-MoE. https://arxiv.org/abs/2512.24157
- MAI-Thinking-1: Building a Hill-Climbing Machine. MAI-Thinking-1: Building a Hill-Climbing Machine. https://microsoft.ai/wp-content/uploads/2026/06/main_20260602_2.pdf
- Narayanan et al. 2021. Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM. https://arxiv.org/abs/2104.04473
- NVIDIA 2026, MLPerf Training v6.0 post. NVIDIA Blackwell Tops MLPerf Training 6.0 with Industry-Leading Scale and Performance. https://developer.nvidia.com/blog/nvidia-blackwell-tops-mlperf-training-6-0-with-industry-leading-scale-and-performance/
- Park et al. 2026 (Solar Open). Solar Open Technical Report. https://arxiv.org/abs/2601.07022
- Peng et al. 2024a. DeMo: Decoupled Momentum Optimization. https://arxiv.org/abs/2411.19870
- Sarfi et al. 2025. Overcoming the Communication-Performance Tradeoff in LLM Pretraining. https://arxiv.org/abs/2508.15706
- Team et al. 2026b. Kimi K3: Open Frontier Intelligence. https://arxiv.org/abs/2607.24653
- Team et al. 2026c. Beam Model Technical Report. https://arxiv.org/abs/2611.26358
- Thérien et al. 2025. MuLoCo: Muon is a practical inner optimizer for DiLoCo. https://arxiv.org/abs/2505.23725
- Wang et al. 2026 (ERNIE 5.0). ERNIE 5.0 Technical Report. https://arxiv.org/abs/2602.04705
- Wang et al. 2026n. AutoParallel: Composable, PyTorch-Native Automatic Parallelism for Production Training. https://arxiv.org/abs/2611.08660
- Xu et al. 2021. GSPMD: General and Scalable Parallelization for ML Computation Graphs. https://arxiv.org/abs/2105.04663
- Xue et al. 2026 (MegaScale-Omni). MegaScale-Omni: A Hyper-Scale, Workload-Resilient System for MultiModal LLM Training in Production. https://arxiv.org/abs/2605.08962
- Zhao et al. 2025a. Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures. https://arxiv.org/abs/2505.09343
- Zheng et al. 2022. Alpa: Automating Inter- and Intra-Operator Parallelism for Distributed Deep Learning. https://arxiv.org/abs/2201.12023
- Zhu et al. 2025a. Mist: Efficient Distributed Training of Large Language Models via Memory-Parallelism Co-Optimization. https://arxiv.org/abs/2503.19050
