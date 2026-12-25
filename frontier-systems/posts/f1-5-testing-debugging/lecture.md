# Testing and debugging machine-learning systems code

Source: https://xserban.github.io/folia/frontier-systems/posts/f1-5-testing-debugging/ · Version 0.12 (2026-12-25) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [CaMFuzz paper, Section 3.1 Symptoms of DTBs], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*This lecture explains how a training program is tested for correctness, and how the cause of a failure is identified. Reading time about 35 minutes at the default depth, without the folded boxes. Choose a depth at the top of the page: Intuition (a short summary before each section, and no equations), Mechanism (the default, with worked numbers), or Research (adds the derivation of the measured tolerance, proofs of equality, automatic reduction, harder kinds of hangs, the search for the first differing bit, and bitwise agreement as a permanent test). Closed boxes hold tables, programs, and details for reference, and the text can be understood without them. Terms with a dotted underline have a short definition on hover. A small number after a statement leads to a note that names the source and the place in it. The lecture builds on 1.1 (collective operations and utilisation), 1.2 §2 (number formats), and 1.4 §6 (how results are made reproducible).*

## Introduction

A program that trains a large model can contain a fault although it runs without an error and the loss decreases. Lecture 0.1 §4 gave an example. In SmolLM3, a mistake in the way the model was split over GPUs degraded its training, while the loss curve looked normal, and the run had to be restarted. This lecture describes which tests detect such faults before a long run, and how the cause is identified when a run has failed.

Ordinary software is tested by running it and comparing the output with the expected result. Two properties of large training runs make this difficult. First, a full trial of the program would cost as much as the run itself. Tests therefore use small models on a few devices, and one has to argue why their results also hold for the large run. Second, the expected result is not known. The loss of a new model at step 1,000 has never been computed before, and even two correct implementations do not produce exactly the same number.

**Running example.** A small case is used throughout the lecture: a transformer that is trained on one device, and then the same transformer split over two. The word *device* stands for one accelerator, such as a GPU. Real faults are added where they demonstrate something that the small case cannot. They occurred in the training of SmolLM3 and other models, in Megatron-LM, a training framework of NVIDIA, in PyTorch, and in vLLM, an inference engine that serves trained models.

**Outline.** The background explains how the processes of a distributed program cooperate, what a test consists of, and why correct results can differ. §1 classifies faults, and §2 examines those that arise when work is split over devices. §3 shows how a result is compared with a reference, and §4 how small tests lead up to a full run. §5 gives a systematic procedure for the search after a failure. §6 and §7 treat the two most difficult cases, a job that hangs and a loss that suddenly spikes.

marks what to remember. opens one of our own calculations. A blue line in the margin marks the running example.

Test small components before a large run, and state for each test why its result also holds at full scale.

## Background: terms

**In short.** A training job consists of many processes that run the same program. They cooperate in collective operations, which complete only when every process has joined. A test requires an input, a program, and a reliable expected result, and the third is the difficult one. Splitting the work changes the order of additions, so two correct programs can differ in their last digits.

This section explains programs that run as a group, the components of a test, and rounding errors. Readers who know all three can go directly to §1.

### Devices that work as a group

When a model is trained on many devices, each runs its own copy of the same program. Such a process is called a rank. Here each device runs exactly one, so we simply speak of devices. Each processes its own part of the data or of the model, and at certain points all of them have to combine their results.

They do this in *collective operations*, or collectives. An example is the all-reduce, to which every device contributes a number and from which every device receives the sum. Lecture 1.1 §4 explains these operations and their cost.

Two rules matter for this lecture. First, a collective completes only when all members of the group have joined it. Second, collectives are matched by their order: the third call of one device is matched with the third call of every other device, whatever the programmer intended. If one device omits a call, all its later calls are therefore matched with the wrong ones. If the two calls are incompatible, the devices usually wait indefinitely. If they happen to be compatible, unrelated numbers are added.

A collective completes only when every member has joined, and all members must issue their collectives in the same order.

### What a test is

A test runs a program on a known input and compares the output with an expected result. Consider a function that computes the average of a list. The input is the list 2, 4, 9, and the program is the function. The expected result is 5, which can be verified by hand.

Tests differ in how much of a program they cover. A unit test runs one small component, such as this function. An integration test runs several components together, for example a few training steps of a tiny model. Many teams run a set of tests automatically at every proposed change of the code (continuous integration).

For a training program the input and the program are readily available, but the expected result is not. Nobody can derive by hand which loss a transformer should have after its first step. Most of §3 discusses where such a reference can be obtained.

Decide first where the expected result of a test comes from. For a training program this is the difficult part.

### Rounding and the order of additions

A computer stores a number with a fixed number of digits and rounds the rest. Consider a machine that keeps three digits, and let it add 100, 0.4, and 0.4. From left to right, 100 + 0.4 = 100.4 is rounded to 100, and the next addition gives 100 again. If the two small numbers are added first, their sum is 0.8, and 100 + 0.8 = 100.8 is rounded to 101. Both orders are correct, and yet the results differ.One sum in two orders, with three digits \| 100 + 0.4 = 100.4, rounded to 100. 100 + 0.4 is again rounded to 100 \| 0.4 + 0.4 = 0.8. 100 + 0.8 = 100.8, rounded to 101

Accelerators keep more digits, but the effect is the same. When a sum is split over two devices, each first adds its own half, and then the two partial sums are added. This order differs from that on a single device, so the results agree in their leading digits and can differ in the last ones.

How early they differ depends on the number format. A number in 32 bits has a precision of about seven decimal digits. A number in the 16-bit format BF16, in which most large models are trained, has between two and three. How results can still be compared in such a format is shown in §3. Lecture 1.2 §2 describes the formats, and Lecture 1.4 §6 what is required for identical digits in every run.

Splitting the work changes the order of additions, so the last digits differ even without a fault.

## 1. Kinds of faults

**In short.** Some faults terminate the program, some cause it to hang, and some let it finish with wrong numbers. The last kind is the most dangerous, because nothing indicates it. Faults arise in the data, the parallel code, the checkpoint, the configuration, the number format, and the hardware, and each of these requires a test of its own. A falling loss shows that the program runs, but not that it is correct.

The choice of tests depends on which faults are to be expected and on their symptoms. This section describes the symptoms of faults, the components in which they arise, and why the most common check, an inspection of the loss curve, misses so many of them.

### Crashes, hangs, and wrong numbers

Faults show one of three symptoms. In a *crash* the program terminates with an error message. In a *hang* it makes no further progress and gives no message. In the third case it continues as usual and computes *wrong numbers*.

One study, CaMFuzz, collected 133 confirmed faults from four widely used frameworks for distributed training: DeepSpeed, Accelerate, Colossal-AI, and Megatron-LM. Of these, about 60% crashed the training, nearly 30% led to wrong numbers without a message, and about 10% caused a hang [CaMFuzz paper, Section 3.1 Symptoms of DTBs]. Most reported faults are therefore visible.

A crash occurs at a known moment, and its message is a first clue. A hang gives no message, but it is noticed after a while, because no new steps are completed. Wrong numbers are hard to detect: “training appears normal while the model is corrupted” [CaMFuzz paper, Section 3.1 Symptoms of DTBs]. Weeks of further training can then be based on the fault. The same kind of fault occurs in serving, where Lecture 7.6 §7 compares four published cases.

Pay most attention to wrong numbers, because they give no sign, whereas crashes and hangs are noticed.

### Where faults arise

Wrong numbers can arise in six components of a training system. The table gives one example and one test for each. Most examples are taken from a single report, on Plumbline, a system with which Amazon validates training programs (Wen et al. 2026a). The row on configuration states a possibility that this report warns of, and the last row is hypothetical.

| Component     | Example of a fault                                                                                                                                                                                                                  | A test for it                                                |
|:--------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------|
| Data          | the token that ends an answer was omitted from the training targets, so the model did not learn to stop [Wen et al. 2026a, Section 4.2 Use Case 1: Day-0 Onboarding, ‘Tokens or loss masks differ from the release’]                | compare the prepared tokens with an independent version (§4) |
| Parallel code | a gradient was summed twice over 8 devices and became 8 times too large [Wen et al. 2026a, Section 4.2 Use Case 1: Day-0 Onboarding, ‘Layers break under parallelism, packing or oth…] (§2 explains the factor)                     | compare one step with a single device (§3)                   |
| Checkpoint    | the step count was lost when a run was resumed [Wen et al. 2026a, Section 4.2 Use Case 1: Day-0 Onboarding, ‘Resumed state differs from the checkpoint’]                                                                            | save, load, and compare every value                          |
| Configuration | a library older than the program expects can change results without an error [Wen et al. 2026a, Section 3.2 Modular Checks and Diagnosis Tools, ‘Environment: image versions and collecti…]                                         | verify versions and settings at the start                    |
| Number format | in a sample of weights that a step should have changed, 92% kept their value [Wen et al. 2026a, Section 4.2 Use Case 1: Day-0 Onboarding, ‘Optimizer updates are lost or misapplied’], because the update was too small for 16 bits | count how many weights a step changes (§3)                   |
| Hardware      | a defective chip occasionally multiplies incorrectly                                                                                                                                                                                | repeat the computation on another device (§7)                |

The frameworks in which Plumbline found these faults were developed by other organisations: NVIDIA’s AutoModel, Megatron-SWIFT, and Miles [Wen et al. 2026a, Section 4.1 Overview].

Data, parallel code, checkpoint, configuration, numerical precision, and hardware each require a test of their own.

### Why a falling loss proves little

The usual first check is a short run. If the loss decreases smoothly, the program is assumed to be correct. This check is too weak, because training fits the model to whatever data and targets it is given. If the targets are wrong, the model learns the wrong targets, and the loss still decreases. If a gradient is too large or a part of the model is badly initialised, the rest of the model often compensates for it, and the loss only decreases a little more slowly.

Plumbline shows how often this happens. In three training frameworks and five models “it found 61 problems, 32 of them silent” [Wen et al. 2026a, Abstract], which means without an error message. At least 16 of these 32 were in runs that had passed a convergence check [Wen et al. 2026a, Section 4.2 Use Case 1: Day-0 Onboarding, ‘4.2.2 Results: What the Full Scan Found’]. That check evaluates whether a run follows its recipe and trains stably, similar to an engineer who inspects the loss curve.

The SmolLM3 team reports that the loss curve looked fine, and that evaluation results below expectation revealed the fault [Hugging Face, Smol Training Playbook, \[Staying the Course\](https://huggingfacetb-smol-training-playbook.hf.space/#staying-the-c…]. To confirm it, a smaller model of 1.7 billion parameters was trained with and without the split over GPUs. Only the comparison of the two curves revealed a difference in the loss: the split version consistently had the higher loss [Hugging Face, Smol Training Playbook, Long run (3.2M steps), ‘\[Mystery \#4—Unsatisfactory Performance\](https://huggingface…’].

Compare the loss with that of a reference implementation, because a falling loss alone shows only that the program runs.

What seven studies counted

The percentages in seven published collections of faults differ widely, because each study counted something else.

| Study                                                                                  | What was counted                                                                                                                                 | Main result                                                                                                                                                                                                      |
|:---------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Yu et al., training and inference frameworks (Yu et al. 2025d)                         | reports that are linked to a merged fix [Yu et al. 2025d, II-B Data Collection]                                                                  | crashes, incorrect behaviour, and failed builds are most common, and hangs least [Yu et al. 2025d, III-A RQ1: Symptoms Analysis]                                                                                 |
| Ma et al., use of such frameworks (Ma et al. 2025c)                                    | 849 reports [Ma et al. 2025c, Abstract], without those solved by a fix of the framework [Ma et al. 2025c, 2.1. Data Collection]                  | 45.1% of the symptoms occur only in distributed frameworks [Ma et al. 2025c, Abstract]                                                                                                                           |
| Study of training systems, FSE 2025 (Gao et al. 2025 (LLM training systems, abstract)) | 300 reports with fixes [Gao et al. 2025 (LLM training systems, abstract), An Empirical Study of Issues in Large Language Model Training Systems] | misuse of an interface 19.67%, configuration errors 18.33%, general code errors 16.33% [Gao et al. 2025 (LLM training systems, abstract), An Empirical Study of Issues in Large Language Model Training Systems] |
| CaMFuzz, distributed training (CaMFuzz paper)                                          | 133 confirmed faults [CaMFuzz paper, Section 3 Motivation Study]                                                                                 | the shares given above                                                                                                                                                                                           |
| Gao et al., libraries of GPU kernels (Gao et al. 2026b)                                | 300 reports [Gao et al. 2026b, III-B Data Collection]                                                                                            | more than half arise before execution on the device [Gao et al. 2026b, IV What are the common symptoms?]                                                                                                         |
| Liu et al., inference engines (Liu et al. 2025l)                                       | 929 faults [Liu et al. 2025l, 3.3. Manual Labeling]                                                                                              | crashes 65%, unexpected output 13%, hangs 4%, silent errors 1% [Liu et al. 2025l, 4.2. Symptom Distribution, ‘4.2.3. Inference/Serving’]                                                                         |
| Plumbline, new models in training (Wen et al. 2026a)                                   | 61 problems found by its own checks                                                                                                              | 32 of 61 silent                                                                                                                                                                                                  |

The first six counted what users had reported, whereas the seventh searched for faults by comparison with a reference, and about half of what it found was silent. The two results are consistent if silent faults are seldom reported. The definitions differ as well, since Liu et al. count wrong or unreadable output separately from silent errors. None of these numbers indicates how often a running job fails.

Interpret these percentages as shares of what users reported. Silent faults are probably undercounted.

Eleven classes of faults, with the smallest test for each

The six components of the table above can be divided into eleven classes of faults, each with its smallest test. A class is defined by the statement that the fault makes false, because this determines which test can detect it. The classification and the last column are ours.

| Class                          | Example                                                                                                                                                                     | Symptom                                   | Test                                                | Smallest setting                                 |
|:-------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------|:----------------------------------------------------|:-------------------------------------------------|
| Configuration and versions     | an incompatible library                                                                                                                                                     | crash at the start                        | check of versions and options                       | one device                                       |
| Missing or repeated reduction  | a gradient summed twice [Wen et al. 2026a, Section 4.2 Use Case 1: Day-0 Onboarding, ‘Layers break under parallelism, packing or oth…]                                      | wrong scale, loss still decreases         | gradients against one device                        | two devices                                      |
| Local size used as global size | vocabulary size taken from one device only [Megatron-LM issue 7452, 1. Vocab-parallel label smoothing uses the local vocabulary]                                            | devices disagree                          | replicated values must be equal                     | two devices                                      |
| Average with wrong weights     | average of two averages [Megatron-LM issue 7452, 9. CP-local loss means are averaged instead of the global mean]                                                            | small error that depends on the data      | unequal numbers of tokens                           | one process that handles two parts of a sequence |
| Order of collectives           | one device exhausts its data and performs one step fewer [PyTorch blog, Flight Recorder, Cross-rank CPU execution divergence, ‘Cross-rank data imbalance or heterogeneity’] | hang                                      | unequal amounts of data                             | two devices                                      |
| Integer range                  | a 32-bit offset overflows [PyTorch issue 207105, Describe the bug]                                                                                                          | crash at large size                       | sizes just below and above the limit                | one device, one large tensor                     |
| Checkpoint                     | step count not restored [Wen et al. 2026a, Section 4.2 Use Case 1: Day-0 Onboarding, ‘Resumed state differs from the checkpoint’]                                           | small shift of the loss after resuming    | compare every saved value                           | one or two devices                               |
| Mapping of weights             | square matrices loaded with rows and columns exchanged [Wen et al. 2026a, Section 4.2 Use Case 1: Day-0 Onboarding, ‘Conversion alters the checkpoint’]                     | high initial loss, then a normal decrease | one forward pass with the published weights         | one device                                       |
| Data and targets               | end of the answer not trained [Wen et al. 2026a, Section 4.2 Use Case 1: Day-0 Onboarding, ‘Tokens or loss masks differ from the release’]                                  | normal loss, wrong behaviour              | compare tokens and targets                          | no accelerator                                   |
| Memory that depends on length  | out of memory at step 2, on a sequence of 67,877 tokens [Wen et al. 2026a, Section 4.2 Use Case 1: Day-0 Onboarding, ‘Failures depend on sequence length’]                  | crash at the longest sequence             | one step at the maximum length                      | one server                                       |
| Precision                      | normal training for thousands of steps, then collapse [Xie et al. 2026b, Abstract]                                                                                          | late loss spike                           | raise the precision of one component (§7), long run | small model, many steps                          |

Most classes can be detected on one or two devices if the input is well chosen.

## 2. Faults in parallel code

**In short.** When a tensor is distributed over devices, each device can hold the full value, a partial sum, or a shard. Many faults arise because the program mistakes one of these for another. All three can have the same shape, so no error is raised. Averages are a common source of error: the average of two averages is correct only if both cover equally many tokens.

Once a model is split, the same number may be replicated on several devices, or each device may hold only a part of it. The program has to treat the two cases differently. In programs that call the collectives themselves, however, nothing in the code usually states which case applies, apart from comments. Other systems record it explicitly (see Lecture 1.3 §5).

### Replicated, partial, and sharded values

Two devices each process a part of a sequence and count its tokens. The first counts 3, and the second 4, so the true total is 7. During the computation, the value on a device can have one of three relations to the true value.

- **Replicated.** Every device holds the full value. After the counts have been summed, both devices hold 7.
- **Partial.** Every device holds one term of a sum. Before the addition the devices hold 3 and 4, and neither number is the total.
- **Sharded.** Every device holds a piece, or shard, of a larger tensor. Of 8 values, the first device has numbers 1 to 4 and the second has 5 to 8.

A collective converts one state into another. An all-reduce turns partial values into replicated ones. Another collective, the all-gather, assembles the shards of a tensor.

Two mistakes are typical. If the program omits the reduction, that is, the summation over devices, it continues with 3 on one device and 4 on the other. If it reduces twice, both devices first hold 7 and then 7 + 7 = 14. Figure 1 compares the correct sum with these two.

**Figure 1.** The same sum in three programs, of which only the first is correct. In each of them every device holds a single number, so the shapes agree and give no warning. *Try:* choose 4 devices, and read by which factor the sum that is reduced twice is too large. *Simplified:* the counts are invented, and real values are large tensors.

A repeated reduction can be recognised by the size of the error. With two devices the result is 2 times too large, and with four devices 4 times, because the complete total is added once for each device.Reducing a total again \| Two devices: 3 + 4 = 7, and 7 + 7 = 14 \| Four devices: 3 + 4 + 1 + 2 = 10, and 4 × 10 = 40

In the split transformer a sum is reduced twice when two components of the program each sum the same gradient, and neither takes into account that the other does. The gradient in §1 that became 8 times too large on 8 devices is a fault of this kind.

Record for each value whether it is replicated, partial, or sharded, because the shape does not reveal it.

### Averages of averages

The loss of a training step is an average over tokens, but not every token counts. Padding is usually masked, that is, excluded from the loss, and so are the user’s messages in chat data. When a sequence is split over two devices, one device may therefore have many valid tokens, those that count, and the other few.

Suppose that the first device has 8 valid tokens with an average loss of 2.0, and the second has 2 with an average of 3.0. The correct average weights every token equally: (8 × 2.0 + 2 × 3.0) ÷ 10 = 2.2. A program that lets each device compute its own average and then averages the two results obtains 2.5.Two averages of the same ten tokens \| Sums first: (8 × 2.0 + 2 × 3.0) ÷ (8 + 2) = 2.2 \| Average of averages: (2.0 + 3.0) ÷ 2 = 2.5 \| 2.5 ÷ 2.2 = 1.136, or 13.6% too high The two tokens of the second device have received as much weight as the eight of the first.

Averaging the two averages is correct as long as both devices have equally many valid tokens (Figure 2). Synthetic test data often have exactly this property, with full sequences and no padding, and then the test passes.

**Figure 2.** The average of the two averages stays at 2.5 whatever the number of tokens on device 2, while the correct average changes with it. *Try:* move the slider to 8. The two formulas agree there, so a test with equal counts passes although the program is wrong. *Simplified:* the losses are invented, and the vertical axis does not start at zero.

A report on Megatron-LM describes this formula [Megatron-LM issue 7452, 9. CP-local loss means are averaged instead of the global mean]. The report lists thirteen findings, which were produced with an AI system, and its author had not verified each of them [Megatron-LM issue 7452, Description (ezyang, 2026-09-17)]. He adds that the same search in his own company’s codebase had found only real faults [Megatron-LM issue 7452, Description (ezyang, 2026-09-17)]. Lecture 6.0 §6 treats the same question for fine-tuning.

Such faults are detected by comparison with a reference, the subject of the next section.

Reduce the sums and the counts first, and divide last.

Types that a program can check

Some programs verify that each value is used according to its state. The author assigns each value a type that states whether it is replicated, partial, or sharded, and the type checker tests whether the types are compatible.

The rules are few. A partial value may not enter a nonlinear operation, such as a division, before it has been reduced [Megatron-LM issue 7452, AI report]. And a partial value may not be used as if it were replicated, or a replicated one as if it were partial [Megatron-LM issue 7452, AI report]. The second rule detects the omitted and the repeated reduction of Figure 1.

The library `spmd_types`, used in PyTorch’s training framework torchtitan, checks such rules. A split over several GPUs can be checked on a single device [SPMD types in TorchTitan, spmdtypes: erasure mode, explicit-only, coupled FWD-BWD, local+global SPMD], and the type checker is disabled in the production run, so that it adds no overhead there [SPMD types in TorchTitan, spmdtypes: erasure mode, explicit-only, coupled FWD-BWD, local+global SPMD].

A loss that has been reduced correctly and is then divided by the wrong number of tokens has the right type and the wrong value. We found no count of how many known faults such a checker detects in a large codebase.

A type checker detects a value of the wrong type, but not a wrong value of the right type.

Label smoothing over a sharded vocabulary

A test can pass by accident. The example is a fault from the same Megatron-LM list, a wrong loss when the vocabulary is sharded, reproduced here in a few lines. In a language model the loss is computed from the logits, the scores of all tokens in the vocabulary. Label smoothing modifies the target slightly: a share α of the probability is taken from the correct token and distributed over the others. For this the program requires the size $V$ of the vocabulary and the sum of all $V$ log-probabilities.

If the vocabulary is split over two devices, each device holds only half of the logits. According to the report, the code took the size from the shard on one device [Megatron-LM issue 7452, 1. Vocab-parallel label smoothing uses the local vocabulary] and the average over this shard only [Megatron-LM issue 7452, 1. Vocab-parallel label smoothing uses the local vocabulary]. A shard was used as if it were the whole tensor.

Our own illustration in plain Python uses four logits and two devices (`P` in the code). In it `nll` is the loss without smoothing, `tail` the sum of the log-probabilities, and `s` the weight of this sum.

``` sourceCode
def loss(rank, group, fixed):
    n = len(LOGITS) // P
    shard = LOGITS[rank * n:(rank + 1) * n]
    z = log(group.all_reduce(rank, sum(exp(v) for v in shard)))
    logp = [v - z for v in shard]
    mine = TARGET // n == rank
    nll = -group.all_reduce(rank, logp[TARGET % n] if mine else 0.0)
    if fixed:
        V, tail = P * n, group.all_reduce(rank, sum(logp))
    else:
        V, tail = n, sum(logp)            # size and sum of one device
    s = ALPHA * V / (V - 1)
    return (1 - s) * nll - s * tail / V
```

For the logits 0, 1, 2, and 3, the fourth token as target, and α = 0.2, one device gives a loss of 0.840. The faulty version gives 1.440 on the first device and 0.640 on the second. The corrected version gives 0.840 on both. The report has the same values [Megatron-LM issue 7452, 1. Vocab-parallel label smoothing uses the local vocabulary].

Two comparisons can detect the fault. The devices can be compared with each other, since a loss should be identical everywhere, and each can be compared with the single device. Both can miss it. With four equal logits the faulty code gives the correct value. With the logits 0, 3, 3, and 0 and the second token as target, both devices give 1.342. They agree, but the correct value is 1.142. We did not run Megatron-LM itself. By 10 December 2026 no fix for this fault had been merged [Megatron-LM issue 7452, Comment (Connor-XY, 2026-12-11)], while five of the thirteen findings on the list had been fixed, by our count.

Compare the devices with each other and with a reference, because each comparison can pass by accident.

An error of exactly log 2

The size of an error can indicate its cause. In another item of the Megatron-LM list the full set of logits was passed to a function that expects only a shard on each device. The function sums the exponentials of all logits over the devices. As each device had all of them, the sum was counted once for each device.

The loss contains the logarithm of this sum. If the sum is $p$ times too large, the loss is too large by $\log p$. For two devices this is $\log 2 = 0.693$, and the report gives 1.133 in place of 0.440 [Megatron-LM issue 7452, 2. Gathered logits are passed to vocab-parallel cross entropy].The size of the error \| Loss of the correct token 3 among the logits 0, 1, 2, 3: 0.440 \| Sum counted twice: 0.440 + ln 2 = 0.440 + 0.693 = 1.133

A constant added to the loss appears harmless, because it does not change the gradient of the loss. But the gradient is computed by separate code, and there the term that raises the logit of the correct token was lost [Megatron-LM issue 7452, 2. Gathered logits are passed to vocab-parallel cross entropy]. Forward and backward pass therefore require separate tests.

A difference of 0.693, 1.386, or 2.079 between one device and several suggests a factor of 2, 4, or 8 inside a logarithm. A second run with another number of devices tests this hypothesis.

An error that is a simple function of the number of devices indicates a sum counted once per device.

## 3. Comparison with a reference

**In short.** The correct loss of a new model is unknown, so a test compares the program with a reference, a result that can be trusted. For parallel code this is usually the same small model on one device. Both programs receive the same weights and data, and their outputs and gradients are compared after one step. How closely they must agree depends on what the change was allowed to alter. The initialisation of the weights requires a separate test.

A test requires a reference, and for the loss of a new model no expected value is known. Two implementations can still be compared with each other, and a result can be checked against a property that every correct program satisfies.

### Three kinds of references

The first kind is a *stored result*. The program is run once, and its result is verified with care and saved. Later versions must reproduce the same numbers. Such a result, called a golden value, shows that something has changed, but not whether the old number was correct.

The second kind is an *independent implementation* of the same computation. Both receive the same input, and their results are compared. In our running example this is the transformer on one device, which has no communication and therefore none of the faults of §2.

The third kind is a *property* that every correct program satisfies, whatever the numbers are. Two devices that hold replicas of the same weights must hold equal values, for example.

All three fail in the same way if the reference is produced by the code under test. A mistake in a shared function then affects both sides, and the two sides agree. Plumbline therefore follows the rule that none of its references is produced by the code under test [Wen et al. 2026a, Table 1]. Even two different implementations often use the same library, and the test provides no evidence about the components that they share.

Use a golden value, an independent second implementation, or a property that every correct program satisfies. A reference that is produced by the code under test proves little.

### One training step, compared

The most useful test for parallel code compares the split transformer with the unsplit one over a single step. In simplified Python it has this form.

``` sourceCode
def test_one_step():
    weights = load_weights()                       # the same saved weights for both
    batch = make_batch()                           # the same data for both
    whole = one_step(weights, batch, devices=1)    # the reference
    split = one_step(weights, batch, devices=2)    # the program under test

    assert close(split.loss, whole.loss, 1e-5)
    for name in whole.grads:
        assert close(split.grads[name], whole.grads[name], 1e-5), name
```

The test executes the same step twice, on one device and on two, both times in 32 bits. It compares the two losses, and then the gradients of each part of the model by name. If a relative difference exceeds one part in 100,000, the test fails and names the part.

One operation is hidden in `split.grads`. On two devices each holds only a shard of a sharded gradient. Before the comparison an all-gather assembles the shards, in the order in which the matrix was split. Where the gradient is replicated, both replicas are compared. A gradient that is still partial by design is reduced first (§2). If the program should already have reduced it, the test must not do so, because it would hide the fault.

Three things must be identical at the start, or the results differ without any fault: the weights, the data and their order, and all random choices. The last cannot be reproduced when the model is split [PyTorch tensor-parallel test, Owner(s): \["oncall: distributed"\]], because each device draws its own random numbers for its shard. Dropout is therefore disabled.

It is not sufficient to compare the losses. The loss is computed in the forward pass, whereas the gradients are computed in the backward pass, which is separate code with separate communication. In one faulty attention kernel the forward pass was correct, and the backward pass returned severely wrong gradients [Gao et al. 2026b, IV What are the common symptoms?]. The gradients should also be compared before the optimiser uses them. Adam divides by the recent magnitude of the gradient, so a gradient that is always 8 times too large leads to almost the same update as the correct one, as long as the gradients are not clipped. After the update the fault would hardly be visible.

We ran this test on a very small network written in plain Python. The correct split passed. An omitted reduction was detected through the loss. A gradient that was reduced twice left the loss of this step unchanged, and only the comparison of gradients detected it.

TTrace is a research tool that compares training programs in this way. For one fault it required 54 seconds, against 6 hours and 40 minutes until the loss curves differed by 3% [Jiang et al. 2025b, Section 6.4 System Efficiency and Scalability, ‘Efficiency’].

Give both programs the same weights, data, and random choices, and compare the gradients as well as the outputs.

### Which test detects the SmolLM3 fault?

The fault of SmolLM3 lay in the split over two GPUs, so one might expect the one-step test to detect it. The team found that all devices that shared a layer had used the same random seed to initialise their weights [Hugging Face, Smol Training Playbook, Long run (3.2M steps), ‘\[Mystery \#4—Unsatisfactory Performance\](https://huggingface…’]. The shards on the two devices were therefore correlated [Hugging Face, Smol Training Playbook, Long run (3.2M steps), ‘\[Mystery \#4—Unsatisfactory Performance\](https://huggingface…’]. After the seeds had been changed, the runs with and without the split agreed [Hugging Face, Smol Training Playbook, Long run (3.2M steps), ‘\[Mystery \#4—Unsatisfactory Performance\](https://huggingface…’]. This is what the team reports. The rest is our conclusion.

The one-step test would have passed. It loads saved weights into both programs, and these replace the faulty initial ones. The computation after that was probably correct, since the change of the seeds was sufficient to repair the run. The very step that makes the comparison fair therefore hides the fault.

The initialisation of the weights requires a test of its own.

``` sourceCode
def test_first_weights():
    first, second = create_weights(seed=1, devices=2)
    assert first != second
```

It requires that two different shards of a matrix are not equal at the start. In the simplest case, identical seeds make them equal number for number. In our small program it detected the injected fault, whereas the one-step comparison passed. Replicas of the same weights need the opposite test, since they must be equal.

Test the initialisation of the weights separately, because a test that loads the same weights into both programs skips it.

### How closely two results must agree

The acceptable difference depends on what a change was allowed to alter. There are three cases.

| What the change alters    | Example                                                                                 | Required agreement                                 |
|:--------------------------|:----------------------------------------------------------------------------------------|:---------------------------------------------------|
| nothing in the arithmetic | refactored code [torchtitan debugging guide, Bitwise comparison], or saving and loading | bitwise equality                                   |
| the order of operations   | a split over devices [torchtitan debugging guide, Convergence comparison]               | agreement within a small tolerance, after one step |
| the algorithm             | a new optimiser                                                                         | similar loss curves over many steps                |

In the first case any difference is a fault, even in the last digit, provided that the program is deterministic, that is, gives the same result in every run (see Lecture 1.4 §6).

In the second case rounding makes small differences unavoidable, as the background showed. In the third the two programs intentionally compute different things, and only their convergence can be compared. This requires knowing how much two runs of the same program differ. Lecture 1.6 §4 compares two training runs in this way.

Require bitwise equality if the arithmetic is unchanged, a small tolerance if only its order changed, and similar loss curves only if the algorithm itself changed.

### Choosing a tolerance

In the test above the tolerance was one part in 100,000. The appropriate value depends on the number format, on the depth of the model, and on the layer. If it is too small, correct programs fail, and if it is too large, faults pass. The authors of TTrace evaluated several fixed values, and each gave false alarms, missed faults, or both [Jiang et al. 2025b, Section 6.5 Ablations for Dynamic Error Estimation].

Their solution is to measure it. The reference is run twice, the second time with a slightly perturbed input, changed by about one unit in the last digit. Every later rounding is then slightly different, much as it is when additions change their order. The two outputs differ a little, although both are correct. We call this difference the *rounding error* of the reference, and it is measured for every layer. If the split program deviates from the reference by much more than this, it is suspicious [Jiang et al. 2025b, Section 5.2 The Input Perturbation Proxy].

**Figure 3.** The same fault in 16 and in 32 bits. In 16 bits the program with the fault differs from the reference by at most 2.1 times the rounding error, which is easily overlooked. In 32 bits it differs by about 60,000 times the rounding error. *Try:* choose “no fault” to see how closely a correct split program follows the rounding error, and “reduction omitted” for a fault that is also visible in 16 bits. *Simplified:* a small network with random weights, computed in the page. The ratios change with the weights and the location of the fault.

In Figure 3 one of 64 intermediate values is lost in layer 8. Before this layer the two programs differ only by rounding. The first test of a new split should run in 32 bits, where the fault far exceeds the rounding error.

We suggest a threshold of 4 times the rounding error in 32 bits. This is our choice and no established value. In our small network, correct programs stayed below 3 with 200 sets of random weights. With the weights of the figure, the lost value reached at least 1,000, in whichever layer it was placed. With other weights it can be much lower, but it stayed above 4 in all our trials. In 16 bits no threshold separates the two reliably.

A second test in the format of the production run is still required, because it uses other kernels, and these can have faults of their own. In 32 bits the rounding error is small, so the fault becomes visible. A difference that disappears in 32 bits was usually caused by rounding. It can also be caused by a fault in a 16-bit kernel, or by a mixture of the two formats, neither of which the test in 32 bits can detect. Lecture 1.6 §3 and §4 treat both cases for a model that is ported to a new chip.

Measure how far the output of the reference moves when its input is slightly perturbed, and use this as the scale. Test in 32 bits first, where faults are clearly visible.

### Checks without a second implementation

A large model does not fit on one device, so the unsplit program cannot run. Usually the comparison is then made with a smaller model that has fewer and narrower layers, but every type of layer and of split. This is sufficient for the faults of §2, which do not depend on size. At full size, two splits can be compared, as long as each layer fits on one device. TTrace takes a split by layers as the reference, because each device then computes what a single device would [Jiang et al. 2025b, Section 6.4 System Efficiency and Scalability, ‘Large reference models’], and this reference was itself validated against one device on smaller models [Jiang et al. 2025b, Section 6.4 System Efficiency and Scalability, ‘Large reference models’].

Four further checks require no second implementation at all, and they apply at any size.

- **Replicas agree.** Where several devices hold the same weights or gradients, the values must be equal. In this way TTrace found gradients that had not been reduced over one group of devices [Jiang et al. 2025b, Section 6.3 Case Studies on New Bugs]. The check misses a value that is wrong on all devices alike.
- **The weights change.** After a step nearly all weights that received a gradient should have a new value. If most remain unchanged, the updates may be too small for the number format.
- **The initial loss is plausible.** An untrained model has no information, so it should assign every token about the same probability. With a vocabulary of 128,000 tokens the loss is then ln 128,000 ≈ 11.8.Loss of a uniform prediction \| Each token has the probability 1 ÷ 128,000 \| Loss = −ln(1 ÷ 128,000) = ln 128,000 = 11.76, about 11.8 A clearly higher initial loss means that the model assigns high probability to wrong tokens, which indicates a poor initialisation. A clearly lower one is suspicious too, because the target may be leaking into the input.
- **A single batch can be overfitted.** If a small model is trained repeatedly on the same few sequences, its loss should decrease almost to zero. If it does not, some component between the data and the update is faulty.

A program that passes all four can still be wrong.

Compare a smaller model, or two splits. Replicas must agree, almost all weights must change in a step, an untrained model must start at a loss of about the logarithm of its vocabulary size, and the model must be able to overfit a single batch.

Two measured thresholds for a tolerance

At which multiple of the rounding error should a test fail? The method of Figure 3 leaves this open, and two published tools decide it differently.

**TTrace** specifies no factor. It suspects a program whose difference from the reference clearly exceeds the rounding error or follows another pattern over the layers [Jiang et al. 2025b, Section 4.5 Perturbation-Based Error Estimation]. Its theory gives an approximate magnitude. In a network with residual connections, the relative error after layer $l$ of the forward pass is in expectation at most of the order of [Jiang et al. 2025b, Section 5.1 Analysis of Expected Numerical Errors]

$$
\eta\,\sqrt{l}\;\varepsilon_{\mathrm{mch}},
$$

where $\varepsilon_{\mathrm{mch}}$ is the machine epsilon, the smallest relative step of the number format, and $\eta$ depends on the numerical stability of each layer’s implementation (Jiang et al. 2025b). The square root is expected when independent rounding errors accumulate like the steps of a random walk. With $\eta=1$ and no further constant, 64 layers give 8 machine epsilons, about 6% in BF16 and one part in a million in FP32.Size of the rounding error after 64 layers \| √64 = 8 \| BF16: 8 × 2⁻⁷ = 6.25% \| FP32: 8 × 2⁻²³ = 9.5 × 10⁻⁷

**Plumbline** compares the gradients of groups of weights. It measures two differences that occur without any fault: between two runs of the same recipe, and between 16 and 32 bits [Wen et al. 2026a, Section 3.2 Modular Checks and Diagnosis Tools, ‘3.2.2 Architecture Correctness’]. The larger is called the noise floor, and a test fails above four times the floor. Without a known fault the largest value was 3.44 times the floor [Wen et al. 2026a, Section 4.4 Across Use Cases, ‘Calibration of the checks’]. Steps that failed because of a known fault reached at least 4.35 times [Wen et al. 2026a, Section 4.4 Across Use Cases, ‘Calibration of the checks’]. The second number proves little, since every step that fails this test lies above 4 by definition.

In 16 bits the outcome depends strongly on chance. The value of 2.1 in our figure is one example. With the same fault in each of the 24 layers in turn, the ratio ranges from 0.6 to 10.6, so a threshold of 4 detects it in only 7 layers. Correct programs reached at most 2.0 in 16 bits and 2.5 in 32 bits, over 200 sets of random weights. To choose a threshold for another system, take one above the largest value over many correct runs, and then inject a fault to determine what the test misses.

The factor has to be measured for each system, and a pass in 16 bits does not exclude a small fault.

A reference for a model that fits no single device

When a model is too large for one device, another reference has to be found. A complete result from a single device cannot be obtained [TrainVerify paper (SOSP 2025), Section 2.3 The Need for Rigorous Parallelization] for the largest models. Besides the smaller model and the second split of the open text, a part of the real model can be used. Plumbline takes the first layers of the released model, chosen so that every type of layer occurs [Wen et al. 2026a, Section 3.2 Modular Checks and Diagnosis Tools, ‘3.2.2 Architecture Correctness’], and compares them with the model’s own released implementation, run in 32 bits on a CPU [Wen et al. 2026a, Section 3.2 Modular Checks and Diagnosis Tools, ‘3.2.2 Architecture Correctness’].

If several splits have to be checked, each should be compared with the same reference and not with the previous one, since small acceptable differences can accumulate along a series of comparisons [torchtitan debugging guide, Convergence comparison].

The loading of the weights has to be tested too. In the Megatron-LM list, a model of four layers was saved from a run without a split by layers, and loaded into one that divided the layers between two devices. The second device received layers 1 and 2 again, in place of 3 and 4, without an error [Megatron-LM issue 7452, 12. Megatron-FSDP checkpoint restore uses local layer names as global names].

Compare two layouts, one of which has been validated at small size.

Mixture-of-experts models under another layout

A mixture-of-experts model is sensitive to a change of layout, so less of it can be compared. In such a model a router assigns each token to a few of many small networks. If two experts have almost equal scores, a difference in the last digit can route the token to the other one, and the result changes abruptly.

A study by Xin measured the effect on small models of 25 to 117 million parameters [Xin 2026b, Abstract]. The same model was trained with the same seed and data under several layouts, which changed only the order of additions. At the end two layouts predicted the same most likely token at 69% of the positions, hardly more than the 66% for a new seed [Xin 2026b, Section 5.1 The layout changes the MoE model, but not its quality]. The quality did not degrade. The final loss lay between 4.576 and 4.610 for the layouts, and between 4.582 and 4.626 for new seeds [Xin 2026b, Section 5.1 The layout changes the MoE model, but not its quality].

A comparison of predictions after many steps would therefore reject a correct layout. The study is small, and it used another communication library than NCCL, the usual one on NVIDIA GPUs, and evaluated neither tensor nor pipeline parallelism [Xin 2026b, Section 7 Limitations].

Compare a single step, or the final loss against several seeds, but not the predictions after many steps.

Images as input

Two programs that take images as input are best compared in a fixed order. With text, the token ids can be compared directly. With images, each program has its own code for resizing, dividing the image into patches, and numbering the positions. Kwai’s team warns that a small mismatch in the number of image tokens or in the positions [Kwai Keye Team 2026, Section 5.2 Post-Training Systems, ‘5.2.2 On-Policy Distillation System’] can shift one sequence against the other.

We suggest this order: the size after resizing, the number of tokens, the position ids, and last the output of the image encoder. The first three must be exactly equal, and the fourth within a tolerance. Suitable test images are very wide, smaller than a patch, or larger than permitted.

Compare size, number of tokens, and positions before comparing the model.

#### Why the perturbed input gives the right scale (research level)

The question is how far two correct programs may differ, and the method of Figure 3 measures how far the output of one program moves when its input is perturbed. The authors of TTrace argue that both kinds of error propagate through the same layers [Jiang et al. 2025b, Section 5 Error Tolerance Analysis] and use the second as an empirical proxy for the first, valid for smooth layers and stable implementations [Jiang et al. 2025b, Section 5.2 The Input Perturbation Proxy]. The following derivation is ours, and it was verified numerically.

Let layer $k$ of the reference add a rounding error $\delta_k$ to its output, and let $J_k$ be the derivative of all later layers. To first order, the two differences after the last layer $L$ are

$$
\text{perturbed input:}\quad J_0\,\Delta X+\sum_{k=1}^{L}J_k\,(\delta^{*}_k-\delta_k),
\qquad
\text{split program:}\quad \sum_{k=1}^{L}J_k\,(\delta'_k-\delta_k).
$$

Here $\Delta X$ is the perturbation of the input, $\delta^{*}_k$ are the rounding errors of the perturbed run, and $\delta'_k$ those of the split program. The factors $J_k$ are the same in both. The perturbed run has one term more, $J_0\,\Delta X$, the propagated perturbation itself. If the $J_k$ are of similar size, it is about as large as one term of the sums. It therefore matters most in the first layers, whereas the sums dominate after many. The two sums have about the same magnitude if the perturbation changes the roundings as much as another order of additions does. This is an assumption, and it does not follow from the smoothness of the layers. It is plausible, because a relative change of one machine epsilon is about one unit in the last place, enough to change many roundings. In our network the error of the split program after the last layer was 0.8 (BF16) and 0.9 (FP32) times the response to the perturbation, as a median over 200 sets of weights.

The scale has three weaknesses. First, the network may hardly react to the chosen perturbation. The scale is then too small, and a correct program appears suspicious. Second, a rounding error common to both runs of the reference cancels in their difference, so an inaccurate reference is not detected. Third, a program that rounds too coarsely can stay close to the scale. When the sums of our network were accumulated in BF16 in place of FP32, the largest ratio was only 1.0 to 2.5 over 40 sets of weights.

In a deep network the method rests on the assumption that a small perturbation changes the roundings as much as another order of additions does.

#### Proofs of equality (research level)

A test covers only the inputs that it runs. Formal verification instead attempts to prove that two programs always agree. The tools represent both as a graph of operators. Scalify and Emerge then search for permitted transformations that turn one graph into the other. TrainVerify translates both into formulas and lets a solver prove that they agree for every input [TrainVerify paper (SOSP 2025), Section 4 Overview of TrainVerify].

| Tool                                        | What is compared                                                                                             | Result                                                                                                                                                                                         | Limitation stated by the authors                                                                                             |
|:--------------------------------------------|:-------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------|
| TrainVerify (TrainVerify paper (SOSP 2025)) | the execution plan of a split training run with the original model [TrainVerify paper (SOSP 2025), Abstract] | Llama 3 up to 405B and DeepSeek-V3 up to 671B [TrainVerify paper (SOSP 2025), Section 1 Introduction]                                                                                          | rounding and the order of additions are out of scope [TrainVerify paper (SOSP 2025), Section 9 Discussions and Limitations]  |
| Scalify (Zulkifli et al. 2025)              | graphs for inference from a vendor’s compiler [Zulkifli et al. 2025, 7.1. Verifying Large Real-world Models] | 17 of 19 known faults [Zulkifli et al. 2025, 7.3. Bugs Detection] and 5 new ones [Zulkifli et al. 2025, 7.3. Bugs Detection]                                                                   | faults that do not appear in the graph [Zulkifli et al. 2025, 8. Limitations and Future Work]                                |
| Emerge (Zhan et al. 2026b)                  | two implementations of the same model, for inference [Zhan et al. 2026b, Abstract]                           | 10 of 13 known faults [Zhan et al. 2026b, 5.2. RQ1: Bug Detection, ‘5.2.1. Reproducing Known Bugs’] and 8 new ones [Zhan et al. 2026b, 5.2. RQ1: Bug Detection, ‘5.2.2. Discovering New Bugs’] | some of its rules are validated only empirically, not proved, and may be wrong [Zhan et al. 2026b, 6.1. Threats to Validity] |

The numbers of detected faults depend on the chosen set. TTrace found all 11 faults of its own set [Jiang et al. 2025b, Section 6.2 Detected Silent Bugs], and of the 13 of Emerge it found 7 [Zhan et al. 2026b, 5.2. RQ1: Bug Detection, ‘5.2.1. Reproducing Known Bugs’].

A proof treats numbers as exact, so it cannot establish whether 16 bits are accurate enough. It also does not exclude faults below the graph, such as a kernel that is used incorrectly [Jiang et al. 2025b, Section 2.2 Challenges in Verification-Based Methods].

A proof covers all inputs but ignores rounding, whereas a test includes rounding but covers only some inputs.

## 4. From small tests to the full run

**In short.** Cheap tests run at every change of the code, and expensive ones less often. A test is informative only if it can fail, so its inputs are uneven, every kind of split is used, and an injected fault shows that the test detects it. Some faults depend on scale and are missed by small tests. For each of them one identifies the quantity that has to become large, and enlarges only that. Before a long run the whole system is tested once with its production settings.

The comparison of §3 uses a tiny model on two devices, whereas the production run uses a thousand devices for weeks. The gap between them is covered in stages.

### Tests at every change and later

A training program changes many times a day, and each change can introduce a regression, a fault in something that worked before. If tests ran only once a month, hundreds of changes would have to be searched for the cause of a failure. If all tests ran at every change, they would require more devices than most teams have.

The usual solution is to divide tests into tiers by cost. In torchtitan, at every proposed change, tests that require no real communication run on one GPU, and those that do require it on eight [torchtitan test README, Integration tests (Goal: E2E composability), ‘Principle’]. On the single GPU, communication is only simulated: a collective returns at once without sending anything. When a change has been merged, the whole set runs again with real communication [torchtitan test README, Integration tests (Goal: E2E composability), ‘Principle’].

Run cheap tests at every change, and expensive ones less often.

### Tests that are able to fail

A test that passes is informative only if it would have failed for an incorrect program. Three measures help to ensure this.

The first is **uneven input**. In §2 the wrong average gave the correct result when both devices had equally many tokens. Test data should therefore differ from device to device in the number of tokens, in length, and in value. One device may even have no valid token at all.

The second is to **split every kind of parallelism under test**. If the layers of a model are distributed over devices and each layer is split as well, the test requires at least two devices for each of the two splits. The test rules of Google’s MaxText require more than one device along every such split [MaxText test review rules, What to check]. In a group with a single member a reduction has no effect, so a missing one remains hidden.

The third is an **injected fault**. One deliberately introduces a fault into the program, for example by omitting one reduction, and runs the test. If the test still passes, it cannot detect this fault. Plumbline does the same: where a threshold could hide a fault, the check injects that fault and passes only if it is detected [Wen et al. 2026a, Section 3.2 Modular Checks and Diagnosis Tools, ‘3.2.5 Pass/Fail Rules’].

Use uneven inputs, use at least two devices for every kind of split, and inject a fault to verify that the test detects it.

### What small tests miss

TTrace could reproduce every fault of its study on a model small enough for one device [Jiang et al. 2025b, Section 6.4 System Efficiency and Scalability, ‘Large reference models’]. This works as long as the same code path is executed at small and at large scale. Most faults of §2 depend only on whether a value is split, and two devices are sufficient to reproduce them.

Other faults depend on how large a quantity is. The table lists what grows between a test and the production run.

| What grows               | What can fail                                                                                                                                  | A small test that detects it                                      |
|:-------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------|
| size of one tensor       | a counter in 32 bits overflows                                                                                                                 | one large tensor, without a model                                 |
| sequence length          | memory is exhausted at the longest sequence [Wen et al. 2026a, Section 4.2 Use Case 1: Day-0 Onboarding, ‘Failures depend on sequence length’] | one step at the maximum length                                    |
| number of steps          | outliers that appeared only after about 200 billion tokens [Fishman et al. 2024, Section 3 Outlier Amplification in Large-Scale FP8 Training]  | a small model, trained for long                                   |
| number of devices        | rare race conditions become frequent                                                                                                           | a delay added to one device                                       |
| number of servers        | the communication library selects another algorithm [Rhyner et al. 2026, Section 2.3 Parallelism Layouts]                                      | as a first check, two servers and messages of the production size |
| number of options in use | a fault that appeared only with two kinds of splits and an 8-bit format at once [Jiang et al. 2025b, Section 6.3 Case Studies on New Bugs]     | the production settings with a small model                        |

The row on steps is the hardest, because training time is difficult to shorten. Some instabilities, however, can be reproduced in small models if the learning rate is raised [Wortsman et al. 2023, Section 3.1 Reproducing two known instabilities at small scale] (see Lecture 3.1 §2).

Identify the quantity on which the fault depends, and make the small test large in that one respect.

### An example: an integer overflow

The first row of the table can be calculated. A signed 32-bit integer can be at most 2,147,483,647. Many kernels count the elements of a tensor in this format, and in small tests the count remains far below the limit.

In a report to PyTorch, attention scores of many sequences were combined in one tensor, and shorter sequences were padded to the longest. With 128 sequences, 8 heads, and a longest sequence of 1,456 tokens, the program crashed [PyTorch issue 207105, Reproducer]. The tensor has 128 × 8 × 1,456 × 1,456, or about 2.17 billion, elements, 1.1% more than the limit.Elements in the tensor \| 1,456² = 2,119,936 \| 128 × 8 × 2,119,936 = 2,170,814,464 \| Largest signed 32-bit integer: 2³¹ − 1 = 2,147,483,647 \| Ratio 1.011

With 126 sequences the count is still within the limit, and with 127 it is not.Just below and just above the limit \| 126 × 8 × 2,119,936 = 2,136,895,488, below 2,147,483,647 \| 127 × 8 × 2,119,936 = 2,153,854,976, above it The report also gives a second condition, by which only the start of the last sequence has to lie within the limit [PyTorch issue 207105, Root cause analysis]. Then 127 sequences still work and 128 fail. A test should therefore cover 126 to 128, which requires one GPU and no model.

Calculate the limit, and test just below and just above it.

### Tests of the data

A comparison of programs does not test the data. If both programs read the same incorrect data, they agree, and the loss still decreases.

Faults in data preparation are common. In Plumbline’s report the largest group of silent problems, 11 of 32, lay in the tokens or in the loss mask, which states which of them count for the loss [Wen et al. 2026a, Table 3]. For SmolLM3, a bug in the data processing had deleted all system messages [Hugging Face, Smol Training Playbook, \[First Things First: Evals Before Everything Else\](https://huggingfacetb-smol-training-pl…], the instructions that precede a conversation. The evaluation results had looked fine. The team noticed the fault when it interacted with the model, because the model ignored whatever the system message contained [Hugging Face, Smol Training Playbook, \[Why (Almost) Every Post-Training Pipeline Starts with SFT\](https://huggingfacetb-smol-tr…].

Two tests are cheap, and neither requires an accelerator. The first compares the prepared tokens with an independent version. Plumbline constructs it with the official chat template and tokeniser of the model [Wen et al. 2026a, Section 3.2 Modular Checks and Diagnosis Tools, ‘Data: chat template, tokenization and lo…] and compares every row. A chat template is the format in which a conversation is written as one sequence.

The second is to inspect a few prepared examples. The tokens are decoded back into text, and those that count for the loss are marked. This shows whether an instruction is missing, the end of an answer is not marked, or two documents run into each other.

Compare the tokens and the loss mask with an independent version, and read a few examples as the model receives them.

### The complete system before the start

Components that have each passed their tests can still fail together, with the production settings, machine, and data. The team of SmolLM3 went through a checklist before the start [Hugging Face, Smol Training Playbook, \[Preflight Checklist: What to Verify Before Training Starts\](https://huggingfacetb-smol-t…]. The following one combines theirs with the cases in this lecture.

1.  **Load.** Run every device under full load. For SmolLM3 this identified two GPUs that were throttling, that is, running at reduced speed [Hugging Face, Smol Training Playbook, \[Preflight Checklist: What to Verify Before Training Starts\](https://huggingfacetb-smol-t…].
2.  **Configuration.** Compare the settings and library versions in use with those intended.
3.  **A few steps.** Compare throughput, memory footprint, and initial loss with the estimates of Lecture 1.1.
4.  **Save and resume.** After a stop and a restart, the next steps must have the same loss as without the interruption.
5.  **Evaluate.** Run all evaluations once on a checkpoint.
6.  **The end of the data.** Let the job reach the end of a small data set (§6 explains why).
7.  **An alarm.** Stop one device deliberately, and verify that an alarm is raised and the records are written.

Test the whole system once with the production settings, from loading to the end of the data.

### Enough testing for a large run

No number of tests proves that a program is correct. A team should therefore specify in advance which tests a new layout, that is, a new way to split the model over devices, must pass. The five below are our recommendation and no accepted standard.

- **One step in 32 bits** of a small model agrees with one device, with uneven inputs and every kind of split in use. A separate test covers the initial weights.
- **The same step of the small model with the production settings** and number format agrees within a tolerance that was measured for this format.
- **Replicas agree** on all devices after a few steps.
- **Save and resume** restores every stored value.
- **Injected faults** have shown that each of these four tests can fail.

All five can be run on one or two servers. They do not cover the data, or faults that depend on scale, for which the table above gives further tests. How much checking is worth its cost in a long run is calculated in Lecture 0.1 §4. Tests of reinforcement learning, serving, and evaluation follow in Lectures 6.6 §7, 7.6 §7, and 9.3.

Specify in advance which tests a new layout has to pass, because no number of tests proves that it is correct.

Test plans of five projects

The test plans of five open projects are compared here, based on their own documentation as of December 2026. A merge queue in the table is a queue in which accepted changes are tested one after another, each on top of the preceding one.

| Project                                        | At every change                                                                                                                                                                                             | Later or less often                                                                                                                                                                             |
|:-----------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| torchtitan (torchtitan test README)            | one GPU with simulated groups, eight for tests with real ones [torchtitan test README, Integration tests (Goal: E2E composability), ‘Principle’]                                                            | the whole set with real communication after merging [torchtitan test README, Integration tests (Goal: E2E composability), ‘Principle’]                                                          |
| Megatron-LM (Megatron-LM CI guide)             | after a maintainer’s comment, the smallest set [Megatron-LM CI guide, Answer-First CI Facts], or on request a larger one with four steps and no golden values [Megatron-LM CI guide, Answer-First CI Facts] | the larger set with golden values in the merge queue [Megatron-LM CI guide, Answer-First CI Facts]                                                                                              |
| MaxText (MaxText test review rules)            | thousands of tests on CPUs and hundreds on TPUs [MaxText test review rules, MaxText Review Focus Area: Test Quality and Runtime Efficiency]                                                                 | full-size configurations only to check memory and shapes [MaxText test review rules, What to check]                                                                                             |
| DeepSpeed (DeepSpeed contributing guide)       | a preview of the GPU tests that would be selected by the changed files [DeepSpeed contributing guide, ¶9]                                                                                                   | for some workflows, these tests in the merge queue, if a label requests them [DeepSpeed contributing guide, ¶9]. If the selection is uncertain, all of them [DeepSpeed contributing guide, ¶10] |
| SGLang (SGLang CI guide) (an inference engine) | after approval, three groups in order, where a failure in the first skips the others [SGLang CI guide, Fail-Fast Layers]                                                                                    | twice a day on the main branch [SGLang CI guide, Tiers]                                                                                                                                         |

Reserve some expensive tests for fewer occasions, as all five projects do.

Selecting tests by the code they execute

A large project has thousands of tests, and there are two ways to select those that are relevant to a given change. A simple rule selects tests by the names of the changed files. A more exact one records which functions each test executes, and then selects the tests that executed the changed function.

ByteDance Seed and Peking University compared such rules on 100 real changes of an internal training codebase. The rule by files required 67.6% of the full GPU cost [Qiao et al. 2026 (FastCI), Table 1]. Their method, FastCI, required 28.6% [Qiao et al. 2026 (FastCI), Table 1]. On 30 historical faults both rules covered all 30 [Qiao et al. 2026 (FastCI), C.5 Historical Bug Replay].

Of the tests that a change actually affected, FastCI selected 66% [Qiao et al. 2026 (FastCI), Table 1] and the rule by files 76% [Qiao et al. 2026 (FastCI), Table 1], because FastCI omits tests that appear redundant. Thirty faults cannot reveal a small difference between the rules. The authors also note that two tests can execute the same lines with different inputs and conditions [Qiao et al. 2026 (FastCI), C.2 Test-Selection Replay and Coverage Reference], so one of them may detect what the other misses.

In one company’s study this cost less than half as much as selection by changed files. It ran fewer of the affected tests, and both ways covered all 30 historical faults.

Simulating many devices

A layout for many devices, for example 256, can be tested on one or a few in three ways. In a fake process group a collective returns at once and sends nothing. The program runs as if it were one of 256 processes.

This validates the configuration, the arrangement of the devices, shapes, and the memory of one device [torchtitan debugging guide, Fake Backend Debugging]. The computed values are meaningless, because no value was received from another device. The guide of torchtitan states this explicitly: success does not prove that the loss, the distribution, or the throughput is correct [torchtitan debugging guide, Interpreting failures].

Another tool does compute the values. PyTorch’s `LocalTensor` holds the shards of all devices in one process [PyTorch 2.16 LocalTensor tutorial, \[What is LocalTensor?\](https://docs.pytorch.org/docs/2.16/notes/localtensortutorial.html#…] and performs the collectives on them. It can reveal wrong numbers without a second device, although it is slow [PyTorch 2.16 LocalTensor tutorial, \[Key Benefits\](https://docs.pytorch.org/docs/2.16/notes/localtensortutorial.html#id2)]. A hang cannot occur in it, since all devices advance together.

A third approach lets a few devices run the original program, while the others are replayed from a recording [Jia et al. 2026, Abstract]. According to its authors this shows time and memory at full scale, but not convergence or numerical errors [Jia et al. 2026, 3.2. Assumptions and Scope].

A simulated group validates shapes and settings, but not the numbers.

Golden values and repeated tests

Tests are easily weakened after two events: a golden value no longer matches, or a test fails only intermittently.

When Megatron-LM upgraded its libraries, 72 tests no longer agreed with their golden values [Megatron-LM issue 5059, Description (ko3n1g, 2026-05-29)]. The difference lay in the fourth or fifth digit [Megatron-LM issue 5059, Description (ko3n1g, 2026-05-29)] and was attributed to the new libraries. The proposed remedy was to store the new values [Megatron-LM issue 5059, Then run a single functional test, e.g]. This is correct if the explanation is correct. If a real regression had been introduced with the same update, it would now be the expected result. Each replacement should therefore record the old value, the new value, and the reason.

Tests also fail because a machine fails, and so many systems simply repeat them. Megatron-LM retries up to three times [Megatron-LM CI guide, Identifying Failure Root Cause]. This can hide a real fault. If a race condition makes a test fail in 30% of the attempts, four attempts let it pass in 99% of all cases.Four attempts at an unreliable test \| All four fail: 0.3⁴ = 0.0081 \| At least one passes: 1 − 0.0081 = 99.2%

Record why a golden value was changed, and count every repeated test.

Rare faults and many devices

A rare error can remain hidden in a small test and be frequent in a large run. Some errors depend on the order of concurrent events, for example on which of two operations finishes first. Such an error is called a race condition. Suppose that it occurs with probability $q$ on one device in one step, independently of all others. Over $S$ steps on $G$ devices, the probability of observing it at least once is

$$
P \;=\; 1-(1-q)^{GS}.
$$

Consider one error in a million, $q=10^{-6}$, and a test of 100 steps. On 8 devices the probability is 0.08%, whereas on 10,000 devices it is 63%.Probability of observing a rare fault in 100 steps \| 8 devices: 8 × 100 = 800 device steps, 1 − 0.999999⁸⁰⁰ = 0.08% \| 10,000 devices: 10,000 × 100 = 1,000,000 device steps, 1 − 0.999999¹⁰⁰⁰⁰⁰⁰ = 63% The same program passes nearly every small test and fails within the first minutes of the large run.

Repeating the small test is inefficient, because 8 devices would require 125,000 steps for the same probability.Steps on 8 devices for the same probability \| 1,000,000 ÷ 8 = 125,000 It is better to provoke the error. One can add a delay on one device, or give it less data than the others.

A fault that occurs once in a million device steps is hardly ever observed on 8 devices, but often on 10,000.

## 5. Finding the cause

**In short.** Most searches follow the same five steps: reproduce the failure, reduce it, locate the fault, change one thing at a time, and keep a test that would have detected the fault. The first hypothesis is often wrong or covers only a part of the cause. A list of what differs from the last working state is more reliable than a guess.

Some failures occur in spite of all tests. If several things are then changed at once, the failure may disappear while its cause remains unknown, and it can recur. A systematic search avoids this.

### The steps of a search

In the experience of the engineer Stas Bekman, most of the effort goes into locating the cause, and the fix is then usually easy [Bekman, The Art of Debugging, The debugging loop].

1.  **Reproduce the failure.** Find conditions under which it occurs every time, or at least often. Otherwise one cannot determine whether a fix was effective.
2.  **Reduce it.** Use fewer layers, less data, one server, and one device [Bekman, The Art of Debugging, The debugging loop] as long as the failure remains. Each attempt then takes seconds and not hours.
3.  **Locate the fault.** Determine which version of the code, which file, which input, or which device makes the difference. If an older version worked, the versions between can be halved repeatedly, which is called bisection. Out of 1,000 changes, ten attempts identify the relevant one.Bisection of 1,000 changes \| 2¹⁰ = 1,024, more than 1,000 \| 10 attempts
4.  **Change one thing.** Change it, run again, and verify [Bekman, The Art of Debugging, The debugging loop]. When the failure has disappeared, undo the change once, to confirm that it returns.
5.  **Add a test.** The small program from step 2 becomes a permanent regression test.

Before each attempt, write down the expected result. A deviation from it shows that the hypothesis was wrong.

Reproduce the failure, reduce it, locate the fault, change one thing, and add a test that would have detected it.

### An example: a drop in throughput

Within hours of the first launch of SmolLM3, the training throughput collapsed [Hugging Face, Smol Training Playbook, \[Scaling Surprises\](https://huggingfacetb-smol-training-playbook.hf.space/#scaling-surpri…]. No small run before had behaved like this, so the team asked what had changed [Hugging Face, Smol Training Playbook, \[Scaling Surprises\](https://huggingfacetb-smol-training-playbook.hf.space/#scaling-surpri…]. It identified three differences: the state of the hardware, the size of the data, and the planned number of steps. Each hypothesis was then tested separately.

| Hypothesis         | Test                                                                                                                                                                                 | Result                                                                                                                                                                       |
|:-------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| shared storage     | copy the data to the local disks of each server [Hugging Face, Smol Training Playbook, \[Scaling Surprises\](https://huggingfacetb-smol-training-playbook.hf.space/#scaling-surpri…] | the drops continued, and became sharper [Hugging Face, Smol Training Playbook, \[Scaling Surprises\](https://huggingfacetb-smol-training-playbook.hf.space/#scaling-surpri…] |
| a defective server | run on single servers, one after another [Hugging Face, Smol Training Playbook, \[Scaling Surprises\](https://huggingfacetb-smol-training-playbook.hf.space/#scaling-surpri…]        | the same drops on each, so no server was at fault                                                                                                                            |
| number of steps    | plan 32,000 steps in place of 3 million [Hugging Face, Smol Training Playbook, \[Scaling Surprises\](https://huggingfacetb-smol-training-playbook.hf.space/#scaling-surpri…]         | the drops became smaller                                                                                                                                                     |
| the data loader    | use the older training framework, with another data loader, on the same data [Hugging Face, Smol Training Playbook, Long run (3.2M steps)]                                           | no drops, and none after this data loader had been integrated into the new framework [Hugging Face, Smol Training Playbook, Long run (3.2M steps)]                           |

There were two causes. The shared storage was too full. It evicted parts of the data during the training, which then had to be fetched again from slower storage [Hugging Face, Smol Training Playbook, \[Scaling Surprises\](https://huggingfacetb-smol-training-playbook.hf.space/#scaling-surpri…]. The second cause lay in the data loader, which built one large index for all planned steps [Hugging Face, Smol Training Playbook, Long run (3.2M steps)] and therefore required more memory the longer the planned run was. No small run had revealed it, because small runs have few steps.

Two decisions made the search succeed. The failure could be reproduced on a single server, where each attempt was cheap. And the last step changed only one thing. The test with the older framework had changed more than the data loader, so the data loader alone was then replaced in the new one. If a list of differences is not sufficient, a timeline of the running job shows what the devices wait for (see Lecture 1.4 §4).

List what changed, and test one difference at a time. The first fix may remove only a part of the problem, as it did here.

### From the large job to a minimal program

To reduce a failure, one removes components one after another, and verifies after each step whether the failure still occurs.

Suppose that the loss of our transformer is wrong on 64 devices. With two devices the loss is still wrong, so the number of devices is irrelevant. With one layer in place of 80 it is still wrong, so the depth is irrelevant as well. With sequences of equal length it is suddenly correct. The length matters, and the search turns to padding and averages (§2).

Every component that is not needed is left out. A component whose removal makes the failure disappear is restored, and the next one is tried. One begins with the largest savings: servers, then devices, layers, and real data. The result is called a minimal reproduction, and it often reveals the cause directly.

The opposite direction also works. A team that ported the training of the TeleChat3 models to other hardware began with one device, a tiny model, and no parallelism [Liu et al. 2025m, Section 3.2 End-to-End Model Accuracy Alignment, ‘3.2.1 Cross-Hardware Precision Alignmen…]. It then added parallelism, devices, and size until the discrepancy reappeared [Liu et al. 2025m, Section 3.2 End-to-End Model Accuracy Alignment, ‘3.2.1 Cross-Hardware Precision Alignmen…]. The component added last is the first suspect.

Some failures disappear as soon as anything is removed. They depend on scale, on timing, or on memory pressure, and the table in §4 indicates what to enlarge again.

Remove every component that the failure does not require. If the failure disappears, examine the component that was removed last.

A fault that requires memory pressure

In one published search, the reduced program worked although it contained the faulty code. The company AI21 encountered this case when it served its model with vLLM. About one prompt in a thousand produced meaningless text [AI21, vLLM Mamba debugging post, One token to corrupt them all: a vLLM debugging tale]. The first attempts to reproduce it produced only correct answers [AI21, vLLM Mamba debugging post, Reproducing the unreproducible].

The test lacked memory pressure. The team did not add more requests. It lowered the share of memory that the program may use from 0.9 to 0.2 [AI21, vLLM Mamba debugging post, Implementing memory constraints], and the fault became reproducible. After the identifier of each request had been added to the log, one line stood out: a request for which the program had scheduled only a single token [AI21, vLLM Mamba debugging post, vllm/v1/attention/backends/utils.py].

The program interpreted a single token as the sign that an answer was already being generated [AI21, vLLM Mamba debugging post, vllm/v1/attention/backends/utils.py]. When memory was short, however, a new prompt could also be allocated only one token [AI21, vLLM Mamba debugging post, The root cause]. The model then continued from the state that an earlier request had left behind. The missing test is a new prompt whose first piece has length 1.

Some faults require a condition, such as memory pressure, that has to be created deliberately.

An eight-server failure reproduced on one server

The Plumbline report contains a complete diagnosis, of a job on eight servers that ran out of memory in its first backward pass. In the log, each GPU of the last group had requested a single allocation of hundreds of gigabytes [Wen et al. 2026a, Section 4.3 Use Case 2: Root-Cause Tracing, ‘Case study: an out-of-memory error’], and the amount increased with the length of the rows.

*Reduce it.* If the length is decisive, eight servers are not required. A run on one server with long rows reproduced the error in about 3 minutes [Wen et al. 2026a, Section 4.3 Use Case 2: Root-Cause Tracing, ‘Case study: an out-of-memory error’].

*Locate the fault.* Inspection of the code gave a formula for the size of the allocation. It matched all 16 requests in the logs exactly [Wen et al. 2026a, Section 4.3 Use Case 2: Root-Cause Tracing, ‘Case study: an out-of-memory error’].

This alone proves little, because the length in the formula had been chosen to fit [Wen et al. 2026a, Figure 6]. A second result provides strong evidence. On the single server, every length determined in this way was the length of a real row in the batch, and on the eight servers the largest one was the longest row in the data [Wen et al. 2026a, Figure 6]. A hypothesis such as “long rows require more memory” would have predicted only that the number increases.

Look for an explanation that predicts a number, because it can be tested more rigorously than one that predicts only a direction.

#### Automatic reduction (research level)

Removing components and testing again is a mechanical procedure, so it can be automated. PyTorch has a tool for models that pass through its compiler, which works in stages. The setting `eager` only records the operators, `aot_eager` also prepares the backward pass, and `inductor` generates new kernels. The first question is which stage fails. If the model runs with the backends `eager` or `aot_eager` and fails with `inductor`, the fault lies in Inductor [PyTorch Inductor debugging tutorial, Determine component of error] (see Lecture 1.3 §3). The tool then removes operators and inputs until the smallest failing program is left [PyTorch Inductor debugging tutorial, Accuracy debugging]. One of its methods, delta debugging, removes large pieces first and then progressively smaller ones.

After each removal the tool must decide whether the fault is still present. For a crash this is easy. For a wrong number it requires a comparison with a tolerance, and all of §3 applies. If the tolerance is too strict, the tool will reduce the program to a harmless rounding difference.

A program can be reduced automatically if a test can decide for each version whether the fault is still present.

## 6. Hangs

**In short.** In a hang, one device does not join a collective, and all others wait for it. They appear fully utilised while they wait. The first device to report the hang is usually not the one at fault. To identify that one, the records of the collectives of all devices are aligned and searched for the first difference. Such records exist only if recording was enabled beforehand.

A hang provides little evidence. There is no error message, no wrong number, and no line of code to inspect. The five steps of §5 still apply, but the second and third require some knowledge of how devices wait for each other.

### Why one device can stop all

A collective completes only when every member has joined it. Of four devices, let device 3 omit one all-reduce, because a condition in its program is false. The other three enter it and wait. Device 3 continues to its next collective, which does not match the first, and waits there. None of them can continue, and none can detect the cause by itself.

NCCL, the communication library for NVIDIA GPUs, does not detect it either, because it does not check whether the calls of the devices match [PyTorch blog, Flight Recorder, What is the NCCL watchdog timeout?]. The waiting GPUs repeatedly query whether the others have arrived, and so the monitoring shows a utilisation of 100% [Pan et al. 2023, 2.2. Community Discussions]. This number indicates that a GPU is occupied, and not that the job advances (see Lecture 1.4 §1).

Progress has to be measured by the time since the last completed step. PyTorch has a watchdog for this purpose. It terminates the job when an operation has waited longer than a specified timeout, by default 10 minutes [PyTorch blog, Flight Recorder, What is the NCCL watchdog timeout?].

Measure progress by the time since the last completed step, because devices that only wait also show a utilisation of 100%.

### An example: 16 GPUs at the end of the data

Kim et al. continued the training of a model of 32 billion parameters on 16 GPUs in two servers. For about five hours the run progressed normally [Kim et al. 2026f, Section 5.1 Observed symptom]. Then the job hung for three hours [Kim et al. 2026f, Section 5.1 Observed symptom], until the watchdog terminated it. There had been no error message [Kim et al. 2026f, Section 5.1 Observed symptom], and fifteen of the sixteen GPUs showed a utilisation of 100% [Kim et al. 2026f, Section 5.2 Diagnosis via triage + + flight recorder]. The timeout of the watchdog was later increased from 10 to 30 minutes [Kim et al. 2026f, Section 7.3 The external watcher — observe from outside the run]. The report does not explain why it terminated the job only after three hours. The wait alone cost 48 GPU-hours.Time lost while waiting \| 16 GPUs × 3 hours = 48 GPU-hours

The cause lay in the data. The documents had been distributed evenly among the GPUs, but they had different lengths, so one GPU received 53 blocks of text fewer than another, which had about 30,900 [Kim et al. 2026f, Section 5.3 Root cause: per-rank packed-block imbalance]. The first exhausted its data and proceeded to save the model. The other fifteen were still training [Kim et al. 2026f, Section 5.2 Diagnosis via triage + + flight recorder] and waited for it.

The difference was 0.17%, and no short trial with the full data could have revealed it.Difference in the amount of data \| 30,888 − 30,835 = 53 blocks \| 53 ÷ 30,888 = 0.17% The fix is simple: all GPUs stop at the smallest number of blocks [Kim et al. 2026f, Section 5.5 evenfix — the runtime guard we deployed]. The test requires very little data. Each device receives a small and unequal amount, and the job runs to the end. Lecture 6.0 §6 describes the case for fine-tuning.

Let a small job with unequal amounts of data run to its end, because this kind of hang occurs only there.

### Identifying the device that differs

After the timeout one device writes an error message, and it is natural to examine that device first. However, it is rarely the one at fault [PyTorch blog, Flight Recorder, Why is the NCCL watchdog timeout hard to debug?]. Its timeout expired first because it had waited longest. It had arrived early, so it was probably working correctly.

The preceding collectives of each device provide more information. PyTorch’s flight recorder keeps a record of the most recent collectives on every device, with their order and state. It records unless its size has been set to 0 [PyTorch 2.16 NCCL variables, PYTORCH NCCL Backend Environment Variables]. After a timeout each device can write its records to a file. This is enabled by default [PyTorch 2.16 NCCL variables, PYTORCH NCCL Backend Environment Variables] according to PyTorch’s reference page and disabled [PyTorch flight recorder tutorial, Enabling Flight Recorder] according to its tutorial, so it should be set explicitly. All files are copied into one folder, and the program `torchfrtrace` reports the devices that are probably at fault [PyTorch flight recorder tutorial, Analyzing Flight Recorder Dumps]. It aligns the records and searches for the first position at which they differ.

**Figure 4.** Four devices should perform the same four collectives in the same order. Device 3 skipped the second one, so all of them wait. Device 1 reports first, but the records show that device 3 is the one that differs. *Try:* step back in time to see that all four look alike while they wait. Then choose “network fault”, where the records agree and the search has to continue outside the program. *Simplified:* one group of devices, invented times, and records from every device.

The first difference indicates the location in the program where device 3 took another branch. There one looks for a condition that can be true on one device and false on another, such as “has data left”.

If all records agree, a wrong order in the program is excluded, but nothing else is proved. The next step is a small program that runs only collectives on the same devices [Cui et al. 2025c, Section 5.1 Fast Runtime Error Diagnosis, ‘Diagnosis using call stack analysis’]. If it hangs too, the network or a chip is suspect, and repeated halving of the group identifies the defective one. If it passes, the fault may still be intermittent. Then repeat the job on other machines, and check whether the same components were involved in earlier failures. A defective GPU also causes failures in other, unrelated jobs [PyTorch blog, Flight Recorder, Category 4: Network or hardware issue].

Compare the records of all devices and identify the first difference, because the first device to report is rarely at fault. If the records agree, test the network and the devices separately.

### Common causes and preparation

Engineers at Meta classified the causes of watchdog timeouts in their own training jobs into four groups [PyTorch blog, Flight Recorder, Deep dive: What causes NCCL collectives to time out?].

- **The part of the program that runs on the CPU.** It is blocked or slow on one device, or takes another branch, for example because its data are exhausted.
- **A computation on the GPU.** It never completes, so the collective behind it never starts.
- **Wrong arguments.** One device expects more data than the other sends.
- **Network or hardware.** A cable or a chip has failed.

The first group caused more than 60% of the timeouts [PyTorch blog, Flight Recorder, Category 1: CPU-side issues], and the last between 20 and 30% [PyTorch blog, Flight Recorder, Category 4: Network or hardware issue]. Three of the four frameworks in this count serve recommendation systems and not language models [PyTorch blog, Flight Recorder, Deep dive: What causes NCCL collectives to time out?], so the shares may be different elsewhere.

Not every interruption is a hang. While a checkpoint is saved, the GPUs wait as well, in the job above for about two minutes [Kim et al. 2026f, Section 3.3 Two discriminations that resolve ambiguous states]. The threshold of an alarm has to exceed the longest normal pause.

The search has to be prepared. Recording must be enabled, every device must be able to write its records, and the location of the files must be known. The most reliable way to verify this is to cause a hang deliberately once. Hangs in a production run are the subject of Lecture 5.3 §2 and §3.

Verify before the run that the records are kept and written, because the records cannot be obtained afterwards. In one company’s report most causes lay in the part of the program that runs on the CPU.

Power and utilisation as evidence

Power and utilisation help to distinguish a hang from a normal pause. A GPU that only waits consumes little power, although its utilisation is shown as 100%. In the job with 16 GPUs it was about 190 W in the hang, against 940 to 1,040 W during computation [Kim et al. 2026f, Section 3.2 The B300 power-draw bands].

Low power alone is no proof. It was just as low in a normal pause for saving a checkpoint. In this job the pattern over the GPUs distinguished the two. In the pause only the first GPU, which writes the file, showed a utilisation of 0% [Kim et al. 2026f, Section 3.3 Two discriminations that resolve ambiguous states]. In the hang it was another one, the GPU that had exhausted its data [Kim et al. 2026f, Section 5.2 Diagnosis via triage + + flight recorder]. The authors report that they identified the hang in this way within seconds, before they opened the records [Kim et al. 2026f, Section 3.4 The triage procedure]. If the first GPU itself is at fault, only the duration of the pause remains as an indication.

Low power shows that the GPUs wait. Whether the wait is normal follows from its duration, and from which GPU is idle.

What a difference in the records suggests

Each kind of difference between the records indicates where to search next, and a second source can provide further evidence. The table follows the account by Meta’s engineers (PyTorch blog, Flight Recorder).

| What the records show at the first difference | Where to search first                                                                                                                                                                                                                                                               |
|:----------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| one device has no entry                       | this device is blocked or slow in the part that runs on the CPU, or took another branch [PyTorch blog, Flight Recorder, How to leverage FR dumps for post-timeout analysis?], or its GPU hangs [PyTorch blog, Flight Recorder, How to leverage FR dumps for post-timeout analysis?] |
| the same collective, but in another state     | the same causes, or the network [PyTorch blog, Flight Recorder, How to leverage FR dumps for post-timeout analysis?]                                                                                                                                                                |
| another collective                            | the program took different branches [PyTorch blog, Flight Recorder, How to leverage FR dumps for post-timeout analysis?]                                                                                                                                                            |
| another size or number format                 | wrong arguments [PyTorch blog, Flight Recorder, How to leverage FR dumps for post-timeout analysis?]                                                                                                                                                                                |
| no difference, all waiting                    | the network [PyTorch blog, Flight Recorder, How to leverage FR dumps for post-timeout analysis?]                                                                                                                                                                                    |

A second source is the stack dump, the list of functions that each process is executing at the moment. FLARE, a diagnosis tool for training clusters, uses it in this way. If one process is stopped in a function that is not communication [Cui et al. 2025c, Section 5.1 Fast Runtime Error Diagnosis, ‘Diagnosis using call stack analysis’], it is the suspect. If all are stopped in the same communication [Cui et al. 2025c, Section 5.1 Fast Runtime Error Diagnosis, ‘Diagnosis using call stack analysis’], the list does not show which device or cable is at fault, and the communication itself has to be examined.

A debugger can itself cause a hang. A breakpoint stops a single process, and all others then wait for it. In torchtitan, a breakpoint on a device whose output is not shown hangs without ever showing a prompt [torchtitan debugging guide, Distributed Breakpoints and LOGRANK].

A difference gives a direction for the search, and not a diagnosis.

A hang to reproduce on a laptop

A hang can be reproduced without a GPU. In the following program, which is ours and requires only standard Python, four threads represent four devices. The program counts them from 0, as most libraries do, so the faulty device has the number 2 here. An all-reduce of the token counts depends on a condition, and device 2 has drawn a batch without any valid token.

``` sourceCode
VALID = [5, 7, 0, 6]                     # valid tokens on each device
WORK = [0.04, 0.08, 0.12, 0.0]           # work before a collective, in seconds

def step(rank, group):
    time.sleep(WORK[rank])
    group.all_reduce(rank, 1.0, "all_reduce:gradients")
    time.sleep(WORK[rank])
    if VALID[rank] > 0:                  # the fault
        group.all_reduce(rank, VALID[rank], "all_reduce:token count")
    group.all_reduce(rank, 1.0, "all_reduce:gradient norm")
```

With a timeout of half a second it prints this.

    rank 3: timeout in collective 2 (all_reduce:token count)
    ...
    1 ['gradients/completed', 'gradients/completed', 'gradients/completed', 'gradients/completed']
    2 ['token count/started', 'token count/started', 'gradient norm/started', 'token count/started']

Device 3 reports first, although it is not at fault. It had no work before the collective, arrived first, and waited longest. The records show at position 2 that device 2 is in another collective. The fix is to remove the condition and let the device contribute a zero.

In 200 runs with these delays, device 3 always reported first. Without the delays all four arrive almost simultaneously, and chance decides. The faulty device then reported first 10 times in one series of 100 and 23 times in another. The first report therefore does not exonerate a device either.

Both collectives here sum one number. Our toy group compares their names and therefore stops at once. A real library that does not compare them might combine the two calls into a wrong sum, and the hang would occur only later. This is our conclusion, and we did not test it with NCCL.

The first device to report can be healthy or faulty, so compare the records of all.

#### Point-to-point records, and groups that overlap (research level)

Two kinds of hang are harder to interpret than the example in Figure 4.

**Point-to-point transfers.** When a model is split by layers, one device sends its result directly to another. In the flight recorder, single transfers inside a coalesced group keep the state “scheduled” by design [PyTorch issue 137969, Comment (wconstab, 2024-10-15)], because the group runs as one kernel [PyTorch issue 137969, Comment (wconstab, 2024-10-15)]. Only the entry for the whole group shows the true state. A reader who does not know this sees unfinished transfers everywhere and searches in the wrong place.

**Groups that overlap.** With several kinds of parallelism, each device belongs to several groups. Suppose that device A starts a collective of group 1, while its partner B is already waiting in group 2 for A. Each holds what the other requires, and both wait indefinitely, which is called a deadlock. The program is correct for every group on its own. Pan et al. show that a different order on different devices is a necessary condition [Pan et al. 2023, 2.3. Analysis of GPU Collective Deadlocks]. In their simulation with 3,072 GPUs and a probability of one in a billion for such a change of order, 0.47% of the rounds ended in a deadlock [Pan et al. 2023, Table 1]. The share increases with the number of GPUs [Pan et al. 2023, 2.4. Simulation Based Analysis, ‘2.4.3. Result Analysis’]. A layout can therefore pass every test on 8 GPUs and hang at full scale.

Newer versions of NCCL can force the GPU to execute the operations in the order in which they were scheduled [PyTorch blog, Flight Recorder, Cross-rank CPU execution divergence, ‘Edge case: Collective GPU execution reordering’].

Code that is correct for each group can still deadlock if a device belongs to several.

## 7. Loss spikes and numerical faults

**In short.** A loss spike can be caused by the data, the program, the number format, or a defective device. Repeating the step under one changed condition at a time makes some of these causes more likely, although none is ever certain. If a good and a bad run exist, the cause lies at or before the first operator where they differ by more than rounding. If a run fails only in a low-precision format, raising the precision of one component at a time indicates where to search.

During the training of K2-Horizon, a model with 375 billion parameters, “the loss jumped from about 0.9 to about 18” [Team et al. 2026g, Section 3.3 The Training Runs, ‘Rollbacks in practice’]. Such a sudden increase is called a loss spike. The curve looks the same whether one batch contained unusual data, a rounding error was amplified, or a chip multiplied incorrectly. Experiments can narrow down the cause. Spikes that originate in the architecture of the model are treated in Lecture 3.1 §5.

### The order of the checks

The idea is to repeat the same step and to change one condition each time. This requires a checkpoint from shortly before the spike, with the weights, the state of the optimiser, the position in the data, and the state of the random number generators. It also requires a deterministic program (see Lecture 1.4 §6). The spike “recurs” if the loss jumps at the same step or within a few steps of it.

The table gives the order that we recommend. The first two rows belong together, because a defective chip is unlikely only if the spike has also recurred on other devices.

| Repeat the step         | If the spike recurs                                                                        | If it does not                                        |
|:------------------------|:-------------------------------------------------------------------------------------------|:------------------------------------------------------|
| 1\. on the same devices | data, state of the model or optimiser, program, number format, or a chip that always fails | chance: timing, or a device that fails intermittently |
| 2\. on other devices    | data, state, program, or number format                                                     | one of the first devices                              |
| 3\. with other data     | state, program, or number format                                                           | this batch                                            |
| 4\. in 32 bits          | data, state, or program                                                                    | number format                                         |

The data were part of the cause in the work on OLMo 2. The team examined the batches in which spikes had occurred and found many documents with long repeated sequences of tokens [OLMo et al. 2024, Section 3.1 Repeated n-Grams]. The relation was not deterministic. The same sequence could cause a spike in one order of the data, and none after the data had been reshuffled [OLMo et al. 2024, Section 3.1 Repeated n-Grams]. On average, however, spikes became less frequent when such sequences were removed [OLMo et al. 2024, Section 3.1 Repeated n-Grams]. In the table this corresponds to row 3, and it shows that a batch may be harmful only in combination with a certain state of the model.

No answer is certain. The checkpoint may already have been corrupted before the spike, which then recurs under every condition. Changing to 32 bits also changes every rounding, so a spike may disappear by chance. And a defective device does not fail every time. Among the defective GPUs in a study at ByteDance, the share of repetitions with a wrong result ranged from 100% down to one in a hundred million [Zheng et al. 2026 (SDCs in the Wild), Section 2.3 SDC Impact in LLMTraining] (see Lecture 5.4).

Repeat the step on the same devices, then on others, then with other data, and then in 32 bits. Each result makes some causes more likely, and none is certain.

### What to do with the run

The search takes time, and the run should continue. Often the loss recovers by itself. Then one can usually continue [Hugging Face, Smol Training Playbook, \[Staying the Course\](https://huggingfacetb-smol-training-playbook.hf.space/#staying-the-c…] and records the step for later analysis. If it recovers very slowly or not at all, the most common remedy is to roll back to a checkpoint before the spike and skip the batches around it [Hugging Face, Smol Training Playbook, \[Staying the Course\](https://huggingfacetb-smol-training-playbook.hf.space/#staying-the-c…]. For a loss that does not recover, the team of SmolLM3 warns that a rollback alone is not sufficient [Hugging Face, Smol Training Playbook, \[Staying the Course\](https://huggingfacetb-smol-training-playbook.hf.space/#staying-the-c…]. It suggests, for example, stricter gradient clipping, which limits the size of the gradients (Hugging Face, Smol Training Playbook).

K2-Horizon shows that the most recent checkpoint is not always early enough. The spike occurred near step 199,555. Resumed from step 199,500, the loss spiked again at nearly the same step in five of the six attempts that reached it [Team et al. 2026g, Section 3.3 The Training Runs, ‘Rollbacks in practice’]. Resumed from step 196,000, the run passed this point without a spike [Team et al. 2026g, Section 3.3 The Training Runs, ‘Rollbacks in practice’]. Soon afterwards new spikes followed, and near step 200,520 another deeper rollback was necessary [Team et al. 2026g, Section 3.3 The Training Runs, ‘Rollbacks in practice’]. The report identifies no cause for these spikes. For late spikes in general it suspects the long phase at a constant learning rate [Team et al. 2026g, Section 3.3 The Training Runs, ‘Spikes across the fleet’]. A run can therefore continue while the cause of its spike remains unknown. If the cause is a fault in the program, no rollback helps, and the fix has to come first.

If the loss recovers by itself, continue and record the step. If not, roll back to a checkpoint before the spike, and further back if it recurs. If a rollback does not help, the program, the data, or the configuration has to change.

### The first difference between two runs

Sometimes a good run is available for comparison with the bad one. For example, the old version of the code works and the new one does not, or the step works on one device and fails on two. The two runs are then compared operator by operator.

At some operator the results differ for the first time, and from there the difference propagates. PyTorch’s `DebugMode` helps to locate this operator. It stores a hash, a short fingerprint, of every result, and the first hash that differs shows where the divergence originates [PyTorch DebugMode recipe, Log Triton kernels].

Two caveats apply. An operator that was not recorded may have caused the difference, so the cause lies at this operator or before it. And if the two runs add in a different order, the first difference is only rounding. One then searches for the first difference above the tolerance of §3.

The same method identifies the origin of an invalid number, called NaN for “not a number”. One searches for the first operator whose inputs were valid and whose result was not.

Search for the first difference that is larger than rounding, because the cause lies there or before it.

### Precision, one component at a time

If a model converges in 32 bits and diverges in 8, the number format is involved. But a model has hundreds of operators, and perhaps only one of them requires higher precision. To identify it, one raises the precision of a single component and leaves the rest unchanged. If the failure disappears, this component is the place to investigate.

Fishman et al. applied this method to the 8-bit format FP8. A Llama 2 model with 7 billion parameters diverged, but only after training on 220 billion tokens [Fishman et al. 2024, Section 1 Introduction]. When the last linear layer of the feed-forward blocks was kept in a higher precision, the training converged [Fishman et al. 2024, Section 4.4 Smooth-SwiGlu]. An analysis of the values in this layer revealed the reason: the activation function before it can produce a few extremely large values, or outliers [Fishman et al. 2024, Section 4.4 Smooth-SwiGlu]. The scale of the 8-bit numbers was derived from earlier steps [Fishman et al. 2024, Section 2 Background and Challenges of FP8 Training in LLMs], so a sudden outlier exceeded the range.

The run with the changed component must be long enough for the failure to appear. A checkpoint from shortly before it reduces this time. Often the change also selects another kernel, and then the result reflects both together. Lecture 3.4 treats training in low precision.

Raise the precision of one component at a time. If the failure disappears, investigate that component first.

Invalid numbers

An invalid number propagates quickly, so its origin has to be traced. A sum with one NaN in it is NaN. After a single all-reduce every device therefore holds it, and the device that reports it provides no information about the origin. The search has to examine the inputs of the collective, before the values were combined.

PyTorch can perform this check. If the variable `TORCH_DIST_NAN_CHECK` is set to 1, the inputs of every collective are checked for NaN [PyTorch 2.16 NCCL variables, PYTORCH NCCL Backend Environment Variables]. The check is disabled by default. It does not detect a NaN that arises in the collective itself, for example when one device sends plus infinity and another minus infinity. It is therefore better to test for infinite values as well.

The line of code in the error message can also mislead. The GPU executes asynchronously, that is, behind the program, so that the reported line is usually the wrong one [Bekman, The Art of Debugging, Cryptic CUDA errors]. Synchronous execution can be enforced. The report then becomes exact, but race conditions may appear or disappear [Bekman, The Art of Debugging, Localization techniques].

Inspect the inputs of the collective, because it propagates the NaN to every device.

How attention in 16 bits made small models collapse

This box describes a study by Xie et al. that identified the sensitive component of a model by correcting the gradient of one group of weights at a time. Small transformers trained normally for a while and then collapsed. In the first experiment the attention kernel was a research implementation. It computed everything in BF16, including its running sums, which vendor kernels keep in 32 bits [Xie et al. 2026b, Section 2.1 A streaming-softmax kernel computed in bf16]. All six runs collapsed between steps 700 and 1,400 [Xie et al. 2026b, Section 2.1 A streaming-softmax kernel computed in bf16].

The authors did not simply replace the kernel. In every step they computed the gradients twice, with the faulty kernel and with one that computes in 32 bits. Then they replaced the gradient of one group of weights by the accurate one and left all others unchanged [Xie et al. 2026b, Section 3.1 Restoring one gradient at a time]. Restoring only the gradient of the weights for queries and keys prevented the collapse in every model tested [Xie et al. 2026b, Section 3.1 Restoring one gradient at a time]. Restoring that of the feed-forward weights prevented none [Xie et al. 2026b, Section 3.1 Restoring one gradient at a time]. Nothing else in the step was changed, so the errors in these gradients caused the collapse.

A second experiment in the same paper provides weaker evidence. With PyTorch’s own attention kernel in BF16, all six runs collapsed [Xie et al. 2026b, Section 2.2 PyTorch’s fused bf16 attention], and with attention in 32 bits none did [Xie et al. 2026b, Section 2.2 PyTorch’s fused bf16 attention]. But this changed the implementation together with the number format [Xie et al. 2026b, Section 2.2 PyTorch’s fused bf16 attention], so the two effects cannot be separated.

The models were small, and they were trained without weight decay and at a learning rate that stayed near its peak [Xie et al. 2026b, Section 2 Where the Errors Come From]. Large models may behave differently.

Change one quantity only, and leave the rest of the step unchanged.

#### The first differing bit on many devices (research level)

On a thousand devices, two runs can begin to differ on any of them. NVIDIA has described its search procedure in Megatron Core, its library for parallel training. Both runs use the same data, software, and layout and should be bitwise identical.

Printed losses are too coarse, because two runs can print the same loss while the last bits of their gradients differ [NVIDIA 2026, deterministic pretraining, How to verify determinism]. Each run therefore stores a fingerprint of the exact loss and of a few other metrics at every step [NVIDIA 2026, deterministic pretraining, How to verify determinism]. Then the recording is narrowed, from the step to the module, the operator, and the kernel [NVIDIA 2026, deterministic pretraining, Localize divergence with granular tracing]. Each device writes its own file, without additional communication, which could mask a race condition [NVIDIA 2026, deterministic pretraining, Compare traces offline].

The first difference on each device is then interpreted as follows.

| First difference on a device     | Meaning                                                                                              | Next step                    |
|:---------------------------------|:-----------------------------------------------------------------------------------------------------|:-----------------------------|
| equal inputs, different outputs  | possible origin [NVIDIA 2026, deterministic pretraining, Compare traces offline]                     | investigate this operator    |
| different inputs and outputs     | the difference originated elsewhere [NVIDIA 2026, deterministic pretraining, Compare traces offline] | trace it back                |
| no origin on any recorded device | it was not recorded [NVIDIA 2026, deterministic pretraining, Compare traces offline]                 | record more steps or devices |

If many devices identify the same operator, this operator itself is probably nondeterministic [NVIDIA 2026, deterministic pretraining, Compare traces offline]. If only a few do, their placement in the network or their input is suspect [NVIDIA 2026, deterministic pretraining, Compare traces offline]. The method can miss custom kernels that are not called through PyTorch’s dispatcher [NVIDIA 2026, deterministic pretraining, Rule out false alarms]. The post proposes a procedure and does not report how many faults were found with it.

An operator with equal inputs and different outputs is the possible origin.

#### Bitwise agreement as a permanent test (research level)

A tolerance distinguishes a fault from rounding only if the fault is the larger of the two. If two programs can be made bitwise identical, no tolerance is required, and any difference is a fault. Thinking Machines operates its programs for training and for inference in this way for most models. Two of the faults that it reports demonstrate the benefit (Thinking Machines 2026, zero mismatch).

In the first, a few parameters had been stored in BF16 that should have been in 32 bits [Thinking Machines 2026, zero mismatch, Incorrect checkpoints]. The earlier test with a tolerance had not detected it [Thinking Machines 2026, zero mismatch, Incorrect checkpoints]. In the second, race conditions corrupted the stored keys and values, although such a race might occur only once in millions of tokens [Thinking Machines 2026, zero mismatch, Race conditions in the scheduler]. A test that runs continuously detects even such rare cases.

An error common to both programs remains invisible, so the comparisons of §3 are still required. The company sells the service in which it uses this test. Lecture 6.6 §6 describes how the agreement is achieved.

Where two programs can be made bitwise identical, test for bitwise agreement, because a tolerance can miss small faults.

## 8. Summary

**In short.** A falling loss does not prove that a program is correct. Test small components, and know what each test leaves open. Compare a split program with an unsplit one, use uneven inputs, and measure the tolerance. When a failure occurs, reproduce it, reduce it, and change one thing at a time. In a hang, compare the records of all devices. After a loss spike, repeat the step under one changed condition at a time.

**Before a long run**

1.  Compare one step with a reference, first in 32 bits and then with the production settings.
2.  Test the initial weights, the prepared data, and the replicas on all devices.
3.  Inject a fault for each test, and verify that it is detected.
4.  Test loading, training, saving, resuming, evaluation, and the end of the data once with the production system.
5.  Enable the records that a later search will require.

**After a failure**

1.  Preserve the logs, the records of all devices, and the most recent checkpoints before anything is restarted.
2.  Determine whether it is a crash, a hang, or a wrong number.
3.  List what has changed since the last working state.
4.  Reproduce the failure at the smallest possible scale, and change one thing at a time.
5.  Keep the small program as a permanent regression test.

## 9. Open questions

- **How many faults remain after the tests?** We found no text that measures how many faults a training program still contains when it has passed a given set of tests. Without this number, the benefit of a further test cannot be quantified.
- **How can silent faults in new code be detected automatically?** Tools can generate many configurations and run them. One such tool found 20 new faults, and 19 of them were crashes [CaMFuzz paper, Section 6.1 Bugs in Real-World Distributed Training Systems]. What is missing is a reference that is valid for every program.
- **How large may differences be in formats of very low precision?** The method of §3 assumes that small perturbations have small effects. Whether this holds with 8 or 4 bits has hardly been studied.

## 10. Check yourself

**Explain**

1.  A colleague says: “The loss decreased smoothly for 1,000 steps, so the new parallel code is correct.” What do you answer?
2.  Why would the comparison of one training step not have detected the fault of SmolLM3?

**Estimate**

3.  A model has a vocabulary of 32,000 tokens. Which loss do you expect before the first step? How do you interpret an initial loss of 7.0, and one of 25?
4.  A tensor holds the attention scores of $B$ sequences with 16 heads and 4,096 tokens each. At which $B$ does the number of elements exceed the range of a signed 32-bit integer? Which two sizes would you test?

**Diagnose**

5.  A job on 64 GPUs shows 100% utilisation, but the last step was completed 20 minutes ago. GPU 17 has just reported a timeout. What do you do next?
6.  The gradient of one group of weights is exactly 4 times too large when the model is split over 4 devices. The loss of the first step is correct. What is the likely cause?

**Decide**

7.  A new split passes the comparison of one step in 16 bits, with a difference of 3 times the rounding error. Do you accept it?
8.  The loss of a run spikes at step 50,000 and does not recover. Resumed from the checkpoint of step 49,900, it spikes again at the same step, on the same GPUs, on others, and also with other data. Resumed from step 48,000, it does not. How do you continue the run, and what remains unknown?

Answers

1.  The loss decreases because training fits the model to whatever it is given. It would also decrease with a wrong average, with badly initialised weights, or with wrong targets. Compare one step with the unsplit program, including the gradients (§1, §3).
2.  The test loads the same saved weights into both programs. The faulty initial weights are replaced, and the fault is gone before the comparison begins. The initialisation of the weights requires a test of its own (§3).
3.  ln 32,000 = 10.4. A loss of 7.0 is too low for an untrained model. The target may be leaking into the input, or the weights may not be newly initialised. A loss of 25 means that the model assigns high probability to wrong tokens, which indicates an initialisation that is too large (§3).
4.  One sequence has 16 × 4,096² = 268,435,456 elements, which is 2²⁸. Eight of them make 2³¹, one more than the largest signed integer, 2³¹ − 1. Test $B=7$ and $B=8$ (§4).
5.  Collect the records of all 64 GPUs before the job is restarted, and identify the first collective at which they differ. GPU 17 reported first because it had waited longest, so it is probably healthy. If all records agree, run the collective alone on the same GPUs. Check also that the job was not in a normal pause, for example while it saved a checkpoint (§6).
6.  The factor is the number of devices, so a value that was already complete was probably reduced again. Look for a repeated reduction in the backward pass. The forward pass appears to be correct, because the loss is (§2).
7.  Not yet. In 16 bits a small fault can be hidden at this magnitude. Repeat the test in 32 bits. There we suggest a threshold of 4, and in our small network the injected fault far exceeded it. An injected fault shows whether the test can fail at all (§3, §4).
8.  Continue from step 48,000, as K2-Horizon did, and keep the checkpoint of step 49,900 for the search. A defective GPU or a bad batch at step 50,000 itself is unlikely. The state had probably become unfavourable between the two steps. The reason is unknown. The number format, the program, and the learning rate are possible causes, and so are a defective GPU or a bad batch before step 49,900. The next check is the same step in 32 bits, and the spike may recur (§7).

## 11. Limits of the evidence

**In short.** The shares of faults are based on public reports and describe what users noticed. Most tools were evaluated by their own authors. Single cases show that a fault exists, but not how common it is.

Three limitations matter for the conclusions of this lecture.

- **Shares of faults.** The studies in §1 count reports. Silent faults are probably underrepresented in them, and jobs inside companies are missing altogether. The shares of the causes of hangs in §6 are those of one company.
- **Tools.** TTrace, Plumbline, FastCI, and the tools for formal verification were evaluated by their own authors, often on faults that they had selected. TTrace found all 11 faults of its own set, and 7 of 13 in a set compiled by others (Research part of §3).
- **Single cases.** The histories of SmolLM3 and of the job with 16 GPUs show how a search can proceed. Failures whose cause was never identified, like the spikes of K2-Horizon, are rarely described.

The general advice without a coloured underline is common engineering knowledge or our own summary. The order of checks in §7, the tables in §1 and §4, the threshold of 4 in §3, and the five requirements in §4 are ours.

Interpret the shares of faults as shares of reports, and the results of most tools as evaluations by their own authors.

Table of evidence, and where the sources disagree

This box lists each main result of the lecture with its source, and three points on which the sources disagree.

| Result                                                                    | Source                     | Kind of source                                                | Year          |
|:--------------------------------------------------------------------------|:---------------------------|:--------------------------------------------------------------|:--------------|
| Shares of crashes, hangs, and wrong numbers                               | CaMFuzz                    | count of faults and a tool, one server                        | 2026          |
| Other counts of faults                                                    | five studies named in §1   | counts of public reports                                      | 2025, 2026    |
| 61 problems, 32 of them silent                                            | Plumbline                  | report from a company’s own use                               | 2026          |
| Tolerance from a perturbed input                                          | TTrace                     | method evaluated by its authors, 8 GPUs                       | 2025          |
| Fault in the initial weights, drop in throughput, deleted system messages | Smol Training Playbook     | account by the team                                           | 2025          |
| Wrong averages, wrong vocabulary size, error of log 2                     | Megatron-LM issue 7452     | report produced with an AI system, partly confirmed by others | 2026          |
| 32-bit integer overflow in a large tensor                                 | PyTorch issue 207105       | open report by a user                                         | 2026          |
| Selection of tests by executed code                                       | FastCI                     | method evaluated by its authors on their own code             | 2026          |
| Test plans                                                                | documents of five projects | primary documents                                             | 2026          |
| Hang at the end of the data                                               | Kim et al.                 | report on one project                                         | 2026          |
| Causes of hangs                                                           | Meta engineers             | company post, method not described                            | no date given |
| Deadlock from overlapping groups                                          | Pan et al.                 | simulation                                                    | 2023          |
| Recurring spikes, and the rollback to an earlier checkpoint               | K2-Horizon                 | technical report                                              | 2026          |
| Spikes from repeated sequences of tokens                                  | OLMo 2                     | technical report with experiments                             | 2024          |
| Failure of FP8 in one layer                                               | Fishman et al.             | experiments                                                   | 2024          |
| Collapse through attention in 16 bits                                     | Xie et al.                 | experiments with small models                                 | 2026          |
| Other layouts of mixture-of-experts models                                | Xin                        | experiments with small models, one author                     | 2026          |
| Search for the first differing bit                                        | NVIDIA                     | company post on its procedure                                 | 2026          |

The sources disagree in three places. On small tests, the authors of TTrace could reproduce all their faults on a small model, whereas those of TrainVerify warn that small tests easily miss faults that appear only in full-scale training [TrainVerify paper (SOSP 2025), Section 2.3 The Need for Rigorous Parallelization]. Both are correct if one asks which quantity the fault depends on (§4). On hangs, Yu et al. found them only in training [Yu et al. 2025d, III-A RQ1: Symptoms Analysis], whereas Liu et al. count 30 during serving [Liu et al. 2025l, 4.2. Symptom Distribution, ‘4.2.3. Inference/Serving’]. And the causes of hangs identified by Meta lie mostly in the program, whereas the reports from production in Lecture 5.3 deal mainly with defective machines.

## Further reading

- *Plumbline* (2026): the most complete account of checks for training programs that we found, with a case for each kind of silent problem (Wen et al. 2026a).
- *TTrace* (2025): the measured tolerance, with a list of 14 faults (Jiang et al. 2025b).
- Hugging Face, *The Smol Training Playbook* (2025): the start of SmolLM3, with its drop in throughput and the fault in the initial weights (Hugging Face, Smol Training Playbook).
- PyTorch, *Flight Recorder: A New Lens for Understanding NCCL Watchdog Timeouts*: causes of hangs with examples in code (PyTorch blog, Flight Recorder).
- AI21, *One token to corrupt them all*: a complete search, including the attempts that failed (AI21, vLLM Mamba debugging post).
- Bekman, *The Art of Debugging*: methods and tools from practice (Bekman, The Art of Debugging).

## References

- AI21, vLLM Mamba debugging post. One token to corrupt them all: a vLLM debugging tale. https://www.ai21.com/blog/vllm-debugging-mamba-bug/
- Bekman, The Art of Debugging. stas00/the-art-of-debugging: SKILL.md. https://github.com/stas00/the-art-of-debugging/blob/master/SKILL.md
- CaMFuzz paper. CaMFuzz: Testing Distributed Training Frameworks via Abundant Configuration-Model Interactions. http://www.wingtecher.com/themes/WingTecherResearch/assets/papers/paper_from_27/CaMFuzz_eurosys_camera_ready.pdf
- Cui et al. 2025c. Flare: Anomaly Diagnostics for Divergent LLM Training in GPU Clusters of Thousand-Plus Scale. https://arxiv.org/abs/2502.05413
- DeepSpeed contributing guide. deepspeedai/DeepSpeed: CONTRIBUTING.md. https://github.com/deepspeedai/DeepSpeed/blob/master/CONTRIBUTING.md
- Fishman et al. 2024. Scaling FP8 training to trillion-token LLMs. https://arxiv.org/abs/2409.12517
- Gao et al. 2025 (LLM training systems, abstract). An Empirical Study of Issues in Large Language Model Training Systems. https://www.microsoft.com/en-us/research/publication/an-empirical-study-of-issues-in-large-language-model-training-systems/
- Gao et al. 2026b. An Empirical Study of Issues in GPU Kernel Libraries for LLM Systems. https://arxiv.org/abs/2611.09280
- Hugging Face, Smol Training Playbook. The Smol Training Playbook: The Secrets to Building World-Class LLMs. https://huggingfacetb-smol-training-playbook.hf.space/
- Jia et al. 2026. A Few GPUs, A Whole Lotta Scale: Faithful LLM Training Emulation with PrismLLM. https://arxiv.org/abs/2605.15617
- Jiang et al. 2025b. TTrace: Lightweight Error Checking and Diagnosis for Distributed Training. https://arxiv.org/abs/2506.09280
- Kim et al. 2026f. Operating Multi-Node Full Fine-Tuning on NVIDIA B300: A Field Report on Telemetry-Based Triage, Negative Results, and Operational Hardening. https://arxiv.org/abs/2608.05944
- Kwai Keye Team 2026. Kwai Keye-VL-2.0 Technical Report. https://arxiv.org/abs/2606.10651
- Liu et al. 2025l. A First Look at Bugs in LLM Inference Engines. https://arxiv.org/abs/2506.09713
- Liu et al. 2025m. Training Report of TeleChat3-MoE. https://arxiv.org/abs/2512.24157
- Ma et al. 2025c. A Comprehensive Study of Bugs in Modern Distributed Deep Learning Systems. https://arxiv.org/abs/2512.20345
- MaxText test review rules. AI-Hypercomputer/maxtext: .agents/review/testing.md. https://github.com/AI-Hypercomputer/maxtext/blob/main/.agents/review/testing.md
- Megatron-LM CI guide. nvidia/megatron-lm: skills/mcore-cicd/SKILL.md. https://github.com/nvidia/megatron-lm/blob/main/skills/mcore-cicd/SKILL.md
- Megatron-LM issue 5059. 🐛 CI failure: 72 functional tests fail golden-value compare on 26.04 (golden refresh required) (nvidia/megatron-lm #5059). https://github.com/nvidia/megatron-lm/issues/5059
- Megatron-LM issue 7452. Silent numerical-correctness bugs in Megatron Core parallelism composition (nvidia/megatron-lm #7452). https://github.com/nvidia/megatron-lm/issues/7452
- NVIDIA 2026, deterministic pretraining. Scale Bitwise-Deterministic Pretraining with NVIDIA Megatron Core. https://developer.nvidia.com/blog/scale-bitwise-deterministic-pretraining-with-nvidia-megatron-core/
- OLMo et al. 2024. 2 OLMo 2 Furious. https://arxiv.org/abs/2501.00656
- Pan et al. 2023. Comprehensive Deadlock Prevention for GPU Collective Communication. https://arxiv.org/abs/2303.06324
- PyTorch 2.16 LocalTensor tutorial. LocalTensor Tutorial: Single-Process SPMD Debugging. https://docs.pytorch.org/docs/2.16/notes/local_tensor_tutorial.html
- PyTorch 2.16 NCCL variables. PYTORCH NCCL Backend Environment Variables. https://docs.pytorch.org/docs/2.16/torch_nccl_environment_variables.html
- PyTorch blog, Flight Recorder. Flight Recorder: A New Lens for Understanding NCCL Watchdog Timeouts. https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/
- PyTorch DebugMode recipe. DebugMode: Recording Dispatched Operations and Numerical Debugging. https://docs.pytorch.org/tutorials/recipes/debug_mode_tutorial.html
- PyTorch flight recorder tutorial. Flight Recorder for Debugging Stuck Jobs. https://docs.pytorch.org/tutorials/unstable/flight_recorder_tutorial.html
- PyTorch Inductor debugging tutorial. Inductor CPU backend debugging and profiling. https://docs.pytorch.org/tutorials/intermediate/inductor_debug_cpu.html
- PyTorch issue 137969. Flight recorder cannot mark the state of the batch P2P OP entry as completed. (pytorch/pytorch #137969). https://github.com/pytorch/pytorch/issues/137969
- PyTorch issue 207105. SDPBackend.MATH + nested tensor to_padded_tensor crashes with INT32 offset overflow in padding kernel when B*H*L*L > INT_MAX (pytorch/pytorch #207105). https://github.com/pytorch/pytorch/issues/207105
- PyTorch tensor-parallel test. pytorch/pytorch: test/distributed/tensor/parallel/test_tp_examples.py. https://github.com/pytorch/pytorch/blob/main/test/distributed/tensor/parallel/test_tp_examples.py
- Qiao et al. 2026 (FastCI). FastCI: Efficient GPU-Intensive CI for LLM Training Frameworks. https://arxiv.org/abs/2610.01967
- Rhyner et al. 2026. CertiSum: Bitwise-Identical MXFP4 Training Across Platforms and Parallelism Layouts. https://arxiv.org/abs/2611.21584
- SGLang CI guide. sgl-project/sglang: .agents/skills/ci-workflow-guide/SKILL.md. https://github.com/sgl-project/sglang/blob/main/.agents/skills/ci-workflow-guide/SKILL.md
- SPMD types in TorchTitan. SPMD types in TorchTitan. https://docs.pytorch.org/devlogs/distributed/2026-08-26-spmd-types-in-torchtitan/
- Team et al. 2026g. K2-Horizon: A Frontier Fleet of Open Source Language Models. https://arxiv.org/abs/2611.21003
- Thinking Machines 2026, zero mismatch. Zero Train-Inference Mismatch on Tinker. https://thinkingmachines.ai/news/zero-train-inference-mismatch/
- torchtitan debugging guide. pytorch/torchtitan: docs/debugging.md. https://github.com/pytorch/torchtitan/blob/main/docs/debugging.md
- torchtitan test README. pytorch/torchtitan: tests/README.md. https://github.com/pytorch/torchtitan/blob/main/tests/README.md
- TrainVerify paper (SOSP 2025). TrainVerify: Equivalence-Based Verification for Distributed LLM Training. https://orderlab.io/paper/trainverify-sosp25.pdf
- Wen et al. 2026a. Plumbline: When the Loss Lies, Validating LLM Training Correctly. https://arxiv.org/abs/2611.13393
- Wortsman et al. 2023. Small-scale proxies for large-scale Transformer training instabilities. https://arxiv.org/abs/2309.14322
- Xie et al. 2026b. One QK Channel, Many Sources: Tracing Low-Precision Attention Collapse. https://arxiv.org/abs/2608.02091
- Xin 2026b. MoE Pretraining:Parallelism Layout Changes the Model, Not Quality. https://arxiv.org/abs/2611.15271
- Yu et al. 2025d. Towards Understanding Bugs in Distributed Training and Inference Frameworks for Large Language Models. https://arxiv.org/abs/2506.10426
- Zhan et al. 2026b. Verify Implementation Equivalence of Large Models. https://arxiv.org/abs/2603.21851
- Zheng et al. 2026 (SDCs in the Wild). SDCs in the Wild: Characterizing and Diagnosing SDC-defective GPUs in Production LLM Training (Operational Systems). https://www.usenix.org/system/files/osdi26-zheng.pdf
- Zulkifli et al. 2025. Verifying Computational Graphs in Production-Grade Distributed Machine Learning Frameworks. https://arxiv.org/abs/2509.10694
