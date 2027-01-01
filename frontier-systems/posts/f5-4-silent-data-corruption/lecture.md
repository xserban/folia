# Silent data corruption

Source: https://xserban.github.io/folia/frontier-systems/posts/f5-4-silent-data-corruption/ · Version 0.20 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how a chip can calculate wrongly without any message, how such an error spreads through training, and how it is found. The lecture builds on 1.4 §6 (correct and reproducible results), 5.1 (failure rates), and 5.3 (recovery after a failure).*

## Introduction

Most faults of a training job announce themselves. A process ends with a message, a server no longer answers, or a memory reports an error that it cannot correct. Lectures 5.1 to 5.3 dealt with such failures. This lecture treats the remaining case, in which the hardware calculates a wrong number, reports nothing, and the training continues. It is called *silent data corruption*, or a *silent error* for short.

Such errors are rare. However, a synchronous job combines the results of all its GPUs in every step, so a single wrong number can enter every copy of the model. It can then be saved with the checkpoints, and a restart loads it again.

Three questions follow. How can a chip calculate wrongly without noticing it? How can the error be found, if nothing reports it? And how much time may be spent on looking for it? The third question arises because every check delays a job that is correct in almost all of its steps.

**Running example.** As in the other lectures of Part 5, the example is the training of Llama 3 405B on 16,384 H100 GPUs. The published record covers 54 days, in which 419 unexpected interruptions [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…] occurred, and 6 of them were attributed to silent data corruption [Grattafiori et al. 2024, Table 5]. A step takes about 6.2 s, which is calculated and not reported (see Lecture 1.4 §2). As in 1.4, we assume a checkpoint every 15 minutes and a restart of 5 minutes, which is optimistic (see Lecture 5.3 §1).

**Outline.** §1 to §3 use small numbers: how an arithmetic unit fails unnoticed, how one wrong value spreads through a training step, and how a checksum finds it. §4 asks how often such errors occur in large systems. §5 describes checks that repeat a calculation, §6 the search for the faulty GPU, and §7 tests between jobs. §8 covers the time after an alarm and calculates what a check may cost. Most of the evidence on GPUs comes from one company, as §12 discusses.

**To remember.** A silent error is a wrong result that nothing reports. It can enter the model and its checkpoints, so it has to be looked for.

## Background: outcomes of an error, and what is counted

**In short.** An error in the hardware can end the program, be detected and reported, or remain unnoticed. Only the third outcome is silent data corruption. Reports count three different things under this name: defective devices, cases in which a job was affected, and single wrong results. These numbers cannot be compared directly.

Lecture 5.1 distinguished a fault, which is a defect, from an error, which is the wrong state caused by it. The two terms below add what happens after the error, and what a report counts.

### Three outcomes of an error

A study of defective GPUs at ByteDance, called *the ByteDance study* here, distinguishes three outcomes: a crash, a detected unrecoverable error, and silent data corruption [Zheng et al. 2026 (SDCs in the Wild), Section 2.1 Silent Data Corruption]. In a crash the program ends, for example because it accesses an invalid address. A detected unrecoverable error is noticed by a check and stops the program with a report, as with two wrong bits in a memory word (see Lecture 5.1 §4). In both cases the developer learns at once that something is wrong.

In silent data corruption, the hardware produces a wrong result and no alarm is raised in hardware or software [Lei et al. 2026 (AEGIS), Section 1 Introduction]. The program continues with this result. It may still crash later, if the wrong number is used as a size or an address. The error nevertheless counts as silent, because nothing reported it where it occurred.

Software can also deliver wrong results without a message. Such faults are the subject of Lecture 1.5. Here the program is correct, and the chip does not carry it out correctly.

**To remember.** Silent data corruption is an error of the hardware that is not reported where it occurs. A later crash can be its consequence.

### Three quantities that are counted

One defective GPU may calculate correctly for days, then return a single wrong number, and later another one. A report can count this in three ways.

- **Defective devices.** The GPU counts once, however often it fails. Divided by the number of all devices, this gives a share, such as one in 1,000.
- **Cases.** Each occasion counts on which a job was affected and somebody noticed it. Divided by the GPU-hours, this gives a rate as in 5.1. The number depends on the detector, because a case that nobody notices is not counted.
- **Wrong executions.** The same calculation is repeated on the defective GPU, and the wrong results are counted. This gives the share of executions that fail, which we call the *error frequency* of the defect.

A cluster may contain many defective devices and have few cases, if the defects rarely take effect.

**To remember.** Ask of every number whether it counts devices, cases, or wrong executions. Only cases per GPU-hour tell how often a job has to expect one.

## 1. How a chip calculates wrongly without a message

**In short.** Memory and connections store additional bits with which an error can be recognised. Arithmetic units mostly have no such protection, so a wrong sum is passed on like a correct one. A defect can be so slight that it affects only certain inputs, at certain temperatures or voltages. For this reason a defective GPU works correctly most of the time.

The results of a processor are correct only if its signals arrive in time. The following example shows how a small delay leads to a wrong sum.

### A sum that arrives too late

An arithmetic unit adds two numbers in binary form, position by position from the right, as in addition on paper. If both bits in a position are 1, a carry passes to the next position on the left. A clock determines when the result is read. All carries must have arrived by then.

Take an adder for numbers of four bits, and assume that one of its connections has become slightly slower through ageing. A carry that has to run through all four positions now arrives too late, and the leftmost bit of the result is read as 0 instead of 1. Shorter carries still arrive in time.

| Sum    | In binary   | Path of the longest carry | Correct result | Result of the slow adder |
|:-------|:------------|:--------------------------|---------------:|-------------------------:|
| 9 + 6  | 1001 + 0110 | no carry                  |             15 |                       15 |
| 11 + 6 | 1011 + 0110 | three positions           |             17 |                       17 |
| 11 + 5 | 1011 + 0101 | four positions            |             16 |                    **0** |

The first two sums are correct, and nothing distinguishes the third from them. The adder has no second result to compare it with. Only 8 of the 256 possible pairs of numbers need the longest path. A test that does not contain one of these pairs finds no fault.

> **Calculation.** Pairs of numbers that need the longest path: All pairs of two four-bit numbers: 16 × 16 = 256; A carry starts in the rightmost position if both bits there are 1: one pair in 4; It passes a position if the two bits there differ: one in 2, for each of three positions; 1/4 × 1/2 × 1/2 × 1/2 = 1/32, or 8 of the 256 pairs

The example is ours and strongly simplified, but the mechanism is realistic. If the voltage falls or the chip becomes hotter, signals become slower, and the same pair can be correct at one moment and wrong at the next.

**To remember.** A slight defect can make a chip wrong for a few inputs only, and only under some conditions. The result has the usual form and arrives at the usual time.

### Protected and unprotected parts

Stored and transmitted data can be protected with little effort. A memory adds a few bits to each word, from which it can later recognise a change (ECC, see Lecture 5.1 §4). A connection does the same for each packet. Both work because the data should come out exactly as they went in.

An arithmetic unit has no such reference, since its output is new. Meta, which studied defective processors, describes silent errors as defects in a part of the circuit that has no logic to detect the incorrect operation [Dixit et al. 2022, Abstract]. The developers of AEGIS, ByteDance’s system for detecting silent errors, give the same explanation for GPUs. In their training jobs they found errors of computation and memory but none caused by communication [Lei et al. 2026 (AEGIS), Section 8 Discussions and Experiences]. They suspect that the reason is the several layers of protection on the connections, whereas the arithmetic paths have fewer built-in checks [Lei et al. 2026 (AEGIS), Section 8 Discussions and Experiences].

**To remember.** Memory and connections can check whether data have changed. An arithmetic unit produces new data and mostly has nothing to check them against.

### Properties of the defects found in practice

**They remain.** A wrong result can be a single event on a healthy chip, for example through cosmic radiation. The cases found in production are mostly of another kind. For all cases that AEGIS found, the error could be reproduced on the same GPU [Lei et al. 2026 (AEGIS), Section 8 Discussions and Experiences]. A restart of the GPU does not repair such a defect. One GPU passed all tests after a reboot, and the error returned a month later [Lei et al. 2026 (AEGIS), Section 8 Discussions and Experiences].

**They occur irregularly.** Between two errors of the same GPU lay between seconds and days [Lei et al. 2026 (AEGIS), Section 8 Discussions and Experiences]. On one GPU, the developers of AEGIS repeated a small training run 50 times, and only one run gave a different loss [Lei et al. 2026 (AEGIS), Section 3.1 Observations on SDC Incidents].

**They depend on the numbers.** Meta illustrates this with a processor that calculates 3 times 5 correctly as 15 but evaluates 3 times 4 to 10 [Dixit et al. 2022, 4. Why is this a hard problem ?]. On faulty processors, a change of voltage, frequency, or current could make errors more frequent [Dixit et al. 2022, 4. Why is this a hard problem ?].

**They can develop late.** In the ByteDance study, vendors attributed the defects to resistances that change under repeated intensive use [Zheng et al. 2026 (SDCs in the Wild), Section 3 Characterizing SDC-defective GPUs]. This corresponds to the slower connection of our adder. A chip may also leave the factory with a defect that the tests there did not find.

**To remember.** All cases that AEGIS found in production came from permanent defects that took effect irregularly. A GPU that has calculated wrongly once has to be expected to do so again.

#### Which units fail (research level)

Which part of a GPU should a test exercise most? The published cases give no uniform answer.

The ByteDance study recorded the operation in which each defective GPU was first noticed. General matrix products accounted for 17.3% [Zheng et al. 2026 (SDCs in the Wild), Section 3 Characterizing SDC-defective GPUs] and the attention kernel FlashAttention for 13.0% [Zheng et al. 2026 (SDCs in the Wild), Section 3 Characterizing SDC-defective GPUs]. An operation for mixtures of experts had the same share as the matrix products [Zheng et al. 2026 (SDCs in the Wild), Section 3 Characterizing SDC-defective GPUs], and the remainder was distributed over six others. For matrix products, the general cores that calculate with 32 and 64 bits failed more often [Zheng et al. 2026 (SDCs in the Wild), Section 3 Characterizing SDC-defective GPUs] than the matrix units. The authors suspect that these units are larger and more complex [Zheng et al. 2026 (SDCs in the Wild), Section 3 Characterizing SDC-defective GPUs]. This comparison rests on four GPUs. On two of them the matrix units failed as well, but only in formats other than BF16 and FP16 [Zheng et al. 2026 (SDCs in the Wild), Section 3 Characterizing SDC-defective GPUs].

One case of AEGIS shows the opposite. There the error was confined to a matrix unit and appeared only with its multiply-and-add instruction [Lei et al. 2026 (AEGIS), Section 7.6 Case Studies].

The protection of memory is not perfect either. In another case of AEGIS a single bit in the memory of the GPU was wrong, and the error correction did not react [Lei et al. 2026 (AEGIS), Section 7.6 Case Studies]. The ByteDance study, by contrast, states that memory was not the source of its cases [Zheng et al. 2026 (SDCs in the Wild), Section 1 Introduction].

The ByteDance study also compared the errors with the measured values of the GPUs. The counts of memory errors showed no relation to them, and clock frequencies and thermal limits showed nothing unusual [Zheng et al. 2026 (SDCs in the Wild), Section 3 Characterizing SDC-defective GPUs]. In this study, the health signals of 5.1 therefore gave no warning.

**To remember.** A test of one kind of unit says little about another. In the one study that compared them, the usual error counters showed no relation to silent errors.

## 2. One wrong value in a training step

**In short.** In data parallelism the gradients of all GPUs are added, and every GPU applies the same sum. One wrong gradient therefore changes the weights on all GPUs in the same way, and a comparison of the copies afterwards shows nothing. What becomes visible depends on the size of the error. A very large value causes a sudden increase of the loss, a wrong size or address causes a crash, and a small error remains hidden.

Whether a single wrong number among trillions is harmless depends on what the next operations do with it.

### Four GPUs and one weight

Suppose that four GPUs train the same model on different data, and consider a single weight with the value 0.50. Each GPU calculates a gradient for it. The gradients are added over the network and divided by four, and every GPU then subtracts 0.1 times this mean from its copy of the weight.

|                | GPU 1 | GPU 2 |   GPU 3 | GPU 4 | Mean | New weight, on all four |
|:---------------|------:|------:|--------:|------:|-----:|------------------------:|
| No error       |   0.2 |   0.1 |     0.3 |   0.2 |  0.2 |                    0.48 |
| GPU 3 is wrong |   0.2 |   0.1 | **8.3** |   0.2 |  2.2 |                    0.28 |

In the first row the weight decreases a little, to 0.48. In the second, GPU 3 returns 8.3 instead of 0.3. The mean is now 2.2 and the new weight 0.28.

> **Calculation.** The update without an error: Sum: 0.2 + 0.1 + 0.3 + 0.2 = 0.8; Mean: 0.8 ÷ 4 = 0.2; New weight: 0.5 − 0.1 × 0.2 = 0.48

> **Calculation.** The update with one wrong gradient: Sum: 0.2 + 0.1 + 8.3 + 0.2 = 8.8; Mean: 8.8 ÷ 4 = 2.2; New weight: 0.5 − 0.1 × 2.2 = 0.28

Three things have happened. First, the error has left its origin: GPUs 1, 2, and 4 calculated correctly and hold the wrong weight too. Second, the trace of the origin has disappeared, because the mean does not reveal which contribution was wrong. Third, all copies agree. A comparison of the weights between the GPUs, which would find many other faults, reports that everything is in order.

Figure 1 shows the step for errors of different size, together with two places at which one can compare.

**Figure 1.** One training step on four GPUs for a single weight. GPU 3 returns a wrong gradient, and all four weights change by the same wrong amount. Comparing the weights finds nothing. A repetition of each GPU’s calculation, before the sum, finds the error and its origin. *Try:* select the small error. The new weight is the same to four decimals, and only the comparison before the sum still shows it. Then select infinity. *Simplified:* invented numbers, one weight, a simple update rule instead of the optimisers used in practice, and a repetition that is itself correct.

In the next step, the wrong weight takes part in the calculation of every example. The outputs change, and with them all gradients and all other weights. The optimiser also keeps running averages of earlier gradients, in which the wrong value remains for many steps.

The position of the comparison is therefore decisive. An error can be assigned to a GPU only before its result is combined with those of the others.

**To remember.** After the sum, all copies of the model contain the same error, and its origin can no longer be seen. Check a result before it is combined with others.

### What becomes visible

The size and the place of the wrong value determine what an engineer sees.

**A sudden increase of the loss.** A number in a computer consists of a sign, an exponent, and digits. An error in the leading digits of the exponent changes the size by many orders of magnitude. In one AEGIS case the correct result was about −10²¹, and the GPU returned a value near zero, a large one with the wrong sign, or infinity [Lei et al. 2026 (AEGIS), Section 3.1 Observations on SDC Incidents]. Infinity turns later results into values that are not numbers (NaN), and training stops making sense at once (see Lecture 1.5 §7). A large finite value causes a loss spike.

**A crash elsewhere.** Some numbers are sizes and addresses. In a mixture-of-experts model, each GPU counts how many tokens go to each expert, and reserves memory accordingly. In one production job of the ByteDance study, this count was silently wrong [Zheng et al. 2026 (SDCs in the Wild), Section 2.2 SDC-Induced Failures in LLMTraining], and the program ended some lines later with a message about tensors of different shape. The code at the place of the crash was correct [Zheng et al. 2026 (SDCs in the Wild), Section 2.2 SDC-Induced Failures in LLMTraining]. Anyone who trusts the message looks for a fault in the program.

**Nothing.** An error in the last digits disappears among the rounding of other operations. In AEGIS’s production jobs, only 3 of 18 cases became visible as a failure of the training [Lei et al. 2026 (AEGIS), Section 7.2 AEGIS in Production]. The other 15 were found only because the calculations were checked. Whether they would have become visible later is unknown, since faulty GPUs were removed when they were found [Lei et al. 2026 (AEGIS), Section 7.2 AEGIS in Production].

**To remember.** Large errors show as loss spikes, wrong sizes as crashes in correct code, and most cases in the one published count had shown nothing when a check found them.

### Hardware or software?

Hardware faults are rare, so software is suspected first, and a defective GPU is often considered only after all other explanations have failed [Zheng et al. 2026 (SDCs in the Wild), Section 2.2 SDC-Induced Failures in LLMTraining].

A repetition helps to separate the two. ByteDance started ten runs on the same cluster from the same checkpoint [Zheng et al. 2026 (SDCs in the Wild), Section 2.2 SDC-Induced Failures in LLMTraining]. Several had loss spikes and two consecutive ones had none [Zheng et al. 2026 (SDCs in the Wild), Section 2.2 SDC-Induced Failures in LLMTraining], and the later spikes occurred at other steps than the first ones. In a deterministic run, a fault in the program would return at the same step each time. The irregularity pointed to the hardware, and a defective GPU was confirmed.

This conclusion has two conditions. The runs must be deterministic, so that a healthy repetition gives the same bits (see Lecture 1.4 §6). The study does not state whether its ten runs were. In addition, a defect that takes effect at every execution returns at the same step as well, as long as the same GPU does the same work. The repetition should therefore also be made on other GPUs (see Lecture 1.5 §7 for the complete order of checks).

**To remember.** A failure that returns at the same step on other GPUs points to the program or the data. One that comes and goes in a deterministic run points to a defective device.

Does an unnoticed error damage the model?

If most errors leave no trace in the loss, one may ask whether they matter. The available answer comes from small models.

In the study LLM-PRISM, permanent faults from a simulation of the hardware were inserted into 7,664 training runs [Tyagi et al. 2026, Abstract] of two small versions of GPT-2. In 57 to 76% of the runs, the final perplexity did not differ from a run without faults [Tyagi et al. 2026, RQ2: How resilient is LLM training to permanent faults?, ‘1) Model training dynamics unde…]. Perplexity is another measure of the loss. Faults that took effect in at most 1% of the steps made no statistically recognisable difference to it [Tyagi et al. 2026, RQ2: How resilient is LLM training to permanent faults?, ‘2) Impact on PPL’]. In another group of runs, small errors added up to a slow deviation without loss spikes [Tyagi et al. 2026, RQ1: How do permanent faults propagate through training, and what makes them different fr…]. Some models with almost normal perplexity were measurably less accurate in two evaluations [Tyagi et al. 2026, RQ2: How resilient is LLM training to permanent faults?, ‘3) Downstream performance’].

For a large model, and for errors as rare as those in production, we found no measurement. A single small error probably has no lasting effect. A device that adds small errors for weeks is a different case, and the results above are a reason not to rely on the loss alone.

**To remember.** In small models, most inserted faults did not change the final loss, but some models with an almost normal loss performed worse. For large models the effect has not been measured.

## 3. A checksum that finds the wrong value

**In short.** The row sums of a matrix product can be calculated in two ways, from the result and, with far less work, directly from the inputs. If they differ, the product is wrong. In low precision, rounding alone causes differences that can exceed a real error. The sums are therefore formed before the results are rounded. Such a check needs little arithmetic, but it also reads data from memory, and this takes time.

The error of §2 would have been found by calculating the gradient a second time. That is expensive. For matrix products, which make up most of the arithmetic of training, a much cheaper check exists. It is called algorithm-based fault tolerance.

### A product of two small matrices

A GPU has to multiply two matrices A and B.

|            |   A |     |     |   B |     |     | Correct result |     |     | Result of the GPU |        |
|:-----------|----:|----:|:----|----:|----:|:----|---------------:|----:|:----|------------------:|-------:|
| First row  |   1 |   2 |     |   2 |   0 |     |              4 |   6 |     |                 4 |      6 |
| Second row |   3 |   4 |     |   1 |   3 |     |             10 |  12 |     |                10 | **28** |

In the last entry one bit is wrong, so that 12 (01100 in binary) has become 28 (11100). The check proceeds in three steps.

1.  **Sum the rows of B.** This gives 2 and 4.
2.  **Multiply A by these two sums.** This gives 10 and 22. If the product is correct, these numbers are the row sums of the result. [Calculation: Row sums from the inputs: Row sums of B: 2 + 0 = 2 and 1 + 3 = 4; First row of A: 1 × 2 + 2 × 4 = 10; Second row of A: 3 × 2 + 4 × 4 = 22]
3.  **Sum the rows of the result, and compare.** The first row gives 4 + 6 = 10, as expected. The second gives 10 + 28 = 38 instead of 22.

The second row therefore contains an error, and its size is 38 − 22 = 16.

Why must the two sums agree? Each entry of a row is a sum of products of A with one column of B. Adding the entries of the row is the same as adding the columns of B first and multiplying afterwards. In a formula, (A B) 1 = A (B 1), where 1 stands for a column of ones.

The same can be done for the columns. The second column should have the sum 18 and has 34, again 16 too much. If only one entry is wrong, it is the one in the second row and the second column, and 28 − 16 = 12 even gives the correct value.

> **Calculation.** Column sums: Column sums of A: 1 + 3 = 4 and 2 + 4 = 6; First column: 4 × 2 + 6 × 1 = 14, and the result has 4 + 10 = 14; Second column: 4 × 0 + 6 × 3 = 18, but the result has 6 + 28 = 34; Difference: 34 − 18 = 16

**To remember.** Two ways to the same sum must agree. Row sums show that a product is wrong and in which row. Together with column sums they give the position of a single wrong entry.

### Why a check costs time

**Additional arithmetic.** For two matrices with n rows and columns, the check needs about 2 ÷ n of the operations of the product. For n = 8,192, a typical order of magnitude in a large model, this is 0.024%. The larger the product, the cheaper its check.

> **Calculation.** Operations of the product and of the check: Product of two n × n matrices: about 2 × n × n × n operations; Check: about 4 × n × n operations; Ratio: 2 ÷ n; n = 100: about 2%; n = 8,192: 0.024%; For 2 × 2 matrices exactly: 10 operations for the check, 12 for the product

**Reading from memory.** The arithmetic is not the largest part of the cost. If the check runs as a separate program after the product, it reads all three matrices again. On an H100, with every rate at its peak value, the reading takes about 11% of the time of the product, although the arithmetic is negligible. A chip can calculate much faster than its memory delivers data (see Lecture 1.1). The check is therefore best placed inside the program for the product, where the numbers are already on the chip.

> **Calculation.** Reading the matrices again, on an H100 at its peak rates: Product: 2 × 8,192³ operations ÷ 989 TFLOP/s = 1.1 ms; Three matrices: 3 × 8,192² × 2 bytes = 403 MB; 403 MB ÷ 3.35 TB/s = 0.12 ms; 0.12 ÷ 1.1 = 11%

**Keeping evidence.** A difference is only a suspicion as long as it may be caused by rounding. The system has to store the inputs of the suspicious calculation and repeat it later.

According to the developers of AEGIS, its checksums together with the comparison of §5 slowed the training by less than 1.61% on average with row sums and 2.35% with row and column sums [Lei et al. 2026 (AEGIS), Section 7.4 Overhead], measured in jobs with up to 1,024 GPUs [Lei et al. 2026 (AEGIS), Section 7.4 Overhead]. In production they check only a sample of the products, and choose it such that the total overhead stays at 0.86% [Lei et al. 2026 (AEGIS), Section 7.4 Overhead].

**To remember.** A checksum adds almost no arithmetic to a large product. Its cost lies in reading data and in storing evidence, so it belongs inside the program that calculates the product.

### Rounding can hide the error

With whole numbers the two sums agree exactly. Training uses numbers with few digits, and each rounding changes the sum a little.

Suppose that a row of the result consists of 4.136, 2.872, and 1.449, with the sum 8.457, and that the GPU delivers its results with one decimal only. It then returns 4.1, 2.9, and 1.4, which add up to 8.4. The check reports a difference of 0.057 although nothing is wrong. Now let a fault change the second number from 2.872 to 2.892. After rounding it is still 2.9, the sum is still 8.4, and the fault is invisible. Had the sum been formed before the rounding, it would be 8.477 instead of 8.457. The difference of 0.020 would show the error.

> **Calculation.** Three outputs, exact and rounded to one decimal: Exact: 4.136 + 2.872 + 1.449 = 8.457; Rounded: 4.1 + 2.9 + 1.4 = 8.4; Difference without any fault: 0.057

A GPU offers this possibility. Its matrix units take inputs in the short format BF16, but they add the products with higher precision [Lei et al. 2026 (AEGIS), Section 1 Introduction], in 32 bits (see Lecture 3.4 §2). Only the final result is rounded to BF16. AEGIS forms its checksum in 32 bits, before this rounding [Lei et al. 2026 (AEGIS), Section 5.1.1 Mixed-precision-aware Algorithmic Detection]. Figure 2 shows the difference for a product that your browser calculates.

**Figure 2.** Differences between the two row sums for each of the 128 rows of a matrix product, relative to the size of a typical entry, on a logarithmic scale. One entry in row 8 contains an error of 1% of a typical entry. If the sums are formed from the rounded results (top), its row does not stand out. If they are formed before the rounding (bottom), it stands out clearly. Rows at the lower edge agree almost exactly. *Try:* increase the error until it becomes visible in the upper panel as well. This happens at about 5.6% of a typical entry, about 3,000 times the size that suffices below. *Simplified:* random matrices, calculated in your browser with the rounding of BF16 and of 32 bits. The order of the additions differs from that of a GPU.

In the experiments of AEGIS the gap was of a similar kind. Checksums from the rounded results needed errors about 10,000 times as large [Lei et al. 2026 (AEGIS), Section 7.5 Ablation Study] for a comparable rate of detection. In production, they did not locate a single case, and all confirmed detections by checksums used the sums in 32 bits [Lei et al. 2026 (AEGIS), Section 8 Discussions and Experiences].

Some rounding remains even in 32 bits. The check therefore needs a tolerance (see Lecture 1.5 §3). A tolerance that is too small causes false alarms, and one that is too large hides errors.

**To remember.** A checksum can only find errors that are larger than the rounding in its sums. Form the sums before the result is rounded.

### What a checksum does not cover

A checksum protects only the calculation to which it belongs. It does not notice an input that was already wrong, since both sums then use the same wrong number. Two errors in one row can cancel each other. Operations on single numbers, such as an activation function, have no such sum. The one additional defective GPU that AEGIS missed during its production use, and that was found by other means, had an error outside the main part of the network, where no check was installed [Lei et al. 2026 (AEGIS), Section 8 Discussions and Experiences]. The developers add that they cannot rule out further undetected errors [Lei et al. 2026 (AEGIS), Section 8 Discussions and Experiences].

**To remember.** A checksum covers one kind of operation. State which part of the calculation your checks do not see.

Choosing the tolerance, and a check for attention

The size of the rounding depends on the size of the numbers, which differs between layers and changes during training. A fixed tolerance is therefore hardly possible.

**A tolerance that adapts.** AEGIS derives it from earlier differences of the same operation. The numbers change only slowly during training [Lei et al. 2026 (AEGIS), Section 5.1.3 Sensing Control], so the recent past is a good reference. A difference above the tolerance raises no alarm yet. The system stores the affected row, doubles the tolerance for a time [Lei et al. 2026 (AEGIS), Section 5.1.3 Sensing Control], and repeats the calculation later, exactly. Only this repetition decides. It is moved into periods in which the GPU waits anyway [Lei et al. 2026 (AEGIS), Section 1 Introduction], and a short time at the end of each step is reserved for the rest [Lei et al. 2026 (AEGIS), Section 5.3.1 Lazy Verification and Scheduling].

**A sum in attention.** Fast attention kernels never write their intermediate matrices to memory, so no checksum can be formed from them. One property can still be used. The attention weights of each token come from a softmax and add up to 1 [Lei et al. 2026 (AEGIS), Section 5.1.1 Mixed-precision-aware Algorithmic Detection]. In the backward pass it follows that the column sums of the gradient that enters must equal those of the gradient of the values [Lei et al. 2026 (AEGIS), Section 5.1.1 Mixed-precision-aware Algorithmic Detection]. Two inexpensive sums thus check a complicated operation (Lei et al. 2026 (AEGIS)). The relation does not hold with dropout on the attention weights, and it does not cover the gradients of the queries and keys (our reading).

**To remember.** Let the tolerance follow the recent differences, treat an excess as a suspicion, and decide by an exact repetition.

## 4. How often silent errors occur

**In short.** Meta and Google found about one defective chip in 1,000, Meta among processors and Google on eleven platforms, most of which it does not describe. For GPUs in training, the only rate we found that comes from checks inside the calculation is that of ByteDance, 18 cases in 35 million GPU-hours. If this rate applied to the run of Llama 3, about 11 cases would be expected in 54 days. The range of about 6 to 16 covers only the uncertainty of the count, and not the difference between two clusters. The published numbers count different things and must not be combined.

The value of every later check depends on how often errors occur, and only a few companies have published counts.

### What the companies counted

| Who                       | What was counted, and how it was noticed                                                                                                                                     | Devices and time                                                                                                                                                                                    | Result                                                                                                               |
|:--------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------|
| Meta, 2021 and 2022       | defective processors (CPUs), found by test programs                                                                                                                          | hundreds of thousands of servers [Dixit et al. 2021, Abstract], more than 18 months [Dixit et al. 2021, Abstract] (2021), about 3 years [Dixit et al. 2022, 4. Why is this a hard problem ?] (2022) | about 1 in 1,000 [Dixit et al. 2022, 4. Why is this a hard problem ?] (2022)                                         |
| Google, 2025              | defective chips on eleven platforms [Mitra et al. 2025, Observation 2: Test escapes resulting in SDC-causing chips are estimated to be around 1,0…], confirmed by long tests | number not stated, older platforms for longer [Mitra et al. 2025, Observation 2: Test escapes resulting in SDC-causing chips are estimated to be around 1,0…]                                       | 0.3 to 1.9 in 1,000                                                                                                  |
| ByteDance (AEGIS), 2026   | cases in training, found by checks inside the calculation, including outlier warnings [Lei et al. 2026 (AEGIS), Section 7.2 AEGIS in Production]                             | jobs of around 10,000 GPUs [Lei et al. 2026 (AEGIS), Section 1 Introduction], 35 million GPU-hours                                                                                                  | 18 cases on 13 GPUs [Lei et al. 2026 (AEGIS), Section 7.2 AEGIS in Production]                                       |
| Meta (Llama 3), 2024      | interruptions attributed to silent errors, detection not described                                                                                                           | 16,384 GPUs, 54 days                                                                                                                                                                                | 6 of 419 [Grattafiori et al. 2024, Table 5]                                                                          |
| Meta, 2026                | interruptions by NaN and other wrong numbers, or by silent errors found in evaluations of the model [Salpekar et al. 2026, Section 2.2 Hardware Reliability]                 | about 32,000 GPUs, time not stated                                                                                                                                                                  | 37 of 678 [Salpekar et al. 2026, Table 1], on seven servers [Salpekar et al. 2026, Section 2.2 Hardware Reliability] |
| Google (Gemini 2.5), 2025 | steps repeated because of conspicuous values, and confirmed ones                                                                                                             | TPUs, number and time not stated                                                                                                                                                                    | 0.25% of steps, 6% of them confirmed [Comanici et al. 2025, Section 2.3 Training Infrastructure]                     |

Sources: (Dixit et al. 2021), (Dixit et al. 2022), (Mitra et al. 2025), (Lei et al. 2026 (AEGIS)), (Grattafiori et al. 2024), (Salpekar et al. 2026), (Comanici et al. 2025).

**The first two rows count devices.** Google’s shares range from 318 [Mitra et al. 2025, Observation 2: Test escapes resulting in SDC-causing chips are estimated to be around 1,0…] to 1,857 in a million [Mitra et al. 2025, Observation 2: Test escapes resulting in SDC-causing chips are estimated to be around 1,0…]. They are a lower bound [Mitra et al. 2025, Observation 2: Test escapes resulting in SDC-causing chips are estimated to be around 1,0…], because its tests do not find every defective chip. Of the eleven platforms, two are identified as processors, and the kind of the others is not stated. We found no such share for GPUs alone.

**The next two count cases in one or more training jobs.** They differ in what makes a case visible. AEGIS checks calculations during the training and therefore also finds errors that had no visible effect. Its 18 cases include outlier warnings, in which the checksum difference of one GPU was far larger than that of the others, but only from GPUs that were later confirmed as faulty [Lei et al. 2026 (AEGIS), Section 7.2 AEGIS in Production]. The report on Llama 3 lists only errors that interrupted the job.

**The fifth row is wider than the others.** It includes every interruption by a wrong or undefined number, whether or not a silent error was confirmed as its cause. All 37 were traced to only seven servers, about five to each, which in our view makes faulty hardware probable. A few devices that remain in service can thus dominate such a count.

**The last row counts steps.** About 6% of the repeated steps were confirmed, which is 0.015% of all steps, or one in about 6,700. The report does not state the number of chips or the duration of a step, so this cannot be converted into a rate per device and hour. The same holds for an earlier statement of Google, quoted in the ByteDance study, of one event every one to two weeks in its TPU clusters [Zheng et al. 2026 (SDCs in the Wild), Section 1 Introduction].

> **Calculation.** Steps with a confirmed corruption: 0.25% × 6% = 0.015%; 1 ÷ 0.015% = one step in about 6,700

**To remember.** About one chip in 1,000 was found defective at two companies, over chips that were not, or not only, GPUs. Before comparing two numbers, check what was counted and how it was noticed.

### An expected number for the running example

How many silent errors should be expected in the 54 days of Llama 3? The run comprises 21.2 million GPU-hours. AEGIS found 18 cases in 35 million. At the same rate, about 11 cases would occur, or one about every five days. If the cases are independent and their rate is constant, a count of 18 is uncertain by about 47% (the rule of Lecture 5.1 §2), so the 95% range is about 6 to 16. This range covers only the uncertainty of the count. It does not include the difference between ByteDance’s clusters and that of Llama 3, and it is probably somewhat too narrow, because the 18 cases came from only 13 GPUs.

> **Calculation.** Expected cases in the running example: Exposure: 16,384 GPUs × 54 days × 24 h = 21.2 million GPU-hours; 18 ÷ 35 million × 21.2 million = 11 cases; Uncertainty of a count of 18: 2 ÷ √18 = 47%; 11 ± 47%: about 6 to 16

The transfer to Llama 3 rests on three further assumptions, and none of them has been confirmed.

- **The hardware is equally reliable.** AEGIS’s developers do not name their GPU model, and Llama 3 used H100s.
- **The share of defective GPUs is the same.** In the production of ByteDance, defective GPUs were removed as they were found. The first half of the period had 13 cases, and the second 5 [Lei et al. 2026 (AEGIS), Section 7.2 AEGIS in Production]. The rate of the first half would give about 16 cases for Llama 3, and that of the second about 6. [Calculation: The two halves of AEGIS’s count: Each half: 35 ÷ 2 = 17.5 million GPU-hours; First: 13 ÷ 17.5 million × 21.2 million = 16; Second: 5 ÷ 17.5 million × 21.2 million = 6] A cluster that has never been checked in this way may start with a higher rate.
- **The same checks are used.** Only cases that AEGIS can see are counted, so the true number is probably larger.

Meta reported 6 cases for this run, but these are interruptions, whereas the estimate includes cases without a visible effect. In AEGIS’s count only 3 of 18 cases were visible. At the same share, about two of the 11 cases would be visible, fewer than the six that Meta reported. There are three possible reasons. The cluster of Llama 3 may have had more errors, Meta may have recognised a larger share of them, or the difference is due to chance, since counts of three and six are very small.

> **Calculation.** Visible cases in the running example: At the share of AEGIS: 11 × 3 ÷ 18 = 1.8; Reported: 6; Exact 95% ranges for 21.2 million GPU-hours, from the Poisson distribution: 0.4 to 5.3 by AEGIS’s three visible cases, 2.2 to 13.1 by Meta’s six

**To remember.** At ByteDance’s rate, a job on 16,384 GPUs has to expect a silent error about every five days. The count alone makes this estimate uncertain by about half its value. In addition, it assumes hardware, history, and checks as at ByteDance, and the error of this assumption is unknown.

### When defects appear

If all defects existed at delivery, a thorough test of new hardware would suffice. The ByteDance study recorded when its silent errors were found. 25% were found in the test before use, a further 25% by the end of the second month, 10% by the sixth month, and 40% after about a year [Zheng et al. 2026 (SDCs in the Wild), Section 3 Characterizing SDC-defective GPUs]. The authors conclude that the hardware degrades gradually [Zheng et al. 2026 (SDCs in the Wild), Section 3 Characterizing SDC-defective GPUs], and that a GPU, once affected, usually fails more often over time [Zheng et al. 2026 (SDCs in the Wild), Section 3 Characterizing SDC-defective GPUs].

Google also found most defects late. On one server platform, tests before use detected 12% of the defective machines [Mitra et al. 2025, Observation 5: Most test escapes are detected after deployment in data centers], a count that is not limited to silent errors. It explains them differently, however, by defects from manufacturing that the tests there missed. Some cause errors from the beginning, others only after they have become worse in use [Mitra et al. 2025, 1. Introduction], but not through ageing at the end of a chip’s life [Mitra et al. 2025, 1. Introduction].

The number of GPUs behind the percentages of ByteDance is not clear. The study analyses 23 defective GPUs and mentions 40 detections in total. The date on which a defect is found is also not the date on which it arose, since a rare error can remain unnoticed for a long time.

**To remember.** In both studies, at least three quarters of the defects were found only after the hardware had been put into use. A test at delivery is necessary but not sufficient.

How often does a defective accelerator err?

The share of defective chips does not say how often each of them calculates wrongly. Two sources allow an impression.

Google inserted checks into thousands of training jobs on chips already known to be defective, and checked 1% of their running time [Mitra et al. 2025, Observation 3: SDC-causing chips produce errors frequently]. The median was 916,000 wrong outputs in a billion chip hours [Mitra et al. 2025, Observation 3: SDC-causing chips produce errors frequently]. This is one wrong output in about 1,100 hours, or 45 days, for a defective chip.

> **Calculation.** Wrong outputs of a defective accelerator: 1 billion chip hours ÷ 916,000 = 1,092 hours of checked computing; 1,092 ÷ 24 = about 45 days

Zyphra trained a model on AMD GPUs and observed sudden loss spikes about once a week, all caused by one defective GPU [Anthony et al. 2025, V-F Fault Tolerance]. This GPU erred more often than Google’s median, and only the visible errors are counted here.

Both numbers describe defective chips. They must not be multiplied by the number of all GPUs in a job.

**To remember.** Even a defective accelerator can calculate correctly for weeks. A quiet week does not prove that it is healthy.

## 5. Checks that repeat a calculation

**In short.** Calculating everything twice finds almost any irregular error in any operation, but it doubles the work. Two circumstances reduce the cost. Training repeats part of its forward pass anyway to save memory, so the two results only need to be compared. In addition, GPUs often wait for others, and a repetition can use this time. In one study on up to 32 GPUs, the additional time fell to between 3 and 14%. The comparison requires that a healthy GPU gives the same bits each time.

A checksum exists only for some operations. Repetition applies to every operation.

### Everything twice

If an operation is executed twice and the results differ, at least one of them is wrong. This is dual modular redundancy. No tolerance is required, because the results are compared bit by bit. The method has two limits.

The first is the cost, about 100% more calculation [Park et al. 2026 (SpareTrain), Section 2.2 SOFTWARE TECHNIQUES FOR DETECTING SDCS]. The authors of SpareTrain, a system described below, know of no large training run in which every operation was duplicated [Park et al. 2026 (SpareTrain), Section 2.2 SOFTWARE TECHNIQUES FOR DETECTING SDCS].

The second limit concerns the place of the repetition. If a defect takes effect every time, a repetition on the same GPU gives the same wrong result, and the comparison finds nothing. The slow adder of §1 would return 0 for 11 + 5 twice. Only another GPU reveals such an error. A repetition on the same GPU is sufficient for irregular errors, which were frequent in the published cases.

Two different results do not show which one is correct. This requires a third execution or a trusted reference.

**To remember.** Repetition checks every operation without a tolerance. On the same GPU it finds irregular errors only, and on another GPU also those that always occur.

### Repetitions that training makes anyway

To save memory, many training programs discard intermediate results of the forward pass and calculate them again in the backward pass. This is activation recomputation (see Lecture 4.1 §6). The same numbers are thus calculated twice, and a comparison costs very little.

The system calculates a *fingerprint* of the first result, a short number that almost certainly changes if any bit changes, and compares it with the fingerprint of the second. It is also sufficient to compare the last result of a series of operations, because an earlier error normally affects it.

In AEGIS this method found 12 cases, and the checksums with their outlier warnings 6 [Lei et al. 2026 (AEGIS), Section 7.2 AEGIS in Production]. This does not show that it is twice as good, because the checksums examined only a small sample of the products [Lei et al. 2026 (AEGIS), Section 7.2 AEGIS in Production]. The comparison also covers operations for which no checksum exists, such as normalisation and activation functions [Lei et al. 2026 (AEGIS), Section 5.1.2 Self-equivalence-based Deterministic Detection]. In a separate comparison on eight defective servers, however, no single method found all of them [Lei et al. 2026 (AEGIS), Section 7.3 Analysis of Detection Capability]. Reflection used fingerprints of recomputed activations during the entire pretraining [Reflection 2026, Beam 2.0 post, 92.4% goodput with agentic system monitoring] of its model Beam 2.0, without reporting their cost or the number of errors found.

The comparison requires *deterministic* training, in which a repetition on a healthy GPU gives the same bits. Some fast kernels do not do this by default, because the order of their additions varies. Lecture 1.4 §6 explains how it is achieved and what it costs, and Lecture 3.4 §4 treats the attention kernels. Even then a difference does not prove a defective GPU. One alarm of AEGIS came from a fault in the training software, which had written outside its memory [Lei et al. 2026 (AEGIS), Section 8 Discussions and Experiences].

**To remember.** Where training repeats calculations to save memory, compare the two results. This needs deterministic kernels and little additional time.

### Repetitions in idle time

Recomputation covers the forward pass, but the backward pass is still calculated only once. Count one forward pass as one unit of work, and assume that the backward pass takes two. A step with full recomputation then has 1 + 1 + 2 = 4 units. Duplicating everything would add another 4. If the repeated forward pass already serves as a check, only the 2 units of the backward pass must be added, or 50%.

> **Calculation.** Work of one training step, in units of one forward pass: Forward 1 + repeated forward 1 + backward 2 = 4; Everything twice: 4 more, or 100%; Only the backward pass twice: 2 more, or 50%

SpareTrain moves this remainder into time in which the GPU would otherwise wait. A GPU waits for data from other GPUs and, in pipeline parallelism, for its turn, which is the pipeline bubble of Lecture 4.3. In two example configurations the GPUs were idle for 68% and 77% of the time [Park et al. 2026 (SpareTrain), Section 3.2 D-DMR: LEVERAGING GPU IDLE TIME]. With 68% idle time, the duplicates fit into it by a wide margin. In practice not all of them do, since each needs its input in memory and a gap that is long enough.

> **Calculation.** Do the duplicates fit into the idle time?: Of 100 seconds, 68 are idle and 32 are spent computing; Half of the work again: 32 × 50% = 16 seconds; 16 is less than 68

Its developers measured 3 to 14% more time than without protection, on up to 32 GPUs [Park et al. 2026 (SpareTrain), ABSTRACT]. Whether this holds for thousands of GPUs has not been shown.

**To remember.** Duplicates cost little time only if GPUs would otherwise wait. The better a job uses its GPUs, the less room remains for them.

Three other forms of repetition

Repetition is also used for single operations, by voting between GPUs, and inside the chip.

**One operation at intervals.** Meituan repeated selected operations during the training of LongCat-Flash, on the same chip and in idle periods [Team et al. 2025f, Section 5 Training Infrastructures]. The report names the backward pass of attention as the most sensitive operation [Team et al. 2025f, Section 5.1 Numerical Precision Control and Fault Detection]. Neither the cost nor the number of errors is given.

**A vote.** In the system SCOUT, several GPUs from time to time execute the same small part of the training with the same input. A GPU whose result differs from that of the majority is reported. With inserted errors on up to 16 GPUs, it assigned all 344 correctly [Wang 2026, Table 3]. The authors point out that the cost and the reliability at production scale have not been measured [Wang 2026, 11. Discussion and Limitations].

**Inside the chip.** Google’s Ironwood TPU repeats a random sample of the operations of its vector unit in slots that would otherwise be empty. The repetition runs on other arithmetic units of the same chip [Jouppi et al. 2026, Improved Resilience Over Time], so it can also reveal an error that always occurs (our conclusion). According to Google, this has no effect on the performance and has found defective chips that all other tests had missed [Jouppi et al. 2026, Improved Resilience Over Time]. No numbers are given.

**To remember.** A repetition can cover one operation, a small part of the model, or a random sample inside the chip. Each form trades coverage for time.

## 6. Finding the faulty GPU

**In short.** After an alarm, for example a loss spike, the job repeats the last steps in two halves that use the same data. If their results differ, a third copy shows which half is wrong. The first point at which the results differ then leads to the part of the job that contains the faulty GPU. A few cheap comparisons come first, and detailed ones follow only where a difference was found. Very rare errors remain difficult, because they may not occur during the repetition.

An alarm from a checksum names the GPU at once. A loss spike does not, since the error has already spread to all GPUs. Meta reports that the search for the origin of such interruptions took between several hours and several days [Salpekar et al. 2026, Section 2.2 Hardware Reliability].

### Two halves and a third copy

Usually the groups of GPUs that hold a complete copy of the model process different data, so their results differ even without an error. ByteDance’s tool SDCHunter removes this difference. It does not run permanently, but starts after a conspicuous event [Zheng et al. 2026 (SDCs in the Wild), Section 8 Discussion], for example a loss spike. It then goes back to a checkpoint and divides the job into two halves that receive the same data [Zheng et al. 2026 (SDCs in the Wild), Section 1 Introduction]. Healthy halves must then agree in every bit. During the comparison, both halves repeat steps that the job had already calculated [Zheng et al. 2026 (SDCs in the Wild), Section 5.2 Phase 1: Lightweight Grouping], so the training does not advance.

**A small example.** Two copies of a model, A and B, are each divided into four stages of a pipeline. At the end of each stage, a fingerprint of the numbers is recorded.

| After stage | Copy A | Copy B | Third copy C |
|:------------|:-------|:-------|:-------------|
| 1           | 7c     | 7c     | 7c           |
| 2           | 19     | 19     | 19           |
| 3           | **9f** | 5b     | 5b           |
| 4           | **90** | 2d     | 2d           |

Up to stage 2 all fingerprints agree. The first difference appears after stage 3, so the error lies in this stage. Stage 4 differs only because it received a wrong input. A and B alone do not reveal which of them is wrong. For this purpose, SDCHunter runs a third copy on spare servers [Zheng et al. 2026 (SDCs in the Wild), Section 5.2 Phase 1: Lightweight Grouping]. Here it agrees with B, and the fault is in stage 3 of copy A.

The job does not wait for more. The suspicious servers are removed, and training continues from the last verified checkpoint [Zheng et al. 2026 (SDCs in the Wild), Section 5.2 Phase 1: Lightweight Grouping]. The single GPU is identified afterwards, outside the job, by comparing every layer, since such detailed comparisons would slow the job considerably. In ByteDance’s production, training resumes within an hour after the faulty stage has been isolated, and the GPU is found within another hour [Zheng et al. 2026 (SDCs in the Wild), Section 1 Introduction]. Isolating the stage can take hours [Zheng et al. 2026 (SDCs in the Wild), Section 1 Introduction], although the paper’s conclusion suggests less than one.

**To remember.** The first point at which two repetitions differ shows where the error arose. Two copies reveal a difference, and a third shows which one is wrong.

What comparisons cost: from coarse to fine

One could also record a fingerprint after every operation from the beginning, and the faulty GPU would be known at once. The ByteDance study measured what this costs.

| Fingerprints after         |                                                                               Additional time | Coverage stated |
|:---------------------------|----------------------------------------------------------------------------------------------:|----------------:|
| each transfer between GPUs |   4% [Zheng et al. 2026 (SDCs in the Wild), Section 5 Diagnosing SDC-defective GPUs at Scale] |              6% |
| each layer                 |  37% [Zheng et al. 2026 (SDCs in the Wild), Section 5 Diagnosing SDC-defective GPUs at Scale] |             23% |
| each kernel                | 684% [Zheng et al. 2026 (SDCs in the Wild), Section 5 Diagnosing SDC-defective GPUs at Scale] |             74% |

With a comparison after each kernel, a step takes almost eight times as long. The paper does not define the coverage in the last column exactly, so only the direction is certain: more comparisons see more and cost more. They also have a side effect. On two GPUs, the errors became rarer when the detailed comparison was switched on [Zheng et al. 2026 (SDCs in the Wild), Section 4.2 Data Corruption Observability], presumably because it changed the course of the execution.

Hence the order: a few cheap comparisons in the running job, and detailed ones later on the few servers under suspicion.

**To remember.** Begin with a few comparisons at the boundaries between GPUs, and compare in detail only where a difference has appeared.

### Repeat on suspicion

If a repetition is quick, it can be started on a weak suspicion. Google reports this for Gemini 2.5. Earlier, finding a faulty server could take many hours [Comanici et al. 2025, Section 2.3 Training Infrastructure]. Now every step with conspicuous values is repeated at once, and intermediate results are compared for each chip [Comanici et al. 2025, Section 2.3 Training Infrastructure]. Chips that begin to err are identified within a few minutes [Comanici et al. 2025, Section 2.3 Training Infrastructure].

In this run 0.25% of the steps were repeated, and only 6% of the repetitions confirmed an error (§4). This is nevertheless favourable. The repetitions themselves cost about 0.25% of the training time (our estimate, if a repeated step takes as long as a normal one), and a wrong suspicion costs a single step. However, an error without a visible effect does not trigger a repetition.

**To remember.** If a repetition costs a single step, many false suspicions are acceptable. Errors without any visible effect still need the checks of §3 and §5.

### How well do the methods detect?

The authors of the ByteDance study inserted errors on purpose, by changing numbers in the calculation, and compared several methods.

| Method                               |                                                                        Errors found | Steps until the alarm, on average | Additional time |
|:-------------------------------------|------------------------------------------------------------------------------------:|----------------------------------:|----------------:|
| Watching the loss                    | 16% [Zheng et al. 2026 (SDCs in the Wild), Section 6.3 SDCHUNTER Detection Ability] |                               127 |              0% |
| Watching the size of the gradient    | 17% [Zheng et al. 2026 (SDCs in the Wild), Section 6.3 SDCHUNTER Detection Ability] |                               109 |              0% |
| Limits for values of the optimiser   | 33% [Zheng et al. 2026 (SDCs in the Wild), Section 6.3 SDCHUNTER Detection Ability] |                                25 |              1% |
| Comparison of two halves (SDCHunter) | 91% [Zheng et al. 2026 (SDCs in the Wild), Section 6.3 SDCHUNTER Detection Ability] |                                 3 |              4% |

The first three rows watch values that training calculates anyway. They cost almost nothing, but they find few errors and find them late, because a single error hardly changes a mean over millions of numbers. The fourth compares the calculation itself.

The last row holds only while the comparison is running. In production an alarm has to come first, for example from the loss, and the job then repeats fewer than 100 steps [Zheng et al. 2026 (SDCs in the Wild), Section 5.2 Phase 1: Lightweight Grouping]. The 4% are only the time for the fingerprints, and not this repetition.

The comparison was made by the authors of SDCHunter, on errors that they had chosen, with 128 and 512 GPUs [Zheng et al. 2026 (SDCs in the Wild), Section 6 Evaluation]. The percentages do not carry over to other kinds of errors. On GPUs with real defects, the same authors report 25% [Zheng et al. 2026 (SDCs in the Wild), Section 6.2 SDCHUNTER Overhead] for watching the loss or the gradient, 50% [Zheng et al. 2026 (SDCs in the Wild), Section 6.2 SDCHUNTER Overhead] for the limits of the optimiser, and 100% [Zheng et al. 2026 (SDCs in the Wild), Section 6.2 SDCHUNTER Overhead] for their own system. The last value is no rate for all defects, because only confirmed ones were counted [Zheng et al. 2026 (SDCs in the Wild), Section 6.3 SDCHUNTER Detection Ability]. A defect that no method found would be missing from the count.

**To remember.** In a test with inserted errors, the loss revealed about one in six, after more than 100 steps on average. An unremarkable loss is no evidence of correct calculation.

Errors that do not return

A repetition confirms an error only if the error occurs again. For a rare one this can take very long.

If a defect gives one wrong result in 10,000 executions, about 10,000 repetitions are needed on average until it shows, and about 30,000 to see it with 95% certainty. The ByteDance study estimates that the diagnosis of one such GPU would need about three times the compute of a complete training [Zheng et al. 2026 (SDCs in the Wild), Section 2.3 SDC Impact in LLMTraining], for a model that is not specified.

> **Calculation.** Repetitions needed for a rare fault: One wrong result in 10,000 executions; On average 10,000 repetitions until the first wrong result; For 95% certainty: about 3 × 10,000 = 30,000

The authors therefore advise keeping the inputs that triggered the alarm and repeating exactly these [Zheng et al. 2026 (SDCs in the Wild), Section 8 Discussion]. As §1 showed, a defect may respond only to certain numbers. A repetition with other data might never contain them.

**To remember.** Store the inputs of a suspicious step. A repetition with other data may never trigger a rare defect.

#### The first difference between two runs (research level)

Comparing two runs bit by bit is useful beyond hardware faults, since it also locates changes in the software.

ByteDance’s OpGuard records a fingerprint at the boundaries of the main operations and searches for the longest beginning in which two runs agree [Zhou et al. 2026 (OpGuard), Abstract]. The first difference is the place to look. It uses an exact comparison, because a single tolerance that suits all layers and models is difficult to choose [Zhou et al. 2026 (OpGuard), Section 3.1 Alignment Spectrum]. In production it found 21 servers with silent errors, all of which had passed the vendor’s tests [Zhou et al. 2026 (OpGuard), Section 6.4 Silent Data Corruption (SDC) Detection]. Lecture 1.5 §7 explains the method for software.

Meta uses a similar comparison outside the job. A tool trains deterministically on a single server [Salpekar et al. 2026, Section 2.2 Hardware Reliability, ‘Deterministic Training’] and compares the checkpoints of several runs [Salpekar et al. 2026, Section 2.2 Hardware Reliability, ‘Deterministic Training’].

**To remember.** The first bit in which two deterministic runs differ locates faults of the hardware and of the software alike.

## 7. Tests between jobs, and why they miss defects

**In short.** Between two jobs a GPU can be tested with calculations whose results are known. Such tests are necessary, but they miss many defects, because a defect may occur too rarely, need other numbers, lie in another unit, or develop later. In the ByteDance study, three such tests found between 20 and 38% of the GPUs known to be defective. A longer test helps only with defects that occur often enough.

It would be simpler to remove every defective GPU before the training. There are four reasons why this does not succeed.

### Four reasons why a defect passes

A test between jobs executes calculations with known results, or the same calculation on several GPUs, and compares. A defect passes it in the following cases.

1.  **It occurs rarely.** Suppose that a defect affects one of 50 runs. A test with 50 runs then finds it with a probability of 64%. If it affects one of 10,000 runs, the probability is 0.5%. [Calculation: A test of 50 runs: A fault in one of 50 runs: 1 − 0.98⁵⁰ = 64%; A fault in one of 10,000 runs: 1 − 0.9999⁵⁰ = 0.5%]
2.  **It needs certain numbers.** The slow adder of §1 fails for 8 of 256 pairs. A test without them reports a healthy unit.
3.  **It lies in another unit.** A program that loads the matrix units says little about the units for other operations.
4.  **It does not exist yet.** In the ByteDance study, 40% of the defects were found after about a year (§4).

The error frequencies that the ByteDance study observed ranged from every execution to one in 100 million [Zheng et al. 2026 (SDCs in the Wild), Section 2.3 SDC Impact in LLMTraining]. Figure 3 shows what this range means for the duration of a test.

**Figure 3.** Probability that a test finds a defective GPU, against the number of executions in the test (logarithmic scale). The orange curve belongs to one defect, which affects one of 50 executions. The thick curve is the average over many defects whose error frequencies range from every execution to one in 100 million. A test of 50 executions finds the single defect with a probability of 64%, but only 24% of all defects. *Try:* extend the test to 1 million executions. The single defect is now found almost certainly, and 78% of all defects. *Simplified:* the frequencies are distributed evenly over the logarithmic scale, which is an assumption, since the study gives only their range. Executions are independent, and the test contains the critical numbers.

A test of ten times the length thus finds only defects that are up to ten times rarer. In the figure this adds about 12.5 percentage points each time.

**To remember.** A test finds defects that occur often, with its own numbers, in the units it uses, and on the day it runs. Each of the four conditions excludes some.

### Measured results

Three publications report how such tests judged GPUs or servers that proved to be defective.

- In the ByteDance study, vendor tools found 30% [Zheng et al. 2026 (SDCs in the Wild), Section 6.2 SDCHUNTER Overhead] of them, a common load test 20% [Zheng et al. 2026 (SDCs in the Wild), Section 6.2 SDCHUNTER Overhead], and a tool that searches for critical inputs 37.5% [Zheng et al. 2026 (SDCs in the Wild), Section 6.2 SDCHUNTER Overhead].
- Of eight servers that AEGIS had found, the vendor’s test, which took hours, identified two [Lei et al. 2026 (AEGIS), Section 7.3 Analysis of Detection Capability].
- All 21 servers that OpGuard had found during training had passed the vendor’s tests before [Zhou et al. 2026 (OpGuard), Section 6.4 Silent Data Corruption (SDC) Detection].

It would be wrong to conclude that such tests miss 70 to 100% of all defective GPUs. In the last two cases, the servers entered the training only after they had passed a test. Whatever this test could find had already been removed. The developers of AEGIS state this themselves and cite 70% from another report [Lei et al. 2026 (AEGIS), Section 7.3 Analysis of Detection Capability] for comparison. The first case is probably affected in part as well, since three quarters of its defects were found only after the test before use (§4).

**To remember.** The success of a test depends on which GPUs are tested. GPUs that have already passed a test contain mainly the defects that this test cannot find.

Short tests during operation: Meta’s processors

If long tests before use are not sufficient, short ones can be repeated during operation. Meta compared both forms on its processors, for one family of defects.

The first form tests a server when it is out of service for maintenance anyway. It found 93% of all known defects of this family [Dixit et al. 2022, 6.1. Out-of-production testing (Fleetscanner)], but it needs five to six months to reach the entire fleet [Dixit et al. 2022, 6.1. Out-of-production testing (Fleetscanner)]. The second runs for milliseconds beside the normal work [Dixit et al. 2022, 5.2. In-production testing]. It found fewer defects in total, 77% [Dixit et al. 2022, 6.3. Comparison], but most of them within 15 days [Dixit et al. 2022, 6.2. In-production testing (Ripple)]. Each form found defects that the other missed. Meta concludes that a fleet can only be protected by repeated testing with improving tests [Dixit et al. 2022, 4. Why is this a hard problem ?].

For accelerators, Google builds such a test into the chip. In the Ironwood TPU, a circuit in the matrix unit executes test patterns in manufacturing, in the first test in the data centre, and during operation [Jouppi et al. 2026, Improved Resilience Over Time]. Results have not been published.

**To remember.** Long tests find more, and short tests during operation find it sooner. In Meta’s comparison neither replaced the other.

## 8. After an alarm

**In short.** After an alarm, two questions have to be answered before the restart: which checkpoint was saved before the error, and which GPU caused it. If the alarm comes from the loss, the latest checkpoint is probably already affected. The faulty GPU must be removed, because its defect remains. Whether permanent checks are worth their time can be estimated with a simple rule of our own. At the rate and cost that ByteDance reports, the checks take about one hour of the running example for each error that they find, so they are worthwhile if an undetected error costs over one hour more than a detected one.

After a crash, the job loads the latest checkpoint and continues (see Lecture 5.3). After a silent error, this checkpoint may contain the error, and a restart would load it again.

### Which checkpoint is still clean?

A checkpoint is *clean* if it was saved before the error occurred. Whether the latest one is clean depends on the time between the error and the alarm.

Assume a checkpoint every 15 minutes, as in Lecture 1.4. In the test of §6, the loss gave the alarm after 127 steps on average. With steps of 6.2 s, this is 13 minutes. In this time a new checkpoint is saved with a probability of 87%, and it contains the error. The comparison of two halves, which was running during this test, needed 3 steps, or 19 s. With a permanent check that is equally fast, the latest checkpoint would be affected with a probability of only 2%.

> **Calculation.** Is the latest checkpoint still clean?: Loss: 127 steps × 6.2 s = 787 s = 13 min, and 13 ÷ 15 = 87%; Comparison: 3 steps × 6.2 s = 19 s = 0.3 min, and 0.3 ÷ 15 = 2%

The calculation assumes that every alarm takes exactly the average time, that the error occurs at a random moment between two checkpoints, and that the delays measured with 128 and 512 GPUs also apply here. It counts only errors that the method finds at all. For the permanent checks of §3 and §5 we found no published delay, so the 3 steps are an example.

The delay itself costs little. With a late alarm, about 26 minutes of work and restart are lost, and with an early one about 13. The more serious problem of the late alarm is that it does not say when the error occurred, and the training may continue to save invalid checkpoints [Zheng et al. 2026 (SDCs in the Wild), Section 2.3 SDC Impact in LLMTraining].

> **Calculation.** Repeated work and restart after one case: From the last clean checkpoint to the error: 15 ÷ 2 = 7.5 min on average; Late alarm: 7.5 + 13 + 5 = about 26 min; Early alarm: 7.5 + 0.3 + 5 = about 13 min

Two measures follow. In addition to the last few checkpoints, a sparse series of older ones should be kept (see Lecture 5.2 §7). Furthermore, each checkpoint should be marked as *verified* if the checks reported nothing up to that point. Even so, “verified” means only that the checks found nothing, because no method finds every error.

If no checkpoint is marked, deterministic training allows a search (our suggestion). Healthy GPUs in the same layout repeat the training from an older checkpoint that is believed to be clean, and compare their state with each later one that was stored. The first that differs in any bit was saved after the error. The repeated state is itself clean, so the job can continue from it. The search takes as long as the training of the repeated part, which can be a day or more if only daily checkpoints are left.

**To remember.** Go back to the last checkpoint before the error, and not simply to the latest one. The later a method raises its alarm, the less the latest checkpoint can be trusted.

### Why the GPU has to be removed

A restart from a clean checkpoint on the same GPUs repairs the state but not the cause. The defect remains, and the time until the next error can be seconds or days (§1).

After each loss spike at Zyphra, the run was restarted automatically and continued on its earlier course [Anthony et al. 2025, V-F Fault Tolerance]. The errors nevertheless returned about once a week until the defective GPU had been identified.

For a crash, Lecture 5.1 §7 recommends removing a server after the second failure with the same symptom. For a confirmed silent error we recommend removing it after the first. The next error would again give no message, and a server removed by mistake costs little. The ByteDance study gives similar advice: remove suspicious servers quickly, and confirm the defect later outside the job [Zheng et al. 2026 (SDCs in the Wild), Section 8 Discussion]. A test that finds nothing afterwards is no reason to return the GPU, as §7 has shown.

**To remember.** A restart repairs the state and not the cause. We recommend removing the server after the first confirmed silent error, even if a later test finds nothing.

### What may a check cost?

At ByteDance’s rate, one case is expected every 119 hours in the running example. The checks of AEGIS cost 0.86% of the time in production. Between two cases, they therefore cost about one hour of the entire job. From this we derive a rule of our own: the checks are worthwhile if an error that is not found costs, on average, over one hour more than one that is found.

> **Calculation.** Cost of the checks for each expected case: Time between cases: 35 million ÷ 18 ÷ 16,384 = 119 h; 0.86% × 119 h = 1.0 h; Over 54 days: 0.86% × 1,296 h = 11 h, for 11 expected cases

The rule uses the difference, because an error that is found also costs time, about 13 minutes for the repeated work and the restart. It leaves out false alarms and the work of introducing the checks. If a job needs deterministic kernels only for the checks, their time has to be added. Even after optimisation it can be about 2% to 4% (see Lecture 1.4 §6), more than the checks themselves. The rate and the 0.86% belong together, since a larger sample would find more cases and cost more.

What does an error cost if it is not found? An error without any effect on the model costs nothing. A visible one leads to a search, which took Meta between several hours and several days, although part of the job may continue meanwhile. An error that damages the model unnoticed can devalue all the work after it. How often each of these occurs is not known. In AEGIS’s count, 3 of 18 cases were visible. If the search for each of these had stopped the job for more than about 7.4 hours, the checks would already have paid for themselves (our conclusion).

> **Calculation.** If only the visible cases cost anything: Average cost needed for each undetected case: 61 min for the checks + 13 min for a detected error = 74 min; 3 of 18 cases are visible, one in 6: 74 min × 6 = 7.4 h for each

The larger the job, the more often an error is expected, and the less each one has to cost for the checks to be worthwhile.

|    GPUs | Time between two cases | An undetected error must cost more than a detected one by |
|--------:|-----------------------:|----------------------------------------------------------:|
|   1,024 |                79 days |                                                  16 hours |
|  16,384 |                 5 days |                                                    1 hour |
| 131,072 |               15 hours |                                                 8 minutes |

The table assumes the rate of ByteDance and 0.86% for every size. The uncertainty of the count of 18 alone means that the last two columns could be between about two thirds and nearly twice the values shown, and another cluster may have a different rate altogether. We nevertheless conclude that permanent checks are very probably worthwhile in a job with more than 100,000 GPUs. Even at a quarter of the rate, the limit would be only half an hour. In one with 1,000 GPUs, a repetition of suspicious steps and tests between jobs may suffice.

> **Calculation.** The same limit for other sizes: 1,024 GPUs: 16 times longer between cases, 1.02 h × 16 = 16 h; 131,072 GPUs: 8 times shorter, 61 min ÷ 8 = 8 min; In GPU-hours, for every size: 35 million ÷ 18 × 0.86% = about 17,000

**To remember.** Our rule: multiply the share of time that the checks cost by the time between two expected cases. The checks are worthwhile if an undetected error costs more than a detected one by at least this amount.

### A sequence of actions

For a large job, the previous sections lead to the following order. It is our summary, and no source describes it as a whole.

1.  **Before the job,** make the training deterministic, test each server, and keep a few spare ones.
2.  **In every step,** check for NaN and conspicuous values, compare the recomputed activations, and check a sample of the matrix products with sums formed before rounding.
3.  **On suspicion,** repeat the step with the same data. If the anomaly returns with the same bits on other GPUs, look for the cause in the program or the data.
4.  **If the results differ,** use the first difference and a third copy to find the group, and remove its servers.
5.  **Restart** from the last checkpoint before the first difference, and mark later ones as unusable.
6.  **Afterwards,** find the single GPU outside the job with the stored inputs, and record the case for its server.

**To remember.** Suspicion may be cheap and frequent. Confirmation has to be exact, and the removal should be quick.

## 9. Summary

- **Cause.** A slight defect can make an arithmetic unit wrong for a few inputs and under some conditions. Arithmetic units mostly have no protection against this (§1).
- **Spread.** In data parallelism, the sum of the gradients carries one wrong value to all copies of the model. Afterwards the copies agree, and the origin is no longer visible (§2).
- **Symptoms.** Loss spikes that come and go, crashes in correct code, or nothing. In ByteDance’s count, 3 of 18 cases were visible as failures of the training (§2).
- **Checksum.** Two ways to the same row sum must agree. The cost lies in reading and storing data. The sums must be formed before the results are rounded (§3).
- **Frequency.** ByteDance counted 18 cases in 35 million GPU-hours. If this rate applied to the running example, about 11 cases would be expected in 54 days. The uncertainty of the count alone gives a range of 6 to 16 (§4).
- **Repetition.** Training that recomputes activations already calculates the forward pass twice. If it is deterministic, a comparison costs little. On the same GPU, it does not find an error that always occurs (§5).
- **Search.** After an alarm, two halves with the same data show where the results first differ, and a third copy shows which half is wrong. The loss found only 16% of inserted errors, and on average after 127 steps (§6).
- **Tests between jobs** miss defects that are rare, need other numbers, lie in other units, or develop later (§7).
- **After the alarm.** Return to a checkpoint from before the error. We recommend removing the server after the first confirmed error. By our own rule, and at the rate and cost reported by ByteDance, permanent checks are worthwhile in the running example if an undetected error costs over one hour more than a detected one (§8).

**Two calculations to remember.** For the expected number, multiply the GPU-hours by 18 and divide by 35 million, and state that this is the rate of one company. For the value of a check, multiply its share of the time by the time between two expected cases, and compare the result with the additional cost of an undetected error (our rule).

## 10. Open questions

1.  **How often do other companies find silent errors on GPUs?** We found one rate from checks inside the calculation. A second one, with the number of devices, the detector, and the GPU model, would show whether it can be generalised.
2.  **How are the error frequencies distributed?** Only the range is published. The value of a longer test depends on how many defects are rare.
3.  **What does an unnoticed error do to a large model?** Measurements exist for small versions of GPT-2 with inserted faults (§2). The calculation in §8 depends on this answer more than on any other number.
4.  **What do the checks cost in the largest jobs?** The controlled measurements of checksums end at 1,024 GPUs, and those of complete duplication at 32. ByteDance reports 0.86% for its production, with checks on a sample.
5.  **Can the chip take over the work?** Developers of DeepSeek-V3 ask for checksums or redundant checks in the hardware [Zhao et al. 2025a, 6.1. Robustness Challenges, ‘6.1.2. Suggestions for Advanced Error Detection and Correct…’]. Google’s Ironwood contains one form of this (§5), for which no numbers have been published.

## 11. Check yourself

**Explain**

1.  After a step with one wrong gradient, all four GPUs hold the same weights. Why does this not show that the step was correct, and where would a comparison have found the error?
2.  A checksum on a matrix product is calculated from the results after rounding to BF16. Why can it miss an error that a checksum formed before the rounding finds?

**Estimate**

3.  Repeat the calculation of §4 for a job with 4,096 GPUs that runs for 30 days. How many cases do you expect at the rate of ByteDance, and with what range? Then use §8 to calculate how much more an undetected error must cost than a detected one for checks at 0.86% to be worthwhile. Which assumptions do you make?
4.  A GPU multiplies A, with the rows (2, 1) and (0, 3), by B, with the rows (1, 4) and (2, 1). It returns the rows (4, 9) and (6, 7). Check the result with row and column sums, and correct it if necessary.

**Diagnose**

5.  A deterministic training run has a loss spike at step 8,120. You repeat it three times from the same checkpoint on the same GPUs. The spike occurs once at step 8,120, once at step 8,341, and once not at all. What do you conclude? What would you conclude if it occurred at step 8,120 each time?
6.  A mixture-of-experts job ends with a message about tensors of different shape in a part of the program that has not been changed for months. Which silent error could cause this, and how would you test the idea?

**Decide**

7.  A GPU was identified by a repetition on other GPUs as the origin of one wrong result. The vendor’s test runs for eight hours and finds nothing. Do you return it to the job?
8.  Your team has the choice between watching the loss at no cost, and permanent checks at 1% of the time. The job uses 131,072 GPUs. Which numbers do you need, and what do you recommend?

Answers

1.  All GPUs applied the same sum, which already contained the error, so equal copies only show that the transfer worked. The comparison must take place before the sum, by repeating the calculation of each GPU (§2).
2.  Rounding changes each result a little, and these changes add up in the row sum. An error smaller than this total does not stand out, and an error smaller than one rounding step may disappear completely. Before the rounding, the remaining differences are much smaller (§3).
3.  The job has 4,096 × 30 × 24 = 2.95 million GPU-hours, which gives 2.95 × 18 ÷ 35 = 1.5 cases, with ±47% about 0.8 to 2.2. This range covers only the uncertainty of ByteDance’s count, and not the difference between clusters. Whether the job meets none, one, or three cases is also a matter of chance. There are 475 hours between two cases, and 0.86% of this is about 4 hours. The assumptions are hardware, share of defective GPUs, and checks as at ByteDance.
4.  The row sums of B are 5 and 3. A multiplied by them gives 13 and 9. The rows of the result have the sums 13 and 13, so the second is 4 too large. The column sums of A are 2 and 4, which gives 10 and 12. The columns of the result have 10 and 16, so the second is also 4 too large. The error is in the second row and the second column, and the correct value is 7 − 4 = 3.
5.  In a deterministic run, a fault in the program or the data would return at the same step. The changing steps point to a defective device. If the spike always occurs at step 8,120, the program and the data are more likely, but a defect that always takes effect is still possible. A repetition on other GPUs decides (§2).
6.  A wrong count of tokens can lead to a buffer of the wrong size, and the program then ends in correct code. Repeat the step with the same data on the same and on other GPUs, and compare the counts before the place of the crash (§2, §6).
7.  No. The repetition used the numbers that triggered the error, and the test did not. In AEGIS’s comparison the vendor’s test found only two of eight defective servers. The defect is probably permanent (§1, §7, §8).
8.  You need the expected time between two cases, about 15 hours at ByteDance’s rate, and the additional cost of an undetected error compared with a detected one. One per cent of 15 hours is 9 minutes, which an undetected error must cost more on average. If only one in six is visible, as in AEGIS’s count, and the others cost nothing, each search must take over about 2.2 hours. Meta’s took several hours to several days, so the checks are advisable at this rate. At a quarter of it, the limit is about 5 hours, and the answer depends on your own searches. [Calculation: Exercise 8: Checks: 1% × 14.8 h = 9 min for each case; With 13 min for a detected error, and one visible case in 6: (9 + 13) min × 6 = 2.2 h; At a quarter of the rate: (36 + 13) min × 6 = about 5 h] Watching the loss should continue as well, but in the published test it found only 16% of the inserted errors (§6, §8).

## 12. Limits of the evidence

**One company dominates.** AEGIS, SDCHunter, and OpGuard are three systems from ByteDance, described in three papers of 2026. They were used in the same company and partly together, so they do not confirm each other independently. Almost everything in §5 to §8 on GPUs in production rests on them.

**The authors measure their own systems.** The percentages of §6 come from errors that the authors of the best method chose themselves. SpareTrain and AEGIS were also evaluated by their developers.

**The hardware is often not named.** The papers on production do not state the GPU model. Nothing in this lecture was measured on the H100s of the running example, except the six interruptions of Llama 3.

**Small counts.** 18 cases, 13 or 23 GPUs, and eight servers in a comparison are the basis of the most frequently used numbers.

**The definitions are not uniform.** The ByteDance study calls its 40 detections cases in some places and defective GPUs in others. We therefore do not calculate a share from them. Google quotes no number of devices, and Meta’s later count includes undefined numbers without a confirmed silent error.

Table of evidence

| Source                                                                | Result                                                                           | Setting                                                 | Limitation                                                           |
|:----------------------------------------------------------------------|:---------------------------------------------------------------------------------|:--------------------------------------------------------|:---------------------------------------------------------------------|
| Meta, processors (Dixit et al. 2021), (Dixit et al. 2022)             | about 1 defective device in 1,000, two forms of tests                            | servers of Meta                                         | CPUs, one family of defects in the comparison of tests               |
| Google, all chips (Mitra et al. 2025)                                 | 0.3 to 1.9 in 1,000 on eleven platforms                                          | chips of four generations                               | platforms not named, older ones observed for longer                  |
| Llama 3 (Grattafiori et al. 2024)                                     | 6 of 419 interruptions                                                           | 16,384 GPUs, 54 days                                    | only cases that interrupted the job                                  |
| Meta, later job (Salpekar et al. 2026)                                | 37 of 678 interruptions, seven servers                                           | about 32,000 GPUs                                       | includes NaN without a confirmed silent error, GPU-hours not stated  |
| AEGIS (Lei et al. 2026 (AEGIS))                                       | 18 cases, 13 GPUs, 0.86% in production, less than 1.61 or 2.35% with full checks | 35 million GPU-hours, cost measured on up to 1,024 GPUs | GPU model not named, cases of one system, including outlier warnings |
| ByteDance study with SDCHunter (Zheng et al. 2026 (SDCs in the Wild)) | 23 defective GPUs examined, 91% of inserted errors found                         | production, and tests on 128 and 512 GPUs               | own errors, own system, runs only after an alarm                     |
| OpGuard (Zhou et al. 2026 (OpGuard))                                  | 21 servers that had passed the vendor’s tests                                    | production at ByteDance                                 | no number of servers examined                                        |
| SpareTrain (Park et al. 2026 (SpareTrain))                            | complete duplication for 3 to 14%                                                | up to 32 H200 GPUs                                      | not shown at larger scale                                            |
| Gemini 2.5 (Comanici et al. 2025)                                     | 0.25% of steps repeated, 6% confirmed                                            | main run on TPUs                                        | no number of chips or steps                                          |
| Zyphra (Anthony et al. 2025)                                          | one GPU, about one loss spike a week                                             | training on AMD GPUs                                    | a single case                                                        |
| LLM-PRISM (Tyagi et al. 2026)                                         | 57 to 76% of runs with unchanged perplexity                                      | 7,664 runs, small versions of GPT-2                     | inserted faults from a simulation                                    |
| SCOUT (Wang 2026)                                                     | 344 of 344 inserted errors assigned                                              | up to 16 GPUs                                           | cost not measured                                                    |

## Further reading

- Lei and co-authors, AEGIS (2026) (Lei et al. 2026 (AEGIS)): checksums before rounding, comparison of recomputed work, and the count from production. Best read after §3 and §5.
- Zheng and co-authors, on defective GPUs at ByteDance (2026) (Zheng et al. 2026 (SDCs in the Wild)): how the defects behave, why tests miss them, and the comparison of two halves.
- Dixit and co-authors, on testing processors at Meta (2022) (Dixit et al. 2022): short, and easy to read without knowledge of GPUs.
- Park and co-authors, SpareTrain (2026) (Park et al. 2026 (SpareTrain)): how duplicates are placed in idle time.
- Tung and co-authors, a simulation of permanent faults in a GPU (2026) (Tung et al. 2026): which wrong values arise.

## References

- Anthony et al. 2025. Training Foundation Models on a Full-Stack AMD Platform: Compute, Networking, and System Design. https://arxiv.org/abs/2511.17127
- Comanici et al. 2025. Gemini 2.5: Pushing the Frontier with Advanced Reasoning, Multimodality, Long Context, and Next Generation Agentic Capabilities. https://arxiv.org/abs/2507.06261
- Dixit et al. 2021. Silent Data Corruptions at Scale. https://arxiv.org/abs/2102.11245
- Dixit et al. 2022. Detecting silent data corruptions in the wild. https://arxiv.org/abs/2203.08989
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Jouppi et al. 2026. Google's Training Supercomputers from TPU v2 to Ironwood: Architectural Stability, Scale, Resilience, Power Efficiency, and Sustainability Across Five Generations. https://arxiv.org/abs/2606.15870
- Lei et al. 2026 (AEGIS). Safeguarding LLM Training at Scale: Online SDC Detection and Insights from 35 Million GPU Hours. https://www.usenix.org/system/files/osdi26-lei.pdf
- Mitra et al. 2025. Silent Data Corruption by 10x Test Escapes Threatens Reliable Computing. https://arxiv.org/abs/2508.01786
- Park et al. 2026 (SpareTrain). SPARETRAIN: FAULT-TOLERANT LLM TRAINING VIA LOW-COST DUAL MODULAR REDUNDANCY. https://proceedings.iclr.cc/paper_files/paper/2026/file/584c609e4d9822eafa0304e8757ed8c2-Paper-Conference.pdf
- Reflection 2026, Beam 2.0 post. Pretraining Beam 2.0. https://reflection.ai/blog/pretraining-beam2
- Salpekar et al. 2026. Training LLMs with Fault Tolerant HSDP on 100,000 GPUs. https://arxiv.org/abs/2602.00277
- Team et al. 2025f. LongCat-Flash Technical Report. https://arxiv.org/abs/2509.01322
- Tung et al. 2026. The Anatomy of Silent Data Corruption: GPU Error Pattern Study and Modeling Guidance. https://arxiv.org/abs/2605.04213
- Tyagi et al. 2026. LLM-PRISM: Characterizing Silent Data Corruption from Permanent GPU Faults in LLM Training. https://arxiv.org/abs/2604.10390
- Wang 2026. SCOUT: Symmetric Consensus Outlier Detection for Failure Localization in LLM Pre-Training. https://arxiv.org/abs/2608.11034
- Zhao et al. 2025a. Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures. https://arxiv.org/abs/2505.09343
- Zheng et al. 2026 (SDCs in the Wild). SDCs in the Wild: Characterizing and Diagnosing SDC-defective GPUs in Production LLM Training (Operational Systems). https://www.usenix.org/system/files/osdi26-zheng.pdf
- Zhou et al. 2026 (OpGuard). OpGuard: Bitwise Alignment for Precise and General Debugging of Production LLM Training. https://web.eecs.umich.edu/~ryanph/paper/opguard-osdi26.pdf
