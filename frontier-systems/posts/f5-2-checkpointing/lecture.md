# Checkpointing

Source: https://xserban.github.io/folia/frontier-systems/posts/f5-2-checkpointing/ · Version 0.25 (2026-12-27) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how a training job saves its state, so that an interruption destroys only a few minutes of work. It follows one small checkpoint from the copy to the restart, determines how often a job should save, and shows how training can continue during the writing. This lecture builds on 1.4 §3 (effective training time), 4.1 (which server holds which part of the state), and 5.1 (how often a job is interrupted).*

## Introduction

The training of Llama 3 405B was interrupted 419 times unexpectedly in 54 days [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…], which is once in 3.1 hours. After an interruption, the memory of the GPUs is lost, and the job has to continue from data that was stored before.

This data is the checkpoint. It contains everything that the job needs to continue as if it had not stopped. The job saves one at regular intervals, and after an interruption it loads the last one and repeats the steps that came after it.

A checkpoint costs time in three ways. Training may have to stop while the state is saved, which this lecture calls the *stall*. The steps since the last checkpoint are repeated. In addition, the restart itself takes time. If a job saves more often, it repeats less, but it stalls more often.

Two further questions are easily overlooked. The first is whether a checkpoint can be used at all. Thousands of servers write their parts of it, and any of them can fail during the writing. The second is how long the writing takes until all parts are safe, since a failure before that moment makes the checkpoint worthless.

The large example is the same as in Lecture 5.1: Llama 3 405B on 16,384 GPUs, or 2,048 servers with eight GPUs each. Before it, we follow a small invented job on four servers, in which every step of a checkpoint can be calculated by hand.

**Outline.** The background determines what a checkpoint contains and how large it is. §1 follows one small checkpoint from the copy to the restart, with a failure in the middle. §2 explains how often a job should save, and §3 how training can continue during the writing. §4 describes the writing at full size, and §5 copies in the memory of other servers. §6 loads a checkpoint into a job of another shape, and §7 discusses which checkpoints to keep. §8 combines everything in a policy for one job. A summary, open questions, and exercises follow (§9 to §11), and §12 discusses how reliable the numbers are.

**To remember.** A checkpoint limits how much work an interruption destroys. Its cost consists of the stall, the repeated steps, and the loading of the state during the restart.

## Background: the content and size of a checkpoint

**In short.** A checkpoint of a training run contains the weights, the state of the optimiser, and a few small values such as the position in the data. It needs 12 to 14 bytes for each parameter, about seven times as much as the weights in 16 bits. For Llama 3 405B we calculate 5.7 TB.

A training job can continue only if it finds the same state again. This state has a large and a small part.

The large part is in the memory of the GPUs. It consists of the weights and the state of the optimiser, for example a copy of the weights in 32 bits and two running averages in Adam [Wan et al. 2024, Section 2.1 LFM development]. The two averages, called the *moments*, summarise the gradients of earlier steps. Without them, the optimiser would start again without its history, and the run would continue differently from an uninterrupted one.

The small part is in the memory of the hosts. It includes the position in the data, the states of the random number generators, the step number, and the learning-rate schedule [Wan et al. 2024, Section 2.1 LFM development]. Without the position in the data, the job would see some documents twice (see Lecture 2.5 §3).

**The size for Llama 3 405B.** We assume the common form of training in mixed precision. For each parameter, the optimiser state contains three values of 4 bytes: the copy of the weight in 32 bits and the two moments. The weights in 16 bits add 2 bytes. Together these are 14 bytes for each parameter, and 5.7 TB for 405 billion parameters.

> **Calculation.** Size of a checkpoint of Llama 3 405B: Optimiser state: 405 billion × 3 values × 4 bytes = 4.86 TB; Weights in 16 bits: 405 billion × 2 bytes = 0.81 TB; Together 5.67 TB, or 14 bytes for each parameter; With the gradients, another 2 bytes: 6.48 TB

The same model needs 6.5 TB of GPU memory in Lecture 1.1, because the gradients are counted there as well. Between two steps the gradients are not needed, since the next step calculates new ones. They are therefore not part of a checkpoint.

The weights in 16 bits could also be omitted, because they can be recalculated from the copy in 32 bits. Then 12 bytes for each parameter, or 4.9 TB, are sufficient. Reported sizes are between about 13 and 15 bytes. Table 1 shows them. The benchmark names its parts for a smaller model: 90 of 105 GB are optimiser state [MLCommons 2025, MLPerf Storage v2.0, Checkpointing Workload in v2.0], which is the same share as our 12 of 14 bytes. The two reports on training runs do not list what they count, so their differences cannot be explained from outside.

> **Calculation.** Bytes for each parameter: Benchmark: 5.29 TB ÷ 405 billion = 13.1; Solar Open: 1,295 GB ÷ 102 billion = 12.7; Beam: 7.7 TB ÷ 501.3 billion = 15.4

| Checkpoint                                                   |                                              Parameters |                                                                                                                  Size | Bytes per parameter |
|:-------------------------------------------------------------|--------------------------------------------------------:|----------------------------------------------------------------------------------------------------------------------:|--------------------:|
| Llama 3 405B, our calculation                                |                                             405 billion |                                                                                                                5.7 TB |                  14 |
| Model of the same size in the storage benchmark of MLCommons |                                             405 billion |                                         5.29 TB [MLCommons 2025, MLPerf Storage v2.0, Checkpointing Workload in v2.0] |                13.1 |
| Solar Open (Upstage)                                         | 102 billion [Kang et al. 2026a, Section 1.1 Background] | 1.3 TB [Kang et al. 2026a, Section 4.2 Checkpoint Save and Recovery: Storage Bottleneck Analysis, ‘4.2.4 Checkpoint…] |                12.7 |
| Beam (Reflection AI)                                         | 501 billion [Team et al. 2026c, Section 1 Introduction] |                            7.7 TB [Team et al. 2026c, Section 6.7 Fault Recovery, ‘6.7.3 Asynchronous Checkpointing’] |                15.4 |

Table 1. Sizes of training checkpoints. The last column is our calculation.

A checkpoint is divided over the servers, because each GPU holds only its part of the state (see Lecture 4.1 §1 and §3).

On average, each of the 2,048 servers holds 2.8 GB, and each GPU 346 MB. In reality the parts are unequal, and the report on Llama 3 states between 1 MB and 4 GB for each GPU [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.1 Training Infrastructure’].

> **Calculation.** Share of one server and one GPU: 5.67 TB ÷ 2,048 servers = 2.77 GB; 5.67 TB ÷ 16,384 GPUs = 346 MB

A copy of the model for evaluation or for users is a different object. It needs only the weights. Lecture 0.2 §5 follows a checkpoint from the trainer to its evaluation, where the optimiser state is discarded. This lecture is about the checkpoint from which training continues.

**To remember.** A training checkpoint needs about 14 bytes for each parameter, or 1 TB for 70 billion parameters. When you compare sizes, first determine what was counted.

## 1. One checkpoint, from the copy to the restart

**In short.** A checkpoint consists of many files, written by many servers that do not finish at the same time. It is valid only when all files are complete, and a small marker, written last, records this. If the job fails before the marker is written, the restart ignores the incomplete checkpoint and uses the previous one. The marker shows that the checkpoint is complete, but not that its content is correct.

We follow one checkpoint of a small invented job. Every number in this section is chosen so that it can be calculated by hand.

### Copy, write, and commit

A model with 2 billion parameters is trained on four servers. One step takes one second, and the job saves every 300 steps. A checkpoint has a size of 28 GB, and each server holds 7 GB of it. The state after step 2,700 has already been saved completely. Now step 3,000 has finished, and the next checkpoint begins.

**1. Copy.** Each server copies its 7 GB from the memory of the GPUs to the memory of the host. This takes one second. During the copy, training has to wait, because the next step would change the weights while they are read. The copy is called a *snapshot*, since it shows the state at one moment.

**2. Write.** After the copy, training continues with step 3,001. In the background, each server writes its snapshot to the common storage system, as a file in a new folder with the name `step-3000`. Three of the servers write 0.5 GB per second and finish after 15 seconds, counted from the start of the copy. The fourth is slower and finishes after 21 seconds.

**3. Commit.** One of the servers, the *coordinator*, waits until all four report that their file is complete. It then writes a small list of the files with their sizes, the manifest, and an empty file with the name `complete`. This takes another second. The last step is called the *commit*, because from this moment on the checkpoint counts.

> **Calculation.** The checkpoint of the small model: 2 billion parameters × 14 bytes = 28 GB, or 7 GB on each of four servers; Servers 1 to 3: 1 s + 7 GB ÷ 0.5 GB/s = 15 s; Server 4: 1 s + 7 GB ÷ 0.35 GB/s = 21 s; Commit: 21 s + 1 s = 22 s

The folder now contains six files:

``` text
step-3000/
  server-1.data    7 GB
  server-2.data    7 GB
  server-3.data    7 GB
  server-4.data    7 GB
  manifest         names and sizes of the four files, and which part of the model each contains
  complete         empty, written last
```

Two durations have to be distinguished. The stall is one second. The time until the checkpoint is safe is 22 seconds. During these 22 seconds, the job is still protected only by the checkpoint of step 2,700.

**To remember.** A checkpoint is copied, written, and committed, in this order. It counts only from the commit on, and the slowest server determines when this is.

### A failure in the middle

Suppose that server 2 fails 18 seconds after the start of the copy. The first three files are complete, including that of server 2. The fourth file contains only 6 of its 7 GB, and the manifest and the marker do not exist.

The job stops, server 2 is replaced, and all servers start again. The program now looks for a checkpoint. It finds two folders, `step-2700` and `step-3000`. The newer one contains no file `complete`, so the program ignores it and loads step 2,700. The job repeats 317 steps: the 300 steps up to step 3,000, and the 17 steps since then.

> **Calculation.** Work lost by a failure after 18 seconds: Server 4 has written 17 s × 0.35 GB/s = 5.95 GB of 7 GB; Steps since step 2,700: 300 + 17 = 317

The program does not have to examine the large files in order to decide. It could not decide easily from the files alone: the folder contains four files with the correct names, and a file that ends too early looks like any other in a list. The absence of the marker is sufficient, because the marker is written only after everything else.

The time of the failure determines the result, as Figure 1 shows.

- **Before the commit,** the new checkpoint is lost, even if all four files are complete. The job then repeats the 300 steps before step 3,000 as well. This costs time, but no wrong state is loaded.
- **After the commit,** the job loads step 3,000 and repeats only the steps since then.

**Figure 1.** A failure before the commit makes the whole checkpoint worthless, even if three of its four files are complete. The short first part of each bar is the copy, during which training stands still. *Try:* move the failure from 18 to 21.5 seconds, when all files are complete, and then to 23 seconds. *Simplified:* one invented job, with steps of one second and constant writing rates.

Two rules follow from the example.

**Never overwrite the last valid checkpoint.** Suppose that the job always wrote into the same four files. After 18 seconds, the first three files would contain step 3,000, and the fourth would contain partly step 3,000 and partly step 2,700. No valid checkpoint would exist any more. If every file had the expected size, the program might even load this mixture without an error, and training would continue from a state that never existed. For this reason, each checkpoint has a new folder, and an old one is deleted only after a newer one has been committed.

**Write the marker last, and remove it first.** If a checkpoint is deleted, its files disappear one after another. A failure during the deletion would leave a folder that is incomplete but still has its marker. The training program OLMo-core therefore removes the metadata file first, to invalidate the checkpoint [OLMo-core, checkpointer callback, ¶33].

How real systems commit

The systems use different files for the marker, but the same order.

- **PyTorch.** Its library for distributed checkpoints first lets all ranks write. The coordinator then writes the metadata and marks the checkpoint as successful [PyTorch 2.16 distributed checkpoint, Additional resources]. A folder without the metadata file is not a complete checkpoint.
- **Orbax,** a library for JAX. The example folders in its documentation contain a marker with the name `commit_success.txt`. Each process writes to its own subdirectory [Orbax documentation, checkpoint format, PyTree Checkpoints], and a final pass merges the metadata when all have finished [Orbax documentation, checkpoint format, PyTree Checkpoints].
- **ByteCheckpoint,** the system of ByteDance. The authors state the reason directly: “the failure of any single worker can corrupt the entire checkpoint” [Wan et al. 2024, Appendix B Efficient Integrity Guarantee]. All workers therefore wait for each other at a *barrier* before the checkpoint counts (Wan et al. 2024).

A renamed folder can serve the same purpose. The files are written under a temporary name, and the folder receives its final name at the end. This works only if the storage system renames a folder in a single operation. A parallel file system usually does, but in many object stores a renamed folder is a copy of every object, and a separate marker is safer. This paragraph is general knowledge and has no source here.

**To remember.** The form of the marker differs between systems. In all of them, the checkpoint counts only after every process has finished its part.

**To remember.** A program recognises an incomplete checkpoint by the missing marker, and falls back to the previous one. This requires that the previous one was not overwritten.

### When the marker can be trusted

The marker proves that a checkpoint is complete only under three conditions.

**A reported file is durable.** When a program has written a file, the data may still be only in the memory of the server. If the server fails now, they are lost, although the file was reported. A server may therefore report its file only when the data would survive its own failure.

**The marker does not become visible before the files.** Some storage systems show new files to other machines with a delay, and not always in the order in which they were written. A program that sees the marker must also see every file written before it. These two conditions are general knowledge without a source here.

**The folder is empty at the beginning.** Our example violates this condition. The repeated job reaches step 3,000 again after 300 steps, and the folder `step-3000` still exists from the first attempt. It contains three complete files and one with 6 of its 7 GB. Suppose that the job now runs on only three servers and writes three new files, each with a third of the state. The old `server-4.data` remains. If the restart later reads every file in the folder, it combines two attempts, although the marker of the second one is correct.

The safest remedy is a new name for the second attempt, because a process of the first one may still write into the old folder. In addition, the restart reads only the files that the manifest lists. The file writer of PyTorch, for example, assumes an empty or new folder [PyTorch 2.16 distributed checkpoint, Additional resources].

**To remember.** A marker can be trusted if every reported file is durable, if nobody sees the marker before the files, and if no files of an earlier attempt are in the folder.

### What the marker does not guarantee

The marker records that all servers reported a complete file. Three kinds of errors remain possible.

**The stored file differs from the written one.** A disk or a transfer can change data. A *checksum* detects this. It is a short number calculated from the content of a file, and if it is stored in the manifest, the restart can calculate it again and compare.

**The state was already wrong when it was copied.** A faulty chip may have computed wrong weights before the save. The files are then complete, the checksums agree, and the content is still wrong. Lecture 5.4 describes how such errors are found, and §7 explains why older checkpoints are kept for this case.

**Something is missing that nobody listed.** If a program does not save the position in the data, no check of the files reveals it. Only a comparison does: a test job is stopped, restarted from its checkpoint, and compared with a job that was not stopped. The loss of the next steps has to agree. The developers of ByteCheckpoint, the checkpoint system of ByteDance, show weaker evidence of the same kind. In a production run that was resumed with the same division, the loss before and after the restart was exactly the same [Wan et al. 2024, Section 6.3 Correctness Verification]. Lecture 1.4 §6 explains when results can be expected to agree in every bit. The test job should be stopped during a write, and not only between two of them.

**To remember.** Under the three conditions, the marker proves that a checkpoint is complete. Checksums detect changed files, and only a test restart shows that nothing is missing.

## 2. How often to save

**In short.** If a job saves often, it loses time in stalls, and if it saves rarely, it repeats more work after each interruption. The loss is smallest when both parts are equal. The best interval depends on the duration of the stall and on the time between interruptions. An interval that is twice too long or too short increases this loss by only a quarter.

The checkpoint of §1 stalled training for one second and was made every five minutes. This section determines whether five minutes was a good choice.

### The best interval

Lecture 1.4 §3 has introduced the three losses of an interrupted job: the stalls, the repeated work, and the restarts. The restarts do not depend on the interval, but the other two do.

A checkpoint is made once in each interval, so the share of the stalls is the stall divided by the interval. An interruption happens on average in the middle of an interval, so the repeated work is half an interval for each interruption. The sum is smallest where both shares are equal. This gives the best interval, which is named after Young and Daly:

$$
\text{best interval} \;=\; \sqrt{2 \times \text{stall} \times \text{time between interruptions}}
$$

**The small job.** Assume that it is interrupted every two hours. With a stall of one second, the best interval is two minutes. The job then loses 0.8% to stalls and 0.8% to repeated work. The five minutes of §1 were too long.

> **Calculation.** Best interval of the small job: √(2 × 1 s × 7,200 s) = 120 s; Lost to stalls: 1 ÷ 120 = 0.8%; Lost to repeated work: 60 ÷ 7,200 = 0.8%

**The large job.** Llama 3 405B is interrupted every 186 minutes. As in Lecture 1.4 we assume that a checkpoint stalls training for half a minute. The best interval is then 13.6 minutes, and stalls and repeated work each cost 3.7% of the time.

> **Calculation.** Best interval of the large job: √(2 × 0.5 min × 186 min) = 13.6 min; Stalls: 0.5 ÷ 13.6 = 3.7%; Repeated work: 6.8 ÷ 186 = 3.7%

The formula contains a square root. If the stall becomes four times shorter, the best interval is only halved, and so is the sum of stalls and repeated work. The same applies to the number of interruptions. A job on four times as many GPUs, with four times as many interruptions, should save twice as often.

Figure 2 shows the losses against the interval. It uses the exact form of Lecture 1.4 §3, which remains valid when interruptions are so frequent that the simple shares cannot be added any more. Its best interval for the large job is therefore 13.3 minutes instead of 13.6.

**Figure 2.** Stalls dominate on the left and repeated work on the right, while the restarts cost the same at every interval. *Try:* choose the larger job, and then the design in which training continues during the write (§3). *Simplified:* interruptions occur at random with a constant rate. The restart is assumed to take five minutes, and the times of the designs were measured on other jobs.

The derivation in symbols

Let $C$ be the stall, $\tau$ the interval, $M$ the mean time between interruptions, and $R$ the restart. The share of lost time is approximately

$$
\text{loss}(\tau) \;\approx\; \frac{C}{\tau} + \frac{\tau}{2M} + \frac{R}{M} .
$$

The first term decreases with $\tau$, and the second increases. The derivative $-C/\tau^2 + 1/(2M)$ is zero at $\tau=\sqrt{2CM}$. There both terms have the value $\sqrt{C/(2M)}$.

The derivation assumes that all three terms are small. Benoit et al. assume an interval about ten times longer than the stall and the restart [Benoit et al., Young/Daly overview, Section 2.2 The Young/Daly Formula]. For the job on 16,384 GPUs, the interval is less than three times the restart. The sum and the exact form nevertheless agree within half a point, because both times are short compared with the 186 minutes between interruptions. For 131,072 GPUs with one interruption in 23 minutes, the sum gives a loss of 42% at the interval of 4.8 minutes, and the exact form 35%. The sum is too high for two reasons. It applies the share of the stalls to the whole time, and not only to the time in which the job trains, which gives 10% instead of 7%. It also charges a full restart and half an interval for every interruption, even for one that occurs during a restart.

**To remember.** The square root follows from two losses, one that decreases with the interval and one that increases. The formula requires that the time between interruptions is long compared with the interval and the restart.

**To remember.** The best interval is the square root of twice the stall times the time between interruptions. At this interval, stalls and repeated work cost the same.

### An interval that is not the best

In practice, the rate of the interruptions is known only roughly before a run starts (see Lecture 5.1). This matters less than it may seem, because the loss changes slowly near its minimum. An interval of half or of twice the best one increases the sum of stalls and repeated work by a quarter. At three times the best interval, it increases by two thirds.

> **Calculation.** Cost of an interval that is not the best: Stalls and repeated work at r times the best interval, compared with the best: (r + 1/r) ÷ 2; r = 2 or r = 1/2: 1.25; r = 3: 1.67

A measured example is the training of Solar Open, a model of the company Upstage, on 60 servers [Kang et al. 2026a, Section 1.1 Background] with 480 GPUs, reported by the operators of the cluster and their partners. In the first phase, a save took 18 seconds and the interval was 133.5 minutes, whereas 44.9 minutes would have been the best [Kang et al. 2026a, Table 11]. The interval was three times too long. According to the formula, this increases the loss by two thirds, from 1.3% to 2.2%. The report states the same 2.2%, because it uses the same formula.

> **Calculation.** Loss in the first phase: 133.5 min ÷ 44.9 min = 3.0 times the best interval; Expected: (2.97 + 1 ÷ 2.97) ÷ 2 = 1.65 times the lowest loss; Lowest loss: 2 × 18 s ÷ 44.9 min = 1.34%; Reported: 2.20% ÷ 1.34% = 1.65

A measurement supports the second part of the loss. In 23 interruptions, the job lost 0.98 hours on average since the last checkpoint [Kang et al. 2026a, Section 4.2 Checkpoint Save and Recovery: Storage Bottleneck Analysis, ‘Measured lost tim…]. The intervals were between 81 and 199 minutes, so half an interval is 41 to 100 minutes, and the measured mean lies in this range. The agreement is only approximate evidence, because the count also contains stops by the operators shortly after a checkpoint [Kang et al. 2026a, Section 4.2 Checkpoint Save and Recovery: Storage Bottleneck Analysis, ‘4.2.2 Failure Cos…]. The 18 seconds are less certain. They were estimated from the writes to the storage system [Kang et al. 2026a, Section 4.2 Checkpoint Save and Recovery: Storage Bottleneck Analysis, ‘Interval optimiza…], so they measure the writing. The report observes that a save pauses the GPUs [Kang et al. 2026a, Section 4.2 Checkpoint Save and Recovery: Storage Bottleneck Analysis, ‘4.2.1 Training I/…], but not for how long. We infer that the stall may be shorter than 18 seconds, and then the best interval would be shorter as well.

In the last phase, the team saved every 81.5 minutes, and the calculated cost of 1.82% was close to the lowest possible 1.72% [Kang et al. 2026a, Section 4.2 Checkpoint Save and Recovery: Storage Bottleneck Analysis, ‘4.2.2 Failure Cos…].

Two conclusions follow. It is not worthwhile to determine the interval exactly. On the other hand, the interval should be calculated again whenever the job, the stall, or the rate changes considerably, because an interval can be wrong by a factor of three, as in this example.

When the interval is uncertain, a longer one within this flat region puts less load on the storage system. Benoit et al. make the same observation: a small increase in lost time can reduce the data written considerably [Benoit et al., Young/Daly overview, Section 2.4 Extensions].

**Interruptions in bursts.** The formula assumes a constant rate, but interruptions often come in bursts (see Lecture 5.1 §6), and a fixed interval may then not be the best one [Zhu et al. 2025c, 4.3. Determining Checkpoint Intervals]. Suppose that the large job is interrupted every 30 minutes for a day, instead of every 186. With this time, the formula recommends saving every 5.5 minutes instead of every 13.6. A team can therefore calculate the interval from the most recent interruptions during a burst, and return to the longer one when the cause has been removed. A shorter interval limits only the repeated work. Finding the cause remains the more important step.

> **Calculation.** Best interval during the burst: √(2 × 0.5 min × 30 min) = 5.5 min

Research: when the formula is not exact

The formula assumes that an interruption is equally likely at every moment. Besides bursts, three deviations are known.

- **Interruptions are more frequent at the beginning.** Many components fail early or not at all. For such Weibull distributions, saving at a constant interval is not optimal [Benoit et al., Young/Daly overview, Section 2.3 Accuracy]. How far the formula is from the optimum is not known in general, but it seems good enough in many cases [Benoit et al., Young/Daly overview, Section 2.3 Accuracy].
- **The rate is unknown.** It then has to be learnt during the run [Benoit et al., Young/Daly overview, Section 4.1 UnknownMTBF]. A simple rule adjusts the interval so that the time spent on checkpoints equals the expected time of repeated work [Benoit et al., Young/Daly overview, Section 4.1 UnknownMTBF].
- **The job is short.** The formula assumes that an interruption almost certainly happens during the job [Frank et al. (IPDPS), I. INTRODUCTION]. A job that ends after a few hours may never be interrupted, and should save less often. By taking this into account, one study saved up to 40% of the average cost of checkpointing [Frank et al. (IPDPS), VII. CONCLUSION] for single jobs with a medium risk of failure.

If failures are caused by the writing itself, for example by an overloaded file system, the assumption of independence fails [Kokolis et al. 2024, -A Derivations of Expected ETTR], and saving more often may increase the number of interruptions.

**To remember.** The formula is a good first estimate for long jobs with a stable rate. For a short job, or for failures caused by the writing, it recommends too many checkpoints.

**To remember.** An interval within a factor of two of the best one costs little. Calculate it again when the stall, the size of the job, or the rate changes.

## 3. Saving while training continues

**In short.** Training has to stop only while the state is copied, and not while it is written to storage. With this separation and several smaller changes, NVIDIA reports a stall of less than one second instead of about 60. The writing in the background is not free: until it is finished, the job is protected only by the previous checkpoint. Once the stall is short, the restart is the largest remaining loss.

In a simple program, training waits until the checkpoint is stored. By the formula of §2, such a long stall means that the job saves rarely and repeats much work.

### Shortening the stall

The state must not change while it is copied. After the copy, the writing uses the snapshot in host memory, and training can continue. A checkpoint of this kind is called *asynchronous*, and one for which training waits until the end is called *synchronous* or *blocking*.

The training of Nemotron 3 Ultra shows how much this and further changes can achieve. NVIDIA describes them for the stage of reinforcement learning. We group them into three steps.

1.  With synchronous saving, training stood still for about 60 seconds at each checkpoint [NVIDIA et al. 2026b, Section 3.6 Infrastructure, ‘Checkpoint Save Blocking’].
2.  The state was copied to host memory and written in the background. This reduced the stall to 6 to 8 seconds [NVIDIA et al. 2026b, Section 3.6 Infrastructure, ‘Checkpoint Save Blocking’].
3.  Five further changes reduced it to less than one second [NVIDIA et al. 2026b, Section 3.6 Infrastructure, ‘Checkpoint Save Blocking’] together. The copy to the host overlaps with transfers between the GPUs, and the processes that write are kept running [NVIDIA et al. 2026b, Section 3.6 Infrastructure, ‘Checkpoint Save Blocking’] instead of being started for each save. The commit was moved to the background, and the plan of who writes what is calculated once [NVIDIA et al. 2026b, Section 3.6 Infrastructure, ‘Checkpoint Save Blocking’]. Finally, each rank saves only its own part of the optimiser state [NVIDIA et al. 2026b, Section 3.6 Infrastructure, ‘Checkpoint Save Blocking’]. The effect of each single change is not reported.

Even the copy can overlap with training. The weights and the state of the optimiser do not change during the forward and the backward pass, but only in the optimiser step at the end [Maurya et al. 2024, 1. Introduction, ‘Key Insights and Contributions’]. The copy can therefore take place while the next gradients are calculated. The state of the random numbers and the position in the data do change during this time, so the program has to record them at the end of the step, before the next pass begins. The program must only ensure that it is finished before the optimiser step begins. In Beam, a fence before the optimiser step ensures this [Team et al. 2026c, Section 6.7 Fault Recovery, ‘6.7.3 Asynchronous Checkpointing’]. If the copy is not finished in time, training waits at the fence, and this waiting is the remaining stall.

**To remember.** Only the copy requires a state that does not change. Move the writing, the commit, and the planning to the background, and let the copy overlap with the forward and backward pass.

### What the background write still costs

An asynchronous checkpoint can have almost no stall and still take a minute to write. The formula of §2 contains only the stall. With a stall of zero, it would recommend saving continuously, which cannot be correct.

The missing part is the time until the commit. Suppose that a write takes 51 seconds. If the job is interrupted, the last committed checkpoint shows the state at least 51 seconds ago. On average, each interruption therefore destroys 51 seconds of work more than with an immediate write. The interval does not change this amount.

The time of the background write thus reduces the effective training time as much as a restart that is longer by the same time. An approximate form of this statement is known. To estimate the loss for each failure, the developers of ByteCheckpoint add the time of the save, the time of the loading, and half an interval [Wan et al. 2024, Appendix C Average ETTR Calculation]. The authors of GEMINI, a research system for copies in host memory, use the same estimate [Wang et al. 2023 (GEMINI), Section 2.1 Failure Recovery inModel Training].

Our own derivation in the box shows that the two times are exactly equivalent, even if interruptions are frequent. It has two conditions: interruptions occur at a constant rate, and each of them destroys an unfinished write. Two practical rules follow.

- A faster write is worth as much as a restart that is faster by the same number of seconds.
- The best interval is still determined by the stall. But a new checkpoint should begin only after the previous one is committed. The time of the write is therefore the shortest useful interval.

For the job with 419 interruptions in 54 days, a write of 51 seconds costs about six hours in total, or 0.5% of the time.

> **Calculation.** What the background write costs: 51 s × 419 interruptions = 5.9 h of 54 days, or 0.5%; In general: 51 s ÷ 186 min = 0.5%

There are two further costs. The background write uses the network and the processors of the hosts, which can slow down the training steps. In addition, a failure of the training program must not destroy a snapshot that is already in host memory. In Beam, a separate service performs the writing, so a snapshot can be stored completely even if the training job has crashed [Team et al. 2026c, Section 6.7 Fault Recovery, ‘6.7.3 Asynchronous Checkpointing’]. This helps against a crash of the program, but not against the loss of the server.

**To remember.** Measure the stall and the background write separately, the second from the end of the stall to the commit. The stall is paid at every checkpoint, and the background write at every interruption.

### Three designs compared

What would the improvements change for Llama 3 405B? We compare three designs, each at its best interval. The times come from jobs of different size: those of the background write from 8,960 GPUs, and those of the copies in host memory from models with 70 and 256 billion parameters. In addition, we assume a restart of five minutes, and the same save times and the same rate for each GPU in both jobs. The result shows what a shorter stall and a shorter write would change. It is not a prediction, and it does not rank the systems.

1.  **Blocking.** Training stalls for 0.5 minutes, as assumed so far.
2.  **In the background.** For a model of the same size on 8,960 GPUs, ByteDance reports a stall of 0.59 seconds and 51 seconds until the checkpoint was saved [Wan et al. 2024, Table 8]. The 51 seconds include the stall, so the background write takes about 50.
3.  **In host memory.** Each server keeps its state in its own memory and in that of another server, as described in §5. We assume a stall of 0.02 seconds, within the 0.01 to 0.04 seconds measured with ByteRobust, another system of ByteDance [Wan et al. 2025, Table 8], and one training step of about 6 seconds until the copy is complete.

|                                              | Best interval | Training | Stalls | Repeated work | Restarts |
|:---------------------------------------------|--------------:|---------:|-------:|--------------:|---------:|
| **16,384 GPUs,** one interruption in 186 min |               |          |        |               |          |
| Blocking                                     |        13 min |      90% |   3.4% |          3.6% |     2.7% |
| In the background                            |       1.9 min |      96% |   0.5% |          0.9% |     2.7% |
| In host memory                               |          21 s |      97% |   0.1% |          0.1% |     2.7% |
| **131,072 GPUs,** one interruption in 23 min |               |          |        |               |          |
| Blocking                                     |       4.5 min |      65% |   7.2% |          8.4% |    19.4% |
| In the background                            |          50 s |      75% |   0.9% |          4.3% |    19.4% |
| In host memory                               |           7 s |      80% |   0.2% |          0.6% |    19.4% |

Table 2. Share of the time spent in training and in each loss, our calculation with a restart of five minutes. The time of the background write is counted as repeated work. A slowdown of the training steps by the background work is not included. At 131,072 GPUs, the interval of 50 seconds is set by the duration of the write, because only one write runs at a time. The formula of §2 would give 41 seconds.

At 16,384 GPUs, the change from blocking to background writing gains about 5.5 points, and the change to host memory another 1.2 points. After the first change, the restart costs more than stalls and repeated work together.

> **Calculation.** Best interval and loss for the three designs: Exact form of Lecture 1.4 §3, with the write added to the restart, searched over all intervals that are at least as long as one write; 16,384 GPUs, one interruption in 186 min: 13.3 min and 90.4%, 1.9 min and 95.9%, and 21 s and 97.1%; 131,072 GPUs, one interruption in 23 min: 4.5 min and 65.0%, 50 s and 75.4%, and 7 s and 79.8%

At 131,072 GPUs, the restart costs 19% in every design, because it happens about eight times as often. Even a checkpoint without any cost could not reach more than about 81%. With a restart of one minute instead of five, the three designs reach 77%, 90%, and 95%.

> **Calculation.** The same with a restart of one minute: 16,384 GPUs: 92.3%, 98.0%, 99.2%; 131,072 GPUs: 77.2%, 89.6%, 94.8%

A report of Meta allows a comparison. In a job on 32,000 GPUs, only about 3% to 5% of the time was lost [Salpekar et al. 2026, Section 3 Challenge: Scaling to 100K GPUs] by returning to checkpoints. With blocking checkpoints and Meta’s own rate of interruptions, we calculate 11% for this job (see Lecture 1.4 §3). With background writes as in Table 2, also with a restart of five minutes, we obtain about 5%, the upper end of the reported range. With ten minutes, it would be 8%. The design of the checkpoints may therefore explain a part of the difference. The paper does not state the stall, the interval, or the restart of this job, so this remains our inference. The order of the losses is more reliable than their size.

> **Calculation.** The job of Meta with background writes: 32,768 GPUs, assumed 8 in a server: 4,096 servers × 2.3 ÷ 1,000 = 9.4 interruptions a day, or one in 153 min; Exact form with a stall of 0.59 s, a write of 50 s, and a restart of 5 min: at the best interval, 95% training, so 5% is lost; Of this, restarts 3.2%, stalls and repeated work 1.6%

The order of the improvements depends on the size. At 16,384 GPUs, the long stall should be removed first, and then a faster restart gains more than a still faster checkpoint. At 131,072 GPUs, a restart of one minute gains more than the background write, 12 points against 10. Lecture 5.3 explains what a restart consists of.

The calculation in symbols

Let $\tau$ be the training time between two checkpoints, $C$ the stall, $W$ the time of the background write, $R$ the restart, and $M$ the mean time between interruptions. Lecture 1.4 §3 states the effective training time without a background write. With it, we obtain

$$
E = \frac{\tau\, e^{-W/M}}{M\, e^{R/M}\left(e^{(\tau+C)/M}-1\right)} = \frac{\tau}{M\, e^{(R+W)/M}\left(e^{(\tau+C)/M}-1\right)} .
$$

**Derivation.** After a restart, the job runs for a random time that is exponentially distributed with mean $M$. The checkpoint with number $k$ is committed if this time is at least $k(\tau+C)+W$, which has the probability $e^{-(k(\tau+C)+W)/M}$. The sum over all $k$ is the expected number of committed checkpoints, $e^{-W/M}/(e^{(\tau+C)/M}-1)$, and each of them secures the training time $\tau$. The mean time from one successful restart to the next, including restarts that are themselves interrupted, is $M\,e^{R/M}$. The quotient is $E$.

$R$ and $W$ appear only as a sum, and neither influences the best $\tau$. The formula assumes that a crash destroys the unfinished write. If two writes may not overlap, $W$ must also not be longer than the interval. A simulation in `calcs.py` agrees within 0.2 points for five cases.

If a service completes the write in spite of a crash, as in Beam, the additional loss is smaller.

**To remember.** Under the two conditions, the time of the background write and the time of the restart have the same effect on the effective training time.

Measured stalls and save times

| System                                        | Setting                                                                                      |                                                                   Stall |                                                                                                                           Until saved |
|:----------------------------------------------|:---------------------------------------------------------------------------------------------|------------------------------------------------------------------------:|--------------------------------------------------------------------------------------------------------------------------------------:|
| ByteCheckpoint (Wan et al. 2024)              | text model, 405 billion parameters, 8,960 GPUs                                               |                                                                  0.59 s |                                                                                                                                  51 s |
| Earlier system at ByteDance (Wan et al. 2024) | model with 175 billion parameters, 4,096 GPUs                                                |                                                              not stated |                                                                   200 s [Wan et al. 2024, Section 2.3 LFM Checkpointing Requirements] |
| LongCat-Flash (Team et al. 2025f)             | pretraining on tens of thousands of accelerators [Team et al. 2025f, Section 1 Introduction] | 2 to 4 s [Team et al. 2025f, Section 5.4 Reliability and Observability] |                                                                                                                            not stated |
| Nemotron 3 Ultra (NVIDIA et al. 2026b)        | reinforcement learning                                                                       |                                                               below 1 s |                                                                                                                            not stated |
| Solar Open (Kang et al. 2026a)                | three phases, 480 GPUs                                                                       |                                                            not measured | 18 to 32 s, estimated [Kang et al. 2026a, Section 4.2 Checkpoint Save and Recovery: Storage Bottleneck Analysis, ‘4.2.2 Failure Cos…] |

The authors of DataStates-LLM measured checkpoints up to 48 times faster [Maurya et al. 2024, Abstract] than with synchronous saving, on at most 512 GPUs [Maurya et al. 2024, 6.1. Experimental Setup, ‘Software’]. Compared with systems that were already asynchronous, the advantage was between 1.8 and 4.7 times, and for a smaller model the advantage over synchronous saving was only 2.8 times [Maurya et al. 2024, 6.4. Performance Results, ‘Fixed LLM Model Size with Increasing Data Parallelism’]. In another test, with the smaller of two models, the rate at which checkpoints were written decreased when checkpoints became more frequent, because the storage could not keep up [Maurya et al. 2024, 6.4. Performance Results, ‘Increasing Checkpointing Frequency’].

**To remember.** A factor of improvement has no meaning without the system it was compared with. Compare the stall and the time until saved, in seconds.

**To remember.** Compare the cost of the stall with that of the restart, and reduce the larger one first. As soon as checkpoints are cheap, the restart limits the effective training time.

## 4. Writing and reading at full size

**In short.** At full size, thousands of servers write their parts at the same moment. Copies of the same part should be written only once, and the work should be spread evenly, because the slowest server decides when the checkpoint is committed. The storage system has to accept a short burst, and its average load says little. Small parts, such as the state of the data loader, can delay the checkpoint more than the weights.

In §1, four servers wrote to one storage system, and the slowest of them determined the end. With 2,048 servers this is the normal case, because in such a large group some server is always slow.

### Who writes which part

Large jobs train several copies of the model in parallel, each on different data (data parallelism, see Lecture 4.1). The weights are identical in all copies [Wan et al. 2024, Section 4.1 Optimized Plan Generation]. If every server saved everything that it holds, the same weights would be stored many times. The servers therefore agree on a plan that assigns each part to exactly one writer.

In the simplest plan, the first copy of the model writes all weights. ByteCheckpoint’s authors found that this distributes the work unevenly [Wan et al. 2024, Section 4.1 Optimized Plan Generation], since the servers of the first copy write much and the others little. A better plan gives a similar number of bytes to each server. If the state of the optimiser is divided over the copies (see Lecture 4.1 §3), each server simply writes its own part.

In the ideal case, each of the 2,048 servers writes 2.8 GB. If the checkpoint is to be stored after 51 seconds, as in the measured system of §3, a server needs only 54 MB per second, which a single disk can deliver. The storage system, however, has to accept 111 GB per second from all servers together.

**To remember.** Write each part once, and give every server a similar number of bytes. One overloaded writer delays the commit for all.

### All servers write at once

The writes are not spread over time. A storage system receives nothing for minutes, and then data from all servers within the same second. Meta describes this for Llama 3 as a major challenge: the bursts saturate the storage network for short periods [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.1 Training Infrastructure’].

In the calculation above, a save requires 111 GB per second. With a save every 13.6 minutes, as for blocking checkpoints, the average is only 7 GB per second, and a storage system chosen by it would be 16 times too slow for the burst. Even with the 1.9 minutes of §3, the average of 50 GB per second is less than half of what is required. Lecture 5.5 explains how a storage system is sized. The one for Llama 3 supports 2 TB per second continuously and up to 7 TB per second [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.1 Training Infrastructure’]. At 2 TB per second, this checkpoint would be written in about three seconds.

> **Calculation.** Rate of one save: 5.67 TB ÷ 51 s = 111 GB/s; For each of 2,048 servers: 2.77 GB ÷ 51 s = 54 MB/s; Blocking design, average over 13.6 min: 7 GB/s, and 111 ÷ 7 = 16; Background design, average over 1.9 min: 50 GB/s, and 111 ÷ 50 = 2.2

The peak rate of the storage system is not a sufficient criterion either. On the cluster of Solar Open, the checkpoints were written with only 16% of the maximum rate, averaged over 30 seconds [Kang et al. 2026a, Section 4.2 Checkpoint Save and Recovery: Storage Bottleneck Analysis, ‘Bandwidth utiliza…]. The true peak may have been higher, because a save hardly lasted longer than one such sample. Nevertheless, a single request took about two seconds, and it spent 93% of this time waiting in a queue [Kang et al. 2026a, Section 4.2 Checkpoint Save and Recovery: Storage Bottleneck Analysis, ‘4.2.5 NFS/RPC Req…]. The authors explain the queue by large requests that many servers send at the same time [Kang et al. 2026a, Section 4.2 Checkpoint Save and Recovery: Storage Bottleneck Analysis, ‘4.2.5 NFS/RPC Req…]. Their data cannot show where on the path from the server to the disk the queue forms [Kang et al. 2026a, Section 4.2 Checkpoint Save and Recovery: Storage Bottleneck Analysis, ‘Bandwidth utiliza…].

A small test may not reveal such an effect. On the same cluster, a different storage problem appeared at the full 60 servers and not in tests with two to four [Kang et al. 2026a, Abstract]. It concerned the reading at the start of a job. A team should therefore measure one save and one restart at full size before the run begins.

**To remember.** A storage system for checkpoints has to handle a short burst from all servers. Test it at full size, because a test with a few servers may not reveal its limits.

### Small parts that delay everything

A checkpoint is committed when its last part is complete, and the last part is not always the largest.

**The data loader.** In a training job at ByteDance with long multimodal inputs, saving the state of the data loader took between 6 and 20 minutes, and the slowest rank delayed the whole job [Xue et al. 2026 (MegaScale-Omni), Section 7.4 Hyper-Scale Training Experience, ‘Data Loader Problems’]. After the state was prepared in advance and copied in the background, about 0.8 seconds [Xue et al. 2026 (MegaScale-Omni), Section 7.4 Hyper-Scale Training Experience, ‘Data Loader Problems’] remained.

**The plan.** The calculation of who writes what took 62 seconds for a model with 405 billion parameters on 8,960 GPUs [Wan et al. 2024, Section 4.1 Optimized Plan Generation]. This is longer than the entire write. The plan changes only if the job is divided differently, so it can be calculated once and stored.

**The agreement.** On about 10,000 GPUs, the final waiting of all workers for each other took about 20 seconds each time [Wan et al. 2024, Appendix B Efficient Integrity Guarantee]. It can also take place in the background.

In all three cases, the delay did not come from writing the weights. A measurement of the bytes per second would not have shown the cause. It is found if the program records the duration of each part separately: the plan, the copy, the write, the data loader, and the commit.

Loading the checkpoint again

At a restart, all servers read at the same time, and they read more than was written. The weights were stored once, but every copy of the model needs them. In the system of §3, saving took 51 seconds and loading 129 seconds [Wan et al. 2024, Table 8]. On the cluster of Solar Open, a restart needed about half an hour to load the checkpoint and the training data [Kang et al. 2026a, Section 4.2 Checkpoint Save and Recovery: Storage Bottleneck Analysis, ‘4.2.3 Restart Loa…].

Lecture 0.2 §6 calculates such a restart. A common remedy is described there: a few servers read the data and distribute them over the fast network of the job. In Beam, a subset of the ranks reads the checkpoint and sends it to the others [Team et al. 2026c, Section 6.7 Fault Recovery, ‘6.7.6 Trainer Recovery and Restart Optimization’].

**To remember.** The load of a restart is a burst of reading, and it is larger than the burst of writing. It belongs to the duration of the restart, and not to the stall.

**To remember.** Record the time of each part of a save. The largest part is not always the slowest.

## 5. Copies in the memory of other servers

**In short.** A checkpoint can be kept in the memory of the servers themselves, with a second copy in another server. This is much faster than a remote storage system, and it is sufficient for a restart after the failure of a single server. The copy must be in a server that does not fail for the same reason as the first. Checkpoints in the storage system remain necessary, but they can be made less often.

The background write of §3 took about 50 seconds, because the data went to a remote storage system. With copies in the memory of other servers, a checkpoint can be complete within about one training step.

### Host memory as the first store

After the copy of §1, the snapshot is already in the memory of the host. If only the training program crashes, it can be loaded again from there. If the server fails, however, this copy is lost. The system therefore also sends the snapshot to the memory of a second server. Now the state survives the loss of any single server.

**Is there enough memory?** A server holds its own part of 2.8 GB and the copy of another server. The last complete checkpoint has to be kept while the next one is written, so the space is needed twice, in total about 11 GB. Servers of this kind typically have hundreds of gigabytes of host memory or more, so this is a small part.

> **Calculation.** Host memory for the copies: Own part and one copy of another server: 2 × 2.77 GB = 5.5 GB; Twice, because the last complete one is kept while the next is written: 11 GB

**Is it fast enough?** Each GPU sends 346 MB. Over a link of 50 GB per second, this takes 7 ms, compared with a training step of about 6 seconds. The real time is longer, because the copy to the host and the traffic of the training step use the same resources. The calculation shows only that the network is not the limit.

> **Calculation.** Time to send a copy: 346 MB for each GPU ÷ 50 GB/s = 7 ms; 50 GB/s is a link of 400 Gbit/s

Training uses the network in bursts, with pauses between them. The systems send the copies during these pauses [Wan et al. 2025, 6.3. Over-Eviction-Aware Checkpointing], so that the training steps are hardly slowed down.

Such a checkpoint also needs a commit. The restart may use only a step for which all servers have a complete copy. If one server had received step 3,000 only partly, all servers must return to the step before. Therefore the previous checkpoint is kept until the new one is complete everywhere.

**To remember.** A copy in the memory of another server is complete within about one step and survives the loss of a single server. It is lost when both servers fail.

### Which servers hold the copies

If two servers fail at the same time, the checkpoint is lost only if one of them holds the copy of the other. The choice of the partner therefore matters.

For independent failures, the chance is small. In a job with 16 servers that form eight pairs, a second failed server is the partner of the first in 1 of 15 cases. The checkpoint survives in 93.3% of the cases [Wang et al. 2023 (GEMINI), Challenge \#1], as the authors of GEMINI calculate. In a larger job, the chance is even better.

But failures at the same time are often not independent. Servers in the same rack share the power supply and the network switch, and they can fail together, although rarely [Han et al. 2026, 1. Introduction]. If the partner is in the same rack, both copies are then lost with certainty. A group of machines that can fail for one common reason is called a *failure domain*, and the two copies have to be in different ones. Figure 3 shows the difference.

> **Calculation.** Chance that both copies are lost: Two independent failures: the partner is 1 of the 15 others = 6.7%, wherever the copies are; A whole rack fails: 100% with the partners in this rack, 0% with the partners in another one

**Figure 3.** Two failed servers rarely destroy both copies, but a failed rack always does if the partners are in the same rack. *Try:* let a whole rack fail, and then change the place of the copies to another rack. *Simplified:* 16 servers in four racks, and all servers that fail do so at the same moment.

The software can create a failure domain as well. After a fault, the operators may not know which server caused it, and remove a whole group that computed together [Wan et al. 2025, 6.3. Over-Eviction-Aware Checkpointing]. ByteRobust therefore places the copies outside this group [Wan et al. 2025, 6.3. Over-Eviction-Aware Checkpointing]. Their memory would otherwise be removed together with the servers, although it was intact.

**To remember.** Place the second copy where it does not share a rack, a power supply, or a decision to remove servers with the first.

### What remains for the storage system

Copies in host memory do not replace the storage system, for three reasons.

- **The whole job can disappear.** A power failure, or a planned stop, ends all servers at the same time.
- **Older states are needed.** Host memory contains only the last one or two checkpoints. If an error is found after a day, they are useless (§7).
- **Others need the checkpoint.** Evaluation and later stages of training read it from the storage system (see Lecture 0.2 §4).

GEMINI therefore uses host memory only for the restart after a failure, and the storage system for all other purposes [Wang et al. 2023 (GEMINI), Section 2.3 The Opportunity and Challenges]. The storage system then receives a checkpoint every hour, for example, instead of every few minutes.

At 16,384 GPUs, Table 2 showed a gain of only about one point compared with a good background write. The effort is more worthwhile for larger jobs, for slow storage systems, and if the restart also becomes faster because the state is loaded from host memory.

Two systems and their measurements

**GEMINI** (2023) was tested with 16 servers of eight A100 GPUs. For a model with 100 billion parameters, a step took 62 seconds and a checkpoint less than 3 seconds [Wang et al. 2023 (GEMINI), Failure recovery in large model training]. The checkpoint could therefore be made at every step. The authors state that recovery was more than 13 times faster without a loss of training throughput [Wang et al. 2023 (GEMINI), Section 1 Introduction]. The comparison was made with checkpoints in a remote storage system.

**ByteRobust** (2025) is used in production at ByteDance. With a checkpoint at every step, training lost less than 0.9% of its throughput [Wan et al. 2025, 1. Introduction]. With the blocking save of Megatron-LM at every step, only about 40% of the throughput remained [Wan et al. 2025, Table 8]. Saving at every step is unsuitable for a blocking design, so the comparison shows the cost of a single save rather than the gain in a real job.

**Copies on three levels.** TierCheck keeps the most recent state in the memory of the server itself, a copy in the memory of a neighbour, and another in the remote storage for the failure of a whole rack [Han et al. 2026, 1. Introduction]. It was tested with 16 GPUs [Han et al. 2026, 5.1. Experimental Setup].

**To remember.** One company has measured checkpoints at every step on a production cluster. The published speed-ups depend on what they are compared with.

Research: sending or storing less

Four proposals reduce the amount of data. None of them has been reported from a large production run in the sources read here.

- **Calculate the state a second time.** If a server outside the job receives the same gradients, it can perform the same optimiser steps and always has the current state. In data-parallel training, all information for a checkpoint is already in the network as gradients [Bhardwaj et al. (Checkmate), Abstract], as the authors of Checkmate write. It was tested with 12 training servers [Bhardwaj et al. (Checkmate), Section 1 Introduction], and jobs with a divided optimiser state remain future work [Bhardwaj et al. (Checkmate), Section 8 Discussion].
- **Save a part of the experts at each step.** In a model with a mixture of experts, MoEvement saves a different group of experts in each step [Gandhi and Kozyrakis 2024, Abstract], and calculates the missing steps again after a failure. The results for thousands of GPUs come from a simulator [Gandhi and Kozyrakis 2024, Section 5.4 MoEvement Scalability].
- **Predict the lost state.** CPSR estimates the state before the failure from earlier checkpoints, and relies on training to correct the error by itself [Wang et al. (CPSR), Rehabilitating over Recomputing: A Novel Failure Recovery Method for Large Model Training]. The continued run is then no longer the same as an uninterrupted one.
- **Save the whole process.** CRIUgpu saves the state of the CPU and the GPU together [Stoyanov et al. 2025, Introduction] without any change to the program, on a single server [Stoyanov et al. 2025, Multi-GPU Checkpoints].

**To remember.** These methods reduce the cost of a checkpoint further. According to §3, this gains little as long as the restart dominates.

**To remember.** Use host memory for the frequent checkpoints that serve a fast restart, and the storage system for the rarer ones that have to survive everything else.

## 6. Loading into another layout

**In short.** After an interruption, a job may continue on a different number of GPUs. Its checkpoint then has to be divided in another way. This is possible if the manifest states, for each stored piece, to which part of the whole tensor it belongs. The state of the data loader and the random numbers have to be divided again as well.

A job does not always restart in the same form. Broken servers are removed, or the number of available GPUs changes [Wan et al. 2024, Section 1 Introduction]. The next stage of training often uses fewer GPUs as well. Changing the division of a checkpoint is called resharding.

**An example.** A matrix of weights has 12 columns. Four GPUs hold three columns each, and each writes them into its own file. After an interruption, only three GPUs are available, and each has to hold four columns.

| New GPU | Needs columns | Reads from file 1 (1 to 3) | File 2 (4 to 6) | File 3 (7 to 9) | File 4 (10 to 12) |
|:--------|:--------------|:---------------------------|:----------------|:----------------|:------------------|
| 1       | 1 to 4        | 1, 2, 3                    | 4               |                 |                   |
| 2       | 5 to 8        |                            | 5, 6            | 7, 8            |                   |
| 3       | 9 to 12       |                            |                 | 9               | 10, 11, 12        |

Table 3. Three GPUs load a matrix that four GPUs have saved.

If the files contained only numbers and the rule “file 1 belongs to GPU 1”, the new job could not use them. It needs a description of the whole. For each piece, the manifest therefore records the name of the matrix, the full size, and the position of the piece in it. Then each new GPU can calculate which parts of which files it needs, and reads only those.

In such a checkpoint, the stored form does not depend on the division of the job that wrote it [Wan et al. 2024, Section 1 Introduction]. No separate conversion is necessary. The library of PyTorch also divides the state anew while it is loaded [PyTorch 2.16 distributed checkpoint, Distributed Checkpoint - torch.distributed.checkpoint]. Lecture 0.2 §4 describes the formats, and §7 there the conversions that remain between different programs.

Two smaller parts of the state need attention. The data loaders of four GPUs have read four parts of the data, and three loaders have to continue so that no document is lost and none is read twice [Wan et al. 2024, Section 3.3 Checkpoint Resharding Workflow]. The states of the random number generators cannot be divided in a meaningful way. A job that continues with another number of GPUs is therefore a valid continuation, but usually not the same in every bit (see Lecture 1.4 §6).

Loading in another division can take much longer. In one test with ByteCheckpoint, it took 84 seconds in the same division and 116 in another [Wan et al. 2024, Table 4], but in a second test 72 and 401 seconds [Wan et al. 2024, Table 4]. For the weights and the optimiser state alone, the second test took only 49 and 62 seconds [Wan et al. 2024, Table 4]. We infer that the state of the data loader caused most of the delay. If a job is to continue on fewer servers automatically, this case has to be tested and its duration included in the plan.

**To remember.** Store with each piece its position in the whole tensor. Then a checkpoint can be loaded by a job of any size, and the size of the job may change after an interruption.

## 7. Which checkpoints to keep

**In short.** For a normal restart, the newest checkpoint is sufficient. If an error is discovered late, the newest checkpoints already contain it, and an older one is needed. Keeping everything would require tens of petabytes for a large run. A job should therefore keep the last few checkpoints and, in addition, a sparse series of older ones.

Up to now, only the last committed checkpoint was needed. This is correct as long as every interruption is noticed immediately.

Some errors are noticed late. A chip may compute wrong values without a message, or a mistake in the data may become visible only when the loss rises. All checkpoints between the error and its discovery then contain its effects. The job has to return to a checkpoint from before the error, and to repeat everything since then. Lecture 5.4 explains how the last correct checkpoint is found. Here the question is only whether it still exists.

**Keeping everything is too expensive.** With a checkpoint every 15 minutes, the 54 days of Llama 3 that Meta evaluated would produce 5,184 checkpoints of 5.7 TB, or 29 PB in total. This is about an eighth of the 240 PB of storage [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.1 Training Infrastructure’] that Meta reports for this training. With an interval of 1.9 minutes, as in §3, the checkpoints would need almost the whole storage.

> **Calculation.** Storage if every checkpoint is kept: 54 days × 24 h × 4 an hour = 5,184 checkpoints; × 5.67 TB = 29.4 PB; With one every 1.9 min: 232 PB

**Two kinds of checkpoints.** The job could keep only the last three and one for each day. After 54 days, these are 57 checkpoints with 323 TB, about 1% of the full amount.

> **Calculation.** Storage with two kinds of checkpoints: The last three, and one a day for 54 days: 57 checkpoints; 57 × 5.67 TB = 323 TB, or 1.1% of 29.4 PB

The two kinds have different purposes. The last three serve the restart. More than one is useful, because the newest might be unreadable. The daily ones serve the late discovery of an error. With one checkpoint each day, the job loses at most one additional day compared with an ideal choice.

OLMo-core contains this distinction as a setting. *Permanent* checkpoints are saved at a fixed interval and kept. *Ephemeral* ones, saved more often, “are removed each time a new checkpoint is saved” [OLMo-core, checkpointer callback, ¶14].

Other teams keep more. At ByteDance, all checkpoints must be preserved, so that later results can be traced [Wan et al. 2024, Section 5.1 Storage Support]. Older ones are moved from fast SSDs to cheaper hard disks [Wan et al. 2024, Section 5.1 Storage Support]. On the cluster of Solar Open, 523 checkpoints were counted in 55 days [Kang et al. 2026a, Section 4.2 Checkpoint Save and Recovery: Storage Bottleneck Analysis, ‘4.2.1 Training I/…], and the used storage grew from 450 to 963 TB [Kang et al. 2026a, Table 12]. Lecture 9.1 §5 calculates which checkpoints are needed to answer later questions about a result.

The daily checkpoints also need a record of what was known about them: the step, the loss, and the results of the tests that were passed. Without this, someone who looks for the last correct state has to load and test one after the other.

Research: the best interval with errors found late

Suppose that a check is performed just before each checkpoint, and that it finds every wrong state. Then each saved checkpoint is known to be correct [Benoit et al., Young/Daly overview, Section 5.2 Optimal Period for Silent Errors].

An interruption destroys on average half an interval. A silent error, however, is found only at the end of the interval [Benoit et al., Young/Daly overview, Section 5.2 Optimal Period for Silent Errors], so it destroys the whole interval. Let $C$ now be the time of the checkpoint and the check together, $a$ the rate of interruptions, and $b$ the rate of silent errors. The loss and the best interval are

$$
\frac{C}{\tau} + \frac{a\,\tau}{2} + b\,\tau , \qquad \tau = \sqrt{\frac{2C}{a+2b}} .
$$

If both occur equally often, the best interval is 58% of the one without silent errors, for the same $C$. The time of the check increases $C$ and lengthens the interval again. In practice, no check finds every error, and the rate of silent errors is hardly known (see Lecture 5.4). The formula therefore shows a direction and not a value: silent errors justify shorter intervals only if they are checked for at every checkpoint.

> **Calculation.** Interval with errors found late: Interruptions: rate a. Silent errors: rate b, found by a check before each checkpoint; Loss: C/τ + a·τ/2 + b·τ, smallest at τ = √(2C ÷ (a + 2b)); With b = a: √(1/3) = 58% of the interval without silent errors, for the same C; If the check takes as long as the checkpoint, C doubles: √(2/3) = 82% of the interval without check and silent errors

**To remember.** With a check before each checkpoint, a silent error counts twice as much as an interruption. Without a check, a shorter interval does not help against it.

**To remember.** Keep the last few checkpoints for the restart, and a sparse series of older ones for errors that are found late.

## 8. A checkpoint policy for one job

**In short.** A policy states what is saved, how often, where, how long it is kept, and what is tested before the run. It follows from the size of the state, the measured stall and save time, and the expected number of interruptions. During the run, the measured loss is compared with the plan. If a job loses much more than half an interval for each interruption, the planned interval does not explain the loss.

The following example applies all sections to the job that Lecture 5.1 §8 plans. Its circumstances are invented, and the rate of interruptions is the measured one of Llama 3.

### From the state to the policy

A team trains a model with 70 billion parameters for 30 days on 4,096 GPUs, or 512 servers. Its storage system gives the job 20 GB per second.

**1. Size and time of the write.** The checkpoint has a size of 980 GB, or 1.9 GB for each server. The write takes 49 seconds. In a test at full size, the stall was 2 seconds.

> **Calculation.** Size, share, and duration of the write: 70 billion × 14 bytes = 980 GB; 980 GB ÷ 512 servers = 1.9 GB; 980 GB ÷ 20 GB/s = 49 s

**2. Interval.** With 20 interruptions for each million GPU-hours, one is expected every 12 hours. The best interval is then 7 minutes. The team chooses 10 minutes, because this reduces the data written by almost a third and costs almost nothing.

> **Calculation.** Best interval for the plan: 1 million ÷ (20 × 4,096 GPUs) = 12.2 h between interruptions; √(2 × 2 s × 43,945 s) = 419 s, or 7 min

**3. Expected loss.** At 10 minutes, stalls, repeated work, and the background write cost together about 1.1% of the time, as at 7 minutes. At 30 minutes they would cost twice as much. The restart, planned with 10 minutes, costs another 1.4%. An even better checkpoint would therefore gain at most one per cent.

> **Calculation.** Loss for three intervals: stalls, repeated work, and write: 7 min: 0.48% + 0.48% + 0.11% = 1.1%; 10 min: 0.33% + 0.68% + 0.11% = 1.1%; 30 min: 0.11% + 2.05% + 0.11% = 2.3%; Restart of 10 min: 10 ÷ 732 = 1.4%

**4. Place.** All checkpoints go to the storage system. Copies in host memory are not worthwhile here, because a write of 49 seconds is already short compared with 12 hours. A job of ten times the size would have to decide this again.

**5. What is kept.** The last three checkpoints, and one of each day. This requires 32 TB.

> **Calculation.** Storage for the plan: Every 10 min: 144 a day × 0.98 TB = 141 TB written each day; Kept: 3 + 30 checkpoints = 32 TB

**6. Tests before the run.** The team stops a test job during a write and verifies that the restart ignores the incomplete checkpoint and loads the previous one. It compares the loss after the restart with that of an uninterrupted job, and it loads one checkpoint on fewer servers.

**7. Monitoring.** For each save, the job records the stall, the time until the commit, and the slowest server. A message is sent if no checkpoint has been committed for 20 minutes. This matters because training continues without visible change when the background write fails.

In the second week, the time until the commit rises from 49 seconds to 4 minutes, while the stall remains at 2 seconds. Other jobs have started to use the same storage. The team estimates the effect before it acts. Each interruption now costs 191 seconds more, which is 0.4% of the time. This is acceptable. But the write now occupies 40% of the interval, and if it became longer than 10 minutes, the next checkpoint would have to wait. The team reserves a part of the storage rate for the job, and leaves the interval as it is.

> **Calculation.** Effect of the slower store: 980 GB ÷ 240 s = 4.1 GB/s instead of 20 GB/s; 191 s more for each interruption ÷ 732 min = 0.4%

**To remember.** Calculate the size, the save time, the interval, and the loss, in this order. Then test a failure during a write, and monitor the time since the last commit.

### When the interval does not explain the loss

The report on Beam shows how a comparison of the plan with the run is used. The model was trained for 21.9 days, and the job was restarted 103 times [Team et al. 2026c, Section 6.6 Goodput, ‘Tracking Interruptions and Retained Progress’]. It saved a checkpoint every 250 steps [Team et al. 2026c, Section 6.7 Fault Recovery, ‘6.7.3 Asynchronous Checkpointing’], which we calculate as about every 13 minutes. If this interval applied to the whole run, an interruption should destroy 6 to 7 minutes of work on average.

In fact, 12.0% of the time was lost in steps that were later discarded [Reflection 2026, Beam 2.0 post, 92.4% goodput with agentic system monitoring]. This corresponds to 37 minutes for each restart, almost six times the expected value. At this interval, saving more often could have avoided only a small part of the loss.

> **Calculation.** Lost progress of Beam: Steps: 23.8 trillion tokens ÷ (178.53 billion ÷ 3,547) = 473,000; Seconds for each step: 77.0% × 21.9 days ÷ 473,000 = 3.1 s, so 250 steps take 13 min; 12.0% × 21.9 days = 63 h, ÷ 103 recoveries = 37 min for each

What explains the rest? Two explanations are possible. The checkpoints may at first have been further apart, because their frequency was adjusted among other repairs before the last fifth of the steps [Team et al. 2026c, Section 6.6 Goodput, ‘Tracking Interruptions and Retained Progress’]. Or the job sometimes returned further than to the last checkpoint. The team also reports nine *rewinds* [Reflection 2026, Beam 2.0 post, 92.4% goodput with agentic system monitoring]. The term is not defined, and we understand it as a deliberate return to an older checkpoint. If the nine rewinds explain the entire remainder, each of them discarded about six hours. This is our inference. The report gives neither the distribution of the losses nor the earlier interval.

> **Calculation.** If the nine rewinds explain the rest: 63 h − 103 × 6.4 min = 52 h; ÷ 9 = 5.8 h for each rewind

For the successor Beam 2.0, the team made training repeatable, so that a suspicious step could be calculated again. The lost progress fell to 2.3%, without any rewind [Reflection 2026, Beam 2.0 post, 92.4% goodput with agentic system monitoring]. Several things were changed at once, so the effect of each is not known.

In any job, divide the lost progress by the number of interruptions. If the result is about half an interval plus the time until the commit, checkpointing works as planned. If it is much larger, look for checkpoints that failed to commit, for a longer interval than planned, and for errors that were found late.

Checkpoints in reported runs

| Run                                               | Checkpoint                                                                                                                            | Interruptions and restart                                                                                                                                                                                                                                          | Result                                                                                           |
|:--------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------|
| LongCat-Flash (Team et al. 2025f)                 | asynchronous, stall 2 to 4 s [Team et al. 2025f, Section 5.4 Reliability and Observability]                                           | 20 faults, restart below 10 min [Team et al. 2025f, Section 5.4 Reliability and Observability]                                                                                                                                                                     | 98.48% of the time                                                                               |
| Beam (Team et al. 2026c)                          | every 250 steps, 7.7 TB, cost called “negligible” [Team et al. 2026c, Section 6.7 Fault Recovery, ‘6.7.3 Asynchronous Checkpointing’] | 103 restarts, median 9.7 min [Team et al. 2026c, Section 6.6 Goodput, ‘Tracking Interruptions and Retained Progress’] to the first step, about an hour [Team et al. 2026c, Section 6.6 Goodput, ‘Tracking Interruptions and Retained Progress’] to the usual speed | 77.0% of the time [Team et al. 2026c, Table 26]                                                  |
| Beam 2.0 (Reflection 2026, Beam 2.0 post)         | not stated                                                                                                                            | 195 stops of the job [Reflection 2026, Beam 2.0 post, 92.4% goodput with agentic system monitoring], median restart 6.3 min [Reflection 2026, Beam 2.0 post, 92.4% goodput with agentic system monitoring]                                                         | 92.4% of the time [Reflection 2026, Beam 2.0 post, 92.4% goodput with agentic system monitoring] |
| Job on 32,000 GPUs at Meta (Salpekar et al. 2026) | not stated                                                                                                                            | 2.3 interruptions for 1,000 servers and day [Salpekar et al. 2026, Section 2.2 Hardware Reliability]                                                                                                                                                               | 95 to 97% of the time [Salpekar et al. 2026, Section 2.2 Hardware Reliability]                   |

The last column is defined differently in each report, so the rows cannot be ranked. The values of LongCat allow an estimate. The run took at most 30 days [Team et al. 2025f, Section 1 Introduction]. The missing 1.52% are then at most 33 minutes for each of the 20 faults. This includes the restart and the repeated work.

> **Calculation.** Loss of LongCat-Flash for each fault: 30 days × 24 h × 1.52% = 10.9 h; 10.9 h ÷ 20 faults = 33 min

**To remember.** No report in the table gives the stall, the time until the commit, the interval, and the restart together. Ask for all four when you compare two systems.

**To remember.** If the lost progress is much larger than half an interval for each interruption, first verify that the planned interval was kept. Then look for returns to older checkpoints, which a shorter interval would not prevent.

## 9. Summary

**In short.** A checkpoint is copied, written, and committed. Its stall is paid at every save, and the time of the background write at every interruption. The best interval follows from the stall and the time between interruptions. When saving has become cheap, the restart limits the job.

**What the example has shown.** We calculated the checkpoint of Llama 3 405B with 5.7 TB. If training stalls for half a minute at each save, the best interval is 13.6 minutes, and the job trains for 90% of the time. Writing in the background raises this to about 96%, and copies in host memory to 97%. For a job eight times as large, the same steps lead from 65% to 75% and 80%, because the restart, which we assume to take five minutes, costs 19% in each case.

**What to remember.**

1.  A training checkpoint needs about 14 bytes for each parameter, that is, 1 TB for 70 billion.
2.  A checkpoint is valid only after the commit. The marker is written last, into a new or emptied folder, and the previous checkpoint is never overwritten.
3.  The best interval is √(2 × stall × time between interruptions). An error of a factor of two costs little.
4.  By our calculation, the background write, up to the commit, costs as much as a restart that is longer by the same time.
5.  The slowest server decides when a checkpoint is complete. Test the save at full size.
6.  A second copy belongs in a place that does not fail together with the first.
7.  A complete checkpoint can still be wrong. Keep older ones, and test the restart.

**What will last.** The order of copy, write, and commit, the square root in the interval, and the separation of the stall from the time until the commit do not depend on a chip or a program. The measured seconds, the sizes of the storage systems, and the names of the programs will soon be out of date.

**To remember.** Four numbers describe the checkpoints of a job: the size, the stall, the time until the commit, and the interval. Together with the restart, they determine how much time is lost.

## 10. Open questions

**In short.** Four questions remain open in the sources read here. They concern the complete costs of one very large run, the frequency of unusable checkpoints, the benefit of host memory at full size, and the interval for errors that nobody has noticed.

- **What does checkpointing cost in one very large run?** No report states the interval, the stall, the time until the commit, and the restart together. The comparison in §3 therefore combines several systems. *An answer would be* a table with these four values and the number of interruptions for one run.
- **How often is a checkpoint incomplete or unreadable?** All systems protect themselves against this case, and none of the sources read here states how often it happens. *An answer would be* a count over a year, with the cause.
- **When are copies in host memory better than a good background write?** Two sources read here do compare them, on small clusters: the authors of TierCheck with 16 GPUs [Han et al. 2026, 5.1. Experimental Setup], and those of Checkmate with 12 training servers [Bhardwaj et al. (Checkmate), Section 1 Introduction]. Both groups use them as baselines for a third design of their own. *An answer would be* a test on the same large job with the same failures.
- **How often should a job save against errors that are found late?** The formula in §7 requires the rate of silent errors and a check that finds them. Neither is known well (see Lecture 5.4). *An answer would be* the time between occurrence and discovery for a large number of such errors.

**To remember.** The best interval for a constant rate is known. What is missing are complete measurements from large runs.

## 11. Check yourself

**In short.** Eight questions, two for each of four abilities: explain, estimate, diagnose, and decide. All of them can be answered from the open text.

**Explain.**

1.  A folder contains all files of a checkpoint with the correct names, and no marker. Why must the program not use it, although it might be complete?
2.  A checkpoint has a stall of zero and is written in the background for two minutes. What does it still cost, and when?

**Estimate.**

3.  A model with 8 billion parameters is trained on 1,024 GPUs. Assume 20 interruptions for each million GPU-hours and a stall of 3 seconds. How large is a checkpoint, what is the best interval, and what share of the time do stalls and repeated work cost?
4.  A checkpoint of a model with 1,000 billion parameters has to be written in the background to a storage system that accepts 300 GB per second. How long does this take? What is the shortest useful interval?

**Diagnose.**

5.  After a restart, a job loads its newest checkpoint without an error message. The loss is much higher than before the interruption. Name two possible causes and a test for each.
6.  The stall is 1 second, the storage system is hardly loaded, and the time until the commit has risen from 50 seconds to 10 minutes. Where do you look first?

**Decide.**

7.  A job is interrupted once a day, and its restart takes 40 minutes. The checkpoint stalls it for 5 seconds. A colleague proposes a month of work to reduce the stall to 0.1 seconds. What do you recommend?
8.  The storage budget allows 40 checkpoints for a run of 60 days. Which ones do you keep?

Answers

1.  The program cannot know whether every server finished its write. A file can be too short or still contain old data, although its name is correct. Only the marker, written after all servers have reported, shows that the checkpoint is complete (§1).
2.  It costs time at each interruption, and not at each save. Until the commit, only the previous checkpoint can be used, so each interruption destroys on average two minutes of work more. By our calculation, the effect is the same as that of a restart that is two minutes longer (§3).
3.  The size is 8 billion × 14 bytes = 112 GB. One interruption is expected every 1 million ÷ (20 × 1,024) = 49 hours. The best interval is √(2 × 3 s × 176,000 s) = about 1,030 s, or 17 minutes. Stalls and repeated work cost about 0.3% each, together 0.6% (§2).
4.  The size is 14 TB, and 14,000 GB ÷ 300 GB per second = 47 seconds. A new checkpoint should not begin before the previous one is committed, so the shortest useful interval is also about 47 seconds (§3, §4).
5.  Several causes are possible. The files may be a mixture of two steps, because an old checkpoint was overwritten, which a comparison of the checksums or of the step number stored in each file shows. A part of the state may be missing, such as the moments of the optimiser, which a comparison with an uninterrupted job shows. The saved state may also have been wrong already, which loading an older checkpoint shows (§1, §7).
6.  Look at the small parts and the slowest server: the state of the data loader, the plan, and the waiting at the commit. Compare the duration of each part and of each server. The bytes per second of the storage system do not show such a cause (§4).
7.  Reject the proposal. The best interval is √(2 × 5 s × 86,400 s) = 930 s, or about 15 minutes, and stalls and repeated work together cost about 1.1%. The restart costs 40 minutes a day, or 2.8%. A month of work on the restart can gain more (§2, §3).
8.  The last three or four serve the restart. The others are distributed over the run, for example one every two days, which gives 30 checkpoints for 60 days. A few remain for special moments, such as the end of a stage of training. The answer depends on how late errors are usually found (§7).

## 12. Limits of the evidence

**In short.** Most measurements were published by those who developed or operated the systems. The stall, the save time, and the failure rate in our comparison come from different jobs. The calculated shares therefore show an order of magnitude. The order of the improvements is more reliable than the single numbers.

**What is well supported.** The order of copy, write, and commit is documented by several independent programs. The formula for the interval is a classical result, and our extension of the exact form by the background write agrees with our simulation. That a short stall is possible in large jobs is reported by four developers, each for its own system: ByteDance, NVIDIA (for reinforcement learning), Meituan (LongCat-Flash), and Reflection AI (Beam, without a value in seconds).

**What is uncertain.**

- *The measured speed-ups.* The authors compare their systems with others that they configured themselves, and in some cases with a save at every step, which is unsuitable for a blocking design. We therefore report seconds where possible.
- *The comparison of the three designs.* It combines the interruptions of Llama 3, the save times of two systems of ByteDance, and assumed values for the blocking stall and the restart. For 131,072 GPUs, it also assumes that the rate for each GPU remains the same.
- *Copies in host memory.* The calculation assumes that both copies are never lost together. Each loss would add a return to an older checkpoint.
- *The size of the checkpoint.* It is calculated with the common optimiser Adam and values of 32 bits. Other optimisers or fewer bits change it.

**What may be missing from the reports.** Teams describe checkpoints that work. Lost or damaged checkpoints are hardly mentioned, and their absence from the reports does not show that they are rare.

Table of evidence

| Result                                                          | Source                     | Kind of source                             | Year         |
|:----------------------------------------------------------------|:---------------------------|:-------------------------------------------|:-------------|
| Content of a checkpoint, plan, balance, save and load times     | ByteCheckpoint (ByteDance) | paper                                      | 2024         |
| Interruptions and storage of Llama 3                            | Llama 3                    | technical report                           | 2024         |
| Interval, storage queue, and lost time on a cluster of 504 GPUs | Kang et al.                | technical report by operators and partners | 2026         |
| Three steps to a shorter stall                                  | Nemotron 3 Ultra           | technical report                           | 2026         |
| Fence, separate service, restarts, lost progress                | Beam, Beam 2.0             | technical report, company post             | 2026         |
| State that does not change within a step                        | DataStates-LLM             | paper                                      | 2024         |
| Copies in host memory                                           | GEMINI, ByteRobust         | papers                                     | 2023, 2025   |
| State of the data loader                                        | MegaScale-Omni (ByteDance) | paper                                      | 2026         |
| Interval and silent errors                                      | Benoit et al.              | overview paper                             | 2022         |
| Order of the commit                                             | PyTorch, Orbax, OLMo-core  | documentation, source code                 | read in 2026 |
| Size of a checkpoint in a benchmark                             | MLCommons                  | post                                       | 2025         |

Table 4. Main sources by kind.

**To remember.** Trust the mechanisms and the order of the losses more than a single percentage. Measure the four numbers on your own cluster.

## Further reading

- Benoit et al., *Checkpointing à la Young/Daly: an overview*: the best interval, its derivation, and its limits, in a few pages (Benoit et al., Young/Daly overview).
- Wan et al., *ByteCheckpoint* (2024): how a production system plans, writes, and loads a checkpoint, with measurements up to 8,960 GPUs (Wan et al. 2024).
- Wang et al., *GEMINI* (2023): copies in the memory of other servers, and where to place them (Wang et al. 2023 (GEMINI)).
- Kang et al. (2026): the path of a checkpoint to the storage system, measured over 55 days on one cluster (Kang et al. 2026a).
- Reflection, *Beam* (2026), the sections on checkpoints and recovery: how one team organised its saves and restarts (Team et al. 2026c).

## References

- Benoit et al., Young/Daly overview. Checkpointing à la Young/Daly: An Overview. http://www.ittc.ku.edu/~sun/publications/ic322.pdf
- Bhardwaj et al. (Checkmate). Checkmate: Zero Performance Overhead Model Checkpointing via Network Gradient Replication. https://frank.csail.mit.edu/assets/files/checkmate_nsdi.pdf
- Frank et al. (IPDPS). Improving checkpointing intervals by considering individual job failure probabilities. https://salkhordeh.de/publication/checkpointing-ipdps/checkpointing-ipdps.pdf
- Gandhi and Kozyrakis 2024. Sparse Checkpointing for Fast and Reliable MoE Training. https://arxiv.org/abs/2412.15411
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Han et al. 2026. TierCheck: Tiered Checkpointing for Fault Tolerance in Large Language Model Training. https://arxiv.org/abs/2605.17821
- Kang et al. 2026a. From Detection to Recovery: Operational Analysis on LLM Pre-training with 504 GPUs. https://arxiv.org/abs/2605.09370
- Kokolis et al. 2024. Revisiting Reliability in Large-Scale Machine Learning Research Clusters. https://arxiv.org/abs/2410.21680
- Maurya et al. 2024. DataStates-LLM: Lazy Asynchronous Checkpointing for Large Language Models. https://arxiv.org/abs/2406.10707
- MLCommons 2025, MLPerf Storage v2.0. Announcing the MLPerf Storage v2.0 Checkpointing Workload. https://mlcommons.org/2025/08/storage-2-checkpointing/
- NVIDIA et al. 2026b. Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning. https://arxiv.org/abs/2606.15007
- OLMo-core, checkpointer callback. allenai/OLMo-core: src/olmo_core/train/callbacks/checkpointer.py. https://github.com/allenai/OLMo-core/blob/main/src/olmo_core/train/callbacks/checkpointer.py
- Orbax documentation, checkpoint format. Checkpoint Format Guide. https://orbax.readthedocs.io/en/stable/guides/checkpoint/checkpoint_format.html
- PyTorch 2.16 distributed checkpoint. Distributed Checkpoint - torch.distributed.checkpoint. https://docs.pytorch.org/docs/2.16/distributed/checkpoint.html
- Reflection 2026, Beam 2.0 post. Pretraining Beam 2.0. https://reflection.ai/blog/pretraining-beam2
- Salpekar et al. 2026. Training LLMs with Fault Tolerant HSDP on 100,000 GPUs. https://arxiv.org/abs/2602.00277
- Stoyanov et al. 2025. CRIUgpu: Transparent Checkpointing of GPU-Accelerated Workloads. https://arxiv.org/abs/2502.16631
- Team et al. 2025f. LongCat-Flash Technical Report. https://arxiv.org/abs/2509.01322
- Team et al. 2026c. Beam Model Technical Report. https://arxiv.org/abs/2611.26358
- Wan et al. 2024. ByteCheckpoint: A Unified Checkpointing System for Large Foundation Model Development. https://arxiv.org/abs/2407.20143
- Wan et al. 2025. Robust LLM Training Infrastructure at ByteDance. https://arxiv.org/abs/2509.16293
- Wang et al. (CPSR). Rehabilitating over Recomputing: A Novel Failure Recovery Method for Large Model Training. https://cis.temple.edu/~wu/research/publications/Publication_files/CPSR.pdf
- Wang et al. 2023 (GEMINI). Gemini: Fast Failure Recovery in Distributed Training with In-Memory Checkpoints. https://www.cs.rice.edu/~eugeneng/papers/SOSP23.pdf
- Xue et al. 2026 (MegaScale-Omni). MegaScale-Omni: A Hyper-Scale, Workload-Resilient System for MultiModal LLM Training in Production. https://arxiv.org/abs/2605.08962
- Zhu et al. 2025c. Understanding the Landscape of Ampere GPU Memory Errors. https://arxiv.org/abs/2508.03513
