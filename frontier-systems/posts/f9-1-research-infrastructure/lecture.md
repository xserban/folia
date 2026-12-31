# Research infrastructure

Source: https://xserban.github.io/folia/frontier-systems/posts/f9-1-research-infrastructure/ · Version 0.14 (2026-12-27) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Morrison et al. 2026, Section 4.3 Development costs], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains why a result that cannot be traced to its code, data, and configuration is worth little, and what the least record is that keeps it traceable. The lecture opens Part 9 and builds on Lecture 0.2 (configuration, result, and origin) and Lecture 8.1 (comparing two models question by question).*

## Introduction

Research on large models consists largely of comparisons. A team changes one thing, such as the data, a setting, or a part of the architecture, trains a model, evaluates it, and compares the score with that of a *baseline*, a run without the change. The decision that follows, to keep the change or to discard it, rests on the comparison. Such work can take most of the compute of a project. In the Olmo 3 family of models, development accounted for 82.2% of all GPU-hours, 6.85 million of 8.34 million [Morrison et al. 2026, Section 4.3 Development costs], and the final runs for the rest. Development includes searches for hyperparameters, experiments with data mixtures, ablations, and failed runs.

A comparison is only as good as what is known about its two sides. Weeks later somebody asks which data a run read, which version of the code it used, or whether the evaluation questions had leaked into the training data. If the answer was not recorded while the run took place, it may cost a new evaluation or a new run to find out, or it may no longer be possible at all. The score is then still a correct number, but nobody can say any more what it is a score *of*.

In a large stack the research control plane keeps these records (see Lecture 0.2 §2). This lecture asks what has to be recorded so that a result can be traced to its code, data, and configuration, and what the least machinery is that keeps this possible. At large scale the question becomes harder in three ways. A single run is stopped and started many times, so “the run” is no longer one execution of one program. The checkpoints of one run occupy hundreds of terabytes, so somebody decides what to delete. And a laboratory starts more runs than anyone can remember, while its decisions rest on comparisons among them.

**Running example.** A small team, invented for this lecture and shared with the other lectures of Part 9, trains models of one billion parameters on a cluster of 64 GPUs. It asks whether a new source of mathematical data improves the mathematical ability of its model. §1 follows this one small experiment from the idea to the decision, and then to a question that arrives six weeks later. §2 adds the parts of a record one at a time and shows what each part makes possible. All numbers of the example are invented and chosen so that each step can be checked by hand.

**Sources.** Most of the evidence is practice described by the people who built it: the code and documentation of open projects, technical reports, and the documentation of products. It shows what these projects record, but rarely what their records made possible or what was lost without them. The few independent studies concern practitioners in general and not the teams that train large models (§7). Advice that goes beyond the sources is marked as ours.

**Outline.** The background defines runs, launches, records, and three ways to name data. §1 follows the experiment without any records, and §2 adds them (Figure 1). §3 follows a fault through several runs (Figure 2). §4 treats what changes with many runs: trackers, sweeps, and the number of attempts. §5 asks which checkpoints have to stay. §6 compares what published projects record, with four cases in the same form (Figure 3). §7 reports the studies of record keeping, and §8 proposes an order in which to build the machinery.

**To remember.** A score is worth what can still be said about its origin. Recording the origin when the run takes place costs little, whereas reconstructing it later costs compute or is impossible.

## Background: runs, records, and names

**In short.** A run is the training as it was planned, and a launch is one start of the program. A record holds the facts about a run or a launch and is written while it happens. Lineage is the chain of such records. Data can be named by a location, by a fingerprint of some properties, or by a hash of every byte, and only the last shows that the contents are the same.

### Runs and launches

A *run* is the training as the researcher plans it: one model, one configuration, one curve of the loss. The machines see something else. A launch is one start of the training program on a set of accelerators. It ends when the program finishes, fails, or is stopped, and the next launch continues from the last checkpoint (see Lecture 5.2 §1). A scheduler can also stop a job for a more important one and start it again later (see Lecture 5.5 §4). A long run is therefore a sequence of launches, and between two launches the code, the machines, or the settings can change.

A *step* is one update of the weights. A *rank* is one process of a job, normally one for each accelerator. A *commit* identifies one version of the code in the version-control system Git.

### Records and lineage

A run record is the stored set of facts from which somebody who was not present can tell what a run executed: its configuration, code, data, machines, launches, and results. It is written while the run takes place, by the programs involved, and not reconstructed afterwards. Lineage is the chain that such records form: from a score to the checkpoint that was evaluated, from the checkpoint to the launches that wrote it, and from those to the code, the data, and the checkpoint they started from. Lineage can be followed in two directions. Backwards it explains a result, and forwards it finds everything that a fault has reached.

### Three ways to name data

A record must refer to data by some name, and the kind of name decides what the record can prove.

- A *location* or *label*, such as a path or “mathematics, version 1”, says where to look. It does not say whether the contents found there are still those that were read.
- A dataset fingerprint is a short code computed from chosen properties, for example the name and the size of each file. It is cheap, because the data need not be read, but it changes only when one of these properties changes.
- A content hash is a short code computed from every byte. If one byte changes, the hash changes. A Git commit is a hash of this kind for a version of the code (see Lecture 2.2 §2 for hashes used to find duplicates).

**To remember.** A location says where to look, and a content hash says what was there. Only a content hash shows that the contents are still the same.

## 1. An experiment without records

**In short.** A small team tests whether a new source of mathematical data helps, and its run scores 4.6 points above the baseline. Six weeks later one file of the source turns out to contain 40 of the evaluation questions. Without records nobody can say whether the run read that file or which code its second launch used, and the stored totals do not show what the score would be without those questions. The score can be recovered by evaluating the checkpoints again, if they still exist. The questions about data and code cannot be answered afterwards. The runs can only be replaced by new ones, and a later run that built on the result is in doubt as well.

The value of a record appears only when a question arrives that nobody expected. This section therefore follows one small experiment as many teams run it when they are small: with scripts, folders, and messages, but without any record kept by the programs. The question six weeks later shows what this costs.

### The experiment

The team trains models of one billion parameters. A run reads 20 billion tokens in 10,000 steps of 2 million tokens and takes 12 hours on one server of 8 GPUs. The question is whether a new source of mathematical data, 50 files of 0.1 billion tokens each, improves the model’s mathematics. The criterion is fixed before the runs: the number of right answers on 1,000 questions of school mathematics.

> **Calculation.** One run of the example: 20 billion tokens ÷ 2 million tokens per step = 10,000 steps; 8 GPUs × 12 hours = 96 GPU-hours; 12 hours ÷ 10,000 steps = 4.3 seconds per step

On day 1 a researcher trains run B, the baseline, on web data only. On day 3 the same researcher trains run M, in which a tenth of every batch comes from the new source. M reads 200,000 tokens of mathematics in each step, so it finishes one file every 500 steps and reads 20 of the 50 files in all, in an order drawn from its random seed.

> **Calculation.** Files of mathematics that run M read: 10% of 2 million tokens = 200,000 tokens of mathematics per step; 0.1 billion tokens per file ÷ 200,000 = 500 steps per file; 10,000 steps ÷ 500 = 20 of 50 files; The fourteenth file: steps 6,500 to 7,000

Run M is interrupted at step 5,800, when a server fails. The next morning, on day 4, a colleague restarts it from the checkpoint at step 5,500. Before the restart the colleague updates the code to its newest version, which now contains a change made by somebody else in the meantime.

B answers 312 questions correctly and M 358. Since both models answered the same questions, the team compares them question by question (see Lecture 8.1 §1): 103 questions are answered correctly only by M, and 57 only by B. The gain is 4.6 ± 2.5 points, and the interval lies above zero. It covers the choice of the questions only, not the variation between runs, since B and M are single runs. §2 returns to this limit. The team adopts the source. On day 20 it trains run N with a fifth of mathematics, and on day 25 run F, which continues from the last checkpoint of M with additional code data.

> **Calculation.** Gain of run M, question by question: Only M correct: 103 questions, only B correct: 57; Mean: (103 − 57) ÷ 1,000 = 4.6 points; Standard error: √((160 ÷ 1,000 − 0.046²) ÷ 1,000) = 1.26 points; 4.6 ± 1.96 × 1.26 = 4.6 ± 2.5, or 2.1 to 7.1

The setting is what makes the example typical. Each run was started from a copy of a training script that the researcher edited by hand, the checkpoints lie in a folder named after the run, the data were read from copies on the local disks of the training servers, and the two scores were posted with a plot in the team’s chat.

**To remember.** The comparison has one change, one baseline, and a criterion fixed in advance. That is not enough to keep its result usable later, and one run on each side leaves the variation between runs open.

### The question after six weeks

On day 15 a colleague who prepares another evaluation finds that file 31 of the mathematics source contains 40 of the 1,000 evaluation questions, with their solutions. Questions of a test that appear in the training data are called contamination, and they can raise a score without any gain in ability (see Lecture 2.2 §8). The colleague removes the page with these questions from the file in the central store and keeps its name. The copies on the training servers are not touched, so run N on day 20 reads the old file, although everyone believes it to be repaired.

On day 45 the team prepares a report and asks four questions. None of them can be answered from what was kept:

- *Did run M read file 31?* M read 20 of the 50 files, in an order that follows from the seed. The script was edited for run N, and nobody knows whether the seed was changed in between.
- *Did B and M differ only in the data?* The second launch of M ran with newer code. Nobody recorded the version, so nobody knows whether the change touched the training.
- *What is the gain without the 40 questions?* Only the two totals were kept. The answers to single questions are lost, so the 40 cannot be removed from the count. Both checkpoints would have to be evaluated again.
- *Are N and F clean?* The name of the file that N read is that of the repaired one, so N is believed to be clean. F started from a checkpoint of M and inherits whatever M learned.

Figure 1 sets the 45 days on one time line and shows, for each of these questions, what happened and what can be known.

**Figure 1.** Forty-five days of the example. The two upper rows show the two copies of file 31, the rows below the runs. The repair on day 15 reached the central store but not the copy on the training servers, and run N read that copy five days later. *Try:* switch to “without records” and then to “with records”, and compare which of the four questions can be answered. Without records even run B counts as unknown, because nothing proves what it read. *Simplified:* invented example with one file only. The intervals cover the choice of the questions only, not the variation between runs.

**To remember.** The questions that matter arrive after the run, and they ask about data, code, and single answers. A total score and an edited script answer none of them.

### The value of a result that cannot be traced

Without records, three outcomes are possible.

- **The question is answered by repeating the work.** For the score without the 40 questions, a new evaluation of both checkpoints is sufficient, but it does not remove from M what the model may have learned from file 31. The questions about data and code are not answered by a repetition, but they no longer matter if B and M are trained again with clean data and one version of the code, 192 GPU-hours, and N and F as well if their results are still needed. [Calculation: Repetition of two runs: 2 × 96 = 192 GPU-hours] At this size a repetition is affordable. For the pretraining of Olmo 3 32B, a single repetition would cost about 1.05 million GPU-hours [Morrison et al. 2026, Section 4.1 Building our models].
- **The question cannot be answered.** If the source has changed and no copy of the old version is left, a repetition does not reproduce the original runs.
- **The question is never asked.** Then the decision stands on a contaminated score, and the runs built on it inherit the doubt without anyone knowing.

The third outcome is the most expensive, because nobody notices it. A record does not prevent faults such as file 31. It makes it possible to find out what they affected.

**To remember.** A result whose origin is unknown has to be checked by a new evaluation or a new run before anyone can rely on it. At worst it supports a wrong decision that nobody questions.

## 2. The least record

**In short.** Four parts of a record answer the four questions of §1: the complete configuration in a committed version, one record for each launch, the content hashes of the data together with the seed and the position, and the answers to every evaluation question. With them the team finds, without a single GPU-hour, that run M read the contaminated file in its second launch, that the new code did not touch the training, and that the gain without the 40 questions is 1.9 ± 2.3 points, which no longer shows an improvement. The interval covers the choice of the questions only, not the variation between runs.

The four questions of §1 concern different objects: the plan of a run, its launches, the data it read, and the evaluation of its result. Each part of a record below is introduced by the question it answers, and each is applied to the example.

### The configuration

The first part concerns the question whether B and M differed in one thing only. A configuration usually names only the values that differ from the defaults, and the defaults live in the code. If a default changes, every old configuration that relied on it changes its meaning, and no file shows a difference. The record therefore has to hold the *resolved* configuration, in which every default has been filled in, and it has to be written by the program and not copied by hand. OLMo-core, the training library of the Allen Institute for AI (Ai2), saves a copy of the configuration with each checkpoint of a run [OLMo-core, configuration saver, ¶6]. Marin, an open project for training language models, avoids defaults for the decisions that matter: the caller of its training function has to state everything that determines the identity of the model [Marin tutorial, training a model, Calling trainlm].

The configuration must also come from code under version control. An edited copy of a script exists only until the next edit. Marin’s record of a launch stores the commit on which the code was based and a flag for changes or new files outside that commit [Marin, provenance code, The JSON type each field may hold in Provenance.tojson output].

With such a record, the configurations of B and M are two files in the same commit. A comparison of the two shows one difference, the mixture of the data, and gives the seed of M.

**To remember.** Record the configuration as the program resolved it, with all defaults, from a committed version of the code, so that two runs can be compared field by field.

What defines an experiment, and what only says where it ran

A record has to separate two kinds of values. Some define the experiment: the model, the data, and the settings of training. Others only say where and how it ran: paths, machines, and the size of the job. Marin draws this line in its code. Values written as literals in the code, among them the architecture, the hyperparameters, and the versions of the inputs, determine what the result is and are part of its fingerprint [Marin, lazy artifacts, Steps and StepContext], whereas output paths, region, and compute resources concern only the execution and leave the fingerprint unchanged [Marin, lazy artifacts, Steps and StepContext]. A result can then be reused on other hardware.

The line is not sharp. Another number of ranks adds numbers in another order and changes the last bits of the weights (see Lecture 1.4 §6), and in Marin’s own 32B run a change of hardware was the reason for changing the global batch size [Marin 32B retrospective, Data Mix & Batch Schedule, ‘Batch schedule’]. In our view, execution choices may be left out of the *identity* of an experiment, but not out of its *record*.

**To remember.** Keep the machines out of the identity of an experiment, so that results can be reused, but keep them in its record.

### One record for each launch

The second part records which code each stretch of a run used. A run record that is written once at the start describes the first launch only. Every restart needs its own record, and restarts are often automatic. Hugging Face advises teams to let the scheduler requeue a failed job, which then continues from its newest checkpoint without human action [Hugging Face, Smol Training Playbook, Building Resilient Training Systems, ‘Checkpoint Management’]. Nobody is present to write anything down, so the program itself has to open the record at each start: the commit, any uncommitted changes, the machines, and the checkpoint and step it loaded. Each checkpoint written is added while it runs. A program that is killed cannot write how it ended, so the job system closes the record with the reason: finished, failed, preempted, or stopped by a person. This division is our proposal.

Many observations about a failure still come from people. For the run of its model Beam, Reflection reports that the person on call entered all failures and restarts in a common logbook, with the time and the remedy used [Team et al. 2026c, Section 6.8 Operations, ‘Logbook’]. Later shifts could search it for earlier failures and their remedies. Such a logbook complements the automatic record, but in our view it cannot replace it, because it misses what nobody noticed.

With a record for each launch, run M has two: launch 1 from step 0 to the failure at step 5,800, at commit c1, and launch 2 from the checkpoint at step 5,500 to the end, at commit c2. The difference between c1 and c2 is visible in Git. In the example it changes only the code that writes the logs, so the comparison of B and M is still a comparison of one change.

**To remember.** Let the program open a record at every start, also after an automatic restart, and let the job system close it with the reason for the end.

### The data that were read

The third part shows which data a checkpoint had read. Two things determine it. The *order* of the data follows from the seed, the algorithm of the loader, and the files. The *position* is the number of tokens or batches read so far (see Lecture 2.5 §3). OLMo-core stores both with each checkpoint: the state of its loader contains the fingerprint of the dataset, the batches and tokens processed, and the seed [OLMo-core, data loader code, ¶54]. On a restart the loader compares the fingerprints and stops if they differ, unless an option is set. If a newer library computes the fingerprint by another method, it only gives a warning. It adds that an ignored difference is likely to change the order of the data [OLMo-core, data loader code, ¶55].

Seed and position say *which* files were read, but not *what* was in them. For that, each file needs a content hash, computed when the data are written and compared when they are read. The cost is small. Reading and hashing the data of run M takes well under a minute on one machine, and a corpus of 5.5 trillion tokens takes a few hours, which can be divided among machines.

> **Calculation.** Time to compute content hashes: Assumptions: 4 bytes per token, 2 GB per second on one machine; Run M: 20 billion tokens × 4 bytes = 80 GB, or 40 seconds; 5.5 trillion tokens × 4 bytes = 22 TB, or 3 hours

With seed, position, and hashes, the questions about data have answers. Under the seed of M, file 31 was the fourteenth in the order and was read between steps 6,500 and 7,000, in launch 2 on day 4. The hash that M recorded for it is that of the old file, as expected, since the repair came on day 15. Run N recorded the same hash on day 20, although the central store already held the repaired file, so N read the old copy on the training servers. A record with names only would have suggested that N read the repaired file.

What a fingerprint misses

A fingerprint is cheaper than a content hash, but it can miss a corrected file. Whether it does depends on the properties from which it is computed. The repair of file 31 removed a page, so the file became shorter, and a fingerprint from names and sizes would have changed as well. It would have missed the repair if the page had been replaced by another of the same number of tokens. OLMo-core computes the fingerprint of a dataset from a few settings and from the name, without its folder, and the size of each file [OLMo-core, dataset code, ¶37]. In arrays of token numbers every token takes the same space, so a file repaired without changing its number of tokens keeps its size and its fingerprint. The project’s release notes of October 2026 add content hashes of metadata files to the fingerprints of one kind of dataset, so that outdated boundaries become invalid even if a correction left the size unchanged [OLMo-core, release notes, Fixed ✅], and state that the local array-backed defaults are unchanged [OLMo-core, release notes, Fixed ✅]. We found no statement that a published model was affected.

**To remember.** A fingerprint from names and sizes does not notice a change of equal length. Use a content hash for data whose contents can be corrected.

**To remember.** Store the seed and the position with each checkpoint, and a content hash for each data file, computed when the file is written.

### The result with its answers

The fourth part concerns the gain without the 40 questions. A total cannot answer it. The record of an evaluation has to hold the answer and the grade for each question, together with the checkpoint that was evaluated, the version of the evaluation, and the baseline it is compared with. For the results of an experiment as a whole, Marin’s guide for contributors gives a short list, which does not mention the answers to single questions: “record the exact command, source revision, material configuration, hardware, baseline, result, and interpretation” [Marin, experiment records guide, Investigate].

With the answers stored, the team removes the 40 questions from both runs. B had answered 10 of them correctly and M 38. On the remaining 960 questions, B answers 302 and M 320, and the comparison question by question gives 1.9 ± 2.3 points, an interval that contains zero. The gain is therefore not shown. It is not shown to be absent either: a true gain of 2 points remains possible, and an evaluation that detects it in 80% of cases would need about 2,600 questions. Two caveats remain. First, M was trained on the 40 questions, so a cleaner comparison needs a run without file 31. Second, the interval covers the choice of the questions only, not the variation between runs. B and M are single runs, and at one billion parameters the scores of runs that differ only in their seed can vary with a standard deviation of up to 2 points (see Lecture 3.0 §6). With this value, even the first gain would be 4.6 ± 6.1 points and not shown. A decision of this kind needs several pairs of runs (see Lecture 1.4 §7). The records tell the team what has to change in these runs: M needs the repaired file 31.

> **Calculation.** The gain without the 40 questions: Run B: 312 − 10 = 302 of 960, or 31.5%; Run M: 358 − 38 = 320 of 960, or 33.3%; Only M correct: 103 − 30 = 73, only B correct: 57 − 2 = 55; Mean: (73 − 55) ÷ 960 = 1.9 points; Standard error: √((128 ÷ 960 − 0.019²) ÷ 960) = 1.18 points; 1.9 ± 1.96 × 1.18 = 1.9 ± 2.3, or −0.4 to 4.2

> **Calculation.** Questions for a gain of 2 points: Share of questions with different results: 128 ÷ 960 = 0.133; 7.84 × 0.133 ÷ 0.02² = about 2,600 questions

> **Calculation.** Gain with the variation between runs: Assumption: standard deviation of 2 points for each of the two runs; √(1.26² + 2² + 2²) = 3.1 points; 4.6 ± 1.96 × 3.1 = 4.6 ± 6.1

**To remember.** Store the answer to every question with the score. A total cannot be corrected when some questions turn out to be faulty.

### What each part makes possible

The table collects the four parts and the questions of §1 that they answer. The fifth row, the decision, is the subject of §4.

| Part of the record                   | Written by, and when                                     | Question it answers                         | In the example                                  |
|:-------------------------------------|:---------------------------------------------------------|:--------------------------------------------|:------------------------------------------------|
| Resolved configuration from a commit | the program, at the start                                | did the runs differ in one thing?           | only the mixture differs                        |
| Record of each launch                | the program at each start, the job system at the end     | which code and which checkpoint?            | launch 2 at commit c2, logging only             |
| Seed, position, content hashes       | the data pipeline when writing, the program when reading | which contents were read?                   | M read file 31 in launch 2, N read the old copy |
| Answers to each question             | the evaluation                                           | what is the score without faulty questions? | 1.9 ± 2.3 points, gain not shown                |
| Decision with the runs behind it     | the people who decide                                    | how many attempts led to it?                | one variant, one baseline                       |

None of these parts requires a special system. Each is a file written by a program that already runs, and the next three sections show what changes when there are many runs.

**To remember.** Configuration, launch, data, answers, and decision: each part answers one question that would otherwise require a new evaluation, a new run, or a guess.

## 3. Lineage across runs

**In short.** Runs build on one another: a later run starts from a checkpoint of an earlier one, and an averaged model has several parents. A fault therefore has to be followed forwards through the records of all runs, and a result backwards to all its sources. A missing record makes an answer unknown, which leads to an investigation. A record that belongs to the wrong launch makes it false, which leads to nothing, and that is worse.

Section 2 answered questions about one run. Run F of the example, however, started from the final checkpoint of M and never read file 31 itself. Whether it is affected can only be decided by following the chain of records from run to run, and this section asks what such a chain needs.

### Backwards and forwards

Lineage is used in two directions. *Backwards*, it explains a result: a score points to the checkpoint that was evaluated, the checkpoint to the launches that wrote it, and those to their code, data, and the checkpoint they started from, called the parent checkpoint. *Forwards*, it finds everything a fault has reached: from file 31 to the launches that read it, to the checkpoints they wrote, and to every run that started from one of these. The forward direction is the harder one, because a record normally names its inputs and not its users. It needs all records in one place where they can be searched.

Followed forwards from file 31, the records of the example lead to launch 2 of M, to the final checkpoint of M, and from there to run F, which names that checkpoint as its parent. The checkpoints of M up to step 6,500 were written before file 31 was read and are clean. A team that wants a clean starting point for F can continue from the latest of them with the repaired file and repeat only the rest of M, if that checkpoint still exists (§5).

### Empty and false records

Figure 2 shows the graph of the example and what happens to the answers when one part of the record is missing.

**Figure 2.** A missing record turns an answer into “unknown”, and a record of the wrong launch turns it into a false answer. The graph shows the two launches of run M, the follow-up run F, their checkpoints, and one evaluation of each. In the state shown first, file 31 of the mathematics data contained test questions. Launch 2 read it, so the final checkpoint of M and the checkpoint of F are affected, and the checkpoint at step 5,500 is not. *Try:* remove the hash of the data, then the seed and position, and watch which checkpoints become unknown. Then suppose that commit c2 had been faulty, which it is not in the example, and remove the record per launch: the record now clears the final checkpoint of M, although it is affected. *Simplified:* one fault at a time, the date of a launch is not used as evidence, and “affected” means that the fault lies in the history of the checkpoint. Whether it changed the quality needs an evaluation.

The figure separates two ways of failing. An empty field gives “unknown”, and somebody will investigate. A field that holds a value for another object gives a false answer, and nobody will. A single record for a run with several launches fails in the second way: it holds the commit of the first launch, and every question about the second launch receives a confident wrong answer.

**To remember.** Prefer an empty field to a wrong one. A record written once for a run with several launches gives false answers about all but the first.

#### Several parents (research level)

A checkpoint normally has one parent. A checkpoint whose weights are the average of several others, a model soup, has several, and its history is the union of theirs. Published models use such averages in the last stages of training. The final base model of Olmo 3 32B averages the checkpoints at steps 10,000, 11,000, and 11,921 of the run that extended the context, which are its last three [Olmo Team 2025 (Olmo 3), Section 3.6 Stage 3: Long-context Extension, ‘Model souping’], whereas its model card speaks of 4 final checkpoints [allenai/Olmo-3-1125-32B, Model Details]. Poolside averages the 10 most recent checkpoints [Abadji et al. 2026, Section 3.1 Architecture & Training, ‘Long-Context Training’] of its last stage with decreasing weights. A record with one field for the parent cannot describe such a model. The program that averages has to write the list of parents, each with its step and weight.

**To remember.** Record the parent of a checkpoint as a list with steps and weights, written by the program that creates the checkpoint.

The graph as a cache, and what happens when a recipe changes

A graph of records can also decide what has to be computed. Marin’s experiments run each step only after those on which it depends, as the build tool Make does [Marin README, Example], and its runner computes every step of this graph whose result is not yet in the cache or whose repetition is forced [Marin tutorial, training a model, How a training script is structured]. A cache returns old results as if they were new, so the question is what happens when the recipe of a stored result has changed since it was computed. Three answers can be found in public code.

- *A new address.* Marin’s earlier system put a hash of the configuration into the path of each output. The project’s documentation names two weaknesses: changing one hyperparameter gave all later steps new paths without notice, and no path showed which version of the data it contained [Marin, lazy artifacts, How this differs from the old content-addressed executor].
- *A warning.* The present system compares the stored fingerprint of the recipe with the current one. If they differ, the program does not stop, but returns the stored result with a warning in the log [Marin, lazy artifacts, Advisory drift], and the documented way to a new result is a new version, which is an explicit author decision [Marin, lazy artifacts, How this differs from the old content-addressed executor].
- *A stop.* OLMo-core’s data loader refuses to resume when the fingerprint of the data differs from the one in the checkpoint, unless an option is set (§2).

None of the three helps if the fingerprint does not notice the change, as with a correction of equal length (§2). The copy on the training servers of the example is such a cache: it was kept under the old name after the source had changed.

**To remember.** A cache of data or results needs a check that its contents still belong to the current recipe. A warning that nobody reads is not such a check.

## 4. Many runs

**In short.** With many runs, two further needs appear. Measurements during training go to an experiment tracker, whose limit is volume: in a job with a thousand ranks, values from every rank at every step can exceed what a hosted service advises, so large runs combine them before sending. And comparisons are made in sets: when 20 variants without any effect are tested against one baseline run, and each test wrongly declares an improvement in 5% of cases, at least one variant looks better with a probability of about a third. A sweep therefore needs a record of the whole set, with every run and the rule for choosing the winner, and not only of the winner.

The record of §2 belongs to one run. A team with many runs needs to see their curves side by side and to know which runs belong to one question. Both needs grow with scale in a way that a single run does not show.

### Experiment trackers

An experiment tracker is a service or library to which the training program sends its configuration and its measurements during the run, and in which people search and plot them. Each series of measurements has a name, the metric key, such as the loss or the gradient norm of one layer. Weights & Biases, MLflow, and Trackio are examples. A tracker is the natural place to compare curves. It is a weak place for the record of §2, for two reasons.

The first reason is volume. If every rank sends its own values at every step, the number grows with the size of the job. With the speed of the longest launch of Olmo 3 32B, 4.4 seconds per step on 1,024 GPUs, and an assumed 20 values per rank, a tracker would receive about 280,000 values per minute. The documentation of Weights & Biases advises staying below 100,000 values per minute [W&B documentation, logging limits, Log frequency and throughput] in its hosted service, and adds that this is a guideline beyond which the pages may respond more slowly [W&B documentation, logging limits, Recommendations at scale]. The small team of the example stays far below this.

> **Calculation.** Values sent to a tracker: 60 seconds × 1,024 processes × 20 values ÷ 4.4 seconds per step; = about 280,000 values per minute; Example: 60 × 8 × 20 ÷ 4.3 = about 2,200 per minute

Large runs therefore combine the values of all ranks before they are sent. In OLMo-core, rank 0 sends the values to Weights & Biases [OLMo-core, W&B callback, ¶7], so the values of the other ranks have to be combined first. With an assumed 200 combined values, the same run would send about 2,700 values per minute. An average over all ranks, however, hides a single slow or faulty rank (see Lecture 5.4 §6). In our view the combined values should include the minimum, the maximum, and the identity of the extreme rank.

> **Calculation.** Values after the reduction: 60 × 200 ÷ 4.4 = about 2,700 values per minute

The second reason is that a tracker may be built not to stop the training, at the price of gaps. Trackio’s documentation states that a fault of the tracker should not stop the experiment under any circumstances [Trackio README, Local logging] and that in normal use a problem leads to a warning and a local buffer, not to an exception [Trackio README, Local logging]. A run can then finish with gaps that nobody notices. A record that a decision depends on should be written as a file beside the checkpoint as well, as OLMo-core does with its configuration (§2).

**To remember.** Combine measurements over ranks before sending them, and keep the minimum and maximum with the average. Keep the record of a run outside the tracker as well, since a tracker may lose data without stopping the run.

The cost of combining measurements in a large run

Combining values is itself communication between all ranks, and it can slow the training. Reflection describes the conventional approach, one operation for each measurement at the end of a step. For its model Beam this meant a separate collective for every metric, each limited by latency [Team et al. 2026c, Section 6.9 Observability, ‘6.9.2 Efficient Metric Collection and Storage’], and on about 6,000 GPUs the metrics alone took about 15 seconds of each step [Team et al. 2026c, Section 6.9 Observability, ‘6.9.2 Efficient Metric Collection and Storage’]. A collective is an operation in which all ranks of a group take part. Collecting only every 100 steps lowered the average cost to about 150 ms per step, but lost most of the detail over time [Team et al. 2026c, Section 6.9 Observability, ‘6.9.2 Efficient Metric Collection and Storage’]. The team then packed the values into flat buffers and combined them with one fused all-reduce for each population [Team et al. 2026c, Section 6.9 Observability, ‘6.9.2 Efficient Metric Collection and Storage’], that is, for each set of ranks from which a measurement is collected, so that the extra time of a measured step fell from about 15 seconds to about one [Team et al. 2026c, Section 6.9 Observability, ‘6.9.2 Efficient Metric Collection and Storage’]. The full data went to the team’s own store, and only a small set of core metrics [Team et al. 2026c, Section 6.9 Observability, ‘6.9.2 Efficient Metric Collection and Storage’] to the external tracker. These are the developer’s figures for its own system.

**To remember.** Send many measurements in one operation, not one operation for each measurement.

### Sweeps and the number of attempts

A hyperparameter sweep is a planned set of runs that differ in one or a few settings, so that a value can be chosen by comparison. Sweeps can be large. To choose the learning rate of one model, Poolside trained mixture-of-experts models of four sizes (2 to 16 billion parameters, of which 0.3 to 2.2 billion are active) at six learning rates and with five token budgets [Abadji et al. 2026, Section 3.1 Architecture & Training, ‘Peak Learning Rate from a WSD Scaling Law’], a grid of 120 combinations. A comparison within such a set differs from the single comparison of §1, because the winner is the best of many.

Suppose that the team, after the success of run M, tries 20 further variants of the mixture, each run once and compared with the same run B. Suppose also that none of them has any effect, and that each comparison is a test that declares an improvement with a probability of 5% when there is none. If every variant had its own baseline run, at least one variant would appear better with a probability of 0.64. All 20 share one baseline run, so the tests are correlated, and the probability is about 0.34. In a third of such sweeps, the team would adopt a variant that does nothing. With a stricter rule, a 95% interval above zero that also covers the variation between runs, the probability is still 0.21. The interval of §1 does not cover this variation, so its rule would err more often.

> **Calculation.** Twenty variants without any effect: Each with its own baseline run: 1 − 0.95²⁰ = 0.64; All against one shared baseline run, equal normal noise: 0.34

> **Calculation.** The same with a 95% interval: An interval above zero occurs by chance in 2.5% of comparisons; Each with its own baseline run: 1 − 0.975²⁰ = 0.40; All against one shared baseline run: 0.21

The protection is the record of the set. It names the question, the baseline, the factors and their values, the rule for choosing the winner written before the start, and every run with the reason why it ended: finished, stopped by a rule, stopped by a person, or failed. A reader can then see how many attempts lie behind a winner and repeat it, together with a new baseline run, before it is adopted (see Lecture 8.1 §2 for the statistics of the first of many). The person who runs the twentieth variant may not know of the other nineteen, which is why the count has to come from the record and not from memory. MLflow offers runs with child runs to group the parts of a larger experiment, such as a sweep or a cross-validation [MLflow documentation, tracking API, Hierarchical Runs with Parent-Child Relationships], and Marin keeps one issue on GitHub for each experiment (§6).

**To remember.** Record a sweep as a set, with every run and the rule for choosing, written before the start. A winner without the number of attempts behind it cannot be judged.

Runs that are stopped early

Many sweeps stop weak runs before the end. In Weights & Biases a rule called Hyperband stops a run when its value at a fixed point is poor, judged against every value of the metric that has been reported before [W&B documentation, sweeps, Stopping algorithm]. Such a point is reached when a run has logged a given number of times [W&B documentation, sweeps, Stopping algorithm]. If one run logs every step and another every tenth, equal counts are different amounts of training. A stopped run also has a last value but no final one, so a table of last values compares runs of different length unless the reason for each end is recorded.

**To remember.** Record why each run of a sweep ended, so that stopped runs are not compared with finished ones.

## 5. Checkpoints that stay

**In short.** A checkpoint can be deleted, but with it goes the possibility of returning to that point without repeating the training. For restarts the last few checkpoints suffice. For questions that arrive late, such as file 31, an older one is needed. A rule that keeps a sparse series of full checkpoints costs a fraction of the storage of keeping all, and a return costs at most the steps between two kept checkpoints. The record of a deleted checkpoint should stay.

Which checkpoints are needed for a restart after a failure is treated in Lecture 5.2 §7: the newest few, and a sparse series of older ones for errors that are found late. This section asks the same question from the side of the record. A late question about data, such as the one of §1, needs a checkpoint from before the fault, and the cost of its absence can be calculated.

Run M writes a full checkpoint every 500 steps, 20 in all. A full checkpoint holds the weights and the state of the optimiser, about 12 bytes for each parameter if the copy of the weights in 16 bits is left out (see the Background of Lecture 5.2), so 12 GB here, and 240 GB for all 20. To train M again without file 31, the team needs the checkpoint of step 6,500 or an earlier one. What a return costs depends on which checkpoints the team kept.

> **Calculation.** Storage of the checkpoints of one run: Example: 1 billion parameters × 12 bytes = 12 GB; 20 checkpoints × 12 GB = 240 GB, 4 checkpoints = 48 GB; Olmo 3 32B: 32.23 billion × 12 bytes = 387 GB, × 680 = 263 TB

- *All 20 kept:* the return starts at step 6,500 and repeats 3,500 steps, 34 GPU-hours.
- *The last three, and one every 5,000 steps:* four checkpoints, 48 GB. The return starts at step 5,000 and costs 48 GPU-hours.
- *Only the last three:* all of them were written after file 31 was read, and the run has to be repeated from the beginning, 96 GPU-hours. [Calculation: Work repeated from an earlier checkpoint: 96 GPU-hours ÷ 10,000 steps, times the steps that remain; From step 6,500: 34 GPU-hours; From step 5,000: 48 GPU-hours; From the beginning: 96 GPU-hours]

At this size all three choices are cheap. The same arithmetic for the 680 listed checkpoints of the main stage of Olmo 3 32B, one every 1,000 steps, gives the following sizes. A return to an arbitrary point costs about 1.5 GPU-hours for each step repeated, the average over the whole run with its interruptions, so at most about 15,000 GPU-hours if every tenth checkpoint is kept.

> **Calculation.** Return to a point in the run of Olmo 3 32B: 1.05 million GPU-hours ÷ 679,000 steps = 1.5 GPU-hours per step; At most 10,000 steps: 15,464 GPU-hours, on average half

| Retention rule | Checkpoints kept | Storage | A late question can return to              |
|:---------------|-----------------:|--------:|:-------------------------------------------|
| The last three |                3 |  1.2 TB | nothing before the last few thousand steps |
| Every tenth    |               68 |   26 TB | a point at most 10,000 steps earlier       |
| All            |              680 |  263 TB | every 1,000th step                         |

Projects choose differently. The paper on the checkpointing system ByteCheckpoint states that no file of a checkpoint may be discarded, for the sake of traceability [Wan et al. 2024, Section 5.1 Storage Support]. The system moves files that are no longer read often to cheaper disks. The authors observe that new checkpoints are read by evaluations soon after they are written and that they are read much less often afterwards, unless an anomaly such as a loss spike occurs [Wan et al. 2024, Section 5.1 Storage Support]. Often the rule is simply the default of a library. In August 2026 OLMo-core added a setting that limits the number of permanent checkpoints, default: 3 [OLMo-core, release notes, Added 🎉], where the earlier behaviour had been to keep all. A script that says nothing about retention keeps all its checkpoints with one version of the library and three with the next.

In our view the rule should follow events: thin out the ordinary intervals, but keep every checkpoint that has children, and every checkpoint just before a change of data, code, or machines, or an anomaly of the loss. The rule belongs in the configuration, so that it is part of the record.

**To remember.** A retention rule decides which questions can still be answered next year. Write it into the configuration, and keep the checkpoints before every change and every parent of another run.

Deleting without losing the record

Deletion has two risks: deleting something that is still needed, and losing the record of what was deleted. Garbage collection, the automatic deletion of objects that nothing refers to any more, depends on knowing all references, and in research many references exist only in somebody’s notes. The documentation of lakeFS, a version-control layer for object storage, warns that with shallow copies an object can be removed although one of these copies still points to it [lakeFS documentation, garbage collection, How to run the garbage collection job, ‘Mark-only mode’], and notes that after a collection a commit remains usable even if some of its objects are gone [lakeFS documentation, garbage collection, Garbage collection notes]. The record outlives the data, which is what a laboratory wants as well: a record is small, and it should stay with the date of deletion and the rule that deleted it.

Checkpoints are also lost without any rule. During the training of StarCoder-15B, Hugging Face found on the last day that a command `rm -rf $CHECKPOINT_PATH`, left over from earlier tests, had removed the whole folder of checkpoints [Hugging Face, Smol Training Playbook, Building Resilient Training Systems, ‘Checkpoint Management’] when the script reached its end. A checkpoint from the previous day had been saved elsewhere, and the loss was one day of retraining [Hugging Face, Smol Training Playbook, Building Resilient Training Systems, ‘Checkpoint Management’]. In our view a job that writes checkpoints should not be allowed to delete the archive (see Lecture 9.6).

**To remember.** Keep the record when a checkpoint is deleted, and do not give the training job the right to delete the archive.

## 6. Published systems

**In short.** Open projects publish different parts of the record: checkpoints, the order of the data, logbooks, code, or experiments as issues. Four cases in the same form show what each project records, what became known about its run, and what remains open. Ai2’s public checkpoints of Olmo 3 32B let an outsider count the launches of one run. Pythia’s fixed order of the data allowed its authors to study memorisation. Marin published how it traced a poor score to a contamination much like that of file 31. Meta published a logbook and the restarts of its OPT run. Most of this is described by the developers themselves.

The small team of §1 and §2 needs a handful of files. Projects that train large models publish some of their records, and they describe in reports and documentation what they keep. Their accounts show which parts of §2 they record, and in a few cases what became known about a run later. They do not show what was lost where nothing was recorded, and they are almost all written by the developers about their own systems. The projects differ in purpose, size, and in what they choose to publish, so the comparison below is not a ranking.

### What projects record

| Project            | Released with the model                                                                                                                                                                          | Record of launches and restarts                                 | Data that were read                                                                                                                                                                                                                                                                                                | Results and decisions                                                                                                                                                                                                                               |
|:-------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Ai2, Olmo 3        | intermediate checkpoints [Olmo Team 2025 (Olmo 3), Section 2.1 Base Model Training, ‘Open artifacts’], code, and logs announced as coming soon [OLMo-core, Olmo 3 README, Olmo 3 Model Training] | configuration with each checkpoint (§2)                         | fingerprint, seed, and position in each checkpoint (§2)                                                                                                                                                                                                                                                            | in the report                                                                                                                                                                                                                                       |
| EleutherAI, Pythia | 16 models, each with 154 checkpoints [Biderman et al. 2023, Abstract]                                                                                                                            | not described                                                   | order of the data fixed, and a script with which the batch of any training step can be reconstructed [Biderman et al. 2023, Section 2.7 Public Release and Reproducibility]                                                                                                                                        | in the paper                                                                                                                                                                                                                                        |
| Marin              | code, checkpoints, and experiments                                                                                                                                                               | commit of each launch, with a flag for uncommitted changes (§2) | fingerprint of each step’s recipe (§3)                                                                                                                                                                                                                                                                             | all steps between the raw data and the final model [Marin README, \<img alt="Marin" src="docs/design/marin-logo.svg" height="36" align="top"\> Marin], and one issue on GitHub for each experiment [Marin, experiments, Experiments], with failures |
| Meta, OPT          | models, and the team’s logbook and its code [Zhang et al. 2022, Section 1 Introduction]                                                                                                          | logbook kept by people                                          | composition of the corpus in the paper                                                                                                                                                                                                                                                                             | in the paper                                                                                                                                                                                                                                        |
| LLM360, Amber      | complete training code and data, checkpoints, and evaluation results [Liu et al. 2023c, Section 1 Introduction]                                                                                  | faults and resumptions described in the report, no list         | the data in parts, with metrics matched to them and to the checkpoints [Liu et al. 2023c, Section 3 The LLM360 Framework, ‘Metrics’]                                                                                                                                                                               | metrics on a public tracker page                                                                                                                                                                                                                    |
| Swiss AI, Apertus  | all scientific artefacts of the development, as the paper announces [Apertus: Democratizing Open and Compliant LLMs for Global La, Section 1 Introduction]                                       | restarts described in general, no list                          | the code with which all training data can be rebuilt [Apertus: Democratizing Open and Compliant LLMs for Global La, D Pretraining Data], and the iteration and the number of tokens read [Apertus: Democratizing Open and Compliant LLMs for Global La, D.3 Apertus 8B and 70B data stages] at each change of data | in the paper                                                                                                                                                                                                                                        |

In the texts we read, we found no record of every launch with the reason why it ended, and no list of content hashes for all data files that a run read. “Not described” in the table refers to these texts. The record of results is in most cases a paper, so the answers to single questions, which §2 needed, are seldom public. The four cases below follow one form.

**To remember.** Projects tie a published result to different things: checkpoints, an order of the data, issues, or a logbook. We found none that publishes all five parts of §2.

### Ai2: the launches of Olmo 3 32B

*Recorded.* Olmo 3 32B was pretrained on 512 GPUs for about 9.5 days and then on 1,024 for another 35 [Olmo Team 2025 (Olmo 3), Section 2.4 Costs], and resumptions after crashes are part of these times [Olmo Team 2025 (Olmo 3), Section 2.4 Costs]. Each of the 680 publicly listed checkpoints of the main stage, one every 1,000 steps, contains the configuration file that the training library writes (§2), and this file names the launch and the version of the code.

*Became known.* With these files, an outsider can count the launches of the run. We did this for all 680 files (Figure 3). By our count, 36 launches wrote listed checkpoints, and at least three further ones wrote only checkpoints outside the regular interval, so the run had at least 39 launches. They used 14 versions of the code, on 256, 512, or 1,024 GPUs. The first started on 22 September and the last on 1 November 2025. The training configuration itself, model, data, and optimiser, stayed the same throughout. Eleven launches wrote a single listed checkpoint, and the longest wrote 197. From 29 October the run ran for about 2.8 days on fewer than 1,024 GPUs, a phase that the report’s statement of the durations, given above, does not mention.

**Figure 3.** One run consisted of many launches. Each of the 36 bars is one launch that wrote at least one listed checkpoint of Olmo 3 32B. Its width is the range of steps for which it wrote checkpoints, and its height is the number of GPUs it asked for. A tick below the axis marks a new version of the code. *Try:* move to step 97,000, where the run grows from 512 to 1,024 GPUs, and to step 575,000, where it runs on 256. Then compare how many versions of the code lie in the history of an early and of a late checkpoint. *Simplified:* the width shows steps and not time. Launches that wrote no listed checkpoint do not appear, among them the three further ones that make the count at least 39. The number of GPUs is the number requested. A new version of the code need not change the training step. Source: our own reading of the public configuration files.

*Open.* The files do not say why a launch ended. A reader who describes this model as trained with version 1 of the code is wrong for every checkpoint after step 0, and only the record per launch shows it. The change from version 1 to version 2 corrected how the loss is divided in the training step, by our reading of the public code. The logs are announced in the repository as coming soon.

### EleutherAI: Pythia

*Recorded.* Pythia is a suite of 16 models of 70 million to 12 billion parameters. Eight learned from the Pile, a public collection, and eight from a version of it without near-duplicates [Biderman et al. 2023, Section 2.2 Training Data]. Within each group, the order of the data was identical [Biderman et al. 2023, Abstract]. The order is part of the release: a tool reproduces the data loader, so that the batch of every step can be read.

*Became known.* Because the order is known, questions about its influence can be answered after training. The authors asked whether sequences that a model memorises cluster at the beginning or the end of training, and found that the order of training hardly affects what is memorised [Biderman et al. 2023, Section 3.2 Does Training Order Influence Memorization?]. Without the batch of each step, the question could not have been answered in this way.

*Open.* Pythia was built for research on training, and its record serves this purpose. It does not describe launches, failures, or restarts.

### Marin: a contaminated cache

*Recorded.* Marin keeps each experiment as an issue on GitHub, its steps as a graph with a fingerprint for each recipe (§3), and a retrospective report for its 32B model.

*Became known.* The report describes a case much like file 31. On GSM8K, a benchmark of school mathematics, the model scored about 22 points below even the weakest baseline [Marin 32B retrospective, Phase 4: Midtraining Runs, ‘Contamination anomaly — GSM8k’]. The team traced it to a mathematics dataset whose file `test.json` held questions from the test set of GSM8K [Marin 32B retrospective, Phase 4: Midtraining Runs, ‘Contamination anomaly — GSM8k’]. The preprocessing had been changed to drop that file, but an older copy remained in the cluster’s cache and contaminated the run [Marin 32B retrospective, Phase 4: Midtraining Runs, ‘Contamination anomaly — GSM8k’]. The repair reached the recipe but not the copy that the run read, as with the training servers of the example. The contamination lowered the score here. The team’s explanation is that the test items had another format than the evaluation, whose own notation seemed to become unlikely for the model. With a prompt in the format of the test items, the score looked much more reasonable. The team restarted the last stage from an earlier checkpoint with clean data and a better shuffle of the data, and reports that both failure modes disappeared [Marin 32B retrospective, Phase 4: Midtraining Runs, ‘Attempt 2 — Mantis Cooldown’].

*Open.* The report says that the investigation began because the score depended strongly on the form of the prompt. It does not say whether the records helped to find the cached copy. It also notes that the score on the benchmark MATH was rather low as well, although the team sees no reason to suspect contamination there [Marin 32B retrospective, Phase 4: Midtraining Runs, ‘Contamination anomaly — GSM8k’], so not every weak score has a cause in the record.

### Meta: the logbook of OPT

*Recorded.* OPT-175B was trained on 992 GPUs of the A100 type. Meta published a logbook kept by the team during training, together with the code. The paper regards the code as “the final source of truth” for many details of the implementation [Zhang et al. 2022, Section 6 Considerations for Release].

*Became known.* The logbook and the paper make the restarts of a large run public. Within two months, hardware failures had a part in at least 35 restarts by hand and in the replacement of over 100 hosts [Zhang et al. 2022, Section 2.5 Training Processes, ‘Hardware Failures’], and the team estimated 70 or more automatic restarts from this cause [Zhang et al. 2022, Section 2.5 Training Processes, ‘Hardware Failures’]. When the loss diverged, the run recovered after a return to an earlier checkpoint with a lower learning rate [Zhang et al. 2022, Section 2.5 Training Processes, ‘Loss Divergences’]. For the details of another change, the stronger clipping of gradients, the paper refers to the logbook. A reader learns that the final model is the result of many interventions, which a configuration file written at the start would not show.

*Open.* The number of automatic restarts is an estimate from the hosts that were replaced, which suggests that they were not counted one by one (our inference). A logbook kept by people records what they noticed, which is the limit named in §2.

**To remember.** The published records support questions about a run after its end: its launches, the influence of the order of the data, and its restarts. In Marin’s case an investigation found the cause, and the role of the record is not reported. Apart from our count of launches, all accounts come from the developers.

Systems inside companies

Some companies describe their systems for records in a few paragraphs. Poolside states that all inputs and configurations of a run are written as code and committed to one repository [Abadji et al. 2026, Section 2.1 Factory Principles, ‘2.1.1 Experiments as Code’], that every run has its own identifier [Abadji et al. 2026, Section 2.1 Factory Principles, ‘2.1.1 Experiments as Code’], and that every job starts from a registered configuration [Abadji et al. 2026, Section 2.1 Factory Principles, ‘Control Plane’]. A research control plane, a common system through which all jobs are started and recorded, can then trace every model or artefact completely, both backwards and forwards [Abadji et al. 2026, Section 2.1 Factory Principles, ‘End-to-end Lineage’]. Reflection’s logbook of Beam was described in §2. These are the companies’ own descriptions. In the texts we read, neither reports how often its records answered a question, or what the whole system cost.

**To remember.** The two companies describe the design of their systems for records, and not what the systems achieved.

## 7. Studies of record keeping

**In short.** Independent studies of record keeping exist, but they concern practitioners in general, open repositories, and published research, not laboratories that train large models. They show that lineage is often missing and, in one case, that none of 18 published studies could be reproduced completely. A small experiment with students found fewer errors with one tool. We found none that measures what a record is worth in a large laboratory.

The cases of §6 come from the developers. Studies by others exist only for wider populations, and the lecture uses them for what they show about records in general.

**Repeating published studies.** Angermeir and colleagues examined 85 articles at two conferences on software engineering in 2024 that used large language models. Eighteen provided their research materials and used models of OpenAI, and the authors tried to repeat these. Only five of the 18 were complete enough to be run, and the results of none of these five could be reproduced in full [Angermeir et al. 2025, Abstract]. Two of the five could be reproduced in part, and the most common obstacles included missing or incomplete material and problems with versions of software. The studies used models behind a commercial interface, which can change without notice, so in our reading part of the failure lies beyond any record that the authors could keep.

**Lineage of public models.** Lan and colleagues report that of over 2.7 million models on Hugging Face in March 2026 only 25.8% had usable metadata on their base model [Lan et al. 2026, 1. Introduction], the field that names the model a new one was derived from. In a survey by Ajibode and colleagues of people who publish or reuse such models, only 27.9% of the producers and 31.4% of the consumers had succeeded in following the lineage [Ajibode et al. 2026, Section 4.3 R ​ Q 3 RQ3 : What practical strategies do producers and consumers use to und…] of the models they wanted to reuse. The abstract gives the same shares for lineage beyond the immediate parent, so it is not clear how many could name the parent itself. Of those invited, only 7.17% on Hugging Face and 5.07% on GitHub [Ajibode et al. 2026, Section 6 Threats to Validity] answered, so the sample may not be typical.

**Use and effect of tools.** Idowu and colleagues surveyed 81 ML practitioners [Idowu et al. 2024, Abstract], of whom 69% used tools for managing experiments [Idowu et al. 2024, Section 4 Results]. In a controlled experiment with 15 undergraduate student developers [Idowu et al. 2024, Section 3.4 Participants], the mean share of wrong answers to questions about completed experiments was 7% with the tracker Neptune [Idowu et al. 2024, Section 4.3 User Performance (RQ4)] and 48% without a tool [Idowu et al. 2024, Section 4.3 User Performance (RQ4)]. This difference is statistically significant. With the versioning tool DVC the share was 29%, and this does not differ significantly from the share without a tool [Idowu et al. 2024, Section 4.3 User Performance (RQ4)]. A later passage of the same paper states that both tools were significantly better, so the paper is not consistent on this point. We follow the first passage, because it reports the tests themselves. Zampetti and colleagues examined 969 open repositories. For training, MLflow was used in 189 of them and Weights & Biases in 388, whereas only 9 and 20 used these tools for the validation of models [Zampetti et al. 2026, 4.2. RQ 2 : Frameworks Features Being Used].

We found no study that counts how often a laboratory could not say what a checkpoint was trained on, or that compares research with and without a common system of records. The case for records in this lecture rests on the cost of the alternative (§1) and on practice reported by developers (§6).

**To remember.** Independent studies found that lineage is often missing, and in one of them none of 18 published studies could be reproduced completely. The studies we found do not measure the benefit of records in a large laboratory.

## 8. Building it step by step

**In short.** This section is our advice, since we found no study that compares orders of building. Begin with files that existing programs write: the configuration, a record per launch, hashes, and stored answers. Make them complete before making them central. A common system that starts every job pays off when people other than the author have to answer questions about runs, and it then enforces what was voluntary before.

The sources describe systems that exist, not the order in which they were built. The order below is therefore our proposal, for a team like the one in the example that grows.

| Step | What is added                                                                                                                        | Cost                                 | Answers                                        |
|:-----|:-------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------|:-----------------------------------------------|
| 1    | the program writes the resolved configuration and the commit beside each checkpoint, and refuses to start with uncommitted changes   | a few lines of code                  | did two runs differ in one thing?              |
| 2    | the program opens a record at each start, the job system closes it                                                                   | a small wrapper around the scheduler | which code and which checkpoint for each part? |
| 3    | content hashes for data files, seed and position in each checkpoint                                                                  | minutes of reading per run (§2)      | which contents did a checkpoint see?           |
| 4    | the evaluation stores the answer to each question with the checkpoint and the version of the evaluation                              | storage of answers                   | what is the score after a correction?          |
| 5    | a note for each experiment, written before the runs: question, baseline, rule for deciding, then the decision and the runs behind it | minutes of a person’s time           | how many attempts led to a decision?           |
| 6    | one place where all records are searched, and forward queries from a file or a commit                                                | a service to maintain                | what else does a fault reach?                  |
| 7    | a common system through which every job must be started                                                                              | a team to maintain it                | all of the above, without exceptions           |

Steps 1 to 5 are files. Steps 1 to 4 each answer one question of §1, and step 5 answers the question of §4 about the number of attempts. Step 6 makes the forward direction of §3 possible, which matters once runs build on one another. Step 7 changes the nature of the record from voluntary to enforced. Marin’s guide for contributors asks for records whose extent matches the decision they support [Marin, experiment records guide, Experiment evidence and records], and the steps follow that idea.

In our view the moment for step 7 has come when questions about runs are regularly asked by people who did not start them: a colleague who continues a run, an evaluation team, or a reviewer of a release (see Lecture 9.4). Before that, we expect an enforced system to cost more than it saves. A team that stops at step 5 should still make two things impossible: training from uncommitted code, and deleting a checkpoint without keeping its record.

Records also need someone responsible for them. When a record is incomplete, the person who notices it should know whom to tell, a question of organisation treated in Lecture 9.8. Agents that start runs on their own, the subject of Lecture 9.9, make every part of the record more necessary, since nobody remembers what an agent did.

**To remember.** Start with files written by programs that already run, and make them complete before making them central. Enforce them once other people depend on them.

## 9. Summary

**In short.** A result is worth what can still be said about its origin. Five parts keep the origin available: the resolved configuration from a commit, a record for each launch, content hashes with seed and position, the answers to each question, and a note for each decision. In the example they corrected a gain of 4.6 points to 1.9 ± 2.3, so that a gain is no longer shown, without a GPU-hour. The interval covers the choice of the questions only, not the variation between runs. Published projects record different parts, and the evidence for their value comes mostly from the developers.

- **Why records.** Questions about a result arrive after the run, and they concern data, code, and single answers. Without records the answer costs a new evaluation or a new run, or is lost, and an unasked question leaves a wrong decision standing (§1).
- **The least record.** Configuration with all defaults from committed code, a record opened at each launch and closed by the job system, content hashes with seed and position, and stored answers. Each part answers one question (§2).
- **Across runs.** Lineage is followed backwards to explain and forwards to find what a fault reached. A false record is worse than an empty one, and a model with several parents needs a list (§3).
- **Many runs.** Combine measurements before sending them, keep the record outside the tracker, and record a sweep as a set with its rule for choosing (§4).
- **Storage.** The retention rule decides which late questions can still be answered without repeating training. Keep the record of what was deleted (§5).
- **Practice.** Projects publish checkpoints, orders of data, issues, or logbooks, and these support questions about a run after its end. In the texts we read, none publishes all five parts (§6).
- **Evidence.** Independent studies found missing lineage and, in one case, published results that could not be reproduced completely, but we found none that measures the value of records in a large laboratory (§7).

| Question six weeks later                    | Part of the record                   | Without it                                     |
|:--------------------------------------------|:-------------------------------------|:-----------------------------------------------|
| Did the runs differ in one thing?           | resolved configuration from a commit | a repetition of both runs                      |
| Which code ran after the restart?           | record of each launch                | unknown, or a false answer                     |
| Which data did a checkpoint see?            | content hashes, seed, position       | a repetition, or no answer if the data changed |
| What is the score without faulty questions? | answers to each question             | a new evaluation of every affected checkpoint  |
| How many attempts lie behind a winner?      | note of the experiment or sweep      | the first of many is taken for the best        |

**To remember.** Configuration, launch, data, answers, and decision. Write each down when it happens, by a program wherever possible.

## 10. Open questions

- **How often does a laboratory fail to answer?** We found no study that counts the questions about past runs that could not be answered, or the compute spent on repetitions for this reason.
- **What does a common system cost and save?** In the texts we read, companies describe their control planes but give no numbers for their cost, their adoption, or the questions they answered.
- **When do execution choices change a result?** §2 separated the identity of an experiment from where it ran. How large the effect of another number of accelerators is on the comparison of two variants is not measured in the sources we read.
- **How should records of agents differ?** When agents start runs (see Lecture 9.9), the record has to say what the agent was asked, and which runs it started and discarded. We found no published design for this.

## 11. Check yourself

**Explain**

1.  A colleague says: “We can reproduce this model, we have the configuration file.” Name three things that you would ask for, and say for each which question it answers.
2.  Why does a record with one entry per run give false answers rather than empty ones, when a run had several launches?

**Estimate**

3.  A comparison on 800 questions finds 60 answered correctly only by the new model and 40 only by the old one. Later, 30 questions turn out to be faulty. Among them, 18 were answered correctly only by the new model and 2 only by the old one. What is the gain with its interval before and after removing them?
4.  A job has 4,096 ranks, takes 4 seconds per step, and each rank sends 10 values per step. How many values arrive per minute, and what would you change?

**Diagnose**

5.  A fingerprint built from the names and the sizes of the files of a dataset did not change, although the team had corrected a file. How can this happen, and what would have noticed the change?
6.  In Figure 2, choose the faulty commit and then remove the record per launch. Why is the final checkpoint of M cleared, while the checkpoint of F is still found?

**Decide**

7.  A model of 70 billion parameters writes 500 full checkpoints of 12 bytes per parameter. The team can store 50 TB. Which checkpoints would you keep, and what would a late question cost?
8.  A team of six has finished steps 1 to 5 of §8. A colleague proposes a common system through which all jobs must start. What would you want to know before deciding?

Answers

1.  For example: the commit with any uncommitted changes (did the code differ?), the record of each launch (which code and which checkpoint for each part?), and the content hashes of the data with seed and position (which contents were read?). The parent checkpoint and the versions of the libraries are also right answers.
2.  The single entry holds the values of the first launch, so it has a value for every field. For a later launch these values are wrong but look complete, so nobody investigates. An empty field would at least prompt a question.
3.  Before: (60 − 40) ÷ 800 = 2.5 points, standard error √((100 ÷ 800 − 0.025²) ÷ 800) = 1.25, so 2.5 ± 2.4, shown. After: 42 against 38 on 770 questions, (42 − 38) ÷ 770 = 0.5 points, standard error about 1.16, so 0.5 ± 2.3, not shown. Without the stored answers, both models would have to be evaluated again.
4.  60 × 4,096 × 10 ÷ 4 = 614,400 values per minute, about six times the guideline of 100,000 of one hosted tracker (§4). Combine the values over the ranks before sending, and keep the minimum, the maximum, and the rank of the extreme.
5.  A corrected file with the same number of tokens has the same size, and the name was kept. A content hash, computed when the file is written and compared when it is read, would have changed.
6.  The record of the run holds the commit of launch 1, c1, which is not faulty, and the final checkpoint of M was written by launch 2, which ran at c2. Run F has its own record, which names c2.
7.  One full checkpoint is 12 × 70 = 840 GB, so 50 TB hold about 59. One possibility: every tenth in full, 50 × 840 GB = 42 TB, plus the last three and those before a change of data, code, or machines. The last one is already among the 50, so two more are needed, and the remaining 6.3 TB hold seven checkpoints before changes. A late question then repeats at most the steps between two kept checkpoints, on average half of that. Any answer that states the rule and its cost is right.
8.  How often people other than the author ask questions about runs, how many questions in the past could not be answered, what the system costs to run, and whether it can be adopted step by step. If the six still answer their own questions, files are enough (our view).

## 12. Limits of the evidence

The running example is invented, and its numbers were chosen so that each step can be checked. It shows what records make possible, not how often such faults occur. Its intervals cover the choice of the questions only, not the variation between runs: B and M are single runs, and with the variation assumed in §2 even the first gain would not be shown. The evidence on practice is almost entirely written by the developers about their own systems, and it describes intentions and designs more often than outcomes. The four cases in §6 were chosen because their records are public and their reports describe an event or a use. They are not a sample of laboratories. What laboratories with closed models record is known only from a few paragraphs. The independent studies of §7 concern wider populations than laboratories that train large models.

Table of evidence

| Statement                                                                                                                            | Support                                                     | Weakness                                                               |
|:-------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------|:-----------------------------------------------------------------------|
| One pretraining run of Olmo 3 32B had at least 39 launches with 14 versions of the code and an unchanged training configuration (§6) | our reading of 680 public configuration files               | one run of one laboratory. Launches without a checkpoint are invisible |
| Stored answers allow a score to be corrected without a new evaluation (§2)                                                           | arithmetic on an invented example                           | the example is invented                                                |
| A fingerprint from names and sizes misses changes of equal length (§2)                                                               | the public code and release notes                           | no known damage to a published model                                   |
| A repaired recipe did not reach a cached copy, which contaminated a run (§6)                                                         | the team’s own account                                      | one case                                                               |
| A known order of data allowed a study of memorisation after training (§6)                                                            | the authors’ own paper                                      | one case, planned for research on training                             |
| Metrics from every rank at every step exceed a tracker’s guideline (§4)                                                              | arithmetic with assumed counts against a vendor’s guideline | the guideline is not a hard limit                                      |
| Combining metrics one by one cost about 15 seconds per measured step on about 6,000 GPUs (§4)                                        | the developer’s own measurement                             | one system                                                             |
| Lineage of public models is often missing (§7)                                                                                       | a large count of public models and a small survey           | not about laboratories that train large models                         |
| A control plane gives lineage in both directions (§6)                                                                                | one company’s description                                   | no measurement                                                         |

**To remember.** The lecture shows what records make possible, from an invented example and from developers’ accounts. How much they are worth in a large laboratory is not measured in any study we found.

## Further reading

- For the open record of one family of models: the Olmo 3 report (Olmo Team 2025 (Olmo 3)), with the training code and its official scripts.
- For a public record of experiments, including failures: Marin’s documentation and its report on the 32B model (Marin 32B retrospective).
- For a suite built so that training can be studied afterwards: Pythia (Biderman et al. 2023).
- For the restarts of a large run in the team’s own words: the OPT paper and its logbook (Zhang et al. 2022).
- For the questions of comparison and the first of many: Lecture 8.1. For checkpoints and restarts: Lectures 5.2 and 5.3.

## References

- Abadji et al. 2026. Laguna M.1/XS.2 Technical Report. https://arxiv.org/abs/2605.27605
- Ajibode et al. 2026. When Model Release Meets Model Reuse: Producer-Consumer Misalignment in Hugging Face. https://arxiv.org/abs/2607.21738
- allenai/Olmo-3-1125-32B. allenai/Olmo-3-1125-32B. https://huggingface.co/allenai/Olmo-3-1125-32B/raw/main/README.md
- Angermeir et al. 2025. Reflections on the Reproducibility of Commercial LLM Performance in Empirical Software Engineering Studies. https://arxiv.org/abs/2510.25506
- Apertus: Democratizing Open and Compliant LLMs for Global La. Apertus: Democratizing Open and Compliant LLMs for Global Language Environments. https://aclanthology.org/2026.acl-long.2172.pdf
- Biderman et al. 2023. Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling. https://arxiv.org/abs/2304.01373
- Hugging Face, Smol Training Playbook. The Smol Training Playbook: The Secrets to Building World-Class LLMs. https://huggingfacetb-smol-training-playbook.hf.space/
- Idowu et al. 2024. Machine learning experiment management tools: a mixed-methods empirical study. https://doi.org/10.1007/s10664-024-10444-w
- lakeFS documentation, garbage collection. Garbage Collection¶. https://docs.lakefs.io/admin/garbage-collection/
- Lan et al. 2026. TensorDex: A Compact, Tensor-Centric Storage System for Modern AI Models. https://arxiv.org/abs/2604.17104
- Liu et al. 2023c. LLM360: Towards Fully Transparent Open-Source LLMs. https://arxiv.org/abs/2312.06550
- Marin 32B retrospective. marin-community/marin: docs/reports/marin-32b-retro.md. https://github.com/marin-community/marin/blob/main/docs/reports/marin-32b-retro.md
- Marin README. marin-community/marin. https://github.com/marin-community/marin
- Marin tutorial, training a model. marin-community/marin: docs/tutorials/train-an-lm.md. https://github.com/marin-community/marin/blob/main/docs/tutorials/train-an-lm.md
- Marin, experiment records guide. marin-community/marin: docs/dev-guide/experiment-records.md. https://github.com/marin-community/marin/blob/main/docs/dev-guide/experiment-records.md
- Marin, experiments. marin-community/marin: docs/explanations/experiments.md. https://github.com/marin-community/marin/blob/main/docs/explanations/experiments.md
- Marin, lazy artifacts. marin-community/marin: docs/explanations/lazy-artifacts.md. https://github.com/marin-community/marin/blob/main/docs/explanations/lazy-artifacts.md
- Marin, provenance code. marin-community/marin: lib/rigging/src/rigging/provenance.py. https://github.com/marin-community/marin/blob/main/lib/rigging/src/rigging/provenance.py
- MLflow documentation, tracking API. MLflow — Open Source AI Platform for Agents, LLMs & Models. https://mlflow.org/docs/latest/ml/tracking/tracking-api/
- Morrison et al. 2026. The Hidden Cost of Thinking: Energy Use and Environmental Impact of LMs Beyond Pretraining. https://arxiv.org/abs/2605.01158
- Olmo Team 2025 (Olmo 3). Olmo 3. https://arxiv.org/abs/2512.13961
- OLMo-core, configuration saver. allenai/OLMo-core: src/olmo_core/train/callbacks/config_saver.py. https://github.com/allenai/OLMo-core/blob/main/src/olmo_core/train/callbacks/config_saver.py
- OLMo-core, data loader code. allenai/OLMo-core: src/olmo_core/data/data_loader.py. https://github.com/allenai/OLMo-core/blob/main/src/olmo_core/data/data_loader.py
- OLMo-core, dataset code. allenai/OLMo-core: src/olmo_core/data/numpy_dataset.py. https://github.com/allenai/OLMo-core/blob/main/src/olmo_core/data/numpy_dataset.py
- OLMo-core, Olmo 3 README. allenai/OLMo-core: src/scripts/official/OLMo3/README.md. https://github.com/allenai/OLMo-core/blob/main/src/scripts/official/OLMo3/README.md
- OLMo-core, release notes. allenai/OLMo-core releases. https://github.com/allenai/OLMo-core/releases
- OLMo-core, W&B callback. allenai/OLMo-core: src/olmo_core/train/callbacks/wandb.py. https://github.com/allenai/OLMo-core/blob/main/src/olmo_core/train/callbacks/wandb.py
- Team et al. 2026c. Beam Model Technical Report. https://arxiv.org/abs/2611.26358
- Trackio README. gradio-app/trackio. https://github.com/gradio-app/trackio
- W&B documentation, logging limits. Logging at scale and performance. https://docs.coreweave.com/products/wandb/track/limits
- W&B documentation, sweeps. Sweep configuration options. https://docs.coreweave.com/products/wandb/sweeps/sweep-config-keys
- Wan et al. 2024. ByteCheckpoint: A Unified Checkpointing System for Large Foundation Model Development. https://arxiv.org/abs/2407.20143
- Zampetti et al. 2026. How are MLOps Frameworks Used in Open Source Projects? An Empirical Characterization. https://arxiv.org/abs/2601.18591
- Zhang et al. 2022. OPT: Open Pre-trained Transformer Language Models. https://arxiv.org/abs/2205.01068
