# Evaluation infrastructure and continuous integration

Source: https://xserban.github.io/folia/frontier-systems/posts/f9-3-evaluation-infrastructure/ · Version 0.15 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Chen et al. 2026 (OSDI), Section 3 Cross-DCCompanion Evaluation], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how the evaluation of a checkpoint becomes a decision, and how often such a decision is wrong by chance alone. The lecture builds on Lecture 9.1 (the team and its runs), Lecture 8.1 (comparing two models question by question), and Lecture 8.3 (harnesses and graders).*

## Introduction

The training loss of a run is available at every step, but it does not state whether the model still solves mathematical problems, writes working code, or follows instructions. To find this out, checkpoints are taken from the run while it continues, and each is evaluated. ByteDance gives the reason from its production: a model may show a stable loss while it is already forgetting or collapsing on downstream tasks [Chen et al. 2026 (OSDI), Section 3 Cross-DCCompanion Evaluation]. In a small project somebody starts such an evaluation by hand and reads the score. In a large one, a service evaluates every checkpoint, and a rule turns the scores into a decision: training continues, or somebody intervenes.

The idea comes from software engineering. In *continuous integration*, every change to a program is built and tested automatically, and a change that fails a test is not accepted. Such a test usually gives the same verdict each time. A score, in contrast, contains chance. An evaluation of an equally good checkpoint returns a slightly different number, so any rule on scores sometimes stops a good checkpoint and sometimes lets a damaged one through. This lecture asks how an evaluation becomes a decision, and how often this decision is wrong.

**Running example.** The invented team of Part 9 has 64 GPUs and trains models of one billion parameters. Each run occupies 8 of the GPUs for 12 hours (see Lecture 9.1 §1). Its run M learned from web data and mathematics and answered 358 of 1,000 questions correctly, against 312 for the baseline B without the mathematics. Forty of these questions, with their solutions, stood in a file that M had read, and nobody has yet connected this with the score. On day 25 the team starts run F, which continues from the last checkpoint of M with additional code data. In Lecture 9.1 the team has no evaluation service, and it connects the file with the score only on day 45. We tell what a service would have shown on day 25. Such a service asks at every checkpoint whether F has lost mathematical ability. §1 follows the checkpoint at step 4,000 through this supposed service. All numbers of the example are invented and chosen so that each step can be checked by hand.

At large scale two things change. An hour of delay costs far more, because thousands of accelerators continue to train a model that may have to be discarded. And the number of evaluations grows, with many benchmarks for each of many checkpoints, so that even rare errors of the rule occur regularly.

**Sources.** The chances in §2 to §4 are calculated and confirmed by simulation. The evidence on practice consists almost entirely of descriptions by the developers of the systems. Advice that goes beyond the sources is marked as ours.

**Outline.** §1 follows one checkpoint (Figure 1). §2 calculates both errors of its gate (Figure 2), and §3 extends the calculation to many evaluations. §4 separates the decision to stop from the decision to promote. §5 treats what no gate can see, including the contaminated score of run M. §6 estimates schedule and cost, §7 compares published systems, and §8 combines the parts into a policy.

**To remember.** Ask two questions of every rule that acts on a score: how often would it stop a checkpoint that is just as good, and which loss would it let through?

## Background: services, references, and gates

**In short.** An evaluation service takes a checkpoint, asks it fixed questions, and grades the answers. A gate compares the result with that of a reference and applies a rule that was fixed in advance. It can make two errors: a false alarm, which stops a good checkpoint, and a missed regression, which lets a worse one through.

**Service and suite.** An evaluation suite is a named list of benchmarks with fixed settings that is executed as one unit. The *harness* asks the questions and grades the answers (see Lecture 8.3 §1 and §3 for its choices and their effect on a score). An *evaluation service* is the system around the harness: it finds new checkpoints, assigns accelerators, starts the harness, and stores the results. An evaluation that runs beside the training, outside the training job, is called a companion evaluation.

**Reference.** A score is interpreted by comparison. The *reference* is the checkpoint with whose stored answers a new one is compared. It can be the start of the run, an earlier checkpoint, or the version in use.

**Regression.** A model regression is a loss of ability: the true score of a checkpoint, over all questions of the same kind, is lower than that of the reference. The measured score can also fall by chance, or because the harness, the grader, or the questions have changed. In software the word has a second meaning, a change that breaks a function of a program.

**Gate.** A checkpoint gate is a rule, fixed in advance, that turns the result of an evaluation into a decision about a checkpoint. The one followed in §1 raises an *alarm* when the score falls by a *threshold* or more. We say that it *stops* the checkpoint: it is not used further until somebody has examined it. The training itself continues meanwhile.

**Two errors.** A *false alarm* stops a checkpoint whose true score is as high as that of the reference. A *missed regression* lets through a checkpoint that is worse. The probability of an alarm for a loss of a given size is the power of the gate.

**To remember.** A lower score is an observation, and a regression is one of its possible explanations. A gate acts on the observation.

## 1. One checkpoint through the service

**In short.** We suppose a service that the team did not have, and tell what it would have shown on day 25. The checkpoint of run F at step 4,000 is found, loaded, asked 1,000 questions, graded, and compared with run M within nine minutes. It has 23 right answers fewer, so the gate stops it. A repeat with 4,000 other questions shows no such loss. Of the 62 lost questions, 19 belong to the 40 that M had seen in training. The reference was therefore too high. The repeat excludes a loss as large as the threshold, but a smaller one remains possible.

An evaluation service performs few steps, and each has its own way to fail. Figure 1 shows them for the example. The team of Lecture 9.1 had no such service on day 25. What follows is told in the present tense, but it is what a service would have shown.

**Figure 1.** Seven steps from a saved checkpoint to a decision, for run F at step 4,000, as a service would have shown them on day 25. The team did not have one. The training job does not wait, so the decision reaches a run that has moved on by about 125 steps. *Try:* switch to the time of each step and compare the example with a large model at ByteDance, where moving data took more than half of the cycle. Then switch to what has to be recorded. *Simplified:* one benchmark and one reference. The minutes of the example are assumed, and ByteDance does not report the time in the queue.

### Saved and found

Run F saves a checkpoint every 500 steps, or every 36 minutes. The one at step 4,000 contains the weights, the state of the optimiser, and the position in the data, 12 GB in all. When all files are written, the training program writes a last small file that marks the checkpoint as complete. The service looks for new marks once a minute, finds this one, and enters the checkpoint in its queue with the name of the run, the step, and a hash of the weights.

The mark prevents a common fault. Without it, a service can read a checkpoint that is still being written and evaluate an incomplete set of weights. The entry in the queue connects the later score with exactly these weights (see Lecture 9.1 §2). If an expected checkpoint does not appear, the service should report this, since a missing result is not a good one (§5).

### Loaded and asked

A program extracts the weights, 2 GB in a 16-bit format, and leaves the state of the optimiser behind. After three minutes in the queue a GPU is free. It loads the model and generates the answers to 1,000 questions of school mathematics in a little under two minutes. Prompt, template, temperature, and the largest length of an answer are those with which M was evaluated.

> **Calculation.** Time to answer the questions: Assumptions: 500 tokens per answer, 5,000 tokens per second from one GPU; 1,000 × 500 ÷ 5,000 = 100 seconds

For a large model the same steps take longer and change their proportions, because the checkpoint consists of many parts that have to be read, merged, and divided anew for the machines of the evaluation. Lecture 0.2 §5 follows such a case at ByteDance, where one cycle took 4 hours and 16 minutes and more than half of this was data transfer.

### Graded

The harness extracts a number from each answer and compares it with the key. It finds 335 right answers. In 4 answers it finds no number and counts these separately. Every answer is stored with its grade.

A comparison of numbers has no chance of its own. Other answers need more. Code has to be executed in a sandbox, and free text is often graded by a language model (see Lecture 8.2 §3). Both are services that can fail or change while the model stays the same.

Grading in a sandbox

Code that a model has written is executed in isolation (see Lecture 6.4 §4). Amazon describes the practice of its service for training coding agents: the result of the agent is taken out and applied in a second sandbox, which is made from the same image and used only for grading [Yan et al. 2026b, Section 2.1 Rollouts and sandboxes in agentic RL], so that what the agent left behind does not reach the grader. Before a job, a test checks that the reference solution of each task passes and an empty one fails [Yan et al. 2026b, Section 4.5 Execution conditions for grading], in the configuration of the job. Such a test is called a preflight check. In one benchmark the empty solution passed for two tasks, and the check rejected them [Yan et al. 2026b, Section 4.5 Execution conditions for grading].

Sandboxes also add chance. Poolside writes that agentic evaluations “contain significant noise due to infrastructure limitations” [Abadji et al. 2026, Section 6.2 Agentic Evaluations, ‘Settings’] and therefore runs each benchmark four times and reports the mean [Abadji et al. 2026, Section 6.2 Agentic Evaluations, ‘Settings’].

**To remember.** Before a task counts, show in the configuration of the job that its known solution passes and an empty one fails.

### Compared

M had answered 358 questions correctly and F answers 335, a fall of 2.3 points. The service compares question by question (see Lecture 8.1 §1): 62 questions were answered correctly only by M, and 39 only by F. The standard error of the difference is 1.0 point. The gate of the team was written before the run: *raise an alarm if the score is 2 points or more below that of the reference.* The fall reaches the threshold, and the checkpoint is stopped. Nine minutes have passed since it was saved, and training is about 125 steps further.

> **Calculation.** Checkpoint of F at step 4,000 against M: Correct only for M: 62 questions, only for F: 39; Mean: (39 − 62) ÷ 1,000 = −2.3 points; Standard error: √((101 ÷ 1,000 − 0.023²) ÷ 1,000) = 1.0 point

> **Calculation.** From the checkpoint to the result: Assumed minutes: 1 to find, 1 to extract the weights, 3 in the queue, 1 to load, 2 to answer, 1 to grade and compare; Sum: 9 minutes; Training time per step: 12 hours ÷ 10,000 = 4.3 seconds, so 9 minutes are 125 steps

### After the alarm

An alarm starts an examination, and the order of its steps follows from what is cheap (our advice): first the status of the evaluation, then the instrument, then other questions, then a reading of the lost ones, and only after that the cause in the training.

1.  **Status.** All 1,000 questions have an answer, and the number of answers without a result, 4, is as low as usual.
2.  **Instrument.** The stored answers of an old checkpoint, graded again, receive their old score. The grader has not changed.
3.  **Repeat.** The same checkpoint answers a second set of 4,000 questions from another source, for which the answers of M are already stored. F is 0.4 points lower than M, with a standard error of 0.5 points. [Calculation: The repeat with 4,000 other questions: Correct only for M: 208 questions, only for F: 192; Mean: (192 − 208) ÷ 4,000 = −0.4 points; Standard error: √((400 ÷ 4,000 − 0.004²) ÷ 4,000) = 0.5 points] The loss of 2.3 points does not appear again, and the alarm is withdrawn. A loss of up to about 1.2 points (0.4 + 1.64 × 0.5) remains possible.
4.  **Reading.** A member of the team reads the 62 lost questions. Nineteen of them belong to the 40 questions that a colleague had found in file 31 on day 15. These 40 are 4% of the questions and 31% of the losses.

The last step explains the alarm. M had read the solutions of the 40 questions in its training data and answered 38 of them correctly. F has trained for 4,000 steps on other data and answers 20 of them (19 lost and one gained), presumably because it has forgotten part of what M had memorised. These questions account for 18 of the 23 right answers that are missing. Without them the fall would have stayed far below the threshold. On the remaining 960 questions, F has 315 right answers and M 320, a difference of 0.5 points with a standard error of 0.9. The reference was inflated, and a loss of ability is not shown.

> **Calculation.** The comparison without the 40 questions: Correct only for M: 62 − 19 = 43, only for F: 39 − 1 = 38; Mean: (38 − 43) ÷ 960 = −0.5 points; Standard error: √((81 ÷ 960 − 0.005²) ÷ 960) = 0.9 points

How certain is it that the gate was wrong? The 960 questions alone cannot decide, because their 95% interval still contains a loss of 2 points. The repeat excludes a loss as large as the threshold, with an error rate of at most 5%, provided that M had not read its 4,000 questions either, which the team has to check in the training data. In this sense the alarm was false. That F has lost nothing at all is not shown.

The case leads to the next sections. A gate can be wrong by chance alone (§2), and more often with more evaluations (§3). Here it raised an alarm for a reason that no calculation of chance includes (§5).

**To remember.** An alarm is a reason to examine, not a verdict on the model. Check the status and the instrument, repeat with other questions, and read what was lost before anyone changes the training.

## 2. How often is the gate wrong?

**In short.** Suppose that an evaluation has 1,000 independent questions, and that 100 of them change between two checkpoints. Chance alone then moves the difference by about 1 point. A threshold of 2 points then stops an equally good checkpoint in 2.6% of cases. It lets a loss of 2 points through in about half of the cases and a loss of 3 points in 15%. The share of 10% is assumed: with 20%, the gate would stop 8.4% of the good checkpoints. A higher threshold reduces the first error and increases the second. Only more questions reduce both, and the scatter between checkpoints sets a limit.

Suppose now that F had been compared with a clean reference. Would the gate have decided correctly? The answer has two parts, one for a checkpoint that is as good as the reference and one for a checkpoint that is worse.

### A good checkpoint is stopped

Take a checkpoint whose true score is exactly that of the reference. Its answers are still not identical, since the training has changed the weights. As in §1, about 100 of the 1,000 questions have changed from right to wrong or from wrong to right. We assume this share of 10% throughout.

If nothing has been lost, each of the 100 changes is equally likely to go in either direction. On average 50 are lost and 50 gained, but rarely exactly. The typical surplus on one side is √100, or 10 questions, which is a standard error of 1 point. The gate raises an alarm at a surplus of 20 lost questions, twice the standard error. Chance produces this in 2.6% of cases.

> **Calculation.** Standard error of the comparison: 100 of 1,000 questions changed: a share of 0.10; √(0.10 ÷ 1,000) = 0.010, or 1.0 point

> **Calculation.** How often a good checkpoint is stopped: Threshold: 20 questions, standard error: 10 questions; The result can be 20 questions or worse, so the limit lies between 19 and 20: 19.5 ÷ 10 = 1.95 standard errors; Normal distribution: 2.6%, exact sum: 2.6%

The gate therefore stops about one good checkpoint in 39. We confirmed this number, and those that follow, by a simulation in which every question was drawn singly. For other distances, the normal distribution gives the probability that chance alone produces a fall of at least this size:

| Distance of the threshold in standard errors |   1 | 1.5 |    2 |  2.5 |    3 |
|:---------------------------------------------|----:|----:|-----:|-----:|-----:|
| Good checkpoint stopped                      | 16% |  7% | 2.3% | 0.6% | 0.1% |

The 2.6% of the example are slightly more than 2.3%, because only whole questions can be lost. The gate reacts to 20 questions and not to 19, so the limit lies between the two, at 19.5 ÷ 10 = 1.95 standard errors.

**To remember.** The standard error, in questions, is the square root of the number of changed questions. Divide the threshold, also in questions, by it. At two standard errors, a gate stops about one good checkpoint in 40.

### A loss is let through

Now the checkpoint has truly lost 3 points. On average it has 30 right answers fewer, but chance adds its 10 questions in either direction. The gate stays silent if the measured fall is 19 questions or less. This happens in 15% of cases. A loss of 2 points, as large as the threshold, is let through in 48% of cases, and a loss of 1 point in 83%.

> **Calculation.** A checkpoint that has lost 3 points: Expected: 30 questions fewer, standard error 10 questions; Not stopped with 19 or fewer: (30 − 19.5) ÷ 10 = 1.05 standard errors on the good side; Normal distribution: 15%, exact sum: 15%

A threshold of 2 points thus does not mean that losses of 2 points are found. For a loss of exactly this size, the measured fall reaches the threshold about as often as not, and this holds for any number of questions. The threshold has to lie clearly *below* the loss that is to be found.

**To remember.** A gate finds a loss as large as its threshold only about half of the time. Set the threshold below the loss that matters.

### The choice of the threshold

Moving the threshold exchanges one error for the other. The table shows this for 1,000 questions, 10% of them changed.

| Threshold | Good checkpoint stopped | Loss of 1 point let through | Loss of 2 points let through | Loss of 3 points let through |
|:----------|------------------------:|----------------------------:|-----------------------------:|-----------------------------:|
| 1 point   |                     17% |                         48% |                          15% |                           2% |
| 2 points  |                    2.6% |                         83% |                          48% |                          15% |
| 3 points  |                    0.2% |                         97% |                          83% |                          48% |

The assumed share of changed questions matters as much as the threshold. With the same 1,000 questions and a threshold of 2 points, the rates are:

| Questions changed (assumed) | Standard error | Good checkpoint stopped | At least one of twenty independent evaluations stops it (§3) | Loss of 3 points let through |
|:----------------------------|---------------:|------------------------:|-------------------------------------------------------------:|-----------------------------:|
| 5%                          |     0.7 points |                    0.3% |                                                           6% |                           6% |
| 10%                         |      1.0 point |                    2.6% |                                                          40% |                          15% |
| 20%                         |     1.4 points |                    8.4% |                                                          83% |                          23% |

A team therefore has to measure this share on its own checkpoints before it relies on any rate in this lecture. A loss of 2 points is let through in about half of the cases in all three rows.

No threshold is right in itself. The choice depends on what each error costs. A false alarm costs a repeat and the attention of a person, whereas a missed loss costs training until somebody notices it. If a repeat is cheap, a low threshold is reasonable. If every alarm interrupts a large team, it is not.

The size of the loss that matters is not a statistical question. The people responsible for the model decide how many points on a benchmark are worth an intervention, and the calculation only says whether the evaluation is able to detect such a loss (see Lecture 1.6 §4 for the choice of a margin).

**To remember.** First state which loss matters. Then choose a threshold below it, and state how many good checkpoints it will stop.

### More questions, and their limit

**Figure 2.** Two errors of one gate. The upper curve shows which changes are measured for a checkpoint that is as good as the reference, and the lower one for a checkpoint that has lost 3 points. Everything left of the threshold raises an alarm. With 1,000 questions and a threshold of 2 points, the gate stops 2.6% of the good checkpoints and lets 15% of the damaged ones through. *Try:* move the threshold and watch how one error grows while the other shrinks. Then choose 4,000 questions, and both become small. *Simplified:* we assume that 10% of the questions change between two checkpoints. With 20%, the gate would stop 8.4% and let 23% through. The questions are independent, and the scatter between checkpoints is left out. The value for twenty evaluations holds if they err independently, and it is lower if their errors tend to occur together.

Figure 2 shows why questions differ from thresholds. With 4,000 questions the standard error is half as large, 0.5 points. A threshold of 2 points is then four standard errors away from zero, and practically no good checkpoint is stopped by chance, while a loss of 3 points is let through in only 2% of cases. A loss of 2 points is still missed in half of the cases, because it is as large as the threshold. With 250 questions the standard error is 2 points, and the same gate stops 18% of the good checkpoints.

More questions reduce the chance in the questions, but not the scatter of the model itself. The scores of successive checkpoints vary around the trend of a run even when nothing is wrong. For models of one billion parameters, the final 30 checkpoints spread over a range of 1.7 points on one benchmark [Heineman et al. 2025, Section 3.1 Measuring Noise]. For 30 independent, normally distributed scores, such a range corresponds to a standard deviation of about 0.4 points. Neighbouring checkpoints are not independent, however. In one study, the scores of adjacent checkpoints had correlations of about 0.22 to 0.39 for models with 60 to 150 million parameters [Tian 2026, B.4 Proof of Proposition 1, Corollary 1 Arithmetic, and Monte-Carlo Calibration, ‘Finite-…]. A correlation of this size hardly changes the converted value. This is one range from one benchmark, so the value is rough. It is probably also too high for our purpose, because the benchmark has a fixed set of questions: single answers that change by chance, which the standard error counts already, contribute to the range, and so does any trend of the run. We use 0.4 points as a cautious assumption for a scatter that would remain with unlimited questions. If the new checkpoint and the reference each scatter by this amount, the standard error cannot fall below 0.4 × √2 = 0.57 points, however many questions are asked.

> **Calculation.** From the range to the standard deviation: 30 independent scores: the range is 4.09 standard deviations on average, 1.7 ÷ 4.09 = 0.42 points; Correlation of 0.39 between neighbours, falling geometrically with distance: 3.96 (simulated), 1.7 ÷ 3.96 = 0.43 points

| Questions                                        |  250 | 1,000 | 4,000 | 16,000 | no limit |
|:-------------------------------------------------|-----:|------:|------:|-------:|---------:|
| Standard error, chance in the questions only     | 2.00 |  1.00 |  0.50 |   0.25 |        0 |
| With a scatter of 0.4 points for each checkpoint | 2.08 |  1.15 |  0.75 |   0.62 |     0.57 |

With this assumed scatter, the gate of the example would stop 4.5% of the checkpoints of a healthy run instead of 2.6%. We found no value in points for a large model. A team can measure it on neighbouring checkpoints of its own run. Averaging the scores of several checkpoints reduces the scatter, but less than for independent scores: with four checkpoints, 66% of it remains at a correlation of 0.39, instead of 50%.

> **Calculation.** Scatter of the mean of four checkpoints: Independent: 1 ÷ √4 = 0.50 of the scatter of one; Correlation of 0.39 between neighbours, 0.39² and 0.39³ at larger distances (assumed); √(4 + 2 × (3 × 0.39 + 2 × 0.39² + 0.39³)) ÷ 4 = 0.66

**To remember.** More questions reduce both errors until the scatter between checkpoints dominates. With the assumed scatter of 0.4 points that happens beyond about 3,000 questions, and averaging the scores of several checkpoints then helps more, although less than if the checkpoints were independent.

## 3. Many evaluations

**In short.** If twenty independent evaluations each stop a good checkpoint in 2.6% of cases, at least one of them does so in 40%, and in fewer cases if their errors tend to occur together. Fewer evaluations, a higher threshold, or a repeat reduce this number, and the repeat costs the least power. Because regressions are rare, many alarms are false even with a good gate. The choice of the reference matters as well: a comparison with the best checkpoint so far raises an alarm in most healthy runs.

A team rarely watches a single benchmark. If F is to keep its general ability while it learns code, the service has to ask about languages, reasoning, reading, and much else.

### Twenty evaluations at once

The team adds nineteen further evaluations, each with 1,000 questions and the same threshold of 2 points. It keeps the rule that one alarm stops the checkpoint. A checkpoint that is as good as the reference in all twenty abilities now has to pass twenty times. If the evaluations err independently of each other, it does so with a probability of 0.60, so 40% of the good checkpoints are stopped.

> **Calculation.** Twenty evaluations of a good checkpoint: One evaluation passes with a probability of 1 − 0.0256 = 0.9744; All twenty pass: 0.9744²⁰ = 0.60; At least one stops: 1 − 0.60 = 0.40

Run F has 20 checkpoints. With 20 evaluations each, the service makes 400 comparisons in 12 hours, and about 10 of them raise a false alarm in a run without any regression.

> **Calculation.** False alarms in one run: 20 checkpoints × 20 evaluations = 400 comparisons; 400 × 0.026 = 10

A team that receives ten false alarms a day may soon stop examining them, and then a true one is missed as well.

Twenty evaluations of the same checkpoint are related: they examine the same weights, are compared with the same reference, and partly measure similar abilities. We therefore expect their errors to occur together more often than independent ones, which concentrates the false alarms on fewer checkpoints. If the errors are jointly normally distributed, which we assume here, the 40% are an upper value for such a positive relation. With an assumed correlation of 0.3 between the errors, about 28% of the good checkpoints are stopped, and with 0.5 about 21%. The *expected number* of false alarms does not depend on the correlation and remains 10 for each run.

**To remember.** The chance that at least one of many evaluations raises a false alarm depends on how related they are, but the expected number does not. Multiply the comparisons in a run by the false-alarm rate of one comparison. If the result is larger than the number of alarms that somebody will examine, the gate has to change.

### Three remedies

- **Fewer evaluations.** Benchmarks of one kind can be averaged, and the gate acts on the averages. Ai2 clusters similar tasks into macro-averages [Olmo Team 2025 (Olmo 3), Section 3.3 Experimental Design and Evaluation, ‘3.3.1 Clustering Tasks’] for development decisions. The price is dilution: a loss of 5 points on one of five benchmarks is a loss of 1 point in their average.
- **A higher threshold.** With 2.8 points, about 6% of the good checkpoints fail at least one of twenty evaluations. The price is power, since a loss of 3 points is now let through in 40% of cases instead of 15%.
- **A repeat with other questions.** An alarm starts a second evaluation, and only a confirmed alarm stops the checkpoint. The price is time and the cost of the repeat.

The three rules below are compared for twenty independent evaluations of 1,000 questions. The repeat asks 4,000 other questions about the ability concerned, again with a threshold of 2 points.

| Rule                                 | Good checkpoint stopped by at least one of twenty | Loss of 3 points in one ability let through by its evaluation |
|:-------------------------------------|--------------------------------------------------:|--------------------------------------------------------------:|
| Threshold of 2 points                |                                               40% |                                                           15% |
| Threshold of 2.8 points              |                                                6% |                                                           40% |
| Threshold of 2 points, then a repeat |                                        below 0.1% |                                                           16% |

The repeat removes almost all false alarms and loses almost no power, because its 4,000 questions are asked only where they are needed. These numbers leave out the scatter between checkpoints, which a repeat on the same checkpoint cannot remove. With the assumed scatter of 0.4 points, about 0.1% of the good checkpoints fail both steps of one evaluation, or 2 to 3% at least one of twenty.

The repeat must use *other* questions. The same questions would largely return the same answers, and a chance result would confirm itself.

**To remember.** Let a cheap evaluation raise the alarm and a larger one with other questions confirm it. In this example, that removes nearly all chance alarms at a small loss of power.

### What an alarm means

How likely is an alarm to be true? This depends on how common regressions are. In 30 days, ByteDance’s service executed 3,589 companion evaluations and identified 156 critical regressions [Chen et al. 2026 (OSDI), Section 3.2 Checkpoint Merging Bottlenecks], one for every 23 evaluations. The paper does not define “critical” and does not count false alarms, so we use its rate only as an order of magnitude.

Suppose that 43 of 1,000 checkpoints have lost 3 points and the others nothing. The gate of the example, with one evaluation, raises 37 true and 24 false alarms, so 60% of the alarms are true. With twenty independent evaluations, of which a regression affects one, only about 9% of the checkpoints with an alarm have a regression, and about 13% if the errors have a correlation of 0.3. The gate is not defective in either case. This share is the precision of the alarms, which tends to be low in a search for rare events (see Lecture 8.5 §1).

> **Calculation.** How many alarms are real: Of 1,000 checkpoints, 1,000 × 156 ÷ 3,589 = 43.47 have lost ability; Assumed loss of 3 points: 85.46% of 43.47 = 37.1 raise an alarm; Good checkpoints: 2.56% of 956.53 = 24.5 raise an alarm; 37.1 ÷ (37.1 + 24.5) = 60%

**To remember.** The rarer regressions are, the larger is the share of false alarms. A first alarm should therefore start a repeat, and not a return to an earlier checkpoint.

### The choice of the reference

With twenty checkpoints in a run, the reference has to be chosen as well. We simulated 60,000 runs with twenty comparisons each, a standard error of 1 point, a threshold of 2 points, and no repeat, for three choices.

| Reference                  | Healthy run: at least one false alarm | Slow loss of 0.5 points at each checkpoint: an alarm by the eighth |
|:---------------------------|--------------------------------------:|-------------------------------------------------------------------:|
| the start of the run       |                                   21% |                                                      almost always |
| the previous checkpoint    |                                   41% |                                                                48% |
| the best checkpoint so far |                                   85% |                                                      almost always |

The *previous checkpoint* hides a slow loss. After eight checkpoints 4 points are gone, but no single comparison was made against a loss of more than half a point. The *best checkpoint so far* seems strict and is misleading. The best of many equal checkpoints owes its place to chance (see Lecture 8.1 §2), so its score is too high, and later checkpoints are compared with a value that none of them has. The *start of the run* finds slow losses and has the fewest false alarms here, but all comparisons share its chance: if its score happened to be too high, the false alarms come in series.

In a run that improves, a fixed reference becomes outdated, because a loss can hide behind the progress made since. A team then renews it at points fixed in advance, and never because a score was good (our advice). The curve of an earlier run, compared at the same amount of training, also shows progress that is too slow. With such a curve, Hugging Face found a fault in the training of SmolLM3 while the benchmark scores were still improving [Hugging Face, Smol Training Playbook, Long run (3.2M steps), ‘Mystery \#4—Unsatisfactory Performance’] (see Lecture 0.1 §4).

**To remember.** Choose the reference by a rule and never by its score. Compare with a fixed earlier checkpoint, and not only with the previous one, since a slow loss is hard to see from one checkpoint to the next.

## 4. Stopping and promoting

**In short.** A gate that watches a run may stay silent when the data are insufficient, because the next checkpoint follows soon. A gate that promotes a checkpoint to the next stage may not. “No significant loss” is easier to reach with fewer questions. A promotion should therefore require that the data exclude a loss larger than a margin.

The gate of §1 to §3 watches a run. At its end another decision is due: should the final checkpoint of F become the starting point of the next stage, or be given to users? The two decisions need opposite rules.

**Watching.** A gate that watches raises an alarm if the data show a loss. If they show too little, it stays silent, and training continues. This is acceptable, since the next checkpoint is evaluated soon.

**Promoting.** A gate that promotes must not treat silence as approval. Suppose that a checkpoint has truly lost 2 points and is evaluated with 250 questions, so that the standard error is 2 points. Take the rule “promote if no significant loss is found”, that is, if the measured loss is smaller than 1.64 standard errors, a size that chance alone exceeds in 5% of cases. It lets this checkpoint pass in 74% of cases. With fewer questions it would pass even more often, so the rule rewards a poor evaluation.

The right rule reverses the burden of proof. A margin is fixed in advance, for example 2 points, and the checkpoint is promoted only if the data exclude a loss of this size: the measured loss plus 1.64 standard errors has to be smaller than the margin. This is a non-inferiority test, which Lecture 1.6 §4 explains for a change of hardware. A checkpoint that is worse by the margin now passes in only about 5% of cases, whatever the number of questions.

| Questions | “No significant loss”: 2 points worse, passes | “Loss of 2 points excluded”: 2 points worse, passes | “Loss of 2 points excluded”: equally good, passes |
|----------:|----------------------------------------------:|----------------------------------------------------:|--------------------------------------------------:|
|       250 |                                           74% |                                                  5% |                                               26% |
|     1,000 |                                           36% |                                                  5% |                                               64% |
|     4,000 |                                            1% |                                                  5% |                                               99% |

The last column shows the price. With 1,000 questions, more than a third of the good checkpoints are not promoted. This is the right incentive, because a team that wants a promotion now has a reason to ask more questions.

Both rules judge *checkpoints* and not the method that produced them. Run M answered 358 questions correctly and the baseline B 312, a gain of 4.6 ± 2.5 points (see Lecture 9.1 §1). This interval covers only the choice of the questions. Each of the two is a single run, and another seed would have given other weights. If the differences between seeds are included, the interval is about ± 6.1 points (see Lecture 3.0 §6), so the gain could be chance. A gate can therefore decide about this one checkpoint of M, if its score is valid (§5). Whether mathematical data improve such models in general is a question about the method, and it needs several runs. The same holds for F: its gate says nothing about whether additional code data harm mathematical ability in general.

> **Calculation.** The gain of M with the chance between runs: Standard deviation between seeds: 2 points for each run, as in Lecture 3.0; Standard error: √(2² + 2² + 1.26²) = 3.1 points; 95% interval: 1.96 × 3.1 = ± 6.1 points

If several abilities have to pass, the 5% need no correction. A checkpoint that has lost the margin in any one of them passes the whole gate in at most about 5% of cases. The opposite error does accumulate, since each further evaluation is another chance to hold back a good checkpoint.

**To remember.** To stop, require evidence of a loss. To promote, require evidence that no important loss exists. Too few questions must never make a promotion easier.

## 5. What a gate cannot see

**In short.** The calculations of §2 to §4 assume that the questions are fair, that the instrument stays the same, and that every result arrives. If one of these fails, more questions do not help. The contaminated score of run M passes a gate, and as a reference it later stops a checkpoint for which other questions show no such loss. A second set of questions, a check of the training data, and a control checkpoint find such faults. Abilities outside the suite remain unseen.

A gate compares two numbers. It has no information on how these numbers came about, so faults that shift a score without any chance pass through it, or stop a good model.

### A contaminated score

Suppose that the service had already been in place when run M was compared with the baseline B. The gate for an improvement requires that the gain minus 1.64 standard errors lies above zero. M gained 4.6 points with a standard error of 1.26, so the lower bound is 2.5 points, and M passes clearly. Without the 40 questions that M had read, the gain is 1.9 points with a standard error of 1.18. The lower bound is then just below zero, and M does not pass. This does not show that M gained nothing, only that a gain is no longer shown.

> **Calculation.** Run M at a gate for improvement: All questions: 4.6 − 1.645 × 1.26 = 2.5 points, above zero; Without the 40 questions: 1.875 − 1.645 × 1.18 = −0.07 points, not above zero

The same score would have done harm a second time, as §1 has shown. As a reference it demands of F that it remember the solutions. With such a service, M would have passed because of the 40 questions, and F would have been stopped because it had forgotten some of them.

The score can be repaired afterwards. The team can count the stored answers of B, M, and F again without the 40 questions, and each then has a clean score. Without stored answers, it has to evaluate the saved checkpoints again. Neither needs any training. The runs themselves cannot be repaired in this way, because M has still read the solutions, and F began with the weights of M.

No statistical rule of this kind finds the fault, because the 40 answers were really correct. More questions from the same source would make the wrong conclusion only more certain. Three measures outside the gate help. The first two appear in published reports, and the third is our proposal.

- **Compare the questions with the training data** before a run starts, and again when either changes (see Lecture 2.2 §7).
- **Keep a second set of questions** that takes no part in choosing checkpoints. Ai2 sets four benchmarks aside to prevent overfitting on the development suite [Olmo Team 2025 (Olmo 3), Section 3.3 Experimental Design and Evaluation, ‘3.3.4 OlmoBaseEval’]. This also protects against the choice of a checkpoint by luck.
- **Examine gains as well as losses.** If a small change produces an unexpectedly large gain, a member of the team reads the questions that were gained. In the example, 28 of the net gain of 46 questions came from the 40, of which M answered 38 correctly and B 10.

Contamination does not always raise a score. The training data of a first version of Marin’s 32B model contained test questions of the benchmark GSM8K in another format than the standard prompt. With that prompt, the model was about 22 points worse than the weakest model compared [Marin 32B retrospective, Phase 4: Midtraining Runs, ‘Contamination anomaly — GSM8k’], and the team names contamination as the root cause [Marin 32B retrospective, Phase 4: Midtraining Runs, ‘Contamination anomaly — GSM8k’]. With prompts in the format of the training data, the score looked much more reasonable (see Lecture 9.1 §6). The 22 points need not all come from contamination, because the team adds that its weak results in mathematics may have other causes as well [Marin 32B retrospective, Phase 4: Midtraining Runs, ‘Contamination anomaly — GSM8k’].

**To remember.** A gate believes the score that it receives. Check the questions against the training data, confirm with a set that nobody has optimised for, and be as suspicious of a large gain as of a loss. Contamination can cause either.

### A changed instrument

A score also changes if the grader, the sandbox, or the harness changes. Three published cases show the size of the effect.

- **The grader.** A widely used classifier of toxic text was retrained silently, which made results from different times incomparable [Hartmann et al. 2026, Section 3.3 Consequences for Research Quality]. Scoring an old dataset again gave 49% fewer prompts labelled toxic [Hartmann et al. 2026, Section 3.3 Consequences for Research Quality].
- **The conditions of execution.** At Amazon, 15 of 500 reference solutions of a coding benchmark received different verdicts under different conditions, 11 of them when outbound traffic was denied [Yan et al. 2026b, Section 2.2 Motivation].
- **The resources.** Anthropic evaluated one of its models on an agentic benchmark with different limits on resources. Between the resources that the benchmark specifies, enforced strictly, and no limit, the score rose by 6 points [Infrastructure noise in agentic coding evals, How we got here]. Up to three times the specified resources, the scores stayed within the noise [Infrastructure noise in agentic coding evals, How we got here], and on a second benchmark, five times the memory gave 1.54 points [Infrastructure noise in agentic coding evals, How this affects measurement].

The larger of these effects exceed the threshold of our example. Equal conditions for all checkpoints are therefore necessary. They are not always sufficient, and even a common harness makes scores comparable only in part, because the resource configuration determines which approaches succeed [Infrastructure noise in agentic coding evals, How this affects measurement], and a new checkpoint can prefer another approach than the old one.

A *control checkpoint* separates a change of the instrument from a change of the model. The service keeps one old checkpoint with its stored answers. It grades these answers again on a schedule and after every change of the grader, and from time to time it also generates them again. Since this model cannot have changed, a different score points to the grader in the first case, and to the harness or the server in the second, apart from the chance in the answers. After a deliberate change of the instrument, the reference has to be evaluated again.

**To remember.** Evaluate one old checkpoint regularly. If its score moves, the instrument has changed, and no decision about a new checkpoint should rest on it.

### Missing results, and abilities outside the suite

**Missing results.** An evaluation can fail without a message: a sandbox does not start, a server is overloaded, or a job ends after half of the questions. If the harness counts the missing answers as wrong, the score falls. If it leaves them out, the score rests on the remaining questions, which may be the easier ones. The harness Inspect stores a status [Inspect documentation, log files, EvalLog] with each evaluation, and its documentation asks users to check it before they analyse the results [Inspect documentation, log files, EvalLog]. A gate should do the same: without a complete result there is no decision, and in particular no pass.

**Abilities outside the suite.** A gate says nothing about what nobody asked. Hugging Face found a bug that had deleted all system messages [Hugging Face, Smol Training Playbook, First Things First: Evals Before Everything Else] by trying out intermediate checkpoints and not by a benchmark. Such trials have no known error rate and depend on the person, so they complement a gate and do not replace it.

**To remember.** A missing result is never a pass. And a passed gate means only that no loss was found in the abilities that were asked about.

## 6. Schedule and cost

**In short.** Evaluations can take place inside the training job or beside it. In a small team the two costs are of similar size: in our example, twenty evaluations of every checkpoint cost 12% of the run, or 13 GPU-hours for each regression found, and the delay costs 9. On ten thousand accelerators the delay dominates: under our assumptions, almost 9 hours cost 88,000 GPU-hours for each regression, and the evaluations that find it about 4,000. A large team therefore shortens the way to the result first.

Every evaluation uses accelerators that could train, and every hour without a result is an hour of training that may be lost. The schedule balances the two.

### Inside the training job or beside it

An evaluation inside the training job needs no copy of the checkpoint and no second cluster, but the job does not train meanwhile. The training script of Olmo 3 32B includes a set called “fast” [OLMo-core, Olmo 3 32B pretraining script, ¶10], executed every 1,000 steps [OLMo-core, Olmo 3 32B pretraining script, ¶11]. An evaluation beside the job leaves the training undisturbed and can use older, more cost-efficient hardware [Chen et al. 2026 (OSDI), Section 3 Cross-DCCompanion Evaluation], as ByteDance reports. It pays for this with the transfer of each checkpoint. The two can be combined: a small set inside, and the larger suites beside.

**To remember.** Evaluate a small, fast set where the model already is, and move the checkpoint only for the larger suites.

### The small team

One evaluation occupies a GPU for almost 3 minutes. For the 20 checkpoints of a run this is 0.9 GPU-hours, about 1% of the 96 GPU-hours of training (8 GPUs for 12 hours). Twenty evaluations need 34 minutes for each checkpoint, or 12% of the run. They also fill almost all of the 36 minutes until the next checkpoint. With a slightly longer suite, one GPU no longer keeps up, the queue grows, and each result is older than the one before.

> **Calculation.** Compute for the evaluations of one run: One evaluation: 1 minute to load + 100 seconds to answer = 2.7 minutes on one GPU, × 20 checkpoints = 0.9 GPU-hours of 96; Twenty evaluations: 1 minute + 20 × 100 seconds = 34 minutes per checkpoint, × 20 = 11 GPU-hours, or 12%

If one checkpoint in 23 has a regression, as at ByteDance (§3), the twenty evaluations cost 13 GPU-hours until one is found. The delay until its alarm is confirmed, about 66 minutes, costs 9 on the 8 GPUs. With a single evaluation, the delay is the larger part.

> **Calculation.** The delay for the small team: Half an interval: 18 minutes. Cycle with twenty evaluations: 1 + 1 + 3 + 34 + 1 = 40. Repeat: 1 minute + 4 × 100 seconds = 8; 66 minutes × 8 GPUs = 8.8 GPU-hours; Evaluations until one regression is found: 23 × 34.3 minutes = 13 GPU-hours; With a single evaluation: 34 minutes of delay = 4.6 GPU-hours, against 23 × 2.7 minutes = 1.0

The remedies are a second GPU, a shorter suite, or a larger interval. The team can also ask the large suite only at every fourth checkpoint and the most important questions at every one.

**To remember.** Compare the time that one checkpoint occupies the service with the interval between checkpoints. If it is longer, the queue grows without limit.

### The large run

Take a run on 10,000 GPUs that saves a checkpoint for evaluation every 1,000 steps, with the step time and the cycle that ByteDance reports for one large model before its improvements, 18 seconds and 4.3 hours. We assume that the first evaluation after a regression detects it. A regression begins at some point between two checkpoints, on average half an interval before the next one. The cycle follows, and then a repeat, for which we assume 2 hours. Together this is almost 9 hours, or 88,000 GPU-hours of training on a damaged state. One evaluation of a checkpoint costs about 180 GPU-hours under our assumptions.

> **Calculation.** Training on a damaged state, large run: Interval: 1,000 steps × 18.17 seconds = 5.0 hours, half of it on average: 2.5; Cycle: 4.3 hours. Repeat: 2 hours (assumed); 2.5 + 4.3 + 2 = 8.8 hours × 10,000 GPUs = 88,000 GPU-hours

> **Calculation.** Compute for one evaluation, large run: Assumptions: 4 evaluations of 4,000 questions, 40 GPU-seconds per answer; 4 × 4,000 × 40 ÷ 3,600 = 178 GPU-hours

Most evaluations find nothing, so the fair comparison counts all of them. At ByteDance’s rate of one regression in 23 evaluations, 23 evaluations cost about 4,000 GPU-hours, still only about a twentieth of the delay. For such a run the number of questions is a minor expense, and the delay is the major one. ByteDance estimates that over its 156 regressions, delays from input and output wasted about 2.6 million GPU-hours, nearly half of the 5.5 million that the evaluations would otherwise have saved [Chen et al. 2026 (OSDI), Section 3.2 Checkpoint Merging Bottlenecks]. After changes to the transfer, the waste for each regression fell from 16,800 to 4,000 GPU-hours [Chen et al. 2026 (OSDI), Section 3.4 Evaluation]. The paper does not describe how the 5.5 million were estimated.

Not all evaluations are equally urgent. ByteDance names those that are “triggered by training anomalies such as loss spikes” [Chen et al. 2026 (OSDI), Section 3.3 Training-Aware I/OOptimization], and its storage gives urgent evaluations network bandwidth before background traffic [Chen et al. 2026 (OSDI), Section 3.3 Training-Aware I/OOptimization]. In the queue, we would place the repeat of an open alarm even before these, since a decision waits for it.

The proportion changes again when answers are long. For the stage after pretraining, the Olmo 3 report states that evaluation takes a larger proportion of the compute, in part because of the long answers of reasoning models [Olmo Team 2025 (Olmo 3), Section 2.4 Costs].

**To remember.** Estimate two numbers for each regression: the compute of all evaluations until one is found, and the training that passes until the result can change anything. Reduce the larger one first.

The interval that costs least

A shorter interval costs more evaluations and saves waiting. Let E be the compute for one evaluation in GPU-hours, G the number of training GPUs, H the average number of hours between two regressions, and t the interval in hours. The cost for each hour of training is E ÷ t for the evaluations plus G × t ÷ (2 × H) for the wait until the next checkpoint. The sum is smallest at

$$
t = \sqrt{\frac{2\,E\,H}{G}} .
$$

The rule has the same form as the one for saving checkpoints (see Lecture 5.2 §2). It assumes that every regression is found at the first evaluation. The cycle and the repeat do not appear, because they do not depend on the interval.

We take ByteDance’s count of regressions and assume that its 19 jobs trained during all 30 days, which the paper does not state. The values of the large run then give an interval of about 1.8 hours. The minimum is flat. The published interval of about 5 hours costs only about 1% of the training more, whereas the cycle of 4.3 hours costs about 5%, whichever interval is chosen.

> **Calculation.** The best interval: Rate: 156 regressions ÷ (19 jobs × 720 hours) = one in 88 hours; √(2 × 178 × 88 ÷ 10,000) = 1.8 hours, or about 350 steps; Cost per hour of training: 201 GPU-hours at the best interval, 323 at 5.0 hours, of 10,000

**To remember.** The best interval grows with the square root of the cost of an evaluation, so cheap suites belong at every checkpoint and expensive ones at a few.

Evaluation early in a run

A suite that suits the finished model can be useless at the beginning. Models trained with little compute show the performance of chance on mathematics, code, and multiple-choice questions [Olmo Team 2025 (Olmo 3), Section 3.3 Experimental Design and Evaluation]. A gate on such a score sees only noise. For small models, Ai2 therefore uses a second suite that measures how probable the model finds the correct answer, in bits for each byte of text [Olmo Team 2025 (Olmo 3), Section 3.3 Experimental Design and Evaluation, ‘3.3.2 Scaling analysis’]. This number can improve before the model produces the answer itself. We expect the same to help at the early checkpoints of a large run, which have also received little compute.

**To remember.** Early in a run, measure the probability of the right answer and not the share of right answers.

## 7. Published systems

**In short.** Six developers describe how they evaluate checkpoints and what follows from the result. In all six accounts evaluation accompanies the training, and four of them describe people who take part in the decision. They differ in what they evaluate and in what they disclose. None of the six gives a threshold together with its rate of false alarms, so none can be checked by the calculation of §2.

The table lists the accounts in alphabetical order. Each was written by the developer about its own work, for a different purpose: a paper, a guide, a system card, or a safety case. A missing entry means that we did not find the point in the texts that we read, not that the practice is missing.

[TABLE]

Three observations follow.

**The rules serve different purposes.** ByteDance and Hugging Face look for faults in pretraining, where, in our reading, a repeat is possible and a false alarm is expensive. OpenAI’s pause threshold concerns harm. A single crossing is enough there, and the document describes no repeat first. In terms of §2, such a rule accepts more false alarms in exchange for fewer missed losses. This is reasonable when a miss is far more expensive than a stop.

**Limits are reported, but rarely as numbers.** Anthropic’s card names a gap: the audits struggle to emulate [System Card: Claude Mythos Preview, Section 4.1.1 Introduction and highlight: rare, highly-capable reckless actions] the long sessions in which the problem occurred. According to the card, the coverage has since been improved somewhat [System Card: Claude Mythos Preview, Section 4.1.1 Introduction and highlight: rare, highly-capable reckless actions]. OpenAI’s document adds that a model may recognise an evaluation, so that the results are falsely reassuring [OpenAI 2026, IM2 safety case (redacted), Evidence]. ByteDance’s paper counts the regressions that were found, and does not say how many were missed.

**The common tools leave the gate to the user.** A survey of 57 evaluation harnesses [Zhao et al. 2026c, Abstract] found that 22.8% quantify the uncertainty of scores, and 8.8% can alert to a fall between runs [Zhao et al. 2026c, 1. Introduction]. The survey covers public harnesses and cannot see what companies have built internally.

**What we searched.** Our statement about missing error rates rests on the six accounts of the table and on the other texts read for this lecture. It is not a systematic search, and other accounts may exist. A neighbouring field shows that the numbers can be published. For updates of the rules of an input filter, Cho and colleagues report a gate that compares each new version with the current one on the same examples, with a significance level of 5% for each comparison, fixed in advance [Cho et al. 2026 (FinNLP), Section 2.3 Regression-Aware PolicyMaintenance], and at most 2 points more false positives [Cho et al. 2026 (FinNLP), Section 2.3 Regression-Aware PolicyMaintenance]. The 5% limit how often chance alone counts as an improvement, so they are not a rate of false alarms as in §2, and no checkpoint of a training run is judged there.

**To remember.** When you read that a model “passed its evaluations”, ask for four things: the reference, the threshold, the number of questions, and how often the rule stops a good model. None of the six accounts states all four.

Four open frameworks beside a training run

The entries are statements of the projects about themselves, read in December 2026. “Not found” refers to the pages that we read, one README for each project and three pages for Inspect.

|                                                                                                                   | Reads or serves a checkpoint                                                                                                     | Continues after an interruption                                                                            | Results                                          |
|:------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------|:-------------------------------------------------|
| Inspect (UK AI Security Institute and others) (UK AISI, Inspect documentation) (Inspect documentation, eval sets) | over 20 providers, and local engines [UK AISI, Inspect documentation, Getting Started]                                           | finished samples are used again [Inspect documentation, eval sets, Overview]                               | log with a status and one record for each sample |
| LightEval (Hugging Face) (Hugging Face, LightEval README)                                                         | several engines, Inspect preferred [Hugging Face, LightEval README, 🚀 Quickstart]                                               | not found                                                                                                  | files, or a public hub                           |
| lm-evaluation-harness (EleutherAI) (EleutherAI, lm-evaluation-harness README)                                     | several engines, and Megatron-LM checkpoints without conversion [EleutherAI, lm-evaluation-harness README, Megatron-LM models]   | a cache, with the same number of GPUs [EleutherAI, lm-evaluation-harness README, Saving & Caching Results] | files and several trackers                       |
| OLMES (Ai2) (Ai2, OLMES README)                                                                                   | transformers or vLLM [Ai2, OLMES README, Model configuration], and models behind an API [Ai2, OLMES README, Model configuration] | not found                                                                                                  | files and several trackers                       |

The frameworks build on one another, and none of the pages describes a gate as defined here.

**To remember.** Choose a framework by what your checkpoints and your interruptions require, and plan to write the gate yourself.

## 8. From an alarm to a decision

**In short.** This section is our advice. The team writes its rules down before the run: which loss matters, the threshold, the repeat, the reference, and who decides. With the numbers of the example, and if 10% of the questions change, the rules find a loss of 3 points at one checkpoint in 84% of cases and withdraw almost all alarms that arise from chance in the questions. A person makes the final decision and records the reason, above all when it departs from the rule.

The parts of the lecture can now be combined into a policy. It is our proposal for the small team and rests on the assumptions of §2 and §3, above all on 10% changed questions. Another team has to calculate the numbers anew.

### The policy of the team

| Point             | Rule                                                                                     | Reason                                                       |
|:------------------|:-----------------------------------------------------------------------------------------|:-------------------------------------------------------------|
| Loss that matters | 3 points in one of four abilities                                                        | decided by the people responsible for the model              |
| Each checkpoint   | four averages of benchmarks, 1,000 questions each                                        | about 2 false alarms in a run (80 comparisons) instead of 10 |
| Reference         | the checkpoint of M from which F started, with the 40 known questions replaced by others | fixed in advance, so that a slow loss stays visible          |
| Alarm             | a fall of 2 points or more                                                               | finds a loss of 3 points in 85% of cases                     |
| Before the repeat | status complete, control checkpoint unchanged                                            | otherwise repair the service first                           |
| Repeat            | 4,000 other questions on the same checkpoint, threshold of 2 points                      | 84% of the losses of 3 points raise an alarm in both steps   |
| Confirmed alarm   | a named person decides, the same day                                                     | the cause has to be found before training is repeated        |
| Promotion         | a loss of 2 points excluded in each ability, with 4,000 questions kept for this purpose  | a checkpoint worse by 2 points passes in about 5% of cases   |
| Exceptions        | allowed, with a written reason beside the result                                         | a threshold changed after the result is no threshold         |

The policy states what it does *not* find reliably: losses of 2 points or less, abilities outside the four, and progress that is too slow. If the loss persists, the next checkpoint offers a second chance to detect it, although not an independent one, because the questions and the reference are the same.

**To remember.** Write the policy before the run, together with the loss that it can miss.

### Who decides

The gate recommends, and a person decides. Three options exist after a confirmed alarm: continue and observe, repair the cause and continue, or return to an earlier checkpoint. A return also discards the healthy training since that checkpoint, and without a repair of the cause the loss can come back. The last checkpoint is often the wrong one to return to, because the fault began before the result arrived (see Lecture 5.4 §8 for the question of which checkpoint is clean).

Whoever overrules the gate writes down why. The frequency of such exceptions is informative. If most confirmed alarms are overruled, the threshold or the benchmark does not fit the decisions of the team, and it should be changed before the next run. How responsibility is divided in a larger organisation is the subject of Lecture 9.8, and the decision to release a model, which has further criteria, that of Lecture 9.4.

**To remember.** Record each decision with the result, the rule, and the reason. The record of the exceptions shows whether the gate is useful.

Hold the run or continue during the repeat?

If training continues for t hours and the alarm is true, the work of these hours is lost. If the run is held and the GPUs stand idle, the hours are lost in any case, whether the alarm is true or not. Holding with idle GPUs therefore never saves compute.

It can pay if the GPUs have other work. If this work is worth a share v of the training, holding loses 1 − v of each hour, and continuing loses the probability P that the alarm is true. Holding is better if P is larger than 1 − v. With P = 60%, as in §3, the other work has to be worth more than 40% of the training. This is our derivation, and it counts compute only. If the training itself could do harm, as in the safety case of §7, holding has another reason.

**To remember.** Do not hold a run with idle GPUs to save compute. Hold it if they have other valuable work, or if continuing is dangerous.

### An order of building

A team that begins with a script can proceed in four steps, each useful by itself (our proposal).

1.  Evaluate every checkpoint automatically and store every answer with the hash of the weights.
2.  Evaluate neighbouring checkpoints of a healthy run, and measure how many questions change and how much the scores scatter.
3.  Calculate from these numbers how often a rule would stop a good checkpoint, and which loss it would let through.
4.  Only then switch the gate on, with a repeat and a control checkpoint.

Hugging Face gives the first step the highest priority: if a team can automate only one thing in its training setup, it should automate evaluations [Hugging Face, Smol Training Playbook, Building Resilient Training Systems, ‘Automated Evaluations’].

**To remember.** Automate first, measure the noise second, and set the threshold last. A gate whose errors nobody has calculated is a guess.

## 9. Summary

**In short.** An evaluation becomes a decision through a rule that was fixed in advance. Such a rule stops some good checkpoints and lets some losses through, and both rates can be calculated from the threshold and the standard error. Many evaluations multiply the false alarms, and a repeat with other questions removes most of them. No calculation protects against a contaminated score or a changed instrument.

- **The path.** The team had no evaluation service, and we told what one would have shown on day 25. A checkpoint is saved, found, loaded, asked, graded, compared, and passed or stopped. An alarm starts an examination of the status, the instrument, other questions, and the lost answers (§1).
- **Two errors.** With 1,000 questions, an assumed 10% of them changed, and a threshold of 2 points, a good checkpoint is stopped in 2.6% of cases, and a loss of 3 points is let through in 15% (§2).
- **Many evaluations.** Twenty independent ones stop a good checkpoint in 40% of cases, and in fewer if their errors tend to occur together. A repeat with 4,000 other questions reduces this to almost zero, apart from the scatter of the checkpoints (§3).
- **Two decisions.** To stop, require evidence of a loss. To promote, require that an important loss is excluded (§4).
- **Blind spots.** Contaminated questions, a changed grader, a missing result, and abilities that nobody asked about (§5).
- **Cost.** For the small team, twenty evaluations and the delay cost amounts of similar size. For the large run, the delay costs about twenty times as much as the evaluations (§6).
- **Practice.** Developers describe schedules and procedures, but none of the six accounts gives a threshold with its error rate (§7).

| Symptom                                                        | First suspicion                                                                       | Check                                                     |
|:---------------------------------------------------------------|:--------------------------------------------------------------------------------------|:----------------------------------------------------------|
| One score of many falls                                        | chance                                                                                | repeat with other questions                               |
| Many scores fall together                                      | the instrument, or a real regression                                                  | status, then the control checkpoint                       |
| Alarms at every checkpoint of a run                            | the reference was too high                                                            | a different reference, chosen by a rule                   |
| A small change brings a large gain                             | contamination                                                                         | a second set, and the origin of the gained questions      |
| One score is far too low, but only with one form of the prompt | the prompt or the grading does not suit the model, or contamination in another format | the answers themselves, and a search in the training data |
| No alarm, but progress is too slow                             | a fault that a comparison within the run cannot show                                  | the curve of an earlier run                               |

**To remember.** Before you switch a gate on, write down how often it stops a good checkpoint, which loss it lets through, and what happens after an alarm.

## 10. Open questions

- **How large is the scatter between neighbouring checkpoints of a large model?** It limits every gate on single checkpoints. The value used here comes from models of one billion parameters.
- **How common are regressions?** We know one count, from one company. The share of true alarms depends on it.
- **How good are gates in practice?** A log with every alarm, whether it was confirmed, and what had caused it would answer this. The texts read for this lecture contain none.
- **Can a cheap evaluation announce a loss in an expensive one?** Agentic benchmarks are close to real use, but too slow for every checkpoint. The two studies we read that predict their scores from short questions compare different models. We found none that tests this from one checkpoint of a run to the next.

## 11. Check yourself

**Explain**

1.  A checkpoint scores 2.3 points below the reference, and it is still as good. Give two different reasons why this can happen, and say how each is recognised.
2.  Why does a gate with a threshold of 2 points miss half of the losses of 2 points, however many questions it asks?

**Estimate**

3.  An evaluation has 500 questions, and 16% of them change between two checkpoints. The threshold is 3 points. How often is a good checkpoint stopped, and how often is a loss of 3 points let through? What happens with ten independent evaluations of this kind, and what changes if their errors are related?
4.  An evaluation service needs 50 minutes for each checkpoint, and checkpoints arrive every 40 minutes. What happens during a run with 20 checkpoints, and what would you change?

**Diagnose**

5.  Overnight, the scores of all runs in a laboratory fall by 3 points on one benchmark that is graded by a hosted model. What do you check first, and what result do you expect?
6.  A run compares each checkpoint with the best one so far and raises an alarm at every second checkpoint. The loss is normal. What is the likely cause?

**Decide**

7.  A colleague writes: “No significant loss on 250 questions, so we can release the checkpoint.” What do you answer, and which rule do you propose?
8.  A team watches 30 benchmarks and wants at most one false alarm in a run with 20 checkpoints. Which changes would you consider, and what does each cost?

Answers

1.  Chance: about 10% of the answers change between two checkpoints, and the surplus can fall on the wrong side. Other questions do not confirm the loss. An inflated reference: the reference had seen some questions in training. The lost questions then belong to a recognisable group, and a clean set shows no loss. A changed grader is a third reason, which the control checkpoint reveals.
2.  The measured fall scatters around the true loss of 2 points. About half of the results lie below the threshold and half above it. More questions make the scatter narrower, but its centre stays at the threshold.
3.  On average 80 questions change, so the standard error is √80 = 8.9 questions, or 1.8 points. The threshold is 15 questions. A good checkpoint is stopped if chance produces 15 or more. The limit lies between 14 and 15, at 14.5 ÷ 8.9 = 1.6 standard errors, or about 5% of cases (between 7% and 2.3% in the table of §2). A loss of 3 points is let through in about half. With ten evaluations, about 42% of the good checkpoints are stopped by at least one if the evaluations are independent. If their errors tend to occur together, it is fewer, but the expected number of false alarms stays the same.
4.  The queue grows by 10 minutes with every checkpoint, so the last result arrives 4 hours after its checkpoint instead of 50 minutes. Possible changes: a second set of accelerators, a shorter suite, the large suite only at every second checkpoint, or loading the model once for all benchmarks.
5.  A fall of all runs at once points to the instrument, here the hosted grader. Grade the stored answers of the control checkpoint again. If its score has also fallen by about 3 points, the grader has changed, and all references have to be graded again.
6.  The best checkpoint so far owes part of its score to luck, so later ones seem worse. In our simulation, 85% of the healthy runs had at least one such alarm. Choose a fixed reference by a rule, and use a repeat.
7.  With 250 questions, a checkpoint that is 2 points worse would pass this rule in about three of four cases. Propose a margin and require that a loss of this size is excluded. In the example, this needs about 4,000 questions if a good checkpoint is to pass almost always.
8.  There are 600 comparisons, so with 2.6% each about 15 false alarms are expected. Possible changes: averages of related benchmarks (a loss in one is diluted), a higher threshold (larger losses pass), more questions (compute), or a repeat before an alarm counts (time). A repeat alone reduces the 15 to fewer than one, apart from the scatter between checkpoints.

## 12. Limits of the evidence

The running example is invented. Its calculation is exact, but it holds for its assumptions: independent questions, 10% of them changed, and right or wrong answers. Questions that belong together, as in Lecture 8.1 §5, contain less information, and a gate then errs more often than calculated here. With 5% or 20% changed, the rates are quite different (§2). The scatter of 0.4 points is a cautious assumption, derived from one published range for small models. The evidence on practice consists of accounts by developers. They describe what was built and what was found, and seldom what was missed.

Table of evidence

| Statement                                                         | Support                                                                  | Weakness                                                                                                                                          |
|:------------------------------------------------------------------|:-------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------|
| The two errors of a gate have the sizes given in §2 and §3        | exact calculation, confirmed by simulation                               | holds for the assumptions stated above                                                                                                            |
| A stable loss can hide a loss of ability (Introduction)           | ByteDance’s statement from production                                    | no rate given. In the fault of SmolLM3, a later test showed that the loss was affected too (see Lecture 1.5 §1)                                   |
| One critical regression in 23 evaluations (§3)                    | one company, 30 days, 19 jobs                                            | “critical” is not defined, and false alarms are not counted                                                                                       |
| Late results waste millions of GPU-hours (§6)                     | the same company’s estimate                                              | method not described                                                                                                                              |
| Checkpoints of one run scatter (§2)                               | 30 checkpoints of models of one billion parameters, one benchmark        | changed single answers may explain part or all of the range, neighbouring checkpoints are not independent, and we found no value for large models |
| Conditions of execution change verdicts (§5)                      | 15 of 500 reference solutions, and one company’s test of resource limits | few benchmarks, and one developer each                                                                                                            |
| Few public harnesses alert to a fall (§7)                         | survey of 57 harnesses                                                   | internal systems are not covered                                                                                                                  |
| The six accounts do not state the error rates of their gates (§7) | our reading of the accounts                                              | not a systematic search, other accounts may exist                                                                                                 |

**To remember.** The chances in this lecture can be recalculated for any team. How often the gates of the six developers err is not stated in their accounts.

## Further reading

- For the service of one large company, with times and counts: Chen and colleagues (Chen et al. 2026 (OSDI)).
- For a readable account of a run in which evaluations revealed a fault: the guide on SmolLM3 (Hugging Face, Smol Training Playbook).
- For the noise of benchmarks from checkpoint to checkpoint: Heineman and colleagues (Heineman et al. 2025).
- For the influence of resource limits on agentic scores: Anthropic’s report on infrastructure noise (Infrastructure noise in agentic coding evals).
- For the statistics of a comparison: Lecture 8.1. For showing that a change does no harm: Lecture 1.6 §4.

## References

- Abadji et al. 2026. Laguna M.1/XS.2 Technical Report. https://arxiv.org/abs/2605.27605
- Ai2, OLMES README. allenai/olmes. https://github.com/allenai/olmes
- Chen et al. 2026 (OSDI). Teaching The Old Dog New Tricks: Building Efficient Data Pipelines for Large-Scale LLM Pre-training (Operational Systems). https://www.usenix.org/system/files/osdi26-chen-luofan.pdf
- Cho et al. 2026 (FinNLP). Regression-Aware Statistically Gated Policy Updating for Korean Financial LLM Input Guardrails. https://aclanthology.org/2026.finnlp-1.36.pdf
- EleutherAI, lm-evaluation-harness README. eleutherai/lm-evaluation-harness. https://github.com/eleutherai/lm-evaluation-harness
- Hartmann et al. 2026. Bye Bye PERSPECTIVE API: Lessons for Building and Governing Measurement Infrastructure. https://aclanthology.org/2026.findings-emnlp.2458.pdf
- Heineman et al. 2025. Signal and Noise: A Framework for Reducing Uncertainty in Language Model Evaluation. https://arxiv.org/abs/2508.13144
- Hugging Face, LightEval README. huggingface/lighteval. https://github.com/huggingface/lighteval
- Hugging Face, Smol Training Playbook. The Smol Training Playbook: The Secrets to Building World-Class LLMs. https://huggingfacetb-smol-training-playbook.hf.space/
- Infrastructure noise in agentic coding evals. Infrastructure noise in agentic coding evals. https://www.anthropic.com/engineering/infrastructure-noise
- Inspect documentation, eval sets. Inspect. https://inspect.aisi.org.uk/eval-sets.html
- Inspect documentation, log files. Inspect. https://inspect.aisi.org.uk/eval-logs.html
- Marin 32B retrospective. marin-community/marin: docs/reports/marin-32b-retro.md. https://github.com/marin-community/marin/blob/main/docs/reports/marin-32b-retro.md
- Olmo Team 2025 (Olmo 3). Olmo 3. https://arxiv.org/abs/2512.13961
- OLMo-core, Olmo 3 32B pretraining script. allenai/OLMo-core: src/scripts/official/OLMo3/OLMo-3-1025-32B-pretrain.py. https://github.com/allenai/OLMo-core/blob/main/src/scripts/official/OLMo3/OLMo-3-1025-32B-pretrain.py
- OpenAI 2026, IM2 safety case (redacted). Internal Model 2: Reinforcement Learning Safety Case (redacted version). https://cdn.openai.com/pdf/b3c67671-2ae4-4106-bb8d-2ede5fc5b389/im2-reinforcement-learning-safety-case.pdf
- System Card: Claude Mythos Preview. System Card: Claude Mythos Preview. https://www.anthropic.com/document/claude-mythos-preview-system-card
- Tian 2026. Accounting for Seed Noise in Language Model Pretraining: From Checkpoint Spread to Proxy Recipe Rankings. https://arxiv.org/abs/2612.30317
- UK AISI, Inspect documentation. Inspect. https://inspect.aisi.org.uk/
- Yan et al. 2026b. Sandman: A Sandbox Service for Production Agentic Reinforcement Learning. https://arxiv.org/abs/2610.39711
- Zhao et al. 2026c. Towards Evaluation Engineering: An Empirical Study of ML Evaluation Harnesses in the Wild. https://arxiv.org/abs/2605.24213
